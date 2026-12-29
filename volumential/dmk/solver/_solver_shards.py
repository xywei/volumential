# SPDX-License-Identifier: MIT
"""Properties, permutation helpers, and proxy-shard I/O for DMKBoxTreeSolver."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import (
    attach_event,
    ensure_contiguous_device,
    to_host,
)
from volumential._runtime.precision import (
    PrecisionTrace,
    per_box_rescale_device,
    per_box_unscale_device,
)
from volumential._runtime.tensor_ops import (
    gather_boxes,
    gather_unpack_fp16_boxes,
    scatter_boxes,
)
from volumential.dmk.fast_ops import scatter_pack_fp16_boxes
from volumential.dmk.ops import dmk_permute_channels
from volumential.dmk.solver._device_cache import (
    _require_pyopencl,
)
from volumential.dmk.solver._plans import _build_list1_leaf_pairs, _LevelPWPlan
from volumential.dmk.solver._solver_setup import _DMKSolverSetupBase


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class _DMKSolverShardsBase(_DMKSolverSetupBase):
    """Properties, device permutation caches, and proxy-shard I/O helpers."""

    @property
    def tree_sources_host(self) -> np.ndarray:
        """Tree-ordered source coordinates ``(dim, n_pts)`` on host (downloaded
        lazily).
        """
        if self._tree_sources_host_cache is None:
            self._tree_sources_host_cache = np.ascontiguousarray(
                np.stack(
                    [
                        to_host(self.queue, c).astype(np.float64)
                        for c in self.tree.sources
                    ],
                    axis=0,
                )
            )
        return self._tree_sources_host_cache

    @property
    def user_source_ids_host(self) -> np.ndarray:
        """User-to-tree source permutation on host (downloaded lazily)."""
        if self._user_source_ids_host_cache is None:
            raw = getattr(self.tree, "user_source_ids", None)
            self._user_source_ids_host_cache = (
                to_host(self.queue, raw).astype(np.int64)
                if raw is not None
                else np.arange(self.n_pts, dtype=np.int64)
            )
        return self._user_source_ids_host_cache

    @property
    def sorted_target_ids_host(self) -> np.ndarray:
        """Tree-to-user target permutation on host (downloaded lazily)."""
        if self._sorted_target_ids_host_cache is None:
            raw = getattr(self.tree, "sorted_target_ids", None)
            if raw is not None:
                self._sorted_target_ids_host_cache = to_host(self.queue, raw).astype(
                    np.int64
                )
            else:
                inv = np.empty(self.n_pts, dtype=np.int64)
                inv[self.user_source_ids_host] = np.arange(
                    self.n_pts, dtype=np.int64
                )
                self._sorted_target_ids_host_cache = inv
        return self._sorted_target_ids_host_cache

    @property
    def leaf_gather_idx_host(self) -> np.ndarray:
        """Host ``(n_leaves, n_q)`` int64 leaf gather-index table (computed lazily).
        """
        if self._leaf_gather_idx_host_cache is None:
            if self._uniform_leaf_meta is not None:
                perm0, _, _, begs = self._uniform_leaf_meta
                self._leaf_gather_idx_host_cache = np.ascontiguousarray(
                    begs[:, None] + perm0[None, :], dtype=np.int64
                )
            else:
                assert self._leaf_gather_idx_dev_cache is not None
                self._leaf_gather_idx_host_cache = np.ascontiguousarray(
                    self._leaf_gather_idx_dev_cache.get(queue=self.queue),
                    dtype=np.int64,
                )
        return self._leaf_gather_idx_host_cache

    @property
    def list1_leaf_pairs(self) -> list[tuple[int, int]]:
        """List 1 leaf pairs ``(leaf_pos_t, leaf_pos_s)`` (built lazily if deferred).
        """
        if self._list1_leaf_pairs_cache is None:
            self._list1_leaf_pairs_cache = _build_list1_leaf_pairs(
                self.leaf_boxes_host,
                self.box_centers_host,
                self.box_levels_host,
                self.root_extent,
                self.trav,
                queue=self.queue,
            )
        return self._list1_leaf_pairs_cache

    @property
    def leaf_gather_idx_dev(self) -> pyopencl.array.Array:
        """Device ``(n_leaves, n_q)`` gather-index table (uploaded lazily on first
        access).
        """
        if self._leaf_gather_idx_dev_cache is None:
            if (
                self._n_stored_leaves == self.n_leaves
                and self._stored_leaf_gather_idx_dev is not None
            ):
                self._leaf_gather_idx_dev_cache = self._stored_leaf_gather_idx_dev
            else:
                self._leaf_gather_idx_dev_cache = self._slice_leaf_gather_dev(
                    self.queue, np.arange(self.n_leaves, dtype=np.int32)
                )
        return self._leaf_gather_idx_dev_cache

    @property
    def proxy_memory_bytes(self) -> int:
        """Total device bytes held by persistent ``proxy_q`` and ``proxy_u`` buffers.
        """
        total = sum(a.nbytes for a in self._proxy_q_shards) + sum(
            a.nbytes for a in self._proxy_u_shards
        )
        for scales in (self._proxy_q_scales, self._proxy_u_scales):
            if scales is not None:
                total += sum(a.nbytes for a in scales)
        return int(total)

    @property
    def fp64_proxy_memory_bytes(self) -> int:
        """Equivalent FP64 persistent proxy buffer bytes for VRAM-savings accounting.
        """
        fp64_item = 16 if self.is_complex else 8
        n_elem_q = sum(int(a.size) for a in self._proxy_q_shards)
        n_elem_u = sum(int(a.size) for a in self._proxy_u_shards)
        return int((n_elem_q + n_elem_u) * fp64_item)

    @property
    def precision_trace(self) -> PrecisionTrace:
        """Lightweight precision observability trace (or last recorded full trace).
        """
        if self.last_precision_trace is not None:
            return self.last_precision_trace
        return PrecisionTrace(
            report=self.precision_report,
            table_bytes=self.proxy_memory_bytes,
            fp64_table_bytes=self.fp64_proxy_memory_bytes,
            dynamic_range_safety_margin=self._last_safety_margin,
            fallback_reason=self.precision_report.fallback_reason,
        )

    def _estimate_persistent_device_bytes(
        self, raw_diff_plans: list[_LevelPWPlan]
    ) -> int:
        """Return persistent device footprint (bytes) allocated by this solver."""
        total = self.proxy_memory_bytes + int(self.leaf_boxes_dev.nbytes)
        for opt_arr in (
            self._default_gl_weights_tree_dev,
            self._stored_leaf_gather_idx_dev,
            self._stored_leaf_proxy_slots_dev,
            *self._streamed_slot_gather_idx_dev,
        ):
            if opt_arr is not None:
                total += int(opt_arr.nbytes)
        seen_pa_ids: set[int] = set()
        pa_groups = [self._streamed_slot_parent_slots_dev]
        for oct_map in self.octant_levels:
            total += sum(
                int(a.nbytes) for a in oct_map.slot_children_dev if a is not None
            )
            pa_groups.append(oct_map.slot_parents_dev)
        for grp in pa_groups:
            for arr in grp:
                if arr is not None and id(arr) not in seen_pa_ids:
                    seen_pa_ids.add(id(arr))
                    total += int(arr.nbytes)
        for lp in raw_diff_plans:
            total += int(
                lp.active_boxes_dev.nbytes
                + lp.csr_starts_dev.nbytes
                + lp.pair_sbox_dev.nbytes
                + lp.symbol_dev.nbytes
            )
            for seq in (
                lp.pair_sids_1d_dev,
                lp.nbr_minus_dev,
                lp.has_minus_dev,
                lp.nbr_plus_dev,
                lp.has_plus_dev,
            ):
                if seq is not None:
                    total += sum(int(a.nbytes) for a in seq)
        total += (
            3 * max(self.n_in, self.n_out) * self.n_pts * self.proxy_dtype.itemsize
        )
        return int(total)

    def _get_perm_ids_dev(
        self,
        tree_attr: str,
        cache_attr: str,
        host_fallback: Callable[[], np.ndarray],
    ) -> pyopencl.array.Array:
        """Return cached device permutation array for zero-host-sync input/output
        reordering.
        """
        _, cla = _require_pyopencl()
        cached = getattr(self, cache_attr)
        if cached is None:
            raw = getattr(self.tree, tree_attr, None)
            if (
                isinstance(raw, cla.Array)
                and raw.flags.c_contiguous
                and np.dtype(raw.dtype) == self._leaf_idx_dtype
            ):
                cached = raw.with_queue(self.queue)
            elif isinstance(raw, cla.Array):
                cached = raw.with_queue(self.queue).astype(
                    self._leaf_idx_dtype, queue=self.queue
                )
            else:
                cached = cla.to_device(
                    self.queue,
                    np.ascontiguousarray(
                        host_fallback(), dtype=self._leaf_idx_dtype
                    ),
                )
            setattr(self, cache_attr, cached)
        return cached

    def _get_user_source_ids_dev(self) -> pyopencl.array.Array:
        """Return cached device ``user_source_ids`` for zero-host-sync input
        permutation.
        """
        return self._get_perm_ids_dev(
            "user_source_ids",
            "_user_source_ids_dev_cache",
            lambda: self.user_source_ids_host,
        )

    def _get_sorted_target_ids_dev(self) -> pyopencl.array.Array:
        """Return cached device ``sorted_target_ids`` for zero-host-sync output
        permutation.
        """
        return self._get_perm_ids_dev(
            "sorted_target_ids",
            "_sorted_target_ids_dev_cache",
            lambda: self.sorted_target_ids_host,
        )

    def _permute_channels_device(
        self,
        src_dev: pyopencl.array.Array,
        perm_dev: pyopencl.array.Array,
        *,
        out_dtype: np.dtype,
        transform: str,
        allocator: Any | None = None,
        wait_for: list[cl.Event] | None = None,
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Permute ``(n_ch, n_pts)`` device array along axis 1 completely on device.
        """
        queue = self.queue
        arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
        if np.dtype(arr.dtype) != out_dtype:
            arr = arr.with_queue(queue).astype(out_dtype, queue=queue)
        return dmk_permute_channels(
            queue,
            arr,
            perm_dev,
            transform=transform,
            wait_for=wait_for,
            allocator=allocator,
        )

    def _get_shard_partition(
        self, slots_dev: pyopencl.array.Array
    ) -> list[tuple[int, pyopencl.array.Array, pyopencl.array.Array]]:
        """Partition *slots_dev* by proxy buffer shard (cached per slice)."""
        _, cla = _require_pyopencl()
        key = (
            int(getattr(slots_dev.base_data, "int_ptr", id(slots_dev))),
            int(slots_dev.offset),
            int(slots_dev.size),
        )
        cached = self._proxy_shard_plan_cache.get(key)
        if cached is not None:
            return cached
        slots_h = slots_dev.get(queue=self.queue).astype(np.int64, copy=False)
        shard_sz = self._proxy_shard_size
        shard_ids = slots_h // shard_sz
        parts = []
        for sid in np.unique(shard_ids).tolist():
            pos = np.flatnonzero(shard_ids == sid).astype(np.int32)
            local_slots = (slots_h[pos] - sid * shard_sz).astype(np.int32)
            parts.append(
                (
                    int(sid),
                    cla.to_device(self.queue, np.ascontiguousarray(local_slots)),
                    cla.to_device(self.queue, np.ascontiguousarray(pos)),
                )
            )
        self._proxy_shard_plan_cache[key] = parts
        return parts

    def _gather_raw_shards(
        self,
        shards: tuple[pyopencl.array.Array, ...],
        slots_dev: pyopencl.array.Array,
        *,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Gather raw boxes across one or more shards without FP16 unpacking."""
        cl, cla = _require_pyopencl()
        if len(shards) == 1:
            return gather_boxes(
                self.queue,
                shards[0],
                slots_dev,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        parts = self._get_shard_partition(slots_dev)
        if len(parts) == 1:
            sid, local_slots, _ = parts[0]
            return gather_boxes(
                self.queue,
                shards[sid],
                local_slots,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        out = cla.empty(
            self.queue,
            (int(slots_dev.size), *shards[0].shape[1:]),
            dtype=shards[0].dtype,
            allocator=allocator,
        )
        last_evt = cl.enqueue_marker(self.queue, wait_for=wait_for or None)
        for sid, local_slots, dst_pos in parts:
            sub, last_evt = gather_boxes(
                self.queue,
                shards[sid],
                local_slots,
                transform=transform,
                wait_for=[last_evt],
                allocator=allocator,
            )
            _, last_evt = scatter_boxes(
                self.queue,
                sub,
                dst_pos,
                out,
                accumulate=False,
                transform=transform,
                wait_for=[last_evt],
            )
            del sub
        attach_event(out, last_evt)
        return out, last_evt

    def _scatter_raw_shards(
        self,
        src_dev: pyopencl.array.Array,
        slots_dev: pyopencl.array.Array,
        shards: tuple[pyopencl.array.Array, ...],
        *,
        accumulate: bool,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> cl.Event:
        """Scatter (or add) raw boxes into one or more shards without FP16 packing.
        """
        cl, _ = _require_pyopencl()
        if len(shards) == 1:
            return scatter_boxes(
                self.queue,
                src_dev,
                slots_dev,
                shards[0],
                accumulate=accumulate,
                transform=transform,
                wait_for=wait_for,
            )[1]
        parts = self._get_shard_partition(slots_dev)
        if len(parts) == 1:
            sid, local_slots, _ = parts[0]
            return scatter_boxes(
                self.queue,
                src_dev,
                local_slots,
                shards[sid],
                accumulate=accumulate,
                transform=transform,
                wait_for=wait_for,
            )[1]
        last_evt = cl.enqueue_marker(self.queue, wait_for=wait_for or None)
        for sid, local_slots, src_pos in parts:
            sub, last_evt = gather_boxes(
                self.queue,
                src_dev,
                src_pos,
                transform=transform,
                wait_for=[last_evt],
                allocator=allocator,
            )
            _, last_evt = scatter_boxes(
                self.queue,
                sub,
                local_slots,
                shards[sid],
                accumulate=accumulate,
                transform=transform,
                wait_for=[last_evt],
            )
            del sub
        return last_evt

    def _scales_for_shards(
        self, shards: tuple[pyopencl.array.Array, ...]
    ) -> tuple[pyopencl.array.Array, ...] | None:
        """Return matching per-box FP16 scale shards for *shards*, if any."""
        if not self._use_fp16_storage:
            return None
        if shards is self._proxy_q_shards:
            return self._proxy_q_scales
        if shards is self._proxy_u_shards:
            return self._proxy_u_scales
        return None

    def _gather_proxy(
        self,
        shards: tuple[pyopencl.array.Array, ...],
        slots_dev: pyopencl.array.Array,
        *,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Gather selected proxy boxes across one or more proxy buffer shards."""
        scale_shards = self._scales_for_shards(shards)
        if scale_shards is None:
            return self._gather_raw_shards(
                shards,
                slots_dev,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        if len(shards) == 1 and len(scale_shards) == 1:
            return gather_unpack_fp16_boxes(
                self.queue,
                shards[0],
                scale_shards[0],
                slots_dev,
                accumulate=False,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        bits_dev, evt_b = self._gather_raw_shards(
            shards,
            slots_dev,
            transform=transform,
            wait_for=wait_for,
            allocator=allocator,
        )
        scales_dev, evt_s = self._gather_raw_shards(
            scale_shards,
            slots_dev,
            transform=transform,
            wait_for=wait_for,
            allocator=allocator,
        )
        n_sel, n_ch, tail = (
            int(bits_dev.shape[0]),
            int(bits_dev.shape[1]),
            tuple(int(s) for s in bits_dev.shape[2:]),
        )
        unpacked, evt = per_box_unscale_device(
            self.queue,
            bits_dev.reshape(n_sel * n_ch, *tail),
            scales_dev.reshape(n_sel * n_ch),
            transform=transform,
            wait_for=[evt_b, evt_s],
            allocator=allocator,
        )
        del bits_dev, scales_dev
        out = unpacked.reshape(n_sel, n_ch, *tail)
        attach_event(out, evt)
        return out, evt

    def _scatter_proxy(
        self,
        src_dev: pyopencl.array.Array,
        slots_dev: pyopencl.array.Array,
        shards: tuple[pyopencl.array.Array, ...],
        *,
        accumulate: bool,
        transform: str,
        wait_for: list[cl.Event],
        allocator: Any,
    ) -> cl.Event:
        """Scatter (or add) proxy boxes into one or more proxy buffer shards."""
        cl, cla = _require_pyopencl()
        scale_shards = self._scales_for_shards(shards)
        if scale_shards is None:
            return self._scatter_raw_shards(
                src_dev,
                slots_dev,
                shards,
                accumulate=accumulate,
                transform=transform,
                wait_for=wait_for,
                allocator=allocator,
            )
        if len(shards) == 1 and len(scale_shards) == 1:
            return scatter_pack_fp16_boxes(
                self.queue,
                src_dev,
                slots_dev,
                shards[0],
                scale_shards[0],
                accumulate=accumulate,
                transform=transform,
                wait_for=wait_for,
            )
        n_sel, n_ch, tail = (
            int(src_dev.shape[0]),
            int(src_dev.shape[1]),
            tuple(int(s) for s in src_dev.shape[2:]),
        )
        if accumulate:
            combined = cla.empty(
                self.queue, src_dev.shape, dtype=np.float32, allocator=allocator
            )
            evt_cp = cl.enqueue_copy(
                self.queue, combined.data, src_dev.data, wait_for=wait_for or None
            )
            if len(shards) == 1 and len(scale_shards) == 1:
                _, evt_acc = gather_unpack_fp16_boxes(
                    self.queue,
                    shards[0],
                    scale_shards[0],
                    slots_dev,
                    out_dev=combined,
                    accumulate=True,
                    transform=transform,
                    wait_for=[*wait_for, evt_cp],
                    allocator=allocator,
                )
            else:
                old_bits, evt_b = self._gather_raw_shards(
                    shards,
                    slots_dev,
                    transform=transform,
                    wait_for=wait_for,
                    allocator=allocator,
                )
                old_scales, evt_s = self._gather_raw_shards(
                    scale_shards,
                    slots_dev,
                    transform=transform,
                    wait_for=wait_for,
                    allocator=allocator,
                )
                _, evt_acc = per_box_unscale_device(
                    self.queue,
                    old_bits.reshape(n_sel * n_ch, *tail),
                    old_scales.reshape(n_sel * n_ch),
                    out_dev=combined.reshape(n_sel * n_ch, *tail),
                    accumulate=True,
                    transform=transform,
                    wait_for=[evt_b, evt_s, evt_cp],
                    allocator=allocator,
                )
                del old_bits, old_scales
            pack_src, pack_wait = combined, [evt_acc]
        else:
            pack_src, pack_wait = src_dev, wait_for

        new_bits, new_scales, evt_p = per_box_rescale_device(
            self.queue,
            pack_src.reshape(n_sel * n_ch, *tail),
            transform=transform,
            wait_for=pack_wait,
            allocator=allocator,
        )
        if accumulate:
            del pack_src
        evt_sb = self._scatter_raw_shards(
            new_bits.reshape(n_sel, n_ch, *tail),
            slots_dev,
            shards,
            accumulate=False,
            transform=transform,
            wait_for=[evt_p],
            allocator=allocator,
        )
        evt_ss = self._scatter_raw_shards(
            new_scales.reshape(n_sel, n_ch),
            slots_dev,
            scale_shards,
            accumulate=False,
            transform=transform,
            wait_for=[evt_p],
            allocator=allocator,
        )
        del new_bits, new_scales
        return cl.enqueue_marker(self.queue, wait_for=[evt_sb, evt_ss])

    def _dump_proxy_shards_host(
        self,
        shards: tuple[pyopencl.array.Array, ...],
        *,
        transform: str,
        wait_for: list[cl.Event],
    ) -> np.ndarray:
        """Read all persistent proxy boxes to host for precision tracing."""
        _, cla = _require_pyopencl()
        if self.n_proxy_boxes == 0:
            return np.zeros((0,), dtype=np.float64)
        all_slots = cla.to_device(
            self.queue, np.arange(self.n_proxy_boxes, dtype=np.int32)
        )
        gathered, evt = self._gather_proxy(
            shards,
            all_slots,
            transform=transform,
            wait_for=wait_for,
            allocator=self._mem_pool,
        )
        evt.wait()
        return gathered.get(queue=self.queue)
