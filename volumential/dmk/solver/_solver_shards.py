# SPDX-License-Identifier: MIT
"""Properties, permutation helpers, and backend-agnostic proxy-shard I/O."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import (
    _array_layout_cache_token,
    _weak_cache_get,
    _weak_cache_put,
    attach_event,
    ensure_contiguous_device,
    to_host,
)
from volumential._runtime.native_c_backend import (
    gather_boxes_native_c,
    gather_unpack_fp16_boxes_native_c,
    per_box_unscale_native_c,
    scatter_boxes_native_c,
    zero_array_native_c,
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
from volumential.dmk._native_c._kernels import _octant_knl
from volumential.dmk.fast_ops import scatter_pack_fp16_boxes
from volumential.dmk.ops import dmk_permute_channels
from volumential.dmk.solver._device_cache import _require_pyopencl
from volumential.dmk.solver._plans import _build_list1_leaf_pairs, _LevelPWPlan
from volumential.dmk.solver._solver_setup import _DMKSolverSetupBase


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class _DMKSolverShardsBase(_DMKSolverSetupBase):
    """Properties, permutation caches, and unified host/device proxy-shard I/O."""

    @property
    def tree_sources_host(self) -> np.ndarray:
        """Tree-ordered source coordinates ``(dim, n_pts)`` on host."""
        if self._tree_sources_host_cache is None:
            cols = [
                to_host(self.queue, c).astype(np.float64) for c in self.tree.sources
            ]
            self._tree_sources_host_cache = np.ascontiguousarray(
                np.stack(cols, axis=0)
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
        """Host ``(n_leaves, n_q)`` int64 leaf gather-index table."""
        if self._leaf_gather_idx_host_cache is None:
            if self._uniform_leaf_meta is not None:
                perm0, _, _, begs = self._uniform_leaf_meta
                self._leaf_gather_idx_host_cache = np.ascontiguousarray(
                    begs[:, None] + perm0[None, :], dtype=np.int64
                )
            else:
                assert self._leaf_gather_idx_dev_cache is not None
                arr = to_host(self._exec_queue, self._leaf_gather_idx_dev_cache)
                self._leaf_gather_idx_host_cache = np.ascontiguousarray(
                    arr, np.int64
                )
        return self._leaf_gather_idx_host_cache

    @property
    def list1_leaf_pairs(self) -> list[tuple[int, int]]:
        """List 1 leaf pairs ``(leaf_pos_t, leaf_pos_s)`` (built lazily)."""
        if self._list1_leaf_pairs_cache is None:
            self._list1_leaf_pairs_cache = _build_list1_leaf_pairs(
                self.leaf_boxes_host, self.box_centers_host, self.box_levels_host,
                self.root_extent, self.trav, queue=self.queue,
                periodic=self.periodic,
            )
        return self._list1_leaf_pairs_cache

    @property
    def leaf_gather_idx_dev(self) -> Any:
        """Host/device ``(n_leaves, n_q)`` gather-index table (created lazily)."""
        if self._leaf_gather_idx_dev_cache is None:
            full = (
                self._n_stored_leaves == self.n_leaves
                and self._stored_leaf_gather_idx_dev is not None
            )
            self._leaf_gather_idx_dev_cache = (
                self._stored_leaf_gather_idx_dev
                if full
                else self._slice_leaf_gather_dev(
                    self._exec_queue, np.arange(self.n_leaves, dtype=np.int32)
                )
            )
        return self._leaf_gather_idx_dev_cache

    @property
    def proxy_memory_bytes(self) -> int:
        """Total bytes held by persistent ``proxy_q`` and ``proxy_u`` buffers."""
        grps = (
            self._proxy_q_shards, self._proxy_u_shards,
            self._proxy_q_scales, self._proxy_u_scales,
        )
        return int(sum(sum(a.nbytes for a in g) for g in grps if g is not None))

    @property
    def fp64_proxy_memory_bytes(self) -> int:
        """Equivalent FP64 persistent proxy buffer bytes."""
        n_el = sum(int(a.size) for a in self._proxy_q_shards) + sum(
            int(a.size) for a in self._proxy_u_shards
        )
        return int(n_el * (16 if self.is_complex else 8))

    @property
    def precision_trace(self) -> PrecisionTrace:
        """Lightweight precision observability trace (or last recorded trace)."""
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
        pt_b = (
            3 * max(self.n_in, self.n_out) * self.n_pts * self.proxy_dtype.itemsize
        )
        total = self.proxy_memory_bytes + int(self.leaf_boxes_dev.nbytes) + pt_b
        opts = (
            self._default_gl_weights_tree_dev, self._stored_leaf_gather_idx_dev,
            self._stored_leaf_proxy_slots_dev, *self._streamed_slot_gather_idx_dev,
        )
        total += sum(int(a.nbytes) for a in opts if a is not None)
        seen: list[Any] = []
        grps = (
            self._streamed_slot_parent_slots_dev,
            *(m.slot_parents_dev for m in self.octant_levels),
            *(m.slot_children_dev for m in self.octant_levels),
        )
        for grp in grps:
            for arr in grp:
                if arr is not None and not any(arr is s for s in seen):
                    seen.append(arr)
                    total += int(arr.nbytes)
        for lp in raw_diff_plans:
            total += int(
                lp.active_boxes_dev.nbytes + lp.csr_starts_dev.nbytes
                + lp.pair_sbox_dev.nbytes + lp.symbol_dev.nbytes
            )
            for seq in (
                lp.pair_sids_1d_dev, lp.nbr_minus_dev, lp.has_minus_dev,
                lp.nbr_plus_dev, lp.has_plus_dev,
            ):
                if seq is not None:
                    total += sum(int(a.nbytes) for a in seq)
        return int(total)

    def _get_perm_ids_dev(
        self,
        tree_attr: str,
        cache_attr: str,
        host_fallback: Callable[[], np.ndarray],
    ) -> Any:
        """Return cached device permutation array for zero-host-sync reordering."""
        _, cla = _require_pyopencl()
        cached = getattr(self, cache_attr)
        if cached is None:
            raw: Any = getattr(self.tree, tree_attr, None)
            if raw is not None and isinstance(raw, cla.Array):
                same_dt = (
                    raw.flags.c_contiguous
                    and np.dtype(raw.dtype) == self._leaf_idx_dtype
                )
                cached = (
                    raw.with_queue(self._exec_queue)
                    if same_dt
                    else raw.with_queue(self._exec_queue).astype(
                        self._leaf_idx_dtype, queue=self._exec_queue
                    )
                )
            else:
                arr = np.ascontiguousarray(host_fallback(), self._leaf_idx_dtype)
                cached = cla.to_device(self._exec_queue, arr)
            setattr(self, cache_attr, cached)
        return cached

    def _get_user_source_ids_dev(self) -> Any:
        """Return cached device ``user_source_ids``."""
        return self._get_perm_ids_dev(
            "user_source_ids", "_user_source_ids_dev_cache",
            lambda: self.user_source_ids_host,
        )

    def _get_sorted_target_ids_dev(self) -> Any:
        """Return cached device ``sorted_target_ids``."""
        return self._get_perm_ids_dev(
            "sorted_target_ids", "_sorted_target_ids_dev_cache",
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
        """Permute ``(n_ch, n_pts)`` device array along axis 1 on device."""
        queue = self._exec_queue
        arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
        if np.dtype(arr.dtype) != out_dtype:
            arr = arr.with_queue(queue).astype(out_dtype, queue=queue)
        return dmk_permute_channels(
            queue, arr, perm_dev, transform=transform,
            wait_for=wait_for, allocator=allocator,
        )

    def _get_shard_partition(self, slots_dev: Any) -> list[tuple[int, Any, Any]]:
        """Partition *slots_dev* by proxy buffer shard (cached per slice)."""
        _, cla = _require_pyopencl()
        key = _array_layout_cache_token(slots_dev)
        hit, cached = _weak_cache_get(self._proxy_shard_plan_cache, key)
        if hit:
            return cached
        slots_h = slots_dev.get(queue=self._exec_queue).astype(np.int64, copy=False)
        ssz = self._proxy_shard_size
        sids = slots_h // ssz
        parts = []
        for sid in np.unique(sids).tolist():
            pos = np.flatnonzero(sids == sid).astype(np.int32)
            loc = np.ascontiguousarray((slots_h[pos] - sid * ssz).astype(np.int32))
            parts.append((
                int(sid),
                cla.to_device(self._exec_queue, loc),
                cla.to_device(self._exec_queue, np.ascontiguousarray(pos)),
            ))
        _weak_cache_put(self._proxy_shard_plan_cache, key, parts, (slots_dev,))
        return parts

    def _gather_raw_shards(
        self, shards: tuple[Any, ...], slots_dev: Any, *,
        transform: str, wait_for: list[Any], allocator: Any,
    ) -> tuple[Any, Any]:
        """Gather raw boxes across OpenCL shards without FP16 unpacking."""
        cl, cla = _require_pyopencl()
        q = self._exec_queue
        if len(shards) == 1:
            return gather_boxes(
                q, shards[0], slots_dev, transform=transform,
                wait_for=wait_for, allocator=allocator,
            )
        parts = self._get_shard_partition(slots_dev)
        if len(parts) == 1:
            return gather_boxes(
                q, shards[parts[0][0]], parts[0][1], transform=transform,
                wait_for=wait_for, allocator=allocator,
            )
        out = cla.empty(
            q, (int(slots_dev.size), *shards[0].shape[1:]),
            dtype=shards[0].dtype, allocator=allocator,
        )
        ev = cl.enqueue_marker(q, wait_for=wait_for or None)
        for sid, lslots, dpos in parts:
            sub, ev = gather_boxes(
                q, shards[sid], lslots, transform=transform,
                wait_for=[ev], allocator=allocator,
            )
            _, ev = scatter_boxes(
                q, sub, dpos, out, accumulate=False,
                transform=transform, wait_for=[ev],
            )
        attach_event(out, ev)
        return out, ev

    def _scatter_raw_shards(
        self, src_dev: Any, slots_dev: Any, shards: tuple[Any, ...], *,
        accumulate: bool, transform: str, wait_for: list[Any], allocator: Any,
    ) -> Any:
        """Scatter (or add) raw boxes into OpenCL shards without FP16 packing."""
        cl, _ = _require_pyopencl()
        q = self._exec_queue
        if len(shards) == 1:
            return scatter_boxes(
                q, src_dev, slots_dev, shards[0], accumulate=accumulate,
                transform=transform, wait_for=wait_for,
            )[1]
        parts = self._get_shard_partition(slots_dev)
        if len(parts) == 1:
            return scatter_boxes(
                q, src_dev, parts[0][1], shards[parts[0][0]],
                accumulate=accumulate, transform=transform, wait_for=wait_for,
            )[1]
        ev = cl.enqueue_marker(q, wait_for=wait_for or None)
        for sid, lslots, spos in parts:
            sub, ev = gather_boxes(
                q, src_dev, spos, transform=transform,
                wait_for=[ev], allocator=allocator,
            )
            _, ev = scatter_boxes(
                q, sub, lslots, shards[sid], accumulate=accumulate,
                transform=transform, wait_for=[ev],
            )
        return ev

    def _scales_for_shards(self, shards: tuple[Any, ...]) -> tuple[Any, ...] | None:
        """Return matching per-box FP16 scale shards for *shards*, if any."""
        if not self._use_fp16_storage:
            return None
        if shards is self._proxy_q_shards:
            return self._proxy_q_scales
        return self._proxy_u_scales if shards is self._proxy_u_shards else None

    def _gather_proxy(
        self, shards: tuple[Any, ...], slots_dev: Any, *,
        transform: str, wait_for: list[Any], allocator: Any,
    ) -> tuple[Any, Any]:
        """Gather selected proxy boxes (host Native-C or sharded OpenCL)."""
        sc_sh = self._scales_for_shards(shards)
        if self._is_native_c:
            buf = shards[0]
            if sc_sh is not None:
                n_pb, n_ch, psh = int(buf.shape[0]), int(buf.shape[1]), buf.shape[2:]
                unp = gather_unpack_fp16_boxes_native_c(
                    buf.reshape(n_pb, n_ch, int(math.prod(psh))), sc_sh[0], slots_dev
                )
                return unp.reshape(int(slots_dev.shape[0]), n_ch, *psh), None
            return gather_boxes_native_c(buf, slots_dev), None
        if sc_sh is None:
            return self._gather_raw_shards(
                shards, slots_dev, transform=transform,
                wait_for=wait_for, allocator=allocator,
            )
        if len(shards) == 1 and len(sc_sh) == 1:
            return gather_unpack_fp16_boxes(
                self._exec_queue, shards[0], sc_sh[0], slots_dev, accumulate=False,
                transform=transform, wait_for=wait_for, allocator=allocator,
            )
        b_d, ev_b = self._gather_raw_shards(
            shards, slots_dev, transform=transform,
            wait_for=wait_for, allocator=allocator,
        )
        s_d, ev_s = self._gather_raw_shards(
            sc_sh, slots_dev, transform=transform,
            wait_for=wait_for, allocator=allocator,
        )
        ns, nc = int(b_d.shape[0]), int(b_d.shape[1])
        tail = tuple(int(s) for s in b_d.shape[2:])
        unp, evt = per_box_unscale_device(
            self._exec_queue, b_d.reshape(ns * nc, *tail), s_d.reshape(ns * nc),
            transform=transform, wait_for=[ev_b, ev_s], allocator=allocator,
        )
        out = unp.reshape(ns, nc, *tail)
        attach_event(out, evt)
        return out, evt

    def _scatter_proxy(
        self, src_dev: Any, slots_dev: Any, shards: tuple[Any, ...], *,
        accumulate: bool, transform: str, wait_for: list[Any], allocator: Any,
    ) -> Any:
        """Scatter (or add) proxy boxes into host Native-C or OpenCL shards."""
        sc_sh = self._scales_for_shards(shards)
        if self._is_native_c:
            dst = shards[0]
            if sc_sh is not None:
                ns, nc = int(src_dev.shape[0]), int(src_dev.shape[1])
                nd = int(dst.shape[0])
                nq = int(src_dev.size // max(1, ns * nc))
                if ns > 0 and nc > 0 and nq > 0:
                    _octant_knl("pack_fp16", "<f4", bool(accumulate))(
                        src=src_dev.reshape(ns, nc, nq), indices=slots_dev,
                        out_bits=dst.reshape(nd, nc, nq),
                        out_scales=sc_sh[0].reshape(nd, nc),
                    )
                return None
            scatter_boxes_native_c(src_dev, slots_dev, dst, accumulate=accumulate)
            return None

        cl, cla = _require_pyopencl()
        if sc_sh is None:
            return self._scatter_raw_shards(
                src_dev, slots_dev, shards, accumulate=accumulate,
                transform=transform, wait_for=wait_for, allocator=allocator,
            )
        if len(shards) == 1 and len(sc_sh) == 1:
            return scatter_pack_fp16_boxes(
                self._exec_queue, src_dev, slots_dev, shards[0], sc_sh[0],
                accumulate=accumulate, transform=transform, wait_for=wait_for,
            )
        ns, nc = int(src_dev.shape[0]), int(src_dev.shape[1])
        tail = tuple(int(s) for s in src_dev.shape[2:])
        if accumulate:
            comb = cla.empty(
                self._exec_queue, src_dev.shape, dtype=np.float32,
                allocator=allocator,
            )
            ev_cp = cl.enqueue_copy(
                self._exec_queue, comb.data, src_dev.data, wait_for=wait_for or None
            )
            ob, ev_b = self._gather_raw_shards(
                shards, slots_dev, transform=transform,
                wait_for=wait_for, allocator=allocator,
            )
            os_, ev_s = self._gather_raw_shards(
                sc_sh, slots_dev, transform=transform,
                wait_for=wait_for, allocator=allocator,
            )
            _, ev_a = per_box_unscale_device(
                self._exec_queue, ob.reshape(ns * nc, *tail), os_.reshape(ns * nc),
                out_dev=comb.reshape(ns * nc, *tail), accumulate=True,
                transform=transform, wait_for=[ev_b, ev_s, ev_cp],
                allocator=allocator,
            )
            p_src, p_wait = comb, [ev_a]
        else:
            p_src, p_wait = src_dev, wait_for
        nb, nsc, ev_p = per_box_rescale_device(
            self._exec_queue, p_src.reshape(ns * nc, *tail),
            transform=transform, wait_for=p_wait, allocator=allocator,
        )
        ev_sb = self._scatter_raw_shards(
            nb.reshape(ns, nc, *tail), slots_dev, shards, accumulate=False,
            transform=transform, wait_for=[ev_p], allocator=allocator,
        )
        ev_ss = self._scatter_raw_shards(
            nsc.reshape(ns, nc), slots_dev, sc_sh, accumulate=False,
            transform=transform, wait_for=[ev_p], allocator=allocator,
        )
        return cl.enqueue_marker(self._exec_queue, wait_for=[ev_sb, ev_ss])

    def _fill_shards_zero(
        self,
        shards: tuple[Any, ...],
        sc_sh: tuple[Any, ...] | None,
        wait_for: list[Any],
    ) -> Any:
        """Zero-fill proxy buffer shards (and optional FP16 scale shards)."""
        if self._is_native_c:
            for arr in (*shards, *(sc_sh or ())):
                zero_array_native_c(arr)
            return None
        cl, _ = _require_pyopencl()
        evts = [e for e in wait_for if e is not None]
        for sh in shards:
            sh.fill(0, queue=self._exec_queue)
            evts.extend(getattr(sh, "events", ()))
        for sc in sc_sh or ():
            sc.fill(np.float32(0.0), queue=self._exec_queue)
            evts.extend(getattr(sc, "events", ()))
        return cl.enqueue_marker(self._exec_queue, wait_for=evts or None)

    def _dump_proxy_shards_host(
        self, shards: tuple[Any, ...], *, transform: str, wait_for: list[Any]
    ) -> np.ndarray:
        """Read all persistent proxy boxes to host for precision tracing."""
        if self.n_proxy_boxes == 0:
            return np.zeros((0,), dtype=np.float64)
        if self._is_native_c:
            buf, sc = shards[0], self._scales_for_shards(shards)
            if sc is not None:
                n_pb, n_ch = int(buf.shape[0]), int(buf.shape[1])
                tail = buf.shape[2:]
                unp = per_box_unscale_native_c(
                    buf.reshape(n_pb * n_ch, int(math.prod(tail))),
                    sc[0].reshape(n_pb * n_ch),
                )
                return unp.reshape(n_pb, n_ch, *tail).copy()
            return buf.copy()
        _, cla = _require_pyopencl()
        idx_d = cla.to_device(
            self._exec_queue, np.arange(self.n_proxy_boxes, dtype=np.int32)
        )
        gathered, evt = self._gather_proxy(
            shards, idx_d, transform=transform,
            wait_for=wait_for, allocator=self._mem_pool,
        )
        evt.wait()
        return gathered.get(queue=self._exec_queue)
