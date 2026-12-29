# SPDX-License-Identifier: MIT
"""Plane-wave level plan construction and tensor-pass helpers for DMKBoxTreeSolver.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from volumential._runtime.device import (
    attach_event,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.tensor_ops import (
    gather_leaf_particles,
    gather_unpack_fp16_boxes,
    tensor_contract_nd,
)
from volumential.dmk.fast_ops import (
    dmk_real_contract_axis,
    dmk_sym_proxy2pw_3d,
    dmk_sym_pw2proxy_3d,
)
from volumential.dmk.solver._device_cache import (
    _cached_p2pw_1d_dev,
    _cached_shift_one_dev,
    _cached_shifts_1d_dev,
    _cached_sym_pw_real_mats_dev,
    _const_i32_dev,
    _detect_contiguous_slot_slice,
    _require_pyopencl,
    _upload_host,
    _upload_pair_sids_1d,
    _upload_split_neighbors,
)
from volumential.dmk.solver._plans import (
    _build_cartesian_neighbors,
    _find_colleagues_at_level,
    _LevelPWPlan,
    _normalize_kernel_eval,
    _PWCSRChunkPlan,
    _PWSlabPlan,
    _resolve_plan_pw_grid,
    _try_build_directional_neighbors,
    _try_hermitian_halfspace_axis,
)
from volumential.dmk.solver._solver_shards import _DMKSolverShardsBase


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class _DMKSolverPWPlansBase(_DMKSolverShardsBase):
    """Plane-wave level plan construction, batch slabs, and low-level tensor passes.
    """

    def _get_fp32_fallback_solver(self) -> Self:
        """Lazily build and cache an FP32 solver for dynamic-range fallback."""
        if self._fp32_fallback_solver is not None:
            return self._fp32_fallback_solver
        fb_local = self.local_evaluator
        if (
            fb_local is not None
            and type(fb_local).__name__ == "BoxDMKLocalEvaluator"
            and getattr(fb_local, "real_dtype", np.dtype(np.float32))
            != np.dtype(np.float32)
        ):
            fb_local = type(fb_local)(
                self.queue,
                self.tree,
                self.kernel,
                self.plan,
                trav=self.trav,
                q_order=self.q_order,
                transform=getattr(fb_local, "transform", "auto"),
                dtype=np.float32,
            )
        self._fp32_fallback_solver = type(self)(
            self.queue,
            self.tree,
            self.kernel,
            self.plan,
            trav=self.trav,
            q_order=self.q_order,
            n_proxy=self.n_proxy,
            transform=self.transform,
            local_evaluator=fb_local,
            exclude_self=self.exclude_self,
            volume_projection=self.volume_projection,
            precision="fp32",
            precision_policy=self.precision_policy,
            max_workspace_bytes=self._user_max_workspace_bytes,
            backend=self.backend,
        )
        return self._fp32_fallback_solver

    def _get_fp64_trace_ref_solver(self) -> Self:
        """Lazily build and cache an FP64 reference solver for ``trace_precision``.
        """
        if self._fp64_trace_ref_solver is not None:
            return self._fp64_trace_ref_solver
        ref_local = self.local_evaluator
        if (
            ref_local is not None
            and type(ref_local).__name__ == "BoxDMKLocalEvaluator"
            and getattr(ref_local, "real_dtype", np.dtype(np.float64))
            != np.dtype(np.float64)
        ):
            ref_local = type(ref_local)(
                self.queue,
                self.tree,
                self.kernel,
                self.plan,
                trav=self.trav,
                q_order=self.q_order,
                transform=getattr(ref_local, "transform", "auto"),
                dtype=np.float64,
            )
        self._fp64_trace_ref_solver = type(self)(
            self.queue,
            self.tree,
            self.kernel,
            self.plan,
            trav=self.trav,
            q_order=self.q_order,
            n_proxy=self.n_proxy,
            transform=self.transform,
            local_evaluator=ref_local,
            exclude_self=self.exclude_self,
            volume_projection=self.volume_projection,
            precision="fp64",
            max_workspace_bytes=self._user_max_workspace_bytes,
            backend=self.backend,
        )
        return self._fp64_trace_ref_solver

    def free_workspace(self) -> None:
        """Release pooled temporary device buffers held by this solver."""
        self._batch_proxy_cache = None
        self._mem_pool.free_held()

    def _get_batch_proxy_shards(
        self, k_batch: int
    ) -> tuple[
        tuple[pyopencl.array.Array, ...],
        tuple[pyopencl.array.Array, ...],
        tuple[pyopencl.array.Array, ...] | None,
        tuple[pyopencl.array.Array, ...] | None,
    ]:
        """Return (and cache) proxy shards sized for *k_batch* simultaneous RHSs."""
        _, cla = _require_pyopencl()
        if k_batch == 1:
            return (
                self._proxy_q_shards,
                self._proxy_u_shards,
                self._proxy_q_scales,
                self._proxy_u_scales,
            )
        if (
            self._batch_proxy_cache is not None
            and self._batch_proxy_cache[0] == k_batch
        ):
            return self._batch_proxy_cache[1:]
        # Release any previous K cache before allocating a new K size
        self._batch_proxy_cache = None
        queue = self.queue
        proxy_shape = (self.n_proxy,) * self.dim
        storage_dt = (
            np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        )
        counts = [int(a.shape[0]) for a in self._proxy_q_shards]
        n_ch_in = k_batch * self.n_in
        n_ch_out = k_batch * self.n_out
        q_shards = tuple(
            cla.empty(
                queue,
                (cnt, n_ch_in, *proxy_shape),
                dtype=storage_dt,
                allocator=self._mem_pool,
            )
            for cnt in counts
        )
        u_shards = tuple(
            cla.empty(
                queue,
                (cnt, n_ch_out, *proxy_shape),
                dtype=storage_dt,
                allocator=self._mem_pool,
            )
            for cnt in counts
        )
        if self._use_fp16_storage:
            q_scales: tuple[pyopencl.array.Array, ...] | None = tuple(
                cla.empty(
                    queue, (cnt, n_ch_in), dtype=np.float32, allocator=self._mem_pool
                )
                for cnt in counts
            )
            u_scales: tuple[pyopencl.array.Array, ...] | None = tuple(
                cla.empty(
                    queue,
                    (cnt, n_ch_out),
                    dtype=np.float32,
                    allocator=self._mem_pool,
                )
                for cnt in counts
            )
        else:
            q_scales = None
            u_scales = None
        self._batch_proxy_cache = (k_batch, q_shards, u_shards, q_scales, u_scales)
        return q_shards, u_shards, q_scales, u_scales

    def _get_batch_slabs(
        self, lp: _LevelPWPlan, n_rhs: int
    ) -> tuple[_PWSlabPlan, ...] | None:
        """Build (and cache) axis-0 slabs for a directional level under multi-RHS
        load.
        """
        _, cla = _require_pyopencl()
        if lp.slabs is not None:
            return lp.slabs
        if lp.grid_spans is None or lp.grid_spans[0] < 2:
            return None
        n_k = int(math.prod(int(s) for s in lp.symbol_dev.shape[2:]))
        bytes_per_box = (
            n_rhs * max(self.n_in, self.n_out) * n_k * self.complex_dtype.itemsize
        )
        if 3 * lp.n_active * bytes_per_box <= self.max_workspace_bytes:
            return None
        nx, tail_spans = lp.grid_spans[0], lp.grid_spans[1:]
        plane_size = int(math.prod(tail_spans))
        max_boxes = max(1, self.max_workspace_bytes // max(1, 3 * bytes_per_box))
        slab_w = max(1, min(nx, max(1, (max_boxes // max(1, plane_size)) - 2)))
        if slab_w >= nx:
            return None
        key = (lp.level, slab_w)
        cached = self._batch_slab_cache.get(key)
        if cached is not None:
            return cached
        queue = self.queue
        active_slots = lp.active_boxes_dev.get(queue=queue).astype(
            np.int32, copy=False
        )
        slab_list: list[_PWSlabPlan] = []
        for x0 in range(0, nx, slab_w):
            x1 = min(nx, x0 + slab_w)
            h0, h1 = max(0, x0 - 1), min(nx, x1 + 1)
            inner_offset, inner_count = (
                (x0 - h0) * plane_size,
                (x1 - x0) * plane_size,
            )
            nm_h, np_h = _build_cartesian_neighbors((h1 - h0, *tail_spans))
            nm_in, np_in = _build_cartesian_neighbors((x1 - x0, *tail_spans))
            nm_s = [
                np.ascontiguousarray(
                    nm_h[0][inner_offset : inner_offset + inner_count]
                ),
                *nm_in[1:],
            ]
            np_s = [
                np.ascontiguousarray(
                    np_h[0][inner_offset : inner_offset + inner_count]
                ),
                *np_in[1:],
            ]
            nm_safe_dev, nm_has_dev = _upload_split_neighbors(queue, nm_s)
            np_safe_dev, np_has_dev = _upload_split_neighbors(queue, np_s)
            tgt_slots_h = np.ascontiguousarray(
                active_slots[x0 * plane_size : x1 * plane_size]
            )
            slab_list.append(
                _PWSlabPlan(
                    halo_proxy_slots_dev=cla.to_device(
                        queue,
                        np.ascontiguousarray(
                            active_slots[h0 * plane_size : h1 * plane_size]
                        ),
                    ),
                    tgt_proxy_slots_dev=cla.to_device(queue, tgt_slots_h),
                    inner_offset=inner_offset,
                    inner_count=inner_count,
                    nbr_self_0_dev=cla.to_device(
                        queue,
                        np.arange(
                            inner_offset, inner_offset + inner_count, dtype=np.int32
                        ),
                    ),
                    nbr_minus_dev=nm_safe_dev,
                    has_minus_dev=nm_has_dev,
                    nbr_plus_dev=np_safe_dev,
                    has_plus_dev=np_has_dev,
                    halo_start=h0,
                    halo_stop=h1,
                    plane_size=plane_size,
                    tgt_slice=_detect_contiguous_slot_slice(tgt_slots_h),
                )
            )
        slabs = tuple(slab_list)
        self._batch_slab_cache[key] = slabs
        return slabs

    def _choose_k_chunk(self, n_rhs: int, max_k_chunk: int | None = None) -> int:
        """Choose safe multi-RHS batch chunk size respecting device memory limits."""
        cl, _ = _require_pyopencl()
        if n_rhs <= 1:
            return 1
        k_lim = int(n_rhs)
        if max_k_chunk is not None:
            k_lim = min(k_lim, max(1, int(max_k_chunk)))
        dev = getattr(self.queue, "device", None)
        max_alloc = (
            int(getattr(dev, "max_mem_alloc_size", 0)) if dev is not None else 0
        )
        gmem = int(getattr(dev, "global_mem_size", 0)) if dev is not None else 0
        is_gpu = bool(dev is not None and (dev.type & cl.device_type.GPU))
        # Ensure single-shard proxy buffers fit within device allocation and memory
        # budgets
        storage_dt = (
            np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        )
        max_shard_boxes = max(
            (int(a.shape[0]) for a in self._proxy_q_shards), default=0
        )
        bytes_per_k_shard = (
            max_shard_boxes
            * max(self.n_in, self.n_out)
            * (self.n_proxy**self.dim)
            * storage_dt.itemsize
        )
        if bytes_per_k_shard > 0:
            if max_alloc > 0:
                k_lim = min(
                    k_lim, max(1, int(0.65 * max_alloc) // bytes_per_k_shard)
                )
            proxy_total_budget = (
                max(256 << 20, min(gmem // 4, 4 << 30))
                if (is_gpu and gmem > 0)
                else max(self.max_workspace_bytes, 1 << 30)
            )
            k_lim = min(
                k_lim, max(1, proxy_total_budget // max(1, 2 * bytes_per_k_shard))
            )
        # Ensure minimum 3-plane directional slab or non-directional PW workspace
        # fits
        for lp in self.diff_pw_plans:
            if lp.n_active == 0 or lp.n_pairs == 0:
                continue
            n_k = int(math.prod(int(s) for s in lp.symbol_dev.shape[2:]))
            box_pw_b = max(self.n_in, self.n_out) * n_k * self.complex_dtype.itemsize
            if lp.grid_spans is not None and lp.grid_spans[0] >= 2:
                plane_sz = int(math.prod(lp.grid_spans[1:]))
                min_slab_boxes = min(lp.n_active, 3 * plane_sz)
                k_lim = min(
                    k_lim,
                    max(
                        1,
                        self.max_workspace_bytes
                        // max(1, 3 * min_slab_boxes * box_pw_b),
                    ),
                )
            elif lp.slabs is None and lp.csr_chunks is None:
                k_lim = min(
                    k_lim,
                    max(
                        1,
                        self.max_workspace_bytes
                        // max(1, 3 * lp.n_active * box_pw_b),
                    ),
                )
        return max(1, k_lim)

    def _build_pw_level_common(
        self,
        queue: cl.CommandQueue,
        k_1d: np.ndarray,
        w_1d: np.ndarray,
        b_ell: float,
        eval_fn: Callable[[tuple[np.ndarray, ...]], np.ndarray],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        pyopencl.array.Array,
        tuple[pyopencl.array.Array, ...],
        tuple[pyopencl.array.Array, ...],
        np.ndarray,
    ]:
        """Shared PW symbol & cached 1D Proxy2PW/PW2Proxy matrix builder for
        root/diff levels.
        """
        k_last, w_last = _try_hermitian_halfspace_axis(
            k_1d,
            w_1d,
            is_complex=self.is_complex,
            dim=self.dim,
            n_out=self.n_out,
            n_in=self.n_in,
            eval_probe=eval_fn,
        )
        k_axes = (*([k_1d] * (self.dim - 1)), k_last)
        w_axes = (*([w_1d] * (self.dim - 1)), w_last)
        pw_shape = tuple(int(k.size) for k in k_axes)

        k_grids = tuple(np.meshgrid(*k_axes, indexing="ij"))
        w_nd = np.prod(np.stack(np.meshgrid(*w_axes, indexing="ij"), axis=0), axis=0)
        sym = _normalize_kernel_eval(
            eval_fn(k_grids), self.n_out, self.n_in, pw_shape
        )
        sym_weighted = sym * w_nd[None, None, ...]
        zero_val = np.sum(sym_weighted, axis=tuple(range(2, 2 + self.dim)))
        if not self.is_complex:
            zero_val = np.real(zero_val)

        sym_dtype = (
            self.complex_dtype if np.iscomplexobj(sym_weighted) else self.real_dtype
        )
        sym_dev = _upload_host(
            queue, np.ascontiguousarray(sym_weighted, dtype=sym_dtype)
        )

        m_p2pw_dev, m_pw2p_dev = _cached_p2pw_1d_dev(
            queue, k_1d, b_ell, self.n_proxy, self.proxy_basis, self.complex_dtype
        )
        m_p2pw_last_dev, m_pw2p_last_dev = (
            (m_p2pw_dev, m_pw2p_dev)
            if k_last is k_1d
            else _cached_p2pw_1d_dev(
                queue,
                k_last,
                b_ell,
                self.n_proxy,
                self.proxy_basis,
                self.complex_dtype,
            )
        )
        sym_real_mats = (
            _cached_sym_pw_real_mats_dev(
                queue,
                k_1d,
                k_last,
                b_ell,
                self.n_proxy,
                self.proxy_basis,
                self.real_dtype,
            )
            if (self.dim == 3 and not self.is_complex and k_last is not k_1d)
            else None
        )
        return (
            k_1d,
            k_last,
            sym_dev,
            (*([m_p2pw_dev] * (self.dim - 1)), m_p2pw_last_dev),
            (*([m_pw2p_dev] * (self.dim - 1)), m_pw2p_last_dev),
            np.asarray(zero_val),
            sym_real_mats,
        )

    def _build_root_pw_plan(
        self, queue: cl.CommandQueue, proxy_nodes: np.ndarray
    ) -> Any:
        """Precompute root smooth kernel :math:`G_{\\mathrm{root}}` device plan."""
        _ = proxy_nodes
        b0 = self.root_extent
        k_1d, w_1d, win_r = _resolve_plan_pw_grid(
            self.plan, self.dim, 0, b0, is_root=True
        )
        k_1d, k_last, sym_dev, p2pw_mats, pw2p_mats, zero_val, sym_real_mats = (
            self._build_pw_level_common(
                queue,
                k_1d,
                w_1d,
                b0,
                lambda kg: self.kernel.eval_root_fourier(
                    kg, self.sigma_levels[0], win_r
                ),
            )
        )
        shift_one_full = _cached_shift_one_dev(
            queue, int(k_1d.size), self.complex_dtype
        )
        shift_one_last = (
            shift_one_full
            if k_last is k_1d
            else _cached_shift_one_dev(queue, int(k_last.size), self.complex_dtype)
        )
        zero_1_dev = _const_i32_dev(queue, (0,))
        return _LevelPWPlan(
            level=0,
            box_extent=b0,
            n_active=1,
            n_pairs=1,
            active_boxes_host=np.array([0], dtype=np.int32),
            active_boxes_dev=zero_1_dev,
            csr_starts_dev=_const_i32_dev(queue, (0, 1)),
            pair_sbox_dev=zero_1_dev,
            pair_sids_1d_dev=tuple(zero_1_dev for _ in range(self.dim)),
            shifts_1d_dev=(*([shift_one_full] * (self.dim - 1)), shift_one_last),
            symbol_dev=sym_dev,
            proxy2pw_mats_dev=p2pw_mats,
            pw2proxy_mats_dev=pw2p_mats,
            zero_val_host=zero_val,
            sym_real_mats_dev=sym_real_mats,
            active_slice=(0, 1),
        )

    def _build_diff_pw_plan(
        self, queue: cl.CommandQueue, level: int, proxy_nodes: np.ndarray
    ) -> Any:
        """Precompute difference kernel :math:`D_\\ell` device plan at *level*."""
        _ = proxy_nodes
        b_ell = self.root_extent * (0.5**level)
        k_1d, w_1d, _ = _resolve_plan_pw_grid(
            self.plan, self.dim, level, b_ell, is_root=False
        )
        sigma_c, sigma_f = self.sigma_levels[level], self.sigma_levels[level + 1]
        k_1d, k_last, sym_dev, p2pw_mats, pw2p_mats, zero_val, sym_real_mats = (
            self._build_pw_level_common(
                queue,
                k_1d,
                w_1d,
                b_ell,
                lambda kg: self.kernel.eval_diff_fourier(kg, sigma_f, sigma_c),
            )
        )

        shifts_dev, sh_m_full, sh_p_full = _cached_shifts_1d_dev(
            queue, k_1d, b_ell, self.complex_dtype
        )
        if k_last is k_1d:
            shifts_last_dev, sh_m_last, sh_p_last = shifts_dev, sh_m_full, sh_p_full
        else:
            shifts_last_dev, sh_m_last, sh_p_last = _cached_shifts_1d_dev(
                queue, k_last, b_ell, self.complex_dtype
            )

        level_boxes = np.flatnonzero(self.box_levels_host == level).astype(np.int32)
        dir_nbrs = _try_build_directional_neighbors(
            level_boxes, self.box_centers_host, self.is_leaf_host, b_ell
        )
        nbr_minus_dev = has_minus_dev = nbr_plus_dev = has_plus_dev = None
        shifts_minus_dev = shifts_plus_dev = grid_spans = None
        if dir_nbrs is not None:
            active_boxes, grid_spans, nm_list, np_list = dir_nbrs
            n_active = int(active_boxes.size)
            n_pairs = int(math.prod(3 * s - 2 for s in grid_spans))
            csr_starts_dev = _const_i32_dev(queue, (0,))
            pair_sbox_dev = _const_i32_dev(queue, ())
            pair_sids_1d_dev = tuple(
                _const_i32_dev(queue, ()) for _ in range(self.dim)
            )
            nbr_minus_dev, has_minus_dev = _upload_split_neighbors(queue, nm_list)
            nbr_plus_dev, has_plus_dev = _upload_split_neighbors(queue, np_list)
            shifts_minus_dev = (*([sh_m_full] * (self.dim - 1)), sh_m_last)
            shifts_plus_dev = (*([sh_p_full] * (self.dim - 1)), sh_p_last)
            csr_starts = pair_sbox = pair_sids = None
        else:
            active_boxes, csr_starts, pair_sbox, pair_sids = (
                _find_colleagues_at_level(
                    level_boxes, self.box_centers_host, self.is_leaf_host, b_ell
                )
            )
            n_active = int(active_boxes.size)
            n_pairs = int(csr_starts[-1]) if n_active > 0 else 0
            csr_starts_dev = _upload_host(queue, csr_starts)
            pair_sbox_dev = _upload_host(queue, pair_sbox)
            pair_sids_1d_dev = _upload_pair_sids_1d(queue, pair_sids, self.dim)

        return _LevelPWPlan(
            level=level,
            box_extent=b_ell,
            n_active=n_active,
            n_pairs=n_pairs,
            active_boxes_host=active_boxes,
            active_boxes_dev=_const_i32_dev(queue, (0,)),
            csr_starts_dev=csr_starts_dev,
            pair_sbox_dev=pair_sbox_dev,
            pair_sids_1d_dev=pair_sids_1d_dev,
            shifts_1d_dev=(*([shifts_dev] * (self.dim - 1)), shifts_last_dev),
            symbol_dev=sym_dev,
            proxy2pw_mats_dev=p2pw_mats,
            pw2proxy_mats_dev=pw2p_mats,
            zero_val_host=zero_val,
            nbr_minus_dev=nbr_minus_dev,
            has_minus_dev=has_minus_dev,
            nbr_plus_dev=nbr_plus_dev,
            has_plus_dev=has_plus_dev,
            shifts_minus_dev=shifts_minus_dev,
            shifts_plus_dev=shifts_plus_dev,
            grid_spans=grid_spans,
            csr_starts_host=csr_starts,
            pair_sbox_host=pair_sbox,
            pair_shift_ids_host=pair_sids,
            sym_real_mats_dev=sym_real_mats,
        )

    def _finalize_pw_plan(
        self,
        queue: cl.CommandQueue,
        lp_plan: _LevelPWPlan,
        box_to_proxy_slot: np.ndarray,
    ) -> _LevelPWPlan:
        """Remap *lp_plan* to compact proxy slots and precompute memory-bounded
        slabs/chunks.
        """
        if lp_plan.n_active == 0 or lp_plan.n_pairs == 0:
            return lp_plan
        active_slots = np.ascontiguousarray(
            box_to_proxy_slot[lp_plan.active_boxes_host], dtype=np.int32
        )
        active_slots_dev = _upload_host(queue, active_slots)
        active_slice = _detect_contiguous_slot_slice(active_slots)

        n_k = int(math.prod(int(s) for s in lp_plan.symbol_dev.shape[2:]))
        bytes_per_box = (
            max(self.n_in, self.n_out) * n_k * self.complex_dtype.itemsize
        )
        n_pw_tensors = 3
        slabs: tuple[_PWSlabPlan, ...] | None = None
        csr_chunks: tuple[_PWCSRChunkPlan, ...] | None = None

        if (
            n_pw_tensors * lp_plan.n_active * bytes_per_box
            > self.max_workspace_bytes
        ):
            max_boxes = max(
                1, self.max_workspace_bytes // max(1, n_pw_tensors * bytes_per_box)
            )
            if lp_plan.grid_spans is not None and lp_plan.grid_spans[0] >= 2:
                nx, tail_spans = lp_plan.grid_spans[0], lp_plan.grid_spans[1:]
                plane_size = int(math.prod(tail_spans))
                slab_w = max(
                    1, min(nx, max(1, (max_boxes // max(1, plane_size)) - 2))
                )
                if slab_w < nx:
                    slab_list: list[_PWSlabPlan] = []
                    for x0 in range(0, nx, slab_w):
                        x1 = min(nx, x0 + slab_w)
                        h0, h1 = max(0, x0 - 1), min(nx, x1 + 1)
                        inner_offset, inner_count = (
                            (x0 - h0) * plane_size,
                            (x1 - x0) * plane_size,
                        )
                        nm_h, np_h = _build_cartesian_neighbors(
                            (h1 - h0, *tail_spans)
                        )
                        nm_in, np_in = _build_cartesian_neighbors(
                            (x1 - x0, *tail_spans)
                        )
                        nm_s = [
                            np.ascontiguousarray(
                                nm_h[0][inner_offset : inner_offset + inner_count]
                            ),
                            *nm_in[1:],
                        ]
                        np_s = [
                            np.ascontiguousarray(
                                np_h[0][inner_offset : inner_offset + inner_count]
                            ),
                            *np_in[1:],
                        ]
                        nm_safe_dev, nm_has_dev = _upload_split_neighbors(
                            queue, nm_s
                        )
                        np_safe_dev, np_has_dev = _upload_split_neighbors(
                            queue, np_s
                        )
                        tgt_slots_h = np.ascontiguousarray(
                            active_slots[x0 * plane_size : x1 * plane_size]
                        )
                        slab_list.append(
                            _PWSlabPlan(
                                halo_proxy_slots_dev=_upload_host(
                                    queue,
                                    np.ascontiguousarray(
                                        active_slots[
                                            h0 * plane_size : h1 * plane_size
                                        ]
                                    ),
                                ),
                                tgt_proxy_slots_dev=_upload_host(queue, tgt_slots_h),
                                inner_offset=inner_offset,
                                inner_count=inner_count,
                                nbr_self_0_dev=_upload_host(
                                    queue,
                                    np.arange(
                                        inner_offset,
                                        inner_offset + inner_count,
                                        dtype=np.int32,
                                    ),
                                ),
                                nbr_minus_dev=nm_safe_dev,
                                has_minus_dev=nm_has_dev,
                                nbr_plus_dev=np_safe_dev,
                                has_plus_dev=np_has_dev,
                                halo_start=h0,
                                halo_stop=h1,
                                plane_size=plane_size,
                                tgt_slice=_detect_contiguous_slot_slice(tgt_slots_h),
                            )
                        )
                    slabs = tuple(slab_list)
            elif (
                lp_plan.nbr_minus_dev is None
                and lp_plan.csr_starts_host is not None
                and lp_plan.pair_sbox_host is not None
                and lp_plan.pair_shift_ids_host is not None
            ):
                starts_h, sbox_h, sids_h = (
                    lp_plan.csr_starts_host,
                    lp_plan.pair_sbox_host,
                    lp_plan.pair_shift_ids_host,
                )
                tensor_budget = max(
                    1, self.max_workspace_bytes // max(1, bytes_per_box)
                )
                chunk_ranges: list[tuple[int, int]] = []
                t0 = 0
                while t0 < lp_plan.n_active:
                    src_set: set[int] = set()
                    t1 = t0
                    while t1 < lp_plan.n_active:
                        row_srcs = sbox_h[
                            int(starts_h[t1]) : int(starts_h[t1 + 1])
                        ].tolist()
                        cand_n_src = len(src_set) + sum(
                            1 for sid in row_srcs if sid not in src_set
                        )
                        cand_n_tgt = (t1 - t0) + 1
                        if (
                            t1 > t0
                            and max(
                                2 * cand_n_src,
                                cand_n_src + cand_n_tgt,
                                2 * cand_n_tgt,
                            )
                            > tensor_budget
                        ):
                            break
                        src_set.update(row_srcs)
                        t1 += 1
                    chunk_ranges.append((t0, t1))
                    t0 = t1

                if len(chunk_ranges) > 1:
                    chunk_list: list[_PWCSRChunkPlan] = []
                    for t0, t1 in chunk_ranges:
                        p0, p1 = int(starts_h[t0]), int(starts_h[t1])
                        local_starts = (starts_h[t0 : t1 + 1] - p0).astype(np.int32)
                        sub_sbox, sub_sids = sbox_h[p0:p1], sids_h[p0:p1]
                        if sub_sbox.size > 0:
                            u_src, inv = np.unique(sub_sbox, return_inverse=True)
                            src_slots, local_sbox = (
                                active_slots[u_src],
                                inv.astype(np.int32),
                            )
                        else:
                            src_slots = np.zeros(1, dtype=np.int32)
                            local_sbox = np.empty(0, dtype=np.int32)
                            sub_sids = np.empty((0, self.dim), dtype=np.int32)
                        chunk_list.append(
                            _PWCSRChunkPlan(
                                src_proxy_slots_dev=_upload_host(
                                    queue,
                                    np.ascontiguousarray(src_slots, dtype=np.int32),
                                ),
                                tgt_proxy_slots_dev=_upload_host(
                                    queue,
                                    np.ascontiguousarray(
                                        active_slots[t0:t1], dtype=np.int32
                                    ),
                                ),
                                csr_starts_dev=_upload_host(
                                    queue,
                                    np.ascontiguousarray(
                                        local_starts, dtype=np.int32
                                    ),
                                ),
                                pair_sbox_dev=_upload_host(
                                    queue,
                                    np.ascontiguousarray(local_sbox, dtype=np.int32),
                                ),
                                pair_sids_1d_dev=_upload_pair_sids_1d(
                                    queue, sub_sids, self.dim
                                ),
                            )
                        )
                    csr_chunks = tuple(chunk_list)

        return replace(
            lp_plan,
            active_boxes_dev=active_slots_dev,
            slabs=slabs,
            csr_chunks=csr_chunks,
            active_slice=active_slice,
        )

    def _eval_local_direct(self, charges_tree_host: np.ndarray) -> np.ndarray:
        """Evaluate List 1 local residual :math:`G_{\\mathrm{local}}` directly on
        host.
        """
        out_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        out = np.zeros((self.n_out, self.n_pts), dtype=out_dtype)
        pts = self.tree_sources_host
        leaf_levels = self.box_levels_host[self.leaf_boxes_host]
        gidx = self.leaf_gather_idx_host
        diag = np.arange(self.n_q)

        for lt, ls in self.list1_leaf_pairs:
            t_ids, s_ids = gidx[lt], gidx[ls]
            lev_max = max(int(leaf_levels[lt]), int(leaf_levels[ls]))
            sigma = self.sigma_levels[lev_max]
            r_vec = pts[:, t_ids, None] - pts[:, None, s_ids]
            is_self = lt == ls and self.exclude_self
            if is_self:
                r_vec = r_vec.copy()
                r_vec[0, diag, diag] = 1.0
            k_raw = self.kernel.eval_local_residual(
                r_vec.reshape(self.dim, -1), sigma
            )
            k_mat = (
                _normalize_kernel_eval(
                    k_raw, self.n_out, self.n_in, (self.n_q * self.n_q,)
                )
                .reshape(self.n_out, self.n_in, self.n_q, self.n_q)
                .astype(out_dtype, copy=is_self)
            )
            if is_self:
                k_mat[:, :, diag, diag] = -self.w_smooth_at_zero[lev_max].astype(
                    out_dtype, copy=False
                )[:, :, None]
            out[:, t_ids] += np.einsum(
                "oijm,im->oj", k_mat, charges_tree_host[:, s_ids]
            )
        return out

    def _eval_local_direct_batch(self, charges_tree_host: np.ndarray) -> np.ndarray:
        """Evaluate batched multi-RHS List 1 local residual directly on host."""
        n_rhs = int(charges_tree_host.shape[0])
        out_dtype = self.complex_dtype if self.is_complex else self.real_dtype
        out = np.zeros((n_rhs, self.n_out, self.n_pts), dtype=out_dtype)
        pts = self.tree_sources_host
        leaf_levels = self.box_levels_host[self.leaf_boxes_host]
        gidx = self.leaf_gather_idx_host
        diag = np.arange(self.n_q)

        for lt, ls in self.list1_leaf_pairs:
            t_ids, s_ids = gidx[lt], gidx[ls]
            lev_max = max(int(leaf_levels[lt]), int(leaf_levels[ls]))
            sigma = self.sigma_levels[lev_max]
            r_vec = pts[:, t_ids, None] - pts[:, None, s_ids]
            is_self = lt == ls and self.exclude_self
            if is_self:
                r_vec = r_vec.copy()
                r_vec[0, diag, diag] = 1.0
            k_raw = self.kernel.eval_local_residual(
                r_vec.reshape(self.dim, -1), sigma
            )
            k_mat = (
                _normalize_kernel_eval(
                    k_raw, self.n_out, self.n_in, (self.n_q * self.n_q,)
                )
                .reshape(self.n_out, self.n_in, self.n_q, self.n_q)
                .astype(out_dtype, copy=is_self)
            )
            if is_self:
                k_mat[:, :, diag, diag] = -self.w_smooth_at_zero[lev_max].astype(
                    out_dtype, copy=False
                )[:, :, None]
            out[:, :, t_ids] += np.einsum(
                "oijm,rim->roj", k_mat, charges_tree_host[:, :, s_ids]
            )
        return out

    def _coerce_to_tree_dev(
        self,
        arr: pyopencl.array.Array | np.ndarray,
        *,
        in_tree_order: bool,
        expected_shape: tuple[int, ...],
        target_dtype: np.dtype,
        local_dtype: np.dtype | None,
        tf: str,
        alloc: Any,
        name: str,
        flatten_1d: bool = False,
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array | None]:
        """Coerce host/device array to tree-ordered device buffer (plus optional
        mixed-FP64 copy).
        """
        _, cla = _require_pyopencl()
        queue = self.queue
        need_local = local_dtype is not None and local_dtype != target_dtype

        def _maybe_flat(a: pyopencl.array.Array) -> pyopencl.array.Array:
            return a.reshape(self.n_pts) if flatten_1d else a

        if isinstance(arr, cla.Array):
            if flatten_1d:
                if arr.size != self.n_pts:
                    raise ValueError(f"{name} size {arr.size} != {self.n_pts}")
            elif arr.shape != expected_shape:
                raise ValueError(f"{name} shape {arr.shape} != {expected_shape}")
            if in_tree_order:
                arr_c = ensure_contiguous_device(queue, arr)
                loc_dev = (
                    _maybe_flat(
                        arr_c
                        if np.dtype(arr_c.dtype) == local_dtype
                        else arr_c.with_queue(queue).astype(local_dtype, queue=queue)
                    )
                    if need_local
                    else None
                )
                work_dev = _maybe_flat(
                    arr_c
                    if np.dtype(arr_c.dtype) == target_dtype
                    else arr_c.with_queue(queue).astype(target_dtype, queue=queue)
                )
                return work_dev, loc_dev
            if self.n_pts < (1 << 31):
                arr_2d = (
                    ensure_contiguous_device(queue, arr).reshape(1, self.n_pts)
                    if flatten_1d
                    else arr
                )
                if need_local:
                    assert local_dtype is not None
                    loc_2d, _ = self._permute_channels_device(
                        arr_2d,
                        self._get_user_source_ids_dev(),
                        out_dtype=local_dtype,
                        transform=tf,
                        allocator=alloc,
                    )
                    loc_dev = _maybe_flat(loc_2d)
                    work_dev = loc_dev.with_queue(queue).astype(
                        target_dtype, queue=queue
                    )
                    return work_dev, loc_dev
                work_2d, _ = self._permute_channels_device(
                    arr_2d,
                    self._get_user_source_ids_dev(),
                    out_dtype=target_dtype,
                    transform=tf,
                    allocator=alloc,
                )
                return _maybe_flat(work_2d), None
            arr_np = arr.get(queue=queue)
            arr_np = (
                arr_np.ravel()[self.user_source_ids_host]
                if flatten_1d
                else arr_np[:, self.user_source_ids_host]
            )
        else:
            arr_np = np.asarray(arr)
            if flatten_1d:
                arr_np = arr_np.ravel()
                if arr_np.size != self.n_pts:
                    raise ValueError(f"{name} size {arr_np.size} != {self.n_pts}")
                if not in_tree_order:
                    arr_np = arr_np[self.user_source_ids_host]
            else:
                if arr_np.shape != expected_shape:
                    raise ValueError(
                        f"{name} shape {arr_np.shape} != {expected_shape}"
                    )
                if not in_tree_order:
                    arr_np = arr_np[:, self.user_source_ids_host]

        loc_dev = (
            cla.to_device(queue, np.ascontiguousarray(arr_np, dtype=local_dtype))
            if need_local
            else None
        )
        work_dev = cla.to_device(
            queue, np.ascontiguousarray(arr_np, dtype=target_dtype)
        )
        return work_dev, loc_dev

    def _fill_shards_zero(
        self,
        shards: tuple[pyopencl.array.Array, ...],
        scale_shards: tuple[pyopencl.array.Array, ...] | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Zero-fill proxy buffer shards (and optional FP16 scale shards)."""
        cl, _ = _require_pyopencl()
        evts = list(wait_for)
        for shard in shards:
            shard.fill(0, queue=self.queue)
            evts.extend(getattr(shard, "events", ()))
        if scale_shards is not None:
            for sc in scale_shards:
                sc.fill(np.float32(0.0), queue=self.queue)
                evts.extend(getattr(sc, "events", ()))
        return cl.enqueue_marker(self.queue, wait_for=evts or None)

    def _load_leaf_chunk(
        self,
        charges_tree_dev: pyopencl.array.Array,
        weights_tree_dev: pyopencl.array.Array | None,
        gidx_slice: pyopencl.array.Array,
        leaf_pos_slice: pyopencl.array.Array | None,
        leaf_f16: tuple[pyopencl.array.Array, pyopencl.array.Array] | None,
        *,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Gather a leaf chunk (unpacking from FP16 storage if active) and apply
        weights.
        """
        cl, _ = _require_pyopencl()
        queue = self.queue
        if leaf_f16 is not None and leaf_pos_slice is not None:
            bits_src, scales_src = leaf_f16
            f_out, ev_u = gather_unpack_fp16_boxes(
                queue,
                bits_src,
                scales_src,
                leaf_pos_slice,
                accumulate=False,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            if weights_tree_dev is not None:
                w_sub, ev_w = gather_leaf_particles(
                    queue,
                    weights_tree_dev.reshape(1, self.n_pts),
                    gidx_slice,
                    weights_dev=None,
                    transform=tf,
                    wait_for=[ev_u],
                    allocator=alloc,
                )
                f_out.add_event(ev_u)
                w_sub.add_event(ev_w)
                if int(f_out.shape[1]) == 1:
                    f_out *= w_sub
                else:
                    w_q = w_sub[:, 0, :]
                    for ch_i in range(int(f_out.shape[1])):
                        f_out[:, ch_i, :] *= w_q
                ev_u = cl.enqueue_marker(
                    queue, wait_for=[ev_w, *getattr(f_out, "events", ())]
                )
                del w_sub
            return f_out, ev_u
        return gather_leaf_particles(
            queue,
            charges_tree_dev,
            gidx_slice,
            weights_dev=weights_tree_dev,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )

    def _use_sym_pw_3d(self, lp_plan: _LevelPWPlan, tf: str) -> bool:
        """Return ``True`` when *lp_plan* should use even/odd symmetric 3D PW
        kernels.
        """
        if lp_plan.sym_real_mats_dev is None or self.dim != 3 or self.is_complex:
            return False
        tf_kind, _ = resolve_transform_kind(self.queue, tf)
        return not (tf_kind == "gpu" and self.n_proxy < 16)

    def _eval_proxy2pw(
        self,
        src_proxy: pyopencl.array.Array,
        lp_plan: _LevelPWPlan,
        *,
        out_pw_dev: pyopencl.array.Array | None = None,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Transform proxy boxes to plane-wave coefficients using symmetric fast path
        if eligible.
        """
        if self._use_sym_pw_3d(lp_plan, tf):
            assert lp_plan.sym_real_mats_dev is not None
            c_fwd, s_fwd, c_fwd_t, s_fwd_t = lp_plan.sym_real_mats_dev[:4]
            pw_shape = (
                int(lp_plan.symbol_dev.shape[2]),
                int(lp_plan.symbol_dev.shape[3]),
                int(lp_plan.symbol_dev.shape[4]),
            )
            return dmk_sym_proxy2pw_3d(
                self.queue,
                src_proxy,
                c_fwd,
                s_fwd,
                c_fwd_t,
                s_fwd_t,
                pw_shape=pw_shape,
                out_pw_dev=out_pw_dev,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
        return tensor_contract_nd(
            self.queue,
            src_proxy,
            lp_plan.proxy2pw_mats_dev,
            out_dev=out_pw_dev,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )

    def _eval_pw2proxy(
        self,
        loc_pw: pyopencl.array.Array,
        lp_plan: _LevelPWPlan,
        *,
        out_dev: pyopencl.array.Array | None = None,
        accumulate: bool = False,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Transform plane-wave locals to proxy boxes using symmetric fast path if
        eligible.
        """
        if self._use_sym_pw_3d(lp_plan, tf):
            assert lp_plan.sym_real_mats_dev is not None
            c_inv_t, s_inv_t, c_half, s_half = lp_plan.sym_real_mats_dev[4:8]
            return dmk_sym_pw2proxy_3d(
                self.queue,
                loc_pw,
                c_inv_t,
                s_inv_t,
                c_half,
                s_half,
                n_proxy=self.n_proxy,
                out_dev=out_dev,
                accumulate=accumulate,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
        return tensor_contract_nd(
            self.queue,
            loc_pw,
            lp_plan.pw2proxy_mats_dev,
            out_dev=out_dev,
            out_dtype=self.proxy_dtype,
            accumulate=accumulate,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )

    def _octant_coarsen_3d(
        self,
        in_oct: pyopencl.array.Array,
        mat_dev: pyopencl.array.Array,
        n_in_ax: int,
        n_out_ax: int,
        *,
        out_dev: pyopencl.array.Array | None = None,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Tree-factored 3D octant coarsening ``(nb, ch, 2, n_in, 2, n_in, 2, n_in)
        -> (nb, ch, n_out^3)``.
        """
        n_b, n_ch = int(in_oct.shape[0]), int(in_oct.shape[1])
        mat_t_dev = getattr(mat_dev, "_vol_cached_t_dev", None)
        t0, evt = dmk_real_contract_axis(
            self.queue,
            in_oct,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            4 * n_in_ax * n_in_ax,
            2 * n_in_ax,
            n_out_ax,
            1,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        t1, evt = dmk_real_contract_axis(
            self.queue,
            t0,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            2 * n_in_ax,
            2 * n_in_ax,
            n_out_ax,
            n_out_ax,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del t0
        out_arr, evt = dmk_real_contract_axis(
            self.queue,
            t1,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            1,
            2 * n_in_ax,
            n_out_ax,
            n_out_ax * n_out_ax,
            out_dev=None
            if out_dev is None
            else out_dev.reshape(n_b * n_ch, 1, n_out_ax, n_out_ax * n_out_ax),
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del t1
        res = (
            out_dev
            if out_dev is not None
            else out_arr.reshape(n_b, n_ch, n_out_ax, n_out_ax, n_out_ax)
        )
        attach_event(res, evt)
        return res, evt

    def _octant_refine_3d(
        self,
        in_parent: pyopencl.array.Array,
        mat_dev: pyopencl.array.Array,
        n_in_ax: int,
        n_out_ax: int,
        *,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Tree-factored 3D octant refinement ``(nb, ch, n_in^3) -> (nb, ch, 2,
        n_out, 2, n_out, 2, n_out)``.
        """
        n_b, n_ch = int(in_parent.shape[0]), int(in_parent.shape[1])
        mat_t_dev = getattr(mat_dev, "_vol_cached_t_dev", None)
        t0, evt = dmk_real_contract_axis(
            self.queue,
            in_parent,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            1,
            n_in_ax,
            2 * n_out_ax,
            n_in_ax * n_in_ax,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        t1, evt = dmk_real_contract_axis(
            self.queue,
            t0,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            2 * n_out_ax,
            n_in_ax,
            2 * n_out_ax,
            n_in_ax,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del t0
        t2, evt = dmk_real_contract_axis(
            self.queue,
            t1,
            mat_dev,
            mat_t_dev,
            n_b * n_ch,
            4 * n_out_ax * n_out_ax,
            n_in_ax,
            2 * n_out_ax,
            1,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del t1
        res = t2.reshape(n_b, n_ch, 2, n_out_ax, 2, n_out_ax, 2, n_out_ax)
        attach_event(res, evt)
        return res, evt

    def _run_pw_pass(
        self,
        src_slots: pyopencl.array.Array,
        tgt_slots: pyopencl.array.Array,
        lp_plan: _LevelPWPlan,
        translate_fn: Callable[
            [pyopencl.array.Array, cl.Event], tuple[pyopencl.array.Array, cl.Event]
        ],
        *,
        src_slice: tuple[int, int] | None = None,
        tgt_slice: tuple[int, int] | None = None,
        accumulate_tgt: bool = True,
        tf: str,
        alloc: Any,
        evt: cl.Event,
    ) -> cl.Event:
        """Execute Gather -> Proxy2PW -> Translate -> PW2Proxy -> Scatter for one PW
        pass.
        """
        direct_raw = len(self._proxy_q_shards) == 1 and not self._use_fp16_storage
        if direct_raw and src_slice is not None:
            src_proxy = self._proxy_q_shards[0][src_slice[0] : src_slice[1]]
            owned_src = False
        else:
            src_proxy, evt = self._gather_proxy(
                self._proxy_q_shards,
                src_slots,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            owned_src = True
        src_pw, evt = self._eval_proxy2pw(
            src_proxy, lp_plan, tf=tf, alloc=alloc, evt=evt
        )
        if owned_src:
            del src_proxy
        loc_pw, evt = translate_fn(src_pw, evt)
        del src_pw
        if direct_raw and tgt_slice is not None:
            _, evt = self._eval_pw2proxy(
                loc_pw,
                lp_plan,
                out_dev=self._proxy_u_shards[0][tgt_slice[0] : tgt_slice[1]],
                accumulate=accumulate_tgt,
                tf=tf,
                alloc=alloc,
                evt=evt,
            )
            del loc_pw
            return evt
        loc_proxy, evt = self._eval_pw2proxy(
            loc_pw, lp_plan, tf=tf, alloc=alloc, evt=evt
        )
        del loc_pw
        evt = self._scatter_proxy(
            loc_proxy,
            tgt_slots,
            self._proxy_u_shards,
            accumulate=accumulate_tgt,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del loc_proxy
        return evt
