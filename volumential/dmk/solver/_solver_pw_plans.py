# SPDX-License-Identifier: MIT
"""Plane-wave plan construction and backend-agnostic low-level DMK ops."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from volumential._runtime.device import (
    attach_event,
    ensure_contiguous_device,
    resolve_transform_kind,
    to_host,
)
from volumential._runtime.native_c_backend import (
    gather_channels_1d_native_c,
    gather_leaf_particles_native_c,
    gather_unpack_fp16_boxes_native_c,
    per_box_rescale_native_c,
    scatter_add_leaf_particles_native_c,
    tensor_contract_nd_native_c,
)
from volumential._runtime.precision import per_box_rescale_device
from volumential._runtime.tensor_ops import (
    gather_leaf_particles,
    gather_unpack_fp16_boxes,
    scatter_add_leaf_particles,
    tensor_contract_nd,
)
from volumential.dmk._native_c._kernels import _alloc_buf, _octant_knl
from volumential.dmk._native_c._ops import (
    dmk_real_contract_axis_native_c,
    dmk_sym_proxy2pw_3d_native_c,
    dmk_sym_pw2proxy_3d_native_c,
)
from volumential.dmk.fast_ops import (
    dmk_gather_octant_leaves_3d,
    dmk_gather_octants_3d,
    dmk_real_contract_axis,
    dmk_scatter_octant_leaves_3d,
    dmk_scatter_octants_3d,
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
    _is_cl_array,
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


class _DMKSolverPWPlansBase(_DMKSolverShardsBase):
    """Plane-wave plan construction, slabs, direct List 1, and tensor ops."""

    def _build_precision_sibling(self, target_mode: str, target_dt: type) -> Self:
        """Build a sibling solver in *target_mode* (``'fp32'`` or ``'fp64'``)."""
        fb_loc = self.local_evaluator
        if (
            fb_loc is not None
            and type(fb_loc).__name__ == "BoxDMKLocalEvaluator"
            and getattr(fb_loc, "real_dtype", np.dtype(target_dt))
            != np.dtype(target_dt)
        ):
            fb_loc = type(fb_loc)(
                self._exec_queue, self.tree, self.kernel, self.plan,
                trav=self.trav, q_order=self.q_order,
                transform=getattr(fb_loc, "transform", "auto"),
                periodic=self.periodic, dtype=target_dt,
            )
        return type(self)(
            self.queue, self.tree, self.kernel, self.plan, trav=self.trav,
            q_order=self.q_order, n_proxy=self.n_proxy, transform=self.transform,
            local_evaluator=fb_loc, exclude_self=self.exclude_self,
            volume_projection=self.volume_projection, periodic=self.periodic,
            precision=target_mode,
            precision_policy=(
                self.precision_policy if target_mode == "fp32" else None
            ),
            max_workspace_bytes=self._user_max_workspace_bytes,
            backend=self.backend,
        )

    def _get_fp32_fallback_solver(self) -> Self:
        """Lazily build and cache an FP32 solver for dynamic-range fallback."""
        if self._fp32_fallback_solver is None:
            self._fp32_fallback_solver = self._build_precision_sibling(
                "fp32", np.float32
            )
        return self._fp32_fallback_solver

    def _get_fp64_trace_ref_solver(self) -> Self:
        """Lazily build and cache an FP64 reference solver for precision tracing."""
        if self._fp64_trace_ref_solver is None:
            self._fp64_trace_ref_solver = self._build_precision_sibling(
                "fp64", np.float64
            )
        return self._fp64_trace_ref_solver

    def free_workspace(self) -> None:
        """Release pooled temporary buffers held by this solver."""
        self._batch_proxy_cache = None
        if self._mem_pool is not None:
            self._mem_pool.free_held()
        if self._host_scratch is not None:
            self._host_scratch.clear()

    def _get_batch_proxy_shards(
        self, k_batch: int
    ) -> tuple[
        tuple[Any, ...],
        tuple[Any, ...],
        tuple[Any, ...] | None,
        tuple[Any, ...] | None,
    ]:
        """Return (and cache) proxy shards sized for *k_batch* RHSs."""
        if k_batch == 1:
            return (
                self._proxy_q_shards, self._proxy_u_shards,
                self._proxy_q_scales, self._proxy_u_scales,
            )
        if (
            self._batch_proxy_cache is not None
            and self._batch_proxy_cache[0] == k_batch
        ):
            return self._batch_proxy_cache[1:]
        self._batch_proxy_cache = None
        _, cla = _require_pyopencl()
        q, psh = self._exec_queue, (self.n_proxy,) * self.dim
        dt = np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        cnts = [int(a.shape[0]) for a in self._proxy_q_shards]
        nci, nco = k_batch * self.n_in, k_batch * self.n_out
        mp = self._mem_pool
        q_sh = tuple(cla.empty(q, (c, nci, *psh), dt, allocator=mp) for c in cnts)
        u_sh = tuple(cla.empty(q, (c, nco, *psh), dt, allocator=mp) for c in cnts)
        q_sc = (
            tuple(cla.empty(q, (c, nci), np.float32, allocator=mp) for c in cnts)
            if self._use_fp16_storage else None
        )
        u_sc = (
            tuple(cla.empty(q, (c, nco), np.float32, allocator=mp) for c in cnts)
            if self._use_fp16_storage else None
        )
        self._batch_proxy_cache = (k_batch, q_sh, u_sh, q_sc, u_sc)
        return q_sh, u_sh, q_sc, u_sc

    def _build_slabs(
        self, queue: cl.CommandQueue | None, active_slots: np.ndarray,
        grid_spans: tuple[int, ...], slab_w: int,
    ) -> tuple[_PWSlabPlan, ...]:
        """Build axis-0 directional PW slabs (free-space or periodic)."""
        nx, tail = grid_spans[0], grid_spans[1:]
        pl_sz, slabs = int(math.prod(tail)), []
        for x0 in range(0, nx, slab_w):
            x1 = min(nx, x0 + slab_w)
            in_cnt = (x1 - x0) * pl_sz
            nm_in, np_in = _build_cartesian_neighbors(
                (x1 - x0, *tail), periodic=self.periodic
            )
            if self.periodic:
                planes = ((x0 - 1) % nx, *range(x0, x1), x1 % nx)
                halo_h = np.ascontiguousarray(
                    np.concatenate([
                        active_slots[p * pl_sz : (p + 1) * pl_sz] for p in planes
                    ]),
                    dtype=np.int32,
                )
                in_off, h0, h1 = pl_sz, -1, -1
                nm_0 = np.arange(0, in_cnt, dtype=np.int32)
                np_0 = np.arange(2 * pl_sz, 2 * pl_sz + in_cnt, dtype=np.int32)
            else:
                h0, h1 = max(0, x0 - 1), min(nx, x1 + 1)
                in_off = (x0 - h0) * pl_sz
                halo_h = np.ascontiguousarray(
                    active_slots[h0 * pl_sz : h1 * pl_sz], dtype=np.int32
                )
                nm_h, np_h = _build_cartesian_neighbors(
                    (h1 - h0, *tail), periodic=False
                )
                nm_0 = np.ascontiguousarray(nm_h[0][in_off : in_off + in_cnt])
                np_0 = np.ascontiguousarray(np_h[0][in_off : in_off + in_cnt])
            nm_s, nm_f = _upload_split_neighbors(queue, [nm_0, *nm_in[1:]])
            np_s, np_f = _upload_split_neighbors(queue, [np_0, *np_in[1:]])
            tgt_h = np.ascontiguousarray(
                active_slots[x0 * pl_sz : x1 * pl_sz], dtype=np.int32
            )
            self_0 = np.arange(in_off, in_off + in_cnt, dtype=np.int32)
            slabs.append(_PWSlabPlan(
                _upload_host(queue, halo_h), _upload_host(queue, tgt_h),
                in_off, in_cnt, _upload_host(queue, self_0),
                nm_s, nm_f, np_s, np_f, h0, h1, pl_sz,
                _detect_contiguous_slot_slice(tgt_h),
            ))
        return tuple(slabs)

    def _get_batch_slabs(
        self, lp: _LevelPWPlan, n_rhs: int
    ) -> tuple[_PWSlabPlan, ...] | None:
        """Build (and cache) axis-0 slabs for a directional level under batch."""
        if lp.slabs is not None:
            return lp.slabs
        if lp.grid_spans is None or lp.grid_spans[0] < 2:
            return None
        bpb = (
            n_rhs * max(self.n_in, self.n_out)
            * int(math.prod(int(s) for s in lp.symbol_dev.shape[2:]))
            * self.complex_dtype.itemsize
        )
        if 3 * lp.n_active * bpb <= self.max_workspace_bytes:
            return None
        nx, pl_sz = lp.grid_spans[0], int(math.prod(lp.grid_spans[1:]))
        max_b = max(1, self.max_workspace_bytes // max(1, 3 * bpb))
        slab_w = max(1, min(nx, max(1, (max_b // max(1, pl_sz)) - 2)))
        if slab_w >= nx:
            return None
        key = (lp.level, slab_w)
        if key not in self._batch_slab_cache:
            act_h = to_host(self._exec_queue, lp.active_boxes_dev).astype(
                np.int32, copy=False
            )
            self._batch_slab_cache[key] = self._build_slabs(
                self._exec_queue, act_h, lp.grid_spans, slab_w
            )
        return self._batch_slab_cache[key]

    def _choose_k_chunk(self, n_rhs: int, max_k_chunk: int | None = None) -> int:
        """Choose safe multi-RHS batch chunk size respecting device memory."""
        if n_rhs <= 1:
            return 1
        k_lim = (
            min(int(n_rhs), max(1, int(max_k_chunk)))
            if max_k_chunk is not None else int(n_rhs)
        )
        cl, _ = _require_pyopencl()
        dev = getattr(self._exec_queue, "device", None)
        max_a = int(getattr(dev, "max_mem_alloc_size", 0)) if dev is not None else 0
        gmem = int(getattr(dev, "global_mem_size", 0)) if dev is not None else 0
        is_gpu = bool(dev is not None and (dev.type & cl.device_type.GPU))
        dt = np.dtype(np.uint16) if self._use_fp16_storage else self.proxy_dtype
        b_sh = (
            max((int(a.shape[0]) for a in self._proxy_q_shards), default=0)
            * max(self.n_in, self.n_out) * (self.n_proxy**self.dim) * dt.itemsize
        )
        if b_sh > 0:
            if max_a > 0:
                k_lim = min(k_lim, max(1, int(0.65 * max_a) // b_sh))
            bud = (
                max(256 << 20, min(gmem // 4, 4 << 30))
                if (is_gpu and gmem > 0)
                else max(self.max_workspace_bytes, 1 << 30)
            )
            k_lim = min(k_lim, max(1, bud // max(1, 2 * b_sh)))
        for lp in self.diff_pw_plans:
            if lp.n_active == 0 or lp.n_pairs == 0:
                continue
            bp = (
                max(self.n_in, self.n_out)
                * int(math.prod(int(s) for s in lp.symbol_dev.shape[2:]))
                * self.complex_dtype.itemsize
            )
            if lp.grid_spans is not None and lp.grid_spans[0] >= 2:
                n_eff = min(lp.n_active, 3 * int(math.prod(lp.grid_spans[1:])))
                k_lim = min(
                    k_lim,
                    max(1, self.max_workspace_bytes // max(1, 3 * n_eff * bp)),
                )
            elif lp.slabs is None and lp.csr_chunks is None:
                k_lim = min(
                    k_lim,
                    max(
                        1, self.max_workspace_bytes // max(1, 3 * lp.n_active * bp)
                    ),
                )
        return max(1, k_lim)

    def _build_pw_level_common(
        self, queue: cl.CommandQueue | None, k_1d: np.ndarray, w_1d: np.ndarray,
        b_ell: float, eval_fn: Callable[[tuple[np.ndarray, ...]], np.ndarray],
    ) -> tuple[Any, ...]:
        """Shared PW symbol & cached 1D Proxy2PW/PW2Proxy matrix builder."""
        k_last, w_last = _try_hermitian_halfspace_axis(
            k_1d, w_1d, is_complex=self.is_complex, dim=self.dim,
            n_out=self.n_out, n_in=self.n_in, eval_probe=eval_fn,
        )
        k_axes = (*([k_1d] * (self.dim - 1)), k_last)
        w_axes = (*([w_1d] * (self.dim - 1)), w_last)
        pw_sh = tuple(int(k.size) for k in k_axes)
        w_nd = np.prod(np.stack(np.meshgrid(*w_axes, indexing="ij"), axis=0), axis=0)
        sym_w = _normalize_kernel_eval(
            eval_fn(tuple(np.meshgrid(*k_axes, indexing="ij"))),
            self.n_out, self.n_in, pw_sh,
        ) * w_nd[None, None, ...]
        zero_v = np.sum(sym_w, axis=tuple(range(2, 2 + self.dim)))
        sym_dt = self.complex_dtype if np.iscomplexobj(sym_w) else self.real_dtype
        sym_h = np.ascontiguousarray(sym_w, dtype=sym_dt)
        m_fwd, m_inv = _cached_p2pw_1d_dev(
            queue, k_1d, b_ell, self.n_proxy, self.proxy_basis, self.complex_dtype
        )
        m_fwd_l, m_inv_l = (
            (m_fwd, m_inv) if k_last is k_1d
            else _cached_p2pw_1d_dev(
                queue, k_last, b_ell, self.n_proxy, self.proxy_basis,
                self.complex_dtype,
            )
        )
        sym_r = (
            _cached_sym_pw_real_mats_dev(
                queue, k_1d, k_last, b_ell, self.n_proxy, self.proxy_basis,
                self.real_dtype,
            )
            if (self.dim == 3 and not self.is_complex and k_last is not k_1d)
            else None
        )
        z_arr = np.asarray(zero_v if self.is_complex else np.real(zero_v))
        return (
            k_1d, k_last, _upload_host(queue, sym_h), sym_h,
            (*([m_fwd] * (self.dim - 1)), m_fwd_l),
            (*([m_inv] * (self.dim - 1)), m_inv_l),
            z_arr, sym_r,
        )

    def _build_root_pw_plan(
        self, queue: cl.CommandQueue | None, proxy_nodes: np.ndarray
    ) -> _LevelPWPlan:
        """Precompute root smooth kernel plan (free-space or periodic)."""
        _ = proxy_nodes
        b0 = self.root_extent
        k_1d, w_1d, win_r = _resolve_plan_pw_grid(
            self.plan, self.dim, 0, b0, is_root=True
        )
        ev_r = (
            (lambda kg: self.kernel.eval_periodic_root_fourier(  # type: ignore[attr-defined]
                kg, self.sigma_levels[0]
            ))
            if self.periodic
            else (
                lambda kg: self.kernel.eval_root_fourier(
                    kg, self.sigma_levels[0], win_r
                )
            )
        )
        k_1d, k_l, sym_d, sym_h, p2pw_m, pw2p_m, z_v, sym_r = (
            self._build_pw_level_common(queue, k_1d, w_1d, b0, ev_r)
        )
        sh1_f = _cached_shift_one_dev(queue, int(k_1d.size), self.complex_dtype)
        sh1_l = (
            sh1_f if k_l is k_1d
            else _cached_shift_one_dev(queue, int(k_l.size), self.complex_dtype)
        )
        z1 = _const_i32_dev(queue, (0,))
        return _LevelPWPlan(
            0, b0, 1, 1, np.array([0], dtype=np.int32), z1,
            _const_i32_dev(queue, (0, 1)), z1, tuple(z1 for _ in range(self.dim)),
            (*([sh1_f] * (self.dim - 1)), sh1_l), sym_d, p2pw_m, pw2p_m, z_v,
            sym_real_mats_dev=sym_r, active_slice=(0, 1),
            k_axes_host=(*([k_1d] * (self.dim - 1)), k_l), symbol_host=sym_h,
        )

    def _build_diff_pw_plan(
        self, queue: cl.CommandQueue | None, level: int, proxy_nodes: np.ndarray
    ) -> _LevelPWPlan:
        """Precompute difference kernel plan at *level*."""
        _ = proxy_nodes
        b_ell = self.root_extent * (0.5**level)
        k_1d, w_1d, _ = _resolve_plan_pw_grid(
            self.plan, self.dim, level, b_ell, is_root=False
        )
        sc, sf = self.sigma_levels[level], self.sigma_levels[level + 1]
        k_1d, k_l, sym_d, sym_h, p2pw_m, pw2p_m, z_v, sym_r = (
            self._build_pw_level_common(
                queue, k_1d, w_1d, b_ell,
                lambda kg: self.kernel.eval_diff_fourier(kg, sf, sc),
            )
        )
        sh_f, shm_f, shp_f = _cached_shifts_1d_dev(
            queue, k_1d, b_ell, self.complex_dtype
        )
        sh_l, shm_l, shp_l = (
            (sh_f, shm_f, shp_f) if k_l is k_1d
            else _cached_shifts_1d_dev(queue, k_l, b_ell, self.complex_dtype)
        )
        l_boxes = np.flatnonzero(self.box_levels_host == level).astype(np.int32)
        d_nbrs = _try_build_directional_neighbors(
            l_boxes, self.box_centers_host, self.is_leaf_host, b_ell,
            periodic=self.periodic, root_extent=self.root_extent,
        )
        nm = hm = np_ = hp = shm = shp = g_sp = csr_s = p_sb = p_sid = None
        if d_nbrs is not None:
            act_b, g_sp, nm_l, np_l = d_nbrs
            n_act = int(act_b.size)
            n_prs = int(math.prod(
                (3 * s if self.periodic else 3 * s - 2) for s in g_sp
            ))
            csr_d, psb_d = _const_i32_dev(queue, (0,)), _const_i32_dev(queue, ())
            psid_d = tuple(_const_i32_dev(queue, ()) for _ in range(self.dim))
            nm, hm = _upload_split_neighbors(queue, nm_l)
            np_, hp = _upload_split_neighbors(queue, np_l)
            shm = (*([shm_f] * (self.dim - 1)), shm_l)
            shp = (*([shp_f] * (self.dim - 1)), shp_l)
        else:
            act_b, csr_s, p_sb, p_sid = _find_colleagues_at_level(
                l_boxes, self.box_centers_host, self.is_leaf_host, b_ell,
                periodic=self.periodic, root_extent=self.root_extent,
                root_origin=self.box_centers_host[:, 0] - 0.5 * self.root_extent,
            )
            n_act = int(act_b.size)
            n_prs = int(csr_s[-1]) if act_b.size else 0
            csr_d, psb_d = _upload_host(queue, csr_s), _upload_host(queue, p_sb)
            psid_d = _upload_pair_sids_1d(queue, p_sid, self.dim)
        return _LevelPWPlan(
            level, b_ell, n_act, n_prs, act_b, _const_i32_dev(queue, (0,)),
            csr_d, psb_d, psid_d, (*([sh_f] * (self.dim - 1)), sh_l),
            sym_d, p2pw_m, pw2p_m, z_v, nm, hm, np_, hp, shm, shp, g_sp,
            csr_s, p_sb, p_sid, sym_real_mats_dev=sym_r,
            k_axes_host=(*([k_1d] * (self.dim - 1)), k_l), symbol_host=sym_h,
        )

    def _finalize_pw_plan(
        self, queue: cl.CommandQueue | None, lp: _LevelPWPlan, b2p: np.ndarray
    ) -> _LevelPWPlan:
        """Remap *lp* to proxy slots and precompute memory-bounded slabs/chunks."""
        if lp.n_active == 0 or lp.n_pairs == 0:
            return lp
        act_sl = np.ascontiguousarray(b2p[lp.active_boxes_host], dtype=np.int32)
        bpb = (
            max(self.n_in, self.n_out)
            * int(math.prod(int(s) for s in lp.symbol_dev.shape[2:]))
            * self.complex_dtype.itemsize
        )
        slabs = csr_chunks = None
        if 3 * lp.n_active * bpb > self.max_workspace_bytes:
            max_b = max(1, self.max_workspace_bytes // max(1, 3 * bpb))
            if lp.grid_spans is not None and lp.grid_spans[0] >= 2:
                nx, pl_sz = lp.grid_spans[0], int(math.prod(lp.grid_spans[1:]))
                sw = max(1, min(nx, max(1, (max_b // max(1, pl_sz)) - 2)))
                if sw < nx:
                    slabs = self._build_slabs(queue, act_sl, lp.grid_spans, sw)
            elif (
                lp.nbr_minus_dev is None
                and lp.csr_starts_host is not None
                and lp.pair_sbox_host is not None
                and lp.pair_shift_ids_host is not None
            ):
                st_h, sb_h, sid_h = (
                    lp.csr_starts_host, lp.pair_sbox_host, lp.pair_shift_ids_host
                )
                bud = max(1, self.max_workspace_bytes // max(1, bpb))
                ranges, t0 = [], 0
                while t0 < lp.n_active:
                    sset: set[int] = set()
                    t1 = t0
                    while t1 < lp.n_active:
                        row = sb_h[int(st_h[t1]) : int(st_h[t1 + 1])].tolist()
                        ns = len(sset) + sum(1 for x in row if x not in sset)
                        nt = (t1 - t0) + 1
                        if t1 > t0 and max(2 * ns, ns + nt, 2 * nt) > bud:
                            break
                        sset.update(row)
                        t1 += 1
                    ranges.append((t0, t1))
                    t0 = t1
                if len(ranges) > 1:
                    clist = []
                    for t0, t1 in ranges:
                        p0, p1 = int(st_h[t0]), int(st_h[t1])
                        sub_sb, sub_sid = sb_h[p0:p1], sid_h[p0:p1]
                        if sub_sb.size > 0:
                            u_src, inv = np.unique(sub_sb, return_inverse=True)
                            src_sl, loc_sb = act_sl[u_src], inv.astype(np.int32)
                        else:
                            src_sl = np.zeros(1, dtype=np.int32)
                            loc_sb = np.empty(0, dtype=np.int32)
                            sub_sid = np.empty((0, self.dim), dtype=np.int32)
                        st_sub = (st_h[t0 : t1 + 1] - p0).astype(np.int32)
                        clist.append(_PWCSRChunkPlan(
                            _upload_host(queue, np.ascontiguousarray(src_sl)),
                            _upload_host(queue, np.ascontiguousarray(act_sl[t0:t1])),
                            _upload_host(queue, np.ascontiguousarray(st_sub)),
                            _upload_host(queue, np.ascontiguousarray(loc_sb)),
                            _upload_pair_sids_1d(queue, sub_sid, self.dim),
                        ))
                    csr_chunks = tuple(clist)
        return replace(
            lp, active_boxes_dev=_upload_host(queue, act_sl),
            slabs=slabs, csr_chunks=csr_chunks,
            active_slice=_detect_contiguous_slot_slice(act_sl),
        )

    def _periodic_image_shifts_for_pair(
        self, lt: int, ls: int
    ) -> list[tuple[int, ...]]:
        """Return periodic image shift vectors within List 1 distance."""
        if not self.periodic:
            return [(0,) * self.dim]
        bt, bs = self.leaf_boxes_host[lt], self.leaf_boxes_host[ls]
        ct, cs = self.box_centers_host[:, bt], self.box_centers_host[:, bs]
        et = self.root_extent * (0.5 ** int(self.box_levels_host[bt]))
        es = self.root_extent * (0.5 ** int(self.box_levels_host[bs]))
        th = 0.5 * (et + es) + 1e-10 * min(et, es)
        axes = [
            [
                m for m in (-1, 0, 1)
                if abs(float(ct[a] - (cs[a] + m * self.root_extent))) <= th
            ]
            for a in range(self.dim)
        ]
        return list(itertools.product(*axes))

    def _eval_local_direct_impl(
        self, charges_h: np.ndarray, *, is_batch: bool = False, grad: bool = False
    ) -> np.ndarray:
        """Evaluate single-RHS, batched, or gradient List 1 local residual."""
        if grad and not hasattr(self.kernel, "eval_local_residual_grad"):
            raise NotImplementedError(
                f"{type(self.kernel).__name__} lacks eval_local_residual_grad"
            )
        odt = self.complex_dtype if self.is_complex else self.real_dtype
        sh = (
            (self.dim, self.n_out, self.n_pts)
            if grad
            else (
                (int(charges_h.shape[0]), self.n_out, self.n_pts)
                if is_batch else (self.n_out, self.n_pts)
            )
        )
        out = np.zeros(sh, dtype=odt)
        pts = self.tree_sources_host
        l_levs = self.box_levels_host[self.leaf_boxes_host]
        gidx, diag = self.leaf_gather_idx_host, np.arange(self.n_q)
        for lt, ls in self.list1_leaf_pairs:
            t_ids, s_ids = gidx[lt], gidx[ls]
            lmax = max(int(l_levs[lt]), int(l_levs[ls]))
            sig = self.sigma_levels[lmax]
            for m_sh in self._periodic_image_shifts_for_pair(lt, ls):
                sh_v = np.asarray(m_sh, np.float64)[:, None, None] * self.root_extent
                rv = pts[:, t_ids, None] - (pts[:, None, s_ids] + sh_v)
                is_s = lt == ls and all(m == 0 for m in m_sh) and self.exclude_self
                if is_s:
                    rv = rv.copy()
                    rv[0, diag, diag] = 1.0
                if grad:
                    g_fn: Any = self.kernel.eval_local_residual_grad  # type: ignore[attr-defined]
                    g_raw = np.asarray(g_fn(rv.reshape(self.dim, -1), sig))
                    gm = g_raw.reshape(
                        self.dim, self.n_out, self.n_in, self.n_q, self.n_q
                    ).astype(odt, copy=is_s)
                    if is_s:
                        gm[:, :, :, diag, diag] = 0
                    out[:, :, t_ids] += np.einsum(
                        "doijm,im->doj", gm, charges_h[:, s_ids]
                    )
                else:
                    k_raw = _normalize_kernel_eval(
                        self.kernel.eval_local_residual(
                            rv.reshape(self.dim, -1), sig
                        ),
                        self.n_out, self.n_in, (self.n_q * self.n_q,),
                    )
                    km = k_raw.reshape(
                        self.n_out, self.n_in, self.n_q, self.n_q
                    ).astype(odt, copy=is_s)
                    if is_s:
                        if self.periodic:
                            z0 = np.zeros((self.dim, 1), dtype=np.float64)
                            wz = _normalize_kernel_eval(
                                self.kernel.eval_smooth(z0, sig),
                                self.n_out, self.n_in, (1,),
                            )[:, :, 0].astype(odt, copy=False)
                        else:
                            wz = self.w_smooth_at_zero[lmax].astype(odt, copy=False)
                        km[:, :, diag, diag] = -wz[:, :, None]
                    if is_batch:
                        out[:, :, t_ids] += np.einsum(
                            "oijm,rim->roj", km, charges_h[:, :, s_ids]
                        )
                    else:
                        out[:, t_ids] += np.einsum(
                            "oijm,im->oj", km, charges_h[:, s_ids]
                        )
        return out

    def _coerce_to_tree_dev(
        self, arr: Any, *, in_tree_order: bool, expected_shape: tuple[int, ...],
        target_dtype: np.dtype, local_dtype: np.dtype | None, tf: str, alloc: Any,
        name: str, flatten_1d: bool = False,
    ) -> tuple[Any, Any | None]:
        """Coerce host/device array to tree-ordered buffer (+ optional FP64 copy)."""
        need_loc = local_dtype is not None and local_dtype != target_dtype
        if self._is_native_c:
            host = to_host(self.queue, arr) if _is_cl_array(arr) else np.asarray(arr)
            host = host.ravel() if flatten_1d else host
            if host.shape != expected_shape:
                raise ValueError(f"{name} shape {host.shape} != {expected_shape}")
            if not in_tree_order:
                pdt = (
                    (local_dtype or target_dtype)
                    if np.dtype(host.dtype) == np.dtype(np.float16) else host.dtype
                )
                uid = self.user_source_ids_host.astype(
                    self._leaf_idx_dtype, copy=False
                )
                h2 = np.ascontiguousarray(
                    host.reshape(1, -1) if flatten_1d else host, pdt
                )
                dst = _alloc_buf(
                    self._host_scratch, f"in_perm_{name}",
                    (int(h2.shape[0]), uid.size), h2.dtype,
                )
                host = gather_channels_1d_native_c(h2, uid, out=dst)
                if flatten_1d:
                    host = host.ravel()
            return (
                np.ascontiguousarray(host, dtype=target_dtype),
                np.ascontiguousarray(host, dtype=local_dtype) if need_loc else None,
            )

        _, cla = _require_pyopencl()
        q = self._exec_queue
        flat = (lambda a: a.reshape(self.n_pts)) if flatten_1d else (lambda a: a)
        if isinstance(arr, cla.Array):
            bad_sh = (
                (arr.size != self.n_pts)
                if flatten_1d else (arr.shape != expected_shape)
            )
            if bad_sh:
                raise ValueError(f"{name} shape {arr.shape} != {expected_shape}")
            if in_tree_order:
                c = ensure_contiguous_device(q, arr)
                loc = (
                    flat(
                        c if np.dtype(c.dtype) == local_dtype
                        else c.with_queue(q).astype(local_dtype, queue=q)
                    )
                    if need_loc else None
                )
                tgt = flat(
                    c if np.dtype(c.dtype) == target_dtype
                    else c.with_queue(q).astype(target_dtype, queue=q)
                )
                return tgt, loc
            if self.n_pts < (1 << 31):
                a2 = (
                    ensure_contiguous_device(q, arr).reshape(1, self.n_pts)
                    if flatten_1d else arr
                )
                u_dev = self._get_user_source_ids_dev()
                if need_loc:
                    assert local_dtype is not None
                    loc = flat(
                        self._permute_channels_device(
                            a2, u_dev, out_dtype=local_dtype,
                            transform=tf, allocator=alloc,
                        )[0]
                    )
                    return loc.with_queue(q).astype(target_dtype, queue=q), loc
                tgt = flat(
                    self._permute_channels_device(
                        a2, u_dev, out_dtype=target_dtype,
                        transform=tf, allocator=alloc,
                    )[0]
                )
                return tgt, None
            arr_np = arr.get(queue=q)
            u_h = self.user_source_ids_host
            arr_np = arr_np.ravel()[u_h] if flatten_1d else arr_np[:, u_h]
        else:
            arr_np = np.asarray(arr).ravel() if flatten_1d else np.asarray(arr)
            bad_np = (
                (arr_np.size != self.n_pts)
                if flatten_1d else (arr_np.shape != expected_shape)
            )
            if bad_np:
                raise ValueError(f"{name} shape {arr_np.shape} != {expected_shape}")
            if not in_tree_order:
                u_h = self.user_source_ids_host
                arr_np = arr_np[u_h] if flatten_1d else arr_np[:, u_h]
        return (
            cla.to_device(q, np.ascontiguousarray(arr_np, dtype=target_dtype)),
            cla.to_device(q, np.ascontiguousarray(arr_np, dtype=local_dtype))
            if need_loc else None,
        )

    def _tensor_contract_nd(
        self, arr: Any, mats: tuple[Any, ...], *, out_dev: Any | None = None,
        out_dtype: np.dtype | None = None, accumulate: bool = False,
        tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Unified host Native-C / OpenCL ``dim``-dimensional contraction."""
        if self._is_native_c:
            return tensor_contract_nd_native_c(
                arr, mats, out=out_dev, out_dtype=out_dtype, accumulate=accumulate
            ), None
        return tensor_contract_nd(
            self._exec_queue, arr, mats, out_dev=out_dev, out_dtype=out_dtype,
            accumulate=accumulate, transform=tf, wait_for=[evt], allocator=alloc,
        )

    def _gather_leaf_particles(
        self, values: Any, gidx: Any, *, weights: Any | None = None,
        tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Unified host Native-C / OpenCL leaf particle gather."""
        if self._is_native_c:
            res = gather_leaf_particles_native_c(values, gidx, weights=weights)
            return res, None
        return gather_leaf_particles(
            self._exec_queue, values, gidx, weights_dev=weights,
            transform=tf, wait_for=[evt], allocator=alloc,
        )

    def _scatter_add_leaf_particles(
        self, leaf_vals: Any, gidx: Any, out_pts: Any, *,
        accumulate: bool, tf: str, evt: Any,
    ) -> Any:
        """Unified host Native-C / OpenCL leaf particle scatter-add."""
        if self._is_native_c:
            scatter_add_leaf_particles_native_c(
                leaf_vals, gidx, out_pts, accumulate=accumulate
            )
            return None
        return scatter_add_leaf_particles(
            self._exec_queue, leaf_vals, gidx, out_pts,
            accumulate=accumulate, transform=tf, wait_for=[evt],
        )[1]

    def _per_box_rescale(
        self, arr_2d: Any, *, tf: str, alloc: Any, evt: Any
    ) -> tuple[Any, Any, Any]:
        """Unified host Native-C / OpenCL per-box FP16 quantization."""
        if self._is_native_c:
            return (*per_box_rescale_native_c(arr_2d), None)
        return per_box_rescale_device(
            self._exec_queue, arr_2d, transform=tf, wait_for=[evt], allocator=alloc
        )

    def _gather_octants_3d(
        self, src_proxy: Any, oct_slots: Any, *, src_scales: Any | None,
        n_ch: int, tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Unified host Native-C / OpenCL 3D octant gather."""
        if self._is_native_c:
            n_pa, n_p = int(oct_slots.shape[0]), self.n_proxy
            is_f16 = src_scales is not None
            in_oct = _alloc_buf(
                self._host_scratch, "oct_in_up",
                (n_pa, n_ch, 2, n_p, 2, n_p, 2, n_p),
                np.float32 if is_f16 else src_proxy.dtype,
            )
            kw: dict[str, Any] = {"oct_slots": oct_slots, "out_oct": in_oct}
            kw.update(
                {"src_bits": src_proxy, "src_scales": src_scales}
                if is_f16 else {"src_proxy": src_proxy}
            )
            _octant_knl("gather_oct", np.dtype(src_proxy.dtype).str, is_f16)(**kw)
            return in_oct, None
        return dmk_gather_octants_3d(
            self._exec_queue, src_proxy, oct_slots, src_scales_dev=src_scales,
            transform=tf, wait_for=[evt], allocator=alloc,
        )

    def _scatter_octants_3d(
        self, out_oct: Any, oct_slots: Any, out_proxy: Any, *,
        out_scales: Any | None, n_ch: int, tf: str, evt: Any,
    ) -> Any:
        """Unified host Native-C / OpenCL 3D octant scatter-accumulate."""
        if self._is_native_c:
            is_f16 = out_scales is not None
            kw: dict[str, Any] = {
                "in_oct": out_oct, "oct_slots": oct_slots.reshape(-1),
                "n_ch": n_ch, "n_p": self.n_proxy,
            }
            kw.update(
                {"out_bits": out_proxy, "out_scales": out_scales}
                if is_f16 else {"out_proxy": out_proxy}
            )
            _octant_knl(
                "scatter_oct", np.dtype(out_proxy.dtype).str, True, is_f16
            )(**kw)
            return None
        return dmk_scatter_octants_3d(
            self._exec_queue, out_oct, oct_slots, out_proxy,
            out_scales_dev=out_scales, accumulate=True, transform=tf, wait_for=[evt],
        )

    def _gather_octant_leaves_3d(
        self, charges: Any, weights: Any | None, sub_gidx: Any, *,
        leaf_f16: tuple[Any, Any] | None, sub_lpos: Any | None,
        n_ch: int, tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Unified host Native-C / OpenCL 3D octant leaf gather."""
        if self._is_native_c:
            nb_c, q = int(sub_gidx.shape[0]), self.q_order
            is_f16 = leaf_f16 is not None and sub_lpos is not None
            w_on = weights is not None
            in_oct = _alloc_buf(
                self._host_scratch, "oct_in_lf",
                (nb_c, n_ch, 2, q, 2, q, 2, q),
                np.float32 if is_f16 else charges.dtype,
            )
            g5 = sub_gidx.reshape(nb_c, 8, q, q, q)
            kw: dict[str, Any] = {"out_oct": in_oct}
            if is_f16:
                assert leaf_f16 is not None and sub_lpos is not None
                kw.update(
                    leaf_bits=leaf_f16[0].reshape(self.n_leaves, n_ch, q, q, q),
                    leaf_scales=leaf_f16[1], oct_lpos=sub_lpos,
                )
                if w_on:
                    kw.update(weights=weights, oct_gidx=g5)
            else:
                kw.update(values=charges, oct_gidx=g5)
                if w_on:
                    kw["weights"] = weights
            _octant_knl(
                "gather_leaves", np.dtype(charges.dtype).str, w_on, is_f16
            )(**kw)
            return in_oct, None
        return dmk_gather_octant_leaves_3d(
            self._exec_queue, charges, weights, sub_gidx, q_order=self.q_order,
            leaf_f16=leaf_f16, oct_lpos_dev=sub_lpos,
            transform=tf, wait_for=[evt], allocator=alloc,
        )

    def _scatter_octant_leaves_3d(
        self, out_oct: Any, sub_gidx: Any, out_pts: Any, *,
        n_ch: int, tf: str, evt: Any,
    ) -> Any:
        """Unified host Native-C / OpenCL 3D octant leaf scatter."""
        if self._is_native_c:
            nb_c, q = int(sub_gidx.shape[0]), self.q_order
            _octant_knl("scatter_leaves", np.dtype(out_pts.dtype).str)(
                in_oct=out_oct, oct_gidx=sub_gidx.reshape(8 * nb_c, q, q, q),
                out_pts=out_pts, n_ch=n_ch,
            )
            return None
        return dmk_scatter_octant_leaves_3d(
            self._exec_queue, out_oct, sub_gidx, out_pts,
            q_order=self.q_order, transform=tf, wait_for=[evt],
        )

    def _load_leaf_chunk(
        self, charges_d: Any, weights_d: Any | None, gidx_sl: Any,
        lpos_sl: Any | None, leaf_f16: tuple[Any, Any] | None, *,
        tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Gather a leaf chunk (unpacking FP16 if active) and apply weights."""
        if self._is_native_c:
            if leaf_f16 is not None and lpos_sl is not None:
                fo = gather_unpack_fp16_boxes_native_c(
                    leaf_f16[0], leaf_f16[1], lpos_sl
                )
                if weights_d is not None:
                    fo = fo * gather_leaf_particles_native_c(
                        weights_d.reshape(1, self.n_pts), gidx_sl
                    )
                return fo, None
            res = gather_leaf_particles_native_c(
                charges_d, gidx_sl, weights=weights_d
            )
            return res, None
        cl, _ = _require_pyopencl()
        q = self._exec_queue
        if leaf_f16 is not None and lpos_sl is not None:
            fo, ev_u = gather_unpack_fp16_boxes(
                q, leaf_f16[0], leaf_f16[1], lpos_sl, accumulate=False,
                transform=tf, wait_for=[evt], allocator=alloc,
            )
            if weights_d is not None:
                ws, ev_w = gather_leaf_particles(
                    q, weights_d.reshape(1, self.n_pts), gidx_sl, weights_dev=None,
                    transform=tf, wait_for=[ev_u], allocator=alloc,
                )
                fo.add_event(ev_u)
                ws.add_event(ev_w)
                if int(fo.shape[1]) == 1:
                    fo *= ws
                else:
                    for ch_i in range(int(fo.shape[1])):
                        fo[:, ch_i, :] *= ws[:, 0, :]
                ev_u = cl.enqueue_marker(
                    q, wait_for=[ev_w, *getattr(fo, "events", ())]
                )
            return fo, ev_u
        return gather_leaf_particles(
            q, charges_d, gidx_sl, weights_dev=weights_d,
            transform=tf, wait_for=[evt], allocator=alloc,
        )

    def _use_sym_pw_3d(self, lp: _LevelPWPlan, tf: str) -> bool:
        """Return ``True`` when *lp* should use symmetric 3D PW kernels."""
        if lp.sym_real_mats_dev is None or self.dim != 3 or self.is_complex:
            return False
        if self._is_native_c:
            return True
        is_gpu = resolve_transform_kind(self._exec_queue, tf)[0] == "gpu"
        return not (is_gpu and self.n_proxy < 16)

    def _eval_proxy2pw(
        self, src_p: Any, lp: _LevelPWPlan, *, out_pw_dev: Any | None = None,
        tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Transform proxy boxes to plane-wave coefficients."""
        if self._use_sym_pw_3d(lp, tf):
            assert lp.sym_real_mats_dev is not None
            cf, sf, cft, sft = lp.sym_real_mats_dev[:4]
            pw_sh = tuple(int(lp.symbol_dev.shape[2 + a]) for a in range(3))
            if self._is_native_c:
                return dmk_sym_proxy2pw_3d_native_c(
                    src_p, cf, sf, cft, sft, pw_shape=pw_sh,
                    out_pw=out_pw_dev, pool=self._host_scratch,
                ), None
            return dmk_sym_proxy2pw_3d(
                self._exec_queue, src_p, cf, sf, cft, sft, pw_shape=pw_sh,
                out_pw_dev=out_pw_dev, transform=tf, wait_for=[evt], allocator=alloc,
            )
        return self._tensor_contract_nd(
            src_p, lp.proxy2pw_mats_dev, out_dev=out_pw_dev,
            tf=tf, alloc=alloc, evt=evt,
        )

    def _eval_pw2proxy(
        self, loc_pw: Any, lp: _LevelPWPlan, *, out_dev: Any | None = None,
        accumulate: bool = False, tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Transform plane-wave locals to proxy boxes."""
        if self._use_sym_pw_3d(lp, tf):
            assert lp.sym_real_mats_dev is not None
            cit, sit, ch, sh = lp.sym_real_mats_dev[4:8]
            if self._is_native_c:
                return dmk_sym_pw2proxy_3d_native_c(
                    loc_pw, cit, sit, ch, sh, n_proxy=self.n_proxy,
                    out=out_dev, accumulate=accumulate, pool=self._host_scratch,
                ), None
            return dmk_sym_pw2proxy_3d(
                self._exec_queue, loc_pw, cit, sit, ch, sh, n_proxy=self.n_proxy,
                out_dev=out_dev, accumulate=accumulate,
                transform=tf, wait_for=[evt], allocator=alloc,
            )
        return self._tensor_contract_nd(
            loc_pw, lp.pw2proxy_mats_dev, out_dev=out_dev,
            out_dtype=self.proxy_dtype, accumulate=accumulate,
            tf=tf, alloc=alloc, evt=evt,
        )

    def _real_contract_step(
        self, x: Any, mat_d: Any, n_bch: int, outer_n: int, n_in_v: int,
        n_out_v: int, inner_v: int, *, slot: str, mat_t: Any | None = None,
        out_dev: Any | None = None, tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Run one backend-agnostic real 1D axis contraction for 3D octants."""
        if self._is_native_c:
            sh = (
                (n_bch, outer_n, n_out_v, inner_v)
                if inner_v > 1 else (n_bch, outer_n, n_out_v)
            )
            dst = (
                out_dev if out_dev is not None
                else _alloc_buf(self._host_scratch, slot, sh, np.dtype(x.dtype))
            )
            return dmk_real_contract_axis_native_c(
                x, mat_d, mat_t, n_bch, outer_n, n_in_v, n_out_v, inner_v, out=dst
            ), None
        return dmk_real_contract_axis(
            self._exec_queue, x, mat_d, getattr(mat_d, "_vol_cached_t_dev", None),
            n_bch, outer_n, n_in_v, n_out_v, inner_v,
            out_dev=out_dev, transform=tf, wait_for=[evt], allocator=alloc,
        )

    def _octant_coarsen_3d(
        self, in_oct: Any, mat_d: Any, ni: int, no: int, *,
        mat_t: Any | None = None, out_dev: Any | None = None,
        tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Tree-factored 3D octant coarsening."""
        nb, nch = int(in_oct.shape[0]), int(in_oct.shape[1])
        nbc = nb * nch
        t0, evt = self._real_contract_step(
            in_oct, mat_d, nbc, 4 * ni * ni, 2 * ni, no, 1,
            slot="oct_coa_t0", mat_t=mat_t, tf=tf, alloc=alloc, evt=evt,
        )
        t1, evt = self._real_contract_step(
            t0, mat_d, nbc, 2 * ni, 2 * ni, no, no,
            slot="oct_coa_t1", mat_t=mat_t, tf=tf, alloc=alloc, evt=evt,
        )
        del t0
        ov = None if out_dev is None else out_dev.reshape(nbc, 1, no, no * no)
        t2, evt = self._real_contract_step(
            t1, mat_d, nbc, 1, 2 * ni, no, no * no,
            slot="oct_coa_out", mat_t=mat_t, out_dev=ov, tf=tf, alloc=alloc, evt=evt,
        )
        del t1
        res = out_dev if out_dev is not None else t2.reshape(nb, nch, no, no, no)
        if evt is not None:
            attach_event(res, evt)
        return res, evt

    def _octant_refine_3d(
        self, in_p: Any, mat_d: Any, ni: int, no: int, *,
        mat_t: Any | None = None, tf: str, alloc: Any, evt: Any,
    ) -> tuple[Any, Any]:
        """Tree-factored 3D octant refinement."""
        nb, nch = int(in_p.shape[0]), int(in_p.shape[1])
        nbc = nb * nch
        t0, evt = self._real_contract_step(
            in_p, mat_d, nbc, 1, ni, 2 * no, ni * ni,
            slot="oct_ref_t0", mat_t=mat_t, tf=tf, alloc=alloc, evt=evt,
        )
        t1, evt = self._real_contract_step(
            t0, mat_d, nbc, 2 * no, ni, 2 * no, ni,
            slot="oct_ref_t1", mat_t=mat_t, tf=tf, alloc=alloc, evt=evt,
        )
        del t0
        t2, evt = self._real_contract_step(
            t1, mat_d, nbc, 4 * no * no, ni, 2 * no, 1,
            slot="oct_ref_t2", mat_t=mat_t, tf=tf, alloc=alloc, evt=evt,
        )
        del t1
        res = t2.reshape(nb, nch, 2, no, 2, no, 2, no)
        if evt is not None:
            attach_event(res, evt)
        return res, evt

    def _run_pw_pass(
        self, src_sl: Any, tgt_sl: Any, lp: _LevelPWPlan,
        tr_fn: Callable[[Any, Any], tuple[Any, Any]], *,
        src_slice: tuple[int, int] | None = None,
        tgt_slice: tuple[int, int] | None = None,
        accumulate_tgt: bool = True, tf: str, alloc: Any, evt: Any,
    ) -> Any:
        """Execute Gather -> Proxy2PW -> Translate -> PW2Proxy -> Scatter."""
        direct = len(self._proxy_q_shards) == 1 and not self._use_fp16_storage
        if direct and src_slice is not None:
            s0, s1 = src_slice
            src_p, owned = self._proxy_q_shards[0][s0:s1], False
        else:
            src_p, evt = self._gather_proxy(
                self._proxy_q_shards, src_sl, transform=tf,
                wait_for=[evt], allocator=alloc,
            )
            owned = True
        src_pw, evt = self._eval_proxy2pw(src_p, lp, tf=tf, alloc=alloc, evt=evt)
        if owned:
            del src_p
        loc_pw, evt = tr_fn(src_pw, evt)
        del src_pw
        if direct and tgt_slice is not None:
            _, evt = self._eval_pw2proxy(
                loc_pw, lp,
                out_dev=self._proxy_u_shards[0][tgt_slice[0] : tgt_slice[1]],
                accumulate=accumulate_tgt, tf=tf, alloc=alloc, evt=evt,
            )
            return evt
        loc_p, evt = self._eval_pw2proxy(loc_pw, lp, tf=tf, alloc=alloc, evt=evt)
        del loc_pw
        return self._scatter_proxy(
            loc_p, tgt_sl, self._proxy_u_shards, accumulate=accumulate_tgt,
            transform=tf, wait_for=[evt], allocator=alloc,
        )
