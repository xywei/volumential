# SPDX-License-Identifier: MIT
"""OpenCL single-RHS and multi-RHS evaluation helpers for PDE-conforming engines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime import gather_leaf_particles, tensor_contract_nd
from volumential._runtime.device import (
    _array_layout_cache_token,
    _weak_cache_get,
    _weak_cache_put,
)
from volumential._runtime.precision import (
    per_box_rescale_device,
    per_box_unscale_device,
)
from volumential.fmm.pde_conforming.basis import (
    _OctantButterflyMeta,
    _ParitySparseMatrixDev,
)
from volumential.fmm.pde_conforming.engine._helpers import (
    _is_cl_array,
    _require_pyopencl,
    _TargetKernelState,
)
from volumential.fmm.pde_conforming.kernels import (
    _compact_index_array,
    run_box_disp_mass,
    run_box_disp_mass_batch,
    run_case_list1_batch,
    run_compressed_list1_csr,
    run_extract_modes,
    run_extract_modes_batch,
    run_fp16_case_list1,
    run_octant_butterfly_scatter,
    run_octant_butterfly_scatter_batch,
    run_orbit_resident_list1,
    run_orbit_resident_list1_batch,
    run_parity_matvec,
    run_resident_case_list1_gpu,
    run_resident_hybrid_list1,
    run_streamed_list1,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _encode_src_modes_impl(
    self, values_tree_dev: pyopencl.array.Array, *, is_weighted: bool
) -> tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]:
    """Separable :math:`O(q^{d+1})` 1D Chebyshev transform returning ``(src_raw, src_act, evt)``."""
    cl, cla = _require_pyopencl()
    queue = self.wrangler.queue
    tf = self.config.transform
    alloc = self._mem_pool
    n_act = self.plan.n_active_boxes

    f_flat, evt = gather_leaf_particles(
        queue,
        values_tree_dev.reshape(1, int(values_tree_dev.size)),
        self._box_gidx_c_dev,
        weights_dev=None,
        transform=tf,
        allocator=alloc,
    )
    if self._use_fp16_storage and n_act > 0:
        self._last_precision_fallback_reason = None
        if np.dtype(f_flat.dtype) == np.dtype(np.float32):
            bits_f, sc_f, evt = per_box_rescale_device(
                queue, f_flat.reshape(n_act, self.n_q), transform=tf, wait_for=[evt], allocator=alloc
            )
            del f_flat
            f_flat, evt = per_box_unscale_device(
                queue, bits_f, sc_f, transform=tf, wait_for=[evt], allocator=alloc
            )
            del bits_f, sc_f
        else:
            evt.wait()
            f_host = f_flat.get(queue=queue)
            dr = self._precision_policy.check_dynamic_range(
                f_host.reshape(n_act, self.n_q), per_box=True
            )
            self._last_safety_margin = dr.safety_margin
            if not dr.fp16_safe and self._precision_policy.allow_fallback:
                self._last_precision_fallback_reason = (
                    dr.reason or "fp16_dynamic_range_exceeded"
                )
                if not dr.fp32_safe:
                    raise OverflowError(
                        f"PDE-conforming FP16/FP32 leaf input failed dynamic-range "
                        f"check ({dr.reason}; max_abs={dr.max_abs:.3e}); "
                        "re-run with precision='fp64' or rescale input density"
                    )
                f_flat = cla.to_device(
                    queue, np.ascontiguousarray(f_host.astype(np.float32))
                )
                evt = cl.enqueue_marker(queue)
            else:
                f32_tiny = float(np.finfo(np.float32).tiny)
                f_f32_h = np.where(
                    np.abs(f_host) >= f32_tiny, f_host, 0.0
                ).astype(np.float32)
                f_f32 = cla.to_device(
                    queue, np.ascontiguousarray(f_f32_h)
                )
                bits_f, sc_f, evt = per_box_rescale_device(
                    queue, f_f32.reshape(n_act, self.n_q), transform=tf, allocator=alloc
                )
                del f_flat, f_f32
                f_flat, evt = per_box_unscale_device(
                    queue, bits_f, sc_f, transform=tf, wait_for=[evt], allocator=alloc
                )
                del bits_f, sc_f
    elif self._use_fp16_complex_leaf and n_act > 0:
        evt.wait()
        f_h = f_flat.get(queue=queue).reshape(n_act, self.n_q)
        del f_flat
        recs: list[np.ndarray] = []
        for part in (f_h.real, f_h.imag):
            bits_p, sc_p, ev_p = per_box_rescale_device(
                queue, np.ascontiguousarray(part, dtype=np.float32), transform=tf, allocator=alloc
            )
            rec_p, ev_p = per_box_unscale_device(
                queue, bits_p, sc_p, transform=tf, wait_for=[ev_p], allocator=alloc
            )
            ev_p.wait()
            recs.append(rec_p.get(queue=queue))
            del bits_p, sc_p, rec_p
        f_flat = cla.to_device(
            queue, np.ascontiguousarray((recs[0] + 1j * recs[1]).astype(np.complex64, copy=False))
        )
        evt = cl.enqueue_marker(queue)
    elif np.dtype(f_flat.dtype) != self.dtype:
        evt.wait()
        f_flat = f_flat.with_queue(queue).astype(self.dtype, queue=queue)
        evt = cl.enqueue_marker(queue, wait_for=getattr(f_flat, "events", None) or None)

    f_nd = f_flat.reshape(n_act, *((self.q,) * self.dim))
    cheb_nd, evt = tensor_contract_nd(
        queue, f_nd, self._c1d_weighted_dev if is_weighted else self._c1d_dev,
        transform=tf, wait_for=[evt], allocator=alloc,
    )
    del f_flat, f_nd

    src_raw = cla.empty(queue, (n_act, self.n_src_raw), dtype=self.dtype, allocator=alloc)
    evt = run_extract_modes(
        queue, cheb_nd.reshape(n_act, self.n_q), self._mode_flat_idx_dev, src_raw,
        box_scale_dev=(self._act_inv_vol_dev if is_weighted else None),
        transform=tf, wait_for=[evt],
    )
    del cheb_nd
    if self._p_act_parity is None:
        return src_raw, src_raw, evt

    src_act = cla.empty(queue, (n_act, self.n_src), dtype=self.dtype, allocator=alloc)
    evt = self._run_parity_matvec(
        src_raw, self._p_act_parity, src_act, n_boxes=n_act, accumulate=False, wait_for=[evt]
    )
    return src_raw, src_act, evt


def _run_parity_matvec_impl(
    self,
    x_dev: pyopencl.array.Array,
    pmat: _ParitySparseMatrixDev,
    out_dev: pyopencl.array.Array,
    *,
    n_boxes: int,
    src_idx_dev: pyopencl.array.Array | None = None,
    dst_idx_dev: pyopencl.array.Array | None = None,
    box_scale_dev: pyopencl.array.Array | None = None,
    out_scale_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute a parity-blocked CSR matvec via Loopty ``pde_parity_matvec*``."""
    return run_parity_matvec(
        self.wrangler.queue,
        x_dev,
        pmat,
        out_dev,
        src_idx_dev=self._get_box_range(n_boxes) if src_idx_dev is None else src_idx_dev,
        dst_idx_dev=self._get_box_range(n_boxes) if dst_idx_dev is None else dst_idx_dev,
        box_scale_dev=box_scale_dev,
        out_scale_dev=out_scale_dev,
        accumulate=accumulate,
        transform=self.config.transform,
        wait_for=wait_for,
    )


def _run_octant_butterfly_scatter_impl(
    self,
    y_oct_dev: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array,
    *,
    accumulate: bool,
    tgt_gidx_dev: pyopencl.array.Array | None = None,
    oct_meta: _OctantButterflyMeta | None = None,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors and scatter."""
    return run_octant_butterfly_scatter(
        self.wrangler.queue,
        y_oct_dev,
        self._oct_meta if oct_meta is None else oct_meta,
        self._tgt_gidx_c_dev if tgt_gidx_dev is None else tgt_gidx_dev,
        pot_dev,
        accumulate=accumulate,
        transform=self.config.transform,
        wait_for=wait_for,
    )


def _decode_u_H_to_pot_impl(
    self,
    u_H: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array,
    *,
    accumulate: bool,
    extra_tail_by_lev: dict[
        int,
        tuple[
            pyopencl.array.Array,
            _ParitySparseMatrixDev,
            pyopencl.array.Array,
            pyopencl.array.Array | None,
        ],
    ]
    | None,
    wait_for: list[cl.Event],
) -> cl.Event:
    """Decode ``u_H (n_tboxes, n_tgt_H)`` (plus optional per-level tail) into ``pot_dev``."""
    cl, cla = _require_pyopencl()
    queue, alloc, om, plan = self.wrangler.queue, self._mem_pool, self._oct_meta, self.plan
    evt = (
        wait_for[0]
        if len(wait_for) == 1
        else cl.enqueue_marker(queue, wait_for=wait_for)
    )

    if self.is_homogeneous:
        assert self._V_H_oct_unit_dev is not None
        y_oct_h = cla.empty(queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc)
        evt = self._run_parity_matvec(
            u_H, self._V_H_oct_unit_dev, y_oct_h, n_boxes=plan.n_tboxes, accumulate=False, wait_for=[evt]
        )
        if extra_tail_by_lev:
            for tail_in, tail_pmat, tgt_pos_dev, _ in extra_tail_by_lev.values():
                n_lv = int(tgt_pos_dev.size)
                evt = self._run_parity_matvec(
                    tail_in, tail_pmat, y_oct_h, n_boxes=n_lv,
                    src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tgt_pos_dev,
                    accumulate=True, wait_for=[evt],
                )
        evt = self._run_octant_butterfly_scatter(y_oct_h, pot_dev, accumulate=accumulate, wait_for=[evt])
        del y_oct_h
        return evt

    for lv in self._active_tgt_levels:
        if extra_tail_by_lev and lv in extra_tail_by_lev:
            tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv = extra_tail_by_lev[lv]
        else:
            tail_in, tail_pmat = None, None
            tgt_pos_lv, tgt_gidx_lv = self._tgt_pos_by_lev_dev[lv], self._tgt_gidx_by_lev_dev[lv]
        n_lv = int(tgt_pos_lv.size)
        y_oct_lv = cla.empty(queue, (n_lv, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc)
        evt = self._run_parity_matvec(
            u_H, self._V_H_oct_by_lev_dev[lv], y_oct_lv, n_boxes=n_lv,
            src_idx_dev=tgt_pos_lv, dst_idx_dev=self._get_box_range(n_lv),
            accumulate=False, wait_for=[evt],
        )
        if tail_in is not None and tail_pmat is not None:
            evt = self._run_parity_matvec(
                tail_in, tail_pmat, y_oct_lv, n_boxes=n_lv, accumulate=True, wait_for=[evt]
            )
        evt = self._run_octant_butterfly_scatter(
            y_oct_lv, pot_dev, accumulate=accumulate, tgt_gidx_dev=tgt_gidx_lv, wait_for=[evt]
        )
        del y_oct_lv
    return evt


def _decode_extra_tail_impl(
    self,
    extra_tail_by_lev: dict[
        int,
        tuple[
            pyopencl.array.Array,
            _ParitySparseMatrixDev,
            pyopencl.array.Array,
            pyopencl.array.Array | None,
        ],
    ],
    pot_dev: pyopencl.array.Array,
    oct_meta: _OctantButterflyMeta,
    *,
    dtype: np.dtype,
    wait_for: list[cl.Event],
) -> cl.Event:
    """Decode standalone per-level octant tail contributions into *pot_dev*."""
    cl, cla = _require_pyopencl()
    queue, alloc, plan = self.wrangler.queue, self._mem_pool, self.plan
    evt = (
        wait_for[0]
        if len(wait_for) == 1
        else cl.enqueue_marker(queue, wait_for=wait_for)
    )
    if self.is_homogeneous:
        y_oct_t = cla.zeros(queue, (plan.n_tboxes, oct_meta.n_par * oct_meta.n_oct), dtype=dtype, allocator=alloc)
        for tail_in, tail_pmat, tgt_pos_lv, _ in extra_tail_by_lev.values():
            n_lv = int(tgt_pos_lv.size)
            evt = self._run_parity_matvec(
                tail_in, tail_pmat, y_oct_t, n_boxes=n_lv,
                src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tgt_pos_lv,
                accumulate=True, wait_for=[evt],
            )
        evt = self._run_octant_butterfly_scatter(
            y_oct_t, pot_dev, accumulate=True, oct_meta=oct_meta, wait_for=[evt]
        )
        del y_oct_t
        return evt
    for tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv in extra_tail_by_lev.values():
        assert tgt_gidx_lv is not None
        n_lv = int(tgt_pos_lv.size)
        y_oct_t = cla.empty(queue, (n_lv, oct_meta.n_par * oct_meta.n_oct), dtype=dtype, allocator=alloc)
        evt = self._run_parity_matvec(
            tail_in, tail_pmat, y_oct_t, n_boxes=n_lv, accumulate=False, wait_for=[evt]
        )
        evt = self._run_octant_butterfly_scatter(
            y_oct_t, pot_dev, accumulate=True, tgt_gidx_dev=tgt_gidx_lv, oct_meta=oct_meta, wait_for=[evt]
        )
        del y_oct_t
    return evt


def _eval_direct_target_impl(
    self,
    st: _TargetKernelState,
    src_raw_dev: pyopencl.array.Array,
    src_act_dev: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array,
    *,
    defer_decode: bool,
    evt: cl.Event,
) -> tuple[pyopencl.array.Array | None, cl.Event]:
    """Evaluate online ``u_p`` + compressed List 1 CSR for one target kernel."""
    _, cla = _require_pyopencl()
    queue, alloc, om, plan, tf = self.wrangler.queue, self._mem_pool, self._oct_meta, st.plan, self.config.transform

    if self.is_homogeneous:
        assert st.S_up_oct_unit is not None
        y_oct_up = cla.empty(queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc)
        evt = self._run_parity_matvec(
            src_raw_dev, st.S_up_oct_unit, y_oct_up, n_boxes=plan.n_tboxes,
            src_idx_dev=self._tbox_active_dev, dst_idx_dev=self._get_box_range(plan.n_tboxes),
            box_scale_dev=st.tbox_up_scale_dev, accumulate=False, wait_for=[evt],
        )
        evt = self._run_octant_butterfly_scatter(y_oct_up, pot_dev, accumulate=False, wait_for=[evt])
        del y_oct_up
    else:
        for lv in self._active_tgt_levels:
            tgt_act_lv, tgt_gidx_lv = self._tgt_act_by_lev_dev[lv], self._tgt_gidx_by_lev_dev[lv]
            n_lv = int(tgt_act_lv.size)
            y_oct_up = cla.empty(queue, (n_lv, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc)
            evt = self._run_parity_matvec(
                src_raw_dev, st.S_up_oct_by_lev[lv], y_oct_up, n_boxes=n_lv,
                src_idx_dev=tgt_act_lv, dst_idx_dev=self._get_box_range(n_lv),
                accumulate=False, wait_for=[evt],
            )
            evt = self._run_octant_butterfly_scatter(
                y_oct_up, pot_dev, accumulate=False, tgt_gidx_dev=tgt_gidx_lv, wait_for=[evt]
            )
            del y_oct_up

    box_disp_mass: pyopencl.array.Array | None = None
    if st.disp_w_src_dev is not None:
        assert st.disp_source_factor_dev is not None
        box_disp_mass = cla.empty(queue, (plan.n_active_boxes,), dtype=self.dtype, allocator=alloc)
        evt = run_box_disp_mass(
            queue, src_act_dev, st.disp_w_src_dev, st.disp_source_factor_dev, box_disp_mass,
            transform=tf, wait_for=[evt],
        )

    common_disp_kw = {
        "box_disp_mass_dev": box_disp_mass,
        "csr_starts_dev": plan.csr_starts_dev,
        "pair_sbox_dev": plan.pair_sbox_dev,
        "n_pairs": plan.n_pairs,
        "wait_for": [evt],
    }
    if st.orbit_tables is not None and st.orbit_plan is not None:
        u_H_full = cla.empty(
            queue, (plan.n_tboxes + st.orbit_plan.pad_rows, self.n_tgt_H), dtype=self.dtype, allocator=alloc
        )
        evt = run_orbit_resident_list1(
            queue,
            src_act_dev,
            st.orbit_tables,
            st.orbit_plan,
            u_H_full,
            transform=tf,
            allocator=alloc,
            backend=self.config.effective_backend,
            fold=self.uses_folded_list1,
            **common_disp_kw,
        )
        u_H = u_H_full[: plan.n_tboxes]
    elif st.stream_plan is not None:
        u_H_full = cla.empty(
            queue, (plan.n_tboxes + st.stream_plan.pad_rows, self.n_tgt_H), dtype=self.dtype, allocator=alloc
        )
        if st.T_cases_fp16_bits is not None and st.T_cases_fp16_scales is not None:
            evt = run_fp16_case_list1(
                queue, src_act_dev, st.T_cases_fp16_bits, st.T_cases_fp16_scales,
                st.stream_plan, u_H_full, svd_factors=st.svd_factors,
                transform=tf, allocator=alloc, **common_disp_kw,
            )
        elif st.T_cases_T_host is not None or (st.svd_factors is not None and st.svd_factors.factors_host is not None):
            evt = run_streamed_list1(
                queue, src_act_dev, st.T_cases_T_host, st.stream_plan, u_H_full,
                svd_factors=st.svd_factors, transform=tf,
                gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                allocator=alloc, **common_disp_kw,
            )
        elif st.svd_factors is not None:
            evt = run_resident_hybrid_list1(
                queue, src_act_dev, st.T_cases_T_dev, st.stream_plan, u_H_full,
                svd_factors=st.svd_factors, transform=tf,
                gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                allocator=alloc, **common_disp_kw,
            )
        else:
            assert isinstance(st.T_cases_T_dev, cla.Array)
            evt = run_resident_case_list1_gpu(
                queue, src_act_dev, st.T_cases_T_dev, st.stream_plan, u_H_full, **common_disp_kw
            )
        u_H = u_H_full[: plan.n_tboxes]
    else:
        assert isinstance(st.T_cases_T_dev, cla.Array)
        assert plan.csr_starts_dev is not None and plan.pair_sbox_dev is not None
        assert st.pair_cid_dev is not None and st.pair_scale_dev is not None
        u_H = cla.empty(queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc)
        evt = run_compressed_list1_csr(
            queue, src_act_dev, st.T_cases_T_dev, plan.csr_starts_dev, plan.pair_sbox_dev,
            st.pair_cid_dev, st.pair_scale_dev, u_H, n_pairs=plan.n_pairs,
            box_disp_mass_dev=box_disp_mass, gpu_plan=st.gpu_plan, cpu_plan=st.cpu_plan,
            transform=tf, wait_for=[evt],
        )
    if box_disp_mass is not None:
        del box_disp_mass

    if defer_decode:
        u_H.add_event(evt)
        return u_H, evt

    evt = self._decode_u_H_to_pot(u_H, pot_dev, accumulate=True, extra_tail_by_lev=None, wait_for=[evt])
    del u_H
    return None, evt


def _get_batch_box_indices_impl(
    self, base_idx_dev: pyopencl.array.Array | None, n_boxes: int, n_rhs: int
) -> pyopencl.array.Array:
    """Expand box index map ``base_idx`` to interleaved ``(b, k) -> base_idx[b]*K + k``."""
    if base_idx_dev is None:
        return self._get_box_range(n_boxes * n_rhs)
    key = (_array_layout_cache_token(base_idx_dev), int(n_boxes), int(n_rhs))
    hit, cached = _weak_cache_get(self._batch_idx_cache, key)
    if hit:
        return cached
    _, cla = _require_pyopencl()
    queue = self.wrangler.queue
    base_h = base_idx_dev.get(queue=queue).astype(np.int64, copy=False)
    expanded = (
        base_h[:, None] * np.int64(n_rhs)
        + np.arange(n_rhs, dtype=np.int64)[None, :]
    ).ravel()
    arr_dev = cla.to_device(queue, _compact_index_array(expanded))
    _weak_cache_put(self._batch_idx_cache, key, arr_dev, (base_idx_dev,))
    return arr_dev


def _get_batch_box_scales_impl(
    self, base_scale_dev: pyopencl.array.Array, n_rhs: int
) -> pyopencl.array.Array:
    """Repeat per-box scale vector across ``n_rhs`` contiguous RHS slots."""
    key = (_array_layout_cache_token(base_scale_dev), int(n_rhs))
    hit, cached = _weak_cache_get(self._batch_scale_cache, key)
    if hit:
        return cached
    _, cla = _require_pyopencl()
    queue = self.wrangler.queue
    rep = np.repeat(base_scale_dev.get(queue=queue), int(n_rhs))
    arr_dev = cla.to_device(queue, np.ascontiguousarray(rep))
    _weak_cache_put(self._batch_scale_cache, key, arr_dev, (base_scale_dev,))
    return arr_dev


def _normalize_batch_rhs_input_impl(
    self, arr: Any, *, rhs_axis: int
) -> tuple[pyopencl.array.Array, bool, bool]:
    """Normalize a 2D multi-RHS density array to contiguous ``(K, n_pts)`` on device."""
    if rhs_axis not in (0, 1, -1):
        raise ValueError(f"rhs_axis must be 0 or -1 (or 1), got {rhs_axis!r}")
    _, cla = _require_pyopencl()
    queue = self.wrangler.queue
    is_dev = _is_cl_array(arr)
    is_trailing = rhs_axis in (1, -1)
    if is_dev:
        if arr.ndim != 2:
            raise ValueError(
                f"multi-RHS input must be 2D of shape (K, N) or (N, K), got {arr.shape}"
            )
        if is_trailing:
            host = np.ascontiguousarray(arr.get(queue=queue).T)
            return cla.to_device(queue, host), True, True
        arr_q = arr.with_queue(queue)
        if arr_q.flags.c_contiguous:
            return arr_q, True, False
        return (
            cla.to_device(queue, np.ascontiguousarray(arr_q.get(queue=queue))),
            True,
            False,
        )
    host_np = np.asarray(arr)
    if host_np.ndim != 2:
        raise ValueError(
            f"multi-RHS input must be 2D of shape (K, N) or (N, K), got {host_np.shape}"
        )
    host_kn = np.ascontiguousarray(host_np.T if is_trailing else host_np)
    return cla.to_device(queue, host_kn), False, is_trailing


def _encode_src_modes_batch_impl(
    self, values_kn_dev: pyopencl.array.Array, *, is_weighted: bool
) -> tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]:
    """Batched separable :math:`O(K q^{d+1})` Chebyshev encode returning ``(n_act, K, n_src)``."""
    cl, cla = _require_pyopencl()
    queue = self.wrangler.queue
    tf = self.config.transform
    alloc = self._mem_pool
    n_rhs = int(values_kn_dev.shape[0])
    n_act = self.plan.n_active_boxes

    f_flat, evt = gather_leaf_particles(
        queue,
        values_kn_dev,
        self._box_gidx_c_dev,
        weights_dev=None,
        transform=tf,
        allocator=alloc,
    )
    # f_flat has shape (n_act, n_rhs, n_q)
    n_total = n_act * n_rhs
    if self._use_fp16_storage and n_total > 0:
        self._last_precision_fallback_reason = None
        if np.dtype(f_flat.dtype) == np.dtype(np.float32):
            bits_f, sc_f, evt = per_box_rescale_device(
                queue,
                f_flat.reshape(n_total, self.n_q),
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            del f_flat
            f_flat, evt = per_box_unscale_device(
                queue, bits_f, sc_f, transform=tf, wait_for=[evt], allocator=alloc
            )
            del bits_f, sc_f
        else:
            evt.wait()
            f_host = f_flat.get(queue=queue)
            dr = self._precision_policy.check_dynamic_range(
                f_host.reshape(n_total, self.n_q), per_box=True
            )
            self._last_safety_margin = dr.safety_margin
            if not dr.fp16_safe and self._precision_policy.allow_fallback:
                self._last_precision_fallback_reason = (
                    dr.reason or "fp16_dynamic_range_exceeded"
                )
                if not dr.fp32_safe:
                    raise OverflowError(
                        f"PDE-conforming FP16/FP32 leaf input failed dynamic-range "
                        f"check ({dr.reason}; max_abs={dr.max_abs:.3e})"
                    )
                f_flat = cla.to_device(
                    queue, np.ascontiguousarray(f_host.astype(np.float32))
                )
                evt = cl.enqueue_marker(queue)
            else:
                f32_tiny = float(np.finfo(np.float32).tiny)
                f_f32_h = np.where(
                    np.abs(f_host) >= f32_tiny, f_host, 0.0
                ).astype(np.float32)
                f_f32 = cla.to_device(
                    queue, np.ascontiguousarray(f_f32_h)
                )
                bits_f, sc_f, evt = per_box_rescale_device(
                    queue,
                    f_f32.reshape(n_total, self.n_q),
                    transform=tf,
                    allocator=alloc,
                )
                del f_flat, f_f32
                f_flat, evt = per_box_unscale_device(
                    queue, bits_f, sc_f, transform=tf, wait_for=[evt], allocator=alloc
                )
                del bits_f, sc_f
    elif self._use_fp16_complex_leaf and n_total > 0:
        evt.wait()
        f_h = f_flat.get(queue=queue).reshape(n_total, self.n_q)
        del f_flat
        recs: list[np.ndarray] = []
        for part in (f_h.real, f_h.imag):
            bits_p, sc_p, ev_p = per_box_rescale_device(
                queue,
                np.ascontiguousarray(part, dtype=np.float32),
                transform=tf,
                allocator=alloc,
            )
            rec_p, ev_p = per_box_unscale_device(
                queue, bits_p, sc_p, transform=tf, wait_for=[ev_p], allocator=alloc
            )
            ev_p.wait()
            recs.append(rec_p.get(queue=queue))
            del bits_p, sc_p, rec_p
        f_flat = cla.to_device(
            queue,
            np.ascontiguousarray(
                (recs[0] + 1j * recs[1]).astype(np.complex64, copy=False)
            ),
        )
        evt = cl.enqueue_marker(queue)
    elif np.dtype(f_flat.dtype) != self.dtype:
        evt.wait()
        f_flat = f_flat.with_queue(queue).astype(self.dtype, queue=queue)
        evt = cl.enqueue_marker(
            queue, wait_for=getattr(f_flat, "events", None) or None
        )

    f_nd = f_flat.reshape(n_total, *((self.q,) * self.dim))
    cheb_nd, evt = tensor_contract_nd(
        queue,
        f_nd,
        self._c1d_weighted_dev if is_weighted else self._c1d_dev,
        transform=tf,
        wait_for=[evt],
        allocator=alloc,
    )
    del f_flat, f_nd

    src_raw = cla.empty(
        queue, (n_act, n_rhs, self.n_src_raw), dtype=self.dtype, allocator=alloc
    )
    evt = run_extract_modes_batch(
        queue,
        cheb_nd.reshape(n_act, n_rhs, self.n_q),
        self._mode_flat_idx_dev,
        src_raw,
        box_scale_dev=(self._act_inv_vol_dev if is_weighted else None),
        transform=tf,
        wait_for=[evt],
    )
    del cheb_nd
    if self._p_act_parity is None:
        return src_raw, src_raw, evt

    src_act = cla.empty(
        queue, (n_act, n_rhs, self.n_src), dtype=self.dtype, allocator=alloc
    )
    evt = self._run_parity_matvec(
        src_raw.reshape(n_total, self.n_src_raw),
        self._p_act_parity,
        src_act.reshape(n_total, self.n_src),
        n_boxes=n_total,
        accumulate=False,
        wait_for=[evt],
    )
    return src_raw, src_act, evt


def _decode_u_H_to_pot_batch_impl(
    self,
    u_H_batch: pyopencl.array.Array,
    pot_kn_dev: pyopencl.array.Array,
    *,
    accumulate: bool,
    extra_tail_by_lev: dict[
        int,
        tuple[
            pyopencl.array.Array,
            _ParitySparseMatrixDev,
            pyopencl.array.Array,
            pyopencl.array.Array | None,
        ],
    ]
    | None,
    wait_for: list[cl.Event],
) -> cl.Event:
    """Decode batched ``u_H (n_tboxes, K, n_tgt_H)`` into ``pot_kn_dev (K, n_pts)``."""
    cl, cla = _require_pyopencl()
    queue, alloc, om, plan, tf = (
        self.wrangler.queue,
        self._mem_pool,
        self._oct_meta,
        self.plan,
        self.config.transform,
    )
    n_rhs = int(u_H_batch.shape[1])
    evt = (
        wait_for[0]
        if len(wait_for) == 1
        else cl.enqueue_marker(queue, wait_for=wait_for)
    )

    if self.is_homogeneous:
        assert self._V_H_oct_unit_dev is not None
        n_tot = plan.n_tboxes * n_rhs
        y_oct_h = cla.empty(
            queue,
            (plan.n_tboxes, n_rhs, om.n_par * om.n_oct),
            dtype=self.dtype,
            allocator=alloc,
        )
        evt = self._run_parity_matvec(
            u_H_batch.reshape(n_tot, self.n_tgt_H),
            self._V_H_oct_unit_dev,
            y_oct_h.reshape(n_tot, om.n_par * om.n_oct),
            n_boxes=n_tot,
            accumulate=False,
            wait_for=[evt],
        )
        if extra_tail_by_lev:
            for tail_in, tail_pmat, tgt_pos_dev, _ in extra_tail_by_lev.values():
                n_lv = int(tgt_pos_dev.size)
                n_lv_k = n_lv * n_rhs
                evt = self._run_parity_matvec(
                    tail_in.reshape(n_lv_k, tail_pmat.n_in),
                    tail_pmat,
                    y_oct_h.reshape(n_tot, om.n_par * om.n_oct),
                    n_boxes=n_lv_k,
                    src_idx_dev=self._get_box_range(n_lv_k),
                    dst_idx_dev=self._get_batch_box_indices(
                        tgt_pos_dev, n_lv, n_rhs
                    ),
                    accumulate=True,
                    wait_for=[evt],
                )
        evt = run_octant_butterfly_scatter_batch(
            queue,
            y_oct_h,
            om,
            self._tgt_gidx_c_dev,
            pot_kn_dev,
            accumulate=accumulate,
            transform=tf,
            wait_for=[evt],
        )
        del y_oct_h
        return evt

    n_tot = plan.n_tboxes * n_rhs
    for lv in self._active_tgt_levels:
        if extra_tail_by_lev and lv in extra_tail_by_lev:
            tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv = extra_tail_by_lev[lv]
        else:
            tail_in, tail_pmat = None, None
            tgt_pos_lv, tgt_gidx_lv = (
                self._tgt_pos_by_lev_dev[lv],
                self._tgt_gidx_by_lev_dev[lv],
            )
        n_lv = int(tgt_pos_lv.size)
        n_lv_k = n_lv * n_rhs
        y_oct_lv = cla.empty(
            queue,
            (n_lv, n_rhs, om.n_par * om.n_oct),
            dtype=self.dtype,
            allocator=alloc,
        )
        evt = self._run_parity_matvec(
            u_H_batch.reshape(n_tot, self.n_tgt_H),
            self._V_H_oct_by_lev_dev[lv],
            y_oct_lv.reshape(n_lv_k, om.n_par * om.n_oct),
            n_boxes=n_lv_k,
            src_idx_dev=self._get_batch_box_indices(tgt_pos_lv, n_lv, n_rhs),
            dst_idx_dev=self._get_box_range(n_lv_k),
            accumulate=False,
            wait_for=[evt],
        )
        if tail_in is not None and tail_pmat is not None:
            evt = self._run_parity_matvec(
                tail_in.reshape(n_lv_k, tail_pmat.n_in),
                tail_pmat,
                y_oct_lv.reshape(n_lv_k, om.n_par * om.n_oct),
                n_boxes=n_lv_k,
                accumulate=True,
                wait_for=[evt],
            )
        assert tgt_gidx_lv is not None
        evt = run_octant_butterfly_scatter_batch(
            queue,
            y_oct_lv,
            om,
            tgt_gidx_lv,
            pot_kn_dev,
            accumulate=accumulate,
            transform=tf,
            wait_for=[evt],
        )
        del y_oct_lv
    return evt


def _eval_direct_target_batch_impl(
    self,
    st: _TargetKernelState,
    src_raw_batch: pyopencl.array.Array,
    src_act_batch: pyopencl.array.Array,
    pot_kn_dev: pyopencl.array.Array,
    *,
    defer_decode: bool,
    evt: cl.Event,
) -> tuple[pyopencl.array.Array | None, cl.Event]:
    """Evaluate batched online ``u_p`` + orbit-resident/case List 1 for one target kernel."""
    cl, cla = _require_pyopencl()
    queue, alloc, om, plan, tf = (
        self.wrangler.queue,
        self._mem_pool,
        self._oct_meta,
        st.plan,
        self.config.transform,
    )
    n_rhs = int(src_act_batch.shape[1])
    n_act_tot = plan.n_active_boxes * n_rhs

    if self.is_homogeneous:
        assert st.S_up_oct_unit is not None
        n_tb_k = plan.n_tboxes * n_rhs
        y_oct_up = cla.empty(
            queue,
            (plan.n_tboxes, n_rhs, om.n_par * om.n_oct),
            dtype=self.dtype,
            allocator=alloc,
        )
        evt = self._run_parity_matvec(
            src_raw_batch.reshape(n_act_tot, self.n_src_raw),
            st.S_up_oct_unit,
            y_oct_up.reshape(n_tb_k, om.n_par * om.n_oct),
            n_boxes=n_tb_k,
            src_idx_dev=self._get_batch_box_indices(
                self._tbox_active_dev, plan.n_tboxes, n_rhs
            ),
            dst_idx_dev=self._get_box_range(n_tb_k),
            box_scale_dev=(
                self._get_batch_box_scales(st.tbox_up_scale_dev, n_rhs)
                if st.tbox_up_scale_dev is not None
                else None
            ),
            accumulate=False,
            wait_for=[evt],
        )
        evt = run_octant_butterfly_scatter_batch(
            queue,
            y_oct_up,
            om,
            self._tgt_gidx_c_dev,
            pot_kn_dev,
            accumulate=False,
            transform=tf,
            wait_for=[evt],
        )
        del y_oct_up
    else:
        for lv in self._active_tgt_levels:
            tgt_act_lv, tgt_gidx_lv = (
                self._tgt_act_by_lev_dev[lv],
                self._tgt_gidx_by_lev_dev[lv],
            )
            n_lv = int(tgt_act_lv.size)
            n_lv_k = n_lv * n_rhs
            y_oct_up = cla.empty(
                queue,
                (n_lv, n_rhs, om.n_par * om.n_oct),
                dtype=self.dtype,
                allocator=alloc,
            )
            evt = self._run_parity_matvec(
                src_raw_batch.reshape(n_act_tot, self.n_src_raw),
                st.S_up_oct_by_lev[lv],
                y_oct_up.reshape(n_lv_k, om.n_par * om.n_oct),
                n_boxes=n_lv_k,
                src_idx_dev=self._get_batch_box_indices(tgt_act_lv, n_lv, n_rhs),
                dst_idx_dev=self._get_box_range(n_lv_k),
                accumulate=False,
                wait_for=[evt],
            )
            evt = run_octant_butterfly_scatter_batch(
                queue,
                y_oct_up,
                om,
                tgt_gidx_lv,
                pot_kn_dev,
                accumulate=False,
                transform=tf,
                wait_for=[evt],
            )
            del y_oct_up

    box_disp_mass: pyopencl.array.Array | None = None
    if st.disp_w_src_dev is not None:
        assert st.disp_source_factor_dev is not None
        box_disp_mass = cla.empty(
            queue, (plan.n_active_boxes, n_rhs), dtype=self.dtype, allocator=alloc
        )
        evt = run_box_disp_mass_batch(
            queue,
            src_act_batch,
            st.disp_w_src_dev,
            st.disp_source_factor_dev,
            box_disp_mass,
            transform=tf,
            wait_for=[evt],
        )

    common_disp_kw = {
        "box_disp_mass_dev": box_disp_mass,
        "csr_starts_dev": plan.csr_starts_dev,
        "pair_sbox_dev": plan.pair_sbox_dev,
        "n_pairs": plan.n_pairs,
        "wait_for": [evt],
    }
    u_H = cla.empty(
        queue, (plan.n_tboxes, n_rhs, self.n_tgt_H), dtype=self.dtype, allocator=alloc
    )
    if st.orbit_tables is not None and st.orbit_plan is not None:
        evt = run_orbit_resident_list1_batch(
            queue,
            src_act_batch,
            st.orbit_tables,
            st.orbit_plan,
            u_H,
            transform=tf,
            allocator=alloc,
            backend=self.config.effective_backend,
            fold=self.uses_folded_list1,
            **common_disp_kw,
        )
    elif (
        st.stream_plan is not None
        and st.T_cases_fp16_bits is None
        and st.svd_factors is None
    ):
        evt = run_case_list1_batch(
            queue,
            src_act_batch,
            st.T_cases_T_dev,
            st.T_cases_T_host,
            st.stream_plan,
            u_H,
            transform=tf,
            allocator=alloc,
            **common_disp_kw,
        )
    else:
        # Fallback for non-orbit FP16/SVD/CSR plans: preserve exact parity per RHS.
        evt.wait()
        src_act_h = src_act_batch.get(queue=queue)
        u_H_h = np.empty((plan.n_tboxes, n_rhs, self.n_tgt_H), dtype=self.dtype)
        disp_h = (
            box_disp_mass.get(queue=queue) if box_disp_mass is not None else None
        )
        for k_i in range(n_rhs):
            s_k = cla.to_device(
                queue, np.ascontiguousarray(src_act_h[:, k_i, :]), allocator=alloc
            )
            d_k = (
                cla.to_device(
                    queue, np.ascontiguousarray(disp_h[:, k_i]), allocator=alloc
                )
                if disp_h is not None
                else None
            )
            disp_kw_k = {
                "box_disp_mass_dev": d_k,
                "csr_starts_dev": plan.csr_starts_dev,
                "pair_sbox_dev": plan.pair_sbox_dev,
                "n_pairs": plan.n_pairs,
                "wait_for": None,
            }
            if st.stream_plan is not None:
                u_k_full = cla.empty(
                    queue,
                    (plan.n_tboxes + st.stream_plan.pad_rows, self.n_tgt_H),
                    dtype=self.dtype,
                    allocator=alloc,
                )
                if (
                    st.T_cases_fp16_bits is not None
                    and st.T_cases_fp16_scales is not None
                ):
                    ev_k = run_fp16_case_list1(
                        queue,
                        s_k,
                        st.T_cases_fp16_bits,
                        st.T_cases_fp16_scales,
                        st.stream_plan,
                        u_k_full,
                        svd_factors=st.svd_factors,
                        transform=tf,
                        allocator=alloc,
                        **disp_kw_k,
                    )
                elif st.T_cases_T_host is not None or (
                    st.svd_factors is not None
                    and st.svd_factors.factors_host is not None
                ):
                    ev_k = run_streamed_list1(
                        queue,
                        s_k,
                        st.T_cases_T_host,
                        st.stream_plan,
                        u_k_full,
                        svd_factors=st.svd_factors,
                        transform=tf,
                        gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                        allocator=alloc,
                        **disp_kw_k,
                    )
                else:
                    ev_k = run_resident_hybrid_list1(
                        queue,
                        s_k,
                        st.T_cases_T_dev,
                        st.stream_plan,
                        u_k_full,
                        svd_factors=st.svd_factors,
                        transform=tf,
                        gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                        allocator=alloc,
                        **disp_kw_k,
                    )
                u_k = u_k_full[: plan.n_tboxes]
            else:
                assert isinstance(st.T_cases_T_dev, cla.Array)
                assert (
                    plan.csr_starts_dev is not None
                    and plan.pair_sbox_dev is not None
                )
                assert st.pair_cid_dev is not None and st.pair_scale_dev is not None
                u_k = cla.empty(
                    queue,
                    (plan.n_tboxes, self.n_tgt_H),
                    dtype=self.dtype,
                    allocator=alloc,
                )
                ev_k = run_compressed_list1_csr(
                    queue,
                    s_k,
                    st.T_cases_T_dev,
                    plan.csr_starts_dev,
                    plan.pair_sbox_dev,
                    st.pair_cid_dev,
                    st.pair_scale_dev,
                    u_k,
                    n_pairs=plan.n_pairs,
                    box_disp_mass_dev=d_k,
                    gpu_plan=st.gpu_plan,
                    cpu_plan=st.cpu_plan,
                    transform=tf,
                )
            ev_k.wait()
            u_H_h[:, k_i, :] = u_k.get(queue=queue)
            del s_k, u_k, d_k
        cl.enqueue_copy(queue, u_H.data, np.ascontiguousarray(u_H_h))
        evt = cl.enqueue_marker(queue)

    if box_disp_mass is not None:
        del box_disp_mass

    if defer_decode:
        u_H.add_event(evt)
        return u_H, evt

    evt = self._decode_u_H_to_pot_batch(
        u_H, pot_kn_dev, accumulate=True, extra_tail_by_lev=None, wait_for=[evt]
    )
    del u_H
    return None, evt
