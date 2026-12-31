# SPDX-License-Identifier: MIT
"""Unified OpenCL single-RHS and multi-RHS evaluation helpers."""

from __future__ import annotations

from collections.abc import Sequence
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
    _check_fp16_leaf_range,
    _is_cl_array,
    _merge_events,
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

_TailEntry = tuple[
    "pyopencl.array.Array",
    _ParitySparseMatrixDev,
    "pyopencl.array.Array",
    "pyopencl.array.Array | None",
]


def _fp16_round_dev(
    q: Any, arr: Any, tf: Any, alloc: Any, wait_for: list[Any] | None = None
) -> tuple[Any, Any]:
    """Round-trip *arr* through per-box FP16 scaling on device."""
    bits, sc, evt = per_box_rescale_device(
        q, arr, transform=tf, wait_for=wait_for, allocator=alloc
    )
    out, evt = per_box_unscale_device(
        q, bits, sc, transform=tf, wait_for=[evt], allocator=alloc
    )
    del bits, sc
    return out, evt


def _round_leaf_f_flat(
    self: Any, f_flat: pyopencl.array.Array, n_rows: int, evt: cl.Event
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Apply optional FP16 leaf round-trip or dtype cast to gathered leaf data."""
    cl, cla = _require_pyopencl()
    q, tf, alloc = self.wrangler.queue, self.config.transform, self._mem_pool

    if self._use_fp16_storage and n_rows > 0:
        self._last_precision_fallback_reason = None
        if np.dtype(f_flat.dtype) == np.dtype(np.float32):
            return _fp16_round_dev(
                q, f_flat.reshape(n_rows, self.n_q), tf, alloc, [evt]
            )
        evt.wait()
        fh = f_flat.get(queue=q)
        ok, margin, fb = _check_fp16_leaf_range(
            self._precision_policy, fh, n_rows, self.n_q
        )
        self._last_safety_margin, self._last_precision_fallback_reason = margin, fb
        if not ok:
            return (
                cla.to_device(q, np.ascontiguousarray(fh, dtype=np.float32)),
                cl.enqueue_marker(q),
            )
        tiny = float(np.finfo(np.float32).tiny)
        f32_h = np.where(np.abs(fh) >= tiny, fh, 0.0).astype(np.float32)
        f32 = cla.to_device(q, np.ascontiguousarray(f32_h))
        return _fp16_round_dev(q, f32.reshape(n_rows, self.n_q), tf, alloc)

    if self._use_fp16_complex_leaf and n_rows > 0:
        evt.wait()
        fh = f_flat.get(queue=q).reshape(n_rows, self.n_q)
        recs = []
        for part in (np.real(fh), np.imag(fh)):
            rp, ep = _fp16_round_dev(
                q, np.ascontiguousarray(part, dtype=np.float32), tf, alloc
            )
            ep.wait()
            recs.append(rp.get(queue=q))
        c_h = np.ascontiguousarray(recs[0] + 1j * recs[1], dtype=np.complex64)
        return cla.to_device(q, c_h), cl.enqueue_marker(q)

    if np.dtype(f_flat.dtype) != self.dtype:
        evt.wait()
        f_flat = f_flat.with_queue(q).astype(self.dtype, queue=q)
        evt = _merge_events(q, f_flat)
    return f_flat, evt


def _encode_src_modes_impl(
    self: Any, values_dev: pyopencl.array.Array, *,
    is_weighted: bool, batched: bool = False,
) -> tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]:
    """Unified single-RHS and multi-RHS separable Chebyshev source encoder."""
    _, cla = _require_pyopencl()
    q, tf, alloc = self.wrangler.queue, self.config.transform, self._mem_pool
    vals_kn = values_dev if batched else values_dev.reshape(1, int(values_dev.size))
    n_rhs, n_act = int(vals_kn.shape[0]), self.plan.n_active_boxes
    n_tot = n_act * n_rhs
    f_flat, evt = gather_leaf_particles(
        q, vals_kn, self._box_gidx_c_dev,
        weights_dev=None, transform=tf, allocator=alloc,
    )
    f_flat, evt = _round_leaf_f_flat(self, f_flat, n_tot, evt)
    cheb_nd, evt = tensor_contract_nd(
        q, f_flat.reshape(n_tot, *((self.q,) * self.dim)),
        self._c1d_weighted_dev if is_weighted else self._c1d_dev,
        transform=tf, wait_for=[evt], allocator=alloc,
    )
    del f_flat
    raw_sh = (n_act, n_rhs, self.n_src_raw) if batched else (n_act, self.n_src_raw)
    src_raw = cla.empty(q, raw_sh, dtype=self.dtype, allocator=alloc)
    ex_fn = run_extract_modes_batch if batched else run_extract_modes
    cheb_sh = (n_act, n_rhs, self.n_q) if batched else (n_act, self.n_q)
    evt = ex_fn(
        q, cheb_nd.reshape(cheb_sh), self._mode_flat_idx_dev, src_raw,
        box_scale_dev=self._act_inv_vol_dev if is_weighted else None,
        transform=tf, wait_for=[evt],
    )
    del cheb_nd
    if self._p_act_parity is None:
        return src_raw, src_raw, evt
    act_sh = (n_act, n_rhs, self.n_src) if batched else (n_act, self.n_src)
    src_act = cla.empty(q, act_sh, dtype=self.dtype, allocator=alloc)
    evt = self._run_parity_matvec(
        src_raw.reshape(n_tot, self.n_src_raw) if batched else src_raw,
        self._p_act_parity,
        src_act.reshape(n_tot, self.n_src) if batched else src_act,
        n_boxes=n_tot, accumulate=False, wait_for=[evt],
    )
    return src_raw, src_act, evt


def _run_parity_matvec_impl(
    self: Any, x_dev: pyopencl.array.Array, pmat: _ParitySparseMatrixDev,
    out_dev: pyopencl.array.Array, *, n_boxes: int,
    src_idx_dev: pyopencl.array.Array | None = None,
    dst_idx_dev: pyopencl.array.Array | None = None,
    box_scale_dev: pyopencl.array.Array | None = None,
    out_scale_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False, wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute a parity-blocked CSR matvec via Loopty ``pde_parity_matvec*``."""
    br = (
        self._get_box_range(n_boxes)
        if (src_idx_dev is None or dst_idx_dev is None) else None
    )
    src_idx = br if src_idx_dev is None else src_idx_dev
    dst_idx = br if dst_idx_dev is None else dst_idx_dev
    assert src_idx is not None and dst_idx is not None
    return run_parity_matvec(
        self.wrangler.queue, x_dev, pmat, out_dev,
        src_idx_dev=src_idx, dst_idx_dev=dst_idx,
        box_scale_dev=box_scale_dev, out_scale_dev=out_scale_dev,
        accumulate=accumulate, transform=self.config.transform, wait_for=wait_for,
    )


def _run_octant_butterfly_scatter_impl(
    self: Any, y_oct_dev: pyopencl.array.Array, pot_dev: pyopencl.array.Array, *,
    accumulate: bool, tgt_gidx_dev: pyopencl.array.Array | None = None,
    oct_meta: _OctantButterflyMeta | None = None,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors."""
    return run_octant_butterfly_scatter(
        self.wrangler.queue, y_oct_dev,
        self._oct_meta if oct_meta is None else oct_meta,
        self._tgt_gidx_c_dev if tgt_gidx_dev is None else tgt_gidx_dev,
        pot_dev, accumulate=accumulate, transform=self.config.transform,
        wait_for=wait_for,
    )


def _octant_matvec_scatter(
    self: Any, x_flat: Any, pot_dev: pyopencl.array.Array,
    slices: Sequence[tuple[int, Any, Any, Any, Any, Sequence[Any]]], *,
    accumulate: bool, n_rhs: int | None, evt: cl.Event,
    oct_meta: _OctantButterflyMeta | None = None,
    dtype: np.dtype[Any] | None = None,
) -> cl.Event:
    """Run parity matvec(s) + optional tails + octant butterfly scatter."""
    _, cla = _require_pyopencl()
    q, alloc = self.wrangler.queue, self._mem_pool
    om = self._oct_meta if oct_meta is None else oct_meta
    dt = self.dtype if dtype is None else dtype
    batched, k_rhs = n_rhs is not None, (1 if n_rhs is None else int(n_rhs))
    n_oct = om.n_par * om.n_oct

    for n_b, pmat, s_idx, bsc, gidx, tails in slices:
        n_bk = n_b * k_rhs
        y_sh = (n_b, k_rhs, n_oct) if batched else (n_b, n_oct)
        y_oct = (
            cla.empty(q, y_sh, dtype=dt, allocator=alloc)
            if pmat is not None else cla.zeros(q, y_sh, dtype=dt, allocator=alloc)
        )
        y_flat = y_oct.reshape(n_bk, n_oct) if batched else y_oct
        if pmat is not None:
            si = (
                self._get_batch_box_indices(s_idx, n_b, k_rhs)
                if (batched and s_idx is not None) else s_idx
            )
            bs = (
                self._get_batch_box_scales(bsc, k_rhs)
                if (batched and bsc is not None) else bsc
            )
            evt = self._run_parity_matvec(
                x_flat, pmat, y_flat, n_boxes=n_bk, src_idx_dev=si,
                dst_idx_dev=self._get_box_range(n_bk), box_scale_dev=bs,
                accumulate=False, wait_for=[evt],
            )
        for ti, tp, tgt_p, _ in tails:
            n_t = int(tgt_p.size) * k_rhs if tgt_p is not None else n_bk
            dst = (
                (
                    self._get_batch_box_indices(tgt_p, int(tgt_p.size), k_rhs)
                    if batched else tgt_p
                )
                if tgt_p is not None else self._get_box_range(n_t)
            )
            evt = self._run_parity_matvec(
                ti.reshape(n_t, tp.n_in) if batched else ti, tp, y_flat,
                n_boxes=n_t, src_idx_dev=self._get_box_range(n_t), dst_idx_dev=dst,
                accumulate=(pmat is not None or tgt_p is not None), wait_for=[evt],
            )
        if batched:
            evt = run_octant_butterfly_scatter_batch(
                q, y_oct, om, self._tgt_gidx_c_dev if gidx is None else gidx,
                pot_dev, accumulate=accumulate, transform=self.config.transform,
                wait_for=[evt],
            )
        else:
            evt = self._run_octant_butterfly_scatter(
                y_oct, pot_dev, accumulate=accumulate,
                tgt_gidx_dev=gidx, oct_meta=om, wait_for=[evt],
            )
        del y_oct
    return evt


def _decode_u_H_to_pot_impl(
    self: Any, u_H: pyopencl.array.Array, pot_dev: pyopencl.array.Array, *,
    accumulate: bool, extra_tail_by_lev: dict[int, _TailEntry] | None,
    wait_for: list[cl.Event], batched: bool = False,
) -> cl.Event:
    """Unified single-RHS and multi-RHS ``u_H`` + optional tail decoder."""
    n_rhs = int(u_H.shape[1]) if batched else None
    k_rhs = 1 if n_rhs is None else n_rhs
    u_flat = (
        u_H.reshape(self.plan.n_tboxes * k_rhs, self.n_tgt_H) if batched else u_H
    )
    if self.is_homogeneous:
        tails = list(extra_tail_by_lev.values()) if extra_tail_by_lev else []
        slices = [
            (self.plan.n_tboxes, self._V_H_oct_unit_dev, None, None, None, tails)
        ]
    else:
        slices = []
        for lv in self._active_tgt_levels:
            if extra_tail_by_lev and lv in extra_tail_by_lev:
                ti, tp, tgt_p, tg = extra_tail_by_lev[lv]
                tlv = [(ti, tp, None, tg)]
            else:
                tgt_p, tg, tlv = (
                    self._tgt_pos_by_lev_dev[lv], self._tgt_gidx_by_lev_dev[lv], []
                )
            slices.append(
                (int(tgt_p.size), self._V_H_oct_by_lev_dev[lv], tgt_p, None, tg, tlv)
            )
    evt = _merge_events(self.wrangler.queue, extra=wait_for)
    return _octant_matvec_scatter(
        self, u_flat, pot_dev, slices, accumulate=accumulate, n_rhs=n_rhs, evt=evt
    )


def _decode_extra_tail_impl(
    self: Any, extra_tail_by_lev: dict[int, _TailEntry],
    pot_dev: pyopencl.array.Array, oct_meta: _OctantButterflyMeta, *,
    dtype: np.dtype[Any], wait_for: list[cl.Event],
) -> cl.Event:
    """Decode standalone per-level octant tail contributions into *pot_dev*."""
    evt = _merge_events(self.wrangler.queue, extra=wait_for)
    slices = (
        [(self.plan.n_tboxes, None, None, None, None,
          list(extra_tail_by_lev.values()))]
        if self.is_homogeneous else [
            (int(tp.size), None, None, None, tg, [(ti, pm, None, tg)])
            for ti, pm, tp, tg in extra_tail_by_lev.values()
        ]
    )
    return _octant_matvec_scatter(
        self, None, pot_dev, slices, accumulate=True, n_rhs=None,
        evt=evt, oct_meta=oct_meta, dtype=dtype,
    )


def _dispatch_single_list1(
    self: Any, st: _TargetKernelState, src_act_dev: pyopencl.array.Array,
    box_disp_mass: pyopencl.array.Array | None, wait_for: list[cl.Event] | None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Dispatch single-RHS compressed List 1 across orbit/stream/SVD/CSR modes."""
    _, cla = _require_pyopencl()
    q, alloc, plan, tf = (
        self.wrangler.queue, self._mem_pool, st.plan, self.config.transform
    )
    dkw = {
        "box_disp_mass_dev": box_disp_mass, "csr_starts_dev": plan.csr_starts_dev,
        "pair_sbox_dev": plan.pair_sbox_dev, "n_pairs": plan.n_pairs,
        "wait_for": wait_for,
    }
    g_thresh = self.config.list1_stream_gemm_threshold_bytes
    if st.orbit_tables is not None and st.orbit_plan is not None:
        u_f = cla.empty(
            q, (plan.n_tboxes + st.orbit_plan.pad_rows, self.n_tgt_H),
            dtype=self.dtype, allocator=alloc,
        )
        evt = run_orbit_resident_list1(
            q, src_act_dev, st.orbit_tables, st.orbit_plan, u_f, transform=tf,
            allocator=alloc, backend=self.config.effective_backend,
            fold=self.uses_folded_list1, **dkw,
        )
        return u_f[: plan.n_tboxes], evt
    if st.stream_plan is not None:
        u_f = cla.empty(
            q, (plan.n_tboxes + st.stream_plan.pad_rows, self.n_tgt_H),
            dtype=self.dtype, allocator=alloc,
        )
        if st.T_cases_fp16_bits is not None and st.T_cases_fp16_scales is not None:
            evt = run_fp16_case_list1(
                q, src_act_dev, st.T_cases_fp16_bits, st.T_cases_fp16_scales,
                st.stream_plan, u_f, svd_factors=st.svd_factors,
                transform=tf, allocator=alloc, **dkw,
            )
        elif st.T_cases_T_host is not None or (
            st.svd_factors is not None and st.svd_factors.factors_host is not None
        ):
            evt = run_streamed_list1(
                q, src_act_dev, st.T_cases_T_host, st.stream_plan, u_f,
                svd_factors=st.svd_factors, transform=tf,
                gemm_threshold_bytes=g_thresh, allocator=alloc, **dkw,
            )
        elif st.svd_factors is not None:
            evt = run_resident_hybrid_list1(
                q, src_act_dev, st.T_cases_T_dev, st.stream_plan, u_f,
                svd_factors=st.svd_factors, transform=tf,
                gemm_threshold_bytes=g_thresh, allocator=alloc, **dkw,
            )
        else:
            assert (
                st.T_cases_T_dev is not None
                and not isinstance(st.T_cases_T_dev, dict)
            )
            evt = run_resident_case_list1_gpu(
                q, src_act_dev, st.T_cases_T_dev, st.stream_plan, u_f, **dkw
            )
        return u_f[: plan.n_tboxes], evt

    assert (
        st.T_cases_T_dev is not None and not isinstance(st.T_cases_T_dev, dict)
    )
    assert plan.csr_starts_dev is not None and plan.pair_sbox_dev is not None
    assert st.pair_cid_dev is not None and st.pair_scale_dev is not None
    u_H = cla.empty(
        q, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc
    )
    evt = run_compressed_list1_csr(
        q, src_act_dev, st.T_cases_T_dev, plan.csr_starts_dev, plan.pair_sbox_dev,
        st.pair_cid_dev, st.pair_scale_dev, u_H, n_pairs=plan.n_pairs,
        box_disp_mass_dev=box_disp_mass, gpu_plan=st.gpu_plan, cpu_plan=st.cpu_plan,
        transform=tf, wait_for=wait_for,
    )
    return u_H, evt


def _eval_direct_target_impl(
    self: Any, st: _TargetKernelState, src_raw: pyopencl.array.Array,
    src_act: pyopencl.array.Array, pot_dev: pyopencl.array.Array, *,
    defer_decode: bool, evt: cl.Event, batched: bool = False,
) -> tuple[pyopencl.array.Array | None, cl.Event]:
    """Unified single-RHS and multi-RHS online ``u_p`` + List 1 evaluation."""
    cl, cla = _require_pyopencl()
    q, alloc, plan, tf = (
        self.wrangler.queue, self._mem_pool, st.plan, self.config.transform
    )
    n_rhs = int(src_act.shape[1]) if batched else None
    k_rhs = 1 if n_rhs is None else n_rhs
    src_flat = (
        src_raw.reshape(plan.n_active_boxes * k_rhs, self.n_src_raw)
        if batched else src_raw
    )
    up_slices = (
        [(plan.n_tboxes, st.S_up_oct_unit, self._tbox_active_dev,
          st.tbox_up_scale_dev, None, [])]
        if self.is_homogeneous else [
            (int(self._tgt_act_by_lev_dev[lv].size), st.S_up_oct_by_lev[lv],
             self._tgt_act_by_lev_dev[lv], None, self._tgt_gidx_by_lev_dev[lv], [])
            for lv in self._active_tgt_levels
        ]
    )
    evt = _octant_matvec_scatter(
        self, src_flat, pot_dev, up_slices, accumulate=False, n_rhs=n_rhs, evt=evt
    )

    dm: pyopencl.array.Array | None = None
    if st.disp_w_src_dev is not None:
        assert st.disp_source_factor_dev is not None
        dm_sh = (plan.n_active_boxes, k_rhs) if batched else (plan.n_active_boxes,)
        dm_arr = cla.empty(q, dm_sh, dtype=self.dtype, allocator=alloc)
        evt = (run_box_disp_mass_batch if batched else run_box_disp_mass)(
            q, src_act, st.disp_w_src_dev, st.disp_source_factor_dev,
            dm_arr, transform=tf, wait_for=[evt],
        )
        dm = dm_arr

    if not batched:
        u_H, evt = _dispatch_single_list1(self, st, src_act, dm, [evt])
    else:
        dkw = {
            "box_disp_mass_dev": dm, "csr_starts_dev": plan.csr_starts_dev,
            "pair_sbox_dev": plan.pair_sbox_dev, "n_pairs": plan.n_pairs,
            "wait_for": [evt],
        }
        u_H = cla.empty(
            q, (plan.n_tboxes, k_rhs, self.n_tgt_H), dtype=self.dtype,
            allocator=alloc,
        )
        if st.orbit_tables is not None and st.orbit_plan is not None:
            evt = run_orbit_resident_list1_batch(
                q, src_act, st.orbit_tables, st.orbit_plan, u_H, transform=tf,
                allocator=alloc, backend=self.config.effective_backend,
                fold=self.uses_folded_list1, **dkw,
            )
        elif (
            st.stream_plan is not None
            and st.T_cases_fp16_bits is None
            and st.svd_factors is None
        ):
            evt = run_case_list1_batch(
                q, src_act, st.T_cases_T_dev, st.T_cases_T_host, st.stream_plan,
                u_H, transform=tf, allocator=alloc, **dkw,
            )
        else:
            evt.wait()
            src_h = src_act.get(queue=q)
            u_H_h = np.empty(
                (plan.n_tboxes, k_rhs, self.n_tgt_H), dtype=self.dtype
            )
            disp_h = dm.get(queue=q) if dm is not None else None
            for k_i in range(k_rhs):
                s_k = cla.to_device(
                    q, np.ascontiguousarray(src_h[:, k_i, :]), allocator=alloc
                )
                d_k = (
                    cla.to_device(
                        q, np.ascontiguousarray(disp_h[:, k_i]), allocator=alloc
                    )
                    if disp_h is not None else None
                )
                u_k, ev_k = _dispatch_single_list1(self, st, s_k, d_k, None)
                ev_k.wait()
                u_H_h[:, k_i, :] = u_k.get(queue=q)
                del s_k, u_k, d_k
            cl.enqueue_copy(q, u_H.data, np.ascontiguousarray(u_H_h))
            evt = cl.enqueue_marker(q)

    del dm
    if defer_decode:
        u_H.add_event(evt)
        return u_H, evt
    evt = _decode_u_H_to_pot_impl(
        self, u_H, pot_dev, accumulate=True, extra_tail_by_lev=None,
        wait_for=[evt], batched=batched,
    )
    del u_H
    return None, evt


def _get_batch_box_indices_impl(
    self: Any, base_idx_dev: pyopencl.array.Array | None, n_boxes: int, n_rhs: int
) -> pyopencl.array.Array:
    """Expand ``base_idx`` to interleaved ``(b, k) -> base_idx[b]*K + k``."""
    if base_idx_dev is None:
        return self._get_box_range(n_boxes * n_rhs)
    key = (_array_layout_cache_token(base_idx_dev), int(n_boxes), int(n_rhs))
    hit, cached = _weak_cache_get(self._batch_idx_cache, key)
    if hit:
        return cached
    _, cla = _require_pyopencl()
    q = self.wrangler.queue
    base_h = base_idx_dev.get(queue=q).astype(np.int64, copy=False)
    exp = (
        base_h[:, None] * np.int64(n_rhs) + np.arange(n_rhs, dtype=np.int64)[None, :]
    ).ravel()
    arr_dev = cla.to_device(q, _compact_index_array(exp))
    _weak_cache_put(self._batch_idx_cache, key, arr_dev, (base_idx_dev,))
    return arr_dev


def _get_batch_box_scales_impl(
    self: Any, base_scale_dev: pyopencl.array.Array, n_rhs: int
) -> pyopencl.array.Array:
    """Repeat per-box scale vector across ``n_rhs`` contiguous RHS slots."""
    key = (_array_layout_cache_token(base_scale_dev), int(n_rhs))
    hit, cached = _weak_cache_get(self._batch_scale_cache, key)
    if hit:
        return cached
    _, cla = _require_pyopencl()
    q = self.wrangler.queue
    arr_dev = cla.to_device(
        q, np.ascontiguousarray(np.repeat(base_scale_dev.get(queue=q), int(n_rhs)))
    )
    _weak_cache_put(self._batch_scale_cache, key, arr_dev, (base_scale_dev,))
    return arr_dev


def _normalize_batch_rhs_input_impl(
    self: Any, arr: Any, *, rhs_axis: int
) -> tuple[pyopencl.array.Array, bool, bool]:
    """Normalize a 2D multi-RHS density array to contiguous ``(K, n_pts)``."""
    if rhs_axis not in (0, 1, -1):
        raise ValueError(f"rhs_axis must be 0 or -1 (or 1), got {rhs_axis!r}")
    _, cla = _require_pyopencl()
    q, is_dev, is_tr = self.wrangler.queue, _is_cl_array(arr), rhs_axis in (1, -1)
    a_use: Any = arr.with_queue(q) if is_dev else np.asarray(arr)
    if a_use.ndim != 2:
        raise ValueError(
            f"multi-RHS input must be 2D of shape (K, N) or (N, K), "
            f"got {a_use.shape}"
        )
    if is_dev and not is_tr and a_use.flags.c_contiguous:
        return a_use, True, False
    h = a_use.get(queue=q) if is_dev else a_use
    return cla.to_device(q, np.ascontiguousarray(h.T if is_tr else h)), is_dev, is_tr
