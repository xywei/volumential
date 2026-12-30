# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Native-C stage executors for :class:`TaylorM2LFarFieldEngine`."""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime import native_c_backend as _ncb
from volumential._runtime.native_c_backend import (
    DIRECT_CALLS,
    DirectCalls,
    per_box_rescale_native_c,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l._native_c import _bundles as _b
from volumential.fmm.taylor_m2l._native_c._mirrors import (
    _BesselOpsHost,
    _LevelM2LHost,
    _List34LevelHost,
    _mirror_hierarchy_plan,
    _mirror_level_m2l_plan,
    _mirror_list4_plan,
    _mirror_list34_level_plan,
    _MonomialOpsHost,
    _RSROpsHost,
)


def _run_t2e_azimuthal_native_c(
    dt_str: str,
    mh: _MonomialOpsHost,
    ax: int,
    c_flat: np.ndarray,
    w_re: np.ndarray,
    w_im: np.ndarray,
) -> None:
    """Dispatch box-tiled AVX-512 azimuthal T2E with exact remainder tail."""
    n_b, n_lam, n_ch_p = (
        int(c_flat.shape[0]), int(c_flat.shape[1]), int(c_flat.shape[2])
    )
    n_exp_ax, tile_b = int(w_re.shape[1]), 8
    can_tile = (
        n_b >= tile_b
        and int(mh.even_ch_idx.size) <= 64
        and int(mh.odd_ch_idx.size) <= 64
    )
    if can_tile:
        n_g = n_b // tile_b
        n_main = n_g * tile_b
        _b._t2e_azimuthal_tiled_knl(dt_str, tile_b)(
            c_flat=c_flat[:n_main].reshape(n_g, tile_b, n_lam, n_ch_p),
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_ch_idx=mh.even_ch_idx, odd_ch_idx=mh.odd_ch_idx,
            az_ev_t=mh.az_t2e_ev_t[ax], az_od_t=mh.az_t2e_od_t[ax],
            w_re=w_re[:n_main].reshape(n_g, tile_b, n_exp_ax),
            w_im=w_im[:n_main].reshape(n_g, tile_b, n_exp_ax),
        )
        if n_main == n_b:
            return
        c_flat, w_re, w_im = c_flat[n_main:], w_re[n_main:], w_im[n_main:]
    _b._t2e_azimuthal_ring_knl(dt_str)(
        c_flat=c_flat, ring_mode_idx=mh.ring_mode_rows[ax],
        even_ch_idx=mh.even_ch_idx, odd_ch_idx=mh.odd_ch_idx,
        az_ev=mh.az_t2e_ev[ax], az_od=mh.az_t2e_od[ax], w_re=w_re, w_im=w_im,
    )


def _run_e2t_azimuthal_native_c(
    dt_str: str,
    mh: _MonomialOpsHost,
    ax: int,
    v_re: np.ndarray,
    v_im: np.ndarray,
    d_out: np.ndarray,
) -> None:
    """Dispatch box-tiled AVX-512 adjoint azimuthal E2T with remainder tail."""
    n_b, n_lam, n_m = int(d_out.shape[0]), int(d_out.shape[2]), int(d_out.shape[3])
    n_exp_ax, tile_b = int(v_re.shape[1]), 8
    can_tile = (
        n_b >= tile_b
        and int(mh.even_m_idx.size) <= 32
        and int(mh.odd_m_idx.size) <= 32
    )
    if can_tile:
        n_g = n_b // tile_b
        n_main = n_g * tile_b
        _b._e2t_azimuthal_tiled_knl(dt_str, tile_b)(
            v_re=v_re[:n_main].reshape(n_g, tile_b, n_exp_ax),
            v_im=v_im[:n_main].reshape(n_g, tile_b, n_exp_ax),
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_m_idx=mh.even_m_idx, odd_m_idx=mh.odd_m_idx,
            az_c_ev_t=mh.az_e2t_c_ev_t[ax], az_s_ev_t=mh.az_e2t_s_ev_t[ax],
            az_c_od_t=mh.az_e2t_c_od_t[ax], az_s_od_t=mh.az_e2t_s_od_t[ax],
            d_out=d_out[:n_main].reshape(n_g, tile_b, 2, n_lam, n_m),
        )
        if n_main == n_b:
            return
        v_re, v_im, d_out = v_re[n_main:], v_im[n_main:], d_out[n_main:]
    _b._e2t_azimuthal_ring_knl(dt_str)(
        v_re=v_re, v_im=v_im, ring_mode_idx=mh.ring_mode_rows[ax],
        even_m_idx=mh.even_m_idx, odd_m_idx=mh.odd_m_idx,
        az_c_ev=mh.az_e2t_c_ev[ax], az_s_ev=mh.az_e2t_s_ev[ax],
        az_c_od=mh.az_e2t_c_od[ax], az_s_od=mh.az_e2t_s_od[ax], d_out=d_out,
    )


def _run_precomp_e2e_csr_native_c(
    w_re: np.ndarray,
    w_im: np.ndarray,
    phi_re: np.ndarray,
    phi_im: np.ndarray,
    pair_sbox_rows: Rows,
    pair_cid_rows: Rows,
    v_re: np.ndarray,
    v_im: np.ndarray,
    *,
    use_fp16_storage: bool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute precomputed-shift diagonal E2E (FP64, FP32, FP16) in Native-C."""
    if v_re.size == 0:
        return
    on = calls.on
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re, temporary=True, calls=calls)
        wi_b, wi_s = per_box_rescale_native_c(w_im, temporary=True, calls=calls)
        on(_b._e2e_precomp_fp16_knl())(
            w_re_bits=wr_b, w_im_bits=wi_b, w_re_scales=wr_s, w_im_scales=wi_s,
            phi_re=phi_re, phi_im=phi_im, pair_sbox=pair_sbox_rows,
            pair_cid=pair_cid_rows, v_re=v_re, v_im=v_im,
        )
        return
    on(_b._e2e_precomp_knl(np.dtype(v_re.dtype).str))(
        w_re=w_re, w_im=w_im, phi_re=phi_re, phi_im=phi_im,
        pair_sbox=pair_sbox_rows, pair_cid=pair_cid_rows, v_re=v_re, v_im=v_im,
    )


def _run_sep_e2e_csr_native_c(
    w_re: np.ndarray,
    w_im: np.ndarray,
    dec_pow: np.ndarray,
    u_re_pow: np.ndarray,
    u_im_pow: np.ndarray,
    v_re_pow: np.ndarray,
    v_im_pow: np.ndarray,
    cid_du_abs: np.ndarray,
    cid_du_sgn: np.ndarray,
    cid_dv_abs: np.ndarray,
    cid_dv_sgn: np.ndarray,
    cid_dd_idx: np.ndarray,
    pair_sbox_rows: Rows,
    pair_cid_rows: Rows,
    v_re: np.ndarray,
    v_im: np.ndarray,
    *,
    use_fp16_storage: bool,
) -> None:
    """Execute separable 1D-factored E2E (FP64, FP32, or FP16-mixed) in Native-C."""
    if v_re.size == 0:
        return
    common = {
        "dec_pow": dec_pow, "u_re_pow": u_re_pow, "u_im_pow": u_im_pow,
        "v_re_pow": v_re_pow, "v_im_pow": v_im_pow,
        "cid_du_abs": cid_du_abs, "cid_du_sgn": cid_du_sgn,
        "cid_dv_abs": cid_dv_abs, "cid_dv_sgn": cid_dv_sgn,
        "cid_dd_idx": cid_dd_idx,
        "pair_sbox": pair_sbox_rows, "pair_cid": pair_cid_rows,
        "v_re": v_re, "v_im": v_im,
    }
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re, temporary=True)
        wi_b, wi_s = per_box_rescale_native_c(w_im, temporary=True)
        _b._e2e_sep_fp16_knl()(
            w_re_bits=wr_b, w_im_bits=wi_b, w_re_scales=wr_s, w_im_scales=wi_s,
            **common,
        )
        return
    _b._e2e_sep_knl(np.dtype(v_re.dtype).str)(w_re=w_re, w_im=w_im, **common)


def _run_scalar_e2e_cone_native_c(
    plan_lv: _LevelM2LHost,
    ops_h: _MonomialOpsHost | _BesselOpsHost,
    cone_id: int,
    dt: np.dtype[Any],
    n_exp_ax: int,
    w0_re: np.ndarray,
    w0_im: np.ndarray,
    v0_re: np.ndarray,
    v0_im: np.ndarray,
    *,
    use_fp16_e2e: bool,
    scratch_pool: _ncb.HostScratchPool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute single-channel CGR99 merge-shift-split or direct E2E for one cone."""
    on = calls.on
    dt_str = dt.str
    ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
    ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
    ms = ms_z if ms_z is not None else ms_y
    if ms is not None:
        u_re = scratch_pool.get("ms_u_re", (ms.n_src_slabs, n_exp_ax), dt)
        u_im = scratch_pool.get("ms_u_im", (ms.n_src_slabs, n_exp_ax), dt)
        q_re = scratch_pool.get("ms_q_re", (ms.n_tgt_slabs, n_exp_ax), dt)
        q_im = scratch_pool.get("ms_q_im", (ms.n_tgt_slabs, n_exp_ax), dt)
        on(_b._e2e_merge_knl(dt_str))(
            w_re=w0_re, w_im=w0_im, slab_children=ms.src_children,
            slab_valid=ms.src_valid, sh_re=ms.merge_re, sh_im=ms.merge_im,
            u_re=u_re, u_im=u_im,
        )
        _run_precomp_e2e_csr_native_c(
            u_re, u_im, ms.slab_phi_re, ms.slab_phi_im,
            ms.slab_sbox_rows, ms.slab_cid_rows, q_re, q_im,
            use_fp16_storage=use_fp16_e2e, calls=calls,
        )
        if ms_z is not None:
            on(_b._e2e_split_z_knl(dt_str))(
                q_re=q_re, q_im=q_im, tgt_slab0=ms_z.tgt_slab0,
                tgt_slab1=ms_z.tgt_slab1, tgt_has1=ms_z.tgt_has1,
                tgt_use_decay0=ms_z.tgt_use_decay0, tgt_xy_id=ms_z.tgt_xy_id,
                decay_one=ms_z.decay_one, xy_re=ms_z.split_xy_re,
                xy_im=ms_z.split_xy_im, v_re=v0_re, v_im=v0_im,
            )
        else:
            assert ms_y is not None
            on(_b._e2e_split_y_knl(dt_str))(
                q_re=q_re, q_im=q_im, tgt_slab=ms_y.tgt_slab,
                tgt_x_id=ms_y.tgt_x_id, x_re=ms_y.split_x_re,
                x_im=ms_y.split_x_im, v_re=v0_re, v_im=v0_im,
            )
        return
    csr_c = plan_lv.direct_cones[cone_id]
    assert csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
    _run_precomp_e2e_csr_native_c(
        w0_re, w0_im, ops_h.cone_phi_re[cone_id], ops_h.cone_phi_im[cone_id],
        csr_c.pair_sbox_rows, csr_c.pair_cid_rows, v0_re, v0_im,
        use_fp16_storage=use_fp16_e2e, calls=calls,
    )


def _is_contiguous_range_idx(idx: np.ndarray) -> int | None:
    """Return start index if 1D *idx* equals ``arange(s0, s0 + len(idx))``."""
    n = int(idx.size)
    if n == 0:
        return 0
    s0 = int(idx[0])
    if int(idx[-1]) != s0 + n - 1:
        return None
    if n <= 2 or bool(np.array_equal(idx, np.arange(s0, s0 + n, dtype=idx.dtype))):
        return s0
    return None


def run_taylor_p2m_native_c(
    src_weights: np.ndarray,
    box_gidx: np.ndarray,
    p2m_mat: np.ndarray,
    dst_idx: np.ndarray,
    mpole: np.ndarray,
    *,
    p2m_mat_t: np.ndarray | None = None,
    scratch_pool: _ncb.HostScratchPool | None = None,
    mode: str = "auto",
) -> None:
    """Run volume ``P2M`` on host NumPy buffers via BLAS GEMM or Loopty P2M."""
    if box_gidx.size == 0 or mpole.size == 0:
        return
    n_boxes = int(box_gidx.shape[0])
    n_q, n_modes = int(p2m_mat.shape[0]), int(p2m_mat.shape[1])
    dt = np.dtype(mpole.dtype)
    use_gemm = mode == "gemm" or (
        mode == "auto" and n_boxes >= 64 and n_q * n_modes >= 4096
    )
    if not use_gemm:
        mat_t = (
            p2m_mat_t
            if p2m_mat_t is not None
            else np.ascontiguousarray(p2m_mat.T, dtype=dt)
        )
        _b._p2m_contig_knl(dt.str)(
            src_weights=src_weights, box_gidx=box_gidx, p2m_mat_t=mat_t,
            dst_idx=dst_idx, mpole=mpole,
        )
        return

    b_chunk = min(n_boxes, max(128, min(1024, (1 << 19) // max(n_q, 1))))
    gather_knl = _b._gather_weights_knl(dt.str)
    w_buf = (
        scratch_pool.get("p2m_w_chunk", (b_chunk, n_q), dt)
        if scratch_pool is not None
        else np.empty((b_chunk, n_q), dtype=dt)
    )
    d0_contig = _is_contiguous_range_idx(dst_idx)
    mp_buf = (
        None
        if d0_contig is not None
        else (
            scratch_pool.get("p2m_mp_chunk", (b_chunk, n_modes), dt)
            if scratch_pool is not None
            else np.empty((b_chunk, n_modes), dtype=dt)
        )
    )
    for b0 in range(0, n_boxes, b_chunk):
        b1 = min(b0 + b_chunk, n_boxes)
        w_view = w_buf[: b1 - b0]
        gather_knl(src_weights=src_weights, box_gidx=box_gidx[b0:b1], x_src=w_view)
        if d0_contig is not None:
            np.matmul(
                w_view, p2m_mat, out=mpole[d0_contig + b0 : d0_contig + b1]
            )
        else:
            assert mp_buf is not None
            mp_view = mp_buf[: b1 - b0]
            np.matmul(w_view, p2m_mat, out=mp_view)
            mpole[dst_idx[b0:b1]] = mp_view


def run_taylor_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    par_xor: np.ndarray,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: _ncb.HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run :math:`2^d` orthant Walsh--Hadamard M2M on host NumPy buffers."""
    on = calls.on
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    wh_buf = scratch_pool.get(
        "wh_buf", (hplan.n_parents, int(wh_signs.shape[0]), int(mp_child.shape[1])),
        dt,
    )
    on(_b._octant_wh_fwd_knl(dt.str))(
        mpole_child=mp_child, child_ids=hplan.child_ids,
        child_valid=hplan.child_valid, wh_signs=wh_signs, wh_buf=wh_buf,
    )
    on(_b._m2m_wh_knl(dt.str, True))(
        wh_buf=wh_buf, t_m2m=hplan.t_m2m,
        par_xor=hplan.par_xor if hplan.par_xor is not None else par_xor,
        dst_parent=hplan.parent_local_ids, mpole_parent=mp_parent,
    )


def run_taylor_l2l_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
    scratch_pool: _ncb.HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run :math:`2^d` orthant Walsh--Hadamard L2L on host NumPy buffers."""
    on = calls.on
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0 or hplan.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    wh_loc = scratch_pool.get(
        "wh_loc",
        (hplan.n_parents, int(wh_signs.shape[0]), int(loc_child.shape[1])),
        dt,
    )
    on(_b._l2l_wh_knl(dt.str))(
        loc_parent=loc_parent, src_parent=hplan.parent_local_ids,
        t_l2l_val=hplan.t_l2l_val, t_l2l_row=hplan.t_l2l_row, wh_loc=wh_loc,
    )
    on(_b._octant_wh_bwd_knl(dt.str))(
        wh_loc=wh_loc, wh_signs=wh_signs,
        child_parent_idx=hplan.active_child_parent,
        child_oct=hplan.active_child_oct, child_dst=hplan.active_child_dst,
        loc_child=loc_child,
    )


def _rsr_m2m_common_kw(rsr: _RSROpsHost) -> dict[str, Any]:
    """Build static operator kwargs shared by bulk and tail RSR M2M calls."""
    return {
        "ch_sz": rsr.ch_sz, "mid_sz": rsr.mid_sz,
        "mid_pz": rsr.mid_pz, "par_pz": rsr.par_pz,
        "t1_col": rsr.t1_col, "t1_val": rsr.t1_val,
        "t2_col": rsr.t2_col, "t2_val": rsr.t2_val,
        "t3_col": rsr.t3_col, "t3_val": rsr.t3_val,
        "wm_t_col": rsr.wm_t_col, "wm_t_val": rsr.wm_t_val,
        "wp_t_col": rsr.wp_t_col, "wp_t_val": rsr.wp_t_val,
    }


def _rsr_l2l_common_kw(rsr: _RSROpsHost) -> dict[str, Any]:
    """Build static operator kwargs shared by bulk and tail RSR L2L calls."""
    return {
        "ch_sz": rsr.ch_sz, "mid_sz": rsr.mid_sz,
        "wp_col": rsr.wp_col, "wp_val": rsr.wp_val,
        "wm_col": rsr.wm_col, "wm_val": rsr.wm_val,
        "t3e_col": rsr.t3_l2l_ev_col, "t3e_val": rsr.t3_l2l_ev_val,
        "t3o_col": rsr.t3_l2l_od_col, "t3o_val": rsr.t3_l2l_od_val,
        "t2e_col": rsr.t2_l2l_ev_col, "t2e_val": rsr.t2_l2l_ev_val,
        "t2o_col": rsr.t2_l2l_od_col, "t2o_val": rsr.t2_l2l_od_val,
        "t1e_col": rsr.t1_l2l_ev_col, "t1e_val": rsr.t1_l2l_ev_val,
        "t1o_col": rsr.t1_l2l_od_col, "t1o_val": rsr.t1_l2l_od_val,
    }


def run_taylor_rsr_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: _ncb.HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run parent-tiled AVX-512 Fused Cyclic RSR M2M on host NumPy buffers."""
    _ = scratch_pool
    on = calls.on
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    n_par = int(hplan.n_parents)
    if n_par == 0:
        return
    assert hplan.rsr_ops is not None
    dt_str = np.dtype(mp_parent.dtype).str
    common = _rsr_m2m_common_kw(hplan.rsr_ops)
    n_g8 = n_par // 8
    n_bulk = n_g8 * 8
    if n_g8 > 0:
        on(_b._rsr_cyclic_m2m_knl(dt_str, 8))(
            mpole_child=mp_child,
            child_ids=hplan.child_ids[:n_bulk].reshape((n_g8, 8, 2, 2, 2)),
            child_valid=hplan.child_valid[:n_bulk].reshape((n_g8, 8, 2, 2, 2)),
            dst_parent=hplan.parent_local_ids[:n_bulk].reshape((n_g8, 8)),
            mpole_parent=mp_parent, **common,
        )
    if n_bulk < n_par:
        n_tail = n_par - n_bulk
        on(_b._rsr_cyclic_m2m_knl(dt_str, 1))(
            mpole_child=mp_child,
            child_ids=hplan.child_ids[n_bulk:].reshape((n_tail, 1, 2, 2, 2)),
            child_valid=hplan.child_valid[n_bulk:].reshape((n_tail, 1, 2, 2, 2)),
            dst_parent=hplan.parent_local_ids[n_bulk:].reshape((n_tail, 1)),
            mpole_parent=mp_parent, **common,
        )


def run_taylor_rsr_l2l_native_c(
    queue: Any,
    hplan_dev: Any,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
    scratch_pool: _ncb.HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run parent-tiled AVX-512 Fused Cyclic RSR L2L on host NumPy buffers."""
    _ = scratch_pool
    on = calls.on
    hplan = _mirror_hierarchy_plan(queue, hplan_dev)
    n_par = int(hplan.n_parents)
    if n_par == 0 or hplan.n_active_children == 0:
        return
    assert hplan.rsr_ops is not None
    dt_str = np.dtype(loc_child.dtype).str
    common = _rsr_l2l_common_kw(hplan.rsr_ops)
    n_g8 = n_par // 8
    n_bulk = n_g8 * 8
    if (
        n_g8 > 0
        and hplan.grp_child_dst_bulk8 is not None
        and hplan.grp_child_bi_bulk8 is not None
        and hplan.grp_child_oct_bulk8 is not None
    ):
        on(_b._rsr_cyclic_l2l_knl(dt_str, 8))(
            loc_parent=loc_parent,
            src_parent=hplan.parent_local_ids[:n_bulk].reshape((n_g8, 8)),
            grp_child_dst=hplan.grp_child_dst_bulk8,
            grp_child_bi=hplan.grp_child_bi_bulk8,
            grp_child_oct=hplan.grp_child_oct_bulk8,
            loc_child=loc_child, **common,
        )
    if (
        n_bulk < n_par
        and hplan.grp_child_dst_tail1 is not None
        and hplan.grp_child_bi_tail1 is not None
        and hplan.grp_child_oct_tail1 is not None
    ):
        n_tail = n_par - n_bulk
        on(_b._rsr_cyclic_l2l_knl(dt_str, 1))(
            loc_parent=loc_parent,
            src_parent=hplan.parent_local_ids[n_bulk:].reshape((n_tail, 1)),
            grp_child_dst=hplan.grp_child_dst_tail1,
            grp_child_bi=hplan.grp_child_bi_tail1,
            grp_child_oct=hplan.grp_child_oct_tail1,
            loc_child=loc_child, **common,
        )


def run_taylor_l2p_native_c(
    loc: np.ndarray,
    src_idx: np.ndarray,
    l2p_mat: np.ndarray,
    box_gidx: np.ndarray,
    pot: np.ndarray,
    *,
    accumulate: bool = False,
    l2p_mat_t: np.ndarray | None = None,
    scratch_pool: _ncb.HostScratchPool | None = None,
    mode: str = "auto",
) -> None:
    """Run volume ``L2P`` on host NumPy buffers via BLAS GEMM or Loopty L2P."""
    if src_idx.size == 0 or pot.size == 0:
        return
    n_boxes = int(src_idx.shape[0])
    n_modes, n_q = int(l2p_mat.shape[0]), int(l2p_mat.shape[1])
    dt = np.dtype(pot.dtype)
    use_gemm = mode == "gemm" or (
        mode == "auto" and n_boxes >= 64 and n_q * n_modes >= 4096
    )
    if not use_gemm:
        mat_t = (
            l2p_mat_t
            if l2p_mat_t is not None
            else np.ascontiguousarray(l2p_mat.T, dtype=dt)
        )
        _b._l2p_contig_knl(dt.str, bool(accumulate))(
            loc=loc, src_idx=src_idx, l2p_mat_t=mat_t, box_gidx=box_gidx, pot=pot,
        )
        return

    b_chunk = min(n_boxes, max(128, min(1024, (1 << 19) // max(n_q, 1))))
    scatter_knl = (
        _b._scatter_pot_knl(dt.str) if accumulate else _b._scatter_pot_ow_knl(dt.str)
    )
    y_buf = (
        scratch_pool.get("l2p_y_chunk", (b_chunk, n_q), dt)
        if scratch_pool is not None
        else np.empty((b_chunk, n_q), dtype=dt)
    )
    s0_contig = _is_contiguous_range_idx(src_idx)
    for b0 in range(0, n_boxes, b_chunk):
        b1 = min(b0 + b_chunk, n_boxes)
        loc_blk = (
            loc[s0_contig + b0 : s0_contig + b1]
            if s0_contig is not None
            else loc[src_idx[b0:b1]]
        )
        y_view = y_buf[: b1 - b0]
        np.matmul(loc_blk, l2p_mat, out=y_view)
        scatter_knl(y_box=y_view, box_gidx=box_gidx[b0:b1], pot=pot)


def run_taylor_level_monomial_exp_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    use_fp16_e2e: bool,
    scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Execute ``monomial_exp`` :math:`2d`-cone M2L on host NumPy arrays."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.monomial_ops is not None
    mh = plan_lv.monomial_ops
    ops = mh.ops
    dt = np.dtype(mh.work_dtype)
    dt_str, n_b = dt.str, plan_lv.n_src_lev
    n_gamma, n_m, n_rad, n_lam = (
        ops.n_gamma, ops.n_m, ops.n_rad_slots, ops.rule.n_lam
    )
    n_ch_p = 2 * n_m
    n_f = n_gamma * n_rad * n_ch_p
    is_bih, one = n_gamma == 4, 1.0
    lifting_ops = (
        plan_lv_dev.monomial_ops.lifting_ops
        if plan_lv_dev.monomial_ops is not None
        else None
    )
    g_scale = float(
        lifting_ops.global_scale if lifting_ops is not None else ops.global_scale
    )

    sparse_ow = _b._sparse_apply_knl(dt_str, False)
    sparse_acc = _b._sparse_apply_knl(dt_str, True)
    t2e_rad = (
        _b._t2e_radial_knl(dt_str, True)
        if is_bih
        else _b._t2e_radial_fast_knl(dt_str)
    )
    e2t_rad = (
        _b._e2t_radial_knl(dt_str, True)
        if is_bih
        else _b._e2t_radial_fast_knl(dt_str)
    )
    rot_tmp = scratch_pool.get("rot_tmp", (n_b, n_modes), dt)
    loc_rot = scratch_pool.get("loc_rot", (n_b, n_modes), dt)
    f_buf = scratch_pool.get("f_buf", (n_b, n_f), dt)
    f_loc = scratch_pool.get("f_loc", (n_b, n_f), dt)
    f_buf_4d = f_buf.reshape((n_b, n_gamma, n_rad, n_ch_p))
    f_loc_5d = f_loc.reshape((n_b, n_gamma, n_rad, 2, n_m))
    c_pos0 = scratch_pool.get("c_pos0", (n_b, n_lam, n_ch_p), dt)
    c_neg0 = scratch_pool.get("c_neg0", (n_b, n_lam, n_ch_p), dt)
    c_pos1 = scratch_pool.get("c_pos1", (n_b, n_lam, n_ch_p), dt) if is_bih else None
    c_neg1 = scratch_pool.get("c_neg1", (n_b, n_lam, n_ch_p), dt) if is_bih else None

    for ax in range(dim):
        cone_pos, cone_neg = 2 * ax, 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mp_frame = mp_lev
        else:
            sw_v = mh.swap_z2y_val if ax == 1 else mh.swap_z2x_val
            sw_c = mh.swap_z2y_col if ax == 1 else mh.swap_z2x_col
            sparse_ow(inp=mp_lev, w_val=sw_v, w_col=sw_c, scale=one, out=rot_tmp)
            mp_frame = rot_tmp
        sparse_ow(
            inp=mp_frame, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=one, out=f_buf
        )

        if not is_bih:
            t2e_rad(
                f_buf=f_buf_4d, lam2=mh.lam2, t2e_lm=mh.t2e_lm,
                t2e_lm_srho=mh.t2e_lm_srho, c_pos=c_pos0, c_neg=c_neg0,
            )
        else:
            assert c_pos1 is not None and c_neg1 is not None
            t2e_rad(
                f_buf=f_buf_4d, lam_pows=mh.lam_pows, s_rho=mh.s_rho,
                ch_bits_lsb=mh.ch_bits_lsb, c_pos0=c_pos0, c_neg0=c_neg0,
                c_pos1=c_pos1, c_neg1=c_neg1,
            )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w0_re = scratch_pool.get("w0_re", (n_b, n_exp_ax), dt)
        w0_im = scratch_pool.get("w0_im", (n_b, n_exp_ax), dt)
        v0_re = scratch_pool.get("v0_re", (n_b, n_exp_ax), dt)
        v0_im = scratch_pool.get("v0_im", (n_b, n_exp_ax), dt)
        w1_re = scratch_pool.get("w1_re", (n_b, n_exp_ax), dt) if is_bih else None
        w1_im = scratch_pool.get("w1_im", (n_b, n_exp_ax), dt) if is_bih else None
        v1_re = scratch_pool.get("v1_re", (n_b, n_exp_ax), dt) if is_bih else None
        v1_im = scratch_pool.get("v1_im", (n_b, n_exp_ax), dt) if is_bih else None
        d_pos0 = scratch_pool.get("d_pos0", (n_b, 2, n_lam, n_m), dt)
        d_neg0 = scratch_pool.get("d_neg0", (n_b, 2, n_lam, n_m), dt)
        d_pos1 = (
            scratch_pool.get("d_pos1", (n_b, 2, n_lam, n_m), dt) if is_bih else None
        )
        d_neg1 = (
            scratch_pool.get("d_neg1", (n_b, 2, n_lam, n_m), dt) if is_bih else None
        )

        for cone_id, cr0, cr1, dr0, dr1, is_active in (
            (cone_pos, c_pos0, c_pos1, d_pos0, d_pos1, has_pos),
            (cone_neg, c_neg0, c_neg1, d_neg0, d_neg1, has_neg),
        ):
            if not is_active:
                zero_array_native_c(dr0)
                if is_bih and dr1 is not None:
                    zero_array_native_c(dr1)
                continue

            _run_t2e_azimuthal_native_c(dt_str, mh, ax, cr0, w0_re, w0_im)
            if is_bih:
                assert (
                    cr1 is not None and w1_re is not None and w1_im is not None
                    and v1_re is not None and v1_im is not None
                )
                _run_t2e_azimuthal_native_c(dt_str, mh, ax, cr1, w1_re, w1_im)
                csr_c = plan_lv.direct_cones[cone_id]
                assert (
                    csr_c.pair_sbox_rows is not None
                    and csr_c.pair_cid_rows is not None
                )
                _b._e2e_bih_precomp_knl(dt_str)(
                    w0_re=w0_re, w0_im=w0_im, w1_re=w1_re, w1_im=w1_im,
                    f_dd_pow=mh.f_dd_pow[ax], phi_re=mh.cone_phi_re[cone_id],
                    phi_im=mh.cone_phi_im[cone_id], cid_dd_idx=mh.cid_dd3[cone_id],
                    pair_sbox=csr_c.pair_sbox_rows, pair_cid=csr_c.pair_cid_rows,
                    v0_re=v0_re, v0_im=v0_im, v1_re=v1_re, v1_im=v1_im,
                )
            else:
                _run_scalar_e2e_cone_native_c(
                    plan_lv, mh, cone_id, dt, n_exp_ax, w0_re, w0_im, v0_re, v0_im,
                    use_fp16_e2e=use_fp16_e2e, scratch_pool=scratch_pool,
                )

            if lifting_ops is not None:
                from volumential.fmm.taylor_m2l._lifting import (
                    apply_cone_lifting_native_c,
                )

                apply_cone_lifting_native_c(
                    lifting_ops, cone_id, dt_str, v0_re, v0_im, w0_re, w0_im,
                    v1_re=v1_re, v1_im=v1_im, out1_re=w1_re, out1_im=w1_im,
                )
                e2t_v0_re, e2t_v0_im = w0_re, w0_im
                e2t_v1_re, e2t_v1_im = w1_re, w1_im
            else:
                e2t_v0_re, e2t_v0_im = v0_re, v0_im
                e2t_v1_re, e2t_v1_im = v1_re, v1_im

            _run_e2t_azimuthal_native_c(dt_str, mh, ax, e2t_v0_re, e2t_v0_im, dr0)
            if is_bih:
                assert (
                    e2t_v1_re is not None and e2t_v1_im is not None
                    and dr1 is not None
                )
                _run_e2t_azimuthal_native_c(
                    dt_str, mh, ax, e2t_v1_re, e2t_v1_im, dr1
                )

        if not is_bih:
            e2t_rad(
                d_pos=d_pos0, d_neg=d_neg0, e2t_w0=mh.e2t_w0, e2t_w1=mh.e2t_w1,
                f_loc=f_loc_5d,
            )
        else:
            assert d_pos1 is not None and d_neg1 is not None
            e2t_rad(
                d_pos0=d_pos0, d_neg0=d_neg0, d_pos1=d_pos1, d_neg1=d_neg1,
                lam_pows=mh.lam_pows, s_rho=mh.s_rho, m_bits_lsb=mh.m_bits_lsb,
                r_valid_m=mh.r_valid_m, f_loc=f_loc_5d,
            )

        if ax == 0:
            sparse_acc(
                inp=f_loc, w_val=mh.f2c_val, w_col=mh.f2c_col,
                scale=g_scale, out=loc_lev,
            )
        else:
            sparse_ow(
                inp=f_loc, w_val=mh.f2c_val, w_col=mh.f2c_col,
                scale=g_scale, out=loc_rot,
            )
            sw_tv = mh.swap_y2z_t_val if ax == 1 else mh.swap_x2z_t_val
            sw_tc = mh.swap_y2z_t_col if ax == 1 else mh.swap_x2z_t_col
            sparse_acc(
                inp=loc_rot, w_val=sw_tv, w_col=sw_tc, scale=one, out=loc_lev
            )

    if lifting_ops is not None:
        from volumential.fmm.taylor_m2l._lifting import (
            apply_cone_monopole_native_c,
        )

        apply_cone_monopole_native_c(
            lifting_ops, plan_lv, mh, mp_lev, loc_lev,
            dt_str=dt_str, monopole_knl=_b._bih_monopole_knl(dt_str),
        )
    elif abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        const_sc = float(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        _b._bih_monopole_knl(dt_str)(
            mpole=mp_lev, pair_sbox=plan_lv.all_cousins_sbox_rows,
            zero_mode=mh.zero_mode, const_scale=const_sc, loc=loc_lev,
        )


def run_taylor_level_bessel_exp_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    use_fp16_e2e: bool,
    scratch_pool: _ncb.HostScratchPool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute Legendre Spherical Bessel :math:`2d`-cone M2L on host NumPy."""
    on, zero = calls.on, calls.zero
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.bessel_ops is not None
    bh = plan_lv.bessel_ops
    ops = bh.ops
    dt = np.dtype(bh.work_dtype)
    dt_str, n_b = dt.str, plan_lv.n_src_lev
    n_gamma, n_m, n_lam = ops.n_gamma, ops.n_m, ops.rule.n_lam
    n_ch_p, is_bih, one = 2 * n_m, n_gamma == 4, 1.0
    g_scale = float(ops.global_scale)

    sparse_ow = on(_b._sparse_apply_knl(dt_str, False))
    sparse_acc = on(_b._sparse_apply_knl(dt_str, True))
    t2e_rad = on(_b._t2e_bessel_radial_knl(dt_str))
    t2e_az = on(_b._t2e_azimuthal_knl(dt_str))
    e2t_az = on(_b._e2t_azimuthal_knl(dt_str))
    e2t_rad_ow = on(_b._e2t_bessel_radial_knl(dt_str, False))
    e2t_rad_acc = on(_b._e2t_bessel_radial_knl(dt_str, True))
    rot_tmp = scratch_pool.get("b_rot_tmp", (n_b, n_modes), dt)
    loc_rot = scratch_pool.get("b_loc_rot", (n_b, n_modes), dt)

    n_g8 = n_b // 8
    n_bulk = n_g8 * 8
    use_tiled_bulk = bool(bh.can_use_tiled_3d and not is_bih and n_g8 > 0)
    if use_tiled_bulk:
        c_pos0_t = scratch_pool.get("b_c_pos0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        c_neg0_t = scratch_pool.get("b_c_neg0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        d_pos0_t = scratch_pool.get("b_d_pos0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        d_neg0_t = scratch_pool.get("b_d_neg0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        t2e_rad_t = on(_b._bessel_m2e_rad_tiled_knl(dt_str, 8))
        t2e_az_t = on(_b._bessel_m2e_az_tiled_knl(dt_str, 8))
        e2t_az_t = on(_b._bessel_e2l_az_tiled_knl(dt_str, 8))
        e2t_rad_t_ow = on(_b._bessel_e2l_rad_tiled_knl(dt_str, False, 8))
        e2t_rad_t_acc = on(_b._bessel_e2l_rad_tiled_knl(dt_str, True, 8))
        wig_ow = on(_b._bessel_wigner_axpy_knl(dt_str, False))
        wig_acc = on(_b._bessel_wigner_axpy_knl(dt_str, True))
    else:
        c_pos0_t = c_neg0_t = d_pos0_t = d_neg0_t = None
        t2e_rad_t = t2e_az_t = e2t_az_t = e2t_rad_t_ow = e2t_rad_t_acc = None
        wig_ow = wig_acc = None

    n_tail = (n_b - n_bulk) if use_tiled_bulk else n_b
    c_pos0 = (
        scratch_pool.get("b_c_pos0", (n_tail, n_lam, n_ch_p), dt)
        if n_tail > 0
        else None
    )
    c_neg0 = (
        scratch_pool.get("b_c_neg0", (n_tail, n_lam, n_ch_p), dt)
        if n_tail > 0
        else None
    )
    c_pos1 = (
        scratch_pool.get("b_c_pos1", (n_b, n_lam, n_ch_p), dt) if is_bih else None
    )
    c_neg1 = (
        scratch_pool.get("b_c_neg1", (n_b, n_lam, n_ch_p), dt) if is_bih else None
    )

    for ax in range(dim):
        cone_pos, cone_neg = 2 * ax, 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        pre_v, pre_c = bh.pre_val_by_axis[ax], bh.pre_col_by_axis[ax]
        if pre_v is None or pre_c is None:
            mp_frame = mp_lev
        elif use_tiled_bulk and wig_ow is not None:
            pv_a, pc_a = bh.pre_val_axpy_by_axis[ax], bh.pre_col_axpy_by_axis[ax]
            assert pv_a is not None and pc_a is not None
            wig_ow(inp=mp_lev, w_val=pv_a, w_col=pc_a, scale=one, out=rot_tmp)
            mp_frame = rot_tmp
        else:
            sparse_ow(inp=mp_lev, w_val=pre_v, w_col=pre_c, scale=one, out=rot_tmp)
            mp_frame = rot_tmp

        if use_tiled_bulk:
            assert (
                t2e_rad_t is not None and c_pos0_t is not None
                and c_neg0_t is not None and bh.tiled_ev_id is not None
                and bh.tiled_od_id is not None and bh.tiled_ev_mode_flat is not None
                and bh.tiled_od_mode_flat is not None
                and bh.tiled_rad_ev_val0 is not None
                and bh.tiled_rad_od_val0 is not None
            )
            t2e_rad_t(
                mpole=mp_frame[:n_bulk].reshape((n_g8, 8, n_modes)),
                ev_id=bh.tiled_ev_id, od_id=bh.tiled_od_id,
                ev_mode_flat=bh.tiled_ev_mode_flat,
                od_mode_flat=bh.tiled_od_mode_flat,
                rad_ev_val=bh.tiled_rad_ev_val0, rad_od_val=bh.tiled_rad_od_val0,
                c_pos_t=c_pos0_t, c_neg_t=c_neg0_t,
            )
            if n_tail > 0:
                assert c_pos0 is not None and c_neg0 is not None
                t2e_rad(
                    mp_frame=mp_frame[n_bulk:], w_ev=bh.w_ev0, idx_ev=bh.idx_ev,
                    w_od=bh.w_od0, idx_od=bh.idx_od, c_pos=c_pos0, c_neg=c_neg0,
                )
        else:
            assert c_pos0 is not None and c_neg0 is not None
            t2e_rad(
                mp_frame=mp_frame, w_ev=bh.w_ev0, idx_ev=bh.idx_ev,
                w_od=bh.w_od0, idx_od=bh.idx_od, c_pos=c_pos0, c_neg=c_neg0,
            )
            if is_bih:
                assert (
                    bh.w_ev1 is not None and bh.w_od1 is not None
                    and c_pos1 is not None and c_neg1 is not None
                )
                t2e_rad(
                    mp_frame=mp_frame, w_ev=bh.w_ev1, idx_ev=bh.idx_ev,
                    w_od=bh.w_od1, idx_od=bh.idx_od, c_pos=c_pos1, c_neg=c_neg1,
                )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w0_re = scratch_pool.get("w0_re", (n_b, n_exp_ax), dt)
        w0_im = scratch_pool.get("w0_im", (n_b, n_exp_ax), dt)
        v0_re = scratch_pool.get("v0_re", (n_b, n_exp_ax), dt)
        v0_im = scratch_pool.get("v0_im", (n_b, n_exp_ax), dt)
        w1_re = scratch_pool.get("w1_re", (n_b, n_exp_ax), dt) if is_bih else None
        w1_im = scratch_pool.get("w1_im", (n_b, n_exp_ax), dt) if is_bih else None
        v1_re = scratch_pool.get("v1_re", (n_b, n_exp_ax), dt) if is_bih else None
        v1_im = scratch_pool.get("v1_im", (n_b, n_exp_ax), dt) if is_bih else None
        d_pos0 = (
            scratch_pool.get("b_d_pos0", (n_tail, 2, n_lam, n_m), dt)
            if n_tail > 0
            else None
        )
        d_neg0 = (
            scratch_pool.get("b_d_neg0", (n_tail, 2, n_lam, n_m), dt)
            if n_tail > 0
            else None
        )
        d_pos1 = (
            scratch_pool.get("b_d_pos1", (n_b, 2, n_lam, n_m), dt)
            if is_bih
            else None
        )
        d_neg1 = (
            scratch_pool.get("b_d_neg1", (n_b, 2, n_lam, n_m), dt)
            if is_bih
            else None
        )

        for cone_id, cr0_t, dr0_t, cr0, cr1, dr0, dr1, is_active in (
            (cone_pos, c_pos0_t, d_pos0_t, c_pos0, c_pos1, d_pos0, d_pos1, has_pos),
            (cone_neg, c_neg0_t, d_neg0_t, c_neg0, c_neg1, d_neg0, d_neg1, has_neg),
        ):
            if not is_active:
                if use_tiled_bulk and dr0_t is not None:
                    zero(dr0_t)
                if dr0 is not None:
                    zero(dr0)
                if is_bih and dr1 is not None:
                    zero(dr1)
                continue

            if use_tiled_bulk:
                assert (
                    t2e_az_t is not None and cr0_t is not None
                    and bh.tiled_ch_re_idx is not None
                    and bh.tiled_ch_im_idx is not None
                )
                t2e_az_t(
                    c_ring_t=cr0_t, ring_mode_idx=bh.ring_mode_rows[ax],
                    ch_re_idx=bh.tiled_ch_re_idx, ch_im_idx=bh.tiled_ch_im_idx,
                    az_re_t=bh.tiled_az_re_t[ax], az_im_t=bh.tiled_az_im_t[ax],
                    w_re=w0_re[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    w_im=w0_im[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                )
                if n_tail > 0:
                    assert cr0 is not None
                    t2e_az(
                        c_flat=cr0, ring_of_mode=bh.ring_of_mode[ax],
                        az_re_t=bh.az_t2e_re_t[ax], az_im_t=bh.az_t2e_im_t[ax],
                        w_re=w0_re[n_bulk:], w_im=w0_im[n_bulk:],
                    )
            else:
                assert cr0 is not None
                t2e_az(
                    c_flat=cr0, ring_of_mode=bh.ring_of_mode[ax],
                    az_re_t=bh.az_t2e_re_t[ax], az_im_t=bh.az_t2e_im_t[ax],
                    w_re=w0_re, w_im=w0_im,
                )
                if is_bih:
                    assert (
                        cr1 is not None and w1_re is not None and w1_im is not None
                    )
                    t2e_az(
                        c_flat=cr1, ring_of_mode=bh.ring_of_mode[ax],
                        az_re_t=bh.az_t2e_re_t[ax], az_im_t=bh.az_t2e_im_t[ax],
                        w_re=w1_re, w_im=w1_im,
                    )

            if is_bih:
                assert (
                    w1_re is not None and w1_im is not None
                    and v1_re is not None and v1_im is not None
                )
                csr_c = plan_lv.direct_cones[cone_id]
                assert (
                    csr_c.pair_sbox_rows is not None
                    and csr_c.pair_cid_rows is not None
                )
                on(_b._e2e_bih_sep_knl(dt_str))(
                    w0_re=w0_re, w0_im=w0_im, w1_re=w1_re, w1_im=w1_im,
                    f_dd_pow=bh.f_dd_pow[ax], dec_pow=bh.dec_pow[ax],
                    u_re_pow=bh.u_re_pow[ax], u_im_pow=bh.u_im_pow[ax],
                    v_re_pow=bh.v_re_pow[ax], v_im_pow=bh.v_im_pow[ax],
                    cid_du_abs=bh.cid_du_abs[cone_id],
                    cid_du_sgn=bh.cid_du_sgn[cone_id],
                    cid_dv_abs=bh.cid_dv_abs[cone_id],
                    cid_dv_sgn=bh.cid_dv_sgn[cone_id],
                    cid_dd_idx=bh.cid_dd3[cone_id],
                    pair_sbox=csr_c.pair_sbox_rows, pair_cid=csr_c.pair_cid_rows,
                    v0_re=v0_re, v0_im=v0_im, v1_re=v1_re, v1_im=v1_im,
                )
            else:
                _run_scalar_e2e_cone_native_c(
                    plan_lv, bh, cone_id, dt, n_exp_ax, w0_re, w0_im, v0_re, v0_im,
                    use_fp16_e2e=use_fp16_e2e, scratch_pool=scratch_pool,
                    calls=calls,
                )

            if use_tiled_bulk:
                assert (
                    e2t_az_t is not None and dr0_t is not None
                    and bh.tiled_ch_re_idx is not None
                    and bh.tiled_ch_im_idx is not None
                )
                e2t_az_t(
                    v_re=v0_re[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    v_im=v0_im[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    ring_mode_idx=bh.ring_mode_rows[ax],
                    ch_re_idx=bh.tiled_ch_re_idx, ch_im_idx=bh.tiled_ch_im_idx,
                    az_adj_re_t=bh.tiled_az_adj_re_t[ax],
                    az_adj_im_t=bh.tiled_az_adj_im_t[ax], d_ring_t=dr0_t,
                )
                if n_tail > 0:
                    assert dr0 is not None
                    e2t_az(
                        v_re=v0_re[n_bulk:], v_im=v0_im[n_bulk:],
                        ring_mode_idx=bh.ring_mode_rows[ax],
                        az_cos_re=bh.az_e2t_cos_re[ax],
                        az_cos_im=bh.az_e2t_cos_im[ax],
                        az_sin_re=bh.az_e2t_sin_re[ax],
                        az_sin_im=bh.az_e2t_sin_im[ax], d_out=dr0,
                    )
            else:
                assert dr0 is not None
                e2t_az(
                    v_re=v0_re, v_im=v0_im, ring_mode_idx=bh.ring_mode_rows[ax],
                    az_cos_re=bh.az_e2t_cos_re[ax], az_cos_im=bh.az_e2t_cos_im[ax],
                    az_sin_re=bh.az_e2t_sin_re[ax], az_sin_im=bh.az_e2t_sin_im[ax],
                    d_out=dr0,
                )
                if is_bih:
                    assert (
                        v1_re is not None and v1_im is not None and dr1 is not None
                    )
                    e2t_az(
                        v_re=v1_re, v_im=v1_im, ring_mode_idx=bh.ring_mode_rows[ax],
                        az_cos_re=bh.az_e2t_cos_re[ax],
                        az_cos_im=bh.az_e2t_cos_im[ax],
                        az_sin_re=bh.az_e2t_sin_re[ax],
                        az_sin_im=bh.az_e2t_sin_im[ax], d_out=dr1,
                    )

        post_v, post_c = bh.post_val_by_axis[ax], bh.post_col_by_axis[ax]
        no_post = post_v is None or post_c is None
        if use_tiled_bulk:
            assert (
                d_pos0_t is not None and d_neg0_t is not None
                and e2t_rad_t_ow is not None and e2t_rad_t_acc is not None
                and bh.tiled_ev_id is not None and bh.tiled_od_id is not None
                and bh.tiled_ev_mode_flat is not None
                and bh.tiled_od_mode_flat is not None
                and bh.tiled_rad_e2t_ev0 is not None
                and bh.tiled_rad_e2t_od0 is not None
            )
            dst_blk = loc_lev if no_post else loc_rot
            rad_t_knl = e2t_rad_t_acc if no_post else e2t_rad_t_ow
            rad_s_knl = e2t_rad_acc if no_post else e2t_rad_ow
            rad_t_knl(
                d_pos_t=d_pos0_t, d_neg_t=d_neg0_t,
                ev_id=bh.tiled_ev_id, od_id=bh.tiled_od_id,
                rad_e2t_ev=bh.tiled_rad_e2t_ev0, rad_e2t_od=bh.tiled_rad_e2t_od0,
                ev_mode_flat=bh.tiled_ev_mode_flat,
                od_mode_flat=bh.tiled_od_mode_flat,
                scale=g_scale, loc_out=dst_blk[:n_bulk].reshape((n_g8, 8, n_modes)),
            )
            if n_tail > 0:
                assert d_pos0 is not None and d_neg0 is not None
                rad_s_knl(
                    d_pos=d_pos0, d_neg=d_neg0, w_e2t=bh.e2t_w0, ch_cs=bh.e2t_cs,
                    ch_m=bh.e2t_m, pz_sgn=bh.e2t_pz_sgn, scale=g_scale,
                    loc_out=dst_blk[n_bulk:],
                )
            if not no_post:
                assert wig_acc is not None
                qv_a = bh.post_val_axpy_by_axis[ax]
                qc_a = bh.post_col_axpy_by_axis[ax]
                assert qv_a is not None and qc_a is not None
                wig_acc(inp=loc_rot, w_val=qv_a, w_col=qc_a, scale=one, out=loc_lev)
        else:
            assert d_pos0 is not None and d_neg0 is not None
            dst_blk = loc_lev if no_post else loc_rot
            (e2t_rad_acc if no_post else e2t_rad_ow)(
                d_pos=d_pos0, d_neg=d_neg0, w_e2t=bh.e2t_w0, ch_cs=bh.e2t_cs,
                ch_m=bh.e2t_m, pz_sgn=bh.e2t_pz_sgn, scale=g_scale, loc_out=dst_blk,
            )
            if is_bih:
                assert (
                    bh.e2t_w1 is not None and d_pos1 is not None
                    and d_neg1 is not None
                )
                e2t_rad_acc(
                    d_pos=d_pos1, d_neg=d_neg1, w_e2t=bh.e2t_w1, ch_cs=bh.e2t_cs,
                    ch_m=bh.e2t_m, pz_sgn=bh.e2t_pz_sgn, scale=g_scale,
                    loc_out=dst_blk,
                )
            if not no_post:
                assert post_v is not None and post_c is not None
                sparse_acc(
                    inp=loc_rot, w_val=post_v, w_col=post_c, scale=one, out=loc_lev
                )

    if abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        const_sc = float(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        on(_b._bih_monopole_knl(dt_str))(
            mpole=mp_lev, pair_sbox=plan_lv.all_cousins_sbox_rows,
            zero_mode=bh.zero_mode, const_scale=const_sc, loc=loc_lev,
        )


def run_taylor_level_svd_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: Any,
    loc_lev: Any,
    *,
    dim: int,
    n_modes: int,
    is_complex: bool,
    scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Execute universal :math:`2d`-cone SVD M2L (real or complex) in Native-C."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.svd_ops is not None
    sh = plan_lv.svd_ops
    dt = np.dtype(sh.work_dtype)
    dt_str, n_b, one, ext_sc = dt.str, plan_lv.n_src_lev, 1.0, float(sh.extent_scale)
    sparse_ow = _b._sparse_apply_knl(dt_str, False)
    sparse_acc = _b._sparse_apply_knl(dt_str, True)

    rot_re = scratch_pool.get("svd_rot_re", (n_b, n_modes), dt)
    loc_rot_re = scratch_pool.get("svd_loc_rot_re", (n_b, n_modes), dt)
    rot_im = (
        scratch_pool.get("svd_rot_im", (n_b, n_modes), dt) if is_complex else None
    )
    loc_rot_im = (
        scratch_pool.get("svd_loc_rot_im", (n_b, n_modes), dt)
        if is_complex
        else None
    )
    mp_re, mp_im = (mp_lev.re, mp_lev.im) if is_complex else (mp_lev, None)
    lo_re, lo_im = (loc_lev.re, loc_lev.im) if is_complex else (loc_lev, None)

    for ax in range(dim):
        cone_pos, cone_neg = 2 * ax, 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue
        if ax == 0:
            mf_re, mf_im = mp_re, mp_im
        else:
            sw_v = sh.swap_z2y_val if ax == 1 else sh.swap_z2x_val
            sw_c = sh.swap_z2y_col if ax == 1 else sh.swap_z2x_col
            sparse_ow(inp=mp_re, w_val=sw_v, w_col=sw_c, scale=one, out=rot_re)
            if is_complex:
                assert mp_im is not None and rot_im is not None
                sparse_ow(inp=mp_im, w_val=sw_v, w_col=sw_c, scale=one, out=rot_im)
            mf_re, mf_im = rot_re, rot_im

        cp_h = sh.cone_pair[ax]
        rank = cp_h.rank
        w_re = scratch_pool.get("svd_w_re", (n_b, rank), dt)
        v_re = scratch_pool.get("svd_v_re", (n_b, rank), dt)
        w_im = scratch_pool.get("svd_w_im", (n_b, rank), dt) if is_complex else None
        v_im = scratch_pool.get("svd_v_im", (n_b, rank), dt) if is_complex else None
        if ax > 0:
            zero_array_native_c(loc_rot_re)
            if is_complex and loc_rot_im is not None:
                zero_array_native_c(loc_rot_im)
        dst_re = lo_re if ax == 0 else loc_rot_re
        dst_im = lo_im if ax == 0 else loc_rot_im

        for cone_id, is_pos, is_active in (
            (cone_pos, True, has_pos),
            (cone_neg, False, has_neg),
        ):
            if not is_active:
                continue
            csr_c = plan_lv.direct_cones[cone_id]
            assert (
                csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
            )
            vh_re = cp_h.v_h_pos_re if is_pos else cp_h.v_h_neg_re
            ut_re = cp_h.u_t_pos_re if is_pos else cp_h.u_t_neg_re
            if not is_complex:
                _b._dense_matvec_knl(dt_str, False)(
                    inp=mf_re, mat_t=vh_re, scale=one, out=w_re
                )
                _b._svd_m2l_knl(dt_str)(
                    w_src=w_re, c_quad_t=cp_h.c_quad_t_re,
                    u_sgn_lut=cp_h.u_sgn_lut, v_sgn_lut=cp_h.v_sgn_lut,
                    cid_qid=sh.cid_qid[cone_id], cid_fxy=sh.cid_fxy[cone_id],
                    pair_sbox=csr_c.pair_sbox_rows, pair_cid=csr_c.pair_cid_rows,
                    v_out=v_re,
                )
                _b._dense_matvec_knl(dt_str, True)(
                    inp=v_re, mat_t=ut_re, scale=ext_sc, out=dst_re
                )
            else:
                vh_im = cp_h.v_h_pos_im if is_pos else cp_h.v_h_neg_im
                ut_im = cp_h.u_t_pos_im if is_pos else cp_h.u_t_neg_im
                assert (
                    mf_im is not None and w_im is not None and v_im is not None
                    and dst_im is not None and vh_im is not None
                    and ut_im is not None and cp_h.c_quad_t_im is not None
                )
                _b._dense_matvec_complex_knl(dt_str, False)(
                    inp_re=mf_re, inp_im=mf_im, mat_re_t=vh_re, mat_im_t=vh_im,
                    scale=one, out_re=w_re, out_im=w_im,
                )
                _b._svd_m2l_complex_knl(dt_str)(
                    w_re=w_re, w_im=w_im, c_re_t=cp_h.c_quad_t_re,
                    c_im_t=cp_h.c_quad_t_im, u_sgn_lut=cp_h.u_sgn_lut,
                    v_sgn_lut=cp_h.v_sgn_lut, cid_qid=sh.cid_qid[cone_id],
                    cid_fxy=sh.cid_fxy[cone_id], pair_sbox=csr_c.pair_sbox_rows,
                    pair_cid=csr_c.pair_cid_rows, v_re=v_re, v_im=v_im,
                )
                _b._dense_matvec_complex_knl(dt_str, True)(
                    inp_re=v_re, inp_im=v_im, mat_re_t=ut_re, mat_im_t=ut_im,
                    scale=ext_sc, out_re=dst_re, out_im=dst_im,
                )

        if ax > 0:
            sw_tv = sh.swap_y2z_t_val if ax == 1 else sh.swap_x2z_t_val
            sw_tc = sh.swap_y2z_t_col if ax == 1 else sh.swap_x2z_t_col
            sparse_acc(
                inp=loc_rot_re, w_val=sw_tv, w_col=sw_tc, scale=one, out=lo_re
            )
            if is_complex:
                assert loc_rot_im is not None and lo_im is not None
                sparse_acc(
                    inp=loc_rot_im, w_val=sw_tv, w_col=sw_tc, scale=one, out=lo_im
                )


def _run_list34_complex(
    dt_str: str,
    plv: _List34LevelHost,
    x_re: np.ndarray,
    x_im: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
    tmp_re: np.ndarray,
    *,
    accumulate_out: bool,
) -> None:
    """Execute 4-term complex List-3 / List-4 CSR apply."""
    assert plv.case_mats_t_im is not None
    l_ow = _b._list34_knl(dt_str, False)
    l_acc = _b._list34_knl(dt_str, True)
    first = l_acc if accumulate_out else l_ow
    idx_kw = {
        "pair_sbox": plv.pair_sbox_rows,
        "pair_case": plv.pair_case_rows,
        "pair_scale": plv.pair_scale_rows,
        "dst_idx": plv.dst_idx,
    }
    first(x_src=x_re, case_mats_t=plv.case_mats_t_re, y_out=out_re, **idx_kw)
    l_ow(x_src=x_im, case_mats_t=plv.case_mats_t_im, y_out=tmp_re, **idx_kw)
    out_re -= tmp_re
    first(x_src=x_im, case_mats_t=plv.case_mats_t_re, y_out=out_im, **idx_kw)
    l_acc(x_src=x_re, case_mats_t=plv.case_mats_t_im, y_out=out_im, **idx_kw)


def run_taylor_list3_level_native_c(
    queue: Any,
    plan_l3_dev: Any,
    mp_lev: Any,
    pot_re: np.ndarray,
    pot_im: np.ndarray | None,
    *,
    n_q: int,
    is_complex: bool,
    scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Execute one level of adaptive 2:1 List-3 M2P directly on host arrays."""
    pl3 = _mirror_list34_level_plan(queue, plan_l3_dev)
    assert pl3.box_gidx is not None
    dt = np.dtype(pot_re.dtype)
    dt_str = dt.str
    y_re = scratch_pool.get("l3_y_re", (pl3.n_tgt_boxes, n_q), dt)
    sc_knl = _b._scatter_pot_knl(dt_str)
    if not is_complex:
        _b._list34_knl(dt_str, False)(
            x_src=mp_lev, case_mats_t=pl3.case_mats_t_re,
            pair_sbox=pl3.pair_sbox_rows, pair_case=pl3.pair_case_rows,
            pair_scale=pl3.pair_scale_rows, dst_idx=pl3.dst_idx, y_out=y_re,
        )
        sc_knl(y_box=y_re, box_gidx=pl3.box_gidx, pot=pot_re)
        return
    assert pot_im is not None
    y_im = scratch_pool.get("l3_y_im", (pl3.n_tgt_boxes, n_q), dt)
    tmp_re = scratch_pool.get("l3_tmp_re", (pl3.n_tgt_boxes, n_q), dt)
    _run_list34_complex(
        dt_str, pl3, mp_lev.re, mp_lev.im, y_re, y_im, tmp_re, accumulate_out=False
    )
    sc_knl(y_box=y_re, box_gidx=pl3.box_gidx, pot=pot_re)
    sc_knl(y_box=y_im, box_gidx=pl3.box_gidx, pot=pot_im)


def run_taylor_list4_native_c(
    queue: Any,
    plan_l4_dev: Any,
    sw_re: np.ndarray,
    sw_im: np.ndarray | None,
    local_exps: list[Any],
    *,
    n_q: int,
    is_complex: bool,
    scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Execute adaptive 2:1 List-4 P2L across all target levels on host arrays."""
    pl4 = _mirror_list4_plan(queue, plan_l4_dev)
    dt = np.dtype(sw_re.dtype)
    dt_str = dt.str
    g_knl = _b._gather_weights_knl(dt_str)
    l4_acc = _b._list34_knl(dt_str, True)
    x_src_re = scratch_pool.get("l4_x_re", (pl4.n_src_boxes, n_q), dt)
    g_knl(src_weights=sw_re, box_gidx=pl4.src_gidx, x_src=x_src_re)
    if is_complex:
        assert sw_im is not None
        x_src_im = scratch_pool.get("l4_x_im", (pl4.n_src_boxes, n_q), dt)
        g_knl(src_weights=sw_im, box_gidx=pl4.src_gidx, x_src=x_src_im)
    else:
        x_src_im = None

    for lev, plv in pl4.level_plans:
        if not is_complex:
            l4_acc(
                x_src=x_src_re, case_mats_t=plv.case_mats_t_re,
                pair_sbox=plv.pair_sbox_rows, pair_case=plv.pair_case_rows,
                pair_scale=plv.pair_scale_rows, dst_idx=plv.dst_idx,
                y_out=local_exps[lev],
            )
        else:
            assert x_src_im is not None
            lo_c = local_exps[lev]
            tmp_re = scratch_pool.get("l4_tmp_re", lo_c.re.shape, dt)
            zero_array_native_c(tmp_re)
            _run_list34_complex(
                dt_str, plv, x_src_re, x_src_im, lo_c.re, lo_c.im, tmp_re,
                accumulate_out=True,
            )
