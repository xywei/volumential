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
        int(c_flat.shape[0]),
        int(c_flat.shape[1]),
        int(c_flat.shape[2]),
    )
    n_exp_ax, tile_b = int(w_re.shape[1]), 8
    if (
        n_b >= tile_b
        and int(mh.even_ch_idx.size) <= 64
        and int(mh.odd_ch_idx.size) <= 64
    ):
        n_g = n_b // tile_b
        n_main = n_g * tile_b
        _b._t2e_azimuthal_tiled_knl(dt_str, tile_b)(
            c_flat=c_flat[:n_main].reshape(n_g, tile_b, n_lam, n_ch_p),
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_ch_idx=mh.even_ch_idx,
            odd_ch_idx=mh.odd_ch_idx,
            az_ev_t=mh.az_t2e_ev_t[ax],
            az_od_t=mh.az_t2e_od_t[ax],
            w_re=w_re[:n_main].reshape(n_g, tile_b, n_exp_ax),
            w_im=w_im[:n_main].reshape(n_g, tile_b, n_exp_ax),
        )
        if n_main == n_b:
            return
        c_flat, w_re, w_im = c_flat[n_main:], w_re[n_main:], w_im[n_main:]
    _b._t2e_azimuthal_ring_knl(dt_str)(
        c_flat=c_flat,
        ring_mode_idx=mh.ring_mode_rows[ax],
        even_ch_idx=mh.even_ch_idx,
        odd_ch_idx=mh.odd_ch_idx,
        az_ev=mh.az_t2e_ev[ax],
        az_od=mh.az_t2e_od[ax],
        w_re=w_re,
        w_im=w_im,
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
    n_b, n_lam, n_m = (
        int(d_out.shape[0]),
        int(d_out.shape[2]),
        int(d_out.shape[3]),
    )
    n_exp_ax, tile_b = int(v_re.shape[1]), 8
    if (
        n_b >= tile_b
        and int(mh.even_m_idx.size) <= 32
        and int(mh.odd_m_idx.size) <= 32
    ):
        n_g = n_b // tile_b
        n_main = n_g * tile_b
        _b._e2t_azimuthal_tiled_knl(dt_str, tile_b)(
            v_re=v_re[:n_main].reshape(n_g, tile_b, n_exp_ax),
            v_im=v_im[:n_main].reshape(n_g, tile_b, n_exp_ax),
            ring_mode_idx=mh.ring_mode_rows[ax],
            even_m_idx=mh.even_m_idx,
            odd_m_idx=mh.odd_m_idx,
            az_c_ev_t=mh.az_e2t_c_ev_t[ax],
            az_s_ev_t=mh.az_e2t_s_ev_t[ax],
            az_c_od_t=mh.az_e2t_c_od_t[ax],
            az_s_od_t=mh.az_e2t_s_od_t[ax],
            d_out=d_out[:n_main].reshape(n_g, tile_b, 2, n_lam, n_m),
        )
        if n_main == n_b:
            return
        v_re, v_im, d_out = v_re[n_main:], v_im[n_main:], d_out[n_main:]
    _b._e2t_azimuthal_ring_knl(dt_str)(
        v_re=v_re,
        v_im=v_im,
        ring_mode_idx=mh.ring_mode_rows[ax],
        even_m_idx=mh.even_m_idx,
        odd_m_idx=mh.odd_m_idx,
        az_c_ev=mh.az_e2t_c_ev[ax],
        az_s_ev=mh.az_e2t_s_ev[ax],
        az_c_od=mh.az_e2t_c_od[ax],
        az_s_od=mh.az_e2t_s_od[ax],
        d_out=d_out,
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
    common = {
        "phi_re": phi_re,
        "phi_im": phi_im,
        "pair_sbox": pair_sbox_rows,
        "pair_cid": pair_cid_rows,
        "v_re": v_re,
        "v_im": v_im,
    }
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re, temporary=True, calls=calls)
        wi_b, wi_s = per_box_rescale_native_c(w_im, temporary=True, calls=calls)
        calls.on(_b._e2e_precomp_fp16_knl())(
            w_re_bits=wr_b,
            w_im_bits=wi_b,
            w_re_scales=wr_s,
            w_im_scales=wi_s,
            **common,
        )
        return
    calls.on(_b._e2e_precomp_knl(np.dtype(v_re.dtype).str))(
        w_re=w_re, w_im=w_im, **common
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
    """Execute separable 1D-factored E2E (FP64, FP32, or FP16-mixed)."""
    if v_re.size == 0:
        return
    common = {
        "dec_pow": dec_pow,
        "u_re_pow": u_re_pow,
        "u_im_pow": u_im_pow,
        "v_re_pow": v_re_pow,
        "v_im_pow": v_im_pow,
        "cid_du_abs": cid_du_abs,
        "cid_du_sgn": cid_du_sgn,
        "cid_dv_abs": cid_dv_abs,
        "cid_dv_sgn": cid_dv_sgn,
        "cid_dd_idx": cid_dd_idx,
        "pair_sbox": pair_sbox_rows,
        "pair_cid": pair_cid_rows,
        "v_re": v_re,
        "v_im": v_im,
    }
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re, temporary=True)
        wi_b, wi_s = per_box_rescale_native_c(w_im, temporary=True)
        _b._e2e_sep_fp16_knl()(
            w_re_bits=wr_b,
            w_im_bits=wi_b,
            w_re_scales=wr_s,
            w_im_scales=wi_s,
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
    """Execute single-channel CGR99 merge-shift-split or direct E2E."""
    on, dt_str = calls.on, dt.str
    ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
    ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
    ms = ms_z if ms_z is not None else ms_y
    if ms is not None:
        u_re = scratch_pool.get("ms_u_re", (ms.n_src_slabs, n_exp_ax), dt)
        u_im = scratch_pool.get("ms_u_im", (ms.n_src_slabs, n_exp_ax), dt)
        q_re = scratch_pool.get("ms_q_re", (ms.n_tgt_slabs, n_exp_ax), dt)
        q_im = scratch_pool.get("ms_q_im", (ms.n_tgt_slabs, n_exp_ax), dt)
        on(_b._e2e_merge_knl(dt_str))(
            w_re=w0_re,
            w_im=w0_im,
            slab_children=ms.src_children,
            slab_valid=ms.src_valid,
            sh_re=ms.merge_re,
            sh_im=ms.merge_im,
            u_re=u_re,
            u_im=u_im,
        )
        _run_precomp_e2e_csr_native_c(
            u_re,
            u_im,
            ms.slab_phi_re,
            ms.slab_phi_im,
            ms.slab_sbox_rows,
            ms.slab_cid_rows,
            q_re,
            q_im,
            use_fp16_storage=use_fp16_e2e,
            calls=calls,
        )
        if ms_z is not None:
            on(_b._e2e_split_z_knl(dt_str))(
                q_re=q_re,
                q_im=q_im,
                tgt_slab0=ms_z.tgt_slab0,
                tgt_slab1=ms_z.tgt_slab1,
                tgt_has1=ms_z.tgt_has1,
                tgt_use_decay0=ms_z.tgt_use_decay0,
                tgt_xy_id=ms_z.tgt_xy_id,
                decay_one=ms_z.decay_one,
                xy_re=ms_z.split_xy_re,
                xy_im=ms_z.split_xy_im,
                v_re=v0_re,
                v_im=v0_im,
            )
        else:
            assert ms_y is not None
            on(_b._e2e_split_y_knl(dt_str))(
                q_re=q_re,
                q_im=q_im,
                tgt_slab=ms_y.tgt_slab,
                tgt_x_id=ms_y.tgt_x_id,
                x_re=ms_y.split_x_re,
                x_im=ms_y.split_x_im,
                v_re=v0_re,
                v_im=v0_im,
            )
        return
    csr_c = plan_lv.direct_cones[cone_id]
    assert csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
    _run_precomp_e2e_csr_native_c(
        w0_re,
        w0_im,
        ops_h.cone_phi_re[cone_id],
        ops_h.cone_phi_im[cone_id],
        csr_c.pair_sbox_rows,
        csr_c.pair_cid_rows,
        v0_re,
        v0_im,
        use_fp16_storage=use_fp16_e2e,
        calls=calls,
    )


def _is_contiguous_range_idx(idx: np.ndarray) -> int | None:
    """Return start index if 1D *idx* equals ``arange(s0, s0 + len(idx))``."""
    n = int(idx.size)
    if n == 0:
        return 0
    s0 = int(idx[0])
    if int(idx[-1]) == s0 + n - 1 and (
        n <= 2 or bool(np.array_equal(idx, np.arange(s0, s0 + n, dtype=idx.dtype)))
    ):
        return s0
    return None


def _use_gemm_vol(mode: str, n_boxes: int, n_q: int, n_modes: int) -> bool:
    """Return whether P2M/L2P should dispatch via chunked BLAS GEMM."""
    return mode == "gemm" or (
        mode == "auto" and n_boxes >= 64 and n_q * n_modes >= 4096
    )


def _alloc_exp_axis_bufs(
    pool: _ncb.HostScratchPool,
    n_b: int,
    n_exp_ax: int,
    dt: np.dtype[Any],
    is_bih: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Allocate per-axis ``(w0, v0, w1, v1)`` real/imag scratch arrays."""
    sh = (n_b, n_exp_ax)
    w0r, w0i = pool.get("w0_re", sh, dt), pool.get("w0_im", sh, dt)
    v0r, v0i = pool.get("v0_re", sh, dt), pool.get("v0_im", sh, dt)
    if not is_bih:
        return w0r, w0i, v0r, v0i, None, None, None, None
    return (
        w0r,
        w0i,
        v0r,
        v0i,
        pool.get("w1_re", sh, dt),
        pool.get("w1_im", sh, dt),
        pool.get("v1_re", sh, dt),
        pool.get("v1_im", sh, dt),
    )


def _apply_monopole_if_needed(
    ops: Any,
    plan_lv: _LevelM2LHost,
    zero_mode: np.ndarray,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    dt_str: str,
    on: Any,
) -> None:
    """Apply Biharmonic analytic monopole term if present."""
    if abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        sc = float(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        on(_b._bih_monopole_knl(dt_str))(
            mpole=mp_lev,
            pair_sbox=plan_lv.all_cousins_sbox_rows,
            zero_mode=zero_mode,
            const_scale=sc,
            loc=loc_lev,
        )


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
    n_b, n_q, n_m = (
        int(box_gidx.shape[0]),
        int(p2m_mat.shape[0]),
        int(p2m_mat.shape[1]),
    )
    dt = np.dtype(mpole.dtype)
    if not _use_gemm_vol(mode, n_b, n_q, n_m):
        mt = (
            p2m_mat_t
            if p2m_mat_t is not None
            else np.ascontiguousarray(p2m_mat.T, dtype=dt)
        )
        _b._p2m_contig_knl(dt.str)(
            src_weights=src_weights,
            box_gidx=box_gidx,
            p2m_mat_t=mt,
            dst_idx=dst_idx,
            mpole=mpole,
        )
        return
    b_ch = min(n_b, max(128, min(1024, (1 << 19) // max(n_q, 1))))
    gather = _b._gather_weights_knl(dt.str)
    w_buf = (
        scratch_pool.get("p2m_w_chunk", (b_ch, n_q), dt)
        if scratch_pool is not None
        else np.empty((b_ch, n_q), dtype=dt)
    )
    d0 = _is_contiguous_range_idx(dst_idx)
    mp_buf = (
        None
        if d0 is not None
        else (
            scratch_pool.get("p2m_mp_chunk", (b_ch, n_m), dt)
            if scratch_pool is not None
            else np.empty((b_ch, n_m), dtype=dt)
        )
    )
    for b0 in range(0, n_b, b_ch):
        b1 = min(b0 + b_ch, n_b)
        wv = w_buf[: b1 - b0]
        gather(src_weights=src_weights, box_gidx=box_gidx[b0:b1], x_src=wv)
        if d0 is not None:
            np.matmul(wv, p2m_mat, out=mpole[d0 + b0 : d0 + b1])
        else:
            assert mp_buf is not None
            mv = mp_buf[: b1 - b0]
            np.matmul(wv, p2m_mat, out=mv)
            mpole[dst_idx[b0:b1]] = mv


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
    hp = _mirror_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    wh_buf = scratch_pool.get(
        "wh_buf", (hp.n_parents, int(wh_signs.shape[0]), int(mp_child.shape[1])), dt
    )
    calls.on(_b._octant_wh_fwd_knl(dt.str))(
        mpole_child=mp_child,
        child_ids=hp.child_ids,
        child_valid=hp.child_valid,
        wh_signs=wh_signs,
        wh_buf=wh_buf,
    )
    calls.on(_b._m2m_wh_knl(dt.str, True))(
        wh_buf=wh_buf,
        t_m2m=hp.t_m2m,
        par_xor=hp.par_xor if hp.par_xor is not None else par_xor,
        dst_parent=hp.parent_local_ids,
        mpole_parent=mp_parent,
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
    hp = _mirror_hierarchy_plan(queue, hplan_dev)
    if hp.n_parents == 0 or hp.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    wh_loc = scratch_pool.get(
        "wh_loc", (hp.n_parents, int(wh_signs.shape[0]), int(loc_child.shape[1])), dt
    )
    calls.on(_b._l2l_wh_knl(dt.str))(
        loc_parent=loc_parent,
        src_parent=hp.parent_local_ids,
        t_l2l_val=hp.t_l2l_val,
        t_l2l_row=hp.t_l2l_row,
        wh_loc=wh_loc,
    )
    calls.on(_b._octant_wh_bwd_knl(dt.str))(
        wh_loc=wh_loc,
        wh_signs=wh_signs,
        child_parent_idx=hp.active_child_parent,
        child_oct=hp.active_child_oct,
        child_dst=hp.active_child_dst,
        loc_child=loc_child,
    )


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
    hp = _mirror_hierarchy_plan(queue, hplan_dev)
    n_par = int(hp.n_parents)
    if n_par == 0:
        return
    rsr = hp.rsr_ops
    assert rsr is not None
    dt_str = np.dtype(mp_parent.dtype).str
    common = {
        "ch_sz": rsr.ch_sz,
        "mid_sz": rsr.mid_sz,
        "mid_pz": rsr.mid_pz,
        "par_pz": rsr.par_pz,
        "t1_col": rsr.t1_col,
        "t1_val": rsr.t1_val,
        "t2_col": rsr.t2_col,
        "t2_val": rsr.t2_val,
        "t3_col": rsr.t3_col,
        "t3_val": rsr.t3_val,
        "wm_t_col": rsr.wm_t_col,
        "wm_t_val": rsr.wm_t_val,
        "wp_t_col": rsr.wp_t_col,
        "wp_t_val": rsr.wp_t_val,
        "mpole_child": mp_child,
        "mpole_parent": mp_parent,
    }
    nb = (n_par // 8) * 8
    for sl, ng, tp in (
        (slice(0, nb), n_par // 8, 8),
        (slice(nb, n_par), n_par - nb, 1),
    ):
        if ng > 0:
            calls.on(_b._rsr_cyclic_m2m_knl(dt_str, tp))(
                child_ids=hp.child_ids[sl].reshape((ng, tp, 2, 2, 2)),
                child_valid=hp.child_valid[sl].reshape((ng, tp, 2, 2, 2)),
                dst_parent=hp.parent_local_ids[sl].reshape((ng, tp)),
                **common,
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
    hp = _mirror_hierarchy_plan(queue, hplan_dev)
    n_par = int(hp.n_parents)
    if n_par == 0 or hp.n_active_children == 0:
        return
    rsr = hp.rsr_ops
    assert rsr is not None
    dt_str = np.dtype(loc_child.dtype).str
    common = {
        "ch_sz": rsr.ch_sz,
        "mid_sz": rsr.mid_sz,
        "wp_col": rsr.wp_col,
        "wp_val": rsr.wp_val,
        "wm_col": rsr.wm_col,
        "wm_val": rsr.wm_val,
        "t3e_col": rsr.t3_l2l_ev_col,
        "t3e_val": rsr.t3_l2l_ev_val,
        "t3o_col": rsr.t3_l2l_od_col,
        "t3o_val": rsr.t3_l2l_od_val,
        "t2e_col": rsr.t2_l2l_ev_col,
        "t2e_val": rsr.t2_l2l_ev_val,
        "t2o_col": rsr.t2_l2l_od_col,
        "t2o_val": rsr.t2_l2l_od_val,
        "t1e_col": rsr.t1_l2l_ev_col,
        "t1e_val": rsr.t1_l2l_ev_val,
        "t1o_col": rsr.t1_l2l_od_col,
        "t1o_val": rsr.t1_l2l_od_val,
        "loc_parent": loc_parent,
        "loc_child": loc_child,
    }
    nb = (n_par // 8) * 8
    specs = (
        (
            slice(0, nb),
            n_par // 8,
            8,
            hp.grp_child_dst_bulk8,
            hp.grp_child_bi_bulk8,
            hp.grp_child_oct_bulk8,
        ),
        (
            slice(nb, n_par),
            n_par - nb,
            1,
            hp.grp_child_dst_tail1,
            hp.grp_child_bi_tail1,
            hp.grp_child_oct_tail1,
        ),
    )
    for sl, ng, tp, gd, gb, go in specs:
        if ng > 0 and gd is not None and gb is not None and go is not None:
            calls.on(_b._rsr_cyclic_l2l_knl(dt_str, tp))(
                src_parent=hp.parent_local_ids[sl].reshape((ng, tp)),
                grp_child_dst=gd,
                grp_child_bi=gb,
                grp_child_oct=go,
                **common,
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
    n_b, n_m, n_q = (
        int(src_idx.shape[0]),
        int(l2p_mat.shape[0]),
        int(l2p_mat.shape[1]),
    )
    dt = np.dtype(pot.dtype)
    if not _use_gemm_vol(mode, n_b, n_q, n_m):
        mt = (
            l2p_mat_t
            if l2p_mat_t is not None
            else np.ascontiguousarray(l2p_mat.T, dtype=dt)
        )
        _b._l2p_contig_knl(dt.str, bool(accumulate))(
            loc=loc, src_idx=src_idx, l2p_mat_t=mt, box_gidx=box_gidx, pot=pot
        )
        return
    b_ch = min(n_b, max(128, min(1024, (1 << 19) // max(n_q, 1))))
    sc_k = (
        _b._scatter_pot_knl(dt.str)
        if accumulate
        else _b._scatter_pot_ow_knl(dt.str)
    )
    y_buf = (
        scratch_pool.get("l2p_y_chunk", (b_ch, n_q), dt)
        if scratch_pool is not None
        else np.empty((b_ch, n_q), dtype=dt)
    )
    s0 = _is_contiguous_range_idx(src_idx)
    for b0 in range(0, n_b, b_ch):
        b1 = min(b0 + b_ch, n_b)
        blk = loc[s0 + b0 : s0 + b1] if s0 is not None else loc[src_idx[b0:b1]]
        yv = y_buf[: b1 - b0]
        np.matmul(blk, l2p_mat, out=yv)
        sc_k(y_box=yv, box_gidx=box_gidx[b0:b1], pot=pot)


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
    mh = plan_lv.monomial_ops
    assert mh is not None
    ops, dt = mh.ops, np.dtype(mh.work_dtype)
    dt_str, n_b = dt.str, plan_lv.n_src_lev
    n_gamma, n_m, n_rad, n_lam = (
        ops.n_gamma,
        ops.n_m,
        ops.n_rad_slots,
        ops.rule.n_lam,
    )
    n_ch_p, n_f, is_bih = 2 * n_m, n_gamma * n_rad * (2 * n_m), n_gamma == 4
    l_ops = (
        plan_lv_dev.monomial_ops.lifting_ops
        if plan_lv_dev.monomial_ops is not None
        else None
    )
    g_sc = float(l_ops.global_scale if l_ops is not None else ops.global_scale)

    sp_ow, sp_acc = (
        _b._sparse_apply_knl(dt_str, False),
        _b._sparse_apply_knl(dt_str, True),
    )
    t2e_r = (
        _b._t2e_radial_knl(dt_str, True)
        if is_bih
        else _b._t2e_radial_fast_knl(dt_str)
    )
    e2t_r = (
        _b._e2t_radial_knl(dt_str, True)
        if is_bih
        else _b._e2t_radial_fast_knl(dt_str)
    )
    rot_t = scratch_pool.get("rot_tmp", (n_b, n_modes), dt)
    loc_r = scratch_pool.get("loc_rot", (n_b, n_modes), dt)
    f_buf = scratch_pool.get("f_buf", (n_b, n_f), dt)
    f_loc = scratch_pool.get("f_loc", (n_b, n_f), dt)
    f_buf4 = f_buf.reshape((n_b, n_gamma, n_rad, n_ch_p))
    f_loc5 = f_loc.reshape((n_b, n_gamma, n_rad, 2, n_m))
    c_p0 = scratch_pool.get("c_pos0", (n_b, n_lam, n_ch_p), dt)
    c_n0 = scratch_pool.get("c_neg0", (n_b, n_lam, n_ch_p), dt)
    c_p1 = scratch_pool.get("c_pos1", (n_b, n_lam, n_ch_p), dt) if is_bih else None
    c_n1 = scratch_pool.get("c_neg1", (n_b, n_lam, n_ch_p), dt) if is_bih else None

    for ax in range(dim):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = (
            plan_lv.direct_cones[cp].n_pairs > 0,
            plan_lv.direct_cones[cn].n_pairs > 0,
        )
        if not hp and not hn:
            continue
        if ax == 0:
            mp_f = mp_lev
        else:
            wv, wc = (
                (mh.swap_z2y_val, mh.swap_z2y_col)
                if ax == 1
                else (mh.swap_z2x_val, mh.swap_z2x_col)
            )
            sp_ow(inp=mp_lev, w_val=wv, w_col=wc, scale=1.0, out=rot_t)
            mp_f = rot_t
        sp_ow(inp=mp_f, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=1.0, out=f_buf)

        if not is_bih:
            t2e_r(
                f_buf=f_buf4,
                lam2=mh.lam2,
                t2e_lm=mh.t2e_lm,
                t2e_lm_srho=mh.t2e_lm_srho,
                c_pos=c_p0,
                c_neg=c_n0,
            )
        else:
            t2e_r(
                f_buf=f_buf4,
                lam_pows=mh.lam_pows,
                s_rho=mh.s_rho,
                ch_bits_lsb=mh.ch_bits_lsb,
                c_pos0=c_p0,
                c_neg0=c_n0,
                c_pos1=c_p1,
                c_neg1=c_n1,
            )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w0r, w0i, v0r, v0i, w1r, w1i, v1r, v1i = _alloc_exp_axis_bufs(
            scratch_pool, n_b, n_exp_ax, dt, is_bih
        )
        sh_d = (n_b, 2, n_lam, n_m)
        d_p0 = scratch_pool.get("d_pos0", sh_d, dt)
        d_n0 = scratch_pool.get("d_neg0", sh_d, dt)
        d_p1 = scratch_pool.get("d_pos1", sh_d, dt) if is_bih else None
        d_n1 = scratch_pool.get("d_neg1", sh_d, dt) if is_bih else None

        for cid, cr0, cr1, dr0, dr1, act in (
            (cp, c_p0, c_p1, d_p0, d_p1, hp),
            (cn, c_n0, c_n1, d_n0, d_n1, hn),
        ):
            if not act:
                zero_array_native_c(dr0)
                if dr1 is not None:
                    zero_array_native_c(dr1)
                continue
            _run_t2e_azimuthal_native_c(dt_str, mh, ax, cr0, w0r, w0i)
            if is_bih:
                assert cr1 is not None and w1r is not None and w1i is not None
                assert v1r is not None and v1i is not None
                _run_t2e_azimuthal_native_c(dt_str, mh, ax, cr1, w1r, w1i)
                csr_c = plan_lv.direct_cones[cid]
                _b._e2e_bih_precomp_knl(dt_str)(
                    w0_re=w0r,
                    w0_im=w0i,
                    w1_re=w1r,
                    w1_im=w1i,
                    f_dd_pow=mh.f_dd_pow[ax],
                    phi_re=mh.cone_phi_re[cid],
                    phi_im=mh.cone_phi_im[cid],
                    cid_dd_idx=mh.cid_dd3[cid],
                    pair_sbox=csr_c.pair_sbox_rows,
                    pair_cid=csr_c.pair_cid_rows,
                    v0_re=v0r,
                    v0_im=v0i,
                    v1_re=v1r,
                    v1_im=v1i,
                )
            else:
                _run_scalar_e2e_cone_native_c(
                    plan_lv,
                    mh,
                    cid,
                    dt,
                    n_exp_ax,
                    w0r,
                    w0i,
                    v0r,
                    v0i,
                    use_fp16_e2e=use_fp16_e2e,
                    scratch_pool=scratch_pool,
                )

            if l_ops is not None:
                from volumential.fmm.taylor_m2l._lifting import (
                    apply_cone_lifting_native_c,
                )

                apply_cone_lifting_native_c(
                    l_ops,
                    cid,
                    dt_str,
                    v0r,
                    v0i,
                    w0r,
                    w0i,
                    v1_re=v1r,
                    v1_im=v1i,
                    out1_re=w1r,
                    out1_im=w1i,
                )
                e0r, e0i, e1r, e1i = w0r, w0i, w1r, w1i
            else:
                e0r, e0i, e1r, e1i = v0r, v0i, v1r, v1i

            _run_e2t_azimuthal_native_c(dt_str, mh, ax, e0r, e0i, dr0)
            if is_bih:
                assert e1r is not None and e1i is not None and dr1 is not None
                _run_e2t_azimuthal_native_c(dt_str, mh, ax, e1r, e1i, dr1)

        if not is_bih:
            e2t_r(
                d_pos=d_p0,
                d_neg=d_n0,
                e2t_w0=mh.e2t_w0,
                e2t_w1=mh.e2t_w1,
                f_loc=f_loc5,
            )
        else:
            e2t_r(
                d_pos0=d_p0,
                d_neg0=d_n0,
                d_pos1=d_p1,
                d_neg1=d_n1,
                lam_pows=mh.lam_pows,
                s_rho=mh.s_rho,
                m_bits_lsb=mh.m_bits_lsb,
                r_valid_m=mh.r_valid_m,
                f_loc=f_loc5,
            )

        (sp_acc if ax == 0 else sp_ow)(
            inp=f_loc,
            w_val=mh.f2c_val,
            w_col=mh.f2c_col,
            scale=g_sc,
            out=loc_lev if ax == 0 else loc_r,
        )
        if ax > 0:
            wv, wc = (
                (mh.swap_y2z_t_val, mh.swap_y2z_t_col)
                if ax == 1
                else (mh.swap_x2z_t_val, mh.swap_x2z_t_col)
            )
            sp_acc(inp=loc_r, w_val=wv, w_col=wc, scale=1.0, out=loc_lev)

    if l_ops is not None:
        from volumential.fmm.taylor_m2l._lifting import apply_cone_monopole_native_c

        apply_cone_monopole_native_c(
            l_ops,
            plan_lv,
            mh,
            mp_lev,
            loc_lev,
            dt_str=dt_str,
            monopole_knl=_b._bih_monopole_knl(dt_str),
        )
    else:
        _apply_monopole_if_needed(
            ops, plan_lv, mh.zero_mode, mp_lev, loc_lev, dt_str, lambda k: k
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
    bh = plan_lv.bessel_ops
    assert bh is not None
    ops, dt = bh.ops, np.dtype(bh.work_dtype)
    dt_str, n_b, n_m, n_lam = dt.str, plan_lv.n_src_lev, ops.n_m, ops.rule.n_lam
    n_ch_p, is_bih, g_sc = 2 * n_m, ops.n_gamma == 4, float(ops.global_scale)

    sp_ow = on(_b._sparse_apply_knl(dt_str, False))
    sp_acc = on(_b._sparse_apply_knl(dt_str, True))
    t2e_r = on(_b._t2e_bessel_radial_knl(dt_str))
    t2e_a = on(_b._t2e_azimuthal_knl(dt_str))
    e2t_a = on(_b._e2t_azimuthal_knl(dt_str))
    e2t_ow = on(_b._e2t_bessel_radial_knl(dt_str, False))
    e2t_acc = on(_b._e2t_bessel_radial_knl(dt_str, True))
    rot_t = scratch_pool.get("b_rot_tmp", (n_b, n_modes), dt)
    loc_r = scratch_pool.get("b_loc_rot", (n_b, n_modes), dt)

    n_g8 = n_b // 8
    n_bulk = n_g8 * 8
    tiled = bool(bh.can_use_tiled_3d and not is_bih and n_g8 > 0)
    if tiled:
        c_p0t = scratch_pool.get("b_c_pos0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        c_n0t = scratch_pool.get("b_c_neg0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        d_p0t = scratch_pool.get("b_d_pos0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        d_n0t = scratch_pool.get("b_d_neg0_t", (n_g8, n_lam, n_ch_p, 8), dt)
        t2e_rt = on(_b._bessel_m2e_rad_tiled_knl(dt_str, 8))
        t2e_at = on(_b._bessel_m2e_az_tiled_knl(dt_str, 8))
        e2t_at = on(_b._bessel_e2l_az_tiled_knl(dt_str, 8))
        e2t_rt_ow = on(_b._bessel_e2l_rad_tiled_knl(dt_str, False, 8))
        e2t_rt_acc = on(_b._bessel_e2l_rad_tiled_knl(dt_str, True, 8))
        wig_ow = on(_b._bessel_wigner_axpy_knl(dt_str, False))
        wig_acc = on(_b._bessel_wigner_axpy_knl(dt_str, True))
    else:
        c_p0t = c_n0t = d_p0t = d_n0t = None
        t2e_rt = t2e_at = e2t_at = e2t_rt_ow = e2t_rt_acc = wig_ow = wig_acc = None

    n_tl = (n_b - n_bulk) if tiled else n_b
    sh_c0, sh_c1 = (n_tl, n_lam, n_ch_p), (n_b, n_lam, n_ch_p)
    c_p0 = scratch_pool.get("b_c_pos0", sh_c0, dt) if n_tl > 0 else None
    c_n0 = scratch_pool.get("b_c_neg0", sh_c0, dt) if n_tl > 0 else None
    c_p1 = scratch_pool.get("b_c_pos1", sh_c1, dt) if is_bih else None
    c_n1 = scratch_pool.get("b_c_neg1", sh_c1, dt) if is_bih else None

    for ax in range(dim):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = (
            plan_lv.direct_cones[cp].n_pairs > 0,
            plan_lv.direct_cones[cn].n_pairs > 0,
        )
        if not hp and not hn:
            continue
        pre_v, pre_c = bh.pre_val_by_axis[ax], bh.pre_col_by_axis[ax]
        if pre_v is None or pre_c is None:
            mp_f = mp_lev
        else:
            (wig_ow if (tiled and wig_ow is not None) else sp_ow)(
                inp=mp_lev,
                w_val=bh.pre_val_axpy_by_axis[ax] if tiled else pre_v,
                w_col=bh.pre_col_axpy_by_axis[ax] if tiled else pre_c,
                scale=1.0,
                out=rot_t,
            )
            mp_f = rot_t

        if tiled:
            assert t2e_rt is not None
            t2e_rt(
                mpole=mp_f[:n_bulk].reshape((n_g8, 8, n_modes)),
                ev_id=bh.tiled_ev_id,
                od_id=bh.tiled_od_id,
                ev_mode_flat=bh.tiled_ev_mode_flat,
                od_mode_flat=bh.tiled_od_mode_flat,
                rad_ev_val=bh.tiled_rad_ev_val0,
                rad_od_val=bh.tiled_rad_od_val0,
                c_pos_t=c_p0t,
                c_neg_t=c_n0t,
            )
            if n_tl > 0:
                t2e_r(
                    mp_frame=mp_f[n_bulk:],
                    w_ev=bh.w_ev0,
                    idx_ev=bh.idx_ev,
                    w_od=bh.w_od0,
                    idx_od=bh.idx_od,
                    c_pos=c_p0,
                    c_neg=c_n0,
                )
        else:
            t2e_r(
                mp_frame=mp_f,
                w_ev=bh.w_ev0,
                idx_ev=bh.idx_ev,
                w_od=bh.w_od0,
                idx_od=bh.idx_od,
                c_pos=c_p0,
                c_neg=c_n0,
            )
            if is_bih:
                t2e_r(
                    mp_frame=mp_f,
                    w_ev=bh.w_ev1,
                    idx_ev=bh.idx_ev,
                    w_od=bh.w_od1,
                    idx_od=bh.idx_od,
                    c_pos=c_p1,
                    c_neg=c_n1,
                )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w0r, w0i, v0r, v0i, w1r, w1i, v1r, v1i = _alloc_exp_axis_bufs(
            scratch_pool, n_b, n_exp_ax, dt, is_bih
        )
        d_p0 = (
            scratch_pool.get("b_d_pos0", (n_tl, 2, n_lam, n_m), dt)
            if n_tl > 0
            else None
        )
        d_n0 = (
            scratch_pool.get("b_d_neg0", (n_tl, 2, n_lam, n_m), dt)
            if n_tl > 0
            else None
        )
        sh_d1 = (n_b, 2, n_lam, n_m)
        d_p1 = scratch_pool.get("b_d_pos1", sh_d1, dt) if is_bih else None
        d_n1 = scratch_pool.get("b_d_neg1", sh_d1, dt) if is_bih else None

        az_e2t_kw = {
            "ring_mode_idx": bh.ring_mode_rows[ax],
            "az_cos_re": bh.az_e2t_cos_re[ax],
            "az_cos_im": bh.az_e2t_cos_im[ax],
            "az_sin_re": bh.az_e2t_sin_re[ax],
            "az_sin_im": bh.az_e2t_sin_im[ax],
        }
        az_t2e_kw = {
            "ring_of_mode": bh.ring_of_mode[ax],
            "az_re_t": bh.az_t2e_re_t[ax],
            "az_im_t": bh.az_t2e_im_t[ax],
        }
        for cid, cr0t, dr0t, cr0, cr1, dr0, dr1, act in (
            (cp, c_p0t, d_p0t, c_p0, c_p1, d_p0, d_p1, hp),
            (cn, c_n0t, d_n0t, c_n0, c_n1, d_n0, d_n1, hn),
        ):
            if not act:
                for buf in (dr0t if tiled else None, dr0, dr1 if is_bih else None):
                    if buf is not None:
                        zero(buf)
                continue
            if tiled:
                assert t2e_at is not None
                t2e_at(
                    c_ring_t=cr0t,
                    ring_mode_idx=bh.ring_mode_rows[ax],
                    ch_re_idx=bh.tiled_ch_re_idx,
                    ch_im_idx=bh.tiled_ch_im_idx,
                    az_re_t=bh.tiled_az_re_t[ax],
                    az_im_t=bh.tiled_az_im_t[ax],
                    w_re=w0r[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    w_im=w0i[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                )
                if n_tl > 0:
                    t2e_a(
                        c_flat=cr0, w_re=w0r[n_bulk:], w_im=w0i[n_bulk:], **az_t2e_kw
                    )
            else:
                pairs_c = [(cr0, w0r, w0i)] + ([(cr1, w1r, w1i)] if is_bih else [])
                for cr, wr, wi in pairs_c:
                    t2e_a(c_flat=cr, w_re=wr, w_im=wi, **az_t2e_kw)

            if is_bih:
                csr_c = plan_lv.direct_cones[cid]
                on(_b._e2e_bih_sep_knl(dt_str))(
                    w0_re=w0r,
                    w0_im=w0i,
                    w1_re=w1r,
                    w1_im=w1i,
                    f_dd_pow=bh.f_dd_pow[ax],
                    dec_pow=bh.dec_pow[ax],
                    u_re_pow=bh.u_re_pow[ax],
                    u_im_pow=bh.u_im_pow[ax],
                    v_re_pow=bh.v_re_pow[ax],
                    v_im_pow=bh.v_im_pow[ax],
                    cid_du_abs=bh.cid_du_abs[cid],
                    cid_du_sgn=bh.cid_du_sgn[cid],
                    cid_dv_abs=bh.cid_dv_abs[cid],
                    cid_dv_sgn=bh.cid_dv_sgn[cid],
                    cid_dd_idx=bh.cid_dd3[cid],
                    pair_sbox=csr_c.pair_sbox_rows,
                    pair_cid=csr_c.pair_cid_rows,
                    v0_re=v0r,
                    v0_im=v0i,
                    v1_re=v1r,
                    v1_im=v1i,
                )
            else:
                _run_scalar_e2e_cone_native_c(
                    plan_lv,
                    bh,
                    cid,
                    dt,
                    n_exp_ax,
                    w0r,
                    w0i,
                    v0r,
                    v0i,
                    use_fp16_e2e=use_fp16_e2e,
                    scratch_pool=scratch_pool,
                    calls=calls,
                )

            if tiled:
                assert e2t_at is not None
                e2t_at(
                    v_re=v0r[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    v_im=v0i[:n_bulk].reshape((n_g8, 8, n_exp_ax)),
                    ring_mode_idx=bh.ring_mode_rows[ax],
                    ch_re_idx=bh.tiled_ch_re_idx,
                    ch_im_idx=bh.tiled_ch_im_idx,
                    az_adj_re_t=bh.tiled_az_adj_re_t[ax],
                    az_adj_im_t=bh.tiled_az_adj_im_t[ax],
                    d_ring_t=dr0t,
                )
                if n_tl > 0:
                    e2t_a(
                        v_re=v0r[n_bulk:], v_im=v0i[n_bulk:], d_out=dr0, **az_e2t_kw
                    )
            else:
                pairs_d = [(v0r, v0i, dr0)] + ([(v1r, v1i, dr1)] if is_bih else [])
                for vr, vi, dr in pairs_d:
                    e2t_a(v_re=vr, v_im=vi, d_out=dr, **az_e2t_kw)

        post_v, post_c = bh.post_val_by_axis[ax], bh.post_col_by_axis[ax]
        no_post = post_v is None or post_c is None
        dst_b = loc_lev if no_post else loc_r
        rad_kw = {
            "ch_cs": bh.e2t_cs,
            "ch_m": bh.e2t_m,
            "pz_sgn": bh.e2t_pz_sgn,
            "scale": g_sc,
        }
        if tiled:
            assert e2t_rt_acc is not None and e2t_rt_ow is not None
            (e2t_rt_acc if no_post else e2t_rt_ow)(
                d_pos_t=d_p0t,
                d_neg_t=d_n0t,
                ev_id=bh.tiled_ev_id,
                od_id=bh.tiled_od_id,
                rad_e2t_ev=bh.tiled_rad_e2t_ev0,
                rad_e2t_od=bh.tiled_rad_e2t_od0,
                ev_mode_flat=bh.tiled_ev_mode_flat,
                od_mode_flat=bh.tiled_od_mode_flat,
                scale=g_sc,
                loc_out=dst_b[:n_bulk].reshape((n_g8, 8, n_modes)),
            )
            if n_tl > 0:
                (e2t_acc if no_post else e2t_ow)(
                    d_pos=d_p0,
                    d_neg=d_n0,
                    w_e2t=bh.e2t_w0,
                    loc_out=dst_b[n_bulk:],
                    **rad_kw,
                )
            if not no_post:
                assert wig_acc is not None
                wig_acc(
                    inp=loc_r,
                    w_val=bh.post_val_axpy_by_axis[ax],
                    w_col=bh.post_col_axpy_by_axis[ax],
                    scale=1.0,
                    out=loc_lev,
                )
        else:
            (e2t_acc if no_post else e2t_ow)(
                d_pos=d_p0, d_neg=d_n0, w_e2t=bh.e2t_w0, loc_out=dst_b, **rad_kw
            )
            if is_bih:
                e2t_acc(
                    d_pos=d_p1, d_neg=d_n1, w_e2t=bh.e2t_w1, loc_out=dst_b, **rad_kw
                )
            if not no_post:
                sp_acc(inp=loc_r, w_val=post_v, w_col=post_c, scale=1.0, out=loc_lev)

    _apply_monopole_if_needed(
        ops, plan_lv, bh.zero_mode, mp_lev, loc_lev, dt_str, on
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
    """Execute universal :math:`2d`-cone SVD M2L (real or complex)."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    sh = plan_lv.svd_ops
    assert sh is not None
    dt = np.dtype(sh.work_dtype)
    dt_str, n_b, ext_sc = dt.str, plan_lv.n_src_lev, float(sh.extent_scale)
    sp_ow = _b._sparse_apply_knl(dt_str, False)
    sp_acc = _b._sparse_apply_knl(dt_str, True)

    sh_m = (n_b, n_modes)
    rot_r = scratch_pool.get("svd_rot_re", sh_m, dt)
    lrot_r = scratch_pool.get("svd_loc_rot_re", sh_m, dt)
    rot_i = scratch_pool.get("svd_rot_im", sh_m, dt) if is_complex else None
    lrot_i = scratch_pool.get("svd_loc_rot_im", sh_m, dt) if is_complex else None
    mp_r, mp_i = (mp_lev.re, mp_lev.im) if is_complex else (mp_lev, None)
    lo_r, lo_i = (loc_lev.re, loc_lev.im) if is_complex else (loc_lev, None)

    for ax in range(dim):
        cp, cn = 2 * ax, 2 * ax + 1
        hp, hn = (
            plan_lv.direct_cones[cp].n_pairs > 0,
            plan_lv.direct_cones[cn].n_pairs > 0,
        )
        if not hp and not hn:
            continue
        if ax == 0:
            mf_r, mf_i = mp_r, mp_i
        else:
            wv, wc = (
                (sh.swap_z2y_val, sh.swap_z2y_col)
                if ax == 1
                else (sh.swap_z2x_val, sh.swap_z2x_col)
            )
            for src_a, dst_a in [(mp_r, rot_r)] + (
                [(mp_i, rot_i)] if is_complex else []
            ):
                sp_ow(inp=src_a, w_val=wv, w_col=wc, scale=1.0, out=dst_a)
            mf_r, mf_i = rot_r, rot_i

        cp_h = sh.cone_pair[ax]
        rk = cp_h.rank
        wr = scratch_pool.get("svd_w_re", (n_b, rk), dt)
        vr = scratch_pool.get("svd_v_re", (n_b, rk), dt)
        wi = scratch_pool.get("svd_w_im", (n_b, rk), dt) if is_complex else None
        vi = scratch_pool.get("svd_v_im", (n_b, rk), dt) if is_complex else None
        if ax > 0:
            zero_array_native_c(lrot_r)
            if lrot_i is not None:
                zero_array_native_c(lrot_i)
        dr, di = (lo_r, lo_i) if ax == 0 else (lrot_r, lrot_i)

        for cid, is_pos, act in ((cp, True, hp), (cn, False, hn)):
            if not act:
                continue
            csr_c = plan_lv.direct_cones[cid]
            vh_r, ut_r = (
                (cp_h.v_h_pos_re, cp_h.u_t_pos_re)
                if is_pos
                else (cp_h.v_h_neg_re, cp_h.u_t_neg_re)
            )
            skw = {
                "u_sgn_lut": cp_h.u_sgn_lut,
                "v_sgn_lut": cp_h.v_sgn_lut,
                "cid_qid": sh.cid_qid[cid],
                "cid_fxy": sh.cid_fxy[cid],
                "pair_sbox": csr_c.pair_sbox_rows,
                "pair_cid": csr_c.pair_cid_rows,
            }
            if not is_complex:
                _b._dense_matvec_knl(dt_str, False)(
                    inp=mf_r, mat_t=vh_r, scale=1.0, out=wr
                )
                _b._svd_m2l_knl(dt_str)(
                    w_src=wr, c_quad_t=cp_h.c_quad_t_re, v_out=vr, **skw
                )
                _b._dense_matvec_knl(dt_str, True)(
                    inp=vr, mat_t=ut_r, scale=ext_sc, out=dr
                )
            else:
                vh_i, ut_i = (
                    (cp_h.v_h_pos_im, cp_h.u_t_pos_im)
                    if is_pos
                    else (cp_h.v_h_neg_im, cp_h.u_t_neg_im)
                )
                _b._dense_matvec_complex_knl(dt_str, False)(
                    inp_re=mf_r,
                    inp_im=mf_i,
                    mat_re_t=vh_r,
                    mat_im_t=vh_i,
                    scale=1.0,
                    out_re=wr,
                    out_im=wi,
                )
                _b._svd_m2l_complex_knl(dt_str)(
                    w_re=wr,
                    w_im=wi,
                    c_re_t=cp_h.c_quad_t_re,
                    c_im_t=cp_h.c_quad_t_im,
                    v_re=vr,
                    v_im=vi,
                    **skw,
                )
                _b._dense_matvec_complex_knl(dt_str, True)(
                    inp_re=vr,
                    inp_im=vi,
                    mat_re_t=ut_r,
                    mat_im_t=ut_i,
                    scale=ext_sc,
                    out_re=dr,
                    out_im=di,
                )

        if ax > 0:
            wv, wc = (
                (sh.swap_y2z_t_val, sh.swap_y2z_t_col)
                if ax == 1
                else (sh.swap_x2z_t_val, sh.swap_x2z_t_col)
            )
            for src_a, dst_a in [(lrot_r, lo_r)] + (
                [(lrot_i, lo_i)] if is_complex else []
            ):
                sp_acc(inp=src_a, w_val=wv, w_col=wc, scale=1.0, out=dst_a)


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
    l_ow, l_acc = _b._list34_knl(dt_str, False), _b._list34_knl(dt_str, True)
    first = l_acc if accumulate_out else l_ow
    ikw = {
        "pair_sbox": plv.pair_sbox_rows,
        "pair_case": plv.pair_case_rows,
        "pair_scale": plv.pair_scale_rows,
        "dst_idx": plv.dst_idx,
    }
    first(x_src=x_re, case_mats_t=plv.case_mats_t_re, y_out=out_re, **ikw)
    l_ow(x_src=x_im, case_mats_t=plv.case_mats_t_im, y_out=tmp_re, **ikw)
    out_re -= tmp_re
    first(x_src=x_im, case_mats_t=plv.case_mats_t_re, y_out=out_im, **ikw)
    l_acc(x_src=x_re, case_mats_t=plv.case_mats_t_im, y_out=out_im, **ikw)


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
    y_re = scratch_pool.get("l3_y_re", (pl3.n_tgt_boxes, n_q), dt)
    sc_k = _b._scatter_pot_knl(dt.str)
    if not is_complex:
        _b._list34_knl(dt.str, False)(
            x_src=mp_lev,
            case_mats_t=pl3.case_mats_t_re,
            pair_sbox=pl3.pair_sbox_rows,
            pair_case=pl3.pair_case_rows,
            pair_scale=pl3.pair_scale_rows,
            dst_idx=pl3.dst_idx,
            y_out=y_re,
        )
        sc_k(y_box=y_re, box_gidx=pl3.box_gidx, pot=pot_re)
        return
    assert pot_im is not None
    y_im = scratch_pool.get("l3_y_im", (pl3.n_tgt_boxes, n_q), dt)
    tmp_re = scratch_pool.get("l3_tmp_re", (pl3.n_tgt_boxes, n_q), dt)
    _run_list34_complex(
        dt.str, pl3, mp_lev.re, mp_lev.im, y_re, y_im, tmp_re, accumulate_out=False
    )
    sc_k(y_box=y_re, box_gidx=pl3.box_gidx, pot=pot_re)
    sc_k(y_box=y_im, box_gidx=pl3.box_gidx, pot=pot_im)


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
    """Execute adaptive 2:1 List-4 P2L across all target levels on host."""
    pl4 = _mirror_list4_plan(queue, plan_l4_dev)
    dt = np.dtype(sw_re.dtype)
    g_k, l4_acc = _b._gather_weights_knl(dt.str), _b._list34_knl(dt.str, True)
    x_re = scratch_pool.get("l4_x_re", (pl4.n_src_boxes, n_q), dt)
    g_k(src_weights=sw_re, box_gidx=pl4.src_gidx, x_src=x_re)
    x_im = (
        scratch_pool.get("l4_x_im", (pl4.n_src_boxes, n_q), dt)
        if is_complex
        else None
    )
    if is_complex:
        g_k(src_weights=sw_im, box_gidx=pl4.src_gidx, x_src=x_im)
    for lev, plv in pl4.level_plans:
        if not is_complex:
            l4_acc(
                x_src=x_re,
                case_mats_t=plv.case_mats_t_re,
                pair_sbox=plv.pair_sbox_rows,
                pair_case=plv.pair_case_rows,
                pair_scale=plv.pair_scale_rows,
                dst_idx=plv.dst_idx,
                y_out=local_exps[lev],
            )
        else:
            assert x_im is not None
            lo_c = local_exps[lev]
            tmp_re = scratch_pool.get("l4_tmp_re", lo_c.re.shape, dt)
            zero_array_native_c(tmp_re)
            _run_list34_complex(
                dt.str,
                plv,
                x_re,
                x_im,
                lo_c.re,
                lo_c.im,
                tmp_re,
                accumulate_out=True,
            )
