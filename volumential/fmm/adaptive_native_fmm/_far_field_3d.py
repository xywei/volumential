# SPDX-License-Identifier: MIT
"""Shared 3D far-field Loopty dispatchers for adaptive and classical FMM."""

from __future__ import annotations

import math

import numpy as np

from volumential.fmm.adaptive_native_fmm._operators import _M2L3DOperators
from volumential.fmm.adaptive_native_fmm.runtime import (
    _build_leaf_point_plan,
    _get_adaptive_kernels_mod,
    _LeafPointPlan,
)
from volumential.tree.adaptive import (
    AdaptiveTree,
)


def _run_adaptive_fmm3d_p2m(
    order: int,
    nd: int,
    has_chg: int,
    has_dip: int,
    kappa: float,
    root_extent: float,
    tree: AdaptiveTree,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    a_nm: np.ndarray,
    b_nm: np.ndarray,
    sec_c: np.ndarray,
    sub_c: np.ndarray,
    ox: np.ndarray,
    cx_d: np.ndarray,
    vx: np.ndarray,
    oy: np.ndarray,
    cy_d: np.ndarray,
    vy: np.ndarray,
    oz: np.ndarray,
    cz_d: np.ndarray,
    vz: np.ndarray,
    mp: np.ndarray,
    *,
    src_leaf_plan: _LeafPointPlan | None = None,
) -> None:
    """Execute 3D Laplace/Yukawa adaptive ``P2M`` via Loopty Native-C kernels."""
    del a_nm, b_nm, sec_c, sub_c, ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz
    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    lp = (
        src_leaf_plan
        if src_leaf_plan is not None
        else _build_leaf_point_plan(tree, is_src=True)
    )
    if lp.leaf_boxes.size == 0:
        return

    tbls = af_k.schmidt_adaptive_tables(int(order))
    if lp.is_contiguous:
        x_v = np.ascontiguousarray(sx, dtype=np.float64)
        y_v = np.ascontiguousarray(sy, dtype=np.float64)
        z_v = np.ascontiguousarray(sz, dtype=np.float64)
    else:
        assert lp.gather_idx is not None
        x_v = np.ascontiguousarray(sx[lp.gather_idx], dtype=np.float64)
        y_v = np.ascontiguousarray(sy[lp.gather_idx], dtype=np.float64)
        z_v = np.ascontiguousarray(sz[lp.gather_idx], dtype=np.float64)
    x_r = Rows(x_v, offsets=lp.offsets)
    y_r = Rows(y_v, offsets=lp.offsets)
    z_r = Rows(z_v, offsets=lp.offsets)

    use_chg = bool(has_chg) and (q_soa is not None)
    use_dip = bool(has_dip) and (d_soa is not None)
    kappa_f = float(kappa)

    for d in range(int(nd)):
        mp_d = (
            mp[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(mp[:, d, :], dtype=np.float64)
        )
        if kappa_f == 0.0:
            kn_chg = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_p2m_laplace_chg", "<f8"
            )
            if use_chg:
                assert q_soa is not None
                q_v = (
                    np.ascontiguousarray(q_soa[d], dtype=np.float64)
                    if lp.is_contiguous
                    else np.ascontiguousarray(
                        q_soa[d][lp.gather_idx], dtype=np.float64
                    )
                )
                kn_chg(
                    lp.leaf_boxes,
                    lp.cx,
                    lp.cy,
                    lp.cz,
                    lp.inv_h,
                    x_r,
                    y_r,
                    z_r,
                    Rows(q_v, offsets=lp.offsets),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    mp_d,
                )
            if use_dip:
                assert d_soa is not None
                mx = np.zeros_like(mp_d)
                my = np.zeros_like(mp_d)
                mz = np.zeros_like(mp_d)
                for axis, m_buf in enumerate((mx, my, mz)):
                    dv = (
                        np.ascontiguousarray(d_soa[d, axis], dtype=np.float64)
                        if lp.is_contiguous
                        else np.ascontiguousarray(
                            d_soa[d, axis][lp.gather_idx], dtype=np.float64
                        )
                    )
                    kn_chg(
                        lp.leaf_boxes,
                        lp.cx,
                        lp.cy,
                        lp.cz,
                        lp.inv_h,
                        x_r,
                        y_r,
                        z_r,
                        Rows(dv, offsets=lp.offsets),
                        tbls["a_mat"],
                        tbls["b_mat"],
                        tbls["sec_shift"],
                        tbls["sh_cos"],
                        tbls["sh_sin"],
                        m_buf,
                    )
                kn_diff = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_apply_diff_add", "<f8"
                )
                kn_diff(
                    lp.leaf_boxes,
                    lp.inv_h,
                    mx,
                    my,
                    mz,
                    tbls["dx_c0"],
                    tbls["dx_c1"],
                    tbls["dx_v0"],
                    tbls["dx_v1"],
                    tbls["dy_c0"],
                    tbls["dy_c1"],
                    tbls["dy_v0"],
                    tbls["dy_v1"],
                    tbls["dz_c0"],
                    tbls["dz_v0"],
                    mp_d,
                )
        else:
            h_max_leaf = float(root_extent) / float(1 << lp.min_leaf_level)
            max_kr = kappa_f * 0.5 * math.sqrt(3.0) * h_max_leaf
            n_mil = af_k.compute_miller_start(
                int(order) + (1 if use_dip else 0), max_kr
            )
            miller_c = af_k.miller_3d_cf_coefs(n_mil)
            if use_chg and not use_dip:
                assert q_soa is not None
                q_v = (
                    np.ascontiguousarray(q_soa[d], dtype=np.float64)
                    if lp.is_contiguous
                    else np.ascontiguousarray(
                        q_soa[d][lp.gather_idx], dtype=np.float64
                    )
                )
                kn_yc = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_p2m_yukawa_chg", "<f8"
                )
                kn_yc(
                    lp.leaf_boxes,
                    lp.cx,
                    lp.cy,
                    lp.cz,
                    lp.inv_h,
                    x_r,
                    y_r,
                    z_r,
                    Rows(q_v, offsets=lp.offsets),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    miller_c,
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    kappa_f,
                    mp_d,
                )
            else:
                z_zero = np.zeros_like(x_v)
                q_v = (
                    (
                        np.ascontiguousarray(q_soa[d], dtype=np.float64)
                        if lp.is_contiguous
                        else np.ascontiguousarray(
                            q_soa[d][lp.gather_idx], dtype=np.float64
                        )
                    )
                    if use_chg and q_soa is not None
                    else z_zero
                )
                if use_dip and d_soa is not None:
                    dx_v = (
                        np.ascontiguousarray(d_soa[d, 0], dtype=np.float64)
                        if lp.is_contiguous
                        else np.ascontiguousarray(
                            d_soa[d, 0][lp.gather_idx], dtype=np.float64
                        )
                    )
                    dy_v = (
                        np.ascontiguousarray(d_soa[d, 1], dtype=np.float64)
                        if lp.is_contiguous
                        else np.ascontiguousarray(
                            d_soa[d, 1][lp.gather_idx], dtype=np.float64
                        )
                    )
                    dz_v = (
                        np.ascontiguousarray(d_soa[d, 2], dtype=np.float64)
                        if lp.is_contiguous
                        else np.ascontiguousarray(
                            d_soa[d, 2][lp.gather_idx], dtype=np.float64
                        )
                    )
                else:
                    dx_v = dy_v = dz_v = z_zero
                gamma2_arr = np.ascontiguousarray(
                    (kappa_f / lp.inv_h) ** 2, dtype=np.float64
                )
                kn_yf = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_p2m_yukawa_full", "<f8"
                )
                kn_yf(
                    lp.leaf_boxes,
                    lp.cx,
                    lp.cy,
                    lp.cz,
                    lp.inv_h,
                    gamma2_arr,
                    x_r,
                    y_r,
                    z_r,
                    Rows(q_v, offsets=lp.offsets),
                    Rows(dx_v, offsets=lp.offsets),
                    Rows(dy_v, offsets=lp.offsets),
                    Rows(dz_v, offsets=lp.offsets),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    miller_c,
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    tbls["deg_of_sh"],
                    tbls["inv_2n3"],
                    tbls["dx_c0"],
                    tbls["dx_c1"],
                    tbls["dx_v0"],
                    tbls["dx_v1"],
                    tbls["dy_c0"],
                    tbls["dy_c1"],
                    tbls["dy_v0"],
                    tbls["dy_v1"],
                    tbls["dz_c0"],
                    tbls["dz_v0"],
                    kappa_f,
                    1.0 if use_chg else 0.0,
                    1.0 if use_dip else 0.0,
                    mp_d,
                )
        if int(nd) > 1:
            mp[:, d, :] = mp_d


def _run_adaptive_fmm3d_m2m_level(
    order: int,
    nd: int,
    is_laplace: int,
    b0: int,
    b1: int,
    tree: AdaptiveTree,
    pars: np.ndarray,
    t_m2m: np.ndarray,
    mp: np.ndarray,
) -> None:
    """Execute one 3D adaptive Walsh--Hadamard ``M2M`` level via Loopty."""
    del order, is_laplace
    if b1 <= b0:
        return
    cands = np.arange(int(b0), int(b1), dtype=np.int32)
    act_mask = (tree.is_leaf[cands] == 0) & (
        tree.src_end[cands] > tree.src_start[cands]
    )
    par_boxes = np.ascontiguousarray(cands[act_mask], dtype=np.int32)
    if par_boxes.size == 0:
        return

    ch = tree.children[par_boxes]  # (n_act, 8)
    valid = ch >= 0
    ch_safe = np.where(valid, ch, 0).astype(np.int32, copy=False)
    has_src = valid & (tree.src_end[ch_safe] > tree.src_start[ch_safe])
    if not np.any(has_src):
        return
    child_boxes = np.ascontiguousarray(ch_safe, dtype=np.int32)
    child_mask = np.ascontiguousarray(has_src.astype(np.float64))

    af_k = _get_adaptive_kernels_mod()
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    pars_i32 = np.ascontiguousarray(pars, dtype=np.int32)
    t_mat = np.ascontiguousarray(t_m2m, dtype=np.float64)
    kn = af_k.native_c_adaptive_fmm_kernel("fmm3d_m2m_level", "<f8")

    for d in range(int(nd)):
        mp_d = (
            mp[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(mp[:, d, :], dtype=np.float64)
        )
        mp_src = np.array(mp_d, copy=True)
        kn(
            par_boxes,
            child_boxes,
            child_mask,
            wh8,
            xor8,
            pars_i32,
            t_mat,
            mp_src,
            mp_d,
        )
        if int(nd) > 1:
            mp[:, d, :] = mp_d


def _run_adaptive_fmm3d_l2l_level(
    order: int,
    nd: int,
    is_laplace: int,
    b0: int,
    b1: int,
    tree: AdaptiveTree,
    pars: np.ndarray,
    t_m2m: np.ndarray,
    loc: np.ndarray,
) -> None:
    """Execute one 3D adaptive Walsh--Hadamard ``L2L`` level via Loopty."""
    del order, is_laplace
    if b1 <= b0:
        return
    cands = np.arange(int(b0), int(b1), dtype=np.int32)
    act_mask = (tree.is_leaf[cands] == 0) & (
        tree.tgt_end[cands] > tree.tgt_start[cands]
    )
    par_boxes = np.ascontiguousarray(cands[act_mask], dtype=np.int32)
    if par_boxes.size == 0:
        return

    ch = tree.children[par_boxes]  # (n_act, 8)
    valid = ch >= 0
    ch_safe = np.where(valid, ch, 0).astype(np.int32, copy=False)
    has_tgt = valid & (tree.tgt_end[ch_safe] > tree.tgt_start[ch_safe])
    if not np.any(has_tgt):
        return

    af_k = _get_adaptive_kernels_mod()
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    pars_i32 = np.ascontiguousarray(pars, dtype=np.int32)
    t_mat = np.ascontiguousarray(t_m2m, dtype=np.float64)
    kn = af_k.native_c_adaptive_fmm_kernel("fmm3d_l2l_level", "<f8")

    n_act = int(par_boxes.size)
    n_sh = int(loc.shape[2])
    ch_out = np.empty((n_act, 8, n_sh), dtype=np.float64)
    valid_c = ch_safe[has_tgt]

    for d in range(int(nd)):
        loc_d = (
            loc[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(loc[:, d, :], dtype=np.float64)
        )
        kn(par_boxes, wh8, xor8, pars_i32, t_mat, loc_d, ch_out)
        loc_d[valid_c] += ch_out[has_tgt]
        if int(nd) > 1:
            loc[:, d, :] = loc_d


def _run_adaptive_fmm3d_m2l_axis_pair(
    ax: int,
    order: int,
    nd: int,
    inv_h: float,
    ops: _M2L3DOperators,
    act_s: np.ndarray,
    act_t: np.ndarray,
    ps: np.ndarray,
    psi: np.ndarray,
    pci: np.ndarray,
    ns_a: np.ndarray,
    nsi: np.ndarray,
    nci: np.ndarray,
    mp: np.ndarray,
    loc: np.ndarray,
) -> int:
    """Execute one 3D 6-cone plane-wave ``M2L`` axis pair via Loopty kernels."""
    n_act_s = int(act_s.size)
    n_act_t = int(act_t.size)
    if n_act_s == 0 or n_act_t == 0:
        return 0

    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    tbls = af_k.schmidt_adaptive_tables(int(order))
    w_col_idx = tbls["w_col_idx"]

    n_sh = int(ops.n_sh)
    n_ch = int(ops.n_ch)
    n_lam = int(ops.n_lam)
    n_exp = int(ops.mode_counts[ax])
    inv_h_f = float(inv_h)

    kn_wrot = af_k.native_c_adaptive_fmm_kernel("fmm3d_wigner_rot", "<f8")
    kn_m2e_rad = af_k.native_c_adaptive_fmm_kernel("fmm3d_m2e_rad", "<f8")
    kn_m2e_az = af_k.native_c_adaptive_fmm_kernel("fmm3d_m2e_az", "<f8")
    kn_e2e = af_k.native_c_adaptive_fmm_kernel("fmm3d_e2e_cone", "<f8")
    kn_e2l_az = af_k.native_c_adaptive_fmm_kernel("fmm3d_e2l_az", "<f8")
    kn_e2l_rad = af_k.native_c_adaptive_fmm_kernel("fmm3d_e2l_rad", "<f8")

    w_fwd = None if ax == 0 else (ops.w_z2y if ax == 1 else ops.w_z2x)
    w_bwd = None if ax == 0 else (ops.w_y2z if ax == 1 else ops.w_x2z)

    ring_modes_vals = np.arange(n_exp, dtype=np.int32)
    ring_modes_rows = Rows(ring_modes_vals, offsets=ops.ring_starts[ax])
    ch_is_imag_f = np.ascontiguousarray(ops.ch_is_imag, dtype=np.float64)

    sh_pos_re = ops.shift_re[2 * ax]
    sh_pos_im = ops.shift_im[2 * ax]
    sh_neg_re = ops.shift_re[2 * ax + 1]
    sh_neg_im = ops.shift_im[2 * ax + 1]

    wp = np.empty((n_act_s, n_lam, n_ch), dtype=np.float64)
    wn = np.empty((n_act_s, n_lam, n_ch), dtype=np.float64)
    ep_re = np.empty((n_act_s, n_exp), dtype=np.float64)
    ep_im = np.empty((n_act_s, n_exp), dtype=np.float64)
    en_re = np.empty((n_act_s, n_exp), dtype=np.float64)
    en_im = np.empty((n_act_s, n_exp), dtype=np.float64)

    m_rot = np.empty((n_act_s, n_sh), dtype=np.float64) if ax != 0 else None

    chunk_t = min(n_act_t, 256)
    vp_re = np.empty((chunk_t, n_exp), dtype=np.float64)
    vp_im = np.empty((chunk_t, n_exp), dtype=np.float64)
    vn_re = np.empty((chunk_t, n_exp), dtype=np.float64)
    vn_im = np.empty((chunk_t, n_exp), dtype=np.float64)
    t_ev = np.empty((chunk_t, n_lam, n_ch), dtype=np.float64)
    t_od = np.empty((chunk_t, n_lam, n_ch), dtype=np.float64)
    l_rot = np.empty((chunk_t, n_sh), dtype=np.float64)
    l_out = np.empty((chunk_t, n_sh), dtype=np.float64) if ax != 0 else None

    for d in range(int(nd)):
        mp_d = (
            mp[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(mp[:, d, :], dtype=np.float64)
        )
        m_sub = np.ascontiguousarray(mp_d[act_s], dtype=np.float64)
        if ax != 0:
            assert w_fwd is not None and m_rot is not None
            kn_wrot(w_fwd, w_col_idx, m_sub, m_rot)
            m_use = m_rot
        else:
            m_use = m_sub

        kn_m2e_rad(
            m_use,
            ops.rad_even_val,
            ops.rad_even_col,
            ops.rad_odd_val,
            ops.rad_odd_col,
            wp,
            wn,
        )
        n_ch_re = int(ops.n_ch_re)
        kn_m2e_az(
            np.ascontiguousarray(wp[:, :, :n_ch_re]),
            np.ascontiguousarray(wp[:, :, n_ch_re:]),
            np.ascontiguousarray(wn[:, :, :n_ch_re]),
            np.ascontiguousarray(wn[:, :, n_ch_re:]),
            ops.ring_of_mode[ax],
            ops.az_m2e_re[ax],
            ops.az_m2e_im[ax],
            ep_re,
            ep_im,
            en_re,
            en_im,
        )

        loc_d = (
            loc[:, 0, :]
            if int(nd) == 1
            else np.ascontiguousarray(loc[:, d, :], dtype=np.float64)
        )

        for t0 in range(0, n_act_t, chunk_t):
            t1 = min(t0 + chunk_t, n_act_t)
            nt_c = t1 - t0
            ps0 = int(ps[t0])
            ps1 = int(ps[t1])
            ns0 = int(ns_a[t0])
            ns1 = int(ns_a[t1])
            ps_loc = np.ascontiguousarray(ps[t0 : t1 + 1] - ps0, dtype=np.int32)
            ns_loc = np.ascontiguousarray(ns_a[t0 : t1 + 1] - ns0, dtype=np.int32)
            psi_loc = np.ascontiguousarray(psi[ps0:ps1], dtype=np.int32)
            pci_loc = np.ascontiguousarray(pci[ps0:ps1], dtype=np.int32)
            nsi_loc = np.ascontiguousarray(nsi[ns0:ns1], dtype=np.int32)
            nci_loc = np.ascontiguousarray(nci[ns0:ns1], dtype=np.int32)

            vp_r_c = vp_re[:nt_c]
            vp_i_c = vp_im[:nt_c]
            vn_r_c = vn_re[:nt_c]
            vn_i_c = vn_im[:nt_c]
            t_ev_c = t_ev[:nt_c]
            t_od_c = t_od[:nt_c]
            l_rot_c = l_rot[:nt_c]

            kn_e2e(
                ep_re,
                ep_im,
                en_re,
                en_im,
                sh_pos_re,
                sh_pos_im,
                sh_neg_re,
                sh_neg_im,
                Rows(psi_loc, offsets=ps_loc),
                Rows(pci_loc, offsets=ps_loc),
                Rows(nsi_loc, offsets=ns_loc),
                Rows(nci_loc, offsets=ns_loc),
                vp_r_c,
                vp_i_c,
                vn_r_c,
                vn_i_c,
            )
            kn_e2l_az(
                vp_r_c,
                vp_i_c,
                vn_r_c,
                vn_i_c,
                ring_modes_rows,
                ops.az_e2l[ax],
                ch_is_imag_f,
                t_ev_c,
                t_od_c,
            )
            kn_e2l_rad(
                t_ev_c,
                t_od_c,
                ops.rad_e2l_val,
                ops.sh_to_ch,
                ops.sh_z_par,
                l_rot_c,
            )
            if ax != 0:
                assert w_bwd is not None and l_out is not None
                l_out_c = l_out[:nt_c]
                kn_wrot(w_bwd, w_col_idx, l_rot_c, l_out_c)
                loc_d[act_t[t0:t1]] += inv_h_f * l_out_c
            else:
                loc_d[act_t[t0:t1]] += inv_h_f * l_rot_c

        if int(nd) > 1:
            loc[:, d, :] = loc_d

    return 0
