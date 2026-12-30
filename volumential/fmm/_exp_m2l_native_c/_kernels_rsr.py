# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Fused :math:`O(p^3)` Rotate--Shift--Rotate (RSR) CPU & GPU Loopty kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Schedule,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import where

from volumential.fmm._exp_m2l_native_c._kernels_m2l import (
    _MAX_CYCLIC_SH,
    _MAX_RSR_SH,
    _n_act_ch_e,
    _n_ch_box_e,
    _n_ch_e,
    _n_deg_e,
    _n_gp_e,
    _n_par_box_e,
    _n_par_e,
    _n_sh_e,
    _rsr_nnz_c_e,
    _rsr_nnz_ct_e,
    _rsr_nnz_dy_e,
    _rsr_nnz_dyt_e,
    _rsr_nnz_ev_e,
    _rsr_nnz_od_e,
    _rsr_nnz_tz_e,
    _rsr_nnz_tzev_e,
    _rsr_nnz_tzod_e,
    _rsr_nnz_z_e,
    _rsr_par_ch_e,
    _rsr_slot_e,
    _T_mat_e,
    _T_out_e,
    _T_val_e,
)


@kernel
def exp_rsr_m2m_fused_cpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_val_e],
    child_ids: Arr[Fin[_n_par_e], Fin[8], Fin[_n_ch_box_e]],
    child_valid: Arr[Fin[_n_par_e], Fin[8], _T_mat_e],
    oct_pos_lut: Arr[Fin[4], Fin[8]],
    oct_neg_lut: Arr[Fin[4], Fin[8]],
    dk_signs: Arr[Fin[4], Fin[_n_sh_e], _T_mat_e],
    s_inv: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_cos: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_sin: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_partner: Arr[Fin[_n_sh_e], Fin[_n_sh_e]],
    dy_t_col: Arr[Fin[_n_sh_e], _rsr_nnz_dyt_e, Fin[max_sh]],  # noqa: F821
    dy_t_val: Arr[Fin[_n_sh_e], _rsr_nnz_dyt_e, _T_mat_e],
    z_m2m_col: Arr[Fin[_n_sh_e], _rsr_nnz_z_e, Fin[max_sh]],  # noqa: F821
    z_m2m_val: Arr[Fin[_n_sh_e], _rsr_nnz_z_e, _T_mat_e],
    row_eo: Arr[Fin[_n_sh_e], Fin[2]],
    dy_col: Arr[Fin[_n_sh_e], _rsr_nnz_dy_e, Fin[max_sh]],  # noqa: F821
    dy_val: Arr[Fin[_n_sh_e], _rsr_nnz_dy_e, _T_mat_e],
    dst_parent: Arr[Fin[_n_par_e], Distinct[Fin[_n_par_box_e]]],
    mpole_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_out_e],
    *,
    max_sh: Const[int] = _MAX_RSR_SH,
):
    """Fused per-parent L1/L2-resident :math:`O(p^3)` 4-diagonal RSR M2M."""
    for p in child_ids.dom:
        if _n_sh_e <= max_sh:
            eo_in = scratch((max_sh, 8), dtype=_T_out_e)
            eo_rot = scratch((max_sh, 2, 4), dtype=_T_out_e)
            z_out = scratch((max_sh, 4), dtype=_T_out_e)
            par_rot = scratch((max_sh, 4), dtype=_T_out_e)

            for k in oct_pos_lut.dom:
                op = oct_pos_lut[k]
                on = oct_neg_lut[k]
                c_pos = child_ids[p, op]
                v_pos = let(child_valid[p, op])
                c_neg = child_ids[p, on]
                v_neg = let(child_valid[p, on])
                for mu in rz_cos.dom:
                    pt = rz_partner[mu]
                    sp_mu = dk_signs[k, mu]
                    sn_mu = sp_mu * s_inv[mu]
                    mp_mu = v_pos * mpole_child[c_pos, mu] * sp_mu
                    mn_mu = v_neg * mpole_child[c_neg, mu] * sn_mu
                    e_mu = mp_mu + mn_mu
                    o_mu = mp_mu - mn_mu
                    sp_pt = dk_signs[k, pt]
                    sn_pt = sp_pt * s_inv[pt]
                    mp_pt = v_pos * mpole_child[c_pos, pt] * sp_pt
                    mn_pt = v_neg * mpole_child[c_neg, pt] * sn_pt
                    e_pt = mp_pt + mn_pt
                    o_pt = mp_pt - mn_pt
                    ca = rz_cos[mu]
                    sa = rz_sin[mu]
                    eo_in[mu, k] = ca * e_mu - sa * e_pt
                    eo_in[mu, k + 4] = ca * o_mu - sa * o_pt

            for r1 in dy_t_col.dom:
                acc8 = scratch(Fin[8], dtype=_T_out_e)
                for d0 in acc8.dom:
                    acc8[d0] = 0.0
                for j1 in dy_t_col.dom[r1]:
                    c1 = dy_t_col[r1, j1]
                    v1 = let(dy_t_val[r1, j1])
                    for d1 in acc8.dom:
                        acc8[d1] += v1 * eo_in[c1, d1]
                for d1s in oct_pos_lut.dom:
                    eo_rot[r1, 0, d1s] = acc8[d1s]
                    eo_rot[r1, 1, d1s] = acc8[d1s + 4]

            for r2 in z_m2m_col.dom:
                eo = row_eo[r2]
                acc4_z = scratch(Fin[4], dtype=_T_out_e)
                for d20 in acc4_z.dom:
                    acc4_z[d20] = 0.0
                for j2 in z_m2m_col.dom[r2]:
                    c2 = z_m2m_col[r2, j2]
                    v2 = let(z_m2m_val[r2, j2])
                    for d2 in acc4_z.dom:
                        acc4_z[d2] += v2 * eo_rot[c2, eo, d2]
                for d2s in acc4_z.dom:
                    z_out[r2, d2s] = acc4_z[d2s]

            for r3 in dy_col.dom:
                acc4_p = scratch(Fin[4], dtype=_T_out_e)
                for d30 in acc4_p.dom:
                    acc4_p[d30] = 0.0
                for j3 in dy_col.dom[r3]:
                    c3 = dy_col[r3, j3]
                    v3 = let(dy_val[r3, j3])
                    for d3 in acc4_p.dom:
                        acc4_p[d3] += v3 * z_out[c3, d3]
                for d3s in acc4_p.dom:
                    par_rot[r3, d3s] = acc4_p[d3s]

            dp = dst_parent[p]
            for r4 in rz_cos.dom:
                pt4 = rz_partner[r4]
                ca4 = let(rz_cos[r4])
                sa4 = let(rz_sin[r4])
                mpole_parent[dp, r4] += reduce_sum(
                    dk_signs[k4, r4]
                    * (ca4 * par_rot[r4, k4] + sa4 * par_rot[pt4, k4])
                    for k4 in oct_pos_lut.dom
                )


@kernel
def exp_rsr_l2l_fused_cpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_val_e],
    src_parent: Arr[Fin[_n_par_e], Fin[_n_par_box_e]],
    dk_signs: Arr[Fin[4], Fin[_n_sh_e], _T_mat_e],
    rz_cos: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_sin: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_partner: Arr[Fin[_n_sh_e], Fin[_n_sh_e]],
    dy_t_col: Arr[Fin[_n_sh_e], _rsr_nnz_dyt_e, Fin[max_sh]],  # noqa: F821
    dy_t_val: Arr[Fin[_n_sh_e], _rsr_nnz_dyt_e, _T_mat_e],
    z_ev_col: Arr[Fin[_n_sh_e], _rsr_nnz_ev_e, Fin[max_sh]],  # noqa: F821
    z_ev_val: Arr[Fin[_n_sh_e], _rsr_nnz_ev_e, _T_mat_e],
    z_od_col: Arr[Fin[_n_sh_e], _rsr_nnz_od_e, Fin[max_sh]],  # noqa: F821
    z_od_val: Arr[Fin[_n_sh_e], _rsr_nnz_od_e, _T_mat_e],
    dy_col: Arr[Fin[_n_sh_e], _rsr_nnz_dy_e, Fin[max_sh]],  # noqa: F821
    dy_val: Arr[Fin[_n_sh_e], _rsr_nnz_dy_e, _T_mat_e],
    oct_signs: Arr[Fin[8], Fin[_n_sh_e], _T_mat_e],
    oct_to_k: Arr[Fin[8], Fin[4]],
    oct_odd_sgn: Arr[Fin[8], _T_mat_e],
    par_child_dst: Arr[Fin[_n_par_e], _rsr_par_ch_e, Distinct[Fin[_n_ch_box_e]]],
    par_child_oct: Arr[Fin[_n_par_e], _rsr_par_ch_e, Fin[8]],
    loc_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_out_e],
    *,
    max_sh: Const[int] = _MAX_RSR_SH,
):
    """Fused per-parent L1/L2-resident exact-transpose 4-diagonal RSR L2L."""
    for p in src_parent.dom:
        if _n_sh_e <= max_sh:
            par_in = scratch((max_sh, 4), dtype=_T_out_e)
            par_rot = scratch((max_sh, 4), dtype=_T_out_e)
            eo_out = scratch((max_sh, 8), dtype=_T_out_e)
            ch_rot = scratch((max_sh, 2, 4), dtype=_T_out_e)

            sp = src_parent[p]
            for r0 in rz_cos.dom:
                pt0 = rz_partner[r0]
                ca0 = let(rz_cos[r0])
                sa0 = let(rz_sin[r0])
                lr0 = let(loc_parent[sp, r0])
                lp0 = let(loc_parent[sp, pt0])
                for k0 in dk_signs.dom:
                    par_in[r0, k0] = ca0 * (dk_signs[k0, r0] * lr0) - sa0 * (
                        dk_signs[k0, pt0] * lp0
                    )

            for r1 in dy_t_col.dom:
                acc4_r = scratch(Fin[4], dtype=_T_out_e)
                for d10 in acc4_r.dom:
                    acc4_r[d10] = 0.0
                for j1 in dy_t_col.dom[r1]:
                    c1 = dy_t_col[r1, j1]
                    v1 = let(dy_t_val[r1, j1])
                    for d1 in acc4_r.dom:
                        acc4_r[d1] += v1 * par_in[c1, d1]
                for d1s in acc4_r.dom:
                    par_rot[r1, d1s] = acc4_r[d1s]

            for r2 in z_ev_col.dom:
                acc_ev = scratch(Fin[4], dtype=_T_out_e)
                acc_od = scratch(Fin[4], dtype=_T_out_e)
                for d20 in acc_ev.dom:
                    acc_ev[d20] = 0.0
                    acc_od[d20] = 0.0
                for je in z_ev_col.dom[r2]:
                    ce = z_ev_col[r2, je]
                    ve = let(z_ev_val[r2, je])
                    for d_ev in acc_ev.dom:
                        acc_ev[d_ev] += ve * par_rot[ce, d_ev]
                for jo in z_od_col.dom[r2]:
                    co = z_od_col[r2, jo]
                    vo = let(z_od_val[r2, jo])
                    for d_od in acc_od.dom:
                        acc_od[d_od] += vo * par_rot[co, d_od]
                for d2s in acc_ev.dom:
                    eo_out[r2, d2s] = acc_ev[d2s]
                    eo_out[r2, d2s + 4] = acc_od[d2s]

            for r3 in dy_col.dom:
                acc8 = scratch(Fin[8], dtype=_T_out_e)
                for d30 in acc8.dom:
                    acc8[d30] = 0.0
                for j3 in dy_col.dom[r3]:
                    c3 = dy_col[r3, j3]
                    v3 = let(dy_val[r3, j3])
                    for d3 in acc8.dom:
                        acc8[d3] += v3 * eo_out[c3, d3]
                for d3s in dk_signs.dom:
                    ch_rot[r3, 0, d3s] = acc8[d3s]
                    ch_rot[r3, 1, d3s] = acc8[d3s + 4]

            for ic in par_child_dst.dom[p]:
                dst = par_child_dst[p, ic]
                oc = par_child_oct[p, ic]
                k_ch = oct_to_k[oc]
                s_odd = let(oct_odd_sgn[oc])
                for mu in loc_child.dom[dst]:
                    pt_m = rz_partner[mu]
                    ca_m = rz_cos[mu]
                    sa_m = rz_sin[mu]
                    ue = ca_m * ch_rot[mu, 0, k_ch] + sa_m * ch_rot[pt_m, 0, k_ch]
                    uo = ca_m * ch_rot[mu, 1, k_ch] + sa_m * ch_rot[pt_m, 1, k_ch]
                    loc_child[dst, mu] += oct_signs[oc, mu] * (ue + s_odd * uo)


@kernel
def exp_rsr_cyclic_m2m_cpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_val_e],
    child_ids: Arr[Fin[_n_gp_e], Fin[tile_p], Fin[8], Fin[_n_ch_box_e]],  # noqa: F821
    child_valid: Arr[Fin[_n_gp_e], Fin[tile_p], Fin[8], _T_mat_e],  # noqa: F821
    tz_col: Arr[Fin[_n_sh_e], _rsr_nnz_tz_e, Fin[max_sh]],  # noqa: F821
    tz_val: Arr[Fin[_n_sh_e], _rsr_nnz_tz_e, _T_mat_e],
    c_col: Arr[Fin[_n_sh_e], _rsr_nnz_c_e, Fin[max_sh]],  # noqa: F821
    c_val: Arr[Fin[_n_sh_e], _rsr_nnz_c_e, _T_mat_e],
    sz_par: Arr[Fin[_n_sh_e], Fin[2]],
    sz_sign: Arr[Fin[_n_sh_e], _T_mat_e],
    half_pow: Arr[Fin[_n_sh_e], _T_mat_e],
    dst_parent: Arr[
        Fin[_n_gp_e], Fin[tile_p], Distinct[Fin[_n_par_box_e]]  # noqa: F821
    ],
    mpole_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_out_e],
    *,
    tile_p: Const[int] = 8,
    max_sh: Const[int] = _MAX_CYCLIC_SH,
):
    """Fused ``tile_p``-lockstep AVX-512 cyclic ``8 -> 4 -> 2 -> 1`` M2M."""
    for g in child_ids.dom:
        if _n_sh_e <= max_sh:
            buf4 = scratch((4, max_sh, tile_p), dtype=_T_out_e)
            buf2 = scratch((2, max_sh, tile_p), dtype=_T_out_e)

            for s1 in buf4.dom:
                w_eo1 = scratch((max_sh, 2, tile_p), dtype=_T_out_e)
                tmp1 = scratch((max_sh, tile_p), dtype=_T_out_e)
                for tp1 in child_ids.dom[g]:
                    cp = child_ids[g, tp1, s1]
                    vp = let(child_valid[g, tp1, s1])
                    cn = child_ids[g, tp1, s1 + 4]
                    vn = let(child_valid[g, tp1, s1 + 4])
                    for mu1 in sz_sign.dom:
                        hp = half_pow[mu1]
                        a_p = vp * hp * mpole_child[cp, mu1]
                        a_n = vn * hp * sz_sign[mu1] * mpole_child[cn, mu1]
                        w_eo1[mu1, 0, tp1] = a_p + a_n
                        w_eo1[mu1, 1, tp1] = a_p - a_n
                for r1a in tz_col.dom:
                    eo1 = sz_par[r1a]
                    for d10 in child_ids.dom[g]:
                        tmp1[r1a, d10] = 0.0
                    for j1a in tz_col.dom[r1a]:
                        col1a = tz_col[r1a, j1a]
                        val1a = let(tz_val[r1a, j1a])
                        for d1a in child_ids.dom[g]:
                            tmp1[r1a, d1a] += val1a * w_eo1[col1a, eo1, d1a]
                for r1b in c_col.dom:
                    for d11 in child_ids.dom[g]:
                        buf4[s1, r1b, d11] = 0.0
                    for j1b in c_col.dom[r1b]:
                        col1b = c_col[r1b, j1b]
                        val1b = let(c_val[r1b, j1b])
                        for d1b in child_ids.dom[g]:
                            buf4[s1, r1b, d1b] += val1b * tmp1[col1b, d1b]

            for s2 in buf2.dom:
                w_eo2 = scratch((max_sh, 2, tile_p), dtype=_T_out_e)
                tmp2 = scratch((max_sh, tile_p), dtype=_T_out_e)
                for mu2 in sz_sign.dom:
                    sgn2 = let(sz_sign[mu2])
                    for d2g in child_ids.dom[g]:
                        bp = buf4[s2, mu2, d2g]
                        bn = sgn2 * buf4[s2 + 2, mu2, d2g]
                        w_eo2[mu2, 0, d2g] = bp + bn
                        w_eo2[mu2, 1, d2g] = bp - bn
                for r2a in tz_col.dom:
                    eo2 = sz_par[r2a]
                    for d20 in child_ids.dom[g]:
                        tmp2[r2a, d20] = 0.0
                    for j2a in tz_col.dom[r2a]:
                        col2a = tz_col[r2a, j2a]
                        val2a = let(tz_val[r2a, j2a])
                        for d2a in child_ids.dom[g]:
                            tmp2[r2a, d2a] += val2a * w_eo2[col2a, eo2, d2a]
                for r2b in c_col.dom:
                    for d21 in child_ids.dom[g]:
                        buf2[s2, r2b, d21] = 0.0
                    for j2b in c_col.dom[r2b]:
                        col2b = c_col[r2b, j2b]
                        val2b = let(c_val[r2b, j2b])
                        for d2b in child_ids.dom[g]:
                            buf2[s2, r2b, d2b] += val2b * tmp2[col2b, d2b]

            w_eo3 = scratch((max_sh, 2, tile_p), dtype=_T_out_e)
            tmp3 = scratch((max_sh, tile_p), dtype=_T_out_e)
            for mu3 in sz_sign.dom:
                sgn3 = let(sz_sign[mu3])
                for d3g in child_ids.dom[g]:
                    xp = buf2[0, mu3, d3g]
                    xn = sgn3 * buf2[1, mu3, d3g]
                    w_eo3[mu3, 0, d3g] = xp + xn
                    w_eo3[mu3, 1, d3g] = xp - xn
            for r3a in tz_col.dom:
                eo3 = sz_par[r3a]
                for d30 in child_ids.dom[g]:
                    tmp3[r3a, d30] = 0.0
                for j3a in tz_col.dom[r3a]:
                    col3a = tz_col[r3a, j3a]
                    val3a = let(tz_val[r3a, j3a])
                    for d3a in child_ids.dom[g]:
                        tmp3[r3a, d3a] += val3a * w_eo3[col3a, eo3, d3a]
            for r3b in c_col.dom:
                for d31 in child_ids.dom[g]:
                    buf2[0, r3b, d31] = 0.0
                for j3b in c_col.dom[r3b]:
                    col3b = c_col[r3b, j3b]
                    val3b = let(c_val[r3b, j3b])
                    for d3b in child_ids.dom[g]:
                        buf2[0, r3b, d3b] += val3b * tmp3[col3b, d3b]
            for tp3 in dst_parent.dom[g]:
                dp = dst_parent[g, tp3]
                for r3o in mpole_parent.dom[dp]:
                    mpole_parent[dp, r3o] += buf2[0, r3o, tp3]


@kernel
def exp_rsr_cyclic_l2l_cpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_val_e],
    src_parent: Arr[Fin[_n_gp_e], Fin[tile_p], Fin[_n_par_box_e]],  # noqa: F821
    ct_col: Arr[Fin[_n_sh_e], _rsr_nnz_ct_e, Fin[max_sh]],  # noqa: F821
    ct_val: Arr[Fin[_n_sh_e], _rsr_nnz_ct_e, _T_mat_e],
    tz_ev_col: Arr[Fin[_n_sh_e], _rsr_nnz_tzev_e, Fin[max_sh]],  # noqa: F821
    tz_ev_val: Arr[Fin[_n_sh_e], _rsr_nnz_tzev_e, _T_mat_e],
    tz_od_col: Arr[Fin[_n_sh_e], _rsr_nnz_tzod_e, Fin[max_sh]],  # noqa: F821
    tz_od_val: Arr[Fin[_n_sh_e], _rsr_nnz_tzod_e, _T_mat_e],
    sz_sign: Arr[Fin[_n_sh_e], _T_mat_e],
    half_pow: Arr[Fin[_n_sh_e], _T_mat_e],
    grp_child_dst: Arr[Fin[_n_gp_e], _rsr_slot_e, Distinct[Fin[_n_ch_box_e]]],
    grp_child_oct: Arr[Fin[_n_gp_e], _rsr_slot_e, Fin[8]],
    grp_child_tp: Arr[Fin[_n_gp_e], _rsr_slot_e, Fin[tile_p]],  # noqa: F821
    loc_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_out_e],
    *,
    tile_p: Const[int] = 8,
    max_sh: Const[int] = _MAX_CYCLIC_SH,
):
    """Fused ``tile_p``-lockstep AVX-512 exact-transpose cyclic ``1 -> 8`` L2L."""
    for g in src_parent.dom:
        if _n_sh_e <= max_sh:
            buf2 = scratch((2, max_sh, tile_p), dtype=_T_out_e)
            buf4 = scratch((4, max_sh, tile_p), dtype=_T_out_e)
            out8 = scratch((8, max_sh, tile_p), dtype=_T_out_e)
            tmp1 = scratch((max_sh, tile_p), dtype=_T_out_e)
            q_eo1 = scratch((2, max_sh, tile_p), dtype=_T_out_e)

            for tp1 in src_parent.dom[g]:
                sp = src_parent[g, tp1]
                for mu1 in sz_sign.dom:
                    q_eo1[0, mu1, tp1] = loc_parent[sp, mu1]
            for r1a in ct_col.dom:
                for d10 in src_parent.dom[g]:
                    tmp1[r1a, d10] = 0.0
                for j1a in ct_col.dom[r1a]:
                    col1a = ct_col[r1a, j1a]
                    val1a = let(ct_val[r1a, j1a])
                    for d1a in src_parent.dom[g]:
                        tmp1[r1a, d1a] += val1a * q_eo1[0, col1a, d1a]
            for r1b in tz_ev_col.dom:
                for d11 in src_parent.dom[g]:
                    q_eo1[0, r1b, d11] = 0.0
                    q_eo1[1, r1b, d11] = 0.0
                for j1e in tz_ev_col.dom[r1b]:
                    ce1 = tz_ev_col[r1b, j1e]
                    ve1 = let(tz_ev_val[r1b, j1e])
                    for d1e in src_parent.dom[g]:
                        q_eo1[0, r1b, d1e] += ve1 * tmp1[ce1, d1e]
                for j1o in tz_od_col.dom[r1b]:
                    co1 = tz_od_col[r1b, j1o]
                    vo1 = let(tz_od_val[r1b, j1o])
                    for d1o in src_parent.dom[g]:
                        q_eo1[1, r1b, d1o] += vo1 * tmp1[co1, d1o]
                sgn1 = let(sz_sign[r1b])
                for d1bs in src_parent.dom[g]:
                    e1 = q_eo1[0, r1b, d1bs]
                    o1 = q_eo1[1, r1b, d1bs]
                    buf2[0, r1b, d1bs] = e1 + o1
                    buf2[1, r1b, d1bs] = sgn1 * (e1 - o1)

            for s2 in buf2.dom:
                tmp2 = scratch((max_sh, tile_p), dtype=_T_out_e)
                q_eo2 = scratch((2, max_sh, tile_p), dtype=_T_out_e)
                for r2a in ct_col.dom:
                    for d20 in src_parent.dom[g]:
                        tmp2[r2a, d20] = 0.0
                    for j2a in ct_col.dom[r2a]:
                        col2a = ct_col[r2a, j2a]
                        val2a = let(ct_val[r2a, j2a])
                        for d2a in src_parent.dom[g]:
                            tmp2[r2a, d2a] += val2a * buf2[s2, col2a, d2a]
                for r2b in tz_ev_col.dom:
                    for d21 in src_parent.dom[g]:
                        q_eo2[0, r2b, d21] = 0.0
                        q_eo2[1, r2b, d21] = 0.0
                    for j2e in tz_ev_col.dom[r2b]:
                        ce2 = tz_ev_col[r2b, j2e]
                        ve2 = let(tz_ev_val[r2b, j2e])
                        for d2e in src_parent.dom[g]:
                            q_eo2[0, r2b, d2e] += ve2 * tmp2[ce2, d2e]
                    for j2o in tz_od_col.dom[r2b]:
                        co2 = tz_od_col[r2b, j2o]
                        vo2 = let(tz_od_val[r2b, j2o])
                        for d2o in src_parent.dom[g]:
                            q_eo2[1, r2b, d2o] += vo2 * tmp2[co2, d2o]
                    sgn2 = let(sz_sign[r2b])
                    for d2bs in src_parent.dom[g]:
                        e2 = q_eo2[0, r2b, d2bs]
                        o2 = q_eo2[1, r2b, d2bs]
                        buf4[s2, r2b, d2bs] = e2 + o2
                        buf4[s2 + 2, r2b, d2bs] = sgn2 * (e2 - o2)

            for s3 in buf4.dom:
                tmp3 = scratch((max_sh, tile_p), dtype=_T_out_e)
                q_eo3 = scratch((2, max_sh, tile_p), dtype=_T_out_e)
                for r3a in ct_col.dom:
                    for d30 in src_parent.dom[g]:
                        tmp3[r3a, d30] = 0.0
                    for j3a in ct_col.dom[r3a]:
                        col3a = ct_col[r3a, j3a]
                        val3a = let(ct_val[r3a, j3a])
                        for d3a in src_parent.dom[g]:
                            tmp3[r3a, d3a] += val3a * buf4[s3, col3a, d3a]
                for r3b in tz_ev_col.dom:
                    for d31 in src_parent.dom[g]:
                        q_eo3[0, r3b, d31] = 0.0
                        q_eo3[1, r3b, d31] = 0.0
                    for j3e in tz_ev_col.dom[r3b]:
                        ce3 = tz_ev_col[r3b, j3e]
                        ve3 = let(tz_ev_val[r3b, j3e])
                        for d3e in src_parent.dom[g]:
                            q_eo3[0, r3b, d3e] += ve3 * tmp3[ce3, d3e]
                    for j3o in tz_od_col.dom[r3b]:
                        co3 = tz_od_col[r3b, j3o]
                        vo3 = let(tz_od_val[r3b, j3o])
                        for d3o in src_parent.dom[g]:
                            q_eo3[1, r3b, d3o] += vo3 * tmp3[co3, d3o]
                    hp3 = let(half_pow[r3b])
                    hp_s3 = let(hp3 * sz_sign[r3b])
                    for d3bs in src_parent.dom[g]:
                        e3 = q_eo3[0, r3b, d3bs]
                        o3 = q_eo3[1, r3b, d3bs]
                        out8[s3, r3b, d3bs] = hp3 * (e3 + o3)
                        out8[s3 + 4, r3b, d3bs] = hp_s3 * (e3 - o3)
            for ic in grp_child_dst.dom[g]:
                dst = grp_child_dst[g, ic]
                oc = grp_child_oct[g, ic]
                tp = grp_child_tp[g, ic]
                for mu_c in loc_child.dom[dst]:
                    loc_child[dst, mu_c] += out8[oc, mu_c, tp]


@kernel
def exp_rsr_cyclic_m2m_gpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_val_e],
    child_ids: Arr[Fin[_n_par_e], Fin[8], Fin[_n_ch_box_e]],
    child_valid: Arr[Fin[_n_par_e], Fin[8], _T_mat_e],
    sh_of_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], Fin[_n_sh_e]],
    mask_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    sz_sign_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    half_pow_n: Arr[Fin[_n_deg_e], _T_mat_e],
    tz_ev: Arr[Fin[_n_deg_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    tz_od: Arr[Fin[_n_deg_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    c_mat: Arr[Fin[_n_ch_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    mpole_parent_2d: Arr[Fin[_n_par_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_out_e],
):
    """Workgroup ``__local`` fused GPU cyclic ``8 -> 4 -> 2 -> 1`` M2M."""
    ping = scratch(
        (child_ids.dom, Fin[3], Fin[4], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    pong = scratch(
        (child_ids.dom, Fin[2], Fin[4], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    for p in child_ids.dom:
        for s1a in ping.dom[p, 0]:
            cp = child_ids[p, s1a]
            vp = let(child_valid[p, s1a])
            cn = child_ids[p, s1a + 4]
            vn = let(child_valid[p, s1a + 4])
            for n1a in sz_sign_nch.dom:
                for c1a in sz_sign_nch.dom[n1a]:
                    ping[p, 0, s1a, n1a, c1a] = reduce_sum(
                        (
                            tz_ev[nc1, n1a, c1a]
                            * (
                                vp
                                * half_pow_n[nc1]
                                * mask_nch[nc1, c1a]
                                * mpole_child[cp, sh_of_nch[nc1, c1a]]
                                + vn
                                * half_pow_n[nc1]
                                * mask_nch[nc1, c1a]
                                * sz_sign_nch[nc1, c1a]
                                * mpole_child[cn, sh_of_nch[nc1, c1a]]
                            )
                            + tz_od[nc1, n1a, c1a]
                            * (
                                vp
                                * half_pow_n[nc1]
                                * mask_nch[nc1, c1a]
                                * mpole_child[cp, sh_of_nch[nc1, c1a]]
                                - vn
                                * half_pow_n[nc1]
                                * mask_nch[nc1, c1a]
                                * sz_sign_nch[nc1, c1a]
                                * mpole_child[cn, sh_of_nch[nc1, c1a]]
                            )
                        )
                        for nc1 in tz_ev.dom
                    )
        for s1b in pong.dom[p, 0]:
            for n1b in sz_sign_nch.dom:
                for c1b in sz_sign_nch.dom[n1b]:
                    pong[p, 0, s1b, n1b, c1b] = reduce_sum(
                        c_mat[ci1, n1b, c1b] * ping[p, 0, s1b, n1b, ci1]
                        for ci1 in c_mat.dom
                    )
        for s2a in pong.dom[p]:
            for n2a in sz_sign_nch.dom:
                for c2a in sz_sign_nch.dom[n2a]:
                    ping[p, 1, s2a, n2a, c2a] = reduce_sum(
                        (
                            tz_ev[nc2, n2a, c2a]
                            * (
                                pong[p, 0, s2a, nc2, c2a]
                                + sz_sign_nch[nc2, c2a]
                                * pong[p, 0, s2a + 2, nc2, c2a]
                            )
                            + tz_od[nc2, n2a, c2a]
                            * (
                                pong[p, 0, s2a, nc2, c2a]
                                - sz_sign_nch[nc2, c2a]
                                * pong[p, 0, s2a + 2, nc2, c2a]
                            )
                        )
                        for nc2 in tz_ev.dom
                    )
        for s2b in pong.dom[p]:
            for n2b in sz_sign_nch.dom:
                for c2b in sz_sign_nch.dom[n2b]:
                    pong[p, 1, s2b, n2b, c2b] = reduce_sum(
                        c_mat[ci2, n2b, c2b] * ping[p, 1, s2b, n2b, ci2]
                        for ci2 in c_mat.dom
                    )
        for n3a in sz_sign_nch.dom:
            for c3a in sz_sign_nch.dom[n3a]:
                ping[p, 2, 0, n3a, c3a] = reduce_sum(
                    (
                        tz_ev[nc3, n3a, c3a]
                        * (
                            pong[p, 1, 0, nc3, c3a]
                            + sz_sign_nch[nc3, c3a] * pong[p, 1, 1, nc3, c3a]
                        )
                        + tz_od[nc3, n3a, c3a]
                        * (
                            pong[p, 1, 0, nc3, c3a]
                            - sz_sign_nch[nc3, c3a] * pong[p, 1, 1, nc3, c3a]
                        )
                    )
                    for nc3 in tz_ev.dom
                )
        for n3b in sz_sign_nch.dom:
            for c3b in sz_sign_nch.dom[n3b]:
                mpole_parent_2d[p, n3b, c3b] = reduce_sum(
                    c_mat[ci3, n3b, c3b] * ping[p, 2, 0, n3b, ci3]
                    for ci3 in c_mat.dom
                )


@kernel
def exp_rsr_cyclic_m2m_unpack_gpu_kernel(
    mpole_parent_2d: Arr[Fin[_n_par_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_val_e],
    deg_of_sh: Arr[Fin[_n_sh_e], Fin[_n_deg_e]],
    ch_of_sh: Arr[Fin[_n_sh_e], Fin[_n_ch_e]],
    dst_parent: Arr[Fin[_n_par_e], Distinct[Fin[_n_par_box_e]]],
    mpole_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_out_e],
):
    """Coalesced unpack from ``(n_deg, n_ch)`` into ``mpole_parent``."""
    for p in dst_parent.dom:
        dp = dst_parent[p]
        for mu in mpole_parent.dom[dp]:
            mpole_parent[dp, mu] += mpole_parent_2d[p, deg_of_sh[mu], ch_of_sh[mu]]


@kernel
def exp_rsr_cyclic_l2l_gpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_val_e],
    src_parent: Arr[Fin[_n_par_e], Fin[_n_par_box_e]],
    sh_of_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], Fin[_n_sh_e]],
    mask_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    sz_sign_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    half_pow_n: Arr[Fin[_n_deg_e], _T_mat_e],
    ct_mat: Arr[Fin[_n_ch_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    tz_l2l_ev: Arr[Fin[_n_deg_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    tz_l2l_od: Arr[Fin[_n_deg_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    loc_child_oct_2d: Arr[
        Fin[_n_par_e], Fin[8], Fin[_n_deg_e], Fin[_n_ch_e], _T_out_e
    ],
):
    """Workgroup ``__local`` fused GPU exact-transpose cyclic ``1 -> 8`` L2L."""
    ping_p = scratch(
        (src_parent.dom, Fin[3], Fin[2], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    ping_n = scratch(
        (src_parent.dom, Fin[2], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    pong_p = scratch(
        (src_parent.dom, Fin[2], Fin[2], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    pong_n = scratch(
        (src_parent.dom, Fin[2], Fin[2], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    for p in src_parent.dom:
        sp = src_parent[p]
        for n1a in sz_sign_nch.dom:
            for c1a in sz_sign_nch.dom[n1a]:
                ping_p[p, 0, 0, n1a, c1a] = reduce_sum(
                    ct_mat[ci1, n1a, c1a]
                    * mask_nch[n1a, ci1]
                    * loc_parent[sp, sh_of_nch[n1a, ci1]]
                    for ci1 in ct_mat.dom
                )
        for n1b in sz_sign_nch.dom:
            for c1b in sz_sign_nch.dom[n1b]:
                qe1 = let(
                    reduce_sum(
                        tz_l2l_ev[np1, n1b, c1b] * ping_p[p, 0, 0, np1, c1b]
                        for np1 in tz_l2l_ev.dom
                    )
                )
                qo1 = let(
                    reduce_sum(
                        tz_l2l_od[np1o, n1b, c1b] * ping_p[p, 0, 0, np1o, c1b]
                        for np1o in tz_l2l_od.dom
                    )
                )
                pong_p[p, 0, 0, n1b, c1b] = qe1 + qo1
                pong_n[p, 0, 0, n1b, c1b] = sz_sign_nch[n1b, c1b] * (qe1 - qo1)
        for s2a in ping_p.dom[p, 1]:
            for n2a in sz_sign_nch.dom:
                for c2a in sz_sign_nch.dom[n2a]:
                    ping_p[p, 1, s2a, n2a, c2a] = reduce_sum(
                        ct_mat[ci2, n2a, c2a]
                        * where(
                            s2a == 0,
                            pong_p[p, 0, 0, n2a, ci2],
                            pong_n[p, 0, 0, n2a, ci2],
                        )
                        for ci2 in ct_mat.dom
                    )
        for s2b in ping_p.dom[p, 1]:
            for n2b in sz_sign_nch.dom:
                for c2b in sz_sign_nch.dom[n2b]:
                    qe2 = let(
                        reduce_sum(
                            tz_l2l_ev[np2, n2b, c2b] * ping_p[p, 1, s2b, np2, c2b]
                            for np2 in tz_l2l_ev.dom
                        )
                    )
                    qo2 = let(
                        reduce_sum(
                            tz_l2l_od[np2o, n2b, c2b] * ping_p[p, 1, s2b, np2o, c2b]
                            for np2o in tz_l2l_od.dom
                        )
                    )
                    pong_p[p, 1, s2b, n2b, c2b] = qe2 + qo2
                    pong_n[p, 1, s2b, n2b, c2b] = sz_sign_nch[n2b, c2b] * (qe2 - qo2)
        for s3a in ping_p.dom[p, 2]:
            for n3a in sz_sign_nch.dom:
                for c3a in sz_sign_nch.dom[n3a]:
                    ping_p[p, 2, s3a, n3a, c3a] = reduce_sum(
                        ct_mat[ci3, n3a, c3a] * pong_p[p, 1, s3a, n3a, ci3]
                        for ci3 in ct_mat.dom
                    )
                    ping_n[p, s3a, n3a, c3a] = reduce_sum(
                        ct_mat[ci3n, n3a, c3a] * pong_n[p, 1, s3a, n3a, ci3n]
                        for ci3n in ct_mat.dom
                    )
        for s3b in ping_p.dom[p, 2]:
            for n3b in sz_sign_nch.dom:
                hp3 = let(half_pow_n[n3b])
                for c3b in sz_sign_nch.dom[n3b]:
                    qe3p = let(
                        reduce_sum(
                            tz_l2l_ev[np3, n3b, c3b] * ping_p[p, 2, s3b, np3, c3b]
                            for np3 in tz_l2l_ev.dom
                        )
                    )
                    qo3p = let(
                        reduce_sum(
                            tz_l2l_od[np3o, n3b, c3b] * ping_p[p, 2, s3b, np3o, c3b]
                            for np3o in tz_l2l_od.dom
                        )
                    )
                    qe3n = let(
                        reduce_sum(
                            tz_l2l_ev[np3n, n3b, c3b] * ping_n[p, s3b, np3n, c3b]
                            for np3n in tz_l2l_ev.dom
                        )
                    )
                    qo3n = let(
                        reduce_sum(
                            tz_l2l_od[np3no, n3b, c3b] * ping_n[p, s3b, np3no, c3b]
                            for np3no in tz_l2l_od.dom
                        )
                    )
                    sgn3 = let(sz_sign_nch[n3b, c3b])
                    loc_child_oct_2d[p, s3b, n3b, c3b] = hp3 * (qe3p + qo3p)
                    loc_child_oct_2d[p, s3b + 4, n3b, c3b] = (
                        hp3 * sgn3 * (qe3p - qo3p)
                    )
                    loc_child_oct_2d[p, s3b + 2, n3b, c3b] = hp3 * (qe3n + qo3n)
                    loc_child_oct_2d[p, s3b + 6, n3b, c3b] = (
                        hp3 * sgn3 * (qe3n - qo3n)
                    )


@kernel
def exp_rsr_cyclic_l2l_scatter_gpu_kernel(
    loc_child_oct_2d: Arr[
        Fin[_n_par_e], Fin[8], Fin[_n_deg_e], Fin[_n_ch_e], _T_val_e
    ],
    deg_of_sh: Arr[Fin[_n_sh_e], Fin[_n_deg_e]],
    ch_of_sh: Arr[Fin[_n_sh_e], Fin[_n_ch_e]],
    child_parent_idx: Arr[Fin[_n_act_ch_e], Fin[_n_par_e]],
    child_oct: Arr[Fin[_n_act_ch_e], Fin[8]],
    child_dst: Arr[Fin[_n_act_ch_e], Distinct[Fin[_n_ch_box_e]]],
    loc_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_out_e],
):
    """Coalesced active-child unpack from ``(8, n_deg, n_ch)`` into ``loc_child``."""
    for i in child_dst.dom:
        p = child_parent_idx[i]
        oc = child_oct[i]
        dst = child_dst[i]
        for mu in loc_child.dom[dst]:
            loc_child[dst, mu] += loc_child_oct_2d[
                p, oc, deg_of_sh[mu], ch_of_sh[mu]
            ]


@lru_cache(maxsize=32)
def exp_rsr_cyclic_m2m_gpu_schedule(
    n_deg_cap: int = 19,
    n_ch_cap: int = 37,
    wg_ch: int = 32,
    wg_deg: int = 16,
    dtype: Any = np.float64,
) -> Schedule:
    """Build a checked OpenCL/CUDA workgroup ``__local`` schedule for cyclic M2M."""
    dt = np.dtype(dtype)
    k = exp_rsr_cyclic_m2m_gpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    wc, wd = int(wg_ch), int(wg_deg)
    return (
        Schedule(k, target="opencl")
        .assume(k.n_deg_e <= int(n_deg_cap))
        .assume(k.n_ch_e <= int(n_ch_cap))
        .contract(k.ping, lambda p, st, s, n, c: (s, n, c), memory="local")
        .contract(k.pong, lambda p, st, s, n, c: (s, n, c), memory="local")
        .on_groups(k.p)
        .split(k.c1a, wc)
        .split(k.c1b, wc)
        .split(k.c2a, wc)
        .split(k.c2b, wc)
        .split(k.c3a, wc)
        .split(k.c3b, wc)
        .split(k.n1a, wd)
        .split(k.n1b, wd)
        .split(k.n2a, wd)
        .split(k.n2b, wd)
        .split(k.n3a, wd)
        .split(k.n3b, wd)
        .on_items(
            k.c1a.inner,
            k.c1b.inner,
            k.c2a.inner,
            k.c2b.inner,
            k.c3a.inner,
            k.c3b.inner,
            axis=0,
        )
        .on_items(
            k.n1a.inner,
            k.n1b.inner,
            k.n2a.inner,
            k.n2b.inner,
            k.n3a.inner,
            k.n3b.inner,
            axis=1,
        )
    )


@lru_cache(maxsize=16)
def exp_rsr_cyclic_m2m_unpack_gpu_schedule(
    wg_size: int = 64, dtype: Any = np.float64
) -> Schedule:
    """Coalesced GPU schedule unpacking 2D M2M output into ``mpole_parent``."""
    dt = np.dtype(dtype)
    k = exp_rsr_cyclic_m2m_unpack_gpu_kernel.specialize(T_val_e=dt, T_out_e=dt)
    return (
        Schedule(k, target="opencl")
        .on_groups(k.p)
        .split(k.mu, int(wg_size))
        .on_items(k.mu.inner, axis=0)
    )


@lru_cache(maxsize=32)
def exp_rsr_cyclic_l2l_gpu_schedule(
    n_deg_cap: int = 19,
    n_ch_cap: int = 37,
    wg_ch: int = 32,
    wg_deg: int = 16,
    dtype: Any = np.float64,
) -> Schedule:
    """Build a checked OpenCL/CUDA workgroup ``__local`` schedule for cyclic L2L."""
    dt = np.dtype(dtype)
    k = exp_rsr_cyclic_l2l_gpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    wc, wd = int(wg_ch), int(wg_deg)
    return (
        Schedule(k, target="opencl")
        .assume(k.n_deg_e <= int(n_deg_cap))
        .assume(k.n_ch_e <= int(n_ch_cap))
        .contract(k.ping_p, lambda p, st, s, n, c: (s, n, c), memory="local")
        .contract(k.ping_n, lambda p, s, n, c: (s, n, c), memory="local")
        .contract(k.pong_p, lambda p, st, s, n, c: (s, n, c), memory="local")
        .contract(k.pong_n, lambda p, st, s, n, c: (s, n, c), memory="local")
        .on_groups(k.p)
        .split(k.c1a, wc)
        .split(k.c1b, wc)
        .split(k.c2a, wc)
        .split(k.c2b, wc)
        .split(k.c3a, wc)
        .split(k.c3b, wc)
        .split(k.n1a, wd)
        .split(k.n1b, wd)
        .split(k.n2a, wd)
        .split(k.n2b, wd)
        .split(k.n3a, wd)
        .split(k.n3b, wd)
        .on_items(
            k.c1a.inner,
            k.c1b.inner,
            k.c2a.inner,
            k.c2b.inner,
            k.c3a.inner,
            k.c3b.inner,
            axis=0,
        )
        .on_items(
            k.n1a.inner,
            k.n1b.inner,
            k.n2a.inner,
            k.n2b.inner,
            k.n3a.inner,
            k.n3b.inner,
            axis=1,
        )
    )


@lru_cache(maxsize=16)
def exp_rsr_cyclic_l2l_scatter_gpu_schedule(
    wg_size: int = 64, dtype: Any = np.float64
) -> Schedule:
    """Coalesced OpenCL/CUDA schedule scattering 2D L2L output to active children."""
    dt = np.dtype(dtype)
    k = exp_rsr_cyclic_l2l_scatter_gpu_kernel.specialize(T_val_e=dt, T_out_e=dt)
    return (
        Schedule(k, target="opencl")
        .on_groups(k.i)
        .split(k.mu, int(wg_size))
        .on_items(k.mu.inner, axis=0)
    )


def all_exp_rsr_gpu_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every GPU OpenCL/CUDA shared-memory RSR ``Schedule``."""
    dt = np.dtype(dtype)
    return (
        exp_rsr_cyclic_m2m_gpu_schedule(19, 37, 32, 16, dt),
        exp_rsr_cyclic_m2m_unpack_gpu_schedule(64, dt),
        exp_rsr_cyclic_l2l_gpu_schedule(19, 37, 32, 16, dt),
        exp_rsr_cyclic_l2l_scatter_gpu_schedule(64, dt),
    )
