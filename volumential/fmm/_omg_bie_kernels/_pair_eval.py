# SPDX-License-Identifier: MIT
"""Checked Loopty ``v0.20.0`` quadrature pair-evaluation and List-2 kernels.

Replaces raw C99 implementations of:

- ``mg_eval_tri_near_pairs_f64``
- ``mg_eval_maue_pairs_f64``
- ``mg_eval_vec_tri_near_pairs_f64``
- ``mg_eval_vec_leaf_pairs_f64``
- ``mg_eval_list2_scalar_f64``
- ``mg_eval_list2_vec_f64``

with checked ``@kernel(non_polyhedral=True)`` LIR kernels using
:func:`loopty.local_scratch`, short-circuit ``continue`` guards, and
``schedule_dynamic(..., policy="guided")``.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import (
    Arr,
    Fin,
    Int,
    Real,
    dims,
    kernel,
    local_scratch,
)


(
    _n_pairs_d,
    _n_tri_t_d,
    _n_tri_s_d,
    _n_q_d,
    _n_hi_d,
    _n_loc_d,
    _n_qt_d,
    _n_qs_d,
    _n_leaves_d,
    _n_nodes_d,
    _n_r1_d,
    _n_out_d,
    _n_box_d,
    _r_pad_d,
    _s_pad_d,
    _dim_d,
    _r_vec_d,
    _r_sc_d,
    _n_ws_ksl_d,
    _n_ws_dlf_d,
    _n_ws_tr_d,
    _n_ws_vec_d,
    _n_ws_gdl_d,
    _n_r1c_d,
    _n_m_dip_d,
    _n_m_curl_d,
    _n_m_vmt_d,
    _n_m_vms_d,
    _n_r1v_d,
    _n_rev_d,
) = dims(
    "n_pairs_d n_tri_t_d n_tri_s_d n_q_d n_hi_d n_loc_d n_qt_d n_qs_d "
    "n_leaves_d n_nodes_d n_r1_d n_out_d n_box_d r_pad_d s_pad_d dim_d "
    "r_vec_d r_sc_d n_ws_ksl_d n_ws_dlf_d n_ws_tr_d n_ws_vec_d n_ws_gdl_d "
    "n_r1c_d n_m_dip_d n_m_curl_d n_m_vmt_d n_m_vms_d n_r1v_d n_rev_d"
)


@kernel(non_polyhedral=True)
def mg_eval_tri_near_pairs_lir_kernel(
    family_code: Int,  # pyright: ignore
    param: Real,  # pyright: ignore
    beta: Real,  # pyright: ignore
    gamma: Real,  # pyright: ignore
    pair_t: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    pair_s: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    tgt_xyz: Arr[Fin[_n_tri_t_d], Fin[_n_q_d], Fin[3], Real],  # pyright: ignore
    hi_xyz: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Fin[3], Real],  # pyright: ignore
    hi_nrm: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Fin[3], Real],  # pyright: ignore
    hi_wts: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Real],  # pyright: ignore
    l_hi: Arr[Fin[_n_hi_d], Fin[_n_q_d], Real],  # pyright: ignore
    out_blocks: Arr[Fin[_n_pairs_d], Fin[_n_q_d], Fin[_n_q_d], Real],  # pyright: ignore
) -> None:
    """Evaluate scalar Laplace/Yukawa near-singular triangle quadrature blocks."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    for p in Fin[_n_pairs_d]:
        ti = pair_t[p]
        tj = pair_s[p]
        for a in Fin[_n_q_d]:
            for b in Fin[_n_q_d]:
                out_blocks[p, a, b] = 0.0
        for a in Fin[_n_q_d]:
            ax = tgt_xyz[ti, a, 0]
            ay = tgt_xyz[ti, a, 1]
            az = tgt_xyz[ti, a, 2]
            for h in Fin[_n_hi_d]:
                dx = ax - hi_xyz[tj, h, 0]
                dy = ay - hi_xyz[tj, h, 1]
                dz = az - hi_xyz[tj, h, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= 1e-28:
                    continue
                r = math.sqrt(r2)
                inv_4pi_r = inv_4pi / r
                val = 0.0
                if family_code == 0:
                    if gamma != 0.0:
                        val += gamma * inv_4pi_r
                    if beta != 0.0:
                        dot_n = (
                            dx * hi_nrm[tj, h, 0]
                            + dy * hi_nrm[tj, h, 1]
                            + dz * hi_nrm[tj, h, 2]
                        )
                        val += beta * (inv_4pi_r / r2) * dot_n
                elif family_code == 1:
                    kr = param * r
                    e = math.exp(-kr)
                    if gamma != 0.0:
                        val += gamma * inv_4pi_r * e
                    if beta != 0.0:
                        dot_n = (
                            dx * hi_nrm[tj, h, 0]
                            + dy * hi_nrm[tj, h, 1]
                            + dz * hi_nrm[tj, h, 2]
                        )
                        val += beta * (inv_4pi_r / r2) * (1.0 + kr) * e * dot_n
                kv = val * hi_wts[tj, h]
                for b in Fin[_n_q_d]:
                    out_blocks[p, a, b] += kv * l_hi[h, b]


@kernel(non_polyhedral=True)
def mg_eval_maue_pairs_lir_kernel(
    pair_t: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    pair_s: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    t_xyz: Arr[Fin[_n_tri_t_d], Fin[_n_qt_d], Fin[3], Real],  # pyright: ignore
    t_curl: Arr[Fin[_n_tri_t_d], Fin[_n_qt_d], Fin[_n_loc_d], Fin[3], Real],  # pyright: ignore
    s_xyz: Arr[Fin[_n_tri_s_d], Fin[_n_qs_d], Fin[3], Real],  # pyright: ignore
    s_curl: Arr[Fin[_n_tri_s_d], Fin[_n_qs_d], Fin[_n_loc_d], Fin[3], Real],  # pyright: ignore
    out_blocks: Arr[Fin[_n_pairs_d], Fin[_n_loc_d], Fin[_n_loc_d], Real],  # pyright: ignore
) -> None:
    """Evaluate hypersingular Maue curl-curl triangle pair blocks."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    for p in Fin[_n_pairs_d]:
        ti = pair_t[p]
        tj = pair_s[p]
        for a in Fin[_n_loc_d]:
            for b in Fin[_n_loc_d]:
                out_blocks[p, a, b] = 0.0
        for iq in Fin[_n_qt_d]:
            ax = t_xyz[ti, iq, 0]
            ay = t_xyz[ti, iq, 1]
            az = t_xyz[ti, iq, 2]
            for jq in Fin[_n_qs_d]:
                dx = ax - s_xyz[tj, jq, 0]
                dy = ay - s_xyz[tj, jq, 1]
                dz = az - s_xyz[tj, jq, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= 1e-28:
                    continue
                g = inv_4pi / math.sqrt(r2)
                for a in Fin[_n_loc_d]:
                    cx0 = t_curl[ti, iq, a, 0] * g
                    cy0 = t_curl[ti, iq, a, 1] * g
                    cz0 = t_curl[ti, iq, a, 2] * g
                    for b in Fin[_n_loc_d]:
                        out_blocks[p, a, b] += (
                            cx0 * s_curl[tj, jq, b, 0]
                            + cy0 * s_curl[tj, jq, b, 1]
                            + cz0 * s_curl[tj, jq, b, 2]
                        )


@kernel(non_polyhedral=True)
def mg_eval_vec_tri_near_pairs_lir_kernel(
    vec_family: Int,  # pyright: ignore
    mu: Real,  # pyright: ignore
    nu: Real,  # pyright: ignore
    beta: Real,  # pyright: ignore
    gamma: Real,  # pyright: ignore
    pair_t: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    pair_s: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    tgt_xyz: Arr[Fin[_n_tri_t_d], Fin[_n_q_d], Fin[3], Real],  # pyright: ignore
    hi_xyz: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Fin[3], Real],  # pyright: ignore
    hi_nrm: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Fin[3], Real],  # pyright: ignore
    hi_wts: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Real],  # pyright: ignore
    l_hi: Arr[Fin[_n_hi_d], Fin[_n_q_d], Real],  # pyright: ignore
    out_blocks: Arr[Fin[_n_pairs_d], Fin[_n_q_d], Fin[3], Fin[_n_q_d], Fin[3], Real],  # pyright: ignore
) -> None:
    """Evaluate 3D Stokes/Navier vector triangle near-singular blocks."""
    pi = 3.14159265358979323846
    om = 1.0 - nu
    om2 = 1.0 - 2.0 * nu
    c_sl_stokes = gamma / (8.0 * pi * mu)
    c_dl_stokes_base = beta * (3.0 / (4.0 * pi))
    c_sl_nav = gamma / (16.0 * pi * mu * om)
    kap_nav = 3.0 - 4.0 * nu
    c_dl_nav = beta / (8.0 * pi * om)
    for p in Fin[_n_pairs_d]:
        k9 = local_scratch((9,), float)
        rv = local_scratch((3,), float)
        nv = local_scratch((3,), float)
        ti = pair_t[p]
        tj = pair_s[p]
        for a in Fin[_n_q_d]:
            for ci in range(3):
                for b in Fin[_n_q_d]:
                    for cj in range(3):
                        out_blocks[p, a, ci, b, cj] = 0.0
        for a in Fin[_n_q_d]:
            ax = tgt_xyz[ti, a, 0]
            ay = tgt_xyz[ti, a, 1]
            az = tgt_xyz[ti, a, 2]
            for h in Fin[_n_hi_d]:
                dx = ax - hi_xyz[tj, h, 0]
                dy = ay - hi_xyz[tj, h, 1]
                dz = az - hi_xyz[tj, h, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= 1e-28:
                    continue
                r = math.sqrt(r2)
                ir = 1.0 / r
                ir3 = ir / r2
                ir5 = ir3 / r2
                rv[0] = dx
                rv[1] = dy
                rv[2] = dz
                nsx = hi_nrm[tj, h, 0]
                nsy = hi_nrm[tj, h, 1]
                nsz = hi_nrm[tj, h, 2]
                nv[0] = nsx
                nv[1] = nsy
                nv[2] = nsz
                for k in range(9):
                    k9[k] = 0.0
                if vec_family == 0:
                    if gamma != 0.0:
                        for ci in range(3):
                            for cj in range(3):
                                v = rv[ci] * rv[cj] * ir3
                                if ci == cj:
                                    v += ir
                                k9[3 * ci + cj] += c_sl_stokes * v
                    if beta != 0.0:
                        rdn = dx * nsx + dy * nsy + dz * nsz
                        c_dl = c_dl_stokes_base * rdn * ir5
                        for ci in range(3):
                            for cj in range(3):
                                k9[3 * ci + cj] += c_dl * rv[ci] * rv[cj]
                else:
                    if gamma != 0.0:
                        for ci in range(3):
                            for cj in range(3):
                                v = rv[ci] * rv[cj] * ir3
                                if ci == cj:
                                    v += kap_nav * ir
                                k9[3 * ci + cj] += c_sl_nav * v
                    if beta != 0.0:
                        rdn = dx * nsx + dy * nsy + dz * nsz
                        c_d1 = c_dl_nav * om2 * rdn * ir3
                        c_d3 = c_dl_nav * 3.0 * rdn * ir5
                        c_as = c_dl_nav * om2 * ir3
                        for ci in range(3):
                            for cj in range(3):
                                v = c_d3 * rv[ci] * rv[cj] + c_as * (
                                    nv[ci] * rv[cj] - rv[ci] * nv[cj]
                                )
                                if ci == cj:
                                    v += c_d1
                                k9[3 * ci + cj] += v
                wv = hi_wts[tj, h]
                for ci in range(3):
                    k0 = k9[3 * ci + 0] * wv
                    k1 = k9[3 * ci + 1] * wv
                    k2 = k9[3 * ci + 2] * wv
                    for b in Fin[_n_q_d]:
                        lb = l_hi[h, b]
                        out_blocks[p, a, ci, b, 0] += k0 * lb
                        out_blocks[p, a, ci, b, 1] += k1 * lb
                        out_blocks[p, a, ci, b, 2] += k2 * lb


@kernel(non_polyhedral=True)
def mg_eval_vec_leaf_pairs_lir_kernel(
    vec_family: Int,  # pyright: ignore
    mu: Real,  # pyright: ignore
    nu: Real,  # pyright: ignore
    beta: Real,  # pyright: ignore
    gamma: Real,  # pyright: ignore
    use_weight_scaling: Int,  # pyright: ignore
    r1_n_comp: Int,  # pyright: ignore
    r1_alpha: Real,  # pyright: ignore
    pair_tgt: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    pair_src: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    xyz_p: Arr[Fin[_n_nodes_d], Fin[3], Real],  # pyright: ignore
    nrm_p: Arr[Fin[_n_nodes_d], Fin[3], Real],  # pyright: ignore
    w_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    sw_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    isw_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    r1_vecs_p: Arr[Fin[_n_r1_d], Real],  # pyright: ignore
    n_fine_dofs: Int,  # pyright: ignore
    out_offsets: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    out_flat: Arr[Fin[_n_out_d], Real],  # pyright: ignore
) -> None:
    """Evaluate 3D Stokes/Navier vector leaf-pair blocks into ragged ``out_flat``."""
    pi = 3.14159265358979323846
    om = 1.0 - nu
    om2 = 1.0 - 2.0 * nu
    c_sl_stokes = gamma / (8.0 * pi * mu)
    c_dl_stokes_base = beta * (3.0 / (4.0 * pi))
    c_sl_nav = gamma / (16.0 * pi * mu * om)
    kap_nav = 3.0 - 4.0 * nu
    c_dl_nav = beta / (8.0 * pi * om)
    for kp in Fin[_n_pairs_d]:
        k9 = local_scratch((9,), float)
        rv = local_scratch((3,), float)
        nv = local_scratch((3,), float)
        bt = pair_tgt[kp]
        bs = pair_src[kp]
        s0_t = leaf_starts[bt]
        s1_t = leaf_ends[bt]
        s0_s = leaf_starts[bs]
        s1_s = leaf_ends[bs]
        nt = s1_t - s0_t
        ns = s1_s - s0_s
        nt3 = 3 * nt
        ns3 = 3 * ns
        mat_off = out_offsets[kp]
        for i in range(nt):
            gi = s0_t + i
            ax = xyz_p[gi, 0]
            ay = xyz_p[gi, 1]
            az = xyz_p[gi, 2]
            swt = sw_p[gi] if use_weight_scaling != 0 else 1.0
            r0_off = mat_off + (3 * i + 0) * ns3
            r1_off = mat_off + (3 * i + 1) * ns3
            r2_off = mat_off + (3 * i + 2) * ns3
            for j in range(ns):
                gj = s0_s + j
                dx = ax - xyz_p[gj, 0]
                dy = ay - xyz_p[gj, 1]
                dz = az - xyz_p[gj, 2]
                r2 = dx * dx + dy * dy + dz * dz
                for q in range(9):
                    k9[q] = 0.0
                if r2 > 1e-28:
                    r = math.sqrt(r2)
                    ir = 1.0 / r
                    ir3 = ir / r2
                    ir5 = ir3 / r2
                    rv[0] = dx
                    rv[1] = dy
                    rv[2] = dz
                    nsx = nrm_p[gj, 0]
                    nsy = nrm_p[gj, 1]
                    nsz = nrm_p[gj, 2]
                    nv[0] = nsx
                    nv[1] = nsy
                    nv[2] = nsz
                    if vec_family == 0:
                        if gamma != 0.0:
                            for ci in range(3):
                                for cj in range(3):
                                    v = rv[ci] * rv[cj] * ir3
                                    if ci == cj:
                                        v += ir
                                    k9[3 * ci + cj] += c_sl_stokes * v
                        if beta != 0.0:
                            rdn = dx * nsx + dy * nsy + dz * nsz
                            c_dl = c_dl_stokes_base * rdn * ir5
                            for ci in range(3):
                                for cj in range(3):
                                    k9[3 * ci + cj] += c_dl * rv[ci] * rv[cj]
                    else:
                        if gamma != 0.0:
                            for ci in range(3):
                                for cj in range(3):
                                    v = rv[ci] * rv[cj] * ir3
                                    if ci == cj:
                                        v += kap_nav * ir
                                    k9[3 * ci + cj] += c_sl_nav * v
                        if beta != 0.0:
                            rdn = dx * nsx + dy * nsy + dz * nsz
                            c_d1 = c_dl_nav * om2 * rdn * ir3
                            c_d3 = c_dl_nav * 3.0 * rdn * ir5
                            c_as = c_dl_nav * om2 * ir3
                            for ci in range(3):
                                for cj in range(3):
                                    v = c_d3 * rv[ci] * rv[cj] + c_as * (
                                        nv[ci] * rv[cj] - rv[ci] * nv[cj]
                                    )
                                    if ci == cj:
                                        v += c_d1
                                    k9[3 * ci + cj] += v
                sw_f = (swt * isw_p[gj]) if use_weight_scaling != 0 else 1.0
                fac = w_p[gj] * sw_f
                out_flat[r0_off + 3 * j + 0] = k9[0] * fac
                out_flat[r0_off + 3 * j + 1] = k9[1] * fac
                out_flat[r0_off + 3 * j + 2] = k9[2] * fac
                out_flat[r1_off + 3 * j + 0] = k9[3] * fac
                out_flat[r1_off + 3 * j + 1] = k9[4] * fac
                out_flat[r1_off + 3 * j + 2] = k9[5] * fac
                out_flat[r2_off + 3 * j + 0] = k9[6] * fac
                out_flat[r2_off + 3 * j + 1] = k9[7] * fac
                out_flat[r2_off + 3 * j + 2] = k9[8] * fac
        if r1_n_comp > 0 and r1_alpha != 0.0:
            ds0_t = 3 * s0_t
            ds0_s = 3 * s0_s
            for k in range(r1_n_comp):
                vk_off = k * n_fine_dofs
                for rt in range(nt3):
                    swt = (
                        sw_p[s0_t + (rt // 3)]
                        if use_weight_scaling != 0
                        else 1.0
                    )
                    vtr = r1_alpha * r1_vecs_p[vk_off + ds0_t + rt] * swt
                    mrow_off = mat_off + rt * ns3
                    for cs in range(ns3):
                        sws = (
                            sw_p[s0_s + (cs // 3)]
                            if use_weight_scaling != 0
                            else 1.0
                        )
                        out_flat[mrow_off + cs] += (
                            vtr * r1_vecs_p[vk_off + ds0_s + cs] * sws
                        )


@kernel(non_polyhedral=True)
def mg_eval_list2_scalar_lir_kernel(
    dim: Int,  # pyright: ignore
    family_code: Int,  # pyright: ignore
    param: Real,  # pyright: ignore
    a_inv: Arr[Fin[9], Real],  # pyright: ignore
    aniso_pref: Real,  # pyright: ignore
    beta: Real,  # pyright: ignore
    gamma: Real,  # pyright: ignore
    use_hyper: Int,  # pyright: ignore
    r1_n_comp: Int,  # pyright: ignore
    r1_alpha: Real,  # pyright: ignore
    has_rev_pair: Int,  # pyright: ignore
    pair_start: Int,  # pyright: ignore
    n_chunk: Int,  # pyright: ignore
    tgt_idx: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    src_idx: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    rev_pair_idx: Arr[Fin[_n_rev_d], np.int64],  # pyright: ignore
    skel_coords: Arr[Fin[_n_box_d], Fin[_s_pad_d], Fin[_dim_d], Real],  # pyright: ignore
    mono_tgt: Arr[Fin[_n_box_d], Fin[_r_pad_d], Fin[_s_pad_d], Real],  # pyright: ignore
    mono_src: Arr[Fin[_n_box_d], Fin[_r_pad_d], Fin[_s_pad_d], Real],  # pyright: ignore
    dip_src: Arr[Fin[_n_m_dip_d], Real],  # pyright: ignore
    curl_m: Arr[Fin[_n_m_curl_d], Real],  # pyright: ignore
    r1_vecs: Arr[Fin[_n_r1v_d], Real],  # pyright: ignore
    k_sl_ws: Arr[Fin[_n_ws_ksl_d], Real],  # pyright: ignore
    dl_f_ws: Arr[Fin[_n_ws_dlf_d], Real],  # pyright: ignore
    tr_ws: Arr[Fin[_n_ws_tr_d], Real],  # pyright: ignore
    out_blocks: Arr[Fin[_n_pairs_d], Fin[_r_pad_d], Fin[_r_pad_d], Real],  # pyright: ignore
) -> None:
    """Evaluate 2D/3D scalar List-2 skeleton interaction blocks."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    inv_2pi = 1.0 / (2.0 * 3.14159265358979323846)
    use_sl = 1 if gamma != 0.0 else 0
    use_dl = 1 if beta != 0.0 else 0
    sp_sq = _s_pad_d * _s_pad_d
    rs_sz = _r_pad_d * _s_pad_d
    for loc_p in range(n_chunk):
        kp = pair_start + loc_p
        bt = tgt_idx[kp]
        bs = src_idx[kp]
        rev_kp = rev_pair_idx[kp] if has_rev_pair != 0 else -1
        if rev_kp >= 0 and bt > bs:
            continue
        for r in Fin[_r_pad_d]:
            for c in Fin[_r_pad_d]:
                out_blocks[kp, r, c] = 0.0
        k_base = loc_p * sp_sq
        tr_base = loc_p * _s_pad_d
        if use_sl != 0 or use_hyper != 0 or use_dl != 0:
            for is_i in Fin[_s_pad_d]:
                xi0 = skel_coords[bt, is_i, 0]
                xi1 = skel_coords[bt, is_i, 1]
                xi2 = skel_coords[bt, is_i, 2] if dim == 3 else 0.0
                for js_i in Fin[_s_pad_d]:
                    dx = xi0 - skel_coords[bs, js_i, 0]
                    dy = xi1 - skel_coords[bs, js_i, 1]
                    dz = (xi2 - skel_coords[bs, js_i, 2]) if dim == 3 else 0.0
                    r2 = dx * dx + dy * dy + dz * dz
                    sl_v = 0.0
                    dl_f = 0.0
                    if r2 > 1e-28:
                        if dim == 3:
                            if family_code == 3:
                                qx = (
                                    a_inv[0] * dx
                                    + a_inv[1] * dy
                                    + a_inv[2] * dz
                                )
                                qy = (
                                    a_inv[3] * dx
                                    + a_inv[4] * dy
                                    + a_inv[5] * dz
                                )
                                qz = (
                                    a_inv[6] * dx
                                    + a_inv[7] * dy
                                    + a_inv[8] * dz
                                )
                                q = dx * qx + dy * qy + dz * qz
                                if q > 1e-28:
                                    inv_sq = 1.0 / math.sqrt(q)
                                    sl_v = aniso_pref * inv_sq
                                    dl_f = aniso_pref * inv_sq / q
                            else:
                                r = math.sqrt(r2)
                                base = inv_4pi / r
                                if family_code == 0:
                                    sl_v = base
                                    dl_f = base / r2
                                elif family_code == 1:
                                    kr = param * r
                                    e = math.exp(-kr)
                                    sl_v = base * e
                                    dl_f = (base / r2) * (1.0 + kr) * e
                        else:
                            r = math.sqrt(r2)
                            sl_v = -math.log(r) * inv_2pi
                            dl_f = inv_2pi / r2
                    off_ij = k_base + is_i * _s_pad_d + js_i
                    if use_sl != 0 or use_hyper != 0:
                        k_sl_ws[off_ij] = sl_v
                    if use_dl != 0:
                        dl_f_ws[off_ij] = dl_f
        if use_sl != 0:
            for r in Fin[_r_pad_d]:
                for js_i in Fin[_s_pad_d]:
                    tr_ws[tr_base + js_i] = 0.0
                for is_i in Fin[_s_pad_d]:
                    mv = mono_tgt[bt, r, is_i]
                    if mv == 0.0:
                        continue
                    k_row = k_base + is_i * _s_pad_d
                    for js_i in Fin[_s_pad_d]:
                        tr_ws[tr_base + js_i] += mv * k_sl_ws[k_row + js_i]
                for c in Fin[_r_pad_d]:
                    acc = 0.0
                    for js_i in Fin[_s_pad_d]:
                        acc += tr_ws[tr_base + js_i] * mono_src[bs, c, js_i]
                    out_blocks[kp, r, c] += gamma * acc
        if use_hyper != 0:
            for a in range(dim):
                ot = (bt * dim + a) * rs_sz
                os_off = (bs * dim + a) * rs_sz
                for r in Fin[_r_pad_d]:
                    for js_i in Fin[_s_pad_d]:
                        tr_ws[tr_base + js_i] = 0.0
                    for is_i in Fin[_s_pad_d]:
                        mv = curl_m[ot + r * _s_pad_d + is_i]
                        if mv == 0.0:
                            continue
                        k_row = k_base + is_i * _s_pad_d
                        for js_i in Fin[_s_pad_d]:
                            tr_ws[tr_base + js_i] += mv * k_sl_ws[k_row + js_i]
                    for c in Fin[_r_pad_d]:
                        acc = 0.0
                        c_row = os_off + c * _s_pad_d
                        for js_i in Fin[_s_pad_d]:
                            acc += tr_ws[tr_base + js_i] * curl_m[c_row + js_i]
                        out_blocks[kp, r, c] += acc
        if use_dl != 0:
            for a in range(dim):
                ods = (bs * dim + a) * rs_sz
                for r in Fin[_r_pad_d]:
                    for js_i in Fin[_s_pad_d]:
                        tr_ws[tr_base + js_i] = 0.0
                    for is_i in Fin[_s_pad_d]:
                        mv = mono_tgt[bt, r, is_i]
                        if mv == 0.0:
                            continue
                        xi_a = skel_coords[bt, is_i, a]
                        k_row = k_base + is_i * _s_pad_d
                        for js_i in Fin[_s_pad_d]:
                            da = xi_a - skel_coords[bs, js_i, a]
                            tr_ws[tr_base + js_i] += (
                                mv * da * dl_f_ws[k_row + js_i]
                            )
                    for c in Fin[_r_pad_d]:
                        acc = 0.0
                        d_row = ods + c * _s_pad_d
                        for js_i in Fin[_s_pad_d]:
                            acc += tr_ws[tr_base + js_i] * dip_src[d_row + js_i]
                        out_blocks[kp, r, c] += beta * acc
        if r1_n_comp > 0 and r1_alpha != 0.0:
            r1_str = r1_n_comp * _r_pad_d
            bt_r1 = bt * r1_str
            bs_r1 = bs * r1_str
            for k in range(r1_n_comp):
                vtk_off = bt_r1 + k * _r_pad_d
                vsk_off = bs_r1 + k * _r_pad_d
                for r in Fin[_r_pad_d]:
                    vtr = r1_alpha * r1_vecs[vtk_off + r]
                    for c in Fin[_r_pad_d]:
                        out_blocks[kp, r, c] += vtr * r1_vecs[vsk_off + c]
        if rev_kp >= 0 and bt < bs:
            for r in Fin[_r_pad_d]:
                for c in Fin[_r_pad_d]:
                    out_blocks[rev_kp, c, r] = out_blocks[kp, r, c]


@kernel(non_polyhedral=True)
def mg_eval_list2_vec_lir_kernel(
    vec_family: Int,  # pyright: ignore
    mu: Real,  # pyright: ignore
    nu: Real,  # pyright: ignore
    beta: Real,  # pyright: ignore
    gamma: Real,  # pyright: ignore
    use_vec_m: Int,  # pyright: ignore
    r1_n_comp: Int,  # pyright: ignore
    r1_alpha: Real,  # pyright: ignore
    pair_start: Int,  # pyright: ignore
    n_chunk: Int,  # pyright: ignore
    tgt_idx: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    src_idx: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    skel_coords: Arr[Fin[_n_box_d], Fin[_s_pad_d], Fin[3], Real],  # pyright: ignore
    mono_sc_tgt: Arr[Fin[_n_box_d], Fin[_r_sc_d], Fin[_s_pad_d], Real],  # pyright: ignore
    mono_sc_src: Arr[Fin[_n_box_d], Fin[_r_sc_d], Fin[_s_pad_d], Real],  # pyright: ignore
    dip_sc_src: Arr[Fin[_n_m_dip_d], Real],  # pyright: ignore
    vec_mono_tgt: Arr[Fin[_n_m_vmt_d], Real],  # pyright: ignore
    vec_mono_src: Arr[Fin[_n_m_vms_d], Real],  # pyright: ignore
    r1_vecs: Arr[Fin[_n_r1v_d], Real],  # pyright: ignore
    k_sl_ws: Arr[Fin[_n_ws_ksl_d], Real],  # pyright: ignore
    tmp_ws: Arr[Fin[_n_ws_vec_d], Real],  # pyright: ignore
    g_dl_ws: Arr[Fin[_n_ws_gdl_d], Real],  # pyright: ignore
    out_blocks: Arr[Fin[_n_pairs_d], Fin[_r_vec_d], Fin[_r_vec_d], Real],  # pyright: ignore
) -> None:
    """Evaluate 3D Stokes/Navier vector List-2 skeleton interaction blocks."""
    pi = 3.14159265358979323846
    use_sl = 1 if gamma != 0.0 else 0
    use_dl = 1 if beta != 0.0 else 0
    c_sl_stokes = gamma / (8.0 * pi * mu)
    om = 1.0 - nu
    om2 = 1.0 - 2.0 * nu
    c_sl_nav = gamma / (16.0 * pi * mu * om)
    kap_nav = 3.0 - 4.0 * nu
    c_dl_stokes = beta * (3.0 / (4.0 * pi))
    c_dl_nav = beta / (8.0 * pi * om)
    sp_sq = _s_pad_d * _s_pad_d
    rs_sc = _r_sc_d * _s_pad_d
    rs_vec = _r_vec_d * _s_pad_d
    s_rv = _s_pad_d * _r_vec_d
    g_stride = _s_pad_d * _r_sc_d
    for loc_p in range(n_chunk):
        rv = local_scratch((3,), float)
        dv = local_scratch((3,), float)
        kp = pair_start + loc_p
        bt = tgt_idx[kp]
        bs = src_idx[kp]
        for r in Fin[_r_vec_d]:
            for c in Fin[_r_vec_d]:
                out_blocks[kp, r, c] = 0.0
        k_base = loc_p * sp_sq * 9
        if use_sl != 0:
            for is_i in Fin[_s_pad_d]:
                ax = skel_coords[bt, is_i, 0]
                ay = skel_coords[bt, is_i, 1]
                az = skel_coords[bt, is_i, 2]
                for js_i in Fin[_s_pad_d]:
                    dx = ax - skel_coords[bs, js_i, 0]
                    dy = ay - skel_coords[bs, js_i, 1]
                    dz = az - skel_coords[bs, js_i, 2]
                    off_k = k_base + (is_i * _s_pad_d + js_i) * 9
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 <= 1e-28:
                        for q in range(9):
                            k_sl_ws[off_k + q] = 0.0
                        continue
                    ir = 1.0 / math.sqrt(r2)
                    ir3 = ir / r2
                    rv[0] = dx
                    rv[1] = dy
                    rv[2] = dz
                    if vec_family == 0:
                        for ci in range(3):
                            for cj in range(3):
                                v = rv[ci] * rv[cj] * ir3
                                if ci == cj:
                                    v += ir
                                k_sl_ws[off_k + 3 * ci + cj] = c_sl_stokes * v
                    else:
                        for ci in range(3):
                            for cj in range(3):
                                v = rv[ci] * rv[cj] * ir3
                                if ci == cj:
                                    v += kap_nav * ir
                                k_sl_ws[off_k + 3 * ci + cj] = c_sl_nav * v
            if use_vec_m != 0:
                t_base = loc_p * s_rv
                vmt_base = bt * 3 * rs_vec
                vms_base = bs * 3 * rs_vec
                for ci in range(3):
                    for z in range(s_rv):
                        tmp_ws[t_base + z] = 0.0
                    for is_i in Fin[_s_pad_d]:
                        trow_off = t_base + is_i * _r_vec_d
                        for js_i in Fin[_s_pad_d]:
                            off_k = k_base + (is_i * _s_pad_d + js_i) * 9
                            k0 = k_sl_ws[off_k + 3 * ci + 0]
                            k1 = k_sl_ws[off_k + 3 * ci + 1]
                            k2 = k_sl_ws[off_k + 3 * ci + 2]
                            for c in Fin[_r_vec_d]:
                                co = c * _s_pad_d + js_i
                                tmp_ws[trow_off + c] += (
                                    k0 * vec_mono_src[vms_base + 0 * rs_vec + co]
                                    + k1 * vec_mono_src[vms_base + 1 * rs_vec + co]
                                    + k2 * vec_mono_src[vms_base + 2 * rs_vec + co]
                                )
                    mt_ci_off = vmt_base + ci * rs_vec
                    for r in Fin[_r_vec_d]:
                        for is_i in Fin[_s_pad_d]:
                            mv = vec_mono_tgt[mt_ci_off + r * _s_pad_d + is_i]
                            if mv == 0.0:
                                continue
                            trv_off = t_base + is_i * _r_vec_d
                            for c in Fin[_r_vec_d]:
                                out_blocks[kp, r, c] += mv * tmp_ws[trv_off + c]
            else:
                t_base = loc_p * _s_pad_d
                for ci in range(3):
                    for cj in range(3):
                        kij = 3 * ci + cj
                        for r in Fin[_r_sc_d]:
                            for js_i in Fin[_s_pad_d]:
                                tmp_ws[t_base + js_i] = 0.0
                            for is_i in Fin[_s_pad_d]:
                                mv = mono_sc_tgt[bt, r, is_i]
                                if mv == 0.0:
                                    continue
                                kof = k_base + is_i * _s_pad_d * 9 + kij
                                for js_i in Fin[_s_pad_d]:
                                    tmp_ws[t_base + js_i] += (
                                        mv * k_sl_ws[kof + js_i * 9]
                                    )
                            row_o = 3 * r + ci
                            for c in Fin[_r_sc_d]:
                                acc = 0.0
                                for js_i in Fin[_s_pad_d]:
                                    acc += (
                                        tmp_ws[t_base + js_i]
                                        * mono_sc_src[bs, c, js_i]
                                    )
                                out_blocks[kp, row_o, 3 * c + cj] += acc
        if use_dl != 0:
            ds0_off = (bs * 3 + 0) * rs_sc
            ds1_off = (bs * 3 + 1) * rs_sc
            ds2_off = (bs * 3 + 2) * rs_sc
            g_base = loc_p * 9 * g_stride
            for z in range(9 * g_stride):
                g_dl_ws[g_base + z] = 0.0
            for is_i in Fin[_s_pad_d]:
                ax = skel_coords[bt, is_i, 0]
                ay = skel_coords[bt, is_i, 1]
                az = skel_coords[bt, is_i, 2]
                for js_i in Fin[_s_pad_d]:
                    dx = ax - skel_coords[bs, js_i, 0]
                    dy = ay - skel_coords[bs, js_i, 1]
                    dz = az - skel_coords[bs, js_i, 2]
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 <= 1e-28:
                        continue
                    ir = 1.0 / math.sqrt(r2)
                    ir3 = ir / r2
                    ir5 = ir3 / r2
                    rv[0] = dx
                    rv[1] = dy
                    rv[2] = dz
                    if vec_family == 0:
                        fac5 = c_dl_stokes * ir5
                        for c in Fin[_r_sc_d]:
                            co = c * _s_pad_d + js_i
                            ddot = (
                                dx * dip_sc_src[ds0_off + co]
                                + dy * dip_sc_src[ds1_off + co]
                                + dz * dip_sc_src[ds2_off + co]
                            )
                            f = fac5 * ddot
                            ic = is_i * _r_sc_d + c
                            for ci in range(3):
                                f_i = f * rv[ci]
                                for cj in range(3):
                                    go = g_base + (3 * ci + cj) * g_stride + ic
                                    g_dl_ws[go] += f_i * rv[cj]
                    else:
                        f5 = c_dl_nav * 3.0 * ir5
                        f3 = c_dl_nav * om2 * ir3
                        for c in Fin[_r_sc_d]:
                            co = c * _s_pad_d + js_i
                            d0 = dip_sc_src[ds0_off + co]
                            d1 = dip_sc_src[ds1_off + co]
                            d2 = dip_sc_src[ds2_off + co]
                            dv[0] = d0
                            dv[1] = d1
                            dv[2] = d2
                            rdot = dx * d0 + dy * d1 + dz * d2
                            c_diag = f3 * rdot
                            c_rr = f5 * rdot
                            ic = is_i * _r_sc_d + c
                            for ci in range(3):
                                for cj in range(3):
                                    asy = dv[ci] * rv[cj] - rv[ci] * dv[cj]
                                    val = c_rr * rv[ci] * rv[cj] + f3 * asy
                                    if ci == cj:
                                        val += c_diag
                                    go = g_base + (3 * ci + cj) * g_stride + ic
                                    g_dl_ws[go] += val
            for ci in range(3):
                for cj in range(3):
                    gij_off = g_base + (3 * ci + cj) * g_stride
                    for r in Fin[_r_sc_d]:
                        row_o = 3 * r + ci
                        for is_i in Fin[_s_pad_d]:
                            mv = mono_sc_tgt[bt, r, is_i]
                            if mv == 0.0:
                                continue
                            grow_off = gij_off + is_i * _r_sc_d
                            for c in Fin[_r_sc_d]:
                                out_blocks[kp, row_o, 3 * c + cj] += (
                                    mv * g_dl_ws[grow_off + c]
                                )
        if r1_n_comp > 0 and r1_alpha != 0.0:
            r1_str = r1_n_comp * _r_vec_d
            bt_r1 = bt * r1_str
            bs_r1 = bs * r1_str
            for k in range(r1_n_comp):
                vtk_off = bt_r1 + k * _r_vec_d
                vsk_off = bs_r1 + k * _r_vec_d
                for r in Fin[_r_vec_d]:
                    vtr = r1_alpha * r1_vecs[vtk_off + r]
                    for c in Fin[_r_vec_d]:
                        out_blocks[kp, r, c] += vtr * r1_vecs[vsk_off + c]
