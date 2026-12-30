# SPDX-License-Identifier: MIT
"""Checked Loopty LIR leaf List-1 and Maue Galerkin projection kernels.

Supports 2D & 3D, real & complex scalar PDEs (Laplace, Yukawa, Helmholtz,
anisotropic diffusion), 2D & 3D vector PDEs (Stokes, Navier linear elasticity),
and 3D hypersingular Maue operators with row-streaming workspace reuse.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import (
    Arr,
    Const,
    Fin,
    Int,
    Real,
    csr_segment_for,
    dims,
    kernel,
    local_scratch,
)

from volumential.fmm._omg_bie_kernels._special_sub import (
    _omg_eval_scalar_greens_sub,
    _omg_eval_vec_greens_sub,
    _T_lir,
)


(
    _n_pairs_d, _r_pad_d, _n_leaves_d, _n_nodes_d, _dim_d, _n_qflat_d,
    _n_dp_d, _n_dnz_d, _n_diag_d, _n_fine_d, _n_aq_d, _n_cp_d, _n_svp_d,
    _n_rev_d, _n_cnz_d, _n_wm_d, _n_wt_d,
) = dims(
    "n_pairs_d r_pad_d n_leaves_d n_nodes_d dim_d n_qflat_d n_dp_d n_dnz_d "
    "n_diag_d n_fine_d n_aq_d n_cp_d n_svp_d n_rev_d n_cnz_d n_wm_d n_wt_d"
)


@kernel(non_polyhedral=True)
def mg_project_leaf_list1_lir_kernel(
    dim: Int,  # pyright: ignore
    family_code: Int,  # pyright: ignore
    param: Real,  # pyright: ignore
    alpha: _T_lir,  # pyright: ignore
    beta: _T_lir,  # pyright: ignore
    gamma: _T_lir,  # pyright: ignore
    use_weight_scaling: Int,  # pyright: ignore
    a_inv: Arr[Fin[9], Real],  # pyright: ignore
    aniso_pref: Real,  # pyright: ignore
    k_tbl: Arr[Fin[68], Real],  # pyright: ignore
    has_nrm: Int,  # pyright: ignore
    has_delta_csr: Int,  # pyright: ignore
    has_diag_out: Int,  # pyright: ignore
    store_fine_l1: Int,  # pyright: ignore
    pair_start: Int,  # pyright: ignore
    n_chunk: Int,  # pyright: ignore
    max_ns: Int,  # pyright: ignore
    list1_tgt: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    list1_src: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    xyz_p: Arr[Fin[_n_nodes_d], Fin[_dim_d], Real],  # pyright: ignore
    nrm_p: Arr[Fin[_n_nodes_d], Fin[_dim_d], Real],  # pyright: ignore
    w_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    sw_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    isw_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    q_flat: Arr[Fin[_n_qflat_d], Real],  # pyright: ignore
    q_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ranks: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    d_indptr: Arr[Fin[_n_dp_d], np.int32],  # pyright: ignore
    d_indices: Arr[Fin[_n_dnz_d], np.int32],  # pyright: ignore
    d_data: Arr[Fin[_n_dnz_d], _T_lir],  # pyright: ignore
    diag_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    diag_out: Arr[Fin[_n_diag_d], _T_lir],  # pyright: ignore
    fine_l1_offsets: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    fine_l1_out: Arr[Fin[_n_fine_d], _T_lir],  # pyright: ignore
    mrow_ws: Arr[Fin[_n_wm_d], _T_lir],  # pyright: ignore
    trow_ws: Arr[Fin[_n_wt_d], _T_lir],  # pyright: ignore
    list1_out: Arr[Fin[_n_pairs_d], Fin[_r_pad_d], Fin[_r_pad_d], _T_lir],  # pyright: ignore
    is_c: Const[bool],  # pyright: ignore
) -> None:
    """Row-streaming 2D/3D real/complex scalar leaf List-1 projection."""
    use_sl = 1 if abs(gamma) > 0.0 else 0
    use_dl = 1 if abs(beta) > 0.0 else 0
    for loc_p in range(n_chunk):
        g4 = local_scratch((4,), Real)
        kp = pair_start + loc_p
        bt = list1_tgt[kp]
        bs = list1_src[kp]
        s0_t = leaf_starts[bt]
        s1_t = leaf_ends[bt]
        s0_s = leaf_starts[bs]
        s1_s = leaf_ends[bs]
        nt = s1_t - s0_t
        ns = s1_s - s0_s
        rt = leaf_ranks[bt]
        rs = leaf_ranks[bs]
        qt_off = q_offsets[bt]
        qs_off = q_offsets[bs]
        m_base = loc_p * max_ns
        t_base = loc_p * _r_pad_d

        for r in Fin[_r_pad_d]:
            for c in Fin[_r_pad_d]:
                list1_out[kp, r, c] = 0.0

        for i in range(nt):
            gi = s0_t + i
            xt = xyz_p[gi, 0]
            yt = xyz_p[gi, 1]
            zt = xyz_p[gi, 2] if dim == 3 else 0.0
            for j in range(ns):
                gj = s0_s + j
                dx = xt - xyz_p[gj, 0]
                dy = yt - xyz_p[gj, 1]
                dz = (zt - xyz_p[gj, 2]) if dim == 3 else 0.0
                _omg_eval_scalar_greens_sub(
                    dim,
                    family_code,
                    param,
                    dx,
                    dy,
                    dz,
                    a_inv,
                    aniso_pref,
                    k_tbl,
                    g4,
                )
                dot_n = 0.0
                if has_nrm != 0 and use_dl != 0:
                    dot_n = dx * nrm_p[gj, 0] + dy * nrm_p[gj, 1]
                    if dim == 3:
                        dot_n += dz * nrm_p[gj, 2]
                if is_c:
                    val = complex(0.0, 0.0)
                    if use_sl != 0:
                        val += gamma * complex(g4[0], g4[1])
                    if use_dl != 0:
                        val += beta * complex(g4[2], g4[3]) * dot_n
                else:
                    val = 0.0
                    if use_sl != 0:
                        val += gamma * g4[0]
                    if use_dl != 0:
                        val += beta * g4[2] * dot_n
                mrow_ws[m_base + j] = val * w_p[gj]

            if has_delta_csr != 0:
                p0 = d_indptr[gi]
                p1 = d_indptr[gi + 1]
                lo = p0
                hi = p1
                while lo < hi:
                    mid = lo + (hi - lo) // 2
                    if d_indices[mid] < s0_s:
                        lo = mid + 1
                    else:
                        hi = mid
                pos = lo
                while pos < p1:
                    col = d_indices[pos]
                    if col >= s1_s:
                        break
                    mrow_ws[m_base + (col - s0_s)] += d_data[pos]
                    pos += 1

            if bt == bs and abs(alpha) > 0.0:
                mrow_ws[m_base + i] += alpha

            if use_weight_scaling != 0:
                swt = sw_p[gi]
                for j in range(ns):
                    mrow_ws[m_base + j] = (
                        mrow_ws[m_base + j] * swt * isw_p[s0_s + j]
                    )

            if bt == bs and has_diag_out != 0:
                d_row = diag_offsets[bt] + i * ns
                for j in range(ns):
                    diag_out[d_row + j] = mrow_ws[m_base + j]

            if store_fine_l1 != 0:
                f_row = fine_l1_offsets[kp] + i * ns
                for j in range(ns):
                    fine_l1_out[f_row + j] = mrow_ws[m_base + j]

            for c in range(rs):
                trow_ws[t_base + c] = 0.0
            for j in range(ns):
                mv = mrow_ws[m_base + j]
                qrow = qs_off + j * rs
                for c in range(rs):
                    trow_ws[t_base + c] += mv * q_flat[qrow + c]

            qtrow = qt_off + i * rt
            for r in range(rt):
                qv = q_flat[qtrow + r]
                for c in range(rs):
                    list1_out[kp, r, c] += qv * trow_ws[t_base + c]


@kernel(non_polyhedral=True)
def mg_project_vec_leaf_list1_lir_kernel(
    dim: Int,  # pyright: ignore
    vec_family: Int,  # pyright: ignore
    mu: Real,  # pyright: ignore
    nu: Real,  # pyright: ignore
    alpha: Real,  # pyright: ignore
    beta: Real,  # pyright: ignore
    gamma: Real,  # pyright: ignore
    rank1_alpha: Real,  # pyright: ignore
    use_weight_scaling: Int,  # pyright: ignore
    has_delta_csr: Int,  # pyright: ignore
    has_diag_out: Int,  # pyright: ignore
    store_fine_l1: Int,  # pyright: ignore
    pair_start: Int,  # pyright: ignore
    n_chunk: Int,  # pyright: ignore
    max_nsd: Int,  # pyright: ignore
    list1_tgt: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    list1_src: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    xyz_p: Arr[Fin[_n_nodes_d], Fin[_dim_d], Real],  # pyright: ignore
    nrm_p: Arr[Fin[_n_nodes_d], Fin[_dim_d], Real],  # pyright: ignore
    w_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    sw_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    isw_p: Arr[Fin[_n_nodes_d], Real],  # pyright: ignore
    q_flat: Arr[Fin[_n_qflat_d], Real],  # pyright: ignore
    q_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ranks: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    d_indptr: Arr[Fin[_n_dp_d], np.int32],  # pyright: ignore
    d_indices: Arr[Fin[_n_dnz_d], np.int32],  # pyright: ignore
    d_data: Arr[Fin[_n_dnz_d], Real],  # pyright: ignore
    diag_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    diag_out: Arr[Fin[_n_diag_d], Real],  # pyright: ignore
    fine_l1_offsets: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    fine_l1_out: Arr[Fin[_n_fine_d], Real],  # pyright: ignore
    mrow_ws: Arr[Fin[_n_wm_d], Real],  # pyright: ignore
    trow_ws: Arr[Fin[_n_wt_d], Real],  # pyright: ignore
    list1_out: Arr[Fin[_n_pairs_d], Fin[_r_pad_d], Fin[_r_pad_d], Real],  # pyright: ignore
) -> None:
    """Row-streaming 2D/3D Stokes/Navier vector leaf List-1 projection."""
    for loc_p in range(n_chunk):
        k9 = local_scratch((9,), Real)
        nt_v = local_scratch((3,), Real)
        ns_v = local_scratch((3,), Real)
        kp = pair_start + loc_p
        bt = list1_tgt[kp]
        bs = list1_src[kp]
        s0_t = leaf_starts[bt]
        s1_t = leaf_ends[bt]
        s0_s = leaf_starts[bs]
        s1_s = leaf_ends[bs]
        nt = s1_t - s0_t
        ns = s1_s - s0_s
        ns_d = dim * ns
        rt = leaf_ranks[bt]
        rs = leaf_ranks[bs]
        rt_sc = rt // dim
        rs_sc = rs // dim
        qt_off = q_offsets[bt]
        qs_off = q_offsets[bs]
        m_base0 = loc_p * dim * max_nsd
        t_base0 = loc_p * dim * _r_pad_d
        c0_s = dim * s0_s
        c1_s = dim * s1_s

        for r in Fin[_r_pad_d]:
            for c in Fin[_r_pad_d]:
                list1_out[kp, r, c] = 0.0

        for i in range(nt):
            gi = s0_t + i
            ax = xyz_p[gi, 0]
            ay = xyz_p[gi, 1]
            az = xyz_p[gi, 2] if dim == 3 else 0.0
            nt_v[0] = nrm_p[gi, 0]
            nt_v[1] = nrm_p[gi, 1]
            nt_v[2] = nrm_p[gi, 2] if dim == 3 else 0.0
            for j in range(ns):
                gj = s0_s + j
                dz = (az - xyz_p[gj, 2]) if dim == 3 else 0.0
                ns_v[0] = nrm_p[gj, 0]
                ns_v[1] = nrm_p[gj, 1]
                ns_v[2] = nrm_p[gj, 2] if dim == 3 else 0.0
                _omg_eval_vec_greens_sub(
                    dim,
                    vec_family,
                    mu,
                    nu,
                    beta,
                    gamma,
                    ax - xyz_p[gj, 0],
                    ay - xyz_p[gj, 1],
                    dz,
                    ns_v[0],
                    ns_v[1],
                    ns_v[2],
                    k9,
                )
                wj = w_p[gj]
                for ci in range(dim):
                    mb = m_base0 + ci * max_nsd + dim * j
                    for cj in range(dim):
                        kv = k9[dim * ci + cj]
                        if rank1_alpha != 0.0:
                            kv += rank1_alpha * nt_v[ci] * ns_v[cj]
                        mrow_ws[mb + cj] = kv * wj

            if has_delta_csr != 0:
                for ci in range(dim):
                    gr = dim * gi + ci
                    p0 = d_indptr[gr]
                    p1 = d_indptr[gr + 1]
                    lo = p0
                    hi = p1
                    while lo < hi:
                        mid = lo + (hi - lo) // 2
                        if d_indices[mid] < c0_s:
                            lo = mid + 1
                        else:
                            hi = mid
                    mb = m_base0 + ci * max_nsd
                    pos = lo
                    while pos < p1:
                        col = d_indices[pos]
                        if col >= c1_s:
                            break
                        mrow_ws[mb + (col - c0_s)] += d_data[pos]
                        pos += 1

            if bt == bs and alpha != 0.0:
                for ci in range(dim):
                    mrow_ws[m_base0 + ci * max_nsd + dim * i + ci] += alpha

            if use_weight_scaling != 0:
                swt = sw_p[gi]
                for j in range(ns):
                    fac = swt * isw_p[s0_s + j]
                    for ci in range(dim):
                        mb = m_base0 + ci * max_nsd + dim * j
                        for cj in range(dim):
                            mrow_ws[mb + cj] = mrow_ws[mb + cj] * fac

            if bt == bs and has_diag_out != 0:
                for ci in range(dim):
                    mb = m_base0 + ci * max_nsd
                    d_row = diag_offsets[bt] + (dim * i + ci) * ns_d
                    for j in range(ns_d):
                        diag_out[d_row + j] = mrow_ws[mb + j]

            if store_fine_l1 != 0:
                for ci in range(dim):
                    mb = m_base0 + ci * max_nsd
                    f_row = fine_l1_offsets[kp] + (dim * i + ci) * ns_d
                    for j in range(ns_d):
                        fine_l1_out[f_row + j] = mrow_ws[mb + j]

            for ci in range(dim):
                tb = t_base0 + ci * _r_pad_d
                for c in range(rs):
                    trow_ws[tb + c] = 0.0
            for j in range(ns):
                qrow = qs_off + j * rs_sc
                for ci in range(dim):
                    mb = m_base0 + ci * max_nsd + dim * j
                    tb = t_base0 + ci * _r_pad_d
                    for ms in range(rs_sc):
                        qv = q_flat[qrow + ms]
                        for cj in range(dim):
                            trow_ws[tb + dim * ms + cj] += mrow_ws[mb + cj] * qv

            qtrow = qt_off + i * rt_sc
            for mt in range(rt_sc):
                qv = q_flat[qtrow + mt]
                for ci in range(dim):
                    r_o = dim * mt + ci
                    tb = t_base0 + ci * _r_pad_d
                    for c in range(rs):
                        list1_out[kp, r_o, c] += qv * trow_ws[tb + c]


@kernel(non_polyhedral=True)
def mg_project_maue_leaf_list1_lir_kernel(
    has_rev_pair: Int,  # pyright: ignore
    has_delta_csr: Int,  # pyright: ignore
    r1_n_comp: Int,  # pyright: ignore
    stab_alpha: Real,  # pyright: ignore
    pair_start: Int,  # pyright: ignore
    n_chunk: Int,  # pyright: ignore
    list1_tgt: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    list1_src: Arr[Fin[_n_pairs_d], np.int64],  # pyright: ignore
    rev_pair_idx: Arr[Fin[_n_rev_d], np.int64],  # pyright: ignore
    leaf_ranks: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    aq_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    aq_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    aq_xyz: Arr[Fin[_n_aq_d], Fin[3], Real],  # pyright: ignore
    cproj_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    cproj0: Arr[Fin[_n_cp_d], Real],  # pyright: ignore
    cproj1: Arr[Fin[_n_cp_d], Real],  # pyright: ignore
    cproj2: Arr[Fin[_n_cp_d], Real],  # pyright: ignore
    d_indptr: Arr[Fin[_n_dp_d], np.int32],  # pyright: ignore
    d_indices: Arr[Fin[_n_dnz_d], np.int32],  # pyright: ignore
    d_data: Arr[Fin[_n_dnz_d], Real],  # pyright: ignore
    q_flat: Arr[Fin[_n_qflat_d], Real],  # pyright: ignore
    q_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    sv_proj_flat: Arr[Fin[_n_svp_d], Real],  # pyright: ignore
    sv_proj_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    tr_ws: Arr[Fin[_n_wt_d], Real],  # pyright: ignore
    list1_out: Arr[Fin[_n_pairs_d], Fin[_r_pad_d], Fin[_r_pad_d], Real],  # pyright: ignore
) -> None:
    """Row-streaming hypersingular Maue leaf List-1 Galerkin projection."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    for loc_p in range(n_chunk):
        g_buf = local_scratch((64,), Real)
        kp = pair_start + loc_p
        bt = list1_tgt[kp]
        bs = list1_src[kp]
        rev_kp = rev_pair_idx[kp] if has_rev_pair != 0 else -1
        if rev_kp >= 0 and bt > bs:
            continue
        rt = leaf_ranks[bt]
        rs = leaf_ranks[bs]
        q0_t = aq_starts[bt]
        q1_t = aq_ends[bt]
        q0_s = aq_starts[bs]
        q1_s = aq_ends[bs]
        nqt = q1_t - q0_t
        nqs = q1_s - q0_s
        for r in Fin[_r_pad_d]:
            for c in Fin[_r_pad_d]:
                list1_out[kp, r, c] = 0.0
        if rt <= 0 or rs <= 0:
            if rev_kp >= 0 and bt < bs:
                for r in Fin[_r_pad_d]:
                    for c in Fin[_r_pad_d]:
                        list1_out[rev_kp, r, c] = 0.0
            continue
        t0_base = loc_p * 3 * _r_pad_d
        t1_base = t0_base + _r_pad_d
        t2_base = t1_base + _r_pad_d
        if nqt > 0 and nqs > 0:
            ct_off = cproj_offsets[bt]
            cs_off = cproj_offsets[bs]
            for i in range(nqt):
                ax = aq_xyz[q0_t + i, 0]
                ay = aq_xyz[q0_t + i, 1]
                az = aq_xyz[q0_t + i, 2]
                for c in range(rs):
                    tr_ws[t0_base + c] = 0.0
                    tr_ws[t1_base + c] = 0.0
                    tr_ws[t2_base + c] = 0.0
                j0 = 0
                while j0 < nqs:
                    rem_j = nqs - j0
                    jb = rem_j if rem_j < 64 else 64
                    for jj in range(jb):
                        qs_i = q0_s + j0 + jj
                        dx = ax - aq_xyz[qs_i, 0]
                        dy = ay - aq_xyz[qs_i, 1]
                        dz = az - aq_xyz[qs_i, 2]
                        r2v = dx * dx + dy * dy + dz * dz
                        r2s = r2v if r2v > 1e-28 else 1.0
                        gv = inv_4pi / math.sqrt(r2s)
                        g_buf[jj] = gv if r2v > 1e-28 else 0.0
                    for jj in range(jb):
                        g = g_buf[jj]
                        s_off = cs_off + (j0 + jj) * rs
                        for c in range(rs):
                            tr_ws[t0_base + c] += g * cproj0[s_off + c]
                            tr_ws[t1_base + c] += g * cproj1[s_off + c]
                            tr_ws[t2_base + c] += g * cproj2[s_off + c]
                    j0 += 64
                p_off = ct_off + i * rt
                for r in range(rt):
                    q0v = cproj0[p_off + r]
                    q1v = cproj1[p_off + r]
                    q2v = cproj2[p_off + r]
                    for c in range(rs):
                        list1_out[kp, r, c] += (
                            q0v * tr_ws[t0_base + c]
                            + q1v * tr_ws[t1_base + c]
                            + q2v * tr_ws[t2_base + c]
                        )
        if has_delta_csr != 0:
            s0_t = leaf_starts[bt]
            s1_t = leaf_ends[bt]
            s0_s = leaf_starts[bs]
            s1_s = leaf_ends[bs]
            qt_off = q_offsets[bt]
            qs_off = q_offsets[bs]
            for i in range(s0_t, s1_t):
                p0 = d_indptr[i]
                p1 = d_indptr[i + 1]
                lo = p0
                hi = p1
                while lo < hi:
                    mid = lo + (hi - lo) // 2
                    if d_indices[mid] < s0_s:
                        lo = mid + 1
                    else:
                        hi = mid
                pos = lo
                qti_off = qt_off + (i - s0_t) * rt
                while pos < p1:
                    col = d_indices[pos]
                    if col >= s1_s:
                        break
                    dv = d_data[pos]
                    qsj_off = qs_off + (col - s0_s) * rs
                    for r in range(rt):
                        qv = q_flat[qti_off + r] * dv
                        for c in range(rs):
                            list1_out[kp, r, c] += qv * q_flat[qsj_off + c]
                    pos += 1
        if r1_n_comp > 0 and stab_alpha != 0.0:
            svt_off = sv_proj_offsets[bt]
            svs_off = sv_proj_offsets[bs]
            for k in range(r1_n_comp):
                vt_off = svt_off + k * rt
                vs_off = svs_off + k * rs
                for r in range(rt):
                    vtr = stab_alpha * sv_proj_flat[vt_off + r]
                    for c in range(rs):
                        list1_out[kp, r, c] += vtr * sv_proj_flat[vs_off + c]
        if rev_kp >= 0 and bt < bs:
            for r in Fin[_r_pad_d]:
                for c in Fin[_r_pad_d]:
                    list1_out[rev_kp, r, c] = 0.0
            for r in range(rt):
                for c in range(rs):
                    list1_out[rev_kp, c, r] = list1_out[kp, r, c]


@kernel(non_polyhedral=True)
def mg_project_maue_leaf_diag_sparse_lir_kernel(
    has_delta_csr: Int,  # pyright: ignore
    r1_n_comp: Int,  # pyright: ignore
    stab_alpha: Real,  # pyright: ignore
    leaf_start: Int,  # pyright: ignore
    n_chunk: Int,  # pyright: ignore
    max_nb: Int,  # pyright: ignore
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    aq_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    aq_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    aq_xyz: Arr[Fin[_n_aq_d], Fin[3], Real],  # pyright: ignore
    c_row_ptr: Arr[Fin[_n_aq_d + 1], np.int64],  # pyright: ignore
    c_col_idx: Arr[Fin[_n_cnz_d], np.int32],  # pyright: ignore
    c_v0: Arr[Fin[_n_cnz_d], Real],  # pyright: ignore
    c_v1: Arr[Fin[_n_cnz_d], Real],  # pyright: ignore
    c_v2: Arr[Fin[_n_cnz_d], Real],  # pyright: ignore
    d_indptr: Arr[Fin[_n_dp_d], np.int32],  # pyright: ignore
    d_indices: Arr[Fin[_n_dnz_d], np.int32],  # pyright: ignore
    d_data: Arr[Fin[_n_dnz_d], Real],  # pyright: ignore
    sv_leaf_flat: Arr[Fin[_n_svp_d], Real],  # pyright: ignore
    sv_leaf_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    diag_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    acc_ws: Arr[Fin[_n_wm_d], Real],  # pyright: ignore
    diag_out: Arr[Fin[_n_diag_d], Real],  # pyright: ignore
) -> None:
    """Assemble symmetric sparse-curl Maue leaf diagonal blocks."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    for loc_b in range(n_chunk):
        b = leaf_start + loc_b
        s0 = leaf_starts[b]
        s1 = leaf_ends[b]
        nb = s1 - s0
        if nb <= 0:
            continue
        mat_off = diag_offsets[b]
        nn = nb * nb
        for z in range(nn):
            diag_out[mat_off + z] = 0.0
        q0 = aq_starts[b]
        q1 = aq_ends[b]
        nq = q1 - q0
        a0_base = loc_b * 3 * max_nb
        a1_base = a0_base + max_nb
        a2_base = a1_base + max_nb
        if nq > 0:
            for iq in range(nq - 1):
                pt0 = c_row_ptr[q0 + iq]
                pt1 = c_row_ptr[q0 + iq + 1]
                if pt0 >= pt1:
                    continue
                ax = aq_xyz[q0 + iq, 0]
                ay = aq_xyz[q0 + iq, 1]
                az = aq_xyz[q0 + iq, 2]
                for c in range(nb):
                    acc_ws[a0_base + c] = 0.0
                    acc_ws[a1_base + c] = 0.0
                    acc_ws[a2_base + c] = 0.0
                for jq in range(iq + 1, nq):
                    dx = ax - aq_xyz[q0 + jq, 0]
                    dy = ay - aq_xyz[q0 + jq, 1]
                    dz = az - aq_xyz[q0 + jq, 2]
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 <= 1e-28:
                        continue
                    g = inv_4pi / math.sqrt(r2)
                    for is_i in csr_segment_for(c_row_ptr, q0 + jq):
                        cs = c_col_idx[is_i]
                        acc_ws[a0_base + cs] += g * c_v0[is_i]
                        acc_ws[a1_base + cs] += g * c_v1[is_i]
                        acc_ws[a2_base + cs] += g * c_v2[is_i]
                for it in range(pt0, pt1):
                    ct = c_col_idx[it]
                    v0 = c_v0[it]
                    v1 = c_v1[it]
                    v2 = c_v2[it]
                    mrow = mat_off + ct * nb
                    for c in range(nb):
                        diag_out[mrow + c] += (
                            v0 * acc_ws[a0_base + c]
                            + v1 * acc_ws[a1_base + c]
                            + v2 * acc_ws[a2_base + c]
                        )
            for r in range(nb):
                diag_out[mat_off + r * nb + r] = (
                    diag_out[mat_off + r * nb + r] * 2.0
                )
                for c in range(r + 1, nb):
                    v = (
                        diag_out[mat_off + r * nb + c]
                        + diag_out[mat_off + c * nb + r]
                    )
                    diag_out[mat_off + r * nb + c] = v
                    diag_out[mat_off + c * nb + r] = v
        if has_delta_csr != 0:
            for i in range(nb):
                gi = s0 + i
                p0 = d_indptr[gi]
                p1 = d_indptr[gi + 1]
                lo = p0
                hi = p1
                while lo < hi:
                    mid = lo + (hi - lo) // 2
                    if d_indices[mid] < s0:
                        lo = mid + 1
                    else:
                        hi = mid
                pos = lo
                mrow = mat_off + i * nb
                while pos < p1:
                    col = d_indices[pos]
                    if col >= s1:
                        break
                    diag_out[mrow + (col - s0)] += d_data[pos]
                    pos += 1
        if r1_n_comp > 0 and stab_alpha != 0.0:
            sv_off = sv_leaf_offsets[b]
            for k in range(r1_n_comp):
                vk_off = sv_off + k * nb
                for r in range(nb):
                    vr = stab_alpha * sv_leaf_flat[vk_off + r]
                    mrow = mat_off + r * nb
                    for c in range(nb):
                        diag_out[mrow + c] += vr * sv_leaf_flat[vk_off + c]
        for i in range(nb):
            for j in range(i + 1, nb):
                avg = 0.5 * (
                    diag_out[mat_off + i * nb + j]
                    + diag_out[mat_off + j * nb + i]
                )
                diag_out[mat_off + i * nb + j] = avg
                diag_out[mat_off + j * nb + i] = avg
