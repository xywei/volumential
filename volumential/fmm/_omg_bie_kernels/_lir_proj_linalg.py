# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false
"""Checked Loopty LIR leaf projection, batched linalg, and Strong-RRQR ID."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Fin,
    Int,
    LIRSchedule,
    Real,
    csr_segment_for,
    dims,
    kernel,
    local_scratch,
)
from loopty.linalg import (
    small_cholesky_solve,
    small_inv,
    small_lu_solve,
    small_rrqr_id,
)

from volumential.fmm._omg_bie_kernels._special_sub import (
    _omg_csr_lb_sub,
    _omg_eval_scalar_greens_sub,
    _omg_eval_vec_greens_sub,
    _omg_lu_factor_sub,
    _omg_lu_factor_sub_c16,
    _T_lir,
)


(
    _n_pairs_d, _r_pad_d, _n_leaves_d, _n_nodes_d, _dim_d, _n_qflat_d,
    _n_dp_d, _n_dnz_d, _n_diag_d, _n_fine_d, _n_aq_d, _n_cp_d, _n_svp_d,
    _n_rev_d, _n_cnz_d, _n_wm_d, _n_wt_d, _n_blk_d, _n_chk_d, _n_tot_nn_d,
    _n_ws_nn_d, _n_ws_n_d, _n_tot_out_d, _n_ws_out_d, _n_box_d, _n_mi_d,
    _n_pts_d, _n_pts_xyz_d, _s_cap_d, _n_interp_d, _n_mn_d,
) = dims(
    "n_pairs_d r_pad_d n_leaves_d n_nodes_d dim_d n_qflat_d n_dp_d n_dnz_d "
    "n_diag_d n_fine_d n_aq_d n_cp_d n_svp_d n_rev_d n_cnz_d n_wm_d n_wt_d "
    "n_blk_d n_chk_d n_tot_nn_d n_ws_nn_d n_ws_n_d n_tot_out_d n_ws_out_d "
    "n_box_d n_mi_d n_pts_d n_pts_xyz_d s_cap_d n_interp_d n_mn_d"
)


def _c_lir(knl: Any) -> Any:
    return LIRSchedule(knl).compile(openmp=True, cache=True)


@lru_cache(maxsize=128)
def compiled_small_inv(k: int, dtype_str: str = "<f8") -> Any:
    """Compile and cache ``loopty.linalg.small_inv(k)`` for real/complex blocks."""
    return _c_lir(
        small_inv(k, dtype=np.dtype(dtype_str), batched=True, parallel=True,
                  with_info=True)
    )


@lru_cache(maxsize=64)
def compiled_small_cholesky_inv(k: int) -> Any:
    """Compile and cache ``loopty.linalg.small_cholesky_solve(k, n_rhs=k)``."""
    return _c_lir(
        small_cholesky_solve(k, n_rhs=k, batched=True, parallel=True, with_info=True)
    )


@lru_cache(maxsize=128)
def compiled_small_lu_solve(k: int, n_rhs: int, dtype_str: str = "<f8") -> Any:
    """Compile and cache ``loopty.linalg.small_lu_solve`` for real/complex."""
    return _c_lir(
        small_lu_solve(k, n_rhs=n_rhs, dtype=np.dtype(dtype_str), batched=True,
                       parallel=True, with_info=True)
    )


@lru_cache(maxsize=64)
def compiled_small_rrqr_id(
    m: int, n: int, max_rank: int, strong_f_bound: float,
) -> Any:
    """Compile and cache ``loopty.linalg.small_rrqr_id`` for uniform boxes."""
    return _c_lir(
        small_rrqr_id(m, n, max_rank=max_rank, batched=True, parallel=True,
                      strong_f_bound=strong_f_bound)
    )


@kernel(non_polyhedral=True)
def _mg_project_leaf_list1_core(
    dim: Int, family_code: Int, param: Real, mu: Real, nu: Real,
    alpha: _T_lir, beta: _T_lir, gamma: _T_lir, rank1_alpha: Real,
    use_weight_scaling: Int, a_inv: Arr[Fin[9], Real], aniso_pref: Real,
    k_tbl: Arr[Fin[68], Real], has_nrm: Int,
    has_diag_out: Int, pair_start: Int, n_chunk: Int,
    max_nsd: Int, list1_tgt: Arr[Fin[_n_pairs_d], np.int64],
    list1_src: Arr[Fin[_n_pairs_d], np.int64],
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],
    xyz_p: Arr[Fin[_n_nodes_d], Fin[_dim_d], Real],
    nrm_p: Arr[Fin[_n_nodes_d], Fin[_dim_d], Real],
    w_p: Arr[Fin[_n_nodes_d], Real], sw_p: Arr[Fin[_n_nodes_d], Real],
    isw_p: Arr[Fin[_n_nodes_d], Real], q_flat: Arr[Fin[_n_qflat_d], Real],
    q_offsets: Arr[Fin[_n_leaves_d], np.int64],
    leaf_ranks: Arr[Fin[_n_leaves_d], np.int64],
    diag_offsets: Arr[Fin[_n_leaves_d], np.int64],
    diag_out: Arr[Fin[_n_diag_d], _T_lir],
    mrow_ws: Arr[Fin[_n_wm_d], _T_lir], trow_ws: Arr[Fin[_n_wt_d], _T_lir],
    list1_out: Arr[Fin[_n_pairs_d], Fin[_r_pad_d], Fin[_r_pad_d], _T_lir],
    d_indptr: Arr[Fin[_n_dp_d], np.int32] | None = None,
    d_indices: Arr[Fin[_n_dnz_d], np.int32] | None = None,
    d_data: Arr[Fin[_n_dnz_d], _T_lir] | None = None,
    fine_l1_offsets: Arr[Fin[_n_pairs_d], np.int64] | None = None,
    fine_l1_out: Arr[Fin[_n_fine_d], _T_lir] | None = None,
    *,
    is_vec: Const[bool] = False, is_c: Const[bool] = False,
) -> None:
    """Unified 2D/3D scalar (real/complex) or vector leaf List-1 projection."""
    usl, udl = (1 if abs(gamma) > 0.0 else 0), (1 if abs(beta) > 0.0 else 0)
    for loc_p in range(n_chunk):
        g4 = local_scratch((4,), Real)
        k9 = local_scratch((9,), Real)
        ntv = local_scratch((3,), Real)
        nsv = local_scratch((3,), Real)
        lbo = local_scratch((1,), np.int64)
        kp = pair_start + loc_p
        bt, bs = list1_tgt[kp], list1_src[kp]
        s0t, s1t = leaf_starts[bt], leaf_ends[bt]
        s0s, s1s = leaf_starts[bs], leaf_ends[bs]
        nt, ns, nc = s1t - s0t, s1s - s0s, (dim if is_vec else 1)
        nsd, rt, rs = nc * ns, leaf_ranks[bt], leaf_ranks[bs]
        rtsc, rssc, qto, qso = rt // nc, rs // nc, q_offsets[bt], q_offsets[bs]
        mb0, tb0, c0s, c1s = (
            loc_p * nc * max_nsd, loc_p * nc * _r_pad_d, nc * s0s, nc * s1s,
        )
        for r in Fin[_r_pad_d]:
            for c in Fin[_r_pad_d]:
                list1_out[kp, r, c] = 0.0
        for i in range(nt):
            gi = s0t + i
            ax, ay = xyz_p[gi, 0], xyz_p[gi, 1]
            az = xyz_p[gi, 2] if dim == 3 else 0.0
            if is_vec:
                ntv[0] = nrm_p[gi, 0]
                ntv[1] = nrm_p[gi, 1]
                ntv[2] = nrm_p[gi, 2] if dim == 3 else 0.0
            for j in range(ns):
                gj = s0s + j
                dx, dy = ax - xyz_p[gj, 0], ay - xyz_p[gj, 1]
                dz, wj = ((az - xyz_p[gj, 2]) if dim == 3 else 0.0), w_p[gj]
                if is_vec:
                    nsv[0] = nrm_p[gj, 0]
                    nsv[1] = nrm_p[gj, 1]
                    nsv[2] = nrm_p[gj, 2] if dim == 3 else 0.0
                    _omg_eval_vec_greens_sub(
                        dim, family_code, mu, nu, beta, gamma,
                        dx, dy, dz, nsv[0], nsv[1], nsv[2], k9,
                    )
                    for ci in range(nc):
                        mb = mb0 + ci * max_nsd + nc * j
                        for cj in range(nc):
                            kv = k9[nc * ci + cj]
                            if rank1_alpha != 0.0:
                                kv += rank1_alpha * ntv[ci] * nsv[cj]
                            mrow_ws[mb + cj] = kv * wj
                else:
                    _omg_eval_scalar_greens_sub(
                        dim, family_code, param, dx, dy, dz,
                        a_inv, aniso_pref, k_tbl, g4,
                    )
                    dn = 0.0
                    if has_nrm != 0 and udl != 0:
                        dn = dx * nrm_p[gj, 0] + dy * nrm_p[gj, 1]
                        if dim == 3:
                            dn += dz * nrm_p[gj, 2]
                    val = complex(0.0, 0.0) if is_c else 0.0
                    if usl != 0:
                        val += gamma * (complex(g4[0], g4[1]) if is_c else g4[0])
                    if udl != 0:
                        val += beta * (complex(g4[2], g4[3]) if is_c else g4[2]) * dn
                    mrow_ws[mb0 + j] = val * wj
            if (
                d_indptr is not None and d_indices is not None
                and d_data is not None
            ):
                for ci in range(nc):
                    gr = nc * gi + ci
                    p0, p1 = d_indptr[gr], d_indptr[gr + 1]
                    _omg_csr_lb_sub(p0, p1, c0s, d_indices, lbo)
                    mb, pos = mb0 + ci * max_nsd, lbo[0]
                    while pos < p1 and d_indices[pos] < c1s:
                        mrow_ws[mb + (d_indices[pos] - c0s)] += d_data[pos]
                        pos += 1
            if bt == bs and abs(alpha) > 0.0:
                for ci in range(nc):
                    mrow_ws[mb0 + ci * max_nsd + nc * i + ci] += alpha
            if use_weight_scaling != 0:
                swt = sw_p[gi]
                for j in range(ns):
                    fac = swt * isw_p[s0s + j]
                    for ci in range(nc):
                        mb = mb0 + ci * max_nsd + nc * j
                        for cj in range(nc):
                            mrow_ws[mb + cj] = mrow_ws[mb + cj] * fac
            if bt == bs and has_diag_out != 0:
                for ci in range(nc):
                    mb = mb0 + ci * max_nsd
                    dr = diag_offsets[bt] + (nc * i + ci) * nsd
                    for j in range(nsd):
                        diag_out[dr + j] = mrow_ws[mb + j]
            if fine_l1_offsets is not None and fine_l1_out is not None:
                for ci in range(nc):
                    mb = mb0 + ci * max_nsd
                    fr = fine_l1_offsets[kp] + (nc * i + ci) * nsd
                    for j in range(nsd):
                        fine_l1_out[fr + j] = mrow_ws[mb + j]
            for ci in range(nc):
                tb = tb0 + ci * _r_pad_d
                for c in range(rs):
                    trow_ws[tb + c] = 0.0
            for j in range(ns):
                qr = qso + j * rssc
                for ci in range(nc):
                    mb, tb = mb0 + ci * max_nsd + nc * j, tb0 + ci * _r_pad_d
                    for ms in range(rssc):
                        qv = q_flat[qr + ms]
                        for cj in range(nc):
                            trow_ws[tb + nc * ms + cj] += mrow_ws[mb + cj] * qv
            qtr = qto + i * rtsc
            for mt in range(rtsc):
                qv = q_flat[qtr + mt]
                for ci in range(nc):
                    ro, tb = nc * mt + ci, tb0 + ci * _r_pad_d
                    for c in range(rs):
                        list1_out[kp, ro, c] += qv * trow_ws[tb + c]


mg_project_leaf_list1_lir_kernel = _mg_project_leaf_list1_core.specialize(
    is_vec=False,
)
mg_project_leaf_list1_lir_kernel.__name__ = "mg_project_leaf_list1_lir_kernel"
mg_project_vec_leaf_list1_lir_kernel = _mg_project_leaf_list1_core.specialize(
    is_vec=True, is_c=False, T_lir=np.dtype("<f8"),
)
mg_project_vec_leaf_list1_lir_kernel.__name__ = (
    "mg_project_vec_leaf_list1_lir_kernel"
)


@kernel(non_polyhedral=True)
def mg_project_maue_leaf_list1_lir_kernel(
    has_rev_pair: Int, has_delta_csr: Int, r1_n_comp: Int, stab_alpha: Real,
    pair_start: Int, n_chunk: Int,
    list1_tgt: Arr[Fin[_n_pairs_d], np.int64],
    list1_src: Arr[Fin[_n_pairs_d], np.int64],
    rev_pair_idx: Arr[Fin[_n_rev_d], np.int64],
    leaf_ranks: Arr[Fin[_n_leaves_d], np.int64],
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],
    aq_starts: Arr[Fin[_n_leaves_d], np.int64],
    aq_ends: Arr[Fin[_n_leaves_d], np.int64],
    aq_xyz: Arr[Fin[_n_aq_d], Fin[3], Real],
    cproj_offsets: Arr[Fin[_n_leaves_d], np.int64],
    cproj0: Arr[Fin[_n_cp_d], Real], cproj1: Arr[Fin[_n_cp_d], Real],
    cproj2: Arr[Fin[_n_cp_d], Real],
    d_indptr: Arr[Fin[_n_dp_d], np.int32], d_indices: Arr[Fin[_n_dnz_d], np.int32],
    d_data: Arr[Fin[_n_dnz_d], Real], q_flat: Arr[Fin[_n_qflat_d], Real],
    q_offsets: Arr[Fin[_n_leaves_d], np.int64],
    sv_proj_flat: Arr[Fin[_n_svp_d], Real],
    sv_proj_offsets: Arr[Fin[_n_leaves_d], np.int64],
    tr_ws: Arr[Fin[_n_wt_d], Real],
    list1_out: Arr[Fin[_n_pairs_d], Fin[_r_pad_d], Fin[_r_pad_d], Real],
) -> None:
    """Row-streaming hypersingular Maue leaf List-1 Galerkin projection."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    for loc_p in range(n_chunk):
        gb = local_scratch((64,), Real)
        lbo = local_scratch((1,), np.int64)
        kp = pair_start + loc_p
        bt, bs = list1_tgt[kp], list1_src[kp]
        rkp = rev_pair_idx[kp] if has_rev_pair != 0 else -1
        if rkp >= 0 and bt > bs:
            continue
        rt, rs = leaf_ranks[bt], leaf_ranks[bs]
        q0t, q0s = aq_starts[bt], aq_starts[bs]
        nqt, nqs = aq_ends[bt] - q0t, aq_ends[bs] - q0s
        for r in Fin[_r_pad_d]:
            for c in Fin[_r_pad_d]:
                list1_out[kp, r, c] = 0.0
        if rt <= 0 or rs <= 0:
            if rkp >= 0 and bt < bs:
                for r in Fin[_r_pad_d]:
                    for c in Fin[_r_pad_d]:
                        list1_out[rkp, r, c] = 0.0
            continue
        t0 = loc_p * 3 * _r_pad_d
        t1, t2 = t0 + _r_pad_d, t0 + 2 * _r_pad_d
        if nqt > 0 and nqs > 0:
            cto, cso = cproj_offsets[bt], cproj_offsets[bs]
            for i in range(nqt):
                ax, ay, az = (
                    aq_xyz[q0t + i, 0], aq_xyz[q0t + i, 1], aq_xyz[q0t + i, 2],
                )
                for c in range(rs):
                    tr_ws[t0 + c] = 0.0
                    tr_ws[t1 + c] = 0.0
                    tr_ws[t2 + c] = 0.0
                j0 = 0
                while j0 < nqs:
                    jb = nqs - j0 if nqs - j0 < 64 else 64
                    for jj in range(jb):
                        qsi = q0s + j0 + jj
                        dx = ax - aq_xyz[qsi, 0]
                        dy = ay - aq_xyz[qsi, 1]
                        dz = az - aq_xyz[qsi, 2]
                        r2v = dx * dx + dy * dy + dz * dz
                        gb[jj] = (
                            inv_4pi / math.sqrt(r2v if r2v > 1e-28 else 1.0)
                            if r2v > 1e-28 else 0.0
                        )
                    for jj in range(jb):
                        g, so = gb[jj], cso + (j0 + jj) * rs
                        for c in range(rs):
                            tr_ws[t0 + c] += g * cproj0[so + c]
                            tr_ws[t1 + c] += g * cproj1[so + c]
                            tr_ws[t2 + c] += g * cproj2[so + c]
                    j0 += 64
                po = cto + i * rt
                for r in range(rt):
                    q0v, q1v, q2v = cproj0[po + r], cproj1[po + r], cproj2[po + r]
                    for c in range(rs):
                        list1_out[kp, r, c] += (
                            q0v * tr_ws[t0 + c] + q1v * tr_ws[t1 + c]
                            + q2v * tr_ws[t2 + c]
                        )
        if has_delta_csr != 0:
            s0t, s1t = leaf_starts[bt], leaf_ends[bt]
            s0s, s1s = leaf_starts[bs], leaf_ends[bs]
            qto, qso = q_offsets[bt], q_offsets[bs]
            for i in range(s0t, s1t):
                p0, p1 = d_indptr[i], d_indptr[i + 1]
                _omg_csr_lb_sub(p0, p1, s0s, d_indices, lbo)
                pos, qti = lbo[0], qto + (i - s0t) * rt
                while pos < p1 and d_indices[pos] < s1s:
                    dv, qsj = d_data[pos], qso + (d_indices[pos] - s0s) * rs
                    for r in range(rt):
                        qv = q_flat[qti + r] * dv
                        for c in range(rs):
                            list1_out[kp, r, c] += qv * q_flat[qsj + c]
                    pos += 1
        if r1_n_comp > 0 and stab_alpha != 0.0:
            svt, svs = sv_proj_offsets[bt], sv_proj_offsets[bs]
            for k in range(r1_n_comp):
                vto, vso = svt + k * rt, svs + k * rs
                for r in range(rt):
                    vtr = stab_alpha * sv_proj_flat[vto + r]
                    for c in range(rs):
                        list1_out[kp, r, c] += vtr * sv_proj_flat[vso + c]
        if rkp >= 0 and bt < bs:
            for r in Fin[_r_pad_d]:
                for c in Fin[_r_pad_d]:
                    list1_out[rkp, r, c] = 0.0
            for r in range(rt):
                for c in range(rs):
                    list1_out[rkp, c, r] = list1_out[kp, r, c]


@kernel(non_polyhedral=True)
def mg_project_maue_leaf_diag_sparse_lir_kernel(
    has_delta_csr: Int, r1_n_comp: Int, stab_alpha: Real, leaf_start: Int,
    n_chunk: Int, max_nb: Int, leaf_starts: Arr[Fin[_n_leaves_d], np.int64],
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],
    aq_starts: Arr[Fin[_n_leaves_d], np.int64],
    aq_ends: Arr[Fin[_n_leaves_d], np.int64],
    aq_xyz: Arr[Fin[_n_aq_d], Fin[3], Real],
    c_row_ptr: Arr[Fin[_n_aq_d + 1], np.int64],
    c_col_idx: Arr[Fin[_n_cnz_d], np.int32], c_v0: Arr[Fin[_n_cnz_d], Real],
    c_v1: Arr[Fin[_n_cnz_d], Real], c_v2: Arr[Fin[_n_cnz_d], Real],
    d_indptr: Arr[Fin[_n_dp_d], np.int32], d_indices: Arr[Fin[_n_dnz_d], np.int32],
    d_data: Arr[Fin[_n_dnz_d], Real], sv_leaf_flat: Arr[Fin[_n_svp_d], Real],
    sv_leaf_offsets: Arr[Fin[_n_leaves_d], np.int64],
    diag_offsets: Arr[Fin[_n_leaves_d], np.int64],
    acc_ws: Arr[Fin[_n_wm_d], Real], diag_out: Arr[Fin[_n_diag_d], Real],
) -> None:
    """Assemble symmetric sparse-curl Maue leaf diagonal blocks."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    for loc_b in range(n_chunk):
        lbo = local_scratch((1,), np.int64)
        b = leaf_start + loc_b
        s0, s1 = leaf_starts[b], leaf_ends[b]
        nb = s1 - s0
        if nb <= 0:
            continue
        mo = diag_offsets[b]
        for z in range(nb * nb):
            diag_out[mo + z] = 0.0
        q0, nq = aq_starts[b], aq_ends[b] - aq_starts[b]
        a0 = loc_b * 3 * max_nb
        a1, a2 = a0 + max_nb, a0 + 2 * max_nb
        if nq > 0:
            for iq in range(nq - 1):
                pt0, pt1 = c_row_ptr[q0 + iq], c_row_ptr[q0 + iq + 1]
                if pt0 >= pt1:
                    continue
                ax, ay, az = (
                    aq_xyz[q0 + iq, 0], aq_xyz[q0 + iq, 1], aq_xyz[q0 + iq, 2],
                )
                for c in range(nb):
                    acc_ws[a0 + c] = 0.0
                    acc_ws[a1 + c] = 0.0
                    acc_ws[a2 + c] = 0.0
                for jq in range(iq + 1, nq):
                    dx = ax - aq_xyz[q0 + jq, 0]
                    dy = ay - aq_xyz[q0 + jq, 1]
                    dz = az - aq_xyz[q0 + jq, 2]
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 <= 1e-28:
                        continue
                    g = inv_4pi / math.sqrt(r2)
                    for ii in csr_segment_for(c_row_ptr, q0 + jq):
                        cs = c_col_idx[ii]
                        acc_ws[a0 + cs] += g * c_v0[ii]
                        acc_ws[a1 + cs] += g * c_v1[ii]
                        acc_ws[a2 + cs] += g * c_v2[ii]
                for it in range(pt0, pt1):
                    mr, v0, v1, v2 = (
                        mo + c_col_idx[it] * nb, c_v0[it], c_v1[it], c_v2[it],
                    )
                    for c in range(nb):
                        diag_out[mr + c] += (
                            v0 * acc_ws[a0 + c] + v1 * acc_ws[a1 + c]
                            + v2 * acc_ws[a2 + c]
                        )
            for r in range(nb):
                drr = mo + r * nb + r
                diag_out[drr] = diag_out[drr] * 2.0
                for c in range(r + 1, nb):
                    drc, dcr = mo + r * nb + c, mo + c * nb + r
                    v = diag_out[drc] + diag_out[dcr]
                    diag_out[drc] = v
                    diag_out[dcr] = v
        if has_delta_csr != 0:
            for i in range(nb):
                gi = s0 + i
                p0, p1 = d_indptr[gi], d_indptr[gi + 1]
                _omg_csr_lb_sub(p0, p1, s0, d_indices, lbo)
                pos, mr = lbo[0], mo + i * nb
                while pos < p1 and d_indices[pos] < s1:
                    diag_out[mr + (d_indices[pos] - s0)] += d_data[pos]
                    pos += 1
        if r1_n_comp > 0 and stab_alpha != 0.0:
            svo = sv_leaf_offsets[b]
            for k in range(r1_n_comp):
                vk = svo + k * nb
                for r in range(nb):
                    vr, mr = stab_alpha * sv_leaf_flat[vk + r], mo + r * nb
                    for c in range(nb):
                        diag_out[mr + c] += vr * sv_leaf_flat[vk + c]
        for i in range(nb):
            for j in range(i + 1, nb):
                dij, dji = mo + i * nb + j, mo + j * nb + i
                avg = 0.5 * (diag_out[dij] + diag_out[dji])
                diag_out[dij] = avg
                diag_out[dji] = avg


@kernel(non_polyhedral=True)
def _omg_lu_trsm_sub(
    n: Int, n_rhs: Int, first_nz: Int, wbase: Int, rbase: Int,
    lu_work: Arr[Fin[_n_ws_nn_d], _T_lir], rhs_arr: Arr[Fin[_n_ws_out_d], _T_lir],
) -> None:
    """In-place forward/backward LU triangular solve ``L U X = RHS``."""
    for i in range(first_nz + 1, n):
        lr, rr = wbase + i * n, rbase + i * n_rhs
        for k in range(first_nz, i):
            lik = lu_work[lr + k]
            if abs(lik) != 0.0:
                kr = rbase + k * n_rhs
                for j in range(n_rhs):
                    rhs_arr[rr + j] -= lik * rhs_arr[kr + j]
    for step in range(n):
        i = n - 1 - step
        ur, rr = wbase + i * n, rbase + i * n_rhs
        for k in range(i + 1, n):
            uik = lu_work[ur + k]
            if abs(uik) != 0.0:
                kr = rbase + k * n_rhs
                for j in range(n_rhs):
                    rhs_arr[rr + j] -= uik * rhs_arr[kr + j]
        id_ = 1.0 / lu_work[ur + i]
        for j in range(n_rhs):
            rhs_arr[rr + j] = rhs_arr[rr + j] * id_


_omg_lu_trsm_sub_c16 = _omg_lu_trsm_sub.specialize(T_lir=np.dtype("<c16"))


@kernel(non_polyhedral=True)
def _mg_batch_lu_core(
    blk_start: Int, n_chunk: Int, blk_sizes: Arr[Fin[_n_blk_d], np.int64],
    in_offsets: Arr[Fin[_n_blk_d], np.int64],
    out_offsets: Arr[Fin[_n_blk_d], np.int64],
    ws_in_offsets: Arr[Fin[_n_chk_d], np.int64],
    ws_piv_offsets: Arr[Fin[_n_chk_d], np.int64],
    in_mats: Arr[Fin[_n_tot_nn_d], _T_lir], lu_work: Arr[Fin[_n_ws_nn_d], _T_lir],
    piv_work: Arr[Fin[_n_ws_n_d], np.int64],
    out_arr: Arr[Fin[_n_tot_out_d], _T_lir],
    status_flags: Arr[Fin[_n_blk_d], np.int32],
    symmetrize: Int,
    own_starts: Arr[Fin[_n_blk_d], np.int64] | None = None,
    own_ends: Arr[Fin[_n_blk_d], np.int64] | None = None,
    ws_out_offsets: Arr[Fin[_n_chk_d], np.int64] | None = None,
    rhs_work: Arr[Fin[_n_ws_out_d], _T_lir] | None = None,
    *,
    is_ras: Const[bool] = False, is_c: Const[bool] = False,
) -> None:
    """Invert variable-size blocks or extract ``inv(A)[o0:o1, :]`` via LU."""
    for loc_b in range(n_chunk):
        fail_b = local_scratch((1,), np.int32)
        b = blk_start + loc_b
        n = blk_sizes[b]
        o0 = own_starts[b] if (is_ras and own_starts is not None) else 0
        o1 = own_ends[b] if (is_ras and own_ends is not None) else n
        n_own = o1 - o0
        if n <= 0 or n_own <= 0:
            status_flags[b] = 0
            continue
        ib, ob = in_offsets[b], out_offsets[b]
        wi = ws_in_offsets[loc_b]
        wo = ws_out_offsets[loc_b] if (is_ras and ws_out_offsets is not None) else 0
        pb = ws_piv_offsets[loc_b]
        if is_ras:
            for i in range(n):
                for j in range(n):
                    lu_work[wi + i * n + j] = in_mats[ib + j * n + i]
        elif symmetrize != 0:
            for i in range(n):
                for j in range(n):
                    lu_work[wi + i * n + j] = 0.5 * (
                        in_mats[ib + i * n + j] + in_mats[ib + j * n + i]
                    )
        else:
            for z in range(n * n):
                lu_work[wi + z] = in_mats[ib + z]
        for i in range(n):
            piv_work[pb + i] = i
        if is_c:
            _omg_lu_factor_sub_c16(n, wi, pb, lu_work, piv_work, fail_b)
        else:
            _omg_lu_factor_sub(n, wi, pb, lu_work, piv_work, fail_b)
        fail = fail_b[0]
        if fail == 0:
            zero = complex(0.0, 0.0) if is_c else 0.0
            one = complex(1.0, 0.0) if is_c else 1.0
            if is_ras and rhs_work is not None:
                for z in range(n * n_own):
                    rhs_work[wo + z] = zero
                fnz = n
                for i in range(n):
                    orr = piv_work[pb + i]
                    if orr >= o0 and orr < o1:
                        rhs_work[wo + i * n_own + (orr - o0)] = one
                        if i < fnz:  # noqa: PLR1730
                            fnz = i
                if is_c:
                    _omg_lu_trsm_sub_c16(n, n_own, fnz, wi, wo, lu_work, rhs_work)
                else:
                    _omg_lu_trsm_sub(n, n_own, fnz, wi, wo, lu_work, rhs_work)
                for c in range(n_own):
                    dr = ob + c * n
                    for i in range(n):
                        val = rhs_work[wo + i * n_own + c]
                        av = abs(val)
                        if av != av or av > 1e300:  # noqa: PLR0124
                            fail = 1
                        out_arr[dr + i] = val
            else:
                for z in range(n * n):
                    out_arr[ob + z] = zero
                for i in range(n):
                    out_arr[ob + i * n + piv_work[pb + i]] = one
                if is_c:
                    _omg_lu_trsm_sub_c16(n, n, 0, wi, ob, lu_work, out_arr)
                else:
                    _omg_lu_trsm_sub(n, n, 0, wi, ob, lu_work, out_arr)
                if symmetrize != 0:
                    for i in range(n):
                        for j in range(i + 1, n):
                            d1, d2 = ob + i * n + j, ob + j * n + i
                            avg = 0.5 * (out_arr[d1] + out_arr[d2])
                            out_arr[d1] = avg
                            out_arr[d2] = avg
        status_flags[b] = fail


mg_batch_invert_blocks_lir_kernel = _mg_batch_lu_core.specialize(
    is_ras=False, own_starts=None, own_ends=None, ws_out_offsets=None,
    rhs_work=None,
)
mg_batch_invert_blocks_lir_kernel.__name__ = "mg_batch_invert_blocks_lir_kernel"
mg_batch_ras_own_rows_lir_kernel = _mg_batch_lu_core.specialize(
    is_ras=True, own_starts=True, own_ends=True, ws_out_offsets=True,
    rhs_work=True,
)
mg_batch_ras_own_rows_lir_kernel.__name__ = "mg_batch_ras_own_rows_lir_kernel"


@kernel(non_polyhedral=True)
def _omg_hh_col_sub(
    m: Int, n_pts: Int, k: Int, mn_off: Int, do_cn2: Int, p0: Int,
    work_ws: Arr[Fin[_n_mn_d], Real], cn2_ws: Arr[Fin[_n_pts_d], Real],
    cn2_orig_ws: Arr[Fin[_n_pts_d], Real], ok_out: Arr[Fin[1], np.int32],
) -> None:
    """Apply Householder reflector on column *k* and optionally update norms."""
    cko, n2 = mn_off + k * m, 0.0
    for i in range(k, m):
        cv = work_ws[cko + i]
        n2 += cv * cv
    nrm = math.sqrt(n2)
    if nrm <= 1e-300:
        ok_out[0] = 0
        return
    al = -nrm if work_ws[cko + k] >= 0.0 else nrm
    iv0 = 1.0 / (work_ws[cko + k] - al)
    work_ws[cko + k] = al
    vn2 = 1.0
    for i in range(k + 1, m):
        vi = work_ws[cko + i] * iv0
        work_ws[cko + i] = vi
        vn2 += vi * vi
    bh = 2.0 / vn2
    for j in range(k + 1, n_pts):
        cjo = mn_off + j * m
        dot = work_ws[cjo + k]
        for i in range(k + 1, m):
            dot += work_ws[cko + i] * work_ws[cjo + i]
        sh = bh * dot
        work_ws[cjo + k] -= sh
        for i in range(k + 1, m):
            work_ws[cjo + i] -= sh * work_ws[cko + i]
        if do_cn2 != 0:
            cjk = work_ws[cjo + k]
            rem = cn2_ws[p0 + j] - cjk * cjk
            if rem <= 1e-6 * cn2_orig_ws[p0 + j]:
                ex = 0.0
                for i in range(k + 1, m):
                    cji = work_ws[cjo + i]
                    ex += cji * cji
                cn2_ws[p0 + j] = ex
            else:
                cn2_ws[p0 + j] = rem
    ok_out[0] = 1


@kernel(non_polyhedral=True)
def _omg_r11_backsub_sub(
    m: Int, n_pts: Int, rank: Int, mn_off: Int,
    work_ws: Arr[Fin[_n_mn_d], Real], t_out_ws: Arr[Fin[_n_mn_d], Real],
    res_rc: Arr[Fin[1], np.int32], res_ldet: Arr[Fin[1], Real],
    res_maxt: Arr[Fin[1], Real],
) -> None:
    """Check ``R11`` conditioning and back-solve ``R11 T = R12``."""
    nrem, md, xd, ld, rc, mt = n_pts - rank, 1e300, 0.0, 0.0, 0, 0.0
    for k in range(rank):
        d = abs(work_ws[mn_off + k * m + k])
        if d < md:  # noqa: PLR1730
            md = d
        if d > xd:  # noqa: PLR1730
            xd = d
        ld += math.log(d if d > 1e-300 else 1e-300)
    if md <= 1e-13 * (xd if xd > 1e-30 else 1e-30):
        rc = 1
    else:
        for j in range(nrem):
            r12 = mn_off + (rank + j) * m
            for step in range(rank):  # pyright: ignore[reportArgumentType]
                i = rank - 1 - step
                acc = work_ws[r12 + i]
                for k in range(i + 1, rank):  # pyright: ignore
                    acc -= (
                        work_ws[mn_off + k * m + i] * t_out_ws[mn_off + k * nrem + j]
                    )
                dg = work_ws[mn_off + i * m + i]
                if abs(dg) <= 1e-300:
                    rc = 1
                    break
                val = acc / dg
                t_out_ws[mn_off + i * nrem + j] = val
                av = abs(val)
                if av > mt:  # noqa: PLR1730
                    mt = av
            if rc != 0:
                break
    res_rc[0] = rc
    res_ldet[0] = ld
    res_maxt[0] = mt


@kernel(non_polyhedral=True)
def _omg_qr_solve_id_sub(
    m: Int, n_pts: Int, rank: Int, mn_off: Int, p0: Int,
    a0_ws: Arr[Fin[_n_mn_d], Real], piv_arr: Arr[Fin[_n_pts_d], np.int64],
    work_ws: Arr[Fin[_n_mn_d], Real], t_out_ws: Arr[Fin[_n_mn_d], Real],
    cn2_ws: Arr[Fin[_n_pts_d], Real], res_rc: Arr[Fin[1], np.int32],
    res_ldet: Arr[Fin[1], Real], res_maxt: Arr[Fin[1], Real],
) -> None:
    """Factor ``A0[:, piv]`` via Householder QR and solve ``R11 T = R12``."""
    ok_b = local_scratch((1,), np.int32)
    for j in range(n_pts):
        sc, dc = mn_off + piv_arr[p0 + j] * m, mn_off + j * m
        for i in range(m):
            work_ws[dc + i] = a0_ws[sc + i]
    rc = 0
    for k in range(rank):
        _omg_hh_col_sub(m, n_pts, k, mn_off, 0, p0, work_ws, cn2_ws, cn2_ws, ok_b)
        if ok_b[0] == 0:
            rc = 1
            break
    if rc == 0:
        _omg_r11_backsub_sub(
            m, n_pts, rank, mn_off, work_ws, t_out_ws, res_rc, res_ldet, res_maxt,
        )
    else:
        res_rc[0] = 1
        res_ldet[0] = -1e300
        res_maxt[0] = 0.0


@kernel(non_polyhedral=True)
def mg_batched_bounded_skel_id_lir_kernel(
    dim: Int, s_deg: Int, n_poly: Int, tol: Real, max_entry: Real, max_rank: Int,
    multi_idx: Arr[Fin[_n_mi_d], np.int32],
    pts_starts: Arr[Fin[_n_box_d], np.int64], pts_ends: Arr[Fin[_n_box_d], np.int64],
    pts_xyz: Arr[Fin[_n_pts_xyz_d], Real], mn_offsets: Arr[Fin[_n_box_d], np.int64],
    a0_ws: Arr[Fin[_n_mn_d], Real], work_ws: Arr[Fin[_n_mn_d], Real],
    t_mat_ws: Arr[Fin[_n_mn_d], Real], t_cand_ws: Arr[Fin[_n_mn_d], Real],
    cn2_ws: Arr[Fin[_n_pts_d], Real], cn2_orig_ws: Arr[Fin[_n_pts_d], Real],
    piv_ws: Arr[Fin[_n_pts_d], np.int64], piv_init_ws: Arr[Fin[_n_pts_d], np.int64],
    cand_piv_ws: Arr[Fin[_n_pts_d], np.int64],
    out_ranks: Arr[Fin[_n_box_d], np.int64],
    out_skel_idx: Arr[Fin[_n_box_d], Fin[_s_cap_d], np.int64],
    interp_offsets: Arr[Fin[_n_box_d], np.int64],
    out_interp: Arr[Fin[_n_interp_d], Real], out_box_max: Arr[Fin[_n_box_d], Real],
) -> None:
    """Compute bounded-entry Strong-RRQR skeleton ID across variable-size boxes."""
    fb = max_entry if max_entry > 1.05 else 1.05
    for b in Fin[_n_box_d]:
        leg = local_scratch((3, 24), Real)
        pmin = local_scratch((3,), Real)
        pmax = local_scratch((3,), Real)
        ctr = local_scratch((3,), Real)
        src = local_scratch((1,), np.int32)
        sld = local_scratch((1,), Real)
        smt = local_scratch((1,), Real)
        p0, p1, ipo = pts_starts[b], pts_ends[b], interp_offsets[b]
        npts = p1 - p0
        out_box_max[b] = 0.0
        if npts <= 0:
            out_ranks[b] = 0
            continue
        if npts == 1 or n_poly <= 0:
            out_ranks[b] = 1
            out_skel_idx[b, 0] = 0
            out_box_max[b] = 1.0
            for i in range(npts):
                out_interp[ipo + i] = 1.0
            continue
        m, mno, xbo = n_poly, mn_offsets[b], p0 * dim
        t_cand_ws[mno] = 0.0
        for a in range(3):
            v0 = pts_xyz[xbo + a] if a < dim else 0.0
            pmin[a] = v0
            pmax[a] = v0
            ctr[a] = 0.0
        for i in range(1, npts):
            for a in range(dim):
                v = pts_xyz[xbo + i * dim + a]
                if v < pmin[a]:  # noqa: PLR1730
                    pmin[a] = v
                if v > pmax[a]:  # noqa: PLR1730
                    pmax[a] = v
        hiso = 1e-12
        for a in range(dim):
            ctr[a] = 0.5 * (pmin[a] + pmax[a])
            h = 0.5 * (pmax[a] - pmin[a])
            if h > hiso:  # noqa: PLR1730
                hiso = h
        ih = 1.0 / hiso
        for j in range(npts):
            xjo = xbo + j * dim
            for a in range(dim):
                xi = (pts_xyz[xjo + a] - ctr[a]) * ih
                leg[a, 0] = 1.0
                if s_deg >= 1:
                    leg[a, 1] = xi
                for k in range(2, s_deg + 1):
                    leg[a, k] = (
                        float(2 * k - 1) * xi * leg[a, k - 1]
                        - float(k - 1) * leg[a, k - 2]
                    ) / float(k)
                for k in range(s_deg + 1):
                    leg[a, k] = leg[a, k] * math.sqrt(0.5 * float(2 * k + 1))
            co, s2 = mno + j * m, 0.0
            for c in range(m):
                val = (
                    leg[0, multi_idx[2 * c]] * leg[1, multi_idx[2 * c + 1]]
                    if dim == 2 else leg[0, multi_idx[3 * c]]
                    * leg[1, multi_idx[3 * c + 1]] * leg[2, multi_idx[3 * c + 2]]
                )
                a0_ws[co + c] = val
                s2 += val * val
            cn2_ws[p0 + j] = s2
            cn2_orig_ws[p0 + j] = s2
            piv_ws[p0 + j] = j
        for z in range(m * npts):
            work_ws[mno + z] = a0_ws[mno + z]
        kmax, kdone = (m if m < npts else npts), 0
        for k in range(kmax):
            bj, bn2 = k, cn2_ws[p0 + k]
            for j in range(k + 1, npts):
                if cn2_ws[p0 + j] > bn2:
                    bn2, bj = cn2_ws[p0 + j], j
            if bj != k:
                c1o, c2o = mno + k * m, mno + bj * m
                for i in range(m):
                    t = work_ws[c1o + i]
                    work_ws[c1o + i] = work_ws[c2o + i]
                    work_ws[c2o + i] = t
                tp = piv_ws[p0 + k]
                piv_ws[p0 + k] = piv_ws[p0 + bj]
                piv_ws[p0 + bj] = tp
                tc = cn2_ws[p0 + k]
                cn2_ws[p0 + k] = cn2_ws[p0 + bj]
                cn2_ws[p0 + bj] = tc
                to = cn2_orig_ws[p0 + k]
                cn2_orig_ws[p0 + k] = cn2_orig_ws[p0 + bj]
                cn2_orig_ws[p0 + bj] = to
            _omg_hh_col_sub(
                m, npts, k, mno, 1, p0, work_ws, cn2_ws, cn2_orig_ws, src,
            )
            if src[0] == 0:
                break
            kdone = k + 1
        r00 = abs(work_ws[mno]) if kdone > 0 else 0.0
        if r00 <= 0.0:
            out_ranks[b] = 1
            out_skel_idx[b, 0] = 0
            out_box_max[b] = 1.0
            for i in range(npts):
                out_interp[ipo + i] = 1.0
            continue
        rank = 0
        for i in range(kdone):
            if abs(work_ws[mno + i * m + i]) > tol * r00:
                rank += 1
        rank = 1 if rank < 1 else rank
        if max_rank > 0 and rank > max_rank:
            rank = max_rank
        rank = _s_cap_d if rank > _s_cap_d else rank
        rank = npts if rank > npts else rank
        rank = m if rank > m else rank
        if rank < npts:
            for j in range(npts):
                piv_init_ws[p0 + j] = piv_ws[p0 + j]
            _omg_r11_backsub_sub(
                m, npts, rank, mno, work_ws, t_mat_ws, src, sld, smt,
            )
            ldc, mt = sld[0], smt[0]
            if src[0] != 0 or mt > fb:
                fi, ifail = 1, src[0]
                while rank >= 1 and rank < npts:
                    nrem = npts - rank
                    if fi == 0:
                        for j in range(npts):
                            piv_ws[p0 + j] = piv_init_ws[p0 + j]
                        _omg_qr_solve_id_sub(
                            m, npts, rank, mno, p0, a0_ws, piv_ws,
                            work_ws, t_mat_ws, cn2_ws, src, sld, smt,
                        )
                        ldc, mt = sld[0], smt[0]
                        if src[0] != 0:
                            rank -= 1
                            continue
                        if mt <= fb:
                            break
                    elif ifail != 0:
                        fi, rank = 0, rank - 1
                        continue
                    fi, swok = 0, 0
                    msw = 4 * rank if 4 * rank > 8 else 8
                    for _sw in range(msw):
                        bi, bj, cmx = 0, 0, 0.0
                        for i in range(rank):  # pyright: ignore[reportArgumentType]
                            tro = mno + i * nrem
                            for j in range(nrem):
                                av = abs(t_mat_ws[tro + j])
                                if av > cmx:
                                    cmx, bi, bj = av, i, j
                        if cmx <= fb:
                            swok, mt = 1, cmx
                            break
                        for j in range(npts):
                            cand_piv_ws[p0 + j] = piv_ws[p0 + j]
                        tp = cand_piv_ws[p0 + bi]
                        cand_piv_ws[p0 + bi] = cand_piv_ws[p0 + rank + bj]
                        cand_piv_ws[p0 + rank + bj] = tp
                        _omg_qr_solve_id_sub(
                            m, npts, rank, mno, p0, a0_ws, cand_piv_ws,
                            work_ws, t_cand_ws, cn2_ws, src, sld, smt,
                        )
                        if src[0] != 0 or sld[0] <= ldc + 1e-10:
                            break
                        for j in range(npts):
                            piv_ws[p0 + j] = cand_piv_ws[p0 + j]
                        for idx in range(rank * nrem):
                            t_mat_ws[mno + idx] = t_cand_ws[mno + idx]
                        ldc, mt = sld[0], smt[0]
                        if mt <= fb:
                            swok = 1
                            break
                    if swok != 0 or mt <= fb:
                        break
                    rank -= 1
        rank = 1 if rank < 1 else rank
        out_ranks[b] = rank
        for z in range(npts * (npts if rank >= npts else rank)):
            out_interp[ipo + z] = 0.0
        if rank >= npts:
            for i in range(npts):
                out_skel_idx[b, i] = i
                out_interp[ipo + i * npts + i] = 1.0
            out_box_max[b] = 1.0
        else:
            for i in range(rank):  # pyright: ignore[reportArgumentType]
                piv = piv_ws[p0 + i]
                out_skel_idx[b, i] = piv
                out_interp[ipo + piv * rank + i] = 1.0
            nrem, bmx = npts - rank, 1.0
            for j in range(nrem):
                dr = ipo + piv_ws[p0 + rank + j] * rank
                for i in range(rank):  # pyright: ignore[reportArgumentType]
                    val = t_mat_ws[mno + i * nrem + j]
                    out_interp[dr + i] = val
                    av = abs(val)
                    if av > bmx:  # noqa: PLR1730
                        bmx = av
            out_box_max[b] = bmx
