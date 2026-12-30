# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Natural-boundary single-RHS PDE List-1 Loopty kernels for batched ``TaylorM2L``.

Every PDE-conforming List-1 operator is authored once as a single-RHS ``@kernel``
and lifted via :meth:`~loopty.Schedule.batch` and :meth:`~loopty.Schedule.split`
(``tail="peel"``), retiring all hand-written ``_tiled``, ``_tail_tiled``, and
``_bscale`` clones.
"""

from __future__ import annotations

from loopty import Arr, Const, Distinct, Fin, kernel, let

from volumential.fmm.taylor_m2l._batch_native_c._kernels_far import (
    _bpairs,
    _bprow,
    _nb_boxes,
    _nb_cases,
    _nb_in,
    _nb_oct,
    _nb_out,
    _nb_out_d,
    _nb_pairs,
    _nb_par,
    _nb_pts,
    _nb_q,
    _nb_rank,
    _nb_src,
    _nb_tgt,
    _T_mat_b,
    _T_out_b,
    _T_val_b,
)


@kernel
def _taylor_parity_matvec_single(
    x: Arr[Fin[_nb_src], Fin[_nb_in], _T_val_b],
    mat_vals: Arr[Fin[_nb_out_d], _bprow, _T_mat_b],
    col_idx: Arr[Fin[_nb_out_d], _bprow, Fin[_nb_in]],
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    out: Arr[Fin[_nb_out], Fin[_nb_out_d], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Single-RHS parity-sparse matvec lifted via ``Schedule.batch``."""
    for b in src_idx.dom:
        sb = src_idx[b]
        db = dst_idx[b]
        for r in mat_vals.dom:
            if not accumulate:
                out[db, r] = 0.0
            for p in mat_vals.dom[r]:
                out[db, r] += mat_vals[r, p] * x[sb, col_idx[r, p]]


@kernel
def _taylor_parity_matvec_bscale_single(
    x: Arr[Fin[_nb_src], Fin[_nb_in], _T_val_b],
    mat_vals: Arr[Fin[_nb_out_d], _bprow, _T_mat_b],
    col_idx: Arr[Fin[_nb_out_d], _bprow, Fin[_nb_in]],
    src_idx: Arr[Fin[_nb_boxes], Fin[_nb_src]],
    dst_idx: Arr[Fin[_nb_boxes], Distinct[Fin[_nb_out]]],
    box_scale: Arr[Fin[_nb_boxes], _T_mat_b],
    out: Arr[Fin[_nb_out], Fin[_nb_out_d], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Single-RHS box-scaled parity-sparse matvec lifted via ``Schedule.batch``."""
    for b in src_idx.dom:
        sb = src_idx[b]
        db = dst_idx[b]
        sc = let(box_scale[b])
        for r in mat_vals.dom:
            if not accumulate:
                out[db, r] = 0.0
            for p in mat_vals.dom[r]:
                out[db, r] += (sc * mat_vals[r, p]) * x[sb, col_idx[r, p]]


@kernel
def _taylor_octant_butterfly_single(
    y_oct: Arr[Fin[_nb_boxes], Fin[_nb_par], Fin[_nb_oct], _T_val_b],
    node_oct_idx: Arr[Fin[_nb_q], Fin[_nb_oct]],
    node_par_signs: Arr[Fin[_nb_q], Fin[_nb_par], _T_mat_b],
    tgt_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Distinct[Fin[_nb_pts]]],
    pot: Arr[Fin[_nb_pts], _T_out_b],
    *,
    accumulate: Const[bool] = False,
):
    """Single-RHS octant butterfly decode & scatter lifted via ``Schedule.batch``."""
    for b in y_oct.dom:
        for q in node_oct_idx.dom:
            gi = tgt_gidx[b, q]
            oi = node_oct_idx[q]
            if not accumulate:
                pot[gi] = 0.0
            for p in node_par_signs.dom[q]:
                pot[gi] += node_par_signs[q, p] * y_oct[b, p, oi]


@kernel
def _taylor_box_disp_mass_single(
    src_act: Arr[Fin[_nb_boxes], Fin[_nb_in], _T_val_b],
    disp_w_src: Arr[Fin[_nb_in], _T_mat_b],
    box_scale: Arr[Fin[_nb_boxes], _T_mat_b],
    out: Arr[Fin[_nb_boxes], _T_out_b],
):
    """Single-RHS per-box displacement mass contraction."""
    for b in out.dom:
        sc = let(box_scale[b])
        out[b] = 0.0
        for m in disp_w_src.dom:
            out[b] += (sc * disp_w_src[m]) * src_act[b, m]


@kernel
def _taylor_add_disp_single(
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    box_disp_mass: Arr[Fin[_nb_src], _T_val_b],
    u_h_col0: Arr[Fin[_nb_tgt], _T_out_b],
):
    """Single-RHS CSR displacement-mass accumulation into ``u_H[:, 0]``."""
    for ti in pair_sbox.dom:
        for p in pair_sbox.dom[ti]:
            u_h_col0[ti] += box_disp_mass[pair_sbox[ti, p]]


@kernel
def _taylor_orbit_pack_single(
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], _T_val_b],
    src_perm: Arr[Fin[_nb_in], Fin[_nb_in]],
    src_sgn: Arr[Fin[_nb_in], _T_mat_b],
    sbox_idx: Arr[Fin[_nb_pairs], Fin[_nb_src]],
    scale: Arr[Fin[_nb_pairs], _T_mat_b],
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], _T_out_b],
):
    """Single-RHS orbit source pack lifted via ``Schedule.batch``."""
    for p in x_packed.dom:
        sc = let(scale[p])
        sb = sbox_idx[p]
        for m in x_packed.dom[p]:
            x_packed[p, m] = (sc * src_sgn[m]) * src_l2[sb, src_perm[m]]


@kernel
def _taylor_orbit_apply_single(
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], _T_val_b],
    t_orb: Arr[Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    tgt_sgn: Arr[Fin[_nb_out_d], _T_mat_b],
    tbox_idx: Arr[Fin[_nb_pairs], Distinct[Fin[_nb_tgt]]],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], _T_out_b],
):
    """Single-RHS orbit/SVD List-1 apply + sign-scaled scatter."""
    for p in tbox_idx.dom:
        tb = tbox_idx[p]
        for h in u_h.dom[tb]:
            ts = let(tgt_sgn[h])
            for m in x_packed.dom[p]:
                u_h[tb, h] += (ts * t_orb[m, h]) * x_packed[p, m]


@kernel
def _taylor_svd_proj_single(
    x_packed: Arr[Fin[_nb_pairs], Fin[_nb_in], _T_val_b],
    u_mat: Arr[Fin[_nb_in], Fin[_nb_rank], _T_mat_b],
    tmp: Arr[Fin[_nb_pairs], Fin[_nb_rank], _T_out_b],
):
    """Single-RHS SVD List-1 projection lifted via ``Schedule.batch`` + ``split``."""
    for p in tmp.dom:
        for r in tmp.dom[p]:
            tmp[p, r] = 0.0
            for m in x_packed.dom[p]:
                tmp[p, r] += u_mat[m, r] * x_packed[p, m]


@kernel
def _taylor_stream_step_single(
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], _T_val_b],
    t_case: Arr[Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    sbox_idx: Arr[Fin[_nb_pairs], Fin[_nb_src]],
    tbox_idx: Arr[Fin[_nb_pairs], Distinct[Fin[_nb_tgt]]],
    scale: Arr[Fin[_nb_pairs], _T_mat_b],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], _T_out_b],
    *,
    accumulate: Const[bool] = True,
):
    """Single-RHS streamed List-1 GEMM lifted via ``Schedule.batch`` + ``split``."""
    for p in tbox_idx.dom:
        sb = sbox_idx[p]
        tb = tbox_idx[p]
        sc = let(scale[p])
        for h in u_h.dom[tb]:
            if not accumulate:
                u_h[tb, h] = 0.0
            for m in t_case.dom:
                u_h[tb, h] += (sc * t_case[m, h]) * src_l2[sb, m]


@kernel
def _taylor_compressed_list1_csr_single(
    src_l2: Arr[Fin[_nb_src], Fin[_nb_in], _T_val_b],
    t_cases: Arr[Fin[_nb_cases], Fin[_nb_in], Fin[_nb_out_d], _T_mat_b],
    pair_sbox: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_src]],
    pair_cid: Arr[Fin[_nb_tgt], _bpairs, Fin[_nb_cases]],
    pair_scale: Arr[Fin[_nb_tgt], _bpairs, _T_mat_b],
    u_h: Arr[Fin[_nb_tgt], Fin[_nb_out_d], _T_out_b],
):
    """Single-RHS compressed List-1 CSR lifted via ``Schedule.batch`` + ``split``."""
    for ti in u_h.dom:
        for h in u_h.dom[ti]:
            u_h[ti, h] = 0.0
            for p in pair_sbox.dom[ti]:
                sb = pair_sbox[ti, p]
                cid = pair_cid[ti, p]
                sc = let(pair_scale[ti, p])
                for m in src_l2.dom[sb]:
                    u_h[ti, h] += (sc * t_cases[cid, m, h]) * src_l2[sb, m]
