# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
# pyright: reportGeneralTypeIssues=false
"""Universal SVD M2L, adaptive 2:1 List-3/List-4 CSR, and gather/scatter kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, Const, Distinct, Fin, kernel, let, reduce_sum, scratch
from loopty.math import where

from volumential.fmm.taylor_m2l.kernels import _common as _c


@kernel
def taylor_dense_matvec_kernel(
    inp: Arr[Fin[_c.n_boxes], Fin[_c.n_in_dim], _c.T_val],
    mat_t: Arr[Fin[_c.n_in_dim], Fin[_c.n_out_dim], _c.T_mat],
    scale: _c.T_mat,
    out: Arr[Fin[_c.n_boxes], Fin[_c.n_out_dim], _c.T_out],
    *, accumulate: Const[bool] = False,
):
    """Apply coalesced ``(n_in_dim, n_out_dim)`` projection or lift matrix."""
    for b in out.dom:
        for r in out.dom[b]:
            val = scale * reduce_sum(mat_t[c, r] * inp[b, c] for c in mat_t.dom)
            if accumulate:
                out[b, r] += val
            else:
                out[b, r] = val


@kernel
def taylor_dense_matvec_complex_kernel(
    inp_re: Arr[Fin[_c.n_boxes], Fin[_c.n_in_dim], _c.T_val],
    inp_im: Arr[Fin[_c.n_boxes], Fin[_c.n_in_dim], _c.T_val],
    mat_re_t: Arr[Fin[_c.n_in_dim], Fin[_c.n_out_dim], _c.T_mat],
    mat_im_t: Arr[Fin[_c.n_in_dim], Fin[_c.n_out_dim], _c.T_mat],
    scale: _c.T_mat,
    out_re: Arr[Fin[_c.n_boxes], Fin[_c.n_out_dim], _c.T_out],
    out_im: Arr[Fin[_c.n_boxes], Fin[_c.n_out_dim], _c.T_out],
    *, accumulate: Const[bool] = False,
):
    """Apply coalesced split-complex projection or lift matrix (Helmholtz)."""
    for b in out_re.dom:
        for r in out_re.dom[b]:
            acc = scratch(Fin[2], dtype=_c.T_out)
            acc[0], acc[1] = 0.0, 0.0
            for c in mat_re_t.dom:
                xr, xi = inp_re[b, c], inp_im[b, c]
                mr, mi = mat_re_t[c, r], mat_im_t[c, r]
                acc[0] += mr * xr - mi * xi
                acc[1] += mr * xi + mi * xr
            if accumulate:
                out_re[b, r] += scale * acc[0]
                out_im[b, r] += scale * acc[1]
            else:
                out_re[b, r] = scale * acc[0]
                out_im[b, r] = scale * acc[1]


@kernel
def taylor_svd_m2l_csr_kernel(
    w_src: Arr[Fin[_c.n_src_boxes], Fin[_c.n_rank], _c.T_val],
    c_quad_t: Arr[Fin[_c.n_quad], Fin[_c.n_rank], Fin[_c.n_rank], _c.T_mat],
    u_sx: Arr[Fin[_c.n_rank], _c.T_mat], u_sy: Arr[Fin[_c.n_rank], _c.T_mat],
    v_sx: Arr[Fin[_c.n_rank], _c.T_mat], v_sy: Arr[Fin[_c.n_rank], _c.T_mat],
    cid_qid: Arr[Fin[_c.n_cids], Fin[_c.n_quad]],
    cid_fx: Arr[Fin[_c.n_cids], np.int32], cid_fy: Arr[Fin[_c.n_cids], np.int32],
    pair_sbox: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_src_boxes]],
    pair_cid: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_cids]],
    v_out: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_rank], _c.T_out],
):
    """Apply parity-compressed 32-quadrant SVD M2L cores across real CSR."""
    for t in v_out.dom:
        for ro in v_out.dom[t]:
            usx, usy = let(u_sx[ro]), let(u_sy[ro])
            acc = scratch(Fin[1], dtype=_c.T_out)
            acc[0] = 0.0
            for j in pair_sbox.dom[t]:
                s, c = pair_sbox[t, j], pair_cid[t, j]
                q, fx, fy = cid_qid[c], cid_fx[c] != 0, cid_fy[c] != 0
                u_sgn = where(fx, usx, 1.0) * where(fy, usy, 1.0)
                acc[0] += u_sgn * reduce_sum(
                    c_quad_t[q, ri, ro]
                    * (where(fx, v_sx[ri], 1.0) * where(fy, v_sy[ri], 1.0))
                    * w_src[s, ri]
                    for ri in c_quad_t.dom[q]
                )
            v_out[t, ro] = acc[0]


@kernel
def taylor_svd_m2l_complex_csr_kernel(
    w_re: Arr[Fin[_c.n_src_boxes], Fin[_c.n_rank], _c.T_val],
    w_im: Arr[Fin[_c.n_src_boxes], Fin[_c.n_rank], _c.T_val],
    c_re_t: Arr[Fin[_c.n_quad], Fin[_c.n_rank], Fin[_c.n_rank], _c.T_mat],
    c_im_t: Arr[Fin[_c.n_quad], Fin[_c.n_rank], Fin[_c.n_rank], _c.T_mat],
    u_sx: Arr[Fin[_c.n_rank], _c.T_mat], u_sy: Arr[Fin[_c.n_rank], _c.T_mat],
    v_sx: Arr[Fin[_c.n_rank], _c.T_mat], v_sy: Arr[Fin[_c.n_rank], _c.T_mat],
    cid_qid: Arr[Fin[_c.n_cids], Fin[_c.n_quad]],
    cid_fx: Arr[Fin[_c.n_cids], np.int32], cid_fy: Arr[Fin[_c.n_cids], np.int32],
    pair_sbox: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_src_boxes]],
    pair_cid: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_cids]],
    v_re: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_rank], _c.T_out],
    v_im: Arr[Fin[_c.n_tgt_boxes], Fin[_c.n_rank], _c.T_out],
):
    """Apply parity-compressed 32-quadrant split-complex SVD M2L cores."""
    for t in v_re.dom:
        for ro in v_re.dom[t]:
            usx, usy = let(u_sx[ro]), let(u_sy[ro])
            acc = scratch(Fin[2], dtype=_c.T_out)
            acc[0], acc[1] = 0.0, 0.0
            for j in pair_sbox.dom[t]:
                s, c = pair_sbox[t, j], pair_cid[t, j]
                q, fx, fy = cid_qid[c], cid_fx[c] != 0, cid_fy[c] != 0
                u_sgn = where(fx, usx, 1.0) * where(fy, usy, 1.0)
                sub = scratch(Fin[2], dtype=_c.T_out)
                sub[0], sub[1] = 0.0, 0.0
                for ri in c_re_t.dom[q]:
                    vs = where(fx, v_sx[ri], 1.0) * where(fy, v_sy[ri], 1.0)
                    wr, wi = vs * w_re[s, ri], vs * w_im[s, ri]
                    cr, ci = c_re_t[q, ri, ro], c_im_t[q, ri, ro]
                    sub[0] += cr * wr - ci * wi
                    sub[1] += cr * wi + ci * wr
                acc[0] += u_sgn * sub[0]
                acc[1] += u_sgn * sub[1]
            v_re[t, ro], v_im[t, ro] = acc[0], acc[1]


@kernel
def taylor_list34_csr_kernel(
    x_src: Arr[Fin[_c.n_src_boxes], Fin[_c.n_in_dim], _c.T_val],
    case_mats_t: Arr[Fin[_c.n_cases], Fin[_c.n_in_dim], Fin[_c.n_out_dim], _c.T_mat],
    pair_sbox: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_src_boxes]],
    pair_case: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_cases]],
    pair_scale: Arr[Fin[_c.n_tgt_boxes], _c.pairs, _c.T_mat],
    dst_idx: Arr[Fin[_c.n_tgt_boxes], Distinct[Fin[_c.n_out_boxes]]],
    y_out: Arr[Fin[_c.n_out_boxes], Fin[_c.n_out_dim], _c.T_out],
    *, accumulate: Const[bool] = False,
):
    """Apply canonical 2:1 adaptive List-3 M2P or List-4 P2L CSR operators."""
    for t in pair_sbox.dom:
        for r in y_out.dom[0]:
            val = reduce_sum(
                pair_scale[t, j] * case_mats_t[pair_case[t, j], c, r]
                * x_src[pair_sbox[t, j], c]
                for j in pair_sbox.dom[t] for c in x_src.dom[0]
            )
            if accumulate:
                y_out[dst_idx[t], r] += val
            else:
                y_out[dst_idx[t], r] = val


@kernel
def taylor_list34_csr_cpu_kernel(
    x_src: Arr[Fin[_c.n_src_boxes], Fin[_c.n_in_dim], _c.T_val],
    case_mats_t: Arr[Fin[_c.n_cases], Fin[_c.n_in_dim], Fin[_c.n_out_dim], _c.T_mat],
    pair_sbox: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_src_boxes]],
    pair_case: Arr[Fin[_c.n_tgt_boxes], _c.pairs, Fin[_c.n_cases]],
    pair_scale: Arr[Fin[_c.n_tgt_boxes], _c.pairs, _c.T_mat],
    dst_idx: Arr[Fin[_c.n_tgt_boxes], Distinct[Fin[_c.n_out_boxes]]],
    y_out: Arr[Fin[_c.n_out_boxes], Fin[_c.n_out_dim], _c.T_out],
    *, accumulate: Const[bool] = False,
):
    """Unit-stride AXPY CPU variant of List-3 M2P / List-4 P2L CSR."""
    for t in pair_sbox.dom:
        dt = dst_idx[t]
        if not accumulate:
            for r in y_out.dom[0]:
                y_out[dt, r] = 0.0
        for j in pair_sbox.dom[t]:
            s, cid, sc = pair_sbox[t, j], pair_case[t, j], pair_scale[t, j]
            for c in x_src.dom[0]:
                xv = let(sc * x_src[s, c])
                for r in y_out.dom[0]:
                    y_out[dt, r] += case_mats_t[cid, c, r] * xv


@kernel
def taylor_gather_box_weights_kernel(
    src_weights: Arr[Fin[_c.n_pts], _c.T_val],
    box_gidx: Arr[Fin[_c.n_boxes], Fin[_c.n_q], Fin[_c.n_pts]],
    x_src: Arr[Fin[_c.n_boxes], Fin[_c.n_q], _c.T_out],
):
    """Gather canonical quadrature weights for active List-4 source boxes."""
    for b in x_src.dom:
        for q in x_src.dom[b]:
            x_src[b, q] = src_weights[box_gidx[b, q]]


@kernel
def taylor_scatter_box_pot_kernel(
    y_box: Arr[Fin[_c.n_boxes], Fin[_c.n_q], _c.T_val],
    box_gidx: Arr[Fin[_c.n_boxes], Fin[_c.n_q], Distinct[Fin[_c.n_pts]]],
    pot: Arr[Fin[_c.n_pts], _c.T_out], *, accumulate: Const[bool] = True,
):
    """Scatter canonical per-box potentials into tree-ordered targets."""
    for b in y_box.dom:
        for q in y_box.dom[b]:
            if accumulate:
                pot[box_gidx[b, q]] += y_box[b, q]
            else:
                pot[box_gidx[b, q]] = y_box[b, q]
