# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false, reportGeneralTypeIssues=false
"""Leaf P2M/L2P, Walsh--Hadamard octant butterfly M2M/L2L, and sparse kernels."""

from __future__ import annotations

from loopty import Arr, Const, Distinct, Fin, kernel, reduce_sum

from volumential.fmm.taylor_m2l.kernels._common import (
    T_mat,
    T_out,
    T_val,
    k_par_l2l,
    k_sparse,
    n_boxes,
    n_children,
    n_in_dim,
    n_modes,
    n_orth,
    n_out_boxes,
    n_out_dim,
    n_parents,
    n_pts,
    n_q,
    n_src_boxes,
)


@kernel
def taylor_p2m_volume_kernel(
    src_weights: Arr[Fin[n_pts], T_val],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Fin[n_pts]],
    p2m_mat: Arr[Fin[n_q], Fin[n_modes], T_mat],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    mpole: Arr[Fin[n_out_boxes], Fin[n_modes], T_out],
):
    """Form PDE-compressed Cartesian Taylor multipoles from leaf ``q^3`` weights."""
    for b in box_gidx.dom:
        for m in p2m_mat.dom[0]:
            mpole[dst_idx[b], m] = reduce_sum(
                p2m_mat[q, m] * src_weights[box_gidx[b, q]] for q in p2m_mat.dom
            )


@kernel
def taylor_octant_wh_forward_kernel(
    mpole_child: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    child_ids: Arr[Fin[n_parents], Fin[n_orth], Fin[n_src_boxes]],
    child_valid: Arr[Fin[n_parents], Fin[n_orth], T_mat],
    wh_signs: Arr[Fin[n_orth], Fin[n_orth], T_mat],
    wh_buf: Arr[Fin[n_parents], Fin[n_orth], Fin[n_modes], T_out],
):
    """Apply :math:`2^d`-point :math:`B_d` Walsh--Hadamard butterfly across
    child Taylor multipoles."""
    for p in wh_buf.dom:
        for k in wh_buf.dom[p]:
            for mu in wh_buf.dom[p, k]:
                wh_buf[p, k, mu] = reduce_sum(
                    (wh_signs[k, c] * child_valid[p, c])
                    * mpole_child[child_ids[p, c], mu]
                    for c in child_ids.dom[p]
                )


@kernel
def taylor_m2m_apply_wh_kernel(
    wh_buf: Arr[Fin[n_parents], Fin[n_orth], Fin[n_in_dim], T_val],
    t_m2m: Arr[Fin[n_in_dim], Fin[n_out_dim], T_mat],
    par_xor: Arr[Fin[n_in_dim], Fin[n_out_dim], Fin[n_orth]],
    dst_parent: Arr[Fin[n_parents], Distinct[Fin[n_out_boxes]]],
    mpole_parent: Arr[Fin[n_out_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply canonical ``(+,...,+)`` orthant M2M matrix to Walsh--Hadamard
    modes (supports both square and rectangular per-level adaptive orders)."""
    for p in wh_buf.dom:
        for nu in t_m2m.dom[0]:
            val = reduce_sum(
                t_m2m[mu, nu] * wh_buf[p, par_xor[mu, nu], mu] for mu in t_m2m.dom
            )
            if accumulate:
                mpole_parent[dst_parent[p], nu] += val
            else:
                mpole_parent[dst_parent[p], nu] = val


@kernel
def taylor_l2l_apply_wh_kernel(
    loc_parent: Arr[Fin[n_src_boxes], Fin[n_in_dim], T_val],
    src_parent: Arr[Fin[n_parents], Fin[n_src_boxes]],
    t_l2l_val: Arr[Fin[n_orth], Fin[k_par_l2l], Fin[n_out_dim], T_mat],
    t_l2l_row: Arr[Fin[n_orth], Fin[k_par_l2l], Fin[n_out_dim], Fin[n_in_dim]],
    wh_loc: Arr[Fin[n_parents], Fin[n_orth], Fin[n_out_dim], T_out],
):
    """Project parent local expansions into :math:`2^d` packed orthant
    Walsh--Hadamard sectors (supports rectangular per-level adaptive orders).
    """
    for p in wh_loc.dom:
        for k in wh_loc.dom[p]:
            for mu in wh_loc.dom[p, k]:
                wh_loc[p, k, mu] = reduce_sum(
                    t_l2l_val[k, r, mu]
                    * loc_parent[src_parent[p], t_l2l_row[k, r, mu]]
                    for r in t_l2l_val.dom[k]
                )


@kernel
def taylor_octant_wh_backward_kernel(
    wh_loc: Arr[Fin[n_parents], Fin[n_orth], Fin[n_modes], T_val],
    wh_signs: Arr[Fin[n_orth], Fin[n_orth], T_mat],
    child_parent_idx: Arr[Fin[n_children], Fin[n_parents]],
    child_oct: Arr[Fin[n_children], Fin[n_orth]],
    child_dst: Arr[Fin[n_children], Distinct[Fin[n_out_boxes]]],
    loc_child: Arr[Fin[n_out_boxes], Fin[n_modes], T_out],
):
    """Reconstruct child Taylor local expansions via inverse :math:`2^d`-point
    Walsh--Hadamard."""
    for i in child_dst.dom:
        for mu in loc_child.dom[0]:
            p = child_parent_idx[i]
            c = child_oct[i]
            loc_child[child_dst[i], mu] += reduce_sum(
                wh_signs[k, c] * wh_loc[p, k, mu] for k in wh_signs.dom
            )


@kernel
def taylor_l2p_volume_kernel(
    loc: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    src_idx: Arr[Fin[n_boxes], Fin[n_src_boxes]],
    l2p_mat: Arr[Fin[n_modes], Fin[n_q], T_mat],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_pts], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Evaluate PDE-compressed Cartesian Taylor local expansions at leaf ``q^3``
    nodes.
    """
    for b in src_idx.dom:
        for q in l2p_mat.dom[0]:
            val = reduce_sum(l2p_mat[m, q] * loc[src_idx[b], m] for m in l2p_mat.dom)
            if accumulate:
                pot[box_gidx[b, q]] += val
            else:
                pot[box_gidx[b, q]] = val


# ---------------------------------------------------------------------------
# 2. Sparse Block Apply (Cartesian Axis Swaps & Monomial <-> Fourier Blocks)
# ---------------------------------------------------------------------------


@kernel
def taylor_sparse_apply_kernel(
    inp: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    w_val: Arr[Fin[k_sparse], Fin[n_out_dim], T_mat],
    w_col: Arr[Fin[k_sparse], Fin[n_out_dim], Fin[n_in_dim]],
    scale: T_mat,
    out: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply a packed sparse block matrix (Cartesian axis swaps, C2F, or F2C)."""
    for b in out.dom:
        for r in out.dom[b]:
            val = scale * reduce_sum(
                w_val[k, r] * inp[b, w_col[k, r]] for k in w_val.dom
            )
            if accumulate:
                out[b, r] += val
            else:
                out[b, r] = val
