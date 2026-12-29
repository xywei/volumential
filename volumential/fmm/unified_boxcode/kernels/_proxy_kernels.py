# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Chebyshev anterpolation/interpolation, orbit gather/scatter, and GEMM kernels."""

from __future__ import annotations

from loopty import Arr, Const, Distinct, Fin, Nat, kernel, let, reduce_sum, scratch

from volumential.fmm.unified_boxcode.kernels._common import (
    T_val,
    _ant_1d_term,
    _ant_2d_term,
    _ant_3d_term,
    _cheb_tuple,
    _select_cheb,
    bpts,
    n_blk,
    n_boxes,
    n_k,
    n_m,
    n_modes,
    n_n,
    n_pairs,
    n_pts,
    q_ord,
    tile_m,
)


@kernel
def unified_anterpolate_1d_kernel(
    pts_x: Arr[Fin[n_boxes], bpts, T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_centers: Arr[Fin[n_boxes], Fin[1], T_val],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    inv_half_h: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    *,
    q_ord: Const[int] = 4,
):
    """Anterpolate 1D point charges onto leaf Chebyshev modes ``T_0..T_{q-1}``."""
    for b in q_out.dom:
        cx = box_centers[b, 0]
        for m in q_out.dom[b]:
            ix = mode_ix[m]
            q_out[b, m] = reduce_sum(
                _ant_1d_term(pts_x[b, lp], cx, weights[b, lp], inv_half_h, ix, q_ord)
                for lp in pts_x.dom[b]
            )


@kernel
def unified_interpolate_1d_kernel(
    pts_x: Arr[Fin[n_boxes], bpts, T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_cx: Arr[Fin[n_boxes], T_val],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    inv_half_h: T_val,
    k_smooth_zero: T_val,
    u_modes_t: Arr[Fin[n_modes], Fin[n_boxes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
    *,
    q_ord: Const[int] = 4,
):
    """Interpolate 1D leaf Chebyshev modal potentials back to target points."""
    for b in pot_out.dom:
        cx = box_cx[b]
        for lp in pot_out.dom[b]:
            xi = let((pts_x[b, lp] - cx) * inv_half_h)
            tx = _cheb_tuple(xi, q_ord)
            pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                u_modes_t[m, b] * _select_cheb(tx, mode_ix[m]) for m in u_modes_t.dom
            )


@kernel
def unified_anterpolate_2d_kernel(
    pts_x: Arr[Fin[n_boxes], bpts, T_val],
    pts_y: Arr[Fin[n_boxes], bpts, T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_centers: Arr[Fin[n_boxes], Fin[2], T_val],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    inv_half_h: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    *,
    q_ord: Const[int] = 4,
):
    """Anterpolate 2D point charges onto leaf Chebyshev ball modes."""
    for b in q_out.dom:
        cx = box_centers[b, 0]
        cy = box_centers[b, 1]
        for m in q_out.dom[b]:
            ix = mode_ix[m]
            iy = mode_iy[m]
            q_out[b, m] = reduce_sum(
                _ant_2d_term(
                    pts_x[b, lp],
                    pts_y[b, lp],
                    cx,
                    cy,
                    weights[b, lp],
                    inv_half_h,
                    ix,
                    iy,
                    q_ord,
                )
                for lp in pts_x.dom[b]
            )


@kernel
def unified_interpolate_2d_kernel(
    pts_x: Arr[Fin[n_boxes], bpts, T_val],
    pts_y: Arr[Fin[n_boxes], bpts, T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_cx: Arr[Fin[n_boxes], T_val],
    box_cy: Arr[Fin[n_boxes], T_val],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    inv_half_h: T_val,
    k_smooth_zero: T_val,
    u_modes_t: Arr[Fin[n_modes], Fin[n_boxes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
    *,
    q_ord: Const[int] = 4,
):
    """Interpolate 2D leaf Chebyshev modal potentials back to target points."""
    for b in pot_out.dom:
        cx = box_cx[b]
        cy = box_cy[b]
        for lp in pot_out.dom[b]:
            xi = let((pts_x[b, lp] - cx) * inv_half_h)
            yi = let((pts_y[b, lp] - cy) * inv_half_h)
            tx = _cheb_tuple(xi, q_ord)
            ty = _cheb_tuple(yi, q_ord)
            pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                u_modes_t[m, b]
                * _select_cheb(tx, mode_ix[m])
                * _select_cheb(ty, mode_iy[m])
                for m in u_modes_t.dom
            )


@kernel
def unified_anterpolate_3d_kernel(
    pts_x: Arr[Fin[n_boxes], bpts, T_val],
    pts_y: Arr[Fin[n_boxes], bpts, T_val],
    pts_z: Arr[Fin[n_boxes], bpts, T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_centers: Arr[Fin[n_boxes], Fin[3], T_val],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iz: Arr[Fin[n_modes], Fin[q_ord]],
    inv_half_h: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    *,
    q_ord: Const[int] = 4,
):
    """Anterpolate 3D point charges onto leaf Chebyshev ball modes."""
    for b in q_out.dom:
        cx = box_centers[b, 0]
        cy = box_centers[b, 1]
        cz = box_centers[b, 2]
        for m in q_out.dom[b]:
            ix = mode_ix[m]
            iy = mode_iy[m]
            iz = mode_iz[m]
            q_out[b, m] = reduce_sum(
                _ant_3d_term(
                    pts_x[b, lp],
                    pts_y[b, lp],
                    pts_z[b, lp],
                    cx,
                    cy,
                    cz,
                    weights[b, lp],
                    inv_half_h,
                    ix,
                    iy,
                    iz,
                    q_ord,
                )
                for lp in pts_x.dom[b]
            )


@kernel
def unified_interpolate_3d_kernel(
    pts_x: Arr[Fin[n_boxes], bpts, T_val],
    pts_y: Arr[Fin[n_boxes], bpts, T_val],
    pts_z: Arr[Fin[n_boxes], bpts, T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_cx: Arr[Fin[n_boxes], T_val],
    box_cy: Arr[Fin[n_boxes], T_val],
    box_cz: Arr[Fin[n_boxes], T_val],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iz: Arr[Fin[n_modes], Fin[q_ord]],
    inv_half_h: T_val,
    k_smooth_zero: T_val,
    u_modes_t: Arr[Fin[n_modes], Fin[n_boxes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
    *,
    q_ord: Const[int] = 4,
):
    """Interpolate 3D leaf Chebyshev modal potentials back to target points."""
    for b in pot_out.dom:
        cx = box_cx[b]
        cy = box_cy[b]
        cz = box_cz[b]
        for lp in pot_out.dom[b]:
            xi = let((pts_x[b, lp] - cx) * inv_half_h)
            yi = let((pts_y[b, lp] - cy) * inv_half_h)
            zi = let((pts_z[b, lp] - cz) * inv_half_h)
            tx = _cheb_tuple(xi, q_ord)
            ty = _cheb_tuple(yi, q_ord)
            tz = _cheb_tuple(zi, q_ord)
            pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                u_modes_t[m, b]
                * _select_cheb(tx, mode_ix[m])
                * _select_cheb(ty, mode_iy[m])
                * _select_cheb(tz, mode_iz[m])
                for m in u_modes_t.dom
            )


@kernel
def unified_cheb_table_1d_kernel(
    pts_ax: Arr[Fin[n_pts], T_val],
    box_c_ax: Arr[Fin[n_boxes], T_val],
    pt_box: Arr[Fin[n_pts], Fin[n_boxes]],
    inv_half_h: T_val,
    one: T_val,
    two: T_val,
    t_out: Arr[Fin[n_pts], Fin[q_ord], T_val],
    *,
    q_ord: Const[int] = 4,
):
    """Evaluate 1D Chebyshev basis ``T_0..T_{q-1}`` once per point."""
    for i in t_out.dom:
        xi = (pts_ax[i] - box_c_ax[pt_box[i]]) * inv_half_h
        t_out[i, 0] = one
        if q_ord > 1:
            t_out[i, 1] = xi
        for k in range(2, q_ord):
            t_out[i, k] = two * xi * t_out[i, k - 1] - t_out[i, k - 2]


@kernel
def unified_anterpolate_1d_tab_c_kernel(
    tx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    zero: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Fast 1-recurrence-per-point Native-C 1D modal anterpolation."""
    for b in q_out.dom:
        for m0 in q_out.dom[b]:
            q_out[b, m0] = zero
        for lp in weights.dom[b]:
            pid = box_pids[b, lp]
            wp = weights[b, lp]
            for m in q_out.dom[b]:
                q_out[b, m] += wp * tx[pid, mode_ix[m]]


@kernel
def unified_interpolate_1d_tab_c_kernel(
    tx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    k_smooth_zero: T_val,
    u_modes: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
):
    """Fast 1-recurrence-per-point Native-C 1D modal interpolation."""
    for b in pot_out.dom:
        for lp in pot_out.dom[b]:
            pid = box_pids[b, lp]
            pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                u_modes[b, m] * tx[pid, mode_ix[m]] for m in u_modes.dom[b]
            )


@kernel
def unified_anterpolate_2d_tab_c_kernel(
    tx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    ty: Arr[Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    zero: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Fast 1-recurrence-per-point Native-C 2D modal anterpolation."""
    for b in q_out.dom:
        for m0 in q_out.dom[b]:
            q_out[b, m0] = zero
        for lp in weights.dom[b]:
            pid = box_pids[b, lp]
            wp = weights[b, lp]
            for m in q_out.dom[b]:
                q_out[b, m] += wp * tx[pid, mode_ix[m]] * ty[pid, mode_iy[m]]


@kernel
def unified_interpolate_2d_tab_c_kernel(
    tx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    ty: Arr[Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    k_smooth_zero: T_val,
    u_modes: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
):
    """Fast 1-recurrence-per-point Native-C 2D modal interpolation."""
    for b in pot_out.dom:
        for lp in pot_out.dom[b]:
            pid = box_pids[b, lp]
            pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                u_modes[b, m] * tx[pid, mode_ix[m]] * ty[pid, mode_iy[m]]
                for m in u_modes.dom[b]
            )


@kernel
def unified_anterpolate_3d_tab_c_kernel(
    tx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    ty: Arr[Fin[n_pts], Fin[q_ord], T_val],
    tz: Arr[Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iz: Arr[Fin[n_modes], Fin[q_ord]],
    zero: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Fast 1-recurrence-per-point Native-C 3D modal anterpolation."""
    for b in q_out.dom:
        for m0 in q_out.dom[b]:
            q_out[b, m0] = zero
        for lp in weights.dom[b]:
            pid = box_pids[b, lp]
            wp = weights[b, lp]
            for m in q_out.dom[b]:
                q_out[b, m] += (
                    wp
                    * tx[pid, mode_ix[m]]
                    * ty[pid, mode_iy[m]]
                    * tz[pid, mode_iz[m]]
                )


@kernel
def unified_interpolate_3d_tab_c_kernel(
    tx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    ty: Arr[Fin[n_pts], Fin[q_ord], T_val],
    tz: Arr[Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iz: Arr[Fin[n_modes], Fin[q_ord]],
    k_smooth_zero: T_val,
    u_modes: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
):
    """Fast 1-recurrence-per-point Native-C 3D modal interpolation."""
    for b in pot_out.dom:
        for lp in pot_out.dom[b]:
            pid = box_pids[b, lp]
            pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                u_modes[b, m]
                * tx[pid, mode_ix[m]]
                * ty[pid, mode_iy[m]]
                * tz[pid, mode_iz[m]]
                for m in u_modes.dom[b]
            )


# ---------------------------------------------------------------------------
# 2. B_d Canonical Orbit Gather / Scatter & Dense / Register-Tiled GEMM
# ---------------------------------------------------------------------------


@kernel
def unified_orbit_gather_kernel(
    q_in: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    sbox_idx: Arr[Fin[n_pairs], Fin[n_boxes]],
    perm: Arr[Fin[n_modes], Fin[n_modes]],
    sgn: Arr[Fin[n_modes], T_val],
    x_pack: Arr[Fin[n_pairs], Fin[n_modes], T_val],
):
    """Gather, permute, and sign-flip source modes for a :math:`B_d` orbit."""
    for p in x_pack.dom:
        sb = sbox_idx[p]
        for m in x_pack.dom[p]:
            x_pack[p, m] = sgn[m] * q_in[sb, perm[m]]


@kernel
def unified_orbit_scatter_kernel(
    y_pack: Arr[Fin[n_pairs], Fin[n_modes], T_val],
    tbox_idx: Arr[Fin[n_pairs], Distinct[Fin[n_boxes]]],
    inv_perm: Arr[Fin[n_modes], Fin[n_modes]],
    inv_sgn: Arr[Fin[n_modes], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Unpermute, sign-flip, and accumulate target modes for a :math:`B_d` orbit."""
    for p in y_pack.dom:
        tb = tbox_idx[p]
        for m in y_pack.dom[p]:
            u_out[tb, m] += inv_sgn[m] * y_pack[p, inv_perm[m]]


@kernel
def unified_dense_gemm_kernel(
    mat_a: Arr[Fin[n_m], Fin[n_k], T_val],
    mat_b: Arr[Fin[n_k], Fin[n_n], T_val],
    mat_c: Arr[Fin[n_m], Fin[n_n], T_val],
):
    """Portable 2D dense matrix multiplication ``C = A @ B``."""
    for m in mat_c.dom:
        for n in mat_c.dom[m]:
            mat_c[m, n] = reduce_sum(mat_a[m, k] * mat_b[k, n] for k in mat_b.dom)


@kernel
def unified_tiled_gemm_c_kernel(
    n_gn: Nat,
    mat_a: Arr[Fin[n_blk], Fin[tile_m], Fin[n_k], T_val],
    mat_b: Arr[Fin[n_k], Fin[n_n], T_val],
    mat_c: Arr[Fin[n_blk], Fin[tile_m], Fin[n_n], T_val],
    *,
    tile_m: Const[int] = 2,
    tile_n: Const[int] = 4,
):
    """Register-tiled AVX-512 GEMM for batched :math:`B_d` smooth List 1."""
    for g in mat_c.dom:
        for gn in Fin[n_gn]:
            if gn * tile_n + tile_n <= n_n:
                acc = scratch((tile_m, tile_n), dtype=T_val)
                for mi0 in acc.dom:
                    for ni0 in acc.dom[mi0]:
                        acc[mi0, ni0] = 0.0
                for k in mat_b.dom:
                    for mi in acc.dom:
                        av = mat_a[g, mi, k]
                        for ni in acc.dom[mi]:
                            acc[mi, ni] += av * mat_b[k, gn * tile_n + ni]
                for mi1 in acc.dom:
                    for ni1 in acc.dom[mi1]:
                        mat_c[g, mi1, gn * tile_n + ni1] = acc[mi1, ni1]
