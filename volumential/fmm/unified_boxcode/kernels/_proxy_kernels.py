# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportInvalidTypeArguments=false
"""Dim-generic Chebyshev anterp/interp, orbit gather/scatter, and GEMM kernels."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Distinct, Fin, Nat, kernel, let, reduce_sum, scratch

from volumential.fmm.unified_boxcode.kernels._common import (
    T_val,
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


def _ant_nd_term(
    px: Any,
    py: Any,
    pz: Any,
    cx: Any,
    cy: Any,
    cz: Any,
    wp: Any,
    inv_half_h: Any,
    ix: Any,
    iy: Any,
    iz: Any,
    q_ord: int,
    dim: int,
) -> Any:
    """Single d-dimensional point contribution to Chebyshev mode ``(ix, iy, iz)``."""
    prod = wp * _select_cheb(_cheb_tuple(let((px - cx) * inv_half_h), q_ord), ix)
    if dim >= 2:
        prod = prod * _select_cheb(
            _cheb_tuple(let((py - cy) * inv_half_h), q_ord), iy
        )
    if dim >= 3:
        prod = prod * _select_cheb(
            _cheb_tuple(let((pz - cz) * inv_half_h), q_ord), iz
        )
    return prod


@kernel
def unified_anterpolate_kernel(
    pts: Arr[Fin[3], Fin[n_pts], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    box_centers: Arr[Fin[3], Fin[n_boxes], T_val],
    modes: Arr[Fin[3], Fin[n_modes], Fin[q_ord]],
    inv_half_h: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    *,
    dim: Const[int] = 3,
    q_ord: Const[int] = 4,
):
    """Dim-generic 1D/2D/3D point-to-Chebyshev-mode anterpolation."""
    for b in q_out.dom:
        cx, cy, cz = box_centers[0, b], box_centers[1, b], box_centers[2, b]
        for m in q_out.dom[b]:
            ix, iy, iz = modes[0, m], modes[1, m], modes[2, m]
            q_out[b, m] = reduce_sum(
                _ant_nd_term(
                    pts[0, box_pids[b, lp]],
                    pts[1, box_pids[b, lp]],
                    pts[2, box_pids[b, lp]],
                    cx,
                    cy,
                    cz,
                    weights[b, lp],
                    inv_half_h,
                    ix,
                    iy,
                    iz,
                    q_ord,
                    dim,
                )
                for lp in weights.dom[b]
            )


@kernel
def unified_interpolate_kernel(
    pts: Arr[Fin[3], Fin[n_pts], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    box_centers: Arr[Fin[3], Fin[n_boxes], T_val],
    modes: Arr[Fin[3], Fin[n_modes], Fin[q_ord]],
    inv_half_h: T_val,
    k_smooth_zero: T_val,
    u_modes_t: Arr[Fin[n_modes], Fin[n_boxes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
    *,
    dim: Const[int] = 3,
    q_ord: Const[int] = 4,
):
    """Dim-generic 1D/2D/3D Chebyshev-mode-to-point interpolation."""
    for b in pot_out.dom:
        cx, cy, cz = box_centers[0, b], box_centers[1, b], box_centers[2, b]
        for lp in pot_out.dom[b]:
            pid = box_pids[b, lp]
            tx = _cheb_tuple(let((pts[0, pid] - cx) * inv_half_h), q_ord)
            if dim == 1:
                pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                    u_modes_t[m, b] * _select_cheb(tx, modes[0, m])
                    for m in u_modes_t.dom
                )
            elif dim == 2:
                ty = _cheb_tuple(let((pts[1, pid] - cy) * inv_half_h), q_ord)
                pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                    u_modes_t[m, b]
                    * _select_cheb(tx, modes[0, m])
                    * _select_cheb(ty, modes[1, m])
                    for m in u_modes_t.dom
                )
            else:
                ty = _cheb_tuple(let((pts[1, pid] - cy) * inv_half_h), q_ord)
                tz = _cheb_tuple(let((pts[2, pid] - cz) * inv_half_h), q_ord)
                pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                    u_modes_t[m, b]
                    * _select_cheb(tx, modes[0, m])
                    * _select_cheb(ty, modes[1, m])
                    * _select_cheb(tz, modes[2, m])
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
def unified_anterpolate_tab_c_kernel(
    tabs: Arr[Fin[3], Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    modes: Arr[Fin[3], Fin[n_modes], Fin[q_ord]],
    zero: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    *,
    dim: Const[int] = 3,
):
    """Dim-generic tabulated Native-C 1D/2D/3D modal anterpolation."""
    for b in q_out.dom:
        for m0 in q_out.dom[b]:
            q_out[b, m0] = zero
        for lp in weights.dom[b]:
            pid, wp = box_pids[b, lp], weights[b, lp]
            for m in q_out.dom[b]:
                if dim == 1:
                    q_out[b, m] += wp * tabs[0, pid, modes[0, m]]
                elif dim == 2:
                    q_out[b, m] += (
                        wp * tabs[0, pid, modes[0, m]] * tabs[1, pid, modes[1, m]]
                    )
                else:
                    q_out[b, m] += (
                        wp
                        * tabs[0, pid, modes[0, m]]
                        * tabs[1, pid, modes[1, m]]
                        * tabs[2, pid, modes[2, m]]
                    )


@kernel
def unified_interpolate_tab_c_kernel(
    tabs: Arr[Fin[3], Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    modes: Arr[Fin[3], Fin[n_modes], Fin[q_ord]],
    k_smooth_zero: T_val,
    u_modes: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
    *,
    dim: Const[int] = 3,
):
    """Dim-generic tabulated Native-C 1D/2D/3D modal interpolation."""
    for b in pot_out.dom:
        for lp in pot_out.dom[b]:
            pid = box_pids[b, lp]
            if dim == 1:
                pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                    u_modes[b, m] * tabs[0, pid, modes[0, m]] for m in u_modes.dom[b]
                )
            elif dim == 2:
                pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                    u_modes[b, m]
                    * tabs[0, pid, modes[0, m]]
                    * tabs[1, pid, modes[1, m]]
                    for m in u_modes.dom[b]
                )
            else:
                pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                    u_modes[b, m]
                    * tabs[0, pid, modes[0, m]]
                    * tabs[1, pid, modes[1, m]]
                    * tabs[2, pid, modes[2, m]]
                    for m in u_modes.dom[b]
                )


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


unified_anterpolate_1d_kernel = unified_anterpolate_kernel.specialize(dim=1)
unified_anterpolate_2d_kernel = unified_anterpolate_kernel.specialize(dim=2)
unified_anterpolate_3d_kernel = unified_anterpolate_kernel.specialize(dim=3)
unified_interpolate_1d_kernel = unified_interpolate_kernel.specialize(dim=1)
unified_interpolate_2d_kernel = unified_interpolate_kernel.specialize(dim=2)
unified_interpolate_3d_kernel = unified_interpolate_kernel.specialize(dim=3)
unified_anterpolate_1d_tab_c_kernel = unified_anterpolate_tab_c_kernel.specialize(
    dim=1
)
unified_anterpolate_2d_tab_c_kernel = unified_anterpolate_tab_c_kernel.specialize(
    dim=2
)
unified_anterpolate_3d_tab_c_kernel = unified_anterpolate_tab_c_kernel.specialize(
    dim=3
)
unified_interpolate_1d_tab_c_kernel = unified_interpolate_tab_c_kernel.specialize(
    dim=1
)
unified_interpolate_2d_tab_c_kernel = unified_interpolate_tab_c_kernel.specialize(
    dim=2
)
unified_interpolate_3d_tab_c_kernel = unified_interpolate_tab_c_kernel.specialize(
    dim=3
)
