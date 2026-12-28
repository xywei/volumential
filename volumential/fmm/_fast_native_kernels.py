# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels replacing the raw C99 harness in ``fast_native_fmm``.

Provides multi-target (Native-C, OpenCL, WebAssembly), precision-generic
(``float32``/``float64``), and dimension-generic (1D--3D) Loopty ``@kernel``
definitions and checked :class:`~loopty.Schedule` builders for:

1. Uniform-grid particle binning and SoA coordinate permutation
   (:func:`grid_bin_particles_kernel`, :func:`gather_coords_perm_kernel`),
2. Tiled SIMD direct summation and List-1 P2P for Laplace and Yukawa
   (:func:`direct_eval_tiled_kernel`, :func:`p2p_tiled_laplace_kernel`,
   :func:`p2p_tiled_yukawa_ss_kernel`, :func:`p2p_tiled_yukawa_exact_kernel`),
3. :math:`B_3` source gather, race-free ``Distinct`` target scatter-add, and
   :math:`2^d`-parity octant butterfly decode
   (:func:`b3_gather_src_kernel`, :func:`b3_gather_src_signed_kernel`,
   :func:`b3_scatter_add_kernel`, :func:`b3_scatter_add_signed_kernel`,
   :func:`b3_scatter_add_perm_kernel`, :func:`octant_decode_kernel`), and
4. :math:`O(p^2)` Schmidt solid-harmonic ``P2M`` and ``L2P`` with overflow-free
   continued-fraction modified spherical Bessel evaluation for Yukawa
   (:func:`p2m_schmidt_3d_kernel`, :func:`l2p_schmidt_3d_kernel`).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import cast, exp, floor, fmax, fmin, sinh, sqrt, where

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


#: Fixed SIMD tile width for direct summation and List-1 P2P kernels.
P2P_TILE_WIDTH: int = 16

#: Degree-10 Taylor coefficients for scaling-and-squaring ``exp(y)``
#: on ``|y| <= 0.125``.
_EXP_HORNER_C10: tuple[float, ...] = (
    1.0 / 3628800.0,
    1.0 / 362880.0,
    1.0 / 40320.0,
    1.0 / 5040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
    1.0,
    1.0,
)

(
    _n_pts_fn,
    _ndim_fn,
    _n_boxes_fn,
    _n_pairs_fn,
    _m_src_fn,
    _m_out_fn,
    _n_par_fn,
    _n_oct_fn,
    _n_q_fn,
    _n_stiles_fn,
    _n_ttiles_fn,
    _n_leaves_fn,
    _n_ord_fn,
    _n_ord1_fn,
    _n_sh_fn,
    _n_mil_fn,
) = dims(
    "n_pts_fn ndim_fn n_boxes_fn n_pairs_fn m_src_fn m_out_fn "
    "n_par_fn n_oct_fn n_q_fn n_stiles_fn n_ttiles_fn "
    "n_leaves_fn n_ord_fn n_ord1_fn n_sh_fn n_mil_fn"
)
_tile_nbrs_fn = Ragged("tile_nbrs_fn")
_leaf_pts_fn = Ragged("leaf_pts_fn")
_T_fn = DType("T_fn")


# ---------------------------------------------------------------------------
# 1. Dimension-generic (1D--3D) grid binning & SoA coordinate gather
# ---------------------------------------------------------------------------


@kernel
def grid_bin_particles_kernel(
    coords: Arr[Fin[_ndim_fn], Fin[_n_pts_fn], _T_fn],  # pyright: ignore
    origin: Arr[Fin[_ndim_fn], _T_fn],  # pyright: ignore
    inv_h: _T_fn,  # pyright: ignore
    nb: np.int32,  # pyright: ignore
    nb_m1_f: _T_fn,  # pyright: ignore
    cell_of_pt: Arr[Fin[_n_pts_fn], np.int32],  # pyright: ignore
    *,
    ndim: Const[int] = 3,  # pyright: ignore
):
    """Map ``(ndim, n)`` coordinates to lexicographic grid cell indices (1D--3D)."""
    for i in cell_of_pt.dom:
        c0 = let(
            cast(
                fmax(0.0, fmin(nb_m1_f, floor((coords[0, i] - origin[0]) * inv_h))),
                np.int32,
            )
        )
        if ndim == 1:
            cell_of_pt[i] = c0
        elif ndim == 2:
            c1 = let(
                cast(
                    fmax(
                        0.0,
                        fmin(nb_m1_f, floor((coords[1, i] - origin[1]) * inv_h)),
                    ),
                    np.int32,
                )
            )
            cell_of_pt[i] = c0 * nb + c1
        else:
            c1 = let(
                cast(
                    fmax(
                        0.0,
                        fmin(nb_m1_f, floor((coords[1, i] - origin[1]) * inv_h)),
                    ),
                    np.int32,
                )
            )
            c2 = let(
                cast(
                    fmax(
                        0.0,
                        fmin(nb_m1_f, floor((coords[2, i] - origin[2]) * inv_h)),
                    ),
                    np.int32,
                )
            )
            cell_of_pt[i] = (c0 * nb + c1) * nb + c2


@kernel
def gather_coords_perm_kernel(
    coords_in: Arr[Fin[_ndim_fn], Fin[_n_pts_fn], _T_fn],  # pyright: ignore
    perm: Arr[Fin[_n_pts_fn], Fin[_n_pts_fn]],  # pyright: ignore
    coords_out: Arr[Fin[_ndim_fn], Fin[_n_pts_fn], _T_fn],  # pyright: ignore
):
    """Reorder ``(ndim, n)`` SoA coordinate channels by permutation ``perm``."""
    for p in perm.dom:
        src_i = let(perm[p])
        for d in coords_in.dom:
            coords_out[d, p] = coords_in[d, src_i]


# ---------------------------------------------------------------------------
# 2. Dimension-generic (1D--3D) B_3 gather / Distinct scatter-add / octant decode
# ---------------------------------------------------------------------------


@kernel
def b3_gather_src_kernel(
    src_act: Arr[Fin[_n_boxes_fn], Fin[_m_src_fn], _T_fn],  # pyright: ignore
    box_ids: Arr[Fin[_n_pairs_fn], Fin[_n_boxes_fn]],  # pyright: ignore
    perm_gather: Arr[Fin[_m_src_fn], Fin[_m_src_fn]],  # pyright: ignore
    x_buf: Arr[Fin[_n_pairs_fn], Fin[_m_src_fn], _T_fn],  # pyright: ignore
):
    """Gather and permute active source modes into contiguous ``x_buf`` (1D--3D)."""
    for p in box_ids.dom:
        b = let(box_ids[p])
        for m in perm_gather.dom:
            x_buf[p, m] = src_act[b, perm_gather[m]]


@kernel
def b3_gather_src_signed_kernel(
    src_act: Arr[Fin[_n_boxes_fn], Fin[_m_src_fn], _T_fn],  # pyright: ignore
    box_ids: Arr[Fin[_n_pairs_fn], Fin[_n_boxes_fn]],  # pyright: ignore
    perm_gather: Arr[Fin[_m_src_fn], Fin[_m_src_fn]],  # pyright: ignore
    refl_signs: Arr[Fin[_m_src_fn], _T_fn],  # pyright: ignore
    x_buf: Arr[Fin[_n_pairs_fn], Fin[_m_src_fn], _T_fn],  # pyright: ignore
):
    """Gather, permute, and sign-flip active source modes into ``x_buf`` (1D--3D)."""
    for p in box_ids.dom:
        b = let(box_ids[p])
        for m in perm_gather.dom:
            x_buf[p, m] = src_act[b, perm_gather[m]] * refl_signs[m]


@kernel
def b3_scatter_add_kernel(
    y_buf: Arr[Fin[_n_pairs_fn], Fin[_m_out_fn], _T_fn],  # pyright: ignore
    box_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_boxes_fn]]],  # pyright: ignore
    u_grid: Arr[Fin[_n_boxes_fn], Fin[_m_out_fn], _T_fn],  # pyright: ignore
):
    """Scatter-add ``y_buf`` into distinct target boxes of ``u_grid`` (1D--3D)."""
    for p in box_ids.dom:
        b = let(box_ids[p])
        for m in y_buf.dom[0]:
            u_grid[b, m] += y_buf[p, m]


@kernel
def b3_scatter_add_signed_kernel(
    y_buf: Arr[Fin[_n_pairs_fn], Fin[_m_out_fn], _T_fn],  # pyright: ignore
    box_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_boxes_fn]]],  # pyright: ignore
    col_signs: Arr[Fin[_m_out_fn], _T_fn],  # pyright: ignore
    u_grid: Arr[Fin[_n_boxes_fn], Fin[_m_out_fn], _T_fn],  # pyright: ignore
):
    """Sign-weighted scatter-add into distinct boxes of ``u_grid`` (1D--3D)."""
    for p in box_ids.dom:
        b = let(box_ids[p])
        for m in col_signs.dom:
            u_grid[b, m] += y_buf[p, m] * col_signs[m]


@kernel
def b3_scatter_add_perm_kernel(
    y_buf: Arr[Fin[_n_pairs_fn], Fin[_m_out_fn], _T_fn],  # pyright: ignore
    box_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_boxes_fn]]],  # pyright: ignore
    col_perm: Arr[Fin[_m_out_fn], Fin[_m_out_fn]],  # pyright: ignore
    u_grid: Arr[Fin[_n_boxes_fn], Fin[_m_out_fn], _T_fn],  # pyright: ignore
):
    """Permuted scatter-add into distinct target boxes of ``u_grid`` (1D--3D)."""
    for p in box_ids.dom:
        b = let(box_ids[p])
        for m in col_perm.dom:
            u_grid[b, m] += y_buf[p, col_perm[m]]


@kernel
def octant_decode_kernel(
    oct_all: Arr[Fin[_n_par_fn], Fin[_n_boxes_fn], Fin[_n_oct_fn], _T_fn],  # pyright: ignore
    oct_node_idx: Arr[Fin[_n_q_fn], Fin[_n_oct_fn]],  # pyright: ignore
    oct_par_signs: Arr[Fin[_n_q_fn], Fin[_n_par_fn], _T_fn],  # pyright: ignore
    out: Arr[Fin[_n_boxes_fn], Fin[_n_q_fn], _T_fn],  # pyright: ignore
):
    """Fused ``2^d``-parity octant butterfly decode in one write pass (1D--3D)."""
    for b in out.dom:
        for k in out.dom[0]:
            oi = let(oct_node_idx[k])
            out[b, k] = reduce_sum(
                oct_all[p, b, oi] * oct_par_signs[k, p] for p in oct_all.dom
            )


# ---------------------------------------------------------------------------
# 3. Tiled SIMD Direct Summation & List-1 P2P (Laplace & Yukawa, 1D--3D)
# ---------------------------------------------------------------------------


def _dist2_expr(
    coords_a: Any,
    ta: Any,
    i: Any,
    x_j: Any,
    y_j: Any,
    z_j: Any,
    *,
    ndim: int,
) -> Any:
    """Return squared Euclidean distance expression for 1D, 2D, or 3D."""
    dx = let(coords_a[0, ta, i] - x_j)
    if ndim == 1:
        return let(dx * dx)
    dy = let(coords_a[1, ta, i] - y_j)
    if ndim == 2:
        return let(dx * dx + dy * dy)
    dz = let(coords_a[2, ta, i] - z_j)
    return let(dx * dx + dy * dy + dz * dz)


def _horner_exp10(yv: Any) -> Any:
    """Evaluate degree-10 Taylor polynomial of ``exp(yv)`` via Horner's rule."""
    p = _EXP_HORNER_C10[0] * yv + _EXP_HORNER_C10[1]
    for c_val in _EXP_HORNER_C10[2:]:
        p = p * yv + c_val
    return p


def _fast_inv_sqrt_expr(r2_v: Any, *, is_f64: bool) -> Any:
    """Emit branchless ``1 / sqrt(r2)`` (0 at ``r2 == 0``), exact to 53 bits."""
    r2s = let(where(r2_v > 0.0, r2_v, 1.0))
    if not is_f64:
        return where(r2_v > 0.0, 1.0, 0.0) / sqrt(r2s)
    y0 = let(cast(np.float32(1.0) / sqrt(cast(r2s, np.float32)), np.float64))
    y1 = let(y0 * (1.5 - 0.5 * r2s * (y0 * y0)))
    y2 = let(y1 * (1.5 - 0.5 * r2s * (y1 * y1)))
    return where(r2_v > 0.0, 1.0, 0.0) * y2


@kernel
def direct_eval_tiled_kernel(
    s_coords: Arr[Fin[_ndim_fn], Fin[_n_stiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    sq: Arr[Fin[_n_stiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    t_coords: Arr[Fin[_ndim_fn], Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    neg_kappa_scaled: _T_fn,  # pyright: ignore
    scale: _T_fn,  # pyright: ignore
    out: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    *,
    ndim: Const[int] = 3,  # pyright: ignore
    is_yukawa: Const[bool] = False,  # pyright: ignore
    n_sq: Const[int] = 0,  # pyright: ignore
    is_f64: Const[bool] = True,  # pyright: ignore
):
    """Tiled SIMD direct summation for Laplace and Yukawa (1D--3D, FP32/FP64)."""
    for ta in out.dom:
        acc = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        tx = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        ty = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        tz = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        r_buf = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        p_buf = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            acc[i0] = 0.0
            tx[i0] = t_coords[0, ta, i0]
            ty[i0] = t_coords[1, ta, i0] if ndim >= 2 else 0.0
            tz[i0] = t_coords[2, ta, i0] if ndim >= 3 else 0.0
        for tb in sq.dom:
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(s_coords[0, tb, j])
                yj = let(s_coords[1, tb, j]) if ndim >= 2 else 0.0
                zj = let(s_coords[2, tb, j]) if ndim >= 3 else 0.0
                qj = let(sq[tb, j])
                if not is_yukawa:
                    for i in Fin.loop(P2P_TILE_WIDTH):
                        dx = let(tx[i] - xj)
                        r2 = dx * dx
                        if ndim >= 2:
                            dy = let(ty[i] - yj)
                            r2 = r2 + dy * dy
                        if ndim >= 3:
                            dz = let(tz[i] - zj)
                            r2 = r2 + dz * dz
                        r2_v = let(r2)
                        acc[i] += qj * _fast_inv_sqrt_expr(r2_v, is_f64=is_f64)
                elif n_sq > 0:
                    for i in Fin.loop(P2P_TILE_WIDTH):
                        dx = let(tx[i] - xj)
                        r2 = dx * dx
                        if ndim >= 2:
                            dy = let(ty[i] - yj)
                            r2 = r2 + dy * dy
                        if ndim >= 3:
                            dz = let(tz[i] - zj)
                            r2 = r2 + dz * dz
                        r2_v = let(r2)
                        r = let(sqrt(where(r2_v > 0.0, r2_v, 1.0)))
                        r_buf[i] = where(r2_v > 0.0, 1.0, 0.0) / r
                        yv = let(neg_kappa_scaled * r)
                        p_buf[i] = _horner_exp10(yv)
                    for _s in Fin.loop(n_sq):
                        for i in Fin.loop(P2P_TILE_WIDTH):
                            p_buf[i] = p_buf[i] * p_buf[i]
                    for i in Fin.loop(P2P_TILE_WIDTH):
                        acc[i] += qj * (p_buf[i] * r_buf[i])
                else:
                    for i in Fin.loop(P2P_TILE_WIDTH):
                        dx = let(tx[i] - xj)
                        r2 = dx * dx
                        if ndim >= 2:
                            dy = let(ty[i] - yj)
                            r2 = r2 + dy * dy
                        if ndim >= 3:
                            dz = let(tz[i] - zj)
                            r2 = r2 + dz * dz
                        r2_v = let(r2)
                        r = let(sqrt(where(r2_v > 0.0, r2_v, 1.0)))
                        acc[i] += qj * (
                            where(r2_v > 0.0, 1.0, 0.0)
                            * exp(neg_kappa_scaled * r)
                            / r
                        )
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            out[ta, i1] = scale * acc[i1]


@kernel
def p2p_tiled_laplace_kernel(
    coords: Arr[Fin[_ndim_fn], Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    q: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_ttiles_fn], _tile_nbrs_fn, Fin[_n_ttiles_fn]],  # pyright: ignore
    scale: _T_fn,  # pyright: ignore
    u: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    *,
    ndim: Const[int] = 3,  # pyright: ignore
    is_f64: Const[bool] = True,  # pyright: ignore
):
    """Tiled SIMD List-1 P2P kernel for Laplace ``1/r`` (1D--3D, FP32/FP64)."""
    for ta in u.dom:
        acc = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        tx = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        ty = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        tz = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            acc[i0] = 0.0
            tx[i0] = coords[0, ta, i0]
            ty[i0] = coords[1, ta, i0] if ndim >= 2 else 0.0
            tz[i0] = coords[2, ta, i0] if ndim >= 3 else 0.0
        for c in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, c])
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(coords[0, tb, j])
                yj = let(coords[1, tb, j]) if ndim >= 2 else 0.0
                zj = let(coords[2, tb, j]) if ndim >= 3 else 0.0
                qj = let(q[tb, j])
                for i in Fin.loop(P2P_TILE_WIDTH):
                    dx = let(tx[i] - xj)
                    r2 = dx * dx
                    if ndim >= 2:
                        dy = let(ty[i] - yj)
                        r2 = r2 + dy * dy
                    if ndim >= 3:
                        dz = let(tz[i] - zj)
                        r2 = r2 + dz * dz
                    r2_v = let(r2)
                    acc[i] += qj * _fast_inv_sqrt_expr(r2_v, is_f64=is_f64)
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            u[ta, i1] = scale * acc[i1]


@kernel
def p2p_tiled_yukawa_ss_kernel(
    coords: Arr[Fin[_ndim_fn], Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    q: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_ttiles_fn], _tile_nbrs_fn, Fin[_n_ttiles_fn]],  # pyright: ignore
    neg_kappa_scaled: _T_fn,  # pyright: ignore
    scale: _T_fn,  # pyright: ignore
    u: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    *,
    ndim: Const[int] = 3,  # pyright: ignore
    n_sq: Const[int] = 6,  # pyright: ignore
):
    """Tiled SIMD List-1 P2P kernel for Yukawa via scaling-and-squaring ``exp``."""
    for ta in u.dom:
        acc = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        tx = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        ty = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        tz = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        r_buf = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        p_buf = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            acc[i0] = 0.0
            tx[i0] = coords[0, ta, i0]
            ty[i0] = coords[1, ta, i0] if ndim >= 2 else 0.0
            tz[i0] = coords[2, ta, i0] if ndim >= 3 else 0.0
        for c in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, c])
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(coords[0, tb, j])
                yj = let(coords[1, tb, j]) if ndim >= 2 else 0.0
                zj = let(coords[2, tb, j]) if ndim >= 3 else 0.0
                qj = let(q[tb, j])
                for i in Fin.loop(P2P_TILE_WIDTH):
                    dx = let(tx[i] - xj)
                    r2 = dx * dx
                    if ndim >= 2:
                        dy = let(ty[i] - yj)
                        r2 = r2 + dy * dy
                    if ndim >= 3:
                        dz = let(tz[i] - zj)
                        r2 = r2 + dz * dz
                    r2_v = let(r2)
                    r = let(sqrt(where(r2_v > 0.0, r2_v, 1.0)))
                    r_buf[i] = where(r2_v > 0.0, 1.0, 0.0) / r
                    yv = let(neg_kappa_scaled * r)
                    p_buf[i] = _horner_exp10(yv)
                for _s in Fin.loop(n_sq):
                    for i in Fin.loop(P2P_TILE_WIDTH):
                        p_buf[i] = p_buf[i] * p_buf[i]
                for i in Fin.loop(P2P_TILE_WIDTH):
                    acc[i] += qj * (p_buf[i] * r_buf[i])
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            u[ta, i1] = scale * acc[i1]


@kernel
def p2p_tiled_yukawa_exact_kernel(
    coords: Arr[Fin[_ndim_fn], Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    q: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_ttiles_fn], _tile_nbrs_fn, Fin[_n_ttiles_fn]],  # pyright: ignore
    neg_kappa: _T_fn,  # pyright: ignore
    scale: _T_fn,  # pyright: ignore
    u: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    *,
    ndim: Const[int] = 3,  # pyright: ignore
):
    """Tiled SIMD List-1 P2P kernel for extreme-screening Yukawa via ``exp``."""
    for ta in u.dom:
        acc = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            acc[i0] = 0.0
        for c in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, c])
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(coords[0, tb, j])
                yj = let(coords[1, tb, j]) if ndim >= 2 else 0.0
                zj = let(coords[2, tb, j]) if ndim >= 3 else 0.0
                qj = let(q[tb, j])
                for i in Fin.loop(P2P_TILE_WIDTH):
                    r2 = _dist2_expr(coords, ta, i, xj, yj, zj, ndim=ndim)
                    r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
                    acc[i] += qj * (
                        where(r2 > 0.0, 1.0, 0.0) * exp(neg_kappa * r) / r
                    )
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            u[ta, i1] = scale * acc[i1]


@kernel
def p2p_newton_pair_laplace_kernel(
    coords: Arr[Fin[_ndim_fn], Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    q: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    ta_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_ttiles_fn]]],  # pyright: ignore
    tb_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_ttiles_fn]]],  # pyright: ignore
    u_a: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    u_b: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    *,
    ndim: Const[int] = 3,  # pyright: ignore
    is_f64: Const[bool] = True,  # pyright: ignore
):
    """ISL-proved race-free Newton's-3rd-law Laplace tile-pair kernel (1D--3D)."""
    for p in ta_ids.dom:
        ta = let(ta_ids[p])
        tb = let(tb_ids[p])
        acc_a = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        acc_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        ub_j = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            acc_a[i0] = u_a[ta, i0]
            acc_b[i0] = u_b[tb, i0]
        for j in Fin.loop(P2P_TILE_WIDTH):
            xj = let(coords[0, tb, j])
            yj = let(coords[1, tb, j]) if ndim >= 2 else 0.0
            zj = let(coords[2, tb, j]) if ndim >= 3 else 0.0
            qj = let(q[tb, j])
            for i in Fin.loop(P2P_TILE_WIDTH):
                r2_v = _dist2_expr(coords, ta, i, xj, yj, zj, ndim=ndim)
                g = let(_fast_inv_sqrt_expr(r2_v, is_f64=is_f64))
                acc_a[i] += qj * g
                ub_j[i] = q[ta, i] * g
            acc_b[j] += reduce_sum(
                ub_j[i_r] for i_r in Fin.loop(P2P_TILE_WIDTH)
            )
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            u_a[ta, i1] = acc_a[i1]
            u_b[tb, i1] = acc_b[i1]


@kernel
def p2p_newton_pair_yukawa_ss_kernel(
    coords: Arr[Fin[_ndim_fn], Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    q: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    ta_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_ttiles_fn]]],  # pyright: ignore
    tb_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_ttiles_fn]]],  # pyright: ignore
    neg_kappa_scaled: _T_fn,  # pyright: ignore
    u_a: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    u_b: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    *,
    ndim: Const[int] = 3,  # pyright: ignore
    n_sq: Const[int] = 6,  # pyright: ignore
):
    """ISL-proved race-free Newton's-3rd-law Yukawa scaling-and-squaring P2P."""
    for p in ta_ids.dom:
        ta = let(ta_ids[p])
        tb = let(tb_ids[p])
        acc_a = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        acc_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        r_buf = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        p_buf = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        ub_j = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            acc_a[i0] = u_a[ta, i0]
            acc_b[i0] = u_b[tb, i0]
        for j in Fin.loop(P2P_TILE_WIDTH):
            xj = let(coords[0, tb, j])
            yj = let(coords[1, tb, j]) if ndim >= 2 else 0.0
            zj = let(coords[2, tb, j]) if ndim >= 3 else 0.0
            qj = let(q[tb, j])
            for i in Fin.loop(P2P_TILE_WIDTH):
                r2_v = _dist2_expr(coords, ta, i, xj, yj, zj, ndim=ndim)
                r = let(sqrt(where(r2_v > 0.0, r2_v, 1.0)))
                r_buf[i] = where(r2_v > 0.0, 1.0, 0.0) / r
                yv = let(neg_kappa_scaled * r)
                p_buf[i] = _horner_exp10(yv)
            for _s in Fin.loop(n_sq):
                for i in Fin.loop(P2P_TILE_WIDTH):
                    p_buf[i] = p_buf[i] * p_buf[i]
            for i in Fin.loop(P2P_TILE_WIDTH):
                g = let(p_buf[i] * r_buf[i])
                acc_a[i] += qj * g
                ub_j[i] = q[ta, i] * g
            acc_b[j] += reduce_sum(
                ub_j[i_r] for i_r in Fin.loop(P2P_TILE_WIDTH)
            )
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            u_a[ta, i1] = acc_a[i1]
            u_b[tb, i1] = acc_b[i1]


@kernel
def p2p_newton_pair_yukawa_exact_kernel(
    coords: Arr[Fin[_ndim_fn], Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    q: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    ta_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_ttiles_fn]]],  # pyright: ignore
    tb_ids: Arr[Fin[_n_pairs_fn], Distinct[Fin[_n_ttiles_fn]]],  # pyright: ignore
    neg_kappa: _T_fn,  # pyright: ignore
    u_a: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    u_b: Arr[Fin[_n_ttiles_fn], Fin[P2P_TILE_WIDTH], _T_fn],  # pyright: ignore
    *,
    ndim: Const[int] = 3,  # pyright: ignore
):
    """ISL-proved race-free Newton's-3rd-law exact-``exp`` Yukawa P2P."""
    for p in ta_ids.dom:
        ta = let(ta_ids[p])
        tb = let(tb_ids[p])
        acc_a = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        tx = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        ty = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        tz = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        qa = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        ub_j = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_fn)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            acc_a[i0] = u_a[ta, i0]
            tx[i0] = coords[0, ta, i0]
            ty[i0] = coords[1, ta, i0] if ndim >= 2 else 0.0
            tz[i0] = coords[2, ta, i0] if ndim >= 3 else 0.0
            qa[i0] = q[ta, i0]
        for j in Fin.loop(P2P_TILE_WIDTH):
            xj = let(coords[0, tb, j])
            yj = let(coords[1, tb, j]) if ndim >= 2 else 0.0
            zj = let(coords[2, tb, j]) if ndim >= 3 else 0.0
            qj = let(q[tb, j])
            for i in Fin.loop(P2P_TILE_WIDTH):
                dx = let(tx[i] - xj)
                r2 = dx * dx
                if ndim >= 2:
                    dy = let(ty[i] - yj)
                    r2 = r2 + dy * dy
                if ndim >= 3:
                    dz = let(tz[i] - zj)
                    r2 = r2 + dz * dz
                r2_v = let(r2)
                r = let(sqrt(where(r2_v > 0.0, r2_v, 1.0)))
                g = let(where(r2_v > 0.0, 1.0, 0.0) * exp(neg_kappa * r) / r)
                acc_a[i] += qj * g
                ub_j[i] = qa[i] * g
            u_b[tb, j] += reduce_sum(
                ub_j[i_r] for i_r in Fin.loop(P2P_TILE_WIDTH)
            )
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            u_a[ta, i1] = acc_a[i1]


# ---------------------------------------------------------------------------
# 4. O(p^2) Schmidt Solid-Harmonic P2M & L2P (Laplace & Yukawa, 100% affine)
# ---------------------------------------------------------------------------


def _emit_reduced_bessel_i_cf(
    z_val: Any,
    miller_c: Any,
    ratio: Any,
    fn: Any,
    ord_dom: Any,
    mil_dom: Any,
) -> None:
    """Compute reduced modified spherical Bessel ``f_n(z)`` via ratio CF.

    Uses the overflow-free downward continued-fraction recurrence
    ``r[k - 1] = 1 / (1 + c_k * z^2 * r[k])`` with ``r[N] = 0`` so every
    intermediate satisfies ``0 < r[k] <= 1`` without rescaling branches.
    """
    z2 = let(z_val * z_val)
    n_mil = _n_mil_fn
    ratio[n_mil] = 0.0
    for step in mil_dom:
        k = let(n_mil - 1 - step)
        ratio[k] = 1.0 / (1.0 + (miller_c[k] * z2) * ratio[k + 1])
    f0 = let(
        where(
            z_val < 1.0e-3,
            1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0)),
            sinh(z_val) / where(z_val >= 1.0e-3, z_val, 1.0),
        )
    )
    fn[0] = f0
    for n_idx in ord_dom:
        fn[n_idx + 1] = fn[n_idx] * ratio[n_idx]


@kernel
def p2m_schmidt_laplace_3d_kernel(
    cx: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    x: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    y: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    z: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    q: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], _T_fn],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], _T_fn],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_fn], _T_fn],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], Fin[_n_sh_fn]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], Fin[_n_sh_fn]],  # pyright: ignore
    inv_b: _T_fn,  # pyright: ignore
    mp_out: Arr[Fin[_n_leaves_fn], Fin[_n_sh_fn], _T_fn],  # pyright: ignore
):
    """Evaluate 3D Laplace Schmidt solid-harmonic ``P2M`` on SoA leaves."""
    sqrt2 = 1.41421356237309504880
    for b in cx.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        mp_c = scratch((p_dom, p_dom), dtype=_T_fn)
        mp_s = scratch((p_dom, p_dom), dtype=_T_fn)
        cm = scratch((p_dom,), dtype=_T_fn)
        sm = scratch((p_dom,), dtype=_T_fn)
        c_n = scratch((Fin[_n_ord1_fn + 1],), dtype=_T_fn)
        s_n = scratch((Fin[_n_ord1_fn + 1],), dtype=_T_fn)

        for n0 in p_dom:
            for m0 in p_dom:
                mp_c[n0, m0] = 0.0
                mp_s[n0, m0] = 0.0

        cbx = let(cx[b])
        cby = let(cy[b])
        cbz = let(cz[b])

        for i in x.dom[b]:
            xh = let((x[b, i] - cbx) * inv_b)
            yh = let((y[b, i] - cby) * inv_b)
            zh = let((z[b, i] - cbz) * inv_b)
            r2 = let(xh * xh + yh * yh + zh * zh)
            qi = let(q[b, i])

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            for m in p_dom:
                w_m = let(where(m == 0, qi, qi * sqrt2))
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                mp_c[m, m] += w_m * cm[m]
                mp_s[m, m] += w_m * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        mp_c[n, m] += w_m * c_n[n + 1]
                        mp_s[n, m] += w_m * s_n[n + 1]

        for n1 in p_dom:
            mp_out[b, sh_cos_idx[n1, 0]] = mp_c[n1, 0]
            for m1_idx in ord_dom:
                if m1_idx + 1 <= n1:
                    mp_out[b, sh_cos_idx[n1, m1_idx + 1]] = mp_c[n1, m1_idx + 1]
                    mp_out[b, sh_sin_idx[n1, m1_idx + 1]] = mp_s[n1, m1_idx + 1]


@kernel
def p2m_schmidt_yukawa_3d_kernel(
    cx: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    x: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    y: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    z: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    q: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], _T_fn],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], _T_fn],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_fn], _T_fn],  # pyright: ignore
    miller_c: Arr[Fin[_n_mil_fn], _T_fn],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], Fin[_n_sh_fn]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], Fin[_n_sh_fn]],  # pyright: ignore
    inv_b: _T_fn,  # pyright: ignore
    kappa: _T_fn,  # pyright: ignore
    mp_out: Arr[Fin[_n_leaves_fn], Fin[_n_sh_fn], _T_fn],  # pyright: ignore
):
    """Evaluate 3D Yukawa Schmidt solid-harmonic ``P2M`` on SoA leaves."""
    sqrt2 = 1.41421356237309504880
    for b in cx.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        mp_c = scratch((p_dom, p_dom), dtype=_T_fn)
        mp_s = scratch((p_dom, p_dom), dtype=_T_fn)
        cm = scratch((p_dom,), dtype=_T_fn)
        sm = scratch((p_dom,), dtype=_T_fn)
        c_n = scratch((Fin[_n_ord1_fn + 1],), dtype=_T_fn)
        s_n = scratch((Fin[_n_ord1_fn + 1],), dtype=_T_fn)
        fn = scratch((p_dom,), dtype=_T_fn)
        ratio = scratch((Fin[_n_mil_fn + 1],), dtype=_T_fn)

        for n0 in p_dom:
            for m0 in p_dom:
                mp_c[n0, m0] = 0.0
                mp_s[n0, m0] = 0.0

        cbx = let(cx[b])
        cby = let(cy[b])
        cbz = let(cz[b])

        for i in x.dom[b]:
            dx = let(x[b, i] - cbx)
            dy = let(y[b, i] - cby)
            dz = let(z[b, i] - cbz)
            xh = let(dx * inv_b)
            yh = let(dy * inv_b)
            zh = let(dz * inv_b)
            r2 = let(xh * xh + yh * yh + zh * zh)
            qi = let(q[b, i])

            r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
            _emit_reduced_bessel_i_cf(
                kappa * r_phys, miller_c, ratio, fn, ord_dom, miller_c.dom
            )

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            for m in p_dom:
                w_m = let(where(m == 0, qi, qi * sqrt2))
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                mp_c[m, m] += (w_m * fn[m]) * cm[m]
                mp_s[m, m] += (w_m * fn[m]) * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        mp_c[n, m] += (w_m * fn[n]) * c_n[n + 1]
                        mp_s[n, m] += (w_m * fn[n]) * s_n[n + 1]

        for n1 in p_dom:
            mp_out[b, sh_cos_idx[n1, 0]] = mp_c[n1, 0]
            for m1_idx in ord_dom:
                if m1_idx + 1 <= n1:
                    mp_out[b, sh_cos_idx[n1, m1_idx + 1]] = mp_c[n1, m1_idx + 1]
                    mp_out[b, sh_sin_idx[n1, m1_idx + 1]] = mp_s[n1, m1_idx + 1]


@kernel
def l2p_schmidt_laplace_3d_kernel(
    cx: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    x: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    y: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    z: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    loc_in: Arr[Fin[_n_leaves_fn], Fin[_n_sh_fn], _T_fn],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], _T_fn],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], _T_fn],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_fn], _T_fn],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], Fin[_n_sh_fn]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], Fin[_n_sh_fn]],  # pyright: ignore
    inv_b: _T_fn,  # pyright: ignore
    u_out: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
):
    """Evaluate 3D Laplace Schmidt solid-harmonic ``L2P`` on SoA leaves."""
    sqrt2 = 1.41421356237309504880
    for b in cx.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        lc = scratch((p_dom, p_dom), dtype=_T_fn)
        ls = scratch((p_dom, p_dom), dtype=_T_fn)
        cm = scratch((p_dom,), dtype=_T_fn)
        sm = scratch((p_dom,), dtype=_T_fn)
        c_n = scratch((Fin[_n_ord1_fn + 1],), dtype=_T_fn)
        s_n = scratch((Fin[_n_ord1_fn + 1],), dtype=_T_fn)

        for n0 in p_dom:
            lc[n0, 0] = loc_in[b, sh_cos_idx[n0, 0]]
            ls[n0, 0] = 0.0
            for m0_idx in ord_dom:
                lc[n0, m0_idx + 1] = loc_in[b, sh_cos_idx[n0, m0_idx + 1]] * sqrt2
                ls[n0, m0_idx + 1] = loc_in[b, sh_sin_idx[n0, m0_idx + 1]] * sqrt2

        cbx = let(cx[b])
        cby = let(cy[b])
        cbz = let(cz[b])

        for i in x.dom[b]:
            xh = let((x[b, i] - cbx) * inv_b)
            yh = let((y[b, i] - cby) * inv_b)
            zh = let((z[b, i] - cbz) * inv_b)
            r2 = let(xh * xh + yh * yh + zh * zh)

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            u_out[b, i] = 0.0
            for m in p_dom:
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                u_out[b, i] += lc[m, m] * cm[m] + ls[m, m] * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        u_out[b, i] += (
                            lc[n, m] * c_n[n + 1] + ls[n, m] * s_n[n + 1]
                        )


@kernel
def l2p_schmidt_yukawa_3d_kernel(
    cx: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_fn], _T_fn],  # pyright: ignore
    x: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    y: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    z: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
    loc_in: Arr[Fin[_n_leaves_fn], Fin[_n_sh_fn], _T_fn],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], _T_fn],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], _T_fn],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_fn], _T_fn],  # pyright: ignore
    miller_c: Arr[Fin[_n_mil_fn], _T_fn],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], Fin[_n_sh_fn]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_fn], Fin[_n_ord1_fn], Fin[_n_sh_fn]],  # pyright: ignore
    inv_b: _T_fn,  # pyright: ignore
    kappa: _T_fn,  # pyright: ignore
    u_out: Arr[Fin[_n_leaves_fn], _leaf_pts_fn, _T_fn],  # pyright: ignore
):
    """Evaluate 3D Yukawa Schmidt solid-harmonic ``L2P`` on SoA leaves."""
    sqrt2 = 1.41421356237309504880
    for b in cx.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        lc = scratch((p_dom, p_dom), dtype=_T_fn)
        ls = scratch((p_dom, p_dom), dtype=_T_fn)
        cm = scratch((p_dom,), dtype=_T_fn)
        sm = scratch((p_dom,), dtype=_T_fn)
        c_n = scratch((Fin[_n_ord1_fn + 1],), dtype=_T_fn)
        s_n = scratch((Fin[_n_ord1_fn + 1],), dtype=_T_fn)
        fn = scratch((p_dom,), dtype=_T_fn)
        ratio = scratch((Fin[_n_mil_fn + 1],), dtype=_T_fn)

        for n0 in p_dom:
            lc[n0, 0] = loc_in[b, sh_cos_idx[n0, 0]]
            ls[n0, 0] = 0.0
            for m0_idx in ord_dom:
                lc[n0, m0_idx + 1] = loc_in[b, sh_cos_idx[n0, m0_idx + 1]] * sqrt2
                ls[n0, m0_idx + 1] = loc_in[b, sh_sin_idx[n0, m0_idx + 1]] * sqrt2

        cbx = let(cx[b])
        cby = let(cy[b])
        cbz = let(cz[b])

        for i in x.dom[b]:
            dx = let(x[b, i] - cbx)
            dy = let(y[b, i] - cby)
            dz = let(z[b, i] - cbz)
            xh = let(dx * inv_b)
            yh = let(dy * inv_b)
            zh = let(dz * inv_b)
            r2 = let(xh * xh + yh * yh + zh * zh)

            r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
            _emit_reduced_bessel_i_cf(
                kappa * r_phys, miller_c, ratio, fn, ord_dom, miller_c.dom
            )

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            u_out[b, i] = 0.0
            for m in p_dom:
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                u_out[b, i] += fn[m] * (lc[m, m] * cm[m] + ls[m, m] * sm[m])
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        u_out[b, i] += fn[n] * (
                            lc[n, m] * c_n[n + 1] + ls[n, m] * s_n[n + 1]
                        )


# ---------------------------------------------------------------------------
# 5. Multi-target Schedule Builders, Native-C Cache & Table Helpers
# ---------------------------------------------------------------------------

_PAR_LOOP_BY_KIND: dict[str, str] = {
    "grid_bin": "i",
    "gather_coords": "p",
    "b3_gather": "p",
    "b3_gather_signed": "p",
    "b3_scatter_add": "p",
    "b3_scatter_add_signed": "p",
    "b3_scatter_add_perm": "p",
    "octant_decode": "b",
    "direct_eval": "ta",
    "p2p_laplace": "ta",
    "p2p_yukawa_ss": "ta",
    "p2p_yukawa_exact": "ta",
    "p2p_newton_laplace": "p",
    "p2p_newton_yukawa_ss": "p",
    "p2p_newton_yukawa_exact": "p",
    "p2m_laplace": "b",
    "p2m_yukawa": "b",
    "l2p_laplace": "b",
    "l2p_yukawa": "b",
}

_FAST_NATIVE_KERNELS: dict[str, Any] = {
    "grid_bin": grid_bin_particles_kernel,
    "gather_coords": gather_coords_perm_kernel,
    "b3_gather": b3_gather_src_kernel,
    "b3_gather_signed": b3_gather_src_signed_kernel,
    "b3_scatter_add": b3_scatter_add_kernel,
    "b3_scatter_add_signed": b3_scatter_add_signed_kernel,
    "b3_scatter_add_perm": b3_scatter_add_perm_kernel,
    "octant_decode": octant_decode_kernel,
    "direct_eval": direct_eval_tiled_kernel,
    "p2p_laplace": p2p_tiled_laplace_kernel,
    "p2p_yukawa_ss": p2p_tiled_yukawa_ss_kernel,
    "p2p_yukawa_exact": p2p_tiled_yukawa_exact_kernel,
    "p2p_newton_laplace": p2p_newton_pair_laplace_kernel,
    "p2p_newton_yukawa_ss": p2p_newton_pair_yukawa_ss_kernel,
    "p2p_newton_yukawa_exact": p2p_newton_pair_yukawa_exact_kernel,
    "p2m_laplace": p2m_schmidt_laplace_3d_kernel,
    "p2m_yukawa": p2m_schmidt_yukawa_3d_kernel,
    "l2p_laplace": l2p_schmidt_laplace_3d_kernel,
    "l2p_yukawa": l2p_schmidt_yukawa_3d_kernel,
}


def _specialize_fast_native_kernel(
    kind: str,
    dtype_str: str,
    *,
    ndim: int = 3,
    is_yukawa: bool = False,
    n_sq: int = 6,
) -> Any:
    """Specialize one fast-native ``@kernel`` for dtype and static parameters."""
    if kind not in _FAST_NATIVE_KERNELS:
        raise ValueError(f"Unknown fast_native kernel kind: {kind!r}")
    base = _FAST_NATIVE_KERNELS[kind]
    dt = np.dtype(dtype_str)
    is_f64 = dt == np.dtype(np.float64)
    if kind in ("grid_bin", "p2p_yukawa_exact", "p2p_newton_yukawa_exact"):
        return base.specialize(T_fn=dt, ndim=int(ndim))
    if kind in ("p2p_laplace", "p2p_newton_laplace"):
        return base.specialize(T_fn=dt, ndim=int(ndim), is_f64=is_f64)
    if kind in ("p2p_yukawa_ss", "p2p_newton_yukawa_ss"):
        return base.specialize(T_fn=dt, ndim=int(ndim), n_sq=int(n_sq))
    if kind == "direct_eval":
        return base.specialize(
            T_fn=dt,
            ndim=int(ndim),
            is_yukawa=bool(is_yukawa),
            n_sq=int(n_sq) if is_yukawa else 0,
            is_f64=is_f64,
        )
    return base.specialize(T_fn=dt)


def _apply_fast_native_assumptions(
    sched: Schedule,
    kern: Any,
    kind: str,
    *,
    ndim: int = 3,
    target: str = "c",
) -> Schedule:
    """Attach exact affine assumptions needed for ISL discharge."""
    if kind in (
        "grid_bin",
        "direct_eval",
        "p2p_laplace",
        "p2p_yukawa_ss",
        "p2p_yukawa_exact",
        "p2p_newton_laplace",
        "p2p_newton_yukawa_ss",
        "p2p_newton_yukawa_exact",
    ):
        return sched.assume(kern.ndim_fn >= int(ndim))
    if kind in ("p2m_laplace", "l2p_laplace"):
        cond = (kern.n_ord1_fn == kern.n_ord_fn + 1) & (kern.n_ord_fn >= 1)
        if target == "opencl":
            cond = cond & (kern.n_ord_fn <= 34)
        return sched.assume(cond)
    if kind in ("p2m_yukawa", "l2p_yukawa"):
        cond = (
            (kern.n_ord1_fn == kern.n_ord_fn + 1)
            & (kern.n_ord_fn >= 1)
            & (kern.n_mil_fn >= kern.n_ord_fn)
        )
        if target == "opencl":
            cond = cond & (kern.n_ord_fn <= 34) & (kern.n_mil_fn <= 128)
        return sched.assume(cond)
    return sched


@lru_cache(maxsize=128)
def fast_native_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    ndim: int = 3,
    is_yukawa: bool = False,
    n_sq: int = 6,
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` (c/opencl/wasm)."""
    kern = _specialize_fast_native_kernel(
        kind, dtype_str, ndim=ndim, is_yukawa=is_yukawa, n_sq=n_sq
    )
    sched = Schedule(kern, target=target)
    sched = _apply_fast_native_assumptions(
        sched, kern, kind, ndim=ndim, target=target
    )
    par_name = _PAR_LOOP_BY_KIND[kind]
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop(par_name))
        return sched.with_host_isa()
    if target == "opencl":
        return sched.on_groups(sched.loop(par_name), axis=0)
    return sched


@lru_cache(maxsize=128)
def native_c_fast_native_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    ndim: int = 3,
    is_yukawa: bool = False,
    n_sq: int = 6,
    parallel: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C fast-native Loopty kernel."""
    kern = _specialize_fast_native_kernel(
        kind, dtype_str, ndim=ndim, is_yukawa=is_yukawa, n_sq=n_sq
    )
    par_name = _PAR_LOOP_BY_KIND[kind]

    def _sched(s: Schedule) -> Schedule:
        s = _apply_fast_native_assumptions(s, kern, kind, ndim=ndim)
        if parallel:
            s = s.parallel(s.loop(par_name))
        return s.with_host_isa()

    return compile_native_c_kernel(kern, _sched).auto_checking_once()


@lru_cache(maxsize=256)
def slice_box_ids_3d(
    nb: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    z0: int,
    z1: int,
) -> np.ndarray:
    """Return read-only distinct ``int32`` flat box ids for a 3D sub-cube slice."""
    ix = np.arange(x0, x1, dtype=np.int32)
    iy = np.arange(y0, y1, dtype=np.int32)
    iz = np.arange(z0, z1, dtype=np.int32)
    gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
    ids = np.ascontiguousarray(
        ((gx * nb + gy) * nb + gz).ravel(), dtype=np.int32
    )
    ids.setflags(write=False)
    return ids


@lru_cache(maxsize=64)
def schmidt_2d_tables(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return read-only ``(a_mat, b_mat, sec_shift, sh_cos_idx, sh_sin_idx)``."""
    from volumential.fmm.pde_recurrence.recurrences import (
        laplace_3d_recurrence_tables,
    )

    p = int(order)
    p1 = p + 1
    a_1d, b_1d, _, sec_c, sub_c = laplace_3d_recurrence_tables(p)
    a_mat = np.zeros((p1, p1), dtype=np.float64)
    b_mat = np.zeros((p1, p1), dtype=np.float64)
    sec_shift = np.ascontiguousarray(sec_c[1 : p + 1], dtype=np.float64)
    sh_cos = np.zeros((p1, p1), dtype=np.int32)
    sh_sin = np.zeros((p1, p1), dtype=np.int32)
    for n in range(p1):
        sh_cos[n, 0] = n * n
        for m in range(1, n + 1):
            base = n * n + 2 * m - 1
            sh_cos[n, m] = base
            sh_sin[n, m] = base + 1
        for m in range(n + 1):
            if n == m + 1:
                a_mat[n, m] = float(sub_c[m])
                b_mat[n, m] = 0.0
            elif n >= m + 2:
                idx_p = n * (n + 1) + m
                a_mat[n, m] = float(a_1d[idx_p])
                b_mat[n, m] = float(b_1d[idx_p])
    for arr in (a_mat, b_mat, sec_shift, sh_cos, sh_sin):
        arr.setflags(write=False)
    return a_mat, b_mat, sec_shift, sh_cos, sh_sin


@lru_cache(maxsize=64)
def miller_cf_coefficients(n_mil: int) -> np.ndarray:
    """Return read-only ``1 / ((2k + 3)(2k + 5))`` for ``k = 0 .. n_mil - 1``."""
    k = np.arange(max(1, int(n_mil)), dtype=np.float64)
    c = np.ascontiguousarray(1.0 / ((2.0 * k + 3.0) * (2.0 * k + 5.0)))
    c.setflags(write=False)
    return c


def select_yukawa_squaring_steps(max_kr: float) -> int:
    """Choose scaling-and-squaring steps ``n_sq`` so ``max_kr / 2^n_sq <= 0.125``.

    Returns ``0`` when ``max_kr > 64.0`` to fall back to exact ``exp``.
    """
    if max_kr <= 0.0:
        return 6
    if max_kr > 64.0:
        return 0
    if max_kr <= 8.0:
        return 6
    if max_kr <= 32.0:
        return 8
    return 9


def compute_miller_start(order: int, max_z: float) -> int:
    """Return safe starting index ``n_mil`` for Yukawa ratio CF recurrence."""
    n_start = int(order) + 28
    if max_z > 0.0:
        nz = math.ceil(max_z + 4.5 * math.sqrt(max(max_z, 1.0)) + 28.0)
        n_start = max(n_start, nz)
    return max(int(order) + 1, n_start)


__all__ = [
    "P2P_TILE_WIDTH",
    "b3_gather_src_kernel",
    "b3_gather_src_signed_kernel",
    "b3_scatter_add_kernel",
    "b3_scatter_add_perm_kernel",
    "b3_scatter_add_signed_kernel",
    "compute_miller_start",
    "direct_eval_tiled_kernel",
    "fast_native_schedule",
    "gather_coords_perm_kernel",
    "grid_bin_particles_kernel",
    "l2p_schmidt_laplace_3d_kernel",
    "l2p_schmidt_yukawa_3d_kernel",
    "miller_cf_coefficients",
    "native_c_fast_native_kernel",
    "octant_decode_kernel",
    "p2m_schmidt_laplace_3d_kernel",
    "p2m_schmidt_yukawa_3d_kernel",
    "p2p_newton_pair_laplace_kernel",
    "p2p_newton_pair_yukawa_exact_kernel",
    "p2p_newton_pair_yukawa_ss_kernel",
    "p2p_tiled_laplace_kernel",
    "p2p_tiled_yukawa_exact_kernel",
    "p2p_tiled_yukawa_ss_kernel",
    "schmidt_2d_tables",
    "select_yukawa_squaring_steps",
    "slice_box_ids_3d",
]
