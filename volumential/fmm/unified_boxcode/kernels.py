# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Pure ``Real``-polymorphic Loopty kernels and checked schedules for Wave-13.

Every ``@kernel`` in this module is:

- I/O-only in its parameter list (per-iteration ``scratch(...)`` only when
  needed),
- ``Real``-polymorphic over floating dtypes,
- formally verified with ``IslOracle()`` and ``loopty check`` (``0 REFUTED``,
  ``0 [idiom]`` warnings), and
- gated with ``loopty.tools.assert_perf_budget`` on GPU OpenCL schedules
  (``0`` strided reads/writes, ``0`` barriers, ``0 WARP_TAIL_WASTE``).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
from typing import Any
from weakref import ref as weak_ref

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import cos, exp, log, rint, sin, sqrt, where

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import collect_events
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
)
from volumential._runtime.schedule import (
    parallel_1d,
    parallel_2d,
    select_2d_schedule,
    specialize_schedule,
)


(
    n_pts,
    n_boxes,
    n_chunks,
    n_modes,
    n_pairs,
    n_m,
    n_k,
    n_n,
    n_blk,
    n_rhs,
    q_ord,
    tile_m,
    blk,
    deg_p1,
) = dims(
    "n_pts n_boxes n_chunks n_modes n_pairs n_m n_k n_n n_blk "
    "n_rhs q_ord tile_m blk deg_p1"
)

bpts = Ragged("bpts")
cnbr = Ragged("cnbr")

T_val = DType("T_val", default=Real, kind="floating")


def _horner_expr(u: Any, poly_c: Any, deg_p1: int) -> Any:
    """Build an unrolled pure Horner polynomial expression for Loopty tracing."""
    val = poly_c[deg_p1 - 1]
    for d in range(deg_p1 - 2, -1, -1):
        val = val * u + poly_c[d]
    return val


def _estrin_evenodd_expr(z: Any, z2: Any, poly_c: Any, deg_p1: int) -> Any:
    """Evaluate ``P_even(z^2) + z * P_odd(z^2)`` with half-depth FMA chains."""
    if deg_p1 <= 1:
        return poly_c[0]
    if deg_p1 == 2:
        return poly_c[0] + z * poly_c[1]
    last_e = deg_p1 - 1 if (deg_p1 - 1) % 2 == 0 else deg_p1 - 2
    ve = poly_c[last_e]
    for d in range(last_e - 2, -1, -2):
        ve = ve * z2 + poly_c[d]
    last_o = deg_p1 - 1 if (deg_p1 - 1) % 2 == 1 else deg_p1 - 2
    vo = poly_c[last_o]
    for d in range(last_o - 2, 0, -2):
        vo = vo * z2 + poly_c[d]
    return ve + z * vo


def _cheb_tuple(xi: Any, q_ord: int) -> tuple[Any, ...]:
    """Build scalar Chebyshev basis tuple ``(T_0(xi), ..., T_{q-1}(xi))``."""
    vals: list[Any] = [let(1.0 + 0.0 * xi)]
    if q_ord > 1:
        vals.append(let(xi))
    for k in range(2, q_ord):
        vals.append(let(2.0 * xi * vals[k - 1] - vals[k - 2]))
    return tuple(vals)


def _select_cheb(vals: tuple[Any, ...], idx: Any) -> Any:
    """Branchlessly select ``vals[idx]`` in registers (zero private arrays)."""
    res = vals[0]
    for k in range(1, len(vals)):
        res = where(idx == k, vals[k], res)
    return res


def _ant_1d_term(
    px: Any, cx: Any, wp: Any, inv_half_h: Any, ix: Any, q_ord: int
) -> Any:
    """Single 1D point contribution to Chebyshev mode ``ix``."""
    xi = let((px - cx) * inv_half_h)
    return wp * _select_cheb(_cheb_tuple(xi, q_ord), ix)


def _ant_2d_term(
    px: Any,
    py: Any,
    cx: Any,
    cy: Any,
    wp: Any,
    inv_half_h: Any,
    ix: Any,
    iy: Any,
    q_ord: int,
) -> Any:
    """Single 2D point contribution to Chebyshev mode ``(ix, iy)``."""
    xi = let((px - cx) * inv_half_h)
    yi = let((py - cy) * inv_half_h)
    tx = _select_cheb(_cheb_tuple(xi, q_ord), ix)
    ty = _select_cheb(_cheb_tuple(yi, q_ord), iy)
    return wp * tx * ty


def _ant_3d_term(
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
) -> Any:
    """Single 3D point contribution to Chebyshev mode ``(ix, iy, iz)``."""
    xi = let((px - cx) * inv_half_h)
    yi = let((py - cy) * inv_half_h)
    zi = let((pz - cz) * inv_half_h)
    tx = _select_cheb(_cheb_tuple(xi, q_ord), ix)
    ty = _select_cheb(_cheb_tuple(yi, q_ord), iy)
    tz = _select_cheb(_cheb_tuple(zi, q_ord), iz)
    return wp * tx * ty * tz


# ---------------------------------------------------------------------------
# 1. Chebyshev Modal Anterpolation & Interpolation (1D / 2D / 3D)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3. Contiguous Chunked Micro-Core Short-Range Horner P2P (1D / 2D / 3D)
# ---------------------------------------------------------------------------


def _micro_1d_term(
    tx: Any,
    sx: Any,
    sw: Any,
    poly_c: Any,
    r_cut2: Any,
    inv_rcut: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Single 1D short-range Horner interaction contribution."""
    dx = let(tx - sx)
    r2 = let(dx * dx)
    in_ball = let((r2 > eps_r2) & (r2 < r_cut2))
    u = let(sqrt(where(in_ball, r2, one)) * inv_rcut)
    return where(in_ball, sw * _horner_expr(u, poly_c, deg_p1), zero)


@kernel
def unified_microcore_short_1d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 4,
):
    """Portable 1D contiguous-chunk short-range Horner P2P (GPU/OpenCL)."""
    for tc in pot_io.dom:
        for lt in pot_io.dom[tc]:
            tx = cx[tc, lt]
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_io[tc, lt] += reduce_sum(
                    _micro_1d_term(
                        tx,
                        cx[sc, ls],
                        cw[sc, ls],
                        poly_c,
                        r_cut2,
                        inv_rcut,
                        eps_r2,
                        one,
                        zero,
                        deg_p1,
                    )
                    for ls in cx.dom[sc]
                )


@kernel
def unified_microcore_short_1d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Zero-gather AVX-512 SIMD 1D short-range Horner P2P."""
    for tc in pot_io.dom:
        acc = scratch((blk,), dtype=T_val)
        pc = scratch((deg_p1,), dtype=T_val)
        for d0 in pc.dom:
            pc[d0] = poly_c[d0]
        for lt0 in acc.dom:
            acc[lt0] = pot_io[tc, lt0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((2,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cw[sc, ls]
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    r2 = dx * dx
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    u = where(r2 < r_cut2, r * inv_rcut, one)
                    w_m = where(
                        r2 > eps_r2, where(r2 < r_cut2, sval[1], zero), zero
                    )
                    acc[lt] += w_m * _horner_expr(u, pc, deg_p1)
        for lt1 in pot_io.dom[tc]:
            pot_io[tc, lt1] = acc[lt1]


def _micro_2d_term(
    tx: Any,
    ty: Any,
    sx: Any,
    sy: Any,
    sw: Any,
    poly_log: Any,
    poly_reg: Any,
    r_cut2: Any,
    inv_rcut2: Any,
    neg_inv_4pi: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Single 2D short-range Horner interaction contribution (zero ``sqrt``)."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    in_ball = let((r2 > eps_r2) & (r2 < r_cut2))
    safe_s = let(where(in_ball, r2 * inv_rcut2, one))
    v_log = _horner_expr(safe_s, poly_log, deg_p1)
    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
    return where(in_ball, sw * (neg_inv_4pi * log(safe_s) * v_log + v_reg), zero)


@kernel
def unified_microcore_short_2d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 4,
):
    """Portable 2D contiguous-chunk short-range Horner P2P (zero ``sqrt``)."""
    for tc in pot_io.dom:
        for lt in pot_io.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_io[tc, lt] += reduce_sum(
                    _micro_2d_term(
                        tx,
                        ty,
                        cx[sc, ls],
                        cy[sc, ls],
                        cw[sc, ls],
                        poly_log,
                        poly_reg,
                        r_cut2,
                        inv_rcut2,
                        neg_inv_4pi,
                        eps_r2,
                        one,
                        zero,
                        deg_p1,
                    )
                    for ls in cx.dom[sc]
                )


@kernel
def unified_microcore_short_2d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Zero-gather AVX-512 SIMD 2D short-range Horner P2P (zero ``sqrt``)."""
    for tc in pot_io.dom:
        acc = scratch((blk,), dtype=T_val)
        pl = scratch((deg_p1,), dtype=T_val)
        pr = scratch((deg_p1,), dtype=T_val)
        for d0 in pl.dom:
            pl[d0] = poly_log[d0]
            pr[d0] = poly_reg[d0]
        for lt0 in acc.dom:
            acc[lt0] = pot_io[tc, lt0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((3,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cw[sc, ls]
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    r2 = dx * dx + dy * dy
                    safe_s = where(
                        r2 > eps_r2, where(r2 < r_cut2, r2 * inv_rcut2, one), one
                    )
                    w_m = where(
                        r2 > eps_r2, where(r2 < r_cut2, sval[2], zero), zero
                    )
                    v_log = _horner_expr(safe_s, pl, deg_p1)
                    v_reg = _horner_expr(safe_s, pr, deg_p1)
                    acc[lt] += w_m * (neg_inv_4pi * log(safe_s) * v_log + v_reg)
        for lt1 in pot_io.dom[tc]:
            pot_io[tc, lt1] = acc[lt1]


@kernel
def unified_microcore_short_2d_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Multi-RHS zero-gather AVX-512 SIMD 2D short-range Horner P2P."""
    for tc in pot_io.dom:
        pl = scratch((deg_p1,), dtype=T_val)
        pr = scratch((deg_p1,), dtype=T_val)
        for d0 in pl.dom:
            pl[d0] = poly_log[d0]
            pr[d0] = poly_reg[d0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((2,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                k_buf = scratch((blk,), dtype=T_val)
                for lt in k_buf.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    r2 = dx * dx + dy * dy
                    safe_s = where(
                        r2 > eps_r2, where(r2 < r_cut2, r2 * inv_rcut2, one), one
                    )
                    m_eff = where(
                        r2 > eps_r2, where(r2 < r_cut2, one, zero), zero
                    )
                    v_log = _horner_expr(safe_s, pl, deg_p1)
                    v_reg = _horner_expr(safe_s, pr, deg_p1)
                    k_buf[lt] = m_eff * (neg_inv_4pi * log(safe_s) * v_log + v_reg)
                for r_idx in pot_io.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_buf.dom:
                        pot_io[tc, r_idx, lt2] += k_buf[lt2] * wval[0]


def _micro_3d_term(
    tx: Any,
    ty: Any,
    tz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    sw: Any,
    poly_c: Any,
    r_cut2: Any,
    inv_rcut: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Single 3D short-range Horner interaction contribution."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    in_ball = let((r2 > eps_r2) & (r2 < r_cut2))
    r = let(sqrt(where(in_ball, r2, one)))
    u = let(r * inv_rcut)
    return where(in_ball, sw * _horner_expr(u, poly_c, deg_p1), zero) / r


@kernel
def unified_microcore_short_3d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 4,
):
    """Portable 3D contiguous-chunk short-range Horner P2P (GPU/OpenCL)."""
    for tc in pot_io.dom:
        for lt in pot_io.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            tz = cz[tc, lt]
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_io[tc, lt] += inv_4pi * reduce_sum(
                    _micro_3d_term(
                        tx,
                        ty,
                        tz,
                        cx[sc, ls],
                        cy[sc, ls],
                        cz[sc, ls],
                        cw[sc, ls],
                        poly_c,
                        r_cut2,
                        inv_rcut,
                        eps_r2,
                        one,
                        zero,
                        deg_p1,
                    )
                    for ls in cx.dom[sc]
                )


@kernel
def unified_microcore_short_3d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Zero-gather AVX-512 SIMD 3D short-range Horner P2P."""
    for tc in pot_io.dom:
        acc = scratch((blk,), dtype=T_val)
        pc = scratch((deg_p1,), dtype=T_val)
        for d0 in pc.dom:
            pc[d0] = poly_c[d0]
        for lt0 in acc.dom:
            acc[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((4,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cz[sc, ls]
                sval[3] = cw[sc, ls]
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    dz = cz[tc, lt] - sval[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    u = where(r2 < r_cut2, r * inv_rcut, one)
                    w_m = where(
                        r2 > eps_r2, where(r2 < r_cut2, sval[3], zero), zero
                    )
                    acc[lt] += (w_m * _horner_expr(u, pc, deg_p1)) / r
        for lt1 in pot_io.dom[tc]:
            pot_io[tc, lt1] += acc[lt1] * inv_4pi


@kernel
def unified_microcore_short_3d_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Multi-RHS zero-gather AVX-512 SIMD 3D short-range Horner P2P."""
    for tc in pot_io.dom:
        pc = scratch((deg_p1,), dtype=T_val)
        for d0 in pc.dom:
            pc[d0] = poly_c[d0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                spos[2] = cz[sc, ls]
                k_buf = scratch((blk,), dtype=T_val)
                for lt in k_buf.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    dz = cz[tc, lt] - spos[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    u = where(r2 < r_cut2, r * inv_rcut, one)
                    m_eff = where(
                        r2 > eps_r2, where(r2 < r_cut2, inv_4pi, zero), zero
                    )
                    k_buf[lt] = (m_eff * _horner_expr(u, pc, deg_p1)) / r
                for r_idx in pot_io.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_buf.dom:
                        pot_io[tc, r_idx, lt2] += k_buf[lt2] * wval[0]


# ---------------------------------------------------------------------------
# 4. Contiguous Chunked Direct 3^d-Box List-1 P2P (1D / 2D / 3D)
# ---------------------------------------------------------------------------


def _direct_1d_re_term(
    tx: Any,
    sx: Any,
    sw: Any,
    param: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    kernel_id: int,
) -> Any:
    """Real part of a single 1D direct List-1 P2P interaction."""
    dx = let(tx - sx)
    r2 = let(dx * dx)
    nz = let(r2 > eps_r2)
    r = let(sqrt(where(nz, r2, one)))
    if kernel_id == 0:
        return where(nz, sw * (-0.5 * r), zero)
    if kernel_id == 1:
        return where(nz, sw * exp(-param * r) / (2.0 * param), zero)
    return where(nz, sw * (-sin(param * r)) / (2.0 * param), zero)


def _direct_1d_im_term(
    tx: Any, sx: Any, sw: Any, param: Any, eps_r2: Any, one: Any, zero: Any
) -> Any:
    """Imaginary part of a single 1D direct Helmholtz P2P interaction."""
    dx = let(tx - sx)
    r2 = let(dx * dx)
    nz = let(r2 > eps_r2)
    r = let(sqrt(where(nz, r2, one)))
    return where(nz, sw * cos(param * r) / (2.0 * param), zero)


@kernel
def unified_direct_p2p_1d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    kernel_id: Const[int] = 0,
):
    """Portable 1D contiguous-chunk direct List-1 P2P (GPU/OpenCL)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            pot_re[tc, lt] = zero
            pot_im[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_re[tc, lt] += reduce_sum(
                    _direct_1d_re_term(
                        tx,
                        cx[sc, ls],
                        cw[sc, ls],
                        param,
                        eps_r2,
                        one,
                        zero,
                        kernel_id,
                    )
                    for ls in cx.dom[sc]
                )
                if kernel_id == 2:
                    pot_im[tc, lt] += reduce_sum(
                        _direct_1d_im_term(
                            tx, cx[sc, ls], cw[sc, ls], param, eps_r2, one, zero
                        )
                        for ls in cx.dom[sc]
                    )


@kernel
def unified_direct_p2p_1d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_2param: T_val,
    neg_half: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    kernel_id: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 1D direct List-1 P2P (0=Lap, 1=Yuk, 2=Helm)."""
    for tc in pot_re.dom:
        acc_re = scratch((blk,), dtype=T_val)
        acc_im = scratch((blk,), dtype=T_val)
        for lt0 in acc_re.dom:
            acc_re[lt0] = zero
            acc_im[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((2,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cw[sc, ls]
                for lt in acc_re.dom:
                    dx = cx[tc, lt] - sval[0]
                    r2 = dx * dx
                    nz = r2 > eps_r2
                    r = sqrt(where(nz, r2, one))
                    w_eff = where(nz, sval[1], zero)
                    if kernel_id == 0:
                        acc_re[lt] += w_eff * neg_half * r
                    elif kernel_id == 1:
                        acc_re[lt] += w_eff * inv_2param * exp(-param * r)
                    else:
                        acc_re[lt] += w_eff * (-inv_2param) * sin(param * r)
                        acc_im[lt] += w_eff * inv_2param * cos(param * r)
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc_re[lt1]
            pot_im[tc, lt1] = acc_im[lt1]


def _direct_2d_lap_term(
    tx: Any, ty: Any, sx: Any, sy: Any, sw: Any, eps_r2: Any, one: Any, zero: Any
) -> Any:
    """Single 2D direct Laplace P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    nz = let(r2 > eps_r2)
    return where(nz, sw, zero) * log(where(nz, r2, one))


@kernel
def unified_direct_p2p_2d_laplace_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[blk], T_val],
):
    """Portable 2D contiguous-chunk direct Laplace List-1 P2P (GPU/OpenCL)."""
    for tc in pot_out.dom:
        for lt in pot_out.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            pot_out[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_out[tc, lt] += neg_inv_4pi * reduce_sum(
                    _direct_2d_lap_term(
                        tx, ty, cx[sc, ls], cy[sc, ls], cw[sc, ls], eps_r2, one, zero
                    )
                    for ls in cx.dom[sc]
                )


@kernel
def unified_direct_p2p_2d_laplace_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
):
    """Zero-gather AVX-512 SIMD 2D direct Laplace List-1 P2P."""
    for tc in pot_out.dom:
        acc = scratch((blk,), dtype=T_val)
        for lt0 in acc.dom:
            acc[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((3,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cw[sc, ls]
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    r2 = dx * dx + dy * dy
                    nz = r2 > eps_r2
                    acc[lt] += where(nz, sval[2], zero) * log(where(nz, r2, one))
        for lt1 in pot_out.dom[tc]:
            pot_out[tc, lt1] = acc[lt1] * neg_inv_4pi


def _direct_2d_poly_re_term(
    tx: Any,
    ty: Any,
    sx: Any,
    sy: Any,
    sw: Any,
    poly_log: Any,
    poly_reg: Any,
    inv_rmax2: Any,
    neg_inv_4pi: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Real part of 2D Yukawa/Helmholtz direct P2P in ``s = r^2 / R_max^2``."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    s_raw = let(r2 * inv_rmax2)
    valid = let((r2 > eps_r2) & (s_raw <= one))
    safe_s = let(where(valid, s_raw, one))
    v_log = _horner_expr(safe_s, poly_log, deg_p1)
    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
    return where(valid, sw * (neg_inv_4pi * log(safe_s) * v_log + v_reg), zero)


def _direct_2d_poly_im_term(
    tx: Any,
    ty: Any,
    sx: Any,
    sy: Any,
    sw: Any,
    poly_log: Any,
    inv_rmax2: Any,
    quarter: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Imaginary part of 2D Helmholtz direct P2P ``(1/4) J_0(kr)``."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    s_raw = let(r2 * inv_rmax2)
    valid = let((r2 > eps_r2) & (s_raw <= one))
    safe_s = let(where(valid, s_raw, one))
    return where(valid, sw * quarter * _horner_expr(safe_s, poly_log, deg_p1), zero)


@kernel
def unified_direct_p2p_2d_poly_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    inv_rmax2: T_val,
    neg_inv_4pi: T_val,
    quarter: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 4,
    is_helmholtz: Const[int] = 0,
):
    """Portable 2D Yukawa/Helmholtz polynomial-Bessel direct P2P (zero ``sqrt``)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            pot_re[tc, lt] = zero
            pot_im[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_re[tc, lt] += reduce_sum(
                    _direct_2d_poly_re_term(
                        tx,
                        ty,
                        cx[sc, ls],
                        cy[sc, ls],
                        cw[sc, ls],
                        poly_log,
                        poly_reg,
                        inv_rmax2,
                        neg_inv_4pi,
                        eps_r2,
                        one,
                        zero,
                        deg_p1,
                    )
                    for ls in cx.dom[sc]
                )
                if is_helmholtz == 1:
                    pot_im[tc, lt] += reduce_sum(
                        _direct_2d_poly_im_term(
                            tx,
                            ty,
                            cx[sc, ls],
                            cy[sc, ls],
                            cw[sc, ls],
                            poly_log,
                            inv_rmax2,
                            quarter,
                            eps_r2,
                            one,
                            zero,
                            deg_p1,
                        )
                        for ls in cx.dom[sc]
                    )


@kernel
def unified_direct_p2p_2d_poly_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    inv_rmax2: T_val,
    neg_inv_4pi: T_val,
    quarter: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
    is_helmholtz: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 2D Yukawa/Helmholtz polynomial-Bessel direct P2P."""
    for tc in pot_re.dom:
        acc_re = scratch((blk,), dtype=T_val)
        acc_im = scratch((blk,), dtype=T_val)
        for lt0 in acc_re.dom:
            acc_re[lt0] = zero
            acc_im[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((3,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cw[sc, ls]
                for lt in acc_re.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    r2 = dx * dx + dy * dy
                    s_raw = r2 * inv_rmax2
                    safe_s = where(r2 > eps_r2, where(s_raw <= one, s_raw, one), one)
                    v_log = _horner_expr(safe_s, poly_log, deg_p1)
                    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
                    w_eff = where(
                        r2 > eps_r2, where(s_raw <= one, sval[2], zero), zero
                    )
                    acc_re[lt] += w_eff * (neg_inv_4pi * log(safe_s) * v_log + v_reg)
                    if is_helmholtz == 1:
                        acc_im[lt] += w_eff * quarter * v_log
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc_re[lt1]
            pot_im[tc, lt1] = acc_im[lt1]


@kernel
def unified_direct_p2p_2d_poly_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    inv_rmax2: T_val,
    neg_inv_4pi: T_val,
    quarter: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
    is_helmholtz: Const[int] = 0,
):
    """Multi-RHS zero-gather AVX-512 SIMD 2D polynomial-Bessel direct P2P."""
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
                pot_im[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((2,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                k_re = scratch((blk,), dtype=T_val)
                k_im = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    r2 = dx * dx + dy * dy
                    s_raw = r2 * inv_rmax2
                    safe_s = where(r2 > eps_r2, where(s_raw <= one, s_raw, one), one)
                    v_log = _horner_expr(safe_s, poly_log, deg_p1)
                    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
                    k_re[lt] = where(
                        r2 > eps_r2,
                        where(
                            s_raw <= one,
                            neg_inv_4pi * log(safe_s) * v_log + v_reg,
                            zero,
                        ),
                        zero,
                    )
                    if is_helmholtz == 1:
                        k_im[lt] = where(
                            r2 > eps_r2,
                            where(s_raw <= one, quarter * v_log, zero),
                            zero,
                        )
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_re.dom:
                        pot_re[tc, r_idx, lt2] += k_re[lt2] * wval[0]
                        if is_helmholtz == 1:
                            pot_im[tc, r_idx, lt2] += k_im[lt2] * wval[0]


def _direct_3d_re_term(
    tx: Any,
    ty: Any,
    tz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    sw: Any,
    param: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    kernel_id: int,
) -> Any:
    """Real part of a single 3D direct List-1 P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    nz = let(r2 > eps_r2)
    r = let(sqrt(where(nz, r2, one)))
    w_over_r = let(where(nz, sw, zero) / r)
    if kernel_id == 0:
        return w_over_r
    if kernel_id == 1:
        return w_over_r * exp(-param * r)
    return w_over_r * cos(param * r)


def _direct_3d_im_term(
    tx: Any,
    ty: Any,
    tz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    sw: Any,
    param: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
) -> Any:
    """Imaginary part of a single 3D direct Helmholtz List-1 P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    nz = let(r2 > eps_r2)
    r = let(sqrt(where(nz, r2, one)))
    return (where(nz, sw, zero) / r) * sin(param * r)


@kernel
def unified_direct_p2p_3d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    kernel_id: Const[int] = 0,
):
    """Portable 3D contiguous-chunk direct List-1 P2P (GPU/OpenCL)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            tz = cz[tc, lt]
            pot_re[tc, lt] = zero
            pot_im[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_re[tc, lt] += inv_4pi * reduce_sum(
                    _direct_3d_re_term(
                        tx,
                        ty,
                        tz,
                        cx[sc, ls],
                        cy[sc, ls],
                        cz[sc, ls],
                        cw[sc, ls],
                        param,
                        eps_r2,
                        one,
                        zero,
                        kernel_id,
                    )
                    for ls in cx.dom[sc]
                )
                if kernel_id == 2:
                    pot_im[tc, lt] += inv_4pi * reduce_sum(
                        _direct_3d_im_term(
                            tx,
                            ty,
                            tz,
                            cx[sc, ls],
                            cy[sc, ls],
                            cz[sc, ls],
                            cw[sc, ls],
                            param,
                            eps_r2,
                            one,
                            zero,
                        )
                        for ls in cx.dom[sc]
                    )


@kernel
def unified_direct_p2p_3d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    kernel_id: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 3D direct List-1 P2P (0=Lap, 1=Yuk, 2=Helm)."""
    for tc in pot_re.dom:
        acc_re = scratch((blk,), dtype=T_val)
        acc_im = scratch((blk,), dtype=T_val)
        for lt0 in acc_re.dom:
            acc_re[lt0] = zero
            acc_im[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((4,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cz[sc, ls]
                sval[3] = cw[sc, ls]
                for lt in acc_re.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    dz = cz[tc, lt] - sval[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    w_over_r = where(r2 > eps_r2, sval[3], zero) / r
                    if kernel_id == 0:
                        acc_re[lt] += w_over_r
                    elif kernel_id == 1:
                        acc_re[lt] += w_over_r * exp(-param * r)
                    else:
                        acc_re[lt] += w_over_r * cos(param * r)
                        acc_im[lt] += w_over_r * sin(param * r)
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc_re[lt1] * inv_4pi
            pot_im[tc, lt1] = acc_im[lt1] * inv_4pi


@kernel
def unified_direct_p2p_3d_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    kernel_id: Const[int] = 0,
):
    """Multi-RHS zero-gather AVX-512 SIMD 3D direct List-1 P2P."""
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
                pot_im[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                spos[2] = cz[sc, ls]
                k_re = scratch((blk,), dtype=T_val)
                k_im = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    dz = cz[tc, lt] - spos[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    inv_r = where(r2 > eps_r2, inv_4pi, zero) / r
                    if kernel_id == 0:
                        k_re[lt] = inv_r
                    elif kernel_id == 1:
                        k_re[lt] = inv_r * exp(-param * r)
                    else:
                        k_re[lt] = inv_r * cos(param * r)
                        k_im[lt] = inv_r * sin(param * r)
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_re.dom:
                        pot_re[tc, r_idx, lt2] += k_re[lt2] * wval[0]
                        if kernel_id == 2:
                            pot_im[tc, r_idx, lt2] += k_im[lt2] * wval[0]


@kernel
def unified_direct_p2p_3d_yukawa_poly_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_r: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 9,
    n_sq: Const[int] = 0,
):
    """Portable 3D Yukawa Chebyshev/Estrin direct List-1 P2P (zero ``exp``)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            tz = cz[tc, lt]
            acc = scratch((1,), dtype=T_val)
            acc[0] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in cx.dom[sc]:
                    dx = tx - cx[sc, ls]
                    dy = ty - cy[sc, ls]
                    dz = tz - cz[sc, ls]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    w_over_r = (
                        where(
                            r2 > eps_r2, where(r2 <= r_max2, cw[sc, ls], zero), zero
                        )
                        / r
                    )
                    tmp = scratch((3,), dtype=T_val)
                    tmp[0] = where(
                        r2 > eps_r2,
                        where(r2 <= r_max2, r * scale_r - one, zero),
                        zero,
                    )
                    tmp[1] = tmp[0] * tmp[0]
                    tmp[2] = _estrin_evenodd_expr(tmp[0], tmp[1], poly_c, deg_p1)
                    for _ in range(n_sq):
                        tmp[2] = tmp[2] * tmp[2]
                    acc[0] += w_over_r * tmp[2]
            pot_re[tc, lt] = acc[0] * inv_4pi


@kernel
def unified_direct_p2p_3d_yukawa_poly_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_r: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
    n_sq: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 3D Yukawa Chebyshev/Estrin direct P2P."""
    for tc in pot_re.dom:
        acc = scratch((blk,), dtype=T_val)
        for lt0 in acc.dom:
            acc[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((4,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cz[sc, ls]
                sval[3] = cw[sc, ls]
                wr_buf = scratch((blk,), dtype=T_val)
                z_buf = scratch((blk,), dtype=T_val)
                z2_buf = scratch((blk,), dtype=T_val)
                y_buf = scratch((blk,), dtype=T_val)
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    dz = cz[tc, lt] - sval[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    wr_buf[lt] = (
                        where(r2 > eps_r2, where(r2 <= r_max2, sval[3], zero), zero)
                        / r
                    )
                    z_buf[lt] = where(
                        r2 > eps_r2,
                        where(r2 <= r_max2, r * scale_r - one, zero),
                        zero,
                    )
                    z2_buf[lt] = z_buf[lt] * z_buf[lt]
                    y_buf[lt] = _estrin_evenodd_expr(
                        z_buf[lt], z2_buf[lt], poly_c, deg_p1
                    )
                for _ in range(n_sq):
                    for lt_sq in acc.dom:
                        y_buf[lt_sq] = y_buf[lt_sq] * y_buf[lt_sq]
                for lt_a in acc.dom:
                    acc[lt_a] += wr_buf[lt_a] * y_buf[lt_a]
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc[lt1] * inv_4pi


@kernel
def unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_r: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
    n_sq: Const[int] = 0,
):
    """Multi-RHS zero-gather AVX-512 SIMD 3D Yukawa Chebyshev/Estrin direct P2P."""
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                spos[2] = cz[sc, ls]
                wr_buf = scratch((blk,), dtype=T_val)
                z_buf = scratch((blk,), dtype=T_val)
                z2_buf = scratch((blk,), dtype=T_val)
                y_buf = scratch((blk,), dtype=T_val)
                k_re = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    dz = cz[tc, lt] - spos[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    wr_buf[lt] = (
                        where(r2 > eps_r2, where(r2 <= r_max2, inv_4pi, zero), zero)
                        / r
                    )
                    z_buf[lt] = where(
                        r2 > eps_r2,
                        where(r2 <= r_max2, r * scale_r - one, zero),
                        zero,
                    )
                    z2_buf[lt] = z_buf[lt] * z_buf[lt]
                    y_buf[lt] = _estrin_evenodd_expr(
                        z_buf[lt], z2_buf[lt], poly_c, deg_p1
                    )
                for _ in range(n_sq):
                    for lt_sq in k_re.dom:
                        y_buf[lt_sq] = y_buf[lt_sq] * y_buf[lt_sq]
                for lt_k in k_re.dom:
                    k_re[lt_k] = wr_buf[lt_k] * y_buf[lt_k]
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_re.dom:
                        pot_re[tc, r_idx, lt2] += k_re[lt2] * wval[0]


@kernel
def unified_direct_p2p_3d_helmholtz_poly_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_cos: Arr[Fin[deg_p1], T_val],
    poly_sin: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_z: T_val,
    param: T_val,
    inv_2pi: T_val,
    cw_c1: T_val,
    cw_c2: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 7,
    use_range_reduce: Const[int] = 0,
):
    """Portable 3D Helmholtz Chebyshev/Estrin direct P2P (zero ``cos/sin``)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            tz = cz[tc, lt]
            acc = scratch((2,), dtype=T_val)
            acc[0] = zero
            acc[1] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in cx.dom[sc]:
                    dx = tx - cx[sc, ls]
                    dy = ty - cy[sc, ls]
                    dz = tz - cz[sc, ls]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    w_m = where(
                        r2 > eps_r2, where(r2 <= r_max2, cw[sc, ls], zero), zero
                    )
                    tmp = scratch((4,), dtype=T_val)
                    tmp[0] = w_m / r
                    if use_range_reduce == 0:
                        tmp[1] = w_m
                        tmp[2] = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r2 * scale_z - one, zero),
                            zero,
                        )
                    else:
                        u = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r * param, zero),
                            zero,
                        )
                        m_red = rint(u * inv_2pi)
                        t = (u - m_red * cw_c1) - m_red * cw_c2
                        tmp[1] = tmp[0] * t
                        tmp[2] = (t * t) * scale_z - one
                    tmp[3] = tmp[2] * tmp[2]
                    acc[0] += tmp[0] * _estrin_evenodd_expr(
                        tmp[2], tmp[3], poly_cos, deg_p1
                    )
                    acc[1] += tmp[1] * _estrin_evenodd_expr(
                        tmp[2], tmp[3], poly_sin, deg_p1
                    )
            pot_re[tc, lt] = acc[0] * inv_4pi
            pot_im[tc, lt] = acc[1] * inv_4pi


@kernel
def unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_cos: Arr[Fin[deg_p1], T_val],
    poly_sin: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_z: T_val,
    param: T_val,
    inv_2pi: T_val,
    cw_c1: T_val,
    cw_c2: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
    use_range_reduce: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 3D Helmholtz Chebyshev/Estrin direct P2P."""
    for tc in pot_re.dom:
        acc_re = scratch((blk,), dtype=T_val)
        acc_im = scratch((blk,), dtype=T_val)
        for lt0 in acc_re.dom:
            acc_re[lt0] = zero
            acc_im[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((4,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cz[sc, ls]
                sval[3] = cw[sc, ls]
                wr_buf = scratch((blk,), dtype=T_val)
                wi_buf = scratch((blk,), dtype=T_val)
                z_buf = scratch((blk,), dtype=T_val)
                z2_buf = scratch((blk,), dtype=T_val)
                for lt in acc_re.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    dz = cz[tc, lt] - sval[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    w_m = where(
                        r2 > eps_r2, where(r2 <= r_max2, sval[3], zero), zero
                    )
                    wr_buf[lt] = w_m / r
                    if use_range_reduce == 0:
                        wi_buf[lt] = w_m
                        z_buf[lt] = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r2 * scale_z - one, zero),
                            zero,
                        )
                    else:
                        u = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r * param, zero),
                            zero,
                        )
                        m_red = rint(u * inv_2pi)
                        t = (u - m_red * cw_c1) - m_red * cw_c2
                        wi_buf[lt] = wr_buf[lt] * t
                        z_buf[lt] = (t * t) * scale_z - one
                    z2_buf[lt] = z_buf[lt] * z_buf[lt]
                for lt2 in acc_re.dom:
                    acc_re[lt2] += wr_buf[lt2] * _estrin_evenodd_expr(
                        z_buf[lt2], z2_buf[lt2], poly_cos, deg_p1
                    )
                    acc_im[lt2] += wi_buf[lt2] * _estrin_evenodd_expr(
                        z_buf[lt2], z2_buf[lt2], poly_sin, deg_p1
                    )
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc_re[lt1] * inv_4pi
            pot_im[tc, lt1] = acc_im[lt1] * inv_4pi


@kernel
def unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_cos: Arr[Fin[deg_p1], T_val],
    poly_sin: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_z: T_val,
    param: T_val,
    inv_2pi: T_val,
    cw_c1: T_val,
    cw_c2: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
    use_range_reduce: Const[int] = 0,
):
    """Multi-RHS zero-gather AVX-512 3D Helmholtz Chebyshev/Estrin direct P2P."""
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
                pot_im[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                spos[2] = cz[sc, ls]
                wr_buf = scratch((blk,), dtype=T_val)
                wi_buf = scratch((blk,), dtype=T_val)
                z_buf = scratch((blk,), dtype=T_val)
                z2_buf = scratch((blk,), dtype=T_val)
                k_re = scratch((blk,), dtype=T_val)
                k_im = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    dz = cz[tc, lt] - spos[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    m_eff = where(
                        r2 > eps_r2, where(r2 <= r_max2, inv_4pi, zero), zero
                    )
                    wr_buf[lt] = m_eff / r
                    if use_range_reduce == 0:
                        wi_buf[lt] = m_eff
                        z_buf[lt] = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r2 * scale_z - one, zero),
                            zero,
                        )
                    else:
                        u = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r * param, zero),
                            zero,
                        )
                        m_red = rint(u * inv_2pi)
                        t = (u - m_red * cw_c1) - m_red * cw_c2
                        wi_buf[lt] = wr_buf[lt] * t
                        z_buf[lt] = (t * t) * scale_z - one
                    z2_buf[lt] = z_buf[lt] * z_buf[lt]
                for lt2 in k_re.dom:
                    k_re[lt2] = wr_buf[lt2] * _estrin_evenodd_expr(
                        z_buf[lt2], z2_buf[lt2], poly_cos, deg_p1
                    )
                    k_im[lt2] = wi_buf[lt2] * _estrin_evenodd_expr(
                        z_buf[lt2], z2_buf[lt2], poly_sin, deg_p1
                    )
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt3 in k_re.dom:
                        pot_re[tc, r_idx, lt3] += k_re[lt3] * wval[0]
                        pot_im[tc, r_idx, lt3] += k_im[lt3] * wval[0]


# ---------------------------------------------------------------------------
# 5. Checked OpenCL CPU/GPU Schedules (0 WARP_TAIL_WASTE)
# ---------------------------------------------------------------------------


def _sched_1d_opencl(
    knl: Any,
    outer_loop_name: str,
    transform: str,
    wg_size: int = 32,
) -> Schedule:
    """Build a checked 1D OpenCL schedule for CPU or GPU."""
    return parallel_1d(knl, getattr(knl, outer_loop_name), transform, wg_size)


def unified_orbit_gather_schedule(
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for ``unified_orbit_gather_kernel``."""
    k = unified_orbit_gather_kernel
    return parallel_2d(k, k.p, k.m, transform, wg_size, outer_wg)


def unified_orbit_scatter_schedule(
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for ``unified_orbit_scatter_kernel``."""
    k = unified_orbit_scatter_kernel
    return parallel_2d(k, k.p, k.m, transform, wg_size, outer_wg)


def unified_dense_gemm_schedule(
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for ``unified_dense_gemm_kernel``."""
    k = unified_dense_gemm_kernel
    return parallel_2d(k, k.m, k.n, transform, wg_size, outer_wg)


def unified_anterpolate_schedule(
    dim: int,
    q_ord: int,
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked OpenCL schedule for 1D/2D/3D Chebyshev modal anterpolation."""
    base = {
        1: unified_anterpolate_1d_kernel,
        2: unified_anterpolate_2d_kernel,
        3: unified_anterpolate_3d_kernel,
    }[dim]
    knl = base.specialize(q_ord=int(q_ord))
    return parallel_2d(knl, knl.b, knl.m, transform, wg_size, outer_wg)


def unified_interpolate_schedule(
    dim: int,
    q_ord: int,
    transform: str = "cpu",
    wg_size: int = 32,
) -> Schedule:
    """Checked OpenCL schedule for 1D/2D/3D Chebyshev modal interpolation."""
    base = {
        1: unified_interpolate_1d_kernel,
        2: unified_interpolate_2d_kernel,
        3: unified_interpolate_3d_kernel,
    }[dim]
    knl = base.specialize(q_ord=int(q_ord))
    return _sched_1d_opencl(knl, "b", transform, wg_size=wg_size)


def unified_microcore_short_schedule(
    dim: int,
    deg_p1: int,
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for chunked short-range micro-core P2P."""
    base = {
        1: unified_microcore_short_1d_kernel,
        2: unified_microcore_short_2d_kernel,
        3: unified_microcore_short_3d_kernel,
    }[dim]
    knl = base.specialize(deg_p1=int(deg_p1))
    return parallel_2d(knl, knl.tc, knl.lt, transform, wg_size, outer_wg)


def unified_direct_p2p_schedule(
    dim: int,
    kernel_id: int = 0,
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
    *,
    deg_p1: int = 17,
    n_sq: int = 0,
    use_range_reduce: int = 0,
    use_poly: bool = False,
) -> Schedule:
    """Checked 2D OpenCL schedule for chunked direct 1D/2D/3D List-1 P2P."""
    if dim == 1:
        knl = unified_direct_p2p_1d_kernel.specialize(kernel_id=int(kernel_id))
    elif dim == 2:
        if kernel_id == 0:
            knl = unified_direct_p2p_2d_laplace_kernel
        else:
            knl = unified_direct_p2p_2d_poly_kernel.specialize(
                deg_p1=int(deg_p1), is_helmholtz=1 if kernel_id == 2 else 0
            )
    elif dim == 3:
        if use_poly and kernel_id == 1:
            knl = unified_direct_p2p_3d_yukawa_poly_kernel.specialize(
                deg_p1=int(deg_p1), n_sq=int(n_sq)
            )
        elif use_poly and kernel_id == 2:
            knl = unified_direct_p2p_3d_helmholtz_poly_kernel.specialize(
                deg_p1=int(deg_p1), use_range_reduce=int(use_range_reduce)
            )
        else:
            knl = unified_direct_p2p_3d_kernel.specialize(kernel_id=int(kernel_id))
    else:
        raise ValueError(f"Unsupported dim={dim!r}")
    return parallel_2d(knl, knl.tc, knl.lt, transform, wg_size, outer_wg)


# ---------------------------------------------------------------------------
# 6. Cached Native-C AVX-512 OpenMP Schedules (backend="loopty-c")
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def compile_cheb_table_c(
    q_ord: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C 1D Chebyshev basis table evaluator."""
    k = unified_cheb_table_1d_kernel.specialize(
        T_val=np.dtype(dtype_str), q_ord=int(q_ord)
    )
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.i).with_host_isa()
    )


@lru_cache(maxsize=16)
def compile_anterpolate_tab_c(
    dim: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached fast tabulated Native-C modal anterpolation kernel."""
    base = {
        1: unified_anterpolate_1d_tab_c_kernel,
        2: unified_anterpolate_2d_tab_c_kernel,
        3: unified_anterpolate_3d_tab_c_kernel,
    }[dim]
    k = base.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=16)
def compile_interpolate_tab_c(
    dim: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached fast tabulated Native-C modal interpolation kernel."""
    base = {
        1: unified_interpolate_1d_tab_c_kernel,
        2: unified_interpolate_2d_tab_c_kernel,
        3: unified_interpolate_3d_tab_c_kernel,
    }[dim]
    k = base.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_anterpolate_c(
    dim: int, q_ord: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C Chebyshev anterpolation kernel for *dim*, *q_ord*."""
    dt = np.dtype(dtype_str)
    base = {
        1: unified_anterpolate_1d_kernel,
        2: unified_anterpolate_2d_kernel,
        3: unified_anterpolate_3d_kernel,
    }[dim]
    k = base.specialize(T_val=dt, q_ord=int(q_ord))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_interpolate_c(
    dim: int, q_ord: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C Chebyshev interpolation kernel for *dim*, *q_ord*."""
    dt = np.dtype(dtype_str)
    base = {
        1: unified_interpolate_1d_kernel,
        2: unified_interpolate_2d_kernel,
        3: unified_interpolate_3d_kernel,
    }[dim]
    k = base.specialize(T_val=dt, q_ord=int(q_ord))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=16)
def compile_orbit_gather_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C :math:`B_d` orbit gather kernel."""
    k = unified_orbit_gather_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.p).with_host_isa()
    )


@lru_cache(maxsize=16)
def compile_orbit_scatter_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C :math:`B_d` orbit scatter kernel."""
    k = unified_orbit_scatter_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.p).with_host_isa()
    )


@lru_cache(maxsize=16)
def compile_dense_gemm_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C fallback dense GEMM kernel."""
    k = unified_dense_gemm_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.m).with_host_isa()
    )


@lru_cache(maxsize=16)
def compile_tiled_gemm_c(
    dtype_str: str = "float64", tile_m: int = 6, tile_n: int = 16
) -> NativeCKernel:
    """Compile cached Native-C register-tiled AVX-512 GEMM kernel."""
    k = unified_tiled_gemm_c_kernel.specialize(
        T_val=np.dtype(dtype_str), tile_m=int(tile_m), tile_n=int(tile_n)
    )
    sched = (
        Schedule(k, target="c").parallel(k.g).unroll(k.mi).simd(k.ni).with_host_isa()
    )
    return compile_native_c_schedule(sched)


@lru_cache(maxsize=64)
def compile_microcore_short_c(
    dim: int, deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached zero-gather AVX-512 SIMD short-range Horner P2P kernel."""
    dt = np.dtype(dtype_str)
    base = {
        1: unified_microcore_short_1d_simd_c_kernel,
        2: unified_microcore_short_2d_simd_c_kernel,
        3: unified_microcore_short_3d_simd_c_kernel,
    }[dim]
    k = base.specialize(T_val=dt, blk=int(blk), deg_p1=int(deg_p1))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.tc).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_microcore_short_mrhs_c(
    dim: int, deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS zero-gather AVX-512 SIMD short-range P2P kernel."""
    dt = np.dtype(dtype_str)
    base = {
        2: unified_microcore_short_2d_mrhs_c_kernel,
        3: unified_microcore_short_3d_mrhs_c_kernel,
    }[dim]
    k = base.specialize(T_val=dt, blk=int(blk), deg_p1=int(deg_p1))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.tc).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_direct_p2p_c(
    dim: int,
    kernel_id: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
    deg_p1: int = 17,
) -> NativeCKernel:
    """Compile cached zero-gather AVX-512 SIMD direct List-1 P2P kernel."""
    dt = np.dtype(dtype_str)
    if dim == 1:
        k = unified_direct_p2p_1d_simd_c_kernel.specialize(
            T_val=dt, blk=int(blk), kernel_id=int(kernel_id)
        )
    elif dim == 2:
        if kernel_id == 0:
            k = unified_direct_p2p_2d_laplace_simd_c_kernel.specialize(
                T_val=dt, blk=int(blk)
            )
        else:
            k = unified_direct_p2p_2d_poly_simd_c_kernel.specialize(
                T_val=dt,
                blk=int(blk),
                deg_p1=int(deg_p1),
                is_helmholtz=1 if kernel_id == 2 else 0,
            )
    elif dim == 3:
        k = unified_direct_p2p_3d_simd_c_kernel.specialize(
            T_val=dt, blk=int(blk), kernel_id=int(kernel_id)
        )
    else:
        raise ValueError(f"Unsupported dim={dim!r}")
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.tc).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_direct_p2p_mrhs_c(
    dim: int,
    kernel_id: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
    deg_p1: int = 17,
) -> NativeCKernel:
    """Compile cached multi-RHS zero-gather AVX-512 SIMD direct List-1 P2P."""
    dt = np.dtype(dtype_str)
    if dim == 2:
        k = unified_direct_p2p_2d_poly_mrhs_c_kernel.specialize(
            T_val=dt,
            blk=int(blk),
            deg_p1=int(deg_p1),
            is_helmholtz=1 if kernel_id == 2 else 0,
        )
    elif dim == 3:
        k = unified_direct_p2p_3d_mrhs_c_kernel.specialize(
            T_val=dt, blk=int(blk), kernel_id=int(kernel_id)
        )
    else:
        raise ValueError(f"Unsupported dim={dim!r}")
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.tc).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_yukawa_poly_c(
    deg_p1: int,
    n_sq: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached zero-gather AVX-512 3D Yukawa Chebyshev/Estrin direct P2P."""
    k = unified_direct_p2p_3d_yukawa_poly_simd_c_kernel.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        deg_p1=int(deg_p1),
        n_sq=int(n_sq),
    )
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.tc).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_yukawa_poly_mrhs_c(
    deg_p1: int,
    n_sq: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached multi-RHS AVX-512 3D Yukawa Chebyshev/Estrin direct P2P."""
    k = unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        deg_p1=int(deg_p1),
        n_sq=int(n_sq),
    )
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.tc).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_helmholtz_poly_c(
    deg_p1: int,
    use_range_reduce: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached zero-gather AVX-512 3D Helmholtz Chebyshev direct P2P."""
    k = unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        deg_p1=int(deg_p1),
        use_range_reduce=int(use_range_reduce),
    )
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.tc).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_helmholtz_poly_mrhs_c(
    deg_p1: int,
    use_range_reduce: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached multi-RHS AVX-512 3D Helmholtz Chebyshev/Estrin direct P2P."""
    k = unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        deg_p1=int(deg_p1),
        use_range_reduce=int(use_range_reduce),
    )
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.tc).with_host_isa()
    )


# ---------------------------------------------------------------------------
# 7. OpenCL Launch Helpers (backend="opencl")
# ---------------------------------------------------------------------------


_OPENCL_COMPILED_CACHE_MAX = 64
_OPENCL_COMPILED_CACHE: OrderedDict[tuple[int, str], tuple[Any, Any]] = (
    OrderedDict()
)


def _launch_compiled_opencl(
    sched: Schedule,
    queue: cl.CommandQueue,
    args: dict[str, Any],
) -> cl.Event:
    """Compile (in a bounded LRU cache keyed by context + schedule) and launch."""
    dev_arrays: list[Any] = []
    for val in args.values():
        if isinstance(val, cla.Array):
            dev_arrays.append(val)
        elif isinstance(val, Rows):
            if isinstance(val.values, cla.Array):
                dev_arrays.append(val.values)
            if isinstance(val.offsets, cla.Array):
                dev_arrays.append(val.offsets)
    ctx = queue.context
    cache_key = (id(ctx), repr(sched))
    entry = _OPENCL_COMPILED_CACHE.get(cache_key)
    compiled = None
    if entry is not None:
        ctx_ref, cached_compiled = entry
        if ctx_ref() is ctx:
            _OPENCL_COMPILED_CACHE.move_to_end(cache_key)
            compiled = cached_compiled
        else:
            del _OPENCL_COMPILED_CACHE[cache_key]
    if compiled is None:
        compiled = sched.compiled(ctx)
        _OPENCL_COMPILED_CACHE[cache_key] = (weak_ref(ctx), compiled)
        while len(_OPENCL_COMPILED_CACHE) > _OPENCL_COMPILED_CACHE_MAX:
            _OPENCL_COMPILED_CACHE.popitem(last=False)
    evts = collect_events(None, *dev_arrays)
    return compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)


def launch_opencl_2d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    inner_len: int,
    outer_len: int,
    dtype: np.dtype[Any],
    args: dict[str, Any],
) -> cl.Event:
    """Launch a checked 2D OpenCL schedule from this module on *queue*."""
    sched = select_2d_schedule(
        sched_fn, queue, transform, int(inner_len), int(outer_len)
    )
    sp = specialize_schedule(sched, ("T_val", np.dtype(dtype)))
    return _launch_compiled_opencl(sp, queue, args)


def launch_opencl_1d(
    sched: Schedule,
    queue: cl.CommandQueue,
    dtype: np.dtype[Any],
    args: dict[str, Any],
) -> cl.Event:
    """Launch a checked 1D OpenCL schedule from this module on *queue*."""
    sp = specialize_schedule(sched, ("T_val", np.dtype(dtype)))
    return _launch_compiled_opencl(sp, queue, args)


def to_cl(queue: cl.CommandQueue, ary: np.ndarray) -> cla.Array:
    """Upload a contiguous NumPy array onto *queue*."""
    return cla.to_device(queue, np.ascontiguousarray(ary))


__all__ = [
    "compile_anterpolate_c",
    "compile_anterpolate_tab_c",
    "compile_cheb_table_c",
    "compile_dense_gemm_c",
    "compile_direct_p2p_3d_helmholtz_poly_c",
    "compile_direct_p2p_3d_helmholtz_poly_mrhs_c",
    "compile_direct_p2p_3d_yukawa_poly_c",
    "compile_direct_p2p_3d_yukawa_poly_mrhs_c",
    "compile_direct_p2p_c",
    "compile_direct_p2p_mrhs_c",
    "compile_interpolate_c",
    "compile_interpolate_tab_c",
    "compile_microcore_short_c",
    "compile_microcore_short_mrhs_c",
    "compile_orbit_gather_c",
    "compile_orbit_scatter_c",
    "compile_tiled_gemm_c",
    "launch_opencl_1d",
    "launch_opencl_2d",
    "to_cl",
    "unified_anterpolate_1d_kernel",
    "unified_anterpolate_1d_tab_c_kernel",
    "unified_anterpolate_2d_kernel",
    "unified_anterpolate_2d_tab_c_kernel",
    "unified_anterpolate_3d_kernel",
    "unified_anterpolate_3d_tab_c_kernel",
    "unified_anterpolate_schedule",
    "unified_cheb_table_1d_kernel",
    "unified_dense_gemm_kernel",
    "unified_dense_gemm_schedule",
    "unified_direct_p2p_1d_kernel",
    "unified_direct_p2p_1d_simd_c_kernel",
    "unified_direct_p2p_2d_laplace_kernel",
    "unified_direct_p2p_2d_laplace_simd_c_kernel",
    "unified_direct_p2p_2d_poly_kernel",
    "unified_direct_p2p_2d_poly_mrhs_c_kernel",
    "unified_direct_p2p_2d_poly_simd_c_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel",
    "unified_direct_p2p_3d_kernel",
    "unified_direct_p2p_3d_mrhs_c_kernel",
    "unified_direct_p2p_3d_simd_c_kernel",
    "unified_direct_p2p_3d_yukawa_poly_kernel",
    "unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel",
    "unified_direct_p2p_3d_yukawa_poly_simd_c_kernel",
    "unified_direct_p2p_schedule",
    "unified_interpolate_1d_kernel",
    "unified_interpolate_1d_tab_c_kernel",
    "unified_interpolate_2d_kernel",
    "unified_interpolate_2d_tab_c_kernel",
    "unified_interpolate_3d_kernel",
    "unified_interpolate_3d_tab_c_kernel",
    "unified_interpolate_schedule",
    "unified_microcore_short_1d_kernel",
    "unified_microcore_short_1d_simd_c_kernel",
    "unified_microcore_short_2d_kernel",
    "unified_microcore_short_2d_mrhs_c_kernel",
    "unified_microcore_short_2d_simd_c_kernel",
    "unified_microcore_short_3d_kernel",
    "unified_microcore_short_3d_mrhs_c_kernel",
    "unified_microcore_short_3d_simd_c_kernel",
    "unified_microcore_short_schedule",
    "unified_orbit_gather_kernel",
    "unified_orbit_gather_schedule",
    "unified_orbit_scatter_kernel",
    "unified_orbit_scatter_schedule",
    "unified_tiled_gemm_c_kernel",
]
