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

from collections.abc import Callable
from functools import lru_cache
from typing import Any
from weakref import WeakKeyDictionary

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
from loopty.math import cos, exp, log, sin, sqrt, where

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
    n_cells,
    n_modes,
    n_pairs,
    n_m,
    n_k,
    n_n,
    n_blk,
    q_ord,
    tile_m,
    deg_p1,
) = dims(
    "n_pts n_boxes n_cells n_modes n_pairs n_m n_k n_n n_blk q_ord tile_m deg_p1"
)

bpts = Ragged("bpts")
bsrc = Ragged("bsrc")
cpts = Ragged("cpts")
csrc = Ragged("csrc")

T_val = DType("T_val", default=Real, kind="floating")


def _horner_expr(u: Any, poly_c: Any, deg_p1: int) -> Any:
    """Build an unrolled pure Horner polynomial expression for Loopty tracing."""
    val = poly_c[deg_p1 - 1]
    for d in range(deg_p1 - 2, -1, -1):
        val = val * u + poly_c[d]
    return val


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
    q_ord: Const[int] = 6,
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
    q_ord: Const[int] = 6,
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
    q_ord: Const[int] = 6,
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
    q_ord: Const[int] = 6,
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
    q_ord: Const[int] = 6,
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
    q_ord: Const[int] = 6,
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
    tile_m: Const[int] = 6,
    tile_n: Const[int] = 16,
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
# 3. Sub-Bucketed Micro-Core Short-Range Horner P2P (1D / 2D / 3D)
# ---------------------------------------------------------------------------


def _micro_1d_term(
    tx: Any,
    sx: Any,
    sw: Any,
    poly_c: Any,
    r_cut2: Any,
    inv_rcut: Any,
    deg_p1: int,
) -> Any:
    """Single 1D short-range Horner interaction contribution."""
    dx = let(tx - sx)
    r2 = let(dx * dx)
    in_ball = let((r2 > 1e-28) & (r2 < r_cut2))
    u = let(sqrt(where(in_ball, r2, 1.0)) * inv_rcut)
    return where(in_ball, sw * _horner_expr(u, poly_c, deg_p1), 0.0)


@kernel
def unified_microcore_short_1d_kernel(
    src_x: Arr[Fin[n_pts], T_val],
    src_w: Arr[Fin[n_pts], T_val],
    tgt_x: Arr[Fin[n_cells], cpts, T_val],
    cell_src: Arr[Fin[n_cells], csrc, Fin[n_pts]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    pot_io: Arr[Fin[n_cells], cpts, T_val],
    *,
    deg_p1: Const[int] = 13,
):
    """Branchless 1D sub-bucketed short-range Horner P2P for ``|x - y| < r_cut``."""
    for c in pot_io.dom:
        for lt in pot_io.dom[c]:
            tx = tgt_x[c, lt]
            pot_io[c, lt] += reduce_sum(
                _micro_1d_term(
                    tx,
                    src_x[cell_src[c, ls]],
                    src_w[cell_src[c, ls]],
                    poly_c,
                    r_cut2,
                    inv_rcut,
                    deg_p1,
                )
                for ls in cell_src.dom[c]
            )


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
    deg_p1: int,
) -> Any:
    """Single 2D short-range Horner interaction contribution (zero ``sqrt``)."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    in_ball = let((r2 > 1e-28) & (r2 < r_cut2))
    safe_s = let(where(in_ball, r2 * inv_rcut2, 1.0))
    v_log = _horner_expr(safe_s, poly_log, deg_p1)
    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
    return where(in_ball, sw * (neg_inv_4pi * log(safe_s) * v_log + v_reg), 0.0)


@kernel
def unified_microcore_short_2d_kernel(
    src_x: Arr[Fin[n_pts], T_val],
    src_y: Arr[Fin[n_pts], T_val],
    src_w: Arr[Fin[n_pts], T_val],
    tgt_x: Arr[Fin[n_cells], cpts, T_val],
    tgt_y: Arr[Fin[n_cells], cpts, T_val],
    cell_src: Arr[Fin[n_cells], csrc, Fin[n_pts]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    neg_inv_4pi: T_val,
    pot_io: Arr[Fin[n_cells], cpts, T_val],
    *,
    deg_p1: Const[int] = 13,
):
    """Branchless 2D short-range P2P in ``s = r^2 / r_cut^2`` (zero ``sqrt``)."""
    for c in pot_io.dom:
        for lt in pot_io.dom[c]:
            tx = tgt_x[c, lt]
            ty = tgt_y[c, lt]
            pot_io[c, lt] += reduce_sum(
                _micro_2d_term(
                    tx,
                    ty,
                    src_x[cell_src[c, ls]],
                    src_y[cell_src[c, ls]],
                    src_w[cell_src[c, ls]],
                    poly_log,
                    poly_reg,
                    r_cut2,
                    inv_rcut2,
                    neg_inv_4pi,
                    deg_p1,
                )
                for ls in cell_src.dom[c]
            )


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
    deg_p1: int,
) -> Any:
    """Single 3D short-range Horner interaction contribution."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    in_ball = let((r2 > 1e-28) & (r2 < r_cut2))
    r = let(sqrt(where(in_ball, r2, 1.0)))
    u = let(r * inv_rcut)
    return where(in_ball, (sw * _horner_expr(u, poly_c, deg_p1)) / r, 0.0)


@kernel
def unified_microcore_short_3d_kernel(
    src_x: Arr[Fin[n_pts], T_val],
    src_y: Arr[Fin[n_pts], T_val],
    src_z: Arr[Fin[n_pts], T_val],
    src_w: Arr[Fin[n_pts], T_val],
    tgt_x: Arr[Fin[n_cells], cpts, T_val],
    tgt_y: Arr[Fin[n_cells], cpts, T_val],
    tgt_z: Arr[Fin[n_cells], cpts, T_val],
    cell_src: Arr[Fin[n_cells], csrc, Fin[n_pts]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_4pi: T_val,
    pot_io: Arr[Fin[n_cells], cpts, T_val],
    *,
    deg_p1: Const[int] = 13,
):
    """Branchless 3D short-range Horner P2P ``Horner(r/r_cut) / (4*pi*r)``."""
    for c in pot_io.dom:
        for lt in pot_io.dom[c]:
            tx = tgt_x[c, lt]
            ty = tgt_y[c, lt]
            tz = tgt_z[c, lt]
            pot_io[c, lt] += inv_4pi * reduce_sum(
                _micro_3d_term(
                    tx,
                    ty,
                    tz,
                    src_x[cell_src[c, ls]],
                    src_y[cell_src[c, ls]],
                    src_z[cell_src[c, ls]],
                    src_w[cell_src[c, ls]],
                    poly_c,
                    r_cut2,
                    inv_rcut,
                    deg_p1,
                )
                for ls in cell_src.dom[c]
            )


# ---------------------------------------------------------------------------
# 4. Direct 3^d-Box List-1 P2P (1D / 2D / 3D, Laplace / Yukawa / Helmholtz)
# ---------------------------------------------------------------------------


def _direct_1d_term(tx: Any, sx: Any, sw: Any, param: Any, kernel_id: int) -> Any:
    """Single 1D direct List-1 P2P interaction."""
    dx = let(tx - sx)
    r2 = let(dx * dx)
    nz = let(r2 > 1e-28)
    r = let(sqrt(where(nz, r2, 1.0)))
    if kernel_id == 0:
        return where(nz, sw * (-0.5 * r), 0.0)
    return where(nz, sw * exp(-param * r) / (2.0 * param), 0.0)


@kernel
def unified_direct_p2p_1d_kernel(
    src_x: Arr[Fin[n_pts], T_val],
    src_w: Arr[Fin[n_pts], T_val],
    tgt_x: Arr[Fin[n_boxes], bpts, T_val],
    box_src: Arr[Fin[n_boxes], bsrc, Fin[n_pts]],
    param: T_val,
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
    *,
    kernel_id: Const[int] = 0,
):
    """Direct 1D 3-box List-1 P2P (``kernel_id``: 0=Laplace, 1=Yukawa)."""
    for b in pot_out.dom:
        for lt in pot_out.dom[b]:
            tx = tgt_x[b, lt]
            pot_out[b, lt] = reduce_sum(
                _direct_1d_term(
                    tx,
                    src_x[box_src[b, ls]],
                    src_w[box_src[b, ls]],
                    param,
                    kernel_id,
                )
                for ls in box_src.dom[b]
            )


def _direct_2d_lap_term(tx: Any, ty: Any, sx: Any, sy: Any, sw: Any) -> Any:
    """Single 2D direct Laplace P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    nz = let(r2 > 1e-28)
    return where(nz, sw * log(where(nz, r2, 1.0)), 0.0)


@kernel
def unified_direct_p2p_2d_laplace_kernel(
    src_x: Arr[Fin[n_pts], T_val],
    src_y: Arr[Fin[n_pts], T_val],
    src_w: Arr[Fin[n_pts], T_val],
    tgt_x: Arr[Fin[n_boxes], bpts, T_val],
    tgt_y: Arr[Fin[n_boxes], bpts, T_val],
    box_src: Arr[Fin[n_boxes], bsrc, Fin[n_pts]],
    neg_inv_4pi: T_val,
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
):
    """Direct 2D 9-box List-1 Laplace P2P ``-ln(r^2) / (4*pi)``."""
    for b in pot_out.dom:
        for lt in pot_out.dom[b]:
            tx = tgt_x[b, lt]
            ty = tgt_y[b, lt]
            pot_out[b, lt] = neg_inv_4pi * reduce_sum(
                _direct_2d_lap_term(
                    tx,
                    ty,
                    src_x[box_src[b, ls]],
                    src_y[box_src[b, ls]],
                    src_w[box_src[b, ls]],
                )
                for ls in box_src.dom[b]
            )


def _direct_3d_re_term(
    tx: Any,
    ty: Any,
    tz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    sw: Any,
    param: Any,
    kernel_id: int,
) -> Any:
    """Real part of a single 3D direct List-1 P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    nz = let(r2 > 1e-28)
    r = let(sqrt(where(nz, r2, 1.0)))
    w_over_r = let(sw / r)
    if kernel_id == 0:
        return where(nz, w_over_r, 0.0)
    if kernel_id == 1:
        return where(nz, w_over_r * exp(-param * r), 0.0)
    return where(nz, w_over_r * cos(param * r), 0.0)


def _direct_3d_im_term(
    tx: Any,
    ty: Any,
    tz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    sw: Any,
    param: Any,
) -> Any:
    """Imaginary part of a single 3D direct Helmholtz List-1 P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    nz = let(r2 > 1e-28)
    r = let(sqrt(where(nz, r2, 1.0)))
    return where(nz, (sw / r) * sin(param * r), 0.0)


@kernel
def unified_direct_p2p_3d_kernel(
    src_x: Arr[Fin[n_pts], T_val],
    src_y: Arr[Fin[n_pts], T_val],
    src_z: Arr[Fin[n_pts], T_val],
    src_w: Arr[Fin[n_pts], T_val],
    tgt_x: Arr[Fin[n_boxes], bpts, T_val],
    tgt_y: Arr[Fin[n_boxes], bpts, T_val],
    tgt_z: Arr[Fin[n_boxes], bpts, T_val],
    box_src: Arr[Fin[n_boxes], bsrc, Fin[n_pts]],
    param: T_val,
    inv_4pi: T_val,
    pot_re: Arr[Fin[n_boxes], bpts, T_val],
    pot_im: Arr[Fin[n_boxes], bpts, T_val],
    *,
    kernel_id: Const[int] = 0,
):
    """Direct 3D 27-box List-1 P2P (0=Laplace, 1=Yukawa, 2=Helmholtz split)."""
    for b in pot_re.dom:
        for lt in pot_re.dom[b]:
            tx = tgt_x[b, lt]
            ty = tgt_y[b, lt]
            tz = tgt_z[b, lt]
            pot_re[b, lt] = inv_4pi * reduce_sum(
                _direct_3d_re_term(
                    tx,
                    ty,
                    tz,
                    src_x[box_src[b, ls]],
                    src_y[box_src[b, ls]],
                    src_z[box_src[b, ls]],
                    src_w[box_src[b, ls]],
                    param,
                    kernel_id,
                )
                for ls in box_src.dom[b]
            )
            if kernel_id == 2:
                pot_im[b, lt] = inv_4pi * reduce_sum(
                    _direct_3d_im_term(
                        tx,
                        ty,
                        tz,
                        src_x[box_src[b, ls]],
                        src_y[box_src[b, ls]],
                        src_z[box_src[b, ls]],
                        src_w[box_src[b, ls]],
                        param,
                    )
                    for ls in box_src.dom[b]
                )
            else:
                pot_im[b, lt] = 0.0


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
) -> Schedule:
    """Checked OpenCL schedule for 1D/2D/3D short-range micro-core Horner P2P."""
    base = {
        1: unified_microcore_short_1d_kernel,
        2: unified_microcore_short_2d_kernel,
        3: unified_microcore_short_3d_kernel,
    }[dim]
    knl = base.specialize(deg_p1=int(deg_p1))
    return _sched_1d_opencl(knl, "c", transform, wg_size=wg_size)


def unified_direct_p2p_schedule(
    dim: int,
    kernel_id: int = 0,
    transform: str = "cpu",
    wg_size: int = 32,
) -> Schedule:
    """Checked OpenCL schedule for direct 1D/2D/3D List-1 P2P."""
    if dim == 1:
        knl = unified_direct_p2p_1d_kernel.specialize(kernel_id=int(kernel_id))
    elif dim == 2:
        knl = unified_direct_p2p_2d_laplace_kernel
    elif dim == 3:
        knl = unified_direct_p2p_3d_kernel.specialize(kernel_id=int(kernel_id))
    else:
        raise ValueError(f"Unsupported dim={dim!r}")
    return _sched_1d_opencl(knl, "b", transform, wg_size=wg_size)


# ---------------------------------------------------------------------------
# 6. Cached Native-C AVX-512 OpenMP Schedules (backend="loopty-c")
# ---------------------------------------------------------------------------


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
    dim: int, deg_p1: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C branchless short-range Horner P2P kernel."""
    dt = np.dtype(dtype_str)
    base = {
        1: unified_microcore_short_1d_kernel,
        2: unified_microcore_short_2d_kernel,
        3: unified_microcore_short_3d_kernel,
    }[dim]
    k = base.specialize(T_val=dt, deg_p1=int(deg_p1))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.c).with_host_isa()
    )


@lru_cache(maxsize=32)
def compile_direct_p2p_c(
    dim: int, kernel_id: int = 0, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C direct :math:`3^d`-box List-1 P2P kernel."""
    dt = np.dtype(dtype_str)
    if dim == 1:
        k = unified_direct_p2p_1d_kernel.specialize(
            T_val=dt, kernel_id=int(kernel_id)
        )
    elif dim == 2:
        k = unified_direct_p2p_2d_laplace_kernel.specialize(T_val=dt)
    elif dim == 3:
        k = unified_direct_p2p_3d_kernel.specialize(
            T_val=dt, kernel_id=int(kernel_id)
        )
    else:
        raise ValueError(f"Unsupported dim={dim!r}")
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


# ---------------------------------------------------------------------------
# 7. OpenCL Launch Helpers (backend="opencl")
# ---------------------------------------------------------------------------


_OPENCL_COMPILED_CACHE: WeakKeyDictionary[cl.Context, dict[Any, Any]] = (
    WeakKeyDictionary()
)


def _launch_compiled_opencl(
    sched: Schedule,
    queue: cl.CommandQueue,
    args: dict[str, Any],
) -> cl.Event:
    """Compile (cached per OpenCL context) and launch *sched* on *queue*."""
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
    ctx_cache = _OPENCL_COMPILED_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _OPENCL_COMPILED_CACHE[ctx] = ctx_cache
    compiled = ctx_cache.get(sched)
    if compiled is None:
        compiled = sched.compiled(ctx)
        ctx_cache[sched] = compiled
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
    "compile_dense_gemm_c",
    "compile_direct_p2p_c",
    "compile_interpolate_c",
    "compile_microcore_short_c",
    "compile_orbit_gather_c",
    "compile_orbit_scatter_c",
    "compile_tiled_gemm_c",
    "launch_opencl_1d",
    "launch_opencl_2d",
    "to_cl",
    "unified_anterpolate_1d_kernel",
    "unified_anterpolate_2d_kernel",
    "unified_anterpolate_3d_kernel",
    "unified_anterpolate_schedule",
    "unified_dense_gemm_kernel",
    "unified_dense_gemm_schedule",
    "unified_direct_p2p_1d_kernel",
    "unified_direct_p2p_2d_laplace_kernel",
    "unified_direct_p2p_3d_kernel",
    "unified_direct_p2p_schedule",
    "unified_interpolate_1d_kernel",
    "unified_interpolate_2d_kernel",
    "unified_interpolate_3d_kernel",
    "unified_interpolate_schedule",
    "unified_microcore_short_1d_kernel",
    "unified_microcore_short_2d_kernel",
    "unified_microcore_short_3d_kernel",
    "unified_microcore_short_schedule",
    "unified_orbit_gather_kernel",
    "unified_orbit_gather_schedule",
    "unified_orbit_scatter_kernel",
    "unified_orbit_scatter_schedule",
    "unified_tiled_gemm_c_kernel",
]
