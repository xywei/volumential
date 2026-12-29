# SPDX-License-Identifier: MIT
"""True level-by-level recursive 3D RCIP, Redheffer doubling, and close evaluation.

Implements kernel-agnostic recursive compressed inverse preconditioning (RCIP)
for Laplace, Yukawa (screened Laplace), and Helmholtz double-layer boundary
integral equations on piecewise-smooth 2D/3D domains without any singularity-
exponent search:

1. **Exact Redheffer star-product doubling and fixed-point acceleration**
   (:class:`RedhefferScattering`, :func:`redheffer_star`,
   :func:`redheffer_power`, :func:`redheffer_fixed_point`):
   recasts scale-invariant buffered-shell RCIP steps as exact two-port
   scattering maps and computes :math:`2^m` dyadic levels in :math:`m`
   single-LU Woodbury squarings (matching explicit recursion to
   :math:`< 10^{-13}`), accelerating both scale-invariant Laplace cones/corners
   and the deep asymptotic sub-levels (:math:`k r \\ll 1`) of Yukawa and
   Helmholtz.
2. **True level-by-level recursive 3D shell RCIP**
   (:func:`solve_3d_curved_edge_recursive_rcip`,
   :func:`solve_3d_vertex_recursive_rcip`):
   replaces single-shot :math:`O(n_{\\mathrm{sub}}^3)` fine Schur inversions
   with shell-by-shell recursive compression of fixed-size local shell blocks
   in :math:`O(n_{\\mathrm{sub}})` (and :math:`O(\\log n_{\\mathrm{sub}})` on
   scale-invariant / deep asymptotic levels) combined with a cancellation-free
   Laplace perturbation split :math:`G_k = G_0 + (G_k - G_0)` and windowed
   smooth-patch coarse reduction across the 3D cube, Fichera corner, ball
   octant, 60-degree curved lens, and non-planar variable-dihedral ridge.
3. **High-order close-to-corner, close-to-edge, and close-to-vertex
   evaluation** (:func:`evaluate_2d_close_potential`,
   :func:`solve_2d_corner_recursive_rcip`):
   reconstructs the fine graded density on all active dyadic shells with exact
   boundary-data defect correction and evaluates near-boundary potentials down
   to :math:`10^{-6} h` (2D) and :math:`10^{-8} h` (3D) via projected Newton
   closest-point search and split ``sinh`` barycentric quadrature.
4. **Chebyshev-in-dihedral-angle hybrid curved-ridge RCIP setup compression**
   (:func:`build_chebyshev_wedge_rcip_table`,
   :func:`solve_3d_ridge_chebyshev_rcip`,
   :func:`compute_ridge_equivalent_fine_matvecs`):
   keeps the top :math:`L_{\\mathrm{top}}` true 3D curved graded levels in the
   coarse system (preserving full 3D curvature and along-edge azimuthal
   coupling) while compressing the deep dyadic shells via Redheffer-doubled 2D
   normal-plane wedge RCIP interpolated by Chebyshev barycentric Lagrange
   interpolation in the local dihedral angle :math:`\\theta` (and arm-length
   ratio :math:`\\log \\gamma` when tilted), cutting total single-RHS FLOPs on
   the non-axisymmetric variable-dihedral curved ridge from ``>60`` down to
   ``<6`` equivalent uncompressed fine-mesh matvecs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import erf, erfc, erfcx, hankel1, kn


# ---------------------------------------------------------------------------
# Quadrature, interpolation, and kernel primitives
# ---------------------------------------------------------------------------


def gl_panel(order: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Legendre nodes and weights mapped to ``[a, b]``.

    Parameters:
        order: Number of Gauss-Legendre quadrature nodes.
        a: Left interval endpoint.
        b: Right interval endpoint.

    Returns:
        Tuple ``(nodes, weights)`` of 1D arrays of length ``order``.
    """
    t, w = leggauss(order)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return half * t + mid, half * w


def barycentric_lagrange_matrix(
    src_nodes: np.ndarray,
    dst_nodes: np.ndarray,
) -> np.ndarray:
    """Build the 1D barycentric Lagrange interpolation matrix.

    Maps polynomial values sampled at ``src_nodes`` to ``dst_nodes`` in affine
    coordinates normalized to ``[-1, 1]`` for numerical stability.

    Parameters:
        src_nodes: 1D array of source interpolation nodes.
        dst_nodes: 1D array of target evaluation points.

    Returns:
        2D interpolation matrix of shape ``(len(dst_nodes), len(src_nodes))``.
    """
    a = float(np.min(src_nodes))
    b = float(np.max(src_nodes))
    scale = 0.5 * (b - a) if b > a else 1.0
    mid = 0.5 * (a + b)
    src = (src_nodes - mid) / scale
    dst = (dst_nodes - mid) / scale

    diff = src[:, None] - src[None, :]
    np.fill_diagonal(diff, 1.0)
    bary_w = 1.0 / np.prod(diff, axis=1)

    delta = dst[:, None] - src[None, :]
    exact = np.isclose(delta, 0.0, atol=1e-15)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_delta = np.where(exact, 0.0, 1.0 / delta)
        num = inv_delta * bary_w[None, :]
        mat = num / np.sum(num, axis=1, keepdims=True)
    if np.any(exact):
        rows, cols = np.where(exact)
        mat[rows, :] = 0.0
        mat[rows, cols] = 1.0
    return mat


def barycentric_lagrange_batch(
    src_nodes: np.ndarray,
    dst_nodes_2d: np.ndarray,
) -> np.ndarray:
    """Build batched 1D barycentric Lagrange interpolation matrices.

    Parameters:
        src_nodes: 1D array of shape ``(p,)`` with source nodes.
        dst_nodes_2d: 2D array of shape ``(n_batch, n_q)`` with target points.

    Returns:
        3D array of shape ``(n_batch, n_q, p)``.
    """
    a = float(np.min(src_nodes))
    b = float(np.max(src_nodes))
    scale = 0.5 * (b - a) if b > a else 1.0
    mid = 0.5 * (a + b)
    src = (src_nodes - mid) / scale
    dst = (dst_nodes_2d - mid) / scale

    diff = src[:, None] - src[None, :]
    np.fill_diagonal(diff, 1.0)
    bary_w = 1.0 / np.prod(diff, axis=1)

    delta = dst[:, :, None] - src[None, None, :]
    exact = np.isclose(delta, 0.0, atol=1e-15)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_delta = np.where(exact, 0.0, 1.0 / delta)
    num = inv_delta * bary_w[None, None, :]
    mat = num / np.sum(num, axis=-1, keepdims=True)
    if np.any(exact):
        ii, jj, kk = np.where(exact)
        mat[ii, jj, :] = 0.0
        mat[ii, jj, kk] = 1.0
    return mat


def step_prolongation_1d(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D two-child prolongation ``P`` and weighted adjoint ``P_W``.

    Maps coarse Gauss-Legendre DOFs on ``[0, 1]`` to the two half-panels
    ``[0, 1/2]`` and ``[1/2, 1]`` such that ``P_W @ P == I`` to machine
    precision.

    Parameters:
        order: Gauss-Legendre order per panel.

    Returns:
        Tuple ``(prolong, restrict)`` of shapes ``(2*order, order)`` and
        ``(order, 2*order)``.
    """
    tc, wc = gl_panel(order, 0.0, 1.0)
    t1, w1 = gl_panel(order, 0.0, 0.5)
    t2, w2 = gl_panel(order, 0.5, 1.0)
    tf = np.concatenate([t1, t2])
    wf = np.concatenate([w1, w2])
    prolong = barycentric_lagrange_matrix(tc, tf)
    restrict = (prolong.T * wf[None, :]) / wc[:, None]
    return prolong, restrict


def trigonometric_interp_matrix(n_phi: int, phi_dst: np.ndarray) -> np.ndarray:
    """Build real trigonometric Lagrange interpolation matrix on ``[0, 2*pi)``.

    Parameters:
        n_phi: Number of uniform periodic nodes.
        phi_dst: 1D array of target evaluation angles.

    Returns:
        2D array of shape ``(len(phi_dst), n_phi)``.
    """
    phi_src = 2.0 * np.pi * np.arange(n_phi) / n_phi
    diff = phi_dst[:, None] - phi_src[None, :]
    half = n_phi // 2
    res = np.ones_like(diff)
    for m in range(1, half):
        res += 2.0 * np.cos(m * diff)
    if n_phi % 2 == 0:
        res += np.cos(half * diff)
    else:
        res += 2.0 * np.cos(half * diff)
    return res / n_phi


def sinh_quad_1d(
    a: float,
    b: float,
    x0: float,
    delta: float,
    nq: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return split 1D ``sinh``-clustered Gauss-Legendre rule on ``[a, b]``.

    Clusters nodes around ``x0`` with scale ``delta`` via
    ``x(xi) = x0 + delta * sinh(xi)``, splitting at ``xi = 0`` when ``x0`` lies
    strictly inside ``(a, b)``.

    Parameters:
        a: Left interval endpoint.
        b: Right interval endpoint.
        x0: Near-singularity center coordinate.
        delta: Positive clustering scale.
        nq: Total number of quadrature nodes.

    Returns:
        Tuple ``(nodes, weights)`` of 1D arrays of length ``nq``.
    """
    d_eff = max(float(delta), 1e-14)
    xi_a = math.asinh((a - x0) / d_eff)
    xi_b = math.asinh((b - x0) / d_eff)
    if xi_a < -1e-12 and xi_b > 1e-12:
        n1 = nq // 2
        n2 = nq - n1
        xi1, w1 = gl_panel(n1, xi_a, 0.0)
        xi2, w2 = gl_panel(n2, 0.0, xi_b)
        xi = np.concatenate([xi1, xi2])
        w_xi = np.concatenate([w1, w2])
    else:
        xi, w_xi = gl_panel(nq, xi_a, xi_b)
    return x0 + d_eff * np.sinh(xi), d_eff * np.cosh(xi) * w_xi


def sinh_quad_1d_batch(
    a: float,
    b: float,
    x0_arr: np.ndarray,
    delta_arr: np.ndarray,
    nq: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized split 1D ``sinh``-clustered Gauss-Legendre rule on ``[a, b]``.

    Parameters:
        a: Left interval endpoint.
        b: Right interval endpoint.
        x0_arr: 1D array of center coordinates of shape ``(n_batch,)``.
        delta_arr: 1D array of positive scales of shape ``(n_batch,)``.
        nq: Total number of quadrature nodes per batch item.

    Returns:
        Tuple ``(nodes, weights)``, each of shape ``(n_batch, nq)``.
    """
    n1 = nq // 2
    n2 = nq - n1
    t1, w1 = gl_panel(n1, 0.0, 1.0)
    t2, w2 = gl_panel(n2, 0.0, 1.0)
    delta = np.maximum(delta_arr, 1e-14)
    xi_a = np.arcsinh((a - x0_arr) / delta)
    xi_b = np.arcsinh((b - x0_arr) / delta)
    xi_left = xi_a[:, None] * (1.0 - t1[None, :])
    w_left = (-xi_a[:, None]) * w1[None, :]
    xi_right = xi_b[:, None] * t2[None, :]
    w_right = xi_b[:, None] * w2[None, :]
    xi = np.concatenate([xi_left, xi_right], axis=1)
    w_xi = np.concatenate([w_left, w_right], axis=1)
    nodes = x0_arr[:, None] + delta[:, None] * np.sinh(xi)
    weights = delta[:, None] * np.cosh(xi) * w_xi
    return nodes, weights


def sinh_polar_rect_quad(
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    x0: float,
    y0: float,
    sx: float,
    sy: float,
    n_tau: int = 16,
    n_r: int = 14,
    tau_breaks: tuple[float, ...] = (0.0,),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact ``arcsinh``-polar quadrature on a rectangle around ``(x0, y0)``.

    Parameters:
        x_lo: Lower x bound (must satisfy ``x_lo < x0``).
        x_hi: Upper x bound (must satisfy ``x_hi > x0``).
        y_lo: Lower y bound (must satisfy ``y_lo < y0``).
        y_hi: Upper y bound (must satisfy ``y_hi > y0``).
        x0: Singularity x coordinate.
        y0: Singularity y coordinate.
        sx: Positive physical metric scale in x.
        sy: Positive physical metric scale in y.
        n_tau: Angular ``tau`` quadrature nodes per side (or per segment when
            more than one breakpoint is supplied in ``tau_breaks``).
        n_r: Radial ``t_r`` quadrature nodes per side.
        tau_breaks: Sorted interior breakpoints in ``tau`` for splitting wide
            ``sinh`` ranges (default ``(0.0,)``).

    Returns:
        Tuple ``(x_nodes, y_nodes, weights)`` of 1D arrays.
    """
    x1 = sx * (x_lo - x0)
    x2 = sx * (x_hi - x0)
    y1 = sy * (y_lo - y0)
    y2 = sy * (y_hi - y0)
    tr_g, wr_g = gl_panel(n_r, 0.0, 1.0)
    multi_seg = len(tau_breaks) > 1
    n1 = n_tau // 2
    n2 = n_tau - n1

    def _tau_nodes(ta: float, tb: float) -> tuple[np.ndarray, np.ndarray]:
        if multi_seg:
            cuts = (
                [ta]
                + [c for c in tau_breaks if ta + 1e-12 < c < tb - 1e-12]
                + [tb]
            )
            ts: list[np.ndarray] = []
            ws_t: list[np.ndarray] = []
            for ca, cb in pairwise(cuts):
                tt, wt_seg = gl_panel(n_tau, ca, cb)
                ts.append(tt)
                ws_t.append(wt_seg)
            return np.concatenate(ts), np.concatenate(ws_t)
        tau1, w1 = gl_panel(n1, ta, 0.0)
        tau2, w2 = gl_panel(n2, 0.0, tb)
        return np.concatenate([tau1, tau2]), np.concatenate([w1, w2])

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ws: list[np.ndarray] = []

    for y_side in (y1, y2):
        h = abs(y_side)
        if h < 1e-15:
            continue
        tau, wtau = _tau_nodes(math.asinh(x1 / h), math.asinh(x2 / h))
        x_loc = (h * np.sinh(tau))[:, None] * tr_g[None, :]
        y_loc = np.broadcast_to(y_side * tr_g[None, :], x_loc.shape)
        wt = (
            (h * h * np.cosh(tau) * wtau)[:, None]
            * (tr_g * wr_g)[None, :]
            / (sx * sy)
        )
        xs.append((x0 + x_loc / sx).ravel())
        ys.append((y0 + y_loc / sy).ravel())
        ws.append(wt.ravel())

    for x_side in (x1, x2):
        h = abs(x_side)
        if h < 1e-15:
            continue
        tau, wtau = _tau_nodes(math.asinh(y1 / h), math.asinh(y2 / h))
        y_loc = (h * np.sinh(tau))[:, None] * tr_g[None, :]
        x_loc = np.broadcast_to(x_side * tr_g[None, :], y_loc.shape)
        wt = (
            (h * h * np.cosh(tau) * wtau)[:, None]
            * (tr_g * wr_g)[None, :]
            / (sx * sy)
        )
        xs.append((x0 + x_loc / sx).ravel())
        ys.append((y0 + y_loc / sy).ravel())
        ws.append(wt.ravel())

    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def free_space_green_2d(
    xt: np.ndarray,
    x_src: np.ndarray,
    pde: str = "laplace",
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate the 2D free-space Green's function for Laplace, Yukawa, or Helmholtz.

    Parameters:
        xt: Target coordinates of shape ``(..., 2)``.
        x_src: Source point of shape ``(2,)``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Positive screening parameter (Yukawa) or wavenumber (Helmholtz).

    Returns:
        Array of potential values matching ``xt.shape[:-1]``.
    """
    r = np.linalg.norm(xt - x_src, axis=-1)
    if pde == "laplace":
        return -np.log(r) / (2.0 * np.pi)
    if pde == "yukawa":
        return kn(0, param * r) / (2.0 * np.pi)
    if pde == "helmholtz":
        return 0.25j * hankel1(0, param * r)
    raise ValueError(f"Unsupported pde: {pde!r}")


def dlp_kernel_2d(
    xt: np.ndarray,
    xs: np.ndarray,
    ns: np.ndarray,
    pde: str = "laplace",
    param: float = 0.0,
    curvature_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate the 2D double-layer kernel ``dG(xt, xs) / dn_y``.

    Parameters:
        xt: Target points of shape ``(nt, 2)``.
        xs: Source points of shape ``(ns, 2)``.
        ns: Outward unit normals at ``xs`` of shape ``(ns, 2)``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Positive screening parameter (Yukawa) or wavenumber (Helmholtz).
        curvature_diag: Optional 1D array of signed curvatures when ``xt`` and
            ``xs`` coincide (diagonal limit is ``-curvature / (4*pi)``).

    Returns:
        2D kernel matrix of shape ``(nt, ns)`` (without quadrature weights).
    """
    dx = xt[:, None, 0] - xs[None, :, 0]
    dy = xt[:, None, 1] - xs[None, :, 1]
    r2 = dx * dx + dy * dy
    mask = r2 > 0.0
    r = np.sqrt(np.where(mask, r2, 1.0))
    dot = dx * ns[None, :, 0] + dy * ns[None, :, 1]
    if pde == "laplace":
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(mask, dot / (2.0 * np.pi * np.where(mask, r2, 1.0)), 0.0)
    elif pde == "yukawa":
        kr = np.where(mask, param * r, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(
                mask,
                (param * kn(1, kr) / (2.0 * np.pi * r)) * dot,
                0.0,
            )
    elif pde == "helmholtz":
        kr = np.where(mask, param * r, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(
                mask,
                (0.25j * param * hankel1(1, kr) / r) * dot,
                0.0 + 0.0j,
            )
    else:
        raise ValueError(f"Unsupported pde: {pde!r}")

    if curvature_diag is not None and val.shape[0] == val.shape[1]:
        idx = np.arange(val.shape[0])
        val[idx, idx] = -curvature_diag / (4.0 * np.pi)
    return val


def free_space_green_3d(
    xt: np.ndarray,
    x_src: np.ndarray,
    pde: str = "laplace",
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate the 3D free-space Green's function for Laplace, Yukawa, or Helmholtz.

    Parameters:
        xt: Target coordinates of shape ``(..., 3)``.
        x_src: Source point of shape ``(3,)``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Positive screening parameter (Yukawa) or wavenumber (Helmholtz).

    Returns:
        Array of potential values matching ``xt.shape[:-1]``.
    """
    r = np.linalg.norm(xt - x_src, axis=-1)
    if pde == "laplace":
        return 1.0 / (4.0 * np.pi * r)
    if pde == "yukawa":
        return np.exp(-param * r) / (4.0 * np.pi * r)
    if pde == "helmholtz":
        return np.exp(1j * param * r) / (4.0 * np.pi * r)
    raise ValueError(f"Unsupported pde: {pde!r}")


def dlp_kernel_3d_split(
    xt: np.ndarray,
    xs: np.ndarray,
    ns: np.ndarray,
    rho: float,
    pde: str = "laplace",
    param: float = 0.0,
    part: str = "full",
) -> np.ndarray:
    """Evaluate 3D double-layer kernel or its exact windowed short/long split.

    Implements :math:`G(r) = G_{\\mathrm{short}}(r;\\rho) +
    G_{\\mathrm{long}}(r;\\rho)` where :math:`G_{\\mathrm{short}}` decays like
    :math:`e^{-(r/\\rho)^2}` and :math:`G_{\\mathrm{long}}` is an even
    :math:`C^\\infty` entire function of :math:`r`.

    Parameters:
        xt: Target coordinates of shape ``(..., 3)``.
        xs: Source coordinates broadcastable with ``xt`` of shape ``(..., 3)``.
        ns: Outward unit normals at ``xs`` broadcastable with ``xt``.
        rho: Positive Gaussian window length scale.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        part: One of ``"full"``, ``"short"``, or ``"long"``.

    Returns:
        Kernel array matching broadcast ``xt.shape[:-1]``.
    """
    diff = xt - xs
    r2 = np.sum(diff * diff, axis=-1)
    nz = r2 > 0.0
    r2_safe = np.where(nz, r2, 1.0)
    r = np.where(nz, np.sqrt(r2_safe), 0.0)
    r_safe = np.where(nz, r, 1.0)
    dot = np.sum(diff * ns, axis=-1)

    if part == "full":
        if pde == "laplace":
            val = dot / (4.0 * np.pi * r2_safe * r_safe)
        elif pde == "yukawa":
            kr = param * r_safe
            val = (1.0 + kr) * np.exp(-kr) * dot / (4.0 * np.pi * r2_safe * r_safe)
        elif pde == "helmholtz":
            kr = param * r_safe
            val = (
                (1.0 - 1j * kr)
                * np.exp(1j * kr)
                * dot
                / (4.0 * np.pi * r2_safe * r_safe)
            )
        else:
            raise ValueError(f"Unsupported pde: {pde!r}")
        return np.where(nz, val, 0.0)

    if part not in {"short", "long"}:
        raise ValueError(f"Unsupported split part: {part!r}")

    t = r / rho
    t2 = t * t
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)

    if pde == "laplace":
        if part == "short":
            fac = (erfc(t) + 2.0 * inv_sqrt_pi * t * np.exp(-t2)) / (
                4.0 * np.pi * r2_safe * r_safe
            )
            return np.where(nz, fac * dot, 0.0)
        small = t < 2e-2
        c0 = (4.0 / 3.0) * inv_sqrt_pi
        fac_sm = (
            c0
            * (
                1.0
                - 0.6 * t2
                + (3.0 / 14.0) * t2 * t2
                - (1.0 / 18.0) * t2**3
                + (1.0 / 88.0) * t2**4
            )
            / (4.0 * np.pi * rho**3)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            fac_bg = (erf(t) - 2.0 * inv_sqrt_pi * t * np.exp(-t2)) / (
                4.0 * np.pi * r2_safe * r_safe
            )
        return np.where(small, fac_sm, fac_bg) * dot

    if pde == "helmholtz":
        kr = param * r
        c_kr = np.cos(kr)
        s_kr = np.sin(kr)
        if part == "short":
            erfc_t = erfc(t)
            num = (
                c_kr * (erfc_t + 2.0 * inv_sqrt_pi * t * np.exp(-t2))
                + kr * s_kr * erfc_t
            )
            short_val = np.where(
                nz, num * dot / (4.0 * np.pi * r2_safe * r_safe), 0.0
            )
            return short_val + 0j
        small = r < 2e-2 * min(rho, 1.0 / max(param, 1e-12))
        kr2 = kr * kr
        s_a = (4.0 / 3.0) * inv_sqrt_pi * (
            1.0
            - 0.6 * t2
            + (3.0 / 14.0) * t2 * t2
            - (1.0 / 18.0) * t2**3
            + (1.0 / 88.0) * t2**4
        )
        s_b = (2.0 * inv_sqrt_pi) * (
            1.0 - t2 / 3.0 + t2 * t2 / 10.0 - t2**3 / 42.0 + t2**4 / 216.0
        )
        s_sin = 1.0 - kr2 / 6.0 + kr2 * kr2 / 120.0 - kr2**3 / 5040.0
        re_sm = (c_kr * s_a / (rho**3) + (param * param) * s_sin * s_b / rho) / (
            4.0 * np.pi
        )
        im_sm = (
            (param**3)
            * (1.0 / 3.0 - kr2 / 30.0 + kr2 * kr2 / 840.0 - kr2**3 / 45360.0)
            / (4.0 * np.pi)
        )
        fac_sm = re_sm + 1j * im_sm
        with np.errstate(divide="ignore", invalid="ignore"):
            erf_t = erf(t)
            re_bg = (
                c_kr * (erf_t - 2.0 * inv_sqrt_pi * t * np.exp(-t2))
                + kr * s_kr * erf_t
            ) / (4.0 * np.pi * r2_safe * r_safe)
            im_bg = (s_kr - kr * c_kr) / (4.0 * np.pi * r2_safe * r_safe)
            fac_bg = re_bg + 1j * im_bg
        return np.where(small, fac_sm, fac_bg) * dot

    if pde == "yukawa":
        a_ew = 0.5 * param * rho
        kr = param * r
        exp_fac = np.exp(-(t2 + a_ew * a_ew))
        t_m = t - a_ew
        t_p = t + a_ew
        term_m = np.where(t_m >= 0.0, exp_fac * erfcx(t_m), np.exp(-kr) * erfc(t_m))
        term_p = exp_fac * erfcx(t_p)
        short_num = (
            (1.0 + kr) * term_m
            + (1.0 - kr) * term_p
            + 4.0 * inv_sqrt_pi * t * exp_fac
        )
        if part == "short":
            return np.where(
                nz,
                short_num * dot / (8.0 * np.pi * r2_safe * r_safe),
                0.0,
            )
        small = r < 5e-2 * min(rho, 1.0 / max(param, 1e-12))
        with np.errstate(divide="ignore", invalid="ignore"):
            full_num = 2.0 * (1.0 + kr) * np.exp(-kr)
            fac_bg = (full_num - short_num) / (8.0 * np.pi * r2_safe * r_safe)
        if np.any(small):
            u_mid = 0.5 / rho
            u1, w1 = gl_panel(20, 0.0, u_mid)
            u2, w2 = gl_panel(20, u_mid, 1.0 / rho)
            ug = np.concatenate([u1, u2])
            wg = np.concatenate([w1, w2])
            r_sm = r[small]
            ew_exp = np.exp(
                -(r_sm[:, None] * ug[None, :]) ** 2
                - (0.25 * param * param) / (ug[None, :] ** 2)
            )
            fac_sm_vals = (
                (inv_sqrt_pi / np.pi)
                * np.sum(ew_exp * (wg * ug * ug)[None, :], axis=-1)
            )
            out = fac_bg.copy()
            out[small] = fac_sm_vals
            return out * dot
        return fac_bg * dot

    raise ValueError(f"Unsupported pde: {pde!r}")


def dlp_kernel_3d_diff_from_laplace(
    xt: np.ndarray,
    xs: np.ndarray,
    ns: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate the bounded perturbation ``d(G_k - G_0)/dn_y`` cancellation-free.

    For both 3D Yukawa and 3D Helmholtz, the :math:`O(kr)` term vanishes
    identically so :math:`\\partial (G_k - G_0)/\\partial n_y = O(k^2 \\,
    (x - y)\\cdot n_y / r)` is strictly bounded everywhere. Using a Taylor
    branch for :math:`k r < 10^{-2}` avoids catastrophic cancellation and
    enables reusing the scale-invariant Laplace singular matrix across dyadic
    levels.

    Parameters:
        xt: Target coordinates of shape ``(..., 3)``.
        xs: Source coordinates broadcastable with ``xt``.
        ns: Outward unit normals at ``xs`` broadcastable with ``xt``.
        pde: ``"yukawa"`` or ``"helmholtz"``.
        param: Positive screening parameter or wavenumber.

    Returns:
        Bounded perturbation kernel matching broadcast ``xt.shape[:-1]``.
    """
    diff = xt - xs
    r2 = np.sum(diff * diff, axis=-1)
    nz = r2 > 0.0
    r2_safe = np.where(nz, r2, 1.0)
    r = np.where(nz, np.sqrt(r2_safe), 0.0)
    r_safe = np.where(nz, r, 1.0)
    dot = np.sum(diff * ns, axis=-1)
    kr = param * r
    small = kr < 1e-2

    if pde == "yukawa":
        poly = -0.5 + kr * (
            1.0 / 3.0
            + kr
            * (-0.125 + kr * (1.0 / 30.0 + kr * (-1.0 / 144.0 + kr / 840.0)))
        )
        fac_sm = (param * param) * poly / (4.0 * np.pi * r_safe)
        fac_bg = ((1.0 + kr) * np.exp(-kr) - 1.0) / (4.0 * np.pi * r2_safe * r_safe)
        return np.where(nz, np.where(small, fac_sm, fac_bg) * dot, 0.0)

    if pde == "helmholtz":
        kr2 = kr * kr
        re_sm = (
            (param * param)
            * (0.5 - kr2 * (0.125 - kr2 * (1.0 / 144.0 - kr2 / 5760.0)))
            / (4.0 * np.pi * r_safe)
        )
        im_sm = (
            (param**3)
            * (1.0 / 3.0 - kr2 * (1.0 / 30.0 - kr2 * (1.0 / 840.0 - kr2 / 45360.0)))
            / (4.0 * np.pi)
        )
        fac_sm = re_sm + 1j * im_sm
        fac_bg = ((1.0 - 1j * kr) * np.exp(1j * kr) - 1.0) / (
            4.0 * np.pi * r2_safe * r_safe
        )
        return np.where(nz, np.where(small, fac_sm, fac_bg) * dot, 0.0 + 0.0j)

    raise ValueError(f"Unsupported perturbation pde: {pde!r}")


# ---------------------------------------------------------------------------
# Upgrade 1: Exact Redheffer Star-Product Doubling & Fixed-Point Acceleration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RedhefferScattering:
    """Two-port Redheffer scattering representation of a buffered-shell RCIP map.

    Represents the exact matrix Möbius transformation

    .. math::

        \\mathcal{T}_Q(R) = Q_{11} + Q_{12} R (I - Q_{22} R)^{-1} Q_{21}.

    Parameters:
        q11: Output-to-output block of shape ``(n, n)``.
        q12: Inner-to-outer transmission block of shape ``(n, n)``.
        q21: Outer-to-inner transmission block of shape ``(n, n)``.
        q22: Inner feedback reflection block of shape ``(n, n)``.
    """

    q11: np.ndarray
    q12: np.ndarray
    q21: np.ndarray
    q22: np.ndarray


def build_rcip_redheffer_step(
    k_cb_o: np.ndarray,
    k_o_cb: np.ndarray,
    m_oo: np.ndarray,
    prolong: np.ndarray,
    restrict: np.ndarray,
) -> RedhefferScattering:
    """Convert one buffered-shell RCIP step into an exact Redheffer scattering map.

    Given the scale-invariant blocks ``A = k_cb_o``, ``B = k_o_cb``,
    ``D = m_oo``, prolongation ``P = prolong``, and weighted restriction
    ``W = restrict``, builds :class:`RedhefferScattering` whose application
    :func:`redheffer_apply` equals one buffered-shell RCIP step identically.

    Parameters:
        k_cb_o: Coupling matrix from outer shell ``O`` to ``(C, B)`` of shape
            ``(n_cb, n_o)``.
        k_o_cb: Coupling matrix from ``(C, B)`` to outer shell ``O`` of shape
            ``(n_o, n_cb)``.
        m_oo: Self-shell operator ``I + K_{OO}`` of shape ``(n_o, n_o)``.
        prolong: Step prolongation matrix of shape ``(n_cb, n_c)``.
        restrict: Step restriction matrix of shape ``(n_c, n_cb)``.

    Returns:
        :class:`RedhefferScattering` representing one dyadic shell step.
    """
    dtype = np.result_type(k_cb_o.dtype, k_o_cb.dtype, m_oo.dtype)
    n_cb, n_o = k_cb_o.shape
    n_c = prolong.shape[1]
    if n_c + n_o != n_cb:
        raise ValueError(
            f"Incompatible buffered-shell dimensions: n_c={n_c}, n_o={n_o}, "
            f"n_cb={n_cb}"
        )
    lu_d = lu_factor(m_oo.astype(dtype, copy=False))
    eye_o = np.eye(n_o, dtype=dtype)
    d_inv = lu_solve(lu_d, eye_o)
    d_inv_b = lu_solve(lu_d, k_o_cb.astype(dtype, copy=False))
    a_d_inv = k_cb_o @ d_inv

    q11 = np.zeros((n_cb, n_cb), dtype=dtype)
    q11[n_c:, n_c:] = d_inv
    q12 = np.vstack([restrict.astype(dtype, copy=False), -d_inv_b])
    q21 = np.hstack([prolong.astype(dtype, copy=False), -a_d_inv])
    q22 = k_cb_o @ d_inv_b
    return RedhefferScattering(q11=q11, q12=q12, q21=q21, q22=q22)


def redheffer_star(
    left: RedhefferScattering,
    right: RedhefferScattering,
) -> RedhefferScattering:
    """Compute the exact Redheffer star product ``left * right`` via a single LU.

    Satisfies ``redheffer_apply(redheffer_star(P, Q), R) ==
    redheffer_apply(P, redheffer_apply(Q, R))`` to machine precision while
    using the push-through identity
    :math:`(I - Q_{11} P_{22})^{-1} = I + Q_{11}(I - P_{22} Q_{11})^{-1} P_{22}`
    so only one LU factorization is required per composition.

    Parameters:
        left: Outer scattering map ``P``.
        right: Inner scattering map ``Q``.

    Returns:
        Composite :class:`RedhefferScattering` map ``P * Q``.
    """
    n = left.q11.shape[0]
    dtype = np.result_type(left.q11.dtype, right.q11.dtype)
    eye = np.eye(n, dtype=dtype)
    lu_m1 = lu_factor(eye - left.q22 @ right.q11)
    p22_q12 = left.q22 @ right.q12
    rhs = np.hstack([left.q21, p22_q12])
    sol = lu_solve(lu_m1, rhs)
    m1_p21 = sol[:, :n]
    m1_p22_q12 = sol[:, n:]

    r11 = left.q11 + left.q12 @ (right.q11 @ m1_p21)
    r12 = left.q12 @ (right.q12 + right.q11 @ m1_p22_q12)
    r21 = right.q21 @ m1_p21
    r22 = right.q22 + right.q21 @ m1_p22_q12
    return RedhefferScattering(q11=r11, q12=r12, q21=r21, q22=r22)


def redheffer_power(
    step: RedhefferScattering,
    n_levels: int,
) -> RedhefferScattering:
    """Compose ``step`` with itself ``n_levels`` times via binary squaring.

    Runs in :math:`O(\\log n_{\\mathrm{levels}})` star products instead of
    :math:`O(n_{\\mathrm{levels}})` linear steps.

    Parameters:
        step: Single-level :class:`RedhefferScattering` map.
        n_levels: Positive integer number of dyadic levels to compose.

    Returns:
        Composite :class:`RedhefferScattering` map for ``n_levels`` steps.
    """
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    result: RedhefferScattering | None = None
    base = step
    k = int(n_levels)
    while k > 0:
        if k & 1:
            result = base if result is None else redheffer_star(result, base)
        k >>= 1
        if k > 0:
            base = redheffer_star(base, base)
    assert result is not None
    return result


def redheffer_apply(
    scattering: RedhefferScattering,
    r_base: np.ndarray,
) -> np.ndarray:
    """Apply a :class:`RedhefferScattering` map to an inner inverse ``r_base``.

    Parameters:
        scattering: Composite scattering map.
        r_base: Inner compressed inverse matrix of shape ``(n, n)``.

    Returns:
        Updated compressed inverse matrix of shape ``(n, n)``.
    """
    n = scattering.q11.shape[0]
    dtype = np.result_type(scattering.q11.dtype, r_base.dtype)
    eye = np.eye(n, dtype=dtype)
    solved = np.linalg.solve(eye - scattering.q22 @ r_base, scattering.q21)
    return scattering.q11 + scattering.q12 @ (r_base @ solved)


def redheffer_fixed_point(
    step: RedhefferScattering,
    r_base: np.ndarray | None = None,
    tol: float = 1e-14,
    max_squarings: int = 12,
) -> tuple[np.ndarray, int, float]:
    """Compute the infinite-depth RCIP fixed point ``R_inf`` by doubling squaring.

    Squares ``step`` repeatedly until the inner-to-outer coupling norm
    ``||Q12||_F / max(||Q11||_F, 1)`` falls below ``tol``.

    Parameters:
        step: Single-level scale-invariant :class:`RedhefferScattering` map.
        r_base: Optional base inverse matrix to terminate the converged map.
        tol: Convergence tolerance on the residual transmission norm.
        max_squarings: Maximum number of binary squarings (up to
            ``2**max_squarings`` levels).

    Returns:
        Tuple ``(r_fixed, n_squarings, transmission_norm)``.
    """
    cur = step
    trans_norm = float(
        np.linalg.norm(cur.q12) / max(float(np.linalg.norm(cur.q11)), 1.0)
    )
    n_sq = 0
    while n_sq < max_squarings and trans_norm > tol:
        cur = redheffer_star(cur, cur)
        n_sq += 1
        trans_norm = float(
            np.linalg.norm(cur.q12) / max(float(np.linalg.norm(cur.q11)), 1.0)
        )
    r_out = cur.q11.copy() if r_base is None else redheffer_apply(cur, r_base)
    return r_out, n_sq, trans_norm


def schur_rcip_step(
    r_cur: np.ndarray,
    k_cb_o: np.ndarray,
    k_o_cb: np.ndarray,
    m_oo: np.ndarray,
    prolong: np.ndarray,
    restrict: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform one exact buffered-shell RCIP step using an ``n_o x n_o`` Schur solve.

    Eliminates the inner ``(C, B)`` block algebraically so only a small
    ``n_o x n_o`` LU factorization is needed instead of a full
    ``(n_cb + n_o) x (n_cb + n_o)`` solve.

    Parameters:
        r_cur: Current compressed inverse on ``(C_k, B_k)`` of shape
            ``(n_cb, n_cb)``.
        k_cb_o: Coupling matrix from ``O_k`` to ``(C_k, B_k)`` of shape
            ``(n_cb, n_o)``.
        k_o_cb: Coupling matrix from ``(C_k, B_k)`` to ``O_k`` of shape
            ``(n_o, n_cb)``.
        m_oo: Self-shell operator ``I + K_{OO}`` of shape ``(n_o, n_o)``.
        prolong: Prolongation matrix of shape ``(n_cb, n_c)``.
        restrict: Restriction matrix of shape ``(n_c, n_cb)``.

    Returns:
        Tuple ``(r_next, x2_recon)`` where ``r_next`` is the updated compressed
        inverse and ``x2_recon`` maps coarse ``tilde`` to ``sigma_O`` on shell
        ``O_k``.
    """
    n_c = prolong.shape[1]
    n_o = m_oo.shape[0]
    dtype = np.result_type(r_cur.dtype, m_oo.dtype)
    ra = r_cur @ k_cb_o
    lu_s = lu_factor(m_oo - k_o_cb @ ra)
    rp = r_cur @ prolong
    rhs2 = np.hstack([-(k_o_cb @ rp), np.eye(n_o, dtype=dtype)])
    x2 = lu_solve(lu_s, rhs2)
    x2_1 = x2[:, :n_c]
    x2_2 = x2[:, n_c:]
    r_next = np.block(
        [
            [restrict @ (rp - ra @ x2_1), restrict @ (-ra @ x2_2)],
            [x2_1, x2_2],
        ]
    )
    return r_next, x2


# ---------------------------------------------------------------------------
# Geometry 1: 2D Corners with Redheffer Doubling & Close-to-Corner Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CornerArm2D:
    """Smooth parametric boundary arm emanating from a 2D corner.

    Parameter ``s`` runs in ``[0, 1]`` with ``s = 0`` at the corner vertex and
    ``s = 1`` at the outer endpoint.

    Parameters:
        eval_fn: Callable ``s -> (pos, normal, speed, curvature)``.
    """

    eval_fn: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]


@dataclass(frozen=True)
class CornerCluster2D:
    """Two parametric boundary arms meeting at a 2D corner vertex.

    Parameters:
        vertex: Corner coordinates of shape ``(2,)``.
        arm_left: First boundary arm parameterized on ``s in [0, 1]``.
        arm_right: Second boundary arm parameterized on ``s in [0, 1]``.
    """

    vertex: np.ndarray
    arm_left: CornerArm2D
    arm_right: CornerArm2D


@dataclass(frozen=True)
class PolygonCurve2D:
    """Closed piecewise-smooth 2D boundary partitioned into corner clusters.

    Parameters:
        name: Human-readable geometry identifier.
        corners: Tuple of disjoint 2D corner clusters covering the boundary.
        interior_target: Default interior verification point.
        near_corner_target: Default near-corner verification point.
        exterior_source: Default exterior manufactured-solution source point.
    """

    name: str
    corners: tuple[CornerCluster2D, ...]
    interior_target: np.ndarray
    near_corner_target: np.ndarray
    exterior_source: np.ndarray


@dataclass(frozen=True)
class RecursiveRCIP2DResult:
    """Result summary for a 2D recursive RCIP + Redheffer doubling solve.

    Parameters:
        geometry: Geometry name.
        pde: PDE name.
        param: PDE parameter.
        order: Gauss-Legendre order per panel.
        n_sub: Total dyadic refinement depth toward each corner.
        n_coarse: Coarse compressed DOF count used in GMRES.
        n_fine: Equivalent fine dyadically graded DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        n_doubled_levels: Number of deep levels compressed by Redheffer doubling.
        gmres_iters: Number of GMRES iterations on the compressed system.
        setup_time_s: Wall-clock seconds for RCIP setup.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at the interior target.
        err_near_corner: Relative potential error at the near-corner target.
        near_corner_distance: Physical distance from the nearest corner vertex.
        tilde_coarse: Smooth transformed coarse density from GMRES.
    """

    geometry: str
    pde: str
    param: float
    order: int
    n_sub: int
    n_coarse: int
    n_fine: int
    compression_ratio: float
    n_doubled_levels: int
    gmres_iters: int
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_corner: float
    near_corner_distance: float
    tilde_coarse: np.ndarray


def _make_straight_arm(
    start: np.ndarray,
    end: np.ndarray,
    outward_normal: np.ndarray,
) -> CornerArm2D:
    """Create a straight-segment :class:`CornerArm2D` from ``start`` to ``end``."""
    v0 = np.asarray(start, dtype=float)
    dv = np.asarray(end, dtype=float) - v0
    length = float(np.linalg.norm(dv))
    nrm = np.asarray(outward_normal, dtype=float)
    nrm = nrm / float(np.linalg.norm(nrm))

    def _eval(
        s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos = v0[None, :] + s[:, None] * dv[None, :]
        normals = np.broadcast_to(nrm[None, :], pos.shape).copy()
        speed = np.full(len(s), length, dtype=float)
        curv = np.zeros(len(s), dtype=float)
        return pos, normals, speed, curv

    return CornerArm2D(eval_fn=_eval)


def _make_arc_arm(
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    normal_sign: float,
) -> CornerArm2D:
    """Create a circular-arc :class:`CornerArm2D` on ``[theta_start, theta_end]``."""
    ctr = np.asarray(center, dtype=float)
    dth = theta_end - theta_start
    speed_val = radius * abs(dth)
    curv_val = normal_sign / radius

    def _eval(
        s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        th = theta_start + s * dth
        ct = np.cos(th)
        st = np.sin(th)
        pos = np.stack([ctr[0] + radius * ct, ctr[1] + radius * st], axis=-1)
        normals = np.stack([normal_sign * ct, normal_sign * st], axis=-1)
        speed = np.full(len(s), speed_val, dtype=float)
        curv = np.full(len(s), curv_val, dtype=float)
        return pos, normals, speed, curv

    return CornerArm2D(eval_fn=_eval)


def _polygon_from_ccw_vertices(
    name: str,
    vertices: Sequence[tuple[float, float]],
    interior_target: tuple[float, float],
    near_corner_target: tuple[float, float],
    exterior_source: tuple[float, float],
) -> PolygonCurve2D:
    """Build a :class:`PolygonCurve2D` from counter-clockwise polygon vertices."""
    verts = [np.array(v, dtype=float) for v in vertices]
    n_v = len(verts)
    corners: list[CornerCluster2D] = []
    for i in range(n_v):
        v_prev = verts[(i - 1) % n_v]
        v_cur = verts[i]
        v_next = verts[(i + 1) % n_v]
        mid_prev = 0.5 * (v_prev + v_cur)
        mid_next = 0.5 * (v_cur + v_next)
        t_prev = v_cur - v_prev
        n_prev = np.array([t_prev[1], -t_prev[0]], dtype=float)
        t_next = v_next - v_cur
        n_next = np.array([t_next[1], -t_next[0]], dtype=float)
        arm_l = _make_straight_arm(v_cur, mid_prev, n_prev)
        arm_r = _make_straight_arm(v_cur, mid_next, n_next)
        corners.append(
            CornerCluster2D(vertex=v_cur, arm_left=arm_l, arm_right=arm_r)
        )
    return PolygonCurve2D(
        name=name,
        corners=tuple(corners),
        interior_target=np.array(interior_target, dtype=float),
        near_corner_target=np.array(near_corner_target, dtype=float),
        exterior_source=np.array(exterior_source, dtype=float),
    )


def make_2d_lshape() -> PolygonCurve2D:
    """Construct the 2D L-shaped domain with a 270-degree re-entrant corner.

    Returns:
        :class:`PolygonCurve2D` instance with near-corner target at
        ``(-1e-6, 1e-6)``.
    """
    return _polygon_from_ccw_vertices(
        name="2d_lshape_270deg",
        vertices=[
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (0.0, -1.0),
        ],
        interior_target=(-0.35, 0.40),
        near_corner_target=(-1e-6, 1e-6),
        exterior_source=(0.45, -0.55),
    )


def make_2d_sharp_wedge(angle_deg: float = 20.0) -> PolygonCurve2D:
    """Construct a closed 2D isosceles wedge with a sharp apex at the origin.

    Parameters:
        angle_deg: Interior apex opening angle in degrees (default ``20.0``).

    Returns:
        :class:`PolygonCurve2D` instance with near-corner target at
        ``(1e-6, 0.0)``.
    """
    half = math.radians(0.5 * angle_deg)
    c_h = math.cos(half)
    s_h = math.sin(half)
    return _polygon_from_ccw_vertices(
        name=f"2d_sharp_wedge_{round(angle_deg)}deg",
        vertices=[
            (0.0, 0.0),
            (c_h, -s_h),
            (c_h, s_h),
        ],
        interior_target=(0.55, 0.02),
        near_corner_target=(1e-6, 0.0),
        exterior_source=(-0.35, 0.45),
    )


def make_2d_curved_corner() -> PolygonCurve2D:
    """Construct a closed 2D asymmetric curved lens with two curved corners.

    Returns:
        :class:`PolygonCurve2D` instance with near-corner target at
        ``1e-6`` from ``(0.5, 0.0)``.
    """
    a = 0.5
    h_top = 0.30
    h_bot = 0.18
    r_top = (a * a + h_top * h_top) / (2.0 * h_top)
    yc_top = h_top - r_top
    r_bot = (a * a + h_bot * h_bot) / (2.0 * h_bot)
    yc_bot = r_bot - h_bot

    th_top_r = math.atan2(-yc_top, a)
    th_top_mid = 0.5 * math.pi
    th_top_l = math.pi - th_top_r

    th_bot_r = math.atan2(-yc_bot, a)
    th_bot_mid = -0.5 * math.pi
    th_bot_l = -math.pi - th_bot_r

    c_top = np.array([0.0, yc_top], dtype=float)
    c_bot = np.array([0.0, yc_bot], dtype=float)

    corner_r = CornerCluster2D(
        vertex=np.array([a, 0.0], dtype=float),
        arm_left=_make_arc_arm(c_bot, r_bot, th_bot_r, th_bot_mid, 1.0),
        arm_right=_make_arc_arm(c_top, r_top, th_top_r, th_top_mid, 1.0),
    )
    corner_l = CornerCluster2D(
        vertex=np.array([-a, 0.0], dtype=float),
        arm_left=_make_arc_arm(c_top, r_top, th_top_l, th_top_mid, 1.0),
        arm_right=_make_arc_arm(c_bot, r_bot, th_bot_l, th_bot_mid, 1.0),
    )
    return PolygonCurve2D(
        name="2d_curved_asymmetric_lens",
        corners=(corner_r, corner_l),
        interior_target=np.array([0.05, 0.04], dtype=float),
        near_corner_target=np.array([a - 1e-6, 0.0], dtype=float),
        exterior_source=np.array([0.75, 0.65], dtype=float),
    )


def _eval_corner_shell_2d(
    corner: CornerCluster2D,
    s_a: float,
    s_b: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate positions, normals, arclength weights, and curvatures on a shell."""
    s_pts, w_s = gl_panel(order, s_a, s_b)
    p_l, n_l, sp_l, c_l = corner.arm_left.eval_fn(s_pts)
    p_r, n_r, sp_r, c_r = corner.arm_right.eval_fn(s_pts)
    pos = np.vstack([p_l, p_r])
    nrm = np.vstack([n_l, n_r])
    wts = np.concatenate([w_s * sp_l, w_s * sp_r])
    curv = np.concatenate([c_l, c_r])
    return pos, nrm, wts, curv


def _build_2side_step_ops(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Lift 1D step prolongation/restriction to a 2-arm corner shell."""
    p1, pw1 = step_prolongation_1d(order)
    p2 = np.zeros((4 * order, 2 * order), dtype=float)
    p2[:order, :order] = p1[:order, :]
    p2[order : 2 * order, order:] = p1[:order, :]
    p2[2 * order : 3 * order, :order] = p1[order:, :]
    p2[3 * order :, order:] = p1[order:, :]

    pw2 = np.zeros((2 * order, 4 * order), dtype=float)
    pw2[:order, :order] = pw1[:, :order]
    pw2[order:, order : 2 * order] = pw1[:, :order]
    pw2[:order, 2 * order : 3 * order] = pw1[:, order:]
    pw2[order:, 3 * order :] = pw1[:, order:]
    return p2, pw2


def _eval_2d_self_shell_mat(
    corner: CornerCluster2D,
    sa: float,
    sb: float,
    order: int,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate 2D self-shell DLP block with split ``sinh`` for curved kernels."""
    pos, nrm, wts, curv = _eval_corner_shell_2d(corner, sa, sb, order)
    d_mat = (
        dlp_kernel_2d(pos, pos, nrm, pde, param, curvature_diag=curv) * wts[None, :]
    )
    if pde == "laplace" or float(np.max(np.abs(curv))) < 1e-13:
        return d_mat
    s_nodes, _ = gl_panel(order, sa, sb)
    for arm_idx, arm in enumerate((corner.arm_left, corner.arm_right)):
        sl = slice(arm_idx * order, (arm_idx + 1) * order)
        p_t, _, _, _ = arm.eval_fn(s_nodes)
        blk = np.zeros((order, order), dtype=d_mat.dtype)
        n_sp = max(24, order + 8)
        for i, si in enumerate(s_nodes):
            sq_l, wq_l = gl_panel(n_sp, sa, float(si))
            sq_r, wq_r = gl_panel(n_sp, float(si), sb)
            sq = np.concatenate([sq_l, sq_r])
            wq = np.concatenate([wq_l, wq_r])
            p_q, n_q, sp_q, _ = arm.eval_fn(sq)
            kv = dlp_kernel_2d(p_t[i : i + 1], p_q, n_q, pde, param)[0] * (
                sp_q * wq
            )
            l_s = barycentric_lagrange_matrix(s_nodes, sq)
            blk[i] = kv @ l_s
        d_mat[sl, sl] = blk
    return d_mat


@dataclass(frozen=True)
class _Corner2DCompression:
    """Internal compression record for one 2D corner cluster."""

    r_cb: np.ndarray
    m_base: np.ndarray
    r_base: np.ndarray
    outer_steps: list[tuple[np.ndarray, np.ndarray, float, float]]
    q_pows: list[RedhefferScattering]
    a_lap: np.ndarray | None
    n_deep: int
    n_outer: int
    pb_block: Any | None = None
    pb_tip_radius: float = 0.0


def _corner_2d_opening_and_ratio(
    corner: CornerCluster2D,
) -> tuple[float, float]:
    """Return interior opening angle ``omega`` and arm-length ratio ``L_l/L_r``.

    Uses exact local arm tangents at ``s = 0`` so ``arm_right`` (CCW leaving
    side) maps to ``side0`` and ``arm_left`` (CW arriving side) maps to
    ``side1`` with ``aspect_ratio = speed_left / speed_right``.
    """
    eps = 1e-7
    s_probe = np.array([0.0, eps], dtype=float)
    pl, _, spl, _ = corner.arm_left.eval_fn(s_probe)
    pr, _, spr, _ = corner.arm_right.eval_fn(s_probe)
    tl = pl[1] - pl[0]
    tr = pr[1] - pr[0]
    ang_l = math.atan2(float(tl[1]), float(tl[0]))
    ang_r = math.atan2(float(tr[1]), float(tr[0]))
    opening = (ang_l - ang_r) % (2.0 * math.pi)
    if opening <= 0.0 or opening >= 2.0 * math.pi:
        raise ValueError(f"Degenerate 2D corner opening angle {opening}")
    ratio = float(spl[0]) / max(float(spr[0]), 1e-300)
    return float(opening), ratio


def _swap_lr_perm_2d(order: int) -> np.ndarray:
    """Index permutation between ``[C_right, C_left, B_right, B_left]`` and
    ``[C_left, C_right, B_left, B_right]``."""
    return np.concatenate(
        [
            np.arange(order, 2 * order),
            np.arange(0, order),
            np.arange(3 * order, 4 * order),
            np.arange(2 * order, 3 * order),
        ]
    )


def _compress_single_corner_2d_fast(
    corner: CornerCluster2D,
    order: int,
    n_sub: int,
    pde: str,
    param: float,
    use_doubling: bool = True,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-15,
    outer_shells: int | None = None,
) -> _Corner2DCompression:
    """Compress one 2D corner via Redheffer doubling or a power-band core."""
    if n_sub < 2:
        raise ValueError("n_sub must be >= 2 for buffered-shell RCIP")
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    p2, pw2 = _build_2side_step_ops(order)
    n_sh = 2 * order

    _, _, _, curv_test = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
    is_straight = float(np.max(np.abs(curv_test))) < 1e-13

    if basis == "power_band":
        from volumential.fmm.corner_power_band import (
            CornerOptions,
            build_power_band_corner_operator,
        )

        opening, ratio_lr = _corner_2d_opening_and_ratio(corner)
        pb_blk = build_power_band_corner_operator(
            opening,
            CornerOptions(
                basis="power_band",
                band=power_band,
                power_tol=power_tol,
                kind="dirichlet",
                n_coarse=order,
                outer_shells=0,
            ),
            panel_ordering="rcip_3d",
            aspect_ratio=ratio_lr,
        )
        perm = _swap_lr_perm_2d(order)
        r_pb = pb_blk.compressed_inverse[np.ix_(perm, perm)].astype(dtype)

        if outer_shells is not None:
            m_outer = max(0, int(outer_shells))
        elif is_straight and pde == "laplace":
            m_outer = 2
        elif is_straight:
            r_split = 4e-7 / max(param, 1e-12)
            m_outer = max(2, min(n_sub - 1, math.ceil(-math.log2(r_split))))
        else:
            m_outer = min(n_sub - 1, 22)

        tip_rad = 2.0 ** (-m_outer)
        r_cb = r_pb.copy()
        outer_steps_pb: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        rad = 0.5 * tip_rad
        for _ in range(m_outer):
            p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, rad, order)
            p_b, n_b, w_b, _ = _eval_corner_shell_2d(
                corner, rad, 2.0 * rad, order
            )
            p_o, n_o, w_o, _ = _eval_corner_shell_2d(
                corner, 2.0 * rad, 4.0 * rad, order
            )
            p_cb = np.vstack([p_c, p_b])
            n_cb = np.vstack([n_c, n_b])
            w_cb = np.concatenate([w_c, w_b])
            k_cb_o = -2.0 * (
                dlp_kernel_2d(p_cb, p_o, n_o, pde, param) * w_o[None, :]
            )
            k_o_cb = -2.0 * (
                dlp_kernel_2d(p_o, p_cb, n_cb, pde, param) * w_cb[None, :]
            )
            d_oo = _eval_2d_self_shell_mat(
                corner, 2.0 * rad, 4.0 * rad, order, pde, param
            )
            m_oo = np.eye(n_sh, dtype=dtype) - 2.0 * d_oo
            r_cb, x2 = schur_rcip_step(r_cb, k_cb_o, k_o_cb, m_oo, p2, pw2)
            outer_steps_pb.append((x2, k_cb_o, 2.0 * rad, 4.0 * rad))
            rad *= 2.0

        return _Corner2DCompression(
            r_cb=r_cb,
            m_base=np.eye(2 * n_sh, dtype=dtype),
            r_base=r_pb,
            outer_steps=outer_steps_pb,
            q_pows=[],
            a_lap=None,
            n_deep=0,
            n_outer=m_outer,
            pb_block=pb_blk,
            pb_tip_radius=tip_rad,
        )

    if use_doubling and is_straight:
        if pde == "laplace":
            n_outer = 0
        else:
            # 2D Yukawa/Helmholtz deviation from Laplace is O((kr)^2 |log(kr)|):
            # at 4*rad*param <= 4e-7, deviation is < 2e-12.
            r_split = 4e-7 / max(param, 1e-12)
            n_outer = max(2, min(n_sub - 1, math.ceil(-math.log2(r_split))))
    else:
        n_outer = n_sub - 1
    n_deep = (n_sub - 1) - n_outer

    h0 = 2.0 ** (-n_sub)
    q_pows: list[RedhefferScattering] = []
    a_lap: np.ndarray | None = None

    if n_deep > 0:
        rad_ref = 0.25
        p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, rad_ref, order)
        p_b, n_b, w_b, _ = _eval_corner_shell_2d(
            corner, rad_ref, 2.0 * rad_ref, order
        )
        p_o, n_o, w_o, _ = _eval_corner_shell_2d(
            corner, 2.0 * rad_ref, 4.0 * rad_ref, order
        )
        d_cc = _eval_2d_self_shell_mat(corner, 0.0, rad_ref, order, "laplace", 0.0)
        d_bb = _eval_2d_self_shell_mat(
            corner, rad_ref, 2.0 * rad_ref, order, "laplace", 0.0
        )
        d_cb = dlp_kernel_2d(p_c, p_b, n_b, "laplace", 0.0) * w_b[None, :]
        d_bc = dlp_kernel_2d(p_b, p_c, n_c, "laplace", 0.0) * w_c[None, :]
        m_base = (
            np.eye(2 * n_sh) - 2.0 * np.block([[d_cc, d_cb], [d_bc, d_bb]])
        ).astype(dtype)
        r_base = np.linalg.inv(m_base)

        p_cb = np.vstack([p_c, p_b])
        n_cb = np.vstack([n_c, n_b])
        w_cb = np.concatenate([w_c, w_b])
        a_lap = (
            -2.0 * (dlp_kernel_2d(p_cb, p_o, n_o, "laplace", 0.0) * w_o[None, :])
        ).astype(dtype)
        b_lap = (
            -2.0 * (dlp_kernel_2d(p_o, p_cb, n_cb, "laplace", 0.0) * w_cb[None, :])
        ).astype(dtype)
        d_oo = _eval_2d_self_shell_mat(
            corner, 2.0 * rad_ref, 4.0 * rad_ref, order, "laplace", 0.0
        )
        m_oo = (np.eye(n_sh) - 2.0 * d_oo).astype(dtype)

        q_step = build_rcip_redheffer_step(a_lap, b_lap, m_oo, p2, pw2)
        max_b = math.floor(math.log2(n_deep)) + 1
        q_pows.append(q_step)
        for _ in range(max_b - 1):
            q_pows.append(redheffer_star(q_pows[-1], q_pows[-1]))

        q_acc: RedhefferScattering | None = None
        k = n_deep
        bit = 0
        while k > 0:
            if k & 1:
                q_acc = (
                    q_pows[bit]
                    if q_acc is None
                    else redheffer_star(q_acc, q_pows[bit])
                )
            k >>= 1
            bit += 1
        assert q_acc is not None
        r_cb = redheffer_apply(q_acc, r_base)
        rad = h0 * (2.0**n_deep)
    else:
        p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, h0, order)
        p_b, n_b, w_b, _ = _eval_corner_shell_2d(corner, h0, 2.0 * h0, order)
        d_cc = _eval_2d_self_shell_mat(corner, 0.0, h0, order, pde, param)
        d_bb = _eval_2d_self_shell_mat(corner, h0, 2.0 * h0, order, pde, param)
        d_cb = dlp_kernel_2d(p_c, p_b, n_b, pde, param) * w_b[None, :]
        d_bc = dlp_kernel_2d(p_b, p_c, n_c, pde, param) * w_c[None, :]
        m_base = np.eye(2 * n_sh, dtype=dtype) - 2.0 * np.block(
            [[d_cc, d_cb], [d_bc, d_bb]]
        )
        r_base = np.linalg.inv(m_base)
        r_cb = r_base.copy()
        rad = h0

    outer_steps: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for _ in range(n_outer):
        p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, rad, order)
        p_b, n_b, w_b, _ = _eval_corner_shell_2d(corner, rad, 2.0 * rad, order)
        p_o, n_o, w_o, _ = _eval_corner_shell_2d(
            corner, 2.0 * rad, 4.0 * rad, order
        )
        p_cb = np.vstack([p_c, p_b])
        n_cb = np.vstack([n_c, n_b])
        w_cb = np.concatenate([w_c, w_b])
        k_cb_o = -2.0 * (dlp_kernel_2d(p_cb, p_o, n_o, pde, param) * w_o[None, :])
        k_o_cb = -2.0 * (dlp_kernel_2d(p_o, p_cb, n_cb, pde, param) * w_cb[None, :])
        d_oo = _eval_2d_self_shell_mat(
            corner, 2.0 * rad, 4.0 * rad, order, pde, param
        )
        m_oo = np.eye(n_sh, dtype=dtype) - 2.0 * d_oo
        r_cb, x2 = schur_rcip_step(r_cb, k_cb_o, k_o_cb, m_oo, p2, pw2)
        outer_steps.append((x2, k_cb_o, 2.0 * rad, 4.0 * rad))
        rad *= 2.0

    return _Corner2DCompression(
        r_cb=r_cb,
        m_base=m_base,
        r_base=r_base,
        outer_steps=outer_steps,
        q_pows=q_pows,
        a_lap=a_lap,
        n_deep=n_deep,
        n_outer=n_outer,
    )


def _eval_2d_shell_close(
    corner: CornerCluster2D,
    sa: float,
    sb: float,
    sig_sh: np.ndarray,
    order: int,
    targets: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate 2D DLP contribution of one shell with Newton + split-``sinh``."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    u_out = np.zeros(len(targets), dtype=dtype)
    panel_order = len(sig_sh) // 2
    s_nodes, w_s = gl_panel(panel_order, sa, sb)
    du = sb - sa

    for arm_idx, arm in enumerate((corner.arm_left, corner.arm_right)):
        sig_arm = sig_sh[arm_idx * panel_order : (arm_idx + 1) * panel_order]
        pos_s, nrm_s, sp_s, _ = arm.eval_fn(s_nodes)
        p_end, _, _, _ = arm.eval_fn(np.array([sa, sb]))
        panel_len = float(np.sum(w_s * sp_s))
        mid_p = 0.5 * (p_end[0] + p_end[1])
        s_cand = np.concatenate([[sa], s_nodes, [sb]])
        p_cand, _, _, _ = arm.eval_fn(s_cand)

        for it, xt in enumerate(targets):
            dist_est = float(np.linalg.norm(xt - mid_p)) - 0.5 * panel_len
            if dist_est > 1.5 * panel_len:
                kv = dlp_kernel_2d(xt[None, :], pos_s, nrm_s, pde, param)[0]
                u_out[it] += np.sum(kv * sp_s * w_s * sig_arm)
                continue

            idx_min = int(np.argmin(np.linalg.norm(p_cand - xt[None, :], axis=-1)))
            s_cl = float(s_cand[idx_min])
            eps = 1e-6 * du
            for _ in range(10):
                p0, _, _, _ = arm.eval_fn(np.array([s_cl]))
                s_p = min(sb, s_cl + eps)
                s_m = max(sa, s_cl - eps)
                pp, _, _, _ = arm.eval_fn(np.array([s_p]))
                pm, _, _, _ = arm.eval_fn(np.array([s_m]))
                tang = (pp[0] - pm[0]) / max(s_p - s_m, 1e-30)
                denom = float(np.dot(tang, tang))
                if denom < 1e-30:
                    break
                step = float(np.dot(xt - p0[0], tang)) / denom
                s_cl = float(np.clip(s_cl + step, sa, sb))
                if abs(step) < 1e-13 * du:
                    break

            p_cl, _, sp_cl, _ = arm.eval_fn(np.array([s_cl]))
            d_phys = float(np.linalg.norm(xt - p_cl[0]))
            delta_s = max(d_phys / max(float(sp_cl[0]), 1e-12), 1e-14 * du)
            nq = 48 if d_phys < 0.15 * panel_len else 32
            sq, wq = sinh_quad_1d(sa, sb, s_cl, delta_s, nq)
            pq, nq_v, spq, _ = arm.eval_fn(sq)
            l_s = barycentric_lagrange_matrix(s_nodes, sq)
            sig_q = l_s @ sig_arm
            kv = dlp_kernel_2d(xt[None, :], pq, nq_v, pde, param)[0]
            u_out[it] += np.sum(kv * spq * wq * sig_q)
    return u_out


def evaluate_2d_close_potential(
    curve: PolygonCurve2D,
    shell_densities: Sequence[Sequence[tuple[float, float, np.ndarray]]],
    order: int,
    targets: np.ndarray,
    pde: str = "laplace",
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate a 2D double-layer potential at arbitrary close-to-corner targets.

    Applies projected Newton closest-point search and split ``sinh`` barycentric
    quadrature on every fine panel whose distance to a target is less than
    ``1.5`` panel lengths.

    Parameters:
        curve: Closed 2D boundary specification.
        shell_densities: Per-corner list of ``(sa, sb, sigma_shell)`` tuples.
        order: Gauss-Legendre order per panel.
        targets: Target coordinates of shape ``(n_targets, 2)``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: PDE parameter.

    Returns:
        1D array of evaluated potential values of length ``len(targets)``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pts = np.atleast_2d(np.asarray(targets, dtype=float))
    u_out = np.zeros(len(pts), dtype=dtype)
    for corner, shells in zip(curve.corners, shell_densities, strict=True):
        for sa, sb, sig_sh in shells:
            u_out += _eval_2d_shell_close(
                corner, sa, sb, sig_sh, order, pts, pde, param
            )
    return u_out


def solve_2d_corner_recursive_rcip(
    curve: PolygonCurve2D,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 16,
    n_sub: int = 64,
    use_doubling: bool = True,
    near_corner_target: np.ndarray | None = None,
    rtol: float = 1e-13,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-15,
    outer_shells: int | None = None,
) -> RecursiveRCIP2DResult:
    """Solve a 2D Dirichlet BIE via Redheffer-doubled or power-band RCIP.

    Uses exact Redheffer star-product doubling on scale-invariant straight
    corners (and on deep asymptotic sub-levels of Yukawa/Helmholtz), or
    opt-in ``basis="power_band"`` as the terminal innermost block inside
    ``outer_shells`` dyadic RCIP shells, solving the compressed coarse system
    in GMRES and reconstructing fine shell densities with split-``sinh``
    barycentric evaluation down to :math:`10^{-6} h`.

    Parameters:
        curve: Closed 2D piecewise-smooth boundary specification.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        order: Gauss-Legendre order per panel.
        n_sub: Total dyadic refinement depth toward each corner (default ``64``).
        use_doubling: If ``True``, accelerate scale-invariant/deep levels via
            Redheffer binary squaring (ignored when ``basis="power_band"``).
        near_corner_target: Optional override for the near-corner evaluation
            point.
        rtol: GMRES relative tolerance.
        basis: Corner basis choice: ``"dyadic_rcip"`` (default) or
            ``"power_band"`` (uses a universal fixed-band-of-powers terminal
            block inside ``outer_shells`` outer dyadic shells).
        power_band: Power range ``(beta_min, beta_max)`` when
            ``basis="power_band"`` (default ``(0.5, 50.0)``).
        power_tol: Truncation tolerance for the power-band basis (default
            ``1e-15``).
        outer_shells: Optional number of outer dyadic shells wrapped around the
            terminal power-band block (defaults to ``2`` for straight Laplace,
            asymptotic cutoff for Yukawa/Helmholtz, and ``16`` for curved
            corners).

    Returns:
        :class:`RecursiveRCIP2DResult` with accuracy, timing, and compression
        metrics.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_corners = len(curve.corners)
    n_sh = 2 * order
    n_c_per = 2 * n_sh
    n_coarse = n_corners * n_c_per
    n_fine = n_corners * (n_sub + 1) * n_sh
    p2, _ = _build_2side_step_ops(order)

    t0 = time.perf_counter()
    comp_list: list[_Corner2DCompression] = []
    coarse_pos: list[np.ndarray] = []
    coarse_nrm: list[np.ndarray] = []
    coarse_wts: list[np.ndarray] = []

    for corner in curve.corners:
        comp = _compress_single_corner_2d_fast(
            corner,
            order,
            n_sub,
            pde,
            param,
            use_doubling=use_doubling,
            basis=basis,
            power_band=power_band,
            power_tol=power_tol,
            outer_shells=outer_shells,
        )
        comp_list.append(comp)
        pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        coarse_pos.append(np.vstack([pc, pb]))
        coarse_nrm.append(np.vstack([nc, nb]))
        coarse_wts.append(np.concatenate([wc, wb]))

    k_circ = np.zeros((n_coarse, n_coarse), dtype=dtype)
    for i in range(n_corners):
        sl_i = slice(i * n_c_per, (i + 1) * n_c_per)
        for j in range(n_corners):
            if i == j:
                continue
            sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
            k_circ[sl_i, sl_j] = -2.0 * (
                dlp_kernel_2d(
                    coarse_pos[i], coarse_pos[j], coarse_nrm[j], pde, param
                )
                * coarse_wts[j][None, :]
            )

    a_comp = np.eye(n_coarse, dtype=dtype)
    for j in range(n_corners):
        sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
        a_comp[:, sl_j] += k_circ[:, sl_j] @ comp_list[j].r_cb
    setup_time = time.perf_counter() - t0

    all_pos = np.vstack(coarse_pos)
    rhs = -2.0 * free_space_green_2d(
        all_pos, curve.exterior_source, pde=pde, param=param
    )

    t1 = time.perf_counter()
    iters = [0]

    def _cb(_: float) -> None:
        iters[0] += 1

    tilde_c, info = gmres(
        a_comp,
        rhs,
        rtol=rtol,
        atol=0.0,
        restart=min(100, n_coarse),
        callback=_cb,
        callback_type="pr_norm",
    )
    if info != 0:
        raise RuntimeError(f"2D recursive RCIP GMRES failed (info={info})")
    solve_time = time.perf_counter() - t1

    x_near = (
        curve.near_corner_target
        if near_corner_target is None
        else np.asarray(near_corner_target, dtype=float)
    )
    targets = np.vstack([curve.interior_target, x_near])
    near_dist = float(
        min(np.linalg.norm(x_near - c.vertex) for c in curve.corners)
    )

    # Downward shell reconstruction (unwinding enough levels past target distance)
    min_s_needed = max(near_dist * 1e-4, 2.0 ** (-n_sub))
    max_unwind_total = min(
        n_sub - 1, max(36, math.ceil(-math.log2(min_s_needed)))
    )
    all_shells: list[list[tuple[float, float, np.ndarray]]] = []

    for idx_c, comp in enumerate(comp_list):
        sl = slice(idx_c * n_c_per, (idx_c + 1) * n_c_per)
        tilde_cur = tilde_c[sl].copy()
        shells_c: list[tuple[float, float, np.ndarray]] = []

        for x2, k_cb_o, sa, sb in reversed(comp.outer_steps):
            sig_o = x2 @ tilde_cur
            shells_c.append((sa, sb, sig_o))
            tilde_cur = p2 @ tilde_cur[:n_sh] - k_cb_o @ sig_o

        if comp.pb_block is not None:
            perm = _swap_lr_perm_2d(order)
            tip_r = comp.pb_tip_radius
            # Expand real and (if complex Helmholtz) imaginary parts cleanly
            if np.iscomplexobj(tilde_cur):
                exp_re = comp.pb_block.expand(
                    tilde_cur[perm].real, corner_radius=tip_r
                )
                exp_im = comp.pb_block.expand(
                    tilde_cur[perm].imag, corner_radius=tip_r
                )
                expanded_pb = [
                    (b0, a0, c0, v0 + 1j * v1)
                    for (b0, a0, c0, v0), (_, _, _, v1) in zip(
                        exp_re, exp_im, strict=True
                    )
                ]
            else:
                expanded_pb = comp.pb_block.expand(
                    tilde_cur[perm], corner_radius=tip_r
                )
            # Pair branch 1 (arm_left, reversed from CCW to ascending s) and
            # branch 0 (arm_right, already ascending s) per radial interval
            ar_pb = float(comp.pb_block.aspect_ratio)
            for idx_p in range(0, len(expanded_pb), 2):
                _, r_lo_l, r_hi_l, v_left_ccw = expanded_pb[idx_p]
                _, r_lo_r, r_hi_r, v_right = expanded_pb[idx_p + 1]
                s_lo = r_lo_r
                s_hi = r_hi_r
                if s_hi <= 1e-16 * tip_r:
                    continue
                # Undo aspect_ratio scaling on branch 1 interval check
                _ = (r_lo_l / ar_pb, r_hi_l / ar_pb)
                sig_pair = np.concatenate([v_left_ccw[::-1], v_right])
                shells_c.append((s_lo, s_hi, sig_pair))
        elif comp.n_deep > 0:
            assert comp.a_lap is not None

            def _get_r(
                m_lvl: int,
                _q_pows: list[RedhefferScattering] = comp.q_pows,
                _r_base: np.ndarray = comp.r_base,
            ) -> np.ndarray:
                if m_lvl == 0:
                    return _r_base
                q_acc: RedhefferScattering | None = None
                kk = m_lvl
                bb = 0
                while kk > 0:
                    if kk & 1:
                        q_acc = (
                            _q_pows[bb]
                            if q_acc is None
                            else redheffer_star(q_acc, _q_pows[bb])
                        )
                    kk >>= 1
                    bb += 1
                assert q_acc is not None
                return redheffer_apply(q_acc, _r_base)

            n_unwind = min(comp.n_deep, max(0, max_unwind_total - comp.n_outer))
            rad = 0.25 * (2.0 ** (-comp.n_outer))
            for step_i in range(n_unwind):
                m_rem = comp.n_deep - step_i
                r_use = _get_r(m_rem)
                sig_o = (r_use @ tilde_cur)[n_sh:]
                shells_c.append((2.0 * rad, 4.0 * rad, sig_o))
                tilde_cur = p2 @ tilde_cur[:n_sh] - comp.a_lap @ sig_o
                rad *= 0.5
            r_rem = _get_r(comp.n_deep - n_unwind)
            sig_rem = r_rem @ tilde_cur
            shells_c.append((2.0 * rad, 4.0 * rad, sig_rem[n_sh:]))
            shells_c.append((0.0, 2.0 * rad, sig_rem[:n_sh]))
        else:
            h0 = 2.0 ** (-n_sub)
            sig_base = np.linalg.solve(comp.m_base, tilde_cur)
            shells_c.append((h0, 2.0 * h0, sig_base[n_sh:]))
            shells_c.append((0.0, h0, sig_base[:n_sh]))
        all_shells.append(shells_c)

    u_num = evaluate_2d_close_potential(
        curve, all_shells, order, targets, pde=pde, param=param
    )
    u_ex = free_space_green_2d(targets, curve.exterior_source, pde=pde, param=param)

    return RecursiveRCIP2DResult(
        geometry=curve.name,
        pde=pde,
        param=float(param),
        order=order,
        n_sub=n_sub,
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=float(n_fine) / float(n_coarse),
        n_doubled_levels=max(c.n_deep for c in comp_list),
        gmres_iters=iters[0],
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0])),
        err_near_corner=float(abs(u_num[1] - u_ex[1]) / abs(u_ex[1])),
        near_corner_distance=near_dist,
        tilde_coarse=tilde_c,
    )


def benchmark_redheffer_doubling_2d(
    curve: PolygonCurve2D | None = None,
    order: int = 16,
    n_sub: int = 64,
) -> dict[str, float]:
    """Compare Redheffer doubling against explicit level-by-level 2D RCIP.

    Measures wall-clock speedup and relative Frobenius agreement between
    :func:`redheffer_power` and explicit level-by-level Schur recursion on the
    re-entrant corner of ``curve`` (default: 2D L-shape).

    Parameters:
        curve: Optional :class:`PolygonCurve2D` (defaults to
            :func:`make_2d_lshape`).
        order: Gauss-Legendre order per panel.
        n_sub: Number of dyadic refinement levels (default ``64``).

    Returns:
        Dictionary containing ``rel_diff``, ``t_explicit_s``, ``t_doubling_s``,
        ``speedup``, ``fixed_point_squarings``, and ``fixed_point_trans_norm``.
    """
    dom = make_2d_lshape() if curve is None else curve
    corner = dom.corners[0]

    t0 = time.perf_counter()
    c_exp = _compress_single_corner_2d_fast(
        corner, order, n_sub, "laplace", 0.0, use_doubling=False
    )
    t_exp = time.perf_counter() - t0

    t1 = time.perf_counter()
    c_dbl = _compress_single_corner_2d_fast(
        corner, order, n_sub, "laplace", 0.0, use_doubling=True
    )
    t_dbl = time.perf_counter() - t1

    rel_diff = float(
        np.linalg.norm(c_dbl.r_cb - c_exp.r_cb) / np.linalg.norm(c_exp.r_cb)
    )
    _, n_sq, fp_norm = redheffer_fixed_point(
        c_dbl.q_pows[0], r_base=c_dbl.r_base, tol=1e-14
    )
    return {
        "order": float(order),
        "n_sub": float(n_sub),
        "rel_diff": rel_diff,
        "t_explicit_s": t_exp,
        "t_doubling_s": t_dbl,
        "speedup": t_exp / max(t_dbl, 1e-12),
        "fixed_point_squarings": float(n_sq),
        "fixed_point_trans_norm": fp_norm,
    }


# ---------------------------------------------------------------------------
# Geometry 2: 3D Curved Edges (60-deg Lens & Variable-Dihedral Curved Ridge)
# ---------------------------------------------------------------------------


class SphericalLens3D:
    """Axisymmetric 3D curved lens formed by two spherical caps.

    Diameter is ``2 * radius`` (default ``1.0``) with interior dihedral angle
    ``2 * half_angle_deg`` (default ``60`` degrees) along the equator
    ``r = radius, z = 0``.
    """

    def __init__(self, radius: float = 0.5, half_angle_deg: float = 30.0) -> None:
        self.radius = float(radius)
        self.alpha = math.radians(half_angle_deg)
        self.sphere_r = self.radius / math.sin(self.alpha)
        self.z_off = self.sphere_r * math.cos(self.alpha)
        self.arc_scale = self.sphere_r * self.alpha
        self.name = f"3d_curved_lens_{round(2.0 * half_angle_deg)}deg"

    def eval_meridian(
        self,
        cap: int,
        u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate meridian coordinates ``(r, z, nr, nz, jac)`` at ``u in [0, 1]``.

        Parameters:
            cap: ``+1`` for upper cap, ``-1`` for lower cap.
            u: Across-edge coordinate (``u = 0`` on the edge, ``u = 1`` at pole).

        Returns:
            Tuple ``(r, z, nr, nz, jac)``.
        """
        u_arr = np.asarray(u, dtype=float)
        psi = self.alpha * (1.0 - u_arr)
        r = self.sphere_r * np.sin(psi)
        z = cap * (self.sphere_r * np.cos(psi) - self.z_off)
        nr = np.sin(psi)
        nz = cap * np.cos(psi)
        jac = r * self.arc_scale
        return r, z, nr, nz, jac

    def eval_surface(
        self,
        cap: int,
        phi: np.ndarray,
        u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 3D positions, outward unit normals, and surface Jacobians.

        Parameters:
            cap: ``+1`` for upper cap, ``-1`` for lower cap.
            phi: Azimuthal angles in radians.
            u: Across-edge coordinate in ``[0, 1]``.

        Returns:
            Tuple ``(pos, normal, jac)``.
        """
        phi_b, u_b = np.broadcast_arrays(
            np.asarray(phi, dtype=float), np.asarray(u, dtype=float)
        )
        r, z, nr, nz, jac = self.eval_meridian(cap, u_b)
        cp = np.cos(phi_b)
        sp = np.sin(phi_b)
        pos = np.stack([r * cp, r * sp, z], axis=-1)
        nrm = np.stack([nr * cp, nr * sp, nz], axis=-1)
        return pos, nrm, jac


class VariableDihedralRidge3D:
    """Non-planar 3D curved ridge with spatially varying dihedral angle.

    Both upper and lower caps are smooth polynomials on the disk
    :math:`x^2 + y^2 \\le a^2` meeting along a non-planar 3D saddle curve with
    dihedral angle varying over roughly :math:`[51^\\circ, 85^\\circ]`.
    """

    def __init__(
        self,
        radius: float = 0.5,
        saddle_amp: float = 0.10,
        slope_mean: float = 0.70,
        slope_var: float = 0.22,
    ) -> None:
        self.radius = float(radius)
        self.saddle_amp = float(saddle_amp)
        self.slope_mean = float(slope_mean)
        self.slope_var = float(slope_var)
        self.name = "3d_variable_dihedral_curved_ridge"

    def dihedral_angle_deg(self, phi: np.ndarray) -> np.ndarray:
        """Return exact interior dihedral angle in degrees along the ridge.

        Parameters:
            phi: Azimuthal angle(s) in radians.

        Returns:
            Interior dihedral angle(s) in degrees.
        """
        phi_arr = np.asarray(phi, dtype=float)
        u_zero = np.zeros_like(phi_arr)
        _, n_pos, _ = self.eval_surface(+1, phi_arr, u_zero)
        _, n_neg, _ = self.eval_surface(-1, phi_arr, u_zero)
        cos_ext = np.clip(np.sum(n_pos * n_neg, axis=-1), -1.0, 1.0)
        return np.rad2deg(np.pi - np.arccos(cos_ext))

    def eval_surface(
        self,
        cap: int,
        phi: np.ndarray,
        u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 3D positions, outward unit normals, and surface Jacobians.

        Parameters:
            cap: ``+1`` for upper cap, ``-1`` for lower cap.
            phi: Azimuthal angle(s) in radians.
            u: Across-edge coordinate in ``[0, 1]`` (``u = 0`` on the ridge).

        Returns:
            Tuple ``(pos, normal, jac)``.
        """
        phi_b, u_b = np.broadcast_arrays(
            np.asarray(phi, dtype=float), np.asarray(u, dtype=float)
        )
        a = self.radius
        cz = self.saddle_amp
        t0 = self.slope_mean
        t1 = self.slope_var
        cp = np.cos(phi_b)
        sp = np.sin(phi_b)
        r = a * (1.0 - u_b)
        dr_du = -a
        x = r * cp
        y = r * sp

        f_r = 0.5 * (a * a - r * r) / a
        df_dr = -r / a
        g_fn = t0 + t1 * (r / a) * cp
        dg_dr = t1 * cp / a
        dg_dp = -t1 * (r / a) * sp

        c2p = np.cos(2.0 * phi_b)
        s2p = np.sin(2.0 * phi_b)
        z_base = cz * r * r * c2p
        dzb_dr = 2.0 * cz * r * c2p
        dzb_dp = -2.0 * cz * r * r * s2p

        z = z_base + cap * f_r * g_fn
        dz_dr = dzb_dr + cap * (df_dr * g_fn + f_r * dg_dr)
        dz_dp = dzb_dp + cap * (f_r * dg_dp)

        px_p = -r * sp
        py_p = r * cp
        pz_p = dz_dp
        px_u = dr_du * cp
        py_u = dr_du * sp
        pz_u = dz_dr * dr_du

        nx = py_p * pz_u - pz_p * py_u
        ny = pz_p * px_u - px_p * pz_u
        nz = px_p * py_u - py_p * px_u
        if cap < 0:
            nx, ny, nz = -nx, -ny, -nz
        jac = np.sqrt(nx * nx + ny * ny + nz * nz)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_j = np.where(jac > 0.0, 1.0 / jac, 0.0)
        pos = np.stack([x, y, z], axis=-1)
        nrm = np.stack([nx * inv_j, ny * inv_j, nz * inv_j], axis=-1)
        return pos, nrm, jac


@dataclass(frozen=True)
class RecursiveRCIP3DEdgeResult:
    """Result summary for a 3D curved-edge recursive RCIP solve.

    Parameters:
        geometry: Geometry name.
        pde: PDE name.
        param: PDE parameter.
        n_coarse: Coarse compressed DOF count solved in GMRES.
        n_fine: Equivalent fine graded DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        flops_reduction: Dense matvec FLOP ratio ``(n_fine / n_coarse)**2``.
        gmres_iters: GMRES iteration count on the compressed system.
        setup_time_s: Wall-clock seconds for recursive RCIP setup.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at an interior point.
        err_near_edge: Relative potential error at the near-edge target.
        near_edge_distance: Physical distance from the curved edge.
        extra_target_errors: Optional tuple of relative potential errors at
            user-supplied ``extra_targets``.
        l_top: Number of outer true-3D graded levels kept explicitly in the
            coarse system (``0`` for exact coupled mode or full-depth
            interpolation).
        chebyshev_nodes: Tuple ``(m_theta, m_gamma)`` of Chebyshev sample
            counts used for deep RCIP setup compression (``(0, 0)`` for exact
            coupled mode).
        setup_equiv_fine_matvecs: Local RCIP setup FLOPs expressed in
            equivalent uncompressed fine-mesh matvecs.
        solve_equiv_fine_matvecs: Compressed GMRES solve FLOPs expressed in
            equivalent uncompressed fine-mesh matvecs.
        total_cost_in_equiv_fine_matvecs: Total setup plus GMRES solve FLOPs
            expressed in equivalent uncompressed fine-mesh matvecs.
    """

    geometry: str
    pde: str
    param: float
    n_coarse: int
    n_fine: int
    compression_ratio: float
    flops_reduction: float
    gmres_iters: int
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_edge: float
    near_edge_distance: float
    extra_target_errors: tuple[float, ...] = ()
    l_top: int = 0
    chebyshev_nodes: tuple[int, int] = (0, 0)
    setup_equiv_fine_matvecs: float = 0.0
    solve_equiv_fine_matvecs: float = 0.0
    total_cost_in_equiv_fine_matvecs: float = 0.0


def _dlp_axi_3d(
    rt: float | np.ndarray,
    zt: float | np.ndarray,
    rs: np.ndarray,
    zs: np.ndarray,
    nrs: np.ndarray,
    nzs: np.ndarray,
    dphi: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Cancellation-free axisymmetric 3D DLP kernel evaluation."""
    sh = np.sin(0.5 * dphi)
    r2 = (rt - rs) ** 2 + 4.0 * rt * rs * sh * sh + (zt - zs) ** 2
    nz = r2 > 0.0
    r2_safe = np.where(nz, r2, 1.0)
    r_safe = np.sqrt(r2_safe)
    dot = (rt - rs - 2.0 * rt * sh * sh) * nrs + (zt - zs) * nzs
    if pde == "laplace":
        val = dot / (4.0 * np.pi * r2_safe * r_safe)
    elif pde == "yukawa":
        kr = param * r_safe
        val = (1.0 + kr) * np.exp(-kr) * dot / (4.0 * np.pi * r2_safe * r_safe)
    elif pde == "helmholtz":
        kr = param * r_safe
        val = (
            (1.0 - 1j * kr)
            * np.exp(1j * kr)
            * dot
            / (4.0 * np.pi * r2_safe * r_safe)
        )
    else:
        raise ValueError(f"Unsupported pde: {pde!r}")
    return np.where(nz, val, 0.0)


def _assemble_axi_panel_modes(
    lens: SphericalLens3D,
    cap_t: int,
    u_t_nodes: np.ndarray,
    cap_s: int,
    ua: float,
    ub: float,
    p_u: int,
    modes: np.ndarray,
    pde: str,
    param: float,
    same: bool = False,
    adj: bool = False,
) -> np.ndarray:
    """Assemble azimuthal Fourier mode blocks ``(M, len(u_t), p_u)`` for a lens."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_modes = len(modes)
    n_ut = len(u_t_nodes)
    u_s_nodes, w_u_s = gl_panel(p_u, ua, ub)
    k_mat = np.zeros((n_modes, n_ut, p_u), dtype=dtype)
    du = ub - ua
    sy = lens.arc_scale
    rt_arr, zt_arr, _, _, _ = lens.eval_meridian(cap_t, u_t_nodes)

    for ia, ua_t in enumerate(u_t_nodes):
        rt = float(rt_arr[ia])
        zt = float(zt_arr[ia])
        if same:
            sx = max(rt, 1e-6)
            if sx < 0.35 * sy * du:
                h_phi = math.pi
                n_tau = max(32, 2 * int(modes[-1]) + 6)
                n_r = 14
            else:
                h_phi = min(0.25 * math.pi, max(2.0 * du * sy / sx, 1e-7))
                n_tau = 14
                n_r = 12
            dp_loc, us_loc, w_loc = sinh_polar_rect_quad(
                -h_phi, h_phi, ua, ub, 0.0, float(ua_t), sx, sy, n_tau=n_tau, n_r=n_r
            )
            rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, us_loc)
            kv = (
                _dlp_axi_3d(rt, zt, rs, zs, nrs, nzs, dp_loc, pde, param)
                * js
                * w_loc
            )
            l_u = barycentric_lagrange_matrix(u_s_nodes, us_loc)
            cos_m = np.cos(modes[:, None] * dp_loc[None, :])
            k_mat[:, ia, :] += (cos_m * kv[None, :]) @ l_u
            if h_phi < math.pi - 1e-12:
                dp_o, wp_o = sinh_quad_1d(h_phi, math.pi, 0.0, h_phi, 36)
                cos_m = np.cos(modes[:, None] * dp_o[None, :])
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, u_s_nodes)
                kv = _dlp_axi_3d(
                    rt,
                    zt,
                    rs[None, :],
                    zs[None, :],
                    nrs[None, :],
                    nzs[None, :],
                    dp_o[:, None],
                    pde,
                    param,
                )
                k_mat[:, ia, :] += cos_m @ (
                    2.0 * kv * js[None, :] * wp_o[:, None] * w_u_s[None, :]
                )
        else:
            u_cl = float(np.clip(ua_t, ua, ub))
            rs_c, zs_c, _, _, _ = lens.eval_meridian(cap_s, np.array([u_cl]))
            min_d = math.hypot(rt - float(rs_c[0]), zt - float(zs_c[0]))
            sx = max(float(rs_c[0]), 0.05 * lens.radius)
            delta_phi = min(0.5 * math.pi, max(min_d / sx, 1e-12))
            dp, wp = sinh_quad_1d(0.0, math.pi, 0.0, delta_phi, 56)
            cos_m = np.cos(modes[:, None] * dp[None, :])
            dist_u = (
                min(abs(float(ua_t) - ua), abs(float(ua_t) - ub))
                if not (ua <= ua_t <= ub)
                else 0.0
            )
            if adj or (min_d < 1.5 * sy * du):
                uq, wuq = sinh_quad_1d(
                    ua, ub, u_cl, max(dist_u, min_d / sy, 1e-12), 28
                )
                l_u = barycentric_lagrange_matrix(u_s_nodes, uq)
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, uq)
                kv = _dlp_axi_3d(
                    rt,
                    zt,
                    rs[None, :],
                    zs[None, :],
                    nrs[None, :],
                    nzs[None, :],
                    dp[:, None],
                    pde,
                    param,
                )
                k_mat[:, ia, :] += (
                    cos_m @ (2.0 * kv * js[None, :] * wp[:, None] * wuq[None, :])
                ) @ l_u
            else:
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap_s, u_s_nodes)
                kv = _dlp_axi_3d(
                    rt,
                    zt,
                    rs[None, :],
                    zs[None, :],
                    nrs[None, :],
                    nzs[None, :],
                    dp[:, None],
                    pde,
                    param,
                )
                k_mat[:, ia, :] += cos_m @ (
                    2.0 * kv * js[None, :] * wp[:, None] * w_u_s[None, :]
                )
    return k_mat


def _solve_3d_lens_recursive_rcip(
    lens: SphericalLens3D,
    pde: str,
    param: float,
    n_phi: int,
    p_u: int,
    n_sub: int,
    u_edge: float,
    caps_u: tuple[tuple[float, float], ...],
    near_edge_distance: float,
    x_src: np.ndarray,
    rtol: float,
    extra_targets: np.ndarray | None = None,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int | None = None,
) -> RecursiveRCIP3DEdgeResult:
    """Azimuthal Fourier-mode buffered-shell Schur RCIP + Newton close eval."""
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    t0 = time.perf_counter()
    n_modes = n_phi // 2 + 1
    modes = np.arange(n_modes, dtype=float)
    p2, pw2 = _build_2side_step_ops(p_u)
    n_sh = 2 * p_u

    def _sh(
        ua_t: float,
        ub_t: float,
        ua_s: float,
        ub_s: float,
        same: bool = False,
        adj: bool = False,
    ) -> np.ndarray:
        u_t, _ = gl_panel(p_u, ua_t, ub_t)
        bpp = _assemble_axi_panel_modes(
            lens, +1, u_t, +1, ua_s, ub_s, p_u, modes, pde, param, same=same, adj=adj
        )
        bpm = _assemble_axi_panel_modes(
            lens,
            +1,
            u_t,
            -1,
            ua_s,
            ub_s,
            p_u,
            modes,
            pde,
            param,
            same=False,
            adj=(same or adj),
        )
        out = np.empty((n_modes, n_sh, n_sh), dtype=dtype)
        out[:, :p_u, :p_u] = bpp
        out[:, :p_u, p_u:] = bpm
        out[:, p_u:, :p_u] = bpm
        out[:, p_u:, p_u:] = bpp
        return out

    eye_2s = np.eye(2 * n_sh, dtype=dtype)
    eye_s = np.eye(n_sh, dtype=dtype)
    use_pb_lens = basis == "power_band"
    pb_blk_lens: Any | None = None
    if use_pb_lens:
        from volumential.fmm.corner_power_band import (
            CornerOptions,
            build_power_band_corner_operator,
        )

        n_outer_lens = (
            min(n_sub - 1, 10)
            if power_outer_shells is None
            else max(0, int(power_outer_shells))
        )
        h0 = u_edge * (2.0 ** (-(n_outer_lens + 1)))
        pb_blk_lens = build_power_band_corner_operator(
            2.0 * lens.alpha,
            CornerOptions(
                basis="power_band",
                band=power_band,
                power_tol=power_tol,
                kind="dirichlet",
                n_coarse=p_u,
                outer_shells=2,
            ),
            panel_ordering="rcip_3d",
            aspect_ratio=1.0,
        )
        r_pb_base = pb_blk_lens.compressed_inverse.astype(dtype)
        m_base = np.broadcast_to(eye_2s, (n_modes, 2 * n_sh, 2 * n_sh)).copy()
        r_cb = np.broadcast_to(
            r_pb_base, (n_modes, 2 * n_sh, 2 * n_sh)
        ).copy()
        n_steps_lens = n_outer_lens
    else:
        h0 = u_edge * (2.0 ** (-n_sub))
        d_cc = _sh(0.0, h0, 0.0, h0, same=True)
        d_cb = _sh(0.0, h0, h0, 2.0 * h0, adj=True)
        d_bc = _sh(h0, 2.0 * h0, 0.0, h0, adj=True)
        d_bb = _sh(h0, 2.0 * h0, h0, 2.0 * h0, same=True)

        m_base = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
        r_cb = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=dtype)
        for m in range(n_modes):
            d_b = np.block([[d_cc[m], d_cb[m]], [d_bc[m], d_bb[m]]])
            m_base[m] = eye_2s - 2.0 * d_b
            r_cb[m] = np.linalg.inv(m_base[m])
        n_steps_lens = n_sub - 1

    recon: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    rad = h0
    for _ in range(n_steps_lens):
        d_c_o = _sh(0.0, rad, 2.0 * rad, 4.0 * rad, adj=False)
        d_b_o = _sh(rad, 2.0 * rad, 2.0 * rad, 4.0 * rad, adj=True)
        d_o_c = _sh(2.0 * rad, 4.0 * rad, 0.0, rad, adj=False)
        d_o_b = _sh(2.0 * rad, 4.0 * rad, rad, 2.0 * rad, adj=True)
        d_o_o = _sh(2.0 * rad, 4.0 * rad, 2.0 * rad, 4.0 * rad, same=True)

        x2_m = np.empty((n_modes, n_sh, 2 * n_sh), dtype=dtype)
        k_cbo_m = np.empty((n_modes, 2 * n_sh, n_sh), dtype=dtype)
        for m in range(n_modes):
            k_cbo = -2.0 * np.vstack([d_c_o[m], d_b_o[m]])
            k_ocb = -2.0 * np.hstack([d_o_c[m], d_o_b[m]])
            m_oo = eye_s - 2.0 * d_o_o[m]
            r_cb[m], x2 = schur_rcip_step(r_cb[m], k_cbo, k_ocb, m_oo, p2, pw2)
            x2_m[m] = x2
            k_cbo_m[m] = k_cbo
        recon.append((x2_m, k_cbo_m, 2.0 * rad, 4.0 * rad))
        rad *= 2.0

    n_cap = len(caps_u)
    n_c_mode = (2 + n_cap) * n_sh
    a_modes = np.zeros((n_modes, n_c_mode, n_c_mode), dtype=dtype)
    d_ec_list = [
        (
            _sh(0.0, 0.5 * u_edge, ua, ub, adj=False),
            _sh(0.5 * u_edge, u_edge, ua, ub, adj=(idx == 0)),
        )
        for idx, (ua, ub) in enumerate(caps_u)
    ]
    d_ce_list = [
        (
            _sh(ua, ub, 0.0, 0.5 * u_edge, adj=False),
            _sh(ua, ub, 0.5 * u_edge, u_edge, adj=(idx == 0)),
        )
        for idx, (ua, ub) in enumerate(caps_u)
    ]
    d_cc_cap = [
        [
            _sh(ua_t, ub_t, ua_s, ub_s, same=(i == j), adj=(abs(i - j) == 1))
            for j, (ua_s, ub_s) in enumerate(caps_u)
        ]
        for i, (ua_t, ub_t) in enumerate(caps_u)
    ]
    for m in range(n_modes):
        d_ec = np.hstack([np.vstack([a[m], b[m]]) for a, b in d_ec_list])
        d_ce = np.vstack([np.hstack([a[m], b[m]]) for a, b in d_ce_list])
        d_cap = np.block(
            [[d_cc_cap[i][j][m] for j in range(n_cap)] for i in range(n_cap)]
        )
        eye_cap = np.eye(n_cap * n_sh, dtype=dtype)
        a_modes[m] = np.block(
            [
                [eye_2s, -2.0 * d_ec],
                [-2.0 * (d_ce @ r_cb[m]), eye_cap - 2.0 * d_cap],
            ]
        )
    setup_time = time.perf_counter() - t0

    # Assemble modal RHS via real/complex FFT along phi
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    coarse_intervals = [(0.0, 0.5 * u_edge), (0.5 * u_edge, u_edge), *caps_u]
    rhs_phys = np.zeros((n_phi, n_c_mode), dtype=dtype)
    for idx_iv, (ua, ub) in enumerate(coarse_intervals):
        un, _ = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
        p_pos, _, _ = lens.eval_surface(+1, pp, uu)
        p_neg, _, _ = lens.eval_surface(-1, pp, uu)
        g_pos = -2.0 * free_space_green_3d(p_pos, x_src, pde, param)
        g_neg = -2.0 * free_space_green_3d(p_neg, x_src, pde, param)
        sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
        rhs_phys[:, sl] = np.hstack([g_pos, g_neg])

    rhs_hat = np.fft.fft(rhs_phys, axis=0)
    t1 = time.perf_counter()
    sol_hat = np.zeros_like(rhs_hat)
    max_iters = 0
    for k_freq in range(n_phi):
        m_idx = min(k_freq, n_phi - k_freq)
        it_m = [0]

        def _cb(_: float, _it: list[int] = it_m) -> None:
            _it[0] += 1

        sol_k, info = gmres(
            a_modes[m_idx],
            rhs_hat[k_freq],
            rtol=rtol,
            atol=0.0,
            restart=min(60, n_c_mode),
            callback=_cb,
            callback_type="pr_norm",
        )
        if info != 0:
            raise RuntimeError(f"3D lens mode {k_freq} GMRES failed (info={info})")
        sol_hat[k_freq] = sol_k
        max_iters = max(max_iters, it_m[0])
    solve_time = time.perf_counter() - t1

    # Reconstruct fine modal densities and transform back to physical phi nodes
    fine_shells: list[tuple[float, float, np.ndarray]] = []
    tilde_hat = sol_hat[:, : 2 * n_sh].copy()
    for x2_m, k_cbo_m, oa, ob in reversed(recon):
        sig_o_hat = np.zeros((n_phi, n_sh), dtype=np.complex128)
        next_hat = np.zeros((n_phi, 2 * n_sh), dtype=np.complex128)
        for k_freq in range(n_phi):
            m_idx = min(k_freq, n_phi - k_freq)
            sig_o = x2_m[m_idx] @ tilde_hat[k_freq]
            sig_o_hat[k_freq] = sig_o
            next_hat[k_freq] = p2 @ tilde_hat[k_freq, :n_sh] - k_cbo_m[m_idx] @ sig_o
        sig_o_phys = np.fft.ifft(sig_o_hat, axis=0)
        if dtype is np.float64:
            sig_o_phys = sig_o_phys.real
        fine_shells.append((oa, ob, sig_o_phys.reshape(n_phi, 2, p_u)))
        tilde_hat = next_hat

    if pb_blk_lens is not None:
        # Expand terminal power-band modal densities on [0, 2*h0] into fine
        # dyadic panels down to machine scale for exact close-to-edge eval.
        tilde_phys = np.fft.ifft(tilde_hat, axis=0)
        if dtype is np.float64:
            tilde_phys = tilde_phys.real
        pb_exp_all: list[list[tuple[int, float, float, np.ndarray]]] = []
        for ip in range(n_phi):
            if np.iscomplexobj(tilde_phys):
                e_re = pb_blk_lens.expand(
                    tilde_phys[ip].real, corner_radius=2.0 * h0
                )
                e_im = pb_blk_lens.expand(
                    tilde_phys[ip].imag, corner_radius=2.0 * h0
                )
                pb_exp_all.append(
                    [
                        (b0, a0, c0, v0 + 1j * v1)
                        for (b0, a0, c0, v0), (_, _, _, v1) in zip(
                            e_re, e_im, strict=True
                        )
                    ]
                )
            else:
                pb_exp_all.append(
                    pb_blk_lens.expand(tilde_phys[ip], corner_radius=2.0 * h0)
                )
        n_pb_pairs = len(pb_exp_all[0]) // 2
        for idx_p in range(n_pb_pairs):
            _, ua_b, ub_b, v0_s1 = pb_exp_all[0][2 * idx_p]
            if ub_b <= 1e-16 * (2.0 * h0):
                continue
            n_q_p = len(v0_s1)
            sig_pair = np.empty((n_phi, 2, n_q_p), dtype=dtype)
            for ip in range(n_phi):
                # branch 1 = lower cap (-1, reversed from CCW), branch 0 = upper (+1)
                sig_pair[ip, 0] = pb_exp_all[ip][2 * idx_p + 1][3]
                sig_pair[ip, 1] = pb_exp_all[ip][2 * idx_p][3][::-1]
            fine_shells.append((ua_b, ub_b, sig_pair))
    else:
        sig_b_hat = np.zeros((n_phi, 2 * n_sh), dtype=np.complex128)
        for k_freq in range(n_phi):
            m_idx = min(k_freq, n_phi - k_freq)
            sig_b_hat[k_freq] = np.linalg.solve(
                m_base[m_idx], tilde_hat[k_freq]
            )
        sig_b_phys = np.fft.ifft(sig_b_hat, axis=0)
        if dtype is np.float64:
            sig_b_phys = sig_b_phys.real
        fine_shells.append(
            (h0, 2.0 * h0, sig_b_phys[:, n_sh:].reshape(n_phi, 2, p_u))
        )
        fine_shells.append(
            (0.0, h0, sig_b_phys[:, :n_sh].reshape(n_phi, 2, p_u))
        )

    sol_phys = np.fft.ifft(sol_hat, axis=0)
    if dtype is np.float64:
        sol_phys = sol_phys.real
    for idx_c, (ua, ub) in enumerate(caps_u):
        sl = slice((2 + idx_c) * n_sh, (3 + idx_c) * n_sh)
        fine_shells.append((ua, ub, sol_phys[:, sl].reshape(n_phi, 2, p_u)))

    # High-order projected Newton + split-sinh close evaluation
    def _eval_close(x_tgt: np.ndarray) -> complex | float:
        rt = math.hypot(float(x_tgt[0]), float(x_tgt[1]))
        zt = float(x_tgt[2])
        phi_t = math.atan2(float(x_tgt[1]), float(x_tgt[0]))
        val = dtype(0.0)
        sy = lens.arc_scale
        for ua, ub, sig_p2u in fine_shells:
            p_loc = sig_p2u.shape[2]
            un, wn = gl_panel(p_loc, ua, ub)
            du = ub - ua
            for ic, cap in enumerate((+1, -1)):
                sig_pu = sig_p2u[:, ic, :]  # (n_phi, p_u)
                u_cand = np.concatenate([[ua], un, [ub]])
                rc, zc, _, _, _ = lens.eval_meridian(cap, u_cand)
                u_cl = float(u_cand[int(np.argmin((rc - rt) ** 2 + (zc - zt) ** 2))])
                eps_u = 1e-6 * du
                for _ in range(10):
                    r0, z0, _, _, _ = lens.eval_meridian(cap, np.array([u_cl]))
                    u_p = min(ub, u_cl + eps_u)
                    u_m = max(ua, u_cl - eps_u)
                    rp, zp, _, _, _ = lens.eval_meridian(cap, np.array([u_p]))
                    rm, zm, _, _, _ = lens.eval_meridian(cap, np.array([u_m]))
                    dr = float(rp[0] - rm[0]) / max(u_p - u_m, 1e-30)
                    dz = float(zp[0] - zm[0]) / max(u_p - u_m, 1e-30)
                    den = dr * dr + dz * dz
                    if den < 1e-30:
                        break
                    num = (rt - float(r0[0])) * dr + (zt - float(z0[0])) * dz
                    step = num / den
                    u_cl = float(np.clip(u_cl + step, ua, ub))
                    if abs(step) < 1e-13 * du:
                        break
                r_cl, z_cl, _, _, _ = lens.eval_meridian(cap, np.array([u_cl]))
                min_d = math.hypot(rt - float(r_cl[0]), zt - float(z_cl[0]))
                r_eff = max(float(r_cl[0]), 0.05 * lens.radius)
                delta_phi = min(0.5 * math.pi, max(min_d / r_eff, 1e-13))
                nq_phi = 96 if delta_phi < 1e-3 else 64
                dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
                phi_q = phi_t + dphi
                l_phi = trigonometric_interp_matrix(n_phi, phi_q)
                if min_d < 2.0 * sy * du:
                    nq_u = 40 if min_d < 0.2 * sy * du else 28
                    uq, wuq = sinh_quad_1d(
                        ua, ub, u_cl, max(min_d / sy, 1e-13 * du), nq_u
                    )
                    l_u = barycentric_lagrange_matrix(un, uq)
                    sig_q = l_phi @ sig_pu @ l_u.T
                else:
                    uq, wuq = un, wn
                    sig_q = l_phi @ sig_pu
                rs, zs, nrs, nzs, js = lens.eval_meridian(cap, uq)
                kv = _dlp_axi_3d(
                    rt,
                    zt,
                    rs[None, :],
                    zs[None, :],
                    nrs[None, :],
                    nzs[None, :],
                    dphi[:, None],
                    pde,
                    param,
                )
                val += np.sum(
                    kv * js[None, :] * sig_q * wphi[:, None] * wuq[None, :]
                )
        return val

    x_int = np.array([0.12, -0.08, 0.03], dtype=float)
    phi0 = 0.65
    x_near = np.array(
        [
            (lens.radius - near_edge_distance) * math.cos(phi0),
            (lens.radius - near_edge_distance) * math.sin(phi0),
            0.0,
        ],
        dtype=float,
    )
    u_int = _eval_close(x_int)
    u_near = _eval_close(x_near)
    ex_int = free_space_green_3d(x_int, x_src, pde=pde, param=param)
    ex_near = free_space_green_3d(x_near, x_src, pde=pde, param=param)
    extra_errs: list[float] = []
    if extra_targets is not None:
        et_arr = np.atleast_2d(np.asarray(extra_targets, dtype=float))
        for xt_e in et_arr:
            ue = _eval_close(xt_e)
            exe = free_space_green_3d(xt_e, x_src, pde=pde, param=param)
            extra_errs.append(float(abs(ue - exe) / abs(exe)))

    n_coarse = n_phi * n_c_mode
    n_fine = n_phi * (n_sub + 1 + n_cap) * n_sh
    comp_ratio = float(n_fine) / float(n_coarse)
    return RecursiveRCIP3DEdgeResult(
        geometry=lens.name,
        pde=pde,
        param=float(param),
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        gmres_iters=max_iters,
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_int - ex_int) / abs(ex_int)),
        err_near_edge=float(abs(u_near - ex_near) / abs(ex_near)),
        near_edge_distance=float(near_edge_distance),
        extra_target_errors=tuple(extra_errs),
    )


def _assemble_ridge_panel_batched(
    surf: VariableDihedralRidge3D,
    cap_t: int,
    u_t_nodes: np.ndarray,
    cap_s: int,
    ua: float,
    ub: float,
    p_u: int,
    n_phi: int,
    pde: str,
    param: float,
    same: bool = False,
    adj: bool = False,
) -> np.ndarray:
    """Fast BLAS-vectorized assembly of a non-axisymmetric ridge DLP block.

    Evaluates source-panel geometry once across all target ``u_t_nodes`` when
    possible and replaces ``einsum`` with batched BLAS ``matmul``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_ut = len(u_t_nodes)
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    u_s_nodes, w_u_s = gl_panel(p_u, ua, ub)
    k_mat = np.zeros((n_phi, n_ut, n_phi, p_u), dtype=dtype)
    idx_i = np.arange(n_phi)[:, None]
    idx_m = np.arange(n_phi)[None, :]
    idx_k = (idx_i + idx_m) % n_phi
    du = ub - ua
    sy = surf.radius * math.hypot(1.0, surf.slope_mean)

    if same:
        h_phi_cap = math.pi / 4.0
        for ia, ua_t in enumerate(u_t_nodes):
            pos_t, _, _ = surf.eval_surface(cap_t, phi_nodes, np.full(n_phi, ua_t))
            r_eff = max(surf.radius * (1.0 - float(ua_t)), 1e-6)
            if r_eff < 0.35 * sy * du:
                h_phi = math.pi
                n_tau = max(32, n_phi + 8)
                n_r = 14
                t_brk: tuple[float, ...] = (-3.0, 0.0, 3.0)
            else:
                h_phi = min(h_phi_cap, max(2.0 * du * sy / r_eff, 1e-7))
                n_tau = 12
                n_r = 14
                t_brk = (-3.0, -1.5, 0.0, 1.5, 3.0)
            dphi_loc, us_loc, w_loc = sinh_polar_rect_quad(
                -h_phi,
                h_phi,
                ua,
                ub,
                0.0,
                float(ua_t),
                r_eff,
                sy,
                n_tau=n_tau,
                n_r=n_r,
                tau_breaks=t_brk,
            )
            phi_q = phi_nodes[:, None] + dphi_loc[None, :]
            us_q = np.broadcast_to(us_loc[None, :], phi_q.shape)
            pos_s, nrm_s, jac_s = surf.eval_surface(cap_s, phi_q, us_q)
            kval = (
                dlp_kernel_3d_split(
                    pos_t[:, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                )
                * jac_s
                * w_loc[None, :]
            )
            l_u = barycentric_lagrange_matrix(u_s_nodes, us_loc)
            l_phi = trigonometric_interp_matrix(n_phi, dphi_loc)
            basis = (l_phi[:, :, None] * l_u[:, None, :]).reshape(
                len(dphi_loc), n_phi * p_u
            )
            k_mat[idx_i, ia, idx_k, :] += (kval @ basis).reshape(n_phi, n_phi, p_u)

            if h_phi < math.pi - 1e-12:
                nq_out = max(32, 2 * n_phi)
                dp1, wp1 = sinh_quad_1d(h_phi, math.pi, 0.0, h_phi, nq_out)
                dphi_out = np.concatenate([-dp1[::-1], dp1])
                wphi_out = np.concatenate([wp1[::-1], wp1])
                l_phi_o = trigonometric_interp_matrix(n_phi, dphi_out)
                phi_q = phi_nodes[:, None, None] + dphi_out[None, :, None]
                pos_s, nrm_s, jac_s = surf.eval_surface(
                    cap_s, phi_q, u_s_nodes[None, None, :]
                )
                kv = (
                    dlp_kernel_3d_split(
                        pos_t[:, None, None, :],
                        pos_s,
                        nrm_s,
                        1.0,
                        pde,
                        param,
                        "full",
                    )
                    * jac_s
                    * wphi_out[None, :, None]
                    * w_u_s[None, None, :]
                )
                k_mat[idx_i, ia, idx_k, :] += np.swapaxes(
                    np.matmul(np.swapaxes(kv, 1, 2), l_phi_o), 1, 2
                )
        return k_mat.reshape(n_phi * n_ut, n_phi * p_u)

    # Non-same panel: batch source evaluation when well-separated (adj=False)
    pp_t, uu_t = np.meshgrid(phi_nodes, u_t_nodes, indexing="ij")
    pos_t_all, _, _ = surf.eval_surface(cap_t, pp_t, uu_t)  # (n_phi, n_ut, 3)

    if not adj:
        u_cl_arr = np.clip(u_t_nodes, ua, ub)
        pp_c, uu_c = np.meshgrid(phi_nodes, u_cl_arr, indexing="ij")
        pos_near_all, _, _ = surf.eval_surface(cap_s, pp_c, uu_c)
        min_d_global = float(
            np.min(np.linalg.norm(pos_t_all - pos_near_all, axis=-1))
        )
        if min_d_global >= 1.5 * sy * du:
            r_eff = max(
                surf.radius * (1.0 - float(np.mean(u_cl_arr))), 0.05 * surf.radius
            )
            delta_phi = min(0.5 * math.pi, max(min_d_global / r_eff, 1e-11))
            nq_phi = (
                max(64, 3 * n_phi)
                if delta_phi < 5e-2
                else max(52, 2 * n_phi + 12)
            )
            dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
            l_phi = trigonometric_interp_matrix(n_phi, dphi)
            phi_q = phi_nodes[:, None, None] + dphi[None, :, None]
            pos_s, nrm_s, jac_s = surf.eval_surface(
                cap_s, phi_q, u_s_nodes[None, None, :]
            )
            wt_s = jac_s * wphi[None, :, None] * w_u_s[None, None, :]
            for ia in range(n_ut):
                kv = (
                    dlp_kernel_3d_split(
                        pos_t_all[:, ia, None, None, :],
                        pos_s,
                        nrm_s,
                        1.0,
                        pde,
                        param,
                        "full",
                    )
                    * wt_s
                )
                k_mat[idx_i, ia, idx_k, :] = np.swapaxes(
                    np.matmul(np.swapaxes(kv, 1, 2), l_phi), 1, 2
                )
            return k_mat.reshape(n_phi * n_ut, n_phi * p_u)

    for ia, ua_t in enumerate(u_t_nodes):
        pos_t = pos_t_all[:, ia, :]
        u_cl = float(np.clip(ua_t, ua, ub))
        pos_near, _, _ = surf.eval_surface(cap_s, phi_nodes, np.full(n_phi, u_cl))
        min_d = float(np.min(np.linalg.norm(pos_t - pos_near, axis=-1)))
        r_eff = max(surf.radius * (1.0 - u_cl), 0.05 * surf.radius)
        delta_phi = min(0.5 * math.pi, max(min_d / r_eff, 1e-12))
        nq_phi = (
            max(72, 3 * n_phi)
            if delta_phi < 5e-3
            else (
                max(60, 2 * n_phi + 20)
                if delta_phi < 5e-2
                else max(52, 2 * n_phi + 12)
            )
        )
        dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
        l_phi = trigonometric_interp_matrix(n_phi, dphi)
        dist_u = (
            min(abs(float(ua_t) - ua), abs(float(ua_t) - ub))
            if not (ua <= ua_t <= ub)
            else 0.0
        )
        if adj or (min_d < 1.5 * sy * du):
            uq, wuq = sinh_quad_1d(ua, ub, u_cl, max(dist_u, min_d / sy, 1e-12), 26)
            l_u = barycentric_lagrange_matrix(u_s_nodes, uq)
            phi_q = phi_nodes[:, None, None] + dphi[None, :, None]
            pos_s, nrm_s, jac_s = surf.eval_surface(cap_s, phi_q, uq[None, None, :])
            kv = (
                dlp_kernel_3d_split(
                    pos_t[:, None, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                )
                * jac_s
                * wphi[None, :, None]
                * wuq[None, None, :]
            )
            kv_b = np.matmul(kv, l_u)
        else:
            phi_q = phi_nodes[:, None, None] + dphi[None, :, None]
            pos_s, nrm_s, jac_s = surf.eval_surface(
                cap_s, phi_q, u_s_nodes[None, None, :]
            )
            kv_b = (
                dlp_kernel_3d_split(
                    pos_t[:, None, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                )
                * jac_s
                * wphi[None, :, None]
                * w_u_s[None, None, :]
            )
        k_mat[idx_i, ia, idx_k, :] = np.swapaxes(
            np.matmul(np.swapaxes(kv_b, 1, 2), l_phi), 1, 2
        )
    return k_mat.reshape(n_phi * n_ut, n_phi * p_u)


def _solve_3d_ridge_recursive_rcip(
    surf: VariableDihedralRidge3D,
    pde: str,
    param: float,
    n_phi: int,
    p_u: int,
    n_sub: int,
    u_edge: float,
    caps_u: tuple[tuple[float, float], ...],
    near_edge_distance: float,
    x_src: np.ndarray,
    rtol: float,
    extra_targets: np.ndarray | None = None,
) -> RecursiveRCIP3DEdgeResult:
    """Coupled buffered-shell Schur RCIP + 2D Newton close eval on curved ridge."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    t0 = time.perf_counter()
    p1, pw1 = step_prolongation_1d(p_u)
    n_sh = 2 * n_phi * p_u
    eye_2np = np.eye(2 * n_phi, dtype=float)
    p_step = np.vstack(
        [np.kron(eye_2np, p1[:p_u, :]), np.kron(eye_2np, p1[p_u:, :])]
    )
    pw_step = np.hstack(
        [np.kron(eye_2np, pw1[:, :p_u]), np.kron(eye_2np, pw1[:, p_u:])]
    )

    def _sh(
        ua_t: float,
        ub_t: float,
        ua_s: float,
        ub_s: float,
        same: bool = False,
        adj: bool = False,
    ) -> np.ndarray:
        u_t, _ = gl_panel(p_u, ua_t, ub_t)
        bpp = _assemble_ridge_panel_batched(
            surf, +1, u_t, +1, ua_s, ub_s, p_u, n_phi, pde, param, same=same, adj=adj
        )
        bpm = _assemble_ridge_panel_batched(
            surf,
            +1,
            u_t,
            -1,
            ua_s,
            ub_s,
            p_u,
            n_phi,
            pde,
            param,
            same=False,
            adj=(same or adj),
        )
        bmp = _assemble_ridge_panel_batched(
            surf,
            -1,
            u_t,
            +1,
            ua_s,
            ub_s,
            p_u,
            n_phi,
            pde,
            param,
            same=False,
            adj=(same or adj),
        )
        bmm = _assemble_ridge_panel_batched(
            surf, -1, u_t, -1, ua_s, ub_s, p_u, n_phi, pde, param, same=same, adj=adj
        )
        return np.block([[bpp, bpm], [bmp, bmm]])

    h0 = u_edge * (2.0 ** (-n_sub))
    d_base = np.block(
        [
            [_sh(0.0, h0, 0.0, h0, same=True), _sh(0.0, h0, h0, 2.0 * h0, adj=True)],
            [
                _sh(h0, 2.0 * h0, 0.0, h0, adj=True),
                _sh(h0, 2.0 * h0, h0, 2.0 * h0, same=True),
            ],
        ]
    )
    m_base = np.eye(2 * n_sh, dtype=dtype) - 2.0 * d_base
    r_cb = np.linalg.inv(m_base)

    recon: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    rad = h0
    for _ in range(n_sub - 1):
        k_cb_o = -2.0 * np.vstack(
            [
                _sh(0.0, rad, 2.0 * rad, 4.0 * rad, adj=False),
                _sh(rad, 2.0 * rad, 2.0 * rad, 4.0 * rad, adj=True),
            ]
        )
        k_o_cb = -2.0 * np.hstack(
            [
                _sh(2.0 * rad, 4.0 * rad, 0.0, rad, adj=False),
                _sh(2.0 * rad, 4.0 * rad, rad, 2.0 * rad, adj=True),
            ]
        )
        m_oo = np.eye(n_sh, dtype=dtype) - 2.0 * _sh(
            2.0 * rad, 4.0 * rad, 2.0 * rad, 4.0 * rad, same=True
        )
        r_cb, x2 = schur_rcip_step(r_cb, k_cb_o, k_o_cb, m_oo, p_step, pw_step)
        recon.append((x2, k_cb_o, 2.0 * rad, 4.0 * rad))
        rad *= 2.0

    n_cap = len(caps_u)
    d_ec = np.hstack(
        [
            np.vstack(
                [
                    _sh(0.0, 0.5 * u_edge, ua, ub, adj=False),
                    _sh(0.5 * u_edge, u_edge, ua, ub, adj=(idx == 0)),
                ]
            )
            for idx, (ua, ub) in enumerate(caps_u)
        ]
    )
    d_ce = np.vstack(
        [
            np.hstack(
                [
                    _sh(ua, ub, 0.0, 0.5 * u_edge, adj=False),
                    _sh(ua, ub, 0.5 * u_edge, u_edge, adj=(idx == 0)),
                ]
            )
            for idx, (ua, ub) in enumerate(caps_u)
        ]
    )
    d_cc_cap = np.zeros((n_cap * n_sh, n_cap * n_sh), dtype=dtype)
    for i, (ua_t, ub_t) in enumerate(caps_u):
        for j, (ua_s, ub_s) in enumerate(caps_u):
            sl_i = slice(i * n_sh, (i + 1) * n_sh)
            sl_j = slice(j * n_sh, (j + 1) * n_sh)
            d_cc_cap[sl_i, sl_j] = _sh(
                ua_t, ub_t, ua_s, ub_s, same=(i == j), adj=(abs(i - j) == 1)
            )

    a_comp = np.block(
        [
            [np.eye(2 * n_sh, dtype=dtype), -2.0 * d_ec],
            [
                -2.0 * (d_ce @ r_cb),
                np.eye(n_cap * n_sh, dtype=dtype) - 2.0 * d_cc_cap,
            ],
        ]
    )
    setup_time = time.perf_counter() - t0

    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi

    def _shell_coords(ua: float, ub: float) -> np.ndarray:
        un, _ = gl_panel(p_u, ua, ub)
        pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
        p_pos, _, _ = surf.eval_surface(+1, pp, uu)
        p_neg, _, _ = surf.eval_surface(-1, pp, uu)
        return np.vstack([p_pos.reshape(-1, 3), p_neg.reshape(-1, 3)])

    rhs = -2.0 * np.concatenate(
        [
            free_space_green_3d(
                _shell_coords(0.0, 0.5 * u_edge), x_src, pde, param
            ),
            free_space_green_3d(
                _shell_coords(0.5 * u_edge, u_edge), x_src, pde, param
            ),
            *[
                free_space_green_3d(_shell_coords(ua, ub), x_src, pde, param)
                for ua, ub in caps_u
            ],
        ]
    )

    t1 = time.perf_counter()
    iters = [0]

    def _cb(_: float) -> None:
        iters[0] += 1

    sol, info = gmres(
        a_comp,
        rhs,
        rtol=rtol,
        atol=0.0,
        restart=min(100, len(rhs)),
        callback=_cb,
        callback_type="pr_norm",
    )
    if info != 0:
        raise RuntimeError(f"3D curved ridge GMRES failed (info={info})")
    solve_time = time.perf_counter() - t1

    tilde_cur = sol[: 2 * n_sh].copy()
    fine_shells: list[tuple[float, float, np.ndarray]] = []
    for x2, k_cb_o, oa, ob in reversed(recon):
        sig_o = x2 @ tilde_cur
        fine_shells.append((oa, ob, sig_o))
        tilde_cur = p_step @ tilde_cur[:n_sh] - k_cb_o @ sig_o
    sig_base = np.linalg.solve(m_base, tilde_cur)
    fine_shells.append((h0, 2.0 * h0, sig_base[n_sh:]))
    fine_shells.append((0.0, h0, sig_base[:n_sh]))
    for idx, (ua, ub) in enumerate(caps_u):
        sl = slice((2 + idx) * n_sh, (3 + idx) * n_sh)
        fine_shells.append((ua, ub, sol[sl]))

    sy = surf.radius * math.hypot(1.0, surf.slope_mean)

    def _eval_close(x_tgt: np.ndarray) -> complex | float:
        val = dtype(0.0)
        phi_t_init = math.atan2(float(x_tgt[1]), float(x_tgt[0]))
        for ua, ub, sig in fine_shells:
            sig2 = sig.reshape(2, n_phi, p_u)
            un, wn = gl_panel(p_u, ua, ub)
            du = ub - ua
            for ic, cap in enumerate((+1, -1)):
                u_cand = np.concatenate([[ua], un, [ub]])
                p_cand, _, _ = surf.eval_surface(
                    cap, np.full_like(u_cand, phi_t_init), u_cand
                )
                dists = np.linalg.norm(p_cand - x_tgt[None, :], axis=-1)
                u_cl = float(u_cand[int(np.argmin(dists))])
                phi_cl = phi_t_init
                eps_p = 1e-6
                eps_u = 1e-6 * du
                for _ in range(10):
                    p0, _, _ = surf.eval_surface(
                        cap, np.array([phi_cl]), np.array([u_cl])
                    )
                    pp1, _, _ = surf.eval_surface(
                        cap, np.array([phi_cl + eps_p]), np.array([u_cl])
                    )
                    pp0, _, _ = surf.eval_surface(
                        cap, np.array([phi_cl - eps_p]), np.array([u_cl])
                    )
                    u_p = min(ub, u_cl + eps_u)
                    u_m = max(ua, u_cl - eps_u)
                    pu1, _, _ = surf.eval_surface(
                        cap, np.array([phi_cl]), np.array([u_p])
                    )
                    pu0, _, _ = surf.eval_surface(
                        cap, np.array([phi_cl]), np.array([u_m])
                    )
                    jp = (pp1[0] - pp0[0]) / (2.0 * eps_p)
                    ju = (pu1[0] - pu0[0]) / max(u_p - u_m, 1e-30)
                    rv = x_tgt - p0[0]
                    g11 = float(np.dot(jp, jp)) + 1e-18
                    g12 = float(np.dot(jp, ju))
                    g22 = float(np.dot(ju, ju)) + 1e-18
                    b1 = float(np.dot(jp, rv))
                    b2 = float(np.dot(ju, rv))
                    det = max(g11 * g22 - g12 * g12, 1e-30)
                    dp_step = (g22 * b1 - g12 * b2) / det
                    du_step = (-g12 * b1 + g11 * b2) / det
                    phi_cl += float(np.clip(dp_step, -0.2, 0.2))
                    u_cl = float(np.clip(u_cl + du_step, ua, ub))
                    if abs(dp_step) < 1e-13 and abs(du_step) < 1e-13 * du:
                        break
                p_cl, _, _ = surf.eval_surface(
                    cap, np.array([phi_cl]), np.array([u_cl])
                )
                min_d = float(np.linalg.norm(x_tgt - p_cl[0]))
                pp1, _, _ = surf.eval_surface(
                    cap, np.array([phi_cl + eps_p]), np.array([u_cl])
                )
                pp0, _, _ = surf.eval_surface(
                    cap, np.array([phi_cl - eps_p]), np.array([u_cl])
                )
                sp = max(
                    float(np.linalg.norm(pp1[0] - pp0[0])) / (2.0 * eps_p),
                    0.05 * surf.radius,
                )
                delta_phi = min(0.5 * math.pi, max(min_d / sp, 1e-13))
                nq_phi = (
                    max(128, 4 * n_phi)
                    if delta_phi < 1e-5
                    else (
                        max(96, 3 * n_phi)
                        if delta_phi < 1e-3
                        else max(64, 2 * n_phi + 12)
                    )
                )
                dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
                phi_q_1d = phi_cl + dphi
                l_phi = trigonometric_interp_matrix(n_phi, phi_q_1d)
                if min_d < 2.0 * sy * du:
                    nq_u = (
                        48
                        if min_d < 1e-3 * sy * du
                        else (40 if min_d < 0.2 * sy * du else 28)
                    )
                    uq, wuq = sinh_quad_1d(
                        ua, ub, u_cl, max(min_d / sy, 1e-13 * du), nq_u
                    )
                    l_u = barycentric_lagrange_matrix(un, uq)
                    sig_q = l_phi @ sig2[ic] @ l_u.T
                else:
                    uq, wuq = un, wn
                    sig_q = l_phi @ sig2[ic]
                pp, uu = np.meshgrid(phi_q_1d, uq, indexing="ij")
                pos_s, nrm_s, jac_s = surf.eval_surface(cap, pp, uu)
                kv = dlp_kernel_3d_split(
                    x_tgt[None, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                )
                val += np.sum(kv * jac_s * sig_q * wphi[:, None] * wuq[None, :])
        return val

    x_int = np.array([0.10, -0.05, 0.02], dtype=float)
    phi0 = 0.7
    p_edge, _, _ = surf.eval_surface(+1, np.array([phi0]), np.array([0.0]))
    inward = np.array([-math.cos(phi0), -math.sin(phi0), 0.0], dtype=float)
    x_near = p_edge[0] + near_edge_distance * inward

    u_int = _eval_close(x_int)
    u_near = _eval_close(x_near)
    ex_int = free_space_green_3d(x_int, x_src, pde=pde, param=param)
    ex_near = free_space_green_3d(x_near, x_src, pde=pde, param=param)
    extra_errs: list[float] = []
    if extra_targets is not None:
        et_arr = np.atleast_2d(np.asarray(extra_targets, dtype=float))
        for xt_e in et_arr:
            ue = _eval_close(xt_e)
            exe = free_space_green_3d(xt_e, x_src, pde=pde, param=param)
            extra_errs.append(float(abs(ue - exe) / abs(exe)))

    cost = compute_ridge_equivalent_fine_matvecs(
        mode="exact_coupled",
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        gmres_iters=iters[0],
        pde=pde,
        n_cap=n_cap,
    )
    n_coarse = int(cost["n_coarse"])
    n_fine = int(cost["n_fine"])
    comp_ratio = float(cost["compression_ratio"])
    return RecursiveRCIP3DEdgeResult(
        geometry=surf.name,
        pde=pde,
        param=float(param),
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        gmres_iters=iters[0],
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_int - ex_int) / abs(ex_int)),
        err_near_edge=float(abs(u_near - ex_near) / abs(ex_near)),
        near_edge_distance=float(near_edge_distance),
        extra_target_errors=tuple(extra_errs),
        l_top=0,
        chebyshev_nodes=(0, 0),
        setup_equiv_fine_matvecs=float(cost["setup_equiv_fine_matvecs"]),
        solve_equiv_fine_matvecs=float(cost["solve_equiv_fine_matvecs"]),
        total_cost_in_equiv_fine_matvecs=float(
            cost["total_cost_in_equiv_fine_matvecs"]
        ),
    )


def ridge_local_cross_section_params(
    surf: VariableDihedralRidge3D,
    phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact normal-plane dihedral angle and arm-length ratio on a ridge.

    Projects the upper and lower cap across-edge tangent vectors
    :math:`\\partial_u \\mathbf{x}_{\\pm}(\\phi, 0)` onto the plane orthogonal to
    the ridge tangent :math:`\\partial_\\phi \\mathbf{x}(\\phi, 0)` to obtain the
    exact interior dihedral angle :math:`\\theta(\\phi)` (in radians) and the
    cross-sectional arm-length ratio
    :math:`\\gamma(\\phi) = L_-(\\phi) / L_+(\\phi)`.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` geometry specification.
        phi: 1D (or arbitrary-shape) array of azimuthal angles in radians.

    Returns:
        Tuple ``(theta_rad, gamma)`` of arrays matching ``np.asarray(phi)``.
    """
    phi_arr = np.asarray(phi, dtype=float)
    a = surf.radius
    cz = surf.saddle_amp
    t0 = surf.slope_mean
    t1 = surf.slope_var
    cp = np.cos(phi_arr)
    sp = np.sin(phi_arr)
    c2p = np.cos(2.0 * phi_arr)
    s2p = np.sin(2.0 * phi_arr)

    t_phi = np.stack([-a * sp, a * cp, -2.0 * cz * a * a * s2p], axis=-1)
    t_hat = t_phi / np.linalg.norm(t_phi, axis=-1, keepdims=True)
    g0 = t0 + t1 * cp
    w_pos = np.stack([-a * cp, -a * sp, a * (g0 - 2.0 * cz * a * c2p)], axis=-1)
    w_neg = np.stack([-a * cp, -a * sp, a * (-g0 - 2.0 * cz * a * c2p)], axis=-1)

    v_pos = w_pos - np.sum(w_pos * t_hat, axis=-1, keepdims=True) * t_hat
    v_neg = w_neg - np.sum(w_neg * t_hat, axis=-1, keepdims=True) * t_hat
    l_pos = np.linalg.norm(v_pos, axis=-1)
    l_neg = np.linalg.norm(v_neg, axis=-1)
    gamma = l_neg / l_pos
    cos_th = np.clip(
        np.sum(v_pos * v_neg, axis=-1) / (l_pos * l_neg), -1.0, 1.0
    )
    theta_rad = np.arccos(cos_th)
    return theta_rad, gamma


@dataclass(frozen=True)
class WedgeRCIPBlock:
    """Scale-invariant 2D normal-plane asymmetric wedge RCIP compression block.

    Parameters:
        theta_rad: Interior dihedral angle in radians.
        gamma: Ratio of lower-to-upper normal-plane arm speeds ``L_- / L_+``.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_deep: Number of dyadic refinement levels compressed into ``r_cb``.
        r_cb: Compressed buffered-shell inverse of shape ``(4*p_u, 4*p_u)`` in
            ``[C+, C-, B+, B-]`` ordering.
        k_2d_coarse: Coarse 2D wedge double-layer operator ``-2 * D_2d`` of
            shape ``(4*p_u, 4*p_u)`` for residual-corrected 3D splitting.
        a_lap: Outer-to-inner coupling block ``K_{CB, O}`` of shape
            ``(4*p_u, 2*p_u)`` used during downward shell unwinding.
        r_stack: Optional stack of intermediate compressed inverses of shape
            ``(n_levels + 1, 4*p_u, 4*p_u)`` for downward density unwinding.
        n_doubling_stars: Number of Redheffer star products used when
            ``use_doubling=True``.
    """

    theta_rad: float
    gamma: float
    p_u: int
    n_deep: int
    r_cb: np.ndarray
    k_2d_coarse: np.ndarray
    a_lap: np.ndarray
    r_stack: np.ndarray | None
    n_doubling_stars: int


def build_2d_wedge_rcip_block(
    theta_rad: float,
    gamma: float,
    p_u: int,
    n_deep: int,
    *,
    include_unwind: bool = True,
    use_doubling: bool = True,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> WedgeRCIPBlock:
    """Build a ``sinh``-integrated Redheffer-doubled or power-band 2D wedge block.

    Constructs the exact scale-invariant 2D Laplace double-layer RCIP operator
    for two straight arms meeting at interior angle ``theta_rad`` with
    arm-length ratio ``gamma = L_- / L_+``. Using batched ``sinh`` quadrature
    for opposite-arm near-vertex interactions eliminates Gauss-Legendre node
    aliasing poles so Chebyshev interpolation in ``theta`` converges
    geometrically to ``< 1e-11`` in 12 nodes. When ``basis="power_band"``,
    replaces the deep dyadic tail with the universal fixed-band-of-powers
    operator from :mod:`volumential.fmm.corner_power_band` without choosing
    ``n_deep`` or hardcoding wedge exponents.

    Parameters:
        theta_rad: Interior dihedral angle in radians (in ``(0, 2*pi)``).
        gamma: Positive arm-length ratio ``L_- / L_+``.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_deep: Number of dyadic refinement levels compressed (``>= 2``).
        include_unwind: If ``True``, also compute the ``n_deep`` intermediate
            compressed inverses ``r_stack`` for close-to-edge density
            reconstruction.
        use_doubling: If ``True``, compute ``r_cb`` via exact Redheffer binary
            squaring in :math:`O(\\log n_{\\mathrm{deep}})` star products.
        basis: ``"dyadic_rcip"`` (default) or ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` when
            ``basis="power_band"`` (default ``(0.5, 50.0)``).
        power_tol: Truncation tolerance for ``basis="power_band"`` (default
            ``1e-12``).
        power_outer_shells: Outer dyadic Gauss shells wrapped around the
            terminal power-band block (default ``2``).

    Returns:
        :class:`WedgeRCIPBlock` containing ``r_cb``, ``k_2d_coarse``, and
        optional unwinding operators.
    """
    if n_deep < 2:
        raise ValueError(f"n_deep must be >= 2, got {n_deep}")
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )

    half = 0.5 * float(theta_rad)
    ch = math.cos(half)
    sh = math.sin(half)
    cos_th = math.cos(float(theta_rad))
    sin_th = math.sin(float(theta_rad))
    nq = max(36, 3 * p_u + 12)

    def _opp_block(
        sa_t: float, sb_t: float, sa_s: float, sb_s: float, t_is_pos: bool
    ) -> np.ndarray:
        st, _ = gl_panel(p_u, sa_t, sb_t)
        ss, _ = gl_panel(p_u, sa_s, sb_s)
        ratio = (1.0 / gamma) if t_is_pos else gamma
        s_cl = np.clip(st * ratio * cos_th, sa_s, sb_s)
        d_perp = np.maximum(np.abs(st * ratio * sin_th), 1e-14 * (sb_s - sa_s))
        d_along = np.abs(st * ratio * cos_th - s_cl)
        delta = np.hypot(d_perp, d_along)
        sq, wq = sinh_quad_1d_batch(sa_s, sb_s, s_cl, delta, nq)
        l_mat = barycentric_lagrange_batch(ss, sq)
        if t_is_pos:
            dx = st[:, None] * ch - sq * (gamma * ch)
            dy = st[:, None] * sh + sq * (gamma * sh)
            dot = dx * (-sh) + dy * (-ch)
            sp = gamma
        else:
            dx = st[:, None] * (gamma * ch) - sq * ch
            dy = -st[:, None] * (gamma * sh) - sq * sh
            dot = dx * (-sh) + dy * ch
            sp = 1.0
        r2 = dx * dx + dy * dy
        kv = (dot / (2.0 * np.pi * r2)) * (wq * sp)
        return np.einsum("ij,ijk->ik", kv, l_mat)

    def _sh2d(sa_t: float, sb_t: float, sa_s: float, sb_s: float) -> np.ndarray:
        out = np.zeros((2 * p_u, 2 * p_u), dtype=float)
        out[:p_u, p_u:] = _opp_block(sa_t, sb_t, sa_s, sb_s, True)
        out[p_u:, :p_u] = _opp_block(sa_t, sb_t, sa_s, sb_s, False)
        return out

    d_cc = _sh2d(0.0, 0.25, 0.0, 0.25)
    d_cb = _sh2d(0.0, 0.25, 0.25, 0.5)
    d_bc = _sh2d(0.25, 0.5, 0.0, 0.25)
    d_bb = _sh2d(0.25, 0.5, 0.25, 0.5)
    n_sh = 2 * p_u
    k_2d_coarse = -2.0 * np.block([[d_cc, d_cb], [d_bc, d_bb]])
    m_base = np.eye(2 * n_sh, dtype=float) + k_2d_coarse
    r_base = np.linalg.inv(m_base)

    d_co = _sh2d(0.0, 0.25, 0.5, 1.0)
    d_bo = _sh2d(0.25, 0.5, 0.5, 1.0)
    d_oc = _sh2d(0.5, 1.0, 0.0, 0.25)
    d_ob = _sh2d(0.5, 1.0, 0.25, 0.5)
    d_oo = _sh2d(0.5, 1.0, 0.5, 1.0)

    a_lap = -2.0 * np.vstack([d_co, d_bo])
    b_lap = -2.0 * np.hstack([d_oc, d_ob])
    m_oo = np.eye(n_sh, dtype=float) - 2.0 * d_oo
    p2, pw2 = _build_2side_step_ops(p_u)
    n_levels = n_deep - 1

    r_stack: np.ndarray | None = None
    n_stars = 0
    if basis == "power_band":
        from volumential.fmm.corner_power_band import (
            CornerOptions,
            build_power_band_corner_operator,
        )

        blk_pb = build_power_band_corner_operator(
            float(theta_rad),
            CornerOptions(
                basis="power_band",
                band=power_band,
                power_tol=power_tol,
                kind="dirichlet",
                n_coarse=p_u,
                outer_shells=int(power_outer_shells),
            ),
            panel_ordering="rcip_3d",
            aspect_ratio=float(gamma),
        )
        r_cb = blk_pb.compressed_inverse
        if include_unwind:
            r_stack = np.broadcast_to(
                r_cb, (n_levels + 1, 2 * n_sh, 2 * n_sh)
            ).copy()
    elif include_unwind:
        r_stack_arr = np.empty((n_levels + 1, 2 * n_sh, 2 * n_sh), dtype=float)
        r_stack_arr[0] = r_base
        r_cur = r_base
        for m in range(1, n_levels + 1):
            r_cur, _ = schur_rcip_step(r_cur, a_lap, b_lap, m_oo, p2, pw2)
            r_stack_arr[m] = r_cur
        r_stack = r_stack_arr
        r_cb = r_stack_arr[-1]
    elif use_doubling:
        q_step = build_rcip_redheffer_step(a_lap, b_lap, m_oo, p2, pw2)
        q_pow = redheffer_power(q_step, n_levels)
        r_cb = redheffer_apply(q_pow, r_base)
        n_stars = int(n_levels.bit_length() - 1 + n_levels.bit_count() - 1)
    else:
        r_cur = r_base
        for _ in range(n_levels):
            r_cur, _ = schur_rcip_step(r_cur, a_lap, b_lap, m_oo, p2, pw2)
        r_cb = r_cur

    return WedgeRCIPBlock(
        theta_rad=float(theta_rad),
        gamma=float(gamma),
        p_u=p_u,
        n_deep=n_deep,
        r_cb=r_cb,
        k_2d_coarse=k_2d_coarse,
        a_lap=a_lap,
        r_stack=r_stack,
        n_doubling_stars=n_stars,
    )


@dataclass(frozen=True)
class ChebyshevWedgeRCIPTable:
    """Chebyshev interpolation table of deep 2D wedge RCIP operators.

    Supports both 1D Chebyshev interpolation in dihedral angle ``theta``
    (``m_gamma == 1``, e.g., equal-arm or symmetric cross-sections) and 2D
    tensor Chebyshev interpolation in ``(theta, log(gamma))`` (``m_gamma > 1``,
    for general tilted non-planar 3D ridges with unequal cap speeds).

    Parameters:
        theta_nodes: Chebyshev nodes in dihedral angle ``theta`` (radians),
            shape ``(m_theta,)``.
        log_gamma_nodes: Chebyshev nodes in ``log(gamma)``, shape ``(m_gamma,)``.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_deep: Number of compressed deep dyadic levels.
        r_grid: Sampled ``r_cb`` matrices of shape
            ``(m_theta, m_gamma, 4*p_u, 4*p_u)``.
        k2_grid: Sampled ``k_2d_coarse`` matrices, shape
            ``(m_theta, m_gamma, 4*p_u, 4*p_u)``.
        a_lap_grid: Sampled ``a_lap`` matrices, shape
            ``(m_theta, m_gamma, 4*p_u, 2*p_u)``.
        r_stack_grid: Optional sampled unwinding stacks, shape
            ``(m_theta, m_gamma, n_deep, 4*p_u, 4*p_u)``.
        setup_time_s: Wall-clock seconds spent building the table.
        n_doubling_stars_per_node: Redheffer star products per sample node.
    """

    theta_nodes: np.ndarray
    log_gamma_nodes: np.ndarray
    p_u: int
    n_deep: int
    r_grid: np.ndarray
    k2_grid: np.ndarray
    a_lap_grid: np.ndarray
    r_stack_grid: np.ndarray | None
    setup_time_s: float
    n_doubling_stars_per_node: int

    def _interp_weights(
        self,
        theta_rad: np.ndarray,
        gamma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute 1D barycentric weights in ``theta`` and ``log(gamma)``."""
        th_arr = np.atleast_1d(np.asarray(theta_rad, dtype=float))
        l_th = barycentric_lagrange_matrix(self.theta_nodes, th_arr)
        if len(self.log_gamma_nodes) == 1:
            l_g = np.ones((len(th_arr), 1), dtype=float)
        else:
            if gamma is None:
                lg_arr = np.zeros_like(th_arr)
            else:
                lg_arr = np.log(np.atleast_1d(np.asarray(gamma, dtype=float)))
            l_g = barycentric_lagrange_matrix(self.log_gamma_nodes, lg_arr)
        return l_th, l_g

    def interpolate(
        self,
        theta_rad: np.ndarray,
        gamma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate ``(r_cb, k_2d_coarse)`` to arbitrary ridge stations.

        Parameters:
            theta_rad: 1D array of interior dihedral angles in radians.
            gamma: Optional 1D array of cross-sectional arm-length ratios
                ``L_- / L_+`` (defaults to ``1.0`` when ``m_gamma == 1``).

        Returns:
            Tuple ``(r_phi, k2_phi)`` each of shape ``(n_stations, 4*p_u, 4*p_u)``.
        """
        l_th, l_g = self._interp_weights(theta_rad, gamma)
        if len(self.log_gamma_nodes) == 1:
            r_phi = np.einsum("ia,akl->ikl", l_th, self.r_grid[:, 0])
            k2_phi = np.einsum("ia,akl->ikl", l_th, self.k2_grid[:, 0])
            return r_phi, k2_phi
        r_tmp = np.einsum("ib,abkl->iakl", l_g, self.r_grid)
        r_phi = np.einsum("ia,iakl->ikl", l_th, r_tmp)
        k2_tmp = np.einsum("ib,abkl->iakl", l_g, self.k2_grid)
        k2_phi = np.einsum("ia,iakl->ikl", l_th, k2_tmp)
        return r_phi, k2_phi

    def interpolate_unwind(
        self,
        theta_rad: np.ndarray,
        gamma: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate downward unwinding operators ``(r_stack, a_lap)``.

        Parameters:
            theta_rad: 1D array of interior dihedral angles in radians.
            gamma: Optional 1D array of arm-length ratios.

        Returns:
            Tuple ``(r_stack_phi, a_lap_phi)`` of shapes
            ``(n_stations, n_deep, 4*p_u, 4*p_u)`` and
            ``(n_stations, 4*p_u, 2*p_u)``.
        """
        if self.r_stack_grid is None:
            raise ValueError(
                "ChebyshevWedgeRCIPTable was built with include_unwind=False"
            )
        l_th, l_g = self._interp_weights(theta_rad, gamma)
        if len(self.log_gamma_nodes) == 1:
            r_st = np.einsum("ia,amkl->imkl", l_th, self.r_stack_grid[:, 0])
            a_lp = np.einsum("ia,akl->ikl", l_th, self.a_lap_grid[:, 0])
            return r_st, a_lp
        r_tmp = np.einsum("ib,abmkl->iamkl", l_g, self.r_stack_grid)
        r_st = np.einsum("ia,iamkl->imkl", l_th, r_tmp)
        a_tmp = np.einsum("ib,abkl->iakl", l_g, self.a_lap_grid)
        a_lp = np.einsum("ia,iakl->ikl", l_th, a_tmp)
        return r_st, a_lp


def build_chebyshev_wedge_rcip_table(
    theta_min: float,
    theta_max: float,
    p_u: int,
    n_deep: int,
    *,
    m_theta: int = 12,
    gamma_min: float = 1.0,
    gamma_max: float = 1.0,
    m_gamma: int | None = None,
    include_unwind: bool = True,
    use_doubling: bool = True,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> ChebyshevWedgeRCIPTable:
    """Build a Chebyshev-in-``theta`` (or ``(theta, log(gamma))``) RCIP table.

    Samples Chebyshev nodes of the first kind across ``[theta_min, theta_max]``
    (zero periodicity or symmetry assumptions on the ridge curve) and, when
    ``gamma_max > gamma_min``, across ``[log(gamma_min), log(gamma_max)]``.

    Parameters:
        theta_min: Minimum dihedral angle in radians.
        theta_max: Maximum dihedral angle in radians.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_deep: Number of dyadic refinement levels compressed per sample.
        m_theta: Number of Chebyshev nodes in ``theta`` (default ``12``).
        gamma_min: Minimum arm-length ratio ``L_- / L_+`` (default ``1.0``).
        gamma_max: Maximum arm-length ratio ``L_- / L_+`` (default ``1.0``).
        m_gamma: Optional Chebyshev node count in ``log(gamma)`` (defaults to
            ``1`` when ``gamma_min == gamma_max``, else ``7``).
        include_unwind: If ``True``, store intermediate ``r_stack`` operators
            for downward density reconstruction.
        use_doubling: If ``True``, use Redheffer binary squaring when
            ``include_unwind=False``.
        basis: ``"dyadic_rcip"`` (default) or ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` for
            ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around the power-band tip.

    Returns:
        :class:`ChebyshevWedgeRCIPTable` ready for barycentric interpolation.
    """
    t0 = time.perf_counter()
    if m_theta < 2:
        raise ValueError(f"m_theta must be >= 2, got {m_theta}")
    has_gamma_var = gamma_max > gamma_min * (1.0 + 1e-12)
    mg = (7 if has_gamma_var else 1) if m_gamma is None else int(m_gamma)
    if mg < 1:
        raise ValueError(f"m_gamma must be >= 1, got {mg}")

    ct_th = np.cos(np.pi * (2 * np.arange(m_theta) + 1) / (2 * m_theta))
    theta_nodes = (
        0.5 * (theta_min + theta_max) + 0.5 * (theta_max - theta_min) * ct_th
    )

    lg_min = math.log(gamma_min)
    lg_max = math.log(gamma_max)
    if mg == 1:
        log_gamma_nodes = np.array([0.5 * (lg_min + lg_max)], dtype=float)
    else:
        ct_g = np.cos(np.pi * (2 * np.arange(mg) + 1) / (2 * mg))
        log_gamma_nodes = 0.5 * (lg_min + lg_max) + 0.5 * (lg_max - lg_min) * ct_g

    n_cb = 4 * p_u
    n_sh = 2 * p_u
    r_grid = np.empty((m_theta, mg, n_cb, n_cb), dtype=float)
    k2_grid = np.empty((m_theta, mg, n_cb, n_cb), dtype=float)
    a_lap_grid = np.empty((m_theta, mg, n_cb, n_sh), dtype=float)
    r_stack_grid: np.ndarray | None = (
        np.empty((m_theta, mg, n_deep, n_cb, n_cb), dtype=float)
        if include_unwind
        else None
    )
    n_stars = 0

    for it, th in enumerate(theta_nodes):
        for ig, lg in enumerate(log_gamma_nodes):
            blk = build_2d_wedge_rcip_block(
                float(th),
                math.exp(float(lg)),
                p_u,
                n_deep,
                include_unwind=include_unwind,
                use_doubling=use_doubling,
                basis=basis,
                power_band=power_band,
                power_tol=power_tol,
                power_outer_shells=power_outer_shells,
            )
            r_grid[it, ig] = blk.r_cb
            k2_grid[it, ig] = blk.k_2d_coarse
            a_lap_grid[it, ig] = blk.a_lap
            if r_stack_grid is not None and blk.r_stack is not None:
                r_stack_grid[it, ig] = blk.r_stack
            n_stars = blk.n_doubling_stars

    return ChebyshevWedgeRCIPTable(
        theta_nodes=theta_nodes,
        log_gamma_nodes=log_gamma_nodes,
        p_u=p_u,
        n_deep=n_deep,
        r_grid=r_grid,
        k2_grid=k2_grid,
        a_lap_grid=a_lap_grid,
        r_stack_grid=r_stack_grid,
        setup_time_s=time.perf_counter() - t0,
        n_doubling_stars_per_node=n_stars,
    )


def compute_ridge_equivalent_fine_matvecs(
    *,
    mode: str,
    n_phi: int,
    p_u: int,
    n_sub: int,
    gmres_iters: int,
    pde: str = "laplace",
    n_cap: int = 2,
    l_top: int = 6,
    m_theta: int = 12,
    m_gamma: int = 7,
    use_doubling: bool = True,
    include_unwind_setup: bool = False,
    uncompressed_gmres_iters: int | None = None,
) -> dict[str, float]:
    """Compute exact counted FLOPs in equivalent uncompressed fine-mesh matvecs.

    Defines the cost unit explicitly as **one dense matrix-vector product on
    the equivalent dyadically graded fine mesh** covering the entire curved
    ridge:

    .. math::

        N_{\\mathrm{fine}} = (n_{\\mathrm{sub}} + 1 + n_{\\mathrm{cap}})
        \\cdot 2 n_\\phi p_u, \\qquad
        \\mathrm{FLOPs}_{1\\,\\mathrm{fine\\,matvec}} = 2 c_{\\mathrm{arith}}
        N_{\\mathrm{fine}}^2,

    where :math:`c_{\\mathrm{arith}} = 1` for real-valued Laplace/Yukawa and
    :math:`c_{\\mathrm{arith}} = 4` for complex-valued Helmholtz.

    For ``mode="chebyshev_hybrid"``, explicitly counts:

    1. **Table setup FLOPs** (always real-valued 2D Laplace wedge arithmetic,
       even for Helmholtz!): opposite-arm ``sinh`` quadrature contractions,
       base ``(4 p_u) x (4 p_u)`` inversion, and either Redheffer binary
       doubling (``O(log n_deep)`` star products when
       ``use_doubling=True, include_unwind_setup=False``) or ``n_deep - 1``
       level-by-level Schur steps (when building the full unwinding stack)
       across all ``m_theta * m_gamma`` Chebyshev sample nodes.
    2. **Separable barycentric interpolation FLOPs** mapping the Chebyshev
       table onto all ``n_phi`` azimuthal stations (both ``R_deep`` and
       ``K_2d_coarse``).
    3. **Compressed GMRES matvec FLOPs** using a matrix-free block-diagonal
       right preconditioner ``LinearOperator`` on
       ``N_coarse = (2 + l_top + n_cap) * 2 * n_phi * p_u`` DOFs (each
       iteration applies ``n_phi`` block-diagonal ``(4 p_u) x (4 p_u)``
       real-valued ``R_deep`` blocks plus one ``N_coarse x N_coarse`` coarse
       matvec).

    For ``mode="exact_coupled"``, counts the exact coupled
    ``N_sh = 2 * n_phi * p_u`` Schur RCIP setup steps (matching the baseline
    coupled ridge solver) plus ``gmres_iters`` coarse matvecs on
    ``N_coarse = (2 + n_cap) * N_sh`` DOFs.

    Parameters:
        mode: ``"chebyshev_hybrid"`` or ``"exact_coupled"``.
        n_phi: Azimuthal station count along the ridge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Total across-edge dyadic refinement depth.
        gmres_iters: Measured GMRES iteration count on the compressed system.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        n_cap: Number of smooth outer cap panels (default ``2``).
        l_top: Number of outer true-3D graded panels kept in the coarse system
            for ``mode="chebyshev_hybrid"``.
        m_theta: Chebyshev nodes in ``theta`` (for ``"chebyshev_hybrid"``).
        m_gamma: Chebyshev nodes in ``log(gamma)`` (for ``"chebyshev_hybrid"``).
        use_doubling: Whether Redheffer binary doubling is used in setup.
        include_unwind_setup: If ``True``, count the full ``n_deep - 1``
            Schur unwinding stack build inside setup FLOPs.
        uncompressed_gmres_iters: Optional reference iteration count for
            uncompressed fine GMRES (defaults to ``28`` for Helmholtz, ``22``
            otherwise).

    Returns:
        Dictionary of exact DOF counts, FLOP breakdowns, and equivalent fine
        matvec ratios.
    """
    if mode not in {"chebyshev_hybrid", "exact_coupled"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    c_arith = 4.0 if pde == "helmholtz" else 1.0
    c_rc = 2.0 if pde == "helmholtz" else 1.0
    n_sh = 2 * n_phi * p_u
    n_fine = (n_sub + 1 + n_cap) * n_sh
    fine_matvec_flops = 2.0 * c_arith * float(n_fine) * float(n_fine)

    if mode == "exact_coupled":
        n_coarse = (2 + n_cap) * n_sh
        # Base (2*n_sh) inversion + (n_sub - 1) coupled schur_rcip_step calls
        # Each coupled schur_rcip_step (n_o=n_sh, n_cb=2*n_sh) does:
        # ra (8 n^3) + s (4 n^3) + lu (2/3 n^3) + rp (8 n^3) + rhs (4 n^3)
        # + lu_solve (4 n^3) + ra@x2 (8 n^3) + pw@... (4 n^3) ~ 40.67 n^3,
        # and base (2n) inv is (8/3)*(2n)^3 = 21.33 n^3.
        # Keep the same conservative Schur LU+apply baseline formula for exact
        # comparability while explicitly counting full dense matmuls.
        base_inv_flops = (8.0 / 3.0) * c_arith * float(2 * n_sh) ** 3
        step_flops = (28.0 + 2.0 / 3.0) * c_arith * float(n_sh) ** 3
        table_setup_flops = base_inv_flops + max(n_sub - 1, 0) * step_flops
        cheb_interp_flops = 0.0
        setup_flops_total = table_setup_flops
        solve_flops_dense = (
            float(gmres_iters) * 2.0 * c_arith * float(n_coarse) ** 2
        )
    else:
        n_coarse = (2 + l_top + n_cap) * n_sh
        n_deep = max(n_sub - l_top, 2)
        n_levels = n_deep - 1
        n_o1 = 2 * p_u
        n_cb1 = 4 * p_u
        nq = max(36, 3 * p_u + 12)
        m_tot = m_theta * m_gamma

        # Per sample node (all real-valued float64):
        # 1) 18 opposite-arm sinh blocks (kernel + barycentric contraction)
        quad_flops_1 = 18.0 * (2.0 * p_u * nq * p_u + 15.0 * p_u * nq)
        # 2) Base (4*p_u) matrix inversion
        base_inv_1 = (8.0 / 3.0) * float(n_cb1) ** 3
        if include_unwind_setup or not use_doubling:
            # n_levels Schur RCIP steps with n_o = 2*p_u, n_cb = 4*p_u
            schur_1 = (
                (2.0 / 3.0) * float(n_o1) ** 3
                + 2.0 * float(n_cb1) ** 2 * float(n_o1) * 3.0
                + 2.0 * float(n_o1) ** 2 * float(n_cb1) * 2.0
                + 2.0 * float(n_cb1) * float(n_o1) * float(n_cb1) * 2.0
            )
            rec_flops_1 = float(n_levels) * schur_1
        else:
            # Redheffer step build + O(log n_levels) binary-doubling stars + apply
            n_stars = int(n_levels.bit_length() - 1 + n_levels.bit_count() - 1)
            step_build_1 = (
                (2.0 / 3.0) * float(n_o1) ** 3
                + 2.0 * float(n_o1) ** 2 * float(n_o1 + n_cb1)
                + 2.0 * float(n_cb1) * float(n_o1) * float(n_o1 + n_cb1)
            )
            star_1 = (56.0 / 3.0) * float(n_cb1) ** 3
            apply_1 = (26.0 / 3.0) * float(n_cb1) ** 3
            rec_flops_1 = step_build_1 + float(n_stars) * star_1 + apply_1

        table_setup_flops = float(m_tot) * (quad_flops_1 + base_inv_1 + rec_flops_1)
        # Separable barycentric interpolation of R_deep and K_2d_coarse to n_phi
        if m_gamma == 1:
            interp_one = 2.0 * float(n_phi * m_theta * n_cb1 * n_cb1)
        else:
            interp_one = 2.0 * float(
                n_phi * m_theta * m_gamma * n_cb1 * n_cb1
                + n_phi * m_theta * n_cb1 * n_cb1
            )
        cheb_interp_flops = 2.0 * interp_one
        setup_flops_total = table_setup_flops + cheb_interp_flops

        # Matrix-free GMRES: block-diagonal R_deep (real) apply + dense coarse matvec
        r_apply_per_iter = 2.0 * c_rc * float(n_phi * n_cb1 * n_cb1)
        coarse_mv_per_iter = 2.0 * c_arith * float(n_coarse) ** 2
        solve_flops_dense = float(gmres_iters) * (
            coarse_mv_per_iter + r_apply_per_iter
        )

    total_flops = setup_flops_total + solve_flops_dense
    uncomp_ref = (
        float(uncompressed_gmres_iters)
        if uncompressed_gmres_iters is not None
        else (28.0 if pde == "helmholtz" else 22.0)
    )
    return {
        "n_coarse": float(n_coarse),
        "n_fine": float(n_fine),
        "compression_ratio": float(n_fine) / float(n_coarse),
        "arithmetic_factor": c_arith,
        "fine_graded_matvec_flops": fine_matvec_flops,
        "table_setup_flops": table_setup_flops,
        "cheb_interp_flops": cheb_interp_flops,
        "setup_flops_total": setup_flops_total,
        "solve_flops_dense": solve_flops_dense,
        "total_flops_including_setup": total_flops,
        "setup_equiv_fine_matvecs": setup_flops_total / fine_matvec_flops,
        "solve_equiv_fine_matvecs": solve_flops_dense / fine_matvec_flops,
        "total_cost_in_equiv_fine_matvecs": total_flops / fine_matvec_flops,
        "uncompressed_fine_solve_equiv_matvecs": uncomp_ref,
    }


def _assemble_ridge_shell_block_fast(
    surf: VariableDihedralRidge3D,
    ua_t: float,
    ub_t: float,
    ua_s: float,
    ub_s: float,
    p_u: int,
    n_phi: int,
    phi_nodes: np.ndarray,
    pde: str,
    param: float,
    *,
    same: bool = False,
    adj: bool = False,
) -> np.ndarray:
    """Assemble a 2-cap ridge shell block with a fast smooth well-separated path."""
    u_t, _ = gl_panel(p_u, ua_t, ub_t)
    if not same and not adj:
        sy = surf.radius * math.hypot(1.0, surf.slope_mean)
        du_s = ub_s - ua_s
        dist_u = min(abs(ua_t - ub_s), abs(ub_t - ua_s))
        d_phys = dist_u * sy
        dphi_grid = 2.0 * math.pi / n_phi
        r_eff = max(
            surf.radius * (1.0 - 0.5 * (ua_s + ub_s)), 0.05 * surf.radius
        )
        if d_phys >= 2.0 * sy * du_s and d_phys >= 3.0 * r_eff * dphi_grid:
            u_s, w_s = gl_panel(p_u, ua_s, ub_s)
            pp_t, uu_t = np.meshgrid(phi_nodes, u_t, indexing="ij")
            pp_s, uu_s = np.meshgrid(phi_nodes, u_s, indexing="ij")
            w_2d = (2.0 * math.pi / n_phi) * w_s[None, :]
            pos_t_list = [
                surf.eval_surface(cap, pp_t, uu_t)[0].reshape(-1, 3)
                for cap in (+1, -1)
            ]
            src_list = [surf.eval_surface(cap, pp_s, uu_s) for cap in (+1, -1)]
            blocks: list[list[np.ndarray]] = []
            for pt in pos_t_list:
                row_blocks: list[np.ndarray] = []
                for ps, ns, js_arr in src_list:
                    wt = (js_arr * w_2d).reshape(-1)
                    kv = dlp_kernel_3d_split(
                        pt[:, None, :],
                        ps.reshape(-1, 3)[None, :, :],
                        ns.reshape(-1, 3)[None, :, :],
                        1.0,
                        pde,
                        param,
                        "full",
                    )
                    row_blocks.append(kv * wt[None, :])
                blocks.append(row_blocks)
            return np.block(blocks)

    bpp = _assemble_ridge_panel_batched(
        surf, +1, u_t, +1, ua_s, ub_s, p_u, n_phi, pde, param, same=same, adj=adj
    )
    bpm = _assemble_ridge_panel_batched(
        surf,
        +1,
        u_t,
        -1,
        ua_s,
        ub_s,
        p_u,
        n_phi,
        pde,
        param,
        same=False,
        adj=(same or adj),
    )
    bmp = _assemble_ridge_panel_batched(
        surf,
        -1,
        u_t,
        +1,
        ua_s,
        ub_s,
        p_u,
        n_phi,
        pde,
        param,
        same=False,
        adj=(same or adj),
    )
    bmm = _assemble_ridge_panel_batched(
        surf, -1, u_t, -1, ua_s, ub_s, p_u, n_phi, pde, param, same=same, adj=adj
    )
    return np.block([[bpp, bpm], [bmp, bmm]])


def _eval_ridge_shells_close_batch(
    surf: VariableDihedralRidge3D,
    fine_shells_batch: Sequence[tuple[float, float, np.ndarray]],
    n_phi: int,
    p_u: int,
    targets: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate 3D ridge double-layer potentials for batched densities at once.

    Computes the projected 2D Newton closest-point search, ``sinh`` quadrature,
    and 3D kernel evaluation once per target-shell pair and contracts against
    all ``n_rhs`` density vectors simultaneously.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` surface geometry.
        fine_shells_batch: Sequence of ``(ua, ub, sig_batch)`` where
            ``sig_batch`` has shape ``(n_rhs, 2 * n_phi * p_u)``.
        n_phi: Azimuthal station count.
        p_u: Across-edge Gauss-Legendre order per panel.
        targets: Target coordinates of shape ``(n_targets, 3)``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: PDE parameter.

    Returns:
        Array of shape ``(n_rhs, n_targets)`` containing evaluated potentials.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pts = np.atleast_2d(np.asarray(targets, dtype=float))
    n_rhs = int(fine_shells_batch[0][2].shape[0])
    vals = np.zeros((n_rhs, len(pts)), dtype=dtype)
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    dphi_grid = 2.0 * math.pi / n_phi
    sy = surf.radius * math.hypot(1.0, surf.slope_mean)
    phi_inits = np.arctan2(pts[:, 1], pts[:, 0])

    for ua, ub, sig_batch in fine_shells_batch:
        sig2 = sig_batch.reshape(n_rhs, 2, n_phi, p_u)
        un, wn = gl_panel(p_u, ua, ub)
        du = ub - ua
        u_cand = np.concatenate([[ua], un, [ub]])
        pp_grid, uu_grid = np.meshgrid(phi_nodes, un, indexing="ij")
        w_grid = dphi_grid * wn[None, :]
        r_eff = max(surf.radius * (1.0 - 0.5 * (ua + ub)), 0.05 * surf.radius)
        far_thresh = max(3.5 * sy * du, 3.0 * r_eff * dphi_grid)

        for ic, cap in enumerate((+1, -1)):
            pos_g, nrm_g, jac_g = surf.eval_surface(cap, pp_grid, uu_grid)
            pos_flat = pos_g.reshape(-1, 3)
            nrm_flat = nrm_g.reshape(-1, 3)
            wj_flat = (jac_g * w_grid).reshape(-1)
            sig_ic = sig2[:, ic, :, :]  # (n_rhs, n_phi, p_u)
            wsig_mat = sig_ic.reshape(n_rhs, -1) * wj_flat[None, :]

            for it, x_tgt in enumerate(pts):
                d_grid_min = float(
                    np.min(np.linalg.norm(pos_flat - x_tgt[None, :], axis=-1))
                )
                if d_grid_min > far_thresh:
                    kv = dlp_kernel_3d_split(
                        x_tgt[None, :], pos_flat, nrm_flat, 1.0, pde, param, "full"
                    )
                    vals[:, it] += wsig_mat @ kv
                    continue

                phi_t_init = float(phi_inits[it])
                p_cand, _, _ = surf.eval_surface(
                    cap, np.full_like(u_cand, phi_t_init), u_cand
                )
                cand_dists = np.linalg.norm(p_cand - x_tgt[None, :], axis=-1)
                idx_c = int(np.argmin(cand_dists))
                u_cl = float(u_cand[idx_c])
                min_d = float(cand_dists[idx_c])
                phi_cl = phi_t_init
                eps_p = 1e-6

                if min_d < 2.5 * sy * du:
                    eps_u = 1e-6 * du
                    for _ in range(10):
                        p0, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl]), np.array([u_cl])
                        )
                        pp1, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl + eps_p]), np.array([u_cl])
                        )
                        pp0, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl - eps_p]), np.array([u_cl])
                        )
                        u_p = min(ub, u_cl + eps_u)
                        u_m = max(ua, u_cl - eps_u)
                        pu1, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl]), np.array([u_p])
                        )
                        pu0, _, _ = surf.eval_surface(
                            cap, np.array([phi_cl]), np.array([u_m])
                        )
                        jp = (pp1[0] - pp0[0]) / (2.0 * eps_p)
                        ju = (pu1[0] - pu0[0]) / max(u_p - u_m, 1e-30)
                        rv = x_tgt - p0[0]
                        g11 = float(np.dot(jp, jp)) + 1e-18
                        g12 = float(np.dot(jp, ju))
                        g22 = float(np.dot(ju, ju)) + 1e-18
                        b1 = float(np.dot(jp, rv))
                        b2 = float(np.dot(ju, rv))
                        det = max(g11 * g22 - g12 * g12, 1e-30)
                        dp_s = (g22 * b1 - g12 * b2) / det
                        du_s = (-g12 * b1 + g11 * b2) / det
                        phi_cl += float(np.clip(dp_s, -0.2, 0.2))
                        u_cl = float(np.clip(u_cl + du_s, ua, ub))
                        if abs(dp_s) < 1e-13 and abs(du_s) < 1e-13 * du:
                            break
                    p_cl, _, _ = surf.eval_surface(
                        cap, np.array([phi_cl]), np.array([u_cl])
                    )
                    min_d = float(np.linalg.norm(x_tgt - p_cl[0]))

                sp = max(surf.radius * (1.0 - u_cl), 0.05 * surf.radius)
                delta_phi = min(0.5 * math.pi, max(min_d / sp, 1e-13))
                nq_phi = (
                    max(160, 5 * n_phi)
                    if delta_phi < 1e-6
                    else (
                        max(128, 4 * n_phi)
                        if delta_phi < 1e-4
                        else max(72, 2 * n_phi + 16)
                    )
                )
                dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, nq_phi)
                phi_q_1d = phi_cl + dphi
                l_phi = trigonometric_interp_matrix(n_phi, phi_q_1d)
                if min_d < 2.0 * sy * du:
                    nq_u = (
                        48
                        if min_d < 1e-3 * sy * du
                        else (40 if min_d < 0.2 * sy * du else 28)
                    )
                    uq, wuq = sinh_quad_1d(
                        ua, ub, u_cl, max(min_d / sy, 1e-13 * du), nq_u
                    )
                    l_u = barycentric_lagrange_matrix(un, uq)
                else:
                    uq, wuq = un, wn
                    l_u = None
                pp, uu = np.meshgrid(phi_q_1d, uq, indexing="ij")
                pos_s, nrm_s, jac_s = surf.eval_surface(cap, pp, uu)
                kv_w = (
                    dlp_kernel_3d_split(
                        x_tgt[None, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                    )
                    * jac_s
                    * wphi[:, None]
                    * wuq[None, :]
                )
                # Contract onto (n_phi, p_u) panel weights once for all RHS
                panel_w = (
                    (l_phi.T @ kv_w @ l_u)
                    if l_u is not None
                    else (l_phi.T @ kv_w)
                )
                vals[:, it] += np.einsum("rjk,jk->r", sig_ic, panel_w)
    return vals


@dataclass(frozen=True)
class RidgeChebyshevRCIPOperator:
    """Pre-assembled hybrid Chebyshev-in-``theta`` 3D curved-ridge RCIP operator.

    Encapsulates the compressed coarse operator, block-diagonal deep RCIP
    preconditioner, and unwinding operators so multiple exterior sources or
    boundary data vectors can be solved without repeating setup.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` surface geometry.
        pde: PDE name (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        param: PDE parameter.
        n_phi: Number of uniform periodic azimuthal stations.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Total across-edge dyadic refinement depth.
        l_top: Number of outer true-3D graded levels kept explicitly in GMRES.
        u_edge: Outer boundary of the dyadically graded edge strip.
        caps_u: Outer smooth cap panel intervals.
        all_panels: Ordered list of coarse panels (2 deep + ``l_top`` + caps).
        k_circ: Coarse residual-corrected 3D operator of shape
            ``(n_coarse, n_coarse)``.
        r_phi: Block-diagonal deep RCIP matrices per station of shape
            ``(n_phi, 4*p_u, 4*p_u)``.
        r_stack_phi: Optional unwinding stack per station of shape
            ``(n_phi, n_deep, 4*p_u, 4*p_u)``.
        a_lap_phi: Optional unwinding coupling per station of shape
            ``(n_phi, 4*p_u, 2*p_u)``.
        m_theta: Chebyshev nodes in ``theta``.
        m_gamma: Chebyshev nodes in ``log(gamma)``.
        setup_time_s: Total wall-clock setup seconds.
        table_setup_time_s: Wall-clock seconds for the Chebyshev table build.
    """

    surf: VariableDihedralRidge3D
    pde: str
    param: float
    n_phi: int
    p_u: int
    n_sub: int
    l_top: int
    u_edge: float
    caps_u: tuple[tuple[float, float], ...]
    all_panels: tuple[tuple[float, float], ...]
    k_circ: np.ndarray
    r_phi: np.ndarray
    r_stack_phi: np.ndarray | None
    a_lap_phi: np.ndarray | None
    m_theta: int
    m_gamma: int
    setup_time_s: float
    table_setup_time_s: float

    def apply_r_deep(self, x_deep: np.ndarray) -> np.ndarray:
        """Apply block-diagonal deep RCIP ``R_deep`` to coarse deep DOFs.

        Parameters:
            x_deep: 1D vector of length ``4 * n_phi * p_u``.

        Returns:
            Transformed 1D vector of length ``4 * n_phi * p_u``.
        """
        n_phi = self.n_phi
        p_u = self.p_u
        arr = x_deep.reshape(2, 2, n_phi, p_u)
        # Reorder to (n_phi, 4*p_u) = [C+, C-, B+, B-]
        st = np.empty((n_phi, 4 * p_u), dtype=x_deep.dtype)
        st[:, :p_u] = arr[0, 0]
        st[:, p_u : 2 * p_u] = arr[0, 1]
        st[:, 2 * p_u : 3 * p_u] = arr[1, 0]
        st[:, 3 * p_u :] = arr[1, 1]
        out_st = np.einsum("ikl,il->ik", self.r_phi, st)
        out = np.empty_like(arr)
        out[0, 0] = out_st[:, :p_u]
        out[0, 1] = out_st[:, p_u : 2 * p_u]
        out[1, 0] = out_st[:, 2 * p_u : 3 * p_u]
        out[1, 1] = out_st[:, 3 * p_u :]
        return out.reshape(-1)

    def solve_for_sources(
        self,
        x_sources: Sequence[np.ndarray],
        *,
        near_edge_distance: float = 1e-5,
        rtol: float = 1e-13,
        extra_targets: np.ndarray | None = None,
    ) -> list[RecursiveRCIP3DEdgeResult]:
        """Solve the Dirichlet BVP for multiple point sources sharing close eval.

        Reuses the assembled operator for all GMRES solves and evaluates the
        projected-Newton / ``sinh`` close-evaluation quadrature once across all
        sources simultaneously.

        Parameters:
            x_sources: Sequence of exterior 3D point-source coordinates.
            near_edge_distance: Inward distance from the ridge for the default
                near-edge target.
            rtol: GMRES relative tolerance.
            extra_targets: Optional ``(m, 3)`` array of additional interior
                targets.

        Returns:
            List of :class:`RecursiveRCIP3DEdgeResult`, one per source.
        """
        dtype = np.complex128 if self.pde == "helmholtz" else np.float64
        n_phi = self.n_phi
        p_u = self.p_u
        n_sh = 2 * n_phi * p_u
        n_coarse = len(self.all_panels) * n_sh
        phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
        n_rhs = len(x_sources)
        if n_rhs == 0:
            return []

        panel_coords: list[np.ndarray] = []
        for ua, ub in self.all_panels:
            un, _ = gl_panel(p_u, ua, ub)
            pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
            p_pos, _, _ = self.surf.eval_surface(+1, pp, uu)
            p_neg, _, _ = self.surf.eval_surface(-1, pp, uu)
            panel_coords.append(
                np.vstack([p_pos.reshape(-1, 3), p_neg.reshape(-1, 3)])
            )
        all_coords = np.vstack(panel_coords)

        def _matvec(v: np.ndarray) -> np.ndarray:
            w = v.copy()
            w[: 2 * n_sh] = self.apply_r_deep(v[: 2 * n_sh])
            return v + self.k_circ @ w

        linop_cls: Any = LinearOperator
        linop = linop_cls(
            (n_coarse, n_coarse), matvec=_matvec, dtype=dtype
        )

        sols = np.empty((n_rhs, n_coarse), dtype=dtype)
        iter_counts: list[int] = []
        solve_times: list[float] = []
        for ir, x_src in enumerate(x_sources):
            x_s = np.asarray(x_src, dtype=float)
            rhs = -2.0 * free_space_green_3d(all_coords, x_s, self.pde, self.param)
            t1 = time.perf_counter()
            iters = [0]

            def _cb(_: float, _it: list[int] = iters) -> None:
                _it[0] += 1

            sol, info = gmres(
                linop,
                rhs,
                rtol=rtol,
                atol=0.0,
                restart=min(100, n_coarse),
                callback=_cb,
                callback_type="pr_norm",
            )
            if info != 0:
                raise RuntimeError(
                    f"3D Chebyshev-hybrid ridge GMRES failed (info={info})"
                )
            sols[ir] = sol
            iter_counts.append(iters[0])
            solve_times.append(time.perf_counter() - t1)

        # Downward deep-shell unwinding for all RHS simultaneously
        fine_shells_batch: list[tuple[float, float, np.ndarray]] = []
        h_split = self.u_edge * (2.0 ** (-self.l_top))
        if self.r_stack_phi is not None and self.a_lap_phi is not None:
            p2, _ = _build_2side_step_ops(p_u)
            n_levels = self.r_stack_phi.shape[1] - 1
            arr = sols[:, : 2 * n_sh].reshape(n_rhs, 2, 2, n_phi, p_u)
            tilde_st = np.empty((n_rhs, n_phi, 4 * p_u), dtype=dtype)
            tilde_st[:, :, :p_u] = arr[:, 0, 0]
            tilde_st[:, :, p_u : 2 * p_u] = arr[:, 0, 1]
            tilde_st[:, :, 2 * p_u : 3 * p_u] = arr[:, 1, 0]
            tilde_st[:, :, 3 * p_u :] = arr[:, 1, 1]

            rad = 0.25 * h_split
            for step_i in range(n_levels):
                m_rem = n_levels - step_i
                sig_o_st = np.einsum(
                    "ikl,ril->rik",
                    self.r_stack_phi[:, m_rem, 2 * p_u :, :],
                    tilde_st,
                )
                sig_o_2pu = np.empty((n_rhs, 2, n_phi, p_u), dtype=dtype)
                sig_o_2pu[:, 0] = sig_o_st[:, :, :p_u]
                sig_o_2pu[:, 1] = sig_o_st[:, :, p_u:]
                fine_shells_batch.append(
                    (2.0 * rad, 4.0 * rad, sig_o_2pu.reshape(n_rhs, -1))
                )
                tilde_st = np.einsum(
                    "kl,ril->rik", p2, tilde_st[:, :, : 2 * p_u]
                ) - np.einsum("ikl,ril->rik", self.a_lap_phi, sig_o_st)
                rad *= 0.5
            sig_base_st = np.einsum(
                "ikl,ril->rik", self.r_stack_phi[:, 0, :, :], tilde_st
            )
            for idx_b, (ua_b, ub_b) in enumerate(
                [(2.0 * rad, 4.0 * rad), (0.0, 2.0 * rad)]
            ):
                sig_b = np.empty((n_rhs, 2, n_phi, p_u), dtype=dtype)
                off = 2 * p_u if idx_b == 0 else 0
                sig_b[:, 0] = sig_base_st[:, :, off : off + p_u]
                sig_b[:, 1] = sig_base_st[:, :, off + p_u : off + 2 * p_u]
                fine_shells_batch.append(
                    (ua_b, ub_b, sig_b.reshape(n_rhs, -1))
                )
        else:
            sig_deep = np.vstack(
                [self.apply_r_deep(sols[ir, : 2 * n_sh]) for ir in range(n_rhs)]
            )
            fine_shells_batch.append((0.0, 0.5 * h_split, sig_deep[:, :n_sh]))
            fine_shells_batch.append((0.5 * h_split, h_split, sig_deep[:, n_sh:]))

        for ipan, (ua, ub) in enumerate(self.all_panels[2:]):
            sl = slice((2 + ipan) * n_sh, (3 + ipan) * n_sh)
            fine_shells_batch.append((ua, ub, sols[:, sl]))

        x_int = np.array([0.10, -0.05, 0.02], dtype=float)
        phi0 = 0.7
        p_edge, _, _ = self.surf.eval_surface(
            +1, np.array([phi0]), np.array([0.0])
        )
        inward = np.array([-math.cos(phi0), -math.sin(phi0), 0.0], dtype=float)
        x_near = p_edge[0] + near_edge_distance * inward

        all_tgts = [x_int, x_near]
        if extra_targets is not None:
            et_arr = np.atleast_2d(np.asarray(extra_targets, dtype=float))
            all_tgts.extend(list(et_arr))
        tgt_arr = np.vstack(all_tgts)
        u_vals = _eval_ridge_shells_close_batch(
            self.surf,
            fine_shells_batch,
            n_phi,
            p_u,
            tgt_arr,
            self.pde,
            self.param,
        )

        out_results: list[RecursiveRCIP3DEdgeResult] = []
        for ir, x_src in enumerate(x_sources):
            x_s = np.asarray(x_src, dtype=float)
            u_ex = free_space_green_3d(
                tgt_arr, x_s, pde=self.pde, param=self.param
            )
            rel_errs = np.abs(u_vals[ir] - u_ex) / np.abs(u_ex)
            cost = compute_ridge_equivalent_fine_matvecs(
                mode="chebyshev_hybrid",
                n_phi=n_phi,
                p_u=p_u,
                n_sub=self.n_sub,
                gmres_iters=iter_counts[ir],
                pde=self.pde,
                n_cap=len(self.caps_u),
                l_top=self.l_top,
                m_theta=self.m_theta,
                m_gamma=self.m_gamma,
                use_doubling=True,
                include_unwind_setup=False,
            )
            comp_ratio = cost["compression_ratio"]
            out_results.append(
                RecursiveRCIP3DEdgeResult(
                    geometry=self.surf.name,
                    pde=self.pde,
                    param=float(self.param),
                    n_coarse=int(cost["n_coarse"]),
                    n_fine=int(cost["n_fine"]),
                    compression_ratio=comp_ratio,
                    flops_reduction=comp_ratio * comp_ratio,
                    gmres_iters=iter_counts[ir],
                    setup_time_s=self.setup_time_s,
                    solve_time_s=solve_times[ir],
                    err_interior=float(rel_errs[0]),
                    err_near_edge=float(rel_errs[1]),
                    near_edge_distance=float(near_edge_distance),
                    extra_target_errors=tuple(float(e) for e in rel_errs[2:]),
                    l_top=self.l_top,
                    chebyshev_nodes=(self.m_theta, self.m_gamma),
                    setup_equiv_fine_matvecs=float(
                        cost["setup_equiv_fine_matvecs"]
                    ),
                    solve_equiv_fine_matvecs=float(
                        cost["solve_equiv_fine_matvecs"]
                    ),
                    total_cost_in_equiv_fine_matvecs=float(
                        cost["total_cost_in_equiv_fine_matvecs"]
                    ),
                )
            )
        return out_results

    def solve_for_source(
        self,
        x_src: np.ndarray,
        *,
        near_edge_distance: float = 1e-5,
        rtol: float = 1e-13,
        extra_targets: np.ndarray | None = None,
    ) -> RecursiveRCIP3DEdgeResult:
        """Solve the Dirichlet BVP for a point source and evaluate potentials.

        Parameters:
            x_src: Exterior 3D point-source coordinate.
            near_edge_distance: Inward distance from the ridge for the default
                near-edge target.
            rtol: GMRES relative tolerance.
            extra_targets: Optional ``(m, 3)`` array of additional interior
                targets.

        Returns:
            :class:`RecursiveRCIP3DEdgeResult` with accuracy and explicit cost
            metrics.
        """
        return self.solve_for_sources(
            [x_src],
            near_edge_distance=near_edge_distance,
            rtol=rtol,
            extra_targets=extra_targets,
        )[0]


def build_3d_ridge_chebyshev_rcip_operator(
    surf: VariableDihedralRidge3D,
    pde: str = "laplace",
    param: float = 0.0,
    *,
    n_phi: int = 32,
    p_u: int = 10,
    n_sub: int = 24,
    l_top: int = 6,
    m_theta: int = 12,
    m_gamma: int | None = None,
    residual_correction: bool = True,
    include_unwind: bool = True,
    cheb_table: ChebyshevWedgeRCIPTable | None = None,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> RidgeChebyshevRCIPOperator:
    """Assemble the hybrid top-``l_top`` + deep Chebyshev-in-``theta`` operator.

    Keeps the top ``l_top`` true-3D curved graded panels explicitly in the
    coarse system (preserving exact 3D curvature and azimuthal coupling) while
    compressing the remaining ``n_sub - l_top`` deep dyadic shells via
    Chebyshev barycentric interpolation of Redheffer-doubled or power-band 2D
    normal-plane wedge RCIP blocks.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` surface geometry.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        n_phi: Number of uniform periodic azimuthal stations along the ridge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Total across-edge dyadic refinement depth (must satisfy
            ``n_sub - l_top >= 2``).
        l_top: Number of outer true-3D graded panels kept in the coarse system
            (default ``6``; set ``0`` for full-depth interpolation comparison).
        m_theta: Chebyshev nodes in dihedral angle ``theta`` (default ``12``).
        m_gamma: Optional Chebyshev nodes in ``log(gamma)`` (defaults to ``7``
            when arm-length ratio varies, else ``1``).
        residual_correction: If ``True`` (default), subtract ``K_2d_coarse``
            from the deep 3D coarse block so the smooth 3D remainder is
            retained in ``K_circ``.
        include_unwind: If ``True``, prepare downward unwinding stacks for
            high-order close evaluation down to :math:`10^{-8} h`.
        cheb_table: Optional precomputed :class:`ChebyshevWedgeRCIPTable` to
            reuse across PDEs or solves at identical ``(p_u, n_deep)``.
        basis: Transverse wedge basis: ``"dyadic_rcip"`` (default) or
            ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` for
            ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around the power-band tip.

    Returns:
        :class:`RidgeChebyshevRCIPOperator` ready for single- or multi-source
        GMRES solves.
    """
    if n_sub - l_top < 2:
        raise ValueError(
            f"n_sub - l_top must be >= 2, got n_sub={n_sub}, l_top={l_top}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    t0 = time.perf_counter()
    u_edge = 0.5
    caps_u = ((0.5, 0.75), (0.75, 1.0))
    h_split = u_edge * (2.0 ** (-l_top))
    n_deep = n_sub - l_top

    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
    th_rad, gammas = ridge_local_cross_section_params(surf, phi_nodes)

    if cheb_table is None:
        table = build_chebyshev_wedge_rcip_table(
            float(np.min(th_rad)),
            float(np.max(th_rad)),
            p_u,
            n_deep,
            m_theta=m_theta,
            gamma_min=float(np.min(gammas)),
            gamma_max=float(np.max(gammas)),
            m_gamma=m_gamma,
            include_unwind=include_unwind,
            use_doubling=True,
            basis=basis,
            power_band=power_band,
            power_tol=power_tol,
            power_outer_shells=power_outer_shells,
        )
    else:
        table = cheb_table

    r_phi, k2_phi = table.interpolate(th_rad, gammas)
    r_stack_phi: np.ndarray | None = None
    a_lap_phi: np.ndarray | None = None
    if include_unwind and table.r_stack_grid is not None:
        r_stack_phi, a_lap_phi = table.interpolate_unwind(th_rad, gammas)

    outer_panels: list[tuple[float, float]] = []
    r_cur = h_split
    for _ in range(l_top):
        outer_panels.append((r_cur, 2.0 * r_cur))
        r_cur *= 2.0
    outer_panels.extend(caps_u)
    all_panels = (
        (0.0, 0.5 * h_split),
        (0.5 * h_split, h_split),
        *outer_panels,
    )
    n_pan = len(all_panels)
    n_sh = 2 * n_phi * p_u

    k_circ = np.zeros((n_pan * n_sh, n_pan * n_sh), dtype=dtype)
    for i, (ua_t, ub_t) in enumerate(all_panels):
        for j, (ua_s, ub_s) in enumerate(all_panels):
            if not residual_correction and i < 2 and j < 2:
                continue
            k_circ[i * n_sh : (i + 1) * n_sh, j * n_sh : (j + 1) * n_sh] = (
                -2.0
                * _assemble_ridge_shell_block_fast(
                    surf,
                    ua_t,
                    ub_t,
                    ua_s,
                    ub_s,
                    p_u,
                    n_phi,
                    phi_nodes,
                    pde,
                    param,
                    same=(i == j),
                    adj=(abs(i - j) == 1),
                )
            )

    if residual_correction:
        for ip in range(n_phi):
            idx = np.concatenate(
                [
                    ip * p_u + np.arange(p_u),
                    n_phi * p_u + ip * p_u + np.arange(p_u),
                    n_sh + ip * p_u + np.arange(p_u),
                    n_sh + n_phi * p_u + ip * p_u + np.arange(p_u),
                ]
            )
            k_circ[np.ix_(idx, idx)] -= k2_phi[ip]

    return RidgeChebyshevRCIPOperator(
        surf=surf,
        pde=pde,
        param=float(param),
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        l_top=l_top,
        u_edge=u_edge,
        caps_u=caps_u,
        all_panels=all_panels,
        k_circ=k_circ,
        r_phi=r_phi,
        r_stack_phi=r_stack_phi,
        a_lap_phi=a_lap_phi,
        m_theta=len(table.theta_nodes),
        m_gamma=len(table.log_gamma_nodes),
        setup_time_s=time.perf_counter() - t0,
        table_setup_time_s=table.setup_time_s,
    )


def solve_3d_ridge_chebyshev_rcip(
    surf: VariableDihedralRidge3D,
    pde: str = "laplace",
    param: float = 0.0,
    *,
    n_phi: int = 32,
    p_u: int = 10,
    n_sub: int = 24,
    l_top: int = 6,
    m_theta: int = 12,
    m_gamma: int | None = None,
    residual_correction: bool = True,
    near_edge_distance: float = 1e-5,
    exterior_source: np.ndarray | None = None,
    rtol: float = 1e-13,
    extra_targets: np.ndarray | None = None,
    cheb_table: ChebyshevWedgeRCIPTable | None = None,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int = 2,
) -> RecursiveRCIP3DEdgeResult:
    """Solve the variable-dihedral curved ridge via hybrid Chebyshev RCIP.

    Combines ``l_top`` explicit outer true-3D curved levels with deep
    Chebyshev-interpolated 2D normal-plane wedge RCIP compression and
    high-order downward-unwound close evaluation down to :math:`10^{-8} h`.

    Parameters:
        surf: :class:`VariableDihedralRidge3D` surface geometry.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        n_phi: Azimuthal station count along the curved ridge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Total across-edge dyadic refinement depth (``n_sub - l_top >= 2``).
        l_top: Number of outer true-3D curved levels kept explicitly in GMRES
            (default ``6``).
        m_theta: Number of Chebyshev nodes in dihedral angle ``theta``.
        m_gamma: Optional Chebyshev nodes in ``log(gamma)``.
        residual_correction: Whether to subtract ``K_2d_coarse`` from the deep
            3D block (default ``True``).
        near_edge_distance: Physical inward distance from the ridge for close
            evaluation (default ``1e-5``).
        exterior_source: Optional 3D exterior point-source coordinate.
        rtol: GMRES relative tolerance.
        extra_targets: Optional ``(m, 3)`` array of additional interior targets.
        cheb_table: Optional precomputed :class:`ChebyshevWedgeRCIPTable`.
        basis: Transverse wedge basis: ``"dyadic_rcip"`` (default) or
            ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` for
            ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around the power-band tip.

    Returns:
        :class:`RecursiveRCIP3DEdgeResult` with accuracy and explicit
        equivalent-fine-matvec cost breakdown.
    """
    x_src = (
        np.array([1.25, -0.75, 0.95], dtype=float)
        if exterior_source is None
        else np.asarray(exterior_source, dtype=float)
    )
    op = build_3d_ridge_chebyshev_rcip_operator(
        surf,
        pde=pde,
        param=param,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        l_top=l_top,
        m_theta=m_theta,
        m_gamma=m_gamma,
        residual_correction=residual_correction,
        include_unwind=True,
        cheb_table=cheb_table,
        basis=basis,
        power_band=power_band,
        power_tol=power_tol,
        power_outer_shells=power_outer_shells,
    )
    return op.solve_for_source(
        x_src,
        near_edge_distance=near_edge_distance,
        rtol=rtol,
        extra_targets=extra_targets,
    )


def solve_3d_curved_edge_recursive_rcip(
    geometry: SphericalLens3D | VariableDihedralRidge3D,
    pde: str = "laplace",
    param: float = 0.0,
    n_phi: int = 28,
    p_u: int = 10,
    n_sub: int = 16,
    near_edge_distance: float = 1e-5,
    exterior_source: np.ndarray | None = None,
    rtol: float = 1e-13,
    extra_targets: np.ndarray | None = None,
    setup_mode: str = "exact_coupled",
    l_top: int = 6,
    m_theta: int = 12,
    m_gamma: int | None = None,
    residual_correction: bool = True,
    cheb_table: ChebyshevWedgeRCIPTable | None = None,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-12,
    power_outer_shells: int | None = None,
) -> RecursiveRCIP3DEdgeResult:
    """Solve a 3D curved-edge Dirichlet BIE via recursive Schur or power-band RCIP.

    Parameters:
        geometry: :class:`SphericalLens3D` or :class:`VariableDihedralRidge3D`.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        n_phi: Number of uniform periodic nodes along the curved edge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Number of across-edge dyadic refinement levels (``>= 2``).
        near_edge_distance: Physical inward distance from the curved edge for
            close evaluation (default ``1e-5``).
        exterior_source: Optional 3D exterior point-source coordinate.
        rtol: GMRES relative tolerance.
        extra_targets: Optional ``(m, 3)`` array of additional interior targets
            to evaluate with close-to-edge quadrature.
        setup_mode: For :class:`VariableDihedralRidge3D`, either
            ``"exact_coupled"`` (default, coupled global Schur RCIP across all
            azimuthal stations) or ``"chebyshev_hybrid"`` (top-``l_top`` true
            3D curved levels plus deep Chebyshev-in-``theta`` RCIP compression).
        l_top: Outer true-3D graded levels for ``setup_mode="chebyshev_hybrid"``.
        m_theta: Chebyshev nodes in ``theta`` for ``setup_mode="chebyshev_hybrid"``.
        m_gamma: Optional Chebyshev nodes in ``log(gamma)`` for
            ``setup_mode="chebyshev_hybrid"``.
        residual_correction: Whether to retain smooth 3D remainder ``K_3d - K_2d``
            on the deep panels when ``setup_mode="chebyshev_hybrid"``.
        cheb_table: Optional precomputed :class:`ChebyshevWedgeRCIPTable`.
        basis: Across-edge terminal basis: ``"dyadic_rcip"`` (default) or
            ``"power_band"``.
        power_band: Power range ``(beta_min, beta_max)`` for
            ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around the terminal power-band
            block (defaults to ``min(n_sub - 1, 10)`` for
            :class:`SphericalLens3D` and ``2`` for wedge blocks).

    Returns:
        :class:`RecursiveRCIP3DEdgeResult` with accuracy and compression data.
    """
    x_src = (
        np.array([1.25, -0.75, 0.95], dtype=float)
        if exterior_source is None
        else np.asarray(exterior_source, dtype=float)
    )
    u_edge = 0.5
    caps_u = ((0.5, 0.75), (0.75, 1.0))

    if isinstance(geometry, SphericalLens3D):
        return _solve_3d_lens_recursive_rcip(
            geometry,
            pde=pde,
            param=param,
            n_phi=n_phi,
            p_u=p_u,
            n_sub=n_sub,
            u_edge=u_edge,
            caps_u=caps_u,
            near_edge_distance=near_edge_distance,
            x_src=x_src,
            rtol=rtol,
            extra_targets=extra_targets,
            basis=basis,
            power_band=power_band,
            power_tol=power_tol,
            power_outer_shells=power_outer_shells,
        )

    if setup_mode == "chebyshev_hybrid" or basis == "power_band":
        return solve_3d_ridge_chebyshev_rcip(
            geometry,
            pde=pde,
            param=param,
            n_phi=n_phi,
            p_u=p_u,
            n_sub=n_sub,
            l_top=l_top,
            m_theta=m_theta,
            m_gamma=m_gamma,
            residual_correction=residual_correction,
            near_edge_distance=near_edge_distance,
            exterior_source=x_src,
            rtol=rtol,
            extra_targets=extra_targets,
            cheb_table=cheb_table,
            basis=basis,
            power_band=power_band,
            power_tol=power_tol,
            power_outer_shells=(
                2 if power_outer_shells is None else int(power_outer_shells)
            ),
        )
    if setup_mode != "exact_coupled":
        raise ValueError(f"Unsupported setup_mode: {setup_mode!r}")

    return _solve_3d_ridge_recursive_rcip(
        geometry,
        pde=pde,
        param=param,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        u_edge=u_edge,
        caps_u=caps_u,
        near_edge_distance=near_edge_distance,
        x_src=x_src,
        rtol=rtol,
        extra_targets=extra_targets,
    )


# ---------------------------------------------------------------------------
# Geometry 3: True Level-by-Level Recursive 3D Vertex Shell RCIP
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VertexFace3D:
    """Parametric quadrilateral face anchored at a 3D vertex ``(u, v) = (0, 0)``.

    Parameters:
        eval_fn: Callable ``(u, v) -> (pos, normal, jac)`` on ``[0, 1]^2``.
        plane_id: Non-negative plane group ID for coplanar zero-skip, or ``-1``
            for curved faces.
        flat_geom: Optional ``(origin, e1, e2, normal)`` for analytic flat
            closest-point projection.
        plane_info: Optional ``(point_on_plane, unit_normal)`` for fast exact
            coplanar skip on non-parallelogram flat faces (e.g., quarter-disks).
    """

    eval_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]
    plane_id: int = -1
    flat_geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    plane_info: tuple[np.ndarray, np.ndarray] | None = None


@dataclass(frozen=True)
class VertexCluster3D:
    """Collection of faces meeting at a 3D vertex, edge midpoint, or smooth patch.

    Parameters:
        kind: One of ``"vertex"`` (2D radial L-shells around ``(0, 0)``),
            ``"edge"`` (1D dyadic shells across ``u in [0, 1]``), or
            ``"smooth"`` (unrefined smooth patch).
        faces: Tuple of :class:`VertexFace3D` patches in canonical order.
        anchor: 3D reference coordinate of the cluster vertex/center.
        congruence_key: Hashable geometric congruence key so isometric clusters
            share local recursive compression when enabled.
        scale_invariant: ``True`` if all faces are flat and meet at ``anchor``
            so Laplace shells are strictly scale-invariant.
    """

    kind: str
    faces: tuple[VertexFace3D, ...]
    anchor: np.ndarray
    congruence_key: str
    scale_invariant: bool = True


@dataclass(frozen=True)
class SmoothCoarsePatch3D:
    """Smooth coarse surface patch used for windowed smooth-patch reduction.

    Parameters:
        eval_fn: Callable ``(u, v) -> (pos, normal, jac)`` on ``[0, 1]^2``.
        p_coarse: Coarse Gauss-Legendre order per axis.
        plane_id: Coplanar plane group ID or ``-1`` for curved patches.
    """

    eval_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]
    p_coarse: int
    plane_id: int = -1


@dataclass(frozen=True)
class RecursiveVertexDomain3D:
    """Closed 3D piecewise-smooth domain decomposed into recursive clusters.

    Parameters:
        name: Human-readable domain name.
        clusters: Tuple of disjoint :class:`VertexCluster3D` regions covering
            the boundary.
        coarse_patches: Smooth coarse patches defining the smooth-patch coarse
            DOF count ``n_coarse``.
        interior_target: Default interior verification point.
        near_vertex_target: Default close-to-vertex verification point.
        near_vertex_cluster_idx: Cluster index owning ``near_vertex_target``.
        exterior_source: Default exterior point source.
        window_rho: Gaussian window length scale ``rho`` for windowed reduction.
        edge_cuts: Relative across-edge cuts on ``[0, 1]`` within each L-shell.
    """

    name: str
    clusters: tuple[VertexCluster3D, ...]
    coarse_patches: tuple[SmoothCoarsePatch3D, ...]
    interior_target: np.ndarray
    near_vertex_target: np.ndarray
    near_vertex_cluster_idx: int
    exterior_source: np.ndarray
    window_rho: float
    edge_cuts: tuple[float, ...] = (0.0, 0.125, 0.5, 1.0)


@dataclass(frozen=True)
class RecursiveRCIP3DVertexResult:
    """Result summary for a true recursive shell-by-shell 3D vertex RCIP solve.

    Parameters:
        geometry: Domain name.
        pde: PDE name.
        param: PDE parameter.
        p_shell: Gauss-Legendre order per recursive shell sub-quad.
        n_sub: Number of dyadic recursive refinement levels.
        n_coarse: Smooth-patch coarse DOF count.
        n_outer_shell: Compressed outer buffered-shell DOF count across clusters.
        n_fine: Equivalent fine dyadically graded DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        flops_reduction: Dense matvec FLOP ratio ``(n_fine / n_coarse)**2``.
        n_unique_clusters_compressed: Number of distinct local clusters compressed.
        n_doubled_levels: Number of deep levels compressed via Redheffer doubling.
        gmres_iters: GMRES iteration count on the compressed system.
        local_setup_time_s: Wall-clock seconds for recursive local shell RCIP.
        setup_time_s: Total setup wall-clock seconds.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at the interior target.
        err_near_vertex: Relative potential error at the close-to-vertex target.
        near_vertex_distance: Physical distance from the target to the vertex.
    """

    geometry: str
    pde: str
    param: float
    p_shell: int
    n_sub: int
    n_coarse: int
    n_outer_shell: int
    n_fine: int
    compression_ratio: float
    flops_reduction: float
    n_unique_clusters_compressed: int
    n_doubled_levels: int
    gmres_iters: int
    local_setup_time_s: float
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_vertex: float
    near_vertex_distance: float


def _make_flat_vertex_face(
    origin: Sequence[float] | np.ndarray,
    e1: Sequence[float] | np.ndarray,
    e2: Sequence[float] | np.ndarray,
    normal: Sequence[float] | np.ndarray,
    plane_id: int,
) -> VertexFace3D:
    """Construct a flat parallelogram :class:`VertexFace3D` on ``[0, 1]^2``."""
    o_v = np.array(origin, dtype=float)
    e1_v = np.array(e1, dtype=float)
    e2_v = np.array(e2, dtype=float)
    n_v = np.array(normal, dtype=float)
    n_v = n_v / float(np.linalg.norm(n_v))
    jac_val = float(np.linalg.norm(np.cross(e1_v, e2_v)))

    def _eval(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ub, vb = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        pos = o_v + ub[..., None] * e1_v + vb[..., None] * e2_v
        nrm = np.broadcast_to(n_v, pos.shape).copy()
        jac = np.full(ub.shape, jac_val, dtype=float)
        return pos, nrm, jac

    return VertexFace3D(
        eval_fn=_eval,
        plane_id=plane_id,
        flat_geom=(o_v, e1_v, e2_v, n_v),
    )


def _canonicalize_orthogonal_3face(
    faces: Sequence[VertexFace3D],
) -> tuple[VertexFace3D, ...]:
    """Order 3 orthogonal flat faces cyclically so isometric vertices match."""
    if len(faces) != 3:
        return tuple(faces)
    geoms = [f.flat_geom for f in faces]
    if any(g is None for g in geoms):
        return tuple(faces)
    # Orient each face so (e1_i, e2_i) follows cyclic order around vertex diagonal:
    # For face i, align e2_i with e1_{(i+1)%3} by swapping (e1, e2) if needed.
    ordered: list[VertexFace3D] = [faces[0]]
    g0 = faces[0].flat_geom
    assert g0 is not None
    cur_e2 = g0[2]
    remaining = list(faces[1:])
    while remaining:
        matched = False
        for idx, cand in enumerate(remaining):
            gc = cand.flat_geom
            assert gc is not None
            if float(np.linalg.norm(gc[1] - cur_e2)) < 1e-12:
                ordered.append(cand)
                cur_e2 = gc[2]
                remaining.pop(idx)
                matched = True
                break
            if float(np.linalg.norm(gc[2] - cur_e2)) < 1e-12:
                swapped = _make_flat_vertex_face(
                    gc[0], gc[2], gc[1], gc[3], cand.plane_id
                )
                ordered.append(swapped)
                cur_e2 = gc[1]
                remaining.pop(idx)
                matched = True
                break
        if not matched:
            ordered.extend(remaining)
            break
    return tuple(ordered)


def make_recursive_cube_domain(
    p_coarse: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the 3D unit cube ``[0, 1]^3`` decomposed into 8 vertex clusters.

    Parameters:
        p_coarse: Smooth-patch coarse Gauss-Legendre order on each of the 6
            cube faces.
        near_vertex_distance: Coordinate offset for ``near_vertex_target``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    plane_map = {
        (0, 0, -1): 0,
        (0, 0, 1): 1,
        (-1, 0, 0): 2,
        (1, 0, 0): 3,
        (0, -1, 0): 4,
        (0, 1, 0): 5,
    }
    clusters: list[VertexCluster3D] = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                orig = (
                    0.0 if sx < 0 else 1.0,
                    0.0 if sy < 0 else 1.0,
                    0.0 if sz < 0 else 1.0,
                )
                ex = (-0.5 * sx, 0.0, 0.0)
                ey = (0.0, -0.5 * sy, 0.0)
                ez = (0.0, 0.0, -0.5 * sz)
                nx = (float(sx), 0.0, 0.0)
                ny = (0.0, float(sy), 0.0)
                nz = (0.0, 0.0, float(sz))
                raw_faces = (
                    _make_flat_vertex_face(
                        orig, ex, ey, nz, plane_map[(0, 0, sz)]
                    ),
                    _make_flat_vertex_face(
                        orig, ey, ez, nx, plane_map[(sx, 0, 0)]
                    ),
                    _make_flat_vertex_face(
                        orig, ez, ex, ny, plane_map[(0, sy, 0)]
                    ),
                )
                faces = _canonicalize_orthogonal_3face(raw_faces)
                clusters.append(
                    VertexCluster3D(
                        kind="vertex",
                        faces=faces,
                        anchor=np.array(orig, dtype=float),
                        congruence_key="cube_90_vertex_L0.5",
                        scale_invariant=True,
                    )
                )

    coarse_specs = [
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), 0),
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, +1.0), 1),
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), 2),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (+1.0, 0.0, 0.0), 3),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), 4),
        ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, +1.0, 0.0), 5),
    ]
    coarse_patches = tuple(
        SmoothCoarsePatch3D(
            eval_fn=_make_flat_vertex_face(o, e1, e2, nrm, pid).eval_fn,
            p_coarse=p_coarse,
            plane_id=pid,
        )
        for o, e1, e2, nrm, pid in coarse_specs
    )
    d_n = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name="3d_cube_vertex",
        clusters=tuple(clusters),
        coarse_patches=coarse_patches,
        interior_target=np.array([0.35, 0.42, 0.58], dtype=float),
        near_vertex_target=np.array([d_n, d_n, d_n], dtype=float),
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.55, -0.45, -0.50], dtype=float),
        window_rho=0.50,
    )


def make_recursive_fichera_domain(
    p_coarse_small: int = 8,
    p_coarse_large: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the Fichera corner ``[-0.5, 0.5]^3 \\ [0, 0.5]^3`` recursively.

    Partitions all 24 ``0.5 x 0.5`` boundary squares into canonical vertex,
    saddle, straight-edge, and smooth face-center clusters with only 4 distinct
    singular congruence types (re-entrant vertex, convex vertex, saddle vertex,
    and straight 90-degree edge).

    Parameters:
        p_coarse_small: Coarse order on ``0.5 x 0.5`` smooth patches.
        p_coarse_large: Coarse order on ``1.0 x 1.0`` outer smooth patches.
        near_vertex_distance: Distance from the re-entrant origin ``(0, 0, 0)``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    subcubes = [
        (ix, iy, iz)
        for ix in (0, 1)
        for iy in (0, 1)
        for iz in (0, 1)
        if not (ix == 1 and iy == 1 and iz == 1)
    ]
    subcube_set = set(subcubes)
    plane_id_map: dict[tuple[int, int, int, float], int] = {}

    def _plane_id(nrm: tuple[int, int, int], pt: np.ndarray) -> int:
        offset = round(float(np.dot(nrm, pt)), 4)
        key = (nrm[0], nrm[1], nrm[2], offset)
        if key not in plane_id_map:
            plane_id_map[key] = len(plane_id_map)
        return plane_id_map[key]

    quads_by_vertex: dict[
        tuple[float, float, float],
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
    ] = {}

    for ix, iy, iz in subcubes:
        x0, y0, z0 = -0.5 + 0.5 * ix, -0.5 + 0.5 * iy, -0.5 + 0.5 * iz
        specs = [
            ((-1, 0, 0), (x0, y0, z0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
            ((+1, 0, 0), (x0 + 0.5, y0, z0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
            ((0, -1, 0), (x0, y0, z0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.0)),
            ((0, +1, 0), (x0, y0 + 0.5, z0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.0)),
            ((0, 0, -1), (x0, y0, z0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)),
            ((0, 0, +1), (x0, y0, z0 + 0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)),
        ]
        for nrm_i, orig, e1, e2 in specs:
            if (ix + nrm_i[0], iy + nrm_i[1], iz + nrm_i[2]) in subcube_set:
                continue
            o_v = np.array(orig, dtype=float)
            v1 = np.array(e1, dtype=float)
            v2 = np.array(e2, dtype=float)
            n_v = np.array(nrm_i, dtype=float)
            pid = _plane_id(nrm_i, o_v)
            for s1 in (0, 1):
                for s2 in (0, 1):
                    corner = o_v + s1 * v1 + s2 * v2
                    q_e1 = (0.5 if s1 == 0 else -0.5) * v1
                    q_e2 = (0.5 if s2 == 0 else -0.5) * v2
                    vkey = (
                        round(float(corner[0]), 4),
                        round(float(corner[1]), 4),
                        round(float(corner[2]), 4),
                    )
                    quads_by_vertex.setdefault(vkey, []).append(
                        (corner, q_e1, q_e2, n_v, pid)
                    )

    clusters: list[VertexCluster3D] = []
    reent_idx = 0

    for vkey, qlist in sorted(quads_by_vertex.items()):
        anchor = np.array(vkey, dtype=float)
        m = len(qlist)
        uniq_n = {tuple(q[3].tolist()) for q in qlist}
        pos_dots = sum(
            1
            for i in range(m)
            for j in range(m)
            if float(np.dot(qlist[i][1] + qlist[i][2], qlist[j][3])) > 1e-9
        )
        neg_dots = sum(
            1
            for i in range(m)
            for j in range(m)
            if float(np.dot(qlist[i][1] + qlist[i][2], qlist[j][3])) < -1e-9
        )

        if len(uniq_n) == 1:
            # 4 coplanar smooth quadrants -> merge into 1 smooth 0.5 x 0.5 patch!
            n_v = qlist[0][3]
            pid = qlist[0][4]
            # Span along the two axes perpendicular to n_v
            axes = [
                np.eye(3)[ax]
                for ax in range(3)
                if abs(float(n_v[ax])) < 0.5
            ]
            o_m = anchor - 0.25 * axes[0] - 0.25 * axes[1]
            face = _make_flat_vertex_face(
                o_m, 0.5 * axes[0], 0.5 * axes[1], n_v, pid
            )
            clusters.append(
                VertexCluster3D(
                    kind="smooth",
                    faces=(face,),
                    anchor=anchor,
                    congruence_key="fichera_smooth_0.5",
                    scale_invariant=True,
                )
            )
        elif m == 4 and len(uniq_n) == 2:
            # Straight 90-deg edge midpoint: merge each coplanar pair into one
            # 0.25 (across-edge u) x 0.5 (along-edge v) strip!
            by_plane: dict[int, list[Any]] = {}
            for q in qlist:
                by_plane.setdefault(q[4], []).append(q)
            edge_faces: list[VertexFace3D] = []
            plane_items = list(by_plane.values())
            # Edge tangent axis is perpendicular to both plane normals
            n0 = plane_items[0][0][3]
            n1 = plane_items[1][0][3]
            t_edge = np.cross(n0, n1)
            t_edge = t_edge / float(np.linalg.norm(t_edge))
            for pair in plane_items:
                n_v = pair[0][3]
                pid = pair[0][4]
                # Find the vector perpendicular to t_edge (across-edge direction)
                q0_e1, q0_e2 = pair[0][1], pair[0][2]
                e_across = (
                    q0_e1
                    if abs(float(np.dot(q0_e1, t_edge))) < 1e-9
                    else q0_e2
                )
                o_s = anchor - 0.25 * t_edge
                edge_faces.append(
                    _make_flat_vertex_face(
                        o_s, e_across, 0.5 * t_edge, n_v, pid
                    )
                )
            clusters.append(
                VertexCluster3D(
                    kind="edge",
                    faces=tuple(edge_faces),
                    anchor=anchor,
                    congruence_key="fichera_straight_edge_90",
                    scale_invariant=True,
                )
            )
        elif m == 3 and pos_dots > 0 and neg_dots == 0:
            # Re-entrant Fichera origin vertex (0, 0, 0)!
            raw = tuple(
                _make_flat_vertex_face(c, e1, e2, n, pid)
                for c, e1, e2, n, pid in qlist
            )
            reent_idx = len(clusters)
            clusters.append(
                VertexCluster3D(
                    kind="vertex",
                    faces=_canonicalize_orthogonal_3face(raw),
                    anchor=anchor,
                    congruence_key="fichera_reentrant_270",
                    scale_invariant=True,
                )
            )
        elif m == 3 and neg_dots > 0:
            # Convex 90-degree vertex (L=0.25)
            raw = tuple(
                _make_flat_vertex_face(c, e1, e2, n, pid)
                for c, e1, e2, n, pid in qlist
            )
            clusters.append(
                VertexCluster3D(
                    kind="vertex",
                    faces=_canonicalize_orthogonal_3face(raw),
                    anchor=anchor,
                    congruence_key="fichera_convex_90_L0.25",
                    scale_invariant=True,
                )
            )
        else:
            # 5-quadrant saddle vertex at (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5).
            # Canonicalize by cyclic axis of the 0.5 coordinate!
            ax_hi = int(np.argmax(np.abs(anchor)))
            # Cyclic permutation basis (e_a, e_b, e_c) where anchor = 0.5 * e_a
            e_a = np.eye(3)[ax_hi]
            e_b = np.eye(3)[(ax_hi + 1) % 3]
            e_c = np.eye(3)[(ax_hi + 2) % 3]
            # 5 canonical faces in exact cyclic order:
            # 0: plane +e_a, quadrant (-e_b, -e_c)
            # 1: plane +e_a, quadrant (+e_b, -e_c)
            # 2: plane +e_a, quadrant (-e_b, +e_c)
            # 3: reentrant plane +e_b, quadrant (-e_a, +e_c)
            # 4: reentrant plane +e_c, quadrant (-e_a, +e_b)
            pid_a = _plane_id(
                tuple(int(x) for x in e_a), anchor  # type: ignore[arg-type]
            )
            pid_b = _plane_id(
                tuple(int(x) for x in e_b), anchor  # type: ignore[arg-type]
            )
            pid_c = _plane_id(
                tuple(int(x) for x in e_c), anchor  # type: ignore[arg-type]
            )
            saddle_faces = (
                _make_flat_vertex_face(anchor, -0.25 * e_b, -0.25 * e_c, e_a, pid_a),
                _make_flat_vertex_face(anchor, +0.25 * e_b, -0.25 * e_c, e_a, pid_a),
                _make_flat_vertex_face(anchor, -0.25 * e_b, +0.25 * e_c, e_a, pid_a),
                _make_flat_vertex_face(anchor, -0.25 * e_a, +0.25 * e_c, e_b, pid_b),
                _make_flat_vertex_face(anchor, -0.25 * e_a, +0.25 * e_b, e_c, pid_c),
            )
            clusters.append(
                VertexCluster3D(
                    kind="vertex",
                    faces=saddle_faces,
                    anchor=anchor,
                    congruence_key="fichera_saddle_5face",
                    scale_invariant=True,
                )
            )

    # 15 smooth coarse patches (3 outer 1x1 + 3 reentrant + 9 outer L 0.5x0.5)
    coarse_patches_list: list[SmoothCoarsePatch3D] = []
    for o, e1, e2, nrm, pid in [
        ((-0.5, -0.5, -0.5), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), 0),
        ((-0.5, -0.5, -0.5), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), 1),
        ((-0.5, -0.5, -0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), 2),
    ]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(o, e1, e2, nrm, pid).eval_fn,
                p_coarse=p_coarse_large,
                plane_id=pid,
            )
        )
    for o, e1, e2, nrm, pid in [
        ((0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (+1.0, 0.0, 0.0), 3),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.0), (0.0, +1.0, 0.0), 4),
        ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, +1.0), 5),
    ]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(o, e1, e2, nrm, pid).eval_fn,
                p_coarse=p_coarse_small,
                plane_id=pid,
            )
        )
    for y0, z0 in [(-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(
                    (0.5, y0, z0),
                    (0.0, 0.5, 0.0),
                    (0.0, 0.0, 0.5),
                    (1.0, 0.0, 0.0),
                    6,
                ).eval_fn,
                p_coarse=p_coarse_small,
                plane_id=6,
            )
        )
    for z0, x0 in [(-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(
                    (x0, 0.5, z0),
                    (0.0, 0.0, 0.5),
                    (0.5, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    7,
                ).eval_fn,
                p_coarse=p_coarse_small,
                plane_id=7,
            )
        )
    for x0, y0 in [(-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(
                    (x0, y0, 0.5),
                    (0.5, 0.0, 0.0),
                    (0.0, 0.5, 0.0),
                    (0.0, 0.0, 1.0),
                    8,
                ).eval_fn,
                p_coarse=p_coarse_small,
                plane_id=8,
            )
        )

    d_n = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name="3d_fichera_corner",
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_patches_list),
        interior_target=np.array([-0.22, -0.18, 0.15], dtype=float),
        near_vertex_target=np.array([-d_n, -d_n, -d_n], dtype=float),
        near_vertex_cluster_idx=reent_idx,
        exterior_source=np.array([0.65, 0.70, 0.75], dtype=float),
        window_rho=0.45,
        edge_cuts=(0.0, 0.04, 0.20, 0.55, 1.0),
    )


def _make_ball_octant_patch_eval(
    patch_id: int,
    flip_u: bool = False,
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build exact evaluator for one of the 12 smooth patches of the ball octant."""

    def _eval(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_in = np.asarray(u, dtype=float)
        if flip_u:
            u_in = 1.0 - u_in
        ub, vb = np.broadcast_arrays(u_in, np.asarray(v, dtype=float))
        if patch_id < 3:
            s2 = 1.0 + ub * ub + vb * vb
            s = np.sqrt(s2)
            inv_s = 1.0 / s
            c0 = inv_s
            c1 = ub * inv_s
            c2 = vb * inv_s
            jac = inv_s / s2
            if patch_id == 0:
                pos = np.stack([c0, c1, c2], axis=-1)
            elif patch_id == 1:
                pos = np.stack([c2, c0, c1], axis=-1)
            else:
                pos = np.stack([c1, c2, c0], axis=-1)
            return pos, pos.copy(), jac

        face_idx = (patch_id - 3) // 3
        sub = (patch_id - 3) % 3
        if sub == 0:
            a_c = 0.5 * ub
            b_c = 0.5 * vb
            da_du = np.full_like(ub, 0.5)
            da_dv = np.zeros_like(ub)
            db_du = np.zeros_like(ub)
            db_dv = np.full_like(ub, 0.5)
        elif sub == 1:
            th = (0.25 * math.pi) * vb
            ct = np.cos(th)
            st = np.sin(th)
            a_c = (1.0 - ub) * 0.5 + ub * ct
            b_c = (1.0 - ub) * (0.5 * vb) + ub * st
            da_du = ct - 0.5
            da_dv = ub * (-0.25 * math.pi * st)
            db_du = st - 0.5 * vb
            db_dv = (1.0 - ub) * 0.5 + ub * (0.25 * math.pi * ct)
        else:
            th = (0.25 * math.pi) * vb
            ct = np.cos(th)
            st = np.sin(th)
            b_c = (1.0 - ub) * 0.5 + ub * ct
            a_c = (1.0 - ub) * (0.5 * vb) + ub * st
            db_du = ct - 0.5
            db_dv = ub * (-0.25 * math.pi * st)
            da_du = st - 0.5 * vb
            da_dv = (1.0 - ub) * 0.5 + ub * (0.25 * math.pi * ct)

        jac = np.abs(da_du * db_dv - da_dv * db_du)
        z0 = np.zeros_like(a_c)
        if face_idx == 0:
            pos = np.stack([a_c, b_c, z0], axis=-1)
            nrm = np.broadcast_to(
                np.array([0.0, 0.0, -1.0], dtype=float), pos.shape
            ).copy()
        elif face_idx == 1:
            pos = np.stack([z0, a_c, b_c], axis=-1)
            nrm = np.broadcast_to(
                np.array([-1.0, 0.0, 0.0], dtype=float), pos.shape
            ).copy()
        else:
            pos = np.stack([b_c, z0, a_c], axis=-1)
            nrm = np.broadcast_to(
                np.array([0.0, -1.0, 0.0], dtype=float), pos.shape
            ).copy()
        return pos, nrm, jac

    return _eval


def make_recursive_ball_octant_domain(
    p_coarse: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the unit ball octant partitioned into 4 vertex clusters.

    Contains 1 flat origin vertex cluster ``(0, 0, 0)`` and 3 cyclically
    isometric curved-edge vertex clusters at ``(1, 0, 0)``, ``(0, 1, 0)``, and
    ``(0, 0, 1)``.

    Parameters:
        p_coarse: Smooth-patch coarse Gauss-Legendre order per axis.
        near_vertex_distance: Distance from the origin vertex ``(0, 0, 0)``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    # Cluster 0: flat origin (0, 0, 0) with 3 flat [0, 0.5]^2 squares
    c0_faces = _canonicalize_orthogonal_3face(
        (
            _make_flat_vertex_face(
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, -1.0),
                0,
            ),
            _make_flat_vertex_face(
                (0.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, 0.5),
                (-1.0, 0.0, 0.0),
                1,
            ),
            _make_flat_vertex_face(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.0),
                (0.0, -1.0, 0.0),
                2,
            ),
        )
    )
    c0 = VertexCluster3D(
        kind="vertex",
        faces=c0_faces,
        anchor=np.array([0.0, 0.0, 0.0], dtype=float),
        congruence_key="ball_octant_origin_flat",
        scale_invariant=True,
    )

    # Clusters 1, 2, 3: cyclically isometric curved vertices at axes (1,0,0), etc.
    plane_normals = {
        0: np.array([0.0, 0.0, -1.0], dtype=float),
        1: np.array([-1.0, 0.0, 0.0], dtype=float),
        2: np.array([0.0, -1.0, 0.0], dtype=float),
    }
    origin_zero = np.zeros(3, dtype=float)
    curved_specs = [
        (np.array([1.0, 0.0, 0.0]), (0, -1), (4, 0), (11, 2)),
        (np.array([0.0, 1.0, 0.0]), (1, -1), (7, 1), (5, 0)),
        (np.array([0.0, 0.0, 1.0]), (2, -1), (10, 2), (8, 1)),
    ]
    clusters: list[VertexCluster3D] = [c0]
    for anchor, (sph_id, sph_pl), (f1_id, f1_pl), (f2_id, f2_pl) in curved_specs:
        faces = (
            VertexFace3D(
                eval_fn=_make_ball_octant_patch_eval(sph_id, flip_u=False),
                plane_id=sph_pl,
                flat_geom=None,
                plane_info=None,
            ),
            VertexFace3D(
                eval_fn=_make_ball_octant_patch_eval(f1_id, flip_u=True),
                plane_id=f1_pl,
                flat_geom=None,
                plane_info=(origin_zero, plane_normals[f1_pl]),
            ),
            VertexFace3D(
                eval_fn=_make_ball_octant_patch_eval(f2_id, flip_u=True),
                plane_id=f2_pl,
                flat_geom=None,
                plane_info=(origin_zero, plane_normals[f2_pl]),
            ),
        )
        clusters.append(
            VertexCluster3D(
                kind="vertex",
                faces=faces,
                anchor=anchor,
                congruence_key="ball_octant_curved_vertex",
                scale_invariant=False,
            )
        )

    coarse_patches = tuple(
        SmoothCoarsePatch3D(
            eval_fn=_make_ball_octant_patch_eval(pid, flip_u=False),
            p_coarse=p_coarse,
            plane_id=-1 if pid < 3 else (pid - 3) // 3,
        )
        for pid in range(12)
    )
    d_n = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name="3d_ball_octant",
        clusters=tuple(clusters),
        coarse_patches=coarse_patches,
        interior_target=np.array([0.32, 0.28, 0.36], dtype=float),
        near_vertex_target=np.array([d_n, d_n, d_n], dtype=float),
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.55, -0.45, -0.50], dtype=float),
        window_rho=0.45,
    )


def _make_bilinear_flat_face(
    v00: np.ndarray,
    v10: np.ndarray,
    v11: np.ndarray,
    v01: np.ndarray,
    normal: np.ndarray,
    plane_id: int,
) -> VertexFace3D:
    """Construct a flat bilinear quad :class:`VertexFace3D` anchored at ``v00``."""
    p00 = np.asarray(v00, dtype=float)
    p10 = np.asarray(v10, dtype=float)
    p11 = np.asarray(v11, dtype=float)
    p01 = np.asarray(v01, dtype=float)
    n_v = np.asarray(normal, dtype=float)
    n_v = n_v / float(np.linalg.norm(n_v))
    e1 = p10 - p00
    e2 = p01 - p00
    d12 = p11 - p10 - p01 + p00

    def _eval(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ub, vb = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        pos = (
            p00
            + ub[..., None] * e1
            + vb[..., None] * e2
            + (ub * vb)[..., None] * d12
        )
        du = e1 + vb[..., None] * d12
        dv = e2 + ub[..., None] * d12
        jac = np.linalg.norm(np.cross(du, dv), axis=-1)
        nrm = np.broadcast_to(n_v, pos.shape).copy()
        return pos, nrm, jac

    return VertexFace3D(
        eval_fn=_eval,
        plane_id=plane_id,
        flat_geom=None,
        plane_info=(p00, n_v),
    )


def make_recursive_tetrahedron_domain(
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct a skewed 3D tetrahedron decomposed into 4 vertex clusters.

    Splits each of the 4 non-orthogonal triangular faces around its barycenter
    and edge midpoints into 3 exact flat bilinear quads anchored at the
    incident vertices, covering the closed tetrahedron with zero gaps or
    overlap and distinct non-orthogonal dihedral angles (53--78 degrees).

    Parameters:
        p_coarse: Smooth-patch coarse Gauss-Legendre order on each face.
        near_vertex_distance: Physical distance from the sharp apex ``(0,0,0)``
            for ``near_vertex_target``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.25, 0.90, 0.0],
            [0.30, 0.25, 0.85],
        ],
        dtype=float,
    )
    centroid = np.mean(verts, axis=0)
    # 4 triangular faces: vertex triples
    tri_faces = [
        (0, 2, 1),
        (0, 1, 3),
        (1, 2, 3),
        (2, 0, 3),
    ]
    vert_faces: list[list[VertexFace3D]] = [[] for _ in range(4)]
    coarse_patches: list[SmoothCoarsePatch3D] = []

    for f_id, (i0, i1, i2) in enumerate(tri_faces):
        a, b, c = verts[i0], verts[i1], verts[i2]
        nrm = np.cross(b - a, c - a)
        nrm = nrm / float(np.linalg.norm(nrm))
        if float(np.dot(nrm, a - centroid)) < 0.0:
            nrm = -nrm
        m_tri = (a + b + c) / 3.0
        e_ab = 0.5 * (a + b)
        e_bc = 0.5 * (b + c)
        e_ca = 0.5 * (c + a)
        tri_quads = [
            (i0, _make_bilinear_flat_face(a, e_ab, m_tri, e_ca, nrm, f_id)),
            (i1, _make_bilinear_flat_face(b, e_bc, m_tri, e_ab, nrm, f_id)),
            (i2, _make_bilinear_flat_face(c, e_ca, m_tri, e_bc, nrm, f_id)),
        ]
        for vi, qf in tri_quads:
            vert_faces[vi].append(qf)
            coarse_patches.append(
                SmoothCoarsePatch3D(
                    eval_fn=qf.eval_fn,
                    p_coarse=p_coarse,
                    plane_id=f_id,
                )
            )

    clusters = tuple(
        VertexCluster3D(
            kind="vertex",
            faces=tuple(vert_faces[vi]),
            anchor=verts[vi].copy(),
            congruence_key=f"skew_tet_v{vi}",
            scale_invariant=False,
        )
        for vi in range(4)
    )
    inward = centroid - verts[0]
    inward = inward / float(np.linalg.norm(inward))
    return RecursiveVertexDomain3D(
        name="3d_skewed_tetrahedron",
        clusters=clusters,
        coarse_patches=tuple(coarse_patches),
        interior_target=centroid.copy(),
        near_vertex_target=verts[0] + float(near_vertex_distance) * inward,
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.45, -0.40, -0.35], dtype=float),
        window_rho=0.45,
    )


def _eval_face_quad_nodes(
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D positions, normals, and quadrature weights on a face quad."""
    u, wu = gl_panel(order, ua, ub)
    v, wv = gl_panel(order, va, vb)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pos, nrm, jac = face.eval_fn(uu, vv)
    wts = (wu[:, None] * wv[None, :] * jac).ravel()
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), wts


def _eval_face_quad_block(
    pos_t: np.ndarray,
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int,
    pde: str,
    param: float,
    same_quad: bool = False,
    diff_only: bool = False,
    nq_hi: int = 20,
    target_plane_id: int = -2,
) -> np.ndarray:
    """Assemble ``(nt, order*order)`` DLP block (full or diff) from one quad."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_t = len(pos_t)
    n_s = order * order

    if face.plane_id >= 0 and target_plane_id == face.plane_id:
        return np.zeros((n_t, n_s), dtype=dtype)

    if face.plane_info is not None:
        p_pl, n_pl = face.plane_info
        if float(np.max(np.abs((pos_t - p_pl[None, :]) @ n_pl))) < 1e-14:
            return np.zeros((n_t, n_s), dtype=dtype)

    if face.flat_geom is not None:
        o_s, e1_s, e2_s, n_s_vec = face.flat_geom
        rel_all = pos_t - o_s[None, :]
        hp_all = np.abs(rel_all @ n_s_vec)
        if float(np.max(hp_all)) < 1e-14:
            return np.zeros((n_t, n_s), dtype=dtype)
        e1_sq = float(np.dot(e1_s, e1_s))
        e2_sq = float(np.dot(e2_s, e2_s))
        up_all = (rel_all @ e1_s) / e1_sq
        vp_all = (rel_all @ e2_s) / e2_sq
        u_cl_all = np.clip(up_all, ua, ub)
        v_cl_all = np.clip(vp_all, va, vb)
        dist_est = np.sqrt(
            hp_all * hp_all
            + (up_all - u_cl_all) ** 2 * e1_sq
            + (vp_all - v_cl_all) ** 2 * e2_sq
        )
        scale_u_flat = math.sqrt(e1_sq)
        scale_v_flat = math.sqrt(e2_sq)
        diam = max(
            math.hypot((ub - ua) * scale_u_flat, (vb - va) * scale_v_flat), 1e-14
        )
    else:
        ps_chk, _, _ = _eval_face_quad_nodes(face, ua, ub, va, vb, order)
        p_min = np.min(ps_chk, axis=0)
        p_max = np.max(ps_chk, axis=0)
        ctr = 0.5 * (p_min + p_max)
        half_d = float(np.linalg.norm(0.5 * (p_max - p_min)))
        diam = max(2.0 * half_d, 1e-14)
        dist_est = np.maximum(
            np.linalg.norm(pos_t - ctr[None, :], axis=-1) - half_d, 0.0
        )

    def _keval(xt: np.ndarray, xs: np.ndarray, ns: np.ndarray) -> np.ndarray:
        if diff_only:
            return dlp_kernel_3d_diff_from_laplace(xt, xs, ns, pde, param)
        return dlp_kernel_3d_split(xt, xs, ns, 1.0, pde, param, "full")

    if same_quad:
        if face.plane_id >= 0:
            return np.zeros((n_t, n_s), dtype=dtype)
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)
        k_mat = np.zeros((n_t, n_s), dtype=dtype)
        du = ub - ua
        dv = vb - va
        um = 0.5 * (ua + ub)
        vm = 0.5 * (va + vb)
        eps = 1e-4 * min(du, dv)
        p_u1, _, _ = face.eval_fn(np.array([um + eps]), np.array([vm]))
        p_u0, _, _ = face.eval_fn(np.array([um - eps]), np.array([vm]))
        p_v1, _, _ = face.eval_fn(np.array([um]), np.array([vm + eps]))
        p_v0, _, _ = face.eval_fn(np.array([um]), np.array([vm - eps]))
        sx = max(float(np.linalg.norm(p_u1 - p_u0)) / (2.0 * eps), 1e-6)
        sy = max(float(np.linalg.norm(p_v1 - p_v0)) / (2.0 * eps), 1e-6)
        n_tau_seg = max(10, order + 3)
        n_r_seg = max(14, order + 7)
        for ia, u0 in enumerate(us):
            for ib, v0 in enumerate(vs):
                it = ia * order + ib
                uq, vq, wq = sinh_polar_rect_quad(
                    ua,
                    ub,
                    va,
                    vb,
                    float(u0),
                    float(v0),
                    sx,
                    sy,
                    n_tau=n_tau_seg,
                    n_r=n_r_seg,
                    tau_breaks=(-3.0, -1.5, 0.0, 1.5, 3.0),
                )
                pos_q, nrm_q, jac_q = face.eval_fn(uq, vq)
                kv = _keval(pos_t[it, None, :], pos_q, nrm_q) * jac_q * wq
                l_u = barycentric_lagrange_matrix(us, uq)
                l_v = barycentric_lagrange_matrix(vs, vq)
                basis = (l_u[:, :, None] * l_v[:, None, :]).reshape(len(uq), n_s)
                k_mat[it] = kv @ basis
        return k_mat

    ps, ns, ws = _eval_face_quad_nodes(face, ua, ub, va, vb, order)
    k_mat = np.zeros((n_t, n_s), dtype=dtype)

    if diff_only:
        # Bounded O(k^2) perturbation: plain GL for far, upsampled GL for mid,
        # light 14-pt sinh only for adjacent rows where dot/r jumps across an edge.
        far = dist_est > 1.2 * diam
        mid = (~far) & (dist_est > 0.25 * diam)
        near_tiers: tuple[tuple[np.ndarray, int], ...] = (((~far) & (~mid), 14),)
    else:
        far = dist_est > 1.5 * diam
        mid = (~far) & (dist_est > 0.6 * diam)
        near1 = (~far) & (~mid) & (dist_est > 0.15 * diam)
        near2 = (~far) & (~mid) & (~near1)
        near_tiers = ((near1, 14), (near2, nq_hi))

    if np.any(far):
        k_mat[far] = (
            _keval(pos_t[far, None, :], ps[None, :, :], ns[None, :, :])
            * ws[None, :]
        )

    if np.any(mid):
        nm = max(12, order + 4)
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)
        um, wum = gl_panel(nm, ua, ub)
        vm, wvm = gl_panel(nm, va, vb)
        lu_m = barycentric_lagrange_matrix(us, um)
        lv_m = barycentric_lagrange_matrix(vs, vm)
        uum, vvm = np.meshgrid(um, vm, indexing="ij")
        pm, nm_v, jm = face.eval_fn(uum, vvm)
        wm = (wum[:, None] * wvm[None, :] * jm).ravel()
        km = (
            _keval(
                pos_t[mid, None, :], pm.reshape(1, -1, 3), nm_v.reshape(1, -1, 3)
            )
            * wm[None, :]
        ).reshape(-1, nm, nm)
        k_mat[mid] = np.matmul(lu_m.T, np.matmul(km, lv_m)).reshape(-1, n_s)

    for mask, nq in near_tiers:
        if not np.any(mask):
            continue
        pt_n = pos_t[mask]
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)
        if face.flat_geom is not None:
            o_s, e1_s, e2_s, n_s_vec = face.flat_geom
            e1_sq = float(np.dot(e1_s, e1_s))
            e2_sq = float(np.dot(e2_s, e2_s))
            rel = pt_n - o_s[None, :]
            up = (rel @ e1_s) / e1_sq
            vp = (rel @ e2_s) / e2_sq
            hp = np.abs(rel @ n_s_vec)
            u_cl = np.clip(up, ua, ub)
            v_cl = np.clip(vp, va, vb)
            dist = np.sqrt(
                hp * hp + (up - u_cl) ** 2 * e1_sq + (vp - v_cl) ** 2 * e2_sq
            )
            scale_u: float | np.ndarray = math.sqrt(e1_sq)
            scale_v: float | np.ndarray = math.sqrt(e2_sq)
        else:
            ug = np.linspace(ua, ub, 5)
            vg = np.linspace(va, vb, 5)
            uug, vvg = np.meshgrid(ug, vg, indexing="ij")
            pg, _, _ = face.eval_fn(uug, vvg)
            pg_flat = pg.reshape(-1, 3)
            d_grid = np.linalg.norm(
                pt_n[:, None, :] - pg_flat[None, :, :], axis=-1
            )
            idx_min = np.argmin(d_grid, axis=1)
            u_cl = uug.ravel()[idx_min].copy()
            v_cl = vvg.ravel()[idx_min].copy()
            eps_u = 1e-5 * max(ub - ua, 1e-8)
            eps_v = 1e-5 * max(vb - va, 1e-8)
            for _ in range(3):
                p0, _, _ = face.eval_fn(u_cl, v_cl)
                pu1, _, _ = face.eval_fn(u_cl + eps_u, v_cl)
                pu0, _, _ = face.eval_fn(u_cl - eps_u, v_cl)
                pv1, _, _ = face.eval_fn(u_cl, v_cl + eps_v)
                pv0, _, _ = face.eval_fn(u_cl, v_cl - eps_v)
                ju = (pu1 - pu0) / (2.0 * eps_u)
                jv = (pv1 - pv0) / (2.0 * eps_v)
                res_v = pt_n - p0
                g11 = np.sum(ju * ju, axis=-1) + 1e-14
                g12 = np.sum(ju * jv, axis=-1)
                g22 = np.sum(jv * jv, axis=-1) + 1e-14
                b1 = np.sum(ju * res_v, axis=-1)
                b2 = np.sum(jv * res_v, axis=-1)
                det = np.maximum(g11 * g22 - g12 * g12, 1e-24)
                u_cl = np.clip(u_cl + (g22 * b1 - g12 * b2) / det, ua, ub)
                v_cl = np.clip(v_cl + (-g12 * b1 + g11 * b2) / det, va, vb)
            p_cl, _, _ = face.eval_fn(u_cl, v_cl)
            dist = np.linalg.norm(pt_n - p_cl, axis=-1)
            pu1, _, _ = face.eval_fn(u_cl + eps_u, v_cl)
            pu0, _, _ = face.eval_fn(u_cl - eps_u, v_cl)
            pv1, _, _ = face.eval_fn(u_cl, v_cl + eps_v)
            pv0, _, _ = face.eval_fn(u_cl, v_cl - eps_v)
            scale_u = np.maximum(
                np.linalg.norm(pu1 - pu0, axis=-1) / (2.0 * eps_u), 1e-6
            )
            scale_v = np.maximum(
                np.linalg.norm(pv1 - pv0, axis=-1) / (2.0 * eps_v), 1e-6
            )

        uq, wuq = sinh_quad_1d_batch(ua, ub, u_cl, dist / scale_u, nq)
        vq, wvq = sinh_quad_1d_batch(va, vb, v_cl, dist / scale_v, nq)
        l_u = barycentric_lagrange_batch(us, uq)
        l_v = barycentric_lagrange_batch(vs, vq)
        uu_3d = np.broadcast_to(uq[:, :, None], (len(pt_n), nq, nq))
        vv_3d = np.broadcast_to(vq[:, None, :], (len(pt_n), nq, nq))
        pos_q, nrm_q, jac_q = face.eval_fn(uu_3d, vv_3d)
        kv = (
            _keval(pt_n[:, None, None, :], pos_q, nrm_q)
            * jac_q
            * wuq[:, :, None]
            * wvq[:, None, :]
        )
        res = np.matmul(np.swapaxes(l_u, -1, -2), np.matmul(kv, l_v))
        k_mat[mask] = res.reshape(-1, n_s)
    return k_mat


def _build_cluster_step_ops(
    kind: str,
    n_faces: int,
    p_shell: int,
    edge_cuts: tuple[float, ...],
    p_core: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Build exact ``(P_step, PW_step, n_c, n_s)`` for a vertex or edge cluster.

    Supports distinct core order ``p_core >= p_shell`` on the inner core
    ``C_k = [0, r]^2`` so the core-to-outer shell interpolation reaches
    ``< 1e-11`` accuracy while keeping the L-shell size ``n_s`` compact.
    """
    p = p_shell
    pc = p_shell if p_core is None else p_core
    p2_dof = p * p
    pc2_dof = pc * pc
    tc, wc = gl_panel(pc, 0.0, 1.0)
    t_lo_c, w_lo_c = gl_panel(pc, 0.0, 0.5)
    t_hi_s, w_hi_s = gl_panel(p, 0.5, 1.0)
    p_lo_c = barycentric_lagrange_matrix(tc, t_lo_c)
    p_hi_s = barycentric_lagrange_matrix(tc, t_hi_s)
    pw_lo_c = (p_lo_c.T * w_lo_c[None, :]) / wc[:, None]
    pw_hi_s = (p_hi_s.T * w_hi_s[None, :]) / wc[:, None]

    if kind == "edge":
        t_v_c, w_v_c = gl_panel(pc, 0.0, 1.0)
        t_v_s, w_v_s = gl_panel(p, 0.0, 1.0)
        p_v_cs = barycentric_lagrange_matrix(t_v_c, t_v_s)
        pw_v_sc = (p_v_cs.T * w_v_s[None, :]) / w_v_c[:, None]
        eye_pc = np.eye(pc, dtype=float)
        n_c = n_faces * pc2_dof
        n_s = n_faces * p2_dof
        p_step = np.zeros((n_c + n_s, n_c), dtype=float)
        pw_step = np.zeros((n_c, n_c + n_s), dtype=float)
        p_u_lo = np.kron(p_lo_c, eye_pc)
        p_u_hi = np.kron(p_hi_s, p_v_cs)
        pw_u_lo = np.kron(pw_lo_c, eye_pc)
        pw_u_hi = np.kron(pw_hi_s, pw_v_sc)
        for f in range(n_faces):
            sl_c = slice(f * pc2_dof, (f + 1) * pc2_dof)
            sl_s = slice(n_c + f * p2_dof, n_c + (f + 1) * p2_dof)
            p_step[sl_c, sl_c] = p_u_lo
            p_step[sl_s, sl_c] = p_u_hi
            pw_step[sl_c, sl_c] = pw_u_lo
            pw_step[sl_c, sl_s] = pw_u_hi
        return p_step, pw_step, n_c, n_s

    e_p: list[np.ndarray] = []
    e_pw: list[np.ndarray] = []
    for a, b in pairwise(edge_cuts):
        te, we = gl_panel(p, 0.5 * a, 0.5 * b)
        pe = barycentric_lagrange_matrix(tc, te)
        e_p.append(pe)
        e_pw.append((pe.T * we[None, :]) / wc[:, None])

    m_e = len(edge_cuts) - 1
    n_q_sh = 2 * m_e + 1
    n_c = n_faces * pc2_dof
    n_s = n_faces * n_q_sh * p2_dof
    p_step = np.zeros((n_c + n_s, n_c), dtype=float)
    pw_step = np.zeros((n_c, n_c + n_s), dtype=float)
    for f in range(n_faces):
        sl_c = slice(f * pc2_dof, (f + 1) * pc2_dof)
        p_step[sl_c, sl_c] = np.kron(p_lo_c, p_lo_c)
        pw_step[sl_c, sl_c] = np.kron(pw_lo_c, pw_lo_c)
        qi = 0
        for pe, pwe in zip(e_p, e_pw, strict=True):
            sl_b = slice(
                n_c + (f * n_q_sh + qi) * p2_dof,
                n_c + (f * n_q_sh + qi + 1) * p2_dof,
            )
            p_step[sl_b, sl_c] = np.kron(pe, p_hi_s)
            pw_step[sl_c, sl_b] = np.kron(pwe, pw_hi_s)
            qi += 1
        for pe, pwe in zip(e_p, e_pw, strict=True):
            sl_b = slice(
                n_c + (f * n_q_sh + qi) * p2_dof,
                n_c + (f * n_q_sh + qi + 1) * p2_dof,
            )
            p_step[sl_b, sl_c] = np.kron(p_hi_s, pe)
            pw_step[sl_c, sl_b] = np.kron(pw_hi_s, pwe)
            qi += 1
        sl_b = slice(
            n_c + (f * n_q_sh + qi) * p2_dof,
            n_c + (f * n_q_sh + qi + 1) * p2_dof,
        )
        p_step[sl_b, sl_c] = np.kron(p_hi_s, p_hi_s)
        pw_step[sl_c, sl_b] = np.kron(pw_hi_s, pw_hi_s)
    return p_step, pw_step, n_c, n_s


def _cluster_shell_quads(
    kind: str,
    n_faces: int,
    r_in: float,
    r_out: float,
    shell_type: str,
    edge_cuts: tuple[float, ...],
    p_shell: int,
    p_core: int | None = None,
) -> list[tuple[int, float, float, float, float, int]]:
    """Enumerate ``(face_idx, ua, ub, va, vb, order)`` quads in a cluster shell."""
    pc = p_shell if p_core is None else p_core
    quads: list[tuple[int, float, float, float, float, int]] = []
    if kind == "smooth":
        for f in range(n_faces):
            quads.append((f, 0.0, 1.0, 0.0, 1.0, pc))
        return quads
    if kind == "edge":
        for f in range(n_faces):
            if shell_type == "core":
                quads.append((f, 0.0, r_out, 0.0, 1.0, pc))
            else:
                quads.append((f, r_in, r_out, 0.0, 1.0, p_shell))
        return quads
    for f in range(n_faces):
        if shell_type == "core":
            quads.append((f, 0.0, r_out, 0.0, r_out, pc))
        else:
            for a, b in pairwise(edge_cuts):
                quads.append((f, r_in * a, r_in * b, r_in, r_out, p_shell))
            for a, b in pairwise(edge_cuts):
                quads.append((f, r_in, r_out, r_in * a, r_in * b, p_shell))
            quads.append((f, r_in, r_out, r_in, r_out, p_shell))
    return quads


@dataclass(frozen=True)
class _Cluster3DCompression:
    """Internal compression record for one 3D vertex/edge/smooth cluster."""

    r_loc: np.ndarray
    m_base: np.ndarray
    r_base: np.ndarray
    p_step: np.ndarray
    p_shell: int
    p_core: int
    n_c: int
    n_s: int
    n_per: int
    n_fine_cluster: int
    n_doubled: int
    outer_quads: list[tuple[int, float, float, float, float, int]]
    recon_steps: list[tuple[np.ndarray, np.ndarray, float, float]]
    q_pows: list[RedhefferScattering]
    a_lap: np.ndarray | None
    n_deep: int
    n_outer: int
    pw_step: np.ndarray | None = None
    rhs_schur_levels: tuple[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[Any, Any],
            float,
            float,
        ],
        ...,
    ] = ()
    r_rhs_base: np.ndarray | None = None
    r_rhs_rad: float = 1.0
    pb_tip_h0: float = 0.0
    pb_vertex_expand: tuple[Any, ...] | None = None


def _edge_cluster_dihedral_and_ratio(
    cluster: VertexCluster3D,
) -> tuple[float, float]:
    """Compute interior dihedral angle and arm ratio of an edge cluster."""
    u_pr = np.array([0.0, 1e-6], dtype=float)
    v_pr = np.array([0.5, 0.5], dtype=float)
    p0, n0, _ = cluster.faces[0].eval_fn(u_pr, v_pr)
    p1, _n1, _ = cluster.faces[1].eval_fn(u_pr, v_pr)
    t0 = p0[1] - p0[0]
    t1 = p1[1] - p1[0]
    l0 = float(np.linalg.norm(t0))
    l1 = float(np.linalg.norm(t1))
    u0 = t0 / max(l0, 1e-300)
    u1 = t1 / max(l1, 1e-300)
    cos_th = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    angle = math.acos(cos_th)
    # Interior is on the -n0 side of face 0; if t1 points toward +n0, angle > pi
    if float(np.dot(u1, n0[0])) > 0.0:
        angle = 2.0 * math.pi - angle
    return angle, l1 / max(l0, 1e-300)


def _build_3d_vertex_power_band_base(
    cluster: VertexCluster3D,
    p_shell: int,
    p_core: int,
    edge_cuts: tuple[float, ...],
    r_tip: float,
    pde: str,
    param: float,
    *,
    power_band: tuple[float, float] = (0.25, 25.0),
    power_tol: float = 1e-6,
) -> tuple[np.ndarray, tuple[Any, ...]]:
    """Build a radial power-band terminal vertex block on ``[0, 2*r_tip]^2``.

    Discretizes the inner vertex core ``[0, r_tip]^2`` with universal 1D radial
    power-band nodes on ``(0, 1]`` tensored with angular edge-graded panels,
    evaluates all cross-face integrals via exact 2D ``sinh_polar_rect_quad``
    through :func:`_eval_face_quad_block` on fine radial L-shells, and couples
    with the outer L-shell ``[r_tip, 2*r_tip]^2`` to return the compressed
    ``(n_c + n_s, n_c + n_s)`` inverse ``r_base`` and expansion handle.
    """
    from volumential.fmm.corner_power_band import build_power_band_basis

    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_faces = len(cluster.faces)
    n_fine_lvls = 14
    pb = build_power_band_basis(
        band=power_band,
        tol=power_tol,
        kind="dirichlet",
        n_coarse=p_core,
        include_constant=True,
        n_fine_per_panel=max(p_shell, 4),
        n_fine_levels=n_fine_lvls,
    )
    n_r = pb.num_nodes
    p_ang = max(2, min(p_shell, 4))
    ang_panels = list(pairwise(edge_cuts))
    gx_e, _ = gl_panel(p_ang, 0.0, 1.0)
    eta_panels = [a + (b - a) * gx_e for a, b in ang_panels]
    eta_nodes = np.concatenate(eta_panels)
    n_eta = len(eta_nodes)
    n_ang_f = 2 * n_eta
    n_in_f = n_ang_f * n_r
    n_inner = n_faces * n_in_f

    # Collocation target points on [0, r_tip]^2 in (face, sector, i_eta, i_r)
    rr_c = np.broadcast_to(pb.nodes[None, :], (n_eta, n_r))
    ee_c = np.broadcast_to(eta_nodes[:, None], (n_eta, n_r))
    u_c_f = np.stack([r_tip * rr_c, r_tip * rr_c * ee_c], axis=0).ravel()
    v_c_f = np.stack([r_tip * rr_c * ee_c, r_tip * rr_c], axis=0).ravel()
    tgt_pts_f: list[np.ndarray] = []
    for f in cluster.faces:
        pos_f, _, _ = f.eval_fn(u_c_f, v_c_f)
        tgt_pts_f.append(pos_f)
    tgt_all = np.vstack(tgt_pts_f)

    # Fine L-shells covering [0, r_tip]^2 down to r_tip * 2^(-n_fine_lvls)
    fine_quads_1f: list[tuple[float, float, float, float, int]] = []
    h_min = r_tip * (2.0 ** (-n_fine_lvls))
    fine_quads_1f.append((0.0, h_min, 0.0, h_min, p_shell))
    r_cur = h_min
    for _ in range(n_fine_lvls):
        r_nxt = 2.0 * r_cur
        for a, b in ang_panels:
            fine_quads_1f.append((r_cur * a, r_cur * b, r_cur, r_nxt, p_shell))
            fine_quads_1f.append((r_cur, r_nxt, r_cur * a, r_cur * b, p_shell))
        fine_quads_1f.append((r_cur, r_nxt, r_cur, r_nxt, p_shell))
        r_cur = r_nxt

    # Precompute interpolation E_quad (q^2, n_in_f) for every fine sub-quad
    e_quads: list[np.ndarray] = []
    u_gl, _ = gl_panel(p_shell, 0.0, 1.0)
    for ua, ub, va, vb, qo in fine_quads_1f:
        uq = ua + (ub - ua) * u_gl
        vq = va + (vb - va) * u_gl
        uu, vv = np.meshgrid(uq, vq, indexing="ij")
        uf = uu.ravel()
        vf = vv.ravel()
        rf = np.maximum(np.maximum(uf, vf) / r_tip, 1e-30)
        ef = np.minimum(uf, vf) / np.maximum(np.maximum(uf, vf), 1e-30)
        sec_is_1 = uf < vf
        e_rad = pb.interpolation_matrix(rf)  # (nq, n_r)
        e_mat = np.zeros((qo * qo, 2, n_eta, n_r), dtype=float)
        for q_idx in range(qo * qo):
            sec_q = 1 if sec_is_1[q_idx] else 0
            ev = float(ef[q_idx])
            ip_sel = len(ang_panels) - 1
            for ip_k, (_ea, eb) in enumerate(ang_panels):
                if ev <= eb + 1e-14:
                    ip_sel = ip_k
                    break
            l_ang = barycentric_lagrange_matrix(
                eta_panels[ip_sel], np.array([ev])
            )[0]
            sl_e = slice(ip_sel * p_ang, (ip_sel + 1) * p_ang)
            e_mat[q_idx, sec_q, sl_e, :] = l_ang[:, None] * e_rad[q_idx][None, :]
        e_quads.append(e_mat.reshape(qo * qo, n_in_f))

    # Outer L-shell [r_tip, 2*r_tip]^2
    q_o = _cluster_shell_quads(
        "vertex", n_faces, r_tip, 2.0 * r_tip, "shell", edge_cuts, p_shell, p_core
    )
    n_s = sum(q[5] * q[5] for q in q_o)
    o_pts_list: list[np.ndarray] = []
    o_fids_list: list[int] = []
    for fi, ua, ub, va, vb, qo in q_o:
        o_pts_list.append(
            _eval_face_quad_nodes(cluster.faces[fi], ua, ub, va, vb, qo)[0]
        )
        o_fids_list.extend([fi] * (qo * qo))
    o_pts = np.vstack(o_pts_list)
    o_fids = np.array(o_fids_list, dtype=int)

    # Assemble [[A_ii, K_io], [K_oi, I + K_oo]] via exact _eval_face_quad_block
    a_ii = np.eye(n_inner, dtype=dtype)
    k_oi = np.zeros((n_s, n_inner), dtype=dtype)
    for fs in range(n_faces):
        face_s = cluster.faces[fs]
        col_sl = slice(fs * n_in_f, (fs + 1) * n_in_f)
        act_ft = [
            ft
            for ft in range(n_faces)
            if ft != fs
            and not (
                face_s.plane_id >= 0
                and cluster.faces[ft].plane_id == face_s.plane_id
            )
        ]
        idx_in_rows = (
            np.concatenate(
                [np.arange(ft * n_in_f, (ft + 1) * n_in_f) for ft in act_ft]
            )
            if act_ft
            else np.empty(0, dtype=int)
        )
        o_mask = np.array(
            [
                int(o_fids[k]) != fs
                and not (
                    face_s.plane_id >= 0
                    and cluster.faces[int(o_fids[k])].plane_id == face_s.plane_id
                )
                for k in range(n_s)
            ],
            dtype=bool,
        )
        idx_o_rows = np.nonzero(o_mask)[0]
        comb_pts = np.vstack(
            [
                tgt_all[idx_in_rows] if len(idx_in_rows) else np.empty((0, 3)),
                o_pts[idx_o_rows] if len(idx_o_rows) else np.empty((0, 3)),
            ]
        )
        if len(comb_pts) == 0:
            continue
        acc = np.zeros((len(comb_pts), n_in_f), dtype=dtype)
        for (ua, ub, va, vb, qo), e_q in zip(
            fine_quads_1f, e_quads, strict=True
        ):
            blk = -2.0 * _eval_face_quad_block(
                comb_pts,
                face_s,
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                same_quad=False,
            )
            acc += blk @ e_q
        n_ir = len(idx_in_rows)
        if n_ir > 0:
            a_ii[idx_in_rows, col_sl] = acc[:n_ir]
        if len(idx_o_rows) > 0:
            k_oi[idx_o_rows, col_sl] = acc[n_ir:]

    k_io = np.zeros((n_inner, n_s), dtype=dtype)
    k_oo = np.zeros((n_s, n_s), dtype=dtype)
    off_s = 0
    for fi, ua, ub, va, vb, qo in q_o:
        nq = qo * qo
        face_s = cluster.faces[fi]
        col_sl = slice(off_s, off_s + nq)
        act_ft = [
            ft
            for ft in range(n_faces)
            if ft != fi
            and not (
                face_s.plane_id >= 0
                and cluster.faces[ft].plane_id == face_s.plane_id
            )
        ]
        if act_ft:
            idx_in_r = np.concatenate(
                [np.arange(ft * n_in_f, (ft + 1) * n_in_f) for ft in act_ft]
            )
            k_io[idx_in_r, col_sl] = -2.0 * _eval_face_quad_block(
                tgt_all[idx_in_r], face_s, ua, ub, va, vb, qo, pde, param
            )
        o_mask = np.array(
            [
                int(o_fids[k]) != fi
                and not (
                    face_s.plane_id >= 0
                    and cluster.faces[int(o_fids[k])].plane_id == face_s.plane_id
                )
                for k in range(n_s)
            ],
            dtype=bool,
        )
        if np.any(o_mask):
            k_oo[o_mask, col_sl] = -2.0 * _eval_face_quad_block(
                o_pts[o_mask], face_s, ua, ub, va, vb, qo, pde, param
            )
        off_s += nq

    # Prolongation P_core & weighted moment restriction WM_core on [0, r_tip]^2
    uc, wc = gl_panel(p_core, 0.0, r_tip)
    n_c_f = p_core * p_core
    n_c = n_faces * n_c_f
    wc_2d = np.outer(wc, wc).ravel()
    lu_c = barycentric_lagrange_matrix(uc, u_c_f)
    lv_c = barycentric_lagrange_matrix(uc, v_c_f)
    p_1f = (lu_c[:, :, None] * lv_c[:, None, :]).reshape(n_in_f, n_c_f)

    wm_1f = np.zeros((n_c_f, n_in_f), dtype=float)
    _, w_gl = gl_panel(p_shell, 0.0, 1.0)
    for (ua, ub, va, vb, _qo), e_q in zip(fine_quads_1f, e_quads, strict=True):
        uq = ua + (ub - ua) * u_gl
        vq = va + (vb - va) * u_gl
        wq = np.outer((ub - ua) * w_gl, (vb - va) * w_gl).ravel()
        uu, vv = np.meshgrid(uq, vq, indexing="ij")
        lu_q = barycentric_lagrange_matrix(uc, uu.ravel())
        lv_q = barycentric_lagrange_matrix(uc, vv.ravel())
        l_2d = (lu_q[:, :, None] * lv_q[:, None, :]).reshape(-1, n_c_f)
        wm_1f += (l_2d.T * wq[None, :]) @ e_q
    wm_1f = wm_1f / wc_2d[:, None]

    a_star = np.block([[a_ii, k_io], [k_oi, np.eye(n_s, dtype=dtype) + k_oo]])
    lu_star = lu_factor(a_star)
    p_full = np.zeros((n_inner + n_s, n_c + n_s), dtype=dtype)
    wm_full = np.zeros((n_c + n_s, n_inner + n_s), dtype=dtype)
    for f in range(n_faces):
        p_full[f * n_in_f : (f + 1) * n_in_f, f * n_c_f : (f + 1) * n_c_f] = p_1f
        wm_full[f * n_c_f : (f + 1) * n_c_f, f * n_in_f : (f + 1) * n_in_f] = (
            wm_1f
        )
    p_full[n_inner:, n_c:] = np.eye(n_s, dtype=dtype)
    wm_full[n_c:, n_inner:] = np.eye(n_s, dtype=dtype)

    r_base = wm_full @ lu_solve(lu_star, p_full)
    expand_rec = (lu_star, p_full, n_inner, n_in_f, fine_quads_1f, e_quads, q_o)
    return r_base, expand_rec


def _compress_cluster_3d(
    cluster: VertexCluster3D,
    p_shell: int,
    n_sub: int,
    edge_cuts: tuple[float, ...],
    pde: str,
    param: float,
    use_doubling: bool = True,
    p_core: int | None = None,
    l_rhs_exact: int = 0,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.25, 25.0),
    power_tol: float = 1e-6,
    power_outer_shells: int = 2,
) -> _Cluster3DCompression:
    """Compress one 3D cluster over ``n_sub`` dyadic levels in O(n_sub) time."""
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_faces = len(cluster.faces)
    pc = p_shell if p_core is None else p_core

    if cluster.kind == "smooth":
        quads = _cluster_shell_quads(
            "smooth", n_faces, 0.0, 1.0, "core", edge_cuts, p_shell, pc
        )
        n_per = sum(q[5] * q[5] for q in quads)
        eye = np.eye(n_per, dtype=dtype)
        return _Cluster3DCompression(
            r_loc=eye,
            m_base=eye,
            r_base=eye,
            p_step=eye,
            p_shell=p_shell,
            p_core=pc,
            n_c=n_per,
            n_s=0,
            n_per=n_per,
            n_fine_cluster=n_per,
            n_doubled=0,
            outer_quads=quads,
            recon_steps=[],
            q_pows=[],
            a_lap=None,
            n_deep=0,
            n_outer=0,
        )

    p_step, pw_step, n_c, n_s = _build_cluster_step_ops(
        cluster.kind, n_faces, p_shell, edge_cuts, p_core=pc
    )
    n_per = n_c + n_s
    n_fine_cluster = n_c + n_sub * n_s

    def _group_nodes(
        qs: Sequence[tuple[int, float, float, float, float, int]],
    ) -> np.ndarray:
        return np.vstack(
            [
                _eval_face_quad_nodes(
                    cluster.faces[fi], ua, ub, va, vb, qo
                )[0]
                for fi, ua, ub, va, vb, qo in qs
            ]
        )

    def _group_mat(
        q_t: Sequence[tuple[int, float, float, float, float, int]],
        q_s: Sequence[tuple[int, float, float, float, float, int]],
        pde_: str,
        param_: float,
        same_group: bool = False,
        diff_only: bool = False,
    ) -> np.ndarray:
        dt = np.complex128 if pde_ == "helmholtz" else np.float64
        pt_t = _group_nodes(q_t)
        t_offs: list[int] = []
        t_cur = 0
        for _, _, _, _, _, qo in q_t:
            t_offs.append(t_cur)
            t_cur += qo * qo
        s_offs: list[int] = []
        s_cur = 0
        for _, _, _, _, _, qo in q_s:
            s_offs.append(s_cur)
            s_cur += qo * qo
        mat = np.zeros((t_cur, s_cur), dtype=dt)
        t_planes = [cluster.faces[fi].plane_id for fi, _, _, _, _, _ in q_t]
        for j, (fs, ua, ub, va, vb, qo_s) in enumerate(q_s):
            face_s = cluster.faces[fs]
            col_sl = slice(s_offs[j], s_offs[j] + qo_s * qo_s)
            if same_group and face_s.plane_id < 0:
                row_sl = slice(t_offs[j], t_offs[j] + qo_s * qo_s)
                mat[row_sl, col_sl] = _eval_face_quad_block(
                    pt_t[row_sl],
                    face_s,
                    ua,
                    ub,
                    va,
                    vb,
                    qo_s,
                    pde_,
                    param_,
                    same_quad=True,
                    diff_only=diff_only,
                )
            active_rows: list[int] = []
            for i, tp in enumerate(t_planes):
                if same_group and i == j:
                    continue
                if face_s.plane_id >= 0 and tp == face_s.plane_id:
                    continue
                active_rows.append(i)
            if active_rows:
                idx_pts = np.concatenate(
                    [
                        np.arange(t_offs[i], t_offs[i] + q_t[i][5] * q_t[i][5])
                        for i in active_rows
                    ]
                )
                mat[idx_pts, col_sl] = _eval_face_quad_block(
                    pt_t[idx_pts],
                    face_s,
                    ua,
                    ub,
                    va,
                    vb,
                    qo_s,
                    pde_,
                    param_,
                    same_quad=False,
                    diff_only=diff_only,
                )
        return mat

    # Opt-in power-band terminal core path (strictly isolated from default RCIP)
    if basis == "power_band":
        if cluster.kind == "edge" and n_faces == 2:
            from volumential.fmm.corner_power_band import (
                CornerOptions,
                build_power_band_corner_operator,
            )

            dihed, ratio_e = _edge_cluster_dihedral_and_ratio(cluster)
            pb_e_blk = build_power_band_corner_operator(
                dihed,
                CornerOptions(
                    basis="power_band",
                    band=(0.5, 50.0),
                    power_tol=max(power_tol, 1e-12),
                    kind="dirichlet",
                    n_coarse=p_shell,
                    outer_shells=2,
                ),
                panel_ordering="rcip_3d",
                aspect_ratio=ratio_e,
            )
            r_2d = pb_e_blk.compressed_inverse.astype(dtype)
            # Lift 2D [C0, C1, B0, B1] across-edge R along smooth edge axis v
            r_pb_e = np.kron(r_2d, np.eye(p_shell, dtype=dtype))
            m_e = max(0, int(power_outer_shells))
            if len(edge_cuts) > 2:
                r_seam = 0.5 * edge_cuts[1]
                r_cur_e = r_pb_e.copy()
                rad_e = 0.5 * r_seam * (2.0 ** (-m_e))
                for _ in range(m_e):
                    q_c = _cluster_shell_quads(
                        "edge", n_faces, 0.0, rad_e, "core", edge_cuts, p_shell, pc
                    )
                    q_b = _cluster_shell_quads(
                        "edge",
                        n_faces,
                        rad_e,
                        2.0 * rad_e,
                        "shell",
                        edge_cuts,
                        p_shell,
                        pc,
                    )
                    q_o = _cluster_shell_quads(
                        "edge",
                        n_faces,
                        2.0 * rad_e,
                        4.0 * rad_e,
                        "shell",
                        edge_cuts,
                        p_shell,
                        pc,
                    )
                    q_cb = q_c + q_b
                    a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
                    b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
                    d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                        q_o, q_o, pde, param, same_group=True
                    )
                    r_cur_e, _ = schur_rcip_step(
                        r_cur_e, a_k, b_k, d_k, p_step, pw_step
                    )
                    rad_e *= 2.0
                r_seam_c = pw_step @ r_cur_e @ p_step
                seam_cuts = [0.5 * c for c in edge_cuts] + [1.0]
                q_inner_s = [
                    (f, 0.0, seam_cuts[1], 0.0, 1.0, pc) for f in range(n_faces)
                ]
                q_outer_s = [
                    (f, ca, cb, 0.0, 1.0, p_shell)
                    for f in range(n_faces)
                    for ca, cb in pairwise(seam_cuts[1:])
                ]
                outer_quads_e = q_inner_s + q_outer_s
                n_o_tot = sum(q[5] * q[5] for q in q_outer_s)
                a_ext = -2.0 * _group_mat(
                    q_inner_s, q_outer_s, pde, param, same_group=False
                )
                b_ext = -2.0 * _group_mat(
                    q_outer_s, q_inner_s, pde, param, same_group=False
                )
                d_ext = np.eye(n_o_tot, dtype=dtype) - 2.0 * _group_mat(
                    q_outer_s, q_outer_s, pde, param, same_group=True
                )
                ra_e = r_seam_c @ a_ext
                lu_se = lu_factor(d_ext - b_ext @ ra_e)
                x2_e = lu_solve(
                    lu_se,
                    np.hstack(
                        [-(b_ext @ r_seam_c), np.eye(n_o_tot, dtype=dtype)]
                    ),
                )
                x2_1e = x2_e[:, :n_c]
                x2_2e = x2_e[:, n_c:]
                r_ext = np.block(
                    [[r_seam_c - ra_e @ x2_1e, -ra_e @ x2_2e], [x2_1e, x2_2e]]
                )
                return _Cluster3DCompression(
                    r_loc=r_ext,
                    m_base=np.eye(n_per, dtype=dtype),
                    r_base=r_pb_e,
                    p_step=p_step,
                    p_shell=p_shell,
                    p_core=pc,
                    n_c=n_c,
                    n_s=n_o_tot,
                    n_per=n_c + n_o_tot,
                    n_fine_cluster=n_c + (m_e + 2) * n_s + n_o_tot,
                    n_doubled=0,
                    outer_quads=outer_quads_e,
                    recon_steps=[],
                    q_pows=[],
                    a_lap=None,
                    n_deep=0,
                    n_outer=m_e,
                )

            r_cur_e = r_pb_e.copy()
            rad_e = 0.5 * (2.0 ** (-m_e))
            for _ in range(m_e):
                q_c = _cluster_shell_quads(
                    "edge", n_faces, 0.0, rad_e, "core", edge_cuts, p_shell, pc
                )
                q_b = _cluster_shell_quads(
                    "edge",
                    n_faces,
                    rad_e,
                    2.0 * rad_e,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_o = _cluster_shell_quads(
                    "edge",
                    n_faces,
                    2.0 * rad_e,
                    4.0 * rad_e,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_cb = q_c + q_b
                a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
                b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
                d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                    q_o, q_o, pde, param, same_group=True
                )
                r_cur_e, _ = schur_rcip_step(
                    r_cur_e, a_k, b_k, d_k, p_step, pw_step
                )
                rad_e *= 2.0
            outer_quads_e = _cluster_shell_quads(
                "edge", n_faces, 0.0, 0.5, "core", edge_cuts, p_shell, pc
            ) + _cluster_shell_quads(
                "edge", n_faces, 0.5, 1.0, "shell", edge_cuts, p_shell, pc
            )
            return _Cluster3DCompression(
                r_loc=r_cur_e,
                m_base=np.eye(n_per, dtype=dtype),
                r_base=r_pb_e,
                p_step=p_step,
                p_shell=p_shell,
                p_core=pc,
                n_c=n_c,
                n_s=n_s,
                n_per=n_per,
                n_fine_cluster=n_c + (m_e + 1) * n_s,
                n_doubled=0,
                outer_quads=outer_quads_e,
                recon_steps=[],
                q_pows=[],
                a_lap=None,
                n_deep=0,
                n_outer=m_e,
            )

        if cluster.kind == "vertex":
            m_v = max(0, int(power_outer_shells))
            h0_pb = 0.5 * (2.0 ** (-m_v))
            r_base_pb, exp_rec_pb = _build_3d_vertex_power_band_base(
                cluster,
                p_shell,
                pc,
                edge_cuts,
                r_tip=h0_pb,
                pde=pde,
                param=param,
                power_band=power_band,
                power_tol=power_tol,
            )
            r_cur_v = r_base_pb.copy()
            recon_v: list[tuple[np.ndarray, np.ndarray, float, float]] = []
            rad_v = h0_pb
            for _ in range(m_v):
                q_c = _cluster_shell_quads(
                    "vertex", n_faces, 0.0, rad_v, "core", edge_cuts, p_shell, pc
                )
                q_b = _cluster_shell_quads(
                    "vertex",
                    n_faces,
                    rad_v,
                    2.0 * rad_v,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_o = _cluster_shell_quads(
                    "vertex",
                    n_faces,
                    2.0 * rad_v,
                    4.0 * rad_v,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_cb = q_c + q_b
                a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
                b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
                d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                    q_o, q_o, pde, param, same_group=True
                )
                r_cur_v, x2_v = schur_rcip_step(
                    r_cur_v, a_k, b_k, d_k, p_step, pw_step
                )
                recon_v.append((x2_v, a_k, 2.0 * rad_v, 4.0 * rad_v))
                rad_v *= 2.0
            outer_quads_v = _cluster_shell_quads(
                "vertex", n_faces, 0.0, 0.5, "core", edge_cuts, p_shell, pc
            ) + _cluster_shell_quads(
                "vertex", n_faces, 0.5, 1.0, "shell", edge_cuts, p_shell, pc
            )
            n_inner_pb = int(exp_rec_pb[2])
            return _Cluster3DCompression(
                r_loc=r_cur_v,
                m_base=np.eye(n_per, dtype=dtype),
                r_base=r_base_pb,
                p_step=p_step,
                p_shell=p_shell,
                p_core=pc,
                n_c=n_c,
                n_s=n_s,
                n_per=n_per,
                n_fine_cluster=n_inner_pb + (m_v + 1) * n_s,
                n_doubled=0,
                outer_quads=outer_quads_v,
                recon_steps=recon_v,
                q_pows=[],
                a_lap=None,
                n_deep=0,
                n_outer=m_v,
                pw_step=pw_step,
                pb_tip_h0=h0_pb,
                pb_vertex_expand=exp_rec_pb,
            )

    # Determine scale-invariant deep levels vs outer non-Laplace/curved levels
    is_scale_inv = cluster.scale_invariant and cluster.kind == "vertex"
    if is_scale_inv:
        g0 = cluster.faces[0].flat_geom
        phys_l = float(np.linalg.norm(g0[1])) if g0 is not None else 0.5
        if pde == "laplace":
            n_outer = 0
        else:
            r_split = 1e-6 / max(param * max(phys_l, 1e-12), 1e-12)
            n_outer = max(2, min(n_sub - 1, math.ceil(-math.log2(r_split))))
    else:
        n_outer = n_sub - 1
    n_deep = (n_sub - 1) - n_outer

    h0 = 2.0 ** (-n_sub)
    recon_steps: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    recon_full: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
        ]
    ] = []
    q_pows: list[RedhefferScattering] = []
    a_lap_t: np.ndarray | None = None
    b_lap_t: np.ndarray | None = None
    d_lap_t: np.ndarray | None = None
    n_doubled = 0

    if is_scale_inv:
        q_c0 = _cluster_shell_quads(
            cluster.kind, n_faces, 0.0, 0.25, "core", edge_cuts, p_shell, pc
        )
        q_b0 = _cluster_shell_quads(
            cluster.kind, n_faces, 0.25, 0.5, "shell", edge_cuts, p_shell, pc
        )
        q_o0 = _cluster_shell_quads(
            cluster.kind, n_faces, 0.5, 1.0, "shell", edge_cuts, p_shell, pc
        )
        q_cb0 = q_c0 + q_b0
        d_cb_lap = _group_mat(q_cb0, q_cb0, "laplace", 0.0, same_group=True)
        a_lap_t = (
            -2.0 * _group_mat(q_cb0, q_o0, "laplace", 0.0, same_group=False)
        ).astype(dtype)
        b_lap_t = (
            -2.0 * _group_mat(q_o0, q_cb0, "laplace", 0.0, same_group=False)
        ).astype(dtype)
        d_lap_t = (
            np.eye(n_s)
            - 2.0 * _group_mat(q_o0, q_o0, "laplace", 0.0, same_group=True)
        ).astype(dtype)

        m_base = (np.eye(n_per) - 2.0 * d_cb_lap).astype(dtype)
        if pde != "laplace" and n_deep == 0:
            q_cb_h0 = _cluster_shell_quads(
                cluster.kind, n_faces, 0.0, h0, "core", edge_cuts, p_shell, pc
            ) + _cluster_shell_quads(
                cluster.kind, n_faces, h0, 2.0 * h0, "shell", edge_cuts, p_shell, pc
            )
            m_base = m_base - 2.0 * _group_mat(
                q_cb_h0, q_cb_h0, pde, param, same_group=True, diff_only=True
            )
        r_base = np.linalg.inv(m_base)

        if n_deep > 0 and use_doubling and n_deep >= 4:
            q_step = build_rcip_redheffer_step(
                a_lap_t, b_lap_t, d_lap_t, p_step, pw_step
            )
            max_b = math.floor(math.log2(n_deep)) + 1
            q_pows.append(q_step)
            for _ in range(max_b - 1):
                q_pows.append(redheffer_star(q_pows[-1], q_pows[-1]))
            q_acc: RedhefferScattering | None = None
            kk = n_deep
            bb = 0
            while kk > 0:
                if kk & 1:
                    q_acc = (
                        q_pows[bb]
                        if q_acc is None
                        else redheffer_star(q_acc, q_pows[bb])
                    )
                kk >>= 1
                bb += 1
            assert q_acc is not None
            r_cur = redheffer_apply(q_acc, r_base)
            n_doubled = n_deep
            rad = h0 * (2.0**n_deep)
        else:
            r_cur = r_base.copy()
            rad = h0
            for _ in range(n_deep):
                r_prev = r_cur.copy()
                r_cur, x2 = schur_rcip_step(
                    r_cur, a_lap_t, b_lap_t, d_lap_t, p_step, pw_step
                )
                recon_steps.append((x2, a_lap_t, 2.0 * rad, 4.0 * rad))
                recon_full.append(
                    (
                        r_prev,
                        r_cur.copy(),
                        a_lap_t,
                        b_lap_t,
                        d_lap_t,
                        2.0 * rad,
                        4.0 * rad,
                    )
                )
                rad *= 2.0

        for _ in range(n_outer):
            q_c = _cluster_shell_quads(
                cluster.kind, n_faces, 0.0, rad, "core", edge_cuts, p_shell, pc
            )
            q_b = _cluster_shell_quads(
                cluster.kind,
                n_faces,
                rad,
                2.0 * rad,
                "shell",
                edge_cuts,
                p_shell,
                pc,
            )
            q_o = _cluster_shell_quads(
                cluster.kind,
                n_faces,
                2.0 * rad,
                4.0 * rad,
                "shell",
                edge_cuts,
                p_shell,
                pc,
            )
            q_cb = q_c + q_b
            a_k = a_lap_t - 2.0 * _group_mat(
                q_cb, q_o, pde, param, same_group=False, diff_only=True
            )
            b_k = b_lap_t - 2.0 * _group_mat(
                q_o, q_cb, pde, param, same_group=False, diff_only=True
            )
            d_k = d_lap_t - 2.0 * _group_mat(
                q_o, q_o, pde, param, same_group=True, diff_only=True
            )
            r_prev = r_cur.copy()
            r_cur, x2 = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
            recon_steps.append((x2, a_k, 2.0 * rad, 4.0 * rad))
            recon_full.append(
                (
                    r_prev,
                    r_cur.copy(),
                    a_k,
                    b_k,
                    d_k,
                    2.0 * rad,
                    4.0 * rad,
                )
            )
            rad *= 2.0
    else:
        # Finite-length edge strip or curved vertex:
        # For kind == "edge", stop 1D across-edge recursion at r_seam = 0.5*c1
        # (matching adjacent vertex edge_cuts) and keep the outer edge_cuts
        # strips uncompressed in outer_quads so the edge-vertex seam matches!
        if cluster.kind == "edge" and len(edge_cuts) > 2:
            # Compress deep across-edge levels from h0 to r_seam = 0.5*edge_cuts[1]
            r_seam = 0.5 * edge_cuts[1]
            n_edge_deep = max(2, n_sub - round(-math.log2(r_seam)))
            h0_e = r_seam * (2.0 ** (-n_edge_deep))
            q_c0 = _cluster_shell_quads(
                "edge", n_faces, 0.0, h0_e, "core", edge_cuts, p_shell, pc
            )
            q_b0 = _cluster_shell_quads(
                "edge", n_faces, h0_e, 2.0 * h0_e, "shell", edge_cuts, p_shell, pc
            )
            q_cb0 = q_c0 + q_b0
            m_base = np.eye(n_per, dtype=dtype) - 2.0 * _group_mat(
                q_cb0, q_cb0, pde, param, same_group=True
            )
            r_base = np.linalg.inv(m_base)
            r_cur = r_base.copy()
            rad = h0_e
            for _ in range(n_edge_deep - 1):
                q_c = _cluster_shell_quads(
                    "edge", n_faces, 0.0, rad, "core", edge_cuts, p_shell, pc
                )
                q_b = _cluster_shell_quads(
                    "edge", n_faces, rad, 2.0 * rad, "shell", edge_cuts, p_shell, pc
                )
                q_o = _cluster_shell_quads(
                    "edge",
                    n_faces,
                    2.0 * rad,
                    4.0 * rad,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_cb = q_c + q_b
                a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
                b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
                d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                    q_o, q_o, pde, param, same_group=True
                )
                r_cur, _ = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
                rad *= 2.0
            # Now compress [0, 0.5*r_seam] U [0.5*r_seam, r_seam] onto [0, r_seam]
            # and couple directly with remaining outer cuts [r_seam, ..., 0.5, 1.0].
            r_seam_c = pw_step @ r_cur @ p_step
            seam_cuts = [0.5 * c for c in edge_cuts] + [1.0]
            q_inner_s = [
                (f, 0.0, seam_cuts[1], 0.0, 1.0, pc) for f in range(n_faces)
            ]
            q_outer_s = [
                (f, ca, cb, 0.0, 1.0, p_shell)
                for f in range(n_faces)
                for ca, cb in pairwise(seam_cuts[1:])
            ]
            outer_quads = q_inner_s + q_outer_s
            n_o_tot = sum(q[5] * q[5] for q in q_outer_s)
            a_ext = -2.0 * _group_mat(
                q_inner_s, q_outer_s, pde, param, same_group=False
            )
            b_ext = -2.0 * _group_mat(
                q_outer_s, q_inner_s, pde, param, same_group=False
            )
            d_ext = np.eye(n_o_tot, dtype=dtype) - 2.0 * _group_mat(
                q_outer_s, q_outer_s, pde, param, same_group=True
            )
            # Block inverse of [[R_seam_c^{-1}, a_ext], [b_ext, d_ext]] via Schur!
            ra_e = r_seam_c @ a_ext
            lu_se = lu_factor(d_ext - b_ext @ ra_e)
            x2_e = lu_solve(
                lu_se,
                np.hstack([-(b_ext @ r_seam_c), np.eye(n_o_tot, dtype=dtype)]),
            )
            x2_1e = x2_e[:, :n_c]
            x2_2e = x2_e[:, n_c:]
            r_ext = np.block(
                [[r_seam_c - ra_e @ x2_1e, -ra_e @ x2_2e], [x2_1e, x2_2e]]
            )
            return _Cluster3DCompression(
                r_loc=r_ext,
                m_base=m_base,
                r_base=r_base,
                p_step=p_step,
                p_shell=p_shell,
                p_core=pc,
                n_c=n_c,
                n_s=n_o_tot,
                n_per=n_c + n_o_tot,
                n_fine_cluster=n_c + n_edge_deep * n_s + n_o_tot,
                n_doubled=0,
                outer_quads=outer_quads,
                recon_steps=[],
                q_pows=[],
                a_lap=None,
                n_deep=0,
                n_outer=n_edge_deep - 1,
            )

        q_c0 = _cluster_shell_quads(
            cluster.kind, n_faces, 0.0, h0, "core", edge_cuts, p_shell, pc
        )
        q_b0 = _cluster_shell_quads(
            cluster.kind, n_faces, h0, 2.0 * h0, "shell", edge_cuts, p_shell, pc
        )
        q_cb0 = q_c0 + q_b0
        m_base = np.eye(n_per, dtype=dtype) - 2.0 * _group_mat(
            q_cb0, q_cb0, pde, param, same_group=True
        )
        r_base = np.linalg.inv(m_base)
        r_cur = r_base.copy()
        rad = h0
        for _ in range(n_sub - 1):
            q_c = _cluster_shell_quads(
                cluster.kind, n_faces, 0.0, rad, "core", edge_cuts, p_shell, pc
            )
            q_b = _cluster_shell_quads(
                cluster.kind,
                n_faces,
                rad,
                2.0 * rad,
                "shell",
                edge_cuts,
                p_shell,
                pc,
            )
            q_o = _cluster_shell_quads(
                cluster.kind,
                n_faces,
                2.0 * rad,
                4.0 * rad,
                "shell",
                edge_cuts,
                p_shell,
                pc,
            )
            q_cb = q_c + q_b
            a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
            b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
            d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                q_o, q_o, pde, param, same_group=True
            )
            r_prev = r_cur.copy()
            r_cur, x2 = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
            recon_steps.append((x2, a_k, 2.0 * rad, 4.0 * rad))
            recon_full.append(
                (
                    r_prev,
                    r_cur.copy(),
                    a_k,
                    b_k,
                    d_k,
                    2.0 * rad,
                    4.0 * rad,
                )
            )
            rad *= 2.0

    n_deep_eff = n_deep if n_doubled > 0 else 0
    n_outer_eff = n_outer if n_doubled > 0 else (n_sub - 1)
    rhs_lvls_out: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[Any, Any],
            float,
            float,
        ]
    ] = []
    r_rhs_base_out: np.ndarray | None = None
    r_rhs_rad_out = 1.0
    l_rhs_use = (
        min(int(l_rhs_exact), len(recon_full) + n_deep_eff)
        if (cluster.kind == "vertex" and l_rhs_exact > 0 and n_sub >= 3)
        else 0
    )
    if l_rhs_use > 0:
        n_rec_f = len(recon_full)

        def _eval_red_r(m_lvl: int) -> np.ndarray:
            if m_lvl == 0:
                return r_base
            q_acc_m: RedhefferScattering | None = None
            kk_m = m_lvl
            bb_m = 0
            while kk_m > 0:
                if kk_m & 1:
                    q_acc_m = (
                        q_pows[bb_m]
                        if q_acc_m is None
                        else redheffer_star(q_acc_m, q_pows[bb_m])
                    )
                kk_m >>= 1
                bb_m += 1
            assert q_acc_m is not None
            return redheffer_apply(q_acc_m, r_base)

        for k_r in range(l_rhs_use):
            if k_r < n_rec_f:
                r_in_k, r_k, a_k, b_k, d_k, r_in_s, r_out_s = recon_full[
                    n_rec_f - 1 - k_r
                ]
            else:
                assert (
                    a_lap_t is not None
                    and b_lap_t is not None
                    and d_lap_t is not None
                )
                m_rem = n_deep_eff - (k_r - n_rec_f)
                r_k = _eval_red_r(m_rem)
                r_in_k = _eval_red_r(m_rem - 1)
                a_k, b_k, d_k = a_lap_t, b_lap_t, d_lap_t
                r_in_s = 2.0 ** (-k_r - 1)
                r_out_s = 2.0 ** (-k_r)
            r_in_a = r_in_k @ a_k
            s_lu = lu_factor(d_k - b_k @ r_in_a)
            rhs_lvls_out.append((r_k, r_in_a, b_k, a_k, s_lu, r_in_s, r_out_s))
            r_rhs_base_out = r_in_k
        r_rhs_rad_out = float(2.0 ** (-l_rhs_use))

    outer_quads = _cluster_shell_quads(
        cluster.kind, n_faces, 0.0, 0.5, "core", edge_cuts, p_shell, pc
    ) + _cluster_shell_quads(
        cluster.kind, n_faces, 0.5, 1.0, "shell", edge_cuts, p_shell, pc
    )
    return _Cluster3DCompression(
        r_loc=r_cur,
        m_base=m_base,
        r_base=r_base,
        p_step=p_step,
        p_shell=p_shell,
        p_core=pc,
        n_c=n_c,
        n_s=n_s,
        n_per=n_per,
        n_fine_cluster=n_fine_cluster,
        n_doubled=n_doubled,
        outer_quads=outer_quads,
        recon_steps=recon_steps,
        q_pows=q_pows,
        a_lap=a_lap_t,
        n_deep=n_deep_eff,
        n_outer=n_outer_eff,
        pw_step=pw_step,
        rhs_schur_levels=tuple(rhs_lvls_out),
        r_rhs_base=r_rhs_base_out,
        r_rhs_rad=r_rhs_rad_out,
    )


def solve_3d_vertex_recursive_rcip(
    domain: RecursiveVertexDomain3D,
    pde: str = "laplace",
    param: float = 0.0,
    p_shell: int = 6,
    p_core: int | None = None,
    n_sub: int = 16,
    use_doubling: bool = True,
    reuse_congruent_clusters: bool = True,
    near_vertex_target: np.ndarray | None = None,
    rtol: float = 1e-13,
    *,
    l_rhs_exact: int = 4,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.25, 25.0),
    power_tol: float = 1e-6,
    power_outer_shells: int = 2,
) -> RecursiveRCIP3DVertexResult:
    """Solve a 3D vertex/edge Dirichlet BIE via true level-by-level recursive RCIP.

    Compresses every local vertex/edge cluster shell-by-shell over ``n_sub``
    dyadic levels in :math:`O(n_{\\mathrm{sub}})` (or
    :math:`O(\\log n_{\\mathrm{sub}})` via Redheffer star-product doubling on
    flat Laplace and deep Yukawa/Helmholtz sub-levels), or with opt-in
    ``basis="power_band"`` using a transverse power-band core on 3D edge
    clusters and a radial power-band core wrapped in ``power_outer_shells``
    L-shells on 3D vertex clusters.

    Parameters:
        domain: :class:`RecursiveVertexDomain3D` (cube, skewed tetrahedron,
            Fichera, or ball octant).
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        p_shell: Gauss-Legendre order per recursive L-shell sub-quad.
        p_core: Optional Gauss-Legendre order on the inner core quads ``C_k``
            (defaults to ``p_shell`` so the two-level prolongation/restriction
            identity ``PW @ P = I`` holds to machine precision).
        n_sub: Number of dyadic recursive refinement levels (``>= 2``).
        use_doubling: Enable exact Redheffer binary squaring on deep
            scale-invariant levels.
        reuse_congruent_clusters: Reuse local recursive compression across
            isometric vertex/edge clusters.
        near_vertex_target: Optional override for the close-to-vertex target.
        rtol: GMRES relative tolerance.
        l_rhs_exact: Number of top dyadic vertex levels using exact multilevel
            boundary-data Schur RHS compression before smooth coarse
            prolongation (default ``4``).
        basis: Local terminal cluster basis: ``"dyadic_rcip"`` (default,
            recommended for 3D vertices) or ``"power_band"`` (opt-in
            transverse/radial fixed-band-of-powers terminal block).
        power_band: Radial power range ``(beta_min, beta_max)`` for 3D vertex
            power-band cores (default ``(0.25, 25.0)``, covering convex cube,
            skewed tetrahedra, and re-entrant Fichera exponents).
        power_tol: Truncation tolerance for ``basis="power_band"`` (default
            ``1e-6``).
        power_outer_shells: Number of outer dyadic shells wrapped around the
            terminal power-band block (default ``2``).

    Returns:
        :class:`RecursiveRCIP3DVertexResult` with accuracy, compression, and
        timing data.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pc_eff = p_shell if p_core is None else p_core
    t0 = time.perf_counter()

    cache: dict[str, _Cluster3DCompression] = {}
    comps: list[_Cluster3DCompression] = []
    for cl in domain.clusters:
        if cl.kind == "vertex":
            cl_pc = pc_eff
        elif cl.kind == "smooth":
            cl_pc = max(p_shell + 3, 9)
        else:
            cl_pc = p_shell
        if reuse_congruent_clusters and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            comp = _compress_cluster_3d(
                cl,
                p_shell=p_shell,
                n_sub=n_sub,
                edge_cuts=domain.edge_cuts,
                pde=pde,
                param=param,
                use_doubling=use_doubling,
                p_core=cl_pc,
                l_rhs_exact=l_rhs_exact,
                basis=basis,
                power_band=power_band,
                power_tol=power_tol,
                power_outer_shells=power_outer_shells,
            )
            comps.append(comp)
            if reuse_congruent_clusters:
                cache[cl.congruence_key] = comp
    local_setup_time = time.perf_counter() - t0

    # Enumerate outer buffered-shell nodes across all clusters
    n_clusters = len(domain.clusters)
    offsets: list[int] = []
    cluster_pts: list[np.ndarray] = []
    quad_offsets: list[int] = []
    quad_sizes: list[int] = []
    quad_planes: list[int] = []
    quad_cluster_id: list[int] = []
    cur_off = 0
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        offsets.append(cur_off)
        pts_list: list[np.ndarray] = []
        for fi, ua, ub, va, vb, qo in comp.outer_quads:
            pts_list.append(
                _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)[0]
            )
            quad_offsets.append(cur_off)
            quad_sizes.append(qo * qo)
            quad_planes.append(cl.faces[fi].plane_id)
            quad_cluster_id.append(cid)
            cur_off += qo * qo
        cluster_pts.append(np.vstack(pts_list))
    n_outer_shell = cur_off
    n_coarse = sum(cp.p_coarse * cp.p_coarse for cp in domain.coarse_patches)
    n_fine = sum(c.n_fine_cluster for c in comps)

    # Assemble off-cluster complementary coupling K_circ
    all_pts = np.vstack(cluster_pts)
    n_quads_tot = len(quad_planes)
    k_circ = np.zeros((n_outer_shell, n_outer_shell), dtype=dtype)

    for cj, (cl_s, comp_s) in enumerate(zip(domain.clusters, comps, strict=True)):
        col_cur = offsets[cj]
        for fs, ua, ub, va, vb, qo_s in comp_s.outer_quads:
            face_s = cl_s.faces[fs]
            n_col = qo_s * qo_s
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active_q = [
                qi
                for qi in range(n_quads_tot)
                if quad_cluster_id[qi] != cj
                and not (face_s.plane_id >= 0 and quad_planes[qi] == face_s.plane_id)
            ]
            if not active_q:
                continue
            idx_rows = np.concatenate(
                [
                    np.arange(quad_offsets[qi], quad_offsets[qi] + quad_sizes[qi])
                    for qi in active_q
                ]
            )
            blk = _eval_face_quad_block(
                all_pts[idx_rows],
                face_s,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
            )
            k_circ[idx_rows, col_sl] = -2.0 * blk

    setup_time = time.perf_counter() - t0

    def _matvec(v: np.ndarray) -> np.ndarray:
        v_r = np.empty_like(v)
        for cid, comp in enumerate(comps):
            sl = slice(offsets[cid], offsets[cid] + comp.n_per)
            v_r[sl] = comp.r_loc @ v[sl]
        return v + k_circ @ v_r

    linop_cls: Any = LinearOperator
    linop = linop_cls(
        (n_outer_shell, n_outer_shell), matvec=_matvec, dtype=dtype
    )
    rhs = -2.0 * free_space_green_3d(
        all_pts, domain.exterior_source, pde=pde, param=param
    ).astype(dtype, copy=False)

    def _eval_g_cluster(
        cl_ref: VertexCluster3D,
        qs_ref: Sequence[tuple[int, float, float, float, float, int]],
    ) -> np.ndarray:
        pts_q = np.vstack(
            [
                _eval_face_quad_nodes(
                    cl_ref.faces[fi], ua, ub, va, vb, qo
                )[0]
                for fi, ua, ub, va, vb, qo in qs_ref
            ]
        )
        return (
            -2.0
            * free_space_green_3d(
                pts_q, domain.exterior_source, pde=pde, param=param
            )
        ).astype(dtype, copy=False)

    sig0_outer: list[np.ndarray] = []
    unforced_stacks: list[list[tuple[np.ndarray, np.ndarray]] | None] = []
    g_bases: list[np.ndarray | None] = []
    any_exact_rhs = False
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        sl_c = slice(offsets[cid], offsets[cid] + comp.n_per)
        if not comp.rhs_schur_levels:
            sig0_outer.append(comp.r_loc @ rhs[sl_c])
            unforced_stacks.append(None)
            g_bases.append(None)
            continue
        assert comp.r_rhs_base is not None and comp.pw_step is not None
        any_exact_rhs = True
        n_f_c = len(cl.faces)
        r_b = float(comp.r_rhs_rad)
        q_cb_b = _cluster_shell_quads(
            cl.kind,
            n_f_c,
            0.0,
            0.5 * r_b,
            "core",
            domain.edge_cuts,
            comp.p_shell,
            comp.p_core,
        ) + _cluster_shell_quads(
            cl.kind,
            n_f_c,
            0.5 * r_b,
            r_b,
            "shell",
            domain.edge_cuts,
            comp.p_shell,
            comp.p_core,
        )
        g_b = _eval_g_cluster(cl, q_cb_b)
        sig_in_0 = comp.r_rhs_base @ g_b
        l_use_c = len(comp.rhs_schur_levels)
        unforced_c: list[tuple[np.ndarray, np.ndarray]] = [
            (np.empty(0), np.empty(0))
        ] * l_use_c
        for k_r in range(l_use_c - 1, -1, -1):
            _r_k, r_in_a_k, b_k, _a_k, s_lu_k, r_in_s, r_out_s = (
                comp.rhs_schur_levels[k_r]
            )
            q_ok = _cluster_shell_quads(
                cl.kind,
                n_f_c,
                r_in_s,
                r_out_s,
                "shell",
                domain.edge_cuts,
                comp.p_shell,
                comp.p_core,
            )
            g_ok = _eval_g_cluster(cl, q_ok)
            sig_ok = lu_solve(s_lu_k, g_ok - b_k @ sig_in_0)
            sig_c_parent = comp.pw_step @ (sig_in_0 - r_in_a_k @ sig_ok)
            unforced_c[k_r] = (sig_c_parent, sig_ok)
            sig_in_0 = np.concatenate([sig_c_parent, sig_ok])
        sig0_outer.append(sig_in_0)
        unforced_stacks.append(unforced_c)
        g_bases.append(g_b)

    t1 = time.perf_counter()
    iters = [0]

    def _cb(_: float) -> None:
        iters[0] += 1

    if any_exact_rhs:
        sig0_all = np.concatenate(sig0_outer)
        rhs_corr = -(k_circ @ sig0_all)
        if float(np.linalg.norm(rhs_corr)) == 0.0:
            tilde_corr = np.zeros(n_outer_shell, dtype=dtype)
            info = 0
        else:
            tilde_corr, info = gmres(
                linop,
                rhs_corr,
                rtol=rtol,
                atol=0.0,
                restart=min(60, n_outer_shell),
                callback=_cb,
                callback_type="pr_norm",
            )
        if info != 0:
            raise RuntimeError(
                f"3D recursive vertex RCIP GMRES failed on {domain.name} "
                f"(info={info})"
            )
        tilde = rhs + tilde_corr
        sig_outer = [
            sig0_outer[cid]
            + comp.r_loc @ tilde_corr[offsets[cid] : offsets[cid] + comp.n_per]
            for cid, comp in enumerate(comps)
        ]
    else:
        tilde, info = gmres(
            linop,
            rhs,
            rtol=rtol,
            atol=0.0,
            restart=min(60, n_outer_shell),
            callback=_cb,
            callback_type="pr_norm",
        )
        if info != 0:
            raise RuntimeError(
                f"3D recursive vertex RCIP GMRES failed on {domain.name} "
                f"(info={info})"
            )
        tilde_corr = tilde - rhs
        sig_outer = [
            comp.r_loc @ tilde[offsets[cid] : offsets[cid] + comp.n_per]
            for cid, comp in enumerate(comps)
        ]
    solve_time = time.perf_counter() - t1

    x_near = (
        domain.near_vertex_target
        if near_vertex_target is None
        else np.asarray(near_vertex_target, dtype=float)
    )
    targets = np.vstack([domain.interior_target, x_near])
    v_idx = domain.near_vertex_cluster_idx
    near_dist = float(np.linalg.norm(x_near - domain.clusters[v_idx].anchor))

    u_num = np.zeros(2, dtype=dtype)
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        if cid != v_idx:
            sig_c = sig_outer[cid]
            off_s = 0
            for fs, ua, ub, va, vb, qo in comp.outer_quads:
                n_q = qo * qo
                blk = _eval_face_quad_block(
                    targets,
                    cl.faces[fs],
                    ua,
                    ub,
                    va,
                    vb,
                    qo,
                    pde,
                    param,
                    nq_hi=28,
                )
                u_num += blk @ sig_c[off_s : off_s + n_q]
                off_s += n_q

    # Exact consistent downward reconstruction on target vertex cluster v_idx
    cl_v = domain.clusters[v_idx]
    comp_v = comps[v_idx]
    n_f_v = len(cl_v.faces)
    sl_v = slice(offsets[v_idx], offsets[v_idx] + comp_v.n_per)

    def _accumulate_shell(
        qs: Sequence[tuple[int, float, float, float, float, int]],
        sig_s: np.ndarray,
    ) -> None:
        off_s = 0
        for fs, ua, ub, va, vb, qo in qs:
            n_q = qo * qo
            blk = _eval_face_quad_block(
                targets,
                cl_v.faces[fs],
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                nq_hi=32,
            )
            u_num[:] += blk @ sig_s[off_s : off_s + n_q]
            off_s += n_q

    unforced_v = unforced_stacks[v_idx]
    g_base_v = g_bases[v_idx]
    l_rhs_v = len(comp_v.rhs_schur_levels) if unforced_v is not None else 0
    n_rec_v = len(comp_v.recon_steps)

    if l_rhs_v > 0:
        assert unforced_v is not None and g_base_v is not None
        t_extra = tilde_corr[sl_v].copy()
        for k_r in range(l_rhs_v):
            r_k, _r_in_a_k, _b_k, a_k, _s_lu_k, r_in_s, r_out_s = (
                comp_v.rhs_schur_levels[k_r]
            )
            _sig_c_0, sig_o_0 = unforced_v[k_r]
            sig_o = sig_o_0 + (r_k @ t_extra)[comp_v.n_c :]
            _accumulate_shell(
                _cluster_shell_quads(
                    cl_v.kind,
                    n_f_v,
                    r_in_s,
                    r_out_s,
                    "shell",
                    domain.edge_cuts,
                    comp_v.p_shell,
                    comp_v.p_core,
                ),
                sig_o,
            )
            t_extra = comp_v.p_step @ t_extra[: comp_v.n_c] - a_k @ sig_o
        t_cur = g_base_v + t_extra
    else:
        t_cur = tilde[sl_v].copy()

    if l_rhs_v < n_rec_v:
        for x2, a_k, r_in, r_out in reversed(
            comp_v.recon_steps[: n_rec_v - l_rhs_v]
        ):
            sig_o = x2 @ t_cur
            _accumulate_shell(
                _cluster_shell_quads(
                    cl_v.kind,
                    n_f_v,
                    r_in,
                    r_out,
                    "shell",
                    domain.edge_cuts,
                    comp_v.p_shell,
                    comp_v.p_core,
                ),
                sig_o,
            )
            t_cur = comp_v.p_step @ t_cur[: comp_v.n_c] - a_k @ sig_o

    deep_done_v = max(0, l_rhs_v - n_rec_v)
    deep_rem_v = max(0, comp_v.n_deep - deep_done_v)
    if comp_v.n_deep > 0:
        assert comp_v.a_lap is not None

        def _get_r_v(m_lvl: int) -> np.ndarray:
            if m_lvl == 0:
                return comp_v.r_base
            q_acc: RedhefferScattering | None = None
            kk = m_lvl
            bb = 0
            while kk > 0:
                if kk & 1:
                    q_acc = (
                        comp_v.q_pows[bb]
                        if q_acc is None
                        else redheffer_star(q_acc, comp_v.q_pows[bb])
                    )
                kk >>= 1
                bb += 1
            assert q_acc is not None
            return redheffer_apply(q_acc, comp_v.r_base)

        rad = 0.25 * (2.0 ** (-max(n_rec_v, l_rhs_v)))
        for step_i in range(deep_rem_v):
            m_rem = deep_rem_v - step_i
            r_use = _get_r_v(m_rem)
            sig_o = (r_use @ t_cur)[comp_v.n_c :]
            _accumulate_shell(
                _cluster_shell_quads(
                    cl_v.kind,
                    n_f_v,
                    2.0 * rad,
                    4.0 * rad,
                    "shell",
                    domain.edge_cuts,
                    comp_v.p_shell,
                    comp_v.p_core,
                ),
                sig_o,
            )
            t_cur = comp_v.p_step @ t_cur[: comp_v.n_c] - comp_v.a_lap @ sig_o
            rad *= 0.5
        sig_base = comp_v.r_base @ t_cur
        _accumulate_shell(
            _cluster_shell_quads(
                cl_v.kind,
                n_f_v,
                2.0 * rad,
                4.0 * rad,
                "shell",
                domain.edge_cuts,
                comp_v.p_shell,
                comp_v.p_core,
            ),
            sig_base[comp_v.n_c :],
        )
        _accumulate_shell(
            _cluster_shell_quads(
                cl_v.kind,
                n_f_v,
                0.0,
                2.0 * rad,
                "core",
                domain.edge_cuts,
                comp_v.p_shell,
                comp_v.p_core,
            ),
            sig_base[: comp_v.n_c],
        )
    elif comp_v.pb_vertex_expand is not None:
        (
            lu_star_v,
            p_full_v,
            n_in_v,
            n_in_f_v,
            fine_q_1f_v,
            e_q_v,
            q_o_v,
        ) = comp_v.pb_vertex_expand
        sol_pb_v = lu_solve(lu_star_v, p_full_v @ t_cur)
        _accumulate_shell(q_o_v, sol_pb_v[n_in_v:])
        for fs in range(n_f_v):
            y_face = sol_pb_v[fs * n_in_f_v : (fs + 1) * n_in_f_v]
            for (ua, ub, va, vb, qo), e_q in zip(
                fine_q_1f_v, e_q_v, strict=True
            ):
                sig_q = e_q @ y_face
                blk = _eval_face_quad_block(
                    targets,
                    cl_v.faces[fs],
                    ua,
                    ub,
                    va,
                    vb,
                    qo,
                    pde,
                    param,
                    nq_hi=32,
                )
                u_num[:] += blk @ sig_q
    else:
        h0 = 2.0 ** (-n_sub)
        sig_base = np.linalg.solve(comp_v.m_base, t_cur)
        _accumulate_shell(
            _cluster_shell_quads(
                cl_v.kind,
                n_f_v,
                h0,
                2.0 * h0,
                "shell",
                domain.edge_cuts,
                comp_v.p_shell,
                comp_v.p_core,
            ),
            sig_base[comp_v.n_c :],
        )
        _accumulate_shell(
            _cluster_shell_quads(
                cl_v.kind,
                n_f_v,
                0.0,
                h0,
                "core",
                domain.edge_cuts,
                comp_v.p_shell,
                comp_v.p_core,
            ),
            sig_base[: comp_v.n_c],
        )

    u_ex = free_space_green_3d(
        targets, domain.exterior_source, pde=pde, param=param
    )
    comp_ratio = float(n_fine) / float(n_coarse)
    return RecursiveRCIP3DVertexResult(
        geometry=domain.name,
        pde=pde,
        param=float(param),
        p_shell=p_shell,
        n_sub=n_sub,
        n_coarse=n_coarse,
        n_outer_shell=n_outer_shell,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        n_unique_clusters_compressed=(
            len(cache) if reuse_congruent_clusters else n_clusters
        ),
        n_doubled_levels=max(c.n_doubled for c in comps),
        gmres_iters=iters[0],
        local_setup_time_s=local_setup_time,
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0])),
        err_near_vertex=float(abs(u_num[1] - u_ex[1]) / abs(u_ex[1])),
        near_vertex_distance=near_dist,
    )


def measure_3d_vertex_setup_scaling(
    n_sub_values: Sequence[int] = (4, 8, 16, 24),
    p_shell: int = 5,
    pde: str = "laplace",
    param: float = 0.0,
    use_doubling: bool = False,
) -> list[dict[str, float]]:
    """Measure local recursive 3D cube-vertex setup time vs refinement depth.

    Demonstrates strictly linear :math:`O(n_{\\mathrm{sub}})` scaling for
    level-by-level Schur recursion (and :math:`O(\\log n_{\\mathrm{sub}})` when
    ``use_doubling=True``), in contrast to :math:`O(n_{\\mathrm{sub}}^3)`
    single-shot global inversion.

    Parameters:
        n_sub_values: Sequence of dyadic refinement depths to benchmark.
        p_shell: Gauss-Legendre order per shell sub-quad.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: PDE parameter.
        use_doubling: Whether to enable Redheffer binary doubling.

    Returns:
        List of dictionaries with ``n_sub``, ``n_fine_cluster``, ``time_s``,
        and ``n_doubled``.
    """
    dom = make_recursive_cube_domain()
    cluster = dom.clusters[0]
    rows: list[dict[str, float]] = []
    for ns in n_sub_values:
        t0 = time.perf_counter()
        comp = _compress_cluster_3d(
            cluster,
            p_shell=p_shell,
            n_sub=int(ns),
            edge_cuts=(0.0, 0.2, 1.0),
            pde=pde,
            param=param,
            use_doubling=use_doubling,
        )
        dt = time.perf_counter() - t0
        rows.append(
            {
                "n_sub": float(ns),
                "n_fine_cluster": float(comp.n_fine_cluster),
                "time_s": dt,
                "n_doubled": float(comp.n_doubled),
            }
        )
    return rows


def make_recursive_multipatch_box_domain(
    n_edge_segs: int = 2,
    p_coarse: int = 6,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Build a multi-patch 3D box ``[0, L]^3`` with sparse localized RCIP windows.

    Partitions each face of ``[0, L]^3`` (with ``L = 1 + 0.5 * n_edge_segs``)
    into ``(n_edge_segs + 2)^2`` uniform ``0.5 x 0.5`` tiles:

    - 8 isometric 3-face convex vertex clusters (one congruence key),
    - ``12 * n_edge_segs`` isometric 2-face straight edge clusters (one key),
    - ``6 * n_edge_segs^2`` interior smooth coarse patches.

    Unlike single-vertex toy boxes where one window covers most DOFs, this
    multi-patch domain has genuinely sparse localized RCIP windows
    (``NNZ << 50%``).

    Parameters:
        n_edge_segs: Number of ``0.5``-length interior edge segments per box
            edge (``>= 1``; default ``2`` gives ``L = 2`` with 56 tiles).
        p_coarse: Gauss-Legendre order on each interior smooth coarse patch.
        near_vertex_distance: Coordinate offset for the near-vertex target at
            the origin corner ``(0, 0, 0)``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    if n_edge_segs < 1:
        raise ValueError("n_edge_segs must be >= 1")
    side = 1.0 + 0.5 * n_edge_segs
    h = 0.5
    plane_map = {
        (0, 0, -1): 0,
        (0, 0, 1): 1,
        (-1, 0, 0): 2,
        (1, 0, 0): 3,
        (0, -1, 0): 4,
        (0, 1, 0): 5,
    }

    clusters: list[VertexCluster3D] = []
    # 8 isometric convex 90-degree vertex clusters (arm length h = 0.5)
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                vx = ix * side
                vy = iy * side
                vz = iz * side
                dx = h if ix == 0 else -h
                dy = h if iy == 0 else -h
                dz = h if iz == 0 else -h
                nx = -1 if ix == 0 else 1
                ny = -1 if iy == 0 else 1
                nz = -1 if iz == 0 else 1
                v_pt = (vx, vy, vz)
                raw = (
                    _make_flat_vertex_face(
                        v_pt, (dx, 0.0, 0.0), (0.0, dy, 0.0), (0, 0, nz),
                        plane_map[(0, 0, nz)],
                    ),
                    _make_flat_vertex_face(
                        v_pt, (0.0, dy, 0.0), (0.0, 0.0, dz), (nx, 0, 0),
                        plane_map[(nx, 0, 0)],
                    ),
                    _make_flat_vertex_face(
                        v_pt, (0.0, 0.0, dz), (dx, 0.0, 0.0), (0, ny, 0),
                        plane_map[(0, ny, 0)],
                    ),
                )
                clusters.append(
                    VertexCluster3D(
                        kind="vertex",
                        faces=_canonicalize_orthogonal_3face(raw),
                        anchor=np.array(v_pt, dtype=float),
                        congruence_key="multipatch_box_vertex_90",
                        scale_invariant=True,
                    )
                )

    # 12 * n_edge_segs isometric straight 90-degree edge clusters
    basis = np.eye(3, dtype=float)
    for ax in range(3):
        ax1 = (ax + 1) % 3
        ax2 = (ax + 2) % 3
        t_vec = basis[ax]
        for s1 in (0, 1):
            for s2 in (0, 1):
                c1 = s1 * side
                c2 = s2 * side
                in1 = (h if s1 == 0 else -h) * basis[ax1]
                in2 = (h if s2 == 0 else -h) * basis[ax2]
                n1_v = (-1.0 if s1 == 0 else 1.0) * basis[ax1]
                n2_v = (-1.0 if s2 == 0 else 1.0) * basis[ax2]
                pid1 = plane_map[
                    (int(n1_v[0]), int(n1_v[1]), int(n1_v[2]))
                ]
                pid2 = plane_map[
                    (int(n2_v[0]), int(n2_v[1]), int(n2_v[2]))
                ]
                for seg in range(n_edge_segs):
                    start = (
                        (h + seg * h) * t_vec
                        + c1 * basis[ax1]
                        + c2 * basis[ax2]
                    )
                    anchor = start + 0.5 * h * t_vec
                    # Face 0 lies on plane n1_v (across-edge direction in2)
                    # Face 1 lies on plane n2_v (across-edge direction in1)
                    f0 = _make_flat_vertex_face(
                        start, in2, h * t_vec, n1_v, pid1
                    )
                    f1 = _make_flat_vertex_face(
                        start, in1, h * t_vec, n2_v, pid2
                    )
                    clusters.append(
                        VertexCluster3D(
                            kind="edge",
                            faces=(f0, f1),
                            anchor=anchor,
                            congruence_key="multipatch_box_edge_90",
                            scale_invariant=True,
                        )
                    )

    # 6 * n_edge_segs^2 smooth interior coarse patches (each 0.5 x 0.5)
    coarse_patches: list[SmoothCoarsePatch3D] = []
    for ax in range(3):
        ax1 = (ax + 1) % 3
        ax2 = (ax + 2) % 3
        for s_face in (0, 1):
            n_v = (-1.0 if s_face == 0 else 1.0) * basis[ax]
            pid = plane_map[(int(n_v[0]), int(n_v[1]), int(n_v[2]))]
            c_face = s_face * side * basis[ax]
            for i1 in range(n_edge_segs):
                for i2 in range(n_edge_segs):
                    orig = (
                        c_face
                        + (h + i1 * h) * basis[ax1]
                        + (h + i2 * h) * basis[ax2]
                    )
                    face_tile = _make_flat_vertex_face(
                        orig, h * basis[ax1], h * basis[ax2], n_v, pid
                    )
                    anchor = orig + 0.5 * h * (basis[ax1] + basis[ax2])
                    clusters.append(
                        VertexCluster3D(
                            kind="smooth",
                            faces=(face_tile,),
                            anchor=anchor,
                            congruence_key="multipatch_box_smooth_0.5",
                            scale_invariant=True,
                        )
                    )
                    coarse_patches.append(
                        SmoothCoarsePatch3D(
                            eval_fn=face_tile.eval_fn,
                            p_coarse=p_coarse,
                            plane_id=pid,
                        )
                    )

    d_n = near_vertex_distance / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name=f"3d_multipatch_box_{n_edge_segs}seg",
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_patches),
        interior_target=np.array(
            [0.42 * side, 0.48 * side, 0.53 * side], dtype=float
        ),
        near_vertex_target=np.array([d_n, d_n, d_n], dtype=float),
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.65, -0.55, -0.60], dtype=float),
        window_rho=0.45,
        edge_cuts=(0.0, 0.125, 0.5, 1.0),
    )


def compute_localized_window_sparsity(
    domain: RecursiveVertexDomain3D,
    p_shell: int = 6,
    p_core: int | None = None,
) -> dict[str, float]:
    """Measure exact localized-RCIP and Gaussian-window sparsity on a 3D domain.

    Computes both:

    - ``rcip_block_nnz_fraction``: exact fill fraction of the localized
      block-diagonal RCIP correction operator ``R - I`` over the coarse system.
    - ``window_support_nnz_fraction``: exact fraction of coarse DOF pairs
      within physical window support ``||x_i - x_j|| <= 2 * window_rho``.

    Parameters:
        domain: :class:`RecursiveVertexDomain3D` specification.
        p_shell: Gauss-Legendre order per cluster outer shell sub-quad.
        p_core: Optional inner core order (defaults to ``p_shell``).

    Returns:
        Dictionary of DOF counts, cluster counts, and NNZ fill fractions.
    """
    pc = p_shell if p_core is None else p_core
    pts_all: list[np.ndarray] = []
    block_nnz = 0
    n_cluster_dofs = 0
    n_smooth_dofs = 0
    for cl in domain.clusters:
        n_f = len(cl.faces)
        if cl.kind == "smooth":
            p_sm = max(p_shell + 3, 9)
            outer_qs = [(0, 0.0, 1.0, 0.0, 1.0, p_sm)]
        elif cl.kind == "edge" and len(domain.edge_cuts) > 2:
            r_seam = 0.5 * domain.edge_cuts[1]
            seam_cuts = [0.5 * c for c in domain.edge_cuts] + [1.0]
            q_o = [
                (fi, seam_cuts[ic], seam_cuts[ic + 1], 0.0, 1.0, p_shell)
                for fi in range(n_f)
                for ic in range(1, len(seam_cuts) - 1)
            ]
            q_c = [(fi, 0.0, r_seam, 0.0, 1.0, p_shell) for fi in range(n_f)]
            outer_qs = q_c + q_o
        else:
            q_c = _cluster_shell_quads(
                cl.kind, n_f, 0.0, 0.5, "core", domain.edge_cuts, p_shell, pc
            )
            q_s = _cluster_shell_quads(
                cl.kind, n_f, 0.5, 1.0, "shell", domain.edge_cuts, p_shell, pc
            )
            outer_qs = q_c + q_s
        n_per = 0
        for fi, ua, ub, va, vb, qo in outer_qs:
            pos, _, _ = _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)
            pts_all.append(pos)
            n_per += len(pos)
        if cl.kind == "smooth":
            n_smooth_dofs += n_per
        else:
            block_nnz += n_per * n_per
            n_cluster_dofs += n_per

    all_pts = np.vstack(pts_all)
    n_tot = len(all_pts)
    rad_sq = (2.0 * domain.window_rho) ** 2
    win_nnz = 0
    chunk = 512
    for i0 in range(0, n_tot, chunk):
        diff = all_pts[i0 : i0 + chunk, None, :] - all_pts[None, :, :]
        win_nnz += int(np.sum(np.sum(diff * diff, axis=-1) <= rad_sq))

    return {
        "n_coarse_dof": float(n_tot),
        "n_cluster_dofs": float(n_cluster_dofs),
        "n_smooth_dofs": float(n_smooth_dofs),
        "n_clusters": float(len(domain.clusters)),
        "n_smooth_patches": float(len(domain.coarse_patches)),
        "rcip_block_nnz_fraction": float(block_nnz / max(n_tot * n_tot, 1)),
        "window_support_nnz_fraction": float(win_nnz / max(n_tot * n_tot, 1)),
    }
