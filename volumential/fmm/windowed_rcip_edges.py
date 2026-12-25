# SPDX-License-Identifier: MIT
"""Strictly local windowed-RCIP and block Schur compression for 2D/3D corners,
curved edges, and vertices.

Provides kernel-agnostic boundary integral compression for Laplace, Yukawa
(screened Laplace), and Helmholtz double-layer equations on piecewise-smooth
domains without any singularity-exponent search or global DOF blow-up:

1. **Exact windowed kernel splitting** (:func:`dlp_kernel_3d_split`):
   decomposes the 3D free-space Green's function into an exponentially
   localized short-range kernel :math:`G_{\\mathrm{short}}(r; \\rho)` and an
   even :math:`C^\\infty` entire long-range kernel
   :math:`G_{\\mathrm{long}}(r; \\rho)` for Laplace, Yukawa (via overflow-free
   Ewald / ``erfcx``), and Helmholtz.
2. **2D non-smooth polygons and curved corners**
   (:func:`solve_2d_corner_rcip`):
   Helsing-style buffered-shell recursive compressed inverse preconditioning
   (RCIP) compressing arbitrary dyadic refinement depths :math:`n_{\\mathrm{sub}}`
   independently per corner with exact downward fine-density reconstruction
   for close off-surface evaluation down to :math:`10^{-8} h`.
3. **3D curved edges** (:func:`solve_3d_curved_edge_rcip`):
   tensor-product smooth along-edge discretization coupled with across-edge
   buffered-shell recursive RCIP and exact :math:`\\operatorname{arcsinh}`-polar
   singular quadrature, supporting both axisymmetric 60-degree lenses and
   non-planar 3D ridges with spatially varying dihedral angle
   :math:`\\theta(s)`.
4. **3D vertices and corner-edge junctions**
   (:func:`solve_3d_vertex_windowed_rcip`):
   windowed-RCIP local Schur compression mapping geometrically graded edge and
   vertex sub-meshes back onto the smooth-patch coarse DOF count for the unit
   cube, Fichera corner, and ball octant.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import gmres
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

    Interpolates periodic functions sampled at uniform nodes
    ``phi_j = 2*pi*j / n_phi`` to arbitrary angles ``phi_dst``.

    Parameters:
        n_phi: Number of uniform periodic nodes (must be positive and even).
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

    Clusters quadrature nodes around ``x0`` with scale ``delta`` via
    ``x(xi) = x0 + delta * sinh(xi)``, splitting at ``xi = 0`` when ``x0`` lies
    strictly inside ``(a, b)`` to resolve near-singular peaks down to
    ``delta = 1e-12``.

    Parameters:
        a: Left interval endpoint.
        b: Right interval endpoint.
        x0: Near-singularity center coordinate.
        delta: Positive clustering scale.
        nq: Total number of quadrature nodes.

    Returns:
        Tuple ``(nodes, weights)`` of 1D arrays of length ``nq``.
    """
    d_eff = max(float(delta), 1e-13)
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
    delta = np.maximum(delta_arr, 1e-13)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact ``arcsinh``-polar quadrature on a rectangle around ``(x0, y0)``.

    Splits ``[x_lo, x_hi] x [y_lo, y_hi]`` into four triangles meeting at
    ``(x0, y0)`` in metric-scaled local coordinates ``(X, Y) = (sx*(x-x0),
    sy*(y-y0))`` and maps each triangle with ``cot(theta) = sinh(tau)``, so
    that ``dX dY / R = h dt_r dtau`` is completely constant regardless of
    triangle aspect ratio.

    Parameters:
        x_lo: Lower x bound (must satisfy ``x_lo < x0``).
        x_hi: Upper x bound (must satisfy ``x_hi > x0``).
        y_lo: Lower y bound (must satisfy ``y_lo < y0``).
        y_hi: Upper y bound (must satisfy ``y_hi > y0``).
        x0: Singularity x coordinate.
        y0: Singularity y coordinate.
        sx: Positive physical metric scale in x.
        sy: Positive physical metric scale in y.
        n_tau: Angular ``tau`` quadrature nodes per side.
        n_r: Radial ``t_r`` quadrature nodes per side.

    Returns:
        Tuple ``(x_nodes, y_nodes, weights)`` of 1D arrays.
    """
    x1 = sx * (x_lo - x0)
    x2 = sx * (x_hi - x0)
    y1 = sy * (y_lo - y0)
    y2 = sy * (y_hi - y0)
    tr_g, wr_g = gl_panel(n_r, 0.0, 1.0)
    n1 = n_tau // 2
    n2 = n_tau - n1

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ws: list[np.ndarray] = []

    for y_side in (y1, y2):
        h = abs(y_side)
        if h < 1e-15:
            continue
        ta = math.asinh(x1 / h)
        tb = math.asinh(x2 / h)
        tau1, w1 = gl_panel(n1, ta, 0.0)
        tau2, w2 = gl_panel(n2, 0.0, tb)
        tau = np.concatenate([tau1, tau2])
        wtau = np.concatenate([w1, w2])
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
        ta = math.asinh(y1 / h)
        tb = math.asinh(y2 / h)
        tau1, w1 = gl_panel(n1, ta, 0.0)
        tau2, w2 = gl_panel(n2, 0.0, tb)
        tau = np.concatenate([tau1, tau2])
        wtau = np.concatenate([w1, w2])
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
    diff = xt - x_src
    r = np.linalg.norm(diff, axis=-1)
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

    Implements the exact partition :math:`G(r) = G_{\\mathrm{short}}(r;\\rho)
    + G_{\\mathrm{long}}(r;\\rho)` where :math:`G_{\\mathrm{short}}` decays
    like :math:`e^{-(r/\\rho)^2}` and :math:`G_{\\mathrm{long}}` is an even
    :math:`C^\\infty` entire function of :math:`r` (so its double-layer normal
    derivative is smooth everywhere including :math:`r = 0`):

    * **Laplace**: :math:`G_{\\mathrm{short}} = \\operatorname{erfc}(r/\\rho)
      /(4\\pi r)`, :math:`G_{\\mathrm{long}} = \\operatorname{erf}(r/\\rho)
      /(4\\pi r)`.
    * **Yukawa**: overflow-free Ewald splitting using ``erfcx``.
    * **Helmholtz**: :math:`G_{\\mathrm{short}} = \\cos(kr)
      \\operatorname{erfc}(r/\\rho)/(4\\pi r)`,
      :math:`G_{\\mathrm{long}} = (\\cos(kr)\\operatorname{erf}(r/\\rho)
      + i\\sin(kr))/(4\\pi r)`.

    Parameters:
        xt: Target coordinates of shape ``(..., 3)``.
        xs: Source coordinates broadcastable with ``xt`` of shape ``(..., 3)``.
        ns: Outward unit normals at ``xs`` broadcastable with ``xt``.
        rho: Positive Gaussian window length scale.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        part: One of ``"full"``, ``"short"``, or ``"long"``.

    Returns:
        Kernel array of shape matching broadcast ``xt.shape[:-1]``.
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
            # Exact cancellation-free Ewald integral for small r:
            # -(G'_long)/r = pi^(-3/2) * int_0^{1/rho} u^2 exp(-r^2 u^2 - k^2/(4u^2))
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


# ---------------------------------------------------------------------------
# Geometry 1: 2D Non-Smooth Polygons & Curved Corners (Buffered-Shell RCIP)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CornerArm2D:
    """Smooth parametric boundary arm emanating from a 2D corner.

    Parameter ``s`` runs in ``[0, 1]`` with ``s = 0`` at the corner vertex and
    ``s = 1`` at the outer endpoint where the arm meets the rest of the curve.

    Parameters:
        eval_fn: Callable ``s -> (pos, normal, speed, curvature)`` where
            ``pos`` and ``normal`` have shape ``(len(s), 2)`` and ``speed``,
            ``curvature`` have shape ``(len(s),)``.
    """

    eval_fn: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]


@dataclass(frozen=True)
class CornerCluster2D:
    """Two parametric boundary arms meeting at a 2D corner vertex.

    Parameters:
        vertex: Corner coordinates of shape ``(2,)``.
        arm_left: First boundary arm parameterized on ``s in [0, 1]`` from
            the vertex outward.
        arm_right: Second boundary arm parameterized on ``s in [0, 1]`` from
            the vertex outward.
    """

    vertex: np.ndarray
    arm_left: CornerArm2D
    arm_right: CornerArm2D


@dataclass(frozen=True)
class PolygonCurve2D:
    """Closed piecewise-smooth 2D boundary partitioned into corner clusters.

    Parameters:
        name: Human-readable geometry identifier.
        corners: Tuple of disjoint 2D corner clusters covering the closed
            boundary (each arm covers half of its incident edge/arc).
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
class RCIP2DResult:
    """Result summary for a 2D buffered-shell recursive RCIP solve.

    Parameters:
        n_coarse: Coarse compressed DOF count used in GMRES.
        n_fine: Equivalent fine dyadically graded DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        gmres_iters: Number of GMRES iterations on the compressed system.
        setup_time_s: Wall-clock seconds for strictly local RCIP compression.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at the interior target.
        err_near_corner: Relative potential error at the near-corner target.
        sigma_fine: Reconstructed fine-mesh density vector.
        tilde_coarse: Smooth transformed coarse density from GMRES.
    """

    n_coarse: int
    n_fine: int
    compression_ratio: float
    gmres_iters: int
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_corner: float
    sigma_fine: np.ndarray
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
    # Signed curvature: +1/R for convex outward normal (+r_hat), -1/R for concave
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
        # CCW edge tangent (v_cur - v_prev) -> outward normal is (ty, -tx)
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

    Vertices follow ``(0, 0) -> (1, 0) -> (1, 1) -> (-1, 1) -> (-1, -1) ->
    (0, -1)`` counter-clockwise, placing the 270-degree re-entrant corner at
    the origin.

    Returns:
        :class:`PolygonCurve2D` instance.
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
        :class:`PolygonCurve2D` instance.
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
        near_corner_target=(1e-5, 0.0),
        exterior_source=(-0.35, 0.45),
    )


def make_2d_curved_corner() -> PolygonCurve2D:
    """Construct a closed 2D asymmetric curved lens with two curved corners.

    Formed by intersecting two circular arcs of different radii so both
    boundary arms carry non-zero curvature and meet at distinct angles at the
    two vertices ``(-0.5, 0)`` and ``(0.5, 0)``.

    Returns:
        :class:`PolygonCurve2D` instance.
    """
    # Upper arc: passes through (-0.5, 0) and (0.5, 0) with sagitta 0.30
    # Lower arc: passes through (-0.5, 0) and (0.5, 0) with sagitta 0.18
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

    v_right = np.array([a, 0.0], dtype=float)
    v_left = np.array([-a, 0.0], dtype=float)

    corner_r = CornerCluster2D(
        vertex=v_right,
        arm_left=_make_arc_arm(c_bot, r_bot, th_bot_r, th_bot_mid, 1.0),
        arm_right=_make_arc_arm(c_top, r_top, th_top_r, th_top_mid, 1.0),
    )
    corner_l = CornerCluster2D(
        vertex=v_left,
        arm_left=_make_arc_arm(c_top, r_top, th_top_l, th_top_mid, 1.0),
        arm_right=_make_arc_arm(c_bot, r_bot, th_bot_l, th_bot_mid, 1.0),
    )
    return PolygonCurve2D(
        name="2d_curved_asymmetric_lens",
        corners=(corner_r, corner_l),
        interior_target=(0.05, 0.04),
        near_corner_target=(a - 1e-5, 0.0),
        exterior_source=(0.75, 0.65),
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
    """Evaluate 2D self-shell DLP matrix with split sinh for curved non-Laplace."""
    pos, nrm, wts, curv = _eval_corner_shell_2d(corner, sa, sb, order)
    d_mat = (
        dlp_kernel_2d(pos, pos, nrm, pde, param, curvature_diag=curv) * wts[None, :]
    )
    if pde == "laplace" or float(np.max(np.abs(curv))) < 1e-13:
        return d_mat
    # Curved arm with Yukawa/Helmholtz has weak r^2 log(r) self-arm singularity:
    # replace each self-arm diagonal block via split sinh quadrature around s_i!
    s_nodes, _ = gl_panel(order, sa, sb)
    for arm_idx, arm in enumerate((corner.arm_left, corner.arm_right)):
        sl = slice(arm_idx * order, (arm_idx + 1) * order)
        p_t, _, _, _ = arm.eval_fn(s_nodes)
        blk = np.zeros((order, order), dtype=d_mat.dtype)
        du = sb - sa
        for i, si in enumerate(s_nodes):
            sq, wq = sinh_quad_1d(sa, sb, float(si), 0.05 * du, max(32, 2 * order))
            p_q, n_q, sp_q, _ = arm.eval_fn(sq)
            kv = dlp_kernel_2d(p_t[i : i + 1], p_q, n_q, pde, param)[0] * (sp_q * wq)
            l_s = barycentric_lagrange_matrix(s_nodes, sq)
            blk[i] = kv @ l_s
        d_mat[sl, sl] = blk
    return d_mat


def _compress_single_corner_2d(
    corner: CornerCluster2D,
    order: int,
    n_sub: int,
    pde: str,
    param: float,
) -> tuple[
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray, float, float]],
    np.ndarray,
]:
    """Compress one 2D corner over ``n_sub`` dyadic levels via buffered-shell RCIP.

    Keeps an uncompressed outer buffer shell ``B = [0.5, 1.0]`` paired with the
    compressed inner core ``C = [0.0, 0.5]`` (total ``4*order`` coarse DOFs per
    corner) so that external curve interactions never touch refined sub-panels.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    p2, pw2 = _build_2side_step_ops(order)
    n_sh = 2 * order

    if n_sub < 2:
        raise ValueError("n_sub must be >= 2 for buffered-shell RCIP")

    h0 = 2.0 ** (-n_sub)
    p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, h0, order)
    p_b, n_b, w_b, _ = _eval_corner_shell_2d(corner, h0, 2.0 * h0, order)
    d_cc = _eval_2d_self_shell_mat(corner, 0.0, h0, order, pde, param)
    d_bb = _eval_2d_self_shell_mat(corner, h0, 2.0 * h0, order, pde, param)
    d_cb = dlp_kernel_2d(p_c, p_b, n_b, pde, param) * w_b[None, :]
    d_bc = dlp_kernel_2d(p_b, p_c, n_c, pde, param) * w_c[None, :]
    d_base = np.block([[d_cc, d_cb], [d_bc, d_bb]])
    m_base = np.eye(2 * n_sh, dtype=dtype) - 2.0 * d_base
    r_cb = np.linalg.inv(m_base)

    recon_steps: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    rad = h0
    for _ in range(n_sub - 1):
        p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, rad, order)
        p_b, n_b, w_b, _ = _eval_corner_shell_2d(corner, rad, 2.0 * rad, order)
        p_o, n_o, w_o, _ = _eval_corner_shell_2d(corner, 2.0 * rad, 4.0 * rad, order)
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

        lhs = np.block(
            [
                [np.eye(2 * n_sh, dtype=dtype), r_cb @ k_cb_o],
                [k_o_cb, m_oo],
            ]
        )
        rhs = np.block(
            [
                [r_cb @ p2, np.zeros((2 * n_sh, n_sh), dtype=dtype)],
                [np.zeros((n_sh, n_sh), dtype=dtype), np.eye(n_sh, dtype=dtype)],
            ]
        )
        sol_x = np.linalg.solve(lhs, rhs)
        recon_steps.append((sol_x[2 * n_sh :, :], k_cb_o, 2.0 * rad, 4.0 * rad))
        r_cb = np.block(
            [
                [pw2 @ sol_x[: 2 * n_sh, :n_sh], pw2 @ sol_x[: 2 * n_sh, n_sh:]],
                [sol_x[2 * n_sh :, :n_sh], sol_x[2 * n_sh :, n_sh:]],
            ]
        )
        rad *= 2.0

    return r_cb, recon_steps, m_base


def solve_2d_corner_rcip(
    curve: PolygonCurve2D,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 16,
    n_sub: int = 16,
    rtol: float = 1e-13,
) -> RCIP2DResult:
    """Solve an interior 2D Dirichlet BIE via strictly local buffered-shell RCIP.

    Compresses every corner independently over ``n_sub`` dyadic levels into
    a fixed coarse DOF count (``4 * order`` per corner, independent of
    ``n_sub``), solves the preconditioned coarse system via GMRES, and runs the
    exact :math:`O(n_{\\mathrm{sub}} p^2)` downward sweep to reconstruct the
    fine graded density for accurate near-corner evaluation.

    Parameters:
        curve: Closed 2D piecewise-smooth boundary specification.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        order: Gauss-Legendre order per panel.
        n_sub: Number of dyadic refinement levels toward each corner (``>= 2``).
        rtol: GMRES relative tolerance.

    Returns:
        :class:`RCIP2DResult` containing accuracy, compression, and timing data.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_corners = len(curve.corners)
    n_sh = 2 * order
    n_c_per = 2 * n_sh
    n_coarse = n_corners * n_c_per
    n_fine = n_corners * (n_sub + 1) * n_sh
    p2, _ = _build_2side_step_ops(order)

    t0 = time.perf_counter()
    r_blocks: list[np.ndarray] = []
    recons: list[list[tuple[np.ndarray, np.ndarray, float, float]]] = []
    m_bases: list[np.ndarray] = []
    coarse_pos: list[np.ndarray] = []
    coarse_nrm: list[np.ndarray] = []
    coarse_wts: list[np.ndarray] = []

    for corner in curve.corners:
        r_cb, steps, m_base = _compress_single_corner_2d(
            corner, order, n_sub, pde, param
        )
        r_blocks.append(r_cb)
        recons.append(steps)
        m_bases.append(m_base)
        pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        coarse_pos.append(np.vstack([pc, pb]))
        coarse_nrm.append(np.vstack([nc, nb]))
        coarse_wts.append(np.concatenate([wc, wb]))

    # Assemble complementary operator K_circ (zero on self-corner blocks)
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
        a_comp[:, sl_j] += k_circ[:, sl_j] @ r_blocks[j]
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
        raise RuntimeError(f"2D RCIP GMRES did not converge (info={info})")
    solve_time = time.perf_counter() - t1

    # Exact downward reconstruction of fine density on all dyadic levels
    h0 = 2.0 ** (-n_sub)
    fine_pos_list: list[np.ndarray] = []
    fine_nrm_list: list[np.ndarray] = []
    fine_wts_list: list[np.ndarray] = []
    fine_sig_list: list[np.ndarray] = []

    for idx_c, corner in enumerate(curve.corners):
        sl = slice(idx_c * n_c_per, (idx_c + 1) * n_c_per)
        tilde_cur = tilde_c[sl].copy()
        corner_shells: list[tuple[float, float, np.ndarray]] = []
        for x2, k_cb_o, sa, sb in reversed(recons[idx_c]):
            sig_o = x2 @ tilde_cur
            corner_shells.append((sa, sb, sig_o))
            tilde_cur = p2 @ tilde_cur[:n_sh] - k_cb_o @ sig_o
        sig_base = np.linalg.solve(m_bases[idx_c], tilde_cur)
        corner_shells.append((h0, 2.0 * h0, sig_base[n_sh:]))
        corner_shells.append((0.0, h0, sig_base[:n_sh]))
        # Order innermost-to-outermost to match direct fine discretization
        for sa, sb, sig_s in reversed(corner_shells):
            ps, ns, ws, _ = _eval_corner_shell_2d(corner, sa, sb, order)
            fine_pos_list.append(ps)
            fine_nrm_list.append(ns)
            fine_wts_list.append(ws)
            fine_sig_list.append(sig_s)

    fine_pos = np.vstack(fine_pos_list)
    fine_nrm = np.vstack(fine_nrm_list)
    fine_wts = np.concatenate(fine_wts_list)
    sigma_fine = np.concatenate(fine_sig_list)

    targets = np.vstack([curve.interior_target, curve.near_corner_target])
    d_eval = (
        dlp_kernel_2d(targets, fine_pos, fine_nrm, pde, param) * fine_wts[None, :]
    )
    u_num = d_eval @ sigma_fine
    u_ex = free_space_green_2d(targets, curve.exterior_source, pde=pde, param=param)

    err_int = float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0]))
    err_near = float(abs(u_num[1] - u_ex[1]) / abs(u_ex[1]))

    return RCIP2DResult(
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=float(n_fine) / float(n_coarse),
        gmres_iters=iters[0],
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=err_int,
        err_near_corner=err_near,
        sigma_fine=sigma_fine,
        tilde_coarse=tilde_c,
    )


def solve_2d_corner_full_fine(
    curve: PolygonCurve2D,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 16,
    n_sub: int = 16,
    rtol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Solve the uncompressed fine graded 2D BIE directly for equivalence checks.

    Parameters:
        curve: Closed 2D piecewise-smooth boundary specification.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        order: Gauss-Legendre order per sub-panel.
        n_sub: Number of dyadic refinement levels toward each corner.
        rtol: GMRES relative tolerance.

    Returns:
        Tuple ``(sigma_fine, u_targets, gmres_iters)`` where ``u_targets``
        holds ``[u(interior_target), u(near_corner_target)]``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    edges = [0.0] + [2.0 ** (-k) for k in range(n_sub, -1, -1)]
    pos_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    curv_list: list[np.ndarray] = []
    for corner in curve.corners:
        for sa, sb in pairwise(edges):
            ps, ns, ws, ks = _eval_corner_shell_2d(corner, sa, sb, order)
            pos_list.append(ps)
            nrm_list.append(ns)
            wts_list.append(ws)
            curv_list.append(ks)
    pos = np.vstack(pos_list)
    nrm = np.vstack(nrm_list)
    wts = np.concatenate(wts_list)
    curv = np.concatenate(curv_list)

    n_tot = len(pos)
    d_full = (
        dlp_kernel_2d(pos, pos, nrm, pde, param, curvature_diag=curv) * wts[None, :]
    )
    # Match self-shell split sinh quadrature on curved Yukawa/Helmholtz shells
    if pde != "laplace" and float(np.max(np.abs(curv))) >= 1e-13:
        n_sh = 2 * order
        off = 0
        for corner in curve.corners:
            for sa, sb in pairwise(edges):
                d_full[off : off + n_sh, off : off + n_sh] = _eval_2d_self_shell_mat(
                    corner, sa, sb, order, pde, param
                )
                off += n_sh
    a_full = np.eye(n_tot, dtype=dtype) - 2.0 * d_full
    rhs = -2.0 * free_space_green_2d(
        pos, curve.exterior_source, pde=pde, param=param
    )

    iters = [0]

    def _cb(_: float) -> None:
        iters[0] += 1

    sigma_fine, info = gmres(
        a_full,
        rhs,
        rtol=rtol,
        atol=0.0,
        restart=min(150, n_tot),
        callback=_cb,
        callback_type="pr_norm",
    )
    if info != 0:
        raise RuntimeError(f"2D fine GMRES did not converge (info={info})")

    targets = np.vstack([curve.interior_target, curve.near_corner_target])
    d_eval = dlp_kernel_2d(targets, pos, nrm, pde, param) * wts[None, :]
    return sigma_fine, d_eval @ sigma_fine, iters[0]


# ---------------------------------------------------------------------------
# Geometry 2: 3D Curved Edges (60-deg Lens & Variable-Dihedral Curved Ridge)
# ---------------------------------------------------------------------------


class SphericalLens3D:
    """Axisymmetric 3D curved lens formed by two spherical caps.

    Diameter is ``2 * radius`` (default ``1.0``) with interior dihedral angle
    ``2 * half_angle_deg`` (default ``60`` degrees) along the closed circular
    equator ``r = radius, z = 0``.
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
            u: Across-edge coordinate (``u = 0`` on the curved edge, ``u = 1``
                at the pole).

        Returns:
            Tuple ``(r, z, nr, nz, jac)`` where ``jac = r * R * alpha``.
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
            u: Across-edge parameter in ``[0, 1]``.

        Returns:
            Tuple ``(pos, normal, jac)`` with ``pos`` and ``normal`` of shape
            ``(..., 3)`` and ``jac`` of shape ``(...)``.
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

    Both upper and lower caps are :math:`C^\\infty` polynomials on the disk
    :math:`x^2 + y^2 \\le a^2`:

    .. math::

        z_{\\pm}(x, y) = c_z (x^2 - y^2) \\pm \\frac{a^2 - r^2}{2a}
        \\left(t_0 + t_1 \\frac{x}{a}\\right),

    meeting along the non-planar 3D saddle curve
    :math:`z = c_z a^2 \\cos(2\\varphi)` with spatially varying dihedral angle
    :math:`\\theta(\\varphi) = 2 \\arctan(t_0 + t_1 \\cos\\varphi)`.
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
        """Return the exact interior dihedral angle in degrees along the edge.

        Computed directly from the upper and lower outward surface normals at
        ``u = 0`` so non-planar saddle-slope contributions are included exactly.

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
        inv_j = np.where(jac > 0.0, 1.0 / jac, 0.0)
        pos = np.stack([x, y, z], axis=-1)
        nrm = np.stack([nx * inv_j, ny * inv_j, nz * inv_j], axis=-1)
        return pos, nrm, jac


@dataclass(frozen=True)
class RCIP3DEdgeResult:
    """Result summary for a 3D curved-edge buffered-shell RCIP solve.

    Parameters:
        geometry: Geometry name.
        pde: PDE name (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        param: PDE parameter (``0.0``, ``kappa``, or ``k``).
        n_coarse: Coarse DOF count solved in GMRES.
        n_fine: Equivalent fine graded DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        flops_reduction: Per-iteration dense matvec FLOP ratio
            ``(n_fine / n_coarse)**2``.
        apply_speedup: Estimated dense coarse vs fine matvec speedup proxy.
        gmres_iters: GMRES iteration count on the compressed system.
        setup_time_s: Wall-clock seconds for RCIP compression setup.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at an interior point.
        err_near_edge: Relative potential error at the near-edge target.
        near_edge_distance: Physical distance from the curved edge.
    """

    geometry: str
    pde: str
    param: float
    n_coarse: int
    n_fine: int
    compression_ratio: float
    flops_reduction: float
    apply_speedup: float
    gmres_iters: int
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_edge: float
    near_edge_distance: float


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
            dp, wp = sinh_quad_1d(0.0, math.pi, 0.0, delta_phi, 48)
            cos_m = np.cos(modes[:, None] * dp[None, :])
            dist_u = (
                min(abs(float(ua_t) - ua), abs(float(ua_t) - ub))
                if not (ua <= ua_t <= ub)
                else 0.0
            )
            if adj or (min_d < 1.5 * sy * du):
                uq, wuq = sinh_quad_1d(
                    ua, ub, u_cl, max(dist_u, min_d / sy, 1e-12), 26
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


def _assemble_general_ridge_panel(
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
    """Assemble non-axisymmetric DLP block ``(n_phi*len(u_t), n_phi*p_u)``."""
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
        h_phi_cap = math.pi / max(n_phi / 4.0, 4.0)
        for ia, ua_t in enumerate(u_t_nodes):
            pos_t, _, _ = surf.eval_surface(cap_t, phi_nodes, np.full(n_phi, ua_t))
            r_eff = max(surf.radius * (1.0 - float(ua_t)), 1e-6)
            if r_eff < 0.35 * sy * du:
                h_phi = math.pi
                n_tau = max(32, n_phi + 8)
                n_r = 14
            else:
                h_phi = min(h_phi_cap, max(2.0 * du * sy / r_eff, 1e-7))
                n_tau = 14
                n_r = 12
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
                dp1, wp1 = sinh_quad_1d(h_phi, math.pi, 0.0, h_phi, 28)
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
                k_mat[idx_i, ia, idx_k, :] += np.einsum(
                    "iqb,qm->imb", kv, l_phi_o, optimize=True
                )
        return k_mat.reshape(n_phi * n_ut, n_phi * p_u)

    for ia, ua_t in enumerate(u_t_nodes):
        pos_t, _, _ = surf.eval_surface(cap_t, phi_nodes, np.full(n_phi, ua_t))
        u_cl = float(np.clip(ua_t, ua, ub))
        pos_near, _, _ = surf.eval_surface(cap_s, phi_nodes, np.full(n_phi, u_cl))
        min_d = float(np.min(np.linalg.norm(pos_t - pos_near, axis=-1)))
        r_eff = max(surf.radius * (1.0 - u_cl), 0.05 * surf.radius)
        delta_phi = min(0.5 * math.pi, max(min_d / r_eff, 1e-11))
        dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, 56)
        l_phi = trigonometric_interp_matrix(n_phi, dphi)
        dist_u = (
            min(abs(float(ua_t) - ua), abs(float(ua_t) - ub))
            if not (ua <= ua_t <= ub)
            else 0.0
        )
        if adj or (min_d < 1.5 * sy * du):
            uq, wuq = sinh_quad_1d(ua, ub, u_cl, max(dist_u, min_d / sy, 1e-11), 24)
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
            kv_b = kv @ l_u
            k_mat[idx_i, ia, idx_k, :] += np.einsum(
                "iqb,qm->imb", kv_b, l_phi, optimize=True
            )
        else:
            phi_q = phi_nodes[:, None, None] + dphi[None, :, None]
            pos_s, nrm_s, jac_s = surf.eval_surface(
                cap_s, phi_q, u_s_nodes[None, None, :]
            )
            kv = (
                dlp_kernel_3d_split(
                    pos_t[:, None, None, :], pos_s, nrm_s, 1.0, pde, param, "full"
                )
                * jac_s
                * wphi[None, :, None]
                * w_u_s[None, None, :]
            )
            k_mat[idx_i, ia, idx_k, :] += np.einsum(
                "iqb,qm->imb", kv, l_phi, optimize=True
            )
    return k_mat.reshape(n_phi * n_ut, n_phi * p_u)


def _measure_matvec_speedup(
    n_coarse: int,
    n_fine: int,
    dtype: type,
    repeats: int = 12,
) -> float:
    """Estimate dense per-iteration matvec speedup proxy ``t_fine / t_coarse``.

    Benchmarks dense ``(n_coarse, n_coarse)`` vs ``(n_fine, n_fine)`` matrix-
    vector products (capping the benchmark matrix at 3072 and scaling by
    ``(n_fine / n_bench)**2`` when ``n_fine > 3072``).
    """
    rng = np.random.default_rng(42)
    a_c = rng.standard_normal((n_coarse, n_coarse)).astype(dtype)
    v_c = rng.standard_normal(n_coarse).astype(dtype)
    # Cap benchmark matrix size at 4096 and scale O(N^2) if n_fine exceeds cap
    n_bench = min(n_fine, 3072)
    a_f = rng.standard_normal((n_bench, n_bench)).astype(dtype)
    v_f = rng.standard_normal(n_bench).astype(dtype)
    _ = a_c @ v_c
    _ = a_f @ v_f
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = a_c @ v_c
    t_c = (time.perf_counter() - t0) / repeats
    t0 = time.perf_counter()
    for _ in range(max(3, repeats // 3)):
        _ = a_f @ v_f
    t_f = (time.perf_counter() - t0) / max(3, repeats // 3)
    t_f_scaled = t_f * ((float(n_fine) / float(n_bench)) ** 2)
    return float(t_f_scaled / max(t_c, 1e-12))


def solve_3d_curved_edge_rcip(
    geometry: SphericalLens3D | VariableDihedralRidge3D,
    pde: str = "laplace",
    param: float = 0.0,
    n_phi: int = 24,
    p_u: int = 10,
    n_sub: int = 14,
    near_edge_distance: float = 1e-5,
    exterior_source: np.ndarray | None = None,
    rtol: float = 1e-12,
) -> RCIP3DEdgeResult:
    """Solve a 3D curved-edge Dirichlet BIE via tensor-product buffered-shell RCIP.

    Compresses ``n_sub`` across-edge dyadic refinement levels into a smooth
    coarse edge representation while preserving smooth periodic along-edge
    DOFs, with zero singularity-exponent input. Works identically for Laplace,
    Yukawa, and Helmholtz PDEs on both axisymmetric 60-degree curved lenses
    and non-planar variable-dihedral-angle curved ridges.

    Parameters:
        geometry: :class:`SphericalLens3D` or :class:`VariableDihedralRidge3D`.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        n_phi: Number of uniform periodic nodes along the closed curved edge.
        p_u: Across-edge Gauss-Legendre order per panel.
        n_sub: Number of across-edge dyadic refinement levels (``>= 2``).
        near_edge_distance: Physical inward distance from the curved edge for
            near-edge verification.
        exterior_source: Optional 3D exterior point-source coordinate.
        rtol: GMRES relative tolerance.

    Returns:
        :class:`RCIP3DEdgeResult` with accuracy, compression, and speedup data.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    x_src = (
        np.array([1.25, -0.75, 0.95], dtype=float)
        if exterior_source is None
        else np.asarray(exterior_source, dtype=float)
    )
    u_edge = 0.5
    caps_u = ((0.5, 0.75), (0.75, 1.0))

    if isinstance(geometry, SphericalLens3D):
        return _solve_3d_lens_modal_rcip(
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
            dtype=dtype,
        )

    return _solve_3d_ridge_coupled_rcip(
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
        dtype=dtype,
    )


def _solve_3d_lens_modal_rcip(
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
    dtype: type,
) -> RCIP3DEdgeResult:
    """Modal-decoupled buffered-shell RCIP on :class:`SphericalLens3D`."""
    t0 = time.perf_counter()
    modes = np.arange(n_phi // 2 + 1)
    n_m = len(modes)
    p_st, pw_st = _build_2side_step_ops(p_u)
    n_sh = 2 * p_u

    def sh_modes(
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
        out = np.zeros((n_m, n_sh, n_sh), dtype=dtype)
        out[:, :p_u, :p_u] = bpp
        out[:, :p_u, p_u:] = bpm
        out[:, p_u:, :p_u] = bpm
        out[:, p_u:, p_u:] = bpp
        return out

    h0 = u_edge * (2.0 ** (-n_sub))
    eye_2 = np.eye(n_sh, dtype=dtype)[None, :, :]
    eye_4 = np.eye(2 * n_sh, dtype=dtype)[None, :, :]
    d_cc = sh_modes(0.0, h0, 0.0, h0, same=True)
    d_cb = sh_modes(0.0, h0, h0, 2.0 * h0, adj=True)
    d_bc = sh_modes(h0, 2.0 * h0, 0.0, h0, adj=True)
    d_bb = sh_modes(h0, 2.0 * h0, h0, 2.0 * h0, same=True)
    m_base = np.zeros((n_m, 2 * n_sh, 2 * n_sh), dtype=dtype)
    m_base[:, :n_sh, :n_sh] = eye_2 - 2.0 * d_cc
    m_base[:, :n_sh, n_sh:] = -2.0 * d_cb
    m_base[:, n_sh:, :n_sh] = -2.0 * d_bc
    m_base[:, n_sh:, n_sh:] = eye_2 - 2.0 * d_bb
    r_cb = np.linalg.inv(m_base)

    recon: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    rad = h0
    for _ in range(n_sub - 1):
        k_co = -2.0 * sh_modes(0.0, rad, 2.0 * rad, 4.0 * rad, adj=False)
        k_bo = -2.0 * sh_modes(rad, 2.0 * rad, 2.0 * rad, 4.0 * rad, adj=True)
        k_oc = -2.0 * sh_modes(2.0 * rad, 4.0 * rad, 0.0, rad, adj=False)
        k_ob = -2.0 * sh_modes(2.0 * rad, 4.0 * rad, rad, 2.0 * rad, adj=True)
        m_oo = eye_2 - 2.0 * sh_modes(
            2.0 * rad, 4.0 * rad, 2.0 * rad, 4.0 * rad, same=True
        )
        k_cb_o = np.concatenate([k_co, k_bo], axis=1)
        k_o_cb = np.concatenate([k_oc, k_ob], axis=2)

        lhs = np.zeros((n_m, 3 * n_sh, 3 * n_sh), dtype=dtype)
        lhs[:, : 2 * n_sh, : 2 * n_sh] = eye_4
        lhs[:, : 2 * n_sh, 2 * n_sh :] = r_cb @ k_cb_o
        lhs[:, 2 * n_sh :, : 2 * n_sh] = k_o_cb
        lhs[:, 2 * n_sh :, 2 * n_sh :] = m_oo

        rhs = np.zeros((n_m, 3 * n_sh, 2 * n_sh), dtype=dtype)
        rhs[:, : 2 * n_sh, :n_sh] = r_cb @ p_st[None, :, :]
        rhs[:, 2 * n_sh :, n_sh:] = eye_2

        sol_x = np.linalg.solve(lhs, rhs)
        recon.append((sol_x[:, 2 * n_sh :, :], k_cb_o, 2.0 * rad, 4.0 * rad))
        r_new = np.zeros((n_m, 2 * n_sh, 2 * n_sh), dtype=dtype)
        r_new[:, :n_sh, :n_sh] = pw_st[None, :, :] @ sol_x[:, : 2 * n_sh, :n_sh]
        r_new[:, :n_sh, n_sh:] = pw_st[None, :, :] @ sol_x[:, : 2 * n_sh, n_sh:]
        r_new[:, n_sh:, :n_sh] = sol_x[:, 2 * n_sh :, :n_sh]
        r_new[:, n_sh:, n_sh:] = sol_x[:, 2 * n_sh :, n_sh:]
        r_cb = r_new
        rad *= 2.0

    # Couple with smooth inner cap panels
    n_cap = len(caps_u)
    d_ec = np.concatenate(
        [
            np.concatenate(
                [
                    sh_modes(0.0, 0.5 * u_edge, ua, ub, adj=False),
                    sh_modes(0.5 * u_edge, u_edge, ua, ub, adj=(idx == 0)),
                ],
                axis=1,
            )
            for idx, (ua, ub) in enumerate(caps_u)
        ],
        axis=2,
    )
    d_ce = np.concatenate(
        [
            np.concatenate(
                [
                    sh_modes(ua, ub, 0.0, 0.5 * u_edge, adj=False),
                    sh_modes(ua, ub, 0.5 * u_edge, u_edge, adj=(idx == 0)),
                ],
                axis=2,
            )
            for idx, (ua, ub) in enumerate(caps_u)
        ],
        axis=1,
    )
    d_cc_cap = np.zeros((n_m, n_cap * n_sh, n_cap * n_sh), dtype=dtype)
    for i, (ua_t, ub_t) in enumerate(caps_u):
        for j, (ua_s, ub_s) in enumerate(caps_u):
            sl_i = slice(i * n_sh, (i + 1) * n_sh)
            sl_j = slice(j * n_sh, (j + 1) * n_sh)
            d_cc_cap[:, sl_i, sl_j] = sh_modes(
                ua_t, ub_t, ua_s, ub_s, same=(i == j), adj=(abs(i - j) == 1)
            )

    n_mode_dof = (2 + n_cap) * n_sh
    a_m = np.zeros((n_m, n_mode_dof, n_mode_dof), dtype=dtype)
    a_m[:, : 2 * n_sh, : 2 * n_sh] = eye_4
    a_m[:, : 2 * n_sh, 2 * n_sh :] = -2.0 * d_ec
    a_m[:, 2 * n_sh :, : 2 * n_sh] = -2.0 * (d_ce @ r_cb)
    a_m[:, 2 * n_sh :, 2 * n_sh :] = (
        np.eye(n_cap * n_sh, dtype=dtype)[None, :, :] - 2.0 * d_cc_cap
    )
    setup_time = time.perf_counter() - t0

    # Assemble 3D non-axisymmetric RHS in azimuthal Fourier space
    phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi

    def _shell_rhs_hat(ua: float, ub: float) -> np.ndarray:
        un, _ = gl_panel(p_u, ua, ub)
        out = np.zeros((n_sh, n_phi), dtype=np.complex128)
        for ic, cap in enumerate((+1, -1)):
            rr, zz, _, _, _ = lens.eval_meridian(cap, un)
            pts = np.stack(
                [
                    rr[:, None] * np.cos(phi_nodes)[None, :],
                    rr[:, None] * np.sin(phi_nodes)[None, :],
                    np.broadcast_to(zz[:, None], (p_u, n_phi)),
                ],
                axis=-1,
            )
            g_vals = free_space_green_3d(pts, x_src, pde=pde, param=param)
            out[ic * p_u : (ic + 1) * p_u] = (
                np.fft.fft(-2.0 * g_vals, axis=1) / n_phi
            )
        return out

    rhs_blocks = [
        _shell_rhs_hat(0.0, 0.5 * u_edge),
        _shell_rhs_hat(0.5 * u_edge, u_edge),
    ]
    rhs_blocks.extend(_shell_rhs_hat(ua, ub) for ua, ub in caps_u)
    rhs_f = np.vstack(rhs_blocks)

    # Solve with GMRES on the compressed block-diagonal modal operator
    t1 = time.perf_counter()
    sol_f = np.zeros_like(rhs_f)
    max_iters = 0
    for k in range(n_phi):
        m = min(k, n_phi - k)
        it_k = [0]

        def _cb(_: float, counter: list[int] = it_k) -> None:
            counter[0] += 1

        sol_k, info = gmres(
            a_m[m],
            rhs_f[:, k],
            rtol=rtol,
            atol=0.0,
            restart=min(100, n_mode_dof),
            callback=_cb,
            callback_type="pr_norm",
        )
        if info != 0:
            raise RuntimeError(
                f"3D lens modal GMRES failed at mode {m} (info={info})"
            )
        sol_f[:, k] = sol_k
        max_iters = max(max_iters, it_k[0])
    solve_time = time.perf_counter() - t1

    # Exact downward reconstruction across all n_sub dyadic shells
    fine_shells: list[tuple[float, float, np.ndarray]] = []
    tilde_cur = sol_f[: 2 * n_sh, :].copy()
    for x2_m, k_cb_o_m, oa, ob in reversed(recon):
        sig_o = np.zeros((n_sh, n_phi), dtype=np.complex128)
        new_t = np.zeros((2 * n_sh, n_phi), dtype=np.complex128)
        for k in range(n_phi):
            m = min(k, n_phi - k)
            sig_o[:, k] = x2_m[m] @ tilde_cur[:, k]
            new_t[:, k] = p_st @ tilde_cur[:n_sh, k] - k_cb_o_m[m] @ sig_o[:, k]
        fine_shells.append((oa, ob, sig_o))
        tilde_cur = new_t
    sig_base = np.zeros((2 * n_sh, n_phi), dtype=np.complex128)
    for k in range(n_phi):
        m = min(k, n_phi - k)
        sig_base[:, k] = np.linalg.solve(m_base[m], tilde_cur[:, k])
    fine_shells.append((h0, 2.0 * h0, sig_base[n_sh:]))
    fine_shells.append((0.0, h0, sig_base[:n_sh]))
    for idx, (ua, ub) in enumerate(caps_u):
        sl = slice((2 + idx) * n_sh, (3 + idx) * n_sh)
        fine_shells.append((ua, ub, sol_f[sl]))

    freqs = np.fft.fftfreq(n_phi, d=1.0 / n_phi)

    def _eval_potential(x_tgt: np.ndarray) -> complex | float:
        val = 0.0j
        rt = math.hypot(float(x_tgt[0]), float(x_tgt[1]))
        zt = float(x_tgt[2])
        phi_t = math.atan2(float(x_tgt[1]), float(x_tgt[0]))
        exp_t = np.exp(1j * freqs * phi_t)
        sy = lens.arc_scale
        for ua, ub, sig_hat in fine_shells:
            un, wn = gl_panel(p_u, ua, ub)
            for ic, cap in enumerate((+1, -1)):
                sh_c = sig_hat[ic * p_u : (ic + 1) * p_u]
                rr, zz, _, _, _ = lens.eval_meridian(cap, un)
                d_arr = np.hypot(rt - rr, zt - zz)
                i_min = int(np.argmin(d_arr))
                min_d = float(d_arr[i_min])
                u_near = float(un[i_min])
                r_near = float(rr[i_min])
                delta_phi = min(
                    0.5 * math.pi,
                    max(min_d / max(r_near, 0.05 * lens.radius), 1e-12),
                )
                dp, wp = sinh_quad_1d(0.0, math.pi, 0.0, delta_phi, 64)
                cos_m = np.cos(modes[:, None] * dp[None, :])
                if min_d < 1.5 * sy * (ub - ua):
                    uq, wuq = sinh_quad_1d(
                        ua, ub, u_near, max(min_d / sy, 1e-12), 36
                    )
                    l_u = barycentric_lagrange_matrix(un, uq)
                    rs, zs, nrs, nzs, js = lens.eval_meridian(cap, uq)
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
                    k_row = (
                        cos_m @ (2.0 * kv * js[None, :] * wp[:, None] * wuq[None, :])
                    ) @ l_u
                else:
                    rs, zs, nrs, nzs, js = lens.eval_meridian(cap, un)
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
                    k_row = cos_m @ (
                        2.0 * kv * js[None, :] * wp[:, None] * wn[None, :]
                    )
                for k in range(n_phi):
                    m = min(k, n_phi - k)
                    val += complex(np.dot(k_row[m], sh_c[:, k]) * exp_t[k])
        return val.real if pde != "helmholtz" else val

    x_int = np.array([0.12, -0.06, 0.02], dtype=float)
    phi0 = 0.7
    x_near = np.array(
        [
            (lens.radius - near_edge_distance) * math.cos(phi0),
            (lens.radius - near_edge_distance) * math.sin(phi0),
            0.0,
        ],
        dtype=float,
    )
    u_int = _eval_potential(x_int)
    u_near = _eval_potential(x_near)
    ex_int = free_space_green_3d(x_int, x_src, pde=pde, param=param)
    ex_near = free_space_green_3d(x_near, x_src, pde=pde, param=param)

    n_coarse = n_phi * n_mode_dof
    n_fine = n_phi * (n_sub + 1 + n_cap) * n_sh
    comp_ratio = float(n_fine) / float(n_coarse)
    speedup = _measure_matvec_speedup(n_coarse, n_fine, dtype)

    return RCIP3DEdgeResult(
        geometry=lens.name,
        pde=pde,
        param=float(param),
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        apply_speedup=speedup,
        gmres_iters=max_iters,
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_int - ex_int) / abs(ex_int)),
        err_near_edge=float(abs(u_near - ex_near) / abs(ex_near)),
        near_edge_distance=float(near_edge_distance),
    )


def _solve_3d_ridge_coupled_rcip(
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
    dtype: type,
) -> RCIP3DEdgeResult:
    """Full coupled non-axisymmetric buffered-shell RCIP on a curved ridge."""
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
        bpp = _assemble_general_ridge_panel(
            surf, +1, u_t, +1, ua_s, ub_s, p_u, n_phi, pde, param, same=same, adj=adj
        )
        bpm = _assemble_general_ridge_panel(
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
        bmp = _assemble_general_ridge_panel(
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
        bmm = _assemble_general_ridge_panel(
            surf, -1, u_t, -1, ua_s, ub_s, p_u, n_phi, pde, param, same=same, adj=adj
        )
        return np.block([[bpp, bpm], [bmp, bmm]])

    h0 = u_edge * (2.0 ** (-n_sub))
    d_cc = _sh(0.0, h0, 0.0, h0, same=True)
    d_cb = _sh(0.0, h0, h0, 2.0 * h0, adj=True)
    d_bc = _sh(h0, 2.0 * h0, 0.0, h0, adj=True)
    d_bb = _sh(h0, 2.0 * h0, h0, 2.0 * h0, same=True)
    d_base = np.block([[d_cc, d_cb], [d_bc, d_bb]])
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
        lhs = np.block(
            [
                [np.eye(2 * n_sh, dtype=dtype), r_cb @ k_cb_o],
                [k_o_cb, m_oo],
            ]
        )
        rhs = np.block(
            [
                [r_cb @ p_step, np.zeros((2 * n_sh, n_sh), dtype=dtype)],
                [np.zeros((n_sh, n_sh), dtype=dtype), np.eye(n_sh, dtype=dtype)],
            ]
        )
        sol_x = np.linalg.solve(lhs, rhs)
        recon.append((sol_x[2 * n_sh :, :], k_cb_o, 2.0 * rad, 4.0 * rad))
        r_cb = np.block(
            [
                [
                    pw_step @ sol_x[: 2 * n_sh, :n_sh],
                    pw_step @ sol_x[: 2 * n_sh, n_sh:],
                ],
                [sol_x[2 * n_sh :, :n_sh], sol_x[2 * n_sh :, n_sh:]],
            ]
        )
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

    rhs_parts = [
        free_space_green_3d(_shell_coords(0.0, 0.5 * u_edge), x_src, pde, param),
        free_space_green_3d(_shell_coords(0.5 * u_edge, u_edge), x_src, pde, param),
    ]
    rhs_parts.extend(
        free_space_green_3d(_shell_coords(ua, ub), x_src, pde, param)
        for ua, ub in caps_u
    )
    rhs = -2.0 * np.concatenate(rhs_parts)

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

    # Exact downward reconstruction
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

    def _eval_potential(x_tgt: np.ndarray) -> complex | float:
        val = dtype(0.0)
        phi_t = math.atan2(float(x_tgt[1]), float(x_tgt[0]))
        for ua, ub, sig in fine_shells:
            sig2 = sig.reshape(2, n_phi, p_u)
            un, wn = gl_panel(p_u, ua, ub)
            for ic, cap in enumerate((+1, -1)):
                pos_c, _, _ = surf.eval_surface(cap, np.full(p_u, phi_t), un)
                d_arr = np.linalg.norm(pos_c - x_tgt[None, :], axis=-1)
                i_min = int(np.argmin(d_arr))
                min_d = float(d_arr[i_min])
                u_near = float(un[i_min])
                r_eff = max(surf.radius * (1.0 - u_near), 0.05 * surf.radius)
                delta_phi = min(0.5 * math.pi, max(min_d / r_eff, 1e-12))
                dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, delta_phi, 64)
                phi_q_1d = phi_t + dphi
                l_phi = trigonometric_interp_matrix(n_phi, phi_q_1d)
                if min_d < 1.5 * sy * (ub - ua):
                    uq, wuq = sinh_quad_1d(
                        ua, ub, u_near, max(min_d / sy, 1e-12), 28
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

    u_int = _eval_potential(x_int)
    u_near = _eval_potential(x_near)
    ex_int = free_space_green_3d(x_int, x_src, pde=pde, param=param)
    ex_near = free_space_green_3d(x_near, x_src, pde=pde, param=param)

    n_coarse = (2 + n_cap) * n_sh
    n_fine = (n_sub + 1 + n_cap) * n_sh
    comp_ratio = float(n_fine) / float(n_coarse)
    speedup = _measure_matvec_speedup(n_coarse, n_fine, dtype)

    return RCIP3DEdgeResult(
        geometry=surf.name,
        pde=pde,
        param=float(param),
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        apply_speedup=speedup,
        gmres_iters=iters[0],
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_int - ex_int) / abs(ex_int)),
        err_near_edge=float(abs(u_near - ex_near) / abs(ex_near)),
        near_edge_distance=float(near_edge_distance),
    )


# ---------------------------------------------------------------------------
# Geometry 3: 3D Vertices / Corner-Edge Junctions (Cube, Fichera, Ball Octant)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParametricPatch3D:
    """Parametric quadrilateral surface patch on ``[0, 1]^2``.

    Parameters:
        eval_fn: Callable ``(u, v) -> (pos, normal, jac)``.
        p_coarse: Coarse Gauss-Legendre order per axis on this patch.
        u_cuts: Monotone 1D fine sub-panel breakpoints on ``[0, 1]`` along ``u``.
        v_cuts: Monotone 1D fine sub-panel breakpoints on ``[0, 1]`` along ``v``.
        p_fine: Fine sub-panel Gauss-Legendre order per axis.
        plane_id: Non-negative integer identifying a shared flat plane (pairs
            with identical non-negative ``plane_id`` have identically zero DLP
            interaction), or ``-1`` for curved patches.
        flat_geom: Optional tuple ``(origin, e1, e2, normal)`` for flat
            parallelogram patches enabling exact orthogonal projection.
    """

    eval_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]
    p_coarse: int
    u_cuts: tuple[float, ...]
    v_cuts: tuple[float, ...]
    p_fine: int
    plane_id: int = -1
    flat_geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass(frozen=True)
class VertexDomain3D:
    """Closed 3D piecewise-smooth domain with vertices and edges.

    Parameters:
        name: Human-readable domain identifier.
        patches: Tuple of smooth parametric patches covering the boundary.
        interior_target: Default interior verification point.
        near_vertex_target: Default near-vertex verification point.
        exterior_source: Default exterior manufactured-solution source point.
        window_rho: Default Gaussian window length scale ``rho``.
    """

    name: str
    patches: tuple[ParametricPatch3D, ...]
    interior_target: np.ndarray
    near_vertex_target: np.ndarray
    exterior_source: np.ndarray
    window_rho: float


@dataclass(frozen=True)
class WindowedRCIP3DVertexResult:
    """Result summary for a 3D vertex/edge windowed-RCIP solve.

    Parameters:
        geometry: Geometry name.
        pde: PDE name (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        param: PDE parameter.
        n_coarse: Smooth-patch coarse DOF count solved in GMRES.
        n_fine: Fine graded edge+vertex DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        flops_reduction: Per-iteration dense matvec FLOP ratio
            ``(n_fine / n_coarse)**2``.
        apply_speedup: Estimated dense coarse vs fine matvec speedup proxy.
        short_range_nnz_fraction: Fraction of active non-zero blocks in
            :math:`K_{\\mathrm{short}}^{\\mathrm{fine}}`.
        gmres_iters: GMRES iteration count on the compressed coarse system.
        setup_time_s: Wall-clock seconds for local windowed-RCIP compression.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at the interior target.
        err_near_vertex: Relative potential error at the near-vertex target.
    """

    geometry: str
    pde: str
    param: float
    n_coarse: int
    n_fine: int
    compression_ratio: float
    flops_reduction: float
    apply_speedup: float
    short_range_nnz_fraction: float
    gmres_iters: int
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_vertex: float


def _make_flat_patch(
    origin: Sequence[float],
    e1: Sequence[float],
    e2: Sequence[float],
    normal: Sequence[float],
    p_coarse: int,
    u_cuts: tuple[float, ...],
    v_cuts: tuple[float, ...],
    p_fine: int,
    plane_id: int,
) -> ParametricPatch3D:
    """Construct a flat parallelogram :class:`ParametricPatch3D`."""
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
        pos = (
            o_v
            + ub[..., None] * e1_v
            + vb[..., None] * e2_v
        )
        nrm = np.broadcast_to(n_v, pos.shape).copy()
        jac = np.full(ub.shape, jac_val, dtype=float)
        return pos, nrm, jac

    return ParametricPatch3D(
        eval_fn=_eval,
        p_coarse=p_coarse,
        u_cuts=u_cuts,
        v_cuts=v_cuts,
        p_fine=p_fine,
        plane_id=plane_id,
        flat_geom=(o_v, e1_v, e2_v, n_v),
    )


def make_3d_cube_domain(
    p_coarse: int = 10,
    p_fine: int = 6,
    cuts: tuple[float, ...] = (0.0, 0.05, 0.25, 0.75, 0.95, 1.0),
) -> VertexDomain3D:
    """Construct the unit cube ``[0, 1]^3`` with graded edge/vertex cuts.

    Parameters:
        p_coarse: Coarse Gauss-Legendre order per axis on each of the 6 faces.
        p_fine: Fine sub-panel Gauss-Legendre order per axis.
        cuts: 1D graded breakpoints on ``[0, 1]`` clustered toward 0 and 1.

    Returns:
        :class:`VertexDomain3D` instance.
    """
    specs = [
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), 0),
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, +1.0), 1),
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), 2),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (+1.0, 0.0, 0.0), 3),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), 4),
        ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, +1.0, 0.0), 5),
    ]
    patches = tuple(
        _make_flat_patch(o, e1, e2, nrm, p_coarse, cuts, cuts, p_fine, pid)
        for o, e1, e2, nrm, pid in specs
    )
    return VertexDomain3D(
        name="3d_cube_vertex",
        patches=patches,
        interior_target=np.array([0.35, 0.42, 0.58], dtype=float),
        near_vertex_target=np.array([0.05, 0.05, 0.05], dtype=float),
        exterior_source=np.array([-0.55, -0.45, -0.50], dtype=float),
        window_rho=1.25,
    )


def make_3d_fichera_domain(
    p_coarse_small: int = 8,
    p_coarse_large: int = 10,
    p_fine_small: int = 5,
    p_fine_large: int = 6,
) -> VertexDomain3D:
    """Construct the Fichera corner ``[-0.5, 0.5]^3 \\ [0, 0.5]^3``.

    Covers the boundary with 15 flat square patches: 3 outer ``1 x 1`` faces,
    9 outer ``0.5 x 0.5`` L-face sub-squares, and 3 re-entrant ``0.5 x 0.5``
    faces meeting at the non-convex Fichera vertex ``(0, 0, 0)``.

    Parameters:
        p_coarse_small: Coarse order on ``0.5 x 0.5`` patches.
        p_coarse_large: Coarse order on ``1.0 x 1.0`` outer patches.
        p_fine_small: Fine sub-panel Gauss-Legendre order on ``0.5 x 0.5`` faces.
        p_fine_large: Fine sub-panel Gauss-Legendre order on ``1.0 x 1.0`` faces.

    Returns:
        :class:`VertexDomain3D` instance.
    """
    c_both = (0.0, 0.05, 0.28, 0.72, 0.95, 1.0)
    c_reent = (0.0, 0.015, 0.12, 0.5, 0.92, 1.0)
    c_sym = (0.0, 0.06, 0.5, 0.94, 1.0)
    c_lo = c_sym
    c_hi = c_sym
    c_mid = c_sym

    patches: list[ParametricPatch3D] = []
    # 3 large outer faces at x=-0.5 (plane 0), y=-0.5 (plane 1), z=-0.5 (plane 2)
    patches.append(
        _make_flat_patch(
            (-0.5, -0.5, -0.5),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (-1.0, 0.0, 0.0),
            p_coarse_large,
            c_both,
            c_both,
            p_fine_large,
            0,
        )
    )
    patches.append(
        _make_flat_patch(
            (-0.5, -0.5, -0.5),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            p_coarse_large,
            c_both,
            c_both,
            p_fine_large,
            1,
        )
    )
    patches.append(
        _make_flat_patch(
            (-0.5, -0.5, -0.5),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, -1.0),
            p_coarse_large,
            c_both,
            c_both,
            p_fine_large,
            2,
        )
    )

    # 3 re-entrant inner faces at x=0 (plane 3), y=0 (plane 4), z=0 (plane 5)
    # Outward normals point INTO the missing octant [0, 0.5]^3!
    patches.append(
        _make_flat_patch(
            (0.0, 0.0, 0.0),
            (0.0, 0.5, 0.0),
            (0.0, 0.0, 0.5),
            (+1.0, 0.0, 0.0),
            p_coarse_small,
            c_reent,
            c_reent,
            p_fine_small,
            3,
        )
    )
    patches.append(
        _make_flat_patch(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.5),
            (0.5, 0.0, 0.0),
            (0.0, +1.0, 0.0),
            p_coarse_small,
            c_reent,
            c_reent,
            p_fine_small,
            4,
        )
    )
    patches.append(
        _make_flat_patch(
            (0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (0.0, 0.5, 0.0),
            (0.0, 0.0, +1.0),
            p_coarse_small,
            c_reent,
            c_reent,
            p_fine_small,
            5,
        )
    )

    # 3 outer L-shaped faces (3 sub-squares each = 9 patches)
    # Plane 6: x = +0.5, missing (y>=0, z>=0)
    for y0, z0, uc, vc in [
        (-0.5, -0.5, c_lo, c_lo),
        (0.0, -0.5, c_hi, c_mid),
        (-0.5, 0.0, c_mid, c_hi),
    ]:
        patches.append(
            _make_flat_patch(
                (0.5, y0, z0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, 0.5),
                (+1.0, 0.0, 0.0),
                p_coarse_small,
                uc,
                vc,
                p_fine_small,
                6,
            )
        )
    # Plane 7: y = +0.5, missing (x>=0, z>=0)
    for z0, x0, uc, vc in [
        (-0.5, -0.5, c_lo, c_lo),
        (0.0, -0.5, c_hi, c_mid),
        (-0.5, 0.0, c_mid, c_hi),
    ]:
        patches.append(
            _make_flat_patch(
                (x0, 0.5, z0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.0),
                (0.0, +1.0, 0.0),
                p_coarse_small,
                uc,
                vc,
                p_fine_small,
                7,
            )
        )
    # Plane 8: z = +0.5, missing (x>=0, y>=0)
    for x0, y0, uc, vc in [
        (-0.5, -0.5, c_lo, c_lo),
        (0.0, -0.5, c_hi, c_mid),
        (-0.5, 0.0, c_mid, c_hi),
    ]:
        patches.append(
            _make_flat_patch(
                (x0, y0, 0.5),
                (0.5, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, +1.0),
                p_coarse_small,
                uc,
                vc,
                p_fine_small,
                8,
            )
        )

    return VertexDomain3D(
        name="3d_fichera_corner",
        patches=tuple(patches),
        interior_target=np.array([-0.22, -0.18, 0.15], dtype=float),
        near_vertex_target=np.array([-0.05, -0.05, -0.05], dtype=float),
        exterior_source=np.array([0.65, 0.70, 0.75], dtype=float),
        window_rho=1.15,
    )


def _make_ball_octant_patch_eval(
    patch_id: int,
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build exact evaluator for one of the 12 smooth patches of the ball octant."""

    def _eval(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ub, vb = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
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


def make_3d_ball_octant_domain(
    p_coarse: int = 10,
    p_fine: int = 6,
) -> VertexDomain3D:
    """Construct the unit ball octant ``{x, y, z >= 0, |x| <= 1}``.

    Covers the boundary with 12 smooth non-degenerate quadrilateral patches:
    3 central-projection spherical quads and 9 flat quarter-disk quads
    (3 per coordinate plane), grading fine sub-panels only toward the 3
    straight and 3 curved 90-degree edges.

    Parameters:
        p_coarse: Coarse Gauss-Legendre order per axis per patch.
        p_fine: Fine sub-panel Gauss-Legendre order per axis.

    Returns:
        :class:`VertexDomain3D` instance.
    """
    c_lo = (0.0, 0.04, 0.24, 0.62, 1.0)
    c_hi = (0.0, 0.38, 0.76, 0.96, 1.0)
    patches: list[ParametricPatch3D] = []

    # 3 curved spherical octant quads (singular edges at u=0 and v=0)
    for pid in range(3):
        patches.append(
            ParametricPatch3D(
                eval_fn=_make_ball_octant_patch_eval(pid),
                p_coarse=p_coarse,
                u_cuts=c_lo,
                v_cuts=c_lo,
                p_fine=p_fine,
                plane_id=-1,
                flat_geom=None,
            )
        )

    # 9 flat quarter-disk quads grouped into 3 planes (plane_id 0, 1, 2)
    for face_idx in range(3):
        for sub in range(3):
            pid = 3 + 3 * face_idx + sub
            if sub == 0:
                uc, vc = c_lo, c_lo
            else:
                # u=1 is the curved circular-arc edge, v=0 is the straight axis edge
                uc, vc = c_hi, c_lo
            patches.append(
                ParametricPatch3D(
                    eval_fn=_make_ball_octant_patch_eval(pid),
                    p_coarse=p_coarse,
                    u_cuts=uc,
                    v_cuts=vc,
                    p_fine=p_fine,
                    plane_id=face_idx,
                    flat_geom=None,
                )
            )

    return VertexDomain3D(
        name="3d_ball_octant",
        patches=tuple(patches),
        interior_target=np.array([0.32, 0.28, 0.36], dtype=float),
        near_vertex_target=np.array([0.05, 0.05, 0.05], dtype=float),
        exterior_source=np.array([-0.55, -0.45, -0.50], dtype=float),
        window_rho=1.10,
    )


def _patch_subpanel_nodes(
    patch: ParametricPatch3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D positions, normals, and quadrature weights on a sub-panel."""
    u, wu = gl_panel(order, ua, ub)
    v, wv = gl_panel(order, va, vb)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pos, nrm, jac = patch.eval_fn(uu, vv)
    wts = (wu[:, None] * wv[None, :] * jac).ravel()
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), wts


def _eval_patch_subpanel_block(
    pos_t: np.ndarray,
    patch: ParametricPatch3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int,
    rho: float,
    pde: str,
    param: float,
    part: str,
    same_subpanel: bool = False,
    nq_adapt: int = 18,
) -> tuple[np.ndarray, bool]:
    """Assemble ``(nt, order*order)`` DLP block from a parametric sub-panel.

    Returns ``(block, is_active)`` where ``is_active`` is ``False`` when the
    short-range window truncates the entire interaction to zero.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_t = len(pos_t)
    n_s = order * order

    if part == "long":
        ps, ns, ws = _patch_subpanel_nodes(patch, ua, ub, va, vb, order)
        k_val = dlp_kernel_3d_split(
            pos_t[:, None, :],
            ps[None, :, :],
            ns[None, :, :],
            rho,
            pde,
            param,
            "long",
        )
        return k_val * ws[None, :], True

    # Bounding-sphere / coarse proximity screen for short-range cutoff
    ps, ns, ws = _patch_subpanel_nodes(patch, ua, ub, va, vb, order)
    p_min = np.min(ps, axis=0)
    p_max = np.max(ps, axis=0)
    center = 0.5 * (p_min + p_max)
    half_diag = float(np.linalg.norm(0.5 * (p_max - p_min)))
    diam = max(2.0 * half_diag, 1e-12)
    dist_ctr = np.linalg.norm(pos_t - center[None, :], axis=-1)

    if part == "short" and float(np.min(dist_ctr)) - half_diag > 5.2 * rho:
        return np.zeros((n_t, n_s), dtype=dtype), False

    # Self-subpanel on a curved patch: exact sinh-polar quadrature around each node
    if same_subpanel:
        if patch.plane_id >= 0:
            return np.zeros((n_t, n_s), dtype=dtype), False
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)
        k_mat = np.zeros((n_t, n_s), dtype=dtype)
        du = ub - ua
        dv = vb - va
        # Metric scales from center finite differences
        um = 0.5 * (ua + ub)
        vm = 0.5 * (va + vb)
        eps = 1e-4 * min(du, dv)
        p_u1, _, _ = patch.eval_fn(np.array([um + eps]), np.array([vm]))
        p_u0, _, _ = patch.eval_fn(np.array([um - eps]), np.array([vm]))
        p_v1, _, _ = patch.eval_fn(np.array([um]), np.array([vm + eps]))
        p_v0, _, _ = patch.eval_fn(np.array([um]), np.array([vm - eps]))
        sx = max(float(np.linalg.norm(p_u1 - p_u0)) / (2.0 * eps), 1e-6)
        sy = max(float(np.linalg.norm(p_v1 - p_v0)) / (2.0 * eps), 1e-6)

        for ia, u0 in enumerate(us):
            for ib, v0 in enumerate(vs):
                it = ia * order + ib
                uq, vq, wq = sinh_polar_rect_quad(
                    ua, ub, va, vb, float(u0), float(v0), sx, sy, n_tau=14, n_r=10
                )
                pos_q, nrm_q, jac_q = patch.eval_fn(uq, vq)
                kv = (
                    dlp_kernel_3d_split(
                        pos_t[it, None, :], pos_q, nrm_q, rho, pde, param, part
                    )
                    * jac_q
                    * wq
                )
                l_u = barycentric_lagrange_matrix(us, uq)
                l_v = barycentric_lagrange_matrix(vs, vq)
                basis = (l_u[:, :, None] * l_v[:, None, :]).reshape(len(uq), n_s)
                k_mat[it] = kv @ basis
        return k_mat, True

    # Three-tier classification: far (plain GL), mid (upsampled GL), close (2D sinh)
    active = (
        (dist_ctr - half_diag < 5.2 * rho)
        if part == "short"
        else np.ones(n_t, dtype=bool)
    )
    if not np.any(active):
        return np.zeros((n_t, n_s), dtype=dtype), False

    k_mat = np.zeros((n_t, n_s), dtype=dtype)
    if patch.flat_geom is not None:
        o_s, e1_s, e2_s, n_s_vec = patch.flat_geom
        e1_sq = float(np.dot(e1_s, e1_s))
        e2_sq = float(np.dot(e2_s, e2_s))
        rel_all = pos_t - o_s[None, :]
        up_all = (rel_all @ e1_s) / e1_sq
        vp_all = (rel_all @ e2_s) / e2_sq
        hp_all = np.abs(rel_all @ n_s_vec)
        u_cl_all = np.clip(up_all, ua, ub)
        v_cl_all = np.clip(vp_all, va, vb)
        dist_est = np.sqrt(
            hp_all * hp_all
            + (up_all - u_cl_all) ** 2 * e1_sq
            + (vp_all - v_cl_all) ** 2 * e2_sq
        )
    else:
        dist_est = np.maximum(dist_ctr - half_diag, 0.0)

    far = active & (dist_est > 1.35 * diam)
    mid = active & (~far) & (dist_est > 0.50 * diam)
    near = active & (~far) & (~mid)

    if np.any(far):
        k_mat[far] = (
            dlp_kernel_3d_split(
                pos_t[far, None, :],
                ps[None, :, :],
                ns[None, :, :],
                rho,
                pde,
                param,
                part,
            )
            * ws[None, :]
        )

    if np.any(mid):
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)
        n_mid = max(14, order + 6)
        um, wum = gl_panel(n_mid, ua, ub)
        vm, wvm = gl_panel(n_mid, va, vb)
        lu_m = barycentric_lagrange_matrix(us, um)
        lv_m = barycentric_lagrange_matrix(vs, vm)
        uum, vvm = np.meshgrid(um, vm, indexing="ij")
        pm, nm, jm = patch.eval_fn(uum, vvm)
        wm = (wum[:, None] * wvm[None, :] * jm).ravel()
        km_raw = (
            dlp_kernel_3d_split(
                pos_t[mid, None, :],
                pm.reshape(1, -1, 3),
                nm.reshape(1, -1, 3),
                rho,
                pde,
                param,
                part,
            )
            * wm[None, :]
        ).reshape(-1, n_mid, n_mid)
        k_mat[mid] = np.matmul(lu_m.T, np.matmul(km_raw, lv_m)).reshape(-1, n_s)

    if np.any(near):
        pt_n = pos_t[near]
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)

        if patch.flat_geom is not None:
            o_s, e1_s, e2_s, n_s_vec = patch.flat_geom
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
            scale_u = math.sqrt(e1_sq)
            scale_v = math.sqrt(e2_sq)
        else:
            # Coarse 7x7 seed + 4 vectorized projected Gauss-Newton steps
            ug = np.linspace(ua, ub, 7)
            vg = np.linspace(va, vb, 7)
            uug, vvg = np.meshgrid(ug, vg, indexing="ij")
            pg, _, _ = patch.eval_fn(uug, vvg)
            pg_flat = pg.reshape(-1, 3)
            d_grid = np.linalg.norm(
                pt_n[:, None, :] - pg_flat[None, :, :], axis=-1
            )
            idx_min = np.argmin(d_grid, axis=1)
            u_cl = uug.ravel()[idx_min].copy()
            v_cl = vvg.ravel()[idx_min].copy()
            eps_u = 1e-5 * max(ub - ua, 1e-8)
            eps_v = 1e-5 * max(vb - va, 1e-8)
            for _ in range(4):
                p0, _, _ = patch.eval_fn(u_cl, v_cl)
                pu1, _, _ = patch.eval_fn(u_cl + eps_u, v_cl)
                pu0, _, _ = patch.eval_fn(u_cl - eps_u, v_cl)
                pv1, _, _ = patch.eval_fn(u_cl, v_cl + eps_v)
                pv0, _, _ = patch.eval_fn(u_cl, v_cl - eps_v)
                ju = (pu1 - pu0) / (2.0 * eps_u)
                jv = (pv1 - pv0) / (2.0 * eps_v)
                res_v = pt_n - p0
                g11 = np.sum(ju * ju, axis=-1) + 1e-14
                g12 = np.sum(ju * jv, axis=-1)
                g22 = np.sum(jv * jv, axis=-1) + 1e-14
                b1 = np.sum(ju * res_v, axis=-1)
                b2 = np.sum(jv * res_v, axis=-1)
                det = np.maximum(g11 * g22 - g12 * g12, 1e-24)
                du_step = (g22 * b1 - g12 * b2) / det
                dv_step = (-g12 * b1 + g11 * b2) / det
                u_cl = np.clip(u_cl + du_step, ua, ub)
                v_cl = np.clip(v_cl + dv_step, va, vb)
            p_cl, _, _ = patch.eval_fn(u_cl, v_cl)
            dist = np.linalg.norm(pt_n - p_cl, axis=-1)
            pu1, _, _ = patch.eval_fn(u_cl + eps_u, v_cl)
            pu0, _, _ = patch.eval_fn(u_cl - eps_u, v_cl)
            pv1, _, _ = patch.eval_fn(u_cl, v_cl + eps_v)
            pv0, _, _ = patch.eval_fn(u_cl, v_cl - eps_v)
            scale_u = np.maximum(
                np.linalg.norm(pu1 - pu0, axis=-1) / (2.0 * eps_u), 1e-6
            )
            scale_v = np.maximum(
                np.linalg.norm(pv1 - pv0, axis=-1) / (2.0 * eps_v), 1e-6
            )

        uq, wuq = sinh_quad_1d_batch(ua, ub, u_cl, dist / scale_u, nq_adapt)
        vq, wvq = sinh_quad_1d_batch(va, vb, v_cl, dist / scale_v, nq_adapt)
        l_u = barycentric_lagrange_batch(us, uq)
        l_v = barycentric_lagrange_batch(vs, vq)

        uu_3d = np.broadcast_to(uq[:, :, None], (len(pt_n), nq_adapt, nq_adapt))
        vv_3d = np.broadcast_to(vq[:, None, :], (len(pt_n), nq_adapt, nq_adapt))
        pos_q, nrm_q, jac_q = patch.eval_fn(uu_3d, vv_3d)
        kv = (
            dlp_kernel_3d_split(
                pt_n[:, None, None, :], pos_q, nrm_q, rho, pde, param, part
            )
            * jac_q
            * wuq[:, :, None]
            * wvq[:, None, :]
        )
        res = np.matmul(np.swapaxes(l_u, -1, -2), np.matmul(kv, l_v))
        k_mat[near] = res.reshape(-1, n_s)

    return k_mat, True


def solve_3d_vertex_windowed_rcip(
    domain: VertexDomain3D,
    pde: str = "laplace",
    param: float = 0.0,
    window_rho: float | None = None,
    rtol: float = 1e-12,
) -> WindowedRCIP3DVertexResult:
    """Solve a 3D vertex/edge Dirichlet BIE via strictly local windowed-RCIP.

    Splits :math:`G = G_{\\mathrm{short}}(\\cdot;\\rho) +
    G_{\\mathrm{long}}(\\cdot;\\rho)`, compresses the localized short-range
    graded operator :math:`R = P_W (I_f + K_{\\mathrm{short}}^{\\mathrm{fine}})^{-1}
    P` onto the smooth-patch coarse DOF count :math:`N_c`, solves the compact
    coarse system :math:`(I_c + K_{\\mathrm{long}}^{\\mathrm{coarse}} R)
    \\tilde{\\sigma}_c = f_c` with GMRES, and reconstructs
    :math:`\\sigma_{\\mathrm{fine}} = (I_f + K_{\\mathrm{short}}^{\\mathrm{fine}})
    ^{-1} P \\tilde{\\sigma}_c` for accurate interior and near-vertex evaluation.

    Parameters:
        domain: :class:`VertexDomain3D` specification (cube, Fichera, or ball
            octant).
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        window_rho: Optional override for the Gaussian window scale ``rho``.
        rtol: GMRES relative tolerance.

    Returns:
        :class:`WindowedRCIP3DVertexResult` with accuracy, compression, and
        speedup metrics.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    rho = domain.window_rho if window_rho is None else float(window_rho)
    t0 = time.perf_counter()

    # Enumerate coarse patches and fine graded sub-panels
    coarse_offsets: list[int] = []
    fine_panels: list[tuple[int, float, float, float, float, int]] = []
    fine_offsets: list[int] = []
    c_off = 0
    f_off = 0
    for pid, patch in enumerate(domain.patches):
        coarse_offsets.append(c_off)
        c_off += patch.p_coarse * patch.p_coarse
        for ua, ub in zip(patch.u_cuts[:-1], patch.u_cuts[1:], strict=True):
            for va, vb in zip(patch.v_cuts[:-1], patch.v_cuts[1:], strict=True):
                fine_offsets.append(f_off)
                fine_panels.append((pid, ua, ub, va, vb, patch.p_fine))
                f_off += patch.p_fine * patch.p_fine

    n_coarse = c_off
    n_fine = f_off
    n_fp = len(fine_panels)

    # Build block-diagonal prolongation P and exact quadrature adjoint
    # P_W = W_c^{-1} P^T W_f so that K_long^c @ P_W cancels W_c identically:
    # (K_long^c @ P_W)_{a,j} = (sum_b k_long(x_a^c, y_b^c) P_{j,b}) w_j^f.
    # Substituting tilde_f = P tilde_c into (I_f + P K_long^c P_W M_s^{-1})
    # factors out P directly via I_f P = P I_c without requiring P_W P = I.
    prolong = np.zeros((n_fine, n_coarse), dtype=float)
    restrict = np.zeros((n_coarse, n_fine), dtype=float)
    fp_cursor = 0
    for pid, patch in enumerate(domain.patches):
        pc = patch.p_coarse
        pf = patch.p_fine
        nc_p = pc * pc
        nf_p = pf * pf
        c0 = coarse_offsets[pid]
        uc, wc = gl_panel(pc, 0.0, 1.0)
        vc, wvc = gl_panel(pc, 0.0, 1.0)
        for ua, ub in pairwise(patch.u_cuts):
            uf, wuf = gl_panel(pf, ua, ub)
            p1_u = barycentric_lagrange_matrix(uc, uf)
            pw1_u = (p1_u.T * wuf[None, :]) / wc[:, None]
            for va, vb in pairwise(patch.v_cuts):
                vf, wvf = gl_panel(pf, va, vb)
                p1_v = barycentric_lagrange_matrix(vc, vf)
                pw1_v = (p1_v.T * wvf[None, :]) / wvc[:, None]
                f0 = fine_offsets[fp_cursor]
                prolong[f0 : f0 + nf_p, c0 : c0 + nc_p] = np.kron(p1_u, p1_v)
                restrict[c0 : c0 + nc_p, f0 : f0 + nf_p] = np.kron(pw1_u, pw1_v)
                fp_cursor += 1

    # Assemble localized short-range operator K_short_fine
    pts_f = [
        _patch_subpanel_nodes(domain.patches[pid], ua, ub, va, vb, pf)[0]
        for pid, ua, ub, va, vb, pf in fine_panels
    ]
    k_short = np.zeros((n_fine, n_fine), dtype=dtype)
    active_blocks = 0
    total_blocks = n_fp * n_fp

    for j, (pid_s, ua, ub, va, vb, pf_s) in enumerate(fine_panels):
        patch_s = domain.patches[pid_s]
        fj0 = fine_offsets[j]
        nf_s = pf_s * pf_s
        # Group non-coplanar target sub-panels for vectorized evaluation
        t_indices = [
            i
            for i, (pid_t, _, _, _, _, _) in enumerate(fine_panels)
            if not (
                patch_s.plane_id >= 0
                and domain.patches[pid_t].plane_id == patch_s.plane_id
            )
            and i != j
        ]
        if patch_s.plane_id < 0:
            blk_self, is_act = _eval_patch_subpanel_block(
                pts_f[j],
                patch_s,
                ua,
                ub,
                va,
                vb,
                pf_s,
                rho,
                pde,
                param,
                "short",
                same_subpanel=True,
            )
            if is_act:
                k_short[fj0 : fj0 + nf_s, fj0 : fj0 + nf_s] = -2.0 * blk_self
                active_blocks += 1

        if t_indices:
            pt_all = np.vstack([pts_f[i] for i in t_indices])
            blk_all, is_act = _eval_patch_subpanel_block(
                pt_all,
                patch_s,
                ua,
                ub,
                va,
                vb,
                pf_s,
                rho,
                pde,
                param,
                "short",
                same_subpanel=False,
                nq_adapt=18,
            )
            if is_act:
                row_off = 0
                for i in t_indices:
                    nf_t = len(pts_f[i])
                    fi0 = fine_offsets[i]
                    sub_blk = blk_all[row_off : row_off + nf_t]
                    if np.any(sub_blk):
                        k_short[fi0 : fi0 + nf_t, fj0 : fj0 + nf_s] = -2.0 * sub_blk
                        active_blocks += 1
                    row_off += nf_t

    # Compute compressed local inverse R = P_W @ (I + K_short)^{-1} @ P in-place
    idx_diag = np.arange(n_fine)
    k_short[idx_diag, idx_diag] += 1.0
    lu_fac = lu_factor(k_short, overwrite_a=True)
    z_recon = lu_solve(lu_fac, prolong.astype(dtype))
    r_comp = restrict @ z_recon

    # Assemble smooth coarse K_long_coarse (pure GL, zero singular quadrature)
    pts_c = [
        _patch_subpanel_nodes(patch, 0.0, 1.0, 0.0, 1.0, patch.p_coarse)[0]
        for patch in domain.patches
    ]
    k_long_c = np.zeros((n_coarse, n_coarse), dtype=dtype)
    for j, patch_s in enumerate(domain.patches):
        c0_j = coarse_offsets[j]
        nc_j = patch_s.p_coarse * patch_s.p_coarse
        for i, patch_t in enumerate(domain.patches):
            if patch_s.plane_id >= 0 and patch_t.plane_id == patch_s.plane_id:
                continue
            c0_i = coarse_offsets[i]
            nc_i = patch_t.p_coarse * patch_t.p_coarse
            blk, _ = _eval_patch_subpanel_block(
                pts_c[i],
                patch_s,
                0.0,
                1.0,
                0.0,
                1.0,
                patch_s.p_coarse,
                rho,
                pde,
                param,
                "long",
            )
            k_long_c[c0_i : c0_i + nc_i, c0_j : c0_j + nc_j] = -2.0 * blk

    a_comp = np.eye(n_coarse, dtype=dtype) + k_long_c @ r_comp
    setup_time = time.perf_counter() - t0

    all_pts_c = np.vstack(pts_c)
    rhs_c = -2.0 * free_space_green_3d(
        all_pts_c, domain.exterior_source, pde=pde, param=param
    )

    t1 = time.perf_counter()
    iters = [0]

    def _cb(_: float) -> None:
        iters[0] += 1

    tilde_c, info = gmres(
        a_comp,
        rhs_c,
        rtol=rtol,
        atol=0.0,
        restart=min(100, n_coarse),
        callback=_cb,
        callback_type="pr_norm",
    )
    if info != 0:
        raise RuntimeError(
            f"3D vertex windowed-RCIP GMRES failed on {domain.name} (info={info})"
        )
    solve_time = time.perf_counter() - t1

    # Reconstruct fine graded density sigma_fine = (I + K_short)^{-1} P tilde_c
    sigma_fine = z_recon @ tilde_c

    targets = np.vstack([domain.interior_target, domain.near_vertex_target])
    u_num = np.zeros(2, dtype=dtype)
    for j, (pid_s, ua, ub, va, vb, pf_s) in enumerate(fine_panels):
        fj0 = fine_offsets[j]
        nf_s = pf_s * pf_s
        d_blk, _ = _eval_patch_subpanel_block(
            targets,
            domain.patches[pid_s],
            ua,
            ub,
            va,
            vb,
            pf_s,
            rho,
            pde,
            param,
            "full",
            nq_adapt=22,
        )
        u_num += d_blk @ sigma_fine[fj0 : fj0 + nf_s]

    u_ex = free_space_green_3d(
        targets, domain.exterior_source, pde=pde, param=param
    )
    comp_ratio = float(n_fine) / float(n_coarse)
    speedup = _measure_matvec_speedup(n_coarse, n_fine, dtype)

    return WindowedRCIP3DVertexResult(
        geometry=domain.name,
        pde=pde,
        param=float(param),
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        apply_speedup=speedup,
        short_range_nnz_fraction=float(active_blocks) / float(max(total_blocks, 1)),
        gmres_iters=iters[0],
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0])),
        err_near_vertex=float(abs(u_num[1] - u_ex[1]) / abs(u_ex[1])),
    )
