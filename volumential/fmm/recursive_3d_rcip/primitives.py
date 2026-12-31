# SPDX-License-Identifier: MIT
"""Quadrature, barycentric/trigonometric interpolation, and 2D/3D DLP kernels."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import gmres
from scipy.special import erf, erfc, erfcx, hankel1, kn


# ---------------------------------------------------------------------------
# Quadrature, interpolation, and kernel primitives
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _leggauss_cached(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only 1D Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    t, w = leggauss(order)
    t.setflags(write=False)
    w.setflags(write=False)
    return t, w


def gl_panel(order: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Legendre nodes and weights mapped to ``[a, b]``.

    Parameters:
        order: Number of Gauss-Legendre quadrature nodes.
        a: Left interval endpoint.
        b: Right interval endpoint.

    Returns:
        Tuple ``(nodes, weights)`` of 1D arrays of length ``order``.
    """
    t, w = _leggauss_cached(order)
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
    return barycentric_lagrange_batch(src_nodes, np.asarray(dst_nodes)[None, :])[0]


def _bary_matrix_quiet(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Call ``barycentric_lagrange_matrix`` without benign zero-div warnings."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return barycentric_lagrange_matrix(src, dst)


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
    d_eff = max(float(delta), 1e-14 * (b - a))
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
    delta = np.maximum(delta_arr, 1e-14 * (b - a))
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
                [ta] + [c for c in tau_breaks if ta + 1e-12 < c < tb - 1e-12] + [tb]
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
        s_a = (
            (4.0 / 3.0)
            * inv_sqrt_pi
            * (
                1.0
                - 0.6 * t2
                + (3.0 / 14.0) * t2 * t2
                - (1.0 / 18.0) * t2**3
                + (1.0 / 88.0) * t2**4
            )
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
                -((r_sm[:, None] * ug[None, :]) ** 2)
                - (0.25 * param * param) / (ug[None, :] ** 2)
            )
            fac_sm_vals = (inv_sqrt_pi / np.pi) * np.sum(
                ew_exp * (wg * ug * ug)[None, :], axis=-1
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
            + kr * (-0.125 + kr * (1.0 / 30.0 + kr * (-1.0 / 144.0 + kr / 840.0)))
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


def _run_gmres_rhs(
    linop: Any,
    rhs: np.ndarray,
    rtol: float,
    restart: int,
    label: str,
) -> tuple[np.ndarray, int]:
    """Run GMRES on ``linop x = rhs`` and return ``(sol, n_iters)``."""
    if float(np.linalg.norm(rhs)) == 0.0:
        return np.zeros_like(rhs), 0
    iters = [0]
    sol, info = gmres(
        linop,
        rhs,
        rtol=rtol,
        atol=0.0,
        restart=min(restart, len(rhs)),
        callback=lambda _: iters.__setitem__(0, iters[0] + 1),
        callback_type="pr_norm",
    )
    if info != 0:
        raise RuntimeError(f"GMRES failed on {label} (info={info})")
    return sol, iters[0]
