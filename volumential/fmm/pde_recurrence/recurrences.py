# SPDX-License-Identifier: MIT
"""Exact :math:`L^2(B^d)` orthonormal PDE recurrence evaluators (2D & 3D).

Provides numerically rock-solid, vectorized basis and derivative evaluators for
every symmetric PDE family detected by
:mod:`volumential.fmm.pde_recurrence.symmetry`:

- **2D & 3D Laplace**: real circular/solid-harmonic recurrences orthonormal on
  the unit ball :math:`\\hat{B}^d`, with exact 1--2 term gradients and arbitrary
  higher derivatives :math:`\\partial^{\\boldsymbol{j}}`.
- **2D & 3D Helmholtz & Yukawa**: unconditionally stable Miller downward
  recurrence for reduced cylindrical/spherical Bessel functions
  :math:`f_n(z) = (2n+1)!!\\, j_n(z)/z^n` (and :math:`i_n, J_n, I_n`), smooth at
  :math:`z = 0` and :math:`k \\to 0`, with exact 2-term Cartesian gradients.
- **Anisotropic 2nd-order elliptic & convection--diffusion**: automatic affine
  transform :math:`\\tilde{\\mathbf{x}} = L^{-1}\\mathbf{x}` and exponential
  gauge :math:`e^{-\\tilde{\\mathbf{b}}\\cdot\\tilde{\\mathbf{x}}}` with exact
  chain- and product-rule derivatives.
- **Polyharmonic (:math:`\\Delta^m u = 0`) & Screened Biharmonic /
  Multi-Helmholtz**: exact :math:`L^2(\\hat{B}^d)`-orthonormal Almansi--Jacobi
  basis and smooth radial Gram--Schmidt Laplace+Yukawa/Helmholtz sums.
- **Vector PDE systems**: 2D Goursat & 3D Lamb Stokes (velocity, pressure,
  stress/traction), 3D Papkovich--Neuber / Lamb Navier elasticity, and 3D
  time-harmonic Debye Maxwell (:math:`\\mathbf{M}_{n,m}, \\mathbf{N}_{n,m}`).
- **Volume-grid ``P2M`` / ``L2P`` builder & conditioning audit helpers**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.pde_recurrence.symmetry import (
    PDESymmetryResult,
    detect_pde_symmetry,
)


# ---------------------------------------------------------------------------
# 1. Mode Counts, Indexing, and Shared Radial Quadrature Helpers
# ---------------------------------------------------------------------------


#: Normalization convention for 3D real solid harmonics.
SolidHarmonicNormalization = Literal["orthonormal_ball", "schmidt"]


def scalar_mode_count(order: int, dim: int) -> int:
    """Return number of harmonic/Helmholtz/Yukawa modes of degree ``<= order``."""
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    if dim == 2:
        return 2 * p + 1
    if dim == 3:
        return (p + 1) * (p + 1)
    raise ValueError(f"dim must be 2 or 3, got {dim!r}")


def _default_radius(dim: int, radius: float | None) -> float:
    """Return circumscribing radius :math:`\\sqrt{d}` of :math:`[-1,1]^d` if None."""
    r = math.sqrt(float(dim)) if radius is None else float(radius)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"radius must be finite and > 0, got {radius!r}")
    return r


def _as_points(pts: np.ndarray, dim: int) -> np.ndarray:
    """Validate and coerce point coordinates to contiguous ``(N, dim)`` float64."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != dim:
            raise ValueError(f"1D point must have length {dim}, got {arr.shape}")
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"pts must have shape (N, {dim}), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _column_equilibrate(
    mat: np.ndarray,
    grad: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Scale each basis column to unit RMS norm across sample points."""
    norms = np.linalg.norm(mat, axis=0)
    scale = np.where(norms > 1e-300, 1.0 / norms, 1.0)
    out = mat * scale[None, :]
    out_g = None if grad is None else grad * scale[None, :, None]
    return out, out_g, scale


# ---------------------------------------------------------------------------
# 2. 2D Laplace Orthonormal Recurrence + Arbitrary Derivatives
# ---------------------------------------------------------------------------


def _laplace_2d_raw_cs(
    xh: np.ndarray, yh: np.ndarray, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unnormalized 2D harmonic ``(c_n, s_n) = Re/Im((xh + i*yh)^n)``."""
    n_pts = xh.shape[0]
    p = int(order)
    c = np.empty((n_pts, p + 1), dtype=np.float64)
    s = np.empty((n_pts, p + 1), dtype=np.float64)
    c[:, 0] = 1.0
    s[:, 0] = 0.0
    for n in range(1, p + 1):
        c[:, n] = xh * c[:, n - 1] - yh * s[:, n - 1]
        s[:, n] = yh * c[:, n - 1] + xh * s[:, n - 1]
    return c, s


@lru_cache(maxsize=128)
def _laplace_2d_weights(order: int) -> np.ndarray:
    """Return :math:`L^2(\\hat{B}^2)` orthonormalization weights."""
    p = int(order)
    w = np.empty(2 * p + 1, dtype=np.float64)
    w[0] = 1.0 / math.sqrt(math.pi)
    for n in range(1, p + 1):
        wn = math.sqrt(2.0 * (n + 1) / math.pi)
        w[2 * n - 1] = wn
        w[2 * n] = wn
    w.setflags(write=False)
    return w


def eval_laplace_2d(
    pts: np.ndarray,
    order: int,
    *,
    radius: float | None = None,
    return_grad: bool = False,
    deriv: tuple[int, int] | None = None,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate :math:`L^2(\\hat{B}^2)`-orthonormal 2D harmonic basis at *pts*.

    Mode layout for degree ``n = 0 .. order`` (total ``2 * order + 1`` modes):
    ``0 -> (n=0)``, ``2*n - 1 -> cos(n*theta)``, ``2*n -> sin(n*theta)``.

    Parameters
    ----------
    pts:
        Evaluation points of shape ``(N, 2)``.
    order:
        Maximum harmonic degree :math:`p \\ge 0`.
    radius:
        Ball scaling radius :math:`R` (defaults to :math:`\\sqrt{2}`).
    return_grad:
        If ``True`` (and ``deriv is None``), return ``(vals, grad)`` where
        ``grad`` has shape ``(N, 2*p+1, 2)``.
    deriv:
        Optional multi-index ``(jx, jy)`` to evaluate
        :math:`\\partial_x^{j_x} \\partial_y^{j_y} \\Phi(\\mathbf{x})` via the
        exact 1-term analytic derivative formula.
    equilibrate:
        If ``True``, normalize columns to unit Euclidean norm on *pts*.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    xy = _as_points(pts, 2)
    r_sc = _default_radius(2, radius)
    inv_r = 1.0 / r_sc
    xh = xy[:, 0] * inv_r
    yh = xy[:, 1] * inv_r
    n_pts = xy.shape[0]
    n_modes = 2 * p + 1
    w = _laplace_2d_weights(p)
    c, s = _laplace_2d_raw_cs(xh, yh, p)

    if deriv is not None:
        jx, jy = int(deriv[0]), int(deriv[1])
        if jx < 0 or jy < 0:
            raise ValueError(f"Derivative orders must be >= 0, got {deriv!r}")
        j_tot = jx + jy
        out = np.zeros((n_pts, n_modes), dtype=np.float64)
        if j_tot == 0:
            out[:, 0] = w[0]
            for n in range(1, p + 1):
                out[:, 2 * n - 1] = w[2 * n - 1] * c[:, n]
                out[:, 2 * n] = w[2 * n] * s[:, n]
            return out
        # d^jx_x d^jy_y (c_n + i s_n) =
        #   (n!/(n-j)!) * R^{-j} * i^{jy} * (c_{n-j} + i s_{n-j})
        phase_mod = jy & 3
        inv_rj = inv_r**j_tot
        for n in range(max(1, j_tot), p + 1):
            fac = float(math.factorial(n) // math.factorial(n - j_tot)) * inv_rj
            cn_j = c[:, n - j_tot]
            sn_j = s[:, n - j_tot]
            if phase_mod == 0:
                dc, ds = cn_j, sn_j
            elif phase_mod == 1:
                dc, ds = -sn_j, cn_j
            elif phase_mod == 2:
                dc, ds = -cn_j, -sn_j
            else:
                dc, ds = sn_j, -cn_j
            out[:, 2 * n - 1] = (w[2 * n - 1] * fac) * dc
            out[:, 2 * n] = (w[2 * n] * fac) * ds
        return out

    vals = np.empty((n_pts, n_modes), dtype=np.float64)
    vals[:, 0] = w[0]
    for n in range(1, p + 1):
        vals[:, 2 * n - 1] = w[2 * n - 1] * c[:, n]
        vals[:, 2 * n] = w[2 * n] * s[:, n]

    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals

    grad = np.zeros((n_pts, n_modes, 2), dtype=np.float64)
    for n in range(1, p + 1):
        fac = float(n) * inv_r
        wn = w[2 * n - 1] * fac
        grad[:, 2 * n - 1, 0] = wn * c[:, n - 1]
        grad[:, 2 * n - 1, 1] = -wn * s[:, n - 1]
        grad[:, 2 * n, 0] = wn * s[:, n - 1]
        grad[:, 2 * n, 1] = wn * c[:, n - 1]

    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


# ---------------------------------------------------------------------------
# 3. 3D Laplace Orthonormal Solid Harmonics + Exact Derivatives
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def laplace_3d_recurrence_tables(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return precomputed 3D real solid-harmonic recurrence coefficients.

    Returns ``(a_nm, b_nm, w_nm, sec_c, sub_c)`` where:

    - ``a_nm, b_nm, w_nm`` have shape ``((order + 1)**2,)`` indexed by
      ``idx(n, m) = n * (n + 1) + m``.
    - ``sec_c`` has shape ``(order + 1,)`` with ``sec_c[m] = sqrt((2m-1)/(2m))``.
    - ``sub_c`` has shape ``(order + 1,)`` with ``sub_c[m] = sqrt(2m+1)``.
    """
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    a_nm = np.zeros(n_modes, dtype=np.float64)
    b_nm = np.zeros(n_modes, dtype=np.float64)
    w_nm = np.zeros(n_modes, dtype=np.float64)
    sec_c = np.zeros(p + 1, dtype=np.float64)
    sub_c = np.zeros(p + 1, dtype=np.float64)

    for m in range(p + 1):
        sec_c[m] = 1.0 if m == 0 else math.sqrt((2.0 * m - 1.0) / (2.0 * m))
        sub_c[m] = math.sqrt(2.0 * m + 1.0)

    for n in range(p + 1):
        w0 = math.sqrt((2.0 * n + 1.0) * (2.0 * n + 3.0) / (4.0 * math.pi))
        wm = math.sqrt((2.0 * n + 1.0) * (2.0 * n + 3.0) / (2.0 * math.pi))
        w_nm[n * (n + 1)] = w0
        for m in range(1, n + 1):
            w_nm[n * (n + 1) + m] = wm
            w_nm[n * (n + 1) - m] = wm
        for m in range(n - 1):
            denom = math.sqrt(float(n * n - m * m))
            a_val = (2.0 * n - 1.0) / denom
            b_val = math.sqrt(float((n - 1) * (n - 1) - m * m)) / denom
            a_nm[n * (n + 1) + m] = a_val
            b_nm[n * (n + 1) + m] = b_val
            if m > 0:
                a_nm[n * (n + 1) - m] = a_val
                b_nm[n * (n + 1) - m] = b_val

    for arr in (a_nm, b_nm, w_nm, sec_c, sub_c):
        arr.setflags(write=False)
    return a_nm, b_nm, w_nm, sec_c, sub_c


def _laplace_3d_raw_cs(
    xh: np.ndarray, yh: np.ndarray, zh: np.ndarray, order: int
) -> np.ndarray:
    """Evaluate Schmidt-normalized real solid harmonics ``H_raw`` of shape
    ``(N, (order+1)^2)`` where ``idx(n, +m) = C_n^m`` and ``idx(n, -m) = S_n^m``.
    """
    p = int(order)
    n_pts = xh.shape[0]
    n_modes = (p + 1) * (p + 1)
    a_nm, b_nm, _, sec_c, sub_c = laplace_3d_recurrence_tables(p)
    r2 = xh * xh + yh * yh + zh * zh

    out = np.empty((n_pts, n_modes), dtype=np.float64)
    cm = np.ones(n_pts, dtype=np.float64)
    sm = np.zeros(n_pts, dtype=np.float64)

    for m in range(p + 1):
        if m > 0:
            sc = sec_c[m]
            nc = sc * (xh * cm - yh * sm)
            ns = sc * (yh * cm + xh * sm)
            cm, sm = nc, ns

        c2 = cm
        s2 = sm
        out[:, m * (m + 1) + m] = c2
        if m > 0:
            out[:, m * (m + 1) - m] = s2

        if m + 1 <= p:
            sb = sub_c[m] * zh
            c1 = sb * c2
            s1 = sb * s2
            out[:, (m + 1) * (m + 2) + m] = c1
            if m > 0:
                out[:, (m + 1) * (m + 2) - m] = s1

            for n in range(m + 2, p + 1):
                idx_p = n * (n + 1) + m
                an_z = a_nm[idx_p] * zh
                bn_r2 = b_nm[idx_p] * r2
                c0 = an_z * c1 - bn_r2 * c2
                out[:, idx_p] = c0
                if m > 0:
                    s0 = an_z * s1 - bn_r2 * s2
                    out[:, n * (n + 1) - m] = s0
                    s2, s1 = s1, s0
                c2, c1 = c1, c0

    return out


def _laplace_3d_raw_grad(raw: np.ndarray, order: int, inv_r: float) -> np.ndarray:
    """Compute exact 1--2 term Cartesian gradient of raw 3D solid harmonics."""
    p = int(order)
    n_pts = raw.shape[0]
    n_modes = (p + 1) * (p + 1)
    grad = np.zeros((n_pts, n_modes, 3), dtype=np.float64)

    for n in range(1, p + 1):
        # m = 0
        idx0 = n * (n + 1)
        grad[:, idx0, 2] = (float(n) * inv_r) * raw[:, (n - 1) * n]
        if n >= 2:
            c_xy = -math.sqrt(float(n * (n - 1))) * inv_r
            grad[:, idx0, 0] = c_xy * raw[:, (n - 1) * n + 1]
            grad[:, idx0, 1] = c_xy * raw[:, (n - 1) * n - 1]

        # m >= 1
        for m in range(1, n + 1):
            idx_c = n * (n + 1) + m
            idx_s = n * (n + 1) - m
            if m <= n - 1:
                cz = math.sqrt(float(n * n - m * m)) * inv_r
                grad[:, idx_c, 2] = cz * raw[:, (n - 1) * n + m]
                grad[:, idx_s, 2] = cz * raw[:, (n - 1) * n - m]

            alpha = 0.5 * math.sqrt(float((n + m) * (n + m - 1))) * inv_r
            c_m1 = raw[:, (n - 1) * n + (m - 1)]
            s_m1 = raw[:, (n - 1) * n - (m - 1)] if m > 1 else None

            gx_c = alpha * c_m1
            gx_s = alpha * s_m1 if s_m1 is not None else np.zeros(n_pts)
            gy_c = -alpha * s_m1 if s_m1 is not None else np.zeros(n_pts)
            gy_s = alpha * c_m1

            if m + 1 <= n - 1:
                beta = 0.5 * math.sqrt(float((n - m) * (n - m - 1))) * inv_r
                c_p1 = raw[:, (n - 1) * n + (m + 1)]
                s_p1 = raw[:, (n - 1) * n - (m + 1)]
                gx_c = gx_c - beta * c_p1
                gx_s = gx_s - beta * s_p1
                gy_c = gy_c - beta * s_p1
                gy_s = gy_s + beta * c_p1

            grad[:, idx_c, 0] = gx_c
            grad[:, idx_c, 1] = gy_c
            grad[:, idx_s, 0] = gx_s
            grad[:, idx_s, 1] = gy_s

    return grad


@lru_cache(maxsize=64)
def _laplace_3d_diff_ops_raw(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact sparse differentiation matrices ``(Dx, Dy, Dz)`` on raw
    unit-radius 3D solid harmonics ``raw @ D_axis^T == d(raw)/d(hat_axis)``.
    """
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    dx = np.zeros((n_modes, n_modes), dtype=np.float64)
    dy = np.zeros((n_modes, n_modes), dtype=np.float64)
    dz = np.zeros((n_modes, n_modes), dtype=np.float64)

    for n in range(1, p + 1):
        idx0 = n * (n + 1)
        dz[idx0, (n - 1) * n] = float(n)
        if n >= 2:
            c_xy = -math.sqrt(float(n * (n - 1)))
            dx[idx0, (n - 1) * n + 1] = c_xy
            dy[idx0, (n - 1) * n - 1] = c_xy
        for m in range(1, n + 1):
            idx_c = n * (n + 1) + m
            idx_s = n * (n + 1) - m
            if m <= n - 1:
                cz = math.sqrt(float(n * n - m * m))
                dz[idx_c, (n - 1) * n + m] = cz
                dz[idx_s, (n - 1) * n - m] = cz
            alpha = 0.5 * math.sqrt(float((n + m) * (n + m - 1)))
            dx[idx_c, (n - 1) * n + (m - 1)] += alpha
            dy[idx_s, (n - 1) * n + (m - 1)] += alpha
            if m > 1:
                dx[idx_s, (n - 1) * n - (m - 1)] += alpha
                dy[idx_c, (n - 1) * n - (m - 1)] -= alpha
            if m + 1 <= n - 1:
                beta = 0.5 * math.sqrt(float((n - m) * (n - m - 1)))
                dx[idx_c, (n - 1) * n + (m + 1)] -= beta
                dx[idx_s, (n - 1) * n - (m + 1)] -= beta
                dy[idx_c, (n - 1) * n - (m + 1)] -= beta
                dy[idx_s, (n - 1) * n + (m + 1)] += beta

    for mat in (dx, dy, dz):
        mat.setflags(write=False)
    return dx, dy, dz


@lru_cache(maxsize=128)
def _schmidt_perm_from_orthonormal(order: int) -> np.ndarray:
    """Return index permutation mapping ``idx(n, m) = n*(n+1)+m`` ordering to
    ``exp_m2l`` Schmidt ordering ``(n^2, n^2+2m-1, n^2+2m)``.
    """
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    perm = np.empty(n_modes, dtype=np.int32)
    for n in range(p + 1):
        base = n * n
        perm[base] = n * (n + 1)
        for m in range(1, n + 1):
            perm[base + 2 * m - 1] = n * (n + 1) + m
            perm[base + 2 * m] = n * (n + 1) - m
    perm.setflags(write=False)
    return perm


@lru_cache(maxsize=128)
def _schmidt_weights_in_schmidt_order(order: int) -> np.ndarray:
    """Return Schmidt-normalization weights in ``exp_m2l`` ordering
    (``1.0`` for ``m = 0``, ``sqrt(2)`` for ``m >= 1``).
    """
    p = int(order)
    w = np.full((p + 1) * (p + 1), math.sqrt(2.0), dtype=np.float64)
    for n in range(p + 1):
        w[n * n] = 1.0
    w.setflags(write=False)
    return w


def eval_laplace_3d(
    pts: np.ndarray,
    order: int,
    *,
    radius: float | None = None,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    return_grad: bool = False,
    deriv: tuple[int, int, int] | None = None,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D real solid harmonics via pure Cartesian trig-free 3-term
    recurrence in ``(x, y, z, r^2)``.

    Supports two normalizations:

    - ``"orthonormal_ball"`` (default): :math:`L^2(\\hat{B}^3)`-orthonormal
      basis with ``idx(n, m) = n * (n + 1) + m`` and default ``radius=sqrt(3)``.
    - ``"schmidt"``: exact Schmidt-normalized :math:`r^n S_n^m` matching
      :func:`volumential.fmm.exp_m2l.eval_regular_solid_harmonics` with
      ``idx(n, 0) = n^2``, ``idx(n, +m) = n^2 + 2m - 1``,
      ``idx(n, -m) = n^2 + 2m`` and default ``radius=1.0``.

    Parameters
    ----------
    pts:
        Evaluation points of shape ``(N, 3)``.
    order:
        Maximum spherical harmonic degree :math:`p \\ge 0`.
    radius:
        Ball scaling radius :math:`R` (defaults to :math:`\\sqrt{3}` for
        ``"orthonormal_ball"`` and ``1.0`` for ``"schmidt"``).
    normalization:
        ``"orthonormal_ball"`` or ``"schmidt"``.
    return_grad:
        If ``True`` (and ``deriv is None``), return ``(vals, grad)`` with
        ``grad`` of shape ``(N, (p+1)^2, 3)``.
    deriv:
        Optional multi-index ``(jx, jy, jz)`` for exact arbitrary partial
        derivatives :math:`\\partial_x^{j_x} \\partial_y^{j_y} \\partial_z^{j_z}
        \\Phi(\\mathbf{x})`.
    equilibrate:
        If ``True``, normalize basis columns to unit Euclidean norm on *pts*.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    if normalization not in ("orthonormal_ball", "schmidt"):
        raise ValueError(
            f"normalization must be 'orthonormal_ball' or 'schmidt', "
            f"got {normalization!r}"
        )
    xyz = _as_points(pts, 3)
    if radius is None:
        r_sc = 1.0 if normalization == "schmidt" else math.sqrt(3.0)
    else:
        r_sc = _default_radius(3, radius)
    inv_r = 1.0 / r_sc
    xh = xyz[:, 0] * inv_r
    yh = xyz[:, 1] * inv_r
    zh = xyz[:, 2] * inv_r

    _, _, w_nm, _, _ = laplace_3d_recurrence_tables(p)
    raw = _laplace_3d_raw_cs(xh, yh, zh, p)

    def _finalize(arr_raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
        if normalization == "schmidt":
            perm = _schmidt_perm_from_orthonormal(p)
            w_s = _schmidt_weights_in_schmidt_order(p)
            if arr_raw.ndim == 2:
                return arr_raw[:, perm] * (w_s[None, :] * scale)
            return arr_raw[:, perm, :] * (w_s[None, :, None] * scale)
        if arr_raw.ndim == 2:
            return arr_raw * (w_nm[None, :] * scale)
        return arr_raw * (w_nm[None, :, None] * scale)

    if deriv is not None:
        jx, jy, jz = int(deriv[0]), int(deriv[1]), int(deriv[2])
        if jx < 0 or jy < 0 or jz < 0:
            raise ValueError(f"Derivative orders must be >= 0, got {deriv!r}")
        j_tot = jx + jy + jz
        if j_tot == 0:
            return _finalize(raw)
        if j_tot > p:
            return np.zeros_like(raw)
        dx_m, dy_m, dz_m = _laplace_3d_diff_ops_raw(p)
        cur = raw
        for _ in range(jx):
            cur = cur @ dx_m.T
        for _ in range(jy):
            cur = cur @ dy_m.T
        for _ in range(jz):
            cur = cur @ dz_m.T
        return _finalize(cur, scale=inv_r**j_tot)

    vals = _finalize(raw)
    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals

    grad_raw = _laplace_3d_raw_grad(raw, p, inv_r)
    grad = _finalize(grad_raw)
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


# ---------------------------------------------------------------------------
# 4. Unconditionally Stable Miller Downward Reduced Bessel Evaluators
# ---------------------------------------------------------------------------


def _f0_f1_spherical_j(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``f_0(z) = sin(z)/z`` and ``f_1(z) = 3*(sin(z)-z*cos(z))/z^3``."""
    z2 = z * z
    small = np.abs(z) < 0.05
    z_safe = np.where(small, 1.0, z)
    f0 = np.where(
        small,
        1.0
        - z2
        * (1.0 / 6.0 - z2 * (1.0 / 120.0 - z2 * (1.0 / 5040.0 - z2 / 362880.0))),
        np.sin(z_safe) / z_safe,
    )
    f1 = np.where(
        small,
        1.0
        - z2 * (0.1 - z2 * (1.0 / 280.0 - z2 * (1.0 / 15120.0 - z2 / 1330560.0))),
        3.0
        * (np.sin(z_safe) - z_safe * np.cos(z_safe))
        / (z_safe * z_safe * z_safe),
    )
    return f0, f1


def reduced_spherical_bessel_j(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate :math:`f_n(z) = (2n+1)!!\\, j_n(z) / z^n` for ``n = 0..order``
    via unconditionally stable Miller downward recurrence.

    Smooth and exact at :math:`z = 0` (:math:`f_n(0) = 1`), tiny :math:`z`
    (:math:`z = 10^{-6}`), zeros of :math:`j_0`, and high orders :math:`p \\ge 48`.
    """
    p = int(order)
    z_arr = np.asarray(z, dtype=np.float64)
    flat_z = np.ravel(z_arr)
    z2 = flat_z * flat_z
    z_max = float(np.max(np.abs(flat_z))) if flat_z.size > 0 else 0.0

    # Choose conservative Miller start index strictly above both p and z_max
    n_start = max(
        p + 28,
        math.ceil(z_max + 4.5 * math.sqrt(max(z_max, 1.0)) + 28.0),
    )
    n_start = max(n_start, p + 2)

    q_next = np.zeros(flat_z.size, dtype=np.float64)
    q_curr = np.ones(flat_z.size, dtype=np.float64)
    stored = np.empty((flat_z.size, p + 1), dtype=np.float64)

    for n in range(n_start, 0, -1):
        if n <= p:
            stored[:, n] = q_curr
        coef = 1.0 / float((2 * n + 1) * (2 * n + 3))
        q_prev = q_curr - (coef * z2) * q_next
        q_next = q_curr
        q_curr = q_prev
        if (n & 31) == 0 and flat_z.size > 0:
            mag = np.maximum(np.abs(q_curr), np.abs(q_next))
            need = (mag > 1e100) | ((mag > 0.0) & (mag < 1e-100))
            if np.any(need):
                sc = np.where(need, 1.0 / np.where(need, mag, 1.0), 1.0)
                q_curr *= sc
                q_next *= sc
                hi = min(p, n - 1)
                if hi >= 0:
                    # Rescale already-stored entries for n_stored >= n
                    pass
                if n <= p:
                    stored[:, n : p + 1] *= sc[:, None]
    stored[:, 0] = q_curr

    # Exact dual-mode normalization avoiding zeros of j_0(z) = sin(z)/z
    f0, f1 = _f0_f1_spherical_j(flat_z)
    q0 = stored[:, 0]
    q1 = stored[:, 1] if p >= 1 else q_next
    use_f0 = np.abs(q0) >= 0.5 * np.abs(q1)
    scale = np.where(
        use_f0,
        f0 / np.where(use_f0, q0, 1.0),
        f1 / np.where(use_f0, 1.0, q1),
    )
    out = stored * scale[:, None]
    return out.reshape((*z_arr.shape, p + 1))


def reduced_spherical_bessel_i(
    order: int, z: np.ndarray, *, exp_shift: float = 0.0
) -> np.ndarray:
    """Evaluate :math:`e^{-\\mathrm{exp\\_shift}} (2n+1)!!\\, i_n(z) / z^n`
    for ``n = 0..order`` via unconditionally stable Miller downward recurrence.

    Passing ``exp_shift = kappa * R`` prevents overflow at arbitrarily large
    :math:`\\kappa R` while keeping all basis values strictly :math:`O(1)`.
    """
    p = int(order)
    z_arr = np.asarray(z, dtype=np.float64)
    flat_z = np.abs(np.ravel(z_arr))
    z2 = flat_z * flat_z
    z_max = float(np.max(flat_z)) if flat_z.size > 0 else 0.0

    n_start = max(
        p + 28,
        math.ceil(z_max + 4.5 * math.sqrt(max(z_max, 1.0)) + 28.0),
    )

    q_next = np.zeros(flat_z.size, dtype=np.float64)
    q_curr = np.ones(flat_z.size, dtype=np.float64)
    stored = np.empty((flat_z.size, p + 1), dtype=np.float64)

    for n in range(n_start, 0, -1):
        if n <= p:
            stored[:, n] = q_curr
        coef = 1.0 / float((2 * n + 1) * (2 * n + 3))
        q_prev = q_curr + (coef * z2) * q_next
        q_next = q_curr
        q_curr = q_prev
        if (n & 31) == 0 and flat_z.size > 0:
            need = q_curr > 1e100
            if np.any(need):
                sc = np.where(need, 1.0 / np.where(need, q_curr, 1.0), 1.0)
                q_curr *= sc
                q_next *= sc
                if n <= p:
                    stored[:, n : p + 1] *= sc[:, None]
    stored[:, 0] = q_curr

    # Exact exp(-exp_shift) * sinh(z)/z (strictly positive, zero cancellation)
    small = flat_z < 1e-3
    z_safe = np.where(small, 1.0, flat_z)
    f0_shifted = np.where(
        small,
        np.exp(-exp_shift)
        * (1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0))),
        (np.exp(z_safe - exp_shift) - np.exp(-z_safe - exp_shift)) / (2.0 * z_safe),
    )
    scale = f0_shifted / stored[:, 0]
    out = stored * scale[:, None]
    return out.reshape((*z_arr.shape, p + 1))


def reduced_cylindrical_bessel_j(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate :math:`f_n^{(2D)}(z) = 2^n n!\\, J_n(z) / z^n` for ``n = 0..order``
    via unconditionally stable Miller downward recurrence with Neumann sum
    normalization :math:`J_0(z) + 2\\sum_{k\\ge 1} J_{2k}(z) = 1`.
    """
    p = int(order)
    z_arr = np.asarray(z, dtype=np.float64)
    flat_z = np.abs(np.ravel(z_arr))
    z2 = flat_z * flat_z
    z_max = float(np.max(flat_z)) if flat_z.size > 0 else 0.0

    n_start = max(
        p + 32,
        math.ceil(z_max + 4.5 * math.sqrt(max(z_max, 1.0)) + 32.0),
    )
    if (n_start & 1) == 1:
        n_start += 1

    # March down in J_n ratios via scaled recurrence:
    # f_{n-1} = f_n - (z^2 / (4*n*(n+1))) * f_{n+1}
    # Maintain Neumann sum S = sum_{k>=1} 2 * ((z/2)^(2k) / (2k)!) * q_{2k}
    # using log-safe incremental weights w_{2k} = (z/2)^{2k} / (2k)!
    # Wait: compute w_{2k} upward from k=0..n_start//2 first (cheap, 1D in k)
    q_next = np.zeros(flat_z.size, dtype=np.float64)
    q_curr = np.ones(flat_z.size, dtype=np.float64)
    stored = np.empty((flat_z.size, p + 1), dtype=np.float64)

    # Precompute even-order Neumann weights w_k = (z/2)^{2k} / (2k)!
    half_n = n_start // 2
    half_z2 = 0.25 * z2
    w_even = np.empty((flat_z.size, half_n + 1), dtype=np.float64)
    w_even[:, 0] = 1.0
    for k in range(1, half_n + 1):
        w_even[:, k] = w_even[:, k - 1] * (half_z2 / float((2 * k - 1) * (2 * k)))

    neumann = np.zeros(flat_z.size, dtype=np.float64)
    for n in range(n_start, 0, -1):
        if n <= p:
            stored[:, n] = q_curr
        if (n & 1) == 0:
            neumann += 2.0 * w_even[:, n // 2] * q_curr
        coef = 0.25 / float(n * (n + 1))
        q_prev = q_curr - (coef * z2) * q_next
        q_next = q_curr
        q_curr = q_prev
        if (n & 31) == 0 and flat_z.size > 0:
            mag = np.maximum(np.abs(q_curr), np.abs(q_next))
            need = (mag > 1e100) | ((mag > 0.0) & (mag < 1e-100))
            if np.any(need):
                sc = np.where(need, 1.0 / np.where(need, mag, 1.0), 1.0)
                q_curr *= sc
                q_next *= sc
                neumann *= sc
                if n <= p:
                    stored[:, n : p + 1] *= sc[:, None]
    stored[:, 0] = q_curr
    neumann += q_curr

    scale = 1.0 / neumann
    out = stored * scale[:, None]
    return out.reshape((*z_arr.shape, p + 1))


def reduced_cylindrical_bessel_i(
    order: int, z: np.ndarray, *, exp_shift: float = 0.0
) -> np.ndarray:
    """Evaluate :math:`e^{-\\mathrm{exp\\_shift}} 2^n n!\\, I_n(z) / z^n` for
    ``n = 0..order`` via Miller downward recurrence with strictly positive sum
    normalization :math:`e^{-z}(I_0(z) + 2\\sum_{k\\ge 1} I_k(z)) = 1`.
    """
    p = int(order)
    z_arr = np.asarray(z, dtype=np.float64)
    flat_z = np.abs(np.ravel(z_arr))
    z2 = flat_z * flat_z
    z_max = float(np.max(flat_z)) if flat_z.size > 0 else 0.0

    n_start = max(
        p + 32,
        math.ceil(z_max + 4.5 * math.sqrt(max(z_max, 1.0)) + 32.0),
    )

    # Precompute weights w_n = (z/2)^n / n!
    half_z = 0.5 * flat_z
    w_all = np.empty((flat_z.size, n_start + 1), dtype=np.float64)
    w_all[:, 0] = 1.0
    for k in range(1, n_start + 1):
        w_all[:, k] = w_all[:, k - 1] * (half_z / float(k))

    q_next = np.zeros(flat_z.size, dtype=np.float64)
    q_curr = np.ones(flat_z.size, dtype=np.float64)
    stored = np.empty((flat_z.size, p + 1), dtype=np.float64)
    pos_sum = np.zeros(flat_z.size, dtype=np.float64)

    for n in range(n_start, 0, -1):
        if n <= p:
            stored[:, n] = q_curr
        pos_sum += 2.0 * w_all[:, n] * q_curr
        coef = 0.25 / float(n * (n + 1))
        q_prev = q_curr + (coef * z2) * q_next
        q_next = q_curr
        q_curr = q_prev
        if (n & 31) == 0 and flat_z.size > 0:
            need = (q_curr > 1e100) | (pos_sum > 1e100)
            if np.any(need):
                mag = np.maximum(q_curr, pos_sum)
                sc = np.where(need, 1.0 / np.where(need, mag, 1.0), 1.0)
                q_curr *= sc
                q_next *= sc
                pos_sum *= sc
                if n <= p:
                    stored[:, n : p + 1] *= sc[:, None]
    stored[:, 0] = q_curr
    pos_sum += q_curr

    # e^{-exp_shift} * I_n = e^{z - exp_shift} * (e^{-z} I_n)
    scale = np.exp(flat_z - exp_shift) / pos_sum
    out = stored * scale[:, None]
    return out.reshape((*z_arr.shape, p + 1))


# ---------------------------------------------------------------------------
# 5. 2D & 3D Helmholtz and Yukawa L^2(B^d)-Orthonormal Evaluators
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _radial_l2_norms_bessel(
    dim: int,
    order: int,
    kind: str,
    param_r_key: float,
) -> np.ndarray:
    """Compute :math:`\\sqrt{\\int_0^1 (f_n(\\alpha\\hat{r}) \\hat{r}^n)^2
    \\hat{r}^{d-1}\\, d\\hat{r}}` for ``n = 0..order`` via Gauss--Legendre
    quadrature (with ``exp_shift = alpha`` for Yukawa to prevent overflow).
    """
    p = int(order)
    alpha = float(param_r_key)
    q = max(2 * p + 24, math.ceil(2.5 * alpha) + 24)
    t_gl, w_gl = leggauss(q)
    r_hat = 0.5 * (t_gl + 1.0)
    w_r = 0.5 * w_gl
    z_q = alpha * r_hat

    if dim == 2:
        if kind == "helmholtz":
            fn = reduced_cylindrical_bessel_j(p, z_q)
        else:
            fn = reduced_cylindrical_bessel_i(p, z_q, exp_shift=alpha)
    elif kind == "helmholtz":
        fn = reduced_spherical_bessel_j(p, z_q)
    else:
        fn = reduced_spherical_bessel_i(p, z_q, exp_shift=alpha)

    n_arr = np.arange(p + 1, dtype=np.float64)
    # r_hat^(2n + d - 1)
    r_pows = r_hat[:, None] ** (2.0 * n_arr[None, :] + float(dim - 1))
    integrals = np.sum((w_r[:, None] * r_pows) * (fn * fn), axis=0)
    norms = np.sqrt(np.maximum(integrals, 1e-300))
    norms.setflags(write=False)
    return norms


def _quantize_param(val: float) -> float:
    """Quantize a floating parameter cleanly for LRU norm caching."""
    return float(f"{float(val):.14g}")


def _eval_bessel_2d(
    pts: np.ndarray,
    order: int,
    param: float,
    *,
    kind: str,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Shared 2D Helmholtz/Yukawa :math:`L^2(\\hat{B}^2)`-orthonormal evaluator."""
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    xy = _as_points(pts, 2)
    r_sc = _default_radius(2, radius)
    inv_r = 1.0 / r_sc
    xh = xy[:, 0] * inv_r
    yh = xy[:, 1] * inv_r
    r_phys = np.hypot(xy[:, 0], xy[:, 1])
    alpha = abs(float(param)) * r_sc
    z = abs(float(param)) * r_phys
    n_pts = xy.shape[0]
    n_modes = 2 * p + 1

    # Compute reduced Bessel up to p + 1 when gradients are requested
    p_eval = p + 1 if return_grad else p
    if kind == "helmholtz":
        fn = reduced_cylindrical_bessel_j(p_eval, z)
        sign_d = -1.0
    else:
        fn = reduced_cylindrical_bessel_i(p_eval, z, exp_shift=alpha)
        sign_d = 1.0

    rad_norms = _radial_l2_norms_bessel(2, p, kind, _quantize_param(alpha))
    # Angular norm on S^1: 1/sqrt(2*pi) for n=0, 1/sqrt(pi) for n>=1
    ang_w = np.empty(p + 1, dtype=np.float64)
    ang_w[0] = 1.0 / (math.sqrt(2.0 * math.pi) * rad_norms[0])
    for n in range(1, p + 1):
        ang_w[n] = 1.0 / (math.sqrt(math.pi) * rad_norms[n])

    c, s = _laplace_2d_raw_cs(xh, yh, p)
    vals = np.empty((n_pts, n_modes), dtype=np.float64)
    vals[:, 0] = ang_w[0] * fn[:, 0]
    for n in range(1, p + 1):
        scale_n = ang_w[n] * fn[:, n]
        vals[:, 2 * n - 1] = scale_n * c[:, n]
        vals[:, 2 * n] = scale_n * s[:, n]

    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals

    grad = np.zeros((n_pts, n_modes, 2), dtype=np.float64)
    p2 = float(param) * float(param)
    # n = 0: grad[f_0(kr)] = sign_d * (p^2 / 2) * f_1(kr) * x
    g0_rad = (ang_w[0] * sign_d * 0.5 * p2) * fn[:, 1]
    grad[:, 0, 0] = g0_rad * xy[:, 0]
    grad[:, 0, 1] = g0_rad * xy[:, 1]
    for n in range(1, p + 1):
        # Term 1: f_n * grad(h_n)
        t1 = (ang_w[n] * float(n) * inv_r) * fn[:, n]
        # Term 2: sign_d * (p^2 / (2*(n+1))) * f_{n+1} * x * h_n
        t2 = (ang_w[n] * sign_d * p2 / float(2 * (n + 1))) * fn[:, n + 1]
        grad[:, 2 * n - 1, 0] = t1 * c[:, n - 1] + t2 * xy[:, 0] * c[:, n]
        grad[:, 2 * n - 1, 1] = -t1 * s[:, n - 1] + t2 * xy[:, 1] * c[:, n]
        grad[:, 2 * n, 0] = t1 * s[:, n - 1] + t2 * xy[:, 0] * s[:, n]
        grad[:, 2 * n, 1] = t1 * c[:, n - 1] + t2 * xy[:, 1] * s[:, n]

    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


def eval_helmholtz_2d(
    pts: np.ndarray,
    order: int,
    k: float,
    *,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate 2D Helmholtz :math:`(\\Delta + k^2) u = 0` :math:`L^2(\\hat{B}^2)`
    orthonormal Bessel-harmonic basis (and optional exact 2-term gradient).
    """
    return _eval_bessel_2d(
        pts,
        order,
        k,
        kind="helmholtz",
        radius=radius,
        return_grad=return_grad,
        equilibrate=equilibrate,
    )


def eval_yukawa_2d(
    pts: np.ndarray,
    order: int,
    kappa: float,
    *,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate 2D Yukawa :math:`(\\Delta - \\kappa^2) u = 0` :math:`L^2(\\hat{B}^2)`
    orthonormal modified-Bessel basis (and optional exact 2-term gradient).
    """
    return _eval_bessel_2d(
        pts,
        order,
        kappa,
        kind="yukawa",
        radius=radius,
        return_grad=return_grad,
        equilibrate=equilibrate,
    )


def _eval_bessel_3d(
    pts: np.ndarray,
    order: int,
    param: float,
    *,
    kind: str,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Shared 3D Helmholtz/Yukawa :math:`L^2(\\hat{B}^3)`-orthonormal evaluator."""
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    xyz = _as_points(pts, 3)
    r_sc = _default_radius(3, radius)
    inv_r = 1.0 / r_sc
    xh = xyz[:, 0] * inv_r
    yh = xyz[:, 1] * inv_r
    zh = xyz[:, 2] * inv_r
    r_phys = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2)
    alpha = abs(float(param)) * r_sc
    z = abs(float(param)) * r_phys
    n_modes = (p + 1) * (p + 1)

    p_eval = p + 1 if return_grad else p
    if kind == "helmholtz":
        fn = reduced_spherical_bessel_j(p_eval, z)
        sign_d = -1.0
    else:
        fn = reduced_spherical_bessel_i(p_eval, z, exp_shift=alpha)
        sign_d = 1.0

    rad_norms = _radial_l2_norms_bessel(3, p, kind, _quantize_param(alpha))
    raw = _laplace_3d_raw_cs(xh, yh, zh, p)

    # Per-mode angular + radial orthonormalization weight
    mode_w = np.empty(n_modes, dtype=np.float64)
    mode_deg = np.empty(n_modes, dtype=np.int32)
    for n in range(p + 1):
        w0 = math.sqrt((2.0 * n + 1.0) / (4.0 * math.pi)) / rad_norms[n]
        wm = math.sqrt((2.0 * n + 1.0) / (2.0 * math.pi)) / rad_norms[n]
        mode_w[n * (n + 1)] = w0
        mode_deg[n * (n + 1)] = n
        for m in range(1, n + 1):
            mode_w[n * (n + 1) + m] = wm
            mode_w[n * (n + 1) - m] = wm
            mode_deg[n * (n + 1) + m] = n
            mode_deg[n * (n + 1) - m] = n

    fn_mode = fn[:, mode_deg]
    vals = (raw * fn_mode) * mode_w[None, :]

    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals

    grad_raw = _laplace_3d_raw_grad(raw, p, inv_r)
    p2 = float(param) * float(param)
    fn1_mode = fn[:, mode_deg + 1]
    rad_coef = (sign_d * p2) / (2.0 * mode_deg.astype(np.float64) + 3.0)
    # grad[f_n * H_n] = f_n * grad(H_n) + rad_coef * f_{n+1} * x * H_n
    term1 = grad_raw * fn_mode[:, :, None]
    term2 = (raw * fn1_mode * rad_coef[None, :])[:, :, None] * xyz[:, None, :]
    grad = (term1 + term2) * mode_w[None, :, None]

    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


def eval_helmholtz_3d(
    pts: np.ndarray,
    order: int,
    k: float,
    *,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D Helmholtz :math:`(\\Delta + k^2) u = 0` :math:`L^2(\\hat{B}^3)`
    orthonormal spherical-Bessel basis (and optional exact 2-term gradient).
    """
    return _eval_bessel_3d(
        pts,
        order,
        k,
        kind="helmholtz",
        radius=radius,
        return_grad=return_grad,
        equilibrate=equilibrate,
    )


def eval_yukawa_3d(
    pts: np.ndarray,
    order: int,
    kappa: float,
    *,
    radius: float | None = None,
    normalization: SolidHarmonicNormalization = "orthonormal_ball",
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D Yukawa :math:`(\\Delta - \\kappa^2) u = 0` modified
    spherical-Bessel solid harmonics (``"orthonormal_ball"`` or ``"schmidt"``
    matching :func:`volumential.fmm.exp_m2l.eval_regular_solid_harmonics`).
    """
    if normalization == "schmidt":
        p = int(order)
        if p < 0:
            raise ValueError(f"order must be >= 0, got {order!r}")
        xyz = _as_points(pts, 3)
        r_sc = 1.0 if radius is None else _default_radius(3, radius)
        inv_r = 1.0 / r_sc
        xh = xyz[:, 0] * inv_r
        yh = xyz[:, 1] * inv_r
        zh = xyz[:, 2] * inv_r
        r_phys = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2)
        z = abs(float(kappa)) * r_phys
        p_eval = p + 1 if return_grad else p
        fn = reduced_spherical_bessel_i(p_eval, z, exp_shift=0.0)
        raw = _laplace_3d_raw_cs(xh, yh, zh, p)
        perm = _schmidt_perm_from_orthonormal(p)
        w_s = _schmidt_weights_in_schmidt_order(p)
        deg_s = np.empty((p + 1) * (p + 1), dtype=np.int32)
        for n in range(p + 1):
            deg_s[n * n : (n + 1) * (n + 1)] = n
        raw_s = raw[:, perm]
        fn_m = fn[:, deg_s]
        vals = (raw_s * fn_m) * w_s[None, :]
        if not return_grad:
            if equilibrate:
                vals, _, _ = _column_equilibrate(vals)
            return vals
        grad_s = _laplace_3d_raw_grad(raw, p, inv_r)[:, perm, :]
        k2 = float(kappa) * float(kappa)
        rad_c = k2 / (2.0 * deg_s.astype(np.float64) + 3.0)
        grad = (
            grad_s * fn_m[:, :, None]
            + (raw_s * fn[:, deg_s + 1] * rad_c[None, :])[:, :, None]
            * xyz[:, None, :]
        ) * w_s[None, :, None]
        if equilibrate:
            vals, grad_eq, _ = _column_equilibrate(vals, grad)
            assert grad_eq is not None
            return vals, grad_eq
        return vals, grad

    return _eval_bessel_3d(
        pts,
        order,
        kappa,
        kind="yukawa",
        radius=radius,
        return_grad=return_grad,
        equilibrate=equilibrate,
    )


# ---------------------------------------------------------------------------
# 6. Anisotropic 2nd-Order Elliptic & Convection-Diffusion Evaluator
# ---------------------------------------------------------------------------


def eval_anisotropic_elliptic(
    pts: np.ndarray,
    order: int,
    sym: PDESymmetryResult,
    *,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate recurrence basis for an anisotropic / convection--diffusion PDE.

    Applies :math:`\\tilde{\\mathbf{x}} = L^{-1}\\mathbf{x}` and exponential
    gauge :math:`u(\\mathbf{x}) = e^{-\\tilde{\\mathbf{b}}\\cdot\\tilde{\\mathbf{x}}}
    v(\\tilde{\\mathbf{x}})` with exact chain- and product-rule gradients.
    """
    if sym.family not in ("laplace", "helmholtz", "yukawa"):
        raise ValueError(
            f"eval_anisotropic_elliptic expects 2nd-order scalar family, "
            f"got {sym.family!r}"
        )
    dim = sym.dim
    x_arr = _as_points(pts, dim)
    r_sc = _default_radius(dim, radius)

    if sym.affine_matrix is None:
        l_inv = np.eye(dim, dtype=np.float64)
        x_tilde = x_arr
        r_tilde = r_sc
    else:
        l_inv = np.linalg.inv(sym.affine_matrix)
        x_tilde = x_arr @ l_inv.T
        # Bound ||L^{-1} x|| <= ||L^{-1}||_2 * R so x_tilde stays in B_{r_tilde}^d
        op_norm = float(np.linalg.norm(l_inv, ord=2))
        r_tilde = r_sc * op_norm

    if sym.family == "laplace":
        iso_res = (
            eval_laplace_2d(x_tilde, order, radius=r_tilde, return_grad=return_grad)
            if dim == 2
            else eval_laplace_3d(
                x_tilde, order, radius=r_tilde, return_grad=return_grad
            )
        )
    elif sym.family == "helmholtz":
        k_val = sym.k or 0.0
        iso_res = (
            eval_helmholtz_2d(
                x_tilde, order, k_val, radius=r_tilde, return_grad=return_grad
            )
            if dim == 2
            else eval_helmholtz_3d(
                x_tilde, order, k_val, radius=r_tilde, return_grad=return_grad
            )
        )
    else:
        kap_val = sym.kappa or 0.0
        iso_res = (
            eval_yukawa_2d(
                x_tilde, order, kap_val, radius=r_tilde, return_grad=return_grad
            )
            if dim == 2
            else eval_yukawa_3d(
                x_tilde, order, kap_val, radius=r_tilde, return_grad=return_grad
            )
        )

    if return_grad:
        assert isinstance(iso_res, tuple)
        v_vals, v_grad = iso_res
    else:
        assert isinstance(iso_res, np.ndarray)
        v_vals = iso_res
        v_grad = None

    if sym.drift_vector is not None:
        b_tilde = np.asarray(sym.drift_vector, dtype=np.float64)
        gauge = np.exp(-(x_tilde @ b_tilde))
        vals = v_vals * gauge[:, None]
        if v_grad is not None:
            # grad_xtilde(e^{-b.xt} v) = e^{-b.xt} (grad_xt v - v * b)
            g_tilde = (v_grad - v_vals[:, :, None] * b_tilde[None, None, :]) * gauge[
                :, None, None
            ]
            # grad_x = L^{-T} grad_xtilde -> right multiply by L^{-1}
            grad = np.einsum("nmk,kj->nmj", g_tilde, l_inv)
        else:
            grad = None
    else:
        vals = v_vals
        grad = None if v_grad is None else np.einsum("nmk,kj->nmj", v_grad, l_inv)

    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals
    assert grad is not None
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


# ---------------------------------------------------------------------------
# 7. Polyharmonic (Almansi-Jacobi) & Screened Biharmonic / Multi-Helmholtz
# ---------------------------------------------------------------------------


def _jacobi_p0_beta(
    j_max: int, beta: float, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Jacobi polynomials :math:`P_j^{(0, \\beta)}(t)` and their
    derivatives :math:`\\frac{d}{dt} P_j^{(0, \\beta)}(t)` for ``j = 0..j_max``.
    """
    n_pts = t.shape[0]
    p_vals = np.empty((n_pts, j_max + 1), dtype=np.float64)
    dp_vals = np.zeros((n_pts, j_max + 1), dtype=np.float64)
    p_vals[:, 0] = 1.0
    if j_max >= 1:
        p_vals[:, 1] = 0.5 * ((beta + 2.0) * t - beta)
        dp_vals[:, 1] = 0.5 * (beta + 2.0)
    for j in range(1, j_max):
        # Standard 3-term Jacobi recurrence for alpha = 0, beta = beta:
        # 2(j+1)(j+b+1)(2j+b) P_{j+1} =
        #   (2j+b+1)[(2j+b+2)(2j+b) t - b^2] P_j - 2 j (j+b)(2j+b+2) P_{j-1}
        a1 = 2.0 * (j + 1.0) * (j + beta + 1.0) * (2.0 * j + beta)
        a2 = (2.0 * j + beta + 1.0) * (2.0 * j + beta + 2.0) * (2.0 * j + beta)
        a3 = -(2.0 * j + beta + 1.0) * (beta * beta)
        a4 = 2.0 * j * (j + beta) * (2.0 * j + beta + 2.0)
        p_vals[:, j + 1] = (
            (a2 * t + a3) * p_vals[:, j] - a4 * p_vals[:, j - 1]
        ) / a1
        dp_vals[:, j + 1] = (
            a2 * p_vals[:, j]
            + (a2 * t + a3) * dp_vals[:, j]
            - a4 * dp_vals[:, j - 1]
        ) / a1
    return p_vals, dp_vals


def eval_polyharmonic(
    pts: np.ndarray,
    order: int,
    *,
    dim: int = 3,
    polyharmonic_order: int = 2,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate :math:`L^2(\\hat{B}^d)`-orthonormal Almansi--Jacobi polyharmonic
    basis for :math:`\\Delta^m u = 0` of total polynomial degree ``<= order``.

    Each mode has the form
    :math:`\\sqrt{\\frac{4j + 2n + d}{2n + d}}\\,
    P_j^{(0, n + d/2 - 1)}(2\\hat{r}^2 - 1)\\,
    \\Phi_{n,\\ell}^{\\text{lap}}(\\hat{\\mathbf{x}})` for ``j = 0..m-1`` and
    ``n = 0..order - 2*j``.
    """
    p = int(order)
    m_ord = int(polyharmonic_order)
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")
    if m_ord < 1:
        raise ValueError(f"polyharmonic_order must be >= 1, got {m_ord!r}")
    x_arr = _as_points(pts, dim)
    r_sc = _default_radius(dim, radius)
    inv_r = 1.0 / r_sc
    inv_r2 = inv_r * inv_r
    r2_hat = np.sum((x_arr * inv_r) ** 2, axis=1)
    t_var = 2.0 * r2_hat - 1.0

    lap_res = (
        eval_laplace_2d(x_arr, p, radius=r_sc, return_grad=return_grad)
        if dim == 2
        else eval_laplace_3d(x_arr, p, radius=r_sc, return_grad=return_grad)
    )
    if return_grad:
        assert isinstance(lap_res, tuple)
        h_vals, h_grad = lap_res
    else:
        assert isinstance(lap_res, np.ndarray)
        h_vals = lap_res
        h_grad = None

    val_blocks: list[np.ndarray] = []
    grad_blocks: list[np.ndarray] = []

    for j in range(m_ord):
        n_max = p - 2 * j
        if n_max < 0:
            break
        for n in range(n_max + 1):
            if dim == 2:
                sl = slice(0, 1) if n == 0 else slice(2 * n - 1, 2 * n + 1)
            else:
                sl = slice(n * n, (n + 1) * (n + 1))

            beta = float(n) + 0.5 * float(dim) - 1.0
            pj_all, dpj_all = _jacobi_p0_beta(j, beta, t_var)
            norm_fac = math.sqrt(float(4 * j + 2 * n + dim) / float(2 * n + dim))
            qj = norm_fac * pj_all[:, j]
            hn = h_vals[:, sl]
            val_blocks.append(hn * qj[:, None])

            if h_grad is not None:
                # d(qj(2*r_hat^2 - 1))/dx = 4 * inv_r^2 * norm_fac * dpj * x
                dq_rad = (4.0 * inv_r2 * norm_fac) * dpj_all[:, j]
                g_block = (
                    h_grad[:, sl, :] * qj[:, None, None]
                    + (hn * dq_rad[:, None])[:, :, None] * x_arr[:, None, :]
                )
                grad_blocks.append(g_block)

    vals = np.concatenate(val_blocks, axis=1)
    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals
    grad = np.concatenate(grad_blocks, axis=1)
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


@lru_cache(maxsize=128)
def _screened_biharmonic_radial_gram(
    dim: int, order: int, alpha_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2x2 radial Gram--Schmidt projection coefficients per degree ``n``
    so the Laplace + Yukawa pair is strictly :math:`L^2(\\hat{B}^d)`-orthonormal
    and smoothly converges to Almansi--Jacobi as :math:`\\kappa R \\to 0`.
    """
    p = int(order)
    alpha = float(alpha_key)
    q = max(2 * p + 24, math.ceil(2.5 * alpha) + 24)
    t_gl, w_gl = leggauss(q)
    r_hat = 0.5 * (t_gl + 1.0)
    w_r = 0.5 * w_gl
    z_q = alpha * r_hat

    if dim == 2:
        fn = reduced_cylindrical_bessel_i(p, z_q, exp_shift=alpha)
    else:
        fn = reduced_spherical_bessel_i(p, z_q, exp_shift=alpha)

    rad_norms = _radial_l2_norms_bessel(dim, p, "yukawa", alpha_key)
    # Normalized Laplace radial function: u_0(r) = sqrt(2n+d) * r^n
    # Normalized Yukawa radial function: u_1(r) = (f_n(alpha*r) / rad_norms[n]) * r^n
    # Orthogonalize u_1 against u_0: v_1 = (u_1 - c_proj * u_0) / norm_perp
    c_proj = np.empty(p + 1, dtype=np.float64)
    inv_perp = np.empty(p + 1, dtype=np.float64)
    for n in range(p + 1):
        w_rad = w_r * (r_hat ** (2 * n + dim - 1))
        u0 = math.sqrt(float(2 * n + dim))
        u1 = fn[:, n] / rad_norms[n]
        proj = float(np.sum(w_rad * u0 * u1))
        diff = u1 - proj * u0
        norm_sq = float(np.sum(w_rad * diff * diff))
        c_proj[n] = proj
        inv_perp[n] = 1.0 / math.sqrt(max(norm_sq, 1e-300))

    c_proj.setflags(write=False)
    inv_perp.setflags(write=False)
    return c_proj, inv_perp


def eval_screened_biharmonic(
    pts: np.ndarray,
    order: int,
    kappa: float,
    *,
    dim: int = 3,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate :math:`L^2(\\hat{B}^d)`-orthonormal basis for screened biharmonic
    :math:`(\\Delta^2 - \\kappa^2 \\Delta) u = 0` via exact per-degree
    Laplace + Yukawa radial Gram--Schmidt.
    """
    p = int(order)
    kap = abs(float(kappa))
    r_sc = _default_radius(dim, radius)
    if kap * r_sc < 1e-5:
        return eval_polyharmonic(
            pts,
            p,
            dim=dim,
            polyharmonic_order=2,
            radius=r_sc,
            return_grad=return_grad,
            equilibrate=equilibrate,
        )

    lap_res = (
        eval_laplace_2d(pts, p, radius=r_sc, return_grad=return_grad)
        if dim == 2
        else eval_laplace_3d(pts, p, radius=r_sc, return_grad=return_grad)
    )
    yuk_order = max(p - 2, 0)
    yuk_res = (
        eval_yukawa_2d(pts, yuk_order, kap, radius=r_sc, return_grad=return_grad)
        if dim == 2
        else eval_yukawa_3d(
            pts, yuk_order, kap, radius=r_sc, return_grad=return_grad
        )
    )

    if return_grad:
        assert isinstance(lap_res, tuple) and isinstance(yuk_res, tuple)
        u0, g0 = lap_res
        u1, g1 = yuk_res
    else:
        assert isinstance(lap_res, np.ndarray) and isinstance(yuk_res, np.ndarray)
        u0, g0 = lap_res, None
        u1, g1 = yuk_res, None

    c_proj, inv_perp = _screened_biharmonic_radial_gram(
        dim, yuk_order, _quantize_param(kap * r_sc)
    )
    n_yuk = u1.shape[1]
    deg_map = np.empty(n_yuk, dtype=np.int32)
    if dim == 2:
        deg_map[0] = 0
        for n in range(1, yuk_order + 1):
            deg_map[2 * n - 1] = n
            deg_map[2 * n] = n
    else:
        for n in range(yuk_order + 1):
            deg_map[n * n : (n + 1) * (n + 1)] = n

    cp = c_proj[deg_map]
    ip = inv_perp[deg_map]
    u1_orth = (u1 - u0[:, :n_yuk] * cp[None, :]) * ip[None, :]
    vals = np.concatenate([u0, u1_orth], axis=1)

    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals
    assert g0 is not None and g1 is not None
    g1_orth = (g1 - g0[:, :n_yuk, :] * cp[None, :, None]) * ip[None, :, None]
    grad = np.concatenate([g0, g1_orth], axis=1)
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


def eval_multi_helmholtz(
    pts: np.ndarray,
    order: int,
    roots: tuple[tuple[complex, int], ...],
    *,
    dim: int = 3,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate recurrence basis for factored isotropic operator
    :math:`\\prod_j (\\Delta - r_j)^{m_j} u = 0` with real roots ``r_j``.
    """
    # Fast exact path for screened biharmonic Delta(Delta - kappa^2)
    if (
        len(roots) == 2
        and roots[0][1] == 1
        and roots[1][1] == 1
        and abs(roots[0][0]) <= 1e-10
        and abs(roots[1][0].imag) <= 1e-10
        and roots[1][0].real > 0.0
    ):
        return eval_screened_biharmonic(
            pts,
            order,
            math.sqrt(roots[1][0].real),
            dim=dim,
            radius=radius,
            return_grad=return_grad,
            equilibrate=equilibrate,
        )

    r_sc = _default_radius(dim, radius)
    p = int(order)

    # Validate roots and build per-branch descriptors + raw evaluated blocks.
    # Each branch entry stores (kind, param, deg_max, layer_j, block_slices_by_n)
    branch_specs: list[tuple[str, float, int, int]] = []
    branch_vals: list[np.ndarray] = []
    branch_grads: list[np.ndarray | None] = []
    # For each branch, map degree n -> column slice within that branch's array
    branch_deg_slices: list[dict[int, slice]] = []

    def _harmonic_slice(n: int) -> slice:
        if dim == 2:
            return slice(0, 1) if n == 0 else slice(2 * n - 1, 2 * n + 1)
        return slice(n * n, (n + 1) * (n + 1))

    for idx_r, (root, mult) in enumerate(roots):
        if abs(root.imag) > 1e-8:
            raise ValueError(
                f"Complex roots ({root!r}) are not supported by real recurrence."
            )
        r_real = float(root.real)
        deg_i = max(p - 2 * idx_r, 0)
        if abs(r_real) <= 1e-10:
            res = eval_polyharmonic(
                pts,
                deg_i,
                dim=dim,
                polyharmonic_order=mult,
                radius=r_sc,
                return_grad=return_grad,
            )
            if return_grad:
                assert isinstance(res, tuple)
                v_blk, g_blk = res[0], res[1]
            else:
                assert isinstance(res, np.ndarray)
                v_blk, g_blk = res, None
            # Split Almansi-Jacobi layers j = 0 .. mult-1 into individual radial
            # branches so each degree n can be QR-orthogonalized across all roots.
            col_off = 0
            for j in range(mult):
                n_max_j = deg_i - 2 * j
                if n_max_j < 0:
                    break
                sl_map: dict[int, slice] = {}
                start_j = col_off
                for n in range(n_max_j + 1):
                    w_n = (
                        1
                        if (dim == 2 and n == 0)
                        else (2 if dim == 2 else 2 * n + 1)
                    )
                    sl_map[n] = slice(col_off - start_j, col_off - start_j + w_n)
                    col_off += w_n
                branch_specs.append(("poly", 0.0, n_max_j, j))
                branch_vals.append(v_blk[:, start_j:col_off])
                branch_grads.append(
                    None if g_blk is None else g_blk[:, start_j:col_off, :]
                )
                branch_deg_slices.append(sl_map)
        elif r_real < 0.0:
            if mult != 1:
                raise ValueError(
                    "Repeated nonzero Helmholtz roots are not yet supported."
                )
            k_val = math.sqrt(-r_real)
            res = (
                eval_helmholtz_2d(
                    pts, deg_i, k_val, radius=r_sc, return_grad=return_grad
                )
                if dim == 2
                else eval_helmholtz_3d(
                    pts, deg_i, k_val, radius=r_sc, return_grad=return_grad
                )
            )
            if return_grad:
                assert isinstance(res, tuple)
                v_blk, g_blk = res[0], res[1]
            else:
                assert isinstance(res, np.ndarray)
                v_blk, g_blk = res, None
            branch_specs.append(("helmholtz", k_val * r_sc, deg_i, 0))
            branch_vals.append(v_blk)
            branch_grads.append(g_blk)
            branch_deg_slices.append(
                {n: _harmonic_slice(n) for n in range(deg_i + 1)}
            )
        else:
            if mult != 1:
                raise ValueError(
                    "Repeated nonzero Yukawa roots are not yet supported."
                )
            kap_val = math.sqrt(r_real)
            res = (
                eval_yukawa_2d(
                    pts, deg_i, kap_val, radius=r_sc, return_grad=return_grad
                )
                if dim == 2
                else eval_yukawa_3d(
                    pts, deg_i, kap_val, radius=r_sc, return_grad=return_grad
                )
            )
            if return_grad:
                assert isinstance(res, tuple)
                v_blk, g_blk = res[0], res[1]
            else:
                assert isinstance(res, np.ndarray)
                v_blk, g_blk = res, None
            branch_specs.append(("yukawa", kap_val * r_sc, deg_i, 0))
            branch_vals.append(v_blk)
            branch_grads.append(g_blk)
            branch_deg_slices.append(
                {n: _harmonic_slice(n) for n in range(deg_i + 1)}
            )

    # Exact per-degree L2(B^d) radial QR orthogonalization across all branches
    max_alpha = max((spec[1] for spec in branch_specs), default=0.0)
    q_rad = max(2 * p + 24, math.ceil(2.5 * max_alpha) + 24)
    t_gl, w_gl = leggauss(q_rad)
    r_hat = 0.5 * (t_gl + 1.0)
    w_r = 0.5 * w_gl
    t_var_q = 2.0 * (r_hat * r_hat) - 1.0

    # Precompute normalized radial factors f_{b, n}(r_hat) (excluding r_hat^n)
    rad_profiles: list[np.ndarray] = []
    for kind, alpha, deg_max, layer_j in branch_specs:
        prof = np.empty((q_rad, deg_max + 1), dtype=np.float64)
        if kind == "poly":
            for n in range(deg_max + 1):
                beta = float(n) + 0.5 * float(dim) - 1.0
                pj_all, _ = _jacobi_p0_beta(layer_j, beta, t_var_q)
                fac = math.sqrt(float(4 * layer_j + 2 * n + dim))
                prof[:, n] = fac * pj_all[:, layer_j]
        else:
            z_q = alpha * r_hat
            if kind == "helmholtz":
                fn_q = (
                    reduced_cylindrical_bessel_j(deg_max, z_q)
                    if dim == 2
                    else reduced_spherical_bessel_j(deg_max, z_q)
                )
            else:
                fn_q = (
                    reduced_cylindrical_bessel_i(deg_max, z_q, exp_shift=alpha)
                    if dim == 2
                    else reduced_spherical_bessel_i(
                        deg_max, z_q, exp_shift=alpha
                    )
                )
            r_norms = _radial_l2_norms_bessel(
                dim, deg_max, kind, _quantize_param(alpha)
            )
            prof[:, :] = fn_q / r_norms[None, :]
        rad_profiles.append(prof)

    # Copy branch outputs so we can orthogonalize in place per degree n
    orth_vals = [blk.copy() for blk in branch_vals]
    orth_grads = [
        None if g_blk is None else g_blk.copy() for g_blk in branch_grads
    ]
    n_pts_eval = orth_vals[0].shape[0]
    for n in range(p + 1):
        active = [
            bi for bi, sl_map in enumerate(branch_deg_slices) if n in sl_map
        ]
        if len(active) <= 1:
            continue
        sqw = np.sqrt(w_r * (r_hat ** (2 * n + dim - 1)))
        u_rad = np.column_stack(
            [rad_profiles[bi][:, n] * sqw for bi in active]
        )
        _, r_mat = np.linalg.qr(u_rad, mode="reduced")
        # Keep positive diagonal sign convention for deterministic orientation
        diag_sgn = np.where(np.diag(r_mat) < 0.0, -1.0, 1.0)
        r_mat = diag_sgn[:, None] * r_mat
        t_mat = np.linalg.pinv(r_mat, rcond=1e-14)

        w_n = 1 if (dim == 2 and n == 0) else (2 if dim == 2 else 2 * n + 1)
        v_stack = np.empty((n_pts_eval, w_n, len(active)), dtype=np.float64)
        for k_i, bi in enumerate(active):
            v_stack[:, :, k_i] = branch_vals[bi][:, branch_deg_slices[bi][n]]
        v_orth = np.einsum("nwk,kj->nwj", v_stack, t_mat)
        for k_i, bi in enumerate(active):
            orth_vals[bi][:, branch_deg_slices[bi][n]] = v_orth[:, :, k_i]

        if return_grad:
            g_stack = np.empty(
                (n_pts_eval, w_n, dim, len(active)), dtype=np.float64
            )
            for k_i, bi in enumerate(active):
                g_bi = branch_grads[bi]
                assert g_bi is not None
                g_stack[:, :, :, k_i] = g_bi[:, branch_deg_slices[bi][n], :]
            g_orth = np.einsum("nwdk,kj->nwdj", g_stack, t_mat)
            for k_i, bi in enumerate(active):
                g_out = orth_grads[bi]
                assert g_out is not None
                g_out[:, branch_deg_slices[bi][n], :] = g_orth[:, :, :, k_i]

    vals = np.concatenate(orth_vals, axis=1)
    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals
    grad_list = [g for g in orth_grads if g is not None]
    grad = np.concatenate(grad_list, axis=1)
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


# ---------------------------------------------------------------------------
# 8. Vector PDE Systems: 2D/3D Stokes, 3D Navier, 3D Maxwell
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StokesBasisEvaluation:
    """Evaluated Stokes velocity, pressure, and optional stress/traction."""

    velocity: np.ndarray
    pressure: np.ndarray
    stress: np.ndarray | None = None
    traction: np.ndarray | None = None


def eval_stokes_2d(
    pts: np.ndarray,
    order: int,
    *,
    viscosity: float = 1.0,
    radius: float | None = None,
    return_stress: bool = False,
    normals: np.ndarray | None = None,
) -> StokesBasisEvaluation:
    """Evaluate 2D Stokes (Goursat) regular basis satisfying
    :math:`\\mu\\Delta\\mathbf{u} - \\nabla q = 0` and
    :math:`\\nabla\\cdot\\mathbf{u} = 0` to machine precision.

    Combines:

    - Irrotational harmonic velocity modes :math:`\\mathbf{u} = \\nabla\\phi_n,
      q = 0` for :math:`n = 1 \\dots p + 1`,
    - Constant pressure mode :math:`\\mathbf{u} = \\mathbf{0}, q = 1`,
    - Pressure-driven modes :math:`\\mathbf{u} = \\frac{n+2}{4n(n+1)} r^2
      \\nabla p_n - \\frac{1}{2(n+1)}\\mathbf{x} p_n, q = \\mu p_n` for
      :math:`n = 1 \\dots p - 1`.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    mu = float(viscosity)
    if mu <= 0.0:
        raise ValueError(f"viscosity must be > 0, got {viscosity!r}")
    xy = _as_points(pts, 2)
    r_sc = _default_radius(2, radius)
    n_pts = xy.shape[0]
    r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2

    # Harmonic basis up to degree p + 1 with exact gradients & Hessians
    phi, grad_phi = eval_laplace_2d(xy, p + 1, radius=r_sc, return_grad=True)
    assert isinstance(phi, np.ndarray) and isinstance(grad_phi, np.ndarray)

    need_hess = return_stress or (normals is not None)
    if need_hess:
        hxx = eval_laplace_2d(xy, p + 1, radius=r_sc, deriv=(2, 0))
        hxy = eval_laplace_2d(xy, p + 1, radius=r_sc, deriv=(1, 1))
        hyy = eval_laplace_2d(xy, p + 1, radius=r_sc, deriv=(0, 2))
        assert (
            isinstance(hxx, np.ndarray)
            and isinstance(hxy, np.ndarray)
            and isinstance(hyy, np.ndarray)
        )
    else:
        hxx = hxy = hyy = None

    u_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    gu_list: list[np.ndarray] = []

    # 1. Irrotational harmonic modes: n = 1 .. p + 1 (indices 1 .. 2*(p+1))
    n_irrot = 2 * (p + 1)
    u_irrot = grad_phi[:, 1 : 1 + n_irrot, :] * r_sc
    q_irrot = np.zeros((n_pts, n_irrot), dtype=np.float64)
    u_list.append(u_irrot)
    q_list.append(q_irrot)
    if need_hess:
        assert hxx is not None and hxy is not None and hyy is not None
        gu_ir = np.empty((n_pts, n_irrot, 2, 2), dtype=np.float64)
        gu_ir[:, :, 0, 0] = hxx[:, 1 : 1 + n_irrot] * r_sc
        gu_ir[:, :, 0, 1] = hxy[:, 1 : 1 + n_irrot] * r_sc
        gu_ir[:, :, 1, 0] = hxy[:, 1 : 1 + n_irrot] * r_sc
        gu_ir[:, :, 1, 1] = hyy[:, 1 : 1 + n_irrot] * r_sc
        gu_list.append(gu_ir)

    # 2. Constant pressure mode (u = 0, q = 1)
    u_list.append(np.zeros((n_pts, 1, 2), dtype=np.float64))
    q_list.append(np.full((n_pts, 1), mu / math.sqrt(math.pi), dtype=np.float64))
    if need_hess:
        gu_list.append(np.zeros((n_pts, 1, 2, 2), dtype=np.float64))

    # 3. Pressure-driven modes: n = 1 .. p - 1
    for n in range(1, p):
        sl = slice(2 * n - 1, 2 * n + 1)
        alpha = float(n + 2) / float(4 * n * (n + 1))
        beta = -1.0 / float(2 * (n + 1))
        pn = phi[:, sl]
        gpn = grad_phi[:, sl, :]
        # Scale by 1 / r_sc so velocity is O(1) on B_R^2
        sc = 1.0 / r_sc
        un = sc * (
            alpha * r2[:, None, None] * gpn + beta * pn[:, :, None] * xy[:, None, :]
        )
        qn = (sc * mu) * pn
        u_list.append(un)
        q_list.append(qn)
        if need_hess:
            assert hxx is not None and hxy is not None and hyy is not None
            # d_j u_i = sc * (alpha*(2 x_j d_i p + r^2 d_i d_j p)
            #                 + beta*(delta_ij p + x_i d_j p))
            gu = np.empty((n_pts, 2, 2, 2), dtype=np.float64)
            hess_n = np.stack(
                [
                    np.stack([hxx[:, sl], hxy[:, sl]], axis=-1),
                    np.stack([hxy[:, sl], hyy[:, sl]], axis=-1),
                ],
                axis=-2,
            )  # (N, 2, 2, 2)
            for i in range(2):
                for j in range(2):
                    dij = 1.0 if i == j else 0.0
                    gu[:, :, i, j] = sc * (
                        alpha
                        * (
                            2.0 * xy[:, j : j + 1] * gpn[:, :, i]
                            + r2[:, None] * hess_n[:, :, i, j]
                        )
                        + beta * (dij * pn + xy[:, i : i + 1] * gpn[:, :, j])
                    )
            gu_list.append(gu)

    vel = np.concatenate(u_list, axis=1)
    pres = np.concatenate(q_list, axis=1)

    stress: np.ndarray | None = None
    traction: np.ndarray | None = None
    if need_hess:
        grad_u = np.concatenate(gu_list, axis=1)
        stress = mu * (grad_u + np.swapaxes(grad_u, -1, -2))
        stress[:, :, 0, 0] -= pres
        stress[:, :, 1, 1] -= pres
        if normals is not None:
            n_arr = _as_points(normals, 2)
            traction = np.einsum("nmij,nj->nmi", stress, n_arr)

    return StokesBasisEvaluation(
        velocity=vel,
        pressure=pres,
        stress=stress if return_stress else None,
        traction=traction,
    )


def eval_stokes_3d(
    pts: np.ndarray,
    order: int,
    *,
    viscosity: float = 1.0,
    radius: float | None = None,
    return_stress: bool = False,
    normals: np.ndarray | None = None,
) -> StokesBasisEvaluation:
    """Evaluate 3D Stokes Lamb 3-potential regular basis satisfying
    :math:`\\mu\\Delta\\mathbf{u} - \\nabla q = 0` and
    :math:`\\nabla\\cdot\\mathbf{u} = 0` to machine precision.

    Combines Lamb's three scalar solid-harmonic potentials:

    1. Irrotational :math:`\\mathbf{u} = \\nabla\\Phi_n, q = 0`
       (:math:`n=1\\dots p+1`).
    2. Toroidal :math:`\\mathbf{u} = \\mathbf{x}\\times\\nabla\\chi_n, q = 0`
       (:math:`n=1\\dots p`).
    3. Poloidal / pressure-driven (:math:`n=1\\dots p-1`, plus constant pressure
       :math:`n=0`):
       :math:`\\mathbf{u} = \\frac{n+3}{2(n+1)(2n+3)} r^2\\nabla p_n -
       \\frac{n}{(n+1)(2n+3)}\\mathbf{x} p_n, q = \\mu p_n`.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    mu = float(viscosity)
    if mu <= 0.0:
        raise ValueError(f"viscosity must be > 0, got {viscosity!r}")
    xyz = _as_points(pts, 3)
    r_sc = _default_radius(3, radius)
    n_pts = xyz.shape[0]
    r2 = np.sum(xyz * xyz, axis=1)

    phi, grad_phi = eval_laplace_3d(xyz, p + 1, radius=r_sc, return_grad=True)
    assert isinstance(phi, np.ndarray) and isinstance(grad_phi, np.ndarray)

    need_hess = return_stress or (normals is not None)
    hess_phi: np.ndarray | None = None
    if need_hess:
        # Compute all 6 unique second derivatives of scalar harmonic basis
        d_pairs = [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]
        d2 = [eval_laplace_3d(xyz, p + 1, radius=r_sc, deriv=dp) for dp in d_pairs]
        h_xx, h_xy, h_xz, h_yy, h_yz, h_zz = d2
        hess_phi = np.empty((n_pts, phi.shape[1], 3, 3), dtype=np.float64)
        hess_phi[:, :, 0, 0] = h_xx
        hess_phi[:, :, 0, 1] = h_xy
        hess_phi[:, :, 1, 0] = h_xy
        hess_phi[:, :, 0, 2] = h_xz
        hess_phi[:, :, 2, 0] = h_xz
        hess_phi[:, :, 1, 1] = h_yy
        hess_phi[:, :, 1, 2] = h_yz
        hess_phi[:, :, 2, 1] = h_yz
        hess_phi[:, :, 2, 2] = h_zz

    u_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    gu_list: list[np.ndarray] = []

    # 1. Irrotational harmonic modes: n = 1 .. p + 1 (indices 1 .. (p+2)^2 - 1)
    n_irrot = (p + 2) * (p + 2) - 1
    u_list.append(grad_phi[:, 1 : 1 + n_irrot, :] * r_sc)
    q_list.append(np.zeros((n_pts, n_irrot), dtype=np.float64))
    if need_hess:
        assert hess_phi is not None
        gu_list.append(hess_phi[:, 1 : 1 + n_irrot, :, :] * r_sc)

    # 2. Toroidal modes: u = x cross grad(chi_n), n = 1 .. p
    if p >= 1:
        n_tor = (p + 1) * (p + 1) - 1
        g_chi = grad_phi[:, 1 : 1 + n_tor, :]
        x_bc = np.broadcast_to(xyz[:, None, :], g_chi.shape)
        u_tor = np.cross(x_bc, g_chi, axis=-1)
        u_list.append(u_tor)
        q_list.append(np.zeros((n_pts, n_tor), dtype=np.float64))
        if need_hess:
            assert hess_phi is not None
            h_chi = hess_phi[:, 1 : 1 + n_tor, :, :]
            # d_j (x x grad chi)_i = (e_j x grad chi)_i + (x x grad(d_j chi))_i
            gu_tor = np.empty((n_pts, n_tor, 3, 3), dtype=np.float64)
            eye3 = np.eye(3, dtype=np.float64)
            for j in range(3):
                ej = np.broadcast_to(eye3[j][None, None, :], g_chi.shape)
                gu_tor[:, :, :, j] = np.cross(ej, g_chi, axis=-1) + np.cross(
                    x_bc, h_chi[:, :, :, j], axis=-1
                )
            gu_list.append(gu_tor)

    # 3. Constant pressure mode (n = 0)
    u_list.append(np.zeros((n_pts, 1, 3), dtype=np.float64))
    q_list.append(
        np.full((n_pts, 1), mu * math.sqrt(3.0 / (4.0 * math.pi)), dtype=np.float64)
    )
    if need_hess:
        gu_list.append(np.zeros((n_pts, 1, 3, 3), dtype=np.float64))

    # 4. Poloidal / pressure-driven modes: n = 1 .. p - 1
    sc = 1.0 / r_sc
    for n in range(1, p):
        sl = slice(n * n, (n + 1) * (n + 1))
        m_cnt = 2 * n + 1
        alpha = float(n + 3) / float(2 * (n + 1) * (2 * n + 3))
        beta = -float(n) / float((n + 1) * (2 * n + 3))
        pn = phi[:, sl]
        gpn = grad_phi[:, sl, :]
        un = sc * (
            alpha * r2[:, None, None] * gpn + beta * pn[:, :, None] * xyz[:, None, :]
        )
        u_list.append(un)
        q_list.append((sc * mu) * pn)
        if need_hess:
            assert hess_phi is not None
            hpn = hess_phi[:, sl, :, :]
            gu = np.empty((n_pts, m_cnt, 3, 3), dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    dij = 1.0 if i == j else 0.0
                    gu[:, :, i, j] = sc * (
                        alpha
                        * (
                            2.0 * xyz[:, j : j + 1] * gpn[:, :, i]
                            + r2[:, None] * hpn[:, :, i, j]
                        )
                        + beta * (dij * pn + xyz[:, i : i + 1] * gpn[:, :, j])
                    )
            gu_list.append(gu)

    vel = np.concatenate(u_list, axis=1)
    pres = np.concatenate(q_list, axis=1)

    stress: np.ndarray | None = None
    traction: np.ndarray | None = None
    if need_hess:
        grad_u = np.concatenate(gu_list, axis=1)
        stress = mu * (grad_u + np.swapaxes(grad_u, -1, -2))
        stress[:, :, 0, 0] -= pres
        stress[:, :, 1, 1] -= pres
        stress[:, :, 2, 2] -= pres
        if normals is not None:
            n_arr = _as_points(normals, 3)
            traction = np.einsum("nmij,nj->nmi", stress, n_arr)

    return StokesBasisEvaluation(
        velocity=vel,
        pressure=pres,
        stress=stress if return_stress else None,
        traction=traction,
    )


def eval_navier_3d(
    pts: np.ndarray,
    order: int,
    *,
    poisson_ratio: float = 0.25,
    radius: float | None = None,
) -> np.ndarray:
    """Evaluate 3D Navier linear elasticity regular basis satisfying
    :math:`\\mu\\Delta\\mathbf{u} +
    (\\lambda + \\mu)\\nabla(\\nabla\\cdot\\mathbf{u}) = 0` with Poisson ratio
    :math:`\\nu = \\frac{\\lambda}{2(\\lambda+\\mu)}`.

    Uses the exact 3-potential Papkovich--Neuber / Lamb representation built
    from scalar 3D solid harmonics; returns displacement array of shape
    ``(N, M, 3)``.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    nu = float(poisson_ratio)
    if not (-1.0 < nu < 0.5):
        raise ValueError(f"poisson_ratio must lie in (-1, 0.5), got {nu!r}")
    xyz = _as_points(pts, 3)
    r_sc = _default_radius(3, radius)
    r2 = np.sum(xyz * xyz, axis=1)

    phi, grad_phi = eval_laplace_3d(xyz, p + 1, radius=r_sc, return_grad=True)
    assert isinstance(phi, np.ndarray) and isinstance(grad_phi, np.ndarray)

    blocks: list[np.ndarray] = []

    # 1. Harmonic irrotational: u = grad(Phi_n), n = 1 .. p + 1
    n_irrot = (p + 2) * (p + 2) - 1
    blocks.append(grad_phi[:, 1 : 1 + n_irrot, :] * r_sc)

    # 2. Harmonic toroidal: u = x cross grad(chi_n), n = 1 .. p
    if p >= 1:
        n_tor = (p + 1) * (p + 1) - 1
        g_chi = grad_phi[:, 1 : 1 + n_tor, :]
        blocks.append(
            np.cross(np.broadcast_to(xyz[:, None, :], g_chi.shape), g_chi, axis=-1)
        )

    # 3. Dilatational n = 0 radial expansion mode: u = x / R
    if p >= 1:
        blocks.append((xyz / r_sc)[:, None, :])

    # 4. Dilatational Papkovich-Neuber / Lamb modes: n = 1 .. p - 1
    # alpha * r^2 * grad(psi_n) + beta * x * psi_n with
    # [6n + 2 - 4*nu*(2n+1)] alpha + [n + 5 - 4*nu] beta = 0
    sc = 1.0 / r_sc
    for n in range(1, p):
        sl = slice(n * n, (n + 1) * (n + 1))
        denom = float(n + 5) - 4.0 * nu
        alpha = -1.0
        beta = (float(6 * n + 2) - 4.0 * nu * float(2 * n + 1)) / denom
        norm_c = sc / max(1.0, abs(beta))
        psi_n = phi[:, sl]
        g_psi = grad_phi[:, sl, :]
        un = norm_c * (
            alpha * r2[:, None, None] * g_psi
            + beta * psi_n[:, :, None] * xyz[:, None, :]
        )
        blocks.append(un)

    return np.concatenate(blocks, axis=1)


def eval_maxwell_3d(
    pts: np.ndarray,
    order: int,
    k: float,
    *,
    radius: float | None = None,
) -> np.ndarray:
    """Evaluate 3D time-harmonic Maxwell Debye regular vector wave basis
    :math:`\\mathbf{M}_{n,m}, \\mathbf{N}_{n,m}` (:math:`n = 1 \\dots \\text{order}`)
    satisfying :math:`\\nabla\\times\\nabla\\times\\mathbf{E} - k^2\\mathbf{E} = 0`
    and :math:`\\nabla\\cdot\\mathbf{E} = 0` to machine precision.

    Uses exact singularity-free Cartesian formulas built from reduced spherical
    Bessel functions :math:`f_n(kr)` and real solid harmonics :math:`H_n^m`.
    Returns electric-field basis of shape ``(N, 2 * ((order + 1)^2 - 1), 3)``.
    """
    p = int(order)
    if p < 1:
        raise ValueError(f"Maxwell Debye basis requires order >= 1, got {order!r}")
    k_val = float(k)
    if k_val < 0.0:
        raise ValueError(f"Maxwell wavenumber k must be >= 0, got {k!r}")
    xyz = _as_points(pts, 3)
    r_sc = _default_radius(3, radius)
    inv_r = 1.0 / r_sc
    xh = xyz[:, 0] * inv_r
    yh = xyz[:, 1] * inv_r
    zh = xyz[:, 2] * inv_r
    r2 = np.sum(xyz * xyz, axis=1)
    r_phys = np.sqrt(r2)
    z = k_val * r_phys
    k2 = k_val * k_val

    fn = reduced_spherical_bessel_j(p + 1, z)
    rad_norms = _radial_l2_norms_bessel(
        3, p, "helmholtz", _quantize_param(k_val * r_sc)
    )
    raw = _laplace_3d_raw_cs(xh, yh, zh, p)
    grad_raw = _laplace_3d_raw_grad(raw, p, inv_r)

    n_modes_nz = (p + 1) * (p + 1) - 1
    mode_w = np.empty(n_modes_nz, dtype=np.float64)
    mode_deg = np.empty(n_modes_nz, dtype=np.int32)
    for n in range(1, p + 1):
        # Include 1/sqrt(n*(n+1)) angular VSH normalization
        vsh_sc = 1.0 / (math.sqrt(float(n * (n + 1))) * rad_norms[n])
        w0 = math.sqrt((2.0 * n + 1.0) / (4.0 * math.pi)) * vsh_sc
        wm = math.sqrt((2.0 * n + 1.0) / (2.0 * math.pi)) * vsh_sc
        off = n * n - 1
        mode_w[off + n] = w0
        mode_deg[off + n] = n
        for m in range(1, n + 1):
            mode_w[off + n + m] = wm
            mode_w[off + n - m] = wm
            mode_deg[off + n + m] = n
            mode_deg[off + n - m] = n

    raw_nz = raw[:, 1:]
    grad_nz = grad_raw[:, 1:, :]
    fn_m = fn[:, mode_deg]
    fn1_m = fn[:, mode_deg + 1]
    deg_f = mode_deg.astype(np.float64)

    # TE mode: M_{n,m} = -f_n(kr) * (x cross grad(H_n^m))
    x_bc = np.broadcast_to(xyz[:, None, :], grad_nz.shape)
    m_modes = (-(fn_m * mode_w[None, :]))[:, :, None] * np.cross(
        x_bc, grad_nz, axis=-1
    )

    # TM mode: N_tilde_{n,m} = curl(M_{n,m}) (smooth as k -> 0):
    # [(n+1) f_n - (k^2 r^2 / (2n+3)) f_{n+1}] grad(H_n)
    #   + (n k^2 / (2n+3)) f_{n+1} x H_n
    # Scale by R so M and N have comparable O(1) norms on B_R^3
    denom = 2.0 * deg_f[None, :] + 3.0
    coef_g = (deg_f[None, :] + 1.0) * fn_m - (k2 * r2[:, None] / denom) * fn1_m
    coef_x = (deg_f[None, :] * k2 / denom) * fn1_m
    n_modes = (
        (coef_g[:, :, None] * grad_nz)
        + (coef_x * raw_nz)[:, :, None] * xyz[:, None, :]
    ) * (r_sc * mode_w[None, :, None])

    return np.concatenate([m_modes, n_modes], axis=1)


# ---------------------------------------------------------------------------
# 9. Unified Dispatcher, Volume-Grid P2M/L2P Builder, & Conditioning Audit
# ---------------------------------------------------------------------------


def eval_pde_recurrence_basis(
    pts: np.ndarray,
    order: int,
    pde: Any,
    *,
    dim: int | None = None,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
    **kwargs: Any,
) -> Any:
    """Evaluate the appropriate :math:`L^2(B^d)` recurrence basis for *pde*.

    Detects PDE symmetry via
    :func:`~volumential.fmm.pde_recurrence.symmetry.detect_pde_symmetry` and
    dispatches to the exact scalar or vector recurrence evaluator. Raises
    ``ValueError`` if *pde* does not admit an exact recurrence reduction.
    """
    sym = detect_pde_symmetry(pde, dim=dim, **kwargs)
    if not sym.has_recurrence:
        raise ValueError(
            f"PDE does not admit an exact recurrence basis ({sym.reason}); "
            "use the orthonormal Legendre basis instead."
        )

    if sym.family in ("laplace", "helmholtz", "yukawa"):
        if sym.affine_matrix is not None or sym.drift_vector is not None:
            return eval_anisotropic_elliptic(
                pts,
                order,
                sym,
                radius=radius,
                return_grad=return_grad,
                equilibrate=equilibrate,
            )
        if sym.family == "laplace":
            return (
                eval_laplace_2d(
                    pts,
                    order,
                    radius=radius,
                    return_grad=return_grad,
                    equilibrate=equilibrate,
                )
                if sym.dim == 2
                else eval_laplace_3d(
                    pts,
                    order,
                    radius=radius,
                    return_grad=return_grad,
                    equilibrate=equilibrate,
                )
            )
        if sym.family == "helmholtz":
            k_val = sym.k or 0.0
            return (
                eval_helmholtz_2d(
                    pts,
                    order,
                    k_val,
                    radius=radius,
                    return_grad=return_grad,
                    equilibrate=equilibrate,
                )
                if sym.dim == 2
                else eval_helmholtz_3d(
                    pts,
                    order,
                    k_val,
                    radius=radius,
                    return_grad=return_grad,
                    equilibrate=equilibrate,
                )
            )
        kap_val = sym.kappa or 0.0
        return (
            eval_yukawa_2d(
                pts,
                order,
                kap_val,
                radius=radius,
                return_grad=return_grad,
                equilibrate=equilibrate,
            )
            if sym.dim == 2
            else eval_yukawa_3d(
                pts,
                order,
                kap_val,
                radius=radius,
                return_grad=return_grad,
                equilibrate=equilibrate,
            )
        )

    if sym.family in ("polyharmonic", "multi_helmholtz"):
        if sym.family == "polyharmonic":
            m_ord = sym.polyharmonic_order or 2

            def _eval_ho(
                x_in: np.ndarray, r_in: float | None, *, eq: bool
            ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
                return eval_polyharmonic(
                    x_in,
                    order,
                    dim=sym.dim,
                    polyharmonic_order=m_ord,
                    radius=r_in,
                    return_grad=return_grad,
                    equilibrate=eq,
                )

        else:
            assert isinstance(sym.effective_wavenumber, tuple)
            roots_ho = sym.effective_wavenumber

            def _eval_ho(
                x_in: np.ndarray, r_in: float | None, *, eq: bool
            ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
                return eval_multi_helmholtz(
                    x_in,
                    order,
                    roots_ho,
                    dim=sym.dim,
                    radius=r_in,
                    return_grad=return_grad,
                    equilibrate=eq,
                )

        if sym.affine_matrix is None and sym.drift_vector is None:
            return _eval_ho(pts, radius, eq=equilibrate)

        x_arr = _as_points(pts, sym.dim)
        r_sc = _default_radius(sym.dim, radius)
        l_inv = (
            np.eye(sym.dim)
            if sym.affine_matrix is None
            else np.linalg.inv(sym.affine_matrix)
        )
        x_t = x_arr @ l_inv.T
        r_t = r_sc * float(np.linalg.norm(l_inv, ord=2))
        # Equilibrate only AFTER applying the drift gauge & chain rule
        res = _eval_ho(x_t, r_t, eq=False)
        if sym.drift_vector is not None:
            b_t = np.asarray(sym.drift_vector, dtype=np.float64)
            g_fac = np.exp(-(x_t @ b_t))
            if return_grad:
                assert isinstance(res, tuple)
                v_v, v_g = res
                vals = v_v * g_fac[:, None]
                g_t = (v_g - v_v[:, :, None] * b_t[None, None, :]) * g_fac[
                    :, None, None
                ]
                grad_out = np.einsum("nmk,kj->nmj", g_t, l_inv)
                if equilibrate:
                    vals, grad_eq, _ = _column_equilibrate(vals, grad_out)
                    assert grad_eq is not None
                    return vals, grad_eq
                return vals, grad_out
            assert isinstance(res, np.ndarray)
            vals = res * g_fac[:, None]
            if equilibrate:
                vals, _, _ = _column_equilibrate(vals)
            return vals
        if return_grad:
            assert isinstance(res, tuple)
            vals = res[0]
            grad_out = np.einsum("nmk,kj->nmj", res[1], l_inv)
            if equilibrate:
                vals, grad_eq, _ = _column_equilibrate(vals, grad_out)
                assert grad_eq is not None
                return vals, grad_eq
            return vals, grad_out
        assert isinstance(res, np.ndarray)
        if equilibrate:
            res, _, _ = _column_equilibrate(res)
        return res

    if sym.family == "stokes":
        mu = sym.viscosity if sym.viscosity is not None else 1.0
        return (
            eval_stokes_2d(pts, order, viscosity=mu, radius=radius)
            if sym.dim == 2
            else eval_stokes_3d(pts, order, viscosity=mu, radius=radius)
        )

    if sym.family == "navier":
        nu = sym.poisson_ratio if sym.poisson_ratio is not None else 0.25
        return eval_navier_3d(pts, order, poisson_ratio=nu, radius=radius)

    # sym.family == "maxwell"
    k_val = sym.k if sym.k is not None else 1.0
    return eval_maxwell_3d(pts, order, k_val, radius=radius)


@dataclass(frozen=True)
class GridP2ML2POperators:
    """Volume-grid ``P2M`` and ``L2P`` operators on a :math:`q^d` GL grid."""

    p2m: np.ndarray
    l2p: np.ndarray
    nodes: np.ndarray
    weights: np.ndarray
    dim: int
    order: int
    q_order: int


def build_grid_p2m_l2p(
    pde: Any,
    order: int,
    q_order: int,
    *,
    dim: int = 3,
    half_extent: float = 1.0,
    radius: float | None = None,
    **kwargs: Any,
) -> GridP2ML2POperators:
    """Build volume-grid ``P2M`` and ``L2P`` matrices on a :math:`q^d`
    tensor Gauss--Legendre grid over :math:`[-h, h]^d` in :math:`O(q^d p^{d-1})`
    time.

    ``l2p`` has shape ``(q^d, n_modes)`` (evaluating basis functions at grid
    nodes) and ``p2m = l2p.T * weights[None, :]`` has shape ``(n_modes, q^d)``
    (exact adjoint Gauss--Legendre quadrature projection).
    """
    q = int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    h = float(half_extent)
    if h <= 0.0:
        raise ValueError(f"half_extent must be > 0, got {half_extent!r}")
    t1, w1 = leggauss(q)
    x1 = h * t1
    w1_s = h * w1

    if dim == 2:
        gx, gy = np.meshgrid(x1, x1, indexing="ij")
        nodes = np.column_stack([gx.ravel(), gy.ravel()])
        weights = np.outer(w1_s, w1_s).ravel()
    elif dim == 3:
        gx, gy, gz = np.meshgrid(x1, x1, x1, indexing="ij")
        nodes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        weights = (
            w1_s[:, None, None] * w1_s[None, :, None] * w1_s[None, None, :]
        ).ravel()
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")

    r_sc = math.sqrt(float(dim)) * h if radius is None else float(radius)
    l2p = eval_pde_recurrence_basis(
        nodes, order, pde, dim=dim, radius=r_sc, **kwargs
    )
    if not isinstance(l2p, np.ndarray) or l2p.ndim != 2:
        raise TypeError("build_grid_p2m_l2p currently expects a scalar PDE family.")
    p2m = np.ascontiguousarray(l2p.T * weights[None, :], dtype=np.float64)
    return GridP2ML2POperators(
        p2m=p2m,
        l2p=np.ascontiguousarray(l2p, dtype=np.float64),
        nodes=np.ascontiguousarray(nodes, dtype=np.float64),
        weights=np.ascontiguousarray(weights, dtype=np.float64),
        dim=dim,
        order=int(order),
        q_order=q,
    )


@dataclass(frozen=True)
class ConditioningReport:
    """Numerical conditioning audit of a recurrence basis on cube and ball."""

    family: str
    dim: int
    order: int
    n_modes: int
    cond_ball: float
    cond_ball_equilibrated: float
    cond_cube: float
    cond_cube_equilibrated: float


def _sample_unit_ball_quadrature(
    dim: int, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic high-order quadrature rule on the unit ball."""
    p = int(order)
    # Radial Gauss-Legendre on [0, 1]
    n_r = max(p + 6, 12)
    tr, wr = leggauss(n_r)
    r = 0.5 * (tr + 1.0)
    w_rad = 0.5 * wr * (r ** (dim - 1))

    if dim == 2:
        n_th = max(2 * p + 6, 24)
        th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
        w_th = (2.0 * math.pi) / float(n_th)
        rr, tt = np.meshgrid(r, th, indexing="ij")
        pts = np.column_stack([(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()])
        wts = np.broadcast_to(w_rad[:, None] * w_th, rr.shape).ravel()
        return pts, wts

    # 3D: Gauss-Legendre in mu = cos(theta) and uniform in phi
    n_mu = max(p + 4, 10)
    n_phi = max(2 * p + 4, 20)
    mu, w_mu = leggauss(n_mu)
    sin_th = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    w_phi = (2.0 * math.pi) / float(n_phi)

    r3 = r[:, None, None]
    s3 = sin_th[None, :, None]
    c3 = mu[None, :, None]
    cp = np.cos(phi)[None, None, :]
    sp = np.sin(phi)[None, None, :]

    x = (r3 * s3 * cp).ravel()
    y = (r3 * s3 * sp).ravel()
    z = np.broadcast_to(r3 * c3, (n_r, n_mu, n_phi)).ravel()
    wts = w_rad[:, None, None] * w_mu[None, :, None] * w_phi
    wts = np.broadcast_to(wts, (n_r, n_mu, n_phi)).ravel()
    return np.column_stack([x, y, z]), wts


def _weighted_cond(mat: np.ndarray, weights: np.ndarray) -> float:
    """Compute 2-norm condition number of ``diag(sqrt(w)) @ mat``."""
    sw = np.sqrt(np.maximum(weights, 0.0))
    wm = mat * sw[:, None]
    svals = np.linalg.svd(wm, compute_uv=False)
    if svals.size == 0 or svals[-1] <= 0.0:
        return float("inf")
    return float(svals[0] / svals[-1])


def measure_basis_conditioning(
    pde: Any,
    order: int,
    *,
    dim: int = 3,
    radius: float | None = None,
    **kwargs: Any,
) -> ConditioningReport:
    """Measure weighted :math:`L^2` condition numbers of a scalar recurrence
    basis on both the ball :math:`B_R^d` and the cube :math:`[-1, 1]^d`
    (raw and column-equilibrated).
    """
    sym = detect_pde_symmetry(pde, dim=dim, **kwargs)
    r_sc = _default_radius(sym.dim, radius)
    p = int(order)

    # 1. Ball quadrature on B_R^d
    ball_u, ball_wu = _sample_unit_ball_quadrature(sym.dim, p)
    ball_pts = ball_u * r_sc
    ball_w = ball_wu * (r_sc**sym.dim)
    v_ball = eval_pde_recurrence_basis(ball_pts, p, sym, radius=r_sc)
    assert isinstance(v_ball, np.ndarray) and v_ball.ndim == 2
    cond_ball = _weighted_cond(v_ball, ball_w)
    v_ball_eq, _, _ = _column_equilibrate(v_ball * np.sqrt(ball_w)[:, None])
    s_beq = np.linalg.svd(v_ball_eq, compute_uv=False)
    cond_ball_eq = float(s_beq[0] / s_beq[-1]) if s_beq[-1] > 0.0 else float("inf")

    # 2. Cube quadrature on [-1, 1]^d
    q_cube = min(max(p + 3, 8), 24 if sym.dim == 3 else 48)
    grid = build_grid_p2m_l2p(
        sym, p, q_cube, dim=sym.dim, half_extent=1.0, radius=r_sc
    )
    cond_cube = _weighted_cond(grid.l2p, grid.weights)
    v_cube_eq, _, _ = _column_equilibrate(grid.l2p * np.sqrt(grid.weights)[:, None])
    s_ceq = np.linalg.svd(v_cube_eq, compute_uv=False)
    cond_cube_eq = float(s_ceq[0] / s_ceq[-1]) if s_ceq[-1] > 0.0 else float("inf")

    return ConditioningReport(
        family=sym.family,
        dim=sym.dim,
        order=p,
        n_modes=int(v_ball.shape[1]),
        cond_ball=cond_ball,
        cond_ball_equilibrated=cond_ball_eq,
        cond_cube=cond_cube,
        cond_cube_equilibrated=cond_cube_eq,
    )


__all__ = [
    "ConditioningReport",
    "GridP2ML2POperators",
    "SolidHarmonicNormalization",
    "StokesBasisEvaluation",
    "build_grid_p2m_l2p",
    "eval_anisotropic_elliptic",
    "eval_helmholtz_2d",
    "eval_helmholtz_3d",
    "eval_laplace_2d",
    "eval_laplace_3d",
    "eval_maxwell_3d",
    "eval_multi_helmholtz",
    "eval_navier_3d",
    "eval_pde_recurrence_basis",
    "eval_polyharmonic",
    "eval_screened_biharmonic",
    "eval_stokes_2d",
    "eval_stokes_3d",
    "eval_yukawa_2d",
    "eval_yukawa_3d",
    "laplace_3d_recurrence_tables",
    "measure_basis_conditioning",
    "reduced_cylindrical_bessel_i",
    "reduced_cylindrical_bessel_j",
    "reduced_spherical_bessel_i",
    "reduced_spherical_bessel_j",
    "scalar_mode_count",
]
