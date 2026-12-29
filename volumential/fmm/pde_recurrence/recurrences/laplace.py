# SPDX-License-Identifier: MIT
"""Shared helpers and 2D/3D Laplace :math:`L^2(B^d)` orthonormal recurrences."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Literal

import numpy as np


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


