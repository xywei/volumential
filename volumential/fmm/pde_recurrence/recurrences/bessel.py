# SPDX-License-Identifier: MIT
"""Miller downward reduced Bessel recurrences and 2D/3D Helmholtz/Yukawa bases."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.pde_recurrence.recurrences.laplace import (
    SolidHarmonicNormalization,
    _as_points,
    _column_equilibrate,
    _default_radius,
    _laplace_2d_raw_cs,
    _laplace_3d_raw_cs,
    _laplace_3d_raw_grad,
    _schmidt_perm_from_orthonormal,
    _schmidt_weights_in_schmidt_order,
)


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


