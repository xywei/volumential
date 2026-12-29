# SPDX-License-Identifier: MIT
"""Exact multivariate Taylor derivative jets, direct evaluation, and M2L builders."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.fmm.taylor_m2l.basis._kernel_parser import (
    ParsedTaylorKernel,
    parse_taylor_kernel,
)
from volumential.fmm.taylor_m2l.basis._polynomial import TaylorBasisSpec


# ---------------------------------------------------------------------------
# Exact Multivariate Taylor Derivative Recurrences (1D, 2D, and 3D)
# ---------------------------------------------------------------------------


def _taylor_power_r_batch(
    d_arr: np.ndarray, max_deg: int, power_s: float, scale: float
) -> np.ndarray:
    """Compute exact 3D Taylor coefficients ``D^(a,b,g) (scale * r^s) / (a!b!g!)``
    in :math:`O(N^3)`.
    """
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    dz = np.ascontiguousarray(d_arr[:, 2], dtype=np.float64)
    r2 = dx * dx + dy * dy + dz * dz
    r = np.sqrt(r2)
    inv_r2 = 1.0 / r2

    f_arr = np.zeros(
        (max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=np.float64
    )
    f_arr[0, 0, 0] = scale * (r**power_s)
    s = float(power_s)

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                g = n - a - b
                if a >= 1:
                    acc = (s - 2.0 * (a - 1)) * dx * f_arr[a - 1, b, g]
                    if a >= 2:
                        acc = acc + (s - (a - 2)) * f_arr[a - 2, b, g]
                    if b >= 1:
                        acc = acc - (2.0 * a) * dy * f_arr[a, b - 1, g]
                    if b >= 2:
                        acc = acc - float(a) * f_arr[a, b - 2, g]
                    if g >= 1:
                        acc = acc - (2.0 * a) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc - float(a) * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(a))
                elif b >= 1:
                    acc = (s - 2.0 * (b - 1)) * dy * f_arr[a, b - 1, g]
                    if b >= 2:
                        acc = acc + (s - (b - 2)) * f_arr[a, b - 2, g]
                    if g >= 1:
                        acc = acc - (2.0 * b) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc - float(b) * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(b))
                else:
                    acc = (s - 2.0 * (g - 1)) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc + (s - (g - 2)) * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(g))
    return f_arr


def _taylor_exp_over_r_batch(
    d_arr: np.ndarray, max_deg: int, alpha: float | complex
) -> np.ndarray:
    """Compute exact 3D Taylor coefficients ``D^(a,b,g) (exp(alpha*r)/(4*pi*r)) /
    (a!b!g!)``.
    """
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    dz = np.ascontiguousarray(d_arr[:, 2], dtype=np.float64)
    r2 = dx * dx + dy * dy + dz * dz
    r = np.sqrt(r2)
    inv_r2 = 1.0 / r2

    is_c = isinstance(alpha, complex) and alpha.imag != 0.0
    dt = np.complex128 if is_c else np.float64
    f_arr = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    g_arr = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    scale = 1.0 / (4.0 * math.pi)
    g_arr[0, 0, 0] = scale * np.exp(alpha * r)
    f_arr[0, 0, 0] = g_arr[0, 0, 0] / r

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                g = n - a - b
                if a >= 1:
                    g_acc = dx * f_arr[a - 1, b, g]
                    if a >= 2:
                        g_acc = g_acc + f_arr[a - 2, b, g]
                    g_arr[a, b, g] = (alpha / float(a)) * g_acc
                    acc = (
                        alpha * dx * g_arr[a - 1, b, g]
                        - (2 * a - 1) * dx * f_arr[a - 1, b, g]
                    )
                    if a >= 2:
                        acc = (
                            acc
                            + alpha * g_arr[a - 2, b, g]
                            - (a - 1) * f_arr[a - 2, b, g]
                        )
                    if b >= 1:
                        acc = acc - (2 * a) * dy * f_arr[a, b - 1, g]
                    if b >= 2:
                        acc = acc - a * f_arr[a, b - 2, g]
                    if g >= 1:
                        acc = acc - (2 * a) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc - a * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(a))
                elif b >= 1:
                    g_acc = dy * f_arr[a, b - 1, g]
                    if b >= 2:
                        g_acc = g_acc + f_arr[a, b - 2, g]
                    g_arr[a, b, g] = (alpha / float(b)) * g_acc
                    acc = (
                        alpha * dy * g_arr[a, b - 1, g]
                        - (2 * b - 1) * dy * f_arr[a, b - 1, g]
                    )
                    if b >= 2:
                        acc = (
                            acc
                            + alpha * g_arr[a, b - 2, g]
                            - (b - 1) * f_arr[a, b - 2, g]
                        )
                    if g >= 1:
                        acc = acc - (2 * b) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc - b * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(b))
                else:
                    g_acc = dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        g_acc = g_acc + f_arr[a, b, g - 2]
                    g_arr[a, b, g] = (alpha / float(g)) * g_acc
                    acc = (
                        alpha * dz * g_arr[a, b, g - 1]
                        - (2 * g - 1) * dz * f_arr[a, b, g - 1]
                    )
                    if g >= 2:
                        acc = (
                            acc
                            + alpha * g_arr[a, b, g - 2]
                            - (g - 1) * f_arr[a, b, g - 2]
                        )
                    f_arr[a, b, g] = acc * (inv_r2 / float(g))
    return f_arr


def _deriv_shift_taylor(
    f_arr: np.ndarray, max_deg: int, ax1: int, ax2: int
) -> np.ndarray:
    """Compute 3D Taylor coefficients of :math:`\\partial_{ax1}\\partial_{ax2} F`
    from *f_arr*.
    """
    m_pts = int(f_arr.shape[3])
    out = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=f_arr.dtype)
    for n in range(max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                g = n - a - b
                idx = [a, b, g]
                fac = 1.0
                idx[ax1] += 1
                fac *= float(idx[ax1])
                idx[ax2] += 1
                fac *= float(idx[ax2])
                out[a, b, g] = fac * f_arr[idx[0], idx[1], idx[2]]
    return out


def _taylor_log_r_2d_batch(
    d_arr: np.ndarray, max_deg: int, box_extent: float
) -> np.ndarray:
    """Compute exact 2D Taylor coefficients ``D^(a,b) ln(b*r) / (a!b!)``."""
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    z = dx + 1j * dy
    inv_z = 1.0 / z
    out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=np.float64)
    out[0, 0] = np.log(float(box_extent) * np.hypot(dx, dy))

    inv_z_pow = np.ones(m_pts, dtype=np.complex128)
    for n in range(1, max_deg + 1):
        inv_z_pow = inv_z_pow * inv_z
        sgn = 1.0 if (n & 1) else -1.0
        base = (sgn / float(n)) * inv_z_pow
        for a in range(n + 1):
            b = n - a
            binom = float(math.comb(n, a))
            out[a, b] = binom * np.real((1j**b) * base)
    return out


def _taylor_r2_log_r_2d_batch(
    d_arr: np.ndarray, max_deg: int, box_extent: float
) -> np.ndarray:
    """Compute exact 2D Taylor coefficients ``D^(a,b) (r^2 * ln(b*r)) / (a!b!)``."""
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    r2 = dx * dx + dy * dy
    log_arr = _taylor_log_r_2d_batch(d_arr, max_deg, box_extent)
    out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=np.float64)
    for n in range(max_deg + 1):
        for a in range(n + 1):
            b = n - a
            acc = r2 * log_arr[a, b]
            if a >= 1:
                acc = acc + 2.0 * dx * log_arr[a - 1, b]
            if b >= 1:
                acc = acc + 2.0 * dy * log_arr[a, b - 1]
            if a >= 2:
                acc = acc + log_arr[a - 2, b]
            if b >= 2:
                acc = acc + log_arr[a, b - 2]
            out[a, b] = acc
    return out


def _deriv_shift_taylor_2d(
    f_arr: np.ndarray, max_deg: int, ax1: int, ax2: int
) -> np.ndarray:
    """Compute 2D Taylor coefficients of :math:`\\partial_{ax1}\\partial_{ax2} F`."""
    m_pts = int(f_arr.shape[2])
    out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=f_arr.dtype)
    for n in range(max_deg + 1):
        for a in range(n + 1):
            b = n - a
            idx = [a, b]
            fac = 1.0
            idx[ax1] += 1
            fac *= float(idx[ax1])
            idx[ax2] += 1
            fac *= float(idx[ax2])
            out[a, b] = fac * f_arr[idx[0], idx[1]]
    return out


def _taylor_bessel_2d_batch(
    d_arr: np.ndarray, max_deg: int, param_b: float, *, is_helmholtz: bool
) -> np.ndarray:
    """Compute exact 2D Taylor coefficients of Yukawa ``K_0(kb*r)/(2*pi)`` or
    Helmholtz ``(i/4)*H_0^(1)(kb*r)`` in :math:`O(N^2)`.
    """
    from scipy.special import hankel1, k0, k1

    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)
    inv_r2 = 1.0 / r2

    kb = float(param_b)
    sigma = -(kb * kb) if is_helmholtz else (kb * kb)
    dt = np.complex128 if is_helmholtz else np.float64
    f_arr = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    g_arr = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=dt)

    if is_helmholtz:
        f_arr[0, 0] = (0.25j) * hankel1(0, kb * r)
        g_arr[0, 0] = (-0.25j * kb) * hankel1(1, kb * r) / r
    else:
        inv_2pi = 1.0 / (2.0 * math.pi)
        f_arr[0, 0] = inv_2pi * k0(kb * r)
        g_arr[0, 0] = (-kb * inv_2pi) * k1(kb * r) / r

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            b = n - a
            if a >= 1:
                f_acc = dx * g_arr[a - 1, b]
                if a >= 2:
                    f_acc = f_acc + g_arr[a - 2, b]
                f_arr[a, b] = f_acc / float(a)

                s_term = dx * f_arr[a - 1, b]
                if a >= 2:
                    s_term = s_term + f_arr[a - 2, b]
                g_acc = (sigma / float(a)) * s_term - 2.0 * dx * g_arr[a - 1, b]
                if a >= 2:
                    g_acc = g_acc - g_arr[a - 2, b]
                if b >= 1:
                    g_acc = g_acc - 2.0 * dy * g_arr[a, b - 1]
                if b >= 2:
                    g_acc = g_acc - g_arr[a, b - 2]
                g_arr[a, b] = g_acc * inv_r2
            else:
                f_acc = dy * g_arr[0, b - 1]
                if b >= 2:
                    f_acc = f_acc + g_arr[0, b - 2]
                f_arr[0, b] = f_acc / float(b)

                s_term = dy * f_arr[0, b - 1]
                if b >= 2:
                    s_term = s_term + f_arr[0, b - 2]
                g_acc = (sigma / float(b)) * s_term - 2.0 * dy * g_arr[0, b - 1]
                if b >= 2:
                    g_acc = g_acc - g_arr[0, b - 2]
                g_arr[0, b] = g_acc * inv_r2
    return f_arr


def _eval_sympy_taylor_jet_1d(
    expr: Any, x_sym: Any, dx: np.ndarray, max_deg: int, dt: Any
) -> np.ndarray | None:
    """Evaluate exact 1D truncated Taylor jet ``[f^(n)(dx)/n!]`` via forward AD.

    Avoids SymPy symbolic expression swell at high degrees (e.g. ``max_deg=40``
    for ``1 / (1 + x**2)`` or ``exp(-x**2)``). Returns ``None`` if *expr*
    contains an unsupported operator so the caller can fall back to ``sp.diff``.
    """
    import sympy as sp

    m_pts = int(dx.size)
    n_tot = max_deg + 1

    def _const_jet(val: complex | float) -> np.ndarray:
        out = np.zeros((n_tot, m_pts), dtype=dt)
        out[0] = val
        return out

    def _mul_jets(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.zeros((n_tot, m_pts), dtype=dt)
        for n in range(n_tot):
            acc = np.zeros(m_pts, dtype=dt)
            for k in range(n + 1):
                acc += a[k] * b[n - k]
            out[n] = acc
        return out

    def _pow_jet(a: np.ndarray, exp_val: float) -> np.ndarray | None:
        n_int = round(exp_val)
        if exp_val >= 0.0 and float(n_int) == exp_val:
            res = _const_jet(1.0)
            base_j = a
            while n_int > 0:
                if n_int & 1:
                    res = _mul_jets(res, base_j)
                n_int >>= 1
                if n_int > 0:
                    base_j = _mul_jets(base_j, base_j)
            return res
        if bool(np.any(np.abs(a[0]) < 1e-300)):
            return None
        out = np.zeros((n_tot, m_pts), dtype=dt)
        out[0] = a[0] ** exp_val
        inv_a0 = 1.0 / a[0]
        for n in range(1, n_tot):
            acc = np.zeros(m_pts, dtype=dt)
            for k in range(1, n + 1):
                acc += (exp_val * float(k) - float(n - k)) * a[k] * out[n - k]
            out[n] = (inv_a0 / float(n)) * acc
        return out

    def _eval(node: Any) -> np.ndarray | None:
        if node == x_sym:
            out = np.zeros((n_tot, m_pts), dtype=dt)
            out[0] = dx
            if max_deg >= 1:
                out[1] = 1.0
            return out
        if not node.has(x_sym):
            return _const_jet(complex(node) if dt == np.complex128 else float(node))
        if isinstance(node, sp.Add):
            acc = np.zeros((n_tot, m_pts), dtype=dt)
            for arg in node.args:
                sub = _eval(arg)
                if sub is None:
                    return None
                acc += sub
            return acc
        if isinstance(node, sp.Mul):
            acc = _const_jet(1.0)
            for arg in node.args:
                sub = _eval(arg)
                if sub is None:
                    return None
                acc = _mul_jets(acc, sub)
            return acc
        if isinstance(node, sp.Pow):
            base, expo = node.args
            if not expo.has(x_sym):
                sub = _eval(base)
                if sub is None:
                    return None
                return _pow_jet(sub, float(expo))
            return None
        if isinstance(node, sp.exp):
            a = _eval(node.args[0])
            if a is None:
                return None
            out = np.zeros((n_tot, m_pts), dtype=dt)
            out[0] = np.exp(a[0])
            for n in range(1, n_tot):
                acc = np.zeros(m_pts, dtype=dt)
                for k in range(1, n + 1):
                    acc += float(k) * a[k] * out[n - k]
                out[n] = acc / float(n)
            return out
        if isinstance(node, sp.log):
            a = _eval(node.args[0])
            if a is None or bool(np.any(np.abs(a[0]) < 1e-300)):
                return None
            out = np.zeros((n_tot, m_pts), dtype=dt)
            out[0] = np.log(a[0])
            inv_a0 = 1.0 / a[0]
            for n in range(1, n_tot):
                acc = float(n) * a[n]
                for k in range(1, n):
                    acc -= float(k) * out[k] * a[n - k]
                out[n] = (inv_a0 / float(n)) * acc
            return out
        if isinstance(node, (sp.sin, sp.cos)):
            a = _eval(node.args[0])
            if a is None:
                return None
            s_arr = np.zeros((n_tot, m_pts), dtype=dt)
            c_arr = np.zeros((n_tot, m_pts), dtype=dt)
            s_arr[0] = np.sin(a[0])
            c_arr[0] = np.cos(a[0])
            for n in range(1, n_tot):
                s_acc = np.zeros(m_pts, dtype=dt)
                c_acc = np.zeros(m_pts, dtype=dt)
                for k in range(1, n + 1):
                    s_acc += float(k) * a[k] * c_arr[n - k]
                    c_acc -= float(k) * a[k] * s_arr[n - k]
                s_arr[n] = s_acc / float(n)
                c_arr[n] = c_acc / float(n)
            return s_arr if isinstance(node, sp.sin) else c_arr
        return None

    return _eval(expr)


def _eval_kernel_taylor_derivatives_1d(
    parsed: ParsedTaylorKernel,
    d_f64: np.ndarray,
    max_deg: int,
    b_ext: float,
) -> np.ndarray:
    """Evaluate 1D scaled Taylor derivatives ``D^a G_b(d) / a!`` of shape
    ``(max_deg+1, M)``.
    """
    dx = np.ascontiguousarray(
        d_f64[:, 0] if d_f64.ndim == 2 else d_f64.ravel(), dtype=np.float64
    )
    m_pts = int(dx.size)
    abs_x = np.abs(dx)
    sgn_x = np.where(dx >= 0.0, 1.0, -1.0)
    kind = parsed.kind

    if kind == "laplace":
        out = np.zeros((max_deg + 1, m_pts), dtype=np.float64)
        out[0] = -0.5 * b_ext * abs_x
        if max_deg >= 1:
            out[1] = -0.5 * b_ext * sgn_x
        return out
    if kind == "biharmonic":
        out = np.zeros((max_deg + 1, m_pts), dtype=np.float64)
        b3 = b_ext**3
        out[0] = (b3 / 12.0) * (abs_x**3)
        if max_deg >= 1:
            out[1] = (b3 / 4.0) * sgn_x * (abs_x * abs_x)
        if max_deg >= 2:
            out[2] = (b3 / 4.0) * abs_x
        if max_deg >= 3:
            out[3] = (b3 / 12.0) * sgn_x
        return out
    if kind == "yukawa":
        kb = parsed.param_at_extent(b_ext)
        out = np.zeros((max_deg + 1, m_pts), dtype=np.float64)
        base = (0.5 / parsed.param) * np.exp(-kb * abs_x)
        rate = -sgn_x * kb
        out[0] = base
        for a in range(1, max_deg + 1):
            out[a] = out[a - 1] * (rate / float(a))
        return out
    if kind == "helmholtz":
        kb = parsed.param_at_extent(b_ext)
        out_c = np.zeros((max_deg + 1, m_pts), dtype=np.complex128)
        base_c = (0.5j / parsed.param) * np.exp(1j * kb * abs_x)
        rate_c = 1j * sgn_x * kb
        out_c[0] = base_c
        for a in range(1, max_deg + 1):
            out_c[a] = out_c[a - 1] * (rate_c / float(a))
        return out_c

    import sympy as sp

    x_sym = sp.Symbol("d0", real=True)
    expr: Any = (
        parsed.kernel.get_expression((x_sym,))
        * parsed.kernel.get_global_scaling_const()
    )
    expr = parsed.kernel.postprocess_at_target(expr, (x_sym,))
    subs: dict[Any, Any] = {}
    for k_name, k_val in parsed.kernel_extra_kwargs:
        subs[sp.Symbol(k_name)] = k_val
        subs[sp.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    expr_b: Any = expr.subs({x_sym: float(b_ext) * x_sym})
    dt = np.complex128 if parsed.is_complex else np.float64
    jet = _eval_sympy_taylor_jet_1d(expr_b, x_sym, dx, max_deg, dt)
    if jet is not None:
        return jet
    f_out = np.zeros((max_deg + 1, m_pts), dtype=dt)
    cur = expr_b
    for a in range(max_deg + 1):
        if a > 0:
            cur = sp.diff(cur, x_sym) / a
        fn = sp.lambdify((x_sym,), cur, "numpy")
        val = fn(dx)
        f_out[a] = np.broadcast_to(np.asarray(val, dtype=dt), (m_pts,))
    return f_out


def _apply_sumpy_source_derivs(kernel_obj: Any, expr: Any, d_sym: Any) -> Any:
    """Apply any wrapped ``AxisSourceDerivative`` layers as ``-d/dr_axis``."""
    import sympy as sp

    import sumpy.kernel as sk

    cur = kernel_obj
    out = expr
    while isinstance(cur, sk.KernelWrapper):
        if isinstance(cur, sk.AxisSourceDerivative):
            out = -sp.diff(out, d_sym[int(cur.axis)])
        cur = cur.inner_kernel
    return out


def _try_eval_deriv_chain_taylor(
    parsed: ParsedTaylorKernel,
    d_f64: np.ndarray,
    max_deg: int,
    b_ext: float,
) -> np.ndarray | None:
    """Fast analytical Taylor derivatives for derivative-wrapped or
    ``LiftedKernel`` scalar kernels (2D and 3D), avoiding slow ``sympy.diff``
    loops on adaptive List 3 / List 4 plans.
    """
    from volumential.fmm.taylor_m2l._lifting import (
        LiftedKernel,
        _extract_sumpy_axis_deriv_chain,
    )

    knl = parsed.kernel
    dim = parsed.dim
    if isinstance(knl, LiftedKernel):
        base_knl = knl.base_kernel
        terms = knl.diff_op.terms
        scale = float(knl.scale)
    else:
        unwrapped = _extract_sumpy_axis_deriv_chain(knl)
        if unwrapped is None:
            return None
        base_knl, diff_op = unwrapped
        terms = diff_op.terms
        scale = 1.0

    base_parsed = parse_taylor_kernel(
        base_knl, kernel_extra_kwargs=dict(parsed.kernel_extra_kwargs)
    )
    if base_parsed.kind not in ("laplace", "biharmonic", "yukawa", "helmholtz"):
        return None
    max_ord = max((sum(alpha) for alpha, _ in terms), default=0)
    f_base = eval_kernel_taylor_derivatives(
        base_parsed, d_f64, max_deg + max_ord, box_extent=b_ext
    )
    m_pts = int(d_f64.shape[0])
    out = np.zeros(((max_deg + 1,) * dim) + (m_pts,), dtype=f_base.dtype)
    idx_1d = np.arange(max_deg + 1, dtype=np.float64)
    for alpha, coeff in terms:
        ord_a = sum(alpha)
        factor = float(coeff) * scale / (b_ext**ord_a)
        slc: list[Any] = []
        w_prod: Any = np.float64(factor)
        for ax in range(dim):
            ka = int(alpha[ax])
            slc.append(slice(ka, max_deg + 1 + ka))
            if ka > 0:
                p_1d = np.ones(max_deg + 1, dtype=np.float64)
                for j in range(1, ka + 1):
                    p_1d = p_1d * (idx_1d + float(j))
                shape = [1] * (dim + 1)
                shape[ax] = max_deg + 1
                w_prod = w_prod * p_1d.reshape(shape)
        slc.append(slice(None))
        out = out + w_prod * f_base[tuple(slc)]
    return out


def _eval_kernel_taylor_derivatives_2d(
    parsed: ParsedTaylorKernel,
    d_f64: np.ndarray,
    max_deg: int,
    b_ext: float,
) -> np.ndarray:
    """Evaluate 2D scaled Taylor derivatives ``D^(a,b) G_b(d) / (a!b!)`` of
    shape ``(max_deg+1, max_deg+1, M)``.
    """
    kind = parsed.kind
    if kind == "laplace":
        return (-1.0 / (2.0 * math.pi)) * _taylor_log_r_2d_batch(
            d_f64, max_deg, b_ext
        )
    if kind == "biharmonic":
        return ((b_ext * b_ext) / (8.0 * math.pi)) * _taylor_r2_log_r_2d_batch(
            d_f64, max_deg, b_ext
        )
    if kind == "yukawa":
        return _taylor_bessel_2d_batch(
            d_f64, max_deg, parsed.param_at_extent(b_ext), is_helmholtz=False
        )
    if kind == "helmholtz":
        return _taylor_bessel_2d_batch(
            d_f64, max_deg, parsed.param_at_extent(b_ext), is_helmholtz=True
        )
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        nu_eff = 0.5 if kind == "stokeslet" else float(parsed.nu)
        # K_ij = (-1/(8*pi*(1-nu)*mu)) * (-(3-4*nu)*delta_ij ln(b*r) + r_i r_j/r^2)
        #      = (-1/(8*pi*(1-nu)*mu)) * (0.5 d_i d_j (r^2 ln(b*r))
        #                                 - (4-4*nu) delta_ij ln(b*r) - 0.5 d_ij)
        f_bih = _taylor_r2_log_r_2d_batch(d_f64, max_deg + 2, b_ext)
        out = 0.5 * _deriv_shift_taylor_2d(f_bih, max_deg, ic, jc)
        if ic == jc:
            out = out - (4.0 - 4.0 * nu_eff) * _taylor_log_r_2d_batch(
                d_f64, max_deg, b_ext
            )
            out[0, 0] = out[0, 0] - 0.5
        return out * (-1.0 / (8.0 * math.pi * (1.0 - nu_eff) * parsed.mu))
    if kind == "stresslet":
        ic, jc, kc = parsed.tensor_comps
        # T_ijk = (1/(pi*b)) * r_i r_j r_k / r^4
        # Using r_i r_j / r^2 = 0.5 d_i d_j (r^2 ln r) - delta_ij (ln r + 0.5)
        # and d_k(r_i r_j / r^2) = (d_ik r_j + d_jk r_i)/r^2 - 2 r_i r_j r_k/r^4:
        # 2 r_i r_j r_k / r^4 = delta_ik d_j(ln r) + delta_jk d_i(ln r)
        #                       - d_k(0.5 d_i d_j (r^2 ln r) - delta_ij ln r)
        f_bih = _taylor_r2_log_r_2d_batch(d_f64, max_deg + 3, b_ext)
        f_ij = 0.5 * _deriv_shift_taylor_2d(f_bih, max_deg + 1, ic, jc)
        m_pts = int(d_f64.shape[0])
        out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=np.float64)
        idx = np.arange(max_deg + 1, dtype=np.float64)
        if kc == 0:
            out = -(idx[:, None, None] + 1.0) * f_ij[1 : max_deg + 2, : max_deg + 1]
        else:
            out = -(idx[None, :, None] + 1.0) * f_ij[: max_deg + 1, 1 : max_deg + 2]
        if len({ic, jc, kc}) < 3:
            f_log = _taylor_log_r_2d_batch(d_f64, max_deg + 1, b_ext)
            for ax_d in (
                ([kc] if ic == jc else [])
                + ([jc] if ic == kc else [])
                + ([ic] if jc == kc else [])
            ):
                if ax_d == 0:
                    out = (
                        out
                        + (idx[:, None, None] + 1.0)
                        * f_log[1 : max_deg + 2, : max_deg + 1]
                    )
                else:
                    out = (
                        out
                        + (idx[None, :, None] + 1.0)
                        * f_log[: max_deg + 1, 1 : max_deg + 2]
                    )
        return out * (0.5 / (math.pi * b_ext))

    fast_lifted = _try_eval_deriv_chain_taylor(parsed, d_f64, max_deg, b_ext)
    if fast_lifted is not None:
        return fast_lifted

    import sympy as sp

    import sumpy.symbolic as sym

    d_sym: Any = sym.make_sym_vector("d", 2)
    expr: Any = (
        parsed.kernel.get_expression(d_sym)
        * parsed.kernel.get_global_scaling_const()
    )
    expr = parsed.kernel.postprocess_at_target(expr, d_sym)
    expr = _apply_sumpy_source_derivs(parsed.kernel, expr, d_sym)
    subs: dict[Any, Any] = {}
    for k_name, k_val in parsed.kernel_extra_kwargs:
        subs[sym.Symbol(k_name)] = k_val
        subs[sym.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    expr_b: Any = expr.subs({d_sym[a]: float(b_ext) * d_sym[a] for a in range(2)})
    m_pts = int(d_f64.shape[0])
    dt = np.complex128 if parsed.is_complex else np.float64
    f_out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    cache_expr: dict[tuple[int, int], Any] = {(0, 0): expr_b}
    for n in range(max_deg + 1):
        for a in range(n + 1):
            b = n - a
            if n > 0:
                if a >= 1:
                    cache_expr[(a, b)] = (
                        sp.diff(cache_expr[(a - 1, b)], d_sym[0]) / a
                    )
                else:
                    cache_expr[(a, b)] = (
                        sp.diff(cache_expr[(a, b - 1)], d_sym[1]) / b
                    )
            fn = sp.lambdify((d_sym[0], d_sym[1]), cache_expr[(a, b)], "numpy")
            val = fn(d_f64[:, 0], d_f64[:, 1])
            f_out[a, b] = np.broadcast_to(np.asarray(val, dtype=dt), (m_pts,))
    return f_out


def eval_kernel_taylor_derivatives(
    parsed: ParsedTaylorKernel,
    d_arr: np.ndarray,
    max_deg: int,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Evaluate scaled Taylor derivatives ``D^alpha G_b(d) / alpha!`` for
    ``|alpha| <= max_deg`` in 1D, 2D, or 3D.

    Returns an array of shape ``(max_deg+1,) * dim + (M,)`` evaluated at
    dimensionless displacements ``d_arr`` of shape ``(M, dim)`` for a box of
    extent ``box_extent``.
    """
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    b_ext = float(box_extent)
    if parsed.dim == 1:
        return _eval_kernel_taylor_derivatives_1d(parsed, d_f64, max_deg, b_ext)
    if parsed.dim == 2:
        return _eval_kernel_taylor_derivatives_2d(parsed, d_f64, max_deg, b_ext)

    kind = parsed.kind
    if kind == "laplace":
        return _taylor_power_r_batch(
            d_f64, max_deg, -1.0, 1.0 / (4.0 * math.pi * b_ext)
        )
    if kind == "biharmonic":
        return _taylor_power_r_batch(d_f64, max_deg, 1.0, -b_ext / (8.0 * math.pi))
    if kind == "yukawa":
        kb = parsed.param_at_extent(b_ext)
        return _taylor_exp_over_r_batch(d_f64, max_deg, -kb) * (1.0 / b_ext)
    if kind == "helmholtz":
        kb = parsed.param_at_extent(b_ext)
        return _taylor_exp_over_r_batch(d_f64, max_deg, 1j * kb) * (1.0 / b_ext)
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        f_r = _taylor_power_r_batch(d_f64, max_deg + 2, 1.0, 1.0)
        d2_r = _deriv_shift_taylor(f_r, max_deg, ic, jc)
        coeff_d2 = 1.0 if kind == "stokeslet" else 1.0 / (2.0 * (1.0 - parsed.nu))
        out = -coeff_d2 * d2_r
        if ic == jc:
            f_invr = _taylor_power_r_batch(d_f64, max_deg, -1.0, 1.0)
            out = out + 2.0 * f_invr
        return out * (-1.0 / (8.0 * math.pi * parsed.mu * b_ext))
    if kind == "stresslet":
        ic, jc, kc = parsed.tensor_comps
        # T_ijk = (1/(4*pi*b^2)) * (d_i d_j d_k r - (delta_ij d_k + delta_ik d_j
        #                            + delta_jk d_i)(1/r))
        f_r = _taylor_power_r_batch(d_f64, max_deg + 3, 1.0, 1.0)
        d2_r = _deriv_shift_taylor(f_r, max_deg + 1, ic, jc)
        idx = np.arange(max_deg + 1, dtype=np.float64)
        s0 = slice(0, max_deg + 1)
        s1 = slice(1, max_deg + 2)
        if kc == 0:
            out = (idx[:, None, None, None] + 1.0) * d2_r[s1, s0, s0]
        elif kc == 1:
            out = (idx[None, :, None, None] + 1.0) * d2_r[s0, s1, s0]
        else:
            out = (idx[None, None, :, None] + 1.0) * d2_r[s0, s0, s1]
        if len({ic, jc, kc}) < 3:
            f_invr = _taylor_power_r_batch(d_f64, max_deg + 1, -1.0, 1.0)
            for ax_d in (
                ([kc] if ic == jc else [])
                + ([jc] if ic == kc else [])
                + ([ic] if jc == kc else [])
            ):
                if ax_d == 0:
                    out = out - (idx[:, None, None, None] + 1.0) * f_invr[s1, s0, s0]
                elif ax_d == 1:
                    out = out - (idx[None, :, None, None] + 1.0) * f_invr[s0, s1, s0]
                else:
                    out = out - (idx[None, None, :, None] + 1.0) * f_invr[s0, s0, s1]
        return out * (1.0 / (4.0 * math.pi * b_ext * b_ext))

    fast_lifted = _try_eval_deriv_chain_taylor(parsed, d_f64, max_deg, b_ext)
    if fast_lifted is not None:
        return fast_lifted

    import sympy as sp

    import sumpy.symbolic as sym

    d_sym: Any = sym.make_sym_vector("d", 3)
    expr: Any = (
        parsed.kernel.get_expression(d_sym)
        * parsed.kernel.get_global_scaling_const()
    )
    expr = parsed.kernel.postprocess_at_target(expr, d_sym)
    expr = _apply_sumpy_source_derivs(parsed.kernel, expr, d_sym)
    subs: dict[Any, Any] = {}
    for k_name, k_val in parsed.kernel_extra_kwargs:
        subs[sym.Symbol(k_name)] = k_val
        subs[sym.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    expr_b: Any = expr.subs({d_sym[a]: float(b_ext) * d_sym[a] for a in range(3)})
    m_pts = int(d_f64.shape[0])
    dt = np.complex128 if parsed.is_complex else np.float64
    f_out = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    cache_expr: dict[tuple[int, int, int], Any] = {(0, 0, 0): expr_b}
    for n in range(max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                g = n - a - b
                if n > 0:
                    if a >= 1:
                        cache_expr[(a, b, g)] = (
                            sp.diff(cache_expr[(a - 1, b, g)], d_sym[0]) / a
                        )
                    elif b >= 1:
                        cache_expr[(a, b, g)] = (
                            sp.diff(cache_expr[(a, b - 1, g)], d_sym[1]) / b
                        )
                    else:
                        cache_expr[(a, b, g)] = (
                            sp.diff(cache_expr[(a, b, g - 1)], d_sym[2]) / g
                        )
                fn = sp.lambdify(
                    (d_sym[0], d_sym[1], d_sym[2]), cache_expr[(a, b, g)], "numpy"
                )
                f_out[a, b, g] = fn(d_f64[:, 0], d_f64[:, 1], d_f64[:, 2])
    return f_out


@lru_cache(maxsize=64)
def _symbolic_kernel_callable(
    kernel: Any,
    dim: int,
    kernel_extra_kwargs: tuple[tuple[str, Any], ...],
) -> Any:
    """Compile and cache a vectorized NumPy evaluator for a symbolic kernel."""
    import sympy as sp

    if dim == 1:
        x_sym = sp.Symbol("d0", real=True)
        expr: Any = (
            kernel.get_expression((x_sym,)) * kernel.get_global_scaling_const()
        )
        expr = kernel.postprocess_at_target(expr, (x_sym,))
        subs: dict[Any, Any] = {}
        for k_name, k_val in kernel_extra_kwargs:
            subs[sp.Symbol(k_name)] = k_val
            subs[sp.Symbol(f"_spatial_constant_{k_name}")] = k_val
        if subs:
            expr = expr.subs(subs)
        return sp.lambdify((x_sym,), expr, "numpy")

    import sumpy.symbolic as sym

    d_sym: Any = sym.make_sym_vector("d", dim)
    expr = kernel.get_expression(d_sym) * kernel.get_global_scaling_const()
    expr = kernel.postprocess_at_target(expr, d_sym)
    subs = {}
    for k_name, k_val in kernel_extra_kwargs:
        subs[sym.Symbol(k_name)] = k_val
        subs[sym.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    return sp.lambdify(tuple(d_sym[ax] for ax in range(dim)), expr, "numpy")


def eval_kernel_direct(
    parsed: ParsedTaylorKernel,
    diff: np.ndarray,
) -> np.ndarray:
    """Evaluate the physical free-space kernel :math:`G(\\mathbf{r})` at
    displacements *diff* ``(..., dim)`` in 1D, 2D, or 3D.
    """
    kind = parsed.kind
    d_arr = np.asarray(diff, dtype=np.float64)

    if parsed.dim == 1:
        x = d_arr[..., 0] if (d_arr.ndim >= 1 and d_arr.shape[-1] == 1) else d_arr
        r = np.abs(x)
        if kind == "laplace":
            return -0.5 * r
        if kind == "biharmonic":
            return (1.0 / 12.0) * (r**3)
        if kind == "yukawa":
            return (0.5 / parsed.param) * np.exp(-parsed.param * r)
        if kind == "helmholtz":
            return (0.5j / parsed.param) * np.exp(1j * parsed.param * r)
        fn = _symbolic_kernel_callable(parsed.kernel, 1, parsed.kernel_extra_kwargs)
        return np.asarray(fn(x))

    if parsed.dim == 2:
        from scipy.special import hankel1, k0

        x = d_arr[..., 0]
        y = d_arr[..., 1]
        r2 = x * x + y * y
        r = np.sqrt(r2)
        if kind == "laplace":
            return (-1.0 / (2.0 * math.pi)) * np.log(r)
        if kind == "biharmonic":
            return (1.0 / (8.0 * math.pi)) * r2 * np.log(r)
        if kind == "yukawa":
            return (1.0 / (2.0 * math.pi)) * k0(parsed.param * r)
        if kind == "helmholtz":
            return (0.25j) * hankel1(0, parsed.param * r)
        if kind in ("stokeslet", "elasticity"):
            ic, jc = parsed.tensor_comps
            coords = (x, y)
            delta = 1.0 if ic == jc else 0.0
            nu_eff = 0.5 if kind == "stokeslet" else float(parsed.nu)
            return (-1.0 / (8.0 * math.pi * (1.0 - nu_eff) * parsed.mu)) * (
                -(3.0 - 4.0 * nu_eff) * delta * np.log(r)
                + (coords[ic] * coords[jc]) / r2
            )
        if kind == "stresslet":
            ic, jc, kc = parsed.tensor_comps
            coords = (x, y)
            return (
                (1.0 / math.pi) * (coords[ic] * coords[jc] * coords[kc]) / (r2 * r2)
            )
        fn = _symbolic_kernel_callable(parsed.kernel, 2, parsed.kernel_extra_kwargs)
        return np.asarray(fn(x, y))

    x = d_arr[..., 0]
    y = d_arr[..., 1]
    z = d_arr[..., 2]
    r = np.sqrt(x * x + y * y + z * z)
    if kind == "laplace":
        return 1.0 / (4.0 * math.pi * r)
    if kind == "biharmonic":
        return -r / (8.0 * math.pi)
    if kind == "yukawa":
        return np.exp(-parsed.param * r) / (4.0 * math.pi * r)
    if kind == "helmholtz":
        return np.exp(1j * parsed.param * r) / (4.0 * math.pi * r)
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        coords = (x, y, z)
        delta = 1.0 if ic == jc else 0.0
        if kind == "stokeslet":
            return (-1.0 / (8.0 * math.pi * parsed.mu)) * (
                delta / r + (coords[ic] * coords[jc]) / (r**3)
            )
        coeff = 1.0 / (2.0 * (1.0 - parsed.nu))
        return (-1.0 / (8.0 * math.pi * parsed.mu)) * (
            (2.0 - coeff) * delta / r + coeff * (coords[ic] * coords[jc]) / (r**3)
        )
    if kind == "stresslet":
        ic, jc, kc = parsed.tensor_comps
        coords = (x, y, z)
        return (
            (3.0 / (4.0 * math.pi)) * (coords[ic] * coords[jc] * coords[kc]) / (r**5)
        )
    fn = _symbolic_kernel_callable(parsed.kernel, 3, parsed.kernel_extra_kwargs)
    return np.asarray(fn(x, y, z))


def build_taylor_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: TaylorBasisSpec,
    d_arr: np.ndarray,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact equilibrated PDE-compressed M2L matrices ``T_all (M, n_modes,
    n_modes)`` in 1D, 2D, or 3D.

    For each displacement ``d_arr[m]``, the matrix ``T_all[m]`` satisfies

    .. math::

        G(b(\\mathbf{d}_m + \\mathbf{v} - \\mathbf{u}))
        \\approx \\tilde{\\mathbf{B}}(\\mathbf{v})^T\\, T_{\\text{all}}[m]\\,
        \\tilde{\\mathbf{B}}(\\mathbf{u})

    to Taylor order :math:`p = \\text{basis.order}`.
    """
    if parsed.dim != basis.dim:
        raise ValueError(
            f"parsed.dim={parsed.dim} does not match basis.dim={basis.dim}"
        )
    d = basis.dim
    p = basis.order
    f_arr = eval_kernel_taylor_derivatives(
        parsed, d_arr, 2 * p, box_extent=box_extent
    )
    ci = np.asarray(basis.comp_ids, dtype=np.int32)
    degs = basis.degrees
    facts = np.array([math.factorial(k) for k in range(2 * p + 1)], dtype=np.float64)

    idx_axes = tuple(ci[:, ax][:, None] + ci[:, ax][None, :] for ax in range(d))
    fact_prod = facts[idx_axes[0]]
    for ax in range(1, d):
        fact_prod = fact_prod * facts[idx_axes[ax]]

    mult = (
        ((-1.0) ** degs[None, :])
        * (basis.rho ** (degs[:, None] + degs[None, :]))
        * fact_prod
        * basis.b_norms[:, None]
        * basis.b_norms[None, :]
    )
    f_sel = f_arr[(*idx_axes, slice(None))]
    t_all = np.transpose(f_sel, (2, 0, 1)) * mult[None, :, :]
    return np.ascontiguousarray(t_all)


