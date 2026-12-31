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


def _taylor_power_r_batch(
    d_arr: np.ndarray, max_deg: int, power_s: float, scale: float
) -> np.ndarray:
    """Compute 3D Taylor coefficients ``D^(a,b,g) (scale * r^s) / (a!b!g!)``."""
    m_pts = int(d_arr.shape[0])
    dc = [np.ascontiguousarray(d_arr[:, k], dtype=np.float64) for k in range(3)]
    r2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]
    inv_r2, s = 1.0 / r2, float(power_s)
    f_arr = np.zeros(
        (max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=np.float64
    )
    f_arr[0, 0, 0] = scale * (np.sqrt(r2) ** power_s)

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                idx = [a, b, n - a - b]
                k = 0 if a >= 1 else (1 if b >= 1 else 2)
                c = idx[k]
                i1 = list(idx)
                i1[k] -= 1
                acc = (s - 2.0 * (c - 1)) * dc[k] * f_arr[tuple(i1)]
                if c >= 2:
                    i2 = list(idx)
                    i2[k] -= 2
                    acc = acc + (s - (c - 2)) * f_arr[tuple(i2)]
                for j in range(k + 1, 3):
                    if idx[j] >= 1:
                        j1 = list(idx)
                        j1[j] -= 1
                        acc = acc - (2.0 * c) * dc[j] * f_arr[tuple(j1)]
                    if idx[j] >= 2:
                        j2 = list(idx)
                        j2[j] -= 2
                        acc = acc - float(c) * f_arr[tuple(j2)]
                f_arr[a, b, idx[2]] = acc * (inv_r2 / float(c))
    return f_arr


def _taylor_exp_over_r_batch(
    d_arr: np.ndarray, max_deg: int, alpha: float | complex
) -> np.ndarray:
    """Compute 3D Taylor coefficients ``D^(a,b,g) (exp(alpha*r)/(4*pi*r)) / a!``."""
    m_pts = int(d_arr.shape[0])
    dc = [np.ascontiguousarray(d_arr[:, k], dtype=np.float64) for k in range(3)]
    r2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]
    r, inv_r2 = np.sqrt(r2), 1.0 / r2
    dt = (
        np.complex128
        if (isinstance(alpha, complex) and alpha.imag != 0.0)
        else np.float64
    )
    f_arr = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    g_arr = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    g_arr[0, 0, 0] = (1.0 / (4.0 * math.pi)) * np.exp(alpha * r)
    f_arr[0, 0, 0] = g_arr[0, 0, 0] / r

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                idx = [a, b, n - a - b]
                k = 0 if a >= 1 else (1 if b >= 1 else 2)
                c = idx[k]
                i1 = list(idx)
                i1[k] -= 1
                t1 = tuple(i1)
                g_acc = dc[k] * f_arr[t1]
                acc = alpha * dc[k] * g_arr[t1] - (2 * c - 1) * dc[k] * f_arr[t1]
                if c >= 2:
                    i2 = list(idx)
                    i2[k] -= 2
                    t2 = tuple(i2)
                    g_acc = g_acc + f_arr[t2]
                    acc = acc + alpha * g_arr[t2] - (c - 1) * f_arr[t2]
                g_arr[a, b, idx[2]] = (alpha / float(c)) * g_acc
                for j in range(k + 1, 3):
                    if idx[j] >= 1:
                        j1 = list(idx)
                        j1[j] -= 1
                        acc = acc - (2 * c) * dc[j] * f_arr[tuple(j1)]
                    if idx[j] >= 2:
                        j2 = list(idx)
                        j2[j] -= 2
                        acc = acc - c * f_arr[tuple(j2)]
                f_arr[a, b, idx[2]] = acc * (inv_r2 / float(c))
    return f_arr


def _deriv1_shift_nd(f_arr: np.ndarray, max_deg: int, ax: int) -> np.ndarray:
    """Compute ``d/dr_ax`` of a scaled Taylor jet ``f_arr`` up to *max_deg*."""
    dim = f_arr.ndim - 1
    slc: list[Any] = [slice(0, max_deg + 1)] * dim + [slice(None)]
    slc[ax] = slice(1, max_deg + 2)
    shape = [1] * (dim + 1)
    shape[ax] = max_deg + 1
    w = (np.arange(max_deg + 1, dtype=np.float64) + 1.0).reshape(shape)
    return w * f_arr[tuple(slc)]


def _deriv_shift_taylor_nd(
    f_arr: np.ndarray, max_deg: int, ax1: int, ax2: int
) -> np.ndarray:
    """Compute *dim*-D Taylor coeffs of :math:`\\partial_{ax1}\\partial_{ax2} F`."""
    d1 = _deriv1_shift_nd(f_arr, max_deg + 1, ax1)
    return _deriv1_shift_nd(d1, max_deg, ax2)


def _deriv_shift_taylor(
    f_arr: np.ndarray, max_deg: int, ax1: int, ax2: int
) -> np.ndarray:
    """Compute 3D Taylor coefficients of :math:`\\partial_{ax1}\\partial_{ax2} F`."""
    return _deriv_shift_taylor_nd(f_arr, max_deg, ax1, ax2)


def _deriv_shift_taylor_2d(
    f_arr: np.ndarray, max_deg: int, ax1: int, ax2: int
) -> np.ndarray:
    """Compute 2D Taylor coefficients of :math:`\\partial_{ax1}\\partial_{ax2} F`."""
    return _deriv_shift_taylor_nd(f_arr, max_deg, ax1, ax2)


def _taylor_log_r_2d_batch(
    d_arr: np.ndarray, max_deg: int, box_extent: float
) -> np.ndarray:
    """Compute exact 2D Taylor coefficients ``D^(a,b) ln(b*r) / (a!b!)``."""
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    inv_z = 1.0 / (dx + 1j * dy)
    out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=np.float64)
    out[0, 0] = np.log(float(box_extent) * np.hypot(dx, dy))
    inv_z_pow = np.ones(m_pts, dtype=np.complex128)
    for n in range(1, max_deg + 1):
        inv_z_pow = inv_z_pow * inv_z
        base = ((1.0 if (n & 1) else -1.0) / float(n)) * inv_z_pow
        for a in range(n + 1):
            b = n - a
            out[a, b] = float(math.comb(n, a)) * np.real((1j**b) * base)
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


def _taylor_bessel_2d_batch(
    d_arr: np.ndarray, max_deg: int, param_b: float, *, is_helmholtz: bool
) -> np.ndarray:
    """Compute 2D Taylor jets of Yukawa ``K_0/(2pi)`` or Helmholtz ``i/4 H_0``."""
    from scipy.special import hankel1, k0, k1

    m_pts = int(d_arr.shape[0])
    dc = [np.ascontiguousarray(d_arr[:, k], dtype=np.float64) for k in range(2)]
    r2 = dc[0] * dc[0] + dc[1] * dc[1]
    r, inv_r2, kb = np.sqrt(r2), 1.0 / r2, float(param_b)
    sigma = -(kb * kb) if is_helmholtz else (kb * kb)
    dt = np.complex128 if is_helmholtz else np.float64
    f_arr = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    g_arr = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    if is_helmholtz:
        f_arr[0, 0] = 0.25j * hankel1(0, kb * r)
        g_arr[0, 0] = (-0.25j * kb) * hankel1(1, kb * r) / r
    else:
        inv_2pi = 1.0 / (2.0 * math.pi)
        f_arr[0, 0] = inv_2pi * k0(kb * r)
        g_arr[0, 0] = (-kb * inv_2pi) * k1(kb * r) / r

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            idx = [a, n - a]
            k = 0 if a >= 1 else 1
            c = idx[k]
            i1 = list(idx)
            i1[k] -= 1
            t1 = tuple(i1)
            f_acc = dc[k] * g_arr[t1]
            s_term = dc[k] * f_arr[t1]
            g_acc = -2.0 * dc[k] * g_arr[t1]
            if c >= 2:
                i2 = list(idx)
                i2[k] -= 2
                t2 = tuple(i2)
                f_acc = f_acc + g_arr[t2]
                s_term = s_term + f_arr[t2]
                g_acc = g_acc - g_arr[t2]
            f_arr[a, idx[1]] = f_acc / float(c)
            g_acc = (sigma / float(c)) * s_term + g_acc
            if k == 0:
                if idx[1] >= 1:
                    g_acc = g_acc - 2.0 * dc[1] * g_arr[a, idx[1] - 1]
                if idx[1] >= 2:
                    g_acc = g_acc - g_arr[a, idx[1] - 2]
            g_arr[a, idx[1]] = g_acc * inv_r2
    return f_arr


def _eval_sympy_taylor_jet_1d(
    expr: Any, x_sym: Any, dx: np.ndarray, max_deg: int, dt: Any
) -> np.ndarray | None:
    """Evaluate exact 1D truncated Taylor jet ``[f^(n)(dx)/n!]`` via forward AD."""
    import sympy as sp

    m_pts, n_tot = int(dx.size), max_deg + 1

    def _const(val: complex | float) -> np.ndarray:
        out = np.zeros((n_tot, m_pts), dtype=dt)
        out[0] = val
        return out

    def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.zeros((n_tot, m_pts), dtype=dt)
        for n in range(n_tot):
            for k in range(n + 1):
                out[n] += a[k] * b[n - k]
        return out

    def _pow(a: np.ndarray, exp_val: float) -> np.ndarray | None:
        n_int = round(exp_val)
        if exp_val >= 0.0 and float(n_int) == exp_val:
            res, base_j = _const(1.0), a
            while n_int > 0:
                if n_int & 1:
                    res = _mul(res, base_j)
                n_int >>= 1
                if n_int > 0:
                    base_j = _mul(base_j, base_j)
            return res
        if bool(np.any(np.abs(a[0]) < 1e-300)):
            return None
        out = np.zeros((n_tot, m_pts), dtype=dt)
        out[0], inv_a0 = a[0] ** exp_val, 1.0 / a[0]
        for n in range(1, n_tot):
            acc = sum(
                (exp_val * k - (n - k)) * a[k] * out[n - k] for k in range(1, n + 1)
            )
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
            return _const(complex(node) if dt == np.complex128 else float(node))
        if isinstance(node, sp.Add):
            acc = _const(0.0)
            for arg in node.args:
                sub = _eval(arg)
                if sub is None:
                    return None
                acc = acc + sub
            return acc
        if isinstance(node, sp.Mul):
            acc = _const(1.0)
            for arg in node.args:
                sub = _eval(arg)
                if sub is None:
                    return None
                acc = _mul(acc, sub)
            return acc
        if isinstance(node, sp.Pow):
            base, expo = node.args
            if expo.has(x_sym):
                return None
            sub = _eval(base)
            return None if sub is None else _pow(sub, float(expo))
        if isinstance(node, sp.exp):
            a = _eval(node.args[0])
            if a is None:
                return None
            out = np.zeros((n_tot, m_pts), dtype=dt)
            out[0] = np.exp(a[0])
            for n in range(1, n_tot):
                out[n] = sum(
                    float(k) * a[k] * out[n - k] for k in range(1, n + 1)
                ) / float(n)
            return out
        if isinstance(node, sp.log):
            a = _eval(node.args[0])
            if a is None or bool(np.any(np.abs(a[0]) < 1e-300)):
                return None
            out = np.zeros((n_tot, m_pts), dtype=dt)
            out[0], inv_a0 = np.log(a[0]), 1.0 / a[0]
            for n in range(1, n_tot):
                acc = float(n) * a[n] - sum(
                    float(k) * out[k] * a[n - k] for k in range(1, n)
                )
                out[n] = (inv_a0 / float(n)) * acc
            return out
        if isinstance(node, (sp.sin, sp.cos)):
            a = _eval(node.args[0])
            if a is None:
                return None
            s_arr = np.zeros((n_tot, m_pts), dtype=dt)
            c_arr = np.zeros((n_tot, m_pts), dtype=dt)
            s_arr[0], c_arr[0] = np.sin(a[0]), np.cos(a[0])
            for n in range(1, n_tot):
                s_arr[n] = sum(
                    float(k) * a[k] * c_arr[n - k] for k in range(1, n + 1)
                ) / float(n)
                c_arr[n] = -sum(
                    float(k) * a[k] * s_arr[n - k] for k in range(1, n + 1)
                ) / float(n)
            return s_arr if isinstance(node, sp.sin) else c_arr
        return None

    return _eval(expr)


def _apply_sumpy_source_derivs(kernel_obj: Any, expr: Any, d_sym: Any) -> Any:
    """Apply any wrapped ``AxisSourceDerivative`` layers as ``-d/dr_axis``."""
    import sympy as sp

    import sumpy.kernel as sk

    cur, out = kernel_obj, expr
    while isinstance(cur, sk.KernelWrapper):
        if isinstance(cur, sk.AxisSourceDerivative):
            out = -sp.diff(out, d_sym[int(cur.axis)])
        cur = cur.inner_kernel
    return out


def _build_symbolic_expr(
    kernel: Any,
    dim: int,
    kernel_extra_kwargs: tuple[tuple[str, Any], ...],
    *,
    b_ext: float = 1.0,
    apply_src_derivs: bool = False,
) -> tuple[tuple[Any, ...], Any]:
    """Build a substituted SymPy expression and coordinate symbol tuple."""
    import sympy as sp

    if dim == 1:
        d_sym: Any = (sp.Symbol("d0", real=True),)
        sym_ctor: Any = sp.Symbol
    else:
        import sumpy.symbolic as sym

        d_sym = sym.make_sym_vector("d", dim)
        sym_ctor = sym.Symbol

    expr: Any = kernel.get_expression(d_sym) * kernel.get_global_scaling_const()
    expr = kernel.postprocess_at_target(expr, d_sym)
    if apply_src_derivs and dim > 1:
        expr = _apply_sumpy_source_derivs(kernel, expr, d_sym)
    subs: dict[Any, Any] = {}
    for k_name, k_val in kernel_extra_kwargs:
        subs[sym_ctor(k_name)] = k_val
        subs[sym_ctor(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    if b_ext != 1.0:
        expr = expr.subs({d_sym[a]: float(b_ext) * d_sym[a] for a in range(dim)})
    return tuple(d_sym[a] for a in range(dim)), expr


def _eval_symbolic_taylor_nd(
    parsed: ParsedTaylorKernel, d_f64: np.ndarray, max_deg: int, b_ext: float
) -> np.ndarray:
    """Fallback symbolic differentiation Taylor jet evaluator for 1D/2D/3D."""
    import sympy as sp

    dim = parsed.dim
    d_syms, expr_b = _build_symbolic_expr(
        parsed.kernel,
        dim,
        parsed.kernel_extra_kwargs,
        b_ext=b_ext,
        apply_src_derivs=True,
    )
    dt = np.complex128 if parsed.is_complex else np.float64
    if dim == 1:
        dx = np.ascontiguousarray(
            d_f64[:, 0] if d_f64.ndim == 2 else d_f64.ravel(), dtype=np.float64
        )
        jet = _eval_sympy_taylor_jet_1d(expr_b, d_syms[0], dx, max_deg, dt)
        if jet is not None:
            return jet
        d_cols = (dx,)
    else:
        d_cols = tuple(d_f64[:, a] for a in range(dim))

    m_pts = int(d_cols[0].size)
    f_out = np.zeros(((max_deg + 1,) * dim) + (m_pts,), dtype=dt)
    zero_key = (0,) * dim
    cache: dict[tuple[int, ...], Any] = {zero_key: expr_b}

    def _iter_indices(n: int) -> list[tuple[int, ...]]:
        if dim == 1:
            return [(n,)]
        if dim == 2:
            return [(a, n - a) for a in range(n + 1)]
        return [(a, b, n - a - b) for a in range(n + 1) for b in range(n - a + 1)]

    for n in range(max_deg + 1):
        for key in _iter_indices(n):
            if n > 0:
                ax = next(i for i, v in enumerate(key) if v >= 1)
                prev = list(key)
                prev[ax] -= 1
                cache[key] = sp.diff(cache[tuple(prev)], d_syms[ax]) / key[ax]
            fn = sp.lambdify(d_syms, cache[key], "numpy")
            val = fn(*d_cols)
            f_out[key] = np.broadcast_to(np.asarray(val, dtype=dt), (m_pts,))
    return f_out


def _eval_kernel_taylor_derivatives_1d(
    parsed: ParsedTaylorKernel, d_f64: np.ndarray, max_deg: int, b_ext: float
) -> np.ndarray:
    """Evaluate 1D scaled Taylor derivatives ``D^a G_b(d) / a!``."""
    dx = np.ascontiguousarray(
        d_f64[:, 0] if d_f64.ndim == 2 else d_f64.ravel(), dtype=np.float64
    )
    m_pts, abs_x = int(dx.size), np.abs(dx)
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
    if kind in ("yukawa", "helmholtz"):
        is_h = kind == "helmholtz"
        kb = parsed.param_at_extent(b_ext)
        dt = np.complex128 if is_h else np.float64
        out = np.zeros((max_deg + 1, m_pts), dtype=dt)
        out[0] = ((0.5j if is_h else 0.5) / parsed.param) * np.exp(
            (1j if is_h else -1.0) * kb * abs_x
        )
        rate = (1j if is_h else -1.0) * sgn_x * kb
        for a in range(1, max_deg + 1):
            out[a] = out[a - 1] * (rate / float(a))
        return out
    return _eval_symbolic_taylor_nd(parsed, d_f64, max_deg, b_ext)


def _try_eval_deriv_chain_taylor(
    parsed: ParsedTaylorKernel, d_f64: np.ndarray, max_deg: int, b_ext: float
) -> np.ndarray | None:
    """Fast analytical Taylor derivatives for derivative-wrapped scalar kernels."""
    from volumential.fmm.taylor_m2l._lifting import (
        LiftedKernel,
        _extract_sumpy_axis_deriv_chain,
    )

    knl, dim = parsed.kernel, parsed.dim
    if isinstance(knl, LiftedKernel):
        base_knl, terms, scale = knl.base_kernel, knl.diff_op.terms, float(knl.scale)
    else:
        unwrapped = _extract_sumpy_axis_deriv_chain(knl)
        if unwrapped is None:
            return None
        base_knl, diff_op = unwrapped
        terms, scale = diff_op.terms, 1.0

    base_p = parse_taylor_kernel(
        base_knl, kernel_extra_kwargs=dict(parsed.kernel_extra_kwargs)
    )
    if base_p.kind not in ("laplace", "biharmonic", "yukawa", "helmholtz"):
        return None
    max_ord = max((sum(alpha) for alpha, _ in terms), default=0)
    f_base = eval_kernel_taylor_derivatives(
        base_p, d_f64, max_deg + max_ord, box_extent=b_ext
    )
    m_pts = int(d_f64.shape[0])
    out = np.zeros(((max_deg + 1,) * dim) + (m_pts,), dtype=f_base.dtype)
    idx_1d = np.arange(max_deg + 1, dtype=np.float64)
    for alpha, coeff in terms:
        w_prod: Any = np.float64(float(coeff) * scale / (b_ext ** sum(alpha)))
        slc: list[Any] = []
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
    parsed: ParsedTaylorKernel, d_f64: np.ndarray, max_deg: int, b_ext: float
) -> np.ndarray:
    """Evaluate 2D scaled Taylor derivatives ``D^(a,b) G_b(d) / (a!b!)``."""
    kind = parsed.kind
    if kind == "laplace":
        return (-1.0 / (2.0 * math.pi)) * _taylor_log_r_2d_batch(
            d_f64, max_deg, b_ext
        )
    if kind == "biharmonic":
        return ((b_ext * b_ext) / (8.0 * math.pi)) * _taylor_r2_log_r_2d_batch(
            d_f64, max_deg, b_ext
        )
    if kind in ("yukawa", "helmholtz"):
        return _taylor_bessel_2d_batch(
            d_f64,
            max_deg,
            parsed.param_at_extent(b_ext),
            is_helmholtz=(kind == "helmholtz"),
        )
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        nu_eff = 0.5 if kind == "stokeslet" else float(parsed.nu)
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
        f_bih = _taylor_r2_log_r_2d_batch(d_f64, max_deg + 3, b_ext)
        f_ij = 0.5 * _deriv_shift_taylor_2d(f_bih, max_deg + 1, ic, jc)
        out = -_deriv1_shift_nd(f_ij, max_deg, kc)
        if len({ic, jc, kc}) < 3:
            f_log = _taylor_log_r_2d_batch(d_f64, max_deg + 1, b_ext)
            for ax_d in (
                ([kc] if ic == jc else [])
                + ([jc] if ic == kc else [])
                + ([ic] if jc == kc else [])
            ):
                out = out + _deriv1_shift_nd(f_log, max_deg, ax_d)
        return out * (0.5 / (math.pi * b_ext))

    fast = _try_eval_deriv_chain_taylor(parsed, d_f64, max_deg, b_ext)
    return (
        fast
        if fast is not None
        else _eval_symbolic_taylor_nd(parsed, d_f64, max_deg, b_ext)
    )


def eval_kernel_taylor_derivatives(
    parsed: ParsedTaylorKernel,
    d_arr: np.ndarray,
    max_deg: int,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Evaluate scaled Taylor derivatives ``D^alpha G_b(d) / alpha!``."""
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
    if kind in ("yukawa", "helmholtz"):
        kb = parsed.param_at_extent(b_ext)
        alpha: float | complex = 1j * kb if kind == "helmholtz" else -kb
        return _taylor_exp_over_r_batch(d_f64, max_deg, alpha) * (1.0 / b_ext)
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        f_r = _taylor_power_r_batch(d_f64, max_deg + 2, 1.0, 1.0)
        d2_r = _deriv_shift_taylor(f_r, max_deg, ic, jc)
        coeff = 1.0 if kind == "stokeslet" else 1.0 / (2.0 * (1.0 - parsed.nu))
        out = -coeff * d2_r
        if ic == jc:
            out = out + 2.0 * _taylor_power_r_batch(d_f64, max_deg, -1.0, 1.0)
        return out * (-1.0 / (8.0 * math.pi * parsed.mu * b_ext))
    if kind == "stresslet":
        ic, jc, kc = parsed.tensor_comps
        f_r = _taylor_power_r_batch(d_f64, max_deg + 3, 1.0, 1.0)
        d2_r = _deriv_shift_taylor(f_r, max_deg + 1, ic, jc)
        out = _deriv1_shift_nd(d2_r, max_deg, kc)
        if len({ic, jc, kc}) < 3:
            f_invr = _taylor_power_r_batch(d_f64, max_deg + 1, -1.0, 1.0)
            for ax_d in (
                ([kc] if ic == jc else [])
                + ([jc] if ic == kc else [])
                + ([ic] if jc == kc else [])
            ):
                out = out - _deriv1_shift_nd(f_invr, max_deg, ax_d)
        return out * (1.0 / (4.0 * math.pi * b_ext * b_ext))

    fast = _try_eval_deriv_chain_taylor(parsed, d_f64, max_deg, b_ext)
    return (
        fast
        if fast is not None
        else _eval_symbolic_taylor_nd(parsed, d_f64, max_deg, b_ext)
    )


@lru_cache(maxsize=64)
def _symbolic_kernel_callable(
    kernel: Any,
    dim: int,
    kernel_extra_kwargs: tuple[tuple[str, Any], ...],
) -> Any:
    """Compile and cache a vectorized NumPy evaluator for a symbolic kernel."""
    import sympy as sp

    d_syms, expr = _build_symbolic_expr(kernel, dim, kernel_extra_kwargs)
    return sp.lambdify(d_syms, expr, "numpy")


def eval_kernel_direct(parsed: ParsedTaylorKernel, diff: np.ndarray) -> np.ndarray:
    """Evaluate the physical free-space kernel :math:`G(\\mathbf{r})` at *diff*."""
    kind, d_arr = parsed.kind, np.asarray(diff, dtype=np.float64)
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
        return np.asarray(
            _symbolic_kernel_callable(parsed.kernel, 1, parsed.kernel_extra_kwargs)(
                x
            )
        )

    coords = tuple(d_arr[..., ax] for ax in range(parsed.dim))
    r2 = sum(c * c for c in coords)
    r = np.sqrt(r2)
    if parsed.dim == 2:
        from scipy.special import hankel1, k0

        if kind == "laplace":
            return (-1.0 / (2.0 * math.pi)) * np.log(r)
        if kind == "biharmonic":
            return (1.0 / (8.0 * math.pi)) * r2 * np.log(r)
        if kind == "yukawa":
            return (1.0 / (2.0 * math.pi)) * k0(parsed.param * r)
        if kind == "helmholtz":
            return 0.25j * hankel1(0, parsed.param * r)
        if kind in ("stokeslet", "elasticity"):
            ic, jc = parsed.tensor_comps
            delta = 1.0 if ic == jc else 0.0
            nu_e = 0.5 if kind == "stokeslet" else float(parsed.nu)
            return (-1.0 / (8.0 * math.pi * (1.0 - nu_e) * parsed.mu)) * (
                -(3.0 - 4.0 * nu_e) * delta * np.log(r)
                + (coords[ic] * coords[jc]) / r2
            )
        if kind == "stresslet":
            ic, jc, kc = parsed.tensor_comps
            return (
                (1.0 / math.pi) * (coords[ic] * coords[jc] * coords[kc]) / (r2 * r2)
            )
    else:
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
            delta = 1.0 if ic == jc else 0.0
            c = 1.0 if kind == "stokeslet" else 1.0 / (2.0 * (1.0 - parsed.nu))
            return (-1.0 / (8.0 * math.pi * parsed.mu)) * (
                (2.0 - c) * delta / r + c * (coords[ic] * coords[jc]) / (r**3)
            )
        if kind == "stresslet":
            ic, jc, kc = parsed.tensor_comps
            return (
                (3.0 / (4.0 * math.pi))
                * (coords[ic] * coords[jc] * coords[kc])
                / (r**5)
            )

    fn = _symbolic_kernel_callable(
        parsed.kernel, parsed.dim, parsed.kernel_extra_kwargs
    )
    return np.asarray(fn(*coords))


def build_taylor_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: TaylorBasisSpec,
    d_arr: np.ndarray,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact equilibrated PDE-compressed M2L matrices ``(M, n_m, n_m)``."""
    if parsed.dim != basis.dim:
        raise ValueError(
            f"parsed.dim={parsed.dim} does not match basis.dim={basis.dim}"
        )
    d, p = basis.dim, basis.order
    f_arr = eval_kernel_taylor_derivatives(
        parsed, d_arr, 2 * p, box_extent=box_extent
    )
    ci = np.asarray(basis.comp_ids, dtype=np.int32)
    degs = basis.degrees
    facts = np.array([math.factorial(k) for k in range(2 * p + 1)], np.float64)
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
    t_all = np.transpose(f_arr[(*idx_axes, slice(None))], (2, 0, 1)) * mult[None]
    return np.ascontiguousarray(t_all)
