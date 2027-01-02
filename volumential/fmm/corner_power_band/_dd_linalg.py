# SPDX-License-Identifier: MIT
"""Vectorized double-double arithmetic, decimal inversion, and GL rules."""

from __future__ import annotations

import decimal
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import legvander

from ..recursive_3d_rcip.primitives import _leggauss_cached, gl_panel


_DEKKER_SPLIT = 134217729.0  # 2**27 + 1 (exact in IEEE 754 float64)
_DD_UNDERFLOW_GUARD = 1e-290

def _dd_two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)

def _dd_two_prod(a, b):
    p, ca, cb = a * b, _DEKKER_SPLIT * a, _DEKKER_SPLIT * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    return p, ((ah * bh - p) + ah * (b - bh) + (a - ah) * bh) + (a - ah) * (b - bh)

def _dd_add(a0, a1, b0, b1):
    s0, s1 = _dd_two_sum(a0, b0)
    t0, t1 = _dd_two_sum(a1, b1)
    s0, s1 = _dd_two_sum(s0, s1 + t0)
    return _dd_two_sum(s0, s1 + t1)

def _dd_mul(a0, a1, b0, b1):
    p0, p1 = _dd_two_prod(a0, b0)
    return _dd_two_sum(p0, p1 + (a0 * b1 + a1 * b0))

def _dd_matmul(a0, a1, b0, b1):
    c0 = np.zeros((a0.shape[0], b0.shape[1]), float)
    c1 = np.zeros_like(c0)
    for k in range(a0.shape[1]):
        p0, p1 = _dd_mul(
            a0[:, k : k + 1], a1[:, k : k + 1], b0[k : k + 1], b1[k : k + 1],
        )
        c0, c1 = _dd_add(c0, c1, p0, p1)
    return c0, c1

def _decimal_to_dd(val: decimal.Decimal) -> tuple[float, float]:
    hi = float(val)
    if abs(hi) < _DD_UNDERFLOW_GUARD:
        return 0.0, 0.0
    lo = float(val - decimal.Decimal.from_float(hi))
    return hi, 0.0 if abs(lo) < _DD_UNDERFLOW_GUARD else lo

def _invert_collocation_decimal(
    nodes, powers, *, include_constant: bool, weight_exponent: float,
    power_shift: float, prec: int = 65,
):
    n = len(nodes)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec = decimal.Decimal
        one, zero = dec(1), dec(0)
        sh = [dec(repr(float(b) - power_shift)) for b in powers]
        qd = dec(repr(float(weight_exponent)))
        mat = [
            (([one if qd == zero else (qd * lx).exp()] if include_constant else [])
             + [((b + qd) * lx).exp() for b in sh])
            for lx in (dec(repr(float(x))).ln() for x in nodes)
        ]
        pivots = list(range(n))
        for k in range(n):
            piv = max(range(k, n), key=lambda r: abs(mat[r][k]))
            if piv != k:
                mat[k], mat[piv] = mat[piv], mat[k]
                pivots[k], pivots[piv] = pivots[piv], pivots[k]
            if (diag := mat[k][k]) == zero:
                raise np.linalg.LinAlgError("Singular power-band collocation.")
            rk = mat[k]
            for i in range(k + 1, n):
                ri = mat[i]
                fac = ri[k] = ri[k] / diag
                for j in range(k + 1, n):
                    ri[j] -= fac * rk[j]
        i0, i1 = np.empty((n, n), float), np.empty((n, n), float)
        for col in range(n):
            y = [one if pivots[i] == col else zero for i in range(n)]
            for i in range(1, n):
                y[i] -= sum(mat[i][j] * y[j] for j in range(i))
            for i in range(n - 1, -1, -1):
                s = sum(mat[i][j] * y[j] for j in range(i + 1, n))
                y[i] = (y[i] - s) / mat[i][i]
                i0[i, col], i1[i, col] = _decimal_to_dd(y[i])
    return i0, i1

def _eval_basis_dd(t_vals, powers, *, include_constant, power_shift, prec=45):
    ta, off = np.asarray(t_vals, float), int(include_constant)
    f0 = np.ones((len(ta), len(powers) + off), float)
    f1 = np.zeros_like(f0)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec = decimal.Decimal
        sh = [dec(repr(float(b) - power_shift)) for b in powers]
        for i, tv in enumerate(ta):
            lt = dec(repr(float(tv))).ln()
            for j, b in enumerate(sh):
                f0[i, j + off], f1[i, j + off] = _decimal_to_dd((b * lt).exp())
    return f0, f1

def _eval_dyadic_fine_basis_dd(
    powers, *, include_constant, power_shift,
    n_fine_per_panel, n_fine_levels, prec=45,
):
    off, nb = int(include_constant), len(powers) + int(include_constant)
    gx, _ = _leggauss_cached(n_fine_per_panel)
    kw = {"include_constant": include_constant, "power_shift": power_shift}
    uh0, uh1 = _eval_basis_dd(0.75 + 0.25 * gx, powers, prec=prec, **kw)
    ul0, ul1 = _eval_basis_dd(0.25 + 0.25 * gx, powers, prec=prec, **kw)
    st0, st1 = np.ones(nb, float), np.zeros(nb, float)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec, ln2 = decimal.Decimal, decimal.Decimal(2).ln()
        for j, b in enumerate(powers):
            bd = dec(repr(float(b) - power_shift))
            st0[j + off], st1[j + off] = _decimal_to_dd((-bd * ln2).exp())
    f0 = np.empty(((n_fine_levels + 1) * n_fine_per_panel, nb), float)
    f1, sc0, sc1 = np.empty_like(f0), np.ones(nb, float), np.zeros(nb, float)
    for lvl in range(n_fine_levels):
        pi = n_fine_levels - lvl
        sl = slice(pi * n_fine_per_panel, (pi + 1) * n_fine_per_panel)
        f0[sl], f1[sl] = _dd_mul(uh0, uh1, sc0[None, :], sc1[None, :])
        if lvl == n_fine_levels - 1:
            f0[:n_fine_per_panel], f1[:n_fine_per_panel] = _dd_mul(
                ul0, ul1, sc0[None, :], sc1[None, :],
            )
        sc0, sc1 = _dd_mul(sc0, sc1, st0, st1)
        if np.any(tiny := np.abs(sc0) < _DD_UNDERFLOW_GUARD):
            sc0[tiny] = sc1[tiny] = 0.0
    return f0, f1

@lru_cache(maxsize=64)
def _gauss_legendre_rule(n: int):
    x, w = _leggauss_cached(n)
    return x, w, np.linalg.inv(legvander(x, n - 1))

def _legendre_interp_matrix(n: int, t):
    return legvander(np.asarray(t, float), n - 1) @ _gauss_legendre_rule(n)[2]

def _gauss_unit_interval(n: int):
    return gl_panel(n, 0.0, 1.0)
