# SPDX-License-Identifier: MIT
"""Vectorized double-double arithmetic, decimal inversion, and GL rules."""

from __future__ import annotations

import decimal
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander


# ---------------------------------------------------------------------------
# Vectorized double-double and stdlib-decimal high-precision linear algebra
# ---------------------------------------------------------------------------

_DEKKER_SPLIT = 134217729.0  # 2**27 + 1 (exact in IEEE 754 float64)
_DD_UNDERFLOW_GUARD = 1e-290


def _dd_two_sum(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Error-free Knuth TwoSum transformation."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_two_prod(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Error-free Dekker TwoProd transformation for float64 arrays."""
    p = a * b
    ca = _DEKKER_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _DEKKER_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _dd_add(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Add two double-double arrays ``(a0, a1) + (b0, b1)``."""
    s0, s1 = _dd_two_sum(a0, b0)
    t0, t1 = _dd_two_sum(a1, b1)
    s1 = s1 + t0
    s0, s1 = _dd_two_sum(s0, s1)
    return _dd_two_sum(s0, s1 + t1)


def _dd_mul(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Multiply two double-double arrays ``(a0, a1) * (b0, b1)``."""
    p0, p1 = _dd_two_prod(a0, b0)
    return _dd_two_sum(p0, p1 + (a0 * b1 + a1 * b0))


def _dd_matmul(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Matrix product of two double-double arrays via compensated outer sums."""
    n_rows, n_inner = a0.shape
    n_cols = b0.shape[1]
    c0 = np.zeros((n_rows, n_cols), dtype=float)
    c1 = np.zeros((n_rows, n_cols), dtype=float)
    for k in range(n_inner):
        p0, p1 = _dd_mul(
            a0[:, k : k + 1],
            a1[:, k : k + 1],
            b0[k : k + 1, :],
            b1[k : k + 1, :],
        )
        c0, c1 = _dd_add(c0, c1, p0, p1)
    return c0, c1


def _decimal_to_dd(val: decimal.Decimal) -> tuple[float, float]:
    """Split a :class:`decimal.Decimal` into a double-double pair ``(hi, lo)``."""
    hi = float(val)
    if abs(hi) < _DD_UNDERFLOW_GUARD:
        return 0.0, 0.0
    lo = float(val - decimal.Decimal.from_float(hi))
    if abs(lo) < _DD_UNDERFLOW_GUARD:
        lo = 0.0
    return hi, lo


def _invert_collocation_decimal(
    nodes: Sequence[float] | np.ndarray,
    powers: Sequence[float] | np.ndarray,
    *,
    include_constant: bool,
    weight_exponent: float,
    power_shift: float,
    prec: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert the weighted collocation matrix ``B`` in extended decimal precision.

    Builds ``B[j, i] = t_j**q * f_i(t_j)`` and computes ``B^{-1}`` via
    partial-pivoted LU in ``prec`` decimal digits using Python's standard
    :mod:`decimal` module, returning the inverse split into a double-double
    pair ``(inv_hi, inv_lo)``.
    """
    n_pts = len(nodes)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec = decimal.Decimal
        one = dec(1)
        zero = dec(0)
        shifted_powers = [dec(repr(float(b) - power_shift)) for b in powers]
        q_dec = dec(repr(float(weight_exponent)))
        log_nodes = [dec(repr(float(x))).ln() for x in nodes]

        mat: list[list[decimal.Decimal]] = []
        for lx in log_nodes:
            row: list[decimal.Decimal] = []
            if include_constant:
                row.append(one if q_dec == zero else (q_dec * lx).exp())
            for b_dec in shifted_powers:
                row.append(((b_dec + q_dec) * lx).exp())
            mat.append(row)

        pivots = list(range(n_pts))
        for k in range(n_pts):
            piv = max(range(k, n_pts), key=lambda r: abs(mat[r][k]))
            if piv != k:
                mat[k], mat[piv] = mat[piv], mat[k]
                pivots[k], pivots[piv] = pivots[piv], pivots[k]
            diag = mat[k][k]
            if diag == zero:
                raise np.linalg.LinAlgError(
                    "Singular power-band collocation matrix."
                )
            row_k = mat[k]
            for i in range(k + 1, n_pts):
                row_i = mat[i]
                fac = row_i[k] / diag
                row_i[k] = fac
                for j in range(k + 1, n_pts):
                    row_i[j] -= fac * row_k[j]

        inv_hi = np.empty((n_pts, n_pts), dtype=float)
        inv_lo = np.empty((n_pts, n_pts), dtype=float)
        for col in range(n_pts):
            y = [one if pivots[i] == col else zero for i in range(n_pts)]
            for i in range(1, n_pts):
                acc = y[i]
                row_i = mat[i]
                for j in range(i):
                    acc -= row_i[j] * y[j]
                y[i] = acc
            for i in range(n_pts - 1, -1, -1):
                acc = y[i]
                row_i = mat[i]
                for j in range(i + 1, n_pts):
                    acc -= row_i[j] * y[j]
                y[i] = acc / row_i[i]
            for i in range(n_pts):
                inv_hi[i, col], inv_lo[i, col] = _decimal_to_dd(y[i])
    return inv_hi, inv_lo


def _eval_basis_dd(
    t_vals: np.ndarray,
    powers: Sequence[float] | np.ndarray,
    *,
    include_constant: bool,
    power_shift: float,
    prec: int = 45,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate unweighted basis functions ``f_i(t)`` as a double-double array."""
    t_arr = np.asarray(t_vals, dtype=float)
    n_basis = len(powers) + (1 if include_constant else 0)
    f_hi = np.empty((len(t_arr), n_basis), dtype=float)
    f_lo = np.empty((len(t_arr), n_basis), dtype=float)
    offset = 1 if include_constant else 0
    if include_constant:
        f_hi[:, 0] = 1.0
        f_lo[:, 0] = 0.0
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec = decimal.Decimal
        shifted = [dec(repr(float(b) - power_shift)) for b in powers]
        for i, tv in enumerate(t_arr):
            lt = dec(repr(float(tv))).ln()
            for j, b_dec in enumerate(shifted):
                f_hi[i, j + offset], f_lo[i, j + offset] = _decimal_to_dd(
                    (b_dec * lt).exp()
                )
    return f_hi, f_lo


def _eval_dyadic_fine_basis_dd(
    powers: Sequence[float] | np.ndarray,
    *,
    include_constant: bool,
    power_shift: float,
    n_fine_per_panel: int,
    n_fine_levels: int,
    prec: int = 45,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``f_i(t)`` on all dyadic fine panels using scaling recurrence.

    Evaluates ``exp(beta * log(u))`` on only ``2 * n_fine_per_panel`` reference
    nodes (for ``[0.5, 1]`` and ``[0, 0.5]``) and propagates inward by
    multiplying by ``2**(-beta)`` per dyadic shell in double-double arithmetic.
    """
    n_basis = len(powers) + (1 if include_constant else 0)
    gx, _ = leggauss(n_fine_per_panel)
    u_hi = 0.75 + 0.25 * gx
    u_lo = 0.25 + 0.25 * gx

    step_hi = np.empty(n_basis, dtype=float)
    step_lo = np.empty(n_basis, dtype=float)
    uh_hi = np.empty((n_fine_per_panel, n_basis), dtype=float)
    uh_lo = np.empty((n_fine_per_panel, n_basis), dtype=float)
    ul_hi = np.empty((n_fine_per_panel, n_basis), dtype=float)
    ul_lo = np.empty((n_fine_per_panel, n_basis), dtype=float)
    offset = 1 if include_constant else 0
    if include_constant:
        step_hi[0], step_lo[0] = 1.0, 0.0
        uh_hi[:, 0], uh_lo[:, 0] = 1.0, 0.0
        ul_hi[:, 0], ul_lo[:, 0] = 1.0, 0.0

    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec = decimal.Decimal
        ln2 = dec(2).ln()
        shifted = [dec(repr(float(b) - power_shift)) for b in powers]
        for j, b_dec in enumerate(shifted):
            step_hi[j + offset], step_lo[j + offset] = _decimal_to_dd(
                (-b_dec * ln2).exp()
            )
        for m in range(n_fine_per_panel):
            lh = dec(repr(float(u_hi[m]))).ln()
            ll = dec(repr(float(u_lo[m]))).ln()
            for j, b_dec in enumerate(shifted):
                uh_hi[m, j + offset], uh_lo[m, j + offset] = _decimal_to_dd(
                    (b_dec * lh).exp()
                )
                ul_hi[m, j + offset], ul_lo[m, j + offset] = _decimal_to_dd(
                    (b_dec * ll).exp()
                )

    n_panels = n_fine_levels + 1
    f_hi = np.empty((n_panels * n_fine_per_panel, n_basis), dtype=float)
    f_lo = np.empty((n_panels * n_fine_per_panel, n_basis), dtype=float)
    sc_hi = np.ones(n_basis, dtype=float)
    sc_lo = np.zeros(n_basis, dtype=float)

    for level in range(n_fine_levels):
        panel_idx = n_fine_levels - level
        sl = slice(
            panel_idx * n_fine_per_panel,
            (panel_idx + 1) * n_fine_per_panel,
        )
        f_hi[sl], f_lo[sl] = _dd_mul(
            uh_hi, uh_lo, sc_hi[None, :], sc_lo[None, :]
        )
        if level == n_fine_levels - 1:
            # sc is 2**(-(n_fine_levels - 1)); multiplying [0, 0.5] gives
            # the innermost tip panel [0, 2**(-n_fine_levels)].
            f_hi[:n_fine_per_panel], f_lo[:n_fine_per_panel] = _dd_mul(
                ul_hi, ul_lo, sc_hi[None, :], sc_lo[None, :]
            )
        sc_hi, sc_lo = _dd_mul(sc_hi, sc_lo, step_hi, step_lo)
        tiny = np.abs(sc_hi) < _DD_UNDERFLOW_GUARD
        if np.any(tiny):
            sc_hi[tiny] = 0.0
            sc_lo[tiny] = 0.0

    return f_hi, f_lo


# ---------------------------------------------------------------------------
# Gauss-Legendre rules and Lagrange interpolation
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _gauss_legendre_rule(
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached Gauss-Legendre nodes, weights, and inverse Vandermonde."""
    x, w = leggauss(n)
    vander = legvander(x, n - 1)
    return x, w, np.linalg.inv(vander)


def _legendre_interp_matrix(n: int, t: np.ndarray) -> np.ndarray:
    """Lagrange interpolation matrix from ``n`` Gauss-Legendre nodes to ``t``."""
    _, _, inv_v = _gauss_legendre_rule(n)
    return legvander(np.asarray(t, dtype=float), n - 1) @ inv_v


def _gauss_unit_interval(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Legendre nodes and weights mapped to ``[0, 1]``."""
    x, w, _ = _gauss_legendre_rule(n)
    return 0.5 * (x + 1.0), 0.5 * w
