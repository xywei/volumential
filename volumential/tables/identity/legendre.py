# SPDX-License-Identifier: MIT
"""One-dimensional Legendre tools shared by the identity table builder.

Everything here is about the reference interval ``[-1, 1]``:

* Legendre polynomials ``P_b`` by the three-term recurrence, at real or
  complex points;
* the homogeneous-growth size ``max(1, |P_{n-1}(z)|)`` that the route
  planner uses to decide whether a recurrence is stable;
* the Bernstein ellipse parameter ``rho(z) = |z + sqrt(z^2 - 1)|`` and the
  Gauss-Legendre node count that resolves a function analytic inside that
  ellipse (Trefethen, *Is Gauss quadrature better than Clenshaw-Curtis?*,
  SIAM Review 50, 2008);
* the change of basis from Legendre coefficients to the Lagrange cardinal
  functions of a node set, and its max-norm amplification.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


__all__ = [
    "accurate_gauss_rule",
    "bernstein_rho",
    "cardinal_change_of_basis",
    "change_of_basis_amplification",
    "gauss_node_count",
    "gauss_rule",
    "legendre_growth",
    "legendre_values",
]


def legendre_values(x: np.ndarray | float, n: int) -> np.ndarray:
    """Return ``P_b(x)`` for ``b < n`` as an array of shape ``(n, *x.shape)``.

    :arg x: real or complex evaluation points.
    :arg n: number of polynomials (degrees ``0`` to ``n - 1``).
    """
    x_arr = np.asarray(x)
    out = np.empty((n, *x_arr.shape), dtype=np.result_type(x_arr, np.float64))
    if n == 0:
        return out
    out[0] = 1.0
    if n > 1:
        out[1] = x_arr
    for b in range(1, n - 1):
        out[b + 1] = ((2 * b + 1) * x_arr * out[b] - b * out[b - 1]) / (b + 1)
    return out


def legendre_growth(z: np.ndarray | complex, n: int) -> np.ndarray:
    """Return ``max(1, |P_{n-1}(z)|)``, the homogeneous growth at degree ``n - 1``.

    On ``[-1, 1]`` this is 1; off the interval it is the size of the dominant
    solution of the Legendre recurrence, which is what a forward recurrence
    run at ``z`` amplifies its rounding errors by.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    if n <= 1:
        return np.ones(z_arr.shape)
    p_prev = np.ones_like(z_arr)
    p_cur = z_arr.copy()
    for b in range(1, n - 1):
        p_prev, p_cur = p_cur, ((2 * b + 1) * z_arr * p_cur - b * p_prev) / (b + 1)
    return np.maximum(1.0, np.abs(p_cur))


def bernstein_rho(z: np.ndarray | complex) -> np.ndarray:
    """Return the Bernstein ellipse parameter ``rho(z) >= 1`` of the point *z*.

    ``rho(z) = |z + sqrt(z^2 - 1)|`` on the branch with modulus at least one;
    it is 1 exactly on ``[-1, 1]``.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    w = np.abs(z_arr + np.sqrt(z_arr * z_arr - 1.0))
    with np.errstate(divide="ignore"):
        return np.maximum(w, 1.0 / np.maximum(w, 1e-300))


def gauss_node_count(
    z: np.ndarray | complex, n: int, tolerance: float
) -> np.ndarray:
    """Gauss-Legendre node count for a degree ``n - 1`` polynomial times ``f``.

    ``f`` is analytic inside the Bernstein ellipse through *z* (its nearest
    singularity).  The count is ``ceil((ln(1/tol) / ln rho + n) / 2) + 1``,
    from the geometric convergence rate ``rho^(-2m)`` of an ``m``-point rule;
    it is ``inf`` where ``rho(z) = 1`` (a singularity on the interval).

    :returns: a float array (so that ``inf`` can be represented).
    """
    log_rho = np.log(bernstein_rho(z))
    with np.errstate(divide="ignore", invalid="ignore"):
        # -ln(tol), not ln(1/tol): 1/tol overflows for a subnormal tolerance
        m = np.ceil((-np.log(tolerance) / log_rho + n) / 2.0) + 1.0
    return np.where(log_rho > 1e-15, m, np.inf)


#: Largest node count whose Gauss-Legendre rule is NumPy's ``leggauss``.
#: Every table supported up to order 16 uses only such counts, so their
#: values do not depend on the generator above it.  Measured against
#: 40-digit rules, ``leggauss``'s nodes are within half a unit in the last
#: place at every count from 8 to 8192, but its weights lose relative
#: accuracy as the count grows: about ``1.4e-11`` at 128 nodes, ``1.1e-10``
#: at 512, ``6e-8`` at 2048, at the nodes next to the ends of the interval.
LEGGAUSS_MAX_NODES = 512


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a + b`` as an unevaluated sum ``s + e`` (Knuth's error-free sum)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _quick_two_sum(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``a + b`` as ``s + e`` where ``|a| >= |b|`` (Dekker's fast sum)."""
    s = a + b
    return s, b - (s - a)


def _split(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dekker's split of *a* into two halves of 26 significant bits."""
    c = 134217729.0 * a  # 2^27 + 1
    hi = c - (c - a)
    return hi, a - hi


def _two_prod(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a * b`` as an unevaluated sum ``p + e`` (Dekker's error-free product)."""
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _dd_mul(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Product of two double-double numbers."""
    p, e = _two_prod(ah, bh)
    return _quick_two_sum(p, e + (ah * bl + al * bh))


def _dd_scale(
    ah: np.ndarray, al: np.ndarray, b: float
) -> tuple[np.ndarray, np.ndarray]:
    """Product of a double-double number and a double."""
    p, e = _two_prod(ah, np.asarray(b, dtype=np.float64))
    return _quick_two_sum(p, e + al * b)


def _dd_add(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sum of two double-double numbers."""
    s, e = _two_sum(ah, bh)
    t, f = _two_sum(al, bl)
    s, e = _quick_two_sum(s, e + t)
    return _quick_two_sum(s, e + f)


def _dd_divide(
    ah: np.ndarray, al: np.ndarray, b: float
) -> tuple[np.ndarray, np.ndarray]:
    """Quotient of a double-double number by a double."""
    q1 = ah / b
    p, e = _two_prod(q1, np.asarray(b, dtype=np.float64))
    s, f = _two_sum(ah, -p)
    q2 = ((s - e) + f + al) / b
    return _quick_two_sum(q1, q2)


def _legendre_dd(
    xh: np.ndarray, xl: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``P_m`` and ``P_m'`` at the double-double points ``xh + xl``.

    The three-term recurrence carried out in double-double arithmetic, then
    ``P_m' = m (x P_m - P_{m-1}) / (x^2 - 1)`` with ``x^2 - 1`` formed as
    ``(x - 1)(x + 1)``; *xh* must avoid ``+-1``.
    """
    zero = np.zeros_like(xh)
    p0h, p0l = np.ones_like(xh), zero
    p1h, p1l = xh.copy(), xl.copy()
    for k in range(1, m):
        th, tl = _dd_scale(*_dd_mul(xh, xl, p1h, p1l), 2 * k + 1)
        sh, sl = _dd_scale(p0h, p0l, -k)
        nh, nl = _dd_divide(*_dd_add(th, tl, sh, sl), k + 1)
        p0h, p0l, p1h, p1l = p1h, p1l, nh, nl
    # x P_m - P_{m-1}, over (x - 1)(x + 1)
    th, tl = _dd_add(*_dd_mul(xh, xl, p1h, p1l), -p0h, -p0l)
    am, al_ = _dd_add(xh, xl, -np.ones_like(xh), zero)
    bp, bl = _dd_add(xh, xl, np.ones_like(xh), zero)
    dh, dl = _dd_mul(am, al_, bp, bl)
    nh, nl = _dd_scale(th, tl, m)
    dp = (nh + nl) / (dh + dl)
    # a second correction of the quotient, in double-double
    rh, rl = _dd_add(nh, nl, *_dd_mul(-dh, -dl, dp, np.zeros_like(dp)))
    dp = dp + (rh + rl) / (dh + dl)
    return p1h, p1l, dp, dh + dl


def _gauss_rule_double_double(m: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``m``-point Gauss-Legendre rule, nodes and weights to full accuracy.

    Initial nodes by Tricomi's asymptotic formula, three Newton steps on the
    three-term recurrence in double, then one with ``P_m`` evaluated by the
    recurrence in double-double arithmetic, which leaves the nodes as
    double-double numbers; the weights ``2 / ((1 - x^2) P_m'(x)^2)`` at those
    nodes, with ``1 - x^2`` and ``P_m'`` from the double-double recurrence
    and the final quotient in double, within a few units in the last place.
    The rule is built
    on the nodes in ``(0, 1)`` and mirrored, with the node ``0`` exactly for
    odd ``m``.  The work is ``O(m^2)``.
    """
    half = m // 2
    k = np.arange(1, half + 1, dtype=np.float64)
    theta = np.pi * (4.0 * k - 1.0) / (4.0 * m + 2.0)
    xh = (1.0 - (1.0 - 1.0 / m) / (8.0 * m * m)) * np.cos(theta)
    for _ in range(3):
        # Newton in double first: from Tricomi's guess to a unit roundoff
        p0, p1 = np.ones_like(xh), xh.copy()
        for j in range(1, m):
            p0, p1 = p1, ((2 * j + 1) * xh * p1 - j * p0) / (j + 1)
        xh = xh - p1 * (xh * xh - 1.0) / (m * (xh * p1 - p0))
    xl = np.zeros_like(xh)
    ph, pl, dp, _ = _legendre_dd(xh, xl, m)
    xh, xl = _dd_add(xh, xl, -((ph + pl) / dp), np.zeros_like(xh))
    _, _, dp, x2m1 = _legendre_dd(xh, xl, m)
    weights = 2.0 / (-x2m1 * dp * dp)
    nodes = xh + xl
    if m % 2:
        zero = np.zeros(1)
        _, _, dp0, x2m10 = _legendre_dd(zero, zero, m)
        w0 = 2.0 / (-x2m10 * dp0 * dp0)
        nodes = np.concatenate([-nodes, zero, nodes[::-1]])
        weights = np.concatenate([weights, w0, weights[::-1]])
    else:
        nodes = np.concatenate([-nodes, nodes[::-1]])
        weights = np.concatenate([weights, weights[::-1]])
    return nodes, weights


@lru_cache(maxsize=256)
def _gauss_rule_cached(m: int) -> tuple[np.ndarray, np.ndarray]:
    if m <= LEGGAUSS_MAX_NODES:
        nodes, weights = np.polynomial.legendre.leggauss(m)
    else:
        nodes, weights = _gauss_rule_double_double(m)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def gauss_rule(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``m``-point Gauss-Legendre rule on ``[-1, 1]`` (read-only).

    Up to :data:`LEGGAUSS_MAX_NODES` nodes the rule is NumPy's ``leggauss``;
    above it, nodes and weights are computed by Newton's method on the
    Legendre recurrence in double-double arithmetic, to within a few units
    in the last place, at a cost of ``O(m^2)`` once per count (rules are
    cached).  Nodes are in increasing order.
    """
    if m < 1:
        raise ValueError(f"a Gauss rule needs at least one node, got {m}")
    return _gauss_rule_cached(int(m))


@lru_cache(maxsize=1024)
def accurate_gauss_rule(m: int) -> tuple[np.ndarray, np.ndarray]:
    """The rule of :func:`gauss_rule` with weights accurate to rounding.

    For integrands that are large next to an end of the interval, where the
    weights of NumPy's ``leggauss`` lose up to ten digits (see
    :data:`LEGGAUSS_MAX_NODES`).  Newton's method for the distance ``t = 1 - x``
    from the end, which keeps its relative accuracy there, with ``P_m`` summed
    from its differences (Reinsch's form of the recurrence)::

        (j + 1) (P_{j+1} - P_j) = j (P_j - P_{j-1}) - (2 j + 1) t P_j

    It starts from Tricomi's asymptotic formula.  Measured against the
    double-double rule, the weights' relative error is below 1e-14 at every
    count up to 512, at the cost of ``leggauss``.
    """
    if m < 1:
        raise ValueError(f"a Gauss rule needs at least one node, got {m}")
    half = m // 2
    k = np.arange(1, m - half + 1, dtype=np.float64)
    shift = (1.0 - 1.0 / m) / (8.0 * m * m)
    t = shift + (1.0 - shift) * 2.0 * np.sin(
        0.5 * np.pi * (4.0 * k - 1.0) / (4.0 * m + 2.0)) ** 2
    slope = np.ones_like(t)
    for step in range(4):
        difference = -t
        value = 1.0 - t
        for j in range(1, m):
            difference = (j * difference - (2 * j + 1) * t * value) / (j + 1)
            value = value + difference
        slope = m * (t * value - difference) / (t * (2.0 - t))
        if step < 3:
            t = t + value / slope
    weights = 2.0 / (t * (2.0 - t) * slope * slope)
    nodes = 1.0 - t
    if m % 2:
        nodes[-1] = 0.0
    nodes = np.concatenate([-nodes, nodes[:half][::-1]])
    weights = np.concatenate([weights, weights[:half][::-1]])
    # exact for a constant
    weights *= 2.0 / math.fsum(weights)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def cardinal_change_of_basis(nodes: np.ndarray) -> np.ndarray:
    """Legendre coefficients of the Lagrange cardinal functions of *nodes*.

    :arg nodes: ``q`` distinct points of ``[-1, 1]``.
    :returns: ``c`` of shape ``(q, q)`` with ``l_j = sum_k c[j, k] P_k``, where
        ``l_j`` is the cardinal function of node ``j``.  It is the transposed
        inverse of the Legendre Vandermonde matrix ``V[i, k] = P_k(x_i)``,
        whose columns are orthogonal in the Gauss weights for Gauss nodes, so
        the solve is well conditioned.
    """
    x = np.asarray(nodes, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("nodes must be a nonempty one-dimensional array")
    vandermonde = legendre_values(x, x.size).T
    # l_j(x_i) = sum_k c[j, k] V[i, k] = delta_ij, that is c V^T = I
    return np.linalg.solve(vandermonde.T, np.eye(x.size))


def change_of_basis_amplification(c: np.ndarray) -> float:
    """Max-norm amplification ``max_j sum_k |c[j, k]|`` of a change of basis."""
    return float(np.max(np.sum(np.abs(np.asarray(c)), axis=1)))
