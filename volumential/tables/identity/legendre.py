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

from functools import lru_cache

import numpy as np


__all__ = [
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


@lru_cache(maxsize=256)
def _gauss_rule_cached(m: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(m)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def gauss_rule(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``m``-point Gauss-Legendre rule on ``[-1, 1]`` (read-only)."""
    if m < 1:
        raise ValueError(f"a Gauss rule needs at least one node, got {m}")
    return _gauss_rule_cached(int(m))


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
