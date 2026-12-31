# SPDX-License-Identifier: MIT
"""2D line moments and row evaluation for the kernel-family table builder."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.tables.identity import routes
from volumential.tables.identity.family_compiled import (
    backward_recurrence,
    compiled,
    weighted_legendre,
)
from volumential.tables.identity.family_terms import Kernel, line_terms
from volumential.tables.identity.region import AxisAlignedBox


__all__ = [
    "center_potential", "euler_rows", "evaluate_rows",
    "line_moments", "polynomial_rows",
]

_LINES_PER_CALL = 64
_LINE_FUNCTIONS = {
    (0, 0, 1): 0, (1, 0, 1): 0, (0, 2, 1): 0, (0, 0, 0): 0, (1, 0, 0): 0,
    (1, -2, 0): 0, (0, -2, 0): 1, (1, -4, 0): 2, (0, -4, 0): 3,
}


def _line_weights(kernel: Kernel, normal: int, height: np.ndarray) -> np.ndarray:
    out, names = np.zeros((len(_LINE_FUNCTIONS), height.size)), list(_LINE_FUNCTIONS)
    for key, terms in line_terms(kernel, 1 - normal).items():
        wf = _LINE_FUNCTIONS.get(key)
        for powers, half, c in terms:
            tot = powers[normal] + 2 * half
            if wf is None or tot < wf:
                raise NotImplementedError(
                    f"no line moments for l^{key[0]} r^{key[1]} (log r)^{key[2]} "
                    f"h^{tot}")
            out[names.index(key)] += (c * (np.sign(height) if tot % 2 else 1.0)
                                      * np.abs(height) ** (tot - wf))
    return out


def line_moments(
    kernel: Kernel, normal: int, height: np.ndarray, eta: np.ndarray, n: int
) -> np.ndarray:
    """Moments ``(n, N)`` along ``[-1, 1]`` for lines normal to *normal*."""
    weights, (miller, rho_forward) = (
        _line_weights(kernel, normal, height), backward_recurrence(n + 1))
    depth, out = miller.shape[0] - n - 1, np.zeros((n, height.size))
    live = np.flatnonzero((height != 0.0) | (np.abs(eta) > 1.0))
    for start in range(0, live.size, _LINES_PER_CALL):
        some = live[start:start + _LINES_PER_CALL]
        moments = np.empty((n, some.size))
        compiled("planar_lines")(
            height=np.abs(height[some]), eta=eta[some], miller=miller, D=depth,
            combine=np.ascontiguousarray(weights[:, some]), out=moments,
            rho_forward=rho_forward, Qx=np.empty((n + depth + 3, some.size)),
            Qy=np.empty((n + depth + 3, some.size)))
        out[:, some] = moments
    return out


def polynomial_rows(
    kernel: Kernel, xi: np.ndarray, nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Integrals ``(n, n, T)`` over ``[-1, 1]^2`` of a polynomial member."""
    offsets = [nodes[:, None] - xi[None, :, axis] for axis in range(2)]
    moments = [[weights @ offset**i for i in range(kernel.degree + 1)]
               for offset in offsets]
    out = np.zeros((weights.shape[0], weights.shape[0], xi.shape[0]))
    for (beta, p, _m), c in kernel.terms:
        half, odd = divmod(p, 2)
        if odd or half < 0:
            raise NotImplementedError(f"r^{p} is not a polynomial")
        for i in range(half + 1):
            out += c * math.comb(half, i) * np.einsum(
                "at,bt->abt", moments[0][beta[0] + 2 * i],
                moments[1][beta[1] + 2 * (half - i)])
    return out


def euler_rows(
    kernel: Kernel, xi: np.ndarray, edges: np.ndarray,
    basis: np.ndarray | None = None,
) -> np.ndarray:
    """Rows ``(T, n, n)`` from edge moments ``(2, 2, n, T)``."""
    n, log_part = edges.shape[2], kernel.log_part
    source = np.zeros((n, n, xi.shape[0]))
    if log_part is not None:
        source += polynomial_rows(
            log_part, xi, *weighted_legendre(n, n // 2 + 1 + log_part.degree))
    rows = np.empty((xi.shape[0], n, n))
    per_call = max(16, 32768 // n**2)
    for start in range(0, xi.shape[0], per_call):
        part = slice(start, start + per_call)
        compiled("euler_area_rows")(
            xi=np.ascontiguousarray(xi[part].T),
            edges=np.ascontiguousarray(edges[..., part]),
            source=np.ascontiguousarray(source[..., part]),
            rows=rows[part], base=float(2 + kernel.degree))
    return rows if basis is None else routes._to_cardinal(rows, (1, 2), basis)


@lru_cache(maxsize=256)
def center_potential(kernel: Kernel) -> float:
    """Integral over ``[-1, 1]^2`` at its centre."""
    sides, center = np.array([1.0, -1.0]), np.zeros(2)
    edges = np.stack([line_moments(kernel, normal, sides, center, 1)
                      for normal in range(2)]).reshape(2, 1, 2, 1)
    return float(euler_rows(
        kernel, np.zeros((1, 2)), edges.swapaxes(1, 2))[0, 0, 0])


def evaluate_rows(
    channel: Any, xi: np.ndarray, setup: routes.RouteSetup,
    plan: routes.RoutePlan, on_rows: Callable[[np.ndarray, np.ndarray], None],
) -> dict[str, float | int]:
    """Evaluate 2D family rows of *xi* via the unified route evaluator."""
    return routes._evaluate_rows_nd(
        2, xi, setup, plan, channel, AxisAlignedBox(2.0, dim=2), on_rows, 1024)
