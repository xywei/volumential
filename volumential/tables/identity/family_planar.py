# SPDX-License-Identifier: MIT
r"""Lines and rows of the 2D members of a kernel family.

Every line has closed forms (:func:`line_moments`).  A member with a logarithm
adds one term to the Euler identity of its degree ``g``, the moments ``s`` of
the polynomial that the logarithm multiplies:

.. math::

    (2 + g + |\alpha|) L_\alpha = \mathrm{Bd}_\alpha - s_\alpha
      - \sum_k \bigl(S^{(k)}_{\alpha - e_k} - \xi_k S^{(k)}_\alpha\bigr),

with the boundary term and the running sums of
:mod:`~volumential.tables.identity.log_channel`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.tables.identity import planar_routes, routes
from volumential.tables.identity.family_compiled import (
    backward_recurrence,
    compiled,
    weighted_legendre,
)
from volumential.tables.identity.family_terms import Kernel, line_terms
from volumential.tables.identity.legendre import accurate_gauss_rule


__all__ = [
    "center_potential",
    "euler_rows",
    "evaluate_rows",
    "line_moments",
    "polynomial_rows",
]

#: Lines per call of the kernel ``planar_lines``.
_LINES_PER_CALL = 64
#: Lines held at once.
_LINES_PER_CHUNK = 20_000
#: Kernel values of the tensor route held at once.
_POINTS_PER_CHUNK = 1_000_000

#: The functions ``(eps, p, m)`` of the kernel ``planar_lines``, ``l^eps r^p (log
#: r)^m`` times the given power of the distance ``h`` from the line.
_LINE_FUNCTIONS = {
    (0, 0, 1): 0, (1, 0, 1): 0, (0, 2, 1): 0, (0, 0, 0): 0, (1, 0, 0): 0,
    (1, -2, 0): 0, (0, -2, 0): 1, (1, -4, 0): 2, (0, -4, 0): 3}


# {{{ lines


def _line_weights(kernel: Kernel, normal: int, height: np.ndarray) -> np.ndarray:
    """The weight of each function of a line in the member, by function and line."""
    out = np.zeros((len(_LINE_FUNCTIONS), height.size))
    names = list(_LINE_FUNCTIONS)
    for key, terms in line_terms(kernel, 1 - normal).items():
        with_function = _LINE_FUNCTIONS.get(key)
        for powers, half, c in terms:
            total = powers[normal] + 2 * half
            if with_function is None or total < with_function:
                raise NotImplementedError(
                    f"no line moments for l^{key[0]} r^{key[1]} (log r)^{key[2]} "
                    f"h^{total}")
            sign = np.sign(height) if total % 2 else 1.0
            out[names.index(key)] += (
                c * sign * np.abs(height) ** (total - with_function))
    return out


def line_moments(
    kernel: Kernel, normal: int, height: np.ndarray, eta: np.ndarray, n: int
) -> np.ndarray:
    """Moments ``(n, N)`` along ``[-1, 1]`` of lines normal to the axis *normal*.

    :arg height: the line's coordinate minus the target's, across it.
    :arg eta: the target's coordinate along the line.
    :returns: zeros for a target on the segment.
    """
    return _weighted_lines(_line_weights(kernel, normal, height), height, eta, n)


def _weighted_lines(
    weights: np.ndarray, height: np.ndarray, eta: np.ndarray, n: int
) -> np.ndarray:
    """Moments ``(n, N)`` along ``[-1, 1]`` of lines that need not be parallel.

    :arg weights: those of :func:`_line_weights`.
    :arg height: the line's coordinate minus the target's, across it.
    :arg eta: the target's coordinate along the line.
    :returns: zeros for a target on the segment: the line then has no weight
        in the Euler identity, and Gauss quadrature never meets it.
    """
    miller, rho_forward = backward_recurrence(n + 1)
    depth = miller.shape[0] - n - 1
    out = np.zeros((n, height.size))
    live = np.flatnonzero((height != 0.0) | (np.abs(eta) > 1.0))
    for start in range(0, live.size, _LINES_PER_CALL):
        part = slice(start, start + _LINES_PER_CALL)
        some = live[part]
        moments = np.empty((n, some.size))
        compiled("planar_lines")(
            height=np.abs(height[some]), eta=eta[some], miller=miller, D=depth,
            combine=np.ascontiguousarray(weights[:, some]), out=moments,
            rho_forward=rho_forward,
            Qx=np.empty((n + depth + 3, some.size)),
            Qy=np.empty((n + depth + 3, some.size)))
        out[:, some] = moments
    return out


# }}}


# {{{ polynomials


def polynomial_rows(
    kernel: Kernel, xi: np.ndarray, nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Integrals ``(n, n, T)`` over the square of a polynomial member.

    :arg nodes: Gauss nodes, exact for the degrees met.
    :arg weights: their weights times ``n`` functions, by function and node.
    """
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


# }}}


# {{{ rows


def euler_rows(
    kernel: Kernel, xi: np.ndarray, edges: np.ndarray, basis: np.ndarray
) -> np.ndarray:
    """Rows ``(T, n, n)`` in *basis* from the edge moments ``(2, 2, n, T)``."""
    n = basis.shape[0]
    log_part = kernel.log_part
    source = np.zeros((n, n, xi.shape[0]))
    if log_part is not None:
        source += polynomial_rows(log_part, xi, *weighted_legendre(
            n, n // 2 + 1 + log_part.degree))
    rows = np.empty((xi.shape[0], n, n))
    per_call = max(16, 32768 // n**2)
    for start in range(0, xi.shape[0], per_call):
        part = slice(start, start + per_call)
        compiled("euler_area_rows")(
            xi=np.ascontiguousarray(xi[part].T),
            edges=np.ascontiguousarray(edges[..., part]),
            source=np.ascontiguousarray(source[..., part]), basis=basis,
            rows=rows[part], base=float(2 + kernel.degree))
    return rows


@lru_cache(maxsize=256)
def center_potential(kernel: Kernel) -> float:
    """The integral over the reference square at its centre."""
    sides, center = np.array([1.0, -1.0]), np.zeros(2)
    edges = np.stack([line_moments(kernel, normal, sides, center, 1)
                      for normal in range(2)]).reshape(2, 1, 2, 1)
    return float(euler_rows(
        kernel, np.zeros((1, 2)), edges.swapaxes(1, 2), np.eye(1))[0, 0, 0])


def _rows_identity(
    kernel: Kernel, xi: np.ndarray, setup: routes.RouteSetup, counters: Any
) -> np.ndarray:
    """Rows ``(T, n, n)`` by the Euler identity from the four edges."""
    n, count = setup.q_order, xi.shape[0]
    # the edges at 1 and -1 of the first axis, then of the second
    height = np.concatenate([1.0 - xi[:, 0], -1.0 - xi[:, 0],
                             1.0 - xi[:, 1], -1.0 - xi[:, 1]])
    eta = np.concatenate([xi[:, 1], xi[:, 1], xi[:, 0], xi[:, 0]])
    counters.faces_skipped += int(np.count_nonzero(height == 0.0))
    weights = np.concatenate(
        [_line_weights(kernel, normal, height[2 * normal * count:][:2 * count])
         for normal in range(2)], axis=1)
    edges = _weighted_lines(weights, height, eta, n).reshape(n, 2, 2, count)
    edges = np.moveaxis(edges, 0, 2)
    return euler_rows(kernel, xi, edges, setup.change_of_basis)


def _rows_strip(
    kernel: Kernel, xi: np.ndarray, normal: int, m: int,
    setup: routes.RouteSetup, counters: Any,
) -> np.ndarray:
    """Rows ``(T, n, n)`` from *m* Gauss lines across the axis *normal*."""
    n, count = setup.q_order, xi.shape[0]
    nodes, _ = weighted_legendre(1, m)
    height = (nodes[:, None] - xi[None, :, normal]).ravel()
    lines = line_moments(kernel, normal, height, np.tile(xi[:, 1 - normal], m), n)
    counters.max_row_nodes = max(counters.max_row_nodes, m)
    rows = np.empty((count, n, n))
    compiled("strip_rows")(
        weights=routes._cardinal_weights(setup, m, accurate_gauss_rule),
        lines=lines.reshape(n, m, count), basis=setup.change_of_basis, rows=rows)
    return np.moveaxis(rows, 1, 1 + normal)


def evaluate_rows(
    channel: Any, xi: np.ndarray, setup: routes.RouteSetup,
    plan: routes.RoutePlan,
    on_rows: Callable[[np.ndarray, np.ndarray], None],
) -> dict[str, float | int]:
    """Evaluate the rows of *xi* by their planned routes, in chunks.

    :arg channel: a :class:`~volumential.tables.identity.family.PlanarFamilyChannel`.
    """
    counters = routes._Counters()
    kernel: Kernel = channel.member
    for route in (planar_routes._V, planar_routes._S0, planar_routes._S1,
                  planar_routes._T):
        rows = np.flatnonzero(plan.route == route)
        used = {planar_routes._V: [], planar_routes._T: [0, 1]}.get(
            route, [route - 1])
        keys = np.zeros((rows.size, 2), dtype=np.int64)
        keys[:, used] = plan.node_counts[rows][:, used]
        for key in np.unique(keys, axis=0):
            sel = rows[np.all(keys == key, axis=1)]
            counts = (int(key[0]), int(key[1]))
            per_chunk = max(1, {
                planar_routes._V: _LINES_PER_CHUNK // 4,
                planar_routes._T: _POINTS_PER_CHUNK // max(1, math.prod(counts)),
            }.get(route, _LINES_PER_CHUNK // max(1, sum(counts))))
            for start in range(0, sel.size, per_chunk):
                ii = sel[start:start + per_chunk]
                if route == planar_routes._V:
                    values = _rows_identity(kernel, xi[ii], setup, counters)
                elif route == planar_routes._T:
                    values = np.moveaxis(planar_routes._rows_tensor(
                        xi[ii], counts, setup, channel, counters,
                        accurate_gauss_rule), 2, 0)
                else:
                    normal = route - 1
                    values = _rows_strip(kernel, xi[ii], normal, counts[normal],
                                         setup, counters)
                on_rows(ii, values.reshape(ii.size, -1))
    return routes._build_eval_stats(plan.route, counters)


# }}}
