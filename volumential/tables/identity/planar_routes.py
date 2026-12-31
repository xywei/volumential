# SPDX-License-Identifier: MIT
"""Route planning and row evaluation for the identity table builder in 2D.

The 2D counterpart of :mod:`volumential.tables.identity.routes`, with the same
route names, setup, plan and error type.  A *row* is every source mode's
integral at one target: ``q^2`` numbers.  Each row is computed by one of three
routes, chosen per row:

``V`` (identity)
    The four edge moments in closed form, the volume moments by the Euler
    identity of :mod:`volumential.tables.identity.log_channel`, then the change
    of basis from Legendre coefficients to the cardinal functions in both
    axes.  Admissible where the homogeneous growth of the Legendre recurrence
    at the target, ``g_V = prod_k max(1, |P_{q-1}(xi_k)|)``, is at most the
    threshold ``tau``.
``S_k`` (strip along axis ``k``)
    Gauss-Legendre in axis ``k``; at each node the closed-form moments of the
    segment in the other axis, then the cardinal functions in axis ``k``
    directly and the change of basis in the other.
``T`` (tensor)
    Tensor Gauss-Legendre in both axes with the cardinal functions evaluated
    directly; for targets far from the box.

There are no faces to plan in 2D: every edge has a closed form, so route
``S2`` never occurs.  A Gauss axis needs ``m_k`` nodes, from the Bernstein
ellipse through the integrand's nearest complex singularity; ``S_k`` is
admissible when ``m_k`` is at most the row node cap and ``T`` when both are.
Among the admissible routes the one with the least counted cost is taken.
As in 3D the cap is a budget: a row with no admissible route within it is
planned again with up to the setup's row node limit, and a row with none
even then is refused with
:class:`~volumential.tables.identity.routes.IdentityRouteError`.

The threshold is ``tau = min(cap, max(1, eps / (u A^2 kappa)))``, as in 3D
with the amplification ``A`` of the change of basis squared for the two axes
and ``kappa`` the ratio of the square's centre potential to the largest entry
of the central row.

A gradient table uses the plan of the potential: on ``V`` rows the
Legendre derivative of the channel (one integration by parts, from the same
edge and volume moments), on ``S_k`` rows the closed-form target derivatives
of the segment moments, on ``T`` rows Gauss quadrature of the derivative
kernel.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import numpy as np

from volumential.tables.identity.legendre import (
    gauss_node_count,
    gauss_rule,
    legendre_growth,
)
from volumential.tables.identity.log_channel import PlanarChannel
from volumential.tables.identity.region import SourceRegion
from volumential.tables.identity.routes import (
    _FAR_CORNER,
    _RAISE_HINT,
    _UNIT_ROUNDOFF,
    _W_ELEM,
    ROUTE_NAMES,
    GaussRule,
    IdentityBuildConfig,
    IdentityRouteError,
    RoutePlan,
    RouteSetup,
    _build_eval_stats,
    _cardinal_weights,
    _Counters,
    _edge_cost,
    _node_tolerance,
    _polynomial_plan,
    _polynomial_route_setup,
    _provisional_route_setup,
    _resolve_nodes_and_basis,
    _to_cardinal,
)


__all__ = [
    "evaluate_planar_rows",
    "make_planar_route_setup",
    "mode_integrals",
    "plan_planar_routes",
]

#: Route codes of the 2D routes, indices into :data:`ROUTE_NAMES`.
_V, _S0, _S1, _T = 0, 1, 2, 4


def mode_integrals(change_of_basis: np.ndarray) -> np.ndarray:
    """Integrals ``M[i0, i1]`` of the 2D cardinal modes over ``[-1, 1]^2``.

    ``int l_j = 2 c[j, 0]`` for ``l_j = sum_k c[j, k] P_k``; the 2D mode is the
    product of two.  For Gauss-Legendre nodes these are the products of the
    Gauss weights.

    :returns: an array of shape ``(q, q)``.
    """
    w = 2.0 * np.asarray(change_of_basis)[:, 0]
    return np.multiply.outer(w, w)


def _require_square(region: SourceRegion) -> None:
    if region.dim != 2:
        raise ValueError(f"the 2D routes need a 2D region, got dim={region.dim}")


# {{{ geometry of the decisions


def _strip_node_counts(xi: np.ndarray, n: int, tol: float) -> np.ndarray:
    """``m_k`` per row: ``z_k = |xi_k| + i D_k``, ``D_k`` the other axis' gap."""
    d = np.maximum(0.0, np.abs(xi) - 1.0)
    out = np.empty(xi.shape)
    for k in range(2):
        out[:, k] = gauss_node_count(np.abs(xi[:, k]) + 1j * d[:, 1 - k], n, tol)
    return out


def _cost_identity(n: int) -> float:
    # four edges, the volume recurrence and two changes of basis
    return 4 * _edge_cost(n + 1, n, False) + 14 * n * n + 4 * n**3


def _cost_strip(n: int, m: np.ndarray) -> np.ndarray:
    return m * _edge_cost(n + 1, n, False) + 2 * m * n * n + 2 * n**3


def _cost_tensor(n: int, m0: np.ndarray, m1: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return m0 * m1 * (_W_ELEM + 6) + 2 * m0 * m1 * n + 2 * m0 * n * n


# }}}


# {{{ setup and plan


def _value_channel(channel: PlanarChannel) -> PlanarChannel:
    """The potential channel whose moments, or threshold, *channel* takes."""
    potential = getattr(channel, "threshold_channel", None)
    if potential is not None:
        return potential
    if channel.target_derivative is None:
        return channel
    return cast("PlanarChannel",
                replace(cast("Any", channel), target_derivative=None))


def make_planar_route_setup(
    q_order: int,
    channel: PlanarChannel,
    region: SourceRegion,
    config: IdentityBuildConfig,
    nodes: np.ndarray | None = None,
) -> RouteSetup:
    """Per-order setup of the 2D routes: change of basis, scale, threshold.

    The threshold comes from the potential (also for a gradient channel,
    whose rows use the potential's moments): ``kappa`` is the potential of
    the unit-density square at its centre over the largest entry of the row
    at the node nearest the centre, both in the reference frame.  For a
    kernel that grows with the distance (positive degree, such as
    ``r^2 log r``) the largest entries lie at the far end of the 2:1
    neighbourhood instead, and the row at the far corner of a coarser
    neighbour across a corner of the square, ``(5, 5)`` in the reference
    frame, taken by tensor Gauss quadrature, joins the central one.  The
    table scale is the largest entry of those rows of *channel*'s own table
    for the unit box (``b = 1``), with its log term (if any); for a
    gradient, which vanishes at the centre, the largest entry of the rows at
    every node of the box and at its corners and edge midpoints (at
    ``q = 1`` the centre is the only node), and at the same far corner where
    the potential grows with the distance.

    :arg nodes: the cardinal nodes in the reference frame; the Gauss-Legendre
        nodes of order *q_order* by default.
    """
    _require_square(region)
    n, pts, c, amp = _resolve_nodes_and_basis(q_order, nodes)
    value = _value_channel(channel)
    provisional = replace(
        _provisional_route_setup(n, pts, c, amp, channel.center_potential, config),
        quadrature_tolerance=_node_tolerance(value, config))
    if hasattr(channel, "exact_degree"):
        return _polynomial_route_setup(provisional, channel, _rows_tensor)
    mid = int(np.argmin(np.abs(pts)))
    center_target = pts[[mid, mid]][None, :]
    value_row = _rows_identity(
        center_target, provisional, value, region, _Counters()
    )
    value_targets = center_target
    far = np.full((1, 2), _FAR_CORNER)
    counts = _strip_node_counts(far, n, provisional.quadrature_tolerance)[0]
    if value.degree > 0:
        far_row = _rows_tensor(
            far, (int(counts[0]), int(counts[1])), provisional, value, _Counters()
        )
        value_row = np.concatenate([value_row, far_row], axis=-1)
        value_targets = np.concatenate([center_target, far])
    kappa = abs(value.center_potential) / float(np.max(np.abs(value_row)))
    uncapped = max(1.0, config.error_target / (_UNIT_ROUNDOFF * amp**2 * kappa))
    tau = min(config.route_threshold_cap, uncapped)

    if value is channel:
        row, row_targets = value_row, value_targets
    else:
        grid = np.stack(np.meshgrid(pts, pts, indexing="ij"), axis=-1)
        rim = np.array([
            [a, b]
            for a in (-1.0, 0.0, 1.0)
            for b in (-1.0, 0.0, 1.0)
            if (a, b) != (0.0, 0.0)
        ])
        targets = np.concatenate([grid.reshape(-1, 2), rim])
        row = _rows_identity(targets, provisional, channel, region, _Counters())
        row_targets = targets
        second = hasattr(channel, "threshold_channel")
        if value.degree > 0 or second:
            if second:
                # the kernel's largest values: along the axes or the diagonal
                far = _FAR_CORNER * np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
            for point in far:
                m0, m1 = _strip_node_counts(
                    point[None, :], n, provisional.quadrature_tolerance)[0]
                row = np.concatenate([row, _rows_tensor(
                    point[None, :], (int(m0), int(m1)), provisional, channel,
                    _Counters())], axis=-1)
            row_targets = np.concatenate([targets, far])
    half = 0.5
    if channel.has_log_term:
        row = row + channel.scale * np.log(half) * channel.log_term(row_targets, c)
    table_scale = half ** (channel.dim + channel.degree) * float(np.max(np.abs(row)))
    return replace(
        provisional,
        table_scale=table_scale,
        threshold_uncapped=uncapped,
        threshold=tau,
    )


def plan_planar_routes(xi: np.ndarray, setup: RouteSetup) -> RoutePlan:
    """Choose a route for every target of *xi* (shape ``(T, 2)``, reference).

    The plan has the 3D layout: five route columns, the ``S2`` column always
    inadmissible.  Rows with no admissible route within the setup's row node
    cap are planned again with its row node limit and marked in
    :attr:`~volumential.tables.identity.routes.RoutePlan.beyond_budget`.

    :raises IdentityRouteError: if some row has no admissible route within
        the limit.
    """
    x = np.asarray(xi, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"expected targets of shape (T, 2), got {x.shape}")
    if setup.exact_node_count is not None:
        return _polynomial_plan(x, setup)
    n = setup.q_order
    cost = _planar_costs(x, setup, setup.row_node_cap)
    refused = np.asarray(~np.isfinite(cost).any(axis=1))
    beyond = np.zeros(x.shape[0], dtype=bool)
    limit = setup.row_limit()
    if np.any(refused) and limit > setup.row_node_cap:
        idx = np.flatnonzero(refused)
        cost[idx] = _planar_costs(x[idx], setup, limit)
        beyond[idx] = np.isfinite(cost[idx]).any(axis=1)
        refused[idx] = ~beyond[idx]
    growth = np.prod(legendre_growth(np.abs(x), n), axis=1)
    counts = _strip_node_counts(x, n, setup.quadrature_tolerance)
    if np.any(refused):
        i = int(np.flatnonzero(refused)[0])
        raise IdentityRouteError(
            f"{int(refused.sum())} of {x.shape[0]} rows have no admissible "
            f"route at q = {n}; first: target {x[i].tolist()} (reference "
            f"frame), identity growth {growth[i]:.3g} > threshold "
            f"{setup.threshold:.3g}, Gauss node counts {counts[i].tolist()} "
            f"against the row node limit {limit}; {_RAISE_HINT}"
        )
    route = np.argmin(cost, axis=1)
    return RoutePlan(route=route.astype(np.int8), node_counts=counts,
                     growth=growth, cost=cost, beyond_budget=beyond)


def _planar_costs(x: np.ndarray, setup: RouteSetup, cap: int) -> np.ndarray:
    """Counted cost per row and route with the row node cap *cap*."""
    n = setup.q_order
    tau = setup.threshold
    n_rows = x.shape[0]
    growth = np.prod(legendre_growth(np.abs(x), n), axis=1)
    counts = _strip_node_counts(x, n, setup.quadrature_tolerance)
    cost = np.full((n_rows, len(ROUTE_NAMES)), np.inf)
    cost[:, _V] = np.where(growth <= tau, _cost_identity(n), np.inf)
    for k, code in ((0, _S0), (1, _S1)):
        mk = counts[:, k]
        cost[:, code] = np.where(mk <= cap, _cost_strip(n, mk), np.inf)
    cost[:, _T] = np.where(np.all(counts <= cap, axis=1),
                           _cost_tensor(n, counts[:, 0], counts[:, 1]), np.inf)
    return cost


# }}}


# {{{ routes


def _line_moments(
    channel: PlanarChannel, height: np.ndarray, axial: np.ndarray, n: int,
    normal_axis: int,
) -> np.ndarray:
    """The kernel's moments on lines normal to *normal_axis*."""
    oriented = getattr(channel, "edge_moments", None)
    if oriented is not None:
        return oriented(height, axial, n, normal_axis)
    return channel.segment_moments(height, axial, n)


def _edge_moments(
    xi: np.ndarray,
    region: SourceRegion,
    channel: PlanarChannel,
    n: int,
    counters: _Counters,
) -> list[np.ndarray]:
    """The moments ``(n, T)`` of the region's four edges, in its face order."""
    out = []
    for face in region.faces():
        k = face.normal_axis
        (other,) = face.in_face_axes
        h = face.side - xi[:, k]
        counters.faces_skipped += int(np.count_nonzero(h == 0.0))
        out.append(_line_moments(channel, h, xi[:, other], n, k))
    return out


def _rows_identity(
    xi: np.ndarray,
    setup: RouteSetup,
    channel: PlanarChannel,
    region: SourceRegion,
    counters: _Counters,
) -> np.ndarray:
    """Route V: rows of shape ``(q, q, T)`` in the cardinal basis."""
    n = setup.q_order
    edges = _edge_moments(xi, region, channel, n, counters)
    vol = channel.volume_moments(xi, region.faces(), edges, n)
    vol = vol.reshape(n, n, xi.shape[0])
    return channel.scale * _to_cardinal(vol, (0, 1), setup.change_of_basis)


def _rows_strip(
    xi: np.ndarray,
    k: int,
    m: int,
    setup: RouteSetup,
    channel: PlanarChannel,
    counters: _Counters,
) -> np.ndarray:
    """Route S_k with *m* Gauss nodes: rows ``(q, q, T)``, cardinal.

    At each node the closed-form moments of the segment across the strip:
    of the kernel, or of its target derivative along the segment (derivative
    axis other than ``k``) or across it (axis ``k``).
    """
    n = setup.q_order
    n_rows = xi.shape[0]
    other = 1 - k
    u, _ = gauss_rule(m)
    h = (u[:, None] - xi[None, :, k]).ravel()
    eta = np.broadcast_to(xi[None, :, other], (m, n_rows)).ravel()
    axis = channel.target_derivative
    if axis is None:
        g = _line_moments(channel, h, eta, n, k)
    else:
        g = channel.segment_gradient_moments(h, eta, n, along=axis != k)
    g = g.reshape(n, m, n_rows)
    partial = np.einsum("cs,bst->cbt", _cardinal_weights(setup, m), g)
    rows = _to_cardinal(partial, (1,), setup.change_of_basis)  # (c_k, c_other)
    if k == 1:
        rows = np.transpose(rows, (1, 0, 2))
    counters.max_row_nodes = max(counters.max_row_nodes, m)
    return channel.scale * rows


def _rows_tensor(
    xi: np.ndarray,
    counts: tuple[int, int],
    setup: RouteSetup,
    channel: PlanarChannel,
    counters: _Counters,
    rule: GaussRule = gauss_rule,
) -> np.ndarray:
    """Route T with per-axis counts *counts*: rows ``(q, q, T)``, cardinal."""
    u0, _ = rule(counts[0])
    u1, _ = rule(counts[1])
    w0 = _cardinal_weights(setup, counts[0], rule)
    w1 = _cardinal_weights(setup, counts[1], rule)
    d0 = u0[None, :, None] - xi[:, 0, None, None]
    d1 = u1[None, None, :] - xi[:, 1, None, None]
    kern = channel.kernel(d0, d1)  # (T, m0, m1)
    rows = np.einsum("tij,bj->tib", kern, w1)
    rows = np.einsum("tib,ai->abt", rows, w0)
    counters.max_row_nodes = max(counters.max_row_nodes, *counts)
    return channel.scale * rows


def evaluate_planar_rows(
    xi: np.ndarray,
    setup: RouteSetup,
    plan: RoutePlan,
    channel: PlanarChannel,
    region: SourceRegion,
    on_rows: Callable[[np.ndarray, np.ndarray], None],
    *,
    identity_chunk: int = 1024,
) -> dict[str, Any]:
    """Evaluate every row of *xi* by its planned route.

    :arg on_rows: called as ``on_rows(row_indices, values)`` with *values* of
        shape ``(len(row_indices), q^2)`` in Volumential's mode order
        (``a0 q + a1``), in the reference frame: multiply by the region's
        length scale to the power ``dim + degree`` for physical units, after
        adding ``scale * log(length)`` times the channel's
        :meth:`~volumential.tables.identity.log_channel.PlanarChannel.log_term`
        (the mode integrals :func:`mode_integrals` for ``log r``) for a
        channel with a log term.
    :returns: counters for the build certificate.
    """
    _require_square(region)
    x = np.asarray(xi, dtype=np.float64)
    n = setup.q_order
    nq = n * n
    counters = _Counters()
    route = plan.route

    def emit(idx: np.ndarray, rows: np.ndarray) -> None:
        values = np.ascontiguousarray(np.moveaxis(rows.reshape(nq, -1), 0, 1))
        on_rows(idx, values)

    t0 = time.perf_counter()
    iv = np.flatnonzero(route == _V)
    for start in range(0, iv.size, identity_chunk):
        ii = iv[start:start + identity_chunk]
        emit(ii, _rows_identity(x[ii], setup, channel, region, counters))
    t1 = time.perf_counter()
    for k, code in ((0, _S0), (1, _S1)):
        ik = np.flatnonzero(route == code)
        if not ik.size:
            continue
        mk = plan.node_counts[ik, k].astype(np.int64)
        for m in np.unique(mk):
            sel = ik[mk == m]
            per = max(1, 20000 // int(m))
            for start in range(0, sel.size, per):
                ii = sel[start:start + per]
                emit(ii, _rows_strip(x[ii], k, int(m), setup, channel, counters))
    t2 = time.perf_counter()
    it = np.flatnonzero(route == _T)
    if it.size:
        cnt = plan.node_counts[it].astype(np.int64)
        uniq, group = np.unique(cnt, axis=0, return_inverse=True)
        group = group.ravel()
        for g, key in enumerate(uniq):
            sel = it[group == g]
            counts = (int(key[0]), int(key[1]))
            per = max(1, 4_000_000 // (counts[0] * counts[1]))
            for start in range(0, sel.size, per):
                ii = sel[start:start + per]
                emit(ii, _rows_tensor(x[ii], counts, setup, channel, counters))
    t3 = time.perf_counter()
    return _build_eval_stats(
        route,
        counters,
        seconds_identity=t1 - t0,
        seconds_strip=t2 - t1,
        seconds_tensor=t3 - t2,
    )


# }}}
