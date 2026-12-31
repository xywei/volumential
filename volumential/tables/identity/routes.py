# SPDX-License-Identifier: MIT
"""Unified 2D and 3D route planning and row evaluation for identity tables."""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np

from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
from volumential.tables.identity import gradients as _grad
from volumential.tables.identity.channels import HomogeneousChannel
from volumential.tables.identity.legendre import (
    cardinal_change_of_basis,
    change_of_basis_amplification,
    gauss_node_count,
    gauss_rule,
    legendre_growth,
)
from volumential.tables.identity.region import SourceRegion


__all__ = [
    "ROUTE_NAMES", "IdentityBuildConfig", "IdentityRouteError",
    "RoutePlan", "RouteSetup", "evaluate_rows", "make_route_setup", "plan_routes",
]

#: Route names in the order of the route codes of :class:`RoutePlan`.
ROUTE_NAMES = ("V", "S0", "S1", "S2", "T")

#: A Gauss-Legendre rule mapping a node count to ``(nodes, weights)``.
GaussRule = Callable[[int], tuple[np.ndarray, np.ndarray]]

_V, _S0, _S1, _S2, _T = 0, 1, 2, 3, 4
_UNIT_ROUNDOFF, _FAR_CORNER = 2.0**-53, 5.0
_W_DIV, _W_ELEM, _MILLER_DEPTH_ESTIMATE = 8, 40, 25
_RAISE_HINT = (
    "raise node_ceiling in IdentityBuildConfig, or its row_node_cap "
    "and face_node_cap where they are set")


class IdentityRouteError(RuntimeError):
    """Raised when a row or semi-analytic face has no admissible route."""


def _is_pos_int(val: Any) -> bool:
    try:
        return not isinstance(val, bool) and int(val) == val and val >= 1
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(frozen=True)
class IdentityBuildConfig:
    """Settings governing route thresholds, tolerances, and node budgets."""

    route_threshold_cap: float = 100.0
    error_target: float = 1e-11
    quadrature_tolerance: float = 1e-17
    row_node_cap: int | None = None
    face_node_cap: int | None = None
    max_q_order: int = 24
    node_ceiling: int = 2048

    def __post_init__(self) -> None:
        """Validate all configuration parameters."""
        for name in ("route_threshold_cap", "error_target"):
            val = getattr(self, name)
            if not (math.isfinite(val) and val > 0):
                raise ValueError(f"{name} must be positive and finite, got {val!r}")
        if self.route_threshold_cap < 1.0:
            raise ValueError("route_threshold_cap must be at least 1")
        if not (math.isfinite(self.quadrature_tolerance)
                and 0.0 < self.quadrature_tolerance < 1.0):
            raise ValueError("quadrature_tolerance must be in (0, 1), got "
                             f"{self.quadrature_tolerance!r}")
        for name in ("row_node_cap", "face_node_cap", "max_q_order", "node_ceiling"):
            val = getattr(self, name)
            opt = name.endswith("_cap")
            if (val is not None or not opt) and not _is_pos_int(val):
                tail = " or None" if opt else ""
                raise ValueError(
                    f"{name} must be a positive integer{tail}, got {val!r}")

    def row_cap(self, q_order: int) -> int:
        """Budgeted Gauss nodes per axis of a slab/strip or tensor row."""
        return (int(self.row_node_cap) if self.row_node_cap is not None
                else min(8 * q_order + 32, int(self.node_ceiling)))

    def face_cap(self, q_order: int) -> int:
        """Budgeted Gauss nodes of a semi-analytic face."""
        return (int(self.face_node_cap) if self.face_node_cap is not None
                else min(32 * q_order, int(self.node_ceiling)))

    def row_limit(self, q_order: int) -> int:
        """Hard limit on Gauss nodes per axis of a row beyond budget."""
        return (int(self.row_node_cap) if self.row_node_cap is not None
                else max(self.row_cap(q_order), int(self.node_ceiling)))

    def face_limit(self, q_order: int) -> int:
        """Hard limit on Gauss nodes of a face beyond budget."""
        return (int(self.face_node_cap) if self.face_node_cap is not None
                else max(self.face_cap(q_order), int(self.node_ceiling)))


@dataclass(frozen=True)
class RouteSetup:
    """Per-order basis, scale, threshold, and node limits shared across rows."""

    q_order: int
    nodes: np.ndarray
    change_of_basis: np.ndarray
    amplification: float
    center_potential: float
    table_scale: float
    threshold_uncapped: float
    threshold: float
    row_node_cap: int
    face_node_cap: int
    quadrature_tolerance: float
    target_derivative: int | None = None
    slab_order: int | None = None
    closed_face_nodes: int | None = None
    row_node_limit: int | None = None
    face_node_limit: int | None = None
    exact_node_count: int | None = None

    def row_limit(self) -> int:
        """Maximum Gauss nodes per axis of any row."""
        return (self.row_node_cap if self.row_node_limit is None
                else max(self.row_node_cap, self.row_node_limit))

    def face_limit(self) -> int:
        """Maximum Gauss nodes of any semi-analytic face."""
        return (self.face_node_cap if self.face_node_limit is None
                else max(self.face_node_cap, self.face_node_limit))

    def widened(self) -> RouteSetup:
        """Return a copy with node caps raised to the hard limits."""
        return replace(self, row_node_cap=self.row_limit(),
                       face_node_cap=self.face_limit())


@dataclass(frozen=True)
class RoutePlan:
    """Planned route codes, node counts, growth indicators, and costs."""

    route: np.ndarray
    node_counts: np.ndarray
    growth: np.ndarray
    cost: np.ndarray
    beyond_budget: np.ndarray | None = None


@dataclass
class _Counters:
    faces_recurrence: int = 0
    faces_semianalytic: int = 0
    faces_skipped: int = 0
    max_face_nodes: int = 0
    max_row_nodes: int = 0


def _edge_cost(n_moments: int, n: int, with_distance: bool) -> float:
    return (7 * _W_DIV + _W_ELEM + 16 + 11 * n_moments
            + 12 * _MILLER_DEPTH_ESTIMATE
            + (8 + 7 * (n + 1) + 3 * n if with_distance else 0))


def _axis_node_counts(xi: np.ndarray, n: int, tol: float) -> np.ndarray:
    dim, d, out = xi.shape[1], np.maximum(0.0, np.abs(xi) - 1.0), np.empty(xi.shape)
    for k in range(dim):
        oth = [j for j in range(dim) if j != k]
        dk = (d[:, oth[0]] if dim == 2
              else np.sqrt(d[:, oth[0]] ** 2 + d[:, oth[1]] ** 2))
        out[:, k] = gauss_node_count(np.abs(xi[:, k]) + 1j * dk, n, tol)
    return out


def _semianalytic_choice(
    h: np.ndarray, e0: np.ndarray, e1: np.ndarray, n: int, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    d0, d1 = np.maximum(0.0, np.abs(e0) - 1.0), np.maximum(0.0, np.abs(e1) - 1.0)
    m0 = gauss_node_count(e0 + 1j * np.sqrt(h * h + d1 * d1), n, tol)
    m1 = gauss_node_count(e1 + 1j * np.sqrt(h * h + d0 * d0), n, tol)
    return np.where(m0 <= m1, 0, 1), np.minimum(m0, m1)


def _slab_face_growth(
    h: np.ndarray, e0: np.ndarray, e1: np.ndarray, n: int
) -> np.ndarray:
    ah = np.abs(h)
    return legendre_growth(e0 + 1j * ah, n) * legendre_growth(e1 + 1j * ah, n)


def _identity_face_growth(
    xi: np.ndarray, n: int, k: int, h: np.ndarray, e0: np.ndarray, e1: np.ndarray,
) -> np.ndarray:
    ah = np.abs(h)
    g0 = np.maximum(legendre_growth(e0 + 1j * ah, n), legendre_growth(np.abs(e0), n))
    g1 = np.maximum(legendre_growth(e1 + 1j * ah, n), legendre_growth(np.abs(e1), n))
    return ah * legendre_growth(np.abs(xi[:, k]), n) * g0 * g1


def _slab_slices(
    xi: np.ndarray, k: int, m: int, rule: GaussRule = gauss_rule
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oth, (u, _) = [j for j in range(3) if j != k], rule(m)
    return ((u[:, None] - xi[None, :, k]).ravel(),
            np.broadcast_to(xi[None, :, oth[0]], (m, xi.shape[0])).ravel(),
            np.broadcast_to(xi[None, :, oth[1]], (m, xi.shape[0])).ravel())


def _box_targets(nodes: np.ndarray, dim: int) -> np.ndarray:
    grid = np.stack(np.meshgrid(*([nodes] * dim), indexing="ij"), axis=-1)
    rim = np.array([p for p in itertools.product((-1.0, 0.0, 1.0), repeat=dim)
                    if any(p)])
    return np.concatenate([grid.reshape(-1, dim), rim])


def _make_route_setup_nd(
    dim: int, q_order: int, channel: Any, region: SourceRegion,
    config: IdentityBuildConfig, nodes: np.ndarray | None,
) -> RouteSetup:
    if dim == 2 and region.dim != 2:
        raise ValueError(f"the 2D routes need a 2D region, got dim={region.dim}")
    n = int(q_order)
    pts = (np.polynomial.legendre.leggauss(n)[0] if nodes is None
           else np.asarray(nodes, dtype=np.float64))
    if pts.shape != (n,):
        raise ValueError(f"expected {n} nodes, got shape {pts.shape}")
    c = cardinal_change_of_basis(pts)
    amp, pot, axis = (change_of_basis_amplification(c),
                      getattr(channel, "threshold_channel", None),
                      _grad.target_derivative_of(channel))
    if dim == 3 and (pot is not None or axis is not None):
        base_ch = pot if pot is not None else _grad.value_channel(channel)
        vs = _make_route_setup_nd(3, n, base_ch, region, config, pts)
        targets = _box_targets(pts, 3)
        if pot is not None:
            setup = replace(
                vs, center_potential=channel.center_potential,
                closed_face_nodes=(config.face_cap(n) if getattr(
                    channel, "prefers_closed_faces", True) else None))
            if getattr(channel, "has_parity", False):
                targets = targets[np.all(targets > -0.5 / n**2, axis=1)]
            if channel.degree >= 0:
                targets = np.concatenate([targets, _FAR_CORNER * np.eye(3),
                                          np.full((1, 3), _FAR_CORNER)])
        else:
            assert axis is not None
            setup = replace(
                vs, center_potential=channel.center_potential,
                target_derivative=axis,
                threshold_uncapped=_grad.gradient_threshold(vs.threshold_uncapped),
                threshold=_grad.gradient_threshold(vs.threshold),
                slab_order=None if _grad.offset_channel_of(channel) is None
                else n + 1)
            if base_ch.degree > 0:
                far = np.full((2, 3), _FAR_CORNER)
                far[1] = np.where(np.arange(3) == axis, _FAR_CORNER, 0.0)
                targets = np.concatenate([targets, far])
        largest = [0.0]

        def track(_i: np.ndarray, rows: np.ndarray) -> None:
            largest[0] = max(largest[0], float(np.max(np.abs(rows))))

        _evaluate_rows_nd(
            3, targets, setup, _plan_routes_nd(3, targets, setup, region),
            channel, region, track, 512)
        return replace(
            setup, table_scale=0.5 ** (channel.dim + channel.degree) * largest[0])

    value = (channel if dim == 3 else (
        pot if pot is not None
        else (channel if channel.target_derivative is None
              else replace(cast("Any", channel), target_derivative=None))))
    tol = config.quadrature_tolerance * 0.5 ** max(
        0, value.degree - (1 if dim == 3 else 2))
    prov = RouteSetup(
        n, pts, c, amp, channel.center_potential, float("nan"), 1.0, 1.0,
        config.row_cap(n), config.face_cap(n), tol,
        row_node_limit=config.row_limit(n), face_node_limit=config.face_limit(n))
    if hasattr(channel, "exact_degree"):
        count, limit = (n + channel.exact_degree) // 2 + 1, prov.row_limit()
        if count > limit:
            raise IdentityRouteError(
                f"the exact rule of a polynomial kernel of degree "
                f"{channel.exact_degree} at q = {n} needs {count} Gauss nodes "
                f"per axis, over the row node limit {limit}; {_RAISE_HINT}")
        setup = replace(prov, exact_node_count=count)
        rows = _rows_tensor_nd(np.array([[0.0] * dim, [_FAR_CORNER] * dim]),
                               (count,) * dim, setup, channel, _Counters())
        return replace(setup, table_scale=0.5 ** (dim + channel.degree)
                       * float(np.max(np.abs(rows))))

    center_t = pts[[int(np.argmin(np.abs(pts)))] * dim][None, :]
    val_row = (_rows_identity(center_t, prov, value, region, _Counters(),
                              all_semianalytic=True) if dim == 3
               else _rows_identity_2d(center_t, prov, value, region, _Counters()))
    val_t, far = center_t, np.full((1, dim), _FAR_CORNER)
    if value.degree > 0:
        cnt = tuple(int(v) for v in _axis_node_counts(far, n, tol)[0])
        val_row = np.concatenate([val_row, _rows_tensor_nd(
            far, cnt, prov, value, _Counters())], axis=-1)
        val_t = np.concatenate([center_t, far])
    kappa = abs(value.center_potential) / float(np.max(np.abs(val_row)))
    uncapped = max(1.0, config.error_target / (_UNIT_ROUNDOFF * amp**dim * kappa))
    if value is channel:
        row, row_t = val_row, val_t
    else:
        targets = _box_targets(pts, 2)
        row, row_t = _rows_identity_2d(
            targets, prov, channel, region, _Counters()), targets
        second = hasattr(channel, "threshold_channel")
        if value.degree > 0 or second:
            if second:
                far = _FAR_CORNER * np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
            for pt in far:
                m0, m1 = _axis_node_counts(pt[None, :], n, tol)[0]
                row = np.concatenate([row, _rows_tensor_nd(
                    pt[None, :], (int(m0), int(m1)), prov, channel,
                    _Counters())], axis=-1)
            row_t = np.concatenate([targets, far])
    if getattr(channel, "has_log_term", False):
        row = row + channel.scale * np.log(0.5) * channel.log_term(row_t, c)
    return replace(
        prov, table_scale=0.5 ** (dim + channel.degree) * float(np.max(np.abs(row))),
        threshold_uncapped=uncapped,
        threshold=min(config.route_threshold_cap, uncapped))


def make_route_setup(
    q_order: int, channel: HomogeneousChannel, region: SourceRegion,
    config: IdentityBuildConfig, nodes: np.ndarray | None = None,
) -> RouteSetup:
    """Per-order 3D route setup: change of basis, table scale, and threshold."""
    return _make_route_setup_nd(3, q_order, channel, region, config, nodes)


def _plan_within(
    dim: int, x: np.ndarray, setup: RouteSetup, region: SourceRegion | None
) -> RoutePlan:
    n, tau, tol = setup.q_order, setup.threshold, setup.quadrature_tolerance
    n_rows, cap = x.shape[0], setup.row_node_cap
    growth = np.prod(legendre_growth(np.abs(x), n), axis=1)
    counts = _axis_node_counts(x, n, tol)
    cost = np.full((n_rows, len(ROUTE_NAMES)), np.inf)
    if dim == 2:
        ec = _edge_cost(n + 1, n, False)
        cost[:, _V] = np.where(growth <= tau, 4 * ec + 14 * n * n + 4 * n**3, np.inf)
        for k in range(2):
            mk = counts[:, k]
            cost[:, 1 + k] = np.where(
                mk <= cap, mk * (ec + 2 * n * n) + 2 * n**3, np.inf)
        with np.errstate(invalid="ignore"):
            m0, m1 = counts[:, 0], counts[:, 1]
            ct = m0 * m1 * (_W_ELEM + 6 + 2 * n) + 2 * m0 * n * n
        cost[:, _T] = np.where(np.all(counts <= cap, axis=1), ct, np.inf)
        return RoutePlan(np.argmin(cost, axis=1).astype(np.int8),
                         counts, growth, cost)
    assert region is not None
    rec_cost = (4 * _edge_cost(n + 2, n, True) + 4 * _W_ELEM + 9 * _W_DIV
                + 40 + 28 * n * n)
    ec_f, axis = _edge_cost(n, n, False), setup.target_derivative
    cost_v = np.full(n_rows, 30.0 * n**3 + 6.0 * n**4)
    faces_ok = np.ones(n_rows, dtype=bool)
    for f in region.faces():
        k, h = f.normal_axis, f.side - x[:, f.normal_axis]
        e0, e1 = x[:, f.in_face_axes[0]], x[:, f.in_face_axes[1]]
        live, rec = h != 0.0, _identity_face_growth(x, n, k, h, e0, e1) <= tau
        if k == axis:
            live, rec = (np.ones(n_rows, dtype=bool),
                         _grad.gradient_face_rule(rec, h, e0, e1, n, tau))
        _, mf = _semianalytic_choice(h, e0, e1, n, tol)
        faces_ok &= ~live | rec | (mf <= setup.face_node_cap)
        use_rec = _apply_closed_face_cap(rec, h, e0, e1, n, setup) if (
            setup.closed_face_nodes is not None) else rec
        mc = np.where(np.isfinite(mf), mf, setup.face_node_cap)
        cost_v += np.where(live, np.where(
            use_rec, rec_cost, mc * (ec_f + 2 * n * n + 4)), 0.0)
    cost[:, _V] = np.where((growth <= tau) & faces_ok, cost_v, np.inf)
    ends_ok = np.ones(n_rows, dtype=bool)
    if axis is not None and setup.slab_order is None:
        oth = [j for j in range(3) if j != axis]
        for side in (1.0, -1.0):
            h, e0, e1 = side - x[:, axis], x[:, oth[0]], x[:, oth[1]]
            r = _grad.gradient_face_rule(
                np.ones(h.size, dtype=bool), h, e0, e1, n, tau)
            ends_ok &= r | (_semianalytic_choice(h, e0, e1, n, tol)[1]
                            <= setup.face_node_cap)
    for k in range(3):
        mk = counts[:, k]
        cost[:, 1 + k] = np.where(
            (mk <= cap) & ends_ok,
            mk * (rec_cost + 2 * n**3 + 3 * n * n) + 4 * n**4, np.inf)
    with np.errstate(invalid="ignore"):
        m0, m1, m2 = counts[:, 0], counts[:, 1], counts[:, 2]
        ct = m0 * m1 * m2 * (2 * n + 14) + 2 * m0 * m1 * n * n + 2 * m0 * n**3
    cost[:, _T] = np.where(np.all(counts <= cap, axis=1), ct, np.inf)
    route, ns = np.argmin(cost, axis=1), setup.slab_order or n
    while True:
        dropped = False
        for k in range(3):
            rows = np.flatnonzero(route == 1 + k)
            if not rows.size:
                continue
            ok, mk = np.zeros(rows.size, dtype=bool), counts[rows, k].astype(int)
            for m in np.unique(mk):
                sel = np.flatnonzero(mk == m)
                h, e0, e1 = _slab_slices(x[rows[sel]], k, int(m))
                rec = _slab_face_growth(h, e0, e1, ns) <= tau
                _, mf = _semianalytic_choice(h, e0, e1, ns, tol)
                ok[sel] = np.all((rec | (mf <= setup.face_node_cap)).reshape(
                    int(m), sel.size), axis=0)
            if not np.all(ok):
                cost[rows[~ok], 1 + k], dropped = np.inf, True
        if not dropped:
            break
        route = np.argmin(cost, axis=1)
    return RoutePlan(route.astype(np.int8), counts, growth, cost)


def _plan_routes_nd(
    dim: int, xi: np.ndarray, setup: RouteSetup, region: SourceRegion | None
) -> RoutePlan:
    x = np.asarray(xi, dtype=np.float64)
    if dim == 2 and (x.ndim != 2 or x.shape[1] != 2):
        raise ValueError(f"expected targets of shape (T, 2), got {x.shape}")
    if setup.exact_node_count is not None:
        cnt, cost = setup.exact_node_count, np.full(
            (x.shape[0], len(ROUTE_NAMES)), np.inf)
        cost[:, _T] = float(cnt) ** dim * (2 * setup.q_order + 14)
        return RoutePlan(
            np.full(x.shape[0], _T, dtype=np.int8),
            np.full((x.shape[0], dim), float(cnt)),
            np.prod(legendre_growth(np.abs(x), setup.q_order), axis=1),
            cost, np.zeros(x.shape[0], dtype=bool))
    plan = _plan_within(dim, x, setup, region)
    refused, beyond, wide = (np.asarray(~np.isfinite(plan.cost).any(axis=1)),
                             np.zeros(x.shape[0], dtype=bool), setup.widened())
    if np.any(refused) and (wide.row_node_cap > setup.row_node_cap or (
            dim == 3 and wide.face_node_cap > setup.face_node_cap)):
        idx = np.flatnonzero(refused)
        sec = _plan_within(dim, x[idx], wide, region)
        plan.route[idx], plan.cost[idx] = sec.route, sec.cost
        beyond[idx] = np.isfinite(sec.cost).any(axis=1)
        refused[idx] = ~beyond[idx]
    if np.any(refused):
        i = int(np.flatnonzero(refused)[0])
        counts, extra = plan.node_counts[i], ""
        if dim == 3:
            needs = []
            for k in range(3):
                if np.isfinite(counts[k]) and counts[k] <= wide.row_node_cap:
                    ns = wide.slab_order or wide.q_order
                    h, e0, e1 = _slab_slices(x[i:i + 1], k, int(counts[k]))
                    rec = _slab_face_growth(h, e0, e1, ns) <= wide.threshold
                    need = _semianalytic_choice(
                        h, e0, e1, ns, wide.quadrature_tolerance)[1][~rec]
                    val = float(need.max()) if need.size else 0.0
                    needs.append(f"slab {k}: faces of {val:g} nodes")
            slabs = (f"; the slabs within the row limit need {', '.join(needs)}"
                     if needs else "")
            extra = f" (face node limit {wide.face_node_cap}){slabs}"
        raise IdentityRouteError(
            f"{int(refused.sum())} of {x.shape[0]} rows have no admissible route "
            f"at q = {setup.q_order}; first: target {x[i].tolist()} (reference "
            f"frame), identity growth {plan.growth[i]:.3g} > threshold "
            f"{setup.threshold:.3g}, Gauss node counts {counts.tolist()} against "
            f"the row node limit {wide.row_node_cap}{extra}; {_RAISE_HINT}")
    return replace(plan, beyond_budget=beyond)


def plan_routes(
    xi: np.ndarray, setup: RouteSetup, region: SourceRegion
) -> RoutePlan:
    """Choose a route for every 3D target of *xi* (shape ``(T, 3)``)."""
    return _plan_routes_nd(3, xi, setup, region)


def _to_cardinal(
    values: np.ndarray, axes: tuple[int, ...], c: np.ndarray
) -> np.ndarray:
    for ax in axes:
        values = np.moveaxis(np.tensordot(c, values, axes=([1], [ax])), 0, ax)
    return values


def _cardinal_weights(
    setup: RouteSetup, m: int, rule: GaussRule = gauss_rule
) -> np.ndarray:
    u, w = rule(m)
    return evaluate_lagrange_basis_1d_all(setup.nodes, u) * w[None, :]


def _solve_faces(
    h: np.ndarray, e0: np.ndarray, e1: np.ndarray, recurrence: np.ndarray,
    setup: RouteSetup, channel: HomogeneousChannel, counters: _Counters,
    n_moments: int | None = None,
) -> np.ndarray:
    n = setup.q_order if n_moments is None else n_moments
    out, rec, semi = np.empty((n, n, h.size)), np.flatnonzero(recurrence), (
        np.flatnonzero(~recurrence))
    for start in range(0, rec.size, 4096):
        ii = rec[start:start + 4096]
        out[:, :, ii] = channel.face_moments_recurrence(h[ii], e0[ii], e1[ii], n)
    counters.faces_recurrence += int(rec.size)
    if not semi.size:
        return out
    axis, m = _semianalytic_choice(
        h[semi], e0[semi], e1[semi], n, setup.quadrature_tolerance)
    limit = setup.face_limit()
    if np.any(~(m <= limit)):
        j = int(np.flatnonzero(~(m <= limit))[0])
        raise IdentityRouteError(
            f"a semi-analytic face at q = {n} needs {m[j]:g} Gauss nodes, over "
            f"the face cap {limit} (height {h[semi][j]:.6g}, "
            f"in-face target ({e0[semi][j]:.6g}, {e1[semi][j]:.6g})); "
            f"{_RAISE_HINT}")
    counters.faces_semianalytic += int(semi.size)
    counters.max_face_nodes = max(counters.max_face_nodes, int(m.max()))
    uniq, group = np.unique(
        np.column_stack([axis.astype(np.int64), m.astype(np.int64)]),
        axis=0, return_inverse=True)
    for g, key in enumerate(uniq):
        sel, g_ax, n_nodes = semi[group.ravel() == g], int(key[0]), int(key[1])
        per = max(1, (1 << 22) // max(1, n_nodes * n))
        for start in range(0, sel.size, per):
            ii = sel[start:start + per]
            out[:, :, ii] = channel.face_moments_semianalytic(
                h[ii], e0[ii], e1[ii], n, g_ax, n_nodes)
    return out


def _apply_closed_face_cap(
    rec: np.ndarray, h: np.ndarray, e0: np.ndarray, e1: np.ndarray,
    n: int, setup: RouteSetup,
) -> np.ndarray:
    if setup.closed_face_nodes is None:
        return rec
    _, mf = _semianalytic_choice(h, e0, e1, n, setup.quadrature_tolerance)
    return rec & (mf > setup.closed_face_nodes)


def _rows_identity(
    xi: np.ndarray, setup: RouteSetup, channel: HomogeneousChannel,
    region: SourceRegion, counters: _Counters, *, all_semianalytic: bool = False,
) -> np.ndarray:
    n, n_rows, axis = setup.q_order, xi.shape[0], setup.target_derivative
    geom = [(f.normal_axis, f.side - xi[:, f.normal_axis],
             xi[:, f.in_face_axes[0]], xi[:, f.in_face_axes[1]])
            for f in region.faces()]
    recs = []
    for k, h, e0, e1 in geom:
        rec = (np.zeros(n_rows, dtype=bool) if all_semianalytic
               else _identity_face_growth(xi, n, k, h, e0, e1) <= setup.threshold)
        if k == axis:
            rec = _grad.gradient_face_rule(rec, h, e0, e1, n, setup.threshold)
        recs.append(_apply_closed_face_cap(rec, h, e0, e1, n, setup))
    h_all, a0_all, a1_all = (np.concatenate([g[i] for g in geom]) for i in (1, 2, 3))
    rec_all, needed = np.concatenate(recs), h_all != 0.0
    for i, (k, *_rest) in enumerate(geom):
        if k == axis:
            needed[i * n_rows:(i + 1) * n_rows] = True
    live, moments = np.flatnonzero(needed), np.zeros((n, n, h_all.size))
    counters.faces_skipped += int(h_all.size - live.size)
    oriented = getattr(channel, "face_channel", None)
    blocks = ([(live[live // n_rows == i], oriented(k))
               for i, (k, *_rest) in enumerate(geom)]
              if oriented is not None else [(live, channel)])
    for sel, fch in blocks:
        if sel.size:
            moments[:, :, sel] = _solve_faces(
                h_all[sel], a0_all[sel], a1_all[sel], rec_all[sel],
                setup, fch, counters)
    fvals: list[np.ndarray | None] = [
        moments[:, :, i * n_rows:(i + 1) * n_rows].reshape(n * n, n_rows)
        for i in range(len(geom))]
    vol = channel.volume_moments(xi, region.faces(), fvals, n)
    return channel.scale * _to_cardinal(
        vol.reshape(n, n, n, n_rows), (0, 1, 2), setup.change_of_basis)


def _rows_slab(
    xi: np.ndarray, k: int, m: int, setup: RouteSetup,
    channel: HomogeneousChannel, counters: _Counters,
) -> np.ndarray:
    n, n_rows, axis = setup.q_order, xi.shape[0], setup.target_derivative
    rule = getattr(channel, "gauss_rule", gauss_rule)
    offset, (h, e0, e1) = _grad.offset_channel_of(channel), _slab_slices(
        xi, k, m, rule)
    if offset is None:
        rec = _apply_closed_face_cap(
            _slab_face_growth(h, e0, e1, n) <= setup.threshold,
            h, e0, e1, n, setup)
        oriented = getattr(channel, "face_channel", None)
        moments = _solve_faces(
            h, e0, e1, rec, setup, channel if oriented is None else oriented(k),
            counters)
    else:
        assert axis is not None
        place = None if axis == k else axis - (axis > k)
        order = n + (place is not None)
        rec = _slab_face_growth(h, e0, e1, order) <= setup.threshold
        moments = _grad.offset_face_moments(
            _solve_faces(h, e0, e1, rec, setup, offset, counters, order),
            place, h if place is None else (e0, e1)[place], n)
    rows = _to_cardinal(
        np.einsum("cs,abst->cabt", _cardinal_weights(setup, m, rule),
                  moments.reshape(n, n, m, n_rows)), (1, 2), setup.change_of_basis)
    perm = ((0, 1, 2, 3), (1, 0, 2, 3), (1, 2, 0, 3))[k]
    counters.max_row_nodes = max(counters.max_row_nodes, m)
    out = channel.scale * np.transpose(rows, perm)
    if axis is None or offset is not None:
        return out
    oth, faces = [j for j in range(3) if j != axis], []
    for side in (1.0, -1.0):
        hf, f0, f1 = side - xi[:, axis], xi[:, oth[0]], xi[:, oth[1]]
        rf = _grad.gradient_face_rule(
            np.ones(hf.size, dtype=bool), hf, f0, f1, n, setup.threshold)
        faces.append(channel.scale * _to_cardinal(
            _solve_faces(hf, f0, f1, rf, setup, channel, counters),
            (0, 1), setup.change_of_basis))
    return _grad.gradient_from_value_rows(
        out, axis, faces[0], faces[1],
        _grad.cardinal_derivative_matrix(setup.nodes),
        _grad.cardinal_end_values(setup.nodes))


def _line_moments_2d(
    channel: Any, height: np.ndarray, axial: np.ndarray, n: int, normal_axis: int
) -> np.ndarray:
    oriented = getattr(channel, "edge_moments", None)
    return (oriented(height, axial, n, normal_axis) if oriented is not None
            else channel.segment_moments(height, axial, n))


def _rows_identity_2d(
    xi: np.ndarray, setup: RouteSetup, channel: Any,
    region: SourceRegion, counters: _Counters,
) -> np.ndarray:
    n, edges = setup.q_order, []
    for face in region.faces():
        k, (oth,) = face.normal_axis, face.in_face_axes
        h = face.side - xi[:, k]
        counters.faces_skipped += int(np.count_nonzero(h == 0.0))
        edges.append(_line_moments_2d(channel, h, xi[:, oth], n, k))
    vol = channel.volume_moments(xi, region.faces(), edges, n)
    return channel.scale * _to_cardinal(
        vol.reshape(n, n, xi.shape[0]), (0, 1), setup.change_of_basis)


def _rows_strip_2d(
    xi: np.ndarray, k: int, m: int, setup: RouteSetup,
    channel: Any, counters: _Counters,
) -> np.ndarray:
    n, n_rows, rule = setup.q_order, xi.shape[0], getattr(
        channel, "gauss_rule", gauss_rule)
    h = (rule(m)[0][:, None] - xi[None, :, k]).ravel()
    eta = np.broadcast_to(xi[None, :, 1 - k], (m, n_rows)).ravel()
    axis = channel.target_derivative
    g = (_line_moments_2d(channel, h, eta, n, k) if axis is None
         else channel.segment_gradient_moments(h, eta, n, along=axis != k))
    rows = _to_cardinal(
        np.einsum("cs,bst->cbt", _cardinal_weights(setup, m, rule),
                  g.reshape(n, m, n_rows)), (1,), setup.change_of_basis)
    counters.max_row_nodes = max(counters.max_row_nodes, m)
    return channel.scale * (np.transpose(rows, (1, 0, 2)) if k == 1 else rows)


def _rows_tensor_nd(
    xi: np.ndarray, counts: tuple[int, ...], setup: RouteSetup,
    channel: Any, counters: _Counters, rule: GaussRule | None = None,
) -> np.ndarray:
    r = getattr(channel, "gauss_rule", gauss_rule) if rule is None else rule
    nodes, weights = [r(m)[0] for m in counts], [_cardinal_weights(setup, m, r)
                                                 for m in counts]
    counters.max_row_nodes = max(counters.max_row_nodes, *counts)
    if len(counts) == 2:
        kern = channel.kernel(nodes[0][None, :, None] - xi[:, 0, None, None],
                              nodes[1][None, None, :] - xi[:, 1, None, None])
        return channel.scale * np.einsum(
            "tib,ai->abt", np.einsum("tij,bj->tib", kern, weights[1]), weights[0])
    axis = setup.target_derivative
    o1, o2 = nodes[1][None, :] - xi[:, 1:2], nodes[2][None, :] - xi[:, 2:3]
    d1, d2 = o1**2, o2**2
    block = (max(1, 4_000_000 // (counts[1] * counts[2]))
             if max(counts) > setup.row_node_cap else counts[0])
    rows: np.ndarray | None = None
    for start in range(0, counts[0], block):
        sl = slice(start, min(counts[0], start + block))
        u0, o0 = nodes[0][sl], nodes[0][sl][None, :] - xi[:, 0:1]
        r2 = (o0**2)[:, :, None, None] + d1[:, None, :, None] + d2[:, None, None, :]
        directional = getattr(channel, "displacement_kernel", None)
        if directional is not None:
            kern = directional(
                o0[:, :, None, None], o1[:, None, :, None], o2[:, None, None, :], r2)
        elif axis is None:
            kern = channel.kernel(r2)
        else:
            sh = [xi.shape[0], 1, 1, 1]
            sh[1 + axis] = r2.shape[1 + axis]
            kern = _grad.tensor_gradient_kernel(
                channel, r2, ((u0 if axis == 0 else nodes[axis])[None, :]
                              - xi[:, axis:axis + 1]).reshape(sh))
        part = np.einsum("tijc,bj->tibc",
                         np.einsum("tijk,ck->tijc", kern, weights[2]), weights[1])
        contrib = np.einsum("tibc,ai->abct", part, weights[0][:, sl])
        rows = contrib if rows is None else rows + contrib
    assert rows is not None
    return channel.scale * rows


_rows_tensor = _rows_tensor_nd


def _evaluate_rows_nd(
    dim: int, xi: np.ndarray, setup: RouteSetup, plan: RoutePlan,
    channel: Any, region: SourceRegion,
    on_rows: Callable[[np.ndarray, np.ndarray], None], identity_chunk: int,
) -> dict[str, float | int]:
    if dim == 2 and region.dim != 2:
        raise ValueError(f"the 2D routes need a 2D region, got dim={region.dim}")
    x, nq, counters, route = (
        np.asarray(xi, dtype=np.float64), setup.q_order**dim, _Counters(),
        plan.route)

    def run_chunks(idx: np.ndarray, step: int, fn: Callable[[np.ndarray], np.ndarray]
                   ) -> None:
        for s in range(0, idx.size, step):
            ii = idx[s:s + step]
            on_rows(ii, np.ascontiguousarray(
                np.moveaxis(fn(x[ii]).reshape(nq, -1), 0, 1)))

    t0 = time.perf_counter()
    id_fn = _rows_identity_2d if dim == 2 else _rows_identity
    run_chunks(np.flatnonzero(route == _V), identity_chunk,
               lambda pts: id_fn(pts, setup, channel, region, counters))
    t1, sl_fn = time.perf_counter(), (_rows_strip_2d if dim == 2 else _rows_slab)
    for k in range(dim):
        ik = np.flatnonzero(route == 1 + k)
        mk = plan.node_counts[ik, k].astype(np.int64)
        for m in np.unique(mk):
            m_i = int(m)
            run_chunks(ik[mk == m], max(1, (20000 if dim == 2 else 6000) // m_i),
                       lambda pts, kk=k, mm=m_i: sl_fn(
                           pts, kk, mm, setup, channel, counters))
    t2, it = time.perf_counter(), np.flatnonzero(route == _T)
    if it.size:
        uniq, group = np.unique(
            plan.node_counts[it].astype(np.int64), axis=0, return_inverse=True)
        for g, key in enumerate(uniq):
            counts = tuple(int(key[d]) for d in range(dim))
            run_chunks(it[group.ravel() == g],
                       max(1, 4_000_000 // math.prod(counts)),
                       lambda pts, cc=counts: _rows_tensor_nd(
                           pts, cc, setup, channel, counters))
    t3 = time.perf_counter()
    return {
        **{f"rows_{r}": int(np.sum(route == c)) for c, r in enumerate(ROUTE_NAMES)},
        **{k: getattr(counters, k) for k in (
            "faces_recurrence", "faces_semianalytic", "faces_skipped",
            "max_face_nodes", "max_row_nodes")},
        "seconds_identity": t1 - t0, "seconds_tensor": t3 - t2,
        ("seconds_strip" if dim == 2 else "seconds_slab"): t2 - t1,
    }


def evaluate_rows(
    xi: np.ndarray, setup: RouteSetup, plan: RoutePlan,
    channel: HomogeneousChannel, region: SourceRegion,
    on_rows: Callable[[np.ndarray, np.ndarray], None], *, identity_chunk: int = 512,
) -> dict[str, float | int]:
    """Evaluate every 3D row of *xi* by its planned route."""
    return _evaluate_rows_nd(
        3, xi, setup, plan, channel, region, on_rows, identity_chunk)
