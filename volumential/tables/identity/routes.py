# SPDX-License-Identifier: MIT
"""Route planning and row evaluation for the identity table builder.

A *row* is every source mode's integral at one target: ``q^3`` numbers.  Each
row is computed by one of three routes, chosen per row:

``V`` (identity)
    Edge, face and volume moments by the recurrences of
    :mod:`volumential.tables.identity.channels`, then the change of basis
    from Legendre coefficients to the cardinal functions in all three axes.
    Its rounding error grows like the homogeneous growth of the Legendre
    recurrence at the target, ``g_V = prod_k max(1, |P_{q-1}(xi_k)|)``, so it
    is admissible only where ``g_V`` is at most the threshold ``tau``.
``S_k`` (slab along axis ``k``)
    Gauss-Legendre in axis ``k``; at each node a face problem in the plane
    (recurrence or semi-analytic), then the cardinal functions in axis ``k``
    directly and the change of basis in the other two.
``T`` (tensor)
    Tensor Gauss-Legendre in all three axes with the cardinal functions
    evaluated directly; for targets far from the box.

A Gauss axis needs ``m_k`` nodes, from the Bernstein ellipse through the
integrand's nearest complex singularity.  ``S_k`` is admissible when ``m_k``
is at most the row node cap and ``T`` when all three are.  Among the
admissible routes the one with the least counted cost is taken.

The node caps are a budget, not a limit.  Every row is first planned within
the budget (``8 q + 32`` nodes per row axis and ``32 q`` per semi-analytic
face by default); a row with no admissible route within it is planned again
with as many nodes as it needs, up to the configuration's ``node_ceiling``.
So a row that has a route within the budget always takes that route, and
only the rows that need more nodes use more.  A row with no admissible route
even then, or a semi-analytic face needing more nodes than its row's limit,
is refused with :class:`IdentityRouteError`: there is no fallback.  A node
cap set explicitly in :class:`IdentityBuildConfig` is a hard limit for its
own count (the row axis or the face) instead; a count whose cap is unset
stays a budget.

The threshold is ``tau = min(cap, max(1, eps / (u A^3 kappa)))``: ``eps`` the
error target relative to the table's scale, ``u`` the unit roundoff, ``A``
the per-axis max-norm amplification of the change of basis (cubed for the
three axes) and ``kappa`` the ratio of the magnitude of the box's centre
potential to the table's scale.  At small orders the uncapped
value is in the thousands, which lets the identity run where its growth costs
digits; the cap (default 100) keeps those rows on the quadrature routes.

A gradient table (a channel with a target derivative) is planned as its
potential is, on a quarter of the potential's threshold (at least one), and
uses the pieces of
:mod:`volumential.tables.identity.gradients`: on ``V`` rows the Legendre
derivative of the potential's moments, on ``S_k`` rows the cardinal
differentiation of the potential's slab row, on ``T`` rows Gauss quadrature
of the derivative kernel.  The two faces normal to the derivative axis enter
those rows with weight one, so ``V`` and ``S_k`` are admissible only where
those faces are too.  The biharmonic's slab rows differentiate nothing: its
derivative kernel is ``-(u_k - xi_k) / r``, the ``1/r`` kernel times a linear
factor, so they take the ``1/r`` face moments, one degree more of them where
the factor varies in the slices, and need no end faces.

A second derivative of the biharmonic
(:mod:`volumential.tables.identity.second_derivatives`) is a homogeneous kernel
of its own and is planned on the full threshold of the potential whose volume
recurrence it shares, ``1/r`` in 3D and ``log r`` in 2D.  Its face moments
depend on the face's orientation.  They take the semi-analytic rule wherever
that is within the budget of nodes, and the recurrence only for a face too
close to the target for it.  A third derivative
(:mod:`volumential.tables.identity.third_derivatives`) is planned the same way.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
from volumential.tables.identity.channels import HomogeneousChannel
from volumential.tables.identity.gradients import (
    cardinal_derivative_matrix,
    cardinal_end_values,
    gradient_face_rule,
    gradient_from_value_rows,
    gradient_threshold,
    offset_channel_of,
    offset_face_moments,
    target_derivative_of,
    tensor_gradient_kernel,
    value_channel,
)
from volumential.tables.identity.legendre import (
    cardinal_change_of_basis,
    change_of_basis_amplification,
    gauss_node_count,
    gauss_rule,
    legendre_growth,
)
from volumential.tables.identity.region import SourceRegion


__all__ = [
    "ROUTE_NAMES",
    "IdentityBuildConfig",
    "IdentityRouteError",
    "RoutePlan",
    "RouteSetup",
    "evaluate_rows",
    "make_route_setup",
    "plan_routes",
]

#: Route names, in the order of the route codes of :class:`RoutePlan`.
ROUTE_NAMES = ("V", "S0", "S1", "S2", "T")

_UNIT_ROUNDOFF = 2.0**-53

#: A Gauss-Legendre rule, which maps a count to its nodes and weights.
GaussRule = Callable[[int], tuple[np.ndarray, np.ndarray]]

# The far corner of a coarser neighbour across a corner of the source box, in
# the reference frame (the box is [-1, 1]^d, the neighbour [1, 5]^d).
_FAR_CORNER = 5.0

# Counted operation weights of the cost model: one per add or multiply, 8 per
# division or square root, 40 per elementary function call.
_W_DIV = 8
_W_ELEM = 40
_MILLER_DEPTH_ESTIMATE = 25

# what a refusal suggests
_RAISE_HINT = ("raise node_ceiling in IdentityBuildConfig, or its row_node_cap "
               "and face_node_cap where they are set")


class IdentityRouteError(RuntimeError):
    """Raised when a row, or a face of a row, has no admissible route.

    The builder refuses the whole table rather than fall back to a route that
    is outside its accuracy guarantee.  Raising the ``node_ceiling`` of
    :class:`IdentityBuildConfig` (or its explicit node caps, where set) admits
    more rows to the quadrature routes.
    """


def _is_positive_integer(val: Any) -> bool:
    """Whether *val* is a positive integer value (not a bool, NaN or inf)."""
    if isinstance(val, bool):
        return False
    try:
        return int(val) == val and val >= 1
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(frozen=True)
class IdentityBuildConfig:
    """Settings of the identity table builder.

    :attr route_threshold_cap: largest admissible growth ``tau`` of the
        identity route; caps the threshold at small orders.
    :attr error_target: the rounding error the threshold is set for, relative
        to the table's scale.
    :attr quadrature_tolerance: the Gauss truncation error the node counts
        are chosen for, relative.
    :attr row_node_cap: most Gauss nodes per axis of a slab or tensor row, a
        hard limit; ``None`` (the default) means a budget of ``8 q + 32``
        that a row exceeds only if it has no admissible route within it, up
        to *node_ceiling*.
    :attr face_node_cap: most Gauss nodes of a semi-analytic face, a hard
        limit; ``None`` (the default) means a budget of ``32 q`` that the
        faces of a row exceed only if the row has no admissible route within
        it, up to *node_ceiling*.
    :attr max_q_order: highest order accepted, a positive integer.  The
        default 24 covers tested orders up to 24; a higher value is accepted,
        and rows without an admissible route are still refused.
    :attr node_ceiling: most Gauss nodes per row axis or semi-analytic face
        that a row beyond the budget may use, a positive integer; a row that
        needs more is refused, naming the counts it needs.  It also bounds
        the budget.  It does not apply where the caps are set explicitly.
        The default, 2048, is the smallest power of two at least four times
        the largest count a row of a supported kernel was measured to need
        at orders up to 24 (329 nodes, on a face of a 3D gradient row).
    """

    route_threshold_cap: float = 100.0
    error_target: float = 1e-11
    quadrature_tolerance: float = 1e-17
    row_node_cap: int | None = None
    face_node_cap: int | None = None
    max_q_order: int = 24
    node_ceiling: int = 2048

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name in ("route_threshold_cap", "error_target"):
            val = getattr(self, name)
            if not (math.isfinite(val) and val > 0):
                raise ValueError(f"{name} must be positive and finite, got {val!r}")
        if self.route_threshold_cap < 1.0:
            raise ValueError("route_threshold_cap must be at least 1")
        tol = self.quadrature_tolerance
        if not (math.isfinite(tol) and 0.0 < tol < 1.0):
            raise ValueError(f"quadrature_tolerance must be in (0, 1), got {tol!r}")
        for name in ("row_node_cap", "face_node_cap"):
            val = getattr(self, name)
            if val is not None and not _is_positive_integer(val):
                raise ValueError(
                    f"{name} must be a positive integer or None, got {val!r}")
        if not _is_positive_integer(self.max_q_order):
            raise ValueError(
                f"max_q_order must be a positive integer, got {self.max_q_order!r}")
        if not _is_positive_integer(self.node_ceiling):
            raise ValueError(
                "node_ceiling must be a positive integer, got "
                f"{self.node_ceiling!r}")

    def row_cap(self, q_order: int) -> int:
        """Gauss nodes per axis of a slab or tensor row within the budget.

        The explicit ``row_node_cap``, else ``8 q + 32`` (at most
        ``node_ceiling``).
        """
        if self.row_node_cap is not None:
            return int(self.row_node_cap)
        return min(8 * q_order + 32, int(self.node_ceiling))

    def face_cap(self, q_order: int) -> int:
        """Gauss nodes of a semi-analytic face within the budget.

        The explicit ``face_node_cap``, else ``32 q`` (at most
        ``node_ceiling``).
        """
        if self.face_node_cap is not None:
            return int(self.face_node_cap)
        return min(32 * q_order, int(self.node_ceiling))

    def row_limit(self, q_order: int) -> int:
        """Most Gauss nodes per axis of a row beyond the budget.

        The explicit ``row_node_cap``, else ``node_ceiling``.
        """
        if self.row_node_cap is not None:
            return int(self.row_node_cap)
        return max(self.row_cap(q_order), int(self.node_ceiling))

    def face_limit(self, q_order: int) -> int:
        """Most Gauss nodes of a semi-analytic face of a row beyond the budget.

        The explicit ``face_node_cap``, else ``node_ceiling``.
        """
        if self.face_node_cap is not None:
            return int(self.face_node_cap)
        return max(self.face_cap(q_order), int(self.node_ceiling))


@dataclass(frozen=True)
class RouteSetup:
    """Per-order quantities shared by every row of a build.

    :attr q_order: the order ``q`` (nodes per axis).
    :attr nodes: the ``q`` cardinal nodes in the reference frame.
    :attr change_of_basis: ``c`` with ``l_j = sum_k c[j, k] P_k``.
    :attr amplification: max-norm amplification of ``c`` per axis.
    :attr center_potential: the channel's potential of the unit-density
        reference box at its centre.
    :attr table_scale: the largest entry of the unit-box table, from the
        rows :func:`make_route_setup` evaluates; the scale the error target
        is relative to.
    :attr threshold_uncapped: ``max(1, eps / (u A^3 kappa))``.
    :attr threshold: the threshold in force, the uncapped one capped.
    :attr row_node_cap: most Gauss nodes per axis of a quadrature row
        within the budget.
    :attr face_node_cap: most Gauss nodes of a semi-analytic face within the
        budget.
    :attr quadrature_tolerance: Gauss truncation target of the node counts.
    :attr target_derivative: the target axis a 3D gradient table
        differentiates along, or ``None`` for the potential (the 2D routes
        read the axis from their channel and leave this ``None``).
    :attr slab_order: moments per in-face axis of a slab's slices; ``None``
        means *q_order*.  One more for a gradient whose slab rows multiply
        the slices' moments by the offset along the derivative axis.
    :attr closed_face_nodes: a face takes the semi-analytic rule wherever that
        needs at most this many nodes, and only otherwise the recurrence,
        where it is stable; ``None`` (a table whose recurrences do not
        differentiate) means the recurrence wherever it is stable.
    :attr row_node_limit: most Gauss nodes per axis of a row that has no
        admissible route within the budget; ``None`` means *row_node_cap*,
        that is, no second plan.
    :attr face_node_limit: most Gauss nodes of a semi-analytic face of such
        a row; ``None`` means *face_node_cap*.
    :attr exact_node_count: for a polynomial kernel, the Gauss nodes per axis
        that integrate it exactly against every cardinal function: every row
        takes the tensor route with that many.  ``None`` for any other kernel.
    """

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
        """Most Gauss nodes per axis of any row: the limit, else the cap."""
        if self.row_node_limit is None:
            return self.row_node_cap
        return max(self.row_node_cap, self.row_node_limit)

    def face_limit(self) -> int:
        """Most Gauss nodes of any semi-analytic face: the limit, else the cap."""
        if self.face_node_limit is None:
            return self.face_node_cap
        return max(self.face_node_cap, self.face_node_limit)

    def widened(self) -> RouteSetup:
        """This setup with the limits as its caps, for rows beyond the budget."""
        return replace(self, row_node_cap=self.row_limit(),
                       face_node_cap=self.face_limit())


@dataclass(frozen=True)
class RoutePlan:
    """The route of every row of a batch of targets.

    :attr route: route code per row, an index into :data:`ROUTE_NAMES`.
    :attr node_counts: Gauss node counts ``m_k`` per row and axis (float,
        ``inf`` where an axis cannot be integrated by Gauss).
    :attr growth: the identity's growth indicator ``g_V`` per row.
    :attr cost: counted cost per row and route (``inf`` if inadmissible).
    :attr beyond_budget: per row, whether it was planned beyond the node
        budget (it has no admissible route within it); ``None`` for a plan
        made without that information.
    """

    route: np.ndarray
    node_counts: np.ndarray
    growth: np.ndarray
    cost: np.ndarray
    beyond_budget: np.ndarray | None = None


@dataclass
class _Counters:
    """Work counted during an evaluation, for the build certificate."""

    faces_recurrence: int = 0
    faces_semianalytic: int = 0
    faces_skipped: int = 0
    max_face_nodes: int = 0
    max_row_nodes: int = 0


# {{{ cost model


def _edge_cost(n_moments: int, n: int, with_distance: bool) -> float:
    cost = 2 * _W_DIV + 6 + 4 * _W_DIV + 6 + _W_ELEM + 2 + _W_DIV + 2
    cost += 11 * n_moments
    if with_distance:
        cost += 8 + 7 * (n + 1) + 3 * n
    return cost + 12 * _MILLER_DEPTH_ESTIMATE


def _face_recurrence_cost(n: int) -> float:
    return (4 * _edge_cost(n + 2, n, True) + 4 * _W_ELEM + 9 * _W_DIV + 40
            + 28 * n * n)


def _face_semianalytic_cost(n: int, m: np.ndarray) -> np.ndarray:
    return m * _edge_cost(n, n, False) + 2 * m * n * n + 4 * m


# }}}


# {{{ geometry of the decisions


def _row_node_counts(xi: np.ndarray, n: int, tol: float) -> np.ndarray:
    """``m_k`` per row: ``z_k = |xi_k| + i D_k``, ``D_k`` the in-plane distance."""
    d = np.maximum(0.0, np.abs(xi) - 1.0)
    out = np.empty(xi.shape)
    for k in range(3):
        others = [j for j in range(3) if j != k]
        dk = np.sqrt(d[:, others[0]] ** 2 + d[:, others[1]] ** 2)
        out[:, k] = gauss_node_count(np.abs(xi[:, k]) + 1j * dk, n, tol)
    return out


def _semianalytic_choice(
    h: np.ndarray, e0: np.ndarray, e1: np.ndarray, n: int, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss axis (0 or 1) and node count of a semi-analytic face."""
    d0 = np.maximum(0.0, np.abs(e0) - 1.0)
    d1 = np.maximum(0.0, np.abs(e1) - 1.0)
    m0 = gauss_node_count(e0 + 1j * np.sqrt(h * h + d1 * d1), n, tol)
    m1 = gauss_node_count(e1 + 1j * np.sqrt(h * h + d0 * d0), n, tol)
    axis = np.where(m0 <= m1, 0, 1)
    return axis, np.minimum(m0, m1)


def _identity_face_growth(
    xi: np.ndarray, n: int, k: int, h: np.ndarray, e0: np.ndarray,
    e1: np.ndarray,
) -> np.ndarray:
    """Growth of a face recurrence chained with the volume's, per row."""
    ah = np.abs(h)
    g0 = np.maximum(legendre_growth(e0 + 1j * ah, n), legendre_growth(np.abs(e0), n))
    g1 = np.maximum(legendre_growth(e1 + 1j * ah, n), legendre_growth(np.abs(e1), n))
    return ah * legendre_growth(np.abs(xi[:, k]), n) * g0 * g1


def _slab_face_growth(
    h: np.ndarray, e0: np.ndarray, e1: np.ndarray, n: int
) -> np.ndarray:
    ah = np.abs(h)
    return legendre_growth(e0 + 1j * ah, n) * legendre_growth(e1 + 1j * ah, n)


def _face_channel(channel: Any, normal_axis: int) -> Any:
    """The channel of the face moments on faces normal to *normal_axis*."""
    oriented = getattr(channel, "face_channel", None)
    return channel if oriented is None else oriented(normal_axis)


def _recurrence_faces(
    stable: np.ndarray, m_face: np.ndarray, setup: RouteSetup
) -> np.ndarray:
    """Which faces take the recurrence, of those it is *stable* for."""
    if setup.closed_face_nodes is None:
        return stable
    return stable & (m_face > setup.closed_face_nodes)


def _face_geometry(
    xi: np.ndarray, region: SourceRegion
) -> list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for face in region.faces():
        k = face.normal_axis
        a, b = face.in_face_axes
        out.append((k, face.side, face.side - xi[:, k], xi[:, a], xi[:, b]))
    return out


def _slab_slices(
    xi: np.ndarray, k: int, m: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heights and in-face targets of the *m* Gauss slices of slab *k*."""
    others = [j for j in range(3) if j != k]
    n_rows = xi.shape[0]
    u, _ = gauss_rule(m)
    h = (u[:, None] - xi[None, :, k]).ravel()
    e0 = np.broadcast_to(xi[None, :, others[0]], (m, n_rows)).ravel()
    e1 = np.broadcast_to(xi[None, :, others[1]], (m, n_rows)).ravel()
    return h, e0, e1


def _slab_slices_admissible(
    xi: np.ndarray, k: int, counts: np.ndarray, setup: RouteSetup
) -> np.ndarray:
    """Per row: every slice of slab *k* with its node count is admissible.

    The same decision :func:`_rows_slab` and :func:`_solve_faces` make: a
    slice by the recurrence where its growth is within the threshold, else
    semi-analytic within the face cap.
    """
    n = setup.slab_order or setup.q_order
    ok = np.zeros(xi.shape[0], dtype=bool)
    mk = counts.astype(np.int64)
    for m in np.unique(mk):
        sel = np.flatnonzero(mk == m)
        h, e0, e1 = _slab_slices(xi[sel], k, int(m))
        rec = _slab_face_growth(h, e0, e1, n) <= setup.threshold
        _, m_face = _semianalytic_choice(h, e0, e1, n, setup.quadrature_tolerance)
        slice_ok = rec | (m_face <= setup.face_node_cap)
        ok[sel] = np.all(slice_ok.reshape(int(m), sel.size), axis=0)
    return ok


def _end_faces_admissible(xi: np.ndarray, setup: RouteSetup) -> np.ndarray:
    """Per row: both faces normal to the derivative axis are admissible.

    A gradient's slab row needs those two faces with weight one, solved by
    the slab rule (:func:`~volumential.tables.identity.gradients.
    gradient_face_rule`), or semi-analytically within the face cap.  A
    gradient with its own :attr:`RouteSetup.slab_order` does not use them.
    """
    axis = setup.target_derivative
    ok = np.ones(xi.shape[0], dtype=bool)
    if axis is None or setup.slab_order is not None:
        return ok
    n = setup.q_order
    others = [j for j in range(3) if j != axis]
    for side in (1.0, -1.0):
        h = side - xi[:, axis]
        e0, e1 = xi[:, others[0]], xi[:, others[1]]
        rec = gradient_face_rule(np.ones(h.size, dtype=bool), h, e0, e1, n,
                                 setup.threshold)
        _, m_face = _semianalytic_choice(h, e0, e1, n, setup.quadrature_tolerance)
        ok &= rec | (m_face <= setup.face_node_cap)
    return ok


# }}}


# {{{ setup and plan


def _resolve_nodes_and_basis(
    q_order: int, nodes: np.ndarray | None
) -> tuple[int, np.ndarray, np.ndarray, float]:
    """Validate cardinal nodes and compute their Legendre change of basis."""
    n = int(q_order)
    pts = (
        np.polynomial.legendre.leggauss(n)[0]
        if nodes is None
        else np.asarray(nodes, dtype=np.float64)
    )
    if pts.shape != (n,):
        raise ValueError(f"expected {n} nodes, got shape {pts.shape}")
    c = cardinal_change_of_basis(pts)
    return n, pts, c, change_of_basis_amplification(c)


def _provisional_route_setup(
    n: int,
    nodes: np.ndarray,
    c: np.ndarray,
    amp: float,
    center_potential: float,
    config: IdentityBuildConfig,
) -> RouteSetup:
    """Build a provisional :class:`RouteSetup` with threshold 1 for scale probes."""
    return RouteSetup(
        q_order=n,
        nodes=nodes,
        change_of_basis=c,
        amplification=amp,
        center_potential=center_potential,
        table_scale=float("nan"),
        threshold_uncapped=1.0,
        threshold=1.0,
        row_node_cap=config.row_cap(n),
        face_node_cap=config.face_cap(n),
        quadrature_tolerance=config.quadrature_tolerance,
        row_node_limit=config.row_limit(n),
        face_node_limit=config.face_limit(n),
    )


def _polynomial_route_setup(
    provisional: RouteSetup, channel: Any, evaluate: Callable[..., np.ndarray]
) -> RouteSetup:
    """The setup of a kernel that is a polynomial, for the routes of 2D and 3D.

    Its rows need no threshold: the Gauss rule is exact for them.  The table
    scale is the largest entry of the rows at the box centre and at the far
    corner of a coarser neighbour.

    :arg evaluate: the tensor route of the dimension.
    :raises IdentityRouteError: if the exact rule needs more nodes per axis than
        the setup's row node limit.
    """
    # a cardinal function has degree q - 1, and m nodes are exact to 2 m - 1
    count = (provisional.q_order + channel.exact_degree) // 2 + 1
    limit = provisional.row_limit()
    if count > limit:
        raise IdentityRouteError(
            f"the exact rule of a polynomial kernel of degree "
            f"{channel.exact_degree} at q = {provisional.q_order} needs {count} "
            f"Gauss nodes per axis, over the row node limit {limit}; "
            f"{_RAISE_HINT}")
    setup = replace(provisional, exact_node_count=count)
    targets = np.array([[0.0] * channel.dim, [_FAR_CORNER] * channel.dim])
    rows = evaluate(targets, (count,) * channel.dim, setup, channel, _Counters())
    return replace(setup, table_scale=0.5 ** (channel.dim + channel.degree)
                   * float(np.max(np.abs(rows))))


def _polynomial_plan(x: np.ndarray, setup: RouteSetup) -> RoutePlan:
    """The plan of a polynomial kernel: the exact tensor rule for every row."""
    count = setup.exact_node_count
    assert count is not None
    n_rows, dim = x.shape
    cost = np.full((n_rows, len(ROUTE_NAMES)), np.inf)
    cost[:, 4] = float(count) ** dim * (2 * setup.q_order + 14)
    return RoutePlan(
        route=np.full(n_rows, 4, dtype=np.int8),
        node_counts=np.full((n_rows, dim), float(count)),
        growth=np.prod(legendre_growth(np.abs(x), setup.q_order), axis=1),
        cost=cost, beyond_budget=np.zeros(n_rows, dtype=bool))


def _node_tolerance(channel: Any, config: IdentityBuildConfig) -> float:
    """The truncation target the node counts of *channel*'s rows are set for.

    The count takes the kernel to be of one size on the Bernstein ellipse
    through its singularity.  ``r^p`` grows there, by up to about 2 per power
    over its largest value on the box; for the powers above those of the
    Laplace and biharmonic kernels the target is lowered by that.
    """
    biharmonic = 1 if channel.dim == 3 else 2
    return config.quadrature_tolerance * 0.5 ** max(0, channel.degree - biharmonic)


def _build_eval_stats(
    route: np.ndarray, counters: _Counters, **timings: float
) -> dict[str, float | int]:
    """Assemble route counts, face/node counters, and timings for a certificate."""
    stats: dict[str, float | int] = {
        f"rows_{name}": int(np.sum(route == code))
        for code, name in enumerate(ROUTE_NAMES)
    }
    stats.update(
        faces_recurrence=counters.faces_recurrence,
        faces_semianalytic=counters.faces_semianalytic,
        faces_skipped=counters.faces_skipped,
        max_face_nodes=counters.max_face_nodes,
        max_row_nodes=counters.max_row_nodes,
        **timings,
    )
    return stats


def make_route_setup(
    q_order: int,
    channel: HomogeneousChannel,
    region: SourceRegion,
    config: IdentityBuildConfig,
    nodes: np.ndarray | None = None,
) -> RouteSetup:
    """Per-order setup: change of basis, table scale and the threshold.

    The table scale is taken from the table itself: the largest entry of the
    row at the node nearest the box centre, computed by the identity route
    with every face semi-analytic (a computation whose stability does not
    depend on the threshold).  For a kernel that decays with the distance
    that row holds the table's largest entries.  For a kernel that grows
    with it (positive degree, such as the biharmonic ``r``) they lie at the
    far end of the 2:1 neighbourhood instead: there the scale is the largest
    entry of the rows at the centre and at the far corner of a coarser
    neighbour across a corner of the box, ``(5, 5, 5)`` in the reference
    frame, whose row is taken by tensor Gauss quadrature (the identity's
    growth there is far beyond any threshold).

    A gradient channel takes the threshold of its potential, divided by
    :data:`~volumential.tables.identity.gradients.GRADIENT_THRESHOLD_DIVISOR`
    (before and after the cap) and at least one.  Its table
    scale, which only the certificate records, is the largest entry of its
    rows at every node of the box and at the 26 points of ``{-1, 0, 1}^3``
    other than the centre (face centres, edge midpoints, corners), taken by
    their planned routes: the gradient vanishes at the centre.  Where the
    potential grows with the distance, the far corner and the far point
    along the derivative axis join them.

    :arg nodes: the cardinal nodes in the reference frame; the Gauss-Legendre
        nodes of order *q_order* by default.
    """
    n, pts, c, amp = _resolve_nodes_and_basis(q_order, nodes)
    axis = target_derivative_of(channel)
    potential = getattr(channel, "threshold_channel", None)
    if potential is not None:
        value = make_route_setup(n, potential, region, config, nodes=pts)
        setup = replace(
            value, center_potential=channel.center_potential,
            closed_face_nodes=(config.face_cap(n) if getattr(
                channel, "prefers_closed_faces", True) else None))
        targets = _box_targets(pts)
        if getattr(channel, "has_parity", False):
            # the other rows are mirror images
            targets = targets[np.all(targets > -0.5 / n**2, axis=1)]
        if channel.degree >= 0:
            # the largest values are far from the box
            targets = np.concatenate(
                [targets, _FAR_CORNER * np.eye(3), np.full((1, 3), _FAR_CORNER)])
        return _with_scale_of_rows(setup, channel, region, targets)
    if axis is not None:
        value = make_route_setup(
            n, value_channel(channel), region, config, nodes=pts
        )
        return _gradient_route_setup(value, axis, channel, region)
    j_center = channel.center_potential
    provisional = replace(
        _provisional_route_setup(n, pts, c, amp, j_center, config),
        quadrature_tolerance=_node_tolerance(channel, config))
    if hasattr(channel, "exact_degree"):
        return _polynomial_route_setup(provisional, channel, _rows_tensor)
    mid = int(np.argmin(np.abs(pts)))
    center_target = pts[[mid, mid, mid]][None, :]
    row = _rows_identity(
        center_target,
        provisional,
        channel,
        region,
        _Counters(),
        all_semianalytic=True,
    )
    largest = float(np.max(np.abs(row)))
    if channel.degree > 0:
        far = np.full((1, 3), _FAR_CORNER)
        counts = _row_node_counts(far, n, provisional.quadrature_tolerance)[0]
        far_row = _rows_tensor(
            far, (int(counts[0]), int(counts[1]), int(counts[2])),
            provisional, channel, _Counters(),
        )
        largest = max(largest, float(np.max(np.abs(far_row))))
    unit = 0.5 ** (channel.dim + channel.degree)
    table_scale = unit * largest
    kappa = unit * abs(j_center) / table_scale
    uncapped = max(1.0, config.error_target / (_UNIT_ROUNDOFF * amp**3 * kappa))
    return replace(
        provisional,
        table_scale=table_scale,
        threshold_uncapped=uncapped,
        threshold=min(config.route_threshold_cap, uncapped),
    )


def _gradient_route_setup(
    value: RouteSetup,
    axis: int,
    channel: HomogeneousChannel,
    region: SourceRegion,
) -> RouteSetup:
    """The setup of a gradient channel from its potential's setup."""
    nodes, n = value.nodes, value.q_order
    setup = replace(
        value, center_potential=channel.center_potential, target_derivative=axis,
        threshold_uncapped=gradient_threshold(value.threshold_uncapped),
        threshold=gradient_threshold(value.threshold),
        slab_order=None if offset_channel_of(channel) is None else n + 1)
    targets = _box_targets(nodes)
    if value_channel(channel).degree > 0:
        far = np.full((2, 3), _FAR_CORNER)
        far[1] = np.where(np.arange(3) == axis, _FAR_CORNER, 0.0)
        targets = np.concatenate([targets, far])
    return _with_scale_of_rows(setup, channel, region, targets)


def _box_targets(nodes: np.ndarray) -> np.ndarray:
    """Every node of the box, and its face centres, edge midpoints and corners."""
    grid = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1)
    rim = np.array([p for p in itertools.product((-1.0, 0.0, 1.0), repeat=3)
                    if p != (0.0, 0.0, 0.0)])
    return np.concatenate([grid.reshape(-1, 3), rim])


def _with_scale_of_rows(
    setup: RouteSetup,
    channel: HomogeneousChannel,
    region: SourceRegion,
    targets: np.ndarray,
) -> RouteSetup:
    """*setup* with the largest entry of the rows at *targets* as table scale."""
    largest = [0.0]

    def keep(_idx: np.ndarray, rows: np.ndarray) -> None:
        largest[0] = max(largest[0], float(np.max(np.abs(rows))))

    plan = plan_routes(targets, setup, region)
    own = getattr(channel, "evaluate_rows", None)
    if own is not None:
        own(targets, setup, plan, keep)
    else:
        evaluate_rows(targets, setup, plan, channel, region, keep)
    # entries of the unit box: one reference unit is half a box width
    unit = 0.5 ** (channel.dim + channel.degree)
    return replace(setup, table_scale=unit * largest[0])


def plan_routes(
    xi: np.ndarray, setup: RouteSetup, region: SourceRegion
) -> RoutePlan:
    """Choose a route for every target of *xi* (shape ``(T, 3)``, reference).

    Every row is planned within the setup's node caps (the budget); the rows
    with no admissible route there are planned again with the caps raised to
    the setup's limits (:meth:`RouteSetup.widened`) and marked in
    :attr:`RoutePlan.beyond_budget`.  Rows are planned independently, so a
    row's route does not depend on the other targets of *xi*.

    :raises IdentityRouteError: if some row has no admissible route within
        the limits; the message names the first such target, its node counts
        and the limits.
    """
    x = np.asarray(xi, dtype=np.float64)
    if setup.exact_node_count is not None:
        return _polynomial_plan(x, setup)
    plan = _plan_within(x, setup, region)
    refused = np.asarray(~np.isfinite(plan.cost).any(axis=1))
    beyond = np.zeros(x.shape[0], dtype=bool)
    wide = setup.widened()
    if np.any(refused) and (wide.row_node_cap > setup.row_node_cap
                            or wide.face_node_cap > setup.face_node_cap):
        idx = np.flatnonzero(refused)
        second = _plan_within(x[idx], wide, region)
        plan.route[idx] = second.route
        plan.cost[idx] = second.cost
        beyond[idx] = np.isfinite(second.cost).any(axis=1)
        refused[idx] = ~beyond[idx]
    if np.any(refused):
        raise IdentityRouteError(_refusal_message(x, plan, refused, setup, region))
    return replace(plan, beyond_budget=beyond)


def _slab_face_need(
    x: np.ndarray, k: int, m: int, setup: RouteSetup
) -> float:
    """Most semi-analytic face nodes a slice of slab *k* of the row *x* needs."""
    n = setup.slab_order or setup.q_order
    h, e0, e1 = _slab_slices(x[None, :], k, m)
    rec = _slab_face_growth(h, e0, e1, n) <= setup.threshold
    _, m_face = _semianalytic_choice(h, e0, e1, n, setup.quadrature_tolerance)
    need = m_face[~rec]
    return float(need.max()) if need.size else 0.0


def _refusal_message(
    x: np.ndarray,
    plan: RoutePlan,
    refused: np.ndarray,
    setup: RouteSetup,
    region: SourceRegion,
) -> str:
    """What a refused row needs: its target, node counts and the limits."""
    n = setup.q_order
    i = int(np.flatnonzero(refused)[0])
    counts = plan.node_counts[i]
    wide = setup.widened()
    needs = []
    for k in range(3):
        if np.isfinite(counts[k]) and counts[k] <= wide.row_node_cap:
            face = _slab_face_need(x[i], k, int(counts[k]), wide)
            needs.append(f"slab {k}: faces of {face:g} nodes")
    slabs = ""
    if needs:
        slabs = f"; the slabs within the row limit need {', '.join(needs)}"
    return (
        f"{int(refused.sum())} of {x.shape[0]} rows have no admissible route "
        f"at q = {n}; first: target {x[i].tolist()} (reference frame), "
        f"identity growth {plan.growth[i]:.3g} > threshold {setup.threshold:.3g}, "
        f"Gauss node counts {counts.tolist()} against the row node limit "
        f"{wide.row_node_cap} (face node limit {wide.face_node_cap}){slabs}; "
        f"{_RAISE_HINT}"
    )


def _plan_within(
    x: np.ndarray, setup: RouteSetup, region: SourceRegion
) -> RoutePlan:
    """The cheapest route of every row within the setup's node caps.

    A row with no admissible route has an infinite cost in every column.
    """
    n = setup.q_order
    tau = setup.threshold
    tol = setup.quadrature_tolerance
    n_rows = x.shape[0]
    growth = np.prod(legendre_growth(np.abs(x), n), axis=1)
    counts = _row_node_counts(x, n, tol)
    cost = np.full((n_rows, len(ROUTE_NAMES)), np.inf)

    # V
    cost_v = np.full(n_rows, 30.0 * n**3 + 6.0 * n**4)
    faces_ok = np.ones(n_rows, dtype=bool)
    rec_cost = _face_recurrence_cost(n)
    axis = setup.target_derivative
    for k, _side, h, e0, e1 in _face_geometry(x, region):
        live = h != 0.0
        rec = _identity_face_growth(x, n, k, h, e0, e1) <= tau
        if k == axis:
            # with weight one, also in their plane
            live = np.ones(n_rows, dtype=bool)
            rec = gradient_face_rule(rec, h, e0, e1, n, tau)
        _, m_face = _semianalytic_choice(h, e0, e1, n, tol)
        semi_ok = m_face <= setup.face_node_cap
        faces_ok &= ~live | rec | semi_ok
        m_cost = np.where(np.isfinite(m_face), m_face, setup.face_node_cap)
        face_cost = np.where(_recurrence_faces(rec, m_face, setup), rec_cost,
                             _face_semianalytic_cost(n, m_cost))
        cost_v += np.where(live, face_cost, 0.0)
    cost[:, 0] = np.where((growth <= tau) & faces_ok, cost_v, np.inf)

    # S_k and T
    cap = setup.row_node_cap
    ends_ok = _end_faces_admissible(x, setup)
    for k in range(3):
        mk = counts[:, k]
        cost_s = (mk * rec_cost + 2 * mk * n**3 + 4 * n**4 + 3 * mk * n * n)
        cost[:, 1 + k] = np.where((mk <= cap) & ends_ok, cost_s, np.inf)
    m0, m1, m2 = counts[:, 0], counts[:, 1], counts[:, 2]
    with np.errstate(invalid="ignore"):
        cost_t = (m0 * m1 * m2 * (2 * n + 14) + 2 * m0 * m1 * n * n
                  + 2 * m0 * n**3)
    cost[:, 4] = np.where(np.all(counts <= cap, axis=1), cost_t, np.inf)

    # a slab is admissible only if each of its slices is: by the recurrence,
    # or semi-analytic within the face cap; checked where a slab would win
    route = np.argmin(cost, axis=1)
    while True:
        dropped = False
        for k in range(3):
            rows = np.flatnonzero(route == 1 + k)
            if not rows.size:
                continue
            ok = _slab_slices_admissible(x[rows], k, counts[rows, k], setup)
            if not np.all(ok):
                cost[rows[~ok], 1 + k] = np.inf
                dropped = True
        if not dropped:
            break
        route = np.argmin(cost, axis=1)
    return RoutePlan(route=route.astype(np.int8), node_counts=counts,
                     growth=growth, cost=cost)


# }}}


# {{{ routes


def _to_cardinal(values: np.ndarray, axes: tuple[int, ...], c: np.ndarray):
    """Replace the Legendre axes *axes* of *values* by cardinal ones."""
    out = values
    for ax in axes:
        out = np.moveaxis(np.tensordot(c, out, axes=([1], [ax])), 0, ax)
    return out


def _solve_faces(
    h: np.ndarray,
    e0: np.ndarray,
    e1: np.ndarray,
    recurrence: np.ndarray,
    setup: RouteSetup,
    channel: HomogeneousChannel,
    counters: _Counters,
    n_moments: int | None = None,
) -> np.ndarray:
    """Face moments ``(n, n, N)`` of many face problems, by the chosen method.

    ``n`` is *n_moments*, by default the setup's order.
    """
    n = setup.q_order if n_moments is None else n_moments
    n_faces = h.size
    out = np.empty((n, n, n_faces))
    rec = np.flatnonzero(recurrence)
    for start in range(0, rec.size, 4096):
        ii = rec[start:start + 4096]
        out[:, :, ii] = channel.face_moments_recurrence(h[ii], e0[ii], e1[ii], n)
    counters.faces_recurrence += int(rec.size)
    semi = np.flatnonzero(~recurrence)
    if not semi.size:
        return out
    axis, m = _semianalytic_choice(h[semi], e0[semi], e1[semi], n,
                                   setup.quadrature_tolerance)
    # the planner keeps every face of a row within its tier's cap, and the
    # faces of rows within the budget within the budget
    limit = setup.face_limit()
    if np.any(~(m <= limit)):
        j = int(np.flatnonzero(~(m <= limit))[0])
        raise IdentityRouteError(
            f"a semi-analytic face at q = {n} needs {m[j]:g} Gauss nodes, over "
            f"the face cap {limit} (height {h[semi][j]:.6g}, "
            f"in-face target ({e0[semi][j]:.6g}, {e1[semi][j]:.6g})); "
            f"{_RAISE_HINT}"
        )
    counters.faces_semianalytic += int(semi.size)
    counters.max_face_nodes = max(counters.max_face_nodes, int(m.max()))
    keys = np.column_stack([axis.astype(np.int64), m.astype(np.int64)])
    uniq, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    for g, key in enumerate(uniq):
        sel = semi[group == g]
        gauss_axis, n_nodes = int(key[0]), int(key[1])
        per = max(1, (1 << 22) // max(1, n_nodes * n))
        for start in range(0, sel.size, per):
            ii = sel[start:start + per]
            out[:, :, ii] = channel.face_moments_semianalytic(
                h[ii], e0[ii], e1[ii], n, gauss_axis, n_nodes)
    return out


def _rows_identity(
    xi: np.ndarray,
    setup: RouteSetup,
    channel: HomogeneousChannel,
    region: SourceRegion,
    counters: _Counters,
    *,
    all_semianalytic: bool = False,
) -> np.ndarray:
    """Route V: rows of shape ``(q, q, q, T)`` in the cardinal basis."""
    n = setup.q_order
    n_rows = xi.shape[0]
    axis = setup.target_derivative
    geometry = _face_geometry(xi, region)
    hs, a0s, a1s, recs = [], [], [], []
    for k, _side, h, e0, e1 in geometry:
        if all_semianalytic:
            rec = np.zeros(n_rows, dtype=bool)
        else:
            rec = _identity_face_growth(xi, n, k, h, e0, e1) <= setup.threshold
        if k == axis:
            rec = gradient_face_rule(rec, h, e0, e1, n, setup.threshold)
        if setup.closed_face_nodes is not None:
            _, m_face = _semianalytic_choice(h, e0, e1, n,
                                             setup.quadrature_tolerance)
            rec = _recurrence_faces(rec, m_face, setup)
        hs.append(h)
        a0s.append(e0)
        a1s.append(e1)
        recs.append(rec)
    h_all = np.concatenate(hs)
    needed = h_all != 0.0
    if axis is not None:
        # the faces normal to the derivative axis, also in their plane
        for i, (k, *_rest) in enumerate(geometry):
            if k == axis:
                needed[i * n_rows:(i + 1) * n_rows] = True
    live = np.flatnonzero(needed)
    counters.faces_skipped += int(h_all.size - live.size)
    moments = np.zeros((n, n, h_all.size))
    a0_all, a1_all, rec_all = (np.concatenate(v) for v in (a0s, a1s, recs))
    # one block, or one per face where the moments depend on its orientation
    blocks = [(live, channel)]
    if hasattr(channel, "face_channel"):
        blocks = [(live[live // n_rows == i], _face_channel(channel, k))
                  for i, (k, *_rest) in enumerate(geometry)]
    for sel, face_channel in blocks:
        if sel.size:
            moments[:, :, sel] = _solve_faces(
                h_all[sel], a0_all[sel], a1_all[sel], rec_all[sel], setup,
                face_channel, counters)
    face_values: list[np.ndarray | None] = []
    for i in range(len(geometry)):
        block = moments[:, :, i * n_rows:(i + 1) * n_rows]
        face_values.append(block.reshape(n * n, n_rows))
    vol = channel.volume_moments(xi, region.faces(), face_values, n)
    vol = vol.reshape(n, n, n, n_rows)
    return channel.scale * _to_cardinal(vol, (0, 1, 2), setup.change_of_basis)


def _cardinal_weights(
    setup: RouteSetup, m: int, rule: GaussRule = gauss_rule
) -> np.ndarray:
    """``w_s l_c(u_s)`` at the ``m`` Gauss nodes: shape ``(q, m)``."""
    u, w = rule(m)
    return evaluate_lagrange_basis_1d_all(setup.nodes, u) * w[None, :]


def _rows_slab(
    xi: np.ndarray,
    k: int,
    m: int,
    setup: RouteSetup,
    channel: HomogeneousChannel,
    counters: _Counters,
) -> np.ndarray:
    """Route S_k with *m* Gauss nodes: rows ``(q, q, q, T)``, cardinal."""
    n = setup.q_order
    n_rows = xi.shape[0]
    axis = setup.target_derivative
    offset = offset_channel_of(channel)
    h, e0, e1 = _slab_slices(xi, k, m)
    if offset is None:
        rec = _slab_face_growth(h, e0, e1, n) <= setup.threshold
        if setup.closed_face_nodes is not None:
            _, m_face = _semianalytic_choice(h, e0, e1, n,
                                             setup.quadrature_tolerance)
            rec = _recurrence_faces(rec, m_face, setup)
        moments = _solve_faces(h, e0, e1, rec, setup, _face_channel(channel, k),
                               counters)
    else:
        assert axis is not None
        # the slice's place of the derivative axis; none if normal to it
        place = None if axis == k else axis - (axis > k)
        order = n + (place is not None)
        rec = _slab_face_growth(h, e0, e1, order) <= setup.threshold
        moments = offset_face_moments(
            _solve_faces(h, e0, e1, rec, setup, offset, counters, order),
            place, h if place is None else (e0, e1)[place], n)
    moments = moments.reshape(n, n, m, n_rows)
    partial = np.einsum("cs,abst->cabt", _cardinal_weights(setup, m), moments)
    rows = _to_cardinal(partial, (1, 2), setup.change_of_basis)
    perm = {0: (0, 1, 2, 3), 1: (1, 0, 2, 3), 2: (1, 2, 0, 3)}[k]
    counters.max_row_nodes = max(counters.max_row_nodes, m)
    out = channel.scale * np.transpose(rows, perm)
    if axis is None or offset is not None:
        return out
    return _slab_gradient(out, xi, axis, setup, channel, counters)


def _slab_gradient(
    rows: np.ndarray,
    xi: np.ndarray,
    axis: int,
    setup: RouteSetup,
    channel: HomogeneousChannel,
    counters: _Counters,
) -> np.ndarray:
    """Gradient rows from a slab's potential rows and the two end faces."""
    n = setup.q_order
    others = [j for j in range(3) if j != axis]
    faces = []
    for side in (1.0, -1.0):
        h = side - xi[:, axis]
        e0, e1 = xi[:, others[0]], xi[:, others[1]]
        rec = gradient_face_rule(np.ones(h.size, dtype=bool), h, e0, e1, n,
                                 setup.threshold)
        moments = _solve_faces(h, e0, e1, rec, setup, channel, counters)
        faces.append(channel.scale * _to_cardinal(moments, (0, 1),
                                                  setup.change_of_basis))
    return gradient_from_value_rows(
        rows, axis, faces[0], faces[1], cardinal_derivative_matrix(setup.nodes),
        cardinal_end_values(setup.nodes))


def _rows_tensor(
    xi: np.ndarray,
    counts: tuple[int, int, int],
    setup: RouteSetup,
    channel: HomogeneousChannel,
    counters: _Counters,
    rule: GaussRule = gauss_rule,
) -> np.ndarray:
    """Route T with per-axis counts *counts*: rows ``(q, q, q, T)``, cardinal.

    Counts within the row budget are summed in one block; a row beyond it
    one block of axis-0 nodes at a time, so that its kernel values never
    take more than a few million numbers per row.
    """
    nodes = [rule(m)[0] for m in counts]
    weights = [_cardinal_weights(setup, m, rule) for m in counts]
    axis = setup.target_derivative
    o1 = nodes[1][None, :] - xi[:, 1:2]
    o2 = nodes[2][None, :] - xi[:, 2:3]
    d1, d2 = o1**2, o2**2
    block = (
        max(1, 4_000_000 // (counts[1] * counts[2]))
        if max(counts) > setup.row_node_cap
        else counts[0]
    )
    rows: np.ndarray | None = None
    for start in range(0, counts[0], block):
        sl = slice(start, min(counts[0], start + block))
        u0 = nodes[0][sl]
        o0 = u0[None, :] - xi[:, 0:1]
        d0 = o0**2
        r2 = d0[:, :, None, None] + d1[:, None, :, None] + d2[:, None, None, :]
        directional = getattr(channel, "displacement_kernel", None)
        if directional is not None:
            kern = directional(
                o0[:, :, None, None], o1[:, None, :, None], o2[:, None, None, :], r2)
        elif axis is None:
            kern = channel.kernel(r2)
        else:
            shape = [xi.shape[0], 1, 1, 1]
            shape[1 + axis] = r2.shape[1 + axis]
            axis_nodes = u0 if axis == 0 else nodes[axis]
            offset = (axis_nodes[None, :] - xi[:, axis : axis + 1]).reshape(shape)
            kern = tensor_gradient_kernel(channel, r2, offset)
        part = np.einsum("tijk,ck->tijc", kern, weights[2])
        part = np.einsum("tijc,bj->tibc", part, weights[1])
        contrib = np.einsum("tibc,ai->abct", part, weights[0][:, sl])
        rows = contrib if rows is None else rows + contrib
    assert rows is not None
    counters.max_row_nodes = max(counters.max_row_nodes, *counts)
    return channel.scale * rows


def evaluate_rows(
    xi: np.ndarray,
    setup: RouteSetup,
    plan: RoutePlan,
    channel: HomogeneousChannel,
    region: SourceRegion,
    on_rows: Callable[[np.ndarray, np.ndarray], None],
    *,
    identity_chunk: int = 512,
) -> dict[str, float | int]:
    """Evaluate every row of *xi* by its planned route.

    :arg on_rows: called as ``on_rows(row_indices, values)`` with *values* of
        shape ``(len(row_indices), q^3)`` in Volumential's mode order
        (``a0 q^2 + a1 q + a2``), in the reference frame (multiply by the
        region's length scale to the power ``dim + degree`` for physical
        units).
    :returns: counters for the build certificate.
    """
    x = np.asarray(xi, dtype=np.float64)
    nq = setup.q_order**3
    counters = _Counters()
    route = plan.route

    def emit(idx: np.ndarray, rows: np.ndarray) -> None:
        on_rows(idx, np.ascontiguousarray(np.moveaxis(rows.reshape(nq, -1), 0, 1)))

    t0 = time.perf_counter()
    iv = np.flatnonzero(route == 0)
    for start in range(0, iv.size, identity_chunk):
        ii = iv[start : start + identity_chunk]
        emit(ii, _rows_identity(x[ii], setup, channel, region, counters))
    t1 = time.perf_counter()
    for k in range(3):
        ik = np.flatnonzero(route == 1 + k)
        if not ik.size:
            continue
        mk = plan.node_counts[ik, k].astype(np.int64)
        for m in np.unique(mk):
            sel = ik[mk == m]
            per = max(1, 6000 // int(m))
            for start in range(0, sel.size, per):
                ii = sel[start : start + per]
                emit(ii, _rows_slab(x[ii], k, int(m), setup, channel, counters))
    t2 = time.perf_counter()
    it = np.flatnonzero(route == 4)
    if it.size:
        cnt = plan.node_counts[it].astype(np.int64)
        uniq, group = np.unique(cnt, axis=0, return_inverse=True)
        group = group.ravel()
        for g, key in enumerate(uniq):
            sel = it[group == g]
            counts = (int(key[0]), int(key[1]), int(key[2]))
            per = max(1, 4_000_000 // (counts[0] * counts[1] * counts[2]))
            for start in range(0, sel.size, per):
                ii = sel[start : start + per]
                emit(ii, _rows_tensor(x[ii], counts, setup, channel, counters))
    t3 = time.perf_counter()
    return _build_eval_stats(
        route,
        counters,
        seconds_identity=t1 - t0,
        seconds_slab=t2 - t1,
        seconds_tensor=t3 - t2,
    )


# }}}
