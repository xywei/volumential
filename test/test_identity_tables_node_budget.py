# SPDX-License-Identifier: MIT
"""Tests of the identity routes' node budget, node ceiling and Gauss rules.

The quadrature routes of :mod:`volumential.tables.identity` plan every row
within a node budget (``8 q + 32`` Gauss nodes per row axis, ``32 q`` per
semi-analytic face); a row with no admissible route within it is planned
again with as many nodes as it needs, up to
:attr:`~volumential.tables.identity.routes.IdentityBuildConfig.node_ceiling`.
These tests check

* the settings: the ceiling's default and validation, the budget's numbers
  unchanged, explicit caps as hard limits;
* that a row beyond the budget builds and meets the bars: rows next to a
  corner of the box, against high-precision references (every mode) and the
  closed-form potential and gradient of a cube or square;
* that every row with a route within the budget keeps it: the same route,
  node counts, cost and bits as with the budget as a hard cap;
* the refusals: above the ceiling, with the counts the row needs, and
  nothing registered;
* tensor rows beyond the budget, summed in blocks;
* the Gauss-Legendre rules: NumPy's rule unchanged up to
  :data:`~volumential.tables.identity.legendre.LEGGAUSS_MAX_NODES` nodes,
  and above it nodes and weights to a few units in the last place against
  40-digit rules.
"""

from __future__ import annotations

import csv
import functools
import math
import pathlib
from dataclasses import replace

import numpy as np
import pytest

from volumential.tables.identity import (
    INTERNAL_IDENTITY_KERNELS,
    SUPPORTED_IDENTITY_KERNELS,
    AxisAlignedBox,
    IdentityBuildConfig,
    IdentityRouteError,
    InverseDistanceChannel,
    build_identity_table,
    identity_cardinal_rows,
    layout,
    legendre,
    register_identity_table,
    routes,
)
from volumential.tables.identity.planar_routes import plan_planar_routes


try:
    from test_identity_tables_2d import _square_potential
    from test_identity_tables_gradient3d import _box_potential, _cube_gradient
except ImportError:
    from test.test_identity_tables_2d import _square_potential
    from test.test_identity_tables_gradient3d import _box_potential, _cube_gradient


EXTENDED_CSV = (pathlib.Path(__file__).parent / "reference_data"
                / "identity_laplace3d_gradient_references_extended.csv")

#: The bar of the 3D gradient rows, relative to the table scale (as in
#: ``test_identity_tables_gradient3d``).
GRADIENT_BAR = 5e-12

#: The bar of the potentials' rows, relative to the table scale.
POTENTIAL_BAR = 1e-12

FULL = pytest.mark.full_accuracy

GRADIENTS = ("Laplace-Dx", "Laplace-Dy", "Laplace-Dz")
COLUMNS = {"Laplace-Dx": "dx", "Laplace-Dy": "dy", "Laplace-Dz": "dz"}

#: Order and points (unit box ``[0, 1]^3``) of the rows next to a corner;
#: with ``route_threshold_cap=1`` they have no route within the budget.
NEAR_ORDER = 3
NEAR_POINTS = ((-1e-3, -1e-3, -1e-3), (-1e-4, -1e-4, -1e-4))
TIGHT = IdentityBuildConfig(route_threshold_cap=1.0)

#: 40 decimal digits for the reference Gauss rules.
MP_DIGITS = 40

UNIT_ROUNDOFF = 2.0**-53


# {{{ helpers


def _skeleton(dim, q):
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.table import NearFieldInteractionTable

    return NearFieldInteractionTable(
        quad_order=q, dim=dim, sumpy_kernel=LaplaceKernel(dim),
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False)


def _extended_references(q=None, case=None):
    rows = []
    with open(EXTENDED_CSV) as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    for rec in csv.DictReader(lines):
        if q is not None and int(rec["q_order"]) != q:
            continue
        if case is not None and int(rec["case_index"]) != case:
            continue
        rows.append({
            "q": int(rec["q_order"]),
            "case": int(rec["case_index"]),
            "point": (float(rec["target_x"]), float(rec["target_y"]),
                      float(rec["target_z"])),
            "mode": int(rec["mode_index"]),
            "dx": float(rec["dx"]),
            "dy": float(rec["dy"]),
            "dz": float(rec["dz"]),
        })
    return rows


@functools.cache
def _setup(dim, kernel_type, q, config=None):
    """The route setup of a unit-box table, and its reference region."""
    if config is None:
        config = IdentityBuildConfig(max_q_order=max(16, q))
    region = AxisAlignedBox(1.0, dim=dim)
    channel = layout._channel_for(dim, kernel_type)
    nodes = np.polynomial.legendre.leggauss(q)[0]
    return layout._route_setup(q, channel, region, config, nodes), region


def _plan(dim, setup, region, xi):
    if dim == 2:
        return plan_planar_routes(xi, setup)
    return routes.plan_routes(xi, setup, region)


def _budget_as_cap(q, **kwargs):
    """The default budget, set explicitly: a hard cap, as before the ceiling."""
    return IdentityBuildConfig(row_node_cap=8 * q + 32, face_node_cap=32 * q,
                               max_q_order=max(16, q), **kwargs)


def _mp_gauss_check(m, nodes, weights, indices):
    """Largest node error (absolute) and weight error (relative), in units of u.

    The nodes at *indices* refined by Newton's method on the Legendre
    recurrence in 40 digits, from the given ones; the weights
    ``2 / ((1 - x^2) P_m'(x)^2)`` there.
    """
    import mpmath as mp

    def legendre_and_derivative(x):
        p0, p1 = mp.mpf(1), x
        for k in range(2, m + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        return p1, m * (x * p1 - p0) / (x * x - 1)

    node_err = weight_err = 0.0
    with mp.workdps(MP_DIGITS):
        for i in indices:
            x = mp.mpf(float(nodes[i]))
            for _ in range(3):
                p, dp = legendre_and_derivative(x)
                x = x - p / dp
            _, dp = legendre_and_derivative(x)
            w = 2 / ((1 - x * x) * dp * dp)
            node_err = max(node_err, float(abs(mp.mpf(float(nodes[i])) - x)))
            weight_err = max(weight_err,
                             float(abs(mp.mpf(float(weights[i])) - w) / w))
    return node_err / UNIT_ROUNDOFF, weight_err / UNIT_ROUNDOFF


def _route_nodes(plan):
    """Gauss nodes per axis of each row's quadrature route (0 on route V)."""
    counts = np.where(np.isfinite(plan.node_counts), plan.node_counts, 0.0)
    out = np.zeros(plan.route.size)
    for i, code in enumerate(plan.route):
        if 1 <= code <= 3:
            out[i] = counts[i, code - 1]
        elif code == 4:
            out[i] = counts[i].max()
    return out


def _sampled_indices(m, count):
    """Node indices next to both ends of the interval and across it."""
    ends = list(range(count)) + list(range(m - count, m))
    return sorted(set(ends) | set(np.linspace(0, m - 1, count).astype(int)))


# }}}


# {{{ the settings


def test_node_ceiling_setting_and_the_budget():
    config = IdentityBuildConfig()
    assert config.node_ceiling == 2048
    for q in range(1, 17):
        # the budget's numbers are those of the caps before the ceiling
        assert config.row_cap(q) == 8 * q + 32
        assert config.face_cap(q) == 32 * q
        assert config.row_limit(q) == 2048
        assert config.face_limit(q) == 2048
    explicit = IdentityBuildConfig(row_node_cap=50, face_node_cap=70)
    assert (explicit.row_cap(12), explicit.row_limit(12)) == (50, 50)
    assert (explicit.face_cap(12), explicit.face_limit(12)) == (70, 70)
    # the ceiling bounds the budget as well
    low = IdentityBuildConfig(node_ceiling=64)
    assert (low.row_cap(12), low.row_limit(12)) == (64, 64)
    assert (low.face_cap(3), low.face_limit(3)) == (64, 64)
    assert IdentityBuildConfig(node_ceiling=10_000).node_ceiling == 10_000
    for bad in (0, -1, 1.5, True, None, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="node_ceiling"):
            IdentityBuildConfig(node_ceiling=bad)  # type: ignore[arg-type]
    setup, _ = _setup(3, "Laplace", 3)
    assert (setup.row_node_cap, setup.face_node_cap) == (56, 96)
    assert (setup.row_limit(), setup.face_limit()) == (2048, 2048)
    assert (setup.widened().row_node_cap, setup.widened().face_node_cap) == (
        2048, 2048)


# }}}


# {{{ rows beyond the budget


def _near_targets():
    return np.array(NEAR_POINTS)


def test_rows_next_to_a_corner_need_more_than_the_budget():
    region = AxisAlignedBox(1.0)
    xi = region.to_reference(_near_targets())
    for kernel_type in ("Laplace", "Laplace-Dx"):
        setup, _ = _setup(3, kernel_type, NEAR_ORDER, TIGHT)
        plan = routes.plan_routes(xi, setup, region)
        assert plan.beyond_budget is not None
        assert np.all(plan.beyond_budget), kernel_type
        assert np.all(plan.route > 0), kernel_type
        assert np.all(_route_nodes(plan) > 8 * NEAR_ORDER + 32), kernel_type
        assert np.all(np.isfinite(plan.cost[np.arange(xi.shape[0]), plan.route]))
        # with the budget as a hard cap these rows are refused
        strict, _ = _setup(3, kernel_type, NEAR_ORDER,
                           _budget_as_cap(NEAR_ORDER, route_threshold_cap=1.0))
        with pytest.raises(IdentityRouteError, match="no admissible route"):
            routes.plan_routes(xi, strict, region)


@pytest.mark.parametrize("kernel_type", GRADIENTS)
@pytest.mark.parametrize("which", [0, pytest.param(1, marks=FULL)])
def test_gradient_rows_beyond_the_budget_match_references(kernel_type, which):
    refs = _extended_references(NEAR_ORDER, case=-2)
    assert len(refs) == len(NEAR_POINTS) * NEAR_ORDER**3
    refs = [r for r in refs if r["point"] == NEAR_POINTS[which]]
    keys = sorted({r["point"] for r in refs})
    index = {key: i for i, key in enumerate(keys)}
    with np.errstate(all="raise"):
        rows = identity_cardinal_rows(np.array(keys), NEAR_ORDER,
                                      kernel_type=kernel_type, config=TIGHT)
    got = np.array([rows[index[r["point"]], r["mode"]] for r in refs])
    want = np.array([r[COLUMNS[kernel_type]] for r in refs])
    scale = _setup(3, kernel_type, NEAR_ORDER)[0].table_scale
    assert np.max(np.abs(got - want)) < GRADIENT_BAR * scale
    axis = GRADIENTS.index(kernel_type)
    sums = _cube_gradient(np.array(keys), axis)
    assert np.max(np.abs(rows.sum(axis=1) - sums)) < GRADIENT_BAR * scale


@pytest.mark.parametrize("which", [0, pytest.param(1, marks=FULL)])
def test_potential_rows_beyond_the_budget_sum_to_the_cube_potential(which):
    pts = _near_targets()[which:which + 1]
    rows = identity_cardinal_rows(pts, NEAR_ORDER, config=TIGHT)
    assert np.all(np.isfinite(rows))
    scale = _setup(3, "Laplace", NEAR_ORDER)[0].table_scale
    want = _box_potential(pts)
    assert np.max(np.abs(rows.sum(axis=1) - want)) < POTENTIAL_BAR * scale


@FULL
@pytest.mark.parametrize("q", [13, 14])
def test_gradient_rows_at_orders_13_and_14_match_references(q):
    # the orders the node budget used to refuse rows of (8 at order 14)
    refs = _extended_references(q)
    assert len(refs) >= 100
    keys = sorted({r["point"] for r in refs})
    index = {key: i for i, key in enumerate(keys)}
    for kernel_type in GRADIENTS:
        rows = identity_cardinal_rows(np.array(keys), q, kernel_type=kernel_type)
        got = np.array([rows[index[r["point"]], r["mode"]] for r in refs])
        want = np.array([r[COLUMNS[kernel_type]] for r in refs])
        scale = _setup(3, kernel_type, q)[0].table_scale
        assert np.max(np.abs(got - want)) < GRADIENT_BAR * scale, kernel_type


@FULL
def test_gradient_rows_beyond_the_budget_at_order_14():
    q = 14
    region = AxisAlignedBox(1.0)
    pts = _skeleton(3, q)._get_case_target_points().reshape(3, -1).T
    corner = np.all(np.minimum(np.abs(pts), np.abs(pts - 1.0)) < 0.01, axis=1)
    pts = pts[corner]
    xi = region.to_reference(pts)
    for axis, kernel_type in enumerate(GRADIENTS):
        setup, _ = _setup(3, kernel_type, q)
        plan = routes.plan_routes(xi, setup, region)
        assert plan.beyond_budget is not None
        beyond = pts[plan.beyond_budget]
        assert beyond.shape[0] == 8, kernel_type
        assert np.all(_route_nodes(plan)[plan.beyond_budget] > 8 * q + 32)
        rows = identity_cardinal_rows(beyond, q, kernel_type=kernel_type)
        sums = _cube_gradient(beyond, axis)
        assert np.max(np.abs(rows.sum(axis=1) - sums)) < (
            GRADIENT_BAR * setup.table_scale), kernel_type


@pytest.mark.parametrize(("kernel_type", "delta"), [
    ("Laplace", 1e-3), ("Laplace-Dx", 1e-3),
    pytest.param("Laplace", 1e-4, marks=FULL),
    pytest.param("Laplace-Dy", 1e-4, marks=FULL),
])
def test_planar_rows_beyond_the_budget_sum_to_the_square_potential(
        kernel_type, delta):
    pts = np.array([[-delta, -delta], [-delta, 0.5], [1.0 + delta, 1.0 + delta]])
    region = AxisAlignedBox(1.0, dim=2)
    setup, _ = _setup(2, kernel_type, NEAR_ORDER, TIGHT)
    plan = plan_planar_routes(region.to_reference(pts), setup)
    assert plan.beyond_budget is not None and np.all(plan.beyond_budget)
    rows = identity_cardinal_rows(pts, NEAR_ORDER, kernel_type=kernel_type,
                                  config=TIGHT)
    want = _square_potential(pts, kernel_type)
    scale = _setup(2, kernel_type, NEAR_ORDER)[0].table_scale
    assert np.max(np.abs(rows.sum(axis=1) - want)) < POTENTIAL_BAR * scale


@FULL
def test_a_whole_table_with_rows_beyond_the_budget_records_them():
    # a tight quadrature tolerance raises every node count: some rows of the
    # table then have no route within the budget
    config = IdentityBuildConfig(route_threshold_cap=1.0,
                                 quadrature_tolerance=1e-60)
    table, cert = build_identity_table(3, "Laplace", 2, config=config)
    assert cert.rows_beyond_budget > 0
    assert cert.max_row_nodes > 8 * 2 + 32
    assert "rows_beyond_budget" not in cert.as_provenance()
    plain, plain_cert = build_identity_table(3, "Laplace", 2)
    assert plain_cert.rows_beyond_budget == 0
    ids, vals = table.get_reduced_table_data()
    want_ids, want = plain.get_reduced_table_data()
    np.testing.assert_array_equal(ids, want_ids)
    assert np.max(np.abs(vals - want)) < POTENTIAL_BAR * np.max(np.abs(want))


# }}}


# {{{ rows within the budget keep their routes and bits


@pytest.mark.parametrize(("dim", "kernel_type", "q"), [
    (3, "Laplace", 3), (3, "Laplace-Dx", 3), (3, "Biharmonic", 3),
    (2, "Laplace", 5), (2, "Laplace-Dy", 5), (2, "Biharmonic", 5),
    pytest.param(3, "Laplace", 5, marks=FULL),
    pytest.param(3, "Laplace-Dz", 5, marks=FULL),
])
def test_rows_within_the_budget_keep_their_routes(dim, kernel_type, q):
    _check_rows_keep_their_routes(dim, kernel_type, q)


def _check_rows_keep_their_routes(dim, kernel_type, q):
    setup, region = _setup(dim, kernel_type, q)
    strict, _ = _setup(dim, kernel_type, q, _budget_as_cap(q))
    xi_all = region.to_reference(_skeleton(dim, q)._get_case_target_points()
                                 .reshape(dim, -1).T)
    plan = _plan(dim, setup, region, xi_all)
    want = _plan(dim, strict, region, xi_all)
    assert plan.beyond_budget is not None
    assert not np.any(plan.beyond_budget)
    np.testing.assert_array_equal(plan.route, want.route)
    np.testing.assert_array_equal(plan.node_counts, want.node_counts)
    np.testing.assert_array_equal(plan.cost, want.cost)
    rng = np.random.default_rng(q)
    pts = np.concatenate([rng.uniform(-2.0, 3.0, (16, dim)),
                          np.full((1, dim), 0.5), np.zeros((1, dim)),
                          np.ones((1, dim)), np.full((1, dim), -0.75)])
    config = IdentityBuildConfig(max_q_order=max(16, q))
    got = identity_cardinal_rows(pts, q, kernel_type=kernel_type, config=config)
    ref = identity_cardinal_rows(pts, q, kernel_type=kernel_type,
                                 config=_budget_as_cap(q))
    assert got.tobytes() == ref.tobytes()


@FULL
@pytest.mark.parametrize(
    ("dim", "kernel_type"), SUPPORTED_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS)
def test_rows_within_the_budget_keep_their_routes_at_every_order(dim, kernel_type):
    top = 10 if dim == 3 else 16
    if "-D" in kernel_type and dim == 3:
        top = 8
    for q in range(1, top + 1):
        _check_rows_keep_their_routes(dim, kernel_type, q)


# }}}


# {{{ refusals


def test_rows_above_the_ceiling_are_refused_with_the_counts_they_need(tmp_path):
    from volumential.tables.cache import NearFieldInteractionTableManager

    pts = _near_targets()[:1]
    low = IdentityBuildConfig(route_threshold_cap=1.0, node_ceiling=64)
    for kernel_type in ("Laplace", "Laplace-Dy"):
        with pytest.raises(IdentityRouteError,
                           match=r"no admissible route(.|\n)*node_ceiling"):
            identity_cardinal_rows(pts, NEAR_ORDER, kernel_type=kernel_type,
                                   config=low)
    with pytest.raises(IdentityRouteError, match=r"Gauss node counts \[\d"):
        identity_cardinal_rows(pts, NEAR_ORDER, config=low)
    with pytest.raises(IdentityRouteError, match="no admissible route"):
        identity_cardinal_rows(pts[:, :2], NEAR_ORDER, config=low)
    # a ceiling below every row's need refuses the whole table before anything
    # is registered
    tiny = IdentityBuildConfig(route_threshold_cap=1.0, node_ceiling=4)
    path = str(tmp_path / "nft.sqlite")
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        with pytest.raises(IdentityRouteError):
            register_identity_table(mgr, 3, "Laplace", 3, config=tiny)
        with pytest.raises(KeyError):
            mgr.load_saved_table(3, "Laplace", 3)


def test_explicit_caps_stay_hard_limits():
    pts = _near_targets()[:1]
    config = IdentityBuildConfig(route_threshold_cap=1.0, row_node_cap=100)
    with pytest.raises(IdentityRouteError, match="no admissible route"):
        identity_cardinal_rows(pts, NEAR_ORDER, config=config)
    with pytest.raises(IdentityRouteError, match="no admissible route"):
        identity_cardinal_rows(pts, NEAR_ORDER, kernel_type="Laplace-Dx",
                               config=config)
    # the ceiling admits the same row
    assert np.all(np.isfinite(identity_cardinal_rows(
        pts, NEAR_ORDER, config=TIGHT)))


# }}}


# {{{ tensor rows beyond the budget


@pytest.mark.parametrize(("axis", "counts"), [
    (None, (60, 70, 80)), (0, (60, 70, 80)), (2, (60, 70, 80)),
    (0, (200, 150, 150)),
    pytest.param(None, (200, 150, 150), marks=FULL),
    pytest.param(2, (200, 150, 150), marks=FULL),
])
def test_tensor_rows_beyond_the_budget_are_summed_in_blocks(axis, counts):
    q = 3
    channel = InverseDistanceChannel(target_derivative=axis)
    region = AxisAlignedBox(1.0)
    setup = routes.make_route_setup(q, channel, region, IdentityBuildConfig())
    assert max(counts) > setup.row_node_cap
    xi = np.array([[3.5, -1.2, 0.4], [-2.5, 2.5, 2.5]])
    plan = routes.RoutePlan(route=np.full(2, 4, dtype=np.int8),
                            node_counts=np.array([counts, counts], dtype=float),
                            growth=np.ones(2), cost=np.zeros((2, 5)))

    def rows_with(s):
        got = []
        stats = routes.evaluate_rows(xi, s, plan, channel, region,
                                     lambda idx, values: got.append(values.copy()))
        assert stats["max_row_nodes"] == max(counts)
        return np.concatenate(got)

    blocked = rows_with(setup)
    single = rows_with(replace(setup, row_node_cap=max(counts)))
    scale = np.max(np.abs(single))
    assert np.max(np.abs(blocked - single)) < 1e-14 * scale


# }}}


# {{{ Gauss-Legendre rules


@pytest.mark.parametrize("m", [1, 2, 64, 160, legendre.LEGGAUSS_MAX_NODES])
def test_gauss_rules_up_to_the_switch_are_numpys(m):
    nodes, weights = legendre.gauss_rule(m)
    want_nodes, want_weights = np.polynomial.legendre.leggauss(m)
    assert nodes.tobytes() == want_nodes.tobytes()
    assert weights.tobytes() == want_weights.tobytes()


def _check_gauss_rule(m, count):
    nodes, weights = legendre.gauss_rule(m)
    assert nodes.shape == weights.shape == (m,)
    assert np.all(np.diff(nodes) > 0)
    assert np.array_equal(nodes, -nodes[::-1])
    assert np.array_equal(weights, weights[::-1])
    assert abs(np.sum(weights) - 2.0) < 16 * UNIT_ROUNDOFF * 2.0
    node_err, weight_err = _mp_gauss_check(m, nodes, weights,
                                           _sampled_indices(m, count))
    assert node_err <= 4.0, node_err
    assert weight_err <= 16.0, weight_err
    # an exact polynomial integral of high degree
    k = m - 1
    got = float(np.sum(weights * nodes ** (2 * k)))
    assert abs(got - 2.0 / (2 * k + 1)) < 1e-12 * 2.0 / (2 * k + 1)


def test_gauss_rules_above_the_switch_are_accurate():
    _check_gauss_rule(legendre.LEGGAUSS_MAX_NODES + 1, 6)


@FULL
@pytest.mark.parametrize("m", [1000, 2048, 4096])
def test_gauss_rules_at_large_counts_are_accurate(m):
    _check_gauss_rule(m, 12)


def test_gauss_rules_are_refused_below_one_node():
    with pytest.raises(ValueError, match="at least one node"):
        legendre.gauss_rule(0)
    assert math.isclose(float(np.sum(legendre.gauss_rule(1)[1])), 2.0)


# }}}

# vim: foldmethod=marker
