# SPDX-License-Identifier: MIT
"""Tests of the identity-built second derivatives of the biharmonic kernels.

``volumential.tables.identity`` builds ``Biharmonic-Dxx``, ``Biharmonic-Dxy``
and so on, the second target derivatives of the biharmonic potential in 2D and
3D, as bases for the tables of other kernels.  These tests check

* the pieces: the kernels against finite differences, the closed-form line
  moments against adaptive quadrature, the two face methods and the row routes
  against each other;
* the rows against independent computations: the high-precision references in
  ``test/reference_data``, an integration by parts of the first derivatives'
  rows whose face integrals are computed here, and the trace, which is the
  Laplace potential's row;
* the tables against Duffy quadrature, every entry through the symmetry
  reconstruction, the level laws, a combination read at another kernel's
  representatives, and the cache.
"""

from __future__ import annotations

import csv
import functools
import itertools
import math
import pathlib
import warnings

import numpy as np
import pytest

from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.identity import (
    AUTOMATIC_IDENTITY_KERNELS,
    INTERNAL_IDENTITY_KERNELS,
    SUPPORTED_IDENTITY_KERNELS,
    AxisAlignedBox,
    IdentityBuildConfig,
    IdentityRouteError,
    build_identity_table,
    gradients,
    identity_cardinal_rows,
    max_identity_order,
    planar_routes,
    register_identity_table,
    routes,
)
from volumential.tables.identity.second_derivatives import (
    DistanceHessianChannel,
    PowerLogHessianChannel,
    _line_moments,
)


try:
    from _opencl_test_utils import create_table_build_queue_or_skip
except ImportError:
    from test._opencl_test_utils import create_table_build_queue_or_skip


REFERENCE_DIR = pathlib.Path(__file__).parent / "reference_data"

#: Every row is within this of its component's table scale; the bars of the
#: other identity tables.
REFERENCE_BAR = {3: 5e-12, 2: 1e-12}

FULL = pytest.mark.full_accuracy
EIGHT_PI = 8.0 * math.pi
ORDERS = (3, 5, 8, 12, 16)

SURFACE_TARGETS = {
    3: np.array([
        [1.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.3, 0.6, 1.0],
        [1.0, 1.0, 0.5], [0.0, 0.25, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0],
        [1.0 + 2.0**-52, 0.5, 0.5], [1.0, 1.0 + 1e-13, 0.5], [1.0, 1.5, 0.5],
    ]),
    2: np.array([
        [0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.3, 0.0], [1.0, 0.7],
        [0.5, 1.0], [1.0 + 2.0**-52, 0.5], [2.0**-60, 2.0**-60], [1.0, 1.5],
    ]),
}


# {{{ helpers


def _pairs(dim):
    return list(itertools.combinations_with_replacement(range(dim), 2))


def _name(pair):
    return "Biharmonic-D" + "".join("xyz"[a] for a in pair)


def _channel(dim, pair):
    return (DistanceHessianChannel if dim == 3 else PowerLogHessianChannel)(pair)


def _kernel(dim, pair):
    from sumpy.kernel import AxisTargetDerivative, BiharmonicKernel

    j, k = pair
    return AxisTargetDerivative(j, AxisTargetDerivative(k, BiharmonicKernel(dim)))


def _setup(dim, q, pair, extent=1.0, config=None):
    make = routes.make_route_setup if dim == 3 else (
        planar_routes.make_planar_route_setup)
    return make(q, _channel(dim, pair), AxisAlignedBox(extent, dim=dim),
                config or IdentityBuildConfig())


def _plan(dim, xi, setup, extent=1.0):
    if dim == 3:
        return routes.plan_routes(xi, setup, AxisAlignedBox(extent))
    return planar_routes.plan_planar_routes(xi, setup)


@functools.cache
def _table_scale(dim, q, pair):
    return _setup(dim, q, pair).table_scale


def _skeleton(dim, q):
    from sumpy.kernel import BiharmonicKernel

    from volumential.tables.table import NearFieldInteractionTable

    return NearFieldInteractionTable(
        quad_order=q, dim=dim, sumpy_kernel=BiharmonicKernel(dim),
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False)


def _case_targets(dim, q):
    return _skeleton(dim, q)._get_case_target_points().reshape(dim, -1).T


def _mode_integrals(dim, q):
    weights = np.polynomial.legendre.leggauss(q)[1] / 2
    return functools.reduce(np.multiply.outer, [weights] * dim).ravel()


def _references(dim, q):
    path = REFERENCE_DIR / (
        f"identity_biharmonic{dim}d_second_derivative_references.csv")
    with open(path) as fh:
        records = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    axes = "xyz"[:dim]
    return [{
        "case": int(rec["case_index"]),
        "point": tuple(float(rec[f"target_{a}"]) for a in axes),
        "mode": int(rec["mode_index"]),
        "entry_id": int(rec["entry_id"]),
        "class": rec["orbit_class"],
        "value": [float(rec[f"d{axes[j]}{axes[k]}"]) for j, k in _pairs(dim)],
    } for rec in records if int(rec["q_order"]) == q]


def _read_back(table, entry_ids):
    """Values of full entries through the table's own symmetry maps."""
    info = table._get_orbit_canonical_info()
    canonical = np.asarray(info["canonical_entry_ids"], dtype=np.int64)[entry_ids]
    scales = np.asarray(info["canonical_scales"], dtype=np.float64)[entry_ids]
    return scales * table.get_entry_data_for_full_indices(canonical)


def _manager(path, **kwargs):
    return NearFieldInteractionTableManager(
        str(path), **{"root_extent": 1.0, "progress_bar": False, **kwargs})


# }}}


# {{{ the pieces


@pytest.mark.parametrize("dim", [3, 2])
def test_channels(dim):
    rng = np.random.default_rng(1)
    u = rng.uniform(-2, 2, (20, dim))
    step = 1e-4

    def g(d):
        r2 = np.sum(d * d, axis=1)
        return np.sqrt(r2) if dim == 3 else r2 * np.log(r2) / 2

    trace = np.zeros(20)
    for j, k in _pairs(dim):
        channel = _channel(dim, (j, k))
        assert channel.degree == (-1 if dim == 3 else 0)
        assert channel == _channel(dim, (j, k))
        ej, ek = step * np.eye(dim)[j], step * np.eye(dim)[k]
        if dim == 3:
            got = channel.displacement_kernel(*u.T, np.sum(u * u, axis=1))
            # where r^3 is not representable
            for big in (1e-120, 1e120):
                far = channel.displacement_kernel(
                    *(big * u.T), np.sum((big * u)**2, axis=1))
                np.testing.assert_allclose(far * big, got, rtol=1e-13, atol=1e-15)
        else:
            assert channel.has_log_term is (j == k)
            got = channel.kernel(*u.T)
            # far outside the range where r^2 is representable
            for big in (1e-200, 1e200):
                far = channel.kernel(big * u[:, 0], big * u[:, 1])
                want = got + (2.0 * math.log(big) if j == k else 0.0)
                np.testing.assert_allclose(far, want, rtol=1e-14, atol=1e-14)
            origin = channel.kernel(np.zeros(1), np.zeros(1))[0]
            assert origin == (-math.inf if j == k else 0.0)
        fd = (g(u - ej - ek) - g(u - ej + ek) - g(u + ej - ek) + g(u + ej + ek)
              ) / (4 * step * step)
        r_min = np.sqrt(np.min(np.sum(u * u, axis=1)))
        np.testing.assert_allclose(got, fd, rtol=0, atol=3e-7 / r_min**3)
        trace += got if j == k else 0.0
        # the centre: the row sum of the identity at the box's centre
        centre = identity_cardinal_rows(
            np.full((1, dim), 1.0), 1, source_box_extent=2.0,
            kernel_type=_name((j, k)))
        np.testing.assert_allclose(centre[0, 0], channel.center_potential, rtol=0,
                                   atol=1e-14)
    r = np.sqrt(np.sum(u * u, axis=1))
    np.testing.assert_allclose(
        trace, 2 / r if dim == 3 else 4 * np.log(r) + 4, rtol=1e-12, atol=1e-12)
    for bad in ((1, 0), (0, dim), (0,), (True, 1), 0, [0, 1]):
        with pytest.raises(ValueError, match="component"):
            _channel(dim, bad)


@pytest.mark.parametrize(("delta", "axial"), [
    (0.3, 0.2), (5.0, 0.0), (0.7, -1.3), (0.4, 4.5), (0.0, 1.5), (0.0, -1.01),
    (0.01, 0.3), (0.02, 1.0), (1e-3, 1.001),
])
def test_line_moments_against_adaptive_quadrature(delta, axial):
    import mpmath as mp

    n = 7
    d, eta = mp.mpf(delta), mp.mpf(axial)
    pts = [mp.mpf(-1), mp.mpf(1)]
    if delta < 1:
        near = [eta + s * d * f for s in (-1, 1) for f in (0, 1, 5, 25)]
        near += [eta + s * f for s in (-1, 1) for f in (0.01, 0.1, 0.5)]
        pts = sorted({*pts, *(p for p in near if -1 < p < 1)})
    got = _line_moments(np.array([delta])**2, np.array([axial]), n)
    kernels = (lambda v, r: 1 / r, lambda v, r: (v - eta) / r**3,
               lambda v, r: d * d / r**3)
    with mp.workdps(25):
        for values, kernel in zip(got, kernels, strict=True):
            want = np.array([float(mp.quad(
                lambda v, b=b, kernel=kernel: mp.legendre(b, v) * kernel(
                    v, mp.sqrt(d * d + (v - eta)**2)), pts)) for b in range(n)])
            scale = max(1.0, float(np.max(np.abs(want))))
            assert np.max(np.abs(values[:, 0] - want)) < 5e-14 * scale


@pytest.mark.parametrize(("height", "axial"), [
    (0.3, 0.2), (-0.3, 0.2), (5.0, 0.0), (0.7, -1.3), (0.4, 4.5),
    (0.0, 1.5), (0.0, 0.3), (1e-300, -0.4), (0.0, 1.0), (0.0, -1.0),
])
def test_edge_moments_of_the_2d_kernel_against_adaptive_quadrature(height, axial):
    import mpmath as mp

    n = 7
    h, eta = mp.mpf(height), mp.mpf(axial)
    pts = sorted({mp.mpf(-1), mp.mpf(1)} | ({eta} if -1 < axial < 1 else set()))
    for pair in _pairs(2):
        for normal in range(2):
            got = _channel(2, pair).edge_moments(
                np.array([height]), np.array([axial]), n, normal)[:, 0]

            def f(v, b, pair=pair, normal=normal):
                d = [None, None]
                d[normal], d[1 - normal] = h, v - eta
                r2 = h * h + (v - eta)**2
                value = 2 * d[pair[0]] * d[pair[1]] / r2
                if pair[0] == pair[1]:
                    value += mp.log(r2) + 1
                return mp.legendre(b, v) * value

            with mp.workdps(25):
                want = np.array([float(mp.quad(lambda v, b=b, f=f: f(v, b), pts))
                                 for b in range(n)])
            scale = max(1.0, float(np.max(np.abs(want))))
            assert np.max(np.abs(got - want)) < 3e-14 * scale, (pair, normal)
    empty = _channel(2, (0, 0)).edge_moments(np.zeros(0), np.zeros(0), n, 0)
    assert empty.shape == (n, 0)


def test_the_two_face_methods_agree_with_gauss_quadrature():
    n = 6
    h = np.array([1.5, -1.1, 0.7])
    e0, e1 = np.array([0.4, -1.2, 0.1]), np.array([-0.3, 0.9, -1.4])
    v, w = np.polynomial.legendre.leggauss(80)
    wp = w * np.array([np.polynomial.legendre.legval(v, [0] * b + [1])
                       for b in range(n)])
    for normal, pair in itertools.product(range(3), _pairs(3)):
        channel = _channel(3, pair)
        others = [a for a in range(3) if a != normal]
        d = [None] * 3
        d[normal] = np.broadcast_to(h, (80, 80, 3))
        d[others[0]] = np.broadcast_to(v[:, None, None] - e0, (80, 80, 3))
        d[others[1]] = np.broadcast_to(v[None, :, None] - e1, (80, 80, 3))
        want = np.einsum("ai,bj,ijt->abt", wp, wp,
                         channel.displacement_kernel(*d, sum(x * x for x in d)))
        face = channel.face_channel(normal)
        for axis in (0, 1):
            got = face.face_moments_semianalytic(h, e0, e1, n, axis, 80)
            assert np.max(np.abs(got - want)) < 1e-13, (normal, pair, axis)
        got = face.face_moments_recurrence(h, e0, e1, n)
        # the recurrence grows away from the face
        assert np.max(np.abs(got - want)) < 1e-10, (normal, pair)


def test_a_face_next_to_the_target_takes_the_recurrence():
    # the semi-analytic rule would need more nodes than the budget; its weight
    # is the height
    n, height = 8, np.array([2e-2, -1e-2])
    e0, e1 = np.array([0.31, -0.6]), np.array([-0.2, 0.95])
    for pair in _pairs(3):
        face = _channel(3, pair).face_channel(1)
        a = face.face_moments_recurrence(height, e0, e1, n)
        b = face.face_moments_semianalytic(height, e0, e1, n, 0, 2000)
        assert np.max(np.abs(height * (a - b))) < 3e-14
    setup = _setup(3, 8, (0, 1))
    assert setup.closed_face_nodes == IdentityBuildConfig().face_cap(8)
    table, cert = build_identity_table(3, "Biharmonic-Dxy", 5)
    assert 0 < cert.faces_recurrence < 0.02 * cert.faces_semianalytic
    assert cert.max_face_nodes <= IdentityBuildConfig().face_cap(5)
    assert table.is_built


def _route_rows(dim, code, x, setup, channel, region, plan, i):
    counters = routes._Counters()
    counts = tuple(int(v) if np.isfinite(v) else 0 for v in plan.node_counts[i])
    module = routes if dim == 3 else planar_routes
    if code == 0:
        return module._rows_identity(x, setup, channel, region, counters)
    if code <= dim:
        quadrature = routes._rows_slab if dim == 3 else planar_routes._rows_strip
        return quadrature(x, code - 1, counts[code - 1], setup, channel, counters)
    return module._rows_tensor(x, counts, setup, channel, counters)


@pytest.mark.parametrize(("dim", "pair"), [
    (3, (0, 0)), (3, (0, 2)), (2, (0, 0)), (2, (0, 1)), (2, (1, 1)),
    *(pytest.param(3, pair, marks=FULL)
      for pair in ((0, 1), (1, 1), (1, 2), (2, 2)))])
def test_routes_agree_where_both_are_admissible(dim, pair):
    q = 4 if dim == 3 else 8
    region = AxisAlignedBox(2.0, dim=dim)  # the reference frame, shifted
    channel = _channel(dim, pair)
    setup = _setup(dim, q, pair, 2.0)
    extra = np.array([[3.0, 0.5, 0.2], [6.0, -4.0, 1.0], [1.2, 1.3, 0.1]])[:, :dim]
    xi = np.concatenate([2.0 * _case_targets(dim, q) - 1.0, extra])
    plan = _plan(dim, xi, setup, 2.0)
    tensor = 4  # the tensor route's code in both dimensions' plans
    pairs = [(0, k) for k in range(1, dim + 1)]
    pairs += [(k, tensor) for k in range(dim + 1)] + [(1, 2)]
    rng = np.random.default_rng(sum(pair))
    checked = 0
    for a, b in pairs:
        both = np.flatnonzero(np.isfinite(plan.cost[:, a])
                              & np.isfinite(plan.cost[:, b]))
        for i in rng.choice(both, size=min(5, both.size), replace=False):
            ra, rb = (_route_rows(dim, code, xi[i:i + 1], setup, channel, region,
                                  plan, i) for code in (a, b))
            scale = max(float(np.max(np.abs(rb))), 2 * setup.table_scale)
            assert np.max(np.abs(ra - rb)) < 1e-12 * scale, (a, b, xi[i])
            checked += 1
    assert checked >= 20


# }}}


# {{{ rows against independent computations


@pytest.mark.parametrize(("dim", "q"), [
    (2, 3), (2, 5), (2, 8), (3, 3), (3, 5),
    *(pytest.param(dim, q, marks=FULL)
      for dim, q in ((2, 12), (2, 16), (3, 8), (3, 12), (3, 16)))])
def test_rows_match_high_precision_references(dim, q):
    refs = _references(dim, q)
    assert len(refs) >= 100
    keys = sorted({r["point"] for r in refs})
    index = {key: i for i, key in enumerate(keys)}
    at = np.array([index[r["point"]] for r in refs])
    modes = np.array([r["mode"] for r in refs])
    want = np.array([r["value"] for r in refs])
    for m, pair in enumerate(_pairs(dim)):
        rows = identity_cardinal_rows(np.array(keys), q, kernel_type=_name(pair))
        worst = np.max(np.abs(rows[at, modes] - want[:, m]))
        assert worst < REFERENCE_BAR[dim] * _table_scale(dim, q, pair), pair


@pytest.mark.parametrize("dim", [3, 2])
def test_references_cover_every_class_and_the_boundary(dim):
    classes = {
        3: {"self", "same-face", "same-edge", "same-corner", "finer-1", "finer-2",
            "finer-3", "coarser-1", "coarser-2", "coarser-3"},
        2: {"self", "same-edge", "same-corner", "finer-1", "finer-2", "coarser-1",
            "coarser-2"},
    }[dim]
    for q in ORDERS:
        refs = _references(dim, q)
        found = {r["class"].removesuffix("-plane").removesuffix("-line")
                 for r in refs}
        assert classes <= found, q
        assert ("surface" in found) == (q in (3, 8)), q


@pytest.mark.parametrize(("dim", "q"), [(2, 2), (2, 5), (3, 2), (3, 4),
                                        pytest.param(3, 5, marks=FULL)])
def test_rows_satisfy_the_integration_by_parts(dim, q):
    # d_j int l d_k G = int (d_j l) d_k G - [int l d_k G over the two sides
    # normal to j], with the sides by Gauss, split at the target's foot, on
    # this test's own nodes; the first term from the first derivatives' rows
    pts = np.array([[0.31, 0.62, 0.45], [1.3, 0.4, 0.8], [-0.7, 1.6, 0.2],
                    [2.2, 2.3, -1.4]])[:, :dim]
    nodes = np.polynomial.legendre.leggauss(q)[0] / 2 + 0.5
    derivative = gradients.cardinal_derivative_matrix(nodes)
    plus, minus = gradients.cardinal_end_values(2 * nodes - 1)
    gx, gw = np.polynomial.legendre.leggauss(60)

    def side_rule(foot):
        cuts = sorted({0.0, 1.0} | ({foot} if 0 < foot < 1 else set()))
        x = np.concatenate([a + (b - a) * (gx + 1) / 2
                            for a, b in itertools.pairwise(cuts)])
        w = np.concatenate([(b - a) / 2 * gw
                            for a, b in itertools.pairwise(cuts)])
        cardinals = np.array([np.prod([(x - nodes[i]) / (nodes[j] - nodes[i])
                                       for i in range(q) if i != j], axis=0)
                              * np.ones_like(x) for j in range(q)])
        return x, cardinals * w

    def slope(offset, r2):
        # d_k G at offset x_k - y_k
        if dim == 3:
            return -offset / np.sqrt(r2) / EIGHT_PI
        return offset * (np.log(r2) + 1) / EIGHT_PI

    first = [identity_cardinal_rows(pts, q, kernel_type=f"Biharmonic-D{a}")
             for a in "xyz"[:dim]]
    # both orders of a mixed derivative: they part by the axis
    for j, k in itertools.product(range(dim), repeat=2):
        name = _name(tuple(sorted((j, k))))
        got = identity_cardinal_rows(pts, q, kernel_type=name)
        for x, values, row in zip(pts, first[k], got, strict=True):
            moved = np.moveaxis(values.reshape((q,) * dim), j, 0)
            want = np.tensordot(derivative, moved, axes=1)
            others = [a for a in range(dim) if a != j]
            rules = [side_rule(x[a]) for a in others]
            shapes = [(-1, 1), (1, -1)] if dim == 3 else [(-1,)]
            for side, end in ((1.0, -plus), (0.0, minus)):
                offset = {j: x[j] - side}
                for a, (y, _), shape in zip(others, rules, shapes, strict=True):
                    offset[a] = x[a] - y.reshape(shape)
                values_on_side = slope(offset[k], sum(d**2 for d in offset.values()))
                face = rules[0][1] @ values_on_side
                if dim == 3:
                    face = face @ rules[1][1].T
                want = want + np.multiply.outer(end, face)
            want = np.moveaxis(want, 0, j).ravel()
            assert np.max(np.abs(row - want)) < 1e-11 * np.max(np.abs(want)), (
                j, k, x)


@pytest.mark.parametrize(("dim", "q"), [
    (2, 1), (2, 3), (2, 8), (3, 1), (3, 3), (3, 5),
    *(pytest.param(dim, q, marks=FULL)
      for dim, q in ((2, 12), (2, 16), (3, 8), (3, 12), (3, 16)))])
def test_the_trace_is_the_laplace_row(dim, q):
    # the Laplacian of -r / (8 pi) is -1 / (4 pi r), that of r^2 log r / (8 pi)
    # is (log r + 1) / (2 pi)
    targets = _case_targets(dim, q)
    if q > 5:
        rng = np.random.default_rng(q)
        targets = targets[rng.choice(len(targets), 300, replace=False)]
    targets = np.concatenate([np.unique(targets, axis=0)[:2000],
                              SURFACE_TARGETS[dim]])
    trace = sum(identity_cardinal_rows(targets, q, kernel_type=_name((a, a)))
                for a in range(dim))
    want = -identity_cardinal_rows(targets, q)
    if dim == 2:
        want = want + _mode_integrals(dim, q) / (2 * math.pi)
    assert np.max(np.abs(trace - want)) < REFERENCE_BAR[dim] * np.max(np.abs(want))


@pytest.mark.parametrize("dim", [3, 2])
def test_targets_on_the_boundary_are_finite_and_continuous(dim):
    q, pts = 3, SURFACE_TARGETS[dim]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for pair in _pairs(dim):
            rows = identity_cardinal_rows(pts, q, kernel_type=_name(pair))
            assert np.all(np.isfinite(rows)), pair
            for sign in (1.0, -1.0):
                near = identity_cardinal_rows(pts + sign * 1e-11, q,
                                              kernel_type=_name(pair))
                assert np.max(np.abs(near - rows)) < 1e-8 * np.max(np.abs(rows))


# }}}


# {{{ tables


@pytest.mark.parametrize(("dim", "name", "q", "level"), [
    (3, "Biharmonic-Dxx", 1, 0), (3, "Biharmonic-Dyz", 1, 1),
    (2, "Biharmonic-Dxx", 1, 0), (2, "Biharmonic-Dxy", 2, 0),
    (2, "Biharmonic-Dyy", 2, 2),
    pytest.param(3, "Biharmonic-Dxx", 2, 0, marks=FULL),
    pytest.param(3, "Biharmonic-Dxz", 2, 1, marks=FULL),
])
def test_table_agrees_with_duffy(tmp_path, dim, name, q, level):
    from volumential.tables.table import DuffyBuildConfig

    queue = create_table_build_queue_or_skip()
    # above the default orders, at which Duffy's own error is 7e-11 (3D) and
    # 2e-11 (2D) of the largest entry at order 2
    config = DuffyBuildConfig(regular_quad_order=40, radial_quad_order=121)
    with _manager(tmp_path / "duffy.sqlite") as mgr:
        duffy, _ = mgr.get_table(dim, name, q, source_box_level=level, queue=queue,
                                 build_config=config)
    bar = {3: 1e-11, 2: 1e-13}[dim]
    assert duffy.build_method == "DuffyRadial"
    table, cert = build_identity_table(dim, name, q, source_box_level=level)
    ids, values = table.get_reduced_table_data()
    ids_d, values_d = duffy.get_reduced_table_data()
    np.testing.assert_array_equal(ids, ids_d)
    assert np.max(np.abs(values - values_d)) < bar * np.max(np.abs(values_d))
    assert cert.n_representatives == ids_d.size
    np.testing.assert_array_equal(table.mode_normalizers, duffy.mode_normalizers)
    assert table.kernel_type == duffy.kernel_type
    assert table.kernel_type_cached == duffy.kernel_type_cached
    assert table.source_box_extent == duffy.source_box_extent


@pytest.mark.parametrize(("dim", "q"), [(3, 2), (2, 2), (2, 3), (2, 4),
                                        pytest.param(3, 3, marks=FULL)])
def test_every_entry_reads_back_through_symmetry_reconstruction(dim, q):
    targets, nq = _case_targets(dim, q), q**dim
    for pair in _pairs(dim):
        table, cert = build_identity_table(dim, _name(pair), q)
        read = _read_back(table, np.arange(table.n_cases * nq * nq))
        rows = identity_cardinal_rows(targets, q, kernel_type=_name(pair))
        direct = np.moveaxis(rows.reshape(table.n_cases, nq, nq), 1, 2).ravel()
        scale = float(np.max(np.abs(direct)))
        assert np.max(np.abs(read - direct)) < REFERENCE_BAR[dim] * scale
        assert table.integral_knl == _kernel(dim, pair)
        # a mixed component changes sign under a reflection of either axis
        info = table._get_orbit_canonical_info()
        signs = set(np.unique(np.asarray(info["canonical_scales"])))
        assert signs - {0.0} == ({1.0} if pair[0] == pair[1] else {-1.0, 1.0})
        # the certificate's scale is the table's size
        assert 0.5 * scale < cert.table_scale < 2.0 * scale
        assert sum(cert.rows_by_route.values()) == cert.n_rows


@pytest.mark.parametrize("dim", [3, 2])
def test_level_law(dim):
    q = 3
    for pair in ((0, 0), (0, 1)):
        base, _ = build_identity_table(dim, _name(pair), q)
        ids, v0 = base.get_reduced_table_data()
        mode = (ids // q**dim) % q**dim
        extra = 0.0
        if dim == 2 and pair == (0, 0):
            extra = 2.0 * base.mode_normalizers[mode] / EIGHT_PI
        for kwargs, ratio in (({"source_box_level": 2}, 0.25),
                              ({"root_extent": 2.0}, 2.0),
                              ({"root_extent": 1e70}, 1e70)):
            got = build_identity_table(dim, _name(pair), q, **kwargs)[0]
            want = ratio**2 * (v0 + math.log(ratio) * extra)
            np.testing.assert_allclose(got.get_reduced_table_data()[1], want,
                                       rtol=0, atol=1e-13 * np.max(np.abs(want)))
        with pytest.raises(IdentityRouteError, match="non-finite"):
            build_identity_table(dim, _name(pair), 2, root_extent=1e160)


@pytest.mark.parametrize(("dim", "q"), [(2, 3), (3, 2),
                                        pytest.param(3, 4, marks=FULL)])
def test_a_combination_read_at_another_kernels_entries(dim, q):
    # the use these tables are for: each has its own symmetry, and another
    # kernel's table reads them at its own representatives
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.recipes import (
        MOMENT_BASE,
        KernelRecipe,
        RecipeTerm,
        assemble_recipe_table,
    )

    names = [_name((a, a)) for a in range(dim)]
    terms = [RecipeTerm(-1.0, name) for name in names]
    if dim == 2:
        terms.append(RecipeTerm(1.0 / (2.0 * math.pi), MOMENT_BASE))
    trace, _ = assemble_recipe_table(
        KernelRecipe("trace", dim, tuple(terms)), LaplaceKernel(dim), q,
        {name: build_identity_table(dim, name, q)[0] for name in names})
    want, _ = build_identity_table(dim, "Laplace", q)
    for got, ref in zip(trace.get_reduced_table_data(),
                        want.get_reduced_table_data(), strict=True):
        assert np.max(np.abs(got - ref)) < REFERENCE_BAR[dim] * np.max(np.abs(ref))


def test_a_table_beyond_the_capped_nodes_is_refused(tmp_path):
    strict = IdentityBuildConfig(row_node_cap=4, route_threshold_cap=1.0)
    with _manager(tmp_path / "nft.sqlite") as mgr:
        for dim, name in ((3, "Biharmonic-Dxy"), (2, "Biharmonic-Dxx")):
            with pytest.raises(IdentityRouteError, match="no admissible route"):
                build_identity_table(dim, name, 3, config=strict)
            with pytest.raises(IdentityRouteError):
                register_identity_table(mgr, dim, name, 3, config=strict)
            with pytest.raises(KeyError):
                mgr.load_saved_table(dim, name, 3)


# }}}


# {{{ names and the table manager


def test_the_names_are_internal(tmp_path):
    # the others are the third derivatives
    names = {(dim, name) for dim, name in INTERNAL_IDENTITY_KERNELS
             if len(name.partition("-D")[2]) == 2}
    assert names == {(dim, _name(pair)) for dim in (2, 3) for pair in _pairs(dim)}
    offered = {*SUPPORTED_IDENTITY_KERNELS, *AUTOMATIC_IDENTITY_KERNELS}
    assert not offered & set(INTERNAL_IDENTITY_KERNELS)
    with _manager(tmp_path / "nft.sqlite") as mgr:
        for dim, name in names:
            assert name not in mgr.supported_kernels
            assert max_identity_order(dim, name) == 16
            pair = tuple("xyz".index(a) for a in name[-2:])
            assert mgr.get_sumpy_kernel(dim, name) == _kernel(dim, pair)
            assert mgr.get_kernel_function_type(dim, name) is None
        # one name per kernel, and only axes the dimension has
        for dim, name in ((3, "Biharmonic-Dyx"), (2, "Laplace-Dxx")):
            with pytest.raises(NotImplementedError, match="supported"):
                build_identity_table(dim, name, 2)
            with pytest.raises(RuntimeError, match="unsupported"):
                mgr.get_table(dim, name, 2)
        with pytest.raises(NotImplementedError, match="supported"):
            build_identity_table(2, "Biharmonic-Dxz", 2)
        with pytest.raises(ValueError, match="dimension"):
            mgr.get_table(2, "Biharmonic-Dxz", 2)
        with pytest.raises(ValueError, match="max_q_order"):
            build_identity_table(3, "Biharmonic-Dxx", 17)


@pytest.mark.parametrize("dim", [3, 2])
def test_records_of_two_levels(tmp_path, dim):
    path, q = tmp_path / "nft.sqlite", 2
    built = {}
    with _manager(path) as mgr:
        for pair, level in itertools.product(_pairs(dim), (0, 2)):
            want, cert = build_identity_table(dim, _name(pair), q,
                                              source_box_level=level)
            built[pair, level] = want
            # no queue: a Duffy build would take the scalar route
            table, recomputed = mgr.get_table(dim, _name(pair), q,
                                              source_box_level=level)
            assert recomputed
            assert table.provenance_method == "identity"
            assert table.provenance_rows_route_V == cert.rows_by_route["V"]
        single, _ = mgr.get_table(dim, "Biharmonic-Dxx", q, dtype=np.float32)
        assert single.dtype == np.float32
    with _manager(path, read_only=True) as mgr:
        for (pair, level), want in built.items():
            table, recomputed = mgr.get_table(dim, _name(pair), q,
                                              source_box_level=level)
            assert not recomputed
            assert table.integral_knl == _kernel(dim, pair)
            assert table.source_box_extent == 0.5**level
            for got, ref in zip(table.get_reduced_table_data(),
                                want.get_reduced_table_data(), strict=True):
                np.testing.assert_array_equal(got, ref)
            ids = np.arange(table.n_cases * q**(2 * dim))
            np.testing.assert_array_equal(_read_back(table, ids),
                                          _read_back(want, ids))


def test_the_manager_serves_them_as_recipe_bases_and_components(tmp_path):
    from volumential.tables.cache import TableRequest

    q = 2
    with _manager(tmp_path / "nft.sqlite") as mgr:
        req = TableRequest.from_args(3, "Biharmonic-Dxy", q)
        base = mgr._recipe_base_table(req, None, False)
        assert base.provenance_method == "identity"
        assert mgr._record_exists(req)
        # the covariant sets of second derivatives use the same names
        tables, _ = mgr.get_covariant_derivative_table_set(
            3, "Biharmonic", q, order=2)
        assert set(tables.canonical_tables) == {(0, 0), (0, 1)}
        got = tables.reconstruct_component_table((1, 2))
        want, _ = build_identity_table(3, "Biharmonic-Dyz", q)
        ids = np.arange(want.n_cases * q**6)
        np.testing.assert_allclose(_read_back(got, ids), _read_back(want, ids),
                                   rtol=0, atol=1e-13 * _table_scale(3, q, (1, 2)))


# }}}


# {{{ full accuracy


@FULL
@pytest.mark.parametrize(("dim", "q"), [(2, 8), (2, 12), (2, 16), (3, 8)])
def test_whole_tables_match_high_precision_references(dim, q):
    refs = [r for r in _references(dim, q) if r["case"] >= 0]
    for m, pair in enumerate(_pairs(dim)):
        table, _ = build_identity_table(dim, _name(pair), q)
        want = np.array([r["value"][m] for r in refs])
        got = np.array([table.get_entry_data(r["entry_id"]) for r in refs])
        worst = np.max(np.abs(got - want))
        assert worst < REFERENCE_BAR[dim] * _table_scale(dim, q, pair), pair


@FULL
@pytest.mark.parametrize("dim", [3, 2])
def test_every_row_has_a_route_at_every_order(dim):
    for q in range(1, 17):
        xi = 2.0 * _case_targets(dim, q) - 1.0
        setup = _setup(dim, q, (0, 1))
        for start in range(0, xi.shape[0], 20000):
            chunk = xi[start:start + 20000]
            plan = _plan(dim, chunk, setup)
            taken = plan.cost[np.arange(len(chunk)), plan.route]
            assert np.all(np.isfinite(taken)), q


# }}}
