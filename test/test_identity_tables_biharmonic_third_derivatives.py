# SPDX-License-Identifier: MIT
"""Tests of the identity-built third derivatives of the biharmonic kernels.

``volumential.tables.identity`` builds ``Biharmonic-Dxxx``, ``Biharmonic-Dxxy``
and so on, the third target derivatives of the biharmonic potential in 2D and
3D, as bases for the tables of the stresses and of the first derivatives of the
Stokeslet and Kelvin displacement.  These tests check

* the pieces: the kernels against finite differences, the closed-form line
  moments against adaptive quadrature, the two face methods and the row routes
  against each other;
* the rows against independent computations: the high-precision references in
  ``test/reference_data``, an integration by parts of the second derivatives'
  rows whose face integrals are computed here, and the traces, which are the
  Laplace gradient's rows.  The last two hold for targets inside the source box
  only if no contact term is missing;
* the tables against Duffy quadrature, every entry through the symmetry
  reconstruction, the level law, and the cache.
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
)
from volumential.tables.identity.third_derivatives import (
    DistanceThirdDerivativeChannel,
    PowerLogThirdDerivativeChannel,
    _cubic_line_moments,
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
#: The normalization of the biharmonic kernel, ``r`` or ``r^2 log r`` without it.
SCALE = {3: -1.0 / (8.0 * math.pi), 2: 1.0 / (8.0 * math.pi)}

INSIDE_TARGETS = np.array([
    [0.31, 0.62, 0.45], [0.5, 0.5, 0.5], [0.04, 0.97, 0.7], [0.88, 0.002, 0.999]])
OUTSIDE_TARGETS = np.array([[1.3, 0.4, 0.8], [-0.7, 1.6, 0.2], [2.2, 2.3, -1.4]])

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


def _triples(dim):
    return list(itertools.combinations_with_replacement(range(dim), 3))


def _name(axes):
    return "Biharmonic-D" + "".join("xyz"[a] for a in axes)


def _channel(dim, axes):
    cls = (DistanceThirdDerivativeChannel if dim == 3
           else PowerLogThirdDerivativeChannel)
    return cls(axes)


def _kernel(dim, axes):
    from sumpy.kernel import AxisTargetDerivative, BiharmonicKernel

    kernel = BiharmonicKernel(dim)
    for axis in reversed(axes):
        kernel = AxisTargetDerivative(axis, kernel)
    return kernel


def _values(dim, axes, d):
    """The channel's kernel at the offsets *d*, a sequence of arrays."""
    channel = _channel(dim, axes)
    if dim == 2:
        return channel.kernel(*d)
    return channel.displacement_kernel(*d, sum(x * x for x in d))


def _setup(dim, q, axes, extent=1.0):
    make = routes.make_route_setup if dim == 3 else (
        planar_routes.make_planar_route_setup)
    return make(q, _channel(dim, axes), AxisAlignedBox(extent, dim=dim),
                IdentityBuildConfig())


def _plan(dim, xi, setup, extent=1.0):
    if dim == 3:
        return routes.plan_routes(xi, setup, AxisAlignedBox(extent))
    return planar_routes.plan_planar_routes(xi, setup)


@functools.cache
def _table_scale(dim, q, axes):
    return _setup(dim, q, axes).table_scale


@functools.cache
def _case_targets(dim, q):
    from sumpy.kernel import BiharmonicKernel

    from volumential.tables.table import NearFieldInteractionTable

    table = NearFieldInteractionTable(
        quad_order=q, dim=dim, sumpy_kernel=BiharmonicKernel(dim),
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False)
    return table._get_case_target_points().reshape(dim, -1).T


@functools.cache
def _references(dim, q):
    """Entry data of ``generate_stress_references.py`` as biharmonic derivatives."""
    with open(REFERENCE_DIR / f"stress{dim}d_references.csv") as fh:
        records = [rec for rec in csv.DictReader(ln for ln in fh if ln[0] != "#")
                   if int(rec["q_order"]) == q]
    points = np.array([[float(rec[f"target_{a}"]) for a in "xyz"[:dim]]
                       for rec in records])
    column = functools.cache(
        lambda name: np.array([float(rec[name]) for rec in records]))
    values = {}
    for i, j, k in _triples(dim):
        trace = ((i == j) * column("xyz"[k]) + (i == k) * column("xyz"[j])
                 + (j == k) * column("xyz"[i]))
        cube = column("xyz"[i] + "xyz"[j] + "xyz"[k])
        # of r and r^2 log r, with d the target minus the source
        values[i, j, k] = SCALE[dim] * (
            3 * cube - trace if dim == 3 else 2 * trace - 4 * cube)
    return {
        "point": points,
        "mode": np.array([int(rec["mode_index"]) for rec in records]),
        "case": np.array([int(rec["case_index"]) for rec in records]),
        "entry_id": np.array([int(rec["entry_id"]) for rec in records]),
        "class": [rec["orbit_class"] for rec in records],
        "value": values,
    }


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
    r = np.sqrt(np.sum(u * u, axis=1))
    step = 1e-5

    def second(pair, d):
        if dim == 3:
            return DistanceHessianChannel(pair).displacement_kernel(
                *d.T, np.sum(d * d, axis=1))
        return PowerLogHessianChannel(pair).kernel(*d.T)

    values = {}
    for i, j, k in _triples(dim):
        channel = _channel(dim, (i, j, k))
        assert channel.dim == dim
        assert channel.degree == 1 - dim
        assert channel.scale == SCALE[dim]
        got = _values(dim, (i, j, k), u.T)
        # d = u - xi: the target derivative is minus that in the offset
        shift = step * np.eye(dim)[i]
        fd = (second((j, k), u - shift) - second((j, k), u + shift)) / (2 * step)
        np.testing.assert_allclose(got, fd, rtol=0, atol=1e-7 / np.min(r)**4)
        # where the kernel is representable and r^5 is not
        for big in (1e-100, 1e100):
            far = _values(dim, (i, j, k), big * u.T)
            np.testing.assert_allclose(far * big**(dim - 1), got, rtol=1e-13,
                                       atol=1e-14)
        if dim == 2:
            assert channel.has_log_term is False
            assert channel.kernel(np.zeros(1), np.zeros(1))[0] == 0.0
        # the centre: the row sum of the identity at the box's centre
        assert channel.center_potential == 0.0
        centre = identity_cardinal_rows(
            np.full((1, dim), 1.0), 1, source_box_extent=2.0,
            kernel_type=_name((i, j, k)))
        assert abs(centre[0, 0]) < 1e-15
        for axes in itertools.permutations((i, j, k)):
            values[axes] = got
    for k in range(dim):
        trace = sum(values[a, a, k] for a in range(dim))
        want = 2 * u[:, k] / r**3 if dim == 3 else -4 * u[:, k] / r**2
        np.testing.assert_allclose(trace, want, rtol=1e-11, atol=1e-12)
    for bad in ((1, 0, 0), (0, 1, dim), (0, 1), (0, True, 1), 0, [0, 0, 1]):
        with pytest.raises(ValueError, match="component"):
            _channel(dim, bad)


def _breakpoints(delta, axial):
    import mpmath as mp

    near = [axial]
    size = max(delta, 1e-3)
    while size < 2.0:
        near += [axial - size, axial + size]
        size *= 4.0
    return sorted({mp.mpf(-1), mp.mpf(1)}
                  | {mp.mpf(p) for p in near if -1.0 < p < 1.0})


@pytest.mark.parametrize(("delta", "axial"), [
    (0.3, 0.2), (5.0, 0.0), (0.7, -1.3), (0.4, 4.5), (0.0, 1.5), (0.0, -1.01),
    (0.01, 0.3), (0.02, 1.0), (1e-3, 1.001),
])
def test_line_moments_against_adaptive_quadrature(delta, axial):
    import mpmath as mp

    n = 7
    d, eta = mp.mpf(delta), mp.mpf(axial)
    got = _cubic_line_moments(np.array([delta])**2, np.array([axial]), n)
    kernels = (lambda v, r: (v - eta) / r**3, lambda v, r: d**2 / r**3,
               lambda v, r: d**2 * (v - eta) / r**5, lambda v, r: d**4 / r**5)
    with mp.workdps(25):
        for values, kernel in zip(got, kernels, strict=True):
            want = np.array([float(mp.quad(
                lambda v, b=b, kernel=kernel: mp.legendre(b, v) * kernel(
                    v, mp.sqrt(d * d + (v - eta)**2)),
                _breakpoints(delta, axial))) for b in range(n)])
            scale = float(np.max(np.abs(want)))
            assert np.max(np.abs(values[:, 0] - want)) <= 1e-13 * scale


@pytest.mark.parametrize(("height", "axial"), [
    (0.3, 0.2), (-0.3, 0.2), (5.0, 0.0), (0.7, -1.3), (0.4, 4.5), (0.0, 1.5),
    (1e-3, 0.3), (-1e-4, 1.0), (1e-5, -1.0001),
])
def test_edge_moments_of_the_2d_kernel_against_adaptive_quadrature(height, axial):
    import mpmath as mp

    n = 7
    h, eta = mp.mpf(height), mp.mpf(axial)
    pts = _breakpoints(abs(height), axial)
    for axes in _triples(2):
        i, j, k = axes
        for normal in range(2):
            got = _channel(2, axes).edge_moments(
                np.array([height]), np.array([axial]), n, normal)[:, 0]

            def f(v, b, i=i, j=j, k=k, normal=normal):
                d = [None, None]
                d[normal], d[1 - normal] = h, v - eta
                r2 = h * h + (v - eta)**2
                trace = (i == j) * d[k] + (i == k) * d[j] + (j == k) * d[i]
                return mp.legendre(b, v) * (
                    4 * d[i] * d[j] * d[k] / r2 - 2 * trace) / r2

            with mp.workdps(25):
                want = np.array([float(mp.quad(lambda v, b=b, f=f: f(v, b), pts))
                                 for b in range(n)])
            scale = max(1.0, float(np.max(np.abs(want))))
            assert np.max(np.abs(got - want)) < 5e-14 * scale, (axes, normal)
    empty = _channel(2, (0, 0, 0)).edge_moments(np.zeros(0), np.zeros(0), n, 0)
    assert empty.shape == (n, 0)


def test_edge_moments_on_the_edge_are_finite():
    # principal values on the open segment, 0 at its ends, where the weight is
    for axes in _triples(2):
        for normal in range(2):
            got = _channel(2, axes).edge_moments(
                np.zeros(4), np.array([0.3, -0.7, 1.0, -1.0]), 5, normal)
            assert np.all(np.isfinite(got))
            assert np.all(got[:, 2:] == 0.0)


def test_the_two_face_methods_agree_with_gauss_quadrature():
    n = 6
    h = np.array([1.5, -1.1, 0.7])
    e0, e1 = np.array([0.4, -1.2, 0.1]), np.array([-0.3, 0.9, -1.4])
    v, w = np.polynomial.legendre.leggauss(80)
    wp = w * np.array([np.polynomial.legendre.legval(v, [0] * b + [1])
                       for b in range(n)])
    for normal, axes in itertools.product(range(3), _triples(3)):
        others = [a for a in range(3) if a != normal]
        d = [None] * 3
        d[normal] = np.broadcast_to(h, (80, 80, 3))
        d[others[0]] = np.broadcast_to(v[:, None, None] - e0, (80, 80, 3))
        d[others[1]] = np.broadcast_to(v[None, :, None] - e1, (80, 80, 3))
        want = np.einsum("ai,bj,ijt->abt", wp, wp, _values(3, axes, d))
        face = _channel(3, axes).face_channel(normal)
        for axis in (0, 1):
            got = face.face_moments_semianalytic(h, e0, e1, n, axis, 80)
            assert np.max(np.abs(got - want)) < 1e-13, (normal, axes, axis)
        got = face.face_moments_recurrence(h, e0, e1, n)
        # the recurrence grows away from the face
        assert np.max(np.abs(got - want)) < 1e-10, (normal, axes)


def test_a_face_next_to_the_target_takes_the_recurrence():
    # the semi-analytic rule would need more nodes than the budget; its weight
    # is the height
    n, height = 8, np.array([2e-2, -1e-2])
    e0, e1 = np.array([0.31, -0.6]), np.array([-0.2, 0.95])
    for axes in _triples(3):
        face = _channel(3, axes).face_channel(1)
        a = face.face_moments_recurrence(height, e0, e1, n)
        b = face.face_moments_semianalytic(height, e0, e1, n, 0, 2000)
        assert np.max(np.abs(height * (a - b))) < 1e-13
    table, cert = build_identity_table(3, "Biharmonic-Dxyz", 5)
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


@pytest.mark.parametrize(("dim", "axes"), [
    (3, (0, 0, 0)), (3, (0, 1, 2)), (2, (0, 0, 0)), (2, (0, 0, 1)), (2, (0, 1, 1)),
    *(pytest.param(3, axes, marks=FULL) for axes in _triples(3)
      if axes not in ((0, 0, 0), (0, 1, 2)))])
def test_routes_agree_where_both_are_admissible(dim, axes):
    q = 4 if dim == 3 else 8
    region = AxisAlignedBox(2.0, dim=dim)  # the reference frame, shifted
    channel = _channel(dim, axes)
    setup = _setup(dim, q, axes, 2.0)
    extra = np.array([[3.0, 0.5, 0.2], [6.0, -4.0, 1.0], [1.2, 1.3, 0.1]])[:, :dim]
    xi = np.concatenate([2.0 * _case_targets(dim, q) - 1.0, extra])
    plan = _plan(dim, xi, setup, 2.0)
    tensor = 4  # the tensor route's code in both dimensions' plans
    pairs = [(0, k) for k in range(1, dim + 1)]
    pairs += [(k, tensor) for k in range(dim + 1)] + [(1, 2)]
    rng = np.random.default_rng(sum(axes))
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
    assert len(refs["mode"]) >= 100
    keys, at = np.unique(refs["point"], axis=0, return_inverse=True)
    for axes in _triples(dim):
        rows = identity_cardinal_rows(keys, q, kernel_type=_name(axes))
        worst = np.max(np.abs(
            rows[at.ravel(), refs["mode"]] - refs["value"][axes]))
        assert worst < REFERENCE_BAR[dim] * _table_scale(dim, q, axes), axes


@pytest.mark.parametrize("dim", [3, 2])
def test_references_cover_every_class_and_the_boundary(dim):
    classes = {
        3: {"self", "same-face", "same-edge", "same-corner", "finer-1", "finer-2",
            "finer-3", "coarser-1", "coarser-2", "coarser-3"},
        2: {"self", "same-edge", "same-corner", "finer-1", "finer-2", "coarser-1",
            "coarser-2"},
    }[dim]
    for q in (3, 5, 8, 12, 16):
        found = {name.removesuffix("-plane").removesuffix("-line")
                 for name in _references(dim, q)["class"]}
        assert classes <= found, q
        assert ("surface" in found) == (q in (3, 8)), q


@pytest.mark.parametrize(("dim", "q"), [(2, 2), (2, 5), (3, 2), (3, 4),
                                        pytest.param(3, 5, marks=FULL)])
def test_rows_satisfy_the_integration_by_parts(dim, q):
    # d_i int l d_jk G = int (d_i l) d_jk G - [int l d_jk G over the two sides
    # normal to i], with the sides by Gauss, graded toward the target's foot, on
    # this test's own nodes; the first term from the second derivatives' rows.
    # A contact term left out would show as a multiple of l at the targets inside.
    pts = np.concatenate([INSIDE_TARGETS, OUTSIDE_TARGETS])[:, :dim]
    nodes = np.polynomial.legendre.leggauss(q)[0] / 2 + 0.5
    derivative = gradients.cardinal_derivative_matrix(nodes)
    plus, minus = gradients.cardinal_end_values(2 * nodes - 1)
    gx, gw = np.polynomial.legendre.leggauss(24)

    def side_rule(foot):
        cuts = {0.0, 1.0} | {foot + s * 4.0**-m for s in (-1, 1) for m in range(8)}
        cuts = sorted(c for c in cuts | {foot} if 0.0 <= c <= 1.0)
        x = np.concatenate([a + (b - a) * (gx + 1) / 2
                            for a, b in itertools.pairwise(cuts)])
        w = np.concatenate([(b - a) / 2 * gw
                            for a, b in itertools.pairwise(cuts)])
        cardinals = np.array([np.prod([(x - nodes[i]) / (nodes[j] - nodes[i])
                                       for i in range(q) if i != j], axis=0)
                              * np.ones_like(x) for j in range(q)])
        return x, cardinals * w

    def second(j, k, offset, r2):
        product = offset[j] * offset[k] / r2
        if dim == 3:
            return SCALE[3] * ((j == k) - product) / np.sqrt(r2)
        return SCALE[2] * ((j == k) * (np.log(r2) + 1) + 2 * product)

    rows = {pair: identity_cardinal_rows(pts, q, kernel_type=_name(pair))
            for pair in itertools.combinations_with_replacement(range(dim), 2)}
    # every way to split off one derivative
    for i, (j, k) in itertools.product(range(dim), rows):
        axes = tuple(sorted((i, j, k)))
        got = identity_cardinal_rows(pts, q, kernel_type=_name(axes))
        for x, values, row in zip(pts, rows[j, k], got, strict=True):
            moved = np.moveaxis(values.reshape((q,) * dim), i, 0)
            want = np.tensordot(derivative, moved, axes=1)
            others = [a for a in range(dim) if a != i]
            rules = [side_rule(x[a]) for a in others]
            shapes = [(-1, 1), (1, -1)] if dim == 3 else [(-1,)]
            for side, end in ((1.0, -plus), (0.0, minus)):
                offset = {i: x[i] - side}
                for a, (y, _), shape in zip(others, rules, shapes, strict=True):
                    offset[a] = x[a] - y.reshape(shape)
                on_side = second(j, k, offset, sum(d**2 for d in offset.values()))
                face = rules[0][1] @ on_side
                if dim == 3:
                    face = face @ rules[1][1].T
                want = want + np.multiply.outer(end, face)
            want = np.moveaxis(want, 0, i).ravel()
            assert np.max(np.abs(row - want)) < 1e-11 * np.max(np.abs(want)), (
                i, j, k, x)


@pytest.mark.parametrize(("dim", "q"), [
    (2, 1), (2, 3), (2, 8), (3, 1), (3, 3), (3, 5),
    *(pytest.param(dim, q, marks=FULL)
      for dim, q in ((2, 12), (2, 16), (3, 8), (3, 12), (3, 14)))])
def test_the_traces_are_the_laplace_gradient(dim, q):
    # the Laplacian of -r / (8 pi) is -1 / (4 pi r), that of r^2 log r / (8 pi)
    # is (log r + 1) / (2 pi); the gradient has no term at the target either
    targets = _case_targets(dim, q)
    if q > 3:
        rng = np.random.default_rng(q)
        targets = targets[rng.choice(len(targets), 300, replace=False)]
    targets = np.concatenate([np.unique(targets, axis=0)[:1000],
                              INSIDE_TARGETS[:, :dim], SURFACE_TARGETS[dim]])
    rows = {axes: identity_cardinal_rows(targets, q, kernel_type=_name(axes))
            for axes in _triples(dim)}
    for k in range(dim):
        trace = sum(rows[tuple(sorted((a, a, k)))] for a in range(dim))
        want = -identity_cardinal_rows(
            targets, q, kernel_type=f"Laplace-D{'xyz'[k]}")
        worst = np.max(np.abs(trace - want))
        assert worst < REFERENCE_BAR[dim] * np.max(np.abs(want)), k


@pytest.mark.parametrize("dim", [3, 2])
def test_targets_on_the_boundary_are_finite_and_continuous(dim):
    q, pts = 3, SURFACE_TARGETS[dim]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for axes in _triples(dim):
            rows = identity_cardinal_rows(pts, q, kernel_type=_name(axes))
            assert np.all(np.isfinite(rows)), axes
            for sign in (1.0, -1.0):
                near = identity_cardinal_rows(pts + sign * 1e-11, q,
                                              kernel_type=_name(axes))
                assert np.max(np.abs(near - rows)) < 1e-8 * np.max(np.abs(rows))


# }}}


# {{{ tables


@pytest.mark.parametrize(("dim", "name", "q", "level"), [
    (3, "Biharmonic-Dxxx", 1, 0), (3, "Biharmonic-Dxyz", 1, 1),
    (2, "Biharmonic-Dxxx", 1, 0), (2, "Biharmonic-Dxxy", 2, 0),
    (2, "Biharmonic-Dyyy", 2, 2),
    pytest.param(3, "Biharmonic-Dxxy", 2, 0, marks=FULL),
    pytest.param(3, "Biharmonic-Dzzz", 2, 1, marks=FULL),
])
def test_table_agrees_with_duffy(tmp_path, dim, name, q, level):
    from volumential.tables.table import DuffyBuildConfig

    queue = create_table_build_queue_or_skip()
    config = DuffyBuildConfig(regular_quad_order=40, radial_quad_order=121)
    with _manager(tmp_path / "duffy.sqlite") as mgr:
        duffy, _ = mgr.get_table(dim, name, q, source_box_level=level, queue=queue,
                                 build_config=config)
    bar = {3: 1e-11, 2: 1e-12}[dim]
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
    for axes in _triples(dim):
        table, cert = build_identity_table(dim, _name(axes), q)
        read = _read_back(table, np.arange(table.n_cases * nq * nq))
        rows = identity_cardinal_rows(targets, q, kernel_type=_name(axes))
        direct = np.moveaxis(rows.reshape(table.n_cases, nq, nq), 1, 2).ravel()
        scale = float(np.max(np.abs(direct)))
        assert np.max(np.abs(read - direct)) < REFERENCE_BAR[dim] * scale
        assert table.integral_knl == _kernel(dim, axes)
        # odd in the target's offset
        info = table._get_orbit_canonical_info()
        signs = set(np.unique(np.asarray(info["canonical_scales"])))
        assert signs - {0.0} == {-1.0, 1.0}
        # the certificate's scale is the table's size
        assert 0.4 * scale < cert.table_scale < 2.5 * scale
        assert sum(cert.rows_by_route.values()) == cert.n_rows


@pytest.mark.parametrize("dim", [3, 2])
def test_level_law(dim):
    # homogeneous, without a log term in 2D either: a table scales by the length
    q = 3
    for axes in ((0, 0, 0), (0, 0, 1)):
        v0 = build_identity_table(dim, _name(axes), q)[0].get_reduced_table_data()[1]
        for kwargs, ratio in (({"source_box_level": 2}, 0.25),
                              ({"root_extent": 2.0}, 2.0),
                              ({"root_extent": 1e70}, 1e70)):
            got = build_identity_table(dim, _name(axes), q, **kwargs)[0]
            want = ratio * v0
            np.testing.assert_allclose(got.get_reduced_table_data()[1], want,
                                       rtol=0, atol=1e-13 * np.max(np.abs(want)))


def test_a_table_beyond_the_capped_nodes_is_refused(tmp_path):
    strict = IdentityBuildConfig(row_node_cap=4, route_threshold_cap=1.0)
    with _manager(tmp_path / "nft.sqlite") as mgr:
        for dim, name in ((3, "Biharmonic-Dxyz"), (2, "Biharmonic-Dxxx")):
            with pytest.raises(IdentityRouteError, match="no admissible route"):
                build_identity_table(dim, name, 3, config=strict)
            with pytest.raises(IdentityRouteError):
                register_identity_table(mgr, dim, name, 3, config=strict)
            with pytest.raises(KeyError):
                mgr.load_saved_table(dim, name, 3)


# }}}


# {{{ names and the table manager


def test_the_names_are_internal(tmp_path):
    names = {(dim, name) for dim, name in INTERNAL_IDENTITY_KERNELS
             if len(name.partition("-D")[2]) == 3}
    assert names == {(dim, _name(axes)) for dim in (2, 3) for axes in _triples(dim)}
    assert not {*SUPPORTED_IDENTITY_KERNELS, *AUTOMATIC_IDENTITY_KERNELS} & names
    with _manager(tmp_path / "nft.sqlite") as mgr:
        for dim, name in names:
            assert name not in mgr.supported_kernels
            assert max_identity_order(dim, name) == 16
            axes = tuple("xyz".index(a) for a in name[-3:])
            assert mgr.get_sumpy_kernel(dim, name) == _kernel(dim, axes)
            assert mgr.get_kernel_function_type(dim, name) is None
        # one name per kernel, and only axes the dimension has
        for dim, name in ((3, "Biharmonic-Dyxx"), (3, "Laplace-Dxxx"),
                          (3, "Biharmonic-Dxxxx")):
            with pytest.raises(NotImplementedError, match="supported"):
                build_identity_table(dim, name, 2)
            with pytest.raises(RuntimeError, match="unsupported"):
                mgr.get_table(dim, name, 2)
        with pytest.raises(NotImplementedError, match="supported"):
            build_identity_table(2, "Biharmonic-Dxxz", 2)
        with pytest.raises(ValueError, match="dimension"):
            mgr.get_table(2, "Biharmonic-Dxxz", 2)
        with pytest.raises(ValueError, match="max_q_order"):
            build_identity_table(3, "Biharmonic-Dxxx", 17)


@pytest.mark.parametrize("dim", [3, 2])
def test_records_of_two_levels(tmp_path, dim):
    path, q = tmp_path / "nft.sqlite", 2
    built = {}
    with _manager(path) as mgr:
        for axes, level in itertools.product(_triples(dim), (0, 2)):
            want, cert = build_identity_table(dim, _name(axes), q,
                                              source_box_level=level)
            built[axes, level] = want
            # no queue: a Duffy build would take the scalar route
            table, recomputed = mgr.get_table(dim, _name(axes), q,
                                              source_box_level=level)
            assert recomputed
            assert table.provenance_method == "identity"
            assert table.provenance_rows_route_V == cert.rows_by_route["V"]
        single, _ = mgr.get_table(dim, "Biharmonic-Dxxx", q, dtype=np.float32)
        assert single.dtype == np.float32
    with _manager(path, read_only=True) as mgr:
        for (axes, level), want in built.items():
            table, recomputed = mgr.get_table(dim, _name(axes), q,
                                              source_box_level=level)
            assert not recomputed
            assert table.integral_knl == _kernel(dim, axes)
            assert table.source_box_extent == 0.5**level
            for got, ref in zip(table.get_reduced_table_data(),
                                want.get_reduced_table_data(), strict=True):
                np.testing.assert_array_equal(got, ref)


def test_a_record_is_not_served_to_another_kernel_of_the_same_name(tmp_path):
    from sumpy.kernel import LaplaceKernel

    path, name, q = tmp_path / "nft.sqlite", "Biharmonic-Dxxx", 1
    queue = create_table_build_queue_or_skip()
    other = LaplaceKernel(2)
    with _manager(path) as mgr:
        own, _ = mgr.get_table(2, name, q)
        assert not mgr.get_table(2, name, q, sumpy_knl=_kernel(2, (0, 0, 0)))[1]
        want, _ = mgr.get_table(2, "mine", q, sumpy_knl=other, queue=queue)
    with _manager(path, read_only=True) as mgr, pytest.raises(
            (KeyError, RuntimeError)):
        mgr.get_table(2, name, q, sumpy_knl=other)
    with _manager(path) as mgr:
        table, recomputed = mgr.get_table(2, name, q, sumpy_knl=other, queue=queue)
        assert recomputed
        np.testing.assert_array_equal(
            table.get_reduced_table_data()[1], want.get_reduced_table_data()[1])
        # a record of the caller's own under this name is not taken for the base
        table, _ = mgr.get_table(2, name, q, builder="identity")
        np.testing.assert_array_equal(
            table.get_reduced_table_data()[1], own.get_reduced_table_data()[1])


# }}}


# {{{ full accuracy


@FULL
@pytest.mark.parametrize(("dim", "q"), [(2, 8), (2, 12), (2, 16), (3, 8)])
def test_whole_tables_match_high_precision_references(dim, q):
    refs = _references(dim, q)
    entries = np.flatnonzero(refs["case"] >= 0)
    for axes in _triples(dim):
        table, _ = build_identity_table(dim, _name(axes), q)
        got = np.array([table.get_entry_data(int(refs["entry_id"][e]))
                        for e in entries])
        worst = np.max(np.abs(got - refs["value"][axes][entries]))
        assert worst < REFERENCE_BAR[dim] * _table_scale(dim, q, axes), axes


@FULL
@pytest.mark.parametrize("dim", [3, 2])
def test_every_row_has_a_route_at_every_order(dim):
    for q in range(1, 17):
        xi = 2.0 * _case_targets(dim, q) - 1.0
        setup = _setup(dim, q, (0, 0, 1))
        for start in range(0, xi.shape[0], 20000):
            chunk = xi[start:start + 20000]
            plan = _plan(dim, chunk, setup)
            taken = plan.cost[np.arange(len(chunk)), plan.route]
            assert np.all(np.isfinite(taken)), q


# }}}
