# SPDX-License-Identifier: MIT
"""Tests of the identity-built biharmonic gradient near-field tables.

``volumential.tables.identity`` builds the ``Biharmonic-Dx`` and
``Biharmonic-Dy`` tables in 2D and, with ``Biharmonic-Dz``, in 3D: the target
derivatives of the biharmonic potential's.  These tests check

* the pieces: the derivative channels, the closed-form edge derivatives and
  the log term in 2D, the offset multiplication of the 3D slab rows, and the
  row routes against each other;
* the rows against independent computations: the high-precision references in
  ``test/reference_data``, an integration by parts whose face integrals are
  computed here, finite differences of the potential's rows, and the
  Laplacian;
* the tables against Duffy quadrature, every entry through the symmetry
  reconstruction, the level laws, the cache, and the automatic builder.

The recipes for the source derivatives are in ``test_table_recipes.py``.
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

from volumential.tables.cache import (
    NearFieldInteractionTableManager,
    TableRequest,
)
from volumential.tables.identity import (
    AUTOMATIC_IDENTITY_KERNELS,
    AxisAlignedBox,
    DistancePowerChannel,
    DistancePowerLogChannel,
    HomogeneousChannel,
    IdentityBuildConfig,
    IdentityRouteError,
    InverseDistanceChannel,
    PlanarChannel,
    build_identity_table,
    gradients,
    identity_cardinal_rows,
    legendre,
    max_identity_order,
    planar_routes,
    register_identity_table,
    routes,
)


try:
    from _opencl_test_utils import create_table_build_queue_or_skip
except ImportError:
    from test._opencl_test_utils import create_table_build_queue_or_skip


REFERENCE_DIR = pathlib.Path(__file__).parent / "reference_data"

#: Every row is within this of its component's table scale; the bars of the
#: 3D Laplace gradients and of the 2D tables.
REFERENCE_BAR = {3: 5e-12, 2: 1e-12}

FULL = pytest.mark.full_accuracy
EIGHT_PI = 8.0 * math.pi
PAIRS = [(dim, f"Biharmonic-D{a}") for dim in (2, 3) for a in "xyz"[:dim]]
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


def _names(dim):
    return [name for d, name in PAIRS if d == dim]


def _channel(dim, axis=None):
    cls = DistancePowerChannel if dim == 3 else DistancePowerLogChannel
    return cls(target_derivative=axis)


def _kernel(dim, axis):
    from sumpy.kernel import AxisTargetDerivative, BiharmonicKernel

    return AxisTargetDerivative(axis, BiharmonicKernel(dim))


def _setup(dim, q, axis, extent=1.0, config=None):
    make = routes.make_route_setup if dim == 3 else (
        planar_routes.make_planar_route_setup)
    return make(q, _channel(dim, axis), AxisAlignedBox(extent, dim=dim),
                config or IdentityBuildConfig())


def _plan(dim, xi, setup, extent=1.0):
    if dim == 3:
        return routes.plan_routes(xi, setup, AxisAlignedBox(extent))
    return planar_routes.plan_planar_routes(xi, setup)


@functools.cache
def _table_scale(dim, q, axis):
    return _setup(dim, q, axis).table_scale


def _skeleton(dim, q):
    from sumpy.kernel import BiharmonicKernel

    from volumential.tables.table import NearFieldInteractionTable

    return NearFieldInteractionTable(
        quad_order=q, dim=dim, sumpy_kernel=BiharmonicKernel(dim),
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False)


def _case_targets(dim, q):
    return _skeleton(dim, q)._get_case_target_points().reshape(dim, -1).T


def _references(dim, q):
    path = REFERENCE_DIR / f"identity_biharmonic{dim}d_gradient_references.csv"
    with open(path) as fh:
        records = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
    axes = "xyz"[:dim]
    return [{
        "case": int(rec["case_index"]),
        "point": tuple(float(rec[f"target_{a}"]) for a in axes),
        "mode": int(rec["mode_index"]),
        "entry_id": int(rec["entry_id"]),
        "class": rec["orbit_class"],
        "value": [float(rec[f"d{a}"]) for a in axes],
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
def test_gradient_channels(dim):
    value = _channel(dim)
    rng = np.random.default_rng(1)
    u = rng.uniform(-2, 2, (20, dim))
    for axis in range(dim):
        channel = _channel(dim, axis)
        assert isinstance(channel, HomogeneousChannel if dim == 3 else PlanarChannel)
        assert channel.degree == value.degree - 1
        assert channel.center_potential == 0.0
        assert channel == _channel(dim, axis) and channel != value
        assert gradients.value_channel(channel) == value
        # the derivative of the kernel in the target, by central differences
        step = 1e-5 * np.eye(dim)[axis]
        r2 = np.sum(u * u, axis=1)
        if dim == 3:
            got = channel.gradient_kernel(r2, u[:, axis])
            assert channel.offset_channel == InverseDistanceChannel()

            def f(d):
                return value.kernel(np.sum(d * d, axis=1))
        else:
            got = channel.kernel(u[:, 0], u[:, 1])
            assert channel.kernel(np.zeros(1), np.zeros(1))[0] == 0.0

            def f(d):
                return value.kernel(d[:, 0], d[:, 1])
        fd = (f(u - step) - f(u + step)) / 2e-5
        np.testing.assert_allclose(got, fd, rtol=0, atol=1e-8)
    assert getattr(value, "offset_channel", None) is None
    for bad in (dim, -1, True):
        with pytest.raises(ValueError, match="target_derivative"):
            _channel(dim, bad)


@pytest.mark.parametrize(("height", "axial"), [
    (0.3, 0.2), (-0.3, 0.2), (5.0, 0.0), (0.7, -1.3), (0.4, 4.5),
    (0.0, 1.5), (0.0, 0.3), (1e-300, -0.4), (0.0, 1.0), (0.0, -1.0),
])
def test_edge_derivatives_of_r2_log_r_against_adaptive_quadrature(height, axial):
    import mpmath as mp

    n = 7
    channel = DistancePowerLogChannel()
    h, eta = mp.mpf(height), mp.mpf(axial)
    pts = sorted({mp.mpf(-1), mp.mpf(1)} | ({eta} if -1 < axial < 1 else set()))
    for along in (True, False):
        got = channel.segment_gradient_moments(
            np.array([height]), np.array([axial]), n, along)[:, 0]

        def f(v, b, along=along):
            r2 = h * h + (v - eta) ** 2
            if r2 == 0:
                return mp.mpf(0)
            return -mp.legendre(b, v) * ((v - eta) if along else h) * (
                mp.log(r2) + 1)

        with mp.workdps(25):
            want = np.array([float(mp.quad(lambda v, b=b: f(v, b), pts))
                             for b in range(n)])
        scale = max(1.0, float(np.max(np.abs(want))))
        assert np.max(np.abs(got - want)) < 2e-14 * scale, along
    assert channel.segment_gradient_moments(
        np.zeros(0), np.zeros(0), n, True).shape == (n, 0)


@pytest.mark.parametrize("q", [1, 2, 3, 5])
def test_log_term_is_the_moment_of_the_displacement(q):
    nodes, weights = np.polynomial.legendre.leggauss(q)
    c = legendre.cardinal_change_of_basis(nodes)
    xi = np.array([[0.0, 0.0], [0.3, -0.7], [1.8, 2.5], [-1.0, 1.0]])
    w = np.multiply.outer(weights, weights)[:, :, None]
    for axis in range(2):
        term = _channel(2, axis).log_term(xi, c)
        # Gauss at the nodes is exact for the degree-1 factor at every order
        y = nodes[:, None, None] if axis == 0 else nodes[None, :, None]
        np.testing.assert_allclose(term, w * 2.0 * (xi[None, None, :, axis] - y),
                                   rtol=0, atol=2e-14)


def test_offset_face_moments_are_the_gradients_of_r():
    # -int P_b0 P_b1 offset / r over a face, by Gauss, at a height where it
    # converges
    n = 6
    h, e0, e1 = np.array([1.5, -2.0]), np.array([0.4, -1.2]), np.array([-0.3, 0.9])
    one_over_r = InverseDistanceChannel().face_moments_semianalytic(
        h, e0, e1, n + 1, 0, 60)
    v, w = np.polynomial.legendre.leggauss(60)
    wp = w * np.array([np.polynomial.legendre.legval(v, [0] * b + [1])
                       for b in range(n)])
    d0, d1 = v[:, None, None] - e0, v[None, :, None] - e1
    r = np.sqrt(h**2 + d0**2 + d1**2)
    for axis, value, offset in ((None, h, h), (0, e0, d0), (1, e1, d1)):
        got = gradients.offset_face_moments(one_over_r, axis, value, n)
        want = np.einsum("ai,bj,ijt->abt", wp, wp, -offset / r)
        assert got.shape == (n, n, 2)
        assert np.max(np.abs(got - want)) < 1e-13, axis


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


@pytest.mark.parametrize(("dim", "axis"), [
    (3, 0), (2, 0), (2, 1), pytest.param(3, 1, marks=FULL),
    pytest.param(3, 2, marks=FULL)])
def test_routes_agree_where_both_are_admissible(dim, axis):
    q = 4 if dim == 3 else 8
    region = AxisAlignedBox(2.0, dim=dim)  # the reference frame, shifted
    channel = _channel(dim, axis)
    setup = _setup(dim, q, axis, 2.0)
    extra = np.array([[3.0, 0.5, 0.2], [6.0, -4.0, 1.0], [1.2, 1.3, 0.1]])[:, :dim]
    xi = np.concatenate([2.0 * _case_targets(dim, q) - 1.0, extra])
    plan = _plan(dim, xi, setup, 2.0)
    tensor = 4  # the tensor route's code in both dimensions' plans
    pairs = [(0, k) for k in range(1, dim + 1)]
    pairs += [(k, tensor) for k in range(dim + 1)] + [(1, 2)]
    rng = np.random.default_rng(axis)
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
    for axis, name in enumerate(_names(dim)):
        rows = identity_cardinal_rows(np.array(keys), q, kernel_type=name)
        worst = np.max(np.abs(rows[at, modes] - want[:, axis]))
        assert worst < REFERENCE_BAR[dim] * _table_scale(dim, q, axis), name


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
    # d_k int l G = int (d_k l) G - [int l G over the two sides normal to k],
    # with the sides by Gauss, split at the target's foot, on this test's own
    # nodes; the first term from the potential's rows
    pts = np.array([[0.31, 0.62, 0.45], [1.3, 0.4, 0.8], [-0.7, 1.6, 0.2],
                    [2.2, 2.3, -1.4]])[:, :dim]
    nodes = np.polynomial.legendre.leggauss(q)[0] / 2 + 0.5
    derivative = gradients.cardinal_derivative_matrix(nodes)
    plus, minus = gradients.cardinal_end_values(2 * nodes - 1)
    potential = identity_cardinal_rows(pts, q, kernel_type="Biharmonic")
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

    def kernel(r2):
        if dim == 3:
            return -np.sqrt(r2) / EIGHT_PI
        return r2 * np.log(r2) / 2 / EIGHT_PI

    for axis, name in enumerate(_names(dim)):
        got = identity_cardinal_rows(pts, q, kernel_type=name)
        for x, values, row in zip(pts, potential, got, strict=True):
            moved = np.moveaxis(values.reshape((q,) * dim), axis, 0)
            want = np.tensordot(derivative, moved, axes=1)
            others = [j for j in range(dim) if j != axis]
            rules = [side_rule(x[j]) for j in others]
            for side, end in ((1.0, -plus), (0.0, minus)):
                r2 = (side - x[axis]) ** 2
                if dim == 3:
                    r2 = (r2 + (rules[0][0][:, None] - x[others[0]]) ** 2
                          + (rules[1][0][None, :] - x[others[1]]) ** 2)
                    face = rules[0][1] @ kernel(r2) @ rules[1][1].T
                else:
                    face = rules[0][1] @ kernel(
                        r2 + (rules[0][0] - x[others[0]]) ** 2)
                want = want + np.multiply.outer(end, face)
            want = np.moveaxis(want, 0, axis).ravel()
            assert np.max(np.abs(row - want)) < 1e-11 * np.max(np.abs(want)), (
                name, x)


@pytest.mark.parametrize("dim", [3, 2])
def test_rows_are_the_derivatives_of_the_potentials_and_their_laplacian(dim):
    q, step = 3, 1e-3
    pts = np.array([[1.6, 0.4, 0.5], [-0.7, 1.3, 1.5], [2.2, -0.8, 0.3],
                    [0.4, 0.3, 0.6]])[:, :dim]
    outside = slice(0, 3)
    laplacian = np.zeros((len(pts), q**dim))
    for axis, name in enumerate(_names(dim)):
        def diff(kernel_type, axis=axis):
            at = [identity_cardinal_rows(pts + j * step * np.eye(dim)[axis], q,
                                         kernel_type=kernel_type)
                  for j in (-2, -1, 1, 2)]
            return (at[0] - 8 * at[1] + 8 * at[2] - at[3]) / (12 * step)

        want = identity_cardinal_rows(pts, q, kernel_type=name)
        # the potential's fourth derivatives jump inside the box; not outside
        assert np.max(np.abs(diff("Biharmonic") - want)[outside]) < 1e-9 * np.max(
            np.abs(want))
        laplacian += diff(name)
    # as in test_laplacian_of_the_rows_is_the_laplace_rows
    want = -identity_cardinal_rows(pts, q)
    if dim == 2:
        w = np.polynomial.legendre.leggauss(q)[1] / 2
        want = want + np.outer(w, w).ravel()[None, :] / (2 * math.pi)
    assert np.max(np.abs(laplacian - want)[outside]) < 1e-9 * np.max(np.abs(want))


@pytest.mark.parametrize("dim", [3, 2])
def test_targets_on_the_boundary_are_finite_and_continuous(dim):
    q, pts = 3, SURFACE_TARGETS[dim]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for name in _names(dim):
            rows = identity_cardinal_rows(pts, q, kernel_type=name)
            assert np.all(np.isfinite(rows)), name
            for sign in (1.0, -1.0):
                near = identity_cardinal_rows(pts + sign * 1e-11, q,
                                              kernel_type=name)
                assert np.max(np.abs(near - rows)) < 1e-9 * np.max(np.abs(rows))


# }}}


# {{{ tables


@pytest.mark.parametrize(("dim", "name", "q", "level", "bar"), [
    (3, "Biharmonic-Dx", 1, 0, 1e-11), (3, "Biharmonic-Dz", 1, 1, 1e-11),
    (2, "Biharmonic-Dx", 1, 0, 1e-12), (2, "Biharmonic-Dy", 2, 0, 1e-12),
    (2, "Biharmonic-Dx", 2, 2, 1e-12),
    pytest.param(3, "Biharmonic-Dx", 2, 0, 1e-10, marks=FULL),
    pytest.param(3, "Biharmonic-Dy", 2, 1, 1e-10, marks=FULL),
])
def test_table_agrees_with_duffy(shared_table_cache, dim, name, q, level, bar):
    queue = create_table_build_queue_or_skip()
    duffy = shared_table_cache(dim, name, q, source_box_level=level, queue=queue,
                               builder="duffy")
    assert duffy.build_method == "DuffyRadial"
    table, cert = build_identity_table(dim, name, q, source_box_level=level)
    ids, values = table.get_reduced_table_data()
    ids_d, values_d = duffy.get_reduced_table_data()
    np.testing.assert_array_equal(ids, ids_d)
    assert np.max(np.abs(values - values_d)) < bar * np.max(np.abs(values_d))
    assert cert.n_representatives == ids_d.size
    np.testing.assert_array_equal(table.mode_normalizers, duffy.mode_normalizers)
    np.testing.assert_array_equal(table.kernel_exterior_normalizers,
                                  duffy.kernel_exterior_normalizers)
    assert table.kernel_type == duffy.kernel_type
    assert table.kernel_type_cached == duffy.kernel_type_cached
    assert table.source_box_extent == duffy.source_box_extent


@pytest.mark.parametrize(("dim", "q"), [(3, 2), (2, 2), (2, 3), (2, 4),
                                        pytest.param(3, 3, marks=FULL)])
def test_every_entry_reads_back_through_symmetry_reconstruction(dim, q):
    targets, nq = _case_targets(dim, q), q**dim
    for axis, name in enumerate(_names(dim)):
        table, cert = build_identity_table(dim, name, q)
        read = _read_back(table, np.arange(table.n_cases * nq * nq))
        rows = identity_cardinal_rows(targets, q, kernel_type=name)
        direct = np.moveaxis(rows.reshape(table.n_cases, nq, nq), 1, 2).ravel()
        scale = float(np.max(np.abs(direct)))
        assert np.max(np.abs(read - direct)) < REFERENCE_BAR[dim] * scale
        assert table.integral_knl == _kernel(dim, axis)
        # the certificate's scale is the table's size
        assert 0.5 * scale < cert.table_scale < 2.0 * scale
        assert sum(cert.rows_by_route.values()) == cert.n_rows


@pytest.mark.parametrize("dim", [3, 2])
def test_level_law(dim):
    from volumential.kernels.symmetry import inferred_scaling_spec

    # one table per level, as for the potential
    assert inferred_scaling_spec(_kernel(dim, 0)) is None
    q, axis = 3, dim - 1
    name = _names(dim)[axis]
    base, _ = build_identity_table(dim, name, q)
    ids, v0 = base.get_reduced_table_data()
    nq = q**dim
    case, rest = np.divmod(ids, nq * nq)
    mode, tgt = np.divmod(rest, nq)
    # d_k of int l_i |x - y|^2 / (8 pi), what a change of length adds in 2D
    x = base._get_case_target_points()[axis, case, tgt]
    y = np.asarray(base.q_points, dtype=np.float64)[mode, axis]
    extra = 0.0
    if dim == 2:
        extra = base.mode_normalizers[mode] * 2.0 * (x - y) / EIGHT_PI
    for kwargs, ratio in (({"source_box_level": 2}, 0.25),
                          ({"root_extent": 2.0}, 2.0),
                          ({"root_extent": 1e70}, 1e70)):
        got = build_identity_table(dim, name, q, **kwargs)[0]
        want = ratio**3 * (v0 + math.log(ratio) * extra)
        np.testing.assert_allclose(got.get_reduced_table_data()[1], want, rtol=0,
                                   atol=1e-13 * np.max(np.abs(want)))
    # ratio^3 is not a double
    with pytest.raises(IdentityRouteError, match="non-finite"):
        build_identity_table(dim, name, 2, root_extent=1e110)


@pytest.mark.parametrize("dim", [3, 2])
def test_a_table_beyond_the_capped_nodes_is_refused(tmp_path, dim):
    strict = IdentityBuildConfig(row_node_cap=4, route_threshold_cap=1.0)
    with _manager(tmp_path / "nft.sqlite") as mgr:
        for name in _names(dim):
            with pytest.raises(IdentityRouteError, match="no admissible route"):
                build_identity_table(dim, name, 3, config=strict)
            with pytest.raises(IdentityRouteError):
                register_identity_table(mgr, dim, name, 3, config=strict)
            with pytest.raises(KeyError):
                mgr.load_saved_table(dim, name, 3)


def test_the_planner_counts_the_extra_degree_of_the_slab_slices():
    # the slices of a 3D gradient slab need their moments to one more degree;
    # with a cap that some slices reach at that degree only, a plan made for
    # q moments fails in the evaluation
    q = 5
    setup = _setup(3, q, 1, config=IdentityBuildConfig(face_node_cap=30))
    assert setup.slab_order == q + 1
    xi = 2.0 * _case_targets(3, q) - 1.0
    plan = _plan(3, xi, setup)
    slabs = np.flatnonzero((plan.route > 0) & (plan.route < 4))
    done = []
    routes.evaluate_rows(xi[slabs], setup, _plan(3, xi[slabs], setup),
                         _channel(3, 1), AxisAlignedBox(1.0),
                         lambda i, _rows: done.append(i.size))
    assert sum(done) == slabs.size > 10000


# }}}


# {{{ the table manager


def test_the_automatic_builder_takes_every_order_up_to_24(tmp_path):
    with _manager(tmp_path / "nft.sqlite") as mgr:
        for dim, name in PAIRS:
            assert (dim, name) in AUTOMATIC_IDENTITY_KERNELS
            assert max_identity_order(dim, name) == 24
            for q in (1, 14, 16, 24, 25):
                req = TableRequest.from_args(dim, name, q)
                assert mgr._should_use_identity_builder(req, "auto", {}) == (q <= 24)
            with pytest.raises(ValueError, match="max_q_order"):
                build_identity_table(dim, name, 25)
        for name in ("Biharmonic-Dz", "Biharmonic-SrcDx"):
            with pytest.raises(NotImplementedError, match="supported"):
                build_identity_table(2, name, 3)


@pytest.mark.parametrize("dim", [3, 2])
def test_automatic_tables_of_two_levels_and_their_records(tmp_path, dim):
    path, q = tmp_path / "nft.sqlite", 2
    with _manager(path) as mgr:
        for name in _names(dim):
            for level in (0, 2):
                want, cert = build_identity_table(dim, name, q,
                                                  source_box_level=level)
                # no queue: a Duffy build would take the scalar route
                for expect_build in (True, False):
                    table, recomputed = mgr.get_table(dim, name, q,
                                                      source_box_level=level)
                    assert recomputed is expect_build
                    assert table.provenance_method == "identity"
                    for got, ref in zip(table.get_reduced_table_data(),
                                        want.get_reduced_table_data(), strict=True):
                        np.testing.assert_array_equal(got, ref)
                assert table.source_box_extent == 0.5**level
                assert table.provenance_rows_route_V == cert.rows_by_route["V"]


# }}}


# {{{ full accuracy


@FULL
@pytest.mark.parametrize(("dim", "q"), [(2, 8), (2, 12), (2, 16), (3, 8),
                                         (3, 12)])
def test_whole_tables_match_high_precision_references(dim, q):
    refs = [r for r in _references(dim, q) if r["case"] >= 0]
    for axis, name in enumerate(_names(dim)):
        table, _ = build_identity_table(dim, name, q)
        want = np.array([r["value"][axis] for r in refs])
        got = np.array([table.get_entry_data(r["entry_id"]) for r in refs])
        worst = np.max(np.abs(got - want))
        assert worst < REFERENCE_BAR[dim] * _table_scale(dim, q, axis), name


@FULL
@pytest.mark.parametrize("dim", [3, 2])
def test_every_row_has_a_route_at_every_order(dim):
    for q in range(1, 17):
        xi = 2.0 * _case_targets(dim, q) - 1.0
        setup = _setup(dim, q, 0)
        for start in range(0, xi.shape[0], 20000):
            chunk = xi[start:start + 20000]
            plan = _plan(dim, chunk, setup)
            taken = plan.cost[np.arange(len(chunk)), plan.route]
            assert np.all(np.isfinite(taken)), q


@FULL
@pytest.mark.parametrize("dim", [3, 2])
def test_volume_gradient_with_identity_tables_matches_duffy(
        fp64_queue, shared_table_cache, dim):
    try:
        from test_fmm_invariants import _solve_uniform
    except ImportError:
        from test.test_fmm_invariants import _solve_uniform

    q, nlevels = 3, 3 if dim == 3 else 4
    leaf = nlevels - 1
    knls = tuple(_kernel(dim, axis) for axis in range(dim))
    duffy, identity = {}, {}
    for knl, name in zip(knls, _names(dim), strict=True):
        duffy[repr(knl)] = [shared_table_cache(
            dim, name, q, source_box_level=leaf, queue=fp64_queue,
            builder="duffy")]
        identity[repr(knl)] = [build_identity_table(
            dim, name, q, source_box_level=leaf)[0]]

    def density(pts):
        return np.exp(-30.0 * np.sum((pts - 0.05) ** 2, axis=0))

    _, _, ref = _solve_uniform(fp64_queue, dim, q, nlevels, knls, duffy, density)
    _, _, new = _solve_uniform(fp64_queue, dim, q, nlevels, knls, identity, density)
    for p_ref, p_new in zip(ref, new, strict=True):
        assert np.max(np.abs(p_new - p_ref)) < 1e-8 * np.max(np.abs(p_ref))


# }}}
