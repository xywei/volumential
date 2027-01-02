# SPDX-License-Identifier: MIT
"""Tests of the identity-built near-field tables of the powers of the distance.

``volumential.tables.identity`` builds ``r^p`` in 3D (``p`` from -1 to 10) and
``r^p log r`` and ``r^p`` for even ``p`` up to 10 in 2D, by name
(:data:`~volumential.tables.identity.layout.POWER_IDENTITY_KERNELS`).  The tests
check

* the lowest powers against the Laplace and biharmonic tables;
* edge and face moments of the higher powers against tensor and adaptive
  quadrature, and the two face methods against each other;
* rows against the high-precision entries in ``test/reference_data``, whose
  generator does not reduce by homogeneity;
* even powers, which are polynomials, against exact rational integration;
* the Laplacian, which lowers the power by two;
* whole tables: the read-back through the symmetries, the change of box size
  and Duffy quadrature.
"""

from __future__ import annotations

import csv
import itertools
import math
import pathlib
from fractions import Fraction

import numpy as np
import pytest

from volumential.tables.identity import (
    HIGHEST_POWER,
    POWER_IDENTITY_KERNELS,
    AxisAlignedBox,
    DistancePowerChannel,
    DistancePowerLogChannel,
    EvenPowerChannel,
    HomogeneousChannel,
    IdentityBuildConfig,
    PlanarChannel,
    PowerSeriesAccuracyEstimate,
    build_identity_table,
    estimate_power_series_accuracy,
    identity_cardinal_rows,
    max_power_series_theta,
    planar_routes,
    register_identity_table,
    routes,
    validate_power_series_accuracy,
)
from volumential.tables.identity.legendre import (
    cardinal_change_of_basis,
    legendre_values,
)


REFERENCE_DIR = pathlib.Path(__file__).parent / "reference_data"

#: Every entry is within this of the largest one of its order and power.
REFERENCE_BAR = 1e-12

SINGULAR = [(dim, name) for dim, name in POWER_IDENTITY_KERNELS
            if name.startswith("PowerLog") or (dim == 3 and int(name[5:]) % 2)]
ODD_POWERS = range(3, HIGHEST_POWER + 1, 2)
EVEN_POWERS = range(4, HIGHEST_POWER + 1, 2)


def _power(name):
    return int(name.removeprefix("Power").removeprefix("Log"))


def _references(dim, q):
    with open(REFERENCE_DIR / f"identity_power{dim}d_references.csv") as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    return [rec for rec in csv.DictReader(lines) if int(rec["q_order"]) == q]


# {{{ the names and the channels


def test_the_powers_built():
    assert (3, "Power-1") in POWER_IDENTITY_KERNELS
    assert (3, "Power9") in SINGULAR and (3, "Power4") not in SINGULAR
    assert (2, "PowerLog10") in SINGULAR and (2, "Power10") not in SINGULAR
    for dim, name in ((3, "Power-2"), (3, "Power11"), (3, "PowerLog2"),
                      (2, "Power3"), (2, "PowerLog12"), (2, "PowerLog3")):
        with pytest.raises(NotImplementedError, match="supported"):
            build_identity_table(dim, name, 2)
    assert isinstance(DistancePowerChannel(power=5), HomogeneousChannel)
    assert isinstance(DistancePowerLogChannel(power=6), PlanarChannel)
    # target derivatives are those of the biharmonic kernels only
    with pytest.raises(ValueError, match="derivatives"):
        DistancePowerChannel(power=3, target_derivative=0)
    with pytest.raises(ValueError, match="derivatives"):
        DistancePowerLogChannel(power=4, target_derivative=1)
    for bad in (3, 12, -2, True, 2.0):
        with pytest.raises(ValueError, match="power"):
            EvenPowerChannel(power=bad)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="dim"):
        EvenPowerChannel(dim=4)


def test_the_table_manager_refuses_them(tmp_path):
    from volumential.tables.cache import NearFieldInteractionTableManager

    with (NearFieldInteractionTableManager(
            str(tmp_path / "nft.sqlite"), root_extent=1.0,
            progress_bar=False) as mgr,
          pytest.raises(NotImplementedError, match="no slot")):
        register_identity_table(mgr, 3, "Power3", 2)


@pytest.mark.parametrize(("dim", "name"), POWER_IDENTITY_KERNELS)
def test_kernels_match_their_symbolic_ones(dim, name):
    from volumential.tables.identity.layout import _channel_for, _sumpy_kernel_for
    from volumential.tables.table import sumpy_kernel_to_lambda

    d = np.array([0.3, -1.1, 0.7])[:dim]
    r, p = float(np.linalg.norm(d)), _power(name)
    want = r**p * (math.log(r) if "Log" in name else 1.0)
    channel = _channel_for(dim, name)
    got = channel.kernel(np.array(d @ d)) if dim == 3 else channel.kernel(d[0], d[1])
    assert channel.scale == 1.0 and channel.degree == p
    assert float(got) == pytest.approx(want, rel=1e-14)
    symbolic = sumpy_kernel_to_lambda(_sumpy_kernel_for(dim, name))
    assert float(symbolic(*d)) == pytest.approx(want, rel=1e-14)


@pytest.mark.parametrize(("dim", "name"), POWER_IDENTITY_KERNELS)
def test_center_potentials_by_polar_quadrature(dim, name):
    from volumential.tables.identity.layout import _channel_for

    # int over [-1, 1]^d from the target's cones: the faces at height 1
    a, w = np.polynomial.legendre.leggauss(48)
    p = _power(name)
    if dim == 3:
        s2 = 1.0 + a[:, None] ** 2 + a[None, :] ** 2
        want = 6.0 / (p + 3) * float(np.sum(np.outer(w, w) * s2 ** (p / 2)))
    else:
        s2 = 1.0 + a**2
        face = s2 ** (p / 2)
        if "Log" in name:
            face = face * (0.5 * np.log(s2) - 1.0 / (p + 2))
        want = 4.0 / (p + 2) * float(np.sum(w * face))
    got = _channel_for(dim, name).center_potential
    assert got == pytest.approx(want, rel=2e-14)


# }}}


# {{{ moments


@pytest.mark.parametrize("power", ODD_POWERS)
def test_segment_moments_of_odd_powers(power):
    import mpmath as mp

    n = 8
    # (squared distance from the line, axial coordinate)
    configs = [(1e-4, 0.3), (0.0, 0.3), (0.0, 1.0), (0.0, 1.5), (9.0, 2.0),
               (0.25, 1.2), (16.0, 5.0)]
    d2, eta = np.array(configs).T
    e, _ = DistancePowerChannel(power=power).segment_moments(d2, eta, n)
    with mp.workdps(30):
        for i, (dd, et) in enumerate(configs):
            pts = sorted({-1.0, 1.0} | ({et} if abs(et) < 1 else set()))
            want = np.array([float(mp.quad(
                lambda v, b=b, dd=dd, et=et: mp.legendre(b, v) * mp.sqrt(
                    mp.mpf(dd) + (v - mp.mpf(et)) ** 2) ** power, pts))
                for b in range(n)])
            assert np.max(np.abs(e[:, i] - want)) < 2e-14 * np.max(np.abs(want)), (
                configs[i])


@pytest.mark.parametrize("power", EVEN_POWERS)
def test_edge_moments_with_a_logarithm(power):
    import mpmath as mp

    n = 7
    configs = [(0.3, 0.2), (5.0, 0.0), (0.7, -1.3), (0.4, 4.5), (0.0, 1.5),
               (0.0, 0.3), (0.0, 1.0), (0.0, -1.0)]
    height, axial = np.array(configs).T
    g = DistancePowerLogChannel(power=power).segment_moments(height, axial, n)
    assert g.shape == (n, len(configs))
    with mp.workdps(25):
        for i, (h, et) in enumerate(configs):
            pts = sorted({-1.0, 1.0} | ({et} if abs(et) < 1 else set()))

            def f(v, b, h=h, et=et):
                r2 = mp.mpf(h) ** 2 + (v - mp.mpf(et)) ** 2
                return (mp.legendre(b, v) * r2 ** (power // 2) * mp.log(r2) / 2
                        if r2 > 0 else mp.mpf(0))

            want = np.array([float(mp.quad(lambda v, b=b, f=f: f(v, b), pts))
                             for b in range(n)])
            scale = max(1.0, float(np.max(np.abs(want))))
            assert np.max(np.abs(g[:, i] - want)) < 2e-14 * scale, configs[i]


@pytest.mark.parametrize("along", [True, False])
@pytest.mark.parametrize("power", [0, *EVEN_POWERS])
def test_edge_gradient_moments_are_those_of_power_two(power, along):
    channel = DistancePowerLogChannel(power=power)
    with pytest.raises(ValueError, match="power 2 only"):
        channel.segment_gradient_moments(np.array([1.0]), np.array([0.0]), 1, along)
    got = DistancePowerLogChannel(power=2).segment_gradient_moments(
        np.array([1.0]), np.array([0.0]), 1, along)
    # -int (log(1 + v^2) + 1) dv over [-1, 1] across the line, 0 along it
    want = 0.0 if along else 2.0 - 2.0 * math.log(2.0) - math.pi
    assert got.shape == (1, 1)
    assert got[0, 0] == pytest.approx(want, abs=1e-14)


@pytest.mark.parametrize("power", ODD_POWERS)
def test_face_moments_of_odd_powers(power):
    n = 8
    rng = np.random.default_rng(23)
    channel = DistancePowerChannel(power=power)
    h = rng.uniform(0.05, 1.5, 200) * rng.choice([-1, 1], 200)
    e0, e1 = rng.uniform(-1.3, 1.3, (2, 200))
    keep = routes._slab_face_growth(h, e0, e1, n) <= 100.0
    h, e0, e1 = h[keep], e0[keep], e1[keep]
    assert h.size > 40
    rec = channel.face_moments_recurrence(h, e0, e1, n)
    axis, m = routes._semianalytic_choice(h, e0, e1, n, 1e-19)
    for gauss_axis in (0, 1):
        for count in np.unique(m[axis == gauss_axis]):
            sel = np.flatnonzero((axis == gauss_axis) & (m == count))
            semi = channel.face_moments_semianalytic(
                h[sel], e0[sel], e1[sel], n, gauss_axis, int(count))
            scale = np.max(np.abs(semi), axis=(0, 1))
            assert np.all(np.max(np.abs(rec[:, :, sel] - semi), axis=(0, 1))
                          < 1e-12 * scale)
    # against tensor Gauss of the smooth integrand
    u, wu = np.polynomial.legendre.leggauss(60)
    r2 = 0.7**2 + (u[:, None] - 0.4) ** 2 + (u[None, :] + 0.2) ** 2
    p = legendre_values(u, n) * wu
    want = p @ r2 ** (power / 2) @ p.T
    got = channel.face_moments_recurrence(
        np.array([0.7]), np.array([0.4]), np.array([-0.2]), n)[:, :, 0]
    assert np.max(np.abs(got - want)) < 1e-13 * np.max(np.abs(want))


@pytest.mark.parametrize("q", [1, 2, 4, 8])
@pytest.mark.parametrize("power", [0, *EVEN_POWERS])
def test_log_term_is_the_table_of_the_power(q, power):
    # a change of length by lam adds log(lam) times the moments of r^power
    c = cardinal_change_of_basis(np.polynomial.legendre.leggauss(q)[0])
    xi = np.array([[0.0, 0.0], [0.3, -0.7], [4.8, 2.5], [-1.0, 1.0]])
    term = DistancePowerLogChannel(power=power).log_term(xi, c)
    rows = identity_cardinal_rows(xi + 1.0, q, kernel_type=f"Power{power}",
                                  source_box_extent=2.0)
    assert term.shape == (q, q, 4)
    assert (np.max(np.abs(term.reshape(q * q, 4).T - rows))
            < 1e-14 * np.max(np.abs(rows)))


# }}}


# {{{ rows


@pytest.mark.parametrize(("dim", "name", "known", "scale"), [
    (3, "Power-1", "Laplace", 1 / (4 * math.pi)),
    (3, "Power1", "Biharmonic", -1 / (8 * math.pi)),
    (2, "PowerLog0", "Laplace", -1 / (2 * math.pi)),
    (2, "PowerLog2", "Biharmonic", 1 / (8 * math.pi)),
])
@pytest.mark.parametrize("q", [2, 3, 8])
def test_lowest_powers_are_the_known_tables(dim, name, known, scale, q):
    axis = np.array([-0.4, 0.0, 0.31, 0.5, 1.0, 1.6, 2.9])
    pts = np.array(list(itertools.product(axis, repeat=dim)))[::dim]
    for extent in (1.0, 0.5):
        got = identity_cardinal_rows(pts, q, kernel_type=name,
                                     source_box_extent=extent)
        want = identity_cardinal_rows(pts, q, kernel_type=known,
                                      source_box_extent=extent) / scale
        assert np.max(np.abs(got - want)) < 1e-14 * np.max(np.abs(want))


@pytest.mark.parametrize(("dim", "name"), SINGULAR)
@pytest.mark.parametrize("q", [3, 4, 8])
def test_rows_match_high_precision_references(dim, name, q):
    refs = _references(dim, q)
    assert len(refs) >= 80
    points = np.array([[float(r[f"target_{c}"]) for c in "xyz"[:dim]] for r in refs])
    unique, index = np.unique(points, axis=0, return_inverse=True)
    rows = identity_cardinal_rows(unique, q, kernel_type=name)
    got = rows[index.ravel(), [int(r["mode_index"]) for r in refs]]
    want = np.array([float(r[name]) for r in refs])
    assert np.max(np.abs(got - want)) < REFERENCE_BAR * np.max(np.abs(want))


def _exact_moments(nodes, x, top):
    """``int_0^1 l_a(y) (y - x)^j dy`` for ``j <= top``, in rational arithmetic."""
    q = len(nodes)
    out = []
    for a in range(q):
        # coefficients of l_a in powers of (y - x)
        coeffs = [Fraction(1)]
        for i in range(q):
            if i != a:
                shift, scale = x - nodes[i], nodes[a] - nodes[i]
                coeffs = [((coeffs[k] * shift if k < len(coeffs) else 0)
                           + (coeffs[k - 1] if k else 0)) / scale
                          for k in range(len(coeffs) + 1)]
        out.append([sum(c * ((1 - x) ** (k + j + 1) - (-x) ** (k + j + 1))
                        / (k + j + 1) for k, c in enumerate(coeffs))
                    for j in range(top + 1)])
    return out


@pytest.mark.parametrize("q", [1, 3, 4])
@pytest.mark.parametrize("dim", [2, 3])
def test_even_powers_are_exact(dim, q):
    nodes = [Fraction(float(v)) for v in
             0.5 * (np.polynomial.legendre.leggauss(q)[0] + 1.0)]
    points = np.array([[0.5, 0.25, 0.75], [1.0, 0.0, 1.5], [-1.75, 2.5, 0.125]])[
        :, :dim]
    moments = [[_exact_moments(nodes, Fraction(float(c)), HIGHEST_POWER)
                for c in point] for point in points]
    for power in range(0, HIGHEST_POWER + 1, 2):
        rows = identity_cardinal_rows(points, q, kernel_type=f"Power{power}")
        half = power // 2
        for t, per_axis in enumerate(moments):
            want = np.zeros((q,) * dim)
            for mode in np.ndindex(*(q,) * dim):
                total = Fraction(0)
                for js in itertools.product(range(half + 1), repeat=dim):
                    if sum(js) == half:
                        coefficient = math.factorial(half)
                        for j in js:
                            coefficient //= math.factorial(j)
                        term = Fraction(coefficient)
                        for axis in range(dim):
                            term *= per_axis[axis][mode[axis]][2 * js[axis]]
                        total += term
                want[mode] = float(total)
            assert (np.max(np.abs(rows[t] - want.ravel()))
                    < 5e-14 * np.max(np.abs(want))), (power, t)


@pytest.mark.parametrize(("dim", "name"), [
    (3, "Power3"), (3, "Power9"), (2, "PowerLog4"), (2, "PowerLog10")])
def test_laplacian_lowers_the_power(dim, name):
    # Delta r^p = p (p + d - 2) r^(p - 2), and with a logarithm
    # Delta (r^p log r) = p^2 r^(p - 2) log r + 2 p r^(p - 2) in 2D
    q, step, p = 3, 5e-3, _power(name)
    pts = np.array([[1.6, 0.4, 0.5], [0.3, 0.7, 0.45], [2.2, -0.8, 0.3]])[:, :dim]
    stencil = np.array([2.0, -27.0, 270.0, -490.0, 270.0, -27.0, 2.0]) / 180.0
    lap = np.zeros((pts.shape[0], q**dim))
    for k in range(dim):
        shift = step * np.eye(dim)[k]
        for j, c in zip(range(-3, 4), stencil, strict=True):
            lap += c / step**2 * identity_cardinal_rows(pts + j * shift, q,
                                                        kernel_type=name)
    lower = name.replace(str(p), str(p - 2))
    if dim == 3:
        want = p * (p + 1) * identity_cardinal_rows(pts, q, kernel_type=lower)
    else:
        want = (p * p * identity_cardinal_rows(pts, q, kernel_type=lower)
                + 2 * p * identity_cardinal_rows(
                    pts, q, kernel_type=f"Power{p - 2}"))
    assert np.max(np.abs(lap - want)) < 1e-8 * np.max(np.abs(want))


# }}}


# {{{ tables


@pytest.mark.parametrize(("dim", "name"), [
    (3, "Power3"), (3, "Power4"), (3, "Power9"), (2, "PowerLog4"),
    (2, "PowerLog10"), (2, "Power6")])
def test_every_entry_reads_back_through_the_symmetries(dim, name):
    q = 2 if dim == 3 else 3
    table, cert = build_identity_table(dim, name, q)
    laplace, _ = build_identity_table(dim, "Laplace", q)
    np.testing.assert_array_equal(table.get_reduced_entry_ids(),
                                  laplace.get_reduced_entry_ids())
    assert cert.kernel_type == name
    assert sum(cert.rows_by_route.values()) == cert.n_rows
    if (dim, name) not in SINGULAR:
        assert cert.rows_by_route["T"] == cert.n_rows
    nq = q**dim
    info = table._get_orbit_canonical_info()
    read = (np.asarray(info["canonical_scales"], dtype=np.float64)
            * table.get_entry_data_for_full_indices(
                np.asarray(info["canonical_entry_ids"], dtype=np.int64)))
    rows = identity_cardinal_rows(
        table._get_case_target_points().reshape(dim, -1).T, q, kernel_type=name)
    direct = np.moveaxis(rows.reshape(table.n_cases, nq, nq), 1, 2).ravel()
    scale = np.max(np.abs(direct))
    assert np.max(np.abs(read - direct)) < REFERENCE_BAR * scale
    assert 0.8 * scale < cert.table_scale < 6.0 * scale


@pytest.mark.parametrize(("dim", "name"), [
    (3, "Power5"), (3, "Power2"), (2, "PowerLog6"), (2, "PowerLog0")])
def test_box_size_law(dim, name):
    q, p = 3, _power(name)
    ids, unit = build_identity_table(dim, name, q)[0].get_reduced_table_data()
    extra = 0.0
    if "Log" in name:
        other = build_identity_table(dim, f"Power{p}", q)[0]
        np.testing.assert_array_equal(other.get_reduced_entry_ids(), ids)
        extra = math.log(0.25) * other.get_reduced_table_data()[1]
    table = build_identity_table(dim, name, q, source_box_level=2)[0]
    _, got = table.get_reduced_table_data()
    want = 0.25 ** (dim + p) * (unit + extra)
    assert np.max(np.abs(got - want)) < 1e-13 * np.max(np.abs(want))


@pytest.mark.parametrize(("dim", "name", "bar"), [
    (3, "Power3", 1e-12), (3, "Power9", 1e-12), (3, "Power2", 1e-12),
    (2, "PowerLog4", 1e-13), (2, "PowerLog10", 1e-13), (2, "Power4", 1e-13)])
def test_table_agrees_with_duffy(dim, name, bar):
    from volumential.tables.table import (
        DuffyBuildConfig,
        NearFieldInteractionTable,
    )

    try:
        from _opencl_test_utils import create_table_build_queue_or_skip
    except ImportError:
        from test._opencl_test_utils import create_table_build_queue_or_skip

    q = 2 if dim == 3 else 3
    table, _ = build_identity_table(dim, name, q)
    duffy = NearFieldInteractionTable(
        quad_order=q, dim=dim, sumpy_kernel=table.integral_knl,
        source_box_extent=1.0, progress_bar=False)
    duffy.build_table(queue=create_table_build_queue_or_skip(),
                      build_config=DuffyBuildConfig(regular_quad_order=24))
    ids, want = duffy.get_reduced_table_data()
    np.testing.assert_array_equal(ids, table.get_reduced_entry_ids())
    got = table.get_reduced_table_data()[1]
    assert np.max(np.abs(got - want)) < bar * np.max(np.abs(want))


def test_node_counts_allow_for_the_growth_of_the_power():
    config, region = IdentityBuildConfig(), AxisAlignedBox(1.0)
    low, high = (routes.make_route_setup(3, DistancePowerChannel(power=p), region,
                                         config) for p in (1, 9))
    assert low.quadrature_tolerance == config.quadrature_tolerance
    assert high.quadrature_tolerance == config.quadrature_tolerance / 256
    flat = planar_routes.make_planar_route_setup(
        3, DistancePowerLogChannel(power=10), AxisAlignedBox(1.0, dim=2), config)
    assert flat.quadrature_tolerance == config.quadrature_tolerance / 256


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("limit", ["row_node_cap", "node_ceiling"])
def test_polynomial_rows_respect_the_node_limit(dim, limit):
    # degree 10 at order 4 takes 8 nodes per axis
    point = np.full((1, dim), 0.25)

    def rows(count):
        return identity_cardinal_rows(
            point, 4, kernel_type="Power10",
            config=IdentityBuildConfig(**{limit: count}))

    for low in (1, 7):
        with pytest.raises(routes.IdentityRouteError,
                           match=rf"needs 8 (.|\n)*limit {low};(.|\n)*{limit}"):
            rows(low)
    np.testing.assert_array_equal(
        rows(8), identity_cardinal_rows(point, 4, kernel_type="Power10"))


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel_type", ["Helmholtz", "Yukawa"])
def test_power_series_kh_accuracy_guard(dim: int, kernel_type: str) -> None:
    """Verify unwindowed power-table kh truncation & cancellation guard."""
    from volumential.tables.identity import family

    assert family.validate_power_series_accuracy is validate_power_series_accuracy
    assert family.estimate_power_series_accuracy is estimate_power_series_accuracy
    assert family.max_power_series_theta is max_power_series_theta

    # 1. Exact ceiling consistency at default stored power count and at 34 terms.
    for n_terms in (None, 34):
        for tol in (1e-12, 1e-10, 1e-8):
            ceiling = max_power_series_theta(
                dim, kernel_type, n_terms=n_terms, tol=tol
            )
            assert ceiling > 0.0
            est_ok = validate_power_series_accuracy(
                dim, kernel_type, 0.98 * ceiling, 1.0, n_terms=n_terms, tol=tol
            )
            assert isinstance(est_ok, PowerSeriesAccuracyEstimate)
            assert est_ok.is_accurate
            assert est_ok.total_estimate <= tol
            with pytest.raises(ValueError, match="windowed RKE"):
                validate_power_series_accuracy(
                    dim, kernel_type, 1.02 * ceiling, 1.0,
                    n_terms=n_terms, tol=tol,
                )

    # 2. Large k*h (e.g., k*h = 8 with 34 terms) fails via cancellation in fp64.
    est_large = estimate_power_series_accuracy(
        dim, kernel_type, 8.0, 1.0, n_terms=34, tol=1e-10
    )
    assert not est_large.is_accurate
    assert est_large.cancellation_condition > 1e8
    assert est_large.rounding_estimate > 1e-10
    with pytest.raises(ValueError, match="windowed RKE"):
        validate_power_series_accuracy(
            dim, kernel_type, 8.0, 1.0, n_terms=34, tol=1e-10
        )

    # 3. Overflow-free extreme k*h = 1000 cleanly raises ValueError.
    est_huge = estimate_power_series_accuracy(
        dim, kernel_type, 1000.0 + 50.0j, 1.0, n_terms=34, tol=1e-8
    )
    assert not est_huge.is_accurate
    with pytest.raises(ValueError, match="windowed RKE"):
        validate_power_series_accuracy(
            dim, kernel_type, 1000.0 + 50.0j, 1.0, n_terms=34, tol=1e-8
        )

    # 4. Monotonicity in tolerance, n_terms, and working precision.
    c_tight = max_power_series_theta(dim, kernel_type, n_terms=34, tol=1e-12)
    c_loose = max_power_series_theta(dim, kernel_type, n_terms=34, tol=1e-6)
    c_few = max_power_series_theta(dim, kernel_type, n_terms=6, tol=1e-10)
    c_many = max_power_series_theta(dim, kernel_type, n_terms=34, tol=1e-10)
    c_f32 = max_power_series_theta(
        dim, kernel_type, n_terms=34, tol=1e-5, dtype=np.float32
    )
    c_f64 = max_power_series_theta(
        dim, kernel_type, n_terms=34, tol=1e-5, dtype=np.float64
    )
    assert c_tight < c_loose
    assert c_few < c_many
    assert c_f32 < c_f64


def test_power_series_kh_guard_validation_errors() -> None:
    """Verify clear ValueError messages for invalid power-guard inputs."""
    with pytest.raises(ValueError, match="dim"):
        estimate_power_series_accuracy(4, "Helmholtz", 1.0, 1.0)
    with pytest.raises(ValueError, match="kernel_type"):
        estimate_power_series_accuracy(3, "Laplace", 1.0, 1.0)
    with pytest.raises(ValueError, match="param"):
        estimate_power_series_accuracy(3, "Helmholtz", 0.0, 1.0)
    with pytest.raises(ValueError, match="box_extent"):
        estimate_power_series_accuracy(3, "Helmholtz", 1.0, -0.5)
    with pytest.raises(ValueError, match="n_terms"):
        estimate_power_series_accuracy(3, "Helmholtz", 1.0, 1.0, n_terms=0)
    with pytest.raises(ValueError, match="tol"):
        estimate_power_series_accuracy(3, "Helmholtz", 1.0, 1.0, tol=1.5)
    with pytest.raises(ValueError, match="max_radius_factor"):
        estimate_power_series_accuracy(
            3, "Helmholtz", 1.0, 1.0, max_radius_factor=0.0
        )
    with pytest.raises(ValueError, match="dtype"):
        estimate_power_series_accuracy(
            3, "Helmholtz", 1.0, 1.0, dtype=np.int64
        )


# }}}
