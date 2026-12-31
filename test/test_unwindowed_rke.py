# SPDX-License-Identifier: MIT
"""Tests of Helmholtz and Yukawa tables assembled from pure powers of the distance.

``assemble_unwindowed_parameterized_table`` sums stored tables of ``r^(2m-1)`` in 3D
or ``r^(2m) log r`` in 2D and the integral of what is left of the kernel.  The tests
check

* the remainder's radial profile against high-precision arithmetic, near ``r = 0``
  and far from it;
* tables against the windowed assembler at a raised order, whose singular terms come
  from heat integrals, and in 2D against Duffy quadrature of the kernel itself;
* that a returned table's error estimate is within the tolerance, also where the
  caller gives the number of terms or the Gauss order, and that the assembly refuses
  what it cannot deliver;
* the automatic choices and the stated limits;
* the change of box size, with the logarithm's extra term in 2D, from one cache;
* registration in the table manager.
"""

from __future__ import annotations

import numpy as np
import pytest

from volumential.tables.identity import build_identity_table
from volumential.tables.windowed_rke import (
    MAX_UNWINDOWED_TERMS,
    UNWINDOWED_THETA_LIMITS,
    RKEParameterRangeError,
    RKEQuadratureError,
    RKEWindowConditioningError,
    _smooth_remainder_entry_values,
    _unwindowed,
    assemble_unwindowed_parameterized_table,
    assemble_windowed_parameterized_table,
    get_power_term_table,
    unwindowed_coefficients,
    unwindowed_remainder_profile,
    unwindowed_theta_limit,
)


KERNELS = ("Yukawa", "Helmholtz")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("unwindowed") / "terms.sqlite"


def _values(table):
    return table.get_reduced_table_data()[1]


def _relative_error(got, want):
    return np.max(np.abs(got - want)) / np.max(np.abs(want))


def _windowed(cache, dim, kernel, q, theta):
    table, _ = assemble_windowed_parameterized_table(
        cache, dim, kernel, q, theta, root_extent=1.0, smooth_quad_order=48)
    return _values(table)


# {{{ the remainder


def _high_precision_remainder(mp, dim, kernel, theta, p, r):
    """The remainder and the largest absolute value of a term, at 60 digits."""
    theta, r = mp.mpf(theta), mp.mpf(r)
    zeta = theta**2 if kernel == "Yukawa" else -(theta**2)
    if dim == 2:
        value = (mp.besselk(0, theta * r) if kernel == "Yukawa"
                 else mp.pi * mp.mpc(0, 1) / 2 * mp.hankel1(0, theta * r))
        terms = [-(zeta / 4 * r**2)**m / mp.factorial(m)**2 * mp.log(r)
                 for m in range(p)]
        scale = 2 * mp.pi
    else:
        rate = -theta if kernel == "Yukawa" else mp.mpc(0, theta)
        value = mp.exp(rate * r) / r
        terms = [zeta**m * r**(2 * m - 1) / mp.factorial(2 * m) for m in range(p)]
        scale = 4 * mp.pi
    # the leading term cancels analytically, the others in double precision
    largest = max([abs(value - terms[0]), mp.mpf(1), *map(abs, terms[1:])])
    return complex((value - sum(terms)) / scale), float(largest / scale)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("p_star", [1, 3, 5])
@pytest.mark.parametrize("theta", [0.01, 1.0, 8.0])
def test_remainder_matches_high_precision(dim, kernel, p_star, theta):
    mp = pytest.importorskip("mpmath")
    profile = unwindowed_remainder_profile(dim, kernel, theta, p_star)
    # both sides of the switch at theta r = 1 are among the radii
    radii = [1e-14, 1e-8, 1e-3, 0.05, 0.124, 0.126, 0.7, 0.99, 1.01, 2.0, 5.0]
    got = profile(np.array(radii))
    with mp.workdps(60):
        for r, value in zip(radii, got, strict=True):
            want, size = _high_precision_remainder(
                mp, dim, kernel, theta, p_star, r)
            assert abs(value - want) <= 2e-14 * size, (r, value, want)
    assert got.dtype == (np.float64 if kernel == "Yukawa" else np.complex128)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel", KERNELS)
def test_remainder_at_the_target(dim, kernel):
    profile = unwindowed_remainder_profile(dim, kernel, 2.0, 3)
    at_zero = profile(0.0)
    assert np.isscalar(at_zero) and np.isfinite(at_zero)
    assert abs(profile(1e-12) - at_zero) < 1e-14
    if dim == 3:
        want = (-2.0 if kernel == "Yukawa" else 2.0j) / (4 * np.pi)
        assert abs(at_zero - want) < 1e-16
    assert profile(np.zeros((2, 3))).shape == (2, 3)


# }}}


# {{{ assembled tables


CASES = [
    (dim, q, kernel, theta)
    for dim, q in [(2, 3), (2, 4), (2, 8), (3, 3)]
    for kernel in KERNELS
    for theta in ((0.01, 1.0, 4.0, 8.0) if dim == 2 and q < 8 else (1.0, 4.0))
] + [(3, 3, "Yukawa", 8.0), (2, 8, "Helmholtz", 8.0)]


@pytest.fixture
def without_rule(monkeypatch):
    """The search for an order that serves where the a-priori rule has no answer."""
    monkeypatch.setattr(_unwindowed, "_chosen_a_priori", lambda *args: None)


@pytest.mark.usefixtures("without_rule")
@pytest.mark.parametrize(("dim", "q", "kernel", "theta"), CASES)
def test_matches_windowed_assembly(cache, dim, q, kernel, theta):
    want = _windowed(cache, dim, kernel, q, theta)
    for tolerance in (1e-6, 1e-10):
        table, cert = assemble_unwindowed_parameterized_table(
            cache, dim, kernel, q, theta, root_extent=1.0, tolerance=tolerance)
        error = _relative_error(_values(table), want)
        assert error <= tolerance
        assert error <= 3 * cert["error_estimate"]
        assert cert["error_estimate"] <= tolerance
        # the order is raised until the remainder takes a quarter at most
        assert cert["setting_source"] == "search"
        assert cert["quadrature_estimate"] <= 0.25 * tolerance
        assert cert["p_star"] == (5 if theta <= 2 else 4 if theta <= 4 else 3)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("theta", [0.5, 4.0])
def test_matches_duffy(cache, kernel, theta):
    import pyopencl as cl
    from sumpy.kernel import HelmholtzKernel, YukawaKernel

    from volumential.tables.table import (
        DuffyBuildConfig,
        NearFieldInteractionTable,
    )

    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip

    queue = cl.CommandQueue(create_fp64_context_or_skip())
    yukawa = kernel == "Yukawa"
    direct = NearFieldInteractionTable(
        quad_order=3, dim=2, source_box_extent=1.0, progress_bar=False,
        sumpy_kernel=YukawaKernel(2) if yukawa else HelmholtzKernel(2),
        dtype=np.float64 if yukawa else np.complex128)
    direct.build_table(
        queue=queue,
        build_config=DuffyBuildConfig(regular_quad_order=60, radial_quad_order=201),
        **{"lam" if yukawa else "k": theta})
    table, _ = assemble_unwindowed_parameterized_table(
        cache, 2, kernel, 3, theta, root_extent=1.0)
    ids, values = table.get_reduced_table_data()
    direct_ids, want = direct.get_reduced_table_data()
    np.testing.assert_array_equal(ids, direct_ids)
    assert _relative_error(values, want) <= 1e-10


@pytest.mark.parametrize("p_star", [2, 3, 5, MAX_UNWINDOWED_TERMS])
def test_any_number_of_terms_gives_the_same_table(cache, p_star):
    # the remainder is the exact difference, so the terms change only the order
    want = _windowed(cache, 3, "Yukawa", 3, 1.0)
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 3, "Yukawa", 3, 1.0, root_extent=1.0, p_star=p_star, tolerance=1e-8)
    assert cert["p_star"] == p_star
    assert len(cert["per_channel_peak"]) == p_star
    assert _relative_error(_values(table), want) <= 1e-8


@pytest.mark.parametrize(("dim", "q", "kernel", "theta", "p_star", "order"), [
    (2, 3, "Yukawa", 1.0, 1, 10),  # the remainder's error
    (2, 4, "Helmholtz", 4.0, None, 8),
    (3, 3, "Yukawa", 4.0, 3, 10),
    (2, 12, "Helmholtz", 7.8176, 5, 15),  # as much from rounding
    (2, 6, "Yukawa", 8.0, 5, 28),  # rounding
    (3, 2, "Yukawa", 4.5573, 3, 7),  # largest at a distance of 0.106
    (2, 12, "Yukawa", 3.2144, 6, 11),  # largest at the farthest targets
])
def test_given_terms_and_order_keep_the_tolerance(
        cache, dim, q, kernel, theta, p_star, order):
    def assemble(tolerance):
        return assemble_unwindowed_parameterized_table(
            cache, dim, kernel, q, theta, root_extent=1.0, p_star=p_star,
            smooth_quad_order=order, tolerance=tolerance)

    estimate = assemble(1e-3)[1]["error_estimate"]
    with pytest.raises((RKEQuadratureError, RKEWindowConditioningError)):
        assemble(0.98 * estimate)
    tolerance = 1.02 * estimate
    table, cert = assemble(tolerance)
    assert cert["error_estimate"] == estimate
    error = _relative_error(_values(table), _windowed(cache, dim, kernel, q, theta))
    assert error <= tolerance


def test_an_order_too_low_for_the_modes_is_refused(cache):
    # 8 nodes do not integrate the modes of order 12; the entries near the box,
    # small next to the largest one, do not show it
    with pytest.raises(RKEQuadratureError, match="from order 8"):
        assemble_unwindowed_parameterized_table(
            cache, 2, "Yukawa", 12, 3.2144, root_extent=1.0, p_star=6,
            smooth_quad_order=8, tolerance=1e-2)


def test_the_sum_of_the_estimates_is_checked(cache):
    # neither estimate is above the tolerance, their sum is
    options = {"root_extent": 1.0, "p_star": 5, "smooth_quad_order": 15}
    _, cert = assemble_unwindowed_parameterized_table(
        cache, 2, "Helmholtz", 12, 7.8176, tolerance=1e-7, **options)
    tolerance = 0.7 * cert["error_estimate"]
    assert cert["quadrature_estimate"] < tolerance
    assert cert["rounding_estimate"] < tolerance
    with pytest.raises(RKEQuadratureError, match="together above"):
        assemble_unwindowed_parameterized_table(
            cache, 2, "Helmholtz", 12, 7.8176, tolerance=tolerance, **options)


@pytest.mark.usefixtures("without_rule")
def test_the_order_grows_where_rounding_takes_most_of_the_tolerance(cache):
    # three quarters of 1e-10 and more are rounding here
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 2, "Yukawa", 4, 8.0, root_extent=1.0, tolerance=1e-10)
    assert cert["rounding_estimate"] > 0.75e-10
    assert cert["error_estimate"] <= 1e-10
    want = _windowed(cache, 2, "Yukawa", 4, 8.0)
    assert _relative_error(_values(table), want) <= 1e-10


@pytest.mark.parametrize(("theta", "tolerance"), [
    (3.48257, 1.65e-7), (0.57486, 6.6e-11)])
def test_estimate_covers_the_error_with_few_terms(cache, theta, tolerance):
    # orders 14 and 16 agree here to a third of the error of the latter, which one
    # change alone would accept
    options = {"root_extent": 1.0, "p_star": 2}
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 3, "Yukawa", 2, theta, tolerance=tolerance, **options)
    want = _windowed(cache, 3, "Yukawa", 2, theta)
    assert _relative_error(_values(table), want) <= cert["error_estimate"]
    assert cert["error_estimate"] <= tolerance


def test_the_margin_covers_many_terms(cache):
    # the error is 1.3 times the rounding expected without a margin
    options = {"root_extent": 1.0, "p_star": 5}
    with pytest.raises(RKEWindowConditioningError, match="5 terms"):
        assemble_unwindowed_parameterized_table(
            cache, 2, "Yukawa", 6, 8.0, tolerance=2.2e-8, **options)
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 2, "Yukawa", 6, 8.0, tolerance=6e-8, **options)
    want = _windowed(cache, 2, "Yukawa", 6, 8.0)
    assert _relative_error(_values(table), want) <= cert["error_estimate"] <= 6e-8


def test_one_small_change_can_be_chance():
    # the first change is far below the error
    errors = {8: 1.0, 10: 1.01, 12: 0.1, 14: 1e-3, 16: 1e-5, 20: 1e-7}

    def choose(repeats):
        return _unwindowed._choose_remainder_order(
            lambda order: np.array([1.0 + errors[order]]), 1.0, 0.05, 8,
            repeats=repeats)

    assert choose(1)[0] == 10
    order, estimate = choose(2)
    assert order == 20
    assert estimate == pytest.approx(9.9e-4)


@pytest.mark.parametrize("dim", [2, 3])
def test_targets_next_to_the_box_decide_the_order(dim):
    base, ids = _unwindowed._unit_skeleton(dim, 3)
    n_pairs, n_q = int(base.n_pairs), int(base.n_q_points)
    points = np.array([
        base.find_target_point(int(i % n_pairs % n_q), int(i // n_pairs))
        for i in ids])
    gap = np.linalg.norm(points - np.clip(points, 0.0, 1.0), axis=1)
    probed = np.zeros(ids.size, dtype=bool)
    probed[_unwindowed._probe_positions(base, ids)] = True
    # in the box, and across its faces: the nearest nodes of a neighbour of half
    # the width are at 0.056
    assert np.all(probed[gap == 0.0])
    assert np.all(probed[gap < 0.09]) and np.any((gap > 0.05) & (gap < 0.09))
    assert not np.any(probed[gap > 0.2])


def test_certificate(cache):
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 2, "Yukawa", 3, 12.0, source_box_level=2, root_extent=1.0,
        p_star=3, smooth_quad_order=32, tolerance=1e-8)
    assert cert["theta"] == 3.0
    assert cert["smooth_quad_order"] == 32
    assert cert["theta_limit"] == unwindowed_theta_limit(2, 1e-8)
    assert table._table_kernel_parameters == {"lam": 12.0}

    largest = np.max(np.abs(_values(table)))
    coefficients = unwindowed_coefficients(2, "Yukawa", 3.0, 3)
    terms = np.stack([
        _values(get_power_term_table(cache, 2, 3, m)) for m in range(3)])
    parts = np.abs(coefficients[:, None] * terms) / 16
    np.testing.assert_allclose(cert["per_channel_peak"], parts.max(axis=1))
    np.testing.assert_allclose(
        cert["cancellation_factor"], parts.sum(axis=0).max() / largest)
    np.testing.assert_allclose(
        cert["condition_number"],
        (parts.max(axis=1).sum() + cert["remainder_peak"]) / largest)


def test_refusals(cache):
    def assemble(theta, dim=2, kernel="Yukawa", **options):
        return assemble_unwindowed_parameterized_table(
            cache, dim, kernel, 3, theta, root_extent=1.0, **options)

    # as measured, and as the user guide states them
    stated = ((1e-12, 2.0), (1e-10, 8.0), (1e-8, 16.0))
    assert dict(UNWINDOWED_THETA_LIMITS) == {2: stated, 3: stated}
    for dim in (2, 3):
        for tolerance, limit in stated:
            assert unwindowed_theta_limit(dim, tolerance) == limit
            with pytest.raises(RKEParameterRangeError, match="exceeds"):
                assemble(1.01 * limit, dim=dim, tolerance=tolerance)
    # tighter than any stated tolerance
    assert unwindowed_theta_limit(2, 1e-15) == 0.0
    with pytest.raises(RKEParameterRangeError):
        assemble(0.1, tolerance=1e-15)
    # six terms cancel too much here, three do not
    with pytest.raises(RKEWindowConditioningError, match="6 terms"):
        assemble(8.0, p_star=6)
    # one term leaves r^2 log r to the Gauss rule; order 6 is too low for theta = 4
    with pytest.raises(RKEQuadratureError):
        assemble(4.0, p_star=1)
    with pytest.raises(RKEQuadratureError, match="from order 6"):
        assemble(4.0, smooth_quad_order=6)
    with pytest.raises(NotImplementedError):
        assemble(1.0, kernel="Laplace")
    with pytest.raises(ValueError, match="p_star"):
        assemble(1.0, p_star=MAX_UNWINDOWED_TERMS + 1)
    with pytest.raises(ValueError, match="parameter"):
        assemble(0.0)


# }}}


# {{{ box sizes, cache and manager


@pytest.mark.parametrize("dim", [2, 3])
def test_one_cache_serves_every_box_size(tmp_path, monkeypatch, dim):
    path = tmp_path / "terms.sqlite"
    first, _ = assemble_unwindowed_parameterized_table(
        path, dim, "Helmholtz", 3, 6.0, source_box_level=1, root_extent=1.0)

    # another order has its own files
    other, _ = assemble_unwindowed_parameterized_table(
        path, dim, "Helmholtz", 2, 3.0, root_extent=1.0)

    def refuse(*args, **kwargs):
        raise AssertionError("the unit-box terms should come from the cache")

    with monkeypatch.context() as patch:
        patch.setattr(_unwindowed, "build_identity_table", refuse)
        second, _ = assemble_unwindowed_parameterized_table(
            path, dim, "Helmholtz", 3, 2.0, source_box_level=1, root_extent=3.0)
        reread, _ = assemble_unwindowed_parameterized_table(
            path, dim, "Helmholtz", 2, 3.0, root_extent=1.0)
    np.testing.assert_array_equal(_values(reread), _values(other))
    assert (first.source_box_extent, second.source_box_extent) == (0.5, 1.5)
    np.testing.assert_allclose(_values(second), 9.0 * _values(first), rtol=1e-14)

    # a damaged file is built again
    files = sorted((tmp_path / "terms.sqlite.powers").glob("*.npz"))
    assert files
    for name in files:
        name.write_bytes(b"damaged")
    again, _ = assemble_unwindowed_parameterized_table(
        path, dim, "Helmholtz", 3, 6.0, source_box_level=1, root_extent=1.0)
    np.testing.assert_array_equal(_values(again), _values(first))


@pytest.mark.parametrize("dim", [2, 3])
def test_scaled_terms(cache, dim):
    """The terms of a physical box, with the logarithm's extra term, add up."""
    level, root, parameter, p_star = 2, 3.0, 2.0, 3
    extent = root / 2**level
    tables = [
        get_power_term_table(
            cache, dim, 3, m, source_box_level=level, root_extent=root)
        for m in range(p_star)]
    for m, table in enumerate(tables):
        name = f"PowerLog{2 * m}" if dim == 2 else f"Power{2 * m - 1}"
        direct, _ = build_identity_table(
            dim, name, 3, source_box_level=level, root_extent=root)
        assert table.source_box_extent == extent
        assert _relative_error(_values(table), _values(direct)) <= 1e-13

    # the split written in physical distances, not in theta
    ids = tables[0].get_reduced_table_data()[0]
    remainder = _smooth_remainder_entry_values(
        tables[0], ids,
        unwindowed_remainder_profile(dim, "Yukawa", parameter, p_star), 48,
        interpolate=False)
    terms = unwindowed_coefficients(dim, "Yukawa", parameter, p_star) @ np.stack(
        [_values(table) for table in tables])
    table, _ = assemble_unwindowed_parameterized_table(
        cache, dim, "Yukawa", 3, parameter, source_box_level=level,
        root_extent=root)
    assert _relative_error(_values(table), terms + remainder.real) <= 1e-10


def test_registration(tmp_path, cache):
    from sumpy.kernel import YukawaKernel

    from volumential.tables.cache import NearFieldInteractionTableManager

    knl = YukawaKernel(2)
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 2, "Yukawa", 3, 2.0, source_box_level=1, root_extent=2.0)
    with NearFieldInteractionTableManager(
        str(tmp_path / "manager.sqlite"), root_extent=2.0, progress_bar=False
    ) as manager:
        manager.register_external_table(
            2, repr(knl), 3, table, source_box_level=1, sumpy_knl=knl, lam=2.0,
            provenance={"method": cert["method"], "p_star": cert["p_star"]})
        loaded, recomputed = manager.get_table(
            2, repr(knl), 3, source_box_level=1, sumpy_knl=knl, lam=2.0)
    assert not recomputed
    np.testing.assert_array_equal(_values(loaded), _values(table))


# }}}


# vim: foldmethod=marker
