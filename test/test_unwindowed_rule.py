# SPDX-License-Identifier: MIT
"""Tests of the a-priori choice of settings for tables assembled without a window.

``choose_unwindowed_parameters`` returns the number of stored power terms and the
Gauss order of the remainder for a tolerance.  The tests check

* what it refuses, and that the message names the limit;
* measured errors against the estimate, with the windowed assembly at a raised
  order as reference: errors stay below the estimate times the stated factor;
* that the assembly uses the choice, falls back to its search where there is none or
  a higher order disagrees, and warns of settings that should miss the tolerance;
* that the figures stored with a table survive the table manager.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from volumential.tables.windowed_rke import (
    MAX_UNWINDOWED_TERMS,
    UNWINDOWED_RULE_MAX_THETA,
    UNWINDOWED_RULE_ORDERS,
    UNWINDOWED_SAFETY_FACTOR,
    UNWINDOWED_SMALLEST_TOLERANCE,
    RKEParameterRangeError,
    RKEQuadratureError,
    RKEWindowConditioningError,
    UnwindowedChoice,
    _unwindowed,
    _unwindowed_rule,
    assemble_unwindowed_parameterized_table,
    assemble_windowed_parameterized_table,
    choose_unwindowed_parameters,
    unwindowed_a_priori_estimate,
    unwindowed_table_provenance,
    unwindowed_theta_limit,
)


KERNELS = ("Yukawa", "Helmholtz")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("unwindowed-rule") / "terms.sqlite"


def _values(table):
    return table.get_reduced_table_data()[1]


def _windowed(cache, dim, kernel, q, theta):
    table, _ = assemble_windowed_parameterized_table(
        cache, dim, kernel, q, theta, root_extent=1.0, smooth_quad_order=48)
    return _values(table)


def _relative_error(got, want):
    return np.max(np.abs(got - want)) / np.max(np.abs(want))


def _error_at(cache, dim, kernel, q, theta, p_star, order, want):
    """The error at given settings, with none of the assembly's own checks."""
    base, ids = _unwindowed._unit_skeleton(dim, q)
    terms = np.stack([
        _unwindowed._build_or_load_power_term(
            cache, base, ids, _unwindowed._term_name(dim, m))
        for m in range(p_star)])
    split = _unwindowed._UnitSplit(
        base, ids, terms,
        _unwindowed.unwindowed_coefficients(dim, kernel, theta, p_star),
        _unwindowed.unwindowed_remainder_profile(dim, kernel, theta, p_star),
        theta, math.inf, 1.0)
    return _relative_error(split.assembled(order).values, want)


# {{{ refusals


@pytest.mark.parametrize("name", ["theta", "tolerance"])
@pytest.mark.parametrize("value", [
    0.0, -1.0, math.nan, math.inf, -math.inf, 10**400])
def test_not_finite_and_positive(name, value):
    arguments = {"theta": 1.0, "tolerance": 1e-8, name: value}
    with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
        choose_unwindowed_parameters(2, "Yukawa", 4, **arguments)


@pytest.mark.parametrize("name", ["theta", "tolerance"])
@pytest.mark.parametrize("value", [
    "1.0", None, True, 1.0 + 0.0j, [1.0], np.array([1.0])])
def test_not_a_real_number(name, value):
    arguments = {"theta": 1.0, "tolerance": 1e-8, name: value}
    with pytest.raises(ValueError, match=f"{name} must be a real number"):
        choose_unwindowed_parameters(2, "Yukawa", 4, **arguments)


@pytest.mark.parametrize("dim", [1, 4, "2", None, 2.5, True])
def test_dimensions(dim):
    with pytest.raises(ValueError, match="dim"):
        choose_unwindowed_parameters(dim, "Yukawa", 4, 1.0, 1e-8)


@pytest.mark.parametrize("q_order", [
    0, -1, 3.5, "4", None, math.nan, math.inf, True])
def test_orders_that_are_none(q_order):
    with pytest.raises(ValueError, match="q_order must be an integer"):
        choose_unwindowed_parameters(2, "Yukawa", q_order, 1.0, 1e-8)


@pytest.mark.parametrize("kernel", ["Laplace", "yukawa", "", None, 1, ["Yukawa"]])
def test_kernels(kernel):
    # another spelling is refused, not taken as one of the two
    with pytest.raises(NotImplementedError, match="Helmholtz and Yukawa, got"):
        choose_unwindowed_parameters(2, kernel, 4, 1.0, 1e-8)


@pytest.mark.parametrize("dim", [2, 3])
def test_range_of_the_estimate(dim):
    lowest, highest = UNWINDOWED_RULE_ORDERS[dim]
    for q_order in (lowest, highest):
        choose_unwindowed_parameters(dim, "Yukawa", q_order, 1.0, 1e-8)
    for q_order in (lowest - 1, highest + 1):
        with pytest.raises(
                RKEParameterRangeError, match=f"orders {lowest} to {highest}"):
            choose_unwindowed_parameters(dim, "Yukawa", q_order, 1.0, 1e-8)
    choose_unwindowed_parameters(dim, "Yukawa", 4, UNWINDOWED_RULE_MAX_THETA, 1e-6)
    above = 1.01 * UNWINDOWED_RULE_MAX_THETA
    with pytest.raises(RKEParameterRangeError, match="exceeds 10, the largest"):
        choose_unwindowed_parameters(dim, "Yukawa", 4, above, 1e-6)
    with pytest.raises(RKEParameterRangeError, match="exceeds 10, the largest"):
        unwindowed_a_priori_estimate(dim, "Yukawa", 4, above, 3, 40)


def test_tolerances_below_the_stored_tables():
    choose_unwindowed_parameters(2, "Yukawa", 4, 1.0, UNWINDOWED_SMALLEST_TOLERANCE)
    with pytest.raises(RKEParameterRangeError, match="is below 1e-12, the smallest"):
        choose_unwindowed_parameters(2, "Yukawa", 4, 1.0, 9e-13)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("tolerance", [1e-12, 1e-11, 1e-10, 1e-9])
def test_the_message_names_the_largest_theta(dim, kernel, tolerance):
    for q_order in range(*UNWINDOWED_RULE_ORDERS[dim]):
        with pytest.raises(RKEParameterRangeError, match="exceeds") as info:
            choose_unwindowed_parameters(dim, kernel, q_order, 9.9, tolerance)
        limit = float(str(info.value).split("exceeds ")[1].split(",")[0])
        assert 1.5 < limit <= unwindowed_theta_limit(dim, tolerance)
        choose_unwindowed_parameters(dim, kernel, q_order, 0.98 * limit, tolerance)
        with pytest.raises(RKEParameterRangeError):
            choose_unwindowed_parameters(
                dim, kernel, q_order, 1.02 * limit, tolerance)


def test_refusals_of_the_estimate():
    with pytest.raises(ValueError, match="p_star must be at most"):
        unwindowed_a_priori_estimate(
            2, "Yukawa", 4, 1.0, MAX_UNWINDOWED_TERMS + 1, 10)
    with pytest.raises(ValueError, match="smooth_quad_order"):
        unwindowed_a_priori_estimate(2, "Yukawa", 4, 1.0, 3, 0)
    # too low an order for the modes: nothing is known of the error
    assert unwindowed_a_priori_estimate(2, "Yukawa", 8, 1.0, 3, 6) == math.inf


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("theta", [5e-324, 1e-300, 1e-160])
def test_the_smallest_floats_are_in_range(dim, kernel, theta):
    got = choose_unwindowed_parameters(dim, kernel, 4, theta, 1e-8)
    assert 0.0 < got.a_priori_estimate <= 0.5e-8


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("parameter", [1.0 + 0.1j, np.complex128(1.0 + 0.1j)])
def test_the_assembly_refuses_complex_parameters(cache, kernel, parameter):
    # and does not drop the imaginary part of a numpy scalar
    with pytest.raises(ValueError, match="takes real parameters"):
        assemble_unwindowed_parameterized_table(cache, 2, kernel, 3, parameter)


# }}}


# {{{ the estimate


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel", KERNELS)
def test_estimate_and_choice_agree(dim, kernel):
    factor = UNWINDOWED_SAFETY_FACTOR
    for q_order in range(*UNWINDOWED_RULE_ORDERS[dim]):
        for theta in (1e-9, 0.01, 1.0, 5.0):
            previous = None
            for tolerance in (1e-10, 1e-8, 1e-6, 1e-4, 0.1):
                got = choose_unwindowed_parameters(
                    dim, kernel, q_order, theta, tolerance)
                assert isinstance(got, UnwindowedChoice)
                assert got.safety_factor == factor
                assert factor * got.a_priori_estimate <= tolerance
                assert got.a_priori_estimate == unwindowed_a_priori_estimate(
                    dim, kernel, q_order, theta, got.p_star, got.smooth_quad_order)
                if previous is not None:
                    assert got.smooth_quad_order <= previous
                previous = got.smooth_quad_order


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("theta", [1e-6, 0.3, 8.0])
def test_largest_entry_against_the_closed_form(dim, kernel, theta):
    mp = pytest.importorskip("mpmath")
    q_order = 4
    a, b = _unwindowed_rule._BALL[dim]
    with mp.workdps(50):
        x = mp.mpf(theta) * mp.mpf(float(a * q_order**-b))
        if kernel == "Helmholtz":
            x = -1j * x
        moment = 1 - (1 + x) * mp.exp(-x) if dim == 3 else 1 - x * mp.besselk(1, x)
        want = float(abs(moment) / mp.mpf(theta)**2)
    got = _unwindowed_rule._largest_entry(dim, kernel, theta, q_order)
    assert abs(got - want) <= 1e-4 * want


FAST_GRID = [
    (2, q, theta) for q in (2, 3, 4, 8) for theta in (0.01, 1.0, 3.0, 7.0, 10.0)
] + [(3, q, theta) for q in (2, 3) for theta in (0.1, 2.0, 5.0)]
FULL_GRID = [
    (2, q, theta) for q in range(2, 9)
    for theta in (0.001, 0.03, 0.5, 1.5, 2.5, 4.0, 5.5, 6.5, 8.0, 9.0, 10.0)
] + [
    (3, q, theta) for q in range(2, 5)
    for theta in (0.01, 0.5, 1.5, 3.0, 4.0, 6.0, 8.0, 10.0)
] + [(3, 5, 1.5), (3, 5, 8.0), (3, 6, 3.0)]


def _check_measured_errors(cache, dim, q, kernel, theta, tolerances, others):
    """Errors at the choices, and at other settings, against the estimate."""
    want = _windowed(cache, dim, kernel, q, theta)
    settings = {}
    for tolerance in tolerances:
        try:
            choice = choose_unwindowed_parameters(dim, kernel, q, theta, tolerance)
        except RKEParameterRangeError:
            assert theta > 2.0
            continue
        setting = choice.p_star, choice.smooth_quad_order
        settings[setting] = min(tolerance, settings.get(setting, math.inf))
    assert settings
    for setting in others:
        settings.setdefault(setting, math.inf)
    for (p, order), tolerance in settings.items():
        estimate = unwindowed_a_priori_estimate(dim, kernel, q, theta, p, order)
        if estimate > 5e-5:  # beyond the loosest tolerance of the rule
            continue
        error = _error_at(cache, dim, kernel, q, theta, p, order, want)
        assert error <= UNWINDOWED_SAFETY_FACTOR * estimate, (p, order)
        assert error <= tolerance, (p, order)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize(("dim", "q", "theta"), FAST_GRID)
def test_measured_errors(cache, dim, q, kernel, theta):
    _check_measured_errors(
        cache, dim, q, kernel, theta, (1e-12, 1e-10, 1e-8, 1e-6, 1e-4),
        [(1, 12), (3, 16), (5, 20), (6, 12)])


@pytest.mark.parametrize("theta", [3.268, 10.0])
@pytest.mark.parametrize("order", [11, 13])
def test_rounding_at_odd_orders(cache, theta, order):
    # six terms at order 3 in 3D: the largest rounding for its cancellation
    want = _windowed(cache, 3, "Yukawa", 3, theta)
    estimate = unwindowed_a_priori_estimate(3, "Yukawa", 3, theta, 6, order)
    error = _error_at(cache, 3, "Yukawa", 3, theta, 6, order, want)
    assert error <= UNWINDOWED_SAFETY_FACTOR * estimate


@pytest.mark.full_accuracy
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize(("dim", "q", "theta"), FULL_GRID)
def test_measured_errors_on_the_full_grid(cache, dim, q, kernel, theta):
    orders = (9, 14, 20, 28, 40, 48) if dim == 2 else (9, 14, 20)
    _check_measured_errors(
        cache, dim, q, kernel, theta, 10.0 ** np.arange(-12, -3.5, 0.5),
        [(p, order) for p in range(1, 7) for order in orders])


# }}}


# {{{ the assembly


@pytest.mark.parametrize(("dim", "q"), [(2, 3), (2, 8), (3, 3)])
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("theta", [0.01, 1.0, 5.0])
def test_assembly_uses_the_choice(cache, dim, q, kernel, theta):
    want = _windowed(cache, dim, kernel, q, theta)
    for tolerance in (1e-6, 1e-10):
        choice = choose_unwindowed_parameters(dim, kernel, q, theta, tolerance)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            table, cert = assemble_unwindowed_parameterized_table(
                cache, dim, kernel, q, theta, root_extent=1.0, tolerance=tolerance)
        assert cert["setting_source"] == "rule"
        assert cert["p_star"] == choice.p_star
        assert cert["smooth_quad_order"] == choice.smooth_quad_order
        assert cert["a_priori_estimate"] == choice.a_priori_estimate
        assert cert["a_priori_safety_factor"] == UNWINDOWED_SAFETY_FACTOR
        assert cert["error_estimate"] <= tolerance
        error = _relative_error(_values(table), want)
        assert error <= UNWINDOWED_SAFETY_FACTOR * cert["a_priori_estimate"]
        assert error <= tolerance


@pytest.mark.parametrize(("q", "theta"), [(1, 1.0), (9, 1.0), (3, 12.0)])
def test_the_search_serves_where_the_estimate_was_not_measured(cache, q, theta):
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 2, "Yukawa", q, theta, root_extent=1.0, tolerance=1e-8)
    assert cert["setting_source"] == "search"
    assert cert["a_priori_estimate"] is None
    assert cert["a_priori_safety_factor"] is None
    assert not hasattr(table, "provenance_a_priori_estimate")
    want = _windowed(cache, 2, "Yukawa", q, theta)
    assert _relative_error(_values(table), want) <= 1e-8


@pytest.mark.parametrize("bad", [
    UnwindowedChoice(1, 6, 1e-12),  # the remainder's error
    UnwindowedChoice(6, 24, 1e-12),  # rounding
])
def test_a_choice_is_checked(cache, monkeypatch, bad):
    monkeypatch.setattr(_unwindowed, "_chosen_a_priori", lambda *args: bad)
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 2, "Yukawa", 3, 7.0, root_extent=1.0, tolerance=1e-9)
    assert cert["setting_source"] == "search"
    want = _windowed(cache, 2, "Yukawa", 3, 7.0)
    assert _relative_error(_values(table), want) <= 1e-9


def test_given_settings_that_should_miss_are_warned_of(cache):
    def assemble(**options):
        return assemble_unwindowed_parameterized_table(
            cache, 2, "Yukawa", 4, 4.0, root_extent=1.0, **options)

    choice = choose_unwindowed_parameters(2, "Yukawa", 4, 4.0, 1e-10)
    advice = (
        f"above the requested 1.0e-10; p_star={choice.p_star} and "
        f"smooth_quad_order={choice.smooth_quad_order} should reach it")
    with (pytest.warns(UserWarning, match=advice) as record,
          pytest.raises(RKEQuadratureError)):
        assemble(tolerance=1e-10, p_star=3, smooth_quad_order=8)
    assert record[0].filename == __file__
    with (pytest.warns(UserWarning, match="for 1 stored terms at any order"),
          pytest.raises(RKEQuadratureError)):
        assemble(tolerance=1e-10, p_star=1)
    with (pytest.warns(UserWarning, match="at smooth_quad_order=6"),
          pytest.raises(RKEQuadratureError)):
        assemble(tolerance=1e-10, smooth_quad_order=6)
    # too low an order for the modes and terms
    with (pytest.warns(UserWarning, match="no error estimate for 4 stored"),
          pytest.raises(RKEQuadratureError)):
        assemble(tolerance=1e-10, p_star=4, smooth_quad_order=5)
    # a setting that should meet the tolerance
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, cert = assemble(tolerance=1e-8, p_star=4, smooth_quad_order=16)
    assert cert["setting_source"] == "caller"
    assert cert["a_priori_estimate"] == unwindowed_a_priori_estimate(
        2, "Yukawa", 4, 4.0, 4, 16)


def test_a_warning_where_no_setting_is_known(cache):
    with (pytest.warns(UserWarning, match="no setting is known to reach it"),
          pytest.raises((RKEQuadratureError, RKEWindowConditioningError))):
        assemble_unwindowed_parameterized_table(
            cache, 2, "Yukawa", 6, 8.0, root_extent=1.0, tolerance=1e-10,
            p_star=6, smooth_quad_order=20)


# }}}


# {{{ the stored figures


@pytest.mark.parametrize("kernel", KERNELS)
def test_figures_survive_the_table_manager(tmp_path, cache, kernel):
    from sumpy.kernel import HelmholtzKernel, YukawaKernel

    from volumential.tables.cache import NearFieldInteractionTableManager

    yukawa = kernel == "Yukawa"
    knl = YukawaKernel(2) if yukawa else HelmholtzKernel(2)
    parameter = {"lam" if yukawa else "k": 2.0}
    dtype = np.float64 if yukawa else np.complex128
    table, cert = assemble_unwindowed_parameterized_table(
        cache, 2, kernel, 3, 2.0, root_extent=2.0, source_box_level=1)
    provenance = unwindowed_table_provenance(cert)
    for name in ("error_estimate", "a_priori_estimate", "a_priori_safety_factor"):
        assert provenance[name] == cert[name] > 0.0

    def manager(**options):
        return NearFieldInteractionTableManager(
            str(tmp_path / "manager.sqlite"), root_extent=2.0, progress_bar=False,
            dtype=dtype, **options)

    with manager() as writer:
        writer.register_external_table(
            2, repr(knl), 3, table, source_box_level=1, sumpy_knl=knl,
            provenance=provenance, **parameter)
    with manager() as reader:
        loaded, recomputed = reader.get_table(
            2, repr(knl), 3, source_box_level=1, sumpy_knl=knl, **parameter)
    assert not recomputed
    for name, value in provenance.items():
        # to the last bit, on the assembled table and on the loaded one
        assert getattr(table, f"provenance_{name}") == value
        assert getattr(loaded, f"provenance_{name}") == value
    np.testing.assert_array_equal(_values(loaded), _values(table))


# }}}


# vim: foldmethod=marker
