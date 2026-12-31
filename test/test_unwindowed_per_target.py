# SPDX-License-Identifier: MIT
"""Tests of unwindowed tables with settings per target, for ``theta`` up to 32.

The reference is a quadrature of the kernel itself, written here: panels graded
towards the target, or pyramids over the faces of the cube for a target inside it.
It shares no code with the assembly or with the windowed tables, and it is compared
with those too.

The tests check

* what is refused, and that the message names the limit;
* the stored powers against the identity tables, and the condition on the Gauss
  order;
* that no target that needs stored powers lacks them, at ``theta`` drawn at random;
* errors against the estimate and the tolerance, at even and odd orders;
* the cache, the table manager, the scaling with the box, and that neither extended
  precision nor the other unwindowed assembly is involved.
"""

from __future__ import annotations

import inspect
import itertools
import math

import numpy as np
import pytest
from scipy import special

from volumential.tables.windowed_rke import (
    UNWINDOWED_PER_TARGET_MAX_THETA,
    UNWINDOWED_PER_TARGET_ORDERS,
    UNWINDOWED_PER_TARGET_SAFETY_FACTOR,
    RKEParameterRangeError,
    UnwindowedPerTargetChoice,
    _per_target,
    _per_target_rule,
    _reduced_powers,
    _unwindowed,
    assemble_unwindowed_parameterized_table,
    assemble_unwindowed_per_target_table,
    assemble_windowed_parameterized_table,
    build_unwindowed_per_target_terms,
    choose_unwindowed_per_target_parameters,
    unwindowed_table_provenance,
)


KERNELS = ("Yukawa", "Helmholtz")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("per-target") / "terms.sqlite"


def _values(table):
    return table.get_reduced_table_data()[1]


# {{{ the reference


def _gauss(count):
    x, w = np.polynomial.legendre.leggauss(count)
    return 0.5 * (1.0 + x), 0.5 * w


def _modes(q, y):
    """Lagrange polynomials at the Gauss nodes, as products, ``[mode, *y.shape]``."""
    nodes = _gauss(q)[0]
    return np.array([
        np.prod([(y - nodes[j]) / (nodes[i] - nodes[j]) for j in range(q) if j != i],
                axis=0) * np.ones_like(y)
        for i in range(q)])


def _kernel(dim, kernel, theta, r):
    z = theta * r
    if dim == 2:
        if kernel == "Yukawa":
            return special.k0(z) / (2.0 * np.pi)
        return 0.25 * (1j * special.j0(z) - special.y0(z))
    wave = np.exp(-z) if kernel == "Yukawa" else np.exp(1j * z)
    return wave / (4.0 * np.pi * r)


def _panels(x, distance, smallest):
    """Offsets from *x* and weights on ``[0, 1]``: panels as wide as they are far."""
    y, w = _gauss(14)
    offsets, weights = [], []
    for sign, start, end in (
            (1.0, max(-x, 0.0), 1.0 - x), (-1.0, max(x - 1.0, 0.0), x)):
        a = start
        while a < end:
            b = a + min(max(a, 0.5 * distance, smallest), 0.25)
            if b > end or end - b < 0.25 * (b - a):
                b = end
            offsets.append(sign * (a + (b - a) * y))
            weights.append((b - a) * w)
            a = b
    return np.concatenate(offsets), np.concatenate(weights)


def _reference_row(dim, kernel, q, theta, target):
    """The integrals of the kernel times every source mode, ``[(q,) * dim]``."""
    gap = np.maximum(np.maximum(-target, target - 1.0), 0.0)
    distance = float(np.linalg.norm(gap))
    if dim == 2 or distance > 0.0:
        rules = [_panels(x, distance, 2.0**-34) for x in target]
        basis = [
            _modes(q, x + o) * w for x, (o, w) in zip(target, rules, strict=True)]
        squared = sum(np.ix_(*[o * o for o, _ in rules]))
        values = _kernel(dim, kernel, theta, np.sqrt(squared))
        for b in basis:
            values = np.tensordot(values, b, axes=(0, 1))
        return values
    result = 0.0
    y, w = _gauss(14)
    u = np.concatenate([(i + y) / 4.0 for i in range(4)])
    wu = np.concatenate([w / 4.0] * 4) * u * u
    for axis, side in itertools.product(range(3), (0.0, 1.0)):
        height = abs(side - target[axis])
        b, c = (a for a in range(3) if a != axis)
        (o1, w1), (o2, w2) = (_panels(target[a], height, 0.0) for a in (b, c))
        face = np.sqrt(height**2 + o1[:, None] ** 2 + o2**2)
        first = _modes(q, target[axis] + u * (side - target[axis])) * wu * height
        second = _modes(q, target[b] + u[:, None] * o1) * w1
        third = _modes(q, target[c] + u[:, None] * o2) * w2
        part = np.array([
            second[:, i] @ _kernel(3, kernel, theta, ui * face) @ third[:, i].T
            for i, ui in enumerate(u)])
        part = np.tensordot(first, part, axes=1)
        result = result + np.moveaxis(part, (0, 1, 2), (axis, b, c))
    return result


def _errors(cache, dim, kernel, q, theta, targets, **options):
    """Error and estimate for some targets, over the largest entry of the table."""
    table, cert = assemble_unwindowed_per_target_table(
        cache, dim, kernel, q, theta, root_extent=1.0, **options)
    choice = choose_unwindowed_per_target_parameters(
        dim, kernel, q, theta, cert["tolerance"])
    entries = _per_target._Entries(dim, q)
    values = _values(table)
    errors = []
    for t in targets:
        row = _reference_row(dim, kernel, q, theta, entries.positions[t])
        mine = np.flatnonzero(entries.target == t)
        want = row[tuple(entries.mode[mine].T)]
        errors.append(np.max(np.abs(values[mine] - want)))
    estimates = (choice.quadrature_estimates + choice.rounding_estimates)[targets]
    return np.array(errors) / np.max(np.abs(values)), estimates, cert


def _some_targets(dim, q, count, seed=0):
    """The nearest outside one, one inside, the farthest, and *count* at random."""
    distance = _per_target_rule._near_targets(dim, q).distance
    outside = np.where(distance > 0.0, distance, np.inf)
    drawn = np.random.default_rng(seed).choice(
        distance.size, min(count, distance.size), replace=False)
    return np.unique([
        np.argmin(outside), np.argmin(distance), np.argmax(distance), *drawn])


def _assert_accurate(errors, estimates, cert):
    # an error below 1e-13 may also be the reference's
    assert np.all(errors <= 1e-13 + cert["a_priori_safety_factor"] * estimates)
    assert np.max(errors) <= cert["tolerance"]


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize(("dim", "q"), [(2, 5), (3, 4)])
def test_the_reference_against_windowed_tables(tmp_path, dim, q, kernel):
    table, _ = assemble_windowed_parameterized_table(
        tmp_path / "w.sqlite", dim, kernel, q, 6.0, root_extent=1.0,
        smooth_quad_order=48)
    values = _values(table)
    entries = _per_target._Entries(dim, q)
    for t in _some_targets(dim, q, 4):
        row = _reference_row(dim, kernel, q, 6.0, entries.positions[t])
        mine = np.flatnonzero(entries.target == t)
        np.testing.assert_allclose(
            values[mine], row[tuple(entries.mode[mine].T)], rtol=0.0,
            atol=2e-13 * np.max(np.abs(values)))


# }}}


# {{{ refusals


@pytest.mark.parametrize("name", ["theta", "tolerance"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, 10**400])
def test_not_finite_and_positive(name, value):
    arguments = {"theta": 1.0, "tolerance": 1e-8, name: value}
    with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
        choose_unwindowed_per_target_parameters(2, "Yukawa", 4, **arguments)


@pytest.mark.parametrize("name", ["theta", "tolerance"])
@pytest.mark.parametrize("value", ["1.0", None, True, 1.0 + 0.0j, [1.0]])
def test_not_a_real_number(name, value):
    arguments = {"theta": 1.0, "tolerance": 1e-8, name: value}
    with pytest.raises(ValueError, match=f"{name} must be a real number"):
        choose_unwindowed_per_target_parameters(2, "Yukawa", 4, **arguments)


@pytest.mark.parametrize("value", ["1.0", None, True, 1.0 + 0.5j, -1.0, math.nan])
def test_parameters_of_the_assembly(cache, value):
    with pytest.raises(ValueError, match="parameter must be"):
        assemble_unwindowed_per_target_table(cache, 2, "Yukawa", 4, value)


@pytest.mark.parametrize("function", [
    lambda *a: choose_unwindowed_per_target_parameters(*a, 1.0, 1e-8),
    lambda *a: assemble_unwindowed_per_target_table("unused", *a, 1.0)])
def test_kernels_dimensions_and_orders(function):
    with pytest.raises(NotImplementedError, match="Helmholtz and Yukawa, got"):
        function(2, "Laplace", 4)
    with pytest.raises(ValueError, match="dim"):
        function(4, "Yukawa", 4)
    with pytest.raises(ValueError, match="q_order must be an integer"):
        function(2, "Yukawa", 3.5)


@pytest.mark.parametrize("dim", [2, 3])
def test_range(cache, dim):
    lowest, highest = UNWINDOWED_PER_TARGET_ORDERS[dim]
    for q in (lowest - 1, highest + 1):
        with pytest.raises(
                RKEParameterRangeError, match=f"orders {lowest} to {highest}"):
            choose_unwindowed_per_target_parameters(dim, "Yukawa", q, 1.0, 1e-8)
        with pytest.raises(RKEParameterRangeError, match=f"not at order {q}"):
            build_unwindowed_per_target_terms(cache, dim, q)
    with pytest.raises(RKEParameterRangeError, match="exceeds 32, the largest one"):
        choose_unwindowed_per_target_parameters(dim, "Yukawa", 4, 32.1, 1e-8)
    with pytest.raises(RKEParameterRangeError, match="below 1e-10"):
        choose_unwindowed_per_target_parameters(dim, "Yukawa", 4, 1.0, 9e-11)
    # the box width counts, not the parameter alone
    with pytest.raises(RKEParameterRangeError, match="theta = 40 exceeds 32"):
        assemble_unwindowed_per_target_table(
            cache, dim, "Helmholtz", 4, 160.0, root_extent=1.0, source_box_level=2)


# }}}


# {{{ the stored powers


@pytest.mark.parametrize(("dim", "q"), [(2, 4), (2, 7), (2, 12), (3, 4)])
def test_stored_powers_against_the_identity_tables(cache, dim, q):
    """The power less its Gauss sum is the same with and without the polynomial."""
    entries = _per_target._Entries(dim, q)
    powers = _per_target._StoredPowers(cache, entries)
    for stored in _per_target_rule.stored_power_sets(dim, q):
        order = stored.lowest_order
        assert stored.degree % 2 == 0
        assert stored.degree <= 2 * order - q
        functions, where, data = powers.reduced(stored)
        # the entries of a few targets
        some = np.isin(entries.target[where], _some_targets(dim, q, 6))
        ids = where[some]
        for m in (1, 2, 5):
            name = _unwindowed._term_name(dim, m)
            plain = _unwindowed._build_or_load_power_term(
                cache, entries.base, entries.ids, name)[ids]
            power = 2 * m - 1 if dim == 3 else 2 * m

            def both(r, m=m, power=power, functions=functions):
                log = np.log(r) if dim == 2 else 1.0
                return r**power * log + 1j * functions(r, m)[m - 1]

            sums = _per_target._integrate(entries, ids, both, order, 0.0)
            peak = np.max(np.abs(plain))
            want, got = plain - sums.real, data[m - 1, some] - sums.imag
            if dim == 3 or 2 * m <= 2 * order - q:
                np.testing.assert_allclose(got, want, rtol=0.0, atol=2e-12 * peak)
            else:
                # the condition that the terms with log(D) add in 2D
                assert (q, order, m) == (7, 8, 5)
                assert np.max(np.abs(got - want)) > 1e-11 * peak


def test_order_seven_at_theta_two(cache):
    """With six terms at 8 nodes a polynomial of degree 10 would be missed."""
    estimates = _per_target_rule._Estimates(2, "Yukawa", 7, 2.0)
    assert np.isinf(estimates.split(8)[5])
    assert np.all(np.isfinite(estimates.split(8)[:5]))
    assert np.all(np.isfinite(estimates.split(12)))
    targets = _some_targets(2, 7, 40)
    for kernel in KERNELS:
        errors, estimated, cert = _errors(cache, 2, kernel, 7, 2.0, targets)
        _assert_accurate(errors, estimated, cert)


@pytest.mark.parametrize(("dim", "q"), [
    (2, 2), (2, 4), (2, 7), (2, 9), (2, 12), (3, 2), (3, 4), (3, 5), (3, 6)])
def test_no_target_lacks_its_powers(dim, q):
    """Draws of ``theta``, many of them close to 3."""
    rng = np.random.default_rng(20 * q + dim)
    drawn = np.concatenate([
        rng.uniform(0.5, 32.0, 60), rng.uniform(2.8, 3.2, 30),
        2.0 ** rng.uniform(-6.0, 5.0, 30), [UNWINDOWED_PER_TARGET_MAX_THETA]])
    for i, theta in enumerate(drawn):
        tolerance = 1e-10 if i % 3 else 10.0 ** rng.uniform(-10.0, -3.0)
        choice = choose_unwindowed_per_target_parameters(
            dim, KERNELS[i % 2], q, float(theta), tolerance)
        split = choice.p_star > 0
        order, = np.unique(choice.smooth_quad_order[split])
        assert np.unique(choice.p_star[split]).size == 1
        assert np.all(_per_target_rule.set_for_order(dim, q, order).stored[split])
        # one left out waits for a higher order: only at the lowest one, for the next
        ladder = [n for n in _per_target_rule._ORDERS[dim] if n > q]
        highest = ladder[1] if order == ladder[0] else order
        assert np.max(choice.smooth_quad_order) <= highest
        total = choice.quadrature_estimates + choice.rounding_estimates
        assert np.max(total) == choice.a_priori_estimate
        assert choice.safety_factor * choice.a_priori_estimate <= tolerance


def test_a_target_not_stored_waits_for_a_higher_order(monkeypatch):
    sets = _per_target_rule.stored_power_sets(2, 4)
    full = choose_unwindowed_per_target_parameters(2, "Yukawa", 4, 20.0, 1e-10)
    distance = _per_target_rule._near_targets(2, 4).distance
    split = np.flatnonzero((full.p_star > 0) & (distance > 0.0))
    left_out = split[np.argmax(distance[split])]
    fewer = sets[1].stored.copy()
    fewer[left_out] = False
    smaller = _reduced_powers.PowerSet(
        sets[1].lowest_order, sets[1].degree, sets[1].extent, fewer)
    monkeypatch.setattr(
        _per_target_rule, "stored_power_sets", lambda dim, q: (sets[0], smaller))
    choice = choose_unwindowed_per_target_parameters(2, "Yukawa", 4, 20.0, 1e-10)
    assert choice.p_star[left_out] == 0
    assert choice.smooth_quad_order[left_out] > full.smooth_quad_order[left_out]
    others = np.arange(distance.size) != left_out
    np.testing.assert_array_equal(choice.p_star[others], full.p_star[others])


# }}}


# {{{ the rule


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel", KERNELS)
def test_near_targets_get_terms_and_far_ones_none(dim, kernel):
    choice = choose_unwindowed_per_target_parameters(dim, kernel, 4, 16.0, 1e-10)
    assert isinstance(choice, UnwindowedPerTargetChoice)
    assert not choice.p_star.flags.writeable
    gap = np.maximum(np.maximum(choice.positions - 1.0, -choice.positions), 0.0)
    distance = np.linalg.norm(gap, axis=1)
    split = choice.p_star > 0
    assert np.all(split[distance == 0.0])
    assert np.max(distance[split]) < 0.3
    assert np.min(distance[~split]) > 0.02
    # farther targets need no higher order
    order = choice.smooth_quad_order[~split]
    along = np.argsort(distance[~split])
    assert order[along[0]] > order[along[-1]]
    assert sum(count for _, _, count in choice.groups) == distance.size


def test_rounding_covers_distant_and_near_targets():
    """The two parts that estimates of the quadrature error alone leave out."""
    targets = _per_target_rule._near_targets(2, 4)
    estimates = _per_target_rule._Estimates(2, "Helmholtz", 4, 32.0)
    rounding = estimates.plain_rounding(targets)
    # the phase theta r of the farthest target is off by theta r u, times the kernel
    far = int(np.argmax(targets.distance))
    kernel, _ = _per_target_rule._leading_term_integrals(
        2, estimates.modes, float(targets.farthest[far]))
    phase = 32.0 * targets.farthest[far] * 2.0**-53
    assert rounding[far] >= phase * kernel * 32.0**2 / (2 * np.pi) / estimates.size
    assert rounding[far] > 1e-15
    assert estimates.plain(64, targets)[far] < 1e-3 * rounding[far]
    # next to the box the distances to the nodes add to it
    near = np.argmin(np.where(targets.distance > 0.0, targets.distance, np.inf))
    middle = np.argmin(np.abs(targets.farthest - targets.farthest[near])
                       + 1e3 * (targets.distance < 0.2))
    assert rounding[near] > rounding[middle]


# }}}


# {{{ accuracy


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize(("dim", "q", "count"), [(2, 4, 30), (2, 7, 20), (3, 3, 6)])
@pytest.mark.parametrize("theta", [3.05, 32.0])
def test_errors(cache, dim, q, count, kernel, theta):
    targets = _some_targets(dim, q, count, seed=int(theta))
    _assert_accurate(*_errors(cache, dim, kernel, q, theta, targets))


@pytest.mark.parametrize("dim", [2, 3])
def test_no_numerical_warnings(cache, dim):
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        for theta in (1e-20, 3.0, 32.0):
            assemble_unwindowed_per_target_table(
                cache, dim, "Helmholtz", 3, theta, root_extent=1.0)


@pytest.mark.parametrize("kernel", KERNELS)
def test_small_theta(cache, kernel):
    for theta in (1e-9, 0.02):
        _assert_accurate(*_errors(
            cache, 2, kernel, 4, theta, _some_targets(2, 4, 10)))


@pytest.mark.full_accuracy
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("q", range(2, 13))
def test_errors_2d(cache, q, kernel):
    drawn = np.random.default_rng(q).uniform(2.0, 32.0, 2)
    for theta in (2.0, 8.0, 16.0, 32.0, *drawn):
        targets = _some_targets(2, q, 150, seed=int(8 * theta))
        _assert_accurate(*_errors(cache, 2, kernel, q, float(theta), targets))


@pytest.mark.full_accuracy
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("q", range(2, 7))
def test_errors_3d(cache, q, kernel):
    drawn = np.random.default_rng(q).uniform(2.0, 32.0, 1)
    for theta in (2.0, 11.3, 32.0, *drawn):
        targets = _some_targets(3, q, 24, seed=int(8 * theta))
        _assert_accurate(*_errors(cache, 3, kernel, q, float(theta), targets))


@pytest.mark.parametrize("kernel", KERNELS)
def test_looser_tolerances(cache, kernel):
    orders = []
    for tolerance in (1e-6, 1e-8, 1e-10):
        errors, estimates, cert = _errors(
            cache, 2, kernel, 5, 12.0, _some_targets(2, 5, 40), tolerance=tolerance)
        _assert_accurate(errors, estimates, cert)
        assert cert["tolerance"] == tolerance
        orders.append(cert["smooth_quad_order"])
    assert orders == sorted(orders)
    assert orders[0] < orders[-1]


def test_every_entry_against_a_windowed_table(cache):
    table, cert = assemble_unwindowed_per_target_table(
        cache, 3, "Yukawa", 3, 10.0, root_extent=1.0)
    want = _values(assemble_windowed_parameterized_table(
        cache, 3, "Yukawa", 3, 10.0, root_extent=1.0, smooth_quad_order=48)[0])
    error = np.max(np.abs(_values(table) - want)) / np.max(np.abs(want))
    assert error <= cert["a_priori_safety_factor"] * cert["error_estimate"] <= 1e-10


# }}}


# {{{ the assembly around it


@pytest.mark.parametrize("kernel", KERNELS)
def test_box_size_enters_through_theta(cache, kernel):
    unit, _ = assemble_unwindowed_per_target_table(
        cache, 2, kernel, 4, 10.0, root_extent=1.0)
    small, cert = assemble_unwindowed_per_target_table(
        cache, 2, kernel, 4, 40.0, root_extent=2.0, source_box_level=3)
    assert cert["theta"] == 10.0
    assert small.source_box_extent == 0.25
    np.testing.assert_array_equal(_values(small), 0.0625 * _values(unit))


def test_certificate(cache):
    table, cert = assemble_unwindowed_per_target_table(
        cache, 2, "Yukawa", 4, 20.0, root_extent=1.0)
    choice = choose_unwindowed_per_target_parameters(2, "Yukawa", 4, 20.0, 1e-10)
    assert cert["settings"] == choice.groups
    assert cert["a_priori_estimate"] == choice.a_priori_estimate
    assert cert["a_priori_safety_factor"] == UNWINDOWED_PER_TARGET_SAFETY_FACTOR
    assert (cert["error_estimate"]
            <= cert["quadrature_estimate"] + cert["rounding_estimate"])
    assert cert["rounding_estimate"] > 0.0
    # the powers themselves would have a sum of 1e6 here
    assert cert["condition_number"] < 100.0
    for name, value in unwindowed_table_provenance(cert).items():
        assert getattr(table, f"provenance_{name}") == value


def test_stored_powers_are_loaded(tmp_path, monkeypatch):
    path = tmp_path / "terms.sqlite"

    def assemble():
        table, _ = assemble_unwindowed_per_target_table(
            path, 2, "Helmholtz", 3, 14.0, root_extent=1.0)
        return _values(table)

    size = build_unwindowed_per_target_terms(path, 2, 3)
    first = assemble()
    files = sorted((tmp_path / "terms.sqlite.powers").iterdir())
    assert size <= sum(f.stat().st_size for f in files)

    def refuse(*args, **kwargs):
        raise AssertionError("built again")

    with monkeypatch.context() as patch:
        patch.setattr(_reduced_powers, "box_integrals", refuse)
        patch.setattr(_reduced_powers, "_radial_coefficients", refuse)
        np.testing.assert_array_equal(assemble(), first)
        # the parameter and the kernel need nothing new
        assemble_unwindowed_per_target_table(path, 2, "Yukawa", 3, 5.0)
    # a damaged file is built again, to the same numbers
    for f in files:
        f.write_bytes(f.read_bytes()[:200])
    np.testing.assert_array_equal(assemble(), first)


@pytest.mark.parametrize("kernel", KERNELS)
def test_tables_survive_the_table_manager(tmp_path, cache, kernel):
    from sumpy.kernel import HelmholtzKernel, YukawaKernel

    from volumential.tables.cache import NearFieldInteractionTableManager

    yukawa = kernel == "Yukawa"
    knl = YukawaKernel(2) if yukawa else HelmholtzKernel(2)
    parameter = {"lam" if yukawa else "k": 24.0}
    table, cert = assemble_unwindowed_per_target_table(
        cache, 2, kernel, 4, 24.0, root_extent=2.0, source_box_level=1)
    provenance = unwindowed_table_provenance(cert)

    def manager():
        return NearFieldInteractionTableManager(
            str(tmp_path / "manager.sqlite"), root_extent=2.0, progress_bar=False,
            dtype=np.float64 if yukawa else np.complex128)

    with manager() as writer:
        writer.register_external_table(
            2, repr(knl), 4, table, source_box_level=1, sumpy_knl=knl,
            provenance=provenance, **parameter)
    with manager() as reader:
        loaded, recomputed = reader.get_table(
            2, repr(knl), 4, source_box_level=1, sumpy_knl=knl, **parameter)
    assert not recomputed
    for name, value in provenance.items():
        assert getattr(loaded, f"provenance_{name}") == value
    np.testing.assert_array_equal(_values(loaded), _values(table))


def test_the_other_assembly_is_unchanged(tmp_path):
    """It neither uses these settings nor sees what is stored for them."""
    def assemble(path):
        table, cert = assemble_unwindowed_parameterized_table(
            path, 2, "Yukawa", 4, 3.0, root_extent=1.0)
        return _values(table), cert

    alone, cert = assemble(tmp_path / "a.sqlite")
    build_unwindowed_per_target_terms(tmp_path / "b.sqlite", 2, 4)
    beside, other = assemble(tmp_path / "b.sqlite")
    np.testing.assert_array_equal(alone, beside)
    assert cert == other
    assert "settings" not in cert
    with pytest.raises(RKEParameterRangeError, match="exceeds 8"):
        assemble_unwindowed_parameterized_table(
            tmp_path / "a.sqlite", 2, "Yukawa", 4, 12.0, root_extent=1.0)


def test_no_extended_precision(tmp_path, cache, monkeypatch):
    for module in (_per_target, _per_target_rule, _reduced_powers):
        source = inspect.getsource(module)
        for name in ("longdouble", "longfloat", "float128", "float96", "complex256"):
            assert name not in source

    def assemble(path):
        table, _ = assemble_unwindowed_per_target_table(
            path, 2, "Helmholtz", 5, 23.0, root_extent=1.0)
        return _values(table)

    want = assemble(cache)
    # built and assembled anew on a machine whose extended type is the double
    monkeypatch.setattr(np, "longdouble", np.float64)
    monkeypatch.setattr(np, "clongdouble", np.complex128)
    for cached in (
            _per_target_rule.stored_power_sets, _per_target_rule.scaled_size,
            _per_target_rule._mode_numbers, _per_target_rule._near_targets,
            _reduced_powers.reduced_power_peaks):
        cached.cache_clear()
    np.testing.assert_array_equal(assemble(tmp_path / "new.sqlite"), want)


# }}}


# vim: foldmethod=marker
