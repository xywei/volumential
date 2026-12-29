# SPDX-License-Identifier: MIT
"""Tests of the kernel-family table builder and its Loopty kernels.

They check the description of a member (derivatives, logarithms, combinations
and the functions of a line it implies), the two ways to compute a face against
each other, rows against the stored high-precision references and at targets on
the box's edges and corners, whole tables against the hand-written builder for
every kernel it has, and members it does not have: components of the Stokeslet,
of the Kelvin displacement and of the Stokes stress.
"""

from __future__ import annotations

import csv
import functools
import itertools
import math
import pathlib

import numpy as np
import pytest

from volumential._runtime.native_c_backend import native_c_available
from volumential.tables.identity import (
    AxisAlignedBox,
    build_identity_table,
    identity_cardinal_rows,
)
from volumential.tables.identity.family import (
    Kernel,
    build_family_table,
    combination,
    family_member,
    family_rows,
    line_combination,
    line_terms,
    log_power,
    power,
)
from volumential.tables.identity.family_spatial import gauss_faces, near_faces
from volumential.tables.identity.layout import (
    INTERNAL_IDENTITY_KERNELS,
    SUPPORTED_IDENTITY_KERNELS,
    _sumpy_kernel_for,
)
from volumential.tables.identity.legendre import (
    _gauss_rule_double_double,
    accurate_gauss_rule,
)


#: Every kernel the hand-written builder has.
MEMBERS = SUPPORTED_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS
MEMBERS_3D = tuple(name for dim, name in MEMBERS if dim == 3)
HESSIAN = tuple(f"Biharmonic-D{a}{b}" for a, b in
                itertools.combinations_with_replacement("xyz", 2))
REFERENCE_DIR = pathlib.Path(__file__).resolve().parent / "reference_data"

needs_compiler = pytest.mark.skipif(
    not native_c_available(), reason="needs a C compiler")
FULL = pytest.mark.full_accuracy

# Distinct 3D symmetry orbits; remaining MEMBERS_3D entries are axis permutations.
_FACE_ORBIT_REPS_3D = frozenset({
    "Laplace",
    "Laplace-Dx",
    "Biharmonic",
    "Biharmonic-Dx",
    "Biharmonic-Dxx",
    "Biharmonic-Dxy",
    "Biharmonic-Dxxx",
    "Biharmonic-Dxxy",
    "Biharmonic-Dxyz",
})


@pytest.fixture(scope="module", autouse=True)
def _clear_identity_family_test_caches():
    yield
    _references.cache_clear()
    _case_targets.cache_clear()


def displacement_kernel(j: int, k: int, mu: float, nu: float) -> Kernel:
    """Kelvin displacement ``(j, k)``; the Stokeslet at ``nu = 1/2``.

    With sumpy's sign, that of the Laplace operator's delta source.
    """
    delta = float(j == k)
    dyad = delta * power(-1) + -1.0 * power(1).diff(j).diff(k)
    return -((3 - 4 * nu) * delta * power(-1) + dyad) / (
        16 * math.pi * mu * (1 - nu))


# {{{ the description


def test_terms_of_the_derivatives():
    """``d_x d_y r = -d_x d_y / r^3``, ``d_x log r = -d_x / r^2`` and more."""
    assert power(1).diff(0).diff(1).terms == ((((1, 1, 0), -3, 0), -1.0),)
    assert dict(power(1).diff(0).diff(0).terms) == {
        ((0, 0, 0), -1, 0): 1.0, ((2, 0, 0), -3, 0): -1.0}
    assert power(1).diff(0).diff(1).degree == -1
    assert log_power(0).diff(0).terms == ((((1, 0), -2, 0), -1.0),)
    assert dict(log_power(2).diff(1).terms) == {
        ((0, 1), 0, 1): -2.0, ((0, 1), 0, 0): -1.0}


def test_what_the_logarithm_multiplies():
    """``k(lam d) = lam^degree (k(d) + log(lam) log_part(d))``."""
    d, lam = np.random.default_rng(2).normal(size=(2, 20)), 1.7
    r2 = (d**2).sum(0)
    for kernel in (log_power(0), log_power(2), log_power(2).diff(0),
                   log_power(2).diff(0).diff(0)):
        assert kernel.log_part is not None
        want = lam**kernel.degree * (
            kernel(d, r2) + math.log(lam) * kernel.log_part(d, r2))
        np.testing.assert_allclose(kernel(lam * d, lam**2 * r2), want, rtol=1e-12)
    assert log_power(0).diff(0).log_part is None


@pytest.mark.parametrize("kernel", [
    power(-1), power(1), power(1).diff(0), power(-1).diff(2), log_power(0),
    log_power(2), log_power(2).diff(1).diff(1)])
def test_derivatives_match_finite_differences(kernel):
    """:meth:`Kernel.diff` is the derivative in the target's coordinates."""
    d = np.random.default_rng(3).normal(size=(kernel.dim, 20))
    step = 1e-5
    for axis in range(kernel.dim):
        shift = np.zeros((kernel.dim, 1))
        shift[axis] = step
        up, down = d - shift, d + shift
        fd = (kernel(up, (up**2).sum(0))
              - kernel(down, (down**2).sum(0))) / (2 * step)
        got = kernel.diff(axis)(d, (d**2).sum(0))
        np.testing.assert_allclose(got, fd, atol=1e-7 * np.abs(fd).max())


@pytest.mark.parametrize(("dim", "name"), MEMBERS)
def test_line_terms_are_the_kernel(dim, name):
    """On every line a member is the combination of the functions listed."""
    kernel = family_member(name, dim)
    d = np.random.default_rng(4).normal(size=(dim, 20))
    r2 = (d**2).sum(0)
    want = kernel(d, r2)
    for line in range(dim):
        delta2 = r2 - d[line]**2
        got = np.zeros(20)
        for (eps, p, m), factors in line_terms(kernel, line).items():
            function = d[line]**eps * r2 ** (p / 2) * (np.log(r2) / 2) ** m
            for powers, half, c in factors:
                got += c * function * delta2**half * np.prod(
                    [x**b for x, b in zip(d, powers, strict=True)], axis=0)
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12)


def test_line_combination_is_the_kernel():
    """The same from the coefficients a compiled face takes."""
    functions = ((1, -3), (0, -3), (1, -5), (0, -5))
    natural = (0, 2, 2, 4)
    kernel = power(1).diff(0).diff(1).diff(1)
    d = np.random.default_rng(4).normal(size=(3, 20))
    r = np.sqrt((d**2).sum(0))
    for line in range(3):
        a, b = (axis for axis in range(3) if axis != line)
        delta = np.hypot(d[a], d[b])
        combine, lift = line_combination(kernel, line, (a, b), functions)
        got = np.zeros(20)
        for i, (eps, p) in enumerate(functions):
            powers = sum(combine[i, j, k] * (d[a] / delta)**j * (d[b] / delta)**k
                         for j, k in np.ndindex(*combine.shape[1:]))
            got += (d[line]**eps * r**p * delta ** natural[i] * powers
                    * (lift[i, 0] / delta + lift[i, 1] + lift[i, 2] * delta))
        np.testing.assert_allclose(got, kernel(d, r * r), rtol=1e-11, atol=1e-12)


def test_refusals():
    """What has no moments is refused by name, before a number is computed."""
    with pytest.raises(ValueError, match="one degree"):
        power(1) + power(-1)
    with pytest.raises(ValueError, match="dimensions"):
        power(0) + power(0, dim=2)
    targets = np.zeros((1, 3))
    with pytest.raises(NotImplementedError, match="not integrable"):
        family_rows(power(-1).diff(0).diff(0), targets, 3)
    with pytest.raises(NotImplementedError, match="no face kernel"):
        family_rows(power(3).diff(0), targets, 3)
    with pytest.raises(NotImplementedError, match="power of the logarithm"):
        Kernel((((((0, 0), 0, 2), 1.0)),), 2).log_part  # noqa: B018


@pytest.mark.parametrize("nu", [0.5, 0.3])
@pytest.mark.parametrize("axes", [(0, 0), (0, 1), (1, 2), (2, 2)])
def test_combination_finds_the_recipes(nu, axes):
    """The recipes of the Stokeslet and Kelvin tables, from the terms alone."""
    from volumential.kernels.free_space import (
        kelvin_displacement,
        stokes_velocity,
    )
    from volumential.tables.recipes import find_recipe

    j, k = axes
    mu = 1.3
    recipe = find_recipe(
        stokes_velocity(3, j, k, mu=mu) if nu == 0.5 else
        kelvin_displacement(3, j, k, mu=mu, lame_lambda=2 * mu * nu / (1 - 2 * nu)))
    want = {term.base: term.coefficient for term in recipe.terms}
    got = combination(displacement_kernel(j, k, mu, nu),
                      {base: family_member(base) for base in want})
    assert got == pytest.approx(want, rel=1e-13)
    with pytest.raises(ValueError, match="not a combination"):
        combination(power(1).diff(0).diff(1), {"Laplace": family_member("Laplace")})


# }}}


# {{{ numbers


@pytest.mark.parametrize("m", [1, 2, 3, 8, 33, 100, 257])
def test_accurate_gauss_rule(m):
    """Nodes and weights against the rule in double-double arithmetic."""
    nodes, weights = accurate_gauss_rule(m)
    want_nodes, want_weights = (
        (np.zeros(1), np.full(1, 2.0)) if m == 1 else _gauss_rule_double_double(m))
    assert np.abs(nodes - want_nodes).max() < 3e-16
    np.testing.assert_allclose(weights, want_weights, rtol=1e-14)
    np.testing.assert_array_equal(nodes, -nodes[::-1])


@needs_compiler
@pytest.mark.parametrize(
    "name",
    [
        name if name in _FACE_ORBIT_REPS_3D else pytest.param(name, marks=FULL)
        for name in MEMBERS_3D
    ],
)
def test_face_methods_agree(name):
    """Gauss in either in-face axis, and the recurrences, on the same faces."""
    rng = np.random.default_rng(5)
    h = rng.uniform(0.2, 0.5, 70) * rng.choice([-1.0, 1.0], 70)
    e0, e1 = rng.uniform(-1.1, 1.1, (2, 70))
    kernel, n = family_member(name), 4
    for normal in range(3):
        faces = [gauss_faces(kernel, normal, axis, h, e0, e1, n, 220)
                 for axis in (0, 1)]
        faces.append(near_faces(kernel, normal, h, e0, e1, n))
        scale = np.abs(faces[0]).max()
        assert np.abs(faces[1] - faces[0]).max() < 1e-12 * scale
        assert np.abs(faces[2] - faces[0]).max() < 1e-12 * scale


@functools.cache
def _references(
    dim: int, name: str, q: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    family, _, axes = name.partition("-D")
    order = {0: "", 1: "_gradient", 2: "_second_derivative"}[len(axes)]
    if (dim, family) == (2, "Laplace"):
        order = ""
    path = REFERENCE_DIR / f"identity_{family.lower()}{dim}d{order}_references.csv"
    with open(path) as fh:
        records = [rec for rec in csv.DictReader(
            line for line in fh if not line.startswith("#"))
            if int(rec["q_order"]) == q and int(rec["case_index"]) >= 0]
    points = _case_targets(dim, q)[
        :, [int(rec["case_index"]) for rec in records],
        [int(rec["target_index"]) for rec in records]]
    column = "d" + axes if axes else "value"
    return (points.T, np.array([int(rec["mode_index"]) for rec in records]),
            np.array([float(rec[column]) for rec in records]))


@functools.cache
def _case_targets(dim: int, q: int) -> np.ndarray:
    from volumential.tables.table import NearFieldInteractionTable

    return NearFieldInteractionTable(
        quad_order=q, dim=dim, sumpy_kernel=_sumpy_kernel_for(dim, "Laplace"),
        derive_kernel_func=False, source_box_extent=1.0,
        progress_bar=False)._get_case_target_points()


def _physical_rows(kernel: Kernel, targets: np.ndarray, q: int) -> np.ndarray:
    """Rows of the box ``[0, 1]^d`` from the reference frame's."""
    rows = family_rows(kernel, targets, q)
    if kernel.log_part is not None:
        # log(r / 2) = log r - log 2
        nodes, weights = np.polynomial.legendre.leggauss(q + 2)
        cardinal = _cardinal(q, nodes)
        grid = np.stack(np.meshgrid(nodes, nodes, indexing="ij"))
        for i, target in enumerate(targets):
            d = grid - target[:, None, None]
            values = kernel.log_part(d, (d**2).sum(0))
            rows[i] -= math.log(2) * np.einsum(
                "ij,ai,bj->ab", values, cardinal * weights,
                cardinal * weights).ravel()
    return 0.5 ** (kernel.dim + kernel.degree) * rows


def _cardinal(q: int, x: np.ndarray) -> np.ndarray:
    """The Lagrange cardinal functions of the Gauss nodes, at *x*."""
    from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all

    return evaluate_lagrange_basis_1d_all(
        np.polynomial.legendre.leggauss(q)[0], x)


@needs_compiler
@pytest.mark.parametrize("q", [3, 8, 16])
@pytest.mark.parametrize(("dim", "name"), [
    (3, "Laplace"), (3, "Laplace-Dx"), (3, "Biharmonic"), (3, "Biharmonic-Dy"),
    (3, "Biharmonic-Dxx"), (3, "Biharmonic-Dyz"),
    (2, "Laplace"), (2, "Laplace-Dx"), (2, "Biharmonic"), (2, "Biharmonic-Dy"),
    (2, "Biharmonic-Dxx"), (2, "Biharmonic-Dxy")])
def test_rows_match_references(dim, name, q):
    """Table entries against the references, relative to the largest one."""
    if (dim, name, q) == (3, "Laplace-Dx", 16):
        q = 12  # the highest order with references
    points, modes, want = _references(dim, name, q)
    kernel = family_member(name, dim)
    rows = _physical_rows(
        kernel, AxisAlignedBox(1.0, dim).to_reference(points), q)
    got = rows[np.arange(modes.size), modes]
    assert np.abs(got - want).max() < 5e-13 * np.abs(want).max()


@needs_compiler
@pytest.mark.parametrize(("dim", "name"), MEMBERS)
def test_rows_on_the_boundary(dim, name):
    """Targets on faces, edges and corners, and their lines outside the box."""
    levels = (-3.0, -1.0, 0.0, 1.0)
    targets = np.array([t for t in itertools.product(levels, repeat=dim)
                        if max(map(abs, t)) >= 1.0])
    want = identity_cardinal_rows(0.5 * (targets + 1.0), 4, kernel_type=name)
    got = _physical_rows(family_member(name, dim), targets, 4)
    assert np.abs(got - want).max() < 1e-12 * np.abs(want).max()


@needs_compiler
@pytest.mark.parametrize(("dim", "name"), MEMBERS)
def test_tables_match_the_builder(dim, name):
    """Every stored entry against the hand-written builder's."""
    for q in (1, 2, 3):
        want, _ = build_identity_table(dim, name, q, root_extent=0.7)
        got, _ = build_family_table(
            family_member(name, dim), _sumpy_kernel_for(dim, name), q,
            source_box_extent=0.7)
        want_ids, want_values = want.get_reduced_table_data()
        got_ids, got_values = got.get_reduced_table_data()
        np.testing.assert_array_equal(got_ids, want_ids)
        scale = np.abs(want_values).max()
        assert np.abs(got_values - want_values).max() < 1e-12 * scale


@needs_compiler
@pytest.mark.parametrize("nu", [0.5, 0.3])
def test_new_members_match_the_recipes(nu):
    """Stokeslet and Kelvin rows, built as members, against their recipes."""
    q = 4
    targets = np.random.default_rng(6).uniform(-2.5, 2.5, (40, 3))
    for j, k in ((0, 0), (0, 2)):
        kernel = displacement_kernel(j, k, 1.0, nu)
        name = "Biharmonic-D" + "xyz"[j] + "xyz"[k]
        bases = {b: family_member(b)
                 for b in ([name, "Laplace"] if j == k else [name])}
        want = sum(c * family_rows(bases[b], targets, q)
                   for b, c in combination(kernel, bases).items())
        got = family_rows(kernel, targets, q)
        assert np.abs(got - want).max() < 1e-13 * np.abs(want).max()


@needs_compiler
def test_a_new_kernel_makes_a_table(tmp_path):
    """The Stokeslet's table from its terms, against the assembled one."""
    from volumential.kernels.free_space import stokes_velocity
    from volumential.tables.cache import NearFieldInteractionTableManager

    q = 3
    sumpy_kernel = stokes_velocity(3, 0, 1, mu=1.3)
    got, _ = build_family_table(
        power(1).diff(0).diff(1) / (8 * math.pi * 1.3), sumpy_kernel, q)
    with NearFieldInteractionTableManager(
            str(tmp_path / "tables.sqlite"), root_extent=1.0,
            progress_bar=False) as manager:
        want, _ = manager.get_table(3, "stokeslet", q, sumpy_knl=sumpy_kernel)
    want_ids, want_values = want.get_reduced_table_data()
    got_ids, got_values = got.get_reduced_table_data()
    np.testing.assert_array_equal(got_ids, want_ids)
    scale = np.abs(want_values).max()
    assert np.abs(got_values - want_values).max() < 1e-12 * scale


@needs_compiler
def test_a_stress_is_a_member():
    """A Stokes stress from its terms: ``d_x d_y d_z / r^5`` alone."""
    # d_x d_y d_z r = -3 d_x d_y d_z / r^5 in the target's coordinates
    kernel = Kernel(((((1, 1, 1), -5, 0), 1.0),))
    targets = np.random.default_rng(7).uniform(-1.5, 1.5, (20, 3))
    want = family_rows(power(1).diff(0).diff(1).diff(2), targets, 4) / 3.0
    got = family_rows(kernel, targets, 4)
    assert np.abs(got + want).max() < 1e-13 * np.abs(want).max()


# }}}
