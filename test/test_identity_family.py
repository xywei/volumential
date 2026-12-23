# SPDX-License-Identifier: MIT
"""Tests of the kernel-family table builder and its Loopty kernels.

They check the description of a member (derivatives, combinations and the
moments along a line it implies), the two ways to compute a face against each
other, rows against the stored high-precision references and at targets on the
box's edges and corners, whole tables against the hand-written builder, and
members that builder does not have: components of the Stokeslet and of the
Kelvin displacement.
"""

from __future__ import annotations

import csv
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
    _gauss_faces,
    _recurrence_faces,
    build_family_table,
    combination,
    family_member,
    family_rows,
    line_combination,
    power,
)
from volumential.tables.identity.layout import _sumpy_kernel_for


HESSIAN = tuple(f"Biharmonic-D{a}{b}" for a, b in
                itertools.combinations_with_replacement("xyz", 2))
MEMBERS = ("Laplace", "Biharmonic", *HESSIAN)
REFERENCE_DIR = pathlib.Path(__file__).resolve().parent / "reference_data"

needs_compiler = pytest.mark.skipif(
    not native_c_available(), reason="needs a C compiler")


def displacement_kernel(j: int, k: int, mu: float, nu: float) -> Kernel:
    """Kelvin displacement ``(j, k)``; the Stokeslet at ``nu = 1/2``.

    With sumpy's sign, that of the Laplace operator's delta source.
    """
    delta = float(j == k)
    dyad = delta * power(-1) + -1.0 * power(1).diff(j).diff(k)
    return -((3 - 4 * nu) * delta * power(-1) + dyad) / (
        16 * math.pi * mu * (1 - nu))


# {{{ the description


def test_terms_of_a_second_derivative():
    """``d_x d_y r = -d_x d_y / r^3`` and ``d_x d_x r = 1/r - d_x^2 / r^3``."""
    assert power(1).diff(0).diff(1).terms == ((((1, 1, 0), -3), -1.0),)
    assert dict(power(1).diff(0).diff(0).terms) == {
        ((0, 0, 0), -1): 1.0, ((2, 0, 0), -3): -1.0}
    assert power(1).diff(0).diff(1).degree == -1


def test_derivatives_match_finite_differences():
    """:meth:`Kernel.diff` is the derivative in the target's coordinates."""
    d = np.random.default_rng(3).normal(size=(3, 20))
    step = 1e-5
    for kernel in (power(-1), power(1), power(1).diff(0), power(-1).diff(2)):
        for axis in range(3):
            shift = np.zeros((3, 1))
            shift[axis] = step
            up, down = d - shift, d + shift
            fd = (kernel(up, (up**2).sum(0))
                  - kernel(down, (down**2).sum(0))) / (2 * step)
            got = kernel.diff(axis)(d, (d**2).sum(0))
            np.testing.assert_allclose(got, fd, atol=1e-7 * np.abs(fd).max())


@pytest.mark.parametrize("kernel", [
    *map(family_member, ("Laplace", *HESSIAN)), displacement_kernel(0, 0, 1.3, 0.3)])
def test_line_combination_is_the_kernel(kernel):
    """On every line the primitives combine to the kernel, point by point."""
    d = np.random.default_rng(4).normal(size=(3, 20))
    r = np.sqrt((d**2).sum(0))
    for line in range(3):
        a, b = (axis for axis in range(3) if axis != line)
        delta = np.hypot(d[a], d[b])
        primitives = np.stack([1 / r, delta * d[line] / r**3, delta**2 / r**3])
        e = np.stack([np.ones(20), d[a] / delta, d[b] / delta])
        got = np.einsum("pi,pjk,ji,ki->i", primitives,
                        line_combination(kernel, line, (a, b)), e, e)
        np.testing.assert_allclose(got, kernel(d, r * r), rtol=1e-12, atol=1e-13)


def test_refusals():
    """Terms of two degrees, and a term without line moments, are refused."""
    with pytest.raises(ValueError, match="one degree"):
        power(1) + power(-1)
    with pytest.raises(NotImplementedError, match="no line moments"):
        line_combination(power(-1).diff(0), 0, (1, 2))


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


@needs_compiler
@pytest.mark.parametrize("name", MEMBERS)
def test_face_methods_agree(name):
    """Gauss in either in-face axis, and the recurrences, on the same faces."""
    rng = np.random.default_rng(5)
    h = rng.uniform(0.2, 0.5, 70)
    e0, e1 = rng.uniform(-1.1, 1.1, (2, 70))
    kernel, n = family_member(name), 4
    for normal in range(3):
        faces = [_gauss_faces(kernel, normal, axis, h, e0, e1, n, 220)
                 for axis in (0, 1)]
        faces.append(_recurrence_faces(kernel, normal, h, e0, e1, n))
        scale = np.abs(faces[0]).max()
        assert np.abs(faces[1] - faces[0]).max() < 1e-12 * scale
        assert np.abs(faces[2] - faces[0]).max() < 1e-12 * scale


def _references(name: str, q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    file, column = {
        "Laplace": ("identity_laplace3d_references.csv", "value"),
        "Biharmonic": ("identity_biharmonic3d_references.csv", "value"),
    }.get(name, ("identity_biharmonic3d_second_derivative_references.csv",
                 "d" + name[-2:]))
    with open(REFERENCE_DIR / file) as fh:
        records = [rec for rec in csv.DictReader(
            line for line in fh if not line.startswith("#"))
            if int(rec["q_order"]) == q and int(rec["case_index"]) >= 0]
    points = _case_targets(q)[:, [int(rec["case_index"]) for rec in records],
                              [int(rec["target_index"]) for rec in records]]
    return (points.T, np.array([int(rec["mode_index"]) for rec in records]),
            np.array([float(rec[column]) for rec in records]))


def _case_targets(q: int) -> np.ndarray:
    from volumential.tables.table import NearFieldInteractionTable

    return NearFieldInteractionTable(
        quad_order=q, dim=3, sumpy_kernel=_sumpy_kernel_for(3, "Laplace"),
        derive_kernel_func=False, source_box_extent=1.0,
        progress_bar=False)._get_case_target_points()


@needs_compiler
@pytest.mark.parametrize("q", [3, 8, 16])
@pytest.mark.parametrize("name", ["Laplace", "Biharmonic", "Biharmonic-Dxx",
                                  "Biharmonic-Dyz"])
def test_rows_match_references(name, q):
    """Table entries against the references, relative to the largest one."""
    points, modes, want = _references(name, q)
    kernel = family_member(name)
    rows = family_rows(kernel, AxisAlignedBox(1.0).to_reference(points), q)
    got = 0.5 ** (3 + kernel.degree) * rows[np.arange(modes.size), modes]
    assert np.abs(got - want).max() < 5e-13 * np.abs(want).max()


@needs_compiler
@pytest.mark.parametrize("name", MEMBERS)
def test_rows_on_the_boundary(name):
    """Targets on faces, edges and corners, and their lines outside the box."""
    levels = (-3.0, -1.0, 0.0, 1.0)
    targets = np.array([t for t in itertools.product(levels, repeat=3)
                        if max(map(abs, t)) >= 1.0])
    want = identity_cardinal_rows(0.5 * (targets + 1.0), 4, kernel_type=name)
    kernel = family_member(name)
    got = 0.5 ** (3 + kernel.degree) * family_rows(kernel, targets, 4)
    assert np.abs(got - want).max() < 1e-12 * np.abs(want).max()


@needs_compiler
@pytest.mark.parametrize("name", MEMBERS)
@pytest.mark.parametrize("q", [1, 2, 3])
def test_tables_match_the_builder(name, q):
    """Every stored entry against the hand-written builder's."""
    want, _ = build_identity_table(3, name, q, root_extent=0.7)
    got, _ = build_family_table(family_member(name), _sumpy_kernel_for(3, name), q,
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


# }}}
