# SPDX-License-Identifier: MIT
"""Near-field tables of stresses and of first derivatives by recipe.

The stresses of Stokes flow and elasticity, the first derivatives of the
Stokeslet and of the Kelvin displacement, and the second and third derivatives
of the biharmonic kernel.  The recipes combine tables of the biharmonic's third
derivatives and of the Laplace gradient (:mod:`volumential.tables.recipes`).
They are checked symbolically against the kernels' expressions, entry by entry
against Duffy quadrature and against high-precision reference integrals that
use neither base (``reference_data/generate_stress_references.py``), and in
solves with known solutions.
"""

from __future__ import annotations

import csv
import functools
import itertools
import logging
import math
import pathlib
import warnings
from dataclasses import dataclass

import numpy as np
import pytest

import sumpy.kernel as sk

from volumential.kernels.free_space import (
    _kelvin_stress_component,
    displacement_component_constants,
    kelvin_displacement,
    kelvin_stress,
    kelvin_stress_constants,
    stokes_stress,
    stokes_velocity,
)
from volumential.tables.cache import NearFieldInteractionTableManager, TableRequest
from volumential.tables.identity import build_identity_table, max_identity_order
from volumential.tables.recipes import (
    _sumpy_component_class,
    _sumpy_stress_constants,
    assemble_recipe_table,
    build_recipe_table,
    find_recipe,
    kernel_arguments_from_options,
    ordered_tensor_component,
    recipe_argument_names,
)
from volumential.tables.table import DuffyBuildConfig, sumpy_kernel_to_lambda


FULL = pytest.mark.full_accuracy
REFERENCE_DIR = pathlib.Path(__file__).parent / "reference_data"

#: Accuracy bar against the references, relative to the largest magnitude of
#: the kernel's reference integrals at the order; the 3D bar is that of the
#: gradient tables the recipes take.
REFERENCE_BAR = {2: 2e-13, 3: 5e-12}

Stokeslet = _sumpy_component_class("Stokeslet")
Elasticity = _sumpy_component_class("Elasticity")
Stresslet = _sumpy_component_class("Stresslet")
ElasticityStress = _sumpy_component_class("ElasticityStress")
Target, Source = sk.AxisTargetDerivative, sk.AxisSourceDerivative

COMPONENTS = [(dim, axes) for dim in (2, 3)
              for axes in itertools.product(range(dim), repeat=3)]


# {{{ helpers


def _manager(path, **kwargs):
    return NearFieldInteractionTableManager(
        str(path), **{"root_extent": 1.0, "progress_bar": False, **kwargs})


def _lame(mu, nu):
    return {"mu": mu, "lame_lambda": 2.0 * mu * nu / (1.0 - 2.0 * nu)}


def _displacement(dim, i, j, mu, nu=None):
    """The kernel with its constants built in; Stokeslet if *nu* is None."""
    if nu is None:
        return stokes_velocity(dim, i, j, mu=mu)
    return kelvin_displacement(dim, i, j, **_lame(mu, nu))


def _biharmonic(dim, *axes, wrappers=None):
    kernel = sk.BiharmonicKernel(dim)
    for axis, wrapper in reversed(list(zip(
            axes, wrappers or [Target] * len(axes), strict=True))):
        kernel = wrapper(axis, kernel)
    return kernel


def _base_kernel(dim, name):
    family, _, suffix = name.partition("-D")
    kernel = (sk.LaplaceKernel if family == "Laplace" else sk.BiharmonicKernel)(dim)
    for axis in reversed(suffix):
        kernel = Target("xyz".index(axis), kernel)
    return kernel


def _full(table):
    return table.reconstruct_full_table_from_symmetry()


def _slot(mgr, kernel_type):
    return dict(mgr.datafile.execute(
        "SELECT key, value_text FROM nearfield_cache_kwargs WHERE kernel_type=?",
        (kernel_type,)).fetchall())


def _kernel_types(mgr):
    return {row[0] for row in mgr.datafile.execute(
        "SELECT DISTINCT kernel_type FROM nearfield_cache").fetchall()}


@functools.cache
def _references(dim, q):
    """``(entry ids, {axes: integrals})``.

    ``(k,)`` for ``d_k / r^dim`` and ``(i, j, k)`` for ``d_i d_j d_k / r^(dim +
    2)``, ``d`` the target minus the source.
    """
    with open(REFERENCE_DIR / f"stress{dim}d_references.csv") as fh:
        rows = [rec for rec in csv.DictReader(ln for ln in fh if ln[0] != "#")
                if int(rec["q_order"]) == q and int(rec["case_index"]) >= 0]
    functions = [(k,) for k in range(dim)]
    functions += itertools.combinations_with_replacement(range(dim), 3)
    return (np.array([int(rec["entry_id"]) for rec in rows]),
            {axes: np.array([float(rec["".join("xyz"[a] for a in axes)])
                             for rec in rows]) for axes in functions})


def _combination(functions, dim, axes, cubic, ij, others):
    """``cubic d_i d_j d_k / r^(dim+2) + (ij delta_ij d_k + ...) / r^dim``."""
    i, j, k = axes
    return (cubic * functions[tuple(sorted(axes))]
            + ij * (i == j) * functions[k,]
            + others * ((i == k) * functions[j,] + (j == k) * functions[i,]))


def _stress_values(functions, dim, axes, nu, sign=1, cubic=None):
    factor = sign / (4.0 * (dim - 1) * math.pi * (1.0 - nu))
    linear = 1.0 - 2.0 * nu
    return factor * _combination(
        functions, dim, axes, dim if cubic is None else cubic, -linear, linear)


def _displacement_derivative_values(functions, dim, axes, mu, nu):
    # of -(delta_ij (3 - 4 nu) g + d_i d_j / r^dim) / (8 (dim - 1) pi (1 - nu) mu)
    # with g = 1/r or -log r
    factor = -1.0 / (8.0 * (dim - 1) * math.pi * (1.0 - nu) * mu)
    return factor * _combination(
        functions, dim, axes, -dim, -(3.0 - 4.0 * nu), 1.0)


# }}}


# {{{ the recipes


@functools.cache
def _identity_base(dim, name, q):
    return build_identity_table(dim, name, q)[0]


@pytest.fixture(scope="module", autouse=True)
def _clear_module_caches():
    yield
    _identity_base.cache_clear()
    _base_expression.cache_clear()
    _symbols.cache_clear()


@functools.cache
def _symbols(dim):
    import sympy as sp

    names = {f"d{a}": sp.Symbol(f"d{a}", real=True) for a in range(dim)}
    names |= {"mu": sp.Symbol("mu", positive=True), "nu": sp.Symbol("nu", real=True)}
    return names


@functools.cache
def _base_expression(dim, name):
    return _expression(_base_kernel(dim, name), _symbols(dim))


def _expression(knl, names):
    """*knl* as a sympy expression, wrappers included."""
    import sympy as sp

    from pymbolic.primitives import ExpressionNode
    from sumpy.symbolic import PymbolicToSympyMapper, make_sym_vector

    if isinstance(knl, (Target, Source)):
        # d is the target minus the source
        sign = 1 if isinstance(knl, Target) else -1
        return sign * sp.diff(
            _expression(knl.inner_kernel, names), names[f"d{knl.axis}"])
    # symengine or sympy, whichever sumpy uses
    body = sp.sympify(knl.get_expression(make_sym_vector("d", knl.dim)))
    const = knl.get_global_scaling_const()
    if isinstance(const, ExpressionNode):
        const = PymbolicToSympyMapper()(const)
    full = body * sp.sympify(const)
    return full.xreplace({
        s: names[s.name.removeprefix("_spatial_constant_")]
        for s in full.free_symbols})


def _symbolic_kelvin_stress(dim, axes):
    """:func:`kelvin_stress` with Poisson's ratio as a symbol."""
    from pymbolic import var

    nu = var("nu")
    return _kelvin_stress_component(
        axes, dim, 1 - 2 * nu, 1 / ((4 if dim == 2 else 8) * var("pi") * (1 - nu)))


@pytest.mark.parametrize("family", [
    "stresslet", "kelvin-stress", "sumpy-kelvin-stress",
    "stokeslet-derivative", "kelvin-derivative"])
@pytest.mark.parametrize(("dim", "axes"), COMPONENTS)
def test_the_recipe_is_the_kernels_expression(family, dim, axes):
    import sympy as sp

    names = _symbols(dim)
    mu, nu = names["mu"], names["nu"]
    i, j, k = axes
    a = 1 / (2 * (1 - nu))
    third = "Biharmonic-D" + "".join("xyz"[c] for c in sorted(axes))
    coefficients = {}

    def add(name, value):
        coefficients[name] = coefficients.get(name, 0) + value

    if family.endswith("derivative"):
        stokeslet = family.startswith("stokeslet")
        a = 1 if stokeslet else a
        knl = Target(k, (Stokeslet if stokeslet else Elasticity)(dim, i, j))
        add(third, -a / mu)
        add(f"Laplace-D{'xyz'[k]}", -(i == j) / mu)
    else:
        sign = 1
        if family == "stresslet":
            knl, cube, mixed, pressure = Stresslet(dim, *axes), 1, 1, 1
        elif family == "kelvin-stress":
            knl = _symbolic_kelvin_stress(dim, axes)
            cube, mixed, pressure = a, 1, 2 * a * nu
        else:
            if ElasticityStress is None:
                pytest.skip("this sumpy has no elastic stress")
            knl = ElasticityStress(dim, *axes)
            sign, cubic = _sumpy_stress_constants(ElasticityStress, dim, axes)
            cube = a * sp.Rational(cubic, dim)
            mixed, pressure = cube + a * (1 - 2 * nu), cube - a * (1 - 2 * nu)
        add(third, -2 * sign * cube)
        for one, two, axis, weight in ((i, j, k, pressure), (i, k, j, mixed),
                                       (j, k, i, mixed)):
            add(f"Laplace-D{'xyz'[axis]}", -sign * (one == two) * weight)
    coefficients = {name: c for name, c in coefficients.items()
                    if sp.simplify(c) != 0}
    difference = _expression(knl, names) - sum(
        c * _base_expression(dim, name)
        for name, c in coefficients.items())
    assert sp.simplify(sp.together(difference)) == 0

    # and these are the coefficients the recipe has
    for mu_value, nu_value in (
            (1.0, 0.25), (1.7, 0.3), (0.01, -0.6), (300.0, 0.49999)):
        given = {"mu": mu_value, "nu": nu_value}
        if family == "kelvin-stress":
            # its constants are built in
            knl = kelvin_stress(dim, *axes, **_lame(mu_value, nu_value))
            given["nu"] = (1.0 - kelvin_stress_constants(knl)[0]) / 2.0
            assert abs(given["nu"] - nu_value) < 1e-15
        recipe = find_recipe(knl, kernel_arguments=given)
        assert {t.base for t in recipe.terms} == set(coefficients)
        assert len(recipe.terms) == len(coefficients) <= 2
        assert recipe.terms[0].base == third
        for term in recipe.terms:
            want = sp.sympify(coefficients[term.base]).subs({
                mu: sp.Rational(mu_value), nu: sp.Rational(given["nu"])}).evalf(30)
            # t - a (1 - 2 nu) of sumpy's 2D stress may round
            assert abs(term.coefficient - want) <= 1e-15 * max(1, abs(want))
        parameters = dict(recipe.parameters)
        if family == "stresslet":
            assert parameters == {}
        elif family.endswith("kelvin-stress"):
            assert parameters == {"nu": given["nu"]}
        else:
            names_given = ("mu",) if family.startswith("stokeslet") else ("mu", "nu")
            assert parameters == {name: given[name] for name in names_given}


def _some_kernels(dim, axes):
    i, j, k = axes
    yield stokes_stress(dim, *axes)
    for nu in (0.0, 0.3, 0.49999, -0.9):
        yield kelvin_stress(dim, *axes, **_lame(1.3, nu))
        yield Target(k, _displacement(dim, i, j, 1.3, nu))
    yield Target(k, _displacement(dim, i, j, 1.3))
    yield Source(k, _displacement(dim, i, j, 1.3))


@pytest.mark.parametrize(("dim", "axes"), COMPONENTS)
def test_the_terms_do_not_cancel_much(dim, axes):
    # The kernels vanish on some directions, so the terms are compared with the
    # kernel's largest value on the sphere, not with its value there.
    rng = np.random.default_rng(3)
    x = rng.standard_normal((dim, 4000))
    x /= np.sqrt(np.sum(x * x, axis=0))
    for knl in _some_kernels(dim, axes):
        terms = [
            t.coefficient * sumpy_kernel_to_lambda(_base_kernel(dim, t.base))(*x)
            for t in find_recipe(knl).terms]
        want = sumpy_kernel_to_lambda(knl)(*x)
        np.testing.assert_allclose(
            sum(terms), want, rtol=0, atol=1e-13 * np.max(np.abs(want)))
        assert np.max(sum(map(np.abs, terms))) < 4.0 * np.max(np.abs(want)), knl


def test_the_fixed_and_the_sumpy_kernels_have_the_same_recipe():
    for dim, axes in COMPONENTS:
        i, j, k = axes
        fixed = find_recipe(stokes_stress(dim, *axes))
        assert fixed == find_recipe(Stresslet(dim, *axes))
        # the viscosity is an argument the stresslet does not depend on
        assert fixed == find_recipe(
            Stresslet(dim, *axes), kernel_arguments={"mu": 3.0})
        for mu, nu in ((1.7, None), (0.4, 0.3), (2.0, -0.5)):
            inner = _displacement(dim, i, j, mu, nu)
            constants = displacement_component_constants(inner)
            arguments = dict(zip(("mu", "nu"), constants, strict=False))
            cls = Stokeslet if nu is None else Elasticity
            for wrapper, which in ((Target, "target"), (Source, "source")):
                a = find_recipe(wrapper(k, inner))
                b = find_recipe(wrapper(k, cls(dim, i, j)),
                                kernel_arguments=arguments)
                assert a == b
                assert a.name == ("stokeslet" if nu is None else
                                  "kelvin-displacement") + f"-{which}-derivative"
                assert recipe_argument_names(wrapper(k, inner)) == ()
                assert recipe_argument_names(
                    wrapper(k, cls(dim, i, j))) == tuple(arguments)
            # the source derivative is minus the target derivative
            source, target = (find_recipe(w(k, inner)) for w in (Source, Target))
            assert [t.base for t in source.terms] == [t.base for t in target.terms]
            assert [-t.coefficient for t in source.terms] == [
                t.coefficient for t in target.terms]
        for nu in (0.0, 0.3, -0.7):
            fixed = kelvin_stress(dim, *axes, **_lame(1.1, nu))
            # no dependence on the shear modulus
            assert find_recipe(fixed) == find_recipe(
                kelvin_stress(dim, *axes, **_lame(4.4, nu)))
            assert recipe_argument_names(fixed) == ()


def test_the_incompressible_limit_is_the_stresslet():
    for dim, axes in COMPONENTS:
        stokes = find_recipe(stokes_stress(dim, *axes))
        kelvin = find_recipe(kelvin_stress(dim, *axes, mu=1.7, lame_lambda=1e13))
        for s, k in zip(stokes.terms, kelvin.terms, strict=True):
            assert s.base == k.base
            assert abs(k.coefficient / s.coefficient - 1) < 1e-12


@dataclass(frozen=True, repr=False)
class _OtherStress(sk.ExpressionKernel):
    """An elastic stress with another sign or cubic term."""

    viscosity_mu_name: str = "mu"
    poisson_ratio_name: str = "nu"

    @property
    def is_complex_valued(self):
        return False


def _other_stress(sign, cubic, linear=1):
    from pymbolic import var
    from pymbolic.primitives import make_sym_vector
    from sumpy.symbolic import SpatialConstant, pymbolic_real_norm_2

    def make(dim, i, j, k):
        d, nu = make_sym_vector("d", dim), SpatialConstant("nu")
        r = pymbolic_real_norm_2(d)
        body = linear * (1 - 2 * nu) * (
            int(j == k) * d[i] + int(i == k) * d[j] - int(i == j) * d[k]) / r**dim
        body = body + cubic * d[i] * d[j] * d[k] / r**(dim + 2)
        return _OtherStress(
            dim, body, sign / (4 * (dim - 1) * var("pi") * (1 - nu)))

    return make


def test_the_constants_of_the_elastic_stress_are_read_off_the_kernel():
    for dim, axes in (
            (2, (0, 1, 1)), (2, (0, 0, 0)), (3, (0, 0, 1)), (3, (0, 1, 2))):
        for sign, cubic in {(1, dim), (-1, dim), (1, 3), (-1, 3)}:
            assert _sumpy_stress_constants(
                _other_stress(sign, cubic), dim, axes) == (sign, cubic)
        assert _sumpy_stress_constants(_other_stress(1, 5), dim, axes) is None
        assert _sumpy_stress_constants(_other_stress(2, dim), dim, axes) is None
    assert _sumpy_stress_constants(
        _other_stress(1, 2, linear=-1), 2, (0, 0, 1)) is None


@pytest.mark.parametrize(("name", "cls"), [
    ("Stresslet", Stresslet), ("ElasticityStress", ElasticityStress)])
def test_kernels_are_known_by_what_sumpy_offers(monkeypatch, name, cls):
    if cls is None:
        pytest.skip("this sumpy does not have the kernel")
    # a sumpy from before the class was renamed
    monkeypatch.delattr(sk, f"{name}ComponentKernel", raising=False)
    monkeypatch.setitem(vars(sk), f"{name}Kernel", cls)
    assert find_recipe(cls(3, 0, 1, 1), kernel_arguments={"nu": 0.3})
    # and one without it
    monkeypatch.delitem(vars(sk), f"{name}Kernel")
    assert find_recipe(cls(3, 0, 1, 1), kernel_arguments={"nu": 0.3}) is None


def test_near_misses_have_no_recipe():
    class Mine(Stresslet):
        pass

    stress = kelvin_stress(3, 0, 1, 1, mu=1.0, lame_lambda=0.5)
    factor, scale = kelvin_stress_constants(stress)
    laplace = sk.LaplaceKernel(3)
    given = {"mu": 1.0, "nu": 0.3}
    for knl in (
            Mine(3, 0, 1, 2),
            Target(0, stokes_stress(3, 0, 1, 2)), Source(1, stress),
            Target(0, Target(1, Stokeslet(3, 0, 1))),
            Target(0, Source(1, stokes_velocity(3, 0, 1))),
            Target(0, Target(1, laplace)), Source(0, Target(1, laplace)),
            _biharmonic(3, 0, 1, 1, 2),
            Target(0, sk.HelmholtzKernel(3)),
            # constants that belong to no Poisson's ratio
            _kelvin_stress_component((0, 1, 1), 3, factor, 1.01 * scale),
            _kelvin_stress_component((0, 1, 1), 3, 0.9 * factor, scale)):
        assert find_recipe(knl, kernel_arguments=given) is None, knl
        assert ordered_tensor_component(knl) is knl
        assert recipe_argument_names(knl) == ()
    for knl in (Target(0, Elasticity(3, 0, 1)), Target(0, Stokeslet(3, 0, 1))):
        for bad in ({}, {"nu": 0.3}, {"mu": 0.0, "nu": 0.3},
                    {"mu": math.nan, "nu": 0.3}, {"mu": 1e-320, "nu": 0.3}):
            assert find_recipe(knl, kernel_arguments=bad) is None
    if ElasticityStress is not None:
        for bad in ({}, {"mu": 1.0}, {"nu": 1.0}, {"nu": math.nan}):
            assert find_recipe(
                ElasticityStress(3, 0, 1, 1), kernel_arguments=bad) is None
    for knl in (stress, Stresslet(3, 0, 1, 1), _biharmonic(3, 0, 1)):
        assert find_recipe(knl, source_direction=(1.0, 0.0, 0.0)) is None


@pytest.mark.parametrize("dim", [2, 3])
def test_biharmonic_derivatives_along_axes(dim):
    for n in (2, 3):
        for axes in itertools.product(range(dim), repeat=n):
            name = "Biharmonic-D" + "".join("xyz"[a] for a in sorted(axes))
            for wrappers in itertools.product((Target, Source), repeat=n):
                knl = _biharmonic(dim, *axes, wrappers=wrappers)
                (term,) = find_recipe(knl).terms
                sign = (-1.0) ** wrappers.count(Source)
                assert (term.base, term.coefficient) == (name, sign)
                ordered = ordered_tensor_component(knl)
                if wrappers.count(Source):
                    assert ordered is knl
                else:
                    assert ordered == _biharmonic(dim, *sorted(axes))


def test_material_constants_of_a_derivative_are_read_from_every_spelling():
    want = {"shear": 1.5, "ratio": 0.25}
    knls = [Target(1, Elasticity(2, 0, 1, "shear", "ratio"))]
    if ElasticityStress is not None:
        knls.append(ElasticityStress(2, 0, 1, 1, "shear", "ratio"))
    for knl in knls:
        assert recipe_argument_names(knl) == ("shear", "ratio")
        for options in (want, {"kernel_extra_kwargs": want},
                        {"shear": 1.5, "kernel_extra_kwargs": {"ratio": 0.25}}):
            assert kernel_arguments_from_options(knl, options) == want
        assert kernel_arguments_from_options(
            knl, {**want, "kernel_extra_kwargs": {"ratio": 0.3}}) == {"shear": 1.5}


# }}}


# {{{ the tables


DUFFY_KERNELS = [
    *((Stresslet(2, *axes), {"mu": 1.7}) for axes in ((0, 0, 0), (1, 0, 1))),
    *((kelvin_stress(2, *axes, **_lame(1.7, 0.3)), {})
      for axes in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1))),
    (Target(1, Stokeslet(2, 0, 0)), {"mu": 1.7}),
    (Source(0, Stokeslet(2, 0, 1)), {"mu": 1.7}),
    (Target(0, Elasticity(2, 1, 1)), {"mu": 1.7, "nu": 0.3}),
    (Source(1, Elasticity(2, 1, 1)), {"mu": 1.7, "nu": 0.3}),
    (_biharmonic(2, 1, 0), {}),
    (_biharmonic(2, 0, 1, 0, wrappers=(Target, Source, Target)), {}),
    (Stresslet(3, 0, 1, 2), {"mu": 1.7}),
    (Stresslet(3, 1, 0, 0), {"mu": 1.7}),
    (kelvin_stress(3, 0, 0, 2, **_lame(1.7, 0.3)), {}),
    (Target(0, Elasticity(3, 1, 1)), {"mu": 1.7, "nu": 0.3}),
    (Source(2, Stokeslet(3, 0, 1)), {"mu": 1.7}),
]
if ElasticityStress is not None:
    DUFFY_KERNELS += [
        (ElasticityStress(2, 0, 0, 1), {"mu": 1.7, "nu": 0.3}),
        (ElasticityStress(2, 0, 0, 0), {"mu": 1.7, "nu": 0.3}),
        (ElasticityStress(3, 0, 1, 0), {"mu": 1.7, "nu": 0.3})]


_DUFFY_FULL_INDICES = {5, 13, 18}


@pytest.mark.parametrize(
    "which",
    [
        pytest.param(i, marks=FULL) if i in _DUFFY_FULL_INDICES else i
        for i in range(len(DUFFY_KERNELS))
    ],
)
def test_the_tables_agree_with_duffy(fp64_queue, tmp_path, which):
    knl, arguments = DUFFY_KERNELS[which]
    dim, level = knl.dim, 1
    q = 2 if dim == 2 else 1
    queue = fp64_queue
    request = {"sumpy_knl": knl, "kernel_extra_kwargs": arguments,
               "source_box_level": level}
    config = DuffyBuildConfig(regular_quad_order=40, radial_quad_order=121)
    with _manager(tmp_path / "duffy.sqlite") as mgr:
        duffy, _ = mgr.get_table(
            dim, "kernel", q, queue=queue, build_config=config, **request)
        assert duffy.build_method == "DuffyRadial"
    with _manager(tmp_path / "auto.sqlite") as mgr:
        table, _ = mgr.get_table(dim, "kernel", q, **request)
        assert table.provenance_method == "recipe"
    np.testing.assert_array_equal(
        table.get_reduced_table_data()[0], duffy.get_reduced_table_data()[0])
    # every entry, through each table's own symmetry maps
    got, want = _full(table), _full(duffy)
    scale = np.max(np.abs(want))
    assert np.max(np.abs(got - want)) < 1e-10 * scale
    np.testing.assert_array_equal(table.mode_normalizers, duffy.mode_normalizers)
    assert table.kernel_type == duffy.kernel_type
    assert table.source_box_extent == duffy.source_box_extent
    point = np.array([0.31, -0.7, 0.45][:dim])
    np.testing.assert_allclose(
        table.kernel_func(*point), duffy.kernel_func(*point), rtol=1e-15)


@pytest.mark.parametrize(("dim", "q"), [
    (2, 3), (2, 5), (2, 8), (3, 3), (3, 5),
    pytest.param(2, 12, marks=FULL), pytest.param(2, 16, marks=FULL),
    pytest.param(3, 8, marks=FULL)])
def test_tables_match_high_precision_references(dim, q):
    kernels = []
    for d, axes in COMPONENTS:
        if d != dim or (dim == 3 and axes[0] > axes[1]):
            continue
        i, j, k = axes
        functions = _references(dim, q)[1]
        for nu in (0.3, 0.0, 0.499999, -0.9):
            knl = kelvin_stress(dim, *axes, **_lame(1.7, nu))
            exact = (1.0 - kelvin_stress_constants(knl)[0]) / 2.0
            kernels.append((knl, _stress_values(functions, dim, axes, exact)))
        kernels.append((stokes_stress(dim, *axes),
                        _stress_values(functions, dim, axes, 0.5)))
        for mu, nu in ((1.7, None), (0.01, 0.3)):
            inner = _displacement(dim, i, j, mu, nu)
            constants = (*displacement_component_constants(inner), 0.5)[:2]
            want = _displacement_derivative_values(functions, dim, axes, *constants)
            kernels += [(Target(k, inner), want), (Source(k, inner), -want)]
    recipes = [find_recipe(knl) for knl, _ in kernels]
    bases = {name: _identity_base(dim, name, q)
             for name in {name for r in recipes for name in r.base_tables}}
    ids = _references(dim, q)[0]
    for (knl, want), recipe in zip(kernels, recipes, strict=True):
        table, _ = assemble_recipe_table(recipe, knl, q, bases)
        got = np.array([table.get_entry_data(int(e)) for e in ids])
        worst = np.max(np.abs(got - want)) / np.max(np.abs(want))
        assert worst < REFERENCE_BAR[dim], (str(knl), recipe.expression)


@pytest.mark.parametrize(("dim", "q"), [(2, 4), (3, 3)])
def test_the_stress_of_the_displacement_table(dim, q):
    # sigma_ij = lambda delta_ij d_l u_l + mu (d_j u_i + d_i u_j), entry by entry
    # from the tables of the displacement's derivatives
    mu, nu = 1.7, 0.3
    lame = _lame(mu, nu)

    @functools.cache
    def table(knl):
        recipe = find_recipe(knl)
        bases = {name: _identity_base(dim, name, q) for name in recipe.base_tables}
        return _full(assemble_recipe_table(recipe, knl, q, bases)[0])

    def slope(i, k, axis):
        return table(Target(axis, kelvin_displacement(dim, i, k, **lame)))

    for d, axes in COMPONENTS:
        if d != dim or axes[0] > axes[1]:
            continue
        i, j, k = axes
        want = mu * (slope(i, k, j) + slope(j, k, i))
        if i == j:
            want = want + lame["lame_lambda"] * sum(
                slope(a, k, a) for a in range(dim))
        got = table(kelvin_stress(dim, *axes, **lame))
        np.testing.assert_allclose(
            got, want, rtol=0, atol=1e-12 * np.max(np.abs(got)))


@pytest.mark.parametrize("dim", [3, 2])
def test_a_table_scales_by_the_length(dim):
    # homogeneous in both dimensions; no kernel here has a log term
    q, level, root = 3, 2, 3.0
    for knl in (stokes_stress(dim, 0, 0, 1),
                kelvin_stress(dim, 0, 1, 1, **_lame(1.0, 0.3)),
                Target(0, stokes_velocity(dim, 1, 1, mu=1.7))):
        table, _ = build_recipe_table(knl, q)
        scaled, _ = build_recipe_table(
            knl, q, source_box_level=level, root_extent=root)
        want = root * 0.5**level * table.get_reduced_table_data()[1]
        got = scaled.get_reduced_table_data()[1]
        np.testing.assert_allclose(
            got, want, rtol=0, atol=1e-13 * np.max(np.abs(got)))


def test_components_that_are_the_same_function_have_one_table():
    lame = _lame(2.0, 0.3)
    pairs = [
        (stokes_stress(3, 2, 0, 1), stokes_stress(3, 0, 1, 2)),
        (Stresslet(2, 1, 0, 0, "m"), Stresslet(2, 0, 0, 1, "m")),
        (kelvin_stress(3, 2, 0, 0, **lame), kelvin_stress(3, 0, 2, 0, **lame)),
        (Target(2, stokes_velocity(3, 1, 0)), Target(2, stokes_velocity(3, 0, 1))),
        (Source(1, Elasticity(2, 1, 0)), Source(1, Elasticity(2, 0, 1))),
        (_biharmonic(3, 2, 0, 1), _biharmonic(3, 0, 1, 2)),
    ]
    if ElasticityStress is not None:
        pairs.append((ElasticityStress(2, 1, 0, 0, "m", "n"),
                      ElasticityStress(2, 0, 1, 0, "m", "n")))
    given = {"mu": 1.7, "nu": 0.3, "m": 1.7, "n": 0.3}
    for knl, want in pairs:
        ordered = ordered_tensor_component(knl)
        assert ordered == want
        assert repr(ordered) == repr(want)
        assert ordered_tensor_component(ordered) is ordered or knl.dim == 3
        a, b = (build_recipe_table(x, 2, kernel_arguments=given)[0]
                for x in (knl, ordered))
        np.testing.assert_array_equal(_full(a), _full(b))
    # the elastic stress is not symmetric in the force's axis
    mixed = kelvin_stress(3, 0, 1, 0, **lame)
    assert ordered_tensor_component(mixed) is mixed
    assert find_recipe(mixed) != find_recipe(kelvin_stress(3, 0, 0, 1, **lame))


@pytest.mark.parametrize(("dim", "axes"), [(2, (0, 0, 1)), (3, (0, 0, 0))])
def test_bases_are_held_one_at_a_time(dim, axes):
    import weakref

    q = 3
    knl = kelvin_stress(dim, *axes, **_lame(1.7, 0.3))
    recipe = find_recipe(knl)
    assert len(recipe.base_tables) == 2
    bases = {name: build_identity_table(dim, name, q)[0]
             for name in recipe.base_tables}
    want, provenance = assemble_recipe_table(recipe, knl, q, bases)
    alive = []

    def take(name):
        assert not any(ref() is not None for ref in alive), "a base is kept"
        table = build_identity_table(dim, name, q)[0]
        alive.append(weakref.ref(table))
        return table

    got, provenance_got = assemble_recipe_table(recipe, knl, q, take)
    assert len(alive) == 2
    assert got.get_reduced_table_data()[1].tobytes() == (
        want.get_reduced_table_data()[1].tobytes())
    assert provenance_got == provenance


# }}}


# {{{ requests


@pytest.mark.parametrize(("dim", "name", "q", "knl", "options", "routed"), [
    (2, "stresslet-2d", 24, Stresslet(2, 0, 0, 1), {}, True),
    (2, "above-the-limit-2d", 25, Stresslet(2, 0, 0, 1), {}, False),
    (3, "stresslet", 14, Stresslet(3, 0, 0, 1), {}, True),
    # one base: no Laplace gradient, whose tables stop at order 14
    (3, "stresslet-xyz", 24, Stresslet(3, 2, 1, 0), {}, True),
    (3, "above-the-limit-3d-xyz", 25, Stresslet(3, 2, 1, 0), {}, False),
    (3, "above-the-gradients-limit", 15, Stresslet(3, 0, 0, 1), {}, False),
    (3, "unused-viscosity", 3, Stresslet(3, 0, 0, 1), {"mu": 2.0}, True),
    (3, "kelvin-stress", 14, kelvin_stress(3, 0, 1, 0), {}, True),
    (3, "derivative", 3, Target(0, Stokeslet(3, 0, 1)),
     {"kernel_extra_kwargs": {"mu": 2.0}}, True),
    (3, "source-derivative", 3, Source(0, Elasticity(3, 0, 1)),
     {"mu": 2.0, "nu": 0.3}, True),
    (3, "no-viscosity", 3, Target(0, Stokeslet(3, 0, 1)), {}, False),
    (3, "no-poisson-ratio", 3, Target(0, Elasticity(3, 0, 1)), {"mu": 2.0}, False),
    (3, "complex-viscosity", 3, Target(0, Stokeslet(3, 0, 1)),
     {"mu": 2.0 + 1.0j}, False),
    (3, "constants-given-twice", 3, Target(0, stokes_velocity(3, 0, 1)),
     {"mu": 2.0}, False),
    (3, "another-argument", 3, Stresslet(3, 0, 0, 1), {"k": 2.0}, False),
    (3, "build-config", 3, Stresslet(3, 0, 0, 1),
     {"build_config": DuffyBuildConfig()}, False),
    (3, "float32", 3, kelvin_stress(3, 0, 1, 0), {"dtype": np.float32}, True),
    (3, "hessian", 16, _biharmonic(3, 2, 0), {}, True),
    (2, "third-derivative", 16, _biharmonic(2, 1, 0, 0), {}, True),
    (3, "fourth-derivative", 3, _biharmonic(3, 0, 0, 1, 1), {}, False),
])
def test_routing(tmp_path, dim, name, q, knl, options, routed):
    kwargs = {"sumpy_knl": knl, **options}
    with _manager(tmp_path / "nft.sqlite") as mgr:
        req = TableRequest.from_args(dim, "mine", q)
        assert (mgr._recipe_for_request(req, "auto", kwargs) is not None) is routed
        assert mgr._automatic_build_method(req, kwargs) == (
            "recipe" if routed else None)
        for builder in ("duffy", "identity"):
            assert mgr._recipe_for_request(req, builder, kwargs) is None


def test_every_component_is_routed():
    for dim, axes in COMPONENTS:
        assert find_recipe(Stresslet(dim, *axes)) is not None
        if ElasticityStress is not None:
            assert find_recipe(ElasticityStress(dim, *axes),
                               kernel_arguments={"nu": 0.3}) is not None
        for knl in _some_kernels(dim, axes):
            recipe = find_recipe(knl)
            limit = 14 if dim == 3 and len(recipe.terms) == 2 else 24
            assert min(max_identity_order(dim, name)
                       for name in recipe.base_tables) == limit


def test_the_constants_are_part_of_the_record(tmp_path):
    knl = Target(0, Elasticity(2, 0, 0))
    request = {"sumpy_knl": knl}
    with _manager(tmp_path / "nft.sqlite") as mgr:
        table, _ = mgr.get_table(2, "mine", 2, mu=1.7, nu=0.3, **request)
        stored = _slot(mgr, "mine")
        assert float(stored["provenance_parameter_mu"]) == 1.7
        assert float(stored["provenance_parameter_nu"]) == 0.3
        assert stored["provenance_recipe"] == "kelvin-displacement-target-derivative"
        given = {"mu": 1.7, "nu": 0.3}
        for spelling in (given, {"kernel_extra_kwargs": given}):
            loaded, recomputed = mgr.get_table(2, "mine", 2, **request, **spelling)
            assert not recomputed
            np.testing.assert_array_equal(loaded.data, table.data)
        for mu, nu in ((3.4, 0.3), (1.7, 0.2), (1.7, 0.3 + 1e-14)):
            with pytest.raises(KeyError):
                mgr.load_saved_table(2, "mine", 2, mu=mu, nu=nu, **request)
        # nor is the record served for another kernel
        for other in (Source(0, Elasticity(2, 0, 0)), Target(1, Elasticity(2, 0, 0)),
                      Elasticity(2, 0, 0)):
            with pytest.raises((KeyError, AssertionError)):
                mgr.load_saved_table(2, "mine", 2, mu=1.7, nu=0.3, sumpy_knl=other)


def test_a_stress_record_is_served_for_its_own_kernel_only(tmp_path):
    own = kelvin_stress(2, 0, 0, 1, **_lame(1.7, 0.3))
    with _manager(tmp_path / "nft.sqlite") as mgr:
        table, _ = mgr.get_table(2, "mine", 2, sumpy_knl=own)
        assert float(_slot(mgr, "mine")["provenance_parameter_nu"]) == pytest.approx(
            0.3, abs=1e-15)
        loaded, recomputed = mgr.get_table(2, "mine", 2, sumpy_knl=own)
        assert not recomputed
        np.testing.assert_array_equal(loaded.data, table.data)
        others = [kelvin_stress(2, 0, 0, 1, **_lame(1.7, 0.2)),
                  kelvin_stress(2, 0, 1, 0, **_lame(1.7, 0.3)),
                  stokes_stress(2, 0, 0, 1)]
        for other in others:
            with pytest.raises((KeyError, AssertionError)):
                mgr.load_saved_table(2, "mine", 2, sumpy_knl=other)
        for other in others:
            got, recomputed = mgr.get_table(2, "mine", 2, sumpy_knl=other)
            assert recomputed
            want, _ = build_recipe_table(other, 2)
            np.testing.assert_array_equal(_full(got), _full(want))
        # the stresslet's record does not depend on the viscosity
        mgr.get_table(2, "slet", 2, sumpy_knl=Stresslet(2, 0, 0, 1), mu=1.0)
        assert not mgr.get_table(
            2, "slet", 2, sumpy_knl=Stresslet(2, 0, 0, 1), mu=7.0)[1]


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_other_dtypes_are_casts(tmp_path, dtype):
    knl = stokes_stress(2, 0, 1, 1)
    ref, _ = build_recipe_table(knl, 3)
    with _manager(tmp_path / "nft.sqlite") as mgr:
        for expect_build in (True, False):
            table, recomputed = mgr.get_table(
                2, "mine", 3, sumpy_knl=knl, dtype=dtype)
            assert recomputed is expect_build
            got = table.get_reduced_table_data()[1]
            assert got.dtype == np.dtype(dtype)
            np.testing.assert_array_equal(
                got, ref.get_reduced_table_data()[1].astype(dtype))


def test_a_duffy_record_is_replaced_once(fp64_queue, tmp_path, caplog):
    queue = fp64_queue
    request = {"sumpy_knl": Stresslet(2, 0, 0, 0),
               "kernel_extra_kwargs": {"mu": 1.7}}
    config = DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21)
    path = tmp_path / "nft.sqlite"
    with _manager(path) as mgr:
        mgr.get_table(2, "mine", 1, queue=queue, build_config=config, **request)
    # an explicit request keeps the Duffy record
    with _manager(path) as mgr:
        kept, recomputed = mgr.get_table(2, "mine", 1, builder="duffy", **request)
        assert not recomputed
        assert kept.build_method == "DuffyRadial"
    with _manager(path, read_only=True) as mgr:
        with pytest.warns(RuntimeWarning, match="Duffy quadrature"):
            served, _ = mgr.get_table(2, "mine", 1, **request)
        assert served.build_method == "DuffyRadial"
    with _manager(path) as mgr:
        with caplog.at_level(logging.WARNING):
            table, recomputed = mgr.get_table(2, "mine", 1, **request)
        assert recomputed
        assert table.provenance_method == "recipe"
        assert "recipe build" in caplog.text
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert not mgr.get_table(2, "mine", 1, **request)[1]


# }}}


# {{{ solves


def _gaussian_derivatives(points, alpha):
    """``diff(*axes)``, the partial derivatives of ``exp(-alpha r^2)``."""
    def hermite(x, n):
        # d^n exp(-alpha x^2) over the exponential
        p = np.polynomial.Polynomial([1.0])
        for _ in range(n):
            p = p.deriv() - np.polynomial.Polynomial([0.0, 2 * alpha]) * p
        return p(x)

    psi = np.exp(-alpha * sum(x * x for x in points))

    def diff(*axes):
        return psi * functools.reduce(np.multiply, [
            hermite(x, axes.count(a)) for a, x in enumerate(points)])

    return diff


def _elastic_solution(points, alpha, mu, nu):
    """``(f, sigma)``: the force of a displacement ``u`` and its stress.

    ``sigma_ij = sum_k V[K_ijk, f_k]`` for the kernels here, which are minus
    the usual ones, so ``f`` is the divergence of ``sigma``.  With *nu* None the
    flow ``u`` has no divergence and no pressure.
    """
    dim, d = len(points), _gaussian_derivatives(points, alpha)
    axes = range(dim)
    # u = curl of psi e_z, or psi e_x: u_i = sum of c D_a psi
    u = ([[(1.0, (1,))], [(-1.0, (0,))], []][:dim] if nu is None
         else [[(1.0, ())], [], []][:dim])

    def slope(i, *by):
        return sum((c * d(*a, *by) for c, a in u[i]), np.zeros_like(points[0]))

    lame = 0.0 if nu is None else 2 * mu * nu / (1 - 2 * nu)

    def sigma(i, j, *by):
        out = mu * (slope(i, j, *by) + slope(j, i, *by))
        if i == j and lame:
            out = out + lame * sum(slope(a, a, *by) for a in axes)
        return out

    return [sum(sigma(i, j, i) for i in axes) for j in axes], sigma


def _solve(fp64_queue, path, dim, q, nlevels, fmm_order, make_exprs, make_data):
    """``(source, values, exact)`` for the expressions of densities on a box."""
    from arraycontext import flatten

    from pytential import GeometryCollection, bind

    from volumential import VolumePotentialSource, create_array_context

    actx = create_array_context(fp64_queue)
    source = VolumePotentialSource.from_box(
        actx, q_order=q, nlevels=nlevels, dim=dim, bbox=((-1.0, 1.0),) * dim,
        fmm_order=fmm_order, table_cache_path=path)
    places = GeometryCollection({"vol": source}, auto_where=("vol", "vol"))
    nodes = source.density_discr.nodes()
    points = [actx.to_numpy(flatten(x, actx)) for x in nodes]
    densities, exact = make_data(points)
    context = {
        name: type(nodes[0])(actx, (actx.from_numpy(
            np.asarray(v).reshape(nodes[0][0].shape)),))
        for name, v in densities.items()}
    got = bind(places, make_exprs())(actx, **context)
    return source, np.array([actx.to_numpy(flatten(v, actx)) for v in got]), exact


def _build_methods(source):
    return dict(source.table_manager.datafile.execute(
        "SELECT DISTINCT kernel_type, build_method FROM nearfield_cache").fetchall())


@pytest.mark.parametrize(("dim", "nu", "q", "nlevels", "component", "bar"), [
    (2, 0.3, 6, 4, (0, 0), 1e-3), (3, 0.3, 5, 3, (0, 0), 2e-2),
    pytest.param(2, None, 6, 4, (0, 1), 1e-3, marks=FULL),
    pytest.param(3, None, 5, 3, (0, 1), 3e-2, marks=FULL)])
def test_stress_solve(fp64_queue, tmp_path, dim, nu, q, nlevels, component, bar):
    from pytential import sym
    from pytools.obj_array import make_obj_array

    from volumential import V

    mu, alpha = 1.7, 20.0 if dim == 2 else 12.0

    def kernel(k):
        if nu is None:
            return stokes_stress(dim, *component, k)
        return kelvin_stress(dim, *component, k, **_lame(mu, nu))

    def exprs():
        return make_obj_array([sum(
            V(kernel(k), sym.var(f"f{k}")) for k in range(dim))])

    def data(points):
        f, sigma = _elastic_solution(points, alpha, mu, nu)
        return {f"f{k}": f[k] for k in range(dim)}, sigma(*component)

    source, (got,), want = _solve(
        fp64_queue, tmp_path / "nft.sqlite", dim, q, nlevels,
        8 if dim == 2 else 4, exprs, data)
    error = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert error < bar
    assert set(_build_methods(source).values()) == {"ExternalAssembly"}


def test_biharmonic_hessian_solve(fp64_queue, tmp_path):
    from pytential import sym
    from pytools.obj_array import make_obj_array

    from volumential import V

    pairs = [(0, 0), (1, 0)]

    def exprs():
        return make_obj_array([V(_biharmonic(2, *p), sym.var("f")) for p in pairs])

    def data(points):
        d = _gaussian_derivatives(points, 20.0)
        f = d(0, 0, 0, 0) + 2 * d(0, 0, 1, 1) + d(1, 1, 1, 1)
        return {"f": f}, np.array([d(*p) for p in pairs])

    source, got, want = _solve(
        fp64_queue, tmp_path / "nft.sqlite", 2, 6, 4, 10, exprs, data)
    error = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
    assert np.max(error) < 1e-3
    assert set(_build_methods(source).values()) == {"ExternalAssembly"}


def test_a_source_shares_the_table_of_equal_components(
        fp64_queue, tmp_path, monkeypatch):
    from volumential import VolumePotentialSource, create_array_context
    from volumential.source import _generic_table_cache_name

    def make_source(name):
        return VolumePotentialSource.from_box(
            create_array_context(fp64_queue), q_order=2, nlevels=2, dim=2,
            table_cache_path=tmp_path / f"{name}.sqlite")

    first, second = stokes_stress(2, 0, 0, 1), stokes_stress(2, 1, 0, 0)
    n_first, n_second = (_generic_table_cache_name(k, {}) for k in (first, second))
    source = make_source("new")
    table = source._get_table_for_kernel(first, {}, fp64_queue)
    assert source._get_table_for_kernel(second, {}, fp64_queue) is table
    assert n_second not in _kernel_types(source.table_manager)

    # an earlier version stored the other component under its own name
    with monkeypatch.context() as patch:
        patch.setattr(
            "volumential.tables.recipes.ordered_tensor_component", lambda knl: knl)
        make_source("old")._get_table_for_kernel(second, {}, fp64_queue)

    def no_build(*args, **kwargs):
        raise AssertionError("the stored record was not loaded")

    source = make_source("old")
    assert _kernel_types(source.table_manager) >= {n_second}
    monkeypatch.setattr(
        type(source.table_manager),
        "_compute_and_update_table_for_request", no_build)
    table = source._get_table_for_kernel(second, {}, fp64_queue)
    assert source._get_table_for_kernel(first, {}, fp64_queue) is table
    assert n_first not in _kernel_types(source.table_manager)


# }}}
