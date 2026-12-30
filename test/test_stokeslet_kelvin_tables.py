# SPDX-License-Identifier: MIT
"""Near-field tables of the Stokeslet and of the Kelvin displacement by recipe.

The recipes combine tables of the biharmonic's second derivatives, the Laplace
table and the mode integrals (:mod:`volumential.tables.recipes`).  They are
checked symbolically against sumpy's kernels, entry by entry against Duffy
quadrature and against high-precision reference integrals that use neither
base (``reference_data/generate_stokeslet_kelvin_references.py``), and in
solves with known solutions.
"""

from __future__ import annotations

import csv
import functools
import logging
import math
import pathlib
import warnings

import numpy as np
import pytest

import sumpy.kernel as sk

from volumential.kernels.free_space import (
    displacement_component_constants,
    kelvin_displacement,
    stokes_stress,
    stokes_velocity,
)
from volumential.tables.cache import NearFieldInteractionTableManager, TableRequest
from volumential.tables.identity import build_identity_table
from volumential.tables.recipes import (
    MOMENT_BASE,
    _sumpy_component_class,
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
#: the kernel's reference integrals at the order.
REFERENCE_BAR = 2e-13

Stokeslet = _sumpy_component_class("Stokeslet")
Elasticity = _sumpy_component_class("Elasticity")
COMPONENTS = [
    (dim, i, j) for dim in (2, 3) for i in range(dim) for j in range(i, dim)]


# {{{ helpers


def _manager(path, **kwargs):
    return NearFieldInteractionTableManager(
        str(path), **{"root_extent": 1.0, "progress_bar": False, **kwargs})


def _fixed_kernel(dim, i, j, mu, nu=None):
    """The kernel with its constants built in; Stokeslet if *nu* is None."""
    if nu is None:
        return stokes_velocity(dim, i, j, mu=mu)
    return kelvin_displacement(
        dim, i, j, mu=mu, lame_lambda=2.0 * mu * nu / (1.0 - 2.0 * nu))


def _sumpy_kernel(dim, i, j, mu, nu=None):
    """``(kernel, arguments)`` for sumpy's own class."""
    if nu is None:
        return Stokeslet(dim, i, j), {"mu": mu}
    return Elasticity(dim, i, j), {"mu": mu, "nu": nu}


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
    """``(entry ids, scalar integrals, {pair: integrals of d_i d_j / r^dim})``."""
    path = REFERENCE_DIR / f"stokeslet_kelvin{dim}d_references.csv"
    with open(path) as fh:
        rows = [rec for rec in csv.DictReader(ln for ln in fh if ln[0] != "#")
                if int(rec["q_order"]) == q and int(rec["case_index"]) >= 0]
    pairs = [(i, j) for d, i, j in COMPONENTS if d == dim]
    return (np.array([int(rec["entry_id"]) for rec in rows]),
            np.array([float(rec["scalar"]) for rec in rows]),
            {(i, j): np.array([float(rec["xyz"[i] + "xyz"[j]]) for rec in rows])
             for i, j in pairs})


def _reference_values(dim, q, i, j, mu, nu=None):
    # sumpy's sign and constants; the 2D scalar is log r, which enters with -1
    nu = 0.5 if nu is None else nu
    _, scalar, products = _references(dim, q)
    sign, power = (1.0, 16.0) if dim == 3 else (-1.0, 8.0)
    return -((i == j) * sign * (3.0 - 4.0 * nu) * scalar + products[i, j]) / (
        power * math.pi * (1.0 - nu) * mu)


# }}}


# {{{ the recipes


@functools.cache
def _identity_base(dim, name, q):
    return build_identity_table(dim, name, q)[0]


@functools.cache
def _sympy_symbols(dim):
    import sympy as sp

    names = {f"d{a}": sp.Symbol(f"d{a}", real=True) for a in range(dim)}
    names |= {"mu": sp.Symbol("mu", positive=True), "nu": sp.Symbol("nu", real=True)}
    return names


@functools.cache
def _sympy_base_expr(dim, name):
    import sympy as sp

    from pymbolic.primitives import ExpressionNode
    from sumpy.symbolic import PymbolicToSympyMapper, make_sym_vector

    names = _sympy_symbols(dim)
    knl = sk.LaplaceKernel(dim) if name == "Laplace" else sk.BiharmonicKernel(dim)
    body = sp.sympify(knl.get_expression(make_sym_vector("d", dim)))
    const = knl.get_global_scaling_const()
    if isinstance(const, ExpressionNode):
        const = PymbolicToSympyMapper()(const)
    full = body * sp.sympify(const)
    expr = full.xreplace({
        s: names[s.name.removeprefix("_spatial_constant_")]
        for s in full.free_symbols})
    if name.startswith("Biharmonic-D"):
        for ch in name.partition("-D")[2]:
            expr = sp.diff(expr, names[f"d{'xyz'.index(ch)}"])
    return expr


@pytest.fixture(scope="module", autouse=True)
def _clear_module_caches():
    yield
    _identity_base.cache_clear()
    _sympy_base_expr.cache_clear()
    _sympy_symbols.cache_clear()


@pytest.mark.parametrize("family", ["stokeslet", "kelvin"])
@pytest.mark.parametrize(("dim", "i", "j"), COMPONENTS)
def test_the_recipe_is_the_sumpy_expression(family, dim, i, j):
    import sympy as sp

    from pymbolic.primitives import ExpressionNode
    from sumpy.symbolic import PymbolicToSympyMapper, make_sym_vector

    names = _sympy_symbols(dim)

    def expression(knl):
        # symengine or sympy, whichever sumpy uses
        body = sp.sympify(knl.get_expression(make_sym_vector("d", knl.dim)))
        const = knl.get_global_scaling_const()
        if isinstance(const, ExpressionNode):
            const = PymbolicToSympyMapper()(const)
        full = body * sp.sympify(const)
        return full.xreplace({
            s: names[s.name.removeprefix("_spatial_constant_")]
            for s in full.free_symbols})

    mu, nu = names["mu"], names["nu"]

    stokeslet = family == "stokeslet"
    knl = Stokeslet(dim, i, j) if stokeslet else Elasticity(dim, i, j)
    a = sp.Integer(1) if stokeslet else 1 / (2 * (1 - nu))
    second = "Biharmonic-D" + "xyz"[i] + "xyz"[j]
    coefficients = {second: -a / mu}
    functions = {second: _sympy_base_expr(dim, second)}
    if i == j:
        coefficients["Laplace"] = -1 / mu
        functions["Laplace"] = _sympy_base_expr(dim, "Laplace")
        if dim == 2:
            coefficients[MOMENT_BASE] = a / (8 * sp.pi * mu)
            functions[MOMENT_BASE] = sp.Integer(1)

    difference = expression(knl) - sum(
        coefficients[name] * functions[name] for name in coefficients)
    assert sp.simplify(sp.expand_log(difference, force=True)) == 0

    # and these are the coefficients the recipe has
    for mu_value, nu_value in (
            (1.0, 0.0), (1.7, 0.3), (0.01, -0.6), (300.0, 0.49999)):
        given = {"mu": mu_value} if stokeslet else {"mu": mu_value, "nu": nu_value}
        recipe = find_recipe(knl, kernel_arguments=given)
        assert [t.base for t in recipe.terms] == list(coefficients)
        for term in recipe.terms:
            want = coefficients[term.base].subs({
                mu: sp.Rational(mu_value), nu: sp.Rational(nu_value)}).evalf(30)
            assert abs(term.coefficient - want) <= 1e-15 * abs(want)
        assert dict(recipe.parameters) == given


@pytest.mark.parametrize(("dim", "i", "j"), COMPONENTS)
def test_the_terms_do_not_cancel_much(dim, i, j):
    # the constant of the 2D kernels has no scale to compare with
    if dim == 2 and i == j:
        pytest.skip("log r passes through zero")
    rng = np.random.default_rng(3)
    x = rng.standard_normal((dim, 400))
    manager_kernels = {
        "Laplace": sk.LaplaceKernel(dim),
        f"Biharmonic-D{'xyz'[i]}{'xyz'[j]}": sk.AxisTargetDerivative(
            i, sk.AxisTargetDerivative(j, sk.BiharmonicKernel(dim)))}
    for nu in (None, 0.0, 0.3, 0.5 - 1e-9):
        knl = _fixed_kernel(dim, i, j, 1.3, nu)
        terms = [t.coefficient * sumpy_kernel_to_lambda(manager_kernels[t.base])(*x)
                 for t in find_recipe(knl).terms]
        want = sumpy_kernel_to_lambda(knl)(*x)
        np.testing.assert_allclose(sum(terms), want, rtol=1e-12)
        assert np.max(sum(map(np.abs, terms)) / np.abs(want)) < 3.0 + 1e-9


def test_the_fixed_and_the_sumpy_kernels_have_the_same_recipe():
    for dim, i, j in COMPONENTS:
        for mu, nu in ((1.7, None), (0.4, 0.3), (2.0, -0.5)):
            fixed = _fixed_kernel(dim, i, j, mu, nu)
            knl, arguments = _sumpy_kernel(dim, i, j, mu, nu)
            constants = displacement_component_constants(fixed)
            np.testing.assert_allclose(
                constants, list(arguments.values()), rtol=1e-15)
            a = find_recipe(fixed)
            b = find_recipe(knl, kernel_arguments=dict(
                zip(arguments, constants, strict=True)))
            assert a == b
            assert a.name == ("stokeslet" if nu is None else "kelvin-displacement")
            assert recipe_argument_names(fixed) == ()
            assert recipe_argument_names(knl) == tuple(arguments)
    # equal constants, in either order
    assert displacement_component_constants(
        _fixed_kernel(3, 0, 0, 0.25, 0.25)) == (0.25, 0.25)


def test_the_incompressible_limit_is_the_stokeslet():
    for dim, i, j in COMPONENTS:
        stokes = find_recipe(Stokeslet(dim, i, j), kernel_arguments={"mu": 1.7})
        for nu in (0.5, 0.5 - 1e-12):
            kelvin = find_recipe(
                Elasticity(dim, i, j), kernel_arguments={"mu": 1.7, "nu": nu})
            if nu == 0.5:
                assert kelvin.terms == stokes.terms
            for s, k in zip(stokes.terms, kelvin.terms, strict=True):
                assert s.base == k.base
                assert abs(k.coefficient / s.coefficient - 1) < 3e-12


@pytest.mark.parametrize(("name", "cls"), [
    ("Stokeslet", Stokeslet), ("Elasticity", Elasticity)])
def test_kernels_are_known_by_what_sumpy_offers(monkeypatch, name, cls):
    assert isinstance(cls, type)
    assert cls.__name__ in (f"{name}ComponentKernel", f"{name}Kernel")
    # a sumpy from before the class was renamed
    monkeypatch.delattr(sk, f"{name}ComponentKernel", raising=False)
    monkeypatch.setitem(vars(sk), f"{name}Kernel", cls)
    assert _sumpy_component_class(name) is cls
    assert find_recipe(cls(3, 0, 1), kernel_arguments={"mu": 1.0, "nu": 0.3})
    # and one without it
    monkeypatch.delitem(vars(sk), f"{name}Kernel")
    assert _sumpy_component_class(name) is None
    assert find_recipe(cls(3, 0, 1), kernel_arguments={"mu": 1.0, "nu": 0.3}) is None


def test_near_misses_have_no_recipe():
    class Mine(Stokeslet):
        pass

    for knl in (
            Mine(3, 0, 1),
            sk.AxisTargetDerivative(1, sk.AxisTargetDerivative(
                0, Stokeslet(3, 0, 1))),
            sk.AxisSourceDerivative(1, sk.AxisTargetDerivative(
                0, Stokeslet(3, 0, 1))),
            sk.AxisTargetDerivative(0, stokes_stress(3, 0, 1, 2)),
            Elasticity(3, 0, 1, "c", "c")):
        given = {"mu": 1.0, "nu": 0.3, "c": 0.3}
        assert find_recipe(knl, kernel_arguments=given) is None
        assert ordered_tensor_component(knl) is knl
        assert recipe_argument_names(knl) == ()
    stokes, elastic = Stokeslet(3, 0, 1), Elasticity(3, 0, 1)
    for given in ({}, {"nu": 0.3}, {"mu": 0.0}, {"mu": math.nan}, {"mu": math.inf},
                  {"mu": 1e-320}):
        assert find_recipe(stokes, kernel_arguments=given) is None
        assert find_recipe(
            elastic, kernel_arguments={"nu": 0.3, **given}
            if "mu" in given else given) is None
    for nu in (1.0, math.nan, math.inf):
        assert find_recipe(elastic, kernel_arguments={"mu": 1.0, "nu": nu}) is None
    assert find_recipe(stokes, source_direction=(1.0, 0.0, 0.0),
                       kernel_arguments={"mu": 1.0}) is None


def test_material_constants_are_read_from_every_spelling():
    knl = Elasticity(2, 0, 1, "shear", "ratio")
    want = {"shear": 1.5, "ratio": 0.25}
    for options in (
            want, {"kernel_extra_kwargs": want},
            {"shear": np.float32(1.5),
             "kernel_extra_kwargs": {"ratio": np.array(0.25)}},
            {**want, "kernel_extra_kwargs": want},
            {"shear": 1.5 + 0j, "ratio": 0.25}):
        assert kernel_arguments_from_options(knl, options) == want, options
    from pymbolic import var

    for bad in (1.5 + 0.1j, var("m"), np.array([1.5, 1.5]), "1.5", None):
        got = kernel_arguments_from_options(knl, {"shear": bad, "ratio": 0.25})
        assert got == {"ratio": 0.25}, bad
        assert find_recipe(knl, kernel_arguments=got) is None
    assert kernel_arguments_from_options(
        knl, {**want, "kernel_extra_kwargs": {"ratio": 0.3}}) == {"shear": 1.5}
    assert kernel_arguments_from_options(sk.LaplaceKernel(2), want) == {}


# }}}


# {{{ the tables


_DUFFY_ORBIT_REPS = {(2, 0, 0), (2, 0, 1), (3, 0, 0), (3, 0, 1)}


@pytest.mark.parametrize("nu", [None, 0.3])
@pytest.mark.parametrize(
    ("dim", "i", "j"),
    [
        c if c in _DUFFY_ORBIT_REPS else pytest.param(*c, marks=FULL)
        for c in COMPONENTS
    ],
)
def test_every_component_agrees_with_duffy(fp64_queue, tmp_path, dim, i, j, nu):
    q, level = 2, 1
    queue = fp64_queue
    knl, arguments = _sumpy_kernel(dim, i, j, 1.7, nu)
    request = {"sumpy_knl": knl, "kernel_extra_kwargs": arguments,
               "source_box_level": level}
    with _manager(tmp_path / "duffy.sqlite") as mgr:
        duffy, _ = mgr.get_table(
            dim, "kernel", q, queue=queue, builder="duffy", **request)
        assert duffy.build_method == "DuffyRadial"
    with _manager(tmp_path / "auto.sqlite") as mgr:
        table, _ = mgr.get_table(dim, "kernel", q, **request)
        assert table.provenance_method == "recipe"
    np.testing.assert_array_equal(
        table.get_reduced_table_data()[0], duffy.get_reduced_table_data()[0])
    # every entry, through each table's own symmetry maps
    got, want = _full(table), _full(duffy)
    scale = np.max(np.abs(want))
    assert np.max(np.abs(got - want)) < 1e-9 * scale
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
    names = {name for d, i, j in COMPONENTS if d == dim
             for name in find_recipe(_fixed_kernel(dim, i, j, 1.0)).base_tables}
    bases = {name: _identity_base(dim, name, q) for name in names}
    ids = _references(dim, q)[0]
    for d, i, j in COMPONENTS:
        if d != dim:
            continue
        for mu, nu in ((1.0, None), (1.7, 0.3), (0.01, 0.0), (40.0, 0.499999),
                       (1.0, -0.9)):
            knl = _fixed_kernel(dim, i, j, mu, nu)
            table, _ = assemble_recipe_table(find_recipe(knl), knl, q, bases)
            constants = displacement_component_constants(knl)
            want = _reference_values(dim, q, i, j, *constants)
            got = np.array([table.get_entry_data(int(e)) for e in ids])
            worst = np.max(np.abs(got - want)) / np.max(np.abs(want))
            assert worst < REFERENCE_BAR, (i, j, mu, nu)


@pytest.mark.parametrize("nu", [None, 0.3])
@pytest.mark.parametrize("dim", [3, 2])
def test_the_constant_under_a_change_of_length(dim, nu):
    # In 3D a table scales by s^2.  In 2D -log(s r) = -log s - log r adds a
    # multiple of the mode integrals to the diagonal components.
    q, level, root = 3, 2, 3.0
    ratio = root * 0.5**level
    mu, ratio_nu = 1.7, 0.5 if nu is None else nu
    for d, i, j in COMPONENTS:
        if d != dim:
            continue
        knl = _fixed_kernel(dim, i, j, mu, nu)
        table, _ = build_recipe_table(knl, q)
        scaled, _ = build_recipe_table(
            knl, q, source_box_level=level, root_extent=root)
        ids, values = table.get_reduced_table_data()
        want = values.copy()
        if dim == 2 and i == j:
            moments = table.mode_normalizers[(ids // q**2) % q**2]
            want += (3 - 4 * ratio_nu) * math.log(ratio) * moments / (
                8 * math.pi * (1 - ratio_nu) * mu)
        got = scaled.get_reduced_table_data()[1]
        np.testing.assert_allclose(
            got, ratio**2 * want, rtol=0, atol=1e-13 * np.max(np.abs(got)))


def test_components_i_j_and_j_i_have_one_table():
    for knl in (stokes_velocity(3, 2, 0, mu=1.7),
                kelvin_displacement(2, 1, 0, mu=2.0, lame_lambda=1.0)):
        ordered = ordered_tensor_component(knl)
        assert ordered.tensor_axes == tuple(sorted(knl.tensor_axes))
        assert ordered_tensor_component(ordered) is ordered
        a, _ = build_recipe_table(knl, 2)
        b, _ = build_recipe_table(ordered, 2)
        np.testing.assert_array_equal(_full(a), _full(b))
    knl = Elasticity(3, 2, 1, "m", "n")
    assert ordered_tensor_component(knl) == Elasticity(3, 1, 2, "m", "n")
    assert ordered_tensor_component(sk.LaplaceKernel(3)) == sk.LaplaceKernel(3)


@pytest.mark.parametrize(("dim", "axes"), [(2, (0, 0)), (2, (0, 1)), (3, (1, 1))])
def test_bases_handed_over_one_at_a_time_give_the_same_table(dim, axes):
    import weakref

    q = 3
    knl = kelvin_displacement(dim, *axes, mu=1.7, lame_lambda=0.8)
    recipe = find_recipe(knl)
    bases = {name: build_identity_table(dim, name, q)[0]
             for name in recipe.base_tables}
    before = {name: _full(t).copy() for name, t in bases.items()}
    want, provenance = assemble_recipe_table(recipe, knl, q, bases)
    for name, table in bases.items():  # a mapping's tables are left alone
        np.testing.assert_array_equal(_full(table), before[name])
    alive = []

    def take(name):
        assert not any(ref() is not None for ref in alive), "a base is kept"
        table = build_identity_table(dim, name, q)[0]
        alive.append(weakref.ref(table))
        return table

    got, provenance_got = assemble_recipe_table(recipe, knl, q, take)
    assert len(alive) == len(recipe.base_tables)
    assert got.get_reduced_table_data()[1].tobytes() == (
        want.get_reduced_table_data()[1].tobytes())
    assert provenance_got == provenance


# }}}


# {{{ requests


def test_the_constants_are_part_of_the_record(tmp_path):
    knl = Elasticity(2, 0, 0)
    request = {"sumpy_knl": knl}
    with _manager(tmp_path / "nft.sqlite") as mgr:
        table, _ = mgr.get_table(2, "mine", 2, mu=1.7, nu=0.3, **request)
        stored = _slot(mgr, "mine")
        assert float(stored["provenance_parameter_mu"]) == 1.7
        assert float(stored["provenance_parameter_nu"]) == 0.3
        assert stored["provenance_recipe"] == "kelvin-displacement"
        assert stored["provenance_base2_method"] == "exact-moments"
        for spelling in (
                {"mu": 1.7, "nu": 0.3},
                {"kernel_extra_kwargs": {"mu": 1.7, "nu": np.float64(0.3)}},
                {"mu": 1.7, "kernel_extra_kwargs": {"nu": 0.3}}):
            loaded, recomputed = mgr.get_table(2, "mine", 2, **request, **spelling)
            assert not recomputed
            np.testing.assert_array_equal(loaded.data, table.data)
        # a constant that differs by its last few digits is another kernel
        for mu, nu in ((3.4, 0.3), (1.7, 0.2), (1.7, 0.3 + 1e-14)):
            with pytest.raises(KeyError):
                mgr.load_saved_table(2, "mine", 2, mu=mu, nu=nu, **request)
        other, recomputed = mgr.get_table(2, "mine", 2, mu=3.4, nu=0.3, **request)
        assert recomputed
        np.testing.assert_allclose(_full(other), 0.5 * _full(table), rtol=1e-14)
        # the kernels with the constants built in are refused each other's too
        with pytest.raises(KeyError):
            mgr.load_saved_table(
                2, "mine", 2, sumpy_knl=_fixed_kernel(2, 0, 0, 1.7, 0.3))
    with (_manager(tmp_path / "nft.sqlite", read_only=True) as mgr,
          pytest.raises((KeyError, RuntimeError))):
        mgr.get_table(2, "mine", 2, mu=1.7, nu=0.3, **request)


@pytest.mark.parametrize(("name", "q", "knl", "options", "routed"), [
    ("stokeslet", 24, Stokeslet(3, 0, 1), {"mu": 2.0}, True),
    ("kernel-arguments", 3, Elasticity(3, 2, 2),
     {"kernel_extra_kwargs": {"mu": 2.0, "nu": 0.3}}, True),
    ("built-in-constants", 24, stokes_velocity(3, 1, 0, mu=2.0), {}, True),
    ("float32", 3, Stokeslet(3, 0, 1), {"mu": 2.0, "dtype": np.float32}, True),
    ("above-the-limit", 25, Stokeslet(3, 0, 1), {"mu": 2.0}, False),
    ("no-viscosity", 3, Stokeslet(3, 0, 1), {}, False),
    ("no-poisson-ratio", 3, Elasticity(3, 0, 1), {"mu": 2.0}, False),
    ("complex-viscosity", 3, Stokeslet(3, 0, 1), {"mu": 2.0 + 1.0j}, False),
    ("two-viscosities", 3, Stokeslet(3, 0, 1),
     {"mu": 2.0, "kernel_extra_kwargs": {"mu": 1.0}}, False),
    ("another-argument", 3, Stokeslet(3, 0, 1),
     {"mu": 2.0, "kernel_extra_kwargs": {"k": 1.0}}, False),
    ("constants-given-twice", 3, stokes_velocity(3, 0, 1, mu=2.0),
     {"mu": 2.0}, False),
    ("poisson-ratio-one", 3, Elasticity(3, 0, 1), {"mu": 2.0, "nu": 1.0}, False),
    ("build-config", 3, Stokeslet(3, 0, 1),
     {"mu": 2.0, "build_config": DuffyBuildConfig()}, False),
    ("second-derivative", 3, sk.AxisTargetDerivative(
        1, sk.AxisTargetDerivative(0, Stokeslet(3, 0, 1))),
     {"kernel_extra_kwargs": {"mu": 2.0}}, False),
])
def test_routing(tmp_path, name, q, knl, options, routed):
    kwargs = {"sumpy_knl": knl, **options}
    with _manager(tmp_path / "nft.sqlite") as mgr:
        req = TableRequest.from_args(3, "mine", q)
        assert (mgr._recipe_for_request(req, "auto", kwargs) is not None) is routed
        assert mgr._automatic_build_method(req, kwargs) == (
            "recipe" if routed else None)
        for builder in ("duffy", "identity"):
            assert mgr._recipe_for_request(req, builder, kwargs) is None


def test_a_complex_viscosity_is_not_given_a_real_table(fp64_queue, tmp_path):
    queue = fp64_queue
    knl, q = Stokeslet(2, 0, 1), 1
    config = DuffyBuildConfig(regular_quad_order=12, radial_quad_order=41)
    with _manager(tmp_path / "nft.sqlite", dtype=np.complex128) as mgr:
        mgr.get_table(2, "mine", q, sumpy_knl=knl, mu=2.0)
        with pytest.raises(KeyError):
            mgr.load_saved_table(2, "mine", q, sumpy_knl=knl, mu=2.0 + 1.0j)
        table, recomputed = mgr.get_table(
            2, "mine", q, sumpy_knl=knl, kernel_extra_kwargs={"mu": 2.0 + 1.0j},
            build_config=config, queue=queue)
    assert recomputed
    assert table.build_method == "DuffyRadial"
    real, _ = build_recipe_table(knl, q, kernel_arguments={"mu": 1.0})
    np.testing.assert_allclose(
        _full(table), _full(real) / (2.0 + 1.0j), rtol=0,
        atol=1e-7 * np.max(np.abs(_full(real))))


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_other_dtypes_are_casts(tmp_path, dtype):
    knl = Stokeslet(2, 1, 1)
    ref, _ = build_recipe_table(knl, 3, kernel_arguments={"mu": 1.7})
    with _manager(tmp_path / "nft.sqlite") as mgr:
        for expect_build in (True, False):
            table, recomputed = mgr.get_table(
                2, "mine", 3, sumpy_knl=knl, mu=1.7, dtype=dtype)
            assert recomputed is expect_build
            got = table.get_reduced_table_data()[1]
            assert got.dtype == np.dtype(dtype)
            np.testing.assert_array_equal(
                got, ref.get_reduced_table_data()[1].astype(dtype))


def test_a_duffy_record_is_replaced_once(fp64_queue, tmp_path, caplog):
    queue = fp64_queue
    knl = Stokeslet(2, 0, 0)
    request = {"sumpy_knl": knl, "kernel_extra_kwargs": {"mu": 1.7}}
    config = DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21)
    path = tmp_path / "nft.sqlite"
    with _manager(path) as mgr:
        mgr.get_table(2, "mine", 1, queue=queue, build_config=config, **request)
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


def _gaussian_solution(points, alpha, mu, nu=None):
    """``(f, u)`` with ``u_i = sum_j V[K_ij, f_j]`` for sumpy's kernels ``K``.

    Sumpy's kernels are minus the usual ones, so ``f`` is the operator applied
    to ``u``: ``mu Lap u + mu / (1 - 2 nu) grad div u``, and ``mu Lap u`` for a
    Stokes flow without pressure.
    """
    dim = len(points)
    r2 = sum(x * x for x in points)
    psi = np.exp(-alpha * r2)

    def d1(a):
        return -2 * alpha * points[a] * psi

    def d2(a, b):
        return (4 * alpha**2 * points[a] * points[b] - 2 * alpha * (a == b)) * psi

    if nu is None:  # u = curl of psi e_z
        lap = (4 * alpha**2 * r2 - 2 * dim * alpha) * psi
        # Lap (x_a psi) = x_a Lap psi + 2 d_a psi
        def lap_x_psi(a):
            return points[a] * lap + 2 * d1(a)

        zero = [np.zeros_like(psi)] * (dim - 2)
        u = [d1(1), -d1(0), *zero]
        f = [-2 * alpha * mu * lap_x_psi(1), 2 * alpha * mu * lap_x_psi(0), *zero]
        return f, u
    u = [psi, *([np.zeros_like(psi)] * (dim - 1))]
    f = [mu / (1 - 2 * nu) * d2(0, a) for a in range(dim)]
    f[0] = f[0] + mu * sum(d2(a, a) for a in range(dim))
    return f, u


@pytest.mark.parametrize(("dim", "nu", "q", "nlevels", "components", "bar"), [
    (2, None, 6, 4, (0, 1), 1e-3), (2, 0.3, 6, 4, (1,), 1e-3),
    (3, 0.3, 5, 3, (0,), 5e-2),
    pytest.param(3, None, 5, 3, (0, 1), 5e-2, marks=FULL)])
def test_volume_potential_solve(
        fp64_queue, tmp_path, dim, nu, q, nlevels, components, bar):
    from arraycontext import flatten

    from pytential import GeometryCollection, bind, sym
    from pytools.obj_array import make_obj_array

    from volumential import V, VolumePotentialSource, create_array_context

    mu, alpha = 1.7, 20.0 if dim == 2 else 12.0
    actx = create_array_context(fp64_queue)
    source = VolumePotentialSource.from_box(
        actx, q_order=q, nlevels=nlevels, dim=dim,
        bbox=((-1.0, 1.0),) * dim, fmm_order=8 if dim == 2 else 3,
        table_cache_path=tmp_path / "nft.sqlite")
    places = GeometryCollection({"vol": source}, auto_where=("vol", "vol"))
    nodes = source.density_discr.nodes()
    points = [actx.to_numpy(flatten(x, actx)) for x in nodes]
    f, u = _gaussian_solution(points, alpha, mu, nu)
    f = [type(nodes[0])(actx, (actx.from_numpy(v.reshape(nodes[0][0].shape)),))
         for v in f]

    arguments = {"mu": mu} if nu is None else {"mu": mu, "nu": nu}
    cls = Stokeslet if nu is None else Elasticity
    symbolic = {name: sym.var(name) for name in arguments}
    exprs = make_obj_array([
        sum(V(cls(dim, i, j), sym.var(f"f{j}"), **symbolic) for j in range(dim))
        for i in components])
    got = bind(places, exprs)(
        actx, **{f"f{j}": f[j] for j in range(dim)}, **arguments)
    got = np.array([actx.to_numpy(flatten(v, actx)) for v in got])
    want = np.array([u[i] for i in components])
    error = np.linalg.norm(got - want) / np.linalg.norm(u)
    assert error < bar

    # one record for each pair of components, none by Duffy quadrature
    mgr = source.table_manager
    methods = dict(mgr.datafile.execute(
        "SELECT DISTINCT kernel_type, build_method FROM nearfield_cache").fetchall())
    assert set(methods.values()) == {"ExternalAssembly"}
    stored = [name for name in methods if name.startswith(cls.__name__)]
    assert len(stored) == len({
        (min(i, j), max(i, j)) for i in components for j in range(dim)})


def test_a_source_shares_the_table_of_the_transposed_component(
        fp64_queue, tmp_path, monkeypatch):
    from volumential import VolumePotentialSource, create_array_context
    from volumential.source import _generic_table_cache_name

    def make_source(name):
        return VolumePotentialSource.from_box(
            create_array_context(fp64_queue), q_order=2, nlevels=2, dim=2,
            table_cache_path=tmp_path / f"{name}.sqlite")

    k01, k10, arguments = Stokeslet(2, 0, 1), Stokeslet(2, 1, 0), {"mu": 1.7}
    n01, n10 = (_generic_table_cache_name(k, arguments) for k in (k01, k10))
    source = make_source("new")
    upper = source._get_table_for_kernel(k01, arguments, fp64_queue)
    assert source._get_table_for_kernel(k10, arguments, fp64_queue) is upper
    assert n10 not in _kernel_types(source.table_manager)
    # another viscosity is another table
    other = source._get_table_for_kernel(k10, {"mu": 1.0}, fp64_queue)
    assert other is not upper

    # an earlier version stored the lower component under its own name
    with monkeypatch.context() as patch:
        patch.setattr(
            "volumential.tables.recipes.ordered_tensor_component", lambda knl: knl)
        make_source("old")._get_table_for_kernel(k10, arguments, fp64_queue)

    def no_build(*args, **kwargs):
        raise AssertionError("the stored record was not loaded")

    source = make_source("old")
    assert _kernel_types(source.table_manager) >= {n10}
    monkeypatch.setattr(
        type(source.table_manager),
        "_compute_and_update_table_for_request", no_build)
    lower = source._get_table_for_kernel(k10, arguments, fp64_queue)
    assert source._get_table_for_kernel(k01, arguments, fp64_queue) is lower
    assert n01 not in _kernel_types(source.table_manager)


# }}}
