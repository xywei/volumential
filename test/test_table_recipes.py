# SPDX-License-Identifier: MIT
"""Tables assembled from tables of other kernels, and the requests that take them.

The checks against the base tables read every entry of both tables through
the symmetry reconstruction, so a wrong sign, axis or representative shows up
at any entry and not only at the stored ones.
"""

import json
import logging
import warnings

import numpy as np
import pytest

from sumpy.kernel import (
    AxisSourceDerivative,
    AxisTargetDerivative,
    BiharmonicKernel,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    LaplaceKernel,
    YukawaKernel,
)

from volumential.kernels.free_space import (
    ConstantKernel,
    _Component,
    biot_savart,
    stokes_stress,
)
from volumential.tables.cache import (
    EXTERNAL_TABLE_BUILD_METHOD,
    NearFieldInteractionTableManager,
    TableRequest,
)
from volumential.tables.identity import IdentityBuildConfig, build_identity_table
from volumential.tables.recipes import (
    MOMENT_BASE,
    KernelRecipe,
    RecipeTerm,
    assemble_recipe_table,
    build_recipe_table,
    find_recipe,
    source_direction_from_options,
)
from volumential.tables.table import DuffyBuildConfig, sumpy_kernel_to_lambda


AXES = "xyz"
EPS = np.finfo(np.float64).eps


BASES = {"Laplace": LaplaceKernel, "Biharmonic": BiharmonicKernel}


def _source(dim, axis, family="Laplace"):
    return AxisSourceDerivative(axis, BASES[family](dim))


def _directional(dim, name="n", family="Laplace"):
    return DirectionalSourceDerivative(BASES[family](dim), name)


def _full(table):
    return table.reconstruct_full_table_from_symmetry()


def _manager(tmp_path, name="cache", **kwargs):
    options = {"root_extent": 1.0, "progress_bar": False, **kwargs}
    return NearFieldInteractionTableManager(
        str(tmp_path / f"{name}.sqlite"), **options
    )


def _fast_cfg():
    return DuffyBuildConfig(regular_quad_order=6, radial_quad_order=21)


def _slot(mgr, dim, kernel_type, q_order):
    """``(build_method, {key: value text})`` of a stored record, or *None*."""
    key = (dim, kernel_type, q_order)
    where = "WHERE dim=? AND kernel_type=? AND q_order=?"
    row = mgr.datafile.execute(
        f"SELECT build_method FROM nearfield_cache {where}", key
    ).fetchone()
    if row is None:
        return None
    return row[0], dict(
        mgr.datafile.execute(
            f"SELECT key, value_text FROM nearfield_cache_kwargs {where}", key
        ).fetchall()
    )


# {{{ the recipes


@pytest.mark.parametrize(("dim", "axis"), [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
@pytest.mark.parametrize("q", [1, 2, 3])
@pytest.mark.parametrize("family", BASES)
def test_source_derivative_is_minus_the_target_derivative_bitwise(
    dim, axis, q, family
):
    name = f"{family}-D{AXES[axis]}"
    base, _ = build_identity_table(dim, name, q)
    table, provenance = build_recipe_table(_source(dim, axis, family), q)
    ids, values = table.get_reduced_table_data()
    base_ids, base_values = base.get_reduced_table_data()
    np.testing.assert_array_equal(ids, base_ids)
    assert values.tobytes() == (-base_values).tobytes()
    np.testing.assert_array_equal(_full(table), -_full(base))
    np.testing.assert_array_equal(table.mode_normalizers, base.mode_normalizers)
    assert table.build_method == EXTERNAL_TABLE_BUILD_METHOD
    assert provenance["base0_kernel_type"] == name


@pytest.mark.parametrize(
    "direction",
    [
        (0.6, -0.8),
        (1.0, 1.0),
        (0.0, 2.5),
        (0.3, 0.4, -1.2),
        (1.0, -1.0, 1.0),
        (0.0, 0.0, -3.0),
        (2.0, 0.0, 2.0),
    ],
)
@pytest.mark.parametrize("family", BASES)
def test_directional_derivative_is_the_sum_of_its_axes(direction, family):
    dim, q = len(direction), 2 if len(direction) == 3 else 3
    axes = [
        _full(build_identity_table(dim, f"{family}-D{AXES[a]}", q)[0])
        for a in range(dim)
    ]
    table, provenance = build_recipe_table(
        _directional(dim, family=family), q, source_direction=direction
    )
    want = -sum(n * t for n, t in zip(direction, axes, strict=True))
    scale = max(np.max(np.abs(t)) for t in axes) * np.max(np.abs(direction))
    # an entry read through the reconstruction and one summed at its own place
    # come from base entries that are equal only to the bases' accuracy
    np.testing.assert_allclose(_full(table), want, rtol=0, atol=1e-13 * scale)
    # at the stored entries the bases are the same numbers
    ids, values = table.get_reduced_table_data()
    np.testing.assert_allclose(values, want[ids], rtol=0, atol=8 * EPS * scale)
    assert provenance["terms"].count(f"{family}-D") == np.count_nonzero(direction)
    np.testing.assert_array_equal(table.symmetry_source_direction, direction)


@pytest.mark.parametrize("i", range(3))
@pytest.mark.parametrize("j", range(3))
def test_biot_savart_is_a_signed_laplace_gradient(i, j):
    q = 2
    knl = biot_savart(i, j)
    table, provenance = build_recipe_table(knl, q)
    if i == j:
        assert provenance["terms"] == "0"
        assert not np.any(_full(table))
        return
    k = 3 - i - j
    # the sign from the two kernels' own expressions at one point
    point = np.array([0.3, -0.7, 0.9])
    gradient = AxisTargetDerivative(k, LaplaceKernel(3))
    ratio = sumpy_kernel_to_lambda(knl)(*point) / sumpy_kernel_to_lambda(gradient)(
        *point
    )
    assert abs(abs(ratio) - 1) < 1e-14
    base, _ = build_identity_table(3, f"Laplace-D{AXES[k]}", q)
    sign = np.sign(ratio)
    np.testing.assert_array_equal(
        table.get_reduced_table_data()[1], sign * base.get_reduced_table_data()[1]
    )
    np.testing.assert_array_equal(_full(table), sign * _full(base))
    # K_ij = -epsilon_ijk d_k G
    assert sign == -np.linalg.det(np.eye(3)[[i, j, k]])


@pytest.mark.parametrize(
    ("dim", "orders"), [(1, (1, 2, 5, 6)), (2, (1, 2, 3, 6)), (3, (1, 2, 3))]
)
def test_constant_entries_are_the_exact_mode_integrals(dim, orders):
    from numpy.polynomial.polynomial import polyfromroots, polyint, polyval

    for q in orders:
        for level, root in ((0, 1.0), (3, 2.5)):
            extent = root * 0.5**level
            table, _ = build_recipe_table(
                ConstantKernel(dim), q, source_box_level=level, root_extent=root
            )
            nodes = 0.5 * extent * (np.polynomial.legendre.leggauss(q)[0] + 1.0)
            # each cardinal polynomial, integrated by its antiderivative
            line = []
            for a in range(q):
                others = np.delete(nodes, a)
                cardinal = polyfromroots(others) / np.prod(nodes[a] - others)
                line.append(polyval(extent, polyint(cardinal)))
            want = np.array(line)
            for _ in range(dim - 1):
                want = np.multiply.outer(want, line)
            got = _full(table).reshape(table.n_cases, q**dim, q**dim)
            np.testing.assert_allclose(
                got,
                np.broadcast_to(want.reshape(1, -1, 1), got.shape),
                rtol=1e-11,
                atol=0,
            )
            assert abs(got[0, :, 0].sum() - extent**dim) < 1e-14 * max(
                1, extent**dim
            )
            if dim == 2:
                np.testing.assert_array_equal(got[0, :, 0], table.mode_normalizers)


def test_moments_combine_with_tables_in_one_recipe():
    # the shape a tensor kernel needs: tables of other symmetries, and moments
    q = 2
    potential, _ = build_identity_table(2, "Laplace", q)
    gradient, _ = build_identity_table(2, "Laplace-Dx", q)
    recipe = KernelRecipe(
        "sum",
        2,
        (
            RecipeTerm(2.0, "Laplace-Dx"),
            RecipeTerm(-0.5, "Laplace"),
            RecipeTerm(3.0, MOMENT_BASE),
        ),
    )
    assert recipe.base_tables == ("Laplace-Dx", "Laplace")
    # a kernel whose table assumes no symmetry stores every entry
    table, provenance = assemble_recipe_table(
        recipe, _directional(2), q, {"Laplace": potential, "Laplace-Dx": gradient}
    )
    ids, values = table.get_reduced_table_data()
    np.testing.assert_array_equal(ids, np.arange(table.n_cases * table.n_pairs))
    moments = potential.mode_normalizers[
        (ids // table.n_q_points) % table.n_q_points
    ]
    want = 2.0 * _full(gradient) - 0.5 * _full(potential) + 3.0 * moments
    np.testing.assert_allclose(values, want, rtol=0, atol=1e-15)
    assert [provenance[f"base{i}_method"] for i in range(3)] == [
        "identity",
        "identity",
        "exact-moments",
    ]
    other, _ = build_identity_table(2, "Laplace", q, source_box_level=1)
    with pytest.raises(ValueError, match="box width"):
        assemble_recipe_table(
            recipe, _directional(2), q, {"Laplace": other, "Laplace-Dx": gradient}
        )


def test_only_the_exact_kernels_have_a_recipe():
    lap3 = LaplaceKernel(3)
    for knl in (
        lap3,
        AxisTargetDerivative(0, lap3),
        AxisTargetDerivative(0, BiharmonicKernel(3)),
        AxisSourceDerivative(0, AxisSourceDerivative(1, YukawaKernel(2))),
        AxisSourceDerivative(0, YukawaKernel(3)),
        AxisSourceDerivative(0, AxisSourceDerivative(1, lap3)),
        AxisTargetDerivative(0, _source(3, 0)),
        HelmholtzKernel(2),
        AxisTargetDerivative(0, stokes_stress(3, 0, 1, 2)),
        None,
        # Biot-Savart with another coupling
        _Component(3, biot_savart(0, 1).expression, 1.0, (2,)),
    ):
        assert find_recipe(knl) is None
        with pytest.raises(NotImplementedError, match="no recipe"):
            build_recipe_table(knl, 2)
    assert find_recipe(_directional(3)) is None
    assert find_recipe(_source(3, 0), source_direction=(1.0, 0.0, 0.0)) is None
    for direction in (
        (0.0, 0.0),
        (1.0, 0.0, 0.0),
        (np.nan, 1.0),
        (1.0, 1.0j),
        # the table symmetry test takes these for (1, 1), (1, 0) and any
        # direction at all
        (1.0, 1.0 + 1e-7),
        (1.0, 1e-9),
        (1e-9, 2e-9),
    ):
        assert find_recipe(_directional(2), source_direction=direction) is None
    # rounding of a symmetric direction is no obstacle
    angle = np.pi / 4
    assert (
        find_recipe(_directional(2), source_direction=(np.cos(angle), np.sin(angle)))
        is not None
    )


def test_a_source_direction_is_read_from_every_spelling():
    knl, want = _directional(2), (0.6, -0.8)
    for options in (
        {"symmetry_source_direction": want},
        {"n": np.array(want)},
        {"kernel_extra_kwargs": {"n": list(want)}},
        {"n0": 0.6, "n1": -0.8},
        {"kernel_extra_kwargs": {"n0": 0.6, "n1": np.array([-0.8])}},
        {"n": np.array(want, dtype=np.complex128)},
        {"symmetry_source_direction": want, "kernel_extra_kwargs": {"n": want}},
    ):
        assert source_direction_from_options(knl, options) == want, options
    for options in (
        {},
        {"n0": 0.6},
        {"other": want},
        {"n": (1.0, 0.0, 0.0)},
        {"n": object()},
        {"symmetry_source_direction": want, "n": (0.8, 0.6)},
    ):
        assert source_direction_from_options(knl, options) is None, options
    assert source_direction_from_options(_source(2, 0), {"n": want}) is None


# }}}


# {{{ agreement with Duffy quadrature


@pytest.mark.parametrize(
    ("knl", "direction"),
    [
        pytest.param(_source(3, 1), None, id="source-3d"),
        pytest.param(_source(2, 0), None, id="source-2d"),
        pytest.param(_directional(3), (0.3, 0.4, -1.2), id="directional-3d"),
        pytest.param(_directional(2), (0.6, -0.8), id="directional-2d"),
        pytest.param(_source(3, 2, "Biharmonic"), None, id="biharmonic-3d"),
        pytest.param(_source(2, 0, "Biharmonic"), None, id="biharmonic-2d"),
        pytest.param(
            _directional(3, family="Biharmonic"),
            (0.3, 0.4, -1.2),
            id="biharmonic-directional-3d",
        ),
        pytest.param(
            _directional(2, family="Biharmonic"),
            (0.6, -0.8),
            id="biharmonic-directional-2d",
        ),
        pytest.param(biot_savart(0, 1), None, id="biot-savart-plus"),
        pytest.param(biot_savart(0, 2), None, id="biot-savart-minus"),
        pytest.param(ConstantKernel(3), None, id="constant-3d"),
        pytest.param(ConstantKernel(2), None, id="constant-2d"),
        pytest.param(ConstantKernel(1), None, id="constant-1d"),
    ],
)
def test_recipe_tables_agree_with_duffy(fp64_queue, tmp_path, knl, direction):
    kwargs = {"sumpy_knl": knl}
    if direction is not None:
        kwargs.update(
            symmetry_source_direction=direction,
            kernel_extra_kwargs={"n": np.array(direction)},
        )
    with _manager(tmp_path, "duffy") as mgr:
        duffy, _ = mgr.get_table(
            knl.dim, "kernel", 2, queue=fp64_queue, builder="duffy", **kwargs
        )
        assert duffy.build_method == "DuffyRadial"
    with _manager(tmp_path, "auto") as mgr:
        table, _ = mgr.get_table(knl.dim, "kernel", 2, **kwargs)
        assert table.provenance_method == "recipe"
    ids, values = table.get_reduced_table_data()
    ids_d, values_d = duffy.get_reduced_table_data()
    np.testing.assert_array_equal(ids, ids_d)
    scale = np.max(np.abs(values_d))
    assert scale > 0
    assert np.max(np.abs(values - values_d)) < 1e-9 * scale
    np.testing.assert_allclose(
        table.mode_normalizers, duffy.mode_normalizers, rtol=1e-15
    )


# }}}


# {{{ requests


_VEC = (0.6, 0.0, -0.8)
_CONFIG = IdentityBuildConfig(max_q_order=4)


@pytest.mark.parametrize(
    ("recipe", "dim", "kernel_type", "q", "request_kwargs", "manager_kwargs"),
    [
        pytest.param(*row[1:], id=row[0])
        for row in [
            # requests a recipe answers
            ("source", "laplace-source-derivative", 3, "Laplace-SrcDx", 3, {}, {}),
            (
                "source-2d",
                "laplace-source-derivative",
                2,
                "Laplace-SrcDy",
                16,
                {},
                {},
            ),
            (
                "source-limit",
                "laplace-source-derivative",
                3,
                "Laplace-SrcDz",
                14,
                {},
                {},
            ),
            (
                "source-own-kernel",
                "laplace-source-derivative",
                3,
                "Laplace-SrcDx",
                3,
                {"sumpy_knl": _source(3, 0), "kernel_extra_kwargs": {}},
                {},
            ),
            (
                "source-any-name",
                "laplace-source-derivative",
                3,
                "mine",
                3,
                {"sumpy_knl": _source(3, 0)},
                {},
            ),
            (
                "directional",
                "laplace-directional-source-derivative",
                3,
                "mine",
                3,
                {"sumpy_knl": _directional(3), "symmetry_source_direction": _VEC},
                {},
            ),
            (
                "directional-kernel-arguments",
                "laplace-directional-source-derivative",
                3,
                "mine",
                3,
                {
                    "sumpy_knl": _directional(3),
                    "kernel_extra_kwargs": {"n": np.array(_VEC)},
                },
                {},
            ),
            (
                "directional-components",
                "laplace-directional-source-derivative",
                2,
                "mine",
                3,
                {"sumpy_knl": _directional(2), "n0": 0.6, "n1": 0.8},
                {},
            ),
            (
                "biharmonic-source",
                "biharmonic-source-derivative",
                3,
                "Biharmonic-SrcDz",
                16,
                {},
                {},
            ),
            (
                "biharmonic-source-any-name",
                "biharmonic-source-derivative",
                2,
                "mine",
                3,
                {"sumpy_knl": _source(2, 1, "Biharmonic")},
                {},
            ),
            (
                "biharmonic-directional",
                "biharmonic-directional-source-derivative",
                3,
                "mine",
                3,
                {
                    "sumpy_knl": _directional(3, family="Biharmonic"),
                    "symmetry_source_direction": _VEC,
                },
                {},
            ),
            (
                "biot-savart",
                "biot-savart",
                3,
                "mine",
                14,
                {"sumpy_knl": biot_savart(2, 0)},
                {},
            ),
            ("constant", "constant", 2, "Constant", 3, {}, {}),
            ("constant-1d", "constant", 1, "Constant", 3, {}, {}),
            ("constant-no-limit", "constant", 3, "Constant", 20, {}, {}),
            (
                "constant-any-name",
                "constant",
                3,
                "mine",
                3,
                {"sumpy_knl": ConstantKernel(3)},
                {},
            ),
            (
                "options-as-none",
                "laplace-source-derivative",
                3,
                "Laplace-SrcDx",
                3,
                {
                    "build_config": None,
                    "sumpy_knl": None,
                    "kernel_extra_kwargs": None,
                    "symmetry_source_direction": None,
                    "dtype": None,
                },
                {},
            ),
            (
                "identity-config",
                "laplace-source-derivative",
                3,
                "Laplace-SrcDx",
                4,
                {"identity_config": _CONFIG},
                {},
            ),
            (
                "float32",
                "laplace-source-derivative",
                3,
                "Laplace-SrcDx",
                3,
                {"dtype": np.float32},
                {},
            ),
            (
                "complex64-manager",
                "constant",
                2,
                "Constant",
                3,
                {},
                {"dtype": np.complex64},
            ),
            (
                "benign-table-options",
                "constant",
                2,
                "Constant",
                3,
                {},
                {"use_symmetry": True, "verbose": False},
            ),
            # one disqualifier each
            ("source-above-limit", None, 3, "Laplace-SrcDx", 15, {}, {}),
            ("source-2d-above-limit", None, 2, "Laplace-SrcDx", 17, {}, {}),
            ("biharmonic-above-limit", None, 3, "Biharmonic-SrcDx", 17, {}, {}),
            ("biharmonic-axis-out-of-range", None, 2, "Biharmonic-SrcDz", 3, {}, {}),
            (
                "biharmonic-other-family",
                None,
                3,
                "Biharmonic-SrcDx",
                3,
                {"sumpy_knl": _source(3, 0)},
                {},
            ),
            (
                "biharmonic-build-config",
                None,
                3,
                "Biharmonic-SrcDx",
                3,
                {"build_config": _fast_cfg()},
                {},
            ),
            (
                "biharmonic-no-direction",
                None,
                2,
                "mine",
                3,
                {"sumpy_knl": _directional(2, family="Biharmonic")},
                {},
            ),
            (
                "biot-savart-above-limit",
                None,
                3,
                "mine",
                15,
                {"sumpy_knl": biot_savart(2, 0)},
                {},
            ),
            (
                "identity-config-limit",
                None,
                3,
                "Laplace-SrcDx",
                5,
                {"identity_config": _CONFIG},
                {},
            ),
            ("axis-out-of-range", None, 2, "Laplace-SrcDz", 3, {}, {}),
            ("name-without-kernel", None, 3, "mine", 3, {}, {}),
            (
                "other-axis",
                None,
                3,
                "Laplace-SrcDx",
                3,
                {"sumpy_knl": _source(3, 1)},
                {},
            ),
            (
                "target-derivative",
                None,
                3,
                "Laplace-SrcDx",
                3,
                {"sumpy_knl": AxisTargetDerivative(0, LaplaceKernel(3))},
                {},
            ),
            (
                "another-pairs-name",
                None,
                3,
                "Laplace",
                3,
                {"sumpy_knl": _source(3, 0)},
                {},
            ),
            (
                "other-dimension",
                None,
                3,
                "mine",
                3,
                {"sumpy_knl": _source(2, 0)},
                {},
            ),
            (
                "other-family",
                None,
                3,
                "mine",
                3,
                {"sumpy_knl": AxisSourceDerivative(0, YukawaKernel(3))},
                {},
            ),
            (
                "other-tensor",
                None,
                3,
                "mine",
                3,
                {"sumpy_knl": AxisTargetDerivative(0, stokes_stress(3, 0, 1, 2))},
                {},
            ),
            (
                "build-config",
                None,
                3,
                "Laplace-SrcDx",
                3,
                {"build_config": _fast_cfg()},
                {},
            ),
            (
                "kernel-arguments",
                None,
                2,
                "Constant",
                3,
                {"kernel_extra_kwargs": {"k": 1.0}},
                {},
            ),
            (
                "direction-not-its-own",
                None,
                3,
                "Laplace-SrcDx",
                3,
                {"symmetry_source_direction": _VEC},
                {},
            ),
            ("no-direction", None, 3, "mine", 3, {"sumpy_knl": _directional(3)}, {}),
            (
                "two-directions",
                None,
                3,
                "mine",
                3,
                {
                    "sumpy_knl": _directional(3),
                    "symmetry_source_direction": _VEC,
                    "n": np.array([1.0, 0.0, 0.0]),
                },
                {},
            ),
            (
                "nearly-symmetric-direction",
                None,
                2,
                "mine",
                3,
                {"sumpy_knl": _directional(2), "n": np.array([1.0, 1.0 + 1e-7])},
                {},
            ),
            ("other-request-option", None, 2, "Constant", 3, {"mp_dps": 30}, {}),
            ("float16", None, 2, "Constant", 3, {"dtype": np.float16}, {}),
            (
                "no-symmetry-reduction",
                None,
                2,
                "Constant",
                3,
                {},
                {"use_symmetry": False},
            ),
        ]
    ],
)
def test_recipe_routing_matrix(
    tmp_path, recipe, dim, kernel_type, q, request_kwargs, manager_kwargs
):
    with _manager(tmp_path, **manager_kwargs) as mgr:
        req = TableRequest.from_args(dim, kernel_type, q)
        found = mgr._recipe_for_request(req, "auto", request_kwargs)
        assert (None if found is None else found.name) == recipe
        assert mgr._automatic_build_method(req, request_kwargs) == (
            None if recipe is None else "recipe"
        )
        # an explicit request for another builder is never rerouted
        assert mgr._recipe_for_request(req, "duffy", request_kwargs) is None
        assert mgr._recipe_for_request(req, "identity", request_kwargs) is None


def test_the_record_carries_the_provenance_of_its_bases(tmp_path):
    with _manager(tmp_path) as mgr:
        # no queue: a Duffy build would take the scalar route
        table, recomputed = mgr.get_table(3, "Laplace-SrcDy", 2)
        assert recomputed is True
        assert mgr.last_compute_timings["builder"] == "recipe"
        method, stored = _slot(mgr, 3, "Laplace-SrcDy", 2)
        base_method, base_stored = _slot(mgr, 3, "Laplace-Dy", 2)
        assert method == base_method == EXTERNAL_TABLE_BUILD_METHOD
        assert stored["provenance_method"] == "recipe"
        assert stored["provenance_recipe"] == "laplace-source-derivative"
        assert stored["provenance_base0_kernel_type"] == "Laplace-Dy"
        assert float(stored["provenance_base0_coefficient"]) == -1.0
        for key, value in base_stored.items():
            if key.startswith("provenance_"):
                assert (
                    stored["provenance_base0_" + key.removeprefix("provenance_")]
                    == value
                )
        assert stored["provenance_base0_method"] == "identity"

        loaded, recomputed = mgr.get_table(
            3, "Laplace-SrcDy", 2, sumpy_knl=_source(3, 1)
        )
        assert recomputed is False
        assert loaded.provenance_base0_method == "identity"
        np.testing.assert_array_equal(loaded.data, table.data)

        # a second composite reuses the stored base; force_recompute does not
        for force, builds in ((False, 0), (True, 1)):
            calls = []
            original = mgr._compute_and_update_table_for_request

            def spy(req, *args, _calls=calls, _original=original, **kwargs):
                _calls.append(req.kernel_type)
                return _original(req, *args, **kwargs)

            mgr._compute_and_update_table_for_request = spy
            mgr.get_table(
                3, "mine", 2, sumpy_knl=biot_savart(2, 0), force_recompute=force
            )
            del mgr._compute_and_update_table_for_request
            assert calls.count("Laplace-Dy") == builds
            assert calls.count("mine") == 1

        with pytest.raises(NotImplementedError, match="builder='identity'"):
            mgr.get_table(3, "Laplace-SrcDy", 2, builder="identity")


def test_a_directional_record_serves_its_own_direction_only(tmp_path):
    knl = _directional(2)
    with _manager(tmp_path) as mgr:
        table, recomputed = mgr.get_table(
            2,
            "mine",
            2,
            sumpy_knl=knl,
            kernel_extra_kwargs={"n": np.array([0.6, -0.8])},
        )
        assert recomputed is True
        assert json.loads(
            _slot(mgr, 2, "mine", 2)[1]["symmetry_source_direction_json"]
        ) == [0.6, -0.8]
        for kwargs in (
            {"n": [0.6, -0.8]},
            {"n0": 0.6, "n1": -0.8},
            {"symmetry_source_direction": [0.6, -0.8]},
            {"kernel_extra_kwargs": {"n": np.array([0.6, -0.8])}},
        ):
            loaded, recomputed = mgr.get_table(2, "mine", 2, sumpy_knl=knl, **kwargs)
            assert recomputed is False
            np.testing.assert_array_equal(loaded.data, table.data)
            np.testing.assert_array_equal(
                loaded.symmetry_source_direction, [0.6, -0.8]
            )
        other, recomputed = mgr.get_table(2, "mine", 2, sumpy_knl=knl, n=[-0.6, 0.8])
        assert recomputed is True
        np.testing.assert_array_equal(_full(other), -_full(table))


def test_a_record_of_another_recipe_in_the_slot_is_replaced(tmp_path):
    with _manager(tmp_path) as mgr:
        first, _ = mgr.get_table(3, "mine", 1, sumpy_knl=biot_savart(0, 1))
        again, recomputed = mgr.get_table(3, "mine", 1, sumpy_knl=biot_savart(0, 1))
        assert recomputed is False
        other, recomputed = mgr.get_table(3, "mine", 1, sumpy_knl=biot_savart(1, 0))
        assert recomputed is True
        np.testing.assert_array_equal(again.data, first.data)
        np.testing.assert_array_equal(other.data, -first.data)


def test_a_biharmonic_source_derivative_is_built_per_level(tmp_path):
    # no level law: each level's table comes from that level's base
    with _manager(tmp_path) as mgr:
        for level in (0, 2):
            table, recomputed = mgr.get_table(
                2, "Biharmonic-SrcDy", 2, source_box_level=level
            )
            assert recomputed is True
            base, _ = build_identity_table(
                2, "Biharmonic-Dy", 2, source_box_level=level
            )
            assert table.source_box_extent == 0.5**level
            np.testing.assert_array_equal(
                table.get_reduced_table_data()[1], -base.get_reduced_table_data()[1]
            )
            stored = mgr.datafile.execute(
                "SELECT COUNT(*) FROM nearfield_cache "
                "WHERE kernel_type='Biharmonic-Dy' AND source_box_level=?",
                (level,),
            ).fetchone()
            assert stored[0] == 1


@pytest.mark.parametrize("dtype", [np.float32, np.complex64, np.complex128])
def test_recipe_tables_of_other_dtypes_are_casts(tmp_path, dtype):
    ref, _ = build_recipe_table(_source(2, 0), 3)
    values = ref.get_reduced_table_data()[1]
    with _manager(tmp_path) as mgr:
        for expect_build in (True, False):
            table, recomputed = mgr.get_table(2, "Laplace-SrcDx", 3, dtype=dtype)
            assert recomputed is expect_build
            got = table.get_reduced_table_data()[1]
            assert got.dtype == np.dtype(dtype)
            np.testing.assert_array_equal(got, values.astype(dtype))
        table, recomputed = mgr.get_table(2, "Laplace-SrcDx", 3)
        assert recomputed is False
        np.testing.assert_array_equal(table.get_reduced_table_data()[1], values)
    with _manager(tmp_path, dtype=dtype, read_only=True) as mgr:
        table, _ = mgr.get_table(2, "Laplace-SrcDx", 3)
        np.testing.assert_array_equal(
            table.get_reduced_table_data()[1], values.astype(dtype)
        )


@pytest.mark.parametrize(
    ("kernel_type", "kwargs"),
    [
        ("Laplace-SrcDx", {}),
        ("Biharmonic-SrcDx", {}),
        ("Constant", {}),
        # the name a volume potential source asks by
        (repr(_source(2, 0)), {"sumpy_knl": _source(2, 0)}),
        (
            "mine",
            {
                "sumpy_knl": _directional(2),
                "symmetry_source_direction": [0.6, -0.8],
                "kernel_extra_kwargs": {"n": np.array([0.6, -0.8])},
            },
        ),
    ],
)
def test_duffy_records_and_requests(
    fp64_queue, tmp_path, caplog, kernel_type, kwargs
):
    cfg = _fast_cfg()
    with _manager(tmp_path) as mgr:
        # an explicit request builds by Duffy quadrature, here and for any
        # request with a build_config
        duffy, _ = mgr.get_table(
            2, kernel_type, 1, queue=fp64_queue, build_config=cfg, **kwargs
        )
        assert duffy.build_method == "DuffyRadial"
        assert _slot(mgr, 2, kernel_type, 1)[0] == "DuffyRadial"
    if "kernel_extra_kwargs" not in kwargs:
        with _manager(tmp_path, read_only=True) as mgr:
            with pytest.warns(RuntimeWarning, match="Duffy quadrature"):
                served, _ = mgr.get_table(2, kernel_type, 1, **kwargs)
            assert served.build_method == "DuffyRadial"
    with _manager(tmp_path) as mgr:
        # the automatic builder replaces the Duffy record once
        with caplog.at_level(logging.WARNING):
            table, recomputed = mgr.get_table(2, kernel_type, 1, **kwargs)
        assert recomputed is True
        assert "recipe build" in caplog.text
        assert table.provenance_method == "recipe"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, recomputed = mgr.get_table(2, kernel_type, 1, **kwargs)
        assert recomputed is False
        # and an explicit Duffy build leaves the new record in place
        duffy, _ = mgr.get_table(
            2,
            kernel_type,
            1,
            queue=fp64_queue,
            builder="duffy",
            build_config=cfg,
            **kwargs,
        )
        assert duffy.build_method == "DuffyRadial"
        assert _slot(mgr, 2, kernel_type, 1)[1]["provenance_method"] == "recipe"


def test_a_registered_base_table_is_neither_used_nor_replaced(tmp_path):
    foreign, _ = build_identity_table(2, "Laplace-Dx", 2)
    ids, values = foreign.get_reduced_table_data()
    foreign.set_reduced_table_data(ids, 2.0 * values)
    with _manager(tmp_path) as mgr:
        mgr.register_external_table(
            2, "Laplace-Dx", 2, foreign, provenance={"method": "by-hand"}
        )
        table, _ = mgr.get_table(2, "Laplace-SrcDx", 2)
        np.testing.assert_array_equal(table.get_reduced_table_data()[1], -values)
        assert _slot(mgr, 2, "Laplace-Dx", 2)[1]["provenance_method"] == "by-hand"


def test_a_base_registered_after_the_check_is_not_used(tmp_path, monkeypatch):
    foreign, _ = build_identity_table(2, "Laplace-Dx", 2)
    ids, values = foreign.get_reduced_table_data()
    foreign.set_reduced_table_data(ids, 2.0 * values)
    with _manager(tmp_path) as mgr:
        check = mgr._record_build_method

        def register_after_check(req):
            found = check(req)
            if req.kernel_type == "Laplace-Dx" and not found[0]:
                mgr.register_external_table(
                    2, "Laplace-Dx", 2, foreign, provenance={"method": "by-hand"}
                )
                monkeypatch.undo()
            return found

        monkeypatch.setattr(mgr, "_record_build_method", register_after_check)
        table, _ = mgr.get_table(2, "Laplace-SrcDx", 2)
        np.testing.assert_array_equal(table.get_reduced_table_data()[1], -values)
        assert table.provenance_base0_method == "identity"
        assert _slot(mgr, 2, "Laplace-Dx", 2)[1]["provenance_method"] == "by-hand"


def test_a_recipe_record_is_refused_to_a_kernel_without_a_recipe(
    fp64_queue, tmp_path
):
    mixed = AxisTargetDerivative(0, _source(2, 0))
    assert find_recipe(mixed) is None
    with _manager(tmp_path) as mgr:
        mgr.get_table(2, "mine", 1, sumpy_knl=_source(2, 0))
        # the 3D derivative has the same recipe, for tables of its own dimension
        for other in (mixed, _source(3, 0)):
            with pytest.raises(KeyError, match="another kernel"):
                mgr.load_saved_table(2, "mine", 1, sumpy_knl=other)
        # a rebuild, which Duffy quadrature refuses for this kernel
        with pytest.raises(ValueError, match="mixed source/target derivatives"):
            mgr.get_table(2, "mine", 1, queue=fp64_queue, sumpy_knl=mixed)
        # the kernel it was assembled for, and a request by name, still load it
        for kwargs in ({"sumpy_knl": _source(2, 0)}, {}):
            table = mgr.load_saved_table(2, "mine", 1, **kwargs)
            assert table.provenance_method == "recipe"
    with (
        _manager(tmp_path, read_only=True) as mgr,
        pytest.raises((KeyError, RuntimeError)),
    ):
        mgr.get_table(2, "mine", 1, sumpy_knl=mixed)


@pytest.mark.parametrize("family", BASES)
def test_volume_potential_source_gets_source_derivatives_by_recipe(
    fp64_queue, tmp_path, family
):
    from volumential import VolumePotentialSource, create_array_context

    source = VolumePotentialSource.from_box(
        create_array_context(fp64_queue),
        q_order=2,
        nlevels=2,
        dim=2,
        table_cache_path=tmp_path / "source.sqlite",
    )
    knl = _source(2, 1, family)
    table = source._get_table_for_kernel(knl, {}, fp64_queue)
    assert table.provenance_method == "recipe"
    assert table.provenance_base0_kernel_type == f"{family}-Dy"
    # the slot such a source has always used, which an older cache may hold
    assert _slot(source.table_manager, 2, repr(knl), 2) is not None


# }}}
