"""Tests that the tanh-sinh radial Duffy rules agree with the adaptive
triangle/box baselines on singular integrands, that the radial node set of
the mpmath ``"tanh-sinh"`` rule is the whole rule of its level, and that the
table manager rebuilds the tables cached from its old node set.
"""

import json
import math
import warnings

import numpy as np
import pytest

import volumential.singular_integral_2d as squad
from volumential.singular_integral_2d import (
    box_quad,
    box_quad_duffy_radial,
    box_quad_duffy_radial_nd,
)


def test_radial_duffy_quadrature_matches_adaptive_box_baseline():
    cases = [
        lambda x, y: np.log(np.sqrt(x * x + y * y)),
        lambda x, y: 1.0 / np.sqrt(x * x + y * y),
        lambda x, y: math.exp(x - 0.3 * y) / np.sqrt(x * x + y * y),
    ]

    for func in cases:
        baseline, _ = box_quad_duffy_radial(
            func, 0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
            radial_rule="adaptive", deg_theta=20,
        )
        val, _ = box_quad_duffy_radial(
            func, 0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
            radial_rule="tanh-sinh-fast", deg_theta=20, radial_quad_order=61,
        )
        assert abs(val - baseline) / max(1.0, abs(baseline)) < 1e-10


def test_radial_duffy_exact_unit_square_integrals():
    # Exact: int_{[0,1]^2} 1/r dx dy = 2 * arcsinh(1)
    exact_inv_r = 2.0 * math.asinh(1.0)
    val, _ = box_quad_duffy_radial(
        lambda x, y: 1.0 / np.sqrt(x * x + y * y),
        0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
        radial_rule="tanh-sinh-fast", deg_theta=20, radial_quad_order=61,
    )
    assert abs(val - exact_inv_r) < 1e-13

    # Exact: int_{[0,1]^2} log(r) dx dy = (pi/2 - 3 + log(2)) / 2
    exact_log_r = 0.5 * (0.5 * math.pi - 3.0 + math.log(2.0))
    val_log, _ = box_quad(
        lambda x, y: np.log(np.sqrt(x * x + y * y)),
        0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
    )
    assert abs(val_log - exact_log_r) < 1e-13


@pytest.mark.parametrize(
    ("radial_rule", "radial_quad_order"),
    [("tanh-sinh-fast", 61), ("tanh-sinh", 20)],
)
def test_radial_duffy_3d_smoke_matches_adaptive_baseline(
        radial_rule, radial_quad_order):
    """The 3D rule takes its radial nodes from the node set, for either
    tanh-sinh rule."""
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
    singular_point = (0.0, 0.0, 0.0)

    def func(x, y, z):
        return 1.0 / np.sqrt(x * x + y * y + z * z)

    from volumential.singular_integral_2d import box_quad_duffy_radial_nd

    baseline, _ = box_quad_duffy_radial_nd(
        func,
        bounds,
        singular_point,
        radial_rule="adaptive",
        deg_regular=10,
        radial_quad_order=31,
    )
    fast, _ = box_quad_duffy_radial_nd(
        func,
        bounds,
        singular_point,
        radial_rule=radial_rule,
        deg_regular=10,
        radial_quad_order=radial_quad_order,
    )

    assert abs(fast - baseline) / max(1.0, abs(baseline)) < 1e-6


def _log_r(x, y):
    return np.log(np.sqrt(x * x + y * y))


def _complex_log_r(x, y):
    return (1.0 - 2.0j) * _log_r(x, y)


@pytest.mark.parametrize("radial_rule", ["tanh-sinh-fast", "tanh-sinh", "adaptive"])
def test_radial_duffy_keeps_the_imaginary_part(radial_rule):
    """A complex integrand integrates to a complex value (#180).

    Every radial rule used to call ``float()`` on each integrand value, which
    keeps the real part: a complex kernel lost its imaginary part with only a
    ``ComplexWarning`` to show for it.
    """
    box = (0.0, 1.0, 0.0, 1.0)
    rule = {
        "radial_rule": radial_rule,
        "deg_theta": 8,
        "radial_quad_order": 61,
        "mp_dps": 20,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        real_val, _ = box_quad_duffy_radial(_log_r, *box, (0.0, 0.0), **rule)
        complex_val, _ = box_quad_duffy_radial(_complex_log_r, *box, (0.0, 0.0), **rule)

    assert not np.iscomplexobj(real_val)
    assert np.iscomplexobj(complex_val)
    # not bitwise: the adaptive rules may stop at another order for the
    # complex iterate, whose absolute change is sqrt(5) times larger
    assert abs(complex_val - (1.0 - 2.0j) * real_val) <= 1e-10 * abs(real_val)


def test_box_quad_keeps_the_imaginary_part():
    """:func:`box_quad` cast the integrand to ``float`` the same way."""
    box = (0.0, 1.0, 0.0, 1.0)
    singular_point = (0.3, 0.4)

    def real_func(x, y):
        return _log_r(x - singular_point[0], y - singular_point[1])

    def complex_func(x, y):
        return (1.0 - 2.0j) * real_func(x, y)

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        real_val, _ = box_quad(real_func, *box, singular_point, vec_func=False)
        complex_val, _ = box_quad(complex_func, *box, singular_point, vec_func=False)

    assert np.iscomplexobj(complex_val)
    # within the rule's default tolerance, for the reason given above
    assert abs(complex_val - (1.0 - 2.0j) * real_val) <= 1e-6 * abs(real_val)


# {{{ the radial node set of the mpmath "tanh-sinh" rule

def _closed_form_tanh_sinh_unit_rule(t, h):
    """The tanh-sinh rule of step *h* at *t*, mapped to ``[0, 1]``, in double
    precision: ``rho = (1 + tanh(u)) / 2`` and ``h / 2 * dx/dt`` with
    ``u = pi/2 sinh t``, written so that neither end loses digits."""
    u = 0.5 * np.pi * np.sinh(t)
    rho = 1.0 / (1.0 + np.exp(-2.0 * u))
    e = np.exp(-2.0 * np.abs(u))
    sech2 = 4.0 * e / (1.0 + e) ** 2
    weight = 0.5 * h * 0.5 * np.pi * np.cosh(t) * sech2
    return rho, weight


@pytest.mark.parametrize("radial_quad_order", [20, 61])
def test_mpmath_tanh_sinh_node_set_is_the_whole_rule_of_its_level(
        radial_quad_order):
    """Every multiple of the step ``2**-level`` in ``t`` is a node, once, with
    the step in its weight.

    mpmath's ``TanhSinh.calc_nodes(level)`` returns only the nodes that
    level adds to the level below, without the step in the weights; the
    node set used to be that one level.
    """
    level = max(3, radial_quad_order // 5)
    h = 2.0 ** -level
    nodes, weights = squad._duffy_radial_nodes_weights(
        "tanh-sinh", radial_quad_order, 50
    )

    assert nodes[0] > 0.0
    assert nodes[-1] < 1.0
    # next to 1 the steps of a fine level round to the same double
    assert np.all(np.diff(nodes) >= 0)

    # t = 0 is a node, once
    (center,) = np.flatnonzero(nodes == 0.5)

    # Left of it, back to t and to the step count j of t = j h.  rho keeps
    # its relative accuracy there, down to the last nodes, where mpmath's
    # 1 + x has lost digits (1e-53 against an absolute 1e-56 at 50 digits).
    left = nodes[:center]
    assert np.all(np.diff(left) > 0)
    t_left = np.arcsinh((np.log(left) - np.log1p(-left)) / np.pi)
    j_left = np.rint(t_left / h)
    assert np.max(np.abs(t_left / h - j_left)) < 0.1
    np.testing.assert_array_equal(j_left, np.arange(j_left[0], 0))

    # Right of it the same steps, down to t = 3 (1 - rho = 2e-14 there):
    # nodes that round to 1 are dropped, so the right end stops earlier.
    n_right = len(nodes) - center - 1
    assert 3 / h <= n_right <= center
    j = np.concatenate([j_left, np.arange(0, n_right + 1)])

    rho, weight = _closed_form_tanh_sinh_unit_rule(j * h, h)
    accurate = nodes > 1e-40
    np.testing.assert_allclose(nodes[accurate], rho[accurate], rtol=1e-13, atol=0)
    np.testing.assert_allclose(weights, weight, rtol=1e-12, atol=0)
    # x and -x carry the same weight from mpmath
    np.testing.assert_array_equal(
        weights[center + 1:], weights[center - 1::-1][:n_right]
    )


@pytest.mark.parametrize("radial_quad_order", [20, 61])
def test_mpmath_tanh_sinh_weights_sum_to_one(radial_quad_order):
    """They summed to ``2**(level - 1)``: 2048 at order 61."""
    nodes, weights = squad._duffy_radial_nodes_weights(
        "tanh-sinh", radial_quad_order, 50
    )
    assert abs(math.fsum(weights) - 1.0) < 1e-14
    assert np.all(weights > 0)
    assert np.all((nodes > 0) & (nodes < 1))


def test_mpmath_tanh_sinh_refuses_a_level_it_cannot_hold():
    """Order 141 is level 28, about two billion nodes."""
    with pytest.raises(ValueError, match="tanh-sinh-fast"):
        squad._duffy_radial_nodes_weights("tanh-sinh", 141, 50)

    # the highest level built
    max_order = 5 * squad._MPMATH_TANH_SINH_MAX_LEVEL + 4
    with pytest.raises(ValueError, match="level 17"):
        squad._duffy_radial_nodes_weights("tanh-sinh", max_order + 1, 50)

    # the node estimate of a level above 1020 is no float
    with pytest.raises(ValueError, match=r"about 2\*\*1024 nodes"):
        squad._duffy_radial_nodes_weights("tanh-sinh", 5105, 50)


def test_mpmath_tanh_sinh_builds_the_highest_level(monkeypatch):
    """Order 84 is level 16, the highest one built.  The rule is stubbed:
    the real one has about half a million nodes."""
    calls = []

    def unit_rule(level, mp_dps):
        calls.append((level, mp_dps))
        return np.array([0.5]), np.array([1.0])

    monkeypatch.setattr(squad, "_mpmath_tanh_sinh_unit_rule", unit_rule)

    max_order = 5 * squad._MPMATH_TANH_SINH_MAX_LEVEL + 4
    assert max_order == 84
    nodes, weights = squad._duffy_radial_nodes_weights("tanh-sinh", max_order, 50)
    assert calls == [(squad._MPMATH_TANH_SINH_MAX_LEVEL, 50)]
    assert nodes.tolist() == [0.5]
    assert weights.tolist() == [1.0]


def test_mpmath_tanh_sinh_rule_ignores_the_global_precision(monkeypatch):
    """The rule is cached under its precision, so it must not be computed at
    the precision another thread sets on ``mpmath.mp`` meanwhile."""
    import mpmath

    unit_rule = squad._mpmath_tanh_sinh_unit_rule
    calc_nodes = mpmath.calculus.quadrature.TanhSinh.calc_nodes
    global_dps = mpmath.mp.dps

    def calc_nodes_while_another_thread_sets_dps(self, *args, **kwargs):
        mpmath.mp.dps = 5
        return calc_nodes(self, *args, **kwargs)

    try:
        # the rule leaves the global precision alone
        unit_rule.cache_clear()
        mpmath.mp.dps = 15
        right = unit_rule(4, 50)
        assert mpmath.mp.dps == 15

        unit_rule.cache_clear()
        monkeypatch.setattr(
            mpmath.calculus.quadrature.TanhSinh,
            "calc_nodes",
            calc_nodes_while_another_thread_sets_dps,
        )
        raced = unit_rule(4, 50)
    finally:
        monkeypatch.undo()
        mpmath.mp.dps = global_dps
        unit_rule.cache_clear()

    np.testing.assert_array_equal(raced[0], right[0])
    np.testing.assert_array_equal(raced[1], right[1])


@pytest.mark.parametrize("radial_quad_order", [20, 61])
@pytest.mark.parametrize(
    ("integrand", "exact"),
    [
        (lambda x: x ** -0.5, 2.0),
        (lambda x: np.ones_like(x), 1.0),
        (lambda x: x ** 5, 1.0 / 6.0),
    ],
    ids=["x^-1/2", "x^0", "x^5"],
)
def test_mpmath_tanh_sinh_integrates_on_the_unit_interval(
        radial_quad_order, integrand, exact):
    nodes, weights = squad._duffy_radial_nodes_weights(
        "tanh-sinh", radial_quad_order, 50
    )
    value = math.fsum(weights * integrand(nodes))
    assert abs(value - exact) <= 1e-12 * abs(exact)


def test_mpmath_tanh_sinh_node_set_is_not_shared_state():
    """The rule is cached; a caller that writes into its arrays must not
    change what the next caller gets."""
    nodes, weights = squad._duffy_radial_nodes_weights("tanh-sinh", 20, 50)
    nodes[:] = 0.0
    weights[:] = 0.0
    nodes, weights = squad._duffy_radial_nodes_weights("tanh-sinh", 20, 50)
    assert abs(math.fsum(weights) - 1.0) < 1e-14

# }}}


# {{{ batched tables from the node set

def _fp64_queue_or_skip():
    import pyopencl as cl

    try:
        from _opencl_test_utils import create_fp64_context_or_skip
    except ImportError:
        from test._opencl_test_utils import create_fp64_context_or_skip

    return cl.CommandQueue(create_fp64_context_or_skip())


#: The two rules at orders where each is converged: level 4 of the mpmath
#: rule (step 1/16) and 61 steps of 1/sqrt(61) for the double-precision one.
_RULE_ORDERS = {"tanh-sinh": 20, "tanh-sinh-fast": 61}


def _batched_laplace_2d_entries(queue, radial_rule, q_order):
    from sumpy.kernel import LaplaceKernel

    import volumential.nearfield_potential_table as npt

    knl = LaplaceKernel(2)
    table = npt.NearFieldInteractionTable(
        quad_order=q_order,
        dim=2,
        build_method="DuffyRadial",
        kernel_func=npt.sumpy_kernel_to_lambda(knl),
        kernel_type="log",
        sumpy_kernel=knl,
        progress_bar=False,
    )
    table.build_table_via_duffy_radial(
        queue=queue,
        build_config=npt.DuffyBuildConfig(
            radial_rule=radial_rule,
            regular_quad_order=20,
            radial_quad_order=_RULE_ORDERS[radial_rule],
        ),
    )
    assert table.build_routing == "batched"
    entry_ids = table._get_invariant_entry_info()["entry_ids"]
    return np.array([table.get_entry_data(int(i)) for i in entry_ids])


def test_batched_laplace_2d_table_agrees_between_the_tanh_sinh_rules():
    """The batched builder took the old node set, so its table was 2**3
    times too large at level 4; the two rules now give the same table."""
    queue = _fp64_queue_or_skip()

    mpmath_rule = _batched_laplace_2d_entries(queue, "tanh-sinh", 2)
    double_rule = _batched_laplace_2d_entries(queue, "tanh-sinh-fast", 2)

    assert mpmath_rule.shape == double_rule.shape
    assert np.all(np.isfinite(mpmath_rule))
    scale = np.max(np.abs(double_rule))
    assert scale > 0
    assert np.max(np.abs(mpmath_rule - double_rule)) <= 1e-11 * scale

# }}}


# {{{ cached tables from the old node set

def _rewrite_builder_revision(cache_file, revision):
    """Record *revision* in the payload of every row of *cache_file*."""
    import sqlite3
    from contextlib import closing
    from io import BytesIO

    from volumential.table_manager import _deserialize_table_payload

    with closing(sqlite3.connect(str(cache_file))) as conn, conn:
        rows = conn.execute(
            "SELECT rowid, payload FROM nearfield_cache"
        ).fetchall()
        assert rows
        for rowid, blob in rows:
            payload = _deserialize_table_payload(blob)
            payload["builder_revision"] = np.array([revision], dtype=np.int64)
            with BytesIO() as f:
                np.savez(f, **payload)
                conn.execute(
                    "UPDATE nearfield_cache SET payload=? WHERE rowid=?",
                    (f.getvalue(), rowid),
                )


def _assert_same_entries(table, entries):
    """A rebuild on the same device: the same entries up to roundoff."""
    loaded = np.array(table.get_reduced_table_data()[1])
    assert loaded.shape == entries.shape
    scale = np.max(np.abs(entries))
    assert np.max(np.abs(loaded - entries)) <= 1e-13 * scale


@pytest.mark.parametrize(
    ("radial_rule", "stale"),
    [("tanh-sinh", True), ("tanh-sinh-fast", False)],
)
def test_a_revision_1_table_is_rebuilt_only_for_the_tanh_sinh_rule(
        tmp_path, caplog, radial_rule, stale):
    import volumential.nearfield_potential_table as npt
    from volumential.table_manager import NearFieldInteractionTableManager

    queue = _fp64_queue_or_skip()
    cache_file = tmp_path / f"nft-{radial_rule}.sqlite"
    build_config = npt.DuffyBuildConfig(
        radial_rule=radial_rule,
        regular_quad_order=8,
        radial_quad_order=_RULE_ORDERS[radial_rule],
    )

    def get(**kwargs):
        with NearFieldInteractionTableManager(
            str(cache_file), progress_bar=False
        ) as table_manager:
            return table_manager.get_table(
                2, "Laplace", q_order=1, queue=queue, **kwargs
            )

    built, is_recomputed = get(build_config=build_config)
    assert is_recomputed
    assert built.build_routing == "batched"
    assert built.builder_revision == npt.DUFFY_BUILDER_REVISION == 2
    right = np.array(built.get_reduced_table_data()[1])

    _rewrite_builder_revision(cache_file, 1)

    caplog.clear()
    loaded, is_recomputed = get(build_config=build_config)
    assert is_recomputed == stale
    assert ("old node set" in caplog.text) == stale
    _assert_same_entries(loaded, right)

    if stale:
        # the rebuilt table records the revision, and loads from now on
        assert loaded.builder_revision == npt.DUFFY_BUILDER_REVISION
        loaded, is_recomputed = get()
        assert not is_recomputed

        # A request without a build config loads whatever the slot holds;
        # an old table found that way is rebuilt with the cached config.
        _rewrite_builder_revision(cache_file, 1)
        loaded, is_recomputed = get()
        assert is_recomputed
        assert loaded.builder_revision == npt.DUFFY_BUILDER_REVISION
        _assert_same_entries(loaded, right)
    else:
        assert loaded.builder_revision == 1


def _build_config_json(**kwargs):
    import dataclasses

    from volumential.nearfield_potential_table import DuffyBuildConfig

    return json.dumps(
        dataclasses.asdict(DuffyBuildConfig(**kwargs)),
        sort_keys=True,
        separators=(",", ":"),
    )


#: A batched 2D build with the "tanh-sinh" rule at builder revision 1.  Each
#: case below changes one input, or two.
_PRE_FIX_TANH_SINH_BUILD = {
    "dim": 2,
    "build_method": "DuffyRadial",
    "routing": "batched",
    "revision": 1,
    "kwargs": {"build_config_json": _build_config_json(radial_rule="tanh-sinh")},
}


@pytest.mark.parametrize(
    ("change", "stale"),
    [
        ({}, True),
        ({"revision": None}, True),
        ({"revision": 0}, True),
        ({"revision": 2}, False),
        ({"revision": 3}, False),
        # the 2D scalar builder integrates with mpmath.quadts
        ({"routing": "scalar"}, False),
        ({"routing": "scalar-fallback"}, False),
        ({"routing": "scalar-adaptive"}, False),
        # a payload written before routings were recorded, or a damaged one
        ({"routing": None}, True),
        ({"routing": "BATCHED"}, True),
        # the scalar builder takes the node set in 1D and 3D
        ({"dim": 3}, True),
        ({"dim": 3, "routing": "scalar"}, True),
        ({"dim": 3, "routing": "scalar-fallback"}, True),
        ({"dim": 1, "routing": "scalar"}, True),
        ({"dim": 3, "revision": 2}, False),
        # a legacy row records no build method
        ({"build_method": None}, True),
        ({"build_method": "ExternalAssembly"}, False),
        # the other rules
        ({"kwargs": {"build_config_json": _build_config_json()}}, False),
        ({"kwargs": {"build_config_json": _build_config_json(
            radial_rule="adaptive")}}, False),
        # no build config: the default rule
        ({"kwargs": {}}, False),
        ({"kwargs": {"build_config_fingerprint": _build_config_json(
            radial_rule="tanh-sinh")}}, True),
        # a row from when the manager took the Duffy knobs one by one
        ({"kwargs": {"radial_rule": "tanh-sinh"}}, True),
        ({"kwargs": {"radial_rule": "tanh-sinh-fast"}}, False),
        # a build config that cannot be read says nothing
        ({"kwargs": {"build_config_json": "{not json"}}, False),
        ({"kwargs": {"build_config_json": "{not json",
                     "build_config_fingerprint": "[]"}}, False),
        # unless its other copy can
        ({"kwargs": {"build_config_json": "{not json",
                     "build_config_fingerprint": _build_config_json(
                         radial_rule="tanh-sinh")}}, True),
        ({"kwargs": {"build_config_json": "[]",
                     "build_config_fingerprint": _build_config_json(
                         radial_rule="tanh-sinh")}}, True),
        ({"kwargs": {"build_config_json": "{not json",
                     "build_config_fingerprint": _build_config_json()}}, False),
    ],
)
def test_which_cached_tables_predate_the_tanh_sinh_fix(change, stale):
    from types import SimpleNamespace

    from volumential.table_manager import (
        TableRequest,
        _stale_tanh_sinh_node_set_build,
    )

    inputs = {**_PRE_FIX_TANH_SINH_BUILD, **change}
    table = SimpleNamespace(
        build_routing=inputs["routing"],
        builder_revision=inputs["revision"],
    )
    reason = _stale_tanh_sinh_node_set_build(
        table,
        TableRequest.from_args(inputs["dim"], "Laplace", 1, 0),
        inputs["build_method"],
        inputs["kwargs"],
    )

    if stale:
        assert reason is not None
        assert "old node set" in reason
        assert "discarding the cached data" in reason
    else:
        assert reason is None


@pytest.mark.parametrize(
    ("loaded_kwargs", "expected"),
    [
        # what the manager writes
        ({"build_config_json": _build_config_json(radial_rule="tanh-sinh"),
          "build_config_fingerprint": _build_config_json(
              radial_rule="tanh-sinh")},
         {"radial_rule": "tanh-sinh"}),
        # one copy unreadable: the other one
        ({"build_config_json": "{not json",
          "build_config_fingerprint": _build_config_json(
              radial_rule="tanh-sinh", radial_quad_order=40)},
         {"radial_rule": "tanh-sinh", "radial_quad_order": 40}),
        ({"build_config_json": '{"no_such_knob": 1}',
          "build_config_fingerprint": _build_config_json(
              radial_rule="tanh-sinh")},
         {"radial_rule": "tanh-sinh"}),
        # neither copy readable: no build config
        ({"build_config_json": "{not json",
          "build_config_fingerprint": "[]"},
         None),
        # a row from when the manager took the Duffy knobs one by one
        ({"radial_rule": "tanh-sinh"}, {"radial_rule": "tanh-sinh"}),
        ({"radial_rule": "tanh-sinh", "radial_quad_order": 40, "lam": 1.0},
         {"radial_rule": "tanh-sinh", "radial_quad_order": 40}),
        # deg_theta, the old name of the regular order, wins as it did
        ({"radial_rule": "tanh-sinh", "deg_theta": 30},
         {"radial_rule": "tanh-sinh", "regular_quad_order": 30}),
        ({"radial_rule": "tanh-sinh", "regular_quad_order": 25,
          "deg_theta": 30},
         {"radial_rule": "tanh-sinh", "regular_quad_order": 30}),
        ({"radial_rule": "tanh-sinh", "regular_quad_order": 25,
          "deg_theta": None},
         {"radial_rule": "tanh-sinh", "regular_quad_order": 25}),
        # no build config at all
        ({}, None),
        ({"lam": 1.0}, None),
    ],
)
def test_a_rebuild_keeps_the_cached_build_config(
        tmp_path, monkeypatch, loaded_kwargs, expected):
    import volumential.nearfield_potential_table as npt
    from volumential.table_manager import (
        NearFieldInteractionTableManager,
        TableRequest,
    )

    with NearFieldInteractionTableManager(
        str(tmp_path / "nft.sqlite"), progress_bar=False
    ) as table_manager:
        monkeypatch.setattr(
            table_manager,
            "_load_record_kwargs",
            lambda table_request: dict(loaded_kwargs),
        )
        recompute_kwargs = table_manager._kwargs_with_cached_build_config(
            TableRequest.from_args(2, "Laplace", 1, 0), {"lam": 1.0}
        )

    if expected is None:
        assert recompute_kwargs == {"lam": 1.0}
    else:
        assert recompute_kwargs == {
            "lam": 1.0,
            "build_config": npt.DuffyBuildConfig(**expected),
        }

# }}}

# vim: foldmethod=marker
