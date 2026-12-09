"""Tests for the volume FMM driver.

This module covers the queue-free guards and helpers in
:mod:`volumential.volume_fmm` and :mod:`volumential.expansion_wrangler_fpnd`
(source-field normalization, interpolation-target coverage, coincident
source/target detection, list-1 scaling policy), and the end-to-end 2D/3D
Laplace, Helmholtz and Yukawa runs -- including the Helmholtz/Laplace
split path, whose results are compared against the corresponding
non-split runs.

The runs that need an fp64 device build their context with
``create_fp64_context_or_skip`` instead of taking ``ctx_factory``.  Apart from
a few cheap guard checks they are marked ``full_accuracy`` and only run under
``pytest --full-accuracy``: the convergence and PDE-residual regressions and
the split-versus-nonsplit checks together take tens of minutes on a CPU
device, which the pull-request suite cannot afford.
"""

__copyright__ = "Copyright (C) 2017 - 2018 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import logging
import os
import sys
from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array

import volumential.meshgen as mg


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


logger = logging.getLogger(__name__)


class _FakeDeviceArray:
    def __init__(self, ary):
        self._ary = np.asarray(ary)

    def get(self, queue=None):
        return self._ary


class _FakeQueueAwareArray:
    def __init__(self, ary):
        self._ary = np.asarray(ary)
        self.size = self._ary.size

    def with_queue(self, queue):
        return self

    def get(self, queue=None):
        return self._ary


def test_interpolation_target_coverage_avoids_pyopencl_reduction(monkeypatch):
    from volumential.volume_fmm import _ensure_interpolation_target_coverage

    def _fail_min(*args, **kwargs):
        raise AssertionError("cl.array.min should not be called")

    monkeypatch.setattr(cl.array, "min", _fail_min)

    _ensure_interpolation_target_coverage(_FakeQueueAwareArray([1, 2, 3]), queue=None)


def test_interpolation_target_coverage_reports_missing_targets():
    from volumential.volume_fmm import _ensure_interpolation_target_coverage

    with pytest.raises(
        ValueError,
        match=r"interpolation did not cover all targets \(2 targets missed by interpolation lookup\)",
    ):
        _ensure_interpolation_target_coverage(
            _FakeQueueAwareArray([1, 0, -1, 4]),
            queue=None,
        )


def test_volume_fmm_loopy_interpolation_uses_shared_barycentric_weights():
    from volumential import lagrange
    from volumential.volume_fmm import compute_barycentric_lagrange_params

    q_order = 16
    nodes, weights = compute_barycentric_lagrange_params(q_order)

    np.testing.assert_allclose(
        weights,
        lagrange.barycentric_lagrange_weights(nodes),
        rtol=0.0,
        atol=0.0,
    )

    values = lagrange.evaluate_lagrange_basis_1d(nodes, 7, nodes, weights=weights)
    expected = np.zeros(q_order)
    expected[7] = 1.0
    np.testing.assert_array_equal(values, expected)


def test_barycentric_interp_matrix_is_exact_at_source_nodes():
    from volumential.expansion_wrangler_fpnd import _barycentric_interp_matrix

    source_nodes = np.polynomial.legendre.leggauss(16)[0]
    source_nodes = 0.5 * (source_nodes + 1.0)

    interp = _barycentric_interp_matrix(source_nodes, source_nodes)

    np.testing.assert_allclose(interp, np.eye(source_nodes.size), rtol=0.0, atol=0.0)


def test_barycentric_interp_matrix_matches_shared_near_node_behavior():
    from volumential import lagrange
    from volumential.expansion_wrangler_fpnd import _barycentric_interp_matrix

    source_nodes = np.polynomial.legendre.leggauss(16)[0]
    source_nodes = 0.5 * (source_nodes + 1.0)
    target_node = np.nextafter(source_nodes[7], source_nodes[8])

    interp = _barycentric_interp_matrix(source_nodes, np.array([target_node]))
    expected = np.array(
        [
            lagrange.evaluate_lagrange_basis_1d(source_nodes, i, target_node)
            for i in range(source_nodes.size)
        ]
    )

    np.testing.assert_allclose(interp[0], expected, rtol=1.0e-14, atol=1.0e-14)


def test_list1_gallery_includes_mixed_source_levels():
    from volumential.list1_gallery import generate_interactions

    interactions = generate_interactions(2)
    source_radii = {float(sbox.radius) for _, sbox in interactions}

    assert len(interactions) > 0
    assert len(source_radii) > 1


def test_validate_table_box_particle_layout_accepts_q_order_layout():
    from volumential.expansion_wrangler_fpnd import (
        _validate_table_box_particle_layout,
    )

    tree = SimpleNamespace(
        box_target_counts_nonchild=_FakeDeviceArray(np.array([16, 0, 16, 16]))
    )

    _validate_table_box_particle_layout(
        queue=None,
        tree=tree,
        target_boxes=np.array([0, 2], dtype=np.int32),
        source_boxes=np.array([0, 2, 3], dtype=np.int32),
        n_q_points=16,
    )


def test_validate_table_box_particle_layout_rejects_non_q_order_layout():
    from volumential.expansion_wrangler_fpnd import (
        _validate_table_box_particle_layout,
    )

    tree = SimpleNamespace(
        box_target_counts_nonchild=_FakeDeviceArray(np.array([16, 24, 16, 31]))
    )

    with pytest.raises(ValueError, match="requires exactly 16 quadrature points"):
        _validate_table_box_particle_layout(
            queue=None,
            tree=tree,
            target_boxes=np.array([0, 1], dtype=np.int32),
            source_boxes=np.array([0, 3], dtype=np.int32),
            n_q_points=16,
        )


def test_validate_table_box_particle_layout_cached_reuses_result(monkeypatch):
    import volumential.expansion_wrangler_fpnd as wrangler_mod

    calls = []

    def _fake_validate(queue, tree, target_boxes, source_boxes, n_q_points):
        calls.append((id(target_boxes), id(source_boxes), int(n_q_points)))

    monkeypatch.setattr(
        wrangler_mod, "_validate_table_box_particle_layout", _fake_validate
    )

    target_boxes = np.array([0, 1], dtype=np.int32)
    source_boxes = np.array([1, 2, 3], dtype=np.int32)
    cache = set()

    wrangler_mod._validate_table_box_particle_layout_cached(
        queue=None,
        tree=object(),
        target_boxes=target_boxes,
        source_boxes=source_boxes,
        n_q_points=16,
        validation_cache=cache,
    )
    wrangler_mod._validate_table_box_particle_layout_cached(
        queue=None,
        tree=object(),
        target_boxes=target_boxes,
        source_boxes=source_boxes,
        n_q_points=16,
        validation_cache=cache,
    )

    assert len(calls) == 1


def test_validate_table_box_particle_layout_cached_separates_q_order(monkeypatch):
    import volumential.expansion_wrangler_fpnd as wrangler_mod

    calls = []

    def _fake_validate(queue, tree, target_boxes, source_boxes, n_q_points):
        calls.append(int(n_q_points))

    monkeypatch.setattr(
        wrangler_mod, "_validate_table_box_particle_layout", _fake_validate
    )

    target_boxes = np.array([0], dtype=np.int32)
    source_boxes = np.array([0], dtype=np.int32)
    cache = set()

    wrangler_mod._validate_table_box_particle_layout_cached(
        queue=None,
        tree=object(),
        target_boxes=target_boxes,
        source_boxes=source_boxes,
        n_q_points=16,
        validation_cache=cache,
    )
    wrangler_mod._validate_table_box_particle_layout_cached(
        queue=None,
        tree=object(),
        target_boxes=target_boxes,
        source_boxes=source_boxes,
        n_q_points=25,
        validation_cache=cache,
    )

    assert calls == [16, 25]


def test_autobuild_split_source_levels_uses_base_table_levels():
    import volumential.expansion_wrangler_fpnd as wrangler_mod

    wrangler = wrangler_mod.FPNDExpansionWrangler.__new__(
        wrangler_mod.FPNDExpansionWrangler
    )
    wrangler.queue = None
    wrangler.table_starting_level = 0
    fake_tree = SimpleNamespace(
        box_source_counts_nonchild=_FakeDeviceArray(np.array([0, 0, 16, 16])),
        box_levels=_FakeDeviceArray(np.array([0, 1, 2, 3])),
        nlevels=4,
    )
    wrangler.traversal = SimpleNamespace(tree=fake_tree)

    base_tables = [
        SimpleNamespace(source_box_level=0),
        SimpleNamespace(source_box_level=2),
        SimpleNamespace(source_box_level=2),
    ]

    power_levels = wrangler._autobuild_helmholtz_split_source_box_levels(
        base_tables,
        [("power", 1)],
    )
    assert power_levels == [0, 2]

    power_log_levels = wrangler._autobuild_helmholtz_split_source_box_levels(
        base_tables,
        [("power_log", 2)],
    )
    assert power_log_levels == [0, 2]

    wrangler.table_starting_level = -1
    inferred_tables = [SimpleNamespace(source_box_level=None)]
    inferred_levels = wrangler._autobuild_helmholtz_split_source_box_levels(
        inferred_tables,
        [("power_log", 2)],
    )
    assert inferred_levels == [-1]


def test_helmholtz_split_table_beta_mode_eagerly_requires_power_tables():
    from volumential.expansion_wrangler_fpnd import FPNDExpansionWrangler

    wrangler = FPNDExpansionWrangler.__new__(FPNDExpansionWrangler)
    wrangler.helmholtz_split_order = 3

    wrangler._helmholtz_split_auto_config = {}
    assert wrangler._helmholtz_split_required_term_keys(2) == [
        ("power_log", 2),
        ("power_log", 4),
    ]

    wrangler._helmholtz_split_auto_config = {
        "power_log_single_table_beta_mode": "table",
    }
    wrangler.helmholtz_split_term_tables = {
        ("power_log", 2): [object()],
        ("power_log", 4): [object()],
    }
    assert wrangler._helmholtz_split_required_term_keys(2) == [
        ("power_log", 2),
        ("power_log", 4),
        ("power", 2),
        ("power", 4),
    ]

    wrangler.helmholtz_split_term_tables = {
        ("power_log", 2): [object(), object()],
        ("power_log", 4): [object(), object()],
    }
    assert wrangler._helmholtz_split_required_term_keys(2) == [
        ("power_log", 2),
        ("power_log", 4),
    ]


def test_helmholtz_split_cache_accounting_separates_parameter_count():
    from volumential.expansion_wrangler_fpnd import FPNDExpansionWrangler

    def table(data, reduced=False):
        return SimpleNamespace(
            data=np.asarray(data, dtype=np.float64),
            table_data_is_symmetry_reduced=reduced,
        )

    wrangler = FPNDExpansionWrangler.__new__(FPNDExpansionWrangler)
    wrangler.helmholtz_split = True
    wrangler.helmholtz_split_order = 3
    wrangler.near_field_table = {
        "LaplaceKernel(2)": [
            table([1.0, 2.0, 3.0]),
            table([4.0, np.nan, 6.0], reduced=True),
        ],
    }
    wrangler.helmholtz_split_term_tables = {
        ("power_log", 2): [table([7.0, 8.0])],
        ("power_log", 4): [table([9.0, np.nan, 11.0], reduced=True)],
    }

    one_parameter = wrangler.get_helmholtz_split_cache_accounting(parameter_count=1)
    three_parameters = wrangler.get_helmholtz_split_cache_accounting(
        parameter_count=[2.0, 4.0, 8.0]
    )

    assert one_parameter.split_enabled
    assert one_parameter.split_order == 3
    assert one_parameter.base_table_count == 2
    assert one_parameter.split_term_table_count == 2
    assert one_parameter.basis_table_count == 4
    assert one_parameter.split_term_keys == (("power_log", 2), ("power_log", 4))
    assert one_parameter.uses_online_coefficients
    assert one_parameter.uses_online_remainder
    assert one_parameter.base_table_payload_bytes == 5 * np.dtype(np.float64).itemsize
    assert one_parameter.split_term_table_payload_bytes == (
        4 * np.dtype(np.float64).itemsize
    )
    assert one_parameter.total_table_payload_bytes == (
        one_parameter.base_table_payload_bytes
        + one_parameter.split_term_table_payload_bytes
    )

    assert three_parameters.parameter_count == 3
    assert three_parameters.basis_table_count == one_parameter.basis_table_count
    assert (
        three_parameters.total_table_payload_bytes
        == one_parameter.total_table_payload_bytes
    )


def test_helmholtz_split_cache_accounting_rejects_empty_parameter_sweep():
    from volumential.expansion_wrangler_fpnd import FPNDExpansionWrangler

    wrangler = FPNDExpansionWrangler.__new__(FPNDExpansionWrangler)
    wrangler.helmholtz_split = True
    wrangler.helmholtz_split_order = 1
    wrangler.near_field_table = {}
    wrangler.helmholtz_split_term_tables = {}

    with pytest.raises(ValueError, match="parameter_count must be >= 1"):
        wrangler.get_helmholtz_split_cache_accounting(parameter_count=0)


def test_rebuild_tob_from_geometry_restores_unit_level_edges():
    from boxtree import make_tree_of_boxes_root, refine_and_coarsen_tree_of_boxes

    from volumential.tree_interactive_build import _rebuild_tob_from_geometry

    tob = make_tree_of_boxes_root((np.array([0.0, 0.0]), np.array([1.0, 1.0])))

    # Step 1: split root -> level-1 leaves
    refine_flags = np.zeros(tob.nboxes, dtype=bool)
    refine_flags[0] = True
    tob = refine_and_coarsen_tree_of_boxes(tob, refine_flags=refine_flags)

    # Step 2: split one level-1 leaf -> introduces level-2 leaves
    level1_leaves = np.where(
        (tob.box_levels == 1) & (np.all(tob.box_child_ids == 0, axis=0))
    )[0]
    refine_flags = np.zeros(tob.nboxes, dtype=bool)
    refine_flags[int(level1_leaves[0])] = True
    tob = refine_and_coarsen_tree_of_boxes(tob, refine_flags=refine_flags)

    # Step 3: split one level-2 leaf -> introduces level-3 leaves
    level2_leaves = np.where(
        (tob.box_levels == 2) & (np.all(tob.box_child_ids == 0, axis=0))
    )[0]
    refine_flags = np.zeros(tob.nboxes, dtype=bool)
    refine_flags[int(level2_leaves[0])] = True
    tob = refine_and_coarsen_tree_of_boxes(tob, refine_flags=refine_flags)

    # Step 4: split another level-1 leaf -> triggers index corruption in upstream
    level1_leaves = np.where(
        (tob.box_levels == 1) & (np.all(tob.box_child_ids == 0, axis=0))
    )[0]
    refine_flags = np.zeros(tob.nboxes, dtype=bool)
    refine_flags[int(level1_leaves[0])] = True
    tob = refine_and_coarsen_tree_of_boxes(tob, refine_flags=refine_flags)

    levels = np.asarray(tob.box_levels, dtype=np.int32)
    bad_edges_before = 0
    for parent in range(tob.nboxes):
        plevel = int(levels[parent])
        for raw_child in tob.box_child_ids[:, parent]:
            child = int(raw_child)
            if child != 0 and int(levels[child]) != plevel + 1:
                bad_edges_before += 1

    if bad_edges_before == 0:
        pytest.skip("boxtree no longer reproduces the invalid-edge topology")

    repaired = _rebuild_tob_from_geometry(tob)
    repaired_levels = np.asarray(repaired.box_levels, dtype=np.int32)
    bad_edges_after = 0
    for parent in range(repaired.nboxes):
        plevel = int(repaired_levels[parent])
        for raw_child in repaired.box_child_ids[:, parent]:
            child = int(raw_child)
            if child != 0 and int(repaired_levels[child]) != plevel + 1:
                bad_edges_after += 1

    assert bad_edges_after == 0
    assert np.all(repaired_levels[:-1] <= repaired_levels[1:])

    level_starts = np.asarray(repaired.level_start_box_nrs, dtype=np.int32)
    for lev in range(len(level_starts) - 1):
        start = int(level_starts[lev])
        stop = int(level_starts[lev + 1])
        if start == stop:
            continue
        assert np.all(repaired_levels[start:stop] == lev)


def test_normalize_source_fields_accepts_field_major_matrix():
    from volumential.volume_fmm import _normalize_source_fields

    values = np.arange(12, dtype=np.float64).reshape(3, 4)
    normalized = _normalize_source_fields(
        values,
        np.float64,
        expected_length=4,
        field_name="src_weights",
    )

    assert len(normalized) == 3
    assert np.allclose(normalized[0], values[0])
    assert np.allclose(normalized[2], values[2])


def test_normalize_source_fields_accepts_column_vector_single_field():
    from volumential.volume_fmm import _normalize_source_fields

    values = np.arange(4, dtype=np.float64).reshape(4, 1)
    normalized = _normalize_source_fields(
        values,
        np.float64,
        expected_length=4,
        field_name="src_weights",
    )

    assert len(normalized) == 1
    assert np.allclose(normalized[0], values[:, 0])


def test_normalize_source_fields_treats_scalar_sequence_as_single_field():
    from volumential.volume_fmm import _normalize_source_fields

    values = [1.0, 2.0, 3.0, 4.0]
    normalized = _normalize_source_fields(
        values,
        np.float64,
        expected_length=4,
        field_name="src_weights",
    )

    assert len(normalized) == 1
    assert np.allclose(normalized[0], np.array(values, dtype=np.float64))


def test_normalize_source_fields_rejects_point_major_matrix():
    from volumential.volume_fmm import _normalize_source_fields

    values = np.arange(12, dtype=np.float64).reshape(4, 3)

    with pytest.raises(ValueError, match="point-major shape"):
        _normalize_source_fields(
            values,
            np.float64,
            expected_length=4,
            field_name="src_weights",
        )


def test_normalize_source_fields_casts_object_matrix_rows():
    from volumential.volume_fmm import _normalize_source_fields

    values = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], dtype=object)
    normalized = _normalize_source_fields(
        values,
        np.float64,
        expected_length=3,
        field_name="src_weights",
    )

    assert len(normalized) == 2
    assert normalized[0].dtype == np.float64
    assert normalized[1].dtype == np.float64
    assert np.allclose(normalized[0], np.array([1.0, 2.0, 3.0]))
    assert np.allclose(normalized[1], np.array([10.0, 20.0, 30.0]))


def test_ensure_interpolation_target_coverage_rejects_missing_targets():
    from volumential.volume_fmm import _ensure_interpolation_target_coverage

    with pytest.raises(ValueError, match="missed by interpolation lookup"):
        _ensure_interpolation_target_coverage(
            np.array([1, 0, 2], dtype=np.int32),
            queue=None,
        )


def test_ensure_interpolation_target_coverage_accepts_positive_multiplicity():
    from volumential.volume_fmm import _ensure_interpolation_target_coverage

    _ensure_interpolation_target_coverage(
        np.array([1, 1, 3], dtype=np.int32),
        queue=None,
    )


def test_ensure_interpolation_target_coverage_accepts_empty_array():
    from volumential.volume_fmm import _ensure_interpolation_target_coverage

    _ensure_interpolation_target_coverage(
        np.array([], dtype=np.int32),
        queue=None,
    )


def test_ensure_interpolation_target_coverage_accepts_empty_device_like_array(
    monkeypatch,
):
    from volumential import volume_fmm

    class _EmptyDeviceLike:
        size = 0

        def with_queue(self, queue):
            return self

        def get(self, queue=None):
            raise AssertionError("host transfer should not happen for empty input")

    def _fail_min(*args, **kwargs):
        raise AssertionError("cl.array.min should not be called for empty input")

    monkeypatch.setattr(volume_fmm.cl.array, "min", _fail_min)

    volume_fmm._ensure_interpolation_target_coverage(
        _EmptyDeviceLike(),
        queue=None,
    )


def test_interpolate_volume_potential_rejects_legacy_interpolator_args():
    from volumential.volume_fmm import interpolate_volume_potential

    class _DummyTree:
        coord_dtype = np.float64

    with pytest.raises(TypeError, match="legacy interpolation arguments"):
        interpolate_volume_potential(
            target_points=[np.array([0.0], dtype=np.float64)],
            traversal=None,
            wrangler=None,
            potential=np.array([0.0], dtype=np.float64),
            dim=1,
            tree=_DummyTree(),
            queue=None,
            q_order=1,
            dtype=np.float64,
            use_numpy_interpolation=True,
        )


def test_compute_interpolation_lookup_tol_scales_with_tree_extent():
    from types import SimpleNamespace

    from volumential.volume_fmm import _compute_interpolation_lookup_tol

    tree64 = SimpleNamespace(coord_dtype=np.float64, root_extent=1.0, nlevels=1)
    assert _compute_interpolation_lookup_tol(tree64, 1.0e-12) == pytest.approx(1.0e-12)

    tree32 = SimpleNamespace(coord_dtype=np.float32, root_extent=1.0e8, nlevels=20)
    tol = _compute_interpolation_lookup_tol(tree32, 1.0e-12)

    root_scaled = 64.0 * np.finfo(np.float32).eps * 1.0e8
    leaf_cap = 0.25 * (1.0e8 / (1 << 19))
    assert tol == pytest.approx(min(root_scaled, leaf_cap))


def test_compute_interpolation_lookup_tol_handles_missing_tree_nlevels():
    from types import SimpleNamespace

    from volumential.volume_fmm import _compute_interpolation_lookup_tol

    tree = SimpleNamespace(coord_dtype=np.float64, root_extent=2.0)
    tol = _compute_interpolation_lookup_tol(tree, 1.0e-12)

    root_scaled = 64.0 * np.finfo(np.float64).eps * 2.0
    assert tol == pytest.approx(max(1.0e-12, root_scaled))


def test_build_box_mode_to_source_ids_raises_on_unmatched_nodes(monkeypatch):
    from volumential import volume_fmm

    monkeypatch.setattr(volume_fmm.cl.array, "to_device", lambda queue, ary: ary)

    q_order = 2
    traversal = SimpleNamespace(
        target_boxes=_FakeDeviceArray(np.array([0], dtype=np.int32))
    )
    tree = SimpleNamespace(
        dimensions=2,
        root_extent=1.0,
        box_target_starts=_FakeDeviceArray(np.array([0], dtype=np.int32)),
        box_target_counts_cumul=_FakeDeviceArray(np.array([4], dtype=np.int32)),
        box_levels=_FakeDeviceArray(np.array([0], dtype=np.int32)),
        box_centers=_FakeDeviceArray(np.array([[0.5], [0.5]], dtype=np.float64)),
        sources=np.empty(2, dtype=object),
    )

    # One coordinate is deliberately off the interpolation node by O(1e-1),
    # which should trigger strict mapping failure.
    tree.sources[0] = _FakeDeviceArray(np.array([0.0, 0.0, 1.0, 0.9], dtype=np.float64))
    tree.sources[1] = _FakeDeviceArray(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64))

    with pytest.raises(ValueError, match="could not build mode-to-source ids"):
        volume_fmm._build_box_mode_to_source_ids(
            tree=tree,
            traversal=traversal,
            q_order=q_order,
            interp_points_1d=np.array([0.0, 1.0], dtype=np.float64),
            queue=None,
        )


def test_build_box_mode_to_source_ids_accepts_float32_roundoff(monkeypatch):
    from volumential import volume_fmm

    monkeypatch.setattr(volume_fmm.cl.array, "to_device", lambda queue, ary: ary)

    q_order = 2
    traversal = SimpleNamespace(
        target_boxes=_FakeDeviceArray(np.array([0], dtype=np.int32))
    )
    tree = SimpleNamespace(
        dimensions=2,
        root_extent=np.float32(1.0),
        box_target_starts=_FakeDeviceArray(np.array([0], dtype=np.int32)),
        box_target_counts_cumul=_FakeDeviceArray(np.array([4], dtype=np.int32)),
        box_levels=_FakeDeviceArray(np.array([0], dtype=np.int32)),
        box_centers=_FakeDeviceArray(np.array([[0.5], [0.5]], dtype=np.float32)),
        sources=np.empty(2, dtype=object),
    )

    # Valid tensor-product nodes in float32 with small coordinate drift that is
    # larger than 1e-12 but should be accepted for float32 matching.
    drift = np.float32(5.0e-7)
    tree.sources[0] = _FakeDeviceArray(
        np.array([0.0 + drift, 0.0 + drift, 1.0 - drift, 1.0 - drift], dtype=np.float32)
    )
    tree.sources[1] = _FakeDeviceArray(
        np.array([0.0 + drift, 1.0 - drift, 0.0 + drift, 1.0 - drift], dtype=np.float32)
    )

    mode_to_source = volume_fmm._build_box_mode_to_source_ids(
        tree=tree,
        traversal=traversal,
        q_order=q_order,
        interp_points_1d=np.array([0.0, 1.0], dtype=np.float32),
        queue=None,
    )

    np.testing.assert_array_equal(mode_to_source, np.arange(4, dtype=np.int32))


def test_build_source_only_wrangler_preserves_self_extra_kwargs(monkeypatch):
    from volumential import volume_fmm

    class _DummyBoxtreeActx:
        def __init__(self, queue):
            self.queue = queue

    class _DummyTraversalBuilder:
        def __init__(self, actx):
            self.actx = actx

        def __call__(self, actx, source_tree):
            return SimpleNamespace(tree=source_tree), None

    monkeypatch.setattr("boxtree.array_context.PyOpenCLArrayContext", _DummyBoxtreeActx)
    monkeypatch.setattr("boxtree.traversal.FMMTraversalBuilder", _DummyTraversalBuilder)

    source_tree = object()
    monkeypatch.setattr(
        volume_fmm,
        "_clone_source_side_tree_as_targets",
        lambda tree, queue: source_tree,
    )

    class _MockWrangler:
        def __init__(self, **kwargs):
            if kwargs:
                for key, value in kwargs.items():
                    setattr(self, key, value)
                return

            self.tree_indep = object()
            self.near_field_table = object()
            self.dtype = np.float64
            self.quad_order = 4
            self.potential_kind = 1
            self.source_extra_kwargs = {"source_scale": 2.0}
            self.kernel_extra_kwargs = {"kernel_scale": 3.0}
            self.self_extra_kwargs = {
                "exclude_self": True,
                "target_to_source": np.array([0, 1], dtype=np.int32),
            }
            self.list1_extra_kwargs = {"case_encoding_bias": 1.0e-10}
            self.level_orders = (4, 5)
            self.translation_classes_data = object()
            self.preprocessed_mpole_dtype = np.float32

    queue = object()
    traversal = SimpleNamespace(tree=object())
    wrangler = _MockWrangler()

    source_traversal, source_wrangler = volume_fmm._build_source_only_wrangler(
        traversal, wrangler, queue
    )

    assert source_traversal.tree is source_tree
    assert source_wrangler.self_extra_kwargs is not wrangler.self_extra_kwargs
    assert source_wrangler.self_extra_kwargs["exclude_self"] is True
    np.testing.assert_array_equal(
        source_wrangler.self_extra_kwargs["target_to_source"],
        wrangler.self_extra_kwargs["target_to_source"],
    )
    assert source_wrangler.list1_extra_kwargs == wrangler.list1_extra_kwargs
    assert source_wrangler.translation_classes_data is wrangler.translation_classes_data
    assert source_wrangler.preprocessed_mpole_dtype == wrangler.preprocessed_mpole_dtype


def test_build_source_only_wrangler_rebuilds_target_to_source_mapping(monkeypatch):
    from volumential import volume_fmm

    class _DummyBoxtreeActx:
        def __init__(self, queue):
            self.queue = queue

    class _DummyTraversalBuilder:
        def __init__(self, actx):
            self.actx = actx

        def __call__(self, actx, source_tree):
            return SimpleNamespace(tree=source_tree), None

    monkeypatch.setattr("boxtree.array_context.PyOpenCLArrayContext", _DummyBoxtreeActx)
    monkeypatch.setattr("boxtree.traversal.FMMTraversalBuilder", _DummyTraversalBuilder)

    source_tree = SimpleNamespace(ntargets=3)
    monkeypatch.setattr(
        volume_fmm,
        "_clone_source_side_tree_as_targets",
        lambda tree, queue: source_tree,
    )

    class _MockWrangler:
        def __init__(self, **kwargs):
            if kwargs:
                for key, value in kwargs.items():
                    setattr(self, key, value)
                return

            self.tree_indep = object()
            self.near_field_table = object()
            self.dtype = np.float64
            self.quad_order = 4
            self.potential_kind = 1
            self.source_extra_kwargs = {}
            self.kernel_extra_kwargs = {}
            # Simulate already-processed non-NumPy mapping from original wrangler.
            self.self_extra_kwargs = {
                "exclude_self": True,
                "target_to_source": _FakeDeviceArray(
                    np.array([9, 8, 7], dtype=np.int32)
                ),
            }
            self.list1_extra_kwargs = {}
            self.level_orders = (4,)

    queue = object()
    traversal = SimpleNamespace(tree=object())
    wrangler = _MockWrangler()

    _, source_wrangler = volume_fmm._build_source_only_wrangler(
        traversal, wrangler, queue
    )

    rebuilt = source_wrangler.self_extra_kwargs["target_to_source"]
    assert isinstance(rebuilt, np.ndarray)
    np.testing.assert_array_equal(rebuilt, np.arange(3, dtype=np.int32))


_COINCIDENT_SOURCE_COORDS_2D = (
    [0.2, -0.5, 0.8, 0.1],
    [1.5, -0.2, 0.3, 1.2],
)
_PERTURBED_TARGET_COORDS_2D = (
    [0.2, -0.5, 0.8, 0.1],
    [1.5, -0.2, 0.3, 1.25],
)
_COINCIDENT_SOURCE_COORDS_2D_N3 = (
    [0.1, 0.2, 0.3],
    [-0.4, 0.5, 0.6],
)


def _make_coincidence_probe_tree(
    user_source_ids, user_target_ids, source_coords, target_coords
):
    """Build the minimal fake tree accepted by the coincidence heuristic.

    Passing `source_coords=None` omits the coordinate attributes entirely, so
    that the heuristic has to bail out on the user-id comparison alone.
    """
    fields = {
        "sources_are_targets": False,
        "nsources": len(user_source_ids),
        "ntargets": len(user_source_ids),
        "user_source_ids": _FakeDeviceArray(
            np.array(user_source_ids, dtype=np.int32)
        ),
        "user_target_ids": (
            None
            if user_target_ids is None
            else _FakeDeviceArray(np.array(user_target_ids, dtype=np.int32))
        ),
    }
    if source_coords is None:
        return SimpleNamespace(**fields)

    dim = len(source_coords)
    sources = np.empty(dim, dtype=object)
    targets = np.empty(dim, dtype=object)
    for axis in range(dim):
        sources[axis] = _FakeDeviceArray(
            np.array(source_coords[axis], dtype=np.float64)
        )
        targets[axis] = _FakeDeviceArray(
            np.array(target_coords[axis], dtype=np.float64)
        )
    return SimpleNamespace(
        dimensions=dim, sources=sources, targets=targets, **fields
    )


@pytest.mark.parametrize(
    (
        "user_source_ids",
        "user_target_ids",
        "source_coords",
        "target_coords",
        "expected",
    ),
    [
        (
            [2, 0, 3, 1],
            [2, 0, 3, 1],
            _COINCIDENT_SOURCE_COORDS_2D,
            _COINCIDENT_SOURCE_COORDS_2D,
            True,
        ),
        (
            [2, 0, 3, 1],
            [2, 0, 3, 1],
            _COINCIDENT_SOURCE_COORDS_2D,
            _PERTURBED_TARGET_COORDS_2D,
            False,
        ),
        ([0, 1, 2, 3], [3, 2, 1, 0], None, None, False),
        (
            [2, 0, 3, 1],
            [14, 12, 15, 13],
            _COINCIDENT_SOURCE_COORDS_2D,
            _COINCIDENT_SOURCE_COORDS_2D,
            True,
        ),
        (
            [0, 1, 2],
            None,
            _COINCIDENT_SOURCE_COORDS_2D_N3,
            _COINCIDENT_SOURCE_COORDS_2D_N3,
            True,
        ),
    ],
    ids=[
        "matches_user_ids",
        "rejects_equal_ids_mismatched_coords",
        "rejects_mismatched_user_ids",
        "matches_offset_target_ids",
        "matches_without_user_target_ids",
    ],
)
def test_looks_like_coincident_source_target_setup(
    user_source_ids, user_target_ids, source_coords, target_coords, expected
):
    from volumential import volume_fmm

    tree = _make_coincidence_probe_tree(
        user_source_ids, user_target_ids, source_coords, target_coords
    )

    result = volume_fmm._looks_like_coincident_source_target_setup(tree, queue=None)

    assert bool(result) is expected


def test_maybe_guard_coincident_source_target_tree_warns_once(caplog, monkeypatch):
    from volumential import volume_fmm

    monkeypatch.delenv("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE", raising=False)
    monkeypatch.setattr(volume_fmm, "_COINCIDENT_TREE_WARNING_EMITTED", False)

    tree = SimpleNamespace(
        sources_are_targets=False,
        nsources=3,
        ntargets=3,
        dimensions=2,
        user_source_ids=_FakeDeviceArray(np.array([0, 1, 2], dtype=np.int32)),
        user_target_ids=_FakeDeviceArray(np.array([0, 1, 2], dtype=np.int32)),
        sources=np.empty(2, dtype=object),
        targets=np.empty(2, dtype=object),
    )
    tree.sources[0] = _FakeDeviceArray(np.array([0.1, 0.2, 0.3], dtype=np.float64))
    tree.sources[1] = _FakeDeviceArray(np.array([-0.4, 0.5, 0.6], dtype=np.float64))
    tree.targets[0] = _FakeDeviceArray(np.array([0.1, 0.2, 0.3], dtype=np.float64))
    tree.targets[1] = _FakeDeviceArray(np.array([-0.4, 0.5, 0.6], dtype=np.float64))

    with caplog.at_level(logging.WARNING):
        assert volume_fmm._maybe_guard_coincident_source_target_tree(tree, queue=None)
        assert volume_fmm._maybe_guard_coincident_source_target_tree(tree, queue=None)

    warning_records = [
        rec for rec in caplog.records if "targets=None" in rec.getMessage()
    ]
    assert len(warning_records) == 1


def test_maybe_guard_coincident_source_target_tree_strict_mode(monkeypatch):
    from volumential import volume_fmm

    monkeypatch.setenv("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE", "1")
    monkeypatch.setattr(volume_fmm, "_COINCIDENT_TREE_WARNING_EMITTED", False)

    tree = SimpleNamespace(
        sources_are_targets=False,
        nsources=3,
        ntargets=3,
        dimensions=2,
        user_source_ids=_FakeDeviceArray(np.array([0, 1, 2], dtype=np.int32)),
        user_target_ids=_FakeDeviceArray(np.array([0, 1, 2], dtype=np.int32)),
        sources=np.empty(2, dtype=object),
        targets=np.empty(2, dtype=object),
    )
    tree.sources[0] = _FakeDeviceArray(np.array([0.1, 0.2, 0.3], dtype=np.float64))
    tree.sources[1] = _FakeDeviceArray(np.array([-0.4, 0.5, 0.6], dtype=np.float64))
    tree.targets[0] = _FakeDeviceArray(np.array([0.1, 0.2, 0.3], dtype=np.float64))
    tree.targets[1] = _FakeDeviceArray(np.array([-0.4, 0.5, 0.6], dtype=np.float64))

    with pytest.raises(ValueError, match="targets=None"):
        volume_fmm._maybe_guard_coincident_source_target_tree(tree, queue=None)


def test_treebuilder_targets_none_sets_sources_are_targets(ctx_factory):
    from boxtree import TreeBuilder
    from boxtree.array_context import PyOpenCLArrayContext
    from pytools.obj_array import new_1d as obj_array_1d

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)
    actx = PyOpenCLArrayContext(queue)

    source_points_host = np.array(
        [
            [-0.25, -0.25, -0.25],
            [-0.25, -0.25, +0.25],
            [-0.25, +0.25, -0.25],
            [-0.25, +0.25, +0.25],
            [+0.25, -0.25, -0.25],
            [+0.25, -0.25, +0.25],
            [+0.25, +0.25, -0.25],
            [+0.25, +0.25, +0.25],
        ],
        dtype=np.float64,
    )
    source_points_t = np.ascontiguousarray(source_points_host.T)
    source_points = obj_array_1d(
        [
            cl.array.to_device(queue, source_points_t[iaxis])
            for iaxis in range(source_points_t.shape[0])
        ]
    )

    tb = TreeBuilder(actx)
    tree_coincident, _ = tb(
        actx,
        particles=source_points,
        targets=None,
        max_particles_in_box=8,
        kind="adaptive-level-restricted",
    )
    tree_split, _ = tb(
        actx,
        particles=source_points,
        targets=source_points,
        max_particles_in_box=8,
        kind="adaptive-level-restricted",
    )

    assert bool(tree_coincident.sources_are_targets)
    assert not bool(tree_split.sources_are_targets)


#: Radial rule and root extent shared by every near-field table built here.
_DUFFY_RADIAL_RULE = "tanh-sinh-fast"
_TABLE_ROOT_EXTENT = 2.0


def _duffy_quad_orders_2d(q_order):
    """Return (regular, radial) Duffy quadrature orders for a 2D table."""
    return max(8, 4 * q_order), max(21, 10 * q_order)


def _duffy_quad_orders_3d(q_order, *, low_order_max=2):
    """Return (regular, radial) Duffy quadrature orders for a 3D table."""
    if q_order <= low_order_max:
        return 6, 21
    return 8, 31


def _get_cached_near_field_tables(
    queue,
    table_path,
    dim,
    kernel_type,
    q_order,
    *,
    regular_quad_order,
    radial_quad_order,
    root_extent=_TABLE_ROOT_EXTENT,
    manager_dtype=None,
    source_box_level=None,
    max_source_box_level=None,
    **kernel_kwargs,
):
    """Build or load near-field tables through the table-manager cache.

    Returns a single table, or -- when `max_source_box_level` is given -- the
    list of per-level tables for levels ``0 .. max_source_box_level``.
    """
    from volumential.nearfield_potential_table import DuffyBuildConfig
    from volumential.table_manager import NearFieldInteractionTableManager

    manager_kwargs = {"root_extent": root_extent, "queue": queue}
    if manager_dtype is not None:
        manager_kwargs["dtype"] = manager_dtype

    with NearFieldInteractionTableManager(str(table_path), **manager_kwargs) as tm:
        build_config = DuffyBuildConfig(
            radial_rule=_DUFFY_RADIAL_RULE,
            regular_quad_order=regular_quad_order,
            radial_quad_order=radial_quad_order,
        )
        get_table_kwargs = {
            "force_recompute": False,
            "queue": queue,
            "build_config": build_config,
            **kernel_kwargs,
        }

        if max_source_box_level is None:
            if source_box_level is not None:
                get_table_kwargs["source_box_level"] = int(source_box_level)
            table, _ = tm.get_table(dim, kernel_type, q_order, **get_table_kwargs)
            return table

        tables = []
        for level in range(max_source_box_level + 1):
            table, _ = tm.get_table(
                dim,
                kernel_type,
                q_order,
                source_box_level=level,
                **get_table_kwargs,
            )
            tables.append(table)

    return tables


def _build_rigid_output_table(
    queue,
    dim,
    q_order,
    out_kernel,
    kernel_kwargs,
    *,
    source_box_level,
    kernel_type,
    dtype,
    regular_quad_order,
    radial_quad_order,
):
    """Build a "rigid" near-field table directly, bypassing the cache."""
    import volumential.nearfield_potential_table as npt

    source_box_level = int(source_box_level)

    table = npt.NearFieldInteractionTable(
        quad_order=q_order,
        dim=dim,
        build_method="DuffyRadial",
        kernel_func=npt.sumpy_kernel_to_lambda(
            out_kernel,
            parameter_values=kernel_kwargs,
        ),
        kernel_type=kernel_type,
        sumpy_kernel=out_kernel,
        source_box_extent=_TABLE_ROOT_EXTENT * (2 ** (-source_box_level)),
        dtype=dtype,
        progress_bar=False,
    )
    table.source_box_level = source_box_level
    table.table_root_extent = _TABLE_ROOT_EXTENT
    table.build_table_via_duffy_radial(
        queue=queue,
        radial_rule=_DUFFY_RADIAL_RULE,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        **kernel_kwargs,
    )

    return table


def _get_laplace_3d_table(queue, table_path, q_order):
    regular_quad_order, radial_quad_order = _duffy_quad_orders_3d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        3,
        "Laplace",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
    )


def _get_laplace_3d_dx_table(queue, table_path, q_order, *, source_box_level=None):
    regular_quad_order, radial_quad_order = _duffy_quad_orders_3d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        3,
        "Laplace-Dx",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        source_box_level=source_box_level,
    )


def _get_laplace_3d_axis_source_derivative_table(
    queue,
    table_path,
    q_order,
    axis,
    *,
    source_box_level=None,
):
    from sumpy.kernel import AxisSourceDerivative, LaplaceKernel

    regular_quad_order, radial_quad_order = _duffy_quad_orders_3d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        3,
        f"Laplace-S{int(axis)}",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        source_box_level=source_box_level,
        sumpy_knl=AxisSourceDerivative(int(axis), LaplaceKernel(3)),
    )


def _get_laplace_2d_table(queue, table_path, q_order, *, source_box_level=None):
    regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        2,
        "Laplace",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        source_box_level=source_box_level,
    )


def _get_laplace_2d_dx_table(
    queue,
    table_path,
    q_order,
    *,
    source_box_level=None,
    max_source_box_level=None,
):
    regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        2,
        "Laplace-Dx",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        source_box_level=source_box_level,
        max_source_box_level=max_source_box_level,
    )


def _get_yukawa_2d_dx_table(
    queue,
    table_path,
    q_order,
    lam,
    *,
    source_box_level=None,
    max_source_box_level=None,
):
    regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        2,
        "Yukawa-Dx",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        source_box_level=source_box_level,
        max_source_box_level=max_source_box_level,
        lam=lam,
    )


def _get_laplace_2d_axis_source_derivative_table(
    queue,
    table_path,
    q_order,
    axis,
    *,
    source_box_level=None,
    max_source_box_level=None,
):
    from sumpy.kernel import AxisSourceDerivative, LaplaceKernel

    regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        2,
        f"Laplace-S{int(axis)}",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        source_box_level=source_box_level,
        max_source_box_level=max_source_box_level,
        sumpy_knl=AxisSourceDerivative(int(axis), LaplaceKernel(2)),
    )


def _get_yukawa_2d_axis_source_derivative_table(
    queue,
    table_path,
    q_order,
    lam,
    axis,
    *,
    source_box_level=None,
    max_source_box_level=None,
):
    from sumpy.kernel import AxisSourceDerivative, YukawaKernel

    regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        2,
        f"Yukawa-S{int(axis)}",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        source_box_level=source_box_level,
        max_source_box_level=max_source_box_level,
        sumpy_knl=AxisSourceDerivative(int(axis), YukawaKernel(2)),
        lam=lam,
    )


def _get_yukawa_2d_tables(queue, table_path, q_order, lam, *, max_source_box_level):
    regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    return _get_cached_near_field_tables(
        queue,
        table_path,
        2,
        "Yukawa",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        max_source_box_level=max_source_box_level,
        lam=lam,
    )


def _build_helmholtz_2d_output_table(
    queue,
    q_order,
    wave_number,
    *,
    source_box_level,
    out_kernel=None,
    source_direction=None,
):
    from sumpy.kernel import HelmholtzKernel

    if out_kernel is None:
        out_kernel = HelmholtzKernel(2)

    base_knl = out_kernel.get_base_kernel()
    kernel_kwargs = {base_knl.helmholtz_k_name: wave_number}
    kernel_kwargs.update(
        _build_directional_parameter_values(out_kernel, source_direction)
    )

    regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    return _build_rigid_output_table(
        queue,
        2,
        q_order,
        out_kernel,
        kernel_kwargs,
        source_box_level=source_box_level,
        kernel_type="helmholtz-rigid",
        dtype=np.complex128,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
    )


def _build_yukawa_2d_output_table(
    queue,
    q_order,
    lam,
    *,
    source_box_level,
    out_kernel=None,
    source_direction=None,
):
    from sumpy.kernel import YukawaKernel

    if out_kernel is None:
        out_kernel = YukawaKernel(2)

    base_knl = out_kernel.get_base_kernel()
    kernel_kwargs = {base_knl.yukawa_lambda_name: lam}
    kernel_kwargs.update(
        _build_directional_parameter_values(out_kernel, source_direction)
    )

    regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    return _build_rigid_output_table(
        queue,
        2,
        q_order,
        out_kernel,
        kernel_kwargs,
        source_box_level=source_box_level,
        kernel_type="yukawa-rigid",
        dtype=np.float64,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
    )


def _build_laplace_output_table(
    queue,
    dim,
    q_order,
    *,
    source_box_level,
    out_kernel=None,
    source_direction=None,
):
    from sumpy.kernel import LaplaceKernel

    if out_kernel is None:
        out_kernel = LaplaceKernel(dim)

    kernel_kwargs = _build_directional_parameter_values(out_kernel, source_direction)
    value_dtype = np.complex128 if out_kernel.is_complex_valued else np.float64

    if dim == 2:
        regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    elif dim == 3:
        regular_quad_order, radial_quad_order = _duffy_quad_orders_3d(q_order)
    else:
        raise NotImplementedError(
            f"laplace table helper only supports 2D/3D, got {dim}"
        )

    return _build_rigid_output_table(
        queue,
        dim,
        q_order,
        out_kernel,
        kernel_kwargs,
        source_box_level=source_box_level,
        kernel_type="laplace-rigid",
        dtype=value_dtype,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
    )


def _build_helmholtz_2d_derivative_table(
    queue,
    q_order,
    wave_number,
    out_kernel,
    *,
    source_box_level,
):
    return _build_helmholtz_2d_output_table(
        queue,
        q_order,
        wave_number,
        source_box_level=source_box_level,
        out_kernel=out_kernel,
    )


def _make_radial_power_kernel(dim, power):
    from pymbolic.primitives import make_sym_vector
    from sumpy.kernel import ExpressionKernel
    from sumpy.symbolic import pymbolic_real_norm_2

    class _FixedRadialPowerKernel(ExpressionKernel):
        init_arg_names = ("power",)
        mapper_method = "map_expression_kernel"

        def __init__(self, p):
            self.power = int(p)
            r = pymbolic_real_norm_2(make_sym_vector("d", dim))
            expr = 1 if self.power == 0 else r**self.power
            super().__init__(dim, expression=expr, global_scaling_const=1)

        @property
        def is_complex_valued(self):
            return False

        def __getinitargs__(self):
            return (self.power,)

    return _FixedRadialPowerKernel(power)


def _make_radial_power_log_kernel(dim, power):
    from pymbolic.primitives import make_sym_vector
    from sumpy.kernel import ExpressionKernel
    from sumpy.symbolic import pymbolic_real_norm_2

    from volumential.wranglers.kernels import _r_power_log_r

    class _FixedRadialPowerLogKernel(ExpressionKernel):
        init_arg_names = ("power",)
        mapper_method = "map_expression_kernel"

        def __init__(self, p):
            self.power = int(p)
            if self.power <= 0:
                raise ValueError("power must be positive for r**power * log(r)")
            r = pymbolic_real_norm_2(make_sym_vector("d", dim))
            # Branch-free, like volumential's own r**power*log(r) kernels: a
            # relational here would break sumpy's CSE under symengine.
            expr = _r_power_log_r(r, self.power)
            super().__init__(dim, expression=expr, global_scaling_const=1)

        @property
        def is_complex_valued(self):
            return False

        def __getinitargs__(self):
            return (self.power,)

    return _FixedRadialPowerLogKernel(power)


def _get_helmholtz_split_term_tables(
    queue,
    table_path,
    dim,
    q_order,
    split_order,
    *,
    max_source_box_level=0,
):
    from volumential.nearfield_potential_table import DuffyBuildConfig
    from volumential.table_manager import NearFieldInteractionTableManager

    if split_order <= 1:
        return {}

    if dim == 2:
        regular_quad_order, radial_quad_order = _duffy_quad_orders_2d(q_order)
    elif dim == 3:
        regular_quad_order, radial_quad_order = _duffy_quad_orders_3d(q_order)
    else:
        raise NotImplementedError("split term tables currently support 2D/3D")

    build_config = DuffyBuildConfig(
        radial_rule=_DUFFY_RADIAL_RULE,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
    )

    if dim == 2:
        term_specs = [("power_log", 2 * n) for n in range(1, split_order)]
    elif dim == 3:
        term_specs = [("power", 2 * n - 1) for n in range(1, split_order)]
    else:
        raise NotImplementedError("split term tables currently support 2D/3D")

    term_tables = {}
    with NearFieldInteractionTableManager(
        str(table_path),
        root_extent=_TABLE_ROOT_EXTENT,
        queue=queue,
    ) as tm:
        for term_kind, power in term_specs:
            power_tables = []
            for source_box_level in range(max_source_box_level + 1):
                if term_kind == "power" and power == 0:
                    table, _ = tm.get_table(
                        dim,
                        "Constant",
                        q_order,
                        source_box_level=source_box_level,
                        force_recompute=False,
                        queue=queue,
                        build_config=build_config,
                    )
                elif term_kind == "power":
                    table, _ = tm.get_table(
                        dim,
                        f"SplitPower{power}",
                        q_order,
                        source_box_level=source_box_level,
                        force_recompute=False,
                        queue=queue,
                        build_config=build_config,
                        sumpy_knl=_make_radial_power_kernel(dim, power),
                    )
                elif term_kind == "power_log":
                    table, _ = tm.get_table(
                        dim,
                        f"SplitPowerLog{power}",
                        q_order,
                        source_box_level=source_box_level,
                        force_recompute=False,
                        queue=queue,
                        build_config=build_config,
                        sumpy_knl=_make_radial_power_log_kernel(dim, power),
                    )
                else:
                    raise ValueError(f"unknown term kind '{term_kind}'")
                power_tables.append(table)

            term_tables[(term_kind, power)] = power_tables

    return term_tables


def _make_fixed_helmholtz_3d_kernel(k):
    from pymbolic import var
    from pymbolic.primitives import make_sym_vector
    from sumpy.kernel import ExpressionKernel
    from sumpy.symbolic import pymbolic_real_norm_2

    class _FixedHelmholtz3DKernel(ExpressionKernel):
        init_arg_names = ("k",)

        def __init__(self, wave_number):
            self.k = float(wave_number)
            r = pymbolic_real_norm_2(make_sym_vector("d", 3))
            expr = var("exp")(var("I") * self.k * r) / r
            scaling = 1 / (4 * var("pi"))
            super().__init__(3, expression=expr, global_scaling_const=scaling)

        @property
        def is_complex_valued(self):
            return True

        def __getinitargs__(self):
            return (self.k,)

        mapper_method = "map_expression_kernel"

    return _FixedHelmholtz3DKernel(k)


def _apply_axis_derivative_wrappers_to_kernel(wrapper_template, base_kernel):
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalSourceDerivative,
    )

    if wrapper_template is None:
        return base_kernel

    wrappers = []
    cur = wrapper_template
    while isinstance(
        cur,
        (AxisTargetDerivative, AxisSourceDerivative, DirectionalSourceDerivative),
    ):
        if isinstance(cur, AxisTargetDerivative):
            wrappers.append(("target", int(cur.axis)))
        elif isinstance(cur, AxisSourceDerivative):
            wrappers.append(("source", int(cur.axis)))
        else:
            wrappers.append(("directional_source", str(cur.dir_vec_name)))
        cur = cur.inner_kernel

    if cur is not wrapper_template and hasattr(cur, "inner_kernel"):
        raise NotImplementedError(
            "unsupported derivative wrapper chain in kernel template"
        )

    rebound = base_kernel
    for kind, axis in reversed(wrappers):
        if kind == "target":
            rebound = AxisTargetDerivative(axis, rebound)
        elif kind == "source":
            rebound = AxisSourceDerivative(axis, rebound)
        else:
            rebound = DirectionalSourceDerivative(rebound, axis)

    return rebound


def _extract_directional_source_names(kernel):
    from sumpy.kernel import DirectionalSourceDerivative

    names = []
    cur = kernel
    while hasattr(cur, "inner_kernel"):
        if isinstance(cur, DirectionalSourceDerivative):
            names.append(str(cur.dir_vec_name))
        cur = cur.inner_kernel
    return tuple(names)


def _normalize_directional_source_kwargs(
    queue,
    out_kernel,
    source_extra_kwargs,
    *,
    nsources,
):
    if source_extra_kwargs is None:
        return {}

    normalized = dict(source_extra_kwargs)
    nsources = int(nsources)
    dim = int(out_kernel.dim)

    for dir_name in _extract_directional_source_names(out_kernel):
        if dir_name not in normalized:
            continue

        value = normalized[dir_name]

        if isinstance(value, cl.array.Array):
            value_h = np.asarray(value.get(queue))
            if value_h.ndim == 2:
                if value_h.shape[0] == dim:
                    comps = [value_h[iaxis, :] for iaxis in range(dim)]
                elif value_h.shape[1] == dim:
                    comps = [value_h[:, iaxis] for iaxis in range(dim)]
                else:
                    raise ValueError(
                        f"source_extra_kwargs[{dir_name!r}] has shape "
                        f"{value_h.shape}; expected ({dim}, {nsources}) or "
                        f"({nsources}, {dim})"
                    )
            elif value_h.ndim == 1 and value_h.size == dim:
                comps = [
                    np.array([value_h[iaxis]], dtype=np.float64) for iaxis in range(dim)
                ]
            else:
                raise ValueError(
                    f"source_extra_kwargs[{dir_name!r}] must encode {dim} components"
                )
        elif isinstance(value, np.ndarray) and value.dtype == object:
            comps = list(value)
        else:
            value_arr = np.asarray(value)
            if value_arr.dtype == object:
                comps = list(value_arr.ravel())
            elif value_arr.ndim == 2:
                if value_arr.shape[0] == dim:
                    comps = [value_arr[iaxis, :] for iaxis in range(dim)]
                elif value_arr.shape[1] == dim:
                    comps = [value_arr[:, iaxis] for iaxis in range(dim)]
                else:
                    raise ValueError(
                        f"source_extra_kwargs[{dir_name!r}] has shape "
                        f"{value_arr.shape}; expected ({dim}, {nsources}) or "
                        f"({nsources}, {dim})"
                    )
            else:
                flat = value_arr.ravel()
                if flat.size == dim:
                    comps = [
                        np.array([flat[iaxis]], dtype=np.float64)
                        for iaxis in range(dim)
                    ]
                elif dim == 1:
                    comps = [flat]
                else:
                    raise ValueError(
                        f"source_extra_kwargs[{dir_name!r}] must encode {dim} components"
                    )

        if len(comps) != dim:
            raise ValueError(
                f"source_extra_kwargs[{dir_name!r}] must provide {dim} components, "
                f"got {len(comps)}"
            )

        norm_comps_h = []
        for comp in comps:
            if isinstance(comp, cl.array.Array):
                comp_host = np.asarray(comp.get(queue)).ravel()
            else:
                comp_host = np.asarray(comp).ravel()

            if comp_host.size == nsources:
                comp_data = np.ascontiguousarray(comp_host.astype(np.float64))
            elif comp_host.size == 1:
                comp_data = np.full(nsources, float(comp_host[0]), dtype=np.float64)
            else:
                raise ValueError(
                    f"source_extra_kwargs[{dir_name!r}] component has size "
                    f"{comp_host.size}; expected 1 or {nsources}"
                )
            norm_comps_h.append(comp_data)

        normalized[dir_name] = cl.array.to_device(
            queue,
            np.ascontiguousarray(np.stack(norm_comps_h, axis=0)),
        )

    return normalized


def _build_directional_parameter_values(out_kernel, source_direction):
    dir_names = _extract_directional_source_names(out_kernel)
    if not dir_names:
        return {}

    if source_direction is None:
        raise ValueError(
            "source_direction must be provided for directional source derivative kernels"
        )

    param_values = {}
    if isinstance(source_direction, dict):
        direction_by_name = {
            str(name): np.asarray(vec, dtype=np.float64)
            for name, vec in source_direction.items()
        }
    else:
        direction_vec = np.asarray(source_direction, dtype=np.float64)
        direction_by_name = dict.fromkeys(dir_names, direction_vec)

    dim = int(out_kernel.dim)
    for dir_name in dir_names:
        if dir_name not in direction_by_name:
            raise ValueError(f"missing source_direction entry for {dir_name!r}")

        direction_vec = np.asarray(
            direction_by_name[dir_name], dtype=np.float64
        ).ravel()
        if direction_vec.size != dim:
            raise ValueError(
                f"source_direction[{dir_name!r}] must have length {dim}, "
                f"got {direction_vec.size}"
            )

        for iaxis in range(dim):
            param_values[f"{dir_name}{iaxis}"] = float(direction_vec[iaxis])

    return param_values


def _build_helmholtz_3d_output_table(
    queue,
    q_order,
    wave_number,
    *,
    source_box_level,
    out_kernel=None,
    source_direction=None,
):
    base_knl = _make_fixed_helmholtz_3d_kernel(wave_number)
    output_knl = _apply_axis_derivative_wrappers_to_kernel(out_kernel, base_knl)
    kernel_kwargs = _build_directional_parameter_values(output_knl, source_direction)

    regular_quad_order, radial_quad_order = _duffy_quad_orders_3d(q_order)
    return _build_rigid_output_table(
        queue,
        3,
        q_order,
        output_knl,
        kernel_kwargs,
        source_box_level=source_box_level,
        kernel_type="helmholtz-rigid",
        dtype=np.complex128,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
    )


def _build_yukawa_3d_output_table(
    queue,
    q_order,
    lam,
    *,
    source_box_level,
    out_kernel=None,
    source_direction=None,
):
    from sumpy.kernel import YukawaKernel

    base_knl = YukawaKernel(3)
    output_knl = _apply_axis_derivative_wrappers_to_kernel(out_kernel, base_knl)
    base_output_knl = output_knl.get_base_kernel()
    kernel_kwargs = {base_output_knl.yukawa_lambda_name: lam}
    kernel_kwargs.update(
        _build_directional_parameter_values(output_knl, source_direction)
    )

    regular_quad_order, radial_quad_order = _duffy_quad_orders_3d(q_order)
    return _build_rigid_output_table(
        queue,
        3,
        q_order,
        output_knl,
        kernel_kwargs,
        source_box_level=source_box_level,
        kernel_type="yukawa-rigid",
        dtype=np.float64,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
    )


def _helmholtz_complex_source_profile_2d(x, y):
    amp = np.exp(-35.0 * ((x + 0.11) ** 2 + (y - 0.07) ** 2))
    phase = 0.9 * x - 0.3 * y
    return amp * (1.0 + 0.35j * np.cos(phase))


def _helmholtz_complex_source_profile_3d(x, y, z):
    amp = np.exp(-14.0 * ((x + 0.1) ** 2 + (y - 0.08) ** 2 + (z + 0.06) ** 2))
    phase = 0.9 * x - 0.5 * y + 0.3 * z
    return amp * (1.0 + 0.35j * np.cos(phase))


def _get_helmholtz_3d_tables(
    queue,
    table_path,
    q_order,
    wave_number,
    *,
    max_source_box_level,
):
    # NOTE: unlike the other 3D helpers this one switches to the high quadrature
    # orders already at q_order == 2.
    regular_quad_order, radial_quad_order = _duffy_quad_orders_3d(
        q_order, low_order_max=1
    )
    return _get_cached_near_field_tables(
        queue,
        table_path,
        3,
        f"Helmholtz(k={wave_number:.6g})",
        q_order,
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        root_extent=1.0,
        manager_dtype=np.complex128,
        max_source_box_level=max_source_box_level,
        sumpy_knl=_make_fixed_helmholtz_3d_kernel(wave_number),
    )


def _make_patch_targets(queue, *coords):
    patch_targets = np.empty(len(coords), dtype=object)
    for iaxis, coord in enumerate(coords):
        patch_targets[iaxis] = cl.array.to_device(queue, np.ascontiguousarray(coord))
    return patch_targets


def _compute_helmholtz_patch_rel_residual(
    queue,
    traversal,
    wrangler,
    potentials,
    *,
    wave_number,
    patch,
    patch_coords,
    source_profile,
):
    from volumential.volume_fmm import interpolate_volume_potential

    patch_targets = _make_patch_targets(queue, *patch_coords)
    u_patch = interpolate_volume_potential(
        patch_targets,
        traversal,
        wrangler,
        potentials,
    ).get(queue)

    rho_patch = source_profile(*patch_coords)
    residual = (
        -patch.laplace(u_patch) - (wave_number * wave_number) * u_patch - rho_patch
    )
    return float(np.linalg.norm(residual) / np.linalg.norm(rho_patch))


def _assert_split_potentials_track_reference(
    queue, split, direct, *, rel_tol, mismatch_label
):
    """Assert that a split-kernel run reproduces its reference run.

    `split` and `direct` are the result dicts returned by the ``_run_*_case``
    helpers; `mismatch_label` is the leading half of the assertion message.
    """
    split_pot = split["potentials"].get(queue)
    direct_pot = direct["potentials"].get(queue)
    assert np.all(np.isfinite(split_pot))
    assert np.all(np.isfinite(direct_pot))

    rel_diff = np.linalg.norm(split_pot - direct_pot) / max(
        1.0,
        np.linalg.norm(direct_pot),
    )
    assert rel_diff < rel_tol, (
        f"{mismatch_label} (rel_diff={rel_diff:.3e})"
    )


def _run_3d_helmholtz_pde_case(
    ctx,
    queue,
    near_field_tables,
    *,
    q_order,
    nlevels,
    fmm_order,
    wave_number,
    helmholtz_split=False,
    helmholtz_split_order=1,
    helmholtz_split_smooth_quad_order=None,
    helmholtz_split_term_tables=None,
    helmholtz_split_order1_legacy_subtraction=False,
    out_kernel=None,
    source_extra_kwargs=None,
    compute_pde_residual=True,
    patch_h=0.28,
    patch_order=5,
    return_state=False,
):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import HelmholtzKernel
    from sumpy.point_calculus import CalculusPatch

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    dim = 3
    mesh = mg.MeshGen3D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, source_weights, tree, traversal = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    source_coords_host = np.array([coords.get(queue) for coords in q_points])
    x = source_coords_host[0]
    y = source_coords_host[1]
    z = source_coords_host[2]

    source_vals_host = _helmholtz_complex_source_profile_3d(x, y, z)
    source_vals = cl.array.to_device(
        queue,
        np.ascontiguousarray(source_vals_host.astype(np.complex128)),
    )

    knl = HelmholtzKernel(dim)
    out_knl = out_kernel if out_kernel is not None else knl

    if source_extra_kwargs is None:
        source_extra_kwargs = {}
    source_extra_kwargs = _normalize_directional_source_kwargs(
        queue,
        out_knl,
        source_extra_kwargs,
        nsources=source_vals_host.size,
    )

    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(knl)

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        [out_knl],
        exclude_self=True,
    )

    self_extra_kwargs = {}
    if tree.sources_are_targets:
        self_extra_kwargs = {
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        }

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=traversal,
        near_field_table=near_field_tables,
        dtype=np.complex128,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        source_extra_kwargs=source_extra_kwargs,
        kernel_extra_kwargs={knl.helmholtz_k_name: wave_number},
        self_extra_kwargs=self_extra_kwargs,
        helmholtz_split=helmholtz_split,
        helmholtz_split_order=helmholtz_split_order,
        helmholtz_split_smooth_quad_order=helmholtz_split_smooth_quad_order,
        helmholtz_split_term_tables=helmholtz_split_term_tables,
        helmholtz_split_order1_legacy_subtraction=(
            helmholtz_split_order1_legacy_subtraction
        ),
    )

    weighted_sources = source_vals * source_weights
    (fmm_potentials,) = drive_volume_fmm(
        traversal,
        wrangler,
        weighted_sources,
        source_vals,
        direct_evaluation=False,
        list1_only=False,
    )
    result = {
        "tree_sources_are_targets": bool(tree.sources_are_targets),
        "n_points": int(source_vals_host.size),
    }

    if compute_pde_residual:
        patch = CalculusPatch(
            center=[0.0, 0.0, 0.0], h=float(patch_h), order=patch_order
        )
        result["rel_pde_residual"] = _compute_helmholtz_patch_rel_residual(
            queue,
            traversal,
            wrangler,
            fmm_potentials,
            wave_number=float(wave_number),
            patch=patch,
            patch_coords=(patch.x, patch.y, patch.z),
            source_profile=_helmholtz_complex_source_profile_3d,
        )

    if return_state:
        result.update(
            {
                "traversal": traversal,
                "wrangler": wrangler,
                "potentials": fmm_potentials,
                "wave_number": float(wave_number),
            }
        )

    return result


def _run_2d_helmholtz_pde_case(
    ctx,
    queue,
    near_field_table,
    *,
    q_order,
    nlevels,
    fmm_order,
    wave_number,
    helmholtz_split=False,
    helmholtz_split_order=1,
    helmholtz_split_smooth_quad_order=None,
    helmholtz_split_auto_config=None,
    helmholtz_split_term_tables=None,
    helmholtz_split_order1_legacy_subtraction=False,
    out_kernel=None,
    source_extra_kwargs=None,
    list1_extra_kwargs=None,
    direct_evaluation=False,
    compute_pde_residual=True,
    patch_h=0.36,
    patch_order=7,
    return_state=False,
):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import HelmholtzKernel
    from sumpy.point_calculus import CalculusPatch

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    dim = 2
    mesh = mg.MeshGen2D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, source_weights, tree, traversal = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    source_coords_host = np.array([coords.get(queue) for coords in q_points])
    x = source_coords_host[0]
    y = source_coords_host[1]

    source_vals_host = _helmholtz_complex_source_profile_2d(x, y)
    source_vals = cl.array.to_device(
        queue,
        np.ascontiguousarray(source_vals_host.astype(np.complex128)),
    )

    knl = HelmholtzKernel(dim)
    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(knl)

    out_knl = out_kernel if out_kernel is not None else knl

    if source_extra_kwargs is None:
        source_extra_kwargs = {}
    source_extra_kwargs = _normalize_directional_source_kwargs(
        queue,
        out_knl,
        source_extra_kwargs,
        nsources=source_vals_host.size,
    )

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        [out_knl],
        exclude_self=True,
    )

    self_extra_kwargs = {}
    if tree.sources_are_targets:
        self_extra_kwargs = {
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        }

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=traversal,
        near_field_table=near_field_table,
        dtype=np.complex128,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        source_extra_kwargs=source_extra_kwargs,
        kernel_extra_kwargs={knl.helmholtz_k_name: wave_number},
        self_extra_kwargs=self_extra_kwargs,
        list1_extra_kwargs=list1_extra_kwargs,
        helmholtz_split=helmholtz_split,
        helmholtz_split_order=helmholtz_split_order,
        helmholtz_split_smooth_quad_order=helmholtz_split_smooth_quad_order,
        helmholtz_split_auto_config=helmholtz_split_auto_config,
        helmholtz_split_term_tables=helmholtz_split_term_tables,
        helmholtz_split_order1_legacy_subtraction=(
            helmholtz_split_order1_legacy_subtraction
        ),
    )

    weighted_sources = source_vals * source_weights
    (fmm_potentials,) = drive_volume_fmm(
        traversal,
        wrangler,
        weighted_sources,
        source_vals,
        direct_evaluation=direct_evaluation,
        list1_only=False,
    )

    result = {"n_points": int(source_vals_host.size)}

    if compute_pde_residual:
        patch = CalculusPatch(center=[0.0, 0.0], h=float(patch_h), order=patch_order)
        result["rel_pde_residual"] = _compute_helmholtz_patch_rel_residual(
            queue,
            traversal,
            wrangler,
            fmm_potentials,
            wave_number=float(wave_number),
            patch=patch,
            patch_coords=(patch.x, patch.y),
            source_profile=_helmholtz_complex_source_profile_2d,
        )

    if return_state:
        result.update(
            {
                "traversal": traversal,
                "wrangler": wrangler,
                "potentials": fmm_potentials,
                "wave_number": float(wave_number),
            }
        )

    return result


def _run_2d_helmholtz_multi_output_case(
    ctx,
    queue,
    near_field_table,
    *,
    target_kernels,
    q_order,
    nlevels,
    fmm_order,
    wave_number,
    helmholtz_split=False,
    helmholtz_split_order=1,
    helmholtz_split_smooth_quad_order=None,
    source_extra_kwargs=None,
    list1_extra_kwargs=None,
    direct_evaluation=False,
    return_state=False,
):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import HelmholtzKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    target_kernels = list(target_kernels)
    if not target_kernels:
        raise ValueError("target_kernels cannot be empty")

    dim = 2
    mesh = mg.MeshGen2D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, source_weights, tree, traversal = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    source_coords_host = np.array([coords.get(queue) for coords in q_points])
    x = source_coords_host[0]
    y = source_coords_host[1]

    source_vals_host = _helmholtz_complex_source_profile_2d(x, y)
    source_vals = cl.array.to_device(
        queue,
        np.ascontiguousarray(source_vals_host.astype(np.complex128)),
    )

    knl = HelmholtzKernel(dim)
    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(knl)

    if source_extra_kwargs is None:
        source_extra_kwargs = {}
    for out_knl in target_kernels:
        source_extra_kwargs = _normalize_directional_source_kwargs(
            queue,
            out_knl,
            source_extra_kwargs,
            nsources=source_vals_host.size,
        )

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        target_kernels,
        exclude_self=True,
    )

    self_extra_kwargs = {}
    if tree.sources_are_targets:
        self_extra_kwargs = {
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        }

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=traversal,
        near_field_table=near_field_table,
        dtype=np.complex128,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        source_extra_kwargs=source_extra_kwargs,
        kernel_extra_kwargs={knl.helmholtz_k_name: wave_number},
        self_extra_kwargs=self_extra_kwargs,
        list1_extra_kwargs=list1_extra_kwargs,
        helmholtz_split=helmholtz_split,
        helmholtz_split_order=helmholtz_split_order,
        helmholtz_split_smooth_quad_order=helmholtz_split_smooth_quad_order,
    )

    weighted_sources = source_vals * source_weights
    fmm_potentials = drive_volume_fmm(
        traversal,
        wrangler,
        weighted_sources,
        source_vals,
        direct_evaluation=direct_evaluation,
        list1_only=False,
    )

    result = {
        "potentials": fmm_potentials,
        "n_points": int(source_vals_host.size),
    }
    if return_state:
        result["wrangler"] = wrangler
        result["traversal"] = traversal

    return result


def _run_2d_yukawa_split_case(
    ctx,
    queue,
    near_field_table,
    *,
    q_order,
    nlevels,
    fmm_order,
    lam,
    helmholtz_split=False,
    helmholtz_split_order=1,
    helmholtz_split_smooth_quad_order=None,
    helmholtz_split_auto_config=None,
    out_kernel=None,
    source_extra_kwargs=None,
    direct_evaluation=False,
    return_state=False,
):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import YukawaKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    if np.imag(np.complex128(lam)) != 0.0:
        raise NotImplementedError(
            "Yukawa FMM path currently requires real lam; use HelmholtzKernel for mixed complex k"
        )

    if source_extra_kwargs is None:
        source_extra_kwargs = {}

    dim = 2
    mesh = mg.MeshGen2D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, source_weights, tree, traversal = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    source_coords_host = np.array([coords.get(queue) for coords in q_points])
    x = source_coords_host[0]
    y = source_coords_host[1]

    knl = YukawaKernel(dim)
    out_knl = out_kernel if out_kernel is not None else knl

    source_vals_host = np.exp(-35.0 * ((x + 0.11) ** 2 + (y - 0.07) ** 2))
    source_extra_kwargs = _normalize_directional_source_kwargs(
        queue,
        out_knl,
        source_extra_kwargs,
        nsources=source_vals_host.size,
    )

    is_complex_output = bool(getattr(out_knl, "is_complex_valued", False))
    value_dtype = (
        np.complex128 if (helmholtz_split or is_complex_output) else np.float64
    )
    source_vals = cl.array.to_device(
        queue,
        np.ascontiguousarray(source_vals_host.astype(value_dtype)),
    )

    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(knl)

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        [out_knl],
        exclude_self=True,
    )

    self_extra_kwargs = {}
    if tree.sources_are_targets:
        self_extra_kwargs = {
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        }

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=traversal,
        near_field_table=near_field_table,
        dtype=value_dtype,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        source_extra_kwargs=source_extra_kwargs,
        kernel_extra_kwargs={knl.yukawa_lambda_name: lam},
        self_extra_kwargs=self_extra_kwargs,
        helmholtz_split=helmholtz_split,
        helmholtz_split_order=helmholtz_split_order,
        helmholtz_split_smooth_quad_order=helmholtz_split_smooth_quad_order,
        helmholtz_split_auto_config=helmholtz_split_auto_config,
    )

    weighted_sources = source_vals * source_weights.astype(value_dtype)
    (fmm_potentials,) = drive_volume_fmm(
        traversal,
        wrangler,
        weighted_sources,
        source_vals,
        direct_evaluation=direct_evaluation,
        list1_only=False,
    )

    result = {
        "potentials": fmm_potentials,
        "n_points": int(source_vals_host.size),
    }

    if return_state:
        result["wrangler"] = wrangler
        result["traversal"] = traversal

    return result


def _run_3d_yukawa_split_case(
    ctx,
    queue,
    near_field_table,
    *,
    q_order,
    nlevels,
    fmm_order,
    lam,
    helmholtz_split=False,
    helmholtz_split_order=1,
    helmholtz_split_smooth_quad_order=None,
    helmholtz_split_auto_config=None,
    out_kernel=None,
    source_extra_kwargs=None,
    direct_evaluation=False,
    return_state=False,
):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import YukawaKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    if np.imag(np.complex128(lam)) != 0.0:
        raise NotImplementedError(
            "Yukawa FMM path currently requires real lam; use HelmholtzKernel for mixed complex k"
        )

    if source_extra_kwargs is None:
        source_extra_kwargs = {}

    dim = 3
    mesh = mg.MeshGen3D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, source_weights, tree, traversal = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    source_coords_host = np.array([coords.get(queue) for coords in q_points])
    x = source_coords_host[0]
    y = source_coords_host[1]
    z = source_coords_host[2]

    knl = YukawaKernel(dim)
    out_knl = out_kernel if out_kernel is not None else knl

    source_vals_host = np.exp(
        -14.0 * ((x + 0.1) ** 2 + (y - 0.08) ** 2 + (z + 0.06) ** 2)
    )
    source_extra_kwargs = _normalize_directional_source_kwargs(
        queue,
        out_knl,
        source_extra_kwargs,
        nsources=source_vals_host.size,
    )

    is_complex_output = bool(getattr(out_knl, "is_complex_valued", False))
    value_dtype = (
        np.complex128 if (helmholtz_split or is_complex_output) else np.float64
    )
    source_vals = cl.array.to_device(
        queue,
        np.ascontiguousarray(source_vals_host.astype(value_dtype)),
    )

    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(knl)

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        [out_knl],
        exclude_self=True,
    )

    self_extra_kwargs = {}
    if tree.sources_are_targets:
        self_extra_kwargs = {
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        }

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=traversal,
        near_field_table=near_field_table,
        dtype=value_dtype,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        source_extra_kwargs=source_extra_kwargs,
        kernel_extra_kwargs={knl.yukawa_lambda_name: lam},
        self_extra_kwargs=self_extra_kwargs,
        helmholtz_split=helmholtz_split,
        helmholtz_split_order=helmholtz_split_order,
        helmholtz_split_smooth_quad_order=helmholtz_split_smooth_quad_order,
        helmholtz_split_auto_config=helmholtz_split_auto_config,
    )

    weighted_sources = source_vals * source_weights.astype(value_dtype)
    (fmm_potentials,) = drive_volume_fmm(
        traversal,
        wrangler,
        weighted_sources,
        source_vals,
        direct_evaluation=direct_evaluation,
        list1_only=False,
    )

    result = {
        "potentials": fmm_potentials,
        "n_points": int(source_vals_host.size),
    }

    if return_state:
        result["wrangler"] = wrangler
        result["traversal"] = traversal

    return result


def _run_3d_gaussian_case(
    ctx,
    queue,
    table,
    *,
    q_order,
    nlevels,
    fmm_order,
    split_targets,
    return_state=False,
    tree_mode="mesh_aligned",
    alpha=80.0,
):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import LaplaceKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    dim = 3

    def rhs_f(x, y, z):
        r2 = x * x + y * y + z * z
        return (2 * dim * alpha - 4 * alpha * alpha * r2) * np.exp(-alpha * r2)

    def u_exact(x, y, z):
        return np.exp(-alpha * (x * x + y * y + z * z))

    mesh = mg.MeshGen3D(q_order, nlevels, -0.5, 0.5, queue=queue)

    if tree_mode == "mesh_aligned":
        from dataclasses import replace

        from boxtree.array_context import PyOpenCLArrayContext
        from boxtree.traversal import FMMTraversalBuilder

        from volumential.volume_fmm import _clone_source_side_tree_as_targets

        q_points, source_weights, tree, traversal = mg.build_geometry_info(
            ctx,
            queue,
            dim,
            q_order,
            mesh,
            bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
        )
        source_coords_host = np.array([coords.get(queue) for coords in q_points])
        source_points_host = np.ascontiguousarray(source_coords_host.T)
        source_vals = cl.array.to_device(
            queue,
            np.ascontiguousarray(
                rhs_f(
                    source_coords_host[0],
                    source_coords_host[1],
                    source_coords_host[2],
                )
            ),
        )

        if split_targets:
            split_tree = _clone_source_side_tree_as_targets(tree, queue)
            if split_tree is None:
                raise ValueError("unable to build split target tree from source tree")

            split_tree = replace(split_tree, sources_are_targets=False)

            actx = PyOpenCLArrayContext(queue)
            tg = FMMTraversalBuilder(actx)
            traversal, _ = tg(actx, split_tree)
            tree = split_tree
    elif tree_mode == "treebuilder":
        from boxtree import TreeBuilder
        from boxtree.array_context import PyOpenCLArrayContext
        from boxtree.traversal import FMMTraversalBuilder
        from pytools.obj_array import new_1d as obj_array_1d

        source_points_host = np.ascontiguousarray(mesh.get_q_points())
        source_weights_host = np.ascontiguousarray(mesh.get_q_weights())
        source_points_t = np.ascontiguousarray(source_points_host.T)

        source_points = obj_array_1d(
            [
                cl.array.to_device(queue, source_points_t[iaxis])
                for iaxis in range(source_points_t.shape[0])
            ]
        )
        source_vals = cl.array.to_device(
            queue,
            np.ascontiguousarray(
                rhs_f(
                    source_points_host[:, 0],
                    source_points_host[:, 1],
                    source_points_host[:, 2],
                )
            ),
        )
        source_weights = cl.array.to_device(queue, source_weights_host)

        actx = PyOpenCLArrayContext(queue)
        tb = TreeBuilder(actx)
        targets = source_points if split_targets else None
        tree, _ = tb(
            actx,
            particles=source_points,
            targets=targets,
            max_particles_in_box=q_order**3 * 8 - 1,
            kind="adaptive-level-restricted",
        )

        tg = FMMTraversalBuilder(actx)
        traversal, _ = tg(actx, tree)
    else:
        raise ValueError(f"unknown tree_mode '{tree_mode}'")

    knl = LaplaceKernel(dim)
    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(knl)

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        [knl],
        exclude_self=True,
    )

    self_extra_kwargs = {}
    if tree.sources_are_targets:
        self_extra_kwargs = {
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        }

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=traversal,
        near_field_table=table,
        dtype=np.float64,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        self_extra_kwargs=self_extra_kwargs,
    )

    (potentials,) = drive_volume_fmm(
        traversal,
        wrangler,
        source_vals * source_weights,
        source_vals,
        direct_evaluation=False,
        list1_only=False,
    )

    exact = u_exact(
        source_points_host[:, 0],
        source_points_host[:, 1],
        source_points_host[:, 2],
    )
    abs_err = np.abs(potentials.get(queue) - exact)
    rel_l2 = np.linalg.norm(abs_err) / np.linalg.norm(exact)

    result = {
        "tree_sources_are_targets": bool(tree.sources_are_targets),
        "n_points": int(source_points_host.shape[0]),
        "root_extent": float(tree.root_extent),
        "rel_l2": float(rel_l2),
        "alpha": alpha,
    }

    if return_state:
        result.update(
            {
                "traversal": traversal,
                "wrangler": wrangler,
                "potentials": potentials,
                "source_vals": source_vals,
                "source_weights": source_weights,
            }
        )

    return result


def test_volume_fmm_strict_guard_rejects_split_tree_source_nodes(tmp_path, monkeypatch):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 2
    table = _get_laplace_3d_table(
        queue,
        tmp_path / "nft-strict-guard-3d.sqlite",
        q_order,
    )

    monkeypatch.setenv("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE", "1")
    with pytest.raises(ValueError, match="targets=None"):
        _run_3d_gaussian_case(
            ctx,
            queue,
            table,
            q_order=q_order,
            nlevels=2,
            fmm_order=8,
            split_targets=True,
            tree_mode="treebuilder",
        )


@pytest.mark.full_accuracy
def test_volume_fmm_split_tree_auto_interpolation_matches_manual_backends(tmp_path):
    from boxtree.area_query import AreaQueryBuilder
    from boxtree.array_context import PyOpenCLArrayContext
    from pytools.obj_array import new_1d as obj_array_1d

    from volumential.volume_fmm import (
        _build_source_only_wrangler,
        drive_volume_fmm,
        interpolate_volume_potential,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 2
    table = _get_laplace_3d_table(
        queue,
        tmp_path / "nft-split-tree-auto-interp.sqlite",
        q_order,
    )

    split_tree_case = _run_3d_gaussian_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=12,
        split_targets=True,
        return_state=True,
        tree_mode="mesh_aligned",
    )

    assert not split_tree_case["tree_sources_are_targets"]

    split_traversal = split_tree_case["traversal"]
    split_wrangler = split_tree_case["wrangler"]
    source_vals = split_tree_case["source_vals"]
    source_weights = split_tree_case["source_weights"]

    source_traversal, source_wrangler = _build_source_only_wrangler(
        split_traversal,
        split_wrangler,
        queue,
    )
    assert source_traversal.tree.sources_are_targets

    (source_potential_tree_order,) = drive_volume_fmm(
        source_traversal,
        source_wrangler,
        source_vals * source_weights,
        source_vals,
        direct_evaluation=False,
        reorder_sources=True,
        reorder_potentials=False,
        auto_interpolate_targets=False,
    )

    interp_kwargs = {
        "potential_in_tree_order": True,
        "use_mode_to_source_ids": True,
    }

    interp_tree_default = interpolate_volume_potential(
        split_traversal.tree.targets,
        split_traversal,
        split_wrangler,
        source_potential_tree_order,
        **interp_kwargs,
    )

    boxtree_actx = PyOpenCLArrayContext(queue)
    aq_builder = AreaQueryBuilder(boxtree_actx)
    target_radii = cl.array.to_device(
        queue,
        np.full(
            split_traversal.tree.ntargets,
            1.0e-12,
            dtype=split_traversal.tree.coord_dtype,
        ),
    )
    area_query, _ = aq_builder(
        boxtree_actx,
        split_traversal.tree,
        split_traversal.tree.targets,
        target_radii,
    )
    interp_tree_prebuilt = interpolate_volume_potential(
        split_traversal.tree.targets,
        split_traversal,
        split_wrangler,
        source_potential_tree_order,
        leaves_near_ball_starts=area_query.leaves_near_ball_starts,
        leaves_near_ball_lists=area_query.leaves_near_ball_lists,
        **interp_kwargs,
    )

    def _to_user_order_host(potential_tree_order):
        result = split_wrangler.reorder_potentials(obj_array_1d([potential_tree_order]))
        result = split_wrangler.finalize_potentials(result)
        return result[0].get(queue)

    auto_host = split_tree_case["potentials"].get(queue)
    interp_default_host = _to_user_order_host(interp_tree_default)
    interp_prebuilt_host = _to_user_order_host(interp_tree_prebuilt)

    assert np.all(np.isfinite(interp_default_host))
    assert np.all(np.isfinite(interp_prebuilt_host))
    assert np.allclose(
        interp_default_host,
        interp_prebuilt_host,
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    assert np.allclose(auto_host, interp_default_host, rtol=1.0e-11, atol=1.0e-11)


@pytest.mark.full_accuracy
def test_volume_fmm_3d_gaussian_convergence_regression(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 3
    table = _get_laplace_3d_table(
        queue,
        tmp_path / "nft-convergence-3d.sqlite",
        q_order,
    )

    coarse = _run_3d_gaussian_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=12,
        split_targets=False,
        tree_mode="mesh_aligned",
    )
    fine = _run_3d_gaussian_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=4,
        fmm_order=12,
        split_targets=False,
        tree_mode="mesh_aligned",
    )

    err_ratio = fine["rel_l2"] / coarse["rel_l2"]
    observed_order = -np.log2(err_ratio)

    assert coarse["tree_sources_are_targets"]
    assert fine["tree_sources_are_targets"]
    assert abs(coarse["root_extent"] - 1.0) < 1.0e-12
    assert abs(fine["root_extent"] - 1.0) < 1.0e-12
    assert err_ratio < 0.2, (
        "3D regression: rel-L2 error did not improve enough under refinement "
        f"(coarse={coarse['rel_l2']:.3e}, fine={fine['rel_l2']:.3e}, "
        f"ratio={err_ratio:.3f})"
    )
    assert observed_order > 2.0, (
        "3D regression: observed refinement order is too low "
        f"(order={observed_order:.3f}, coarse={coarse['rel_l2']:.3e}, "
        f"fine={fine['rel_l2']:.3e}, points={coarse['n_points']}->{fine['n_points']})"
    )


@pytest.mark.full_accuracy
@pytest.mark.parametrize(
    ("q_order", "max_rel_pde_residual"),
    [
        (2, 4.5),
        (3, 8.0e-1),
    ],
)
def test_volume_fmm_3d_helmholtz_pde_residual_is_bounded(
    tmp_path,
    q_order,
    max_rel_pde_residual,
):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    wave_number = 6.0
    nlevels = 3
    tables = _get_helmholtz_3d_tables(
        queue,
        tmp_path / f"nft-helmholtz3d-q{q_order}.sqlite",
        q_order,
        wave_number,
        max_source_box_level=nlevels,
    )
    result = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        tables,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=14,
        wave_number=wave_number,
    )

    assert result["tree_sources_are_targets"]
    assert np.isfinite(result["rel_pde_residual"])
    assert result["rel_pde_residual"] < max_rel_pde_residual, (
        "3D Helmholtz PDE regression: relative residual is too large "
        f"(q_order={q_order}, rel_res={result['rel_pde_residual']:.3e}, "
        f"threshold={max_rel_pde_residual:.3e}, n_points={result['n_points']})"
    )


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_q_order_improves_pde_residual(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    wave_number = 6.0
    nlevels = 3
    coarse_tables = _get_helmholtz_3d_tables(
        queue,
        tmp_path / "nft-helmholtz3d-q2.sqlite",
        2,
        wave_number,
        max_source_box_level=nlevels,
    )
    fine_tables = _get_helmholtz_3d_tables(
        queue,
        tmp_path / "nft-helmholtz3d-q3.sqlite",
        3,
        wave_number,
        max_source_box_level=nlevels,
    )

    coarse = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        coarse_tables,
        q_order=2,
        nlevels=nlevels,
        fmm_order=14,
        wave_number=wave_number,
    )
    fine = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        fine_tables,
        q_order=3,
        nlevels=nlevels,
        fmm_order=14,
        wave_number=wave_number,
    )

    assert fine["rel_pde_residual"] < 0.2 * coarse["rel_pde_residual"], (
        "3D Helmholtz PDE regression: increasing q_order did not improve residual "
        f"(q2={coarse['rel_pde_residual']:.3e}, "
        f"q3={fine['rel_pde_residual']:.3e})"
    )


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_calculus_patch_residual_regression(tmp_path):
    from pytools.obj_array import new_1d as obj_array_1d
    from sumpy.point_calculus import CalculusPatch

    from volumential.volume_fmm import interpolate_volume_potential

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 3
    wave_number = 6.0

    coarse_nlevels = 3
    fine_nlevels = 4

    coarse_tables = _get_helmholtz_3d_tables(
        queue,
        tmp_path / "nft-helmholtz3d-calculus-coarse.sqlite",
        q_order,
        wave_number,
        max_source_box_level=coarse_nlevels,
    )
    fine_tables = _get_helmholtz_3d_tables(
        queue,
        tmp_path / "nft-helmholtz3d-calculus-fine.sqlite",
        q_order,
        wave_number,
        max_source_box_level=fine_nlevels,
    )

    coarse = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        coarse_tables,
        q_order=q_order,
        nlevels=coarse_nlevels,
        fmm_order=12,
        wave_number=wave_number,
        compute_pde_residual=False,
        return_state=True,
    )
    fine = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        fine_tables,
        q_order=q_order,
        nlevels=fine_nlevels,
        fmm_order=12,
        wave_number=wave_number,
        compute_pde_residual=False,
        return_state=True,
    )

    patch = CalculusPatch(center=[0.0, 0.0, 0.0], h=0.28, order=5)
    patch_targets = obj_array_1d(
        [
            cl.array.to_device(queue, np.ascontiguousarray(patch.x)),
            cl.array.to_device(queue, np.ascontiguousarray(patch.y)),
            cl.array.to_device(queue, np.ascontiguousarray(patch.z)),
        ]
    )

    u_patch_coarse = interpolate_volume_potential(
        patch_targets,
        coarse["traversal"],
        coarse["wrangler"],
        coarse["potentials"],
    ).get(queue)
    u_patch_fine = interpolate_volume_potential(
        patch_targets,
        fine["traversal"],
        fine["wrangler"],
        fine["potentials"],
    ).get(queue)

    rho_patch = _helmholtz_complex_source_profile_3d(patch.x, patch.y, patch.z)
    helmholtz_sq = wave_number * wave_number
    rel_residual_coarse = np.linalg.norm(
        -patch.laplace(u_patch_coarse) - helmholtz_sq * u_patch_coarse - rho_patch
    ) / np.linalg.norm(rho_patch)
    rel_residual_fine = np.linalg.norm(
        -patch.laplace(u_patch_fine) - helmholtz_sq * u_patch_fine - rho_patch
    ) / np.linalg.norm(rho_patch)

    assert rel_residual_fine < rel_residual_coarse, (
        "3D Helmholtz calculus-patch residual did not improve under refinement "
        f"(coarse={rel_residual_coarse:.3e}, fine={rel_residual_fine:.3e})"
    )
    assert rel_residual_fine < 0.6 * rel_residual_coarse, (
        "3D Helmholtz calculus-patch residual improvement is too weak under "
        f"refinement (coarse={rel_residual_coarse:.3e}, "
        f"fine={rel_residual_fine:.3e})"
    )
    assert rel_residual_fine < 2.5e-1, (
        "3D Helmholtz calculus-patch residual remains too large after refinement "
        f"(fine={rel_residual_fine:.3e}, coarse={rel_residual_coarse:.3e})"
    )


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_multilevel_matches_active_single_level(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 2
    nlevels = 2
    wave_number = 6.0

    tables = _get_helmholtz_3d_tables(
        queue,
        tmp_path / "nft-helmholtz3d-selector.sqlite",
        q_order,
        wave_number,
        max_source_box_level=nlevels,
    )
    active_level_single_table = tables[nlevels - 1]

    multilevel = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        tables,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=10,
        wave_number=wave_number,
        compute_pde_residual=False,
        return_state=True,
    )
    single_level = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        active_level_single_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=10,
        wave_number=wave_number,
        compute_pde_residual=False,
        return_state=True,
    )

    pot_multilevel = multilevel["potentials"].get(queue)
    pot_single = single_level["potentials"].get(queue)
    rel_l2 = np.linalg.norm(pot_multilevel - pot_single) / np.linalg.norm(pot_single)

    assert rel_l2 < 1.0e-13, (
        "3D Helmholtz multilevel selector mismatch: multilevel and active-level "
        f"single-table results diverged (rel_l2={rel_l2:.3e})"
    )


def test_volume_fmm_3d_helmholtz_single_table_level_mismatch_raises(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 2
    nlevels = 2
    wave_number = 6.0

    mismatched_table = _get_helmholtz_3d_tables(
        queue,
        tmp_path / "nft-helmholtz3d-mismatch.sqlite",
        q_order,
        wave_number,
        max_source_box_level=0,
    )[0]

    with pytest.raises(RuntimeError, match="Single near-field table level mismatch"):
        _run_3d_helmholtz_pde_case(
            ctx,
            queue,
            mismatched_table,
            q_order=q_order,
            nlevels=nlevels,
            fmm_order=10,
            wave_number=wave_number,
            compute_pde_residual=False,
            return_state=False,
        )


def test_list1_helmholtz_infer_scaling_rejected():
    from sumpy.kernel import HelmholtzKernel

    from volumential.list1 import NearFieldFromCSR

    with pytest.raises(RuntimeError, match="infer_kernel_scaling is unsupported"):
        NearFieldFromCSR(
            HelmholtzKernel(3),
            {
                "n_tables": 1,
                "n_q_points": 1,
                "n_cases": 1,
                "n_table_entries": 1,
            },
            potential_kind=1,
            infer_kernel_scaling=True,
        )


def test_list1_scaling_policy_documents_per_level_tables_for_helmholtz():
    from sumpy.kernel import HelmholtzKernel

    from volumential.list1 import NearFieldFromCSR

    near_field = NearFieldFromCSR(
        HelmholtzKernel(3),
        {
            "n_tables": 3,
            "n_q_points": 1,
            "n_cases": 1,
            "n_table_entries": 1,
        },
        potential_kind=1,
    )

    policy = near_field.get_kernel_scaling_policy()
    assert policy.mode == "per_level_tables"
    assert not policy.infer_kernel_scaling
    assert not policy.single_table_scaling_supported
    assert policy.reference_table_level is None
    assert policy.scaling_code == "1.0"
    assert policy.displacement_code == "0.0"
    assert "sbox_level" in policy.table_level_code
    assert policy.scaling_code == near_field.codegen_compute_scaling()
    assert policy.displacement_code == near_field.codegen_compute_displacement()
    assert policy.table_level_code == near_field.codegen_get_table_level()


def test_list1_scaling_policy_documents_fixed_single_table_for_helmholtz():
    from sumpy.kernel import HelmholtzKernel

    from volumential.list1 import NearFieldFromCSR

    near_field = NearFieldFromCSR(
        HelmholtzKernel(3),
        {
            "n_tables": 1,
            "n_q_points": 1,
            "n_cases": 1,
            "n_table_entries": 1,
        },
        potential_kind=1,
    )

    policy = near_field.get_kernel_scaling_policy()
    assert policy.mode == "fixed_single_table"
    assert not policy.infer_kernel_scaling
    assert not policy.single_table_scaling_supported
    assert policy.reference_table_level == 0
    assert policy.scaling_code == "1.0"
    assert policy.displacement_code == "0.0"
    assert policy.table_level_code == "0.0"
    assert "runtime checks reject mixed source levels" in policy.notes
    assert policy.scaling_code == near_field.codegen_compute_scaling()
    assert policy.displacement_code == near_field.codegen_compute_displacement()
    assert policy.table_level_code == near_field.codegen_get_table_level()


def test_list1_laplace_derivative_infer_scaling_is_first_order():
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        LaplaceKernel,
    )

    from volumential.list1 import NearFieldFromCSR

    table_shapes = {
        "n_tables": 1,
        "n_q_points": 1,
        "n_cases": 1,
        "n_table_entries": 1,
    }

    for out_knl in (
        AxisTargetDerivative(0, LaplaceKernel(3)),
        AxisSourceDerivative(1, LaplaceKernel(3)),
    ):
        near_field = NearFieldFromCSR(out_knl, table_shapes, potential_kind=1)
        scaling = "".join(near_field.codegen_compute_scaling().split())
        assert scaling == "sbox_extent/table_root_extent"


def test_list1_laplace_scaling_policy_documents_canonical_table():
    from sumpy.kernel import LaplaceKernel

    from volumential.list1 import NearFieldFromCSR

    near_field = NearFieldFromCSR(
        LaplaceKernel(2),
        {
            "n_tables": 1,
            "n_q_points": 1,
            "n_cases": 1,
            "n_table_entries": 1,
        },
        potential_kind=1,
    )

    policy = near_field.get_kernel_scaling_policy()
    assert policy.mode == "canonical_single_table"
    assert policy.infer_kernel_scaling
    assert policy.single_table_scaling_supported
    assert policy.reference_table_level == 0
    assert "sbox_extent" in policy.scaling_code
    assert "log(sbox_extent / table_root_extent)" in policy.displacement_code
    assert policy.table_level_code == "0.0"
    assert policy.scaling_code == near_field.codegen_compute_scaling()
    assert policy.displacement_code == near_field.codegen_compute_displacement()
    assert policy.table_level_code == near_field.codegen_get_table_level()


def test_list1_custom_scaling_policy_documents_user_code():
    from sumpy.kernel import HelmholtzKernel

    from volumential.list1 import NearFieldFromCSR

    near_field = NearFieldFromCSR(
        HelmholtzKernel(3),
        {
            "n_tables": 1,
            "n_q_points": 1,
            "n_cases": 1,
            "n_table_entries": 1,
        },
        potential_kind=1,
        kernel_scaling_code="2 * BOX_extent",
        kernel_displacement_code="BOX_level",
    )

    policy = near_field.get_kernel_scaling_policy()
    assert policy.mode == "custom_single_table"
    assert not policy.infer_kernel_scaling
    assert policy.single_table_scaling_supported
    assert policy.reference_table_level == 0
    assert policy.scaling_code == "2 * sbox_extent"
    assert policy.displacement_code == "sbox_level"
    assert policy.table_level_code == "0.0"
    assert policy.scaling_code == near_field.codegen_compute_scaling()
    assert policy.displacement_code == near_field.codegen_compute_displacement()
    assert policy.table_level_code == near_field.codegen_get_table_level()


def test_list1_laplace_2d_derivative_infer_scaling_has_no_log_displacement():
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        LaplaceKernel,
    )

    from volumential.list1 import NearFieldFromCSR

    table_shapes = {
        "n_tables": 1,
        "n_q_points": 1,
        "n_cases": 1,
        "n_table_entries": 1,
    }

    for out_knl in (
        AxisTargetDerivative(0, LaplaceKernel(2)),
        AxisSourceDerivative(1, LaplaceKernel(2)),
    ):
        near_field = NearFieldFromCSR(out_knl, table_shapes, potential_kind=1)
        displacement = "".join(near_field.codegen_compute_displacement().split())
        assert displacement == "0.0"


def test_source_kernel_derivation_preserves_source_derivatives():
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        LaplaceKernel,
    )

    from volumential.expansion_wrangler_fpnd import (
        _derive_source_kernels_from_target_kernels,
    )

    base_knl = LaplaceKernel(3)

    (source_knl,) = _derive_source_kernels_from_target_kernels(
        [AxisTargetDerivative(1, AxisSourceDerivative(0, base_knl))]
    )
    assert isinstance(source_knl, AxisSourceDerivative)
    assert source_knl.axis == 0
    assert source_knl.inner_kernel == base_knl

    (source_knl_no_source_deriv,) = _derive_source_kernels_from_target_kernels(
        [AxisTargetDerivative(2, base_knl)]
    )
    assert source_knl_no_source_deriv == base_knl

    source_knls = _derive_source_kernels_from_target_kernels(
        [
            AxisTargetDerivative(2, base_knl),
            AxisTargetDerivative(1, AxisSourceDerivative(0, base_knl)),
        ],
        require_single=False,
    )
    assert len(source_knls) == 2
    assert source_knls[0] == base_knl
    assert isinstance(source_knls[1], AxisSourceDerivative)
    assert source_knls[1].axis == 0
    assert source_knls[1].inner_kernel == base_knl

    with pytest.raises(ValueError, match="share a single source-side kernel"):
        _derive_source_kernels_from_target_kernels(
            [base_knl, AxisSourceDerivative(1, base_knl)]
        )


def test_list1_generated_orbit_sign_correction_codegen_uses_distinct_inames():
    import loopy as lp
    from sumpy.kernel import LaplaceKernel

    from volumential.list1 import NearFieldFromCSR

    near_field = NearFieldFromCSR(
        LaplaceKernel(2),
        {
            "n_tables": 1,
            "n_q_points": 1,
            "n_cases": 1,
            "n_table_entries": 1,
            "reconstruction_kind": "generated-orbit",
            "n_reconstruction_transforms": 1,
            "n_reconstruction_lookup_entries": 1,
            "n_reconstruction_lookup_probes": 1,
            "n_reconstruction_sign_lookup_entries": 1,
            "n_reconstruction_sign_lookup_probes": 1,
        },
        potential_kind=1,
    )

    knl = lp.add_dtypes(
        near_field.get_optimized_kernel(),
        {
            "target_boxes": np.int32,
            "box_target_starts": np.int32,
            "neighbor_source_boxes_starts": np.int32,
            "source_boxes": np.int32,
            "box_levels": np.int32,
            "case_indices": np.int32,
            "box_source_starts": np.int32,
            "source_coefs": np.float64,
            "result": np.float64,
            "root_extent": np.float64,
            "encoding_shift": np.float64,
            "box_centers": np.float64,
        },
    )

    lp.generate_code_v2(knl)


def test_helmholtz_split_policy_rejects_mixed_source_target_derivative_chain():
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalSourceDerivative,
        HelmholtzKernel,
    )

    from volumential.expansion_wrangler_fpnd import FPNDExpansionWrangler

    base_knl = HelmholtzKernel(2)
    for out_knl in (
        AxisTargetDerivative(0, AxisSourceDerivative(1, base_knl)),
        AxisTargetDerivative(0, DirectionalSourceDerivative(base_knl, "dir_vec")),
    ):
        wrangler = FPNDExpansionWrangler.__new__(FPNDExpansionWrangler)
        wrangler.tree_indep = SimpleNamespace(target_kernels=[out_knl])

        supported, reason = wrangler._split_target_kernel_support_status()

        assert not supported
        assert "mixed source/target derivative wrapper chains" in reason


def test_helmholtz_split_policy_accepts_single_source_or_target_derivative_chain():
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalSourceDerivative,
        HelmholtzKernel,
    )

    from volumential.expansion_wrangler_fpnd import FPNDExpansionWrangler

    base_knl = HelmholtzKernel(2)

    for out_knl in (
        AxisTargetDerivative(0, base_knl),
        AxisSourceDerivative(1, base_knl),
        DirectionalSourceDerivative(base_knl, "dir_vec"),
    ):
        wrangler = FPNDExpansionWrangler.__new__(FPNDExpansionWrangler)
        wrangler.tree_indep = SimpleNamespace(target_kernels=[out_knl])

        supported, reason = wrangler._split_target_kernel_support_status()

        assert supported, reason


@pytest.mark.full_accuracy
def test_volume_fmm_3d_laplace_source_target_derivative_antisymmetry(tmp_path):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        LaplaceKernel,
    )

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 2
    nlevels = 3
    fmm_order = 10
    axis = 0
    alpha = 20.0
    dim = 3

    target_table = _get_laplace_3d_dx_table(
        queue,
        tmp_path / "nft-laplace3d-target-dx-antisym.sqlite",
        q_order,
        source_box_level=nlevels,
    )
    source_table = _get_laplace_3d_axis_source_derivative_table(
        queue,
        tmp_path / "nft-laplace3d-source-dx-antisym.sqlite",
        q_order,
        axis,
        source_box_level=nlevels,
    )

    mesh = mg.MeshGen3D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, source_weights, tree, traversal = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    source_coords_host = np.array([coords.get(queue) for coords in q_points])
    x = source_coords_host[0]
    y = source_coords_host[1]
    z = source_coords_host[2]

    r2 = x * x + y * y + z * z
    source_vals = cl.array.to_device(
        queue,
        np.ascontiguousarray(
            (2 * dim * alpha - 4 * alpha * alpha * r2) * np.exp(-alpha * r2)
        ),
    )

    base_knl = LaplaceKernel(dim)

    def _run_case(out_knl, near_field_table, *, list1_only=False, exclude_list1=False):
        expn_factory = DefaultExpansionFactory()
        local_expn_class = expn_factory.get_local_expansion_class(base_knl)
        mpole_expn_class = expn_factory.get_multipole_expansion_class(base_knl)

        tree_indep = FPNDTreeIndependentDataForWrangler(
            ctx,
            partial(mpole_expn_class, base_knl),
            partial(local_expn_class, base_knl),
            [out_knl],
            exclude_self=True,
        )

        self_extra_kwargs = {}
        if tree.sources_are_targets:
            self_extra_kwargs = {
                "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
            }

        wrangler = FPNDExpansionWrangler(
            tree_indep=tree_indep,
            queue=queue,
            traversal=traversal,
            near_field_table=near_field_table,
            dtype=np.float64,
            fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
            quad_order=q_order,
            self_extra_kwargs=self_extra_kwargs,
        )

        (potentials,) = drive_volume_fmm(
            traversal,
            wrangler,
            source_vals * source_weights,
            source_vals,
            direct_evaluation=False,
            list1_only=list1_only,
            exclude_list1=exclude_list1,
        )

        return potentials.get(queue)

    full_target = _run_case(
        AxisTargetDerivative(axis, base_knl),
        target_table,
    )
    full_source = _run_case(
        AxisSourceDerivative(axis, base_knl),
        source_table,
    )

    far_target = _run_case(
        AxisTargetDerivative(axis, base_knl),
        target_table,
        exclude_list1=True,
    )
    far_source = _run_case(
        AxisSourceDerivative(axis, base_knl),
        source_table,
        exclude_list1=True,
    )

    assert np.linalg.norm(far_target) > 1.0e-12

    rel_full_antisym = np.linalg.norm(full_source + full_target) / max(
        1.0, np.linalg.norm(full_target)
    )
    rel_far_antisym = np.linalg.norm(far_source + far_target) / max(
        1.0, np.linalg.norm(far_target)
    )

    assert rel_full_antisym < 1.0e-5
    assert rel_far_antisym < 1.0e-5


@pytest.mark.full_accuracy
def test_volume_fmm_3d_laplace_target_derivative_list1_preserves_odd_x_symmetry(
    tmp_path,
):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)

    q_order = 2
    nlevels = 3
    fmm_order = 10
    dim = 3
    axis = 0

    target_table = _get_laplace_3d_dx_table(
        queue,
        tmp_path / "nft-laplace3d-target-dx-list1-odd-sym.sqlite",
        q_order,
        source_box_level=nlevels,
    )

    mesh = mg.MeshGen3D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, source_weights, tree, traversal = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    source_coords_host = np.array([coords.get(queue) for coords in q_points])
    source_vals = cl.array.to_device(
        queue,
        np.ascontiguousarray(np.ones(source_coords_host.shape[1], dtype=np.float64)),
    )

    base_knl = LaplaceKernel(dim)

    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(base_knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(base_knl)

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, base_knl),
        partial(local_expn_class, base_knl),
        [AxisTargetDerivative(axis, base_knl)],
        exclude_self=True,
    )

    self_extra_kwargs = {}
    if tree.sources_are_targets:
        self_extra_kwargs = {
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        }

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=traversal,
        near_field_table=target_table,
        dtype=np.float64,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        self_extra_kwargs=self_extra_kwargs,
    )

    timing = {}
    (target_dx_list1_only,) = drive_volume_fmm(
        traversal,
        wrangler,
        source_vals * source_weights,
        source_vals,
        direct_evaluation=False,
        list1_only=True,
        timing_data=timing,
    )
    assert timing["eval_direct"] > 0
    target_dx_host = target_dx_list1_only.get(queue)

    assert np.linalg.norm(target_dx_host) > 1.0e-12

    source_points = np.ascontiguousarray(source_coords_host.T)

    def _key(point):
        return tuple(np.round(point, decimals=12).tolist())

    point_to_index = {_key(point): i for i, point in enumerate(source_points)}

    odd_errors = []
    for i, point in enumerate(source_points):
        mirrored = point.copy()
        mirrored[axis] *= -1.0
        j = point_to_index.get(_key(mirrored))
        if j is None:
            continue
        odd_errors.append(target_dx_host[i] + target_dx_host[j])

    assert len(odd_errors) == source_points.shape[0]

    rel_odd_symmetry = np.linalg.norm(odd_errors) / max(
        1.0,
        np.linalg.norm(target_dx_host),
    )
    assert rel_odd_symmetry < 1.0e-10


@pytest.mark.full_accuracy
def test_volume_fmm_3d_laplace_target_derivative_matches_scalar_fd_sign(tmp_path):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel
    from sumpy.point_calculus import CalculusPatch

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm, interpolate_volume_potential

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 2
    nlevels = 3
    fmm_order = 12
    alpha = 80.0
    dim = 3
    axis = 0

    scalar_table = _get_laplace_3d_table(
        queue,
        tmp_path / "nft-laplace3d-scalar-sign-check.sqlite",
        q_order,
    )
    target_table = _get_laplace_3d_dx_table(
        queue,
        tmp_path / "nft-laplace3d-target-dx-sign-check.sqlite",
        q_order,
        source_box_level=nlevels,
    )

    mesh = mg.MeshGen3D(q_order, nlevels, -0.5, 0.5, queue=queue)
    q_points, source_weights, tree, traversal = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )

    source_coords_host = np.array([coords.get(queue) for coords in q_points])
    x = source_coords_host[0]
    y = source_coords_host[1]
    z = source_coords_host[2]
    r2 = x * x + y * y + z * z
    source_vals = cl.array.to_device(
        queue,
        np.ascontiguousarray(
            (2 * dim * alpha - 4 * alpha * alpha * r2) * np.exp(-alpha * r2)
        ),
    )

    base_knl = LaplaceKernel(dim)

    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(base_knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(base_knl)

    self_extra_kwargs = {}
    if tree.sources_are_targets:
        self_extra_kwargs = {
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        }

    def _run_case(out_knl, table):
        tree_indep = FPNDTreeIndependentDataForWrangler(
            ctx,
            partial(mpole_expn_class, base_knl),
            partial(local_expn_class, base_knl),
            [out_knl],
            exclude_self=True,
        )

        wrangler = FPNDExpansionWrangler(
            tree_indep=tree_indep,
            queue=queue,
            traversal=traversal,
            near_field_table=table,
            dtype=np.float64,
            fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
            quad_order=q_order,
            self_extra_kwargs=self_extra_kwargs,
        )

        (potentials,) = drive_volume_fmm(
            traversal,
            wrangler,
            source_vals * source_weights,
            source_vals,
            direct_evaluation=False,
            list1_only=False,
        )

        return wrangler, potentials

    wr_scalar, u = _run_case(base_knl, scalar_table)
    wr_target, target_dx = _run_case(AxisTargetDerivative(axis, base_knl), target_table)

    patch = CalculusPatch(center=[0.03, 0.05, 0.07], h=0.12, order=5)
    patch_targets = np.empty(3, dtype=object)
    patch_targets[0] = cl.array.to_device(queue, np.ascontiguousarray(patch.x))
    patch_targets[1] = cl.array.to_device(queue, np.ascontiguousarray(patch.y))
    patch_targets[2] = cl.array.to_device(queue, np.ascontiguousarray(patch.z))

    u_patch = interpolate_volume_potential(
        patch_targets,
        traversal,
        wr_scalar,
        u,
    ).get(queue)
    target_dx_patch = interpolate_volume_potential(
        patch_targets,
        traversal,
        wr_target,
        target_dx,
    ).get(queue)
    fd_dx_patch = patch.dx(u_patch)

    rel_match = np.linalg.norm(target_dx_patch - fd_dx_patch) / max(
        1.0,
        np.linalg.norm(fd_dx_patch),
    )
    rel_opposite = np.linalg.norm(target_dx_patch + fd_dx_patch) / max(
        1.0,
        np.linalg.norm(fd_dx_patch),
    )

    assert rel_match < 0.5
    assert rel_match < 0.5 * rel_opposite


@pytest.mark.full_accuracy
@pytest.mark.parametrize(
    ("q_order", "max_rel_pde_residual"),
    [
        (2, 4.5),
        (3, 8.0e-1),
    ],
)
def test_volume_fmm_3d_helmholtz_laplace_split_pde_residual_is_bounded(
    tmp_path,
    q_order,
    max_rel_pde_residual,
):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    wave_number = 6.0
    table = _get_laplace_3d_table(
        queue,
        tmp_path / f"nft-laplace3d-split-q{q_order}.sqlite",
        q_order,
    )
    result = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=14,
        wave_number=wave_number,
        helmholtz_split=True,
    )

    assert np.isfinite(result["rel_pde_residual"])
    assert result["rel_pde_residual"] < max_rel_pde_residual, (
        "3D Helmholtz split PDE regression: relative residual is too large "
        f"(q_order={q_order}, rel_res={result['rel_pde_residual']:.3e}, "
        f"threshold={max_rel_pde_residual:.3e}, n_points={result['n_points']})"
    )


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_laplace_split_q_order_improves_pde_residual(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    wave_number = 6.0
    q2_table = _get_laplace_3d_table(
        queue,
        tmp_path / "nft-laplace3d-split-q2.sqlite",
        2,
    )
    q3_table = _get_laplace_3d_table(
        queue,
        tmp_path / "nft-laplace3d-split-q3.sqlite",
        3,
    )

    coarse = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        q2_table,
        q_order=2,
        nlevels=3,
        fmm_order=14,
        wave_number=wave_number,
        helmholtz_split=True,
    )
    fine = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        q3_table,
        q_order=3,
        nlevels=3,
        fmm_order=14,
        wave_number=wave_number,
        helmholtz_split=True,
    )

    assert fine["rel_pde_residual"] < 0.2 * coarse["rel_pde_residual"], (
        "3D Helmholtz split PDE regression: increasing q_order did not improve "
        f"residual (q2={coarse['rel_pde_residual']:.3e}, "
        f"q3={fine['rel_pde_residual']:.3e})"
    )


@pytest.mark.full_accuracy
@pytest.mark.parametrize(
    ("q_order", "max_rel_pde_residual"),
    [
        (3, 1.4),
        (5, 8.0e-1),
    ],
)
def test_volume_fmm_2d_helmholtz_laplace_split_pde_residual_is_bounded(
    tmp_path,
    q_order,
    max_rel_pde_residual,
):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    wave_number = 8.0
    table = _get_laplace_2d_table(
        queue,
        tmp_path / f"nft-laplace2d-split-q{q_order}.sqlite",
        q_order,
    )
    result = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
    )

    assert np.isfinite(result["rel_pde_residual"])
    assert result["rel_pde_residual"] < max_rel_pde_residual, (
        "2D Helmholtz split PDE regression: relative residual is too large "
        f"(q_order={q_order}, rel_res={result['rel_pde_residual']:.3e}, "
        f"threshold={max_rel_pde_residual:.3e}, n_points={result['n_points']})"
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_laplace_split_q_order_improves_pde_residual(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    wave_number = 8.0
    q3_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-laplace2d-split-q3.sqlite",
        3,
    )
    q5_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-laplace2d-split-q5.sqlite",
        5,
    )

    coarse = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        q3_table,
        q_order=3,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
    )
    fine = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        q5_table,
        q_order=5,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
    )

    assert fine["rel_pde_residual"] < 0.6 * coarse["rel_pde_residual"], (
        "2D Helmholtz split PDE regression: increasing q_order did not improve "
        f"residual (q3={coarse['rel_pde_residual']:.3e}, "
        f"q5={fine['rel_pde_residual']:.3e})"
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_order2_runs(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    wave_number = 8.0
    table_cache_path = tmp_path / "nft-helmholtz2d-split-order2-q5.sqlite"
    table = _get_laplace_2d_table(
        queue,
        table_cache_path,
        q_order,
    )
    term_tables = _get_helmholtz_split_term_tables(
        queue,
        table_cache_path,
        2,
        q_order,
        2,
        max_source_box_level=3,
    )
    result = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=2,
        helmholtz_split_term_tables=term_tables,
    )

    assert np.isfinite(result["rel_pde_residual"])
    assert result["rel_pde_residual"] < 1.0


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_order2_runs(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    lam = 8.0
    split_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-yukawa2d-split-order2-q5.sqlite",
        q_order,
    )
    split = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=2,
    )
    split_half_lam = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        lam=0.5 * lam,
        helmholtz_split=True,
        helmholtz_split_order=2,
    )

    pot = split["potentials"].get(queue)
    pot_half_lam = split_half_lam["potentials"].get(queue)
    assert np.all(np.isfinite(pot))
    assert np.all(np.isfinite(pot_half_lam))
    assert not np.allclose(pot, pot_half_lam, rtol=1.0e-8, atol=1.0e-10)
    assert split["n_points"] > 0
    assert split_half_lam["n_points"] > 0


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_scalar_tracks_nonsplit(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    lam = 8.0
    nlevels = 3

    split_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-yukawa2d-split-scalar-laplace-q4.sqlite",
        q_order,
    )
    direct_table = _get_yukawa_2d_tables(
        queue,
        tmp_path / "nft-yukawa2d-direct-scalar-q4.sqlite",
        q_order,
        lam,
        max_source_box_level=nlevels,
    )[nlevels]

    split = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=2,
    )
    direct = _run_2d_yukawa_split_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        lam=lam,
        helmholtz_split=False,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=1.0e-4,
        mismatch_label="2D Yukawa scalar split/nonsplit mismatch is too large",
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_scalar_tracks_nonsplit(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 3

    split_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-helmholtz2d-split-scalar-laplace-q4.sqlite",
        q_order,
    )
    direct_table = _build_helmholtz_2d_output_table(
        queue,
        q_order,
        wave_number,
        source_box_level=nlevels,
    )

    split = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=2,
        compute_pde_residual=False,
        return_state=True,
    )
    direct = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=False,
        compute_pde_residual=False,
        return_state=True,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=1.0e-4,
        mismatch_label="2D Helmholtz scalar split/nonsplit mismatch is too large",
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_axis_target_derivative_tracks_nonsplit(tmp_path):
    from sumpy.kernel import AxisTargetDerivative, YukawaKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    lam = 8.0
    nlevels = 3
    out_knl = AxisTargetDerivative(0, YukawaKernel(2))

    split_table = _get_laplace_2d_dx_table(
        queue,
        tmp_path / "nft-yukawa2d-split-dx-laplace-q4.sqlite",
        q_order,
        source_box_level=nlevels,
    )
    direct_table = _get_yukawa_2d_dx_table(
        queue,
        tmp_path / "nft-yukawa2d-direct-dx-q4.sqlite",
        q_order,
        lam,
        source_box_level=nlevels,
    )

    split = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=2,
        out_kernel=out_knl,
    )
    direct = _run_2d_yukawa_split_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        lam=lam,
        helmholtz_split=False,
        out_kernel=out_knl,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=1.0e-2,
        mismatch_label=(
            "2D Yukawa target-derivative split/nonsplit mismatch is too "
            "large"
        ),
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_axis_source_derivative_tracks_nonsplit(tmp_path):
    from sumpy.kernel import AxisSourceDerivative, YukawaKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    lam = 8.0
    nlevels = 3
    axis = 0
    out_knl = AxisSourceDerivative(axis, YukawaKernel(2))

    split_table = _get_laplace_2d_axis_source_derivative_table(
        queue,
        tmp_path / "nft-yukawa2d-split-sx-laplace-q4.sqlite",
        q_order,
        axis,
        source_box_level=nlevels,
    )
    direct_table = _get_yukawa_2d_axis_source_derivative_table(
        queue,
        tmp_path / "nft-yukawa2d-direct-sx-q4.sqlite",
        q_order,
        lam,
        axis,
        source_box_level=nlevels,
    )

    split = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=2,
        out_kernel=out_knl,
    )
    direct = _run_2d_yukawa_split_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        lam=lam,
        helmholtz_split=False,
        out_kernel=out_knl,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=1.0e-2,
        mismatch_label=(
            "2D Yukawa source-derivative split/nonsplit mismatch is too "
            "large"
        ),
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_axis_target_derivative_tracks_nonsplit(
    tmp_path,
):
    from sumpy.kernel import AxisTargetDerivative, HelmholtzKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 3
    out_knl = AxisTargetDerivative(0, HelmholtzKernel(2))

    split_table = _get_laplace_2d_dx_table(
        queue,
        tmp_path / "nft-helmholtz2d-split-dx-laplace-q4.sqlite",
        q_order,
        source_box_level=nlevels,
    )
    direct_table = _build_helmholtz_2d_derivative_table(
        queue,
        q_order,
        wave_number,
        out_knl,
        source_box_level=nlevels,
    )

    split = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=2,
        out_kernel=out_knl,
        compute_pde_residual=False,
        return_state=True,
    )
    direct = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=False,
        out_kernel=out_knl,
        compute_pde_residual=False,
        return_state=True,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=1.0e-2,
        mismatch_label=(
            "2D Helmholtz target-derivative split/nonsplit mismatch is too "
            "large"
        ),
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_axis_source_derivative_tracks_nonsplit(
    tmp_path,
):
    from sumpy.kernel import AxisSourceDerivative, HelmholtzKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 3
    axis = 0
    out_knl = AxisSourceDerivative(axis, HelmholtzKernel(2))

    split_table = _get_laplace_2d_axis_source_derivative_table(
        queue,
        tmp_path / "nft-helmholtz2d-split-sx-laplace-q4.sqlite",
        q_order,
        axis,
        source_box_level=nlevels,
    )
    direct_table = _build_helmholtz_2d_derivative_table(
        queue,
        q_order,
        wave_number,
        out_knl,
        source_box_level=nlevels,
    )

    split = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=2,
        out_kernel=out_knl,
        compute_pde_residual=False,
        return_state=True,
    )
    direct = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=False,
        out_kernel=out_knl,
        compute_pde_residual=False,
        return_state=True,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=1.0e-2,
        mismatch_label=(
            "2D Helmholtz source-derivative split/nonsplit mismatch is too "
            "large"
        ),
    )


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_split_axis_target_derivative_tracks_nonsplit(
    tmp_path,
):
    from sumpy.kernel import AxisTargetDerivative, HelmholtzKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 3
    wave_number = 8.0
    nlevels = 3
    out_knl = AxisTargetDerivative(0, HelmholtzKernel(3))

    split_table = _get_laplace_3d_dx_table(
        queue,
        tmp_path / "nft-helmholtz3d-split-dx-laplace-q3.sqlite",
        q_order,
        source_box_level=nlevels,
    )
    direct_table = _build_helmholtz_3d_output_table(
        queue,
        q_order,
        wave_number,
        source_box_level=nlevels,
        out_kernel=out_knl,
    )

    split = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=2,
        out_kernel=out_knl,
        compute_pde_residual=False,
        return_state=True,
    )
    direct = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=False,
        out_kernel=out_knl,
        compute_pde_residual=False,
        return_state=True,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=1.0e-2,
        mismatch_label=(
            "3D Helmholtz target-derivative split/nonsplit mismatch is too "
            "large"
        ),
    )


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_split_axis_source_derivative_tracks_nonsplit(
    tmp_path,
):
    from sumpy.kernel import AxisSourceDerivative, HelmholtzKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 3
    wave_number = 8.0
    nlevels = 3
    axis = 0
    out_knl = AxisSourceDerivative(axis, HelmholtzKernel(3))

    split_table = _get_laplace_3d_axis_source_derivative_table(
        queue,
        tmp_path / "nft-helmholtz3d-split-sx-laplace-q3.sqlite",
        q_order,
        axis,
        source_box_level=nlevels,
    )
    direct_table = _build_helmholtz_3d_output_table(
        queue,
        q_order,
        wave_number,
        source_box_level=nlevels,
        out_kernel=out_knl,
    )

    split = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=2,
        out_kernel=out_knl,
        compute_pde_residual=False,
        return_state=True,
    )
    direct = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=False,
        out_kernel=out_knl,
        compute_pde_residual=False,
        return_state=True,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=1.0e-2,
        mismatch_label=(
            "3D Helmholtz source-derivative split/nonsplit mismatch is too "
            "large"
        ),
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_directional_source_derivative_tracks_direct(
    tmp_path,
):
    from sumpy.kernel import (
        DirectionalSourceDerivative,
        HelmholtzKernel,
        LaplaceKernel,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 3
    source_direction = np.array([1.0, 0.5], dtype=np.float64)
    split_table = _build_laplace_output_table(
        queue,
        2,
        q_order,
        source_box_level=nlevels,
        out_kernel=DirectionalSourceDerivative(LaplaceKernel(2), "dir_vec"),
        source_direction=source_direction,
    )
    out_knl = DirectionalSourceDerivative(HelmholtzKernel(2), "dir_vec")

    split = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=20,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=1,
        out_kernel=out_knl,
        source_extra_kwargs={"dir_vec": source_direction},
        compute_pde_residual=False,
        return_state=True,
    )
    direct = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=20,
        wave_number=wave_number,
        helmholtz_split=False,
        out_kernel=out_knl,
        source_extra_kwargs={"dir_vec": source_direction},
        direct_evaluation=True,
        compute_pde_residual=False,
        return_state=True,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=2.0e-2,
        mismatch_label=(
            "2D Helmholtz directional-source split/direct mismatch is too "
            "large"
        ),
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_supports_multiple_output_kernels(tmp_path):
    from sumpy.kernel import AxisTargetDerivative, HelmholtzKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 3
    scalar_knl = HelmholtzKernel(2)
    target_knl = AxisTargetDerivative(0, HelmholtzKernel(2))
    target_kernels = [scalar_knl, target_knl]

    split_tables = {
        repr(scalar_knl): _get_laplace_2d_table(
            queue,
            tmp_path / "nft-helmholtz2d-multi-split-scalar-q4.sqlite",
            q_order,
            source_box_level=nlevels,
        ),
        repr(target_knl): _get_laplace_2d_dx_table(
            queue,
            tmp_path / "nft-helmholtz2d-multi-split-dx-q4.sqlite",
            q_order,
            source_box_level=nlevels,
        ),
    }
    direct_tables = {
        repr(scalar_knl): _build_helmholtz_2d_output_table(
            queue,
            q_order,
            wave_number,
            source_box_level=nlevels,
            out_kernel=scalar_knl,
        ),
        repr(target_knl): _build_helmholtz_2d_output_table(
            queue,
            q_order,
            wave_number,
            source_box_level=nlevels,
            out_kernel=target_knl,
        ),
    }

    split = _run_2d_helmholtz_multi_output_case(
        ctx,
        queue,
        split_tables,
        target_kernels=target_kernels,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=20,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=1,
        return_state=True,
    )
    direct = _run_2d_helmholtz_multi_output_case(
        ctx,
        queue,
        direct_tables,
        target_kernels=target_kernels,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=20,
        wave_number=wave_number,
        helmholtz_split=False,
        return_state=True,
    )

    split_pots = split["potentials"]
    direct_pots = direct["potentials"]
    assert isinstance(split_pots, np.ndarray) and split_pots.dtype == object
    assert isinstance(direct_pots, np.ndarray) and direct_pots.dtype == object
    assert len(split_pots) == 2
    assert len(direct_pots) == 2

    for idx, label in enumerate(["scalar", "target-derivative"]):
        split_val = split_pots[idx].get(queue)
        direct_val = direct_pots[idx].get(queue)
        rel_diff = np.linalg.norm(split_val - direct_val) / max(
            1.0,
            np.linalg.norm(direct_val),
        )
        assert rel_diff < 1.0e-2, (
            f"2D Helmholtz multi-output split mismatch for {label} is too large "
            f"(rel_diff={rel_diff:.3e})"
        )

    assert split["wrangler"].helmholtz_split


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_accepts_infer_kernel_scaling(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    split_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-helmholtz2d-infer-scaling-split-q4.sqlite",
        q_order,
    )

    baseline = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=3,
        fmm_order=20,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=1,
        compute_pde_residual=False,
        return_state=True,
    )
    inferred = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=3,
        fmm_order=20,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=1,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        compute_pde_residual=False,
        return_state=True,
    )

    base_pot = baseline["potentials"].get(queue)
    inferred_pot = inferred["potentials"].get(queue)
    rel_diff = np.linalg.norm(inferred_pot - base_pot) / max(
        1.0, np.linalg.norm(base_pot)
    )
    assert rel_diff < 1.0e-10
    assert not inferred["wrangler"].list1_extra_kwargs["infer_kernel_scaling"]


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_default_auto_enabled(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 3
    split_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-helmholtz2d-default-split-q4.sqlite",
        q_order,
        source_box_level=nlevels,
    )

    auto = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=20,
        wave_number=wave_number,
        helmholtz_split=None,
        helmholtz_split_order=1,
        compute_pde_residual=False,
        return_state=True,
    )
    explicit_off = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=20,
        wave_number=wave_number,
        helmholtz_split=False,
        helmholtz_split_order=1,
        compute_pde_residual=False,
        return_state=True,
    )

    assert auto["wrangler"].helmholtz_split
    assert not explicit_off["wrangler"].helmholtz_split


@pytest.mark.full_accuracy
@pytest.mark.parametrize("base_kind", ["helmholtz", "yukawa"])
def test_volume_fmm_2d_split_full_accuracy_combination_sweep(tmp_path, base_kind):
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalSourceDerivative,
        HelmholtzKernel,
        LaplaceKernel,
        YukawaKernel,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    nlevels = 5
    fmm_order = 24
    axis = 0
    source_direction = np.array([1.0, 0.0], dtype=np.float64)

    if base_kind == "helmholtz":
        param = 8.0
        base_knl = HelmholtzKernel(2)

        def build_direct_table(out_knl):
            return _build_helmholtz_2d_output_table(
                queue,
                q_order,
                param,
                source_box_level=nlevels,
                out_kernel=out_knl,
                source_direction=source_direction,
            )

        def run_case(table, *, split_enabled, split_order, out_knl, source_kwargs):
            return _run_2d_helmholtz_pde_case(
                ctx,
                queue,
                table,
                q_order=q_order,
                nlevels=nlevels,
                fmm_order=fmm_order,
                wave_number=param,
                helmholtz_split=split_enabled,
                helmholtz_split_order=split_order,
                out_kernel=out_knl,
                source_extra_kwargs=source_kwargs,
                compute_pde_residual=False,
                return_state=True,
            )

    elif base_kind == "yukawa":
        param = 8.0
        base_knl = YukawaKernel(2)

        def build_direct_table(out_knl):
            return _build_yukawa_2d_output_table(
                queue,
                q_order,
                param,
                source_box_level=nlevels,
                out_kernel=out_knl,
                source_direction=source_direction,
            )

        def run_case(table, *, split_enabled, split_order, out_knl, source_kwargs):
            return _run_2d_yukawa_split_case(
                ctx,
                queue,
                table,
                q_order=q_order,
                nlevels=nlevels,
                fmm_order=fmm_order,
                lam=param,
                helmholtz_split=split_enabled,
                helmholtz_split_order=split_order,
                out_kernel=out_knl,
                source_extra_kwargs=source_kwargs,
                return_state=True,
            )

    else:
        raise ValueError(f"unsupported base_kind {base_kind!r}")

    directional_split_table = _build_laplace_output_table(
        queue,
        2,
        q_order,
        source_box_level=nlevels,
        out_kernel=DirectionalSourceDerivative(LaplaceKernel(2), "dir_vec"),
        source_direction=source_direction,
    )

    case_specs = [
        {
            "label": "scalar",
            "out_knl": base_knl,
            "split_table": _get_laplace_2d_table(
                queue,
                tmp_path / f"nft-{base_kind}-combo-split-scalar-q4.sqlite",
                q_order,
                source_box_level=nlevels,
            ),
            "split_order": 4,
            "tol": 1.0e-6,
            "source_kwargs": None,
        },
        {
            "label": "target-derivative",
            "out_knl": AxisTargetDerivative(axis, base_knl),
            "split_table": _get_laplace_2d_dx_table(
                queue,
                tmp_path / f"nft-{base_kind}-combo-split-dx-q4.sqlite",
                q_order,
                source_box_level=nlevels,
            ),
            "split_order": 4,
            "tol": 1.0e-6,
            "source_kwargs": None,
        },
        {
            "label": "source-derivative",
            "out_knl": AxisSourceDerivative(axis, base_knl),
            "split_table": _get_laplace_2d_axis_source_derivative_table(
                queue,
                tmp_path / f"nft-{base_kind}-combo-split-sx-q4.sqlite",
                q_order,
                axis,
                source_box_level=nlevels,
            ),
            "split_order": 4,
            "tol": 1.0e-6,
            "source_kwargs": None,
        },
        {
            "label": "directional-source",
            "out_knl": DirectionalSourceDerivative(base_knl, "dir_vec"),
            "split_table": directional_split_table,
            "split_order": 1,
            "tol": 2.0e-5,
            "source_kwargs": {"dir_vec": source_direction},
        },
    ]

    for spec in case_specs:
        direct_table = build_direct_table(spec["out_knl"])

        split = run_case(
            spec["split_table"],
            split_enabled=True,
            split_order=spec["split_order"],
            out_knl=spec["out_knl"],
            source_kwargs=spec["source_kwargs"],
        )
        direct = run_case(
            direct_table,
            split_enabled=False,
            split_order=spec["split_order"],
            out_knl=spec["out_knl"],
            source_kwargs=spec["source_kwargs"],
        )

        split_pot = split["potentials"].get(queue)
        direct_pot = direct["potentials"].get(queue)
        rel_diff = np.linalg.norm(split_pot - direct_pot) / max(
            1.0,
            np.linalg.norm(direct_pot),
        )

        assert rel_diff < spec["tol"], (
            f"{base_kind} 2D split full-accuracy combination sweep failed for "
            f"{spec['label']} (rel_diff={rel_diff:.3e}, tol={spec['tol']:.3e})"
        )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_full_accuracy_tracks_nonsplit_outputs(tmp_path):
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative, YukawaKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    lam = 8.0
    nlevels = 5
    split_order = 4
    fmm_order = 24
    axis = 0

    split_scalar_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-yukawa2d-fullacc-split-scalar-laplace-q4.sqlite",
        q_order,
    )
    split_target_table = _get_laplace_2d_dx_table(
        queue,
        tmp_path / "nft-yukawa2d-fullacc-split-dx-laplace-q4.sqlite",
        q_order,
        source_box_level=nlevels,
    )
    split_source_table = _get_laplace_2d_axis_source_derivative_table(
        queue,
        tmp_path / "nft-yukawa2d-fullacc-split-sx-laplace-q4.sqlite",
        q_order,
        axis,
        source_box_level=nlevels,
    )

    direct_scalar_table = _get_yukawa_2d_tables(
        queue,
        tmp_path / "nft-yukawa2d-fullacc-direct-scalar-q4.sqlite",
        q_order,
        lam,
        max_source_box_level=nlevels,
    )[nlevels]
    direct_target_table = _get_yukawa_2d_dx_table(
        queue,
        tmp_path / "nft-yukawa2d-fullacc-direct-dx-q4.sqlite",
        q_order,
        lam,
        source_box_level=nlevels,
    )
    direct_source_table = _get_yukawa_2d_axis_source_derivative_table(
        queue,
        tmp_path / "nft-yukawa2d-fullacc-direct-sx-q4.sqlite",
        q_order,
        lam,
        axis,
        source_box_level=nlevels,
    )

    target_knl = AxisTargetDerivative(axis, YukawaKernel(2))
    source_knl = AxisSourceDerivative(axis, YukawaKernel(2))

    split_scalar = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_scalar_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
    )
    direct_scalar = _run_2d_yukawa_split_case(
        ctx,
        queue,
        direct_scalar_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        lam=lam,
        helmholtz_split=False,
    )

    split_target = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_target_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
        out_kernel=target_knl,
    )
    direct_target = _run_2d_yukawa_split_case(
        ctx,
        queue,
        direct_target_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        lam=lam,
        helmholtz_split=False,
        out_kernel=target_knl,
    )

    split_source = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_source_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
        out_kernel=source_knl,
    )
    direct_source = _run_2d_yukawa_split_case(
        ctx,
        queue,
        direct_source_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        lam=lam,
        helmholtz_split=False,
        out_kernel=source_knl,
    )

    def rel_diff(split_out, direct_out):
        split_pot = split_out["potentials"].get(queue)
        direct_pot = direct_out["potentials"].get(queue)
        return np.linalg.norm(split_pot - direct_pot) / max(
            1.0, np.linalg.norm(direct_pot)
        )

    scalar_rel = rel_diff(split_scalar, direct_scalar)
    target_rel = rel_diff(split_target, direct_target)
    source_rel = rel_diff(split_source, direct_source)

    assert scalar_rel < 1.0e-6, f"Yukawa split scalar rel_diff={scalar_rel:.3e}"
    assert target_rel < 1.0e-6, f"Yukawa split target rel_diff={target_rel:.3e}"
    assert source_rel < 1.0e-6, f"Yukawa split source rel_diff={source_rel:.3e}"


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_full_accuracy_tracks_nonsplit_outputs(tmp_path):
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        HelmholtzKernel,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 4
    split_order = 4
    fmm_order = 24
    axis = 0

    split_scalar_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-helmholtz2d-fullacc-split-scalar-laplace-q4.sqlite",
        q_order,
    )
    split_target_table = _get_laplace_2d_dx_table(
        queue,
        tmp_path / "nft-helmholtz2d-fullacc-split-dx-laplace-q4.sqlite",
        q_order,
        source_box_level=nlevels,
    )
    split_source_table = _get_laplace_2d_axis_source_derivative_table(
        queue,
        tmp_path / "nft-helmholtz2d-fullacc-split-sx-laplace-q4.sqlite",
        q_order,
        axis,
        source_box_level=nlevels,
    )

    target_knl = AxisTargetDerivative(axis, HelmholtzKernel(2))
    source_knl = AxisSourceDerivative(axis, HelmholtzKernel(2))

    direct_scalar_table = _build_helmholtz_2d_output_table(
        queue,
        q_order,
        wave_number,
        source_box_level=nlevels,
    )
    direct_target_table = _build_helmholtz_2d_output_table(
        queue,
        q_order,
        wave_number,
        source_box_level=nlevels,
        out_kernel=target_knl,
    )
    direct_source_table = _build_helmholtz_2d_output_table(
        queue,
        q_order,
        wave_number,
        source_box_level=nlevels,
        out_kernel=source_knl,
    )

    split_scalar = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_scalar_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
        compute_pde_residual=False,
        return_state=True,
    )
    direct_scalar = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        direct_scalar_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        wave_number=wave_number,
        helmholtz_split=False,
        compute_pde_residual=False,
        return_state=True,
    )

    split_target = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_target_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
        out_kernel=target_knl,
        compute_pde_residual=False,
        return_state=True,
    )
    direct_target = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        direct_target_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        wave_number=wave_number,
        helmholtz_split=False,
        out_kernel=target_knl,
        compute_pde_residual=False,
        return_state=True,
    )

    split_source = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_source_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
        out_kernel=source_knl,
        compute_pde_residual=False,
        return_state=True,
    )
    direct_source = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        direct_source_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=fmm_order,
        wave_number=wave_number,
        helmholtz_split=False,
        out_kernel=source_knl,
        compute_pde_residual=False,
        return_state=True,
    )

    def rel_diff(split_out, direct_out):
        split_pot = split_out["potentials"].get(queue)
        direct_pot = direct_out["potentials"].get(queue)
        return np.linalg.norm(split_pot - direct_pot) / max(
            1.0, np.linalg.norm(direct_pot)
        )

    scalar_rel = rel_diff(split_scalar, direct_scalar)
    target_rel = rel_diff(split_target, direct_target)
    source_rel = rel_diff(split_source, direct_source)

    assert scalar_rel < 1.0e-6, f"Helmholtz split scalar rel_diff={scalar_rel:.3e}"
    assert target_rel < 1.0e-6, f"Helmholtz split target rel_diff={target_rel:.3e}"
    assert source_rel < 1.0e-6, f"Helmholtz split source rel_diff={source_rel:.3e}"


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_directional_source_full_accuracy_tracks_nonsplit(
    tmp_path,
):
    from sumpy.kernel import (
        DirectionalSourceDerivative,
        HelmholtzKernel,
        LaplaceKernel,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 5
    source_direction = np.array([1.0, 0.0], dtype=np.float64)
    out_knl = DirectionalSourceDerivative(HelmholtzKernel(2), "dir_vec")

    split_table = _build_laplace_output_table(
        queue,
        2,
        q_order,
        source_box_level=nlevels,
        out_kernel=DirectionalSourceDerivative(LaplaceKernel(2), "dir_vec"),
        source_direction=source_direction,
    )
    direct_table = _build_helmholtz_2d_output_table(
        queue,
        q_order,
        wave_number,
        source_box_level=nlevels,
        out_kernel=out_knl,
        source_direction=source_direction,
    )

    split = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=24,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=1,
        out_kernel=out_knl,
        source_extra_kwargs={"dir_vec": source_direction},
        compute_pde_residual=False,
        return_state=True,
    )
    direct = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=24,
        wave_number=wave_number,
        helmholtz_split=False,
        out_kernel=out_knl,
        source_extra_kwargs={"dir_vec": source_direction},
        compute_pde_residual=False,
        return_state=True,
    )

    split_pot = split["potentials"].get(queue)
    direct_pot = direct["potentials"].get(queue)
    rel_diff = np.linalg.norm(split_pot - direct_pot) / max(
        1.0,
        np.linalg.norm(direct_pot),
    )
    assert rel_diff < 2.0e-5, (
        f"Helmholtz 2D directional-source split rel_diff is too large ({rel_diff:.3e})"
    )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_directional_source_full_accuracy_tracks_nonsplit(
    tmp_path,
):
    from sumpy.kernel import DirectionalSourceDerivative, LaplaceKernel, YukawaKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    lam = 8.0
    nlevels = 5
    source_direction = np.array([1.0, 0.0], dtype=np.float64)
    out_knl = DirectionalSourceDerivative(YukawaKernel(2), "dir_vec")

    split_table = _build_laplace_output_table(
        queue,
        2,
        q_order,
        source_box_level=nlevels,
        out_kernel=DirectionalSourceDerivative(LaplaceKernel(2), "dir_vec"),
        source_direction=source_direction,
    )
    direct_table = _build_yukawa_2d_output_table(
        queue,
        q_order,
        lam,
        source_box_level=nlevels,
        out_kernel=out_knl,
        source_direction=source_direction,
    )

    split = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=24,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=1,
        out_kernel=out_knl,
        source_extra_kwargs={"dir_vec": source_direction},
        return_state=True,
    )
    direct = _run_2d_yukawa_split_case(
        ctx,
        queue,
        direct_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=24,
        lam=lam,
        helmholtz_split=False,
        out_kernel=out_knl,
        source_extra_kwargs={"dir_vec": source_direction},
        return_state=True,
    )

    split_pot = split["potentials"].get(queue)
    direct_pot = direct["potentials"].get(queue)
    rel_diff = np.linalg.norm(split_pot - direct_pot) / max(
        1.0,
        np.linalg.norm(direct_pot),
    )
    assert rel_diff < 2.0e-5, (
        f"Yukawa 2D directional-source split rel_diff is too large ({rel_diff:.3e})"
    )


#: Set to ``1`` to run the two 3D split-versus-nonsplit full-accuracy tests
#: below at the reduced size of :func:`_split_3d_full_accuracy_size`.
FULL_ACCURACY_REDUCED_ENV = "VOLUMENTIAL_FULL_ACCURACY_REDUCED"


class _Split3DFullAccuracySize(NamedTuple):
    fmm_order: int
    source_derivative: bool


def _split_3d_full_accuracy_size():
    """Return the multipole order and the outputs of the 3D split sweeps.

    At full size, the default, the two tests below run at multipole order 24
    and compare the potential, its target x-derivative and its source
    x-derivative. With ``VOLUMENTIAL_FULL_ACCURACY_REDUCED=1`` they run at
    order 16 and leave the source derivative out. ``CI Full`` sets it: at full
    size the two took 57 of the 90 minutes the tier needed on its CPU runner.

    Neither change loosens the comparison. The two runs of a pair share their
    far field, so the difference between them agrees to four digits at orders
    16 and 24. The source x-derivative of these kernels is the negated target
    x-derivative, and the source pair has reproduced the target pair's
    difference to four digits through its own table and code path. The
    quadrature order, the split order, the smooth quadrature order and the
    tolerance are the same at both sizes.
    """
    if os.environ.get(FULL_ACCURACY_REDUCED_ENV) == "1":
        return _Split3DFullAccuracySize(fmm_order=16, source_derivative=False)
    return _Split3DFullAccuracySize(fmm_order=24, source_derivative=True)


#: Quadrature order of the smooth split remainder in the two 3D split tests.
#:
#: Both runs of a pair integrate the same near field. The non-split run reads
#: it from a table of the full kernel. The split run reads the singular terms
#: from tables and integrates the smooth series remainder with a tensor Gauss
#: rule of this order, which defaults to the base quadrature order, 4. That
#: rule is not exact for the remainder, and until the order is well above 4
#: its error is nearly all of the difference between the two runs. At
#: multipole order 8 on a PoCL CPU, the largest difference over the three
#: pairs of both kernels was:
#:
#: ============  =========
#: smooth order  rel. diff
#: ============  =========
#: 4 (default)   9.7e-7
#: 5             7.3e-9
#: 6             2.0e-10
#: 8             2.5e-11
#: ============  =========
#:
#: At the default the Helmholtz potential pair sat 3% below the old 1e-6
#: tolerance. Raising the split order does not help: at the default smooth
#: order, split orders 5 and 6 left the Yukawa potential pair at 2.0e-6 and
#: 3.2e-6.
_SPLIT_3D_SMOOTH_QUAD_ORDER = 6

#: Tolerance of the 3D split tests: 50 times the largest difference measured
#: at :data:`_SPLIT_3D_SMOOTH_QUAD_ORDER`, and 100 times tighter than the 1e-6
#: the tests used at the default smooth order.
_SPLIT_3D_REL_TOL = 1.0e-8


def _split_3d_rel_diff(queue, split_out, direct_out):
    """Return the pair's difference, and the norms of both potentials.

    The norms go into the failure message: they tell which run of the pair
    went wrong, which the difference alone does not.
    """
    split_pot = split_out["potentials"].get(queue)
    direct_pot = direct_out["potentials"].get(queue)
    split_norm = np.linalg.norm(split_pot)
    direct_norm = np.linalg.norm(direct_pot)
    rel = np.linalg.norm(split_pot - direct_pot) / max(1.0, direct_norm)
    return rel, split_norm, direct_norm


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_split_full_accuracy_tracks_nonsplit_outputs(tmp_path):
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        HelmholtzKernel,
    )

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    wave_number = 8.0
    nlevels = 3
    split_order = 4
    fmm_order, source_derivative = _split_3d_full_accuracy_size()
    axis = 0

    def run(table, *, split, out_kernel=None):
        split_kwargs = (
            {
                "helmholtz_split_order": split_order,
                "helmholtz_split_smooth_quad_order": _SPLIT_3D_SMOOTH_QUAD_ORDER,
            }
            if split
            else {}
        )
        return _run_3d_helmholtz_pde_case(
            ctx,
            queue,
            table,
            q_order=q_order,
            nlevels=nlevels,
            fmm_order=fmm_order,
            wave_number=wave_number,
            helmholtz_split=split,
            out_kernel=out_kernel,
            compute_pde_residual=False,
            return_state=True,
            **split_kwargs,
        )

    def direct_table(out_kernel=None):
        return _build_helmholtz_3d_output_table(
            queue,
            q_order,
            wave_number,
            source_box_level=nlevels,
            out_kernel=out_kernel,
        )

    def check(label, split_table, out_kernel=None):
        rel, split_norm, direct_norm = _split_3d_rel_diff(
            queue,
            run(split_table, split=True, out_kernel=out_kernel),
            run(direct_table(out_kernel), split=False, out_kernel=out_kernel),
        )
        assert rel < _SPLIT_3D_REL_TOL, (
            f"Helmholtz 3D split {label} rel_diff={rel:.3e} (fmm_order={fmm_order}, "
            f"|split|={split_norm:.4e}, |nonsplit|={direct_norm:.4e})"
        )

    check(
        "scalar",
        _get_laplace_3d_table(
            queue,
            tmp_path / "nft-helmholtz3d-fullacc-split-scalar-laplace-q4.sqlite",
            q_order,
        ),
    )
    check(
        "target",
        _get_laplace_3d_dx_table(
            queue,
            tmp_path / "nft-helmholtz3d-fullacc-split-dx-laplace-q4.sqlite",
            q_order,
            source_box_level=nlevels,
        ),
        AxisTargetDerivative(axis, HelmholtzKernel(3)),
    )
    if source_derivative:
        check(
            "source",
            _get_laplace_3d_axis_source_derivative_table(
                queue,
                tmp_path / "nft-helmholtz3d-fullacc-split-sx-laplace-q4.sqlite",
                q_order,
                axis,
                source_box_level=nlevels,
            ),
            AxisSourceDerivative(axis, HelmholtzKernel(3)),
        )


@pytest.mark.full_accuracy
def test_volume_fmm_3d_yukawa_split_full_accuracy_tracks_nonsplit_outputs(tmp_path):
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative, YukawaKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    lam = 8.0
    nlevels = 3
    split_order = 4
    fmm_order, source_derivative = _split_3d_full_accuracy_size()
    axis = 0

    def run(table, *, split, out_kernel=None):
        split_kwargs = (
            {
                "helmholtz_split_order": split_order,
                "helmholtz_split_smooth_quad_order": _SPLIT_3D_SMOOTH_QUAD_ORDER,
            }
            if split
            else {}
        )
        return _run_3d_yukawa_split_case(
            ctx,
            queue,
            table,
            q_order=q_order,
            nlevels=nlevels,
            fmm_order=fmm_order,
            lam=lam,
            helmholtz_split=split,
            out_kernel=out_kernel,
            return_state=True,
            **split_kwargs,
        )

    def direct_table(out_kernel=None):
        return _build_yukawa_3d_output_table(
            queue,
            q_order,
            lam,
            source_box_level=nlevels,
            out_kernel=out_kernel,
        )

    def check(label, split_table, out_kernel=None):
        rel, split_norm, direct_norm = _split_3d_rel_diff(
            queue,
            run(split_table, split=True, out_kernel=out_kernel),
            run(direct_table(out_kernel), split=False, out_kernel=out_kernel),
        )
        assert rel < _SPLIT_3D_REL_TOL, (
            f"Yukawa 3D split {label} rel_diff={rel:.3e} (fmm_order={fmm_order}, "
            f"|split|={split_norm:.4e}, |nonsplit|={direct_norm:.4e})"
        )

    check(
        "scalar",
        _get_laplace_3d_table(
            queue,
            tmp_path / "nft-yukawa3d-fullacc-split-scalar-laplace-q4.sqlite",
            q_order,
        ),
    )
    check(
        "target",
        _get_laplace_3d_dx_table(
            queue,
            tmp_path / "nft-yukawa3d-fullacc-split-dx-laplace-q4.sqlite",
            q_order,
            source_box_level=nlevels,
        ),
        AxisTargetDerivative(axis, YukawaKernel(3)),
    )
    if source_derivative:
        check(
            "source",
            _get_laplace_3d_axis_source_derivative_table(
                queue,
                tmp_path / "nft-yukawa3d-fullacc-split-sx-laplace-q4.sqlite",
                q_order,
                axis,
                source_box_level=nlevels,
            ),
            AxisSourceDerivative(axis, YukawaKernel(3)),
        )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_directional_source_derivative_tracks_direct(
    tmp_path,
):
    from sumpy.kernel import DirectionalSourceDerivative, LaplaceKernel, YukawaKernel

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 4
    lam = 8.0
    nlevels = 3
    source_direction = np.array([1.0, 0.0], dtype=np.float64)
    split_table = _build_laplace_output_table(
        queue,
        2,
        q_order,
        source_box_level=nlevels,
        out_kernel=DirectionalSourceDerivative(LaplaceKernel(2), "dir_vec"),
        source_direction=source_direction,
    )
    out_knl = DirectionalSourceDerivative(YukawaKernel(2), "dir_vec")

    split = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=20,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order=1,
        out_kernel=out_knl,
        source_extra_kwargs={"dir_vec": source_direction},
        return_state=True,
    )
    direct = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=nlevels,
        fmm_order=20,
        lam=lam,
        helmholtz_split=False,
        out_kernel=out_knl,
        source_extra_kwargs={"dir_vec": source_direction},
        direct_evaluation=True,
        return_state=True,
    )

    _assert_split_potentials_track_reference(
        queue,
        split,
        direct,
        rel_tol=2.0e-2,
        mismatch_label=(
            "2D Yukawa directional-source split/direct mismatch is too "
            "large"
        ),
    )


def test_volume_fmm_2d_yukawa_complex_lambda_rejected():
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    lam = 7.0 + 1.25j

    with pytest.raises(NotImplementedError, match="real lam"):
        _run_2d_yukawa_split_case(
            ctx,
            queue,
            object(),
            q_order=q_order,
            nlevels=3,
            fmm_order=16,
            lam=lam,
            helmholtz_split=True,
            helmholtz_split_order=2,
        )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_auto_high_rho_runs(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    lam = 32.0
    split_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-yukawa2d-split-auto-highrho-q5.sqlite",
        q_order,
    )

    out = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        lam=lam,
        helmholtz_split=True,
        helmholtz_split_order="auto",
    )

    pot = out["potentials"].get(queue)
    assert np.all(np.isfinite(pot))


@pytest.mark.full_accuracy
def test_volume_fmm_2d_yukawa_split_auto_smooth_quad_policy(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    split_table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-yukawa2d-split-auto-smooth-policy-q5.sqlite",
        q_order,
    )

    easy = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        lam=8.0,
        helmholtz_split=True,
        helmholtz_split_order="auto",
        return_state=True,
    )
    easy_wrangler = easy["wrangler"]
    easy_base_smooth = q_order + max(0, easy_wrangler.helmholtz_split_order - 1)
    assert easy_wrangler.helmholtz_split_smooth_quad_order == easy_base_smooth
    assert getattr(easy_wrangler, "_split_auto_rho_imag", np.inf) < 4.0

    hard = _run_2d_yukawa_split_case(
        ctx,
        queue,
        split_table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        lam=32.0,
        helmholtz_split=True,
        helmholtz_split_order="auto",
        return_state=True,
    )
    hard_wrangler = hard["wrangler"]
    assert getattr(hard_wrangler, "_split_auto_rho_imag", 0.0) >= 4.0
    assert hard_wrangler.helmholtz_split_order > easy_wrangler.helmholtz_split_order
    hard_base_smooth = q_order + max(0, hard_wrangler.helmholtz_split_order - 1)
    assert hard_wrangler.helmholtz_split_smooth_quad_order >= hard_base_smooth
    if getattr(hard_wrangler, "_split_auto_rho_imag", 0.0) > 4.0:
        assert hard_wrangler.helmholtz_split_smooth_quad_order > hard_base_smooth


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_auto_real_smooth_quad_policy(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-helmholtz2d-split-auto-real-smooth-policy-q5.sqlite",
        q_order,
    )

    easy = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=2.0,
        helmholtz_split=True,
        helmholtz_split_order="auto",
        compute_pde_residual=False,
        return_state=True,
    )
    easy_wrangler = easy["wrangler"]
    assert getattr(easy_wrangler, "_split_auto_rho_real", np.inf) < 3.0
    easy_base_smooth = q_order + max(0, easy_wrangler.helmholtz_split_order - 1)
    assert easy_wrangler.helmholtz_split_smooth_quad_order == easy_base_smooth

    hard = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=30.0,
        helmholtz_split=True,
        helmholtz_split_order="auto",
        helmholtz_split_auto_config={
            "smooth_quad_order_hard_rho_real": 1.0,
            "smooth_quad_order_real_boost_start": 1.0,
            "smooth_quad_order_real_boost_scale": 1.0,
            "smooth_quad_order_rho_boost_scale": 0.0,
            "smooth_quad_order_hard_rho_imag": 1000.0,
        },
        compute_pde_residual=False,
        return_state=True,
    )
    hard_wrangler = hard["wrangler"]
    assert getattr(hard_wrangler, "_split_auto_rho_imag", np.inf) < 1000.0
    assert getattr(hard_wrangler, "_split_auto_rho_real", 0.0) > 1.0
    hard_base_smooth = q_order + max(0, hard_wrangler.helmholtz_split_order - 1)
    assert hard_wrangler.helmholtz_split_smooth_quad_order > hard_base_smooth


def test_select_split_order_from_rho_default_boundaries():
    from volumential.expansion_wrangler_fpnd import (
        _select_split_order_from_rho,
        _select_split_order_from_rho_components,
    )

    thresholds = (0.5, 1.5, 3.0)
    orders = (1, 2, 3, 4)

    assert _select_split_order_from_rho(0.1, thresholds, orders) == 1
    assert _select_split_order_from_rho(0.5, thresholds, orders) == 1
    assert _select_split_order_from_rho(0.7, thresholds, orders) == 2
    assert _select_split_order_from_rho(2.0, thresholds, orders) == 3
    assert _select_split_order_from_rho(9.0, thresholds, orders) == 4

    # Imaginary-part ladder can be stricter than real-part ladder.
    order = _select_split_order_from_rho_components(
        rho_real=0.6,
        rho_imag=0.6,
        thresholds_real=(1.0, 2.0, 4.0),
        thresholds_imag=(0.5, 1.0, 2.0),
        orders=(1, 2, 3, 4),
    )
    assert order == 2


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_order1_remainder_matches_legacy(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    wave_number = 8.0
    table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-helmholtz2d-split-order1-remainder-vs-legacy-q5.sqlite",
        q_order,
    )

    default_remainder = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=1,
        helmholtz_split_smooth_quad_order=q_order,
        compute_pde_residual=False,
        return_state=True,
    )

    legacy_subtract = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=1,
        helmholtz_split_smooth_quad_order=q_order,
        helmholtz_split_order1_legacy_subtraction=True,
        compute_pde_residual=False,
        return_state=True,
    )

    pot_default = default_remainder["potentials"].get(queue)
    pot_legacy = legacy_subtract["potentials"].get(queue)
    rel_diff = np.linalg.norm(pot_default - pot_legacy) / np.linalg.norm(pot_legacy)
    assert rel_diff < 1.0e-11


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_order1_overlap_allowed_for_remainder(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    smooth_quad_order = 7
    wave_number = 8.0
    table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-helmholtz2d-split-order1-overlap-q5.sqlite",
        q_order,
    )

    # Default order-1 path uses the non-singular series remainder, so overlap
    # between source and smooth quadrature nodes is allowed.
    default_remainder = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=2,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=1,
        helmholtz_split_smooth_quad_order=smooth_quad_order,
        compute_pde_residual=False,
        return_state=True,
    )
    pot = default_remainder["potentials"].get(queue)
    assert np.all(np.isfinite(pot))

    # Legacy subtraction path should raise the same overlap error.
    with pytest.raises(ValueError, match="shares nodes with source quadrature"):
        _run_2d_helmholtz_pde_case(
            ctx,
            queue,
            table,
            q_order=q_order,
            nlevels=2,
            fmm_order=16,
            wave_number=wave_number,
            helmholtz_split=True,
            helmholtz_split_order=1,
            helmholtz_split_smooth_quad_order=smooth_quad_order,
            helmholtz_split_order1_legacy_subtraction=True,
            compute_pde_residual=False,
        )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_power_log_single_table_matches_multilevel(
    tmp_path,
):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    wave_number = 8.0
    split_order = 3
    table_cache_path = tmp_path / "nft-helmholtz2d-split-powerlog-single-q5.sqlite"

    table = _get_laplace_2d_table(
        queue,
        table_cache_path,
        q_order,
    )

    single_level_term_tables = _get_helmholtz_split_term_tables(
        queue,
        table_cache_path,
        2,
        q_order,
        split_order,
        max_source_box_level=0,
    )
    multilevel_term_tables = _get_helmholtz_split_term_tables(
        queue,
        table_cache_path,
        2,
        q_order,
        split_order,
        max_source_box_level=3,
    )

    single = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
        helmholtz_split_term_tables=single_level_term_tables,
        compute_pde_residual=False,
        return_state=True,
    )
    multi = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
        helmholtz_split_term_tables=multilevel_term_tables,
        compute_pde_residual=False,
        return_state=True,
    )

    pot_single = single["potentials"].get(queue)
    pot_multi = multi["potentials"].get(queue)

    rel_diff = np.linalg.norm(pot_single - pot_multi) / np.linalg.norm(pot_multi)
    assert rel_diff < 5.0e-11


@pytest.mark.full_accuracy
@pytest.mark.parametrize(
    ("split_order", "q_order", "cache_name", "max_rel_pde_residual"),
    [
        pytest.param(
            2,
            5,
            "nft-laplace2d-split-order2-missing-terms-q5.sqlite",
            1.0,
            id="order2",
        ),
        pytest.param(
            4,
            4,
            "nft-laplace2d-split-order4-auto-q4.sqlite",
            2.0,
            id="order4",
        ),
    ],
)
def test_volume_fmm_2d_helmholtz_split_auto_builds_term_tables(
    tmp_path, split_order, q_order, cache_name, max_rel_pde_residual
):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    wave_number = 8.0
    table = _get_laplace_2d_table(
        queue,
        tmp_path / cache_name,
        q_order,
    )

    result = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=split_order,
    )

    assert np.isfinite(result["rel_pde_residual"])
    assert result["rel_pde_residual"] < max_rel_pde_residual


def test_volume_fmm_2d_helmholtz_split_rejects_term_tables_from_other_cache(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    wave_number = 8.0
    laplace_cache_path = tmp_path / "nft-helmholtz2d-laplace-q5.sqlite"
    split_cache_path = tmp_path / "nft-helmholtz2d-split-terms-q5.sqlite"

    table = _get_laplace_2d_table(
        queue,
        laplace_cache_path,
        q_order,
    )
    term_tables = _get_helmholtz_split_term_tables(
        queue,
        split_cache_path,
        2,
        q_order,
        2,
        max_source_box_level=3,
    )

    with pytest.raises(RuntimeError, match="same NearFieldInteractionTableManager"):
        _run_2d_helmholtz_pde_case(
            ctx,
            queue,
            table,
            q_order=q_order,
            nlevels=3,
            fmm_order=16,
            wave_number=wave_number,
            helmholtz_split=True,
            helmholtz_split_order=2,
            helmholtz_split_term_tables=term_tables,
        )


@pytest.mark.full_accuracy
def test_volume_fmm_2d_helmholtz_split_order3_smooth_equals_q_runs(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 5
    wave_number = 8.0
    table = _get_laplace_2d_table(
        queue,
        tmp_path / "nft-laplace2d-split-order3-smoothq-q5.sqlite",
        q_order,
    )

    result = _run_2d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=16,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=3,
        helmholtz_split_smooth_quad_order=q_order,
    )

    assert np.isfinite(result["rel_pde_residual"])
    assert result["rel_pde_residual"] < 1.0


@pytest.mark.full_accuracy
def test_volume_fmm_3d_helmholtz_split_order3_runs(tmp_path):
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 3
    wave_number = 6.0
    table_cache_path = tmp_path / "nft-helmholtz3d-split-order3-q3.sqlite"
    table = _get_laplace_3d_table(
        queue,
        table_cache_path,
        q_order,
    )
    term_tables = _get_helmholtz_split_term_tables(
        queue,
        table_cache_path,
        3,
        q_order,
        3,
        max_source_box_level=3,
    )
    result = _run_3d_helmholtz_pde_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=14,
        wave_number=wave_number,
        helmholtz_split=True,
        helmholtz_split_order=3,
        helmholtz_split_term_tables=term_tables,
    )

    assert np.isfinite(result["rel_pde_residual"])
    assert result["rel_pde_residual"] < 2.0


@pytest.mark.full_accuracy
def test_volume_fmm_3d_calculus_patch_residual_regression(tmp_path):
    from sumpy.point_calculus import CalculusPatch

    from volumential.volume_fmm import interpolate_volume_potential

    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    q_order = 3
    table = _get_laplace_3d_table(
        queue,
        tmp_path / "nft-calculus-patch-3d.sqlite",
        q_order,
    )

    # Use a moderately concentrated manufactured profile so the residual remains
    # sensitive to FMM/interpolation behavior without being dominated by
    # calculus-patch truncation error.
    alpha = 20.0

    coarse = _run_3d_gaussian_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=3,
        fmm_order=12,
        split_targets=False,
        return_state=True,
        tree_mode="mesh_aligned",
        alpha=alpha,
    )
    fine = _run_3d_gaussian_case(
        ctx,
        queue,
        table,
        q_order=q_order,
        nlevels=4,
        fmm_order=12,
        split_targets=False,
        return_state=True,
        tree_mode="mesh_aligned",
        alpha=alpha,
    )

    patch = CalculusPatch(center=[0.0, 0.0, 0.0], h=0.3, order=5)
    patch_targets = np.empty(3, dtype=object)
    patch_targets[0] = cl.array.to_device(queue, np.ascontiguousarray(patch.x))
    patch_targets[1] = cl.array.to_device(queue, np.ascontiguousarray(patch.y))
    patch_targets[2] = cl.array.to_device(queue, np.ascontiguousarray(patch.z))

    u_patch_coarse = interpolate_volume_potential(
        patch_targets,
        coarse["traversal"],
        coarse["wrangler"],
        coarse["potentials"],
    ).get(queue)
    u_patch_fine = interpolate_volume_potential(
        patch_targets,
        fine["traversal"],
        fine["wrangler"],
        fine["potentials"],
    ).get(queue)

    alpha = float(coarse["alpha"])

    def rhs_f(x, y, z):
        r2 = x * x + y * y + z * z
        return (6 * alpha - 4 * alpha * alpha * r2) * np.exp(-alpha * r2)

    rho_patch = rhs_f(patch.x, patch.y, patch.z)
    rel_residual_coarse = np.linalg.norm(
        -patch.laplace(u_patch_coarse) - rho_patch
    ) / np.linalg.norm(rho_patch)
    rel_residual_fine = np.linalg.norm(
        -patch.laplace(u_patch_fine) - rho_patch
    ) / np.linalg.norm(rho_patch)

    assert rel_residual_fine < rel_residual_coarse, (
        "3D calculus-patch residual did not improve under refinement "
        f"(coarse={rel_residual_coarse:.3e}, fine={rel_residual_fine:.3e})"
    )
    assert rel_residual_fine < 0.7 * rel_residual_coarse, (
        "3D calculus-patch residual improvement is too weak under refinement "
        f"(coarse={rel_residual_coarse:.3e}, fine={rel_residual_fine:.3e})"
    )
    assert rel_residual_fine < 2.0e-1, (
        "3D calculus-patch residual remains too large after refinement "
        f"(fine={rel_residual_fine:.3e}, coarse={rel_residual_coarse:.3e})"
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_nonfinite_device_check_reads_only_scalar(dtype, monkeypatch):
    from volumential.volume_fmm import _contains_nonfinite

    queue = cl.CommandQueue(create_fp64_context_or_skip())
    get = cl.array.Array.get

    def scalar_get(array, *args, **kwargs):
        assert array.size == 1
        return get(array, *args, **kwargs)

    monkeypatch.setattr(cl.array.Array, "get", scalar_get)
    data = np.ones(257, dtype=dtype)
    for invalid in [None, np.inf, -np.inf, np.nan]:
        if invalid is not None:
            data[-1] = complex(1, invalid) if data.dtype.kind == "c" else invalid
        device = cl.array.to_device(queue, data)
        assert _contains_nonfinite(device[1:]) == (invalid is not None)
    assert not _contains_nonfinite(device[:0])


def test_volume_fmm_list1_multi_source_superposition():
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
    from volumential.volume_fmm import drive_volume_fmm

    class _MockWrangler(ExpansionWranglerInterface):
        dtype = np.float64

        def multipole_expansion_zeros(self):
            return None

        def local_expansion_zeros(self):
            return None

        def output_zeros(self):
            return np.array([0.0], dtype=self.dtype)

        def reorder_sources(self, source_array):
            return source_array

        def reorder_targets(self, target_array):
            return target_array

        def reorder_potentials(self, potentials):
            return potentials

        def form_multipoles(
            self, level_start_source_box_nrs, source_boxes, src_weights
        ):
            raise AssertionError("unexpected multipole formation")

        def coarsen_multipoles(
            self, level_start_source_parent_box_nrs, source_parent_boxes, mpoles
        ):
            raise AssertionError("unexpected multipole propagation")

        def eval_direct(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            mode_coefs,
        ):
            return np.array([np.sum(mode_coefs)], dtype=self.dtype), None

        def multipole_to_local(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def eval_multipoles(
            self,
            level_start_target_box_nrs,
            target_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def form_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def refine_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        ):
            return local_exps, None

        def eval_locals(self, level_start_target_box_nrs, target_boxes, local_exps):
            return np.array([0.0], dtype=self.dtype), None

        def finalize_potentials(self, potentials):
            return potentials

    traversal = SimpleNamespace(
        tree=SimpleNamespace(nsources=3, ntargets=5),
        level_start_source_box_nrs=np.array([], dtype=np.int32),
        source_boxes=np.array([], dtype=np.int32),
        level_start_source_parent_box_nrs=np.array([], dtype=np.int32),
        source_parent_boxes=np.array([], dtype=np.int32),
        target_boxes=np.array([], dtype=np.int32),
        neighbor_source_boxes_starts=np.array([], dtype=np.int32),
        neighbor_source_boxes_lists=np.array([], dtype=np.int32),
    )

    src0 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    src1 = np.array([10.0, 20.0, 30.0], dtype=np.float64)

    src_weights = np.empty(2, dtype=object)
    src_weights[:] = [src0, src1]
    src_func = np.empty(2, dtype=object)
    src_func[:] = [src0, src1]

    timing = {}
    result = drive_volume_fmm(
        traversal,
        _MockWrangler(),
        src_weights,
        src_func,
        list1_only=True,
        exclude_list1=True,
        timing_data=timing,
    )

    assert np.isnan(timing["eval_direct"])
    if isinstance(result, np.ndarray) and result.dtype == object:
        assert len(result) == 1
        result = result[0]

    assert np.allclose(result, np.array([66.0]))


@pytest.mark.parametrize("exclude_list1", [False, True])
def test_volume_fmm_full_and_far_stage_order(exclude_list1, monkeypatch):
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
    from volumential.volume_fmm import drive_volume_fmm

    class Traversal:
        tree = SimpleNamespace(nsources=1, ntargets=1, sources_are_targets=True)

        def __getattr__(self, name):
            return None

    wrangler = ExpansionWranglerInterface()
    wrangler.dtype = np.float64
    calls = []

    def stage(name, value):
        def evaluate(*args):
            calls.append(name)
            return np.array([value]), None
        return evaluate

    far = ["multipole_to_local", "eval_multipoles", "form_locals",
           "refine_locals", "eval_locals"]
    upward = ["form_multipoles", "coarsen_multipoles"]
    for name in upward + far:
        monkeypatch.setattr(wrangler, name, stage(name, 1.0))
    monkeypatch.setattr(wrangler, "eval_direct", stage("eval_direct", 3.0))
    monkeypatch.setattr(wrangler, "output_zeros", lambda: np.zeros(1))
    monkeypatch.setattr(wrangler, "finalize_potentials", lambda value: value)
    result = drive_volume_fmm(
        Traversal(), wrangler, np.ones(1), np.ones(1),
        reorder_sources=False, reorder_potentials=False, exclude_list1=exclude_list1,
    )
    assert calls == upward + ([] if exclude_list1 else ["eval_direct"]) + far
    np.testing.assert_allclose(result, [2.0 if exclude_list1 else 5.0])


def test_volume_fmm_rejects_mismatched_source_field_counts():
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
    from volumential.volume_fmm import drive_volume_fmm

    class _MockWrangler(ExpansionWranglerInterface):
        dtype = np.float64

    traversal = SimpleNamespace(
        tree=SimpleNamespace(nsources=3, ntargets=3),
    )
    src0 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    src1 = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    src_weights = np.empty(2, dtype=object)
    src_weights[:] = [src0, src1]

    with pytest.raises(ValueError, match="same field count"):
        drive_volume_fmm(traversal, _MockWrangler(), src_weights, src0)


def test_volume_fmm_reorders_src_func_with_source_permutation():
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
    from volumential.volume_fmm import drive_volume_fmm

    class _MockWrangler(ExpansionWranglerInterface):
        dtype = np.float64

        def __init__(self):
            self._source_map = np.array([2, 0, 1], dtype=np.int32)
            self._target_map = np.array([3, 1, 4, 0, 2], dtype=np.int32)
            self.reordered_sources = []
            self.reordered_src_func = None

        def multipole_expansion_zeros(self):
            return None

        def local_expansion_zeros(self):
            return None

        def output_zeros(self):
            return np.array([0.0], dtype=self.dtype)

        def reorder_sources(self, source_array):
            src = np.asarray(source_array)
            assert src.shape[0] == self._source_map.shape[0]
            reordered = src[self._source_map]
            self.reordered_sources.append(reordered)
            return reordered

        def reorder_targets(self, target_array):
            tgt = np.asarray(target_array)
            if tgt.shape[0] != self._target_map.shape[0]:
                raise AssertionError(
                    "source fields were reordered with target permutation"
                )
            return tgt[self._target_map]

        def reorder_potentials(self, potentials):
            return potentials

        def form_multipoles(
            self, level_start_source_box_nrs, source_boxes, src_weights
        ):
            raise AssertionError("unexpected multipole formation")

        def coarsen_multipoles(
            self, level_start_source_parent_box_nrs, source_parent_boxes, mpoles
        ):
            return mpoles, None

        def eval_direct(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            mode_coefs,
        ):
            self.reordered_src_func = np.asarray(mode_coefs).copy()
            return np.array([np.sum(mode_coefs)], dtype=self.dtype), None

        def multipole_to_local(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def eval_multipoles(
            self,
            level_start_target_box_nrs,
            target_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def form_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def refine_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        ):
            return local_exps, None

        def eval_locals(self, level_start_target_box_nrs, target_boxes, local_exps):
            return np.array([0.0], dtype=self.dtype), None

        def finalize_potentials(self, potentials):
            return potentials

    traversal = SimpleNamespace(
        tree=SimpleNamespace(nsources=3, ntargets=5),
        level_start_source_box_nrs=np.array([], dtype=np.int32),
        source_boxes=np.array([], dtype=np.int32),
        level_start_source_parent_box_nrs=np.array([], dtype=np.int32),
        source_parent_boxes=np.array([], dtype=np.int32),
        target_boxes=np.array([], dtype=np.int32),
        neighbor_source_boxes_starts=np.array([], dtype=np.int32),
        neighbor_source_boxes_lists=np.array([], dtype=np.int32),
    )

    src_weights = np.array([1.0, 2.0, 4.0], dtype=np.float64)
    src_func = np.array([10.0, 20.0, 40.0], dtype=np.float64)

    wrangler = _MockWrangler()
    result = drive_volume_fmm(
        traversal,
        wrangler,
        src_weights,
        src_func,
        list1_only=True,
    )

    assert np.allclose(wrangler.reordered_sources[0], np.array([4.0, 1.0, 2.0]))
    assert np.allclose(wrangler.reordered_src_func, np.array([40.0, 10.0, 20.0]))
    assert np.allclose(result, np.array([70.0]))


def test_volume_fmm_list1_nonfinite_table_values_raise():
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
    from volumential.volume_fmm import drive_volume_fmm

    class _MockWrangler(ExpansionWranglerInterface):
        dtype = np.float64

        def multipole_expansion_zeros(self):
            return None

        def local_expansion_zeros(self):
            return None

        def output_zeros(self):
            return np.zeros(2, dtype=self.dtype)

        def reorder_sources(self, source_array):
            return source_array

        def reorder_targets(self, target_array):
            return target_array

        def reorder_potentials(self, potentials):
            return potentials

        def form_multipoles(
            self, level_start_source_box_nrs, source_boxes, src_weights
        ):
            return None, None

        def coarsen_multipoles(
            self, level_start_source_parent_box_nrs, source_parent_boxes, mpoles
        ):
            return mpoles, None

        def eval_direct(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            mode_coefs,
        ):
            return np.array([np.nan, 1.0], dtype=self.dtype), None

        def eval_direct_p2p(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            src_weights,
        ):
            raise AssertionError("list1 p2p fallback should never be used")

        def multipole_to_local(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def eval_multipoles(
            self,
            level_start_target_box_nrs,
            target_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def form_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def refine_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        ):
            return local_exps, None

        def eval_locals(self, level_start_target_box_nrs, target_boxes, local_exps):
            return np.array([0.0], dtype=self.dtype), None

        def finalize_potentials(self, potentials):
            return potentials

    traversal = SimpleNamespace(
        tree=SimpleNamespace(nsources=3, ntargets=2, sources_are_targets=True),
        level_start_source_box_nrs=np.array([], dtype=np.int32),
        source_boxes=np.array([], dtype=np.int32),
        level_start_source_parent_box_nrs=np.array([], dtype=np.int32),
        source_parent_boxes=np.array([], dtype=np.int32),
        target_boxes=np.array([], dtype=np.int32),
        neighbor_source_boxes_starts=np.array([], dtype=np.int32),
        neighbor_source_boxes_lists=np.array([], dtype=np.int32),
    )

    src_weights = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    src_func = np.array([10.0, 20.0, 30.0], dtype=np.float64)

    wrangler = _MockWrangler()
    with pytest.raises(RuntimeError, match="non-finite values"):
        drive_volume_fmm(
            traversal,
            wrangler,
            src_weights,
            src_func,
            list1_only=True,
        )


def test_volume_fmm_rejects_allow_list1_p2p_fallback_option():
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
    from volumential.volume_fmm import drive_volume_fmm

    class _MockWrangler(ExpansionWranglerInterface):
        dtype = np.float64

        def multipole_expansion_zeros(self):
            return None

        def local_expansion_zeros(self):
            return None

        def output_zeros(self):
            return np.zeros(1, dtype=self.dtype)

        def reorder_sources(self, source_array):
            return source_array

        def reorder_targets(self, target_array):
            return target_array

        def reorder_potentials(self, potentials):
            return potentials

        def form_multipoles(
            self, level_start_source_box_nrs, source_boxes, src_weights
        ):
            return None, None

        def coarsen_multipoles(
            self, level_start_source_parent_box_nrs, source_parent_boxes, mpoles
        ):
            return mpoles, None

        def eval_direct(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            mode_coefs,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def eval_direct_p2p(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            src_weights,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def multipole_to_local(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def eval_multipoles(
            self,
            level_start_target_box_nrs,
            target_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def form_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def refine_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        ):
            return local_exps, None

        def eval_locals(self, level_start_target_box_nrs, target_boxes, local_exps):
            return np.array([0.0], dtype=self.dtype), None

        def finalize_potentials(self, potentials):
            return potentials

    traversal = SimpleNamespace(
        tree=SimpleNamespace(nsources=1, ntargets=1, sources_are_targets=True),
        level_start_source_box_nrs=np.array([], dtype=np.int32),
        source_boxes=np.array([], dtype=np.int32),
        level_start_source_parent_box_nrs=np.array([], dtype=np.int32),
        source_parent_boxes=np.array([], dtype=np.int32),
        target_boxes=np.array([], dtype=np.int32),
        neighbor_source_boxes_starts=np.array([], dtype=np.int32),
        neighbor_source_boxes_lists=np.array([], dtype=np.int32),
    )

    src_weights = np.array([1.0], dtype=np.float64)
    src_func = np.array([2.0], dtype=np.float64)

    with pytest.raises(TypeError, match="allow_list1_p2p_fallback"):
        drive_volume_fmm(
            traversal,
            _MockWrangler(),
            src_weights,
            src_func,
            allow_list1_p2p_fallback=True,
        )


def test_volume_fmm_rejects_multi_source_full_sumpy_path(monkeypatch):
    from volumential import volume_fmm
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface

    class _MockSumpyWrangler(ExpansionWranglerInterface):
        dtype = np.float64

    monkeypatch.setattr(
        volume_fmm,
        "FPNDSumpyExpansionWrangler",
        _MockSumpyWrangler,
    )

    traversal = SimpleNamespace(tree=SimpleNamespace(nsources=3, ntargets=5))

    src0 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    src1 = np.array([10.0, 20.0, 30.0], dtype=np.float64)

    src_weights = np.empty(2, dtype=object)
    src_weights[:] = [src0, src1]
    src_func = np.empty(2, dtype=object)
    src_func[:] = [src0, src1]

    with pytest.raises(NotImplementedError, match="list1_only=True"):
        volume_fmm.drive_volume_fmm(
            traversal,
            _MockSumpyWrangler(),
            src_weights,
            src_func,
        )


@pytest.mark.parametrize("noutputs", [1, 2])
def test_volume_fmm_direct_eval_accepts_fmmlib_plain_arrays(monkeypatch, noutputs):
    from volumential import volume_fmm
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface

    class _DummyP2P:
        def __init__(self, target_kernels, *args, **kwargs):
            self.nresults = len(target_kernels)

        def __call__(self, setup_actx, targets, sources, strengths, **kwargs):
            base = np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float64)
            return tuple(base + i for i in range(self.nresults))

    class _MockFMMLibWrangler(ExpansionWranglerInterface):
        dtype = np.float64

        def __init__(self):
            queue = object()
            self.queue = queue
            self.tree_indep = SimpleNamespace(
                target_kernels=tuple(object() for _ in range(noutputs)),
                exclude_self=False,
                _setup_actx=SimpleNamespace(queue=queue),
            )

        def multipole_expansion_zeros(self):
            return None

        def local_expansion_zeros(self):
            return None

        def output_zeros(self):
            return np.zeros(4, dtype=self.dtype)

        def reorder_sources(self, source_array):
            return source_array

        def reorder_targets(self, target_array):
            return target_array

        def reorder_potentials(self, potentials):
            return potentials

        def form_multipoles(
            self, level_start_source_box_nrs, source_boxes, src_weights
        ):
            return np.array([0.0], dtype=self.dtype), None

        def coarsen_multipoles(
            self, level_start_source_parent_box_nrs, source_parent_boxes, mpoles
        ):
            return mpoles, None

        def eval_direct(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            mode_coefs,
        ):
            return np.array([1.0, 2.0, 3.0, 4.0], dtype=self.dtype), None

        def eval_direct_p2p(
            self,
            target_boxes,
            neighbor_sources_starts,
            neighbor_sources_lists,
            src_weights,
        ):
            return np.array([0.5, 0.5, 0.5, 0.5], dtype=self.dtype), None

        def multipole_to_local(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def eval_multipoles(
            self,
            level_start_target_box_nrs,
            target_boxes,
            starts,
            lists,
            mpole_exps,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def form_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        ):
            return np.array([0.0], dtype=self.dtype), None

        def refine_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        ):
            return local_exps, None

        def eval_locals(self, level_start_target_box_nrs, target_boxes, local_exps):
            return np.array([0.0], dtype=self.dtype), None

        def finalize_potentials(self, potentials):
            return potentials

    class _Traversal(SimpleNamespace):
        def get(self, queue):
            return self

    monkeypatch.setattr(volume_fmm, "FPNDFMMLibExpansionWrangler", _MockFMMLibWrangler)
    monkeypatch.setattr(volume_fmm.cl.array, "to_device", lambda queue, ary: ary)
    monkeypatch.setitem(sys.modules, "sumpy", SimpleNamespace(P2P=_DummyP2P))

    traversal = _Traversal(
        tree=SimpleNamespace(
            nsources=3,
            ntargets=4,
            targets=np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            sources=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        ),
        level_start_source_box_nrs=np.array([], dtype=np.int32),
        source_boxes=np.array([], dtype=np.int32),
        level_start_source_parent_box_nrs=np.array([], dtype=np.int32),
        source_parent_boxes=np.array([], dtype=np.int32),
        target_boxes=np.array([], dtype=np.int32),
        neighbor_source_boxes_starts=np.array([], dtype=np.int32),
        neighbor_source_boxes_lists=np.array([], dtype=np.int32),
        from_sep_close_smaller_starts=None,
        from_sep_close_bigger_starts=None,
    )

    src_weights = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    src_func = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    result = volume_fmm.drive_volume_fmm(
        traversal,
        _MockFMMLibWrangler(),
        src_weights,
        src_func,
        direct_evaluation=True,
        reorder_sources=False,
        reorder_potentials=False,
    )

    expected = np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float64)
    if noutputs == 1:
        assert np.allclose(result, expected)
    else:
        assert len(result) == 2
        assert np.allclose(result[0], expected)
        assert np.allclose(result[1], expected + 1.0)


# {{{ make sure context getter works


def test_cl_ctx_getter(ctx_factory):
    logging.basicConfig(level=logging.INFO)

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    rng = np.random.default_rng(seed=42)
    a_np = rng.random(50000, dtype=np.float32)
    b_np = rng.random(50000, dtype=np.float32)

    mf = cl.mem_flags
    a_g = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a_np)
    b_g = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b_np)

    prg = cl.Program(
        ctx,
        """
    __kernel void sum(
        __global const float *a_g, __global const float *b_g,
        __global float *res_g) {
      int gid = get_global_id(0);
      res_g[gid] = a_g[gid] + b_g[gid];
    }
    """,
    ).build()

    res_g = cl.Buffer(ctx, mf.WRITE_ONLY, a_np.nbytes)
    prg.sum(queue, a_np.shape, None, a_g, b_g, res_g)

    res_np = np.empty_like(a_np)
    cl.enqueue_copy(queue, res_np, res_g)

    # Check on CPU with Numpy:
    assert np.linalg.norm(res_np - (a_np + b_np)) < 1e-12


@pytest.mark.skipif(
    mg.provider != "meshgen_boxtree",
    reason="Meshgen boxtree backend is unavailable",
)
def test_meshgen_boxtree_gmsh_export(ctx_factory, tmp_path):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    mesh = mg.MeshGen3D(degree=2, nlevels=1, a=-1.0, b=1.0, queue=queue)
    mesh_file = tmp_path / "box_grid.msh"
    mesh.generate_gmsh(str(mesh_file))

    assert mesh_file.exists()
    mesh_text = mesh_file.read_text(encoding="ascii")
    assert "$MeshFormat" in mesh_text
    assert "$Nodes" in mesh_text
    assert "$Elements" in mesh_text


@pytest.mark.skipif(
    mg.provider != "meshgen_boxtree",
    reason="Meshgen boxtree backend is unavailable",
)
def test_meshgen_boxtree_gmsh_export_non_dyadic_bounds(ctx_factory, tmp_path):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    mesh = mg.MeshGen2D(degree=2, nlevels=2, a=0.1, b=0.9, queue=queue)
    mesh_file = tmp_path / "box_grid_non_dyadic.msh"
    mesh.generate_gmsh(str(mesh_file))

    lines = mesh_file.read_text(encoding="ascii").splitlines()
    node_count = int(lines[lines.index("$Nodes") + 1])
    element_count = int(lines[lines.index("$Elements") + 1])
    level = int(mesh._leaf_levels()[0])
    expected_nodes = (2**level + 1) ** mesh.dim
    expected_elements = (2**level) ** mesh.dim

    assert node_count == expected_nodes
    assert element_count == expected_elements


@pytest.mark.skipif(
    mg.provider != "meshgen_boxtree",
    reason="Meshgen boxtree backend is unavailable",
)
def test_meshgen_boxtree_gmsh_export_rejects_mixed_levels(ctx_factory, tmp_path):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    mesh = mg.MeshGen2D(degree=2, nlevels=2, a=-1.0, b=1.0, queue=queue)
    for _ in range(3):
        criteria = np.arange(mesh.n_active_cells(), dtype=float)
        mesh.update_mesh(
            criteria,
            top_fraction_of_cells=0.25,
            bottom_fraction_of_cells=0.0,
        )

    assert len(np.unique(mesh._leaf_levels())) > 1

    mesh_file = tmp_path / "box_grid_adaptive.msh"
    with pytest.raises(NotImplementedError, match="uniform-level box meshes"):
        mesh.generate_gmsh(str(mesh_file))


# }}}

# {{{ laplace volume potential


@pytest.fixture
def laplace_problem(ctx_factory, tmp_path_factory):
    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    dim = 2
    dtype = np.float64

    q_order = 2  # quadrature order
    n_levels = 3  # 2^(n_levels-1) subintervals in 1D

    # adaptive_mesh = True
    n_refinement_loops = 100
    refined_n_cells = 1000
    rratio_top = 0.2
    rratio_bot = 0.5

    # bounding box
    a = -1.0
    b = 1.0

    m_order = 15  # multipole order

    alpha = 160 / np.sqrt(2)

    def source_field(x):
        assert len(x) == dim
        assert dim == 2
        norm2 = x[0] ** 2 + x[1] ** 2
        lap_u = (4 * alpha**2 * norm2 - 4 * alpha) * np.exp(-alpha * norm2)
        return -lap_u

    def exact_solu(x, y):
        norm2 = x**2 + y**2
        return np.exp(-alpha * norm2)

    # {{{ generate quad points

    mesh = mg.MeshGen2D(q_order, n_levels, a, b)
    iloop = 0
    while mesh.n_active_cells() < refined_n_cells:
        iloop += 1
        crtr = np.array(
            [
                np.abs(source_field(c) * m)
                for (c, m) in zip(
                    mesh.get_cell_centers(),
                    mesh.get_cell_measures(),
                    strict=True,
                )
            ]
        )
        mesh.update_mesh(crtr, rratio_top, rratio_bot)
        if iloop > n_refinement_loops:
            logger.warning("Max number of refinement loops reached.")
            break

    q_points = mesh.get_q_points()
    q_weights = mesh.get_q_weights()
    # q_radii = None

    assert len(q_points) == len(q_weights)
    assert q_points.shape[1] == dim

    q_points_org = q_points
    q_points = np.ascontiguousarray(np.transpose(q_points))

    from pytools.obj_array import new_1d as obj_array_1d

    q_points = obj_array_1d(
        [cl.array.to_device(queue, q_points[i]) for i in range(dim)]
    )

    q_weights = cl.array.to_device(queue, q_weights)
    # q_radii = cl.array.to_device(queue, q_radii)

    # }}}

    # {{{ discretize the source field

    source_vals = cl.array.to_device(
        queue, np.array([source_field(qp) for qp in q_points_org])
    )

    # particle_weigt = source_val * q_weight

    # }}} End discretize the source field

    # {{{ build tree and traversals

    # tune max_particles_in_box to reconstruct the mesh
    from boxtree.array_context import PyOpenCLArrayContext

    from volumential.tree_interactive_build import build_particle_tree_from_box_tree

    actx = PyOpenCLArrayContext(queue)
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_points_org)

    from boxtree.traversal import FMMTraversalBuilder

    tg = FMMTraversalBuilder(actx)
    trav, _ = tg(actx, tree)

    # }}} End build tree and traversals

    # {{{ build near field potential table

    from volumential.table_manager import NearFieldInteractionTableManager

    table_dir = tmp_path_factory.mktemp("laplace-problem-nft")
    table_file = table_dir / "nft-test-volume-fmm.sqlite"
    tm = NearFieldInteractionTableManager(str(table_file))
    nftable, _ = tm.get_table(dim, "Laplace", q_order, queue=queue)

    # }}} End build near field potential table

    # {{{ sumpy expansion for laplace kernel

    from sumpy.expansion.local import LinearPDEConformingVolumeTaylorLocalExpansion

    # from sumpy.expansion.multipole import VolumeTaylorMultipoleExpansion
    # from sumpy.expansion.local import VolumeTaylorLocalExpansion
    from sumpy.expansion.multipole import (
        LinearPDEConformingVolumeTaylorMultipoleExpansion,
    )
    from sumpy.kernel import LaplaceKernel

    knl = LaplaceKernel(dim)
    out_kernels = [knl]
    local_expn_class = LinearPDEConformingVolumeTaylorLocalExpansion
    mpole_expn_class = LinearPDEConformingVolumeTaylorMultipoleExpansion
    # local_expn_class = partial(VolumeTaylorLocalExpansion, use_rscale=None)
    # mpole_expn_class = partial(VolumeTaylorMultipoleExpansion, use_rscale=None)

    exclude_self = True
    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        out_kernels,
        exclude_self=exclude_self,
    )

    if exclude_self:
        target_to_source = np.arange(tree.ntargets, dtype=np.int32)
        self_extra_kwargs = {"target_to_source": target_to_source}
    else:
        self_extra_kwargs = {}

    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=trav,
        near_field_table=nftable,
        dtype=dtype,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: m_order,
        quad_order=q_order,
        self_extra_kwargs=self_extra_kwargs,
    )

    # }}} End sumpy expansion for laplace kernel

    exact_vals = cl.array.to_device(
        queue,
        np.array([exact_solu(qp[0], qp[1]) for qp in q_points_org], dtype=dtype),
    )

    return trav, wrangler, source_vals, q_weights, exact_vals


# }}} End laplace volume potential


@pytest.mark.skipif(
    mg.provider != "meshgen_boxtree",
    reason="Adaptive mesh module is not available",
)
def test_volume_fmm_laplace(laplace_problem):

    trav, wrangler, source_vals, q_weights, exact_vals = laplace_problem

    from volumential.volume_fmm import drive_volume_fmm

    (fmm_pot,) = drive_volume_fmm(
        trav, wrangler, source_vals * q_weights, source_vals, direct_evaluation=False
    )

    exact_host = exact_vals.get()
    fmm_host = wrangler.tree_indep._setup_actx.to_numpy(fmm_pot)
    if os.environ.get("VOLUMENTIAL_DEBUG_NAN"):
        print("fmm sample", fmm_host[:8])
        print("exact sample", exact_host[:8])
        print("abs err sample", np.abs(exact_host - fmm_host)[:8])
        print("max abs fmm", np.nanmax(np.abs(fmm_host)))
        print("max abs exact", np.nanmax(np.abs(exact_host)))
    max_err = np.nanmax(np.abs(exact_host - fmm_host))
    assert np.isfinite(max_err)
    # About 1.1e-4 on a CPU device. The uniform 32 x 32 tree that the balancer
    # made of this refinement while it also required every colleague of a
    # non-leaf box to be non-leaf gives 2.7e-3.
    assert float(max_err) < 1e-3


@pytest.mark.skipif(
    mg.provider != "meshgen_boxtree",
    reason="Adaptive mesh module is not available",
)
@pytest.mark.parametrize(
    ("q_order", "fmm_order", "max_error_bound", "rel_l2_error_bound"),
    [
        # About 3.0e-7 and 1.1e-7 on a CPU device.
        (6, 15, 3e-6, 1e-6),
        # About 2.28e-9 and 6.1e-10 on a CPU device. With point quadrature for
        # the List 4 sources (list4_upsampling=1) the max error is 2.90e-9:
        # those pairs are 21% of it.
        (8, 25, 2.5e-9, 1e-9),
    ],
)
def test_volume_fmm_laplace_graded_tree_matches_exact_solution(
    ctx_factory, tmp_path, *, q_order, fmm_order, max_error_bound,
    rel_l2_error_bound,
):
    """The volume FMM keeps its accuracy on a graded tree.

    A uniform tree has empty lists 3 and 4 and only equal-size boxes in list 1,
    so it cannot catch a mistake in the interactions between boxes of
    different sizes. This tree is refined around a narrow Gaussian that sits
    on the flank of a broad one, so leaves of three levels meet where the
    source is large, and the potential is compared with the exact solution.
    On a CPU device, leaving out the list 3, the list 4 or the cross-level
    list 1 interactions raises the relative L2 error from about 1e-7 to above
    0.1. At ``q_order`` 8 the bound also needs the List 4 sources upsampled
    (:mod:`volumential.wranglers.list4_upsampling`).
    """
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import LaplaceKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    dim = 2
    lower, upper = -0.5, 0.5
    # (amplitude, alpha, center) of the Gaussian terms of the exact solution
    # u; outside the box both are below exp(-30).
    gaussians = (
        (1.0, 160.0, np.array([-0.05, -0.03])),
        (0.5, 1600.0, np.array([0.1, 0.07])),
    )

    def exact_solution(x):
        return sum(
            amplitude * np.exp(-alpha * np.sum((x - center[:, None]) ** 2, axis=0))
            for amplitude, alpha, center in gaussians
        )

    def source_density(x):
        # f = -Laplacian(u)
        density = np.zeros(x.shape[1])
        for amplitude, alpha, center in gaussians:
            r2 = np.sum((x - center[:, None]) ** 2, axis=0)
            bump = amplitude * np.exp(-alpha * r2)
            density -= (4 * alpha**2 * r2 - 4 * alpha) * bump
        return density

    # 16 x 16 leaves, then two passes that refine every leaf closer than 0.12
    # to the center of the narrow Gaussian; keeping the tree 2:1 balanced
    # grades the transition.
    narrow_center = gaussians[1][2]
    mesh = mg.MeshGen2D(q_order, 5, lower, upper, queue=queue)
    for _ in range(2):
        half_sides = 0.5 * np.sqrt(mesh.get_cell_measures())
        gaps = np.maximum(
            np.abs(mesh.get_cell_centers() - narrow_center) - half_sides[:, None], 0
        )
        refine_flags = np.zeros(mesh.boxtree.nboxes, dtype=bool)
        marked = np.hypot(gaps[:, 0], gaps[:, 1]) < 0.12
        refine_flags[mesh.boxtree.active_boxes.get()[marked]] = True
        mesh.boxtree.refine_and_coarsen(
            refine_flags=refine_flags,
            coarsen_flags=np.zeros_like(refine_flags),
        )
    assert set(np.unique(mesh._leaf_levels()).tolist()) == {4, 5, 6}

    nodes = np.ascontiguousarray(mesh.get_q_points().T)
    _, q_weights, tree, trav = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[lower, upper]] * dim),
    )

    def to_host(ary):
        return ary.get(queue) if isinstance(ary, cl.array.Array) else np.asarray(ary)

    # The traversal must exercise what a uniform tree cannot.
    box_levels = to_host(tree.box_levels)
    list1_starts = to_host(trav.neighbor_source_boxes_starts)
    list1_sources = to_host(trav.neighbor_source_boxes_lists)
    list1_target_levels = np.repeat(
        box_levels[to_host(trav.target_boxes)], np.diff(list1_starts)
    )
    assert np.any(box_levels[list1_sources] != list1_target_levels)
    assert sum(len(to_host(lev.lists)) for lev in trav.from_sep_smaller_by_level) > 0
    assert len(to_host(trav.from_sep_bigger_lists)) > 0

    knl = LaplaceKernel(dim)
    expn_factory = DefaultExpansionFactory()
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(expn_factory.get_multipole_expansion_class(knl), knl),
        partial(expn_factory.get_local_expansion_class(knl), knl),
        [knl],
        exclude_self=True,
    )
    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=trav,
        near_field_table=_get_laplace_2d_table(
            queue, tmp_path / f"nft-laplace2d-graded-q{q_order}.sqlite", q_order
        ),
        dtype=np.float64,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        self_extra_kwargs={
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        },
    )

    source_vals = cl.array.to_device(queue, source_density(nodes))
    (pot,) = drive_volume_fmm(trav, wrangler, source_vals * q_weights, source_vals)

    reference = exact_solution(nodes)
    weights = q_weights.get(queue)
    error = pot.get(queue) - reference
    max_error = float(np.max(np.abs(error)))
    rel_l2_error = float(
        np.sqrt(np.sum(weights * error**2) / np.sum(weights * reference**2))
    )
    assert max_error < max_error_bound, (
        f"max error {max_error:.3e} on a graded tree"
    )
    assert rel_l2_error < rel_l2_error_bound, (
        f"relative L2 error {rel_l2_error:.3e} on a graded tree"
    )


@pytest.mark.skipif(
    mg.provider != "meshgen_boxtree",
    reason="Adaptive mesh module is not available",
)
def test_volume_fmm_far_field_matches_direct_sum_with_leaf_colleagues(
    ctx_factory, tmp_path
):
    """Lists 2, 3 and 4 are complete when non-leaf boxes have leaf colleagues.

    The balancer enforces only the 2:1 condition between adjacent leaves, so a
    box can be split while a colleague of the same size stays a leaf. The
    children of the split box that do not touch that colleague see it through
    List 4, and it sees them through List 3; a uniform tree has neither list.
    Everything but List 1 is compared here with a direct sum, over the same
    quadrature nodes and weights, of every source outside the target box's
    List 1. List 1 is first checked against the geometry, since a far box
    filed there instead of in List 3 or 4 would drop out of both sides. The
    charges are random, so no interaction is negligible: dropping or doubling
    a single List 2, 3 or 4 entry of the traversal raises the error by many
    orders of magnitude. The direct sum is a point sum, so the List 4 sources
    are not upsampled for it (``list4_upsampling=1``). The default, upsampled
    far field is then checked to differ from it only in its List 4 part; that
    part itself is checked in ``test_list4_upsampling.py``.
    """
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import LaplaceKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    dim = 2
    q_order = 4
    fmm_order = 20
    lower, upper = -0.5, 0.5

    # 8 x 8 leaves, then split the leaf that holds `point` twice; keeping the
    # tree 2:1 balanced splits some of its neighbours as well, and their
    # colleagues further out stay leaves.
    point = np.array([0.1, 0.07])
    mesh = mg.MeshGen2D(q_order, 4, lower, upper, queue=queue)
    for _ in range(2):
        half_sides = 0.5 * np.sqrt(mesh.get_cell_measures())
        offsets = np.abs(mesh.get_cell_centers() - point)
        (ileaf,) = np.flatnonzero(np.all(offsets < half_sides[:, None], axis=1))
        refine_flags = np.zeros(mesh.boxtree.nboxes, dtype=bool)
        refine_flags[mesh.boxtree.active_boxes.get()[ileaf]] = True
        mesh.boxtree.refine_and_coarsen(
            refine_flags=refine_flags,
            coarsen_flags=np.zeros_like(refine_flags),
        )

    nodes = np.ascontiguousarray(mesh.get_q_points().T)
    _, q_weights, tree, trav = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[lower, upper]] * dim),
    )

    def to_host(ary):
        return ary.get(queue) if isinstance(ary, cl.array.Array) else np.asarray(ary)

    # The tree must have what this test is about.
    is_leaf = np.all(to_host(tree.box_child_ids)[:, : tree.nboxes] == 0, axis=0)
    colleague_starts = to_host(trav.same_level_non_well_sep_boxes_starts)
    colleague_lists = to_host(trav.same_level_non_well_sep_boxes_lists)
    assert any(
        not is_leaf[ibox]
        and np.any(
            is_leaf[colleague_lists[colleague_starts[ibox] : colleague_starts[ibox + 1]]]
        )
        for ibox in range(tree.nboxes)
    )
    assert sum(len(to_host(lev.lists)) for lev in trav.from_sep_smaller_by_level) > 0
    assert len(to_host(trav.from_sep_bigger_lists)) > 0

    # Leaf box of each node, in the user order of `nodes`.
    user_source_ids = to_host(tree.user_source_ids)
    box_source_starts = to_host(tree.box_source_starts)
    box_source_counts = to_host(tree.box_source_counts_nonchild)
    node_box = np.full(nodes.shape[1], -1)
    for ibox in np.flatnonzero(is_leaf):
        start = box_source_starts[ibox]
        node_box[user_source_ids[start : start + box_source_counts[ibox]]] = ibox
    assert np.all(node_box >= 0)

    charges = np.random.default_rng(seed=17).uniform(0.5, 1.5, nodes.shape[1])
    weighted_charges = charges * q_weights.get(queue)

    # List 1 of a target box must hold the box itself and exactly the leaves
    # that touch it, each once.
    leaves = np.flatnonzero(is_leaf)
    box_centers = to_host(tree.box_centers)
    box_sizes = tree.root_extent / 2.0 ** to_host(tree.box_levels)
    smallest_size = box_sizes[leaves].min()

    target_boxes = to_host(trav.target_boxes)
    list1_starts = to_host(trav.neighbor_source_boxes_starts)
    list1_lists = to_host(trav.neighbor_source_boxes_lists)
    far_direct = np.full(nodes.shape[1], np.nan)
    for itarget_box, target_box in enumerate(target_boxes):
        gaps = np.max(
            np.abs(box_centers[:, leaves] - box_centers[:, target_box, None])
            - (box_sizes[leaves] + box_sizes[target_box]) / 2,
            axis=0,
        )
        near_boxes = leaves[gaps < smallest_size / 2]
        start, end = list1_starts[itarget_box : itarget_box + 2]
        assert np.array_equal(np.sort(list1_lists[start:end]), near_boxes), (
            f"List 1 of box {target_box} is not the box and the leaves that touch it"
        )
        targets = node_box == target_box
        sources = ~np.isin(node_box, near_boxes)
        dist = np.sqrt(
            np.sum(
                (nodes[:, targets, None] - nodes[:, None, sources]) ** 2, axis=0
            )
        )
        green = -np.log(dist) / (2 * np.pi)
        far_direct[targets] = green @ weighted_charges[sources]
    assert np.all(np.isfinite(far_direct))

    knl = LaplaceKernel(dim)
    expn_factory = DefaultExpansionFactory()
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(expn_factory.get_multipole_expansion_class(knl), knl),
        partial(expn_factory.get_local_expansion_class(knl), knl),
        [knl],
        exclude_self=True,
    )
    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=trav,
        near_field_table=_get_laplace_2d_table(
            queue, tmp_path / "nft-laplace2d-q4.sqlite", q_order
        ),
        dtype=np.float64,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        self_extra_kwargs={
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        },
        list4_upsampling=1,
    )

    (far_fmm,) = drive_volume_fmm(
        trav,
        wrangler,
        cl.array.to_device(queue, weighted_charges),
        cl.array.to_device(queue, charges),
        exclude_list1=True,
    )

    rel_error = float(
        np.max(np.abs(far_fmm.get(queue) - far_direct)) / np.max(np.abs(far_direct))
    )
    # About 1.3e-12 on a CPU device, which is rounding level: FMM order 25 gives
    # the same. Dropping or doubling one List 2, 3 or 4 entry gives 9e-3 to
    # 6e-2.
    assert rel_error < 1e-9, f"far field off by {rel_error:.3e} from a direct sum"

    # By default the List 4 sources are upsampled. That must change the List 4
    # pairs and nothing else: the far field moves by exactly the change in its
    # List 4 part, and not at all at the nodes no List 4 source reaches.
    from pytools.obj_array import new_1d as obj_array_1d

    upsampled_wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=trav,
        near_field_table=wrangler.near_field_table,
        dtype=np.float64,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        self_extra_kwargs={
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        },
    )
    assert upsampled_wrangler.list4_upsampling > 1
    (far_upsampled,) = drive_volume_fmm(
        trav,
        upsampled_wrangler,
        cl.array.to_device(queue, weighted_charges),
        cl.array.to_device(queue, charges),
        exclude_list1=True,
    )

    def list4_part(wrangler):
        weights = obj_array_1d(
            [wrangler.reorder_sources(cl.array.to_device(queue, weighted_charges))]
        )
        local_exps, _ = wrangler.form_locals(
            trav.level_start_target_or_target_parent_box_nrs,
            trav.target_or_target_parent_boxes,
            trav.from_sep_bigger_starts,
            trav.from_sep_bigger_lists,
            weights,
        )
        local_exps, _ = wrangler.refine_locals(
            trav.level_start_target_or_target_parent_box_nrs,
            trav.target_or_target_parent_boxes,
            local_exps,
        )
        potentials, _ = wrangler.eval_locals(
            trav.level_start_target_box_nrs, trav.target_boxes, local_exps
        )
        (potential,) = wrangler.finalize_potentials(
            wrangler.reorder_potentials(potentials)
        )
        return potential.get(queue)

    list4_point = list4_part(wrangler)
    list4_change = list4_part(upsampled_wrangler) - list4_point
    change = far_upsampled.get(queue) - far_fmm.get(queue)
    scale = np.max(np.abs(far_direct))
    mismatch = np.max(np.abs(change - list4_change)) / scale
    logger.info(
        "upsampling List 4 moved its part of the far field by %.2e and the far "
        "field by that to %.2e, relative to its max",
        np.max(np.abs(list4_change)) / scale,
        mismatch,
    )
    # On a CPU device the List 4 part changes by 1.3e-6 of the far field's max,
    # and the far field by that to 2e-15.
    assert np.max(np.abs(list4_change)) > 1e-8 * scale
    assert mismatch < 1e-13, (
        f"upsampling List 4 changed the rest of the far field by {mismatch:.3e}"
    )
    unreached = list4_point == 0
    assert np.any(unreached)
    assert np.all(change[unreached] == 0)


@pytest.mark.skipif(
    mg.provider != "meshgen_boxtree",
    reason="Adaptive mesh module is not available",
)
@pytest.mark.parametrize("bbox_radius", [1.0, 1.3])
def test_volume_fmm_calculus_patch_matches_source_density(
    ctx_factory, tmp_path, bbox_radius
):
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import LaplaceKernel
    from sumpy.point_calculus import CalculusPatch

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.geometry import BoundingBoxFactory, BoxFMMGeometryFactory
    from volumential.table_manager import NearFieldInteractionTableManager
    from volumential.volume_fmm import drive_volume_fmm, interpolate_volume_potential

    ctx = ctx_factory()
    queue = cl.CommandQueue(ctx)

    dim = 2
    q_order = 4
    nlevels = 5
    fmm_order = 15

    bbox = BoundingBoxFactory(
        dim=dim,
        center=np.array([0.0, 0.0]),
        radius=float(bbox_radius),
    )
    geo = BoxFMMGeometryFactory(
        ctx,
        dim=dim,
        order=q_order,
        nlevels=nlevels,
        bbox_getter=bbox,
    )(queue)

    patch = CalculusPatch(center=[0.0, 0.0], h=0.36, order=7)
    patch_targets = np.empty(dim, dtype=object)
    patch_targets[0] = cl.array.to_device(queue, np.ascontiguousarray(patch.x))
    patch_targets[1] = cl.array.to_device(queue, np.ascontiguousarray(patch.y))

    def source_density(x, y):
        return np.exp(0.3 * x - 0.2 * y) * np.cos(0.8 * x + 0.6 * y)

    src_vals_user = source_density(geo.nodes[0].get(queue), geo.nodes[1].get(queue))
    src_vals = cl.array.to_device(queue, np.ascontiguousarray(src_vals_user))
    src_weights = src_vals * geo.weights

    knl = LaplaceKernel(dim)
    expn_factory = DefaultExpansionFactory()
    local_expn_class = expn_factory.get_local_expansion_class(knl)
    mpole_expn_class = expn_factory.get_multipole_expansion_class(knl)

    table_file = tmp_path / "nft-calculus-patch.sqlite"
    tm = NearFieldInteractionTableManager(str(table_file), queue=queue)
    nftable, _ = tm.get_table(
        dim, "Laplace", q_order, force_recompute=True, queue=queue
    )

    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_expn_class, knl),
        partial(local_expn_class, knl),
        [knl],
        exclude_self=False,
    )
    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        traversal=geo.traversal,
        near_field_table=nftable,
        dtype=np.float64,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: fmm_order,
        quad_order=q_order,
        queue=queue,
    )

    (u_src,) = drive_volume_fmm(
        geo.traversal,
        wrangler,
        src_weights,
        src_vals,
        direct_evaluation=False,
        reorder_sources=True,
        reorder_potentials=True,
    )

    u_patch = interpolate_volume_potential(
        patch_targets,
        geo.traversal,
        wrangler,
        u_src,
    ).get(queue)

    minus_lap = -patch.laplace(u_patch)
    rho_patch = source_density(patch.x, patch.y)

    rel_residual = np.linalg.norm(minus_lap - rho_patch) / np.linalg.norm(rho_patch)
    assert float(rel_residual) < 5.0e-4


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        exec(sys.argv[1])
    else:
        pytest.main([__file__])


# vim: filetype=pyopencl:foldmethod=marker


@pytest.mark.parametrize("profiled", [False, True])
def test_sumpy_timing_reports_opencl_command_duration(ctx_factory, profiled):
    from volumential.wranglers.timing import SumpyTimingFuture

    ctx = ctx_factory()
    flags = cl.command_queue_properties.PROFILING_ENABLE if profiled else 0
    queue = cl.CommandQueue(ctx, properties=flags)
    buffer = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=4096)
    event = cl.enqueue_fill_buffer(queue, buffer, np.uint32(42), 0, 4096)
    seconds = SumpyTimingFuture(queue, [event])()
    if profiled:
        assert seconds == pytest.approx((event.profile.end - event.profile.start)*1e-9)
    else:
        assert np.isnan(seconds)
    assert event.command_execution_status == cl.command_execution_status.COMPLETE


@pytest.mark.parametrize("profiled", [False, True])
def test_sumpy_timing_reports_marker_span(ctx_factory, profiled):
    from volumential.wranglers.timing import SumpyTimingFuture

    ctx = ctx_factory()
    flags = cl.command_queue_properties.PROFILING_ENABLE if profiled else 0
    queue = cl.CommandQueue(ctx, properties=flags)
    nbytes = 1 << 20
    buffer = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=nbytes)
    start = cl.enqueue_marker(queue)
    fills = [
        cl.enqueue_fill_buffer(queue, buffer, np.uint32(value), 0, nbytes)
        for value in range(3)
    ]
    end = cl.enqueue_marker(queue)
    seconds = SumpyTimingFuture(queue, [], markers=(start, end))()
    assert end.command_execution_status == cl.command_execution_status.COMPLETE
    if not profiled:
        assert np.isnan(seconds)
        return

    assert seconds == pytest.approx((end.profile.end - start.profile.start)*1e-9)
    # On an in-order queue the commands between the markers run inside the span.
    for fill in fills:
        assert start.profile.start <= fill.profile.start
        assert fill.profile.end <= end.profile.end
    assert seconds >= 1e-9*sum(fill.profile.end - fill.profile.start for fill in fills)


@pytest.mark.skipif(
    mg.provider != "meshgen_boxtree",
    reason="Adaptive mesh module is not available",
)
@pytest.mark.parametrize("profiled", [False, True])
def test_volume_fmm_far_field_stage_timing(ctx_factory, tmp_path, profiled):
    """Every far-field stage of the Sumpy wrangler reports its time.

    The tree is graded, so lists 3 and 4 are not empty and ``eval_multipoles``
    and ``form_locals`` do work. With profiling each stage gives a finite,
    non-negative span; the spans lie one after another on the queue, so they
    add up to no more than the wall time of the solve. Without profiling every
    stage reports NaN.
    """
    import time

    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import LaplaceKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDExpansionWrangler,
        FPNDTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    ctx = ctx_factory()
    flags = cl.command_queue_properties.PROFILING_ENABLE if profiled else 0
    queue = cl.CommandQueue(ctx, properties=flags)

    dim = 2
    q_order = 2
    lower, upper = -0.5, 0.5

    # 8 x 8 leaves, then one pass that refines every leaf closer than 0.1 to
    # a point; keeping the tree 2:1 balanced grades the transition.
    center = np.array([0.1, 0.07])
    mesh = mg.MeshGen2D(q_order, 4, lower, upper, queue=queue)
    half_sides = 0.5 * np.sqrt(mesh.get_cell_measures())
    gaps = np.maximum(
        np.abs(mesh.get_cell_centers() - center) - half_sides[:, None], 0
    )
    refine_flags = np.zeros(mesh.boxtree.nboxes, dtype=bool)
    refine_flags[mesh.boxtree.active_boxes.get()[np.hypot(*gaps.T) < 0.1]] = True
    mesh.boxtree.refine_and_coarsen(
        refine_flags=refine_flags,
        coarsen_flags=np.zeros_like(refine_flags),
    )
    assert len(np.unique(mesh._leaf_levels())) > 1

    nodes = np.ascontiguousarray(mesh.get_q_points().T)
    _, q_weights, tree, trav = mg.build_geometry_info(
        ctx,
        queue,
        dim,
        q_order,
        mesh,
        bbox=np.array([[lower, upper]] * dim),
    )

    def to_host(ary):
        return ary.get(queue) if isinstance(ary, cl.array.Array) else np.asarray(ary)

    assert sum(len(to_host(lev.lists)) for lev in trav.from_sep_smaller_by_level) > 0
    assert len(to_host(trav.from_sep_bigger_lists)) > 0

    knl = LaplaceKernel(dim)
    expn_factory = DefaultExpansionFactory()
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(expn_factory.get_multipole_expansion_class(knl), knl),
        partial(expn_factory.get_local_expansion_class(knl), knl),
        [knl],
        exclude_self=True,
    )
    wrangler = FPNDExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=trav,
        near_field_table=_get_laplace_2d_table(
            queue, tmp_path / "nft-laplace2d-timing.sqlite", q_order
        ),
        dtype=np.float64,
        fmm_level_to_order=lambda kernel, kernel_args, tree, lev: 4,
        quad_order=q_order,
        self_extra_kwargs={
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        },
    )

    source_vals = cl.array.to_device(
        queue, np.exp(-40.0 * np.sum((nodes - center[:, None]) ** 2, axis=0))
    )
    timing = {}
    wall_start = time.perf_counter()
    (pot,) = drive_volume_fmm(
        trav, wrangler, source_vals * q_weights, source_vals, timing_data=timing
    )
    wall = time.perf_counter() - wall_start
    assert np.all(np.isfinite(pot.get(queue)))

    far_stages = [
        "form_multipoles",
        "coarsen_multipoles",
        "multipole_to_local",
        "eval_multipoles",
        "form_locals",
        "refine_locals",
        "eval_locals",
    ]
    for stage in [*far_stages, "eval_direct"]:
        seconds = timing[stage]
        if profiled:
            assert np.isfinite(seconds), stage
            assert seconds >= 0, stage
        else:
            assert np.isnan(seconds), stage

    if profiled:
        assert sum(timing[stage] for stage in far_stages) <= wall
