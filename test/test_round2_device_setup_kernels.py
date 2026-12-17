# SPDX-License-Identifier: MIT
"""Regression tests for Round-2 device-resident setup and solve Loopty kernels."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import (
    ensure_contiguous_device,
    inverse_id_map,
    tree_order_self_map,
)
from volumential._runtime.tensor_ops import (
    _pack_int_to_inexact_schedule,
    expand_csr_row_ids,
    modulo_int,
    pack_int_to_inexact,
    permute_leaf_dofs,
)
from volumential.fmm.fmmlib import FMMLibBatchedStagesMixin
from volumential.fmm.list4 import build_list4_upsampled_sources
from volumential.mesh import interpolation as mesh_interp
from volumential.mesh.meshgen import (
    _compute_box_local_ids,
    _validate_table_box_particle_layout,
)
from volumential.source import VolumePotentialSource, _factor_leaf_permutation


def _make_queue() -> cl.CommandQueue:
    """Create a local fp64 OpenCL command queue for tests."""
    from volumential import create_fp64_context

    return cl.CommandQueue(create_fp64_context())


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32])
def test_inverse_id_map_device_no_host_copy(dtype, monkeypatch) -> None:
    """``inverse_id_map`` inverts device permutations without host download."""
    queue = _make_queue()
    rng = np.random.default_rng(20261217)
    n = 1024
    perm = rng.permutation(n).astype(dtype)
    expected = np.empty_like(perm)
    expected[perm] = np.arange(n, dtype=dtype)

    perm_dev = cla.to_device(queue, perm)
    orig_get = cla.Array.get

    def _reject_large_get(self, *args, **kwargs):
        if int(self.size) > 4:
            raise AssertionError(
                f"unexpected host download of shape {self.shape}"
            )
        return orig_get(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cla.Array, "get", _reject_large_get)
        inv_dev = inverse_id_map(queue, perm_dev)

    assert isinstance(inv_dev, cla.Array)
    assert inv_dev.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(inv_dev.get(queue), expected)

    # Host NumPy path still preserves NumPy kind.
    inv_host = inverse_id_map(queue, perm)
    assert isinstance(inv_host, np.ndarray)
    np.testing.assert_array_equal(inv_host, expected)


def test_tree_order_self_map_device_validation_no_host_copy(monkeypatch) -> None:
    """Device ``tree_order_self_map`` validates range on device."""
    queue = _make_queue()
    n = 2048
    tree = SimpleNamespace(ntargets=n, nsources=500)

    valid_host = np.arange(n, dtype=np.int32) % 500
    valid_host[::7] = -1
    valid_dev = cla.to_device(queue, valid_host)

    orig_get = cla.Array.get

    def _reject_full_get(self, *args, **kwargs):
        if int(self.size) >= n:
            raise AssertionError(
                f"unexpected full host download of size {self.size}"
            )
        return orig_get(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cla.Array, "get", _reject_full_get)
        res = tree_order_self_map(tree, valid_dev, queue)
        assert res is valid_dev

        bad_low = valid_host.copy()
        bad_low[1000] = -2
        with pytest.raises(ValueError, match="target_to_source"):
            tree_order_self_map(tree, cla.to_device(queue, bad_low), queue)

        bad_high = valid_host.copy()
        bad_high[1500] = 500
        with pytest.raises(ValueError, match="target_to_source"):
            tree_order_self_map(tree, cla.to_device(queue, bad_high), queue)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128, np.int32])
def test_ensure_contiguous_device_2d_fortran_on_device(
    dtype, monkeypatch
) -> None:
    """2D Fortran device arrays repack on device with zero host copy."""
    queue = _make_queue()
    host = np.arange(3 * 64, dtype=np.int32).reshape(3, 64).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        host = host + 1j * np.arange(3 * 64, dtype=np.float64).reshape(3, 64)
    arr_f = cla.to_device(queue, np.asfortranarray(host))
    assert arr_f.flags.f_contiguous and not arr_f.flags.c_contiguous

    def _reject_get(self, *args, **kwargs):
        raise AssertionError("ensure_contiguous_device copied 2D array to host")

    with monkeypatch.context() as patch:
        patch.setattr(cla.Array, "get", _reject_get)
        arr_c = ensure_contiguous_device(queue, arr_f)

    assert arr_c.flags.c_contiguous
    assert arr_c.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(arr_c.get(queue), host)


def test_pack_int_to_inexact_portable_schedule() -> None:
    """``pack_int_to_inexact`` supports CPU and GPU schedules."""
    assert _pack_int_to_inexact_schedule("cpu").buildable == (True, "")
    assert _pack_int_to_inexact_schedule("gpu", 64).buildable == (True, "")

    queue = _make_queue()
    raw = cla.to_device(queue, np.arange(20, dtype=np.int32))
    strided = raw[::2]
    packed = pack_int_to_inexact(queue, strided, np.float64)
    np.testing.assert_allclose(
        packed.get(queue), np.arange(0, 20, 2, dtype=np.float64)
    )


def test_compute_box_local_ids_and_validate_layout_on_device(
    monkeypatch,
) -> None:
    """``_compute_box_local_ids`` and layout validation stay on device."""
    queue = _make_queue()
    n_boxes = 512
    n_q = 16
    n_pts = n_boxes * n_q
    rng = np.random.default_rng(42)
    sorted_ids = rng.permutation(n_pts).astype(np.int32)
    counts = np.full(n_boxes, n_q, dtype=np.int32)
    active = np.arange(n_boxes, dtype=np.int32)

    sorted_ids_dev = cla.to_device(queue, sorted_ids)
    counts_dev = cla.to_device(queue, counts)
    active_dev = cla.to_device(queue, active)
    protected_ptrs = {
        int(sorted_ids_dev.base_data.int_ptr),
        int(counts_dev.base_data.int_ptr),
        int(active_dev.base_data.int_ptr),
    }

    tree = SimpleNamespace(
        sources_are_targets=True,
        ntargets=n_pts,
        sorted_target_ids=sorted_ids_dev,
        box_target_counts_nonchild=counts_dev,
    )
    orig_get = cla.Array.get

    def _reject_input_get(self, *args, **kwargs):
        ptr = int(self.base_data.int_ptr)
        if ptr in protected_ptrs or int(self.size) >= n_boxes:
            raise AssertionError(
                f"unexpected host download of size {self.size}"
            )
        return orig_get(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cla.Array, "get", _reject_input_get)
        local_ids = _compute_box_local_ids(queue, tree, n_q)
        _validate_table_box_particle_layout(
            queue, tree, active_dev, active_dev, n_q
        )

    np.testing.assert_array_equal(local_ids.get(queue), sorted_ids % n_q)

    # Also verify modulo_int handles int64 divisors >= 2**31 without narrowing.
    big_div = (1 << 32) + 7
    big_ids = np.array([0, 17, big_div + 5, 2 * big_div + 11], dtype=np.int64)
    rem_dev, _ = modulo_int(
        queue, cla.to_device(queue, big_ids), big_div, out_dtype=np.int64
    )
    np.testing.assert_array_equal(rem_dev.get(queue), big_ids % big_div)

    bad_counts = counts.copy()
    bad_counts[17] = 12
    bad_tree = SimpleNamespace(
        box_target_counts_nonchild=cla.to_device(queue, bad_counts)
    )
    with pytest.raises(
        ValueError, match="requires exactly 16 quadrature points"
    ):
        _validate_table_box_particle_layout(
            queue, bad_tree, active_dev, active_dev, n_q
        )


def test_factor_leaf_permutation_and_permute_leaf_dofs() -> None:
    """Factored leaf permutations cover pure-local, factored, and general."""
    queue = _make_queue()
    n_leaves, n_q = 8, 9
    local_perm = np.array([0, 3, 6, 1, 4, 7, 2, 5, 8], dtype=np.int32)

    # Case 1: Pure local permutation (identity leaf order).
    pure = (
        np.arange(n_leaves, dtype=np.int32)[:, None] * n_q + local_perm[None, :]
    ).ravel()
    lm, lp, ok = _factor_leaf_permutation(pure, n_leaves, n_q)
    assert ok and lm is None
    np.testing.assert_array_equal(lp, local_perm)

    # Case 2: Factored (leaf_map, local_perm).
    leaf_order = np.array([3, 1, 7, 0, 5, 2, 6, 4], dtype=np.int32)
    factored = (leaf_order[:, None] * n_q + local_perm[None, :]).ravel()
    lm2, lp2, ok2 = _factor_leaf_permutation(factored, n_leaves, n_q)
    assert ok2 and lm2 is not None
    np.testing.assert_array_equal(lm2, leaf_order)
    np.testing.assert_array_equal(lp2, local_perm)

    # Verify permute_leaf_dofs matches direct gather for both cases.
    src_h = np.arange(n_leaves * n_q, dtype=np.float64).reshape(n_leaves, n_q)
    src_d = cla.to_device(queue, src_h)
    out_pure, _ = permute_leaf_dofs(
        queue, src_d, cla.to_device(queue, local_perm)
    )
    np.testing.assert_array_equal(
        out_pure.get(queue).ravel(), src_h.ravel()[pure]
    )

    out_fac, _ = permute_leaf_dofs(
        queue,
        src_d,
        cla.to_device(queue, local_perm),
        leaf_map_dev=cla.to_device(queue, leaf_order),
    )
    np.testing.assert_array_equal(
        out_fac.get(queue).ravel(), src_h.ravel()[factored]
    )

    # Case 3: Non-factored permutation returns ok=False.
    general = factored.copy()
    general[0], general[1] = general[1], general[0]
    lm3, lp3, ok3 = _factor_leaf_permutation(general, n_leaves, n_q)
    assert not ok3 and lm3 is None and lp3 is None


def test_volume_potential_source_factored_perm_and_device_merge() -> None:
    """``VolumePotentialSource`` uses factored leaf perm and device merge."""
    from pytential.array_context import PyOpenCLArrayContext

    queue = _make_queue()
    actx = PyOpenCLArrayContext(queue)
    src = VolumePotentialSource.from_box(actx, q_order=3, nlevels=2, dim=2)
    assert src._d2b_factored and src._d2b_leaf_map_dev is None
    assert src._b2d_factored and src._b2d_leaf_map_dev is None
    assert src._dof_to_boxtree_dev is None and src._boxtree_to_dof_dev is None

    # Roundtrip boxtree_from_dof / dof_from_boxtree.
    nodes = actx.thaw(src.density_discr.nodes())
    field = nodes[0] + 2.5 * nodes[1]
    bt_vals = src.boxtree_from_dof(actx, field)
    dof_back = src.dof_from_boxtree(actx, bt_vals)
    np.testing.assert_allclose(
        actx.to_numpy(dof_back[0]), actx.to_numpy(field[0]), rtol=0, atol=0
    )

    # Copy preserves factored state without re-allocating full index buffers.
    src_copy = src.copy()
    assert src_copy._d2b_factored and src_copy._dof_to_boxtree_dev is None

    # Mixed in_box + out_box targets merge cleanly on device via scatter_boxes.
    from pytential.target import PointsTarget
    from sumpy.kernel import LaplaceKernel

    pts = np.array(
        [[0.0, 0.2, 2.0, -0.1, -2.5], [0.0, -0.2, 0.5, 0.15, 1.5]],
        dtype=np.float64,
    )
    tgt = PointsTarget(actx.from_numpy(pts))
    knl = LaplaceKernel(2)
    density_bt = cla.to_device(queue, np.ones(src.ndofs, dtype=np.float64))
    pot_bt = src._eval_volume_potentials_boxtree(
        actx, (knl,), (knl,), [density_bt], {}, np.dtype(np.float64)
    )[0]
    merged = src._eval_target_from_boxtree(
        actx, "mixed", tgt, knl, (knl,), pot_bt, [density_bt], {}
    )
    merged_h = actx.to_numpy(merged)
    assert merged_h.shape == (5,)
    assert np.all(np.isfinite(merged_h))

    # Verify mixed-target values match separate inside-only / outside-only runs.
    in_idx = [0, 1, 3]
    out_idx = [2, 4]
    in_only = actx.to_numpy(
        src._eval_target_from_boxtree(
            actx,
            "in_only",
            PointsTarget(
                actx.from_numpy(np.ascontiguousarray(pts[:, in_idx]))
            ),
            knl,
            (knl,),
            pot_bt,
            [density_bt],
            {},
        )
    )
    out_only = actx.to_numpy(
        src._eval_target_from_boxtree(
            actx,
            "out_only",
            PointsTarget(
                actx.from_numpy(np.ascontiguousarray(pts[:, out_idx]))
            ),
            knl,
            (knl,),
            pot_bt,
            [density_bt],
            {},
        )
    )
    np.testing.assert_allclose(merged_h[in_idx], in_only, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        merged_h[out_idx], out_only, rtol=1e-14, atol=1e-14
    )


def test_expand_csr_row_ids_and_device_mode_matching(monkeypatch) -> None:
    """CSR expansion, mode matching, and coverage check run on device."""
    queue = _make_queue()
    starts = cla.to_device(queue, np.array([0, 3, 3, 4, 7], dtype=np.int32))
    row_ids, _ = expand_csr_row_ids(queue, starts, 7)
    np.testing.assert_array_equal(
        row_ids.get(queue), np.array([0, 0, 0, 2, 3, 3, 3], dtype=np.int32)
    )

    # Device _ensure_interpolation_target_coverage: valid and invalid.
    mesh_interp._ensure_interpolation_target_coverage(
        cla.to_device(queue, np.array([1, 2, 3, 1], dtype=np.int32)), queue
    )
    with pytest.raises(
        ValueError, match=r"2 targets missed by interpolation lookup"
    ):
        mesh_interp._ensure_interpolation_target_coverage(
            cla.to_device(queue, np.array([1, 0, -1, 2], dtype=np.int32)),
            queue,
        )

    # Device _build_box_mode_to_source_ids on 2D shuffled sources with padded
    # box_centers (shape (2, 32) > n_boxes=3) — stays 100% on device.
    pts_1d = np.array([0.2, 0.8], dtype=np.float64)
    sx = np.array([0.4, 0.1, 0.4, 0.1, 0.6, 0.9, 0.6, 0.9], dtype=np.float64)
    sy = np.array([0.4, 0.4, 0.1, 0.1, 0.1, 0.1, 0.4, 0.4], dtype=np.float64)
    srcs = np.empty(2, dtype=object)
    srcs[0] = cla.to_device(queue, sx)
    srcs[1] = cla.to_device(queue, sy)
    padded_centers = np.zeros((2, 32), dtype=np.float64, order="F")
    padded_centers[:, :3] = np.array([[0.5, 0.25, 0.75], [0.5, 0.25, 0.25]])
    centers_dev = cla.to_device(queue, padded_centers)
    centers_ptr = int(centers_dev.base_data.int_ptr)
    tree = SimpleNamespace(
        dimensions=2,
        root_extent=1.0,
        box_target_starts=cla.to_device(
            queue, np.array([0, 0, 4], dtype=np.int32)
        ),
        box_target_counts_cumul=cla.to_device(
            queue, np.array([8, 4, 4], dtype=np.int32)
        ),
        box_levels=cla.to_device(queue, np.array([0, 1, 1], dtype=np.int32)),
        box_centers=centers_dev,
        sources=srcs,
    )
    trav = SimpleNamespace(
        target_boxes=cla.to_device(queue, np.array([1, 2], dtype=np.int32))
    )
    orig_get = cla.Array.get

    def _reject_centers_get(self, *args, **kwargs):
        if int(self.base_data.int_ptr) == centers_ptr:
            raise AssertionError("padded box_centers was copied to host")
        return orig_get(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cla.Array, "get", _reject_centers_get)
        m2s_dev = mesh_interp._build_box_mode_to_source_ids(
            tree, trav, 2, pts_1d, queue
        )
    m2s_host = mesh_interp._build_box_mode_to_source_ids_host(
        tree, trav, 2, pts_1d, queue
    )
    np.testing.assert_array_equal(m2s_dev.get(queue), m2s_host.get(queue))

    # Duplicate mode detection raises ValueError via diagnostic fallback.
    dup_srcs = np.empty(2, dtype=object)
    dup_srcs[0] = cla.to_device(
        queue, np.array([0.4, 0.4, 0.4, 0.1, 0.6, 0.9, 0.6, 0.9])
    )
    dup_srcs[1] = cla.to_device(
        queue, np.array([0.4, 0.4, 0.1, 0.1, 0.1, 0.1, 0.4, 0.4])
    )
    dup_tree = SimpleNamespace(**{**vars(tree), "sources": dup_srcs})
    with pytest.raises(ValueError, match="duplicate_mode_ids"):
        mesh_interp._build_box_mode_to_source_ids(
            dup_tree, trav, 2, pts_1d, queue
        )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_list4_upsample_device_caches_u1_and_matches_host(dim) -> None:
    """``upsample_device`` caches ``u1_dev`` and uses ``tensor_contract_nd``."""
    from sumpy.array_context import PyOpenCLArrayContext

    queue = _make_queue()
    actx = PyOpenCLArrayContext(queue)
    q_order = 3
    fine_q_order = 5
    nodes_1d, _ = np.polynomial.legendre.leggauss(q_order)
    grid = np.meshgrid(*([nodes_1d] * dim), indexing="ij")
    ref = np.stack([g.ravel() for g in grid], axis=0)
    n_q = q_order**dim

    centers = np.zeros((dim, 3), dtype=np.float64)
    centers[0, 1] = -0.25
    centers[0, 2] = 0.25
    levels = np.array([0, 1, 1], dtype=np.int32)
    sources = np.concatenate(
        [centers[:, 1:2] + 0.25 * ref, centers[:, 2:3] + 0.25 * ref], axis=1
    )
    upsampled, reason = build_list4_upsampled_sources(
        lists=np.array([1, 2], dtype=np.int32),
        sources=sources,
        box_centers=centers,
        box_levels=levels,
        root_extent=1.0,
        box_source_starts=np.array([0, 0, n_q], dtype=np.int32),
        box_source_counts_nonchild=np.array([0, n_q, n_q], dtype=np.int32),
        q_order=q_order,
        fine_q_order=fine_q_order,
    )
    assert reason is None and upsampled is not None

    rng = np.random.default_rng(100 + dim)
    weights_h = rng.normal(size=2 * n_q)
    weights_d = cla.to_device(queue, weights_h)
    gather_d = cla.to_device(queue, upsampled.gather)
    mat_d = cla.to_device(queue, upsampled.matrix)

    res1 = upsampled.upsample_device(actx, weights_d, gather_d, mat_d)
    u1_first = upsampled._u1_dev_cache[queue.context]
    res2 = upsampled.upsample_device(actx, weights_d, gather_d, mat_d)
    u1_second = upsampled._u1_dev_cache[queue.context]
    assert u1_first is u1_second
    np.testing.assert_allclose(
        res1.get(queue), upsampled.upsample(weights_h), atol=1e-13
    )
    np.testing.assert_allclose(res2.get(queue), res1.get(queue), rtol=0, atol=0)


def test_fmmlib_l2p_layout_cache_avoids_rescan() -> None:
    """Cached ``_l2p_level_layout_ok`` scans once per ``(lev, boxes_sig)``."""
    rng = np.random.default_rng(20261217)
    n_boxes, n_per = 6, 4
    pattern = rng.uniform(-0.2, 0.2, size=(2, n_per))
    centers = rng.uniform(-1.0, 1.0, size=(2, n_boxes))
    targets = np.concatenate(
        [centers[:, b][:, None] + pattern for b in range(n_boxes)], axis=1
    )
    starts = np.arange(n_boxes) * n_per
    scans = 0

    def _get_targets(pslice):
        nonlocal scans
        scans += 1
        return targets[:, pslice]

    checker = SimpleNamespace(
        tree=SimpleNamespace(root_extent=2.0, box_centers=centers),
        box_target_starts=lambda: starts,
        _get_targets=_get_targets,
        _L2P_OFFSET_RTOL=FMMLibBatchedStagesMixin._L2P_OFFSET_RTOL,
        _l2p_layout_cache={},
    )
    boxes = np.arange(n_boxes, dtype=np.int32)
    counts = np.full(n_boxes, n_per, dtype=np.int32)

    assert FMMLibBatchedStagesMixin._l2p_level_layout_ok(
        checker, lev=1, boxes=boxes.copy(), counts=counts, ref_offsets=pattern
    )
    assert scans == 1
    # Second call with identical box IDs hits cache without rescanning.
    assert FMMLibBatchedStagesMixin._l2p_level_layout_ok(
        checker, lev=1, boxes=boxes.copy(), counts=counts, ref_offsets=pattern
    )
    assert scans == 1
    # Different box subset misses cache and scans once.
    assert FMMLibBatchedStagesMixin._l2p_level_layout_ok(
        checker,
        lev=1,
        boxes=boxes[:-1],
        counts=counts[:-1],
        ref_offsets=pattern,
    )
    assert scans == 2
