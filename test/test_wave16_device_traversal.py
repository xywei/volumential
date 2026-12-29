# SPDX-License-Identifier: MIT
"""Comprehensive tests for Wave-16 4-stage fully device-resident FMM traversal.

Covers:
- Layer-0 strict decoupling and 0-REFUTED Loopty ISL / C / OpenCL gates across
  all 25 top-level ``@kernel`` definitions in ``device_traversal.py``.
- Stage 1: Device 64-bit Morton encode, 8-bit parallel radix sort + Blelloch
  exclusive scan, Karras (2012) binary radix tree (including duplicate Morton
  keys), and level-Morton quadtree/octree compaction with ``int64`` ranges.
- Stage 2: Top-down ``colleague[9]`` (2D) & ``colleague[27]`` (3D) table
  (``36 B/box`` / ``108 B/box``) with bit-exact List-1/2/3/4 parity against
  ``implicit_morton``, ``dual_tree``, and ``boxtree``.
- Stage 3: 32-lane cooperative fused dual-tree walk (bounded ``< 1 KiB`` stack)
  with ``< 1e-12`` accuracy vs exact direct summation on deeply unbalanced
  non-2:1 clustered 2D & 3D point clouds (``max_level_jump >= 4``).
- Stage 4: Unified hybrid ``"auto"`` dispatcher and Wave-15 OOC brick-local
  traversal entry points.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import Kernel as LooptyKernel, Schedule, decided_facts, emit_code

from volumential._runtime import device_traversal as dt
from volumential._runtime.device_traversal import (
    DeviceCooperativeDualTree,
    DeviceTreeBuilder,
    build_colleague_table,
    build_device_traversal_plan,
    build_device_tree,
    cooperative_dual_tree_eval,
    detect_device_primitives,
    device_exclusive_scan,
    device_radix_sort_pairs,
    extract_brick_local_traversal,
)
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    build_adaptive_tree_geometry,
    build_traversal_plan,
    build_uniform_tree_geometry,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEV_TRAV_DIR = _REPO_ROOT / "volumential" / "_runtime" / "device_traversal"


def _try_make_cl_queue() -> Any | None:
    """Return an OpenCL ``CommandQueue`` if an OpenCL platform is available."""
    try:
        import pyopencl as cl

        if not cl.get_platforms():
            return None
        ctx = cl.create_some_context(interactive=False)
        return cl.CommandQueue(ctx)
    except Exception:
        return None


def _pair_set(tboxes: np.ndarray, sboxes: np.ndarray) -> set[tuple[int, int]]:
    """Convert dense ``(tboxes, sboxes)`` arrays into a set of integer pairs."""
    return {
        (int(t), int(s))
        for t, s in zip(tboxes.tolist(), sboxes.tolist(), strict=True)
    }


def _make_plummer_like_cloud(
    n_pts: int, dim: int, seed: int = 42
) -> np.ndarray:
    """Generate a deeply clustered non-2:1 point cloud in ``(0, 1)^d``."""
    rng = np.random.default_rng(seed)
    n_core = (3 * n_pts) // 4
    n_bg = n_pts - n_core
    # Tight core next to the dyadic 0.5^d boundary + sparse uniform background
    # guarantees sharp non-2:1 level transitions with max_level_jump >= 4.
    core = 0.5005 + 0.0003 * rng.normal(size=(n_core, dim))
    bg = rng.uniform(0.05, 0.95, size=(n_bg, dim))
    pts = np.vstack([core, bg])
    return np.ascontiguousarray(np.clip(pts, 1e-4, 1.0 - 1e-4), dtype=np.float64)


def _exact_laplace_direct(
    pts: np.ndarray, charges: np.ndarray, dim: int
) -> np.ndarray:
    """Compute exact direct Laplace potential (excluding self-interaction)."""
    diff = pts[:, None, :] - pts[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    n = pts.shape[0]
    np.fill_diagonal(r2, 1.0)
    mask = ~np.eye(n, dtype=bool)
    if dim == 3:
        kmat = np.where(mask, 1.0 / np.sqrt(r2), 0.0)
    else:
        kmat = np.where(mask, (-0.25 / math.pi) * np.log(r2), 0.0)
    return kmat @ charges


# {{{ Architecture, Layer-0 Decoupling & Exhaustive Loopty ISL Gates


def test_device_traversal_module_strictly_layer0() -> None:
    """``device_traversal`` package has zero forbidden or upward Layer-0 imports."""
    py_files = sorted(_DEV_TRAV_DIR.glob("*.py"))
    assert py_files, f"No Python modules found under {_DEV_TRAV_DIR}"
    forbidden_roots = {
        "sumpy",
        "pytential",
        "boxtree",
        "dmk",
        "pde_conforming",
        "loopy",
    }
    violations: list[str] = []
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        rel = path.name
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden_roots:
                        violations.append(
                            f"{rel}:{node.lineno}: import {alias.name}"
                        )
                    if alias.name.startswith("volumential.") and not (
                        alias.name.startswith("volumential._runtime.")
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: upward {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in forbidden_roots:
                    violations.append(
                        f"{rel}:{node.lineno}: from {node.module} import ..."
                    )
                if node.module.startswith("volumential.") and not (
                    node.module.startswith("volumential._runtime.")
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: upward {node.module}"
                    )
                if node.module == "pyopencl.reduction":
                    violations.append(
                        f"{rel}:{node.lineno}: ReductionKernel import"
                    )
    assert not violations, "Layer-0 violations:\n" + "\n".join(violations)


def test_all_device_traversal_loopty_kernels_discharged() -> None:
    """Every ``@kernel`` in ``device_traversal.py`` discharges ISL & builds C/OCL."""
    # Exhaustively discover every top-level LooptyKernel in device_traversal.
    discovered = {
        name
        for name, obj in vars(dt).items()
        if isinstance(obj, LooptyKernel)
    }
    specs: list[tuple[str, Any, list[Schedule]]] = [
        (
            "device_morton_encode_2d_kernel",
            dt.device_morton_encode_2d_kernel,
            [
                Schedule(dt.device_morton_encode_2d_kernel, target="c").parallel(
                    dt.device_morton_encode_2d_kernel.i
                ),
                dt._morton_2d_ocl("cpu"),
                dt._morton_2d_ocl("gpu", 64),
            ],
        ),
        (
            "device_morton_encode_3d_kernel",
            dt.device_morton_encode_3d_kernel,
            [
                Schedule(dt.device_morton_encode_3d_kernel, target="c").parallel(
                    dt.device_morton_encode_3d_kernel.i
                ),
                dt._morton_3d_ocl("cpu"),
                dt._morton_3d_ocl("gpu", 64),
            ],
        ),
        (
            "radix_histogram_8bit_kernel",
            dt.radix_histogram_8bit_kernel.specialize(block_stride=1024),
            [
                Schedule(
                    dt.radix_histogram_8bit_kernel.specialize(block_stride=1024),
                    target="c",
                ).parallel(
                    dt.radix_histogram_8bit_kernel.specialize(block_stride=1024).b
                ),
                dt._radix_hist_ocl(1024, "cpu"),
                dt._radix_hist_ocl(256, "gpu", 64),
            ],
        ),
        (
            "blelloch_scan_blocks_i32_kernel",
            dt.blelloch_scan_blocks_i32_kernel.specialize(block_stride=256),
            [
                Schedule(
                    dt.blelloch_scan_blocks_i32_kernel.specialize(block_stride=256),
                    target="c",
                ).parallel(
                    dt.blelloch_scan_blocks_i32_kernel.specialize(
                        block_stride=256
                    ).b
                ),
                dt._scan_blocks_ocl(256, "cpu"),
                dt._scan_blocks_ocl(256, "gpu", 64),
            ],
        ),
        (
            "blelloch_add_offsets_i32_kernel",
            dt.blelloch_add_offsets_i32_kernel.specialize(block_stride=256),
            [
                Schedule(
                    dt.blelloch_add_offsets_i32_kernel.specialize(block_stride=256),
                    target="c",
                ).parallel(
                    dt.blelloch_add_offsets_i32_kernel.specialize(
                        block_stride=256
                    ).i
                ),
                dt._scan_add_ocl(256, "cpu"),
                dt._scan_add_ocl(256, "gpu", 64),
            ],
        ),
        (
            "radix_compute_pos_8bit_kernel",
            dt.radix_compute_pos_8bit_kernel.specialize(block_stride=1024),
            [
                Schedule(
                    dt.radix_compute_pos_8bit_kernel.specialize(block_stride=1024),
                    target="c",
                ).parallel(
                    dt.radix_compute_pos_8bit_kernel.specialize(
                        block_stride=1024
                    ).b
                ),
                dt._radix_pos_ocl(1024, "cpu"),
                dt._radix_pos_ocl(256, "gpu", 64),
            ],
        ),
        (
            "radix_apply_scatter_kernel",
            dt.radix_apply_scatter_kernel,
            [
                Schedule(dt.radix_apply_scatter_kernel, target="c").parallel(
                    dt.radix_apply_scatter_kernel.i
                ),
                dt._radix_scatter_ocl("cpu"),
                dt._radix_scatter_ocl("gpu", 64),
            ],
        ),
        (
            "karras_radix_tree_kernel",
            dt.karras_radix_tree_kernel,
            [
                Schedule(dt.karras_radix_tree_kernel, target="c").parallel(
                    dt.karras_radix_tree_kernel.i
                ),
                dt._karras_ocl("cpu"),
                dt._karras_ocl("gpu", 64),
            ],
        ),
        (
            "iota_i32_kernel",
            dt.iota_i32_kernel,
            [
                Schedule(dt.iota_i32_kernel, target="c").parallel(
                    dt.iota_i32_kernel.i
                ),
                dt._iota_ocl("cpu"),
                dt._iota_ocl("gpu", 64),
            ],
        ),
        (
            "karras_scatter_parents_side_kernel",
            dt.karras_scatter_parents_side_kernel,
            [
                Schedule(
                    dt.karras_scatter_parents_side_kernel, target="c"
                ).parallel(dt.karras_scatter_parents_side_kernel.i),
                dt._karras_parents_ocl("cpu"),
                dt._karras_parents_ocl("gpu", 64),
            ],
        ),
        (
            "karras_resolve_oct_rep_kernel",
            dt.karras_resolve_oct_rep_kernel,
            [
                Schedule(dt.karras_resolve_oct_rep_kernel, target="c").parallel(
                    dt.karras_resolve_oct_rep_kernel.i
                ),
                dt._karras_rep_ocl("cpu"),
                dt._karras_rep_ocl("gpu", 64),
            ],
        ),
        (
            "karras_count_octree_boxes_kernel",
            dt.karras_count_octree_boxes_kernel,
            [
                Schedule(
                    dt.karras_count_octree_boxes_kernel, target="c"
                ).parallel(dt.karras_count_octree_boxes_kernel.idx),
                dt._karras_count_ocl("cpu"),
                dt._karras_count_ocl("gpu", 64),
            ],
        ),
        (
            "karras_emit_octree_boxes_kernel",
            dt.karras_emit_octree_boxes_kernel,
            [
                Schedule(dt.karras_emit_octree_boxes_kernel, target="c").parallel(
                    dt.karras_emit_octree_boxes_kernel.idx
                ),
                dt._karras_emit_ocl("cpu"),
                dt._karras_emit_ocl("gpu", 64),
            ],
        ),
        (
            "octree_gather_and_geom_kernel",
            dt.octree_gather_and_geom_kernel,
            [
                Schedule(dt.octree_gather_and_geom_kernel, target="c").parallel(
                    dt.octree_gather_and_geom_kernel.b
                ),
                dt._octree_gather_ocl("cpu"),
                dt._octree_gather_ocl("gpu", 64),
            ],
        ),
        (
            "octree_link_parents_kernel",
            dt.octree_link_parents_kernel,
            [
                Schedule(dt.octree_link_parents_kernel, target="c").parallel(
                    dt.octree_link_parents_kernel.b
                ),
                dt._octree_link_ocl("cpu"),
                dt._octree_link_ocl("gpu", 64),
            ],
        ),
        (
            "scatter_children_unique_kernel",
            dt.scatter_children_unique_kernel,
            [
                Schedule(dt.scatter_children_unique_kernel, target="c").parallel(
                    dt.scatter_children_unique_kernel.i
                ),
                dt._scatter_ch_ocl("cpu"),
                dt._scatter_ch_ocl("gpu", 64),
            ],
        ),
        (
            "reorder_points_kernel",
            dt.reorder_points_kernel,
            [
                Schedule(dt.reorder_points_kernel, target="c").parallel(
                    dt.reorder_points_kernel.i
                ),
                dt._reorder_pts_ocl("cpu"),
                dt._reorder_pts_ocl("gpu", 64),
            ],
        ),
        (
            "colleague_build_level_kernel",
            dt.colleague_build_level_kernel,
            [
                Schedule(dt.colleague_build_level_kernel, target="c").parallel(
                    dt.colleague_build_level_kernel.i
                ),
                dt._colleague_level_ocl("cpu"),
                dt._colleague_level_ocl("gpu", 64),
            ],
        ),
        (
            "colleague_list1_case_kernel",
            dt.colleague_list1_case_kernel,
            [
                Schedule(dt.colleague_list1_case_kernel, target="c").parallel(
                    dt.colleague_list1_case_kernel.i
                ),
                dt._colleague_l1_case_ocl("cpu"),
                dt._colleague_l1_case_ocl("gpu", 64),
            ],
        ),
        (
            "colleague_list2_query_kernel",
            dt.colleague_list2_query_kernel,
            [
                Schedule(dt.colleague_list2_query_kernel, target="c").parallel(
                    dt.colleague_list2_query_kernel.qi
                ),
                dt._colleague_l2_ocl("cpu"),
                dt._colleague_l2_ocl("gpu", 64),
            ],
        ),
        (
            "coop_ballot_mac_step_kernel",
            dt.coop_ballot_mac_step_kernel,
            [
                Schedule(dt.coop_ballot_mac_step_kernel, target="c")
                .assume(
                    dt.nat_size_handle(dt.coop_ballot_mac_step_kernel, "lanes")
                    == 32
                )
                .assume(
                    dt.nat_size_handle(
                        dt.coop_ballot_mac_step_kernel, "n_batch_d"
                    )
                    == 32
                )
                .contract(
                    dt.coop_ballot_mac_step_kernel.cand_p,
                    lambda g, lane: 0,
                    memory="private",
                )
                .contract(
                    dt.coop_ballot_mac_step_kernel.cand,
                    lambda g, lane: lane,
                    memory="private",
                )
                .contract(
                    dt.coop_ballot_mac_step_kernel.cls,
                    lambda g, lane: lane,
                    memory="private",
                )
                .contract(
                    dt.coop_ballot_mac_step_kernel.far_off,
                    lambda g, lane: lane,
                    memory="private",
                )
                .contract(
                    dt.coop_ballot_mac_step_kernel.p2p_off,
                    lambda g, lane: lane,
                    memory="private",
                )
                .contract(
                    dt.coop_ballot_mac_step_kernel.push_off,
                    lambda g, lane: lane,
                    memory="private",
                )
                .parallel(dt.coop_ballot_mac_step_kernel.g),
                dt._coop_ballot_step_ocl("cpu"),
                dt._coop_ballot_step_ocl("gpu"),
            ],
        ),
        (
            "fused_p2p_laplace_3d_kernel",
            dt.fused_p2p_laplace_3d_kernel,
            [
                Schedule(dt.fused_p2p_laplace_3d_kernel, target="c").parallel(
                    dt.fused_p2p_laplace_3d_kernel.qi
                ),
                dt._fused_p2p_3d_ocl("cpu"),
                dt._fused_p2p_3d_ocl("gpu", 64),
            ],
        ),
        (
            "fused_p2p_laplace_2d_kernel",
            dt.fused_p2p_laplace_2d_kernel,
            [
                Schedule(dt.fused_p2p_laplace_2d_kernel, target="c").parallel(
                    dt.fused_p2p_laplace_2d_kernel.qi
                ),
                dt._fused_p2p_2d_ocl("cpu"),
                dt._fused_p2p_2d_ocl("gpu", 64),
            ],
        ),
        (
            "fused_m2p_laplace_3d_kernel",
            dt.fused_m2p_laplace_3d_kernel,
            [
                Schedule(dt.fused_m2p_laplace_3d_kernel, target="c").parallel(
                    dt.fused_m2p_laplace_3d_kernel.qi
                ),
                dt._fused_m2p_3d_ocl("cpu"),
                dt._fused_m2p_3d_ocl("gpu", 64),
            ],
        ),
        (
            "fused_m2p_laplace_2d_kernel",
            dt.fused_m2p_laplace_2d_kernel,
            [
                Schedule(dt.fused_m2p_laplace_2d_kernel, target="c").parallel(
                    dt.fused_m2p_laplace_2d_kernel.qi
                ),
                dt._fused_m2p_2d_ocl("cpu"),
                dt._fused_m2p_2d_ocl("gpu", 64),
            ],
        ),
    ]
    checked = {name for name, _, _ in specs}
    assert checked == discovered, (
        f"Unchecked kernels: {discovered - checked}; extra: {checked - discovered}"
    )

    for base_name, kern, scheds in specs:
        term_facts = decided_facts(kern.term)
        assert term_facts, f"no facts for {base_name}"
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, f"{base_name}: {fact}"
        for sched in scheds:
            assert sched.buildable == (True, ""), (base_name, sched.buildable)
            for sfact in sched.facts():
                assert sfact.status is not Status.REFUTED, f"{base_name}: {sfact}"

    # Verify the GPU cooperative schedule emits __local ballot arrays & barriers.
    ocl_coop = emit_code(dt._coop_ballot_step_ocl("gpu"))
    assert "__local int cand_window[32];" in ocl_coop
    assert "barrier(CLK_LOCAL_MEM_FENCE)" in ocl_coop


def test_detect_device_primitives() -> None:
    """Primitive detector returns boolean availability map."""
    info = detect_device_primitives()
    assert set(info) == {
        "loopty_clz64",
        "loopty_exclusive_scan",
        "loopty_subgroup_ballot",
        "native_c_available",
    }
    assert all(isinstance(v, bool) for v in info.values())


# }}}


# {{{ Stage 1: Device Scan, Radix Sort, Karras Radix Tree & Quadtree/Octree Build


@pytest.mark.parametrize("n", [0, 1, 7, 255, 256, 257, 1025, 4099])
def test_device_exclusive_scan_parity(n: int) -> None:
    """Device Blelloch exclusive scan matches NumPy across block boundaries."""
    rng = np.random.default_rng(1000 + n)
    vals = rng.integers(0, 17, size=n, dtype=np.int32)
    ref_off, ref_tot = device_exclusive_scan(vals, backend="numpy")
    c_off, c_tot = device_exclusive_scan(vals, backend="auto")
    np.testing.assert_array_equal(c_off, ref_off)
    assert c_tot == ref_tot

    queue = _try_make_cl_queue()
    if queue is not None:
        cl_off, cl_tot = device_exclusive_scan(
            vals, backend="opencl", queue=queue
        )
        np.testing.assert_array_equal(cl_off, ref_off)
        assert cl_tot == ref_tot


@pytest.mark.parametrize("n", [0, 1, 13, 1024, 3500])
def test_device_radix_sort_pairs_stable_parity(n: int) -> None:
    """Multi-pass 8-bit device radix sort matches stable NumPy sort (with dupes)."""
    rng = np.random.default_rng(2000 + n)
    # Include both high 60-bit values and intentional duplicate keys.
    keys = rng.integers(0, 1 << 58, size=n, dtype=np.int64)
    if n >= 10:
        keys[:5] = keys[5]
    vals = np.arange(n, dtype=np.int32)

    ref_k, ref_v = device_radix_sort_pairs(keys, vals, n_bits=60, backend="numpy")
    c_k, c_v = device_radix_sort_pairs(keys, vals, n_bits=60, backend="auto")
    np.testing.assert_array_equal(c_k, ref_k)
    np.testing.assert_array_equal(c_v, ref_v)

    queue = _try_make_cl_queue()
    if queue is not None:
        cl_k, cl_v = device_radix_sort_pairs(
            keys, vals, n_bits=60, backend="opencl", queue=queue
        )
        np.testing.assert_array_equal(cl_k, ref_k)
        np.testing.assert_array_equal(cl_v, ref_v)


@pytest.mark.parametrize("dim", [2, 3])
def test_stage1_device_tree_build_clustered_and_duplicates(dim: int) -> None:
    """Stage-1 Karras + octree compaction matches NumPy & handles duplicates."""
    pts_cl = _make_plummer_like_cloud(480, dim, seed=77 + dim)
    # Inject 24 exact duplicate points (exceeding max_particles_per_leaf=8!).
    dup_a = np.full((14, dim), 0.375, dtype=np.float64)
    dup_b = np.full((10, dim), 0.625, dtype=np.float64)
    pts = np.ascontiguousarray(np.vstack([pts_cl, dup_a, dup_b]))

    t_np = build_device_tree(
        pts, dim=dim, max_particles_per_leaf=8, backend="numpy", keep_karras=True
    )
    t_c = DeviceTreeBuilder(backend="auto").build(
        pts, dim=dim, max_particles_per_leaf=8, keep_karras=True
    )

    trees = [t_c]
    queue = _try_make_cl_queue()
    if queue is not None:
        trees.append(
            build_device_tree(
                pts,
                dim=dim,
                max_particles_per_leaf=8,
                backend="opencl",
                queue=queue,
                keep_karras=True,
            )
        )

    for tree in trees:
        assert tree.box_starts.dtype == np.int64
        assert tree.box_ends.dtype == np.int64
        assert tree.n_boxes == t_np.n_boxes
        assert tree.n_leaves == t_np.n_leaves
        assert tree.n_levels == t_np.n_levels
        np.testing.assert_array_equal(tree.sorted_morton, t_np.sorted_morton)
        np.testing.assert_array_equal(tree.particle_perm, t_np.particle_perm)
        np.testing.assert_array_equal(tree.levels, t_np.levels)
        np.testing.assert_array_equal(tree.box_starts, t_np.box_starts)
        np.testing.assert_array_equal(tree.box_ends, t_np.box_ends)
        np.testing.assert_array_equal(tree.parents, t_np.parents)
        np.testing.assert_array_equal(tree.children, t_np.children)
        np.testing.assert_array_equal(tree.coords, t_np.coords)
        np.testing.assert_allclose(
            tree.centers, t_np.centers, rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            tree.sorted_points, pts[tree.particle_perm], rtol=0.0, atol=0.0
        )
        # Verify disjoint full partition of [0, N) across all leaves.
        leaf_lens = (
            tree.box_ends[tree.leaf_box_ids] - tree.box_starts[tree.leaf_box_ids]
        )
        assert int(leaf_lens.sum()) == pts.shape[0]
        assert np.all(leaf_lens > 0)
        # Verify root-to-leaf NativeTreeGeometry round-trip.
        geom = tree.to_native_tree_geometry()
        assert geom.n_boxes == tree.n_boxes
        assert geom.n_leaves == tree.n_leaves


def test_stage1_single_box_edge_case() -> None:
    """When ``N <= max_particles_per_leaf``, Stage 1 returns a valid 1-box root."""
    pts = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float64)
    tree = build_device_tree(pts, dim=3, max_particles_per_leaf=8)
    assert tree.n_boxes == 1
    assert tree.n_leaves == 1
    assert tree.box_starts.dtype == np.int64
    assert int(tree.box_starts[0]) == 0 and int(tree.box_ends[0]) == 2


# }}}


# {{{ Stage 2: Direct Colleague[9] (2D) & Colleague[27] (3D) Bit-Exact Parity


@pytest.mark.parametrize(
    ("dim", "tree_kind"),
    [
        (2, "uniform"),
        (3, "uniform"),
        (2, "balanced_adaptive"),
        (3, "balanced_adaptive"),
    ],
)
def test_stage2_colleague_table_bit_exact_vs_morton_and_dual_tree(
    dim: int, tree_kind: str
) -> None:
    """``colleague[3^d]`` matches ``implicit_morton`` and ``dual_tree`` exactly."""
    if tree_kind == "uniform":
        geom = build_uniform_tree_geometry(dim, 4 if dim == 2 else 3)
    else:
        geom = build_adaptive_tree_geometry(
            dim, max_level=5 if dim == 2 else 4, balanced=True
        )

    plan_morton = build_traversal_plan(geom, mode="implicit_morton")
    plan_dtt = build_traversal_plan(geom, mode="dual_tree")
    ref_l1 = _pair_set(*plan_morton.query_list1_pairs())
    ref_l2 = _pair_set(*plan_morton.query_list2_pairs())
    ref_l3 = _pair_set(*plan_morton.query_list3_pairs())
    ref_l4 = _pair_set(*plan_morton.query_list4_pairs())
    assert ref_l1 == _pair_set(*plan_dtt.query_list1_pairs())

    backends: list[tuple[Any, Any]] = [("numpy", None), ("auto", None)]
    queue = _try_make_cl_queue()
    if queue is not None:
        backends.append(("opencl", queue))

    expected_bpb = 36.0 if dim == 2 else 108.0
    col_ref = build_colleague_table(geom, backend="numpy")
    for backend, q in backends:
        col = build_colleague_table(geom, backend=backend, queue=q)
        assert col.bytes_per_box == pytest.approx(expected_bpb)
        np.testing.assert_array_equal(col.colleagues, col_ref.colleagues)
        assert _pair_set(*col.query_list1_pairs()) == ref_l1
        assert _pair_set(*col.query_list2_pairs()) == ref_l2
        assert _pair_set(*col.query_list3_pairs()) == ref_l3
        assert _pair_set(*col.query_list4_pairs()) == ref_l4

        # Verify disjoint union of per-case List-1 queries.
        seen: set[tuple[int, int]] = set()
        for cp in col.iter_list1_cases(skip_empty=True):
            cset = _pair_set(cp.target_boxes, cp.source_boxes)
            assert len(cset) == cp.n_pairs
            assert seen.isdisjoint(cset)
            seen |= cset
        assert seen == ref_l1


@pytest.mark.parametrize("dim", [2, 3])
def test_stage2_colleague_bit_exact_against_boxtree(dim: int) -> None:
    """Verify ``colleague[3^d]`` is 100% set-identical to ``boxtree``."""
    queue = _try_make_cl_queue()
    if queue is None:
        pytest.skip("No OpenCL platform available for boxtree comparison")
    boxtree = pytest.importorskip("boxtree")
    from boxtree.array_context import PyOpenCLArrayContext
    from boxtree.traversal import FMMTraversalBuilder
    from pytools.obj_array import new_1d

    actx = PyOpenCLArrayContext(queue)
    rng = np.random.default_rng(500 + dim)
    pts = np.vstack([0.04 + 0.03 * rng.random((150, dim)), rng.random((50, dim))])
    pts_dev = new_1d([actx.from_numpy(pts[:, d].copy()) for d in range(dim)])

    tb = boxtree.TreeBuilder(actx)
    tbuilder = FMMTraversalBuilder(actx, well_sep_is_n_away=1)
    tree_dev, _ = tb(
        actx,
        pts_dev,
        max_particles_in_box=4,
        stick_out_factor=0.0,
        kind="adaptive-level-restricted",
    )
    trav_dev, _ = tbuilder(actx, tree_dev)
    tree = actx.to_numpy(tree_dev)
    trav = actx.to_numpy(trav_dev)

    l1_starts = trav.neighbor_source_boxes_starts
    bt_l1 = {
        (int(tbox), int(sbox))
        for it, tbox in enumerate(trav.target_boxes)
        for sbox in trav.neighbor_source_boxes_lists[
            l1_starts[it] : l1_starts[it + 1]
        ]
    }
    bt_l2 = {
        (int(tbox), int(sbox))
        for it, tbox in enumerate(trav.target_or_target_parent_boxes)
        for sbox in trav.from_sep_siblings_lists[
            trav.from_sep_siblings_starts[it] : trav.from_sep_siblings_starts[it + 1]
        ]
    }
    bt_l3 = {
        (int(tbox), int(sbox))
        for lev, sm in enumerate(trav.from_sep_smaller_by_level)
        for it, tbox in enumerate(
            trav.target_boxes_sep_smaller_by_source_level[lev]
        )
        for sbox in sm.lists[sm.starts[it] : sm.starts[it + 1]]
    }
    bt_l4 = {
        (int(tbox), int(sbox))
        for it, tbox in enumerate(trav.target_or_target_parent_boxes)
        for sbox in trav.from_sep_bigger_lists[
            trav.from_sep_bigger_starts[it] : trav.from_sep_bigger_starts[it + 1]
        ]
    }

    geom = NativeTreeGeometry.from_boxtree(tree)
    col = build_colleague_table(geom, backend="opencl", queue=queue)
    assert _pair_set(*col.query_list1_pairs()) == bt_l1
    assert _pair_set(*col.query_list2_pairs()) == bt_l2
    assert _pair_set(*col.query_list3_pairs()) == bt_l3
    assert _pair_set(*col.query_list4_pairs()) == bt_l4


# }}}


# {{{ Stage 3: 32-Lane Cooperative Fused Dual-Tree Walk (< 1e-12 Accuracy)


@pytest.mark.parametrize("dim", [2, 3])
def test_stage3_cooperative_dual_tree_accuracy_deeply_unbalanced(dim: int) -> None:
    """Stage-3 cooperative walk achieves ``< 1e-12`` on ``max_level_jump >= 4``."""
    pts = _make_plummer_like_cloud(520, dim, seed=900 + dim)
    rng = np.random.default_rng(950 + dim)
    charges = rng.normal(size=pts.shape[0])

    tree = build_device_tree(pts, dim=dim, max_particles_per_leaf=8, backend="auto")
    plan_check = build_traversal_plan(tree.to_native_tree_geometry(), mode="auto")
    assert not plan_check.memory_report.is_2to1_balanced
    assert plan_check.memory_report.max_level_jump >= 4, (
        f"Expected deeply unbalanced cloud with max_level_jump >= 4, "
        f"got {plan_check.memory_report.max_level_jump}"
    )

    pot_exact = _exact_laplace_direct(pts, charges, dim)
    res_c = cooperative_dual_tree_eval(pts, charges, tree=tree, backend="auto")
    res_np = cooperative_dual_tree_eval(pts, charges, tree=tree, backend="numpy")

    rel_c = float(
        np.linalg.norm(res_c.potentials - pot_exact) / np.linalg.norm(pot_exact)
    )
    rel_np = float(
        np.linalg.norm(res_np.potentials - pot_exact) / np.linalg.norm(pot_exact)
    )
    rel_diff = float(
        np.linalg.norm(res_c.potentials - res_np.potentials)
        / np.linalg.norm(pot_exact)
    )
    assert rel_c < 1e-12, f"dim={dim} Native-C rel_l2={rel_c:.3e}"
    assert rel_np < 1e-12, f"dim={dim} NumPy rel_l2={rel_np:.3e}"
    assert rel_diff < 1e-13, f"dim={dim} C vs NumPy diff={rel_diff:.3e}"
    assert res_c.stack_bytes_per_group < 1024
    assert res_c.peak_stack_depth <= 7 * tree.n_levels + 1

    queue = _try_make_cl_queue()
    if queue is not None:
        res_cl = cooperative_dual_tree_eval(
            pts, charges, tree=tree, backend="opencl", queue=queue
        )
        rel_cl = float(
            np.linalg.norm(res_cl.potentials - pot_exact)
            / np.linalg.norm(pot_exact)
        )
        assert rel_cl < 1e-12, f"dim={dim} OpenCL rel_l2={rel_cl:.3e}"


# }}}


# {{{ Stage 4: Unified Hybrid Dispatcher & Wave-15 OOC Brick-Local Entry Points


def test_stage4_hybrid_auto_dispatcher_and_modes() -> None:
    """Stage-4 ``auto`` routes balanced -> ``colleague`` & unbalanced -> ``coop``."""
    # 1. Uniform & 2:1 balanced adaptive -> Stage 2 colleague[27]
    u3 = build_uniform_tree_geometry(3, 3)
    p_u = build_device_traversal_plan(u3, traversal_mode="auto")
    assert p_u.resolved_mode == "colleague"
    assert p_u.colleague_table is not None
    assert p_u.colleague_table.bytes_per_box == pytest.approx(108.0)

    bal3 = build_adaptive_tree_geometry(3, max_level=4, balanced=True)
    p_bal = build_device_traversal_plan(bal3, traversal_mode="auto")
    assert p_bal.resolved_mode == "colleague"
    p_bal_ref = build_traversal_plan(bal3, mode="implicit_morton")
    assert _pair_set(*p_bal.query_list1_pairs()) == _pair_set(
        *p_bal_ref.query_list1_pairs()
    )
    assert _pair_set(*p_bal.query_list2_pairs()) == _pair_set(
        *p_bal_ref.query_list2_pairs()
    )

    # 2. Deeply unbalanced non-2:1 clustered cloud -> Stage 1 Karras + Stage 3 coop
    pts = _make_plummer_like_cloud(400, 3, seed=314)
    rng = np.random.default_rng(271)
    charges = rng.normal(size=pts.shape[0])
    p_unbal = build_device_traversal_plan(
        pts, dim=3, max_particles_per_leaf=8, traversal_mode="auto"
    )
    assert p_unbal.resolved_mode == "cooperative_dual_tree"
    assert not p_unbal.memory_report.is_2to1_balanced
    assert p_unbal.memory_report.max_level_jump >= 2
    assert p_unbal.cooperative_evaluator is not None
    res = p_unbal.evaluate_cooperative(charges)
    pot_exact = _exact_laplace_direct(pts, charges, 3)
    rel = float(
        np.linalg.norm(res.potentials - pot_exact) / np.linalg.norm(pot_exact)
    )
    assert rel < 1e-12

    # Explicit colleague mode rejects unbalanced trees cleanly.
    with pytest.raises(ValueError, match="2:1-balanced"):
        build_traversal_plan(p_unbal.geometry, mode="colleague")

    # Explicit cooperative_dual_tree matches dual_tree interaction sets.
    p_dtt = build_traversal_plan(p_unbal.geometry, mode="dual_tree")
    assert _pair_set(*p_unbal.query_list1_pairs()) == _pair_set(
        *p_dtt.query_list1_pairs()
    )
    assert _pair_set(*p_unbal.query_list2_pairs()) == _pair_set(
        *p_dtt.query_list2_pairs()
    )
    assert _pair_set(*p_unbal.query_list3_pairs()) == _pair_set(
        *p_dtt.query_list3_pairs()
    )
    assert _pair_set(*p_unbal.query_list4_pairs()) == _pair_set(
        *p_dtt.query_list4_pairs()
    )


def test_stage4_brick_local_ooc_entry_points() -> None:
    """Brick-local extraction matches whole-tree Stage-2 & Stage-3 results."""
    # Stage 2 brick-local parity
    geom = build_adaptive_tree_geometry(3, max_level=4, balanced=True)
    plan = build_device_traversal_plan(geom, traversal_mode="colleague")
    full_l1 = _pair_set(*plan.query_list1_pairs())
    full_l2 = _pair_set(*plan.query_list2_pairs())

    n = geom.n_boxes
    morton_ord = plan.morton_table.morton_order
    cuts = [0, n // 3, (2 * n) // 3, n]
    brick_l1: set[tuple[int, int]] = set()
    brick_l2: set[tuple[int, int]] = set()
    for b_idx in range(3):
        brick_boxes = morton_ord[cuts[b_idx] : cuts[b_idx + 1]]
        bl = extract_brick_local_traversal(plan, brick_boxes, brick_index=b_idx)
        assert bl.resolved_mode == "colleague"
        owned_set = set(bl.owned_boxes.tolist())
        assert owned_set.isdisjoint(set(bl.list1_halo_boxes.tolist()))
        assert owned_set.isdisjoint(set(bl.list2_halo_boxes.tolist()))
        l1_t, l1_s = bl.query_list1_pairs()
        l2_t, l2_s = bl.query_list2_pairs()
        brick_l1 |= _pair_set(l1_t, l1_s)
        brick_l2 |= _pair_set(l2_t, l2_s)
    assert brick_l1 == full_l1
    assert brick_l2 == full_l2

    # Stage 3 brick-local cooperative evaluation union parity
    pts = _make_plummer_like_cloud(320, 3, seed=606)
    rng = np.random.default_rng(707)
    charges = rng.normal(size=pts.shape[0])
    p_coop = build_device_traversal_plan(
        pts, dim=3, max_particles_per_leaf=8, traversal_mode="auto"
    )
    assert p_coop.resolved_mode == "cooperative_dual_tree"
    pot_full = p_coop.evaluate_cooperative(charges).potentials

    all_b = np.arange(p_coop.geometry.n_boxes, dtype=np.int32)
    mid = all_b.size // 2
    b0 = extract_brick_local_traversal(p_coop, all_b[:mid], brick_index=0)
    b1 = extract_brick_local_traversal(p_coop, all_b[mid:], brick_index=1)
    pot_bricks = (
        b0.evaluate_cooperative(charges).potentials
        + b1.evaluate_cooperative(charges).potentials
    )
    np.testing.assert_allclose(pot_bricks, pot_full, rtol=1e-14, atol=1e-14)


def test_wave16_review_hardening_guards() -> None:
    """Verify child-slot canonicalization, origin bounds, and wave/budget guards."""
    # 1. Reversed child-slot ordering (as in boxtree) stays bit-exact in Stage 2.
    geom = build_adaptive_tree_geometry(3, max_level=4, balanced=True)
    geom.ensure_hierarchy()
    assert geom.child_box_ids is not None
    reversed_geom = NativeTreeGeometry(
        dim=geom.dim,
        box_centers=geom.box_centers,
        box_levels=geom.box_levels,
        level_start_box_nrs=geom.level_start_box_nrs,
        root_origin=geom.root_origin,
        root_extent=geom.root_extent,
        leaf_box_ids=geom.leaf_box_ids,
        child_box_ids=np.ascontiguousarray(geom.child_box_ids[::-1, :]),
        parent_box_ids=geom.parent_box_ids,
    )
    col_ref = build_colleague_table(geom, backend="auto")
    col_rev = build_colleague_table(reversed_geom, backend="auto")
    np.testing.assert_array_equal(col_rev.colleagues, col_ref.colleagues)
    assert _pair_set(*col_rev.query_list1_pairs()) == _pair_set(
        *col_ref.query_list1_pairs()
    )
    assert _pair_set(*col_rev.query_list2_pairs()) == _pair_set(
        *col_ref.query_list2_pairs()
    )

    # 2. Negative keys rejected consistently across all backends.
    with pytest.raises(ValueError, match="non-negative"):
        device_radix_sort_pairs(
            np.array([-5, 2, 1], dtype=np.int64),
            np.array([0, 1, 2], dtype=np.int32),
            backend="numpy",
        )

    # 3. Supplied origin derives enclosing extent covering all points.
    pts_off = np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float64)
    tree_off = build_device_tree(
        pts_off, dim=2, max_particles_per_leaf=1, origin=[0.0, 0.0], backend="auto"
    )
    assert tree_off.root_extent > 2.0
    assert np.all(
        tree_off.sorted_points <= tree_off.root_origin + tree_off.root_extent
    )

    # 4. Incomplete cooperative walk raises when max_waves expires early.
    pts_grid = _make_plummer_like_cloud(96, 3, seed=42)
    charges_grid = np.ones(pts_grid.shape[0], dtype=np.float64)
    t_grid = build_device_tree(
        pts_grid, dim=3, max_particles_per_leaf=4, backend="auto"
    )
    for be in ("auto", "numpy"):
        ev = DeviceCooperativeDualTree(t_grid, theta=1e-12, backend=be)
        with pytest.raises(RuntimeError, match="max_waves=1"):
            ev.evaluate(charges_grid, max_waves=1)
        # Full evaluation with tight theta=1e-12 completes without dropping work.
        res_full = ev.evaluate(charges_grid)
        pot_dir = _exact_laplace_direct(pts_grid, charges_grid, 3)
        np.testing.assert_allclose(
            res_full.potentials, pot_dir, rtol=1e-12, atol=1e-12
        )

    # 5. Direct planner validates device_tree identity & honest auto selection.
    geom_unbal = build_adaptive_tree_geometry(3, max_level=4, balanced=False)
    p_geom_only = build_traversal_plan(
        geom_unbal, mode="auto", prefer_device_traversal=True
    )
    assert p_geom_only.resolved_mode == "dual_tree"

    p_tight_vram = build_traversal_plan(
        geom, mode="auto", prefer_device_traversal=True, max_vram_bytes=16
    )
    assert p_tight_vram.resolved_mode == "implicit_morton"

    with pytest.raises(ValueError, match="does not match geom"):
        build_traversal_plan(geom, mode="colleague", device_tree=t_grid)


# }}}
