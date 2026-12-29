# SPDX-License-Identifier: MIT
"""Tests for decoupled, multi-mode native FMM tree traversal."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from loopty import IslOracle, decided_facts

import pyopencl as cl

from volumential._runtime import traversal as tr
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    build_adaptive_tree_geometry,
    build_morton_hash_table,
    build_traversal_plan,
    build_uniform_tree_geometry,
    extract_subtree_halos,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAVERSAL_DIR = _REPO_ROOT / "volumential" / "_runtime" / "traversal"


@lru_cache(maxsize=1)
def _make_cl_queue() -> cl.CommandQueue:
    """Create or reuse a non-interactive PyOpenCL command queue."""
    ctx = cl.create_some_context(interactive=False)
    return cl.CommandQueue(ctx)


def _pair_set(tboxes: np.ndarray, sboxes: np.ndarray) -> set[tuple[int, int]]:
    """Convert dense ``(tboxes, sboxes)`` arrays into a set of integer pairs."""
    return {
        (int(t), int(s))
        for t, s in zip(tboxes.tolist(), sboxes.tolist(), strict=True)
    }


def _assert_no_duplicates(tboxes: np.ndarray, sboxes: np.ndarray) -> None:
    """Assert that ``(tboxes, sboxes)`` contains no duplicate pairs."""
    assert len(_pair_set(tboxes, sboxes)) == int(tboxes.shape[0])


# {{{ Architecture & Loopty obligation verification


def test_traversal_module_is_strictly_decoupled() -> None:
    """``traversal`` package has zero forbidden or upward Layer-0 imports."""
    py_files = sorted(_TRAVERSAL_DIR.glob("*.py"))
    assert py_files, f"No Python modules found under {_TRAVERSAL_DIR}"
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
    assert not violations, "Decoupling violations:\n" + "\n".join(violations)


def test_all_traversal_loopty_kernels_discharged() -> None:
    """Every Loopty ``@kernel`` and CPU/GPU schedule discharges with 0 REFUTED."""
    oracle = IslOracle()
    kernel_specs = [
        (
            tr.morton_encode_2d_kernel,
            [
                tr._morton_encode_2d_schedule("cpu"),
                tr._morton_encode_2d_schedule("gpu", 64),
            ],
        ),
        (
            tr.morton_encode_3d_kernel,
            [
                tr._morton_encode_3d_schedule("cpu"),
                tr._morton_encode_3d_schedule("gpu", 64),
            ],
        ),
        (
            tr.morton_hash_slot_kernel,
            [
                tr._morton_hash_slot_schedule("cpu"),
                tr._morton_hash_slot_schedule("gpu", 64),
            ],
        ),
        (
            tr.morton_hash_lookup_kernel.specialize(cap=64, leaf_only=False),
            [
                tr._morton_hash_lookup_schedule("cpu").specialize(
                    cap=64, leaf_only=False
                ),
                tr._morton_hash_lookup_schedule("gpu", 64).specialize(
                    cap=64, leaf_only=False
                ),
            ],
        ),
        (
            tr.morton_hash_lookup_kernel.specialize(cap=64, leaf_only=True),
            [
                tr._morton_hash_lookup_schedule("cpu").specialize(
                    cap=64, leaf_only=True
                ),
                tr._morton_hash_lookup_schedule("gpu", 64).specialize(
                    cap=64, leaf_only=True
                ),
            ],
        ),
        (
            tr.morton_list1_case_keys_2d_kernel,
            [
                tr._morton_list1_case_keys_2d_schedule("cpu"),
                tr._morton_list1_case_keys_2d_schedule("gpu", 64),
            ],
        ),
        (
            tr.morton_list1_case_keys_3d_kernel,
            [
                tr._morton_list1_case_keys_3d_schedule("cpu"),
                tr._morton_list1_case_keys_3d_schedule("gpu", 64),
            ],
        ),
        (
            tr.morton_list2_keys_2d_kernel,
            [
                tr._morton_list2_keys_2d_schedule("cpu"),
                tr._morton_list2_keys_2d_schedule("gpu", 27, 4),
            ],
        ),
        (
            tr.morton_list2_keys_3d_kernel,
            [
                tr._morton_list2_keys_3d_schedule("cpu"),
                tr._morton_list2_keys_3d_schedule("gpu", 32, 2),
            ],
        ),
        (
            tr.compact_case_pairs_kernel,
            [
                tr._compact_case_pairs_schedule("cpu"),
                tr._compact_case_pairs_schedule("gpu", 64),
            ],
        ),
        (
            tr.dtt_gap_kernel,
            [
                tr._dtt_gap_schedule("cpu"),
                tr._dtt_gap_schedule("gpu", 64),
            ],
        ),
        (
            tr.dtt_action_kernel,
            [
                tr._dtt_action_schedule("cpu"),
                tr._dtt_action_schedule("gpu", 64),
            ],
        ),
        (
            tr.dtt_expand_pairs_kernel,
            [
                tr._dtt_expand_pairs_schedule("cpu"),
                tr._dtt_expand_pairs_schedule("gpu", 64),
            ],
        ),
    ]

    for kern, scheds in kernel_specs:
        term_facts = decided_facts(kern.term)
        assert term_facts, f"no term facts for {kern.term.name}"
        for fact in term_facts:
            assert fact.status.name != "REFUTED", f"{kern.term.name}: {fact}"
            if fact.status.name != "DECIDED":
                assert fact.term is not None, f"{kern.term.name}: {fact}"
                verdict = oracle.decide(fact.term)
                assert verdict.ok, f"{kern.term.name}: {fact} -> {verdict}"

        for sched in scheds:
            assert sched.buildable == (True, ""), (
                kern.term.name,
                sched.buildable,
            )
            sched_facts = sched.facts()
            assert sched_facts
            for fact in sched_facts:
                assert fact.status.name != "REFUTED", f"{kern.term.name}: {fact}"
                if fact.kind == "assumption":
                    assert fact.status.name == "ASSUMED"
                else:
                    assert fact.status.name == "DECIDED", (
                        f"{kern.term.name}: {fact}"
                    )


# }}}


# {{{ Morton hash table & raw geometry reconstruction


@pytest.mark.parametrize(("dim", "n_levels"), [(2, 4), (3, 3)])
def test_morton_hash_table_host_and_opencl_parity(
    dim: int, n_levels: int
) -> None:
    """Host and OpenCL Morton encoding & lookup agree on hits and misses."""
    queue = _make_cl_queue()
    geom = build_uniform_tree_geometry(dim, n_levels)

    ht_host = build_morton_hash_table(geom)
    ht_cl = build_morton_hash_table(geom, queue=queue)

    np.testing.assert_array_equal(ht_host.box_keys, ht_cl.box_keys)
    np.testing.assert_array_equal(ht_host.ht_keys, ht_cl.ht_keys)
    np.testing.assert_array_equal(ht_host.ht_vals, ht_cl.ht_vals)

    # Probe all valid box keys plus invalid / absent sentinel keys.
    absent_keys = np.array([-1, -5, 999_999_999_999], dtype=np.int64)
    qkeys = np.concatenate([ht_host.box_keys, absent_keys])

    expected_all = np.concatenate(
        [np.arange(geom.n_boxes, dtype=np.int32), np.full(3, -1, dtype=np.int32)]
    )
    expected_leaf = np.where(
        geom.is_leaf_mask == 1,
        np.arange(geom.n_boxes, dtype=np.int32),
        -1,
    )
    expected_leaf = np.concatenate(
        [expected_leaf, np.full(3, -1, dtype=np.int32)]
    )

    for leaf_only, expected in (
        (False, expected_all),
        (True, expected_leaf),
    ):
        got_host = ht_host.lookup_keys(qkeys, leaf_only=leaf_only)
        got_cl = ht_cl.lookup_keys(qkeys, leaf_only=leaf_only, queue=queue)
        np.testing.assert_array_equal(got_host, expected)
        np.testing.assert_array_equal(got_cl, expected)


def test_raw_geometry_without_hierarchy_arrays() -> None:
    """Raw ``(centers, levels, starts, bbox, dim)`` reconstructs tree links."""
    full = build_adaptive_tree_geometry(2, max_level=5, balanced=False)
    raw = NativeTreeGeometry(
        dim=full.dim,
        box_centers=full.box_centers.copy(),
        box_levels=full.box_levels.copy(),
        level_start_box_nrs=full.level_start_box_nrs.copy(),
        root_origin=full.root_origin.copy(),
        root_extent=full.root_extent,
    )
    assert raw.leaf_box_ids is not None
    assert full.leaf_box_ids is not None
    np.testing.assert_array_equal(raw.leaf_box_ids, full.leaf_box_ids)

    p_full = build_traversal_plan(full, mode="dual_tree")
    p_raw = build_traversal_plan(raw, mode="dual_tree")
    assert _pair_set(*p_full.query_list1_pairs()) == _pair_set(
        *p_raw.query_list1_pairs()
    )
    assert _pair_set(*p_full.query_list2_pairs()) == _pair_set(
        *p_raw.query_list2_pairs()
    )
    assert _pair_set(*p_full.query_list3_pairs()) == _pair_set(
        *p_raw.query_list3_pairs()
    )
    assert _pair_set(*p_full.query_list4_pairs()) == _pair_set(
        *p_raw.query_list4_pairs()
    )


# }}}


# {{{ Cross-mode exact set-equality on uniform, balanced, and unbalanced trees


@pytest.mark.parametrize(
    ("dim", "n_levels"),
    [(2, 3), (2, 4), (2, 5), (3, 2), (3, 3), (3, 4)],
)
def test_uniform_cross_mode_exact_parity(dim: int, n_levels: int) -> None:
    """All 4 modes agree identically on 2D & 3D uniform trees (host + OpenCL)."""
    geom = build_uniform_tree_geometry(dim, n_levels)
    queue = _make_cl_queue() if (dim == 2 and n_levels <= 4) or (
        dim == 3 and n_levels <= 3
    ) else None

    plans = {
        mode: build_traversal_plan(geom, mode=mode, queue=queue)
        for mode in ("implicit_morton", "dual_tree", "explicit_csr", "auto")
    }
    assert plans["auto"].resolved_mode == "implicit_morton"
    assert plans["auto"].memory_report.is_2to1_balanced
    assert plans["auto"].memory_report.max_level_jump == 0

    ref_l1 = _pair_set(*plans["dual_tree"].query_list1_pairs())
    ref_l2 = _pair_set(*plans["dual_tree"].query_list2_pairs())
    ref_l3 = _pair_set(*plans["dual_tree"].query_list3_pairs())
    ref_l4 = _pair_set(*plans["dual_tree"].query_list4_pairs())
    assert len(ref_l3) == 0 and len(ref_l4) == 0
    assert ref_l1 == {(s, t) for t, s in ref_l1}
    assert ref_l2 == {(s, t) for t, s in ref_l2}

    for mode, plan in plans.items():
        l1_t, l1_s = plan.query_list1_pairs()
        l2_t, l2_s = plan.query_list2_pairs()
        l3_t, l3_s = plan.query_list3_pairs()
        l4_t, l4_s = plan.query_list4_pairs()
        _assert_no_duplicates(l1_t, l1_s)
        _assert_no_duplicates(l2_t, l2_s)
        assert _pair_set(l1_t, l1_s) == ref_l1, f"L1 mismatch for {mode}"
        assert _pair_set(l2_t, l2_s) == ref_l2, f"L2 mismatch for {mode}"
        assert _pair_set(l3_t, l3_s) == ref_l3, f"L3 mismatch for {mode}"
        assert _pair_set(l4_t, l4_s) == ref_l4, f"L4 mismatch for {mode}"

    # Verify per-case compactor disjoint union parity & VRAM savings.
    morton_plan = plans["implicit_morton"]
    seen: set[tuple[int, int]] = set()
    peak_case_bytes = 0
    for cp in morton_plan.iter_list1_cases():
        cset = _pair_set(cp.target_boxes, cp.source_boxes)
        assert len(cset) == cp.n_pairs
        assert seen.isdisjoint(cset), f"duplicate across case {cp.case_id}"
        seen |= cset
        peak_case_bytes = max(peak_case_bytes, cp.nbytes)
    assert seen == ref_l1
    if dim == 3 and n_levels >= 3:
        csr_l1_bytes = plans["explicit_csr"].explicit_csr.list1_lists.nbytes
        assert peak_case_bytes * 20 <= csr_l1_bytes * 3


@pytest.mark.parametrize("dim", [2, 3])
def test_balanced_adaptive_cross_mode_exact_parity(dim: int) -> None:
    """All 4 modes agree identically on 2D & 3D 2:1-balanced adaptive trees."""
    queue = _make_cl_queue()
    geom = build_adaptive_tree_geometry(
        dim, max_level=5 if dim == 2 else 4, balanced=True
    )
    plans = {
        mode: build_traversal_plan(geom, mode=mode, queue=queue)
        for mode in ("implicit_morton", "dual_tree", "explicit_csr", "auto")
    }
    report = plans["auto"].memory_report
    assert report.is_2to1_balanced
    assert report.max_level_jump == 1

    ref_l1 = _pair_set(*plans["dual_tree"].query_list1_pairs())
    ref_l2 = _pair_set(*plans["dual_tree"].query_list2_pairs())
    ref_l3 = _pair_set(*plans["dual_tree"].query_list3_pairs())
    ref_l4 = _pair_set(*plans["dual_tree"].query_list4_pairs())
    assert len(ref_l3) > 0
    assert ref_l3 == {(s, t) for t, s in ref_l4}
    assert ref_l1 == {(s, t) for t, s in ref_l1}
    assert ref_l2 == {(s, t) for t, s in ref_l2}

    for mode, plan in plans.items():
        assert _pair_set(*plan.query_list1_pairs()) == ref_l1, mode
        assert _pair_set(*plan.query_list2_pairs()) == ref_l2, mode
        assert _pair_set(*plan.query_list3_pairs()) == ref_l3, mode
        assert _pair_set(*plan.query_list4_pairs()) == ref_l4, mode


@pytest.mark.parametrize("dim", [2, 3])
def test_deeply_unbalanced_adaptive_trees(dim: int) -> None:
    """Deeply unbalanced non-2:1 trees auto-select dual_tree and stay exact."""
    queue = _make_cl_queue()
    geom = build_adaptive_tree_geometry(
        dim, max_level=5 if dim == 2 else 4, balanced=False
    )

    with pytest.raises(ValueError, match="2:1-balanced"):
        build_traversal_plan(geom, mode="implicit_morton")

    p_auto = build_traversal_plan(geom, mode="auto", queue=queue)
    p_dtt = build_traversal_plan(geom, mode="dual_tree", queue=queue)
    p_dtt_host = build_traversal_plan(geom, mode="dual_tree")
    p_csr = build_traversal_plan(geom, mode="explicit_csr", queue=queue)

    assert not p_auto.memory_report.is_2to1_balanced
    assert p_auto.memory_report.max_level_jump >= 2
    assert p_auto.resolved_mode == "dual_tree"

    ref = [
        _pair_set(*p_dtt_host.query_list1_pairs()),
        _pair_set(*p_dtt_host.query_list2_pairs()),
        _pair_set(*p_dtt_host.query_list3_pairs()),
        _pair_set(*p_dtt_host.query_list4_pairs()),
    ]
    assert ref[0] == {(s, t) for t, s in ref[0]}
    assert ref[1] == {(s, t) for t, s in ref[1]}
    assert ref[2] == {(s, t) for t, s in ref[3]}

    for plan in (p_auto, p_dtt, p_csr):
        assert _pair_set(*plan.query_list1_pairs()) == ref[0]
        assert _pair_set(*plan.query_list2_pairs()) == ref[1]
        assert _pair_set(*plan.query_list3_pairs()) == ref[2]
        assert _pair_set(*plan.query_list4_pairs()) == ref[3]


# }}}


# {{{ Parity against boxtree.FMMTraversalBuilder (when boxtree is installed)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["adaptive-level-restricted", "adaptive"])
def test_exact_parity_against_boxtree(dim: int, kind: str) -> None:
    """Verify 100% set-equality against ``boxtree.FMMTraversalBuilder``."""
    boxtree = pytest.importorskip("boxtree")
    from boxtree.array_context import PyOpenCLArrayContext
    from boxtree.traversal import FMMTraversalBuilder
    from pytools.obj_array import new_1d

    queue = _make_cl_queue()
    actx = PyOpenCLArrayContext(queue)
    rng = np.random.default_rng(100 + dim)
    pts_cluster = 0.02 + 0.03 * rng.random((160, dim))
    pts_bg = rng.random((40, dim))
    pts = np.vstack([pts_cluster, pts_bg])
    pts_dev = new_1d([actx.from_numpy(pts[:, d].copy()) for d in range(dim)])

    tb = boxtree.TreeBuilder(actx)
    tbuilder = FMMTraversalBuilder(actx, well_sep_is_n_away=1)
    tree_dev, _ = tb(
        actx,
        pts_dev,
        max_particles_in_box=4,
        stick_out_factor=0.0,
        kind=kind,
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
    modes = (
        ("implicit_morton", "dual_tree", "explicit_csr", "auto")
        if kind == "adaptive-level-restricted"
        else ("dual_tree", "explicit_csr", "auto")
    )
    for mode in modes:
        plan = build_traversal_plan(geom, mode=mode, queue=queue)
        assert _pair_set(*plan.query_list1_pairs()) == bt_l1, (dim, kind, mode)
        assert _pair_set(*plan.query_list2_pairs()) == bt_l2, (dim, kind, mode)
        assert _pair_set(*plan.query_list3_pairs()) == bt_l3, (dim, kind, mode)
        assert _pair_set(*plan.query_list4_pairs()) == bt_l4, (dim, kind, mode)


# }}}


# {{{ Out-of-core Morton subtree halo extraction & auto-selection policy


@dataclass(frozen=True)
class _ChunkSliceObj:
    """Duck-typed chunk descriptor exposing ``start`` and ``stop``."""

    start: int
    stop: int


@pytest.mark.parametrize(
    ("dim", "tree_kind"),
    [
        (2, "uniform"),
        (3, "uniform"),
        (2, "balanced"),
        (3, "balanced"),
        (2, "unbalanced"),
        (3, "unbalanced"),
    ],
)
def test_out_of_core_subtree_halo_union_parity(
    dim: int, tree_kind: str
) -> None:
    """Subtree-by-subtree halo evaluation matches whole-tree Lists 1-4 exactly."""
    if tree_kind == "uniform":
        geom = build_uniform_tree_geometry(dim, 4 if dim == 2 else 3)
    elif tree_kind == "balanced":
        geom = build_adaptive_tree_geometry(dim, max_level=4, balanced=True)
    else:
        geom = build_adaptive_tree_geometry(dim, max_level=4, balanced=False)

    plan = build_traversal_plan(geom, mode="auto")
    full_l1 = _pair_set(*plan.query_list1_pairs())
    full_l2 = _pair_set(*plan.query_list2_pairs())
    full_l3 = _pair_set(*plan.query_list3_pairs())
    full_l4 = _pair_set(*plan.query_list4_pairs())

    # Partition boxes into 4 contiguous Morton subtree chunks (mixed types).
    n = geom.n_boxes
    cuts = [0, n // 4, n // 2, (3 * n) // 4, n]
    chunks = [
        (cuts[0], cuts[1]),
        slice(cuts[1], cuts[2]),
        _ChunkSliceObj(cuts[2], cuts[3]),
        (cuts[3], cuts[4]),
    ]
    halos = extract_subtree_halos(geom, chunks, plan=plan)
    assert len(halos) == 4

    seen_owned: set[int] = set()
    chunk_l1: list[tuple[int, int]] = []
    chunk_l2: list[tuple[int, int]] = []
    chunk_l3: list[tuple[int, int]] = []
    chunk_l4: list[tuple[int, int]] = []

    for spec in halos:
        owned_set = set(spec.owned_boxes.tolist())
        owned_leaf_set = set(spec.owned_leaves.tolist())
        halo_set = set(spec.all_halo_boxes.tolist())
        assert owned_set.isdisjoint(halo_set)
        assert seen_owned.isdisjoint(owned_set)
        seen_owned |= owned_set

        avail_l1 = owned_set | set(spec.list1_halo_boxes.tolist())
        avail_l2 = owned_set | set(spec.list2_halo_boxes.tolist())
        avail_l3 = owned_set | set(spec.list3_halo_boxes.tolist())
        avail_l4 = owned_set | set(spec.list4_halo_boxes.tolist())

        # Every interaction targeting an owned box must find its source inside
        # owned | halo with zero missing or duplicate pairs across chunks.
        for t, s in full_l1:
            if t in owned_leaf_set:
                assert s in avail_l1
                chunk_l1.append((t, s))
        for t, s in full_l2:
            if t in owned_set:
                assert s in avail_l2
                chunk_l2.append((t, s))
        for t, s in full_l3:
            if t in owned_leaf_set:
                assert s in avail_l3
                chunk_l3.append((t, s))
        for t, s in full_l4:
            if t in owned_set:
                assert s in avail_l4
                chunk_l4.append((t, s))

    assert seen_owned == set(range(n))
    assert len(chunk_l1) == len(full_l1) and set(chunk_l1) == full_l1
    assert len(chunk_l2) == len(full_l2) and set(chunk_l2) == full_l2
    assert len(chunk_l3) == len(full_l3) and set(chunk_l3) == full_l3
    assert len(chunk_l4) == len(full_l4) and set(chunk_l4) == full_l4


def test_auto_selection_and_memory_report() -> None:
    """Verify auto mode selection across RHS hints, VRAM caps, and 3D savings."""
    geom = build_uniform_tree_geometry(3, 4)  # 4,681 boxes, 4,096 leaves

    p_default = build_traversal_plan(geom, mode="auto", n_rhs_hint=1)
    assert p_default.resolved_mode == "implicit_morton"
    rep = p_default.memory_report
    assert rep.is_2to1_balanced
    assert rep.morton_hash_bytes < rep.explicit_list2_csr_bytes
    assert rep.vram_reduction_ratio > 10.0

    # Multi-RHS small balanced tree selects explicit_csr.
    p_multi = build_traversal_plan(geom, mode="auto", n_rhs_hint=12)
    assert p_multi.resolved_mode == "explicit_csr"
    assert p_multi.explicit_csr is not None

    # Tight VRAM cap forces zero-CSR implicit_morton even with multi-RHS.
    p_capped = build_traversal_plan(
        geom,
        mode="auto",
        n_rhs_hint=12,
        max_vram_bytes=rep.morton_hash_bytes + rep.per_case_compactor_peak_bytes,
    )
    assert p_capped.resolved_mode == "implicit_morton"
    assert "max_vram_bytes" in p_capped.memory_report.selection_reason

    # Morton DFS subtree ordering yields much smaller halo ratios than
    # non-spatial (shuffled) box IDs.
    rng = np.random.default_rng(7)
    perm = np.concatenate([[0], rng.permutation(np.arange(1, geom.n_boxes))])
    shuffled = NativeTreeGeometry(
        dim=geom.dim,
        box_centers=geom.box_centers[:, perm],
        box_levels=geom.box_levels[perm],
        level_start_box_nrs=geom.level_start_box_nrs,
        root_origin=geom.root_origin,
        root_extent=geom.root_extent,
    )
    p_shuf = build_traversal_plan(shuffled, mode="auto")
    n = shuffled.n_boxes
    chunks = [(0, n // 4), (n // 4, n // 2), (n // 2, (3 * n) // 4), (
        (3 * n) // 4,
        n,
    )]
    morton_halos = extract_subtree_halos(
        shuffled, chunks, plan=p_shuf, ordering="morton"
    )
    raw_halos = extract_subtree_halos(
        shuffled, chunks, plan=p_shuf, ordering="raw"
    )
    mean_morton = float(np.mean([h.halo_ratio for h in morton_halos]))
    mean_raw = float(np.mean([h.halo_ratio for h in raw_halos]))
    assert mean_morton < 0.7 * mean_raw
    mean_l1_morton = float(
        np.mean([h.list1_halo_boxes.size for h in morton_halos])
    )
    mean_l1_raw = float(np.mean([h.list1_halo_boxes.size for h in raw_halos]))
    assert mean_l1_morton < 0.4 * mean_l1_raw


def test_auto_cost_model_selects_dual_tree_on_clustered_balanced_trees() -> None:
    """Cost-model auto selector blends morton, dual_tree, and explicit_csr."""
    # 1) Uniform 3D tree -> implicit_morton (single RHS), explicit_csr (multi-RHS)
    u3 = build_uniform_tree_geometry(3, 4)
    p_u1 = build_traversal_plan(u3, mode="auto", n_rhs_hint=1)
    assert p_u1.resolved_mode == "implicit_morton"
    assert p_u1.memory_report.leaf_level_span == 0
    assert p_u1.memory_report.spatial_occupancy == pytest.approx(1.0)
    costs_u1 = dict(p_u1.memory_report.mode_cost_estimates)
    assert costs_u1["implicit_morton"] == min(costs_u1.values())

    p_u12 = build_traversal_plan(u3, mode="auto", n_rhs_hint=12)
    assert p_u12.resolved_mode == "explicit_csr"
    costs_u12 = dict(p_u12.memory_report.mode_cost_estimates)
    assert costs_u12["explicit_csr"] == min(costs_u12.values())

    # 2) Deeply adaptive / clustered 2:1-balanced 3D tree -> dual_tree for R=1
    clustered = build_adaptive_tree_geometry(
        3,
        max_level=6,
        balanced=True,
        refine_centers=np.array([[0.05, 0.05, 0.05]], dtype=np.float64),
        refine_radius=0.04,
    )
    p_cl = build_traversal_plan(clustered, mode="auto", n_rhs_hint=1)
    rep_cl = p_cl.memory_report
    assert rep_cl.is_2to1_balanced
    assert rep_cl.leaf_level_span >= 3
    assert rep_cl.spatial_occupancy < 0.4
    assert p_cl.resolved_mode == "dual_tree"
    costs_cl = dict(rep_cl.mode_cost_estimates)
    assert costs_cl["dual_tree"] < costs_cl["implicit_morton"]

    # Exact parity across all 3 concrete modes on the clustered 2:1 tree!
    p_cl_morton = build_traversal_plan(clustered, mode="implicit_morton")
    p_cl_csr = build_traversal_plan(clustered, mode="explicit_csr")
    for q_name in (
        "query_list1_pairs",
        "query_list2_pairs",
        "query_list3_pairs",
        "query_list4_pairs",
    ):
        ref = _pair_set(*getattr(p_cl_morton, q_name)())
        assert _pair_set(*getattr(p_cl, q_name)()) == ref, q_name
        assert _pair_set(*getattr(p_cl_csr, q_name)()) == ref, q_name

    # Tight VRAM cap on multi-RHS clustered tree falls back to dual_tree with
    # max_vram_bytes documented in selection_reason.
    p_cl_cap = build_traversal_plan(
        clustered,
        mode="auto",
        n_rhs_hint=20,
        max_vram_bytes=rep_cl.morton_hash_bytes,
    )
    assert p_cl_cap.resolved_mode == "dual_tree"
    assert "max_vram_bytes" in p_cl_cap.memory_report.selection_reason

    # 3) Deeply unbalanced small tree: dual_tree for R=1, explicit_csr for high R
    unbal = build_adaptive_tree_geometry(3, max_level=4, balanced=False)
    p_un1 = build_traversal_plan(unbal, mode="auto", n_rhs_hint=1)
    assert not p_un1.memory_report.is_2to1_balanced
    assert p_un1.resolved_mode == "dual_tree"
    costs_un1 = dict(p_un1.memory_report.mode_cost_estimates)
    assert np.isinf(costs_un1["implicit_morton"])

    p_un20 = build_traversal_plan(unbal, mode="auto", n_rhs_hint=20)
    assert p_un20.resolved_mode == "explicit_csr"


# }}}
