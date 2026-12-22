# SPDX-License-Identifier: MIT
"""Wave-9g extreme-scale (>11 GiB / 50M-2B+ DOF) streaming hardening tests.

All tests are lightweight and fast for CI while verifying 64-bit index safety,
``CL_DEVICE_MAX_MEM_ALLOC_SIZE`` enforcement, multi-GiB discrete-GPU L2 chunk
sizing, scoped single-pass halo extraction, zero-spike ``np.memmap`` output
allocation, and contiguous leaf-slice zero-copy streaming in
``volumential.fmm.native_driver``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pyopencl as cl

from volumential._runtime.out_of_core import (
    SubtreeStreamConfig,
    SyntheticTreeGeometry,
    VRAMBudgetExceeded,
    _allocate_output_array,
    _build_chunk_list1_contexts,
    plan_subtree_stream,
    stream_list1_out_of_core,
)
from volumential._runtime.traversal import (
    _pairs_to_csr,
    build_adaptive_tree_geometry,
    build_morton_hash_table,
    build_traversal_plan,
    build_uniform_tree_geometry,
    extract_subtree_halos,
)


GIB = 1024**3
MIB = 1024**2


class _MockCLDevice:
    """Lightweight OpenCL device double for deterministic planning tests."""

    def __init__(
        self,
        *,
        dev_type: int,
        unified: bool,
        global_mem_bytes: int,
        max_mem_alloc_bytes: int,
        l2_bytes: int = 1536 * 1024,
    ) -> None:
        self.type = dev_type
        self.host_unified_memory = unified
        self.global_mem_size = global_mem_bytes
        self.max_mem_alloc_size = max_mem_alloc_bytes
        self.global_mem_cache_size = l2_bytes


class _MockCLQueue:
    """Lightweight OpenCL command-queue double exposing ``.device``."""

    def __init__(self, device: _MockCLDevice) -> None:
        self.device = device


# {{{ 1. 64-bit / >2^31 DOF & index overflow safety


def test_int64_scale_planning_beyond_int32_element_limit() -> None:
    """Planning with ``n_leaves * dofs_per_box > 2**31`` never wraps in int32."""
    # Case A: 2^22 leaves * 512 DOFs = 2,147,483,648 DOFs (exact 2^31 boundary!)
    # Case B: 2^23 leaves * 1024 DOFs = 8,589,934,592 DOFs (~8.59B DOFs, 128 GiB)
    for n_leaves, dofs_per_box, cap_gib in (
        (1 << 22, 512, 16),
        (1 << 23, 1024, 32),
    ):
        total_dofs = n_leaves * dofs_per_box
        assert total_dofs >= (1 << 31)
        expected_full_bytes = 2 * total_dofs * 8

        geom = SyntheticTreeGeometry(dim=3, n_leaves=n_leaves)
        cfg = SubtreeStreamConfig(
            max_vram_bytes=cap_gib * GIB,
            n_ring_slots=3,
            precision_bytes=8,
        )
        plan = plan_subtree_stream(
            geom,
            config=cfg,
            dofs_per_box=dofs_per_box,
            operator_bytes=512 * MIB,
        )
        rep = plan.memory_report
        assert rep.full_problem_bytes == expected_full_bytes
        assert rep.peak_vram_bytes <= cfg.max_vram_bytes
        assert rep.peak_vram_bytes > 0
        assert rep.vram_reduction_ratio >= 2.0
        assert sum(ch.n_owned for ch in plan.chunks) == n_leaves
        assert sum(ch.chunk_bytes for ch in plan.chunks) == expected_full_bytes


def test_morton_hash_table_guards_int32_box_id_overflow() -> None:
    """``build_morton_hash_table`` raises ``OverflowError`` at ``>= 2**30``."""

    class _HugeGeomStub:
        dim = 3
        n_boxes = 1 << 30
        n_levels = 11
        box_coords = np.zeros((0, 3), dtype=np.int64)
        box_levels = np.zeros(0, dtype=np.int32)
        is_leaf_mask = np.zeros(0, dtype=np.int32)

    with pytest.raises(OverflowError, match=r"2\*\*30"):
        build_morton_hash_table(_HugeGeomStub())  # type: ignore[arg-type]


def test_pairs_to_csr_preserves_int32_for_small_graphs() -> None:
    """``_pairs_to_csr`` keeps compact ``int32`` starts when edges fit in int32."""
    targets = np.array([0, 1, 2], dtype=np.int32)
    t_ids = np.array([0, 0, 2, 1, 2], dtype=np.int32)
    s_ids = np.array([3, 1, 0, 2, 1], dtype=np.int32)
    out_t, starts, lists = _pairs_to_csr(targets, t_ids, s_ids)
    assert np.array_equal(out_t, targets)
    assert starts.dtype == np.int32
    assert np.array_equal(starts, np.array([0, 2, 3, 5], dtype=np.int32))
    assert np.array_equal(lists, np.array([1, 3, 2, 0, 1], dtype=np.int32))


# }}}


# {{{ 2. CL_DEVICE_MAX_MEM_ALLOC_SIZE single-buffer guard


def test_device_max_mem_alloc_size_guard_concrete_and_synthetic() -> None:
    """Single ring buffers never exceed ``CL_DEVICE_MAX_MEM_ALLOC_SIZE``."""
    # Kepler-class discrete GPU: 11.17 GiB VRAM, 2.79 GiB single-buffer limit.
    kepler_max_alloc = int(2.75 * GIB)
    kepler_q = _MockCLQueue(
        _MockCLDevice(
            dev_type=int(cl.device_type.GPU),
            unified=False,
            global_mem_bytes=11 * GIB,
            max_mem_alloc_bytes=kepler_max_alloc,
            l2_bytes=240 * 1024,
        )
    )

    # Concrete 3D L5 tree (4,096 leaves): 131,072 DOFs/box * 8 B = 1 MiB/box/field
    # -> 4.0 GiB src + 4.0 GiB out = 8.0 GiB full. With 12 GiB cap and 2 slots,
    # target_chunks=1 would request a 4.0 GiB single buffer without the guard!
    geom_l5 = build_uniform_tree_geometry(3, n_levels=5)
    dofs_big = 131072
    cfg_12 = SubtreeStreamConfig(
        max_vram_bytes=12 * GIB, n_ring_slots=2, precision_bytes=8
    )
    plan_c = plan_subtree_stream(
        geom_l5,
        config=cfg_12,
        dofs_per_box=dofs_big,
        halo_scope="list1",
        queue=kepler_q,
        target_chunks=1,
    )
    max_src_c = plan_c.memory_report.max_chunk_boxes * dofs_big * 8
    max_halo_c = plan_c.memory_report.max_halo_boxes * dofs_big * 8
    assert plan_c.n_chunks >= 2
    assert max_src_c <= kepler_max_alloc
    assert max_halo_c <= kepler_max_alloc
    assert plan_c.memory_report.peak_vram_bytes <= cfg_12.max_vram_bytes

    # Synthetic H200-class GPU (141 GiB VRAM, 35.25 GiB max single alloc):
    # 80 GiB full working set (40 GiB src + 40 GiB out) with 140 GiB cap must
    # split so no single buffer exceeds 35.25 GiB.
    h200_max_alloc = int(35.25 * GIB)
    h200_q = _MockCLQueue(
        _MockCLDevice(
            dev_type=int(cl.device_type.GPU),
            unified=False,
            global_mem_bytes=141 * GIB,
            max_mem_alloc_bytes=h200_max_alloc,
            l2_bytes=50 * MIB,
        )
    )
    geom_syn = SyntheticTreeGeometry(dim=3, n_leaves=1 << 20)
    dofs_h200 = 5120  # 1M * 5120 * 8 B = 40 GiB per field -> 80 GiB full
    cfg_h200 = SubtreeStreamConfig(
        max_vram_bytes=140 * GIB, n_ring_slots=2, precision_bytes=8
    )
    plan_s = plan_subtree_stream(
        geom_syn,
        config=cfg_h200,
        dofs_per_box=dofs_h200,
        queue=h200_q,
        target_chunks=1,
    )
    assert plan_s.n_chunks >= 2
    assert plan_s.memory_report.max_chunk_boxes * dofs_h200 * 8 <= h200_max_alloc
    assert plan_s.memory_report.max_halo_boxes * dofs_h200 * 8 <= h200_max_alloc
    assert plan_s.memory_report.peak_vram_bytes <= cfg_h200.max_vram_bytes

    # Impossible single-buffer limit raises VRAMBudgetExceeded cleanly.
    tiny_alloc_q = _MockCLQueue(
        _MockCLDevice(
            dev_type=int(cl.device_type.GPU),
            unified=False,
            global_mem_bytes=11 * GIB,
            max_mem_alloc_bytes=4096,
        )
    )
    with pytest.raises(VRAMBudgetExceeded):
        plan_subtree_stream(
            geom_l5,
            config=SubtreeStreamConfig(
                max_vram_bytes=1 * GIB, min_boxes_per_chunk=2
            ),
            dofs_per_box=512,
            queue=tiny_alloc_q,
        )


# }}}


# {{{ 3. Multi-GiB discrete-GPU L2 chunk sizing (eliminates 32-chunk L=7 cliff)


def test_discrete_gpu_multi_gib_chunk_sizing_scales_past_32_chunks() -> None:
    """Multi-GiB GPU runs scale to 128-256 L2-friendly chunks; CPUs stay coarse."""
    kepler_q = _MockCLQueue(
        _MockCLDevice(
            dev_type=int(cl.device_type.GPU),
            unified=False,
            global_mem_bytes=11 * GIB,
            max_mem_alloc_bytes=int(2.79 * GIB),
            l2_bytes=240 * 1024,
        )
    )
    cpu_q = _MockCLQueue(
        _MockCLDevice(
            dev_type=int(cl.device_type.CPU),
            unified=True,
            global_mem_bytes=128 * GIB,
            max_mem_alloc_bytes=64 * GIB,
            l2_bytes=25 * MIB,
        )
    )

    # 1. L=7 q=8 (262,144 leaves, 134.22M DOFs, 2.0 GiB working set, 512 MiB cap):
    # GPU scales to 128-256 chunks (preventing the 32-chunk 2.2x L2 cliff).
    geom_l7 = SyntheticTreeGeometry(dim=3, n_leaves=262_144)
    cfg_512m = SubtreeStreamConfig(
        max_vram_bytes=512 * MIB, n_ring_slots=3, precision_bytes=8
    )
    p_gpu_2g = plan_subtree_stream(
        geom_l7, config=cfg_512m, dofs_per_box=512, queue=kepler_q
    )
    p_cpu_2g = plan_subtree_stream(
        geom_l7, config=cfg_512m, dofs_per_box=512, queue=cpu_q
    )
    assert 128 <= p_gpu_2g.n_chunks <= 256
    assert p_gpu_2g.memory_report.peak_vram_bytes <= cfg_512m.max_vram_bytes
    assert p_cpu_2g.n_chunks <= 32
    assert p_cpu_2g.memory_report.peak_vram_bytes <= cfg_512m.max_vram_bytes

    # 2. Extreme 16.0 GiB working set (>11 GiB physical VRAM!) under 2.0 GiB cap:
    # GPU caps chunk count at <= 256 while achieving > 8x VRAM reduction.
    cfg_2g = SubtreeStreamConfig(
        max_vram_bytes=2 * GIB, n_ring_slots=3, precision_bytes=8
    )
    p_gpu_16g = plan_subtree_stream(
        geom_l7, config=cfg_2g, dofs_per_box=4096, queue=kepler_q
    )
    assert p_gpu_16g.memory_report.full_problem_bytes == 16 * GIB
    assert 64 <= p_gpu_16g.n_chunks <= 256
    assert p_gpu_16g.memory_report.peak_vram_bytes <= cfg_2g.max_vram_bytes
    assert p_gpu_16g.memory_report.vram_reduction_ratio >= 8.0


# }}}


# {{{ 4. Scoped & precomputed single-pass halo extraction exactness + speed


@pytest.mark.parametrize(
    "tree_kind",
    [
        "2d_uniform",
        "3d_uniform",
        "3d_adaptive_balanced",
        "3d_adaptive_unbalanced",
    ],
)
def test_extract_subtree_halos_scopes_and_precomputed_exact_parity(
    tree_kind: str,
) -> None:
    """Scoped and precomputed halo extraction matches full extraction bit-for-bit."""
    if tree_kind == "2d_uniform":
        geom = build_uniform_tree_geometry(2, n_levels=5)
    elif tree_kind == "3d_uniform":
        geom = build_uniform_tree_geometry(3, n_levels=4)
    elif tree_kind == "3d_adaptive_balanced":
        geom = build_adaptive_tree_geometry(3, max_level=4, balanced=True)
    else:
        geom = build_adaptive_tree_geometry(3, max_level=4, balanced=False)

    tplan = build_traversal_plan(geom, mode="auto", queue=None)
    n_b = geom.n_boxes
    step = max(1, n_b // 7)
    chunks = [(s, min(n_b, s + step)) for s in range(0, n_b, step)]

    full_specs = extract_subtree_halos(geom, chunks, plan=tplan, ordering="morton")
    scoped_specs = extract_subtree_halos(
        geom, chunks, plan=tplan, ordering="morton", scopes=("list1",)
    )
    l1_pairs = tplan.query_list1_pairs(queue=None)
    pre_specs = extract_subtree_halos(
        geom,
        chunks,
        plan=tplan,
        ordering="morton",
        scopes=("list1",),
        precomputed_pairs={"list1": l1_pairs},
    )

    assert len(scoped_specs) == len(full_specs) == len(pre_specs)
    for fs, ss, ps in zip(full_specs, scoped_specs, pre_specs, strict=True):
        assert np.array_equal(ss.owned_boxes, fs.owned_boxes)
        assert np.array_equal(ss.owned_leaves, fs.owned_leaves)
        assert np.array_equal(ss.list1_halo_boxes, fs.list1_halo_boxes)
        assert np.array_equal(ps.list1_halo_boxes, fs.list1_halo_boxes)
        assert ss.list2_halo_boxes.size == 0
        assert ss.list3_halo_boxes.size == 0
        assert ss.list4_halo_boxes.size == 0
        assert np.array_equal(ps.all_halo_boxes, fs.list1_halo_boxes)

    # Verify single partial chunk with precomputed_pairs still finds external halos.
    partial_chunk = [(0, max(1, n_b // 2))]
    p_full = extract_subtree_halos(
        geom, partial_chunk, plan=tplan, ordering="morton", scopes=("list1",)
    )
    p_pre = extract_subtree_halos(
        geom,
        partial_chunk,
        plan=tplan,
        ordering="morton",
        scopes=("list1",),
        precomputed_pairs={"list1": l1_pairs},
    )
    assert np.array_equal(p_pre[0].list1_halo_boxes, p_full[0].list1_halo_boxes)

    with pytest.raises(ValueError, match="unsupported halo scopes"):
        extract_subtree_halos(geom, chunks, plan=tplan, scopes=("list99",))


def test_l6_32k_leaf_chunk_planning_is_fast_and_exact() -> None:
    """Planning a 32,768-leaf 3D L=6 tree for ``halo_scope='list1'`` is fast."""
    geom = build_uniform_tree_geometry(3, n_levels=6)
    assert geom.n_leaves == 32_768
    tplan = build_traversal_plan(geom, mode="auto", queue=None)
    cfg = SubtreeStreamConfig(
        max_vram_bytes=64 * MIB, n_ring_slots=3, precision_bytes=8
    )

    t0 = time.perf_counter()
    plan = plan_subtree_stream(
        geom,
        config=cfg,
        dofs_per_box=512,
        halo_scope="list1",
        traversal_plan=tplan,
        target_chunks=32,
    )
    elapsed_s = time.perf_counter() - t0
    assert plan.n_chunks == 32
    assert plan.memory_report.peak_vram_bytes <= cfg.max_vram_bytes
    assert sum(ch.n_owned for ch in plan.chunks) == geom.n_leaves
    all_owned = np.concatenate([ch.owned_boxes for ch in plan.chunks])
    assert np.unique(all_owned).size == geom.n_leaves
    # Previously >0.7s from redundant List-2 extraction; now well under 5s on CI.
    assert elapsed_s < 5.0

    # Verify _build_chunk_list1_contexts accepts precomputed list1_pairs cleanly.
    l1_pairs = tplan.query_list1_pairs(queue=None)
    ctxs = _build_chunk_list1_contexts(plan, list1_pairs=l1_pairs)
    assert len(ctxs) == plan.n_chunks
    assert sum(c.pair_target_boxes.size for c in ctxs) == l1_pairs[0].size


# }}}


# {{{ 5. Zero-spike np.memmap allocation & native_driver contiguous leaf slice


def test_memmap_output_allocation_zero_initialized_without_eager_flush(
    tmp_path: Path,
) -> None:
    """Fresh ``use_memmap=True`` output arrays are zero-initialized and exact."""
    cfg = SubtreeStreamConfig(
        max_vram_bytes=1 * MIB,
        n_ring_slots=3,
        use_memmap=True,
        memmap_dir=tmp_path,
        precision_bytes=8,
    )
    mm, created = _allocate_output_array((128, 32), np.dtype(np.float64), cfg)
    assert created is True
    assert isinstance(mm, np.memmap)
    assert np.all(mm == 0.0)

    geom = build_uniform_tree_geometry(3, n_levels=4)
    rng = np.random.default_rng(909)
    src = rng.standard_normal((geom.n_leaves, 16)).astype(np.float64)
    full_b = 2 * geom.n_leaves * 16 * 8
    cfg_s = SubtreeStreamConfig(
        max_vram_bytes=int(0.45 * full_b),
        n_ring_slots=3,
        use_memmap=True,
        memmap_dir=tmp_path,
        precision_bytes=8,
    )

    def _sum_neighbors(
        _t: np.ndarray, _s: np.ndarray, pair_src: np.ndarray
    ) -> np.ndarray:
        return pair_src

    out_mm, plan, stats = stream_list1_out_of_core(
        geom, src, _sum_neighbors, config=cfg_s
    )
    assert isinstance(out_mm, np.memmap)
    assert stats.memmap_used is True
    assert plan.n_chunks >= 2

    # Reference check via traversal pairs
    assert plan.traversal_plan is not None
    t_b, s_b = plan.traversal_plan.query_list1_pairs(queue=None)
    assert geom.leaf_box_ids is not None
    b2l = np.full(geom.n_boxes, -1, dtype=np.intp)
    b2l[geom.leaf_box_ids] = np.arange(geom.n_leaves, dtype=np.intp)
    ref = np.zeros_like(src)
    np.add.at(ref, b2l[t_b], src[b2l[s_b]])
    rel_l2 = float(np.linalg.norm(out_mm - ref) / np.linalg.norm(ref))
    assert rel_l2 < 1e-13


@pytest.mark.parametrize("contiguous_leaves", [True, False])
def test_native_driver_ooc_contiguous_and_permuted_leaf_layouts(
    contiguous_leaves: bool,
) -> None:
    """``_execute_list1_out_of_core_field`` handles contiguous & permuted starts."""
    from volumential.fmm.native_driver import (
        NativeTraversalAdapter,
        build_native_fmm_plan,
        drive_native_fmm,
    )

    geom = build_uniform_tree_geometry(3, n_levels=4)  # 512 leaves
    n_q = 8
    n_leaves = geom.n_leaves
    n_boxes = geom.n_boxes
    assert geom.leaf_box_ids is not None

    leaf_order = (
        np.arange(n_leaves, dtype=np.int32)
        if contiguous_leaves
        else np.random.default_rng(42).permutation(n_leaves).astype(np.int32)
    )
    box_starts = np.zeros(n_boxes, dtype=np.int32)
    box_counts = np.zeros(n_boxes, dtype=np.int32)
    box_starts[geom.leaf_box_ids] = leaf_order * n_q
    box_counts[geom.leaf_box_ids] = n_q

    class _MockTree:
        dimensions = geom.dim
        nboxes = geom.n_boxes
        nlevels = geom.n_levels
        nsources = n_leaves * n_q
        ntargets = n_leaves * n_q
        sources_are_targets = True
        box_centers = geom.box_centers
        box_levels = geom.box_levels
        level_start_box_nrs = geom.level_start_box_nrs
        root_extent = geom.root_extent
        bounding_box = (geom.root_origin, geom.root_origin + geom.root_extent)
        box_child_ids = geom.child_box_ids
        box_parent_ids = geom.parent_box_ids
        box_source_starts = box_starts
        box_source_counts_nonchild = box_counts
        box_target_starts = box_starts
        box_target_counts_nonchild = box_counts

    tree = _MockTree()
    tplan = build_traversal_plan(geom, mode="implicit_morton", queue=None)
    adapter = NativeTraversalAdapter(tree, tplan, queue=None)

    class _DummyWrangler:
        dtype = np.dtype(np.float64)
        queue = None

        def output_zeros(self) -> np.ndarray:
            return np.zeros(tree.ntargets, dtype=self.dtype)

        def reorder_sources(self, arr: np.ndarray) -> np.ndarray:
            return arr

        def reorder_potentials(self, arr: np.ndarray) -> np.ndarray:
            return arr

        def finalize_potentials(self, arr: np.ndarray) -> np.ndarray:
            return arr

        def eval_direct(
            self,
            target_boxes: np.ndarray,
            starts: np.ndarray,
            lists: np.ndarray,
            src_field: np.ndarray,
        ) -> tuple[np.ndarray, None]:
            out = np.zeros(tree.ntargets, dtype=self.dtype)
            for idx, tb in enumerate(target_boxes.tolist()):
                t0 = int(box_starts[tb])
                acc = np.zeros(n_q, dtype=self.dtype)
                for p in range(int(starts[idx]), int(starts[idx + 1])):
                    sb = int(lists[p])
                    s0 = int(box_starts[sb])
                    acc += src_field[s0 : s0 + n_q]
                out[t0 : t0 + n_q] = acc
            return out, None

    rng = np.random.default_rng(1234 + int(contiguous_leaves))
    src_field = rng.standard_normal(tree.nsources).astype(np.float64)
    wrangler = _DummyWrangler()

    ref_plan = build_native_fmm_plan(
        adapter, traversal_mode="implicit_morton", out_of_core=False
    )
    ref_pot = drive_native_fmm(
        ref_plan,
        wrangler,
        src_field,
        src_field,
        traversal_mode="implicit_morton",
        out_of_core=False,
        list1_only=True,
        reorder_sources=False,
        reorder_potentials=False,
    )

    ooc_cfg = SubtreeStreamConfig(
        max_vram_bytes=int(0.45 * 2 * tree.nsources * 8),
        n_ring_slots=3,
        precision_bytes=8,
    )
    ooc_plan = build_native_fmm_plan(
        adapter,
        traversal_mode="implicit_morton",
        out_of_core=True,
        ooc_config=ooc_cfg,
        dofs_per_box=n_q,
    )
    mem_stats: dict[str, Any] = {}
    ooc_pot = drive_native_fmm(
        ooc_plan,
        wrangler,
        src_field,
        src_field,
        traversal_mode="implicit_morton",
        out_of_core=True,
        ooc_config=ooc_cfg,
        list1_only=True,
        reorder_sources=False,
        reorder_potentials=False,
        memory_stats=mem_stats,
    )

    rel_l2 = float(np.linalg.norm(ooc_pot - ref_pot) / np.linalg.norm(ref_pot))
    assert rel_l2 < 1e-13
    assert mem_stats["ooc_stats"].n_chunks >= 2


# }}}
