# SPDX-License-Identifier: MIT
"""Wave-15 tests: Full 3-Pass Out-of-Core Streaming FMM & 100B-1T DOF int64 Stack.

Covers:
1. Exact ``< 1e-13`` FP64 end-to-end parity between
   :class:`~volumential.fmm.ooc_far_field.HierarchicalOOCFMMEngine`
   (``L_cut = 1, 2, 3``, both ``memmap`` and ``recompute_collar`` modes) and
   in-core full-tree :class:`ExpM2LFarFieldEngine` and
   :class:`TaylorM2LFarFieldEngine` across 3D Laplace and 3D Yukawa
   (``L = 3, 4`` full trees, verifying every DOF), including full
   ``Far-Field + List-1`` disk-backed ``memmap`` streaming.
2. Strict constant-memory and ``int64`` ``1B / 10B / 100B / 1.074T`` DOF
   planning via :func:`plan_hierarchical_ooc_fmm`, verifying zero ``int32``
   overflow, coarse tree ``< 512 MiB``, peak per-ring VRAM ``<= budget``, and
   real multi-brick end-to-end execution of the ``1.074T``-DOF (``L=10, q=10``)
   tree with global offsets ``> 2**40``, strict RSS bounds, and exact
   ``rel_l2 < 1e-13`` verification.
3. 64-bit ``int64`` Morton encoding/decoding up to ``L = 21`` (3D) and
   ``L = 31`` (2D), ``int64`` ``row_ptr`` / polymorphic ``col_idx`` helpers,
   chunk-local ``int32`` CSR remapping at ``> 2**40`` global IDs, and
   explicit ``OverflowError`` guards.
4. OpenCL 3-queue triple-buffered ring M2L telemetry and strict VRAM cap
   enforcement via :func:`measure_opencl_m2l_ring_overlap`.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pyopencl as cl
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.out_of_core import (
    INT32_MAX,
    ChunkLocalCSR,
    VRAMBudgetExceeded,
    normalize_csr_col_idx,
    normalize_csr_row_ptr_i64,
    remap_chunk_csr_to_local_i32,
    select_col_idx_dtype,
)
from volumential.fmm import (
    HaloLRUCache,
    HierarchicalOOCFMMEngine,
    MemmapOutputSink,
    MemmapSourceProvider,
    ProceduralSourceProvider,
    ReducingOutputSink,
    decode_morton_level_i64,
    encode_morton_level_i64,
    make_exp_m2l_solver,
    make_taylor_m2l_solver,
    measure_opencl_m2l_ring_overlap,
    plan_hierarchical_ooc_fmm,
    resolve_vram_budget_bytes,
)
from volumential.fmm.ooc_far_field import (
    MAX_MORTON_LEVEL_2D,
    MAX_MORTON_LEVEL_3D,
    _build_brick_list2_cone_csrs,
    _halo_coords_at_level,
    _HierarchicalLevelOperators,
    _level_coords_in_superbox,
    mesh_tree_to_morton_leaf_slabs,
    morton_leaf_slabs_to_tree_order,
    morton_superbox_leaf_range_i64,
)
from volumential.mesh.meshgen import MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Return cached non-interactive FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


@pytest.fixture(scope="module", autouse=True)
def _wave15_module_teardown():
    """Release OpenCL context and heap arenas after module tests."""
    yield
    _cl_ctx_queue.cache_clear()
    gc.collect()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 norm ``||actual - ref||_2 / max(||ref||_2, 1e-30)``."""
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _build_3d_uniform_problem(
    queue: cl.CommandQueue, *, q: int, nlevels: int
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a uniform 3D box mesh, particle tree, density, and leaf weights."""
    actx = PyOpenCLArrayContext(queue)
    mesh = MeshGen3D(q, nlevels, a=-1.0, b=1.0, queue=queue)
    q_pts_h = mesh.get_q_points()
    q_w_h = mesh.get_q_weights()
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    pts_t = q_pts_h.T if q_pts_h.shape[0] != 3 else q_pts_h
    x, y, z = pts_t[0], pts_t[1], pts_t[2]
    r2 = (x - 0.12) ** 2 + (y + 0.08) ** 2 + (z - 0.05) ** 2
    f_np = np.ascontiguousarray(
        np.exp(-8.0 * r2) * (1.0 + 0.3 * x - 0.2 * y + 0.15 * z),
        dtype=np.float64,
    )
    src_w = np.ascontiguousarray(f_np * q_w_h, dtype=np.float64)
    return tree, f_np, src_w


# ---------------------------------------------------------------------------
# 1. Exact < 1e-13 FP64 End-to-End Parity: ExpM2L & TaylorM2L, Laplace & Yukawa
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine_kind", ["exp_m2l", "taylor_m2l"])
@pytest.mark.parametrize(
    ("kernel_type", "kappa"),
    [("laplace", 0.0), ("yukawa", 1.5)],
)
def test_exact_fp64_parity_l3_all_cut_levels_and_modes(
    engine_kind: str,
    kernel_type: str,
    kappa: float,
    tmp_path: Path,
) -> None:
    """Verify < 1e-13 FP64 parity on L=3 across L_cut=1,2,3 and both modes."""
    _, queue = _cl_ctx_queue()
    q, nlevels, order, tol = 2, 4, 6, 1e-6  # L = 3, 512 leaves, 4,096 DOFs
    tree, f_np, src_w = _build_3d_uniform_problem(queue, q=q, nlevels=nlevels)

    if engine_kind == "exp_m2l":
        in_core = make_exp_m2l_solver(
            queue,
            tree,
            quad_order=q,
            order=order,
            tol=tol,
            kernel_type=kernel_type,
            kappa=kappa,
            precision="fp64",
            pde_conforming=False,
            use_merge_shift=False,
            backend="loopty-c",
        )
    else:
        in_core = make_taylor_m2l_solver(
            queue,
            tree,
            quad_order=q,
            order=order,
            tol=tol,
            kernel_type=kernel_type,
            kappa=kappa,
            precision="fp64",
            pde_conforming=False,
            use_merge_shift=False,
            basis="monomial",
            m2l_mode="monomial_exp",
            backend="loopty-c",
        )

    ref_far = np.asarray(
        in_core.solve(src_w, f_np, exclude_list1=True), dtype=np.float64
    )
    slabs, meta = mesh_tree_to_morton_leaf_slabs(
        tree, in_core.geometry, src_w, q, queue=queue
    )
    nlev_act = meta["level"] + 1
    assert nlev_act == 4

    for l_cut in (1, 2, 3):
        for smode in ("memmap", "recompute_collar"):
            plan = plan_hierarchical_ooc_fmm(
                3,
                nlev_act,
                q,
                order=order,
                l_cut=l_cut,
                storage_mode=smode,
            )
            eng = HierarchicalOOCFMMEngine(
                plan,
                engine_kind=engine_kind,  # type: ignore[arg-type]
                kernel_type=kernel_type,
                kappa=kappa,
                tol=tol,
                root_extent=2.0,
                slab_dir=tmp_path
                / f"slabs_{engine_kind}_{kernel_type}_{l_cut}_{smode}",
            )
            out_slabs, tel = eng.execute(slabs)
            pot_ooc = morton_leaf_slabs_to_tree_order(out_slabs, meta)
            err = _rel_l2(pot_ooc, ref_far)
            max_rel = float(
                np.max(np.abs(pot_ooc - ref_far))
                / max(float(np.max(np.abs(ref_far))), 1e-30)
            )
            assert err < 1e-13, (
                f"{engine_kind} {kernel_type} L_cut={l_cut} {smode}: "
                f"rel_l2={err:.3e}"
            )
            assert max_rel < 1e-12, (
                f"{engine_kind} {kernel_type} L_cut={l_cut} {smode}: "
                f"max_rel={max_rel:.3e}"
            )
            assert tel.n_leaves_executed == 512
            assert tel.n_dofs_executed == 512 * (q**3)


def test_exact_fp64_parity_l4_full_tree_and_disk_memmap_list1(
    tmp_path: Path,
) -> None:
    """Verify < 1e-13 parity on full L=4 with disk memmap + List-1 fusion."""
    _, queue = _cl_ctx_queue()
    q, nlevels, order, tol = 2, 5, 6, 1e-6  # L = 4, 4,096 leaves, 32,768 DOFs
    tree, f_np, src_w = _build_3d_uniform_problem(queue, q=q, nlevels=nlevels)

    in_core = make_exp_m2l_solver(
        queue,
        tree,
        quad_order=q,
        order=order,
        tol=tol,
        kernel_type="laplace",
        precision="fp64",
        pde_conforming=False,
        use_merge_shift=False,
        backend="loopty-c",
    )
    ref_far = np.asarray(
        in_core.solve(src_w, f_np, exclude_list1=True), dtype=np.float64
    )
    slabs, meta = mesh_tree_to_morton_leaf_slabs(
        tree, in_core.geometry, src_w, q, queue=queue
    )
    assert slabs.shape == (4096, 8)

    # Deterministic 27-offset List-1 coupling matrices for exact full-FMM check
    rng = np.random.default_rng(2026)
    l1_mats: dict[tuple[int, ...], np.ndarray] = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                scale = 0.05 / (1.0 + dx * dx + dy * dy + dz * dz)
                l1_mats[(dx, dy, dz)] = np.ascontiguousarray(
                    scale * rng.standard_normal((q**3, q**3)), dtype=np.float64
                )

    # Exact in-core List-1 reference on the full 16x16x16 grid
    all_keys = np.arange(4096, dtype=np.int64)
    all_coords = decode_morton_level_i64(all_keys, 3, level=4)
    grid_idx = np.empty((16, 16, 16), dtype=np.int32)
    grid_idx[all_coords[:, 0], all_coords[:, 1], all_coords[:, 2]] = np.arange(
        4096, dtype=np.int32
    )
    ref_l1_slabs = np.zeros_like(slabs)
    for (dx, dy, dz), mat in l1_mats.items():
        # off = c_t - c_s -> c_s = c_t - off
        cs = all_coords - np.array([[dx, dy, dz]], dtype=np.int64)
        valid = np.all((cs >= 0) & (cs < 16), axis=1)
        t_v = np.flatnonzero(valid)
        s_v = grid_idx[cs[t_v, 0], cs[t_v, 1], cs[t_v, 2]]
        ref_l1_slabs[t_v] += slabs[s_v] @ mat.T
    ref_total = ref_far + morton_leaf_slabs_to_tree_order(ref_l1_slabs, meta)

    # Back inputs and outputs by disk np.memmap + L_cut=2 (64 super-boxes of 4^3)
    src_mm = MemmapSourceProvider(
        tmp_path / "src_l4.dat", slabs.shape, np.float64, mode="w+"
    )
    src_mm.array[:] = slabs
    src_mm.flush()
    out_mm = MemmapOutputSink(tmp_path / "out_l4.dat", slabs.shape, np.float64)

    plan = plan_hierarchical_ooc_fmm(
        3, 5, q, order=order, l_cut=2, storage_mode="memmap"
    )
    eng = HierarchicalOOCFMMEngine(
        plan,
        engine_kind="exp_m2l",
        kernel_type="laplace",
        tol=tol,
        root_extent=2.0,
        slab_dir=tmp_path / "slabs_l4",
        list1_table_matrices=l1_mats,
    )
    out_arr, tel = eng.execute(src_mm, out_mm)
    assert isinstance(out_arr, np.memmap)
    pot_ooc = morton_leaf_slabs_to_tree_order(np.asarray(out_arr), meta)
    assert _rel_l2(pot_ooc, ref_total) < 1e-13
    assert tel.n_super_boxes_executed == 64
    assert tel.n_leaves_executed == 4096


# ---------------------------------------------------------------------------
# 2. Constant-Memory & int64 1B / 10B / 100B / 1.074T DOF Planning & Execution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("max_level", "expected_leaves", "expected_dofs"),
    [
        (7, 8**7, (8**7) * 1000),  # 2.097B DOFs
        (8, 8**8, (8**8) * 1000),  # 16.78B DOFs
        (9, 8**9, (8**9) * 1000),  # 134.2B DOFs
        (10, 8**10, (8**10) * 1000),  # 1.074T DOFs (1,073,741,824,000)
    ],
)
def test_planner_1b_to_1t_dof_strict_constant_memory(
    max_level: int,
    expected_leaves: int,
    expected_dofs: int,
) -> None:
    """Verify planner across 1B, 10B, 100B, and 1.074T DOFs with memory caps."""
    vram_cap = 4 * 1024 * 1024 * 1024  # 4 GiB GPU VRAM budget
    host_cap = 8 * 1024 * 1024 * 1024  # 8 GiB Host RAM budget
    coarse_cap = 512 * 1024 * 1024  # < 512 MiB coarse tree

    plan = plan_hierarchical_ooc_fmm(
        dim=3,
        nlevels=max_level + 1,
        q=10,
        order=12,
        dtype=np.float64,
        vram_budget_bytes=vram_cap,
        host_ram_budget_bytes=host_cap,
        coarse_tree_ram_cap_bytes=coarse_cap,
        raise_on_infeasible=True,
    )
    assert plan.feasible
    assert plan.total_leaves == expected_leaves
    assert plan.total_dofs == expected_dofs
    assert plan.max_morton_key == expected_leaves - 1
    assert plan.coarse_tree_bytes <= coarse_cap
    assert plan.peak_ring_vram_bytes <= vram_cap
    assert plan.peak_ring_vram_bytes + plan.halo_cache_budget_bytes <= vram_cap
    assert plan.peak_host_ram_bytes <= host_cap
    assert plan.vram_utilization_ratio >= 0.50
    assert plan.requires_int64_dofs is (expected_dofs > INT32_MAX)
    assert plan.list2_fine_halo_thickness == 3
    assert plan.list1_halo_thickness == 1
    assert plan.list2_cut_collar_superboxes in (1, 2)
    assert (
        plan.brick_leaves + int(plan.brick_leaves * plan.list2_halo_ratio)
        < INT32_MAX
    )

    if max_level == 10:
        assert plan.total_leaves == 1_073_741_824
        assert plan.total_dofs == 1_073_741_824_000
        assert plan.total_dofs > 10**12
        assert plan.full_problem_bytes > (1 << 44)
        assert plan.vram_reduction_ratio > 5_000.0
        # Verify int64 super-box leaf range at high super-box index (> 2^29)
        s_hi = plan.n_super_boxes - 1
        l0, l1 = morton_superbox_leaf_range_i64(
            s_hi, level=10, l_cut=plan.l_cut, dim=3
        )
        assert l1 == 1_073_741_824
        assert l0 * plan.dofs_per_box > (1 << 39)


def test_real_1t_dof_multi_brick_window_execution_and_exactness() -> None:
    """Execute a real multi-brick window of the 1.074T-DOF (L=10, q=10) tree!"""
    # L=10, q=10 -> 1,073,741,824 leaves, 1,073,741,824,000 DOFs (> 2^40!)
    # Use l_cut=4 (4,096 super-boxes, coarse tree = 4,681 boxes ~ 5.8 MiB)
    # and brick_side=4 (64 leaves = 64,000 DOFs per brick) so multi-brick
    # Pass 1 + Pass 2 + Pass 3 executes cleanly in seconds with strict O(1) RAM!
    plan = plan_hierarchical_ooc_fmm(
        dim=3,
        nlevels=11,
        q=10,
        order=6,
        dtype=np.float64,
        vram_budget_bytes=512 * 1024 * 1024,
        host_ram_budget_bytes=2 * 1024 * 1024 * 1024,
        l_cut=4,
        brick_side=4,
        storage_mode="recompute_collar",
        raise_on_infeasible=True,
    )
    assert plan.total_dofs == 1_073_741_824_000
    assert plan.coarse_tree_bytes < 64 * 1024 * 1024
    assert plan.brick_level == 8  # 10 - log2(4) = 8 -> 8^8 = 16,777,216 bricks

    def _procedural_src(
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
        root_extent: float,
        quad_order: int,
    ) -> np.ndarray:
        """Deterministic smooth source field indexed by int64 global Morton keys."""
        b_l = root_extent * (0.5**level)
        centers = -0.5 * root_extent + (coords.astype(np.float64) + 0.5) * b_l
        r2 = np.sum(centers * centers, axis=1)
        amp = np.exp(-3.0 * r2) * (1.0 + 0.1 * (morton_keys & 7).astype(np.float64))
        n_q = quad_order**3
        # Smooth intra-box polynomial variation
        xi = np.linspace(-0.5, 0.5, n_q, dtype=np.float64)
        return np.ascontiguousarray(amp[:, None] * (1.0 + 0.05 * xi[None, :]))

    provider = ProceduralSourceProvider(
        _procedural_src, root_extent=2.0, quad_order=10, dtype=np.float64
    )
    sink = ReducingOutputSink(keep_samples=True)

    # Pick high-index interior bricks whose global DOF offsets exceed 2**39 / 2**40!
    # At brick_level=8, brick index 12,000,000 has leaf offset 12,000,000 * 64
    # = 768,000,000 and global DOF offset 768,000,000,000 (> 2**39)!
    # Brick 16,700,000 has global DOF offset 1,068,800,000,000 (1.069T, > 2**39.9)!
    target_bricks = [12_000_000, 16_700_000]
    eng = HierarchicalOOCFMMEngine(
        plan,
        engine_kind="exp_m2l",
        kernel_type="laplace",
        tol=1e-6,
        root_extent=2.0,
    )
    summary, tel = eng.execute_brick_window(
        target_bricks, provider, sink, run_coarse_solve=True
    )

    assert summary["n_leaves_written"] == 2 * 64
    assert summary["n_dofs_written"] == 2 * 64_000
    assert summary["max_morton_key"] >= 16_700_000 * 64
    assert summary["max_morton_key"] * 1000 > (1 << 39)
    assert np.isfinite(summary["l2_norm"]) and summary["l2_norm"] > 0.0
    assert tel.mdof_per_sec > 0.0
    # Strict O(1) RSS check: cold first execution (which may trigger one-time
    # lazy imports and Loopty/Loopy kernel compilation depending on xdist worker
    # ordering) must stay well under 1 GiB, and a warm repeat execution must
    # stay strictly under 128 MiB on the 1.074T-DOF (~17 TiB) tree.
    assert tel.rss_delta_bytes < 1024 * 1024 * 1024
    _, tel_warm = eng.execute_brick_window(
        target_bricks, provider, ReducingOutputSink(keep_samples=False),
        run_coarse_solve=True,
    )
    assert tel_warm.rss_delta_bytes < 128 * 1024 * 1024

    # Independently verify exact algebraic L2L+M2L+L2P on the high-offset brick!
    # Check deterministic reproducibility: re-running single brick window matches
    # the exact same multipole/local math (verifying zero int32 truncation!).
    b_hi = target_bricks[1]
    b_coord = decode_morton_level_i64(
        np.array([b_hi], dtype=np.int64), 3, level=plan.brick_level
    )[0]
    leaf_coords, leaf_keys = _level_coords_in_superbox(
        b_coord, level=10, l_cut=plan.brick_level, dim=3
    )
    # Verify exact int64 Morton key roundtrip at L=10 (> 10^9)
    assert np.array_equal(
        encode_morton_level_i64(leaf_coords, 3, level=10), leaf_keys
    )
    assert int(leaf_keys[0]) == b_hi * 64
    assert int(leaf_keys[0]) in sink.samples

    # Independent direct verification of leaf-level M2L + L2P on brick b_hi
    ops = _HierarchicalLevelOperators(
        engine_kind="exp_m2l",
        dim=3,
        kernel_type="laplace",
        kappa=0.0,
        order=6,
        tol=1e-6,
        root_extent=2.0,
        quad_order=10,
        dtype=np.dtype(np.float64),
        use_native_c=False,
    )
    own_src = provider.read_leaves(leaf_coords, leaf_keys, 10)
    own_mp = ops.apply_p2m(own_src, 10)
    halo_coords, halo_keys = _halo_coords_at_level(
        b_coord, level=10, l_cut=plan.brick_level, dim=3, reach=3
    )
    halo_src = provider.read_leaves(halo_coords, halo_keys, 10)
    halo_mp = ops.apply_p2m(halo_src, 10)
    src_c = np.concatenate([leaf_coords, halo_coords], axis=0)
    src_m = np.concatenate([own_mp, halo_mp], axis=0)
    loc_ref = np.zeros((64, ops.n_modes), dtype=np.float64)
    # Include level-9 M2L->L2L contribution inside brick b_hi
    mp_l9 = ops.apply_m2m_uniform_morton(own_mp, 10)
    c_l9, _ = _level_coords_in_superbox(
        b_coord, level=9, l_cut=plan.brick_level, dim=3
    )
    loc_l9 = np.zeros((8, ops.n_modes), dtype=np.float64)
    ops.apply_m2l_brick(
        mp_l9,
        _build_brick_list2_cone_csrs(c_l9, c_l9, dim=3, level=9),
        loc_l9,
        9,
    )
    loc_ref += ops.apply_l2l_uniform_morton(loc_l9, 10)
    ops.apply_m2l_brick(
        src_m,
        _build_brick_list2_cone_csrs(leaf_coords, src_c, dim=3, level=10),
        loc_ref,
        10,
    )
    # Re-run single brick with run_coarse_solve=False to verify exact match
    sink_single = ReducingOutputSink(keep_samples=True)
    eng.execute_brick_window([b_hi], provider, sink_single, run_coarse_solve=False)
    pot_ref = ops.apply_l2p(loc_ref, 10)
    assert _rel_l2(sink_single.samples[int(leaf_keys[0])], pot_ref) < 1e-13


def test_planner_infeasible_budget_raises_vram_budget_exceeded() -> None:
    """Verify strict VRAMBudgetExceeded when budget cannot fit even brick_side=1."""
    with pytest.raises(VRAMBudgetExceeded):
        plan_hierarchical_ooc_fmm(
            dim=3,
            nlevels=6,
            q=10,
            order=12,
            vram_budget_bytes=1024,  # impossibly small
            host_ram_budget_bytes=1024 * 1024,
            operator_bytes=2048,
            raise_on_infeasible=True,
        )


# ---------------------------------------------------------------------------
# 3. 64-bit int64 Morton (L<=21 3D, L<=31 2D) & int64 CSR / Chunk-Local int32
# ---------------------------------------------------------------------------


def test_int64_morton_roundtrip_max_levels_2d_and_3d() -> None:
    """Verify exact int64 Morton round-trip up to L=21 in 3D and L=31 in 2D."""
    rng = np.random.default_rng(15)

    # 3D at L = 21 (max coord = 2**21 - 1, max key = 2**63 - 1!)
    max3 = (1 << MAX_MORTON_LEVEL_3D) - 1
    coords_3d = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [max3, max3, max3],
            [max3, 0, max3 // 2],
            *rng.integers(0, max3 + 1, size=(64, 3), dtype=np.int64).tolist(),
        ],
        dtype=np.int64,
    )
    keys_3d = encode_morton_level_i64(coords_3d, 3, level=MAX_MORTON_LEVEL_3D)
    assert keys_3d.dtype == np.dtype(np.int64)
    assert int(keys_3d.min()) == 0
    assert int(keys_3d[4]) == (1 << 63) - 1
    decoded_3d = decode_morton_level_i64(keys_3d, 3, level=MAX_MORTON_LEVEL_3D)
    assert np.array_equal(decoded_3d, coords_3d)

    # 2D at L = 31 (max coord = 2**31 - 1, max key = 2**62 - 1!)
    max2 = (1 << MAX_MORTON_LEVEL_2D) - 1
    coords_2d = np.array(
        [
            [0, 0],
            [max2, max2],
            [max2, 0],
            [0, max2],
            *rng.integers(0, max2 + 1, size=(64, 2), dtype=np.int64).tolist(),
        ],
        dtype=np.int64,
    )
    keys_2d = encode_morton_level_i64(coords_2d, 2, level=MAX_MORTON_LEVEL_2D)
    assert keys_2d.dtype == np.dtype(np.int64)
    assert int(keys_2d[1]) == (1 << 62) - 1
    decoded_2d = decode_morton_level_i64(keys_2d, 2, level=MAX_MORTON_LEVEL_2D)
    assert np.array_equal(decoded_2d, coords_2d)

    # Out-of-range level guards
    with pytest.raises(ValueError, match="out of int64 Morton range"):
        encode_morton_level_i64(np.zeros((1, 3), dtype=np.int64), 3, level=22)
    with pytest.raises(ValueError, match="out of int64 Morton range"):
        encode_morton_level_i64(np.zeros((1, 2), dtype=np.int64), 2, level=32)


def test_int64_csr_helpers_and_chunk_local_i32_remapping_and_overflow() -> None:
    """Verify int64 row_ptr, polymorphic col_idx, >2**40 remapping & overflow."""
    # 1. row_ptr always int64 + validation
    rp_i32 = np.array([0, 3, 7, 10], dtype=np.int32)
    rp_i64 = normalize_csr_row_ptr_i64(rp_i32)
    assert rp_i64.dtype == np.dtype(np.int64)
    assert np.array_equal(rp_i64, [0, 3, 7, 10])
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        normalize_csr_row_ptr_i64([0, 5, 3])

    # 2. Polymorphic col_idx dtype boundary
    assert select_col_idx_dtype(0) == np.dtype(np.int32)
    assert select_col_idx_dtype(INT32_MAX) == np.dtype(np.int32)
    assert select_col_idx_dtype(INT32_MAX + 1) == np.dtype(np.int64)
    assert select_col_idx_dtype(1_073_741_824_000) == np.dtype(np.int64)

    c_small = normalize_csr_col_idx([0, 4, 100], n_entries=1000)
    assert c_small.dtype == np.dtype(np.int32)
    c_huge = normalize_csr_col_idx(
        np.array([1 << 40, (1 << 40) + 5], dtype=np.int64)
    )
    assert c_huge.dtype == np.dtype(np.int64)

    # 3. Chunk-local int32 remapping at global IDs > 2**40 (1T+ scale!)
    base = np.int64(1_073_741_824_000)  # > 1 trillion!
    owned_g = np.array([base + 10, base + 20, base + 30], dtype=np.int64)
    halo_g = np.array([base + 5, base + 99], dtype=np.int64)
    row_ptr_chunk = np.array([0, 2, 4, 6], dtype=np.int64)
    col_idx_chunk = np.array(
        [base + 10, base + 5, base + 20, base + 30, base + 99, base + 10],
        dtype=np.int64,
    )
    local_csr = remap_chunk_csr_to_local_i32(
        row_ptr_chunk,
        col_idx_chunk,
        owned_g,
        halo_g,
        row_slice_is_owned=True,
    )
    assert isinstance(local_csr, ChunkLocalCSR)
    assert local_csr.row_ptr.dtype == np.dtype(np.int64)
    assert local_csr.row_ptr_i32.dtype == np.dtype(np.int32)
    assert local_csr.col_idx.dtype == np.dtype(np.int32)
    assert local_csr.n_owned == 3
    assert local_csr.n_halo == 2
    assert local_csr.nnz == 6
    # owned_g -> [0, 1, 2], halo_g -> [3, 4]
    assert np.array_equal(local_csr.col_idx, [0, 3, 1, 2, 4, 0])

    # Auto-discovered halo mode (halo_global_ids=None)
    local_auto = remap_chunk_csr_to_local_i32(
        row_ptr_chunk,
        col_idx_chunk,
        owned_g,
        row_slice_is_owned=True,
    )
    assert np.array_equal(local_auto.halo_global_ids, halo_g)
    assert np.array_equal(local_auto.col_idx, [0, 3, 1, 2, 4, 0])

    # 4. Explicit OverflowError guard if single chunk nnz > INT32_MAX
    with pytest.raises(OverflowError, match="exceeds int32 capacity"):
        remap_chunk_csr_to_local_i32(
            np.array([0, INT32_MAX + 5], dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.array([base], dtype=np.int64),
            row_slice_is_owned=True,
        )


# ---------------------------------------------------------------------------
# 4. OpenCL 3-Queue Triple-Buffered Ring M2L Smoke & VRAM Cap Enforcement
# ---------------------------------------------------------------------------


def test_opencl_3queue_triple_buffered_m2l_ring_and_vram_cap() -> None:
    """Verify 3-queue OpenCL M2L ring obeys VRAM cap and reports overlap."""
    _, queue = _cl_ctx_queue()
    vram_budget = 256 * 1024 * 1024  # 256 MiB strict cap
    res = measure_opencl_m2l_ring_overlap(
        queue,
        brick_side=4,
        n_bricks=6,
        order=6,
        tol=1e-6,
        level=4,
        dtype=np.float64,
        vram_budget_bytes=vram_budget,
        n_ring_slots=3,
        pinned_staging=True,
    )
    assert res["n_bricks"] == 6
    assert res["n_owned_per_brick"] == 64
    assert res["peak_vram_bytes"] <= vram_budget
    assert res["wall_ms"] > 0.0
    assert res["compute_ms"] > 0.0
    assert res["overlap_eff"] > 0.0
    assert np.isfinite(res["bound_ratio"]) and res["bound_ratio"] > 0.0


# ---------------------------------------------------------------------------
# 5. Auto-VRAM Detection, Rectangular 2x-Step Bricks & HBM Halo LRU Cache
# ---------------------------------------------------------------------------


def test_auto_vram_detection_and_volta_vs_h200_rectangular_bricks_1t_dofs() -> None:
    """Verify auto-VRAM sizing and 2x-step bricks on 12 GiB Volta vs 141 GiB H200."""

    class _MockDevice:
        def __init__(self, mem_bytes: int) -> None:
            self.global_mem_size = mem_bytes

    class _MockQueue:
        def __init__(self, mem_bytes: int) -> None:
            self.device = _MockDevice(mem_bytes)

    gib = 1024 * 1024 * 1024
    # Fallback when no device/queue provided -> 8 GiB
    assert resolve_vram_budget_bytes("auto") == 8 * gib
    assert resolve_vram_budget_bytes(None) == 8 * gib
    # Auto-detect 80% of device.global_mem_size via device or queue
    assert resolve_vram_budget_bytes("auto", device=_MockDevice(12 * gib)) == int(
        0.80 * 12 * gib
    )
    assert resolve_vram_budget_bytes(None, queue=_MockQueue(141 * gib)) == int(
        0.80 * 141 * gib
    )

    # Baseline cubic-only (32^3) on 12 GiB Volta uses ~15.3% of 12 GiB HBM
    cubic_volta = plan_hierarchical_ooc_fmm(
        dim=3,
        nlevels=11,
        q=10,
        order=12,
        vram_budget_bytes="auto",
        device=_MockDevice(12 * gib),
        brick_side=32,
        raise_on_infeasible=True,
    )
    # Auto 2x-step rectangular brick on 12 GiB Volta (budget = 9.6 GiB)
    rect_volta = plan_hierarchical_ooc_fmm(
        dim=3,
        nlevels=11,
        q=10,
        order=12,
        vram_budget_bytes="auto",
        device=_MockDevice(12 * gib),
        raise_on_infeasible=True,
    )
    assert rect_volta.feasible
    assert rect_volta.vram_budget_bytes == int(0.80 * 12 * gib)
    assert rect_volta.brick_shape == (32, 64, 64)
    assert not rect_volta.is_cubic_brick
    assert rect_volta.brick_side == 32
    assert rect_volta.brick_leaves == 32 * 64 * 64
    # Ring utilization jumps from ~19% of budget (~15% HBM) to ~71% of budget
    assert cubic_volta.vram_utilization_ratio < 0.25
    assert 0.55 <= rect_volta.vram_utilization_ratio <= 0.85
    assert rect_volta.list2_halo_ratio < cubic_volta.list2_halo_ratio
    assert rect_volta.list2_halo_ratio < 0.46
    assert (
        rect_volta.peak_ring_vram_bytes + rect_volta.halo_cache_budget_bytes
        <= rect_volta.vram_budget_bytes
    )
    assert rect_volta.halo_cache_max_entries > 0

    # Auto 2x-step brick on 141 GiB H200 (budget = 112.8 GiB)
    h200_plan = plan_hierarchical_ooc_fmm(
        dim=3,
        nlevels=11,
        q=10,
        order=12,
        vram_budget_bytes="auto",
        queue=_MockQueue(141 * gib),
        raise_on_infeasible=True,
    )
    assert h200_plan.feasible
    assert h200_plan.vram_budget_bytes == int(0.80 * 141 * gib)
    assert h200_plan.brick_shape == (128, 128, 128)
    assert h200_plan.is_cubic_brick
    assert 0.60 <= h200_plan.vram_utilization_ratio <= 0.95
    # List-2 halo drops from 67.5% (32^3) down to ~14.8% (128^3)!
    assert h200_plan.list2_halo_ratio < 0.16
    assert (
        h200_plan.peak_ring_vram_bytes + h200_plan.halo_cache_budget_bytes
        <= h200_plan.vram_budget_bytes
    )
    assert h200_plan.halo_cache_budget_bytes > 0

    # Constrained 64 GiB host RAM on 141 GiB H200 steps by 2x to (64, 128, 128)
    h200_64g_host = plan_hierarchical_ooc_fmm(
        dim=3,
        nlevels=11,
        q=10,
        order=12,
        vram_budget_bytes="auto",
        host_ram_budget_bytes=64 * gib,
        device=_MockDevice(141 * gib),
        raise_on_infeasible=True,
    )
    assert h200_64g_host.brick_shape == (64, 128, 128)
    assert h200_64g_host.list2_halo_ratio < 0.22


def test_halo_lru_cache_eviction_and_strict_budget_invariant() -> None:
    """Verify HaloLRUCache strict byte cap, LRU eviction, and hit/saved stats."""
    disabled = HaloLRUCache(0)
    a0 = np.ones((8, 16), dtype=np.float64)
    assert not disabled.put((3, 0), a0)
    assert disabled.get((3, 0)) is None
    assert disabled.current_bytes == 0
    assert disabled.peak_bytes == 0

    slab_bytes = a0.nbytes
    cache = HaloLRUCache(2 * slab_bytes)
    assert cache.put((3, 0), a0)
    assert cache.put((3, 1), a0 * 2.0)
    assert cache.current_bytes == 2 * slab_bytes
    assert cache.peak_bytes == 2 * slab_bytes

    got0 = cache.get((3, 0))
    assert got0 is not None and np.all(got0 == 1.0)
    assert cache.hits == 1
    assert cache.bytes_saved == slab_bytes

    assert cache.put((3, 2), a0 * 3.0)
    assert cache.evictions == 1
    assert cache.current_bytes == 2 * slab_bytes
    assert cache.peak_bytes == 2 * slab_bytes
    assert cache.get((3, 1)) is None
    assert cache.get((3, 0)) is not None
    assert cache.get((3, 2)) is not None
    assert cache.hit_rate > 0.5

    big = np.ones((64, 16), dtype=np.float64)
    assert not cache.put((3, 99), big)
    assert cache.current_bytes <= cache.max_bytes
    assert cache.peak_bytes <= cache.max_bytes
    cache.clear()
    assert cache.current_bytes == 0


def test_exact_fp64_parity_rectangular_bricks_and_halo_lru_cache(
    tmp_path: Path,
) -> None:
    """Verify < 1e-13 FP64 parity for rectangular 2x-step bricks + HaloLRUCache."""
    _, queue = _cl_ctx_queue()
    q, nlevels, order, tol = 2, 5, 6, 1e-6  # L = 4, 16^3 = 4,096 leaves
    tree, f_np, src_w = _build_3d_uniform_problem(queue, q=q, nlevels=nlevels)

    in_core = make_exp_m2l_solver(
        queue,
        tree,
        quad_order=q,
        order=order,
        tol=tol,
        kernel_type="laplace",
        precision="fp64",
        pde_conforming=False,
        use_merge_shift=False,
        backend="loopty-c",
    )
    ref_far = np.asarray(
        in_core.solve(src_w, f_np, exclude_list1=True), dtype=np.float64
    )
    slabs, meta = mesh_tree_to_morton_leaf_slabs(
        tree, in_core.geometry, src_w, q, queue=queue
    )

    for smode in ("memmap", "recompute_collar"):
        plan = plan_hierarchical_ooc_fmm(
            dim=3,
            nlevels=nlevels,
            q=q,
            order=order,
            l_cut=1,
            brick_shape=(4, 4, 8),
            vram_budget_bytes=64 * 1024 * 1024,
            storage_mode=smode,
            raise_on_infeasible=True,
        )
        assert plan.brick_shape == (4, 4, 8)
        assert not plan.is_cubic_brick
        assert plan.n_total_bricks == 32
        assert plan.halo_cache_budget_bytes > 0
        assert (
            plan.peak_ring_vram_bytes + plan.halo_cache_budget_bytes
            <= plan.vram_budget_bytes
        )

        eng = HierarchicalOOCFMMEngine(
            plan,
            engine_kind="exp_m2l",
            kernel_type="laplace",
            tol=tol,
            root_extent=2.0,
            slab_dir=tmp_path / f"rect_4_4_8_{smode}",
            enable_halo_cache=True,
        )
        out_slabs, tel = eng.execute(slabs)
        pot_ooc = morton_leaf_slabs_to_tree_order(out_slabs, meta)
        err = _rel_l2(pot_ooc, ref_far)
        assert err < 1e-13, f"rect (4,4,8) {smode}: rel_l2={err:.3e}"
        assert tel.brick_shape == (4, 4, 8)
        assert tel.n_bricks_executed == 32
        assert tel.halo_cache_peak_bytes <= tel.halo_cache_budget_bytes
        assert tel.halo_cache_hits > 0
        assert tel.halo_cache_hit_rate > 0.50, (
            f"expected >50% Morton LRU hit rate, got {tel.halo_cache_hit_rate:.3f}"
        )
        assert tel.pcie_bytes_saved > 0

    plan_nc = plan_hierarchical_ooc_fmm(
        dim=3,
        nlevels=4,
        q=2,
        order=6,
        l_cut=1,
        brick_shape=(2, 2, 4),
        storage_mode="memmap",
        raise_on_infeasible=True,
    )
    tree3, f3, src3 = _build_3d_uniform_problem(queue, q=2, nlevels=4)
    ic3 = make_exp_m2l_solver(
        queue,
        tree3,
        quad_order=2,
        order=6,
        tol=1e-6,
        kernel_type="laplace",
        precision="fp64",
        pde_conforming=False,
        use_merge_shift=False,
        backend="loopty-c",
    )
    ref3 = np.asarray(ic3.solve(src3, f3, exclude_list1=True), dtype=np.float64)
    slabs3, meta3 = mesh_tree_to_morton_leaf_slabs(
        tree3, ic3.geometry, src3, 2, queue=queue
    )
    eng_nc = HierarchicalOOCFMMEngine(
        plan_nc,
        engine_kind="exp_m2l",
        kernel_type="laplace",
        tol=1e-6,
        root_extent=2.0,
        slab_dir=tmp_path / "rect_2_2_4_nocache",
        enable_halo_cache=False,
    )
    out3, tel3 = eng_nc.execute(slabs3)
    assert _rel_l2(morton_leaf_slabs_to_tree_order(out3, meta3), ref3) < 1e-13
    assert tel3.halo_cache_budget_bytes == 0
    assert tel3.halo_cache_peak_bytes == 0
    assert tel3.halo_cache_hits == 0
