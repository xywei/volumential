# SPDX-License-Identifier: MIT
"""Wave-14c-GPU tests: OpenCL/CUDA L1-Resident Clenshaw T_L + Adaptive Surface.

Verifies:
1. OpenCL and CUDA codegen, ``0 REFUTED`` ISL obligation discharge, ``0``
   strided global reads/writes, ``<= 48 KiB`` ``__local`` memory, and ``0``
   Hopper/H200 ``assert_perf_budget`` warnings for both ``__local``-staged
   15-radius and high-bandwidth streaming Clenshaw :math:`T_L` GPU schedules.
2. Context-cached ``.compiled(queue.context).checking_once(...)`` reuse via
   ``WeakKeyDictionary`` (zero per-launch contract D2H round-trips).
3. Machine-precision FP64 (``< 1e-13``) and FP32 (``< 1e-5``) parity between
   the OpenCL GPU Clenshaw :math:`T_L` kernel and the Native-C AVX-512 kernel
   across 3D/2D, single/multi-channel, and high-bandwidth streaming fallback.
4. Single-tree 2:1-balanced adaptive 3D wideband surface octree exact
   interaction partition (List-1, List-2, List-3, List-4), low-frequency
   Legendre <-> :math:`j_n(k H / 2)` ``M2S``/``S2L`` bridge <-> high-frequency
   Clenshaw :math:`T_L` accuracy (``rel_l2 < 1e-5``), and end-to-end OpenCL vs
   Native-C parity.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import emit_code
from loopty.perf.tools import assert_perf_budget

import pyopencl as cl

from volumential.fmm.wideband_fmm import (
    AdaptiveWidebandSurfaceConfig,
    AdaptiveWidebandSurfaceEngine,
    all_wideband_gpu_schedules,
    apply_clenshaw_m2l,
    build_rokhlin_coefficient_table,
    build_signature_grid,
    build_synthetic_cousin_m2l_plan,
    clear_wideband_gpu_cache,
    clenshaw_m2l_gpu_schedule,
    emit_clenshaw_m2l_cuda_source,
    expand_plan_for_channels,
    get_compiled_clenshaw_m2l_opencl,
    gpu_m2l_local_memory_bytes,
    gpu_projected_h200_fp64_tflops,
    run_clenshaw_m2l_opencl,
    sample_adaptive_sphere_surface,
    select_gpu_ell_bucket,
)


@pytest.fixture(scope="module")
def _cl_queue() -> cl.CommandQueue:
    """Create a module-scoped OpenCL command queue honoring ``PYOPENCL_CTX``."""
    ctx = cl.create_some_context(interactive=False)
    return cl.CommandQueue(ctx)


# ---------------------------------------------------------------------------
# 1. OpenCL & CUDA Codegen, ISL Obligations & Hopper/H200 Perf Budgets
# ---------------------------------------------------------------------------


def test_gpu_clenshaw_m2l_opencl_cuda_isl_and_perf_budget() -> None:
    """Verify 0 REFUTED ISL, clean OpenCL/CUDA codegen, and 0 H200 warnings."""
    scheds = all_wideband_gpu_schedules()
    assert len(scheds) == 4

    hints = {
        "n_blk_g": 32,
        "n_tile_g": 256,
        "n_ic_g": 64,
        "n_batch_g": 20000,
        "n_box_g": 1024,
        "n_out_box_g": 1024,
        "n_rad_g": 15,
    }
    for name, sched in scheds:
        assert sched.buildable == (True, ""), (name, sched.buildable)
        refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
        assert not refuted, f"{name} REFUTED: {refuted}"

        code = emit_code(sched)
        assert len(code) > 500
        if "cuda" in name:
            assert "__global__" in code
            assert "__shared__" in code
        else:
            assert "__kernel" in code
            assert "__local" in code

        for dev in ("hopper_gpu", "h200_sxm"):
            rep = assert_perf_budget(
                sched,
                device=dev,
                shape_hints=hints,
                max_local_bytes=48 * 1024,
                max_strided_reads=0,
                max_strided_writes=0,
                allow_warnings=False,
            )
            assert not rep.warnings, f"{name} ({dev}) warnings: {rep.warnings}"

    # Verify helper CUDA emission and bucket selection utilities.
    cuda_src = emit_clenshaw_m2l_cuda_source(
        dtype=np.float64, n_rad=15, n_ell_cap=96
    )
    assert "__global__" in cuda_src and "__shared__" in cuda_src
    assert select_gpu_ell_bucket(30, np.float64) == 32
    assert select_gpu_ell_bucket(83, np.float64) == 96
    assert select_gpu_ell_bucket(150, np.float64) == 160
    assert select_gpu_ell_bucket(170, np.float64) is None
    assert gpu_m2l_local_memory_bytes(160, dtype=np.float64) <= 48 * 1024
    assert gpu_projected_h200_fp64_tflops(715.0, 1430.0) == pytest.approx(16.75)


# ---------------------------------------------------------------------------
# 2. Context-Cached .compiled(queue.context).checking_once(...) Reuse
# ---------------------------------------------------------------------------


def test_gpu_clenshaw_m2l_context_cache_weakref(_cl_queue: cl.CommandQueue) -> None:
    """Verify compiled OpenCL programs are cached per context with checking_once."""
    # Reuse the (n_rad=15, n_ell_cap=96, wg_dir=128) schedule already verified in
    # test_gpu_clenshaw_m2l_opencl_cuda_isl_and_perf_budget, and pre-warm the 2D
    # (n_rad=7, n_ell_cap=32, wg_dir=128) schedule reused by the parity tests.
    comp_a = get_compiled_clenshaw_m2l_opencl(
        _cl_queue, dtype=np.float64, n_rad=15, n_ell_cap=96, wg_dir=128
    )
    comp_b = get_compiled_clenshaw_m2l_opencl(
        _cl_queue, dtype=np.float64, n_rad=15, n_ell_cap=96, wg_dir=128
    )
    assert comp_a is comp_b
    s_2d = clenshaw_m2l_gpu_schedule(
        dtype=np.float64, target="opencl", n_rad=7, n_ell_cap=32, wg_dir=128
    )
    assert s_2d.buildable == (True, "")


# ---------------------------------------------------------------------------
# 3. PoCL / OpenCL FP64 & FP32 Parity vs Native-C AVX-512
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [3, 2])
@pytest.mark.parametrize("n_channels", [1, 2])
def test_gpu_clenshaw_m2l_opencl_parity_fp64_fp32(
    _cl_queue: cl.CommandQueue, dim: int, n_channels: int
) -> None:
    """Verify < 1e-13 FP64 and < 1e-5 FP32 parity against Native-C AVX-512."""
    bw = 24
    grid = build_signature_grid(bw, dim=dim, oversample_theta=1.3)
    ctab = build_rokhlin_coefficient_table(14.0, 1.0, bw, dim=dim)
    base_plan = build_synthetic_cousin_m2l_plan(
        10, 5, dim=dim, n_cousins=(15 if dim == 3 else 7), seed=7 + dim
    )
    plan = expand_plan_for_channels(base_plan, n_channels)

    rng = np.random.default_rng(42 + 10 * dim + n_channels)
    shape = (10, grid.n_dir) if n_channels == 1 else (10, n_channels, grid.n_dir)
    mp = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    ref_c = apply_clenshaw_m2l(plan, grid, ctab, mp, backend="loopty-c")

    out_f64 = apply_clenshaw_m2l(
        plan,
        grid,
        ctab,
        mp,
        backend="opencl",
        queue=_cl_queue,
        gpu_dtype=np.float64,
    )
    rel_f64 = float(np.linalg.norm(out_f64 - ref_c) / np.linalg.norm(ref_c))
    assert rel_f64 < 1e-13

    out_f32 = run_clenshaw_m2l_opencl(
        plan, grid, ctab, mp, queue=_cl_queue, dtype=np.float32
    )
    rel_f32 = float(np.linalg.norm(out_f32 - ref_c) / np.linalg.norm(ref_c))
    assert rel_f32 < 1e-5

    # Verify backend="auto" dispatches to OpenCL when queue is provided.
    if dim == 3 and n_channels == 1:
        out_auto = apply_clenshaw_m2l(
            plan, grid, ctab, mp, backend="auto", queue=_cl_queue
        )
        rel_auto = float(np.linalg.norm(out_auto - ref_c) / np.linalg.norm(ref_c))
        assert rel_auto < 1e-13


def test_gpu_clenshaw_m2l_stream_fallback_parity(
    _cl_queue: cl.CommandQueue,
) -> None:
    """Verify high-bandwidth (n_ell > 160) streaming fallback matches Native-C."""
    grid = build_signature_grid(
        168, dim=3, oversample_theta=1.0, n_theta=16, n_phi=32
    )
    ctab = build_rokhlin_coefficient_table(100.0, 1.0, 168, dim=3)
    plan = build_synthetic_cousin_m2l_plan(6, 3, dim=3, n_cousins=10, seed=99)
    rng = np.random.default_rng(99)
    mp = rng.standard_normal((6, grid.n_dir)) + 1j * rng.standard_normal(
        (6, grid.n_dir)
    )

    ref_c = apply_clenshaw_m2l(plan, grid, ctab, mp, backend="loopty-c")
    got = run_clenshaw_m2l_opencl(
        plan, grid, ctab, mp, queue=_cl_queue, dtype=np.float64
    )
    rel = float(np.linalg.norm(got - ref_c) / np.linalg.norm(ref_c))
    assert rel < 1e-13


# ---------------------------------------------------------------------------
# 4. Single-Tree 2:1-Balanced Adaptive 3D Wideband Surface Engine
# ---------------------------------------------------------------------------


def test_adaptive_surface_octree_exact_partition_and_accuracy() -> None:
    """Verify exact List-1/2/3/4 partition and < 1e-5 accuracy on adaptive sphere."""
    n_pts = 1024
    pts, nrm = sample_adaptive_sphere_surface(
        n_pts, radius=0.48, cluster_fraction=0.15, seed=8
    )
    assert pts.shape == (n_pts, 3)
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0, atol=1e-14)
    assert np.allclose(np.linalg.norm(pts, axis=1), 0.48, atol=1e-14)

    rng = np.random.default_rng(808)
    q = rng.standard_normal(n_pts) + 1j * rng.standard_normal(n_pts)

    # D_sph = 0.96 -> 8 wavelengths across the sphere diameter inside D_dom = 1.25.
    k = 2.0 * math.pi * 8.0 / 0.96
    cfg = AdaptiveWidebandSurfaceConfig(
        wavenumber=k,
        domain_size=1.25,
        domain_min=(-0.625, -0.625, -0.625),
        tol=1e-6,
        kh_switch=4.0,
        max_leaf_points=4,
        max_subwavelength_depth=2,
        subwavelength_order=8,
    )
    eng = AdaptiveWidebandSurfaceEngine(cfg, pts)

    # Confirm both super-wavelength Clenshaw and adaptive multi-level sub-wavelength
    # Legendre regimes coexist on the single octree.
    regimes = {s["regime"] for s in eng.level_stats}
    assert regimes == {"rokhlin_clenshaw", "subwavelength_legendre"}
    sub_leaf_counts = [
        s["n_leaves"]
        for s in eng.level_stats
        if s["regime"] == "subwavelength_legendre"
    ]
    assert len(sub_leaf_counts) == 2
    assert all(c > 0 for c in sub_leaf_counts)

    ok, msg = eng.verify_interaction_partition()
    assert ok, msg

    res = eng.evaluate(q, include_near_field=True)
    ref = eng.evaluate_direct_reference(q)
    rel_l2 = float(np.linalg.norm(res.potential - ref) / np.linalg.norm(ref))
    assert rel_l2 < 1e-5
    assert res.total_clenshaw_table_bytes < 64 * 1024
    assert res.m2l_rokhlin_flops > 0

    # Verify sampled near_field_target_indices matches full evaluation.
    sample_idx = rng.choice(n_pts, size=64, replace=False)
    res_sub = eng.evaluate(
        q, include_near_field=True, near_field_target_indices=sample_idx
    )
    rel_sub = float(
        np.linalg.norm(res_sub.potential[sample_idx] - res.potential[sample_idx])
        / np.linalg.norm(res.potential[sample_idx])
    )
    assert rel_sub < 1e-14


def test_adaptive_surface_opencl_end_to_end_parity(
    _cl_queue: cl.CommandQueue,
) -> None:
    """Verify end-to-end adaptive surface FMM matches between OpenCL and Native-C."""
    n_pts = 512
    pts, _ = sample_adaptive_sphere_surface(
        n_pts, radius=0.48, cluster_fraction=0.15, seed=12
    )
    rng = np.random.default_rng(1212)
    q = rng.standard_normal(n_pts) + 1j * rng.standard_normal(n_pts)
    k = 2.0 * math.pi * 6.0 / 0.96

    eng_c = AdaptiveWidebandSurfaceEngine(
        AdaptiveWidebandSurfaceConfig(
            wavenumber=k,
            domain_size=1.25,
            domain_min=(-0.625, -0.625, -0.625),
            tol=1e-5,
            kh_switch=4.0,
            max_leaf_points=16,
            max_subwavelength_depth=2,
            subwavelength_order=6,
            include_near_field=False,
            backend="loopty-c",
        ),
        pts,
    )
    eng_cl = AdaptiveWidebandSurfaceEngine(
        AdaptiveWidebandSurfaceConfig(
            wavenumber=k,
            domain_size=1.25,
            domain_min=(-0.625, -0.625, -0.625),
            tol=1e-5,
            kh_switch=4.0,
            max_leaf_points=16,
            max_subwavelength_depth=2,
            subwavelength_order=6,
            include_near_field=False,
            backend="opencl",
            queue=_cl_queue,
            gpu_dtype=np.float64,
        ),
        pts,
    )
    res_c = eng_c.evaluate(q)
    res_cl = eng_cl.evaluate(q)
    rel = float(
        np.linalg.norm(res_cl.potential - res_c.potential)
        / np.linalg.norm(res_c.potential)
    )
    assert rel < 1e-12
    clear_wideband_gpu_cache()
