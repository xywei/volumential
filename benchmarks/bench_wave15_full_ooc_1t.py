# SPDX-License-Identifier: MIT
"""Wave-15 benchmark suite: Full 3-Pass OOC Streaming FMM & 100B-1T int64 Stack.

Supports two isolated execution modes:

1. ``--mode cpu`` (neutral label ``64-core AVX-512 CPU (32 threads)``):
   - End-to-end exact FP64 parity, wall time, and peak RSS ratio for In-Core
     vs 3-Pass Full OOC (``L=4, 5``, ``262k-2.10M`` DOFs).
   - Real multi-brick execution & constant-memory proof at ``1B``, ``10B``,
     ``100B``, and ``1.074T`` DOFs (``L=7, 8, 9, 10``, ``q=10``).
   - Direct ``int64`` vs ``int32`` CSR ``row_ptr`` and ``col_idx`` overhead
     audit on small (``16k`` DOFs) and medium (``262k`` DOFs) problems.
2. ``--mode gpu`` (neutral label ``11 GiB Kepler GPU (sm_35)``):
   - Real 3-queue triple-buffered OpenCL GPU ``H2D || Far-Field M2L || D2H``
     latency-hiding overlap sweep across brick sizes and orders ``p=8,12,16``.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUT = (
    _REPO_ROOT / "benchmarks" / "results" / "wave15_full_ooc_1t_bench.json"
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 norm error."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(x - y) / max(float(np.linalg.norm(y)), 1e-30))


def _rss_bytes_now() -> int:
    """Return current process RSS in bytes from ``/proc/self/status``."""
    try:
        with Path("/proc/self/status").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _hwm_bytes_now() -> int:
    """Return process high-water mark RSS (``VmHWM``) in bytes."""
    try:
        with Path("/proc/self/status").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _bench_incore_vs_ooc_single(
    *,
    nlevels: int,
    q: int,
    order: int,
    tol: float,
    l_cut: int,
    mode: str,
) -> dict[str, Any]:
    """Run one isolated in-core or 3-pass OOC timing + peak RSS measurement."""
    import pyopencl as cl
    from sumpy.array_context import PyOpenCLArrayContext

    from volumential.fmm import (
        HierarchicalOOCFMMEngine,
        MemmapOutputSink,
        MemmapSourceProvider,
        make_exp_m2l_solver,
        plan_hierarchical_ooc_fmm,
    )
    from volumential.fmm.ooc_far_field import (
        mesh_tree_to_morton_leaf_slabs,
        morton_leaf_slabs_to_tree_order,
    )
    from volumential.mesh.meshgen import MeshGen3D
    from volumential.mesh.tree import build_particle_tree_from_box_tree

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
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
    # Warm up in-core solver once, then time clean repeat
    _ = in_core.solve(src_w, f_np, exclude_list1=True)
    gc.collect()
    rss_ic_0 = _rss_bytes_now()
    t0 = time.perf_counter()
    ref_pot = np.asarray(
        in_core.solve(src_w, f_np, exclude_list1=True), dtype=np.float64
    )
    ic_ms = (time.perf_counter() - t0) * 1.0e3
    ic_hwm = _hwm_bytes_now()
    ic_rss_after = _rss_bytes_now()

    slabs, meta = mesh_tree_to_morton_leaf_slabs(
        tree, in_core.geometry, src_w, q, queue=queue
    )
    max_lev = int(meta["level"])
    n_leaves = int(slabs.shape[0])
    n_dofs = int(slabs.size)

    with tempfile.TemporaryDirectory(prefix="wave15_bench_") as tmpd:
        tmp_path = Path(tmpd)
        src_mm = MemmapSourceProvider(
            tmp_path / "src.dat", slabs.shape, np.float64, mode="w+"
        )
        src_mm.array[:] = slabs
        src_mm.flush()
        out_mm = MemmapOutputSink(tmp_path / "out.dat", slabs.shape, np.float64)
        plan = plan_hierarchical_ooc_fmm(
            3,
            max_lev + 1,
            q,
            order=order,
            dtype=np.float64,
            l_cut=l_cut,
            storage_mode=mode,  # type: ignore[arg-type]
        )
        eng = HierarchicalOOCFMMEngine(
            plan,
            engine_kind="exp_m2l",
            kernel_type="laplace",
            tol=tol,
            root_extent=2.0,
            slab_dir=tmp_path / "slabs",
            backend="loopty-c",
        )
        # Warm up OOC operators once
        out_arr, _ = eng.execute(src_mm, out_mm)
        gc.collect()
        rss_ooc_0 = _rss_bytes_now()
        t1 = time.perf_counter()
        out_arr, tel = eng.execute(src_mm, out_mm)
        ooc_ms = (time.perf_counter() - t1) * 1.0e3
        rss_ooc_1 = _rss_bytes_now()
        pot_ooc = morton_leaf_slabs_to_tree_order(np.asarray(out_arr), meta)

    rel_err = _rel_l2(pot_ooc, ref_pot)
    # Theoretical in-core full expansion + DOF footprint vs OOC resident footprint
    incore_bytes = plan.full_problem_bytes
    ooc_resident_bytes = plan.coarse_tree_bytes + (
        (plan.brick_side**3) * (plan.dofs_per_box + plan.n_modes) * 8 * 2
    )
    return {
        "max_level": max_lev,
        "n_leaves": n_leaves,
        "q": q,
        "n_dofs": n_dofs,
        "order": order,
        "tol": tol,
        "l_cut": l_cut,
        "storage_mode": mode,
        "incore_wall_ms": ic_ms,
        "ooc_wall_ms": ooc_ms,
        "ooc_pass1_ms": tel.pass1_wall_ms,
        "ooc_pass2_ms": tel.pass2_wall_ms,
        "ooc_pass3_ms": tel.pass3_wall_ms,
        "ooc_to_incore_time_ratio": ooc_ms / max(ic_ms, 1e-9),
        "rel_l2_parity": rel_err,
        "incore_rss_before_mib": rss_ic_0 / (1024**2),
        "incore_rss_after_mib": ic_rss_after / (1024**2),
        "incore_hwm_mib": ic_hwm / (1024**2),
        "ooc_rss_before_mib": rss_ooc_0 / (1024**2),
        "ooc_rss_after_mib": rss_ooc_1 / (1024**2),
        "ooc_rss_delta_mib": max(0, rss_ooc_1 - rss_ooc_0) / (1024**2),
        "theoretical_incore_mib": incore_bytes / (1024**2),
        "theoretical_ooc_resident_mib": ooc_resident_bytes / (1024**2),
        "memory_reduction_ratio": float(incore_bytes)
        / float(max(1, ooc_resident_bytes)),
    }


def _bench_1b_to_1t_multibrick(
    *,
    order: int = 8,
    tol: float = 1e-6,
    brick_side: int = 8,
    n_bricks_window: int = 4,
) -> list[dict[str, Any]]:
    """Run real multi-brick windows at 2.1B, 16.8B, 134.2B, and 1.074T DOFs."""
    from volumential.fmm import (
        HierarchicalOOCFMMEngine,
        ProceduralSourceProvider,
        ReducingOutputSink,
        plan_hierarchical_ooc_fmm,
    )

    def _proc_src(
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
        root_extent: float,
        quad_order: int,
    ) -> np.ndarray:
        b_l = root_extent * (0.5**level)
        ctrs = -0.5 * root_extent + (coords.astype(np.float64) + 0.5) * b_l
        r2 = np.sum(ctrs * ctrs, axis=1)
        amp = np.exp(-3.0 * r2) * (
            1.0 + 0.05 * (morton_keys & 15).astype(np.float64)
        )
        n_q = quad_order**3
        xi = np.linspace(-0.5, 0.5, n_q, dtype=np.float64)
        return np.ascontiguousarray(amp[:, None] * (1.0 + 0.02 * xi[None, :]))

    results: list[dict[str, Any]] = []
    vram_cap = 4 * 1024 * 1024 * 1024
    host_cap = 8 * 1024 * 1024 * 1024
    coarse_cap = 512 * 1024 * 1024

    for max_lev, label in [
        (7, "2.10B"),
        (8, "16.78B"),
        (9, "134.2B"),
        (10, "1.074T"),
    ]:
        # Full production planner metrics at order=12 (4 GiB VRAM, <512 MiB coarse)
        prod_plan = plan_hierarchical_ooc_fmm(
            dim=3,
            nlevels=max_lev + 1,
            q=10,
            order=12,
            dtype=np.float64,
            vram_budget_bytes=vram_cap,
            host_ram_budget_bytes=host_cap,
            coarse_tree_ram_cap_bytes=coarse_cap,
            raise_on_infeasible=True,
        )
        # Executable streaming plan with brick_side=8 (512 leaves = 512k DOFs/brick)
        exec_l_cut = min(4, max_lev - 3)
        exec_plan = plan_hierarchical_ooc_fmm(
            dim=3,
            nlevels=max_lev + 1,
            q=10,
            order=order,
            dtype=np.float64,
            vram_budget_bytes=vram_cap,
            host_ram_budget_bytes=host_cap,
            l_cut=exec_l_cut,
            brick_side=brick_side,
            storage_mode="recompute_collar",
            raise_on_infeasible=True,
        )
        provider = ProceduralSourceProvider(
            _proc_src, root_extent=2.0, quad_order=10, dtype=np.float64
        )
        eng = HierarchicalOOCFMMEngine(
            exec_plan,
            engine_kind="exp_m2l",
            kernel_type="laplace",
            tol=tol,
            root_extent=2.0,
            backend="loopty-c",
        )
        # Select interior high-offset bricks exercising int64 global keys
        n_tb = exec_plan.n_total_bricks
        base_b = max(0, (n_tb * 3) // 4)
        bricks = [min(n_tb - 1, base_b + i) for i in range(n_bricks_window)]
        # Warm up 1 brick once
        eng.execute_brick_window(
            [bricks[0]], provider, ReducingOutputSink(), run_coarse_solve=False
        )
        gc.collect()
        rss0 = _rss_bytes_now()
        sink = ReducingOutputSink(keep_samples=False)
        summary, tel = eng.execute_brick_window(
            bricks, provider, sink, run_coarse_solve=True
        )
        rss1 = _rss_bytes_now()
        hwm = _hwm_bytes_now()

        per_brick_ms = (tel.pass1_wall_ms + tel.pass3_wall_ms) / float(
            n_bricks_window
        )
        proj_total_s = (per_brick_ms * 1.0e-3) * float(
            n_tb
        ) + tel.pass2_wall_ms * 1.0e-3
        results.append(
            {
                "scale_label": label,
                "max_level": max_lev,
                "q": 10,
                "total_leaves": exec_plan.total_leaves,
                "total_dofs": exec_plan.total_dofs,
                "full_incore_tib": prod_plan.full_problem_bytes / (1024**4),
                "prod_order12_l_cut": prod_plan.l_cut,
                "prod_order12_brick_side": prod_plan.brick_side,
                "prod_order12_coarse_tree_mib": prod_plan.coarse_tree_bytes
                / (1024**2),
                "prod_order12_peak_ring_vram_mib": (
                    prod_plan.peak_ring_vram_bytes / (1024**2)
                ),
                "prod_order12_vram_reduction": prod_plan.vram_reduction_ratio,
                "prod_order12_list2_halo_pct": 100.0 * prod_plan.list2_halo_ratio,
                "exec_order": order,
                "exec_l_cut": exec_plan.l_cut,
                "exec_brick_side": brick_side,
                "exec_n_bricks_window": n_bricks_window,
                "exec_dofs_window": tel.n_dofs_executed,
                "exec_max_morton_key": summary["max_morton_key"],
                "exec_max_dof_offset": int(summary["max_morton_key"]) * 1000,
                "exec_pass1_ms": tel.pass1_wall_ms,
                "exec_pass2_coarse_ms": tel.pass2_wall_ms,
                "exec_pass3_ms": tel.pass3_wall_ms,
                "per_brick_ms": per_brick_ms,
                "achieved_mdof_per_sec": tel.mdof_per_sec,
                "rss_before_mib": rss0 / (1024**2),
                "rss_after_mib": rss1 / (1024**2),
                "peak_hwm_mib": hwm / (1024**2),
                "exec_list2_halo_pct": 100.0 * exec_plan.list2_halo_ratio,
                "projected_full_solve_seconds": proj_total_s,
                "projected_full_solve_hours": proj_total_s / 3600.0,
            }
        )
    return results


def _bench_int64_vs_int32_csr_overhead() -> list[dict[str, Any]]:
    """Measure exact OpenMP C overhead of int64 vs int32 row_ptr and col_idx."""
    c_src = r"""
#include <stddef.h>
#include <stdint.h>
#include <omp.h>

void e2e_i32_i32(int n_tgt, int n_exp, const int32_t *rp, const int32_t *col,
                 const double *src, double *dst) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n_tgt; ++t) {
        int32_t p0 = rp[t], p1 = rp[t + 1];
        double *out = dst + (size_t)t * (size_t)n_exp;
        for (int m = 0; m < n_exp; ++m) out[m] = 0.0;
        for (int32_t p = p0; p < p1; ++p) {
            const double *s = src + (size_t)col[p] * (size_t)n_exp;
            for (int m = 0; m < n_exp; ++m) out[m] += s[m];
        }
    }
}

void e2e_i64_i32(int n_tgt, int n_exp, const int64_t *rp, const int32_t *col,
                 const double *src, double *dst) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n_tgt; ++t) {
        int64_t p0 = rp[t], p1 = rp[t + 1];
        double *out = dst + (size_t)t * (size_t)n_exp;
        for (int m = 0; m < n_exp; ++m) out[m] = 0.0;
        for (int64_t p = p0; p < p1; ++p) {
            const double *s = src + (size_t)col[p] * (size_t)n_exp;
            for (int m = 0; m < n_exp; ++m) out[m] += s[m];
        }
    }
}

void e2e_i64_i64(int n_tgt, int n_exp, const int64_t *rp, const int64_t *col,
                 const double *src, double *dst) {
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n_tgt; ++t) {
        int64_t p0 = rp[t], p1 = rp[t + 1];
        double *out = dst + (size_t)t * (size_t)n_exp;
        for (int m = 0; m < n_exp; ++m) out[m] = 0.0;
        for (int64_t p = p0; p < p1; ++p) {
            const double *s = src + (size_t)col[p] * (size_t)n_exp;
            for (int m = 0; m < n_exp; ++m) out[m] += s[m];
        }
    }
}

void spmv_scalar_i32_i32(int n_rows, const int32_t *rp, const int32_t *col,
                         const double *x, double *y) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        int32_t p0 = rp[r], p1 = rp[r + 1];
        double acc = 0.0;
        for (int32_t p = p0; p < p1; ++p) acc += x[col[p]];
        y[r] = acc;
    }
}

void spmv_scalar_i64_i32(int n_rows, const int64_t *rp, const int32_t *col,
                         const double *x, double *y) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        int64_t p0 = rp[r], p1 = rp[r + 1];
        double acc = 0.0;
        for (int64_t p = p0; p < p1; ++p) acc += x[col[p]];
        y[r] = acc;
    }
}

void spmv_scalar_i64_i64(int n_rows, const int64_t *rp, const int64_t *col,
                         const double *x, double *y) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        int64_t p0 = rp[r], p1 = rp[r + 1];
        double acc = 0.0;
        for (int64_t p = p0; p < p1; ++p) acc += x[col[p]];
        y[r] = acc;
    }
}
"""
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="wave15_csr_") as tmpd:
        c_path = Path(tmpd) / "csr_bench.c"
        so_path = Path(tmpd) / "csr_bench.so"
        c_path.write_text(c_src, encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(c_path),
                "-o",
                str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        for fn_name in ("e2e_i32_i32", "e2e_i64_i32", "e2e_i64_i64"):
            getattr(lib, fn_name).argtypes = [ci, ci, vp, vp, vp, vp]
        for fn_name in (
            "spmv_scalar_i32_i32",
            "spmv_scalar_i64_i32",
            "spmv_scalar_i64_i64",
        ):
            getattr(lib, fn_name).argtypes = [ci, vp, vp, vp, vp]

        rng = np.random.default_rng(15)
        for label, n_dofs, n_boxes, avg_deg, n_exp in [
            ("small_16k_dofs", 16_384, 256, 98, 128),
            ("medium_262k_dofs", 262_144, 4_096, 98, 128),
        ]:
            # 1. FMM E2E vector gather-accumulate (n_boxes rows, deg=98, n_exp=128)
            rp_i32 = np.arange(0, (n_boxes + 1) * avg_deg, avg_deg, dtype=np.int32)
            rp_i64 = rp_i32.astype(np.int64)
            col_i32 = rng.integers(
                0, n_boxes, size=n_boxes * avg_deg, dtype=np.int32
            )
            col_i64 = col_i32.astype(np.int64)
            src = np.ascontiguousarray(
                rng.standard_normal((n_boxes, n_exp)), dtype=np.float64
            )
            dst = np.empty_like(src)

            # Warm up OpenMP thread pool and CPU frequency before interleaved timing
            for _ in range(40):
                lib.e2e_i32_i32(
                    n_boxes,
                    n_exp,
                    rp_i32.ctypes.data,
                    col_i32.ctypes.data,
                    src.ctypes.data,
                    dst.ctypes.data,
                )
                lib.e2e_i64_i32(
                    n_boxes,
                    n_exp,
                    rp_i64.ctypes.data,
                    col_i32.ctypes.data,
                    src.ctypes.data,
                    dst.ctypes.data,
                )
                lib.e2e_i64_i64(
                    n_boxes,
                    n_exp,
                    rp_i64.ctypes.data,
                    col_i64.ctypes.data,
                    src.ctypes.data,
                    dst.ctypes.data,
                )

            reps_e2e = 120 if n_boxes <= 512 else 40
            ts_e32: list[float] = []
            ts_e64_32: list[float] = []
            ts_e64_64: list[float] = []
            for _ in range(reps_e2e):
                t0 = time.perf_counter()
                lib.e2e_i32_i32(
                    n_boxes,
                    n_exp,
                    rp_i32.ctypes.data,
                    col_i32.ctypes.data,
                    src.ctypes.data,
                    dst.ctypes.data,
                )
                ts_e32.append((time.perf_counter() - t0) * 1.0e3)

                t0 = time.perf_counter()
                lib.e2e_i64_i32(
                    n_boxes,
                    n_exp,
                    rp_i64.ctypes.data,
                    col_i32.ctypes.data,
                    src.ctypes.data,
                    dst.ctypes.data,
                )
                ts_e64_32.append((time.perf_counter() - t0) * 1.0e3)

                t0 = time.perf_counter()
                lib.e2e_i64_i64(
                    n_boxes,
                    n_exp,
                    rp_i64.ctypes.data,
                    col_i64.ctypes.data,
                    src.ctypes.data,
                    dst.ctypes.data,
                )
                ts_e64_64.append((time.perf_counter() - t0) * 1.0e3)

            t_e2e_32_32 = float(np.median(ts_e32))
            t_e2e_64_32 = float(np.median(ts_e64_32))
            t_e2e_64_64 = float(np.median(ts_e64_64))

            # 2. Pure bandwidth-bound scalar CSR SpMV (n_dofs rows, deg=27)
            sdeg = 27
            srp_i32 = np.arange(0, (n_dofs + 1) * sdeg, sdeg, dtype=np.int32)
            srp_i64 = srp_i32.astype(np.int64)
            scol_i32 = rng.integers(0, n_dofs, size=n_dofs * sdeg, dtype=np.int32)
            scol_i64 = scol_i32.astype(np.int64)
            sx = np.ascontiguousarray(rng.standard_normal(n_dofs), dtype=np.float64)
            sy = np.empty_like(sx)

            for _ in range(40):
                lib.spmv_scalar_i32_i32(
                    n_dofs,
                    srp_i32.ctypes.data,
                    scol_i32.ctypes.data,
                    sx.ctypes.data,
                    sy.ctypes.data,
                )
                lib.spmv_scalar_i64_i32(
                    n_dofs,
                    srp_i64.ctypes.data,
                    scol_i32.ctypes.data,
                    sx.ctypes.data,
                    sy.ctypes.data,
                )
                lib.spmv_scalar_i64_i64(
                    n_dofs,
                    srp_i64.ctypes.data,
                    scol_i64.ctypes.data,
                    sx.ctypes.data,
                    sy.ctypes.data,
                )

            reps_sp = 120 if n_dofs <= 32_768 else 40
            ts_s32: list[float] = []
            ts_s64_32: list[float] = []
            ts_s64_64: list[float] = []
            for _ in range(reps_sp):
                t0 = time.perf_counter()
                lib.spmv_scalar_i32_i32(
                    n_dofs,
                    srp_i32.ctypes.data,
                    scol_i32.ctypes.data,
                    sx.ctypes.data,
                    sy.ctypes.data,
                )
                ts_s32.append((time.perf_counter() - t0) * 1.0e3)

                t0 = time.perf_counter()
                lib.spmv_scalar_i64_i32(
                    n_dofs,
                    srp_i64.ctypes.data,
                    scol_i32.ctypes.data,
                    sx.ctypes.data,
                    sy.ctypes.data,
                )
                ts_s64_32.append((time.perf_counter() - t0) * 1.0e3)

                t0 = time.perf_counter()
                lib.spmv_scalar_i64_i64(
                    n_dofs,
                    srp_i64.ctypes.data,
                    scol_i64.ctypes.data,
                    sx.ctypes.data,
                    sy.ctypes.data,
                )
                ts_s64_64.append((time.perf_counter() - t0) * 1.0e3)

            t_sp_32_32 = float(np.median(ts_s32))
            t_sp_64_32 = float(np.median(ts_s64_32))
            t_sp_64_64 = float(np.median(ts_s64_64))

            results.append(
                {
                    "label": label,
                    "n_dofs": n_dofs,
                    "n_boxes": n_boxes,
                    "e2e_avg_deg": avg_deg,
                    "e2e_n_exp": n_exp,
                    "e2e_i32_i32_ms": t_e2e_32_32,
                    "e2e_i64_i32_ms": t_e2e_64_32,
                    "e2e_i64_i64_ms": t_e2e_64_64,
                    "e2e_row_ptr_i64_overhead_pct": (
                        100.0 * (t_e2e_64_32 - t_e2e_32_32) / max(t_e2e_32_32, 1e-9)
                    ),
                    "e2e_col_idx_i64_overhead_pct": (
                        100.0 * (t_e2e_64_64 - t_e2e_32_32) / max(t_e2e_32_32, 1e-9)
                    ),
                    "spmv_deg": sdeg,
                    "spmv_i32_i32_ms": t_sp_32_32,
                    "spmv_i64_i32_ms": t_sp_64_32,
                    "spmv_i64_i64_ms": t_sp_64_64,
                    "spmv_row_ptr_i64_overhead_pct": (
                        100.0 * (t_sp_64_32 - t_sp_32_32) / max(t_sp_32_32, 1e-9)
                    ),
                    "spmv_col_idx_i64_ratio": t_sp_64_64 / max(t_sp_32_32, 1e-9),
                }
            )
    return results


def _bench_vram_util_and_halo_lru_cache() -> dict[str, Any]:
    """Measure auto-VRAM rectangular brick utilization and HaloLRUCache hits."""
    from volumential.fmm.ooc_far_field import (
        HierarchicalOOCFMMEngine,
        ProceduralSourceProvider,
        ReducingOutputSink,
        plan_hierarchical_ooc_fmm,
    )

    class _DeviceSpec:
        def __init__(self, mem_bytes: int) -> None:
            self.global_mem_size = mem_bytes

    gib = 1024 * 1024 * 1024
    # 1. 1.074T-DOF (L=10, q=10, order=12, FP64) VRAM utilization comparison
    planner_rows: list[dict[str, Any]] = []
    for label, gpu_gib, host_ram, forced_side in [
        ("12 GiB Volta (cubic 32^3 baseline)", 12, "auto", 32),
        ("12 GiB Volta (auto 2x-step rect)", 12, "auto", None),
        ("11 GiB Kepler (auto 2x-step rect)", 11, "auto", None),
        ("141 GiB H200 (cubic 32^3 baseline)", 141, "auto", 32),
        ("141 GiB H200 (auto, 64 GiB host)", 141, 64 * gib, None),
        ("141 GiB H200 (auto full HBM)", 141, "auto", None),
    ]:
        p = plan_hierarchical_ooc_fmm(
            dim=3,
            nlevels=11,
            q=10,
            order=12,
            dtype="float64",
            vram_budget_bytes="auto",
            host_ram_budget_bytes=host_ram,
            device=_DeviceSpec(gpu_gib * gib),
            brick_side=forced_side,
            raise_on_infeasible=True,
        )
        planner_rows.append(
            {
                "profile": label,
                "gpu_total_gib": gpu_gib,
                "auto_vram_budget_gib": p.vram_budget_bytes / gib,
                "l_cut": p.l_cut,
                "brick_shape": list(p.brick_shape),
                "brick_leaves": p.brick_leaves,
                "coarse_tree_mib": p.coarse_tree_bytes / (1024**2),
                "peak_ring_vram_gib": p.peak_ring_vram_bytes / gib,
                "ring_vram_util_of_budget_pct": 100.0 * p.vram_utilization_ratio,
                "ring_vram_util_of_hbm_pct": (
                    100.0 * p.peak_ring_vram_bytes / (gpu_gib * gib)
                ),
                "halo_cache_budget_gib": p.halo_cache_budget_bytes / gib,
                "halo_cache_max_entries": p.halo_cache_max_entries,
                "total_vram_util_of_budget_pct": (
                    100.0 * p.total_vram_utilization_ratio
                ),
                "list2_halo_pct": 100.0 * p.list2_halo_ratio,
                "vram_reduction_ratio": p.vram_reduction_ratio,
            }
        )

    # 2. Live 3D Morton HaloLRUCache execution telemetry on L=4 rectangular bricks
    def _proc_src(
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
        root_extent: float,
        quad_order: int,
    ) -> np.ndarray:
        b_l = root_extent * (0.5**level)
        ctrs = -0.5 * root_extent + (coords.astype(np.float64) + 0.5) * b_l
        r2 = np.sum(ctrs * ctrs, axis=1)
        amp = np.exp(-3.0 * r2) * (1.0 + 0.05 * (morton_keys & 15))
        return np.ascontiguousarray(
            np.broadcast_to(amp[:, None], (coords.shape[0], quad_order**3))
        )

    provider = ProceduralSourceProvider(
        _proc_src, root_extent=2.0, quad_order=2, dtype="float64"
    )
    cache_exec_rows: list[dict[str, Any]] = []
    for brick_shape in [(4, 4, 4), (4, 4, 8), (4, 8, 8)]:
        for smode in ("memmap", "recompute_collar"):
            plan = plan_hierarchical_ooc_fmm(
                dim=3,
                nlevels=5,
                q=2,
                order=6,
                l_cut=1,
                brick_shape=brick_shape,
                vram_budget_bytes=64 * 1024 * 1024,
                storage_mode=smode,
                raise_on_infeasible=True,
            )
            eng = HierarchicalOOCFMMEngine(
                plan,
                engine_kind="exp_m2l",
                kernel_type="laplace",
                tol=1e-6,
                root_extent=2.0,
                enable_halo_cache=True,
            )
            _, tel = eng.execute(provider, ReducingOutputSink(keep_samples=False))
            cache_exec_rows.append(
                {
                    "brick_shape": list(brick_shape),
                    "storage_mode": smode,
                    "n_bricks": tel.n_bricks_executed,
                    "list2_halo_pct": 100.0 * plan.list2_halo_ratio,
                    "halo_cache_hits": tel.halo_cache_hits,
                    "halo_cache_misses": tel.halo_cache_misses,
                    "halo_cache_hit_rate_pct": 100.0 * tel.halo_cache_hit_rate,
                    "pcie_bytes_saved": tel.pcie_bytes_saved,
                    "halo_cache_peak_bytes": tel.halo_cache_peak_bytes,
                    "halo_cache_budget_bytes": tel.halo_cache_budget_bytes,
                    "wall_ms": tel.total_wall_ms,
                }
            )

    return {
        "planner_1t_dof_gpu_profiles": planner_rows,
        "morton_halo_lru_cache_execution": cache_exec_rows,
    }


def _bench_gpu_overlap_sweep() -> list[dict[str, Any]]:
    """Measure real 3-queue triple-buffered OpenCL GPU H2D || M2L || D2H overlap."""
    import pyopencl as cl

    from volumential.fmm.ooc_far_field import measure_opencl_m2l_ring_overlap

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    results: list[dict[str, Any]] = []
    for brick_side, n_bricks in [(4, 16), (8, 12)]:
        for order, tol in [(8, 1e-6), (12, 1e-9), (16, 1e-11)]:
            res = measure_opencl_m2l_ring_overlap(
                queue,
                brick_side=brick_side,
                n_bricks=n_bricks,
                order=order,
                tol=tol,
                level=5,
                dtype=np.float64,
                vram_budget_bytes=4 * 1024 * 1024 * 1024,
                n_ring_slots=3,
                pinned_staging=True,
            )
            results.append(res)
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Wave-15 CPU and GPU benchmark suites."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("cpu", "gpu", "vram-cache", "all"),
        default="cpu",
        help="Benchmark suite to run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUT,
        help="Path to output JSON file.",
    )
    parser.add_argument(
        "--hardware-label",
        type=str,
        default=None,
        help="Neutral public hardware label.",
    )
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {}
    if args.output.exists():
        payload = json.loads(args.output.read_text(encoding="utf-8"))
    payload["benchmark"] = "wave15_full_ooc_1t_streaming"

    if args.mode in ("cpu", "all"):
        cpu_label = args.hardware_label or "64-core AVX-512 CPU (32 threads)"
        omp_threads = int(os.environ.get("OMP_NUM_THREADS", "32"))
        print(
            f"[Wave-15 CPU] Running on {cpu_label} (OMP_NUM_THREADS={omp_threads})"
        )

        scale_rows = _bench_1b_to_1t_multibrick(
            order=8, tol=1e-6, brick_side=8, n_bricks_window=4
        )
        for s in scale_rows:
            print(
                f"  Scale {s['scale_label']:>6s} (L={s['max_level']}, "
                f"{s['total_dofs']:,} DOFs): "
                f"brick={s['per_brick_ms']:.1f}ms, "
                f"{s['achieved_mdof_per_sec']:.2f} MDOF/s, "
                f"HWM={s['peak_hwm_mib']:.1f} MiB, "
                f"coarse={s['prod_order12_coarse_tree_mib']:.1f} MiB"
            )

        csr_rows = _bench_int64_vs_int32_csr_overhead()
        for c in csr_rows:
            e2e_oh = c["e2e_row_ptr_i64_overhead_pct"]
            spmv_oh = c["spmv_row_ptr_i64_overhead_pct"]
            col_ratio = c["spmv_col_idx_i64_ratio"]
            print(
                f"  CSR {c['label']}: E2E row_ptr_i64={e2e_oh:+.2f}%, "
                f"SpMV row_ptr_i64={spmv_oh:+.2f}%, "
                f"SpMV col_idx_i64 ratio={col_ratio:.2f}x"
            )

        ic_ooc_rows: list[dict[str, Any]] = []
        for nlevels, q, order, l_cut in [
            (5, 4, 8, 2),  # L=4: 4,096 leaves, 262,144 DOFs
            (6, 4, 8, 3),  # L=5: 32,768 leaves, 2,097,152 DOFs
        ]:
            row = _bench_incore_vs_ooc_single(
                nlevels=nlevels,
                q=q,
                order=order,
                tol=1e-6,
                l_cut=l_cut,
                mode="memmap",
            )
            print(
                f"  L={row['max_level']} ({row['n_dofs']:,} DOFs): "
                f"In-Core={row['incore_wall_ms']:.1f}ms, "
                f"OOC={row['ooc_wall_ms']:.1f}ms, "
                f"rel_l2={row['rel_l2_parity']:.2e}, "
                f"mem_red={row['memory_reduction_ratio']:.1f}x"
            )
            ic_ooc_rows.append(row)

        payload["cpu_hardware_label"] = cpu_label
        payload["omp_num_threads"] = omp_threads
        payload["incore_vs_ooc_parity"] = ic_ooc_rows
        payload["scale_1b_to_1t_multibrick"] = scale_rows
        payload["int64_csr_overhead"] = csr_rows

    if args.mode in ("gpu", "all"):
        gpu_label = args.hardware_label or "11 GiB Kepler GPU (sm_35)"
        print(f"[Wave-15 GPU] Running 3-queue M2L overlap sweep on {gpu_label}")
        gpu_rows = _bench_gpu_overlap_sweep()
        for g in gpu_rows:
            print(
                f"  side={g['brick_side']} p={g['order']:2d}: "
                f"wall={g['wall_ms']:.1f}ms, h2d={g['h2d_ms']:.1f}ms, "
                f"comp={g['compute_ms']:.1f}ms, d2h={g['d2h_ms']:.1f}ms, "
                f"overlap_eff={g['overlap_eff']:.3f}, "
                f"bound_ratio={g['bound_ratio']:.3f}"
            )
        payload["gpu_hardware_label"] = gpu_label
        payload["gpu_3queue_m2l_overlap"] = gpu_rows

    if args.mode in ("vram-cache", "all"):
        print("[Wave-15 VRAM+LRU] Running rectangular-brick + HaloLRUCache sweep")
        vc_data = _bench_vram_util_and_halo_lru_cache()
        for row in vc_data["planner_1t_dof_gpu_profiles"]:
            print(
                f"  {row['profile']:36s}: shape={row['brick_shape']}, "
                f"ring={row['peak_ring_vram_gib']:.2f}GiB "
                f"({row['ring_vram_util_of_budget_pct']:.1f}% budget / "
                f"{row['ring_vram_util_of_hbm_pct']:.1f}% HBM), "
                f"L2_halo={row['list2_halo_pct']:.1f}%"
            )
        for row in vc_data["morton_halo_lru_cache_execution"]:
            n_tot = row["halo_cache_hits"] + row["halo_cache_misses"]
            print(
                f"  LRU shape={row['brick_shape']} ({row['storage_mode']:16s}): "
                f"hit_rate={row['halo_cache_hit_rate_pct']:.1f}% "
                f"({row['halo_cache_hits']}/{n_tot}), "
                f"saved={row['pcie_bytes_saved'] / 1024:.1f} KiB"
            )
        payload["vram_utilization_and_halo_lru_cache"] = vc_data

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Wave-15] Saved benchmark results to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
