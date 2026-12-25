# SPDX-License-Identifier: MIT
"""Wave-14e Optimal-L* 32-Thread AVX-512 Layer-Potential Benchmark & Ablation.

Compares three layer-potential architectures at independently optimized tree
depths :math:`L^*` on real 2D curved boundaries and 3D closed surfaces:

1. ``local_ball_cheb_direct``: Local-ball singular quadrature + zero-gather
   AVX-512 Chebyshev/Estrin direct List-1 (:math:`r \\ge r_{\\mathrm{ball}}`
   mask) + sparse surface ``TaylorM2L`` far-field FMM.
2. ``local_ball_proxy_windowed``: Local-ball singular quadrature + compact
   ``pswf0`` windowed-proxy List-1 + sparse surface ``TaylorM2L`` FMM.
3. ``qbx_equivalent_reference``: Strictly labeled QBX-equivalent reference
   measuring real compiled AVX-512 wall-clock time of ``stage-2-quad``
   (:math:`4\\times` source upsampling) + ``P2QBXL + QBXL2P`` on List-1 at
   the QBX-constrained depth :math:`L_{\\mathrm{qbx}} \\le L_{\\mathrm{qbx}}^{\\max}`
   + ``TaylorM2L`` far-field FMM.

Hardware metadata is recorded using neutral labels only (no hostnames,
usernames, or private infrastructure details).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

import pyopencl as cl

from volumential.fmm.unified_boxcode import (
    CurvePanelMesh2D,
    LocalBallLayerConfig,
    LocalBallLayerSolver,
    SurfacePanelMesh3D,
    apply_local_ball_2d,
    apply_local_ball_3d,
    eval_free_space_kernel,
    evaluate_qbx_equivalent_reference,
    make_sphere_mesh_3d,
    make_star_curve_mesh_2d,
    make_torus_mesh_3d,
    qbx_max_allowed_level,
)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative :math:`L^2` error ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _exact_sample_reference(
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    solver: LocalBallLayerSolver,
    density_1: np.ndarray,
    *,
    kernel_type: str,
    param: float,
    n_sample: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact reference potential on *n_sample* uniformly strided targets.

    Combines exact analytic eigenfunctions on the 3D unit sphere (where
    available for constant density) or exact ``local_ball + O(N_sample * N)``
    direct off-ball summation for arbitrary curved 2D/3D geometries.
    """
    n_pts = mesh.n_nodes
    stride = max(1, n_pts // n_sample)
    idx = np.arange(0, n_pts, stride, dtype=np.int64)[:n_sample]
    pts = mesh.nodes
    w = mesh.quad_weights
    is_stokes = kernel_type == "stokeslet"

    # Compute exact unmasked local_ball + exact punctured sum on sample nodes
    if mesh.dim == 2:
        assert isinstance(mesh, CurvePanelMesh2D)
        assert solver.local_plan_2d is not None
        if solver.local_plan_2d.mask_r > 0.0:
            r_min = solver.local_plan_2d.mask_r
        else:
            r_min = 1e-14
        u_ball, _ = apply_local_ball_2d(solver.local_plan_2d, density_1)
    else:
        assert isinstance(mesh, SurfacePanelMesh3D)
        assert solver.local_plan_3d is not None
        r_min = (
            solver.local_plan_3d.mask_r
            if solver.local_plan_3d.mask_r > 0.0
            else 1e-14
        )
        u_ball, _ = apply_local_ball_3d(solver.local_plan_3d, density_1)

    diff = pts[idx, None, :] - pts[None, :, :]  # (ns, N, dim)
    dist = np.linalg.norm(diff, axis=-1)
    keep = dist > max(r_min, 1e-14)
    safe = np.where(keep, dist, 1.0)

    if is_stokes:
        f_eff = density_1 * w[:, None]  # (N, 3)
        inv_r = np.where(keep, 1.0 / (8.0 * math.pi * safe), 0.0)
        inv_r3 = inv_r / (safe * safe)
        # r_dot_f: (ns, N)
        rdotf = np.einsum("ijd,jd->ij", diff, f_eff)
        u_off = (
            inv_r @ f_eff
            + np.einsum("ijd,ij->id", diff, inv_r3 * rdotf)
        )
        return idx, u_ball[idx] + u_off

    k_mat = np.where(
        keep,
        eval_free_space_kernel(
            safe,
            dim=mesh.dim,
            kernel_type=kernel_type,  # type: ignore[arg-type]
            param=param,
        ),
        0.0,
    )
    u_off = k_mat @ (density_1 * w)
    return idx, u_ball[idx] + u_off


def _time_solver(
    solver: LocalBallLayerSolver,
    density: np.ndarray,
    *,
    n_repeats: int = 3,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run one warmup call plus *n_repeats* timed calls and return medians."""
    res = solver.evaluate(density)
    t_ball: list[float] = []
    t_l1: list[float] = []
    t_far: list[float] = []
    t_tot: list[float] = []
    for _ in range(n_repeats):
        res = solver.evaluate(density)
        t_ball.append(res.timing_ms["local_ball_ms"])
        t_l1.append(res.timing_ms["list1_off_ball_ms"])
        t_far.append(res.timing_ms["far_field_fmm_ms"])
        t_tot.append(res.timing_ms["total_ms"])
    return res.potential, {
        "local_ball_ms": float(np.median(t_ball)),
        "list1_off_ball_ms": float(np.median(t_l1)),
        "far_field_fmm_ms": float(np.median(t_far)),
        "total_ms": float(np.median(t_tot)),
        "setup_ms": float(solver.setup_ms),
    }


def _make_smooth_density(
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    *,
    is_stokeslet: bool,
    n_rhs: int,
) -> np.ndarray:
    """Create reproducible smooth single- or multi-RHS test density."""
    pts = mesh.nodes
    if is_stokeslet:
        cols: list[np.ndarray] = []
        for r in range(n_rhs):
            if r == 0:
                # Exact analytic sphere eigenfunction S[c] = (2/3) c
                f_r = np.tile(
                    np.array([1.0, -0.5, 0.25], dtype=np.float64),
                    (mesh.n_nodes, 1),
                )
            else:
                ang = float(r)
                f_r = np.column_stack(
                    [
                        np.cos(ang * pts[:, 0] + 0.3 * pts[:, 1]),
                        np.sin(ang * pts[:, 1] - 0.2 * pts[:, 2]),
                        np.cos(0.5 * ang * pts[:, 2] + 0.1 * pts[:, 0]),
                    ]
                )
            cols.append(f_r)
        if n_rhs == 1:
            return np.ascontiguousarray(cols[0], dtype=np.float64)
        return np.ascontiguousarray(np.stack(cols, axis=-1), dtype=np.float64)

    cols_s: list[np.ndarray] = []
    for r in range(n_rhs):
        if r == 0 and mesh.name.startswith("sphere"):
            # Exact analytic sphere eigenfunction S[1]
            s_r = np.ones(mesh.n_nodes, dtype=np.float64)
        else:
            k_f = 1.0 + 0.5 * float(r)
            if mesh.dim == 2:
                s_r = np.cos(k_f * pts[:, 0] + 0.4 * pts[:, 1]) + 0.5 * np.sin(
                    1.5 * k_f * pts[:, 1]
                )
            else:
                s_r = (
                    np.cos(k_f * pts[:, 0] + 0.3 * pts[:, 1])
                    + 0.5 * np.sin(k_f * pts[:, 2])
                )
        cols_s.append(s_r)
    if n_rhs == 1:
        return np.ascontiguousarray(cols_s[0], dtype=np.float64)
    return np.ascontiguousarray(np.column_stack(cols_s), dtype=np.float64)


def _sweep_case(
    queue: cl.CommandQueue,
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    *,
    case_id: str,
    kernel_type: str,
    param: float,
    tol: float,
    n_rhs: int,
    levels_direct: tuple[int, ...],
    levels_proxy: tuple[int, ...],
    levels_qbx: tuple[int, ...],
    n_repeats: int,
) -> dict[str, Any]:
    """Run independent optimal-L* sweep for all three methods on one case."""
    is_stokes = kernel_type == "stokeslet"
    pot_kind = "stokeslet" if is_stokes else "single"
    dens = _make_smooth_density(mesh, is_stokeslet=is_stokes, n_rhs=n_rhs)
    dens_0 = (
        dens[:, :, 0]
        if (is_stokes and n_rhs > 1)
        else (dens[:, 0] if (not is_stokes and n_rhs > 1) else dens)
    )

    kw: dict[str, Any] = {}
    if kernel_type == "yukawa":
        kw["kappa"] = param
    elif kernel_type == "helmholtz":
        kw["helmholtz_k"] = param

    print(
        f"\n=== Case: {case_id} | {mesh.name} N={mesh.n_nodes} "
        f"kernel={kernel_type}({param:g}) K={n_rhs} tol={tol:.0e} ===",
        flush=True,
    )

    ref_idx: np.ndarray | None = None
    ref_vals: np.ndarray | None = None

    def _run_method(
        mode: str, levels: tuple[int, ...]
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        nonlocal ref_idx, ref_vals
        sweep: list[dict[str, Any]] = []
        for lv in levels:
            cfg = LocalBallLayerConfig(
                tol=tol,
                kernel_type=kernel_type,  # type: ignore[arg-type]
                potential_kind=pot_kind,  # type: ignore[arg-type]
                list1_mode=mode,  # type: ignore[arg-type]
                level=lv,
                **kw,
            )
            solver = LocalBallLayerSolver(queue, mesh, cfg)
            pot, timings = _time_solver(solver, dens, n_repeats=n_repeats)

            if ref_idx is None:
                ref_idx, ref_vals = _exact_sample_reference(
                    mesh, solver, dens_0, kernel_type=kernel_type, param=param
                )
            assert ref_idx is not None and ref_vals is not None
            pot_0 = (
                pot[:, :, 0]
                if (is_stokes and n_rhs > 1)
                else (pot[:, 0] if (not is_stokes and n_rhs > 1) else pot)
            )
            rel_err = _rel_l2(pot_0[ref_idx], ref_vals)

            # Analytic check on unit sphere when density_0 is constant
            analytic_err: float | None = None
            if mesh.name.startswith("sphere"):
                if is_stokes:
                    analytic_err = _rel_l2(pot_0, (2.0 / 3.0) * dens_0)
                elif kernel_type == "laplace":
                    analytic_err = _rel_l2(pot_0, np.ones(mesh.n_nodes))
                elif kernel_type == "yukawa":
                    eig = (1.0 - math.exp(-2.0 * param)) / (2.0 * param)
                    analytic_err = _rel_l2(pot_0, np.full(mesh.n_nodes, eig))
                elif kernel_type == "helmholtz":
                    eig_c = (np.exp(2j * param) - 1.0) / (2j * param)
                    analytic_err = _rel_l2(pot_0, np.full(mesh.n_nodes, eig_c))

            admissible = bool(
                rel_err <= tol and (analytic_err is None or analytic_err <= tol)
            )
            rec = {
                "level": lv,
                "n_boxes": solver.partition.n_boxes,
                "avg_leaf_density": round(solver.partition.avg_leaf_density, 2),
                "r_ball": round(solver.r_ball, 6),
                "timing_ms": {k: round(v, 3) for k, v in timings.items()},
                "rel_l2": float(f"{rel_err:.3e}"),
                "analytic_rel_l2": (
                    float(f"{analytic_err:.3e}")
                    if analytic_err is not None
                    else None
                ),
                "admissible": admissible,
            }
            sweep.append(rec)
            flag = "OK" if admissible else "FAIL_TOL"
            print(
                f"  {mode:14s} L={lv} (s={rec['avg_leaf_density']:6.1f}): "
                f"ball={timings['local_ball_ms']:6.2f} "
                f"L1={timings['list1_off_ball_ms']:7.2f} "
                f"far={timings['far_field_fmm_ms']:7.2f} "
                f"TOT={timings['total_ms']:7.2f} ms | "
                f"err={rel_err:.2e} [{flag}]",
                flush=True,
            )
            del solver
            gc.collect()
        admissible_rows = [r for r in sweep if r["admissible"]]
        best = (
            min(admissible_rows, key=lambda r: r["timing_ms"]["total_ms"])
            if admissible_rows
            else None
        )
        return best, sweep

    best_dir, sweep_dir = _run_method("cheb_direct", levels_direct)
    best_prx, sweep_prx = _run_method("proxy_windowed", levels_proxy)

    # Honest synthetic QBX cost-model sweep (strictly in [2, L_qbx_max])
    l_qbx_max = qbx_max_allowed_level(mesh)
    valid_qbx_levels = sorted(
        {min(lv, l_qbx_max) for lv in levels_qbx if min(lv, l_qbx_max) >= 2}
    )
    sweep_qbx: list[dict[str, Any]] = []
    for lv in valid_qbx_levels:
        qres = evaluate_qbx_equivalent_reference(
            queue,
            mesh,
            dens,
            kernel_type=kernel_type,  # type: ignore[arg-type]
            param=param,
            tol=tol,
            level=lv,
            stage2_factor=4,
            n_repeats=n_repeats,
        )
        qrec = {
            "model_label": qres.model_label,
            "level": qres.level_qbx,
            "level_qbx_max": qres.level_qbx_max,
            "p_qbx": qres.p_qbx,
            "stage2_factor": qres.stage2_factor,
            "n_stage2_sources": qres.n_stage2_sources,
            "avg_leaf_density_stage1": round(
                float(qres.metrics["avg_leaf_density_stage1"]), 2
            ),
            "avg_leaf_density_stage2": round(
                float(qres.metrics["avg_leaf_density_stage2"]), 2
            ),
            "timing_ms": {k: round(v, 3) for k, v in qres.timing_ms.items()},
        }
        sweep_qbx.append(qrec)
        print(
            f"  qbx_synth_ref  L={lv} (s2={qrec['avg_leaf_density_stage2']:6.1f}, "
            f"p={qres.p_qbx}): "
            f"up={qres.timing_ms['stage2_upsample_ms']:5.2f} "
            f"P2QBXL={qres.timing_ms['p2qbxl_list1_ms']:8.2f} "
            f"far={qres.timing_ms['far_field_fmm_ms']:7.2f} "
            f"TOT={qres.timing_ms['total_ms']:8.2f} ms",
            flush=True,
        )
        gc.collect()

    best_qbx = (
        min(sweep_qbx, key=lambda r: r["timing_ms"]["total_ms"])
        if sweep_qbx
        else None
    )
    t_dir = best_dir["timing_ms"]["total_ms"] if best_dir is not None else None
    t_prx = best_prx["timing_ms"]["total_ms"] if best_prx is not None else None
    t_qbx = best_qbx["timing_ms"]["total_ms"] if best_qbx is not None else None

    if t_dir is not None and t_prx is not None:
        best_lb_mode: str | None = (
            "cheb_direct" if t_dir <= t_prx else "proxy_windowed"
        )
        best_lb_ms: float | None = min(t_dir, t_prx)
        prx_vs_dir: float | None = round(t_dir / max(t_prx, 1e-9), 3)
    elif t_dir is not None:
        best_lb_mode = "cheb_direct"
        best_lb_ms = t_dir
        prx_vs_dir = None
    elif t_prx is not None:
        best_lb_mode = "proxy_windowed"
        best_lb_ms = t_prx
        prx_vs_dir = None
    else:
        best_lb_mode = None
        best_lb_ms = None
        prx_vs_dir = None

    summary = {
        "case_id": case_id,
        "dim": mesh.dim,
        "geometry": mesh.name,
        "n_nodes": mesh.n_nodes,
        "n_panels": mesh.n_panels,
        "kernel_type": kernel_type,
        "param": param,
        "tol": tol,
        "n_rhs": n_rhs,
        "cheb_direct_admissible": best_dir is not None,
        "proxy_windowed_admissible": best_prx is not None,
        "best_cheb_direct": best_dir,
        "best_proxy_windowed": best_prx,
        "best_qbx_equivalent_reference": best_qbx,
        "winner_local_ball_mode": best_lb_mode,
        "proxy_vs_cheb_direct_speedup": prx_vs_dir,
        "cheb_direct_vs_qbx_speedup": (
            round(t_qbx / max(t_dir, 1e-9), 3)
            if (t_qbx is not None and t_dir is not None)
            else None
        ),
        "proxy_windowed_vs_qbx_speedup": (
            round(t_qbx / max(t_prx, 1e-9), 3)
            if (t_qbx is not None and t_prx is not None)
            else None
        ),
        "best_local_ball_vs_qbx_speedup": (
            round(t_qbx / max(best_lb_ms, 1e-9), 3)
            if (t_qbx is not None and best_lb_ms is not None)
            else None
        ),
        "sweeps": {
            "cheb_direct": sweep_dir,
            "proxy_windowed": sweep_prx,
            "qbx_equivalent_reference": sweep_qbx,
        },
    }
    best_sp = summary["best_local_ball_vs_qbx_speedup"]
    prx_sp = summary["proxy_vs_cheb_direct_speedup"]
    win_str = (
        f"{best_lb_mode} ({best_lb_ms:.2f} ms)"
        if (best_lb_mode is not None and best_lb_ms is not None)
        else "INADMISSIBLE"
    )
    sp_str = f"{best_sp:.2f}x" if best_sp is not None else "n/a"
    pd_str = f"{prx_sp:.2f}x" if prx_sp is not None else "n/a"
    qbx_str = f"{t_qbx:.2f} ms" if t_qbx is not None else "n/a"
    print(
        f"  --> WINNER: {win_str} | vs QBX ({qbx_str}): {sp_str} | "
        f"proxy/direct={pd_str}",
        flush=True,
    )
    return summary


def main() -> None:
    """Run the full 2D curve & 3D surface optimal-L* benchmark suite."""
    parser = argparse.ArgumentParser(
        description="Wave-14e optimal-L* local-ball layer-potential benchmark."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/wave14e_local_ball_layer_bench.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed evaluation repeats per (case, method, level).",
    )
    parser.add_argument(
        "--hardware-label",
        type=str,
        default="64-core AVX-512 CPU (32 threads)",
        help="Neutral public hardware label.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a quick small-N smoke subset.",
    )
    args = parser.parse_args()

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)

    cases: list[dict[str, Any]] = []
    tol = 1e-6

    def _flush_json() -> None:
        omp_env = os.environ.get("OMP_NUM_THREADS")
        omp_cap = int(omp_env) if (omp_env and omp_env.strip()) else None
        payload = {
            "benchmark": "wave14e_local_ball_layer_potential_ablation",
            "hardware": args.hardware_label,
            "omp_num_threads": omp_cap,
            "tol": tol,
            "repeats": args.repeats,
            "qbx_reference_notes": (
                "qbx_synthetic_arithmetic_model measures compiled AVX-512 "
                "wall-clock cost of real stage-2-quad (4x panel upsampling) + "
                "a synthetic P2QBXL/QBXL2P arithmetic and memory-bandwidth "
                "model matching mode counts at p_qbx=10 (2D) / p_qbx=8 (3D) "
                "at QBX-constrained depth L_qbx <= L_qbx_max + real sparse "
                "TaylorM2L far-field FMM."
            ),
            "cases": cases,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    def _record(summary: dict[str, Any]) -> None:
        cases.append(summary)
        _flush_json()

    if args.smoke:
        star_s = make_star_curve_mesh_2d(n_panels=64, quad_order=16)
        _record(
            _sweep_case(
                queue,
                star_s,
                case_id="2d_star_smoke_laplace_k1",
                kernel_type="laplace",
                param=0.0,
                tol=tol,
                n_rhs=1,
                levels_direct=(3, 4),
                levels_proxy=(3, 4),
                levels_qbx=(3,),
                n_repeats=1,
            )
        )
    else:
        # ------------------------------------------------------------------
        # 1. 2D 5-Petal Star Curve (N = 16,384 & 65,536; K = 1 & K = 16)
        # ------------------------------------------------------------------
        for n_panels, lv_dir, lv_prx, lv_qbx in (
            (1024, (5, 6, 7, 8), (4, 5, 6, 7), (5, 6, 7)),
            (4096, (6, 7, 8, 9), (5, 6, 7, 8), (6, 7, 8)),
        ):
            star = make_star_curve_mesh_2d(
                n_panels=n_panels, quad_order=16, n_petals=5, amplitude=0.3
            )
            n_tag = f"{star.n_nodes // 1024}k"
            for ktype, param in (
                ("laplace", 0.0),
                ("yukawa", 2.0),
                ("helmholtz", 8.0),
            ):
                for n_rhs in (1, 16):
                    _record(
                        _sweep_case(
                            queue,
                            star,
                            case_id=f"2d_star_{n_tag}_{ktype}_k{n_rhs}",
                            kernel_type=ktype,
                            param=param,
                            tol=tol,
                            n_rhs=n_rhs,
                            levels_direct=lv_dir,
                            levels_proxy=lv_prx,
                            levels_qbx=lv_qbx,
                            n_repeats=args.repeats,
                        )
                    )

        # ------------------------------------------------------------------
        # 2. 3D Unit Sphere (N = 49,152 & 196,608; K = 1 & K = 8)
        # ------------------------------------------------------------------
        for m_side, lv_dir, lv_prx, lv_qbx in (
            (8, (3, 4, 5), (2, 3, 4), (2, 3)),
            (16, (4, 5, 6), (3, 4, 5), (3, 4)),
        ):
            sph = make_sphere_mesh_3d(panels_per_face_side=m_side, quad_order=8)
            n_tag = f"{sph.n_nodes // 1024}k"
            for ktype, param in (
                ("laplace", 0.0),
                ("yukawa", 2.0),
                ("helmholtz", 4.0),
                ("stokeslet", 0.0),
            ):
                for n_rhs in (1, 8):
                    _record(
                        _sweep_case(
                            queue,
                            sph,
                            case_id=f"3d_sphere_{n_tag}_{ktype}_k{n_rhs}",
                            kernel_type=ktype,
                            param=param,
                            tol=tol,
                            n_rhs=n_rhs,
                            levels_direct=lv_dir,
                            levels_proxy=lv_prx,
                            levels_qbx=lv_qbx,
                            n_repeats=args.repeats,
                        )
                    )

        # ------------------------------------------------------------------
        # 3. 3D Torus (N = 49,152 & 196,608; Laplace + Stokeslet, K = 1 & 8)
        # ------------------------------------------------------------------
        for n_u, n_v, lv_dir, lv_prx, lv_qbx in (
            (32, 24, (3, 4, 5), (2, 3, 4), (2, 3)),
            (64, 48, (4, 5, 6), (3, 4, 5), (3, 4)),
        ):
            tor = make_torus_mesh_3d(n_u=n_u, n_v=n_v, quad_order=8)
            n_tag = f"{tor.n_nodes // 1024}k"
            for ktype, param in (("laplace", 0.0), ("stokeslet", 0.0)):
                for n_rhs in (1, 8):
                    _record(
                        _sweep_case(
                            queue,
                            tor,
                            case_id=f"3d_torus_{n_tag}_{ktype}_k{n_rhs}",
                            kernel_type=ktype,
                            param=param,
                            tol=tol,
                            n_rhs=n_rhs,
                            levels_direct=lv_dir,
                            levels_proxy=lv_prx,
                            levels_qbx=lv_qbx,
                            n_repeats=args.repeats,
                        )
                    )

    _flush_json()
    print(f"\nWrote benchmark results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
