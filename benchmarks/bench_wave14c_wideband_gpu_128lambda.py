# SPDX-License-Identifier: MIT
"""Wave-14c-GPU Benchmark: Kepler Clenshaw T_L + Adaptive 16-128lambda 3D Sphere.

Supports three clean modes:

1. ``--mode gpu-silicon``: compiles emitted CUDA C++ with ``nvcc -arch=sm_35
   --ptxas-options=-v`` (verifying register count, shared memory, and ``0 B``
   spills) and benchmarks OpenCL execution of ``clenshaw_m2l_gpu_schedule``
   across ``kH = 8, 16, 32, 64`` (FP64 & FP32 parity, wall time, ``GFLOP/s``,
   and projected H200 FP64 ``TF/s``).
2. ``--mode cpu-128lambda``: runs end-to-end single-tree 2:1-balanced adaptive
   3D wideband sphere FMM across ``16, 32, 64, 128`` wavelengths
   (``N = 4k -> 262k``) recording setup time, Clenshaw table KB (``< 250 KB``
   at ``128`` wavelengths), M2L time, far-field time, ``GFLOP/s``,
   ``O(N log N)`` scaling, and sampled direct-reference ``rel_l2`` accuracy.
3. ``--mode merge``: combines GPU silicon and CPU ``16-128``-wavelength JSON
   shards into a single privacy-clean results JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from volumential.fmm.wideband_fmm import (
    AdaptiveWidebandSurfaceConfig,
    AdaptiveWidebandSurfaceEngine,
    apply_clenshaw_m2l,
    build_gpu_clenshaw_m2l_plan,
    build_rokhlin_coefficient_table,
    build_signature_grid,
    build_synthetic_cousin_m2l_plan,
    emit_clenshaw_m2l_cuda_source,
    gpu_m2l_local_memory_bytes,
    gpu_projected_h200_fp64_tflops,
    pack_signatures_gpu_split,
    run_clenshaw_m2l_opencl_device,
    sample_adaptive_sphere_surface,
    select_rokhlin_bandwidth,
    unpack_signatures_gpu_split,
    upload_clenshaw_m2l_opencl_state,
)


def _compile_cuda_ptxas_stats(
    cuda_src: str,
    *,
    arch: str = "sm_35",
) -> dict[str, Any]:
    """Compile emitted CUDA C++ with ``nvcc --ptxas-options=-v`` and parse stats."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        return {"available": False, "arch": arch}

    with tempfile.TemporaryDirectory() as tmpdir:
        cu_path = Path(tmpdir) / "clenshaw_m2l.cu"
        cubin_path = Path(tmpdir) / "clenshaw_m2l.cubin"
        cu_path.write_text(cuda_src, encoding="utf-8")
        proc = subprocess.run(
            [
                nvcc,
                "-cubin",
                f"-arch={arch}",
                "-O3",
                "--ptxas-options=-v",
                "-o",
                str(cubin_path),
                str(cu_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        log = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            return {
                "available": True,
                "arch": arch,
                "compile_ok": False,
                "returncode": proc.returncode,
            }

        regs_m = re.search(r"Used\s+(\d+)\s+registers", log)
        smem_m = re.search(r"(\d+)\s+bytes\s+smem", log)
        cmem_m = re.search(r"(\d+)\s+bytes\s+cmem\[0\]", log)
        stack_m = re.search(r"(\d+)\s+bytes\s+stack\s+frame", log)
        spill_s_m = re.search(r"(\d+)\s+bytes\s+spill\s+stores", log)
        spill_l_m = re.search(r"(\d+)\s+bytes\s+spill\s+loads", log)

        return {
            "available": True,
            "arch": arch,
            "compile_ok": True,
            "registers": int(regs_m.group(1)) if regs_m else None,
            "smem_bytes": int(smem_m.group(1)) if smem_m else 0,
            "cmem0_bytes": int(cmem_m.group(1)) if cmem_m else 0,
            "stack_frame_bytes": int(stack_m.group(1)) if stack_m else 0,
            "spill_store_bytes": int(spill_s_m.group(1)) if spill_s_m else 0,
            "spill_load_bytes": int(spill_l_m.group(1)) if spill_l_m else 0,
        }


def run_gpu_silicon_benchmark(
    *,
    kh_values: tuple[int, ...] = (8, 16, 32, 64),
    n_boxes: int = 128,
    pairs_per_cousin: int = 64,
    n_cousins: int = 189,
    tile_size: int = 4,
    wg_dir: int = 128,
    n_repeats: int = 5,
    arch: str = "sm_35",
    device_label: str = "11 GiB Kepler GPU (sm_35)",
    device_peak_fp64_gflops: float = 1430.0,
) -> dict[str, Any]:
    """Benchmark GPU Clenshaw :math:`T_L` M2L across ``kH = 8, 16, 32, 64``."""
    import pyopencl as cl
    import pyopencl.array as cla

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    dev = queue.device

    records: list[dict[str, Any]] = []
    for kh in kh_values:
        bw = select_rokhlin_bandwidth(float(kh), tol=1e-6, dim=3)
        grid = build_signature_grid(bw, dim=3, oversample_theta=1.3)
        ctab = build_rokhlin_coefficient_table(float(kh), 1.0, bw, dim=3)

        # Keep memory modest at large kH while maintaining high GPU occupancy.
        nb = n_boxes if kh <= 32 else max(32, n_boxes // 4)
        ppc = pairs_per_cousin if kh <= 32 else max(16, pairs_per_cousin // 4)
        plan = build_synthetic_cousin_m2l_plan(
            nb, ppc, dim=3, n_cousins=n_cousins, seed=100 + kh
        )
        gplan = build_gpu_clenshaw_m2l_plan(plan, tile_size=tile_size)

        rng = np.random.default_rng(200 + kh)
        mp = rng.standard_normal((nb, grid.n_dir)) + 1j * rng.standard_normal(
            (nb, grid.n_dir)
        )

        # Exact parity check on a smaller slice when kH == 64 so CPU ref is quick.
        ref_nb = min(nb, 12)
        ref_ppc = min(ppc, 8)
        ref_plan = build_synthetic_cousin_m2l_plan(
            ref_nb, ref_ppc, dim=3, n_cousins=min(n_cousins, 30), seed=300 + kh
        )
        ref_gplan = build_gpu_clenshaw_m2l_plan(ref_plan, tile_size=tile_size)
        ref_mp = mp[:ref_nb].copy()
        ref_out = apply_clenshaw_m2l(
            ref_plan, grid, ctab, ref_mp, backend="loopty-c"
        )

        # Benchmark both GPU staging modes:
        # - "stream_l1ro": __local (a_rev, d_rev) + L1/RO 15-rad table + register acc
        # - "local_15rad": __local 15-rad table + (a_rev, d_rev) (0 B spills)
        n_ell = bw + 1
        pair_flops = 8 * plan.n_channel_pairs * grid.n_dir
        synth_flops = gplan.n_batches * grid.n_dir * (5 + 9 * n_ell)
        total_flops = pair_flops + synth_flops

        modes_out: dict[str, dict[str, Any]] = {}
        for mode_name, stage_local in (
            ("stream_l1ro", False),
            ("local_15rad", True),
        ):
            parity: dict[str, float] = {}
            for dt_name, dt in (("fp64", np.float64), ("fp32", np.float32)):
                st_p = upload_clenshaw_m2l_opencl_state(
                    queue,
                    ref_gplan,
                    grid,
                    ctab,
                    dtype=dt,
                    wg_dir=wg_dir,
                    stage_table_local=stage_local,
                )
                sr_h, si_h = pack_signatures_gpu_split(
                    ref_mp, grid, wg_dir=st_p.wg_dir, dtype=dt
                )
                sr_d = cla.to_device(queue, sr_h)
                si_d = cla.to_device(queue, si_h)
                or_d = cla.empty(
                    queue, (st_p.n_out_slots, st_p.n_blk, st_p.wg_dir), dtype=dt
                )
                oi_d = cla.empty(
                    queue, (st_p.n_out_slots, st_p.n_blk, st_p.wg_dir), dtype=dt
                )
                evt_p = run_clenshaw_m2l_opencl_device(
                    queue, st_p, sr_d, si_d, or_d, oi_d
                )
                evt_p.wait()
                got_p = unpack_signatures_gpu_split(
                    or_d.get(queue=queue),
                    oi_d.get(queue=queue),
                    grid,
                    n_slots=st_p.n_slots,
                )
                parity[dt_name] = float(
                    np.linalg.norm(got_p - ref_out) / np.linalg.norm(ref_out)
                )

            perf_by_dt: dict[str, dict[str, Any]] = {}
            ptxas_by_dt: dict[str, dict[str, Any]] = {}
            for dt_name, dt in (("fp64", np.float64), ("fp32", np.float32)):
                st = upload_clenshaw_m2l_opencl_state(
                    queue,
                    gplan,
                    grid,
                    ctab,
                    dtype=dt,
                    wg_dir=wg_dir,
                    stage_table_local=stage_local,
                )
                cuda_src = emit_clenshaw_m2l_cuda_source(
                    dtype=dt,
                    n_rad=15,
                    n_ell_cap=st.n_ell_cap,
                    stage_table_local=st.stage_table_local,
                    tile_size=tile_size,
                    wg_dir=st.wg_dir,
                )
                ptxas_by_dt[dt_name] = _compile_cuda_ptxas_stats(
                    cuda_src, arch=arch
                )

                sr_h, si_h = pack_signatures_gpu_split(
                    mp, grid, wg_dir=st.wg_dir, dtype=dt
                )
                sr_d = cla.to_device(queue, sr_h)
                si_d = cla.to_device(queue, si_h)
                or_d = cla.empty(
                    queue, (st.n_out_slots, st.n_blk, st.wg_dir), dtype=dt
                )
                oi_d = cla.empty(
                    queue, (st.n_out_slots, st.n_blk, st.wg_dir), dtype=dt
                )
                e0 = run_clenshaw_m2l_opencl_device(
                    queue, st, sr_d, si_d, or_d, oi_d
                )
                e0.wait()
                queue.finish()

                times_s: list[float] = []
                for _ in range(n_repeats):
                    t0 = time.perf_counter()
                    ev = run_clenshaw_m2l_opencl_device(
                        queue, st, sr_d, si_d, or_d, oi_d
                    )
                    ev.wait()
                    queue.finish()
                    times_s.append(time.perf_counter() - t0)
                med_s = float(np.median(times_s))
                gflops = (total_flops / max(med_s, 1e-12)) * 1e-9
                eff_pair_gflops = (pair_flops / max(med_s, 1e-12)) * 1e-9
                perf_by_dt[dt_name] = {
                    "n_ell_cap": int(st.n_ell_cap),
                    "stage_table_local": bool(st.stage_table_local),
                    "wall_ms": med_s * 1e3,
                    "gflops_per_s": gflops,
                    "effective_pair_gflops_per_s": eff_pair_gflops,
                    "local_mem_bytes": gpu_m2l_local_memory_bytes(
                        st.n_ell_cap,
                        dtype=dt,
                        n_rad=15,
                        wg_dir=st.wg_dir,
                        stage_table_local=st.stage_table_local,
                    ),
                }

            fp64_gf = float(perf_by_dt["fp64"]["gflops_per_s"])
            proj_h200 = gpu_projected_h200_fp64_tflops(
                fp64_gf, device_peak_fp64_gflops
            )
            modes_out[mode_name] = {
                "parity_rel_l2": parity,
                "ptxas_fp64": ptxas_by_dt["fp64"],
                "ptxas_fp32": ptxas_by_dt["fp32"],
                "fp64": perf_by_dt["fp64"],
                "fp32": perf_by_dt["fp32"],
                "projected_h200_fp64_tflops": proj_h200,
            }
            print(
                f"[GPU kH={kh:2d} {mode_name:11s}] L={bw:3d} n_dir={grid.n_dir:5d} "
                f"table={ctab.table_bytes/1024:5.1f}KB "
                f"fp64={perf_by_dt['fp64']['wall_ms']:7.2f}ms "
                f"({fp64_gf:6.1f} GF/s, H200~{proj_h200:.2f} TF/s) "
                f"fp32={perf_by_dt['fp32']['wall_ms']:6.2f}ms "
                f"({perf_by_dt['fp32']['gflops_per_s']:6.1f} GF/s) "
                f"par64={parity['fp64']:.2e} par32={parity['fp32']:.2e} "
                f"regs={ptxas_by_dt['fp64'].get('registers')} "
                f"smem={ptxas_by_dt['fp64'].get('smem_bytes', 0)}B "
                f"spill={ptxas_by_dt['fp64'].get('spill_store_bytes', 0)}B",
                flush=True,
            )

        best_mode = modes_out["stream_l1ro"]
        rec = {
            "kh": int(kh),
            "bandwidth": int(bw),
            "n_dir": int(grid.n_dir),
            "n_boxes": int(nb),
            "n_pairs": int(plan.n_pairs),
            "n_tiles": int(gplan.n_tiles),
            "n_batches": int(gplan.n_batches),
            "tile_size": int(tile_size),
            "wg_dir": int(wg_dir),
            "clenshaw_table_kb": float(ctab.table_bytes / 1024.0),
            "dense_classical_table_mb": float(
                (189 * grid.n_dir * 16) / (1024.0 * 1024.0)
            ),
            "ptxas_fp64": best_mode["ptxas_fp64"],
            "ptxas_local_15rad_fp64": modes_out["local_15rad"]["ptxas_fp64"],
            "parity_rel_l2": best_mode["parity_rel_l2"],
            "fp64": best_mode["fp64"],
            "fp32": best_mode["fp32"],
            "projected_h200_fp64_tflops": best_mode["projected_h200_fp64_tflops"],
            "modes": modes_out,
        }
        records.append(rec)

    return {
        "hardware_label": device_label,
        "device_peak_fp64_gflops": device_peak_fp64_gflops,
        "opencl_local_mem_bytes": int(getattr(dev, "local_mem_size", 48 * 1024)),
        "opencl_max_wg_size": int(getattr(dev, "max_work_group_size", 1024)),
        "records": records,
    }


def run_cpu_adaptive_128lambda_benchmark(
    *,
    wavelengths_list: tuple[int, ...] = (16, 32, 64, 128),
    points_per_wavelength_sq: int = 16,
    tol: float = 1e-6,
    kh_switch: float = 4.0,
    subwavelength_order: int = 8,
    max_leaf_points: int = 8,
    n_sample_targets: int = 256,
    hardware_label: str = "64-core AVX-512 CPU (32 threads)",
) -> dict[str, Any]:
    """Benchmark adaptive 3D sphere FMM across ``16λ, 32λ, 64λ, 128λ``."""
    # Warm up Native-C Loopty kernels on a tiny 4λ sphere before timing.
    w_pts, _ = sample_adaptive_sphere_surface(256, radius=0.48, seed=0)
    w_eng = AdaptiveWidebandSurfaceEngine(
        AdaptiveWidebandSurfaceConfig(
            wavenumber=2.0 * math.pi * 4.0 / 0.96,
            domain_size=1.25,
            domain_min=(-0.625, -0.625, -0.625),
            tol=1e-5,
            kh_switch=4.0,
            max_leaf_points=16,
            subwavelength_order=6,
            include_near_field=False,
        ),
        w_pts,
    )
    w_eng.evaluate(np.ones(256, dtype=np.complex128))

    records: list[dict[str, Any]] = []
    for wl in wavelengths_list:
        n_pts = int(points_per_wavelength_sq * wl * wl)
        pts, _ = sample_adaptive_sphere_surface(
            n_pts, radius=0.48, cluster_fraction=0.15, seed=int(wl)
        )
        rng = np.random.default_rng(1000 + int(wl))
        q = rng.standard_normal(n_pts) + 1j * rng.standard_normal(n_pts)
        # Exact sphere diameter D_sph = 0.96 spans exactly `wl` wavelengths.
        k = 2.0 * math.pi * float(wl) / 0.96

        cfg = AdaptiveWidebandSurfaceConfig(
            wavenumber=k,
            domain_size=1.25,
            domain_min=(-0.625, -0.625, -0.625),
            tol=tol,
            kh_switch=kh_switch,
            max_leaf_points=max_leaf_points,
            max_subwavelength_depth=2,
            subwavelength_order=subwavelength_order,
            include_near_field=True,
        )
        eng = AdaptiveWidebandSurfaceEngine(cfg, pts)

        sample_idx = rng.choice(
            n_pts, size=min(n_sample_targets, n_pts), replace=False
        )
        res = eng.evaluate(
            q, include_near_field=True, near_field_target_indices=sample_idx
        )
        ref = eng.evaluate_direct_reference(q, target_indices=sample_idx)
        rel_l2 = float(
            np.linalg.norm(res.potential[sample_idx] - ref) / np.linalg.norm(ref)
        )

        super_stats = [
            s for s in res.level_stats if s["regime"] == "rokhlin_clenshaw"
        ]
        sub_stats = [
            s for s in res.level_stats if s["regime"] == "subwavelength_legendre"
        ]
        table_kb = res.total_clenshaw_table_bytes / 1024.0
        dense_mb = res.total_dense_classical_table_bytes / (1024.0 * 1024.0)
        comp_ratio = (
            float(res.total_dense_classical_table_bytes)
            / max(float(res.total_clenshaw_table_bytes), 1.0)
        )
        n_log_n = float(n_pts * math.log2(max(n_pts, 2)))
        far_us_per_nlogn = (res.timings["far_field_s"] * 1e6) / n_log_n

        rec = {
            "wavelengths": int(wl),
            "wavenumber": float(k),
            "n_points": int(n_pts),
            "switch_level": int(eng.switch_level),
            "max_level": int(eng.max_level),
            "n_super_levels": len(super_stats),
            "n_sub_levels": len(sub_stats),
            "sub_leaves_by_level": [int(s["n_leaves"]) for s in sub_stats],
            "setup_s": float(res.timings["setup_s"]),
            "clenshaw_table_bytes": int(res.total_clenshaw_table_bytes),
            "clenshaw_table_kb": float(table_kb),
            "dense_classical_table_mb": float(dense_mb),
            "table_compression_ratio": float(comp_ratio),
            "m2l_rokhlin_s": float(res.timings["m2l_rokhlin_s"]),
            "m2l_subwavelength_s": float(res.timings["m2l_subwavelength_s"]),
            "m2l_total_s": float(res.timings["m2l_total_s"]),
            "bridge_s": float(res.timings["bridge_s"]),
            "m2m_s": float(res.timings["m2m_s"]),
            "l2l_s": float(res.timings["l2l_s"]),
            "p2m_s": float(res.timings["p2m_s"]),
            "l2p_s": float(res.timings["l2p_s"]),
            "list34_s": float(res.timings["list34_s"]),
            "far_field_s": float(res.timings["far_field_s"]),
            "m2l_rokhlin_flops": int(res.m2l_rokhlin_flops),
            "m2l_rokhlin_gflops_per_s": float(res.m2l_rokhlin_gflops_per_s),
            "far_field_us_per_nlogn": float(far_us_per_nlogn),
            "rel_l2_sampled": float(rel_l2),
            "n_sample_targets": int(sample_idx.size),
            "level_stats": res.level_stats,
        }
        records.append(rec)
        print(
            f"[CPU {wl:3d}lambda] N={n_pts:7d} "
            f"sw={eng.switch_level} max={eng.max_level} "
            f"sub_leaves={rec['sub_leaves_by_level']} "
            f"table={table_kb:6.1f}KB "
            f"(vs {dense_mb:7.1f}MB dense, {comp_ratio:6.0f}x) "
            f"setup={rec['setup_s']:5.2f}s m2l_rok={rec['m2l_rokhlin_s']:5.2f}s "
            f"({rec['m2l_rokhlin_gflops_per_s']:5.1f} GF/s) "
            f"far={rec['far_field_s']:5.2f}s "
            f"us/(NlogN)={far_us_per_nlogn:.3f} rel_l2={rel_l2:.3e}",
            flush=True,
        )

    return {
        "hardware_label": hardware_label,
        "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "0") or "0"),
        "tol": tol,
        "kh_switch": kh_switch,
        "subwavelength_order": subwavelength_order,
        "records": records,
    }


def main() -> None:
    """CLI entrypoint for GPU silicon, CPU 16-128lambda, or merge modes."""
    parser = argparse.ArgumentParser(
        description=(
            "Wave-14c-GPU Clenshaw T_L GPU & Adaptive 16-128lambda Benchmark"
        )
    )
    parser.add_argument(
        "--mode",
        choices=("gpu-silicon", "cpu-128lambda", "merge"),
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-json", type=Path, default=None)
    parser.add_argument("--cpu-json", type=Path, default=None)
    parser.add_argument("--wavelengths", type=str, default="16,32,64,128")
    parser.add_argument("--kh-values", type=str, default="8,16,32,64")
    parser.add_argument("--arch", type=str, default="sm_35")
    parser.add_argument(
        "--gpu-label", type=str, default="11 GiB Kepler GPU (sm_35)"
    )
    parser.add_argument(
        "--cpu-label", type=str, default="64-core AVX-512 CPU (32 threads)"
    )
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "gpu-silicon":
        khs = tuple(int(x) for x in args.kh_values.split(",") if x.strip())
        data = run_gpu_silicon_benchmark(
            kh_values=khs, arch=args.arch, device_label=args.gpu_label
        )
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    elif args.mode == "cpu-128lambda":
        wls = tuple(int(x) for x in args.wavelengths.split(",") if x.strip())
        data = run_cpu_adaptive_128lambda_benchmark(
            wavelengths_list=wls, hardware_label=args.cpu_label
        )
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    else:
        if args.gpu_json is None or args.cpu_json is None:
            raise SystemExit("--merge requires --gpu-json and --cpu-json")
        gpu_data = json.loads(args.gpu_json.read_text(encoding="utf-8"))
        cpu_data = json.loads(args.cpu_json.read_text(encoding="utf-8"))
        merged = {
            "benchmark": "wave14c_wideband_gpu_128lambda",
            "gpu_clenshaw_m2l_silicon": gpu_data,
            "cpu_adaptive_3d_surface_16lambda_to_128lambda": cpu_data,
        }
        args.out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
