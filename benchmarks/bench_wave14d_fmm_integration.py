# SPDX-License-Identifier: MIT
"""32-thread AVX-512 Head-to-Head Benchmark for Wave-14d FMM Integration.

Benchmarks:
1. ``uni_L5_q8`` (``2.10M`` DOFs, ``q = 8``, ``n_q = 512``) ``L2P`` & ``P2M``
   ablation comparing legacy strided Loopty (4096-byte cache aliasing),
   transposed unit-stride Loopty, chunked BLAS GEMM + Loopty OpenMP
   scatter/gather, and Wave-14d factored AVX-512 ``l2p_laplace_3d``.
2. ``ExpM2L`` Wave-14d Schmidt solid-harmonic setup speedup vs ``lpmv`` and
   overflow-free evaluation past ``p = 85``.
3. Full 32-thread AVX-512 head-to-head volume FMM comparison on
   ``uni_L5_q6`` (``884,736`` DOFs) and ``uni_L5_q8`` (``2,097,152`` DOFs)
   for 3D Laplace & Yukawa comparing ``ExpM2L`` (AVX-512 + Cyclic RSR +
   Wave-14d Schmidt setup) vs ``TaylorM2L`` (``basis="auto"``/``"legendre"``
   + Cyclic RSR + fast ``L2P``/``P2M``) — both at full strength.
4. ``UnifiedBoxCodeSolver`` Wave-14d scattered ``O(p^2)`` ``P2M``/``L2P``
   far-field path vs box-proxy path parity and speedup.

Output JSON uses neutral hardware labels only (zero hostnames, usernames, or
private infrastructure paths).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import lpmv

import pyopencl as cl
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.native_c_backend import HostScratchPool
from volumential.fmm.exp_m2l import (
    eval_regular_solid_harmonics,
    make_exp_m2l_solver,
)
from volumential.fmm.pde_recurrence import l2p_laplace_3d, pack_csr_box_chunks
from volumential.fmm.taylor_m2l import make_taylor_m2l_solver
from volumential.fmm.taylor_m2l._native_c import (
    _l2p_knl,
    _p2m_knl,
    run_taylor_l2p_native_c,
    run_taylor_p2m_native_c,
)
from volumential.fmm.unified_boxcode import make_unified_boxcode_solver
from volumential.mesh.meshgen import MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 error ``||a - b||_2 / ||b||_2``."""
    denom = max(float(np.linalg.norm(b)), 1e-30)
    return float(np.linalg.norm(a - b) / denom)


def _legacy_lpmv_solid_harmonics(
    order: int, x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Legacy ``scipy.special.lpmv`` + ``math.factorial`` Schmidt evaluator."""
    p = int(order)
    r = np.sqrt(x * x + y * y + z * z)
    safe_r = np.where(r > 0.0, r, 1.0)
    u = np.where(r > 0.0, np.clip(z / safe_r, -1.0, 1.0), 1.0)
    phi = np.arctan2(y, x)
    out = np.zeros((*r.shape, (p + 1) ** 2), dtype=np.float64)
    rn = np.ones_like(r)
    for n in range(p + 1):
        base = n * n
        out[..., base] = lpmv(0, n, u) * rn
        for k in range(1, n + 1):
            norm = math.sqrt(
                2.0 * math.factorial(n - k) / float(math.factorial(n + k))
            )
            pnk = ((-1) ** k) * lpmv(k, n, u) * norm * rn
            out[..., base + 2 * k - 1] = pnk * np.cos(k * phi)
            out[..., base + 2 * k] = pnk * np.sin(k * phi)
        rn = rn * r
    return out


def _bench_l2p_p2m_ablation(
    n_repeats: int = 5,
) -> list[dict[str, Any]]:
    """Micro-benchmark ``L2P`` & ``P2M`` on ``uni_L5_q8`` (``4096`` leaves,
    ``q = 8``, ``n_q = 512``, ``2,097,152`` DOFs).
    """
    from numpy.polynomial.legendre import leggauss

    rng = np.random.default_rng(1401)
    n_boxes = 4096
    q = 8
    n_q = q**3
    n_pts = n_boxes * n_q
    xi_1d, _ = leggauss(q)
    xi_u = 0.5 * xi_1d
    gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
    pts_unit = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

    centers = np.zeros((n_boxes, 3), dtype=np.float64)
    radii = np.ones(n_boxes, dtype=np.float64)
    starts = np.arange(0, n_pts, n_q, dtype=np.int64)
    ends = starts + n_q
    pts_all = np.tile(pts_unit, (n_boxes, 1))
    chunks_l2p = pack_csr_box_chunks(
        starts, ends, centers, radii, pts_all, vec_w=8, dtype=np.float64
    )

    # Realistic non-identity intra-box permutation matching BoxTree leaf ordering
    perm_box = rng.permutation(n_q).astype(np.int32)
    box_gidx = np.ascontiguousarray(
        starts[:, None].astype(np.int32) + perm_box[None, :], dtype=np.int32
    )
    src_idx = np.arange(n_boxes, dtype=np.int32)
    scratch = HostScratchPool()

    out_rows: list[dict[str, Any]] = []
    for order in (14, 18):
        n_modes = (order + 1) ** 2
        b_mat = eval_regular_solid_harmonics(
            order, pts_unit[:, 0], pts_unit[:, 1], pts_unit[:, 2], kappa_b=0.0
        )
        p2m_mat = np.ascontiguousarray(b_mat, dtype=np.float64)
        p2m_mat_t = np.ascontiguousarray(b_mat.T, dtype=np.float64)
        l2p_mat = np.ascontiguousarray(b_mat.T, dtype=np.float64)
        l2p_mat_t = np.ascontiguousarray(b_mat, dtype=np.float64)

        loc = np.ascontiguousarray(
            rng.standard_normal((n_boxes, n_modes)), dtype=np.float64
        )
        w = np.ascontiguousarray(rng.standard_normal(n_pts), dtype=np.float64)

        # Warmup + time each L2P candidate
        pot_leg = np.zeros(n_pts, dtype=np.float64)
        leg_knl = _l2p_knl(np.dtype(np.float64).str, False)
        leg_knl(
            loc=loc, src_idx=src_idx, l2p_mat=l2p_mat, box_gidx=box_gidx, pot=pot_leg
        )
        t_leg = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            leg_knl(
                loc=loc,
                src_idx=src_idx,
                l2p_mat=l2p_mat,
                box_gidx=box_gidx,
                pot=pot_leg,
            )
            t_leg.append((time.perf_counter() - t0) * 1e3)

        pot_contig = np.zeros(n_pts, dtype=np.float64)
        run_taylor_l2p_native_c(
            loc,
            src_idx,
            l2p_mat,
            box_gidx,
            pot_contig,
            accumulate=False,
            l2p_mat_t=l2p_mat_t,
            mode="loopty",
        )
        t_contig = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            run_taylor_l2p_native_c(
                loc,
                src_idx,
                l2p_mat,
                box_gidx,
                pot_contig,
                accumulate=False,
                l2p_mat_t=l2p_mat_t,
                mode="loopty",
            )
            t_contig.append((time.perf_counter() - t0) * 1e3)

        pot_gemm = np.zeros(n_pts, dtype=np.float64)
        run_taylor_l2p_native_c(
            loc,
            src_idx,
            l2p_mat,
            box_gidx,
            pot_gemm,
            accumulate=False,
            scratch_pool=scratch,
            mode="gemm",
        )
        t_gemm = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            run_taylor_l2p_native_c(
                loc,
                src_idx,
                l2p_mat,
                box_gidx,
                pot_gemm,
                accumulate=False,
                scratch_pool=scratch,
                mode="gemm",
            )
            t_gemm.append((time.perf_counter() - t0) * 1e3)

        pot_w14d = l2p_laplace_3d(
            starts,
            ends,
            centers,
            radii,
            pts_all,
            loc,
            order,
            normalization="schmidt",
            backend="loopty-c",
            chunks=chunks_l2p,
        )
        t_w14d = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            pot_w14d = l2p_laplace_3d(
                starts,
                ends,
                centers,
                radii,
                pts_all,
                loc,
                order,
                normalization="schmidt",
                backend="loopty-c",
                chunks=chunks_l2p,
            )
            t_w14d.append((time.perf_counter() - t0) * 1e3)

        # P2M ablation
        mp_leg = np.zeros((n_boxes, n_modes), dtype=np.float64)
        p2m_old = _p2m_knl(np.dtype(np.float64).str)
        p2m_old(
            src_weights=w,
            box_gidx=box_gidx,
            p2m_mat=p2m_mat,
            dst_idx=src_idx,
            mpole=mp_leg,
        )
        t_p2m_leg = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            p2m_old(
                src_weights=w,
                box_gidx=box_gidx,
                p2m_mat=p2m_mat,
                dst_idx=src_idx,
                mpole=mp_leg,
            )
            t_p2m_leg.append((time.perf_counter() - t0) * 1e3)

        mp_gemm = np.zeros((n_boxes, n_modes), dtype=np.float64)
        run_taylor_p2m_native_c(
            w,
            box_gidx,
            p2m_mat,
            src_idx,
            mp_gemm,
            p2m_mat_t=p2m_mat_t,
            scratch_pool=scratch,
            mode="gemm",
        )
        t_p2m_gemm = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            run_taylor_p2m_native_c(
                w,
                box_gidx,
                p2m_mat,
                src_idx,
                mp_gemm,
                p2m_mat_t=p2m_mat_t,
                scratch_pool=scratch,
                mode="gemm",
            )
            t_p2m_gemm.append((time.perf_counter() - t0) * 1e3)

        # Verify exact parity
        assert _rel_l2(pot_contig, pot_leg) < 1e-13
        assert _rel_l2(pot_gemm, pot_leg) < 1e-13
        assert _rel_l2(pot_w14d, pot_leg[box_gidx].ravel()) < 1e-13
        assert _rel_l2(mp_gemm, mp_leg) < 1e-13

        med_leg = statistics.median(t_leg)
        med_contig = statistics.median(t_contig)
        med_gemm = statistics.median(t_gemm)
        med_w14d = statistics.median(t_w14d)
        med_p2m_leg = statistics.median(t_p2m_leg)
        med_p2m_gemm = statistics.median(t_p2m_gemm)

        out_rows.append(
            {
                "n_boxes": n_boxes,
                "q_order": q,
                "n_q": n_q,
                "n_dofs": n_pts,
                "order": order,
                "n_modes": n_modes,
                "l2p_legacy_strided_ms": round(med_leg, 3),
                "l2p_contig_loopty_ms": round(med_contig, 3),
                "l2p_chunked_gemm_ms": round(med_gemm, 3),
                "l2p_wave14d_avx512_ms": round(med_w14d, 3),
                "l2p_speedup_gemm_vs_legacy": round(med_leg / med_gemm, 2),
                "l2p_speedup_contig_vs_legacy": round(med_leg / med_contig, 2),
                "p2m_legacy_strided_ms": round(med_p2m_leg, 3),
                "p2m_chunked_gemm_ms": round(med_p2m_gemm, 3),
                "p2m_speedup_gemm_vs_legacy": round(med_p2m_leg / med_p2m_gemm, 2),
            }
        )
    return out_rows


def _bench_exp_m2l_schmidt_setup(n_repeats: int = 5) -> list[dict[str, Any]]:
    """Measure Wave-14d Schmidt ``eval_regular_solid_harmonics`` setup speedup."""
    reps = max(1, int(n_repeats))
    rng = np.random.default_rng(1402)
    pts = rng.uniform(-0.5, 0.5, size=(512, 3))
    rows: list[dict[str, Any]] = []
    for p in (10, 14, 18, 24, 36, 48):
        # Warmup
        new_v = eval_regular_solid_harmonics(
            p, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=0.0
        )
        old_v = _legacy_lpmv_solid_harmonics(p, pts[:, 0], pts[:, 1], pts[:, 2])
        rel = _rel_l2(new_v, old_v)

        t_old_list = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _legacy_lpmv_solid_harmonics(p, pts[:, 0], pts[:, 1], pts[:, 2])
            t_old_list.append((time.perf_counter() - t0) * 1e3)
        t_new_list = []
        for _ in range(reps):
            t0 = time.perf_counter()
            eval_regular_solid_harmonics(
                p, pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=0.0
            )
            t_new_list.append((time.perf_counter() - t0) * 1e3)
        med_old = statistics.median(t_old_list)
        med_new = statistics.median(t_new_list)
        rows.append(
            {
                "order": p,
                "n_modes": (p + 1) ** 2,
                "n_pts": 512,
                "legacy_lpmv_ms": round(med_old, 3),
                "wave14d_schmidt_ms": round(med_new, 3),
                "speedup": round(med_old / max(med_new, 1e-6), 2),
                "rel_l2_err": rel,
            }
        )
    # Overflow-free check at p = 90
    pts90 = rng.uniform(-0.25, 0.25, size=(32, 3))
    t0 = time.perf_counter()
    v90 = eval_regular_solid_harmonics(
        90, pts90[:, 0], pts90[:, 1], pts90[:, 2], kappa_b=0.0
    )
    rows.append(
        {
            "order": 90,
            "n_modes": 91 * 91,
            "n_pts": 32,
            "wave14d_schmidt_ms": round((time.perf_counter() - t0) * 1e3, 3),
            "all_finite": bool(np.all(np.isfinite(v90))),
        }
    )
    return rows


def _time_far_field_engine(
    eng: Any,
    sw: np.ndarray,
    ones: np.ndarray,
    *,
    n_repeats: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run first-call + warm-repeat timed far-field solves with stage breakdown."""
    t_first: dict[str, Any] = {}
    t0 = time.perf_counter()
    pot = eng.solve(sw, ones, exclude_list1=True, timing_data=t_first)
    first_ms = (time.perf_counter() - t0) * 1e3

    warm_totals: list[float] = []
    stage_samples: dict[str, list[float]] = {
        "form_multipoles": [],
        "coarsen_multipoles": [],
        "multipole_to_local": [],
        "refine_locals": [],
        "eval_locals": [],
    }
    for _ in range(n_repeats):
        td: dict[str, Any] = {}
        t0 = time.perf_counter()
        pot = eng.solve(sw, ones, exclude_list1=True, timing_data=td)
        warm_totals.append((time.perf_counter() - t0) * 1e3)
        for st_k, st_list in stage_samples.items():
            val = td.get(st_k, 0.0)
            if isinstance(val, dict):
                val = val.get("wall_time", val.get("process_elapsed", 0.0))
            st_list.append(float(val) * 1e3)

    med_total = statistics.median(warm_totals)
    min_total = min(warm_totals)
    stages_med = {
        k: round(statistics.median(v), 3) for k, v in stage_samples.items()
    }
    pot_h = np.asarray(pot.get() if hasattr(pot, "get") else pot)
    n_dofs = int(sw.size)
    return pot_h, {
        "order": int(eng.order),
        "n_modes": int(getattr(eng, "n_modes", (eng.order + 1) ** 2)),
        "basis_kind": str(getattr(eng, "basis_kind", "schmidt_sh")),
        "m2m_mode": str(getattr(eng, "m2m_mode", "auto")),
        "first_total_ms": round(first_ms, 3),
        "warm_total_median_ms": round(med_total, 3),
        "warm_total_min_ms": round(min_total, 3),
        "warm_samples_ms": [round(x, 3) for x in warm_totals],
        "mdof_per_sec": round((n_dofs / 1e6) / (med_total * 1e-3), 3),
        "stages_ms": stages_med,
    }


def _bench_head_to_head_volume_fmm(
    queue: cl.CommandQueue,
    *,
    n_repeats: int = 5,
) -> list[dict[str, Any]]:
    """Run 32-thread AVX-512 head-to-head on ``uni_L5_q6`` & ``uni_L5_q8``."""
    actx = PyOpenCLArrayContext(queue)
    rng = np.random.default_rng(1403)
    results: list[dict[str, Any]] = []

    case_specs = [
        (
            "uni_L5_q6_laplace_fp64_1e-9",
            6,
            5,
            "laplace",
            0.0,
            1e-9,
            "fp64",
            np.float64,
            14,
            18,
        ),
        (
            "uni_L5_q6_yukawa_fp64_1e-9",
            6,
            5,
            "yukawa",
            2.0,
            1e-9,
            "fp64",
            np.float64,
            14,
            18,
        ),
        (
            "uni_L5_q6_laplace_fp32_1e-5",
            6,
            5,
            "laplace",
            0.0,
            1e-5,
            "fp32",
            np.float32,
            8,
            10,
        ),
        (
            "uni_L5_q8_laplace_fp64_1e-9",
            8,
            5,
            "laplace",
            0.0,
            1e-9,
            "fp64",
            np.float64,
            14,
            18,
        ),
        (
            "uni_L5_q8_yukawa_fp64_1e-9",
            8,
            5,
            "yukawa",
            2.0,
            1e-9,
            "fp64",
            np.float64,
            14,
            18,
        ),
    ]

    mesh_cache: dict[tuple[int, int], Any] = {}
    for (
        case_name,
        q_ord,
        nlevels_mesh,
        ktype,
        kappa,
        tol,
        prec,
        dt,
        p_eq_acc,
        p_eq_p,
    ) in case_specs:
        mkey = (q_ord, nlevels_mesh)
        if mkey not in mesh_cache:
            mesh = MeshGen3D(q_ord, nlevels_mesh, a=0, b=1, queue=queue)
            tree = build_particle_tree_from_box_tree(
                actx, mesh.boxtree, mesh.get_q_points()
            )
            mesh_cache[mkey] = tree
        tree = mesh_cache[mkey]
        n_dofs = int(tree.nsources)
        sw = rng.standard_normal(n_dofs).astype(dt)
        ones = np.ones(n_dofs, dtype=dt)
        kw = {"kappa": kappa} if ktype == "yukawa" else {}

        print(
            f"[bench] {case_name} (n_dofs={n_dofs:,}, q={q_ord}, prec={prec})",
            flush=True,
        )

        # 1. ExpM2L (#398 AVX-512 + Cyclic RSR + Wave-14d Schmidt setup)
        eng_exp = make_exp_m2l_solver(
            queue,
            tree,
            quad_order=q_ord,
            kernel_type=ktype,
            tol=tol,
            order=p_eq_p,
            precision=prec,
            dtype=dt,
            backend="loopty-c",
            pde_conforming=False,
            **kw,
        )
        pot_exp, stats_exp = _time_far_field_engine(
            eng_exp, sw, ones, n_repeats=n_repeats
        )

        # 2. TaylorM2L basis="auto" ("recurrence" + Cyclic RSR + fast L2P/P2M) eq-acc
        eng_auto_acc = make_taylor_m2l_solver(
            queue,
            tree,
            quad_order=q_ord,
            kernel_type=ktype,
            tol=tol,
            order=p_eq_acc,
            precision=prec,
            dtype=dt,
            basis="auto",
            backend="loopty-c",
            pde_conforming=False,
            **kw,
        )
        pot_auto_acc, stats_auto_acc = _time_far_field_engine(
            eng_auto_acc, sw, ones, n_repeats=n_repeats
        )
        stats_auto_acc["rel_l2_vs_exp_m2l"] = _rel_l2(pot_auto_acc, pot_exp)

        # 3. TaylorM2L basis="auto" ("recurrence" + Cyclic RSR + fast L2P/P2M) eq-p
        eng_auto_p = make_taylor_m2l_solver(
            queue,
            tree,
            quad_order=q_ord,
            kernel_type=ktype,
            tol=tol,
            order=p_eq_p,
            precision=prec,
            dtype=dt,
            basis="auto",
            backend="loopty-c",
            pde_conforming=False,
            **kw,
        )
        pot_auto_p, stats_auto_p = _time_far_field_engine(
            eng_auto_p, sw, ones, n_repeats=n_repeats
        )
        stats_auto_p["rel_l2_vs_exp_m2l"] = _rel_l2(pot_auto_p, pot_exp)

        # 4. TaylorM2L basis="legendre" (Cyclic RSR + fast L2P/P2M) eq-acc
        eng_leg_acc = make_taylor_m2l_solver(
            queue,
            tree,
            quad_order=q_ord,
            kernel_type=ktype,
            tol=tol,
            order=p_eq_acc,
            precision=prec,
            dtype=dt,
            basis="legendre",
            backend="loopty-c",
            pde_conforming=False,
            **kw,
        )
        pot_leg_acc, stats_leg_acc = _time_far_field_engine(
            eng_leg_acc, sw, ones, n_repeats=n_repeats
        )
        stats_leg_acc["rel_l2_vs_exp_m2l"] = _rel_l2(pot_leg_acc, pot_exp)

        results.append(
            {
                "case": case_name,
                "kernel_type": ktype,
                "kappa": kappa,
                "q_order": q_ord,
                "n_dofs": n_dofs,
                "tol": tol,
                "precision": prec,
                "exp_m2l": stats_exp,
                "taylor_auto_eq_acc": stats_auto_acc,
                "taylor_auto_eq_p": stats_auto_p,
                "taylor_legendre_eq_acc": stats_leg_acc,
            }
        )
    return results


def _bench_unified_boxcode_scattered(
    queue: cl.CommandQueue,
    *,
    n_repeats: int = 3,
) -> dict[str, Any]:
    """Compare ``UnifiedBoxCodeSolver`` recurrence vs proxy far-field path."""
    rng = np.random.default_rng(1404)
    n_pts = 16384
    pts = rng.uniform(0.0, 1.0, size=(n_pts, 3))
    wts = rng.standard_normal(n_pts)

    s_proxy = make_unified_boxcode_solver(
        queue,
        dim=3,
        tol=1e-9,
        kernel_type="laplace",
        list1_mode="direct_p2p",
        level=3,
        backend="loopty-c",
        far_field_p2m_mode="proxy",
    )
    s_rec = make_unified_boxcode_solver(
        queue,
        dim=3,
        tol=1e-9,
        kernel_type="laplace",
        list1_mode="direct_p2p",
        level=3,
        backend="loopty-c",
        far_field_p2m_mode="recurrence",
    )
    # Warmup
    r_p = s_proxy.solve_points(pts, wts)
    r_r = s_rec.solve_points(pts, wts)
    rel = _rel_l2(r_r.potential, r_p.potential)

    t_p_far, t_r_far = [], []
    for _ in range(n_repeats):
        t_p_far.append(s_proxy.solve_points(pts, wts).timing_ms["far_field_ms"])
        t_r_far.append(s_rec.solve_points(pts, wts).timing_ms["far_field_ms"])
    med_p = statistics.median(t_p_far)
    med_r = statistics.median(t_r_far)
    return {
        "dim": 3,
        "kernel_type": "laplace",
        "n_pts": n_pts,
        "level": 3,
        "tol": 1e-9,
        "proxy_far_field_ms": round(med_p, 3),
        "recurrence_far_field_ms": round(med_r, 3),
        "far_field_speedup": round(med_p / max(med_r, 1e-6), 2),
        "rel_l2_parity": rel,
    }


def main() -> None:
    """CLI entrypoint running the full Wave-14d FMM integration benchmark."""
    parser = argparse.ArgumentParser(
        description="Wave-14d FMM integration 32-thread AVX-512 benchmark"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="benchmarks/results/wave14d_fmm_integration_bench.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of warm repeats per timing measurement",
    )
    args = parser.parse_args()

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    dev = queue.device
    plat = dev.platform

    t_all = time.perf_counter()
    print("[1/4] Running uni_L5_q8 L2P/P2M ablation...", flush=True)
    ablation = _bench_l2p_p2m_ablation(n_repeats=args.repeats)
    print("[2/4] Running ExpM2L Schmidt setup speedup...", flush=True)
    setup_rows = _bench_exp_m2l_schmidt_setup(n_repeats=args.repeats)
    print("[3/4] Running 3D volume FMM head-to-head...", flush=True)
    h2h = _bench_head_to_head_volume_fmm(queue, n_repeats=args.repeats)
    print("[4/4] Running UnifiedBoxCode scattered vs proxy...", flush=True)
    ubc = _bench_unified_boxcode_scattered(queue, n_repeats=args.repeats)

    payload: dict[str, Any] = {
        "benchmark": "wave14d_fmm_integration_head_to_head",
        "hardware": "64-core AVX-512 CPU (32 threads)",
        "environment": {
            "cpu_class": "64-core AVX-512 CPU (32 threads)",
            "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "32")),
            "backend": "loopty-c",
            "cpu_only_isolation": True,
            "opencl_platform": str(plat.name).strip(),
            "opencl_device": str(dev.name).strip(),
            "opencl_driver": str(dev.driver_version).strip(),
            "cpu_fma": True,
            "compile_cache_state": "warm_repeats_after_warmup",
            "numpy_version": str(np.__version__),
        },
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "l2p_p2m_ablation_uni_L5_q8": ablation,
        "exp_m2l_schmidt_setup_speedup": setup_rows,
        "head_to_head_3d_volume_fmm": h2h,
        "unified_boxcode_scattered_far_field": ubc,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
