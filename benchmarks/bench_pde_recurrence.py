# SPDX-License-Identifier: MIT
"""Wave-14d Benchmark: Compiled $O(p^2)$ Recurrence vs Dense Legendre $O(p^5)$.

Measures on a neutral CPU target (e.g. ``64-core AVX-512 CPU (32 threads)``):

1. Scattered-point ``P2M`` & ``L2P`` wall time and throughput
   (``N = 262,144`` points across ``4,096`` boxes, ``64`` pts/box) across
   ``p = 8, 12, 16, 20, 24, 32`` for:
   - 3D Laplace (value, value+grad, dipole),
   - 3D Helmholtz (``k = 2.5``),
   - 3D Yukawa (``kappa = 2.5``),
   - 3D Anisotropic convection--diffusion,
   - 3D Stokes Lamb (velocity + pressure),
   compared directly against a BLAS-backed dense Legendre :math:`O(p^5)`
   baseline.
2. One-time basis setup time and table memory (:math:`O(1)` recurrence tables
   vs 3D parity-blocked Legendre PDE nullspace QR/SVD for ``p = 8 .. 24``).
3. Weighted :math:`L^2` conditioning (:math:`\\kappa_2` on ball and cube, raw
   and equilibrated) across ``p = 4 .. 36``.

Saves privacy-clean JSON results (no hostnames, usernames, or private paths)
to ``benchmarks/results/wave14d_pde_recurrence_bench.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander

from volumential.fmm.exp_m2l import eval_regular_solid_harmonics
from volumential.fmm.pde_recurrence import (
    detect_pde_symmetry,
    eval_laplace_3d,
    l2p_anisotropic_3d,
    l2p_helmholtz_3d,
    l2p_laplace_3d,
    l2p_laplace_grad_3d,
    l2p_stokes_3d,
    l2p_yukawa_3d,
    measure_basis_conditioning,
    p2m_anisotropic_3d,
    p2m_helmholtz_3d,
    p2m_laplace_3d,
    p2m_laplace_dipole_3d,
    p2m_stokes_3d,
    p2m_yukawa_3d,
    pack_csr_box_chunks,
    stokes_3d_mode_slices,
)
from volumential.fmm.pde_recurrence.compiled_kernels import _tables_3d_2d


# ---------------------------------------------------------------------------
# Dense Legendre Nullspace Setup & O(p^5) Scattered P2M/L2P Baseline
# ---------------------------------------------------------------------------


def _legendre_diff2_1d(order: int) -> np.ndarray:
    """Exact 1D second-derivative matrix on orthonormal Legendre polynomials
    :math:`\\hat{P}_n(u) = \\sqrt{2n+1} P_n(2u)` over :math:`[-1/2, 1/2]`.
    """
    p = int(order)
    d1 = np.zeros((p + 1, p + 1), dtype=np.float64)
    for n in range(1, p + 1):
        sn = math.sqrt(2.0 * n + 1.0)
        for k in range(n - 1, -1, -2):
            d1[k, n] = 2.0 * sn * math.sqrt(2.0 * k + 1.0)
    return d1 @ d1


def build_legendre_laplace_3d_nullspace(
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3D parity-blocked orthonormal Legendre Laplace nullspace basis
    ``Q (N_full, (p+1)^2)`` and multi-index array ``ids (N_full, 3)``.
    """
    p = int(order)
    ids_list = [
        (a, b, g)
        for a in range(p + 1)
        for b in range(p + 1 - a)
        for g in range(p + 1 - a - b)
    ]
    ids = np.asarray(ids_list, dtype=np.int32)
    n_full = int(ids.shape[0])
    n_modes = (p + 1) * (p + 1)
    d2 = _legendre_diff2_1d(p)

    # Parity blocks by (a&1, b&1, g&1)
    parities = ((ids[:, 0] & 1) << 2) | ((ids[:, 1] & 1) << 1) | (ids[:, 2] & 1)
    degs = ids[:, 0] + ids[:, 1] + ids[:, 2]

    q_cols: list[np.ndarray] = []
    for par in range(8):
        col_mask = np.flatnonzero(parities == par)
        row_mask = np.flatnonzero((parities == par) & (degs <= p - 2))
        nb = int(col_mask.size)
        mr = int(row_mask.size)
        if nb == 0:
            continue
        if mr == 0:
            blk = np.zeros((n_full, nb), dtype=np.float64)
            blk[col_mask, np.arange(nb)] = 1.0
            q_cols.append(blk)
            continue
        c_ids = ids[col_mask]
        r_ids = ids[row_mask]
        c_map = {
            (int(c_ids[j, 0]), int(c_ids[j, 1]), int(c_ids[j, 2])): j
            for j in range(nb)
        }
        l_blk = np.zeros((mr, nb), dtype=np.float64)
        for i in range(mr):
            a, b, g = int(r_ids[i, 0]), int(r_ids[i, 1]), int(r_ids[i, 2])
            for a2 in range(a + 2, p - b - g + 1, 2):
                l_blk[i, c_map[(a2, b, g)]] += d2[a, a2]
            for b2 in range(b + 2, p - a - g + 1, 2):
                l_blk[i, c_map[(a, b2, g)]] += d2[b, b2]
            for g2 in range(g + 2, p - a - b + 1, 2):
                l_blk[i, c_map[(a, b, g2)]] += d2[g, g2]
        # Nullspace via complete QR of L^T (identical to parity-blocked Legendre QR)
        q_full, _ = np.linalg.qr(l_blk.T, mode="complete")
        nf = nb - mr
        blk = np.zeros((n_full, nf), dtype=np.float64)
        blk[col_mask, :] = q_full[:, mr:]
        q_cols.append(blk)

    q_mat = np.ascontiguousarray(np.concatenate(q_cols, axis=1), dtype=np.float64)
    assert q_mat.shape == (n_full, n_modes)
    return q_mat, ids


def _dense_legendre_p2m_l2p_batch(
    pts_rel: np.ndarray,
    charges: np.ndarray,
    locals_arr: np.ndarray,
    ids: np.ndarray,
    q_mat: np.ndarray,
    order: int,
    n_boxes: int,
    pts_per_box: int,
    *,
    batch_boxes: int = 64,
) -> tuple[float, float]:
    """Time BLAS-backed dense Legendre O(p^5) scattered P2M & L2P over all boxes."""
    p = int(order)
    s_norm = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    ia, ib, ig = ids[:, 0], ids[:, 1], ids[:, 2]
    n_modes = q_mat.shape[1]

    # Time P2M: assemble V_full (M_batch, N_full), sum per box, contract with Q
    mp_out = np.empty((n_boxes, n_modes), dtype=np.float64)
    t0 = time.perf_counter()
    for b0 in range(0, n_boxes, batch_boxes):
        b1 = min(b0 + batch_boxes, n_boxes)
        nb = b1 - b0
        p0, p1 = b0 * pts_per_box, b1 * pts_per_box
        sub = pts_rel[p0:p1]
        vx = legvander(sub[:, 0], p) * s_norm[None, :]
        vy = legvander(sub[:, 1], p) * s_norm[None, :]
        vz = legvander(sub[:, 2], p) * s_norm[None, :]
        v_full = vx[:, ia] * vy[:, ib] * vz[:, ig]  # O(M * p^3)
        # Box reduction O(N * p^3) + Q projection O(n_boxes * p^5)
        wv = v_full * charges[p0:p1, None]
        box_full = wv.reshape(nb, pts_per_box, -1).sum(axis=1)
        mp_out[b0:b1] = box_full @ q_mat
    t_p2m = time.perf_counter() - t0

    # Time L2P: expand locals to full Legendre (nb, N_full) via Q, then evaluate
    pot_out = np.empty(n_boxes * pts_per_box, dtype=np.float64)
    t0 = time.perf_counter()
    for b0 in range(0, n_boxes, batch_boxes):
        b1 = min(b0 + batch_boxes, n_boxes)
        nb = b1 - b0
        p0, p1 = b0 * pts_per_box, b1 * pts_per_box
        sub = pts_rel[p0:p1]
        vx = legvander(sub[:, 0], p) * s_norm[None, :]
        vy = legvander(sub[:, 1], p) * s_norm[None, :]
        vz = legvander(sub[:, 2], p) * s_norm[None, :]
        v_full = vx[:, ia] * vy[:, ib] * vz[:, ig]
        loc_full = locals_arr[b0:b1] @ q_mat.T  # (nb, N_full)
        pot_b = np.einsum(
            "bpk,bk->bp", v_full.reshape(nb, pts_per_box, -1), loc_full
        )
        pot_out[p0:p1] = pot_b.ravel()
    t_l2p = time.perf_counter() - t0
    return t_p2m, t_l2p


def _time_min_median(fn, repeats: int = 5) -> tuple[float, float]:
    """Warm up once, then run *repeats* times and return ``(min_s, median_s)``."""
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return float(times[0]), float(times[len(times) // 2])


def run_benchmark(
    *,
    n_boxes: int = 4096,
    pts_per_box: int = 64,
    orders: tuple[int, ...] = (8, 12, 16, 20, 24, 32),
    repeats: int = 5,
    hardware_label: str = "64-core AVX-512 CPU (32 threads)",
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the full Wave-14d scattered P2M/L2P, setup, and conditioning suite."""
    n_pts = n_boxes * pts_per_box
    rng = np.random.default_rng(202612)

    box_starts = np.arange(0, n_pts, pts_per_box, dtype=np.int64)
    box_ends = box_starts + pts_per_box
    centers = rng.uniform(-10.0, 10.0, size=(n_boxes, 3))
    half_h = 0.25
    radii = np.full(n_boxes, math.sqrt(3.0) * half_h, dtype=np.float64)
    pts_rel = rng.uniform(-half_h, half_h, size=(n_pts, 3))
    pts = np.repeat(centers, pts_per_box, axis=0) + pts_rel
    pts_rel_unit = np.ascontiguousarray(pts_rel / half_h, dtype=np.float64)

    charges = rng.standard_normal(n_pts)
    dipoles = rng.standard_normal((n_pts, 3))
    chunks = pack_csr_box_chunks(
        box_starts, box_ends, centers, radii, pts, vec_w=8, dtype=np.float64
    )

    a_aniso = np.array([[2.0, 0.35, -0.2], [0.35, 1.5, 0.25], [-0.2, 0.25, 1.8]])
    sym_cd = detect_pde_symmetry(
        "convection_diffusion",
        dim=3,
        drift=[0.8, -0.5, 0.4],
        anisotropy=a_aniso,
    )

    scattered_results: list[dict[str, Any]] = []
    for p in orders:
        n_modes = (p + 1) * (p + 1)
        loc = rng.standard_normal((n_boxes, n_modes))
        entry: dict[str, Any] = {
            "order": p,
            "n_modes": n_modes,
            "n_pts": n_pts,
            "n_boxes": n_boxes,
        }

        # 1. 3D Laplace P2M & L2P
        t_p2m, _ = _time_min_median(
            lambda p=p: p2m_laplace_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_laplace_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_g, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_laplace_grad_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_p2m_d, _ = _time_min_median(
            lambda p=p: p2m_laplace_dipole_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                dipoles,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )

        # 2. 3D Helmholtz & Yukawa
        t_p2m_h, _ = _time_min_median(
            lambda p=p: p2m_helmholtz_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                2.5,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_h, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_helmholtz_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                2.5,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_p2m_y, _ = _time_min_median(
            lambda p=p: p2m_yukawa_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                2.5,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_y, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_yukawa_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                2.5,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )

        # 3. 3D Anisotropic Conv-Diff
        t_p2m_cd, _ = _time_min_median(
            lambda p=p: p2m_anisotropic_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                sym_cd,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_cd, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_anisotropic_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                sym_cd,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )

        # 4. 3D Stokes Lamb
        n_st = sum(stokes_3d_mode_slices(p))
        loc_st = rng.standard_normal((n_boxes, n_st))
        t_p2m_st, _ = _time_min_median(
            lambda p=p: p2m_stokes_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                dipoles,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_st, _ = _time_min_median(
            lambda p=p, loc_st=loc_st: l2p_stokes_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc_st,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )

        # 5. Dense Legendre baseline (subsample 512 boxes at p=32, scaled cleanly)
        q_leg, ids_leg = build_legendre_laplace_3d_nullspace(p)
        scale_boxes = n_boxes if p <= 24 else 512
        leg_p2m_raw, leg_l2p_raw = _dense_legendre_p2m_l2p_batch(
            pts_rel_unit[: scale_boxes * pts_per_box],
            charges[: scale_boxes * pts_per_box],
            loc[:scale_boxes],
            ids_leg,
            q_leg,
            p,
            scale_boxes,
            pts_per_box,
        )
        leg_scale = float(n_boxes) / float(scale_boxes)
        t_leg_p2m = leg_p2m_raw * leg_scale
        t_leg_l2p = leg_l2p_raw * leg_scale

        entry.update(
            {
                "laplace_p2m_ms": t_p2m * 1e3,
                "laplace_l2p_ms": t_l2p * 1e3,
                "laplace_p2m_mpts_s": (n_pts / t_p2m) * 1e-6,
                "laplace_l2p_mpts_s": (n_pts / t_l2p) * 1e-6,
                "laplace_grad_l2p_ms": t_l2p_g * 1e3,
                "laplace_dipole_p2m_ms": t_p2m_d * 1e3,
                "helmholtz_p2m_ms": t_p2m_h * 1e3,
                "helmholtz_l2p_ms": t_l2p_h * 1e3,
                "yukawa_p2m_ms": t_p2m_y * 1e3,
                "yukawa_l2p_ms": t_l2p_y * 1e3,
                "aniso_cd_p2m_ms": t_p2m_cd * 1e3,
                "aniso_cd_l2p_ms": t_l2p_cd * 1e3,
                "stokes_p2m_ms": t_p2m_st * 1e3,
                "stokes_l2p_ms": t_l2p_st * 1e3,
                "legendre_dense_p2m_ms": t_leg_p2m * 1e3,
                "legendre_dense_l2p_ms": t_leg_l2p * 1e3,
                "speedup_p2m_vs_legendre": t_leg_p2m / t_p2m,
                "speedup_l2p_vs_legendre": t_leg_l2p / t_l2p,
            }
        )
        scattered_results.append(entry)
        print(
            f"p={p:2d} | Lap P2M={t_p2m * 1e3:6.2f}ms L2P={t_l2p * 1e3:6.2f}ms "
            f"| Helm P2M={t_p2m_h * 1e3:6.2f}ms L2P={t_l2p_h * 1e3:6.2f}ms "
            f"| Leg P2M={t_leg_p2m * 1e3:7.1f}ms ({t_leg_p2m / t_p2m:5.1f}x) "
            f"L2P={t_leg_l2p * 1e3:7.1f}ms ({t_leg_l2p / t_l2p:5.1f}x)",
            flush=True,
        )

    # Setup time & table memory: recurrence vs Legendre nullspace QR for p = 8..24
    setup_results: list[dict[str, Any]] = []
    for p in (8, 12, 16, 20, 24):
        _tables_3d_2d.cache_clear()
        t0 = time.perf_counter()
        tabs = _tables_3d_2d(p)
        t_rec_setup = time.perf_counter() - t0
        rec_bytes = sum(int(arr.nbytes) for arr in tabs)

        t0 = time.perf_counter()
        q_leg, ids_leg = build_legendre_laplace_3d_nullspace(p)
        t_leg_setup = time.perf_counter() - t0
        leg_bytes = int(q_leg.nbytes + ids_leg.nbytes)

        setup_results.append(
            {
                "order": p,
                "n_modes": (p + 1) * (p + 1),
                "n_full_legendre": int(q_leg.shape[0]),
                "recurrence_setup_ms": t_rec_setup * 1e3,
                "legendre_setup_ms": t_leg_setup * 1e3,
                "setup_speedup": t_leg_setup / max(t_rec_setup, 1e-9),
                "recurrence_table_kb": rec_bytes / 1024.0,
                "legendre_basis_kb": leg_bytes / 1024.0,
                "memory_reduction": leg_bytes / max(rec_bytes, 1),
            }
        )

    # Direct comparison vs exp_m2l.eval_regular_solid_harmonics (lpmv/factorial)
    # on a 4,096-point collocation/setup grid across orders p = 8..32
    eval_pts_n = 4096
    eval_pts = rng.uniform(-0.8, 0.8, size=(eval_pts_n, 3))
    ex, ey, ez = eval_pts[:, 0], eval_pts[:, 1], eval_pts[:, 2]
    eval_starts = np.arange(0, eval_pts_n, 64, dtype=np.int64)
    eval_ends = eval_starts + 64
    eval_ctrs = np.zeros((eval_pts_n // 64, 3), dtype=np.float64)
    eval_rads = np.ones(eval_pts_n // 64, dtype=np.float64)
    eval_chunks = pack_csr_box_chunks(
        eval_starts, eval_ends, eval_ctrs, eval_rads, eval_pts, vec_w=8
    )
    exp_m2l_compare: list[dict[str, Any]] = []
    for p in orders:
        t_exp, _ = _time_min_median(
            lambda p=p: eval_regular_solid_harmonics(p, ex, ey, ez),
            repeats=3,
        )
        t_py_rec, _ = _time_min_median(
            lambda p=p: eval_laplace_3d(eval_pts, p, normalization="schmidt"),
            repeats=3,
        )
        loc_ev = rng.standard_normal((eval_pts_n // 64, (p + 1) * (p + 1)))
        t_c_l2p, _ = _time_min_median(
            lambda p=p, loc_ev=loc_ev: l2p_laplace_3d(
                eval_starts,
                eval_ends,
                eval_ctrs,
                eval_rads,
                eval_pts,
                loc_ev,
                p,
                normalization="schmidt",
                backend="loopty-c",
                chunks=eval_chunks,
            ),
            repeats=repeats,
        )
        exp_m2l_compare.append(
            {
                "order": p,
                "n_pts": eval_pts_n,
                "n_modes": (p + 1) * (p + 1),
                "exp_m2l_lpmv_ms": t_exp * 1e3,
                "cartesian_recurrence_numpy_ms": t_py_rec * 1e3,
                "compiled_schmidt_l2p_ms": t_c_l2p * 1e3,
                "speedup_numpy_vs_exp_m2l": t_exp / t_py_rec,
                "speedup_compiled_vs_exp_m2l": t_exp / t_c_l2p,
            }
        )

    # Conditioning audit across p = 4 .. 36
    cond_results: list[dict[str, Any]] = []
    for p in (4, 8, 12, 16, 20, 24, 28, 32, 36):
        rep = measure_basis_conditioning("laplace", p, dim=3)
        cond_results.append(
            {
                "order": p,
                "n_modes": rep.n_modes,
                "cond_ball": rep.cond_ball,
                "cond_ball_equilibrated": rep.cond_ball_equilibrated,
                "cond_cube": rep.cond_cube,
                "cond_cube_equilibrated": rep.cond_cube_equilibrated,
            }
        )

    payload: dict[str, Any] = {
        "benchmark": "wave14d_pde_recurrence",
        "hardware_label": hardware_label,
        "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
        "n_pts": n_pts,
        "n_boxes": n_boxes,
        "pts_per_box": pts_per_box,
        "scattered_p2m_l2p": scattered_results,
        "setup_and_memory": setup_results,
        "solid_harmonic_eval_vs_exp_m2l": exp_m2l_compare,
        "conditioning_laplace_3d": cond_results,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    """CLI entrypoint for the Wave-14d benchmark script."""
    parser = argparse.ArgumentParser(
        description="Run Wave-14d compiled recurrence vs dense Legendre benchmark."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/wave14d_pde_recurrence_bench.json"),
    )
    parser.add_argument(
        "--hardware-label",
        type=str,
        default="64-core AVX-512 CPU (32 threads)",
    )
    parser.add_argument("--n-boxes", type=int, default=4096)
    parser.add_argument("--pts-per-box", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    run_benchmark(
        n_boxes=args.n_boxes,
        pts_per_box=args.pts_per_box,
        repeats=args.repeats,
        hardware_label=args.hardware_label,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
