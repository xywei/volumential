# SPDX-License-Identifier: MIT
"""Regime selector, non-reducible cubic control, and ellipsoid close benchmark."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander

from volumential.fmm._bie_common.dispatch import as_f64
from volumential.fmm._bie_common.quadrature import (
    cached_leggauss,
    gl_sphere_quadrature,
)
from volumential.fmm.universal_target_specific._evaluators import (
    evaluate_direct,
    evaluate_shared_ball,
    evaluate_target_specific,
)
from volumential.fmm.universal_target_specific._specs import (
    _INV_4PI,
    LocalExpansionStrategy,
    PDESymmetryKind,
    UniversalPDESpec,
)


@dataclass(frozen=True)
class StrategyRecommendation:
    """Detailed complexity and regime recommendation for local expansion dispatch."""

    strategy: LocalExpansionStrategy
    crossover_targets: float
    est_ts_work: float
    est_sb_work: float
    pde_symmetry: PDESymmetryKind
    reason: str


def select_local_expansion_strategy(
    n_sources: int, n_targets_per_ball: int, order: int,
    pde_symmetry: PDESymmetryKind = "isotropic", *, mode_cost_ratio: float = 1.25,
) -> LocalExpansionStrategy:
    """Select between ``"target_specific"`` and ``"shared_ball"`` strategies."""
    return analyze_local_expansion_strategy(
        n_sources, n_targets_per_ball, order, pde_symmetry,
        mode_cost_ratio=mode_cost_ratio,
    ).strategy


def analyze_local_expansion_strategy(
    n_sources: int, n_targets_per_ball: int, order: int,
    pde_symmetry: PDESymmetryKind = "isotropic", *, mode_cost_ratio: float = 1.25,
) -> StrategyRecommendation:
    """Return a full :class:`StrategyRecommendation` with crossover analysis."""
    ns, mt, p, gam = (
        int(n_sources), int(n_targets_per_ball), int(order), float(mode_cost_ratio)
    )
    if ns < 0 or mt < 0 or p < 0:
        raise ValueError(
            f"n_sources, n_targets_per_ball, order >= 0, got {(ns, mt, p)}"
        )
    if pde_symmetry not in (
        "isotropic", "affine_isotropic", "gauge_isotropic", "non_reducible"
    ):
        raise ValueError(f"Unknown pde_symmetry: {pde_symmetry!r}")
    p1 = float(p + 1)
    w_ts, w_sb = float(ns * mt) * p1, gam * float(ns + mt) * p1 * p1
    if pde_symmetry == "non_reducible":
        return StrategyRecommendation(
            "shared_ball", 0.0, float("inf"), w_sb, pde_symmetry,
            "PDE lacks continuous SO(3) symmetry; routing to shared_ball.",
        )
    if ns == 0 or mt == 0:
        return StrategyRecommendation(
            "target_specific", gam * p1, 0.0, w_sb, pde_symmetry,
            "Degenerate empty source or target set.",
        )
    denom = float(ns) - gam * p1
    ms = float("inf") if denom <= 0.0 else (gam * p1 * float(ns) / denom)
    ts_win = w_ts <= w_sb
    strategy: LocalExpansionStrategy = (
        "target_specific" if ts_win else "shared_ball"
    )
    rel = f"M={mt} {'<=' if ts_win else '>'} M*={ms:.2f}"
    return StrategyRecommendation(
        strategy, ms, w_ts, w_sb, pde_symmetry,
        f"TS ({w_ts:.3e}) vs SB ({w_sb:.3e}); {rel}.",
    )


def eval_nonreducible_cubic_kernel(
    disp: np.ndarray, *, beta: float = 0.5
) -> np.ndarray:
    """Evaluate the honest non-reducible cubic/orthotropic control kernel."""
    d = np.asarray(disp, dtype=np.float64)
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    r2 = dx * dx + dy * dy + dz * dz
    return _INV_4PI / np.sqrt(r2 + float(beta) * (dx**4 + dy**4 + dz**4) / r2)


def check_zonal_reducibility(
    kernel_3d_fn: Callable[[np.ndarray], np.ndarray], *, r_test: float = 0.35,
    r_src_test: float = 1.2, n_rotations: int = 8, tol: float = 1e-10, seed: int = 0,
) -> dict[str, Any]:
    """Probe whether an arbitrary 3D kernel is :math:`SO(3)`-invariant."""
    rng, (t_gl, _) = np.random.default_rng(int(seed)), cached_leggauss(16)
    u0 = np.array([0.0, 0.0, float(r_test)])
    v0 = np.stack([
        float(r_src_test) * np.sqrt(1.0 - t_gl * t_gl), np.zeros_like(t_gl),
        float(r_src_test) * t_gl,
    ], axis=1)
    ref = np.asarray(kernel_3d_fn(u0[None, :] - v0))
    rn, mrel = float(np.max(np.abs(ref))) + 1e-300, 0.0
    for _ in range(int(n_rotations)):
        qm, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(qm) < 0.0:
            qm[:, 0] *= -1.0
        val = np.asarray(kernel_3d_fn((u0 @ qm.T)[None, :] - v0 @ qm.T))
        mrel = max(mrel, float(np.max(np.abs(val - ref))) / rn)
    red = mrel <= float(tol)
    return {
        "is_zonal_reducible": red, "max_rotational_rel_err": mrel,
        "recommended_symmetry": "isotropic" if red else "non_reducible",
    }


def evaluate_nonreducible_cubic_shared_ball(
    sources: np.ndarray, charges: np.ndarray, targets: np.ndarray,
    center: np.ndarray, radius: float, order: int, *, beta: float = 0.5,
) -> np.ndarray:
    """Evaluate the cubic kernel via 3D tensor-Legendre shared-ball projection."""
    p, rad = int(order), float(radius)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    sa = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    qa = np.asarray(charges, dtype=np.float64).ravel()
    ta = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    n1d = p + 1
    xi, wi = cached_leggauss(n1d)
    sc = np.sqrt(0.5 * (2.0 * np.arange(n1d, dtype=np.float64) + 1.0))
    p1d = (legvander(xi, p) * sc[None, :]).T * wi[None, :]
    gx, gy, gz = np.meshgrid(rad * xi, rad * xi, rad * xi, indexing="ij")
    gp = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) + c[None, :]
    vg = (
        eval_nonreducible_cubic_kernel(gp[:, None, :] - sa[None, :, :], beta=beta)
        @ qa
    ).reshape(n1d, n1d, n1d)
    cf = np.einsum("ai,bj,ck,ijk->abc", p1d, p1d, p1d, vg)
    u = (ta - c[None, :]) / rad
    return np.einsum(
        "ma,mb,mc,abc->m",
        *(legvander(u[:, d], p) * sc[None, :] for d in range(3)), cf,
    )


def sample_triaxial_ellipsoid_surface(
    n_theta: int = 32, n_phi: int = 64,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a smooth closed 3D triaxial ellipsoid with spectral weights."""
    a, b, c = map(float, axes)
    u, w_u = gl_sphere_quadrature(int(n_theta), int(n_phi))
    pts = u * np.array([a, b, c], dtype=np.float64)
    n_raw = u * np.array([b * c, a * c, a * b], dtype=np.float64)
    jac = np.linalg.norm(n_raw, axis=-1)
    return as_f64(pts), as_f64(jac * w_u), as_f64(n_raw / jac[:, None])


def evaluate_ellipsoid_offgrid_close(
    spec: UniversalPDESpec, order: int = 16, *, n_targets: int = 64,
    offset_dist: float = 0.02, center_shift: float = 0.08,
    well_sep_ratio: float = 4.2, n_theta: int = 28, n_phi: int = 56,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6), n_threads: int = 1,
    seed: int = 123,
) -> dict[str, Any]:
    """Benchmark close off-surface local-ball eval near a curved 3D ellipsoid."""
    pts, wts, nrms = sample_triaxial_ellipsoid_surface(n_theta, n_phi, axes=axes)
    sig = (
        1.0 + 0.4 * np.cos(2.0 * pts[:, 0] - 0.5 * pts[:, 1])
        + 0.3 * np.sin(1.7 * pts[:, 2] + 0.6 * pts[:, 0])
    )
    if spec.is_vector:
        st = np.stack([
            wts * sig, wts * (0.6 * np.sin(1.5 * pts[:, 1]) - 0.2 * pts[:, 2]),
            wts * (0.5 * np.cos(1.3 * pts[:, 0] + pts[:, 2])),
        ], axis=1)
    else:
        im = 0.3j * np.sin(1.4 * pts[:, 0] - pts[:, 2]) if spec.is_complex else 0.0
        st = wts * (sig + im)
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(pts.shape[0], int(n_targets), replace=False)
    tgts = pts[idx] + float(offset_dist) * nrms[idx]
    ctrs = tgts + float(center_shift) * nrms[idx]
    mm = spec.whitening_matrix if spec.kind == "anisotropic_diffusion" else None
    fs_l, fstr_l, f_off, nn_c, nf_c = [], [], [0], [], []
    vn = np.zeros(
        (int(n_targets), 3) if spec.is_vector else (int(n_targets),),
        dtype=np.complex128 if spec.is_complex else np.float64,
    )
    for i in range(int(n_targets)):
        ui, vsi = tgts[i] - ctrs[i], pts - ctrs[i][None, :]
        ri = float(np.linalg.norm(mm @ ui if mm is not None else ui))
        fm = np.linalg.norm(vsi @ mm.T if mm is not None else vsi, axis=1) >= (
            float(well_sep_ratio) * ri
        )
        nf, nn = int(np.sum(fm)), int(np.sum(~fm))
        nf_c.append(nf)
        nn_c.append(nn)
        fs_l.append(pts[fm])
        fstr_l.append(st[fm])
        f_off.append(f_off[-1] + nf)
        if nn > 0:
            vn[i] = evaluate_direct(spec, pts[~fm], st[~fm], tgts[i : i + 1])[0]
    fsrc = as_f64(np.vstack(fs_l))
    fstr = np.ascontiguousarray(
        np.vstack(fstr_l) if spec.is_vector else np.concatenate(fstr_l)
    )
    kw: dict[str, Any] = {
        "src_offsets": np.asarray(f_off, dtype=np.int32),
        "tgt_offsets": np.arange(0, int(n_targets) + 1, dtype=np.int32),
        "n_threads": n_threads,
    }

    def _time_eval(fn: Any) -> tuple[np.ndarray, float]:
        fn(spec, fsrc, fstr, tgts, ctrs, order, **kw)
        t0 = time.perf_counter()
        return np.asarray(fn(spec, fsrc, fstr, tgts, ctrs, order, **kw)), (
            (time.perf_counter() - t0) * 1e3
        )

    vfts, t_ts = _time_eval(evaluate_target_specific)
    vfsb, t_sb = _time_eval(evaluate_shared_ball)
    vts, vsb, vex = vn + vfts, vn + vfsb, evaluate_direct(spec, pts, st, tgts)
    mex = float(np.max(np.abs(vex))) + 1e-300
    return {
        "pde": spec.kind, "order": int(order),
        "n_surface_sources": int(pts.shape[0]),
        "avg_n_far_local": float(np.mean(nf_c)),
        "avg_n_near_direct": float(np.mean(nn_c)),
        "far_fraction": float(np.mean(nf_c) / pts.shape[0]),
        "n_targets": int(n_targets), "offset_dist": float(offset_dist),
        "center_shift": float(center_shift), "well_sep_ratio": float(well_sep_ratio),
        "ts_time_ms": t_ts, "sb_time_ms": t_sb,
        "speedup_ts_vs_sb": float(t_sb / max(t_ts, 1e-12)),
        "rel_err_ts_vs_sb": float(
            np.linalg.norm(vfts - vfsb) / (float(np.linalg.norm(vfsb)) + 1e-300)
        ),
        "rel_l2_err_ts_vs_exact": float(
            np.linalg.norm(vts - vex) / (float(np.linalg.norm(vex)) + 1e-300)
        ),
        "max_rel_err_ts_vs_exact": float(np.max(np.abs(vts - vex)) / mex),
        "max_rel_err_sb_vs_exact": float(np.max(np.abs(vsb - vex)) / mex),
    }
