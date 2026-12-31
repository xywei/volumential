# SPDX-License-Identifier: MIT
"""Regime selector, non-reducible cubic control, and ellipsoid close benchmark."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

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
    n_sources: int,
    n_targets_per_ball: int,
    order: int,
    pde_symmetry: PDESymmetryKind = "isotropic",
    *,
    mode_cost_ratio: float = 1.25,
) -> LocalExpansionStrategy:
    """Select between ``"target_specific"`` and ``"shared_ball"`` strategies."""
    return analyze_local_expansion_strategy(
        n_sources,
        n_targets_per_ball,
        order,
        pde_symmetry,
        mode_cost_ratio=mode_cost_ratio,
    ).strategy


def analyze_local_expansion_strategy(
    n_sources: int,
    n_targets_per_ball: int,
    order: int,
    pde_symmetry: PDESymmetryKind = "isotropic",
    *,
    mode_cost_ratio: float = 1.25,
) -> StrategyRecommendation:
    """Return a full :class:`StrategyRecommendation` with crossover analysis."""
    ns, mt, p, gamma = (
        int(n_sources),
        int(n_targets_per_ball),
        int(order),
        float(mode_cost_ratio),
    )
    if ns < 0 or mt < 0 or p < 0:
        raise ValueError(
            "n_sources, n_targets_per_ball, and order must be >= 0, "
            f"got {(ns, mt, p)}"
        )
    if pde_symmetry not in (
        "isotropic",
        "affine_isotropic",
        "gauge_isotropic",
        "non_reducible",
    ):
        raise ValueError(f"Unknown pde_symmetry: {pde_symmetry!r}")
    p1 = float(p + 1)
    w_ts, w_sb = float(ns * mt) * p1, gamma * float(ns + mt) * p1 * p1
    if pde_symmetry == "non_reducible":
        return StrategyRecommendation(
            "shared_ball",
            0.0,
            float("inf"),
            w_sb,
            pde_symmetry,
            "PDE lacks continuous SO(3) symmetry; routing to shared_ball.",
        )
    if ns == 0 or mt == 0:
        return StrategyRecommendation(
            "target_specific",
            gamma * p1,
            0.0,
            w_sb,
            pde_symmetry,
            "Degenerate empty source or target set.",
        )
    denom = float(ns) - gamma * p1
    m_star = float("inf") if denom <= 0.0 else (gamma * p1 * float(ns) / denom)
    if w_ts <= w_sb:
        return StrategyRecommendation(
            "target_specific",
            m_star,
            w_ts,
            w_sb,
            pde_symmetry,
            f"TS work ({w_ts:.3e}) <= SB work ({w_sb:.3e}); "
            f"M={mt} <= M*={m_star:.2f}.",
        )
    return StrategyRecommendation(
        "shared_ball",
        m_star,
        w_ts,
        w_sb,
        pde_symmetry,
        f"SB work ({w_sb:.3e}) < TS work ({w_ts:.3e}); M={mt} > M*={m_star:.2f}.",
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
    kernel_3d_fn: Callable[[np.ndarray], np.ndarray],
    *,
    r_test: float = 0.35,
    r_src_test: float = 1.2,
    n_rotations: int = 8,
    tol: float = 1e-10,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe whether an arbitrary 3D kernel is :math:`SO(3)`-invariant."""
    rng = np.random.default_rng(int(seed))
    t_gl, _ = leggauss(16)
    u0 = np.array([0.0, 0.0, float(r_test)])
    v0 = np.stack(
        [
            float(r_src_test) * np.sqrt(1.0 - t_gl * t_gl),
            np.zeros_like(t_gl),
            float(r_src_test) * t_gl,
        ],
        axis=1,
    )
    ref = np.asarray(kernel_3d_fn(u0[None, :] - v0))
    ref_norm, max_rel = float(np.max(np.abs(ref))) + 1e-300, 0.0
    for _ in range(int(n_rotations)):
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0.0:
            q_mat[:, 0] *= -1.0
        val = np.asarray(kernel_3d_fn((u0 @ q_mat.T)[None, :] - v0 @ q_mat.T))
        max_rel = max(max_rel, float(np.max(np.abs(val - ref))) / ref_norm)
    reducible = max_rel <= float(tol)
    sym: PDESymmetryKind = "isotropic" if reducible else "non_reducible"
    return {
        "is_zonal_reducible": reducible,
        "max_rotational_rel_err": max_rel,
        "recommended_symmetry": sym,
    }


def evaluate_nonreducible_cubic_shared_ball(
    sources: np.ndarray,
    charges: np.ndarray,
    targets: np.ndarray,
    center: np.ndarray,
    radius: float,
    order: int,
    *,
    beta: float = 0.5,
) -> np.ndarray:
    """Evaluate the cubic kernel via 3D tensor-Legendre shared-ball projection."""
    p, rad = int(order), float(radius)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    s_arr = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    q_arr = np.asarray(charges, dtype=np.float64).ravel()
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    n1d = p + 1
    xi, wi = leggauss(n1d)
    scales = np.sqrt(0.5 * (2.0 * np.arange(n1d, dtype=np.float64) + 1.0))
    proj_1d = (legvander(xi, p) * scales[None, :]).T * wi[None, :]
    gx, gy, gz = np.meshgrid(rad * xi, rad * xi, rad * xi, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) + c[None, :]
    vals_grid = (
        eval_nonreducible_cubic_kernel(
            grid_pts[:, None, :] - s_arr[None, :, :], beta=beta
        )
        @ q_arr
    ).reshape(n1d, n1d, n1d)
    coeffs = np.einsum("ai,bj,ck,ijk->abc", proj_1d, proj_1d, proj_1d, vals_grid)
    u = (t_arr - c[None, :]) / rad
    return np.einsum(
        "ma,mb,mc,abc->m",
        legvander(u[:, 0], p) * scales[None, :],
        legvander(u[:, 1], p) * scales[None, :],
        legvander(u[:, 2], p) * scales[None, :],
        coeffs,
    )


def sample_triaxial_ellipsoid_surface(
    n_theta: int = 32,
    n_phi: int = 64,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a smooth closed 3D triaxial ellipsoid with spectral weights."""
    a, b, c = map(float, axes)
    mu_gl, w_mu = leggauss(int(n_theta))
    phi = np.linspace(0.0, 2.0 * math.pi, int(n_phi), endpoint=False)
    s_g, p_g = np.meshgrid(
        np.sqrt(np.maximum(1.0 - mu_gl * mu_gl, 0.0)), phi, indexing="ij"
    )
    c_g, _ = np.meshgrid(mu_gl, phi, indexing="ij")
    w_g, _ = np.meshgrid(
        w_mu, np.full_like(phi, 2.0 * math.pi / float(n_phi)), indexing="ij"
    )
    cp, sp = np.cos(p_g), np.sin(p_g)
    nx_r, ny_r, nz_r = (b * c) * s_g * cp, (a * c) * s_g * sp, (a * b) * c_g
    jac = np.sqrt(nx_r * nx_r + ny_r * ny_r + nz_r * nz_r)
    pts = np.stack(
        [(a * s_g * cp).ravel(), (b * s_g * sp).ravel(), (c * c_g).ravel()], axis=1
    )
    nrm = np.stack(
        [(nx_r / jac).ravel(), (ny_r / jac).ravel(), (nz_r / jac).ravel()], axis=1
    )
    return (
        np.ascontiguousarray(pts),
        np.ascontiguousarray((jac * w_g).ravel()),
        np.ascontiguousarray(nrm),
    )


def evaluate_ellipsoid_offgrid_close(
    spec: UniversalPDESpec,
    order: int = 16,
    *,
    n_targets: int = 64,
    offset_dist: float = 0.02,
    center_shift: float = 0.08,
    well_sep_ratio: float = 4.2,
    n_theta: int = 28,
    n_phi: int = 56,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6),
    n_threads: int = 1,
    seed: int = 123,
) -> dict[str, Any]:
    """Benchmark close off-surface local-ball eval near a curved 3D ellipsoid."""
    pts, wts, nrms = sample_triaxial_ellipsoid_surface(n_theta, n_phi, axes=axes)
    sig = (
        1.0
        + 0.4 * np.cos(2.0 * pts[:, 0] - 0.5 * pts[:, 1])
        + 0.3 * np.sin(1.7 * pts[:, 2] + 0.6 * pts[:, 0])
    )
    if spec.is_vector:
        strengths = np.stack(
            [
                wts * sig,
                wts * (0.6 * np.sin(1.5 * pts[:, 1]) - 0.2 * pts[:, 2]),
                wts * (0.5 * np.cos(1.3 * pts[:, 0] + pts[:, 2])),
            ],
            axis=1,
        )
    else:
        strengths = wts * (
            sig
            + (
                0.3j * np.sin(1.4 * pts[:, 0] - pts[:, 2])
                if spec.is_complex
                else 0.0
            )
        )

    idx = np.random.default_rng(int(seed)).choice(
        pts.shape[0], size=int(n_targets), replace=False
    )
    targets = pts[idx] + float(offset_dist) * nrms[idx]
    centers = targets + float(center_shift) * nrms[idx]
    m_mat = spec.whitening_matrix if spec.kind == "anisotropic_diffusion" else None
    far_src_list: list[np.ndarray] = []
    far_str_list: list[np.ndarray] = []
    far_offsets, n_near_c, n_far_c = [0], [], []
    val_near = np.zeros(
        (int(n_targets), 3) if spec.is_vector else (int(n_targets),),
        dtype=np.complex128 if spec.is_complex else np.float64,
    )

    for i in range(int(n_targets)):
        u_i, vs_i = targets[i] - centers[i], pts - centers[i][None, :]
        r_i = float(np.linalg.norm(m_mat @ u_i if m_mat is not None else u_i))
        r_src = np.linalg.norm(vs_i @ m_mat.T if m_mat is not None else vs_i, axis=1)
        far_m = r_src >= float(well_sep_ratio) * r_i
        n_far, n_near = int(np.sum(far_m)), int(np.sum(~far_m))
        n_far_c.append(n_far)
        n_near_c.append(n_near)
        far_src_list.append(pts[far_m])
        far_str_list.append(strengths[far_m])
        far_offsets.append(far_offsets[-1] + n_far)
        if n_near > 0:
            val_near[i] = evaluate_direct(
                spec, pts[~far_m], strengths[~far_m], targets[i : i + 1]
            )[0]

    far_sources = np.ascontiguousarray(np.vstack(far_src_list), dtype=np.float64)
    far_strengths = np.ascontiguousarray(
        np.vstack(far_str_list) if spec.is_vector else np.concatenate(far_str_list)
    )
    s_off, t_off = (
        np.asarray(far_offsets, dtype=np.int32),
        np.arange(0, int(n_targets) + 1, dtype=np.int32),
    )
    kw: dict[str, Any] = {
        "src_offsets": s_off,
        "tgt_offsets": t_off,
        "n_threads": n_threads,
    }

    _ = evaluate_target_specific(
        spec, far_sources, far_strengths, targets, centers, order, **kw
    )
    t0 = time.perf_counter()
    val_far_ts = evaluate_target_specific(
        spec, far_sources, far_strengths, targets, centers, order, **kw
    )
    t_ts_ms = (time.perf_counter() - t0) * 1e3

    _ = evaluate_shared_ball(
        spec, far_sources, far_strengths, targets, centers, order, **kw
    )
    t0 = time.perf_counter()
    val_far_sb = evaluate_shared_ball(
        spec, far_sources, far_strengths, targets, centers, order, **kw
    )
    t_sb_ms = (time.perf_counter() - t0) * 1e3

    val_ts, val_sb = val_near + val_far_ts, val_near + val_far_sb
    val_ex = evaluate_direct(spec, pts, strengths, targets)
    max_ex = float(np.max(np.abs(val_ex))) + 1e-300
    return {
        "pde": spec.kind,
        "order": int(order),
        "n_surface_sources": int(pts.shape[0]),
        "avg_n_far_local": float(np.mean(n_far_c)),
        "avg_n_near_direct": float(np.mean(n_near_c)),
        "far_fraction": float(np.mean(n_far_c) / pts.shape[0]),
        "n_targets": int(n_targets),
        "offset_dist": float(offset_dist),
        "center_shift": float(center_shift),
        "well_sep_ratio": float(well_sep_ratio),
        "ts_time_ms": t_ts_ms,
        "sb_time_ms": t_sb_ms,
        "speedup_ts_vs_sb": float(t_sb_ms / max(t_ts_ms, 1e-12)),
        "rel_err_ts_vs_sb": float(
            np.linalg.norm(val_far_ts - val_far_sb)
            / (float(np.linalg.norm(val_far_sb)) + 1e-300)
        ),
        "rel_l2_err_ts_vs_exact": float(
            np.linalg.norm(val_ts - val_ex)
            / (float(np.linalg.norm(val_ex)) + 1e-300)
        ),
        "max_rel_err_ts_vs_exact": float(np.max(np.abs(val_ts - val_ex)) / max_ex),
        "max_rel_err_sb_vs_exact": float(np.max(np.abs(val_sb - val_ex)) / max_ex),
    }
