# SPDX-License-Identifier: MIT
"""Regime selector, non-reducible cubic control, and ellipsoid close benchmark."""

from __future__ import annotations

import math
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


# ---------------------------------------------------------------------------
# 7. Explicit Regime Selector & Non-Reducible Control Case
# ---------------------------------------------------------------------------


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
    """Select between ``"target_specific"`` and ``"shared_ball"`` local strategies.

    Compares :math:`O(N_s M p)` target-specific work against
    :math:`O((N_s + M) p^2)` shared-ball work and continuous symmetry class.

    Parameters
    ----------
    n_sources:
        Number of near sources :math:`N_s` contributing to the local ball.
    n_targets_per_ball:
        Number of targets :math:`M` sharing the same local ball center.
    order:
        Expansion order :math:`p \\ge 0`.
    pde_symmetry:
        Symmetry class: ``"isotropic"``, ``"affine_isotropic"``,
        ``"gauge_isotropic"``, or ``"non_reducible"``.
    mode_cost_ratio:
        Ratio :math:`\\gamma = c_{\\text{SB}} / c_{\\text{TS}}` of per-mode
        shared-ball work to per-mode target-specific work (default ``1.25``).

    Returns
    -------
    str
        ``"target_specific"`` when 1D zonal collapse is valid and cheaper than
        shared-ball P2L+L2P, or ``"shared_ball"`` otherwise.
    """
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
    ns = int(n_sources)
    mt = int(n_targets_per_ball)
    p = int(order)
    gamma = float(mode_cost_ratio)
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
    w_ts = float(ns * mt) * p1
    w_sb = gamma * float(ns + mt) * (p1 * p1)

    if pde_symmetry == "non_reducible":
        return StrategyRecommendation(
            strategy="shared_ball",
            crossover_targets=0.0,
            est_ts_work=float("inf"),
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason=(
                "PDE lacks continuous SO(3) symmetry (even after affine/gauge "
                "reduction); 1D zonal collapse fails, routing to shared_ball."
            ),
        )

    if ns == 0 or mt == 0:
        return StrategyRecommendation(
            strategy="target_specific",
            crossover_targets=gamma * p1,
            est_ts_work=0.0,
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason="Degenerate empty source or target set.",
        )

    # Exact crossover M* where N_s * M * (p+1) = gamma * (N_s + M) * (p+1)^2
    denom = float(ns) - gamma * p1
    m_star = float("inf") if denom <= 0.0 else (gamma * p1 * float(ns) / denom)
    if w_ts <= w_sb:
        return StrategyRecommendation(
            strategy="target_specific",
            crossover_targets=m_star,
            est_ts_work=w_ts,
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason=(
                f"Target-specific O(N_s*M*p) work ({w_ts:.3e}) <= shared-ball "
                f"O((N_s+M)*p^2) work ({w_sb:.3e}); M={mt} <= M*={m_star:.2f}."
            ),
        )
    return StrategyRecommendation(
        strategy="shared_ball",
        crossover_targets=m_star,
        est_ts_work=w_ts,
        est_sb_work=w_sb,
        pde_symmetry=pde_symmetry,
        reason=(
            f"Shared-ball O((N_s+M)*p^2) work ({w_sb:.3e}) < target-specific "
            f"O(N_s*M*p) work ({w_ts:.3e}); M={mt} > M*={m_star:.2f}."
        ),
    )


def eval_nonreducible_cubic_kernel(
    disp: np.ndarray, *, beta: float = 0.5
) -> np.ndarray:
    """Evaluate the honest non-reducible cubic/orthotropic control kernel.

    .. math::

        G_{\\mathrm{cubic}}(\\mathbf{r}) =
        \\frac{1}{4\\pi \\sqrt{r^2 + \\beta \\frac{r_x^4 + r_y^4 + r_z^4}{r^2}}}.

    Because the quartic invariant :math:`r_x^4 + r_y^4 + r_z^4` has only
    discrete octahedral symmetry :math:`O_h` and cannot be whitened into an
    :math:`SO(3)`-invariant quadratic norm by any linear map
    :math:`M \\in GL(3)`, this kernel has **no** 1D zonal collapse and serves
    as a rigorous negative control proving that non-reducible kernels route
    automatically to ``"shared_ball"``.
    """
    d = np.asarray(disp, dtype=np.float64)
    dx = d[..., 0]
    dy = d[..., 1]
    dz = d[..., 2]
    r2 = dx * dx + dy * dy + dz * dz
    q4 = dx**4 + dy**4 + dz**4
    eff = np.sqrt(r2 + float(beta) * q4 / r2)
    return _INV_4PI / eff


def check_zonal_reducibility(
    kernel_3d_fn: Callable[[np.ndarray], np.ndarray],
    *,
    r_test: float = 0.35,
    r_src_test: float = 1.2,
    n_rotations: int = 8,
    tol: float = 1e-10,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe whether an arbitrary 3D kernel is :math:`SO(3)`-invariant.

    Tests :math:`G(Q\\mathbf{u} - Q\\mathbf{v}) = G(\\mathbf{u} - \\mathbf{v})`
    across deterministic random rotations :math:`Q \\in SO(3)` and returns a
    dictionary with keys ``is_zonal_reducible``, ``max_rotational_rel_err``,
    and ``recommended_symmetry``.
    """
    rng = np.random.default_rng(int(seed))
    t_gl, _ = leggauss(16)
    s_gl = np.sqrt(1.0 - t_gl * t_gl)
    u0 = np.array([0.0, 0.0, float(r_test)], dtype=np.float64)
    v0 = np.stack(
        [float(r_src_test) * s_gl, np.zeros_like(t_gl), float(r_src_test) * t_gl],
        axis=1,
    )
    ref = np.asarray(kernel_3d_fn(u0[None, :] - v0))
    ref_norm = float(np.max(np.abs(ref))) + 1e-300

    max_rel = 0.0
    for _ in range(int(n_rotations)):
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0.0:
            q_mat[:, 0] *= -1.0
        u_rot = u0 @ q_mat.T
        v_rot = v0 @ q_mat.T
        val = np.asarray(kernel_3d_fn(u_rot[None, :] - v_rot))
        rel = float(np.max(np.abs(val - ref))) / ref_norm
        max_rel = max(max_rel, rel)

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
    """Evaluate the cubic kernel via 3D tensor-Legendre shared-ball projection.

    Demonstrates that while 1D zonal collapse fails with :math:`O(1)` error on
    :func:`eval_nonreducible_cubic_kernel`, a full 3D orthonormal Cartesian
    Legendre ball expansion converges exponentially in ``order``.
    """
    p = int(order)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    s_arr = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    q_arr = np.asarray(charges, dtype=np.float64).ravel()
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    rad = float(radius)

    # 3D Gauss-Legendre tensor grid on [-rad, rad]^3 for exact orthonormal projection
    n1d = p + 1
    xi, wi = leggauss(n1d)
    v1d = legvander(xi, p)  # (n1d, n1d)
    scales = np.sqrt(0.5 * (2.0 * np.arange(n1d, dtype=np.float64) + 1.0))
    q_mat = v1d * scales[None, :]  # (n1d, n1d), Q^T diag(w) Q = I
    proj_1d = q_mat.T * wi[None, :]  # (n1d, n1d)

    gx, gy, gz = np.meshgrid(rad * xi, rad * xi, rad * xi, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) + c[None, :]

    # Evaluate exact field on the 3D tensor grid (P2L)
    disp = grid_pts[:, None, :] - s_arr[None, :, :]
    vals_grid = (eval_nonreducible_cubic_kernel(disp, beta=beta) @ q_arr).reshape(
        n1d, n1d, n1d
    )
    # Project onto 3D orthonormal Legendre tensor coefficients
    coeffs = np.einsum("ai,bj,ck,ijk->abc", proj_1d, proj_1d, proj_1d, vals_grid)

    # Evaluate at arbitrary targets inside [-rad, rad]^3 (L2P)
    u = (t_arr - c[None, :]) / rad
    px = legvander(u[:, 0], p) * scales[None, :]
    py = legvander(u[:, 1], p) * scales[None, :]
    pz = legvander(u[:, 2], p) * scales[None, :]
    return np.einsum("ma,mb,mc,abc->m", px, py, pz, coeffs)


# ---------------------------------------------------------------------------
# 8. Off-Grid Curved Triaxial Ellipsoid Surface Helper
# ---------------------------------------------------------------------------


def sample_triaxial_ellipsoid_surface(
    n_theta: int = 32,
    n_phi: int = 64,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a smooth closed 3D triaxial ellipsoid with spectral quadrature weights.

    Returns ``(points, weights, normals)`` of shapes ``(N, 3)``, ``(N,)``, and
    ``(N, 3)`` using Gauss--Legendre quadrature in :math:`\\cos\\theta` and
    periodic trapezoidal quadrature in :math:`\\phi`.
    """
    a, b, c = float(axes[0]), float(axes[1]), float(axes[2])
    mu_gl, w_mu = leggauss(int(n_theta))
    sin_th = np.sqrt(np.maximum(1.0 - mu_gl * mu_gl, 0.0))
    phi = np.linspace(0.0, 2.0 * math.pi, int(n_phi), endpoint=False)
    dphi = 2.0 * math.pi / float(n_phi)

    s_g, p_g = np.meshgrid(sin_th, phi, indexing="ij")
    c_g, _ = np.meshgrid(mu_gl, phi, indexing="ij")
    w_g, _ = np.meshgrid(w_mu, np.full_like(phi, dphi), indexing="ij")

    cos_p = np.cos(p_g)
    sin_p = np.sin(p_g)
    x = a * s_g * cos_p
    y = b * s_g * sin_p
    z = c * c_g

    # Surface area element dS = |r_theta x r_phi| dtheta dphi
    # With mu = cos(theta), dtheta = dmu / sin(theta), so |r_th x r_ph| / sin(theta)
    # is strictly smooth and pole-free:
    nx_raw = (b * c) * s_g * cos_p
    ny_raw = (a * c) * s_g * sin_p
    nz_raw = (a * b) * c_g
    jac = np.sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)

    pts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    wts = (jac * w_g).ravel()
    nrm = np.stack(
        [(nx_raw / jac).ravel(), (ny_raw / jac).ravel(), (nz_raw / jac).ravel()],
        axis=1,
    )
    return (
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
        np.ascontiguousarray(nrm, dtype=np.float64),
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
    """Benchmark close off-surface local-ball evaluation near a curved 3D ellipsoid.

    Places ``n_targets`` arbitrary off-grid exterior query targets at distance
    ``offset_dist`` from a curved triaxial ellipsoid surface.  For each target
    ``x_i``, places a local expansion ball center ``c_i`` shifted outward by
    ``center_shift`` along the surface normal and splits the curved surface
    quadrature nodes in the PDE's natural metric into:

    - a small local near cap (``||y - c_i||_M < well_sep_ratio * ||x_i - c_i||_M``)
      evaluated directly, and
    - the remaining well-separated curved surface (the vast majority of nodes,
      strictly satisfying ``r / R <= 1 / well_sep_ratio``) evaluated via:

      1. Compiled :math:`O(p)` universal target-specific local expansion,
      2. Compiled :math:`O(p^2)` full orthonormal sphere local expansion, and
      3. Exact direct summation.
    """
    import time

    pts, wts, nrms = sample_triaxial_ellipsoid_surface(n_theta, n_phi, axes=axes)
    sigma_scalar = (
        1.0
        + 0.4 * np.cos(2.0 * pts[:, 0] - 0.5 * pts[:, 1])
        + 0.3 * np.sin(1.7 * pts[:, 2] + 0.6 * pts[:, 0])
    )
    if spec.is_vector:
        strengths = np.stack(
            [
                wts * sigma_scalar,
                wts * (0.6 * np.sin(1.5 * pts[:, 1]) - 0.2 * pts[:, 2]),
                wts * (0.5 * np.cos(1.3 * pts[:, 0] + pts[:, 2])),
            ],
            axis=1,
        )
    elif spec.is_complex:
        strengths = wts * (sigma_scalar + 0.3j * np.sin(1.4 * pts[:, 0] - pts[:, 2]))
    else:
        strengths = wts * sigma_scalar

    rng = np.random.default_rng(int(seed))
    idx = rng.choice(pts.shape[0], size=int(n_targets), replace=False)
    x_surf = pts[idx]
    n_surf = nrms[idx]
    targets = x_surf + float(offset_dist) * n_surf
    centers = targets + float(center_shift) * n_surf

    # Build per-target CSR lists for well-separated curved-surface sources and
    # the local near cap (metric-aware for rotated anisotropic diffusion).
    use_aniso = spec.kind == "anisotropic_diffusion"
    m_mat = spec.whitening_matrix if use_aniso else None
    far_src_list: list[np.ndarray] = []
    far_str_list: list[np.ndarray] = []
    far_offsets = [0]

    out_dtype = np.complex128 if spec.is_complex else np.float64
    near_shape = (int(n_targets), 3) if spec.is_vector else (int(n_targets),)
    val_near = np.zeros(near_shape, dtype=out_dtype)
    n_near_counts: list[int] = []
    n_far_counts: list[int] = []

    for i in range(int(n_targets)):
        u_i = targets[i] - centers[i]
        vs_i = pts - centers[i][None, :]
        if use_aniso and m_mat is not None:
            r_i = float(np.linalg.norm(m_mat @ u_i))
            r_src_i = np.linalg.norm(vs_i @ m_mat.T, axis=1)
        else:
            r_i = float(np.linalg.norm(u_i))
            r_src_i = np.linalg.norm(vs_i, axis=1)
        far_mask = r_src_i >= float(well_sep_ratio) * r_i
        near_mask = ~far_mask
        n_far = int(np.sum(far_mask))
        n_near = int(np.sum(near_mask))
        n_far_counts.append(n_far)
        n_near_counts.append(n_near)
        far_src_list.append(pts[far_mask])
        far_str_list.append(strengths[far_mask])
        far_offsets.append(far_offsets[-1] + n_far)
        if n_near > 0:
            val_near[i] = evaluate_direct(
                spec, pts[near_mask], strengths[near_mask], targets[i : i + 1]
            )[0]

    far_sources = np.ascontiguousarray(np.vstack(far_src_list), dtype=np.float64)
    far_strengths = np.ascontiguousarray(
        np.vstack(far_str_list) if spec.is_vector else np.concatenate(far_str_list)
    )
    s_off = np.asarray(far_offsets, dtype=np.int32)
    t_off = np.arange(0, int(n_targets) + 1, dtype=np.int32)

    # Warm-up & timed local-expansion runs (pure local stage)
    val_far_ts = evaluate_target_specific(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t0 = time.perf_counter()
    val_far_ts = evaluate_target_specific(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t_ts_ms = (time.perf_counter() - t0) * 1e3

    val_far_sb = evaluate_shared_ball(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t0 = time.perf_counter()
    val_far_sb = evaluate_shared_ball(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t_sb_ms = (time.perf_counter() - t0) * 1e3

    val_total_ts = val_near + val_far_ts
    val_total_sb = val_near + val_far_sb
    val_ex = evaluate_direct(spec, pts, strengths, targets)

    ref_norm = float(np.linalg.norm(val_ex)) + 1e-300
    err_ts_vs_sb = float(np.linalg.norm(val_far_ts - val_far_sb)) / (
        float(np.linalg.norm(val_far_sb)) + 1e-300
    )
    err_ts_vs_ex = float(np.linalg.norm(val_total_ts - val_ex)) / ref_norm
    max_rel_ts_vs_ex = float(np.max(np.abs(val_total_ts - val_ex))) / (
        float(np.max(np.abs(val_ex))) + 1e-300
    )
    max_rel_sb_vs_ex = float(np.max(np.abs(val_total_sb - val_ex))) / (
        float(np.max(np.abs(val_ex))) + 1e-300
    )

    return {
        "pde": spec.kind,
        "order": int(order),
        "n_surface_sources": int(pts.shape[0]),
        "avg_n_far_local": float(np.mean(n_far_counts)),
        "avg_n_near_direct": float(np.mean(n_near_counts)),
        "far_fraction": float(np.mean(n_far_counts) / pts.shape[0]),
        "n_targets": int(n_targets),
        "offset_dist": float(offset_dist),
        "center_shift": float(center_shift),
        "well_sep_ratio": float(well_sep_ratio),
        "ts_time_ms": float(t_ts_ms),
        "sb_time_ms": float(t_sb_ms),
        "speedup_ts_vs_sb": float(t_sb_ms / max(t_ts_ms, 1e-12)),
        "rel_err_ts_vs_sb": float(err_ts_vs_sb),
        "rel_l2_err_ts_vs_exact": float(err_ts_vs_ex),
        "max_rel_err_ts_vs_exact": float(max_rel_ts_vs_ex),
        "max_rel_err_sb_vs_exact": float(max_rel_sb_vs_ex),
    }

