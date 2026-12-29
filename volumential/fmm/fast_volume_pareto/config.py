# SPDX-License-Identifier: MIT
"""Analytical Gaussian 3D volume potentials and Pareto solver config selector."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erf

from volumential.fmm.fast_volume_pareto.types import (
    ParetoKernelKind,
    ParetoSolverKind,
    ParetoVolumeConfig,
)


def eval_gaussian_laplace_potential_3d(
    pts_3xn: np.ndarray,
    centers: np.ndarray,
    alphas: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact 3D free-space Laplace ``(f, u)`` for a sum of Gaussians.

    For each component :math:`f_k(x) = w_k e^{-\\alpha_k |x - c_k|^2}`, the
    exact free-space volume potential :math:`u_k(x) = \\int_{\\mathbb{R}^3}
    f_k(y) / (4\\pi |x - y|) \\, dy` is

    .. math::

        u_k(x) = w_k \\frac{\\sqrt{\\pi}}{4 \\alpha_k^{3/2}}
                 \\frac{\\operatorname{erf}(\\sqrt{\\alpha_k}\\, r_k)}{r_k},
        \\qquad u_k(c_k) = \\frac{w_k}{2 \\alpha_k},

    computed stably near :math:`r_k = 0` via the exact Taylor series.

    :arg pts_3xn: Evaluation coordinates of shape ``(3, N)``.
    :arg centers: Gaussian centers of shape ``(K, 3)``.
    :arg alphas: Positive Gaussian exponents of shape ``(K,)``.
    :arg weights: Optional component amplitudes of shape ``(K,)`` (default 1).
    :returns: ``(f, u)`` arrays of shape ``(N,)``.
    """
    pts = np.asarray(pts_3xn, dtype=np.float64)
    ctrs = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    als = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    ws = (
        np.ones(als.size, dtype=np.float64)
        if weights is None
        else np.atleast_1d(np.asarray(weights, dtype=np.float64))
    )
    n_pts = int(pts.shape[1])
    f_tot = np.zeros(n_pts, dtype=np.float64)
    u_tot = np.zeros(n_pts, dtype=np.float64)
    sqrt_pi = math.sqrt(math.pi)

    for k in range(int(als.size)):
        a = float(als[k])
        w = float(ws[k])
        c = ctrs[k]
        dx = pts[0] - c[0]
        dy = pts[1] - c[1]
        dz = pts[2] - c[2]
        r2 = dx * dx + dy * dy + dz * dz
        f_tot += w * np.exp(-a * r2)

        r = np.sqrt(r2)
        sr = math.sqrt(a) * r
        small = sr < 1.0e-4
        val = np.empty(n_pts, dtype=np.float64)
        if np.any(small):
            sr2 = sr[small] ** 2
            # erf(x)/x = (2/sqrt(pi)) * (1 - x^2/3 + x^4/10 - x^6/42)
            val[small] = (w / (2.0 * a)) * (
                1.0 - sr2 / 3.0 + (sr2 * sr2) / 10.0 - (sr2 * sr2 * sr2) / 42.0
            )
        large = ~small
        if np.any(large):
            val[large] = (
                w * (sqrt_pi / (4.0 * (a**1.5))) * (erf(sr[large]) / r[large])
            )
        u_tot += val

    return f_tot, u_tot


def select_pareto_volume_config(
    tol: float,
    *,
    adaptive: bool = False,
    kernel: ParetoKernelKind = "laplace",
    kappa: float = 0.0,
    domain: tuple[float, float] = (-1.0, 1.0),
    solver: ParetoSolverKind | None = None,
) -> ParetoVolumeConfig:
    """Select Pareto-optimal ``(solver, quad_order, tree_levels)`` for *tol*.

    Favors high-order big-box discretizations (``q = 8..16``) to minimize
    total box count and maximize BLAS-3 / AVX2+FMA arithmetic throughput on
    both smooth uniform and multi-scale adaptive 3D volume problems.

    :arg tol: Target relative max-norm error in ``(0, 1)``.
    :arg adaptive: ``False`` for smooth uniform problems, ``True`` for
        localized multi-scale problems requiring adaptive refinement.
    :arg kernel: ``"laplace"`` or ``"yukawa"``.
    :arg kappa: Screening parameter (``0.0`` for Laplace, ``> 0`` for Yukawa).
    :arg domain: Cubic domain bounds ``(a, b)``.
    :arg solver: Optional explicit solver override (``"sog_fmm"`` or
        ``"native_dmk"``). Defaults to ``"sog_fmm"``, which avoids large
        ``P^3`` proxy grids at high accuracy.
    :returns: :class:`ParetoVolumeConfig` recommendation.
    """
    tol_f = float(tol)
    if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    chosen_solver: ParetoSolverKind = "sog_fmm" if solver is None else solver

    if not adaptive:
        # Smooth uniform Pareto frontier: high-order big boxes (L=1 or L=2)
        if tol_f >= 5.0e-4:
            q, min_l, max_l = 8, 2, 2
            note = "L=2 (64 boxes) q=8 minimizes DOFs and List-1 FLOPs at 1e-3"
        elif tol_f >= 5.0e-6:
            q, min_l, max_l = 10, 2, 2
            note = "L=2 (64 boxes) q=10 hits 1e-5 with L3-resident SOG sweeps"
        elif tol_f >= 5.0e-8:
            q, min_l, max_l = 12, 2, 2
            note = "L=2 (64 boxes) q=12 achieves 1e-7 with minimal far-field work"
        elif tol_f >= 5.0e-10:
            q, min_l, max_l = 14, 2, 2
            note = "L=2 (64 boxes) q=14 achieves 1e-9 on high-throughput AVX2 sweeps"
        else:
            q, min_l, max_l = 16, 2, 2
            note = "L=2 (64 boxes) q=16 achieves <=1e-10 with compact 262k DOFs"
    elif tol_f >= 5.0e-4:
        q, min_l, max_l = 6, 1, 5
        note = "Adaptive q=6 (L=1..5) resolves sharp spikes cheaply at 1e-3"
    elif tol_f >= 5.0e-6:
        q, min_l, max_l = 8, 1, 6
        note = "Adaptive q=8 (L=1..6) balances local SOG and tree depth at 1e-5"
    elif tol_f >= 5.0e-8:
        q, min_l, max_l = 10, 1, 6
        note = "Adaptive q=10 (L=1..6) cuts box count sharply at 1e-7"
    elif tol_f >= 5.0e-10:
        q, min_l, max_l = 12, 1, 6
        note = "Adaptive q=12 (L=1..6) reaches 1e-9 with <300 MB RSS"
    else:
        q, min_l, max_l = 12, 1, 7
        note = "Adaptive q=12 (L=1..7) reaches <=1e-10 with zero-OOM SOG List-3/4"

    return ParetoVolumeConfig(
        solver=chosen_solver,
        quad_order=q,
        min_leaf_level=min_l,
        max_leaf_level=max_l,
        tol=tol_f,
        adaptive=bool(adaptive),
        kernel=kernel,
        kappa=float(kappa),
        domain=(float(domain[0]), float(domain[1])),
        rationale=note,
    )
