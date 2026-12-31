# SPDX-License-Identifier: MIT
"""Right-preconditioned GMRES and PCG Krylov drivers for OctreeBIEMultigrid."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse.linalg import (
    LinearOperator,
    gmres,
)

from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid
from volumential.fmm.octree_bie_multigrid.types import OctreeMGResult


def _precond_timings(preconditioner: Any | None) -> tuple[float, float]:
    """Return ``(setup_ms, apply_ms)`` from an optional preconditioner."""
    if preconditioner is None:
        return 0.0, 0.0
    setup = float(preconditioner.stats.total_setup_ms) if hasattr(preconditioner,
        "stats") else 0.0
    return setup, float(getattr(preconditioner, "total_apply_ms", 0.0))


def solve_bie_gmres_mg(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    preconditioner: Any | None = None,
    tol: float = 1e-10,
    restart: int = 50,
    maxiter: int = 200,
) -> OctreeMGResult:
    """Solve any linear BIE system via right-preconditioned GMRES."""
    b_raw = np.asarray(rhs).ravel()
    n = int(b_raw.size)
    op_owner = getattr(matvec, "__self__", None)
    is_cplx = bool(
        np.iscomplexobj(b_raw)
        or getattr(op_owner, "is_complex", False)
        or (preconditioner is not None and getattr(preconditioner, "is_complex",
        False))
    )
    if not is_cplx and op_owner is None and n > 0:
        is_cplx = bool(np.iscomplexobj(np.asarray(matvec(np.zeros(n)))))
    dt = np.dtype(np.complex128 if is_cplx else np.float64)
    b = np.ascontiguousarray(b_raw, dtype=dt)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)
    if preconditioner is not None and hasattr(preconditioner, "reset_timers"):
        preconditioner.reset_timers()

    n_mv, history = [0], []

    def _mv(v: np.ndarray) -> np.ndarray:
        n_mv[0] += 1
        res = np.asarray(matvec(preconditioner.apply(v)
            if preconditioner is not None else v))
        if np.iscomplexobj(res) and not is_cplx:
            raise TypeError(
                "Operator returned complex output during real GMRES solve")
        return res.astype(dt, copy=False)

    linop_cls: Any = LinearOperator
    t0 = time.perf_counter()
    y_sol, info = gmres(
        linop_cls((n, n), matvec=_mv, dtype=dt),
        b,
        rtol=float(tol),
        atol=0.0,
        restart=min(int(restart), n),
        maxiter=int(maxiter),
        callback=lambda pr: history.append(float(pr)),
        callback_type="pr_norm",
    )
    x_sol = np.asarray(
        preconditioner.apply(y_sol) if preconditioner is not None else y_sol,
        dtype=dt
    )
    gmres_ms = (time.perf_counter() - t0) * 1e3
    setup_ms, apply_ms = _precond_timings(preconditioner)
    final_rel = float(np.linalg.norm(b - np.asarray(matvec(x_sol))) / b_norm)
    return OctreeMGResult(
        converged=(int(info) == 0 and final_rel <= max(10.0 * tol, 1e-13)),
        n_iterations=len(history),
        final_rel_residual=final_rel,
        precond_setup_ms=setup_ms,
        gmres_solve_ms=float(gmres_ms),
        total_ms=float(setup_ms + gmres_ms),
        precond_apply_ms=apply_ms,
        n_matvecs=int(n_mv[0]),
        residual_history=tuple(history),
        solution=x_sol,
    )


def solve_bie_pcg_mg(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    preconditioner: OctreeBIEMultigrid | Any | None = None,
    weights: np.ndarray | None = None,
    tol: float = 1e-10,
    maxiter: int = 400,
) -> OctreeMGResult:
    """Solve an SPD first-kind BIE system via Preconditioned Conjugate Gradient."""
    b = np.ascontiguousarray(np.asarray(rhs, dtype=np.float64).ravel())
    b_norm = max(float(np.linalg.norm(b)), 1e-30)
    if preconditioner is not None and hasattr(preconditioner, "reset_timers"):
        preconditioner.reset_timers()

    sw = (
        np.sqrt(np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 1e-30))
        if weights is not None
        else None
    )
    isw = None if sw is None else (1.0 / sw)
    b_tilde = b if sw is None else (sw * b)
    b_tilde_norm = max(float(np.linalg.norm(b_tilde)), 1e-30)
    n_mv = [0]

    def _apply_a(v: np.ndarray) -> np.ndarray:
        n_mv[0] += 1
        if sw is not None and isw is not None:
            return sw * np.asarray(matvec(isw * v), dtype=np.float64)
        return np.asarray(matvec(v), dtype=np.float64)

    def _apply_m(v: np.ndarray) -> np.ndarray:
        if preconditioner is None:
            return v.copy()
        fn = (
            preconditioner.apply_scaled
            if (sw is not None and hasattr(preconditioner, "apply_scaled"))
            else preconditioner.apply
        )
        return np.asarray(fn(v), dtype=np.float64)

    t0 = time.perf_counter()
    x_t, r_t = np.zeros_like(b), b_tilde.copy()
    z_t = _apply_m(r_t)
    p_t, rz, history = z_t.copy(), float(np.dot(r_t, z_t)), []
    converged = (float(np.linalg.norm(r_t)) / b_tilde_norm) <= tol
    if not converged:
        for _ in range(int(maxiter)):
            ap_t = _apply_a(p_t)
            pap = float(np.dot(p_t, ap_t))
            if not math.isfinite(pap) or pap <= 0.0:
                break
            ak = rz / pap
            x_t = x_t + ak * p_t
            r_t = r_t - ak * ap_t
            rel = float(np.linalg.norm(r_t)) / b_tilde_norm
            history.append(rel)
            if rel <= tol:
                converged = True
                break
            z_t = _apply_m(r_t)
            rz_new = float(np.dot(r_t, z_t))
            if not math.isfinite(rz_new) or abs(rz) <= 1e-300:
                break
            p_t, rz = z_t + (rz_new / rz) * p_t, rz_new

    x_sol = x_t if isw is None else (isw * x_t)
    solve_ms = (time.perf_counter() - t0) * 1e3
    setup_ms, apply_ms = _precond_timings(preconditioner)
    final_rel = float(np.linalg.norm(b - np.asarray(matvec(x_sol),
        dtype=np.float64)) / b_norm)
    return OctreeMGResult(
        converged=bool(converged and final_rel <= max(20.0 * tol, 1e-12)),
        n_iterations=len(history),
        final_rel_residual=final_rel,
        precond_setup_ms=setup_ms,
        gmres_solve_ms=float(solve_ms),
        total_ms=float(setup_ms + solve_ms),
        precond_apply_ms=apply_ms,
        n_matvecs=int(n_mv[0]),
        residual_history=tuple(history),
        solution=x_sol,
    )
