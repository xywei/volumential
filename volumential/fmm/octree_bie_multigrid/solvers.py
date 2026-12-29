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


def solve_bie_gmres_mg(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    preconditioner: Any | None = None,
    tol: float = 1e-10,
    restart: int = 50,
    maxiter: int = 200,
) -> OctreeMGResult:
    """Solve any linear BIE system via right-preconditioned GMRES.

    Monitors the true unpreconditioned relative residual
    :math:`\\|b - A x\\|_2 / \\|b\\|_2` identically for unpreconditioned and
    preconditioned solves.
    """
    b_raw = np.asarray(rhs).ravel()
    n = int(b_raw.size)
    op_owner = getattr(matvec, "__self__", None)
    is_cplx = bool(
        np.iscomplexobj(b_raw)
        or getattr(op_owner, "is_complex", False)
        or (
            preconditioner is not None
            and getattr(preconditioner, "is_complex", False)
        )
    )
    if not is_cplx and op_owner is None and n > 0:
        # Probe operator output dtype on a zero vector when matvec is a raw callable
        probe = np.asarray(matvec(np.zeros(n, dtype=np.float64)))
        is_cplx = bool(np.iscomplexobj(probe))
    dt = np.dtype(np.complex128 if is_cplx else np.float64)
    b = np.ascontiguousarray(b_raw, dtype=dt)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)

    if preconditioner is not None and hasattr(preconditioner, "reset_timers"):
        preconditioner.reset_timers()

    n_mv = [0]

    def _mv(v: np.ndarray) -> np.ndarray:
        n_mv[0] += 1
        if preconditioner is not None:
            res = np.asarray(matvec(preconditioner.apply(v)))
        else:
            res = np.asarray(matvec(v))
        if np.iscomplexobj(res) and not is_cplx:
            raise TypeError(
                "Operator returned complex output during a real-valued GMRES solve"
            )
        return res.astype(dt, copy=False)

    linop_cls: Any = LinearOperator
    linop = linop_cls((n, n), matvec=_mv, dtype=dt)
    history: list[float] = []

    def _cb(pr_norm: float) -> None:
        history.append(float(pr_norm))

    t0 = time.perf_counter()
    y_sol, info = gmres(
        linop,
        b,
        rtol=float(tol),
        atol=0.0,
        restart=min(int(restart), n),
        maxiter=int(maxiter),
        callback=_cb,
        callback_type="pr_norm",
    )
    if preconditioner is not None:
        x_sol = np.asarray(preconditioner.apply(y_sol), dtype=dt)
    else:
        x_sol = np.asarray(y_sol, dtype=dt)
    gmres_ms = (time.perf_counter() - t0) * 1e3

    precond_apply_ms = (
        float(getattr(preconditioner, "total_apply_ms", 0.0))
        if preconditioner is not None
        else 0.0
    )
    precond_setup_ms = (
        float(preconditioner.stats.total_setup_ms)
        if preconditioner is not None and hasattr(preconditioner, "stats")
        else 0.0
    )

    r_true = b - np.asarray(matvec(x_sol))
    final_rel = float(np.linalg.norm(r_true) / b_norm)
    return OctreeMGResult(
        converged=(int(info) == 0 and final_rel <= max(10.0 * tol, 1e-13)),
        n_iterations=len(history),
        final_rel_residual=final_rel,
        precond_setup_ms=precond_setup_ms,
        gmres_solve_ms=float(gmres_ms),
        total_ms=float(precond_setup_ms + gmres_ms),
        precond_apply_ms=precond_apply_ms,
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
    """Solve an SPD first-kind BIE system via Preconditioned Conjugate Gradient.

    Supports both Euclidean-SPD systems (``weights=None``, e.g. Galerkin
    hypersingular :math:`N` or pre-scaled :math:`\\tilde{S}`) and
    :math:`W`-self-adjoint Nystr\\\"om operators (pass quadrature ``weights`` to
    solve the algebraically equivalent Euclidean-SPD system
    :math:`\\tilde{A} \\tilde{x} = \\tilde{b}` with
    :math:`\\tilde{A} = W^{1/2} A W^{-1/2}` using
    :meth:`OctreeBIEMultigrid.apply_scaled`).

    Monitors the true unscaled relative residual :math:`\\|b - A x\\|_2 / \\|b\\|_2`.
    """
    b = np.ascontiguousarray(np.asarray(rhs, dtype=np.float64).ravel())
    n = int(b.size)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)

    if preconditioner is not None and hasattr(preconditioner, "reset_timers"):
        preconditioner.reset_timers()

    use_w = weights is not None
    if use_w:
        assert weights is not None
        sw = np.sqrt(
            np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 1e-30)
        )
        isw = 1.0 / sw
        b_tilde = sw * b
    else:
        sw = None
        isw = None
        b_tilde = b

    b_tilde_norm = max(float(np.linalg.norm(b_tilde)), 1e-30)
    n_mv = [0]

    def _apply_a_tilde(v: np.ndarray) -> np.ndarray:
        n_mv[0] += 1
        if use_w:
            assert sw is not None and isw is not None
            return sw * np.asarray(matvec(isw * v), dtype=np.float64)
        return np.asarray(matvec(v), dtype=np.float64)

    def _apply_m_tilde(v: np.ndarray) -> np.ndarray:
        if preconditioner is None:
            return v.copy()
        if use_w and hasattr(preconditioner, "apply_scaled"):
            return np.asarray(preconditioner.apply_scaled(v), dtype=np.float64)
        return np.asarray(preconditioner.apply(v), dtype=np.float64)

    t0 = time.perf_counter()
    x_t = np.zeros(n, dtype=np.float64)
    r_t = b_tilde.copy()
    z_t = _apply_m_tilde(r_t)
    p_t = z_t.copy()
    rz = float(np.dot(r_t, z_t))
    history: list[float] = []
    converged = False

    if float(np.linalg.norm(r_t)) / b_tilde_norm <= tol:
        converged = True
    else:
        for _it in range(int(maxiter)):
            ap_t = _apply_a_tilde(p_t)
            pap = float(np.dot(p_t, ap_t))
            if not math.isfinite(pap) or pap <= 0.0:
                break
            alpha_k = rz / pap
            x_t = x_t + alpha_k * p_t
            r_t = r_t - alpha_k * ap_t
            rel_res = float(np.linalg.norm(r_t)) / b_tilde_norm
            history.append(rel_res)
            if rel_res <= tol:
                converged = True
                break
            z_t = _apply_m_tilde(r_t)
            rz_new = float(np.dot(r_t, z_t))
            if not math.isfinite(rz_new) or abs(rz) <= 1e-300:
                break
            beta_k = rz_new / rz
            p_t = z_t + beta_k * p_t
            rz = rz_new

    x_sol = (isw * x_t) if (use_w and isw is not None) else x_t
    solve_ms = (time.perf_counter() - t0) * 1e3

    precond_apply_ms = (
        float(getattr(preconditioner, "total_apply_ms", 0.0))
        if preconditioner is not None
        else 0.0
    )
    precond_setup_ms = (
        float(preconditioner.stats.total_setup_ms)
        if preconditioner is not None and hasattr(preconditioner, "stats")
        else 0.0
    )
    r_true = b - np.asarray(matvec(x_sol), dtype=np.float64)
    final_rel = float(np.linalg.norm(r_true) / b_norm)
    return OctreeMGResult(
        converged=bool(converged and final_rel <= max(20.0 * tol, 1e-12)),
        n_iterations=len(history),
        final_rel_residual=final_rel,
        precond_setup_ms=precond_setup_ms,
        gmres_solve_ms=float(solve_ms),
        total_ms=float(precond_setup_ms + solve_ms),
        precond_apply_ms=precond_apply_ms,
        n_matvecs=int(n_mv[0]),
        residual_history=tuple(history),
        solution=x_sol,
    )
