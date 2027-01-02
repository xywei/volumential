# SPDX-License-Identifier: MIT
"""Shared Krylov (right-preconditioned GMRES / PCG) and SVD block helpers."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


def precond_timings(preconditioner: Any | None) -> tuple[float, float]:
    """Return ``(setup_ms, apply_ms)`` from an optional preconditioner."""
    if preconditioner is None:
        return 0.0, 0.0
    setup = (
        float(preconditioner.stats.total_setup_ms)
        if hasattr(preconditioner, "stats")
        else 0.0
    )
    return setup, float(getattr(preconditioner, "total_apply_ms", 0.0))


def run_right_precond_gmres(
    n: int,
    is_complex: bool,
    apply_fn: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    preconditioner: Any | None = None,
    tol: float = 1e-10,
    restart: int = 50,
    maxiter: int = 200,
) -> tuple[int, float, list[float], np.ndarray, np.ndarray, float, int]:
    """Run right-preconditioned GMRES returning timing, history, and solution."""
    dt = np.dtype(
        np.complex128
        if (is_complex or bool(np.iscomplexobj(rhs)))
        else np.float64
    )
    b = np.ascontiguousarray(rhs, dtype=dt).reshape(n)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)
    if preconditioner is not None and hasattr(preconditioner, "reset_timers"):
        preconditioner.reset_timers()

    n_mv = [0]

    def _mv(v: np.ndarray) -> np.ndarray:
        n_mv[0] += 1
        res = np.asarray(
            apply_fn(preconditioner.apply(v) if preconditioner is not None else v)
        )
        if np.iscomplexobj(res) and not (dt.kind == "c"):
            raise TypeError(
                "Operator returned complex output during real GMRES solve"
            )
        return res.astype(dt, copy=False)

    history: list[float] = []
    linop_cls: Any = LinearOperator
    t0 = time.perf_counter()
    y_sol, info = gmres(
        linop_cls((n, n), matvec=_mv, dtype=dt),
        b,
        rtol=float(tol),
        atol=0.0,
        restart=min(int(restart), max(n, 1)),
        maxiter=int(maxiter),
        callback=lambda r: history.append(float(r)),
        callback_type="pr_norm",
    )
    x_sol = np.asarray(
        preconditioner.apply(y_sol) if preconditioner is not None else y_sol,
        dtype=dt,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return int(info), float(elapsed_ms), history, x_sol, b, b_norm, int(n_mv[0])


def run_pcg(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    preconditioner: Any | None = None,
    weights: np.ndarray | None = None,
    tol: float = 1e-10,
    maxiter: int = 400,
) -> tuple[bool, float, list[float], np.ndarray, np.ndarray, float, int]:
    """Run diagonally-scaled PCG for an SPD operator."""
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
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return converged, float(elapsed_ms), history, x_sol, b, b_norm, int(n_mv[0])


def svd_truncate_matrix(
    mat: np.ndarray,
    tol: float,
    *,
    max_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute truncated SVD ``(U_k, S_k * Vh_k, rank)`` with relative *tol*."""
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        dt = mat.dtype
        return (
            np.empty((mat.shape[0], 0), dtype=dt),
            np.empty((0, mat.shape[1]), dtype=dt),
            0,
        )
    rank = int(np.searchsorted(-s, -tol * s[0], side="right"))
    if max_rank is not None:
        rank = min(rank, int(max_rank))
    rank = max(rank, 1)
    return (
        np.ascontiguousarray(u[:, :rank]),
        np.ascontiguousarray(s[:rank, None] * vh[:rank, :]),
        rank,
    )


def check_dl_constant_identity(
    apply_dl: Callable[[np.ndarray], np.ndarray],
    n_nodes: int,
    *,
    expected: float = -0.5,
    tol: float | None = None,
) -> dict[str, float | bool]:
    """Verify the closed-surface Laplace double-layer identity ``D[1] = expected``.

    Applies *apply_dl* to the constant-1 density to catch under-resolved near
    rows on large smooth or curved-edge patches before a full BIE solve.
    """
    ones = np.ones(int(n_nodes), dtype=np.float64)
    diff = np.asarray(apply_dl(ones), dtype=np.float64).ravel() - float(expected)
    max_err = float(np.max(np.abs(diff))) if diff.size else 0.0
    den = math.sqrt(max(diff.size, 1)) * max(abs(expected), 1.0)
    rel_l2 = float(np.linalg.norm(diff) / den)
    ok = True if tol is None else (max_err <= float(tol))
    return {"max_err": max_err, "rel_l2_err": rel_l2, "passed": ok}
