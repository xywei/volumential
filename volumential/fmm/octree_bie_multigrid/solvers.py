# SPDX-License-Identifier: MIT
"""Krylov drivers (GMRES/PCG) and cycle/BSR helpers for OMG-BIE."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from volumential.fmm._bie_common.solvers import (
    precond_timings,
    run_pcg,
    run_right_precond_gmres,
)
from volumential.fmm._omg_bie_kernels import (
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
)
from volumential.fmm.octree_bie_multigrid.kernels import _apply_csr_gs_sweep
from volumential.fmm.octree_bie_multigrid.types import OctreeMGResult


if TYPE_CHECKING:
    from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid


def _run_bsr_matvec_k_c(
    bsr_t: tuple[Any, Any, np.ndarray], x_ch: np.ndarray, y_ch: np.ndarray, *,
    parallel: bool, add_to_y: bool,
) -> None:
    _get_mg_loopty_kernel(
        "bsr_matvec_k", x_ch.dtype.str, parallel=parallel, add_to_y=add_to_y,
    )(bsr_col=bsr_t[0], bsr_blk=bsr_t[1], bsr_data=bsr_t[2], x_ch=x_ch, y_ch=y_ch)


def _apply_csr_sym_gs(
    indptr: np.ndarray, indices: np.ndarray, data: np.ndarray,
    diag_vals: np.ndarray, diag_inv: np.ndarray, rhs: np.ndarray,
    direction: Literal["forward", "backward", "sym"], w: float, *, use_c: bool,
) -> np.ndarray:
    if direction in ("forward", "backward"):
        return _apply_csr_gs_sweep(
            indptr, indices, data, diag_inv, rhs, min(max(w, 1e-4), 1.95),
            +1 if direction == "forward" else -1, use_compiled_c=use_c,
        )
    z1 = _apply_csr_gs_sweep(
        indptr, indices, data, diag_inv, rhs, 1.0, +1, use_compiled_c=use_c,
    )
    return w * _apply_csr_gs_sweep(
        indptr, indices, data, diag_inv, diag_vals * z1, 1.0, -1,
        use_compiled_c=use_c,
    )


def _recursive_cycle(
    lev: int, n_levs: int, f_cur: np.ndarray, *, n_coarse_calls: int,
    n_pre: int, n_post: int, solve_bot: Callable[[np.ndarray], np.ndarray],
    apply_op: Callable[[int, np.ndarray], np.ndarray],
    pre_smooth: Callable[[int, np.ndarray], np.ndarray],
    post_smooth: Callable[[int, np.ndarray], np.ndarray],
    restrict: Callable[[int, np.ndarray], np.ndarray],
    prolong: Callable[[int, np.ndarray], np.ndarray],
) -> np.ndarray:
    if lev == n_levs - 1:
        return solve_bot(f_cur)
    u = pre_smooth(lev, f_cur)
    for _ in range(n_pre - 1):
        u = u + pre_smooth(lev, f_cur - apply_op(lev, u))
    fn = restrict(lev, f_cur - apply_op(lev, u))
    kw: dict[str, Any] = {
        "n_coarse_calls": n_coarse_calls, "n_pre": n_pre, "n_post": n_post,
        "solve_bot": solve_bot, "apply_op": apply_op, "pre_smooth": pre_smooth,
        "post_smooth": post_smooth, "restrict": restrict, "prolong": prolong,
    }
    en = _recursive_cycle(lev + 1, n_levs, fn, **kw)
    if n_coarse_calls >= 2 and lev + 1 < n_levs - 1:
        en = en + _recursive_cycle(lev + 1, n_levs, fn - apply_op(lev + 1, en), **kw)
    u = u + prolong(lev, en)
    for _ in range(n_post):
        u = u + post_smooth(lev, f_cur - apply_op(lev, u))
    return u


def _repeat_coarse_cycle(
    r0: np.ndarray, n_rep: int, apply_0: Callable[[np.ndarray], np.ndarray],
    cycle_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    z = cycle_fn(r0)
    for _ in range(n_rep - 1):
        z = z + cycle_fn(r0 - apply_0(z))
    return z


def solve_bie_gmres_mg(
    matvec: Callable[[np.ndarray], np.ndarray], rhs: np.ndarray, *,
    preconditioner: OctreeBIEMultigrid | None = None, tol: float = 1e-10,
    restart: int = 80, maxiter: int = 300,
) -> OctreeMGResult:
    """Solve ``A u = rhs`` using right-preconditioned GMRES."""
    ra = np.asarray(rhs).ravel()
    n = int(ra.size)
    is_c = bool(
        np.iscomplexobj(ra)
        or (preconditioner is not None and preconditioner.is_complex)
    )
    try:
        info, s_ms, hist, x_sol, b, b_norm, n_mv = run_right_precond_gmres(
            n, is_c, matvec, ra, preconditioner=preconditioner,
            tol=tol, restart=restart, maxiter=maxiter,
        )
    except TypeError:
        if is_c:
            raise
        info, s_ms, hist, x_sol, b, b_norm, n_mv = run_right_precond_gmres(
            n, True, matvec, ra, preconditioner=preconditioner,
            tol=tol, restart=restart, maxiter=maxiter,
        )
    rel = float(np.linalg.norm(b - np.asarray(matvec(x_sol))) / b_norm)
    s_set, p_ms = precond_timings(preconditioner)
    return OctreeMGResult(
        converged=bool(info == 0 and rel <= max(10.0 * tol, 1e-13)),
        n_iterations=len(hist), final_rel_residual=rel, precond_setup_ms=s_set,
        gmres_solve_ms=s_ms, total_ms=s_set + s_ms, precond_apply_ms=p_ms,
        n_matvecs=n_mv, residual_history=tuple(hist), solution=x_sol,
    )


def solve_bie_pcg_mg(
    matvec: Callable[[np.ndarray], np.ndarray], rhs: np.ndarray, *,
    preconditioner: OctreeBIEMultigrid | None = None,
    weights: np.ndarray | None = None, tol: float = 1e-10, maxiter: int = 200,
) -> OctreeMGResult:
    """Solve an SPD BIE system using preconditioned conjugate gradient."""
    ra = np.asarray(rhs, dtype=np.float64).ravel()
    w = None if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if w is not None and w.size != ra.size and ra.size % w.size == 0:
        w = np.repeat(w, ra.size // w.size)
    ok, s_ms, hist, x_sol, b, b_norm, n_mv = run_pcg(
        matvec, ra, preconditioner=preconditioner, weights=w,
        tol=tol, maxiter=maxiter,
    )
    rel = float(np.linalg.norm(b - np.asarray(matvec(x_sol), np.float64)) / b_norm)
    s_set, p_ms = precond_timings(preconditioner)
    return OctreeMGResult(
        converged=bool(ok and rel <= max(20.0 * tol, 1e-12)),
        n_iterations=len(hist), final_rel_residual=rel, precond_setup_ms=s_set,
        gmres_solve_ms=s_ms, total_ms=s_set + s_ms, precond_apply_ms=p_ms,
        n_matvecs=n_mv, residual_history=tuple(hist), solution=x_sol,
    )
