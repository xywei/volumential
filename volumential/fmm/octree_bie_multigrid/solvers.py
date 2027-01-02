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
    ip: np.ndarray, ix: np.ndarray, dt: np.ndarray, dg: np.ndarray,
    dgi: np.ndarray, rhs: np.ndarray,
    direction: Literal["forward", "backward", "sym"], w: float, *, use_c: bool,
) -> np.ndarray:
    if direction in ("forward", "backward"):
        return _apply_csr_gs_sweep(
            ip, ix, dt, dgi, rhs, min(max(w, 1e-4), 1.95),
            +1 if direction == "forward" else -1, use_compiled_c=use_c,
        )
    z1 = _apply_csr_gs_sweep(ip, ix, dt, dgi, rhs, 1.0, +1, use_compiled_c=use_c)
    return w * _apply_csr_gs_sweep(
        ip, ix, dt, dgi, dg * z1, 1.0, -1, use_compiled_c=use_c,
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
    def _rec(lv: int, fc: np.ndarray) -> np.ndarray:
        if lv == n_levs - 1:
            return solve_bot(fc)
        u = pre_smooth(lv, fc)
        for _ in range(n_pre - 1):
            u = u + pre_smooth(lv, fc - apply_op(lv, u))
        fn = restrict(lv, fc - apply_op(lv, u))
        en = _rec(lv + 1, fn)
        if n_coarse_calls >= 2 and lv + 1 < n_levs - 1:
            en = en + _rec(lv + 1, fn - apply_op(lv + 1, en))
        u = u + prolong(lv, en)
        for _ in range(n_post):
            u = u + post_smooth(lv, fc - apply_op(lv, u))
        return u

    return _rec(lev, f_cur)


def _repeat_coarse_cycle(
    r0: np.ndarray, n_rep: int, apply_0: Callable[[np.ndarray], np.ndarray],
    cycle_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    z = cycle_fn(r0)
    for _ in range(n_rep - 1):
        z = z + cycle_fn(r0 - apply_0(z))
    return z


def _pack_mg_result(
    ok: bool, s_ms: float, hist: list[float], x: np.ndarray, b: np.ndarray,
    bn: float, nmv: int, mv: Callable[[np.ndarray], np.ndarray],
    pre: OctreeBIEMultigrid | None, rtol: float, real_only: bool = False,
) -> OctreeMGResult:
    ax = np.asarray(mv(x), np.float64) if real_only else np.asarray(mv(x))
    rel = float(np.linalg.norm(b - ax) / bn)
    s_set, p_ms = precond_timings(pre)
    return OctreeMGResult(
        converged=bool(ok and rel <= rtol), n_iterations=len(hist),
        final_rel_residual=rel, precond_setup_ms=s_set, gmres_solve_ms=s_ms,
        total_ms=s_set + s_ms, precond_apply_ms=p_ms, n_matvecs=nmv,
        residual_history=tuple(hist), solution=x,
    )


def solve_bie_gmres_mg(
    matvec: Callable[[np.ndarray], np.ndarray], rhs: np.ndarray, *,
    preconditioner: OctreeBIEMultigrid | None = None, tol: float = 1e-10,
    restart: int = 80, maxiter: int = 300,
) -> OctreeMGResult:
    """Solve ``A u = rhs`` using right-preconditioned GMRES."""
    ra = np.asarray(rhs).ravel()
    ic = bool(
        np.iscomplexobj(ra)
        or (preconditioner is not None and preconditioner.is_complex)
    )
    kw: dict[str, Any] = {
        "preconditioner": preconditioner, "tol": tol,
        "restart": restart, "maxiter": maxiter,
    }
    try:
        r = run_right_precond_gmres(int(ra.size), ic, matvec, ra, **kw)
    except TypeError:
        if ic:
            raise
        r = run_right_precond_gmres(int(ra.size), True, matvec, ra, **kw)
    return _pack_mg_result(
        r[0] == 0, *r[1:], matvec, preconditioner, max(10.0 * tol, 1e-13),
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
    r = run_pcg(
        matvec, ra, preconditioner=preconditioner, weights=w,
        tol=tol, maxiter=maxiter,
    )
    return _pack_mg_result(
        *r, matvec, preconditioner, max(20.0 * tol, 1e-12), real_only=True,
    )
