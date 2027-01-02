# SPDX-License-Identifier: MIT
"""Unified precision-aware Krylov core.

Provides :func:`~volumential.solvers.krylov.gmres` alongside
:func:`~volumential.solvers.mixed_precision.fgmres`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from volumential.solvers.mixed_precision._fgmres import (
    MixedPrecisionSolveResult,
    _as_mv,
    _resolve_solver_precision_budget,
    _VectorOps,
    fgmres,
)


KrylovSolveResult = MixedPrecisionSolveResult


def resolve_solver_precision_budget(
    precision_budget: Any | None,
    b: Any,
    *,
    rtol: float = 1e-10,
    dtype: np.dtype[Any] | type | None = None,
) -> tuple[np.dtype[Any] | type | None, dict[str, Any] | None]:
    """Resolve *precision_budget* into ``(effective_dtype, budget_summary)``.

    Delegates to ``volumential._runtime.precision`` as the single source of
    truth for precision policies, rounding-floor models, and optional
    ``loopty`` ``PrecisionBudget`` objects.
    """
    return _resolve_solver_precision_budget(
        precision_budget, b, rtol=rtol, dtype=dtype
    )


def gmres(
    matvec: Callable[[Any], Any] | Any,
    b: Any,
    *,
    x0: Any | None = None,
    M: Callable[[Any], Any] | Any | None = None,  # noqa: N803
    left_preconditioner: Callable[[Any], Any] | Any | None = None,
    rtol: float = 1e-10,
    atol: float = 0.0,
    maxiter: int = 200,
    restart: int | None = None,
    dgks_eta: float = 0.7071067811865476,
    callback: Callable[[int, float], None] | None = None,
    queue: Any | None = None,
    dtype: np.dtype[Any] | type | None = None,
    precision_budget: Any | None = None,
    verify_true_residual: bool = False,
) -> Any:
    """Solve :math:`A x = b` via DGKS-orthogonalized GMRES.

    Supports real and complex systems, host NumPy arrays and OpenCL
    :class:`pyopencl.array.Array` vectors, optional right preconditioning
    (*M*), optional left preconditioning (*left_preconditioner*), and
    declarative :class:`~volumential._runtime.precision.PrecisionPolicy` /
    ``loopty`` ``PrecisionBudget`` working-dtype selection.

    Shares the Arnoldi / Givens / DGKS engine with
    :func:`~volumential.solvers.mixed_precision.fgmres` so that
    there is only one Krylov orthogonalization core in :mod:`volumential`.
    """
    eff_dt, pb_info = _resolve_solver_precision_budget(
        precision_budget, b, rtol=rtol, dtype=dtype
    )
    a_op = _as_mv(matvec)
    l_op = None if left_preconditioner is None else _as_mv(left_preconditioner)

    if l_op is None:
        res = fgmres(
            a_op,
            b,
            x0=x0,
            M=M,
            rtol=rtol,
            atol=atol,
            maxiter=maxiter,
            restart=restart,
            dgks_eta=dgks_eta,
            callback=callback,
            queue=queue,
            dtype=eff_dt,
            precision_budget=None,
            inner_precision_label=(
                pb_info["tier"]
                if pb_info is not None
                else ("none" if M is None else "right")
            ),
            verify_true_residual=verify_true_residual,
        )
        res.speedup_breakdown["method"] = "gmres"
        res.speedup_breakdown["preconditioning"] = (
            "none" if M is None else "right"
        )
        if pb_info is not None:
            res.speedup_breakdown["precision_budget"] = pb_info
        return res

    ops = _VectorOps.from_array(b, queue=queue, dtype=eff_dt)
    b_orig = ops.coerce(b)
    b_left = ops.coerce(l_op(b_orig))

    def _left_matvec(v: Any) -> Any:
        return ops.coerce(l_op(ops.coerce(a_op(v))))

    res = fgmres(
        _left_matvec,
        b_left,
        x0=x0,
        M=M,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        restart=restart,
        dgks_eta=dgks_eta,
        callback=callback,
        queue=ops.queue,
        dtype=ops.dtype,
        precision_budget=None,
        inner_precision_label=(
            pb_info["tier"]
            if pb_info is not None
            else ("split" if M is not None else "left")
        ),
        verify_true_residual=False,
    )
    if verify_true_residual:
        bn = ops.norm(b_orig)
        if bn == 0.0:
            res.true_rel_residual = 0.0
        else:
            r_true = ops.axpy(b_orig, -1.0, ops.coerce(a_op(res.x)))
            rn_true = ops.norm(r_true)
            res.true_rel_residual = rn_true / bn
            res.converged = bool(
                res.converged
                and math.isfinite(rn_true)
                and rn_true <= max(float(atol), float(rtol) * bn)
            )
    res.speedup_breakdown["method"] = "gmres"
    res.speedup_breakdown["preconditioning"] = (
        "split" if M is not None else "left"
    )
    if pb_info is not None:
        res.speedup_breakdown["precision_budget"] = pb_info
    return res


__all__ = [
    "KrylovSolveResult",
    "MixedPrecisionSolveResult",
    "fgmres",
    "gmres",
    "resolve_solver_precision_budget",
]
