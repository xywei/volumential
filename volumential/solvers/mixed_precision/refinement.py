# SPDX-License-Identifier: MIT
"""Mixed-precision iterative refinement and adaptive multi-tier FGMRES."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np

from volumential.solvers.mixed_precision._fgmres import (
    MixedPrecisionSolveResult,
    _as_matvec_callable,
    _is_cl_array,
    _VectorOps,
    fgmres,
)


# ---------------------------------------------------------------------------
# Tier normalization and inner low-precision solver machinery
# ---------------------------------------------------------------------------

_TIER_ORDER: tuple[str, ...] = ("fp16_mixed", "fp32", "fp64")

_DEFAULT_TIER_MIN_TOL: dict[str, float] = {
    "fp16_mixed": 1.5e-2,
    "fp32": 1.0e-5,
    "fp64": 1.0e-11,
}

_DEFAULT_TIER_MAX_TOL: dict[str, float] = {
    "fp16_mixed": 1.0e-1,
    "fp32": 1.0e-2,
    "fp64": 1.0e-3,
}


def _normalize_tier_name(name: str) -> str:
    """Normalize a tier alias into ``'fp16_mixed'``, ``'fp32'``, or ``'fp64'``."""
    low = name.strip().lower()
    if low in ("fp16", "fp16_mixed", "half"):
        return "fp16_mixed"
    if low in ("fp32", "single", "float32"):
        return "fp32"
    if low in ("fp64", "double", "float64"):
        return "fp64"
    raise ValueError(
        f"Unknown inner precision tier {name!r}; "
        "expected 'fp16_mixed', 'fp32', or 'fp64'"
    )


def _tier_work_dtype(tier: str, is_complex: bool) -> np.dtype[Any]:
    """Return the Krylov working dtype for *tier* (FP32 compute for FP16-mixed)."""
    if tier in ("fp16_mixed", "fp32"):
        return np.dtype(np.complex64 if is_complex else np.float32)
    return np.dtype(np.complex128 if is_complex else np.float64)


def _normalize_inner_tiers(
    a_low: Any,
    a_fp64: Callable[[Any], Any],
    inner_precision: str,
    *,
    allow_fp64_fallback: bool = True,
) -> list[tuple[str, Callable[[Any], Any]]]:
    """Build an ordered cascade of ``(tier_name, callable)`` inner operators."""
    tiers: list[tuple[str, Callable[[Any], Any]]] = []
    if isinstance(a_low, Mapping):
        for raw_name, op in a_low.items():
            tiers.append(
                (_normalize_tier_name(str(raw_name)), _as_matvec_callable(op))
            )
        rank = {t: i for i, t in enumerate(_TIER_ORDER)}
        tiers.sort(key=lambda pair: rank.get(pair[0], 99))
    elif isinstance(a_low, Sequence) and not isinstance(a_low, (str, bytes)):
        for item in a_low:
            if not (isinstance(item, tuple) and len(item) == 2):
                raise TypeError(
                    "Sequence A_low must contain (tier_name, operator) 2-tuples"
                )
            tiers.append(
                (_normalize_tier_name(str(item[0])), _as_matvec_callable(item[1]))
            )
    elif a_low is not None:
        tiers.append(
            (_normalize_tier_name(inner_precision), _as_matvec_callable(a_low))
        )

    if not tiers:
        raise ValueError(
            "At least one low-precision inner operator A_low is required"
        )

    if allow_fp64_fallback and all(t != "fp64" for t, _ in tiers):
        tiers.append(("fp64", a_fp64))
    return tiers


def _select_inner_tol(
    *,
    tier: str,
    rel_res: float,
    target_rtol: float,
    schedule: str,
    inner_rtol: float | None,
    inner_rtol_max: float | None,
) -> float:
    """Select the inner Krylov tolerance for the current outer step."""
    tier_min = (
        float(inner_rtol)
        if inner_rtol is not None
        else _DEFAULT_TIER_MIN_TOL.get(tier, 1e-4)
    )
    tier_max = (
        float(inner_rtol_max)
        if inner_rtol_max is not None
        else max(tier_min, _DEFAULT_TIER_MAX_TOL.get(tier, 5e-2))
    )
    if schedule == "fixed":
        return tier_min
    if schedule == "eisenstat_walker":
        ew = 0.5 * (max(rel_res, 1e-300) ** 0.5)
        return max(tier_min, min(tier_max, ew))
    if schedule == "adaptive":
        # Gap-aware schedule: tight enough to drop directly toward target_rtol,
        # relaxing automatically on the final finishing step to avoid oversolving.
        gap = target_rtol / max(rel_res, 1e-300)
        return max(tier_min, min(tier_max, 0.1 * gap))
    raise ValueError(
        f"Unknown inner_tol_schedule={schedule!r}; expected 'adaptive', "
        "'eisenstat_walker', or 'fixed'"
    )


def _check_dynamic_range_safe_for_tier(
    vec: Any, tier: str
) -> tuple[bool, str | None]:
    """Quick dynamic-range / overflow safety check for host vectors."""
    if tier == "fp64" or _is_cl_array(vec):
        return True, None
    from volumential._runtime.precision import DEFAULT_PRECISION_POLICY

    dr = DEFAULT_PRECISION_POLICY.check_dynamic_range(
        np.asarray(vec), per_box=True
    )
    if tier == "fp16_mixed" and not dr.fp16_safe:
        return False, dr.reason or "fp16_dynamic_range_exceeded"
    if tier == "fp32" and not dr.fp32_safe:
        return False, dr.reason or "fp32_dynamic_range_exceeded"
    return True, None


def _run_inner_gmres(
    op_low: Callable[[Any], Any],
    rhs_fp64: Any,
    *,
    tier: str,
    outer_ops: _VectorOps,
    inner_rtol: float,
    inner_maxiter: int,
    inner_restart: int | None,
) -> tuple[Any, int, float, bool]:
    """Solve ``A_low z = rhs`` in *tier*'s working dtype with unit-norm scaling.

    Unit-norm scaling ensures ``||rhs_unit||_2 == 1.0`` before casting to
    ``FP32``/``FP16``, eliminating underflow even when the outer residual norm
    is ``1e-11``.
    """
    rhs_norm = outer_ops.norm(rhs_fp64)
    if rhs_norm == 0.0:
        return outer_ops.zeros(), 0, 0.0, True
    if not math.isfinite(rhs_norm):
        return outer_ops.zeros(), 0, float("inf"), False

    rhs_unit_64 = outer_ops.scale(rhs_fp64, 1.0 / rhs_norm)
    work_dt = _tier_work_dtype(tier, outer_ops.is_complex)
    rhs_low = outer_ops.cast_to(rhs_unit_64, work_dt)

    res_in = fgmres(
        op_low,
        rhs_low,
        rtol=inner_rtol,
        atol=0.0,
        maxiter=inner_maxiter,
        restart=inner_restart,
        dgks_eta=0.7071067811865476,
        queue=outer_ops.queue,
        dtype=work_dt,
        inner_precision_label=tier,
    )
    z_unit_64 = outer_ops.cast_to(res_in.x, outer_ops.dtype)
    z_64 = outer_ops.scale(z_unit_64, rhs_norm)
    ok = (
        math.isfinite(res_in.final_rel_residual)
        and outer_ops.is_finite(z_64)
        and (outer_ops.norm(z_64) > 0.0)
    )
    return z_64, res_in.outer_fp64_matvecs, res_in.final_rel_residual, ok


class _AdaptiveInnerPreconditioner:
    """Stateful multi-tier inner GMRES preconditioner for mixed-precision FGMRES."""

    def __init__(
        self,
        tiers: list[tuple[str, Callable[[Any], Any]]],
        outer_ops: _VectorOps,
        *,
        target_rtol: float,
        inner_tol_schedule: str,
        inner_rtol: float | None,
        inner_rtol_max: float | None,
        inner_maxiter: int,
        inner_restart: int | None,
        stagnation_ratio: float,
        stagnation_window: int,
    ) -> None:
        self.tiers = tiers
        self.outer_ops = outer_ops
        self.target_rtol = float(target_rtol)
        self.inner_tol_schedule = inner_tol_schedule
        self.inner_rtol = inner_rtol
        self.inner_rtol_max = inner_rtol_max
        self.inner_maxiter = int(inner_maxiter)
        self.inner_restart = inner_restart
        self.stagnation_ratio = float(stagnation_ratio)
        self.stagnation_window = max(1, int(stagnation_window))

        self.tier_idx = 0
        self.used_tiers: list[str] = []
        self.inner_matvecs = 0
        self.inner_matvecs_by_tier: dict[str, int] = {}
        self.inner_time_by_tier: dict[str, float] = {}
        self.escalations: list[dict[str, Any]] = []
        self._last_rel_res: float | None = None
        self._stagnant_streak = 0

    def __call__(self, v: Any) -> Any:
        """Apply the preconditioner with default outer-residual metadata."""
        return self.apply_step(v, rel_res=1.0, outer_step=0)

    def _escalate(self, reason: str, outer_step: int, rel_res: float) -> bool:
        """Advance to the next higher-precision tier if available."""
        if self.tier_idx + 1 >= len(self.tiers):
            return False
        old_tier = self.tiers[self.tier_idx][0]
        self.tier_idx += 1
        new_tier = self.tiers[self.tier_idx][0]
        self._stagnant_streak = 0
        self.escalations.append(
            {
                "outer_step": int(outer_step),
                "from_tier": old_tier,
                "to_tier": new_tier,
                "reason": reason,
                "rel_residual": float(rel_res),
            }
        )
        return True

    def apply_step(self, v: Any, *, rel_res: float, outer_step: int) -> Any:
        """Run one inner GMRES preconditioner solve with automatic escalation."""
        while True:
            tier, op_low = self.tiers[self.tier_idx]
            safe, dr_reason = _check_dynamic_range_safe_for_tier(v, tier)
            if not safe and self._escalate(
                dr_reason or "dynamic_range_exceeded", outer_step, rel_res
            ):
                continue

            if not self.used_tiers or self.used_tiers[-1] != tier:
                self.used_tiers.append(tier)

            tau = _select_inner_tol(
                tier=tier,
                rel_res=rel_res,
                target_rtol=self.target_rtol,
                schedule=self.inner_tol_schedule,
                inner_rtol=self.inner_rtol,
                inner_rtol_max=self.inner_rtol_max,
            )

            t0 = time.perf_counter()
            try:
                z, n_mv, _in_res, ok = _run_inner_gmres(
                    op_low,
                    v,
                    tier=tier,
                    outer_ops=self.outer_ops,
                    inner_rtol=tau,
                    inner_maxiter=self.inner_maxiter,
                    inner_restart=self.inner_restart,
                )
            except (FloatingPointError, OverflowError, ValueError) as exc:
                reason = f"inner_exception:{type(exc).__name__}"
                if self._escalate(reason, outer_step, rel_res):
                    continue
                raise

            dt = time.perf_counter() - t0
            self.inner_matvecs += n_mv
            self.inner_matvecs_by_tier[tier] = (
                self.inner_matvecs_by_tier.get(tier, 0) + n_mv
            )
            self.inner_time_by_tier[tier] = (
                self.inner_time_by_tier.get(tier, 0.0) + dt
            )

            if ok:
                return z

            if not self._escalate(
                "nonfinite_or_zero_inner_update", outer_step, rel_res
            ):
                # Final fallback: identity preconditioner so outer FGMRES continues.
                return self.outer_ops.copy(v)

    def notify_outer_residual(self, rel_res: float, *, outer_step: int) -> None:
        """Track outer contraction and escalate tier if low precision stagnates."""
        if self._last_rel_res is not None and self._last_rel_res > 0.0:
            ratio = rel_res / self._last_rel_res
            if ratio > self.stagnation_ratio:
                self._stagnant_streak += 1
            else:
                self._stagnant_streak = 0
            if self._stagnant_streak >= self.stagnation_window:
                self._escalate(
                    f"stagnation(ratio={ratio:.3f}>{self.stagnation_ratio:.3f})",
                    outer_step,
                    rel_res,
                )
        self._last_rel_res = rel_res

    @property
    def precision_label(self) -> str:
        """Compact label summarizing the tier cascade actually executed."""
        if not self.used_tiers:
            return self.tiers[0][0]
        return "->".join(self.used_tiers)


# ---------------------------------------------------------------------------
# 2. Mixed-Precision Iterative Refinement
# ---------------------------------------------------------------------------


def mixed_precision_iterative_refinement(
    A_fp64: Callable[[Any], Any] | Any,  # noqa: N803
    A_low: (  # noqa: N803
        Callable[[Any], Any] | Mapping[str, Any] | Sequence[tuple[str, Any]] | Any
    ),
    b: Any,
    *,
    x0: Any | None = None,
    rtol: float = 1e-12,
    atol: float = 0.0,
    max_outer_iter: int = 25,
    inner_precision: str = "fp32",
    inner_rtol: float | None = None,
    inner_rtol_max: float | None = None,
    inner_tol_schedule: Literal[
        "adaptive", "eisenstat_walker", "fixed"
    ] = "adaptive",
    inner_maxiter: int = 80,
    inner_restart: int | None = None,
    stagnation_ratio: float = 0.5,
    allow_fp64_fallback: bool = True,
    callback: Callable[[int, float], None] | None = None,
    queue: Any | None = None,
) -> MixedPrecisionSolveResult:
    """Solve :math:`A x = b` to FP64 accuracy via mixed-precision IR.

    Computes exact outer residuals :math:`r_k = b - A_{\\mathrm{fp64}} x_k` in
    ``FP64`` (or ``complex128``) while solving each unit-norm-scaled defect
    correction :math:`A_{\\mathrm{low}} \\hat{d}_k = r_k / \\|r_k\\|_2` using
    inner GMRES in ``fp32`` or ``fp16_mixed`` (or a multi-tier cascade
    ``{"fp16_mixed": A16, "fp32": A32}``).

    If an inner solve stagnates, diverges, or encounters non-finite /
    out-of-range values, the solver automatically rejects bad updates and
    escalates to the next higher-precision tier (and ultimately to outer FP64
    FGMRES if needed) without failing.

    Parameters
    ----------
    A_fp64:
        Exact outer FP64 operator ``v -> A v`` (callable or ``LinearOperator``).
    A_low:
        Fast low-precision inner operator, or a mapping/sequence of
        ``(tier_name, operator)`` pairs for a multi-tier cascade such as
        ``{"fp16_mixed": A16, "fp32": A32}``.
    b:
        Right-hand side vector (:class:`numpy.ndarray` or
        :class:`pyopencl.array.Array`).
    x0:
        Optional initial guess matching ``b``.
    rtol:
        Target outer FP64 relative residual tolerance.
    atol:
        Target outer FP64 absolute residual tolerance.
    max_outer_iter:
        Maximum outer defect-correction iterations.
    inner_precision:
        Tier label for single-operator ``A_low`` (``"fp32"`` or ``"fp16_mixed"``).
    inner_rtol:
        Optional lower bound / fixed tolerance for inner GMRES solves.
    inner_rtol_max:
        Optional upper bound for adaptive inner GMRES tolerances.
    inner_tol_schedule:
        Inner tolerance schedule: ``"adaptive"`` (gap-aware, default),
        ``"eisenstat_walker"``, or ``"fixed"``.
    inner_maxiter:
        Maximum inner GMRES iterations per outer refinement step.
    inner_restart:
        Optional restart depth for inner GMRES (``None`` = restart-free).
    stagnation_ratio:
        Outer residual reduction ratio above which the solver escalates to the
        next precision tier (default ``0.5``).
    allow_fp64_fallback:
        Whether to append ``("fp64", A_fp64)`` as a safety-net fallback tier.
    callback:
        Optional ``callback(outer_iter, rel_residual)`` hook.
    queue:
        Optional :class:`pyopencl.CommandQueue` for device-resident arrays.

    Returns
    -------
    MixedPrecisionSolveResult
        Converged FP64 solution and complete convergence/timing telemetry.
    """
    t_start = time.perf_counter()
    a64_op = _as_matvec_callable(A_fp64)
    tiers = _normalize_inner_tiers(
        A_low, a64_op, inner_precision, allow_fp64_fallback=allow_fp64_fallback
    )

    is_complex = bool(np.dtype(b.dtype).kind == "c")
    outer_dt = np.dtype(np.complex128 if is_complex else np.float64)
    ops = _VectorOps.from_array(b, queue=queue, dtype=outer_dt)
    b_vec = ops.coerce(b)
    b_norm = ops.norm(b_vec)

    if not math.isfinite(b_norm):
        raise ValueError("Right-hand side b contains non-finite values")
    if b_norm == 0.0:
        return MixedPrecisionSolveResult(
            x=ops.zeros(),
            converged=True,
            outer_fp64_matvecs=0,
            inner_low_matvecs=0,
            inner_precision=tiers[0][0],
            final_rel_residual=0.0,
            residual_history=[0.0],
            outer_time_s=0.0,
            inner_time_s=0.0,
            total_time_s=time.perf_counter() - t_start,
            iterations=0,
            true_rel_residual=0.0,
        )

    outer_matvecs = 0
    outer_time_s = 0.0
    inner_matvecs = 0
    inner_time_s = 0.0
    inner_mv_by_tier: dict[str, int] = {}
    inner_t_by_tier: dict[str, float] = {}
    used_tiers: list[str] = []
    escalations: list[dict[str, Any]] = []

    def _apply_outer64(v: Any) -> Any:
        nonlocal outer_matvecs, outer_time_s
        t0 = time.perf_counter()
        out = ops.coerce(a64_op(v))
        ops.sync()
        outer_time_s += time.perf_counter() - t0
        outer_matvecs += 1
        return out

    if x0 is None:
        x = ops.zeros()
        r = ops.copy(b_vec)
    else:
        x = ops.coerce(x0, copy=True)
        r = ops.sub(b_vec, _apply_outer64(x))

    r_norm = ops.norm(r)
    rel_res = r_norm / b_norm
    thresh = max(float(atol), float(rtol) * b_norm)
    residual_history: list[float] = [rel_res]
    converged = r_norm <= thresh

    tier_idx = 0
    outer_iters = 0

    while not converged and outer_iters < max_outer_iter:
        tier, op_low = tiers[tier_idx]

        safe, dr_reason = _check_dynamic_range_safe_for_tier(r, tier)
        if not safe and tier_idx + 1 < len(tiers):
            old_tier = tier
            tier_idx += 1
            escalations.append(
                {
                    "outer_step": outer_iters,
                    "from_tier": old_tier,
                    "to_tier": tiers[tier_idx][0],
                    "reason": dr_reason or "dynamic_range_exceeded",
                    "rel_residual": rel_res,
                }
            )
            continue

        if not used_tiers or used_tiers[-1] != tier:
            used_tiers.append(tier)

        tau = _select_inner_tol(
            tier=tier,
            rel_res=rel_res,
            target_rtol=rtol,
            schedule=inner_tol_schedule,
            inner_rtol=inner_rtol,
            inner_rtol_max=inner_rtol_max,
        )

        # If escalated all the way to fp64, finish cleanly with outer FGMRES.
        if tier == "fp64":
            t_fb0 = time.perf_counter()
            fb = fgmres(
                a64_op,
                r,
                rtol=max(1e-14, rtol / max(rel_res, 1e-300)),
                atol=thresh,
                maxiter=max(inner_maxiter, max_outer_iter - outer_iters),
                restart=inner_restart,
                queue=ops.queue,
                dtype=outer_dt,
                inner_precision_label="fp64",
            )
            fb_dt = time.perf_counter() - t_fb0
            outer_matvecs += fb.outer_fp64_matvecs
            outer_time_s += fb.outer_time_s
            inner_t_by_tier["fp64"] = inner_t_by_tier.get("fp64", 0.0) + fb_dt
            x = ops.axpy(x, 1.0, fb.x)
            r = ops.sub(b_vec, _apply_outer64(x))
            r_norm = ops.norm(r)
            rel_res = r_norm / b_norm
            outer_iters += 1
            residual_history.append(rel_res)
            if callback is not None:
                callback(outer_iters, rel_res)
            converged = r_norm <= thresh
            break

        t_in0 = time.perf_counter()
        try:
            d_k, n_mv, _in_res, ok = _run_inner_gmres(
                op_low,
                r,
                tier=tier,
                outer_ops=ops,
                inner_rtol=tau,
                inner_maxiter=inner_maxiter,
                inner_restart=inner_restart,
            )
        except (FloatingPointError, OverflowError, ValueError) as exc:
            if tier_idx + 1 < len(tiers):
                old_tier = tier
                tier_idx += 1
                escalations.append(
                    {
                        "outer_step": outer_iters,
                        "from_tier": old_tier,
                        "to_tier": tiers[tier_idx][0],
                        "reason": f"inner_exception:{type(exc).__name__}",
                        "rel_residual": rel_res,
                    }
                )
                continue
            raise

        in_dt = time.perf_counter() - t_in0
        inner_time_s += in_dt
        inner_matvecs += n_mv
        inner_mv_by_tier[tier] = inner_mv_by_tier.get(tier, 0) + n_mv
        inner_t_by_tier[tier] = inner_t_by_tier.get(tier, 0.0) + in_dt

        if not ok:
            if tier_idx + 1 < len(tiers):
                old_tier = tier
                tier_idx += 1
                escalations.append(
                    {
                        "outer_step": outer_iters,
                        "from_tier": old_tier,
                        "to_tier": tiers[tier_idx][0],
                        "reason": "nonfinite_or_zero_inner_update",
                        "rel_residual": rel_res,
                    }
                )
                continue
            break

        x_try = ops.axpy(x, 1.0, d_k)
        r_try = ops.sub(b_vec, _apply_outer64(x_try))
        r_try_norm = ops.norm(r_try)
        ratio = r_try_norm / r_norm if r_norm > 0.0 else 0.0

        if math.isfinite(r_try_norm) and r_try_norm < r_norm:
            x = x_try
            r = r_try
            r_norm = r_try_norm
            rel_res = r_norm / b_norm
            outer_iters += 1
            residual_history.append(rel_res)
            if callback is not None:
                callback(outer_iters, rel_res)
            if r_norm <= thresh:
                converged = True
                break
            if ratio > stagnation_ratio and tier_idx + 1 < len(tiers):
                old_tier = tier
                tier_idx += 1
                escalations.append(
                    {
                        "outer_step": outer_iters,
                        "from_tier": old_tier,
                        "to_tier": tiers[tier_idx][0],
                        "reason": (
                            f"stagnation(ratio={ratio:.3f}>{stagnation_ratio:.3f})"
                        ),
                        "rel_residual": rel_res,
                    }
                )
        else:
            if tier_idx + 1 < len(tiers):
                old_tier = tier
                tier_idx += 1
                escalations.append(
                    {
                        "outer_step": outer_iters,
                        "from_tier": old_tier,
                        "to_tier": tiers[tier_idx][0],
                        "reason": f"diverging_step(ratio={ratio:.3f})",
                        "rel_residual": rel_res,
                    }
                )
                continue
            outer_iters += 1
            residual_history.append(rel_res)
            break

    total_time_s = time.perf_counter() - t_start
    avg_outer = outer_time_s / outer_matvecs if outer_matvecs > 0 else 0.0
    avg_inner = inner_time_s / inner_matvecs if inner_matvecs > 0 else 0.0
    prec_label = "->".join(used_tiers) if used_tiers else tiers[0][0]

    return MixedPrecisionSolveResult(
        x=x,
        converged=converged,
        outer_fp64_matvecs=outer_matvecs,
        inner_low_matvecs=inner_matvecs,
        inner_precision=prec_label,
        final_rel_residual=rel_res,
        residual_history=residual_history,
        outer_time_s=outer_time_s,
        inner_time_s=inner_time_s,
        total_time_s=total_time_s,
        speedup_breakdown={
            "method": "iterative_refinement",
            "avg_outer_matvec_s": avg_outer,
            "avg_inner_matvec_s": avg_inner,
            "inner_matvecs_by_tier": inner_mv_by_tier,
            "inner_time_by_tier_s": inner_t_by_tier,
            "outer_fraction": (
                outer_time_s / total_time_s if total_time_s > 0 else 0.0
            ),
            "inner_fraction": (
                inner_time_s / total_time_s if total_time_s > 0 else 0.0
            ),
        },
        iterations=outer_iters,
        restarts=0,
        escalations=escalations,
        true_rel_residual=rel_res,
    )


# ---------------------------------------------------------------------------
# 3. Mixed-Precision Flexible GMRES
# ---------------------------------------------------------------------------


def mixed_precision_fgmres(
    A_fp64: Callable[[Any], Any] | Any,  # noqa: N803
    A_low: (  # noqa: N803
        Callable[[Any], Any] | Mapping[str, Any] | Sequence[tuple[str, Any]] | Any
    ),
    b: Any,
    *,
    x0: Any | None = None,
    rtol: float = 1e-12,
    atol: float = 0.0,
    max_outer_iter: int = 30,
    outer_restart: int | None = None,
    inner_precision: str = "fp32",
    inner_rtol: float | None = None,
    inner_rtol_max: float | None = None,
    inner_tol_schedule: Literal[
        "adaptive", "eisenstat_walker", "fixed"
    ] = "adaptive",
    inner_maxiter: int = 80,
    inner_restart: int | None = None,
    stagnation_ratio: float = 0.7,
    stagnation_window: int = 2,
    allow_fp64_fallback: bool = True,
    verify_true_residual: bool = False,
    callback: Callable[[int, float], None] | None = None,
    queue: Any | None = None,
) -> MixedPrecisionSolveResult:
    """Solve :math:`A x = b` to FP64 accuracy via Mixed-Precision FGMRES.

    Runs right-preconditioned Flexible GMRES (:func:`fgmres`) in ``FP64``
    (or ``complex128``) where each variable right preconditioner application
    :math:`z_j = M_j(v_j)` solves :math:`A_{\\mathrm{low}} z_j = v_j` using
    fast inner GMRES in ``fp32`` or ``fp16_mixed`` (or a seamless 2-tier
    cascade ``{"fp16_mixed": A16, "fp32": A32}``).

    Because outer FGMRES minimizes
    :math:`\\|b - A_{\\mathrm{fp64}}(x_0 + Z_k y)\\|_2`
    globally over all preconditioned search directions in exact ``FP64``
    arithmetic, it converges monotonically even on high-contrast, non-normal,
    or near-resonant problems where plain iterative refinement would stagnate,
    and it preserves all prior Krylov directions seamlessly when escalating
    from ``fp16_mixed`` to ``fp32`` or ``fp64``.

    Parameters
    ----------
    A_fp64:
        Exact outer FP64 operator ``v -> A v`` (callable or ``LinearOperator``).
    A_low:
        Fast low-precision inner operator, or a mapping/sequence of
        ``(tier_name, operator)`` pairs for a multi-tier cascade such as
        ``{"fp16_mixed": A16, "fp32": A32}``.
    b:
        Right-hand side vector (:class:`numpy.ndarray` or
        :class:`pyopencl.array.Array`).
    x0:
        Optional initial guess matching ``b``.
    rtol:
        Target outer FP64 relative residual tolerance.
    atol:
        Target outer FP64 absolute residual tolerance.
    max_outer_iter:
        Maximum outer FGMRES iterations.
    outer_restart:
        Outer FGMRES restart depth (``None`` = restart-free, default).
    inner_precision:
        Tier label for single-operator ``A_low`` (``"fp32"`` or ``"fp16_mixed"``).
    inner_rtol:
        Optional lower bound / fixed tolerance for inner GMRES solves.
    inner_rtol_max:
        Optional upper bound for adaptive inner GMRES tolerances.
    inner_tol_schedule:
        Inner tolerance schedule: ``"adaptive"`` (gap-aware, default),
        ``"eisenstat_walker"``, or ``"fixed"``.
    inner_maxiter:
        Maximum inner GMRES iterations per outer FGMRES step.
    inner_restart:
        Optional restart depth for inner GMRES (``None`` = restart-free).
    stagnation_ratio:
        Outer contraction ratio above which consecutive stagnant steps trigger
        automatic tier escalation (default ``0.7``).
    stagnation_window:
        Consecutive stagnant outer steps required before escalating tier.
    allow_fp64_fallback:
        Whether to append ``("fp64", A_fp64)`` as a safety-net fallback tier.
    verify_true_residual:
        If ``True``, recomputes :math:`b - A_{\\mathrm{fp64}} x` explicitly
        after convergence (1 extra outer matvec).
    callback:
        Optional ``callback(outer_iter, rel_residual)`` hook.
    queue:
        Optional :class:`pyopencl.CommandQueue` for device-resident arrays.

    Returns
    -------
    MixedPrecisionSolveResult
        Converged FP64 solution and complete convergence/timing telemetry.
    """
    a64_op = _as_matvec_callable(A_fp64)
    tiers = _normalize_inner_tiers(
        A_low, a64_op, inner_precision, allow_fp64_fallback=allow_fp64_fallback
    )

    is_complex = bool(np.dtype(b.dtype).kind == "c")
    outer_dt = np.dtype(np.complex128 if is_complex else np.float64)
    ops = _VectorOps.from_array(b, queue=queue, dtype=outer_dt)

    precond = _AdaptiveInnerPreconditioner(
        tiers,
        ops,
        target_rtol=rtol,
        inner_tol_schedule=inner_tol_schedule,
        inner_rtol=inner_rtol,
        inner_rtol_max=inner_rtol_max,
        inner_maxiter=inner_maxiter,
        inner_restart=inner_restart,
        stagnation_ratio=stagnation_ratio,
        stagnation_window=stagnation_window,
    )

    res = fgmres(
        a64_op,
        b,
        x0=x0,
        M=precond,
        rtol=rtol,
        atol=atol,
        maxiter=max_outer_iter,
        restart=outer_restart,
        dgks_eta=0.7071067811865476,
        callback=callback,
        queue=ops.queue,
        dtype=outer_dt,
        inner_precision_label=precond.precision_label,
        verify_true_residual=verify_true_residual,
    )
    res.inner_precision = precond.precision_label
    res.inner_low_matvecs = precond.inner_matvecs
    res.escalations = list(precond.escalations)
    res.speedup_breakdown.update(
        {
            "method": "fgmres",
            "inner_matvecs_by_tier": dict(precond.inner_matvecs_by_tier),
            "inner_time_by_tier_s": dict(precond.inner_time_by_tier),
        }
    )
    return res

