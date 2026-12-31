# SPDX-License-Identifier: MIT
"""Flexible GMRES, mixed-precision FGMRES, and iterative refinement core."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


_TIER_ALIASES = {
    "fp16": "fp16_mixed", "fp16_mixed": "fp16_mixed", "half": "fp16_mixed",
    "fp32": "fp32", "single": "fp32", "float32": "fp32",
    "fp64": "fp64", "double": "fp64", "float64": "fp64",
}
_TIER_RANK = {"fp16_mixed": 0, "fp32": 1, "fp64": 2}
_TIER_TOLS = {
    "fp16_mixed": (1.5e-2, 1.0e-1), "fp32": (1.0e-5, 1.0e-2),
    "fp64": (1.0e-11, 1.0e-3),
}


@dataclass
class MixedPrecisionSolveResult:
    """Structured result and telemetry from a Krylov or mixed-precision solve."""

    x: Any
    converged: bool
    outer_fp64_matvecs: int
    inner_low_matvecs: int
    inner_precision: str
    final_rel_residual: float
    residual_history: list[float]
    outer_time_s: float
    inner_time_s: float
    total_time_s: float
    speedup_breakdown: dict[str, Any] = field(default_factory=dict)
    iterations: int = 0
    restarts: int = 0
    escalations: list[dict[str, Any]] = field(default_factory=list)
    true_rel_residual: float | None = None
    backend: str | None = None
    vram_bytes: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a concise human-readable multi-line summary of the solve."""
        sb = self.speedup_breakdown
        rows: list[tuple[str, Any]] = [
            ("inner_precision", self.inner_precision),
            ("outer_fp64_matvecs", self.outer_fp64_matvecs),
            ("inner_low_matvecs", self.inner_low_matvecs),
            ("iterations", f"{self.iterations} (restarts={self.restarts})"),
            ("final_rel_residual", f"{self.final_rel_residual:.3e}"),
            ("timings (s)", f"total={self.total_time_s:.4f}, "
             f"outer={self.outer_time_s:.4f}, inner={self.inner_time_s:.4f}"),
        ]
        if self.true_rel_residual is not None:
            rows.append(("true_rel_residual", f"{self.true_rel_residual:.3e}"))
        if self.escalations:
            rows.append(("escalations", len(self.escalations)))
        if (sp := sb.get("estimated_speedup_vs_fp64")) is not None:
            rows.append(("est_speedup_vs_fp64", f"{sp:.2f}x"))
        ao, ai = sb.get("avg_outer_matvec_s"), sb.get("avg_inner_matvec_s")
        if ao is not None and ai is not None and ai > 0.0:
            rows.append(("matvec_cost (ms)", f"outer={ao * 1e3:.2f}, "
                         f"inner={ai * 1e3:.2f} ({ao / ai:.2f}x cheaper)"))
        if self.vram_bytes:
            mb = self.vram_bytes.get("total_bytes", 0) / 1048576.0
            rows.append(("operator_vram_mib", f"{mb:.2f}"))
        st = "CONVERGED" if self.converged else "NOT CONVERGED"
        hdr = f"MixedPrecisionSolveResult [{st}]"
        return "\n".join([hdr, *(f"  {k:<19}: {v}" for k, v in rows)])

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry dictionary (excluding ``x``)."""
        tr = self.true_rel_residual
        ints = ("outer_fp64_matvecs", "inner_low_matvecs", "iterations", "restarts")
        flts = ("final_rel_residual", "outer_time_s", "inner_time_s", "total_time_s")
        return {
            **{k: int(getattr(self, k)) for k in ints},
            **{k: float(getattr(self, k)) for k in flts},
            "converged": bool(self.converged), "backend": self.backend,
            "inner_precision": str(self.inner_precision),
            "true_rel_residual": None if tr is None else float(tr),
            "residual_history": [float(v) for v in self.residual_history],
            "escalations": list(self.escalations),
            "speedup_breakdown": dict(self.speedup_breakdown),
            "vram_bytes": dict(self.vram_bytes),
            "x_shape": [int(s) for s in getattr(self.x, "shape", ())],
            "x_dtype": str(getattr(self.x, "dtype", type(self.x).__name__)),
        }


def _is_cl_array(arr: Any) -> bool:
    return not isinstance(arr, np.ndarray) and any(
        b.__name__ == "Array" and b.__module__.startswith("pyopencl")
        for b in type(arr).__mro__
    )


def _as_matvec_callable(op: Any) -> Callable[[Any], Any]:
    if callable(op):
        return op
    if callable(mv := getattr(op, "matvec", None)):
        return mv
    raise TypeError(f"Expected callable or LinearOperator, got {type(op).__name__}")


def _normalize_tier_name(name: str) -> str:
    if (res := _TIER_ALIASES.get(name.strip().lower())) is None:
        raise ValueError(f"Unknown inner precision tier {name!r}")
    return res


def _tier_work_dtype(tier: str, is_complex: bool) -> np.dtype[Any]:
    lo = tier in ("fp16_mixed", "fp32")
    return np.dtype(
        (np.complex64 if lo else np.complex128) if is_complex
        else (np.float32 if lo else np.float64)
    )


def _match_residency(
    arr: Any, is_device: bool, queue: Any | None, dtype: np.dtype[Any],
    *, shape: tuple[int, ...] | None = None, copy: bool = False,
) -> Any:
    if is_device:
        import pyopencl.array as cla

        assert queue is not None
        if _is_cl_array(arr):
            out = arr.with_queue(queue)
            if np.dtype(out.dtype) != dtype:
                out = out.astype(dtype, queue=queue)
            elif copy:
                out = out.copy(queue=queue)
        else:
            out = cla.to_device(
                queue, np.ascontiguousarray(np.asarray(arr, dtype=dtype))
            )
    elif _is_cl_array(arr):
        q = queue if queue is not None else getattr(arr, "queue", None)
        raw = arr.get(queue=q) if q is not None else arr.get()
        out = np.array(np.asarray(raw), dtype=dtype, copy=True)
    else:
        out = np.asarray(arr, dtype=dtype)
        out = out.copy() if copy else out
    return out.reshape(shape) if shape and tuple(out.shape) != shape else out


class _VectorOps:
    """Unified host (NumPy) / device (PyOpenCL ``cla.Array``) vector algebra."""

    def __init__(
        self, is_device: bool, dtype: np.dtype[Any],
        shape: tuple[int, ...], queue: Any | None = None,
    ) -> None:
        self.is_device, self.dtype = bool(is_device), np.dtype(dtype)
        self.is_complex = self.dtype.kind == "c"
        self.shape, self.queue = tuple(int(s) for s in shape), queue
        self._cla: Any = None
        if self.is_device:
            import pyopencl.array as cla

            self._cla = cla
            if self.queue is None:
                raise ValueError("CommandQueue required for device cla.Array")

    @classmethod
    def from_array(
        cls, arr: Any, *, queue: Any | None = None,
        dtype: np.dtype[Any] | type | None = None,
    ) -> _VectorOps:
        is_dev = _is_cl_array(arr)
        ref = arr if is_dev else np.asarray(arr)
        dt = np.dtype(ref.dtype if dtype is None else dtype)
        dt = dt if np.issubdtype(dt, np.inexact) else np.dtype(np.float64)
        q = (queue or getattr(arr, "queue", None)) if is_dev else None
        return cls(is_dev, dt, tuple(ref.shape), queue=q)

    def _s(self, v: complex | float) -> Any:
        return self.dtype.type(complex(v) if self.is_complex else float(np.real(v)))

    def coerce(self, arr: Any, *, copy: bool = False) -> Any:
        return _match_residency(
            arr, self.is_device, self.queue, self.dtype, shape=self.shape, copy=copy
        )

    def zeros(self) -> Any:
        return (self._cla.zeros(self.queue, self.shape, dtype=self.dtype)
                if self.is_device else np.zeros(self.shape, dtype=self.dtype))

    def vdot(self, x: Any, y: Any) -> complex | float:
        raw = (self._cla.vdot(x, y, queue=self.queue).get(queue=self.queue).item()
               if self.is_device else np.vdot(x, y))
        return complex(raw) if self.is_complex else float(np.real(raw))

    def norm(self, x: Any) -> float:
        if not self.is_device:
            return float(np.linalg.norm(x))
        if math.isfinite(n2 := float(np.real(self.vdot(x, x)))) and n2 > 0.0:
            return math.sqrt(n2)
        if math.isnan(n2):
            return float("nan")
        mx = float(self._cla.max(abs(x), queue=self.queue).get(queue=self.queue))
        if mx == 0.0 or not math.isfinite(mx):
            return mx
        sc = self.scale(x, 1.0 / mx)
        return mx * math.sqrt(max(0.0, float(np.real(self.vdot(sc, sc)))))

    def scale(self, x: Any, alpha: complex | float) -> Any:
        return (x.mul_add(self._s(alpha), self._s(0.0), self._s(0.0),
                          queue=self.queue) if self.is_device
                else x * self._s(alpha))

    def axpy(self, y: Any, alpha: complex | float, x: Any) -> Any:
        return (y.mul_add(self._s(1.0), x, self._s(alpha), queue=self.queue)
                if self.is_device else y + self._s(alpha) * x)

    def is_finite(self, x: Any) -> bool:
        if self.is_device:
            from volumential._runtime.tensor_ops import contains_nonfinite

            return not contains_nonfinite(self.queue, x)
        return bool(np.all(np.isfinite(x.real)) and np.all(np.isfinite(x.imag))
                    if np.iscomplexobj(x) else np.all(np.isfinite(x)))

    def sync(self) -> None:
        if self.is_device and self.queue is not None:
            self.queue.finish()


class _OuterOpTimer:
    """Shared outer-operator wrapper tracking matvec count, timing, and result."""

    def __init__(self, ops: _VectorOps, op: Callable[[Any], Any]) -> None:
        self.ops, self.op, self.matvecs, self.time_s = ops, op, 0, 0.0
        self.t_start = time.perf_counter()

    def apply(self, v: Any) -> Any:
        t0 = time.perf_counter()
        out = self.ops.coerce(self.op(v))
        self.ops.sync()
        self.time_s += time.perf_counter() - t0
        self.matvecs += 1
        return out

    def residual(self, b_vec: Any, x: Any) -> tuple[Any, float]:
        r = self.ops.axpy(b_vec, -1.0, self.apply(x))
        return r, self.ops.norm(r)

    def result(
        self, x: Any, converged: bool, prec: str, rel: float, hist: list[float],
        *, inner_mv: int = 0, inner_t: float = 0.0, iters: int = 0,
        restarts: int = 0, escalations: list[dict[str, Any]] | None = None,
        true_rel: float | None = None, extra: dict[str, Any] | None = None,
        breakdown: bool = True,
    ) -> MixedPrecisionSolveResult:
        tot = time.perf_counter() - self.t_start
        bd = {
            "avg_outer_matvec_s": self.time_s / self.matvecs if self.matvecs else 0,
            "avg_inner_matvec_s": inner_t / inner_mv if inner_mv else 0.0,
            "outer_fraction": self.time_s / tot if tot > 0 else 0.0,
            "inner_fraction": inner_t / tot if tot > 0 else 0.0,
            **(extra or {}),
        } if breakdown else {}
        return MixedPrecisionSolveResult(
            x=x, converged=converged, outer_fp64_matvecs=self.matvecs,
            inner_low_matvecs=inner_mv, inner_precision=prec,
            final_rel_residual=rel, residual_history=hist, outer_time_s=self.time_s,
            inner_time_s=inner_t, total_time_s=tot, speedup_breakdown=bd,
            iterations=iters, restarts=restarts,
            escalations=[] if escalations is None else escalations,
            true_rel_residual=true_rel,
        )

    def prepare(
        self, b: Any, x0: Any | None, rtol: float, atol: float, prec: str
    ) -> tuple[Any, float, Any, Any, float, float, float, Any]:
        b_vec = self.ops.coerce(b)
        if not math.isfinite(b_norm := self.ops.norm(b_vec)):
            raise ValueError("Right-hand side b contains non-finite values")
        if b_norm == 0.0:
            x = r = self.ops.zeros()
            r_norm = rel_res = thresh = 0.0
        else:
            x = self.ops.zeros() if x0 is None else self.ops.coerce(x0, copy=True)
            r, r_norm = ((self.ops.coerce(b_vec, copy=True), b_norm)
                         if x0 is None else self.residual(b_vec, x))
            thresh, rel_res = max(float(atol), float(rtol) * b_norm), r_norm / b_norm
        early = (self.result(x, True, prec, rel_res, [rel_res], true_rel=rel_res,
                             breakdown=False) if r_norm <= thresh else None)
        return b_vec, b_norm, x, r, r_norm, rel_res, thresh, early


def _givens(
    a: complex | float, b: complex | float, is_complex: bool
) -> tuple[float, complex | float]:
    if b == 0:
        return 1.0, (0.0j if is_complex else 0.0)
    if is_complex:
        ac, bc = complex(a), complex(b)
        if (aa := abs(ac)) == 0.0:
            return 0.0, bc / abs(bc)
        r = math.hypot(aa, abs(bc))
        return aa / r, (ac.conjugate() / aa) * (bc / r)
    af, bf = float(np.real(a)), float(np.real(b))
    r = math.hypot(af, bf)
    return abs(af) / r, (1.0 if af >= 0.0 else -1.0) * (bf / r)


def _rot(
    c: float, s: complex | float, u: complex | float, v: complex | float
) -> tuple[complex | float, complex | float]:
    return c * u + s.conjugate() * v, -s * u + c * v


def _solve_tri(h_mat: np.ndarray, g: np.ndarray, k: int) -> np.ndarray:
    rm, rhs = h_mat[:k, :k], g[:k]
    if k <= 0 or not (np.all(np.isfinite(rm)) and np.all(np.isfinite(rhs))):
        return np.zeros(max(0, k), dtype=h_mat.dtype)
    diag = np.abs(np.diag(rm))
    if (dmax := float(np.max(diag))) == 0.0:
        return np.zeros(k, dtype=h_mat.dtype)
    if float(np.min(diag)) > 1e-14 * dmax:
        try:
            if np.all(np.isfinite(y := np.linalg.solve(rm, rhs))):
                return y
        except np.linalg.LinAlgError:
            pass
    return np.linalg.lstsq(rm, rhs, rcond=None)[0]


def fgmres(
    matvec: Callable[[Any], Any] | Any, b: Any, *, x0: Any | None = None,
    M: Callable[[Any], Any] | Any | None = None,  # noqa: N803
    rtol: float = 1e-10, atol: float = 0.0, maxiter: int = 200,
    restart: int | None = None, dgks_eta: float = 0.7071067811865476,
    callback: Callable[[int, float], None] | None = None,
    queue: Any | None = None, dtype: np.dtype[Any] | type | None = None,
    inner_precision_label: str | None = None, verify_true_residual: bool = False,
) -> MixedPrecisionSolveResult:
    """Solve :math:`A x = b` via right-preconditioned Flexible GMRES (Saad 1993)."""
    if min(rtol, atol, maxiter) < 0 or (restart is not None and restart < 1):
        raise ValueError("Invalid rtol, atol, maxiter, or restart")
    a_op = _as_matvec_callable(matvec)
    m_op = None if M is None else _as_matvec_callable(M)
    has_ad = m_op is not None and hasattr(M, "apply_step")
    ops = _VectorOps.from_array(b, queue=queue, dtype=dtype)
    prec = inner_precision_label or ("none" if m_op is None else "custom")
    outer = _OuterOpTimer(ops, a_op)
    b_vec, b_norm, x, r, r_norm, rel_res, thresh, early = outer.prepare(
        b, x0, rtol, atol, prec
    )
    if early is not None:
        return early

    h_dt = np.complex128 if ops.is_complex else np.float64
    history, inner_calls, inner_t = [rel_res], 0, 0.0
    total_iters, restarts, converged, nonfinite = 0, 0, False, False
    cycle_limit = maxiter if restart is None else int(restart)
    while total_iters < maxiter and not converged and not nonfinite:
        if restarts > 0:
            r, r_norm = outer.residual(b_vec, x)
            if not math.isfinite(r_norm):
                nonfinite = True
                break
            rel_res, converged = r_norm / b_norm, r_norm <= thresh
            if converged:
                break
        if (m_cyc := min(cycle_limit, maxiter - total_iters)) <= 0:
            break
        v_bas, z_bas = [ops.scale(r, 1.0 / r_norm)], []
        h_mat = np.zeros((m_cyc + 1, m_cyc), dtype=h_dt)
        cs = np.zeros(m_cyc, dtype=np.float64)
        sn, g = np.zeros(m_cyc, dtype=h_dt), np.zeros(m_cyc + 1, dtype=h_dt)
        g[0], steps_done = r_norm, 0
        for j in range(m_cyc):
            v_j = v_bas[j]
            if m_op is None:
                z_j = v_j
            else:
                t0 = time.perf_counter()
                z_j = ops.coerce(
                    M.apply_step(v_j, rel_res=rel_res, outer_step=total_iters)
                    if has_ad and M is not None else m_op(v_j)
                )
                ops.sync()
                inner_t += time.perf_counter() - t0
                inner_calls += 1
            z_bas.append(z_j)
            w = outer.apply(z_j)
            if not math.isfinite(wn0 := ops.norm(w)):
                nonfinite, rel_res = True, float("nan")
                break
            wn1 = 0.0
            for p_idx in range(2):
                for i in range(j + 1):
                    if (hij := ops.vdot(v_bas[i], w)) != 0:
                        h_mat[i, j] += hij
                        w = ops.axpy(w, -hij, v_bas[i])
                if not math.isfinite(wn1 := ops.norm(w)):
                    nonfinite, rel_res = True, float("nan")
                    break
                if p_idx == 0 and not (
                    dgks_eta > 0.0 and wn0 > 0.0 and wn1 < dgks_eta * wn0
                ):
                    break
            if nonfinite:
                break
            h_mat[j + 1, j] = wn1
            for i in range(j):
                h_mat[i, j], h_mat[i + 1, j] = _rot(
                    float(cs[i]), sn[i], h_mat[i, j], h_mat[i + 1, j]
                )
            cs[j], sn[j] = _givens(h_mat[j, j], h_mat[j + 1, j], ops.is_complex)
            h_mat[j, j], _ = _rot(float(cs[j]), sn[j], h_mat[j, j], h_mat[j + 1, j])
            h_mat[j + 1, j] = 0.0
            g[j], g[j + 1] = _rot(float(cs[j]), sn[j], g[j], g[j + 1])
            est_res = float(abs(g[j + 1]))
            rel_res, steps_done = est_res / b_norm, j + 1
            total_iters += 1
            history.append(rel_res)
            if has_ad and callable(
                notify := getattr(M, "notify_outer_residual", None)
            ):
                notify(rel_res, outer_step=total_iters)
            if callback is not None:
                callback(total_iters, rel_res)
            if est_res <= thresh or wn1 <= 1e-15 * max(1.0, wn0):
                converged = est_res <= thresh
                break
            v_bas.append(ops.scale(w, 1.0 / wn1))
        if steps_done > 0 and not nonfinite:
            y = _solve_tri(h_mat, g, steps_done)
            for i in range(steps_done):
                if y[i] != 0:
                    x = ops.axpy(x, y[i], z_bas[i])
        if converged or nonfinite or total_iters >= maxiter:
            break
        if steps_done < m_cyc:
            _, r_norm = outer.residual(b_vec, x)
            rel_res, converged = r_norm / b_norm, r_norm <= thresh
            break
        restarts += 1

    true_rel: float | None = None
    if verify_true_residual and not nonfinite:
        _, rn = outer.residual(b_vec, x)
        true_rel = rel_res = rn / b_norm
        converged = math.isfinite(true_rel) and (rn <= thresh)
    inner_mv = (
        int(M.inner_matvecs)
        if (has_ad and M is not None and hasattr(M, "inner_matvecs"))
        else inner_calls
    )
    return outer.result(
        x, converged, prec, rel_res, history, inner_mv=inner_mv, inner_t=inner_t,
        iters=total_iters, restarts=restarts, true_rel=true_rel,
    )


def _normalize_inner_tiers(
    a_low: Any, a_fp64: Callable[[Any], Any], inner_precision: str,
    *, allow_fp64_fallback: bool = True,
) -> list[tuple[str, Callable[[Any], Any]]]:
    if isinstance(a_low, Mapping):
        tiers = sorted(
            ((_normalize_tier_name(str(k)), _as_matvec_callable(v))
             for k, v in a_low.items()),
            key=lambda p: _TIER_RANK.get(p[0], 99),
        )
    elif isinstance(a_low, Sequence) and not isinstance(a_low, (str, bytes)):
        if not all(isinstance(it, tuple) and len(it) == 2 for it in a_low):
            raise TypeError("Sequence A_low must contain (tier, op) 2-tuples")
        tiers = [(_normalize_tier_name(str(t)), _as_matvec_callable(op))
                 for t, op in a_low]
    else:
        tiers = [] if a_low is None else [
            (_normalize_tier_name(inner_precision), _as_matvec_callable(a_low))
        ]
    if not tiers:
        raise ValueError("At least one low-precision inner operator is required")
    if allow_fp64_fallback and all(t != "fp64" for t, _ in tiers):
        tiers.append(("fp64", a_fp64))
    return tiers


class _AdaptiveInnerPreconditioner:
    """Stateful multi-tier inner GMRES solver shared by FGMRES and IR."""

    def __init__(
        self, tiers: list[tuple[str, Callable[[Any], Any]]], outer_ops: _VectorOps,
        *, target_rtol: float, inner_tol_schedule: str, inner_rtol: float | None,
        inner_rtol_max: float | None, inner_maxiter: int,
        inner_restart: int | None, stagnation_ratio: float, stagnation_window: int,
    ) -> None:
        self.tiers, self.outer_ops = tiers, outer_ops
        self.target_rtol, self.schedule = float(target_rtol), inner_tol_schedule
        self.inner_rtol, self.inner_rtol_max = inner_rtol, inner_rtol_max
        self.inner_maxiter, self.inner_restart = int(inner_maxiter), inner_restart
        self.stag_ratio, self.stag_window = (
            float(stagnation_ratio), max(1, int(stagnation_window))
        )
        self.tier_idx, self.inner_matvecs, self.inner_time_s = 0, 0, 0.0
        self.used_tiers: list[str] = []
        self.mv_by_tier: dict[str, int] = {}
        self.time_by_tier: dict[str, float] = {}
        self.escalations: list[dict[str, Any]] = []
        self._last_rel: float | None = None
        self._streak = 0

    def __call__(self, v: Any) -> Any:
        return self.apply_step(v, rel_res=1.0, outer_step=0)

    def _escalate(self, reason: str, step: int, rel_res: float) -> bool:
        if self.tier_idx + 1 >= len(self.tiers):
            return False
        old = self.tiers[self.tier_idx][0]
        self.tier_idx, self._streak = self.tier_idx + 1, 0
        self.escalations.append({
            "outer_step": int(step), "from_tier": old, "reason": reason,
            "to_tier": self.tiers[self.tier_idx][0], "rel_residual": float(rel_res),
        })
        return True

    def _select_tol(self, tier: str, rel_res: float) -> float:
        d_min, d_max = _TIER_TOLS.get(tier, (1e-4, 5e-2))
        t_min = d_min if self.inner_rtol is None else float(self.inner_rtol)
        t_max = (max(t_min, d_max) if self.inner_rtol_max is None
                 else float(self.inner_rtol_max))
        if self.schedule == "fixed":
            return t_min
        r = max(rel_res, 1e-300)
        if self.schedule == "eisenstat_walker":
            return max(t_min, min(t_max, 0.5 * (r ** 0.5)))
        if self.schedule == "adaptive":
            return max(t_min, min(t_max, 0.1 * self.target_rtol / r))
        raise ValueError(f"Unknown inner_tol_schedule={self.schedule!r}")

    def _range_safe(self, vec: Any, tier: str) -> tuple[bool, str | None]:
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

    def solve_inner_step(
        self, v: Any, *, rel_res: float, outer_step: int, stop_on_fp64: bool = False
    ) -> tuple[Any | None, str]:
        ops = self.outer_ops
        while True:
            tier, op_low = self.tiers[self.tier_idx]
            safe, dr_r = self._range_safe(v, tier)
            if not safe and self._escalate(
                dr_r or "dynamic_range_exceeded", outer_step, rel_res
            ):
                continue
            if not self.used_tiers or self.used_tiers[-1] != tier:
                self.used_tiers.append(tier)
            if stop_on_fp64 and tier == "fp64":
                return None, "fp64"
            t0 = time.perf_counter()
            try:
                rn = ops.norm(v)
                if rn == 0.0 or not math.isfinite(rn):
                    z, n_mv, ok = ops.zeros(), 0, rn == 0.0
                else:
                    wdt = _tier_work_dtype(tier, ops.is_complex)
                    r_lo = _match_residency(
                        ops.scale(v, 1.0 / rn), ops.is_device, ops.queue, wdt
                    )
                    ri = fgmres(
                        op_low, r_lo, rtol=self._select_tol(tier, rel_res),
                        atol=0.0, maxiter=self.inner_maxiter,
                        restart=self.inner_restart, queue=ops.queue, dtype=wdt,
                        inner_precision_label=tier,
                    )
                    z = ops.scale(_match_residency(
                        ri.x, ops.is_device, ops.queue, ops.dtype), rn)
                    n_mv = ri.outer_fp64_matvecs
                    ok = (math.isfinite(ri.final_rel_residual)
                          and ops.is_finite(z) and ops.norm(z) > 0.0)
            except (FloatingPointError, OverflowError, ValueError) as exc:
                if self._escalate(
                    f"inner_exception:{type(exc).__name__}", outer_step, rel_res
                ):
                    continue
                raise
            dt = time.perf_counter() - t0
            self.inner_time_s += dt
            self.inner_matvecs += n_mv
            self.mv_by_tier[tier] = self.mv_by_tier.get(tier, 0) + n_mv
            self.time_by_tier[tier] = self.time_by_tier.get(tier, 0.0) + dt
            if ok:
                return z, "ok"
            if not self._escalate(
                "nonfinite_or_zero_inner_update", outer_step, rel_res
            ):
                return None, "exhausted"

    def apply_step(self, v: Any, *, rel_res: float, outer_step: int) -> Any:
        z, st = self.solve_inner_step(
            v, rel_res=rel_res, outer_step=outer_step, stop_on_fp64=False
        )
        return z if st == "ok" else self.outer_ops.coerce(v, copy=True)

    def notify_outer_residual(self, rel_res: float, *, outer_step: int) -> None:
        if self._last_rel is not None and self._last_rel > 0.0:
            ratio = rel_res / self._last_rel
            self._streak = self._streak + 1 if ratio > self.stag_ratio else 0
            if self._streak >= self.stag_window:
                self._escalate(
                    f"stagnation(ratio={ratio:.3f}>{self.stag_ratio:.3f})",
                    outer_step, rel_res,
                )
        self._last_rel = rel_res

    @property
    def precision_label(self) -> str:
        return "->".join(self.used_tiers) if self.used_tiers else self.tiers[0][0]

    def telemetry(self, method: str) -> dict[str, Any]:
        return {"method": method, "inner_matvecs_by_tier": dict(self.mv_by_tier),
                "inner_time_by_tier_s": dict(self.time_by_tier)}


def _setup_mp(
    a_fp64: Any, a_low: Any, b: Any, inner_precision: str,
    allow_fp64_fallback: bool, queue: Any | None, target_rtol: float,
    inner_tol_schedule: str, inner_rtol: float | None,
    inner_rtol_max: float | None, inner_maxiter: int, inner_restart: int | None,
    stagnation_ratio: float, stagnation_window: int,
) -> tuple[
    Callable[[Any], Any], _VectorOps, np.dtype[Any], _AdaptiveInnerPreconditioner
]:
    a64 = _as_matvec_callable(a_fp64)
    tiers = _normalize_inner_tiers(
        a_low, a64, inner_precision, allow_fp64_fallback=allow_fp64_fallback
    )
    dt = np.dtype(np.complex128 if np.dtype(b.dtype).kind == "c" else np.float64)
    ops = _VectorOps.from_array(b, queue=queue, dtype=dt)
    pre = _AdaptiveInnerPreconditioner(
        tiers, ops, target_rtol=target_rtol, inner_tol_schedule=inner_tol_schedule,
        inner_rtol=inner_rtol, inner_rtol_max=inner_rtol_max,
        inner_maxiter=inner_maxiter, inner_restart=inner_restart,
        stagnation_ratio=stagnation_ratio, stagnation_window=stagnation_window,
    )
    return a64, ops, dt, pre


def mixed_precision_iterative_refinement(
    A_fp64: Callable[[Any], Any] | Any,  # noqa: N803
    A_low: Any,  # noqa: N803
    b: Any, *, x0: Any | None = None, rtol: float = 1e-12, atol: float = 0.0,
    max_outer_iter: int = 25, inner_precision: str = "fp32",
    inner_rtol: float | None = None, inner_rtol_max: float | None = None,
    inner_tol_schedule: Literal["adaptive", "eisenstat_walker", "fixed"] = (
        "adaptive"
    ),
    inner_maxiter: int = 80, inner_restart: int | None = None,
    stagnation_ratio: float = 0.5, allow_fp64_fallback: bool = True,
    callback: Callable[[int, float], None] | None = None, queue: Any | None = None,
) -> MixedPrecisionSolveResult:
    """Solve :math:`A x = b` to FP64 accuracy via mixed-precision IR."""
    a64, ops, outer_dt, precond = _setup_mp(
        A_fp64, A_low, b, inner_precision, allow_fp64_fallback, queue, rtol,
        inner_tol_schedule, inner_rtol, inner_rtol_max, inner_maxiter,
        inner_restart, stagnation_ratio, 1,
    )
    outer = _OuterOpTimer(ops, a64)
    b_vec, b_norm, x, r, r_norm, rel_res, thresh, early = outer.prepare(
        b, x0, rtol, atol, precond.precision_label
    )
    if early is not None:
        return early

    history, converged, outer_iters = [rel_res], False, 0
    while not converged and outer_iters < max_outer_iter:
        d_k, status = precond.solve_inner_step(
            r, rel_res=rel_res, outer_step=outer_iters, stop_on_fp64=True
        )
        if status == "fp64":
            t0 = time.perf_counter()
            fb = fgmres(
                a64, r, rtol=max(1e-14, rtol / max(rel_res, 1e-300)), atol=thresh,
                maxiter=max(inner_maxiter, max_outer_iter - outer_iters),
                restart=inner_restart, queue=ops.queue, dtype=outer_dt,
                inner_precision_label="fp64",
            )
            outer.matvecs += fb.outer_fp64_matvecs
            outer.time_s += fb.outer_time_s
            precond.time_by_tier["fp64"] = (
                precond.time_by_tier.get("fp64", 0.0) + time.perf_counter() - t0
            )
            d_k = fb.x
        elif status != "ok":
            break
        x_try = ops.axpy(x, 1.0, d_k)
        r_try, r_try_norm = outer.residual(b_vec, x_try)
        ratio = r_try_norm / r_norm if r_norm > 0.0 else 0.0
        if status == "fp64" or (math.isfinite(r_try_norm) and r_try_norm < r_norm):
            x, r, r_norm = x_try, r_try, r_try_norm
            rel_res, outer_iters = r_norm / b_norm, outer_iters + 1
            history.append(rel_res)
            if callback is not None:
                callback(outer_iters, rel_res)
            if (converged := r_norm <= thresh) or status == "fp64":
                break
            if ratio > stagnation_ratio:
                precond._escalate(
                    f"stagnation(ratio={ratio:.3f}>{stagnation_ratio:.3f})",
                    outer_iters, rel_res,
                )
        elif precond._escalate(
            f"diverging_step(ratio={ratio:.3f})", outer_iters, rel_res
        ):
            continue
        else:
            outer_iters += 1
            history.append(rel_res)
            break

    return outer.result(
        x, converged, precond.precision_label, rel_res, history,
        inner_mv=precond.inner_matvecs, inner_t=precond.inner_time_s,
        iters=outer_iters, escalations=list(precond.escalations),
        true_rel=rel_res, extra=precond.telemetry("iterative_refinement"),
    )


def mixed_precision_fgmres(
    A_fp64: Callable[[Any], Any] | Any,  # noqa: N803
    A_low: Any,  # noqa: N803
    b: Any, *, x0: Any | None = None, rtol: float = 1e-12, atol: float = 0.0,
    max_outer_iter: int = 30, outer_restart: int | None = None,
    inner_precision: str = "fp32", inner_rtol: float | None = None,
    inner_rtol_max: float | None = None,
    inner_tol_schedule: Literal["adaptive", "eisenstat_walker", "fixed"] = (
        "adaptive"
    ),
    inner_maxiter: int = 80, inner_restart: int | None = None,
    stagnation_ratio: float = 0.7, stagnation_window: int = 2,
    allow_fp64_fallback: bool = True, verify_true_residual: bool = False,
    callback: Callable[[int, float], None] | None = None, queue: Any | None = None,
) -> MixedPrecisionSolveResult:
    """Solve :math:`A x = b` to FP64 accuracy via Mixed-Precision FGMRES."""
    a64, ops, outer_dt, precond = _setup_mp(
        A_fp64, A_low, b, inner_precision, allow_fp64_fallback, queue, rtol,
        inner_tol_schedule, inner_rtol, inner_rtol_max, inner_maxiter,
        inner_restart, stagnation_ratio, stagnation_window,
    )
    res = fgmres(
        a64, b, x0=x0, M=precond, rtol=rtol, atol=atol, maxiter=max_outer_iter,
        restart=outer_restart, callback=callback, queue=ops.queue, dtype=outer_dt,
        inner_precision_label=precond.precision_label,
        verify_true_residual=verify_true_residual,
    )
    res.inner_precision = precond.precision_label
    res.inner_low_matvecs = precond.inner_matvecs
    res.escalations = list(precond.escalations)
    res.speedup_breakdown.update(precond.telemetry("fgmres"))
    return res
