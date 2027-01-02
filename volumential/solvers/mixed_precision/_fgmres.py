# SPDX-License-Identifier: MIT
"""Flexible GMRES, mixed-precision FGMRES, and iterative refinement core."""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import field, make_dataclass
from typing import Any, Literal

import numpy as np

from volumential._runtime.device import to_device, to_host


_ALIASES = {"fp16": "fp16_mixed", "fp16_mixed": "fp16_mixed", "half": "fp16_mixed",
            "fp32": "fp32", "single": "fp32", "float32": "fp32",
            "fp64": "fp64", "double": "fp64", "float64": "fp64"}
_RANK = {"fp16_mixed": 0, "fp32": 1, "fp64": 2}
_TOLS = {"fp16_mixed": (1.5e-2, 1e-1), "fp32": (1e-5, 1e-2), "fp64": (1e-11, 1e-3)}
_SchedKind = Literal["adaptive", "eisenstat_walker", "fixed"]

def _res_summary(self) -> str:
    """Return a concise human-readable multi-line summary of the solve."""
    sb = self.speedup_breakdown
    ao, ai = sb.get("avg_outer_matvec_s"), sb.get("avg_inner_matvec_s")
    sp = sb.get("estimated_speedup_vs_fp64")
    rows = [
        ("inner_precision", self.inner_precision),
        ("outer_fp64_matvecs", self.outer_fp64_matvecs),
        ("inner_low_matvecs", self.inner_low_matvecs),
        ("iterations", f"{self.iterations} (restarts={self.restarts})"),
        ("final_rel_residual", f"{self.final_rel_residual:.3e}"),
        ("timings (s)", f"total={self.total_time_s:.4f}, "
         f"outer={self.outer_time_s:.4f}, inner={self.inner_time_s:.4f}"),
        *((k, v) for c, k, v in (
            (self.true_rel_residual is not None, "true_rel_residual",
             f"{self.true_rel_residual or 0.0:.3e}"),
            (bool(self.escalations), "escalations", len(self.escalations)),
            (sp is not None, "est_speedup_vs_fp64", f"{sp or 0.0:.2f}x"),
            (ao is not None and ai is not None and ai > 0.0, "matvec_cost (ms)",
             f"outer={(ao or 0) * 1e3:.2f}, inner={(ai or 0) * 1e3:.2f} "
             f"({(ao or 0) / (ai or 1):.2f}x cheaper)"),
            (bool(self.vram_bytes), "operator_vram_mib",
             f"{self.vram_bytes.get('total_bytes', 0) / 1048576.0:.2f}"),
        ) if c),
    ]
    st = "CONVERGED" if self.converged else "NOT CONVERGED"
    return "\n".join([f"MixedPrecisionSolveResult [{st}]",
                      *(f"  {k:<19}: {v}" for k, v in rows)])

def _res_to_dict(self) -> dict[str, Any]:
    """Return a JSON-serializable telemetry dictionary (excluding ``x``)."""
    tr = self.true_rel_residual
    return {
        **{k: int(getattr(self, k)) for k in (
            "outer_fp64_matvecs", "inner_low_matvecs", "iterations", "restarts")},
        **{k: float(getattr(self, k)) for k in (
            "final_rel_residual", "outer_time_s", "inner_time_s", "total_time_s")},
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

MixedPrecisionSolveResult = make_dataclass(
    "MixedPrecisionSolveResult",
    ["x", "converged", "outer_fp64_matvecs", "inner_low_matvecs", "inner_precision",
     "final_rel_residual", "residual_history", "outer_time_s", "inner_time_s",
     "total_time_s", ("speedup_breakdown", dict, field(default_factory=dict)),
     ("iterations", int, 0), ("restarts", int, 0),
     ("escalations", list, field(default_factory=list)),
     ("true_rel_residual", float | None, None), ("backend", str | None, None),
     ("vram_bytes", dict, field(default_factory=dict))],
    module=__name__,
    namespace={"__doc__": "Structured result and telemetry from a Krylov solve.",
               "summary": _res_summary, "to_dict": _res_to_dict},
)

def _is_cl_array(arr: Any) -> bool:
    if isinstance(arr, np.ndarray):
        return False
    cls = getattr(sys.modules.get("pyopencl.array"), "Array", None)
    return (cls is not None and isinstance(arr, cls)) or any(
        b.__name__ == "Array" and b.__module__.startswith("pyopencl")
        for b in type(arr).__mro__
    )

def _as_mv(op: Any) -> Callable[[Any], Any]:
    if callable(op):
        return op
    if callable(mv := getattr(op, "matvec", None)):
        return mv
    raise TypeError(f"Expected callable or LinearOperator, got {type(op).__name__}")

def _normalize_tier_name(name: str) -> str:
    if (res := _ALIASES.get(name.strip().lower())) is None:
        raise ValueError(f"Unknown inner precision tier {name!r}")
    return res

def _tier_work_dtype(tier: str, is_c: bool) -> np.dtype[Any]:
    lo = tier in ("fp16_mixed", "fp32")
    return np.dtype((np.complex64 if lo else np.complex128) if is_c
                    else (np.float32 if lo else np.float64))

def _match_residency(arr, is_dev: bool, q, dt, *, shape=None, copy: bool = False):
    if is_dev:
        assert q is not None
        out = to_device(q, arr, dtype=dt)
        if copy and _is_cl_array(arr) and np.dtype(arr.dtype) == np.dtype(dt):
            out = out.copy(queue=q)
    elif _is_cl_array(arr):
        out = np.array(to_host(q or getattr(arr, "queue", None), arr),
                       dtype=dt, copy=True)
    else:
        out = np.array(arr, dtype=dt, copy=copy) if copy else np.asarray(arr, dt)
    return out.reshape(shape) if shape and tuple(out.shape) != shape else out

class _VectorOps:
    def __init__(self, is_dev: bool, dt, shape, q=None) -> None:
        self.is_device, self.dtype = bool(is_dev), np.dtype(dt)
        self.is_complex = self.dtype.kind == "c"
        self.shape, self.queue, self._cla = tuple(map(int, shape)), q, None
        if self.is_device:
            import pyopencl.array as cla

            self._cla = cla
            if self.queue is None:
                raise ValueError("CommandQueue required for device cla.Array")
    @classmethod
    def from_array(cls, arr, *, queue=None, dtype=None) -> _VectorOps:
        dev = _is_cl_array(arr)
        ref = arr if dev else np.asarray(arr)
        dt = np.dtype(ref.dtype if dtype is None else dtype)
        dt = dt if np.issubdtype(dt, np.inexact) else np.dtype(np.float64)
        return cls(dev, dt, ref.shape,
                   (queue or getattr(arr, "queue", None)) if dev else None)
    def _s(self, v):
        return self.dtype.type(complex(v) if self.is_complex else float(np.real(v)))
    def coerce(self, a, *, copy: bool = False):
        return _match_residency(a, self.is_device, self.queue, self.dtype,
                                shape=self.shape, copy=copy)
    def zeros(self):
        return (self._cla.zeros(self.queue, self.shape, dtype=self.dtype)
                if self.is_device else np.zeros(self.shape, dtype=self.dtype))
    def vdot(self, x, y):
        raw = (self._cla.vdot(x, y, queue=self.queue).get(queue=self.queue).item()
               if self.is_device else np.vdot(x, y))
        return complex(raw) if self.is_complex else float(np.real(raw))
    def norm(self, x) -> float:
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
    def scale(self, x, a):
        return (x.mul_add(self._s(a), self._s(0.0), self._s(0.0), queue=self.queue)
                if self.is_device else x * self._s(a))
    def axpy(self, y, a, x):
        return (y.mul_add(self._s(1.0), x, self._s(a), queue=self.queue)
                if self.is_device else y + self._s(a) * x)
    def is_finite(self, x) -> bool:
        if self.is_device:
            from volumential._runtime.tensor_ops import contains_nonfinite

            return not contains_nonfinite(self.queue, x)
        return bool(np.all(np.isfinite(x)))
    def sync(self) -> None:
        if self.is_device and self.queue is not None:
            self.queue.finish()

class _OuterOpTimer:
    def __init__(self, ops: _VectorOps, op: Callable[[Any], Any]) -> None:
        self.ops, self.op, self.matvecs, self.time_s = ops, op, 0, 0.0
        self.t_start = time.perf_counter()
    def apply(self, v):
        t0 = time.perf_counter()
        out = self.ops.coerce(self.op(v))
        self.ops.sync()
        self.time_s += time.perf_counter() - t0
        self.matvecs += 1
        return out
    def residual(self, b_vec, x):
        r = self.ops.axpy(b_vec, -1.0, self.apply(x))
        return r, self.ops.norm(r)
    def result(self, x, conv, prec, rel, hist, *, inner_mv=0, inner_t=0.0,
               iters=0, restarts=0, escalations=None, true_rel=None,
               extra=None, breakdown=True):
        tot = time.perf_counter() - self.t_start
        bd = {
            "avg_outer_matvec_s": self.time_s / self.matvecs if self.matvecs else 0,
            "avg_inner_matvec_s": inner_t / inner_mv if inner_mv else 0.0,
            "outer_fraction": self.time_s / tot if tot > 0 else 0.0,
            "inner_fraction": inner_t / tot if tot > 0 else 0.0, **(extra or {}),
        } if breakdown else {}
        return MixedPrecisionSolveResult(
            x, conv, self.matvecs, inner_mv, prec, rel, hist, self.time_s, inner_t,
            tot, bd, iters, restarts, [] if escalations is None else escalations,
            true_rel,
        )
    def prepare(self, b, x0, rtol, atol, prec):
        bv = self.ops.coerce(b)
        if not math.isfinite(bn := self.ops.norm(bv)):
            raise ValueError("Right-hand side b contains non-finite values")
        if bn == 0.0:
            x = r = self.ops.zeros()
            rn = rel = th = 0.0
        else:
            x = self.ops.zeros() if x0 is None else self.ops.coerce(x0, copy=True)
            r, rn = ((self.ops.coerce(bv, copy=True), bn)
                     if x0 is None else self.residual(bv, x))
            th, rel = max(float(atol), float(rtol) * bn), rn / bn
        early = (self.result(x, True, prec, rel, [rel], true_rel=rel,
                             breakdown=False) if rn <= th else None)
        return bv, bn, x, r, rn, rel, th, early

def _givens(a, b, is_c: bool):
    if b == 0:
        return 1.0, (0.0j if is_c else 0.0)
    if is_c:
        ac, bc = complex(a), complex(b)
        if (aa := abs(ac)) == 0.0:
            return 0.0, bc / abs(bc)
        r = math.hypot(aa, abs(bc))
        return aa / r, (ac.conjugate() / aa) * (bc / r)
    af, bf = float(np.real(a)), float(np.real(b))
    r = math.hypot(af, bf)
    return abs(af) / r, (1.0 if af >= 0.0 else -1.0) * (bf / r)

def _rot(c, s, u, v):
    return c * u + s.conjugate() * v, -s * u + c * v

def _solve_tri(hm, g, k: int):
    rm, rhs = hm[:k, :k], g[:k]
    if k <= 0 or not (np.all(np.isfinite(rm)) and np.all(np.isfinite(rhs))):
        return np.zeros(max(0, k), dtype=hm.dtype)
    diag = np.abs(np.diag(rm))
    if (dm := float(np.max(diag))) == 0.0:
        return np.zeros(k, dtype=hm.dtype)
    if float(np.min(diag)) > 1e-14 * dm:
        try:
            if np.all(np.isfinite(y := np.linalg.solve(rm, rhs))):
                return y
        except np.linalg.LinAlgError:
            pass
    return np.linalg.lstsq(rm, rhs, rcond=None)[0]

def _resolve_solver_precision_budget(
    precision_budget: Any | None,
    b: Any,
    *,
    rtol: float,
    dtype: np.dtype[Any] | type | None = None,
) -> tuple[np.dtype[Any] | type | None, dict[str, Any] | None]:
    """Resolve optional precision budget via ``volumential._runtime.precision``."""
    if precision_budget is None:
        return dtype, None
    from volumential._runtime.precision import (
        BoxCodePrecisionModel,
        PrecisionPolicy,
        PrecisionReport,
        resolve_precision,
    )

    is_dev = _is_cl_array(b)
    ref_dt = np.dtype(b.dtype if dtype is None else dtype)
    is_c = ref_dt.kind == "c"
    host_vals = None if is_dev else np.asarray(b)
    extra_meta: dict[str, Any] = {}
    if isinstance(precision_budget, PrecisionReport):
        rep = precision_budget
    elif isinstance(precision_budget, PrecisionPolicy):
        rep = precision_budget.select(
            rtol, precision="auto", is_complex=is_c, values=host_vals
        )
    elif isinstance(precision_budget, BoxCodePrecisionModel):
        rep = resolve_precision(
            "auto", eps=rtol, is_complex=is_c, model=precision_budget,
            values=host_vals,
        )
    elif isinstance(precision_budget, str):
        rep = resolve_precision(
            precision_budget, eps=rtol, is_complex=is_c, values=host_vals
        )
    elif hasattr(precision_budget, "target_tol") and hasattr(
        precision_budget, "input_formats"
    ):
        # Duck-typed ``loopty.verify.precision.budget.PrecisionBudget``
        eff_tol = (
            float(precision_budget.target_tol)
            if precision_budget.target_tol is not None
            else float(rtol)
        )
        fmts = getattr(precision_budget, "input_formats", None) or {}
        fmt_vals = {str(v).strip().lower() for v in fmts.values()} if isinstance(
            fmts, Mapping
        ) else set()
        req = next(iter(fmt_vals)) if len(fmt_vals) == 1 else "auto"
        if req not in ("auto", "fp64", "fp32", "fp16", "fp16_mixed", "mixed"):
            req = "auto"
        rep = resolve_precision(
            req, eps=eff_tol, is_complex=is_c, values=host_vals
        )
        extra_meta["loopty_budget"] = True
        extra_meta["target_tol"] = eff_tol
    else:
        raise TypeError(
            "precision_budget must be None, a precision tier string, "
            "PrecisionPolicy, PrecisionReport, BoxCodePrecisionModel, or "
            f"loopty PrecisionBudget; got {type(precision_budget).__name__}"
        )
    eff_dt = (
        dtype
        if dtype is not None
        else (rep.work_complex_dtype if is_c else rep.work_real_dtype)
    )
    info = {**rep.to_dict(), **extra_meta}
    return eff_dt, info


def fgmres(
    matvec: Callable[[Any], Any] | Any, b: Any, *, x0: Any | None = None,
    M: Callable[[Any], Any] | Any | None = None,  # noqa: N803
    rtol: float = 1e-10, atol: float = 0.0, maxiter: int = 200,
    restart: int | None = None, dgks_eta: float = 0.7071067811865476,
    callback: Callable[[int, float], None] | None = None, queue: Any | None = None,
    dtype: np.dtype[Any] | type | None = None,
    precision_budget: Any | None = None,
    inner_precision_label: str | None = None, verify_true_residual: bool = False,
) -> Any:
    """Solve :math:`A x = b` via right-preconditioned Flexible GMRES (Saad 1993)."""
    if min(rtol, atol, maxiter) < 0 or (restart is not None and restart < 1):
        raise ValueError("Invalid rtol, atol, maxiter, or restart")
    eff_dt, pb_info = _resolve_solver_precision_budget(
        precision_budget, b, rtol=rtol, dtype=dtype
    )
    a_op, m_op = _as_mv(matvec), None if M is None else _as_mv(M)
    has_ad = m_op is not None and hasattr(M, "apply_step")
    ops = _VectorOps.from_array(b, queue=queue, dtype=eff_dt)
    prec = inner_precision_label or (
        pb_info["tier"] if pb_info is not None
        else ("none" if m_op is None else "custom")
    )
    outer = _OuterOpTimer(ops, a_op)
    bv, bn, x, r, rn, rel, th, early = outer.prepare(b, x0, rtol, atol, prec)
    if early is not None:
        if pb_info is not None:
            early.speedup_breakdown["precision_budget"] = pb_info
        return early
    h_dt = np.complex128 if ops.is_complex else np.float64
    hist, in_c, in_t, iters, rest, conv, nf = [rel], 0, 0.0, 0, 0, False, False
    clim = maxiter if restart is None else int(restart)
    while iters < maxiter and not conv and not nf:
        if rest > 0:
            r, rn = outer.residual(bv, x)
            if not math.isfinite(rn):
                nf = True
                break
            rel, conv = rn / bn, rn <= th
            if conv:
                break
        if (mc := min(clim, maxiter - iters)) <= 0:
            break
        vb, zb, hm = [ops.scale(r, 1.0 / rn)], [], np.zeros((mc + 1, mc), h_dt)
        cs, sn, g = np.zeros(mc), np.zeros(mc, h_dt), np.zeros(mc + 1, h_dt)
        g[0], done = rn, 0
        for j in range(mc):
            vj = vb[j]
            if m_op is None:
                zj = vj
            else:
                t0 = time.perf_counter()
                zj = ops.coerce(M.apply_step(vj, rel_res=rel, outer_step=iters)
                                if has_ad and M is not None else m_op(vj))
                ops.sync()
                in_t, in_c = in_t + time.perf_counter() - t0, in_c + 1
            zb.append(zj)
            w = outer.apply(zj)
            if not math.isfinite(wn0 := ops.norm(w)):
                nf, rel = True, float("nan")
                break
            wn1 = 0.0
            for p in range(2):
                for i in range(j + 1):
                    if (hij := ops.vdot(vb[i], w)) != 0:
                        hm[i, j] += hij
                        w = ops.axpy(w, -hij, vb[i])
                if not math.isfinite(wn1 := ops.norm(w)):
                    nf, rel = True, float("nan")
                    break
                if p == 0 and not (dgks_eta > 0 and wn0 > 0
                                   and wn1 < dgks_eta * wn0):
                    break
            if nf:
                break
            hm[j + 1, j] = wn1
            for i in range(j):
                hm[i, j], hm[i + 1, j] = _rot(
                    float(cs[i]), sn[i], hm[i, j], hm[i + 1, j]
                )
            cs[j], sn[j] = _givens(hm[j, j], hm[j + 1, j], ops.is_complex)
            hm[j, j], hm[j + 1, j] = _rot(
                float(cs[j]), sn[j], hm[j, j], hm[j + 1, j]
            )[0], 0.0
            g[j], g[j + 1] = _rot(float(cs[j]), sn[j], g[j], g[j + 1])
            est = float(abs(g[j + 1]))
            rel, done, iters = est / bn, j + 1, iters + 1
            hist.append(rel)
            if has_ad and callable(fn := getattr(M, "notify_outer_residual", None)):
                fn(rel, outer_step=iters)
            if callback is not None:
                callback(iters, rel)
            if est <= th or wn1 <= 1e-15 * max(1.0, wn0):
                conv = est <= th
                break
            vb.append(ops.scale(w, 1.0 / wn1))
        if done > 0 and not nf:
            for i, yi in enumerate(_solve_tri(hm, g, done)):
                if yi != 0:
                    x = ops.axpy(x, yi, zb[i])
        if conv or nf or iters >= maxiter:
            break
        if done < mc:
            _, rn = outer.residual(bv, x)
            rel, conv = rn / bn, rn <= th
            break
        rest += 1
    tr = None
    if verify_true_residual and not nf:
        _, rn = outer.residual(bv, x)
        tr = rel = rn / bn
        conv = math.isfinite(tr) and (rn <= th)
    in_mv = (int(M.inner_matvecs)
             if (has_ad and M is not None and hasattr(M, "inner_matvecs")) else in_c)
    extra_pb = {"precision_budget": pb_info} if pb_info is not None else None
    return outer.result(x, conv, prec, rel, hist, inner_mv=in_mv, inner_t=in_t,
                        iters=iters, restarts=rest, true_rel=tr, extra=extra_pb)

def _norm_tiers(a_low, a64, prec: str, fb: bool):
    if isinstance(a_low, Mapping):
        ts = sorted(((_normalize_tier_name(str(k)), _as_mv(v))
                     for k, v in a_low.items()), key=lambda p: _RANK.get(p[0], 99))
    elif isinstance(a_low, Sequence) and not isinstance(a_low, (str, bytes)):
        if not all(isinstance(it, tuple) and len(it) == 2 for it in a_low):
            raise TypeError("Sequence A_low must contain (tier, op) 2-tuples")
        ts = [(_normalize_tier_name(str(t)), _as_mv(op)) for t, op in a_low]
    else:
        ts = ([] if a_low is None
              else [(_normalize_tier_name(prec), _as_mv(a_low))])
    if not ts:
        raise ValueError("At least one low-precision inner operator is required")
    if fb and all(t != "fp64" for t, _ in ts):
        ts.append(("fp64", a64))
    return ts

class _AdaptivePrecond:
    def __init__(self, tiers, ops, *, target_rtol, schedule, irtol, imax_r,
                 imax_it, irest, s_ratio, s_win) -> None:
        self.tiers, self.ops, self.target_rtol = tiers, ops, float(target_rtol)
        self.schedule, self.irtol, self.imax_r = schedule, irtol, imax_r
        self.imax_it, self.irest = int(imax_it), irest
        self.s_ratio, self.s_win = float(s_ratio), max(1, int(s_win))
        self.tidx, self.inner_matvecs, self.inner_time_s = 0, 0, 0.0
        self.used: list[str] = []
        self.mv_by: dict[str, int] = {}
        self.t_by: dict[str, float] = {}
        self.escalations: list[dict[str, Any]] = []
        self._last_rel: float | None = None
        self._streak = 0
    def __call__(self, v):
        return self.apply_step(v, rel_res=1.0, outer_step=0)
    def _escalate(self, reason: str, step: int, rel: float) -> bool:
        if self.tidx + 1 >= len(self.tiers):
            return False
        old = self.tiers[self.tidx][0]
        self.tidx, self._streak = self.tidx + 1, 0
        self.escalations.append({
            "outer_step": int(step), "from_tier": old, "reason": reason,
            "to_tier": self.tiers[self.tidx][0], "rel_residual": float(rel),
        })
        return True
    def _tol(self, tier: str, rel: float) -> float:
        d0, d1 = _TOLS.get(tier, (1e-4, 5e-2))
        t0 = d0 if self.irtol is None else float(self.irtol)
        t1 = max(t0, d1) if self.imax_r is None else float(self.imax_r)
        if self.schedule == "fixed":
            return t0
        r = max(rel, 1e-300)
        if self.schedule == "eisenstat_walker":
            return max(t0, min(t1, 0.5 * (r ** 0.5)))
        if self.schedule == "adaptive":
            return max(t0, min(t1, 0.1 * self.target_rtol / r))
        raise ValueError(f"Unknown inner_tol_schedule={self.schedule!r}")
    def _range_safe(self, vec, tier: str):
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
    def solve_step(self, v, *, rel_res: float, outer_step: int, stop_fp64: bool):
        ops = self.ops
        while True:
            tier, op_lo = self.tiers[self.tidx]
            safe, dr_r = self._range_safe(v, tier)
            if not safe and self._escalate(
                dr_r or "dynamic_range_exceeded", outer_step, rel_res
            ):
                continue
            if not self.used or self.used[-1] != tier:
                self.used.append(tier)
            if stop_fp64 and tier == "fp64":
                return None, "fp64"
            t0 = time.perf_counter()
            try:
                rn = ops.norm(v)
                if rn == 0.0 or not math.isfinite(rn):
                    z, nmv, ok = ops.zeros(), 0, rn == 0.0
                else:
                    wdt = _tier_work_dtype(tier, ops.is_complex)
                    rlo = _match_residency(
                        ops.scale(v, 1.0 / rn), ops.is_device, ops.queue, wdt
                    )
                    ri = fgmres(
                        op_lo, rlo, rtol=self._tol(tier, rel_res), atol=0.0,
                        maxiter=self.imax_it, restart=self.irest, queue=ops.queue,
                        dtype=wdt, inner_precision_label=tier,
                    )
                    z = ops.scale(_match_residency(
                        ri.x, ops.is_device, ops.queue, ops.dtype), rn)
                    nmv = ri.outer_fp64_matvecs
                    ok = (math.isfinite(ri.final_rel_residual)
                          and ops.is_finite(z) and ops.norm(z) > 0.0)
            except (FloatingPointError, OverflowError, ValueError) as exc:
                if self._escalate(f"inner_exception:{type(exc).__name__}",
                                  outer_step, rel_res):
                    continue
                raise
            dt = time.perf_counter() - t0
            self.inner_time_s += dt
            self.inner_matvecs += nmv
            self.mv_by[tier] = self.mv_by.get(tier, 0) + nmv
            self.t_by[tier] = self.t_by.get(tier, 0.0) + dt
            if ok:
                return z, "ok"
            if not self._escalate("nonfinite_or_zero_inner_update",
                                  outer_step, rel_res):
                return None, "exhausted"
    def apply_step(self, v, *, rel_res: float, outer_step: int):
        z, st = self.solve_step(
            v, rel_res=rel_res, outer_step=outer_step, stop_fp64=False
        )
        return z if st == "ok" else self.ops.coerce(v, copy=True)
    def notify_outer_residual(self, rel_res: float, *, outer_step: int) -> None:
        if self._last_rel is not None and self._last_rel > 0.0:
            ratio = rel_res / self._last_rel
            self._streak = self._streak + 1 if ratio > self.s_ratio else 0
            if self._streak >= self.s_win:
                self._escalate(f"stagnation(ratio={ratio:.3f}>{self.s_ratio:.3f})",
                               outer_step, rel_res)
        self._last_rel = rel_res
    label = property(lambda s: "->".join(s.used) if s.used else s.tiers[0][0])
    def telemetry(self, method: str) -> dict[str, Any]:
        return {"method": method, "inner_matvecs_by_tier": dict(self.mv_by),
                "inner_time_by_tier_s": dict(self.t_by)}

def _setup_mp(a64_in, a_lo, b, prec, fb, q, rtol, sched, irt, imr, imi, irs, sr, sw):
    a64 = _as_mv(a64_in)
    tiers = _norm_tiers(a_lo, a64, prec, fb)
    dt = np.dtype(np.complex128 if np.dtype(b.dtype).kind == "c" else np.float64)
    ops = _VectorOps.from_array(b, queue=q, dtype=dt)
    pre = _AdaptivePrecond(tiers, ops, target_rtol=rtol, schedule=sched, irtol=irt,
                           imax_r=imr, imax_it=imi, irest=irs, s_ratio=sr, s_win=sw)
    return a64, ops, dt, pre

def mixed_precision_iterative_refinement(
    A_fp64: Callable[[Any], Any] | Any, A_low: Any, b: Any, *,  # noqa: N803
    x0: Any | None = None, rtol: float = 1e-12, atol: float = 0.0,
    max_outer_iter: int = 25, inner_precision: str = "fp32",
    inner_rtol: float | None = None, inner_rtol_max: float | None = None,
    inner_tol_schedule: _SchedKind = "adaptive",
    inner_maxiter: int = 80, inner_restart: int | None = None,
    stagnation_ratio: float = 0.5, allow_fp64_fallback: bool = True,
    callback: Callable[[int, float], None] | None = None, queue: Any | None = None,
) -> Any:
    """Solve :math:`A x = b` to FP64 accuracy via mixed-precision IR."""
    a64, ops, odt, pre = _setup_mp(
        A_fp64, A_low, b, inner_precision, allow_fp64_fallback, queue, rtol,
        inner_tol_schedule, inner_rtol, inner_rtol_max, inner_maxiter,
        inner_restart, stagnation_ratio, 1,
    )
    outer = _OuterOpTimer(ops, a64)
    bv, bn, x, r, rn, rel, th, early = outer.prepare(b, x0, rtol, atol, pre.label)
    if early is not None:
        return early
    hist, conv, oit = [rel], False, 0
    while not conv and oit < max_outer_iter:
        dk, st = pre.solve_step(r, rel_res=rel, outer_step=oit, stop_fp64=True)
        if st == "fp64":
            t0 = time.perf_counter()
            fb = fgmres(
                a64, r, rtol=max(1e-14, rtol / max(rel, 1e-300)), atol=th,
                maxiter=max(inner_maxiter, max_outer_iter - oit),
                restart=inner_restart, queue=ops.queue, dtype=odt,
                inner_precision_label="fp64",
            )
            outer.matvecs += fb.outer_fp64_matvecs
            outer.time_s += fb.outer_time_s
            pre.t_by["fp64"] = pre.t_by.get("fp64", 0.0) + time.perf_counter() - t0
            dk = fb.x
        elif st != "ok":
            break
        xt = ops.axpy(x, 1.0, dk)
        rt, rtn = outer.residual(bv, xt)
        ratio = rtn / rn if rn > 0.0 else 0.0
        if st == "fp64" or (math.isfinite(rtn) and rtn < rn):
            x, r, rn, rel, oit = xt, rt, rtn, rtn / bn, oit + 1
            hist.append(rel)
            if callback is not None:
                callback(oit, rel)
            if (conv := rn <= th) or st == "fp64":
                break
            if ratio > stagnation_ratio:
                pre._escalate(
                    f"stagnation(ratio={ratio:.3f}>{stagnation_ratio:.3f})", oit, rel
                )
        elif pre._escalate(f"diverging_step(ratio={ratio:.3f})", oit, rel):
            continue
        else:
            oit += 1
            hist.append(rel)
            break
    return outer.result(
        x, conv, pre.label, rel, hist, inner_mv=pre.inner_matvecs,
        inner_t=pre.inner_time_s, iters=oit, escalations=list(pre.escalations),
        true_rel=rel, extra=pre.telemetry("iterative_refinement"),
    )

def mixed_precision_fgmres(
    A_fp64: Callable[[Any], Any] | Any, A_low: Any, b: Any, *,  # noqa: N803
    x0: Any | None = None, rtol: float = 1e-12, atol: float = 0.0,
    max_outer_iter: int = 30, outer_restart: int | None = None,
    inner_precision: str = "fp32", inner_rtol: float | None = None,
    inner_rtol_max: float | None = None,
    inner_tol_schedule: _SchedKind = "adaptive",
    inner_maxiter: int = 80, inner_restart: int | None = None,
    stagnation_ratio: float = 0.7, stagnation_window: int = 2,
    allow_fp64_fallback: bool = True, verify_true_residual: bool = False,
    callback: Callable[[int, float], None] | None = None, queue: Any | None = None,
) -> Any:
    """Solve :math:`A x = b` to FP64 accuracy via Mixed-Precision FGMRES."""
    a64, ops, odt, pre = _setup_mp(
        A_fp64, A_low, b, inner_precision, allow_fp64_fallback, queue, rtol,
        inner_tol_schedule, inner_rtol, inner_rtol_max, inner_maxiter,
        inner_restart, stagnation_ratio, stagnation_window,
    )
    res = fgmres(
        a64, b, x0=x0, M=pre, rtol=rtol, atol=atol, maxiter=max_outer_iter,
        restart=outer_restart, callback=callback, queue=ops.queue, dtype=odt,
        inner_precision_label=pre.label, verify_true_residual=verify_true_residual,
    )
    res.inner_precision, res.inner_low_matvecs = pre.label, pre.inner_matvecs
    res.escalations = list(pre.escalations)
    res.speedup_breakdown.update(pre.telemetry("fgmres"))
    return res
