# SPDX-License-Identifier: MIT
"""Right-preconditioned Flexible GMRES, vector algebra, and solve result."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Public result container
# ---------------------------------------------------------------------------


@dataclass
class MixedPrecisionSolveResult:
    """Structured result and telemetry from a Krylov or mixed-precision solve.

    Stores the solution vector, convergence status, outer ``FP64`` and inner
    low-precision operator-application counts, wall-clock timings, escalation
    events, and optional VRAM/speedup breakdowns.
    """

    #: Computed solution vector (same container type and shape as ``b``).
    x: Any
    #: Whether the relative or absolute residual criterion was satisfied.
    converged: bool
    #: Number of outer ``FP64`` / ``complex128`` operator applications.
    outer_fp64_matvecs: int
    #: Total inner low-precision operator applications across all inner solves.
    inner_low_matvecs: int
    #: Summary of inner precision tier(s) used (e.g. ``"fp32"``, ``"fp16_mixed"``).
    inner_precision: str
    #: Final relative residual norm :math:`\|b - A x\|_2 / \|b\|_2`.
    final_rel_residual: float
    #: Relative residual norms after each outer iteration (index 0 is initial).
    residual_history: list[float]
    #: Wall-clock seconds spent applying the outer FP64 operator.
    outer_time_s: float
    #: Wall-clock seconds spent inside inner preconditioner / defect solves.
    inner_time_s: float
    #: Total wall-clock seconds for the complete solve.
    total_time_s: float
    #: Dictionary of timing, matvec, per-tier, and estimated-speedup telemetry.
    speedup_breakdown: dict[str, Any] = field(default_factory=dict)
    #: Number of outer iterations completed.
    iterations: int = 0
    #: Number of outer GMRES/FGMRES restart cycles beyond the first.
    restarts: int = 0
    #: Automatic precision-escalation events triggered by stagnation or overflow.
    escalations: list[dict[str, Any]] = field(default_factory=list)
    #: Explicitly recomputed :math:`\|b - A x\|_2 / \|b\|_2`, or ``None``.
    true_rel_residual: float | None = None
    #: Optional backend label set by :func:`solve_volume_ie_mixed_precision`.
    backend: str | None = None
    #: Optional device memory breakdown (bytes) of paired outer/inner operators.
    vram_bytes: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a concise human-readable multi-line summary of the solve."""
        status = "CONVERGED" if self.converged else "NOT CONVERGED"
        lines = [
            f"MixedPrecisionSolveResult [{status}]",
            f"  inner_precision    : {self.inner_precision}",
            f"  outer_fp64_matvecs : {self.outer_fp64_matvecs}",
            f"  inner_low_matvecs  : {self.inner_low_matvecs}",
            f"  iterations         : {self.iterations} (restarts={self.restarts})",
            f"  final_rel_residual : {self.final_rel_residual:.3e}",
            (
                f"  timings (s)        : total={self.total_time_s:.4f}, "
                f"outer={self.outer_time_s:.4f}, inner={self.inner_time_s:.4f}"
            ),
        ]
        if self.true_rel_residual is not None:
            lines.append(f"  true_rel_residual  : {self.true_rel_residual:.3e}")
        if self.escalations:
            lines.append(f"  escalations        : {len(self.escalations)}")
        if self.speedup_breakdown:
            est_sp = self.speedup_breakdown.get("estimated_speedup_vs_fp64")
            if est_sp is not None:
                lines.append(f"  est_speedup_vs_fp64: {est_sp:.2f}x")
            avg_o = self.speedup_breakdown.get("avg_outer_matvec_s")
            avg_i = self.speedup_breakdown.get("avg_inner_matvec_s")
            if avg_o is not None and avg_i is not None and avg_i > 0.0:
                lines.append(
                    f"  matvec_cost (ms)   : outer={avg_o * 1e3:.2f}, "
                    f"inner={avg_i * 1e3:.2f} ({avg_o / avg_i:.2f}x cheaper)"
                )
        if self.vram_bytes:
            total_mb = self.vram_bytes.get("total_bytes", 0) / (1024.0 * 1024.0)
            lines.append(f"  operator_vram_mib  : {total_mb:.2f}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry dictionary (excluding ``x``)."""
        shape = tuple(int(s) for s in getattr(self.x, "shape", ()))
        dtype_str = str(getattr(self.x, "dtype", type(self.x).__name__))
        return {
            "converged": bool(self.converged),
            "outer_fp64_matvecs": int(self.outer_fp64_matvecs),
            "inner_low_matvecs": int(self.inner_low_matvecs),
            "inner_precision": str(self.inner_precision),
            "final_rel_residual": float(self.final_rel_residual),
            "true_rel_residual": (
                None
                if self.true_rel_residual is None
                else float(self.true_rel_residual)
            ),
            "residual_history": [float(v) for v in self.residual_history],
            "outer_time_s": float(self.outer_time_s),
            "inner_time_s": float(self.inner_time_s),
            "total_time_s": float(self.total_time_s),
            "iterations": int(self.iterations),
            "restarts": int(self.restarts),
            "escalations": list(self.escalations),
            "speedup_breakdown": dict(self.speedup_breakdown),
            "backend": self.backend,
            "vram_bytes": dict(self.vram_bytes),
            "x_shape": list(shape),
            "x_dtype": dtype_str,
        }


# ---------------------------------------------------------------------------
# Vector-space backend abstraction (NumPy host AND PyOpenCL device)
# ---------------------------------------------------------------------------


def _is_cl_array(arr: Any) -> bool:
    """Return ``True`` if *arr* is a :class:`pyopencl.array.Array`."""
    if isinstance(arr, np.ndarray):
        return False
    cls = type(arr)
    return cls.__name__ == "Array" and cls.__module__.startswith("pyopencl")


def _as_matvec_callable(op: Any) -> Callable[[Any], Any]:
    """Normalize a callable or ``LinearOperator``-like object into a matvec."""
    if callable(op):
        return op
    mv = getattr(op, "matvec", None)
    if callable(mv):
        return mv
    raise TypeError(
        "Expected a callable or LinearOperator with .matvec, "
        f"got {type(op).__name__}"
    )


class _VectorOps:
    """Unified host (NumPy) / device (PyOpenCL ``cla.Array``) vector algebra."""

    def __init__(
        self,
        is_device: bool,
        dtype: np.dtype[Any],
        shape: tuple[int, ...],
        queue: Any | None = None,
    ) -> None:
        self.is_device = bool(is_device)
        self.dtype = np.dtype(dtype)
        self.is_complex = bool(self.dtype.kind == "c")
        self.shape = tuple(int(s) for s in shape)
        self.queue = queue
        self._cla: Any = None
        if self.is_device:
            import pyopencl.array as cla

            self._cla = cla
            if self.queue is None:
                raise ValueError(
                    "A PyOpenCL CommandQueue is required for "
                    "device-resident cla.Array vectors"
                )

    @classmethod
    def from_array(
        cls,
        arr: Any,
        *,
        queue: Any | None = None,
        dtype: np.dtype[Any] | type | None = None,
    ) -> _VectorOps:
        """Create vector ops matching *arr*'s residency, shape, and dtype."""
        if _is_cl_array(arr):
            q = queue if queue is not None else getattr(arr, "queue", None)
            dt = np.dtype(arr.dtype if dtype is None else dtype)
            if not np.issubdtype(dt, np.inexact):
                dt = np.dtype(np.float64)
            return cls(True, dt, tuple(arr.shape), queue=q)
        np_arr = np.asarray(arr)
        dt = np.dtype(np_arr.dtype if dtype is None else dtype)
        if not np.issubdtype(dt, np.inexact):
            dt = np.dtype(np.float64)
        return cls(False, dt, tuple(np_arr.shape), queue=None)

    def _scalar(self, val: complex | float) -> Any:
        if self.is_complex:
            return self.dtype.type(complex(val))
        return self.dtype.type(float(np.real(val)))

    def coerce(self, arr: Any, *, copy: bool = False) -> Any:
        """Coerce *arr* to this vector space's residency, shape, and dtype."""
        if self.is_device:
            if _is_cl_array(arr):
                out = arr.with_queue(self.queue)
                if np.dtype(out.dtype) != self.dtype:
                    out = out.astype(self.dtype, queue=self.queue)
                elif copy:
                    out = out.copy(queue=self.queue)
                if tuple(out.shape) != self.shape:
                    out = out.reshape(self.shape)
                return out
            host = np.ascontiguousarray(np.asarray(arr, dtype=self.dtype)).reshape(
                self.shape
            )
            return self._cla.to_device(self.queue, host)
        if _is_cl_array(arr):
            q = getattr(arr, "queue", None)
            host = np.asarray(arr.get(queue=q) if q is not None else arr.get())
            return np.array(host, dtype=self.dtype, copy=True).reshape(self.shape)
        out_np = np.asarray(arr, dtype=self.dtype).reshape(self.shape)
        return out_np.copy() if copy else out_np

    def zeros(self) -> Any:
        """Allocate a zero vector in this vector space."""
        if self.is_device:
            return self._cla.zeros(self.queue, self.shape, dtype=self.dtype)
        return np.zeros(self.shape, dtype=self.dtype)

    def copy(self, v: Any) -> Any:
        """Return an independent copy of *v*."""
        if self.is_device:
            return v.copy(queue=self.queue)
        return np.array(v, dtype=self.dtype, copy=True)

    def cast_to(self, v: Any, target_dtype: np.dtype[Any]) -> Any:
        """Cast *v* to *target_dtype* while preserving residency."""
        dt = np.dtype(target_dtype)
        if self.is_device:
            v_q = v.with_queue(self.queue)
            if np.dtype(v_q.dtype) == dt:
                return v_q
            return v_q.astype(dt, queue=self.queue)
        return np.asarray(v, dtype=dt)

    def vdot(self, x: Any, y: Any) -> complex | float:
        """Compute Hermitian inner product :math:`\\langle x, y \\rangle = x^* y`."""
        if self.is_device:
            raw = self._cla.vdot(x, y, queue=self.queue).get(queue=self.queue).item()
            return complex(raw) if self.is_complex else float(raw)
        raw = np.vdot(x, y)
        return complex(raw) if self.is_complex else float(np.real(raw))

    def norm(self, x: Any) -> float:
        """Compute Euclidean 2-norm :math:`\\|x\\|_2`."""
        if self.is_device:
            nrm2 = float(
                np.real(
                    self._cla.vdot(x, x, queue=self.queue)
                    .get(queue=self.queue)
                    .item()
                )
            )
            if math.isfinite(nrm2) and nrm2 > 0.0:
                return math.sqrt(nrm2)
            if math.isnan(nrm2):
                return float("nan")
            max_a = float(
                self._cla.max(abs(x), queue=self.queue)
                .get(queue=self.queue)
                .item()
            )
            if max_a == 0.0 or not math.isfinite(max_a):
                return max_a
            scaled = self.scale(x, 1.0 / max_a)
            s2 = float(
                np.real(
                    self._cla.vdot(scaled, scaled, queue=self.queue)
                    .get(queue=self.queue)
                    .item()
                )
            )
            return max_a * math.sqrt(max(0.0, s2))
        return float(np.linalg.norm(x))

    def scale(self, x: Any, alpha: complex | float) -> Any:
        """Return ``alpha * x``."""
        a = self._scalar(alpha)
        if self.is_device:
            zero = self._scalar(0.0)
            return x.mul_add(a, zero, zero, queue=self.queue)
        return x * a

    def axpy(self, y: Any, alpha: complex | float, x: Any) -> Any:
        """Return ``y + alpha * x``."""
        a = self._scalar(alpha)
        if self.is_device:
            one = self._scalar(1.0)
            return y.mul_add(one, x, a, queue=self.queue)
        return y + a * x

    def sub(self, x: Any, y: Any) -> Any:
        """Return ``x - y``."""
        return self.axpy(x, -1.0, y)

    def is_finite(self, x: Any) -> bool:
        """Return ``True`` if every element of *x* is finite (no NaN/Inf)."""
        if self.is_device:
            from volumential._runtime.tensor_ops import contains_nonfinite

            assert self.queue is not None
            return not contains_nonfinite(self.queue, x)
        if np.iscomplexobj(x):
            return bool(
                np.all(np.isfinite(np.real(x))) and np.all(np.isfinite(np.imag(x)))
            )
        return bool(np.all(np.isfinite(x)))

    def sync(self) -> None:
        """Synchronize the device queue for accurate wall-clock timing."""
        if self.is_device and self.queue is not None:
            self.queue.finish()


# ---------------------------------------------------------------------------
# Complex-safe Givens rotations & upper-triangular solve
# ---------------------------------------------------------------------------


def _compute_givens(
    a: complex | float, b: complex | float, is_complex: bool
) -> tuple[float, complex | float]:
    """Compute unitary Givens rotation ``(c, s)`` eliminating ``b`` against ``a``.

    Satisfies ``c >= 0``, ``c**2 + |s|**2 == 1``, and::

        [  c      conj(s) ] [ a ]   [ r ]
        [ -s         c    ] [ b ] = [ 0 ]
    """
    if b == 0:
        return 1.0, (0.0j if is_complex else 0.0)
    if a == 0:
        if is_complex:
            b_c = complex(b)
            abs_b = abs(b_c)
            return 0.0, b_c / abs_b
        return 0.0, (1.0 if float(np.real(b)) >= 0.0 else -1.0)

    if is_complex:
        a_c = complex(a)
        b_c = complex(b)
        abs_a = abs(a_c)
        abs_b = abs(b_c)
        r = math.hypot(abs_a, abs_b)
        c = abs_a / r
        s = (a_c.conjugate() / abs_a) * (b_c / r)
        return c, s

    a_f = float(np.real(a))
    b_f = float(np.real(b))
    r = math.hypot(a_f, b_f)
    c = abs(a_f) / r
    sign_a = 1.0 if a_f >= 0.0 else -1.0
    s_f = sign_a * (b_f / r)
    return c, s_f


def _apply_givens(
    c: float,
    s: complex | float,
    u: complex | float,
    v: complex | float,
    is_complex: bool,
) -> tuple[complex | float, complex | float]:
    """Apply unitary Givens rotation ``(c, s)`` to ``(u, v)``."""
    if is_complex:
        s_c = complex(s)
        u_c = complex(u)
        v_c = complex(v)
        return c * u_c + s_c.conjugate() * v_c, -s_c * u_c + c * v_c
    s_f = float(np.real(s))
    u_f = float(np.real(u))
    v_f = float(np.real(v))
    return c * u_f + s_f * v_f, -s_f * u_f + c * v_f


def _solve_upper_triangular(
    h_mat: np.ndarray, g: np.ndarray, k: int
) -> np.ndarray:
    """Solve ``h_mat[:k, :k] y = g[:k]`` with SVD fallback if nearly singular."""
    if k <= 0:
        return np.zeros(0, dtype=h_mat.dtype)
    r_mat = h_mat[:k, :k]
    rhs = g[:k]
    if not (np.all(np.isfinite(r_mat)) and np.all(np.isfinite(rhs))):
        return np.zeros(k, dtype=h_mat.dtype)
    diag_min = float(np.min(np.abs(np.diag(r_mat))))
    diag_max = float(np.max(np.abs(np.diag(r_mat))))
    if diag_max == 0.0:
        return np.zeros(k, dtype=h_mat.dtype)
    if diag_min > 1e-14 * diag_max:
        try:
            y = np.linalg.solve(r_mat, rhs)
            if np.all(np.isfinite(y)):
                return y
        except np.linalg.LinAlgError:
            pass
    y, *_ = np.linalg.lstsq(r_mat, rhs, rcond=None)
    return y


# ---------------------------------------------------------------------------
# 1. Right-preconditioned Flexible GMRES (Saad 1993)
# ---------------------------------------------------------------------------


def fgmres(
    matvec: Callable[[Any], Any] | Any,
    b: Any,
    *,
    x0: Any | None = None,
    M: Callable[[Any], Any] | Any | None = None,  # noqa: N803
    rtol: float = 1e-10,
    atol: float = 0.0,
    maxiter: int = 200,
    restart: int | None = None,
    dgks_eta: float = 0.7071067811865476,
    callback: Callable[[int, float], None] | None = None,
    queue: Any | None = None,
    dtype: np.dtype[Any] | type | None = None,
    inner_precision_label: str | None = None,
    verify_true_residual: bool = False,
) -> MixedPrecisionSolveResult:
    """Solve :math:`A x = b` via right-preconditioned Flexible GMRES (Saad 1993).

    Supports arbitrary variable or nonlinear right preconditioners
    :math:`z_j = M_j(v_j)`, full-depth (restart-free by default) or restarted
    Arnoldi subspaces, DGKS-reorthogonalized Modified Gram-Schmidt for
    :math:`< 10^{-14}` basis orthogonality, complex-safe Givens rotations,
    and both NumPy host arrays and PyOpenCL :class:`pyopencl.array.Array`
    GPU-resident Krylov vectors (zero host-device vector round-trips during
    Arnoldi orthogonalization).

    Parameters
    ----------
    matvec:
        Callable ``v -> A v`` or ``LinearOperator``-like object with ``.matvec``.
    b:
        Right-hand side vector (:class:`numpy.ndarray` or
        :class:`pyopencl.array.Array`).
    x0:
        Optional initial guess matching ``b``. Defaults to the zero vector.
    M:
        Optional variable/nonlinear right preconditioner ``v -> M(v)`` (or
        ``LinearOperator``). When ``None``, reduces to standard full/restarted
        GMRES with DGKS reorthogonalization.
    rtol:
        Relative residual tolerance :math:`\\|r\\|_2 / \\|b\\|_2 \\le \\text{rtol}`.
    atol:
        Absolute residual tolerance :math:`\\|r\\|_2 \\le \\text{atol}`.
    maxiter:
        Maximum total number of outer Arnoldi iterations.
    restart:
        Arnoldi subspace restart depth. ``None`` (default) runs full-depth
        restart-free FGMRES up to ``maxiter``.
    dgks_eta:
        Daniel-Gragg-Kaufman-Stewart reorthogonalization threshold
        (default :math:`1/\\sqrt{2}`). Setting ``0.0`` disables the second
        MGS pass; setting ``1.0`` always performs full double MGS.
    callback:
        Optional callable invoked as ``callback(iteration, rel_residual)``
        after every outer Arnoldi step.
    queue:
        Optional :class:`pyopencl.CommandQueue` when ``b`` is a device array.
    dtype:
        Optional working dtype override (defaults to ``b.dtype``, promoted to
        ``float64`` for integer inputs).
    inner_precision_label:
        Optional label stored in ``result.inner_precision``.
    verify_true_residual:
        If ``True``, explicitly evaluates :math:`b - A x` after convergence
        (1 additional outer matvec) and stores the verified residual in
        ``result.true_rel_residual``.

    Returns
    -------
    MixedPrecisionSolveResult
        Solution vector and complete convergence/timing telemetry.
    """
    if rtol < 0.0 or atol < 0.0:
        raise ValueError(f"rtol ({rtol}) and atol ({atol}) must be non-negative")
    if maxiter < 0:
        raise ValueError(f"maxiter must be non-negative, got {maxiter}")
    if restart is not None and restart < 1:
        raise ValueError(f"restart must be >= 1 or None, got {restart}")

    t_start = time.perf_counter()
    a_op = _as_matvec_callable(matvec)
    m_op = None if M is None else _as_matvec_callable(M)
    has_adaptive_precond = m_op is not None and hasattr(M, "apply_step")

    ops = _VectorOps.from_array(b, queue=queue, dtype=dtype)
    b_vec = ops.coerce(b)
    b_norm = ops.norm(b_vec)

    prec_label = (
        inner_precision_label
        if inner_precision_label is not None
        else ("none" if m_op is None else "custom")
    )

    if not math.isfinite(b_norm):
        raise ValueError("Right-hand side b contains non-finite values")

    if b_norm == 0.0:
        x_zero = ops.zeros()
        return MixedPrecisionSolveResult(
            x=x_zero,
            converged=True,
            outer_fp64_matvecs=0,
            inner_low_matvecs=0,
            inner_precision=prec_label,
            final_rel_residual=0.0,
            residual_history=[0.0],
            outer_time_s=0.0,
            inner_time_s=0.0,
            total_time_s=time.perf_counter() - t_start,
            iterations=0,
            restarts=0,
            true_rel_residual=0.0,
        )

    outer_matvecs = 0
    inner_calls = 0
    outer_time_s = 0.0
    inner_time_s = 0.0

    def _apply_outer(v: Any) -> Any:
        nonlocal outer_matvecs, outer_time_s
        t0 = time.perf_counter()
        out = ops.coerce(a_op(v))
        ops.sync()
        outer_time_s += time.perf_counter() - t0
        outer_matvecs += 1
        return out

    if x0 is None:
        x = ops.zeros()
        r = ops.copy(b_vec)
    else:
        x = ops.coerce(x0, copy=True)
        ax0 = _apply_outer(x)
        r = ops.sub(b_vec, ax0)

    r_norm = ops.norm(r)
    rel_res = r_norm / b_norm
    thresh = max(float(atol), float(rtol) * b_norm)
    residual_history: list[float] = [rel_res]

    if r_norm <= thresh:
        return MixedPrecisionSolveResult(
            x=x,
            converged=True,
            outer_fp64_matvecs=outer_matvecs,
            inner_low_matvecs=0,
            inner_precision=prec_label,
            final_rel_residual=rel_res,
            residual_history=residual_history,
            outer_time_s=outer_time_s,
            inner_time_s=0.0,
            total_time_s=time.perf_counter() - t_start,
            iterations=0,
            restarts=0,
            true_rel_residual=rel_res,
        )

    # Host Hessenberg and Givens arrays (always FP64/complex128 for stability).
    h_dtype = np.complex128 if ops.is_complex else np.float64
    total_iters = 0
    restarts = 0
    converged = False
    nonfinite_abort = False
    cycle_limit = maxiter if restart is None else int(restart)

    while total_iters < maxiter and not converged and not nonfinite_abort:
        if restarts > 0:
            ax_cur = _apply_outer(x)
            r = ops.sub(b_vec, ax_cur)
            r_norm = ops.norm(r)
            if not math.isfinite(r_norm):
                nonfinite_abort = True
                break
            rel_res = r_norm / b_norm
            if r_norm <= thresh:
                converged = True
                break

        m_cycle = min(cycle_limit, maxiter - total_iters)
        if m_cycle <= 0:
            break

        v_basis: list[Any] = [ops.scale(r, 1.0 / r_norm)]
        z_basis: list[Any] = []
        h_mat = np.zeros((m_cycle + 1, m_cycle), dtype=h_dtype)
        cs = np.zeros(m_cycle, dtype=np.float64)
        sn = np.zeros(m_cycle, dtype=h_dtype)
        g = np.zeros(m_cycle + 1, dtype=h_dtype)
        g[0] = r_norm

        steps_done = 0
        for j in range(m_cycle):
            v_j = v_basis[j]
            if m_op is None:
                z_j = v_j
            else:
                t_in0 = time.perf_counter()
                if has_adaptive_precond and M is not None:
                    z_raw = M.apply_step(
                        v_j, rel_res=rel_res, outer_step=total_iters
                    )
                else:
                    z_raw = m_op(v_j)
                z_j = ops.coerce(z_raw)
                ops.sync()
                inner_time_s += time.perf_counter() - t_in0
                inner_calls += 1

            z_basis.append(z_j)
            w = _apply_outer(z_j)

            # Modified Gram-Schmidt with DGKS reorthogonalization (< 1e-14).
            w_norm0 = ops.norm(w)
            if not math.isfinite(w_norm0):
                nonfinite_abort = True
                rel_res = float("nan")
                break

            for i in range(j + 1):
                h_ij = ops.vdot(v_basis[i], w)
                h_mat[i, j] = h_ij
                if h_ij != 0:
                    w = ops.axpy(w, -h_ij, v_basis[i])

            w_norm1 = ops.norm(w)
            if not math.isfinite(w_norm1):
                nonfinite_abort = True
                rel_res = float("nan")
                break

            if dgks_eta > 0.0 and w_norm0 > 0.0 and w_norm1 < dgks_eta * w_norm0:
                for i in range(j + 1):
                    dh = ops.vdot(v_basis[i], w)
                    h_mat[i, j] += dh
                    if dh != 0:
                        w = ops.axpy(w, -dh, v_basis[i])
                w_norm1 = ops.norm(w)
                if not math.isfinite(w_norm1):
                    nonfinite_abort = True
                    rel_res = float("nan")
                    break

            h_mat[j + 1, j] = w_norm1

            # Apply previous Givens rotations to column j of h_mat.
            for i in range(j):
                h_mat[i, j], h_mat[i + 1, j] = _apply_givens(
                    float(cs[i]),
                    sn[i],
                    h_mat[i, j],
                    h_mat[i + 1, j],
                    ops.is_complex,
                )

            # Compute and apply new Givens rotation eliminating h_mat[j+1, j].
            c_j, s_j = _compute_givens(
                h_mat[j, j], h_mat[j + 1, j], ops.is_complex
            )
            cs[j] = c_j
            sn[j] = s_j
            h_mat[j, j], h_mat[j + 1, j] = _apply_givens(
                c_j, s_j, h_mat[j, j], h_mat[j + 1, j], ops.is_complex
            )
            h_mat[j + 1, j] = 0.0
            g[j], g[j + 1] = _apply_givens(
                c_j, s_j, g[j], g[j + 1], ops.is_complex
            )

            est_res = float(abs(g[j + 1]))
            rel_res = est_res / b_norm
            steps_done = j + 1
            total_iters += 1
            residual_history.append(rel_res)

            if (
                has_adaptive_precond
                and M is not None
                and hasattr(M, "notify_outer_residual")
            ):
                M.notify_outer_residual(rel_res, outer_step=total_iters)

            if callback is not None:
                callback(total_iters, rel_res)

            happy_breakdown = w_norm1 <= 1e-15 * max(1.0, w_norm0)
            if est_res <= thresh or happy_breakdown:
                if est_res <= thresh:
                    converged = True
                break

            v_basis.append(ops.scale(w, 1.0 / w_norm1))

        if steps_done > 0 and not nonfinite_abort:
            y = _solve_upper_triangular(h_mat, g, steps_done)
            for i in range(steps_done):
                yi = y[i]
                if yi != 0:
                    x = ops.axpy(x, yi, z_basis[i])

        if converged or nonfinite_abort or total_iters >= maxiter:
            break

        if steps_done < m_cycle:
            ax_chk = _apply_outer(x)
            r = ops.sub(b_vec, ax_chk)
            r_norm = ops.norm(r)
            rel_res = r_norm / b_norm
            if r_norm <= thresh:
                converged = True
            break

        restarts += 1

    true_rel: float | None = None
    if verify_true_residual and not nonfinite_abort:
        ax_fin = _apply_outer(x)
        r_fin = ops.sub(b_vec, ax_fin)
        true_rel = ops.norm(r_fin) / b_norm
        rel_res = true_rel
        converged = math.isfinite(true_rel) and ((true_rel * b_norm) <= thresh)

    total_time_s = time.perf_counter() - t_start
    inner_mv = (
        int(M.inner_matvecs)
        if (has_adaptive_precond and M is not None and hasattr(M, "inner_matvecs"))
        else inner_calls
    )
    avg_outer = outer_time_s / outer_matvecs if outer_matvecs > 0 else 0.0
    avg_inner = inner_time_s / inner_mv if inner_mv > 0 else 0.0

    return MixedPrecisionSolveResult(
        x=x,
        converged=converged,
        outer_fp64_matvecs=outer_matvecs,
        inner_low_matvecs=inner_mv,
        inner_precision=prec_label,
        final_rel_residual=rel_res,
        residual_history=residual_history,
        outer_time_s=outer_time_s,
        inner_time_s=inner_time_s,
        total_time_s=total_time_s,
        speedup_breakdown={
            "avg_outer_matvec_s": avg_outer,
            "avg_inner_matvec_s": avg_inner,
            "outer_fraction": (
                outer_time_s / total_time_s if total_time_s > 0 else 0.0
            ),
            "inner_fraction": (
                inner_time_s / total_time_s if total_time_s > 0 else 0.0
            ),
        },
        iterations=total_iters,
        restarts=restarts,
        true_rel_residual=true_rel,
    )

