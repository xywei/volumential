# SPDX-License-Identifier: MIT
"""Mixed-precision Flexible GMRES (FGMRES) and Iterative Refinement solvers.

Provides production-grade right-preconditioned Flexible GMRES (Saad 1993) with
DGKS-reorthogonalized Modified Gram-Schmidt and complex-safe Givens rotations,
operating transparently on both NumPy host arrays and PyOpenCL
:class:`pyopencl.array.Array` GPU-resident Krylov basis vectors without
host-device round-trips during Arnoldi orthogonalization.

Built on top of :func:`fgmres`:

- :func:`mixed_precision_iterative_refinement`: FP64 outer residual defect
  correction with unit-norm residual scaling, adaptive inner tolerances,
  stagnation/overflow detection, and automatic multi-tier precision escalation
  (``fp16_mixed -> fp32 -> fp64``).
- :func:`mixed_precision_fgmres`: FP64 outer Flexible GMRES preconditioned by
  a fast low-precision inner GMRES solver (single-tier ``fp32`` /
  ``fp16_mixed`` or seamless 2-tier cascade ``fp16_mixed -> fp32 -> fp64``
  within a single Krylov basis).
- :func:`solve_volume_ie_mixed_precision`: high-level Volumential convenience
  driver for second-kind volume integral equations
  :math:`(I + \\operatorname{diag}(c)\\,K)\\sigma = f` (or
  :math:`(I + K\\operatorname{diag}(c))u = f`) using paired ``FP64`` +
  ``FP32``/``FP16-mixed`` Box-DMK, table-backed DMK, or PDE-conforming FMM
  operators sharing the same tree and geometry.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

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


# ---------------------------------------------------------------------------
# 4. High-Level Volumential Volume Integral Equation Convenience Wrapper
# ---------------------------------------------------------------------------


def _resolve_dmk_kernel(
    kernel: Any,
    dim: int,
    *,
    lam: float | None = None,
    k: float | None = None,
) -> Any:
    """Resolve a kernel name or DMKKernel object into a concrete DMKKernel."""
    from volumential.dmk.kernels import (
        DMKKernel,
        HelmholtzDMKKernel,
        LaplaceDMKKernel,
        YukawaDMKKernel,
    )

    if isinstance(kernel, DMKKernel):
        return kernel
    if isinstance(kernel, str):
        name = kernel.strip().lower()
        if name == "laplace":
            return LaplaceDMKKernel(dim)
        if name == "yukawa":
            if lam is None:
                raise ValueError("Yukawa kernel requires lam=...")
            return YukawaDMKKernel(dim, lam=float(lam))
        if name == "helmholtz":
            if k is None:
                raise ValueError("Helmholtz kernel requires k=...")
            return HelmholtzDMKKernel(dim, k=float(k))
    raise TypeError(
        f"Unsupported DMK kernel specification {kernel!r}; pass a DMKKernel "
        "instance or one of 'laplace', 'yukawa', 'helmholtz'"
    )


def _resolve_sumpy_kernel(
    kernel: Any,
    dim: int,
    *,
    lam: float | None = None,
    k: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Resolve a kernel name or sumpy kernel into ``(sumpy_knl, extra_kwargs)``."""
    import sumpy.kernel as sknl

    base_cls = getattr(sknl, "ScalarKernel", sknl.Kernel)
    if isinstance(kernel, base_cls):
        extra: dict[str, Any] = {}
        if lam is not None:
            extra["lam"] = float(lam)
        if k is not None:
            extra["k"] = float(k)
        return kernel, extra
    if isinstance(kernel, str):
        name = kernel.strip().lower()
        if name == "laplace":
            return sknl.LaplaceKernel(dim), {}
        if name == "yukawa":
            if lam is None:
                raise ValueError("Yukawa kernel requires lam=...")
            return sknl.YukawaKernel(dim), {"lam": float(lam)}
        if name == "helmholtz":
            if k is None:
                raise ValueError("Helmholtz kernel requires k=...")
            return sknl.HelmholtzKernel(dim), {"k": float(k)}
    from volumential.dmk.kernels import (
        HelmholtzDMKKernel,
        LaplaceDMKKernel,
        YukawaDMKKernel,
    )

    if isinstance(kernel, LaplaceDMKKernel):
        return sknl.LaplaceKernel(kernel.dim), {}
    if isinstance(kernel, YukawaDMKKernel):
        return sknl.YukawaKernel(kernel.dim), {"lam": float(kernel.lam)}
    if isinstance(kernel, HelmholtzDMKKernel):
        return sknl.HelmholtzKernel(kernel.dim), {"k": float(kernel.k)}
    raise TypeError(f"Unsupported sumpy kernel specification {kernel!r}")


def _make_second_kind_op(
    k_apply: Callable[[Any], Any],
    contrast: Any,
    *,
    contrast_side: Literal["left", "right"],
    is_device: bool,
    queue: Any | None,
    work_dtype: np.dtype[Any],
) -> Callable[[Any], Any]:
    """Wrap volume potential ``K`` into ``I + diag(c) K`` or ``I + K diag(c)``."""
    scalar_contrast = np.isscalar(contrast)
    if scalar_contrast:
        c_val = (
            work_dtype.type(complex(np.asarray(contrast).item()))
            if work_dtype.kind == "c"
            else work_dtype.type(float(np.real(contrast)))
        )

        def _op_scalar(v: Any) -> Any:
            kv = k_apply(v)
            if is_device:
                return v.mul_add(work_dtype.type(1.0), kv, c_val, queue=queue)
            return v + c_val * kv

        return _op_scalar

    if is_device:
        import pyopencl.array as cla

        assert queue is not None
        if _is_cl_array(contrast):
            c_arr = contrast.with_queue(queue).astype(work_dtype, queue=queue)
        else:
            c_arr = cla.to_device(
                queue, np.ascontiguousarray(np.asarray(contrast, dtype=work_dtype))
            )

        if contrast_side == "left":

            def _op_dev_left(v: Any) -> Any:
                kv = k_apply(v)
                return v + c_arr * kv

            return _op_dev_left

        def _op_dev_right(v: Any) -> Any:
            cv = c_arr * v
            return v + k_apply(cv)

        return _op_dev_right

    c_np = np.asarray(contrast, dtype=work_dtype)
    if contrast_side == "left":

        def _op_host_left(v: Any) -> Any:
            return v + c_np * k_apply(v)

        return _op_host_left

    def _op_host_right(v: Any) -> Any:
        return v + k_apply(c_np * v)

    return _op_host_right


def _default_inner_eps(tier: str, outer_eps: float) -> float:
    """Choose a matching solver tolerance for an inner precision tier."""
    if tier == "fp16_mixed":
        return max(outer_eps, 1e-2)
    if tier == "fp32":
        return max(outer_eps, 1e-5)
    return outer_eps


def solve_volume_ie_mixed_precision(
    queue: Any,
    tree: Any,
    kernel: Any,
    rhs: Any,
    contrast: Any = 1.0,
    *,
    trav: Any | None = None,
    backend: Literal[
        "vol_box_dmk",
        "vol_dmk",
        "dmk",
        "pde_conforming",
        "taylor_m2l",
        "loopty-c",
    ] = "vol_box_dmk",
    cpu_backend: Literal["opencl", "loopty-c"] = "opencl",
    use_native_c: bool = False,
    m2l_mode: str = "auto",
    method: Literal["fgmres", "iterative_refinement"] = "fgmres",
    inner_precision: Literal["fp32", "fp16_mixed", "cascade"] = "fp32",
    rtol: float = 1e-10,
    atol: float = 0.0,
    outer_eps: float | None = None,
    inner_eps: float | None = None,
    q_order: int | None = None,
    q_weights: Any | None = None,
    in_tree_order: bool = False,
    contrast_side: Literal["left", "right"] = "left",
    lam: float | None = None,
    k: float | None = None,
    near_field_table: Any | None = None,
    fmm_order: int = 8,
    pde_conforming_config: Any | None = None,
    use_native_fmm: bool = True,
    device_resident: bool | Literal["auto"] = "auto",
    max_outer_iter: int = 30,
    outer_restart: int | None = None,
    inner_rtol: float | None = None,
    inner_rtol_max: float | None = None,
    inner_tol_schedule: Literal[
        "adaptive", "eisenstat_walker", "fixed"
    ] = "adaptive",
    inner_maxiter: int = 80,
    inner_restart: int | None = None,
    x0: Any | None = None,
    verify_true_residual: bool = False,
    transform: str = "auto",
    outer_solver: Any | None = None,
    inner_solvers: Mapping[str, Any] | None = None,
) -> MixedPrecisionSolveResult:
    """Solve a 2D/3D second-kind volume IE with mixed-precision FGMRES or IR.

    Solves

    .. math::

        (I + \\operatorname{diag}(c)\\,K)\\sigma = f
        \\quad\\text{(``contrast_side="left"``)}
        \\qquad\\text{or}\\qquad
        (I + K\\operatorname{diag}(c))u = f
        \\quad\\text{(``contrast_side="right"``)}

    to full ``FP64`` accuracy (``rtol=1e-10``--``1e-12``) by automatically
    building paired ``FP64`` outer and ``FP32`` / ``FP16-mixed`` (or 2-tier
    ``"cascade"``) inner operators on the **exact same tree and geometry**.

    Supported backends:

    - ``"vol_box_dmk"`` (default): table-free Box-DMK
      (:func:`~volumential.dmk.box_dmk.make_box_dmk_solver`) for 2D/3D Laplace
      and Yukawa kernels.
    - ``"vol_dmk"``: table-backed DMK
      (:func:`~volumential.dmk.volume_list1.make_volume_dmk_solver`) for
      Laplace, Yukawa, and complex Helmholtz kernels with a precomputed
      ``near_field_table``.
    - ``"dmk"``: general :class:`~volumential.dmk.solver.DMKBoxTreeSolver`
      (including point-quadrature Helmholtz/Laplace/Yukawa DMK without a
      near-field table).
    - ``"pde_conforming"``: PDE-conforming volume FMM
      (:func:`~volumential.fmm.driver.make_volume_fmm_wrangler` +
      :func:`~volumential.fmm.native_driver.drive_native_fmm` or
      :func:`~volumential.fmm.driver.drive_volume_fmm`) with orbit-resident
      tables.
    - ``"taylor_m2l"`` / ``"loopty-c"``: Wave-11 Cartesian Taylor 6-cone FMM
      (:func:`~volumential.fmm.taylor_m2l.engine.make_taylor_m2l_solver`) supporting
      both ``cpu_backend="opencl"`` and native AVX-512 OpenMP CPU execution
      via ``cpu_backend="loopty-c"`` (or shorthand ``backend="loopty-c"``,
      zero OpenCL launches on warm FGMRES solves).

    Parameters
    ----------
    queue:
        OpenCL :class:`pyopencl.CommandQueue`.
    tree:
        :class:`boxtree.Tree` geometry (or pre-built
        :class:`~volumential.fmm.native_driver.NativeFMMPlan`) shared between
        outer and inner solvers.
    kernel:
        A DMK kernel (:class:`~volumential.dmk.kernels.DMKKernel`), a
        :mod:`sumpy` kernel, or a kernel name (``"laplace"``, ``"yukawa"``,
        ``"helmholtz"``).
    rhs:
        Right-hand side vector (:class:`numpy.ndarray` or
        :class:`pyopencl.array.Array`).
    contrast:
        Scalar :math:`\\alpha` or pointwise contrast array :math:`c(x)`.
    trav:
        Optional precomputed :class:`boxtree.traversal.FMMTraversalInfo`.
    backend:
        Operator backend (``"vol_box_dmk"``, ``"vol_dmk"``, ``"dmk"``,
        ``"pde_conforming"``, ``"taylor_m2l"``, or ``"loopty-c"``).
    cpu_backend:
        Low-level CPU execution backend (``"opencl"`` or ``"loopty-c"``) used
        by ``backend="taylor_m2l"`` (automatically ``"loopty-c"`` when
        ``backend="loopty-c"`` or ``use_native_c=True``).
    use_native_c:
        Convenience boolean selecting ``cpu_backend="loopty-c"``.
    m2l_mode:
        M2L compression mode for ``backend="taylor_m2l"`` / ``"loopty-c"``
        (``"auto"``, ``"monomial_exp"``, or ``"svd"``).
    method:
        Outer solver algorithm: ``"fgmres"`` (default) or
        ``"iterative_refinement"``.
    inner_precision:
        Inner precision tier: ``"fp32"`` (default), ``"fp16_mixed"``, or
        ``"cascade"`` (builds both ``fp16_mixed`` and ``fp32`` inner operators).
    rtol:
        Target outer ``FP64`` relative residual tolerance.
    atol:
        Target outer ``FP64`` absolute residual tolerance.
    outer_eps:
        Accuracy parameter ``eps`` for the outer ``FP64`` solver (defaults to
        ``min(1e-10, 0.1 * rtol)`` clamped to ``>= 1e-13``).
    inner_eps:
        Optional accuracy parameter ``eps`` override for the inner solver(s).
    q_order:
        Quadrature order per box axis (required for ``pde_conforming`` and
        recommended for ``vol_box_dmk`` / ``vol_dmk``).
    q_weights:
        Quadrature weights array (required for ``pde_conforming``; optional
        for ``vol_box_dmk``).
    in_tree_order:
        Whether ``rhs``, ``contrast``, and ``q_weights`` are already in tree
        source order (DMK backends).
    contrast_side:
        ``"left"`` for :math:`(I + \\operatorname{diag}(c) K)\\sigma = f` or
        ``"right"`` for :math:`(I + K \\operatorname{diag}(c))u = f`.
    lam:
        Yukawa screening parameter when ``kernel="yukawa"``.
    k:
        Helmholtz wavenumber when ``kernel="helmholtz"``.
    near_field_table:
        Precomputed :class:`~volumential.tables.table.NearFieldInteractionTable`
        (required for ``backend="vol_dmk"``, ``backend="pde_conforming"``,
        ``backend="taylor_m2l"``, and ``backend="loopty-c"``).
    fmm_order:
        Multipole/local expansion order for ``backend="pde_conforming"``.
    pde_conforming_config:
        Optional :class:`~volumential.fmm.pde_conforming.config.PDEConformingConfig`
        for ``backend="pde_conforming"``.
    use_native_fmm:
        If ``True`` (default), uses
        :func:`~volumential.fmm.native_driver.drive_native_fmm` with
        ``traversal_mode="auto"`` for ``backend="pde_conforming"``; else uses
        :func:`~volumential.fmm.driver.drive_volume_fmm`.
    device_resident:
        ``True`` keeps Krylov vectors resident on the OpenCL device
        (:class:`pyopencl.array.Array`); ``False`` uses NumPy host vectors;
        ``"auto"`` matches ``rhs`` residency.
    max_outer_iter:
        Maximum outer FGMRES or iterative-refinement iterations.
    outer_restart:
        Optional outer FGMRES restart depth (``None`` = restart-free).
    inner_rtol:
        Optional lower bound / fixed inner GMRES tolerance.
    inner_rtol_max:
        Optional upper bound for adaptive inner GMRES tolerance.
    inner_tol_schedule:
        Inner tolerance schedule (``"adaptive"``, ``"eisenstat_walker"``, or
        ``"fixed"``).
    inner_maxiter:
        Maximum inner GMRES iterations per outer step.
    inner_restart:
        Optional inner GMRES restart depth.
    x0:
        Optional initial guess.
    verify_true_residual:
        If ``True``, computes explicit post-solve :math:`\\|b - A_{64} x\\|/\\|b\\|`.
    transform:
        Loopty transform selector (``"auto"``, ``"cpu"``, or ``"gpu"``).
    outer_solver:
        Optional pre-built outer ``FP64`` solver/wrangler to reuse (skips
        setup cost on repeated solves).
    inner_solvers:
        Optional mapping ``{tier_name: solver_or_wrangler}`` of pre-built
        inner operators to reuse.

    Returns
    -------
    MixedPrecisionSolveResult
        Solution vector, convergence history, timing breakdown, and combined
        device VRAM telemetry.
    """
    if contrast_side not in ("left", "right"):
        raise ValueError(
            f"contrast_side must be 'left' or 'right', got {contrast_side!r}"
        )
    if method not in ("fgmres", "iterative_refinement"):
        raise ValueError(
            f"method must be 'fgmres' or 'iterative_refinement', got {method!r}"
        )

    from volumential._runtime.native_c_backend import normalize_cpu_backend

    if backend == "loopty-c":
        eff_cpu_backend = normalize_cpu_backend("loopty-c", use_native_c=False)
    elif use_native_c and cpu_backend == "opencl":
        eff_cpu_backend = normalize_cpu_backend(None, use_native_c=True)
    else:
        eff_cpu_backend = normalize_cpu_backend(
            cpu_backend, use_native_c=use_native_c
        )
    tree_obj = (
        tree.traversal.tree
        if hasattr(tree, "traversal") and hasattr(tree.traversal, "tree")
        else tree
    )
    dim = int(tree_obj.dimensions)
    if device_resident == "auto":
        use_dev = (
            False
            if (
                eff_cpu_backend == "loopty-c"
                and backend in ("taylor_m2l", "loopty-c")
            )
            else _is_cl_array(rhs)
        )
    else:
        use_dev = bool(device_resident)
    eff_outer_eps = (
        float(outer_eps)
        if outer_eps is not None
        else max(1e-13, min(1e-10, 0.1 * float(rtol)))
    )

    tier_list = (
        ["fp16_mixed", "fp32"]
        if inner_precision == "cascade"
        else [_normalize_tier_name(inner_precision)]
    )

    t_setup0 = time.perf_counter()
    vram_bytes: dict[str, int] = {}

    if backend in ("vol_box_dmk", "vol_dmk", "dmk"):
        from volumential.dmk.box_dmk import make_box_dmk_solver
        from volumential.dmk.solver import DMKBoxTreeSolver
        from volumential.dmk.splitting import select_dmk_parameters
        from volumential.dmk.volume_list1 import make_volume_dmk_solver

        dmk_knl = _resolve_dmk_kernel(kernel, dim, lam=lam, k=k)
        is_complex = bool(dmk_knl.is_complex) or (np.dtype(rhs.dtype).kind == "c")
        outer_dt = np.dtype(np.complex128 if is_complex else np.float64)

        def _build_dmk(tier: str, eps_val: float) -> Any:
            if backend == "vol_box_dmk":
                return make_box_dmk_solver(
                    queue,
                    tree,
                    dmk_knl,
                    trav=trav,
                    eps=eps_val,
                    q_order=q_order,
                    transform=transform,
                    precision=tier,
                    return_work_dtype=(tier != "fp64"),
                )
            if backend == "vol_dmk":
                if near_field_table is None:
                    raise ValueError(
                        "backend='vol_dmk' requires near_field_table=..."
                    )
                return make_volume_dmk_solver(
                    queue,
                    tree,
                    trav,
                    dmk_knl,
                    near_field_table,
                    eps=eps_val,
                    quad_order=q_order,
                    transform=transform,
                    precision=tier,
                    return_work_dtype=(tier != "fp64"),
                )
            box_levels = np.asarray(tree.box_levels.get(queue), dtype=np.int32)
            n_levels = int(np.max(box_levels)) + 1 if box_levels.size else 1
            plan = select_dmk_parameters(
                dim,
                dmk_knl,
                eps=eps_val,
                root_extent=float(tree.root_extent),
                nlevels=n_levels,
            )
            return DMKBoxTreeSolver(
                queue,
                tree,
                dmk_knl,
                plan,
                trav=trav,
                q_order=q_order,
                transform=transform,
                precision=tier,
                return_work_dtype=(tier != "fp64"),
            )

        s_fp64 = (
            outer_solver
            if outer_solver is not None
            else _build_dmk("fp64", eff_outer_eps)
        )
        vram_bytes["fp64_bytes"] = int(getattr(s_fp64, "proxy_memory_bytes", 0))

        s_low_map: dict[str, Any] = {}
        inner_vram_total = 0
        for tier in tier_list:
            if inner_solvers is not None and tier in inner_solvers:
                s_lo = inner_solvers[tier]
            else:
                e_lo = (
                    float(inner_eps)
                    if inner_eps is not None
                    else _default_inner_eps(tier, eff_outer_eps)
                )
                s_lo = _build_dmk(tier, e_lo)
            s_low_map[tier] = s_lo
            b_lo = int(getattr(s_lo, "proxy_memory_bytes", 0))
            vram_bytes[f"{tier}_bytes"] = b_lo
            inner_vram_total += b_lo

        vram_bytes["inner_bytes"] = inner_vram_total
        vram_bytes["total_bytes"] = vram_bytes["fp64_bytes"] + inner_vram_total

        def _wrap_dmk_k(sol: Any, work_dt: np.dtype[Any]) -> Callable[[Any], Any]:
            ret_work = work_dt != outer_dt
            qw = q_weights
            if qw is not None and use_dev and not _is_cl_array(qw):
                import pyopencl.array as cla

                real_dt = (
                    np.float32
                    if work_dt in (np.float32, np.complex64)
                    else np.float64
                )
                qw = cla.to_device(
                    queue, np.ascontiguousarray(np.asarray(qw, dtype=real_dt))
                )

            def _apply(v: Any) -> Any:
                return sol.evaluate(
                    v,
                    q_weights=qw,
                    in_tree_order=in_tree_order,
                    transform=transform,
                    return_device=use_dev,
                    return_work_dtype=ret_work,
                )

            return _apply

        a_fp64_op = _make_second_kind_op(
            _wrap_dmk_k(s_fp64, outer_dt),
            contrast,
            contrast_side=contrast_side,
            is_device=use_dev,
            queue=queue,
            work_dtype=outer_dt,
        )
        a_low_ops: dict[str, Callable[[Any], Any]] = {}
        for tier, s_lo in s_low_map.items():
            w_dt = _tier_work_dtype(tier, is_complex)
            a_low_ops[tier] = _make_second_kind_op(
                _wrap_dmk_k(s_lo, w_dt),
                contrast,
                contrast_side=contrast_side,
                is_device=use_dev,
                queue=queue,
                work_dtype=w_dt,
            )

    elif backend == "pde_conforming":
        import pyopencl.array as cla

        from volumential.fmm import (
            PDEConformingConfig,
            drive_native_fmm,
            drive_volume_fmm,
            make_volume_fmm_wrangler,
        )

        if near_field_table is None:
            raise ValueError(
                "backend='pde_conforming' requires near_field_table=..."
            )
        if q_order is None:
            raise ValueError("backend='pde_conforming' requires q_order=...")
        if q_weights is None:
            raise ValueError("backend='pde_conforming' requires q_weights=...")

        sknl_obj, extra_kw = _resolve_sumpy_kernel(kernel, dim, lam=lam, k=k)
        base_cfg = (
            pde_conforming_config
            if pde_conforming_config is not None
            else PDEConformingConfig(
                orbit_resident_tables=True, transform=transform
            )
        )
        is_complex = (
            bool(getattr(sknl_obj, "is_complex_valued", False))
            or (np.dtype(rhs.dtype).kind == "c")
            or ("k" in extra_kw)
        )
        outer_dt = np.dtype(np.complex128 if is_complex else np.float64)

        def _build_wrangler(tier: str, tol_val: float | None) -> Any:
            tree_or_trav = tree if use_native_fmm else trav
            if tree_or_trav is None:
                raise ValueError("trav=... is required when use_native_fmm=False")
            return make_volume_fmm_wrangler(
                queue,
                tree_or_trav,
                sknl_obj,
                near_field_table,
                quad_order=int(q_order),
                fmm_order=int(fmm_order),
                pde_conforming=base_cfg,
                precision=tier,
                precision_tol=tol_val,
                traversal_mode="auto" if use_native_fmm else "boxtree",
                kernel_extra_kwargs=extra_kw or None,
            )

        w_fp64 = (
            outer_solver
            if outer_solver is not None
            else _build_wrangler("fp64", None)
        )
        eng64 = getattr(w_fp64, "_pde_conforming_engine", None)
        if eng64 is not None:
            eng64.ensure_ready()
        vram_bytes["fp64_bytes"] = int(getattr(eng64, "table_bytes", 0))

        w_low_map: dict[str, Any] = {}
        inner_vram_total = 0
        for tier in tier_list:
            if inner_solvers is not None and tier in inner_solvers:
                w_lo = inner_solvers[tier]
            else:
                e_lo = (
                    float(inner_eps)
                    if inner_eps is not None
                    else _default_inner_eps(tier, eff_outer_eps)
                )
                w_lo = _build_wrangler(tier, e_lo)
            eng_lo = getattr(w_lo, "_pde_conforming_engine", None)
            if eng_lo is not None:
                eng_lo.ensure_ready()
            b_lo = int(getattr(eng_lo, "table_bytes", 0))
            w_low_map[tier] = w_lo
            vram_bytes[f"{tier}_bytes"] = b_lo
            inner_vram_total += b_lo

        vram_bytes["inner_bytes"] = inner_vram_total
        vram_bytes["total_bytes"] = vram_bytes["fp64_bytes"] + inner_vram_total

        qw_host = (
            q_weights.get(queue=queue)
            if _is_cl_array(q_weights)
            else np.asarray(q_weights)
        )

        def _wrap_fmm_k(
            wrangler: Any, work_dt: np.dtype[Any]
        ) -> Callable[[Any], Any]:
            w_dt = np.dtype(wrangler.dtype)
            qw_dev = cla.to_device(
                queue, np.ascontiguousarray(qw_host, dtype=w_dt)
            )
            trav_obj = wrangler.traversal if use_native_fmm else trav

            def _apply(v: Any) -> Any:
                if _is_cl_array(v):
                    sf = v.with_queue(queue).astype(w_dt, queue=queue)
                else:
                    sf = cla.to_device(
                        queue, np.ascontiguousarray(np.asarray(v, dtype=w_dt))
                    )
                sw = sf * qw_dev
                if use_native_fmm:
                    pot = drive_native_fmm(trav_obj, wrangler, sw, sf)[0]
                else:
                    pot = drive_volume_fmm(trav_obj, wrangler, sw, sf)[0]
                if use_dev:
                    return (
                        pot.with_queue(queue).astype(work_dt, queue=queue)
                        if np.dtype(pot.dtype) != work_dt
                        else pot
                    )
                return np.asarray(pot.get(queue=queue), dtype=work_dt)

            return _apply

        a_fp64_op = _make_second_kind_op(
            _wrap_fmm_k(w_fp64, outer_dt),
            contrast,
            contrast_side=contrast_side,
            is_device=use_dev,
            queue=queue,
            work_dtype=outer_dt,
        )
        a_low_ops = {}
        for tier, w_lo in w_low_map.items():
            w_dt = _tier_work_dtype(tier, is_complex)
            a_low_ops[tier] = _make_second_kind_op(
                _wrap_fmm_k(w_lo, w_dt),
                contrast,
                contrast_side=contrast_side,
                is_device=use_dev,
                queue=queue,
                work_dtype=w_dt,
            )
    elif backend in ("taylor_m2l", "loopty-c"):
        from volumential.fmm.native_driver import (
            NativeFMMPlan,
            build_native_fmm_plan,
        )
        from volumential.fmm.taylor_m2l import make_taylor_m2l_solver

        if q_order is None:
            raise ValueError(f"backend={backend!r} requires q_order=...")
        if q_weights is None:
            raise ValueError(f"backend={backend!r} requires q_weights=...")
        if near_field_table is None and outer_solver is None:
            raise ValueError(
                f"backend={backend!r} requires near_field_table=..."
            )

        sknl_obj, extra_kw = _resolve_sumpy_kernel(kernel, dim, lam=lam, k=k)
        k_cls_name = type(sknl_obj).__name__.lower()
        kernel_is_complex = (
            ("helmholtz" in k_cls_name)
            or ("k" in extra_kw)
            or (
                bool(getattr(sknl_obj, "is_complex_valued", False))
                and "yukawa" not in k_cls_name
            )
            or (lam is not None and bool(np.iscomplexobj(lam)))
        )
        is_complex = kernel_is_complex or (np.dtype(rhs.dtype).kind == "c")
        outer_dt = np.dtype(np.complex128 if is_complex else np.float64)
        if "helmholtz" in k_cls_name or "k" in extra_kw:
            k_type = "helmholtz"
            kappa_val = 0.0
            hk_val = float(extra_kw.get("k", 0.0 if k is None else k))
        elif "yukawa" in k_cls_name or "lam" in extra_kw:
            k_type = "yukawa"
            kappa_val = float(extra_kw.get("lam", 0.0 if lam is None else lam))
            hk_val = 0.0
        else:
            k_type = "laplace"
            kappa_val = 0.0
            hk_val = 0.0

        native_plan = (
            tree
            if isinstance(tree, NativeFMMPlan)
            else build_native_fmm_plan(
                tree_obj, traversal_mode="implicit_morton", queue=queue
            )
        )
        pde_arg: Any = (
            pde_conforming_config
            if pde_conforming_config is not None
            else ("auto" if near_field_table is not None else False)
        )

        def _build_taylor(tier: str, tol_val: float) -> Any:
            w_dt = _tier_work_dtype(tier, kernel_is_complex)
            return make_taylor_m2l_solver(
                queue,
                native_plan,
                quad_order=int(q_order),
                near_field_table=near_field_table,
                tol=float(tol_val),
                m2l_mode=m2l_mode,
                precision=tier,
                transform=transform,
                pde_conforming=pde_arg,
                kernel=sknl_obj,
                kernel_type=k_type,
                kappa=kappa_val,
                helmholtz_k=hk_val,
                dtype=w_dt,
                kernel_extra_kwargs=extra_kw or None,
                backend=eff_cpu_backend,
            )

        def _taylor_mem_bytes(sol: Any) -> int:
            total_b = 0
            pde_e = getattr(sol, "_pde_conforming_engine", None)
            if pde_e is not None:
                pde_e.ensure_ready()
                total_b += int(getattr(pde_e, "table_bytes", 0))
            metrics = sol.memory_metrics()
            total_b += int(
                metrics.get(
                    "table_bytes_total", metrics.get("m2l_table_bytes", 0)
                )
            )
            return total_b

        t_fp64 = (
            outer_solver
            if outer_solver is not None
            else _build_taylor("fp64", eff_outer_eps)
        )
        vram_bytes["fp64_bytes"] = _taylor_mem_bytes(t_fp64)

        t_low_map: dict[str, Any] = {}
        inner_vram_total = 0
        for tier in tier_list:
            if inner_solvers is not None and tier in inner_solvers:
                t_lo = inner_solvers[tier]
            else:
                e_lo = (
                    float(inner_eps)
                    if inner_eps is not None
                    else _default_inner_eps(tier, eff_outer_eps)
                )
                t_lo = _build_taylor(tier, e_lo)
            t_low_map[tier] = t_lo
            b_lo = _taylor_mem_bytes(t_lo)
            vram_bytes[f"{tier}_bytes"] = b_lo
            inner_vram_total += b_lo

        vram_bytes["inner_bytes"] = inner_vram_total
        vram_bytes["total_bytes"] = vram_bytes["fp64_bytes"] + inner_vram_total

        qw_host = (
            q_weights.get(queue=queue)
            if _is_cl_array(q_weights)
            else np.asarray(q_weights)
        )

        def _wrap_taylor_k(
            solver: Any, work_dt: np.dtype[Any]
        ) -> Callable[[Any], Any]:
            s_dt = np.dtype(solver.dtype)
            split_complex = bool(
                np.issubdtype(work_dt, np.complexfloating)
                and not getattr(solver, "is_complex", False)
            )
            real_dt = np.dtype(np.float32 if s_dt == np.dtype(np.complex64) else (
                s_dt if not np.issubdtype(s_dt, np.complexfloating) else np.float64
            ))
            qw_s = np.ascontiguousarray(
                qw_host, dtype=(real_dt if split_complex else s_dt)
            )
            use_nc = bool(getattr(solver, "_use_native_c", False)) and not use_dev

            def _unwrap_p(pot_raw: Any) -> Any:
                return (
                    pot_raw[0]
                    if isinstance(pot_raw, np.ndarray) and pot_raw.dtype == object
                    else pot_raw
                )

            if use_nc:

                def _apply_nc(v: Any) -> Any:
                    if split_complex:
                        v_arr = np.asarray(v, dtype=work_dt)
                        sf_r = np.ascontiguousarray(np.real(v_arr), dtype=real_dt)
                        sf_i = np.ascontiguousarray(np.imag(v_arr), dtype=real_dt)
                        pr = np.asarray(
                            _unwrap_p(
                                solver.solve(
                                    sf_r * qw_s, sf_r, canonical_src_weights=True
                                )
                            ),
                            dtype=real_dt,
                        )
                        pi = np.asarray(
                            _unwrap_p(
                                solver.solve(
                                    sf_i * qw_s, sf_i, canonical_src_weights=True
                                )
                            ),
                            dtype=real_dt,
                        )
                        return (pr + 1j * pi).astype(work_dt, copy=False)
                    sf = np.ascontiguousarray(v, dtype=s_dt)
                    sw = sf * qw_s
                    pot = _unwrap_p(
                        solver.solve(sw, sf, canonical_src_weights=True)
                    )
                    return np.asarray(pot, dtype=work_dt)

                return _apply_nc

            import pyopencl.array as cla

            qw_dev = cla.to_device(queue, qw_s)

            def _apply_cl(v: Any) -> Any:
                if split_complex:
                    v_h = (
                        np.asarray(v.get(queue=queue), dtype=work_dt)
                        if _is_cl_array(v)
                        else np.asarray(v, dtype=work_dt)
                    )
                    sf_r = cla.to_device(
                        queue, np.ascontiguousarray(np.real(v_h), dtype=real_dt)
                    )
                    sf_i = cla.to_device(
                        queue, np.ascontiguousarray(np.imag(v_h), dtype=real_dt)
                    )
                    pr_raw = _unwrap_p(
                        solver.solve(
                            sf_r * qw_dev, sf_r, canonical_src_weights=True
                        )
                    )
                    pi_raw = _unwrap_p(
                        solver.solve(
                            sf_i * qw_dev, sf_i, canonical_src_weights=True
                        )
                    )
                    pr_h = (
                        pr_raw.get(queue=queue)
                        if _is_cl_array(pr_raw)
                        else np.asarray(pr_raw)
                    )
                    pi_h = (
                        pi_raw.get(queue=queue)
                        if _is_cl_array(pi_raw)
                        else np.asarray(pi_raw)
                    )
                    out_c = (pr_h + 1j * pi_h).astype(work_dt, copy=False)
                    return cla.to_device(queue, out_c) if use_dev else out_c
                if _is_cl_array(v):
                    sf = v.with_queue(queue).astype(s_dt, queue=queue)
                else:
                    sf = cla.to_device(
                        queue, np.ascontiguousarray(np.asarray(v, dtype=s_dt))
                    )
                sw = sf * qw_dev
                pot_any: Any = _unwrap_p(
                    solver.solve(sw, sf, canonical_src_weights=True)
                )
                if use_dev:
                    if _is_cl_array(pot_any):
                        return (
                            pot_any.with_queue(queue).astype(work_dt, queue=queue)
                            if np.dtype(pot_any.dtype) != work_dt
                            else pot_any
                        )
                    return cla.to_device(
                        queue, np.ascontiguousarray(pot_any, dtype=work_dt)
                    )
                if _is_cl_array(pot_any):
                    return np.asarray(pot_any.get(queue=queue), dtype=work_dt)
                return np.asarray(pot_any, dtype=work_dt)

            return _apply_cl

        contrast_eff = (
            contrast.get(queue=queue)
            if (_is_cl_array(contrast) and not use_dev)
            else contrast
        )
        a_fp64_op = _make_second_kind_op(
            _wrap_taylor_k(t_fp64, outer_dt),
            contrast_eff,
            contrast_side=contrast_side,
            is_device=use_dev,
            queue=queue,
            work_dtype=outer_dt,
        )
        a_low_ops = {}
        for tier, t_lo in t_low_map.items():
            w_dt = _tier_work_dtype(tier, is_complex)
            a_low_ops[tier] = _make_second_kind_op(
                _wrap_taylor_k(t_lo, w_dt),
                contrast_eff,
                contrast_side=contrast_side,
                is_device=use_dev,
                queue=queue,
                work_dtype=w_dt,
            )
    else:
        raise ValueError(
            f"Unknown backend={backend!r}; expected 'vol_box_dmk', 'vol_dmk', "
            "'dmk', 'pde_conforming', 'taylor_m2l', or 'loopty-c'"
        )

    setup_time_s = time.perf_counter() - t_setup0

    rhs_in: Any
    x0_in: Any = x0
    if use_dev and not _is_cl_array(rhs):
        import pyopencl.array as cla

        rhs_in = cla.to_device(
            queue, np.ascontiguousarray(np.asarray(rhs, dtype=outer_dt))
        )
        if x0 is not None and not _is_cl_array(x0):
            x0_in = cla.to_device(
                queue, np.ascontiguousarray(np.asarray(x0, dtype=outer_dt))
            )
    elif not use_dev and _is_cl_array(rhs):
        rhs_in = np.asarray(rhs.get(queue=queue), dtype=outer_dt)
        if x0 is not None and _is_cl_array(x0):
            x0_in = np.asarray(x0.get(queue=queue), dtype=outer_dt)
    else:
        rhs_in = rhs

    if method == "fgmres":
        res = mixed_precision_fgmres(
            a_fp64_op,
            a_low_ops,
            rhs_in,
            x0=x0_in,
            rtol=rtol,
            atol=atol,
            max_outer_iter=max_outer_iter,
            outer_restart=outer_restart,
            inner_precision=tier_list[0],
            inner_rtol=inner_rtol,
            inner_rtol_max=inner_rtol_max,
            inner_tol_schedule=inner_tol_schedule,
            inner_maxiter=inner_maxiter,
            inner_restart=inner_restart,
            verify_true_residual=verify_true_residual,
            queue=queue if use_dev else None,
        )
    else:
        res = mixed_precision_iterative_refinement(
            a_fp64_op,
            a_low_ops,
            rhs_in,
            x0=x0_in,
            rtol=rtol,
            atol=atol,
            max_outer_iter=max_outer_iter,
            inner_precision=tier_list[0],
            inner_rtol=inner_rtol,
            inner_rtol_max=inner_rtol_max,
            inner_tol_schedule=inner_tol_schedule,
            inner_maxiter=inner_maxiter,
            inner_restart=inner_restart,
            queue=queue if use_dev else None,
        )

    res.backend = backend
    res.vram_bytes = vram_bytes
    res.speedup_breakdown["setup_time_s"] = setup_time_s
    res.speedup_breakdown["device_resident"] = use_dev
    res.speedup_breakdown["cpu_backend"] = eff_cpu_backend
    if vram_bytes.get("fp64_bytes", 0) > 0:
        res.speedup_breakdown["vram_overhead_ratio"] = (
            vram_bytes["inner_bytes"] / vram_bytes["fp64_bytes"]
        )
    return res
