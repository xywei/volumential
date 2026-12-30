# SPDX-License-Identifier: MIT
"""Shared precision-adaptive policy, telemetry, and per-box FP16 rescaling.

Layer 0 runtime helper shared across DMK and FMM solvers in ``volumential``.
Provides:

- :class:`PrecisionPolicy`, :class:`DynamicRangeCheck`, and
  :func:`select_precision`: tolerance-driven precision selection mapping
  requested tolerances to verified storage and compute dtypes
  (``tol < 1e-6 -> fp64``, ``1e-6 <= tol < 1e-3 -> fp32``,
  ``tol >= 1e-3 -> fp16_mixed`` with FP32 accumulation), complete with
  dynamic-range / overflow safety guards and automatic fallback to FP32 or
  FP64 when values exceed the FP16 safe envelope.
- :func:`resolve_precision`: maps ``precision in {"auto", "fp64", "fp32",
  "fp16", "fp16_mixed", "mixed"}`` and a target tolerance ``eps`` to a
  concrete :class:`PrecisionReport` (integrating with ``loopty.precision``
  when installed, with deterministic built-in rules).
- :func:`per_box_rescale` and :func:`per_box_unscale`: host per-box rescaled
  IEEE-754 ``float16`` storage with ``float32`` scales that prevents FP16
  overflow and underflow across arbitrary finite dynamic ranges.
- :func:`per_box_rescale_device` and :func:`per_box_unscale_device`:
  device-resident Loopty kernels storing bit-exact IEEE-754 binary16
  ``uint16`` values (2 bytes/element) alongside per-box ``float32`` scales.
- :class:`PrecisionTrace` and :func:`compute_stage_rel_l2`: lightweight
  precision observability and optional stage-by-stage accuracy diagnostics
  against an FP64 reference pass.
"""

from __future__ import annotations

import importlib
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


PrecisionMode = Literal["auto", "fp64", "fp32", "fp16", "fp16_mixed", "mixed"]
ResolvedPrecisionMode = Literal["fp64", "fp32", "fp16", "mixed"]
PrecisionTier = Literal["fp64", "fp32", "fp16_mixed", "mixed"]

#: Valid user-facing precision mode strings.
VALID_PRECISION_MODES: frozenset[str] = frozenset(
    {"auto", "fp64", "fp32", "fp16", "fp16_mixed", "mixed"}
)

#: Threshold below which ``precision="auto"`` selects FP64.
AUTO_FP64_MAX_EPS: float = 1e-6

#: Threshold below which ``precision="auto"`` selects FP32 (else FP16-mixed).
AUTO_FP32_MAX_EPS: float = 1e-3

#: Largest finite IEEE-754 binary16 normal value.
FP16_MAX_NORMAL: float = 65504.0

#: Smallest positive IEEE-754 binary16 normal value (:math:`2^{-14}`).
FP16_MIN_NORMAL: float = 6.103515625e-5

#: Largest finite IEEE-754 binary32 normal value.
FP32_MAX_NORMAL: float = float(np.finfo(np.float32).max)

#: Smallest positive IEEE-754 binary32 normal value.
FP32_MIN_NORMAL: float = float(np.finfo(np.float32).tiny)

#: Lower magnitude below which narrow-precision linear solves rescale inputs.
LINEAR_RESCALE_MIN_ABS: float = 1e-12

#: Upper magnitude above which narrow-precision linear solves rescale inputs.
LINEAR_RESCALE_MAX_ABS: float = 1e12


@dataclass(frozen=True)
class DynamicRangeCheck:
    """Result of evaluating numerical dynamic range against FP16/FP32 envelopes.

    Attributes
    ----------
    max_abs:
        Maximum observed magnitude (``0.0`` for all-zero/empty inputs).
    min_nonzero_abs:
        Smallest positive magnitude (or smallest nonzero box scale for per-box
        checks; ``0.0`` when all values are zero).
    dynamic_range:
        Observed ratio ``max_abs / min_nonzero_abs`` (``1.0`` for constant or
        all-zero inputs).
    fp16_safe:
        Whether the data lies strictly inside the policy's FP16 safe envelope.
    fp32_safe:
        Whether the data lies strictly inside the policy's FP32 safe envelope.
    safety_margin:
        Dimensionless safety margin relative to the tightest FP16 constraint
        (``>= 1.0`` means inside the safe envelope; ``< 1.0`` triggers safe
        fallback).
    reason:
        Short diagnostic tag when ``fp16_safe`` is ``False``, else ``None``.
    """

    max_abs: float
    min_nonzero_abs: float
    dynamic_range: float
    fp16_safe: bool
    fp32_safe: bool
    safety_margin: float
    reason: str | None = None


@dataclass(frozen=True)
class PrecisionPolicy:
    """Tolerance-driven precision selection policy with FP16 overflow guards.

    Maps a target relative tolerance ``tol`` to one of three verified accuracy
    tiers:

    - ``tol < fp64_max_tol`` (default ``1e-6``): ``fp64`` (10--14 digits)
    - ``fp64_max_tol <= tol < fp32_max_tol`` (default ``1e-3``): ``fp32``
      (5--6 digits; FP32 storage and compute)
    - ``tol >= fp32_max_tol``: ``fp16_mixed`` (2--3 digits; IEEE-754 FP16
      table/near-field storage with FP32 accumulation and automatic dynamic
      range/overflow fallback)

    Attributes
    ----------
    fp64_max_tol:
        Strict upper tolerance bound for automatic ``fp64`` selection.
    fp32_max_tol:
        Strict upper tolerance bound for automatic ``fp32`` selection;
        tolerances at or above this threshold select ``fp16_mixed``.
    fp16_max_abs:
        Safe unscaled magnitude ceiling for direct FP16 values (defaults to
        ``32768.0``, half of ``FP16_MAX_NORMAL``).
    fp16_min_normal:
        Safe positive normal floor for direct unscaled FP16 values.
    fp16_max_dynamic_range:
        Maximum safe dynamic range ratio ``max_abs / min_nonzero_abs`` for
        FP16 storage before falling back to FP32.
    fp32_scale_max_abs:
        Safe ceiling for per-box ``float32`` scale factors (well below
        ``FP32_MAX_NORMAL``) to avoid overflow in rescaled FP16 or FP32.
    fp32_scale_min_abs:
        Safe positive floor for per-box ``float32`` scale factors (well above
        ``FP32_MIN_NORMAL``) to avoid underflow to zero.
    use_per_box_rescaling:
        Whether FP16 storage uses per-box ``float32`` rescaling (``True`` by
        default in Volumential's DMK and PDE-conforming solvers).
    allow_fallback:
        Whether exceeding the safe envelope automatically promotes FP16 to
        FP32 (or FP32 to FP64 on FP32 scale overflow/underflow).
    """

    fp64_max_tol: float = AUTO_FP64_MAX_EPS
    fp32_max_tol: float = AUTO_FP32_MAX_EPS
    fp16_max_abs: float = 32768.0
    fp16_min_normal: float = FP16_MIN_NORMAL
    fp16_max_dynamic_range: float = 1e4
    fp32_scale_max_abs: float = 1e34
    fp32_scale_min_abs: float = 1e-34
    use_per_box_rescaling: bool = True
    allow_fallback: bool = True

    def __post_init__(self) -> None:
        """Validate policy thresholds and envelope bounds."""
        for name in (
            "fp64_max_tol",
            "fp32_max_tol",
            "fp16_max_abs",
            "fp16_min_normal",
            "fp16_max_dynamic_range",
            "fp32_scale_max_abs",
            "fp32_scale_min_abs",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {val!r}")
        if self.fp64_max_tol > self.fp32_max_tol:
            raise ValueError(
                f"fp64_max_tol ({self.fp64_max_tol}) must be <= "
                f"fp32_max_tol ({self.fp32_max_tol})"
            )
        if self.fp16_max_abs > FP16_MAX_NORMAL:
            raise ValueError(
                f"fp16_max_abs ({self.fp16_max_abs}) exceeds "
                f"FP16_MAX_NORMAL ({FP16_MAX_NORMAL})"
            )
        if self.fp32_scale_max_abs > FP32_MAX_NORMAL:
            raise ValueError(
                f"fp32_scale_max_abs ({self.fp32_scale_max_abs}) exceeds "
                f"FP32_MAX_NORMAL ({FP32_MAX_NORMAL})"
            )

    def check_dynamic_range(
        self,
        values: np.ndarray | None = None,
        *,
        max_abs: float | None = None,
        min_nonzero_abs: float | None = None,
        dynamic_range: float | None = None,
        per_box: bool | None = None,
    ) -> DynamicRangeCheck:
        """Evaluate whether *values* or scalar bounds fit the FP16/FP32 envelope.

        Parameters
        ----------
        values:
            Optional NumPy array of box or field values to inspect.
        max_abs:
            Optional precomputed maximum magnitude.
        min_nonzero_abs:
            Optional precomputed minimum nonzero magnitude.
        dynamic_range:
            Optional precomputed dynamic range ratio ``max_abs / min_nonzero_abs``.
        per_box:
            Override :attr:`use_per_box_rescaling` for this check.

        Returns
        -------
        DynamicRangeCheck
            Safety verdict, dimensionless safety margin, and fallback reason.
        """
        use_box = self.use_per_box_rescaling if per_box is None else bool(per_box)

        obs_max = 0.0
        obs_min_scale = 0.0
        obs_min_nz = 0.0
        check_dyn_ratio = False
        obs_dyn = 1.0

        if values is not None:
            arr = np.asarray(values)
            if arr.size == 0:
                return DynamicRangeCheck(
                    max_abs=0.0,
                    min_nonzero_abs=0.0,
                    dynamic_range=1.0,
                    fp16_safe=True,
                    fp32_safe=True,
                    safety_margin=float("inf"),
                    reason=None,
                )
            if np.iscomplexobj(arr):
                finite_ok = bool(
                    np.all(np.isfinite(np.real(arr)))
                    and np.all(np.isfinite(np.imag(arr)))
                )
                if not finite_ok:
                    return DynamicRangeCheck(
                        max_abs=float("inf"),
                        min_nonzero_abs=0.0,
                        dynamic_range=float("inf"),
                        fp16_safe=False,
                        fp32_safe=False,
                        safety_margin=0.0,
                        reason="nonfinite_values",
                    )
                abs_arr = np.abs(arr)
            else:
                if not np.all(np.isfinite(arr)):
                    return DynamicRangeCheck(
                        max_abs=float("inf"),
                        min_nonzero_abs=0.0,
                        dynamic_range=float("inf"),
                        fp16_safe=False,
                        fp32_safe=False,
                        safety_margin=0.0,
                        reason="nonfinite_values",
                    )
                abs_arr = np.abs(arr)

            obs_max = float(np.max(abs_arr))
            if obs_max == 0.0:
                return DynamicRangeCheck(
                    max_abs=0.0,
                    min_nonzero_abs=0.0,
                    dynamic_range=1.0,
                    fp16_safe=True,
                    fp32_safe=True,
                    safety_margin=float("inf"),
                    reason=None,
                )

            if use_box and abs_arr.ndim >= 2:
                box_max = np.max(abs_arr.reshape(abs_arr.shape[0], -1), axis=1)
                # Ignore dynamically negligible tail boxes (<= 1e-12 * obs_max)
                # whose zeroing in FP32/FP16 has negligible relative impact,
                # while still detecting globally underflowing inputs (where all
                # boxes are ~obs_max < fp32_scale_min_abs).
                sig_thresh = obs_max * 1e-12
                nz_boxes = box_max[box_max > sig_thresh]
                if nz_boxes.size == 0:
                    nz_boxes = box_max[box_max > 0.0]
                obs_min_scale = float(np.min(nz_boxes)) if nz_boxes.size else obs_max
                obs_min_nz = obs_min_scale
                obs_dyn = obs_max / obs_min_scale if obs_min_scale > 0.0 else 1.0
            else:
                nz = abs_arr[abs_arr > 0.0]
                obs_min_nz = float(np.min(nz)) if nz.size else obs_max
                obs_min_scale = obs_max if use_box else obs_min_nz
                obs_dyn = obs_max / obs_min_nz if obs_min_nz > 0.0 else 1.0
                if not use_box:
                    check_dyn_ratio = True

        if max_abs is not None:
            m_val = float(max_abs)
            if not math.isfinite(m_val) or m_val < 0.0:
                return DynamicRangeCheck(
                    max_abs=float("inf"),
                    min_nonzero_abs=0.0,
                    dynamic_range=float("inf"),
                    fp16_safe=False,
                    fp32_safe=False,
                    safety_margin=0.0,
                    reason="nonfinite_values",
                )
            obs_max = max(obs_max, m_val)
            if obs_min_scale == 0.0 and m_val > 0.0:
                obs_min_scale = m_val

        if min_nonzero_abs is not None:
            mn_val = float(min_nonzero_abs)
            if not math.isfinite(mn_val) or mn_val < 0.0:
                return DynamicRangeCheck(
                    max_abs=obs_max,
                    min_nonzero_abs=0.0,
                    dynamic_range=float("inf"),
                    fp16_safe=False,
                    fp32_safe=False,
                    safety_margin=0.0,
                    reason="nonfinite_values",
                )
            if mn_val > 0.0:
                obs_min_nz = mn_val if obs_min_nz == 0.0 else min(obs_min_nz, mn_val)
                obs_min_scale = (
                    mn_val if obs_min_scale == 0.0 else min(obs_min_scale, mn_val)
                )
                if obs_max > 0.0:
                    obs_dyn = max(obs_dyn, obs_max / obs_min_nz)
                    check_dyn_ratio = True

        if dynamic_range is not None:
            dr_val = float(dynamic_range)
            if not math.isfinite(dr_val) or dr_val < 0.0:
                return DynamicRangeCheck(
                    max_abs=obs_max,
                    min_nonzero_abs=obs_min_nz,
                    dynamic_range=float("inf"),
                    fp16_safe=False,
                    fp32_safe=True,
                    safety_margin=0.0,
                    reason="fp16_dynamic_range_exceeded",
                )
            obs_dyn = max(obs_dyn, dr_val)
            check_dyn_ratio = True

        if obs_max == 0.0 and not check_dyn_ratio:
            return DynamicRangeCheck(
                max_abs=0.0,
                min_nonzero_abs=0.0,
                dynamic_range=1.0,
                fp16_safe=True,
                fp32_safe=True,
                safety_margin=float("inf"),
                reason=None,
            )

        m_f32_hi = (
            self.fp32_scale_max_abs / obs_max if obs_max > 0.0 else float("inf")
        )
        m_f32_lo = (
            obs_min_scale / self.fp32_scale_min_abs
            if obs_min_scale > 0.0
            else float("inf")
        )
        fp32_safe = (m_f32_hi >= 1.0) and (m_f32_lo >= 1.0)

        if not use_box and obs_max > 0.0:
            m_f16_hi = self.fp16_max_abs / obs_max
            m_f16_lo = obs_max / self.fp16_min_normal
        else:
            m_f16_hi = m_f32_hi
            m_f16_lo = m_f32_lo

        m_dyn = (
            self.fp16_max_dynamic_range / obs_dyn
            if (check_dyn_ratio and obs_dyn > 0.0)
            else float("inf")
        )

        safety_margin = min(m_f32_hi, m_f32_lo, m_f16_hi, m_f16_lo, m_dyn)
        reason: str | None = None
        if m_f32_hi < 1.0:
            reason = "fp32_scale_overflow"
        elif m_f32_lo < 1.0:
            reason = "fp32_scale_underflow"
        elif not use_box and m_f16_hi < 1.0:
            reason = "fp16_unscaled_overflow"
        elif not use_box and m_f16_lo < 1.0:
            reason = "fp16_unscaled_underflow"
        elif m_dyn < 1.0:
            reason = "fp16_dynamic_range_exceeded"

        fp16_safe = fp32_safe and (reason is None)
        return DynamicRangeCheck(
            max_abs=obs_max,
            min_nonzero_abs=obs_min_nz,
            dynamic_range=obs_dyn,
            fp16_safe=fp16_safe,
            fp32_safe=fp32_safe,
            safety_margin=safety_margin,
            reason=reason,
        )

    def select(
        self,
        tol: float | None = None,
        *,
        precision: PrecisionMode | str | None = "auto",
        has_fp16: bool = True,
        dtype: np.dtype | type | None = None,
        is_complex: bool = False,
        values: np.ndarray | None = None,
        max_abs: float | None = None,
        min_nonzero_abs: float | None = None,
        dynamic_range: float | None = None,
        per_box: bool | None = None,
    ) -> PrecisionReport:
        """Select a verified :class:`PrecisionReport` using this policy."""
        return resolve_precision(
            precision,
            eps=tol,
            has_fp16=has_fp16,
            dtype=dtype,
            is_complex=is_complex,
            policy=self,
            values=values,
            max_abs=max_abs,
            min_nonzero_abs=min_nonzero_abs,
            dynamic_range=dynamic_range,
            per_box=per_box,
        )


#: Default repository-wide tolerance-driven precision policy.
DEFAULT_PRECISION_POLICY: PrecisionPolicy = PrecisionPolicy()


@dataclass(frozen=True)
class PrecisionReport:
    """Resolved precision configuration and per-stage dtype map for a solver.

    Attributes
    ----------
    requested:
        User-requested precision mode (``"auto"``, ``"fp64"``, ``"fp32"``,
        ``"fp16"``, ``"fp16_mixed"``, or ``"mixed"``).
    resolved:
        Concrete runtime precision mode (``"fp64"``, ``"fp32"``, ``"fp16"``,
        or ``"mixed"``).
    work_real_dtype:
        Primary real floating-point working dtype (``float64`` or ``float32``).
    work_complex_dtype:
        Primary complex working dtype (``complex128`` or ``complex64``).
    storage_dtype:
        Persistent box/proxy/table storage dtype (``float64``, ``float32``,
        or ``float16`` for per-box rescaled 2-byte storage).
    vram_ratio_vs_fp64:
        Estimated ratio of persistent expansion/storage VRAM relative to FP64.
    stage_dtypes:
        Mapping from solver stage name to its active dtype description.
    eps:
        Optional target accuracy tolerance used when resolving ``"auto"``.
    source:
        Origin of the precision selection (``"explicit"``, ``"loopty"``,
        ``"builtin_rule"``, ``"fallback_no_fp16"``, or
        ``"fallback_dynamic_range"``).
    dynamic_range_safety_margin:
        Optional dimensionless margin relative to the FP16/FP32 safe envelope
        (``>= 1.0`` inside envelope; ``< 1.0`` when fallback triggered).
    fallback_reason:
        Optional explanation if precision was promoted automatically (for
        example ``"fp16_dynamic_range_exceeded"``, ``"fp32_scale_overflow"``,
        or ``"device_no_fp16"``).
    """

    requested: PrecisionMode
    resolved: ResolvedPrecisionMode
    work_real_dtype: np.dtype
    work_complex_dtype: np.dtype
    storage_dtype: np.dtype
    vram_ratio_vs_fp64: float
    stage_dtypes: dict[str, str]
    eps: float | None = None
    source: str = "explicit"
    dynamic_range_safety_margin: float | None = None
    fallback_reason: str | None = None

    @property
    def tier(self) -> PrecisionTier:
        """Canonical user-facing precision tier (``"fp16_mixed"`` for FP16+FP32)."""
        if self.resolved == "fp16":
            return "fp16_mixed"
        return self.resolved

    @property
    def requested_tol(self) -> float | None:
        """Target tolerance associated with this precision selection."""
        return self.eps

    @property
    def vram_savings_vs_fp64(self) -> float:
        """Estimated fractional VRAM reduction vs FP64 (``1 - ratio``)."""
        return max(0.0, 1.0 - float(self.vram_ratio_vs_fp64))

    @property
    def table_dtype(self) -> str:
        """Active storage dtype name for near-field tables and persistent proxies."""
        return self.stage_dtypes.get("storage", self.storage_dtype.name)

    @property
    def near_field_dtype(self) -> str:
        """Active compute/accumulation dtype name for near-field List 1 stages."""
        return self.stage_dtypes.get(
            "list1", self.stage_dtypes.get("local", self.work_real_dtype.name)
        )

    @property
    def far_field_dtype(self) -> str:
        """Active compute dtype name for far-field / plane-wave stages."""
        return self.stage_dtypes.get(
            "p2m", self.stage_dtypes.get("upward", self.work_real_dtype.name)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this precision report."""
        return {
            "requested": self.requested,
            "resolved": self.resolved,
            "tier": self.tier,
            "requested_tol": self.eps,
            "work_real_dtype": self.work_real_dtype.name,
            "work_complex_dtype": self.work_complex_dtype.name,
            "storage_dtype": self.storage_dtype.name,
            "table_dtype": self.table_dtype,
            "near_field_dtype": self.near_field_dtype,
            "far_field_dtype": self.far_field_dtype,
            "vram_ratio_vs_fp64": float(self.vram_ratio_vs_fp64),
            "vram_savings_vs_fp64": self.vram_savings_vs_fp64,
            "dynamic_range_safety_margin": self.dynamic_range_safety_margin,
            "fallback_reason": self.fallback_reason,
            "source": self.source,
            "stage_dtypes": dict(self.stage_dtypes),
        }


@dataclass(frozen=True)
class PrecisionStageError:
    """Single stage accuracy diagnostic comparing a solver pass to FP64."""

    stage: str
    dtype: str
    rel_l2_vs_fp64: float
    max_abs_vs_fp64: float
    ref_l2_norm: float


@dataclass
class PrecisionTrace:
    """Lightweight precision observability and optional stage error telemetry.

    Exposes selected precision tier, requested tolerance, table / near-field /
    far-field dtypes, measured or estimated VRAM savings versus FP64,
    dynamic-range safety margin, any automatic fallback reason, and optional
    per-stage accuracy comparisons against FP64 when ``trace_precision=True``.
    """

    report: PrecisionReport
    stages: list[PrecisionStageError] = field(default_factory=list)
    table_bytes: int | None = None
    fp64_table_bytes: int | None = None
    dynamic_range_safety_margin: float | None = None
    fallback_reason: str | None = None

    @property
    def tier(self) -> PrecisionTier:
        """Selected tier (``fp64``, ``fp32``, ``fp16_mixed``, or ``mixed``)."""
        return self.report.tier

    @property
    def requested_tol(self) -> float | None:
        """Requested accuracy tolerance, if any."""
        return self.report.eps

    @property
    def table_dtype(self) -> str:
        """Storage dtype used for persistent tables or proxy buffers."""
        return self.report.table_dtype

    @property
    def near_field_dtype(self) -> str:
        """Compute/accumulation dtype used for near-field List 1 evaluation."""
        return self.report.near_field_dtype

    @property
    def far_field_dtype(self) -> str:
        """Compute dtype used for far-field stages."""
        return self.report.far_field_dtype

    @property
    def vram_savings_vs_fp64(self) -> float:
        """Fractional VRAM savings vs FP64 (exact when byte counts are set)."""
        if (
            self.table_bytes is not None
            and self.fp64_table_bytes is not None
            and self.fp64_table_bytes > 0
        ):
            ratio = float(self.table_bytes) / float(self.fp64_table_bytes)
            return max(0.0, 1.0 - ratio)
        return self.report.vram_savings_vs_fp64

    @property
    def effective_safety_margin(self) -> float | None:
        """Observed dynamic-range safety margin (trace override or report value)."""
        if self.dynamic_range_safety_margin is not None:
            return self.dynamic_range_safety_margin
        return self.report.dynamic_range_safety_margin

    @property
    def effective_fallback_reason(self) -> str | None:
        """Automatic fallback reason, if a precision fallback occurred."""
        if self.fallback_reason is not None:
            return self.fallback_reason
        return self.report.fallback_reason

    def as_dict(self) -> dict[str, dict[str, Any]]:
        """Return a JSON-friendly dictionary keyed by stage name."""
        return {
            st.stage: {
                "dtype": st.dtype,
                "rel_l2_vs_fp64": st.rel_l2_vs_fp64,
                "max_abs_vs_fp64": st.max_abs_vs_fp64,
                "ref_l2_norm": st.ref_l2_norm,
            }
            for st in self.stages
        }

    def summary(self) -> dict[str, Any]:
        """Return a complete JSON-serializable precision observability summary."""
        return {
            "tier": self.tier,
            "requested": self.report.requested,
            "resolved": self.report.resolved,
            "requested_tol": self.requested_tol,
            "table_dtype": self.table_dtype,
            "near_field_dtype": self.near_field_dtype,
            "far_field_dtype": self.far_field_dtype,
            "table_bytes": self.table_bytes,
            "fp64_table_bytes": self.fp64_table_bytes,
            "vram_savings_vs_fp64": self.vram_savings_vs_fp64,
            "dynamic_range_safety_margin": self.effective_safety_margin,
            "fallback_reason": self.effective_fallback_reason,
            "source": self.report.source,
            "stages": self.as_dict(),
        }


#: OpenCL bitmask constant for CPU devices (``CL_DEVICE_TYPE_CPU``).
_CL_DEVICE_TYPE_CPU: int = 1 << 1

#: OpenCL bitmask constant for GPU devices (``CL_DEVICE_TYPE_GPU``).
_CL_DEVICE_TYPE_GPU: int = 1 << 2


def device_supports_fp16(cl_device: Any) -> bool:
    """Return ``True`` if *cl_device* supports FP16 storage/emulation.

    Because :func:`per_box_pack_fp16` and :func:`per_box_unpack_fp16` operate
    on portable ``uint16`` IEEE-754 binary16 bit patterns using standard
    ``float32`` arithmetic, per-box rescaled FP16 storage works on every
    OpenCL device regardless of whether native ``cl_khr_fp16`` arithmetic is
    advertised.  This helper still reports ``True`` for valid OpenCL devices
    (and ``True`` when *cl_device* is ``None``).
    """
    _ = cl_device
    return True


def device_is_cpu(cl_device: Any, *, backend: str = "opencl") -> bool:
    """Return ``True`` when *backend* / *cl_device* targets a CPU runtime.

    Matches both ``backend="loopty-c"`` and OpenCL CPU devices (for example
    PoCL CPU or Intel CPU OpenCL) without importing ``pyopencl`` at runtime.
    """
    if str(backend).strip().lower() == "loopty-c":
        return True
    if cl_device is None:
        return False
    dev_type = getattr(cl_device, "type", None)
    if dev_type is None:
        return False
    try:
        t_int = int(dev_type)
    except (TypeError, ValueError):
        return False
    return bool(t_int & _CL_DEVICE_TYPE_CPU) and not bool(
        t_int & _CL_DEVICE_TYPE_GPU
    )


def device_has_native_fp16(
    cl_device: Any, *, backend: str = "opencl"
) -> bool:
    """Return ``True`` when *cl_device* should allow automatic FP16 selection.

    CPU backends (both ``backend="loopty-c"`` and OpenCL CPU runtimes) emulate
    IEEE-754 binary16 storage in software on top of ``float32``, which is both
    slower and less accurate than ``float32``.  Automatic precision selection
    (``precision="auto"``) therefore skips FP16 on CPUs while keeping explicit
    ``precision="fp16_mixed"`` available via :func:`device_supports_fp16`.
    """
    if device_is_cpu(cl_device, backend=backend):
        return False
    return device_supports_fp16(cl_device)


def _normalize_external_precision_name(raw: Any) -> ResolvedPrecisionMode | None:
    """Normalize a precision label from ``loopty.precision`` if recognized."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        for key in ("precision", "mode", "dtype", "name"):
            if key in raw:
                return _normalize_external_precision_name(raw[key])
        return None
    if hasattr(raw, "precision"):
        return _normalize_external_precision_name(raw.precision)
    if hasattr(raw, "name") and not isinstance(raw, type):
        text = str(raw.name).strip().lower()
    else:
        text = str(raw).strip().lower()
    mapping: dict[str, ResolvedPrecisionMode] = {
        "fp64": "fp64",
        "float64": "fp64",
        "double": "fp64",
        "binary64": "fp64",
        "fp32": "fp32",
        "float32": "fp32",
        "single": "fp32",
        "binary32": "fp32",
        "fp16": "fp16",
        "fp16_mixed": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "binary16": "fp16",
        "mixed": "mixed",
    }
    return mapping.get(text)


def _try_external_auto_precision(
    eps: float, *, has_fp16: bool
) -> tuple[ResolvedPrecisionMode, str] | None:
    """Query optional ``loopty.precision`` if installed."""
    candidates: tuple[tuple[str, str, str], ...] = (
        ("loopty.verify.precision", "recommend_precision", "loopty"),
        ("loopty.verify.precision", "select_minimal_precision", "loopty"),
    )
    for mod_name, fn_name, tag in candidates:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        fn = getattr(mod, fn_name, None)
        if not callable(fn):
            continue
        try:
            res = fn(eps)
        except Exception:
            continue
        norm = _normalize_external_precision_name(res)
        if norm is not None:
            if norm == "fp16" and not has_fp16:
                return ("fp32", tag)
            return (norm, tag)
    return None


_PRECISION_SPECS: dict[
    ResolvedPrecisionMode, tuple[np.dtype, np.dtype, np.dtype, float]
] = {
    "fp64": (np.dtype("f8"), np.dtype("c16"), np.dtype("f8"), 1.0),
    "fp32": (np.dtype("f4"), np.dtype("c8"), np.dtype("f4"), 0.5),
    "fp16": (np.dtype("f4"), np.dtype("c8"), np.dtype("f2"), 0.25),
    "mixed": (np.dtype("f4"), np.dtype("c8"), np.dtype("f4"), 0.55),
}


def _build_stage_dtypes(
    resolved: ResolvedPrecisionMode, *, is_complex: bool
) -> dict[str, str]:
    """Build the canonical per-stage dtype map for *resolved*."""
    if resolved == "fp64":
        far_s = near_s = "complex128" if is_complex else "float64"
        pw_s, storage_s = "complex128", far_s
    elif resolved == "fp32":
        far_s = near_s = "complex64" if is_complex else "float32"
        pw_s, storage_s = "complex64", far_s
    elif resolved == "fp16":
        far_s = near_s = "complex64" if is_complex else "float32"
        pw_s, storage_s = "complex64", "float16"
    else:
        far_s = "complex64" if is_complex else "float32"
        near_s = "complex128" if is_complex else "float64"
        pw_s, storage_s = "complex64", far_s
    return {
        "geometry": "float64",
        "tables": "float64",
        "storage": storage_s,
        "p2proxy": far_s,
        "upward": far_s,
        "p2pw": pw_s,
        "pw_translate": pw_s,
        "pw2p": pw_s,
        "downward": far_s,
        "proxy2p": far_s,
        "local": near_s,
        "output_accum": near_s,
    }


def resolve_precision(
    precision: PrecisionMode | str | None = "fp64",
    *,
    eps: float | None = None,
    has_fp16: bool = True,
    dtype: np.dtype | type | None = None,
    is_complex: bool = False,
    policy: PrecisionPolicy | None = None,
    values: np.ndarray | None = None,
    max_abs: float | None = None,
    min_nonzero_abs: float | None = None,
    dynamic_range: float | None = None,
    per_box: bool | None = None,
    warn_on_tol_floor: bool = True,
) -> PrecisionReport:
    """Resolve a precision mode into a concrete :class:`PrecisionReport`.

    Parameters
    ----------
    precision:
        Requested mode: ``"fp64"`` (default), ``"fp32"``, ``"fp16"``,
        ``"fp16_mixed"``, ``"mixed"``, ``"auto"``, or ``None`` (which infers
        ``"fp32"`` when *dtype* is ``np.float32`` / ``np.complex64`` and
        ``"fp64"`` otherwise).
    eps:
        Target accuracy tolerance used when ``precision="auto"``:
        ``eps < 1e-6 -> "fp64"``, ``1e-6 <= eps < 1e-3 -> "fp32"``,
        ``eps >= 1e-3 -> "fp16"`` (tier ``"fp16_mixed"``; falls back to
        ``"fp32"`` if ``has_fp16=False`` or dynamic range exceeds the FP16
        safe envelope).
    has_fp16:
        Whether FP16 storage is enabled on the target device.
    dtype:
        Optional legacy ``dtype`` argument (``np.float64`` or ``np.float32``)
        honored when ``precision is None``.
    is_complex:
        Whether the PDE kernel itself is complex-valued.
    policy:
        Optional :class:`PrecisionPolicy` overriding tolerance thresholds and
        dynamic-range / overflow guard bounds.
    values:
        Optional array whose dynamic range is verified against the policy's
        FP16/FP32 safe envelope.
    max_abs:
        Optional precomputed maximum magnitude for dynamic-range guarding.
    min_nonzero_abs:
        Optional precomputed minimum nonzero magnitude for dynamic-range guarding.
    dynamic_range:
        Optional precomputed dynamic range ratio ``max_abs / min_nonzero_abs``.
    per_box:
        Override :attr:`PrecisionPolicy.use_per_box_rescaling` for the guard.

    Returns
    -------
    PrecisionReport
        Resolved working/storage dtypes, VRAM ratio, per-stage dtype map,
        dynamic-range safety margin, and any automatic fallback reason.
    """
    pol = DEFAULT_PRECISION_POLICY if policy is None else policy
    if precision is None:
        if dtype is not None and np.dtype(dtype) in (
            np.dtype(np.float32),
            np.dtype(np.complex64),
        ):
            req_mode: PrecisionMode = "fp32"
        else:
            req_mode = "fp64"
    else:
        if not isinstance(precision, str) or precision not in VALID_PRECISION_MODES:
            raise ValueError(
                f"unknown precision={precision!r}; expected one of "
                f"{sorted(VALID_PRECISION_MODES)}"
            )
        req_mode = precision  # type: ignore[assignment]

    source = "explicit"
    fallback_reason: str | None = None
    if req_mode == "auto":
        if eps is None:
            resolved: ResolvedPrecisionMode = "fp64"
            source = "builtin_rule"
        else:
            eps_val = float(eps)
            if not np.isfinite(eps_val) or eps_val <= 0.0:
                raise ValueError(f"eps must be positive and finite, got {eps!r}")
            ext = (
                _try_external_auto_precision(eps_val, has_fp16=has_fp16)
                if policy is None
                else None
            )
            if ext is not None:
                resolved, source = ext
                if (
                    resolved == "fp32"
                    and not has_fp16
                    and eps_val >= pol.fp32_max_tol
                ):
                    fallback_reason = "device_no_fp16"
            elif eps_val < pol.fp64_max_tol:
                resolved = "fp64"
                source = "builtin_rule"
            elif eps_val < pol.fp32_max_tol:
                resolved = "fp32"
                source = "builtin_rule"
            elif has_fp16:
                resolved = "fp16"
                source = "builtin_rule"
            else:
                resolved = "fp32"
                source = "builtin_rule"
                fallback_reason = "device_no_fp16"
    elif req_mode in ("fp16", "fp16_mixed"):
        if not has_fp16:
            resolved = "fp32"
            source, fallback_reason = "fallback_no_fp16", "device_no_fp16"
        elif eps is not None and float(eps) < pol.fp32_max_tol:
            eps_val = float(eps)
            if pol.allow_fallback:
                resolved = "fp64" if eps_val < pol.fp64_max_tol else "fp32"
                source = "fallback_tol_floor"
                fallback_reason = "fp16_tol_below_floor"
                tail = f"; promoting precision to {resolved!r} to satisfy tol."
            else:
                resolved = "fp16"
                tail = " and allow_fallback=False; accuracy may not reach tol."
            if warn_on_tol_floor:
                warnings.warn(
                    f"Requested precision={req_mode!r} with tol={eps_val:.3g} "
                    f"below the binary16 precision floor (~{pol.fp32_max_tol:.3g}, "
                    f"u_16 ~= 4.9e-4){tail}",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            resolved = "fp16"
    else:
        resolved = req_mode

    safety_margin: float | None = None
    has_range_inputs = (
        values is not None
        or max_abs is not None
        or min_nonzero_abs is not None
        or dynamic_range is not None
    )
    if has_range_inputs:
        dr_check = pol.check_dynamic_range(
            values,
            max_abs=max_abs,
            min_nonzero_abs=min_nonzero_abs,
            dynamic_range=dynamic_range,
            per_box=per_box,
        )
        safety_margin = dr_check.safety_margin
        if pol.allow_fallback:
            if resolved == "fp16" and not dr_check.fp16_safe:
                resolved = "fp32" if dr_check.fp32_safe else "fp64"
                source = "fallback_dynamic_range"
                fallback_reason = dr_check.reason or "fp16_dynamic_range_exceeded"
            elif resolved in ("fp32", "mixed") and not dr_check.fp32_safe:
                resolved = "fp64"
                source = "fallback_dynamic_range"
                fallback_reason = dr_check.reason or "fp32_scale_overflow"

    work_real, work_cplx, stor_dt, vram_ratio = _PRECISION_SPECS[resolved]

    return PrecisionReport(
        requested=req_mode,
        resolved=resolved,
        work_real_dtype=work_real,
        work_complex_dtype=work_cplx,
        storage_dtype=stor_dt,
        vram_ratio_vs_fp64=vram_ratio,
        stage_dtypes=_build_stage_dtypes(resolved, is_complex=is_complex),
        eps=None if eps is None else float(eps),
        source=source,
        dynamic_range_safety_margin=safety_margin,
        fallback_reason=fallback_reason,
    )


def select_precision(
    tol: float | None = None,
    *,
    precision: PrecisionMode | str | None = "auto",
    policy: PrecisionPolicy | None = None,
    has_fp16: bool = True,
    dtype: np.dtype | type | None = None,
    is_complex: bool = False,
    values: np.ndarray | None = None,
    max_abs: float | None = None,
    min_nonzero_abs: float | None = None,
    dynamic_range: float | None = None,
    per_box: bool | None = None,
    warn_on_tol_floor: bool = True,
) -> PrecisionReport:
    """Select verified precision dtypes for target accuracy tolerance *tol*.

    Convenience entry point to :class:`PrecisionPolicy` / :func:`resolve_precision`
    defaulting to ``precision="auto"`` so callers can simply pass a target
    tolerance (for example ``select_precision(1e-5)`` or
    ``select_precision(1e-2, values=rho)``).

    Parameters
    ----------
    tol:
        Target relative error tolerance (``tol < 1e-6 -> fp64``,
        ``1e-6 <= tol < 1e-3 -> fp32``, ``tol >= 1e-3 -> fp16_mixed``).
    precision:
        Requested mode (default ``"auto"``).
    policy:
        Optional :class:`PrecisionPolicy` instance (defaults to
        :data:`DEFAULT_PRECISION_POLICY`).
    has_fp16:
        Whether FP16 storage is available on the target device.
    dtype:
        Optional legacy fallback dtype when ``precision is None``.
    is_complex:
        Whether the target operator is complex-valued.
    values:
        Optional array inspected by the dynamic-range / overflow guard.
    max_abs:
        Optional precomputed maximum magnitude.
    min_nonzero_abs:
        Optional precomputed minimum nonzero magnitude.
    dynamic_range:
        Optional precomputed dynamic range ratio ``max_abs / min_nonzero_abs``.
    per_box:
        Override :attr:`PrecisionPolicy.use_per_box_rescaling` for this call.

    Returns
    -------
    PrecisionReport
        Resolved precision report with ``tier``, dtypes, VRAM savings,
        safety margin, and fallback diagnostics.
    """
    pol = DEFAULT_PRECISION_POLICY if policy is None else policy
    return pol.select(
        tol,
        precision=precision,
        has_fp16=has_fp16,
        dtype=dtype,
        is_complex=is_complex,
        values=values,
        max_abs=max_abs,
        min_nonzero_abs=min_nonzero_abs,
        dynamic_range=dynamic_range,
        per_box=per_box,
    )


def per_box_rescale(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rescale each box of *arr* into ``[-1, 1]`` and store as ``np.float16``.

    Parameters
    ----------
    arr:
        Real-valued NumPy array of shape ``(n_boxes, *box_shape)`` with
        ``ndim >= 2``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(scaled_f16, scales_f32)`` where ``scaled_f16`` has shape
        ``arr.shape`` and dtype ``np.float16``, and ``scales_f32`` has shape
        ``(n_boxes,)`` and dtype ``np.float32`` holding per-box absmax values
        (``0.0`` for identically zero boxes).
    """
    a = np.asarray(arr)
    if a.ndim < 2:
        raise ValueError(
            f"per_box_rescale expects shape (n_boxes, *box_shape), got {a.shape}"
        )
    if np.iscomplexobj(a):
        raise TypeError("per_box_rescale requires a real-valued array")
    n_boxes = int(a.shape[0])
    if n_boxes == 0 or a.size == 0:
        return (
            np.empty(a.shape, dtype=np.float16),
            np.zeros((n_boxes,), dtype=np.float32),
        )
    flat = a.reshape(n_boxes, -1)
    scales_f64 = np.max(np.abs(flat), axis=1).astype(np.float64, copy=False)
    scales_f32 = scales_f64.astype(np.float32)
    safe_scales = np.where(scales_f64 > 0.0, scales_f64, 1.0)
    normalized = flat.astype(np.float64, copy=False) / safe_scales[:, None]
    normalized = np.where(scales_f64[:, None] > 0.0, normalized, 0.0)
    scaled_f16 = np.ascontiguousarray(
        normalized.reshape(a.shape).astype(np.float16)
    )
    return scaled_f16, np.ascontiguousarray(scales_f32)


def per_box_unscale(
    scaled_f16: np.ndarray,
    scales_f32: np.ndarray,
    *,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Reconstruct a box array from ``(scaled_f16, scales_f32)`` in *out_dtype*."""
    q = np.asarray(scaled_f16)
    sc = np.asarray(scales_f32, dtype=np.float32).ravel()
    if q.ndim < 2:
        raise ValueError(
            f"per_box_unscale expects shape (n_boxes, *box_shape), got {q.shape}"
        )
    if sc.size != q.shape[0]:
        raise ValueError(
            f"scales length {sc.size} does not match n_boxes={q.shape[0]}"
        )
    dt = np.dtype(out_dtype)
    if q.size == 0:
        return np.empty(q.shape, dtype=dt)
    bcast = (sc.size,) + (1,) * (q.ndim - 1)
    return np.ascontiguousarray(q.astype(dt) * sc.astype(dt).reshape(bcast))


def per_box_rescale_device(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array | np.ndarray,
    *,
    out_bits_dev: pyopencl.array.Array | None = None,
    scales_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]:
    """Per-box rescale a device box array into binary16 ``uint16`` storage."""
    from volumential._runtime.tensor_ops import per_box_pack_fp16

    return per_box_pack_fp16(
        queue,
        x_dev,
        out_bits_dev=out_bits_dev,
        scales_dev=scales_dev,
        transform=transform,
        wait_for=wait_for,
        allocator=allocator,
    )


def per_box_unscale_device(
    queue: cl.CommandQueue,
    bits_dev: pyopencl.array.Array | np.ndarray,
    scales_dev: pyopencl.array.Array | np.ndarray,
    *,
    out_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Unpack per-box binary16 ``uint16`` device storage back to ``float32``."""
    from volumential._runtime.tensor_ops import per_box_unpack_fp16

    return per_box_unpack_fp16(
        queue,
        bits_dev,
        scales_dev,
        out_dev=out_dev,
        accumulate=accumulate,
        transform=transform,
        wait_for=wait_for,
        allocator=allocator,
    )


def fp16_compressed_table_safe(
    tol: float,
    *,
    quad_order: int | None,
    dim: int = 3,
    pde_conforming: bool = True,
    vh_2_to_inf: float | None = None,
) -> bool:
    """Return ``True`` when compressed-table FP16 modal rounding meets *tol*.

    In PDE-conforming solvers (2D, 3D, and higher dimensions), storing modal
    table factors in IEEE-754 binary16 introduces modal roundoff
    :math:`u_{16} = 2^{-11}` that is amplified on nodal reconstruction by the
    harmonic target basis norm :math:`\\|V_H\\|_{2\\to\\infty}`:

    - In 2D, :math:`\\|V_H\\|_{2\\to\\infty} \\approx 0.28\\,q^2` (growing from
      ~63 at ``q = 15`` to ~155 at ``q = 24``), causing compressed-table and
      leaf-density FP16 pointwise errors to exceed coarse tolerances such as
      ``1e-3`` for ``q >= 15``.
    - In 3D, :math:`\\|V_H\\|_{2\\to\\infty} \\approx 0.15\\,q^3` (growing from
      ~200 at ``q = 11``), threatening coarse tolerances for ``q >= 11``.
    - In higher dimensions ``d > 3``, the conservative estimate
      :math:`0.15\\,q^d` applies for ``q >= 11``.

    When *vh_2_to_inf* is provided, it is combined with the order-based
    criterion so custom higher-degree harmonic bases are guarded as well.
    Compressed modal tables and leaf data stay in ``float32`` (or ``fp64``)
    whenever ``tol <= 2 * amp * u_16``.
    """
    if not pde_conforming:
        return True
    d = int(dim)
    if d < 2:
        return True
    if d == 2:
        q_min = 15
        amp_onset = 60.0
    else:
        q_min = 11
        amp_onset = 190.0

    u_fp16 = 0.5 * float(np.finfo(np.float16).eps)
    vh_norm = None if vh_2_to_inf is None else float(vh_2_to_inf)

    if quad_order is None:
        if vh_norm is None or vh_norm < amp_onset:
            return True
        return float(tol) > 2.0 * vh_norm * u_fp16

    q_i = int(quad_order)
    amp_est = (
        0.28 * float(q_i**2) if d == 2 else 0.15 * float(q_i**d)
    )
    if q_i < q_min:
        if vh_norm is None or vh_norm < amp_onset:
            return True
        eff_amp = vh_norm
    else:
        eff_amp = amp_est if vh_norm is None else max(amp_est, vh_norm)
    fp16_nodal_floor = eff_amp * u_fp16
    return float(tol) > 2.0 * fp16_nodal_floor


def auto_precision_tol_for_quad_order(
    tol: float,
    *,
    quad_order: int | None,
    dim: int = 3,
    pde_conforming: bool = True,
    fp64_max_tol: float = AUTO_FP64_MAX_EPS,
    fp32_max_tol: float = AUTO_FP32_MAX_EPS,
) -> float:
    """Tighten auto-precision *tol* when high-order basis conditioning prevents
    narrow precision (``fp32`` or ``fp16_mixed``) from meeting *tol*.

    In PDE-conforming solvers, the :math:`L^2(w)`-orthonormal harmonic target
    basis :math:`V_H` amplifies modal rounding errors on nodal reconstruction
    by :math:`\\|V_H\\|_{2\\to\\infty}` (:math:`\\approx 0.28\\,q^2` in 2D and
    :math:`\\approx 0.15\\,q^3` in 3D):

    - In 3D (and ``dim >= 3``) for ``quad_order >= 14``, ``float32`` unit
      roundoff (:math:`u_{32} = 2^{-24}`) is amplified to
      :math:`\\sim 2.5\\times 10^{-5}` at ``q = 14`` and
      :math:`\\sim 3.8\\times 10^{-5}` at ``q = 16``.  When *tol* lies within a
      ``2x`` safety margin of that floor, returns a tolerance below
      *fp64_max_tol* so ``precision="auto"`` promotes to ``fp64``.
    - For ``quad_order >= 17`` in 2D and ``quad_order >= 11`` in 3D+,
      ``float16`` unit roundoff (:math:`u_{16} = 2^{-11}`) on compressed modal
      factors is similarly amplified past coarse tolerances such as ``1e-3``.
      When ``tol >= fp32_max_tol`` and :func:`fp16_compressed_table_safe` is
      ``False``, returns a tolerance strictly below *fp32_max_tol* so
      ``precision="auto"`` promotes to ``fp32`` on all devices (including GPUs).
    """
    tol_f = float(tol)
    d = int(dim)
    if not pde_conforming or quad_order is None or d < 2:
        return tol_f
    q_i = int(quad_order)
    if d >= 3 and q_i >= 14:
        u_fp32 = 0.5 * float(np.finfo(np.float32).eps)
        fp32_nodal_floor = 0.15 * float(q_i**d) * u_fp32
        if tol_f <= 2.0 * fp32_nodal_floor:
            return min(tol_f, 0.5 * float(fp64_max_tol))
    if tol_f >= float(fp32_max_tol) and not fp16_compressed_table_safe(
        tol_f, quad_order=q_i, dim=d, pde_conforming=pde_conforming
    ):
        return min(tol_f, 0.5 * float(fp32_max_tol))
    return tol_f


def check_geometry_fp32_safe(
    root_extent: float,
    *,
    dim: int,
    min_level: int = 0,
    max_level: int = 0,
    policy: PrecisionPolicy = DEFAULT_PRECISION_POLICY,
) -> DynamicRangeCheck:
    """Verify whether leaf box volumes and inverse volumes fit safely in FP32.

    Narrow-precision solvers cast leaf box volumes :math:`b_\\ell^d` and
    inverse volumes :math:`b_\\ell^{-d}` (along with quadrature weights and
    near-field scaling powers) to ``float32``.  On extreme domain extents such
    as ``root_extent = 1e-12`` in 3D, :math:`b_\\ell^{-3}` exceeds
    ``float32.max`` and produces ``inf`` / ``NaN`` unless precision is promoted
    to ``fp64``.
    """
    ext = abs(float(root_extent))
    d = max(int(dim), 1)
    lo_lev = max(int(min_level), 0)
    hi_lev = max(int(max_level), lo_lev)
    if not math.isfinite(ext) or ext <= 0.0:
        return DynamicRangeCheck(
            max_abs=float("inf"),
            min_nonzero_abs=0.0,
            dynamic_range=float("inf"),
            fp16_safe=False,
            fp32_safe=False,
            safety_margin=0.0,
            reason="nonfinite_geometry_extent",
        )

    b_max = ext * (0.5**lo_lev)
    b_min = ext * (0.5**hi_lev)
    vol_max = b_max**d
    vol_min = b_min**d
    inv_vol_max = (1.0 / vol_min) if vol_min > 0.0 else float("inf")
    inv_vol_min = (
        (1.0 / vol_max) if math.isfinite(vol_max) and vol_max > 0.0 else 0.0
    )

    inv_b_min = (1.0 / b_min) if b_min > 0.0 else float("inf")
    inv_b_max = (1.0 / b_max) if math.isfinite(b_max) and b_max > 0.0 else 0.0
    obs_max = max(vol_max, inv_vol_max, b_max, inv_b_min)
    obs_min = min(vol_min, inv_vol_min, b_min, inv_b_max)
    dyn = (
        (obs_max / obs_min)
        if (math.isfinite(obs_max) and obs_min > 0.0)
        else float("inf")
    )

    hi_lim = float(policy.fp32_scale_max_abs)
    lo_lim = float(policy.fp32_scale_min_abs)
    m_hi = hi_lim / obs_max if obs_max > 0.0 else float("inf")
    m_lo = obs_min / lo_lim if obs_min > 0.0 else 0.0
    margin = min(m_hi, m_lo)
    fp32_safe = (m_hi >= 1.0) and (m_lo >= 1.0)
    reason: str | None = None
    if not fp32_safe:
        reason = (
            "geometry_scale_underflow"
            if vol_min < lo_lim or b_min < lo_lim
            else "geometry_scale_overflow"
        )
    return DynamicRangeCheck(
        max_abs=obs_max,
        min_nonzero_abs=obs_min,
        dynamic_range=dyn,
        fp16_safe=fp32_safe,
        fp32_safe=fp32_safe,
        safety_margin=margin,
        reason=reason,
    )


def compute_linear_rescale_factor(
    arrays: Sequence[np.ndarray],
    *,
    policy: PrecisionPolicy = DEFAULT_PRECISION_POLICY,
    min_safe_abs: float | None = None,
    max_safe_abs: float | None = None,
) -> float:
    """Return a positive global rescale factor for narrow-precision linear solves.

    Returns ``1.0`` when every non-empty array is all-zero, non-finite, or
    every nonzero array peak already lies inside the safe normal exponent
    window ``[lo, hi]`` (defaulting to
    ``[max(1e-12, policy.fp32_scale_min_abs),
    min(1e12, policy.fp32_scale_max_abs)]``). Otherwise returns a positive
    scale factor (the global peak ``obs_max`` when ``obs_max`` lies outside
    ``[lo, hi]``, or the clamped geometric mean
    ``max(sqrt(obs_max * min_arr_max), obs_max / max_upscale)`` when a
    secondary weighted array falls below ``lo`` while ``obs_max`` is in-range)
    so dividing linear inputs by the factor and multiplying outputs by it
    prevents FP32/FP16 subnormal underflow without pushing the primary input
    into intermediate overflow.
    """
    lo = (
        max(LINEAR_RESCALE_MIN_ABS, float(policy.fp32_scale_min_abs))
        if min_safe_abs is None
        else float(min_safe_abs)
    )
    hi = (
        min(LINEAR_RESCALE_MAX_ABS, float(policy.fp32_scale_max_abs))
        if max_safe_abs is None
        else float(max_safe_abs)
    )
    obs_max = 0.0
    min_nonzero_arr_max = float("inf")
    for arr in arrays:
        if arr.size == 0:
            continue
        a_max = float(np.max(np.abs(arr)))
        if not math.isfinite(a_max):
            return 1.0
        if a_max > 0.0:
            obs_max = max(obs_max, a_max)
            min_nonzero_arr_max = min(min_nonzero_arr_max, a_max)
    if obs_max == 0.0:
        return 1.0
    if obs_max < lo or obs_max > hi:
        return obs_max
    if min_nonzero_arr_max < lo:
        max_upscale = min(1e18, float(policy.fp32_scale_max_abs))
        return max(math.sqrt(obs_max * min_nonzero_arr_max), obs_max / max_upscale)
    return 1.0


def compute_stage_rel_l2(
    approx: np.ndarray, reference: np.ndarray
) -> tuple[float, float, float]:
    """Return ``(rel_l2, max_abs, ref_l2)`` comparing *approx* to *reference*."""
    use_cplx = np.iscomplexobj(approx) or np.iscomplexobj(reference)
    ref_dt = np.complex128 if use_cplx else np.float64
    a = np.asarray(approx, dtype=ref_dt)
    r = np.asarray(reference, dtype=ref_dt)
    diff = a - r
    ref_l2 = float(np.linalg.norm(r))
    diff_l2 = float(np.linalg.norm(diff))
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    rel_l2 = diff_l2 / ref_l2 if ref_l2 > 0.0 else diff_l2
    return rel_l2, max_abs, ref_l2


__all__ = [
    "AUTO_FP32_MAX_EPS",
    "AUTO_FP64_MAX_EPS",
    "DEFAULT_PRECISION_POLICY",
    "FP16_MAX_NORMAL",
    "FP16_MIN_NORMAL",
    "FP32_MAX_NORMAL",
    "FP32_MIN_NORMAL",
    "LINEAR_RESCALE_MAX_ABS",
    "LINEAR_RESCALE_MIN_ABS",
    "VALID_PRECISION_MODES",
    "DynamicRangeCheck",
    "PrecisionMode",
    "PrecisionPolicy",
    "PrecisionReport",
    "PrecisionStageError",
    "PrecisionTier",
    "PrecisionTrace",
    "ResolvedPrecisionMode",
    "auto_precision_tol_for_quad_order",
    "check_geometry_fp32_safe",
    "compute_linear_rescale_factor",
    "compute_stage_rel_l2",
    "device_has_native_fp16",
    "device_is_cpu",
    "device_supports_fp16",
    "fp16_compressed_table_safe",
    "per_box_rescale",
    "per_box_rescale_device",
    "per_box_unscale",
    "per_box_unscale_device",
    "resolve_precision",
    "select_precision",
]
