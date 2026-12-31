# SPDX-License-Identifier: MIT
"""Shared precision-adaptive policy, rounding-floor budget, and FP16 rescaling.

Layer 0 runtime helper providing :class:`BoxCodePrecisionModel` (with optional
``loopty >= 0.22.0`` ``PrecisionBudget`` export), :class:`PrecisionPolicy`,
:func:`resolve_precision`, :func:`select_precision`, FP16 rescaling, and
:class:`PrecisionTrace`.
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
VALID_PRECISION_MODES = frozenset(
    {"auto", "fp64", "fp32", "fp16", "fp16_mixed", "mixed"}
)
AUTO_FP64_MAX_EPS, AUTO_FP32_MAX_EPS = 1e-6, 1e-3
FP16_MAX_NORMAL, FP16_MIN_NORMAL = 65504.0, 6.103515625e-5
FP32_MAX_NORMAL = float(np.finfo(np.float32).max)
FP32_MIN_NORMAL = float(np.finfo(np.float32).tiny)
LINEAR_RESCALE_MIN_ABS, LINEAR_RESCALE_MAX_ABS = 1e-12, 1e12
_CL_DEVICE_TYPE_CPU, _CL_DEVICE_TYPE_GPU = 1 << 1, 1 << 2
_STAGE_NAMES: tuple[str, ...] = ("leaf", "table", "basis", "accum")
_PROMOTION_LADDER: tuple[ResolvedPrecisionMode, ...] = ("fp16", "fp32", "fp64")
_HARMONIC_AMP_TABLE = {2: (0.28, 60.0), 3: (0.15, 190.0)}
_REPORT_KEYS: tuple[str, ...] = (
    "tier", "requested", "resolved", "requested_tol", "table_dtype",
    "near_field_dtype", "far_field_dtype", "source",
    "vram_savings_vs_fp64", "dynamic_range_safety_margin", "fallback_reason",
)
_EXTERNAL_PRECISION_MAP: dict[str, ResolvedPrecisionMode] = {
    **dict.fromkeys(("fp64", "float64", "double", "binary64"), "fp64"),
    **dict.fromkeys(("fp32", "float32", "single", "binary32"), "fp32"),
    **dict.fromkeys(("fp16", "fp16_mixed", "float16", "half", "binary16"), "fp16"),
    "mixed": "mixed",
}


@dataclass(frozen=True)
class _FormatSpec:
    """Compact numerical and storage specification for one resolved mode."""

    work_real: np.dtype
    work_complex: np.dtype
    storage: np.dtype
    vram_ratio: float
    unit_roundoff: float
    coupled_stages: tuple[ResolvedPrecisionMode, ...]


_F64, _C128 = np.dtype("f8"), np.dtype("c16")
_F32, _C64, _F16 = np.dtype("f4"), np.dtype("c8"), np.dtype("f2")
_U64, _U32, _U16 = (
    0.5 * float(np.finfo(dt).eps) for dt in (np.float64, np.float32, np.float16)
)
_FORMAT_SPECS: dict[ResolvedPrecisionMode, _FormatSpec] = {
    "fp64": _FormatSpec(_F64, _C128, _F64, 1.0, _U64, ("fp64",) * 4),
    "fp32": _FormatSpec(_F32, _C64, _F32, 0.5, _U32, ("fp32",) * 4),
    "fp16": _FormatSpec(
        _F32, _C64, _F16, 0.25, _U16, ("fp16", "fp16", "fp32", "fp32")
    ),
    "mixed": _FormatSpec(_F32, _C64, _F32, 0.55, _U32, ("fp64",) * 4),
}


@dataclass(frozen=True)
class DynamicRangeCheck:
    """Result of evaluating numerical dynamic range against FP16/FP32 envelopes."""

    max_abs: float
    min_nonzero_abs: float
    dynamic_range: float
    fp16_safe: bool
    fp32_safe: bool
    safety_margin: float
    reason: str | None = None


_SAFE_RANGE = DynamicRangeCheck(0.0, 0.0, 1.0, True, True, math.inf, None)


def _unsafe_range(
    reason: str, max_abs: float = math.inf, min_nz: float = 0.0,
    fp32_ok: bool = False,
) -> DynamicRangeCheck:
    """Return a failed dynamic-range check with margin ``0.0``."""
    return DynamicRangeCheck(max_abs, min_nz, math.inf, False, fp32_ok, 0.0, reason)


@dataclass(frozen=True)
class PrecisionBudgetEvaluation:
    """Analytical rounding-floor breakdown for one coupled precision assignment."""

    mode: ResolvedPrecisionMode
    coupled_formats: dict[str, str]
    stage_floors: dict[str, float]
    amplification: float
    composed_floor: float
    meets_tol: bool
    conditioned_fp16: bool = False
    conditioned_fp32: bool = False


@dataclass(frozen=True)
class BoxCodePrecisionModel:
    """Declarative rounding-floor and coupled-promotion precision budget model."""

    safety_factor: float = 2.0
    fp32_amp_onset: float = 400.0

    def harmonic_amplification(
        self, *, dim: int = 3, quad_order: int | None = None,
        vh_2_to_inf: float | None = None,
    ) -> float:
        """Estimate :math:`\\|V_H\\|_{2\\to\\infty}` for PDE-conforming bases."""
        d = int(dim)
        if d < 2:
            return 1.0
        c = _HARMONIC_AMP_TABLE[2 if d == 2 else 3][0]
        est = c * float(int(quad_order) ** d) if quad_order is not None else 0.0
        return max(1.0, est, 0.0 if vh_2_to_inf is None else float(vh_2_to_inf))

    def evaluate_floor(
        self, mode: ResolvedPrecisionMode, *, tol: float | None = None,
        dim: int = 3, quad_order: int | None = None, pde_conforming: bool = False,
        compressed_tables: bool = True, vh_2_to_inf: float | None = None,
        policy: PrecisionPolicy | None = None,
    ) -> PrecisionBudgetEvaluation:
        """Evaluate per-stage and composed rounding floors for *mode*."""
        pol = DEFAULT_PRECISION_POLICY if policy is None else policy
        fmts, d = _FORMAT_SPECS[mode].coupled_stages, int(dim)
        active = pde_conforming and d >= 2
        amp = self.harmonic_amplification(
            dim=d, quad_order=quad_order, vh_2_to_inf=vh_2_to_inf
        ) if active else 1.0
        onset16 = _HARMONIC_AMP_TABLE[2 if d == 2 else 3][1] if d >= 2 else math.inf
        c16, c32 = active and amp >= onset16, active and amp >= self.fp32_amp_onset
        sfa = float(self.safety_factor) * amp
        mults = (
            sfa if c16 and fmts[0] == "fp16" else 1.0,
            sfa if c16 and compressed_tables and fmts[1] == "fp16" else 1.0,
            sfa if c32 and fmts[2] == "fp32" else 1.0, 1.0,
        )
        floors = {
            k: c * _FORMAT_SPECS[f].unit_roundoff
            for k, c, f in zip(_STAGE_NAMES, mults, fmts, strict=True)
        }
        meets = True
        if tol is not None:
            tf = float(tol)
            if mode == "fp16":
                fl16 = max(floors["leaf"], floors["table"])
                meets = tf >= pol.fp32_max_tol and (not c16 or tf > fl16)
            elif mode == "fp32":
                meets = tf >= pol.fp64_max_tol and (not c32 or tf > floors["basis"])
        return PrecisionBudgetEvaluation(
            mode, dict(zip(_STAGE_NAMES, fmts, strict=True)), floors,
            amp, max(floors.values()), meets, c16, c32,
        )

    def promote_coupled(
        self, start_mode: ResolvedPrecisionMode, *, tol: float | None = None,
        has_fp16: bool = True, **kwargs: Any,
    ) -> PrecisionBudgetEvaluation:
        """Promote all coupled stages together until composed floor meets *tol*."""
        if start_mode == "mixed":
            return self.evaluate_floor("mixed", tol=tol, **kwargs)
        idx = max(_PROMOTION_LADDER.index(start_mode), 0 if has_fp16 else 1)
        for cand in _PROMOTION_LADDER[idx:]:
            ev = self.evaluate_floor(cand, tol=tol, **kwargs)
            if ev.meets_tol:
                return ev
        return self.evaluate_floor("fp64", tol=tol, **kwargs)

    def to_loopty_budget(
        self, mode: ResolvedPrecisionMode, *, target_tol: float | None = None,
        strict: bool = False, **kwargs: Any,
    ) -> Any | None:
        """Build a ``loopty`` ``PrecisionBudget`` on ``loopty >= 0.22.0``."""
        try:
            cls = importlib.import_module(
                "loopty.verify.precision.budget"
            ).PrecisionBudget
        except Exception:
            return None
        ev = self.evaluate_floor(mode, tol=target_tol, **kwargs)
        f = ev.coupled_formats
        return cls(
            target_tol=target_tol, strict=strict,
            cond_factors={"near_field": ev.amplification},
            input_formats={
                "leaf_density": f["leaf"], "near_tables": f["table"],
                "target_basis": f["basis"], "output_accum": f["accum"],
            },
        )


DEFAULT_PRECISION_MODEL: BoxCodePrecisionModel = BoxCodePrecisionModel()


@dataclass(frozen=True)
class PrecisionPolicy:
    """Tolerance-driven precision selection policy with FP16/FP32 range guards."""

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
        for k in (
            "fp64_max_tol", "fp32_max_tol", "fp16_max_abs", "fp16_min_normal",
            "fp16_max_dynamic_range", "fp32_scale_max_abs", "fp32_scale_min_abs",
        ):
            v = float(getattr(self, k))
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{k} must be positive and finite, got {v!r}")
        for v, lim, lbl in (
            (self.fp64_max_tol, self.fp32_max_tol, "fp64_max_tol > fp32_max_tol"),
            (self.fp16_max_abs, FP16_MAX_NORMAL, "fp16_max_abs > FP16_MAX_NORMAL"),
            (self.fp32_scale_max_abs, FP32_MAX_NORMAL, "fp32_scale_max_abs > max"),
        ):
            if v > lim:
                raise ValueError(f"invalid policy bound ({lbl}): {v} > {lim}")

    def check_dynamic_range(
        self, values: np.ndarray | None = None, *, max_abs: float | None = None,
        min_nonzero_abs: float | None = None, dynamic_range: float | None = None,
        per_box: bool | None = None,
    ) -> DynamicRangeCheck:
        """Evaluate whether *values* or scalar bounds fit the FP16/FP32 envelope."""
        use_box = self.use_per_box_rescaling if per_box is None else bool(per_box)
        obs_max = obs_min_sc = obs_min_nz = 0.0
        obs_dyn, check_dyn = 1.0, False
        if values is not None:
            arr = np.asarray(values)
            if not arr.size:
                return _SAFE_RANGE
            if not np.all(np.isfinite(arr)):
                return _unsafe_range("nonfinite_values")
            abs_arr = np.abs(arr)
            obs_max = float(np.max(abs_arr))
            if not obs_max:
                return _SAFE_RANGE
            if use_box and abs_arr.ndim >= 2:
                bmax = np.max(abs_arr.reshape(abs_arr.shape[0], -1), axis=1)
                nz = bmax[bmax > obs_max * 1e-12]
                nz = nz if nz.size else bmax[bmax > 0.0]
                obs_min_sc = obs_min_nz = float(np.min(nz)) if nz.size else obs_max
            else:
                nz = abs_arr[abs_arr > 0.0]
                obs_min_nz = float(np.min(nz)) if nz.size else obs_max
                obs_min_sc = obs_max if use_box else obs_min_nz
                check_dyn = not use_box
            obs_dyn = obs_max / obs_min_nz if obs_min_nz else 1.0
        for raw, k in ((max_abs, 0), (min_nonzero_abs, 1), (dynamic_range, 2)):
            if raw is None:
                continue
            v = float(raw)
            if not math.isfinite(v) or v < 0.0:
                if k == 2:
                    msg = "fp16_dynamic_range_exceeded"
                    return _unsafe_range(msg, obs_max, obs_min_nz, True)
                return _unsafe_range("nonfinite_values", obs_max if k else math.inf)
            if k == 0:
                obs_max = max(obs_max, v)
                obs_min_sc = v if (not obs_min_sc and v > 0.0) else obs_min_sc
            elif k == 1 and v > 0.0:
                obs_min_nz = min(obs_min_nz, v) if obs_min_nz else v
                obs_min_sc = min(obs_min_sc, v) if obs_min_sc else v
                if obs_max:
                    obs_dyn, check_dyn = max(obs_dyn, obs_max / obs_min_nz), True
            elif k == 2:
                obs_dyn, check_dyn = max(obs_dyn, v), True
        if not obs_max and not check_dyn:
            return _SAFE_RANGE
        m32_hi = self.fp32_scale_max_abs / obs_max if obs_max else math.inf
        m32_lo = obs_min_sc / self.fp32_scale_min_abs if obs_min_sc else math.inf
        unsc = not use_box and obs_max > 0.0
        m16_hi = self.fp16_max_abs / obs_max if unsc else m32_hi
        m16_lo = obs_max / self.fp16_min_normal if unsc else m32_lo
        m_dyn = self.fp16_max_dynamic_range / obs_dyn if check_dyn else math.inf
        checks = (
            (m32_hi, "fp32_scale_overflow"), (m32_lo, "fp32_scale_underflow"),
            (m16_hi, "fp16_unscaled_overflow"), (m16_lo, "fp16_unscaled_underflow"),
            (m_dyn, "fp16_dynamic_range_exceeded"),
        )
        reason = next((tag for m, tag in checks if m < 1.0), None)
        fp32_ok = m32_hi >= 1.0 and m32_lo >= 1.0
        return DynamicRangeCheck(
            obs_max, obs_min_nz, obs_dyn, fp32_ok and reason is None,
            fp32_ok, min(m for m, _ in checks), reason,
        )

    def select(
        self, tol: float | None = None, *,
        precision: PrecisionMode | str | None = "auto", **kwargs: Any,
    ) -> PrecisionReport:
        """Select a verified :class:`PrecisionReport` using this policy."""
        return resolve_precision(precision, eps=tol, policy=self, **kwargs)


DEFAULT_PRECISION_POLICY: PrecisionPolicy = PrecisionPolicy()


@dataclass(frozen=True)
class PrecisionReport:
    """Resolved precision configuration and per-stage dtype map for a solver."""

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
        """Canonical user-facing tier (``"fp16_mixed"`` for FP16+FP32)."""
        return "fp16_mixed" if self.resolved == "fp16" else self.resolved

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
        """Active storage dtype name for near-field tables and proxies."""
        return self.stage_dtypes.get("storage") or str(self.storage_dtype.name)

    @property
    def near_field_dtype(self) -> str:
        """Active compute/accumulation dtype name for near-field stages."""
        s = self.stage_dtypes
        return s.get("list1") or s.get("local") or str(self.work_real_dtype.name)

    @property
    def far_field_dtype(self) -> str:
        """Active compute dtype name for far-field / plane-wave stages."""
        s = self.stage_dtypes
        return s.get("p2m") or s.get("upward") or str(self.work_real_dtype.name)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this precision report."""
        return {
            **{k: getattr(self, k) for k in _REPORT_KEYS},
            "work_real_dtype": str(self.work_real_dtype.name),
            "work_complex_dtype": str(self.work_complex_dtype.name),
            "storage_dtype": str(self.storage_dtype.name),
            "vram_ratio_vs_fp64": float(self.vram_ratio_vs_fp64),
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
    """Lightweight precision observability and optional stage error telemetry."""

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
        if self.table_bytes is not None and (self.fp64_table_bytes or 0) > 0:
            return max(0.0, 1.0 - self.table_bytes / (self.fp64_table_bytes or 1))
        return self.report.vram_savings_vs_fp64

    @property
    def effective_safety_margin(self) -> float | None:
        """Observed dynamic-range safety margin."""
        m = self.dynamic_range_safety_margin
        return self.report.dynamic_range_safety_margin if m is None else m

    @property
    def effective_fallback_reason(self) -> str | None:
        """Automatic fallback reason, if a precision fallback occurred."""
        r = self.fallback_reason
        return self.report.fallback_reason if r is None else r

    def as_dict(self) -> dict[str, dict[str, Any]]:
        """Return a JSON-friendly dictionary keyed by stage name."""
        return {
            s.stage: {
                "dtype": s.dtype, "rel_l2_vs_fp64": s.rel_l2_vs_fp64,
                "max_abs_vs_fp64": s.max_abs_vs_fp64, "ref_l2_norm": s.ref_l2_norm,
            } for s in self.stages
        }

    def summary(self) -> dict[str, Any]:
        """Return a complete JSON-serializable precision observability summary."""
        b = self.report.to_dict()
        return {
            **{k: b[k] for k in _REPORT_KEYS[:8]}, "table_bytes": self.table_bytes,
            "fp64_table_bytes": self.fp64_table_bytes,
            "vram_savings_vs_fp64": self.vram_savings_vs_fp64,
            "dynamic_range_safety_margin": self.effective_safety_margin,
            "fallback_reason": self.effective_fallback_reason,
            "stages": self.as_dict(),
        }


def device_supports_fp16(cl_device: Any) -> bool:
    """Return ``True`` if *cl_device* supports portable per-box FP16 storage."""
    _ = cl_device
    return True


def device_is_cpu(cl_device: Any, *, backend: str = "opencl") -> bool:
    """Return ``True`` when *backend* / *cl_device* targets a CPU runtime."""
    if str(backend).strip().lower() == "loopty-c":
        return True
    dev_type = getattr(cl_device, "type", None) if cl_device is not None else None
    try:
        t_int = int(dev_type) if dev_type is not None else 0
    except (TypeError, ValueError):
        return False
    return bool(t_int & _CL_DEVICE_TYPE_CPU) and not (t_int & _CL_DEVICE_TYPE_GPU)


def device_has_native_fp16(cl_device: Any, *, backend: str = "opencl") -> bool:
    """Return ``True`` when *cl_device* should allow automatic FP16 selection."""
    if device_is_cpu(cl_device, backend=backend):
        return False
    return device_supports_fp16(cl_device)


def _normalize_external_precision_name(raw: Any) -> ResolvedPrecisionMode | None:
    """Normalize a precision label from ``loopty.verify.precision``."""
    if isinstance(raw, dict):
        return next(
            (_normalize_external_precision_name(raw[k])
             for k in ("precision", "mode", "dtype", "name") if k in raw), None,
        )
    if hasattr(raw, "precision"):
        return _normalize_external_precision_name(raw.precision)
    if raw is None:
        return None
    obj = raw.name if hasattr(raw, "name") and not isinstance(raw, type) else raw
    return _EXTERNAL_PRECISION_MAP.get(str(obj).strip().lower())


def _try_external_auto_precision(
    eps: float, *, has_fp16: bool
) -> tuple[ResolvedPrecisionMode, str] | None:
    """Query optional ``loopty.verify.precision`` if installed."""
    for name in ("recommend_precision", "select_minimal_precision"):
        try:
            fn = getattr(importlib.import_module("loopty.verify.precision"), name)
            norm = _normalize_external_precision_name(fn(eps))
        except Exception:
            continue
        if norm is not None:
            return ("fp32" if (norm == "fp16" and not has_fp16) else norm, "loopty")
    return None


def _build_stage_dtypes(
    resolved: ResolvedPrecisionMode, *, is_complex: bool
) -> dict[str, str]:
    """Build the canonical per-stage dtype map for *resolved*."""
    spec = _FORMAT_SPECS[resolved]
    far = str((spec.work_complex if is_complex else spec.work_real).name)
    near = (
        ("complex128" if is_complex else "float64") if resolved == "mixed" else far
    )
    pw = str(spec.work_complex.name)
    return {
        "geometry": "float64", "tables": "float64",
        "storage": "float16" if resolved == "fp16" else far,
        "p2proxy": far, "upward": far, "p2pw": pw, "pw_translate": pw, "pw2p": pw,
        "downward": far, "proxy2p": far, "local": near, "output_accum": near,
    }


def resolve_precision(
    precision: PrecisionMode | str | None = "fp64", *, eps: float | None = None,
    has_fp16: bool = True, dtype: np.dtype | type | None = None,
    is_complex: bool = False, policy: PrecisionPolicy | None = None,
    values: np.ndarray | None = None, max_abs: float | None = None,
    min_nonzero_abs: float | None = None, dynamic_range: float | None = None,
    per_box: bool | None = None, warn_on_tol_floor: bool = True,
    quad_order: int | None = None, dim: int | None = None,
    pde_conforming: bool = False, vh_2_to_inf: float | None = None,
    root_extent: float | None = None, min_level: int = 0, max_level: int = 0,
    model: Any | None = None,
) -> PrecisionReport:
    """Resolve a precision mode into a concrete :class:`PrecisionReport`."""
    pol = DEFAULT_PRECISION_POLICY if policy is None else policy
    pm: BoxCodePrecisionModel = DEFAULT_PRECISION_MODEL if model is None else model
    eff_dim = 3 if dim is None else int(dim)
    if precision is None:
        narrow = dtype is not None and np.dtype(dtype) in (_F32, _C64)
        req: PrecisionMode = "fp32" if narrow else "fp64"
    elif isinstance(precision, str) and precision in VALID_PRECISION_MODES:
        req = precision  # type: ignore[assignment]
    else:
        raise ValueError(f"unknown precision={precision!r}")
    source, fb_reason = "explicit", None
    eps_val = None if eps is None else float(eps)
    bad_eps = eps_val is not None and (not math.isfinite(eps_val) or eps_val <= 0.0)
    if req == "auto" and bad_eps:
        raise ValueError(f"eps must be positive and finite, got {eps!r}")
    mkw: dict[str, Any] = {
        "dim": eff_dim, "quad_order": quad_order, "pde_conforming": pde_conforming,
        "vh_2_to_inf": vh_2_to_inf, "policy": pol,
    }
    if req == "auto":
        source, resolved = "builtin_rule", "fp64"
        if eps_val is not None:
            has_q = quad_order is not None or pde_conforming
            ext = (
                _try_external_auto_precision(eps_val, has_fp16=has_fp16)
                if (policy is None and not has_q) else None
            )
            if ext is not None:
                resolved, source = ext
            else:
                resolved = pm.promote_coupled(
                    "fp16", tol=eps_val, has_fp16=has_fp16, **mkw
                ).mode
            if resolved == "fp64" and eps_val >= pol.fp64_max_tol and has_q:
                fb_reason = "high_order_fp32_conditioning"
            elif resolved == "fp32" and eps_val >= pol.fp32_max_tol:
                fb_reason = (
                    "device_no_fp16" if not has_fp16
                    else "high_order_fp16_conditioning"
                )
    elif req in ("fp16", "fp16_mixed"):
        if not has_fp16:
            resolved = "fp32"
            source, fb_reason = "fallback_no_fp16", "device_no_fp16"
        else:
            ev16, resolved = pm.evaluate_floor("fp16", tol=eps_val, **mkw), "fp16"
            if eps_val is not None and not ev16.meets_tol:
                prom = pm.promote_coupled("fp32", tol=eps_val, **mkw).mode
                fl16 = max(ev16.stage_floors["leaf"], ev16.stage_floors["table"])
                fl = max(pol.fp32_max_tol, fl16 if ev16.conditioned_fp16 else 0.0)
                if pol.allow_fallback:
                    resolved, source = prom, "fallback_tol_floor"
                    fb_reason = (
                        "fp16_tol_below_floor" if eps_val < pol.fp32_max_tol
                        else "high_order_fp16_table_promoted_fp32"
                    )
                    tail = f"; promoting precision to {resolved!r} to satisfy tol."
                else:
                    tail = " and allow_fallback=False; accuracy may not reach tol."
                if warn_on_tol_floor:
                    warnings.warn(
                        f"Requested precision={req!r} with tol={eps_val:.3g} "
                        f"below the binary16 precision floor (~{fl:.3g}, "
                        f"u_16 ~= 4.9e-4){tail}", UserWarning, stacklevel=2,
                    )
    else:
        resolved = req
    margin: float | None = None
    if any(x is not None for x in (values, max_abs, min_nonzero_abs, dynamic_range)):
        dr = pol.check_dynamic_range(
            values, max_abs=max_abs, min_nonzero_abs=min_nonzero_abs,
            dynamic_range=dynamic_range, per_box=per_box,
        )
        margin = dr.safety_margin
        if pol.allow_fallback and resolved == "fp16" and not dr.fp16_safe:
            resolved = "fp32" if dr.fp32_safe else "fp64"
            source = "fallback_dynamic_range"
            fb_reason = dr.reason or "fp16_dynamic_range_exceeded"
        elif pol.allow_fallback and resolved != "fp64" and not dr.fp32_safe:
            resolved, source = "fp64", "fallback_dynamic_range"
            fb_reason = dr.reason or "fp32_scale_overflow"
    if root_extent is not None and resolved != "fp64":
        gc = check_geometry_fp32_safe(
            root_extent, dim=eff_dim, min_level=min_level,
            max_level=max_level, policy=pol,
        )
        if not gc.fp32_safe:
            if not pol.allow_fallback:
                raise OverflowError(
                    f"Domain geometry scale ({gc.reason}; extent={root_extent:.3e}, "
                    f"levels=[{min_level}, {max_level}]) is unsafe in {resolved}"
                )
            resolved, source = "fp64", "fallback_dynamic_range"
            margin = gc.safety_margin
            fb_reason = gc.reason or "geometry_scale_overflow"
    spec = _FORMAT_SPECS[resolved]
    return PrecisionReport(
        req, resolved, spec.work_real, spec.work_complex, spec.storage,
        spec.vram_ratio, _build_stage_dtypes(resolved, is_complex=is_complex),
        eps_val, source, margin, fb_reason,
    )


def select_precision(
    tol: float | None = None, *, precision: PrecisionMode | str | None = "auto",
    policy: PrecisionPolicy | None = None, **kwargs: Any,
) -> PrecisionReport:
    """Select verified precision dtypes for target accuracy tolerance *tol*."""
    pol = DEFAULT_PRECISION_POLICY if policy is None else policy
    return pol.select(tol, precision=precision, **kwargs)


def per_box_rescale(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rescale each box of *arr* into ``[-1, 1]`` and store as ``np.float16``."""
    a = np.asarray(arr)
    if a.ndim < 2:
        raise ValueError(f"per_box_rescale expects ndim >= 2, got {a.shape}")
    if np.iscomplexobj(a):
        raise TypeError("per_box_rescale requires a real-valued array")
    n = int(a.shape[0])
    if not (n and a.size):
        return np.empty(a.shape, dtype=np.float16), np.zeros(n, dtype=np.float32)
    flat = a.reshape(n, -1).astype(np.float64, copy=False)
    sc = np.max(np.abs(flat), axis=1)
    norm = np.where(sc[:, None] > 0, flat / np.where(sc > 0, sc, 1.0)[:, None], 0.0)
    return (
        np.ascontiguousarray(norm.reshape(a.shape).astype(np.float16)),
        np.ascontiguousarray(sc.astype(np.float32)),
    )


def per_box_unscale(
    scaled_f16: np.ndarray, scales_f32: np.ndarray, *,
    out_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Reconstruct a box array from ``(scaled_f16, scales_f32)`` in *out_dtype*."""
    q, sc = np.asarray(scaled_f16), np.asarray(scales_f32, dtype=np.float32).ravel()
    if q.ndim < 2:
        raise ValueError(f"per_box_unscale expects ndim >= 2, got {q.shape}")
    if sc.size != q.shape[0]:
        raise ValueError(f"scales length {sc.size} != n_boxes={q.shape[0]}")
    dt = np.dtype(out_dtype)
    if not q.size:
        return np.empty(q.shape, dtype=dt)
    bcast = (sc.size,) + (1,) * (q.ndim - 1)
    return np.ascontiguousarray(q.astype(dt) * sc.astype(dt).reshape(bcast))


def per_box_rescale_device(
    queue: cl.CommandQueue, x_dev: pyopencl.array.Array | np.ndarray, **kwargs: Any,
) -> tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]:
    """Per-box rescale a device box array into binary16 ``uint16`` storage."""
    from volumential._runtime.tensor_ops import per_box_pack_fp16
    return per_box_pack_fp16(queue, x_dev, **kwargs)


def per_box_unscale_device(
    queue: cl.CommandQueue, bits_dev: pyopencl.array.Array | np.ndarray,
    scales_dev: pyopencl.array.Array | np.ndarray, **kwargs: Any,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Unpack per-box binary16 ``uint16`` device storage back to ``float32``."""
    from volumential._runtime.tensor_ops import per_box_unpack_fp16
    return per_box_unpack_fp16(queue, bits_dev, scales_dev, **kwargs)


def fp16_compressed_table_safe(
    tol: float, *, quad_order: int | None, dim: int = 3,
    pde_conforming: bool = True, vh_2_to_inf: float | None = None,
) -> bool:
    """Return ``True`` when coupled FP16 leaf/table rounding meets *tol*."""
    ev = DEFAULT_PRECISION_MODEL.evaluate_floor(
        "fp16", dim=dim, quad_order=quad_order, pde_conforming=pde_conforming,
        vh_2_to_inf=vh_2_to_inf,
    )
    return not ev.conditioned_fp16 or float(tol) > max(
        ev.stage_floors["leaf"], ev.stage_floors["table"]
    )


def auto_precision_tol_for_quad_order(
    tol: float, *, quad_order: int | None, dim: int = 3,
    pde_conforming: bool = True, fp64_max_tol: float = AUTO_FP64_MAX_EPS,
    fp32_max_tol: float = AUTO_FP32_MAX_EPS,
) -> float:
    """Tighten auto-precision *tol* when conditioning exceeds narrow floors."""
    tf = float(tol)
    if not pde_conforming or quad_order is None or int(dim) < 2:
        return tf
    ev = DEFAULT_PRECISION_MODEL.evaluate_floor(
        "fp32", dim=dim, quad_order=quad_order, pde_conforming=True
    )
    if ev.conditioned_fp32 and tf <= ev.stage_floors["basis"]:
        return min(tf, 0.5 * float(fp64_max_tol))
    if tf >= float(fp32_max_tol) and not fp16_compressed_table_safe(
        tf, quad_order=quad_order, dim=dim
    ):
        return min(tf, 0.5 * float(fp32_max_tol))
    return tf


def check_geometry_fp32_safe(
    root_extent: float, *, dim: int, min_level: int = 0, max_level: int = 0,
    policy: PrecisionPolicy = DEFAULT_PRECISION_POLICY,
) -> DynamicRangeCheck:
    """Verify whether leaf box volumes and inverse volumes fit safely in FP32."""
    ext, d, lo_i = abs(float(root_extent)), max(int(dim), 1), max(int(min_level), 0)
    hi_i = max(int(max_level), lo_i)
    if not math.isfinite(ext) or ext <= 0.0:
        return _unsafe_range("nonfinite_geometry_extent")
    b_max, b_min = ext * (0.5**lo_i), ext * (0.5**hi_i)
    sc = (b_max, b_min, b_max**d, b_min**d)
    inv = tuple(
        math.inf if not v else (0.0 if not math.isfinite(v) else 1.0 / v) for v in sc
    )
    obs_max, obs_min = max(*sc, *inv), min(*sc, *inv)
    dyn = obs_max / obs_min if (math.isfinite(obs_max) and obs_min > 0) else math.inf
    hi_l, lo_l = float(policy.fp32_scale_max_abs), float(policy.fp32_scale_min_abs)
    m_hi = hi_l / obs_max if obs_max else math.inf
    m_lo = obs_min / lo_l if obs_min else 0.0
    ok = m_hi >= 1.0 and m_lo >= 1.0
    reason = None if ok else (
        "geometry_scale_underflow" if (sc[3] < lo_l or b_min < lo_l)
        else "geometry_scale_overflow"
    )
    return DynamicRangeCheck(obs_max, obs_min, dyn, ok, ok, min(m_hi, m_lo), reason)


def compute_linear_rescale_factor(
    arrays: Sequence[np.ndarray], *,
    policy: PrecisionPolicy = DEFAULT_PRECISION_POLICY,
    min_safe_abs: float | None = None, max_safe_abs: float | None = None,
) -> float:
    """Return a positive global rescale factor for narrow-precision solves."""
    lo = float(
        min_safe_abs if min_safe_abs is not None
        else max(LINEAR_RESCALE_MIN_ABS, policy.fp32_scale_min_abs)
    )
    hi = float(
        max_safe_abs if max_safe_abs is not None
        else min(LINEAR_RESCALE_MAX_ABS, policy.fp32_scale_max_abs)
    )
    obs_max, min_nz = 0.0, math.inf
    for arr in arrays:
        if not arr.size:
            continue
        a_max = float(np.max(np.abs(arr)))
        if not math.isfinite(a_max):
            return 1.0
        if a_max > 0.0:
            obs_max, min_nz = max(obs_max, a_max), min(min_nz, a_max)
    if not obs_max:
        return 1.0
    if obs_max < lo or obs_max > hi:
        return obs_max
    if min_nz < lo:
        cap = min(1e18, float(policy.fp32_scale_max_abs))
        return max(math.sqrt(obs_max * min_nz), obs_max / cap)
    return 1.0


def compute_stage_rel_l2(
    approx: np.ndarray, reference: np.ndarray
) -> tuple[float, float, float]:
    """Return ``(rel_l2, max_abs, ref_l2)`` comparing *approx* to *reference*."""
    dt = np.complex128 if (
        np.iscomplexobj(approx) or np.iscomplexobj(reference)
    ) else np.float64
    r = np.asarray(reference, dtype=dt)
    diff = np.asarray(approx, dtype=dt) - r
    ref_l2, diff_l2 = float(np.linalg.norm(r)), float(np.linalg.norm(diff))
    return (
        diff_l2 / ref_l2 if ref_l2 else diff_l2,
        float(np.max(np.abs(diff))) if diff.size else 0.0, ref_l2,
    )


__all__ = [
    "AUTO_FP32_MAX_EPS", "AUTO_FP64_MAX_EPS", "DEFAULT_PRECISION_MODEL",
    "DEFAULT_PRECISION_POLICY", "FP16_MAX_NORMAL", "FP16_MIN_NORMAL",
    "FP32_MAX_NORMAL", "FP32_MIN_NORMAL", "LINEAR_RESCALE_MAX_ABS",
    "LINEAR_RESCALE_MIN_ABS", "VALID_PRECISION_MODES", "BoxCodePrecisionModel",
    "DynamicRangeCheck", "PrecisionBudgetEvaluation", "PrecisionMode",
    "PrecisionPolicy", "PrecisionReport", "PrecisionStageError", "PrecisionTier",
    "PrecisionTrace", "ResolvedPrecisionMode", "auto_precision_tol_for_quad_order",
    "check_geometry_fp32_safe", "compute_linear_rescale_factor",
    "compute_stage_rel_l2", "device_has_native_fp16", "device_is_cpu",
    "device_supports_fp16", "fp16_compressed_table_safe", "per_box_rescale",
    "per_box_rescale_device", "per_box_unscale", "per_box_unscale_device",
    "resolve_precision", "select_precision",
]
