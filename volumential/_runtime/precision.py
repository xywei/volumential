# SPDX-License-Identifier: MIT
"""Shared precision-adaptive resolver, telemetry, and per-box FP16 rescaling.

Layer 0 runtime helper shared across DMK and FMM solvers in ``volumential``.
Provides:

- :func:`resolve_precision`: maps ``precision in {"auto", "fp64", "fp32",
  "fp16", "mixed"}`` and a target tolerance ``eps`` to a concrete
  :class:`PrecisionReport` (integrating with ``lanky.precision`` and
  ``loopty.precision`` when installed, with deterministic built-in rules).
- :func:`per_box_rescale` and :func:`per_box_unscale`: host per-box rescaled
  IEEE-754 ``float16`` storage with ``float32`` scales that prevents FP16
  overflow and underflow across arbitrary finite dynamic ranges.
- :func:`per_box_rescale_device` and :func:`per_box_unscale_device`:
  device-resident Loopty kernels storing bit-exact IEEE-754 binary16
  ``uint16`` values (2 bytes/element) alongside per-box ``float32`` scales.
- :class:`PrecisionTrace` and :func:`compute_stage_rel_l2`: optional
  stage-by-stage accuracy diagnostics against an FP64 reference pass.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.tensor_ops import (
    per_box_pack_fp16,
    per_box_unpack_fp16,
)


PrecisionMode = Literal["auto", "fp64", "fp32", "fp16", "mixed"]
ResolvedPrecisionMode = Literal["fp64", "fp32", "fp16", "mixed"]

#: Valid user-facing precision mode strings.
VALID_PRECISION_MODES: frozenset[str] = frozenset(
    {"auto", "fp64", "fp32", "fp16", "mixed"}
)

#: Threshold below which ``precision="auto"`` selects FP64.
AUTO_FP64_MAX_EPS: float = 1e-6

#: Threshold below which ``precision="auto"`` selects FP32 (at or above -> FP16).
AUTO_FP32_MAX_EPS: float = 1e-3


@dataclass(frozen=True)
class PrecisionReport:
    """Resolved precision configuration and per-stage dtype map for a solver.

    Attributes
    ----------
    requested:
        User-requested precision mode (``"auto"``, ``"fp64"``, ``"fp32"``,
        ``"fp16"``, or ``"mixed"``).
    resolved:
        Concrete runtime precision mode (``"fp64"``, ``"fp32"``, ``"fp16"``,
        or ``"mixed"``).
    work_real_dtype:
        Primary real floating-point working dtype (``float64`` or ``float32``).
    work_complex_dtype:
        Primary complex working dtype (``complex128`` or ``complex64``).
    storage_dtype:
        Persistent box/proxy storage dtype (``float64``, ``float32``, or
        ``float16`` for per-box rescaled 2-byte storage).
    vram_ratio_vs_fp64:
        Estimated ratio of persistent expansion/storage VRAM relative to FP64.
    stage_dtypes:
        Mapping from solver stage name to its active dtype description.
    eps:
        Optional target accuracy tolerance used when resolving ``"auto"``.
    source:
        Origin of the precision selection (``"explicit"``, ``"lanky"``,
        ``"loopty"``, or ``"builtin_rule"``).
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
    """Stage-by-stage error telemetry recorded when ``trace_precision=True``."""

    report: PrecisionReport
    stages: list[PrecisionStageError] = field(default_factory=list)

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


def _normalize_external_precision_name(raw: Any) -> ResolvedPrecisionMode | None:
    """Normalize a precision label from ``lanky`` or ``loopty`` if recognized."""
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
        "float16": "fp16",
        "half": "fp16",
        "binary16": "fp16",
        "mixed": "mixed",
    }
    return mapping.get(text)


def _try_external_auto_precision(
    eps: float, *, has_fp16: bool
) -> tuple[ResolvedPrecisionMode, str] | None:
    """Query optional ``lanky.precision`` / ``loopty.precision`` if installed."""
    candidates: tuple[tuple[str, str, str], ...] = (
        ("lanky.precision", "select_minimal_precision", "lanky"),
        ("loopty.precision", "recommend_precision", "loopty"),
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


def _build_stage_dtypes(
    resolved: ResolvedPrecisionMode, *, is_complex: bool
) -> dict[str, str]:
    """Build the canonical per-stage dtype map for *resolved*."""
    if resolved == "fp64":
        real_s = "float64"
        cplx_s = "complex128"
        proxy_s = cplx_s if is_complex else real_s
        return {
            "geometry": "float64",
            "tables": "float64",
            "storage": proxy_s,
            "p2proxy": proxy_s,
            "upward": proxy_s,
            "p2pw": cplx_s,
            "pw_translate": cplx_s,
            "pw2p": cplx_s,
            "downward": proxy_s,
            "proxy2p": proxy_s,
            "local": proxy_s,
            "output_accum": proxy_s,
        }
    if resolved == "fp32":
        real_s = "float32"
        cplx_s = "complex64"
        proxy_s = cplx_s if is_complex else real_s
        return {
            "geometry": "float64",
            "tables": "float64",
            "storage": proxy_s,
            "p2proxy": proxy_s,
            "upward": proxy_s,
            "p2pw": cplx_s,
            "pw_translate": cplx_s,
            "pw2p": cplx_s,
            "downward": proxy_s,
            "proxy2p": proxy_s,
            "local": proxy_s,
            "output_accum": proxy_s,
        }
    if resolved == "fp16":
        work_s = "complex64" if is_complex else "float32"
        return {
            "geometry": "float64",
            "tables": "float64",
            "storage": "float16",
            "p2proxy": work_s,
            "upward": work_s,
            "p2pw": "complex64",
            "pw_translate": "complex64",
            "pw2p": "complex64",
            "downward": work_s,
            "proxy2p": work_s,
            "local": work_s,
            "output_accum": work_s,
        }
    # resolved == "mixed": bulk far-field / plane-wave stages in FP32/Complex64,
    # near-field local residual & output accumulation in FP64/Complex128.
    far_s = "complex64" if is_complex else "float32"
    near_s = "complex128" if is_complex else "float64"
    return {
        "geometry": "float64",
        "tables": "float64",
        "storage": far_s,
        "p2proxy": far_s,
        "upward": far_s,
        "p2pw": "complex64",
        "pw_translate": "complex64",
        "pw2p": "complex64",
        "downward": far_s,
        "proxy2p": far_s,
        "local": near_s,
        "output_accum": near_s,
    }


def resolve_precision(
    precision: PrecisionMode | None = "fp64",
    *,
    eps: float | None = None,
    has_fp16: bool = True,
    dtype: np.dtype | type | None = None,
    is_complex: bool = False,
) -> PrecisionReport:
    """Resolve a precision mode into a concrete :class:`PrecisionReport`.

    Parameters
    ----------
    precision:
        Requested mode: ``"fp64"`` (default), ``"fp32"``, ``"fp16"``,
        ``"mixed"``, ``"auto"``, or ``None`` (which infers ``"fp32"`` when
        *dtype* is ``np.float32`` and ``"fp64"`` otherwise).
    eps:
        Target accuracy tolerance used when ``precision="auto"``:
        ``eps < 1e-6 -> "fp64"``, ``1e-6 <= eps < 1e-3 -> "fp32"``,
        ``eps >= 1e-3 -> "fp16"`` (falls back to ``"fp32"`` if
        ``has_fp16=False``).
    has_fp16:
        Whether FP16 storage is enabled on the target device.
    dtype:
        Optional legacy ``dtype`` argument (``np.float64`` or ``np.float32``)
        honored when ``precision is None``.
    is_complex:
        Whether the PDE kernel itself is complex-valued.

    Returns
    -------
    PrecisionReport
        Resolved working/storage dtypes, VRAM ratio, and per-stage dtype map.
    """
    if precision is None:
        if dtype is not None and np.dtype(dtype) == np.dtype(np.float32):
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
    if req_mode == "auto":
        if eps is None:
            resolved: ResolvedPrecisionMode = "fp64"
            source = "builtin_rule"
        else:
            eps_val = float(eps)
            if not np.isfinite(eps_val) or eps_val <= 0.0:
                raise ValueError(f"eps must be positive and finite, got {eps!r}")
            ext = _try_external_auto_precision(eps_val, has_fp16=has_fp16)
            if ext is not None:
                resolved, source = ext
            elif eps_val < AUTO_FP64_MAX_EPS:
                resolved = "fp64"
                source = "builtin_rule"
            elif eps_val < AUTO_FP32_MAX_EPS:
                resolved = "fp32"
                source = "builtin_rule"
            else:
                resolved = "fp16" if has_fp16 else "fp32"
                source = "builtin_rule"
    elif req_mode == "fp16" and not has_fp16:
        resolved = "fp32"
        source = "fallback_no_fp16"
    else:
        resolved = req_mode

    if resolved == "fp64":
        work_real = np.dtype(np.float64)
        work_cplx = np.dtype(np.complex128)
        stor_dt = np.dtype(np.float64)
        vram_ratio = 1.0
    elif resolved == "fp32":
        work_real = np.dtype(np.float32)
        work_cplx = np.dtype(np.complex64)
        stor_dt = np.dtype(np.float32)
        vram_ratio = 0.5
    elif resolved == "fp16":
        work_real = np.dtype(np.float32)
        work_cplx = np.dtype(np.complex64)
        stor_dt = np.dtype(np.float16)
        vram_ratio = 0.25
    else:
        # mixed
        work_real = np.dtype(np.float32)
        work_cplx = np.dtype(np.complex64)
        stor_dt = np.dtype(np.float32)
        vram_ratio = 0.55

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
    x_dev: cla.Array | np.ndarray,
    *,
    out_bits_dev: cla.Array | None = None,
    scales_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cla.Array, cl.Event]:
    """Per-box rescale a device box array into binary16 ``uint16`` storage."""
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
    bits_dev: cla.Array | np.ndarray,
    scales_dev: cla.Array | np.ndarray,
    *,
    out_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Unpack per-box binary16 ``uint16`` device storage back to ``float32``."""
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
    "VALID_PRECISION_MODES",
    "PrecisionMode",
    "PrecisionReport",
    "PrecisionStageError",
    "PrecisionTrace",
    "ResolvedPrecisionMode",
    "compute_stage_rel_l2",
    "device_supports_fp16",
    "per_box_rescale",
    "per_box_rescale_device",
    "per_box_unscale",
    "per_box_unscale_device",
    "resolve_precision",
]
