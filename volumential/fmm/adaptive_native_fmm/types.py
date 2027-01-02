# SPDX-License-Identifier: MIT
"""Public configuration, timing, and result types for adaptive native FMM."""

from __future__ import annotations

import math
import platform
import resource
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


#: Supported kernel families (canonical names from ``volumential.kernels.registry``).
AdaptiveKernelKind = str

#: Supported kernel normalizations (PDE Green's function or raw kernel).
KernelNormalization = Literal["green", "raw"]

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_2PI: float = 1.0 / (2.0 * math.pi)
_NEG_INV_2PI: float = -1.0 / (2.0 * math.pi)
_CONE_AXIS: tuple[int, ...] = (0, 0, 1, 1, 2, 2)


@dataclass(frozen=True)
class AdaptiveFMMTiming:
    """Wall-clock stage timings and metadata for an adaptive FMM evaluation."""

    tree_build_s: float
    list_build_s: float
    p2m_s: float
    m2m_s: float
    m2l_s: float
    list3_s: float
    list4_s: float
    l2l_s: float
    l2p_s: float
    near_list1_s: float
    far_list234_s: float
    total_s: float
    peak_rss_mb: float
    n_boxes: int
    n_leaves: int
    max_depth: int
    order: int
    backend: str


@dataclass
class AdaptiveFMMResult:
    """Result container returned by :class:`AdaptiveNativeFMM`."""

    pot: np.ndarray
    grad: np.ndarray | None
    timing: AdaptiveFMMTiming


def _peak_rss_mb() -> float:
    """Return process peak resident set size (VmHWM on Linux) in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0 if platform.system() == "Darwin" else 1024.0)


def _validate_tol(tol: float) -> float:
    """Validate target relative tolerance in ``(0, 0.1]`` and return float."""
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    return tol_f


def _validate_kernel_params(
    kernel: AdaptiveKernelKind, kappa: float, helmholtz_k: complex
) -> tuple[float, complex]:
    """Validate kernel name, ``kappa``, and ``helmholtz_k`` parameters."""
    if kernel not in ("laplace", "yukawa", "helmholtz"):
        raise ValueError(
            f"unknown kernel={kernel!r}; expected 'laplace', 'yukawa', "
            "or 'helmholtz'"
        )
    from volumential.kernels.registry import resolve_kernel

    resolve_kernel(kernel)
    if kernel == "yukawa":
        kap_f = float(kappa)
        if not math.isfinite(kap_f) or kap_f <= 0.0:
            raise ValueError(f"kernel='yukawa' requires kappa > 0, got {kappa!r}")
        return kap_f, 0.0 + 0.0j
    if kernel == "helmholtz":
        k_c = complex(helmholtz_k)
        if (
            not math.isfinite(k_c.real) or not math.isfinite(k_c.imag)
            or abs(k_c) == 0.0 or k_c.imag < 0.0
        ):
            raise ValueError(
                "kernel='helmholtz' requires finite non-zero k with "
                f"Im(k) >= 0, got {helmholtz_k!r}"
            )
        return 0.0, k_c
    return 0.0, 0.0 + 0.0j


def _infer_coord_dtype(sources: Any, targets: Any | None = None) -> np.dtype[Any]:
    """Return ``float32`` iff all provided coordinate inputs are ``float32``."""
    dts = [np.asarray(o).dtype for o in (sources, targets) if o is not None]
    return (
        np.dtype(np.float32)
        if (dts and all(dt == np.dtype(np.float32) for dt in dts))
        else np.dtype(np.float64)
    )


def _resolve_output_dtype(
    kernel: AdaptiveKernelKind, *, explicit_dtype: Any | None = None,
    coord_dtype: np.dtype[Any] | None = None, charges: Any | None = None,
    dipoles: Any | None = None,
) -> np.dtype[Any]:
    """Resolve output array dtype for real or complex FMM kernels."""
    is_cplx = kernel == "helmholtz"
    f32, f64 = np.dtype(np.float32), np.dtype(np.float64)
    c64, c128 = np.dtype(np.complex64), np.dtype(np.complex128)
    if explicit_dtype is not None:
        req = np.dtype(explicit_dtype)
        if is_cplx and req in (c64, f32):
            return c64
        if is_cplx and req in (c128, f64):
            return c128
        if not is_cplx and req in (f32, f64):
            return req
        exp_msg = (
            "complex64, complex128, float32, or float64" if is_cplx
            else "float32 or float64"
        )
        raise ValueError(
            f"unsupported dtype={explicit_dtype!r} for kernel={kernel!r}; "
            f"expected {exp_msg}"
        )
    dts = [
        np.dtype(coord_dtype) if i == 0 else np.asarray(obj).dtype
        for i, obj in enumerate((coord_dtype, charges, dipoles)) if obj is not None
    ]
    if not dts:
        return c128 if is_cplx else f64
    promoted = np.result_type(*dts)
    return (
        (c64 if promoted in (f32, c64) else c128) if is_cplx
        else (f32 if promoted == f32 else f64)
    )


def _required_order_unclamped(
    dim: int, kernel: AdaptiveKernelKind, tol: float, *,
    kh_max: float = 0.0, has_dipoles: bool = False, pg: int = 1,
) -> int:
    """Return unclamped theoretical expansion order ``p`` for ``(dim, kernel)``."""
    tol_f, extra = _validate_tol(tol), int(has_dipoles) + int(pg == 2)
    if dim == 2:
        base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
        wave = (
            math.ceil(1.35 * kh_max + 2.5 * (kh_max ** (1.0 / 3.0)))
            if (kernel != "laplace" and kh_max > 0.0) else 0
        )
        return max(8, base + 2 + wave + extra)
    base = math.ceil(math.log(0.20 * tol_f) / math.log(0.365))
    if kernel == "helmholtz":
        wave = (
            math.ceil(kh_max + 0.8 * (kh_max ** (1.0 / 3.0))) if kh_max > 0.0 else 0
        )
        return max(6, base + wave + extra)
    return max(6, base + math.ceil(0.35 * max(0.0, kh_max)) + extra)


def _select_order(
    dim: int, kernel: AdaptiveKernelKind, tol: float, *,
    kh_max: float = 0.0, has_dipoles: bool = False, pg: int = 1,
) -> int:
    """Select expansion order ``p`` achieving ``max_rel_err < tol``."""
    raw = _required_order_unclamped(
        dim, kernel, tol, kh_max=kh_max, has_dipoles=has_dipoles, pg=pg
    )
    if dim == 2:
        return max(8, min(60 if kernel == "laplace" else 64, raw))
    return max(6, min(37 if kernel == "helmholtz" else 33, raw))


def _default_max_leaf_size(dim: int, kernel: AdaptiveKernelKind, tol: float) -> int:
    """Select near/far-balanced default leaf capacity."""
    digits = max(2.0, -math.log10(max(float(tol), 1e-15)))
    if dim == 2:
        lo, hi, a, b = (40, 140, 24.0, 7.0) if kernel == "laplace" else (
            32, 110, 20.0, 6.0
        )
        return int(max(lo, min(hi, round(a + b * digits))))
    return int(max(128, min(480, round(38.0 * digits - 40.0))))


def _kernel_scale(
    dim: int, kernel: AdaptiveKernelKind, normalization: KernelNormalization
) -> complex:
    """Return scalar prefactor mapping raw kernel to requested normalization."""
    if normalization == "raw":
        return 1.0 + 0.0j
    if normalization != "green":
        raise ValueError(
            f"unknown normalization={normalization!r}; expected 'green' or 'raw'"
        )
    if dim == 3:
        return _INV_4PI + 0.0j
    if kernel == "laplace":
        return _NEG_INV_2PI + 0.0j
    return (_INV_2PI + 0.0j) if kernel == "yukawa" else 0.25j


def _norm_scalar_field(
    arr: Any | None, n_src: int, *, is_complex: bool, name: str,
    reject_complex_for_real: bool = False,
) -> tuple[np.ndarray | None, int | None, bool]:
    """Normalize a scalar field to shape ``(nd, n_src)``."""
    if arr is None:
        return None, None, True
    raw = np.asarray(arr)
    if reject_complex_for_real and not is_complex and np.iscomplexobj(raw):
        raise ValueError(
            f"complex {name} are not supported for real kernels; "
            f"use real-valued {name} or kernel='helmholtz'"
        )
    a = np.asarray(raw, dtype=np.complex128 if is_complex else np.float64)
    if a.ndim == 1 and a.shape[0] == n_src:
        return np.ascontiguousarray(a[None, :]), 1, True
    if a.ndim == 2 and a.shape[1] == n_src:
        return np.ascontiguousarray(a), int(a.shape[0]), False
    raise ValueError(f"{name} shape {a.shape} incompatible with n_src={n_src}")


def _norm_vec_field(
    arr: Any | None, dim: int, n_src: int, *, is_complex: bool, name: str,
    reject_complex_for_real: bool = False,
) -> tuple[np.ndarray | None, int | None, bool]:
    """Normalize a vector field to shape ``(nd, dim, n_src)``."""
    if arr is None:
        return None, None, True
    raw = np.asarray(arr)
    if reject_complex_for_real and not is_complex and np.iscomplexobj(raw):
        raise ValueError(
            f"complex {name} are not supported for real kernels; "
            f"use real-valued {name} or kernel='helmholtz'"
        )
    a = np.asarray(raw, dtype=np.complex128 if is_complex else np.float64)
    if a.ndim == 2:
        if a.shape == (dim, n_src):
            return np.ascontiguousarray(a[None, :, :]), 1, True
        if a.shape == (n_src, dim) and n_src != dim:
            return np.ascontiguousarray(a.T[None, :, :]), 1, True
        raise ValueError(f"{name} must have shape ({dim}, {n_src}), got {a.shape}")
    if a.ndim == 3 and a.shape[1] == dim and a.shape[2] == n_src:
        return np.ascontiguousarray(a), int(a.shape[0]), False
    raise ValueError(
        f"{name} shape {a.shape} incompatible with ({dim}, {n_src})"
    )


def _check_nd_consistency(
    entries: list[tuple[np.ndarray | None, int | None, bool]],
    *, strict_squeeze: bool = False,
) -> tuple[int, bool]:
    """Verify all present inputs agree on ``nd`` and return ``(nd, squeezed)``."""
    nd_val: int | None = None
    squeezed = True
    for arr, nd_i, sq_i in entries:
        if arr is None:
            continue
        assert nd_i is not None
        if nd_val is None:
            nd_val, squeezed = nd_i, sq_i
        elif nd_i != nd_val or (strict_squeeze and sq_i != squeezed):
            raise ValueError(f"inconsistent nd across inputs: {nd_val} vs {nd_i}")
        else:
            squeezed = squeezed and sq_i
    if nd_val is None:
        raise ValueError("at least one source density array must be provided")
    return nd_val, squeezed


def _normalize_densities(
    dim: int, n_src: int, charges: Any | None, dipoles: Any | None, *,
    is_complex: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, int, bool]:
    """Coerce ``charges`` and ``dipoles`` to ``(nd, N)`` and ``(nd, dim, N)``."""
    if charges is None and dipoles is None:
        raise ValueError("at least one of charges or dipoles must be provided")
    q_e = _norm_scalar_field(
        charges, n_src, is_complex=is_complex, name="charges",
        reject_complex_for_real=True,
    )
    d_e = _norm_vec_field(
        dipoles, dim, n_src, is_complex=is_complex, name="dipoles",
        reject_complex_for_real=True,
    )
    nd, squeezed = _check_nd_consistency([q_e, d_e], strict_squeeze=True)
    return q_e[0], d_e[0], nd, squeezed
