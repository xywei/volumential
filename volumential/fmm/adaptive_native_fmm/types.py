# SPDX-License-Identifier: MIT
"""Public configuration, timing, and result types for adaptive native FMM."""

from __future__ import annotations

import math
import platform
import resource
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


#: Supported kernel families for the adaptive native FMM.
AdaptiveKernelKind = Literal["laplace", "yukawa", "helmholtz"]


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
    """Result container returned by :class:`AdaptiveNativeFMM` and
    :func:`adaptive_fmm_eval`.

    Stores ``pot`` (shape ``(n_tgt,)`` for single-density inputs or
    ``(nd, n_tgt)`` for multi-density inputs), ``grad`` (``None`` when
    ``pg == 1``, or shape ``(dim, n_tgt)`` / ``(nd, dim, n_tgt)`` when
    ``pg == 2``), and ``timing`` (:class:`AdaptiveFMMTiming`).
    """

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
    if platform.system() == "Darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _validate_tol(tol: float) -> float:
    """Validate target relative tolerance in ``(0, 0.1]`` and return float."""
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    return tol_f


def _validate_kernel_params(
    kernel: AdaptiveKernelKind,
    kappa: float,
    helmholtz_k: complex,
) -> tuple[float, complex]:
    """Validate ``kernel``, ``kappa``, and ``helmholtz_k`` parameters.

    Returns normalized ``(kappa_f, helmholtz_k_c)``.
    """
    if kernel not in ("laplace", "yukawa", "helmholtz"):
        raise ValueError(
            f"unknown kernel={kernel!r}; "
            "expected 'laplace', 'yukawa', or 'helmholtz'"
        )
    if kernel == "yukawa":
        kap_f = float(kappa)
        if not math.isfinite(kap_f) or kap_f <= 0.0:
            raise ValueError(f"kernel='yukawa' requires kappa > 0, got {kappa!r}")
        return kap_f, 0.0 + 0.0j
    if kernel == "helmholtz":
        k_c = complex(helmholtz_k)
        if (
            not math.isfinite(k_c.real)
            or not math.isfinite(k_c.imag)
            or abs(k_c) == 0.0
            or k_c.imag < 0.0
        ):
            raise ValueError(
                "kernel='helmholtz' requires finite non-zero k with "
                f"Im(k) >= 0, got {helmholtz_k!r}"
            )
        return 0.0, k_c
    return 0.0, 0.0 + 0.0j


def _infer_coord_dtype(sources: Any, targets: Any | None = None) -> np.dtype[Any]:
    """Infer base floating precision from coordinate arrays via ``result_type``.

    Returns ``float32`` only when all provided coordinate inputs are ``float32``
    arrays; otherwise returns ``float64``.
    """
    dts: list[np.dtype[Any]] = []
    for obj in (sources, targets):
        if obj is None:
            continue
        dt = np.asarray(obj).dtype
        if dt == np.dtype(np.float32):
            dts.append(dt)
        else:
            return np.dtype(np.float64)
    return np.dtype(np.float32) if dts else np.dtype(np.float64)


def _resolve_output_dtype(
    kernel: AdaptiveKernelKind,
    *,
    explicit_dtype: Any | None = None,
    coord_dtype: np.dtype[Any] | None = None,
    charges: Any | None = None,
    dipoles: Any | None = None,
) -> np.dtype[Any]:
    """Resolve output array dtype for real or complex FMM kernels.

    Real kernels (``'laplace'``, ``'yukawa'``) resolve to ``float32`` or
    ``float64``; ``'helmholtz'`` resolves to ``complex64`` or ``complex128``.
    """
    is_cplx = kernel == "helmholtz"
    if explicit_dtype is not None:
        req = np.dtype(explicit_dtype)
        if is_cplx:
            if req in (np.dtype(np.complex64), np.dtype(np.float32)):
                return np.dtype(np.complex64)
            if req in (np.dtype(np.complex128), np.dtype(np.float64)):
                return np.dtype(np.complex128)
            raise ValueError(
                f"unsupported dtype={explicit_dtype!r} for kernel='helmholtz'; "
                "expected complex64, complex128, float32, or float64"
            )
        if req in (np.dtype(np.float32), np.dtype(np.float64)):
            return req
        raise ValueError(
            f"unsupported dtype={explicit_dtype!r} for kernel={kernel!r}; "
            "expected float32 or float64"
        )

    dtypes: list[np.dtype[Any]] = []
    if coord_dtype is not None:
        dtypes.append(np.dtype(coord_dtype))
    if charges is not None:
        dtypes.append(np.asarray(charges).dtype)
    if dipoles is not None:
        dtypes.append(np.asarray(dipoles).dtype)
    if not dtypes:
        return np.dtype(np.complex128 if is_cplx else np.float64)
    promoted = np.result_type(*dtypes)
    if is_cplx:
        if promoted in (np.dtype(np.float32), np.dtype(np.complex64)):
            return np.dtype(np.complex64)
        return np.dtype(np.complex128)
    if promoted == np.dtype(np.float32):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _required_order_unclamped(
    dim: int,
    kernel: AdaptiveKernelKind,
    tol: float,
    *,
    kh_max: float = 0.0,
    has_dipoles: bool = False,
    pg: int = 1,
) -> int:
    """Return unclamped theoretical expansion order ``p`` for ``(dim, kernel)``."""
    tol_f = _validate_tol(tol)
    extra_deriv = (1 if has_dipoles else 0) + (1 if pg == 2 else 0)
    if dim == 2:
        if kernel == "laplace":
            base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
            return max(8, base + 2 + extra_deriv)
        base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
        wave_extra = (
            math.ceil(1.35 * kh_max + 2.5 * (kh_max ** (1.0 / 3.0)))
            if kh_max > 0.0
            else 0
        )
        return max(8, base + 2 + wave_extra + extra_deriv)

    base = math.ceil(math.log(0.20 * tol_f) / math.log(0.365))
    if kernel == "helmholtz":
        wave_extra = (
            math.ceil(1.0 * kh_max + 0.8 * (kh_max ** (1.0 / 3.0)))
            if kh_max > 0.0
            else 0
        )
        return max(6, base + wave_extra + extra_deriv)
    yuk_extra = math.ceil(0.35 * max(0.0, kh_max))
    return max(6, base + yuk_extra + extra_deriv)


def _select_order(
    dim: int,
    kernel: AdaptiveKernelKind,
    tol: float,
    *,
    kh_max: float = 0.0,
    has_dipoles: bool = False,
    pg: int = 1,
) -> int:
    """Select expansion order ``p`` achieving ``max_rel_err < tol``."""
    raw = _required_order_unclamped(
        dim,
        kernel,
        tol,
        kh_max=kh_max,
        has_dipoles=has_dipoles,
        pg=pg,
    )
    if dim == 2:
        cap = 60 if kernel == "laplace" else 64
        return max(8, min(cap, raw))
    cap = 37 if kernel == "helmholtz" else 33
    return max(6, min(cap, raw))


def _default_max_leaf_size(dim: int, kernel: AdaptiveKernelKind, tol: float) -> int:
    """Select near/far-balanced default leaf capacity."""
    digits = max(2.0, -math.log10(max(float(tol), 1e-15)))
    if dim == 2:
        if kernel == "laplace":
            return int(max(40, min(140, round(24.0 + 7.0 * digits))))
        return int(max(32, min(110, round(20.0 + 6.0 * digits))))
    # 3D: balance AVX2 List-1 P2P against 6-cone plane-wave M2L
    return int(max(128, min(480, round(38.0 * digits - 40.0))))


def _kernel_scale(
    dim: int,
    kernel: AdaptiveKernelKind,
    normalization: KernelNormalization,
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
    if kernel == "yukawa":
        return _INV_2PI + 0.0j
    return 0.25j


def _normalize_densities(
    dim: int,
    n_src: int,
    charges: Any | None,
    dipoles: Any | None,
    *,
    is_complex: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, int, bool]:
    """Validate and coerce ``charges`` and ``dipoles`` into ``(nd, N)`` /
    ``(nd, dim, N)`` arrays, returning ``(q, dip, nd, squeezed)``.
    """
    if charges is None and dipoles is None:
        raise ValueError("at least one of charges or dipoles must be provided")
    dt = np.complex128 if is_complex else np.float64
    q_arr: np.ndarray | None = None
    d_arr: np.ndarray | None = None
    squeezed = True
    nd = 1

    if charges is not None:
        q_in_raw = np.asarray(charges)
        if not is_complex and np.iscomplexobj(q_in_raw):
            raise ValueError(
                "complex charges are not supported for real kernels; "
                "use real-valued charges or kernel='helmholtz'"
            )
        q_raw = np.asarray(q_in_raw, dtype=dt)
        if q_raw.ndim == 1:
            if q_raw.shape[0] != n_src:
                raise ValueError(f"charges length {q_raw.shape[0]} != n_src={n_src}")
            q_arr = np.ascontiguousarray(q_raw[None, :], dtype=dt)
            nd = 1
            squeezed = True
        elif q_raw.ndim == 2:
            if q_raw.shape[1] != n_src:
                raise ValueError(
                    f"charges shape {q_raw.shape} incompatible with n_src={n_src}"
                )
            q_arr = np.ascontiguousarray(q_raw, dtype=dt)
            nd = int(q_raw.shape[0])
            squeezed = False
        else:
            raise ValueError(f"charges must be 1D or 2D, got shape {q_raw.shape}")

    if dipoles is not None:
        d_in_raw = np.asarray(dipoles)
        if not is_complex and np.iscomplexobj(d_in_raw):
            raise ValueError(
                "complex dipoles are not supported for real kernels; "
                "use real-valued dipoles or kernel='helmholtz'"
            )
        d_raw = np.asarray(d_in_raw, dtype=dt)
        if d_raw.ndim == 2:
            if d_raw.shape == (dim, n_src):
                d_arr = np.ascontiguousarray(d_raw[None, :, :], dtype=dt)
            elif d_raw.shape == (n_src, dim) and n_src != dim:
                d_arr = np.ascontiguousarray(d_raw.T[None, :, :], dtype=dt)
            else:
                raise ValueError(
                    f"2D dipoles must have shape ({dim}, {n_src}), got {d_raw.shape}"
                )
            if charges is None:
                nd = 1
                squeezed = True
            elif nd != 1 or not squeezed:
                raise ValueError(
                    "dipoles density count (1) mismatches multi-density charges"
                )
        elif d_raw.ndim == 3:
            if d_raw.shape[1] == dim and d_raw.shape[2] == n_src:
                d_arr = np.ascontiguousarray(d_raw, dtype=dt)
            else:
                raise ValueError(
                    f"3D dipoles must have shape (nd, {dim}, {n_src}), "
                    f"got {d_raw.shape}"
                )
            if charges is None:
                nd = int(d_raw.shape[0])
                squeezed = False
            elif int(d_raw.shape[0]) != nd or squeezed:
                raise ValueError(
                    f"dipoles nd={d_raw.shape[0]} mismatches charges nd={nd}"
                )
        else:
            raise ValueError(f"dipoles must be 2D or 3D, got shape {d_raw.shape}")

    return q_arr, d_arr, nd, squeezed
