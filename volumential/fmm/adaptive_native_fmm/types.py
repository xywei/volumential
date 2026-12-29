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
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    extra_deriv = (1 if has_dipoles else 0) + (1 if pg == 2 else 0)
    if dim == 2:
        if kernel == "laplace":
            # Worst-case separation ratio sqrt(2)/3 = 0.4714
            base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
            return max(8, min(60, base + 2 + extra_deriv))
        # 2D Yukawa or low/mid-kH Helmholtz: Graf expansion order
        base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
        wave_extra = (
            math.ceil(1.35 * kh_max + 2.5 * (kh_max ** (1.0 / 3.0)))
            if kh_max > 0.0
            else 0
        )
        return max(8, min(64, base + 2 + wave_extra + extra_deriv))

    # 3D Laplace / Yukawa: calibrated for scattered arbitrary-corner point clouds
    base = math.ceil(math.log(0.20 * tol_f) / math.log(0.365))
    yuk_extra = math.ceil(0.35 * max(0.0, kh_max))
    return max(6, min(33, base + yuk_extra + extra_deriv))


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
        q_raw = np.asarray(charges, dtype=dt)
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
        d_raw = np.asarray(dipoles, dtype=dt)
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
