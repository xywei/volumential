# SPDX-License-Identifier: MIT
"""Public result dataclasses, constants, and normalizers for classical FMM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveFMMTiming,
    AdaptiveKernelKind,
    AdaptiveTree,
    KernelNormalization,
    _kernel_scale as _kernel_scale_classical,
    _peak_rss_mb,
)
from volumential.fmm.adaptive_native_fmm.types import (
    _check_nd_consistency,
    _norm_scalar_field,
    _norm_vec_field,
    _required_order_unclamped,
)


_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_2PI: float = 1.0 / (2.0 * math.pi)
_INV_8PI: float = 1.0 / (8.0 * math.pi)


@dataclass
class ClassicalScalarFMMResult:
    """Result container for :class:`AdaptiveClassicalFMM`."""

    pot: np.ndarray
    grad: np.ndarray | None
    hess: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class StokesFMMResult:
    """Result container for :class:`AdaptiveStokes3DFMM` and 2D Stokes FMM."""

    vel: np.ndarray
    pressure: np.ndarray | None
    grad: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class MaxwellFMMResult:
    """Result container for :class:`AdaptiveMaxwell3DFMM`."""

    e_field: np.ndarray | None
    h_field: np.ndarray | None
    curl_e: np.ndarray | None
    div_e: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class Biharmonic2DFMMResult:
    """Result container for :class:`AdaptiveBiharmonic2DFMM`."""

    pot: np.ndarray
    grad: np.ndarray | None
    hess: np.ndarray | None
    timing: AdaptiveFMMTiming


def _select_order_classical(
    dim: int, kernel: AdaptiveKernelKind, tol: float, *,
    kh_max: float = 0.0, has_dipoles: bool = False, pg: int = 1,
) -> int:
    """Select expansion order ``p`` for ``pg=1..3``."""
    raw = _required_order_unclamped(
        dim, kernel, tol, kh_max=kh_max, has_dipoles=has_dipoles, pg=min(int(pg), 2)
    )
    if int(pg) == 3 and not (dim == 3 and kernel == "helmholtz"):
        raw += 1
    if dim == 2:
        return max(8, min(68, raw))
    return max(6, min(37 if kernel == "helmholtz" else 35, raw))


def _unpermute_opt(
    arr: np.ndarray | None, perm: np.ndarray, squeezed: bool
) -> np.ndarray | None:
    """Invert target permutation on the last axis and squeeze ``nd=1``."""
    if arr is None:
        return None
    out = np.ascontiguousarray(arr[..., perm])
    return out[0] if squeezed else out


def _squeeze_tuple(vals: tuple[np.ndarray | None, ...], squeezed: bool) -> Any:
    """Squeeze axis 0 of each non-None array in *vals* when ``squeezed``."""
    return tuple(None if v is None else v[0] for v in vals) if squeezed else vals


def _norm_src_tgt(
    sources: Any, targets: Any | None, *, dim: int | None, layout: Any
) -> tuple[np.ndarray, np.ndarray, int]:
    """Normalize source and optional target point clouds into ``(src, tgt, dim)``."""
    from volumential.fmm.adaptive_native_fmm import _normalize_points

    src_arr, d_out = _normalize_points(
        sources, dim=dim, layout=layout, name="sources"
    )
    tgt_arr = (
        src_arr if targets is None
        else _normalize_points(targets, dim=d_out, layout=layout, name="targets")[0]
    )
    return src_arr, tgt_arr, d_out


def _compose_timing(
    tree: AdaptiveTree, backend: Any, near_s: float, total_s: float, *,
    far: AdaptiveFMMTiming | None = None, stages: tuple[float, ...] | None = None,
    order: int = 0,
) -> AdaptiveFMMTiming:
    """Assemble an :class:`AdaptiveFMMTiming` from far timing or stage tuple."""
    if far is not None:
        return AdaptiveFMMTiming(
            tree.tree_build_s, tree.list_build_s, far.p2m_s, far.m2m_s, far.m2l_s,
            far.list3_s, far.list4_s, far.l2l_s, far.l2p_s, near_s,
            far.far_list234_s, total_s, _peak_rss_mb(), tree.n_boxes,
            tree.n_leaves, tree.max_depth, far.order, backend,
        )
    st = stages if stages is not None else (0.0,) * 7
    return AdaptiveFMMTiming(
        tree.tree_build_s, tree.list_build_s,
        st[0], st[1], st[2], st[3], st[4], st[5], st[6], near_s, sum(st), total_s,
        _peak_rss_mb(), tree.n_boxes, tree.n_leaves, tree.max_depth, order, backend,
    )


__all__ = [
    "_INV_2PI",
    "_INV_4PI",
    "_INV_8PI",
    "Biharmonic2DFMMResult",
    "ClassicalScalarFMMResult",
    "KernelNormalization",
    "MaxwellFMMResult",
    "StokesFMMResult",
    "_check_nd_consistency",
    "_compose_timing",
    "_kernel_scale_classical",
    "_norm_scalar_field",
    "_norm_src_tgt",
    "_norm_vec_field",
    "_select_order_classical",
    "_squeeze_tuple",
    "_unpermute_opt",
]
