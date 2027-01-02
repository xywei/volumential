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
    _kernel_scale,
    _peak_rss_mb,
)
from volumential.fmm.adaptive_native_fmm.types import _required_order_unclamped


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


def _kernel_scale_classical(
    dim: int, kernel: AdaptiveKernelKind, normalization: KernelNormalization
) -> complex:
    """Return kernel prefactor for 2D/3D Laplace, Yukawa, and Helmholtz."""
    return _kernel_scale(dim, kernel, normalization)


def _norm_vec_field(
    arr: Any | None, dim: int, n_src: int, *, is_complex: bool, name: str
) -> tuple[np.ndarray | None, int | None, bool]:
    """Normalize a vector field to shape ``(nd, dim, n_src)``."""
    if arr is None:
        return None, None, True
    a = np.asarray(arr, dtype=np.complex128 if is_complex else np.float64)
    if a.ndim == 2:
        if a.shape == (dim, n_src):
            return np.ascontiguousarray(a[None, :, :]), 1, True
        if a.shape == (n_src, dim) and n_src != dim:
            return np.ascontiguousarray(a.T[None, :, :]), 1, True
        raise ValueError(f"{name} must have shape ({dim}, {n_src}), got {a.shape}")
    if a.ndim == 3 and a.shape[1] == dim and a.shape[2] == n_src:
        return np.ascontiguousarray(a), int(a.shape[0]), False
    raise ValueError(
        f"{name} must have shape ({dim}, {n_src}) or (nd, {dim}, {n_src}), "
        f"got {a.shape}"
    )


def _norm_scalar_field(
    arr: Any | None, n_src: int, *, is_complex: bool, name: str
) -> tuple[np.ndarray | None, int | None, bool]:
    """Normalize a scalar field to shape ``(nd, n_src)``."""
    if arr is None:
        return None, None, True
    a = np.asarray(arr, dtype=np.complex128 if is_complex else np.float64)
    if a.ndim == 1 and a.shape[0] == n_src:
        return np.ascontiguousarray(a[None, :]), 1, True
    if a.ndim == 2 and a.shape[1] == n_src:
        return np.ascontiguousarray(a), int(a.shape[0]), False
    raise ValueError(
        f"{name} must have shape ({n_src},) or (nd, {n_src}), got {a.shape}"
    )


def _check_nd_consistency(
    entries: list[tuple[np.ndarray | None, int | None, bool]],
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
        elif nd_i != nd_val:
            raise ValueError(f"inconsistent nd across inputs: {nd_val} vs {nd_i}")
        else:
            squeezed = squeezed and sq_i
    if nd_val is None:
        raise ValueError("at least one source density array must be provided")
    return nd_val, squeezed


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
        src_arr
        if targets is None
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
        tree.tree_build_s, tree.list_build_s, *st, near_s, sum(st), total_s,
        _peak_rss_mb(), tree.n_boxes, tree.n_leaves, tree.max_depth, order, backend,
    )
