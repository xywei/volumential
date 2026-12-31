# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Public result dataclasses, constants, and density normalizers for classical FMM."""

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


_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_2PI: float = 1.0 / (2.0 * math.pi)
_INV_8PI: float = 1.0 / (8.0 * math.pi)


@dataclass
class ClassicalScalarFMMResult:
    """Result container returned by :class:`AdaptiveClassicalFMM` and :func:`classical_fmm_eval`.

    Attributes ``pot``, ``grad`` (``pg >= 2``), ``hess`` (``pg == 3``, symmetric
    ``[u_xx, u_xy, u_yy]`` in 2D or ``[u_xx, u_xy, u_xz, u_yy, u_yz, u_zz]`` in 3D),
    and ``timing``.
    """

    pot: np.ndarray
    grad: np.ndarray | None
    hess: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class StokesFMMResult:
    """Result container returned by :class:`AdaptiveStokes3DFMM` and :class:`AdaptiveStokes2DFMM`.

    Attributes ``vel``, optional ``pressure``, optional velocity gradient ``grad``
    (``grad[..., i, j, :] = du_j / dx_i``), and ``timing``.
    """

    vel: np.ndarray
    pressure: np.ndarray | None
    grad: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class MaxwellFMMResult:
    """Result container returned by :class:`AdaptiveMaxwell3DFMM`.

    Attributes ``e_field``, ``h_field``, ``curl_e``, ``div_e``, and ``timing``.
    """

    e_field: np.ndarray | None
    h_field: np.ndarray | None
    curl_e: np.ndarray | None
    div_e: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class Biharmonic2DFMMResult:
    """Result container returned by :class:`AdaptiveBiharmonic2DFMM`.

    Attributes ``pot``, ``grad`` (2D scalar or 3-component Goursat), ``hess``
    (``[u_xx, u_xy, u_yy]``), and ``timing``.
    """

    pot: np.ndarray
    grad: np.ndarray | None
    hess: np.ndarray | None
    timing: AdaptiveFMMTiming


def _select_order_classical(
    dim: int,
    kernel: AdaptiveKernelKind,
    tol: float,
    *,
    kh_max: float = 0.0,
    has_dipoles: bool = False,
    pg: int = 1,
) -> int:
    """Select expansion order ``p`` achieving ``max_rel_err < tol`` for ``pg=1..3``."""
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    extra_deriv = (1 if has_dipoles else 0) + max(0, int(pg) - 1)
    if dim == 2:
        base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
        wave = 0 if (kernel == "laplace" or kh_max <= 0.0) else math.ceil(1.35 * kh_max + 2.5 * (kh_max ** (1.0 / 3.0)))
        return max(8, min(68, base + 2 + wave + extra_deriv))
    base = math.ceil(math.log(0.20 * tol_f) / math.log(0.365))
    if kernel == "helmholtz":
        wave = 0 if kh_max <= 0.0 else math.ceil(1.0 * kh_max + 0.8 * (kh_max ** (1.0 / 3.0)))
        helm_deriv = (1 if has_dipoles else 0) + (1 if int(pg) >= 2 else 0)
        return max(6, min(37, base + wave + helm_deriv))
    return max(6, min(35, base + math.ceil(0.35 * max(0.0, kh_max)) + extra_deriv))


def _kernel_scale_classical(dim: int, kernel: AdaptiveKernelKind, normalization: KernelNormalization) -> complex:
    """Return kernel prefactor for 2D/3D Laplace, Yukawa, and Helmholtz."""
    if dim == 3 and kernel == "helmholtz":
        return (_INV_4PI + 0.0j) if normalization == "green" else (1.0 + 0.0j)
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
    raise ValueError(f"{name} must have shape ({dim}, {n_src}) or (nd, {dim}, {n_src}), got {a.shape}")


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
    raise ValueError(f"{name} must have shape ({n_src},) or (nd, {n_src}), got {a.shape}")


def _check_nd_consistency(entries: list[tuple[np.ndarray | None, int | None, bool]]) -> tuple[int, bool]:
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


def _unpermute_opt(arr: np.ndarray | None, perm: np.ndarray, squeezed: bool) -> np.ndarray | None:
    """Invert target permutation along the last axis and optionally squeeze ``nd=1``."""
    if arr is None:
        return None
    out = np.ascontiguousarray(arr[..., perm])
    return out[0] if squeezed else out


def _compose_timing(
    tree: AdaptiveTree, backend: Any, near_s: float, total_s: float, *,
    far: AdaptiveFMMTiming | None = None, stages: tuple[float, ...] | None = None, order: int = 0,
) -> AdaptiveFMMTiming:
    """Assemble an :class:`AdaptiveFMMTiming` from far-field timing or stage tuple."""
    if far is not None:
        return AdaptiveFMMTiming(
            tree.tree_build_s, tree.list_build_s, far.p2m_s, far.m2m_s, far.m2l_s,
            far.list3_s, far.list4_s, far.l2l_s, far.l2p_s, near_s, far.far_list234_s,
            total_s, _peak_rss_mb(), tree.n_boxes, tree.n_leaves, tree.max_depth, far.order, backend,
        )
    st = stages if stages is not None else (0.0,) * 7
    return AdaptiveFMMTiming(
        tree.tree_build_s, tree.list_build_s, st[0], st[1], st[2], st[3], st[4], st[5], st[6],
        near_s, sum(st), total_s, _peak_rss_mb(), tree.n_boxes, tree.n_leaves, tree.max_depth, order, backend,
    )
