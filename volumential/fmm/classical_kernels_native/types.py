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
    KernelNormalization,
    _kernel_scale,
)


_INV_4PI: float = 1.0 / (4.0 * math.pi)


_INV_2PI: float = 1.0 / (2.0 * math.pi)


_INV_8PI: float = 1.0 / (8.0 * math.pi)


@dataclass
class ClassicalScalarFMMResult:
    """Result container returned by :class:`AdaptiveClassicalFMM` and
    :func:`classical_fmm_eval`.

    Parameters
    ----------
    pot:
        Evaluated potential of shape ``(n_tgt,)`` or ``(nd, n_tgt)``.
    grad:
        Evaluated gradient of shape ``(dim, n_tgt)`` or ``(nd, dim, n_tgt)``
        when ``pg >= 2``, else ``None``.
    hess:
        Evaluated symmetric Hessian of shape ``(3, n_tgt)`` / ``(nd, 3, n_tgt)``
        in 2D (ordered ``[u_xx, u_xy, u_yy]``) or ``(6, n_tgt)`` /
        ``(nd, 6, n_tgt)`` in 3D (ordered ``[u_xx, u_xy, u_xz, u_yy, u_yz,
        u_zz]``) when ``pg == 3``, else ``None``.
    timing:
        Stage wall-clock timings and tree metadata.
    """

    pot: np.ndarray
    grad: np.ndarray | None
    hess: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class StokesFMMResult:
    """Result container returned by :class:`AdaptiveStokes3DFMM` and
    :class:`AdaptiveStokes2DFMM`.

    Parameters
    ----------
    vel:
        Velocity vector field of shape ``(dim, n_tgt)`` or ``(nd, dim, n_tgt)``.
    pressure:
        Scalar pressure field of shape ``(n_tgt,)`` or ``(nd, n_tgt)`` when
        requested, else ``None``.
    grad:
        Velocity gradient tensor of shape ``(dim, dim, n_tgt)`` or
        ``(nd, dim, dim, n_tgt)`` when ``pg == 2``, else ``None``. Entry
        ``grad[..., i, j, :]`` stores :math:`\\partial u_j / \\partial x_i`.
    timing:
        Stage wall-clock timings and tree metadata.
    """

    vel: np.ndarray
    pressure: np.ndarray | None
    grad: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class MaxwellFMMResult:
    """Result container returned by :class:`AdaptiveMaxwell3DFMM`.

    Parameters
    ----------
    e_field:
        Complex electric field :math:`\\mathbf{E}` of shape ``(3, n_tgt)`` or
        ``(nd, 3, n_tgt)`` when requested, else ``None``.
    h_field:
        Complex magnetic field :math:`\\mathbf{H}` of shape ``(3, n_tgt)`` or
        ``(nd, 3, n_tgt)`` when requested via :meth:`AdaptiveMaxwell3DFMM.evaluate`,
        else ``None``.
    curl_e:
        Complex curl :math:`\\nabla \\times \\mathbf{E}` of shape ``(3, n_tgt)``
        or ``(nd, 3, n_tgt)`` when requested via
        :meth:`AdaptiveMaxwell3DFMM.evaluate_em3d`, else ``None``.
    div_e:
        Complex divergence :math:`\\nabla \\cdot \\mathbf{E}` of shape
        ``(n_tgt,)`` or ``(nd, n_tgt)`` when requested via
        :meth:`AdaptiveMaxwell3DFMM.evaluate_em3d`, else ``None``.
    timing:
        Stage wall-clock timings and tree metadata.
    """

    e_field: np.ndarray | None
    h_field: np.ndarray | None
    curl_e: np.ndarray | None
    div_e: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class Biharmonic2DFMMResult:
    """Result container returned by :class:`AdaptiveBiharmonic2DFMM`.

    Parameters
    ----------
    pot:
        Evaluated biharmonic potential of shape ``(n_tgt,)`` or ``(nd, n_tgt)``.
    grad:
        Evaluated gradient of shape ``(2, n_tgt)`` / ``(nd, 2, n_tgt)`` for
        scalar biharmonic or ``(3, n_tgt)`` / ``(nd, 3, n_tgt)`` for Goursat
        biharmonic when ``pg >= 2``, else ``None``.
    hess:
        Evaluated symmetric Hessian ``[u_xx, u_xy, u_yy]`` of shape
        ``(3, n_tgt)`` or ``(nd, 3, n_tgt)`` when ``pg == 3``, else ``None``.
    timing:
        Stage wall-clock timings and tree metadata.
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
        if kernel == "laplace":
            base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
            return max(8, min(68, base + 2 + extra_deriv))
        base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
        wave_extra = (
            math.ceil(1.35 * kh_max + 2.5 * (kh_max ** (1.0 / 3.0)))
            if kh_max > 0.0
            else 0
        )
        return max(8, min(68, base + 2 + wave_extra + extra_deriv))

    # 3D Laplace, Yukawa, and low/mid-k Helmholtz
    base = math.ceil(math.log(0.20 * tol_f) / math.log(0.365))
    if kernel == "helmholtz":
        wave_extra = (
            math.ceil(1.0 * kh_max + 0.8 * (kh_max ** (1.0 / 3.0)))
            if kh_max > 0.0
            else 0
        )
        helm_deriv = (1 if has_dipoles else 0) + (1 if int(pg) >= 2 else 0)
        return max(6, min(37, base + wave_extra + helm_deriv))
    yuk_extra = math.ceil(0.35 * max(0.0, kh_max))
    return max(6, min(35, base + yuk_extra + extra_deriv))


def _kernel_scale_classical(
    dim: int, kernel: AdaptiveKernelKind, normalization: KernelNormalization
) -> complex:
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
    dt = np.complex128 if is_complex else np.float64
    a = np.asarray(arr, dtype=dt)
    if a.ndim == 2:
        if a.shape == (dim, n_src):
            return np.ascontiguousarray(a[None, :, :]), 1, True
        if a.shape == (n_src, dim) and n_src != dim:
            return np.ascontiguousarray(a.T[None, :, :]), 1, True
        raise ValueError(f"{name} must have shape ({dim}, {n_src}), got {a.shape}")
    if a.ndim == 3 and a.shape[1] == dim and a.shape[2] == n_src:
        return np.ascontiguousarray(a), int(a.shape[0]), False
    raise ValueError(
        f"{name} must have shape ({dim}, {n_src}) or (nd, {dim}, {n_src}), got {a.shape}"
    )


def _norm_scalar_field(
    arr: Any | None, n_src: int, *, is_complex: bool, name: str
) -> tuple[np.ndarray | None, int | None, bool]:
    """Normalize a scalar field to shape ``(nd, n_src)``."""
    if arr is None:
        return None, None, True
    dt = np.complex128 if is_complex else np.float64
    a = np.asarray(arr, dtype=dt)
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
            nd_val = nd_i
            squeezed = sq_i
        else:
            if nd_i != nd_val:
                raise ValueError(
                    f"inconsistent nd across inputs: {nd_val} vs {nd_i}"
                )
            squeezed = squeezed and sq_i
    if nd_val is None:
        raise ValueError("at least one source density array must be provided")
    return nd_val, squeezed
