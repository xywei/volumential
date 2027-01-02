# SPDX-License-Identifier: MIT
"""Parameter selection and level specifications for DMK kernel splitting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erfcinv

from volumential.dmk.kernels import (
    DMKKernel,
    _root_window_params,
    _validate_dim,
    _validate_positive,
)


@dataclass(frozen=True)
class DMKLevelSpec:
    """Fourier plane-wave and Gaussian-scale specification for one DMK level."""

    level: int
    box_extent: float
    sigma_fine: float
    sigma_coarse: float
    n_pw: int
    k_max: float
    h_pw: float
    k_1d: np.ndarray
    w_1d: np.ndarray


@dataclass(frozen=True)
class DMKPlanSpec:
    """Complete multilevel DMK kernel-splitting plan across all tree levels."""

    dim: int
    root_extent: float
    nlevels: int
    eps: float
    sigma_leaf: float
    sigma_root: float
    root_level: DMKLevelSpec
    diff_levels: tuple[DMKLevelSpec, ...]
    periodic: bool = False


def _select_cutoff_betas(eps: float, derivative_order: int) -> tuple[float, float]:
    """Return ``(beta_spatial, beta_spectral)`` cutoffs achieving accuracy *eps*."""
    if derivative_order <= 0:
        beta_x = math.sqrt(2.0) * float(erfcinv(0.2 * eps))
        beta_k = max(beta_x, 2.0)
        for _ in range(6):
            arg = (2.0 / (3.0 * beta_k * beta_k)) / (0.1 * eps)
            beta_k = math.sqrt(2.0 * math.log(max(arg, math.e)))
        return beta_x, beta_k
    poly_p = 2 if derivative_order == 1 else 3
    beta = math.sqrt(2.0 * math.log(10.0 / eps))
    for _ in range(5):
        beta = math.sqrt(2.0 * math.log(8.0 * (beta**poly_p) / eps))
    return beta, beta


def _make_trapezoidal_grid(
    h_pw: float, k_target: float
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Construct a symmetric odd-length 1D trapezoidal Fourier grid."""
    m = max(1, math.ceil(k_target / h_pw))
    n_pw = 2 * m + 1
    k_1d = np.arange(-m, m + 1, dtype=np.float64) * h_pw
    w_1d = np.full(n_pw, h_pw, dtype=np.float64)
    return n_pw, float(m * h_pw), k_1d, w_1d


def select_dmk_parameters(
    dim: int,
    kernel: DMKKernel,
    root_extent: float,
    nlevels: int,
    eps: float = 1e-6,
    *,
    periodic: bool = False,
) -> DMKPlanSpec:
    """Select DMK splitting scales and Fourier plane-wave grids for *kernel*."""
    dim = _validate_dim(dim)
    if getattr(kernel, "dim", None) != dim:
        raise ValueError(
            f"kernel.dim ({getattr(kernel, 'dim', None)!r}) != dim ({dim})"
        )
    root_ext = _validate_positive(root_extent, "root_extent")
    if not isinstance(nlevels, int) or isinstance(nlevels, bool) or nlevels < 0:
        raise ValueError(f"nlevels must be a non-negative int, got {nlevels!r}")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or not (0.0 < eps_val < 1.0):
        raise ValueError(f"eps must satisfy 0 < eps < 1, got {eps!r}")

    deriv_order = int(getattr(kernel, "derivative_order", 0))
    k0 = float(getattr(kernel, "wavenumber", 0.0))
    beta_x, beta_k = _select_cutoff_betas(eps_val, deriv_order)
    sigma_root = root_ext / beta_x
    sigma_leaf = sigma_root / (2**nlevels)

    if periodic:
        h_root = (2.0 * math.pi) / root_ext
    else:
        _, _, r_supp = _root_window_params(
            dim, sigma_root, math.sqrt(dim) * root_ext
        )
        h_root = (2.0 * math.pi) / (root_ext + r_supp)
    n_pw_r, k_max_r, k_1d_r, w_1d_r = _make_trapezoidal_grid(
        h_root, k0 + beta_k / sigma_root
    )
    root_level = DMKLevelSpec(
        -1, root_ext, sigma_root, math.inf, n_pw_r, k_max_r, h_root, k_1d_r, w_1d_r
    )

    diff_list: list[DMKLevelSpec] = []
    for lev in range(nlevels):
        b_lev = root_ext * (0.5**lev)
        sigma_c = sigma_root * (0.5**lev)
        sigma_f = 0.5 * sigma_c
        h_pw = (2.0 * math.pi) / (3.0 * b_lev)
        n_pw, k_max, k_1d, w_1d = _make_trapezoidal_grid(h_pw, k0 + beta_k / sigma_f)
        diff_list.append(
            DMKLevelSpec(lev, b_lev, sigma_f, sigma_c, n_pw, k_max, h_pw, k_1d, w_1d)
        )

    return DMKPlanSpec(
        dim=dim, root_extent=root_ext, nlevels=nlevels, eps=eps_val,
        sigma_leaf=sigma_leaf, sigma_root=sigma_root, root_level=root_level,
        diff_levels=tuple(diff_list), periodic=bool(periodic),
    )
