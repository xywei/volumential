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
    if derivative_order <= 0:
        bx = math.sqrt(2.0) * float(erfcinv(0.2 * eps))
        bk = max(bx, 2.0)
        for _ in range(6):
            arg = (2.0 / (3.0 * bk * bk)) / (0.1 * eps)
            bk = math.sqrt(2.0 * math.log(max(arg, math.e)))
        return bx, bk
    p = 2 if derivative_order == 1 else 3
    beta = math.sqrt(2.0 * math.log(10.0 / eps))
    for _ in range(5):
        beta = math.sqrt(2.0 * math.log(8.0 * (beta**p) / eps))
    return beta, beta


def _make_level_spec(
    level: int, box_extent: float, sigma_f: float, sigma_c: float,
    h_pw: float, k_target: float,
) -> DMKLevelSpec:
    m = max(1, math.ceil(k_target / h_pw))
    n_pw = 2 * m + 1
    return DMKLevelSpec(
        level, box_extent, sigma_f, sigma_c, n_pw, float(m * h_pw), h_pw,
        np.arange(-m, m + 1, dtype=np.float64) * h_pw,
        np.full(n_pw, h_pw, dtype=np.float64),
    )


def select_dmk_parameters(
    dim: int, kernel: DMKKernel, root_extent: float, nlevels: int,
    eps: float = 1e-6, *, periodic: bool = False,
) -> DMKPlanSpec:
    """Select DMK splitting scales and Fourier plane-wave grids for *kernel*."""
    dim = _validate_dim(dim)
    kdim = getattr(kernel, "dim", None)
    if kdim != dim:
        raise ValueError(f"kernel.dim ({kdim!r}) does not match dim ({dim})")
    root_ext = _validate_positive(root_extent, "root_extent")
    if not isinstance(nlevels, int) or isinstance(nlevels, bool) or nlevels < 0:
        raise ValueError(f"nlevels must be a non-negative int, got {nlevels!r}")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or not (0.0 < eps_val < 1.0):
        raise ValueError(f"eps must satisfy 0 < eps < 1, got {eps!r}")
    k0 = float(getattr(kernel, "wavenumber", 0.0))
    bx, bk = _select_cutoff_betas(
        eps_val, int(getattr(kernel, "derivative_order", 0))
    )
    sig_r = root_ext / bx
    r_supp = (
        0.0 if periodic
        else _root_window_params(dim, sig_r, math.sqrt(dim) * root_ext)[2]
    )
    h_r = (2.0 * math.pi) / (root_ext + r_supp)
    root_lvl = _make_level_spec(-1, root_ext, sig_r, math.inf, h_r, k0 + bk / sig_r)
    diffs = tuple(
        _make_level_spec(
            lv, bl := root_ext * (0.5**lv), sf := 0.5 * (sc := sig_r * (0.5**lv)),
            sc, (2.0 * math.pi) / (3.0 * bl), k0 + bk / sf,
        )
        for lv in range(nlevels)
    )
    return DMKPlanSpec(
        dim, root_ext, nlevels, eps_val, sig_r / (2**nlevels),
        sig_r, root_lvl, diffs, bool(periodic),
    )
