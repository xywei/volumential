# SPDX-License-Identifier: MIT
"""ExpM2L List-3/4 singular solid-harmonic kernel hooks on TaylorM2L."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm.exp_m2l.harmonics import eval_singular_solid_harmonics


@dataclass(frozen=True)
class _ExpBasisProxy:
    """Minimal basis descriptor exposing ``n_modes`` for Taylor List-3/4."""

    n_modes: int


def _eval_exp_m2p_kernel_mat_impl(
    self: Any, basis: Any, w_pts: np.ndarray, box_extent: float
) -> np.ndarray:
    """Evaluate 3D singular solid-harmonic M2P matrix ``(N_pts, n_sh)``."""
    _ = basis
    b = float(box_extent)
    mat = eval_singular_solid_harmonics(
        self.order, w_pts[:, 0], w_pts[:, 1], w_pts[:, 2], kappa_b=self.kappa * b
    )
    return np.ascontiguousarray(mat * (1.0 / (4.0 * math.pi * b)), np.float64)


def _eval_exp_p2l_kernel_mat_impl(
    self: Any, basis: Any, w_pts: np.ndarray, box_extent: float
) -> np.ndarray:
    """Evaluate 3D singular solid-harmonic P2L matrix ``(n_sh, N_pts)``."""
    return np.ascontiguousarray(
        self._eval_taylor_m2p_kernel_mat(basis, w_pts, box_extent).T
    )
