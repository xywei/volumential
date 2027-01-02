# SPDX-License-Identifier: MIT
"""Second target derivatives of the 2D and 3D biharmonic kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from volumential.tables.identity._derivatives import (
    _DirectionalBase,
    _line_moments,
    _norm_2d_offsets,
    _planar_hessian_edge,
)
from volumential.tables.identity.channels import InverseDistanceChannel
from volumential.tables.identity.log_channel import LogDistanceChannel


__all__ = ["DistanceHessianChannel", "PowerLogHessianChannel"]


@dataclass(frozen=True)
class DistanceHessianChannel(_DirectionalBase):
    """3D channel ``scale * d_j d_k r`` for ordered target axes *component*."""

    component: tuple[int, int]
    scale: float = -1.0 / (8.0 * math.pi)
    _dim = 3
    _order = 2

    @property
    def center_potential(self) -> float:
        """Scaled integral over ``[-1, 1]^3`` at its centre."""
        if self.component[0] != self.component[1]:
            return 0.0
        inv = InverseDistanceChannel()
        return self.scale * 2.0 / 3.0 * inv.center_potential / inv.scale

    def displacement_kernel(
        self, d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, r2: np.ndarray
    ) -> np.ndarray:
        """``delta_jk / r - d_j d_k / r^3`` at offsets ``d = u - xi``."""
        d, (j, k), r = (d0, d1, d2), self.component, np.sqrt(r2)
        if j == k:
            a, b = (d[i] / r for i in range(3) if i != j)
            return (a * a + b * b) / r
        return -(d[j] / r) * (d[k] / r) / r


@dataclass(frozen=True)
class PowerLogHessianChannel(_DirectionalBase):
    """2D channel ``scale * d_j d_k (r^2 log r)`` for ordered axes *component*."""

    component: tuple[int, int]
    scale: float = 1.0 / (8.0 * math.pi)
    _dim = 2
    _order = 2

    @property
    def is_diagonal(self) -> bool:
        """Whether ``j == k``."""
        return self.component[0] == self.component[1]

    @property
    def has_log_term(self) -> bool:
        """Whether a length rescaling adds a log term."""
        return self.is_diagonal

    @property
    def center_potential(self) -> float:
        """Scaled integral over ``[-1, 1]^2`` at its centre."""
        if not self.is_diagonal:
            return 0.0
        log = LogDistanceChannel()
        return self.scale * (2.0 * log.center_potential / log.scale + 8.0)

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``delta_jk (2 log r + 1) + 2 d_j d_k / r^2`` at ``d = u - xi``."""
        _big, s, t2 = _norm_2d_offsets(d0, d1)
        out = 2.0 * s[self.component[0]] * s[self.component[1]] / t2
        if self.is_diagonal:
            with np.errstate(divide="ignore"):
                out = out + 1.0 + 2.0 * LogDistanceChannel().kernel(d0, d1)
        return out

    def edge_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, normal_axis: int
    ) -> np.ndarray:
        """Closed-form edge moments ``(n, N)`` along ``[-1, 1]``."""
        return _planar_hessian_edge(self.component, height, axial, n, normal_axis)


_ = _line_moments
