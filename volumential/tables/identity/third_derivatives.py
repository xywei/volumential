# SPDX-License-Identifier: MIT
"""Third target derivatives of the 2D and 3D biharmonic kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from volumential.tables.identity._derivatives import (
    _cubic_line_moments,
    _DirectionalBase,
    _norm_2d_offsets,
    _planar_third_edge,
    _trace_vector,
)


__all__ = ["DistanceThirdDerivativeChannel", "PowerLogThirdDerivativeChannel"]


@dataclass(frozen=True)
class DistanceThirdDerivativeChannel(_DirectionalBase):
    """3D channel ``scale * d_i d_j d_k r`` for ordered target axes *component*."""

    component: tuple[int, int, int]
    scale: float = -1.0 / (8.0 * math.pi)
    _dim = 3
    _order = 3

    def displacement_kernel(
        self, d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, r2: np.ndarray
    ) -> np.ndarray:
        """``(delta d)_ijk / r^3 - 3 d_i d_j d_k / r^5`` at offsets ``d``."""
        r = np.sqrt(r2)
        n = [d / r for d in (d0, d1, d2)]
        i, j, k = self.component
        if i == j == k:
            a, b = (n[axis] for axis in range(3) if axis != i)
            return 3.0 * n[i] * (a * a + b * b) / r / r
        return (_trace_vector(self.component, n) - 3.0 * n[i] * n[j] * n[k]) / r / r


@dataclass(frozen=True)
class PowerLogThirdDerivativeChannel(_DirectionalBase):
    """2D channel ``scale * d_i d_j d_k (r^2 log r)`` for axes *component*."""

    component: tuple[int, int, int]
    scale: float = 1.0 / (8.0 * math.pi)
    _dim = 2
    _order = 3

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``-2 (delta d)_ijk / r^2 + 4 d_i d_j d_k / r^4`` at ``d = u - xi``."""
        big, s, t2 = _norm_2d_offsets(d0, d1)
        i, j, k = self.component
        if i == j == k:
            other = s[1 - i]
            value = -2.0 * s[i] * (t2 + 2.0 * other * other) / (t2 * t2)
        else:
            a, b = (i, k) if i == j else (k, i)
            value = 2.0 * s[b] * (s[a] * s[a] - s[b] * s[b]) / (t2 * t2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(big > 0.0, value / big, 0.0)

    def edge_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, normal_axis: int
    ) -> np.ndarray:
        """Closed-form edge moments ``(n, N)`` along ``[-1, 1]``."""
        return _planar_third_edge(self.component, height, axial, n, normal_axis)


_ = _cubic_line_moments
