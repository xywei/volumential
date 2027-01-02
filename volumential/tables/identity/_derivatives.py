# SPDX-License-Identifier: MIT
"""Shared second- and third-derivative biharmonic line, edge, and channel core.

3D face moments for second and third biharmonic derivatives delegate directly
to the compiled Loopty kernels of :mod:`volumential.tables.identity.family_spatial`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from volumential.tables.identity.channels import (
    InverseDistanceChannel,
    _euler_box_moments,
    _legendre_derivative_moments,
    _prolate_coords,
)
from volumential.tables.identity.family_spatial import _CompiledFaceChannel
from volumential.tables.identity.family_terms import power
from volumential.tables.identity.log_channel import (
    LogDistanceChannel,
    _legendre_q_complex,
    _log_segment_moments,
)
from volumential.tables.identity.region import PlanarFace


def _require_component(component: object, order: int, dim: int) -> None:
    if not (isinstance(component, tuple) and len(component) == order
            and all(type(a) is int and 0 <= a < dim for a in component)
            and list(component) == sorted(component)):
        raise ValueError(
            f"component must be an ordered {order}-tuple of axes in "
            f"0..{dim - 1}, got {component!r}")


def _trace_vector(
    component: tuple[int, int, int], d: Sequence[np.ndarray]
) -> np.ndarray | float:
    i, j, k = component
    return sum((d[c] for a, b, c in ((i, j, k), (i, k, j), (j, k, i)) if a == b),
               0.0)


def _prolate_line(
    dist2: np.ndarray, axial: np.ndarray, n: int
) -> tuple[np.ndarray, ...]:
    d2, _eta, rp, rm, lm1, lam, mu, p, q = _prolate_coords(dist2, axial, n, n)
    l2m1 = lm1 * (lm1 + 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(l2m1 > 0.0, d2 / l2m1, 1.0 - mu * mu)
    c, along, across = 2.0 / (rp * rm), np.empty_like(p), np.empty_like(p)
    along[0], across[0] = -c * mu, c * lam * w
    for b in range(1, p.shape[0]):
        along[b] = c * b * (lam * p[b - 1] * q[b] - mu * p[b] * q[b - 1])
        across[b] = c * b * (
            lam * w * p[b] * (q[b - 1] - lam * q[b])
            + mu * l2m1 * (p[b - 1] - mu * p[b]) * q[b])
    return d2, rp, rm, lam, mu, l2m1, w, p, q, along, across


def _line_moments(
    dist2: np.ndarray, axial: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moments ``(n, N)`` of ``1/r``, ``d_l / r^3`` and ``delta^2 / r^3``."""
    *_, p, q, along, across = _prolate_line(dist2, axial, n)
    return 2.0 * p * q, along, across


def _cubic_line_moments(
    dist2: np.ndarray, axial: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Moments ``(n, N)`` of ``l/r^3``, ``d^2/r^3``, ``d^2 l/r^5``, ``d^4/r^5``."""
    d2, rp, rm, lam, mu, lam2_m1, w, p, q, along, across = _prolate_line(
        dist2, axial, n)
    dp = _legendre_derivative_moments(p, 0)
    ddp, s = _legendre_derivative_moments(dp, 0), np.empty_like(q)
    s[0] = 1.0
    if n > 1:
        s[1] = lam - lam2_m1 * q[0]
    near = lam2_m1 * n * n < 0.5
    for b in range(1, n):
        s[b] = np.where(near, s[b], b * (q[b - 1] - lam * q[b]))
        if b + 1 < n:
            s[b + 1] = s[b - 1] - (2 * b + 1) * lam2_m1 * q[b]
    sep = rp * rm
    lam2, mu2, ratio, c = lam * lam, mu * mu, d2 / sep, 2.0 / (3.0 * sep * sep)
    nb = (np.arange(n) * np.arange(1, n + 1)).astype(np.float64)[:, None]
    along5 = c * ((lam2 * w * w - mu2 * d2) * dp * s
                  + ratio * lam * w * (lam2 + 3.0 * mu2) * dp * q
                  - ratio * mu * (3.0 * lam2 + mu2) * p * s
                  - 2.0 * d2 * nb * lam * mu * p * q)
    across5 = c * (lam * w * ((lam2 + 1.0) * w + 2.0 * (lam2 + mu2) * ratio) * p * s
                   + w * d2 * (nb * lam2 * p * q + 2.0 * lam * mu * dp * s)
                   + d2 * (d2 + 2.0 * (lam2 + mu2) * ratio) * mu * dp * q
                   + d2 * d2 * mu2 * ddp * q)
    return along, across, along5, across5


def _norm_2d_offsets(
    d0: np.ndarray, d1: np.ndarray
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], np.ndarray]:
    a0, a1 = np.asarray(d0, dtype=np.float64), np.asarray(d1, dtype=np.float64)
    big = np.maximum(np.abs(a0), np.abs(a1))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (np.where(big > 0.0, a0 / big, 0.0), np.where(big > 0.0, a1 / big, 0.0))
    return big, s, np.where(big > 0.0, s[0] * s[0] + s[1] * s[1], 1.0)


def _planar_hessian_edge(
    component: tuple[int, int], height: np.ndarray, axial: np.ndarray,
    n: int, normal_axis: int,
) -> np.ndarray:
    h, eta = (np.asarray(v, dtype=np.float64).ravel() for v in (height, axial))
    if n == 0 or h.size == 0:
        return np.empty((n, h.size))
    scaled, off = np.zeros((n, h.size), dtype=np.complex128), np.flatnonzero(h != 0)
    if off.size:
        scaled[:, off] = np.abs(h[off]) * _legendre_q_complex(
            eta[off] + 1j * np.abs(h[off]), n)
    if component[0] != component[1]:
        return -4.0 * np.sign(h) * np.real(scaled)
    out = 2.0 * _log_segment_moments(h, eta, n)
    same = component[0] == normal_axis
    out[0] += 2.0 if same else 6.0
    return out + (-4.0 if same else 4.0) * np.imag(scaled)


def _planar_third_edge(
    component: tuple[int, int, int], height: np.ndarray, axial: np.ndarray,
    n: int, normal_axis: int,
) -> np.ndarray:
    h, eta = (np.asarray(v, dtype=np.float64).ravel() for v in (height, axial))
    out, live = np.zeros((n, h.size)), np.flatnonzero((h != 0) | (np.abs(eta) != 1))
    if n == 0 or live.size == 0:
        return out
    hl = h[live]
    z = eta[live] + 1j * np.abs(hl)
    q, over = _legendre_q_complex(z, n), np.abs(hl) / ((z - 1.0) * (z + 1.0))
    slope = np.empty_like(q)
    slope[0] = -over
    for b in range(1, n):
        slope[b] = b * (z * q[b] - q[b - 1]) * over
    sr, si, qr, qi = np.real(slope), np.imag(slope), np.real(q), np.imag(q)
    vals = (4.0 * (qr + si), -4.0 * np.sign(hl) * sr, 4.0 * (qr - si),
            4.0 * np.sign(hl) * (2.0 * qi + sr))
    out[:, live] = vals[sum(axis == normal_axis for axis in component)]
    return out


class _DirectionalBase:
    """Shared base for 2D/3D biharmonic 2nd/3rd derivative channels."""

    component: tuple[int, ...]
    scale: float
    _dim: int
    _order: int

    def __post_init__(self) -> None:
        """Validate *component* as an ordered tuple of axes."""
        _require_component(self.component, self._order, self._dim)

    @property
    def dim(self) -> int:
        """Spatial dimension."""
        return self._dim

    @property
    def degree(self) -> int:
        """Homogeneity degree."""
        return (1 if self._dim == 3 else 2) - self._order

    center_potential: Any = 0.0
    target_derivative: None = None
    has_log_term: Any = False

    @property
    def threshold_channel(self) -> InverseDistanceChannel | LogDistanceChannel:
        """Potential whose route threshold these tables take."""
        return InverseDistanceChannel() if self._dim == 3 else LogDistanceChannel()

    def face_channel(self, normal_axis: int) -> Any:
        """Face moments on faces normal to *normal_axis* via Loopty kernels."""
        k = power(1, 3)
        for ax in self.component:
            k = k.diff(ax)
        return _CompiledFaceChannel(k, normal_axis)

    def volume_moments(
        self, xi: np.ndarray, faces: Sequence[PlanarFace],
        boundary_values: Sequence[np.ndarray | None], n: int,
    ) -> np.ndarray:
        """Volume moments by the Euler identity."""
        src = ({0: 8.0} if self._dim == 2 and self.has_log_term else None)
        return _euler_box_moments(
            self._dim, xi, faces, boundary_values, n, float(4 - self._order),
            source=src)

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """Cardinal log term ``(q, q, T)``."""
        return (2.0 if self.has_log_term else 0.0) * LogDistanceChannel().log_term(
            xi, change_of_basis)
