# SPDX-License-Identifier: MIT
"""Homogeneous channels and shared Legendre-Euler recurrences."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, runtime_checkable

import numpy as np

from volumential.tables.identity.legendre import gauss_rule, legendre_values
from volumential.tables.identity.region import PlanarFace


__all__ = ["HomogeneousChannel", "InverseDistanceChannel"]

_Q_FORWARD_GROWTH_LIMIT, _MILLER_HALF_LOG = 1e3, 0.5 * math.log(1e18)


class _ChannelCommon(Protocol):
    @property
    def dim(self) -> int: ...
    @property
    def degree(self) -> int: ...
    @property
    def scale(self) -> float: ...
    @property
    def center_potential(self) -> float: ...


@runtime_checkable
class HomogeneousChannel(_ChannelCommon, Protocol):
    """A 3D homogeneous kernel and its Legendre moments on ``[-1, 1]^3``."""

    def kernel(self, r2: np.ndarray) -> np.ndarray:
        """Unscaled kernel values at squared distances *r2*."""
        ...

    def segment_moments(
        self, dist2: np.ndarray, axial: np.ndarray, n_moments: int,
        n_distance: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Moments along ``[-1, 1]``."""
        ...

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments ``(n, n, N)`` by in-face recurrence."""
        ...

    def face_moments_semianalytic(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray,
        n: int, gauss_axis: int, n_nodes: int,
    ) -> np.ndarray:
        """Face moments ``(n, n, N)``, Gauss in *gauss_axis* only."""
        ...

    def volume_moments(
        self, xi: np.ndarray, faces: Sequence[PlanarFace],
        face_values: Sequence[np.ndarray | None], n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^3, T)`` from face moments."""
        ...


@lru_cache(maxsize=64)
def _box_levels(dim: int, n: int) -> tuple[dict[str, np.ndarray], ...]:
    pad = n**dim
    alphas = np.array(list(np.ndindex(*((n,) * dim))), int).reshape(-1, dim)
    totals, strides = alphas.sum(axis=1), np.array([n ** (dim - 1 - k)
                                                    for k in range(dim)], int)
    levels = []
    for total in range(dim * (n - 1) + 1):
        al = alphas[totals == total]
        idx = al @ strides
        lev: dict[str, np.ndarray] = {"idx": idx}
        for k in range(dim):
            oth, st = [j for j in range(dim) if j != k], int(strides[k])
            lev[f"m{k}"] = np.where(al[:, k] >= 1, idx - st, pad)
            lev[f"mm{k}"] = np.where(al[:, k] >= 2, idx - 2 * st, pad)
            lev[f"c{k}"] = (2 * al[:, k] - 1).astype(np.float64)[:, None]
            lev[f"s{k}"] = np.where(al[:, k] % 2 == 0, 1.0, -1.0)[:, None]
            lev[f"k{k}"] = np.flatnonzero(al[:, k] >= 1)
            lev[f"f{k}"] = (al[:, oth[0]] if dim == 2
                            else al[:, oth[0]] * n + al[:, oth[1]])
        levels.append(lev)
    return tuple(levels)


def _euler_box_moments(
    dim: int, xi: np.ndarray, faces: Sequence[PlanarFace],
    boundary_values: Sequence[np.ndarray | None], n: int, base: float,
    source: Mapping[int, float | np.ndarray] | None = None,
    target_derivative: int | None = None,
    source_full: np.ndarray | None = None,
) -> np.ndarray:
    x = np.asarray(xi, dtype=np.float64)
    n_t, pad = x.shape[0], n**dim
    big = np.zeros((pad + 1, n_t))
    s = [np.zeros((pad + 1, n_t)) for _ in range(dim)]
    weighted: list[list[np.ndarray | None]] = [[None, None] for _ in range(dim)]
    raw: list[list[np.ndarray | None]] = [[None, None] for _ in range(dim)]
    for face, vals in zip(faces, boundary_values, strict=True):
        if vals is not None:
            k, slot = face.normal_axis, 0 if face.side > 0 else 1
            raw[k][slot] = vals
            weighted[k][slot] = (1.0 - face.side * x[:, k]) * vals
    for total, lev in enumerate(_box_levels(dim, n)):
        idx = lev["idx"]
        for k in range(dim):
            kk = lev[f"k{k}"]
            if kk.size:
                s[k][idx[kk]] = (s[k][lev[f"mm{k}"][kk]]
                                 + lev[f"c{k}"][kk] * big[lev[f"m{k}"][kk]])
        acc = np.zeros((idx.size, n_t))
        for k in range(dim):
            plus, minus = weighted[k]
            if plus is not None:
                acc += plus[lev[f"f{k}"]]
            if minus is not None:
                acc += lev[f"s{k}"] * minus[lev[f"f{k}"]]
            acc -= s[k][lev[f"m{k}"]] - x[:, k] * s[k][idx]
        if source is not None and total in source:
            acc -= source[total]
        if source_full is not None:
            acc -= source_full[idx]
        big[idx] = acc / (base + total)
    if target_derivative is None:
        return big[:pad]
    plus, minus = raw[target_derivative]
    if plus is None or minus is None:
        raise ValueError("a gradient needs both faces normal to its axis")
    al = np.array(list(np.ndindex(*((n,) * dim))), dtype=np.int64).reshape(-1, dim)
    oth = [j for j in range(dim) if j != target_derivative]
    other = al[:, oth[0]] if dim == 2 else al[:, oth[0]] * n + al[:, oth[1]]
    sign = np.where(al[:, target_derivative] % 2 == 0, 1.0, -1.0)[:, None]
    return s[target_derivative][:pad] - plus[other] + sign * minus[other]


def _legendre_derivative_moments(moments: np.ndarray, axis: int) -> np.ndarray:
    m = np.moveaxis(moments, axis, 0)
    out = np.zeros_like(m)
    for b in range(1, m.shape[0]):
        out[b] = (2 * b - 1) * m[b - 1] + (out[b - 2] if b > 1 else 0.0)
    return np.moveaxis(out, 0, axis)


class _SpatialPowerBase:
    """Shared 3D radial power channel methods (``1/r`` and odd ``r^p``)."""

    dim = 3
    target_derivative: int | None
    power: int

    @property
    def degree(self) -> int:
        """Homogeneity degree."""
        return int(self.power) - (self.target_derivative is not None)

    def kernel(self, r2: np.ndarray) -> np.ndarray:
        """Unscaled potential kernel ``r^power``."""
        val = np.asarray(r2, dtype=np.float64)
        out = 1.0 / np.sqrt(val) if self.power == -1 else np.sqrt(val)
        for _ in range(max(0, int(self.power)) // 2):
            out = out * val
        return out

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments ``(n, n, N)`` of ``r^power`` by in-face recurrences."""
        if self.power == -1:
            return _face_recurrence(height, eta0, eta1, n)[0]
        return _odd_power_face_recurrence(height, eta0, eta1, n, int(self.power))

    def face_moments_semianalytic(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray,
        n: int, gauss_axis: int, n_nodes: int,
    ) -> np.ndarray:
        """Semi-analytic face moments ``(n, n, N)`` of ``r^power``."""
        return _semianalytic_face_moments(
            height, eta0, eta1, n, gauss_axis, n_nodes, power=int(self.power))

    def volume_moments(
        self, xi: np.ndarray, faces: Sequence[PlanarFace],
        face_values: Sequence[np.ndarray | None], n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^3, T)`` by the 3D Euler identity."""
        return _euler_box_moments(
            3, xi, faces, face_values, n, float(3 + int(self.power)),
            target_derivative=self.target_derivative)


@dataclass(frozen=True)
class InverseDistanceChannel(_SpatialPowerBase):
    """3D Laplace channel ``1 / (4 pi r)``, or its target gradient."""

    target_derivative: int | None = None
    power = -1
    scale = 1.0 / (4.0 * math.pi)

    def __post_init__(self) -> None:
        """Reject a derivative axis other than 0, 1 and 2."""
        ax = self.target_derivative
        if ax is not None and (isinstance(ax, bool) or ax not in (0, 1, 2)):
            raise ValueError(
                f"target_derivative must be None, 0, 1 or 2, got {ax!r}")

    @property
    def center_potential(self) -> float:
        """Scaled potential of ``[-1, 1]^3`` at its centre (0 for a gradient)."""
        if self.target_derivative is not None:
            return 0.0
        return self.scale * 8.0 * (
            -math.pi / 4.0 + 1.5 * math.log(2.0 + math.sqrt(3.0)))

    def gradient_kernel(self, r2: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """``d/d xi_k (1 / r) = (u_k - xi_k) / r^3``."""
        return offset / (r2 * np.sqrt(r2))

    def segment_moments(
        self, dist2: np.ndarray, axial: np.ndarray, n_moments: int,
        n_distance: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Closed-form segment moments of ``1/r`` and optionally ``r``."""
        return _segment_moments(dist2, axial, n_moments, n_distance, n_moments)


def _semianalytic_face_moments(
    height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray,
    n: int, gauss_axis: int, n_nodes: int, *, power: int = -1,
) -> np.ndarray:
    h, e0, e1 = (np.asarray(v, float).ravel() for v in (height, eta0, eta1))
    nodes, weights = gauss_rule(n_nodes)
    wp = weights[None, :] * legendre_values(nodes, n)
    e_gauss, e_line = (e0, e1) if gauss_axis == 0 else (e1, e0)
    d2 = (h * h)[None, :] + (nodes[:, None] - e_gauss[None, :]) ** 2
    axial = np.broadcast_to(e_line[None, :], (n_nodes, h.size))
    seg = (_odd_power_segment_moments(d2, axial, n, power)[-1] if power > 0
           else _segment_moments(d2, axial, n, 0, n)[0])
    out = np.einsum("gs,lsn->gln", wp, seg.reshape(n, n_nodes, h.size))
    return out if gauss_axis == 0 else np.ascontiguousarray(out.transpose(1, 0, 2))


def _banded_mul_shift(
    moments: np.ndarray, eta: np.ndarray, n_out: int
) -> np.ndarray:
    out = np.empty((n_out, eta.size))
    out[0] = moments[1] - eta * moments[0]
    for k in range(1, n_out):
        out[k] = (((k + 1) * moments[k + 1] + k * moments[k - 1]) / (2 * k + 1)
                  - eta * moments[k])
    return out


def _face_recurrence(
    height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    from volumential.tables.identity.family_spatial import (
        _FACES_PER_CALL,
        _NearFaces,
    )

    h, e0, e1 = (np.asarray(v, float).ravel() for v in (height, eta0, eta1))
    inv, dist = np.empty((n, n, h.size)), np.empty((n, n, h.size))
    for s in range(0, h.size, _FACES_PER_CALL):
        p = slice(s, s + _FACES_PER_CALL)
        nf = _NearFaces(h[p], np.stack([e0[p], e1[p]]), n)
        inv[:, :, p], dist[:, :, p] = nf._radial(-1, n), nf._radial(1, n)
    return inv, dist


_FACES_2D = (
    PlanarFace(0, 1.0, (1,)), PlanarFace(0, -1.0, (1,)),
    PlanarFace(1, 1.0, (0,)), PlanarFace(1, -1.0, (0,)),
)


def _odd_power_face_recurrence(
    height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int, power: int
) -> np.ndarray:
    _, moments = _face_recurrence(height, eta0, eta1, n)
    if power == 1:
        return moments
    h, e0, e1 = (np.asarray(v, float).ravel() for v in (height, eta0, eta1))
    nf, h2 = h.size, h * h
    d2 = h2 + np.stack([1.0 - e0, 1.0 + e0, 1.0 - e1, 1.0 + e1]) ** 2
    edges = _odd_power_segment_moments(d2, np.stack([e1, e1, e0, e0]), n, power)
    xi2, below = np.column_stack([e0, e1]), moments.reshape(n * n, nf)
    for s, edge in zip(range(3, power + 1, 2), edges[1:], strict=True):
        ev = [edge[:n].reshape(n, 4, nf)[:, i] for i in range(4)]
        below = _euler_box_moments(
            2, xi2, _FACES_2D, ev, n, float(2 + s), source_full=-s * h2 * below)
    return below.reshape(n, n, nf)


def _prolate_coords(
    dist2: np.ndarray, axial: np.ndarray, n: int, switch_n: int
) -> tuple[np.ndarray, ...]:
    d2, eta = (np.asarray(v, dtype=np.float64).ravel() for v in (dist2, axial))
    rp, rm = np.sqrt(d2 + (eta - 1.0) ** 2), np.sqrt(d2 + (eta + 1.0) ** 2)
    lam_m1 = np.empty_like(d2)
    ins, bey, bef = np.abs(eta) <= 1.0, eta > 1.0, eta < -1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        lam_m1[ins] = 0.5 * (d2[ins] / (rp[ins] + (1.0 - eta[ins]))
                             + d2[ins] / (rm[ins] + (1.0 + eta[ins])))
        lam_m1[bey] = 0.5 * (rp[bey] + (eta[bey] - 1.0)
                             + d2[bey] / (rm[bey] + (1.0 + eta[bey])))
        lam_m1[bef] = 0.5 * (rm[bef] + (-1.0 - eta[bef])
                             + d2[bef] / (rp[bef] + (1.0 - eta[bef])))
    lam, mu = lam_m1 + 1.0, eta / (lam_m1 + 1.0)
    with np.errstate(divide="ignore", over="ignore"):
        q0 = 0.5 * np.log1p(2.0 / lam_m1)
    tiny = np.flatnonzero(lam_m1 < 1e-300)
    if tiny.size:
        with np.errstate(divide="ignore"):
            s_in = 0.5 * (1.0 / (rp[tiny] + (1.0 - eta[tiny]))
                          + 1.0 / (rm[tiny] + (1.0 + eta[tiny])))
            q0[tiny] = 0.5 * (np.log(2.0 + lam_m1[tiny])
                              - (np.log(d2[tiny]) + np.log(s_in)))
    lm1 = np.maximum(lam_m1, 1e-300)
    log_rho = np.log1p(lm1 + np.sqrt(lm1 * (lm1 + 2.0)))
    with np.errstate(invalid="ignore", over="ignore"):
        q = _legendre_q_recurrence(lam, q0, log_rho, n, switch_n + 1)
        p = legendre_values(mu, n)
    return d2, eta, rp, rm, lam_m1, lam, mu, p, q


def _segment_moments(
    dist2: np.ndarray, axial: np.ndarray, n_moments: int,
    n_distance: int, switch_n: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    if n_distance and n_moments < n_distance + 2:
        raise ValueError("distance moments need n_moments >= n_distance + 2")
    d2, eta, rp, rm, _lm1, _lam, _mu, p, q = _prolate_coords(
        dist2, axial, n_moments, switch_n)
    with np.errstate(invalid="ignore"):
        f = 2.0 * p * q
        if not n_distance:
            return f, None
        e = np.empty((n_distance, d2.size))
        e[0] = 0.5 * ((1.0 - eta) * rp + (1.0 + eta) * rm + d2 * f[0])
        mm = _banded_mul_shift(f, eta, n_distance + 1)
        for b in range(1, n_distance):
            e[b] = (mm[b - 1] - mm[b + 1]) / (2 * b + 1)
    on = np.flatnonzero((d2 == 0.0) & (np.abs(eta) <= 1.0))
    if on.size:
        eo = eta[on]
        po = legendre_values(eo, n_distance + 2)
        tail = np.empty((n_distance + 1, eo.size))
        tail[0] = 1.0 - eo
        for k in range(1, n_distance + 1):
            tail[k] = (po[k - 1] - po[k + 1]) / (2 * k + 1)
        e[0, on] = 1.0 + eo * eo
        for b in range(1, n_distance):
            e[b, on] = 2.0 * (tail[b - 1] - tail[b + 1]) / (2 * b + 1)
        if n_distance > 1:
            e[1, on] -= 2.0 / 3.0
    return f, e


def _odd_power_segment_moments(
    dist2: np.ndarray, axial: np.ndarray, n: int, power: int
) -> list[np.ndarray]:
    d2, eta = (np.asarray(v, dtype=np.float64).ravel() for v in (dist2, axial))
    top = n + power - 1
    _, e = _segment_moments(d2, eta, top + 2, top, top)
    assert e is not None
    out, right, left = [e], 1.0 - eta, 1.0 + eta
    r2p, r2m = d2 + right * right, d2 + left * left
    end_p, end_m = right * np.sqrt(r2p), left * np.sqrt(r2m)
    for s in range(3, power + 1, 2):
        top -= 2
        shifted = _banded_mul_shift(out[-1], eta, top + 1)
        end_p, end_m, e = end_p * r2p, end_m * r2m, np.empty((top, eta.size))
        e[0] = (end_p + end_m + s * d2 * out[-1][0]) / (1.0 + s)
        for b in range(1, top):
            e[b] = s * (shifted[b - 1] - shifted[b + 1]) / (2 * b + 1)
        out.append(e)
    return out


def _legendre_q_recurrence(
    z: np.ndarray, q0: np.ndarray, log_rho: np.ndarray, n: int, growth_deg: int
) -> np.ndarray:
    dtype = np.result_type(z, q0, np.float64)
    out = np.empty((n, z.size), dtype=dtype)
    out[0] = q0
    if n == 1:
        return out
    with np.errstate(over="ignore"):
        forward = 2.0 * growth_deg * log_rho <= math.log(_Q_FORWARD_GROWTH_LIMIT)
    fwd, bwd = np.flatnonzero(forward), np.flatnonzero(~forward)
    if fwd.size:
        zf, prev = z[fwd], q0[fwd]
        cur = out[1, fwd] = zf * prev - 1.0
        for b in range(1, n - 1):
            prev, cur = cur, ((2 * b + 1) * zf * cur - b * prev) / (b + 1)
            out[b + 1, fwd] = cur
    if bwd.size:
        zb, ratio = z[bwd], np.zeros(bwd.size, dtype=dtype)
        start = np.maximum(
            (n - 1) + np.ceil(_MILLER_HALF_LOG / log_rho[bwd]).astype(int), n)
        ratios = np.empty((n, bwd.size), dtype=dtype)
        for b in range(int(start.max()), 0, -1):
            ratio = np.where(
                b <= start, b / ((2 * b + 1) * zb - (b + 1) * ratio), 0.0)
            if b < n:
                ratios[b] = ratio
        cur = q0[bwd]
        for b in range(1, n):
            out[b, bwd] = cur = cur * ratios[b]
    return out
