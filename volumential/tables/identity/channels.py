# SPDX-License-Identifier: MIT
r"""Homogeneous channels for the identity table builder.

A channel is a kernel ``k(r)`` homogeneous of some degree in the distance
``r``, together with the moments the identity builder needs of it, in the
tensor Legendre basis of the reference box ``[-1, 1]^3``:

* **segment moments** ``f_b = int_{-1}^{1} P_b(w) k(r(w)) dw`` along a line
  segment, ``r(w) = sqrt(delta^2 + (w - eta)^2)``;
* **face moments** ``F_beta = int_{[-1,1]^2} P_{beta_0} P_{beta_1} k(r) dv``
  over a square at height ``h`` from the target;
* **volume moments** ``J_alpha = int_B P_{alpha_0} P_{alpha_1} P_{alpha_2}
  k(|u - xi|) du``.

The volume moments follow from the face moments by the Legendre form of the
Euler identity for homogeneous functions (the divergence theorem applied to
``(u - xi) p(u) k(|u - xi|)``):

.. math::

    (d + \deg k + |\alpha|) J_\alpha
    = \mathrm{Bd}_\alpha
      - \sum_k \bigl(S^{(k)}_{\alpha - e_k} - \xi_k S^{(k)}_\alpha\bigr),

with ``S^(k)_alpha`` the moment of ``P'_{alpha_k}`` in axis ``k`` (a running
sum of lower moments) and ``Bd_alpha`` the face moments weighted by the face
heights.  The face moments follow in the same way from the segment moments
along the four edges, or are computed semi-analytically (Gauss in one in-face
axis, the segment closed form in the other).

This module holds the 3D channel ``1/r``, :class:`InverseDistanceChannel`
(scaled to the Laplace Green's function ``1/(4 pi r)``), and the segment, face and
volume recurrences it shares with the odd powers of ``r`` of
:mod:`volumential.tables.identity.polyharmonic`.  The protocol
:class:`HomogeneousChannel` is the interface every 3D channel implements.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, runtime_checkable

import numpy as np

from volumential.tables.identity.legendre import gauss_rule, legendre_values
from volumential.tables.identity.region import PlanarFace


__all__ = ["HomogeneousChannel", "InverseDistanceChannel"]

#: ``Q_b`` is computed by forward recurrence where its homogeneous growth over
#: the degrees needed, ``rho(lambda)^(2(n+1))``, is at most this; else backward.
_Q_FORWARD_GROWTH_LIMIT = 1e3

#: Half of ``ln(1e18)``: the Miller start depth beyond the highest degree is
#: ``ceil(this / ln rho(lambda))``, for a relative truncation below ``1e-18``.
_MILLER_HALF_LOG = 0.5 * math.log(1e18)

#: Below this ``lambda - 1``, ``Q_0 = ln((lambda + 1) / (lambda - 1)) / 2`` is
#: taken as a difference of logarithms (``2 / (lambda - 1)`` would overflow),
#: with ``ln(lambda - 1)`` formed from factors that stay representable
#: (``lambda - 1`` itself may be subnormal or round to zero).
_TINY_LAMBDA_OFFSET = 1e-300


@runtime_checkable
class HomogeneousChannel(Protocol):
    """A homogeneous kernel and its Legendre moments on the reference box.

    A kernel that depends on the direction, as those of
    :class:`~volumential.tables.identity.second_derivatives.DistanceHessianChannel`
    do, has ``displacement_kernel(d0, d1, d2, r2)`` in place of :meth:`kernel`,
    takes its face moments from the channel that ``face_channel(normal_axis)``
    gives, and names the potential whose route threshold it takes as its
    ``threshold_channel``.
    """

    @property
    def dim(self) -> int:
        """Spatial dimension the channel lives in."""
        ...

    @property
    def degree(self) -> int:
        """Degree of homogeneity of the kernel in ``r`` (``-1`` for ``1/r``)."""
        ...

    @property
    def scale(self) -> float:
        """Constant the moments are multiplied by to give the physical kernel."""
        ...

    @property
    def center_potential(self) -> float:
        """Scaled potential of the unit-density reference box at its centre."""
        ...

    def kernel(self, r2: np.ndarray) -> np.ndarray:
        """Unscaled kernel values at squared distances *r2*."""
        ...

    def segment_moments(
        self,
        dist2: np.ndarray,
        axial: np.ndarray,
        n_moments: int,
        n_distance: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Moments along the segment ``[-1, 1]`` of a line (see the module)."""
        ...

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments of shape ``(n, n, N)`` by the in-face recurrence."""
        ...

    def face_moments_semianalytic(
        self,
        height: np.ndarray,
        eta0: np.ndarray,
        eta1: np.ndarray,
        n: int,
        gauss_axis: int,
        n_nodes: int,
    ) -> np.ndarray:
        """Face moments of shape ``(n, n, N)``, Gauss in *gauss_axis* only."""
        ...

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        face_values: Sequence[np.ndarray | None],
        n: int,
    ) -> np.ndarray:
        """Volume moments of shape ``(n^3, T)`` from the face moments."""
        ...


# {{{ index sets of the recurrences


@lru_cache(maxsize=64)
def _face_levels(n: int) -> tuple[dict[str, np.ndarray], ...]:
    """Index sets of the in-face recurrence, flat index ``b0 n + b1``.

    Index ``n * n`` is a padding slot that always holds zero, so that the
    recurrence can read "the moment below" without branching at degree 0.
    """
    pad = n * n
    levels = []
    for total in range(2 * n - 1):
        b0 = np.arange(max(0, total - n + 1), min(n - 1, total) + 1, dtype=np.int64)
        b1 = total - b0
        idx = b0 * n + b1
        lev = {
            "b0": b0,
            "b1": b1,
            "idx": idx,
            "m0": np.where(b0 >= 1, idx - n, pad),
            "mm0": np.where(b0 >= 2, idx - 2 * n, pad),
            "m1": np.where(b1 >= 1, idx - 1, pad),
            "mm1": np.where(b1 >= 2, idx - 2, pad),
            "s0": np.where(b0 % 2 == 0, 1.0, -1.0)[:, None],
            "s1": np.where(b1 % 2 == 0, 1.0, -1.0)[:, None],
            "along0": np.flatnonzero(b0 >= 1),
            "along1": np.flatnonzero(b0 == 0),
        }
        levels.append(lev)
    return tuple(levels)


@lru_cache(maxsize=64)
def _volume_levels(n: int) -> tuple[dict[str, np.ndarray], ...]:
    """Index sets of the volume recurrence, flat index ``a0 n^2 + a1 n + a2``."""
    pad = n**3
    alphas = np.array(list(np.ndindex(n, n, n)), dtype=np.int64).reshape(-1, 3)
    totals = alphas.sum(axis=1)
    strides = (n * n, n, 1)
    levels = []
    for total in range(3 * n - 2):
        al = alphas[totals == total]
        idx = al[:, 0] * n * n + al[:, 1] * n + al[:, 2]
        lev: dict[str, np.ndarray] = {"idx": idx}
        for k in range(3):
            others = [j for j in range(3) if j != k]
            lev[f"m{k}"] = np.where(al[:, k] >= 1, idx - strides[k], pad)
            lev[f"mm{k}"] = np.where(al[:, k] >= 2, idx - 2 * strides[k], pad)
            lev[f"c{k}"] = (2 * al[:, k] - 1).astype(np.float64)[:, None]
            lev[f"s{k}"] = np.where(al[:, k] % 2 == 0, 1.0, -1.0)[:, None]
            lev[f"k{k}"] = np.flatnonzero(al[:, k] >= 1)
            lev[f"f{k}"] = al[:, others[0]] * n + al[:, others[1]]
        levels.append(lev)
    return tuple(levels)


# }}}


@dataclass(frozen=True)
class InverseDistanceChannel:
    """The channel ``1/r`` in 3D, scaled to the Laplace kernel ``1/(4 pi r)``.

    :attr target_derivative: ``None`` for the potential; ``0``, ``1`` or
        ``2`` for its derivative with respect to that target coordinate (the
        kernels ``Laplace-Dx``, ``Laplace-Dy`` and ``Laplace-Dz``).

    Segment moments use the closed form (Heine's expansion of ``1/|x - y|`` in
    prolate spheroidal harmonics, integrated against ``P_b``; see Hobson,
    *The Theory of Spherical and Ellipsoidal Harmonics*, 1931):

        ``f_b = 2 P_b(mu) Q_b(lambda)``,

    ``lambda = (r_+ + r_-) / 2`` and ``mu = eta / lambda`` the prolate
    coordinates of the target relative to the segment.  ``Q_b(lambda)`` is
    the minimal solution of the Legendre recurrence, computed backward by
    Miller's algorithm normalized by ``Q_0`` (Gautschi, SIAM Review 9, 1967),
    or forward where the target is so close to the segment that the
    recurrence barely grows.  The distance moments ``e_b = int P_b r`` that
    the faces need are a banded combination of the ``f_b``.

    A derivative channel shares the segment and face moments of ``1/r``; its
    volume moments are the target derivatives of the potential's, by one
    integration by parts (:meth:`volume_moments`).
    """

    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Reject a derivative axis other than 0, 1 and 2."""
        axis = self.target_derivative
        if axis is not None and (isinstance(axis, bool) or axis not in (0, 1, 2)):
            raise ValueError(
                f"target_derivative must be None, 0, 1 or 2, got {axis!r}")

    @property
    def dim(self) -> int:
        """Spatial dimension (3)."""
        return 3

    @property
    def degree(self) -> int:
        """The degree of homogeneity, ``-1`` (``-2`` for a derivative)."""
        return -1 if self.target_derivative is None else -2

    @property
    def scale(self) -> float:
        """``1 / (4 pi)``, the Laplace normalization."""
        return 1.0 / (4.0 * math.pi)

    @property
    def center_potential(self) -> float:
        """``int_{[-1,1]^3} du / (4 pi |u|) = 3 ln(2 + sqrt 3) / pi - 1/2``.

        The classical closed form for a cube at its centre; a gradient
        vanishes there by symmetry.
        """
        if self.target_derivative is not None:
            return 0.0
        return self.scale * 8.0 * (-math.pi / 4.0
                                   + 1.5 * math.log(2.0 + math.sqrt(3.0)))

    def kernel(self, r2: np.ndarray) -> np.ndarray:
        """``1 / r`` at squared distances *r2*.

        Also for a derivative channel, whose moments are those of ``1/r``;
        its own kernel is :meth:`gradient_kernel`.
        """
        return 1.0 / np.sqrt(r2)

    def gradient_kernel(self, r2: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """``d/d xi_k (1 / |u - xi|) = (u_k - xi_k) / r^3``.

        :arg r2: squared distances ``|u - xi|^2``.
        :arg offset: ``u_k - xi_k``, source minus target along the derivative
            axis ``k``, broadcastable against *r2*.
        """
        return offset / (r2 * np.sqrt(r2))

    # {{{ segments

    def segment_moments(
        self,
        dist2: np.ndarray,
        axial: np.ndarray,
        n_moments: int,
        n_distance: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Closed-form moments of ``1/r`` and ``r`` along ``[-1, 1]``.

        :arg dist2: squared distance of each target from the segment's line.
        :arg axial: each target's coordinate along the line.
        :arg n_moments: number of moments ``f_b = int P_b / r`` (``b < n``).
        :arg n_distance: number of moments ``e_b = int P_b r`` wanted; needs
            ``n_moments >= n_distance + 2``.
        :returns: ``(f, e)`` of shapes ``(n_moments, N)`` and
            ``(n_distance, N)`` (``e`` is ``None`` when *n_distance* is 0).
        """
        return _segment_moments(dist2, axial, n_moments, n_distance, n_moments)

    # }}}

    # {{{ faces

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments by the in-face Legendre recurrences.

        Two coupled recurrences, ordered by total in-face degree: one for
        ``F = int P_beta / r`` (multiplication by ``v_k - eta_k`` and the
        three-term recurrence) and one for ``R = int P_beta r`` (the in-face
        Euler identity).  Stable forward where the face's homogeneous growth
        ``prod_k |P_{n-1}(eta_k + i |h|)|`` is small; the planner decides.

        :arg height: ``h``, face plane coordinate minus target coordinate.
        :arg eta0: target coordinate along the face's first in-face axis.
        :arg eta1: target coordinate along its second in-face axis.
        :returns: ``F`` of shape ``(n, n, N)``.
        """
        big_f, _ = _face_recurrence(height, eta0, eta1, n)
        return big_f

    def face_moments_semianalytic(
        self,
        height: np.ndarray,
        eta0: np.ndarray,
        eta1: np.ndarray,
        n: int,
        gauss_axis: int,
        n_nodes: int,
    ) -> np.ndarray:
        """Face moments by Gauss in one in-face axis, closed form in the other.

        At each of the *n_nodes* Gauss nodes ``v_s`` of in-face axis
        *gauss_axis*, the line ``v_gauss = v_s`` is a segment whose moments
        are the closed form of :meth:`segment_moments`.

        :returns: ``F`` of shape ``(n, n, N)``.
        """
        return _semianalytic_face_moments(
            height, eta0, eta1, n, gauss_axis, n_nodes
        )

    # }}}

    # {{{ volume

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        face_values: Sequence[np.ndarray | None],
        n: int,
    ) -> np.ndarray:
        r"""Volume moments by the Legendre Euler identity.

        :arg xi: targets of shape ``(T, 3)`` in the reference frame.
        :arg faces: the box faces, as
            :meth:`~volumential.tables.identity.region.AxisAlignedBox.faces`
            lists them.
        :arg face_values: per face, its moments of shape ``(n * n, T)``
            indexed ``b0 n + b1`` along the face's in-face axes, or ``None``
            for a face whose plane contains the target (its weight is zero).
        :returns: ``J`` of shape ``(n^3, T)``, flat index
            ``a0 n^2 + a1 n + a2``.

        For a derivative channel along axis ``k`` the result is ``D_k J``,
        the target derivative of the potential's moments.  Moving
        ``d/d xi_k = -d/d u_k`` onto the polynomial gives

        .. math::

            D_k J_\alpha = S^{(k)}_\alpha - \Phi^{(k,+)}_{\alpha \setminus k}
                + (-1)^{\alpha_k} \Phi^{(k,-)}_{\alpha \setminus k},

        ``S^(k)`` the moments of ``P'_{alpha_k}`` (the running sums of the
        volume recurrence) and ``Phi^(k, +-)`` the face moments of the faces
        ``u_k = +-1``.  Those two faces enter with weight one, also where
        their plane holds the target (there their weight in ``J`` is zero),
        so their values must be given; the other faces enter only ``J``.
        """
        # coefficient d + deg of the potential 1/r, also for a derivative
        return _volume_moments(xi, faces, face_values, n, 2.0,
                               self.target_derivative)

    # }}}


# {{{ helpers of the closed form


def _semianalytic_face_moments(
    height: np.ndarray,
    eta0: np.ndarray,
    eta1: np.ndarray,
    n: int,
    gauss_axis: int,
    n_nodes: int,
    *,
    power: int = -1,
) -> np.ndarray:
    """Semi-analytic face moments of ``r^power``, *power* odd: ``(n, n, N)``."""
    h = np.asarray(height, dtype=np.float64).ravel()
    e0 = np.asarray(eta0, dtype=np.float64).ravel()
    e1 = np.asarray(eta1, dtype=np.float64).ravel()
    nf = h.size
    nodes, weights = gauss_rule(n_nodes)
    wp = weights[None, :] * legendre_values(nodes, n)  # (n, m)
    e_gauss, e_line = (e0, e1) if gauss_axis == 0 else (e1, e0)
    d2 = (h * h)[None, :] + (nodes[:, None] - e_gauss[None, :]) ** 2
    axial = np.broadcast_to(e_line[None, :], (n_nodes, nf))
    if power > 0:
        seg = _odd_power_segment_moments(d2, axial, n, power)[-1]
    else:
        seg, _ = _segment_moments(d2, axial, n, 0, n)
    out = np.einsum("gs,lsn->gln", wp, seg.reshape(n, n_nodes, nf))
    if gauss_axis == 0:
        return out
    return np.ascontiguousarray(np.transpose(out, (1, 0, 2)))


def _banded_mul_shift(
    moments: np.ndarray, eta: np.ndarray, n_out: int
) -> np.ndarray:
    """``int P_k (v - eta) k(r)`` from ``int P_b k(r)`` (three-term recurrence)."""
    out = np.empty((n_out, eta.size))
    out[0] = moments[1] - eta * moments[0]
    for k in range(1, n_out):
        out[k] = (
            ((k + 1) * moments[k + 1] + k * moments[k - 1]) / (2 * k + 1)
            - eta * moments[k]
        )
    return out


def _face_recurrence(
    height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """The coupled in-face recurrences for ``int P_beta / r`` and ``int P_beta r``.

    Body of :meth:`InverseDistanceChannel.face_moments_recurrence`, shared with
    the ``r`` channel of :mod:`volumential.tables.identity.polyharmonic`,
    which needs the second of the two.

    :returns: ``(F, R)``, each of shape ``(n, n, N)``.
    """
    h = np.asarray(height, dtype=np.float64).ravel()
    e0 = np.asarray(eta0, dtype=np.float64).ravel()
    e1 = np.asarray(eta1, dtype=np.float64).ravel()
    nf = h.size
    h2 = h * h
    # four edges: v0 = +-1 (along axis 1, axial e1), v1 = +-1 (along axis 0)
    d2 = np.stack([h2 + (1.0 - e0) ** 2, h2 + (1.0 + e0) ** 2,
                   h2 + (1.0 - e1) ** 2, h2 + (1.0 + e1) ** 2])
    ax = np.stack([e1, e1, e0, e0])
    f_edge, e_edge = _segment_moments(d2, ax, n + 2, n, n)
    assert e_edge is not None
    f_edge = f_edge.reshape(n + 2, 4, nf)
    e_edge = e_edge.reshape(n, 4, nf)
    e0p, e0m, e1p, e1m = (e_edge[:, i] for i in range(4))
    w0p, w0m, w1p, w1m = 1.0 - e0, 1.0 + e0, 1.0 - e1, 1.0 + e1
    f00 = (_edge_term(w0p, f_edge[0, 0]) + _edge_term(w0m, f_edge[0, 1])
           + _edge_term(w1p, f_edge[0, 2]) + _edge_term(w1m, f_edge[0, 3])
           - _height_times_solid_angle(h, e0, e1))

    pad = n * n
    big_f = np.zeros((pad + 1, nf))
    big_r = np.zeros((pad + 1, nf))
    s0 = np.zeros((pad + 1, nf))
    s1 = np.zeros((pad + 1, nf))
    for lev in _face_levels(n):
        b0, b1, idx = lev["b0"], lev["b1"], lev["idx"]
        if idx.size == 1 and idx[0] == 0:
            big_f[0] = f00
        else:
            for sel, b_cur, b_oth, e_cur, ep, em, s_cur, m_key, mm_key in (
                (lev["along0"], b0, b1, e0, e0p, e0m, s0, "m0", "mm0"),
                (lev["along1"], b1, b0, e1, e1p, e1m, s1, "m1", "mm1"),
            ):
                if sel.size:
                    g = b_cur[sel]
                    sign = np.where((g - 1) % 2 == 0, 1.0, -1.0)[:, None]
                    edge = ep[b_oth[sel]] - sign * em[b_oth[sel]]
                    c1 = (2 * g - 1).astype(np.float64)[:, None]
                    c0 = (g - 1).astype(np.float64)[:, None]
                    val = (
                        c1 * (
                            e_cur * big_f[lev[m_key][sel]]
                            + edge
                            - s_cur[lev[m_key][sel]]
                        )
                        - c0 * big_f[lev[mm_key][sel]]
                    )
                    big_f[idx[sel]] = val / g.astype(np.float64)[:, None]
            # running sums of the derivative moments, from R one level down
            for b_cur, s_cur, m_key, mm_key in (
                (b0, s0, "m0", "mm0"),
                (b1, s1, "m1", "mm1"),
            ):
                k_sel = np.flatnonzero(b_cur >= 1)
                if k_sel.size:
                    c = (2 * b_cur[k_sel] - 1).astype(np.float64)[:, None]
                    s_cur[idx[k_sel]] = (
                        s_cur[lev[mm_key][k_sel]] + c * big_r[lev[m_key][k_sel]]
                    )
        bd = (w0p * e0p[b1] + lev["s0"] * (w0m * e0m[b1])
              + w1p * e1p[b0] + lev["s1"] * (w1m * e1m[b0]))
        val = (bd + h2 * big_f[idx]
               - (s0[lev["m0"]] - e0 * s0[idx])
               - (s1[lev["m1"]] - e1 * s1[idx]))
        big_r[idx] = val / float(3 + b0[0] + b1[0])
    return big_f[:pad].reshape(n, n, nf), big_r[:pad].reshape(n, n, nf)


def _odd_power_face_recurrence(
    height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int, power: int
) -> np.ndarray:
    """Face moments ``int P_beta r^power``, *power* odd and positive.

    Those of ``r`` from :func:`_face_recurrence`, then one pass of the in-face
    Euler identity per further power ``s``: ``r^s`` is homogeneous of degree
    ``s`` about the target, and its in-face part about the target's foot
    satisfies ``v . grad r^s = s r^s - s h^2 r^(s-2)``, so that

        ``(2 + s + |beta|) R^s_beta = Bd_beta + s h^2 R^(s-2)_beta
        - sum_k (S_{beta - e_k} - eta_k S_beta)``.

    :returns: an array of shape ``(n, n, N)``.
    """
    _, moments = _face_recurrence(height, eta0, eta1, n)
    if power == 1:
        return moments
    h = np.asarray(height, dtype=np.float64).ravel()
    e0 = np.asarray(eta0, dtype=np.float64).ravel()
    e1 = np.asarray(eta1, dtype=np.float64).ravel()
    nf, h2, pad = h.size, h * h, n * n
    inside = np.stack([1.0 - e0, 1.0 + e0, 1.0 - e1, 1.0 + e1])
    edges = _odd_power_segment_moments(
        h2 + inside**2, np.stack([e1, e1, e0, e0]), n, power)
    below = moments.reshape(pad, nf)
    for s, edge in zip(range(3, power + 1, 2), edges[1:], strict=True):
        # weighted by the target's in-face distance from the edge's line
        w0p, w0m, w1p, w1m = inside[:, None, :] * np.moveaxis(
            edge[:n].reshape(n, 4, nf), 1, 0)
        out = np.zeros((pad + 1, nf))
        s0, s1 = np.zeros((pad + 1, nf)), np.zeros((pad + 1, nf))
        for lev in _face_levels(n):
            b0, b1, idx = lev["b0"], lev["b1"], lev["idx"]
            for b_cur, s_cur, m_key, mm_key in (
                (b0, s0, "m0", "mm0"), (b1, s1, "m1", "mm1"),
            ):
                sel = np.flatnonzero(b_cur >= 1)
                c = (2 * b_cur[sel] - 1).astype(np.float64)[:, None]
                s_cur[idx[sel]] = s_cur[lev[mm_key][sel]] + c * out[lev[m_key][sel]]
            val = (w0p[b1] + lev["s0"] * w0m[b1] + w1p[b0] + lev["s1"] * w1m[b0]
                   + s * h2 * below[idx]
                   - (s0[lev["m0"]] - e0 * s0[idx])
                   - (s1[lev["m1"]] - e1 * s1[idx]))
            out[idx] = val / float(2 + s + b0[0] + b1[0])
        below = out[:pad]
    return below.reshape(n, n, nf)


def _edge_term(weight: np.ndarray, moment: np.ndarray) -> np.ndarray:
    """``weight * moment``, exactly zero where the weight is exactly zero.

    The weight of an edge is the target's in-face distance from the edge's
    line; it is zero for a target in the face's plane on that line, where the
    edge's ``1/r`` moment diverges like ``log`` of that distance and the
    product tends to zero.  Elsewhere the plain product, bit for bit.
    """
    with np.errstate(invalid="ignore"):
        return np.where(weight == 0.0, 0.0, weight * moment)


def _euler_volume_moments(
    xi: np.ndarray,
    faces: Sequence[PlanarFace],
    face_values: Sequence[np.ndarray | None],
    n: int,
    coeff_base: float,
) -> np.ndarray:
    """The volume recurrence of the Euler identity, ``(d + deg + |alpha|) J``.

    Body of :meth:`InverseDistanceChannel.volume_moments`; *coeff_base* is
    ``d + deg``, the dimension plus the kernel's degree of homogeneity, so
    that every channel homogeneous in the distance shares it.
    """
    x = np.asarray(xi, dtype=np.float64)
    n_t = x.shape[0]
    pad = n**3
    big_j = np.zeros((pad + 1, n_t))
    s = [np.zeros((pad + 1, n_t)) for _ in range(3)]
    weighted: list[list[np.ndarray | None]] = [[None, None] for _ in range(3)]
    for face, vals in zip(faces, face_values, strict=True):
        if vals is None:
            continue
        k = face.normal_axis
        slot = 0 if face.side > 0 else 1
        # (1 - side xi_k) side^a_k: the outward flux weight of the face
        weighted[k][slot] = (1.0 - face.side * x[:, k]) * vals
    for total, lev in enumerate(_volume_levels(n)):
        idx = lev["idx"]
        for k in range(3):
            kk = lev[f"k{k}"]
            if kk.size:
                s[k][idx[kk]] = (s[k][lev[f"mm{k}"][kk]]
                                 + lev[f"c{k}"][kk] * big_j[lev[f"m{k}"][kk]])
        acc = np.zeros((idx.size, n_t))
        for k in range(3):
            plus, minus = weighted[k]
            if plus is not None:
                acc += plus[lev[f"f{k}"]]
            if minus is not None:
                acc += lev[f"s{k}"] * minus[lev[f"f{k}"]]
            acc -= s[k][lev[f"m{k}"]] - x[:, k] * s[k][idx]
        big_j[idx] = acc / (coeff_base + total)
    return big_j[:pad]


def _volume_moments(
    xi: np.ndarray,
    faces: Sequence[PlanarFace],
    face_values: Sequence[np.ndarray | None],
    n: int,
    coeff_base: float,
    target_derivative: int | None,
) -> np.ndarray:
    """The potential's volume moments, or their derivative along a target axis.

    :arg coeff_base: ``d + deg`` of the potential, not of its derivative.
    """
    big_j = _euler_volume_moments(xi, faces, face_values, n, coeff_base)
    if target_derivative is None:
        return big_j
    sides: list[np.ndarray | None] = [None, None]
    for face, vals in zip(faces, face_values, strict=True):
        if face.normal_axis == target_derivative:
            sides[0 if face.side > 0 else 1] = vals
    plus, minus = sides
    if plus is None or minus is None:
        raise ValueError("a gradient needs both faces normal to its axis")
    return _gradient_of_volume_moments(big_j, target_derivative, plus, minus, n)


def _gradient_of_volume_moments(
    big_j: np.ndarray, k: int, plus: np.ndarray, minus: np.ndarray, n: int
) -> np.ndarray:
    """``D_k J`` from the volume moments ``J`` and the faces normal to ``k``.

    ``S^(k)_alpha = S^(k)_{alpha - 2 e_k} + (2 alpha_k - 1) J_{alpha - e_k}``
    is the moment of ``P'_{alpha_k}``, the running sum of the volume
    recurrence, formed again here from ``J`` with the same operations.

    :arg big_j: ``J`` of shape ``(n^3, T)``, flat index ``a0 n^2 + a1 n + a2``.
    :arg plus: moments ``(n^2, T)`` of the face ``u_k = +1``, flat index
        ``b0 n + b1`` along its in-face axes in increasing order.
    :arg minus: the same for the face ``u_k = -1``.
    :returns: ``D_k J`` of shape ``(n^3, T)``.
    """
    n_t = big_j.shape[1]
    cube = big_j.reshape(n, n, n, n_t)
    run = np.zeros_like(cube)
    j_axis = np.moveaxis(cube, k, 0)
    s_axis = np.moveaxis(run, k, 0)  # a view: filling it fills run
    for a in range(1, n):
        below = s_axis[a - 2] if a >= 2 else 0.0
        s_axis[a] = below + (2 * a - 1) * j_axis[a - 1]
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    shape = [1, 1, 1, 1]
    shape[k] = n
    face_shape = [n, n, n, n_t]
    face_shape[k] = 1
    out = (run - plus.reshape(face_shape)
           + sign.reshape(shape) * minus.reshape(face_shape))
    return out.reshape(n**3, n_t)


def _segment_moments(
    dist2: np.ndarray,
    axial: np.ndarray,
    n_moments: int,
    n_distance: int,
    switch_n: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Body of :meth:`InverseDistanceChannel.segment_moments`.

    *switch_n* is the degree count the forward-or-backward choice for ``Q_b``
    is made at (the table order for the builder's own calls).
    """
    d2 = np.asarray(dist2, dtype=np.float64).ravel()
    eta = np.asarray(axial, dtype=np.float64).ravel()
    if n_distance and n_moments < n_distance + 2:
        raise ValueError("distance moments need n_moments >= n_distance + 2")
    rp = np.sqrt(d2 + (eta - 1.0) ** 2)
    rm = np.sqrt(d2 + (eta + 1.0) ** 2)
    lam_m1 = _lambda_minus_one(d2, eta, rp, rm)
    lam = lam_m1 + 1.0
    mu = eta / lam
    with np.errstate(divide="ignore", over="ignore"):
        q0 = 0.5 * np.log1p(2.0 / lam_m1)
    tiny = np.flatnonzero(lam_m1 < _TINY_LAMBDA_OFFSET)
    if tiny.size:
        # 2 / (lambda - 1) overflows where lambda - 1 is below about 1e-308,
        # and lambda - 1 loses digits or rounds to zero where it is subnormal;
        # the difference of logarithms has no cancellation here
        q0[tiny] = 0.5 * (
            np.log(2.0 + lam_m1[tiny])
            - _log_lambda_minus_one_inside(
                d2[tiny], eta[tiny], rp[tiny], rm[tiny])
        )
    # a target on the segment (lambda = 1) has divergent moments of 1/r,
    # which its callers weight by zero, and distance moments replaced below:
    # the recurrences need not warn about the undefined values they make there
    with np.errstate(invalid="ignore"):
        q = _legendre_q(lam, lam_m1, q0, n_moments, switch_n)
        p = legendre_values(mu, n_moments)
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
        # a target on the segment, end-points included: the moments of 1/r
        # diverge there and the combination above is not defined, but the
        # distance moments are finite and have a closed form
        e[:, on] = _distance_moments_on_segment(eta[on], n_distance)
    return f, e


def _odd_power_segment_moments(
    dist2: np.ndarray, axial: np.ndarray, n: int, power: int
) -> list[np.ndarray]:
    """Moments ``int P_b r^s`` along ``[-1, 1]`` for ``s = 1, 3, ..., power``.

    ``s = 1`` from the closed form (:func:`_segment_moments`), each further
    power from the one below by one integration by parts,

        ``(2 b + 1) e^s_b = s (N_{b-1} - N_{b+1})``, ``b >= 1``,
        ``(1 + s) e^s_0 = [(w - eta) r^s] + s delta^2 e^(s-2)_0``,

    with ``N_k = int P_k (w - eta) r^(s-2)``.  Each step reads two degrees
    more of the moments below, so the first power has ``n + power - 1``.

    :returns: per power, an array whose first *n* rows are its moments.
    """
    d2 = np.asarray(dist2, dtype=np.float64).ravel()
    eta = np.asarray(axial, dtype=np.float64).ravel()
    top = n + power - 1
    _, e = _segment_moments(d2, eta, top + 2, top, top)
    assert e is not None
    out = [e]
    right, left = 1.0 - eta, 1.0 + eta
    r2p, r2m = d2 + right * right, d2 + left * left
    end_p, end_m = right * np.sqrt(r2p), left * np.sqrt(r2m)
    for s in range(3, power + 1, 2):
        top -= 2
        shifted = _banded_mul_shift(out[-1], eta, top + 1)
        end_p, end_m = end_p * r2p, end_m * r2m
        e = np.empty((top, eta.size))
        e[0] = (end_p + end_m + s * d2 * out[-1][0]) / (1.0 + s)
        for b in range(1, top):
            e[b] = s * (shifted[b - 1] - shifted[b + 1]) / (2 * b + 1)
        out.append(e)
    return out


def _distance_moments_on_segment(eta: np.ndarray, n: int) -> np.ndarray:
    """``e_b = int_{-1}^{1} P_b(w) |w - eta| dw`` for ``b < n``, ``|eta| <= 1``.

    Splitting at ``eta``, ``e_b = 2 int_eta^1 P_b (w - eta) dw - int_{-1}^{1}
    P_b (w - eta) dw``; the first integral is ``int_eta^1 I_b`` with ``I_b(x)
    = int_x^1 P_b = (P_{b-1}(x) - P_{b+1}(x)) / (2 b + 1)`` (``1 - x`` for
    ``b = 0``), the second is ``-2 eta`` at ``b = 0``, ``2/3`` at ``b = 1`` and
    zero above.  Everything is a combination of Legendre values at ``eta``,
    which the forward recurrence gives stably on ``[-1, 1]``.

    :returns: an array of shape ``(n, N)``.
    """
    p = legendre_values(eta, n + 2)
    tail = np.empty((n + 1, eta.size))  # I_k(eta), k <= n
    tail[0] = 1.0 - eta
    for k in range(1, n + 1):
        tail[k] = (p[k - 1] - p[k + 1]) / (2 * k + 1)
    out = np.empty((n, eta.size))
    if n == 0:
        return out
    out[0] = 1.0 + eta * eta
    for b in range(1, n):
        out[b] = 2.0 * (tail[b - 1] - tail[b + 1]) / (2 * b + 1)
    if n > 1:
        out[1] -= 2.0 / 3.0
    return out


def _lambda_minus_one(
    d2: np.ndarray, eta: np.ndarray, rp: np.ndarray, rm: np.ndarray
) -> np.ndarray:
    """``lambda - 1 = (r_+ + r_-) / 2 - 1`` without cancellation."""
    out = np.empty_like(d2)
    inside = np.abs(eta) <= 1.0
    beyond = eta > 1.0
    before = eta < -1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        # the endpoint offsets 1 -+ eta are formed first: they are exact near
        # the endpoints, where r_+- may be far below one unit roundoff of 1
        out[inside] = 0.5 * (
            d2[inside] / (rp[inside] + (1.0 - eta[inside]))
            + d2[inside] / (rm[inside] + (1.0 + eta[inside]))
        )
        out[beyond] = 0.5 * (
            rp[beyond] + (eta[beyond] - 1.0)
            + d2[beyond] / (rm[beyond] + (1.0 + eta[beyond]))
        )
        out[before] = 0.5 * (
            rm[before] + (-1.0 - eta[before])
            + d2[before] / (rp[before] + (1.0 - eta[before]))
        )
    return out


def _log_lambda_minus_one_inside(
    d2: np.ndarray, eta: np.ndarray, rp: np.ndarray, rm: np.ndarray
) -> np.ndarray:
    """``ln(lambda - 1)`` for targets with ``|eta| <= 1``.

    There ``lambda - 1 = d2 * s`` with the positive sum
    ``s = (1 / (r_+ + (1 - eta)) + 1 / (r_- + (1 + eta))) / 2``, so its
    logarithm is ``ln(d2) + ln(s)``: both factors stay representable where
    the product is subnormal or rounds to zero.  Only these targets reach
    :data:`_TINY_LAMBDA_OFFSET`: beyond an end-point ``lambda - 1`` is at
    least ``|eta| - 1``, which is one unit roundoff or more.
    """
    with np.errstate(divide="ignore"):
        s = 0.5 * (1.0 / (rp + (1.0 - eta)) + 1.0 / (rm + (1.0 + eta)))
        return np.log(d2) + np.log(s)


def _legendre_q(
    lam: np.ndarray, lam_m1: np.ndarray, q0: np.ndarray, n: int, switch_n: int
) -> np.ndarray:
    """``Q_b(lambda)`` for ``b < n`` and ``lambda > 1``: shape ``(n, N)``.

    Backward (Miller's algorithm in ratio form, normalized by ``Q_0``) where
    the recurrence grows; forward where ``rho(lambda)^(2 (switch_n + 1))``
    stays below :data:`_Q_FORWARD_GROWTH_LIMIT`.
    """
    size = lam.size
    out = np.empty((n, size))
    out[0] = q0
    if n == 1:
        return out
    lm1 = np.maximum(lam_m1, 1e-300)
    log_rho = np.log1p(lm1 + np.sqrt(lm1 * (lm1 + 2.0)))
    with np.errstate(over="ignore"):
        forward = (
            2.0 * (switch_n + 1) * log_rho
            <= math.log(_Q_FORWARD_GROWTH_LIMIT)
        )
    fwd = np.flatnonzero(forward)
    if fwd.size:
        lf = lam[fwd]
        prev = q0[fwd]
        cur = lf * prev - 1.0
        out[1, fwd] = cur
        for b in range(1, n - 1):
            prev, cur = cur, ((2 * b + 1) * lf * cur - b * prev) / (b + 1)
            out[b + 1, fwd] = cur
    bwd = np.flatnonzero(~forward)
    if bwd.size:
        lb = lam[bwd]
        start = (n - 1) + np.ceil(_MILLER_HALF_LOG / log_rho[bwd]).astype(np.int64)
        start = np.maximum(start, n)
        ratio = np.zeros(bwd.size)
        ratios = np.empty((n, bwd.size))
        for b in range(int(start.max()), 0, -1):
            new = b / ((2 * b + 1) * lb - (b + 1) * ratio)
            ratio = np.where(b <= start, new, 0.0)
            if b < n:
                ratios[b] = ratio
        cur = q0[bwd]
        for b in range(1, n):
            cur = cur * ratios[b]
            out[b, bwd] = cur
    return out


def _height_times_solid_angle(
    h: np.ndarray, e0: np.ndarray, e1: np.ndarray
) -> np.ndarray:
    """``|h|`` times the solid angle of the square seen from the target.

    The last term of the classical potential of a uniform square (the
    ``atan`` corner terms); exactly zero when ``h = 0``.
    """
    ah = np.abs(h)
    h2 = h * h
    out = np.zeros_like(h)
    live = ah > 0
    if not np.any(live):
        return out
    a, h2l, e0l, e1l = ah[live], h2[live], e0[live], e1[live]
    omega = np.zeros_like(a)
    for x, sx in ((1.0 - e0l, 1.0), (-1.0 - e0l, -1.0)):
        for y, sy in ((1.0 - e1l, 1.0), (-1.0 - e1l, -1.0)):
            r = np.sqrt(h2l + x * x + y * y)
            omega += sx * sy * np.arctan(x * y / (a * r))
    out[live] = a * omega
    return out


# }}}
