# SPDX-License-Identifier: MIT
r"""Polyharmonic channels of the identity table builder: the biharmonic kernels.

The biharmonic Green's functions are homogeneous in the distance: ``r`` in 3D
(``BiharmonicKernel(3)`` is ``-r / (8 pi)``) and ``r^2 log r`` in 2D
(``BiharmonicKernel(2)`` is ``r^2 log r / (8 pi)``, homogeneous of degree 2
up to the term a logarithm adds).  They are the first rung of a ladder of
polyharmonic kernels, ``r^(2m - 1)`` in 3D and ``r^(2m) log r`` in 2D, each
rung reached from the one below by the same three steps: an edge step, a face
step (3D) and a volume step.

**3D, the channel** ``r`` (:class:`DistancePowerChannel`).  Its edge moments
``e_b = int P_b(w) r dw`` are the banded combination of the ``1/r`` edge
moments that the ``1/r`` channel's faces already use; its face moments
``R_beta = int P_beta r dv`` are the second of the two coupled in-face
recurrences the ``1/r`` channel runs (the in-face Euler identity
``(3 + |beta|) R_beta = Bd_beta + h^2 F_beta - sum_k (S_{beta - e_k} - eta_k
S_beta)``, ``F`` the ``1/r`` moments), or are computed semi-analytically,
Gauss in one in-face axis and the edge closed form in the other; its volume
moments follow from the faces by the Euler identity with coefficient
``3 + 1 + |alpha|``.

**2D, the channel** ``r^2 log r`` (:class:`DistancePowerLogChannel`).  With
``r^2 = h^2 + (v - eta)^2`` along an edge, one integration by parts of
``P_b = (P'_{b+1} - P'_{b-1}) / (2 b + 1)`` turns the edge moments of
``r^2 log r`` into those of ``log r``, ``g_b``, which have a closed form:

.. math::

    \int P_b\, r^2 \log r = \frac{1}{2b + 1}
        \bigl[2 (N_{b-1} - N_{b+1}) + (p_{b-1} - p_{b+1})\bigr],
    \quad b \ge 1,

with ``N_k = int P_k (v - eta) log r`` (a banded combination of the
``g_b``) and ``p_k = int P_k (v - eta)``, nonzero only for ``k <= 1``; for
``b = 0`` an integration by parts against ``v - eta`` gives ``3 int r^2 log r
= [(v - eta) r^2 log r] + 2 h^2 g_0 - int (v - eta)^2``.  There is no
recurrence in ``b``.  The divergence theorem applied to ``(u - xi)
P_alpha(u) r^2 log r`` gives the 2D Euler identity of this kernel,

.. math::

    (4 + |\alpha|) L_\alpha = \mathrm{Bd}_\alpha - \mathcal{P}_\alpha
        - \sum_k \bigl(S^{(k)}_{\alpha - e_k} - \xi_k S^{(k)}_\alpha\bigr),

whose source ``P_alpha = int_B P_alpha(u) |u - xi|^2 du`` (from
``r d/dr (r^2 log r) = 2 r^2 log r + r^2``) is a polynomial, nonzero only at
total degrees up to 2.  The same polynomial is what a change of length adds:
``(lam r)^2 log(lam r) = lam^2 (r^2 log r + log(lam) r^2)``, so the table of
one box size is not a multiple of another's
(:meth:`DistancePowerLogChannel.log_term`).

**Target gradients.**  A channel with ``target_derivative=k`` gives the
derivative of its potential in the target's coordinate ``k``, from the same
moments.  In 3D it is that of the ``1/r`` channel with the face and volume
moments of ``r`` in place of those of ``1/r`` (see
:mod:`volumential.tables.identity.gradients`); ``d_k r`` is homogeneous of
degree 0.  In 2D the volume moments follow by the same integration by parts
as for ``log r``, and the edge moments have closed-form derivatives.  With
``h`` the line's coordinate minus the target's, ``d_eta`` along the line and
``d_xi`` across it,

.. math::

    \partial_\eta \int P_b\, r^2 \log r = -(2 N_b + p_b), \qquad
    \partial_\xi \int P_b\, r^2 \log r
        = -2 h\, (g_b + \delta_{b, 0}).

The 2D derivative kernel is ``(xi - u)_k (2 log r + 1)``, of degree 1 up to a
log term: a change of length ``lam`` adds ``log(lam)`` times ``d_k r^2``.

**The next rungs** (not built in this release) reuse these steps: in 3D the
edge moments of ``r^s`` follow from those of ``r^(s - 2)`` by the same banded
combination, the face recurrence gains the source ``s h^2 R^(s - 2)`` and
the volume coefficient is ``3 + s + |alpha|``; in 2D the edge moments of
``r^(2m) log r`` follow from those of ``r^(2m - 2) log r`` by the integration
by parts above, and the volume identity has coefficient ``2 + 2m + |alpha|``
and the polynomial source of ``r^(2m)``.  Both channels carry the exponent as
their field ``power`` so that a later rung is new code here, not a new
interface; this release accepts only the first rung.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from volumential.tables.identity.channels import (
    InverseDistanceChannel,
    _banded_mul_shift,
    _face_recurrence,
    _segment_moments,
    _semianalytic_face_moments,
    _volume_moments,
)
from volumential.tables.identity.log_channel import (
    _KERNEL_PLAIN_MAX,
    _KERNEL_PLAIN_MIN,
    LogDistanceChannel,
    _log_segment_moments,
    _planar_euler_volume,
    _planar_gradient,
    _square_levels,
)
from volumential.tables.identity.region import PlanarFace


__all__ = ["DistancePowerChannel", "DistancePowerLogChannel"]

#: The biharmonic normalizations, as :class:`sumpy.kernel.BiharmonicKernel`
#: has them: ``-r / (8 pi)`` in 3D, ``r^2 log r / (8 pi)`` in 2D.
_BIHARMONIC_SCALE_3D = -1.0 / (8.0 * math.pi)
_BIHARMONIC_SCALE_2D = 1.0 / (8.0 * math.pi)


def _require_rung(power: object, allowed: int, name: str) -> None:
    """Accept only the exponent of the first rung, which this release builds."""
    if isinstance(power, bool) or not isinstance(power, (int, np.integer)):
        raise ValueError(f"{name} power must be an integer, got {power!r}")
    if int(power) != allowed:
        raise ValueError(
            f"{name} power {power!r} is not built: this release builds the "
            f"first rung of the ladder only (power {allowed})")


def _require_scale(scale: object) -> None:
    if isinstance(scale, bool) or not isinstance(scale, (int, float, np.floating)):
        raise ValueError(f"scale must be a real number, got {scale!r}")
    if not (math.isfinite(float(scale)) and float(scale) != 0.0):
        raise ValueError(f"scale must be finite and nonzero, got {scale!r}")


def _require_axis(axis: object, dim: int) -> None:
    if axis is not None and (isinstance(axis, bool) or axis not in range(dim)):
        raise ValueError(
            f"target_derivative must be None or an axis below {dim}, got {axis!r}")


# {{{ 3D: the channel r


@dataclass(frozen=True)
class DistancePowerChannel:
    """The 3D channel ``r^power`` times *scale*; the biharmonic by default.

    :attr power: the exponent; only 1 (the kernel ``r``) in this release.
    :attr scale: the normalization; ``-1 / (8 pi)``, that of
        ``BiharmonicKernel(3)``, by default.
    :attr target_derivative: ``None`` for the potential; ``0``, ``1`` or
        ``2`` for its derivative with respect to that target coordinate (the
        kernels ``Biharmonic-Dx``, ``Biharmonic-Dy`` and ``Biharmonic-Dz``).

    The segment and face moments of a derivative channel are the potential's;
    only :meth:`volume_moments` differs.  Implements
    :class:`~volumential.tables.identity.channels.HomogeneousChannel`.
    """

    power: int = 1
    scale: float = _BIHARMONIC_SCALE_3D
    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Reject a rung other than the first and a degenerate scale."""
        _require_rung(self.power, 1, "DistancePowerChannel")
        _require_scale(self.scale)
        _require_axis(self.target_derivative, 3)

    @property
    def dim(self) -> int:
        """Spatial dimension (3)."""
        return 3

    @property
    def degree(self) -> int:
        """Degree of homogeneity, the exponent (1) or one less for a derivative."""
        return int(self.power) - (self.target_derivative is not None)

    @property
    def center_potential(self) -> float:
        """``scale * int_{[-1,1]^3} |u| du``.

        Eight times the mean distance of the unit cube's points from a
        vertex, ``sqrt(3) / 4 + ln(2 + sqrt 3) / 2 - pi / 24``.  A gradient
        vanishes there by symmetry.
        """
        if self.target_derivative is not None:
            return 0.0
        mean = (0.25 * math.sqrt(3.0) + 0.5 * math.log(2.0 + math.sqrt(3.0))
                - math.pi / 24.0)
        return self.scale * 8.0 * mean

    def kernel(self, r2: np.ndarray) -> np.ndarray:
        """``r`` at squared distances *r2*.

        Also for a derivative channel, whose moments are those of ``r``; its
        own kernel is :meth:`gradient_kernel`.
        """
        return np.sqrt(np.asarray(r2, dtype=np.float64))

    def gradient_kernel(self, r2: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """``d/d xi_k |u - xi| = -(u_k - xi_k) / r``.

        :arg r2: squared distances ``|u - xi|^2``, positive.
        :arg offset: ``u_k - xi_k``, source minus target along the derivative
            axis ``k``, broadcastable against *r2*.
        """
        return -offset / np.sqrt(r2)

    @property
    def offset_channel(self) -> InverseDistanceChannel | None:
        """The channel ``1/r`` for a derivative: ``d_k r = -(u_k - xi_k) / r``.

        See :func:`volumential.tables.identity.gradients.offset_face_moments`.
        """
        return None if self.target_derivative is None else InverseDistanceChannel()

    def segment_moments(
        self,
        dist2: np.ndarray,
        axial: np.ndarray,
        n_moments: int,
        n_distance: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Closed-form moments ``e_b = int P_b r`` along ``[-1, 1]``, ``b < n``.

        The banded combination of the ``1/r`` moments (see
        :class:`~volumential.tables.identity.channels.InverseDistanceChannel`).

        :arg dist2: squared distance of each target from the segment's line.
        :arg axial: each target's coordinate along the line.
        :arg n_moments: number of moments.
        :arg n_distance: must be 0; the next rung's moments are not built.
        :returns: ``(e, None)``, ``e`` of shape ``(n_moments, N)``.
        """
        if n_distance:
            raise ValueError("the r channel has no distance moments of its own")
        _, e = _segment_moments(dist2, axial, n_moments + 2, n_moments, n_moments)
        assert e is not None
        return e, None

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments ``R = int P_beta r`` by the in-face recurrences.

        The second of the two coupled recurrences of the ``1/r`` channel,
        with the same stability: the planner's face growth applies.

        :returns: ``R`` of shape ``(n, n, N)``.
        """
        _, big_r = _face_recurrence(height, eta0, eta1, n)
        return big_r

    def face_moments_semianalytic(
        self,
        height: np.ndarray,
        eta0: np.ndarray,
        eta1: np.ndarray,
        n: int,
        gauss_axis: int,
        n_nodes: int,
    ) -> np.ndarray:
        """Face moments of ``r``: Gauss in one in-face axis, closed form across.

        At each of the *n_nodes* Gauss nodes of in-face axis *gauss_axis*, the
        moments of ``r`` along the line through it (:meth:`segment_moments`).

        :returns: ``R`` of shape ``(n, n, N)``.
        """
        return _semianalytic_face_moments(
            height, eta0, eta1, n, gauss_axis, n_nodes, want_distance=True
        )

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        face_values: Sequence[np.ndarray | None],
        n: int,
    ) -> np.ndarray:
        """Volume moments by the Euler identity, coefficient ``4 + |alpha|``.

        For a derivative channel, their derivative in the target's
        coordinate, as for
        :class:`~volumential.tables.identity.channels.InverseDistanceChannel`.
        Arguments as for the protocol's ``volume_moments`` (see
        :class:`~volumential.tables.identity.channels.HomogeneousChannel`),
        with the face moments of ``r``.

        :returns: ``J`` of shape ``(n^3, T)``, flat index
            ``a0 n^2 + a1 n + a2``.
        """
        # d + deg of the potential r^power, also for a derivative
        return _volume_moments(xi, faces, face_values, n,
                               float(self.dim + int(self.power)),
                               self.target_derivative)


# }}}


# {{{ 2D: the channel r^2 log r


def _plain_power_log(r2: np.ndarray) -> np.ndarray:
    """``r^2 log r = r2 log(r2) / 2``, and 0 at ``r2 = 0``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r2 > 0.0, 0.5 * r2 * np.log(r2), 0.0)


@dataclass(frozen=True)
class DistancePowerLogChannel:
    """The 2D channel ``r^power log r`` times *scale*; the biharmonic by default.

    :attr power: the exponent; only 2 (the kernel ``r^2 log r``) in this
        release.
    :attr scale: the normalization; ``1 / (8 pi)``, that of
        ``BiharmonicKernel(2)``, by default.
    :attr target_derivative: ``None`` for the potential; ``0`` or ``1`` for
        its derivative with respect to that target coordinate (the kernels
        ``Biharmonic-Dx`` and ``Biharmonic-Dy``).

    Implements :class:`~volumential.tables.identity.log_channel.PlanarChannel`.
    A derivative channel shares :meth:`segment_moments` with the potential.
    """

    power: int = 2
    scale: float = _BIHARMONIC_SCALE_2D
    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Reject a rung other than the first and a degenerate scale."""
        _require_rung(self.power, 2, "DistancePowerLogChannel")
        _require_scale(self.scale)
        _require_axis(self.target_derivative, 2)

    @property
    def dim(self) -> int:
        """Spatial dimension (2)."""
        return 2

    @property
    def degree(self) -> int:
        """Degree up to the log term, the exponent (2) or one less for a derivative."""
        return int(self.power) - (self.target_derivative is not None)

    @property
    def has_log_term(self) -> bool:
        """``True``: a change of length adds ``log(lam)`` times :meth:`log_term`."""
        return True

    @property
    def center_potential(self) -> float:
        """``scale * int_{[-1,1]^2} r^2 log r du``.

        ``int_{[-1,1]^2} r^2 log r du = (4/3) ln 2 + pi/3 - 20/9``, from the
        polar form of the integral over the square.  A gradient vanishes there
        by symmetry.
        """
        if self.target_derivative is not None:
            return 0.0
        return self.scale * (4.0 / 3.0 * math.log(2.0) + math.pi / 3.0
                             - 20.0 / 9.0)

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``r^2 log r``, or its derivative in ``xi_k``, at offsets ``d = u - xi``.

        The derivative is ``-d_k (2 log r + 1)``, and 0 at the origin.  For
        the potential:

        Finite wherever the result is representable: an offset whose larger
        component ``m`` lies outside ``[1e-150, 1e150]`` is evaluated from the
        offset scaled by ``1 / m``, of length ``t = hypot(d0 / m, d1 / m)``,
        as ``(m (t^2 (log m + log t))) m``, so that ``r^2`` is not formed.
        Every other offset takes the plain formula ``r2 log(r2) / 2``, bit for
        bit, and the origin gives 0.
        """
        d0 = np.asarray(d0, dtype=np.float64)
        d1 = np.asarray(d1, dtype=np.float64)
        if self.target_derivative is not None:
            with np.errstate(divide="ignore"):
                log_r = LogDistanceChannel().kernel(d0, d1)
            log_r = np.where(np.isneginf(log_r), 0.0, log_r)  # the origin
            return -(d0 if self.target_derivative == 0 else d1) * (2.0 * log_r + 1.0)
        big = np.maximum(np.abs(d0), np.abs(d1))
        rescale = np.isfinite(big) & (
            (big > _KERNEL_PLAIN_MAX) | ((big < _KERNEL_PLAIN_MIN) & (big > 0.0)))
        with np.errstate(over="ignore", under="ignore"):
            r2 = np.asarray(d0 * d0 + d1 * d1)
        if not rescale.any():
            return _plain_power_log(r2)
        r2 = np.array(r2, dtype=np.float64)
        # a placeholder where the plain formula is replaced below
        r2[rescale] = 1.0
        out = np.array(_plain_power_log(r2), dtype=np.float64)
        b0, b1 = np.broadcast_arrays(d0, d1)
        m = big[rescale]
        t = np.hypot(b0[rescale] / m, b1[rescale] / m)
        with np.errstate(over="ignore", under="ignore"):
            out[rescale] = (m * (t * t * (np.log(m) + np.log(t)))) * m
        return out

    def segment_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int
    ) -> np.ndarray:
        """Moments ``int P_b r^2 log r`` along ``[-1, 1]``, ``b < n``.

        From the closed-form ``log r`` moments by one integration by parts
        (see the module); banded, no recurrence in ``b``.

        :arg height: each target's distance from the segment's line (signed
            or not; only ``|h|`` enters).
        :arg axial: each target's coordinate along the line.
        :returns: an array of shape ``(n, N)``.  Finite for every finite
            target, including targets on the segment and at its ends.
        """
        return _power_log_segment_moments(height, axial, n)

    def segment_gradient_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, along: bool
    ) -> np.ndarray:
        """Target derivatives of :meth:`segment_moments`, in closed form.

        See the module.  No edge moment is differentiated numerically.

        :arg height: the line's coordinate minus each target's, across it.
        :arg axial: each target's coordinate along the line.
        :arg along: differentiate in the target's coordinate along the line
            or across it.
        :returns: an array of shape ``(n, N)``, finite for every finite
            target.
        """
        h = np.asarray(height, dtype=np.float64).ravel()
        eta = np.asarray(axial, dtype=np.float64).ravel()
        if n == 0 or h.size == 0:
            return np.empty((n, h.size))
        if not along:
            g = _log_segment_moments(h, eta, n)
            g[0] += 1.0
            return -2.0 * h * g
        out = -2.0 * _banded_mul_shift(_log_segment_moments(h, eta, n + 1), eta, n)
        # int P_k (v - eta): -2 eta at k = 0, 2/3 at k = 1
        out[0] += 2.0 * eta
        if n > 1:
            out[1] -= 2.0 / 3.0
        return out

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray],
        n: int,
    ) -> np.ndarray:
        """Volume moments by the 2D Euler identity, coefficient ``4 + |alpha|``.

        For a derivative channel, their derivative in the target's coordinate.

        :arg xi: targets of shape ``(T, 2)`` in the reference frame.
        :arg faces: the four edges of the square, as
            :meth:`~volumential.tables.identity.region.AxisAlignedBox.faces`
            lists them.
        :arg edge_values: per edge, its moments :meth:`segment_moments` of
            shape ``(n, T)`` along the edge.
        :returns: ``L`` of shape ``(n^2, T)``, flat index ``a0 n + a1``.
        """
        x = np.asarray(xi, dtype=np.float64)
        poly = _square_distance2_moments(x, n)
        levels = _square_levels(n)
        source = {total: poly[levels[total]["idx"]]
                  for total in range(min(3, len(levels)))}
        # d + deg of the potential, also for a derivative
        big_l, s, raw = _planar_euler_volume(
            x, faces, edge_values, n, float(self.dim + int(self.power)), source)
        if self.target_derivative is None:
            return big_l
        return _planar_gradient(s, raw, self.target_derivative, n)

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """``int_B l_i0(u0) l_i1(u1) |u - xi|^2 du`` for the cardinal modes.

        ``(lam r)^2 log(lam r) = lam^2 (r^2 log r + log(lam) r^2)``.  Taken
        from the Legendre form, exact at every order (Gauss quadrature at
        the nodes is exact for it from ``q = 2`` only).  For a derivative
        channel, its derivative in ``xi_k``, ``int_B l_i0 l_i1 2 (xi_k - u_k)
        du``.

        :arg xi: targets of shape ``(T, 2)`` in the reference frame.
        :arg change_of_basis: ``c`` with ``l_j = sum_k c[j, k] P_k``.
        :returns: an array of shape ``(q, q, T)``.
        """
        x = np.asarray(xi, dtype=np.float64)
        c = np.asarray(change_of_basis, dtype=np.float64)
        q = c.shape[0]
        top = min(q, 3)
        mean = 2.0 * c[:, 0]  # int l_j
        axis = self.target_derivative
        if axis is not None:
            # int P_0 2 (x - u) du = 4 x, int P_1 2 (x - u) du = -4/3
            line = 4.0 * np.multiply.outer(c[:, 0], x[:, axis])
            if q > 1:
                line -= 4.0 / 3.0 * c[:, 1:2]
            if axis == 0:
                return line[:, None, :] * mean[None, :, None]
            return mean[:, None, None] * line[None, :, :]
        per_axis = []
        for k in range(2):
            m2 = _segment_distance2_moments(x[:, k], top)  # (top, T)
            per_axis.append(c[:, :top] @ m2)  # (q, T)
        return (per_axis[0][:, None, :] * mean[None, :, None]
                + mean[:, None, None] * per_axis[1][None, :, :])


def _segment_distance2_moments(x: np.ndarray, top: int) -> np.ndarray:
    """``int_{-1}^{1} P_a(u) (u - x)^2 du`` for ``a < top <= 3``: ``(top, T)``.

    ``2/3 + 2 x^2``, ``-4 x / 3`` and ``4/15``; zero from degree 3 on.
    """
    out = np.empty((top, x.size))
    out[0] = 2.0 / 3.0 + 2.0 * x * x
    if top > 1:
        out[1] = -4.0 / 3.0 * x
    if top > 2:
        out[2] = 4.0 / 15.0
    return out


def _square_distance2_moments(x: np.ndarray, n: int) -> np.ndarray:
    """``int_B P_a(u0) P_b(u1) |u - xi|^2 du``, flat index ``a n + b``.

    Shape ``(n^2, T)``; nonzero only where ``a = 0`` or ``b = 0``, at
    degrees up to 2.
    """
    top = min(n, 3)
    out = np.zeros((n * n, x.shape[0]))
    for k, stride in ((0, n), (1, 1)):
        m2 = _segment_distance2_moments(x[:, k], top)
        for a in range(top):
            # the other axis contributes int P_0 = 2
            out[a * stride] += 2.0 * m2[a]
    return out


def _power_log_segment_moments(
    height: np.ndarray, axial: np.ndarray, n: int
) -> np.ndarray:
    """Body of :meth:`DistancePowerLogChannel.segment_moments`."""
    h = np.abs(np.asarray(height, dtype=np.float64).ravel())
    eta = np.asarray(axial, dtype=np.float64).ravel()
    out = np.empty((n, h.size))
    if n == 0 or h.size == 0:
        return out
    g0 = _log_segment_moments(h, eta, n + 2)
    nk = _banded_mul_shift(g0, eta, n + 1)
    h2 = h * h
    bracket = ((1.0 - eta) * _plain_power_log(h2 + (1.0 - eta) ** 2)
               + (1.0 + eta) * _plain_power_log(h2 + (1.0 + eta) ** 2))
    # int (v - eta)^2 dv = ((1 - eta)^3 + (1 + eta)^3) / 3
    out[0] = (bracket + 2.0 * h2 * g0[0] - (2.0 + 6.0 * eta * eta) / 3.0) / 3.0
    for b in range(1, n):
        # p_{b-1} - p_{b+1}, p_k = int P_k (v - eta): -2 eta at b = 1, 2/3 at 2
        poly = -2.0 * eta if b == 1 else (2.0 / 3.0 if b == 2 else 0.0)
        out[b] = (2.0 * (nk[b - 1] - nk[b + 1]) + poly) / (2 * b + 1)
    return out


# }}}
