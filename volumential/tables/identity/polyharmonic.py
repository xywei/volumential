# SPDX-License-Identifier: MIT
r"""Polyharmonic channels of the identity table builder: powers of the distance.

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

**The next rungs**, up to :data:`HIGHEST_POWER`, reuse these steps: in 3D the
edge moments of ``r^s`` follow from those of ``r^(s - 2)`` by the same banded
combination, the face recurrence has the source ``s h^2 R^(s - 2)`` and
the volume coefficient is ``3 + s + |alpha|``; in 2D the edge moments of
``r^(2m) log r`` follow from those of ``r^(2m - 2) log r`` by the integration
by parts above, and the volume identity has coefficient ``2 + 2m + |alpha|``
and the moments of ``r^(2m)`` as source, nonzero up to total degree ``2m``.
Both channels carry the exponent as their field ``power``, whose lowest value is
the Laplace kernel's.  Their target gradients are built for the first rung only.

**Even powers** without a logarithm are polynomials of the offset
(:class:`EvenPowerChannel`).  Nothing is reduced for them: a tensor Gauss rule is
exact.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from volumential.tables.identity.channels import (
    InverseDistanceChannel,
    _banded_mul_shift,
    _face_recurrence,
    _odd_power_face_recurrence,
    _odd_power_segment_moments,
    _segment_moments,
    _semianalytic_face_moments,
    _volume_moments,
)
from volumential.tables.identity.legendre import gauss_rule, legendre_values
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


__all__ = [
    "HIGHEST_POWER",
    "DistancePowerChannel",
    "DistancePowerLogChannel",
    "EvenPowerChannel",
]

#: The highest exponent of the distance the channels of this module build.  Up to
#: it, rows were measured against high-precision references (in 3D the odd powers,
#: to 9) and even powers against exact integration.
HIGHEST_POWER = 10

#: The biharmonic normalizations, as :class:`sumpy.kernel.BiharmonicKernel`
#: has them: ``-r / (8 pi)`` in 3D, ``r^2 log r / (8 pi)`` in 2D.
_BIHARMONIC_SCALE_3D = -1.0 / (8.0 * math.pi)
_BIHARMONIC_SCALE_2D = 1.0 / (8.0 * math.pi)


def _require_rung(
    power: object, lowest: int, name: str, axis: object = None,
    derivative_rung: int | None = None,
) -> None:
    """Accept the exponents *lowest*, ``lowest + 2``, ... up to the highest.

    A target derivative (*axis* not ``None``) is built on *derivative_rung* only.
    """
    if isinstance(power, bool) or not isinstance(power, (int, np.integer)):
        raise ValueError(f"{name} power must be an integer, got {power!r}")
    val = int(power)
    if not lowest <= val <= HIGHEST_POWER or (val - lowest) % 2:
        raise ValueError(
            f"{name} power {power!r} is not built: the powers built are "
            f"{', '.join(map(str, range(lowest, HIGHEST_POWER + 1, 2)))}")
    if axis is not None and val != derivative_rung:
        raise ValueError(
            f"{name} builds target derivatives of power {derivative_rung} only, "
            f"got power {power!r}")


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

    :attr power: the exponent, odd, from ``-1`` to 9; 1 (the kernel ``r``) by
        default.
    :attr scale: the normalization; ``-1 / (8 pi)``, that of
        ``BiharmonicKernel(3)``, by default.
    :attr target_derivative: ``None`` for the potential; ``0``, ``1`` or
        ``2`` for its derivative with respect to that target coordinate (the
        kernels ``Biharmonic-Dx``, ``Biharmonic-Dy`` and ``Biharmonic-Dz``),
        for the exponent 1 only.

    The segment and face moments of a derivative channel are the potential's;
    only :meth:`volume_moments` differs.  Implements
    :class:`~volumential.tables.identity.channels.HomogeneousChannel`.
    """

    power: int = 1
    scale: float = _BIHARMONIC_SCALE_3D
    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Reject an exponent that is not built and a degenerate scale."""
        _require_axis(self.target_derivative, 3)
        _require_rung(self.power, -1, "DistancePowerChannel",
                      self.target_derivative, 1)
        _require_scale(self.scale)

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
        """``scale * int_{[-1,1]^3} |u|^power du``.

        For the exponent 1, eight times the mean distance of the unit cube's
        points from a vertex, ``sqrt(3) / 4 + ln(2 + sqrt 3) / 2 - pi / 24``.
        For another exponent ``p`` the Euler identity over the six faces, in
        polar coordinates, ``48 / ((p + 2) (p + 3)) int_0^(pi/4) ((1 + sec^2
        t)^((p + 2)/2) - 1) dt``.  A gradient vanishes there by symmetry.
        """
        if self.target_derivative is not None:
            return 0.0
        if self.power != 1:
            p = int(self.power)
            sec, w = _secant_rule()
            return self.scale * 48.0 / ((p + 2) * (p + 3)) * float(
                np.sum(w * ((1.0 + sec * sec) ** (0.5 * p + 1.0) - 1.0)))
        mean = (0.25 * math.sqrt(3.0) + 0.5 * math.log(2.0 + math.sqrt(3.0))
                - math.pi / 24.0)
        return self.scale * 8.0 * mean

    def kernel(self, r2: np.ndarray) -> np.ndarray:
        """``r^power`` at squared distances *r2*.

        Also for a derivative channel, whose moments are those of ``r``; its
        own kernel is :meth:`gradient_kernel`.
        """
        val = np.asarray(r2, dtype=np.float64)
        if self.power == -1:
            return 1.0 / np.sqrt(val)
        out = np.sqrt(val)
        for _ in range(int(self.power) // 2):
            out = out * val
        return out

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
        """Closed-form moments ``int P_b r^power`` along ``[-1, 1]``, ``b < n``.

        Banded combinations of the ``1/r`` moments (see
        :class:`~volumential.tables.identity.channels.InverseDistanceChannel`),
        one per step of 2 in the exponent.

        :arg dist2: squared distance of each target from the segment's line.
        :arg axial: each target's coordinate along the line.
        :arg n_moments: number of moments.
        :arg n_distance: must be 0; the next rung's moments are not built.
        :returns: ``(e, None)``, ``e`` of shape ``(n_moments, N)``.
        """
        if n_distance:
            raise ValueError("the r channel has no distance moments of its own")
        if self.power == -1:
            return _segment_moments(dist2, axial, n_moments, 0, n_moments)
        rungs = _odd_power_segment_moments(dist2, axial, n_moments, int(self.power))
        return rungs[-1], None

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments ``R = int P_beta r^power`` by the in-face recurrences.

        For ``r`` the second of the two coupled recurrences of the ``1/r``
        channel, for a higher power one more pass of it per step of 2 in the
        exponent, with the same stability: the planner's face growth applies.

        :returns: ``R`` of shape ``(n, n, N)``.
        """
        if self.power == -1:
            return _face_recurrence(height, eta0, eta1, n)[0]
        return _odd_power_face_recurrence(height, eta0, eta1, n, int(self.power))

    def face_moments_semianalytic(
        self,
        height: np.ndarray,
        eta0: np.ndarray,
        eta1: np.ndarray,
        n: int,
        gauss_axis: int,
        n_nodes: int,
    ) -> np.ndarray:
        """Face moments: Gauss in one in-face axis, closed form across.

        At each of the *n_nodes* Gauss nodes of in-face axis *gauss_axis*, the
        moments of ``r^power`` along the line through it (:meth:`segment_moments`).

        :returns: ``R`` of shape ``(n, n, N)``.
        """
        return _semianalytic_face_moments(
            height, eta0, eta1, n, gauss_axis, n_nodes, power=int(self.power)
        )

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        face_values: Sequence[np.ndarray | None],
        n: int,
    ) -> np.ndarray:
        """Volume moments by the Euler identity.

        The coefficient is ``3 + power + |alpha|``.  For a derivative channel,
        their derivative in the target's coordinate, as for
        :class:`~volumential.tables.identity.channels.InverseDistanceChannel`.
        Arguments as for the protocol's ``volume_moments`` (see
        :class:`~volumential.tables.identity.channels.HomogeneousChannel`),
        with the face moments of ``r^power``.

        :returns: ``J`` of shape ``(n^3, T)``, flat index
            ``a0 n^2 + a1 n + a2``.
        """
        # d + deg of the potential r^power, also for a derivative
        return _volume_moments(xi, faces, face_values, n,
                               float(self.dim + int(self.power)),
                               self.target_derivative)


# }}}


@lru_cache(maxsize=1)
def _secant_rule() -> tuple[np.ndarray, np.ndarray]:
    """``sec t`` and the weights of a Gauss rule for ``t`` in ``[0, pi/4]``."""
    x, w = gauss_rule(40)
    return 1.0 / np.cos(math.pi / 8.0 * (x + 1.0)), math.pi / 8.0 * w


# {{{ 2D: the channel r^2 log r


def _plain_power_log(r2: np.ndarray) -> np.ndarray:
    """``r^2 log r = r2 log(r2) / 2``, and 0 at ``r2 = 0``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r2 > 0.0, 0.5 * r2 * np.log(r2), 0.0)


@dataclass(frozen=True)
class DistancePowerLogChannel:
    """The 2D channel ``r^power log r`` times *scale*; the biharmonic by default.

    :attr power: the exponent, even, from 0 to 10; 2 (the kernel ``r^2 log
        r``) by default.
    :attr scale: the normalization; ``1 / (8 pi)``, that of
        ``BiharmonicKernel(2)``, by default.
    :attr target_derivative: ``None`` for the potential; ``0`` or ``1`` for
        its derivative with respect to that target coordinate (the kernels
        ``Biharmonic-Dx`` and ``Biharmonic-Dy``), for the exponent 2 only.

    Implements :class:`~volumential.tables.identity.log_channel.PlanarChannel`.
    A derivative channel shares :meth:`segment_moments` with the potential.
    """

    power: int = 2
    scale: float = _BIHARMONIC_SCALE_2D
    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Reject an exponent that is not built and a degenerate scale."""
        _require_axis(self.target_derivative, 2)
        _require_rung(self.power, 0, "DistancePowerLogChannel",
                      self.target_derivative, 2)
        _require_scale(self.scale)

    @property
    def dim(self) -> int:
        """Spatial dimension (2)."""
        return 2

    @property
    def degree(self) -> int:
        """Degree up to the log term, the exponent or one less for a derivative."""
        return int(self.power) - (self.target_derivative is not None)

    @property
    def has_log_term(self) -> bool:
        """``True``: a change of length adds ``log(lam)`` times :meth:`log_term`."""
        return True

    @property
    def center_potential(self) -> float:
        """``scale * int_{[-1,1]^2} r^power log r du``.

        ``int_{[-1,1]^2} r^2 log r du = (4/3) ln 2 + pi/3 - 20/9``, from the
        polar form of the integral over the square, which for another exponent
        ``c - 2`` is ``8 int_0^(pi/4) sec^c t (ln(sec t) / c - 1 / c^2) dt``.  A
        gradient vanishes there by symmetry.
        """
        if self.target_derivative is not None:
            return 0.0
        if self.power != 2:
            c = float(self.power) + 2.0
            sec, w = _secant_rule()
            return self.scale * 8.0 * float(
                np.sum(w * sec**c * (np.log(sec) / c - 1.0 / c**2)))
        return self.scale * (4.0 / 3.0 * math.log(2.0) + math.pi / 3.0
                             - 20.0 / 9.0)

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``r^power log r``, or its ``xi_k`` derivative, at offsets ``d = u - xi``.

        The derivative, of ``r^2 log r``, is ``-d_k (2 log r + 1)``, and 0 at
        the origin.  For ``r^2 log r`` itself:

        Finite wherever the result is representable: an offset whose larger
        component ``m`` lies outside ``[1e-150, 1e150]`` is evaluated from the
        offset scaled by ``1 / m``, of length ``t = hypot(d0 / m, d1 / m)``,
        as ``(m (t^2 (log m + log t))) m``, so that ``r^2`` is not formed.
        Every other offset takes the plain formula ``r2 log(r2) / 2``, bit for
        bit, and the origin gives 0.  ``log r`` is that of
        :class:`~volumential.tables.identity.log_channel.LogDistanceChannel`;
        a higher power is the plain formula times ``r2`` to the remaining power.
        """
        d0 = np.asarray(d0, dtype=np.float64)
        d1 = np.asarray(d1, dtype=np.float64)
        if self.power == 0:
            return LogDistanceChannel().kernel(d0, d1)
        if self.power != 2:
            r2 = np.asarray(d0 * d0 + d1 * d1)
            return r2 ** (int(self.power) // 2 - 1) * _plain_power_log(r2)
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
        """Moments ``int P_b r^power log r`` along ``[-1, 1]``, ``b < n``.

        From the closed-form ``log r`` moments by one integration by parts per
        step of 2 in the exponent (see the module); banded, no recurrence in
        ``b``.

        :arg height: each target's distance from the segment's line (signed
            or not; only ``|h|`` enters).
        :arg axial: each target's coordinate along the line.
        :returns: an array of shape ``(n, N)``.  Finite for every finite
            target, including targets on the segment and at its ends.
        """
        if self.power == 0:
            return _log_segment_moments(height, axial, n)
        return _power_log_segment_moments(height, axial, n, int(self.power))

    def segment_gradient_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, along: bool
    ) -> np.ndarray:
        """Target derivatives of :meth:`segment_moments`, in closed form.

        For the exponent 2 only, as :attr:`target_derivative`; see the module.
        No edge moment is differentiated numerically.

        :arg height: the line's coordinate minus each target's, across it.
        :arg axial: each target's coordinate along the line.
        :arg along: differentiate in the target's coordinate along the line
            or across it.
        :returns: an array of shape ``(n, N)``, finite for every finite
            target.
        :raises ValueError: for an exponent other than 2.
        """
        if self.power != 2:
            raise ValueError(
                "DistancePowerLogChannel builds segment gradient moments of "
                f"power 2 only, got power {self.power!r}")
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
        """Volume moments by the 2D Euler identity.

        The coefficient is ``2 + power + |alpha|``.  For a derivative channel,
        their derivative in the target's coordinate.

        :arg xi: targets of shape ``(T, 2)`` in the reference frame.
        :arg faces: the four edges of the square, as
            :meth:`~volumential.tables.identity.region.AxisAlignedBox.faces`
            lists them.
        :arg edge_values: per edge, its moments :meth:`segment_moments` of
            shape ``(n, T)`` along the edge.
        :returns: ``L`` of shape ``(n^2, T)``, flat index ``a0 n + a1``.
        """
        x = np.asarray(xi, dtype=np.float64)
        poly = (_square_distance2_moments(x, n) if self.power == 2
                else _square_even_power_moments(x, n, int(self.power)))
        levels = _square_levels(n)
        source = {total: poly[levels[total]["idx"]]
                  for total in range(min(int(self.power) + 1, len(levels)))}
        # d + deg of the potential, also for a derivative
        big_l, s, raw = _planar_euler_volume(
            x, faces, edge_values, n, float(self.dim + int(self.power)), source)
        if self.target_derivative is None:
            return big_l
        return _planar_gradient(s, raw, self.target_derivative, n)

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """``int_B l_i0(u0) l_i1(u1) |u - xi|^power du`` for the cardinal modes.

        ``(lam r)^p log(lam r) = lam^p (r^p log r + log(lam) r^p)``.  Taken
        from the Legendre form, exact at every order (for ``r^2`` Gauss
        quadrature at the nodes is exact from ``q = 2`` only).  For a derivative
        channel, its derivative in ``xi_k``, ``int_B l_i0 l_i1 2 (xi_k - u_k)
        du``.

        :arg xi: targets of shape ``(T, 2)`` in the reference frame.
        :arg change_of_basis: ``c`` with ``l_j = sum_k c[j, k] P_k``.
        :returns: an array of shape ``(q, q, T)``.
        """
        x = np.asarray(xi, dtype=np.float64)
        c = np.asarray(change_of_basis, dtype=np.float64)
        q = c.shape[0]
        if self.power != 2:
            half = int(self.power) // 2
            top = min(q, 2 * half + 1)
            u0, u1 = (np.einsum("ab,jbt->jat", c[:, :top],
                                _segment_even_power_moments(x[:, k], top, half))
                      for k in range(2))
            return _combine_even_powers(u0, u1, half)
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


def _segment_even_power_moments(x: np.ndarray, top: int, half: int) -> np.ndarray:
    """``int_{-1}^{1} P_a(u) (u - x)^(2 j) du`` for ``j <= half``, ``a < top``.

    By Gauss quadrature, exact for these polynomials.

    :returns: an array of shape ``(half + 1, top, T)``.
    """
    nodes, weights = gauss_rule((2 * half + top) // 2 + 1)
    wp = weights * legendre_values(nodes, top)
    d2 = (nodes[:, None] - x[None, :]) ** 2
    return np.stack([wp @ d2**j for j in range(half + 1)])


def _combine_even_powers(m0: np.ndarray, m1: np.ndarray, half: int) -> np.ndarray:
    """``int f_a g_b (d0^2 + d1^2)^half`` from the moments of each axis.

    :arg m0: ``int f_a d0^(2 j)`` of shape ``(half + 1, A, T)``.
    :arg m1: ``int g_b d1^(2 j)`` of shape ``(half + 1, B, T)``.
    :returns: an array of shape ``(A, B, T)``.
    """
    binomials = np.array([math.comb(half, j) for j in range(half + 1)], dtype=float)
    return np.einsum("j,jat,jbt->abt", binomials, m0, m1[::-1])


def _square_even_power_moments(x: np.ndarray, n: int, power: int) -> np.ndarray:
    """``int_B P_a(u0) P_b(u1) |u - xi|^power du``, *power* even: ``(n^2, T)``.

    The flat index is ``a n + b``; zero at total degrees above *power*.
    """
    half = power // 2
    top = min(n, power + 1)
    m0, m1 = (_segment_even_power_moments(x[:, k], top, half) for k in range(2))
    out = np.zeros((n, n, x.shape[0]))
    out[:top, :top] = _combine_even_powers(m0, m1, half)
    a = np.arange(n)
    out[a[:, None] + a[None, :] > power] = 0.0
    return out.reshape(n * n, x.shape[0])


def _power_log_segment_moments(
    height: np.ndarray, axial: np.ndarray, n: int, power: int = 2
) -> np.ndarray:
    """Body of :meth:`DistancePowerLogChannel.segment_moments`, *power* >= 2.

    ``r^2 log r`` from ``log r``, then each power ``2 j`` from the one below,
    with ``e`` its moments, ``q`` those of ``r^(2 j)`` and ``N_k = int P_k (v -
    eta) r^(2 j - 2) log r``:

        ``e_b = 2 j (N_{b-1} - N_{b+1}) / (2 b + 1) + q_b / (2 j)``, ``b >= 1``,
        ``(2 j + 1) e_0 = [(v - eta) r^(2 j) log r] + 2 j h^2 e^(j-1)_0
        - int (v - eta)^2 r^(2 j - 2)``.

    Each step reads two degrees more of the moments below.
    """
    h = np.abs(np.asarray(height, dtype=np.float64).ravel())
    eta = np.asarray(axial, dtype=np.float64).ravel()
    out = _square_log_segment_moments(h, eta, n + power - 2)
    if n == 0 or h.size == 0 or power == 2:
        return out[:n]
    h2 = h * h
    nodes, weights = gauss_rule(power + 1)
    wp = weights * legendre_values(nodes, power + 1)
    t2 = (nodes[:, None] - eta[None, :]) ** 2
    right, left = 1.0 - eta, 1.0 + eta
    r2p, r2m = h2 + right * right, h2 + left * left
    end_p, end_m = right * _plain_power_log(r2p), left * _plain_power_log(r2m)
    for j in range(2, power // 2 + 1):
        top = n + power - 2 * j
        nk = _banded_mul_shift(out, eta, top + 1)
        below = (h2 + t2) ** (j - 1)
        poly = wp[:2 * j + 1] @ (below * (h2 + t2))
        end_p, end_m = end_p * r2p, end_m * r2m
        e = np.empty((top, eta.size))
        e[0] = (end_p + end_m + 2 * j * h2 * out[0]
                - weights @ (t2 * below)) / (2 * j + 1)
        for b in range(1, top):
            e[b] = 2 * j * (nk[b - 1] - nk[b + 1]) / (2 * b + 1)
            if b <= 2 * j:
                e[b] += poly[b] / (2 * j)
        out = e
    return out


def _square_log_segment_moments(
    height: np.ndarray, axial: np.ndarray, n: int
) -> np.ndarray:
    """Moments of ``r^2 log r`` along ``[-1, 1]`` from those of ``log r``."""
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


# {{{ even powers, which are polynomials


@dataclass(frozen=True)
class EvenPowerChannel:
    """The kernel ``r^power`` times *scale* for an even *power*, in 2D or 3D.

    It is a polynomial of the offset, so there is nothing singular to reduce:
    a tensor Gauss rule integrates it exactly against every cardinal function,
    and the route planner takes that rule for every row
    (:attr:`exact_degree`).

    :attr power: the exponent, even, from 0 to 10.
    :attr dim: the spatial dimension, 2 or 3.
    :attr scale: the normalization.
    """

    power: int = 0
    dim: int = 3
    scale: float = 1.0

    def __post_init__(self) -> None:
        """Reject an exponent that is not built and a degenerate scale."""
        _require_rung(self.power, 0, "EvenPowerChannel")
        _require_scale(self.scale)
        if self.dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {self.dim!r}")

    @property
    def degree(self) -> int:
        """Degree of homogeneity, the exponent."""
        return int(self.power)

    @property
    def exact_degree(self) -> int:
        """The kernel's degree as a polynomial in each coordinate."""
        return int(self.power)

    @property
    def target_derivative(self) -> int | None:
        """``None``: the channel is a potential."""
        return None

    @property
    def has_log_term(self) -> bool:
        """``False``: the kernel is homogeneous."""
        return False

    @property
    def center_potential(self) -> float:
        """``scale * int_{[-1,1]^dim} |u|^power du``."""
        x, w = gauss_rule(int(self.power) + 1)
        r2, weight = np.zeros(()), np.ones(())
        for _ in range(self.dim):
            r2 = np.add.outer(r2, x * x)
            weight = np.multiply.outer(weight, w)
        return self.scale * float(np.sum(weight * self.kernel_of_square(r2)))

    def kernel_of_square(self, r2: np.ndarray) -> np.ndarray:
        """``r^power`` at squared distances *r2*."""
        return np.asarray(r2, dtype=np.float64) ** (int(self.power) // 2)

    def kernel(self, *arg: np.ndarray) -> np.ndarray:
        """``r^power`` at squared distances in 3D, at offsets ``(d0, d1)`` in 2D."""
        if self.dim == 3:
            (r2,) = arg
            return self.kernel_of_square(r2)
        d0, d1 = arg
        return self.kernel_of_square(d0 * d0 + d1 * d1)


# }}}
