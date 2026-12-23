# SPDX-License-Identifier: MIT
r"""Third target derivatives of the biharmonic kernels, for the table builder.

With ``d = u - xi`` the source minus the target and ``(delta d)_ijk =
delta_ij d_k + delta_ik d_j + delta_jk d_i``, the third derivatives of ``r``
(3D) and ``r^2 log r`` (2D) in the target's coordinates ``i``, ``j`` and ``k``
are

.. math::

    \partial_i \partial_j \partial_k r
        = \frac{(\delta d)_{ijk}}{r^3} - \frac{3 d_i d_j d_k}{r^5},
    \qquad
    \partial_i \partial_j \partial_k (r^2 \log r)
        = -\frac{2 (\delta d)_{ijk}}{r^2} + \frac{4 d_i d_j d_k}{r^4} .

They are the tensor in the stresses of Stokes flow and elasticity.  They grow
like ``1/r^2`` in 3D and ``1/r`` in 2D, so they are integrable and a table
entry is an ordinary integral, for a target inside its source box too.  Nothing
is lost by differentiating under the integral a third time: the second
derivatives grow like ``1/r`` and ``log r``, and the surface term on a sphere
of radius ``eps`` about the target, of size ``eps^2 / eps`` and ``eps
|log eps|``, tends to zero.  A fourth derivative would leave a contact term.

**Volume.**  As for the second derivatives
(:mod:`~volumential.tables.identity.second_derivatives`), nothing is
differentiated in the volume.  The kernels are homogeneous, of degree ``-2``
and ``-1`` and without a log term, and the Euler identity is applied to them
directly, with coefficient ``1 + |alpha|`` in both dimensions and no source.
They enter through their moments on the faces (edges in 2D), each weighted by
its distance from the target.

**Lines.**  On a line at distance ``delta`` from the target, with ``l`` the
offset along it and ``u`` the unit vector across it, every component is a
combination, with coefficients of size at most three, of the moments of ``l /
r^3``, ``delta^2 / r^3``, ``delta^2 l / r^5`` and ``delta^4 / r^5``, the second
and fourth divided by ``delta``.  In the prolate coordinates ``lambda = (r_+ +
r_-) / 2`` and ``mu = eta / lambda``, with ``P = P_b(mu)``, ``Q =
Q_b(lambda)``, ``S = (1 - lambda^2) Q_b'(lambda)``, ``W = 1 - mu^2``, ``D =
lambda^2 - mu^2 = r_+ r_-`` and ``delta^2 = (lambda^2 - 1) W``,

.. math::

    \int P_b \frac{\delta^2 l}{r^5} &= \frac{2}{3 D^2} \Bigl[
        (\lambda^2 W^2 - \mu^2 \delta^2) P' S
        + \delta^2 \Bigl( \frac{\lambda W (\lambda^2 + 3 \mu^2)}{D} P' Q
        - \frac{\mu (3 \lambda^2 + \mu^2)}{D} P S
        - 2 b (b + 1) \lambda \mu P Q \Bigr) \Bigr], \\
    \int P_b \frac{\delta^4}{r^5} &= \frac{2}{3 D^2} \Bigl[
        \lambda W \Bigl( (\lambda^2 + 1) W
        + \frac{2 (\lambda^2 + \mu^2) \delta^2}{D} \Bigr) P S \\
        &\qquad + W \delta^2 \bigl( b (b + 1) \lambda^2 P Q
        + 2 \lambda \mu P' S \bigr)
        + \delta^4 \Bigl( \mu P' Q
        \Bigl( 1 + \frac{2 (\lambda^2 + \mu^2)}{D} \Bigr)
        + \mu^2 P'' Q \Bigr) \Bigr] .

They come from differentiating ``int P_b / r = 2 P Q`` in ``eta`` and
``delta``.  In 2D, with ``z = eta + i |h|``, the edge moments are combinations
of ``Q_b(z)`` and ``|h| Q_b'(z)``.

**Faces** (3D) are taken by Gauss quadrature in one in-face axis and these
closed forms along the other.  Where the target is too close to the plane for
that, a component with an in-face axis is the derivative along it of a second
derivative, whose moments are known, by parts; the normal one follows from the
trace ``2 h / r^3``.  This loses digits with the order, and the planner uses it
only for faces so near the target that their weight, the distance, takes the
loss back.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from volumential.tables.identity.channels import (
    InverseDistanceChannel,
    _euler_volume_moments,
    _face_recurrence,
    _height_times_solid_angle,
    _segment_moments,
)
from volumential.tables.identity.legendre import gauss_rule, legendre_values
from volumential.tables.identity.log_channel import (
    LogDistanceChannel,
    _legendre_q_complex,
    _planar_euler_volume,
)
from volumential.tables.identity.region import PlanarFace
from volumential.tables.identity.second_derivatives import (
    _FaceHessian,
    _first_line_moments,
    _hessian_on_lines,
    _legendre_derivative_moments,
    _prolate_line,
)


__all__ = [
    "DistanceThirdDerivativeChannel",
    "PowerLogThirdDerivativeChannel",
]


def _require_component(component: object, dim: int) -> None:
    if not (isinstance(component, tuple) and len(component) == 3
            and all(type(a) is int and 0 <= a < dim for a in component)
            and component[0] <= component[1] <= component[2]):
        raise ValueError(
            "component must be a triple (i, j, k) of axes with 0 <= i <= j <= "
            f"k < {dim}, got {component!r}")


def _trace_vector(
    component: tuple[int, int, int], d: Sequence[np.ndarray]
) -> np.ndarray | float:
    """``delta_ij d_k + delta_ik d_j + delta_jk d_i``."""
    i, j, k = component
    out: np.ndarray | float = 0.0
    for a, b, c in ((i, j, k), (i, k, j), (j, k, i)):
        if a == b:
            out = out + d[c]
    return out


# {{{ 3D


def _cubic_line_moments(
    dist2: np.ndarray, axial: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Moments of ``l/r^3``, ``delta^2/r^3``, ``delta^2 l/r^5``, ``delta^4/r^5``.

    The closed forms of the module, for a target off the closed segment.

    :arg dist2: ``delta^2``, the squared distance of each target from the line.
    :arg axial: each target's coordinate along it.
    :returns: four arrays of shape ``(n, N)``.
    """
    line = _prolate_line(dist2, axial, n)
    along, across = _first_line_moments(line)
    d2, lam, mu, w = line.dist2, line.lam, line.mu, line.one_mu2
    p, q = line.p, line.q
    dp = _legendre_derivative_moments(p, 0)
    ddp = _legendre_derivative_moments(dp, 0)
    s = np.empty_like(q)
    s[0] = 1.0
    if n > 1:
        s[1] = lam - line.lam2_m1 * q[0]
    # b (Q_{b-1} - lambda Q_b) loses digits like b log(1/(lambda - 1)) next to
    # the segment, where the recurrence, whose terms are small there, does not
    near = line.lam2_m1 * n * n < 0.5
    for b in range(1, n):
        direct = b * (q[b - 1] - lam * q[b])
        s[b] = np.where(near, s[b], direct)
        if b + 1 < n:
            s[b + 1] = s[b - 1] - (2 * b + 1) * line.lam2_m1 * q[b]
    sep = line.r_plus * line.r_minus
    lam2, mu2 = lam * lam, mu * mu
    ratio = d2 / sep
    c = 2.0 / (3.0 * sep * sep)
    nb = (np.arange(n) * np.arange(1, n + 1)).astype(np.float64)[:, None]
    along5 = c * (
        (lam2 * w * w - mu2 * d2) * dp * s
        + ratio * lam * w * (lam2 + 3.0 * mu2) * dp * q
        - ratio * mu * (3.0 * lam2 + mu2) * p * s
        - 2.0 * d2 * nb * lam * mu * p * q)
    across5 = c * (
        lam * w * ((lam2 + 1.0) * w + 2.0 * (lam2 + mu2) * ratio) * p * s
        + w * d2 * (nb * lam2 * p * q + 2.0 * lam * mu * dp * s)
        + d2 * (d2 + 2.0 * (lam2 + mu2) * ratio) * mu * dp * q
        + d2 * d2 * mu2 * ddp * q)
    return along, across, along5, across5


@dataclass(frozen=True)
class _FaceThirdDerivative:
    """One component of ``d_i d_j d_k r`` on faces of one orientation.

    :attr component: the component in the face's own axes: 0 and 1 for its
        in-face axes in increasing order, 2 for its normal.
    """

    component: tuple[int, int, int]

    def face_moments_semianalytic(
        self,
        height: np.ndarray,
        eta0: np.ndarray,
        eta1: np.ndarray,
        n: int,
        gauss_axis: int,
        n_nodes: int,
    ) -> np.ndarray:
        """Face moments ``(n, n, N)``: Gauss in *gauss_axis*, lines across it."""
        h = np.asarray(height, dtype=np.float64).ravel()
        e0 = np.asarray(eta0, dtype=np.float64).ravel()
        e1 = np.asarray(eta1, dtype=np.float64).ravel()
        nodes, weights = gauss_rule(n_nodes)
        wp = weights[None, :] * legendre_values(nodes, n)
        e_gauss, e_line = (e0, e1) if gauss_axis == 0 else (e1, e0)
        shape = (n_nodes, h.size)
        d_gauss = nodes[:, None] - e_gauss[None, :]
        normal = np.broadcast_to(h[None, :], shape)
        d2 = normal * normal + d_gauss * d_gauss
        along, across, along5, across5 = (
            v.reshape(n, *shape)
            for v in _cubic_line_moments(
                d2, np.broadcast_to(e_line[None, :], shape), n))
        delta = np.sqrt(d2)
        with np.errstate(divide="ignore", invalid="ignore"):
            unit = {axis: np.where(delta > 0.0, d / delta, 0.0)
                    for axis, d in ((gauss_axis, d_gauss), (2, normal))}
            inverse = np.where(delta > 0.0, 1.0 / delta, 0.0)
        line = 1 - gauss_axis
        crossing = [axis for axis in self.component if axis != line]
        if len(crossing) == 0:
            seg = 3.0 * along5
        elif len(crossing) == 1:
            seg = unit[crossing[0]] * inverse * (3.0 * across5 - 2.0 * across)
        elif len(crossing) == 2:
            a, b = crossing
            seg = -3.0 * unit[a] * unit[b] * along5
            if a == b:
                seg = seg + along
        else:
            a, b, c = crossing
            trace = 0.0
            for i, j, k in ((a, b, c), (a, c, b), (b, c, a)):
                if i == j:
                    trace = trace + unit[k]
            seg = inverse * (
                trace * across - 3.0 * unit[a] * unit[b] * unit[c] * across5)
        out = np.einsum("gs,lsn->gln", wp, seg)
        if gauss_axis == 0:
            return out
        return np.ascontiguousarray(np.transpose(out, (1, 0, 2)))

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments ``(n, n, N)`` from those of the second derivatives.

        For a target off the face's edges.
        """
        h = np.asarray(height, dtype=np.float64).ravel()
        eta = [np.asarray(e, dtype=np.float64).ravel() for e in (eta0, eta1)]
        i, j, k = self.component
        if i < 2:
            return _by_parts(h, eta, n, i, (j, k))
        # the trace of the third derivatives is the gradient of 2/r
        out = 2.0 * _solid_angle_moments(h, eta, n)
        for axis in range(2):
            out -= _by_parts(h, eta, n, axis, (axis, 2))
        return out


def _parity(n: int) -> np.ndarray:
    return np.where(np.arange(n) % 2 == 0, 1.0, -1.0)


def _add_edges(
    out: np.ndarray, axis: int, plus: np.ndarray, minus: np.ndarray
) -> None:
    """Add ``-P_b(1) plus + P_b(-1) minus``, ``b`` the degree in *axis*."""
    moved = np.moveaxis(out, axis, 0)
    moved += _parity(out.shape[0])[:, None, None] * minus - plus


def _by_parts(
    h: np.ndarray, eta: list[np.ndarray], n: int, axis: int, rest: tuple[int, int]
) -> np.ndarray:
    """Moments of ``d_axis H``, ``H`` the second derivative *rest* of ``r``."""
    out = _legendre_derivative_moments(
        _FaceHessian(rest).face_moments_recurrence(h, eta[0], eta[1], n), axis)
    line = 1 - axis
    edges = []
    for side in (1.0, -1.0):
        offset = side - eta[axis]
        edges.append(_hessian_on_lines(
            rest, line, {axis: offset, 2: h}, h * h + offset * offset,
            eta[line], n))
    _add_edges(out, axis, *edges)
    return out


def _solid_angle_moments(
    h: np.ndarray, eta: list[np.ndarray], n: int
) -> np.ndarray:
    """Moments of ``h / r^3``, by the three-term recurrence in each axis."""
    big_f = _face_recurrence(h, eta[0], eta[1], n)[0]
    # h times the moments of d_a / r^3, by parts from those of 1/r
    shifted = []
    for axis in range(2):
        t = _legendre_derivative_moments(big_f, axis)
        edges = [
            _segment_moments(h * h + (side - eta[axis]) ** 2, eta[1 - axis],
                             n, 0, n)[0]
            for side in (1.0, -1.0)]
        _add_edges(t, axis, *edges)
        shifted.append(h * t)
    out = np.empty_like(big_f)
    out[0, 0] = np.sign(h) * _height_times_solid_angle(
        h, eta[0], eta[1]) / np.where(h == 0.0, 1.0, np.abs(h))

    def step(view: np.ndarray, t: np.ndarray, e: np.ndarray) -> None:
        for b in range(n - 1):
            below = view[b - 1] if b else 0.0
            view[b + 1] = ((2 * b + 1) * (e * view[b] + t[b]) - b * below) / (b + 1)

    step(out[0], shifted[1][0], eta[1])
    step(out, shifted[0], eta[0])
    return out


@dataclass(frozen=True)
class DistanceThirdDerivativeChannel:
    """``d_i d_j d_k r`` in 3D times *scale*, ``(i, j, k)`` the *component*.

    :attr component: the three target axes, in increasing order.
    :attr scale: the normalization; ``-1 / (8 pi)``, that of
        ``BiharmonicKernel(3)``, by default.
    """

    component: tuple[int, int, int]
    scale: float = -1.0 / (8.0 * math.pi)

    def __post_init__(self) -> None:
        """Reject a component that is not an ordered triple of axes."""
        _require_component(self.component, 3)

    @property
    def dim(self) -> int:
        """Spatial dimension (3)."""
        return 3

    @property
    def degree(self) -> int:
        """Degree of homogeneity (-2)."""
        return -2

    @property
    def threshold_channel(self) -> InverseDistanceChannel:
        """The potential whose route threshold these tables take, ``1/r``."""
        return InverseDistanceChannel()

    @property
    def center_potential(self) -> float:
        """The integral over the reference cube at its centre, 0 by symmetry."""
        return 0.0

    def displacement_kernel(
        self, d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, r2: np.ndarray
    ) -> np.ndarray:
        """``(delta d)_ijk / r^3 - 3 d_i d_j d_k / r^5`` at offsets ``d``.

        :arg r2: their squared length, positive.
        """
        r = np.sqrt(r2)
        # offsets over r first: r^5 overflows long before r^2 does
        n = [d / r for d in (d0, d1, d2)]
        i, j, k = self.component
        if i == j == k:
            a, b = (n[axis] for axis in range(3) if axis != i)
            return 3.0 * n[i] * (a * a + b * b) / r / r
        return (_trace_vector(self.component, n)
                - 3.0 * n[i] * n[j] * n[k]) / r / r

    def face_channel(self, normal_axis: int) -> _FaceThirdDerivative:
        """The face moments' channel on the faces normal to *normal_axis*."""
        local = [axis for axis in range(3) if axis != normal_axis] + [normal_axis]
        i, j, k = sorted(local.index(axis) for axis in self.component)
        return _FaceThirdDerivative((i, j, k))

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        face_values: Sequence[np.ndarray | None],
        n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^3, T)`` by the Euler identity.

        :arg face_values: per face, the moments of :meth:`face_channel`; a
            face whose plane holds the target has weight zero.
        """
        return _euler_volume_moments(xi, faces, face_values, n, 1.0)


# }}}


# {{{ 2D


@dataclass(frozen=True)
class PowerLogThirdDerivativeChannel:
    """``d_i d_j d_k (r^2 log r)`` in 2D times *scale*.

    :attr component: the three target axes ``(i, j, k)``, in increasing order.
    :attr scale: the normalization; ``1 / (8 pi)``, that of
        ``BiharmonicKernel(2)``, by default.
    """

    component: tuple[int, int, int]
    scale: float = 1.0 / (8.0 * math.pi)

    def __post_init__(self) -> None:
        """Reject a component that is not an ordered triple of axes."""
        _require_component(self.component, 2)

    @property
    def dim(self) -> int:
        """Spatial dimension (2)."""
        return 2

    @property
    def degree(self) -> int:
        """Degree of homogeneity (-1)."""
        return -1

    @property
    def target_derivative(self) -> None:
        """No gradient is taken of this channel's own moments."""
        return None

    @property
    def threshold_channel(self) -> LogDistanceChannel:
        """The potential whose route threshold these tables take, ``log r``."""
        return LogDistanceChannel()

    @property
    def has_log_term(self) -> bool:
        """Whether a change of length adds a term.  It only scales this kernel."""
        return False

    @property
    def center_potential(self) -> float:
        """The integral over the reference square at its centre, 0 by symmetry."""
        return 0.0

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``-2 (delta d)_ijk / r^2 + 4 d_i d_j d_k / r^4`` at ``d = u - xi``.

        0 at the origin, the mean over the directions.
        """
        d0 = np.asarray(d0, dtype=np.float64)
        d1 = np.asarray(d1, dtype=np.float64)
        big = np.maximum(np.abs(d0), np.abs(d1))
        with np.errstate(invalid="ignore", divide="ignore"):
            s = tuple(np.where(big > 0.0, d / big, 0.0) for d in (d0, d1))
        t2 = np.where(big > 0.0, s[0] * s[0] + s[1] * s[1], 1.0)
        i, j, k = self.component
        if i == j == k:
            other = s[1 - i]
            value = -2.0 * s[i] * (t2 + 2.0 * other * other) / (t2 * t2)
        else:
            # d_a^2 d_b with a != b
            a, b = (i, k) if i == j else (k, i)
            value = 2.0 * s[b] * (s[a] * s[a] - s[b] * s[b]) / (t2 * t2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(big > 0.0, value / big, 0.0)

    def edge_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, normal_axis: int
    ) -> np.ndarray:
        """Moments ``int P_b k`` along the segment ``[-1, 1]``, in closed form.

        :arg height: the line's coordinate minus each target's, across it.
        :arg axial: each target's coordinate along the line.
        :arg normal_axis: the axis across the line.
        :returns: an array of shape ``(n, N)``, finite for every finite target:
            on the open segment the principal value, and at its ends, where
            the moments diverge but have weight zero in
            :meth:`volume_moments`, 0.
        """
        h = np.asarray(height, dtype=np.float64).ravel()
        eta = np.asarray(axial, dtype=np.float64).ravel()
        out = np.zeros((n, h.size))
        live = np.flatnonzero((h != 0.0) | (np.abs(eta) != 1.0))
        if n == 0 or live.size == 0:
            return out
        h = h[live]
        z = eta[live] + 1j * np.abs(h)
        q = _legendre_q_complex(z, n)
        # |h| Q_b'(z)
        slope = np.empty_like(q)
        over = np.abs(h) / ((z - 1.0) * (z + 1.0))
        slope[0] = -over
        for b in range(1, n):
            slope[b] = b * (z * q[b] - q[b - 1]) * over
        normals = sum(axis == normal_axis for axis in self.component)
        if normals == 0:
            value = 4.0 * (np.real(q) + np.imag(slope))
        elif normals == 1:
            value = -4.0 * np.sign(h) * np.real(slope)
        elif normals == 2:
            value = 4.0 * (np.real(q) - np.imag(slope))
        else:
            value = 4.0 * np.sign(h) * (2.0 * np.imag(q) + np.real(slope))
        out[:, live] = value
        return out

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray],
        n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^2, T)`` by the 2D Euler identity.

        :arg edge_values: per edge, its :meth:`edge_moments`.
        """
        return _planar_euler_volume(np.asarray(xi, dtype=np.float64), faces,
                                    edge_values, n, 1.0, {})[0]

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """``(q, q, T)`` zeros: there is no log term."""
        return 0.0 * LogDistanceChannel().log_term(xi, change_of_basis)


# }}}
