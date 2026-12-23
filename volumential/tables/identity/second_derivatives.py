# SPDX-License-Identifier: MIT
r"""Second target derivatives of the biharmonic kernels, for the table builder.

With ``d = u - xi`` the source minus the target, the second derivatives of
``r`` (3D) and ``r^2 log r`` (2D) in the target's coordinates ``j`` and ``k``
are

.. math::

    \partial_j \partial_k r = \frac{\delta_{jk}}{r} - \frac{d_j d_k}{r^3},
    \qquad
    \partial_j \partial_k (r^2 \log r)
        = \delta_{jk} (2 \log r + 1) + \frac{2 d_j d_k}{r^2} .

Both are integrable, so a table entry is an ordinary integral, with no contact
term.  The first is homogeneous of degree ``-1``.  The second is homogeneous of
degree 0 up to its log term: a change of length ``lam`` adds ``2 delta_jk
log(lam)``.  Next to the target it is bounded apart from the logarithm, but
depends on the direction.

**Nothing is differentiated in the volume.**  The Euler identity holds for any
homogeneous kernel, not only for functions of ``r``, so it is applied to the
second derivative itself.  In 3D the volume recurrence is that of ``1/r``, with
coefficient ``2 + |alpha|``; in 2D that of ``log r``, with ``8 delta_jk`` as the
source at ``alpha = 0`` in place of 4.  The kernel enters only through its
moments on the faces (edges in 2D), each weighted by its distance from the
target.  A face whose plane holds the target has weight zero and is skipped;
the end faces that a first derivative needs at weight one do not appear.

**Lines.**  On a line at distance ``delta`` from the target, with ``d_l`` the
offset along it, every component is a combination, with coefficients of size at
most one, of the moments of ``1/r``, ``d_l / r^3`` and ``delta^2 / r^3``: since
``1/r - d_l^2 / r^3 = delta^2 / r^3``, there is no cancellation between the two
terms of the kernel.  In the prolate coordinates ``lambda = (r_+ + r_-) / 2``
and ``mu = eta / lambda`` of the ``1/r`` moments ``2 P_b(mu) Q_b(lambda)``,
with ``r_+ r_- = lambda^2 - mu^2``,

.. math::

    \int P_b \frac{d_l}{r^3} &= \frac{2 b}{r_+ r_-}
        \bigl[\lambda P_{b-1} Q_b - \mu P_b Q_{b-1}\bigr], \\
    \int P_b \frac{\delta^2}{r^3} &= \frac{2 b}{r_+ r_-}
        \bigl[\lambda (1 - \mu^2) P_b (Q_{b-1} - \lambda Q_b)
        + \mu (\lambda^2 - 1) (P_{b-1} - \mu P_b) Q_b\bigr]

for ``b >= 1``, and ``-2 mu / (r_+ r_-)`` and ``2 lambda (1 - mu^2) / (r_+
r_-)`` for ``b = 0``.  In 2D, with ``z = eta + i |h|``, ``int P_b d_l / r^2 =
-2 Re Q_b(z)`` and ``int P_b h^2 / r^2 = -2 |h| Im Q_b(z)``.

**Faces** (3D) are taken by Gauss quadrature in one in-face axis and these
closed forms along the other, or, where the target is too close to the plane
for that, from the recurrence for the moments ``F`` of ``1/r``: the in-face
integration by parts and the in-face Euler identity give every component from
``F`` and its edges.  That step does differentiate, within the face, and loses
digits like the square of the order; the planner uses it only for faces so
near the target that their weight, the distance, takes the loss back.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from volumential.tables.identity.channels import (
    _TINY_LAMBDA_OFFSET,
    InverseDistanceChannel,
    _banded_mul_shift,
    _edge_term,
    _euler_volume_moments,
    _face_recurrence,
    _lambda_minus_one,
    _legendre_q,
    _log_lambda_minus_one_inside,
    _segment_moments,
)
from volumential.tables.identity.legendre import gauss_rule, legendre_values
from volumential.tables.identity.log_channel import (
    LogDistanceChannel,
    _legendre_q_complex,
    _log_segment_moments,
    _planar_euler_volume,
)
from volumential.tables.identity.region import PlanarFace


__all__ = [
    "DistanceHessianChannel",
    "PowerLogHessianChannel",
]


def _require_component(component: object, dim: int) -> None:
    if not (isinstance(component, tuple) and len(component) == 2
            and all(type(a) is int and 0 <= a < dim for a in component)
            and component[0] <= component[1]):
        raise ValueError(
            "component must be a pair (j, k) of axes with 0 <= j <= k < "
            f"{dim}, got {component!r}")


# {{{ 3D


@dataclass(frozen=True)
class _ProlateLine:
    """Targets in the prolate coordinates of the segment ``[-1, 1]``.

    ``lam = (r_+ + r_-) / 2`` and ``mu = eta / lam``, with the products the
    line moments need, each without cancellation, and the values ``p`` of
    ``P_b(mu)`` and ``q`` of ``Q_b(lam)``, shape ``(n, N)``.
    """

    dist2: np.ndarray
    r_plus: np.ndarray
    r_minus: np.ndarray
    lam: np.ndarray
    mu: np.ndarray
    lam2_m1: np.ndarray
    one_mu2: np.ndarray
    p: np.ndarray
    q: np.ndarray


def _prolate_line(dist2: np.ndarray, axial: np.ndarray, n: int) -> _ProlateLine:
    """The coordinates and Legendre values of targets off the segment."""
    d2 = np.asarray(dist2, dtype=np.float64).ravel()
    eta = np.asarray(axial, dtype=np.float64).ravel()
    rp = np.sqrt(d2 + (eta - 1.0) ** 2)
    rm = np.sqrt(d2 + (eta + 1.0) ** 2)
    lam_m1 = _lambda_minus_one(d2, eta, rp, rm)
    lam = lam_m1 + 1.0
    mu = eta / lam
    with np.errstate(divide="ignore", over="ignore"):
        q0 = 0.5 * np.log1p(2.0 / lam_m1)
    tiny = np.flatnonzero(lam_m1 < _TINY_LAMBDA_OFFSET)
    if tiny.size:
        q0[tiny] = 0.5 * (np.log(2.0 + lam_m1[tiny]) - _log_lambda_minus_one_inside(
            d2[tiny], eta[tiny], rp[tiny], rm[tiny]))
    q = _legendre_q(lam, lam_m1, q0, n, n)
    p = legendre_values(mu, n)
    lam2_m1 = lam_m1 * (lam_m1 + 2.0)
    # 1 - mu^2 from delta^2 = (lambda^2 - 1) (1 - mu^2), without cancellation
    with np.errstate(divide="ignore", invalid="ignore"):
        one_mu2 = np.where(lam2_m1 > 0.0, d2 / lam2_m1, 1.0 - mu * mu)
    return _ProlateLine(d2, rp, rm, lam, mu, lam2_m1, one_mu2, p, q)


def _line_moments(
    dist2: np.ndarray, axial: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moments of ``1/r``, ``d_l / r^3`` and ``delta^2 / r^3`` along ``[-1, 1]``.

    The closed forms of the module, for a target off the closed segment.

    :arg dist2: ``delta^2``, the squared distance of each target from the line.
    :arg axial: each target's coordinate along it.
    :returns: three arrays of shape ``(n, N)``.
    """
    line = _prolate_line(dist2, axial, n)
    return (2.0 * line.p * line.q, *_first_line_moments(line))


def _first_line_moments(line: _ProlateLine) -> tuple[np.ndarray, np.ndarray]:
    """The last two of :func:`_line_moments`."""
    lam, mu, p, q = line.lam, line.mu, line.p, line.q
    n = p.shape[0]
    c = 2.0 / (line.r_plus * line.r_minus)
    along = np.empty_like(p)
    across = np.empty_like(p)
    along[0] = -c * mu
    across[0] = c * lam * line.one_mu2
    for b in range(1, n):
        along[b] = c * b * (lam * p[b - 1] * q[b] - mu * p[b] * q[b - 1])
        across[b] = c * b * (
            lam * line.one_mu2 * p[b] * (q[b - 1] - lam * q[b])
            + mu * line.lam2_m1 * (p[b - 1] - mu * p[b]) * q[b])
    return along, across


def _hessian_on_lines(
    component: tuple[int, int],
    line: int,
    offsets: Mapping[int, np.ndarray],
    dist2: np.ndarray,
    axial: np.ndarray,
    n: int,
) -> np.ndarray:
    """Moments of one component of ``d_j d_k r`` along lines of axis *line*.

    :arg offsets: the lines' offsets from the targets in the two axes across
        them.
    :arg dist2: the sum of their squares.
    :arg axial: the targets' coordinates along the lines.
    :returns: an array of shape ``(n, *dist2.shape)``.
    """
    plain, along, across = (
        v.reshape(n, *dist2.shape)
        for v in _line_moments(dist2, axial, n))
    j, k = component
    if j == k == line:
        return across
    if line in (j, k):
        return -offsets[k if j == line else j] * along
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(dist2 > 0.0, offsets[j] * offsets[k] / dist2, 0.0)
    return (plain if j == k else 0.0) - ratio * across


def _legendre_derivative_moments(moments: np.ndarray, axis: int) -> np.ndarray:
    """Moments of ``P'_b`` along *axis* from those of ``P_b``: running sums."""
    m = np.moveaxis(moments, axis, 0)
    out = np.zeros_like(m)
    for b in range(1, m.shape[0]):
        out[b] = (2 * b - 1) * m[b - 1] + (out[b - 2] if b > 1 else 0.0)
    return np.moveaxis(out, 0, axis)


@dataclass(frozen=True)
class _FaceHessian:
    """One component of ``d_j d_k r`` on faces of one orientation.

    :attr component: the component in the face's own axes: 0 and 1 for its
        in-face axes in increasing order, 2 for its normal.
    """

    component: tuple[int, int]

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
        seg = _hessian_on_lines(
            self.component, 1 - gauss_axis, {gauss_axis: d_gauss, 2: normal}, d2,
            np.broadcast_to(e_line[None, :], shape), n)
        out = np.einsum("gs,lsn->gln", wp, seg)
        if gauss_axis == 0:
            return out
        return np.ascontiguousarray(np.transpose(out, (1, 0, 2)))

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments ``(n, n, N)`` from the recurrence for those of ``1/r``.

        For a target off the face's edges.
        """
        h = np.asarray(height, dtype=np.float64).ravel()
        eta = [np.asarray(e, dtype=np.float64).ravel() for e in (eta0, eta1)]
        big_f = _face_recurrence(h, eta[0], eta[1], n + 1)[0]
        parity = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        j, k = self.component

        def edges(axis: int) -> list[np.ndarray]:
            # moments of 1/r on the edges v_axis = 1 and -1, n + 1 degrees
            other = eta[1 - axis]
            return [_segment_moments(h * h + (side - eta[axis]) ** 2, other,
                                     n + 1, 0, n)[0] for side in (1.0, -1.0)]

        def join(axis: int, on_axis: np.ndarray, across: np.ndarray) -> np.ndarray:
            # P_b(+-1) on *axis* times the moments of an edge along the other
            out = on_axis[:, None, None] * across[None, :, :]
            return out if axis == 0 else np.transpose(out, (1, 0, 2))

        def along(axis: int) -> np.ndarray:
            # moments of -d_axis / r, the derivative of r
            f = np.moveaxis(big_f, axis, 0)[:, :n]
            b = np.arange(n, dtype=np.float64)[:, None, None]
            below = np.concatenate([np.zeros_like(f[:1]), f[:n - 1]])
            return np.moveaxis(
                eta[axis] * f[:n]
                - ((b + 1.0) * f[1:] + b * below) / (2.0 * b + 1.0),
                0, axis)

        ones = np.ones(n)
        if k < 2:
            # d_j of the moments of -d_k / r: by parts in the face's axis j
            out = _legendre_derivative_moments(along(k), j)
            for side, sign, f in zip((1.0, -1.0), (-ones, parity), edges(j),
                                     strict=True):
                on_edge = (-_edge_term(side - eta[j], f[:n]) if j == k
                           else -_banded_mul_shift(f, eta[k], n))
                out += join(j, sign, on_edge)
            return out
        if j < 2:
            # -h d_j / r^3 = -h times the derivative of 1/r in the face
            out = _legendre_derivative_moments(big_f[:n, :n], j)
            for sign, f in zip((-ones, parity), edges(j), strict=True):
                out += join(j, sign, f[:n])
            return -h * out
        # 1/r - h^2 / r^3, with h^2 / r^3 from the in-face Euler identity of 1/r
        b0, b1 = np.ogrid[:n, :n]
        out = (2.0 + b0 + b1)[:, :, None] * big_f[:n, :n]
        for axis in range(2):
            run = _legendre_derivative_moments(big_f[:n, :n], axis)
            lower = np.moveaxis(np.zeros_like(run), axis, 0)
            lower[1:] = np.moveaxis(run, axis, 0)[:-1]
            out += np.moveaxis(lower, 0, axis) - eta[axis] * run
            for side, sign, f in zip((1.0, -1.0), (ones, parity), edges(axis),
                                     strict=True):
                out -= join(axis, sign, _edge_term(1.0 - side * eta[axis], f[:n]))
        return out


@dataclass(frozen=True)
class DistanceHessianChannel:
    """``d_j d_k r`` in 3D times *scale*, ``(j, k)`` the *component*.

    :attr component: the pair of target axes, in increasing order.
    :attr scale: the normalization; ``-1 / (8 pi)``, that of
        ``BiharmonicKernel(3)``, by default.
    """

    component: tuple[int, int]
    scale: float = -1.0 / (8.0 * math.pi)

    def __post_init__(self) -> None:
        """Reject a component that is not an ordered pair of axes."""
        _require_component(self.component, 3)

    @property
    def dim(self) -> int:
        """Spatial dimension (3)."""
        return 3

    @property
    def degree(self) -> int:
        """Degree of homogeneity (-1)."""
        return -1

    @property
    def threshold_channel(self) -> InverseDistanceChannel:
        """The potential whose route threshold these tables take, ``1/r``."""
        return InverseDistanceChannel()

    @property
    def center_potential(self) -> float:
        """The integral over the reference cube at its centre, scaled.

        By symmetry a third of that of the trace ``2 / r`` for ``j = k``, and
        zero otherwise.
        """
        if self.component[0] != self.component[1]:
            return 0.0
        inverse = InverseDistanceChannel()
        return self.scale * 2.0 / 3.0 * inverse.center_potential / inverse.scale

    def displacement_kernel(
        self, d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, r2: np.ndarray
    ) -> np.ndarray:
        """``delta_jk / r - d_j d_k / r^3`` at offsets ``d = u - xi``.

        :arg r2: their squared length, positive.
        """
        d = (d0, d1, d2)
        j, k = self.component
        r = np.sqrt(r2)
        # offsets over r first: r^3 overflows long before r^2 does
        if j == k:
            a, b = (d[i] / r for i in range(3) if i != j)
            return (a * a + b * b) / r
        return -(d[j] / r) * (d[k] / r) / r

    def face_channel(self, normal_axis: int) -> _FaceHessian:
        """The face moments' channel on the faces normal to *normal_axis*."""
        local = [axis for axis in range(3) if axis != normal_axis] + [normal_axis]
        j, k = sorted(local.index(axis) for axis in self.component)
        return _FaceHessian((j, k))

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
        return _euler_volume_moments(xi, faces, face_values, n, 2.0)


# }}}


# {{{ 2D


@dataclass(frozen=True)
class PowerLogHessianChannel:
    """``d_j d_k (r^2 log r)`` in 2D times *scale*, ``(j, k)`` the *component*.

    :attr component: the pair of target axes, in increasing order.
    :attr scale: the normalization; ``1 / (8 pi)``, that of
        ``BiharmonicKernel(2)``, by default.
    """

    component: tuple[int, int]
    scale: float = 1.0 / (8.0 * math.pi)

    def __post_init__(self) -> None:
        """Reject a component that is not an ordered pair of axes."""
        _require_component(self.component, 2)

    @property
    def dim(self) -> int:
        """Spatial dimension (2)."""
        return 2

    @property
    def degree(self) -> int:
        """Degree up to the log term (0)."""
        return 0

    @property
    def target_derivative(self) -> None:
        """No gradient is taken of this channel's own moments."""
        return None

    @property
    def threshold_channel(self) -> LogDistanceChannel:
        """The potential whose route threshold these tables take, ``log r``."""
        return LogDistanceChannel()

    @property
    def is_diagonal(self) -> bool:
        """Whether ``j = k``."""
        return self.component[0] == self.component[1]

    @property
    def has_log_term(self) -> bool:
        """Whether a change of length adds a term, as it does for ``j = k``."""
        return self.is_diagonal

    @property
    def center_potential(self) -> float:
        """The integral over the reference square at its centre, scaled.

        By symmetry half that of the trace ``4 log r + 4`` for ``j = k``, and
        zero otherwise.
        """
        if not self.is_diagonal:
            return 0.0
        log = LogDistanceChannel()
        return self.scale * (2.0 * log.center_potential / log.scale + 8.0)

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``delta_jk (2 log r + 1) + 2 d_j d_k / r^2`` at ``d = u - xi``.

        At the origin ``-inf`` for ``j = k`` and otherwise 0, the mean over the
        directions.
        """
        d0 = np.asarray(d0, dtype=np.float64)
        d1 = np.asarray(d1, dtype=np.float64)
        big = np.maximum(np.abs(d0), np.abs(d1))
        with np.errstate(invalid="ignore", divide="ignore"):
            s = tuple(np.where(big > 0.0, d / big, 0.0) for d in (d0, d1))
        t2 = np.where(big > 0.0, s[0] * s[0] + s[1] * s[1], 1.0)
        out = 2.0 * s[self.component[0]] * s[self.component[1]] / t2
        if self.is_diagonal:
            with np.errstate(divide="ignore"):
                out = out + 1.0 + 2.0 * LogDistanceChannel().kernel(d0, d1)
        return out

    def edge_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, normal_axis: int
    ) -> np.ndarray:
        """Moments ``int P_b k`` along the segment ``[-1, 1]``, in closed form.

        :arg height: the line's coordinate minus each target's, across it.
        :arg axial: each target's coordinate along the line.
        :arg normal_axis: the axis across the line.
        :returns: an array of shape ``(n, N)``, finite for every finite target
            (on the segment, the limit off its ends).
        """
        h = np.asarray(height, dtype=np.float64).ravel()
        eta = np.asarray(axial, dtype=np.float64).ravel()
        if n == 0 or h.size == 0:
            return np.empty((n, h.size))
        # |h| Q_b(z), which vanishes on the line, also at the segment's ends
        scaled = np.zeros((n, h.size), dtype=np.complex128)
        off = np.flatnonzero(h != 0.0)
        if off.size:
            z = eta[off] + 1j * np.abs(h[off])
            scaled[:, off] = np.abs(h[off]) * _legendre_q_complex(z, n)
        if not self.is_diagonal:
            return -4.0 * np.sign(h) * scaled.real
        out = 2.0 * _log_segment_moments(h, eta, n)
        out[0] += 2.0
        if self.component[0] == normal_axis:
            # 2 h^2 / r^2
            return out - 4.0 * scaled.imag
        # 2 d_l^2 / r^2 = 2 - 2 h^2 / r^2
        out[0] += 4.0
        return out + 4.0 * scaled.imag

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray],
        n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^2, T)`` by the 2D Euler identity.

        ``r k'(r) = 2 delta_jk``, whose integral over the square is the source
        at ``alpha = 0``.

        :arg edge_values: per edge, its :meth:`edge_moments`.
        """
        source = {0: 8.0} if self.is_diagonal else {}
        return _planar_euler_volume(np.asarray(xi, dtype=np.float64), faces,
                                    edge_values, n, 2.0, source)[0]

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """``(q, q, T)``: for ``j = k`` twice the integrals of the modes."""
        factor = 2.0 if self.is_diagonal else 0.0
        return factor * LogDistanceChannel().log_term(xi, change_of_basis)


# }}}
