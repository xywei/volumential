# SPDX-License-Identifier: MIT
r"""The logarithmic channel of the identity table builder, in 2D.

The 2D Laplace kernel ``-(1/(2 pi)) log r`` is homogeneous of degree zero up to
a constant: ``log(lam r) = log r + log lam``.  The identity builder computes,
in the tensor Legendre basis of the reference square ``B = [-1, 1]^2`` and for
a target ``xi``,

* **edge moments** ``g_b = int_{-1}^{1} P_b(v) log sqrt(h^2 + (v - eta)^2) dv``
  along a segment at height ``h`` from the target, which have a closed form;
* **volume moments** ``L_alpha = int_B P_{alpha_0} P_{alpha_1} log |u - xi|
  du``, from the edge moments by the Euler identity;
* their **target derivatives** ``D_k L_alpha = d L_alpha / d xi_k``, from the
  same quantities by one integration by parts.

The divergence theorem applied to ``(u - xi) P_alpha(u) log |u - xi|`` gives
the Legendre form of the Euler identity in 2D:

.. math::

    (2 + |\alpha|) L_\alpha
    = \mathrm{Bd}_\alpha - 4 \delta_{\alpha, 0}
      - \sum_k \bigl(S^{(k)}_{\alpha - e_k} - \xi_k S^{(k)}_\alpha\bigr),

with ``S^(k)_alpha`` the moment of ``P'_{alpha_k}`` in axis ``k`` (a running
sum of lower moments) and ``Bd_alpha`` the edge moments weighted by the edge
heights.  The rank-one term ``4 delta_{alpha, 0}`` (the integral of ``P_0``
over the square) is what the logarithm adds to the identity of a homogeneous
kernel; it is the same rank-one term by which a 2D Laplace table at one box
size differs from the rescaled table of another (the mode integrals times the
logarithm of the size ratio).  Moving ``d/d xi_k = -d/d u_k`` onto the
polynomial gives

.. math::

    D_k L_\alpha = S^{(k)}_\alpha - g^{(k,+)}_{\alpha \setminus k}
        + (-1)^{\alpha_k} g^{(k,-)}_{\alpha \setminus k},

``g^(k, +-)`` the moments of the edges ``u_k = +-1`` in the other axis.

The closed form of the edge moments is Neumann's integral (DLMF 14.12):
with ``z = eta + i |h|`` and ``Q_b`` the Legendre function of the second kind,
``int P_b(v) / (z - v) dv = 2 Q_b(z)``, so that ``int P_b(v) log(z - v) dv``
integrates by parts to ``2 (Q_{b+1}(z) - Q_{b-1}(z)) / (2 b + 1)`` for
``b >= 1`` and ``2 Q_1(z) + log(z + 1) + log(z - 1)`` for ``b = 0``; the edge
moment is the real part.  The target derivatives of the edge moments follow
from the same integral: ``2 Re Q_b(z)`` along the line and ``2 sign(h)
Im Q_b(z)`` across it (``h`` the line's coordinate minus the target's).
``Q_b`` is the minimal solution of the Legendre
recurrence, computed backward by Miller's algorithm normalised by ``Q_0``
(Gautschi, SIAM Review 9, 1967), or forward near the segment, where the
recurrence barely grows.  Targets on the segment's line are covered: on the
segment the real parts are the Ferrers functions of the second kind (the same
recurrence, forward), and at an end-point ``int P_b(v) log |v - 1| dv`` is
``-2 / (b (b + 1))`` for ``b >= 1`` and ``2 ln 2 - 2`` for ``b = 0``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, runtime_checkable

import numpy as np

from volumential.tables.identity.channels import (
    _MILLER_HALF_LOG,
    _Q_FORWARD_GROWTH_LIMIT,
)
from volumential.tables.identity.legendre import bernstein_rho
from volumential.tables.identity.region import PlanarFace


__all__ = ["LogDistanceChannel", "PlanarChannel"]

#: Beyond this ``|z|``, ``Q_0(z)`` is taken as ``atanh(1 / z)``, which has no
#: cancellation there; closer in, as a difference of two logarithms, which
#: also gives the right limit on the segment.
_Q0_FAR = 2.0

#: Offsets whose larger component lies in ``[_KERNEL_PLAIN_MIN,
#: _KERNEL_PLAIN_MAX]`` have ``r^2`` a normal double, so
#: :meth:`LogDistanceChannel.kernel` forms it; outside, the kernel scales the
#: offset by that component first, so that neither ``r^2`` nor ``r`` overflows
#: or underflows.
_KERNEL_PLAIN_MIN = 1e-150
_KERNEL_PLAIN_MAX = 1e150


@runtime_checkable
class PlanarChannel(Protocol):
    """A 2D kernel and the Legendre moments of it on the reference square.

    A kernel whose line moments depend on the line's orientation, as those of
    :class:`~volumential.tables.identity.second_derivatives.PowerLogHessianChannel`
    do, has ``edge_moments(height, axial, n, normal_axis)`` in place of the two
    segment methods, and names the potential whose route threshold it takes as
    its ``threshold_channel``.
    """

    @property
    def dim(self) -> int:
        """Spatial dimension the channel lives in (2)."""
        ...

    @property
    def degree(self) -> int:
        """Homogeneity degree of the output in the distance (up to a log term)."""
        ...

    @property
    def scale(self) -> float:
        """Constant the moments are multiplied by to give the physical kernel."""
        ...

    @property
    def has_log_term(self) -> bool:
        """Whether a change of length adds a term, :meth:`log_term` times a log."""
        ...

    @property
    def target_derivative(self) -> int | None:
        """The target axis the output is differentiated along, or ``None``."""
        ...

    @property
    def center_potential(self) -> float:
        """Scaled output of the unit-density reference square at its centre."""
        ...

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """Unscaled kernel values at source-minus-target offsets ``(d0, d1)``."""
        ...

    def segment_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int
    ) -> np.ndarray:
        """Moments of the kernel along the segment ``[-1, 1]`` of a line."""
        ...

    def segment_gradient_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, along: bool
    ) -> np.ndarray:
        """Target derivatives of :meth:`segment_moments`, along or across."""
        ...

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray],
        n: int,
    ) -> np.ndarray:
        """Legendre moments of the output, shape ``(n^2, T)``, from the edges."""
        ...

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """What ``scale * log(lam)`` multiplies when lengths grow by ``lam``.

        The cardinal moments, shape ``(q, q, T)`` for targets *xi* of shape
        ``(T, 2)`` in the reference frame, of the function the logarithm of a
        change of length adds to the kernel; used where :attr:`has_log_term`.
        """
        ...


# {{{ index sets of the volume recurrence


@lru_cache(maxsize=64)
def _square_levels(n: int) -> tuple[dict[str, np.ndarray], ...]:
    """Index sets of the 2D volume recurrence, flat index ``a0 n + a1``.

    Index ``n * n`` is a padding slot that always holds zero.
    """
    pad = n * n
    alphas = np.array(list(np.ndindex(n, n)), dtype=np.int64).reshape(-1, 2)
    totals = alphas.sum(axis=1)
    strides = (n, 1)
    levels = []
    for total in range(2 * n - 1):
        al = alphas[totals == total]
        idx = al[:, 0] * n + al[:, 1]
        lev: dict[str, np.ndarray] = {"idx": idx}
        for k in range(2):
            lev[f"m{k}"] = np.where(al[:, k] >= 1, idx - strides[k], pad)
            lev[f"mm{k}"] = np.where(al[:, k] >= 2, idx - 2 * strides[k], pad)
            lev[f"c{k}"] = (2 * al[:, k] - 1).astype(np.float64)[:, None]
            lev[f"s{k}"] = np.where(al[:, k] % 2 == 0, 1.0, -1.0)[:, None]
            lev[f"k{k}"] = np.flatnonzero(al[:, k] >= 1)
            lev[f"f{k}"] = al[:, 1 - k]
        levels.append(lev)
    return tuple(levels)


# }}}


@dataclass(frozen=True)
class LogDistanceChannel:
    """The 2D Laplace kernel ``-(1/(2 pi)) log r``, or its target gradient.

    :attr target_derivative: ``None`` for the potential; ``0`` or ``1`` for
        its derivative with respect to that target coordinate (the kernels
        ``Laplace-Dx`` and ``Laplace-Dy``).

    The moments of a derivative channel are computed from those of the
    potential (the edge and volume moments of ``log r``), so every channel
    shares :meth:`segment_moments`.
    """

    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Reject a derivative axis other than 0 and 1."""
        axis = self.target_derivative
        if axis is not None and (isinstance(axis, bool) or axis not in (0, 1)):
            raise ValueError(
                f"target_derivative must be None, 0 or 1, got {axis!r}")

    @property
    def dim(self) -> int:
        """Spatial dimension (2)."""
        return 2

    @property
    def degree(self) -> int:
        """0 for the potential (up to its log term), ``-1`` for a derivative."""
        return 0 if self.target_derivative is None else -1

    @property
    def scale(self) -> float:
        """``-1 / (2 pi)``, the 2D Laplace normalization."""
        return -1.0 / (2.0 * math.pi)

    @property
    def has_log_term(self) -> bool:
        """Whether the output has a log term, as the potential has.

        ``log(lam r) = log r + log lam``; a gradient has no such term.
        """
        return self.target_derivative is None

    @property
    def center_potential(self) -> float:
        """The output of the unit-density square ``[-1, 1]^2`` at its centre.

        For the potential, ``-(1/(2 pi)) int log |u| du = -(1/(2 pi)) 2 (ln 2 -
        3 + pi / 2)``, the classical closed form of a square at its centre;
        a gradient vanishes there by symmetry.
        """
        if self.target_derivative is not None:
            return 0.0
        return self.scale * 2.0 * (math.log(2.0) - 3.0 + 0.5 * math.pi)

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``log r`` or ``d log r / d xi_k`` at offsets ``d = u - xi``.

        Finite wherever the result is representable: an offset whose larger
        component ``m`` lies outside ``[1e-150, 1e150]``, where ``r^2`` would
        overflow or lose digits to underflow, is evaluated from the offset
        scaled by ``1 / m``, of length ``t = hypot(d0 / m, d1 / m)`` in ``[1,
        sqrt(2)]``: ``log r = log m + log t`` and ``d / r^2 = ((d / m) / t /
        t) / m``, so neither ``r^2`` nor ``r`` is formed.  Every other offset
        takes the plain formula, bit for bit.
        """
        d0 = np.asarray(d0, dtype=np.float64)
        d1 = np.asarray(d1, dtype=np.float64)
        d = None if self.target_derivative is None else (
            d0 if self.target_derivative == 0 else d1)
        big = np.maximum(np.abs(d0), np.abs(d1))
        rescale = np.isfinite(big) & (
            (big > _KERNEL_PLAIN_MAX) | ((big < _KERNEL_PLAIN_MIN) & (big > 0.0)))
        with np.errstate(over="ignore", under="ignore"):
            r2 = np.asarray(d0 * d0 + d1 * d1)
        if rescale.any():
            # a placeholder where the plain formula is replaced below
            r2[rescale] = 1.0
        out = 0.5 * np.log(r2) if d is None else -d / r2
        if not rescale.any():
            return out
        out = np.array(out, dtype=np.float64)
        b0, b1 = np.broadcast_arrays(d0, d1)
        m = big[rescale]
        t = np.hypot(b0[rescale] / m, b1[rescale] / m)
        if d is None:
            out[rescale] = np.log(m) + np.log(t)
        else:
            s = np.broadcast_to(d, rescale.shape)[rescale] / m
            out[rescale] = ((-s / t) / t) / m
        return out

    def segment_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int
    ) -> np.ndarray:
        """Closed-form moments ``g_b`` of ``log r`` along ``[-1, 1]``, ``b < n``.

        :arg height: each target's distance from the segment's line (signed
            or not; only ``|h|`` enters).
        :arg axial: each target's coordinate along the line.
        :returns: an array of shape ``(n, N)``.  Finite for every finite
            target, including targets on the segment and at its ends.
        """
        return _log_segment_moments(height, axial, n)

    def segment_gradient_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, along: bool
    ) -> np.ndarray:
        """Target derivatives of :meth:`segment_moments`, in closed form.

        :arg height: the line's coordinate minus each target's, across it.
        :arg axial: each target's coordinate along the line.
        :arg along: differentiate in the target's coordinate along the line
            (``2 Re Q_b(z)``) or across it (``2 sign(h) Im Q_b(z)``).
        :returns: an array of shape ``(n, N)``.  Not finite for a target at
            an end-point of the segment, where the derivative of ``log r`` is
            not integrable; finite everywhere else (on the segment the
            derivative along it is the principal value and the one across it
            is taken as 0, the mean of its two one-sided limits).
        """
        return _log_segment_moments(height, axial, n,
                                    derivative="along" if along else "across")

    def volume_moments(
        self,
        xi: np.ndarray,
        faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray],
        n: int,
    ) -> np.ndarray:
        """Volume moments of the output by the 2D Euler identity.

        :arg xi: targets of shape ``(T, 2)`` in the reference frame.
        :arg faces: the four edges of the square, as
            :meth:`~volumential.tables.identity.region.AxisAlignedBox.faces`
            lists them.
        :arg edge_values: per edge, its moments :meth:`segment_moments` of
            shape ``(n, T)`` along the edge.  An edge whose line holds the
            target has weight zero in the identity, but a gradient still
            needs its moments.
        :returns: ``L`` (or ``D_k L``) of shape ``(n^2, T)``, flat index
            ``a0 n + a1``.
        """
        x = np.asarray(xi, dtype=np.float64)
        # the integral of P_0 over the square, 4: the logarithm's term
        big_l, s, raw = _planar_euler_volume(x, faces, edge_values, n, 2.0,
                                             {0: 4.0})
        if self.target_derivative is None:
            return big_l
        return _planar_gradient(s, raw, self.target_derivative, n)

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """The mode integrals over ``[-1, 1]^2``, the same for every target.

        ``log(lam r) = log r + log lam``: a change of length adds the integral
        of each mode times ``log lam``.  ``int l_j = 2 c[j, 0]`` for ``l_j =
        sum_k c[j, k] P_k``.

        :returns: an array of shape ``(q, q, T)``, a broadcast view.
        """
        w = 2.0 * np.asarray(change_of_basis)[:, 0]
        n_t = np.asarray(xi).shape[0]
        return np.broadcast_to(np.multiply.outer(w, w)[:, :, None],
                               (w.size, w.size, n_t))


# {{{ the volume recurrence


def _planar_euler_volume(
    x: np.ndarray,
    faces: Sequence[PlanarFace],
    edge_values: Sequence[np.ndarray],
    n: int,
    base: float,
    source: Mapping[int, float | np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray], list[list[np.ndarray | None]]]:
    """The volume recurrence of the 2D Euler identity, ``(base + |alpha|) L``.

    Body of :meth:`LogDistanceChannel.volume_moments`, shared with the
    ``r^2 log r`` channel of :mod:`volumential.tables.identity.polyharmonic`.
    *base* is ``2 + deg``; *source* maps a total degree ``|alpha|`` to the
    term subtracted at that degree (the moments of ``P_alpha`` times
    ``r k'(r) - deg k(r)``, a scalar or an array of the level's entries), and
    is empty at every other degree.

    :returns: ``(L, S, raw)``: the moments of shape ``(n^2, T)``, the running
        sums of the derivative moments per axis (shape ``(n^2 + 1, T)``, the
        last row the zero padding slot), and the edge values per axis and
        side.
    """
    n_t = x.shape[0]
    pad = n * n
    big_l = np.zeros((pad + 1, n_t))
    s = [np.zeros((pad + 1, n_t)) for _ in range(2)]
    weighted: list[list[np.ndarray | None]] = [[None, None] for _ in range(2)]
    raw: list[list[np.ndarray | None]] = [[None, None] for _ in range(2)]
    for face, vals in zip(faces, edge_values, strict=True):
        k = face.normal_axis
        slot = 0 if face.side > 0 else 1
        raw[k][slot] = vals
        # (1 - side xi_k): the outward flux weight of the edge, exactly 0
        # where the edge's line holds the target
        weighted[k][slot] = (1.0 - face.side * x[:, k]) * vals
    for total, lev in enumerate(_square_levels(n)):
        idx = lev["idx"]
        for k in range(2):
            kk = lev[f"k{k}"]
            if kk.size:
                s[k][idx[kk]] = (s[k][lev[f"mm{k}"][kk]]
                                 + lev[f"c{k}"][kk] * big_l[lev[f"m{k}"][kk]])
        acc = np.zeros((idx.size, n_t))
        for k in range(2):
            plus, minus = weighted[k]
            if plus is not None:
                acc += plus[lev[f"f{k}"]]
            if minus is not None:
                acc += lev[f"s{k}"] * minus[lev[f"f{k}"]]
            acc -= s[k][lev[f"m{k}"]] - x[:, k] * s[k][idx]
        if total in source:
            acc -= source[total]
        big_l[idx] = acc / (base + total)
    return big_l[:pad], s, raw


def _planar_gradient(
    s: list[np.ndarray], raw: list[list[np.ndarray | None]], k: int, n: int
) -> np.ndarray:
    """``D_k L`` from what :func:`_planar_euler_volume` returns, ``(n^2, T)``.

    ``D_k L_alpha = S^(k)_alpha - g^(k,+) + (-1)^alpha_k g^(k,-)``, for the
    moments of any kernel of the distance (see the module).
    """
    plus, minus = raw[k]
    if plus is None or minus is None:
        raise ValueError("a gradient needs both edges normal to its axis")
    alphas = np.array(list(np.ndindex(n, n)), dtype=np.int64).reshape(-1, 2)
    other = alphas[:, 1 - k]
    sign = np.where(alphas[:, k] % 2 == 0, 1.0, -1.0)[:, None]
    return s[k][:n * n] - plus[other] + sign * minus[other]


# }}}


# {{{ the closed form of the edges


def _log_segment_moments(
    height: np.ndarray,
    axial: np.ndarray,
    n: int,
    derivative: str | None = None,
) -> np.ndarray:
    """Body of :meth:`LogDistanceChannel.segment_moments` and its gradient.

    :arg derivative: ``None`` for the moments of ``log r``, ``"along"`` or
        ``"across"`` for their target derivatives.
    """
    signed = np.asarray(height, dtype=np.float64).ravel()
    h = np.abs(signed)
    eta = np.asarray(axial, dtype=np.float64).ravel()
    n_seg = h.size
    out = np.empty((n, n_seg))
    if n == 0 or n_seg == 0:
        return out
    # a target at an end-point of the segment: Q_0 is infinite there
    end = (h == 0.0) & (np.abs(eta) == 1.0)
    live = np.flatnonzero(~end)
    if derivative is not None:
        if live.size:
            q = _legendre_q_complex(eta[live] + 1j * h[live], n)
            if derivative == "along":
                out[:, live] = 2.0 * np.real(q)
            else:
                out[:, live] = 2.0 * np.sign(signed[live]) * np.imag(q)
        out[:, np.flatnonzero(end)] = np.nan
        return out
    if live.size:
        z = eta[live] + 1j * h[live]
        q = _legendre_q_complex(z, n + 1)
        out[0, live] = (2.0 * q[1].real + np.log(np.abs(z + 1.0))
                        + np.log(np.abs(z - 1.0)))
        for b in range(1, n):
            out[b, live] = (2.0 / (2 * b + 1)) * (q[b + 1].real - q[b - 1].real)
    ends = np.flatnonzero(end)
    if ends.size:
        # int P_b(v) log |v - 1| dv; the end -1 is its mirror image
        base = np.empty(n)
        base[0] = 2.0 * math.log(2.0) - 2.0
        degrees = np.arange(1, n, dtype=np.float64)
        base[1:] = -2.0 / (degrees * (degrees + 1.0))
        parity = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        for i in ends:
            out[:, i] = base if eta[i] > 0 else parity * base
    return out


def _legendre_q_complex(z: np.ndarray, n: int) -> np.ndarray:
    """``Q_b(z)`` for ``b < n`` at complex ``z`` with ``Im z >= 0``.

    On the segment (``z`` real in ``(-1, 1)``) this is the limit from above,
    whose real part is the Ferrers function.  Backward (Miller's algorithm in
    ratio form, normalised by ``Q_0``) where the recurrence grows; forward
    where ``rho(z)^(2 n)`` stays below the growth limit of the 3D channel.

    :returns: a complex array of shape ``(n, N)``.
    """
    size = z.size
    out = np.empty((n, size), dtype=np.complex128)
    far = np.abs(z) > _Q0_FAR
    q0 = np.empty(size, dtype=np.complex128)
    q0[far] = np.arctanh(1.0 / z[far])
    near = ~far
    q0[near] = 0.5 * (np.log(z[near] + 1.0) - np.log(z[near] - 1.0))
    out[0] = q0
    if n == 1:
        return out
    log_rho = np.log(bernstein_rho(z))
    forward = 2.0 * n * log_rho <= math.log(_Q_FORWARD_GROWTH_LIMIT)
    fwd = np.flatnonzero(forward)
    if fwd.size:
        zf = z[fwd]
        prev = q0[fwd]
        cur = zf * prev - 1.0
        out[1, fwd] = cur
        for b in range(1, n - 1):
            prev, cur = cur, ((2 * b + 1) * zf * cur - b * prev) / (b + 1)
            out[b + 1, fwd] = cur
    bwd = np.flatnonzero(~forward)
    if bwd.size:
        zb = z[bwd]
        start = (n - 1) + np.ceil(_MILLER_HALF_LOG / log_rho[bwd]).astype(np.int64)
        start = np.maximum(start, n)
        ratio = np.zeros(bwd.size, dtype=np.complex128)
        ratios = np.empty((n, bwd.size), dtype=np.complex128)
        for b in range(int(start.max()), 0, -1):
            new = b / ((2 * b + 1) * zb - (b + 1) * ratio)
            ratio = np.where(b <= start, new, 0.0)
            if b < n:
                ratios[b] = ratio
        cur = q0[bwd]
        for b in range(1, n):
            cur = cur * ratios[b]
            out[b, bwd] = cur
    return out


# }}}
