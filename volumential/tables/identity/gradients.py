# SPDX-License-Identifier: MIT
r"""Target gradients of the 3D identity rows.

A gradient table of the 3D Laplace kernel, ``Laplace-Dx``, ``-Dy`` or
``-Dz``, holds ``d/d x_k`` of the potential rows: ``int_B l_i(y) d_k G(x -
y) dy`` with ``G = 1/(4 pi r)``; the biharmonic's, ``Biharmonic-Dx`` and so
on, have ``G = -r / (8 pi)``.  Since ``d/d x_k G(x - y) = -d/d y_k G(x - y)``,
one integration by parts moves the derivative onto the source mode:

.. math::

    \partial_k \int_B l_i\, G = \int_B (\partial_k l_i)\, G
        - \int_{u_k = 1} l_i\, G + \int_{u_k = -1} l_i\, G.

Each route of :mod:`volumential.tables.identity.routes` uses this in its own
basis:

* on identity (``V``) rows, in the Legendre basis, from the potential's
  volume moments and the two faces normal to ``k`` (see
  :meth:`~volumential.tables.identity.channels.InverseDistanceChannel.volume_moments`);
* on slab (``S``) rows, in the cardinal basis: ``l_a'`` has degree ``q - 2``,
  so ``l_a' = sum_c l_a'(x_c) l_c`` exactly and the first term is the
  cardinal differentiation matrix applied to the potential's row
  (:func:`gradient_from_value_rows`); the biharmonic's slab rows multiply
  instead (below);
* on tensor (``T``) rows, by Gauss quadrature of the derivative kernel.

The two faces normal to ``k`` enter with weight one, also where their plane
holds the target, so their face problems are solved there too, by the
recurrence where it is stable on its own (:func:`gradient_face_rule`).

A gradient row differentiates what the potential's recurrences compute, and
their rounding with it, and its two end faces carry their recurrence
rounding at weight one where the potential damps it by the face's height.
So a gradient admits the recurrences on a tighter threshold than its
potential: :data:`GRADIENT_THRESHOLD_DIVISOR` times smaller.

The biharmonic's derivative kernel is ``d_k r = -(u_k - xi_k) / r``, a linear
factor times the ``1/r`` kernel, whose face moments the builder has.  Its slab
rows take those: each slice's moments are multiplied by the offset, a number
where ``k`` is the Gauss axis and a three-term combination of neighbouring
degrees where it is not (:func:`offset_face_moments`).  Nothing is
differentiated.  Differentiating the slab rows of ``r`` instead lost up to
6.8e-12, 9.7e-12 and 1.6e-11 of the table scale at orders 13, 14 and 16.

This module holds the pieces that only the gradient needs; the route module
calls them.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.tables.identity.channels import HomogeneousChannel
from volumential.tables.identity.legendre import legendre_growth


__all__ = [
    "GRADIENT_THRESHOLD_DIVISOR",
    "cardinal_derivative_matrix",
    "cardinal_end_values",
    "gradient_face_rule",
    "gradient_from_value_rows",
    "gradient_threshold",
    "offset_channel_of",
    "offset_face_moments",
    "target_derivative_of",
    "tensor_gradient_kernel",
    "value_channel",
]


#: A gradient's route threshold is its potential's divided by this, and at
#: least one.  With the potential's own threshold the gradient rows lost up
#: to 1.5e-11 of the table scale against high-precision references at orders
#: 10 to 12, on identity rows near the threshold and on slab rows whose end
#: faces took the recurrence.  With a quarter of it every row measured at
#: orders 1 to 12 is within 2.8e-12 of the table scale (2.7e-12 at order 12,
#: at 2:1 targets next to a corner of the box).  These are measurements on
#: selected rows, not a bound over whole tables.  An eighth or a sixteenth
#: was measured at orders 13 to 20 too: it lowers the worst at orders 13 to
#: 17 and 19 but raises it at 18 and 20, so the quarter is kept at every
#: order.  The biharmonic's gradients use the same divisor.
GRADIENT_THRESHOLD_DIVISOR = 4.0


def gradient_threshold(threshold: float) -> float:
    """The route threshold of a gradient whose potential's is *threshold*."""
    return max(1.0, threshold / GRADIENT_THRESHOLD_DIVISOR)


def target_derivative_of(channel: HomogeneousChannel) -> int | None:
    """The target axis *channel* differentiates along, or ``None``."""
    return getattr(channel, "target_derivative", None)


def value_channel(channel: HomogeneousChannel) -> HomogeneousChannel:
    """The potential channel whose moments *channel*'s are computed from."""
    if target_derivative_of(channel) is None:
        return channel
    return cast("HomogeneousChannel",
                replace(cast("Any", channel), target_derivative=None))


def offset_channel_of(channel: HomogeneousChannel) -> HomogeneousChannel | None:
    """The channel ``k`` with *channel*'s kernel ``-(u_k - xi_k) k(r)``, if any."""
    return getattr(channel, "offset_channel", None)


def offset_face_moments(
    moments: np.ndarray, axis: int | None, value: np.ndarray, n: int
) -> np.ndarray:
    """Moments of ``-offset`` times a kernel from the kernel's own face moments.

    :arg moments: ``int P_b0(v0) P_b1(v1) k(r) dv``, of shape ``(m, m, N)``.
    :arg axis: the in-face axis the offset runs along, or ``None`` where it
        is constant on each face.
    :arg value: per face, the constant offset (*axis* ``None``) or the
        target's coordinate ``eta`` along *axis*, the offset being
        ``v_axis - eta``.
    :arg n: moments wanted per axis; needs ``m >= n``, and ``m > n`` along an
        axis.
    :returns: an array of shape ``(n, n, N)``.
    """
    if axis is None:
        return -value * moments[:n, :n]
    f = np.moveaxis(moments, axis, 0)[:, :n]
    b = np.arange(n, dtype=np.float64)[:, None, None]
    below = np.concatenate([np.zeros_like(f[:1]), f[:n - 1]])
    # v P_b = ((b + 1) P_{b+1} + b P_{b-1}) / (2 b + 1)
    out = value * f[:n] - ((b + 1.0) * f[1:n + 1] + b * below) / (2.0 * b + 1.0)
    return np.moveaxis(out, 0, axis)


def cardinal_derivative_matrix(nodes: np.ndarray) -> np.ndarray:
    """``D[a, c] = l_a'(x_c)`` for the cardinal functions ``l_a`` of *nodes*.

    The barycentric form (Berrut and Trefethen, SIAM Review 46, 2004):
    ``l_a'(x_c) = (w_a / w_c) / (x_c - x_a)`` for ``a != c``, and the
    diagonal from ``sum_a l_a' = 0``.

    :arg nodes: ``q`` distinct points.
    :returns: an array of shape ``(q, q)``; zero for ``q = 1``.
    """
    x = np.asarray(nodes, dtype=np.float64)
    q = x.size
    if q == 1:
        return np.zeros((1, 1))
    w = barycentric_lagrange_weights(x)
    diff = x[None, :] - x[:, None]  # [a, c] = x_c - x_a
    np.fill_diagonal(diff, 1.0)
    out = (w[:, None] / w[None, :]) / diff
    np.fill_diagonal(out, 0.0)
    np.fill_diagonal(out, -np.sum(out, axis=0))
    return out


def cardinal_end_values(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(l_a(1), l_a(-1))`` for the cardinal functions of *nodes*."""
    ends = evaluate_lagrange_basis_1d_all(np.asarray(nodes, dtype=np.float64),
                                          np.array([1.0, -1.0]))
    return ends[:, 0].copy(), ends[:, 1].copy()


def gradient_face_rule(
    admitted: np.ndarray,
    height: np.ndarray,
    eta0: np.ndarray,
    eta1: np.ndarray,
    n: int,
    threshold: float,
) -> np.ndarray:
    """Whether a face normal to the derivative axis takes the recurrence.

    Such a face enters the gradient with weight one, so its recurrence must be
    stable on its own: besides *admitted* (the rule of the route that uses
    it), its in-face growth ``prod_j max(1, |P_{n-1}(eta_j + i |h|)|)`` must be
    within *threshold*.  With the target in the face's plane (``h = 0``) the
    face has weight zero in the potential, so only that growth decides: it is
    one where the target lies in the closed face, and grows with the
    target's in-plane distance from it; beyond the threshold the face is
    semi-analytic.

    :arg admitted: per face, whether the route's own rule admits the
        recurrence (all true for the slab rule).
    :returns: a boolean array, ``True`` for the recurrence.
    """
    h = np.asarray(height, dtype=np.float64)
    e0 = np.asarray(eta0, dtype=np.float64)
    e1 = np.asarray(eta1, dtype=np.float64)
    ah = np.abs(h)
    growth = legendre_growth(e0 + 1j * ah, n) * legendre_growth(e1 + 1j * ah, n)
    return (admitted | (h == 0.0)) & (growth <= threshold)


def gradient_from_value_rows(
    rows: np.ndarray,
    axis: int,
    face_plus: np.ndarray,
    face_minus: np.ndarray,
    derivative: np.ndarray,
    end_values: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Gradient rows from potential rows by the cardinal integration by parts.

    ``G_i = sum_c D[i_k, c] V_{i; i_k -> c} - l_{i_k}(1) Phi^+_{i \\ k}
    + l_{i_k}(-1) Phi^-_{i \\ k}``, exact because ``l_a'`` lies in the span of
    the cardinal functions.

    :arg rows: potential rows ``V`` of shape ``(q, q, q, T)``, cardinal.
    :arg axis: the derivative axis ``k``.
    :arg face_plus: the cardinal face moments ``(q, q, T)`` of the face
        ``u_k = +1``, along its in-face axes in increasing order, scaled as
        the rows are.
    :arg face_minus: the same for the face ``u_k = -1``.
    :arg derivative: :func:`cardinal_derivative_matrix` of the nodes.
    :arg end_values: :func:`cardinal_end_values` of the nodes.
    :returns: gradient rows of shape ``(q, q, q, T)``.
    """
    q = rows.shape[0]
    out = np.moveaxis(np.tensordot(derivative, rows, axes=([1], [axis])), 0, axis)
    shape = [1, 1, 1, 1]
    shape[axis] = q
    plus, minus = end_values
    return (out - plus.reshape(shape) * np.expand_dims(face_plus, axis)
            + minus.reshape(shape) * np.expand_dims(face_minus, axis))


def tensor_gradient_kernel(
    channel: HomogeneousChannel, r2: np.ndarray, offset: np.ndarray
) -> np.ndarray:
    """The derivative kernel of a gradient channel at Gauss nodes.

    :arg r2: squared distances from the target.
    :arg offset: source minus target along the derivative axis.
    :raises TypeError: for a channel without a target derivative.
    """
    if target_derivative_of(channel) is None:
        raise TypeError("the channel has no target derivative")
    return cast("Any", channel).gradient_kernel(r2, offset)
