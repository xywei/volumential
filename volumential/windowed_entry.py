"""Separable quadrature for individual normalized windowed RKE channel entries."""

from __future__ import annotations

from itertools import pairwise
from math import prod, sqrt

import numpy as np
from numpy.polynomial import Polynomial

from volumential.rke_table_assembly import _require_dim_q_order, _require_integer


def _gaussian_cardinals(nodes, target, v, bounds):
    """Integrate the cardinal basis against exp(-((y-target)/(2v))²)/v."""
    from scipy.special import erf, erfc

    left, right = bounds - target
    a, b = left / (2 * v), right / (2 * v)
    if left >= 0:
        mass = erfc(a) - erfc(b)
    elif right <= 0:
        mass = erfc(-b) - erfc(-a)
    else:
        mass = erf(b) - erf(a)
    moments = [sqrt(np.pi) * mass]
    el, er = np.exp(-a * a), np.exp(-b * b)
    for j in range(1, len(nodes)):
        boundary = left ** (j - 1) * el - right ** (j - 1) * er
        moment = 2 * v * boundary
        if j > 1:
            moment += 2 * v * v * (j - 1) * moments[j - 2]
        moments.append(moment)

    cards = []
    for i, node in enumerate(nodes):
        others = np.delete(nodes, i)
        polynomial = (
            Polynomial.fromroots(others - target)
            if others.size
            else Polynomial([1.0])
        )
        cards.append(polynomial.coef @ moments / prod(node - others))
    return np.asarray(cards)


def separable_windowed_channel_entries(
    target,
    *,
    dim,
    q_order,
    source_box_extent,
    window_theta,
    p_star,
    source_bounds=None,
    quadrature_order=16,
):
    """Return one target's normalized channel entries and the heat-node count.

    The first axis enumerates channels chi_m / t_w**m, the remaining axes
    enumerate tensor Gauss cardinal modes in source-coordinate order.
    Coordinates are physical and the interpolation box is [0, extent]**dim.
    Each optional (lower, upper) pair restricts the integral along one axis;
    the cardinal functions still belong to the original interpolation box.

    This entry-level experiment supports q <= 6 and narrow windows
    (theta >= 4) in the source box and all touching boxes of a 2:1 tree.
    These targets lie within [-2*extent, 3*extent] in every coordinate. Increase the
    quadrature order to check numerical convergence on a particular geometry.
    """
    dim, q = _require_dim_q_order(dim, q_order)
    p = _require_integer("p_star", p_star, minimum=1)
    order = _require_integer("quadrature_order", quadrature_order, minimum=1)
    h, theta = float(source_box_extent), float(window_theta)
    if not (np.isfinite(h) and h > 0 and np.isfinite(theta) and theta >= 4):
        raise ValueError("require a finite positive extent and window_theta >= 4")
    x = np.asarray(target, dtype=float) / h
    if x.shape != (dim,) or not np.all((x >= -2) & (x <= 3)) or q > 6:
        raise ValueError("require q <= 6 and a target in the immediate neighborhood")
    bounds = (
        np.tile([0.0, 1.0], (dim, 1))
        if source_bounds is None
        else np.asarray(source_bounds, dtype=float) / h
    )
    if bounds.shape != (dim, 2) or not np.all(
        (bounds[:, 0] >= 0) & (bounds[:, 0] < bounds[:, 1]) & (bounds[:, 1] <= 1)
    ):
        raise ValueError(
            "source_bounds must specify a positive subinterval on every axis"
        )

    # Integrate in s = sqrt(u/t_w). The erf factors change on scales
    # proportional to the distance to a face, including interior cut faces.
    breaks = {0.0, 1.0}
    for distance in np.abs(bounds - x[:, None]).ravel():
        scale = distance * theta / 2
        for multiplier in (0.25, 1.0, 4.0):
            point = multiplier * scale
            if 0 < point < 1:
                breaks.add(float(point))
    # Bound the ratio of adjacent positive endpoints. A tiny face distance
    # otherwise leaves one final panel spanning the full transition tail.
    scales = sorted(breaks)
    for start, stop in pairwise(scales[1:]):
        next_scale = start * 4
        while next_scale < stop:
            breaks.add(next_scale)
            next_scale *= 4
    gl, weights = np.polynomial.legendre.leggauss(order)
    nodes = (1 + np.polynomial.legendre.leggauss(q)[0]) / 2
    cuts = np.asarray(sorted(breaks))
    half = np.diff(cuts)[:, None] / 2
    s = (cuts[:-1, None] + half * (1 + gl)).ravel()
    weights = (half * weights).ravel()
    channels = s ** (2 * np.arange(p)[:, None] + 1) * weights
    factors = [
        _gaussian_cardinals(nodes, coord, s / theta, interval)
        for coord, interval in zip(x, bounds, strict=True)
    ]
    if dim == 2:
        result = np.einsum("ms,is,js->mij", channels, *factors)
    else:
        result = np.einsum("ms,is,js,ks->mijk", channels, *factors)
    factor = (h / theta) ** 2 * (1 if dim == 2 else 1 / sqrt(np.pi))
    return factor * result, order * (len(cuts) - 1)
