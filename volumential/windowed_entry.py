# SPDX-License-Identifier: MIT
"""Separable quadrature for normalized windowed RKE channel entries.

Computes exact 1D Gaussian-weighted Lagrange cardinal integrals for arbitrary
quadrature order ``q >= 1`` and window parameter ``window_theta > 0``, plus
batched 1D-coordinate-deduplicated assembly over the full List 1 gallery.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from math import prod, sqrt

import numpy as np
from numpy.polynomial import Polynomial

from volumential.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.rke_table_assembly import _require_dim_q_order, _require_integer


@lru_cache(maxsize=32)
def _unit_gauss_nodes_and_bary_weights(q: int):
    nodes = 0.5 * (1.0 + np.polynomial.legendre.leggauss(q)[0])
    weights = barycentric_lagrange_weights(nodes) if q > 1 else np.ones(1)
    return nodes, weights


@lru_cache(maxsize=32)
def _gl_rule(order: int):
    return np.polynomial.legendre.leggauss(order)


def _gaussian_cardinals_recurrence(nodes, target, v, bounds):
    """Closed-form ``erfc`` moment recurrence (fast & machine-accurate for q <= 6)."""
    from scipy.special import erf, erfc

    left, right = bounds[0] - target, bounds[1] - target
    a, b = left / (2.0 * v), right / (2.0 * v)
    if left >= 0.0:
        mass = erfc(a) - erfc(b)
    elif right <= 0.0:
        mass = erfc(-b) - erfc(-a)
    else:
        mass = erf(b) - erf(a)

    q = len(nodes)
    moments = np.empty((q, v.size), dtype=np.float64)
    moments[0] = sqrt(np.pi) * mass
    if q > 1:
        el, er = np.exp(-a * a), np.exp(-b * b)
        for j in range(1, q):
            boundary = (left ** (j - 1)) * el - (right ** (j - 1)) * er
            m = 2.0 * v * boundary
            if j > 1:
                m = m + (2.0 * (j - 1)) * (v * v) * moments[j - 2]
            moments[j] = m

    # Monomial basis matrix M[i, j] for L_i(target + t) = sum_j M[i, j] t^j
    monomial = np.empty((q, q), dtype=np.float64)
    for i in range(q):
        others = np.delete(nodes, i)
        poly = (
            Polynomial.fromroots(others - target)
            if others.size
            else Polynomial([1.0])
        )
        monomial[i] = poly.coef / prod(nodes[i] - others)
    return monomial @ moments


def _gaussian_cardinals_quadrature(nodes, bary_w, target, v, bounds):
    """Unconditionally stable clipped 1D Gauss-Legendre integration for any q >= 1.

    Integrates ``L_i(y) * exp(-((y - target) / (2v))**2) / v`` over
    ``[bounds[0], bounds[1]]`` in target-relative coordinates
    ``delta = y - target`` clipped to ``[-13v, +13v]`` (outside which the
    Gaussian is < 5e-19), splitting at ``delta = 0`` if *target* lies inside
    the interval. Working in relative coordinates preserves full precision even
    when ``v << |target|`` (e.g. ``window_theta = 1e20``).
    """
    q = len(nodes)
    lo_b, hi_b = float(bounds[0]), float(bounds[1])
    cut = 13.0 * v
    d_lo = np.maximum(lo_b - target, -cut)
    d_hi = np.minimum(hi_b - target, cut)
    active = d_hi > d_lo
    out = np.zeros((q, v.size), dtype=np.float64)
    if not np.any(active):
        return out

    # Use enough 1D Gauss points to resolve both degree-(q-1) polynomial and
    # Gaussian width 2v over half-width <= 13v (sigma_span <= 6.5 -> 28 pts exact).
    n_gl = max(28, q + 22)
    gl_x, gl_w = _gl_rule(n_gl)

    def _integrate_panel(p_dlo, p_dhi, v_sub):
        half = 0.5 * (p_dhi - p_dlo)
        mid = 0.5 * (p_dhi + p_dlo)
        # delta = y - target, shape: (n_sub, n_gl)
        delta = mid[:, None] + half[:, None] * gl_x[None, :]
        z = delta / (2.0 * v_sub[:, None])
        gauss_w = (np.exp(-z * z) / v_sub[:, None]) * (half[:, None] * gl_w[None, :])
        # Only shift back to source coordinates when evaluating the smooth basis
        y = target + delta
        basis = evaluate_lagrange_basis_1d_all(nodes, y, weights=bary_w)
        return np.einsum("qsg,sg->qs", basis, gauss_w)

    idx = np.flatnonzero(active)
    lo_a, hi_a, v_a = d_lo[idx], d_hi[idx], v[idx]
    if lo_b < target < hi_b:
        # Split at delta = 0 for maximum resolution on both sides
        left_mask = lo_a < 0.0
        right_mask = hi_a > 0.0
        if np.any(left_mask):
            li = idx[left_mask]
            out[:, li] += _integrate_panel(
                lo_a[left_mask], np.minimum(hi_a[left_mask], 0.0), v_a[left_mask]
            )
        if np.any(right_mask):
            ri = idx[right_mask]
            out[:, ri] += _integrate_panel(
                np.maximum(lo_a[right_mask], 0.0), hi_a[right_mask], v_a[right_mask]
            )
    else:
        out[:, idx] = _integrate_panel(lo_a, hi_a, v_a)
    return out


def _gaussian_cardinals(nodes, target, v, bounds, bary_w=None):
    """Integrate the 1D Lagrange cardinal basis against ``exp(-((y-target)/(2v))^2)/v``."""
    v = np.asarray(v, dtype=np.float64)
    if len(nodes) <= 6 and float(np.max(v)) <= 0.3:
        return _gaussian_cardinals_recurrence(nodes, float(target), v, bounds)
    if bary_w is None:
        bary_w = barycentric_lagrange_weights(nodes) if len(nodes) > 1 else np.ones(1)
    return _gaussian_cardinals_quadrature(nodes, bary_w, float(target), v, bounds)


def _heat_s_grid(distances, theta, order):
    """Build composite Gauss-Legendre quadrature nodes and weights on s in [0, 1]."""
    breaks = {0.0, 1.0}
    for dist in np.asarray(distances, dtype=np.float64).ravel():
        scale = abs(float(dist)) * theta * 0.5
        for mult in (0.25, 1.0, 4.0):
            pt = mult * scale
            if 0.0 < pt < 1.0:
                breaks.add(pt)
    scales = sorted(breaks)
    for start, stop in pairwise(scales[1:]):
        nxt = start * 4.0
        while nxt < stop:
            breaks.add(nxt)
            nxt *= 4.0
    gl, gw = _gl_rule(order)
    cuts = np.asarray(sorted(breaks), dtype=np.float64)
    half = 0.5 * np.diff(cuts)[:, None]
    s = (cuts[:-1, None] + half * (1.0 + gl)).ravel()
    w = (half * gw).ravel()
    return s, w, order * (len(cuts) - 1)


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

    Works for arbitrary ``q_order >= 1`` and ``window_theta > 0``.
    """
    dim, q = _require_dim_q_order(dim, q_order)
    p = _require_integer("p_star", p_star, minimum=1)
    order = _require_integer("quadrature_order", quadrature_order, minimum=1)
    h, theta = float(source_box_extent), float(window_theta)
    if not (np.isfinite(h) and h > 0.0 and np.isfinite(theta) and theta > 0.0):
        raise ValueError("require finite positive source_box_extent and window_theta")
    ratio = h / theta
    if not np.isfinite(ratio) or ratio > 1.0e150:
        raise ValueError(
            "source_box_extent / window_theta is too large to represent window scale t_w"
        )
    x = np.asarray(target, dtype=float) / h
    if x.shape != (dim,) or not np.all(np.isfinite(x)):
        raise ValueError(f"target must be a finite length-{dim} coordinate")
    bounds = (
        np.tile([0.0, 1.0], (dim, 1))
        if source_bounds is None
        else np.asarray(source_bounds, dtype=float) / h
    )
    if bounds.shape != (dim, 2) or not np.all(
        (bounds[:, 0] >= 0.0) & (bounds[:, 0] < bounds[:, 1]) & (bounds[:, 1] <= 1.0)
    ):
        raise ValueError(
            "source_bounds must specify a positive subinterval on every axis"
        )

    s, weights, n_heat = _heat_s_grid(bounds - x[:, None], theta, order)
    nodes, bary_w = _unit_gauss_nodes_and_bary_weights(q)
    channels = s ** (2 * np.arange(p)[:, None] + 1) * weights
    v = s / theta
    factors = [
        _gaussian_cardinals(nodes, coord, v, interval, bary_w=bary_w)
        for coord, interval in zip(x, bounds, strict=True)
    ]
    if dim == 2:
        result = np.einsum("ms,is,js->mij", channels, *factors)
    else:
        result = np.einsum("ms,is,js,ks->mijk", channels, *factors)
    factor = (h / theta) ** 2 * (1.0 if dim == 2 else 1.0 / sqrt(np.pi))
    return factor * result, n_heat


def separable_windowed_channel_family_batch(
    targets,
    *,
    dim,
    q_order,
    source_box_extent,
    window_theta,
    p_star,
    quadrature_order=16,
):
    """Evaluate normalized windowed channels for a batch of targets simultaneously.

    Deduplicates all 1D target coordinates across the List 1 gallery (typically
    only 20–90 unique values even for thousands of 3D targets), evaluates the
    1D Gaussian cardinal factors once on a shared composite heat grid, and
    contracts all ``p_star`` channels via batched BLAS operations.

    :arg targets: array of physical target coordinates of shape ``(n_targets, dim)``.
    :returns: array of shape ``(n_targets, p_star, q_order, ..., q_order)``.
    """
    dim, q = _require_dim_q_order(dim, q_order)
    p = _require_integer("p_star", p_star, minimum=1)
    order = _require_integer("quadrature_order", quadrature_order, minimum=1)
    h, theta = float(source_box_extent), float(window_theta)
    if not (np.isfinite(h) and h > 0.0 and np.isfinite(theta) and theta > 0.0):
        raise ValueError("require finite positive source_box_extent and window_theta")
    ratio = h / theta
    if not np.isfinite(ratio) or ratio > 1.0e150:
        raise ValueError(
            "source_box_extent / window_theta is too large to represent window scale t_w"
        )

    pts = np.asarray(targets, dtype=np.float64) / h
    if pts.ndim != 2 or pts.shape[1] != dim:
        raise ValueError(f"targets must have shape (n_targets, {dim})")
    n_targets = pts.shape[0]
    if n_targets == 0:
        return np.empty((0, p, *([q] * dim)), dtype=np.float64)

    # Deduplicate exact 1D target coordinates so distinct nearby targets are never merged
    uniq_x, inv = np.unique(pts.ravel(), return_inverse=True)
    axis_idx = inv.reshape(n_targets, dim)

    # Build shared heat s-grid covering the transition scales of all unique 1D coords
    dists = np.concatenate((np.abs(uniq_x), np.abs(1.0 - uniq_x)))
    # Filter distances that differ by < 10% to keep panel count compact while exact
    pos_d = np.sort(dists[dists > 1e-14])
    rep_d = []
    for d in pos_d:
        if not rep_d or d > 1.25 * rep_d[-1]:
            rep_d.append(d)
    s, weights, _ = _heat_s_grid(rep_d, theta, order)
    v = s / theta
    nodes, bary_w = _unit_gauss_nodes_and_bary_weights(q)
    unit_bounds = np.array([0.0, 1.0], dtype=np.float64)

    # Compute 1D factor table F[u, i, s] ONCE for ~20-90 unique 1D coordinates
    n_uniq = uniq_x.size
    n_s = s.size
    factors_1d = np.empty((n_uniq, q, n_s), dtype=np.float64)
    for u in range(n_uniq):
        factors_1d[u] = _gaussian_cardinals(
            nodes, uniq_x[u], v, unit_bounds, bary_w=bary_w
        )

    channels = (s ** (2 * np.arange(p)[:, None] + 1)) * weights  # (p, n_s)
    scale = (h / theta) ** 2 * (1.0 if dim == 2 else 1.0 / sqrt(np.pi))
    scaled_ch = scale * channels  # (p, n_s)

    out = np.empty((n_targets, p, *([q] * dim)), dtype=np.float64)
    if dim == 2:
        # Batch over all targets: (T, q, s) * (T, q, s) -> (T, p, q, q)
        f0 = factors_1d[axis_idx[:, 0]]  # (T, q, S)
        f1 = factors_1d[axis_idx[:, 1]]  # (T, q, S)
        # Combine channel weights into f0: (T, p, q, S) @ (T, S, q) -> (T, p, q, q)
        f0_ch = f0[:, None, :, :] * scaled_ch[None, :, None, :]  # (T, p, q, S)
        out = np.matmul(
            f0_ch.reshape(n_targets, p * q, n_s),
            np.swapaxes(f1, 1, 2),
        ).reshape(n_targets, p, q, q)
    else:
        # 3D: contract in chunks to bound peak scratch memory
        chunk = 128
        for start in range(0, n_targets, chunk):
            end = min(n_targets, start + chunk)
            f0 = factors_1d[axis_idx[start:end, 0]]  # (B, q, S)
            f1 = factors_1d[axis_idx[start:end, 1]]  # (B, q, S)
            f2 = factors_1d[axis_idx[start:end, 2]]  # (B, q, S)
            # Pair f0 and f1 first: (B, q, q, S)
            f01 = f0[:, :, None, :] * f1[:, None, :, :]  # (B, q, q, S)
            # Multiply f2 with scaled_ch: (B, p, q, S) -> (B, p*q, S)
            f2_ch = (f2[:, None, :, :] * scaled_ch[None, :, None, :]).reshape(
                end - start, p * q, n_s
            )
            # BLAS batched GEMM: (B, p*q, S) @ (B, S, q*q) -> (B, p*q, q*q)
            prod_all = np.matmul(
                f2_ch,
                np.swapaxes(f01.reshape(end - start, q * q, n_s), 1, 2),
            )
            # Reshape (B, p, k, i, j) -> (B, p, i, j, k)
            out[start:end] = np.moveaxis(
                prod_all.reshape(end - start, p, q, q, q), 2, 4
            )
    return out
