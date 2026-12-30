# SPDX-License-Identifier: MIT
"""Separable 1D heat-kernel quadrature for windowed RKE channel entries."""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from math import prod, sqrt

import numpy as np
from numpy.polynomial import Polynomial

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.tables.windowed_rke._profiles import (
    _require_deriv_spec,
    _require_dim_q_order,
    _require_integer,
)


@lru_cache(maxsize=32)
def _unit_gauss_nodes_and_bary_weights(q: int):
    nodes = 0.5 * (1.0 + np.polynomial.legendre.leggauss(q)[0])
    weights = barycentric_lagrange_weights(nodes) if q > 1 else np.ones(1)
    return nodes, weights


@lru_cache(maxsize=32)
def _unit_gauss_diff_matrix(q: int) -> np.ndarray:
    """Return spectral differentiation matrix ``D[a, b] = L_b'(xi_a)`` on [0,1]."""
    nodes, weights = _unit_gauss_nodes_and_bary_weights(q)
    if q == 1:
        return np.zeros((1, 1), dtype=np.float64)
    diffs = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diffs, 1.0)
    mat = weights[None, :] / (weights[:, None] * diffs)
    np.fill_diagonal(mat, 0.0)
    np.fill_diagonal(mat, -mat.sum(axis=1))
    return mat


@lru_cache(maxsize=32)
def _gl_rule(order: int):
    return np.polynomial.legendre.leggauss(order)


def _gaussian_cardinals_recurrence(nodes, target, v, bounds):
    """Closed-form ``erfc`` moment recurrence (fast & accurate for q <= 6)."""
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


def _gaussian_cardinals_quadrature(
    nodes, bary_w, target, v, bounds, *, deriv: bool = False
):
    """Unconditionally stable clipped 1D Gauss-Legendre integration for q >= 1.

    When ``deriv=False``, integrates ``L_i(y) * exp(-((y - target) / (2v))**2) / v``
    over ``[bounds[0], bounds[1]]``. When ``deriv=True``, integrates its exact
    target derivative ``L_i(y) * (y - target) / (2 v**3) * exp(-z**2)``.

    Uses target-relative coordinates ``delta = y - target`` clipped to
    ``[-cut, +cut]`` (outside which the integrand is < 5e-19), splitting at
    ``delta = 0`` if *target* lies inside the interval. Working in relative
    coordinates preserves full precision even when ``v << |target|``.
    """
    q = len(nodes)
    lo_b, hi_b = float(bounds[0]), float(bounds[1])
    cut = (14.0 if deriv else 13.0) * v
    d_lo = np.maximum(lo_b - target, -cut)
    d_hi = np.minimum(hi_b - target, cut)
    active = d_hi > d_lo
    out = np.zeros((q, v.size), dtype=np.float64)
    if not np.any(active):
        return out

    # Enough 1D Gauss points to resolve degree-(q-1) polynomial and Gaussian
    # width 2v over half-width <= 14v.
    n_gl = max(32 if deriv else 28, q + (24 if deriv else 22))
    gl_x, gl_w = _gl_rule(n_gl)

    def _integrate_panel(p_dlo, p_dhi, v_sub):
        half = 0.5 * (p_dhi - p_dlo)
        mid = 0.5 * (p_dhi + p_dlo)
        # delta = y - target, shape: (n_sub, n_gl)
        delta = mid[:, None] + half[:, None] * gl_x[None, :]
        z = delta / (2.0 * v_sub[:, None])
        if deriv:
            kern = (z / (v_sub[:, None] * v_sub[:, None])) * np.exp(-z * z)
        else:
            kern = np.exp(-z * z) / v_sub[:, None]
        gauss_w = kern * (half[:, None] * gl_w[None, :])
        # Shift back to source coordinates when evaluating the smooth basis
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
                np.maximum(lo_a[right_mask], 0.0),
                hi_a[right_mask],
                v_a[right_mask],
            )
    else:
        out[:, idx] = _integrate_panel(lo_a, hi_a, v_a)
    return out


def _gaussian_cardinals(nodes, target, v, bounds, bary_w=None):
    """Integrate 1D Lagrange basis against ``exp(-((y-target)/(2v))^2)/v``."""
    v = np.asarray(v, dtype=np.float64)
    if len(nodes) <= 6 and float(np.max(v)) <= 0.3:
        return _gaussian_cardinals_recurrence(nodes, float(target), v, bounds)
    if bary_w is None:
        bary_w = (
            barycentric_lagrange_weights(nodes)
            if len(nodes) > 1
            else np.ones(1)
        )
    return _gaussian_cardinals_quadrature(nodes, bary_w, float(target), v, bounds)


def _gaussian_cardinals_deriv(
    nodes, target, v, bounds, *, bary_w=None, base_vals=None, diff_mat=None
):
    """Integrate 1D Lagrange basis against ``d/dx [exp(-((y-x)/(2v))^2)/v]``.

    For interior targets at small ``v <= 0.25``, uses the exact integration-by-parts
    identity ``L_i(a) K_v(x, a) - L_i(b) K_v(x, b) + (D^T I(x, v))_i`` so the
    odd-kernel ``O(1/v)`` cancellation vanishes identically down to ``v -> 0``.
    Elsewhere (exterior targets or ``v > 0.25``), integrates the analytical
    derivative ``(y - x) / (2 v^3) * exp(-((y - x)/(2v))^2)`` directly so there
    is no large-``v`` cancellation either.
    """
    v = np.asarray(v, dtype=np.float64)
    t = float(target)
    lo_b, hi_b = float(bounds[0]), float(bounds[1])
    if bary_w is None:
        bary_w = (
            barycentric_lagrange_weights(nodes)
            if len(nodes) > 1
            else np.ones(1)
        )
    if not (lo_b < t < hi_b):
        return _gaussian_cardinals_quadrature(
            nodes, bary_w, t, v, bounds, deriv=True
        )

    small = v <= 0.25
    large = ~small
    out = np.empty((len(nodes), v.size), dtype=np.float64)
    if np.any(small):
        v_s = v[small]
        if base_vals is None:
            i_s = _gaussian_cardinals(nodes, t, v_s, bounds, bary_w=bary_w)
        else:
            i_s = base_vals[:, small]
        if diff_mat is None:
            diff_mat = _unit_gauss_diff_matrix(len(nodes))
        # Boundary kernel K_v(x, y_b) = exp(-((y_b - x)/(2v))^2) / v
        with np.errstate(over="ignore"):
            z_lo = (lo_b - t) / (2.0 * v_s)
            z_hi = (hi_b - t) / (2.0 * v_s)
            k_lo = np.exp(-np.minimum(z_lo * z_lo, 800.0)) / v_s
            k_hi = np.exp(-np.minimum(z_hi * z_hi, 800.0)) / v_s
        l_ends = evaluate_lagrange_basis_1d_all(
            nodes, np.array([lo_b, hi_b], dtype=np.float64), weights=bary_w
        )
        out[:, small] = (
            l_ends[:, 0:1] * k_lo[None, :]
            - l_ends[:, 1:2] * k_hi[None, :]
            + (diff_mat.T @ i_s)
        )
    if np.any(large):
        out[:, large] = _gaussian_cardinals_quadrature(
            nodes, bary_w, t, v[large], bounds, deriv=True
        )
    return out


def _heat_s_grid(distances, theta, order):
    """Build composite Gauss-Legendre quadrature nodes and weights on [0, 1]."""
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


def _validate_separable_args(
    dim, q_order, source_box_extent, window_theta, p_star, quadrature_order
) -> tuple[int, int, int, int, float, float]:
    dim, q = _require_dim_q_order(dim, q_order)
    p = _require_integer("p_star", p_star, minimum=1)
    order = _require_integer("quadrature_order", quadrature_order, minimum=1)
    h, theta = float(source_box_extent), float(window_theta)
    if not (np.isfinite(h) and h > 0.0 and np.isfinite(theta) and theta > 0.0):
        raise ValueError(
            "require finite positive source_box_extent and window_theta"
        )
    ratio = h / theta
    if not np.isfinite(ratio) or ratio > 1.0e150:
        raise ValueError(
            "source_box_extent / window_theta is too large to represent "
            "window scale t_w"
        )
    return dim, q, p, order, h, theta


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
    deriv_axis=None,
    deriv_kind=None,
):
    """Return one target's normalized channel entries and the heat-node count.

    Works for arbitrary ``q_order >= 1`` and ``window_theta > 0``. When
    ``deriv_axis`` is specified, returns the exact target (``deriv_kind='target'``)
    or source (``deriv_kind='source'``) derivative of the normalized channels.
    """
    dim, q, p, order, h, theta = _validate_separable_args(
        dim, q_order, source_box_extent, window_theta, p_star, quadrature_order
    )
    d_axis, d_kind = _require_deriv_spec(dim, deriv_axis, deriv_kind)
    x = np.asarray(target, dtype=float) / h
    if x.shape != (dim,) or not np.all(np.isfinite(x)):
        raise ValueError(f"target must be a finite length-{dim} coordinate")
    bounds = (
        np.tile([0.0, 1.0], (dim, 1))
        if source_bounds is None
        else np.asarray(source_bounds, dtype=float) / h
    )
    if bounds.shape != (dim, 2) or not np.all(
        (bounds[:, 0] >= 0.0)
        & (bounds[:, 0] < bounds[:, 1])
        & (bounds[:, 1] <= 1.0)
    ):
        raise ValueError(
            "source_bounds must specify a positive subinterval on every axis"
        )

    s, weights, n_heat = _heat_s_grid(bounds - x[:, None], theta, order)
    nodes, bary_w = _unit_gauss_nodes_and_bary_weights(q)
    diff_mat = _unit_gauss_diff_matrix(q) if d_axis is not None else None
    channels = s ** (2 * np.arange(p)[:, None] + 1) * weights
    v = s / theta
    factors = [
        _gaussian_cardinals_deriv(
            nodes, coord, v, interval, bary_w=bary_w, diff_mat=diff_mat
        )
        if ax == d_axis
        else _gaussian_cardinals(nodes, coord, v, interval, bary_w=bary_w)
        for ax, (coord, interval) in enumerate(zip(x, bounds, strict=True))
    ]
    subscripts = "ms,is,js->mij" if dim == 2 else "ms,is,js,ks->mijk"
    factor = (h / theta) ** 2 * (1.0 if dim == 2 else 1.0 / sqrt(np.pi))
    if d_axis is not None:
        factor = factor * (1.0 if d_kind == "target" else -1.0) / h
    return factor * np.einsum(subscripts, channels, *factors), n_heat


def separable_windowed_channel_family_batch(
    targets,
    *,
    dim,
    q_order,
    source_box_extent,
    window_theta,
    p_star,
    quadrature_order=16,
    deriv_axis=None,
    deriv_kind=None,
):
    """Evaluate normalized windowed channels for a batch of targets.

    Deduplicates all 1D target coordinates across the List 1 gallery (typically
    only 20-90 unique values even for thousands of 3D targets), evaluates the
    1D Gaussian cardinal factors once on a shared composite heat grid, and
    contracts all ``p_star`` channels via batched BLAS operations.

    :arg targets: array of physical target coordinates of shape
        ``(n_targets, dim)``.
    :arg deriv_axis: optional axis ``0..dim-1`` to differentiate along.
    :arg deriv_kind: ``"target"`` (default when ``deriv_axis`` is set) or
        ``"source"``.
    :returns: array of shape ``(n_targets, p_star, q_order, ..., q_order)``.
    """
    dim, q, p, order, h, theta = _validate_separable_args(
        dim, q_order, source_box_extent, window_theta, p_star, quadrature_order
    )
    d_axis, d_kind = _require_deriv_spec(dim, deriv_axis, deriv_kind)

    pts = np.asarray(targets, dtype=np.float64) / h
    if pts.ndim != 2 or pts.shape[1] != dim:
        raise ValueError(f"targets must have shape (n_targets, {dim})")
    n_targets = pts.shape[0]
    if n_targets == 0:
        return np.empty((0, p, *([q] * dim)), dtype=np.float64)

    # Deduplicate exact 1D target coordinates so distinct nearby targets stay apart
    uniq_x, inv = np.unique(pts.ravel(), return_inverse=True)
    axis_idx = inv.reshape(n_targets, dim)

    # Build shared heat s-grid covering transition scales of all unique 1D coords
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

    axis_tables = [factors_1d] * dim
    if d_axis is not None:
        diff_mat = _unit_gauss_diff_matrix(q)
        deriv_1d = np.empty((n_uniq, q, n_s), dtype=np.float64)
        for u in np.unique(axis_idx[:, d_axis]):
            ui = int(u)
            deriv_1d[ui] = _gaussian_cardinals_deriv(
                nodes,
                uniq_x[ui],
                v,
                unit_bounds,
                bary_w=bary_w,
                base_vals=factors_1d[ui],
                diff_mat=diff_mat,
            )
        axis_tables[d_axis] = deriv_1d

    channels = (s ** (2 * np.arange(p)[:, None] + 1)) * weights  # (p, n_s)
    scale = (h / theta) ** 2 * (1.0 if dim == 2 else 1.0 / sqrt(np.pi))
    if d_axis is not None:
        scale = scale * (1.0 if d_kind == "target" else -1.0) / h
    scaled_ch = scale * channels  # (p, n_s)

    out = np.empty((n_targets, p, *([q] * dim)), dtype=np.float64)
    if dim == 2:
        # Batch over all targets: (T, q, s) * (T, q, s) -> (T, p, q, q)
        f0 = axis_tables[0][axis_idx[:, 0]]  # (T, q, S)
        f1 = axis_tables[1][axis_idx[:, 1]]  # (T, q, S)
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
            f0 = axis_tables[0][axis_idx[start:end, 0]]  # (B, q, S)
            f1 = axis_tables[1][axis_idx[start:end, 1]]  # (B, q, S)
            f2 = axis_tables[2][axis_idx[start:end, 2]]  # (B, q, S)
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
