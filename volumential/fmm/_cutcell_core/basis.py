# SPDX-License-Identifier: MIT
"""Shared 3D Legendre/monomial bases, quadrature caches, and LSQ primitives."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leg2poly, leggauss, legvander
from scipy import linalg as sla
from scipy.linalg import blas as sblas

from volumential.mesh._uniform_boxes import (
    NODES_PER_BOX as _NODES_PER_BOX,
    UNIT_NODES as _UNIT_NODES,
    Q as _Q,
    W as _W8,
    X as _X8,
)


_UNIT_ROUNDING = 2.0**-53
_DEFAULT_SIDEWAYS_MISS_LIMIT = 1.0e-13
_FIT_TOLERANCE = 1.0e-8
_MAX_NOISE_GAIN = 10.0
_MIN_FIT_NODES = 240
_MIN_SINGULAR_RATIO = 1.0e-10
_LENDER_SEARCH_LIMIT = 3.0e-2
_OVERSAMPLED_M_CALL = 2048
_OVERSAMPLED_M_STORE = 896
_OVERSAMPLED_STORAGE_LAM = 1.0e-4
_OVERSAMPLED_TEST_KH = 1.5
_OVERSAMPLED_SLACK = 3.0
_OVERSAMPLED_MIN_PIECE_POINTS = 1024
_ROBERTS_G3 = 1.2207440846057596
_DEFAULT_PANEL_KAPPA = 4.8418e-4
_DEFAULT_PANEL_EPS = 1.0e-10
_DEFAULT_PANEL_C = 0.03
_FULL_LEAF_NOISE_UNIT = (
    math.sqrt((3.0 / (4.0 * math.pi)) ** (1.0 / 3.0) / (4.0 * math.pi))
    * (float(_W8.max()) / 2.0) ** 1.5
)

_G16, _W16 = leggauss(16)
_HALF_MAX_GAP_16 = float(np.diff(_G16).max() / 4.0)
_MID_G16 = 0.5 * (_G16[1:] + _G16[:-1])
_DIRECT_EXTRA_1D = np.concatenate(
    [[-1.0], _MID_G16[[1, 4, 6, 8, 10, 13]], [1.0]]
)
_BARY_W8 = np.array(
    [1.0 / float(np.prod(_X8[i] - np.delete(_X8, i))) for i in range(_Q)],
    dtype=np.float64,
)
_LEG_VANDER_8_INV = np.linalg.inv(legvander(_X8, _Q - 1))
_FACE_END_LAGRANGE_8 = (
    legvander(np.array([-1.0, 1.0]), _Q - 1) @ _LEG_VANDER_8_INV
)
_SUB_INDICES_4 = np.array([0, 2, 5, 7], dtype=np.int64)
_SUB_NODES_64_IDX = (
    _SUB_INDICES_4[:, None, None] * 64
    + _SUB_INDICES_4[None, :, None] * 8
    + _SUB_INDICES_4[None, None, :]
).ravel()
_NEIGHBOR_OFFSETS_26 = np.array(
    [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx or dy or dz
    ],
    dtype=np.int64,
)
_CUBE_FACE_FRAMES = np.array(
    [
        np.stack(frame, axis=1)
        for frame in (
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        )
    ],
    dtype=np.float64,
)
_UNIT_5_1D = np.linspace(0.0, 1.0, 5, dtype=np.float64)
_UNIT_5_U, _UNIT_5_V = np.meshgrid(_UNIT_5_1D, _UNIT_5_1D, indexing="ij")
_UNIT_5_UF, _UNIT_5_VF = _UNIT_5_U.ravel(), _UNIT_5_V.ravel()
for _a in (
    _BARY_W8, _LEG_VANDER_8_INV, _FACE_END_LAGRANGE_8,
    _SUB_NODES_64_IDX, _NEIGHBOR_OFFSETS_26, _CUBE_FACE_FRAMES,
):
    _a.setflags(write=False)


@lru_cache(maxsize=64)
def _cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = leggauss(int(n))
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _composite_gl(
    edges: np.ndarray | Sequence[float], n_per: int
) -> tuple[np.ndarray, np.ndarray]:
    t, w = _cached_leggauss(n_per)
    e = np.asarray(edges, dtype=np.float64)
    widths = e[1:] - e[:-1]
    x = (e[:-1, None] + 0.5 * widths[:, None] * (t[None, :] + 1.0)).ravel()
    return x, (0.5 * widths[:, None] * w[None, :]).ravel()


def _orthonormal_frame_from_normal(normal: np.ndarray) -> np.ndarray:
    e0 = np.asarray(normal, dtype=np.float64)
    e0 = e0 / max(float(np.linalg.norm(e0)), 1e-30)
    ref = np.array([0.0, 0.0, 1.0] if abs(e0[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 = np.cross(e0, ref)
    e1 = e1 / float(np.linalg.norm(e1))
    return np.column_stack([e0, e1, np.cross(e0, e1)])


def _rotation_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    n = np.asarray(axis, dtype=np.float64)
    if (norm := float(np.linalg.norm(n))) == 0.0:
        return np.eye(3, dtype=np.float64)
    n = n / norm
    k = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    hs = math.sin(0.5 * angle)
    return np.eye(3) + math.sin(angle) * k + (2.0 * hs * hs) * (k @ k)


def _degree_counts(
    max_deg: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_l = np.array([(d + 1) * (d + 2) // 2 for d in range(max_deg + 1)], np.int64)
    nb = np.cumsum(n_l)
    return n_l, nb, np.concatenate([[0], nb[:-1]])


_DEG_N_L, _DEG_NB, _DEG_OFFS = _degree_counts(12)
for _arr in (_DEG_N_L, _DEG_NB, _DEG_OFFS):
    _arr.setflags(write=False)


@lru_cache(maxsize=32)
def _total_degree_exponents(degree: int) -> np.ndarray:
    arr = np.asarray(
        [
            (i, j, tot - i - j)
            for tot in range(degree + 1)
            for i in range(tot, -1, -1)
            for j in range(tot - i, -1, -1)
        ],
        dtype=np.int64,
    )
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=32)
def _basis_exponents(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ijk = _total_degree_exponents(int(degree))
    norms = np.sqrt(np.prod(2.0 * ijk + 1.0, axis=1))
    totals = ijk.sum(axis=1)
    norms.setflags(write=False)
    totals.setflags(write=False)
    return ijk, norms, totals


@lru_cache(maxsize=32)
def _legendre_norms(degree: int) -> np.ndarray:
    arr = np.sqrt((2.0 * np.arange(degree + 1, dtype=np.float64) + 1.0) / 2.0)
    arr.setflags(write=False)
    return arr


def _eval_orthonormal_legendre_3d(xi: np.ndarray, degree: int) -> np.ndarray:
    ijk, norms, _ = _basis_exponents(int(degree))
    vx, vy, vz = (legvander(xi[:, a], degree) for a in range(3))
    out = vx[:, ijk[:, 0]] * vy[:, ijk[:, 1]] * vz[:, ijk[:, 2]]
    out *= (norms * (8.0**-0.5))[None, :]
    return out


@lru_cache(maxsize=32)
def _legendre_to_monomial_1d(degree: int) -> np.ndarray:
    mat = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for n in range(degree + 1):
        c_leg = np.zeros(n + 1, dtype=np.float64)
        c_leg[n] = math.sqrt((2.0 * n + 1.0) / 2.0)
        poly = leg2poly(c_leg)
        mat[: len(poly), n] = poly
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=32)
def _cheb_nodes_to_monomial_1d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    if degree == 0:
        nodes, inv_v = np.array([0.0]), np.array([[1.0]])
    else:
        nodes = np.cos(np.pi * np.arange(degree + 1, dtype=np.float64) / degree)
        inv_v = np.linalg.inv(np.vander(nodes, N=degree + 1, increasing=True))
    nodes.setflags(write=False)
    inv_v.setflags(write=False)
    return nodes, inv_v


@lru_cache(maxsize=32)
def _cheb_grid_3d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, inv_v = _cheb_nodes_to_monomial_1d(degree)
    gx, gy, gz = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pts.setflags(write=False)
    return pts, inv_v


def _cheb_vals_to_monomial_3d(
    vals: np.ndarray, inv_v: np.ndarray, degree: int
) -> np.ndarray:
    c = np.tensordot(inv_v, vals.reshape((degree + 1,) * 3), axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    return np.where(np.indices((degree + 1,) * 3).sum(axis=0) <= degree, c, 0.0)


def _eval_monomial_3d(coeffs: np.ndarray, pts: np.ndarray) -> np.ndarray:
    d0, d1, d2 = coeffs.shape
    p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    px = np.vander(p[:, 0], N=d0, increasing=True)
    py = np.vander(p[:, 1], N=d1, increasing=True)
    pz = np.vander(p[:, 2], N=d2, increasing=True)
    t1 = np.tensordot(px, coeffs, axes=([1], [0]))
    return np.einsum("nk,nk->n", np.einsum("njk,nj->nk", t1, py), pz)


def _eval_monomial_3d_val_and_grad(
    coeffs: np.ndarray, pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    d0, d1, d2 = coeffs.shape
    p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    n = len(p)
    pv = [
        np.vander(p[:, a], N=d, increasing=True) for a, d in enumerate((d0, d1, d2))
    ]
    dpv = [np.zeros_like(m) for m in pv]
    for a, d in enumerate((d0, d1, d2)):
        if d > 1:
            dpv[a][:, 1:] = pv[a][:, :-1] * np.arange(
                1, d, dtype=np.float64
            )[None, :]
    c_mat = coeffs.reshape(d0, d1 * d2)
    tx, tdx = (pv[0] @ c_mat).reshape(n, d1, d2), (dpv[0] @ c_mat).reshape(n, d1, d2)
    txz = np.sum(tx * pv[2][:, None, :], axis=2)
    grad = np.empty((n, 3), dtype=coeffs.dtype)
    grad[:, 0] = np.sum(np.sum(tdx * pv[2][:, None, :], axis=2) * pv[1], axis=1)
    grad[:, 1] = np.sum(txz * dpv[1], axis=1)
    grad[:, 2] = np.sum(np.sum(tx * dpv[2][:, None, :], axis=2) * pv[1], axis=1)
    return np.sum(txz * pv[1], axis=1), grad


def _laplacian_monomial(coeffs: np.ndarray) -> np.ndarray:
    d0, d1, d2 = coeffs.shape
    out = np.zeros_like(coeffs)
    if d0 >= 3:
        w = np.arange(2, d0, dtype=np.float64) * np.arange(
            1, d0 - 1, dtype=np.float64
        )
        out[:-2] += coeffs[2:] * w[:, None, None]
    if d1 >= 3:
        w = np.arange(2, d1, dtype=np.float64) * np.arange(
            1, d1 - 1, dtype=np.float64
        )
        out[:, :-2] += coeffs[:, 2:] * w[None, :, None]
    if d2 >= 3:
        w = np.arange(2, d2, dtype=np.float64) * np.arange(
            1, d2 - 1, dtype=np.float64
        )
        out[:, :, :-2] += coeffs[:, :, 2:] * w[None, None, :]
    return out


def _mul_r2_same_shape(coeffs: np.ndarray) -> np.ndarray:
    d0, d1, d2 = coeffs.shape
    out = np.zeros((d0 + 2, d1 + 2, d2 + 2), dtype=coeffs.dtype)
    out[2:, :-2, :-2] += coeffs
    out[:-2, 2:, :-2] += coeffs
    out[:-2, :-2, 2:] += coeffs
    return out


def _recenter_and_rotate_monomial(
    coeffs: np.ndarray,
    old_center: np.ndarray,
    old_halfwidth: float,
    new_center: np.ndarray,
    new_halfwidth: float,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    deg = coeffs.shape[0] - 1
    cheb_s, inv_v = _cheb_grid_3d(deg)
    rot = np.eye(3) if rotation is None else rotation
    phys = new_center[None, :] + float(new_halfwidth) * (cheb_s @ rot.T)
    vals = _eval_monomial_3d(coeffs, (phys - old_center[None, :]) / old_halfwidth)
    return _cheb_vals_to_monomial_3d(vals, inv_v, deg)


def _fibonacci_half_sphere(n_dirs: int = 48) -> np.ndarray:
    idx = np.arange(n_dirs, dtype=np.float64) + 0.5
    z = idx / float(n_dirs)
    ang = math.pi * (1.0 + math.sqrt(5.0)) * idx
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    pts = np.stack([r * np.cos(ang), r * np.sin(ang), z], axis=1)
    pts.setflags(write=False)
    return pts


def _icosahedral_half_sphere_12() -> np.ndarray:
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    ip = 1.0 / phi
    raw = np.array(
        [
            [0.0, 1.0, phi], [0.0, -1.0, phi], [1.0, phi, 0.0], [-1.0, phi, 0.0],
            [phi, 0.0, 1.0], [-phi, 0.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0], [0.0, phi, ip], [ip, 0.0, phi],
        ],
        dtype=np.float64,
    )
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    raw.setflags(write=False)
    return raw


_TEST_DIRECTIONS = _fibonacci_half_sphere(48)
_TEST_DIRECTIONS_12 = _icosahedral_half_sphere_12()


def select_order_adaptive_params(tol: float) -> tuple[int, int, bool]:
    """Map target tolerance *tol* to ``(max_degree, cut_cell_samples, allow_corr)``.
    """
    t = float(tol)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}")
    if t >= 1.0e-6:
        return 7, 450, False
    return (9, 800, True) if t >= 1.0e-9 else (11, _OVERSAMPLED_M_CALL, True)


def roberts_r3_sequence(n_samples: int) -> np.ndarray:
    """Return *n_samples* Roberts (2018) :math:`R_3` quasi-random points in
    ``[0, 1)^3``."""
    m = int(n_samples)
    if m <= 0:
        raise ValueError("n_samples must be positive")
    alpha = _ROBERTS_G3 ** (-np.arange(1.0, 4.0, dtype=np.float64))
    return np.mod(0.5 + np.arange(1, m + 1, dtype=np.float64)[:, None] * alpha, 1.0)


def candidate_box_schedule(
    *, oversampled: bool = False, max_degree: int | None = None
) -> tuple[tuple[tuple[float, float, float], int], ...]:
    """Return the ordered candidate-box schedule ``((a, b, c), degree)``."""
    if max_degree is not None:
        dc = int(max_degree)
        if dc < 3 or dc > 12:
            raise ValueError(f"max_degree must be in [3, 12], got {max_degree!r}")
        dl = max(3, dc - 1)
        if oversampled:
            pfx = [
                ((1.25, 1.25, 1.25), dc), ((1.25, 1.25, 1.25), dl),
                ((1.375, 1.375, 1.375), dc), ((1.5, 1.5, 1.5), dc),
                ((1.5, 1.5, 1.5), dl), ((1.75, 1.75, 1.75), dc),
                ((2.0, 2.0, 2.0), dc), ((2.5, 2.5, 2.5), dc),
            ]
            return tuple(dict.fromkeys(pfx))
        return tuple(
            (s, min(d, dc)) for s, d in candidate_box_schedule(oversampled=False)
        )
    deg9 = sorted(
        [
            (1.5, 1.5, 1.5),
            *((s, 1.5, 1.5) for s in (1.625, 1.75, 2.0, 2.5)),
            *((s, s, 1.5) for s in (1.75, 2.0)),
            *((s, s, s) for s in (1.75, 2.0, 2.5, 3.0)),
        ],
        key=lambda s: round(math.prod(s), 12),
    )
    higher = sorted(
        [
            ((2.5, 1.5, 1.5), 11), ((3.0, 1.5, 1.5), 11), ((3.0, 2.0, 2.0), 11),
            ((3.0, 2.5, 2.5), 11), ((2.5, 2.5, 2.5), 11), ((3.0, 3.0, 3.0), 11),
            ((3.5, 2.5, 2.5), 12),
        ],
        key=lambda it: round(math.prod(it[0]) * math.comb(it[1] + 3, 3), 12),
    )
    base = tuple([(s, 9) for s in deg9] + higher)
    if not oversampled:
        return base
    over = tuple(
        ((s, s, s), d)
        for s, d in (
            (1.25, 11), (1.25, 10), (1.375, 11), (1.5, 11),
            (1.5, 10), (1.75, 11), (2.0, 11), (1.5, 9),
        )
    )
    return over + base


_CANDIDATE_SCHEDULE = candidate_box_schedule()
_OVERSAMPLED_CANDIDATE_SCHEDULE = candidate_box_schedule(oversampled=True)


def eval_legendre_product_basis(
    points: np.ndarray,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    degree: int,
) -> np.ndarray:
    """Evaluate total-degree ``<= degree`` normalized 3D Legendre products."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    lo, hi = np.asarray(box_lower, np.float64), np.asarray(box_upper, np.float64)
    span = hi - lo
    if (span <= 0.0).any():
        raise ValueError("box_upper must exceed box_lower on all axes")
    xi = (2.0 * pts - (lo + hi)[None, :]) / span[None, :]
    return _eval_orthonormal_legendre_3d(xi, degree) * math.sqrt(8.0)


def _eval_interpolated_basis_on_leaf(
    points: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    degree: int,
) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if len(pts) == 0:
        return np.zeros((0, int(_DEG_NB[degree])), dtype=np.float64)
    ijk, norms, _ = _basis_exponents(int(degree))
    i1d = []
    for a in range(3):
        lag = legvander(2.0 * (pts[:, a] - leaf_lower[a]) / leaf_h - 1.0, _Q - 1)
        lag = lag @ _LEG_VANDER_8_INV
        nx = leaf_lower[a] + leaf_h * _UNIT_NODES
        xi = (
            2.0 * nx - (box_lower[a] + box_upper[a])
        ) / (box_upper[a] - box_lower[a])
        i1d.append(lag @ legvander(xi, degree))
    return i1d[0][:, ijk[:, 0]] * i1d[1][:, ijk[:, 1]] * i1d[2][:, ijk[:, 2]] * norms


def _eval_poly_on_leaf_nodes(
    coeffs: np.ndarray,
    degree: int,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
) -> np.ndarray:
    ijk, norms, _ = _basis_exponents(degree)
    ten = np.zeros((degree + 1,) * 3, dtype=np.float64)
    ten[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.asarray(coeffs[: len(ijk)]) * norms
    axes = [
        legvander(
            (
                2.0 * (leaf_lower[a] + leaf_h * _UNIT_NODES)
                - (box_lower[a] + box_upper[a])
            )
            / (box_upper[a] - box_lower[a]),
            degree,
        )
        for a in range(3)
    ]
    t1 = np.tensordot(axes[0], ten, axes=([1], [0]))
    t2 = np.tensordot(t1, axes[1], axes=([1], [1]))
    return np.tensordot(t2, axes[2], axes=([1], [1])).reshape(-1)


def _lagrange_matrix_1d(src_nodes: np.ndarray, dst_nodes: np.ndarray) -> np.ndarray:
    s, t = np.asarray(src_nodes, np.float64), np.asarray(dst_nodes, np.float64)
    w = np.array(
        [1.0 / float(np.prod(s[i] - np.delete(s, i))) for i in range(len(s))]
    )
    diff = t[:, None] - s[None, :]
    exact = np.abs(diff) < 1.0e-15
    mat = w[None, :] / np.where(exact, 1.0, diff)
    mat /= mat.sum(axis=1, keepdims=True)
    if (hit := exact.any(axis=1)).any():
        mat[hit] = exact[hit].astype(np.float64)
    return mat


def _rho_bernstein(q: np.ndarray | float) -> np.ndarray:
    qa = np.asarray(q, dtype=np.float64)
    return qa + np.sqrt(1.0 + qa * qa)


def _leaf_lagrange_1d(
    leaf_lower: np.ndarray, leaf_h: float, pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = 2.0 * (pts - np.asarray(
        leaf_lower, np.float64
    )[None, :]) / float(leaf_h) - 1.0
    return tuple(legvander(
        t[:, a], _Q - 1
    ) @ _LEG_VANDER_8_INV for a in range(3))  # type: ignore[return-value]


def _leaf_interpolation_matrix(
    leaf_lower: np.ndarray, leaf_h: float, points: np.ndarray
) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if len(pts) == 0:
        return np.zeros((0, _NODES_PER_BOX), dtype=np.float64)
    lx, ly, lz = _leaf_lagrange_1d(leaf_lower, leaf_h, pts)
    return np.einsum("qi,qj,qk->qijk", lx, ly, lz).reshape(len(pts), _NODES_PER_BOX)


def _interp_leaf_nodes_to_points_batch(
    node_values_2d: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
    points: np.ndarray,
) -> np.ndarray:
    vals = np.asarray(node_values_2d, dtype=np.float64)
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    nc = vals.shape[1]
    if len(pts) == 0:
        return np.zeros((0, nc), dtype=np.float64)
    lx, ly, lz = _leaf_lagrange_1d(leaf_lower, leaf_h, pts)
    t1 = (lx @ vals.reshape(_Q, _Q * _Q * nc)).reshape(len(pts), _Q, _Q, nc)
    return np.einsum("pk,pkc->pc", lz, np.einsum("pj,pjkc->pkc", ly, t1))


def _interp_leaf_nodes_to_points(
    node_values: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
    points: np.ndarray,
) -> np.ndarray:
    return _interp_leaf_nodes_to_points_batch(
        np.asarray(node_values, np.float64)[:, None], leaf_lower, leaf_h, points
    )[:, 0]


def _estimate_inner_leaf_eta(f_inner: np.ndarray, h: float) -> float:
    if len(f_inner) == 0:
        return 0.0
    proj = (
        legvander(_X8, _Q - 1).T * _W8[None, :]
        * (2.0 * np.arange(_Q, dtype=np.float64)[:, None] + 1.0) / 2.0
    )
    f3 = f_inner.reshape(-1, _Q, _Q, _Q)
    c3 = np.einsum(
        "ck,labk->labc", proj,
        np.einsum("bj,lajk->labk", proj, np.einsum("ai,lijk->lajk", proj, f3)),
    )
    ig, jg, kg = np.meshgrid(
        np.arange(_Q), np.arange(_Q), np.arange(_Q), indexing="ij"
    )
    tail = (ig + jg + kg) >= 7
    nf = np.sqrt(8.0 / ((2.0 * ig + 1.0) * (2.0 * jg + 1.0) * (2.0 * kg + 1.0)))
    tl2 = np.sqrt(np.sum(
        (c3[:, tail] * nf[tail][None, :]) ** 2, axis=1
    )) * ((0.5 * h) ** 1.5)
    w_box = math.sqrt(((3.0 / (4.0 * math.pi)) ** (1.0 / 3.0) * h) / (4.0 * math.pi))
    return float(np.max(w_box * tl2))


@lru_cache(maxsize=64)
def _double_zero_potential_scale(kl: float) -> float:
    x = np.linspace(-1.0, 1.0, 801)
    phases = np.arange(16, dtype=np.float64) * (math.pi / 16.0)
    wave = np.cos(kl * x[:, None] + phases[None, :])
    return float(np.min(np.max(
        np.abs(((1.0 - x * x) ** 2)[:, None] * wave), axis=0
    )))


def _eval_test_family(
    piece: Any,
    points: np.ndarray,
    wavenumber: float,
    body_scale: float,
    directions: np.ndarray = _TEST_DIRECTIONS,
    *,
    center: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    pts, k = np.asarray(points, np.float64), float(wavenumber)
    k2 = k * k
    cen = piece.leaf_lower + 0.5 * piece.leaf_h if center is None else center
    tc = k * ((pts - cen[None, :]) @ directions.T)
    ep = np.exp(np.clip(tc, -40.0, 40.0))
    fam1 = k2 * np.concatenate([np.cos(tc), np.sin(tc), ep, 1.0 / ep], axis=1)

    v, n = pts - piece.foot[None, :], piece.normal
    nv, sv = v @ n, v @ piece.shape
    ls = max(float(body_scale), 0.5 * getattr(piece, "leaf_h", 0.0))
    phi = -2.0 / ls * nv - np.sum(v * sv, axis=1) / ls - (nv * nv) / (ls * ls)
    gphi = (-2.0 / ls) * (n[None, :] + sv) - (2.0 / (ls * ls)) * nv[:, None] * n
    lphi = (-2.0 / ls) * float(np.trace(piece.shape)) - 2.0 / (ls * ls)
    a_t = (
        2.0 * np.sum(gphi * gphi, axis=1) + 2.0 * phi * lphi - k2 * phi * phi
    )[:, None]
    b_t = (4.0 * k * phi)[:, None] * (gphi @ directions.T)
    tf = k * (v @ directions.T)
    cf, sf = np.cos(tf), np.sin(tf)
    us = _double_zero_potential_scale(round(k * ls, 10))
    fam2 = np.concatenate([sf * b_t - cf * a_t, -(sf * a_t + cf * b_t)], axis=1) / us
    return fam1, fam2


def _candidate_box_bounds_core(
    normal: np.ndarray,
    reaches: np.ndarray,
    extent: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
    sides_in_h: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-np.abs(normal), kind="stable")
    lens = np.empty(3, dtype=np.float64)
    lens[order] = np.asarray(sides_in_h, dtype=np.float64) * float(leaf_h)
    lo, hi = np.empty(3), np.empty(3)
    for a in range(3):
        rl, rh = bool(reaches[a, 0]), bool(reaches[a, 1])
        if rl == rh:
            mid = (
                leaf_lower[a] + 0.5 * leaf_h
                if rl
                else 0.5 * (extent[a, 0] + extent[a, 1])
            )
            lo[a], hi[a] = mid - 0.5 * lens[a], mid + 0.5 * lens[a]
        elif rl:
            hi[a] = extent[a, 1]
            lo[a] = hi[a] - lens[a]
        else:
            lo[a] = extent[a, 0]
            hi[a] = lo[a] + lens[a]
    return lo, hi


def _family_error_from_sq(
    sq1: np.ndarray, sq2: np.ndarray, n_dirs: int
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.concatenate([sq1[:n_dirs] + sq1[n_dirs : 2 * n_dirs], sq1[2 * n_dirs :]]),
        sq2[:n_dirs] + sq2[n_dirs:],
    )


_DTPSV: Callable[..., np.ndarray] = sblas.get_blas_funcs(
    ("tpsv",), dtype=np.float64
)[0]
_DTRCON: Callable[..., tuple[float, int]] = sla.lapack.get_lapack_funcs(
    ("trcon",), dtype=np.float64
)[0]


def _dsyrk_gram(a_mat: np.ndarray, *, trans: int = 1) -> np.ndarray:
    return a_mat.T @ a_mat if trans == 1 else a_mat @ a_mat.T


def _sym_largest_eig(gram: np.ndarray, *, max_steps: int = 28) -> float:
    n = int(gram.shape[0])
    if n == 0:
        return 0.0
    if n <= 48:
        ev = float(sla.eigh(
            gram, eigvals_only=True, subset_by_index=[n - 1, n - 1],
            check_finite=False
        )[0])
        return max(ev, 0.0)
    diag = np.diag(gram)
    if (d_max := float(np.max(diag))) <= 0.0:
        return 0.0
    v0 = np.sqrt(np.maximum(diag, 0.0)) + 1.0e-3 * math.sqrt(d_max)
    v0 /= float(np.linalg.norm(v0))
    km = min(int(max_steps), n)
    qb, al, be = np.empty((km, n)), np.empty(km), np.empty(km)
    qc, bp, qp = v0, 0.0, np.zeros(n)
    for k in range(km):
        qb[k] = qc
        w = gram @ qc - (bp * qp if k > 0 else 0.0)
        al[k] = a_k = float(np.dot(qc, w))
        w -= a_k * qc
        w -= (qb[: k + 1] @ w) @ qb[: k + 1]
        be[k] = b_k = float(np.linalg.norm(w))
        if b_k <= 1.0e-13 * max(abs(a_k), d_max, 1.0e-30):
            if k == 0:
                return max(a_k, 0.0)
            return max(
                float(sla.eigh_tridiagonal(
                    al[: k + 1], be[:k], eigvals_only=True, select="i",
                    select_range=(k, k), check_finite=False
                )[0]),
                0.0
            )
        if k >= 10 and (k % 4 == 2 or k == km - 1):
            evs, evecs = sla.eigh_tridiagonal(
                al[: k + 1], be[:k], select="i", select_range=(k, k),
                check_finite=False
            )
            lam = float(evs[0])
            if b_k * abs(float(evecs[-1, 0])) <= 1.0e-10 * max(abs(lam), 1.0e-30):
                return max(lam, 0.0)
        qp, qc, bp = qc, w / b_k, b_k
    return max(
        float(sla.eigh(
            gram, eigvals_only=True, subset_by_index=[n - 1, n - 1],
            check_finite=False
        )[0]),
        0.0
    )


@lru_cache(maxsize=16)
def _tril_indices_cached(nb: int) -> tuple[np.ndarray, np.ndarray]:
    return np.tril_indices(int(nb))


def _pack_upper_tri(r_mat: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        r_mat.T[_tril_indices_cached(int(r_mat.shape[0]))], dtype=np.float64
    )


def _unpack_upper_tri(packed: np.ndarray, nb: int) -> np.ndarray:
    out = np.zeros((nb, nb), dtype=np.float64)
    out.T[_tril_indices_cached(nb)] = packed
    return out


def _factor_design(
    design: np.ndarray, *, allow_no_q: bool = True
) -> tuple[np.ndarray | None, np.ndarray, float] | None:
    try:
        r1 = sla.cholesky(design.T @ design, lower=False, check_finite=False)
        dr1 = np.abs(np.diag(r1))
        drat = float(dr1.min()) / max(float(dr1.max()), 1.0e-300)
        if allow_no_q and drat > 1.0e-4:
            rc, info = _DTRCON(r1, norm="1", uplo="U", diag="N")
            if info == 0 and float(rc) > 1.0e-4:
                return None, r1, float(rc)
        if drat > 3.0e-6:
            q1t = sla.solve_triangular(
                r1.T, np.ascontiguousarray(design.T), lower=True, check_finite=False,
                overwrite_b=True
            )
            r2 = sla.cholesky(q1t @ q1t.T, lower=False, check_finite=False)
            if float(np.max(np.abs(np.triu(r2) - np.eye(len(r2))))) < 1.0e-3:
                qm = sla.solve_triangular(
                    r2.T, q1t, lower=True, check_finite=False, overwrite_b=True
                ).T
                return qm, r2 @ r1, drat
    except np.linalg.LinAlgError:
        pass
    qm, rm = np.linalg.qr(design, mode="reduced")
    rc, info = _DTRCON(rm, norm="1", uplo="U", diag="N")
    if info == 0 and float(rc) > 20.0 * _MIN_SINGULAR_RATIO:
        return qm, rm, float(rc)
    sv = sla.svdvals(rm, check_finite=False)
    rat = float(sv[-1] / max(float(sv[0]), 1.0e-300))
    return None if rat < _MIN_SINGULAR_RATIO else (qm, rm, rat)


def _factor_design_fast(
    design: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, float] | None:
    return _factor_design(design, allow_no_q=True)


def _qr_factor_design(
    design: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    res = _factor_design(design, allow_no_q=False)
    return None if (res is None or res[0] is None) else (res[0], res[1], res[2])


def _solve_corrected_node_offsets(
    a_mat: np.ndarray,
    weights: np.ndarray,
    at_nodes_high: np.ndarray,
    at_piece_high: np.ndarray,
    *,
    cho_factor_pair: tuple[np.ndarray, bool] | None = None,
    lam: float = _OVERSAMPLED_STORAGE_LAM,
) -> tuple[np.ndarray, tuple[np.ndarray, bool]]:
    wn = weights / max(float(np.sum(weights)), 1.0e-300)
    lreg = (float(lam) ** 2) / float(_NODES_PER_BOX)
    if cho_factor_pair is None:
        nm = _dsyrk_gram(a_mat * np.sqrt(wn)[:, None])
        nm[np.arange(_NODES_PER_BOX), np.arange(_NODES_PER_BOX)] += lreg
        cho_factor_pair = sla.cho_factor(nm, check_finite=False)
    miss = at_piece_high - a_mat @ at_nodes_high
    move = sla.cho_solve(
        cho_factor_pair, a_mat.T @ (wn[:, None] * miss), check_finite=False
    )
    rhs1 = a_mat.T @ (wn[:, None] * (miss - a_mat @ move)) - lreg * move
    return move + sla.cho_solve(
        cho_factor_pair, rhs1, check_finite=False
    ), cho_factor_pair


def _gram_cholesky_or_qr(
    blk: np.ndarray, gram_blk: np.ndarray | None = None
) -> np.ndarray:
    if blk.shape[0] <= blk.shape[1]:
        return np.ascontiguousarray(blk, dtype=np.float64)
    try:
        g = (blk.T @ blk) if gram_blk is None else gram_blk
        return np.ascontiguousarray(sla.cholesky(g, lower=False, check_finite=False))
    except np.linalg.LinAlgError:
        return np.ascontiguousarray(np.linalg.qr(blk, mode="r"), dtype=np.float64)
