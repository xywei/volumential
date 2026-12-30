# SPDX-License-Identifier: MIT
"""Constants, Legendre product basis, nodal interpolation, and leaf helpers.

Provides shared numerical tolerances, Gauss--Legendre quadrature caches,
total-degree Legendre product basis evaluation, 1D Lagrange interpolation
matrices, Bernstein ellipse parameters, and single-leaf interpolation /
modal-tail error helpers for curved cut-cell local polynomial extension.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from volumential.mesh._uniform_boxes import (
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
_DIRECT_EXTRA_1D = np.concatenate([[-1.0], _MID_G16[[1, 4, 6, 8, 10, 13]], [1.0]])

_BARY_W8 = np.array(
    [1.0 / float(np.prod(_X8[i] - np.delete(_X8, i))) for i in range(_Q)],
    dtype=np.float64,
)
_BARY_W8.setflags(write=False)

_LEG_VANDER_8_INV = np.linalg.inv(legvander(_X8, _Q - 1))
_LEG_VANDER_8_INV.setflags(write=False)

_FACE_END_LAGRANGE_8 = legvander(np.array([-1.0, 1.0]), _Q - 1) @ _LEG_VANDER_8_INV
_FACE_END_LAGRANGE_8.setflags(write=False)

_SUB_INDICES_4 = np.array([0, 2, 5, 7], dtype=np.int64)
_SUB_NODES_64_IDX = (
    _SUB_INDICES_4[:, None, None] * 64
    + _SUB_INDICES_4[None, :, None] * 8
    + _SUB_INDICES_4[None, None, :]
).ravel()
_SUB_NODES_64_IDX.setflags(write=False)

_NEIGHBOR_OFFSETS_26 = np.array(
    [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if dx != 0 or dy != 0 or dz != 0
    ],
    dtype=np.int64,
)
_NEIGHBOR_OFFSETS_26.setflags(write=False)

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
_CUBE_FACE_FRAMES.setflags(write=False)


def _rotation_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    """Return the 3x3 right-handed rotation matrix about *axis* by *angle*."""
    n = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        return np.eye(3, dtype=np.float64)
    n = n / norm
    k_mat = np.array(
        [
            [0.0, -n[2], n[1]],
            [n[2], 0.0, -n[0]],
            [-n[1], n[0], 0.0],
        ],
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(angle) * k_mat
        + (1.0 - math.cos(angle)) * (k_mat @ k_mat)
    )


def _degree_counts(max_deg: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mode counts per degree, cumulative mode counts, and degree offsets."""
    n_l = np.array(
        [(d + 1) * (d + 2) // 2 for d in range(max_deg + 1)], dtype=np.int64
    )
    nb = np.cumsum(n_l)
    offs = np.concatenate([[0], nb[:-1]])
    return n_l, nb, offs


_DEG_N_L, _DEG_NB, _DEG_OFFS = _degree_counts(12)
_DEG_N_L.setflags(write=False)
_DEG_NB.setflags(write=False)
_DEG_OFFS.setflags(write=False)


@lru_cache(maxsize=16)
def _basis_exponents(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return multi-indices ``(i, j, k)``, norms, and degrees up to *degree*."""
    ijk = np.array(
        [
            (i, j, total - i - j)
            for total in range(degree + 1)
            for i in range(total, -1, -1)
            for j in range(total - i, -1, -1)
        ],
        dtype=np.int64,
    )
    norms = np.sqrt(np.prod(2.0 * ijk + 1.0, axis=1))
    totals = ijk.sum(axis=1)
    ijk.setflags(write=False)
    norms.setflags(write=False)
    totals.setflags(write=False)
    return ijk, norms, totals


@lru_cache(maxsize=16)
def _cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return read-only cached Gauss--Legendre nodes and weights on ``[-1, 1]``."""
    x, w = leggauss(int(n))
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _fibonacci_half_sphere(n_dirs: int = 48) -> np.ndarray:
    """Return *n_dirs* Fibonacci points on the upper unit hemisphere."""
    idx = np.arange(n_dirs, dtype=np.float64) + 0.5
    z = idx / float(n_dirs)
    angle = math.pi * (1.0 + math.sqrt(5.0)) * idx
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    pts = np.stack([r * np.cos(angle), r * np.sin(angle), z], axis=1)
    pts.setflags(write=False)
    return pts


def _icosahedral_half_sphere_12() -> np.ndarray:
    """Return 12 well-separated unit directions on the upper hemisphere.

    Combines the 6 canonical regular-icosahedron vertex axes with 6
    maximally-separated icosahedral face-normal axes on the upper hemisphere,
    giving uniform directional coverage at 4x lower cost than the 48-direction
    Fibonacci set.
    """
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    inv_phi = 1.0 / phi
    raw = np.array(
        [
            # 6 icosahedron vertex axes (upper hemisphere)
            [0.0, 1.0, phi],
            [0.0, -1.0, phi],
            [1.0, phi, 0.0],
            [-1.0, phi, 0.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, 1.0],
            # 6 maximally-separated dodecahedron/face-normal axes (upper hemisphere)
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [0.0, phi, inv_phi],
            [inv_phi, 0.0, phi],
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

    Selects the minimum polynomial degree and Roberts :math:`R_3` sample count
    needed to achieve *tol* on smooth cut-cell sources:

    - ``tol >= 1e-6``: total degree 7 (``N_b = 120``), ``M = 450`` samples,
      zero ``512 x 512`` nodal storage correction (degree ``<= 7`` is exact on
      ``8^3`` Gauss nodes).
    - ``1e-9 <= tol < 1e-6``: total degree 9 (``N_b = 220``), ``M = 800``
      samples, with lazy ``512 x 512`` nodal correction when needed.
    - ``tol < 1e-9``: total degree 11 (``N_b = 364``), ``M = 2048`` samples,
      with lazy ``512 x 512`` nodal correction when needed.
    """
    t = float(tol)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}")
    if t >= 1.0e-6:
        return 7, 450, False
    if t >= 1.0e-9:
        return 9, 800, True
    return 11, _OVERSAMPLED_M_CALL, True


def roberts_r3_sequence(n_samples: int) -> np.ndarray:
    """Return *n_samples* Roberts (2018) :math:`R_3` quasi-random points in
    ``[0, 1)^3``.

    Computes :math:`x_i = \\operatorname{frac}(1/2 + i (1/g, 1/g^2, 1/g^3))`
    for :math:`i = 1, \\dots, M`, where :math:`g \\approx 1.2207440846057596`
    is the real root of :math:`g^4 = g + 1`. Used as low-discrepancy interior
    cut-cell sample points for the oversampled local polynomial source fit
    following Fryklund and Greengard (2023).
    """
    m = int(n_samples)
    if m <= 0:
        raise ValueError("n_samples must be positive")
    alpha = _ROBERTS_G3 ** (-np.arange(1.0, 4.0, dtype=np.float64))
    idx = np.arange(1, m + 1, dtype=np.float64)[:, None]
    return np.mod(0.5 + idx * alpha[None, :], 1.0)


def candidate_box_schedule(
    *, oversampled: bool = False, max_degree: int | None = None
) -> tuple[tuple[tuple[float, float, float], int], ...]:
    """Return the ordered candidate-box schedule ``((a, b, c), degree)``.

    When *oversampled* is ``False`` (default), returns the 18-box schedule:
    11 boxes of total degree 9 sorted by volume, followed by 6 boxes of
    degree 11 and 1 box of degree 12 sorted by ``volume * nb(degree)``.

    When *oversampled* is ``True``, prepends the 8 compact isotropic cube
    candidates (starting with side ``1.25 h`` at total degree 11) for the
    oversampled cut-cell source fit of Fryklund and Greengard (2023) ahead of
    the 18-box fallback schedule.

    When *max_degree* is provided (order-adaptive mode), returns a compact
    schedule capped at ``max_degree`` starting with a ``1.25 h`` cube.
    """
    if max_degree is not None:
        d_cap = int(max_degree)
        if d_cap < 3 or d_cap > 12:
            raise ValueError(f"max_degree must be in [3, 12], got {max_degree!r}")
        d_low = max(3, d_cap - 1)
        if oversampled:
            prefix: list[tuple[tuple[float, float, float], int]] = [
                ((1.25, 1.25, 1.25), d_cap),
                ((1.25, 1.25, 1.25), d_low),
                ((1.375, 1.375, 1.375), d_cap),
                ((1.5, 1.5, 1.5), d_cap),
                ((1.5, 1.5, 1.5), d_low),
                ((1.75, 1.75, 1.75), d_cap),
                ((2.0, 2.0, 2.0), d_cap),
                ((2.5, 2.5, 2.5), d_cap),
            ]
            # Deduplicate while preserving order
            seen_s: set[tuple[tuple[float, float, float], int]] = set()
            dedup: list[tuple[tuple[float, float, float], int]] = []
            for item in prefix:
                if item not in seen_s:
                    seen_s.add(item)
                    dedup.append(item)
            return tuple(dedup)
        base_all = candidate_box_schedule(oversampled=False)
        return tuple((sides, min(deg, d_cap)) for sides, deg in base_all)

    deg9: list[tuple[float, float, float]] = [(1.5, 1.5, 1.5)]
    deg9.extend((s, 1.5, 1.5) for s in (1.625, 1.75, 2.0, 2.5))
    deg9.extend((s, s, 1.5) for s in (1.75, 2.0))
    deg9.extend((s, s, s) for s in (1.75, 2.0, 2.5, 3.0))
    deg9_sorted = sorted(deg9, key=lambda sides: round(math.prod(sides), 12))

    higher: list[tuple[tuple[float, float, float], int]] = [
        ((2.5, 1.5, 1.5), 11),
        ((3.0, 1.5, 1.5), 11),
        ((3.0, 2.0, 2.0), 11),
        ((3.0, 2.5, 2.5), 11),
        ((2.5, 2.5, 2.5), 11),
        ((3.0, 3.0, 3.0), 11),
        ((3.5, 2.5, 2.5), 12),
    ]
    higher_sorted = sorted(
        higher,
        key=lambda item: round(math.prod(item[0]) * math.comb(item[1] + 3, 3), 12),
    )
    base_schedule = tuple([(sides, 9) for sides in deg9_sorted] + higher_sorted)
    if not oversampled:
        return base_schedule
    oversampled_prefix: tuple[tuple[tuple[float, float, float], int], ...] = tuple(
        ((side, side, side), deg)
        for side, deg in (
            (1.25, 11),
            (1.25, 10),
            (1.375, 11),
            (1.5, 11),
            (1.5, 10),
            (1.75, 11),
            (2.0, 11),
            (1.5, 9),
        )
    )
    return oversampled_prefix + base_schedule


_CANDIDATE_SCHEDULE = candidate_box_schedule()
_OVERSAMPLED_CANDIDATE_SCHEDULE = candidate_box_schedule(oversampled=True)


def eval_legendre_product_basis(
    points: np.ndarray,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    degree: int,
) -> np.ndarray:
    """Evaluate total-degree ``<= degree`` normalized 3D Legendre products.

    Each basis function is
    :math:`\\sqrt{(2i+1)(2j+1)(2k+1)} P_i(\\xi_0) P_j(\\xi_1) P_k(\\xi_2)`
    with :math:`\\xi_a = (2 x_a - l_a - u_a) / (u_a - l_a)` mapped from
    ``[box_lower, box_upper]`` to ``[-1, 1]^3``, ordered by total degree.

    Parameters
    ----------
    points:
        Evaluation coordinates of shape ``(m, 3)``.
    box_lower:
        Lower corner of the node bounding box, shape ``(3,)``.
    box_upper:
        Upper corner of the node bounding box, shape ``(3,)``.
    degree:
        Maximum total polynomial degree.

    Returns
    -------
    numpy.ndarray
        Design matrix of shape ``(m, nb(degree))``.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    lo = np.asarray(box_lower, dtype=np.float64)
    hi = np.asarray(box_upper, dtype=np.float64)
    span = hi - lo
    if (span <= 0.0).any():
        raise ValueError(
            "box_upper must be strictly greater than box_lower on all axes"
        )
    ijk, norms, _ = _basis_exponents(int(degree))
    xi = (2.0 * pts - (lo + hi)[None, :]) / span[None, :]
    vx = legvander(xi[:, 0], degree)
    vy = legvander(xi[:, 1], degree)
    vz = legvander(xi[:, 2], degree)
    out = np.array(vx[:, ijk[:, 0]], dtype=np.float64, copy=True)
    out *= vy[:, ijk[:, 1]]
    out *= vz[:, ijk[:, 2]]
    out *= norms[None, :]
    return out


def _eval_interpolated_basis_on_leaf(
    points: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    degree: int,
) -> np.ndarray:
    """Evaluate the :math:`8^3`-node leaf interpolant of the basis at *points*.

    Because degrees ``>= 8`` alias when stored on an ``8 x 8 x 8`` Gauss leaf,
    this returns :math:`I_K E(y)` via separable 1D Lagrange interpolation of
    each 1D Legendre polynomial through the leaf's 8 Gauss nodes.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if len(pts) == 0:
        return np.zeros((0, int(_DEG_NB[degree])), dtype=np.float64)
    ijk, norms, _ = _basis_exponents(int(degree))
    interp_1d: list[np.ndarray] = []
    for axis in range(3):
        t_eval = 2.0 * (pts[:, axis] - leaf_lower[axis]) / leaf_h - 1.0
        lag = legvander(t_eval, _Q - 1) @ _LEG_VANDER_8_INV  # (m, 8)
        node_x = leaf_lower[axis] + leaf_h * _UNIT_NODES
        xi_node = (2.0 * node_x - (box_lower[axis] + box_upper[axis])) / (
            box_upper[axis] - box_lower[axis]
        )
        p_nodes = legvander(xi_node, degree)  # (8, deg + 1)
        interp_1d.append(lag @ p_nodes)  # (m, deg + 1)
    out = np.array(interp_1d[0][:, ijk[:, 0]], dtype=np.float64, copy=True)
    out *= interp_1d[1][:, ijk[:, 1]]
    out *= interp_1d[2][:, ijk[:, 2]]
    out *= norms[None, :]
    return out


def _eval_poly_on_leaf_nodes(
    coeffs: np.ndarray,
    degree: int,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
) -> np.ndarray:
    """Evaluate polynomial *coeffs* on the 512 Gauss nodes of a single leaf."""
    ijk, norms, _ = _basis_exponents(degree)
    nb = len(ijk)
    c_use = np.asarray(coeffs[:nb], dtype=np.float64) * norms
    tensor = np.zeros((degree + 1, degree + 1, degree + 1), dtype=np.float64)
    tensor[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = c_use
    axes: list[np.ndarray] = []
    for a in range(3):
        x_a = leaf_lower[a] + leaf_h * _UNIT_NODES
        xi_a = (2.0 * x_a - (box_lower[a] + box_upper[a])) / (
            box_upper[a] - box_lower[a]
        )
        axes.append(legvander(xi_a, degree))
    t1 = np.tensordot(axes[0], tensor, axes=([1], [0]))  # (8, d+1, d+1)
    t2 = np.tensordot(t1, axes[1], axes=([1], [1]))  # (8, d+1, 8)
    t3 = np.tensordot(t2, axes[2], axes=([1], [1]))  # (8, 8, 8)
    return t3.reshape(-1)


def _lagrange_matrix_1d(src_nodes: np.ndarray, dst_nodes: np.ndarray) -> np.ndarray:
    """Return 1D barycentric Lagrange interpolation matrix from *src_nodes* to
    *dst_nodes*.
    """
    s = np.asarray(src_nodes, dtype=np.float64)
    t = np.asarray(dst_nodes, dtype=np.float64)
    n = len(s)
    w = np.array(
        [1.0 / float(np.prod(s[i] - np.delete(s, i))) for i in range(n)],
        dtype=np.float64,
    )
    diff = t[:, None] - s[None, :]
    exact = np.abs(diff) < 1.0e-15
    safe_diff = np.where(exact, 1.0, diff)
    mat = w[None, :] / safe_diff
    mat /= mat.sum(axis=1, keepdims=True)
    hit_rows = exact.any(axis=1)
    if hit_rows.any():
        mat[hit_rows] = exact[hit_rows].astype(np.float64)
    return mat


def _rho_bernstein(q: np.ndarray | float) -> np.ndarray:
    """Return Bernstein ellipse parameter :math:`\\rho(q) = q + \\sqrt{1 + q^2}`."""
    q_arr = np.asarray(q, dtype=np.float64)
    return q_arr + np.sqrt(1.0 + q_arr * q_arr)


def _leaf_interpolation_matrix(
    leaf_lower: np.ndarray,
    leaf_h: float,
    points: np.ndarray,
) -> np.ndarray:
    """Return the ``(m, 512)`` interpolation matrix from a leaf's ``8^3`` Gauss
    nodes to *points*.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if len(pts) == 0:
        return np.zeros((0, _Q * _Q * _Q), dtype=np.float64)
    t = (
        2.0
        * (pts - np.asarray(leaf_lower, dtype=np.float64)[None, :])
        / float(leaf_h)
        - 1.0
    )
    lx = legvander(t[:, 0], _Q - 1) @ _LEG_VANDER_8_INV
    ly = legvander(t[:, 1], _Q - 1) @ _LEG_VANDER_8_INV
    lz = legvander(t[:, 2], _Q - 1) @ _LEG_VANDER_8_INV
    return np.einsum("qi,qj,qk->qijk", lx, ly, lz).reshape(len(pts), _Q * _Q * _Q)


def _interp_leaf_nodes_to_points(
    node_values: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
    points: np.ndarray,
) -> np.ndarray:
    """Interpolate ``8^3`` nodal values of a single leaf to arbitrary *points*."""
    f3 = node_values.reshape(_Q, _Q, _Q)
    tx = 2.0 * (points[:, 0] - leaf_lower[0]) / leaf_h - 1.0
    ty = 2.0 * (points[:, 1] - leaf_lower[1]) / leaf_h - 1.0
    tz = 2.0 * (points[:, 2] - leaf_lower[2]) / leaf_h - 1.0
    lx = legvander(tx, _Q - 1) @ _LEG_VANDER_8_INV
    ly = legvander(ty, _Q - 1) @ _LEG_VANDER_8_INV
    lz = legvander(tz, _Q - 1) @ _LEG_VANDER_8_INV
    t1 = np.einsum("pi,ijk->pjk", lx, f3)
    t2 = np.einsum("pj,pjk->pk", ly, t1)
    return np.einsum("pk,pk->p", lz, t2)


def _interp_leaf_nodes_to_points_batch(
    node_values_2d: np.ndarray,
    leaf_lower: np.ndarray,
    leaf_h: float,
    points: np.ndarray,
) -> np.ndarray:
    """Separably interpolate ``(512, ncols)`` leaf nodal values to *points*.

    Avoids materializing the dense ``(len(points), 512)`` interpolation matrix.
    """
    vals = np.asarray(node_values_2d, dtype=np.float64)
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    n_cols = vals.shape[1]
    if len(pts) == 0:
        return np.zeros((0, n_cols), dtype=np.float64)
    f4 = vals.reshape(_Q, _Q, _Q, n_cols)
    tx = 2.0 * (pts[:, 0] - leaf_lower[0]) / leaf_h - 1.0
    ty = 2.0 * (pts[:, 1] - leaf_lower[1]) / leaf_h - 1.0
    tz = 2.0 * (pts[:, 2] - leaf_lower[2]) / leaf_h - 1.0
    lx = legvander(tx, _Q - 1) @ _LEG_VANDER_8_INV  # (p, 8)
    ly = legvander(ty, _Q - 1) @ _LEG_VANDER_8_INV  # (p, 8)
    lz = legvander(tz, _Q - 1) @ _LEG_VANDER_8_INV  # (p, 8)
    # Use BLAS DGEMM for the first contraction (50x faster than unoptimized einsum)
    t1 = (lx @ f4.reshape(_Q, _Q * _Q * n_cols)).reshape(len(pts), _Q, _Q, n_cols)
    t2 = np.einsum("pj,pjkc->pkc", ly, t1)
    return np.einsum("pk,pkc->pc", lz, t2)


def _estimate_inner_leaf_eta(f_inner: np.ndarray, h: float) -> float:
    """Estimate maximum potential error from degree-7 modal tails of inner leaves."""
    if len(f_inner) == 0:
        return 0.0
    leg_v = legvander(_X8, _Q - 1)
    proj = (
        leg_v.T
        * _W8[None, :]
        * (2.0 * np.arange(_Q, dtype=np.float64)[:, None] + 1.0)
        / 2.0
    )
    f3 = f_inner.reshape(-1, _Q, _Q, _Q)
    c1 = np.einsum("ai,lijk->lajk", proj, f3)
    c2 = np.einsum("bj,lajk->labk", proj, c1)
    c3 = np.einsum("ck,labk->labc", proj, c2)
    i_g, j_g, k_g = np.meshgrid(
        np.arange(_Q), np.arange(_Q), np.arange(_Q), indexing="ij"
    )
    tail = (i_g + j_g + k_g) >= 7
    norm_fac = np.sqrt(
        (2.0 / (2.0 * i_g + 1.0))
        * (2.0 / (2.0 * j_g + 1.0))
        * (2.0 / (2.0 * k_g + 1.0))
    )
    tail_l2 = np.sqrt(
        np.sum((c3[:, tail] * norm_fac[tail][None, :]) ** 2, axis=1)
    ) * ((0.5 * h) ** 1.5)
    r_box = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0) * h
    w_box = math.sqrt(r_box / (4.0 * math.pi))
    return float(np.max(w_box * tail_l2))
