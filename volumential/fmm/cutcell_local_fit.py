# SPDX-License-Identifier: MIT
"""Curved-cell local polynomial extension, lender rule, panel splitting, and adaptive
trees.

Implements a modular 3D cut-cell source-extension and boundary-discretization
framework for the 3D Laplace volume potential and Dirichlet boundary value
problem :math:`-\\Delta \\phi = f` in :math:`\\Omega`, :math:`\\phi = b` on
:math:`\\partial\\Omega`, written as :math:`\\phi = V[F] + D[\\mu]` with
:math:`V` the Newton potential :math:`1 / (4\\pi r)` and :math:`D[1] = -1`
inside :math:`\\Omega`:

1. **Rounding-aware nearest boundary foot search**
   (:class:`ParametricSurface3D`, :class:`FootSearchResult`):
   parametric star-shaped (6-chart gnomonic cube-face) and doubly periodic
   Fourier surfaces with analytical first and second derivatives, exact
   floating-point position rounding bounds :math:`\\eta_x`, rounding-aware
   Newton acceptance slack
   :math:`\\varepsilon = 2.02[2\\eta_x s + \\eta_x^2 + 6 u (s + \\eta_x)^2]`,
   and second-stage absolute-eigenvalue Hessian recovery whenever the
   tangential sideways miss exceeds :math:`10^{-13}`.
2. **Local cut-leaf least-squares extension and ordinary degree selection**
   (:class:`LocalCutCellExtension`, :class:`CutCellFitRecord`,
   :func:`select_ordinary_leaf_degree`):
   fits total-degree 9, 11, and 12 orthonormalized Legendre polynomials to
   connected interior Gauss--Legendre nodes inside normal-aligned candidate
   boxes selected by noise amplification :math:`S \\le 10` and a 48-direction
   test-function family error :math:`E_{\\text{fam}} \\le 10^{-8}` (enforcing
   the interpolated noise-gain bound :math:`S'(n) \\le 10` for
   :math:`n \\ge 8`).
3. **Tiny-leaf lender rule with borrowing-cell degree selection**
   (:class:`LenderReachData`, :func:`select_lender_and_degree`):
   for cut leaves with volume fraction :math:`v < L_s = 3 \\times 10^{-2}` (or
   without an admissible own fit), evaluates geometry-only reach numbers
   :math:`r_\\ell(K, j)` and :math:`R_n(K, j)` on a read set at the borrowing
   leaf :math:`K` (interior rule points read through the :math:`8^3`-node
   interpolant of :math:`K`, plus near-boundary exterior nodes weighted by
   :math:`(q + \\sqrt{1 + q^2})^{-16}`) and chooses both the neighbor lender
   :math:`j` and the truncation degree :math:`n` *at the borrowing leaf*.
4. **Jump-driven adaptive surface panel splitting and direct misfit test**
   (:class:`FaceJumpIndex`, :class:`SurfacePanelMesh`,
   :func:`adapt_panels_by_face_jumps`, :func:`adapt_panels_by_direct_misfit`):
   refines :math:`16 \\times 16` Gauss--Legendre surface panels where volume
   density jumps across leaf faces cause non-smooth traces on
   :math:`\\partial\\Omega`, supporting the baseline :math:`|\\sin\\beta|`
   weight, the analytical :math:`2\\sin^2\\beta` factor-of-2 constant
   correction, edge-only distance reading on uncrossed faces, and a direct
   :math:`8 \\times 8` extra-point trace misfit alternative.
5. **Fixed-lens edge target evaluation suite**
   (:class:`LensDomain3D`, :func:`draw_lens_target_set`,
   :func:`run_fixed_lens_target_draw_suite`):
   constructs the rotated two-quadric lens with a curved edge and evaluates
   100 random target-point draws on the fixed body, contrasting foot-relative
   evaluation against position-based / height-to-edge-distance ratio
   switching.
6. **Adaptive 2:1 balanced octree local extension**
   (:class:`BalancedOctree3D`, :class:`AdaptiveCutCellExtension`,
   :func:`adaptive_volume_potential_at_points`):
   extends the local fit, node thinning for finer neighbor leaves, interpolated
   noise-gain screening, tiny-leaf lender rule, and jump-driven panel rule to
   face/edge/corner 2:1 balanced adaptive octrees.

References
----------

- M. H. Langston, *An adaptive fast multipole method-based PDE solver in three
  dimensions*, Ph.D. thesis, New York University, 2012.
- C. L. Epstein, F. Fryklund, and S. Jiang, *An accurate and efficient scheme
  for function extensions on smooth domains*, arXiv:2206.11318, 2022.
- F. Fryklund and L. Greengard, *An FMM accelerated Poisson solver for
  complicated geometries in the plane using function extension*, SIAM Journal
  on Scientific Computing 45(6), A3001--A3019, 2023.
- Y. Lipman, D. Cohen-Or, and D. Levin, *Error bounds and optimal neighborhoods
  for MLS approximation*, Eurographics Symposium on Geometry Processing, 2006.
- Direct trace misfit adaptive surface refinement: arXiv:2002.04143 and
  arXiv:2610.26745.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy import linalg as sla
from scipy.ndimage import label as ndimage_label
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.classical_kernels_native import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
)
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
    UNIT_NODES as _UNIT_NODES,
    Q as _Q,
    W as _W8,
    X as _X8,
    tensor_points as _tensor_points,
)
from volumential.tables.identity import identity_cardinal_rows


__all__ = [
    "AdaptiveCutCellExtension",
    "AdaptiveExtensionResult",
    "BalancedOctree3D",
    "BenchmarkSource3D",
    "CutCellBVPResult",
    "CutCellFitRecord",
    "CutPieceGeometry",
    "ExtensionDiagnostics",
    "FaceJumpIndex",
    "FootSearchResult",
    "LenderReachData",
    "LensDomain3D",
    "LensDrawAuditResult",
    "LensTargetSet",
    "LocalCutCellExtension",
    "LocalExtensionResult",
    "PanelRefinementResult",
    "ParametricSurface3D",
    "SurfacePanelMesh",
    "adapt_panels_by_direct_misfit",
    "adapt_panels_by_face_jumps",
    "adaptive_volume_potential_at_points",
    "add_nodal_noise",
    "candidate_box_schedule",
    "compute_cut_piece",
    "compute_panel_jump_indicator",
    "direct_panel_misfit",
    "draw_lens_target_set",
    "eval_legendre_product_basis",
    "make_benchmark_body",
    "make_benchmark_source",
    "position_rounding_slack",
    "run_fixed_lens_target_draw_suite",
    "select_lender_and_degree",
    "select_ordinary_leaf_degree",
    "solve_adaptive_cutcell_laplace_bvp",
    "solve_cutcell_laplace_bvp",
]


# ---------------------------------------------------------------------------
# Section 1: Constants, Legendre product basis, and nodal interpolation
# ---------------------------------------------------------------------------

_UNIT_ROUNDING = 2.0**-53
_DEFAULT_SIDEWAYS_MISS_LIMIT = 1.0e-13
_FIT_TOLERANCE = 1.0e-8
_MAX_NOISE_GAIN = 10.0
_MIN_FIT_NODES = 240
_MIN_SINGULAR_RATIO = 1.0e-10
_LENDER_SEARCH_LIMIT = 3.0e-2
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


_TEST_DIRECTIONS = _fibonacci_half_sphere(48)


def candidate_box_schedule() -> tuple[tuple[tuple[float, float, float], int], ...]:
    """Return the ordered candidate-box schedule ``((a, b, c), degree)``.

    The first 11 boxes have total degree 9 sorted by volume, followed by 6
    boxes of degree 11 and 1 box of degree 12 sorted by
    ``volume * nb(degree)``.
    """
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
    return tuple([(sides, 9) for sides in deg9_sorted] + higher_sorted)


_CANDIDATE_SCHEDULE = candidate_box_schedule()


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
    return (vx[:, ijk[:, 0]] * vy[:, ijk[:, 1]] * vz[:, ijk[:, 2]]) * norms[None, :]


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
    return (
        interp_1d[0][:, ijk[:, 0]]
        * interp_1d[1][:, ijk[:, 1]]
        * interp_1d[2][:, ijk[:, 2]]
    ) * norms[None, :]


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


# ---------------------------------------------------------------------------
# Section 2: Parametric 3D surfaces, rounding-aware foot search, benchmarks
# ---------------------------------------------------------------------------


def position_rounding_slack(d2: np.ndarray | float, eta_x: float) -> np.ndarray:
    """Return twice the float64 rounding bound on a squared distance ``d2``.

    Implements the rounding-aware Newton acceptance slack

    .. math::

       \\varepsilon = 2.02 \\left[2 \\eta_x s + \\eta_x^2 + 6 u (s +
       \\eta_x)^2\\right],
       \\qquad
       s = \\sqrt{d^2} (1 + 4u) + \\eta_x,
       \\qquad
       u = 2^{-53}.

    Parameters
    ----------
    d2:
        Non-negative squared distance(s).
    eta_x:
        Upper bound on the floating-point rounding error of the computed
        surface point.

    Returns
    -------
    numpy.ndarray
        Acceptance slack array matching ``np.asarray(d2)``.
    """
    d2_arr = np.maximum(np.asarray(d2, dtype=np.float64), 0.0)
    s = np.sqrt(d2_arr) * (1.0 + 4.0 * _UNIT_ROUNDING) + float(eta_x)
    return 2.02 * (
        2.0 * eta_x * s + eta_x * eta_x + 6.0 * _UNIT_ROUNDING * (s + eta_x) ** 2
    )


@dataclass(frozen=True)
class FootSearchResult:
    """Result of nearest-boundary foot-point projection for a batch of points."""

    #: Signed depth (positive inside the body, negative outside), shape ``(m,)``.
    depth: np.ndarray
    #: Nearest boundary foot points, shape ``(m, 3)``.
    foot: np.ndarray
    #: Outward unit surface normals at the foot points, shape ``(m, 3)``.
    normal: np.ndarray
    #: Chart index for each foot point, shape ``(m,)``.
    chart: np.ndarray
    #: Chart parameters ``(u, v)`` for each foot point, shape ``(m, 2)``.
    params: np.ndarray
    #: Tangential sideways miss ``||(x - foot) - ((x - foot).n) n||_2``, shape
    #: ``(m,)``.
    sideways_miss: np.ndarray
    #: Solver status (0 primary Newton converged, 1 recovered, 2 flagged).
    status: np.ndarray
    #: Maximum sideways miss over the batch.
    max_miss: float
    #: Count of points with status == 2 (miss above threshold).
    n_flagged: int


class ParametricSurface3D:
    """Closed smooth 3D surface defined by explicit parametric charts.

    Supports two smooth chart families:

    - ``kind="star"``: star-shaped surface
      :math:`x = c + M r(\\omega) \\omega` for :math:`\\omega \\in S^2` on six
      gnomonic cube-face charts :math:`(u, v) \\in [-\\pi/4, \\pi/4]^2`, with
      polynomial radial profile :math:`r(\\omega) = \\sum_i c_i \\omega_x^{e_1}
      \\omega_y^{e_2} \\omega_z^{e_3}`.
    - ``kind="fourier"``: doubly periodic torus-like surface on one chart
      :math:`(u, v) \\in [0, 2\\pi)^2` given by a finite 2D trigonometric sum.
    """

    def __init__(
        self,
        *,
        kind: Literal["star", "fourier"],
        name: str = "",
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        linear_map: np.ndarray | None = None,
        exponents: np.ndarray | None = None,
        coefficients: np.ndarray | None = None,
        fourier_coeffs: np.ndarray | None = None,
    ) -> None:
        self.kind: Literal["star", "fourier"] = kind
        self.name = name
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.linear_map = (
            np.eye(3, dtype=np.float64)
            if linear_map is None
            else np.asarray(linear_map, dtype=np.float64).reshape(3, 3)
        )
        self._linear_map_inv = np.linalg.inv(self.linear_map)
        self._active_fourier_modes: list[
            tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        if kind == "star":
            if exponents is None or coefficients is None:
                raise ValueError("star surface requires exponents and coefficients")
            self.exponents = np.asarray(exponents, dtype=np.int64).reshape(-1, 3)
            self.coefficients = np.asarray(coefficients, dtype=np.float64).reshape(
                -1
            )
            self.fourier_coeffs = np.zeros((1, 1, 4, 3), dtype=np.float64)
            self.n_charts = 6
            self.param_domain = (-0.25 * math.pi, 0.25 * math.pi)
        elif kind == "fourier":
            if fourier_coeffs is None:
                raise ValueError("fourier surface requires fourier_coeffs")
            self.fourier_coeffs = np.asarray(fourier_coeffs, dtype=np.float64)
            for m in range(self.fourier_coeffs.shape[0]):
                for n in range(self.fourier_coeffs.shape[1]):
                    blk = self.fourier_coeffs[m, n]
                    if np.any(blk):
                        self._active_fourier_modes.append(
                            (
                                m,
                                n,
                                blk[0].copy(),
                                blk[1].copy(),
                                blk[2].copy(),
                                blk[3].copy(),
                            )
                        )
            self.exponents = np.zeros((1, 3), dtype=np.int64)
            self.coefficients = np.ones(1, dtype=np.float64)
            self.n_charts = 1
            self.param_domain = (0.0, 2.0 * math.pi)
        else:
            raise ValueError(f"unsupported surface kind {kind!r}")

        self.orientation_sign = 1.0
        self._chart_lengths: np.ndarray | None = None
        self._sample_points: np.ndarray | None = None
        self._sample_charts: np.ndarray | None = None
        self._sample_params: np.ndarray | None = None
        self._sample_tree: cKDTree | None = None
        self._sample_spacing: float = math.inf

        # Calibrate outward normal orientation and compute volume/area
        init_mesh = self.build_base_panels(panel_side=0.18, order=6)
        signed_vol = float(
            np.sum(
                np.sum(init_mesh.nodes * init_mesh.normals, axis=2)
                * init_mesh.weights
            )
            / 3.0
        )
        if signed_vol < 0.0:
            self.orientation_sign = -1.0
        self.volume = abs(signed_vol)
        self.area = float(np.sum(init_mesh.weights))
        self.max_abs_coord = float(np.max(np.abs(init_mesh.nodes)))

    @classmethod
    def from_star(
        cls,
        exponents: Sequence[Sequence[int]],
        coefficients: Sequence[float],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        linear_map: np.ndarray | None = None,
        *,
        name: str = "",
    ) -> ParametricSurface3D:
        """Construct a star-shaped parametric surface."""
        return cls(
            kind="star",
            name=name,
            center=center,
            linear_map=linear_map,
            exponents=np.asarray(exponents, dtype=np.int64),
            coefficients=np.asarray(coefficients, dtype=np.float64),
        )

    @classmethod
    def from_fourier_modes(
        cls,
        modes: Sequence[tuple[int, int, Sequence[float], Sequence[float]]],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        scale: float = 1.0,
        rotation: np.ndarray | None = None,
        *,
        name: str = "",
    ) -> ParametricSurface3D:
        """Build a doubly periodic Fourier surface from ``(m, n, C, S)`` modes."""
        norm_modes: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for m_in, n_in, c_vec, s_vec in modes:
            c_arr = np.asarray(c_vec, dtype=np.float64)
            s_arr = np.asarray(s_vec, dtype=np.float64)
            m_val, n_val = int(m_in), int(n_in)
            if m_val < 0:
                m_val, n_val, s_arr = -m_val, -n_val, -s_arr
            norm_modes.append((m_val, n_val, c_arr, s_arr))
        max_m = max(item[0] for item in norm_modes)
        max_n = max(abs(item[1]) for item in norm_modes)
        coeffs = np.zeros((max_m + 1, max_n + 1, 4, 3), dtype=np.float64)
        for m, n, c_arr, s_arr in norm_modes:
            sgn = 1.0 if n >= 0 else -1.0
            n_abs = abs(n)
            coeffs[m, n_abs, 0] += c_arr
            coeffs[m, n_abs, 3] -= sgn * c_arr
            coeffs[m, n_abs, 2] += s_arr
            coeffs[m, n_abs, 1] += sgn * s_arr
        coeffs[0, :, 2:] = 0.0
        coeffs[:, 0, 1] = 0.0
        coeffs[:, 0, 3] = 0.0
        rot = (
            np.eye(3, dtype=np.float64)
            if rotation is None
            else np.asarray(rotation, dtype=np.float64)
        )
        coeffs = np.ascontiguousarray(float(scale) * (coeffs @ rot.T))
        return cls(
            kind="fourier",
            name=name,
            center=center,
            fourier_coeffs=coeffs,
        )

    @classmethod
    def from_torus_shape_modes(
        cls,
        shape_modes: dict[tuple[int, int], float],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        scale: float = 1.0,
        rotation: np.ndarray | None = None,
        *,
        name: str = "",
    ) -> ParametricSurface3D:
        """Construct a wavy torus / stellarator surface (Epstein--Fryklund--Jiang eq.
        4.12).
        """
        modes: list[
            tuple[int, int, tuple[float, float, float], tuple[float, float, float]]
        ] = []
        for (i_idx, j_idx), val in shape_modes.items():
            modes.append(
                (1 - i_idx, j_idx + 1, (val / 2.0, 0.0, 0.0), (0.0, val / 2.0, 0.0))
            )
            modes.append(
                (1 - i_idx, j_idx - 1, (val / 2.0, 0.0, 0.0), (0.0, -val / 2.0, 0.0))
            )
            modes.append((1 - i_idx, j_idx, (0.0, 0.0, 0.0), (0.0, 0.0, val)))
        return cls.from_fourier_modes(
            modes, center=center, scale=scale, rotation=rotation, name=name
        )

    def position_rounding_bound(self, u_max: float) -> float:
        """Return float64 rounding bound :math:`\\eta_x` for ``eval_jet``."""
        if self.kind == "fourier":
            p_arr = self.fourier_coeffs
            nm, nn = p_arr.shape[0], p_arr.shape[1]
            sq_sum = 0.0
            for k in range(3):
                active = np.any(p_arr != 0.0, axis=(2, 3))
                z = np.sum(np.abs(p_arr[:, :, :, k]), axis=2)
                m_grid = np.arange(nm, dtype=np.float64)[:, None]
                n_grid = np.arange(nn, dtype=np.float64)[None, :]
                nt = int(np.sum(active))
                a_sum = float(np.sum(np.where(active, z, 0.0)))
                b_sum = float(
                    np.sum(
                        np.where(active, z * (6.0 + u_max * (m_grid + n_grid)), 0.0)
                    )
                )
                sq_sum += (
                    b_sum + nt * a_sum + a_sum + abs(float(self.center[k]))
                ) ** 2
            return 1.001 * _UNIT_ROUNDING * math.sqrt(sq_sum)

        r_sum = float(np.sum(np.abs(self.coefficients)))
        if len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0:
            q_sum = 0.0
        else:
            deg_sum = self.exponents.sum(axis=1).astype(np.float64)
            q_sum = float(
                np.sum(
                    np.abs(self.coefficients)
                    * (9.5 * deg_sum + 3.0 + float(len(self.coefficients)))
                )
            )
        abs_m = np.abs(self.linear_map)
        m_bound = math.sqrt(
            float(np.max(abs_m.sum(axis=1))) * float(np.max(abs_m.sum(axis=0)))
        )
        c_norm = float(np.linalg.norm(self.center))
        return (
            1.001
            * _UNIT_ROUNDING
            * (m_bound * (q_sum + 15.2 * r_sum) + m_bound * r_sum + c_norm)
        )

    def eval_jet(
        self,
        charts: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
    ) -> np.ndarray:
        """Evaluate surface position and first/second derivatives ``(m, 6, 3)``.

        Returns ``J[:, 0..5, :] = [X, X_u, X_v, X_uu, X_uv, X_vv]``.
        """
        ch = np.asarray(charts, dtype=np.int64).reshape(-1)
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
        n_pts = len(u_arr)
        jet = np.zeros((n_pts, 6, 3), dtype=np.float64)
        if n_pts == 0:
            return jet

        if self.kind == "fourier":
            p_arr = self.fourier_coeffs
            nm, nn = p_arr.shape[0], p_arr.shape[1]
            m_idx = np.arange(nm, dtype=np.float64)
            n_idx = np.arange(nn, dtype=np.float64)
            mu = u_arr[:, None] * m_idx[None, :]
            nv = v_arr[:, None] * n_idx[None, :]
            cm, sm = np.cos(mu), np.sin(mu)
            cn, sn = np.cos(nv), np.sin(nv)
            for m, n, a_c, b_c, g_c, d_c in self._active_fourier_modes:
                c_m, s_m = cm[:, m : m + 1], sm[:, m : m + 1]
                c_n, s_n = cn[:, n : n + 1], sn[:, n : n + 1]
                p_val = a_c * c_m + g_c * s_m
                q_val = b_c * c_m + d_c * s_m
                pu = m * (g_c * c_m - a_c * s_m)
                qu = m * (d_c * c_m - b_c * s_m)
                jet[:, 0, :] += p_val * c_n + q_val * s_n
                jet[:, 1, :] += pu * c_n + qu * s_n
                jet[:, 2, :] += n * (q_val * c_n - p_val * s_n)
                jet[:, 3, :] -= (m * m) * (p_val * c_n + q_val * s_n)
                jet[:, 4, :] += n * (qu * c_n - pu * s_n)
                jet[:, 5, :] -= (n * n) * (p_val * c_n + q_val * s_n)
            jet[:, 0, :] += self.center[None, :]
            return jet

        # Star-shaped surface on 6 gnomonic cube-face charts
        a = np.tan(u_arr)
        b = np.tan(v_arr)
        a1 = 1.0 + a * a
        b1 = 1.0 + b * b
        a2 = 2.0 * a * a1
        b2 = 2.0 * b * b1
        qi = 1.0 / np.sqrt(1.0 + a * a + b * b)
        q3 = qi * qi * qi
        q5 = q3 * qi * qi

        frames = _CUBE_FACE_FRAMES[ch]  # (n_pts, 3, 3)
        e1 = frames[:, :, 0]
        e2 = frames[:, :, 1]
        e3 = frames[:, :, 2]
        p_vec = a[:, None] * e1 + b[:, None] * e2 + e3
        wa = e1 * qi[:, None] - (a * q3)[:, None] * p_vec
        wb = e2 * qi[:, None] - (b * q3)[:, None] * p_vec
        waa = (
            (-2.0 * a * q3)[:, None] * e1
            - q3[:, None] * p_vec
            + (3.0 * a * a * q5)[:, None] * p_vec
        )
        wbb = (
            (-2.0 * b * q3)[:, None] * e2
            - q3[:, None] * p_vec
            + (3.0 * b * b * q5)[:, None] * p_vec
        )
        wab = (
            (-b * q3)[:, None] * e1
            - (a * q3)[:, None] * e2
            + (3.0 * a * b * q5)[:, None] * p_vec
        )
        w0 = p_vec * qi[:, None]
        w_u = wa * a1[:, None]
        w_v = wb * b1[:, None]
        w_uu = waa * (a1 * a1)[:, None] + wa * a2[:, None]
        w_uv = wab * (a1 * b1)[:, None]
        w_vv = wbb * (b1 * b1)[:, None] + wb * b2[:, None]

        r = np.zeros(n_pts, dtype=np.float64)
        grad_r = np.zeros((n_pts, 3), dtype=np.float64)
        hess_r = np.zeros((n_pts, 3, 3), dtype=np.float64)
        if len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0:
            r[:] = self.coefficients[0]
        else:
            max_exp = int(self.exponents.max())
            pows = np.ones((n_pts, 3, max(max_exp + 1, 3)), dtype=np.float64)
            for pw in range(1, max_exp + 1):
                pows[:, :, pw] = pows[:, :, pw - 1] * w0
            for term_idx, coeff in enumerate(self.coefficients):
                ex = self.exponents[term_idx]
                f0 = np.empty((n_pts, 3), dtype=np.float64)
                f1 = np.zeros((n_pts, 3), dtype=np.float64)
                f2 = np.zeros((n_pts, 3), dtype=np.float64)
                for ax in range(3):
                    e = int(ex[ax])
                    f0[:, ax] = pows[:, ax, e]
                    if e > 0:
                        f1[:, ax] = e * pows[:, ax, e - 1]
                    if e > 1:
                        f2[:, ax] = e * (e - 1) * pows[:, ax, e - 2]
                r += coeff * f0[:, 0] * f0[:, 1] * f0[:, 2]
                grad_r[:, 0] += coeff * f1[:, 0] * f0[:, 1] * f0[:, 2]
                grad_r[:, 1] += coeff * f0[:, 0] * f1[:, 1] * f0[:, 2]
                grad_r[:, 2] += coeff * f0[:, 0] * f0[:, 1] * f1[:, 2]
                hess_r[:, 0, 0] += coeff * f2[:, 0] * f0[:, 1] * f0[:, 2]
                hess_r[:, 1, 1] += coeff * f0[:, 0] * f2[:, 1] * f0[:, 2]
                hess_r[:, 2, 2] += coeff * f0[:, 0] * f0[:, 1] * f2[:, 2]
                h01 = coeff * f1[:, 0] * f1[:, 1] * f0[:, 2]
                h02 = coeff * f1[:, 0] * f0[:, 1] * f1[:, 2]
                h12 = coeff * f0[:, 0] * f1[:, 1] * f1[:, 2]
                hess_r[:, 0, 1] += h01
                hess_r[:, 1, 0] += h01
                hess_r[:, 0, 2] += h02
                hess_r[:, 2, 0] += h02
                hess_r[:, 1, 2] += h12
                hess_r[:, 2, 1] += h12

        ru = np.sum(grad_r * w_u, axis=1)
        rv = np.sum(grad_r * w_v, axis=1)
        ruu = np.sum(grad_r * w_uu, axis=1) + np.einsum(
            "ni,nij,nj->n", w_u, hess_r, w_u
        )
        ruv = np.sum(grad_r * w_uv, axis=1) + np.einsum(
            "ni,nij,nj->n", w_u, hess_r, w_v
        )
        rvv = np.sum(grad_r * w_vv, axis=1) + np.einsum(
            "ni,nij,nj->n", w_v, hess_r, w_v
        )

        y_jet = np.empty((n_pts, 6, 3), dtype=np.float64)
        y_jet[:, 0, :] = r[:, None] * w0
        y_jet[:, 1, :] = ru[:, None] * w0 + r[:, None] * w_u
        y_jet[:, 2, :] = rv[:, None] * w0 + r[:, None] * w_v
        y_jet[:, 3, :] = (
            ruu[:, None] * w0 + 2.0 * ru[:, None] * w_u + r[:, None] * w_uu
        )
        y_jet[:, 4, :] = (
            ruv[:, None] * w0
            + ru[:, None] * w_v
            + rv[:, None] * w_u
            + r[:, None] * w_uv
        )
        y_jet[:, 5, :] = (
            rvv[:, None] * w0 + 2.0 * rv[:, None] * w_v + r[:, None] * w_vv
        )

        jet = y_jet @ self.linear_map.T
        jet[:, 0, :] += self.center[None, :]
        return jet

    def eval_normals_and_area(
        self, jet: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute outward unit normals and surface area elements from *jet*."""
        cross = self.orientation_sign * np.cross(jet[:, 1, :], jet[:, 2, :])
        area = np.linalg.norm(cross, axis=1)
        return cross / np.maximum(area[:, None], 1.0e-300), area

    def shape_operator(
        self, chart: int, u: float, v: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the 3x3 shape operator (positive for a sphere) and unit normal."""
        jet = self.eval_jet(
            np.array([chart], dtype=np.int64),
            np.array([u], dtype=np.float64),
            np.array([v], dtype=np.float64),
        )[0]
        n_vec, _ = self.eval_normals_and_area(jet[None, :, :])
        normal = n_vec[0]
        first = np.array(
            [
                [float(jet[1] @ jet[1]), float(jet[1] @ jet[2])],
                [float(jet[1] @ jet[2]), float(jet[2] @ jet[2])],
            ],
            dtype=np.float64,
        )
        second = -np.array(
            [
                [float(jet[3] @ normal), float(jet[4] @ normal)],
                [float(jet[4] @ normal), float(jet[5] @ normal)],
            ],
            dtype=np.float64,
        )
        tang = np.stack([jet[1], jet[2]], axis=1) @ np.linalg.inv(first)
        return tang @ second @ tang.T, normal

    def _rechart_star(
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Re-express star-surface parameters on the cube face holding each
        direction.
        """
        a = np.tan(u)
        b = np.tan(v)
        frames = _CUBE_FACE_FRAMES[charts]
        q_vec = (
            a[:, None] * frames[:, :, 0]
            + b[:, None] * frames[:, :, 1]
            + frames[:, :, 2]
        )
        dots = q_vec @ _CUBE_FACE_FRAMES[:, :, 2].T  # (m, 6)
        new_ch = np.argmax(dots, axis=1).astype(np.int64)
        z = dots[np.arange(len(charts)), new_ch]
        new_frames = _CUBE_FACE_FRAMES[new_ch]
        new_u = np.arctan(np.sum(q_vec * new_frames[:, :, 0], axis=1) / z)
        new_v = np.arctan(np.sum(q_vec * new_frames[:, :, 1], axis=1) / z)
        return new_ch, new_u, new_v

    def ensure_samples(self, spacing: float) -> None:
        """Build a surface sample cloud with maximum spacing at most *spacing*."""
        if self._sample_tree is not None and self._sample_spacing <= spacing * 1.001:
            return
        a, b = self.param_domain
        probe = a + (b - a) * (np.arange(32, dtype=np.float64) + 0.5) / 32.0
        pu, pv = np.meshgrid(probe, probe, indexing="ij")
        pu_f, pv_f = pu.ravel(), pv.ravel()
        all_u: list[np.ndarray] = []
        all_c: list[np.ndarray] = []
        for ch in range(self.n_charts):
            jet = self.eval_jet(np.full(len(pu_f), ch, dtype=np.int64), pu_f, pv_f)
            max_lu = float(np.max(np.linalg.norm(jet[:, 1, :], axis=1)))
            max_lv = float(np.max(np.linalg.norm(jet[:, 2, :], axis=1)))
            nu = max(
                4,
                math.ceil((b - a) * max_lu / spacing) + int(self.kind == "star"),
            )
            nv = max(
                4,
                math.ceil((b - a) * max_lv / spacing) + int(self.kind == "star"),
            )
            if self.kind == "fourier":
                uu = a + (b - a) * np.arange(nu, dtype=np.float64) / float(nu)
                vv = a + (b - a) * np.arange(nv, dtype=np.float64) / float(nv)
            else:
                uu = np.linspace(a, b, nu)
                vv = np.linspace(a, b, nv)
            gu, gv = np.meshgrid(uu, vv, indexing="ij")
            all_u.append(np.stack([gu.ravel(), gv.ravel()], axis=1))
            all_c.append(np.full(nu * nv, ch, dtype=np.int64))
        self._sample_params = np.concatenate(all_u, axis=0)
        self._sample_charts = np.concatenate(all_c, axis=0)
        jet_s = self.eval_jet(
            self._sample_charts,
            self._sample_params[:, 0],
            self._sample_params[:, 1],
        )
        self._sample_points = jet_s[:, 0, :].copy()
        self._sample_tree = cKDTree(self._sample_points)
        self._sample_spacing = float(spacing)

    def _newton_batch(
        self,
        points: np.ndarray,
        charts: np.ndarray,
        u_init: np.ndarray,
        v_init: np.ndarray,
        *,
        max_iter: int = 60,
        use_rounding_slack: bool = True,
        abs_eigenvalue_step: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run vectorized Newton / absolute-eigenvalue foot search on a batch."""
        x = np.asarray(points, dtype=np.float64)
        ch = np.asarray(charts, dtype=np.int64).copy()
        u = np.asarray(u_init, dtype=np.float64).copy()
        v = np.asarray(v_init, dtype=np.float64).copy()
        m = len(x)
        if m == 0:
            return u, v, np.zeros((0, 6, 3), dtype=np.float64)

        jet = self.eval_jet(ch, u, v)
        diff = x - jet[:, 0, :]
        d2 = np.sum(diff * diff, axis=1)
        active = np.ones(m, dtype=bool)
        c_norm = float(np.linalg.norm(self.center))

        for _ in range(max_iter):
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                break
            r = x[idx] - jet[idx, 0, :]
            xu = jet[idx, 1, :]
            xv = jet[idx, 2, :]
            xuu = jet[idx, 3, :]
            xuv = jet[idx, 4, :]
            xvv = jet[idx, 5, :]

            g1 = np.sum(r * xu, axis=1)
            g2 = np.sum(r * xv, axis=1)
            e11 = np.sum(xu * xu, axis=1)
            e12 = np.sum(xu * xv, axis=1)
            e22 = np.sum(xv * xv, axis=1)
            a11 = e11 - np.sum(r * xuu, axis=1)
            a12 = e12 - np.sum(r * xuv, axis=1)
            a22 = e22 - np.sum(r * xvv, axis=1)
            det = a11 * a22 - a12 * a12
            det_e = np.maximum(e11 * e22 - e12 * e12, 1.0e-300)

            if not abs_eigenvalue_step:
                good = (a11 > 0.0) & (det > 1.0e-3 * det_e)
                h11 = np.where(good, a11, e11)
                h12 = np.where(good, a12, e12)
                h22 = np.where(good, a22, e22)
                hdet = np.where(good, det, det_e)
                du = (h22 * g1 - h12 * g2) / hdet
                dv = (h11 * g2 - h12 * g1) / hdet
            else:
                l1 = np.sqrt(np.maximum(e11, 1.0e-300))
                l2 = e12 / l1
                l3 = np.sqrt(np.maximum(e22 - l2 * l2, 1.0e-300))
                b11 = a11 / e11
                b12 = (a12 / l1 - b11 * l2) / l3
                b22 = (a22 - 2.0 * l2 * a12 / l1 + l2 * l2 * b11) / (l3 * l3)
                th = 0.5 * np.arctan2(2.0 * b12, b11 - b22)
                cq, sq = np.cos(th), np.sin(th)
                la = b11 * cq * cq + 2.0 * b12 * cq * sq + b22 * sq * sq
                lb = b11 * sq * sq - 2.0 * b12 * cq * sq + b22 * cq * cq
                y1 = g1 / l1
                y2 = (g2 - l2 * y1) / l3
                z1 = (cq * y1 + sq * y2) / np.maximum(np.abs(la), 1.0e-9)
                z2 = (cq * y2 - sq * y1) / np.maximum(np.abs(lb), 1.0e-9)
                w1 = cq * z1 - sq * z2
                w2 = sq * z1 + cq * z2
                dv = w2 / l3
                du = (w1 - l2 * dv) / l1

            step_sz = np.sqrt(du * du * e11 + dv * dv * e22)
            small = step_sz < 1.0e-15
            if small.any():
                active[idx[small]] = False
                keep = ~small
                idx = idx[keep]
                if len(idx) == 0:
                    break
                du, dv, step_sz = du[keep], dv[keep], step_sz[keep]

            if abs_eigenvalue_step:
                t_step = np.minimum(
                    1.0,
                    0.4 / np.maximum(np.maximum(np.abs(du), np.abs(dv)), 1.0e-300),
                )
            else:
                t_step = np.ones(len(idx), dtype=np.float64)

            accepted = np.zeros(len(idx), dtype=bool)
            cand_u = u[idx].copy()
            cand_v = v[idx].copy()
            cand_jet = jet[idx].copy()
            cand_d2 = d2[idx].copy()
            eps_cached = np.full(len(idx), -1.0, dtype=np.float64)

            for _ls in range(30):
                rem = np.flatnonzero(~accepted)
                if len(rem) == 0:
                    break
                g_idx = idx[rem]
                tu = u[g_idx] + t_step[rem] * du[rem]
                tv = v[g_idx] + t_step[rem] * dv[rem]
                t_jet = self.eval_jet(ch[g_idx], tu, tv)
                t_diff = x[g_idx] - t_jet[:, 0, :]
                q2 = np.sum(t_diff * t_diff, axis=1)
                d2_old = d2[g_idx]

                if use_rounding_slack:
                    ok = q2 <= d2_old
                    need_slack = ~ok
                    if need_slack.any():
                        ns_local = np.flatnonzero(need_slack)
                        ns_rem = rem[ns_local]
                        uncomp = eps_cached[ns_rem] < 0.0
                        if uncomp.any():
                            u_max_val = float(
                                np.max(
                                    np.maximum(
                                        np.abs(u[g_idx[ns_local]]),
                                        np.abs(v[g_idx[ns_local]]),
                                    )
                                    + np.maximum(
                                        np.abs(du[ns_rem]), np.abs(dv[ns_rem])
                                    )
                                )
                            )
                            # Fast lower bound before full eta_x bound
                            x_norm = np.linalg.norm(t_jet[ns_local, 0, :], axis=1)
                            lo_eta = _UNIT_ROUNDING * (8.0 * x_norm - 7.0 * c_norm)
                            fast_ok = (lo_eta > 0.0) & (
                                q2[ns_local]
                                <= d2_old[ns_local]
                                + position_rounding_slack(
                                    d2_old[ns_local],
                                    float(np.max(np.maximum(lo_eta, 0.0))),
                                )
                            )
                            eta_full = self.position_rounding_bound(u_max_val)
                            eps_vals = position_rounding_slack(
                                d2_old[ns_local], eta_full
                            )
                            eps_cached[ns_rem] = eps_vals
                            ok[ns_local] = fast_ok | (
                                q2[ns_local] <= d2_old[ns_local] + eps_vals
                            )
                        else:
                            ok[ns_local] = (
                                q2[ns_local] <= d2_old[ns_local] + eps_cached[ns_rem]
                            )
                else:
                    # Legacy fragile test (Section 7.1 fault) for direct fault/cure
                    # tests
                    ok = q2 <= d2_old * (1.0 + 1.0e-13) + 1.0e-31

                if ok.any():
                    ok_rem = rem[ok]
                    accepted[ok_rem] = True
                    cand_u[ok_rem] = tu[ok]
                    cand_v[ok_rem] = tv[ok]
                    cand_jet[ok_rem] = t_jet[ok]
                    cand_d2[ok_rem] = q2[ok]
                t_step[rem[~ok]] *= 0.5

            if (~accepted).any():
                active[idx[~accepted]] = False
            if accepted.any():
                acc_idx = idx[accepted]
                u[acc_idx] = cand_u[accepted]
                v[acc_idx] = cand_v[accepted]
                jet[acc_idx] = cand_jet[accepted]
                d2[acc_idx] = cand_d2[accepted]
                done = (t_step[accepted] * step_sz[accepted]) < 3.0e-15
                if done.any():
                    active[acc_idx[done]] = False

        return u, v, jet

    def find_foot_points(
        self,
        points: np.ndarray,
        *,
        sample_spacing: float = 0.05,
        tol_miss: float = _DEFAULT_SIDEWAYS_MISS_LIMIT,
        use_rounding_slack: bool = True,
        enable_saddle_recovery: bool = True,
    ) -> FootSearchResult:
        """Project *points* onto the nearest boundary foot point with sideways-miss
        audit.

        Parameters
        ----------
        points:
            Query coordinates of shape ``(m, 3)``.
        sample_spacing:
            Maximum spacing of the seed sample cloud used to initialize Newton.
        tol_miss:
            Tangential sideways-miss threshold (default ``1e-13``).
        use_rounding_slack:
            If ``True`` (default), use the rounding-aware acceptance test of
            :func:`position_rounding_slack`; if ``False``, use the legacy
            ``q_new <= q_old * (1 + 1e-13) + 1e-31`` test (for fault tests).
        enable_saddle_recovery:
            If ``True`` (default), run second-stage absolute-eigenvalue Newton
            iterations on any point whose sideways miss exceeds *tol_miss*.

        Returns
        -------
        FootSearchResult
            Signed depths (positive inside), foot coordinates, outward normals,
            chart parameters, sideways misses, and convergence status flags.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        m = len(pts)
        if m == 0:
            return FootSearchResult(
                depth=np.zeros(0, dtype=np.float64),
                foot=np.zeros((0, 3), dtype=np.float64),
                normal=np.zeros((0, 3), dtype=np.float64),
                chart=np.zeros(0, dtype=np.int64),
                params=np.zeros((0, 2), dtype=np.float64),
                sideways_miss=np.zeros(0, dtype=np.float64),
                status=np.zeros(0, dtype=np.int8),
                max_miss=0.0,
                n_flagged=0,
            )

        self.ensure_samples(sample_spacing)
        assert self._sample_tree is not None
        assert self._sample_charts is not None
        assert self._sample_params is not None

        _, nearest = self._sample_tree.query(pts)
        ch = self._sample_charts[nearest].copy()
        u0 = self._sample_params[nearest, 0].copy()
        v0 = self._sample_params[nearest, 1].copy()

        u, v, jet = self._newton_batch(
            pts,
            ch,
            u0,
            v0,
            max_iter=60,
            use_rounding_slack=use_rounding_slack,
            abs_eigenvalue_step=False,
        )
        normals, _ = self.eval_normals_and_area(jet)
        r_vec = pts - jet[:, 0, :]
        signed_out = np.sum(r_vec * normals, axis=1)
        depth = -signed_out
        miss = np.linalg.norm(r_vec - signed_out[:, None] * normals, axis=1)
        status = np.zeros(m, dtype=np.int8)

        bad = np.flatnonzero(miss > tol_miss)
        if len(bad) > 0 and enable_saddle_recovery:
            b_ch = ch[bad].copy()
            b_u = u0[bad].copy()
            b_v = v0[bad].copy()
            b_pts = pts[bad]
            still = np.arange(len(bad))
            for _round in range(8):
                if len(still) == 0:
                    break
                bu, bv, bjet = self._newton_batch(
                    b_pts[still],
                    b_ch[still],
                    b_u[still],
                    b_v[still],
                    max_iter=25,
                    use_rounding_slack=use_rounding_slack,
                    abs_eigenvalue_step=True,
                )
                bn, _ = self.eval_normals_and_area(bjet)
                br = b_pts[still] - bjet[:, 0, :]
                bs = np.sum(br * bn, axis=1)
                bm = np.linalg.norm(br - bs[:, None] * bn, axis=1)

                fixed = bm <= tol_miss
                if fixed.any():
                    g_fix = bad[still[fixed]]
                    ch[g_fix] = b_ch[still[fixed]]
                    u[g_fix] = bu[fixed]
                    v[g_fix] = bv[fixed]
                    jet[g_fix] = bjet[fixed]
                    normals[g_fix] = bn[fixed]
                    depth[g_fix] = -bs[fixed]
                    miss[g_fix] = bm[fixed]
                    status[g_fix] = 1

                rem_local = ~fixed
                b_u[still[rem_local]] = bu[rem_local]
                b_v[still[rem_local]] = bv[rem_local]
                still = still[rem_local]
                if len(still) > 0 and self.kind == "star":
                    out_chart = (
                        np.maximum(np.abs(b_u[still]), np.abs(b_v[still])) > 0.8
                    )
                    if out_chart.any():
                        rc_idx = still[out_chart]
                        rc_ch, rc_u, rc_v = self._rechart_star(
                            b_ch[rc_idx], b_u[rc_idx], b_v[rc_idx]
                        )
                        b_ch[rc_idx] = rc_ch
                        b_u[rc_idx] = rc_u
                        b_v[rc_idx] = rc_v

            if len(still) > 0:
                g_rem = bad[still]
                status[g_rem] = 2
        elif len(bad) > 0:
            status[bad] = 2

        return FootSearchResult(
            depth=depth,
            foot=jet[:, 0, :].copy(),
            normal=normals,
            chart=ch,
            params=np.stack([u, v], axis=1),
            sideways_miss=miss,
            status=status,
            max_miss=float(np.max(miss)),
            n_flagged=int(np.sum(status == 2)),
        )

    def eval_inside_indicator(
        self, points: np.ndarray, *, sample_spacing: float = 0.05
    ) -> np.ndarray:
        """Return a fast signed inside indicator (``>= 0`` inside, ``< 0`` outside).

        For star-shaped surfaces this uses the exact closed-form radial
        criterion :math:`r(\\omega) - \\|M^{-1}(x - c)\\|_2`; for Fourier
        surfaces it falls back to signed boundary depth.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if len(pts) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.kind == "star":
            y = (pts - self.center[None, :]) @ self._linear_map_inv.T
            rho = np.linalg.norm(y, axis=1)
            safe_rho = np.where(rho > 1.0e-300, rho, 1.0)
            w = y / safe_rho[:, None]
            if len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0:
                r_val = np.full(
                    len(pts), float(self.coefficients[0]), dtype=np.float64
                )
            else:
                r_val = np.zeros(len(pts), dtype=np.float64)
                for coeff, ex in zip(self.coefficients, self.exponents, strict=True):
                    term = np.full(len(pts), float(coeff), dtype=np.float64)
                    for ax in range(3):
                        e = int(ex[ax])
                        if e > 0:
                            term = term * (w[:, ax] ** e)
                    r_val += term
            return np.where(rho > 1.0e-300, r_val - rho, r_val)
        return self.find_foot_points(
            pts, sample_spacing=sample_spacing, enable_saddle_recovery=False
        ).depth

    def signed_depth(
        self, points: np.ndarray, *, sample_spacing: float = 0.05
    ) -> np.ndarray:
        """Return signed depth (positive inside, negative outside) at *points*."""
        return self.find_foot_points(points, sample_spacing=sample_spacing).depth

    def chart_mean_lengths(self, n_sample: int = 40) -> np.ndarray:
        """Return mean parameter-line arc lengths per chart ``(n_charts, 2)``."""
        if self._chart_lengths is not None:
            return self._chart_lengths
        a, b = self.param_domain
        grid = a + (b - a) * (np.arange(n_sample, dtype=np.float64) + 0.5) / float(
            n_sample
        )
        gu, gv = np.meshgrid(grid, grid, indexing="ij")
        gu_f, gv_f = gu.ravel(), gv.ravel()
        lengths = np.zeros((self.n_charts, 2), dtype=np.float64)
        for ch in range(self.n_charts):
            jet = self.eval_jet(np.full(len(gu_f), ch, dtype=np.int64), gu_f, gv_f)
            lengths[ch, 0] = float(np.mean(np.linalg.norm(jet[:, 1, :], axis=1))) * (
                b - a
            )
            lengths[ch, 1] = float(np.mean(np.linalg.norm(jet[:, 2, :], axis=1))) * (
                b - a
            )
        self._chart_lengths = lengths
        return lengths

    def panel_side_lengths(
        self, charts: np.ndarray, boxes: np.ndarray
    ) -> np.ndarray:
        """Return panel side estimates ``L`` over ``7 x 7`` points per panel."""
        g7 = np.linspace(0.0, 1.0, 7)
        gu, gv = np.meshgrid(g7, g7, indexing="ij")
        gu_f, gv_f = gu.ravel(), gv.ravel()
        n_pan = len(charts)
        if n_pan == 0:
            return np.zeros(0, dtype=np.float64)
        du = boxes[:, 1] - boxes[:, 0]
        dv = boxes[:, 3] - boxes[:, 2]
        u_all = (boxes[:, 0:1] + du[:, None] * gu_f[None, :]).ravel()
        v_all = (boxes[:, 2:3] + dv[:, None] * gv_f[None, :]).ravel()
        ch_all = np.repeat(charts, 49)
        jet = self.eval_jet(ch_all, u_all, v_all)
        lu = np.linalg.norm(jet[:, 1, :], axis=1).reshape(n_pan, 49).max(axis=1) * du
        lv = np.linalg.norm(jet[:, 2, :], axis=1).reshape(n_pan, 49).max(axis=1) * dv
        return np.maximum(lu, lv)

    def build_panel_mesh(
        self,
        charts: np.ndarray,
        boxes: np.ndarray,
        order: int = 16,
        levels: np.ndarray | None = None,
    ) -> SurfacePanelMesh:
        """Assemble tensor-product Gauss--Legendre nodes, normals, and weights on
        panels.
        """
        ch = np.asarray(charts, dtype=np.int64).reshape(-1)
        box = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        n_pan = len(ch)
        p = int(order)
        g_1d, w_1d = _cached_leggauss(p)
        gu, gv = np.meshgrid(g_1d, g_1d, indexing="ij")
        wu, wv = np.meshgrid(w_1d, w_1d, indexing="ij")
        gu_f, gv_f = gu.ravel(), gv.ravel()
        w2_f = (wu * wv).ravel()

        hu = 0.5 * (box[:, 1] - box[:, 0])
        hv = 0.5 * (box[:, 3] - box[:, 2])
        u0 = 0.5 * (box[:, 0] + box[:, 1])
        v0 = 0.5 * (box[:, 2] + box[:, 3])

        u_all = (u0[:, None] + hu[:, None] * gu_f[None, :]).ravel()
        v_all = (v0[:, None] + hv[:, None] * gv_f[None, :]).ravel()
        ch_all = np.repeat(ch, p * p)
        jet = self.eval_jet(ch_all, u_all, v_all)
        normals, area = self.eval_normals_and_area(jet)
        nodes = jet[:, 0, :].reshape(n_pan, p * p, 3)
        normals = normals.reshape(n_pan, p * p, 3)
        weights = area.reshape(n_pan, p * p) * (hu * hv)[:, None] * w2_f[None, :]
        sides = self.panel_side_lengths(ch, box)
        lvl = (
            np.zeros(n_pan, dtype=np.int64)
            if levels is None
            else np.asarray(levels, dtype=np.int64).reshape(n_pan)
        )
        return SurfacePanelMesh(
            surface=self,
            charts=ch,
            boxes=box,
            order=p,
            nodes=nodes,
            normals=normals,
            weights=weights,
            side_lengths=sides,
            levels=lvl,
        )

    def build_base_panels(
        self, panel_side: float, order: int = 16
    ) -> SurfacePanelMesh:
        """Build base surface panels of mean side at most *panel_side*."""
        lengths = self.chart_mean_lengths()
        a, b = self.param_domain
        ch_list: list[int] = []
        box_list: list[tuple[float, float, float, float]] = []
        for ch in range(self.n_charts):
            mu = max(2, math.ceil(float(lengths[ch, 0]) / panel_side - 1.0e-9))
            mv = max(2, math.ceil(float(lengths[ch, 1]) / panel_side - 1.0e-9))
            u_edges = np.linspace(a, b, mu + 1)
            v_edges = np.linspace(a, b, mv + 1)
            for i in range(mu):
                for j in range(mv):
                    ch_list.append(ch)
                    box_list.append(
                        (
                            float(u_edges[i]),
                            float(u_edges[i + 1]),
                            float(v_edges[j]),
                            float(v_edges[j + 1]),
                        )
                    )
        return self.build_panel_mesh(
            np.asarray(ch_list, dtype=np.int64),
            np.asarray(box_list, dtype=np.float64),
            order=order,
        )


@dataclass(frozen=True)
class SurfacePanelMesh:
    """Tensor-product Gauss--Legendre panel discretization of a smooth 3D surface."""

    surface: ParametricSurface3D
    charts: np.ndarray
    boxes: np.ndarray
    order: int
    nodes: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    side_lengths: np.ndarray
    levels: np.ndarray

    @property
    def n_panels(self) -> int:
        """Number of surface panels."""
        return len(self.charts)

    @property
    def n_nodes(self) -> int:
        """Total number of quadrature nodes across all panels."""
        return int(self.nodes.shape[0] * self.nodes.shape[1])

    def subdivide(self, split_mask: np.ndarray) -> SurfacePanelMesh:
        """Return a panel mesh with panels where *split_mask* is True quartered."""
        mask = np.asarray(split_mask, dtype=bool).reshape(self.n_panels)
        if not mask.any():
            return self
        keep = ~mask
        ch_parts = [self.charts[keep]]
        box_parts = [self.boxes[keep]]
        lvl_parts = [self.levels[keep]]
        s_ch = self.charts[mask]
        s_box = self.boxes[mask]
        s_lvl = self.levels[mask] + 1
        u_mid = 0.5 * (s_box[:, 0] + s_box[:, 1])
        v_mid = 0.5 * (s_box[:, 2] + s_box[:, 3])
        quarters = (
            (s_box[:, 0], u_mid, s_box[:, 2], v_mid),
            (u_mid, s_box[:, 1], s_box[:, 2], v_mid),
            (s_box[:, 0], u_mid, v_mid, s_box[:, 3]),
            (u_mid, s_box[:, 1], v_mid, s_box[:, 3]),
        )
        for q_bounds in quarters:
            ch_parts.append(s_ch)
            box_parts.append(np.stack(q_bounds, axis=1))
            lvl_parts.append(s_lvl)
        return self.surface.build_panel_mesh(
            np.concatenate(ch_parts, axis=0),
            np.concatenate(box_parts, axis=0),
            order=self.order,
            levels=np.concatenate(lvl_parts, axis=0),
        )


_DEFAULT_OFFSET_CENTER = np.array([0.013, -0.021, 0.034], dtype=np.float64)
_DEFAULT_TORUS_ROTATION = _rotation_matrix((1.0, 2.0, 2.0), 0.7)


def make_benchmark_body(name: str) -> ParametricSurface3D:
    """Create one of the smooth 3D benchmark bodies inside ``[-1, 1]^3``.

    Supported names include ``"offset_ball"``, ``"protruding_sphere_coarse"``,
    ``"protruding_sphere_fine"``, ``"sliver_sphere_a"``, ``"sliver_sphere_b"``,
    ``"sliver_sphere_c"``, ``"rounded_cube_a"``, ``"lobed_star"``,
    ``"asymmetric_cube_a"``, ``"asymmetric_cube_b"``, ``"asymmetric_cube_c"``,
    ``"sliver_cube_d"``, ``"sliver_cube_e"``, ``"oblate_quartic"``,
    ``"rotated_torus"``, ``"wavy_torus"``, and ``"thin_ellipsoid"``.
    """
    key = name.strip().lower()
    if key == "offset_ball":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.9], _DEFAULT_OFFSET_CENTER, name=key
        )
    if key == "protruding_sphere_coarse":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.8775], (0.0, 0.0, 0.0), name=key
        )
    if key == "protruding_sphere_fine":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.87525], (0.0, 0.0, 0.0), name=key
        )
    if key == "sliver_sphere_a":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.87505375], (0.0, 0.0, 0.0), name=key
        )
    if key == "sliver_sphere_b":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.875000125], (0.0, 0.0, 0.0), name=key
        )
    if key == "sliver_sphere_c":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.8749875], (0.0, 0.0, 0.0), name=key
        )
    if key == "rounded_cube_a":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)],
            [1.093875, -0.218775, -0.218775, -0.218775],
            (0.0625, 0.0625, 0.0),
            name=key,
        )
    if key == "lobed_star":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (1, 1, 1), (2, 0, 0), (0, 2, 0), (0, 0, 3)],
            [0.66, 0.3, 0.07, -0.07, 0.05],
            (0.023, -0.031, 0.014),
            linear_map=_rotation_matrix((2.0, 1.0, -1.0), 0.9),
            name=key,
        )
    if key == "asymmetric_cube_a":
        return ParametricSurface3D.from_star(
            [
                (0, 0, 0),
                (4, 0, 0),
                (0, 4, 0),
                (0, 0, 4),
                (3, 0, 0),
                (0, 3, 0),
                (0, 0, 3),
                (1, 1, 1),
            ],
            [
                1.015625,
                -0.2011560625,
                -0.203000625,
                -0.20021875,
                0.0019685625,
                -0.000125625,
                0.00140625,
                0.00375,
            ],
            (0.0625, 0.0625, 0.0625),
            name=key,
        )
    if key == "asymmetric_cube_b":
        return ParametricSurface3D.from_star(
            [
                (0, 0, 0),
                (4, 0, 0),
                (0, 4, 0),
                (0, 0, 4),
                (3, 0, 0),
                (0, 3, 0),
                (0, 0, 3),
                (1, 1, 1),
            ],
            [
                1.065625,
                -0.22089059375,
                -0.1905003125,
                -0.219953125,
                0.00098434375,
                0.0001253125,
                0.000109375,
                0.005,
            ],
            (0.03125, 0.0, 0.03125),
            name=key,
        )
    if key == "asymmetric_cube_c":
        return ParametricSurface3D.from_star(
            [
                (0, 0, 0),
                (4, 0, 0),
                (0, 4, 0),
                (0, 0, 4),
                (3, 0, 0),
                (0, 3, 0),
                (0, 0, 3),
                (1, 1, 1),
            ],
            [
                0.90625,
                -0.18649996875,
                -0.1561253125,
                -0.18553125,
                0.00099996875,
                0.0001253125,
                0.00009375,
                0.00375,
            ],
            (0.03125, 0.0, 0.03125),
            name=key,
        )
    if key == "sliver_cube_d":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)],
            [
                1.0938337892434906,
                -0.21876675784869815,
                -0.21876675784869815,
                -0.21876675784869815,
            ],
            (0.0625, 0.0625, 0.0),
            name=key,
        )
    if key == "sliver_cube_e":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)],
            [1.0941875, -0.2188375, -0.2188375, -0.2188375],
            (0.03125, 0.03125, 0.0),
            name=key,
        )
    if key == "oblate_quartic":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (0, 0, 4)],
            [0.826153906692897, -0.20653847667322425],
            (0.0, 0.0, 0.0),
            name=key,
        )
    if key == "rotated_torus":
        major, minor = 0.62, 0.28
        return ParametricSurface3D.from_fourier_modes(
            [
                (0, 1, (major, 0.0, 0.0), (0.0, major, 0.0)),
                (1, 1, (minor / 2.0, 0.0, 0.0), (0.0, minor / 2.0, 0.0)),
                (1, -1, (minor / 2.0, 0.0, 0.0), (0.0, -minor / 2.0, 0.0)),
                (1, 0, (0.0, 0.0, 0.0), (0.0, 0.0, minor)),
            ],
            center=_DEFAULT_OFFSET_CENTER,
            scale=1.0,
            rotation=_DEFAULT_TORUS_ROTATION,
            name=key,
        )
    if key == "wavy_torus":
        modes = {
            (-1, -1): 0.06,
            (-1, 0): 0.04,
            (0, 0): 1.0,
            (0, 1): 0.07,
            (1, 0): 2.2,
            (2, 0): -0.12,
            (2, 1): -0.20,
        }
        return ParametricSurface3D.from_torus_shape_modes(
            modes,
            center=_DEFAULT_OFFSET_CENTER,
            scale=0.28,
            rotation=_DEFAULT_TORUS_ROTATION,
            name=key,
        )
    if key == "thin_ellipsoid":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)],
            [1.0],
            _DEFAULT_OFFSET_CENTER,
            linear_map=_DEFAULT_TORUS_ROTATION @ np.diag([0.82, 0.56, 0.28]),
            name=key,
        )
    raise ValueError(f"unknown benchmark body {name!r}")


@dataclass(frozen=True)
class BenchmarkSource3D:
    """Manufactured 3D Poisson problem ``-Lap u = f``."""

    name: str
    potential: Callable[[np.ndarray], np.ndarray]
    rhs: Callable[[np.ndarray], np.ndarray]


def make_benchmark_source(
    name: str,
    *,
    wavenumber: float = 12.0,
    peak_center: Sequence[float] = (0.15, -0.1, 0.05),
    peak_width: float = 0.06,
) -> BenchmarkSource3D:
    """Create a manufactured 3D Poisson test source solving ``-Lap u = f``.

    Supported names:

    - ``"modulated_wave"``:
      :math:`u = \\cos(k x \\cdot d_2 + 0.4)(1 + 0.5 \\cos((k/3) x \\cdot e_2))`
      with orthogonal unit vectors :math:`d_2 = (2, -1, 2)/3` and
      :math:`e_2 = (1, 2, 0)/\\sqrt{5}`.
    - ``"wave_plus_pole"``:
      :math:`u = \\cos(k x \\cdot d_1 + 0.4) + 0.5 / |x - (1.3, 1.1, 0.9)|`.
    - ``"bessel_ridge"``:
      sum of four spherical Bessel :math:`j_0(k |x - a_i|)` modes plus the
      rational ridge :math:`0.4 / (1 + (q \\cdot x - 0.2)^2)`.
    - ``"power_wave"``:
      :math:`u = (1.02^2 - |x|^2)^{5/2} \\cos(6 x \\cdot d_3)`.
    - ``"gaussian_peak"``:
      localized Gaussian potential :math:`u = \\exp(-|x - x_0|^2 / (2 \\sigma^2))`
      for adaptive octree tests.
    """
    key = name.strip().lower()
    k = float(wavenumber)

    if key == "modulated_wave":
        d2 = np.array([2.0, -1.0, 2.0], dtype=np.float64) / 3.0
        e2 = np.array([1.0, 2.0, 0.0], dtype=np.float64) / math.sqrt(5.0)

        def u_mod(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            return np.cos(k * (pts @ d2) + 0.4) * (
                1.0 + 0.5 * np.cos((k / 3.0) * (pts @ e2))
            )

        def f_mod(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            return np.cos(k * (pts @ d2) + 0.4) * (
                k * k + (5.0 * k * k / 9.0) * np.cos((k / 3.0) * (pts @ e2))
            )

        return BenchmarkSource3D(name=f"{key}:{k:g}", potential=u_mod, rhs=f_mod)

    if key == "wave_plus_pole":
        d1 = np.array([1.0, 2.0, 2.0], dtype=np.float64) / 3.0
        pole = np.array([1.3, 1.1, 0.9], dtype=np.float64)

        def u_pole(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r = np.linalg.norm(pts - pole, axis=-1)
            return np.cos(k * (pts @ d1) + 0.4) + 0.5 / r

        def f_pole(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            return (k * k) * np.cos(k * (pts @ d1) + 0.4)

        return BenchmarkSource3D(name=f"{key}:{k:g}", potential=u_pole, rhs=f_pole)

    if key == "bessel_ridge":
        centers = (
            (0.7, np.array([0.31, -0.42, 0.55], dtype=np.float64)),
            (-0.5, np.array([-0.9, 0.2, -0.33], dtype=np.float64)),
            (0.9, np.array([0.05, 0.77, -0.61], dtype=np.float64)),
            (0.6, np.array([1.3, 0.4, 0.9], dtype=np.float64)),
        )
        qv = 1.3 * np.array([2.0, -1.0, 2.0], dtype=np.float64) / 3.0

        def _bessel_sum(pts: np.ndarray) -> np.ndarray:
            out = np.zeros(pts.shape[:-1], dtype=np.float64)
            for amp, ctr in centers:
                r = np.linalg.norm(pts - ctr, axis=-1)
                out += amp * np.sinc((k * r) / math.pi)
            return out

        def u_br(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            s = pts @ qv - 0.2
            return _bessel_sum(pts) + 0.4 / (1.0 + s * s)

        def f_br(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            s = pts @ qv - 0.2
            return (k * k) * _bessel_sum(pts) - 0.4 * 1.69 * (6.0 * s * s - 2.0) / (
                (1.0 + s * s) ** 3
            )

        return BenchmarkSource3D(name=f"{key}:{k:g}", potential=u_br, rhs=f_br)

    if key == "power_wave":
        d3 = np.array([1.0, -2.0, 2.0], dtype=np.float64) / 3.0
        alpha = 2.5
        r0_sq = 1.02 * 1.02

        def u_pw(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            p_val = np.maximum(r0_sq - np.sum(pts * pts, axis=-1), 1.0e-30)
            return (p_val**alpha) * np.cos(6.0 * (pts @ d3))

        def f_pw(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r2 = np.sum(pts * pts, axis=-1)
            p_val = np.maximum(r0_sq - r2, 1.0e-30)
            xd = pts @ d3
            c = np.cos(6.0 * xd)
            s = np.sin(6.0 * xd)
            return (
                c
                * (
                    6.0 * alpha * (p_val ** (alpha - 1.0))
                    - 4.0 * alpha * (alpha - 1.0) * r2 * (p_val ** (alpha - 2.0))
                    + 36.0 * (p_val**alpha)
                )
                - 24.0 * alpha * (p_val ** (alpha - 1.0)) * xd * s
            )

        return BenchmarkSource3D(name=key, potential=u_pw, rhs=f_pw)

    if key == "gaussian_peak":
        ctr = np.asarray(peak_center, dtype=np.float64).reshape(3)
        sig = float(peak_width)
        inv_s2 = 1.0 / (sig * sig)

        def u_gauss(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r2 = np.sum((pts - ctr) ** 2, axis=-1)
            return np.exp(-0.5 * r2 * inv_s2)

        def f_gauss(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r2 = np.sum((pts - ctr) ** 2, axis=-1)
            return (3.0 * inv_s2 - r2 * (inv_s2 * inv_s2)) * np.exp(
                -0.5 * r2 * inv_s2
            )

        return BenchmarkSource3D(
            name=f"{key}:{sig:g}", potential=u_gauss, rhs=f_gauss
        )

    raise ValueError(f"unknown benchmark source {name!r}")


def add_nodal_noise(
    f_inside: np.ndarray,
    eps: float,
    seed: int,
) -> np.ndarray:
    """Add i.i.d. Gaussian noise ``eps * max|f_inside| * N(0, 1)`` to interior nodes.

    Uses ``np.random.default_rng(1000 + seed).standard_normal(len(f_inside))``
    to provide reproducible noisy source realizations.
    """
    vals = np.asarray(f_inside, dtype=np.float64)
    if eps <= 0.0 or len(vals) == 0:
        return vals.copy()
    scale = float(eps) * float(np.max(np.abs(vals)))
    rng = np.random.default_rng(1000 + int(seed))
    return vals + scale * rng.standard_normal(vals.shape)


# ---------------------------------------------------------------------------
# Section 3: Cut-leaf piece quadrature, local fit, degree & lender rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CutPieceGeometry:
    """Geometry and quadrature rule of the body intersection ``K = leaf & body``."""

    leaf_lower: np.ndarray
    leaf_h: float
    extent: np.ndarray  # (3, 2)
    reaches: np.ndarray  # (3, 2) bool
    points: np.ndarray  # (nq, 3)
    weights: np.ndarray  # (nq,)
    volume: float
    share: float
    centroid: np.ndarray  # (3,)
    foot: np.ndarray  # (3,)
    normal: np.ndarray  # (3,)
    shape: np.ndarray  # (3, 3)
    w_k: float


def _vectorized_line_intervals(
    depth_fn: Callable[[np.ndarray], np.ndarray],
    lo_i: float,
    hi_i: float,
    axis: int,
    transverse_pts: np.ndarray,
    n_scan: int = 11,
    n_bisect: int = 16,
) -> list[list[tuple[float, float]]]:
    """Find interior intervals ``[a, b]`` along *axis* using safeguarded
    secant-bisection.
    """
    n_rays = len(transverse_pts)
    if n_rays == 0 or hi_i <= lo_i:
        return [[] for _ in range(n_rays)]
    j_ax = (axis + 1) % 3
    k_ax = (axis + 2) % 3
    z_grid = np.linspace(lo_i, hi_i, n_scan)
    pts = np.empty((n_rays, n_scan, 3), dtype=np.float64)
    pts[:, :, axis] = z_grid[None, :]
    pts[:, :, j_ax] = transverse_pts[:, 0:1]
    pts[:, :, k_ax] = transverse_pts[:, 1:2]
    vals = depth_fn(pts.reshape(-1, 3)).reshape(n_rays, n_scan)
    ins = vals >= 0.0

    # Identify all sign-change brackets across all rays
    changes = ins[:, :-1] != ins[:, 1:]
    ray_idx, seg_idx = np.nonzero(changes)
    roots = np.empty(len(ray_idx), dtype=np.float64)
    if len(ray_idx) > 0:
        p_lo = z_grid[seg_idx].copy()
        p_hi = z_grid[seg_idx + 1].copy()
        f_lo = vals[ray_idx, seg_idx].copy()
        f_hi = vals[ray_idx, seg_idx + 1].copy()
        start_in = ins[ray_idx, seg_idx]
        t_j = transverse_pts[ray_idx, 0]
        t_k = transverse_pts[ray_idx, 1]
        probe = np.empty((len(ray_idx), 3), dtype=np.float64)
        probe[:, j_ax] = t_j
        probe[:, k_ax] = t_k
        tol = 1.0e-14 * max(hi_i - lo_i, 1.0)
        for it in range(n_bisect):
            if float(np.max(p_hi - p_lo)) <= tol:
                break
            # Safeguarded secant on odd iterations, bisection on even/ill-conditioned
            mid = 0.5 * (p_lo + p_hi)
            if it % 2 == 1:
                denom = f_hi - f_lo
                safe = np.abs(denom) > 1.0e-14 * (
                    np.abs(f_lo) + np.abs(f_hi) + 1.0e-30
                )
                sec = p_lo - f_lo * (p_hi - p_lo) / np.where(safe, denom, 1.0)
                margin = 0.05 * (p_hi - p_lo)
                use_sec = safe & (sec > p_lo + margin) & (sec < p_hi - margin)
                cand = np.where(use_sec, sec, mid)
            else:
                cand = mid
            probe[:, axis] = cand
            f_c = depth_fn(probe)
            same = (f_c >= 0.0) == start_in
            p_lo = np.where(same, cand, p_lo)
            f_lo = np.where(same, f_c, f_lo)
            p_hi = np.where(same, p_hi, cand)
            f_hi = np.where(same, f_hi, f_c)
        # Final linear interpolation inside converged bracket
        denom = f_hi - f_lo
        safe = np.abs(denom) > 1.0e-30
        lin = p_lo - f_lo * (p_hi - p_lo) / np.where(safe, denom, 1.0)
        roots = np.clip(np.where(safe, lin, 0.5 * (p_lo + p_hi)), p_lo, p_hi)

    # Group brackets back per ray
    intervals: list[list[tuple[float, float]]] = [[] for _ in range(n_rays)]
    # Build per-ray root lists via searchsorted since ray_idx is sorted
    starts = np.searchsorted(ray_idx, np.arange(n_rays), side="left")
    ends = np.searchsorted(ray_idx, np.arange(n_rays), side="right")
    for r in range(n_rays):
        on = bool(ins[r, 0])
        cur_start = lo_i if on else 0.0
        for pos in range(int(starts[r]), int(ends[r])):
            z_root = float(roots[pos])
            if on:
                if z_root > cur_start:
                    intervals[r].append((cur_start, z_root))
                on = False
            else:
                cur_start = z_root
                on = True
        if on and hi_i > cur_start:
            intervals[r].append((cur_start, hi_i))
    return intervals


def compute_cut_piece(
    surface: ParametricSurface3D,
    leaf_lower: np.ndarray,
    leaf_h: float,
    *,
    n_gauss: int = 6,
    n_extent_lines: int = 5,
    n_scan: int = 11,
    sample_spacing: float | None = None,
) -> CutPieceGeometry:
    """Compute extents, reached faces, and Gauss quadrature on ``K = leaf & body``.

    Cuts along the axis with the largest surface normal component at the foot
    of the piece centroid, subdivides the transverse face ``2 x 2``, and places
    ``2 * n_gauss`` Gauss--Legendre points per interior interval along the cut
    axis (Section 2 Step 1).
    """
    lo = np.asarray(leaf_lower, dtype=np.float64).reshape(3)
    hi = lo + float(leaf_h)
    sp = 0.15 * float(leaf_h) if sample_spacing is None else float(sample_spacing)
    surface.ensure_samples(sp)

    if surface.kind == "star":

        def _depth_fast(x: np.ndarray) -> np.ndarray:
            return surface.eval_inside_indicator(x, sample_spacing=sp)
    else:
        assert surface._sample_tree is not None
        assert surface._sample_points is not None
        assert surface._sample_charts is not None
        assert surface._sample_params is not None
        loc_ids = surface._sample_tree.query_ball_point(
            lo + 0.5 * leaf_h, 1.6 * leaf_h + 2.0 * sp
        )
        if loc_ids:
            loc_pts = surface._sample_points[loc_ids]
            loc_ch = surface._sample_charts[loc_ids]
            loc_uv = surface._sample_params[loc_ids]
            loc_tree = cKDTree(loc_pts)

            def _depth_fast(x: np.ndarray) -> np.ndarray:
                x_arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
                _, nn = loc_tree.query(x_arr)
                _, _, jet = surface._newton_batch(
                    x_arr, loc_ch[nn], loc_uv[nn, 0], loc_uv[nn, 1], max_iter=8
                )
                nrms, _ = surface.eval_normals_and_area(jet)
                return np.sum((jet[:, 0, :] - x_arr) * nrms, axis=1)
        else:

            def _depth_fast(x: np.ndarray) -> np.ndarray:
                return surface.find_foot_points(
                    x, sample_spacing=sp, enable_saddle_recovery=False
                ).depth

    # 1. Extents per axis from a coarse line scan along all three axes
    extent = np.empty((3, 2), dtype=np.float64)
    extent[:, 0] = math.inf
    extent[:, 1] = -math.inf
    t_lin = np.linspace(0.0, 1.0, n_extent_lines)
    ta, tb = np.meshgrid(t_lin, t_lin, indexing="ij")
    ta_f, tb_f = ta.ravel(), tb.ravel()

    for ax in range(3):
        j_ax = (ax + 1) % 3
        k_ax = (ax + 2) % 3
        trans = np.stack(
            [lo[j_ax] + leaf_h * ta_f, lo[k_ax] + leaf_h * tb_f], axis=1
        )
        ivs = _vectorized_line_intervals(
            _depth_fast, float(lo[ax]), float(hi[ax]), ax, trans, n_scan=n_scan
        )
        for r_idx, ray_ivs in enumerate(ivs):
            if ray_ivs:
                extent[ax, 0] = min(extent[ax, 0], ray_ivs[0][0])
                extent[ax, 1] = max(extent[ax, 1], ray_ivs[-1][1])
                extent[j_ax, 0] = min(extent[j_ax, 0], float(trans[r_idx, 0]))
                extent[j_ax, 1] = max(extent[j_ax, 1], float(trans[r_idx, 0]))
                extent[k_ax, 0] = min(extent[k_ax, 0], float(trans[r_idx, 1]))
                extent[k_ax, 1] = max(extent[k_ax, 1], float(trans[r_idx, 1]))

    # Include any surface sample points inside the leaf to catch ultra-thin slivers
    assert surface._sample_points is not None
    assert surface._sample_tree is not None
    near_s = surface._sample_tree.query_ball_point(
        lo + 0.5 * leaf_h, 0.5 * math.sqrt(3.0) * leaf_h + sp
    )
    if near_s:
        s_pts = surface._sample_points[near_s]
        in_leaf = np.all(
            (s_pts >= lo - 1.0e-12 * leaf_h) & (s_pts <= hi + 1.0e-12 * leaf_h),
            axis=1,
        )
        if in_leaf.any():
            leaf_s = s_pts[in_leaf]
            extent[:, 0] = np.minimum(extent[:, 0], leaf_s.min(axis=0))
            extent[:, 1] = np.maximum(extent[:, 1], leaf_s.max(axis=0))

    if not np.isfinite(extent).all() or (extent[:, 1] < extent[:, 0]).any():
        mid = lo + 0.5 * leaf_h
        extent = np.stack([mid, mid], axis=1)

    extent[:, 0] = np.maximum(extent[:, 0], lo)
    extent[:, 1] = np.minimum(extent[:, 1], hi)
    reaches = np.stack(
        [
            extent[:, 0] <= lo + 1.0e-11 * leaf_h,
            extent[:, 1] >= hi - 1.0e-11 * leaf_h,
        ],
        axis=1,
    )

    # Initial normal estimate via finite difference of inside indicator (or foot
    # point)
    init_ctr = 0.5 * (extent[:, 0] + extent[:, 1])
    if surface.kind == "star":
        eps_g = 1.0e-5 * float(leaf_h)
        probe_g = np.repeat(init_ctr[None, :], 6, axis=0)
        for ax in range(3):
            probe_g[2 * ax, ax] += eps_g
            probe_g[2 * ax + 1, ax] -= eps_g
        vals_g = surface.eval_inside_indicator(probe_g, sample_spacing=sp)
        grad_g = np.array(
            [vals_g[0] - vals_g[1], vals_g[2] - vals_g[3], vals_g[4] - vals_g[5]],
            dtype=np.float64,
        )
        cut_axis = int(np.argmax(np.abs(grad_g)))
    else:
        foot_res = surface.find_foot_points(init_ctr[None, :], sample_spacing=sp)
        cut_axis = int(np.argmax(np.abs(foot_res.normal[0])))

    # 2. Build 2x2 face x 2-interval x n_gauss Gauss-Legendre rule on K
    j_ax = (cut_axis + 1) % 3
    k_ax = (cut_axis + 2) % 3
    g_1d, w_1d = _cached_leggauss(n_gauss)
    hj = 0.25 * (extent[j_ax, 1] - extent[j_ax, 0])
    hk = 0.25 * (extent[k_ax, 1] - extent[k_ax, 0])
    pts_out = np.zeros((0, 3), dtype=np.float64)
    wts_out = np.zeros(0, dtype=np.float64)

    if (
        min(hj, hk, float(extent[cut_axis, 1] - extent[cut_axis, 0]))
        > 1.0e-15 * leaf_h
    ):
        sub_j = np.concatenate(
            [extent[j_ax, 0] + hj * (2 * a + 1.0 + g_1d) for a in range(2)]
        )
        sub_wj = np.concatenate([hj * w_1d for _ in range(2)])
        sub_k = np.concatenate(
            [extent[k_ax, 0] + hk * (2 * b + 1.0 + g_1d) for b in range(2)]
        )
        sub_wk = np.concatenate([hk * w_1d for _ in range(2)])
        gj, gk = np.meshgrid(sub_j, sub_k, indexing="ij")
        gwj, gwk = np.meshgrid(sub_wj, sub_wk, indexing="ij")
        trans_q = np.stack([gj.ravel(), gk.ravel()], axis=1)
        trans_w = (gwj * gwk).ravel()
        ray_ivs = _vectorized_line_intervals(
            _depth_fast,
            float(extent[cut_axis, 0]),
            float(extent[cut_axis, 1]),
            cut_axis,
            trans_q,
            n_scan=n_scan,
        )
        pts_chunks: list[np.ndarray] = []
        wts_chunks: list[np.ndarray] = []
        for r_idx, ivs_r in enumerate(ray_ivs):
            xj, xk = float(trans_q[r_idx, 0]), float(trans_q[r_idx, 1])
            w_jk = float(trans_w[r_idx])
            for a_end, b_end in ivs_r[:4]:
                hi_seg = 0.25 * (b_end - a_end)
                if hi_seg <= 0.0:
                    continue
                xi_vals = np.concatenate(
                    [a_end + hi_seg * (2 * e + 1.0 + g_1d) for e in range(2)]
                )
                wi_vals = np.concatenate([hi_seg * w_1d for _ in range(2)])
                chunk = np.empty((len(xi_vals), 3), dtype=np.float64)
                chunk[:, cut_axis] = xi_vals
                chunk[:, j_ax] = xj
                chunk[:, k_ax] = xk
                pts_chunks.append(chunk)
                wts_chunks.append(w_jk * wi_vals)
        if pts_chunks:
            pts_out = np.concatenate(pts_chunks, axis=0)
            wts_out = np.concatenate(wts_chunks, axis=0)

    vol = float(np.sum(wts_out))
    share = vol / (float(leaf_h) ** 3)
    if vol > 0.0 and len(pts_out) > 0:
        centroid = (wts_out @ pts_out) / vol
    else:
        centroid = init_ctr

    foot_c = surface.find_foot_points(centroid[None, :], sample_spacing=sp)
    sh_mat, normal = surface.shape_operator(
        int(foot_c.chart[0]), float(foot_c.params[0, 0]), float(foot_c.params[0, 1])
    )
    r_k = (3.0 * max(vol, 0.0) / (4.0 * math.pi)) ** (1.0 / 3.0)
    w_k = math.sqrt(r_k / (4.0 * math.pi)) if vol > 0.0 else 0.0

    return CutPieceGeometry(
        leaf_lower=lo,
        leaf_h=float(leaf_h),
        extent=extent,
        reaches=reaches,
        points=pts_out,
        weights=wts_out,
        volume=vol,
        share=share,
        centroid=centroid,
        foot=foot_c.foot[0].copy(),
        normal=normal,
        shape=sh_mat,
        w_k=w_k,
    )


def _candidate_box_bounds(
    piece: CutPieceGeometry, sides_in_h: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Place candidate box according to Section 2 Steps 2--3."""
    order = np.argsort(-np.abs(piece.normal), kind="stable")
    lengths = np.empty(3, dtype=np.float64)
    lengths[order] = np.asarray(sides_in_h, dtype=np.float64) * piece.leaf_h
    lo = np.empty(3, dtype=np.float64)
    hi = np.empty(3, dtype=np.float64)
    for a in range(3):
        r_lo, r_hi = bool(piece.reaches[a, 0]), bool(piece.reaches[a, 1])
        if r_lo and r_hi:
            mid = piece.leaf_lower[a] + 0.5 * piece.leaf_h
            lo[a], hi[a] = mid - 0.5 * lengths[a], mid + 0.5 * lengths[a]
        elif (not r_lo) and (not r_hi):
            mid = 0.5 * (piece.extent[a, 0] + piece.extent[a, 1])
            lo[a], hi[a] = mid - 0.5 * lengths[a], mid + 0.5 * lengths[a]
        elif r_lo:
            hi[a] = piece.extent[a, 1]
            lo[a] = hi[a] - lengths[a]
        else:
            lo[a] = piece.extent[a, 0]
            hi[a] = lo[a] + lengths[a]
    return lo, hi


@lru_cache(maxsize=64)
def _double_zero_potential_scale(kl: float) -> float:
    """Minimum over phase of ``max_{[-1, 1]} |(1 - x^2)^2 cos(kl x + phase)|``."""
    x = np.linspace(-1.0, 1.0, 801)
    phases = np.arange(16, dtype=np.float64) * (math.pi / 16.0)
    wave = np.cos(kl * x[:, None] + phases[None, :])
    return float(
        np.min(np.max(np.abs(((1.0 - x * x) ** 2)[:, None] * wave), axis=0))
    )


def _eval_test_family(
    piece: CutPieceGeometry,
    points: np.ndarray,
    wavenumber: float,
    body_scale: float,
    directions: np.ndarray = _TEST_DIRECTIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the Section 2 Step 7 test-function family at *points*.

    Returns ``(fam_wave_exp, fam_local_quad)`` with shapes ``(m, 4 * nd)`` and
    ``(m, 2 * nd)``, each normalized by the size of its potential.
    """
    pts = np.asarray(points, dtype=np.float64)
    k = float(wavenumber)
    k2 = k * k
    cen = piece.leaf_lower + 0.5 * piece.leaf_h
    t_c = k * ((pts - cen[None, :]) @ directions.T)
    t_clip = np.clip(t_c, -40.0, 40.0)
    exp_p = np.exp(t_clip)
    fam1 = k2 * np.concatenate(
        [np.cos(t_c), np.sin(t_c), exp_p, 1.0 / exp_p], axis=1
    )

    v = pts - piece.foot[None, :]
    n = piece.normal
    nv = v @ n
    sv = v @ piece.shape
    l_s = max(float(body_scale), 0.5 * piece.leaf_h)
    phi = -2.0 / l_s * nv - np.sum(v * sv, axis=1) / l_s - (nv * nv) / (l_s * l_s)
    grad_phi = (-2.0 / l_s) * (n[None, :] + sv) - (2.0 / (l_s * l_s)) * nv[
        :, None
    ] * n[None, :]
    lap_phi = (-2.0 / l_s) * float(np.trace(piece.shape)) - 2.0 / (l_s * l_s)
    a_term = (
        2.0 * np.sum(grad_phi * grad_phi, axis=1)
        + 2.0 * phi * lap_phi
        - k2 * phi * phi
    )[:, None]
    b_term = (4.0 * k * phi)[:, None] * (grad_phi @ directions.T)
    t_f = k * (v @ directions.T)
    cf, sf = np.cos(t_f), np.sin(t_f)
    u_scale = _double_zero_potential_scale(round(k * l_s, 10))
    fam2 = (
        np.concatenate(
            [-(cf * a_term - sf * b_term), -(sf * a_term + cf * b_term)], axis=1
        )
        / u_scale
    )
    return fam1, fam2


def _family_error_from_sq(
    sq1: np.ndarray, sq2: np.ndarray, n_dirs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Combine cos/sin and Re/Im squared L2 norms into per-member squared norms."""
    e1 = np.concatenate([sq1[:n_dirs] + sq1[n_dirs : 2 * n_dirs], sq1[2 * n_dirs :]])
    e2 = sq2[:n_dirs] + sq2[n_dirs:]
    return e1, e2


def _qr_factor_design(
    design: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Factor *design* by two-pass Cholesky-QR with Householder QR fallback."""
    try:
        g1 = design.T @ design
        r1 = sla.cholesky(g1, lower=False, check_finite=False)
        diag_r1 = np.abs(np.diag(r1))
        if float(diag_r1.min()) > 3.0e-6 * float(diag_r1.max()):
            q1 = sla.solve_triangular(
                r1.T, design.T, lower=True, check_finite=False
            ).T
            r2 = sla.cholesky(q1.T @ q1, lower=False, check_finite=False)
            if float(np.max(np.abs(np.triu(r2) - np.eye(len(r2))))) < 1.0e-3:
                q_mat = sla.solve_triangular(
                    r2.T, q1.T, lower=True, check_finite=False
                ).T
                r_mat = r2 @ r1
                return q_mat, r_mat, float(diag_r1.min() / diag_r1.max())
    except np.linalg.LinAlgError:
        pass

    q_mat, r_mat = np.linalg.qr(design, mode="reduced")
    sv = sla.svdvals(r_mat, check_finite=False)
    ratio = float(sv[-1] / max(float(sv[0]), 1.0e-300))
    if ratio < _MIN_SINGULAR_RATIO:
        return None
    return q_mat, r_mat, ratio


@dataclass
class CutCellFitRecord:
    """Geometry-only stored least-squares fit for a single cut leaf."""

    leaf_index: int
    degree: int
    candidate_index: int
    box_lower: np.ndarray
    box_upper: np.ndarray
    node_indices: np.ndarray  # global node indices into flattened (n_leaves * 512,)
    node_coords: np.ndarray  # (m, 3)
    r_tri: np.ndarray  # (nb, nb) upper triangular R
    design_v: np.ndarray  # (m, nb)
    singular_ratio: float
    noise_gain_s: float
    s_prime_by_deg: np.ndarray  # (degree + 1,) interpolated noise gain S'(n)
    fam_error: float
    leaf_geo: bool
    tail_multipliers: tuple[float, float, float]  # (g_N, g_{N-1}, g_r)
    w_k: float
    volume: float
    share: float
    piece: CutPieceGeometry
    # Stored factors for fast degree selection and eta computation
    phi_interp_weighted: np.ndarray  # (nq, nb) sqrt(W_K) * I_K Phi(Y_K)
    phi_alias_weighted: np.ndarray  # (nq, n_hi) sqrt(W_K) * (I_K E_hi - E_hi)
    s_n_by_deg: np.ndarray  # (degree + 1,) ordinary leaf noise gain s_n
    g_n_outside_by_deg: (
        np.ndarray
    )  # (degree + 1,) max ||Phi_{<=n}(y)||_2 on outside nodes of leaf

    def solve_source(
        self, f_flat: np.ndarray, *, passes: int = 3
    ) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, float]:
        """Apply the stored QR triangle to nodal data with iterative refinement.

        Returns ``(c_full, d_full, sig, sw, a_l, rms)`` where ``c_full`` are
        the Legendre basis coefficients, ``d_full = R @ c_full`` are the
        orthonormal coefficients, ``sig`` is the unbiased residual std, ``sw``
        is the white-noise residual estimate, ``a_l`` is the per-degree mean
        squared energy, and ``rms`` is the root-mean-square residual.
        """
        y_data = f_flat[self.node_indices]
        nb = len(self.r_tri)
        m = len(y_data)
        c = np.zeros(nb, dtype=np.float64)
        d = np.zeros(nb, dtype=np.float64)
        res = y_data.copy()
        rms = 0.0
        for it in range(max(1, int(passes))):
            if it > 0:
                res = y_data - self.design_v @ c
            if it == passes - 1:
                rms = math.sqrt(float(np.dot(res, res)) / float(max(m, 1)))
            rhs = self.design_v.T @ res
            y_step = sla.solve_triangular(
                self.r_tri.T, rhs, lower=True, check_finite=False
            )
            d += y_step
            c += sla.solve_triangular(
                self.r_tri, y_step, lower=False, check_finite=False
            )
        res_final = y_data - self.design_v @ c
        dof = max(m - nb, 1)
        sig2 = float(np.dot(res_final, res_final)) / float(dof)
        sig = math.sqrt(max(sig2, 0.0))

        # Degree energies a_l = ||d_l||^2 / N_l and white-noise residual sw
        deg = self.degree
        a_l = np.zeros(deg + 1, dtype=np.float64)
        for ell in range(deg + 1):
            s0 = int(_DEG_OFFS[ell])
            s1 = int(_DEG_NB[ell])
            a_l[ell] = float(np.dot(d[s0:s1], d[s0:s1])) / float(_DEG_N_L[ell])

        top = max(a_l[deg], a_l[max(deg - 1, 0)])
        bot = max(a_l[max(deg - 2, 0)], a_l[max(deg - 3, 0)])
        ratio = math.sqrt(min(top / max(bot, 1.0e-300), 1.0))
        tail_x = sum(
            ((deg + j + 1) * (deg + j + 2) / 2.0) * top * (ratio**j)
            for j in range(1, 5)
        )
        sw2 = max(sig2 - 0.1 * tail_x / float(dof), 0.0)
        return c, d, sig, math.sqrt(sw2), a_l, rms

    def truncated_coefficients(self, d_full: np.ndarray, degree: int) -> np.ndarray:
        """Return basis coefficients for the polynomial truncated to *degree*."""
        nb_n = int(_DEG_NB[degree])
        out = np.zeros(len(self.r_tri), dtype=np.float64)
        out[:nb_n] = sla.solve_triangular(
            self.r_tri[:nb_n, :nb_n], d_full[:nb_n], lower=False, check_finite=False
        )
        return out

    def compute_eta(
        self, c_full: np.ndarray, d_full: np.ndarray, rms: float
    ) -> float:
        """Compute the Section 2 Step 8 leaf error estimate ``eta`` in potential
        units.
        """
        if self.volume <= 0.0 or len(self.piece.points) == 0:
            return 0.0
        deg = self.degree
        s_n0, s_n1 = int(_DEG_OFFS[deg]), int(_DEG_NB[deg])
        s_m0, s_m1 = int(_DEG_OFFS[deg - 1]), int(_DEG_NB[deg - 1])
        # Use un-interpolated Phi_N d_N and Phi_{N-1} d_{N-1} over K
        ey = eval_legendre_product_basis(
            self.piece.points, self.box_lower, self.box_upper, deg
        )
        phi_y = sla.solve_triangular(
            self.r_tri.T, ey.T, lower=True, check_finite=False
        ).T
        sw = np.sqrt(self.piece.weights)
        norm_n = float(
            np.linalg.norm(sw * (phi_y[:, s_n0:s_n1] @ d_full[s_n0:s_n1]))
        )
        norm_nm1 = float(
            np.linalg.norm(sw * (phi_y[:, s_m0:s_m1] @ d_full[s_m0:s_m1]))
        )
        g_n, g_nm1, g_r = self.tail_multipliers
        hi_start = int(_DEG_OFFS[8])
        alias_norm = (
            float(np.linalg.norm(self.phi_alias_weighted @ c_full[hi_start:]))
            if self.phi_alias_weighted.shape[1] > 0
            else 0.0
        )
        return self.w_k * (
            1.5 * max(g_n * norm_n, g_nm1 * norm_nm1, g_r * rms) + alias_norm
        )


def _fit_single_cut_leaf(
    leaf_idx: int,
    piece: CutPieceGeometry,
    node_query_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    outside_leaf_nodes: np.ndarray,
    body_scale: float,
    *,
    enforce_sprime_on_select: bool = False,
) -> CutCellFitRecord | None:
    """Select and factor the best candidate box for one cut leaf (Section 2)."""
    if len(piece.points) == 0 or piece.volume <= 0.0:
        return None
    w_sqrt = np.sqrt(piece.weights)
    witness_dirs: list[int] = []
    best_fallback: (
        tuple[
            float,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
            np.ndarray,
            float,
            tuple[float, float, float],
        ]
        | None
    ) = None
    seen_sets: set[tuple[int, int, int]] = set()

    for cand_idx, (sides, deg) in enumerate(_CANDIDATE_SCHEDULE):
        nb = int(_DEG_NB[deg])
        box_lo, box_hi = _candidate_box_bounds(piece, sides)
        node_idx, node_xyz = node_query_fn(box_lo, box_hi)
        m = len(node_idx)
        if m < max(_MIN_FIT_NODES, nb + 20):
            continue
        sig_key = (deg, m, int(node_idx[0]) * 1315423911 ^ int(node_idx[-1]))
        if sig_key in seen_sets:
            continue
        seen_sets.add(sig_key)

        bl = node_xyz.min(axis=0)
        bh = node_xyz.max(axis=0)
        if (bh <= bl).any():
            continue

        v_mat = eval_legendre_product_basis(node_xyz, bl, bh, deg)
        # Quick witness refusal before full QR if we already saw failing directions
        if witness_dirs:
            try:
                g_norm = v_mat.T @ v_mat
                r_cho = sla.cholesky(g_norm, lower=False, check_finite=False)
                dr = np.abs(np.diag(r_cho))
                if float(dr.min()) > 3.0e-7 * float(dr.max()):
                    d_w = _TEST_DIRECTIONS[witness_dirs]
                    f1_x, f2_x = _eval_test_family(
                        piece, node_xyz, 1.0 / piece.leaf_h, body_scale, d_w
                    )
                    f1_y, f2_y = _eval_test_family(
                        piece, piece.points, 1.0 / piece.leaf_h, body_scale, d_w
                    )
                    fx_all = np.concatenate([f1_x, f2_x], axis=1)
                    fy_all = np.concatenate([f1_y, f2_y], axis=1)
                    c_w = sla.cho_solve(
                        (r_cho, False), v_mat.T @ fx_all, check_finite=False
                    )
                    # One refinement step
                    c_w += sla.cho_solve(
                        (r_cho, False),
                        v_mat.T @ (fx_all - v_mat @ c_w),
                        check_finite=False,
                    )
                    ey_w = eval_legendre_product_basis(piece.points, bl, bh, deg)
                    err_w = ey_w @ c_w - fy_all
                    sq_w = piece.weights @ (err_w * err_w)
                    nw = len(d_w)
                    e1_w, e2_w = _family_error_from_sq(
                        sq_w[: 4 * nw], sq_w[4 * nw :], nw
                    )
                    if (
                        piece.w_k
                        * math.sqrt(max(float(e1_w.max()), float(e2_w.max())))
                        > _FIT_TOLERANCE * 1.001
                    ):
                        continue
            except np.linalg.LinAlgError:
                pass

        factored = _qr_factor_design(v_mat)
        if factored is None:
            continue
        q_mat, r_mat, s_ratio = factored

        ey = eval_legendre_product_basis(piece.points, bl, bh, deg)
        phi_y = sla.solve_triangular(r_mat.T, ey.T, lower=True, check_finite=False).T
        p_w = phi_y * w_sqrt[:, None]
        gram = p_w.T @ p_w
        max_eig = max(
            float(
                sla.eigh(
                    gram,
                    eigvals_only=True,
                    subset_by_index=[nb - 1, nb - 1],
                    check_finite=False,
                )[0]
            ),
            0.0,
        )
        noise_s = (
            piece.w_k
            * math.sqrt(max_eig)
            / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
        )
        if noise_s > _MAX_NOISE_GAIN:
            continue

        # Only compute interpolated S'(deg) during selection if explicitly requested
        iey_cached: np.ndarray | None = None
        ip_w_cached: np.ndarray | None = None
        if enforce_sprime_on_select:
            iey_loc = _eval_interpolated_basis_on_leaf(
                piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
            )
            iphi_y = sla.solve_triangular(
                r_mat.T, iey_loc.T, lower=True, check_finite=False
            ).T
            ip_w_loc = iphi_y * w_sqrt[:, None]
            iey_cached = iey_loc
            ip_w_cached = ip_w_loc
            igram_full = ip_w_loc.T @ ip_w_loc
            ev_full = max(
                float(
                    sla.eigh(
                        igram_full,
                        eigvals_only=True,
                        subset_by_index=[nb - 1, nb - 1],
                        check_finite=False,
                    )[0]
                ),
                0.0,
            )
            sp_deg = (
                piece.w_k
                * math.sqrt(ev_full)
                / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
            )
            if sp_deg > _MAX_NOISE_GAIN:
                continue

        # Fast 8-direction screening before full 48-direction family evaluation
        screen_dirs = _TEST_DIRECTIONS[::6]
        ns = len(screen_dirs)
        s1_x, s2_x = _eval_test_family(
            piece, node_xyz, 1.0 / piece.leaf_h, body_scale, screen_dirs
        )
        s1_y, s2_y = _eval_test_family(
            piece, piece.points, 1.0 / piece.leaf_h, body_scale, screen_dirs
        )
        sx_all = np.concatenate([s1_x, s2_x], axis=1)
        sy_all = np.concatenate([s1_y, s2_y], axis=1)
        ds_fam = q_mat.T @ sx_all
        es_fam = phi_y @ ds_fam - sy_all
        sqs = piece.weights @ (es_fam * es_fam)
        es1_sq, es2_sq = _family_error_from_sq(sqs[: 4 * ns], sqs[4 * ns :], ns)
        screen_err = piece.w_k * math.sqrt(
            max(float(es1_sq.max()), float(es2_sq.max()), 0.0)
        )
        if (
            screen_err > _FIT_TOLERANCE
            and best_fallback is not None
            and screen_err >= best_fallback[0]
        ):
            w_loc = (
                int(np.argmax(es1_sq)) % ns
                if float(es1_sq.max()) >= float(es2_sq.max())
                else int(np.argmax(es2_sq))
            )
            w_dir = 6 * w_loc
            witness_dirs = [w for w in witness_dirs if w != w_dir] + [w_dir]
            witness_dirs = witness_dirs[-3:]
            continue

        # Full 48-direction family error test
        nd = len(_TEST_DIRECTIONS)
        f1_x, f2_x = _eval_test_family(
            piece, node_xyz, 1.0 / piece.leaf_h, body_scale, _TEST_DIRECTIONS
        )
        f1_y, f2_y = _eval_test_family(
            piece, piece.points, 1.0 / piece.leaf_h, body_scale, _TEST_DIRECTIONS
        )
        fx_all = np.concatenate([f1_x, f2_x], axis=1)
        fy_all = np.concatenate([f1_y, f2_y], axis=1)
        d_fam = q_mat.T @ fx_all
        err_fam = phi_y @ d_fam - fy_all
        sq_all = piece.weights @ (err_fam * err_fam)
        e1_sq, e2_sq = _family_error_from_sq(sq_all[: 4 * nd], sq_all[4 * nd :], nd)
        e1 = np.sqrt(np.maximum(e1_sq, 0.0))
        e2 = np.sqrt(np.maximum(e2_sq, 0.0))
        fam_err = piece.w_k * max(float(e1.max()), float(e2.max()))

        def _tail_mults(
            _deg: int = deg,
            _d_fam: np.ndarray = d_fam,
            _gram: np.ndarray = gram,
            _nd: int = nd,
            _e1: np.ndarray = e1,
            _e2: np.ndarray = e2,
            _fx_all: np.ndarray = fx_all,
            _q_mat: np.ndarray = q_mat,
        ) -> tuple[float, float, float]:
            out_g: list[float] = []
            for d_tail in (_deg, _deg - 1):
                s0, s1 = int(_DEG_OFFS[d_tail]), int(_DEG_NB[d_tail])
                dt = _d_fam[s0:s1]
                q_sq = np.sum(dt * (_gram[s0:s1, s0:s1] @ dt), axis=0)
                q1, q2 = _family_error_from_sq(q_sq[: 4 * _nd], q_sq[4 * _nd :], _nd)
                g_val = max(
                    float(np.max(_e1 / np.sqrt(np.maximum(q1, 1.0e-300)))),
                    float(np.max(_e2 / np.sqrt(np.maximum(q2, 1.0e-300)))),
                )
                out_g.append(g_val)
            res_sq = np.mean((_fx_all - _q_mat @ _d_fam) ** 2, axis=0)
            r1, r2 = _family_error_from_sq(res_sq[: 4 * _nd], res_sq[4 * _nd :], _nd)
            g_r = max(
                float(np.max(_e1 / np.sqrt(np.maximum(r1, 1.0e-300)))),
                float(np.max(_e2 / np.sqrt(np.maximum(r2, 1.0e-300)))),
            )
            out_g.append(g_r)
            return (out_g[0], out_g[1], out_g[2])

        def _compute_s_prime(
            r_m: np.ndarray,
            bl_m: np.ndarray,
            bh_m: np.ndarray,
            d_m: int,
            iey_m: np.ndarray | None,
            ip_w_m: np.ndarray | None,
            ns_m: float,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if iey_m is None or ip_w_m is None:
                iey_arr = _eval_interpolated_basis_on_leaf(
                    piece.points, piece.leaf_lower, piece.leaf_h, bl_m, bh_m, d_m
                )
                iphi_m = sla.solve_triangular(
                    r_m.T, iey_arr.T, lower=True, check_finite=False
                ).T
                ip_w_arr = iphi_m * w_sqrt[:, None]
            else:
                iey_arr = iey_m
                ip_w_arr = ip_w_m
            igram_m = ip_w_arr.T @ ip_w_arr
            sp_arr = np.full(d_m + 1, ns_m, dtype=np.float64)
            # Only degrees >= 8 experience aliasing on an 8^3 Gauss leaf
            for d_cut in range(8, d_m + 1):
                nb_d = int(_DEG_NB[d_cut])
                sub_g = igram_m[:nb_d, :nb_d]
                ev_d = max(
                    float(
                        sla.eigh(
                            sub_g,
                            eigvals_only=True,
                            subset_by_index=[nb_d - 1, nb_d - 1],
                            check_finite=False,
                        )[0]
                    ),
                    0.0,
                )
                sp_arr[d_cut] = (
                    piece.w_k
                    * math.sqrt(ev_d)
                    / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
                )
            return sp_arr, iey_arr, ip_w_arr

        if fam_err <= _FIT_TOLERANCE:
            g_mults = _tail_mults()
            s_prime, iey, ip_w = _compute_s_prime(
                r_mat, bl, bh, deg, iey_cached, ip_w_cached, noise_s
            )
            return _finalize_fit_record(
                leaf_idx=leaf_idx,
                deg=deg,
                cand_idx=cand_idx,
                bl=bl,
                bh=bh,
                node_idx=node_idx,
                node_xyz=node_xyz,
                r_mat=r_mat,
                v_mat=v_mat,
                s_ratio=s_ratio,
                noise_s=noise_s,
                s_prime=s_prime,
                fam_err=fam_err,
                leaf_geo=False,
                g_mults=g_mults,
                piece=piece,
                ey=ey,
                iey=iey,
                ip_w=ip_w,
                outside_leaf_nodes=outside_leaf_nodes,
            )

        if best_fallback is None or fam_err < best_fallback[0]:
            s_prime_fb, _, _ = _compute_s_prime(
                r_mat, bl, bh, deg, iey_cached, ip_w_cached, noise_s
            )
            best_fallback = (
                fam_err,
                cand_idx,
                deg,
                bl,
                bh,
                node_idx,
                node_xyz,
                r_mat,
                v_mat,
                ey,
                s_ratio,
                noise_s,
                s_prime_fb,
                fam_err,
                _tail_mults(),
            )
        # Update 3-direction witness list
        worst_d = (
            int(np.argmax(e1)) % nd
            if float(e1.max()) >= float(e2.max())
            else int(np.argmax(e2))
        )
        witness_dirs = [w for w in witness_dirs if w != worst_d] + [worst_d]
        witness_dirs = witness_dirs[-3:]

    if best_fallback is None:
        return None
    (
        _,
        cand_idx,
        deg,
        bl,
        bh,
        node_idx,
        node_xyz,
        r_mat,
        v_mat,
        ey,
        s_ratio,
        noise_s,
        s_prime,
        fam_err,
        g_mults,
    ) = best_fallback
    iey = _eval_interpolated_basis_on_leaf(
        piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
    )
    iphi_y = sla.solve_triangular(r_mat.T, iey.T, lower=True, check_finite=False).T
    ip_w = iphi_y * w_sqrt[:, None]
    return _finalize_fit_record(
        leaf_idx=leaf_idx,
        deg=deg,
        cand_idx=cand_idx,
        bl=bl,
        bh=bh,
        node_idx=node_idx,
        node_xyz=node_xyz,
        r_mat=r_mat,
        v_mat=v_mat,
        s_ratio=s_ratio,
        noise_s=noise_s,
        s_prime=s_prime,
        fam_err=fam_err,
        leaf_geo=True,
        g_mults=g_mults,
        piece=piece,
        ey=ey,
        iey=iey,
        ip_w=ip_w,
        outside_leaf_nodes=outside_leaf_nodes,
    )


def _finalize_fit_record(
    *,
    leaf_idx: int,
    deg: int,
    cand_idx: int,
    bl: np.ndarray,
    bh: np.ndarray,
    node_idx: np.ndarray,
    node_xyz: np.ndarray,
    r_mat: np.ndarray,
    v_mat: np.ndarray,
    s_ratio: float,
    noise_s: float,
    s_prime: np.ndarray,
    fam_err: float,
    leaf_geo: bool,
    g_mults: tuple[float, float, float],
    piece: CutPieceGeometry,
    ey: np.ndarray,
    iey: np.ndarray,
    ip_w: np.ndarray,
    outside_leaf_nodes: np.ndarray,
) -> CutCellFitRecord:
    """Precompute Frobenius noise gains, aliasing block, and exterior growth."""
    w_sqrt = np.sqrt(piece.weights)
    hi_start = int(_DEG_OFFS[8])
    alias_w = (iey[:, hi_start:] - ey[:, hi_start:]) * w_sqrt[:, None]

    # s_n = (sum_{l<=n} w_K^2 ||W^{1/2} I Phi_l||_F^2)^{1/2}
    col_sq = np.sum(ip_w * ip_w, axis=0)
    deg_sq = np.array(
        [
            float(np.sum(col_sq[int(_DEG_OFFS[ell]) : int(_DEG_NB[ell])]))
            for ell in range(deg + 1)
        ],
        dtype=np.float64,
    )
    s_n = piece.w_k * np.sqrt(np.cumsum(deg_sq))

    # g_n = max_{y in outside nodes of leaf} ||Phi_{<=n}(y)||_2
    g_n = np.zeros(deg + 1, dtype=np.float64)
    if len(outside_leaf_nodes) > 0:
        eo = eval_legendre_product_basis(outside_leaf_nodes, bl, bh, deg)
        phi_o = sla.solve_triangular(r_mat.T, eo.T, lower=True, check_finite=False).T
        phi_o_sq = phi_o * phi_o
        offs = _DEG_OFFS[: deg + 1]
        deg_o_sq = np.add.reduceat(phi_o_sq, offs, axis=1)
        g_n = np.sqrt(np.cumsum(deg_o_sq, axis=1)).max(axis=0)

    return CutCellFitRecord(
        leaf_index=leaf_idx,
        degree=deg,
        candidate_index=cand_idx,
        box_lower=bl,
        box_upper=bh,
        node_indices=node_idx,
        node_coords=node_xyz,
        r_tri=r_mat,
        design_v=v_mat,
        singular_ratio=s_ratio,
        noise_gain_s=noise_s,
        s_prime_by_deg=s_prime,
        fam_error=fam_err,
        leaf_geo=leaf_geo,
        tail_multipliers=g_mults,
        w_k=piece.w_k,
        volume=piece.volume,
        share=piece.share,
        piece=piece,
        phi_interp_weighted=ip_w,
        phi_alias_weighted=alias_w,
        s_n_by_deg=s_n,
        g_n_outside_by_deg=g_n,
    )


def select_ordinary_leaf_degree(
    fit: CutCellFitRecord,
    d_full: np.ndarray,
    a_l: np.ndarray,
    sig: float,
    sw: float,
    *,
    min_degree: int = 3,
    max_sprime: float = _MAX_NOISE_GAIN,
) -> tuple[int, float, float]:
    """Select truncation degree ``n in [min_degree, N]`` for an ordinary cut leaf.

    Implements Section 3:

    .. math::

       \\operatorname{cost}(n) = \\sum_{\\ell > n} t_\\ell P_\\ell
       + \\sigma s_n + 1.5 \\times 10^{-6} h^2 \\sigma_w g_n,

    where :math:`t_\\ell = 0` for :math:`a_\\ell \\le 4\\sigma^2` else
    :math:`\\sqrt{1 - \\sigma^2 / a_\\ell}`,
    :math:`P_\\ell = w_K \\|W^{1/2} I \\Phi_\\ell d_\\ell\\|_2`, and degrees
    :math:`n \\ge 8` are admissible only if :math:`S'(n) \\le 10`. Ties prefer
    the larger degree.

    Returns ``(chosen_degree, best_cost, dropped_signal)``.
    """
    deg = fit.degree
    sig2 = sig * sig
    t_factor = np.where(
        a_l <= 4.0 * sig2,
        0.0,
        np.sqrt(np.maximum(1.0 - sig2 / np.maximum(a_l, 1.0e-300), 0.0)),
    )
    p_l = np.zeros(deg + 1, dtype=np.float64)
    for ell in range(deg + 1):
        s0, s1 = int(_DEG_OFFS[ell]), int(_DEG_NB[ell])
        p_l[ell] = fit.w_k * float(
            np.linalg.norm(fit.phi_interp_weighted[:, s0:s1] @ d_full[s0:s1])
        )
    weighted_p = t_factor * p_l
    dropped = np.cumsum(weighted_p[::-1])[::-1] - weighted_p
    h2 = fit.piece.leaf_h * fit.piece.leaf_h

    best_n = min_degree
    best_cost = math.inf
    for n in range(deg, min_degree - 1, -1):
        if n >= 8 and fit.s_prime_by_deg[n] > max_sprime:
            continue
        cost = (
            float(dropped[n])
            + sig * float(fit.s_n_by_deg[n])
            + 1.5e-6 * h2 * sw * float(fit.g_n_outside_by_deg[n])
        )
        if cost < best_cost:
            best_cost = cost
            best_n = n
    return best_n, best_cost, float(dropped[best_n])


@dataclass(frozen=True)
class LenderReachData:
    """Geometry-only reach numbers ``r_l(K, j)`` and ``R_n(K, j)`` for tiny leaf
    ``K``.
    """

    leaf_index: int
    candidate_lenders: (
        np.ndarray
    )  # (n_cand,) cut-leaf indices, own fit first if available
    candidate_degrees: np.ndarray  # (n_cand,) N_j
    r_l: np.ndarray  # (n_cand, 13) reach per degree
    r_cum: np.ndarray  # (n_cand, 13) cumulative noise reach R_n


def _compute_lender_reach(
    leaf_idx: int,
    leaf_lower: np.ndarray,
    leaf_h: float,
    piece: CutPieceGeometry,
    outside_points: np.ndarray,
    outside_depths: np.ndarray,
    candidate_lenders: Sequence[int],
    fits: Sequence[CutCellFitRecord | None],
    *,
    n_inside_points: int = 16,
) -> LenderReachData:
    """Precompute geometry-only reach arrays ``r_l(K, j)`` and ``R_n(K, j)`` (Section
    4).
    """
    cands = [int(j) for j in candidate_lenders if fits[int(j)] is not None]
    n_cand = len(cands)
    r_l = np.zeros((n_cand, 13), dtype=np.float64)
    r_cum = np.zeros((n_cand, 13), dtype=np.float64)
    c_degs = np.array(
        [f.degree for f in (fits[j] for j in cands) if f is not None],
        dtype=np.int64,
    )

    if len(piece.points) > 0:
        in_idx = np.unique(
            np.linspace(0, len(piece.points) - 1, n_inside_points).astype(np.int64)
        )
        y_in = piece.points[in_idx]
    else:
        y_in = np.zeros((0, 3), dtype=np.float64)
    y_out = np.asarray(outside_points, dtype=np.float64).reshape(-1, 3)
    d_out = np.asarray(outside_depths, dtype=np.float64).reshape(-1)

    h2 = float(leaf_h) * float(leaf_h)
    w_in = np.full(len(y_in), h2, dtype=np.float64)
    w_out = h2 * (_rho_bernstein(np.abs(d_out) / float(leaf_h)) ** -16.0)
    weights = np.concatenate([w_in, w_out], axis=0)
    if len(weights) == 0 or n_cand == 0:
        return LenderReachData(
            leaf_index=leaf_idx,
            candidate_lenders=np.asarray(cands, dtype=np.int64),
            candidate_degrees=c_degs,
            r_l=r_l,
            r_cum=r_cum,
        )

    for c_idx, j in enumerate(cands):
        f_j = fits[j]
        assert f_j is not None
        deg_j = f_j.degree
        blocks: list[np.ndarray] = []
        if len(y_in) > 0:
            # Inside points MUST be read through K's 8^3 nodal interpolant
            e_in = _eval_interpolated_basis_on_leaf(
                y_in, leaf_lower, leaf_h, f_j.box_lower, f_j.box_upper, deg_j
            )
            blocks.append(
                sla.solve_triangular(
                    f_j.r_tri.T, e_in.T, lower=True, check_finite=False
                ).T
            )
        if len(y_out) > 0:
            # Outside points read Phi directly
            e_out = eval_legendre_product_basis(
                y_out, f_j.box_lower, f_j.box_upper, deg_j
            )
            blocks.append(
                sla.solve_triangular(
                    f_j.r_tri.T, e_out.T, lower=True, check_finite=False
                ).T
            )
        phi_all = np.concatenate(blocks, axis=0)
        offs = _DEG_OFFS[: deg_j + 1]
        r2 = np.add.reduceat(phi_all * phi_all, offs, axis=1)
        rl_pts = np.sqrt(r2)
        rn_pts = np.sqrt(np.cumsum(r2, axis=1))
        r_l[c_idx, : deg_j + 1] = np.max(weights[:, None] * rl_pts, axis=0)
        r_cum[c_idx, : deg_j + 1] = np.max(weights[:, None] * rn_pts, axis=0)

    return LenderReachData(
        leaf_index=leaf_idx,
        candidate_lenders=np.asarray(cands, dtype=np.int64),
        candidate_degrees=c_degs,
        r_l=r_l,
        r_cum=r_cum,
    )


def select_lender_and_degree(
    reach: LenderReachData,
    a_by_leaf: Sequence[np.ndarray | None],
    sig_by_leaf: np.ndarray,
    sw_by_leaf: np.ndarray,
    *,
    min_degree: int = 3,
    tie_rel_tol: float = 1.0e-6,
) -> tuple[int, int, float]:
    """Choose ``(lender_leaf, degree, cost)`` for a tiny leaf AT the borrowing leaf.

    Implements Section 4 Steps 4--5:

    .. math::

       c(K, j, n) = \\sum_{\\ell = n+1}^{N_j} t_\\ell r_\\ell(K, j)
                    + \\sigma_j R_n(K, j) + U_j,

    with :math:`t_\\ell = \\sqrt{a_\\ell - \\sigma_j^2}` for
    :math:`a_\\ell > 4\\sigma_j^2` else :math:`0`, and
    :math:`U_j = \\sqrt{\\max(\\sigma_j^2 - \\sigma_{w,j}^2, 0)}\\,
    r_{N_j}\\max(1, r_{N_j} / r_{N_j - 1})`.

    Crucially, the truncation degree :math:`n` is optimized *at the borrowing
    leaf* :math:`K` rather than taking the lender's own degree. Ties within
    relative ``1e-6`` prefer the leaf's own fit first, then candidate order,
    then the larger degree.
    """
    best_cost = math.inf
    best_lender = reach.leaf_index
    best_deg = min_degree

    for c_idx, j_raw in enumerate(reach.candidate_lenders):
        j = int(j_raw)
        a_j = a_by_leaf[j]
        if a_j is None:
            continue
        deg_j = int(reach.candidate_degrees[c_idx])
        sig_j = float(sig_by_leaf[j])
        sw_j = float(sw_by_leaf[j])
        sig2 = sig_j * sig_j

        t_amp = np.where(
            a_j[: deg_j + 1] > 4.0 * sig2,
            np.sqrt(np.maximum(a_j[: deg_j + 1] - sig2, 0.0)),
            0.0,
        )
        rl_j = reach.r_l[c_idx, : deg_j + 1]
        rn_j = reach.r_cum[c_idx, : deg_j + 1]
        r_prev = float(rl_j[deg_j - 1]) if deg_j >= 1 else 0.0
        ratio = float(rl_j[deg_j]) / r_prev if r_prev > 0.0 else 1.0
        u_tail = (
            math.sqrt(max(sig2 - sw_j * sw_j, 0.0))
            * float(rl_j[deg_j])
            * max(1.0, ratio)
        )
        terms = t_amp * rl_j
        dropped = np.cumsum(terms[::-1])[::-1] - terms

        for n in range(deg_j, min_degree - 1, -1):
            cost = float(dropped[n]) + sig_j * float(rn_j[n]) + u_tail
            if cost < best_cost * (1.0 - tie_rel_tol):
                best_cost = cost
                best_lender = j
                best_deg = n

    return best_lender, best_deg, best_cost


@dataclass(frozen=True)
class ExtensionDiagnostics:
    """Section 8.2 diagnostic flags and measured quantities for an extension."""

    leaf_eta_flag: bool
    borrow_flag: bool
    leaf_geo_flag: bool
    sprime_flag: bool
    noisy_flag: bool
    unresolved_flag: bool
    max_leaf_eta: float
    max_borrow_metric: float
    max_near_face_jump_h2: float
    max_sprime_used: float
    n_tiny_leaves: int
    n_borrowed_leaves: int

    @property
    def any_flagged(self) -> bool:
        """Whether any diagnostic flag was raised."""
        return (
            self.leaf_eta_flag
            or self.borrow_flag
            or self.leaf_geo_flag
            or self.sprime_flag
            or self.noisy_flag
            or self.unresolved_flag
        )


@dataclass(frozen=True)
class LocalExtensionResult:
    """Output of :meth:`LocalCutCellExtension.extend`."""

    #: Nodal density on all filled leaves (inner, cut, outside layer), shape
    #: ``(n_filled, 512)``.
    density_filled: np.ndarray
    #: Lower corners of all filled leaves, shape ``(n_filled, 3)``.
    leaf_lower: np.ndarray
    #: Side length of every filled leaf, shape ``(n_filled,)``.
    leaf_h: np.ndarray
    #: Integer grid coordinates ``(ix, iy, iz)`` of all filled leaves, shape
    #: ``(n_filled, 3)``.
    leaf_grid_ijk: np.ndarray
    #: Flattened 3D coordinates of all filled-leaf Gauss nodes, shape ``(n_filled *
    #: 512, 3)``.
    nodes_filled: np.ndarray
    #: Chosen lender cut-leaf index per cut leaf, shape ``(n_cut,)``.
    chosen_lender: np.ndarray
    #: Chosen truncation degree per cut leaf, shape ``(n_cut,)``.
    chosen_degree: np.ndarray
    #: Absolute leaf error estimate ``eta + dropped`` per cut leaf, shape
    #: ``(n_cut,)``.
    leaf_eta_total: np.ndarray
    #: Global absolute source error estimate ``eta_abs`` across all leaves.
    eta_abs: float
    #: Diagnostic flags and summary statistics (Section 8.2).
    diagnostics: ExtensionDiagnostics


class LocalCutCellExtension:
    """Uniform-grid curved-cell local polynomial extension with tiny-leaf lender
    rule.

    Performs the geometry-only setup once per smooth body and uniform grid
    resolution ``N`` on ``[-1, 1]^3`` (leaf side ``h = 2 / N``), and then
    extends arbitrary clean or noisy sources ``f`` rapidly via :meth:`extend`.
    """

    def __init__(
        self,
        surface: ParametricSurface3D,
        n_per_axis: int = 16,
        *,
        outside_layer_width: float = 1.75,
        lender_search_limit: float = _LENDER_SEARCH_LIMIT,
        margin: int = 2,
        piece_gauss_order: int = 6,
        enforce_sprime_on_select: bool = False,
        workers: int = 1,
    ) -> None:
        self.surface = surface
        self.n_per_axis = int(n_per_axis)
        self.h = 2.0 / float(self.n_per_axis)
        self.origin = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        self.margin = int(margin)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.sample_spacing = 0.15 * self.h
        self.surface.ensure_samples(self.sample_spacing)

        # 1. Classify leaves on [-1 - margin*h, 1 + margin*h]^3
        grid_n = self.n_per_axis + 2 * self.margin
        self._grid_n = grid_n
        coords = np.arange(
            -self.margin, self.n_per_axis + self.margin, dtype=np.int64
        )
        gi, gj, gk = np.meshgrid(coords, coords, coords, indexing="ij")
        all_ijk = np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1)
        all_lo = self.origin[None, :] + self.h * all_ijk

        if self.surface.kind == "star":
            center_depth = self.surface.eval_inside_indicator(
                all_lo + 0.5 * self.h, sample_spacing=self.sample_spacing
            )
            # Conservative radius bound using linear_map singular values
            sv_min = float(sla.svdvals(self.surface.linear_map)[-1])
            reach_r = (0.5 * math.sqrt(3.0) / max(sv_min, 0.1) + 0.25) * self.h
            cls = np.where(center_depth > 0.0, 2, 0).astype(np.int8)
            near = np.flatnonzero(np.abs(center_depth) < reach_r)
        else:
            center_depth = self.surface.find_foot_points(
                all_lo + 0.5 * self.h, sample_spacing=self.sample_spacing
            ).depth
            cls = np.where(center_depth > 0.0, 2, 0).astype(np.int8)
            reach_r = (0.5 * math.sqrt(3.0) + 1.0e-9) * self.h
            near = np.flatnonzero(np.abs(center_depth) < reach_r)

        assert self.surface._sample_points is not None
        s_ijk = np.floor(
            (self.surface._sample_points - self.origin[None, :]) / self.h
        ).astype(np.int64)
        has_wall = np.zeros(len(all_ijk), dtype=bool)
        has_wall[self._key(s_ijk)] = True
        near = np.union1d(near, np.flatnonzero(has_wall))

        lat_9 = _tensor_points(np.linspace(0.0, 1.0, 9))
        inside_mask = np.repeat((cls == 2)[:, None], _NODES_PER_BOX, axis=1)
        node_depths = np.full(
            (len(all_ijk), _NODES_PER_BOX), np.nan, dtype=np.float64
        )
        self.body_scale = max(float(np.max(center_depth)), 0.5 * self.h)

        for start in range(0, len(near), 256):
            batch = near[start : start + 256]
            x_nod = (
                all_lo[batch][:, None, :] + self.h * _BOX_NODES[None, :, :]
            ).reshape(-1, 3)
            d_nod = self.surface.eval_inside_indicator(
                x_nod, sample_spacing=self.sample_spacing
            ).reshape(len(batch), _NODES_PER_BOX)
            x_lat = (all_lo[batch][:, None, :] + self.h * lat_9[None, :, :]).reshape(
                -1, 3
            )
            d_lat = self.surface.eval_inside_indicator(
                x_lat, sample_spacing=self.sample_spacing
            ).reshape(len(batch), len(lat_9))
            inside_mask[batch] = d_nod >= 0.0
            node_depths[batch] = d_nod
            self.body_scale = max(self.body_scale, float(np.max(d_nod)))
            mn = np.minimum(d_nod.min(axis=1), d_lat.min(axis=1))
            mx = np.maximum(d_nod.max(axis=1), d_lat.max(axis=1))
            cls[batch] = np.where(
                has_wall[batch] | ((mn < 0.0) & (mx > 0.0)),
                1,
                np.where(mx > 0.0, 2, 0),
            )

        self.inner_grid_ids = np.flatnonzero(cls == 2)
        self.cut_grid_ids = np.flatnonzero(cls == 1)
        self.n_inner = len(self.inner_grid_ids)
        self.n_cut = len(self.cut_grid_ids)

        # Build lookup from grid key to active row index (inner: 0..n_inner-1, cut:
        # n_inner..n_inner+n_cut-1)
        self._grid_to_active = np.full(len(all_ijk), -1, dtype=np.int64)
        self._grid_to_active[self.inner_grid_ids] = np.arange(
            self.n_inner, dtype=np.int64
        )
        self._grid_to_active[self.cut_grid_ids] = self.n_inner + np.arange(
            self.n_cut, dtype=np.int64
        )

        self._active_ijk = np.concatenate(
            [all_ijk[self.inner_grid_ids], all_ijk[self.cut_grid_ids]], axis=0
        )
        self._active_lo = np.concatenate(
            [all_lo[self.inner_grid_ids], all_lo[self.cut_grid_ids]], axis=0
        )
        self.active_inside = np.concatenate(
            [inside_mask[self.inner_grid_ids], inside_mask[self.cut_grid_ids]],
            axis=0,
        )
        self._cut_node_depths = node_depths[self.cut_grid_ids]

        # 2. Compute cut pieces and fit candidate boxes
        def _build_one_cut(
            k: int,
        ) -> tuple[CutPieceGeometry, CutCellFitRecord | None]:
            lo_k = self._active_lo[self.n_inner + k]
            piece = compute_cut_piece(
                self.surface,
                lo_k,
                self.h,
                n_gauss=piece_gauss_order,
                sample_spacing=self.sample_spacing,
            )
            out_mask = ~self.active_inside[self.n_inner + k]
            out_nodes = lo_k[None, :] + self.h * _BOX_NODES[out_mask]

            def _query_nodes(
                b_lo: np.ndarray,
                b_hi: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray]:
                return self._connected_inside_nodes(k, piece, b_lo, b_hi)

            fit_k = _fit_single_cut_leaf(
                k,
                piece,
                _query_nodes,
                out_nodes,
                self.body_scale,
                enforce_sprime_on_select=enforce_sprime_on_select,
            )
            return piece, fit_k

        if int(workers) > 1 and self.n_cut > 4:
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                built = list(pool.map(_build_one_cut, range(self.n_cut)))
        else:
            built = [_build_one_cut(k) for k in range(self.n_cut)]

        self.pieces: list[CutPieceGeometry] = [item[0] for item in built]
        self.fits: list[CutCellFitRecord | None] = [item[1] for item in built]
        self.shares = np.array([p.share for p in self.pieces], dtype=np.float64)
        self.volumes = np.array([p.volume for p in self.pieces], dtype=np.float64)

        # 3. Build outside layer (Section 5)
        self.outside_grid_ids, self.outside_donors = self._build_outside_layer(
            all_ijk, all_lo, cls, center_depth
        )
        self.n_outside = len(self.outside_grid_ids)
        self.n_filled = self.n_inner + self.n_cut + self.n_outside

        self.filled_ijk = np.concatenate(
            [self._active_ijk, all_ijk[self.outside_grid_ids]], axis=0
        )
        self.filled_lo = np.concatenate(
            [self._active_lo, all_lo[self.outside_grid_ids]], axis=0
        )
        self.filled_h = np.full(self.n_filled, self.h, dtype=np.float64)
        # Donor cut-leaf index for every cut and outside-layer leaf
        self.layer_donor_cut = np.concatenate(
            [np.arange(self.n_cut, dtype=np.int64), self.outside_donors], axis=0
        )

        # 4. Precompute 26-neighbor cut-leaf lists & geometry-only lender reach for
        # tiny leaves
        self.tiny_indices = np.flatnonzero(
            (self.shares < self.lender_search_limit)
            | np.array([f is None for f in self.fits], dtype=bool)
        )
        self.neighbor_cuts: list[np.ndarray] = self._build_cut_neighbors()
        self.reach_by_tiny: dict[int, LenderReachData] = (
            self._precompute_tiny_reach()
        )

    def _key(self, ijk: np.ndarray) -> np.ndarray:
        """Convert integer cell coordinates ``(..., 3)`` to flat grid index."""
        j = np.asarray(ijk, dtype=np.int64) + self.margin
        n = self._grid_n
        return (j[..., 0] * n + j[..., 1]) * n + j[..., 2]

    def _connected_inside_nodes(
        self,
        cut_idx: int,
        piece: CutPieceGeometry,
        box_lo: np.ndarray,
        box_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Collect inside Gauss nodes in ``[box_lo, box_hi]`` linked to *piece*."""
        x_axes: list[np.ndarray] = []
        cell_axes: list[np.ndarray] = []
        loc_axes: list[np.ndarray] = []
        for a in range(3):
            c_min = max(
                math.floor((box_lo[a] - self.origin[a]) / self.h) - 1, -self.margin
            )
            c_max = min(
                math.floor((box_hi[a] - self.origin[a]) / self.h) + 1,
                self.n_per_axis + self.margin - 1,
            )
            if c_max < c_min:
                return np.zeros(0, dtype=np.int64), np.zeros(
                    (0, 3), dtype=np.float64
                )
            c_arr = np.arange(c_min, c_max + 1, dtype=np.int64)
            z = self.origin[a] + self.h * (c_arr[:, None] + _UNIT_NODES[None, :])
            keep = (z >= box_lo[a]) & (z <= box_hi[a])
            if not keep.any():
                return np.zeros(0, dtype=np.int64), np.zeros(
                    (0, 3), dtype=np.float64
                )
            x_axes.append(z[keep])
            cell_axes.append(np.repeat(c_arr, _Q).reshape(-1, _Q)[keep])
            loc_axes.append(
                np.tile(np.arange(_Q, dtype=np.int64), (len(c_arr), 1))[keep]
            )

        ci, cj, ck = np.meshgrid(
            cell_axes[0], cell_axes[1], cell_axes[2], indexing="ij"
        )
        li, lj, lk = np.meshgrid(
            loc_axes[0], loc_axes[1], loc_axes[2], indexing="ij"
        )
        g_keys = (
            (ci + self.margin) * self._grid_n + (cj + self.margin)
        ) * self._grid_n + (ck + self.margin)
        act_rows = self._grid_to_active[g_keys]
        loc_idx = (li * _Q + lj) * _Q + lk
        used = act_rows >= 0
        flat_num = np.where(used, act_rows * _NODES_PER_BOX + loc_idx, -1)
        used[used] = self.active_inside.reshape(-1)[flat_num[used]]
        if not used.any():
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

        lbl_res = ndimage_label(used, np.ones((3, 3, 3), dtype=np.int8))
        assert isinstance(lbl_res, tuple)
        parts = np.asarray(lbl_res[0], dtype=np.int64)
        n_parts = int(lbl_res[1])
        if n_parts > 1:
            own_row = self.n_inner + cut_idx
            own_counts = np.bincount(
                parts[used & (act_rows == own_row)], minlength=n_parts + 1
            )[1:]
            if own_counts.any():
                keep_part = 1 + int(np.argmax(own_counts))
            else:
                gx, gy, gz = np.meshgrid(
                    x_axes[0], x_axes[1], x_axes[2], indexing="ij"
                )
                d2 = (
                    (gx - piece.centroid[0]) ** 2
                    + (gy - piece.centroid[1]) ** 2
                    + (gz - piece.centroid[2]) ** 2
                )
                d2_masked = np.where(used, d2, math.inf)
                keep_part = int(parts.ravel()[int(np.argmin(d2_masked))])
            used &= parts == keep_part

        ii, jj, kk = np.nonzero(used)
        coords = np.stack([x_axes[0][ii], x_axes[1][jj], x_axes[2][kk]], axis=1)
        indices = flat_num[ii, jj, kk].astype(np.int64)
        return indices, coords

    def _build_outside_layer(
        self,
        all_ijk: np.ndarray,
        all_lo: np.ndarray,
        cls: np.ndarray,
        center_depth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select outside-layer leaves and assign each to a donor cut leaf (Section
        5).
        """
        assert self.surface._sample_points is not None
        assert self.surface._sample_tree is not None

        h = self.h
        delta = self.outside_layer_width
        out_cand = np.flatnonzero(
            (cls == 0)
            & (
                np.abs(center_depth)
                < (0.5 * math.sqrt(3.0) + delta + 1.0) * h + self.sample_spacing
            )
        )
        grid_to_cut = np.full(len(all_ijk), -1, dtype=np.int64)
        grid_to_cut[self.cut_grid_ids] = np.arange(self.n_cut, dtype=np.int64)

        selected_grid: list[int] = []
        selected_donor: list[int] = []

        # Map each outside candidate to 26-neighbors
        max_c = self.n_per_axis + self.margin - 1
        min_c = -self.margin

        for g_id in out_cand:
            lo_g = all_lo[g_id]
            ctr_g = lo_g + 0.5 * h
            ijk_g = all_ijk[g_id]

            # Distance to nearest boundary sample
            near_s = self.surface._sample_tree.query_ball_point(
                ctr_g, (0.5 * math.sqrt(3.0) + delta) * h + self.sample_spacing
            )
            donor = -1
            within_delta = False
            if near_s:
                pts_s = self.surface._sample_points[near_s]
                gap = np.maximum(np.maximum(lo_g - pts_s, pts_s - (lo_g + h)), 0.0)
                dist = np.linalg.norm(gap, axis=1)
                k_min = int(np.argmin(dist))
                if float(dist[k_min]) < delta * h:
                    within_delta = True
                    s_pt = pts_s[k_min]
                    c_ijk = np.floor((s_pt - self.origin) / h).astype(np.int64)
                    if np.all(c_ijk >= min_c) and np.all(c_ijk <= max_c):
                        c_key = int(self._key(c_ijk))
                        donor = int(grid_to_cut[c_key])

            # Check whether it touches an inner or cut leaf
            nbr_ijk = ijk_g[None, :] + _NEIGHBOR_OFFSETS_26
            valid = np.all((nbr_ijk >= min_c) & (nbr_ijk <= max_c), axis=1)
            nbr_keys = self._key(nbr_ijk[valid])
            touches_active = bool(np.any(cls[nbr_keys] > 0))

            if not (within_delta or touches_active):
                continue

            if donor < 0:
                nbr_cuts = grid_to_cut[nbr_keys]
                nbr_cuts = nbr_cuts[nbr_cuts >= 0]
                if len(nbr_cuts) > 0:
                    # Largest-volume touching cut leaf, lowest index on ties
                    vols = self.volumes[nbr_cuts]
                    best_local = int(np.argmax(vols))
                    donor = int(nbr_cuts[best_local])
                elif near_s:
                    # Fallback to nearest cut leaf by centre
                    cut_ctrs = self._active_lo[self.n_inner :] + 0.5 * h
                    donor = int(
                        np.argmin(np.sum((cut_ctrs - ctr_g[None, :]) ** 2, axis=1))
                    )
                else:
                    continue

            selected_grid.append(int(g_id))
            selected_donor.append(donor)

        return (
            np.asarray(selected_grid, dtype=np.int64),
            np.asarray(selected_donor, dtype=np.int64),
        )

    def _build_cut_neighbors(self) -> list[np.ndarray]:
        """Return sorted 26-neighbor cut-leaf indices for every cut leaf."""
        grid_to_cut = np.full(self._grid_n**3, -1, dtype=np.int64)
        grid_to_cut[self.cut_grid_ids] = np.arange(self.n_cut, dtype=np.int64)
        min_c = -self.margin
        max_c = self.n_per_axis + self.margin - 1
        cut_ijk = self._active_ijk[self.n_inner :]
        out: list[np.ndarray] = []
        for k in range(self.n_cut):
            nbr = cut_ijk[k][None, :] + _NEIGHBOR_OFFSETS_26
            ok = np.all((nbr >= min_c) & (nbr <= max_c), axis=1)
            c_ids = grid_to_cut[self._key(nbr[ok])]
            c_ids = np.sort(c_ids[c_ids >= 0])
            out.append(c_ids)
        return out

    def _precompute_tiny_reach(self) -> dict[int, LenderReachData]:
        """Precompute reach arrays for every tiny leaf (``share < L_s``)."""
        reach_map: dict[int, LenderReachData] = {}
        if len(self.tiny_indices) == 0:
            return reach_map

        # Collect outside sub-nodes (0, 2, 5, 7)^3 for each tiny leaf and its outside
        # children
        sub_box_nodes = _BOX_NODES[_SUB_NODES_64_IDX]
        for k_raw in self.tiny_indices:
            k = int(k_raw)
            child_rows = np.flatnonzero(
                self.layer_donor_cut == k
            )  # indices into [cut, outside]
            if len(child_rows) > 0:
                los = self.filled_lo[self.n_inner + child_rows]
                z_out = (
                    los[:, None, :] + self.h * sub_box_nodes[None, :, :]
                ).reshape(-1, 3)
                d_out = self.surface.find_foot_points(
                    z_out, sample_spacing=self.sample_spacing
                ).depth
                keep = (d_out < 0.0) & (d_out > -0.3 * self.h)
                z_out, d_out = z_out[keep], d_out[keep]
            else:
                z_out = np.zeros((0, 3), dtype=np.float64)
                d_out = np.zeros(0, dtype=np.float64)

            cands: list[int] = []
            if self.fits[k] is not None:
                cands.append(k)
            for nb_j in self.neighbor_cuts[k]:
                if self.fits[int(nb_j)] is not None:
                    cands.append(int(nb_j))

            reach_map[k] = _compute_lender_reach(
                leaf_idx=k,
                leaf_lower=self._active_lo[self.n_inner + k],
                leaf_h=self.h,
                piece=self.pieces[k],
                outside_points=z_out,
                outside_depths=d_out,
                candidate_lenders=cands,
                fits=self.fits,
            )
        return reach_map

    def sample_source_nodes(
        self,
        rhs_fn: Callable[[np.ndarray], np.ndarray],
        *,
        noise_eps: float = 0.0,
        noise_seed: int = 79,
    ) -> np.ndarray:
        """Evaluate *rhs_fn* on all interior nodes (inner then cut) with optional
        noise.
        """
        n_act = self.n_inner + self.n_cut
        f_act = np.zeros((n_act, _NODES_PER_BOX), dtype=np.float64)
        coords_act = (
            self._active_lo[:, None, :] + self.h * _BOX_NODES[None, :, :]
        ).reshape(-1, 3)
        in_flat = self.active_inside.reshape(-1)
        f_in = np.asarray(rhs_fn(coords_act[in_flat]), dtype=np.float64).reshape(-1)
        if noise_eps > 0.0:
            f_in = add_nodal_noise(f_in, noise_eps, noise_seed)
        f_act.reshape(-1)[in_flat] = f_in
        return f_act

    def extend(
        self,
        rhs_fn_or_values: Callable[[np.ndarray], np.ndarray] | np.ndarray,
        *,
        lender_mode: Literal[
            "lender", "none", "largest_neighbor_fixed_degree"
        ] = "lender",
        noise_eps: float = 0.0,
        noise_seed: int = 79,
        exact_on_tiny: bool = False,
        legacy_limit: float = _LENDER_SEARCH_LIMIT,
        potential_scale_m: float = 1.0,
    ) -> LocalExtensionResult:
        """Extend a source to all filled leaves using the local fit and lender rule.

        Parameters
        ----------
        rhs_fn_or_values:
            Either a callable ``f(x)`` taking ``(m, 3)`` points or a pre-sampled
            array of shape ``(n_inner + n_cut, 512)`` holding interior node values.
        lender_mode:
            - ``"lender"`` (default): Section 4 tiny-leaf lender rule with
              degree chosen AT the borrowing leaf.
            - ``"none"``: negative control where every tiny leaf keeps its own fit.
            - ``"largest_neighbor_fixed_degree"``: older rule of Section 8.1
              where a leaf with share below *legacy_limit* adopts the polynomial
              and degree of its largest-volume neighbor cut leaf (face neighbors
              first).
        noise_eps:
            Relative Gaussian noise amplitude (Section 10.3) when *rhs_fn_or_values*
            is callable.
        noise_seed:
            Random seed for nodal noise (default ``79``).
        exact_on_tiny:
            If ``True`` (requires callable *rhs_fn_or_values*), replace density on
            tiny leaves (``share < L_s``) and their outside children with exact
            ``f`` values (reference benchmark).
        legacy_limit:
            Share threshold used only when
            ``lender_mode="largest_neighbor_fixed_degree"``.
        potential_scale_m:
            Reference potential scale :math:`M` for Section 8.2 diagnostic flags.

        Returns
        -------
        LocalExtensionResult
            Extended nodal density on all filled leaves, chosen lenders/degrees,
            leaf error estimates, and diagnostics.
        """
        if callable(rhs_fn_or_values):
            rhs_callable: Callable[[np.ndarray], np.ndarray] | None = (
                rhs_fn_or_values
            )
            f_act = self.sample_source_nodes(
                rhs_fn_or_values, noise_eps=noise_eps, noise_seed=noise_seed
            )
        else:
            rhs_callable = None
            f_act = np.asarray(rhs_fn_or_values, dtype=np.float64).reshape(
                self.n_inner + self.n_cut, _NODES_PER_BOX
            )
        f_flat = f_act.reshape(-1)

        # 1. Solve least-squares fit on every cut leaf that has an admissible box
        c_full_list: list[np.ndarray | None] = [None] * self.n_cut
        d_full_list: list[np.ndarray | None] = [None] * self.n_cut
        a_list: list[np.ndarray | None] = [None] * self.n_cut
        sig_arr = np.zeros(self.n_cut, dtype=np.float64)
        sw_arr = np.zeros(self.n_cut, dtype=np.float64)
        rms_arr = np.zeros(self.n_cut, dtype=np.float64)
        own_deg = np.full(self.n_cut, 3, dtype=np.int64)
        own_eta = np.zeros(self.n_cut, dtype=np.float64)
        own_dropped = np.zeros(self.n_cut, dtype=np.float64)

        for k in range(self.n_cut):
            fk = self.fits[k]
            if fk is None:
                continue
            c_k, d_k, sig_k, sw_k, a_k, rms_k = fk.solve_source(f_flat)
            c_full_list[k] = c_k
            d_full_list[k] = d_k
            a_list[k] = a_k
            sig_arr[k] = sig_k
            sw_arr[k] = sw_k
            rms_arr[k] = rms_k
            deg_k, _, drop_k = select_ordinary_leaf_degree(fk, d_k, a_k, sig_k, sw_k)
            own_deg[k] = deg_k
            own_eta[k] = fk.compute_eta(c_k, d_k, rms_k)
            own_dropped[k] = drop_k

        # 2. Choose (lender, degree) for every cut leaf
        chosen_lender = np.arange(self.n_cut, dtype=np.int64)
        chosen_degree = own_deg.copy()

        if lender_mode == "lender":
            for k_raw in self.tiny_indices:
                k = int(k_raw)
                reach = self.reach_by_tiny[k]
                if len(reach.candidate_lenders) > 0:
                    j_sel, n_sel, _ = select_lender_and_degree(
                        reach, a_list, sig_arr, sw_arr
                    )
                    chosen_lender[k] = j_sel
                    chosen_degree[k] = n_sel
        elif lender_mode == "largest_neighbor_fixed_degree":
            cut_ijk = self._active_ijk[self.n_inner :]
            for k in range(self.n_cut):
                if self.shares[k] < legacy_limit or self.fits[k] is None:
                    nbrs = [
                        int(j)
                        for j in self.neighbor_cuts[k]
                        if self.fits[int(j)] is not None
                    ]
                    if not nbrs:
                        continue
                    face_nbrs = [
                        j
                        for j in nbrs
                        if int(np.sum(np.abs(cut_ijk[j] - cut_ijk[k]))) == 1
                    ]
                    pool = face_nbrs if face_nbrs else nbrs
                    best_j = max(pool, key=lambda j: (self.volumes[j], -j))
                    chosen_lender[k] = best_j
                    chosen_degree[k] = own_deg[best_j]
        elif lender_mode != "none":
            raise ValueError(f"unsupported lender_mode {lender_mode!r}")

        # 3. Evaluate polynomial density on cut leaves and outside-layer leaves
        density = np.zeros((self.n_filled, _NODES_PER_BOX), dtype=np.float64)
        density[: self.n_inner] = f_act[: self.n_inner]

        trunc_coeffs: list[np.ndarray | None] = [None] * self.n_cut
        for k in range(self.n_cut):
            j = int(chosen_lender[k])
            fj = self.fits[j]
            dj = d_full_list[j]
            if fj is None or dj is None:
                continue
            trunc_coeffs[k] = fj.truncated_coefficients(dj, int(chosen_degree[k]))

        for row_off, donor_k in enumerate(self.layer_donor_cut):
            k = int(donor_k)
            j = int(chosen_lender[k])
            fj = self.fits[j]
            ck = trunc_coeffs[k]
            if fj is None or ck is None:
                continue
            lo_leaf = self.filled_lo[self.n_inner + row_off]
            density[self.n_inner + row_off] = _eval_poly_on_leaf_nodes(
                ck, fj.degree, fj.box_lower, fj.box_upper, lo_leaf, self.h
            )

        if exact_on_tiny:
            if rhs_callable is None:
                raise ValueError("exact_on_tiny=True requires a callable rhs_fn")
            tiny_mask = self.shares < self.lender_search_limit
            for row_off, donor_k in enumerate(self.layer_donor_cut):
                if tiny_mask[int(donor_k)]:
                    lo_leaf = self.filled_lo[self.n_inner + row_off]
                    pts = lo_leaf[None, :] + self.h * _BOX_NODES
                    density[self.n_inner + row_off] = np.asarray(
                        rhs_callable(pts), dtype=np.float64
                    ).reshape(_NODES_PER_BOX)

        # 4. Compute Section 8.2 diagnostic flags and global eta_abs
        leaf_eta_total = own_eta + own_dropped
        # Inner leaf truncation error estimate from 8^3 Legendre tail
        inner_eta_max = _estimate_inner_leaf_eta(density[: self.n_inner], self.h)
        eta_abs = max(
            float(np.max(leaf_eta_total)) if len(leaf_eta_total) else 0.0,
            inner_eta_max,
        )
        m_ref = max(float(potential_scale_m), 1.0e-30)

        max_borrow = 0.0
        max_jump_h2 = 0.0
        check_borrow = (self.shares < 1.0e-2) | (
            chosen_lender != np.arange(self.n_cut)
        )
        for k in np.flatnonzero(check_borrow):
            fk = self.fits[int(k)]
            d_k = d_full_list[int(k)]
            if fk is None or d_k is None:
                continue
            c_own = fk.truncated_coefficients(d_k, int(own_deg[int(k)]))
            lo_k = self._active_lo[self.n_inner + int(k)]
            f_own_nodes = _eval_poly_on_leaf_nodes(
                c_own, fk.degree, fk.box_lower, fk.box_upper, lo_k, self.h
            )
            diff_nodes = density[self.n_inner + int(k)] - f_own_nodes
            if len(fk.piece.points) > 0:
                val_diff = _interp_leaf_nodes_to_points(
                    diff_nodes, lo_k, self.h, fk.piece.points
                )
                l2_diff = fk.w_k * float(
                    np.linalg.norm(np.sqrt(fk.piece.weights) * val_diff)
                )
            else:
                l2_diff = 0.0
            max_borrow = max(max_borrow, float(own_eta[int(k)]) + l2_diff)

        # Near-boundary face jumps for borrow flag
        face_idx = FaceJumpIndex(self.filled_ijk, self.filled_lo, self.h)
        if len(face_idx.axis) > 0:
            near_faces = np.flatnonzero(
                np.abs(
                    self.surface.find_foot_points(
                        face_idx.centers, sample_spacing=self.sample_spacing
                    ).depth
                )
                <= 0.8 * self.h
            )
            if len(near_faces) > 0:
                j_vals = face_idx.jumps(density, near_faces)
                max_jump_h2 = float(np.max(j_vals)) * (self.h * self.h)
        borrow_metric = max_borrow + 1.0e-4 * max_jump_h2

        max_sprime_used = 0.0
        for k in range(self.n_cut):
            j = int(chosen_lender[k])
            fj = self.fits[j]
            if fj is not None:
                max_sprime_used = max(
                    max_sprime_used, float(fj.s_prime_by_deg[int(chosen_degree[k])])
                )

        f_scale = max(float(np.max(np.abs(f_act))), 1.0e-30)
        noisy_flag = bool(np.any(sig_arr > 1.0e-4 * f_scale))
        unresolved_flag = False
        for k in range(self.n_cut):
            ak = a_list[k]
            fk = self.fits[k]
            if ak is not None and fk is not None and fk.degree >= 3:
                top_e = max(float(ak[fk.degree]), float(ak[fk.degree - 1]))
                low_e = max(float(ak[0]), float(ak[1]), 1.0e-300)
                if top_e > 1.0e-6 * low_e and top_e > 16.0 * sig_arr[k] * sig_arr[k]:
                    unresolved_flag = True
                    break

        diag = ExtensionDiagnostics(
            leaf_eta_flag=bool(np.any(leaf_eta_total > 1.0e-8 * m_ref)),
            borrow_flag=borrow_metric > 1.0e-8 * m_ref,
            leaf_geo_flag=any(f is None or f.leaf_geo for f in self.fits),
            sprime_flag=max_sprime_used > _MAX_NOISE_GAIN,
            noisy_flag=noisy_flag,
            unresolved_flag=unresolved_flag,
            max_leaf_eta=float(np.max(leaf_eta_total))
            if len(leaf_eta_total)
            else 0.0,
            max_borrow_metric=borrow_metric,
            max_near_face_jump_h2=max_jump_h2,
            max_sprime_used=max_sprime_used,
            n_tiny_leaves=len(self.tiny_indices),
            n_borrowed_leaves=int(np.sum(chosen_lender != np.arange(self.n_cut))),
        )

        nodes_filled = (
            self.filled_lo[:, None, :] + self.h * _BOX_NODES[None, :, :]
        ).reshape(-1, 3)

        return LocalExtensionResult(
            density_filled=density,
            leaf_lower=self.filled_lo.copy(),
            leaf_h=self.filled_h.copy(),
            leaf_grid_ijk=self.filled_ijk.copy(),
            nodes_filled=nodes_filled,
            chosen_lender=chosen_lender,
            chosen_degree=chosen_degree,
            leaf_eta_total=leaf_eta_total,
            eta_abs=eta_abs,
            diagnostics=diag,
        )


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


# ---------------------------------------------------------------------------
# Section 4: Face jump index, panel-splitting rule, and direct misfit test
# ---------------------------------------------------------------------------


class FaceJumpIndex:
    """Faces of filled uniform-grid leaves and their ``8 x 8`` density jumps."""

    def __init__(
        self,
        leaf_ijk: np.ndarray,
        leaf_lower: np.ndarray,
        h: float,
    ) -> None:
        self.h = float(h)
        ijk = np.asarray(leaf_ijk, dtype=np.int64)
        lo_leaf = np.asarray(leaf_lower, dtype=np.float64)
        n_leaves = len(ijk)
        if n_leaves == 0:
            self.left = np.zeros(0, dtype=np.int64)
            self.right = np.zeros(0, dtype=np.int64)
            self.axis = np.zeros(0, dtype=np.int64)
            self.face_lo = np.zeros((0, 3), dtype=np.float64)
            self.centers = np.zeros((0, 3), dtype=np.float64)
            self.tree: cKDTree | None = None
            return

        lo_c = int(ijk.min()) - 1
        hi_c = int(ijk.max()) + 2
        span = hi_c - lo_c + 1
        key_grid = np.full((span, span, span), -1, dtype=np.int64)
        key_grid[tuple((ijk - lo_c).T)] = np.arange(n_leaves, dtype=np.int64)

        left_list: list[np.ndarray] = []
        right_list: list[np.ndarray] = []
        ax_list: list[np.ndarray] = []
        for a in range(3):
            nbr_hi = ijk.copy()
            nbr_hi[:, a] += 1
            r_hi = key_grid[tuple((nbr_hi - lo_c).T)]
            left_list.append(np.arange(n_leaves, dtype=np.int64))
            right_list.append(r_hi)
            ax_list.append(np.full(n_leaves, a, dtype=np.int64))

            nbr_lo = ijk.copy()
            nbr_lo[:, a] -= 1
            no_lo = np.flatnonzero(key_grid[tuple((nbr_lo - lo_c).T)] < 0)
            left_list.append(np.full(len(no_lo), -1, dtype=np.int64))
            right_list.append(no_lo.astype(np.int64))
            ax_list.append(np.full(len(no_lo), a, dtype=np.int64))

        self.left = np.concatenate(left_list)
        self.right = np.concatenate(right_list)
        self.axis = np.concatenate(ax_list)
        owner = np.where(self.left >= 0, self.left, self.right)
        self.face_lo = lo_leaf[owner].copy()
        idx = np.arange(len(owner))
        has_left = self.left >= 0
        self.face_lo[idx[has_left], self.axis[has_left]] += self.h
        c_off = np.full((len(owner), 3), 0.5 * self.h, dtype=np.float64)
        c_off[idx, self.axis] = 0.0
        self.centers = self.face_lo + c_off
        self.tree = cKDTree(self.centers)

        gu, gv = np.meshgrid(_UNIT_NODES, _UNIT_NODES, indexing="ij")
        self._face_uv = np.stack([gu.ravel(), gv.ravel()], axis=1)
        # 28 boundary-edge points on [0, 1]^2 (for edge_only_uncrossed mode)
        edge_pts = np.concatenate(
            [
                np.stack([_UNIT_NODES, np.zeros(_Q)], axis=1),
                np.stack([_UNIT_NODES, np.ones(_Q)], axis=1),
                np.stack([np.zeros(_Q), _UNIT_NODES], axis=1),
                np.stack([np.ones(_Q), _UNIT_NODES], axis=1),
            ],
            axis=0,
        )
        self._edge_uv = edge_pts

    def face_points(self, face_ids: np.ndarray) -> np.ndarray:
        """Return the ``64`` Gauss points ``(n_faces, 64, 3)`` on *face_ids*."""
        f_ids = np.asarray(face_ids, dtype=np.int64)
        pts = np.empty((len(f_ids), 64, 3), dtype=np.float64)
        for a in range(3):
            mask = self.axis[f_ids] == a
            if not mask.any():
                continue
            others = [b for b in range(3) if b != a]
            pts[mask, :, a] = 0.0
            pts[mask, :, others[0]] = self._face_uv[:, 0]
            pts[mask, :, others[1]] = self._face_uv[:, 1]
        return self.face_lo[f_ids][:, None, :] + self.h * pts

    def face_edge_points(self, face_ids: np.ndarray) -> np.ndarray:
        """Return the ``32`` perimeter edge points ``(n_faces, 32, 3)`` on
        *face_ids*.
        """
        f_ids = np.asarray(face_ids, dtype=np.int64)
        pts = np.empty((len(f_ids), len(self._edge_uv), 3), dtype=np.float64)
        for a in range(3):
            mask = self.axis[f_ids] == a
            if not mask.any():
                continue
            others = [b for b in range(3) if b != a]
            pts[mask, :, a] = 0.0
            pts[mask, :, others[0]] = self._edge_uv[:, 0]
            pts[mask, :, others[1]] = self._edge_uv[:, 1]
        return self.face_lo[f_ids][:, None, :] + self.h * pts

    def _side_trace(
        self, density: np.ndarray, face_ids: np.ndarray, right: bool
    ) -> np.ndarray:
        """Evaluate left or right leaf polynomial traces on ``8 x 8`` face nodes."""
        f_ids = np.asarray(face_ids, dtype=np.int64)
        rows = (self.right if right else self.left)[f_ids]
        out = np.zeros((len(f_ids), 64), dtype=np.float64)
        end_w = _FACE_END_LAGRANGE_8[0 if right else 1]
        for a in range(3):
            k = np.flatnonzero((self.axis[f_ids] == a) & (rows >= 0))
            if len(k) == 0:
                continue
            block = np.moveaxis(density[rows[k]].reshape(-1, _Q, _Q, _Q), a + 1, 1)
            out[k] = np.einsum("i,lijk->ljk", end_w, block).reshape(-1, 64)
        return out

    def jumps(self, density: np.ndarray, face_ids: np.ndarray) -> np.ndarray:
        """Return face density jumps ``J(y) = |F_left(y) - F_right(y)|`` of shape
        ``(n_faces, 64)``.
        """
        return np.abs(
            self._side_trace(density, face_ids, right=False)
            - self._side_trace(density, face_ids, right=True)
        )


def compute_panel_jump_indicator(
    mesh: SurfacePanelMesh,
    faces: FaceJumpIndex,
    density: np.ndarray,
    *,
    kappa: float = _DEFAULT_PANEL_KAPPA,
    weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Section 6 panel jump indicator ``theta(e)`` for every panel.

    .. math::

       \\theta(e) = \\kappa (L_e / 2)^2
       \\max_{y:\\, d(y) \\le L_e} J(y)\\, w(\\beta)\\, \\rho(2 d(y) / L_e)^{-16}.

    Parameters
    ----------
    mesh:
        Surface panel mesh (typically order 16).
    faces:
        :class:`FaceJumpIndex` of filled leaves.
    density:
        Filled-leaf nodal density, shape ``(n_filled, 512)``.
    kappa:
        Baseline kink constant (default ``4.8418e-4``).
    weight_mode:
        Weight factor choice:

        - ``"sin"`` (default): baseline
          :math:`w(\\beta) = |\\sin\\beta| = \\sqrt{1 - n_{\\text{axis}}^2}`.
        - ``"two_sin2"``: analytical factor-of-2 constant correction
          :math:`w(\\beta) = 2 \\sin^2\\beta = 2 (1 - n_{\\text{axis}}^2)`
          for two-sided extensions across :math:`S`.
        - ``"unit"``: :math:`w(\\beta) = 1`.
    edge_only_uncrossed:
        If ``True``, faces that do not cross the boundary surface :math:`S`
        have their distance read only from their 4 perimeter edges (where the
        potential is non-smooth) rather than interior face points, reducing
        over-refinement on smooth faces parallel to :math:`S`.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``(theta, worst_face_id, worst_distance)`` of length ``mesh.n_panels``.
    """
    n_pan = mesh.n_panels
    theta = np.zeros(n_pan, dtype=np.float64)
    worst_face = np.full(n_pan, -1, dtype=np.int64)
    worst_dist = np.zeros(n_pan, dtype=np.float64)
    if n_pan == 0 or faces.tree is None or len(faces.axis) == 0:
        return theta, worst_face, worst_dist

    g_p, _ = _cached_leggauss(mesh.order)
    half_gap = float(np.diff(g_p).max() / 4.0) if mesh.order >= 2 else 0.0475

    centers = mesh.nodes.mean(axis=1)
    radii = np.sqrt(
        np.sum((mesh.nodes - centers[:, None, :]) ** 2, axis=2).max(axis=1)
    )
    side_l = mesh.side_lengths
    near_lists = faces.tree.query_ball_point(
        centers, radii + side_l + 0.7072 * faces.h
    )

    # Unique active faces across all panels
    all_near = np.unique(
        np.concatenate(
            [np.asarray(lst, dtype=np.int64) for lst in near_lists if len(lst) > 0]
            or [np.zeros(0, dtype=np.int64)]
        )
    )
    if len(all_near) == 0:
        return theta, worst_face, worst_dist

    pos = np.full(len(faces.axis), -1, dtype=np.int64)
    pos[all_near] = np.arange(len(all_near), dtype=np.int64)
    j_all = faces.jumps(density, all_near)
    y_all = faces.face_points(all_near)
    jm_all = j_all.max(axis=1)
    ax_all = faces.axis[all_near]
    cen_all = faces.centers[all_near]

    # Optional crossing classification for edge_only_uncrossed
    crossed_all = np.ones(len(all_near), dtype=bool)
    perim_mask = np.zeros((_Q, _Q), dtype=bool)
    perim_mask[0, :] = True
    perim_mask[-1, :] = True
    perim_mask[:, 0] = True
    perim_mask[:, -1] = True
    perim_flat = perim_mask.ravel()
    if edge_only_uncrossed:
        d_face = mesh.surface.find_foot_points(
            y_all.reshape(-1, 3), sample_spacing=0.2 * faces.h
        ).depth.reshape(len(all_near), 64)
        crossed_all = (d_face.min(axis=1) <= 0.0) & (d_face.max(axis=1) >= 0.0)

    for e in range(n_pan):
        cand_f = np.asarray(near_lists[e], dtype=np.int64)
        if len(cand_f) == 0:
            continue
        p_idx = pos[cand_f]
        l_e = float(side_l[e])
        r2 = 2.0 / max(l_e, 1.0e-30)
        px = mesh.nodes[e]  # (p^2, 3)
        pn = mesh.normals[e]  # (p^2, 3)

        # Upper bound per face for branch-and-bound pruning
        diff_c = cen_all[p_idx][:, None, :] - px[None, :, :]
        d_c = (
            np.sqrt(np.min(np.sum(diff_c * diff_c, axis=2), axis=1))
            - 0.7072 * faces.h
            - half_gap * l_e
        )
        ub = np.where(
            d_c > l_e,
            0.0,
            jm_all[p_idx] * (_rho_bernstein(np.maximum(d_c, 0.0) * r2) ** -16.0),
        )
        if weight_mode == "two_sin2":
            ub = 2.0 * ub
        order = np.argsort(-ub)

        best = 0.0
        best_f = -1
        best_d = 0.0
        for idx_o in order:
            if float(ub[idx_o]) <= best:
                break
            loc_f = int(p_idx[idx_o])
            if edge_only_uncrossed and (not crossed_all[loc_f]):
                pts_f = y_all[loc_f][perim_flat]
                j_f = j_all[loc_f][perim_flat]
            else:
                pts_f = y_all[loc_f]
                j_f = j_all[loc_f]
            active_y = j_f > (best * (0.5 if weight_mode == "two_sin2" else 1.0))
            if not active_y.any():
                continue
            yf = pts_f[active_y]
            jf = j_f[active_y]
            d2 = np.sum((yf[:, None, :] - px[None, :, :]) ** 2, axis=2)
            jm_idx = np.argmin(d2, axis=1)
            dist = np.maximum(
                np.sqrt(d2[np.arange(len(yf)), jm_idx]) - half_gap * l_e, 0.0
            )
            in_range = dist <= l_e
            if not in_range.any():
                continue
            dist_r = dist[in_range]
            val = jf[in_range] * (_rho_bernstein(dist_r * r2) ** -16.0)
            n_ax = pn[jm_idx[in_range], ax_all[loc_f]]
            sin2 = np.maximum(1.0 - n_ax * n_ax, 0.0)
            if weight_mode == "sin":
                val = val * np.sqrt(sin2)
            elif weight_mode == "two_sin2":
                val = val * (2.0 * sin2)
            loc_best_i = int(np.argmax(val))
            loc_best = float(val[loc_best_i])
            if loc_best > best:
                best = loc_best
                best_f = int(cand_f[idx_o])
                best_d = float(dist_r[loc_best_i])

        theta[e] = kappa * ((0.5 * l_e) ** 2) * best
        worst_face[e] = best_f
        worst_dist[e] = best_d

    return theta, worst_face, worst_dist


@dataclass(frozen=True)
class PanelRefinementResult:
    """Result of adaptive jump-driven or direct-misfit surface panel refinement."""

    mesh: SurfacePanelMesh
    theta: np.ndarray
    limit: float
    n_base_panels: int
    n_final_panels: int
    max_level_reached: int
    panel_flag: bool


def adapt_panels_by_face_jumps(
    base_mesh: SurfacePanelMesh,
    faces: FaceJumpIndex,
    density: np.ndarray,
    *,
    b_max: float,
    eta_abs: float,
    eps: float = _DEFAULT_PANEL_EPS,
    c_eta: float = _DEFAULT_PANEL_C,
    kappa: float = _DEFAULT_PANEL_KAPPA,
    max_level: int = 3,
    weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
) -> PanelRefinementResult:
    """Refine surface panels where nearby volume-density face jumps exceed *limit*
    (Section 6).

    Splits any panel with :math:`\\theta(e) > \\max(\\varepsilon M_b, c
    \\eta_{\\text{abs}})`
    into four sub-panels in parameter space, up to *max_level* subdivisions.
    """
    n_base = base_mesh.n_panels
    limit = max(float(eps) * float(b_max), float(c_eta) * float(eta_abs))

    done_ch: list[np.ndarray] = []
    done_box: list[np.ndarray] = []
    done_lvl: list[np.ndarray] = []
    done_theta: list[np.ndarray] = []

    todo_mesh = base_mesh
    for lvl in range(max_level + 1):
        if todo_mesh.n_panels == 0:
            break
        th, _, _ = compute_panel_jump_indicator(
            todo_mesh,
            faces,
            density,
            kappa=kappa,
            weight_mode=weight_mode,
            edge_only_uncrossed=edge_only_uncrossed,
        )
        split = (
            (th > limit)
            if lvl < max_level
            else np.zeros(todo_mesh.n_panels, dtype=bool)
        )
        keep = ~split
        if keep.any():
            done_ch.append(todo_mesh.charts[keep])
            done_box.append(todo_mesh.boxes[keep])
            done_lvl.append(np.full(int(np.sum(keep)), lvl, dtype=np.int64))
            done_theta.append(th[keep])
        if not split.any():
            break
        s_ch = todo_mesh.charts[split]
        s_box = todo_mesh.boxes[split]
        u_m = 0.5 * (s_box[:, 0] + s_box[:, 1])
        v_m = 0.5 * (s_box[:, 2] + s_box[:, 3])
        q_boxes = np.concatenate(
            [
                np.stack(q, axis=1)
                for q in (
                    (s_box[:, 0], u_m, s_box[:, 2], v_m),
                    (u_m, s_box[:, 1], s_box[:, 2], v_m),
                    (s_box[:, 0], u_m, v_m, s_box[:, 3]),
                    (u_m, s_box[:, 1], v_m, s_box[:, 3]),
                )
            ],
            axis=0,
        )
        todo_mesh = base_mesh.surface.build_panel_mesh(
            np.tile(s_ch, 4),
            q_boxes,
            order=base_mesh.order,
            levels=np.full(len(q_boxes), lvl + 1, dtype=np.int64),
        )

    final_ch = np.concatenate(done_ch, axis=0)
    final_box = np.concatenate(done_box, axis=0)
    final_lvl = np.concatenate(done_lvl, axis=0)
    final_th = np.concatenate(done_theta, axis=0)
    final_mesh = base_mesh.surface.build_panel_mesh(
        final_ch, final_box, order=base_mesh.order, levels=final_lvl
    )
    return PanelRefinementResult(
        mesh=final_mesh,
        theta=final_th,
        limit=limit,
        n_base_panels=n_base,
        n_final_panels=final_mesh.n_panels,
        max_level_reached=int(final_lvl.max()) if len(final_lvl) else 0,
        panel_flag=bool(float(final_th.max()) > 1.0e-8 * max(float(b_max), 1.0e-30))
        if len(final_th)
        else False,
    )


def direct_panel_misfit(
    mesh: SurfacePanelMesh,
    trace_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Evaluate ``max |g - I g|`` on ``8 x 8`` extra points per panel (Section 6
    direct test).

    For each panel, evaluates ``trace_fn`` at both the ``p x p`` Gauss nodes
    and the ``8 x 8`` extra check points (ends ``[-1, 1]`` and midpoints of
    node gaps 2, 5, 7, 9, 11, 14 for ``p = 16``), and returns the maximum
    interpolation defect per panel.
    """
    p = mesh.order
    g_p, _ = _cached_leggauss(p)
    if p == 16:
        extra_1d = _DIRECT_EXTRA_1D
    else:
        mids = 0.5 * (g_p[1:] + g_p[:-1])
        pick = np.unique(np.linspace(0, len(mids) - 1, 6).astype(np.int64))
        extra_1d = np.concatenate([[-1.0], mids[pick], [1.0]])
    lx = _lagrange_matrix_1d(g_p, extra_1d)
    eu, ev = np.meshgrid(extra_1d, extra_1d, indexing="ij")
    eu_f, ev_f = eu.ravel(), ev.ravel()
    n_ext = len(eu_f)

    hu = 0.5 * (mesh.boxes[:, 1] - mesh.boxes[:, 0])
    hv = 0.5 * (mesh.boxes[:, 3] - mesh.boxes[:, 2])
    u0 = 0.5 * (mesh.boxes[:, 0] + mesh.boxes[:, 1])
    v0 = 0.5 * (mesh.boxes[:, 2] + mesh.boxes[:, 3])
    u_all = (u0[:, None] + hu[:, None] * eu_f[None, :]).ravel()
    v_all = (v0[:, None] + hv[:, None] * ev_f[None, :]).ravel()
    ch_all = np.repeat(mesh.charts, n_ext)
    extra_pts = mesh.surface.eval_jet(ch_all, u_all, v_all)[:, 0, :]

    all_pts = np.concatenate([mesh.nodes.reshape(-1, 3), extra_pts], axis=0)
    g_all = np.asarray(trace_fn(all_pts), dtype=np.float64).reshape(-1)
    n_nod = mesh.n_nodes
    g_nod = g_all[:n_nod].reshape(mesh.n_panels, p, p)
    g_ext = g_all[n_nod:].reshape(mesh.n_panels, n_ext)
    interp = np.einsum("ai,eij,bj->eab", lx, g_nod, lx).reshape(mesh.n_panels, n_ext)
    return np.max(np.abs(g_ext - interp), axis=1)


def adapt_panels_by_direct_misfit(
    base_mesh: SurfacePanelMesh,
    trace_fn: Callable[[np.ndarray], np.ndarray],
    *,
    b_max: float,
    eta_abs: float,
    eps: float = _DEFAULT_PANEL_EPS,
    c_eta: float = _DEFAULT_PANEL_C,
    max_level: int = 3,
) -> PanelRefinementResult:
    """Refine surface panels using the direct ``8 x 8`` extra-point trace misfit
    test.
    """
    n_base = base_mesh.n_panels
    limit = max(float(eps) * float(b_max), float(c_eta) * float(eta_abs))
    done_ch: list[np.ndarray] = []
    done_box: list[np.ndarray] = []
    done_lvl: list[np.ndarray] = []
    done_err: list[np.ndarray] = []

    todo_mesh = base_mesh
    for lvl in range(max_level + 1):
        if todo_mesh.n_panels == 0:
            break
        err = direct_panel_misfit(todo_mesh, trace_fn)
        split = (
            (err > limit)
            if lvl < max_level
            else np.zeros(todo_mesh.n_panels, dtype=bool)
        )
        keep = ~split
        if keep.any():
            done_ch.append(todo_mesh.charts[keep])
            done_box.append(todo_mesh.boxes[keep])
            done_lvl.append(np.full(int(np.sum(keep)), lvl, dtype=np.int64))
            done_err.append(err[keep])
        if not split.any():
            break
        s_ch = todo_mesh.charts[split]
        s_box = todo_mesh.boxes[split]
        u_m = 0.5 * (s_box[:, 0] + s_box[:, 1])
        v_m = 0.5 * (s_box[:, 2] + s_box[:, 3])
        q_boxes = np.concatenate(
            [
                np.stack(q, axis=1)
                for q in (
                    (s_box[:, 0], u_m, s_box[:, 2], v_m),
                    (u_m, s_box[:, 1], s_box[:, 2], v_m),
                    (s_box[:, 0], u_m, v_m, s_box[:, 3]),
                    (u_m, s_box[:, 1], v_m, s_box[:, 3]),
                )
            ],
            axis=0,
        )
        todo_mesh = base_mesh.surface.build_panel_mesh(
            np.tile(s_ch, 4),
            q_boxes,
            order=base_mesh.order,
            levels=np.full(len(q_boxes), lvl + 1, dtype=np.int64),
        )

    final_ch = np.concatenate(done_ch, axis=0)
    final_box = np.concatenate(done_box, axis=0)
    final_lvl = np.concatenate(done_lvl, axis=0)
    final_err = np.concatenate(done_err, axis=0)
    final_mesh = base_mesh.surface.build_panel_mesh(
        final_ch, final_box, order=base_mesh.order, levels=final_lvl
    )
    return PanelRefinementResult(
        mesh=final_mesh,
        theta=final_err,
        limit=limit,
        n_base_panels=n_base,
        n_final_panels=final_mesh.n_panels,
        max_level_reached=int(final_lvl.max()) if len(final_lvl) else 0,
        panel_flag=bool(float(final_err.max()) > 1.0e-8 * max(float(b_max), 1.0e-30))
        if len(final_err)
        else False,
    )


# ---------------------------------------------------------------------------
# Section 5: Multi-level volume potential & surface double-layer BIE solver
# ---------------------------------------------------------------------------


def _resample_box_density_3d(
    f_boxes: np.ndarray, target_nodes_1d: np.ndarray
) -> np.ndarray:
    """Resample ``(n_box, 512)`` degree-7 leaf polynomials onto ``m^3`` 1D nodes."""
    mat = legvander(target_nodes_1d, _Q - 1) @ _LEG_VANDER_8_INV  # (m, 8)
    arr = f_boxes.reshape(-1, _Q, _Q, _Q)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, 8, 8, m)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, 8, m, m)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, m, m, m)
    return arr.reshape(len(f_boxes), -1)


def _eval_volume_potential_multilevel(
    leaf_lower: np.ndarray,
    leaf_h: np.ndarray,
    density: np.ndarray,
    targets: np.ndarray,
    *,
    fmm_tol: float = 1.0e-12,
    workers: int = 1,
) -> np.ndarray:
    """Evaluate 3D Laplace volume potential ``V[F]`` for uniform or adaptive leaves.

    Uses :class:`~volumential.fmm.classical_kernels_native.AdaptiveClassicalFMM`
    for the global far sum, then replaces near leaves (Chebyshev gap below
    ``2.0 h_leaf``) with exact integrals via
    :func:`~volumential.tables.identity.identity_cardinal_rows` (gap ``< 0.35 h``)
    and box-grouped upsampled 20-, 16-, 12-, and 10-point tensor Gauss rules.
    """
    lo = np.asarray(leaf_lower, dtype=np.float64).reshape(-1, 3)
    hs = np.asarray(leaf_h, dtype=np.float64).reshape(-1)
    f_arr = np.asarray(density, dtype=np.float64).reshape(-1, _NODES_PER_BOX)
    tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    n_tgt = len(tgt)
    out = np.zeros(n_tgt, dtype=np.float64)
    if n_tgt == 0 or len(lo) == 0:
        return out

    # Filter non-zero leaves
    used = np.flatnonzero(np.any(f_arr != 0.0, axis=1))
    if len(used) == 0:
        return out
    lo = lo[used]
    hs = hs[used]
    f_arr = f_arr[used]

    # 1. Global 8-point Gauss sum via AdaptiveClassicalFMM (or direct for tiny sizes)
    w8_3d = np.einsum("i,j,k->ijk", _W8, _W8, _W8).ravel() / 8.0
    src_pts = (lo[:, None, :] + hs[:, None, None] * _BOX_NODES[None, :, :]).reshape(
        -1, 3
    )
    charges = (f_arr * (hs**3)[:, None] * w8_3d[None, :]).reshape(-1)

    if len(src_pts) * n_tgt <= 1_500_000:
        pot_all, _, _ = classical_direct_eval(
            src_pts.T,
            targets=tgt.T,
            charges=charges,
            kernel="laplace",
            normalization="green",
            pg=1,
        )
        out[:] = pot_all
    else:
        fmm = AdaptiveClassicalFMM(
            src_pts.T,
            tgt.T,
            kernel="laplace",
            tol=fmm_tol,
            normalization="green",
        )
        out[:] = fmm.evaluate(charges=charges, pg=1).pot

    # 2. Box-grouped near-field correction using a spatial tree on targets
    tgt_tree = cKDTree(tgt)
    centers = lo + 0.5 * hs[:, None]
    w8_unit = w8_3d / (4.0 * math.pi)
    pts8_sq = np.einsum("ij,ij->i", _BOX_NODES, _BOX_NODES)
    neg2_pts8_t = -2.0 * _BOX_NODES.T

    # Precompute upsampled tensor Gauss rules for [0.35, 0.5), [0.5, 1.0),
    # [1.0, 1.5), [1.5, 2.0)
    ring_rules: list[
        tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for order_q, lo_g, hi_g in (
        (20, 0.35, 0.5),
        (16, 0.5, 1.0),
        (12, 1.0, 1.5),
        (10, 1.5, 2.0),
    ):
        g_q, w_q = _cached_leggauss(order_q)
        pts_q = _tensor_points(0.5 * (g_q + 1.0))
        pts_q_sq = np.einsum("ij,ij->i", pts_q, pts_q)
        w_q3 = np.einsum("i,j,k->ijk", w_q, w_q, w_q).ravel() / (32.0 * math.pi)
        ring_rules.append((lo_g, hi_g, g_q, pts_q_sq, -2.0 * pts_q.T, w_q3))

    exact_ti_parts: list[np.ndarray] = []
    exact_bi_parts: list[np.ndarray] = []

    for b in range(len(lo)):
        hb = float(hs[b])
        cand = tgt_tree.query_ball_point(centers[b], math.sqrt(3.0) * 2.55 * hb)
        if not cand:
            continue
        ti = np.asarray(cand, dtype=np.int64)
        u_rel = (tgt[ti] - lo[b][None, :]) / hb
        gap = np.max(np.maximum(np.maximum(-u_rel, u_rel - 1.0), 0.0), axis=1)
        near_m = gap < 2.0
        if not near_m.any():
            continue
        ti = ti[near_m]
        u_rel = u_rel[near_m]
        gap = gap[near_m]
        hb2 = hb * hb

        # Subtract naive 8-point Gauss sum for all near targets of box b
        u_sq = np.einsum("ij,ij->i", u_rel, u_rel)
        r2_8 = u_rel @ neg2_pts8_t + u_sq[:, None] + pts8_sq[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_r8 = np.where(
                r2_8 > 1.0e-28, 1.0 / np.sqrt(np.maximum(r2_8, 1.0e-300)), 0.0
            )
        out[ti] -= hb2 * (inv_r8 @ (f_arr[b] * w8_unit))

        # Collect exact (gap < 0.35) pairs for large-batch identity_cardinal_rows
        m_ex = gap < 0.35
        if m_ex.any():
            exact_ti_parts.append(ti[m_ex])
            exact_bi_parts.append(np.full(int(np.sum(m_ex)), b, dtype=np.int64))

        # Add upsampled Gauss rings (resample box b once, multiply via BLAS GEMM)
        for lo_g, hi_g, g_q, pts_q_sq, neg2_pts_q_t, w_q3 in ring_rules:
            m_q = (gap >= lo_g) & (gap < hi_g)
            if not m_q.any():
                continue
            fb_q = _resample_box_density_3d(f_arr[b : b + 1], g_q)[0] * w_q3
            ur_q = u_rel[m_q]
            r2 = ur_q @ neg2_pts_q_t + u_sq[m_q][:, None] + pts_q_sq[None, :]
            np.sqrt(np.maximum(r2, 1.0e-300), out=r2)
            np.reciprocal(r2, out=r2)
            out[ti[m_q]] += hb2 * (r2 @ fb_q)

    # 3. Batched exact integrals for gap < 0.35 h_b (2048 rows per chunk)
    if exact_ti_parts:
        ex_ti = np.concatenate(exact_ti_parts)
        ex_bi = np.concatenate(exact_bi_parts)
        starts = list(range(0, len(ex_ti), 2048))

        def _eval_exact_chunk(start: int) -> tuple[np.ndarray, np.ndarray]:
            sl = slice(start, start + 2048)
            ti_c = ex_ti[sl]
            bi_c = ex_bi[sl]
            u_rel_c = (tgt[ti_c] - lo[bi_c]) / hs[bi_c, None]
            rows = identity_cardinal_rows(u_rel_c, _Q)
            vals = (hs[bi_c] ** 2) * np.einsum("ij,ij->i", rows, f_arr[bi_c])
            return ti_c, vals

        if int(workers) > 1 and len(starts) > 1:
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                for ti_c, vals in pool.map(_eval_exact_chunk, starts):
                    np.add.at(out, ti_c, vals)
        else:
            for start in starts:
                ti_c, vals = _eval_exact_chunk(start)
                np.add.at(out, ti_c, vals)

    return out


def _duffy_4triangle_panel_weights(
    surface: ParametricSurface3D,
    chart: int,
    box: np.ndarray,
    u_star: float,
    v_star: float,
    target_pt: np.ndarray,
    *,
    panel_order: int,
    duffy_order: int = 10,
    sinh_beta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4-triangle Polar/Sinh-Duffy double-layer weights on one panel.

    Returns ``(k_weights, interp_weights)`` where ``k_weights`` has shape
    ``(n_quad,)`` holding :math:`K(x, y_q) dS_q` and ``interp_weights`` has
    shape ``(n_quad, p^2)`` mapping panel nodal values to quadrature points.
    """
    u0, u1, v0, v1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    g_d, w_d = _cached_leggauss(duffy_order)
    t_01 = 0.5 * (g_d + 1.0)
    wt_01 = 0.5 * w_d

    if sinh_beta > 0.0:
        # Sinh radial clustering near r = 0 for off-surface close evaluation
        s_scale = math.sinh(sinh_beta)
        r_vals = np.sinh(sinh_beta * t_01) / s_scale
        dr_dt = (sinh_beta * np.cosh(sinh_beta * t_01)) / s_scale
        wr_vals = wt_01 * dr_dt
    else:
        r_vals = t_01
        wr_vals = wt_01

    rr, ss = np.meshgrid(r_vals, t_01, indexing="ij")
    w_rs = np.outer(wr_vals, wt_01).ravel()
    rr_f = rr.ravel()
    ss_f = ss.ravel()

    # 4 triangles connecting (u_star, v_star) to the 4 edges of [u0, u1] x [v0, v1]
    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    jac_parts: list[np.ndarray] = []
    corners = (
        (u0, v0, u1, v0),
        (u1, v0, u1, v1),
        (u1, v1, u0, v1),
        (u0, v1, u0, v0),
    )
    for ax, ay, bx, by in corners:
        det = abs((ax - u_star) * (by - v_star) - (ay - v_star) * (bx - u_star))
        if det <= 1.0e-28:
            continue
        ex = (1.0 - ss_f) * ax + ss_f * bx
        ey = (1.0 - ss_f) * ay + ss_f * by
        u_parts.append(u_star + rr_f * (ex - u_star))
        v_parts.append(v_star + rr_f * (ey - v_star))
        jac_parts.append(det * rr_f * w_rs)

    if not u_parts:
        return np.zeros(0, dtype=np.float64), np.zeros(
            (0, panel_order * panel_order), dtype=np.float64
        )

    u_all = np.concatenate(u_parts)
    v_all = np.concatenate(v_parts)
    j_all = np.concatenate(jac_parts)
    jet = surface.eval_jet(np.full(len(u_all), chart, dtype=np.int64), u_all, v_all)
    normals, area = surface.eval_normals_and_area(jet)
    diff = target_pt[None, :] - jet[:, 0, :]
    r2 = np.sum(diff * diff, axis=1)
    r3 = np.maximum(r2, 1.0e-300) ** 1.5
    k_val = np.sum(diff * normals, axis=1) / (4.0 * math.pi * r3)
    k_weights = k_val * area * j_all

    # 2D Lagrange interpolation weights from p x p Gauss nodes of panel
    g_p, _ = _cached_leggauss(panel_order)
    tu = 2.0 * (u_all - u0) / (u1 - u0) - 1.0
    tv = 2.0 * (v_all - v0) / (v1 - v0) - 1.0
    lu = _lagrange_matrix_1d(g_p, tu)  # (nq, p)
    lv = _lagrange_matrix_1d(g_p, tv)  # (nq, p)
    interp = (lu[:, :, None] * lv[:, None, :]).reshape(
        len(u_all), panel_order * panel_order
    )
    return k_weights, interp


@lru_cache(maxsize=16)
def _canonical_self_panel_duffy_rule(
    panel_order: int, duffy_order: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute canonical ``[-1, 1]^2`` sinh-edge Polar-Duffy rule for all nodes.

    Uses a Gudermannian (``sinh``) parametrization along each of the four panel
    edges split at the perpendicular projection of ``(xi0, eta0)`` so sliver
    triangles near outer Gauss nodes are integrated to machine precision.

    Returns ``(xi_all, eta_all, ref_w, ref_interp)`` with shapes
    ``(p^2, n_q)``, ``(p^2, n_q)``, ``(p^2, n_q)``, and ``(p^2, n_q, p^2)``
    where ``n_q = 8 * duffy_order**2``.
    """
    p = int(panel_order)
    p2 = p * p
    g_p, _ = _cached_leggauss(p)
    gu, gv = np.meshgrid(g_p, g_p, indexing="ij")
    xi0, eta0 = gu.ravel(), gv.ravel()
    g_d, w_d = _cached_leggauss(duffy_order)
    t_01 = 0.5 * (g_d + 1.0)
    wt_01 = 0.5 * w_d
    n_d = int(duffy_order)
    n_seg = n_d * n_d
    n_q = 8 * n_seg

    xi_all = np.empty((p2, n_q), dtype=np.float64)
    eta_all = np.empty((p2, n_q), dtype=np.float64)
    ref_w = np.empty((p2, n_q), dtype=np.float64)

    # 4 edges: (fixed_axis, fixed_val, d_perp, c_proj)
    edge_specs = (
        (1, -1.0, eta0 + 1.0, xi0),
        (1, 1.0, 1.0 - eta0, xi0),
        (0, -1.0, xi0 + 1.0, eta0),
        (0, 1.0, 1.0 - xi0, eta0),
    )
    seg_idx = 0
    for fixed_ax, fval, d_perp, c_proj in edge_specs:
        for sgn, span in ((-1.0, c_proj + 1.0), (1.0, 1.0 - c_proj)):
            sl = slice(seg_idx * n_seg, (seg_idx + 1) * n_seg)
            seg_idx += 1
            um = np.arcsinh(span / d_perp)  # (p2,)
            u_s = um[:, None] * t_01[None, :]  # (p2, n_d)
            sv = c_proj[:, None] + sgn * d_perp[:, None] * np.sinh(u_s)
            sw = d_perp[:, None] * np.cosh(u_s) * (um[:, None] * wt_01[None, :])
            # Tensor product with radial r in [0, 1]: shape (p2, n_d, n_d)
            r_3d = t_01[None, :, None]
            w_3d = (
                d_perp[:, None, None]
                * (t_01 * wt_01)[None, :, None]
                * sw[:, None, :]
            )
            if fixed_ax == 1:
                ex = sv[:, None, :]
                ey = np.full_like(ex, fval)
            else:
                ex = np.full((p2, 1, n_d), fval, dtype=np.float64)
                ey = sv[:, None, :]
            xi_blk = xi0[:, None, None] + r_3d * (ex - xi0[:, None, None])
            eta_blk = eta0[:, None, None] + r_3d * (ey - eta0[:, None, None])
            xi_all[:, sl] = xi_blk.reshape(p2, n_seg)
            eta_all[:, sl] = eta_blk.reshape(p2, n_seg)
            ref_w[:, sl] = w_3d.reshape(p2, n_seg)

    lu = _lagrange_matrix_1d(g_p, xi_all.ravel()).reshape(p2, n_q, p)
    lv = _lagrange_matrix_1d(g_p, eta_all.ravel()).reshape(p2, n_q, p)
    ref_interp = (lu[:, :, :, None] * lv[:, :, None, :]).reshape(p2, n_q, p2)
    for arr in (xi_all, eta_all, ref_w, ref_interp):
        arr.setflags(write=False)
    return xi_all, eta_all, ref_w, ref_interp


_SELF_PANEL_DUFFY_CACHE: dict[tuple[int, int, int, bytes, bytes], np.ndarray] = {}
_NEAR_PANEL_BIE_CACHE: dict[tuple[int, int, bytes, bytes], csr_matrix] = {}


def _build_self_panel_duffy_matrices(
    mesh: SurfacePanelMesh,
    *,
    duffy_order: int = 10,
) -> np.ndarray:
    """Build per-panel ``(n_panels, p^2, p^2)`` self-interaction correction matrices.

    Uses a cached canonical ``[-1, 1]^2`` 4-triangle Polar-Duffy rule with one
    batched surface jet evaluation per panel, cached across repeated solves on
    the same panel mesh.
    """
    cache_key = (
        id(mesh.surface),
        mesh.order,
        int(duffy_order),
        mesh.charts.tobytes(),
        mesh.boxes.tobytes(),
    )
    cached = _SELF_PANEL_DUFFY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    n_pan = mesh.n_panels
    p = mesh.order
    p2 = p * p
    xi_all, eta_all, ref_w, ref_interp = _canonical_self_panel_duffy_rule(
        p, int(duffy_order)
    )
    n_q = xi_all.shape[1]
    corr = np.zeros((n_pan, p2, p2), dtype=np.float64)

    for e in range(n_pan):
        box = mesh.boxes[e]
        ch = int(mesh.charts[e])
        u0, u1, v0, v1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
        um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        x_e = mesh.nodes[e]
        n_e = mesh.normals[e]
        w_e = mesh.weights[e]

        # Naive off-diagonal Nystrom matrix on self panel
        diff = x_e[:, None, :] - x_e[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(r2, 1.0)
        k_naive = np.sum(diff * n_e[None, :, :], axis=2) / (
            4.0 * math.pi * (r2**1.5)
        )
        np.fill_diagonal(k_naive, 0.0)
        m_naive = k_naive * w_e[None, :]
        m_naive[np.arange(p2), np.arange(p2)] = -m_naive.sum(axis=1)

        # Batched Polar-Duffy evaluation for all p^2 target nodes on panel e
        u_eval = (um + hu * xi_all).ravel()
        v_eval = (vm + hv * eta_all).ravel()
        jet = mesh.surface.eval_jet(
            np.full(p2 * n_q, ch, dtype=np.int64), u_eval, v_eval
        )
        nrm_q, area_q = mesh.surface.eval_normals_and_area(jet)
        pts_q = jet[:, 0, :].reshape(p2, n_q, 3)
        nrm_q = nrm_q.reshape(p2, n_q, 3)
        area_q = area_q.reshape(p2, n_q)
        df_q = x_e[:, None, :] - pts_q
        r2_q = np.sum(df_q * df_q, axis=2)
        k_q = np.sum(df_q * nrm_q, axis=2) / (
            4.0 * math.pi * (np.maximum(r2_q, 1.0e-300) ** 1.5)
        )
        kw = k_q * area_q * (hu * hv) * ref_w  # (p2, n_q)
        m_duffy = np.einsum("iq,iqj->ij", kw, ref_interp)
        m_duffy[np.arange(p2), np.arange(p2)] -= kw.sum(axis=1)
        corr[e] = m_duffy - m_naive

    if len(_SELF_PANEL_DUFFY_CACHE) > 16:
        _SELF_PANEL_DUFFY_CACHE.clear()
    _SELF_PANEL_DUFFY_CACHE[cache_key] = corr
    return corr


def _build_near_panel_bie_correction(
    mesh: SurfacePanelMesh,
    *,
    far_ratio: float = 0.65,
    sinh_ratio: float = 0.14,
    upsample_order: int = 26,
    sinh_order: int = 10,
) -> csr_matrix:
    """Build sparse off-panel near-singular correction for ``(-1/2 + K) mu``.

    Uses vectorized upsampled Gauss quadrature for intermediate neighbors
    (``sinh_ratio * L <= d < far_ratio * L``) and batched projected-edge
    composite 1D-sinh quadrature for touching-edge nodes (``d < sinh_ratio * L``).
    """
    cache_key = (
        id(mesh.surface),
        mesh.order,
        mesh.charts.tobytes(),
        mesh.boxes.tobytes(),
    )
    cached = _NEAR_PANEL_BIE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    n_tot = mesh.n_nodes
    p = mesh.order
    p2 = p * p
    pts = mesh.nodes.reshape(n_tot, 3)
    pan_ctrs = mesh.nodes.mean(axis=1)
    pan_rads = np.sqrt(
        np.sum((mesh.nodes - pan_ctrs[:, None, :]) ** 2, axis=2).max(axis=1)
    )
    pt_tree = cKDTree(pts)
    g_p, _ = _cached_leggauss(p)

    # Upsampled rule (shared across all panels)
    g_up, w_up = _cached_leggauss(upsample_order)
    gu_u, gv_u = np.meshgrid(g_up, g_up, indexing="ij")
    wu_u, wv_u = np.meshgrid(w_up, w_up, indexing="ij")
    gu_f = gu_u.ravel()
    gv_f = gv_u.ravel()
    w2_f = (wu_u * wv_u).ravel()
    lu_u = _lagrange_matrix_1d(g_p, gu_f)
    lv_u = _lagrange_matrix_1d(g_p, gv_f)
    interp_up = (lu_u[:, :, None] * lv_u[:, None, :]).reshape(len(gu_f), p2)

    g_s, w_s = _cached_leggauss(sinh_order)
    t_01 = 0.5 * (g_s + 1.0)
    wt_01 = 0.5 * w_s

    def _sinh_1d_fast(
        a: float, b: float, c: float, sc: float
    ) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for sign, span in ((-1.0, c - a), (1.0, b - c)):
            if span <= 1.0e-15:
                continue
            um = math.asinh(span / sc)
            n_sub = max(1, math.ceil(um / 3.0))
            du = um / float(n_sub)
            u_starts = np.arange(n_sub, dtype=np.float64) * du
            u = (u_starts[:, None] + du * t_01[None, :]).ravel()
            wu = np.tile(du * wt_01, n_sub)
            xs.append(c + sign * sc * np.sinh(u))
            ws.append(sc * np.cosh(u) * wu)
        if not xs:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.concatenate(xs), np.concatenate(ws)

    rows_i: list[np.ndarray] = []
    cols_j: list[np.ndarray] = []
    vals_v: list[np.ndarray] = []

    for e in range(mesh.n_panels):
        l_e = float(mesh.side_lengths[e])
        cand_raw = pt_tree.query_ball_point(
            pan_ctrs[e], float(pan_rads[e]) + far_ratio * l_e
        )
        if not cand_raw:
            continue
        cand_pts = np.asarray(cand_raw, dtype=np.int64)
        cand_pts = cand_pts[cand_pts // p2 != e]
        if len(cand_pts) == 0:
            continue

        x_e = mesh.nodes[e]
        n_e = mesh.normals[e]
        w_e = mesh.weights[e]
        b_e = mesh.boxes[e]
        u0_b, u1_b, v0_b, v1_b = (
            float(b_e[0]),
            float(b_e[1]),
            float(b_e[2]),
            float(b_e[3]),
        )
        ch_e = int(mesh.charts[e])
        col_base = e * p2
        col_range = np.arange(col_base, col_base + p2, dtype=np.int64)

        xi_c = pts[cand_pts]
        diff_c = xi_c[:, None, :] - x_e[None, :, :]
        r2_c = np.sum(diff_c * diff_c, axis=2)
        jmin_c = np.argmin(r2_c, axis=1)
        dmin_c = np.sqrt(r2_c[np.arange(len(cand_pts)), jmin_c])

        m_up = (dmin_c >= sinh_ratio * l_e) & (dmin_c < far_ratio * l_e)
        m_sh = dmin_c < sinh_ratio * l_e

        if m_up.any():
            idx_u = cand_pts[m_up]
            hu = 0.5 * (u1_b - u0_b)
            hv = 0.5 * (v1_b - v0_b)
            um = 0.5 * (u0_b + u1_b)
            vm = 0.5 * (v0_b + v1_b)
            jet_u = mesh.surface.eval_jet(
                np.full(len(gu_f), ch_e, dtype=np.int64),
                um + hu * gu_f,
                vm + hv * gv_f,
            )
            nu, au = mesh.surface.eval_normals_and_area(jet_u)
            pu = jet_u[:, 0, :]
            wu = au * (hu * hv) * w2_f
            xu_t = pts[idx_u]
            df_u = xu_t[:, None, :] - pu[None, :, :]
            r2_u = np.sum(df_u * df_u, axis=2)
            k_up = (
                np.sum(df_u * nu[None, :, :], axis=2)
                / (4.0 * math.pi * (np.maximum(r2_u, 1.0e-300) ** 1.5))
            ) * wu[None, :]
            row_ex = k_up @ interp_up
            df_n = diff_c[m_up]
            r2_n = r2_c[m_up]
            k_nv = (
                np.sum(df_n * n_e[None, :, :], axis=2)
                / (4.0 * math.pi * (np.maximum(r2_n, 1.0e-300) ** 1.5))
            ) * w_e[None, :]
            delta = row_ex - k_nv
            diag = -np.sum(delta, axis=1)
            rows_i.append(np.repeat(idx_u, p2 + 1))
            cols_j.append(
                np.concatenate(
                    [np.tile(col_range, (len(idx_u), 1)), idx_u[:, None]], axis=1
                ).ravel()
            )
            vals_v.append(np.concatenate([delta, diag[:, None]], axis=1).ravel())

        if m_sh.any():
            idx_s = cand_pts[m_sh]
            m_s = len(idx_s)
            xs_t = pts[idx_s]
            jm_s = jmin_c[m_sh]
            u_s = 0.5 * (u0_b + u1_b) + 0.5 * (u1_b - u0_b) * g_p[jm_s // p]
            v_s = 0.5 * (v0_b + v1_b) + 0.5 * (v1_b - v0_b) * g_p[jm_s % p]
            ch_vec = np.full(m_s, ch_e, dtype=np.int64)
            # Vectorized projected Gauss-Newton for all m_s edge-close nodes
            for _ in range(5):
                jl = mesh.surface.eval_jet(ch_vec, u_s, v_s)
                rl = jl[:, 0, :] - xs_t
                xu_l, xv_l = jl[:, 1, :], jl[:, 2, :]
                huu = np.sum(xu_l * xu_l, axis=1)
                huv = np.sum(xu_l * xv_l, axis=1)
                hvv = np.sum(xv_l * xv_l, axis=1)
                det = huu * hvv - huv * huv
                ok_d = det > 1.0e-24
                gu_l = np.sum(rl * xu_l, axis=1)
                gv_l = np.sum(rl * xv_l, axis=1)
                safe_det = np.where(ok_d, det, 1.0)
                du_l = np.where(ok_d, (hvv * gu_l - huv * gv_l) / safe_det, 0.0)
                dv_l = np.where(ok_d, (huu * gv_l - huv * gu_l) / safe_det, 0.0)
                u_s = np.clip(u_s - du_l, u0_b, u1_b)
                v_s = np.clip(v_s - dv_l, v0_b, v1_b)
            j_fin = mesh.surface.eval_jet(ch_vec, u_s, v_s)
            h_d = np.linalg.norm(xs_t - j_fin[:, 0, :], axis=1)
            lu_sc = np.maximum(np.linalg.norm(j_fin[:, 1, :], axis=1), 1.0e-12)
            lv_sc = np.maximum(np.linalg.norm(j_fin[:, 2, :], axis=1), 1.0e-12)
            hu_arr = np.maximum(h_d / lu_sc, 1.0e-12)
            hv_arr = np.maximum(h_d / lv_sc, 1.0e-12)

            # Collect all quadrature points for this panel in one batch
            u_cat: list[np.ndarray] = []
            v_cat: list[np.ndarray] = []
            w_cat: list[np.ndarray] = []
            pt_ptrs = np.zeros(m_s + 1, dtype=np.int64)
            for q_loc in range(m_s):
                uv_q, uw_q = _sinh_1d_fast(
                    u0_b, u1_b, float(u_s[q_loc]), float(hu_arr[q_loc])
                )
                vv_q, vw_q = _sinh_1d_fast(
                    v0_b, v1_b, float(v_s[q_loc]), float(hv_arr[q_loc])
                )
                uu_g, vv_g = np.meshgrid(uv_q, vv_q, indexing="ij")
                w2_g = np.outer(uw_q, vw_q).ravel()
                u_cat.append(uu_g.ravel())
                v_cat.append(vv_g.ravel())
                w_cat.append(w2_g)
                pt_ptrs[q_loc + 1] = pt_ptrs[q_loc] + len(w2_g)

            tot_q = int(pt_ptrs[-1])
            if tot_q == 0:
                continue
            u_all = np.concatenate(u_cat)
            v_all = np.concatenate(v_cat)
            w_all = np.concatenate(w_cat)
            jet_q = mesh.surface.eval_jet(
                np.full(tot_q, ch_e, dtype=np.int64), u_all, v_all
            )
            nrm_q, area_q = mesh.surface.eval_normals_and_area(jet_q)
            owner = np.repeat(np.arange(m_s, dtype=np.int64), np.diff(pt_ptrs))
            df_q = xs_t[owner] - jet_q[:, 0, :]
            r2_q = np.sum(df_q * df_q, axis=1)
            kw_all = (
                np.sum(df_q * nrm_q, axis=1)
                / (4.0 * math.pi * (np.maximum(r2_q, 1.0e-300) ** 1.5))
            ) * (area_q * w_all)
            tu_q = 2.0 * (u_all - u0_b) / (u1_b - u0_b) - 1.0
            tv_q = 2.0 * (v_all - v0_b) / (v1_b - v0_b) - 1.0
            lu_q = _lagrange_matrix_1d(g_p, tu_q)
            lv_q = _lagrange_matrix_1d(g_p, tv_q)

            df_n = diff_c[m_sh]
            r2_n = r2_c[m_sh]
            k_nv = (
                np.sum(df_n * n_e[None, :, :], axis=2)
                / (4.0 * math.pi * (np.maximum(r2_n, 1.0e-300) ** 1.5))
            ) * w_e[None, :]
            row_ex_s = np.empty((m_s, p2), dtype=np.float64)
            for q_loc in range(m_s):
                s0, s1 = int(pt_ptrs[q_loc]), int(pt_ptrs[q_loc + 1])
                # Sum_q kw_q * lu_q[a] * lv_q[b] = (lu_q * kw_q[:, None]).T @ lv_q
                row_ex_s[q_loc] = (
                    (lu_q[s0:s1] * kw_all[s0:s1, None]).T @ lv_q[s0:s1]
                ).ravel()
            delta_s = row_ex_s - k_nv
            diag_s = -np.sum(delta_s, axis=1)
            rows_i.append(np.repeat(idx_s, p2 + 1))
            cols_j.append(
                np.concatenate(
                    [np.tile(col_range, (m_s, 1)), idx_s[:, None]], axis=1
                ).ravel()
            )
            vals_v.append(np.concatenate([delta_s, diag_s[:, None]], axis=1).ravel())

    if rows_i:
        near_csr = csr_matrix(
            (
                np.concatenate(vals_v),
                (np.concatenate(rows_i), np.concatenate(cols_j)),
            ),
            shape=(n_tot, n_tot),
        )
    else:
        near_csr = csr_matrix((n_tot, n_tot), dtype=np.float64)
    if len(_NEAR_PANEL_BIE_CACHE) > 16:
        _NEAR_PANEL_BIE_CACHE.clear()
    _NEAR_PANEL_BIE_CACHE[cache_key] = near_csr
    return near_csr


def _solve_surface_double_layer_bie(
    mesh: SurfacePanelMesh,
    g_rhs: np.ndarray,
    *,
    gmres_tol: float = 1.0e-11,
    fmm_tol: float = 1.0e-11,
    duffy_order: int = 10,
    maxiter: int = 80,
) -> tuple[np.ndarray, int]:
    """Solve ``(-1/2 + K) mu = g_rhs`` on *mesh* with ``D[1] = -1`` inside."""
    n_tot = mesh.n_nodes
    p2 = mesh.order * mesh.order
    pts = mesh.nodes.reshape(n_tot, 3)
    nrms = mesh.normals.reshape(n_tot, 3)
    wts = mesh.weights.reshape(n_tot)
    g_vec = np.asarray(g_rhs, dtype=np.float64).reshape(n_tot)

    # Precompute cached self-panel Duffy and off-panel near-singular corrections
    self_corr = _build_self_panel_duffy_matrices(mesh, duffy_order=duffy_order)
    near_corr = _build_near_panel_bie_correction(mesh)

    # Build reusable FMM (or direct matrix for small meshes)
    use_direct = n_tot <= 2400
    fmm: AdaptiveClassicalFMM | None = None
    k_mat_direct: np.ndarray | None = None
    if use_direct:
        diff = pts[:, None, :] - pts[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(r2, 1.0)
        k_mat = np.sum(diff * nrms[None, :, :], axis=2) / (4.0 * math.pi * (r2**1.5))
        np.fill_diagonal(k_mat, 0.0)
        k_mat_loc = k_mat * wts[None, :]
        k_mat_direct = k_mat_loc
        k_one = k_mat_loc.sum(axis=1)
    else:
        fmm = AdaptiveClassicalFMM(
            pts.T,
            kernel="laplace",
            tol=fmm_tol,
            normalization="green",
        )
        dip_one = (nrms * wts[:, None]).T
        k_one = fmm.evaluate(dipoles=dip_one, pg=1).pot

    iters = [0]

    def _matvec(mu: np.ndarray) -> np.ndarray:
        iters[0] += 1
        if use_direct:
            assert k_mat_direct is not None
            raw = k_mat_direct @ mu
        else:
            assert fmm is not None
            dip = (nrms * (wts * mu)[:, None]).T
            raw = fmm.evaluate(dipoles=dip, pg=1).pot
        # Global density subtraction: (-1/2 + K) mu = -mu + K[mu] - mu * K[1] +
        # self_corr + near_corr
        out = -mu + raw - mu * k_one
        mu_p = mu.reshape(mesh.n_panels, p2)
        out += np.einsum("eij,ej->ei", self_corr, mu_p).reshape(n_tot)
        out += near_corr @ mu
        return out

    class _DoubleLayerOp(LinearOperator):
        def __init__(self) -> None:
            super().__init__(dtype=np.dtype(np.float64), shape=(n_tot, n_tot))

        def _matvec(self, x: np.ndarray) -> np.ndarray:
            return _matvec(np.asarray(x, dtype=np.float64).reshape(n_tot))

    linop = _DoubleLayerOp()
    # Initial guess mu0 = -g (exact for a sphere up to smooth harmonic modes)
    sol, _info = gmres(
        linop,
        g_vec,
        x0=-g_vec,
        rtol=gmres_tol,
        atol=0.0,
        restart=40,
        maxiter=maxiter,
    )
    return sol, iters[0]


def _separable_sinh_panel_weights(
    surface: ParametricSurface3D,
    chart: int,
    box: np.ndarray,
    u_star: float,
    v_star: float,
    target_pt: np.ndarray,
    *,
    panel_order: int,
    sinh_order: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute separable 1D-sinh split double-layer weights on one surface panel."""
    u0, u1, v0, v1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    jet_s = surface.eval_jet(
        np.array([chart], dtype=np.int64),
        np.array([u_star], dtype=np.float64),
        np.array([v_star], dtype=np.float64),
    )[0]
    h_dist = float(np.linalg.norm(target_pt - jet_s[0]))
    lu_scale = max(float(np.linalg.norm(jet_s[1])), 1.0e-12)
    lv_scale = max(float(np.linalg.norm(jet_s[2])), 1.0e-12)
    hu_s = max(h_dist / lu_scale, 1.0e-12)
    hv_s = max(h_dist / lv_scale, 1.0e-12)

    g_d, w_d = _cached_leggauss(sinh_order)
    t_01 = 0.5 * (g_d + 1.0)
    wt_01 = 0.5 * w_d

    def _split_1d(
        a: float, b: float, c: float, sc: float
    ) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for sign, span in ((-1.0, c - a), (1.0, b - c)):
            if span <= 1.0e-15:
                continue
            um = math.asinh(span / sc)
            n_sub = max(1, math.ceil(um / 2.5))
            du = um / float(n_sub)
            u_starts = np.arange(n_sub, dtype=np.float64) * du
            u = (u_starts[:, None] + du * t_01[None, :]).ravel()
            wu = np.tile(du * wt_01, n_sub)
            xs.append(c + sign * sc * np.sinh(u))
            ws.append(sc * np.cosh(u) * wu)
        if not xs:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.concatenate(xs), np.concatenate(ws)

    uv, uw = _split_1d(u0, u1, u_star, hu_s)
    vv, vw = _split_1d(v0, v1, v_star, hv_s)
    if len(uv) == 0 or len(vv) == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, panel_order * panel_order), dtype=np.float64),
        )
    uu, vv_g = np.meshgrid(uv, vv, indexing="ij")
    w2 = np.outer(uw, vw).ravel()
    u_all = uu.ravel()
    v_all = vv_g.ravel()
    jet = surface.eval_jet(np.full(len(u_all), chart, dtype=np.int64), u_all, v_all)
    normals, area = surface.eval_normals_and_area(jet)
    diff = target_pt[None, :] - jet[:, 0, :]
    r2 = np.sum(diff * diff, axis=1)
    k_val = np.sum(diff * normals, axis=1) / (
        4.0 * math.pi * (np.maximum(r2, 1.0e-300) ** 1.5)
    )
    k_weights = k_val * area * w2

    g_p, _ = _cached_leggauss(panel_order)
    tu = 2.0 * (u_all - u0) / (u1 - u0) - 1.0
    tv = 2.0 * (v_all - v0) / (v1 - v0) - 1.0
    lu = _lagrange_matrix_1d(g_p, tu)
    lv = _lagrange_matrix_1d(g_p, tv)
    interp = (lu[:, :, None] * lv[:, None, :]).reshape(
        len(u_all), panel_order * panel_order
    )
    return k_weights, interp


def _eval_double_layer_interior(
    mesh: SurfacePanelMesh,
    mu: np.ndarray,
    targets: np.ndarray,
    *,
    fmm_tol: float = 1.0e-11,
    close_ratio: float = 1.05,
    duffy_order: int = 16,
) -> np.ndarray:
    """Evaluate interior double-layer potential ``D[mu](x)`` with density subtraction
    and sinh-Duffy.
    """
    tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    n_tgt = len(tgt)
    if n_tgt == 0:
        return np.zeros(0, dtype=np.float64)

    n_tot = mesh.n_nodes
    p = mesh.order
    p2 = p * p
    pts = mesh.nodes.reshape(n_tot, 3)
    nrms = mesh.normals.reshape(n_tot, 3)
    wts = mesh.weights.reshape(n_tot)
    mu_vec = np.asarray(mu, dtype=np.float64).reshape(n_tot)
    mu_pan = mu_vec.reshape(mesh.n_panels, p2)

    # 1. Find foot points to obtain mu(y_foot) for density subtraction
    foot_res = mesh.surface.find_foot_points(
        tgt, sample_spacing=0.15 * float(np.min(mesh.side_lengths))
    )
    g_p, _ = _cached_leggauss(p)
    mu_foot = np.zeros(n_tgt, dtype=np.float64)
    foot_panel = np.full(n_tgt, -1, dtype=np.int64)
    for i in range(n_tgt):
        ch_i = int(foot_res.chart[i])
        u_i, v_i = float(foot_res.params[i, 0]), float(foot_res.params[i, 1])
        if mesh.surface.kind == "fourier":
            u_i = u_i % (2.0 * math.pi)
            v_i = v_i % (2.0 * math.pi)
        cand_e = np.flatnonzero(mesh.charts == ch_i)
        b_c = mesh.boxes[cand_e]
        hit = (
            (u_i >= b_c[:, 0] - 1.0e-12)
            & (u_i <= b_c[:, 1] + 1.0e-12)
            & (v_i >= b_c[:, 2] - 1.0e-12)
            & (v_i <= b_c[:, 3] + 1.0e-12)
        )
        if hit.any():
            e_hit = int(cand_e[int(np.flatnonzero(hit)[0])])
        else:
            d2_c = np.sum(
                (mesh.nodes[cand_e].mean(axis=1) - foot_res.foot[i][None, :]) ** 2,
                axis=1,
            )
            e_hit = int(cand_e[int(np.argmin(d2_c))])
        foot_panel[i] = e_hit
        b_e = mesh.boxes[e_hit]
        tu = np.clip(2.0 * (u_i - b_e[0]) / (b_e[1] - b_e[0]) - 1.0, -1.0, 1.0)
        tv = np.clip(2.0 * (v_i - b_e[2]) / (b_e[3] - b_e[2]) - 1.0, -1.0, 1.0)
        lu = _lagrange_matrix_1d(g_p, np.array([tu]))[0]
        lv = _lagrange_matrix_1d(g_p, np.array([tv]))[0]
        mu_foot[i] = float(lu @ mu_pan[e_hit].reshape(p, p) @ lv)

    # 2. Global far evaluation of D[mu] and D[1]
    dip_mu = (nrms * (wts * mu_vec)[:, None]).T
    dip_one = (nrms * wts[:, None]).T
    if n_tot * n_tgt <= 1_500_000:
        d_mu = classical_direct_eval(
            pts.T,
            targets=tgt.T,
            dipoles=dip_mu,
            kernel="laplace",
            normalization="green",
            pg=1,
        )[0]
        d_one = classical_direct_eval(
            pts.T,
            targets=tgt.T,
            dipoles=dip_one,
            kernel="laplace",
            normalization="green",
            pg=1,
        )[0]
    else:
        fmm = AdaptiveClassicalFMM(
            pts.T, tgt.T, kernel="laplace", tol=fmm_tol, normalization="green"
        )
        d_mu = fmm.evaluate(dipoles=dip_mu, pg=1).pot
        d_one = fmm.evaluate(dipoles=dip_one, pg=1).pot

    val = -mu_foot + (d_mu - mu_foot * d_one)

    # 3. Sinh-Duffy close correction for targets near any panel
    pan_ctrs = mesh.nodes.mean(axis=1)
    pan_rads = np.sqrt(
        np.sum((mesh.nodes - pan_ctrs[:, None, :]) ** 2, axis=2).max(axis=1)
    )
    pan_tree = cKDTree(pan_ctrs)
    max_search = float(np.max(pan_rads + close_ratio * mesh.side_lengths))
    near_lists = pan_tree.query_ball_point(tgt, max_search)

    for i in range(n_tgt):
        cand_panels = near_lists[i]
        if not cand_panels:
            continue
        x_i = tgt[i]
        mu0 = float(mu_foot[i])
        for e in cand_panels:
            l_e = float(mesh.side_lengths[e])
            x_e = mesh.nodes[e]
            d_min = float(np.min(np.linalg.norm(x_e - x_i[None, :], axis=1)))
            if d_min > close_ratio * l_e:
                continue
            # Naive panel contribution to (mu - mu0)
            diff_e = x_i[None, :] - x_e
            r2_e = np.sum(diff_e * diff_e, axis=1)
            k_e = np.sum(diff_e * mesh.normals[e], axis=1) / (
                4.0 * math.pi * (np.maximum(r2_e, 1.0e-300) ** 1.5)
            )
            naive_e = float(np.sum(k_e * mesh.weights[e] * (mu_pan[e] - mu0)))

            # Center composite 1D-sinh split at the closest point on panel e
            b_e = mesh.boxes[e]
            ch_e = int(mesh.charts[e])
            if e == int(foot_panel[i]):
                u_s = float(np.clip(foot_res.params[i, 0], b_e[0], b_e[1]))
                v_s = float(np.clip(foot_res.params[i, 1], b_e[2], b_e[3]))
            else:
                j_min = int(np.argmin(r2_e))
                iu, iv = divmod(j_min, p)
                u_s = 0.5 * (b_e[0] + b_e[1]) + 0.5 * (b_e[1] - b_e[0]) * float(
                    g_p[iu]
                )
                v_s = 0.5 * (b_e[2] + b_e[3]) + 0.5 * (b_e[3] - b_e[2]) * float(
                    g_p[iv]
                )
                # Projected Gauss-Newton to land accurately on shared panel edges
                ch_arr = np.array([ch_e], dtype=np.int64)
                for _ in range(5):
                    j_loc = mesh.surface.eval_jet(
                        ch_arr,
                        np.array([u_s], dtype=np.float64),
                        np.array([v_s], dtype=np.float64),
                    )[0]
                    r_loc = j_loc[0] - x_i
                    xu_l, xv_l = j_loc[1], j_loc[2]
                    g_u = float(np.dot(r_loc, xu_l))
                    g_v = float(np.dot(r_loc, xv_l))
                    h_uu = float(np.dot(xu_l, xu_l))
                    h_uv = float(np.dot(xu_l, xv_l))
                    h_vv = float(np.dot(xv_l, xv_l))
                    det = h_uu * h_vv - h_uv * h_uv
                    if det <= 1.0e-24:
                        break
                    du_s = (h_vv * g_u - h_uv * g_v) / det
                    dv_s = (h_uu * g_v - h_uv * g_u) / det
                    u_n = float(np.clip(u_s - du_s, b_e[0], b_e[1]))
                    v_n = float(np.clip(v_s - dv_s, b_e[2], b_e[3]))
                    if abs(u_n - u_s) + abs(v_n - v_s) < 1.0e-13:
                        u_s, v_s = u_n, v_n
                        break
                    u_s, v_s = u_n, v_n
            kw, interp = _separable_sinh_panel_weights(
                mesh.surface,
                int(mesh.charts[e]),
                b_e,
                u_s,
                v_s,
                x_i,
                panel_order=p,
                sinh_order=duffy_order,
            )
            exact_e = float(kw @ (interp @ mu_pan[e] - mu0))
            val[i] += exact_e - naive_e

    return val


@dataclass(frozen=True)
class CutCellBVPResult:
    """Result of an end-to-end 3D cut-cell Laplace Dirichlet BVP solve."""

    phi_targets: np.ndarray
    v_targets: np.ndarray
    d_targets: np.ndarray
    rel_error: float | None
    max_abs_error: float | None
    potential_scale_m: float
    extension: LocalExtensionResult
    panel_refinement: PanelRefinementResult
    gmres_iters: int


def solve_cutcell_laplace_bvp(
    extension: LocalCutCellExtension,
    rhs_fn: Callable[[np.ndarray], np.ndarray],
    boundary_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    exact_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lender_mode: Literal[
        "lender", "none", "largest_neighbor_fixed_degree"
    ] = "lender",
    noise_eps: float = 0.0,
    noise_seed: int = 79,
    exact_on_tiny: bool = False,
    legacy_limit: float = _LENDER_SEARCH_LIMIT,
    use_panel_rule: bool = True,
    panel_weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
    panel_order: int = 16,
    panel_eps: float = _DEFAULT_PANEL_EPS,
    panel_c_eta: float = _DEFAULT_PANEL_C,
    bie_order: int | None = None,
    gmres_tol: float = 1.0e-11,
    workers: int = 1,
) -> CutCellBVPResult:
    """Solve ``-Lap phi = f`` in ``Omega``, ``phi = b`` on ``dOmega`` end to end.

    Combines :class:`LocalCutCellExtension` (local fit + tiny-leaf lender rule),
    optional jump-driven panel refinement (:func:`adapt_panels_by_face_jumps`),
    exact/high-order volume potential evaluation ``V[F]``, and a density-subtracted
    surface double-layer BIE solve ``(-1/2 + K) mu = b - V[F]``.
    """
    base_mesh = extension.surface.build_base_panels(
        2.0 * extension.h, order=panel_order
    )
    b_base = np.asarray(
        boundary_fn(base_mesh.nodes.reshape(-1, 3)), dtype=np.float64
    )
    b_max = max(float(np.max(np.abs(b_base))), 1.0e-30)

    ext_res = extension.extend(
        rhs_fn,
        lender_mode=lender_mode,
        noise_eps=noise_eps,
        noise_seed=noise_seed,
        exact_on_tiny=exact_on_tiny,
        legacy_limit=legacy_limit,
        potential_scale_m=b_max,
    )

    faces = FaceJumpIndex(ext_res.leaf_grid_ijk, ext_res.leaf_lower, extension.h)
    if use_panel_rule:
        pan_res = adapt_panels_by_face_jumps(
            base_mesh,
            faces,
            ext_res.density_filled,
            b_max=b_max,
            eta_abs=ext_res.eta_abs,
            eps=panel_eps,
            c_eta=panel_c_eta,
            weight_mode=panel_weight_mode,
            edge_only_uncrossed=edge_only_uncrossed,
        )
    else:
        th_base, _, _ = compute_panel_jump_indicator(
            base_mesh, faces, ext_res.density_filled, weight_mode=panel_weight_mode
        )
        pan_res = PanelRefinementResult(
            mesh=base_mesh,
            theta=th_base,
            limit=max(panel_eps * b_max, panel_c_eta * ext_res.eta_abs),
            n_base_panels=base_mesh.n_panels,
            n_final_panels=base_mesh.n_panels,
            max_level_reached=0,
            panel_flag=bool(float(th_base.max()) > 1.0e-8 * b_max)
            if len(th_base)
            else False,
        )

    solve_mesh = pan_res.mesh
    if bie_order is not None and int(bie_order) != solve_mesh.order:
        solve_mesh = extension.surface.build_panel_mesh(
            solve_mesh.charts,
            solve_mesh.boxes,
            order=int(bie_order),
            levels=solve_mesh.levels,
        )

    # Evaluate V[F] on surface nodes and targets
    surf_pts = solve_mesh.nodes.reshape(-1, 3)
    tgt_pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    all_eval = np.concatenate([surf_pts, tgt_pts], axis=0)
    v_all = _eval_volume_potential_multilevel(
        ext_res.leaf_lower,
        ext_res.leaf_h,
        ext_res.density_filled,
        all_eval,
        workers=workers,
    )
    v_surf = v_all[: len(surf_pts)]
    v_tgt = v_all[len(surf_pts) :]

    b_surf = np.asarray(boundary_fn(surf_pts), dtype=np.float64).reshape(-1)
    g_rhs = b_surf - v_surf
    mu, gmres_iters = _solve_surface_double_layer_bie(
        solve_mesh, g_rhs, gmres_tol=gmres_tol
    )
    d_tgt = _eval_double_layer_interior(solve_mesh, mu, tgt_pts)
    phi_tgt = v_tgt + d_tgt

    rel_err: float | None = None
    max_abs: float | None = None
    m_scale = max(float(np.max(np.abs(phi_tgt))) if len(phi_tgt) else b_max, 1.0e-30)
    if exact_fn is not None:
        u_ex = np.asarray(exact_fn(tgt_pts), dtype=np.float64).reshape(-1)
        m_scale = max(float(np.max(np.abs(u_ex))), b_max, 1.0e-30)
        max_abs = float(np.max(np.abs(phi_tgt - u_ex)))
        rel_err = max_abs / m_scale

    return CutCellBVPResult(
        phi_targets=phi_tgt,
        v_targets=v_tgt,
        d_targets=d_tgt,
        rel_error=rel_err,
        max_abs_error=max_abs,
        potential_scale_m=m_scale,
        extension=ext_res,
        panel_refinement=pan_res,
        gmres_iters=gmres_iters,
    )


# ---------------------------------------------------------------------------
# Section 6: Fixed-lens geometry & 100-draw edge target suite (Section 9)
# ---------------------------------------------------------------------------


class LensDomain3D:
    """Two-quadric rotated 3D lens with a smooth curved edge (Section 9.1).

    In body coordinates :math:`(X, Y, Z)`, the lens is the intersection
    :math:`q_1(X, Y, Z) \\le 0` and :math:`q_2(X, Y, Z) \\le 0` where

    .. math::

       q_1 = 0.55 X^2 + \\frac{1.1}{2.56} Y^2 + Z - 1.1,
       \\qquad
       q_2 = 0.55 X^2 - Z,

    mapped to box coordinates via
    :math:`x = C_0 + 0.55 R_T (X - (0, 0, 0.5))` with
    :math:`C_0 = (0.013, -0.021, 0.034)` and :math:`R_T` rotation by
    ``0.7`` rad about ``(1, 2, 2)/3``.
    """

    def __init__(self) -> None:
        self.c0 = _DEFAULT_OFFSET_CENTER.copy()
        self.rot = _DEFAULT_TORUS_ROTATION.copy()
        self.scale = 0.55
        self.body_shift = np.array([0.0, 0.0, 0.5], dtype=np.float64)
        self.ring_width = 0.22
        self.exact_volume = (1.1 * math.pi * 1.6 / 2.0) * (self.scale**3)

    def body_to_box(self, x_body: np.ndarray) -> np.ndarray:
        """Map body coordinates ``(m, 3)`` to box coordinates in ``[-1, 1]^3``."""
        xb = np.asarray(x_body, dtype=np.float64)
        return self.c0 + self.scale * ((xb - self.body_shift) @ self.rot.T)

    def box_to_body(self, x_box: np.ndarray) -> np.ndarray:
        """Map box coordinates ``(m, 3)`` back to lens body coordinates."""
        x = np.asarray(x_box, dtype=np.float64)
        return ((x - self.c0) @ self.rot) / self.scale + self.body_shift

    def quadrics_body(self, x_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(q1, q2)`` in body coordinates (both negative inside)."""
        xb = np.asarray(x_body, dtype=np.float64)
        x, y, z = xb[..., 0], xb[..., 1], xb[..., 2]
        q1 = 0.55 * x * x + (1.1 / 2.56) * y * y + z - 1.1
        q2 = 0.55 * x * x - z
        return q1, q2

    def contains(self, x_box: np.ndarray) -> np.ndarray:
        """Return boolean mask of box-coordinate points inside the lens."""
        q1, q2 = self.quadrics_body(self.box_to_body(x_box))
        return (q1 <= 0.0) & (q2 <= 0.0)

    def edge_curve_body(self, t: np.ndarray) -> np.ndarray:
        """Evaluate edge curve ``(cos t, 1.6 sin t, 0.55 cos^2 t)`` in body."""
        t_arr = np.asarray(t, dtype=np.float64)
        c, s = np.cos(t_arr), np.sin(t_arr)
        return np.stack([c, 1.6 * s, 0.55 * c * c], axis=-1)

    def edge_curve_box(self, t: np.ndarray) -> np.ndarray:
        """Evaluate edge curve in box coordinates."""
        return self.body_to_box(self.edge_curve_body(t))

    def eval_face_body(
        self, face: int, x_val: np.ndarray, y_val: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate point and outward unit normal on upper (``0``) or lower (``1``)
        face.
        """
        x = np.asarray(x_val, dtype=np.float64)
        y = np.asarray(y_val, dtype=np.float64)
        if face == 0:
            z = 1.1 - 0.55 * x * x - (1.1 / 2.56) * y * y
            g = np.stack([1.1 * x, (2.2 / 2.56) * y, np.ones_like(x)], axis=-1)
        else:
            z = 0.55 * x * x
            g = np.stack([1.1 * x, np.zeros_like(x), -np.ones_like(x)], axis=-1)
        pts = np.stack([x, y, z], axis=-1)
        nrm = g / np.linalg.norm(g, axis=-1, keepdims=True)
        return pts, nrm

    def eval_face_box(
        self, face: int, x_val: np.ndarray, y_val: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate face point and outward unit normal in box coordinates."""
        pb, nb = self.eval_face_body(face, x_val, y_val)
        return self.body_to_box(pb), nb @ self.rot.T

    def ring_point_box(
        self, face: int, t: np.ndarray, s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ring point ``(X, Y) = (1 - w s)(cos t, 1.6 sin t)`` and outward
        normal.
        """
        rad = 1.0 - self.ring_width * np.asarray(s, dtype=np.float64)
        t_arr = np.asarray(t, dtype=np.float64)
        return self.eval_face_box(
            face, rad * np.cos(t_arr), rad * 1.6 * np.sin(t_arr)
        )

    def distance_to_edge_box(
        self, x_box: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(distance, nearest_t)`` from box points to the lens edge."""
        xb = self.box_to_body(np.atleast_2d(x_box))
        t_grid = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
        e_pts = self.edge_curve_body(t_grid)
        d2 = np.sum((xb[:, None, :] - e_pts[None, :, :]) ** 2, axis=2)
        t_cur = t_grid[np.argmin(d2, axis=1)].copy()
        # 6 Newton iterations along the smooth edge curve
        for _ in range(6):
            c, s = np.cos(t_cur), np.sin(t_cur)
            e0 = np.stack([c, 1.6 * s, 0.55 * c * c], axis=1)
            e1 = np.stack([-s, 1.6 * c, -1.1 * c * s], axis=1)
            e2 = np.stack([-c, -1.6 * s, -1.1 * (c * c - s * s)], axis=1)
            diff = e0 - xb
            fp = np.sum(diff * e1, axis=1)
            fpp = np.sum(e1 * e1 + diff * e2, axis=1)
            t_cur -= fp / np.maximum(fpp, 1.0e-12)
        e_fin = self.edge_curve_body(t_cur)
        dist = self.scale * np.linalg.norm(xb - e_fin, axis=1)
        return dist, t_cur % (2.0 * math.pi)

    def build_surface_quadrature(
        self,
        *,
        n_edge_patches: int = 32,
        ring_order_t: int = 14,
        ring_order_s: int = 14,
        cap_order_r: int = 14,
        cap_order_t: int = 14,
    ) -> dict[str, np.ndarray]:
        """Build a closed high-order surface quadrature on upper and lower lens
        faces.

        Splits each face into:

        - ``n_edge_patches`` edge-ring panels covering ``r in [1 - w, 1]`` in
          elliptic polar coordinates ``(X, Y) = r (cos t, 1.6 sin t)``, and
        - smooth interior cap panels covering ``r in [0, 1 - w]``.
        """
        r_split = 1.0 - self.ring_width
        gt, wt = _cached_leggauss(ring_order_t)
        gs, ws = _cached_leggauss(ring_order_s)
        gcr, wcr = _cached_leggauss(cap_order_r)
        gct, wct = _cached_leggauss(cap_order_t)

        # Panel arrays stored per panel so close evaluation can refine individual
        # panels
        pan_face: list[int] = []
        pan_bounds: list[tuple[float, float, float, float]] = []  # (r0, r1, t0, t1)
        pan_kind: list[int] = []  # 0 = cap, 1 = ring
        pan_nodes: list[np.ndarray] = []
        pan_normals: list[np.ndarray] = []
        pan_weights: list[np.ndarray] = []

        t_edges = np.linspace(0.0, 2.0 * math.pi, n_edge_patches + 1)
        for face in (0, 1):
            # Edge ring panels (32 around edge, 2 radial bands for high accuracy)
            r_ring_edges = (r_split, r_split + 0.5 * self.ring_width, 1.0)
            for rb in range(2):
                r0, r1 = r_ring_edges[rb], r_ring_edges[rb + 1]
                for pe in range(n_edge_patches):
                    t0, t1 = float(t_edges[pe]), float(t_edges[pe + 1])
                    pts, nrms, wts = self._eval_polar_panel(
                        face, r0, r1, t0, t1, gs, ws, gt, wt
                    )
                    pan_face.append(face)
                    pan_bounds.append((r0, r1, t0, t1))
                    pan_kind.append(1)
                    pan_nodes.append(pts)
                    pan_normals.append(nrms)
                    pan_weights.append(wts)

            # Interior cap panels (16 azimuthal sectors x 3 radial bands)
            t_cap = np.linspace(0.0, 2.0 * math.pi, 17)
            r_cap = (0.0, 0.28 * r_split / 0.78, 0.56 * r_split / 0.78, r_split)
            for rb in range(3):
                r0, r1 = r_cap[rb], r_cap[rb + 1]
                for pe in range(16):
                    t0, t1 = float(t_cap[pe]), float(t_cap[pe + 1])
                    pts, nrms, wts = self._eval_polar_panel(
                        face, r0, r1, t0, t1, gcr, wcr, gct, wct
                    )
                    pan_face.append(face)
                    pan_bounds.append((r0, r1, t0, t1))
                    pan_kind.append(0)
                    pan_nodes.append(pts)
                    pan_normals.append(nrms)
                    pan_weights.append(wts)

        return {
            "face": np.asarray(pan_face, dtype=np.int64),
            "bounds": np.asarray(pan_bounds, dtype=np.float64),
            "kind": np.asarray(pan_kind, dtype=np.int64),
            "all_nodes": np.concatenate(pan_nodes, axis=0),
            "all_normals": np.concatenate(pan_normals, axis=0),
            "all_weights": np.concatenate(pan_weights, axis=0),
            "panel_ptrs": np.concatenate(
                [[0], np.cumsum([len(p) for p in pan_nodes])]
            ),
        }

    def _eval_polar_panel(
        self,
        face: int,
        r0: float,
        r1: float,
        t0: float,
        t1: float,
        gr: np.ndarray,
        wr: np.ndarray,
        gt: np.ndarray,
        wt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate box-coordinate nodes, outward normals, and area weights on a
        polar
        panel.
        """
        hr, ht = 0.5 * (r1 - r0), 0.5 * (t1 - t0)
        r_vals = 0.5 * (r0 + r1) + hr * gr
        t_vals = 0.5 * (t0 + t1) + ht * gt
        rr, tt = np.meshgrid(r_vals, t_vals, indexing="ij")
        w2 = np.outer(hr * wr, ht * wt).ravel()
        rr_f, tt_f = rr.ravel(), tt.ravel()
        xb = rr_f * np.cos(tt_f)
        yb = 1.6 * rr_f * np.sin(tt_f)
        pts_box, nrm_box = self.eval_face_box(face, xb, yb)
        if face == 0:
            dz_dx = -1.1 * xb
            dz_dy = -(2.2 / 2.56) * yb
        else:
            dz_dx = 1.1 * xb
            dz_dy = np.zeros_like(xb)
        # dS_body = 1.6 * r * sqrt(1 + dz_dx^2 + dz_dy^2) dr dt, scaled by scale^2
        d_area = (self.scale**2) * 1.6 * rr_f * np.sqrt(1.0 + dz_dx**2 + dz_dy**2)
        return pts_box, nrm_box, d_area * w2

    def _closest_rt_on_face(
        self,
        face: int,
        xb: np.ndarray,
        r0: float,
        r1: float,
        t0: float,
        t1: float,
    ) -> tuple[float, float]:
        """Return exact closest elliptic-polar ``(r*, t*)`` on *face* clamped to
        panel.
        """
        x, y = float(xb[0]), float(xb[1])
        x0, y0, z0 = x, y, float(xb[2])
        for _ in range(8):
            if face == 0:
                z = 1.1 - 0.55 * x * x - (1.1 / 2.56) * y * y
                zx = -1.1 * x
                zy = -(2.2 / 2.56) * y
                zxx = -1.1
                zyy = -(2.2 / 2.56)
            else:
                z = 0.55 * x * x
                zx = 1.1 * x
                zy = 0.0
                zxx = 1.1
                zyy = 0.0
            dz = z - z0
            gx = (x - x0) + dz * zx
            gy = (y - y0) + dz * zy
            hxx = 1.0 + zx * zx + dz * zxx
            hxy = zx * zy
            hyy = 1.0 + zy * zy + dz * zyy
            det = hxx * hyy - hxy * hxy
            if det <= 1.0e-12:
                hxx = 1.0 + zx * zx
                hyy = 1.0 + zy * zy
                det = hxx * hyy - hxy * hxy
            dx = (hyy * gx - hxy * gy) / det
            dy = (hxx * gy - hxy * gx) / det
            x -= dx
            y -= dy
            if dx * dx + dy * dy < 1.0e-28:
                break
        r_val = math.hypot(x, y / 1.6)
        t_val = math.atan2(y / 1.6, x) % (2.0 * math.pi)
        t_mid = 0.5 * (t0 + t1)
        while t_val - t_mid > math.pi:
            t_val -= 2.0 * math.pi
        while t_val - t_mid < -math.pi:
            t_val += 2.0 * math.pi
        return min(max(r_val, r0), r1), min(max(t_val, t0), t1)

    def _eval_panel_sinh_duffy_d1(
        self,
        face: int,
        r0: float,
        r1: float,
        t0: float,
        t1: float,
        x_box: np.ndarray,
        *,
        duffy_order: int = 20,
    ) -> float:
        """Integrate ``D[1]`` over one polar panel via composite 1D-sinh split
        quadrature.
        """
        xb = self.box_to_body(x_box[None, :])[0]
        r_s, t_s = self._closest_rt_on_face(face, xb, r0, r1, t0, t1)

        ct, st = math.cos(t_s), math.sin(t_s)
        xs_b, ys_b = r_s * ct, 1.6 * r_s * st
        p_foot, _ = self.eval_face_box(
            face, np.array([xs_b]), np.array([ys_b])
        )
        h_dist = float(np.linalg.norm(x_box - p_foot[0]))
        dx_dr, dy_dr = ct, 1.6 * st
        dx_dt, dy_dt = -r_s * st, 1.6 * r_s * ct
        if face == 0:
            dz_dx = -1.1 * xs_b
            dz_dy = -(2.2 / 2.56) * ys_b
        else:
            dz_dx = 1.1 * xs_b
            dz_dy = 0.0
        dz_dr = dz_dx * dx_dr + dz_dy * dy_dr
        dz_dt = dz_dx * dx_dt + dz_dy * dy_dt
        norm_dr = self.scale * math.hypot(dx_dr, dy_dr, dz_dr)
        norm_dt = self.scale * math.hypot(dx_dt, dy_dt, dz_dt)
        h_r = max(h_dist / max(norm_dr, 1.0e-12), 1.0e-13)
        h_t = max(h_dist / max(norm_dt, 1.0e-12), 1.0e-13)
        n_q = int(duffy_order)
        g_d, w_d = _cached_leggauss(n_q)
        t_01 = 0.5 * (g_d + 1.0)
        wt_01 = 0.5 * w_d

        def _sinh_1d(
            a: float, b: float, c: float, sc: float
        ) -> tuple[np.ndarray, np.ndarray]:
            xs: list[np.ndarray] = []
            ws: list[np.ndarray] = []
            for sign, span in ((-1.0, c - a), (1.0, b - c)):
                if span <= 1.0e-15:
                    continue
                um = math.asinh(span / sc)
                n_sub = max(1, math.ceil(um / 2.5))
                du = um / float(n_sub)
                u_starts = np.arange(n_sub, dtype=np.float64) * du
                u = (u_starts[:, None] + du * t_01[None, :]).ravel()
                wu = np.tile(du * wt_01, n_sub)
                xs.append(c + sign * sc * np.sinh(u))
                ws.append(sc * np.cosh(u) * wu)
            if not xs:
                return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
            return np.concatenate(xs), np.concatenate(ws)

        rv, rw = _sinh_1d(r0, r1, r_s, h_r)
        tv, tw = _sinh_1d(t0, t1, t_s, h_t)
        if len(rv) == 0 or len(tv) == 0:
            return 0.0
        rr, tt = np.meshgrid(rv, tv, indexing="ij")
        w2 = np.outer(rw, tw).ravel()
        r_all = rr.ravel()
        t_all = tt.ravel()
        xb_q = r_all * np.cos(t_all)
        yb_q = 1.6 * r_all * np.sin(t_all)
        pts_b, nrm_b = self.eval_face_box(face, xb_q, yb_q)
        if face == 0:
            dz_dx = -1.1 * xb_q
            dz_dy = -(2.2 / 2.56) * yb_q
        else:
            dz_dx = 1.1 * xb_q
            dz_dy = np.zeros_like(xb_q)
        d_area = (self.scale**2) * 1.6 * r_all * np.sqrt(1.0 + dz_dx**2 + dz_dy**2)
        diff = x_box[None, :] - pts_b
        dist = np.linalg.norm(diff, axis=1)
        k_val = np.sum(diff * nrm_b, axis=1) / (
            4.0 * math.pi * (np.maximum(dist, 1.0e-300) ** 3)
        )
        return float(np.sum(k_val * d_area * w2))

    def _get_panel_tree_cache(
        self, sq: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, cKDTree]:
        """Compute panel centers, bounding radii, and spatial tree."""
        all_p = sq["all_nodes"]
        ptrs = sq["panel_ptrs"]
        n_pan = len(sq["face"])
        ctrs = np.array(
            [all_p[ptrs[e] : ptrs[e + 1]].mean(axis=0) for e in range(n_pan)],
            dtype=np.float64,
        )
        rads = np.array(
            [
                float(
                    np.max(
                        np.linalg.norm(
                            all_p[ptrs[e] : ptrs[e + 1]] - ctrs[e][None, :], axis=1
                        )
                    )
                )
                for e in range(n_pan)
            ],
            dtype=np.float64,
        )
        return ctrs, rads, cKDTree(ctrs)

    def eval_d1_pair(
        self,
        targets: np.ndarray,
        target_faces: np.ndarray,
        target_heights: np.ndarray,
        target_edge_distances: np.ndarray,
        surf_quad: dict[str, np.ndarray] | None = None,
        ratio_threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(d1_by_position, d1_foot_relative)`` in one shared pass."""
        tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        if len(tgt) == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z.copy()
        sq = self.build_surface_quadrature() if surf_quad is None else surf_quad
        all_p = sq["all_nodes"]
        all_n = sq["all_normals"]
        all_w = sq["all_weights"]
        ptrs = sq["panel_ptrs"]
        bounds = sq["bounds"]
        faces = sq["face"]
        _, pan_rads, pan_tree = self._get_panel_tree_cache(sq)
        max_rad = float(np.max(pan_rads))

        dip_one = (all_n * all_w[:, None]).T
        if len(all_p) * len(tgt) <= 1_500_000:
            base = classical_direct_eval(
                all_p.T,
                targets=tgt.T,
                dipoles=dip_one,
                kernel="laplace",
                normalization="green",
                pg=1,
            )[0]
        else:
            fmm = AdaptiveClassicalFMM(
                all_p.T, tgt.T, kernel="laplace", tol=1.0e-12, normalization="green"
            )
            base = fmm.evaluate(dipoles=dip_one, pg=1).pot

        vals_pos = base.copy()
        vals_fr = base.copy()
        near_lists = pan_tree.query_ball_point(tgt, 3.6 * max_rad)
        g24, w24 = _cached_leggauss(24)
        for i, cand in enumerate(near_lists):
            x_i = tgt[i]
            own_f = int(target_faces[i])
            skip_opp = float(target_heights[i]) > ratio_threshold * float(
                target_edge_distances[i]
            )
            for e in cand:
                p_slice = slice(int(ptrs[e]), int(ptrs[e + 1]))
                pe_pts = all_p[p_slice]
                diff = x_i[None, :] - pe_pts
                dist = np.linalg.norm(diff, axis=1)
                d_min = float(np.min(dist))
                rad_e = float(pan_rads[e])
                if d_min > 2.2 * rad_e:
                    continue
                naive = float(
                    np.sum(
                        (
                            np.sum(diff * all_n[p_slice], axis=1)
                            / (4.0 * math.pi * (np.maximum(dist, 1.0e-300) ** 3))
                        )
                        * all_w[p_slice]
                    )
                )
                r0, r1, t0, t1 = bounds[e]
                if d_min > 1.1 * rad_e:
                    pts_u, nrm_u, wts_u = self._eval_polar_panel(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        g24,
                        w24,
                        g24,
                        w24,
                    )
                    df_u = x_i[None, :] - pts_u
                    ds_u = np.linalg.norm(df_u, axis=1)
                    exact_e = float(
                        np.sum(
                            (
                                np.sum(df_u * nrm_u, axis=1)
                                / (4.0 * math.pi * (np.maximum(ds_u, 1.0e-300) ** 3))
                            )
                            * wts_u
                        )
                    )
                else:
                    exact_e = self._eval_panel_sinh_duffy_d1(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        x_i,
                        duffy_order=20,
                    )
                delta = exact_e - naive
                vals_pos[i] += delta
                if not (skip_opp and int(faces[e]) != own_f):
                    vals_fr[i] += delta
        return vals_pos, vals_fr

    def eval_d1_by_position(
        self,
        targets: np.ndarray,
        surf_quad: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Evaluate ``D[1](x)`` (exact ``-1`` inside) using true 3D position with
        Sinh-Duffy near panels.
        """
        tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        if len(tgt) == 0:
            return np.zeros(0, dtype=np.float64)
        sq = self.build_surface_quadrature() if surf_quad is None else surf_quad
        all_p = sq["all_nodes"]
        all_n = sq["all_normals"]
        all_w = sq["all_weights"]
        ptrs = sq["panel_ptrs"]
        bounds = sq["bounds"]
        faces = sq["face"]
        _, pan_rads, pan_tree = self._get_panel_tree_cache(sq)
        max_rad = float(np.max(pan_rads))

        dip_one = (all_n * all_w[:, None]).T
        if len(all_p) * len(tgt) <= 1_500_000:
            vals = classical_direct_eval(
                all_p.T,
                targets=tgt.T,
                dipoles=dip_one,
                kernel="laplace",
                normalization="green",
                pg=1,
            )[0]
        else:
            fmm = AdaptiveClassicalFMM(
                all_p.T, tgt.T, kernel="laplace", tol=1.0e-12, normalization="green"
            )
            vals = fmm.evaluate(dipoles=dip_one, pg=1).pot

        near_lists = pan_tree.query_ball_point(tgt, 3.6 * max_rad)
        g24, w24 = _cached_leggauss(24)
        for i, cand in enumerate(near_lists):
            x_i = tgt[i]
            for e in cand:
                p_slice = slice(int(ptrs[e]), int(ptrs[e + 1]))
                pe_pts = all_p[p_slice]
                diff = x_i[None, :] - pe_pts
                dist = np.linalg.norm(diff, axis=1)
                d_min = float(np.min(dist))
                rad_e = float(pan_rads[e])
                if d_min > 2.5 * rad_e:
                    continue
                naive = float(
                    np.sum(
                        (
                            np.sum(diff * all_n[p_slice], axis=1)
                            / (4.0 * math.pi * (np.maximum(dist, 1.0e-300) ** 3))
                        )
                        * all_w[p_slice]
                    )
                )
                r0, r1, t0, t1 = bounds[e]
                if d_min > 1.1 * rad_e:
                    pts_u, nrm_u, wts_u = self._eval_polar_panel(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        g24,
                        w24,
                        g24,
                        w24,
                    )
                    df_u = x_i[None, :] - pts_u
                    ds_u = np.linalg.norm(df_u, axis=1)
                    exact_e = float(
                        np.sum(
                            (
                                np.sum(df_u * nrm_u, axis=1)
                                / (4.0 * math.pi * (np.maximum(ds_u, 1.0e-300) ** 3))
                            )
                            * wts_u
                        )
                    )
                else:
                    exact_e = self._eval_panel_sinh_duffy_d1(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        x_i,
                        duffy_order=20,
                    )
                vals[i] += exact_e - naive
        return vals

    def eval_d1_foot_relative(
        self,
        targets: np.ndarray,
        target_faces: np.ndarray,
        target_foot_params: np.ndarray,
        target_heights: np.ndarray,
        surf_quad: dict[str, np.ndarray] | None = None,
        target_edge_distances: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate ``D[1](x)`` using the Section 9.5 foot-relative opposite-face
        rule.
        """
        tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        if len(tgt) == 0:
            return np.zeros(0, dtype=np.float64)
        sq = self.build_surface_quadrature() if surf_quad is None else surf_quad
        all_p = sq["all_nodes"]
        all_n = sq["all_normals"]
        all_w = sq["all_weights"]
        ptrs = sq["panel_ptrs"]
        bounds = sq["bounds"]
        faces = sq["face"]
        _, pan_rads, pan_tree = self._get_panel_tree_cache(sq)
        max_rad = float(np.max(pan_rads))

        if target_edge_distances is None:
            r_f = target_foot_params[:, 0]
            t_f = target_foot_params[:, 1]
            # Vectorized distance to edge for all feet
            foot_pts = np.empty((len(tgt), 3), dtype=np.float64)
            for f_id in (0, 1):
                m_f = target_faces == f_id
                if m_f.any():
                    fp, _ = self.eval_face_box(
                        f_id,
                        r_f[m_f] * np.cos(t_f[m_f]),
                        1.6 * r_f[m_f] * np.sin(t_f[m_f]),
                    )
                    foot_pts[m_f] = fp
            edists = self.distance_to_edge_box(foot_pts)[0]
        else:
            edists = np.asarray(target_edge_distances, dtype=np.float64)

        dip_one = (all_n * all_w[:, None]).T
        if len(all_p) * len(tgt) <= 1_500_000:
            vals = classical_direct_eval(
                all_p.T,
                targets=tgt.T,
                dipoles=dip_one,
                kernel="laplace",
                normalization="green",
                pg=1,
            )[0]
        else:
            fmm = AdaptiveClassicalFMM(
                all_p.T, tgt.T, kernel="laplace", tol=1.0e-12, normalization="green"
            )
            vals = fmm.evaluate(dipoles=dip_one, pg=1).pot

        near_lists = pan_tree.query_ball_point(tgt, 3.6 * max_rad)
        g24, w24 = _cached_leggauss(24)
        for i, cand in enumerate(near_lists):
            x_i = tgt[i]
            own_f = int(target_faces[i])
            d_edge_foot = float(edists[i])
            h_i = float(target_heights[i])
            for e in cand:
                p_slice = slice(int(ptrs[e]), int(ptrs[e + 1]))
                pe_pts = all_p[p_slice]
                diff = x_i[None, :] - pe_pts
                dist = np.linalg.norm(diff, axis=1)
                d_min = float(np.min(dist))
                rad_e = float(pan_rads[e])
                if d_min > 2.5 * rad_e:
                    continue
                if int(faces[e]) != own_f and h_i > 0.5 * d_edge_foot:
                    continue
                naive = float(
                    np.sum(
                        (
                            np.sum(diff * all_n[p_slice], axis=1)
                            / (4.0 * math.pi * (np.maximum(dist, 1.0e-300) ** 3))
                        )
                        * all_w[p_slice]
                    )
                )
                r0, r1, t0, t1 = bounds[e]
                if d_min > 1.1 * rad_e:
                    pts_u, nrm_u, wts_u = self._eval_polar_panel(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        g24,
                        w24,
                        g24,
                        w24,
                    )
                    df_u = x_i[None, :] - pts_u
                    ds_u = np.linalg.norm(df_u, axis=1)
                    exact_e = float(
                        np.sum(
                            (
                                np.sum(df_u * nrm_u, axis=1)
                                / (4.0 * math.pi * (np.maximum(ds_u, 1.0e-300) ** 3))
                            )
                            * wts_u
                        )
                    )
                else:
                    exact_e = self._eval_panel_sinh_duffy_d1(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        x_i,
                        duffy_order=20,
                    )
                vals[i] += exact_e - naive
        return vals


@dataclass(frozen=True)
class LensTargetSet:
    """One random draw of interior and near-edge targets on the fixed lens (Section
    9.4).
    """

    seed: int
    ring_targets: (
        np.ndarray
    )  # (n_ring, 3) wall targets whose feet lie in the edge ring
    ring_faces: np.ndarray  # (n_ring,) 0 = upper, 1 = lower
    ring_foot_params: np.ndarray  # (n_ring, 2) (r_foot, t_foot)
    ring_heights: np.ndarray  # (n_ring,) depth along inward normal
    ring_edge_distances: np.ndarray  # (n_ring,) foot distance to edge
    smooth_wall_targets: np.ndarray  # (n_smooth, 3)
    wedge_targets: np.ndarray  # (n_wedge, 3) within 0.3 h of edge
    interior_targets: np.ndarray  # (n_int, 3) interior grid nodes


def draw_lens_target_set(
    lens: LensDomain3D,
    h: float = 1.0 / 16.0,
    seed: int = 1000,
    *,
    n_ring_feet: int = 130,
    n_smooth_feet: int = 270,
    n_wedge: int = 300,
    n_interior: int = 400,
) -> LensTargetSet:
    """Draw one random target set on the fixed :class:`LensDomain3D` (Section 9.4).

    The lens body stays fixed; only the target points vary with *seed*.
    Generates wall targets at depths ``[1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.3] *
    h``
    from random ring feet (``w = 0.22``) and smooth-cap feet, retaining only
    feet for which all seven depths remain inside the lens.
    """
    rng = np.random.default_rng(int(seed))
    depths = np.array(
        [1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 0.1, 0.3], dtype=np.float64
    ) * float(h)

    # Ring feet: (X, Y) = (1 - w s)(cos t, 1.6 sin t), s ~ U(1e-3, 1), t ~ U(0, 2pi)
    ring_pts: list[np.ndarray] = []
    ring_faces: list[int] = []
    ring_params: list[tuple[float, float]] = []
    ring_heights: list[float] = []
    ring_edists: list[float] = []

    collected = 0
    while collected < n_ring_feet:
        batch = max(128, (n_ring_feet - collected) * 2)
        f_draw = rng.integers(0, 2, size=batch)
        t_draw = rng.uniform(0.0, 2.0 * math.pi, size=batch)
        s_draw = rng.uniform(1.0e-3, 1.0, size=batch)
        r_draw = 1.0 - lens.ring_width * s_draw
        feet = np.empty((batch, 3), dtype=np.float64)
        nrms = np.empty((batch, 3), dtype=np.float64)
        for f_id in (0, 1):
            m_f = f_draw == f_id
            if m_f.any():
                fp, fn = lens.eval_face_box(
                    f_id,
                    r_draw[m_f] * np.cos(t_draw[m_f]),
                    1.6 * r_draw[m_f] * np.sin(t_draw[m_f]),
                )
                feet[m_f], nrms[m_f] = fp, fn
        # Check all 7 depths vectorized
        pts_all = feet[:, None, :] - depths[None, :, None] * nrms[:, None, :]
        ok_all = (
            lens.contains(pts_all.reshape(-1, 3))
            .reshape(batch, len(depths))
            .all(axis=1)
        )
        keep_ids = np.flatnonzero(ok_all)[: n_ring_feet - collected]
        if len(keep_ids) > 0:
            ed_batch = lens.distance_to_edge_box(feet[keep_ids])[0]
            for loc_i, k in enumerate(keep_ids):
                ring_pts.append(pts_all[k])
                ring_faces.extend([int(f_draw[k])] * len(depths))
                ring_params.extend(
                    [(float(r_draw[k]), float(t_draw[k]))] * len(depths)
                )
                ring_heights.extend(depths.tolist())
                ring_edists.extend([float(ed_batch[loc_i])] * len(depths))
            collected += len(keep_ids)

    # Smooth-cap feet (vectorized)
    smooth_pts: list[np.ndarray] = []
    r_cap_max = 1.0 - lens.ring_width
    s_coll = 0
    while s_coll < n_smooth_feet:
        batch = max(128, (n_smooth_feet - s_coll) * 2)
        f_draw = rng.integers(0, 2, size=batch)
        t_draw = rng.uniform(0.0, 2.0 * math.pi, size=batch)
        r_draw = r_cap_max * np.sqrt(rng.uniform(0.0, 1.0, size=batch))
        feet = np.empty((batch, 3), dtype=np.float64)
        nrms = np.empty((batch, 3), dtype=np.float64)
        for f_id in (0, 1):
            m_f = f_draw == f_id
            if m_f.any():
                fp, fn = lens.eval_face_box(
                    f_id,
                    r_draw[m_f] * np.cos(t_draw[m_f]),
                    1.6 * r_draw[m_f] * np.sin(t_draw[m_f]),
                )
                feet[m_f], nrms[m_f] = fp, fn
        pts_all = feet[:, None, :] - depths[None, :, None] * nrms[:, None, :]
        ok_all = (
            lens.contains(pts_all.reshape(-1, 3))
            .reshape(batch, len(depths))
            .all(axis=1)
        )
        keep_ids = np.flatnonzero(ok_all)[: n_smooth_feet - s_coll]
        if len(keep_ids) > 0:
            smooth_pts.append(pts_all[keep_ids].reshape(-1, 3))
            s_coll += len(keep_ids)

    # Wedge points within 0.3 h of the edge
    wedge_list: list[np.ndarray] = []
    while len(wedge_list) < n_wedge:
        t_w = rng.uniform(0.0, 2.0 * math.pi, size=n_wedge)
        u_w = rng.uniform(0.0, 1.0, size=n_wedge)
        dist_w = 0.3 * float(h) * (10.0 ** (-5.5 * u_w))
        ang_frac = rng.uniform(0.03, 0.97, size=n_wedge)
        e_pts = lens.edge_curve_box(t_w)
        # Inward bisector directions from upper and lower inward normals at edge
        _, n0 = lens.eval_face_box(0, np.cos(t_w), 1.6 * np.sin(t_w))
        _, n1 = lens.eval_face_box(1, np.cos(t_w), 1.6 * np.sin(t_w))
        # Tangential inward directions on upper & lower faces
        c_t, s_t = np.cos(t_w), np.sin(t_w)
        et_body = np.stack([-s_t, 1.6 * c_t, -1.1 * c_t * s_t], axis=1)
        et_box = et_body @ lens.rot.T
        et_box /= np.linalg.norm(et_box, axis=1, keepdims=True)
        in0 = np.cross(n0, et_box)
        in1 = np.cross(et_box, n1)
        # Ensure inward orientation toward lens center
        ctr_dir = lens.body_to_box(np.array([[0.0, 0.0, 0.55]])) - e_pts
        in0 = np.where((np.sum(in0 * ctr_dir, axis=1) >= 0.0)[:, None], in0, -in0)
        in1 = np.where((np.sum(in1 * ctr_dir, axis=1) >= 0.0)[:, None], in1, -in1)
        in0 /= np.linalg.norm(in0, axis=1, keepdims=True)
        in1 /= np.linalg.norm(in1, axis=1, keepdims=True)
        dir_w = (1.0 - ang_frac)[:, None] * in0 + ang_frac[:, None] * in1
        dir_w /= np.linalg.norm(dir_w, axis=1, keepdims=True)
        cand_w = e_pts + dist_w[:, None] * dir_w
        ok_w = lens.contains(cand_w)
        for pt in cand_w[ok_w]:
            if len(wedge_list) < n_wedge:
                wedge_list.append(pt)

    # Interior random points inside the lens
    int_list: list[np.ndarray] = []
    while len(int_list) < n_interior:
        cand_i = rng.uniform(-0.9, 0.9, size=(n_interior * 3, 3))
        ok_i = lens.contains(cand_i)
        for pt in cand_i[ok_i]:
            if len(int_list) < n_interior:
                int_list.append(pt)

    return LensTargetSet(
        seed=int(seed),
        ring_targets=(
            np.concatenate(ring_pts, axis=0)
            if ring_pts
            else np.zeros((0, 3), dtype=np.float64)
        ),
        ring_faces=np.asarray(ring_faces, dtype=np.int64),
        ring_foot_params=(
            np.asarray(ring_params, dtype=np.float64).reshape(-1, 2)
            if ring_params
            else np.zeros((0, 2), dtype=np.float64)
        ),
        ring_heights=np.asarray(ring_heights, dtype=np.float64),
        ring_edge_distances=np.asarray(ring_edists, dtype=np.float64),
        smooth_wall_targets=(
            np.concatenate(smooth_pts, axis=0)
            if smooth_pts
            else np.zeros((0, 3), dtype=np.float64)
        ),
        wedge_targets=(
            np.asarray(wedge_list, dtype=np.float64).reshape(-1, 3)
            if wedge_list
            else np.zeros((0, 3), dtype=np.float64)
        ),
        interior_targets=(
            np.asarray(int_list, dtype=np.float64).reshape(-1, 3)
            if int_list
            else np.zeros((0, 3), dtype=np.float64)
        ),
    )


@dataclass(frozen=True)
class LensDrawAuditResult:
    """Summary of the 100-draw fixed-lens edge target suite (Section 9.5)."""

    n_draws: int
    n_high_targets_total: int
    n_low_targets_total: int
    n_bad_draws_foot_relative: int
    n_bad_points_foot_relative: int
    max_defect_foot_relative: float
    n_bad_draws_by_position: int
    max_defect_by_position: float
    n_bad_draws_ratio_cure: int
    max_defect_ratio_cure: float
    bad_seeds_foot_relative: tuple[int, ...]


def run_fixed_lens_target_draw_suite(
    lens: LensDomain3D | None = None,
    *,
    seeds: Sequence[int] = tuple(range(1000, 1100)),
    h: float = 1.0 / 16.0,
    n_ring_feet: int = 130,
    defect_threshold: float = 1.0e-9,
    ratio_threshold: float = 0.5,
) -> LensDrawAuditResult:
    """Run random target-point draws on the fixed lens and audit ``D[1] = -1``
    (Section 9.5).

    Contrasts:

    1. Foot-relative edge evaluation (fails on targets with
       ``height > 0.5 * dist_to_edge``),
    2. Position-based evaluation (always accurate), and
    3. The ratio-switch cure (switch to position-based evaluation whenever
       ``height > ratio_threshold * dist_to_edge``).
    """
    dom = LensDomain3D() if lens is None else lens
    sq = dom.build_surface_quadrature()

    n_high = 0
    n_low = 0
    bad_draws_fr = 0
    bad_pts_fr = 0
    max_def_fr = 0.0
    bad_draws_pos = 0
    max_def_pos = 0.0
    bad_draws_cure = 0
    max_def_cure = 0.0
    bad_seeds_fr: list[int] = []

    # Batch all draws together so FMM runs once across all 100 draws
    draw_pts: list[np.ndarray] = []
    draw_faces: list[np.ndarray] = []
    draw_fparams: list[np.ndarray] = []
    draw_heights: list[np.ndarray] = []
    draw_edists: list[np.ndarray] = []
    draw_slices: list[tuple[int, int, int]] = []
    offset = 0

    for seed in seeds:
        tset = draw_lens_target_set(
            dom,
            h=h,
            seed=int(seed),
            n_ring_feet=n_ring_feet,
            n_smooth_feet=0,
            n_wedge=0,
            n_interior=0,
        )
        high_mask = tset.ring_heights > ratio_threshold * tset.ring_edge_distances
        n_high += int(np.sum(high_mask))
        n_low += int(np.sum(~high_mask))

        # Audit all high-ratio targets plus a sample of deepest (0.3 h) low-ratio
        # ring targets
        deep_mask = tset.ring_heights >= 0.29 * h
        audit_mask = high_mask | deep_mask
        cnt = int(np.sum(audit_mask))
        draw_slices.append((int(seed), offset, offset + cnt))
        if cnt > 0:
            draw_pts.append(tset.ring_targets[audit_mask])
            draw_faces.append(tset.ring_faces[audit_mask])
            draw_fparams.append(tset.ring_foot_params[audit_mask])
            draw_heights.append(tset.ring_heights[audit_mask])
            draw_edists.append(tset.ring_edge_distances[audit_mask])
            offset += cnt

    if offset > 0:
        all_pts = np.concatenate(draw_pts, axis=0)
        all_faces = np.concatenate(draw_faces, axis=0)
        all_heights = np.concatenate(draw_heights, axis=0)
        all_edists = np.concatenate(draw_edists, axis=0)

        d1_pos_all, d1_fr_all = dom.eval_d1_pair(
            all_pts,
            all_faces,
            all_heights,
            all_edists,
            surf_quad=sq,
            ratio_threshold=ratio_threshold,
        )
        use_pos_all = all_heights > ratio_threshold * all_edists
        d1_cure_all = np.where(use_pos_all, d1_pos_all, d1_fr_all)

        for seed_i, s0, s1 in draw_slices:
            if s1 <= s0:
                continue
            def_fr = np.abs(d1_fr_all[s0:s1] + 1.0)
            def_pos = np.abs(d1_pos_all[s0:s1] + 1.0)
            def_cure = np.abs(d1_cure_all[s0:s1] + 1.0)
            max_def_fr = max(max_def_fr, float(np.max(def_fr)))
            max_def_pos = max(max_def_pos, float(np.max(def_pos)))
            max_def_cure = max(max_def_cure, float(np.max(def_cure)))
            bad_cnt = int(np.sum(def_fr > defect_threshold))
            if bad_cnt > 0:
                bad_draws_fr += 1
                bad_pts_fr += bad_cnt
                bad_seeds_fr.append(seed_i)
            if float(np.max(def_pos)) > defect_threshold:
                bad_draws_pos += 1
            if float(np.max(def_cure)) > defect_threshold:
                bad_draws_cure += 1

    return LensDrawAuditResult(
        n_draws=len(seeds),
        n_high_targets_total=n_high,
        n_low_targets_total=n_low,
        n_bad_draws_foot_relative=bad_draws_fr,
        n_bad_points_foot_relative=bad_pts_fr,
        max_defect_foot_relative=max_def_fr,
        n_bad_draws_by_position=bad_draws_pos,
        max_defect_by_position=max_def_pos,
        n_bad_draws_ratio_cure=bad_draws_cure,
        max_defect_ratio_cure=max_def_cure,
        bad_seeds_foot_relative=tuple(bad_seeds_fr),
    )


# ---------------------------------------------------------------------------
# Section 7: Adaptive 2:1 balanced octree local extension (Section 12)
# ---------------------------------------------------------------------------


class BalancedOctree3D:
    """2:1 face/edge/corner-balanced adaptive octree on ``[-1, 1]^3``.

    Each leaf is identified by ``(level, ix, iy, iz)`` with
    ``ix, iy, iz in [0, 2**level)`` and side ``h = 2 / 2**level``.
    """

    def __init__(self, base_level: int = 3) -> None:
        if base_level < 1:
            raise ValueError("base_level must be at least 1")
        n = 1 << int(base_level)
        grid = np.arange(n, dtype=np.int64)
        gi, gj, gk = np.meshgrid(grid, grid, grid, indexing="ij")
        self.levels = np.full(n**3, int(base_level), dtype=np.int64)
        self.ijk = np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        """Rebuild lookup dictionaries and geometry arrays."""
        self.h = 2.0 / (2.0**self.levels)
        self.lower = -1.0 + self.h[:, None] * self.ijk
        self.centers = self.lower + 0.5 * self.h[:, None]
        self._leaf_map: dict[tuple[int, int, int, int], int] = {
            (
                int(self.levels[i]),
                int(self.ijk[i, 0]),
                int(self.ijk[i, 1]),
                int(self.ijk[i, 2]),
            ): i
            for i in range(len(self.levels))
        }

    @property
    def n_leaves(self) -> int:
        """Total number of octree leaves."""
        return len(self.levels)

    def _has_finer_neighbor_violation(self) -> np.ndarray:
        """Return boolean mask of leaves that must split to satisfy 2:1
        face/edge/corner
        balance.
        """
        must_split = np.zeros(self.n_leaves, dtype=bool)
        max_lvl = int(self.levels.max())
        # Group leaves by level and propagate upward from finest to coarsest
        # A leaf at level L violates 2:1 balance if any leaf at level >= L+2 touches
        # it
        # Equivalently: project every leaf at level l >= 3 to its ancestor at level
        # l-2 and
        # mark any existing leaf at level l-2 that is a 26-neighbor of that ancestor!
        for l_fine in range(max_lvl, 1, -1):
            fine_ids = np.flatnonzero(self.levels == l_fine)
            if len(fine_ids) == 0:
                continue
            # Ancestor at level (l_fine - 1) must have all 26 neighbors present at
            # level >= l_fine - 1;
            # therefore any existing leaf at level <= l_fine - 2 whose
            # 26-neighborhood contains the
            # ancestor at that coarse level must split.
            for l_coarse in range(l_fine - 2, 0, -1):
                shift = l_fine - l_coarse
                anc = np.unique(self.ijk[fine_ids] >> shift, axis=0)
                lim = 1 << l_coarse
                for cell in anc:
                    cx, cy, cz = int(cell[0]), int(cell[1]), int(cell[2])
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if nx < 0 or nx >= lim:
                            continue
                        for dy in (-1, 0, 1):
                            ny = cy + dy
                            if ny < 0 or ny >= lim:
                                continue
                            for dz in (-1, 0, 1):
                                nz = cz + dz
                                if nz < 0 or nz >= lim:
                                    continue
                                hit = self._leaf_map.get((l_coarse, nx, ny, nz))
                                if hit is not None:
                                    must_split[hit] = True
        return must_split

    def is_2to1_balanced(self) -> bool:
        """Return ``True`` if every face-, edge-, and corner-touching leaf pair
        differs
        by at most 1 level.
        """
        return not bool(self._has_finer_neighbor_violation().any())

    def _split_mask_once(self, mask: np.ndarray) -> None:
        """Replace leaves selected by *mask* with their 8 octree children."""
        split_ids = np.flatnonzero(mask)
        if len(split_ids) == 0:
            return
        keep_ids = np.flatnonzero(~mask)
        child_offs = np.array(
            [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)],
            dtype=np.int64,
        )
        new_lvl = np.repeat(self.levels[split_ids] + 1, 8)
        new_ijk = (
            (self.ijk[split_ids] * 2)[:, None, :] + child_offs[None, :, :]
        ).reshape(-1, 3)
        self.levels = np.concatenate([self.levels[keep_ids], new_lvl], axis=0)
        self.ijk = np.concatenate([self.ijk[keep_ids], new_ijk], axis=0)
        self._rebuild_index()

    def refine_and_balance(self, refine_mask: np.ndarray) -> int:
        """Refine marked leaves and restore strict 2:1 face/edge/corner balance.

        Returns the total number of split operations performed.
        """
        mask = np.asarray(refine_mask, dtype=bool).reshape(self.n_leaves)
        n_splits = 0
        if mask.any():
            n_splits += int(np.sum(mask))
            self._split_mask_once(mask)
        while True:
            viol = self._has_finer_neighbor_violation()
            if not viol.any():
                break
            n_splits += int(np.sum(viol))
            self._split_mask_once(viol)
        return n_splits

    def leaf_neighbors(self, leaf_idx: int) -> np.ndarray:
        """Return indices of all leaves touching *leaf_idx* at a face, edge, or
        corner.
        """
        lo = self.lower[leaf_idx]
        hi = lo + self.h[leaf_idx]
        eps = 1.0e-12 * self.h[leaf_idx]
        touch = np.all(
            (self.lower <= hi[None, :] + eps)
            & (self.lower + self.h[:, None] >= lo[None, :] - eps),
            axis=1,
        )
        touch[leaf_idx] = False
        return np.flatnonzero(touch)


@dataclass(frozen=True)
class AdaptiveExtensionResult:
    """Output of :class:`AdaptiveCutCellExtension` on a 2:1 balanced octree."""

    tree: BalancedOctree3D
    density_filled: np.ndarray
    leaf_lower: np.ndarray
    leaf_h: np.ndarray
    leaf_levels: np.ndarray
    inner_ids: np.ndarray
    cut_ids: np.ndarray
    outside_ids: np.ndarray
    chosen_lender: np.ndarray
    chosen_degree: np.ndarray
    leaf_eta_total: np.ndarray
    eta_abs: float
    max_sprime_used: float
    n_passes: int
    n_borrowed_leaves: int
    is_balanced: bool


class AdaptiveCutCellExtension:
    """Adaptive 2:1 balanced octree local cut-cell extension (Section 12).

    Implements:

    - Multi-level leaf classification and outside-layer refinement so every
      near-boundary outside leaf is no coarser than its donor cut leaf,
    - Candidate-box node lookup across multi-level leaves with **finer-leaf
      node thinning** (at most 512 nodes per cell of side ``h``),
    - Interpolated noise-gain screening ``S'(n) <= 10`` (addressing the
      Section 12 noise-gain limit),
    - Iterative ``eta > tau`` adaptive refinement with strict 2:1
      face/edge/corner balancing, and
    - Full support for the tiny-leaf lender rule and noisy sources on adaptive
      trees.
    """

    def __init__(
        self,
        surface: ParametricSurface3D,
        *,
        base_level: int = 3,
        max_level: int = 6,
        outside_layer_width: float = 1.5,
        lender_search_limit: float = _LENDER_SEARCH_LIMIT,
        piece_gauss_order: int = 6,
    ) -> None:
        self.surface = surface
        self.base_level = int(base_level)
        self.max_level = int(max_level)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.piece_gauss_order = int(piece_gauss_order)

    def _classify_tree(
        self, tree: BalancedOctree3D
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Classify octree leaves into outside (0), cut (1), inner (2)."""
        min_h = float(np.min(tree.h))
        sp = 0.15 * min_h
        self.surface.ensure_samples(sp)
        c_depth = self.surface.find_foot_points(
            tree.centers, sample_spacing=sp
        ).depth
        cls = np.where(c_depth > 0.0, 2, 0).astype(np.int8)
        reach = (0.5 * math.sqrt(3.0) + 1.0e-9) * tree.h
        near = np.flatnonzero(np.abs(c_depth) < reach)

        inside_mask = np.repeat((cls == 2)[:, None], _NODES_PER_BOX, axis=1)
        lat_9 = _tensor_points(np.linspace(0.0, 1.0, 9))
        body_scale = max(float(np.max(c_depth)), 0.5 * min_h)

        # Check which leaves contain boundary samples
        assert self.surface._sample_points is not None
        s_pts = self.surface._sample_points
        has_wall = np.zeros(tree.n_leaves, dtype=bool)
        s_tree = cKDTree(s_pts)
        for idx in near:
            lo = tree.lower[idx]
            h_i = float(tree.h[idx])
            cand = s_tree.query_ball_point(
                tree.centers[idx], 0.5 * math.sqrt(3.0) * h_i + sp
            )
            if cand:
                ps = s_pts[cand]
                if np.any(
                    np.all((ps >= lo - 1.0e-12) & (ps <= lo + h_i + 1.0e-12), axis=1)
                ):
                    has_wall[idx] = True

        for start in range(0, len(near), 128):
            batch = near[start : start + 128]
            x_nod = (
                tree.lower[batch][:, None, :]
                + tree.h[batch][:, None, None] * _BOX_NODES[None, :, :]
            ).reshape(-1, 3)
            d_nod = self.surface.eval_inside_indicator(
                x_nod, sample_spacing=sp
            ).reshape(len(batch), _NODES_PER_BOX)
            x_lat = (
                tree.lower[batch][:, None, :]
                + tree.h[batch][:, None, None] * lat_9[None, :, :]
            ).reshape(-1, 3)
            d_lat = self.surface.eval_inside_indicator(
                x_lat, sample_spacing=sp
            ).reshape(len(batch), len(lat_9))
            inside_mask[batch] = d_nod >= 0.0
            body_scale = max(body_scale, float(np.max(d_nod)))
            mn = np.minimum(d_nod.min(axis=1), d_lat.min(axis=1))
            mx = np.maximum(d_nod.max(axis=1), d_lat.max(axis=1))
            cls[batch] = np.where(
                has_wall[batch] | ((mn < 0.0) & (mx > 0.0)),
                1,
                np.where(mx > 0.0, 2, 0),
            )

        inner_ids = np.flatnonzero(cls == 2)
        cut_ids = np.flatnonzero(cls == 1)
        return cls, inside_mask, inner_ids, cut_ids, body_scale

    def _refine_outside_layer(self, tree: BalancedOctree3D) -> None:
        """Split near-boundary outside leaves coarser than their donor cut leaf."""
        for _ in range(self.max_level):
            cls, _, _, cut_ids, _ = self._classify_tree(tree)
            if len(cut_ids) == 0:
                return
            out_ids = np.flatnonzero(cls == 0)
            cut_tree = cKDTree(tree.centers[cut_ids])
            dists, near_c = cut_tree.query(tree.centers[out_ids])
            near_cut_h = tree.h[cut_ids[near_c]]
            split_out = (
                (
                    dists
                    < (self.outside_layer_width + math.sqrt(3.0))
                    * np.maximum(tree.h[out_ids], near_cut_h)
                )
                & (tree.h[out_ids] > near_cut_h * 1.01)
                & (tree.levels[out_ids] < self.max_level)
            )
            if not split_out.any():
                return
            mask = np.zeros(tree.n_leaves, dtype=bool)
            mask[out_ids[split_out]] = True
            tree.refine_and_balance(mask)

    def _query_thinned_connected_nodes(
        self,
        tree: BalancedOctree3D,
        active_ids: np.ndarray,
        active_inside: np.ndarray,
        piece: CutPieceGeometry,
        box_lo: np.ndarray,
        box_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query connected interior nodes in ``[box_lo, box_hi]``, thinning finer
        leaves
        (Section 12).
        """
        lo_a = tree.lower[active_ids]
        h_a = tree.h[active_ids]
        overlaps = np.all(
            (lo_a <= box_hi[None, :]) & (lo_a + h_a[:, None] >= box_lo[None, :]),
            axis=1,
        )
        cand_rows = np.flatnonzero(overlaps)
        if len(cand_rows) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

        idx_parts: list[np.ndarray] = []
        xyz_parts: list[np.ndarray] = []
        h_target = piece.leaf_h

        for act_row in cand_rows:
            h_leaf = float(h_a[act_row])
            lo_leaf = lo_a[act_row]
            in_mask = active_inside[act_row]
            if not in_mask.any():
                continue
            pts = lo_leaf[None, :] + h_leaf * _BOX_NODES
            in_box = in_mask & np.all(
                (pts >= box_lo[None, :]) & (pts <= box_hi[None, :]), axis=1
            )
            loc_ids = np.flatnonzero(in_box)
            if len(loc_ids) == 0:
                continue
            # Thin finer leaves so density matches at most 512 nodes per cell of side
            # h_target
            ratio = h_target / h_leaf
            if ratio > 1.5:
                stride = max(1, round(ratio**3))
                loc_ids = loc_ids[::stride]
            idx_parts.append(int(act_row) * _NODES_PER_BOX + loc_ids)
            xyz_parts.append(pts[loc_ids])

        if not idx_parts:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

        all_idx = np.concatenate(idx_parts)
        all_xyz = np.concatenate(xyz_parts, axis=0)

        # Connected-component filter on a 0.25*h_target C voxel grid
        if len(all_xyz) > 1:
            vox_h = 0.25 * h_target
            lo_min = all_xyz.min(axis=0)
            v_ijk = np.floor((all_xyz - lo_min[None, :]) / vox_h).astype(np.int64)
            shape = tuple(int(v_ijk[:, a].max()) + 1 for a in range(3))
            occ = np.zeros(shape, dtype=bool)
            occ[v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]] = True
            lbl_res = ndimage_label(occ, np.ones((3, 3, 3), dtype=np.int8))
            assert isinstance(lbl_res, tuple)
            v_labels = np.asarray(lbl_res[0], dtype=np.int64)
            n_comp = int(lbl_res[1])
            if n_comp > 1:
                nearest_c = int(
                    np.argmin(
                        np.sum((all_xyz - piece.centroid[None, :]) ** 2, axis=1)
                    )
                )
                keep_lbl = int(
                    v_labels[
                        v_ijk[nearest_c, 0],
                        v_ijk[nearest_c, 1],
                        v_ijk[nearest_c, 2],
                    ]
                )
                node_lbl = v_labels[v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]]
                keep = node_lbl == keep_lbl
                all_idx = all_idx[keep]
                all_xyz = all_xyz[keep]

        return all_idx, all_xyz

    def fit_and_extend(
        self,
        rhs_fn: Callable[[np.ndarray], np.ndarray],
        *,
        tau_eta: float = 3.0e-9,
        potential_scale_m: float = 1.0,
        max_passes: int = 5,
        lender_mode: Literal["lender", "none"] = "lender",
        noise_eps: float = 0.0,
        noise_seed: int = 79,
        enforce_sprime_on_select: bool = True,
        initial_refine_fn: Callable[[BalancedOctree3D], np.ndarray] | None = None,
        workers: int = 1,
    ) -> AdaptiveExtensionResult:
        """Build an adapted 2:1 balanced octree and extend *rhs_fn* (Section 12)."""
        tree = BalancedOctree3D(base_level=self.base_level)
        if initial_refine_fn is not None:
            init_m = np.asarray(initial_refine_fn(tree), dtype=bool)
            if init_m.any():
                tree.refine_and_balance(init_m)

        n_passes = 0
        for p_idx in range(max_passes):
            n_passes = p_idx + 1
            self._refine_outside_layer(tree)
            cls, inside_all, inner_ids, cut_ids, body_scale = self._classify_tree(
                tree
            )
            active_ids = np.concatenate([inner_ids, cut_ids], axis=0)
            active_inside = inside_all[active_ids]
            n_inner = len(inner_ids)
            n_cut = len(cut_ids)

            # Sample source on interior nodes
            f_act = np.zeros((len(active_ids), _NODES_PER_BOX), dtype=np.float64)
            coords_act = (
                tree.lower[active_ids][:, None, :]
                + tree.h[active_ids][:, None, None] * _BOX_NODES[None, :, :]
            ).reshape(-1, 3)
            in_flat = active_inside.reshape(-1)
            f_in = np.asarray(rhs_fn(coords_act[in_flat]), dtype=np.float64).reshape(
                -1
            )
            if noise_eps > 0.0:
                f_in = add_nodal_noise(f_in, noise_eps, noise_seed)
            f_act.reshape(-1)[in_flat] = f_in
            f_flat = f_act.reshape(-1)

            # Compute pieces & local fits on all cut leaves
            sp_min_cur = 0.15 * float(np.min(tree.h))

            def _build_adap_cut(
                k: int,
                *,
                _cut_ids: np.ndarray = cut_ids,
                _act_ids: np.ndarray = active_ids,
                _act_in: np.ndarray = active_inside,
                _n_in: int = n_inner,
                _b_scale: float = body_scale,
                _sp_min: float = sp_min_cur,
            ) -> tuple[CutPieceGeometry, CutCellFitRecord | None]:
                lid = int(_cut_ids[k])
                lo_k = tree.lower[lid]
                h_k = float(tree.h[lid])
                piece = compute_cut_piece(
                    self.surface,
                    lo_k,
                    h_k,
                    n_gauss=self.piece_gauss_order,
                    sample_spacing=_sp_min,
                )
                out_mask = ~_act_in[_n_in + k]
                out_nodes = lo_k[None, :] + h_k * _BOX_NODES[out_mask]

                def _q_nodes(
                    b_lo: np.ndarray,
                    b_hi: np.ndarray,
                ) -> tuple[np.ndarray, np.ndarray]:
                    return self._query_thinned_connected_nodes(
                        tree, _act_ids, _act_in, piece, b_lo, b_hi
                    )

                fit_k = _fit_single_cut_leaf(
                    k,
                    piece,
                    _q_nodes,
                    out_nodes,
                    _b_scale,
                    enforce_sprime_on_select=enforce_sprime_on_select,
                )
                return piece, fit_k

            if int(workers) > 1 and n_cut > 4:
                with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                    built_c = list(pool.map(_build_adap_cut, range(n_cut)))
            else:
                built_c = [_build_adap_cut(k) for k in range(n_cut)]

            pieces: list[CutPieceGeometry] = [it[0] for it in built_c]
            fits: list[CutCellFitRecord | None] = [it[1] for it in built_c]
            shares = np.array([p.share for p in pieces], dtype=np.float64)

            # Solve fits and compute eta on cut and inner leaves
            c_list: list[np.ndarray | None] = [None] * n_cut
            d_list: list[np.ndarray | None] = [None] * n_cut
            a_list: list[np.ndarray | None] = [None] * n_cut
            sig_arr = np.zeros(n_cut, dtype=np.float64)
            sw_arr = np.zeros(n_cut, dtype=np.float64)
            own_deg = np.full(n_cut, 3, dtype=np.int64)
            leaf_eta = np.zeros(n_cut, dtype=np.float64)
            for k in range(n_cut):
                fk = fits[k]
                if fk is None:
                    leaf_eta[k] = math.inf
                    continue
                c_k, d_k, sig_k, sw_k, a_k, rms_k = fk.solve_source(f_flat)
                c_list[k], d_list[k], a_list[k] = c_k, d_k, a_k
                sig_arr[k], sw_arr[k] = sig_k, sw_k
                deg_k, _, drop_k = select_ordinary_leaf_degree(
                    fk, d_k, a_k, sig_k, sw_k
                )
                own_deg[k] = deg_k
                leaf_eta[k] = fk.compute_eta(c_k, d_k, rms_k) + drop_k

            # Inner leaf eta per leaf
            inner_eta = np.array(
                [
                    _estimate_inner_leaf_eta(
                        f_act[i : i + 1], float(tree.h[inner_ids[i]])
                    )
                    for i in range(n_inner)
                ],
                dtype=np.float64,
            )

            # Check refinement criteria
            tau_abs = float(tau_eta) * max(float(potential_scale_m), 1.0e-30)
            refine_mask = np.zeros(tree.n_leaves, dtype=bool)
            for i in range(n_inner):
                lid = int(inner_ids[i])
                if inner_eta[i] > tau_abs and int(tree.levels[lid]) < self.max_level:
                    refine_mask[lid] = True
            for k in range(n_cut):
                lid = int(cut_ids[k])
                no_fit = fits[k] is None
                if (leaf_eta[k] > tau_abs or no_fit) and int(
                    tree.levels[lid]
                ) < self.max_level:
                    refine_mask[lid] = True

            if refine_mask.any() and p_idx < max_passes - 1:
                tree.refine_and_balance(refine_mask)
                continue

            # Final pass: build outside layer, apply optional lender rule, assemble
            # density
            out_cand = np.flatnonzero(cls == 0)
            cut_tree = cKDTree(tree.centers[cut_ids])
            out_ids_list: list[int] = []
            out_donor_list: list[int] = []
            for oid in out_cand:
                h_o = float(tree.h[oid])
                d_c, c_loc = cut_tree.query(tree.centers[oid])
                c_id = int(cut_ids[c_loc])
                h_c = float(tree.h[c_id])
                nbrs = tree.leaf_neighbors(int(oid))
                touches_act = bool(np.any(cls[nbrs] > 0))
                if (
                    d_c
                    < (self.outside_layer_width + 0.5 * math.sqrt(3.0))
                    * max(h_o, h_c)
                    or touches_act
                ):
                    out_ids_list.append(int(oid))
                    out_donor_list.append(int(c_loc))
            out_ids = np.asarray(out_ids_list, dtype=np.int64)
            out_donors = np.asarray(out_donor_list, dtype=np.int64)
            layer_donor = np.concatenate(
                [np.arange(n_cut, dtype=np.int64), out_donors], axis=0
            )

            chosen_lender = np.arange(n_cut, dtype=np.int64)
            chosen_degree = own_deg.copy()
            if lender_mode == "lender":
                leaf_to_cut = np.full(tree.n_leaves, -1, dtype=np.int64)
                leaf_to_cut[cut_ids] = np.arange(n_cut, dtype=np.int64)
                tiny_k = np.flatnonzero(
                    (shares < self.lender_search_limit)
                    | np.array([f is None for f in fits], dtype=bool)
                )
                sub_box_nodes = _BOX_NODES[_SUB_NODES_64_IDX]
                sp_min = 0.15 * float(np.min(tree.h))
                for k_raw in tiny_k:
                    k = int(k_raw)
                    lid = int(cut_ids[k])
                    h_k = float(tree.h[lid])
                    nbr_leaves = tree.leaf_neighbors(lid)
                    nbr_cuts = sorted(
                        int(leaf_to_cut[nl])
                        for nl in nbr_leaves
                        if leaf_to_cut[nl] >= 0
                    )
                    cands = ([k] if fits[k] is not None else []) + [
                        j for j in nbr_cuts if fits[j] is not None
                    ]
                    if not cands:
                        continue
                    child_rows = np.flatnonzero(layer_donor == k)
                    child_lids = np.concatenate([cut_ids, out_ids])[child_rows]
                    z_out = (
                        tree.lower[child_lids][:, None, :]
                        + tree.h[child_lids][:, None, None]
                        * sub_box_nodes[None, :, :]
                    ).reshape(-1, 3)
                    d_out = self.surface.find_foot_points(
                        z_out, sample_spacing=sp_min
                    ).depth
                    keep_o = (d_out < 0.0) & (d_out > -0.3 * h_k)
                    reach = _compute_lender_reach(
                        leaf_idx=k,
                        leaf_lower=tree.lower[lid],
                        leaf_h=h_k,
                        piece=pieces[k],
                        outside_points=z_out[keep_o],
                        outside_depths=d_out[keep_o],
                        candidate_lenders=cands,
                        fits=fits,
                    )
                    j_sel, n_sel, _ = select_lender_and_degree(
                        reach, a_list, sig_arr, sw_arr
                    )
                    chosen_lender[k] = j_sel
                    chosen_degree[k] = n_sel

            filled_ids = np.concatenate([inner_ids, cut_ids, out_ids], axis=0)
            density = np.zeros((len(filled_ids), _NODES_PER_BOX), dtype=np.float64)
            density[:n_inner] = f_act[:n_inner]
            trunc_c: list[np.ndarray | None] = [None] * n_cut
            for k in range(n_cut):
                j = int(chosen_lender[k])
                fj = fits[j]
                dj = d_list[j]
                if fj is not None and dj is not None:
                    trunc_c[k] = fj.truncated_coefficients(dj, int(chosen_degree[k]))
            for row_off, don_k in enumerate(layer_donor):
                k = int(don_k)
                j = int(chosen_lender[k])
                fj = fits[j]
                ck = trunc_c[k]
                if fj is None or ck is None:
                    continue
                lid = int(filled_ids[n_inner + row_off])
                density[n_inner + row_off] = _eval_poly_on_leaf_nodes(
                    ck,
                    fj.degree,
                    fj.box_lower,
                    fj.box_upper,
                    tree.lower[lid],
                    float(tree.h[lid]),
                )

            max_sp = 0.0
            for k in range(n_cut):
                fj = fits[int(chosen_lender[k])]
                if fj is not None:
                    max_sp = max(
                        max_sp, float(fj.s_prime_by_deg[int(chosen_degree[k])])
                    )

            finite_eta = leaf_eta[np.isfinite(leaf_eta)]
            eta_abs = max(
                float(np.max(finite_eta)) if len(finite_eta) else 0.0,
                float(np.max(inner_eta)) if len(inner_eta) else 0.0,
            )
            return AdaptiveExtensionResult(
                tree=tree,
                density_filled=density,
                leaf_lower=tree.lower[filled_ids].copy(),
                leaf_h=tree.h[filled_ids].copy(),
                leaf_levels=tree.levels[filled_ids].copy(),
                inner_ids=inner_ids,
                cut_ids=cut_ids,
                outside_ids=out_ids,
                chosen_lender=chosen_lender,
                chosen_degree=chosen_degree,
                leaf_eta_total=leaf_eta,
                eta_abs=eta_abs,
                max_sprime_used=max_sp,
                n_passes=n_passes,
                n_borrowed_leaves=int(np.sum(chosen_lender != np.arange(n_cut))),
                is_balanced=tree.is_2to1_balanced(),
            )

        raise RuntimeError("adaptive extension loop terminated unexpectedly")


def adaptive_volume_potential_at_points(
    result: AdaptiveExtensionResult | LocalExtensionResult,
    targets: np.ndarray,
    *,
    fmm_tol: float = 1.0e-12,
    workers: int = 1,
) -> np.ndarray:
    """Evaluate 3D Laplace volume potential ``V[F]`` on adaptive or uniform
    extensions.
    """
    return _eval_volume_potential_multilevel(
        result.leaf_lower,
        result.leaf_h,
        result.density_filled,
        targets,
        fmm_tol=fmm_tol,
        workers=workers,
    )


def solve_adaptive_cutcell_laplace_bvp(
    surface: ParametricSurface3D,
    extension_result: AdaptiveExtensionResult,
    boundary_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    panel_side: float | None = None,
    bie_order: int = 10,
    gmres_tol: float = 1.0e-11,
    workers: int = 1,
) -> tuple[np.ndarray, int]:
    """Solve ``-Lap phi = f`` on an adaptive 2:1 balanced extension.

    Evaluates the multi-level volume potential ``V[F]`` on the boundary panel
    mesh and targets, solves the surface double-layer BIE
    ``(-1/2 + K) mu = b - V[F]`` to cancel the harmonic exterior-layer
    potential, and returns ``(phi_targets, gmres_iters)``.
    """
    side = (
        2.0 * float(np.min(extension_result.leaf_h))
        if panel_side is None
        else float(panel_side)
    )
    mesh = surface.build_base_panels(side, order=int(bie_order))
    surf_pts = mesh.nodes.reshape(-1, 3)
    tgt_pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    all_pts = np.concatenate([surf_pts, tgt_pts], axis=0)
    v_all = adaptive_volume_potential_at_points(
        extension_result, all_pts, workers=workers
    )
    v_surf = v_all[: len(surf_pts)]
    v_tgt = v_all[len(surf_pts) :]
    b_surf = np.asarray(boundary_fn(surf_pts), dtype=np.float64).reshape(-1)
    mu, iters = _solve_surface_double_layer_bie(
        mesh, b_surf - v_surf, gmres_tol=gmres_tol
    )
    d_tgt = _eval_double_layer_interior(mesh, mu, tgt_pts)
    return v_tgt + d_tgt, iters
