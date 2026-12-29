# SPDX-License-Identifier: MIT
"""2D polygon and circular-arc domain geometry with corner-relative offsets."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from volumential.fmm.corner_power_band._dd_linalg import (
    _gauss_legendre_rule,
)


# ---------------------------------------------------------------------------
# 2D polygon / circular-arc domain with exact corner-relative offsets
# ---------------------------------------------------------------------------


def _sinc_rad(x: np.ndarray) -> np.ndarray:
    """Compute ``sin(x) / x`` accurately near ``x = 0``."""
    return np.sinc(x / math.pi)


class PolygonDomain2D:
    """2D piecewise-smooth domain with straight or constant-curvature sides.

    Every boundary point is parameterized by ``(corner, branch, r)``, where
    ``branch = 0`` moves counterclockwise along the side leaving ``corner`` and
    ``branch = 1`` moves clockwise along the side arriving at ``corner``.
    Displacements between points sharing a corner are always computed from
    their corner-relative offsets to avoid catastrophic cancellation near tips.

    Parameters:
        name: Human-readable domain identifier.
        vertices: Sequence of complex vertex coordinates in counterclockwise
            order.
        curvatures: Optional signed curvatures (positive for convex outward
            circular arcs; zero for straight sides).
    """

    def __init__(
        self,
        name: str,
        vertices: Sequence[complex],
        curvatures: Sequence[float] | None = None,
    ) -> None:
        self.name = name
        self.vertices = np.asarray(vertices, dtype=complex)
        self.num_vertices = len(self.vertices)
        next_v = np.roll(self.vertices, -1)
        chords = next_v - self.vertices
        self.curvatures = (
            np.zeros(self.num_vertices, dtype=float)
            if curvatures is None
            else np.asarray(curvatures, dtype=float)
        )
        half_angles = np.arcsin(self.curvatures * np.abs(chords) / 2.0)
        safe_kap = np.where(self.curvatures == 0.0, 1.0, self.curvatures)
        self.side_lengths = np.where(
            self.curvatures == 0.0,
            np.abs(chords),
            2.0 * half_angles / safe_kap,
        )
        phi0 = np.angle(chords) - half_angles
        phi1 = np.angle(chords) + half_angles
        self.tangent_out = np.exp(1j * phi0)
        self.tangent_in = -np.exp(1j * np.roll(phi1, 1))
        self.opening_angles = np.mod(
            np.angle(self.tangent_in / self.tangent_out), 2.0 * math.pi
        )
        self.diameter = float(
            max(
                abs(a - b)
                for a in self.vertices
                for b in self.vertices
            )
        )
        self.shorter_side = np.minimum(
            self.side_lengths, np.roll(self.side_lengths, 1)
        )
        self.is_straight = bool(np.all(self.curvatures == 0.0))

    def boundary_points(
        self,
        corner: int | np.ndarray,
        branch: int | np.ndarray,
        r: np.ndarray,
        *,
        flatten_curvature: bool = False,
    ) -> BoundaryPoints2D:
        """Construct vectorized boundary points with exact corner offsets."""
        return BoundaryPoints2D(
            self, corner, branch, r, flatten_curvature=flatten_curvature
        )


class BoundaryPoints2D:
    """Vectorized boundary samples carrying exact corner-relative offsets.

    Parameters:
        domain: Parent :class:`PolygonDomain2D`.
        corner: Corner index (or array of indices).
        branch: Side branch ``0`` (leaving) or ``1`` (arriving).
        r: Arc-length distance(s) from the corner.
        flatten_curvature: If ``True``, project onto the straight tangent wedge.
    """

    def __init__(
        self,
        domain: PolygonDomain2D,
        corner: int | np.ndarray,
        branch: int | np.ndarray,
        r: np.ndarray,
        *,
        flatten_curvature: bool = False,
    ) -> None:
        r_arr = np.asarray(r, dtype=float)
        cor_arr = np.broadcast_to(np.asarray(corner), r_arr.shape).astype(int)
        br_arr = np.broadcast_to(np.asarray(branch), r_arr.shape).astype(int)
        self.domain = domain
        self.corner = cor_arr
        self.branch = br_arr
        self.r = r_arr
        self.side = np.where(
            br_arr == 0, cor_arr, (cor_arr - 1) % domain.num_vertices
        )
        kap = (
            np.zeros(r_arr.shape, dtype=float)
            if flatten_curvature
            else domain.curvatures[self.side]
        )
        self.curvature = kap
        sgn = np.where(br_arr == 0, 1.0, -1.0)
        unit_dir = np.where(
            br_arr == 0,
            domain.tangent_out[cor_arr],
            domain.tangent_in[cor_arr],
        )
        self.offset = (
            unit_dir
            * r_arr
            * np.exp(0.5j * sgn * kap * r_arr)
            * _sinc_rad(0.5 * kap * r_arr)
        )
        self.z = domain.vertices[cor_arr] + self.offset
        self.tangent = sgn * unit_dir * np.exp(1j * sgn * kap * r_arr)
        self.normal = -1j * self.tangent
        self.arc_s = np.where(
            br_arr == 0, r_arr, domain.side_lengths[self.side] - r_arr
        )

    def __len__(self) -> int:
        return len(self.r)


@dataclass(frozen=True)
class _BoundaryPanel:
    """Single boundary panel ``[r_lo, r_hi]`` on a corner branch."""

    corner: int
    branch: int
    r_lo: float
    r_hi: float

    @property
    def length(self) -> float:
        """Arc length of the panel."""
        return self.r_hi - self.r_lo

    def map_r(self, xi: np.ndarray) -> np.ndarray:
        """Map reference nodes ``xi in [-1, 1]`` to CCW-ordered radii."""
        sgn = 1.0 if self.branch == 0 else -1.0
        return 0.5 * (self.r_lo + self.r_hi) + 0.5 * self.length * sgn * xi


def _boundary_displacements(
    x_pts: BoundaryPoints2D, y_pts: BoundaryPoints2D
) -> tuple[np.ndarray, np.ndarray]:
    """Return cancellation-free ``x - y`` and same-side mask."""
    disp = x_pts.z[:, None] - y_pts.z[None, :]
    same_corner = x_pts.corner[:, None] == y_pts.corner[None, :]
    disp = np.where(
        same_corner, x_pts.offset[:, None] - y_pts.offset[None, :], disp
    )
    same_side = x_pts.side[:, None] == y_pts.side[None, :]
    return disp, same_side


def _bie_kernel_matrix(
    x_pts: BoundaryPoints2D,
    y_pts: BoundaryPoints2D,
    kind: str,
) -> np.ndarray:
    """Evaluate unweighted BIE kernel ``-2K`` (Dirichlet) or ``2K'`` (Neumann)."""
    disp, same_side = _boundary_displacements(x_pts, y_pts)
    r2 = np.where(same_side, 1.0, np.real(disp * np.conj(disp)))
    nu = y_pts.normal[None, :] if kind == "dirichlet" else x_pts.normal[:, None]
    val = -np.real(disp * np.conj(nu)) / (math.pi * r2)
    kap_y = np.broadcast_to(y_pts.curvature[None, :], disp.shape)
    same_val = (kap_y / (2.0 * math.pi)) * (1.0 if kind == "dirichlet" else -1.0)
    return np.where(same_side, same_val, val)


def _panel_points(
    domain: PolygonDomain2D,
    panels: Sequence[_BoundaryPanel],
    order: int,
    *,
    flatten_curvature: bool = False,
) -> tuple[BoundaryPoints2D, np.ndarray]:
    """Assemble Gauss-Legendre points and weights for a list of panels."""
    gx, gw, _ = _gauss_legendre_rule(order)
    corners = np.repeat([p.corner for p in panels], order)
    branches = np.repeat([p.branch for p in panels], order)
    radii = np.concatenate([p.map_r(gx) for p in panels])
    weights = np.concatenate([0.5 * p.length * gw for p in panels])
    pts = BoundaryPoints2D(
        domain, corners, branches, radii, flatten_curvature=flatten_curvature
    )
    return pts, weights


def _coarse_polygon_mesh(
    domain: PolygonDomain2D,
    panels_per_shortest_side: int = 4,
) -> tuple[list[_BoundaryPanel], list[int], np.ndarray]:
    """Partition ``domain`` into 4-panel corner stars and middle panels."""
    h_corner = domain.shorter_side / float(panels_per_shortest_side)
    panels: list[_BoundaryPanel] = []
    star_starts: list[int] = []
    for c in range(domain.num_vertices):
        star_starts.append(len(panels))
        hc = float(h_corner[c])
        panels.extend(
            [
                _BoundaryPanel(c, 1, hc, 2.0 * hc),
                _BoundaryPanel(c, 1, 0.0, hc),
                _BoundaryPanel(c, 0, 0.0, hc),
                _BoundaryPanel(c, 0, hc, 2.0 * hc),
            ]
        )
        c_next = (c + 1) % domain.num_vertices
        side_len = float(domain.side_lengths[c])
        a_mid = 2.0 * hc
        b_mid = side_len - 2.0 * float(h_corner[c_next])
        if b_mid - a_mid > 1e-12 * side_len:
            h_max = max(hc, float(h_corner[c_next]))
            n_mid = max(1, math.ceil((b_mid - a_mid) / h_max * (1.0 - 1e-12)))
            edges = np.linspace(a_mid, b_mid, n_mid + 1)
            for u, v in pairwise(edges):
                if 0.5 * (u + v) <= 0.5 * side_len:
                    panels.append(_BoundaryPanel(c, 0, float(u), float(v)))
                else:
                    panels.append(
                        _BoundaryPanel(
                            c_next,
                            1,
                            float(side_len - v),
                            float(side_len - u),
                        )
                    )
    return panels, star_starts, h_corner


def make_benchmark_polygon(name: str) -> PolygonDomain2D:
    """Construct standard 2D benchmark polygonal and circular-arc domains.

    Supported names:

    - ``"L"``: standard L-shape with a 270-degree re-entrant corner at
      ``(1, 1)``.
    - ``"T"``: thin triangle with a 20-degree acute corner at the origin.
    - ``"H"``: non-convex 6-gon with a 338-degree slit-like corner at ``0``.
    - ``"L_symmetric"``: origin-centered L-shape with a 270-degree corner at
      ``0`` and a 90-degree convex corner at ``-1 + 1j``.
    - ``"lens"``: curved 60-degree circular-arc lens with vertices ``[-1, 1]``.

    Parameters:
        name: Benchmark domain name.

    Returns:
        :class:`PolygonDomain2D` instance.
    """
    if name == "L":
        return PolygonDomain2D(
            "L", [0.0, 2.0, 2.0 + 1j, 1.0 + 1j, 1.0 + 2j, 2j]
        )
    if name == "T":
        return PolygonDomain2D(
            "T", [0.0, 1.0, 0.9 * np.exp(1j * math.pi / 9.0)]
        )
    if name == "H":
        return PolygonDomain2D(
            "H",
            [
                0.0,
                0.9,
                0.7 + 1j,
                -1.0 + 0.8j,
                -0.5 - 1j,
                0.7 * np.exp(5.9j),
            ],
        )
    if name == "L_symmetric":
        return PolygonDomain2D(
            "L_symmetric",
            [0.0, 1.0, 1.0 + 1j, -1.0 + 1j, -1.0 - 1j, -1j],
        )
    if name == "lens":
        kap = math.sin(math.pi / 3.0)
        return PolygonDomain2D("lens", [-1.0, 1.0], [kap, kap])
    raise ValueError(f"Unknown benchmark polygon {name!r}")


# ---------------------------------------------------------------------------
# Cancellation-free side polynomial fit for corner value splitting
# ---------------------------------------------------------------------------


def _shifted_chebyshev_and_diff(
    r: np.ndarray, degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``T_k(2r - 1)`` and ``T_k(2r - 1) - T_k(-1)`` stably.

    Uses the trigonometric identity
    :math:`T_k(2r - 1) - T_k(-1) = -2(-1)^k \\sin^2(k \\arcsin\\sqrt{r})`
    to avoid subtractive cancellation as :math:`r \\to 0`.
    """
    psi = np.arcsin(np.sqrt(np.clip(np.asarray(r, dtype=float), 0.0, 1.0)))[
        :, None
    ]
    k = np.arange(degree + 1, dtype=float)[None, :]
    sign = 1.0 - 2.0 * (np.arange(degree + 1) % 2)
    val = sign * np.cos(2.0 * k * psi)
    diff = -2.0 * sign * (np.sin(k * psi) ** 2)
    return val, diff


class ShiftedChebyshevSideFit:
    """Cancellation-free polynomial fit of boundary data on a corner side.

    Fits smooth boundary data :math:`g(r)` on :math:`r \\in (0, 1]` in the
    shifted Chebyshev basis :math:`T_k(2r - 1)` with holdout degree selection
    and evaluates :math:`g(r) - g(0)` without subtractive cancellation as
    :math:`r \\to 0`.

    Parameters:
        r_samples: 1D sample coordinates in ``(0, 1]``.
        values: 1D boundary data values at ``r_samples``.
        max_degree: Maximum Chebyshev polynomial degree (default ``24``).
    """

    def __init__(
        self,
        r_samples: np.ndarray,
        values: np.ndarray,
        *,
        max_degree: int = 24,
    ) -> None:
        r_arr = np.asarray(r_samples, dtype=float)
        g_arr = np.asarray(values, dtype=float)
        d_cap = min(max_degree, max(1, len(r_arr) // 2 - 1))
        basis, _ = _shifted_chebyshev_and_diff(r_arr, d_cap)
        even_idx = np.arange(0, len(r_arr), 2)
        odd_idx = np.arange(1, len(r_arr), 2)
        residuals: list[float] = []
        for deg in range(d_cap + 1):
            coef, *_ = np.linalg.lstsq(
                basis[even_idx, : deg + 1], g_arr[even_idx], rcond=None
            )
            err = float(
                np.max(np.abs(basis[odd_idx, : deg + 1] @ coef - g_arr[odd_idx]))
            )
            residuals.append(err)
        self.degree = int(np.argmin(residuals))
        self.holdout_error = residuals[self.degree]
        self.coefficients, *_ = np.linalg.lstsq(
            basis[:, : self.degree + 1], g_arr, rcond=None
        )

    def difference_from_tip(self, r: np.ndarray) -> np.ndarray:
        """Evaluate ``g(r) - g(0)`` without subtractive cancellation."""
        _, diff_mat = _shifted_chebyshev_and_diff(
            np.asarray(r, dtype=float), self.degree
        )
        return diff_mat @ self.coefficients
