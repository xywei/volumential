# SPDX-License-Identifier: MIT
"""2D polygon and circular-arc domain geometry with corner-relative offsets."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.special import hankel1, k0, k1

from ..recursive_3d_rcip.primitives import _green_2d_radial, _pde_dtype
from . import _dd_linalg as _dd


_EULER_GAMMA = 0.5772156649015329
_free_space_green_2d = _green_2d_radial

def _validate_pde(pde: str, param: float) -> tuple[str, float]:
    pn = pde.lower()
    if pn not in ("laplace", "yukawa", "helmholtz"):
        raise ValueError(f"pde must be laplace/yukawa/helmholtz, got {pde!r}")
    if pn == "laplace":
        return "laplace", 0.0
    if (pv := float(param)) <= 0.0:
        raise ValueError(f"param must be strictly positive for {pn!r}, got {param}")
    return pn, pv

def _kernel_alpha_beta(r, pde: str, param: float):
    ra = np.asarray(r, float)
    if pde == "laplace":
        return np.ones_like(ra), np.zeros_like(ra)
    kr = param * ra
    if pde == "yukawa":
        return kr * k1(kr), -(param * param / (2.0 * math.pi)) * k0(kr)
    return (
        (0.5j * math.pi) * kr * hankel1(1, kr),
        (0.25j * param * param) * hankel1(0, kr),
    )

def _kernel_alpha(r, pde: str, param: float):
    ra = np.asarray(r, float)
    if pde == "laplace":
        return np.ones_like(ra)
    nz = (param * ra) > 0.0
    av = _kernel_alpha_beta(np.where(nz, ra, 1.0 / param), pde, param)[0]
    return np.where(nz, av, 1.0 + (0.0j if pde == "helmholtz" else 0.0))

def _kernel_alpha_m1_over_r2(r, pde: str, param: float):
    ra = np.asarray(r, float)
    if pde == "laplace":
        return np.zeros_like(ra)
    kr = param * ra
    sm = kr < 1e-3
    krs, rl = np.where(sm, np.maximum(kr, 1e-300), 1.0), np.where(sm, 1.0, ra)
    log_t, z2 = np.log(0.5 * krs) + _EULER_GAMMA, 0.25 * krs * krs
    lt, sgn = (log_t, 1.0) if pde == "yukawa" else (log_t - 0.5j * math.pi, -1.0)
    ser = (0.5 * sgn * param * param) * (
        (lt - 0.5) + sgn * (z2 / 2) * (lt - 1.25)
        + (z2 * z2 / 12) * (lt - 5 / 3) + sgn * (z2**3 / 144) * (lt - 47 / 24)
    )
    al = _kernel_alpha_beta(rl, pde, param)[0]
    return np.where(sm, ser, (al - 1.0) / (rl * rl))

def _sinc_rad(x):
    return np.sinc(x / math.pi)

class PolygonDomain2D:
    """2D piecewise-smooth domain with straight or constant-curvature sides."""

    def __init__(
        self, name: str, vertices: Sequence[complex],
        curvatures: Sequence[float] | None = None,
    ) -> None:
        v = np.asarray(vertices, complex)
        self.name, self.vertices, self.num_vertices = name, v, len(v)
        ch = np.roll(v, -1) - v
        k = (
            np.zeros(len(v), float) if curvatures is None
            else np.asarray(curvatures, float)
        )
        ha, sk = np.arcsin(k * np.abs(ch) / 2.0), np.where(k == 0.0, 1.0, k)
        self.curvatures, ang = k, np.angle(ch)
        self.side_lengths = np.where(k == 0.0, np.abs(ch), 2 * ha / sk)
        self.tangent_out = np.exp(1j * (ang - ha))
        self.tangent_in = -np.exp(1j * np.roll(ang + ha, 1))
        self.opening_angles = np.mod(
            np.angle(self.tangent_in / self.tangent_out), 2.0 * math.pi,
        )
        self.diameter = float(np.max(np.abs(v[:, None] - v[None, :])))
        sl = self.side_lengths
        self.shorter_side = np.minimum(sl, np.roll(sl, 1))
        self.is_straight = bool(np.all(k == 0.0))

    def boundary_points(
        self, corner: int | np.ndarray, branch: int | np.ndarray, r: np.ndarray,
        *, flatten_curvature: bool = False,
    ) -> BoundaryPoints2D:
        """Construct vectorized boundary points with exact corner offsets."""
        return BoundaryPoints2D(
            self, corner, branch, r, flatten_curvature=flatten_curvature,
        )

class BoundaryPoints2D:
    """Vectorized boundary samples carrying exact corner-relative offsets."""

    def __init__(
        self, domain: PolygonDomain2D, corner: int | np.ndarray,
        branch: int | np.ndarray, r: np.ndarray, *, flatten_curvature: bool = False,
    ) -> None:
        ra = np.asarray(r, float)
        cor = np.broadcast_to(np.asarray(corner), ra.shape).astype(int)
        br = np.broadcast_to(np.asarray(branch), ra.shape).astype(int)
        self.domain, self.corner, self.branch, self.r = domain, cor, br, ra
        self.side = np.where(br == 0, cor, (cor - 1) % domain.num_vertices)
        kap = (
            np.zeros(ra.shape, float) if flatten_curvature
            else domain.curvatures[self.side]
        )
        self.curvature, sgn = kap, np.where(br == 0, 1.0, -1.0)
        ud = np.where(br == 0, domain.tangent_out[cor], domain.tangent_in[cor])
        self.offset = (
            ud * ra * np.exp(0.5j * sgn * kap * ra) * _sinc_rad(0.5 * kap * ra)
        )
        self.z = domain.vertices[cor] + self.offset
        self.tangent = sgn * ud * np.exp(1j * sgn * kap * ra)
        self.normal = -1j * self.tangent
        self.arc_s = np.where(br == 0, ra, domain.side_lengths[self.side] - ra)

    def __len__(self) -> int:
        return len(self.r)

@dataclass(frozen=True)
class _BoundaryPanel:
    corner: int
    branch: int
    r_lo: float
    r_hi: float

    @property
    def length(self) -> float:
        return self.r_hi - self.r_lo

    def map_r(self, xi):
        sgn = 1.0 if self.branch == 0 else -1.0
        return 0.5 * (self.r_lo + self.r_hi) + 0.5 * self.length * sgn * xi

def _star_panels(corner: int, hc: float, six: bool = False):
    segs = (
        ((1, hc, 2 * hc), (1, 0.5 * hc, hc), (1, 0.0, 0.5 * hc),
         (0, 0.0, 0.5 * hc), (0, 0.5 * hc, hc), (0, hc, 2 * hc))
        if six else ((1, hc, 2 * hc), (1, 0.0, hc), (0, 0.0, hc), (0, hc, 2 * hc))
    )
    return [_BoundaryPanel(corner, br, a, b) for br, a, b in segs]

def _group_by_panel_order(panels):
    by_o: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
    for p, v in panels:
        by_o.setdefault(len(v), []).append((p, v))
    return by_o

def _boundary_displacements(x_pts, y_pts):
    disp = np.where(
        x_pts.corner[:, None] == y_pts.corner[None, :],
        x_pts.offset[:, None] - y_pts.offset[None, :],
        x_pts.z[:, None] - y_pts.z[None, :],
    )
    return disp, x_pts.side[:, None] == y_pts.side[None, :]

def _mixed_ds_kernel_matrix(
    x_pts, y_pts, x_is_d, y_is_d, *, pde: str = "laplace", param: float = 0.0,
):
    pn, pv = _validate_pde(pde, param)
    isl = pn == "laplace"
    dp, ss = _boundary_displacements(x_pts, y_pts)
    r2_raw = np.real(dp * np.conj(dp))
    sp = ss & (r2_raw <= 1e-300)
    r2 = np.where(ss if isl else sp, 1.0, r2_raw)
    sv = np.broadcast_to(y_pts.curvature[None, :], dp.shape) / (2.0 * math.pi)
    xd, yd = x_is_d[:, None], y_is_d[None, :]
    out = np.zeros(dp.shape, dtype=_pde_dtype(pn))
    ra = None if isl else np.sqrt(r2)
    alp, beta = (1.0, 0.0) if isl else _kernel_alpha_beta(ra, pn, pv)
    uy = np.real(dp * np.conj(y_pts.normal[None, :]))
    ux = np.real(dp * np.conj(x_pts.normal[:, None]))
    if np.any(x_is_d) and np.any(y_is_d):
        kdd = np.where(sp, sv, np.where(ss, sv * alp, -alp * uy / (math.pi * r2)))
        out = np.where(xd & yd, kdd, out)
    if np.any(x_is_d) and np.any(~y_is_d):
        if isl:
            gb = 0.5 * np.log(r2) / math.pi
        else:
            gb = -2.0 * _free_space_green_2d(ra, pn, pv)
        out = np.where(xd & (~yd), np.where(ss, 0.0, gb), out)
    if np.any(~x_is_d) and np.any(~y_is_d):
        knn = np.where(sp, -sv, np.where(ss, -sv * alp, -alp * ux / (math.pi * r2)))
        out = np.where((~xd) & (~yd), knn, out)
    if np.any(~x_is_d) and np.any(y_is_d):
        if isl:
            den = 1j * math.pi * np.where(ss, 1.0 + 0.0j, dp * dp)
            knd = np.real(x_pts.normal[:, None] * (-y_pts.tangent[None, :] / den))
        else:
            nd = np.real(x_pts.normal[:, None] * np.conj(y_pts.normal[None, :]))
            knd = (alp / (math.pi * r2)) * (nd - 2 * ux * uy / r2)
            knd = knd + 2 * beta * ux * uy / r2
        out = np.where((~xd) & yd, np.where(ss, 0.0, knd), out)
    return out

def _bie_kernel_matrix(x_pts, y_pts, kind: str, *, pde="laplace", param=0.0):
    d = kind == "dirichlet"
    return _mixed_ds_kernel_matrix(
        x_pts, y_pts, np.full(len(x_pts), d, bool), np.full(len(y_pts), d, bool),
        pde=pde, param=param,
    )

def _panel_points(domain, panels, order: int, *, flatten_curvature: bool = False):
    gx, gw, _ = _dd._gauss_legendre_rule(order)
    pts = BoundaryPoints2D(
        domain, np.repeat([p.corner for p in panels], order),
        np.repeat([p.branch for p in panels], order),
        np.concatenate([p.map_r(gx) for p in panels]),
        flatten_curvature=flatten_curvature,
    )
    return pts, np.concatenate([0.5 * p.length * gw for p in panels])

def _coarse_polygon_mesh(domain, panels_per_shortest_side: int = 4):
    hca = domain.shorter_side / float(panels_per_shortest_side)
    panels, starts = [], []
    for c in range(domain.num_vertices):
        starts.append(len(panels))
        hc = float(hca[c])
        panels.extend(_star_panels(c, hc))
        cn, sl = (c + 1) % domain.num_vertices, float(domain.side_lengths[c])
        am, bm = 2.0 * hc, sl - 2.0 * float(hca[cn])
        if bm - am > 1e-12 * sl:
            hmax = max(hc, float(hca[cn]))
            nm = max(1, math.ceil((bm - am) / hmax * (1 - 1e-12)))
            for u, v in pairwise(np.linspace(am, bm, nm + 1)):
                panels.append(
                    _BoundaryPanel(c, 0, float(u), float(v)) if u + v <= sl
                    else _BoundaryPanel(cn, 1, float(sl - v), float(sl - u)),
                )
    return panels, starts, hca

_BENCHMARK_POLYGONS: dict[str, tuple[list[complex], list[float] | None]] = {
    "L": ([0.0, 2.0, 2.0 + 1j, 1.0 + 1j, 1.0 + 2j, 2j], None),
    "T": ([0.0, 1.0, 0.9 * complex(np.exp(1j * math.pi / 9.0))], None),
    "H": ([0.0, 0.9, 0.7 + 1j, -1.0 + 0.8j, -0.5 - 1j,
           0.7 * complex(np.exp(5.9j))], None),
    "L_symmetric": ([0.0, 1.0, 1.0 + 1j, -1.0 + 1j, -1.0 - 1j, -1j], None),
    "lens": ([-1.0, 1.0], [math.sin(math.pi / 3.0)] * 2),
}

def make_benchmark_polygon(name: str) -> PolygonDomain2D:
    """Construct standard 2D benchmark polygonal and circular-arc domains."""
    if name not in _BENCHMARK_POLYGONS:
        raise ValueError(f"Unknown benchmark polygon {name!r}")
    return PolygonDomain2D(name, *_BENCHMARK_POLYGONS[name])

def _shifted_chebyshev_and_diff(r, degree: int):
    psi = np.arcsin(np.sqrt(np.clip(np.asarray(r, float), 0.0, 1.0)))[:, None]
    k = np.arange(degree + 1, dtype=float)[None, :]
    sgn = 1.0 - 2.0 * (np.arange(degree + 1) % 2)
    return sgn * np.cos(2.0 * k * psi), -2.0 * sgn * (np.sin(k * psi) ** 2)

class ShiftedChebyshevSideFit:
    """Cancellation-free polynomial fit of boundary data on a corner side."""

    def __init__(
        self, r_samples: np.ndarray, values: np.ndarray, *, max_degree: int = 24,
    ) -> None:
        ra = np.asarray(r_samples, float)
        ga = np.asarray(values, dtype=np.result_type(np.asarray(values), float))
        dc = min(max_degree, max(1, len(ra) // 2 - 1))
        bas, _ = _shifted_chebyshev_and_diff(ra, dc)
        ev, od = np.arange(0, len(ra), 2), np.arange(1, len(ra), 2)
        res = [
            float(np.max(np.abs(
                bas[od, : d + 1]
                @ np.linalg.lstsq(bas[ev, : d + 1], ga[ev], rcond=None)[0]
                - ga[od],
            )))
            for d in range(dc + 1)
        ]
        self.degree = int(np.argmin(res))
        self.holdout_error = res[self.degree]
        self.coefficients = np.linalg.lstsq(
            bas[:, : self.degree + 1], ga, rcond=None,
        )[0]

    def difference_from_tip(self, r: np.ndarray) -> np.ndarray:
        """Evaluate ``g(r) - g(0)`` without subtractive cancellation."""
        d = _shifted_chebyshev_and_diff(np.asarray(r, float), self.degree)[1]
        return d @ self.coefficients
