# SPDX-License-Identifier: MIT
"""Six-cone List-2 partitioning and Laplace/Yukawa exponential M2L quadrature."""

from __future__ import annotations

import math
from dataclasses import make_dataclass
from functools import lru_cache

import numpy as np
from scipy.special import j0, jv, roots_legendre

from volumential.fmm.taylor_m2l.basis._polynomial import _freeze
from volumential.fmm.taylor_m2l.operators import _quadrature as _tq
from volumential.fmm.taylor_m2l.operators._ggq_tables import (
    _PRECOMPUTED_LAPLACE_GGQ,
)


_CONE_AXIS, _CONE_SIGN, CONE_NAMES = _tq.CONE_AXIS, _tq.CONE_SIGN, _tq.CONE_NAMES
classify_list2_offset = _tq.classify_list2_offset
_A3 = tuple[np.ndarray, np.ndarray, np.ndarray]
_QR_FIELDS = [
    ("tol", float), ("kappa_b", float), ("n_lam", int),
    ("s_nodes", np.ndarray), ("k_tan_nodes", np.ndarray), ("weights", np.ndarray),
    ("n_phi_half_by_axis", _A3), ("mode_counts_by_axis", tuple[int, int, int]),
    *((f"{n}_by_axis", _A3) for n in (
        "ring_of_mode", "ring_starts", "s_mode", "k_u", "k_v", "alpha", "weight_mode"
    )),
    ("shift_re_by_cone", tuple[np.ndarray, ...]),
    ("shift_im_by_cone", tuple[np.ndarray, ...]),
]
_ExpQRBase = make_dataclass("_ExpQRBase", _QR_FIELDS, frozen=True)


def _offset_to_local_frame(
    dx: int, dy: int, dz: int, cone_id: int
) -> tuple[int, int, int]:
    du, dv, dd = _tq.offset_to_local_frame(cone_id, dx, dy, dz)
    return du, dv, dd


def canonical_list2_cone_tables() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray
]:
    """Build canonical 6-cone offset tables and direct 343-entry lookup tables."""
    return _tq.canonical_list2_cone_tables(3)


class ExpM2LQuadratureRule(_ExpQRBase):
    """Discretized 6-directional exponential M2L quadrature rule on a unit box."""

    @property
    def avg_mode_count(self) -> float:
        """Return average exponential mode count :math:`S_e` across the 6 cones."""
        return float(sum(self.mode_counts_by_axis)) / 3.0

    @property
    def max_mode_count(self) -> int:
        """Return maximum exponential mode count across the 6 cones."""
        return int(max(self.mode_counts_by_axis))

    def eval_greens_approx(
        self, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, cone_id: int
    ) -> np.ndarray:
        """Evaluate the directional exponential Green's approximation at offsets."""
        if not 0 <= cone_id <= 5:
            raise ValueError(f"invalid cone_id={cone_id!r}")
        ax, sgn = _CONE_AXIS[cone_id], _CONE_SIGN[cone_id]
        u, v, d_raw = ((dx, dy, dz), (dz, dx, dy), (dy, dz, dx))[ax]
        d = d_raw if sgn > 0 else -d_raw
        s_m, ku, kv = (
            self.s_mode_by_axis[ax], self.k_u_by_axis[ax], self.k_v_by_axis[ax]
        )
        return (
            np.exp(-d[:, None] * s_m[None])
            * np.cos(u[:, None] * ku[None] + v[:, None] * kv[None])
        ) @ self.weight_mode_by_axis[ax]


def _two_panel_gl(
    n1: int, n2: int, t_split: float, t_max: float, gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    (x1, w1), (x2, w2) = roots_legendre(n1), roots_legendre(n2)
    h1, h2 = 0.5 * t_split, 0.5 * (t_max - t_split)
    t = np.concatenate([h1 * (x1 + 1.0), h2 * x2 + 0.5 * (t_max + t_split)])
    return (
        np.ascontiguousarray(t + gamma, np.float64),
        np.ascontiguousarray(np.sqrt(np.maximum(t * (t + 2.0 * gamma), 0.0))),
        np.ascontiguousarray(np.concatenate([h1 * w1, h2 * w2]), np.float64),
    )


def _build_yukawa_radial_rule(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gamma, rmax = float(kappa_b), 4.0 * math.sqrt(2.0)
    z = np.concatenate([
        np.ones(36), np.linspace(1.0, 4.0, 20), np.full(24, 4.0),
        np.linspace(1.0, 4.0, 20),
    ])
    rho = np.concatenate([
        np.linspace(0.0, rmax, 36), np.full(20, rmax),
        np.linspace(0.0, rmax, 24), np.zeros(20),
    ])
    r = np.sqrt(z * z + rho * rho)
    exact, t_max = np.exp(-gamma * r) / r, math.log(12.0 / tol) + 3.0
    t_split = min(0.5 * t_max, max(1.0, 4.0 / max(gamma, 1.0)))
    for n_tot in range(10, 128, 2):
        n1 = max(4, n_tot // 3)
        s_n, k_t, w_n = _two_panel_gl(n1, n_tot - n1, t_split, t_max, gamma)
        app = (np.exp(-z[:, None] * s_n[None]) * j0(rho[:, None] * k_t[None])) @ w_n
        err = float(np.max(np.abs(app - exact) / np.maximum(exact, 1e-300)))
        if err < 0.5 * tol:
            return s_n, k_t, w_n
    return _two_panel_gl(48, 80, t_split, t_max, gamma)


def _pick_azimuthal_rings_yukawa(
    s_nodes: np.ndarray, k_tan: np.ndarray, weights: np.ndarray,
    tol: float, kappa_b: float, rho_max: float,
) -> np.ndarray:
    gamma, n_lam = float(kappa_b), int(s_nodes.size)
    rgrid = np.linspace(0.2, rho_max, 28)
    r3 = np.sqrt(1.0 + rgrid * rgrid)
    inv_ex, thresh = r3 * np.exp(gamma * r3), 0.25 * tol / math.sqrt(max(n_lam, 1))
    hs = np.array([
        next((h for h in range(1, 140)
              if 2.0 * float(weights[i]) * math.exp(-float(s_nodes[i]))
              * float(np.max(np.abs(jv(2 * h, float(k_tan[i]) * rgrid)) * inv_ex))
              < thresh), 96)
        for i in range(n_lam)
    ], dtype=np.int32)
    return np.maximum.accumulate(hs)


@lru_cache(maxsize=64)
def _build_exp_m2l_quadrature_cached(
    tol_key: float, kappa_b_key: float
) -> ExpM2LQuadratureRule:
    tol, gamma = float(tol_key), float(kappa_b_key)
    if gamma == 0.0:
        exp_k = max(2, min(12, math.ceil(-math.log10(tol) - 1e-12)))
        lam_t, w_t, hz_t, hy_t, hx_t = _PRECOMPUTED_LAPLACE_GGQ[exp_k]
        s_nodes = np.asarray(lam_t, np.float64)
        k_tan, weights = s_nodes.copy(), np.asarray(w_t, np.float64)
        h_ax = tuple(np.asarray(h, np.int32) for h in (hz_t, hy_t, hx_t))
    else:
        s_nodes, k_tan, weights = _build_yukawa_radial_rule(tol, gamma)
        h_ax = tuple(
            _pick_azimuthal_rings_yukawa(s_nodes, k_tan, weights, tol, gamma, rho)
            for rho in (4.0 * math.sqrt(2.0), math.sqrt(20.0), 2.0 * math.sqrt(2.0))
        )
    n_lam, mc, cols = int(s_nodes.size), [], [[] for _ in range(7)]
    for hs in h_ax:
        st = np.zeros(n_lam + 1, np.int32)
        np.cumsum(hs, out=st[1:])
        mc.append(int(st[-1]))
        ang = np.concatenate([
            math.pi * (np.arange(int(h), dtype=np.float64) + 0.5) / int(h)
            for h in hs
        ])
        kt = np.repeat(k_tan, hs)
        row = (
            np.repeat(np.arange(n_lam, dtype=np.int32), hs), st,
            np.repeat(s_nodes, hs), kt * np.cos(ang), kt * np.sin(ang), ang,
            np.repeat(weights / hs.astype(np.float64), hs),
        )
        for lst, a in zip(cols, row, strict=True):
            lst.append(np.ascontiguousarray(a))
    offs_by_c, _, _ = canonical_list2_cone_tables()
    sh_re, sh_im = [], []
    for cid in range(6):
        ax, offs = _CONE_AXIS[cid], offs_by_c[cid].astype(np.float64)
        dec = np.exp(-offs[:, 2:3] * cols[2][ax][None, :])
        ph = (
            offs[:, 0:1] * cols[3][ax][None, :]
            + offs[:, 1:2] * cols[4][ax][None, :]
        )
        sh_re.append(np.ascontiguousarray(dec * np.cos(ph), np.float64))
        sh_im.append(np.ascontiguousarray(dec * np.sin(ph), np.float64))
    _freeze(s_nodes, k_tan, weights, *(a for c in cols for a in c), *sh_re, *sh_im)
    return ExpM2LQuadratureRule(
        tol, gamma, n_lam, s_nodes, k_tan, weights, h_ax, tuple(mc),
        *(tuple(c) for c in cols), tuple(sh_re), tuple(sh_im),
    )


def _check_tol(tol: float) -> float:
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    return tol_f


def build_exp_m2l_quadrature(
    tol: float, *, kappa_b: float = 0.0
) -> ExpM2LQuadratureRule:
    """Build or retrieve the 6-directional exponential quadrature rule for *tol*."""
    tol_f, gamma = _check_tol(tol), float(kappa_b)
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"kappa_b must be non-negative and finite, got {kappa_b!r}")
    return _build_exp_m2l_quadrature_cached(
        tol_f, 0.0 if gamma == 0.0 else float(f"{gamma:.12g}")
    )


def select_exp_m2l_order(tol: float, *, kappa_b: float = 0.0) -> int:
    """Select spherical-harmonic expansion order :math:`p` achieving ``< tol``."""
    base_p = math.ceil(math.log(50.0 * _check_tol(tol)) / math.log(0.525))
    return max(4, min(36, base_p + math.ceil(0.35 * max(0.0, float(kappa_b)))))
