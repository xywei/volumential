# SPDX-License-Identifier: MIT
"""Universal Zhao-Serkh power-band tables and 1D corner density basis."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np

from ..recursive_3d_rcip.primitives import _leggauss_cached
from . import _dd_linalg as _dd
from ._tables_data import _STANDARD_ZHAO_SERKH_TABLES


@dataclass(frozen=True)
class PowerBandTable:
    """Universal truncated-Laplace power exponents and collocation nodes."""

    gamma: float
    tol: float
    powers: tuple[float, ...]
    weights_w: tuple[float, ...]
    dirichlet_constant_node: float | None = None

def generate_power_band_table(
    gamma: float, tol: float, *, dps: int = 44,
) -> PowerBandTable:
    """Generate Zhao-Serkh powers and nodes for ``[1, gamma]`` at ``tol``."""
    if gamma <= 1.0 or not (0.0 < tol < 1.0):
        raise ValueError(f"Invalid gamma={gamma} or tol={tol}")
    try:
        import mpmath as mp
    except ImportError as exc:
        raise ImportError("mpmath is required for custom tables.") from exc
    with mp.workdps(dps):
        g_mp, log_g = mp.mpf(gamma), mp.log(mp.mpf(gamma))
        hl = float(log_g) / 2.0
        rho = math.pi / (2 * hl) + math.sqrt(1 + (math.pi / (2 * hl)) ** 2)
        n_q = int(1.2 * dps * math.log(10.0) / (2 * math.log(rho))) + 12

        def _leg_dp(z):
            p0, p1 = mp.mpf(1), z
            for j in range(2, n_q + 1):
                p0, p1 = p1, ((2 * j - 1) * z * p1 - (j - 1) * p0) / j
            return p1, n_q * (z * p1 - p0) / (z * z - 1)

        qn, qw, eps = [], [], mp.mpf(10) ** (-dps + 3)
        for z0 in _leggauss_cached(n_q)[0]:
            z = mp.mpf(float(z0))
            for _ in range(8):
                p1, dp = _leg_dp(z)
                z -= (dz := p1 / dp)
                if abs(dz) < eps:
                    break
            qn.append(z)
            qw.append(2 / ((1 - z * z) * _leg_dp(z)[1] ** 2))
        mu = [mp.exp(log_g * (1 + t) / 2) for t in qn]
        sw = [mp.sqrt(log_g / 2 * w * m) for w, m in zip(qw, mu, strict=True)]
        gram = mp.matrix(n_q, n_q)
        for i in range(n_q):
            for j in range(i + 1):
                gram[i, j] = gram[j, i] = sw[i] * sw[j] / (mu[i] + mu[j])
        evs, evec = mp.eigsy(gram)
        order = sorted(range(n_q), key=lambda k: -evs[k])
        lam = [evs[k] for k in order]
        alp = [mp.sqrt(ev) if ev > 0 else mp.mpf(0) for ev in lam]
        n_p = next((i for i, sv in enumerate(alp) if sv <= mp.mpf(tol)), None)
        if not n_p:
            raise RuntimeError(f"No rank for gamma={gamma}, tol={tol}")
        coef = [sw[k] * evec[k, order[n_p]] for k in range(n_q)]

        def _bisect(fn, grid, cnt):
            brs, vals = [], []
            for _ in range(4):
                vals = [fn(x) for x in grid]
                brs = [i for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0]
                if len(brs) >= cnt:
                    break
                grid = sorted(set(grid + [(a + b) / 2 for a, b in pairwise(grid)]))
            if len(brs) != cnt:
                raise RuntimeError(f"Expected {cnt} roots, found {len(brs)}")
            out = []
            for idx in brs:
                a, b, fa = grid[idx], grid[idx + 1], vals[idx]
                for _ in range(52):
                    fm = fn(m := (a + b) / 2)
                    a, b, fa = (a, m, fa) if fa * fm <= 0 else (m, b, fm)
                out.append((a + b) / 2)
            return out

        m_ell = 1 - 1 / (g_mp * g_mp)
        kp, pairs = mp.ellipk(m_ell), list(zip(coef, mu, strict=True))
        ns, ng = 12 * (n_p + 1), 14 * (n_p + 6)
        lo, hi = mp.log(mp.mpf("1e-3") / g_mp / (n_p + 1)), mp.log(4 * n_p + 60)

        sg = [kp * i / ns for i in range(ns + 1)]
        yg = [lo + (hi - lo) * i / ng for i in range(ng + 1)]
        powers = tuple(sorted(
            float(g_mp * mp.ellipfun("dn", s, m=m_ell))
            for s in _bisect(
                lambda s: mp.fsum(
                    c / (g_mp * mp.ellipfun("dn", s, m=m_ell) + m) for c, m in pairs
                ) / lam[n_p], sg, n_p,
            )
        ))
        wts = tuple(sorted(
            float(mp.re(mp.exp(y)))
            for y in _bisect(
                lambda y: mp.fsum(
                    c * mp.exp(-mp.exp(y) * m) for c, m in pairs
                ) / alp[n_p], yg, n_p,
            )
        ))
    return PowerBandTable(float(gamma), float(tol), powers, wts, None)

def _canonical_tol_key(tol: float):
    for exp in (4, 6, 8, 10, 12, 13, 14, 15):
        if math.isclose(tol, 10.0 ** (-exp), rel_tol=1e-9, abs_tol=0.0):
            return f"1e-{exp}"
    return None

def get_power_band_table(gamma: float = 100.0, tol: float = 1e-15) -> PowerBandTable:
    """Return a universal Zhao-Serkh power-band table for ``(gamma, tol)``."""
    tk, gi = _canonical_tol_key(tol), round(gamma)
    if (
        tk is not None and math.isclose(gamma, float(gi), rel_tol=1e-12, abs_tol=0.0)
        and (gi, tk) in _STANDARD_ZHAO_SERKH_TABLES
    ):
        pw, ww, cn = _STANDARD_ZHAO_SERKH_TABLES[(gi, tk)]
        return PowerBandTable(float(gi), float(tol), pw, ww, cn)
    return generate_power_band_table(gamma=gamma, tol=tol)

def select_dirichlet_constant_node(
    nodes: Sequence[float] | np.ndarray, powers: Sequence[float] | np.ndarray, *,
    prec: int = 65,
) -> float:
    """Select the extra interpolation node for the Dirichlet constant mode."""
    xs = sorted(float(x) for x in nodes)
    cands = [
        float(c) for c in np.geomspace(max(1e-26, xs[0] ** 1.6), 0.9, 36)
        if min(abs(math.log(float(c) / v)) for v in xs) >= 0.05
    ]
    if not cands:
        raise RuntimeError("No valid Dirichlet constant-node candidates.")
    i0, i1 = _dd._invert_collocation_decimal(
        xs, powers, include_constant=False, weight_exponent=0.0,
        power_shift=0.0, prec=prec,
    )
    kw = {"include_constant": False, "power_shift": 0.0}
    g0 = np.geomspace(1e-28, 1.0, 60)
    et = _dd._dd_matmul(*_dd._eval_basis_dd(g0, powers, **kw), i0, i1)[0]
    ec = _dd._dd_matmul(
        *_dd._eval_basis_dd(np.asarray(cands, float), powers, **kw), i0, i1,
    )[0]
    rt, rc = 1.0 - np.sum(et, axis=1), 1.0 - np.sum(ec, axis=1)
    best_n, best_c = math.inf, cands[0]
    for idx, cand in enumerate(cands):
        if abs(den := float(rc[idx])) < 1e-30:
            continue
        pc = rt / den
        aug = np.column_stack([pc, et - pc[:, None] * ec[idx : idx + 1]])
        if (nv := float(np.linalg.norm(aug, 2))) < best_n:
            best_n, best_c = nv, cand
    return best_c

def _panel_quad_from_edges(edges, gx, gw):
    xs = [0.5 * (a + b) + 0.5 * (b - a) * gx for a, b in pairwise(edges)]
    ws = [0.5 * (b - a) * gw for a, b in pairwise(edges)]
    return np.concatenate(xs), np.concatenate(ws)

@dataclass(frozen=True)
class PowerBandCornerBasis:
    """Universal 1D fixed-band-of-powers density basis on ``(0, 1]``."""

    band: tuple[float, float]
    tol: float
    kind: str
    include_constant: bool
    weight_exponent: float
    power_shift: float
    powers: np.ndarray
    nodes: np.ndarray
    constant_node: float | None
    fine_edges: np.ndarray
    fine_nodes: np.ndarray
    fine_weights: np.ndarray
    fine_interp: np.ndarray
    far_nodes: np.ndarray
    far_matrix: np.ndarray
    n_coarse: int
    n_fine_per_panel: int
    n_fine_levels: int
    lebesgue_norm: float
    inv_collocation_hi: np.ndarray
    inv_collocation_lo: np.ndarray

    @property
    def num_nodes(self) -> int:
        """Number of collocation unknowns per side of a corner."""
        return len(self.nodes)

    def interpolation_matrix(self, t: np.ndarray) -> np.ndarray:
        """Evaluate the interpolation matrix ``E(t)`` at arbitrary ``t``."""
        ta = np.asarray(t, float)
        if np.any(ta <= 0.0):
            raise ValueError("Evaluation points t must be strictly positive.")
        f0, f1 = _dd._eval_basis_dd(
            ta, self.powers, include_constant=self.include_constant,
            power_shift=self.power_shift,
        )
        return _dd._dd_matmul(
            f0, f1, self.inv_collocation_hi, self.inv_collocation_lo,
        )[0]

    def expand_density(
        self, node_values: np.ndarray, t: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the unweighted density ``rho(t)`` from nodal unknowns."""
        v = np.asarray(node_values, float)
        m = self.fine_interp if t is None else self.interpolation_matrix(t)
        return m @ v

    def coarse_prolongation_and_moments(
        self, n_coarse: int | None = None, *, single_panel: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 1-side prolongation ``P``, moment matrix ``M``, and weights."""
        nc = self.n_coarse if n_coarse is None else int(n_coarse)
        _, gw, _ = _dd._gauss_legendre_rule(nc)
        sc = self.nodes**self.weight_exponent
        if single_panel:
            m0 = np.ones(self.num_nodes, bool)
            mf0 = np.ones(len(self.fine_nodes), bool)
            specs, wc, npan = ((m0, mf0, 2.0, 1.0),), 0.5 * gw, 1
        else:
            specs = (
                (self.nodes <= 0.5, self.fine_nodes <= 0.5, 4.0, 1.0),
                (self.nodes > 0.5, self.fine_nodes > 0.5, 4.0, 3.0),
            )
            wc, npan = np.concatenate([0.25 * gw, 0.25 * gw]), 2
        p_s = np.zeros((self.num_nodes, npan * nc), float)
        m_s = np.zeros((npan * nc, self.num_nodes), float)
        for idx, (mn, mf, mul, sh) in enumerate(specs):
            sl = slice(idx * nc, (idx + 1) * nc)
            if np.any(mn):
                p_s[mn, sl] = sc[mn, None] * _dd._legendre_interp_matrix(
                    nc, mul * self.nodes[mn] - sh,
                )
            lf = _dd._legendre_interp_matrix(nc, mul * self.fine_nodes[mf] - sh)
            m_s[sl, :] = lf.T @ (self.fine_weights[mf, None] * self.fine_interp[mf])
        return p_s, m_s, wc

@lru_cache(maxsize=64)
def build_power_band_basis(
    band: tuple[float, float] = (0.5, 50.0), tol: float = 1e-15, *,
    kind: str = "dirichlet", n_coarse: int = 16,
    include_constant: bool | None = None, weight_exponent: float | None = None,
    n_fine_per_panel: int = 20, n_fine_levels: int = 95,
    far_levels: int = 3, decimal_prec: int = 65,
) -> PowerBandCornerBasis:
    """Build and cache a universal 1D power-band corner basis on ``(0, 1]``."""
    b0, b1, kn = float(band[0]), float(band[1]), kind.lower()
    if not (0.0 < b0 < b1):
        raise ValueError(f"Invalid power band {band!r}")
    if kn not in ("dirichlet", "neumann"):
        raise ValueError(f"kind must be 'dirichlet' or 'neumann', got {kind!r}")
    cf = (kn == "dirichlet") if include_constant is None else bool(include_constant)
    wq = (
        (0.0 if kn == "dirichlet" else 1.0 - b0)
        if weight_exponent is None else float(weight_exponent)
    )
    ps, tbl = (0.0 if kn == "dirichlet" else 1.0), get_power_band_table(b1 / b0, tol)
    powers = np.array([b0 * p for p in tbl.powers], float)
    bn = sorted(math.exp(-w / b0) for w in tbl.weights_w)
    cn = (
        None if not cf else (
            float(tbl.dirichlet_constant_node)
            if tbl.dirichlet_constant_node is not None
            and math.isclose(b0, 0.5, rel_tol=1e-12, abs_tol=0.0)
            else select_dirichlet_constant_node(bn, powers, prec=decimal_prec)
        )
    )
    nodes = np.array(sorted([*bn, cn]) if cn is not None else bn, float)
    i0, i1 = _dd._invert_collocation_decimal(
        nodes, powers, include_constant=cf, weight_exponent=wq,
        power_shift=ps, prec=decimal_prec,
    )
    fx, fw, _ = _dd._gauss_legendre_rule(n_fine_per_panel)
    fe = np.concatenate(
        [[0.0], 2.0 ** -np.arange(n_fine_levels, -1, -1, dtype=float)],
    )
    fn, fwts = _panel_quad_from_edges(fe, fx, fw)
    ff0, ff1 = _dd._eval_dyadic_fine_basis_dd(
        powers, include_constant=cf, power_shift=ps,
        n_fine_per_panel=n_fine_per_panel, n_fine_levels=n_fine_levels,
    )
    fi = _dd._dd_matmul(ff0, ff1, i0, i1)[0]
    gx, gw, _ = _dd._gauss_legendre_rule(n_coarse)
    far_e = [2.0 ** (-j) for j in range(far_levels, -1, -1)]
    to, wo = _panel_quad_from_edges(far_e, gx, gw)
    far_n = np.concatenate([to, far_e[0] * 0.5 * (gx + 1.0)])
    bo0, bo1 = _dd._eval_basis_dd(to, powers, include_constant=cf, power_shift=ps)
    eo = _dd._dd_matmul(bo0, bo1, i0, i1)[0]
    im = fn < far_e[0]
    li = _dd._legendre_interp_matrix(n_coarse, 2.0 * fn[im] / far_e[0] - 1.0)
    far_m = np.vstack([wo[:, None] * eo, li.T @ (fwts[im, None] * fi[im])])
    leb = float(np.max(np.sum(np.abs((fn**wq)[:, None] * fi), axis=1)))
    return PowerBandCornerBasis(
        (b0, b1), float(tol), kn, cf, wq, ps, powers, nodes, cn, fe, fn, fwts, fi,
        far_n, far_m, int(n_coarse), int(n_fine_per_panel), int(n_fine_levels),
        leb, i0, i1,
    )
