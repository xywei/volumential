# SPDX-License-Identifier: MIT
"""Cone geometry, canonical List-2 tables, and Taylor M2L quadrature rules."""

from __future__ import annotations

import itertools
import math
from dataclasses import make_dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l import basis as _tb
from volumential.fmm.taylor_m2l.operators._ggq_tables import (
    _PRECOMPUTED_LAPLACE_GGQ,
)


CONE_NAMES: tuple[str, ...] = ("+z", "-z", "+y", "-y", "+x", "-x")
CONE_AXIS: tuple[int, ...] = (0, 0, 1, 1, 2, 2)
CONE_SIGN: tuple[int, ...] = (1, -1, 1, -1, 1, -1)
_EULER_GAMMA: float = 0.5772156649015328606
_ORDER_TABLE = {
    2: 6, 3: 8, 4: 10, 5: 11, 6: 13, 7: 15, 8: 17, 9: 18, 10: 20, 11: 22, 12: 24,
}
_QUAD_CACHE: dict[tuple[Any, ...], Any] = {}

def cone_names_for_dim(dim: int) -> tuple[str, ...]:
    """Return canonical :math:`2d` half-space cone names for ``dim in (1,2,3)``."""
    return (("+x", "-x"), ("+y", "-y", "+x", "-x"), CONE_NAMES)[
        _tb._check_taylor_dim(dim) - 1
    ]

def _check_offset(offset: tuple[int, ...]) -> tuple[int, list[int]]:
    if (d := len(offset)) not in (1, 2, 3):
        raise ValueError(f"expected 1D/2D/3D offset, got length {d}")
    return d, [int(v) for v in offset]

def classify_list2_offset(*offset: int) -> int:
    """Classify canonical List-2 offset into a :math:`2d`-cone index."""
    d, vs = _check_offset(offset)
    if 2 <= max(abs(v) for v in vs) <= 3:
        for ax in range(d):
            if abs(v := vs[d - 1 - ax]) >= 2:
                return 2 * ax + (0 if v > 0 else 1)
    raise ValueError(f"{tuple(vs)} is not a valid {d}D List-2 offset")

def offset_to_local_frame(cone_id: int, *offset: int) -> tuple[int, ...]:
    """Map global offset into local cone coordinates with primary axis last."""
    d, vs = _check_offset(offset)
    if not (0 <= cone_id < 2 * d):
        raise ValueError(f"invalid {d}D cone_id={cone_id}")
    ax = cone_id // 2
    rot = vs[d - ax :] + vs[: d - ax]
    rot[-1] *= 1 if (cone_id & 1) == 0 else -1
    return tuple(rot)

@lru_cache(maxsize=4)
def canonical_list2_cone_tables(
    dim: int = 3,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Return ``(cone_local_offsets, cone_lut, cid_lut)`` for List-2 offsets."""
    d = _tb._check_taylor_dim(dim)
    clists: list[list[tuple[int, ...]]] = [[] for _ in range(2 * d)]
    clut, cidl = np.full(7**d, -1, np.int32), np.full(7**d, -1, np.int32)
    for rev in itertools.product(range(-3, 4), repeat=d):
        off = rev[::-1]
        if max(abs(v) for v in off) < 2:
            continue
        c = classify_list2_offset(*off)
        cid, key = len(clists[c]), 0
        clists[c].append(offset_to_local_frame(c, *off))
        for v in off:
            key = key * 7 + (v + 3)
        clut[key], cidl[key] = c, cid
    co = tuple(np.ascontiguousarray(lst, np.int32) for lst in clists)
    _tb._freeze(*co, clut, cidl)
    return co, clut, cidl

def _ndigits(tol: float) -> int:
    return max(2, math.ceil(-math.log10(max(float(tol), 1e-13))))

def select_taylor_m2l_order(
    tol: float, *, kind: str = "laplace", param_b: float = 0.0, dim: int = 3
) -> int:
    """Select PDE-compressed Cartesian Taylor expansion order for *tol*."""
    d, k = _tb._check_taylor_dim(dim), min(12, _ndigits(tol))
    if d == 1 and kind in ("laplace", "biharmonic"):
        return 4
    p = _ORDER_TABLE.get(k, max(6, math.ceil(2.0 * k)))
    if kind == "helmholtz" and param_b > 0.0:
        p += math.ceil(1.8 * float(param_b))
    elif kind == "yukawa" and param_b > 0.5:
        p += min(4, math.ceil(0.35 * float(param_b)))
    return min(p, 24)

class TaylorQuadratureRule(make_dataclass("_QRBase", [
    ("kind", str), ("tol", float), ("kappa_b", float),
    ("lam", np.ndarray), ("s_decay", np.ndarray), ("rad_weights", np.ndarray),
    ("bih_const_c", float),
    *((f"{n}_by_axis", tuple[np.ndarray, ...]) for n in (
        "ring_counts", "ring_of_mode", "ring_starts", "phi_mode", "cos_phi",
        "sin_phi", "d1_step", "cu_step", "su_step", "cv_step", "sv_step",
        "s_mode", "lam_mode", "k_u", "k_v", "weight_mode",
    )),
    ("mode_counts_by_axis", tuple[int, ...]), ("dim", int, 3),
], frozen=True)):
    """Directional exponential quadrature rule for 1D, 2D, or 3D kernels."""

    @property
    def n_lam(self) -> int:
        """Number of radial quadrature nodes."""
        return int(self.lam.size)
    @property
    def avg_mode_count(self) -> float:
        """Average directional mode count across the :math:`2d` cones."""
        return float(sum(mc := self.mode_counts_by_axis)) / max(len(mc), 1)
    @property
    def axis_table_bytes(self) -> int:
        """Total bytes of per-axis step/angle tables in this rule."""
        grps = (
            self.phi_mode_by_axis, self.d1_step_by_axis, self.cu_step_by_axis,
            self.su_step_by_axis, self.cv_step_by_axis, self.sv_step_by_axis,
        )
        return int(sum(g[ax].nbytes for ax in range(self.dim) for g in grps))

def _exp_global_scale_and_const(
    d: int, kind: str, be: float, prm: float, rule: Any
) -> tuple[float, float]:
    if d == 1:
        return 0.5 / float(prm), 0.0
    if d == 2:
        mc = rule.bih_const_c - math.log(float(be)) if kind == "laplace" else 0.0
        return 0.5 / math.pi, float(mc)
    if kind in ("laplace", "yukawa", "helmholtz"):
        return 0.25 / (math.pi * be), 0.0
    return -be / (8.0 * math.pi), float(rule.bih_const_c)

def _composite_gl(edges: list[float], n_per: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = leggauss(n_per)
    ps = list(pairwise(edges))
    return (
        np.concatenate([0.5 * (b - a) * t + 0.5 * (a + b) for a, b in ps]),
        np.concatenate([0.5 * (b - a) * w for a, b in ps]),
    )

def _panel_gl(
    init_e: list[float], step: float, l_max: float, n_per: int
) -> tuple[np.ndarray, np.ndarray]:
    es = list(init_e)
    while es[-1] < l_max:
        es.append(min(l_max, es[-1] + step))
    return _composite_gl([e for e in es if e < l_max] + [l_max], n_per)

def _radial_nodes_analytic(
    d: int, kind: str, tol: float, kb: float
) -> tuple[Any, ...]:
    nd, ltol = _ndigits(tol), -math.log(max(tol, 1e-13))
    if d == 2 and kind in ("laplace", "laplace_2ch"):
        lm = max(8.0, ltol + 3.5)
        lam, wr = _panel_gl([0.0, 0.5, 2.0, 5.5], 5.5, lm, max(5, min(16, nd + 3)))
        we = wr / lam
        return lam, lam.copy(), we, _EULER_GAMMA + math.log(lm) - float(np.sum(we))
    if d == 2 and kind == "yukawa":
        um = math.acosh(max((kb + max(3.0, ltol + 4.5)) / kb, 1.0 + 1e-15))
        es, u = [0.0], 0.0
        while u < um - 1e-12:
            es.append(u := min(um, u + 1.5, math.asinh(math.sinh(u) + 2.5 / kb)))
        ua, we = _composite_gl(es, max(6, min(18, nd + 4)))
        return kb * np.sinh(ua), kb * np.cosh(ua), we, 0.0
    if d == 3 and kind == "yukawa":
        lm = math.sqrt(max(max(kb + 2.0, ltol + 2.5) ** 2 - kb * kb, 1.0))
        es, cur, step = [0.0], 0.0, min(1.5, lm / 3.0)
        while cur < lm - 1e-12:
            cur, step = min(lm, cur + step), min(step * 1.6, 5.0)
            es.append(cur)
        lam, wr = _composite_gl(es, max(5, min(14, nd + 2)))
        sd = np.sqrt(lam * lam + kb * kb)
        return lam, sd, wr * (lam / sd), 0.0
    lm = max(10.0, ltol + 4.0)
    lam, wr = _panel_gl([0.0, 1.5, 4.5, 10.0], 6.5, lm, max(6, min(16, nd + 4)))
    wl2 = wr / (lam * lam)
    return lam, lam.copy(), -wl2, (1.0 / lm) + float(np.sum(wl2))

def _h_axes_3d(lam: np.ndarray, tk: float) -> tuple[np.ndarray, ...]:
    m = 1.6 + 0.45 * _ndigits(tk)
    return tuple(
        np.maximum(2, np.ceil(0.69 * lam * math.sqrt(r2) + m).astype(np.int32))
        for r2 in (32.0, 20.0, 8.0)
    )

def build_taylor_quadrature(
    tol: float, *, kind: str = "laplace", kappa_b: float = 0.0, dim: int = 3
) -> TaylorQuadratureRule:
    """Return the cached :class:`TaylorQuadratureRule`."""
    d, tk = _tb._check_taylor_dim(dim), float(f"{float(tol):.6g}")
    kb = float(kappa_b) if kind == "helmholtz" else _tb._quantize(
        kappa_b, eps=1e-14, sig=10
    )
    if (hit := _QUAD_CACHE.get(key := (kind, tk, kb, d))) is not None:
        return hit
    bih_c = 0.0
    if d == 1:
        if kind != "yukawa":
            raise ValueError(f"1D exp quadrature supports yukawa only, got {kind!r}")
        lam, sd, wr = np.array([0.0]), np.array([kb]), np.array([1.0])
        h_axes: tuple[np.ndarray, ...] = (np.ones(1, np.int32),)
    elif kind == "helmholtz":
        from volumential.fmm.taylor_m2l import _helmholtz_exp as _he

        lam, sd, wr = _he.build_helmholtz_evanescent_radial_nodes(tk, kb, dim=d)
        h_axes = (
            ((oh := np.ones(int(lam.size), np.int32)), oh.copy())
            if d == 2 else _h_axes_3d(lam, tk)
        )
    elif d == 2:
        if kind not in ("laplace", "laplace_2ch", "yukawa"):
            raise ValueError(f"2D exp quadrature unsupported for {kind!r}")
        lam, sd, wr, bih_c = _radial_nodes_analytic(2, kind, tk, kb)
        oh = np.ones(int(lam.size), np.int32)
        h_axes = (oh, oh.copy())
    elif kind == "laplace":
        ki = max(2, min(12, math.ceil(-math.log10(max(tk, 1e-14)))))
        lt, wt, hz, hy, hx = _PRECOMPUTED_LAPLACE_GGQ[ki]
        lam, wr = np.asarray(lt, float), np.asarray(wt, float)
        sd, h_axes = lam.copy(), tuple(np.asarray(x, np.int32) for x in (hz, hy, hx))
    elif kind in ("yukawa", "biharmonic"):
        lam, sd, wr, bih_c = _radial_nodes_analytic(3, kind, tk, kb)
        h_axes = _h_axes_3d(lam, tk)
    elif kind == "biharmonic_smooth":
        from volumential.fmm.taylor_m2l import _lifting as _lf

        lam, sd, wr, h_axes = _lf.build_biharmonic_smooth_radial_nodes(tk)
    else:
        raise ValueError(f"exponential quadrature not supported for kind={kind!r}")
    nl, rows, mcnts = int(lam.size), [], []
    idx_l = np.arange(nl, dtype=np.int32)
    for ha in h_axes:
        st = np.zeros(nl + 1, np.int32)
        np.cumsum(ha, out=st[1:])
        mcnts.append(int(st[-1]))
        if d < 3:
            ro, pm = idx_l.copy(), np.zeros(nl)
            cp, sp_, sm, lm = np.ones(nl), np.zeros(nl), sd.copy(), lam.copy()
            ku, kv, wm = (lam.copy() if d == 2 else np.zeros(nl)), np.zeros(nl), wr
        else:
            ro = np.repeat(idx_l, ha)
            pm = np.concatenate([
                (np.arange(int(hk), dtype=float) + 0.5) * (math.pi / int(hk))
                for hk in ha
            ])
            cp, sp_, sm, lm = np.cos(pm), np.sin(pm), sd[ro], lam[ro]
            ku, kv, wm = lm * cp, lm * sp_, (wr / ha.astype(float))[ro]
        row = (
            ro, st, pm, cp, sp_, np.exp(-sm), np.cos(ku), np.sin(ku),
            np.cos(kv), np.sin(kv), sm, lm, ku, kv, wm.copy(),
        )
        _tb._freeze(*row)
        rows.append(row)
    _tb._freeze(*h_axes, lam, sd, wr)
    res = TaylorQuadratureRule(
        kind, tk, kb, lam, sd, wr, bih_c, tuple(h_axes),
        *(tuple(r[i] for r in rows) for i in range(15)), tuple(mcnts), dim=d,
    )
    return _tb._cache_put(_QUAD_CACHE, key, res, maxsize=64)
