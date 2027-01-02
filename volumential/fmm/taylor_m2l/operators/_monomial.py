# SPDX-License-Identifier: MIT
"""Symbolic degree-block monomial plane-wave exponential M2L operators."""

from __future__ import annotations

import math
from dataclasses import make_dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.fmm.taylor_m2l import basis as _tb
from volumential.fmm.taylor_m2l.operators import _quadrature as _tq


_MON_CACHE: dict[tuple[Any, ...], Any] = {}

@lru_cache(maxsize=64)
def _monomial_trig_fourier_coeffs(alpha: int, beta: int) -> dict[int, float]:
    d, poly = alpha + beta, {0: 1.0 + 0.0j}
    for cnt, cp, cn in ((alpha, 0.5, 0.5), (beta, -0.5j, 0.5j)):
        for _ in range(cnt):
            nxt: dict[int, complex] = {}
            for m, v in poly.items():
                nxt[m + 1] = nxt.get(m + 1, 0.0j) + cp * v
                nxt[m - 1] = nxt.get(m - 1, 0.0j) + cn * v
            poly = nxt
    pf, out = ((-1j) ** d) * (-1j if (d & 1) else 1.0), {}
    for m in range(d + 1):
        cp_, cn_ = poly.get(m, 0.0j) * pf, poly.get(-m, 0.0j) * pf
        if m == 0:
            if abs(val := float(cp_.real)) > 1e-15:
                out[0] = val
        else:
            if abs(am := float((cp_ + cn_).real)) > 1e-15:
                out[2 * m - 1] = am
            if abs(bm := float((1j * (cp_ - cn_)).real)) > 1e-15:
                out[2 * m] = bm
    return out

_SWAP_ATTRS = (
    "swap_z2y_val", "swap_z2y_col", "swap_z2x_val", "swap_z2x_col",
    "swap_y2z_t_val", "swap_y2z_t_col", "swap_x2z_t_val", "swap_x2z_t_col",
)
class MonomialExpOperators(make_dataclass("_MonExpBase", [
    ("basis", Any), ("rule", Any),
    ("n_gamma", int), ("n_ch", int), ("n_m", int), ("n_rad_slots", int),
    *((n, np.ndarray) for n in (
        "c2f_val", "c2f_col", "f2c_val", "f2c_col", "lam_rho", "s_rho",
        "rad_weights", "ch_m", "ch_is_imag",
    )),
    ("az_step_by_axis", tuple[tuple[np.ndarray, ...], ...]),
    *((n, np.ndarray) for n in _SWAP_ATTRS),
    ("global_scale", float), ("monopole_b_norm", float),
    ("monopole_const", float, 0.0), ("dim", int, 3),
    ("helmholtz_prop_rule", Any, None),
], frozen=True)):
    """Compact register-resident ``monomial_exp`` operator tables for one level."""

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all operator tables stored in FP64."""
        ns = (
            "c2f_val", "c2f_col", "f2c_val", "f2c_col", "lam_rho", "s_rho",
            "rad_weights", "ch_m", "ch_is_imag", *_SWAP_ATTRS,
        )
        tot = self.rule.axis_table_bytes + sum(getattr(self, n).nbytes for n in ns)
        if self.helmholtz_prop_rule is not None:
            tot += int(self.helmholtz_prop_rule.table_bytes_f64)
        return int(tot)

def build_monomial_exp_operators(
    order: int, *, kind: str = "laplace", tol: float = 1e-9,
    box_extent: float = 1.0, kappa: float = 0.0, dim: int = 3,
) -> MonomialExpOperators:
    """Return cached :class:`MonomialExpOperators`."""
    from volumential.fmm.taylor_m2l.operators._svd import _pack_axis_swaps_for_dim

    d, p = _tb._check_taylor_dim(dim), int(order)
    tk, bek = float(f"{float(tol):.6g}"), float(f"{float(box_extent):.12g}")
    pk = (
        float(kappa) if kind == "helmholtz"
        else _tb._quantize(kappa, eps=1e-14, sig=10)
    )
    if (hit := _MON_CACHE.get(key := (p, kind, tk, bek, pk, d))) is not None:
        return hit
    po = 4 if kind in ("biharmonic", "biharmonic_smooth", "laplace_2ch") else 2
    kb = pk * bek if kind in ("yukawa", "helmholtz") else 0.0
    sig = (
        kb * kb if kind == "yukawa" else (-(kb * kb) if kind == "helmholtz" else 0.0)
    )
    bas = _tb.build_taylor_basis(p, pde_order=po, sigma_b=sig, dim=d)
    rule = _tq.build_taylor_quadrature(tk, kind=kind, kappa_b=kb, dim=d)
    prop: Any | None = None
    if kind == "helmholtz":
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            build_helmholtz_prop_quadrature,
        )

        prop = build_helmholtz_prop_quadrature(tk, kb, dim=d)
    nch, nm, nrad = (
        (2 * p + 1, p + 1, p // 2 + 1) if d == 3
        else (6, 3, p // 2 + 1 if d == 2 else 1)
    )
    c2f = np.zeros((po * nrad * 2 * nm, bas.n_modes))
    if d == 3:
        for mu, (a, b, g) in enumerate(bas.comp_ids):
            bn = float(bas.b_norms[mu])
            for ch, val in _monomial_trig_fourier_coeffs(a, b).items():
                m, cs = (0, 0) if ch == 0 else (
                    ((ch + 1) // 2, 0) if (ch & 1) else (ch // 2, 1)
                )
                rr = nrad - 1 - ((a + b - m) // 2)
                c2f[(((g * nrad + rr) * 2) + cs) * nm + m, mu] += bn * val
        chm = np.asarray([(c + 1) // 2 for c in range(nch)], np.int32)
    else:
        for mu, ci in enumerate(bas.comp_ids):
            if d == 2:
                a, g = ci
                r, m = a // 2, a & 1
                v = (1.0 if (r & 1) == 0 else -1.0) * (-1.0 if m == 1 else 1.0)
                c2f[(((g * nrad + (nrad - 1 - r)) * 2) * nm) + m, mu] = (
                    float(bas.b_norms[mu]) * v
                )
            else:
                c2f[(ci[0] * nrad * 2) * nm, mu] = float(bas.b_norms[mu])
        chm = np.asarray([0, 1, 2, 0, 1, 2], np.int32)
    chim = (chm & 1).astype(np.int32)
    lr = np.ascontiguousarray(bas.rho * rule.lam, float)
    sr = np.ascontiguousarray(bas.rho * rule.s_decay, float)
    sdg = np.array([
        g + m + 2 * (nrad - 1 - rr) for g in range(po) for rr in range(nrad)
        for _ in range(2) for m in range(nm)
    ], np.int32)
    act = np.flatnonzero((np.linalg.norm(c2f, axis=1) > 0.0) & (sdg > 0))
    rexp = 0
    if act.size > 0 and p >= 6 and kind != "helmholtz":
        bp = np.empty((rule.n_lam, act.size))
        for ia, sl in enumerate(act):
            mi, rem = int(sl) % nm, int(sl) // (2 * nm)
            rr, gi = rem % nrad, rem // nrad
            bp[:, ia] = (lr ** (mi + 2 * (nrad - 1 - rr))) * (sr**gi)
        _, _, deq = _tb.equilibrate_operator_pair_verified(
            bp, c2f[act], radix2=True, name="monomial_exp_rad_c2f"
        )
        if np.any(vl := deq > 0.0):
            rexp = max(-8, min(8, int(np.rint(
                np.median(np.log2(deq[vl]) / sdg[act[vl]])
            ))))
    if rexp != 0:
        ar, mx = math.ldexp(1.0, rexp), int(sdg.max()) + 1
        ip = np.array([math.ldexp(1.0, -rexp * k) for k in range(mx)])
        c2f = c2f * ip[sdg][:, None]
        lr, sr = np.ascontiguousarray(lr * ar), np.ascontiguousarray(sr * ar)
    c2fv, c2fc = _tb.pack_sparse_block_verified(c2f, name="c2f")
    f2cv, f2cc = _tb.pack_sparse_block_verified(c2f.T, name="f2c")
    az, mf = [], chm.astype(float)
    for ax in range(d):
        ha, nl = rule.ring_counts_by_axis[ax], rule.n_lam
        if d < 3:
            c0, s0 = np.ones((nl, nch)), np.zeros((nl, nch))
            cd, sd = c0.copy(), s0.copy()
        else:
            dp = (math.pi / ha.astype(float))[:, None] * mf[None]
            c0, s0 = np.cos(0.5 * dp), np.sin(0.5 * dp)
            cd, sd = np.cos(dp), np.sin(dp)
        _tb._freeze(c0, s0, cd, sd)
        az.append((c0, s0, cd, sd))
    swm = _tb.build_taylor_axis_swaps(p, pde_order=po, sigma_b=sig, dim=d)
    sw = _pack_axis_swaps_for_dim(d, swm, swm, prefix="swap", transpose_tgt=True)
    gs, mc = _tq._exp_global_scale_and_const(d, kind, bek, pk, rule)
    _tb._freeze(c2fv, c2fc, f2cv, f2cc, lr, sr, chm, chim)
    res = MonomialExpOperators(
        bas, rule, po, nch, nm, nrad, c2fv, c2fc, f2cv, f2cc, lr, sr,
        rule.rad_weights, chm, chim, tuple(az), *sw, gs, float(bas.b_norms[0]),
        mc, dim=d, helmholtz_prop_rule=prop,
    )
    return _tb._cache_put(_MON_CACHE, key, res, maxsize=64)
