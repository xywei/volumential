# SPDX-License-Identifier: MIT
"""Spherical Bessel and 1D-FFT-Bessel plane-wave exponential M2L operators."""

from __future__ import annotations

import math
from dataclasses import make_dataclass
from typing import Any

import numpy as np
from scipy.special import spherical_jn

from volumential.fmm.taylor_m2l import basis as _tb, operators as _op
from volumential.fmm.taylor_m2l.legendre_basis import (
    _ops_1d as _o1,
    _pde_basis as _pb,
    _transforms as _tr,
)


_BES_CACHE: dict[tuple[Any, ...], Any] = {}

class LegendreBesselExpOperators(make_dataclass("_BesselBase", [
    ("basis", Any), ("rule", Any), ("n_gamma", int), ("n_m", int),
    ("use_lz_decoupling", bool),
    *((n, Any) for n in (
        "w_ev0", "w_od0", "w_ev1", "w_od1", "idx_ev", "idx_od",
        "e2t_w0", "e2t_w1", "e2t_ch", "e2t_pz_sgn",
        "pre_val_by_axis", "pre_col_by_axis",
        "post_val_by_axis", "post_col_by_axis",
    )),
    ("global_scale", float), ("monopole_b_norm", float),
    ("monopole_const", float, 0.0), ("dim", int, 3),
], frozen=True)):
    """Compact Spherical Bessel / 1D-FFT-Bessel M2L operator tables."""

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all Bessel operator tables stored in FP64."""
        return int(self.rule.axis_table_bytes + sum(
            a.nbytes for a in (
                self.w_ev0, self.w_od0, self.idx_ev, self.idx_od, self.e2t_w0,
                self.e2t_ch, self.e2t_pz_sgn, self.w_ev1, self.w_od1, self.e2t_w1,
                *self.pre_val_by_axis, *self.pre_col_by_axis,
                *self.post_val_by_axis, *self.post_col_by_axis,
            ) if a is not None
        ))

def _pack_bessel_t2e_e2t_tables(
    r0: np.ndarray, r1: np.ndarray | None, mode_pz: np.ndarray,
    mode_channels: list[list[int]], n_ch_p: int, n_modes: int,
) -> tuple[Any, ...]:
    nl, is_b = int(r0.shape[0]), (r1 is not None)
    chs: tuple[list[list[int]], list[list[int]]] = (
        [[] for _ in range(n_ch_p)], [[] for _ in range(n_ch_p)]
    )
    for mu in range(n_modes):
        for c in mode_channels[mu]:
            chs[int(mode_pz[mu] != 0)][c].append(mu)

    def _fill(lists: list[list[int]], n_dst: int, by_c: bool) -> tuple[Any, ...]:
        nk = max(1, *(len(x) for x in lists))
        w0 = np.zeros((nk, nl, n_dst))
        w1 = np.zeros((nk, nl, n_dst)) if is_b else None
        idx = np.zeros((nk, n_dst), np.int32)
        for d_i, lst in enumerate(lists):
            for k, v in enumerate(lst):
                c_, m_ = (d_i, v) if by_c else (v, d_i)
                w0[k, :, d_i], idx[k, d_i] = r0[:, c_, m_], v
                if w1 is not None and r1 is not None:
                    w1[k, :, d_i] = r1[:, c_, m_]
        return w0, w1, idx

    we0, we1, ie = _fill(chs[0], n_ch_p, True)
    wo0, wo1, io = _fill(chs[1], n_ch_p, True)
    ew0, ew1, ech = _fill(mode_channels, n_modes, False)
    epz = np.where(mode_pz != 0, -1.0, 1.0)
    return tuple(
        np.ascontiguousarray(a) if a is not None else None
        for a in (we0, wo0, we1, wo1, ie, io, ew0, ew1, ech, epz)
    )

def _neg_i_sign(deg: np.ndarray) -> np.ndarray:
    return np.where(
        (deg & 1) == 0,
        np.where(((deg >> 1) & 1) == 0, 1.0, -1.0),
        np.where((((deg - 1) >> 1) & 1) == 0, -1.0, 1.0),
    )

def _bessel_2d_r0(
    p: int, bas_leg: Any, rule: Any, parities: np.ndarray,
    t_leg_to_target: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    nl, nm = rule.n_lam, int(parities.size)
    ids = np.asarray(bas_leg.full_ids, np.int32)
    nv = np.arange(p + 1, dtype=np.int32)
    s2, asg, evx = np.sqrt(2.0 * nv + 1.0), _neg_i_sign(nv), ((parities & 1) == 0)
    r0 = np.zeros((nl, 6, nm))
    for j in range(nl):
        ja = s2 * np.asarray(spherical_jn(nv, 0.5 * float(rule.lam[j])), float)
        ig = _o1.legendre_exp_moments_1d(p, float(rule.s_decay[j]))[0]
        pr = ((ja * asg)[ids[:, 0]] * ig[ids[:, 1]]) @ bas_leg.q_mat
        pr = t_leg_to_target @ pr if t_leg_to_target is not None else pr
        r0[j, 0, evx], r0[j, 1, ~evx] = pr[evx], pr[~evx]
    return (
        r0, ((parities >> 1) & 1).astype(np.int32),
        [[int((int(parities[mu]) & 1) != 0)] for mu in range(nm)],
    )

def _finalize_bessel_exp_ops(
    basis: Any, rule: Any, pde_ord: int, n_m: int, use_lz: bool,
    r0: np.ndarray, r1: np.ndarray | None, mode_pz: np.ndarray,
    mode_ch: list[list[int]], pre_m: list[np.ndarray | None],
    post_m: list[np.ndarray | None], *, kind: str, box_extent: float,
    param: float, dim: int, prefix: str, monopole_b_norm: float = 1.0,
) -> LegendreBesselExpOperators:
    pk = _pack_bessel_t2e_e2t_tables(
        r0, r1, mode_pz, mode_ch, 2 * n_m, basis.n_modes
    )
    _tb._freeze(*pk)
    pre_p, post_p = (
        [_tb._pack_opt_sparse(m, f"{prefix}_{tg}_ax{i}") for i, m in enumerate(ms)]
        for tg, ms in (("pre", pre_m), ("post", post_m))
    )
    gs, mc = _op._exp_global_scale_and_const(dim, kind, box_extent, param, rule)
    return LegendreBesselExpOperators(
        basis, rule, pde_ord, n_m, use_lz, *pk,
        tuple(x[0] for x in pre_p), tuple(x[1] for x in pre_p),
        tuple(x[0] for x in post_p), tuple(x[1] for x in post_p),
        gs, monopole_b_norm, mc, dim=dim,
    )

def build_legendre_bessel_exp_operators(
    order: int, *, kind: str = "laplace", tol: float = 1e-9,
    box_extent: float = 1.0, kappa: float = 0.0, dim: int = 3,
) -> LegendreBesselExpOperators:
    """Return cached :class:`LegendreBesselExpOperators`."""
    d, p = _tb._check_taylor_dim(dim), int(order)
    tk, bek = float(f"{float(tol):.6g}"), float(f"{float(box_extent):.12g}")
    pk = _tb._quantize(kappa, eps=1e-14, sig=10)
    key = (p, kind, tk, bek, pk, d)
    if (hit := _BES_CACHE.get(key)) is not None:
        return hit
    is_b, po = (kind == "biharmonic"), (4 if kind == "biharmonic" else 2)
    kb = pk * bek if kind == "yukawa" else 0.0
    sig = kb * kb if kind == "yukawa" else 0.0
    bas = _pb.build_legendre_basis(p, pde_order=po, sigma_b=sig, dim=d)
    rule = _op.build_taylor_quadrature(tk, kind=kind, kappa_b=kb, dim=d)
    nl, nm = rule.n_lam, bas.n_modes
    use_lz, r1, lza = (d == 3 and kind in ("laplace", "biharmonic")), None, None
    if d == 1:
        n_m, r0 = 3, np.zeros((nl, 6, nm))
        for j in range(nl):
            e0 = _o1.legendre_exp_moments_1d(p, float(rule.s_decay[j]))[0]
            r0[j, 0] = e0 @ bas.q_mat
        mpz, mch = (bas.parities & 1).astype(np.int32), [[0] for _ in range(nm)]
    elif d == 2:
        n_m = 3
        r0, mpz, mch = _bessel_2d_r0(p, bas, rule, bas.parities)
    else:
        if use_lz:
            lz = _tr.build_legendre_lz_decoupling(p, pde_order=po)
            pb_, lza, n_m, mpz = lz.psi_mat, lz.a_mat, p + 1, lz.mode_pz
            mch = [[int(lz.mode_cs[u]) * n_m + int(lz.mode_m[u])] for u in range(nm)]
            ch_a = np.asarray([c[0] for c in mch], np.int32)
            cs_a, mi_a, mu_a = lz.mode_cs, lz.mode_m, np.arange(nm, dtype=np.int32)
        else:
            lm_m = math.ceil(1.2 * float(np.max(rule.lam)) + 10)
            pb_, n_m = bas.q_mat, max(p, lm_m) + 1
            mpz = ((bas.parities >> 2) & 1).astype(np.int32)
            sec = {
                (0, 0): list(range(0, n_m, 2)),
                (1, 1): [n_m + m for m in range(2, n_m, 2)],
                (1, 0): list(range(1, n_m, 2)),
                (0, 1): [n_m + m for m in range(1, n_m, 2)],
            }
            mch = [
                sec[(int(bas.parities[u]) & 1, (int(bas.parities[u]) >> 1) & 1)]
                for u in range(nm)
            ]
        nphi = 1 << (2 * n_m + 31).bit_length()
        phi = np.arange(nphi, dtype=float) * (2.0 * math.pi / nphi)
        cp, sp_ = np.cos(phi), np.sin(phi)
        ids = np.asarray(bas.full_ids, np.int32)
        nv = np.arange(p + 1, dtype=np.int32)
        s2 = np.sqrt(2.0 * nv + 1.0)
        abp = _tb._canonical_full_multi_indices(p, dim=2)
        abi, aba = {ab: i for i, ab in enumerate(abp)}, np.asarray(abp, np.int32)
        fab = np.asarray([abi[(int(a), int(b))] for a, b, _ in ids], np.int32)
        fg, abs_ = ids[:, 2], _neg_i_sign(aba[:, 0] + aba[:, 1])
        r0 = np.zeros((nl, 2 * n_m, nm))
        r1 = np.zeros((nl, 2 * n_m, nm)) if is_b else None
        for j in range(nl):
            hl = 0.5 * float(rule.lam[j])
            e0z, e1z = _o1.legendre_exp_moments_1d(
                p, float(rule.s_decay[j]), with_weighted=is_b
            )
            ja, jb = (
                np.asarray(spherical_jn(nv[None], hl * v[:, None]), float) * s2
                for v in (cp, sp_)
            )
            bp = ja[:, aba[:, 0]] * jb[:, aba[:, 1]] * abs_[None]
            for zm, or_ in ((e0z, r0[j]), (e1z, r1[j] if r1 is not None else None)):
                if zm is None or or_ is None:
                    continue
                gab = np.zeros((len(abp), nm))
                np.add.at(gab, fab, pb_ * zm[fg, None])
                fc = np.fft.rfft(bp @ gab, axis=0) / float(nphi)
                if use_lz:
                    v = fc[mi_a, mu_a]
                    or_[ch_a, mu_a] = np.where(
                        mi_a == 0, v.real,
                        np.where(cs_a == 0, 2.0 * v.real, -2.0 * v.imag),
                    )
                else:
                    or_[0], or_[1:n_m] = fc[0].real, 2.0 * fc[1:n_m].real
                    or_[n_m + 1 : 2 * n_m] = -2.0 * fc[1:n_m].imag
    sw = _tr.build_legendre_axis_swaps(p, pde_order=po, sigma_b=sig, dim=d)
    if d < 3:
        pre_m: list[np.ndarray | None] = [None] if d == 1 else [None, sw[0]]
        post_m: list[np.ndarray | None] = [None] if d == 1 else [None, sw[0].T]
    else:
        w0, w1 = sw[0], sw[1]
        pre_m, post_m = (
            ([lza.T, lza.T @ w0, lza.T @ w1], [lza, w0.T @ lza, w1.T @ lza])
            if (use_lz and lza is not None) else ([None, w0, w1], [None, w0.T, w1.T])
        )
    res = _finalize_bessel_exp_ops(
        bas, rule, po, n_m, use_lz, r0, r1, mpz, mch, pre_m, post_m,
        kind=kind, box_extent=bek, param=pk, dim=d, prefix="legendre",
    )
    return _tb._cache_put(_BES_CACHE, key, res, maxsize=64)
