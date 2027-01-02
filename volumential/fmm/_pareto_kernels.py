# SPDX-License-Identifier: MIT
"""Natural-boundary Loopty kernels for :mod:`volumential.fmm.fast_volume_pareto`."""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Schedule,
    StageBundle,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import abs as l_abs, exp, fmax, fmin, sqrt, where


(
    _m_p, _n_p, _k_p, _q_p, _q2_p, _qo_p, _par_p, _n_sh_p, _n_al_p, _n_gl_p,
    _n_s0_p, _n_s1_p, _n_m_p, _rank_p, _n_grp_p, _n_lv_p, _n_bx_p, _n_tgt_p,
    _n_src_p, _n_q3_p, _ord_p, _ord1_p, _n_in_p, _n_out_p, _n_oth_p, _n_pre_p,
    _n_ax_p, _n_post_p, _n_ph_p, _n_hf_p, _n_hz_p, _n_lam_p, _n_ch_p, _n_exp_p,
    _n_phi_p, _n_shift_p,
) = dims(
    "m_p n_p k_p q_p q2_p qo_p par_p n_sh_p n_al_p n_gl_p n_s0_p n_s1_p n_m_p "
    "rank_p n_grp_p n_lv_p n_bx_p n_tgt_p n_src_p n_q3_p ord_p ord1_p n_in_p "
    "n_out_p n_oth_p n_pre_p n_ax_p n_post_p n_ph_p n_hf_p n_hz_p n_lam_p "
    "n_ch_p n_exp_p n_phi_p n_shift_p"
)
_grp_pairs_p, _ring_modes_p = Ragged("grp_pairs_p"), Ragged("ring_modes_p")
_e2e_pairs_p, _tz_rows_p = Ragged("e2e_pairs_p"), Ragged("tz_rows_p")
_c_rows_p, _T = Ragged("c_rows_p"), DType("T_p")
_INV_4PI = 0.079577471545947667884441881686257181
_SQRT2 = 1.414213562373095048801688724209698079

_DM, _DN, _DK, _DQ, _DQ2 = Fin[_m_p], Fin[_n_p], Fin[_k_p], Fin[_q_p], Fin[_q2_p]
_DQO, _DQE, _DQF = Fin[_qo_p], Fin[_qo_p + _par_p], Fin[2 * _qo_p + _par_p]
_DSH, _DAL, _DGL = Fin[_n_sh_p], Fin[_n_al_p], Fin[_n_gl_p]
_DS0, _DS1, _DNM, _DRK = Fin[_n_s0_p], Fin[_n_s1_p], Fin[_n_m_p], Fin[_rank_p]
_DGR, _DLV, _DBX = Fin[_n_grp_p], Fin[_n_lv_p], Fin[_n_bx_p]
_DTG, _DSR, _DQ3 = Fin[_n_tgt_p], Fin[_n_src_p], Fin[_n_q3_p]
_DOD, _DO1, _DIN, _DOU = Fin[_ord_p], Fin[_ord1_p], Fin[_n_in_p], Fin[_n_out_p]
_DOT, _DPR, _DAX, _DPO = Fin[_n_oth_p], Fin[_n_pre_p], Fin[_n_ax_p], Fin[_n_post_p]
_DPH, _DP2, _DHZ = Fin[_n_ph_p], Fin[2 * _n_ph_p], Fin[_n_hz_p]
_DH1, _DH2 = Fin[_n_hf_p + 1], Fin[2 * _n_hf_p + 1]
_DLM, _DCH, _DEX = Fin[_n_lam_p], Fin[_n_ch_p], Fin[_n_exp_p]
_DPI, _DSF = Fin[_n_phi_p], Fin[_n_shift_p]


@kernel
def pareto_batched_matmul_kernel(
    a_mat: Arr[_DM, _DK, _T], b_mat: Arr[_DK, _DN, _T],
    c_mat: Arr[_DM, _DN, _T], *, accumulate: Const[bool] = False,
):
    """Compute row-major ``C = A @ B`` (or ``C += A @ B``)."""
    for i in c_mat.dom:
        if not accumulate:
            for j in c_mat.dom[0]:
                c_mat[i, j] = 0.0
        for k in b_mat.dom:
            aik = let(a_mat[i, k])
            for j in b_mat.dom[0]:
                c_mat[i, j] += aik * b_mat[k, j]


@kernel
def pareto_build_1d_gauss_mats_kernel(
    alphas: Arr[_DAL, _T], shifts: Arr[_DSF, _T], scale_t: _T, scale_s: _T,
    xi: Arr[_DQ, _T], bw: Arr[_DQ, _T], gx: Arr[_DGL, _T], gw: Arr[_DGL, _T],
    out_mats: Arr[_DSF, _DAL, _DQ, _DQ, _T],
):
    """Build 1D localized Gaussian quadrature tables ``(S, A, q, q)``."""
    for is_i in shifts.dom:
        for m in alphas.dom:
            alpha, sh = let(alphas[m]), let(shifts[is_i])
            ea = let(alpha * scale_s * scale_s)
            pa, nar = let(ea > 1.0e-12), let(ea > 1.5)
            sig = let(where(pa, 1.0 / sqrt(where(pa, ea, 1.0)), 1.0e6))
            rc = let(6.5 * sig)
            lv, hf = scratch((xi.dom,), dtype=_T), scratch((xi.dom,), dtype=_T)
            cuts = scratch((Fin[5],), dtype=_T)
            sw, ah = scratch((1,), dtype=_T), scratch((1,), dtype=_T)
            for i in xi.dom:
                for j in xi.dom:
                    out_mats[is_i, m, i, j] = 0.0
                cy = let((sh + scale_t * xi[i]) / scale_s)
                lo = let(fmax(-0.5, cy - rc))
                hi = let(fmax(lo, fmin(0.5, cy + rc)))
                cuts[0], cuts[4] = lo, hi
                for ic, off in ((1, -2.0), (2, 0.0), (3, 2.0)):
                    cuts[ic] = where(nar, fmax(lo, fmin(hi, cy + off * sig)), hi)
                for ip in Fin.loop(4):
                    ae, be = let(cuts[ip]), let(cuts[ip + 1])
                    mid, hlf = let(0.5 * (ae + be)), let(0.5 * (be - ae))
                    for ig in gx.dom:
                        y = let(mid + hlf * gx[ig])
                        df = let((sh + scale_t * xi[i]) - scale_s * y)
                        arg = let(alpha * df * df)
                        wr = hlf * gw[ig] * scale_s * exp(-fmin(arg, 700.0))
                        w = let(where((hlf > 0.0) & (arg <= 680.0), wr, 0.0))
                        wu = let(where(l_abs(w) >= 1.0e-300, w, 0.0))
                        sw[0], ah[0] = 0.0, 0.0
                        for j in xi.dom:
                            dy = let(y - xi[j])
                            ish = let(l_abs(dy) < 1.0e-14)
                            hv = let(where(ish, 1.0, 0.0))
                            tv = let(where(ish, 0.0, bw[j] / where(ish, 1.0, dy)))
                            hf[j], ah[0] = hv, ah[0] + hv
                            lv[j], sw[0] = tv, sw[0] + tv
                        hh = let(ah[0] > 0.5)
                        invs = let(1.0 / where(hh, 1.0, sw[0]))
                        for j in xi.dom:
                            out_mats[is_i, m, i, j] += wu * where(
                                hh, hf[j], lv[j] * invs
                            )
                for j in xi.dom:
                    v = let(out_mats[is_i, m, i, j])
                    out_mats[is_i, m, i, j] = where(l_abs(v) < 1.0e-300, 0.0, v)


def _alloc_pbufs(
    src: Any, eb: Any, ob: Any, lr_v: Any | None = None
) -> tuple[Any, ...]:
    """Allocate shared parity-folded SOG scratch buffers."""
    qd, q2, ed, od = src.dom[0], src.dom[0, 0], eb.dom, ob.dom
    b = (
        scratch((ed, q2), dtype=_T),
        scratch((od, q2), dtype=_T),
        scratch((q2,), dtype=_T), scratch((q2,), dtype=_T),
        scratch((qd, q2), dtype=_T),
    )
    return (*b, scratch((lr_v.dom, q2), dtype=_T)) if lr_v is not None else b


def _emit_parity_flat(
    src: Any, eb: Any, ob: Any, bufs: tuple[Any, ...], *,
    src_box: Any, sc: Any | None = None,
) -> None:
    """Emit unified even/odd (``par_p in {0, 1}``) parity-folded matmul."""
    ve, vo, ye, yo, yb = bufs[:5]
    ed, od, q2, qf = eb.dom, ob.dom, src.dom[0, 0], 2 * _qo_p + _par_p
    for j in od:
        for p in q2:
            a, bv = let(src[src_box, j, p]), let(src[src_box, qf - 1 - j, p])
            ve[j, p], vo[j, p] = a + bv, a - bv
    for r in Fin[_par_p]:
        for p in q2:
            ve[_qo_p + r, p] = src[src_box, _qo_p + r, p]
    for i in od:
        for p in q2:
            ye[p], yo[p] = 0.0, 0.0
        for j in ed:
            ej = let(eb[i, j])
            for p in q2:
                ye[p] += ej * ve[j, p]
        for j in od:
            oj = let(ob[i, j])
            for p in q2:
                yo[p] += oj * vo[j, p]
        for p in q2:
            vp, vm = let(ye[p] + yo[p]), let(ye[p] - yo[p])
            yb[i, p] = sc * vp if sc is not None else vp
            yb[qf - 1 - i, p] = sc * vm if sc is not None else vm
    for r in Fin[_par_p]:
        for p in q2:
            ye[p] = 0.0
        for j in ed:
            ejm = let(eb[_qo_p + r, j])
            for p in q2:
                ye[p] += ejm * ve[j, p]
        for p in q2:
            yb[_qo_p + r, p] = sc * ye[p] if sc is not None else ye[p]


def _emit_sog_coupled(
    src_all: Any, pi: Any, ps: Any, si: Any, ss_a: Any, ni_: Any, ns_: Any,
    eb: Any, ob: Any, dst: Any, *, box_parallel: bool,
    dense: tuple[Any, Any] | None = None,
    lowrank: tuple[Any, Any, Any, Any] | None = None,
) -> None:
    """Emit unified even/odd dense or low-rank 3-neighbor 1D SOG sweep."""
    qf, q2 = src_all.dom[0], src_all.dom[0, 0]
    lr_v = lowrank[1] if lowrank is not None else None
    if not box_parallel:
        bufs = _alloc_pbufs(src_all, eb, ob, lr_v)
    for b in pi.dom:
        if box_parallel:
            bufs = _alloc_pbufs(src_all, eb, ob, lr_v)
        ss, bs, yb = let(ss_a[b]), let(si[b]), bufs[4]
        if ss != 0.0:
            _emit_parity_flat(src_all, eb, ob, bufs, src_box=bs, sc=ss)
        else:
            for i in qf:
                for p in q2:
                    yb[i, p] = 0.0
        if dense is not None:
            for ni, ns, gm in ((pi, ps, dense[0]), (ni_, ns_, dense[1])):
                sc, nb = let(ns[b]), let(ni[b])
                if sc != 0.0:
                    for i in qf:
                        for j in qf:
                            gv = let(sc * gm[i, j])
                            for p in q2:
                                yb[i, p] += gv * src_all[nb, j, p]
        else:
            assert lowrank is not None
            lrt, rk = bufs[5], lowrank[1].dom
            for ni, ns, um, vm in (
                (pi, ps, lowrank[0], lowrank[1]), (ni_, ns_, lowrank[2], lowrank[3])
            ):
                sc, nb = let(ns[b]), let(ni[b])
                if sc != 0.0:
                    for r in rk:
                        for p in q2:
                            lrt[r, p] = 0.0
                        for j in qf:
                            vrj = let(vm[r, j])
                            for p in q2:
                                lrt[r, p] += vrj * src_all[nb, j, p]
                    for i in qf:
                        for r in rk:
                            uir = let(sc * um[i, r])
                            for p in q2:
                                yb[i, p] += uir * lrt[r, p]
        for p in q2:
            for i in qf:
                dst[b, p, i] = yb[i, p]


@kernel
def pareto_sog_parity_rot_kernel(
    src: Arr[_DS0, _DQF, _DQ2, _T], e_blk: Arr[_DQE, _DQE, _T],
    o_blk: Arr[_DQO, _DQO, _T], dst: Arr[_DS0, _DQ2, _DQF, _T],
    *, box_parallel: Const[bool] = True,
):
    """Unified even/odd parity-folded axis-0 matmul + cyclic rotation."""
    if not box_parallel:
        bufs = _alloc_pbufs(src, e_blk, o_blk)
    for b in src.dom:
        if box_parallel:
            bufs = _alloc_pbufs(src, e_blk, o_blk)
        _emit_parity_flat(src, e_blk, o_blk, bufs, src_box=b)
        for p in src.dom[0, 0]:
            for i in src.dom[0]:
                dst[b, p, i] = bufs[4][i, p]


@kernel
def pareto_sog_coupled_dense_kernel(
    src_all: Arr[_DS0, _DQF, _DQ2, _T], prev_idx: Arr[_DS1, _DS0],
    prev_sc: Arr[_DS1, _T], self_idx: Arr[_DS1, _DS0], self_sc: Arr[_DS1, _T],
    next_idx: Arr[_DS1, _DS0], next_sc: Arr[_DS1, _T],
    e_blk: Arr[_DQE, _DQE, _T], o_blk: Arr[_DQO, _DQO, _T],
    g_pos: Arr[_DQF, _DQF, _T], g_neg: Arr[_DQF, _DQF, _T],
    dst: Arr[_DS1, _DQ2, _DQF, _T], *, box_parallel: Const[bool] = True,
):
    """Unified even/odd dense 3-neighbor coupled 1D SOG sweep stage."""
    _emit_sog_coupled(
        src_all, prev_idx, prev_sc, self_idx, self_sc, next_idx, next_sc,
        e_blk, o_blk, dst, box_parallel=box_parallel, dense=(g_pos, g_neg),
    )


@kernel
def pareto_sog_coupled_lowrank_kernel(
    src_all: Arr[_DS0, _DQF, _DQ2, _T], prev_idx: Arr[_DS1, _DS0],
    prev_sc: Arr[_DS1, _T], self_idx: Arr[_DS1, _DS0], self_sc: Arr[_DS1, _T],
    next_idx: Arr[_DS1, _DS0], next_sc: Arr[_DS1, _T],
    e_blk: Arr[_DQE, _DQE, _T], o_blk: Arr[_DQO, _DQO, _T],
    u_pos: Arr[_DQF, _DRK, _T], v_pos: Arr[_DRK, _DQF, _T],
    u_neg: Arr[_DQF, _DRK, _T], v_neg: Arr[_DRK, _DQF, _T],
    dst: Arr[_DS1, _DQ2, _DQF, _T], *, box_parallel: Const[bool] = True,
):
    """Unified even/odd low-rank factored 3-neighbor 1D SOG sweep stage."""
    _emit_sog_coupled(
        src_all, prev_idx, prev_sc, self_idx, self_sc, next_idx, next_sc,
        e_blk, o_blk, dst, box_parallel=box_parallel,
        lowrank=(u_pos, v_pos, u_neg, v_neg),
    )


@kernel
def pareto_sog_accum_modes_kernel(
    out_m: Arr[_DNM, _DS0, _DQ3, _T], out_scale: _T, out_s0: Arr[_DS0, _DQ3, _T],
):
    """Reduce mode-parallel SOG outputs ``out_m[m, b, k]`` into ``out_s0``."""
    for b in out_s0.dom:
        for k in out_s0.dom[0]:
            out_s0[b, k] += out_scale * reduce_sum(out_m[m, b, k] for m in out_m.dom)


@kernel
def pareto_sog_cross_level_kernel(
    tgt_leaf_ids: Arr[_DGR, Distinct[_DLV]],
    pair_src_leaf: Arr[_DGR, _grp_pairs_p, _DLV],
    pair_sx: Arr[_DGR, _grp_pairs_p, _DSF], pair_sy: Arr[_DGR, _grp_pairs_p, _DSF],
    pair_sz: Arr[_DGR, _grp_pairs_p, _DSF], pair_scale: Arr[_DGR, _grp_pairs_p, _T],
    weights: Arr[_DNM, _T], mats_1d: Arr[_DSF, _DNM, _DQ, _DQ, _T],
    active_1d: Arr[_DSF, _DNM, np.uint8], f_leaves: Arr[_DLV, _DQ, _DQ, _DQ, _T],
    out_leaves: Arr[_DLV, _DQ, _DQ, _DQ, _T],
):
    """Cross-level ``Delta ell = +/-1`` 3D separable SOG sweep over CSR."""
    qd = Fin[_q_p]
    for g in tgt_leaf_ids.dom:
        tl = let(tgt_leaf_ids[g])
        t1, t2 = scratch((qd, qd, qd), dtype=_T), scratch((qd, qd, qd), dtype=_T)
        for ip in pair_src_leaf.dom[g]:
            sl, sc = let(pair_src_leaf[g, ip]), let(pair_scale[g, ip])
            sx, sy, sz = (
                let(pair_sx[g, ip]), let(pair_sy[g, ip]), let(pair_sz[g, ip])
            )
            for m in weights.dom:
                if let(active_1d[sx, m] * active_1d[sy, m] * active_1d[sz, m]) != 0:
                    wt = let(sc * weights[m])
                    for tx in qd:
                        for iy in qd:
                            for iz in qd:
                                t1[tx, iy, iz] = reduce_sum(
                                    mats_1d[sx, m, tx, ix] * f_leaves[sl, ix, iy, iz]
                                    for ix in qd
                                )
                        for ty in qd:
                            for iz in qd:
                                t2[tx, ty, iz] = reduce_sum(
                                    mats_1d[sy, m, ty, iy] * t1[tx, iy, iz]
                                    for iy in qd
                                )
                            for tz in qd:
                                out_leaves[tl, tx, ty, tz] += wt * reduce_sum(
                                    mats_1d[sz, m, tz, iz] * t2[tx, ty, iz]
                                    for iz in qd
                                )


def _emit_sh_csr(
    tgt_ids: Any, pair_src: Any, unit_pts: Any, tgt_ctr: Any, tgt_h: Any,
    src_ctr: Any, src_h: Any, kappa: Any, a_m: Any, b_m: Any, sec: Any,
    sh_c: Any, sh_s: Any, sh_cf: Any, leaf_v: Any, *,
    pt_w: Any = None, is_yukawa: bool, is_m2p: bool,
) -> None:
    """Emit shared List-3 M2P (``is_m2p=True``) & List-4 P2L CSR kernel body."""
    o1 = a_m.dom
    for g in tgt_ids.dom:
        cm, sm = scratch((o1,), dtype=_T), scratch((o1,), dtype=_T)
        ct, st = scratch((o1, o1), dtype=_T), scratch((o1, o1), dtype=_T)
        rt = scratch((o1,), dtype=_T)
        tt = scratch((o1,), dtype=_T) if is_yukawa else None
        tid, th = let(tgt_ids[g]), let(tgt_h[let(tgt_ids[g])])
        tc, ith = tuple(let(tgt_ctr[tid, a]) for a in range(3)), let(1.0 / th)
        for ip in pair_src.dom[g]:
            sid = let(pair_src[g, ip])
            sp, shw = tuple(let(src_ctr[sid, a]) for a in range(3)), let(src_h[sid])
            iw = let(1.0 / shw) if is_m2p else ith
            kb = let(kappa * (shw if is_m2p else th))
            sc = let(_INV_4PI * iw * (1.0 if is_m2p else shw * shw * shw))
            ba, bb, ha = (tc, sp, th) if is_m2p else (sp, tc, shw)
            for iq in unit_pts.dom:
                dx, dy, dz = (
                    let((ba[a] + ha * unit_pts[iq, a] - bb[a]) * iw)
                    for a in range(3)
                )
                r2 = let(dx * dx + dy * dy + dz * dz)
                r2s = let(where(r2 > 0.0, r2, 1.0))
                ir = let(where(r2 > 0.0, 1.0 / sqrt(r2s), 0.0))
                rv_d = let(where(r2 > 0.0, sqrt(r2s), 0.0))
                ux, uy, uz = let(dx * ir), let(dy * ir), let(dz * ir)
                cm[0], sm[0], rt[0] = 1.0, 0.0, ir
                for mo in Fin[_ord_p]:
                    m, smv = let(mo + 1), let(sec[mo])
                    cm[m] = smv * (ux * cm[mo] - uy * sm[mo])
                    sm[m] = smv * (uy * cm[mo] + ux * sm[mo])
                    rt[m] = rt[mo] * ir
                for m in o1:
                    ct[m, m], st[m, m] = cm[m], sm[m]
                    if m < _ord_p:
                        auz = let(a_m[m + 1, m] * uz)
                        ct[m + 1, m], st[m + 1, m] = auz * cm[m], auz * sm[m]
                        for no in Fin[_ord_p - m - 1]:
                            n = let(m + 2 + no)
                            az, bn = let(a_m[n, m] * uz), let(b_m[n, m])
                            ct[n, m] = az * ct[n - 1, m] - bn * ct[n - 2, m]
                            st[n, m] = az * st[n - 1, m] - bn * st[n - 2, m]
                if is_yukawa:
                    assert tt is not None
                    gr, eng = let(kb * rv_d), let(exp(-let(kb * rv_d)))
                    for n in o1:
                        tt[0] = 1.0
                        for ko in Fin[n]:
                            k = let(ko + 1)
                            tt[k] = (
                                tt[ko] * gr * (2.0 * (n - k + 1))
                                / (k * (2 * n - k + 1))
                            )
                        rt[n] *= eng * reduce_sum(tt[ki] for ki in Fin[n + 1])
                fac = sc if is_m2p else let(sc * pt_w[iq] * leaf_v[sid, iq])
                for n in o1:
                    rv = let(fac * rt[n])
                    if is_m2p:
                        leaf_v[tid, iq] += sh_cf[sid, sh_c[n, 0]] * rv * ct[n, 0]
                    else:
                        sh_cf[tid, sh_c[n, 0]] += rv * ct[n, 0]
                    for mo in Fin[n]:
                        mi, s2r = let(mo + 1), let(_SQRT2 * rv)
                        if is_m2p:
                            leaf_v[tid, iq] += s2r * (
                                sh_cf[sid, sh_c[n, mi]] * ct[n, mi]
                                + sh_cf[sid, sh_s[n, mi]] * st[n, mi]
                            )
                        else:
                            sh_cf[tid, sh_c[n, mi]] += s2r * ct[n, mi]
                            sh_cf[tid, sh_s[n, mi]] += s2r * st[n, mi]


@kernel
def pareto_sh_m2p_kernel(
    tgt_ids: Arr[_DGR, Distinct[_DTG]], pair_src: Arr[_DGR, _grp_pairs_p, _DSR],
    unit_pts: Arr[_DQ3, Fin[3], _T], tgt_ctr: Arr[_DTG, Fin[3], _T],
    tgt_h: Arr[_DTG, _T], src_ctr: Arr[_DSR, Fin[3], _T], src_h: Arr[_DSR, _T],
    kappa: _T, a_mat: Arr[_DO1, _DO1, _T], b_mat: Arr[_DO1, _DO1, _T],
    sec_shift: Arr[_DOD, _T], sh_cos: Arr[_DO1, _DO1, _DSH],
    sh_sin: Arr[_DO1, _DO1, _DSH], sh_coeffs: Arr[_DSR, _DSH, _T],
    leaf_vals: Arr[_DTG, _DQ3, _T], *, is_yukawa: Const[bool] = False,
):
    """Adaptive List-3 Schmidt solid-harmonic M2P (Laplace/Yukawa)."""
    _emit_sh_csr(
        tgt_ids, pair_src, unit_pts, tgt_ctr, tgt_h, src_ctr, src_h, kappa,
        a_mat, b_mat, sec_shift, sh_cos, sh_sin, sh_coeffs, leaf_vals,
        is_yukawa=is_yukawa, is_m2p=True,
    )


@kernel
def pareto_sh_p2l_kernel(
    tgt_ids: Arr[_DGR, Distinct[_DTG]], pair_src: Arr[_DGR, _grp_pairs_p, _DSR],
    unit_pts: Arr[_DQ3, Fin[3], _T], pt_weights: Arr[_DQ3, _T],
    tgt_ctr: Arr[_DTG, Fin[3], _T], tgt_h: Arr[_DTG, _T],
    src_ctr: Arr[_DSR, Fin[3], _T], src_h: Arr[_DSR, _T], kappa: _T,
    a_mat: Arr[_DO1, _DO1, _T], b_mat: Arr[_DO1, _DO1, _T],
    sec_shift: Arr[_DOD, _T], sh_cos: Arr[_DO1, _DO1, _DSH],
    sh_sin: Arr[_DO1, _DO1, _DSH], sh_coeffs: Arr[_DTG, _DSH, _T],
    leaf_vals: Arr[_DSR, _DQ3, _T], *, is_yukawa: Const[bool] = False,
):
    """Adaptive List-4 Schmidt solid-harmonic P2L (Laplace/Yukawa)."""
    _emit_sh_csr(
        tgt_ids, pair_src, unit_pts, tgt_ctr, tgt_h, src_ctr, src_h, kappa,
        a_mat, b_mat, sec_shift, sh_cos, sh_sin, sh_coeffs, leaf_vals,
        pt_w=pt_weights, is_yukawa=is_yukawa, is_m2p=False,
    )


def _p2p_val(
    tpt: tuple[Any, ...], sc: tuple[Any, ...], shw: Any, upts: Any,
    j: Any, wf: Any, kappa: Any, is_yukawa: bool,
) -> Any:
    """Return one smooth P2P kernel evaluation ``wf * G(tpt, s_j)``."""
    r = sqrt(sum((tpt[a] - (sc[a] + shw * upts[j, a])) ** 2 for a in range(3)))
    return (wf * exp(-kappa * r) / r) if is_yukawa else (wf / r)


@kernel
def pareto_smooth_p2p_kernel(
    tgt_leaf_ids: Arr[_DGR, Distinct[_DLV]],
    pair_src_leaf: Arr[_DGR, _grp_pairs_p, _DLV],
    unit_pts: Arr[_DQ3, Fin[3], _T], unit_w: Arr[_DQ3, _T],
    leaf_ctr: Arr[_DLV, Fin[3], _T], leaf_h: Arr[_DLV, _T], kappa: _T,
    f_leaves: Arr[_DLV, _DQ3, _T], out_leaves: Arr[_DLV, _DQ3, _T],
    *, is_yukawa: Const[bool] = False,
):
    """Smooth Gauss-Legendre P2P interaction over CSR leaf pairs."""
    for g in tgt_leaf_ids.dom:
        tl = let(tgt_leaf_ids[g])
        tc, th = tuple(let(leaf_ctr[tl, a]) for a in range(3)), let(leaf_h[tl])
        for ip in pair_src_leaf.dom[g]:
            sl = let(pair_src_leaf[g, ip])
            sc, shw = tuple(let(leaf_ctr[sl, a]) for a in range(3)), let(leaf_h[sl])
            vsc = let(shw * shw * shw * _INV_4PI)
            for it in unit_pts.dom:
                tpt = tuple(let(tc[a] + th * unit_pts[it, a]) for a in range(3))
                out_leaves[tl, it] += vsc * reduce_sum(
                    _p2p_val(
                        tpt, sc, shw, unit_pts, j, unit_w[j] * f_leaves[sl, j],
                        kappa, is_yukawa,
                    )
                    for j in unit_pts.dom
                )


@kernel
def pareto_dmk_axis0_contract_rot_kernel(
    m_0: Arr[_DOU, _DIN, _T], m_1: Arr[_DOU, _DIN, _T],
    use_right: Arr[_DBX, np.int32], scale: _T,
    src: Arr[_DBX, _DIN, _DOT, _T], dst: Arr[_DBX, _DOT, _DOU, _T],
):
    """Apply axis-0 contraction (uniform or per-box octant) + transpose."""
    od, pd = m_0.dom, src.dom[0, 0]
    for b in src.dom:
        ur, yb = let(use_right[b] != 0), scratch((od, pd), dtype=_T)
        for tx in od:
            for p in pd:
                yb[tx, p] = 0.0
            for sx in m_0.dom[0]:
                mv = let(scale * where(ur, m_1[tx, sx], m_0[tx, sx]))
                for p in pd:
                    yb[tx, p] += mv * src[b, sx, p]
        for p in pd:
            for tx in od:
                dst[b, p, tx] = yb[tx, p]


@kernel
def pareto_dmk_pw_z_kernel(
    c_z: Arr[_DHZ, _DPH, _T], s_z: Arr[_DHZ, _DPH, _T], val_scale: _T,
    pc: Arr[_DBX, _DOT, _DP2, _T], pw_re: Arr[_DBX, _DOT, _DHZ, _T],
    pw_im: Arr[_DBX, _DOT, _DHZ, _T], *,
    forward: Const[bool] = True, accumulate: Const[bool] = False,
):
    """DMK forward (``p2pw_z``) & inverse (``pw2p_z``) Z-axis parity."""
    pf, phd, hzd = 2 * _n_ph_p, c_z.dom[0], c_z.dom
    for b in pc.dom:
        we, wo = scratch((phd,), dtype=_T), scratch((phd,), dtype=_T)
        for xy in pc.dom[0]:
            if forward:
                for j in phd:
                    av, bv = let(pc[b, xy, j]), let(pc[b, xy, pf - 1 - j])
                    we[j], wo[j] = av + bv, av - bv
                for kz in hzd:
                    pw_re[b, xy, kz] = val_scale * reduce_sum(
                        c_z[kz, jr] * we[jr] for jr in phd
                    )
                    pw_im[b, xy, kz] = (-val_scale) * reduce_sum(
                        s_z[kz, ji] * wo[ji] for ji in phd
                    )
            else:
                for j in phd:
                    we[j], wo[j] = 0.0, 0.0
                for kz in hzd:
                    vr, vi = let(pw_re[b, xy, kz]), let(pw_im[b, xy, kz])
                    for j in phd:
                        we[j] += c_z[kz, j] * vr
                        wo[j] -= s_z[kz, j] * vi
                for j in phd:
                    vp, vm = (
                        val_scale * (we[j] + wo[j]), val_scale * (we[j] - wo[j])
                    )
                    if accumulate:
                        pc[b, xy, j] += vp
                        pc[b, xy, pf - 1 - j] += vm
                    else:
                        pc[b, xy, j], pc[b, xy, pf - 1 - j] = vp, vm


@kernel
def pareto_dmk_pw_axis_kernel(
    c_mat: Arr[_DH1, _DPH, _T], s_mat: Arr[_DH1, _DPH, _T],
    p_re: Arr[_DBX, _DP2, _DOT, _T], p_im: Arr[_DBX, _DP2, _DOT, _T],
    pw_re: Arr[_DBX, _DH2, _DOT, _T], pw_im: Arr[_DBX, _DH2, _DOT, _T],
    *, forward: Const[bool] = True,
):
    """DMK forward (``2*Ph -> 2*M+1``) & inverse (``2*M+1 -> 2*Ph``)."""
    pf, mid = 2 * _n_ph_p, _n_hf_p
    h1d, phd, pd = c_mat.dom, c_mat.dom[0], p_re.dom[0, 0]
    for b in p_re.dom:
        ga, sa, gb, sb = (scratch((pd,), dtype=_T) for _ in range(4))
        if forward:
            ae, ao, be, bo = (scratch((phd, pd), dtype=_T) for _ in range(4))
            for j in phd:
                for p in pd:
                    ra, rb = let(p_re[b, j, p]), let(p_re[b, pf - 1 - j, p])
                    ia, ib = let(p_im[b, j, p]), let(p_im[b, pf - 1 - j, p])
                    ae[j, p], ao[j, p] = ra + rb, ra - rb
                    be[j, p], bo[j, p] = ia + ib, ia - ib
            for r in h1d:
                for p in pd:
                    ga[p], sa[p], gb[p], sb[p] = 0.0, 0.0, 0.0, 0.0
                for j in phd:
                    cf, sf = let(c_mat[r, j]), let(s_mat[r, j])
                    for p in pd:
                        ga[p] += cf * ae[j, p]
                        sa[p] += sf * ao[j, p]
                        gb[p] += cf * be[j, p]
                        sb[p] += sf * bo[j, p]
                for p in pd:
                    pw_re[b, mid + r, p] = ga[p] + sb[p]
                    pw_im[b, mid + r, p] = -sa[p] + gb[p]
                    if r > 0:
                        pw_re[b, mid - r, p] = ga[p] - sb[p]
                        pw_im[b, mid - r, p] = sa[p] + gb[p]
        else:
            re_e, re_o, im_e, im_o = (scratch((h1d, pd), dtype=_T) for _ in range(4))
            for p in pd:
                re_e[0, p], re_o[0, p] = pw_re[b, mid, p], 0.0
                im_e[0, p], im_o[0, p] = pw_im[b, mid, p], 0.0
            for ro in Fin[mid]:
                r = let(ro + 1)
                for p in pd:
                    rp, rm = let(pw_re[b, mid + r, p]), let(pw_re[b, mid - r, p])
                    ip, im = let(pw_im[b, mid + r, p]), let(pw_im[b, mid - r, p])
                    re_e[r, p], re_o[r, p] = rp + rm, rp - rm
                    im_e[r, p], im_o[r, p] = ip + im, ip - im
            for j in phd:
                for p in pd:
                    ga[p], sa[p], gb[p], sb[p] = 0.0, 0.0, 0.0, 0.0
                for r in h1d:
                    ci, si = let(c_mat[r, j]), let(s_mat[r, j])
                    for p in pd:
                        ga[p] += ci * re_e[r, p]
                        sb[p] += si * re_o[r, p]
                        gb[p] += ci * im_e[r, p]
                        sa[p] -= si * im_o[r, p]
                for p in pd:
                    p_re[b, j, p], p_re[b, pf - 1 - j, p] = (
                        ga[p] + sa[p], ga[p] - sa[p]
                    )
                    p_im[b, j, p], p_im[b, pf - 1 - j, p] = (
                        gb[p] + sb[p], gb[p] - sb[p]
                    )


@kernel
def pareto_dmk_pw_shift_kernel(
    pw_in_re: Arr[_DS0, _DPR, _DAX, _DPO, _T],
    pw_in_im: Arr[_DS0, _DPR, _DAX, _DPO, _T],
    p_idx: Arr[_DS1, _DS0], p_sc: Arr[_DS1, _T], s_idx: Arr[_DS1, _DS0],
    s_sc: Arr[_DS1, _T], n_idx: Arr[_DS1, _DS0], n_sc: Arr[_DS1, _T],
    sh_re: Arr[_DSF, _T], sh_im: Arr[_DSF, _T],
    pw_out_re: Arr[_DS1, _DPR, _DAX, _DPO, _T],
    pw_out_im: Arr[_DS1, _DPR, _DAX, _DPO, _T],
    *, is_z_axis: Const[bool] = False,
):
    """Unified DMK Stage-2 1D colleague plane-wave shift along X, Y, or Z."""
    for b in p_idx.dom:
        bs, bp, bn = let(s_idx[b]), let(p_idx[b]), let(n_idx[b])
        ss, sp, sn = let(s_sc[b]), let(p_sc[b]), let(n_sc[b])
        for pre in pw_out_re.dom[0]:
            for k in pw_out_re.dom[0, 0]:
                for post in pw_out_re.dom[0, 0, 0]:
                    si = post if is_z_axis else k
                    cr, ci = let(sh_re[si]), let(sh_im[si])
                    ar = let(ss * pw_in_re[bs, pre, k, post])
                    ai = let(ss * pw_in_im[bs, pre, k, post])
                    pr = let(pw_in_re[bp, pre, k, post])
                    pi = let(pw_in_im[bp, pre, k, post])
                    nr = let(pw_in_re[bn, pre, k, post])
                    ni = let(pw_in_im[bn, pre, k, post])
                    pw_out_re[b, pre, k, post] = (
                        ar + sp * (cr * pr - ci * pi) + sn * (cr * nr + ci * ni)
                    )
                    pw_out_im[b, pre, k, post] = (
                        ai + sp * (cr * pi + ci * pr) + sn * (cr * ni - ci * nr)
                    )


@kernel
def pareto_exp_wigner_rot_kernel(
    inp: Arr[_DBX, _DSH, _T], w_val: Arr[_DCH, _DSH, _T],
    w_col: Arr[_DCH, _DSH, _DSH], out: Arr[_DBX, _DSH, _T],
    *, accumulate: Const[bool] = False,
):
    """Apply sparse-banded Wigner axis rotation to multipole/local vectors."""
    for b in inp.dom:
        if not accumulate:
            for r in out.dom[0]:
                out[b, r] = 0.0
        for k in w_val.dom:
            for r in w_val.dom[0]:
                out[b, r] += w_val[k, r] * inp[b, w_col[k, r]]


@kernel
def pareto_exp_cone_proj_kernel(
    sh_vec: Arr[_DBX, _DSH, _T], rad_mat: Arr[_DLM, _DSH, _T],
    sh_to_ch: Arr[_DSH, _DCH], sh_z_par: Arr[_DSH, _T],
    ring_modes: Arr[_DLM, _ring_modes_p, _DEX], az_mat: Arr[_DCH, _DEX, _T],
    ch_is_imag: Arr[_DCH, np.int32], exp_re: Arr[_DBX, _DEX, _T],
    exp_im: Arr[_DBX, _DEX, _T], scale: _T, cone_sign: _T,
    *, forward: Const[bool] = True, accumulate: Const[bool] = False,
):
    """Fused radial + azimuthal 6-cone M2E (``forward=True``) & E2L adjoint."""
    for b in sh_vec.dom:
        ring = scratch((ch_is_imag.dom,), dtype=_T)
        if forward:
            for mu in exp_re.dom[0]:
                exp_re[b, mu], exp_im[b, mu] = 0.0, 0.0
            for j in ring_modes.dom:
                for c in ch_is_imag.dom:
                    ring[c] = 0.0
                for sh in sh_to_ch.dom:
                    s = let(scale * where(cone_sign < 0.0, sh_z_par[sh], 1.0))
                    ring[sh_to_ch[sh]] += s * rad_mat[j, sh] * sh_vec[b, sh]
                for c in ch_is_imag.dom:
                    cv, is_im = let(ring[c]), ch_is_imag[c] != 0
                    for k in ring_modes.dom[j]:
                        mu = let(ring_modes[j, k])
                        if is_im:
                            exp_im[b, mu] += cv * az_mat[c, mu]
                        else:
                            exp_re[b, mu] += cv * az_mat[c, mu]
        else:
            acc = scratch((sh_to_ch.dom,), dtype=_T)
            for sh in sh_to_ch.dom:
                acc[sh] = 0.0
            for j in ring_modes.dom:
                for c in ch_is_imag.dom:
                    is_im = ch_is_imag[c] != 0
                    ring[c] = reduce_sum(
                        (exp_im[b, ring_modes[j, k]] if is_im
                         else exp_re[b, ring_modes[j, k]])
                        * az_mat[c, ring_modes[j, k]] for k in ring_modes.dom[j]
                    )
                for sh in sh_to_ch.dom:
                    sgn = let(where(cone_sign < 0.0, sh_z_par[sh], 1.0))
                    acc[sh] += (sgn * rad_mat[j, sh]) * ring[sh_to_ch[sh]]
            for sh in sh_to_ch.dom:
                if accumulate:
                    sh_vec[b, sh] += scale * acc[sh]
                else:
                    sh_vec[b, sh] = scale * acc[sh]


@kernel
def pareto_exp_e2e_csr_kernel(
    w_re: Arr[_DBX, _DEX, _T], w_im: Arr[_DBX, _DEX, _T],
    phi_re: Arr[_DPI, _DEX, _T], phi_im: Arr[_DPI, _DEX, _T],
    sbox: Arr[_DTG, _e2e_pairs_p, _DBX], cid: Arr[_DTG, _e2e_pairs_p, _DPI],
    v_re: Arr[_DTG, _DEX, _T], v_im: Arr[_DTG, _DEX, _T],
):
    """Unified diagonal complex E2E shift, slab merge, and Z/Y split."""
    for t in v_re.dom:
        for mu in v_re.dom[0]:
            v_re[t, mu], v_im[t, mu] = 0.0, 0.0
        for j in sbox.dom[t]:
            sb, ci_id = let(sbox[t, j]), let(cid[t, j])
            for mu in v_re.dom[0]:
                a, bv = let(w_re[sb, mu]), let(w_im[sb, mu])
                cr, ci = let(phi_re[ci_id, mu]), let(phi_im[ci_id, mu])
                v_re[t, mu] += cr * a - ci * bv
                v_im[t, mu] += cr * bv + ci * a


@kernel
def pareto_exp_rsr_step_kernel(
    inp: Arr[_DIN, _DBX, _DSH, _T], sz_sign: Arr[_DSH, _T],
    sz_par: Arr[_DSH, np.int32], tz_cols: Arr[_DSH, _tz_rows_p, _DSH],
    tz_vals: Arr[_DSH, _tz_rows_p, _T], c_cols: Arr[_DSH, _c_rows_p, _DSH],
    c_vals: Arr[_DSH, _c_rows_p, _T], out: Arr[_DOU, _DBX, _DSH, _T],
    *, is_expand: Const[bool] = False,
):
    """Unified cyclic RSR M2M collapse (``2 -> 1``) & L2L expand (``1 -> 2``)."""
    shd = sz_sign.dom
    for b in out.dom[0]:
        tmp = scratch((shd,), dtype=_T)
        if not is_expand:
            we, wo = scratch((shd,), dtype=_T), scratch((shd,), dtype=_T)
            for mu in shd:
                ns = let(inp[1, b, mu] * sz_sign[mu])
                we[mu], wo[mu] = inp[0, b, mu] + ns, inp[0, b, mu] - ns
            for r in tz_cols.dom:
                par = let(sz_par[r])
                tmp[r] = reduce_sum(
                    tz_vals[r, j]
                    * where(par == 0, we[tz_cols[r, j]], wo[tz_cols[r, j]])
                    for j in tz_cols.dom[r]
                )
            for r in c_cols.dom:
                out[0, b, r] = reduce_sum(
                    c_vals[r, j] * tmp[c_cols[r, j]] for j in c_cols.dom[r]
                )
        else:
            for r in c_cols.dom:
                tmp[r] = reduce_sum(
                    c_vals[r, j] * inp[0, b, c_cols[r, j]] for j in c_cols.dom[r]
                )
            for r in tz_cols.dom:
                qe, qo = (
                    let(reduce_sum(
                        where((sz_par[tz_cols[r, j]] == 0) if eq else
                              (sz_par[tz_cols[r, j]] != 0),
                              tz_vals[r, j] * tmp[tz_cols[r, j]], 0.0)
                        for j in tz_cols.dom[r]
                    )) for eq in (True, False)
                )
                out[0, b, r], out[1, b, r] = qe + qo, (qe - qo) * sz_sign[r]


_BP, _MP = {"box_parallel": True}, {"box_parallel": False}
_CANON_SPECS: dict[str, tuple[Any, str, dict[str, Any]]] = {
    "batched_matmul": (pareto_batched_matmul_kernel, "i", {"_acc": True}),
    "build_1d_gauss_mats": (pareto_build_1d_gauss_mats_kernel, "is_i", {}),
    "sog_parity_rot": (pareto_sog_parity_rot_kernel, "b", _BP),
    "sog_self_batch_x": (pareto_sog_parity_rot_kernel, "m", _MP),
    "sog_self_batch_yz": (pareto_sog_parity_rot_kernel, "m", _MP),
    **{
        f"sog_{t}_{k}": (
            kn, "m" if t[0] == "b" else "b", _MP if t[0] == "b" else _BP
        )
        for k, kn in (
            ("dense", pareto_sog_coupled_dense_kernel),
            ("lowrank", pareto_sog_coupled_lowrank_kernel),
        )
        for t in ("coupled", "stage", "batch_x", "batch_yz")
    },
    "sog_accum_modes": (pareto_sog_accum_modes_kernel, "b", {}),
    "sog_cross_level": (pareto_sog_cross_level_kernel, "g", {}),
    "sh_m2p": (pareto_sh_m2p_kernel, "g", {"_yuk": True}),
    "sh_p2l": (pareto_sh_p2l_kernel, "g", {"_yuk": True}),
    "smooth_p2p": (pareto_smooth_p2p_kernel, "g", {"_yuk": True}),
    "dmk_axis0_contract_rot": (pareto_dmk_axis0_contract_rot_kernel, "b", {}),
    "dmk_p2pw_z": (pareto_dmk_pw_z_kernel, "b", {"forward": True}),
    "dmk_pw2p_z": (pareto_dmk_pw_z_kernel, "b", {"forward": False, "_acc": True}),
    "dmk_p2pw_axis": (pareto_dmk_pw_axis_kernel, "b", {"forward": True}),
    "dmk_pw2p_axis": (pareto_dmk_pw_axis_kernel, "b", {"forward": False}),
    "dmk_pw_shift_xy": (pareto_dmk_pw_shift_kernel, "b", {"is_z_axis": False}),
    "dmk_pw_shift_z_mul": (pareto_dmk_pw_shift_kernel, "b", {"is_z_axis": True}),
    "exp_wigner_rot": (pareto_exp_wigner_rot_kernel, "b", {"_acc": True}),
    "exp_m2e_cone": (pareto_exp_cone_proj_kernel, "b", {"forward": True}),
    "exp_e2l_cone": (
        pareto_exp_cone_proj_kernel, "b", {"forward": False, "_acc": True}
    ),
    "exp_e2e_csr": (pareto_exp_e2e_csr_kernel, "t", {}),
    "exp_rsr_collapse_step": (pareto_exp_rsr_step_kernel, "b", {"is_expand": False}),
    "exp_rsr_expand_step": (pareto_exp_rsr_step_kernel, "b", {"is_expand": True}),
}
_PARETO_KERNELS: dict[str, Any] = {}
for _ck, (_bk, _, _) in _CANON_SPECS.items():
    if _bk not in _PARETO_KERNELS.values():
        _PARETO_KERNELS[_ck] = _bk
del _ck, _bk
_KIND_ALIASES: dict[str, str] = {
    **{
        f"sog_{t}_{p}": f"sog_{t}"
        for t in ("parity_rot", "self_batch_x", "self_batch_yz",
                  "coupled_dense", "coupled_lowrank", "stage_dense",
                  "stage_lowrank") for p in ("even", "odd")
    },
    **{
        f"sog_batch_{k}_{ax}{s}": f"sog_batch_{ax}_{k}"
        for k in ("dense", "lowrank") for ax in ("x", "yz")
        for s in ("", "_even", "_odd")
    },
    "dmk_axis0_octant_select_rot": "dmk_axis0_contract_rot",
    "dmk_pw_shift_x": "dmk_pw_shift_xy", "dmk_pw_shift_y": "dmk_pw_shift_xy",
}
_SHARED_TOPO = ("prev_idx", "prev_sc", "self_idx", "self_sc", "next_idx", "next_sc")
_ASSUME_RULES: dict[str, Any] = {
    **dict.fromkeys(("sh_m2p", "sh_p2l"), lambda k: (k.ord1_p == k.ord_p + 1)
                    & (k.ord_p >= 1)),
    "dmk_pw_shift_z_mul": lambda k: (k.n_shift_p == k.n_post_p) & (k.n_ax_p == 1),
    "dmk_pw_shift_xy": lambda k: k.n_shift_p == k.n_ax_p,
    "exp_rsr_collapse_step": lambda k: (k.n_in_p == 2) & (k.n_out_p == 1),
    "exp_rsr_expand_step": lambda k: (k.n_in_p == 1) & (k.n_out_p == 2),
}
_CL_BOUNDS: dict[str, Any] = {
    "build_1d_gauss_mats": lambda k: k.q_p <= 32,
    "sog_cross_level": lambda k: k.q_p <= 24,
    "dmk_axis0_contract_rot": lambda k: (k.n_out_p <= 32) & (k.n_oth_p <= 1024),
    **dict.fromkeys(("sh_m2p", "sh_p2l"), lambda k: (k.ord_p <= 34)
                    & (k.n_sh_p <= 1225)),
    **dict.fromkeys(("dmk_p2pw_z", "dmk_pw2p_z"), lambda k: k.n_ph_p <= 16),
    **dict.fromkeys(
        ("dmk_p2pw_axis", "dmk_pw2p_axis"),
        lambda k: (k.n_ph_p <= 16) & (k.n_hf_p <= 32) & (k.n_oth_p <= 1024),
    ),
    **dict.fromkeys(("exp_m2e_cone", "exp_e2l_cone"),
                    lambda k: (k.n_ch_p <= 64) & (k.n_sh_p <= 1225)),
    **dict.fromkeys(("exp_rsr_collapse_step", "exp_rsr_expand_step"),
                    lambda k: k.n_sh_p <= 1225),
}


def _specialize_pareto_kernel(
    canon: str, dtype_str: str, *, accumulate: bool = False, is_yukawa: bool = False
) -> Any:
    """Specialize the base ``@kernel`` for canonical *canon* and flags."""
    if canon not in _CANON_SPECS:
        raise ValueError(f"Unknown Pareto kernel kind: {canon!r}")
    base, _, raw = _CANON_SPECS[canon]
    kw = {"T_p": np.dtype(dtype_str), **{
        ("accumulate" if k == "_acc" else "is_yukawa" if k == "_yuk" else k): (
            bool(accumulate) if k == "_acc" else bool(is_yukawa) if k == "_yuk"
            else v
        ) for k, v in raw.items()
    }}
    return base.specialize(**kw)


def _finish_schedule(
    s: Schedule, k: Any, canon: str, *,
    target: str, accumulate: bool, parallel: bool,
) -> Schedule:
    """Attach assumptions, batch/scale transforms, and target parallelism."""
    cond = _ASSUME_RULES[canon](k) if canon in _ASSUME_RULES else None
    if canon.startswith("sog_") and canon not in (
        "sog_accum_modes", "sog_cross_level"
    ):
        par_c = k.par_p <= 1
        cond = par_c if cond is None else (cond & par_c)
    if target == "opencl":
        cl = (
            _CL_BOUNDS[canon](k) if canon in _CL_BOUNDS else (
                (k.qo_p <= 16) & (k.par_p <= 1) & (k.q2_p <= 1024)
                & (k.rank_p <= 16 if "lowrank" in canon else (k.par_p <= 1))
            ) if canon.startswith("sog_") and canon != "sog_accum_modes" else None
        )
        if cl is not None:
            cond = cl if cond is None else (cond & cl)
    if cond is not None:
        s = s.assume(cond)
    if canon in ("sog_parity_rot", "dmk_axis0_contract_rot") and accumulate:
        s = s.scale_output(accumulate=True)
    elif canon in ("sog_stage_dense", "sog_stage_lowrank"):
        s = s.scale_output("weight_scale", axis="scalar", accumulate=accumulate)
    elif canon.startswith(("sog_self_batch_", "sog_batch_")):
        sh = (
            ("src",) if canon == "sog_self_batch_x" else ()
            if canon == "sog_self_batch_yz" else
            ("src_all", *_SHARED_TOPO) if "_x_" in canon else _SHARED_TOPO
        )
        s = s.batch(_n_m_p, axis_name="m", layout="leading", shared_arrays=sh)
        if "yz" in canon:
            s = s.scale_output("weights", axis=0)
    elif canon == "dmk_pw_shift_z_mul":
        for o_n in ("pw_out_re", "pw_out_im"):
            s = s.scale_output("kft_slab", output=o_n, axis=(1, 3))
    pn = _CANON_SPECS[canon][1]
    if target == "c":
        return (s.parallel(s.loop(pn)) if parallel else s).with_host_isa()
    return s.on_groups(s.loop(pn), axis=0) if target == "opencl" else s


@lru_cache(maxsize=256)
def pareto_schedule(
    kind: str, dtype_str: str = "<f8", *, target: str = "c",
    accumulate: bool = False, is_yukawa: bool = False, parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` (c/opencl/wasm)."""
    canon = _KIND_ALIASES.get(kind, kind)
    kern = _specialize_pareto_kernel(
        canon, dtype_str, accumulate=accumulate, is_yukawa=is_yukawa
    )
    return _finish_schedule(
        Schedule(kern, target=target), kern, canon,
        target=target, accumulate=accumulate, parallel=parallel,
    )


_DUAL_STAGES = {
    "batched_matmul", "sog_parity_rot", "sog_stage_dense", "sog_stage_lowrank",
    "dmk_axis0_contract_rot", "dmk_pw2p_z", "exp_wigner_rot",
}
_PARETO_STAGE_BUNDLE_MAP: dict[tuple[str, bool], str] = {
    (c, acc): (
        f"pareto_{c.removesuffix('_rot') if c == 'dmk_axis0_contract_rot' else c}"
        f"{('_a' if acc else '_w') if c in _DUAL_STAGES else ''}_f64"
    )
    for c in (
        "build_1d_gauss_mats", "batched_matmul", "sog_parity_rot",
        "sog_stage_dense", "sog_stage_lowrank", "sog_self_batch_x",
        "sog_self_batch_yz", "sog_accum_modes", "dmk_axis0_contract_rot",
        "dmk_p2pw_z", "dmk_p2pw_axis", "dmk_pw2p_axis", "dmk_pw2p_z",
        "dmk_pw_shift_xy", "dmk_pw_shift_z_mul", "exp_wigner_rot",
    )
    for acc in ((False, True) if c in _DUAL_STAGES else (False,))
}
_PARETO_AOT_LIB_CACHE: dict[str, Any] = {}
_PARETO_STAGE_BUNDLE_CACHE: list[Any] = []


def _pareto_dense_f64_stages() -> dict[str, Schedule]:
    """Build the 17 dense FP64 schedules shared by AOT and StageBundle."""
    return {
        nm: pareto_schedule(c, "<f8", target="c", accumulate=acc)
        for (c, acc), nm in _PARETO_STAGE_BUNDLE_MAP.items()
    }


def _get_pareto_aot_lib() -> Any:
    """Load or build the cached SHA-256 Pareto FP64 ``AOTLibrary``."""
    import loopty

    dig = hashlib.sha256(
        Path(__file__).read_bytes() + getattr(loopty, "__version__", "0").encode()
    ).hexdigest()[:16]
    if dig not in _PARETO_AOT_LIB_CACHE:
        from loopty.backends.aot import build_library

        from volumential._native.builder import atomic_build_and_load_aot_library

        env = os.environ.get("VOLUMENTIAL_PARETO_AOT_CACHE") or os.environ.get(
            "VOLUMENTIAL_CACHE_DIR"
        )
        uid = os.getuid() if hasattr(os, "getuid") else 0
        root = (
            Path(env) / "pareto_aot" if env
            else Path(tempfile.gettempdir()) / f"volumential_pareto_aot_{uid}"
        )
        root.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(root, 0o700)
        ln = f"volumential_pareto_f64_{dig}"

        def _build(d: Path) -> Any:
            try:
                return build_library(
                    _pareto_dense_f64_stages(), d, name=ln, target="c", openmp=True,
                    opt_level=3, march_native=True, verify_readback=True,
                    build_shared=True, build_static=False,
                )
            finally:
                pareto_schedule.cache_clear()

        _PARETO_AOT_LIB_CACHE[dig] = atomic_build_and_load_aot_library(
            root / ln, ln, _build, auto_build=True, verify_sha256=True
        )
    return _PARETO_AOT_LIB_CACHE[dig]


def _get_pareto_stage_bundle() -> Any:
    """Compile or load the dense FP64 :class:`~loopty.StageBundle`."""
    if not _PARETO_STAGE_BUNDLE_CACHE:
        from volumential._runtime.native_c_backend import _with_volumential_cache_dir

        with _with_volumential_cache_dir():
            _PARETO_STAGE_BUNDLE_CACHE.append(StageBundle(
                _pareto_dense_f64_stages(), name="volumential_pareto_dense_f64",
                openmp=True, opt_level=3, native=True, cache=True,
            ).compile())
        pareto_schedule.cache_clear()
    return _PARETO_STAGE_BUNDLE_CACHE[0]


@lru_cache(maxsize=256)
def native_c_pareto_kernel(
    kind: str, dtype_str: str = "<f8", *,
    accumulate: bool = False, is_yukawa: bool = False, parallel: bool = True,
) -> Any:
    """Compile or load one Native-C Pareto kernel (AOT-backed when dense)."""
    canon = _KIND_ALIASES.get(kind, kind)
    sn = (
        _PARETO_STAGE_BUNDLE_MAP.get((canon, bool(accumulate)))
        if (dtype_str == "<f8" and not is_yukawa) else None
    )
    if sn is not None:
        with contextlib.suppress(Exception):
            fn = getattr(_get_pareto_aot_lib(), sn)
            if canon.startswith(("sog_parity_rot", "sog_self_batch")):
                return lambda s, eb, ob, *r, _f=fn: _f(
                    s, eb, ob, *r, par_p=int(eb.shape[-1] - ob.shape[-1])
                )
            if canon in ("sog_stage_dense", "sog_stage_lowrank"):
                return lambda *a, _f=fn: _f(
                    *a, par_p=int(a[7].shape[-1] - a[8].shape[-1])
                )
            return fn
    from volumential._runtime.native_c_backend import compile_native_c_kernel

    kern = _specialize_pareto_kernel(
        canon, dtype_str, accumulate=accumulate, is_yukawa=is_yukawa
    )
    return compile_native_c_kernel(
        kern, lambda s: _finish_schedule(
            s, kern, canon, target="c", accumulate=accumulate, parallel=parallel
        ),
    ).auto_checking_once()


def build_pareto_aot_kernels(target: str = "c") -> dict[str, Schedule]:
    """Return dense LIR-AOT checked Loopty schedules for ``pareto_volume``."""
    et = "c" if target in ("c", "native") else target
    return {
        f"{nm.removesuffix('_f64')}_{tag}": pareto_schedule(
            c, dt, target=et, accumulate=acc
        )
        for tag, dt in (("f32", "<f4"), ("f64", "<f8"))
        for (c, acc), nm in _PARETO_STAGE_BUNDLE_MAP.items()
        if c not in ("build_1d_gauss_mats", "exp_wigner_rot")
    }


__all__ = [
    "build_pareto_aot_kernels", "native_c_pareto_kernel",
    "pareto_batched_matmul_kernel", "pareto_build_1d_gauss_mats_kernel",
    "pareto_dmk_axis0_contract_rot_kernel", "pareto_dmk_pw_axis_kernel",
    "pareto_dmk_pw_shift_kernel", "pareto_dmk_pw_z_kernel",
    "pareto_exp_cone_proj_kernel", "pareto_exp_e2e_csr_kernel",
    "pareto_exp_rsr_step_kernel", "pareto_exp_wigner_rot_kernel",
    "pareto_schedule", "pareto_sh_m2p_kernel", "pareto_sh_p2l_kernel",
    "pareto_smooth_p2p_kernel", "pareto_sog_accum_modes_kernel",
    "pareto_sog_coupled_dense_kernel", "pareto_sog_coupled_lowrank_kernel",
    "pareto_sog_cross_level_kernel", "pareto_sog_parity_rot_kernel",
]
