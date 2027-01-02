# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Fused :math:`O(p^3)` Rotate--Shift--Rotate (RSR) CPU & GPU Loopty kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Schedule,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import where

from volumential.fmm._exp_m2l_native_c import _kernels_m2l as _km


_SH, _DG, _CH = Fin[_km._n_sh_e], Fin[_km._n_deg_e], Fin[_km._n_ch_e]
_NP, _NG, _PB = Fin[_km._n_par_e], Fin[_km._n_gp_e], Fin[_km._n_par_box_e]
_CB, _AC = Fin[_km._n_ch_box_e], Fin[_km._n_act_ch_e]
_TV, _TM, _TO = _km._T_val_e, _km._T_mat_e, _km._T_out_e
_DYT, _DY, _ZZ = _km._rsr_nnz_dyt_e, _km._rsr_nnz_dy_e, _km._rsr_nnz_z_e
_ZEV, _ZOD, _PCH = _km._rsr_nnz_ev_e, _km._rsr_nnz_od_e, _km._rsr_par_ch_e
_NC, _NCT, _NTZ = _km._rsr_nnz_c_e, _km._rsr_nnz_ct_e, _km._rsr_nnz_tz_e
_TEV, _TOD, _SLT = _km._rsr_nnz_tzev_e, _km._rsr_nnz_tzod_e, _km._rsr_slot_e


def _emit_fused_csr(
    col: Any, val: Any, src: Any, dst: Any, width: int, *,
    row_eo: Any = None, split_half: Any = None,
) -> None:
    for r in col.dom:
        eo = row_eo[r] if row_eo is not None else None
        acc = scratch(Fin[width], dtype=_TO)
        for d0 in acc.dom:
            acc[d0] = 0.0
        for j in col.dom[r]:
            c, v = col[r, j], let(val[r, j])
            for d in acc.dom:
                acc[d] += v * (src[c, eo, d] if eo is not None else src[c, d])
        if split_half is not None:
            for ds in split_half:
                dst[r, 0, ds], dst[r, 1, ds] = acc[ds], acc[ds + 4]
        else:
            for ds in acc.dom:
                dst[r, ds] = acc[ds]


def _emit_csr_slot(
    col: Any, val: Any, src: Any, dst: Any, gd: Any, *,
    spfx: tuple[Any, ...] = (), dpfx: tuple[Any, ...] = (), row_eo: Any = None,
) -> None:
    for r in col.dom:
        eo = row_eo[r] if row_eo is not None else None
        for di in gd:
            dst[*dpfx, r, di] = 0.0
        for j in col.dom[r]:
            c, v = col[r, j], let(val[r, j])
            for da in gd:
                dst[*dpfx, r, da] += v * (
                    src[c, eo, da] if eo is not None else src[*spfx, c, da]
                )


def _emit_cyclic_pair(
    sz_sign: Any, buf: Any, s0: Any, s1: Any, w_eo: Any, gd: Any
) -> None:
    for mu in sz_sign.dom:
        sg = let(sz_sign[mu])
        for d in gd:
            bp, bn = buf[s0, mu, d], sg * buf[s1, mu, d]
            w_eo[mu, 0, d], w_eo[mu, 1, d] = bp + bn, bp - bn


def _emit_cyclic_m2m_step(
    tz_c: Any, tz_v: Any, c_c: Any, c_v: Any, sz_par: Any,
    w_eo: Any, tmp: Any, dst: Any, slot: Any, gd: Any,
) -> None:
    _emit_csr_slot(tz_c, tz_v, w_eo, tmp, gd, row_eo=sz_par)
    _emit_csr_slot(c_c, c_v, tmp, dst, gd, dpfx=(slot,))


def _emit_cyclic_l2l_step(
    ct_c: Any, ct_v: Any, ev_c: Any, ev_v: Any, od_c: Any, od_v: Any,
    sz_sign: Any, half_pow: Any, src: Any, s_slot: Any, tmp: Any, q_eo: Any,
    dst: Any, d0: Any, d1: Any, gd: Any, *, apply_half: bool = False,
) -> None:
    _emit_csr_slot(ct_c, ct_v, src, tmp, gd, spfx=(s_slot,))
    for rb in ev_c.dom:
        for di in gd:
            q_eo[0, rb, di], q_eo[1, rb, di] = 0.0, 0.0
        for je in ev_c.dom[rb]:
            ce, ve = ev_c[rb, je], let(ev_v[rb, je])
            for de in gd:
                q_eo[0, rb, de] += ve * tmp[ce, de]
        for jo in od_c.dom[rb]:
            co, vo = od_c[rb, jo], let(od_v[rb, jo])
            for do in gd:
                q_eo[1, rb, do] += vo * tmp[co, do]
        hp = let(half_pow[rb]) if apply_half else None
        sg = let(hp * sz_sign[rb]) if hp is not None else let(sz_sign[rb])
        for ds in gd:
            ev, od = q_eo[0, rb, ds], q_eo[1, rb, ds]
            dst[d0, rb, ds] = hp * (ev + od) if hp is not None else ev + od
            dst[d1, rb, ds] = sg * (ev - od)


def _emit_gpu_m2m_tz(
    dn: Any, tz_ev: Any, tz_od: Any, sz_sign: Any, src: Any, dst: Any,
    p: Any, st_s: int, st_d: int, s0: Any, s1: Any, s_out: Any,
) -> None:
    for n in dn:
        for c in dn[n]:
            dst[p, st_d, s_out, n, c] = reduce_sum(
                (tz_ev[nc, n, c] + tz_od[nc, n, c]) * src[p, st_s, s0, nc, c]
                + (tz_ev[nc, n, c] - tz_od[nc, n, c])
                * sz_sign[nc, c] * src[p, st_s, s1, nc, c]
                for nc in tz_ev.dom
            )


def _emit_gpu_m2m_c(
    dn: Any, c_mat: Any, src: Any, dst: Any, p: Any, st: int,
    s_val: Any = 0, *, to_2d: bool = False,
) -> None:
    for n in dn:
        for c in dn[n]:
            val = reduce_sum(
                c_mat[ci, n, c] * src[p, st, s_val, n, ci] for ci in c_mat.dom
            )
            if to_2d:
                dst[p, n, c] = val
            else:
                dst[p, st, s_val, n, c] = val


def _gpu_tz_eo(
    tz_ev: Any, tz_od: Any, src: Any, pfx: tuple[Any, ...], n: Any, c: Any
) -> tuple[Any, Any]:
    return (
        let(reduce_sum(tz_ev[np_, n, c] * src[*pfx, np_, c] for np_ in tz_ev.dom)),
        let(reduce_sum(tz_od[npo, n, c] * src[*pfx, npo, c] for npo in tz_od.dom)),
    )


def _emit_gpu_l2l_tz(
    dn: Any, tz_ev: Any, tz_od: Any, sz_sign: Any,
    src: Any, dst_p: Any, dst_n: Any, p: Any, st: int, s_val: Any,
) -> None:
    for n in dn:
        for c in dn[n]:
            qe, qo = _gpu_tz_eo(tz_ev, tz_od, src, (p, st, s_val), n, c)
            dst_p[p, st, s_val, n, c] = qe + qo
            dst_n[p, st, s_val, n, c] = sz_sign[n, c] * (qe - qo)


@kernel
def exp_rsr_m2m_fused_cpu_kernel(
    mpole_child: Arr[_CB, _SH, _TV], child_ids: Arr[_NP, Fin[8], _CB],
    child_valid: Arr[_NP, Fin[8], _TM], oct_pos_lut: Arr[Fin[4], Fin[8]],
    oct_neg_lut: Arr[Fin[4], Fin[8]], dk_signs: Arr[Fin[4], _SH, _TM],
    s_inv: Arr[_SH, _TM], rz_cos: Arr[_SH, _TM], rz_sin: Arr[_SH, _TM],
    rz_partner: Arr[_SH, _SH],
    dy_t_col: Arr[_SH, _DYT, Fin[max_sh]], dy_t_val: Arr[_SH, _DYT, _TM],  # noqa: F821
    z_m2m_col: Arr[_SH, _ZZ, Fin[max_sh]], z_m2m_val: Arr[_SH, _ZZ, _TM],  # noqa: F821
    row_eo: Arr[_SH, Fin[2]],
    dy_col: Arr[_SH, _DY, Fin[max_sh]], dy_val: Arr[_SH, _DY, _TM],  # noqa: F821
    dst_parent: Arr[_NP, Distinct[_PB]], mpole_parent: Arr[_PB, _SH, _TO],
    *, max_sh: Const[int] = _km._MAX_RSR_SH,
):
    """Fused per-parent L1/L2-resident :math:`O(p^3)` 4-diagonal RSR M2M."""
    for p in child_ids.dom:
        if _km._n_sh_e <= max_sh:
            eo_in = scratch((max_sh, 8), dtype=_TO)
            eo_rot = scratch((max_sh, 2, 4), dtype=_TO)
            z_out = scratch((max_sh, 4), dtype=_TO)
            par_rot = scratch((max_sh, 4), dtype=_TO)
            for k in oct_pos_lut.dom:
                op, on = oct_pos_lut[k], oct_neg_lut[k]
                c_pos, v_pos = child_ids[p, op], let(child_valid[p, op])
                c_neg, v_neg = child_ids[p, on], let(child_valid[p, on])
                for mu in rz_cos.dom:
                    pt = rz_partner[mu]
                    sp_m, sp_p = dk_signs[k, mu], dk_signs[k, pt]
                    mp_m = v_pos * mpole_child[c_pos, mu] * sp_m
                    mn_m = v_neg * mpole_child[c_neg, mu] * (sp_m * s_inv[mu])
                    mp_p = v_pos * mpole_child[c_pos, pt] * sp_p
                    mn_p = v_neg * mpole_child[c_neg, pt] * (sp_p * s_inv[pt])
                    ca, sa = rz_cos[mu], rz_sin[mu]
                    eo_in[mu, k] = ca * (mp_m + mn_m) - sa * (mp_p + mn_p)
                    eo_in[mu, k + 4] = ca * (mp_m - mn_m) - sa * (mp_p - mn_p)
            _emit_fused_csr(
                dy_t_col, dy_t_val, eo_in, eo_rot, 8, split_half=oct_pos_lut.dom
            )
            _emit_fused_csr(z_m2m_col, z_m2m_val, eo_rot, z_out, 4, row_eo=row_eo)
            _emit_fused_csr(dy_col, dy_val, z_out, par_rot, 4)
            dp = dst_parent[p]
            for r4 in rz_cos.dom:
                pt4, ca4, sa4 = rz_partner[r4], let(rz_cos[r4]), let(rz_sin[r4])
                mpole_parent[dp, r4] += reduce_sum(
                    dk_signs[k4, r4]
                    * (ca4 * par_rot[r4, k4] + sa4 * par_rot[pt4, k4])
                    for k4 in oct_pos_lut.dom
                )


@kernel
def exp_rsr_l2l_fused_cpu_kernel(
    loc_parent: Arr[_PB, _SH, _TV], src_parent: Arr[_NP, _PB],
    dk_signs: Arr[Fin[4], _SH, _TM], rz_cos: Arr[_SH, _TM],
    rz_sin: Arr[_SH, _TM], rz_partner: Arr[_SH, _SH],
    dy_t_col: Arr[_SH, _DYT, Fin[max_sh]], dy_t_val: Arr[_SH, _DYT, _TM],  # noqa: F821
    z_ev_col: Arr[_SH, _ZEV, Fin[max_sh]], z_ev_val: Arr[_SH, _ZEV, _TM],  # noqa: F821
    z_od_col: Arr[_SH, _ZOD, Fin[max_sh]], z_od_val: Arr[_SH, _ZOD, _TM],  # noqa: F821
    dy_col: Arr[_SH, _DY, Fin[max_sh]], dy_val: Arr[_SH, _DY, _TM],  # noqa: F821
    oct_signs: Arr[Fin[8], _SH, _TM], oct_to_k: Arr[Fin[8], Fin[4]],
    oct_odd_sgn: Arr[Fin[8], _TM], par_child_dst: Arr[_NP, _PCH, Distinct[_CB]],
    par_child_oct: Arr[_NP, _PCH, Fin[8]], loc_child: Arr[_CB, _SH, _TO],
    *, max_sh: Const[int] = _km._MAX_RSR_SH,
):
    """Fused per-parent L1/L2-resident exact-transpose 4-diagonal RSR L2L."""
    for p in src_parent.dom:
        if _km._n_sh_e <= max_sh:
            par_in = scratch((max_sh, 4), dtype=_TO)
            par_rot = scratch((max_sh, 4), dtype=_TO)
            eo_out = scratch((max_sh, 8), dtype=_TO)
            ch_rot = scratch((max_sh, 2, 4), dtype=_TO)
            sp = src_parent[p]
            for r0 in rz_cos.dom:
                pt0, ca0, sa0 = rz_partner[r0], let(rz_cos[r0]), let(rz_sin[r0])
                lr0, lp0 = let(loc_parent[sp, r0]), let(loc_parent[sp, pt0])
                for k0 in dk_signs.dom:
                    par_in[r0, k0] = (
                        ca0 * (dk_signs[k0, r0] * lr0)
                        - sa0 * (dk_signs[k0, pt0] * lp0)
                    )
            _emit_fused_csr(dy_t_col, dy_t_val, par_in, par_rot, 4)
            for r2 in z_ev_col.dom:
                acc_ev = scratch(Fin[4], dtype=_TO)
                acc_od = scratch(Fin[4], dtype=_TO)
                for d20 in acc_ev.dom:
                    acc_ev[d20], acc_od[d20] = 0.0, 0.0
                for je in z_ev_col.dom[r2]:
                    ce, ve = z_ev_col[r2, je], let(z_ev_val[r2, je])
                    for d_ev in acc_ev.dom:
                        acc_ev[d_ev] += ve * par_rot[ce, d_ev]
                for jo in z_od_col.dom[r2]:
                    co, vo = z_od_col[r2, jo], let(z_od_val[r2, jo])
                    for d_od in acc_od.dom:
                        acc_od[d_od] += vo * par_rot[co, d_od]
                for d2s in acc_ev.dom:
                    eo_out[r2, d2s], eo_out[r2, d2s + 4] = acc_ev[d2s], acc_od[d2s]
            _emit_fused_csr(
                dy_col, dy_val, eo_out, ch_rot, 8, split_half=dk_signs.dom
            )
            for ic in par_child_dst.dom[p]:
                dst, oc = par_child_dst[p, ic], par_child_oct[p, ic]
                k_ch, s_odd = oct_to_k[oc], let(oct_odd_sgn[oc])
                for mu in loc_child.dom[dst]:
                    pt_m, ca_m, sa_m = rz_partner[mu], rz_cos[mu], rz_sin[mu]
                    ue = ca_m * ch_rot[mu, 0, k_ch] + sa_m * ch_rot[pt_m, 0, k_ch]
                    uo = ca_m * ch_rot[mu, 1, k_ch] + sa_m * ch_rot[pt_m, 1, k_ch]
                    loc_child[dst, mu] += oct_signs[oc, mu] * (ue + s_odd * uo)


@kernel
def exp_rsr_cyclic_m2m_cpu_kernel(
    mpole_child: Arr[_CB, _SH, _TV],
    child_ids: Arr[_NG, Fin[tile_p], Fin[8], _CB],  # noqa: F821
    child_valid: Arr[_NG, Fin[tile_p], Fin[8], _TM],  # noqa: F821
    tz_col: Arr[_SH, _NTZ, Fin[max_sh]], tz_val: Arr[_SH, _NTZ, _TM],  # noqa: F821
    c_col: Arr[_SH, _NC, Fin[max_sh]], c_val: Arr[_SH, _NC, _TM],  # noqa: F821
    sz_par: Arr[_SH, Fin[2]], sz_sign: Arr[_SH, _TM], half_pow: Arr[_SH, _TM],
    dst_parent: Arr[_NG, Fin[tile_p], Distinct[_PB]],  # noqa: F821
    mpole_parent: Arr[_PB, _SH, _TO],
    *, tile_p: Const[int] = 8, max_sh: Const[int] = _km._MAX_CYCLIC_SH,
):
    """Fused ``tile_p``-lockstep AVX-512 cyclic ``8 -> 4 -> 2 -> 1`` M2M."""
    for g in child_ids.dom:
        if _km._n_sh_e <= max_sh:
            buf4 = scratch((4, max_sh, tile_p), dtype=_TO)
            buf2 = scratch((2, max_sh, tile_p), dtype=_TO)
            w_eo = scratch((max_sh, 2, tile_p), dtype=_TO)
            tmp = scratch((max_sh, tile_p), dtype=_TO)
            gd = child_ids.dom[g]
            st = (tz_col, tz_val, c_col, c_val, sz_par, w_eo, tmp)
            for s1 in buf4.dom:
                for tp1 in gd:
                    cp, vp = child_ids[g, tp1, s1], let(child_valid[g, tp1, s1])
                    cn = child_ids[g, tp1, s1 + 4]
                    vn = let(child_valid[g, tp1, s1 + 4])
                    for mu1 in sz_sign.dom:
                        hp = half_pow[mu1]
                        ap = vp * hp * mpole_child[cp, mu1]
                        an = vn * hp * sz_sign[mu1] * mpole_child[cn, mu1]
                        w_eo[mu1, 0, tp1], w_eo[mu1, 1, tp1] = ap + an, ap - an
                _emit_cyclic_m2m_step(*st, buf4, s1, gd)
            for s2 in buf2.dom:
                _emit_cyclic_pair(sz_sign, buf4, s2, s2 + 2, w_eo, gd)
                _emit_cyclic_m2m_step(*st, buf2, s2, gd)
            _emit_cyclic_pair(sz_sign, buf2, 0, 1, w_eo, gd)
            _emit_cyclic_m2m_step(*st, buf2, 0, gd)
            for tp3 in dst_parent.dom[g]:
                dp = dst_parent[g, tp3]
                for r3o in mpole_parent.dom[dp]:
                    mpole_parent[dp, r3o] += buf2[0, r3o, tp3]


@kernel
def exp_rsr_cyclic_l2l_cpu_kernel(
    loc_parent: Arr[_PB, _SH, _TV],
    src_parent: Arr[_NG, Fin[tile_p], _PB],  # noqa: F821
    ct_col: Arr[_SH, _NCT, Fin[max_sh]], ct_val: Arr[_SH, _NCT, _TM],  # noqa: F821
    tz_ev_col: Arr[_SH, _TEV, Fin[max_sh]], tz_ev_val: Arr[_SH, _TEV, _TM],  # noqa: F821
    tz_od_col: Arr[_SH, _TOD, Fin[max_sh]], tz_od_val: Arr[_SH, _TOD, _TM],  # noqa: F821
    sz_sign: Arr[_SH, _TM], half_pow: Arr[_SH, _TM],
    grp_child_dst: Arr[_NG, _SLT, Distinct[_CB]],
    grp_child_oct: Arr[_NG, _SLT, Fin[8]],
    grp_child_tp: Arr[_NG, _SLT, Fin[tile_p]],  # noqa: F821
    loc_child: Arr[_CB, _SH, _TO],
    *, tile_p: Const[int] = 8, max_sh: Const[int] = _km._MAX_CYCLIC_SH,
):
    """Fused ``tile_p``-lockstep AVX-512 exact-transpose cyclic ``1 -> 8`` L2L."""
    for g in src_parent.dom:
        if _km._n_sh_e <= max_sh:
            buf2 = scratch((2, max_sh, tile_p), dtype=_TO)
            buf4 = scratch((4, max_sh, tile_p), dtype=_TO)
            out8 = scratch((8, max_sh, tile_p), dtype=_TO)
            tmp = scratch((max_sh, tile_p), dtype=_TO)
            q_eo = scratch((2, max_sh, tile_p), dtype=_TO)
            gd = src_parent.dom[g]
            for tp1 in gd:
                sp = src_parent[g, tp1]
                for mu1 in sz_sign.dom:
                    q_eo[0, mu1, tp1] = loc_parent[sp, mu1]
            ops = (
                ct_col, ct_val, tz_ev_col, tz_ev_val,
                tz_od_col, tz_od_val, sz_sign, half_pow,
            )
            _emit_cyclic_l2l_step(*ops, q_eo, 0, tmp, q_eo, buf2, 0, 1, gd)
            for s2 in buf2.dom:
                _emit_cyclic_l2l_step(
                    *ops, buf2, s2, tmp, q_eo, buf4, s2, s2 + 2, gd
                )
            for s3 in buf4.dom:
                _emit_cyclic_l2l_step(
                    *ops, buf4, s3, tmp, q_eo, out8, s3, s3 + 4, gd, apply_half=True
                )
            for ic in grp_child_dst.dom[g]:
                dst = grp_child_dst[g, ic]
                oc, tp = grp_child_oct[g, ic], grp_child_tp[g, ic]
                for mu_c in loc_child.dom[dst]:
                    loc_child[dst, mu_c] += out8[oc, mu_c, tp]


@kernel
def exp_rsr_cyclic_m2m_gpu_kernel(
    mpole_child: Arr[_CB, _SH, _TV], child_ids: Arr[_NP, Fin[8], _CB],
    child_valid: Arr[_NP, Fin[8], _TM], sh_of_nch: Arr[_DG, _CH, _SH],
    mask_nch: Arr[_DG, _CH, _TM], sz_sign_nch: Arr[_DG, _CH, _TM],
    half_pow_n: Arr[_DG, _TM], tz_ev: Arr[_DG, _DG, _CH, _TM],
    tz_od: Arr[_DG, _DG, _CH, _TM], c_mat: Arr[_CH, _DG, _CH, _TM],
    mpole_parent_2d: Arr[_NP, _DG, _CH, _TO],
):
    """Workgroup ``__local`` fused GPU cyclic ``8 -> 4 -> 2 -> 1`` M2M."""
    ping = scratch((child_ids.dom, Fin[3], Fin[4], _DG, _CH), dtype=_TO)
    pong = scratch((child_ids.dom, Fin[2], Fin[4], _DG, _CH), dtype=_TO)
    dn = sz_sign_nch.dom
    for p in child_ids.dom:
        for s1a in ping.dom[p, 0]:
            cp, vp = child_ids[p, s1a], let(child_valid[p, s1a])
            cn, vn = child_ids[p, s1a + 4], let(child_valid[p, s1a + 4])
            for n in dn:
                for c in dn[n]:
                    ping[p, 0, s1a, n, c] = reduce_sum(
                        (tz_ev[nc, n, c] + tz_od[nc, n, c])
                        * (vp * half_pow_n[nc] * mask_nch[nc, c]
                           * mpole_child[cp, sh_of_nch[nc, c]])
                        + (tz_ev[nc, n, c] - tz_od[nc, n, c])
                        * (vn * half_pow_n[nc] * mask_nch[nc, c]
                           * sz_sign_nch[nc, c] * mpole_child[cn, sh_of_nch[nc, c]])
                        for nc in tz_ev.dom
                    )
        for s1b in pong.dom[p, 0]:
            _emit_gpu_m2m_c(dn, c_mat, ping, pong, p, 0, s1b)
        for s2a in pong.dom[p]:
            _emit_gpu_m2m_tz(
                dn, tz_ev, tz_od, sz_sign_nch, pong, ping, p, 0, 1, s2a, s2a + 2, s2a
            )
        for s2b in pong.dom[p]:
            _emit_gpu_m2m_c(dn, c_mat, ping, pong, p, 1, s2b)
        _emit_gpu_m2m_tz(dn, tz_ev, tz_od, sz_sign_nch, pong, ping, p, 1, 2, 0, 1, 0)
        _emit_gpu_m2m_c(dn, c_mat, ping, mpole_parent_2d, p, 2, to_2d=True)


@kernel
def exp_rsr_cyclic_m2m_unpack_gpu_kernel(
    mpole_parent_2d: Arr[_NP, _DG, _CH, _TV], deg_of_sh: Arr[_SH, _DG],
    ch_of_sh: Arr[_SH, _CH], dst_parent: Arr[_NP, Distinct[_PB]],
    mpole_parent: Arr[_PB, _SH, _TO],
):
    """Coalesced unpack from ``(n_deg, n_ch)`` into ``mpole_parent``."""
    for p in dst_parent.dom:
        dp = dst_parent[p]
        for mu in mpole_parent.dom[dp]:
            mpole_parent[dp, mu] += mpole_parent_2d[p, deg_of_sh[mu], ch_of_sh[mu]]


@kernel
def exp_rsr_cyclic_l2l_gpu_kernel(
    loc_parent: Arr[_PB, _SH, _TV], src_parent: Arr[_NP, _PB],
    sh_of_nch: Arr[_DG, _CH, _SH], mask_nch: Arr[_DG, _CH, _TM],
    sz_sign_nch: Arr[_DG, _CH, _TM], half_pow_n: Arr[_DG, _TM],
    ct_mat: Arr[_CH, _DG, _CH, _TM], tz_l2l_ev: Arr[_DG, _DG, _CH, _TM],
    tz_l2l_od: Arr[_DG, _DG, _CH, _TM],
    loc_child_oct_2d: Arr[_NP, Fin[8], _DG, _CH, _TO],
):
    """Workgroup ``__local`` fused GPU exact-transpose cyclic ``1 -> 8`` L2L."""
    ping_p = scratch((src_parent.dom, Fin[3], Fin[2], _DG, _CH), dtype=_TO)
    ping_n = scratch((src_parent.dom, Fin[2], _DG, _CH), dtype=_TO)
    pong_p = scratch((src_parent.dom, Fin[2], Fin[2], _DG, _CH), dtype=_TO)
    pong_n = scratch((src_parent.dom, Fin[2], Fin[2], _DG, _CH), dtype=_TO)
    dn = sz_sign_nch.dom
    for p in src_parent.dom:
        sp = src_parent[p]
        for n in dn:
            for c in dn[n]:
                ping_p[p, 0, 0, n, c] = reduce_sum(
                    ct_mat[ci, n, c] * mask_nch[n, ci]
                    * loc_parent[sp, sh_of_nch[n, ci]]
                    for ci in ct_mat.dom
                )
        _emit_gpu_l2l_tz(
            dn, tz_l2l_ev, tz_l2l_od, sz_sign_nch, ping_p, pong_p, pong_n, p, 0, 0
        )
        for s2a in ping_p.dom[p, 1]:
            for n in dn:
                for c in dn[n]:
                    ping_p[p, 1, s2a, n, c] = reduce_sum(
                        ct_mat[ci, n, c] * where(
                            s2a == 0, pong_p[p, 0, 0, n, ci], pong_n[p, 0, 0, n, ci]
                        ) for ci in ct_mat.dom
                    )
        for s2b in ping_p.dom[p, 1]:
            _emit_gpu_l2l_tz(
                dn, tz_l2l_ev, tz_l2l_od, sz_sign_nch, ping_p, pong_p, pong_n,
                p, 1, s2b,
            )
        for s3a in ping_p.dom[p, 2]:
            for n in dn:
                for c in dn[n]:
                    ping_p[p, 2, s3a, n, c] = reduce_sum(
                        ct_mat[ci, n, c] * pong_p[p, 1, s3a, n, ci]
                        for ci in ct_mat.dom
                    )
                    ping_n[p, s3a, n, c] = reduce_sum(
                        ct_mat[ci, n, c] * pong_n[p, 1, s3a, n, ci]
                        for ci in ct_mat.dom
                    )
        for s3b in ping_p.dom[p, 2]:
            for n in dn:
                hp = let(half_pow_n[n])
                for c in dn[n]:
                    qep, qop = _gpu_tz_eo(
                        tz_l2l_ev, tz_l2l_od, ping_p, (p, 2, s3b), n, c
                    )
                    qen, qon = _gpu_tz_eo(
                        tz_l2l_ev, tz_l2l_od, ping_n, (p, s3b), n, c
                    )
                    sg = let(sz_sign_nch[n, c])
                    loc_child_oct_2d[p, s3b, n, c] = hp * (qep + qop)
                    loc_child_oct_2d[p, s3b + 4, n, c] = hp * sg * (qep - qop)
                    loc_child_oct_2d[p, s3b + 2, n, c] = hp * (qen + qon)
                    loc_child_oct_2d[p, s3b + 6, n, c] = hp * sg * (qen - qon)


@kernel
def exp_rsr_cyclic_l2l_scatter_gpu_kernel(
    loc_child_oct_2d: Arr[_NP, Fin[8], _DG, _CH, _TV],
    deg_of_sh: Arr[_SH, _DG], ch_of_sh: Arr[_SH, _CH],
    child_parent_idx: Arr[_AC, _NP], child_oct: Arr[_AC, Fin[8]],
    child_dst: Arr[_AC, Distinct[_CB]], loc_child: Arr[_CB, _SH, _TO],
):
    """Coalesced active-child unpack from ``(8, n_deg, n_ch)`` into ``loc_child``."""
    for i in child_dst.dom:
        p, oc, dst = child_parent_idx[i], child_oct[i], child_dst[i]
        for mu in loc_child.dom[dst]:
            loc_child[dst, mu] += loc_child_oct_2d[
                p, oc, deg_of_sh[mu], ch_of_sh[mu]
            ]


def _rsr_gpu_sched(
    base_k: Any, contracts: tuple[tuple[str, Any], ...],
    dc: int, cc: int, wc: int, wd: int, dtype: Any,
) -> Schedule:
    dt = np.dtype(dtype)
    k = base_k.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    s = Schedule(k, target="opencl").assume(k.n_deg_e <= int(dc)).assume(
        k.n_ch_e <= int(cc)
    )
    for arr_nm, proj in contracts:
        s = s.contract(getattr(k, arr_nm), proj, memory="local")
    c_lps, n_lps = tuple(k.c[i] for i in range(6)), tuple(k.n[i] for i in range(6))
    s = s.on_groups(k.p)
    for lp in c_lps:
        s = s.split(lp, int(wc))
    for lp in n_lps:
        s = s.split(lp, int(wd))
    return s.on_items(*(lp.inner for lp in c_lps), axis=0).on_items(
        *(lp.inner for lp in n_lps), axis=1
    )


def _ep_gpu_sched(base_k: Any, ax: str, wg: int, dtype: Any) -> Schedule:
    dt = np.dtype(dtype)
    k = base_k.specialize(T_val_e=dt, T_out_e=dt)
    return (
        Schedule(k, target="opencl").on_groups(getattr(k, ax))
        .split(k.mu, int(wg)).on_items(k.mu.inner, axis=0)
    )


def _p5(_p: Any, _st: Any, s: Any, n: Any, c: Any) -> tuple[Any, Any, Any]:
    return (s, n, c)


def _p4(_p: Any, s: Any, n: Any, c: Any) -> tuple[Any, Any, Any]:
    return (s, n, c)


@lru_cache(maxsize=32)
def exp_rsr_cyclic_m2m_gpu_schedule(
    n_deg_cap: int = 19, n_ch_cap: int = 37, wg_ch: int = 32,
    wg_deg: int = 16, dtype: Any = np.float64,
) -> Schedule:
    """Build a checked OpenCL/CUDA workgroup ``__local`` schedule for cyclic M2M."""
    return _rsr_gpu_sched(
        exp_rsr_cyclic_m2m_gpu_kernel, (("ping", _p5), ("pong", _p5)),
        n_deg_cap, n_ch_cap, wg_ch, wg_deg, dtype,
    )


@lru_cache(maxsize=16)
def exp_rsr_cyclic_m2m_unpack_gpu_schedule(
    wg_size: int = 64, dtype: Any = np.float64
) -> Schedule:
    """Coalesced GPU schedule unpacking 2D M2M output into ``mpole_parent``."""
    return _ep_gpu_sched(exp_rsr_cyclic_m2m_unpack_gpu_kernel, "p", wg_size, dtype)


@lru_cache(maxsize=32)
def exp_rsr_cyclic_l2l_gpu_schedule(
    n_deg_cap: int = 19, n_ch_cap: int = 37, wg_ch: int = 32,
    wg_deg: int = 16, dtype: Any = np.float64,
) -> Schedule:
    """Build a checked OpenCL/CUDA workgroup ``__local`` schedule for cyclic L2L."""
    return _rsr_gpu_sched(
        exp_rsr_cyclic_l2l_gpu_kernel,
        (("ping_p", _p5), ("ping_n", _p4), ("pong_p", _p5), ("pong_n", _p5)),
        n_deg_cap, n_ch_cap, wg_ch, wg_deg, dtype,
    )


@lru_cache(maxsize=16)
def exp_rsr_cyclic_l2l_scatter_gpu_schedule(
    wg_size: int = 64, dtype: Any = np.float64
) -> Schedule:
    """Coalesced OpenCL/CUDA schedule scattering 2D L2L output to active children."""
    return _ep_gpu_sched(exp_rsr_cyclic_l2l_scatter_gpu_kernel, "i", wg_size, dtype)


def all_exp_rsr_gpu_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every GPU OpenCL/CUDA shared-memory RSR ``Schedule``."""
    dt = np.dtype(dtype)
    return (
        exp_rsr_cyclic_m2m_gpu_schedule(19, 37, 32, 16, dt),
        exp_rsr_cyclic_m2m_unpack_gpu_schedule(64, dt),
        exp_rsr_cyclic_l2l_gpu_schedule(19, 37, 32, 16, dt),
        exp_rsr_cyclic_l2l_scatter_gpu_schedule(64, dt),
    )
