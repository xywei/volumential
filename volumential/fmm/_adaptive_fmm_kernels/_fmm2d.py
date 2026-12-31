# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""2D adaptive FMM Laplace Cauchy and Bessel translation Loopty kernels."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch
from loopty.math import fmax, log

from volumential.fmm._adaptive_fmm_kernels import _common as _c


_F, _T = Fin, _c._T_af
_Al3 = Arr[_F[_c._n_ttiles_af], _c._l3_boxes_af, _F[_c._n_boxes_af]]
_Al4 = Arr[_F[_c._n_act_af], _c._l4_tiles_af, _F[_c._n_stiles_af]]
_Al2b = Arr[_F[_c._n_act_af], _c._l2_nbrs_af, _F[_c._n_boxes_af]]
_Al2s = Arr[_F[_c._n_act_af], _c._l2_nbrs_af, _F[49]]
_m2d = _F[_c._n_m2d_af]
_ATr4, _AM2l49 = Arr[_F[4], _m2d, _m2d, _T], Arr[_F[49], _m2d, _m2d, _T]


def _emit_horner_cplx(
    wr: Any, wi: Any, c_re: Any, c_im: Any, box_idx: Any, k_rev: Any, ord_dom: Any,
    pr_a: Any, pi_a: Any, dr_a: Any, di_a: Any,
) -> None:
    """Evaluate complex polynomial and derivative via Horner's recurrence."""
    pr_a[0], pi_a[0], dr_a[0], di_a[0] = 0.0, 0.0, 0.0, 0.0
    for step in ord_dom:
        k, kf = let(_c._n_ord_af - step), let(k_rev[step])
        cr = c_re[box_idx, k] if box_idx is not None else c_re[k]
        ci = c_im[box_idx, k] if box_idx is not None else c_im[k]
        pr_a[step + 1] = pr_a[step] * wr - pi_a[step] * wi + cr
        pi_a[step + 1] = pr_a[step] * wi + pi_a[step] * wr + ci
        dr_a[step + 1] = dr_a[step] * wr - di_a[step] * wi + kf * cr
        di_a[step + 1] = dr_a[step] * wi + di_a[step] * wr + kf * ci


@kernel
def lap2d_p2m_kernel(
    leaf_box: _c._AlBD, cx: _c._Al, cy: _c._Al, inv_r: _c._Al,
    x: _c._Alp, y: _c._Alp, q: _c._Alp, dx_d: _c._Alp, dy_d: _c._Alp,
    inv_k: _c._Aord, w_chg: _c._Sc, w_dip: _c._Sc,
    mp_re: _c._AbOrd1, mp_im: _c._AbOrd1,
):
    """Branch-free 2D adaptive Laplace scaled Cauchy ``P2M``."""
    for li in cx.dom:
        b, p_dom, ord_dom = let(leaf_box[li]), mp_re.dom[0], inv_k.dom
        mr, mi, pw_r, pw_i = (scratch((p_dom,), dtype=_c._T_af) for _ in range(4))
        for k0 in p_dom:
            mr[k0], mi[k0] = 0.0, 0.0
        cbx, cby, ir = let(cx[li]), let(cy[li]), let(inv_r[li])
        for i in x.dom[li]:
            wr, wi = let((x[li, i] - cbx) * ir), let((y[li, i] - cby) * ir)
            qi = let(w_chg * q[li, i])
            dpx, dpy = let(w_dip * dx_d[li, i] * ir), let(w_dip * dy_d[li, i] * ir)
            mr[0], pw_r[0], pw_i[0] = mr[0] + qi, 1.0, 0.0
            for ki in ord_dom:
                pr, pi = let(pw_r[ki]), let(pw_i[ki])
                npr, npi = let(pr * wr - pi * wi), let(pr * wi + pi * wr)
                pw_r[ki + 1], pw_i[ki + 1], fac = npr, npi, let(-qi * inv_k[ki])
                mr[ki + 1] += fac * npr - (dpx * pr - dpy * pi)
                mi[ki + 1] += fac * npi - (dpx * pi + dpy * pr)
        for k1 in p_dom:
            mp_re[b, k1] += mr[k1]
            mp_im[b, k1] += mi[k1]


@kernel
def lap2d_list3_m2p_kernel(
    tx: _c._Att, ty: _c._Att, l3_sbox: _Al3,
    box_cx: _c._Ab, box_cy: _c._Ab, box_r: _c._Ab,
    mp_re: _c._AbOrd1, mp_im: _c._AbOrd1, k_rev: _c._Aord, scale: _c._Sc,
    pot: _c._Att, gx: _c._Att, gy: _c._Att,
):
    """Branch-free 2D adaptive Laplace List-3 ``M2P`` via Horner arrays."""
    dt, n_o = _c._T_af, _c._n_ord_af
    for ta in pot.dom:
        p_dom, ord_dom = mp_re.dom[0], k_rev.dom
        pr_a, pi_a, dr_a, di_a = (scratch((p_dom,), dtype=dt) for _ in range(4))
        for ki in l3_sbox.dom[ta]:
            s = let(l3_sbox[ta, ki])
            scx, scy, rs = let(box_cx[s]), let(box_cy[s]), let(box_r[s])
            inv_rs = let(1.0 / rs)
            for i in tx.dom[0]:
                dx, dy = let(tx[ta, i] - scx), let(ty[ta, i] - scy)
                r2 = let(fmax(dx * dx + dy * dy, 1.0e-300))
                izr, izi = let(dx / r2), let(-dy / r2)
                log_r, wr, wi = let(0.5 * log(r2)), let(rs * izr), let(rs * izi)
                _emit_horner_cplx(
                    wr, wi, mp_re, mp_im, s, k_rev, ord_dom, pr_a, pi_a, dr_a, di_a
                )
                w2r, w2i = let(wr * wr - wi * wi), let(2.0 * wr * wi)
                m0 = mp_re[s, 0]
                pot[ta, i] += scale * (
                    m0 * log_r + let(pr_a[n_o] * wr - pi_a[n_o] * wi)
                )
                gx[ta, i] += scale * let(
                    m0 * izr - inv_rs * (dr_a[n_o] * w2r - di_a[n_o] * w2i)
                )
                gy[ta, i] += scale * (-let(
                    m0 * izi - inv_rs * (dr_a[n_o] * w2i + di_a[n_o] * w2r)
                ))


@kernel
def lap2d_list4_p2l_kernel(
    tbox_ids: _c._AactBD, tbox_cx: _c._Aact, tbox_cy: _c._Aact, tbox_r: _c._Aact,
    l4_stile: _Al4, sx: _c._Ast, sy: _c._Ast, q: _c._Ast,
    dx_d: _c._Ast, dy_d: _c._Ast, alt_l: _c._Aord, inv_k_alt: _c._Aord,
    w_chg: _c._Sc, w_dip: _c._Sc, lc_re: _c._AbOrd1, lc_im: _c._AbOrd1,
):
    """Branch-free 2D adaptive Laplace List-4 ``P2L`` via power arrays."""
    dt = _c._T_af
    for bi in tbox_ids.dom:
        b, p_dom, ord_dom = let(tbox_ids[bi]), lc_re.dom[0], alt_l.dom
        tlr, tli = (scratch((p_dom,), dtype=dt) for _ in range(2))
        up_r, up_i = (scratch((Fin[_c._n_ord1_af + 1],), dtype=dt) for _ in range(2))
        for k0 in p_dom:
            tlr[k0], tli[k0] = 0.0, 0.0
        bx, by, rb = let(tbox_cx[bi]), let(tbox_cy[bi]), let(tbox_r[bi])
        irb = let(1.0 / rb)
        for ki in l4_stile.dom[bi]:
            tb = let(l4_stile[bi, ki])
            for j in sx.dom[0]:
                z0r, z0i = let(bx - sx[tb, j]), let(by - sy[tb, j])
                r2 = let(fmax(z0r * z0r + z0i * z0i, 1.0e-300))
                log_r = let(0.5 * log(r2))
                ur, ui = let(rb * z0r / r2), let(-rb * z0i / r2)
                qj, wd = let(w_chg * q[tb, j]), let(w_dip * irb)
                dpx, dpy = let(wd * dx_d[tb, j]), let(wd * dy_d[tb, j])
                tlr[0] += qj * log_r - (dpx * ur - dpy * ui)
                tli[0] -= dpx * ui + dpy * ur
                up_r[0], up_i[0] = 1.0, 0.0
                for kp in p_dom:
                    up_r[kp + 1] = up_r[kp] * ur - up_i[kp] * ui
                    up_i[kp + 1] = up_r[kp] * ui + up_i[kp] * ur
                for l0 in ord_dom:
                    nv, fc = let(alt_l[l0]), let(qj * inv_k_alt[l0])
                    r2, i2 = up_r[l0 + 2], up_i[l0 + 2]
                    tlr[l0 + 1] += fc * up_r[l0 + 1] + nv * (dpx * r2 - dpy * i2)
                    tli[l0 + 1] += fc * up_i[l0 + 1] + nv * (dpx * i2 + dpy * r2)
        for k1 in p_dom:
            lc_re[b, k1] += tlr[k1]
            lc_im[b, k1] += tli[k1]


@kernel
def lap2d_l2p_kernel(
    leaf_box: _c._AlB, cx: _c._Al, cy: _c._Al, inv_r: _c._Al,
    tx: _c._Alp, ty: _c._Alp, lc_re: _c._AbOrd1, lc_im: _c._AbOrd1,
    k_rev: _c._Aord, scale: _c._Sc, pot: _c._Alp, gx: _c._Alp, gy: _c._Alp,
):
    """Branch-free 2D adaptive Laplace scaled Cauchy ``L2P`` via Horner."""
    n_o = _c._n_ord_af
    for li in cx.dom:
        b, p_dom, ord_dom = let(leaf_box[li]), lc_re.dom[0], k_rev.dom
        tlr, tli, pr, pi, dr, di = (scratch((p_dom,), dtype=_T) for _ in range(6))
        for k0 in p_dom:
            tlr[k0], tli[k0] = lc_re[b, k0], lc_im[b, k0]
        cbx, cby, ir = let(cx[li]), let(cy[li]), let(inv_r[li])
        sc_g = let(scale * ir)
        for i in tx.dom[li]:
            wr, wi = let((tx[li, i] - cbx) * ir), let((ty[li, i] - cby) * ir)
            _emit_horner_cplx(
                wr, wi, tlr, tli, None, k_rev, ord_dom, pr, pi, dr, di
            )
            pot[li, i] += scale * (pr[n_o] * wr - pi[n_o] * wi + tlr[0])
            gx[li, i] += sc_g * dr[n_o]
            gy[li, i] += sc_g * (-di[n_o])


@kernel
def bessel2d_m2m_l2l_level_kernel(
    in_re: _c._AactM2d, in_im: _c._AactM2d, tr_mat: _ATr4, ti_mat: _ATr4,
    out_re: _c._AactM2d, out_im: _c._AactM2d, *, quad_id: Const[int] = 0,
):
    """Dense batched complex translation for 2D Bessel M2M/L2L (AOT-eligible)."""
    for bi in out_re.dom:
        for n in out_re.dom[0]:
            acc = scratch((Fin[2],), dtype=_c._T_af)
            acc[0], acc[1] = 0.0, 0.0
            for m in in_re.dom[0]:
                tr, ti = let(tr_mat[quad_id, n, m]), let(ti_mat[quad_id, n, m])
                ir, ii = let(in_re[bi, m]), let(in_im[bi, m])
                acc[0] += tr * ir - ti * ii
                acc[1] += tr * ii + ti * ir
            out_re[bi, n], out_im[bi, n] = acc[0], acc[1]


@kernel
def bessel2d_m2l_level_kernel(
    tbox_ids: _c._AactBD, l2_sbox: _Al2b, l2_slot: _Al2s,
    m2l_r: _AM2l49, m2l_i: _AM2l49,
    mp_re: _c._AbM2d, mp_im: _c._AbM2d, lc_re: _c._AbM2d, lc_im: _c._AbM2d,
):
    """2D Yukawa & Helmholtz List-2 ``M2L`` with 49-slot offset tables."""
    for bi in tbox_ids.dom:
        b, m_dom = let(tbox_ids[bi]), mp_re.dom[0]
        tlr, tli = (scratch((m_dom,), dtype=_c._T_af) for _ in range(2))
        for l0 in m_dom:
            tlr[l0], tli[l0] = 0.0, 0.0
        for ki in l2_sbox.dom[bi]:
            s, slot = let(l2_sbox[bi, ki]), let(l2_slot[bi, ki])
            for l_i in m_dom:
                tlr[l_i] += reduce_sum(
                    m2l_r[slot, l_i, n] * mp_re[s, n]
                    - m2l_i[slot, l_i, n] * mp_im[s, n] for n in m_dom
                )
                tli[l_i] += reduce_sum(
                    m2l_r[slot, l_i, n] * mp_im[s, n]
                    + m2l_i[slot, l_i, n] * mp_re[s, n] for n in m_dom
                )
        for l1 in m_dom:
            lc_re[b, l1] += tlr[l1]
            lc_im[b, l1] += tli[l1]
