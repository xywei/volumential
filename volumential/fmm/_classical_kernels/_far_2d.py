# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""2D Laplace, Cauchy, and Bessel (Yukawa/Helmholtz) far-field Loopty kernels."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, scratch
from loopty.math import log, where

from volumential.fmm._classical_kernels import _dims as _d
from volumential.fmm._classical_kernels._p2p_2d import _cm


_T = _d._T_cl
_Ad2 = Arr[_d._F_nd, Fin[2], _d._Fsrc, _T]
_Al2 = Arr[_d._Fbx, _d._l2_nbr_cl, _d._Fbx]
_Ab2s = Arr[_d._Fat, _d._l2_nbr_cl, _d._Fbx]
_Ab2l = Arr[_d._Fat, _d._l2_nbr_cl, _d._Fsl]
_A_out2 = Arr[_d._F_nd, Fin[6], _d._Ftgt, _T]


def _emit_cpow(wr: Any, wi: Any, dom: Any) -> tuple[Any, Any]:
    """Allocate and fill complex powers ``(wr + i wi)^k`` over ``dom``."""
    pr, pi = scratch((_d._F_o1,), dtype=_T), scratch((_d._F_o1,), dtype=_T)
    for k in dom:
        if k == 0:
            pr[k], pi[k] = 1.0, 0.0
        else:
            pr[k], pi[k] = _cm(pr[k - 1], pi[k - 1], wr, wi)
    return pr, pi


@kernel
def fmm2d_lap_p2m_kernel(
    cx: _d._Alv, cy: _d._Alv, inv_r: _d._Alv, sx: _d._Alvp, sy: _d._Alvp,
    q_idx: _d._Alvq, src_den: _d._Ad3, inv_k: _d._Ao1,
    mp_r: _d._AlvO1, mp_i: _d._AlvO1,
    *, has_chg: Const[bool] = True, has_dip: Const[bool] = True,
):
    """2D Laplace P2M multipole expansion over adaptive leaf boxes."""
    for li in cx.dom:
        cbx, cby, ir = let(cx[li]), let(cy[li]), let(inv_r[li])
        for p_i in sx.dom[li]:
            src_i = let(q_idx[li, p_i])
            wp_r, wp_i = _emit_cpow(
                let((sx[li, p_i] - cbx) * ir), let((sy[li, p_i] - cby) * ir),
                inv_k.dom,
            )
            for d in src_den.dom:
                qj = let(src_den[d, 0, src_i]) if has_chg else 0.0
                dxj = let(src_den[d, 1, src_i] * ir) if has_dip else 0.0
                dyj = let(src_den[d, 2, src_i] * ir) if has_dip else 0.0
                for k in inv_k.dom:
                    if k == 0:
                        if has_chg:
                            mp_r[li, d, k] += qj
                    else:
                        if has_chg:
                            mp_r[li, d, k] += (-qj * inv_k[k]) * wp_r[k]
                            mp_i[li, d, k] += (-qj * inv_k[k]) * wp_i[k]
                        if has_dip:
                            dr, di = _cm(dxj, dyj, wp_r[k - 1], wp_i[k - 1])
                            mp_r[li, d, k] -= dr
                            mp_i[li, d, k] -= di


@kernel
def fmm2d_cauchy_p2m_kernel(
    cx: _d._Alv, cy: _d._Alv, inv_r: _d._Alv, sx: _d._Alvp, sy: _d._Alvp,
    q_idx: _d._Alvq, den_r: _Ad2, den_i: _Ad2, km1_val: _d._Ao1,
    mp_r: _d._AlvO1, mp_i: _d._AlvO1,
):
    """2D holomorphic Cauchy P2M over adaptive leaf boxes."""
    for li in cx.dom:
        cbx, cby, ir = let(cx[li]), let(cy[li]), let(inv_r[li])
        ir2 = let(ir * ir)
        for p_i in sx.dom[li]:
            src_i = let(q_idx[li, p_i])
            wp_r, wp_i = _emit_cpow(
                let((sx[li, p_i] - cbx) * ir), let((sy[li, p_i] - cby) * ir),
                km1_val.dom,
            )
            for d in den_r.dom:
                ajr, aji = let(den_r[d, 0, src_i] * ir), let(den_i[d, 0, src_i] * ir)
                bjr = let(den_r[d, 1, src_i] * ir2)
                bji = let(den_i[d, 1, src_i] * ir2)
                for k in km1_val.dom:
                    if k >= 1:
                        r1, i1 = _cm(ajr, aji, wp_r[k - 1], wp_i[k - 1])
                        mp_r[li, d, k] += r1
                        mp_i[li, d, k] += i1
                    if k >= 2:
                        c = km1_val[k]
                        r2, i2 = _cm(bjr, bji, wp_r[k - 2], wp_i[k - 2])
                        mp_r[li, d, k] += c * r2
                        mp_i[li, d, k] += c * i2


@kernel
def fmm2d_lap_m2m_kernel(
    child_r: _d._AbxO1, child_i: _d._AbxO1, zpow_r: _d._AbxO1s, zpow_i: _d._AbxO1s,
    rpow: _d._Ao1, inv_k: _d._Ao1, binom: _d._Ao12,
    out_r: _d._AbxO1, out_i: _d._AbxO1, *, is_cauchy: Const[bool] = False,
):
    """2D Laplace / Cauchy M2M binomial shift contraction (dense LIR-AOT)."""
    for b in child_r.dom:
        for d in child_r.dom[0]:
            if not is_cauchy:
                for k0 in rpow.dom:
                    if k0 == 0:
                        out_r[b, d, k0] += child_r[b, d, k0]
            for k in rpow.dom:
                if k >= 1:
                    acc = scratch((Fin[2],), dtype=_T)
                    c0 = 0.0 if is_cauchy else child_r[b, d, 0]
                    acc[0] = -(c0 * inv_k[k]) * zpow_r[b, k]
                    acc[1] = -(c0 * inv_k[k]) * zpow_i[b, k]
                    for m in rpow.dom:
                        if m >= 1 and m <= k:
                            cf = binom[k - 1, m - 1] * rpow[m]
                            tr, ti = _cm(
                                child_r[b, d, m] * cf, child_i[b, d, m] * cf,
                                zpow_r[b, k - m], zpow_i[b, k - m],
                            )
                            acc[0] += tr
                            acc[1] += ti
                    out_r[b, d, k] += acc[0]
                    out_i[b, d, k] += acc[1]


@kernel
def fmm2d_lap_m2l_ragged_kernel(
    cx: _d._Abx, cy: _d._Abx, rb: _d._Abx, list2_src: _Al2,
    mp_r: _d._AbxO1, mp_i: _d._AbxO1, inv_k: _d._Ao1, alt_sgn: _d._Ao1,
    binom_m2l: _d._Ao12, loc_r: _d._AbxO1, loc_i: _d._AbxO1,
    *, is_cauchy: Const[bool] = False,
):
    """Ragged box-parallel 2D Laplace / Cauchy List-2 M2L."""
    for b in list2_src.dom:
        tx_b, ty_b, r_t = let(cx[b]), let(cy[b]), let(rb[b])
        for k_idx in list2_src.dom[b]:
            sb = let(list2_src[b, k_idx])
            dzr, dzi = let(tx_b - cx[sb]), let(ty_b - cy[sb])
            d2 = let(dzr * dzr + dzi * dzi)
            sd2 = let(where(d2 > 0.0, d2, 1.0))
            inv_d2 = let(where(d2 > 0.0, 1.0, 0.0) / sd2)
            lr0 = let(0.5 * log(sd2))
            up_r, up_i = _emit_cpow(
                let(r_t * dzr * inv_d2), let(-r_t * dzi * inv_d2), inv_k.dom
            )
            for d in mp_r.dom[0]:
                amu_r, amu_i = (scratch((_d._F_o1,), dtype=_T) for _ in range(2))
                b0 = scratch((Fin[2],), dtype=_T)
                b0[0], b0[1] = 0.0, 0.0
                for m in inv_k.dom:
                    if m == 0:
                        amu_r[m], amu_i[m] = 0.0, 0.0
                        b0[0] += (0.0 if is_cauchy else mp_r[sb, d, m]) * lr0
                    else:
                        amu_r[m], amu_i[m] = _cm(
                            mp_r[sb, d, m], mp_i[sb, d, m], up_r[m], up_i[m]
                        )
                        b0[0] += amu_r[m]
                        b0[1] += amu_i[m]
                for ell in inv_k.dom:
                    if ell == 0:
                        loc_r[b, d, ell] += b0[0]
                        loc_i[b, d, ell] += b0[1]
                    else:
                        s_acc = scratch((Fin[2],), dtype=_T)
                        s_acc[0], s_acc[1] = 0.0, 0.0
                        for m in inv_k.dom:
                            if m >= 1:
                                bm = binom_m2l[m, ell]
                                s_acc[0] += bm * amu_r[m]
                                s_acc[1] += bm * amu_i[m]
                        c0 = 0.0 if is_cauchy else mp_r[sb, d, 0]
                        sg = alt_sgn[ell]
                        tr = c0 * (-sg * inv_k[ell]) + sg * s_acc[0]
                        rr, ri = _cm(tr, sg * s_acc[1], up_r[ell], up_i[ell])
                        loc_r[b, d, ell] += rr
                        loc_i[b, d, ell] += ri


@kernel
def fmm2d_lap_l2l_kernel(
    par_r: _d._AbxO1, par_i: _d._AbxO1, ep_r: _d._AbxO1s, ep_i: _d._AbxO1s,
    rpow: _d._Ao1, binom: _d._Ao12, out_r: _d._AbxO1, out_i: _d._AbxO1,
):
    """2D Laplace / Cauchy L2L binomial shift contraction (dense LIR-AOT)."""
    for b in par_r.dom:
        for d in par_r.dom[0]:
            for ell in rpow.dom:
                acc = scratch((Fin[2],), dtype=_T)
                acc[0], acc[1] = 0.0, 0.0
                for k in rpow.dom:
                    if k >= ell:
                        bm = binom[k, ell]
                        tr, ti = _cm(
                            par_r[b, d, k], par_i[b, d, k],
                            ep_r[b, k - ell], ep_i[b, k - ell],
                        )
                        acc[0] += bm * tr
                        acc[1] += bm * ti
                out_r[b, d, ell] += rpow[ell] * acc[0]
                out_i[b, d, ell] += rpow[ell] * acc[1]


@kernel
def fmm2d_lap_l2p_indexed_kernel(
    wr: _d._Atgt, wi: _d._Atgt, inv_rb: _d._Atgt,
    tgt_box: Arr[_d._Ftgt, _d._Fbx], loc_r: _d._AbxO1, loc_i: _d._AbxO1,
    k_val: _d._Ao1, k2_val: _d._Ao1, scale: _T, out: _A_out2,
):
    """Zero-copy indexed 2D Laplace / Cauchy L2P Horner evaluation."""
    for i in tgt_box.dom:
        b = let(tgt_box[i])
        wri, wii, ir = let(wr[i]), let(wi[i]), let(inv_rb[i])
        ir2 = let(ir * ir)
        for d in out.dom:
            st = scratch((Fin[7],), dtype=_T)
            for c0 in Fin.loop(7):
                st[c0] = 0.0
            for step in k_val.dom:
                ell = _d._n_ord1_cl - 1 - step
                lr, li_v = let(loc_r[b, d, ell]), let(loc_i[b, d, ell])
                for slot, fac, ok in (
                    (0, 1.0, True),
                    (2, k_val[ell], ell >= 1),
                    (4, k2_val[ell], ell >= 2),
                ):
                    if ok:
                        st[6] = st[slot]
                        st[slot] = st[6] * wri - st[slot + 1] * wii + fac * lr
                        st[slot + 1] = st[6] * wii + st[slot + 1] * wri + fac * li_v
            s_ir, s_ir2 = scale * ir, scale * ir2
            for c, fac in (
                (0, scale), (1, scale), (2, s_ir), (3, s_ir), (4, s_ir2), (5, s_ir2),
            ):
                out[d, c, i] += fac * st[c]


@kernel
def fmm2d_bessel_matvec_kernel(
    tr_r: _d._AbxM2, tr_i: _d._AbxM2, in_r: _d._AbxM, in_i: _d._AbxM,
    out_r: _d._AbxM, out_i: _d._AbxM,
):
    """2D Bessel (Yukawa/Helmholtz) complex dense M2M/L2L translation matvec."""
    for b in tr_r.dom:
        for d in in_r.dom[0]:
            for row in tr_r.dom[0]:
                acc = scratch((Fin[2],), dtype=_T)
                acc[0], acc[1] = 0.0, 0.0
                for col in tr_r.dom[0][0]:
                    rr, ri = _cm(
                        tr_r[b, row, col], tr_i[b, row, col],
                        in_r[b, d, col], in_i[b, d, col],
                    )
                    acc[0] += rr
                    acc[1] += ri
                out_r[b, d, row] += acc[0]
                out_i[b, d, row] += acc[1]


@kernel
def fmm2d_bessel_m2l_ragged_kernel(
    tgt_boxes: _d._AatD, nbr_src: _Ab2s, nbr_slot: _Ab2l,
    m2l_r: _d._AslM2, m2l_i: _d._AslM2,
    mp_r: _d._AbxM, mp_i: _d._AbxM, loc_r: _d._AbxM, loc_i: _d._AbxM,
):
    """Box-parallel ragged 2D Bessel List-2 M2L over 49-slot level tables."""
    for ti in tgt_boxes.dom:
        b = let(tgt_boxes[ti])
        for ki in nbr_src.dom[ti]:
            sb, sl = let(nbr_src[ti, ki]), let(nbr_slot[ti, ki])
            for d in mp_r.dom[0]:
                for row in m2l_r.dom[0]:
                    acc = scratch((Fin[2],), dtype=_T)
                    acc[0], acc[1] = 0.0, 0.0
                    for col in m2l_r.dom[0][0]:
                        rr, ri = _cm(
                            m2l_r[sl, row, col], m2l_i[sl, row, col],
                            mp_r[sb, d, col], mp_i[sb, d, col],
                        )
                        acc[0] += rr
                        acc[1] += ri
                    loc_r[b, d, row] += acc[0]
                    loc_i[b, d, row] += acc[1]
