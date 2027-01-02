# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Checked dtype-polymorphic Loopty LIR evaluation kernels for 2D wideband FMM."""

from __future__ import annotations

import math

import numpy as np
from loopty import (
    Arr,
    DType,
    Fin,
    Int,
    Real,
    csr_segment_for,
    dims,
    kernel,
    local_scratch,
)

from ._special_math import (
    bessel_jn_scaled_complex_2d_sub,
    hankel01_complex_pt_2d_sub,
    hankel01_real_pt_2d_sub,
    hankel_hn_scaled_2d_sub,
    miller_start_order_2d_fn,
)


(
    _n_tl, _n_ptr, _n_l1, _n_box, _n_src, _n_tgt, _n_chg, _n_dip, _n_grad,
    _n_skip, _n_lvl_box, _n_terms, _n_grp, _n_gptr, _n_pair, _n_psig,
    _n_cyl_r, _n_cyl_out,
) = dims(
    "n_tl_2d n_ptr_2d n_l1_2d n_box_2d n_src_2d n_tgt_2d n_chg_2d n_dip_2d "
    "n_grad_2d n_skip_2d n_lvl_box_2d n_terms_2d n_grp_2d "
    "n_gptr_2d n_pair_2d n_psig_2d n_cyl_r_2d n_cyl_out_2d"
)

_T_e2d = DType("T_e2d", default=Real, kind="floating")
_I, _A, _F, _R, _T = np.int32, Arr, Fin, Real, _T_e2d
_A29 = _A[_F[29], _R]
_As, _At, _Ac, _Ad, _Ag = (
    _A[_F[_n_src], _T], _A[_F[_n_tgt], _T], _A[_F[_n_chg], _T],
    _A[_F[_n_dip], _T], _A[_F[_n_grad], _T],
)
_Alb, _Albt = _A[_F[_n_lvl_box], _T], _A[_F[_n_lvl_box], _F[_n_terms], _T]
_Agi, _Agpi, _Api = _A[_F[_n_grp], _I], _A[_F[_n_gptr], _I], _A[_F[_n_pair], _I]
_Atli, _Apti, _Al1i, _Abxi = (
    _A[_F[_n_tl], _I], _A[_F[_n_ptr], _I], _A[_F[_n_l1], _I], _A[_F[_n_box], _I]
)


@kernel(non_polyhedral=True)
def _fill_cyl_harmonics_2d_sub(
    p1: Int, fr: _A[_F[_n_cyl_r], _R], fi: _A[_F[_n_cyl_r], _R],
    e_r: _R, e_i: _R,
    out_r: _A[_F[_n_cyl_out], _R], out_i: _A[_F[_n_cyl_out], _R],
) -> None:
    """Populate symmetric cylindrical harmonics ``f_{|n|} e^{i n theta}``."""
    out_r[p1] = fr[0]
    out_i[p1] = fi[0]
    er = 1.0
    ei = 0.0
    sgn = -1.0
    for n in range(1, p1 + 1):
        ner = er * e_r - ei * e_i
        ei = er * e_i + ei * e_r
        er = ner
        out_r[p1 + n] = fr[n] * er - fi[n] * ei
        out_i[p1 + n] = fr[n] * ei + fi[n] * er
        out_r[p1 - n] = sgn * (fr[n] * er + fi[n] * ei)
        out_i[p1 - n] = sgn * (fi[n] * er - fr[n] * ei)
        sgn = -sgn


@kernel(non_polyhedral=True)
def p2p_pair_add_2d_sub(
    dx: _R, dy: _R, r: _R, kr: _R, ki: _R, is_real_k: Int,
    has_chg: Int, cr: _R, ci: _R, has_dip: Int,
    pxr: _R, pxi: _R, pyr: _R, pyi: _R, pg: Int,
    watson_u2: _A29, watson_we: _A29, acc6: _A[_F[6], _R],
) -> None:
    """Accumulate one 2D Helmholtz charge/dipole pair interaction into ``acc6``."""
    h4 = local_scratch((4,), _R, init=None)
    if is_real_k != 0:
        hankel01_real_pt_2d_sub(kr * r, h4)
    else:
        hankel01_complex_pt_2d_sub(kr * r, ki * r, watson_u2, watson_we, h4)
    h0r, h0i, h1r, h1i = h4[0], h4[1], h4[2], h4[3]
    inv_r = 1.0 / r
    rx, ry = dx * inv_r, dy * inv_r
    kh1r, kh1i = kr * h1r - ki * h1i, kr * h1i + ki * h1r

    if has_chg != 0:
        acc6[0] = acc6[0] + (cr * h0r - ci * h0i)
        acc6[1] = acc6[1] + (cr * h0i + ci * h0r)
        if pg == 2:
            f_r, f_i = -(cr * kh1r - ci * kh1i), -(cr * kh1i + ci * kh1r)
            acc6[2] = acc6[2] + f_r * rx
            acc6[3] = acc6[3] + f_i * rx
            acc6[4] = acc6[4] + f_r * ry
            acc6[5] = acc6[5] + f_i * ry

    if has_dip != 0:
        rdpr, rdpi = rx * pxr + ry * pyr, rx * pxi + ry * pyi
        acc6[0] = acc6[0] + (kh1r * rdpr - kh1i * rdpi)
        acc6[1] = acc6[1] + (kh1r * rdpi + kh1i * rdpr)
        if pg == 2:
            a_r, a_i = kh1r * inv_r, kh1i * inv_r
            k2r, k2i = kr * kr - ki * ki, 2.0 * kr * ki
            b_r = (k2r * h0r - k2i * h0i) - 2.0 * a_r
            b_i = (k2r * h0i + k2i * h0r) - 2.0 * a_i
            brdp_r, brdp_i = b_r * rdpr - b_i * rdpi, b_r * rdpi + b_i * rdpr
            acc6[2] = acc6[2] + (a_r * pxr - a_i * pxi) + brdp_r * rx
            acc6[3] = acc6[3] + (a_r * pxi + a_i * pxr) + brdp_i * rx
            acc6[4] = acc6[4] + (a_r * pyr - a_i * pyi) + brdp_r * ry
            acc6[5] = acc6[5] + (a_r * pyi + a_i * pyr) + brdp_i * ry


@kernel(non_polyhedral=True)
def eval_p2p_list1_2d_kernel(
    tgt_leaf_ids: _Atli, l1_ptr: _Apti, l1_src_boxes: _Al1i,
    src_start: _Abxi, src_end: _Abxi, tgt_start: _Abxi, tgt_end: _Abxi,
    sx: _As, sy: _As, tx: _At, ty: _At, has_chg: Int, cr: _Ac, ci: _Ac,
    has_dip: Int, pxr: _Ad, pxi: _Ad, pyr: _Ad, pyi: _Ad,
    kr: _R, ki: _R, same_src_tgt: Int, pg: Int, watson_u2: _A29, watson_we: _A29,
    pot_r: _At, pot_i: _At, gx_r: _Ag, gx_i: _Ag, gy_r: _Ag, gy_i: _Ag,
) -> None:
    """Near-field List-1 P2P accumulation over CSR leaf adjacency."""
    is_real_k = 1 if (ki == 0.0 and kr > 0.0) else 0
    for li in Fin[_n_tl]:
        tb = tgt_leaf_ids[li]
        ts, te = tgt_start[tb], tgt_end[tb]
        if ts >= te:
            continue
        acc6 = local_scratch((6,), _R, init=None)
        for i in range(ts, te):
            xi, yi = float(tx[i]), float(ty[i])
            for k in range(6):
                acc6[k] = 0.0
            for e in csr_segment_for(l1_ptr, li):
                sb = l1_src_boxes[e]
                check_self = 1 if (same_src_tgt != 0 and sb == tb) else 0
                for j in range(src_start[sb], src_end[sb]):
                    if check_self != 0 and j == i:
                        continue
                    dx, dy = xi - float(sx[j]), yi - float(sy[j])
                    r2 = dx * dx + dy * dy
                    if r2 == 0.0:
                        continue
                    p2p_pair_add_2d_sub(
                        dx, dy, math.sqrt(r2), kr, ki, is_real_k, has_chg,
                        float(cr[j]) if has_chg != 0 else 0.0,
                        float(ci[j]) if has_chg != 0 else 0.0,
                        has_dip,
                        float(pxr[j]) if has_dip != 0 else 0.0,
                        float(pxi[j]) if has_dip != 0 else 0.0,
                        float(pyr[j]) if has_dip != 0 else 0.0,
                        float(pyi[j]) if has_dip != 0 else 0.0,
                        pg, watson_u2, watson_we, acc6,
                    )
            pot_r[i] = float(pot_r[i]) + acc6[0]
            pot_i[i] = float(pot_i[i]) + acc6[1]
            if pg == 2:
                gx_r[i] = float(gx_r[i]) + acc6[2]
                gx_i[i] = float(gx_i[i]) + acc6[3]
                gy_r[i] = float(gy_r[i]) + acc6[4]
                gy_i[i] = float(gy_i[i]) + acc6[5]


@kernel(non_polyhedral=True)
def eval_direct_2d_kernel(
    sx: _As, sy: _As, tx: _At, ty: _At,
    has_self_skip: Int, self_skip_idx: _A[_F[_n_skip], _I],
    has_chg: Int, cr: _Ac, ci: _Ac, has_dip: Int,
    pxr: _Ad, pxi: _Ad, pyr: _Ad, pyi: _Ad,
    kr: _R, ki: _R, pg: Int, watson_u2: _A29, watson_we: _A29,
    pot_r: _At, pot_i: _At, gx_r: _Ag, gx_i: _Ag, gy_r: _Ag, gy_i: _Ag,
) -> None:
    """Direct :math:`O(N_{\\mathrm{eval}} N_{\\mathrm{src}})` 2D Helmholtz sum."""
    is_real_k = 1 if (ki == 0.0 and kr > 0.0) else 0
    for i in Fin[_n_tgt]:
        xi, yi = float(tx[i]), float(ty[i])
        skip_j = int(self_skip_idx[i]) if has_self_skip != 0 else -1
        acc6 = local_scratch((6,), _R, init=None)
        for k in range(6):
            acc6[k] = 0.0
        for j in Fin[_n_src]:
            if j == skip_j:
                continue
            dx, dy = xi - float(sx[j]), yi - float(sy[j])
            r2 = dx * dx + dy * dy
            if r2 == 0.0:
                continue
            p2p_pair_add_2d_sub(
                dx, dy, math.sqrt(r2), kr, ki, is_real_k, has_chg,
                float(cr[j]) if has_chg != 0 else 0.0,
                float(ci[j]) if has_chg != 0 else 0.0,
                has_dip,
                float(pxr[j]) if has_dip != 0 else 0.0,
                float(pxi[j]) if has_dip != 0 else 0.0,
                float(pyr[j]) if has_dip != 0 else 0.0,
                float(pyi[j]) if has_dip != 0 else 0.0,
                pg, watson_u2, watson_we, acc6,
            )
        pot_r[i] = acc6[0]
        pot_i[i] = acc6[1]
        if pg == 2:
            gx_r[i] = acc6[2]
            gx_i[i] = acc6[3]
            gy_r[i] = acc6[4]
            gy_i[i] = acc6[5]


@kernel(non_polyhedral=True)
def eval_cyl_src_to_exp_2d_kernel(
    grp_tgt_loc: _Agi, grp_ptr: _Agpi, pair_src_start: _Api, pair_src_end: _Api,
    box_cx: _Alb, box_cy: _Alb, sx: _As, sy: _As,
    has_chg: Int, cr: _Ac, ci: _Ac, has_dip: Int,
    pxr: _Ad, pxi: _Ad, pyr: _Ad, pyi: _Ad,
    kr: _R, ki: _R, rscale: _R, p: Int, is_singular: Int,
    watson_u2: _A29, watson_we: _A29, out_r: _Albt, out_i: _Albt,
) -> None:
    """Unified 2D P2M (``is_singular=0``) and List-4 P2L (``is_singular=1``)."""
    p1 = (p + 1) if (has_dip != 0 or is_singular == 0) else p
    kabs, rs_inv, max_r2 = math.hypot(kr, ki), 1.0 / rscale, 0.0
    for gi0 in Fin[_n_grp]:
        tl0 = grp_tgt_loc[gi0]
        cx0, cy0 = float(box_cx[tl0]), float(box_cy[tl0])
        for e0 in csr_segment_for(grp_ptr, gi0):
            for j0 in range(pair_src_start[e0], pair_src_end[e0]):
                dx0, dy0 = float(sx[j0]) - cx0, float(sy[j0]) - cy0
                max_r2 = max(max_r2, dx0 * dx0 + dy0 * dy0)
    work_len = miller_start_order_2d_fn(p1, kabs * math.sqrt(max_r2)) + 4
    f_len, bas_len = p + 3, 2 * p + 3
    s_pos = rs_inv if is_singular == 0 else rscale
    s_neg = rscale if is_singular == 0 else rs_inv
    for gi in Fin[_n_grp]:
        fr = local_scratch((f_len,), _R, init=None)
        fi = local_scratch((f_len,), _R, init=None)
        wr = local_scratch((work_len,), _R, init=None)
        wi = local_scratch((work_len,), _R, init=None)
        bas_r = local_scratch((bas_len,), _R, init=None)
        bas_i = local_scratch((bas_len,), _R, init=None)
        tl = grp_tgt_loc[gi]
        cx, cy = float(box_cx[tl]), float(box_cy[tl])
        for e in csr_segment_for(grp_ptr, gi):
            for j in range(pair_src_start[e], pair_src_end[e]):
                dx = (float(sx[j]) - cx) if is_singular == 0 else (cx - float(sx[j]))
                dy = (float(sy[j]) - cy) if is_singular == 0 else (cy - float(sy[j]))
                r = math.hypot(dx, dy)
                if is_singular != 0 and r == 0.0:
                    continue
                if is_singular == 0:
                    bessel_jn_scaled_complex_2d_sub(
                        p1, kr * r, ki * r, rscale, fr, fi, wr, wi
                    )
                    e_r = dx / r if r > 0.0 else 1.0
                    e_i = -dy / r if r > 0.0 else 0.0
                else:
                    hankel_hn_scaled_2d_sub(
                        p1, kr * r, ki * r, rscale, watson_u2, watson_we,
                        fr, fi, wr,
                    )
                    inv_r = 1.0 / r
                    e_r, e_i = dx * inv_r, dy * inv_r
                _fill_cyl_harmonics_2d_sub(p1, fr, fi, e_r, e_i, bas_r, bas_i)
                if has_chg != 0:
                    cjr, cji = float(cr[j]), float(ci[j])
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        b_idx = (p1 + n_m) if is_singular == 0 else (p1 - n_m)
                        ar, ai = bas_r[b_idx], bas_i[b_idx]
                        out_r[tl, idx] = (
                            float(out_r[tl, idx]) + (cjr * ar - cji * ai)
                        )
                        out_i[tl, idx] = (
                            float(out_i[tl, idx]) + (cjr * ai + cji * ar)
                        )
                if has_dip != 0:
                    pxrj, pxij = float(pxr[j]), float(pxi[j])
                    pyrj, pyij = float(pyr[j]), float(pyi[j])
                    pm_r, pm_i = pxrj + pyij, pxij - pyrj
                    pp_r, pp_i = pxrj - pyij, pxij + pyrj
                    dm_r = 0.5 * (kr * pm_r - ki * pm_i)
                    dm_i = 0.5 * (kr * pm_i + ki * pm_r)
                    dp_r = 0.5 * (kr * pp_r - ki * pp_i)
                    dp_i = 0.5 * (kr * pp_i + ki * pp_r)
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        s1 = s_pos if n_m > 0 else s_neg
                        s2 = s_pos if n_m < 0 else s_neg
                        i_m = (p1 + n_m - 1) if is_singular == 0 else (p1 - n_m + 1)
                        i_p = (p1 + n_m + 1) if is_singular == 0 else (p1 - n_m - 1)
                        a1r, a1i = bas_r[i_m] * s1, bas_i[i_m] * s1
                        a2r, a2i = bas_r[i_p] * s2, bas_i[i_p] * s2
                        out_r[tl, idx] = (
                            float(out_r[tl, idx]) + (dm_r * a1r - dm_i * a1i)
                            - (dp_r * a2r - dp_i * a2i)
                        )
                        out_i[tl, idx] = (
                            float(out_i[tl, idx]) + (dm_r * a1i + dm_i * a1r)
                            - (dp_r * a2i + dp_i * a2r)
                        )


@kernel(non_polyhedral=True)
def eval_cyl_exp_to_tgt_2d_kernel(
    grp_tgt_start: _Agi, grp_tgt_end: _Agi, grp_ptr: _Agpi, pair_src_loc: _Api,
    box_cx: _Alb, box_cy: _Alb, tx: _At, ty: _At,
    kr: _R, ki: _R, rscale: _R, p: Int, pg: Int, is_singular: Int,
    watson_u2: _A29, watson_we: _A29, exp_r: _Albt, exp_i: _Albt,
    pot_r: _At, pot_i: _At, gx_r: _Ag, gx_i: _Ag, gy_r: _Ag, gy_i: _Ag,
) -> None:
    """Unified 2D L2P (``is_singular=0``) and List-3 M2P (``is_singular=1``)."""
    p1 = (p + 1) if pg == 2 else p
    kabs, rs_inv, max_r2 = math.hypot(kr, ki), 1.0 / rscale, 0.0
    for gi0 in Fin[_n_grp]:
        for i0 in range(grp_tgt_start[gi0], grp_tgt_end[gi0]):
            xi0, yi0 = float(tx[i0]), float(ty[i0])
            for e0 in csr_segment_for(grp_ptr, gi0):
                sl0 = pair_src_loc[e0]
                dx0, dy0 = xi0 - float(box_cx[sl0]), yi0 - float(box_cy[sl0])
                max_r2 = max(max_r2, dx0 * dx0 + dy0 * dy0)
    work_len = miller_start_order_2d_fn(p1, kabs * math.sqrt(max_r2)) + 4
    f_len, bas_len = p + 3, 2 * p + 3
    s_pos = rs_inv if is_singular == 0 else rscale
    s_neg = rscale if is_singular == 0 else rs_inv
    for gi in Fin[_n_grp]:
        fr = local_scratch((f_len,), _R, init=None)
        fi = local_scratch((f_len,), _R, init=None)
        wr = local_scratch((work_len,), _R, init=None)
        wi = local_scratch((work_len,), _R, init=None)
        bas_r = local_scratch((bas_len,), _R, init=None)
        bas_i = local_scratch((bas_len,), _R, init=None)
        ts, te = grp_tgt_start[gi], grp_tgt_end[gi]
        if ts >= te:
            continue
        for i in range(ts, te):
            xi, yi = float(tx[i]), float(ty[i])
            ur, ui, gxr, gxi, gyr, gyi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for e in csr_segment_for(grp_ptr, gi):
                sl = pair_src_loc[e]
                dx, dy = xi - float(box_cx[sl]), yi - float(box_cy[sl])
                r = math.hypot(dx, dy)
                if is_singular != 0 and r == 0.0:
                    continue
                if is_singular == 0:
                    bessel_jn_scaled_complex_2d_sub(
                        p1, kr * r, ki * r, rscale, fr, fi, wr, wi
                    )
                else:
                    hankel_hn_scaled_2d_sub(
                        p1, kr * r, ki * r, rscale, watson_u2, watson_we,
                        fr, fi, wr,
                    )
                e_r, e_i = (dx / r if r > 0.0 else 1.0), (dy / r if r > 0.0 else 0.0)
                _fill_cyl_harmonics_2d_sub(p1, fr, fi, e_r, e_i, bas_r, bas_i)
                for idx in range(2 * p + 1):
                    n_m = idx - p
                    cnr, cni = float(exp_r[sl, idx]), float(exp_i[sl, idx])
                    br, bi = bas_r[p1 + n_m], bas_i[p1 + n_m]
                    ur, ui = ur + (cnr * br - cni * bi), ui + (cnr * bi + cni * br)
                if pg == 2:
                    sxr, sxi, syr, syi = 0.0, 0.0, 0.0, 0.0
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        cnr, cni = float(exp_r[sl, idx]), float(exp_i[sl, idx])
                        sm = s_pos if n_m > 0 else s_neg
                        sp = s_pos if n_m < 0 else s_neg
                        bmr, bmi = bas_r[p1 + n_m - 1] * sm, bas_i[p1 + n_m - 1] * sm
                        bpr, bpi = bas_r[p1 + n_m + 1] * sp, bas_i[p1 + n_m + 1] * sp
                        dr, di = bmr - bpr, bmi - bpi
                        sr_v, si_v = bmr + bpr, bmi + bpi
                        sxr = sxr + (cnr * dr - cni * di)
                        sxi = sxi + (cnr * di + cni * dr)
                        syr = syr + (cnr * sr_v - cni * si_v)
                        syi = syi + (cnr * si_v + cni * sr_v)
                    hkr, hki = 0.5 * kr, 0.5 * ki
                    gxr = gxr + (hkr * sxr - hki * sxi)
                    gxi = gxi + (hkr * sxi + hki * sxr)
                    gyr = gyr + (-hki * syr - hkr * syi)
                    gyi = gyi + (-hki * syi + hkr * syr)
            pot_r[i] = float(pot_r[i]) + ur
            pot_i[i] = float(pot_i[i]) + ui
            if pg == 2:
                gx_r[i] = float(gx_r[i]) + gxr
                gx_i[i] = float(gx_i[i]) + gxi
                gy_r[i] = float(gy_r[i]) + gyr
                gy_i[i] = float(gy_i[i]) + gyi


@kernel(non_polyhedral=True)
def build_rokhlin_tables_7_hat_2d_kernel(
    l_ord: Int, h: _R, kr: _R, ki: _R,
    active_orbit: _A[_F[7], _I], base_dx: _A[_F[7], _R], base_dy: _A[_F[7], _R],
    watson_u2: _A29, watson_we: _A29,
    that_r: _A[_F[7], _F[_n_psig], _R], that_i: _A[_F[7], _F[_n_psig], _R],
) -> None:
    """Build Fourier-mode tables ``that[7, P]`` for the 7 canonical ``D4`` orbits."""
    kabs = math.hypot(kr, ki)
    max_work = miller_start_order_2d_fn(l_ord, kabs * h * math.sqrt(18.0)) + 16
    h_len = l_ord + 2
    for o in range(7):
        hr = local_scratch((h_len,), _R, init=None)
        hi = local_scratch((h_len,), _R, init=None)
        work = local_scratch((max_work,), _R, init=None)
        if active_orbit[o] == 0:
            continue
        dx, dy = base_dx[o], base_dy[o]
        d_len, phi0 = h * math.hypot(dx, dy), math.atan2(dy, dx)
        hankel_hn_scaled_2d_sub(
            l_ord, kr * d_len, ki * d_len, 1.0, watson_u2, watson_we, hr, hi, work
        )
        for j in Fin[_n_psig]:
            that_r[o, j] = 0.0
            that_i[o, j] = 0.0
        that_r[o, 0] = hr[0]
        that_i[o, 0] = hi[0]
        c1, s1, cq, sq = math.cos(phi0), math.sin(phi0), 1.0, 0.0
        for q in range(1, l_ord + 1):
            if (q % 256) == 0:
                ang = float(q) * phi0
                cq, sq = math.cos(ang), math.sin(ang)
            else:
                ncq = cq * c1 - sq * s1
                sq = cq * s1 + sq * c1
                cq = ncq
            wr, wi, rot = hr[q], hi[q], q % 4
            if rot == 1:
                wr, wi = -hi[q], hr[q]
            elif rot == 2:
                wr, wi = -hr[q], -hi[q]
            elif rot == 3:
                wr, wi = hi[q], -hr[q]
            that_r[o, q] = wr * cq + wi * sq
            that_i[o, q] = wi * cq - wr * sq
            that_r[o, _n_psig - q] = wr * cq - wi * sq
            that_i[o, _n_psig - q] = wi * cq + wr * sq
