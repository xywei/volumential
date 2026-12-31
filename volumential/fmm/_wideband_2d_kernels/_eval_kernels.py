# SPDX-License-Identifier: MIT
"""Checked dtype-polymorphic Loopty LIR evaluation kernels for 2D wideband FMM.

Supports both ``float64`` (``complex128``) and ``float32`` (``complex64``)
array storage via ``DType('T_e2d', default=Real, kind='floating')``, while
executing cylindrical Hankel/Bessel point recurrences in FP64 scalar registers
for unconditional stability across all wavenumbers and box sizes.
"""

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
    _n_tl,
    _n_ptr,
    _n_l1,
    _n_box,
    _n_src,
    _n_tgt,
    _n_chg,
    _n_dip,
    _n_grad,
    _n_skip,
    _n_lvl_box,
    _n_terms,
    _n_grp,
    _n_gptr,
    _n_pair,
    _n_psig,
    _n_cyl_r,
    _n_cyl_out,
) = dims(
    "n_tl_2d n_ptr_2d n_l1_2d n_box_2d n_src_2d n_tgt_2d n_chg_2d n_dip_2d "
    "n_grad_2d n_skip_2d n_lvl_box_2d n_terms_2d n_grp_2d "
    "n_gptr_2d n_pair_2d n_psig_2d n_cyl_r_2d n_cyl_out_2d"
)

_T_e2d = DType("T_e2d", default=Real, kind="floating")


@kernel(non_polyhedral=True)
def _fill_cyl_harmonics_2d_sub(
    p1: Int,
    fr: Arr[Fin[_n_cyl_r], Real],  # pyright: ignore
    fi: Arr[Fin[_n_cyl_r], Real],  # pyright: ignore
    e_r: Real,
    e_i: Real,
    out_r: Arr[Fin[_n_cyl_out], Real],  # pyright: ignore
    out_i: Arr[Fin[_n_cyl_out], Real],  # pyright: ignore
) -> None:
    """Populate symmetric cylindrical harmonics ``f_{|n|} e^{i n theta}``."""
    out_r[p1] = fr[0]
    out_i[p1] = fi[0]
    er = 1.0
    ei = 0.0
    sgn = -1.0
    for n in range(1, p1 + 1):
        ner = er * e_r - ei * e_i
        nei = er * e_i + ei * e_r
        er = ner
        ei = nei
        out_r[p1 + n] = fr[n] * er - fi[n] * ei
        out_i[p1 + n] = fr[n] * ei + fi[n] * er
        out_r[p1 - n] = sgn * (fr[n] * er + fi[n] * ei)
        out_i[p1 - n] = sgn * (fi[n] * er - fr[n] * ei)
        sgn = -sgn


@kernel(non_polyhedral=True)
def p2p_pair_add_2d_sub(
    dx: Real,
    dy: Real,
    r: Real,
    kr: Real,
    ki: Real,
    is_real_k: Int,
    has_chg: Int,
    cr: Real,
    ci: Real,
    has_dip: Int,
    pxr: Real,
    pxi: Real,
    pyr: Real,
    pyi: Real,
    pg: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    acc6: Arr[Fin[6], Real],  # pyright: ignore
) -> None:
    """Accumulate one 2D Helmholtz charge/dipole pair interaction into ``acc6``."""
    h4 = local_scratch((4,), Real, init=None)
    if is_real_k != 0:
        hankel01_real_pt_2d_sub(kr * r, h4)
    else:
        hankel01_complex_pt_2d_sub(kr * r, ki * r, watson_u2, watson_we, h4)
    h0r = h4[0]
    h0i = h4[1]
    h1r = h4[2]
    h1i = h4[3]
    inv_r = 1.0 / r
    rx = dx * inv_r
    ry = dy * inv_r

    if has_chg != 0:
        acc6[0] = acc6[0] + (cr * h0r - ci * h0i)
        acc6[1] = acc6[1] + (cr * h0i + ci * h0r)
        if pg == 2:
            kh1r = kr * h1r - ki * h1i
            kh1i = kr * h1i + ki * h1r
            f_r = -(cr * kh1r - ci * kh1i)
            f_i = -(cr * kh1i + ci * kh1r)
            acc6[2] = acc6[2] + f_r * rx
            acc6[3] = acc6[3] + f_i * rx
            acc6[4] = acc6[4] + f_r * ry
            acc6[5] = acc6[5] + f_i * ry

    if has_dip != 0:
        kh1r = kr * h1r - ki * h1i
        kh1i = kr * h1i + ki * h1r
        rdpr = rx * pxr + ry * pyr
        rdpi = rx * pxi + ry * pyi
        acc6[0] = acc6[0] + (kh1r * rdpr - kh1i * rdpi)
        acc6[1] = acc6[1] + (kh1r * rdpi + kh1i * rdpr)
        if pg == 2:
            a_r = kh1r * inv_r
            a_i = kh1i * inv_r
            k2r = kr * kr - ki * ki
            k2i = 2.0 * kr * ki
            b_r = (k2r * h0r - k2i * h0i) - 2.0 * a_r
            b_i = (k2r * h0i + k2i * h0r) - 2.0 * a_i
            brdp_r = b_r * rdpr - b_i * rdpi
            brdp_i = b_r * rdpi + b_i * rdpr
            acc6[2] = acc6[2] + (a_r * pxr - a_i * pxi) + brdp_r * rx
            acc6[3] = acc6[3] + (a_r * pxi + a_i * pxr) + brdp_i * rx
            acc6[4] = acc6[4] + (a_r * pyr - a_i * pyi) + brdp_r * ry
            acc6[5] = acc6[5] + (a_r * pyi + a_i * pyr) + brdp_i * ry


@kernel(non_polyhedral=True)
def eval_p2p_list1_2d_kernel(
    tgt_leaf_ids: Arr[Fin[_n_tl], np.int32],  # pyright: ignore
    l1_ptr: Arr[Fin[_n_ptr], np.int32],  # pyright: ignore
    l1_src_boxes: Arr[Fin[_n_l1], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_box], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_box], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_box], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_box], np.int32],  # pyright: ignore
    sx: Arr[Fin[_n_src], _T_e2d],  # pyright: ignore
    sy: Arr[Fin[_n_src], _T_e2d],  # pyright: ignore
    tx: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    ty: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    has_chg: Int,
    cr: Arr[Fin[_n_chg], _T_e2d],  # pyright: ignore
    ci: Arr[Fin[_n_chg], _T_e2d],  # pyright: ignore
    has_dip: Int,
    pxr: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pxi: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pyr: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pyi: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    kr: Real,
    ki: Real,
    same_src_tgt: Int,
    pg: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
) -> None:
    """Near-field List-1 P2P accumulation over CSR leaf adjacency."""
    is_real_k = 1 if (ki == 0.0 and kr > 0.0) else 0
    for li in Fin[_n_tl]:
        tb = tgt_leaf_ids[li]
        ts = tgt_start[tb]
        te = tgt_end[tb]
        if ts >= te:
            continue
        acc6 = local_scratch((6,), Real, init=None)
        for i in range(ts, te):
            xi = float(tx[i])
            yi = float(ty[i])
            for k in range(6):
                acc6[k] = 0.0
            for e in csr_segment_for(l1_ptr, li):
                sb = l1_src_boxes[e]
                check_self = 1 if (same_src_tgt != 0 and sb == tb) else 0
                for j in range(src_start[sb], src_end[sb]):
                    if check_self != 0 and j == i:
                        continue
                    dx = xi - float(sx[j])
                    dy = yi - float(sy[j])
                    r2 = dx * dx + dy * dy
                    if r2 == 0.0:
                        continue
                    p2p_pair_add_2d_sub(
                        dx, dy, math.sqrt(r2), kr, ki, is_real_k,
                        has_chg,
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
    sx: Arr[Fin[_n_src], _T_e2d],  # pyright: ignore
    sy: Arr[Fin[_n_src], _T_e2d],  # pyright: ignore
    tx: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    ty: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    has_self_skip: Int,
    self_skip_idx: Arr[Fin[_n_skip], np.int32],  # pyright: ignore
    has_chg: Int,
    cr: Arr[Fin[_n_chg], _T_e2d],  # pyright: ignore
    ci: Arr[Fin[_n_chg], _T_e2d],  # pyright: ignore
    has_dip: Int,
    pxr: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pxi: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pyr: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pyi: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    kr: Real,
    ki: Real,
    pg: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
) -> None:
    """Direct :math:`O(N_{\\mathrm{eval}} N_{\\mathrm{src}})` 2D Helmholtz sum."""
    is_real_k = 1 if (ki == 0.0 and kr > 0.0) else 0
    for i in Fin[_n_tgt]:
        xi = float(tx[i])
        yi = float(ty[i])
        skip_j = int(self_skip_idx[i]) if has_self_skip != 0 else -1
        acc6 = local_scratch((6,), Real, init=None)
        for k in range(6):
            acc6[k] = 0.0
        for j in Fin[_n_src]:
            if j == skip_j:
                continue
            dx = xi - float(sx[j])
            dy = yi - float(sy[j])
            r2 = dx * dx + dy * dy
            if r2 == 0.0:
                continue
            p2p_pair_add_2d_sub(
                dx, dy, math.sqrt(r2), kr, ki, is_real_k,
                has_chg,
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
    grp_tgt_loc: Arr[Fin[_n_grp], np.int32],  # pyright: ignore
    grp_ptr: Arr[Fin[_n_gptr], np.int32],  # pyright: ignore
    pair_src_start: Arr[Fin[_n_pair], np.int32],  # pyright: ignore
    pair_src_end: Arr[Fin[_n_pair], np.int32],  # pyright: ignore
    box_cx: Arr[Fin[_n_lvl_box], _T_e2d],  # pyright: ignore
    box_cy: Arr[Fin[_n_lvl_box], _T_e2d],  # pyright: ignore
    sx: Arr[Fin[_n_src], _T_e2d],  # pyright: ignore
    sy: Arr[Fin[_n_src], _T_e2d],  # pyright: ignore
    has_chg: Int,
    cr: Arr[Fin[_n_chg], _T_e2d],  # pyright: ignore
    ci: Arr[Fin[_n_chg], _T_e2d],  # pyright: ignore
    has_dip: Int,
    pxr: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pxi: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pyr: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    pyi: Arr[Fin[_n_dip], _T_e2d],  # pyright: ignore
    kr: Real,
    ki: Real,
    rscale: Real,
    p: Int,
    is_singular: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    out_r: Arr[Fin[_n_lvl_box], Fin[_n_terms], _T_e2d],  # pyright: ignore
    out_i: Arr[Fin[_n_lvl_box], Fin[_n_terms], _T_e2d],  # pyright: ignore
) -> None:
    """Unified 2D P2M (``is_singular=0``) and List-4 P2L (``is_singular=1``)."""
    p1 = (p + 1) if (has_dip != 0 or is_singular == 0) else p
    kabs = math.hypot(kr, ki)
    rs_inv = 1.0 / rscale
    max_r2 = 0.0
    for gi0 in Fin[_n_grp]:
        tl0 = grp_tgt_loc[gi0]
        cx0 = float(box_cx[tl0])
        cy0 = float(box_cy[tl0])
        for e0 in csr_segment_for(grp_ptr, gi0):
            for j0 in range(pair_src_start[e0], pair_src_end[e0]):
                dx0 = float(sx[j0]) - cx0
                dy0 = float(sy[j0]) - cy0
                max_r2 = max(max_r2, dx0 * dx0 + dy0 * dy0)
    work_len = miller_start_order_2d_fn(p1, kabs * math.sqrt(max_r2)) + 4
    f_len = p + 3
    bas_len = 2 * p + 3

    for gi in Fin[_n_grp]:
        fr = local_scratch((f_len,), Real, init=None)
        fi = local_scratch((f_len,), Real, init=None)
        wr = local_scratch((work_len,), Real, init=None)
        wi = local_scratch((work_len,), Real, init=None)
        bas_r = local_scratch((bas_len,), Real, init=None)
        bas_i = local_scratch((bas_len,), Real, init=None)

        tl = grp_tgt_loc[gi]
        cx = float(box_cx[tl])
        cy = float(box_cy[tl])
        for e in csr_segment_for(grp_ptr, gi):
            for j in range(pair_src_start[e], pair_src_end[e]):
                if is_singular == 0:
                    dx = float(sx[j]) - cx
                    dy = float(sy[j]) - cy
                else:
                    dx = cx - float(sx[j])
                    dy = cy - float(sy[j])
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
                        p1, kr * r, ki * r, rscale, watson_u2, watson_we, fr, fi, wr
                    )
                    inv_r = 1.0 / r
                    e_r = dx * inv_r
                    e_i = dy * inv_r
                _fill_cyl_harmonics_2d_sub(p1, fr, fi, e_r, e_i, bas_r, bas_i)

                if has_chg != 0:
                    cjr = float(cr[j])
                    cji = float(ci[j])
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        b_idx = (p1 + n_m) if is_singular == 0 else (p1 - n_m)
                        ar = bas_r[b_idx]
                        ai = bas_i[b_idx]
                        out_r[tl, idx] = float(out_r[tl, idx]) + (
                            cjr * ar - cji * ai
                        )
                        out_i[tl, idx] = float(out_i[tl, idx]) + (
                            cjr * ai + cji * ar
                        )
                if has_dip != 0:
                    pxrj = float(pxr[j])
                    pxij = float(pxi[j])
                    pyrj = float(pyr[j])
                    pyij = float(pyi[j])
                    pm_r = pxrj + pyij
                    pm_i = pxij - pyrj
                    pp_r = pxrj - pyij
                    pp_i = pxij + pyrj
                    dm_r = 0.5 * (kr * pm_r - ki * pm_i)
                    dm_i = 0.5 * (kr * pm_i + ki * pm_r)
                    dp_r = 0.5 * (kr * pp_r - ki * pp_i)
                    dp_i = 0.5 * (kr * pp_i + ki * pp_r)
                    s_pos = rs_inv if is_singular == 0 else rscale
                    s_neg = rscale if is_singular == 0 else rs_inv
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        s1 = s_pos if n_m > 0 else s_neg
                        s2 = s_pos if n_m < 0 else s_neg
                        i_m = (p1 + n_m - 1) if is_singular == 0 else (p1 - n_m + 1)
                        i_p = (p1 + n_m + 1) if is_singular == 0 else (p1 - n_m - 1)
                        a1r = bas_r[i_m] * s1
                        a1i = bas_i[i_m] * s1
                        a2r = bas_r[i_p] * s2
                        a2i = bas_i[i_p] * s2
                        out_r[tl, idx] = (
                            float(out_r[tl, idx])
                            + (dm_r * a1r - dm_i * a1i)
                            - (dp_r * a2r - dp_i * a2i)
                        )
                        out_i[tl, idx] = (
                            float(out_i[tl, idx])
                            + (dm_r * a1i + dm_i * a1r)
                            - (dp_r * a2i + dp_i * a2r)
                        )


@kernel(non_polyhedral=True)
def eval_cyl_exp_to_tgt_2d_kernel(
    grp_tgt_start: Arr[Fin[_n_grp], np.int32],  # pyright: ignore
    grp_tgt_end: Arr[Fin[_n_grp], np.int32],  # pyright: ignore
    grp_ptr: Arr[Fin[_n_gptr], np.int32],  # pyright: ignore
    pair_src_loc: Arr[Fin[_n_pair], np.int32],  # pyright: ignore
    box_cx: Arr[Fin[_n_lvl_box], _T_e2d],  # pyright: ignore
    box_cy: Arr[Fin[_n_lvl_box], _T_e2d],  # pyright: ignore
    tx: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    ty: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    kr: Real,
    ki: Real,
    rscale: Real,
    p: Int,
    pg: Int,
    is_singular: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    exp_r: Arr[Fin[_n_lvl_box], Fin[_n_terms], _T_e2d],  # pyright: ignore
    exp_i: Arr[Fin[_n_lvl_box], Fin[_n_terms], _T_e2d],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt], _T_e2d],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad], _T_e2d],  # pyright: ignore
) -> None:
    """Unified 2D L2P (``is_singular=0``) and List-3 M2P (``is_singular=1``)."""
    p1 = (p + 1) if pg == 2 else p
    kabs = math.hypot(kr, ki)
    rs_inv = 1.0 / rscale
    max_r2 = 0.0
    for gi0 in Fin[_n_grp]:
        for i0 in range(grp_tgt_start[gi0], grp_tgt_end[gi0]):
            xi0 = float(tx[i0])
            yi0 = float(ty[i0])
            for e0 in csr_segment_for(grp_ptr, gi0):
                sl0 = pair_src_loc[e0]
                dx0 = xi0 - float(box_cx[sl0])
                dy0 = yi0 - float(box_cy[sl0])
                max_r2 = max(max_r2, dx0 * dx0 + dy0 * dy0)
    work_len = miller_start_order_2d_fn(p1, kabs * math.sqrt(max_r2)) + 4
    f_len = p + 3
    bas_len = 2 * p + 3
    s_pos = rs_inv if is_singular == 0 else rscale
    s_neg = rscale if is_singular == 0 else rs_inv

    for gi in Fin[_n_grp]:
        fr = local_scratch((f_len,), Real, init=None)
        fi = local_scratch((f_len,), Real, init=None)
        wr = local_scratch((work_len,), Real, init=None)
        wi = local_scratch((work_len,), Real, init=None)
        bas_r = local_scratch((bas_len,), Real, init=None)
        bas_i = local_scratch((bas_len,), Real, init=None)

        ts = grp_tgt_start[gi]
        te = grp_tgt_end[gi]
        if ts >= te:
            continue
        for i in range(ts, te):
            xi = float(tx[i])
            yi = float(ty[i])
            ur = 0.0
            ui = 0.0
            gxr = 0.0
            gxi = 0.0
            gyr = 0.0
            gyi = 0.0
            for e in csr_segment_for(grp_ptr, gi):
                sl = pair_src_loc[e]
                dx = xi - float(box_cx[sl])
                dy = yi - float(box_cy[sl])
                r = math.hypot(dx, dy)
                if is_singular != 0 and r == 0.0:
                    continue
                if is_singular == 0:
                    bessel_jn_scaled_complex_2d_sub(
                        p1, kr * r, ki * r, rscale, fr, fi, wr, wi
                    )
                else:
                    hankel_hn_scaled_2d_sub(
                        p1, kr * r, ki * r, rscale, watson_u2, watson_we, fr, fi, wr
                    )
                e_r = dx / r if r > 0.0 else 1.0
                e_i = dy / r if r > 0.0 else 0.0
                _fill_cyl_harmonics_2d_sub(p1, fr, fi, e_r, e_i, bas_r, bas_i)
                for idx in range(2 * p + 1):
                    n_m = idx - p
                    cnr = float(exp_r[sl, idx])
                    cni = float(exp_i[sl, idx])
                    br = bas_r[p1 + n_m]
                    bi = bas_i[p1 + n_m]
                    ur = ur + (cnr * br - cni * bi)
                    ui = ui + (cnr * bi + cni * br)
                if pg == 2:
                    sxr = 0.0
                    sxi = 0.0
                    syr = 0.0
                    syi = 0.0
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        cnr = float(exp_r[sl, idx])
                        cni = float(exp_i[sl, idx])
                        sm = s_pos if n_m > 0 else s_neg
                        sp = s_pos if n_m < 0 else s_neg
                        bmr = bas_r[p1 + n_m - 1] * sm
                        bmi = bas_i[p1 + n_m - 1] * sm
                        bpr = bas_r[p1 + n_m + 1] * sp
                        bpi = bas_i[p1 + n_m + 1] * sp
                        dr = bmr - bpr
                        di = bmi - bpi
                        sr_v = bmr + bpr
                        si_v = bmi + bpi
                        sxr = sxr + (cnr * dr - cni * di)
                        sxi = sxi + (cnr * di + cni * dr)
                        syr = syr + (cnr * sr_v - cni * si_v)
                        syi = syi + (cnr * si_v + cni * sr_v)
                    hkr = 0.5 * kr
                    hki = 0.5 * ki
                    gxr = gxr + (hkr * sxr - hki * sxi)
                    gxi = gxi + (hkr * sxi + hki * sxr)
                    gyr = gyr + ((-hki) * syr - hkr * syi)
                    gyi = gyi + ((-hki) * syi + hkr * syr)
            pot_r[i] = float(pot_r[i]) + ur
            pot_i[i] = float(pot_i[i]) + ui
            if pg == 2:
                gx_r[i] = float(gx_r[i]) + gxr
                gx_i[i] = float(gx_i[i]) + gxi
                gy_r[i] = float(gy_r[i]) + gyr
                gy_i[i] = float(gy_i[i]) + gyi


@kernel(non_polyhedral=True)
def build_rokhlin_tables_7_hat_2d_kernel(
    l_ord: Int,
    h: Real,
    kr: Real,
    ki: Real,
    active_orbit: Arr[Fin[7], np.int32],  # pyright: ignore
    base_dx: Arr[Fin[7], Real],  # pyright: ignore
    base_dy: Arr[Fin[7], Real],  # pyright: ignore
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    that_r: Arr[Fin[7], Fin[_n_psig], Real],  # pyright: ignore
    that_i: Arr[Fin[7], Fin[_n_psig], Real],  # pyright: ignore
) -> None:
    """Build Fourier-mode tables ``that[7, P]`` for the 7 canonical ``D4`` orbits."""
    kabs = math.hypot(kr, ki)
    max_work = miller_start_order_2d_fn(l_ord, kabs * h * math.sqrt(18.0)) + 16
    h_len = l_ord + 2

    for o in range(7):
        hr = local_scratch((h_len,), Real, init=None)
        hi = local_scratch((h_len,), Real, init=None)
        work = local_scratch((max_work,), Real, init=None)
        if active_orbit[o] == 0:
            continue
        dx = base_dx[o]
        dy = base_dy[o]
        d_len = h * math.hypot(dx, dy)
        phi0 = math.atan2(dy, dx)
        hankel_hn_scaled_2d_sub(
            l_ord, kr * d_len, ki * d_len, 1.0, watson_u2, watson_we, hr, hi, work
        )
        for j in Fin[_n_psig]:
            that_r[o, j] = 0.0
            that_i[o, j] = 0.0
        that_r[o, 0] = hr[0]
        that_i[o, 0] = hi[0]

        c1 = math.cos(phi0)
        s1 = math.sin(phi0)
        cq = 1.0
        sq = 0.0
        for q in range(1, l_ord + 1):
            if (q % 256) == 0:
                ang = float(q) * phi0
                cq = math.cos(ang)
                sq = math.sin(ang)
            else:
                ncq = cq * c1 - sq * s1
                nsq = cq * s1 + sq * c1
                cq = ncq
                sq = nsq
            hqr = hr[q]
            hqi = hi[q]
            wr = hqr
            wi = hqi
            rot = q % 4
            if rot == 1:
                wr = -hqi
                wi = hqr
            elif rot == 2:
                wr = -hqr
                wi = -hqi
            elif rot == 3:
                wr = hqi
                wi = -hqr
            that_r[o, q] = wr * cq + wi * sq
            that_i[o, q] = wi * cq - wr * sq
            that_r[o, _n_psig - q] = wr * cq - wi * sq
            that_i[o, _n_psig - q] = wi * cq + wr * sq
