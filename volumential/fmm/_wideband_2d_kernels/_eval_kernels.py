# SPDX-License-Identifier: MIT
"""Checked Loopty LIR evaluation and table kernels for 2D wideband Helmholtz FMM.

Migrates all 7 non-polyhedral evaluation/table C99 kernels (``eval_p2p_list1``,
``eval_direct``, ``eval_p2m_level``, ``eval_l2p_level``,
``eval_list3_m2p_grouped``, ``eval_list4_p2l_grouped``, and the Hankel/Fourier
stage of ``build_rokhlin_tables_7``) onto checked ``@kernel(non_polyhedral=True)``
kernels with thread-private ``local_scratch`` and ``csr_segment_for``.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Fin, Int, Real, csr_segment_for, dims, kernel, local_scratch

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
    _n_leaves,
    _n_lvl_box,
    _n_terms,
    _n_grp,
    _n_gptr,
    _n_pair,
    _n_psig,
) = dims(
    "n_tl_2d n_ptr_2d n_l1_2d n_box_2d n_src_2d n_tgt_2d n_chg_2d n_dip_2d "
    "n_grad_2d n_skip_2d n_leaves_2d n_lvl_box_2d n_terms_2d n_grp_2d "
    "n_gptr_2d n_pair_2d n_psig_2d"
)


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
    sx: Arr[Fin[_n_src], Real],  # pyright: ignore
    sy: Arr[Fin[_n_src], Real],  # pyright: ignore
    tx: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    ty: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    has_chg: Int,
    cr: Arr[Fin[_n_chg], Real],  # pyright: ignore
    ci: Arr[Fin[_n_chg], Real],  # pyright: ignore
    has_dip: Int,
    pxr: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pxi: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pyr: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pyi: Arr[Fin[_n_dip], Real],  # pyright: ignore
    kr: Real,
    ki: Real,
    same_src_tgt: Int,
    pg: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad], Real],  # pyright: ignore
) -> None:
    """Near-field List-1 P2P accumulation over CSR leaf adjacency."""
    is_real_k = 1 if (ki == 0.0 and kr > 0.0) else 0
    fast_real_chg = (
        1
        if (is_real_k != 0 and has_chg != 0 and has_dip == 0 and pg == 1)
        else 0
    )

    for li in Fin[_n_tl]:
        tb = tgt_leaf_ids[li]
        ts = tgt_start[tb]
        te = tgt_end[tb]
        if ts >= te:
            continue
        if fast_real_chg != 0:
            h4 = local_scratch((4,), Real, init=None)
            for i in range(ts, te):
                xi = tx[i]
                yi = ty[i]
                ur = 0.0
                ui = 0.0
                for e in csr_segment_for(l1_ptr, li):
                    sb = l1_src_boxes[e]
                    ss = src_start[sb]
                    se = src_end[sb]
                    check_self = 1 if (same_src_tgt != 0 and sb == tb) else 0
                    for j in range(ss, se):
                        if check_self != 0 and j == i:
                            continue
                        dx = xi - sx[j]
                        dy = yi - sy[j]
                        r2 = dx * dx + dy * dy
                        if r2 == 0.0:
                            continue
                        r = math.sqrt(r2)
                        hankel01_real_pt_2d_sub(kr * r, h4)
                        cjr = cr[j]
                        cji = ci[j]
                        ur = ur + (cjr * h4[0] - cji * h4[1])
                        ui = ui + (cjr * h4[1] + cji * h4[0])
                pot_r[i] = pot_r[i] + ur
                pot_i[i] = pot_i[i] + ui
        else:
            acc6 = local_scratch((6,), Real, init=None)
            for i in range(ts, te):
                xi = tx[i]
                yi = ty[i]
                for k in range(6):
                    acc6[k] = 0.0
                for e in csr_segment_for(l1_ptr, li):
                    sb = l1_src_boxes[e]
                    ss = src_start[sb]
                    se = src_end[sb]
                    check_self = 1 if (same_src_tgt != 0 and sb == tb) else 0
                    for j in range(ss, se):
                        if check_self != 0 and j == i:
                            continue
                        dx = xi - sx[j]
                        dy = yi - sy[j]
                        r2 = dx * dx + dy * dy
                        if r2 == 0.0:
                            continue
                        r = math.sqrt(r2)
                        cjr = 0.0
                        cji = 0.0
                        if has_chg != 0:
                            cjr = cr[j]
                            cji = ci[j]
                        dpxr = 0.0
                        dpxi = 0.0
                        dpyr = 0.0
                        dpyi = 0.0
                        if has_dip != 0:
                            dpxr = pxr[j]
                            dpxi = pxi[j]
                            dpyr = pyr[j]
                            dpyi = pyi[j]
                        p2p_pair_add_2d_sub(
                            dx,
                            dy,
                            r,
                            kr,
                            ki,
                            is_real_k,
                            has_chg,
                            cjr,
                            cji,
                            has_dip,
                            dpxr,
                            dpxi,
                            dpyr,
                            dpyi,
                            pg,
                            watson_u2,
                            watson_we,
                            acc6,
                        )
                pot_r[i] = pot_r[i] + acc6[0]
                pot_i[i] = pot_i[i] + acc6[1]
                if pg == 2:
                    gx_r[i] = gx_r[i] + acc6[2]
                    gx_i[i] = gx_i[i] + acc6[3]
                    gy_r[i] = gy_r[i] + acc6[4]
                    gy_i[i] = gy_i[i] + acc6[5]


@kernel(non_polyhedral=True)
def eval_direct_2d_kernel(
    sx: Arr[Fin[_n_src], Real],  # pyright: ignore
    sy: Arr[Fin[_n_src], Real],  # pyright: ignore
    tx: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    ty: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    has_self_skip: Int,
    self_skip_idx: Arr[Fin[_n_skip], np.int32],  # pyright: ignore
    has_chg: Int,
    cr: Arr[Fin[_n_chg], Real],  # pyright: ignore
    ci: Arr[Fin[_n_chg], Real],  # pyright: ignore
    has_dip: Int,
    pxr: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pxi: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pyr: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pyi: Arr[Fin[_n_dip], Real],  # pyright: ignore
    kr: Real,
    ki: Real,
    pg: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad], Real],  # pyright: ignore
) -> None:
    """Direct :math:`O(N_{\\mathrm{eval}} N_{\\mathrm{src}})` 2D Helmholtz sum."""
    is_real_k = 1 if (ki == 0.0 and kr > 0.0) else 0
    fast_real_chg = (
        1
        if (is_real_k != 0 and has_chg != 0 and has_dip == 0 and pg == 1)
        else 0
    )

    for i in Fin[_n_tgt]:
        xi = tx[i]
        yi = ty[i]
        skip_j = -1
        if has_self_skip != 0:
            skip_j = int(self_skip_idx[i])
        if fast_real_chg != 0:
            h4 = local_scratch((4,), Real, init=None)
            ur = 0.0
            ui = 0.0
            for j in Fin[_n_src]:
                if j == skip_j:
                    continue
                dx = xi - sx[j]
                dy = yi - sy[j]
                r2 = dx * dx + dy * dy
                if r2 == 0.0:
                    continue
                r = math.sqrt(r2)
                hankel01_real_pt_2d_sub(kr * r, h4)
                cjr = cr[j]
                cji = ci[j]
                ur = ur + (cjr * h4[0] - cji * h4[1])
                ui = ui + (cjr * h4[1] + cji * h4[0])
            pot_r[i] = ur
            pot_i[i] = ui
        else:
            acc6 = local_scratch((6,), Real, init=None)
            for k in range(6):
                acc6[k] = 0.0
            for j in Fin[_n_src]:
                if j == skip_j:
                    continue
                dx = xi - sx[j]
                dy = yi - sy[j]
                r2 = dx * dx + dy * dy
                if r2 == 0.0:
                    continue
                r = math.sqrt(r2)
                cjr = 0.0
                cji = 0.0
                if has_chg != 0:
                    cjr = cr[j]
                    cji = ci[j]
                dpxr = 0.0
                dpxi = 0.0
                dpyr = 0.0
                dpyi = 0.0
                if has_dip != 0:
                    dpxr = pxr[j]
                    dpxi = pxi[j]
                    dpyr = pyr[j]
                    dpyi = pyi[j]
                p2p_pair_add_2d_sub(
                    dx,
                    dy,
                    r,
                    kr,
                    ki,
                    is_real_k,
                    has_chg,
                    cjr,
                    cji,
                    has_dip,
                    dpxr,
                    dpxi,
                    dpyr,
                    dpyi,
                    pg,
                    watson_u2,
                    watson_we,
                    acc6,
                )
            pot_r[i] = acc6[0]
            pot_i[i] = acc6[1]
            if pg == 2:
                gx_r[i] = acc6[2]
                gx_i[i] = acc6[3]
                gy_r[i] = acc6[4]
                gy_i[i] = acc6[5]


@kernel(non_polyhedral=True)
def eval_p2m_level_2d_kernel(
    leaf_local_idx: Arr[Fin[_n_leaves], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_leaves], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_leaves], np.int32],  # pyright: ignore
    box_cx: Arr[Fin[_n_leaves], Real],  # pyright: ignore
    box_cy: Arr[Fin[_n_leaves], Real],  # pyright: ignore
    sx: Arr[Fin[_n_src], Real],  # pyright: ignore
    sy: Arr[Fin[_n_src], Real],  # pyright: ignore
    has_chg: Int,
    cr: Arr[Fin[_n_chg], Real],  # pyright: ignore
    ci: Arr[Fin[_n_chg], Real],  # pyright: ignore
    has_dip: Int,
    pxr: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pxi: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pyr: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pyi: Arr[Fin[_n_dip], Real],  # pyright: ignore
    kr: Real,
    ki: Real,
    rscale: Real,
    p: Int,
    m_r: Arr[Fin[_n_lvl_box], Fin[_n_terms], Real],  # pyright: ignore
    m_i: Arr[Fin[_n_lvl_box], Fin[_n_terms], Real],  # pyright: ignore
) -> None:
    """Level P2M into compact scaled multipoles ``M_tilde`` with hoisted scratch."""
    p1 = p + 1
    kabs = math.hypot(kr, ki)
    rs_inv = 1.0 / rscale
    max_r2 = 0.0
    for li0 in Fin[_n_leaves]:
        cx0 = box_cx[li0]
        cy0 = box_cy[li0]
        for j0 in range(src_start[li0], src_end[li0]):
            dx0 = sx[j0] - cx0
            dy0 = sy[j0] - cy0
            r20 = dx0 * dx0 + dy0 * dy0
            max_r2 = max(max_r2, r20)
    work_len = miller_start_order_2d_fn(p1, kabs * math.sqrt(max_r2)) + 4
    j_len = p1 + 2
    psi_len = 2 * p1 + 1

    for li in Fin[_n_leaves]:
        jr = local_scratch((j_len,), Real, init=None)
        ji = local_scratch((j_len,), Real, init=None)
        wr = local_scratch((work_len,), Real, init=None)
        wi = local_scratch((work_len,), Real, init=None)
        psi_r = local_scratch((psi_len,), Real, init=None)
        psi_i = local_scratch((psi_len,), Real, init=None)

        b_loc = leaf_local_idx[li]
        ss = src_start[li]
        se = src_end[li]
        if ss >= se:
            continue
        cx = box_cx[li]
        cy = box_cy[li]

        for j in range(ss, se):
            dx = sx[j] - cx
            dy = sy[j] - cy
            r = math.hypot(dx, dy)
            bessel_jn_scaled_complex_2d_sub(
                p1, kr * r, ki * r, rscale, jr, ji, wr, wi
            )
            emr = 1.0
            emi = 0.0
            if r > 0.0:
                inv_r = 1.0 / r
                emr = dx * inv_r
                emi = -dy * inv_r
            psi_r[p1] = jr[0]
            psi_i[p1] = ji[0]
            er = 1.0
            ei = 0.0
            sgn = -1.0
            for n in range(1, p1 + 1):
                ner = er * emr - ei * emi
                nei = er * emi + ei * emr
                er = ner
                ei = nei
                psi_r[p1 + n] = jr[n] * er - ji[n] * ei
                psi_i[p1 + n] = jr[n] * ei + ji[n] * er
                psi_r[p1 - n] = sgn * (jr[n] * er + ji[n] * ei)
                psi_i[p1 - n] = sgn * (ji[n] * er - jr[n] * ei)
                sgn = -sgn

            if has_chg != 0:
                cjr = cr[j]
                cji = ci[j]
                for idx in range(2 * p + 1):
                    n_m = idx - p
                    pr = psi_r[p1 + n_m]
                    pi_v = psi_i[p1 + n_m]
                    m_r[b_loc, idx] = m_r[b_loc, idx] + (cjr * pr - cji * pi_v)
                    m_i[b_loc, idx] = m_i[b_loc, idx] + (cjr * pi_v + cji * pr)

            if has_dip != 0:
                pm_r = pxr[j] + pyi[j]
                pm_i = pxi[j] - pyr[j]
                pp_r = pxr[j] - pyi[j]
                pp_i = pxi[j] + pyr[j]
                dm_r = 0.5 * (kr * pm_r - ki * pm_i)
                dm_i = 0.5 * (kr * pm_i + ki * pm_r)
                dp_r = 0.5 * (kr * pp_r - ki * pp_i)
                dp_i = 0.5 * (kr * pp_i + ki * pp_r)
                for idx in range(2 * p + 1):
                    n_m = idx - p
                    scale_m = rs_inv if n_m > 0 else rscale
                    scale_p = rs_inv if n_m < 0 else rscale
                    am_r = psi_r[p1 + n_m - 1] * scale_m
                    am_i = psi_i[p1 + n_m - 1] * scale_m
                    ap_r = psi_r[p1 + n_m + 1] * scale_p
                    ap_i = psi_i[p1 + n_m + 1] * scale_p
                    m_r[b_loc, idx] = (
                        m_r[b_loc, idx]
                        + (dm_r * am_r - dm_i * am_i)
                        - (dp_r * ap_r - dp_i * ap_i)
                    )
                    m_i[b_loc, idx] = (
                        m_i[b_loc, idx]
                        + (dm_r * am_i + dm_i * am_r)
                        - (dp_r * ap_i + dp_i * ap_r)
                    )


@kernel(non_polyhedral=True)
def eval_l2p_level_2d_kernel(
    leaf_local_idx: Arr[Fin[_n_leaves], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_leaves], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_leaves], np.int32],  # pyright: ignore
    box_cx: Arr[Fin[_n_leaves], Real],  # pyright: ignore
    box_cy: Arr[Fin[_n_leaves], Real],  # pyright: ignore
    tx: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    ty: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    kr: Real,
    ki: Real,
    rscale: Real,
    p: Int,
    pg: Int,
    l_r: Arr[Fin[_n_lvl_box], Fin[_n_terms], Real],  # pyright: ignore
    l_i: Arr[Fin[_n_lvl_box], Fin[_n_terms], Real],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad], Real],  # pyright: ignore
) -> None:
    """Level L2P evaluation from scaled local expansions ``L_tilde``."""
    p1 = (p + 1) if pg == 2 else p
    kabs = math.hypot(kr, ki)
    rs_inv = 1.0 / rscale
    max_r2 = 0.0
    for li0 in Fin[_n_leaves]:
        cx0 = box_cx[li0]
        cy0 = box_cy[li0]
        for i0 in range(tgt_start[li0], tgt_end[li0]):
            dx0 = tx[i0] - cx0
            dy0 = ty[i0] - cy0
            r20 = dx0 * dx0 + dy0 * dy0
            max_r2 = max(max_r2, r20)
    work_len = miller_start_order_2d_fn(p1, kabs * math.sqrt(max_r2)) + 4
    j_len = p + 3
    phi_len = 2 * p + 3

    for li in Fin[_n_leaves]:
        jr = local_scratch((j_len,), Real, init=None)
        ji = local_scratch((j_len,), Real, init=None)
        wr = local_scratch((work_len,), Real, init=None)
        wi = local_scratch((work_len,), Real, init=None)
        phi_r = local_scratch((phi_len,), Real, init=None)
        phi_i = local_scratch((phi_len,), Real, init=None)

        b_loc = leaf_local_idx[li]
        ts = tgt_start[li]
        te = tgt_end[li]
        if ts >= te:
            continue
        cx = box_cx[li]
        cy = box_cy[li]

        for i in range(ts, te):
            dx = tx[i] - cx
            dy = ty[i] - cy
            r = math.hypot(dx, dy)
            bessel_jn_scaled_complex_2d_sub(
                p1, kr * r, ki * r, rscale, jr, ji, wr, wi
            )
            epr = 1.0
            epi = 0.0
            if r > 0.0:
                inv_r = 1.0 / r
                epr = dx * inv_r
                epi = dy * inv_r
            phi_r[p1] = jr[0]
            phi_i[p1] = ji[0]
            er = 1.0
            ei = 0.0
            sgn = -1.0
            for n in range(1, p1 + 1):
                ner = er * epr - ei * epi
                nei = er * epi + ei * epr
                er = ner
                ei = nei
                phi_r[p1 + n] = jr[n] * er - ji[n] * ei
                phi_i[p1 + n] = jr[n] * ei + ji[n] * er
                phi_r[p1 - n] = sgn * (jr[n] * er + ji[n] * ei)
                phi_i[p1 - n] = sgn * (ji[n] * er - jr[n] * ei)
                sgn = -sgn

            ur = 0.0
            ui = 0.0
            for idx in range(2 * p + 1):
                n_m = idx - p
                lnr = l_r[b_loc, idx]
                lni = l_i[b_loc, idx]
                pr = phi_r[p1 + n_m]
                pi_v = phi_i[p1 + n_m]
                ur = ur + (lnr * pr - lni * pi_v)
                ui = ui + (lnr * pi_v + lni * pr)
            pot_r[i] = pot_r[i] + ur
            pot_i[i] = pot_i[i] + ui

            if pg == 2:
                sxr = 0.0
                sxi = 0.0
                syr = 0.0
                syi = 0.0
                for idx in range(2 * p + 1):
                    n_m = idx - p
                    lnr = l_r[b_loc, idx]
                    lni = l_i[b_loc, idx]
                    sm = rs_inv if n_m > 0 else rscale
                    sp = rs_inv if n_m < 0 else rscale
                    pmr = phi_r[p1 + n_m - 1] * sm
                    pmi = phi_i[p1 + n_m - 1] * sm
                    ppr = phi_r[p1 + n_m + 1] * sp
                    ppi = phi_i[p1 + n_m + 1] * sp
                    dr = pmr - ppr
                    di = pmi - ppi
                    sr_v = pmr + ppr
                    si_v = pmi + ppi
                    sxr = sxr + (lnr * dr - lni * di)
                    sxi = sxi + (lnr * di + lni * dr)
                    syr = syr + (lnr * sr_v - lni * si_v)
                    syi = syi + (lnr * si_v + lni * sr_v)
                hkr = 0.5 * kr
                hki = 0.5 * ki
                gx_r[i] = gx_r[i] + (hkr * sxr - hki * sxi)
                gx_i[i] = gx_i[i] + (hkr * sxi + hki * sxr)
                ikr = -hki
                iki = hkr
                gy_r[i] = gy_r[i] + (ikr * syr - iki * syi)
                gy_i[i] = gy_i[i] + (ikr * syi + iki * syr)


@kernel(non_polyhedral=True)
def eval_list3_m2p_grouped_2d_kernel(
    grp_tgt_start: Arr[Fin[_n_grp], np.int32],  # pyright: ignore
    grp_tgt_end: Arr[Fin[_n_grp], np.int32],  # pyright: ignore
    grp_ptr: Arr[Fin[_n_gptr], np.int32],  # pyright: ignore
    pair_src_loc: Arr[Fin[_n_pair], np.int32],  # pyright: ignore
    src_cx: Arr[Fin[_n_lvl_box], Real],  # pyright: ignore
    src_cy: Arr[Fin[_n_lvl_box], Real],  # pyright: ignore
    tx: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    ty: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    kr: Real,
    ki: Real,
    rscale: Real,
    p: Int,
    pg: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    m_r: Arr[Fin[_n_lvl_box], Fin[_n_terms], Real],  # pyright: ignore
    m_i: Arr[Fin[_n_lvl_box], Fin[_n_terms], Real],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt], Real],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad], Real],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad], Real],  # pyright: ignore
) -> None:
    """List-3 M2P evaluation of source multipoles ``M_tilde`` at grouped leaves."""
    p1 = (p + 1) if pg == 2 else p
    kabs = math.hypot(kr, ki)
    rs_inv = 1.0 / rscale
    max_r2 = 0.0
    for gi0 in Fin[_n_grp]:
        ts0 = grp_tgt_start[gi0]
        te0 = grp_tgt_end[gi0]
        for i0 in range(ts0, te0):
            xi0 = tx[i0]
            yi0 = ty[i0]
            for e0 in csr_segment_for(grp_ptr, gi0):
                sl0 = pair_src_loc[e0]
                dx0 = xi0 - src_cx[sl0]
                dy0 = yi0 - src_cy[sl0]
                r20 = dx0 * dx0 + dy0 * dy0
                max_r2 = max(max_r2, r20)
    work_len = miller_start_order_2d_fn(p1, kabs * math.sqrt(max_r2)) + 4
    h_len = p + 3
    chi_len = 2 * p + 3

    for gi in Fin[_n_grp]:
        hr = local_scratch((h_len,), Real, init=None)
        hi = local_scratch((h_len,), Real, init=None)
        work = local_scratch((work_len,), Real, init=None)
        chi_r = local_scratch((chi_len,), Real, init=None)
        chi_i = local_scratch((chi_len,), Real, init=None)

        ts = grp_tgt_start[gi]
        te = grp_tgt_end[gi]
        if ts >= te:
            continue
        for i in range(ts, te):
            xi = tx[i]
            yi = ty[i]
            ur = 0.0
            ui = 0.0
            gxr = 0.0
            gxi = 0.0
            gyr = 0.0
            gyi = 0.0
            for e in csr_segment_for(grp_ptr, gi):
                sl = pair_src_loc[e]
                dx = xi - src_cx[sl]
                dy = yi - src_cy[sl]
                r = math.hypot(dx, dy)
                if r == 0.0:
                    continue
                hankel_hn_scaled_2d_sub(
                    p1, kr * r, ki * r, rscale, watson_u2, watson_we, hr, hi, work
                )
                inv_r = 1.0 / r
                epr = dx * inv_r
                epi = dy * inv_r
                chi_r[p1] = hr[0]
                chi_i[p1] = hi[0]
                er = 1.0
                ei = 0.0
                sgn = -1.0
                for n in range(1, p1 + 1):
                    ner = er * epr - ei * epi
                    nei = er * epi + ei * epr
                    er = ner
                    ei = nei
                    chi_r[p1 + n] = hr[n] * er - hi[n] * ei
                    chi_i[p1 + n] = hr[n] * ei + hi[n] * er
                    chi_r[p1 - n] = sgn * (hr[n] * er + hi[n] * ei)
                    chi_i[p1 - n] = sgn * (hi[n] * er - hr[n] * ei)
                    sgn = -sgn

                for idx in range(2 * p + 1):
                    n_m = idx - p
                    mnr = m_r[sl, idx]
                    mni = m_i[sl, idx]
                    cr_v = chi_r[p1 + n_m]
                    ci_v = chi_i[p1 + n_m]
                    ur = ur + (mnr * cr_v - mni * ci_v)
                    ui = ui + (mnr * ci_v + mni * cr_v)

                if pg == 2:
                    sxr = 0.0
                    sxi = 0.0
                    syr = 0.0
                    syi = 0.0
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        mnr = m_r[sl, idx]
                        mni = m_i[sl, idx]
                        sm = rscale if n_m > 0 else rs_inv
                        sp = rscale if n_m < 0 else rs_inv
                        cmr = chi_r[p1 + n_m - 1] * sm
                        cmi = chi_i[p1 + n_m - 1] * sm
                        cpr = chi_r[p1 + n_m + 1] * sp
                        cpi = chi_i[p1 + n_m + 1] * sp
                        dr = cmr - cpr
                        di = cmi - cpi
                        sr_v = cmr + cpr
                        si_v = cmi + cpi
                        sxr = sxr + (mnr * dr - mni * di)
                        sxi = sxi + (mnr * di + mni * dr)
                        syr = syr + (mnr * sr_v - mni * si_v)
                        syi = syi + (mnr * si_v + mni * sr_v)
                    hkr = 0.5 * kr
                    hki = 0.5 * ki
                    gxr = gxr + (hkr * sxr - hki * sxi)
                    gxi = gxi + (hkr * sxi + hki * sxr)
                    gyr = gyr + ((-hki) * syr - hkr * syi)
                    gyi = gyi + ((-hki) * syi + hkr * syr)

            pot_r[i] = pot_r[i] + ur
            pot_i[i] = pot_i[i] + ui
            if pg == 2:
                gx_r[i] = gx_r[i] + gxr
                gx_i[i] = gx_i[i] + gxi
                gy_r[i] = gy_r[i] + gyr
                gy_i[i] = gy_i[i] + gyi


@kernel(non_polyhedral=True)
def eval_list4_p2l_grouped_2d_kernel(
    grp_tgt_loc: Arr[Fin[_n_grp], np.int32],  # pyright: ignore
    grp_ptr: Arr[Fin[_n_gptr], np.int32],  # pyright: ignore
    pair_src_start: Arr[Fin[_n_pair], np.int32],  # pyright: ignore
    pair_src_end: Arr[Fin[_n_pair], np.int32],  # pyright: ignore
    tgt_cx: Arr[Fin[_n_lvl_box], Real],  # pyright: ignore
    tgt_cy: Arr[Fin[_n_lvl_box], Real],  # pyright: ignore
    sx: Arr[Fin[_n_src], Real],  # pyright: ignore
    sy: Arr[Fin[_n_src], Real],  # pyright: ignore
    has_chg: Int,
    cr: Arr[Fin[_n_chg], Real],  # pyright: ignore
    ci: Arr[Fin[_n_chg], Real],  # pyright: ignore
    has_dip: Int,
    pxr: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pxi: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pyr: Arr[Fin[_n_dip], Real],  # pyright: ignore
    pyi: Arr[Fin[_n_dip], Real],  # pyright: ignore
    kr: Real,
    ki: Real,
    rscale: Real,
    p: Int,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    l_r: Arr[Fin[_n_lvl_box], Fin[_n_terms], Real],  # pyright: ignore
    l_i: Arr[Fin[_n_lvl_box], Fin[_n_terms], Real],  # pyright: ignore
) -> None:
    """List-4 P2L accumulation of coarser leaf sources into target ``L_tilde``."""
    p1 = (p + 1) if has_dip != 0 else p
    kabs = math.hypot(kr, ki)
    rs_inv = 1.0 / rscale
    max_d2 = 0.0
    for gi0 in Fin[_n_grp]:
        tl0 = grp_tgt_loc[gi0]
        cx0 = tgt_cx[tl0]
        cy0 = tgt_cy[tl0]
        for e0 in csr_segment_for(grp_ptr, gi0):
            for j0 in range(pair_src_start[e0], pair_src_end[e0]):
                dx0 = cx0 - sx[j0]
                dy0 = cy0 - sy[j0]
                d20 = dx0 * dx0 + dy0 * dy0
                max_d2 = max(max_d2, d20)
    work_len = miller_start_order_2d_fn(p1, kabs * math.sqrt(max_d2)) + 4
    h_len = p + 3
    chi_len = 2 * p + 3

    for gi in Fin[_n_grp]:
        hr = local_scratch((h_len,), Real, init=None)
        hi = local_scratch((h_len,), Real, init=None)
        work = local_scratch((work_len,), Real, init=None)
        chi_r = local_scratch((chi_len,), Real, init=None)
        chi_i = local_scratch((chi_len,), Real, init=None)

        tl = grp_tgt_loc[gi]
        cx = tgt_cx[tl]
        cy = tgt_cy[tl]
        for e in csr_segment_for(grp_ptr, gi):
            ss = pair_src_start[e]
            se = pair_src_end[e]
            for j in range(ss, se):
                dx = cx - sx[j]
                dy = cy - sy[j]
                d = math.hypot(dx, dy)
                if d == 0.0:
                    continue
                hankel_hn_scaled_2d_sub(
                    p1, kr * d, ki * d, rscale, watson_u2, watson_we, hr, hi, work
                )
                inv_d = 1.0 / d
                epr = dx * inv_d
                epi = dy * inv_d
                chi_r[p1] = hr[0]
                chi_i[p1] = hi[0]
                er = 1.0
                ei = 0.0
                sgn = -1.0
                for q in range(1, p1 + 1):
                    ner = er * epr - ei * epi
                    nei = er * epi + ei * epr
                    er = ner
                    ei = nei
                    chi_r[p1 + q] = hr[q] * er - hi[q] * ei
                    chi_i[p1 + q] = hr[q] * ei + hi[q] * er
                    chi_r[p1 - q] = sgn * (hr[q] * er + hi[q] * ei)
                    chi_i[p1 - q] = sgn * (hi[q] * er - hr[q] * ei)
                    sgn = -sgn

                if has_chg != 0:
                    cjr = cr[j]
                    cji = ci[j]
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        ar = chi_r[p1 - n_m]
                        ai = chi_i[p1 - n_m]
                        l_r[tl, idx] = l_r[tl, idx] + (cjr * ar - cji * ai)
                        l_i[tl, idx] = l_i[tl, idx] + (cjr * ai + cji * ar)

                if has_dip != 0:
                    pm_r = pxr[j] + pyi[j]
                    pm_i = pxi[j] - pyr[j]
                    pp_r = pxr[j] - pyi[j]
                    pp_i = pxi[j] + pyr[j]
                    dm_r = 0.5 * (kr * pm_r - ki * pm_i)
                    dm_i = 0.5 * (kr * pm_i + ki * pm_r)
                    dp_r = 0.5 * (kr * pp_r - ki * pp_i)
                    dp_i = 0.5 * (kr * pp_i + ki * pp_r)
                    for idx in range(2 * p + 1):
                        n_m = idx - p
                        s1 = rscale if n_m > 0 else rs_inv
                        s2 = rscale if n_m < 0 else rs_inv
                        a1r = chi_r[p1 - n_m + 1] * s1
                        a1i = chi_i[p1 - n_m + 1] * s1
                        a2r = chi_r[p1 - n_m - 1] * s2
                        a2i = chi_i[p1 - n_m - 1] * s2
                        l_r[tl, idx] = (
                            l_r[tl, idx]
                            + (dm_r * a1r - dm_i * a1i)
                            - (dp_r * a2r - dp_i * a2i)
                        )
                        l_i[tl, idx] = (
                            l_i[tl, idx]
                            + (dm_r * a1i + dm_i * a1r)
                            - (dp_r * a2i + dp_i * a2r)
                        )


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
    max_z = kabs * h * math.sqrt(18.0)
    max_work = miller_start_order_2d_fn(l_ord, max_z) + 16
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
            wr = 0.0
            wi = 0.0
            rot = q % 4
            if rot == 0:
                wr = hqr
                wi = hqi
            elif rot == 1:
                wr = -hqi
                wi = hqr
            elif rot == 2:
                wr = -hqr
                wi = -hqi
            else:
                wr = hqi
                wi = -hqr
            that_r[o, q] = wr * cq + wi * sq
            that_i[o, q] = wi * cq - wr * sq
            that_r[o, _n_psig - q] = wr * cq - wi * sq
            that_i[o, _n_psig - q] = wi * cq + wr * sq
