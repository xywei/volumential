# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Loopty-verified 3D PDE recurrence ``@kernel`` definitions."""

from __future__ import annotations

from typing import Any

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Nat,
    Ragged,
    Real,
    dims,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.math import (
    abs as l_abs,
    cos as l_cos,
    exp as l_exp,
    sin as l_sin,
    sqrt as l_sqrt,
    where as l_where,
)


_n_boxes, _n_modes, _p_p1, _n_chunks, _n_rhs, _n_tiles, _t_ch, vec_w = dims(
    "n_boxes n_modes p_p1 n_chunks n_rhs n_tiles t_ch vec_w"
)


_bchunks = Ragged("bchunks")


_btiles = Ragged("btiles")


_T_val = DType("T_val", default=Real, kind="floating")


@kernel
def apply_2term_stencil_loopty_kernel(
    mat: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    c0: Arr[Fin[_n_modes], Fin[_n_modes]],
    v0: Arr[Fin[_n_modes], _T_val],
    c1: Arr[Fin[_n_modes], Fin[_n_modes]],
    v1: Arr[Fin[_n_modes], _T_val],
    out: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
):
    """Apply an exact 2-term :math:`O(p^2)` sparse differentiation stencil
    across all boxes in parallel (zero dense :math:`O(p^4)` storage or matmul).
    """
    for b in out.dom:
        for k in out.dom[b]:
            out[b, k] = mat[b, c0[k]] * v0[k] + mat[b, c1[k]] * v1[k]


def _tree_sum(terms: list[Any]) -> Any:
    """Fold *terms* into a balanced binary sum without dynamic loops."""
    n = len(terms)
    if n == 1:
        return terms[0]
    if n == 2:
        return terms[0] + terms[1]
    mid = n // 2
    return _tree_sum(terms[:mid]) + _tree_sum(terms[mid:])


@kernel
def p2m_laplace_3d_loopty_kernel(
    box_tiles: Arr[Fin[_n_boxes], _btiles, Fin[_n_tiles]],
    tile_chunks: Arr[Fin[_n_tiles], Fin[_t_ch], Fin[_n_chunks]],
    tile_valid: Arr[Fin[_n_tiles], Fin[_t_ch], _T_val],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
    t_cap: Const[int] = 8,
    p_cap: Const[int] = 36,
):
    """3D Laplace :math:`O(p^2)` scattered ``P2M`` via L1-tiled ``m``-outer
    trig-free Cartesian 3-term recurrence accumulating vertically across
    ``vec_w`` SIMD lanes into ``(p_cap + 1, vec_w)`` L1 buffers (zero
    horizontal reductions and zero indirect indexing inside the hot loop).
    """
    if (_p_p1 <= p_cap + 1) & (_t_ch <= t_cap):
        for b in mp.dom:
            for k0 in mp.dom[b]:
                mp[b, k0] = 0.0
            cxb = cx[b]
            cyb = cy[b]
            czb = cz[b]
            ir = inv_r[b]
            for ti in box_tiles.dom[b]:
                tl = box_tiles[b, ti]
                x = scratch((t_cap, vec_w), dtype=_T_val)
                y = scratch((t_cap, vec_w), dtype=_T_val)
                z = scratch((t_cap, vec_w), dtype=_T_val)
                r2 = scratch((t_cap, vec_w), dtype=_T_val)
                qv = scratch((t_cap, vec_w), dtype=_T_val)
                cm = scratch((t_cap, vec_w), dtype=_T_val)
                sm = scratch((t_cap, vec_w), dtype=_T_val)
                mc_n = scratch((p_cap + 1, vec_w), dtype=_T_val)
                ms_n = scratch((p_cap + 1, vec_w), dtype=_T_val)
                for c0 in Fin[_t_ch]:
                    ch = tile_chunks[tl, c0]
                    w_val = tile_valid[tl, c0]
                    for v in Fin[vec_w]:
                        xv = (px[ch, v] - cxb) * ir
                        yv = (py[ch, v] - cyb) * ir
                        zv = (pz[ch, v] - czb) * ir
                        x[c0, v] = xv
                        y[c0, v] = yv
                        z[c0, v] = zv
                        r2[c0, v] = xv * xv + yv * yv + zv * zv
                        qv[c0, v] = q[ch, v] * w_val
                        cm[c0, v] = 1.0
                        sm[c0, v] = 0.0
                for m in Fin[_p_p1]:
                    for n0 in Fin[_p_p1]:
                        if n0 >= m:
                            for v in Fin[vec_w]:
                                mc_n[n0, v] = 0.0
                                ms_n[n0, v] = 0.0
                    for c1 in Fin[_t_ch]:
                        qc = scratch((vec_w,), dtype=_T_val)
                        qs = scratch((vec_w,), dtype=_T_val)
                        p2 = scratch((vec_w,), dtype=_T_val)
                        p1 = scratch((vec_w,), dtype=_T_val)
                        t0 = scratch((vec_w,), dtype=_T_val)
                        t1 = scratch((vec_w,), dtype=_T_val)
                        if m > 0:
                            sc = sec_c[m]
                            for v in Fin[vec_w]:
                                t0[v] = sc * (
                                    x[c1, v] * cm[c1, v] - y[c1, v] * sm[c1, v]
                                )
                            for v in Fin[vec_w]:
                                t1[v] = sc * (
                                    y[c1, v] * cm[c1, v] + x[c1, v] * sm[c1, v]
                                )
                            for v in Fin[vec_w]:
                                cm[c1, v] = t0[v]
                            for v in Fin[vec_w]:
                                sm[c1, v] = t1[v]
                        for v in Fin[vec_w]:
                            qc[v] = qv[c1, v] * cm[c1, v]
                        for v in Fin[vec_w]:
                            qs[v] = qv[c1, v] * sm[c1, v]
                        for v in Fin[vec_w]:
                            p2[v] = 1.0
                        for v in Fin[vec_w]:
                            mc_n[m, v] += qc[v]
                        for v in Fin[vec_w]:
                            ms_n[m, v] += qs[v]
                        if m + 1 < _p_p1:
                            sbc = sub_c[m]
                            for v in Fin[vec_w]:
                                p1[v] = sbc * z[c1, v]
                            for v in Fin[vec_w]:
                                mc_n[m + 1, v] += qc[v] * p1[v]
                            for v in Fin[vec_w]:
                                ms_n[m + 1, v] += qs[v] * p1[v]
                        for n in Fin[_p_p1]:
                            if n >= m + 2:
                                an_c = a_tab[m, n]
                                bn_c = b_tab[m, n]
                                for v in Fin[vec_w]:
                                    t0[v] = (an_c * z[c1, v]) * p1[v] - (
                                        bn_c * r2[c1, v]
                                    ) * p2[v]
                                for v in Fin[vec_w]:
                                    p2[v] = p1[v]
                                for v in Fin[vec_w]:
                                    p1[v] = t0[v]
                                for v in Fin[vec_w]:
                                    mc_n[n, v] += qc[v] * t0[v]
                                for v in Fin[vec_w]:
                                    ms_n[n, v] += qs[v] * t0[v]
                    for n1 in Fin[_p_p1]:
                        if n1 >= m:
                            wmn = w_tab[m, n1]
                            mp[b, idx_c[m, n1]] += wmn * _tree_sum(
                                [mc_n[n1, v] for v in range(vec_w)]
                            )
                            if m > 0:
                                mp[b, idx_s[m, n1]] += wmn * _tree_sum(
                                    [ms_n[n1, v] for v in range(vec_w)]
                                )


@kernel
def l2p_laplace_3d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """3D Laplace :math:`O(p^2)` scattered ``L2P`` via factored trig-free
    Cartesian 3-term solid-harmonic recurrence
    :math:`R_n^{\\pm m} = A_n^m(z, r^2)\\,\\{C_m(x,y), S_m(x,y)\\}`.
    """
    for ch in pot.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        ir = inv_r[b]
        x = scratch((vec_w,), dtype=_T_val)
        y = scratch((vec_w,), dtype=_T_val)
        z = scratch((vec_w,), dtype=_T_val)
        r2 = scratch((vec_w,), dtype=_T_val)
        acc = scratch((vec_w,), dtype=_T_val)
        cm = scratch((vec_w,), dtype=_T_val)
        sm = scratch((vec_w,), dtype=_T_val)
        p2 = scratch((vec_w,), dtype=_T_val)
        p1 = scratch((vec_w,), dtype=_T_val)
        sc_acc = scratch((vec_w,), dtype=_T_val)
        ss_acc = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            xv = (px[ch, v] - cxb) * ir
            yv = (py[ch, v] - cyb) * ir
            zv = (pz[ch, v] - czb) * ir
            x[v] = xv
            y[v] = yv
            z[v] = zv
            r2[v] = xv * xv + yv * yv + zv * zv
            acc[v] = 0.0
            cm[v] = 1.0
            sm[v] = 0.0
        for m in Fin[_p_p1]:
            if m > 0:
                sc = sec_c[m]
                for v in Fin[vec_w]:
                    t0[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
                    t1[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
                for v in Fin[vec_w]:
                    cm[v] = t0[v]
                    sm[v] = t1[v]
            wm0 = w_tab[m, m]
            lc0 = loc[b, idx_c[m, m]] * wm0
            ls0 = loc[b, idx_s[m, m]] * wm0
            for v in Fin[vec_w]:
                p2[v] = 1.0
                sc_acc[v] = lc0
                ss_acc[v] = ls0
            if m + 1 < _p_p1:
                sbc = sub_c[m]
                wm1 = w_tab[m, m + 1]
                lc1 = loc[b, idx_c[m, m + 1]] * wm1
                ls1 = loc[b, idx_s[m, m + 1]] * wm1
                for v in Fin[vec_w]:
                    pv1 = sbc * z[v]
                    p1[v] = pv1
                    sc_acc[v] += lc1 * pv1
                    ss_acc[v] += ls1 * pv1
            for n in Fin[_p_p1]:
                if n >= m + 2:
                    an_c = a_tab[m, n]
                    bn_c = b_tab[m, n]
                    wmn = w_tab[m, n]
                    lcn = loc[b, idx_c[m, n]] * wmn
                    lsn = loc[b, idx_s[m, n]] * wmn
                    for v in Fin[vec_w]:
                        t0[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
                        sc_acc[v] += lcn * t0[v]
                        ss_acc[v] += lsn * t0[v]
                    for v in Fin[vec_w]:
                        p2[v] = p1[v]
                        p1[v] = t0[v]
            for v in Fin[vec_w]:
                acc[v] += sc_acc[v] * cm[v] + ss_acc[v] * sm[v]
        for v in Fin[vec_w]:
            pot[ch, v] = acc[v]


@kernel
def p2m_laplace_3d_mrhs_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q_rhs: Arr[Fin[_n_rhs], Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_rhs], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """Multi-channel 3D Laplace ``P2M`` sharing one solid-harmonic recurrence
    (used for dipole/double-layer ``P2M`` and 3D Stokes Lamb ``P2M``).
    """
    for b in mp.dom:
        for r0 in mp.dom[b]:
            for k0 in mp.dom[b, r0]:
                mp[b, r0, k0] = 0.0
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        ir = inv_r[b]
        for ci in box_chunks.dom[b]:
            ch = box_chunks[b, ci]
            x = scratch((vec_w,), dtype=_T_val)
            y = scratch((vec_w,), dtype=_T_val)
            z = scratch((vec_w,), dtype=_T_val)
            r2 = scratch((vec_w,), dtype=_T_val)
            cm = scratch((vec_w,), dtype=_T_val)
            sm = scratch((vec_w,), dtype=_T_val)
            p2 = scratch((vec_w,), dtype=_T_val)
            p1 = scratch((vec_w,), dtype=_T_val)
            cv = scratch((vec_w,), dtype=_T_val)
            sv = scratch((vec_w,), dtype=_T_val)
            t0 = scratch((vec_w,), dtype=_T_val)
            t1 = scratch((vec_w,), dtype=_T_val)
            for v in Fin[vec_w]:
                xv = (px[ch, v] - cxb) * ir
                yv = (py[ch, v] - cyb) * ir
                zv = (pz[ch, v] - czb) * ir
                x[v] = xv
                y[v] = yv
                z[v] = zv
                r2[v] = xv * xv + yv * yv + zv * zv
                cm[v] = 1.0
                sm[v] = 0.0
            for m in Fin[_p_p1]:
                if m > 0:
                    sc = sec_c[m]
                    for v in Fin[vec_w]:
                        t0[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
                        t1[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
                    for v in Fin[vec_w]:
                        cm[v] = t0[v]
                        sm[v] = t1[v]
                for v in Fin[vec_w]:
                    p2[v] = 1.0
                wm0 = w_tab[m, m]
                for r in Fin[_n_rhs]:
                    mp[b, r, idx_c[m, m]] += wm0 * reduce_sum(
                        q_rhs[r, ch, v] * cm[v] for v in Fin[vec_w]
                    )
                    if m > 0:
                        mp[b, r, idx_s[m, m]] += wm0 * reduce_sum(
                            q_rhs[r, ch, v] * sm[v] for v in Fin[vec_w]
                        )
                if m + 1 < _p_p1:
                    sbc = sub_c[m]
                    for v in Fin[vec_w]:
                        pv1 = sbc * z[v]
                        p1[v] = pv1
                        cv[v] = pv1 * cm[v]
                        sv[v] = pv1 * sm[v]
                    wm1 = w_tab[m, m + 1]
                    for r in Fin[_n_rhs]:
                        mp[b, r, idx_c[m, m + 1]] += wm1 * reduce_sum(
                            q_rhs[r, ch, v] * cv[v] for v in Fin[vec_w]
                        )
                        if m > 0:
                            mp[b, r, idx_s[m, m + 1]] += wm1 * reduce_sum(
                                q_rhs[r, ch, v] * sv[v] for v in Fin[vec_w]
                            )
                for n in Fin[_p_p1]:
                    if n >= m + 2:
                        an_c = a_tab[m, n]
                        bn_c = b_tab[m, n]
                        wmn = w_tab[m, n]
                        for v in Fin[vec_w]:
                            t0[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
                            cv[v] = t0[v] * cm[v]
                            sv[v] = t0[v] * sm[v]
                        for v in Fin[vec_w]:
                            p2[v] = p1[v]
                            p1[v] = t0[v]
                        for r in Fin[_n_rhs]:
                            mp[b, r, idx_c[m, n]] += wmn * reduce_sum(
                                q_rhs[r, ch, v] * cv[v] for v in Fin[vec_w]
                            )
                            if m > 0:
                                mp[b, r, idx_s[m, n]] += wmn * reduce_sum(
                                    q_rhs[r, ch, v] * sv[v] for v in Fin[vec_w]
                                )


@kernel
def l2p_laplace_3d_mrhs_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_rhs], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[_n_rhs], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
    rhs_cap: Const[int] = 12,
):
    """Multi-channel 3D Laplace ``L2P`` sharing one solid-harmonic recurrence
    (powers value+gradient ``L2P`` with ``n_rhs=4`` and 3D Stokes Lamb ``L2P``
    with ``n_rhs=11``), keeping per-channel accumulators in L1 scratch and
    multiplying by ``(cm, sm)`` once per order ``m``.
    """
    if _n_rhs <= rhs_cap:
        for ch in pot.dom:
            b = box_of_chunk[ch]
            cxb = cx[b]
            cyb = cy[b]
            czb = cz[b]
            ir = inv_r[b]
            x = scratch((vec_w,), dtype=_T_val)
            y = scratch((vec_w,), dtype=_T_val)
            z = scratch((vec_w,), dtype=_T_val)
            r2 = scratch((vec_w,), dtype=_T_val)
            cm = scratch((vec_w,), dtype=_T_val)
            sm = scratch((vec_w,), dtype=_T_val)
            p2 = scratch((vec_w,), dtype=_T_val)
            p1 = scratch((vec_w,), dtype=_T_val)
            t0 = scratch((vec_w,), dtype=_T_val)
            t1 = scratch((vec_w,), dtype=_T_val)
            acc = scratch((rhs_cap, vec_w), dtype=_T_val)
            sc_acc = scratch((rhs_cap, vec_w), dtype=_T_val)
            ss_acc = scratch((rhs_cap, vec_w), dtype=_T_val)
            for v in Fin[vec_w]:
                xv = (px[ch, v] - cxb) * ir
                yv = (py[ch, v] - cyb) * ir
                zv = (pz[ch, v] - czb) * ir
                x[v] = xv
                y[v] = yv
                z[v] = zv
                r2[v] = xv * xv + yv * yv + zv * zv
                cm[v] = 1.0
                sm[v] = 0.0
            for m in Fin[_p_p1]:
                if m > 0:
                    sc = sec_c[m]
                    for v in Fin[vec_w]:
                        t0[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
                        t1[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
                    for v in Fin[vec_w]:
                        cm[v] = t0[v]
                        sm[v] = t1[v]
                for v in Fin[vec_w]:
                    p2[v] = 1.0
                wm0 = w_tab[m, m]
                for r in Fin[_n_rhs]:
                    lc0 = loc[b, r, idx_c[m, m]] * wm0
                    ls0 = loc[b, r, idx_s[m, m]] * wm0
                    for v in Fin[vec_w]:
                        sc_acc[r, v] = lc0
                        ss_acc[r, v] = ls0
                if m + 1 < _p_p1:
                    sbc = sub_c[m]
                    for v in Fin[vec_w]:
                        p1[v] = sbc * z[v]
                    wm1 = w_tab[m, m + 1]
                    for r in Fin[_n_rhs]:
                        lc1 = loc[b, r, idx_c[m, m + 1]] * wm1
                        ls1 = loc[b, r, idx_s[m, m + 1]] * wm1
                        for v in Fin[vec_w]:
                            sc_acc[r, v] += lc1 * p1[v]
                            ss_acc[r, v] += ls1 * p1[v]
                for n in Fin[_p_p1]:
                    if n >= m + 2:
                        an_c = a_tab[m, n]
                        bn_c = b_tab[m, n]
                        wmn = w_tab[m, n]
                        for v in Fin[vec_w]:
                            t0[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
                        for v in Fin[vec_w]:
                            p2[v] = p1[v]
                            p1[v] = t0[v]
                        for r in Fin[_n_rhs]:
                            lcn = loc[b, r, idx_c[m, n]] * wmn
                            lsn = loc[b, r, idx_s[m, n]] * wmn
                            for v in Fin[vec_w]:
                                sc_acc[r, v] += lcn * t0[v]
                                ss_acc[r, v] += lsn * t0[v]
                for r in Fin[_n_rhs]:
                    for v in Fin[vec_w]:
                        acc[r, v] += sc_acc[r, v] * cm[v] + ss_acc[r, v] * sm[v]
            for r0 in Fin[_n_rhs]:
                for v in Fin[vec_w]:
                    pot[ch, r0, v] = acc[r0, v]


@kernel
def miller_bessel_3d_loopty_kernel(
    n_miller: Nat,
    param: _T_val,
    exp_shift: _T_val,
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    fn_out: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
    is_yukawa: Const[int] = 0,
):
    """Unconditionally stable Miller downward recurrence for reduced 3D
    spherical Bessel factors :math:`f_n(kr)` (Helmholtz) or
    :math:`e^{-\\alpha} f_n^{\\mathrm{yuk}}(\\kappa r)` (Yukawa).
    """
    for ch in fn_out.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        z_b = scratch((vec_w,), dtype=_T_val)
        z2_b = scratch((vec_w,), dtype=_T_val)
        q_next = scratch((vec_w,), dtype=_T_val)
        q_curr = scratch((vec_w,), dtype=_T_val)
        q_prev = scratch((vec_w,), dtype=_T_val)
        ov_s = scratch((vec_w,), dtype=_T_val)
        sc_b = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        c1 = scratch((vec_w,), dtype=_T_val)
        c2 = scratch((vec_w,), dtype=_T_val)
        s2 = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            dxv = px[ch, v] - cxb
            dyv = py[ch, v] - cyb
            dzv = pz[ch, v] - czb
            z2v = (param * param) * (dxv * dxv + dyv * dyv + dzv * dzv)
            z2_b[v] = z2v
            z_b[v] = l_sqrt(z2v)
            q_next[v] = 0.0
            q_curr[v] = 1.0
        for k_step in Fin[n_miller]:
            n_idx = n_miller - k_step
            if n_idx < _p_p1:
                for v in Fin[vec_w]:
                    fn_out[ch, n_idx, v] = q_curr[v]
            coef = 1.0 / ((2.0 * n_idx + 1.0) * (2.0 * n_idx + 3.0))
            for v in Fin[vec_w]:
                if is_yukawa == 1:
                    q_prev[v] = q_curr[v] + (coef * z2_b[v]) * q_next[v]
                else:
                    q_prev[v] = q_curr[v] - (coef * z2_b[v]) * q_next[v]
            for v in Fin[vec_w]:
                ov_s[v] = l_where(l_abs(q_prev[v]) > 1.0e16, 1.0e-16, 1.0)
            for v in Fin[vec_w]:
                q_next[v] = q_curr[v] * ov_s[v]
                q_curr[v] = q_prev[v] * ov_s[v]
            if n_idx < _p_p1:
                for j_s in Fin[_p_p1]:
                    if j_s >= n_idx:
                        for v in Fin[vec_w]:
                            fn_out[ch, j_s, v] = fn_out[ch, j_s, v] * ov_s[v]
        for v in Fin[vec_w]:
            zv0 = z_b[v]
            t0[v] = l_where(zv0 < 0.05, 1.0, zv0)
        if is_yukawa == 1:
            for v in Fin[vec_w]:
                zv0 = z_b[v]
                z2v0 = z2_b[v]
                zs = t0[v]
                f0_sm = l_exp(-exp_shift) * (
                    1.0
                    + z2v0
                    * (
                        1.0 / 6.0
                        + z2v0
                        * (1.0 / 120.0 + z2v0 * (1.0 / 5040.0 + z2v0 / 362880.0))
                    )
                )
                f0_lg = (l_exp(zs - exp_shift) - l_exp(-zs - exp_shift)) / (2.0 * zs)
                sc_b[v] = l_where(zv0 < 0.05, f0_sm, f0_lg) / q_curr[v]
        else:
            for v in Fin[vec_w]:
                zv0 = z_b[v]
                z2v0 = z2_b[v]
                zs = t0[v]
                f0_sm = 1.0 - z2v0 * (
                    1.0 / 6.0
                    - z2v0 * (1.0 / 120.0 - z2v0 * (1.0 / 5040.0 - z2v0 / 362880.0))
                )
                f1_sm = 1.0 - z2v0 * (
                    0.1
                    - z2v0
                    * (1.0 / 280.0 - z2v0 * (1.0 / 15120.0 - z2v0 / 1330560.0))
                )
                t1[v] = l_where(zv0 < 0.05, f0_sm, l_sin(zs) / zs)
                c1[v] = l_where(
                    zv0 < 0.05,
                    f1_sm,
                    3.0 * (l_sin(zs) - zs * l_cos(zs)) / (zs * zs * zs),
                )
                q0v = q_curr[v]
                q1v = q_next[v]
                c2[v] = l_where(l_abs(q0v) >= 0.5 * l_abs(q1v), q0v, 1.0)
                s2[v] = l_where(l_abs(q0v) >= 0.5 * l_abs(q1v), 1.0, q1v)
            for v in Fin[vec_w]:
                sc_b[v] = l_where(
                    l_abs(q_curr[v]) >= 0.5 * l_abs(q_next[v]),
                    t1[v] / c2[v],
                    c1[v] / s2[v],
                )
        for n_s in Fin[_p_p1]:
            if n_s == 0:
                for v in Fin[vec_w]:
                    fn_out[ch, 0, v] = q_curr[v] * sc_b[v]
            else:
                for v in Fin[vec_w]:
                    fn_out[ch, n_s, v] = fn_out[ch, n_s, v] * sc_b[v]


@kernel
def p2m_weighted_3d_loopty_kernel(
    box_tiles: Arr[Fin[_n_boxes], _btiles, Fin[_n_tiles]],
    tile_chunks: Arr[Fin[_n_tiles], Fin[_t_ch], Fin[_n_chunks]],
    tile_valid: Arr[Fin[_n_tiles], Fin[_t_ch], _T_val],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
    t_cap: Const[int] = 8,
    p_cap: Const[int] = 36,
):
    """3D Helmholtz/Yukawa :math:`O(p^2)` ``P2M`` applying radial Bessel
    factors ``fn_in[ch, n, v]`` via L1-tiled ``m``-outer vertical-SIMD
    accumulation into ``(p_cap + 1, vec_w)`` L1 buffers.
    """
    if (_p_p1 <= p_cap + 1) & (_t_ch <= t_cap):
        for b in mp.dom:
            for k0 in mp.dom[b]:
                mp[b, k0] = 0.0
            cxb = cx[b]
            cyb = cy[b]
            czb = cz[b]
            ir = inv_r[b]
            for ti in box_tiles.dom[b]:
                tl = box_tiles[b, ti]
                x = scratch((t_cap, vec_w), dtype=_T_val)
                y = scratch((t_cap, vec_w), dtype=_T_val)
                z = scratch((t_cap, vec_w), dtype=_T_val)
                r2 = scratch((t_cap, vec_w), dtype=_T_val)
                qv = scratch((t_cap, vec_w), dtype=_T_val)
                cm = scratch((t_cap, vec_w), dtype=_T_val)
                sm = scratch((t_cap, vec_w), dtype=_T_val)
                mc_n = scratch((p_cap + 1, vec_w), dtype=_T_val)
                ms_n = scratch((p_cap + 1, vec_w), dtype=_T_val)
                for c0 in Fin[_t_ch]:
                    ch = tile_chunks[tl, c0]
                    w_val = tile_valid[tl, c0]
                    for v in Fin[vec_w]:
                        xv = (px[ch, v] - cxb) * ir
                        yv = (py[ch, v] - cyb) * ir
                        zv = (pz[ch, v] - czb) * ir
                        x[c0, v] = xv
                        y[c0, v] = yv
                        z[c0, v] = zv
                        r2[c0, v] = xv * xv + yv * yv + zv * zv
                        qv[c0, v] = q[ch, v] * w_val
                        cm[c0, v] = 1.0
                        sm[c0, v] = 0.0
                for m in Fin[_p_p1]:
                    for n0 in Fin[_p_p1]:
                        if n0 >= m:
                            for v in Fin[vec_w]:
                                mc_n[n0, v] = 0.0
                                ms_n[n0, v] = 0.0
                    for c1 in Fin[_t_ch]:
                        ch1 = tile_chunks[tl, c1]
                        qc = scratch((vec_w,), dtype=_T_val)
                        qs = scratch((vec_w,), dtype=_T_val)
                        p2 = scratch((vec_w,), dtype=_T_val)
                        p1 = scratch((vec_w,), dtype=_T_val)
                        t0 = scratch((vec_w,), dtype=_T_val)
                        t1 = scratch((vec_w,), dtype=_T_val)
                        if m > 0:
                            sc = sec_c[m]
                            for v in Fin[vec_w]:
                                t0[v] = sc * (
                                    x[c1, v] * cm[c1, v] - y[c1, v] * sm[c1, v]
                                )
                            for v in Fin[vec_w]:
                                t1[v] = sc * (
                                    y[c1, v] * cm[c1, v] + x[c1, v] * sm[c1, v]
                                )
                            for v in Fin[vec_w]:
                                cm[c1, v] = t0[v]
                            for v in Fin[vec_w]:
                                sm[c1, v] = t1[v]
                        for v in Fin[vec_w]:
                            qc[v] = qv[c1, v] * cm[c1, v]
                        for v in Fin[vec_w]:
                            qs[v] = qv[c1, v] * sm[c1, v]
                        for v in Fin[vec_w]:
                            p2[v] = 1.0
                        for v in Fin[vec_w]:
                            t1[v] = fn_in[ch1, m, v]
                        for v in Fin[vec_w]:
                            mc_n[m, v] += qc[v] * t1[v]
                        for v in Fin[vec_w]:
                            ms_n[m, v] += qs[v] * t1[v]
                        if m + 1 < _p_p1:
                            sbc = sub_c[m]
                            for v in Fin[vec_w]:
                                p1[v] = sbc * z[c1, v]
                            for v in Fin[vec_w]:
                                t1[v] = fn_in[ch1, m + 1, v] * p1[v]
                            for v in Fin[vec_w]:
                                mc_n[m + 1, v] += qc[v] * t1[v]
                            for v in Fin[vec_w]:
                                ms_n[m + 1, v] += qs[v] * t1[v]
                        for n in Fin[_p_p1]:
                            if n >= m + 2:
                                an_c = a_tab[m, n]
                                bn_c = b_tab[m, n]
                                for v in Fin[vec_w]:
                                    t0[v] = (an_c * z[c1, v]) * p1[v] - (
                                        bn_c * r2[c1, v]
                                    ) * p2[v]
                                for v in Fin[vec_w]:
                                    p2[v] = p1[v]
                                for v in Fin[vec_w]:
                                    p1[v] = t0[v]
                                for v in Fin[vec_w]:
                                    t1[v] = fn_in[ch1, n, v] * t0[v]
                                for v in Fin[vec_w]:
                                    mc_n[n, v] += qc[v] * t1[v]
                                for v in Fin[vec_w]:
                                    ms_n[n, v] += qs[v] * t1[v]
                    for n1 in Fin[_p_p1]:
                        if n1 >= m:
                            wmn = w_tab[m, n1]
                            mp[b, idx_c[m, n1]] += wmn * _tree_sum(
                                [mc_n[n1, v] for v in range(vec_w)]
                            )
                            if m > 0:
                                mp[b, idx_s[m, n1]] += wmn * _tree_sum(
                                    [ms_n[n1, v] for v in range(vec_w)]
                                )


@kernel
def l2p_weighted_3d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val],
    sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """3D Helmholtz/Yukawa :math:`O(p^2)` ``L2P`` applying radial Bessel
    factors ``fn_in[ch, n, v]`` to the factored trig-free Cartesian recurrence.
    """
    for ch in pot.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        ir = inv_r[b]
        x = scratch((vec_w,), dtype=_T_val)
        y = scratch((vec_w,), dtype=_T_val)
        z = scratch((vec_w,), dtype=_T_val)
        r2 = scratch((vec_w,), dtype=_T_val)
        acc = scratch((vec_w,), dtype=_T_val)
        cm = scratch((vec_w,), dtype=_T_val)
        sm = scratch((vec_w,), dtype=_T_val)
        p2 = scratch((vec_w,), dtype=_T_val)
        p1 = scratch((vec_w,), dtype=_T_val)
        sc_acc = scratch((vec_w,), dtype=_T_val)
        ss_acc = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        for v in Fin[vec_w]:
            xv = (px[ch, v] - cxb) * ir
            yv = (py[ch, v] - cyb) * ir
            zv = (pz[ch, v] - czb) * ir
            x[v] = xv
            y[v] = yv
            z[v] = zv
            r2[v] = xv * xv + yv * yv + zv * zv
            acc[v] = 0.0
            cm[v] = 1.0
            sm[v] = 0.0
        for m in Fin[_p_p1]:
            if m > 0:
                sc = sec_c[m]
                for v in Fin[vec_w]:
                    t0[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
                    t1[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
                for v in Fin[vec_w]:
                    cm[v] = t0[v]
                    sm[v] = t1[v]
            wm0 = w_tab[m, m]
            lc0 = loc[b, idx_c[m, m]] * wm0
            ls0 = loc[b, idx_s[m, m]] * wm0
            for v in Fin[vec_w]:
                fn0 = fn_in[ch, m, v]
                p2[v] = 1.0
                sc_acc[v] = lc0 * fn0
                ss_acc[v] = ls0 * fn0
            if m + 1 < _p_p1:
                sbc = sub_c[m]
                wm1 = w_tab[m, m + 1]
                lc1 = loc[b, idx_c[m, m + 1]] * wm1
                ls1 = loc[b, idx_s[m, m + 1]] * wm1
                for v in Fin[vec_w]:
                    pv1 = sbc * z[v]
                    p1[v] = pv1
                    wf1 = fn_in[ch, m + 1, v] * pv1
                    sc_acc[v] += lc1 * wf1
                    ss_acc[v] += ls1 * wf1
            for n in Fin[_p_p1]:
                if n >= m + 2:
                    an_c = a_tab[m, n]
                    bn_c = b_tab[m, n]
                    wmn = w_tab[m, n]
                    lcn = loc[b, idx_c[m, n]] * wmn
                    lsn = loc[b, idx_s[m, n]] * wmn
                    for v in Fin[vec_w]:
                        t0[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
                        wf = fn_in[ch, n, v] * t0[v]
                        sc_acc[v] += lcn * wf
                        ss_acc[v] += lsn * wf
                    for v in Fin[vec_w]:
                        p2[v] = p1[v]
                        p1[v] = t0[v]
            for v in Fin[vec_w]:
                acc[v] += sc_acc[v] * cm[v] + ss_acc[v] * sm[v]
        for v in Fin[vec_w]:
            pot[ch, v] = acc[v]


@kernel
def affine_gauge_3d_loopty_kernel(
    l_inv: Arr[Fin[3], Fin[3], _T_val],
    b_tilde: Arr[Fin[3], _T_val],
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    xt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    yt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    zt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    gauge_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """Fused 3D affine coordinate transform :math:`\\tilde{\\mathbf{x}} =
    L^{-1}(\\mathbf{x} - \\mathbf{c}_b)` and exponential drift gauge
    :math:`e^{-\\tilde{\\mathbf{b}}\\cdot\\tilde{\\mathbf{x}}}`.
    """
    for ch in xt_out.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        czb = cz[b]
        for v in Fin[vec_w]:
            dxv = px[ch, v] - cxb
            dyv = py[ch, v] - cyb
            dzv = pz[ch, v] - czb
            xt = l_inv[0, 0] * dxv + l_inv[0, 1] * dyv + l_inv[0, 2] * dzv
            yt = l_inv[1, 0] * dxv + l_inv[1, 1] * dyv + l_inv[1, 2] * dzv
            zt = l_inv[2, 0] * dxv + l_inv[2, 1] * dyv + l_inv[2, 2] * dzv
            xt_out[ch, v] = xt
            yt_out[ch, v] = yt
            zt_out[ch, v] = zt
            gauge_out[ch, v] = l_exp(
                -(b_tilde[0] * xt + b_tilde[1] * yt + b_tilde[2] * zt)
            )
