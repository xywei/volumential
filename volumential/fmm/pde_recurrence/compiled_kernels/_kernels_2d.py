# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Loopty-verified 2D PDE recurrence ``@kernel`` definitions."""

from __future__ import annotations

from loopty import (
    Arr,
    Const,
    Fin,
    Nat,
    kernel,
    reduce_sum,
    scratch,
)

from volumential.fmm.pde_recurrence.compiled_kernels._kernels_3d import (
    _bchunks,
    _n_boxes,
    _n_chunks,
    _n_modes,
    _p_p1,
    _T_val,
    vec_w,
)


@kernel
def p2m_laplace_2d_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    w_modes: Arr[Fin[_n_modes], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """2D Laplace :math:`O(p)` scattered ``P2M`` via rolled 2-term recurrence."""
    for b in mp.dom:
        for k0 in mp.dom[b]:
            mp[b, k0] = 0.0
        cxb = cx[b]
        cyb = cy[b]
        ir = inv_r[b]
        for ci in box_chunks.dom[b]:
            ch = box_chunks[b, ci]
            x = scratch((vec_w,), dtype=_T_val)
            y = scratch((vec_w,), dtype=_T_val)
            qv = scratch((vec_w,), dtype=_T_val)
            cn = scratch((vec_w,), dtype=_T_val)
            sn = scratch((vec_w,), dtype=_T_val)
            t0 = scratch((vec_w,), dtype=_T_val)
            t1 = scratch((vec_w,), dtype=_T_val)
            for v in Fin.loop(vec_w):
                x[v] = (px[ch, v] - cxb) * ir
                y[v] = (py[ch, v] - cyb) * ir
                qv[v] = q[ch, v]
                cn[v] = 1.0
                sn[v] = 0.0
            for n in Fin[_p_p1]:
                if n == 0:
                    mp[b, idx_c[0]] += w_modes[idx_c[0]] * reduce_sum(
                        qv[vr] for vr in Fin.loop(vec_w)
                    )
                else:
                    for v in Fin.loop(vec_w):
                        t0[v] = x[v] * cn[v] - y[v] * sn[v]
                        t1[v] = y[v] * cn[v] + x[v] * sn[v]
                    for v in Fin.loop(vec_w):
                        cn[v] = t0[v]
                        sn[v] = t1[v]
                    mp[b, idx_c[n]] += w_modes[idx_c[n]] * reduce_sum(
                        qv[vr] * cn[vr] for vr in Fin.loop(vec_w)
                    )
                    mp[b, idx_s[n]] += w_modes[idx_s[n]] * reduce_sum(
                        qv[vr] * sn[vr] for vr in Fin.loop(vec_w)
                    )


@kernel
def l2p_laplace_2d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    w_modes: Arr[Fin[_n_modes], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """2D Laplace :math:`O(p)` scattered ``L2P`` via rolled 2-term recurrence."""
    for ch in pot.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        ir = inv_r[b]
        x = scratch((vec_w,), dtype=_T_val)
        y = scratch((vec_w,), dtype=_T_val)
        acc = scratch((vec_w,), dtype=_T_val)
        cn = scratch((vec_w,), dtype=_T_val)
        sn = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        for v in Fin.loop(vec_w):
            x[v] = (px[ch, v] - cxb) * ir
            y[v] = (py[ch, v] - cyb) * ir
            acc[v] = 0.0
            cn[v] = 1.0
            sn[v] = 0.0
        for n in Fin[_p_p1]:
            if n == 0:
                l0 = loc[b, idx_c[0]] * w_modes[idx_c[0]]
                for v in Fin.loop(vec_w):
                    acc[v] += l0
            else:
                lc = loc[b, idx_c[n]] * w_modes[idx_c[n]]
                ls = loc[b, idx_s[n]] * w_modes[idx_s[n]]
                for v in Fin.loop(vec_w):
                    t0[v] = x[v] * cn[v] - y[v] * sn[v]
                    t1[v] = y[v] * cn[v] + x[v] * sn[v]
                    acc[v] += lc * t0[v] + ls * t1[v]
                for v in Fin.loop(vec_w):
                    cn[v] = t0[v]
                    sn[v] = t1[v]
        for v in Fin.loop(vec_w):
            pot[ch, v] = acc[v]


@kernel
def miller_bessel_2d_loopty_kernel(
    n_half: Nat,
    k_val: _T_val,
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    fn_out: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
    h_cap: Const[int] = 96,
):
    """Unconditionally stable Miller downward cylindrical Bessel
    :math:`f_n^{(2D)}(kr) = 2^n n! J_n(kr)/(kr)^n` with Neumann sum
    normalization.
    """
    for ch in fn_out.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        z2_b = scratch((vec_w,), dtype=_T_val)
        w_ev = scratch((h_cap, vec_w), dtype=_T_val)
        q_next = scratch((vec_w,), dtype=_T_val)
        q_curr = scratch((vec_w,), dtype=_T_val)
        q_prev = scratch((vec_w,), dtype=_T_val)
        neumann = scratch((vec_w,), dtype=_T_val)
        for v in Fin.loop(vec_w):
            dxv = px[ch, v] - cxb
            dyv = py[ch, v] - cyb
            z2_b[v] = (k_val * k_val) * (dxv * dxv + dyv * dyv)
            w_ev[0, v] = 1.0
            q_next[v] = 0.0
            q_curr[v] = 1.0
            neumann[v] = 0.0
        for kk in Fin[n_half]:
            k1 = kk + 1
            if k1 < h_cap:
                c_ev = 0.25 / ((2.0 * k1 - 1.0) * (2.0 * k1))
                for v in Fin.loop(vec_w):
                    w_ev[k1, v] = w_ev[kk, v] * (c_ev * z2_b[v])
        for s_step in Fin[n_half]:
            k_cur = n_half - s_step
            n_ev = 2 * k_cur
            n_od = 2 * k_cur - 1
            if n_ev < _p_p1:
                for v in Fin.loop(vec_w):
                    fn_out[ch, n_ev, v] = q_curr[v]
            if k_cur < h_cap:
                for v in Fin.loop(vec_w):
                    neumann[v] += 2.0 * w_ev[k_cur, v] * q_curr[v]
            c_e = 0.25 / (n_ev * (n_ev + 1.0))
            for v in Fin.loop(vec_w):
                q_prev[v] = q_curr[v] - (c_e * z2_b[v]) * q_next[v]
            for v in Fin.loop(vec_w):
                q_next[v] = q_curr[v]
                q_curr[v] = q_prev[v]
            if n_od < _p_p1:
                for v in Fin.loop(vec_w):
                    fn_out[ch, n_od, v] = q_curr[v]
            c_o = 0.25 / (n_od * (n_od + 1.0))
            for v in Fin.loop(vec_w):
                q_prev[v] = q_curr[v] - (c_o * z2_b[v]) * q_next[v]
            for v in Fin.loop(vec_w):
                q_next[v] = q_curr[v]
                q_curr[v] = q_prev[v]
        for v in Fin.loop(vec_w):
            neumann[v] = 1.0 / (neumann[v] + q_curr[v])
        for n_s in Fin[_p_p1]:
            if n_s == 0:
                for v in Fin.loop(vec_w):
                    fn_out[ch, 0, v] = q_curr[v] * neumann[v]
            else:
                for v in Fin.loop(vec_w):
                    fn_out[ch, n_s, v] = fn_out[ch, n_s, v] * neumann[v]


@kernel
def p2m_weighted_2d_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    w_n: Arr[Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """2D Helmholtz :math:`O(p)` ``P2M`` combining ``fn_in`` with 2D harmonics."""
    for b in mp.dom:
        for k0 in mp.dom[b]:
            mp[b, k0] = 0.0
        cxb = cx[b]
        cyb = cy[b]
        ir = inv_r[b]
        for ci in box_chunks.dom[b]:
            ch = box_chunks[b, ci]
            x = scratch((vec_w,), dtype=_T_val)
            y = scratch((vec_w,), dtype=_T_val)
            qv = scratch((vec_w,), dtype=_T_val)
            cn = scratch((vec_w,), dtype=_T_val)
            sn = scratch((vec_w,), dtype=_T_val)
            t0 = scratch((vec_w,), dtype=_T_val)
            t1 = scratch((vec_w,), dtype=_T_val)
            for v in Fin.loop(vec_w):
                x[v] = (px[ch, v] - cxb) * ir
                y[v] = (py[ch, v] - cyb) * ir
                qv[v] = q[ch, v]
                cn[v] = 1.0
                sn[v] = 0.0
            for n in Fin[_p_p1]:
                if n == 0:
                    mp[b, idx_c[0]] += w_n[0] * reduce_sum(
                        qv[vr] * fn_in[ch, 0, vr] for vr in Fin.loop(vec_w)
                    )
                else:
                    for v in Fin.loop(vec_w):
                        t0[v] = x[v] * cn[v] - y[v] * sn[v]
                        t1[v] = y[v] * cn[v] + x[v] * sn[v]
                    for v in Fin.loop(vec_w):
                        cn[v] = t0[v]
                        sn[v] = t1[v]
                    mp[b, idx_c[n]] += w_n[n] * reduce_sum(
                        qv[vr] * fn_in[ch, n, vr] * cn[vr] for vr in Fin.loop(vec_w)
                    )
                    mp[b, idx_s[n]] += w_n[n] * reduce_sum(
                        qv[vr] * fn_in[ch, n, vr] * sn[vr] for vr in Fin.loop(vec_w)
                    )


@kernel
def l2p_weighted_2d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val],
    cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val],
    w_n: Arr[Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *,
    vec_w: Const[int] = 8,
):
    """2D Helmholtz :math:`O(p)` ``L2P`` combining ``fn_in`` with 2D harmonics."""
    for ch in pot.dom:
        b = box_of_chunk[ch]
        cxb = cx[b]
        cyb = cy[b]
        ir = inv_r[b]
        x = scratch((vec_w,), dtype=_T_val)
        y = scratch((vec_w,), dtype=_T_val)
        acc = scratch((vec_w,), dtype=_T_val)
        cn = scratch((vec_w,), dtype=_T_val)
        sn = scratch((vec_w,), dtype=_T_val)
        t0 = scratch((vec_w,), dtype=_T_val)
        t1 = scratch((vec_w,), dtype=_T_val)
        for v in Fin.loop(vec_w):
            x[v] = (px[ch, v] - cxb) * ir
            y[v] = (py[ch, v] - cyb) * ir
            acc[v] = 0.0
            cn[v] = 1.0
            sn[v] = 0.0
        for n in Fin[_p_p1]:
            if n == 0:
                l0 = loc[b, idx_c[0]] * w_n[0]
                for v in Fin.loop(vec_w):
                    acc[v] += l0 * fn_in[ch, 0, v]
            else:
                lc = loc[b, idx_c[n]] * w_n[n]
                ls = loc[b, idx_s[n]] * w_n[n]
                for v in Fin.loop(vec_w):
                    t0[v] = x[v] * cn[v] - y[v] * sn[v]
                    t1[v] = y[v] * cn[v] + x[v] * sn[v]
                    acc[v] += fn_in[ch, n, v] * (lc * t0[v] + ls * t1[v])
                for v in Fin.loop(vec_w):
                    cn[v] = t0[v]
                    sn[v] = t1[v]
        for v in Fin.loop(vec_w):
            pot[ch, v] = acc[v]
