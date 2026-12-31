# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportUndefinedVariable=false
"""Loopty-verified 2D & 3D PDE recurrence ``@kernel`` definitions."""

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
    let,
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


(
    _n_boxes, _n_modes, _p_p1, _n_chunks, _n_rhs, _n_tiles, _t_ch, vec_w,
) = dims("n_boxes n_modes p_p1 n_chunks n_rhs n_tiles t_ch vec_w")

_bchunks, _btiles = Ragged("bchunks"), Ragged("btiles")
_T_val = DType("T_val", default=Real, kind="floating")

def _sc(n: int, shape: tuple[Any, ...]) -> tuple[Any, ...]:
    """Allocate *n* Loopty scratch arrays of *shape* and ``_T_val`` dtype."""
    return tuple(scratch(shape, dtype=_T_val) for _ in range(n))

def _emit_rot_2d(n: Any, x: Any, y: Any, cn: Any, sn: Any, vw: int) -> None:
    """Advance 2D complex harmonic power ``(cn + i*sn) *= (x + i*y)``."""
    if n > 0:
        tmp = scratch((vw,), dtype=_T_val)
        for v in Fin.loop(vw):
            tmp[v] = x[v] * cn[v] - y[v] * sn[v]
            sn[v] = y[v] * cn[v] + x[v] * sn[v]
            cn[v] = tmp[v]

def _emit_load_3d(
    ch: Any, b: Any, px: Any, py: Any, pz: Any, cx: Any, cy: Any, cz: Any,
    inv_r: Any, x: Any, y: Any, z: Any, r2: Any, cm: Any, sm: Any, vw: int,
) -> None:
    """Load scaled 3D coordinates and initialize sectoral recurrence state."""
    for v in Fin.loop(vw):
        xv = let((px[ch, v] - cx[b]) * inv_r[b])
        yv = let((py[ch, v] - cy[b]) * inv_r[b])
        zv = let((pz[ch, v] - cz[b]) * inv_r[b])
        x[v], y[v], z[v] = xv, yv, zv
        r2[v], cm[v], sm[v] = xv * xv + yv * yv + zv * zv, 1.0, 0.0

def _emit_rot_3d(
    m: Any, sec_c: Any, x: Any, y: Any, cm: Any, sm: Any, vw: int
) -> None:
    """Advance 3D sectoral harmonic ``(cm, sm)`` from order ``m-1`` to ``m``."""
    if m > 0:
        sc = let(sec_c[m])
        tmp = scratch((vw,), dtype=_T_val)
        for v in Fin.loop(vw):
            tmp[v] = sc * (x[v] * cm[v] - y[v] * sm[v])
            sm[v] = sc * (y[v] * cm[v] + x[v] * sm[v])
            cm[v] = tmp[v]

def _emit_sh_step_3d(
    m: Any, n: Any, z: Any, r2: Any, p1: Any, p2: Any,
    a_tab: Any, b_tab: Any, sub_c: Any, vw: int,
) -> None:
    """Advance 3D solid-harmonic axial recurrence for ``n >= m`` into ``p1``."""
    if n == m:
        for v in Fin.loop(vw):
            p2[v], p1[v] = 0.0, 1.0
    if n == m + 1:
        sbc = let(sub_c[m])
        for v in Fin.loop(vw):
            p2[v] = p1[v]
            p1[v] = sbc * z[v]
    if n >= m + 2:
        an_c, bn_c = let(a_tab[m, n]), let(b_tab[m, n])
        tmp = scratch((vw,), dtype=_T_val)
        for v in Fin.loop(vw):
            tmp[v] = (an_c * z[v]) * p1[v] - (bn_c * r2[v]) * p2[v]
            p2[v] = p1[v]
            p1[v] = tmp[v]

def _emit_scale_miller(
    fn_out: Any, ch: Any, q_curr: Any, sc: Any, vw: int
) -> None:
    """Write ``n=0`` term and normalize Miller outputs ``fn_out[ch, 0..p, :]``."""
    if _p_p1 > 0:
        for v in Fin.loop(vw):
            fn_out[ch, 0, v] = q_curr[v]
    for n_s in Fin[_p_p1]:
        for v in Fin.loop(vw):
            fn_out[ch, n_s, v] = fn_out[ch, n_s, v] * sc[v]

def _emit_p2m_2d(
    box_chunks: Any, px: Any, py: Any, q: Any, fn_in: Any, cx: Any, cy: Any,
    inv_r: Any, w_n: Any, idx_c: Any, idx_s: Any, mp: Any, vw: int,
) -> None:
    """Emit 2D Laplace / Bessel-weighted ``P2M`` kernel body."""
    for b in mp.dom:
        for k0 in mp.dom[b]:
            mp[b, k0] = 0.0
        for ci in box_chunks.dom[b]:
            ch = box_chunks[b, ci]
            x, y, qv, cn, sn, t0 = _sc(6, (vw,))
            for v in Fin.loop(vw):
                x[v] = (px[ch, v] - cx[b]) * inv_r[b]
                y[v] = (py[ch, v] - cy[b]) * inv_r[b]
                qv[v], cn[v], sn[v] = q[ch, v], 1.0, 0.0
            for n in Fin[_p_p1]:
                _emit_rot_2d(n, x, y, cn, sn, vw)
                for v in Fin.loop(vw):
                    t0[v] = qv[v] * fn_in[ch, n, v] if fn_in is not None else qv[v]
                mp[b, idx_c[n]] += w_n[n] * reduce_sum(
                    t0[vr] * cn[vr] for vr in Fin.loop(vw))
                if n > 0:
                    mp[b, idx_s[n]] += w_n[n] * reduce_sum(
                        t0[vr] * sn[vr] for vr in Fin.loop(vw))

def _emit_l2p_2d(
    box_of_chunk: Any, px: Any, py: Any, fn_in: Any, cx: Any, cy: Any,
    inv_r: Any, w_n: Any, idx_c: Any, idx_s: Any, loc: Any, pot: Any, vw: int,
) -> None:
    """Emit 2D Laplace / Bessel-weighted ``L2P`` kernel body."""
    for ch in pot.dom:
        b = box_of_chunk[ch]
        x, y, acc, cn, sn = _sc(5, (vw,))
        for v in Fin.loop(vw):
            x[v] = (px[ch, v] - cx[b]) * inv_r[b]
            y[v] = (py[ch, v] - cy[b]) * inv_r[b]
            acc[v], cn[v], sn[v] = 0.0, 1.0, 0.0
        for n in Fin[_p_p1]:
            _emit_rot_2d(n, x, y, cn, sn, vw)
            lc, ls = let(loc[b, idx_c[n]] * w_n[n]), let(loc[b, idx_s[n]] * w_n[n])
            for v in Fin.loop(vw):
                tm = let(lc * cn[v] + ls * sn[v])
                acc[v] += fn_in[ch, n, v] * tm if fn_in is not None else tm
        for v in Fin.loop(vw):
            pot[ch, v] = acc[v]

def _emit_p2m_3d(
    box_tiles: Any, tile_chunks: Any, tile_valid: Any, px: Any, py: Any, pz: Any,
    q: Any, fn_in: Any, cx: Any, cy: Any, cz: Any, inv_r: Any, a_tab: Any,
    b_tab: Any, w_tab: Any, idx_c: Any, idx_s: Any, sec_c: Any, sub_c: Any,
    mp: Any, vw: int, t_cap: int, p_cap: int,
) -> None:
    """Emit 3D L1-tiled Laplace / Bessel-weighted ``P2M`` kernel body."""
    for b in mp.dom:
        for k0 in mp.dom[b]:
            mp[b, k0] = 0.0
        for ti in box_tiles.dom[b]:
            tl = box_tiles[b, ti]
            x, y, z, r2, qv, cm, sm = _sc(7, (t_cap, vw))
            mc_n, ms_n = _sc(2, (p_cap + 1, vw))
            for c0 in Fin[_t_ch]:
                ch = tile_chunks[tl, c0]
                for v in Fin.loop(vw):
                    xv = let((px[ch, v] - cx[b]) * inv_r[b])
                    yv = let((py[ch, v] - cy[b]) * inv_r[b])
                    zv = let((pz[ch, v] - cz[b]) * inv_r[b])
                    x[c0, v], y[c0, v], z[c0, v] = xv, yv, zv
                    r2[c0, v] = xv * xv + yv * yv + zv * zv
                    qv[c0, v] = q[ch, v] * tile_valid[tl, c0]
                    cm[c0, v], sm[c0, v] = 1.0, 0.0
            for m in Fin[_p_p1]:
                for n0 in Fin[_p_p1]:
                    for v in Fin.loop(vw):
                        mc_n[n0, v], ms_n[n0, v] = 0.0, 0.0
                for c1 in Fin[_t_ch]:
                    ch1 = tile_chunks[tl, c1]
                    qc, qs, p2, p1, tmp = _sc(5, (vw,))
                    if m > 0:
                        sc = let(sec_c[m])
                        for v in Fin.loop(vw):
                            tmp[v] = sc * (
                                x[c1, v] * cm[c1, v] - y[c1, v] * sm[c1, v]
                            )
                            sm[c1, v] = sc * (
                                y[c1, v] * cm[c1, v] + x[c1, v] * sm[c1, v]
                            )
                            cm[c1, v] = tmp[v]
                    for v in Fin.loop(vw):
                        qc[v], qs[v] = qv[c1, v] * cm[c1, v], qv[c1, v] * sm[c1, v]
                    for n in Fin[_p_p1]:
                        if n >= m:
                            if n == m:
                                for v in Fin.loop(vw):
                                    p2[v], p1[v] = 0.0, 1.0
                            if n == m + 1:
                                sbc = let(sub_c[m])
                                for v in Fin.loop(vw):
                                    p2[v] = p1[v]
                                    p1[v] = sbc * z[c1, v]
                            if n >= m + 2:
                                an_c, bn_c = let(a_tab[m, n]), let(b_tab[m, n])
                                for v in Fin.loop(vw):
                                    tmp[v] = (
                                        (an_c * z[c1, v]) * p1[v]
                                        - (bn_c * r2[c1, v]) * p2[v]
                                    )
                                    p2[v] = p1[v]
                                    p1[v] = tmp[v]
                            for v in Fin.loop(vw):
                                wn = let(
                                    fn_in[ch1, n, v] * p1[v]
                                    if fn_in is not None else p1[v]
                                )
                                mc_n[n, v] += qc[v] * wn
                                ms_n[n, v] += qs[v] * wn
                for n1 in Fin[_p_p1]:
                    if n1 >= m:
                        mp[b, idx_c[m, n1]] += w_tab[m, n1] * reduce_sum(
                            mc_n[n1, vr] for vr in Fin.loop(vw))
                        if m > 0:
                            mp[b, idx_s[m, n1]] += w_tab[m, n1] * reduce_sum(
                                ms_n[n1, vr] for vr in Fin.loop(vw))

def _emit_l2p_3d(
    box_of_chunk: Any, px: Any, py: Any, pz: Any, fn_in: Any, cx: Any, cy: Any,
    cz: Any, inv_r: Any, a_tab: Any, b_tab: Any, w_tab: Any, idx_c: Any,
    idx_s: Any, sec_c: Any, sub_c: Any, loc: Any, pot: Any, vw: int,
) -> None:
    """Emit 3D Laplace / Bessel-weighted ``L2P`` kernel body."""
    for ch in pot.dom:
        b = box_of_chunk[ch]
        x, y, z, r2, acc, cm, sm, p2, p1, sc_a, ss_a = _sc(11, (vw,))
        _emit_load_3d(
            ch, b, px, py, pz, cx, cy, cz, inv_r, x, y, z, r2, cm, sm, vw)
        for v in Fin.loop(vw):
            acc[v] = 0.0
        for m in Fin[_p_p1]:
            _emit_rot_3d(m, sec_c, x, y, cm, sm, vw)
            for v in Fin.loop(vw):
                sc_a[v], ss_a[v] = 0.0, 0.0
            for n in Fin[_p_p1]:
                if n >= m:
                    _emit_sh_step_3d(m, n, z, r2, p1, p2, a_tab, b_tab, sub_c, vw)
                    lcn = let(loc[b, idx_c[m, n]] * w_tab[m, n])
                    lsn = let(loc[b, idx_s[m, n]] * w_tab[m, n])
                    for v in Fin.loop(vw):
                        wf = let(
                            fn_in[ch, n, v] * p1[v] if fn_in is not None else p1[v]
                        )
                        sc_a[v] += lcn * wf
                        ss_a[v] += lsn * wf
            for v in Fin.loop(vw):
                acc[v] += sc_a[v] * cm[v] + ss_a[v] * sm[v]
        for v in Fin.loop(vw):
            pot[ch, v] = acc[v]

@kernel
def apply_2term_stencil_loopty_kernel(
    mat: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    c0: Arr[Fin[_n_modes], Fin[_n_modes]], v0: Arr[Fin[_n_modes], _T_val],
    c1: Arr[Fin[_n_modes], Fin[_n_modes]], v1: Arr[Fin[_n_modes], _T_val],
    out: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
):
    """Apply an exact 2-term :math:`O(p^2)` sparse differentiation stencil."""
    for b in out.dom:
        for k in out.dom[b]:
            out[b, k] = mat[b, c0[k]] * v0[k] + mat[b, c1[k]] * v1[k]

@kernel
def p2m_laplace_2d_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val], w_n: Arr[Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]], idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val], *, vec_w: Const[int] = 8,
):
    """2D Laplace :math:`O(p)` scattered ``P2M``."""
    _emit_p2m_2d(
        box_chunks, px, py, q, None, cx, cy, inv_r, w_n, idx_c, idx_s, mp, vec_w)

@kernel
def p2m_weighted_2d_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val], w_n: Arr[Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]], idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val], *, vec_w: Const[int] = 8,
):
    """2D Bessel-weighted :math:`O(p)` scattered ``P2M``."""
    _emit_p2m_2d(
        box_chunks, px, py, q, fn_in, cx, cy, inv_r, w_n, idx_c, idx_s, mp, vec_w)

@kernel
def l2p_laplace_2d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val], w_n: Arr[Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]], idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val], *, vec_w: Const[int] = 8,
):
    """2D Laplace :math:`O(p)` scattered ``L2P``."""
    _emit_l2p_2d(
        box_of_chunk, px, py, None, cx, cy, inv_r, w_n, idx_c, idx_s, loc, pot,
        vec_w)

@kernel
def l2p_weighted_2d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    inv_r: Arr[Fin[_n_boxes], _T_val], w_n: Arr[Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_n_modes]], idx_s: Arr[Fin[_p_p1], Fin[_n_modes]],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val], *, vec_w: Const[int] = 8,
):
    """2D Bessel-weighted :math:`O(p)` scattered ``L2P``."""
    _emit_l2p_2d(
        box_of_chunk, px, py, fn_in, cx, cy, inv_r, w_n, idx_c, idx_s, loc, pot,
        vec_w)

@kernel
def miller_bessel_2d_loopty_kernel(
    n_half: Nat, k_val: _T_val,
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    fn_out: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    *, vec_w: Const[int] = 8, h_cap: Const[int] = 96,
):
    """Miller downward cylindrical Bessel :math:`f_n^{(2D)}(kr)` with Neumann sum."""
    for ch in fn_out.dom:
        b = box_of_chunk[ch]
        z2_b, q_next, q_curr, neumann, tmp = _sc(5, (vec_w,))
        w_ev = scratch((h_cap, vec_w), dtype=_T_val)
        for v in Fin.loop(vec_w):
            dxv, dyv = let(px[ch, v] - cx[b]), let(py[ch, v] - cy[b])
            z2_b[v] = (k_val * k_val) * (dxv * dxv + dyv * dyv)
            w_ev[0, v], q_next[v], q_curr[v], neumann[v] = 1.0, 0.0, 1.0, 0.0
        for kk in Fin[n_half]:
            k1 = kk + 1
            if k1 < h_cap:
                c_ev = 0.25 / ((2.0 * k1 - 1.0) * (2.0 * k1))
                for v in Fin.loop(vec_w):
                    w_ev[k1, v] = w_ev[kk, v] * (c_ev * z2_b[v])
        for s_step in Fin[n_half]:
            kc = n_half - s_step
            n_ev, n_od = 2 * kc, 2 * kc - 1
            if n_ev < _p_p1:
                for v in Fin.loop(vec_w):
                    fn_out[ch, n_ev, v] = q_curr[v]
            if kc < h_cap:
                for v in Fin.loop(vec_w):
                    neumann[v] += 2.0 * w_ev[kc, v] * q_curr[v]
            c_e = 0.25 / (n_ev * (n_ev + 1.0))
            for v in Fin.loop(vec_w):
                tmp[v] = q_curr[v] - (c_e * z2_b[v]) * q_next[v]
                q_next[v] = q_curr[v]
                q_curr[v] = tmp[v]
            if n_od < _p_p1:
                for v in Fin.loop(vec_w):
                    fn_out[ch, n_od, v] = q_curr[v]
            c_o = 0.25 / (n_od * (n_od + 1.0))
            for v in Fin.loop(vec_w):
                tmp[v] = q_curr[v] - (c_o * z2_b[v]) * q_next[v]
                q_next[v] = q_curr[v]
                q_curr[v] = tmp[v]
        for v in Fin.loop(vec_w):
            neumann[v] = 1.0 / (neumann[v] + q_curr[v])
        _emit_scale_miller(fn_out, ch, q_curr, neumann, vec_w)

@kernel
def p2m_laplace_3d_loopty_kernel(
    box_tiles: Arr[Fin[_n_boxes], _btiles, Fin[_n_tiles]],
    tile_chunks: Arr[Fin[_n_tiles], Fin[_t_ch], Fin[_n_chunks]],
    tile_valid: Arr[Fin[_n_tiles], Fin[_t_ch], _T_val],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val], inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val], sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *, vec_w: Const[int] = 8, t_cap: Const[int] = 8, p_cap: Const[int] = 36,
):
    """3D Laplace :math:`O(p^2)` L1-tiled ``P2M``."""
    if _p_p1 <= p_cap + 1 and _t_ch <= t_cap:
        _emit_p2m_3d(
            box_tiles, tile_chunks, tile_valid, px, py, pz, q, None, cx, cy, cz,
            inv_r, a_tab, b_tab, w_tab, idx_c, idx_s, sec_c, sub_c, mp, vec_w,
            t_cap, p_cap)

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
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val], inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val], sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    *, vec_w: Const[int] = 8, t_cap: Const[int] = 8, p_cap: Const[int] = 36,
):
    """3D Bessel-weighted :math:`O(p^2)` L1-tiled ``P2M``."""
    if _p_p1 <= p_cap + 1 and _t_ch <= t_cap:
        _emit_p2m_3d(
            box_tiles, tile_chunks, tile_valid, px, py, pz, q, fn_in, cx, cy, cz,
            inv_r, a_tab, b_tab, w_tab, idx_c, idx_s, sec_c, sub_c, mp, vec_w,
            t_cap, p_cap)

@kernel
def l2p_laplace_3d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val], inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val], sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val], *, vec_w: Const[int] = 8,
):
    """3D Laplace :math:`O(p^2)` scattered ``L2P``."""
    _emit_l2p_3d(
        box_of_chunk, px, py, pz, None, cx, cy, cz, inv_r, a_tab, b_tab, w_tab,
        idx_c, idx_s, sec_c, sub_c, loc, pot, vec_w)

@kernel
def l2p_weighted_3d_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    fn_in: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val], inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val], sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[vec_w], _T_val], *, vec_w: Const[int] = 8,
):
    """3D Bessel-weighted :math:`O(p^2)` scattered ``L2P``."""
    _emit_l2p_3d(
        box_of_chunk, px, py, pz, fn_in, cx, cy, cz, inv_r, a_tab, b_tab, w_tab,
        idx_c, idx_s, sec_c, sub_c, loc, pot, vec_w)

@kernel
def p2m_laplace_3d_mrhs_loopty_kernel(
    box_chunks: Arr[Fin[_n_boxes], _bchunks, Fin[_n_chunks]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    q_rhs: Arr[Fin[_n_rhs], Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val], inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val], sub_c: Arr[Fin[_p_p1], _T_val],
    mp: Arr[Fin[_n_boxes], Fin[_n_rhs], Fin[_n_modes], _T_val],
    *, vec_w: Const[int] = 8,
):
    """Multi-channel 3D Laplace ``P2M`` sharing one solid-harmonic recurrence."""
    for b in mp.dom:
        for r0 in mp.dom[b]:
            for k0 in mp.dom[b, r0]:
                mp[b, r0, k0] = 0.0
        for ci in box_chunks.dom[b]:
            ch = box_chunks[b, ci]
            x, y, z, r2, cm, sm, p2, p1 = _sc(8, (vec_w,))
            _emit_load_3d(
                ch, b, px, py, pz, cx, cy, cz, inv_r, x, y, z, r2, cm, sm, vec_w)
            for m in Fin[_p_p1]:
                _emit_rot_3d(m, sec_c, x, y, cm, sm, vec_w)
                for n in Fin[_p_p1]:
                    if n >= m:
                        _emit_sh_step_3d(
                            m, n, z, r2, p1, p2, a_tab, b_tab, sub_c, vec_w)
                        for r in Fin[_n_rhs]:
                            mp[b, r, idx_c[m, n]] += w_tab[m, n] * reduce_sum(
                                q_rhs[r, ch, vr] * p1[vr] * cm[vr]
                                for vr in Fin.loop(vec_w))
                            if m > 0:
                                mp[b, r, idx_s[m, n]] += w_tab[m, n] * reduce_sum(
                                    q_rhs[r, ch, vr] * p1[vr] * sm[vr]
                                    for vr in Fin.loop(vec_w))

@kernel
def l2p_laplace_3d_mrhs_loopty_kernel(
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val], inv_r: Arr[Fin[_n_boxes], _T_val],
    a_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    b_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    w_tab: Arr[Fin[_p_p1], Fin[_p_p1], _T_val],
    idx_c: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    idx_s: Arr[Fin[_p_p1], Fin[_p_p1], Fin[_n_modes]],
    sec_c: Arr[Fin[_p_p1], _T_val], sub_c: Arr[Fin[_p_p1], _T_val],
    loc: Arr[Fin[_n_boxes], Fin[_n_rhs], Fin[_n_modes], _T_val],
    pot: Arr[Fin[_n_chunks], Fin[_n_rhs], Fin[vec_w], _T_val],
    *, vec_w: Const[int] = 8, rhs_cap: Const[int] = 12,
):
    """Multi-channel 3D Laplace ``L2P`` sharing one solid-harmonic recurrence."""
    if _n_rhs <= rhs_cap:
        for ch in pot.dom:
            b = box_of_chunk[ch]
            x, y, z, r2, cm, sm, p2, p1 = _sc(8, (vec_w,))
            acc, sc_a, ss_a = _sc(3, (rhs_cap, vec_w))
            _emit_load_3d(
                ch, b, px, py, pz, cx, cy, cz, inv_r, x, y, z, r2, cm, sm, vec_w)
            for r0 in Fin[_n_rhs]:
                for v in Fin.loop(vec_w):
                    acc[r0, v] = 0.0
            for m in Fin[_p_p1]:
                _emit_rot_3d(m, sec_c, x, y, cm, sm, vec_w)
                for r0 in Fin[_n_rhs]:
                    for v in Fin.loop(vec_w):
                        sc_a[r0, v], ss_a[r0, v] = 0.0, 0.0
                for n in Fin[_p_p1]:
                    if n >= m:
                        _emit_sh_step_3d(
                            m, n, z, r2, p1, p2, a_tab, b_tab, sub_c, vec_w)
                        for r in Fin[_n_rhs]:
                            lcn = let(loc[b, r, idx_c[m, n]] * w_tab[m, n])
                            lsn = let(loc[b, r, idx_s[m, n]] * w_tab[m, n])
                            for v in Fin.loop(vec_w):
                                sc_a[r, v] += lcn * p1[v]
                                ss_a[r, v] += lsn * p1[v]
                for r in Fin[_n_rhs]:
                    for v in Fin.loop(vec_w):
                        acc[r, v] += sc_a[r, v] * cm[v] + ss_a[r, v] * sm[v]
            for r1 in Fin[_n_rhs]:
                for v in Fin.loop(vec_w):
                    pot[ch, r1, v] = acc[r1, v]

@kernel
def miller_bessel_3d_loopty_kernel(
    n_miller: Nat, param: _T_val, exp_shift: _T_val,
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    fn_out: Arr[Fin[_n_chunks], Fin[_p_p1], Fin[vec_w], _T_val],
    *, vec_w: Const[int] = 8, is_yukawa: Const[int] = 0,
):
    """Miller downward recurrence for reduced 3D spherical Bessel factors."""
    for ch in fn_out.dom:
        b = box_of_chunk[ch]
        z_b, z2_b, q_next, q_curr, ov_s, sc_b, tmp = _sc(7, (vec_w,))
        for v in Fin.loop(vec_w):
            dx, dy = let(px[ch, v] - cx[b]), let(py[ch, v] - cy[b])
            dz = let(pz[ch, v] - cz[b])
            z2_b[v] = (param * param) * (dx * dx + dy * dy + dz * dz)
            z_b[v], q_next[v], q_curr[v] = l_sqrt(z2_b[v]), 0.0, 1.0
        for k_step in Fin[n_miller]:
            ni = let(n_miller - k_step)
            if ni < _p_p1:
                for v in Fin.loop(vec_w):
                    fn_out[ch, ni, v] = q_curr[v]
            cf = let(1.0 / ((2.0 * ni + 1.0) * (2.0 * ni + 3.0)))
            for v in Fin.loop(vec_w):
                if is_yukawa == 1:
                    tmp[v] = q_curr[v] + (cf * z2_b[v]) * q_next[v]
                else:
                    tmp[v] = q_curr[v] - (cf * z2_b[v]) * q_next[v]
                ov_s[v] = l_where(l_abs(tmp[v]) > 1.0e16, 1.0e-16, 1.0)
                q_next[v] = q_curr[v] * ov_s[v]
                q_curr[v] = tmp[v] * ov_s[v]
            if ni < _p_p1:
                for j_s in Fin[_p_p1]:
                    if j_s >= ni:
                        for v in Fin.loop(vec_w):
                            fn_out[ch, j_s, v] = fn_out[ch, j_s, v] * ov_s[v]
        for v in Fin.loop(vec_w):
            zv0, z2v = let(z_b[v]), let(z2_b[v])
            zs = let(l_where(zv0 < 0.05, 1.0, zv0))
            if is_yukawa == 1:
                py_s = 1.0 / 120.0 + z2v * (1.0 / 5040.0 + z2v / 362880.0)
                f0s = l_exp(-exp_shift) * (1.0 + z2v * (1.0 / 6.0 + z2v * py_s))
                f0l = (l_exp(zs - exp_shift) - l_exp(-zs - exp_shift)) / (2.0 * zs)
                sc_b[v] = l_where(zv0 < 0.05, f0s, f0l) / q_curr[v]
            else:
                p0 = 1.0 / 120.0 - z2v * (1.0 / 5040.0 - z2v / 362880.0)
                p1_s = 1.0 / 280.0 - z2v * (1.0 / 15120.0 - z2v / 1330560.0)
                f0v = l_where(zv0 < 0.05, 1.0 - z2v * (1.0 / 6.0 - z2v * p0),
                              l_sin(zs) / zs)
                f1v = l_where(zv0 < 0.05, 1.0 - z2v * (0.1 - z2v * p1_s),
                              3.0 * (l_sin(zs) - zs * l_cos(zs)) / (zs * zs * zs))
                u0 = let(l_abs(q_curr[v]) >= 0.5 * l_abs(q_next[v]))
                d0, d1 = l_where(u0, q_curr[v], 1.0), l_where(u0, 1.0, q_next[v])
                sc_b[v] = l_where(u0, f0v / d0, f1v / d1)
        _emit_scale_miller(fn_out, ch, q_curr, sc_b, vec_w)

@kernel
def affine_gauge_3d_loopty_kernel(
    l_inv: Arr[Fin[3], Fin[3], _T_val], b_tilde: Arr[Fin[3], _T_val],
    box_of_chunk: Arr[Fin[_n_chunks], Fin[_n_boxes]],
    px: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    py: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    pz: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    cx: Arr[Fin[_n_boxes], _T_val], cy: Arr[Fin[_n_boxes], _T_val],
    cz: Arr[Fin[_n_boxes], _T_val],
    xt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    yt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    zt_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    gauge_out: Arr[Fin[_n_chunks], Fin[vec_w], _T_val],
    *, vec_w: Const[int] = 8,
):
    """Fused 3D affine coordinate transform and exponential drift gauge."""
    for ch in xt_out.dom:
        b = box_of_chunk[ch]
        for v in Fin.loop(vec_w):
            dx, dy = let(px[ch, v] - cx[b]), let(py[ch, v] - cy[b])
            dz = let(pz[ch, v] - cz[b])
            xt = let(l_inv[0, 0] * dx + l_inv[0, 1] * dy + l_inv[0, 2] * dz)
            yt = let(l_inv[1, 0] * dx + l_inv[1, 1] * dy + l_inv[1, 2] * dz)
            zt = let(l_inv[2, 0] * dx + l_inv[2, 1] * dy + l_inv[2, 2] * dz)
            xt_out[ch, v], yt_out[ch, v], zt_out[ch, v] = xt, yt, zt
            gauge_out[ch, v] = l_exp(
                -(b_tilde[0] * xt + b_tilde[1] * yt + b_tilde[2] * zt))
