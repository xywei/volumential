# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Shared constants, Loopty symbolic domains, type aliases, and math helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import Arr, Distinct, DType, Fin, Ragged, dims, let, scratch
from loopty.math import cast, exp, fmax, sinh, sqrt, where


#: Fixed SIMD tile width for adaptive List-1/3/4 tiled P2P kernels.
P2P_TILE_WIDTH: int = 16
_PW, _SQRT2 = P2P_TILE_WIDTH, 1.41421356237309504880

#: Degree-10 Taylor coefficients for ``exp(y)`` on ``|y| <= 0.125``.
_EXP_HORNER_C10: tuple[float, ...] = (
    1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0,
    1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0,
)

(
    _n_src_af, _n_tgt_af, _n_stiles_af, _n_ttiles_af, _n_leaves_af, _n_boxes_af,
    _n_act_af, _n_act_s_af, _n_act_t_af, _n_ord_af, _n_ord1_af, _n_sh_af, _n_bw_af,
    _n_ch_af, _n_ch_re_af, _n_ch_im_af, _n_lam_af, _n_ke_af, _n_ko_af, _n_exp_af,
    _n_cpos_af, _n_cneg_af, _n_mil_af, _n_m2d_af,
) = dims(
    "n_src_af n_tgt_af n_stiles_af n_ttiles_af n_leaves_af n_boxes_af n_act_af "
    "n_act_s_af n_act_t_af n_ord_af n_ord1_af n_sh_af n_bw_af n_ch_af n_ch_re_af "
    "n_ch_im_af n_lam_af n_ke_af n_ko_af n_exp_af n_cpos_af n_cneg_af n_mil_af "
    "n_m2d_af"
)

_tile_nbrs_af, _leaf_pts_af = Ragged("tile_nbrs_af"), Ragged("leaf_pts_af")
_l2_nbrs_af, _l3_boxes_af = Ragged("l2_nbrs_af"), Ragged("l3_boxes_af")
_l4_tiles_af, _cone_pos_af = Ragged("l4_tiles_af"), Ragged("cone_pos_af")
_cone_neg_af, _ring_modes_af = Ragged("cone_neg_af"), Ragged("ring_modes_af")
_T_af = _Sc = _T = DType("T_af")
_A, _F = Arr, Fin

_b, _a, _l = _F[_n_boxes_af], _F[_n_act_af], _F[_n_leaves_af]
_As, _At = _A[_F[_n_src_af], _T], _A[_F[_n_tgt_af], _T]
_Al, _Ab, _Aact, _Amil = _A[_l, _T], _A[_b, _T], _A[_a, _T], _A[_F[_n_mil_af], _T]
_Alp, _Aln = _A[_l, _leaf_pts_af, _T], _A[_l, _tile_nbrs_af, _T]
_Att, _Ast = _A[_F[_n_ttiles_af], _F[_PW], _T], _A[_F[_n_stiles_af], _F[_PW], _T]
_AactT, _AactSh = _A[_a, _F[_PW], _T], _A[_a, _F[_n_sh_af], _T]
_Aord, _Aord1 = _A[_F[_n_ord_af], _T], _A[_F[_n_ord1_af], _T]
_Aord2 = _A[_F[_n_ord1_af], _F[_n_ord1_af], _T]
_Ash, _AshI = _A[_F[_n_sh_af], _T], _A[_F[_n_sh_af], _F[_n_sh_af]]
_AordShI = _A[_F[_n_ord1_af], _F[_n_ord1_af], _F[_n_sh_af]]
_AbSh, _AbOrd1 = _A[_b, _F[_n_sh_af], _T], _A[_b, _F[_n_ord1_af], _T]
_AbM2d, _AactM2d = _A[_b, _F[_n_m2d_af], _T], _A[_a, _F[_n_m2d_af], _T]
_AactSExp = _A[_F[_n_act_s_af], _F[_n_exp_af], _T]
_AactTExp = _A[_F[_n_act_t_af], _F[_n_exp_af], _T]
_AlB, _ADeg = _A[_l, _b], _A[_F[_n_sh_af], _F[_n_ord1_af]]
_AlBD, _AactBD = _A[_l, Distinct[_b]], _A[_a, Distinct[_b]]


def _finish_schedule(sched: Any, par: str, target: str, parallel: bool) -> Any:
    """Apply parallel loop schedule and host ISA for *target*."""
    if target == "c":
        s = sched.parallel(sched.loop(par)) if parallel else sched
        return s.with_host_isa()
    return sched.on_groups(sched.loop(par), axis=0) if target == "opencl" else sched


def _horner_exp10(yv: Any) -> Any:
    """Evaluate degree-10 Taylor polynomial of ``exp(yv)`` via Horner's rule."""
    p = _EXP_HORNER_C10[0] * yv + _EXP_HORNER_C10[1]
    for c_val in _EXP_HORNER_C10[2:]:
        p = p * yv + c_val
    return p


def _fast_inv_sqrt_expr(r2_v: Any, *, is_f64: bool) -> Any:
    """Emit branchless ``1 / sqrt(r2)`` (0 at ``r2 == 0``), exact to 53 bits."""
    r2s = let(where(r2_v > 0.0, r2_v, 1.0))
    if not is_f64:
        return where(r2_v > 0.0, 1.0, 0.0) / sqrt(r2s)
    y0 = let(cast(np.float32(1.0) / sqrt(cast(r2s, np.float32)), np.float64))
    y1 = let(y0 * (1.5 - 0.5 * r2s * (y0 * y0)))
    y2 = let(y1 * (1.5 - 0.5 * r2s * (y1 * y1)))
    return where(r2_v > 0.0, 1.0, 0.0) * y2


def _alloc_sh_work(p_dom: Any, n_ord1: Any, dtype: Any) -> tuple[Any, ...]:
    """Allocate 1D Schmidt recurrence scratch ``(cm, sm, c_n, s_n)``."""
    ds = (p_dom, p_dom, _F[n_ord1 + 1], _F[n_ord1 + 1])
    return tuple(scratch((d,), dtype=dtype) for d in ds)


def _alloc_cart_work(p_dom: Any) -> tuple[Any, ...]:
    """Allocate List-3/List-4 Cartesian work ``(cm, sm, c_n, s_n, rp, gn)``."""
    return (
        *_alloc_sh_work(p_dom, _n_ord1_af, _T),
        scratch((_F[_n_ord1_af + 2],), dtype=_T),
        scratch((_F[_n_ord1_af + 1],), dtype=_T),
    )


def _emit_reduced_bessel_i_3d_cf(
    z_val: Any, miller_c: Any, ratio: Any, fn: Any,
    ord_out_dom: Any, mil_dom: Any, n_mil: Any = _n_mil_af,
) -> None:
    """Compute overflow-free reduced spherical Bessel ``f_n(z)`` via ratio CF."""
    z2, ratio[n_mil] = let(z_val * z_val), 0.0
    for step in mil_dom:
        k = let(n_mil - 1 - step)
        ratio[k] = 1.0 / (1.0 + (miller_c[k] * z2) * ratio[k + 1])
    fn[0] = let(where(
        z_val < 1.0e-3, 1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0)),
        sinh(z_val) / where(z_val >= 1.0e-3, z_val, 1.0),
    ))
    for n_idx in ord_out_dom:
        fn[n_idx + 1] = fn[n_idx] * ratio[n_idx]


def _emit_unit_vec_and_gn(
    dx: Any, dy: Any, dz: Any, inv_h: Any, k_coef: Any, kappa: Any,
    rp_arr: Any, gn: Any, p_dom: Any, ord_dom: Any, *, is_yukawa: bool,
) -> tuple[Any, Any, Any]:
    """Compute unit direction, ``1/r^(n+1)`` powers, and Bessel ``g_n``."""
    xh, yh, zh = let(dx * inv_h), let(dy * inv_h), let(dz * inv_h)
    r_inv = let(1.0 / sqrt(fmax(xh * xh + yh * yh + zh * zh, 1.0e-300)))
    rp_arr[0] = r_inv
    for nr in p_dom:
        rp_arr[nr + 1] = rp_arr[nr] * r_inv
    if is_yukawa:
        zv = let(kappa * let(sqrt(dx * dx + dy * dy + dz * dz)))
        ez, z2 = let(exp(-zv)), let(zv * zv)
        gn[0], gn[1] = ez, ez * (1.0 + zv)
        for ng in ord_dom:
            gn[ng + 2] = gn[ng + 1] + (k_coef[ng] * z2) * gn[ng]
    else:
        for ng in ord_dom:
            gn[ng] = 1.0 + 0.0 * k_coef[ng]
        gn[_n_ord_af], gn[_n_ord1_af] = 1.0, 1.0
    return let(xh * r_inv), let(yh * r_inv), let(zh * r_inv)


def _emit_sh_recurrence(
    xh: Any, yh: Any, zh: Any, r2: Any, a_mat: Any, b_mat: Any, sec_c: Any,
    cm: Any, sm: Any, c_n: Any, s_n: Any, p_dom: Any, ord_dom: Any, cb: Any,
) -> None:
    """Run Schmidt sectoral + Legendre recurrence and invoke ``cb(n, m, cv, sv)``."""
    cm[0], sm[0], c_n[0], s_n[0] = 1.0, 0.0, 0.0, 0.0
    for mi in ord_dom:
        sc = let(sec_c[mi])
        cm[mi + 1] = sc * (xh * cm[mi] - yh * sm[mi])
        sm[mi + 1] = sc * (yh * cm[mi] + xh * sm[mi])
    for m in p_dom:
        c_n[m + 1], s_n[m + 1] = cm[m], sm[m]
        cb(m, m, cm[m], sm[m])
        for n in p_dom:
            if n > m:
                az = let(a_mat[n, m] * zh)
                br = let(b_mat[n, m] * r2) if r2 is not None else let(b_mat[n, m])
                c_n[n + 1] = az * c_n[n] - br * c_n[n - 1]
                s_n[n + 1] = az * s_n[n] - br * s_n[n - 1]
                cb(n, m, let(c_n[n + 1]), let(s_n[n + 1]))


def _emit_sh_unpack(
    src: Any, b: Any, sh_cos: Any, sh_sin: Any, lc: Any, ls: Any,
    p_dom: Any, ord_dom: Any, *, n_ch: int = 1,
) -> None:
    """Unpack flat SH coefficients into 2D ``(lc, ls)`` with ``sqrt(2)``."""
    if n_ch == 1:
        for n0 in p_dom:
            lc[n0, 0], ls[n0, 0] = src[b, sh_cos[n0, 0]], 0.0
            for m0 in ord_dom:
                lc[n0, m0 + 1] = src[b, sh_cos[n0, m0 + 1]] * _SQRT2
                ls[n0, m0 + 1] = src[b, sh_sin[n0, m0 + 1]] * _SQRT2
    else:
        for k0 in _F.loop(n_ch):
            for n0 in p_dom:
                lc[k0, n0, 0], ls[k0, n0, 0] = src[b, k0, sh_cos[n0, 0]], 0.0
                for m0 in ord_dom:
                    lc[k0, n0, m0 + 1] = src[b, k0, sh_cos[n0, m0 + 1]] * _SQRT2
                    ls[k0, n0, m0 + 1] = src[b, k0, sh_sin[n0, m0 + 1]] * _SQRT2


def _emit_sh_pack(
    mp_c: Any, mp_s: Any, sh_cos: Any, sh_sin: Any, dst: Any, b: Any,
    p_dom: Any, ord_dom: Any, *, add: bool = False, scale_m: float = 1.0,
) -> None:
    """Pack 2D ``(mp_c, mp_s)`` into flat SH array ``dst``."""
    def _w(idx: Any, val: Any) -> None:
        if b is None:
            dst[idx] = val
        else:
            dst[b, idx] = (dst[b, idx] + val) if add else val
    for n1 in p_dom:
        _w(sh_cos[n1, 0], mp_c[n1, 0])
        for m1 in ord_dom:
            if m1 + 1 <= n1:
                _w(sh_cos[n1, m1 + 1], mp_c[n1, m1 + 1] * scale_m)
                _w(sh_sin[n1, m1 + 1], mp_s[n1, m1 + 1] * scale_m)


def _emit_sh_p2m_accum(
    xh: Any, yh: Any, zh: Any, r2: Any, a_mat: Any, b_mat: Any, sec_c: Any,
    cm: Any, sm: Any, c_n: Any, s_n: Any, mp_c: Any, mp_s: Any,
    p_dom: Any, ord_dom: Any, *, qi: Any = None, w_n: Any = None,
) -> None:
    """Accumulate one point into 2D Schmidt ``(mp_c, mp_s)`` scratch."""
    def _acc(n: Any, m: Any, cv: Any, sv: Any) -> None:
        wm = let(where(m == 0, 1.0, _SQRT2) * (qi if qi is not None else 1.0))
        fac = (wm * w_n[n]) if w_n is not None else wm
        mp_c[n, m] += fac * cv
        mp_s[n, m] += fac * sv
    _emit_sh_recurrence(
        xh, yh, zh, r2, a_mat, b_mat, sec_c, cm, sm, c_n, s_n, p_dom, ord_dom, _acc
    )


def _emit_sh_l2p_eval(
    xh: Any, yh: Any, zh: Any, r2: Any, a_mat: Any, b_mat: Any, sec_c: Any,
    cm: Any, sm: Any, c_n: Any, s_n: Any, lc: Any, ls: Any, p_dom: Any,
    ord_dom: Any, out_arr: Any, *, n_ch: int = 1, fn: Any = None,
    per_deg: bool = False,
) -> None:
    """Contract 2D Schmidt ``(lc, ls)`` at one target point into ``out_arr``."""
    def _term(n: Any, m: Any, cv: Any, sv: Any) -> None:
        if n_ch == 1:
            t = lc[n, m] * cv + ls[n, m] * sv
            out_arr[0] += t * fn[n] if fn is not None else t
        else:
            for k in _F.loop(n_ch):
                t = lc[k, n, m] * cv + ls[k, n, m] * sv
                if per_deg:
                    out_arr[k, n] += t
                else:
                    out_arr[k] += t
    _emit_sh_recurrence(
        xh, yh, zh, r2, a_mat, b_mat, sec_c, cm, sm, c_n, s_n, p_dom, ord_dom, _term
    )


def _emit_schmidt_leaf_body(
    li: Any, b: Any, cx: Any, cy: Any, cz: Any, ih: Any, x: Any, y: Any, z: Any,
    q_or_loc: Any, a_mat: Any, b_mat: Any, sec_c: Any, sh_cos_idx: Any,
    sh_sin_idx: Any, out: Any, *, miller_c: Any = None, kappa: Any = None,
    scale: Any = None, is_yukawa: bool = False, is_l2p: bool = False,
    add: bool = False, n_ord1: Any = _n_ord1_af, n_mil: Any = _n_mil_af,
    dt: Any = _T_af,
) -> None:
    """Emit unified 3D Schmidt solid-harmonic leaf body for P2M or L2P."""
    p_dom, ord_dom = a_mat.dom, sec_c.dom
    c2, s2 = (scratch((p_dom, p_dom), dtype=dt) for _ in range(2))
    cm, sm, c_n, s_n = _alloc_sh_work(p_dom, n_ord1, dt)
    fn, ratio = (
        (scratch((p_dom,), dtype=dt), scratch((_F[n_mil + 1],), dtype=dt))
        if is_yukawa else (None, None)
    )
    acc = scratch((_F[1],), dtype=dt) if is_l2p else None
    if is_l2p:
        _emit_sh_unpack(q_or_loc, b, sh_cos_idx, sh_sin_idx, c2, s2, p_dom, ord_dom)
    else:
        for n0 in p_dom:
            for m0 in p_dom:
                c2[n0, m0], s2[n0, m0] = 0.0, 0.0
    if not is_yukawa and miller_c is not None:
        (s2 if is_l2p else c2)[0, 0] = 0.0 * miller_c[0]
    cbx, cby, cbz = let(cx[li]), let(cy[li]), let(cz[li])
    for i in x.dom[li]:
        dx, dy, dz = let(x[li, i] - cbx), let(y[li, i] - cby), let(z[li, i] - cbz)
        xh, yh, zh = let(dx * ih), let(dy * ih), let(dz * ih)
        r2 = let(xh * xh + yh * yh + zh * zh)
        if is_yukawa and miller_c is not None:
            _emit_reduced_bessel_i_3d_cf(
                kappa * let(sqrt(dx * dx + dy * dy + dz * dz)),
                miller_c, ratio, fn, ord_dom, miller_c.dom, n_mil=n_mil,
            )
        if acc is not None:
            acc[0] = 0.0
            _emit_sh_l2p_eval(
                xh, yh, zh, r2, a_mat, b_mat, sec_c, cm, sm, c_n, s_n, c2, s2,
                p_dom, ord_dom, acc, fn=fn,
            )
            out[li, i] = (
                (out[li, i] + scale * acc[0]) if scale is not None else acc[0]
            )
        else:
            _emit_sh_p2m_accum(
                xh, yh, zh, r2, a_mat, b_mat, sec_c, cm, sm, c_n, s_n,
                c2, s2, p_dom, ord_dom, qi=let(q_or_loc[li, i]), w_n=fn,
            )
    if not is_l2p:
        _emit_sh_pack(
            c2, s2, sh_cos_idx, sh_sin_idx, out, b, p_dom, ord_dom, add=add
        )


def _emit_yukawa_full_leaf(
    li: Any, leaf_box: Any, cx: Any, cy: Any, cz: Any, inv_h: Any, gamma2_arr: Any,
    x: Any, y: Any, z: Any, a_mat: Any, b_mat: Any, sec_c: Any, miller_c: Any,
    sh_cos_idx: Any, sh_sin_idx: Any, deg_of_sh: Any, inv_2n3: Any,
    dx_c0: Any, dx_c1: Any, dx_v0: Any, dx_v1: Any, dy_c0: Any, dy_c1: Any,
    dy_v0: Any, dy_v1: Any, dz_c0: Any, dz_v0: Any, kappa: Any, sh_arr: Any,
    *, is_l2p: bool, q: Any = None, dx_d: Any = None, dy_d: Any = None,
    dz_d: Any = None, w_chg: Any = None, w_dip: Any = None, scale: Any = None,
    pot: Any = None, gx: Any = None, gy: Any = None, gz: Any = None,
) -> None:
    """Emit unified 3D adaptive Yukawa full P2M (chg+dip) or L2P (pot+grad)."""
    b, p_dom, ord_dom, sh_dom = let(leaf_box[li]), a_mat.dom, sec_c.dom, dx_v0.dom
    hc, hs = (scratch((p_dom, p_dom), dtype=_T) for _ in range(2))
    h_buf, sh_l = (scratch((sh_dom,), dtype=_T) for _ in range(2))
    cm, sm, c_n, s_n = _alloc_sh_work(p_dom, _n_ord1_af, _T)
    fn, ratio = (
        scratch((d,), dtype=_T) for d in (_F[_n_ord1_af + 1], _F[_n_mil_af + 1])
    )
    acc = scratch((_F[4],), dtype=_T) if is_l2p else None
    for mu0 in sh_dom:
        sh_l[mu0] = sh_arr[b, mu0] if is_l2p else 0.0
    cbx, cby, cbz = let(cx[li]), let(cy[li]), let(cz[li])
    ih, g2 = let(inv_h[li]), let(gamma2_arr[li])
    sc_g = let(scale * ih) if is_l2p else 0.0
    def _set(n: Any, m: Any, cv: Any, sv: Any) -> None:
        hc[n, m], hs[n, m] = cv, sv
    for i in x.dom[li]:
        dx, dy, dz = let(x[li, i] - cbx), let(y[li, i] - cby), let(z[li, i] - cbz)
        xh, yh, zh = let(dx * ih), let(dy * ih), let(dz * ih)
        _emit_sh_recurrence(
            xh, yh, zh, let(xh * xh + yh * yh + zh * zh), a_mat, b_mat, sec_c,
            cm, sm, c_n, s_n, p_dom, ord_dom, _set,
        )
        _emit_sh_pack(
            hc, hs, sh_cos_idx, sh_sin_idx, h_buf, None, p_dom, ord_dom,
            scale_m=_SQRT2,
        )
        _emit_reduced_bessel_i_3d_cf(
            kappa * let(sqrt(dx * dx + dy * dy + dz * dz)),
            miller_c, ratio, fn, p_dom, miller_c.dom,
        )
        if acc is not None:
            acc[0], acc[1], acc[2], acc[3] = 0.0, 0.0, 0.0, 0.0
        else:
            qi, wd = let(w_chg * q[li, i]), let(w_dip * ih)
            dpx, dpy = let(wd * dx_d[li, i]), let(wd * dy_d[li, i])
            dpz = let(wd * dz_d[li, i])
            ddotx = let(dpx * xh + dpy * yh + dpz * zh)
        for mu in sh_dom:
            nd = let(deg_of_sh[mu])
            hv, fn_n = let(h_buf[mu]), let(fn[nd])
            rf = let((g2 * inv_2n3[nd]) * fn[nd + 1])
            dhx = let(dx_v0[mu] * h_buf[dx_c0[mu]] + dx_v1[mu] * h_buf[dx_c1[mu]])
            dhy = let(dy_v0[mu] * h_buf[dy_c0[mu]] + dy_v1[mu] * h_buf[dy_c1[mu]])
            dhz = let(dz_v0[mu] * h_buf[dz_c0[mu]])
            if acc is not None:
                lv, lh = let(sh_l[mu]), let(sh_l[mu] * hv)
                acc[0] += fn_n * lh
                acc[1] += fn_n * (lv * dhx) + rf * lh * xh
                acc[2] += fn_n * (lv * dhy) + rf * lh * yh
                acc[3] += fn_n * (lv * dhz) + rf * lh * zh
            else:
                sh_l[mu] += (
                    (qi * fn_n + rf * ddotx) * hv
                    + fn_n * (dpx * dhx + dpy * dhy + dpz * dhz)
                )
        if acc is not None:
            pot[li, i] += scale * acc[0]
            gx[li, i] += sc_g * acc[1]
            gy[li, i] += sc_g * acc[2]
            gz[li, i] += sc_g * acc[3]
    if not is_l2p:
        for mu1 in sh_dom:
            sh_arr[b, mu1] += sh_l[mu1]
