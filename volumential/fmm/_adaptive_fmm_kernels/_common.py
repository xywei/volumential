# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Shared constants, Loopty symbolic domains, type aliases, and math helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import Arr, Distinct, DType, Fin, dims, let, scratch
from loopty.math import cast, sinh, sqrt, where


#: Fixed SIMD tile width for adaptive/fast tiled P2P kernels.
P2P_TILE_WIDTH: int = 16
_SQRT2: float = 1.41421356237309504880

#: Degree-10 Taylor coefficients for ``exp(y)`` on ``|y| <= 0.125``.
_EXP_HORNER_C10: tuple[float, ...] = (
    1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0,
    1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0,
)

_n_boxes_af, _n_act_af, _n_ord1_af, _n_sh_af, _n_mil_af = dims(
    "n_boxes_af n_act_af n_ord1_af n_sh_af n_mil_af"
)
_T_af = _T = DType("T_af")
_A, _F = Arr, Fin
_b, _a = _F[_n_boxes_af], _F[_n_act_af]
_AbSh = _A[_b, _F[_n_sh_af], _T]
_AactBD = _A[_a, Distinct[_b]]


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
    cm, sm, c_n, s_n = (
        scratch((d,), dtype=dt)
        for d in (p_dom, p_dom, _F[n_ord1 + 1], _F[n_ord1 + 1])
    )
    fn, ratio = (
        (scratch((p_dom,), dtype=dt), scratch((_F[n_mil + 1],), dtype=dt))
        if is_yukawa else (None, None)
    )
    acc = scratch((_F[1],), dtype=dt) if is_l2p else None
    if is_l2p:
        for n0 in p_dom:
            c2[n0, 0], s2[n0, 0] = q_or_loc[b, sh_cos_idx[n0, 0]], 0.0
            for m0 in ord_dom:
                c2[n0, m0 + 1] = q_or_loc[b, sh_cos_idx[n0, m0 + 1]] * _SQRT2
                s2[n0, m0 + 1] = q_or_loc[b, sh_sin_idx[n0, m0 + 1]] * _SQRT2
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

            def _eval(n: Any, m: Any, cv: Any, sv: Any) -> None:
                t = c2[n, m] * cv + s2[n, m] * sv
                acc[0] += t * fn[n] if fn is not None else t

            _emit_sh_recurrence(
                xh, yh, zh, r2, a_mat, b_mat, sec_c, cm, sm, c_n, s_n,
                p_dom, ord_dom, _eval,
            )
            out[li, i] = (
                out[li, i] + scale * acc[0] if scale is not None else acc[0]
            )
        else:
            qi = let(q_or_loc[li, i])

            def _acc(n: Any, m: Any, cv: Any, sv: Any, qv: Any = qi) -> None:
                wm = let(where(m == 0, 1.0, _SQRT2) * qv)
                fac = (wm * fn[n]) if fn is not None else wm
                c2[n, m] += fac * cv
                s2[n, m] += fac * sv

            _emit_sh_recurrence(
                xh, yh, zh, r2, a_mat, b_mat, sec_c, cm, sm, c_n, s_n,
                p_dom, ord_dom, _acc,
            )
    if not is_l2p:
        for n1 in p_dom:
            v0 = c2[n1, 0]
            c0_idx = sh_cos_idx[n1, 0]
            out[b, c0_idx] = (out[b, c0_idx] + v0) if add else v0
            for m1 in ord_dom:
                if m1 + 1 <= n1:
                    ci, si = sh_cos_idx[n1, m1 + 1], sh_sin_idx[n1, m1 + 1]
                    vc, vs = c2[n1, m1 + 1], s2[n1, m1 + 1]
                    out[b, ci] = (out[b, ci] + vc) if add else vc
                    out[b, si] = (out[b, si] + vs) if add else vs
