# SPDX-License-Identifier: MIT
"""Idiomatic Loopty ``@kernel`` definitions for 2D/3D RCIP & corner power-band."""
# pyright: reportInvalidTypeForm=false

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, DType, Fin, Real, dims, kernel, local_scratch


T = DType("T", default=Real, kind="floating")
I32 = DType("I32", default=np.int32, kind="integer")
nt, ns, nrhs, nqu, nqv, ou, ov, nq, np_ord, nphi_q, nu_q = dims(
    "nt ns nrhs nqu nqv ou ov nq np_ord nphi_q nu_q"
)

_INV_4PI = 1.0 / (4.0 * math.pi)
_INV_2PI = 1.0 / (2.0 * math.pi)
_INV_PI = 1.0 / math.pi


# ---------------------------------------------------------------------------
# 1. 3D Double-Layer Kernel Block Assembly & Matrix-Free Matvec
# ---------------------------------------------------------------------------


@kernel
def dlp_3d_real_block_knl(
    xt: Arr[Fin[nt], Fin[3], T],
    xs: Arr[Fin[ns], Fin[3], T],
    nrm: Arr[Fin[ns], Fin[3], T],
    ws: Arr[Fin[ns], T],
    param: T,
    scale: T,
    mode: I32,
    out: Arr[Fin[nt], Fin[ns], T],
):
    """Evaluate weighted 3D real DLP (mode 0=Laplace, 1=Yukawa, 2=Yukawa diff)."""
    inv4pi = _INV_4PI
    for i in Fin[nt]:
        x0 = xt[i, 0]
        x1 = xt[i, 1]
        x2 = xt[i, 2]
        for j in Fin[ns]:
            dx = x0 - xs[j, 0]
            dy = x1 - xs[j, 1]
            dz = x2 - xs[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            dot = dx * nrm[j, 0] + dy * nrm[j, 1] + dz * nrm[j, 2]
            sw = scale * ws[j]
            if r2 > 0.0:
                r = np.sqrt(r2)
                inv = inv4pi / (r2 * r)
                if mode == 0:
                    out[i, j] = dot * inv * sw
                elif mode == 1:
                    kr = param * r
                    out[i, j] = (1.0 + kr) * np.exp(-kr) * dot * inv * sw
                else:
                    kr = param * r
                    if kr < 1e-2:
                        poly = -0.5 + kr * (
                            (1.0 / 3.0)
                            + kr
                            * (
                                -0.125
                                + kr
                                * (
                                    (1.0 / 30.0)
                                    + kr * ((-1.0 / 144.0) + kr * (1.0 / 840.0))
                                )
                            )
                        )
                        fac = (param * param) * poly * (inv4pi / r)
                    else:
                        fac = (np.expm1(-kr) + kr * np.exp(-kr)) * inv
                    out[i, j] = fac * dot * sw
            else:
                out[i, j] = 0.0


@kernel
def dlp_3d_helm_block_knl(
    xt: Arr[Fin[nt], Fin[3], T],
    xs: Arr[Fin[ns], Fin[3], T],
    nrm: Arr[Fin[ns], Fin[3], T],
    ws: Arr[Fin[ns], T],
    param: T,
    scale: T,
    diff_only: I32,
    out_re: Arr[Fin[nt], Fin[ns], T],
    out_im: Arr[Fin[nt], Fin[ns], T],
):
    """Evaluate weighted 3D Helmholtz DLP (full or diff) split-complex."""
    inv4pi = _INV_4PI
    for i in Fin[nt]:
        x0 = xt[i, 0]
        x1 = xt[i, 1]
        x2 = xt[i, 2]
        for j in Fin[ns]:
            dx = x0 - xs[j, 0]
            dy = x1 - xs[j, 1]
            dz = x2 - xs[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            dot = dx * nrm[j, 0] + dy * nrm[j, 1] + dz * nrm[j, 2]
            sw = scale * ws[j]
            if r2 > 0.0:
                r = np.sqrt(r2)
                inv = inv4pi / (r2 * r)
                kr = param * r
                if diff_only != 0:
                    if kr < 1e-2:
                        kr2 = kr * kr
                        re_f = (
                            (param * param)
                            * (
                                0.5
                                - kr2
                                * (
                                    0.125
                                    - kr2 * ((1.0 / 144.0) - kr2 * (1.0 / 5760.0))
                                )
                            )
                            * (inv4pi / r)
                        )
                        im_f = (
                            (param * param * param)
                            * (
                                (1.0 / 3.0)
                                - kr2
                                * (
                                    (1.0 / 30.0)
                                    - kr2 * ((1.0 / 840.0) - kr2 * (1.0 / 45360.0))
                                )
                            )
                            * inv4pi
                        )
                    else:
                        sh = np.sin(0.5 * kr)
                        re_f = (-2.0 * sh * sh + kr * np.sin(kr)) * inv
                        im_f = (np.sin(kr) - kr * np.cos(kr)) * inv
                    out_re[i, j] = re_f * dot * sw
                    out_im[i, j] = im_f * dot * sw
                else:
                    ck = np.cos(kr)
                    sk = np.sin(kr)
                    out_re[i, j] = (ck + kr * sk) * dot * inv * sw
                    out_im[i, j] = (sk - kr * ck) * dot * inv * sw
            else:
                out_re[i, j] = 0.0
                out_im[i, j] = 0.0


@kernel
def dlp_3d_real_matvec_knl(
    xt: Arr[Fin[nt], Fin[3], T],
    xs: Arr[Fin[ns], Fin[3], T],
    nrm: Arr[Fin[ns], Fin[3], T],
    ws: Arr[Fin[ns], T],
    sig: Arr[Fin[ns], Fin[nrhs], T],
    param: T,
    scale: T,
    is_yukawa: I32,
    out: Arr[Fin[nt], Fin[nrhs], T],
):
    """Accumulate matrix-free 3D Laplace/Yukawa DLP potential into ``out``."""
    inv4pi = _INV_4PI
    for i in Fin[nt]:
        x0 = xt[i, 0]
        x1 = xt[i, 1]
        x2 = xt[i, 2]
        for j in Fin[ns]:
            dx = x0 - xs[j, 0]
            dy = x1 - xs[j, 1]
            dz = x2 - xs[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 > 0.0:
                dot = dx * nrm[j, 0] + dy * nrm[j, 1] + dz * nrm[j, 2]
                r = np.sqrt(r2)
                inv = inv4pi / (r2 * r)
                sw = scale * ws[j]
                if is_yukawa == 0:
                    kv = dot * inv * sw
                else:
                    kr = param * r
                    kv = (1.0 + kr) * np.exp(-kr) * dot * inv * sw
                for r_idx in Fin[nrhs]:
                    out[i, r_idx] = out[i, r_idx] + kv * sig[j, r_idx]


@kernel
def dlp_3d_helm_matvec_knl(
    xt: Arr[Fin[nt], Fin[3], T],
    xs: Arr[Fin[ns], Fin[3], T],
    nrm: Arr[Fin[ns], Fin[3], T],
    ws: Arr[Fin[ns], T],
    sig_re: Arr[Fin[ns], Fin[nrhs], T],
    sig_im: Arr[Fin[ns], Fin[nrhs], T],
    param: T,
    scale: T,
    out_re: Arr[Fin[nt], Fin[nrhs], T],
    out_im: Arr[Fin[nt], Fin[nrhs], T],
):
    """Accumulate matrix-free 3D Helmholtz DLP potential."""
    inv4pi = _INV_4PI
    for i in Fin[nt]:
        x0 = xt[i, 0]
        x1 = xt[i, 1]
        x2 = xt[i, 2]
        for j in Fin[ns]:
            dx = x0 - xs[j, 0]
            dy = x1 - xs[j, 1]
            dz = x2 - xs[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 > 0.0:
                dot = dx * nrm[j, 0] + dy * nrm[j, 1] + dz * nrm[j, 2]
                r = np.sqrt(r2)
                inv = inv4pi / (r2 * r)
                sw = scale * ws[j]
                kr = param * r
                ck = np.cos(kr)
                sk = np.sin(kr)
                kre = (ck + kr * sk) * dot * inv * sw
                kim = (sk - kr * ck) * dot * inv * sw
                for r_idx in Fin[nrhs]:
                    sr = sig_re[j, r_idx]
                    si = sig_im[j, r_idx]
                    out_re[i, r_idx] = out_re[i, r_idx] + kre * sr - kim * si
                    out_im[i, r_idx] = out_im[i, r_idx] + kre * si + kim * sr


# ---------------------------------------------------------------------------
# 2. Fused 3D Flat / Bilinear Face Tensor-Product Sinh Close Evaluation
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def bilinear_face_tsinh_real_knl(
    pos_t: Arr[Fin[nt], Fin[3], T],
    uq: Arr[Fin[nt], Fin[nqu], T],
    wuq: Arr[Fin[nt], Fin[nqu], T],
    lu: Arr[Fin[nt], Fin[nqu], Fin[ou], T],
    vq: Arr[Fin[nt], Fin[nqv], T],
    wvq: Arr[Fin[nt], Fin[nqv], T],
    lv: Arr[Fin[nt], Fin[nqv], Fin[ov], T],
    geom: Arr[Fin[5], Fin[3], T],
    param: T,
    scale: T,
    mode: I32,
    is_flat: I32,
    out: Arr[Fin[nt], Fin[ou], Fin[ov], T],
):
    """Fused flat/bilinear 3D real face tensor-product sinh close-eval."""
    inv4pi = _INV_4PI
    p00x, p00y, p00z = geom[0, 0], geom[0, 1], geom[0, 2]
    e1x, e1y, e1z = geom[1, 0], geom[1, 1], geom[1, 2]
    e2x, e2y, e2z = geom[2, 0], geom[2, 1], geom[2, 2]
    d12x, d12y, d12z = geom[3, 0], geom[3, 1], geom[3, 2]
    nx, ny, nz = geom[4, 0], geom[4, 1], geom[4, 2]
    fcx = e1y * e2z - e1z * e2y
    fcy = e1z * e2x - e1x * e2z
    fcz = e1x * e2y - e1y * e2x
    flat_jac = np.sqrt(fcx * fcx + fcy * fcy + fcz * fcz)

    for i in Fin[nt]:
        tx, ty, tz = pos_t[i, 0], pos_t[i, 1], pos_t[i, 2]
        for p in Fin[ou]:
            for q in Fin[ov]:
                out[i, p, q] = 0.0
        acc = local_scratch(Fin[ov], dtype=T)
        for a in Fin[nqu]:
            ua = uq[i, a]
            wa = wuq[i, a] * scale
            for q in Fin[ov]:
                acc[q] = 0.0
            bx0 = p00x + ua * e1x
            by0 = p00y + ua * e1y
            bz0 = p00z + ua * e1z
            t2x = e2x + ua * d12x
            t2y = e2y + ua * d12y
            t2z = e2z + ua * d12z
            for b in Fin[nqv]:
                vb = vq[i, b]
                wb = wvq[i, b]
                if is_flat != 0:
                    sx = bx0 + vb * e2x
                    sy = by0 + vb * e2y
                    sz = bz0 + vb * e2z
                    jac = flat_jac
                else:
                    sx = bx0 + vb * t2x
                    sy = by0 + vb * t2y
                    sz = bz0 + vb * t2z
                    t1x = e1x + vb * d12x
                    t1y = e1y + vb * d12y
                    t1z = e1z + vb * d12z
                    cx = t1y * t2z - t1z * t2y
                    cy = t1z * t2x - t1x * t2z
                    cz = t1x * t2y - t1y * t2x
                    jac = np.sqrt(cx * cx + cy * cy + cz * cz)
                dx = tx - sx
                dy = ty - sy
                dz = tz - sz
                r2 = dx * dx + dy * dy + dz * dz
                if r2 > 0.0:
                    dot = dx * nx + dy * ny + dz * nz
                    r = np.sqrt(r2)
                    inv = inv4pi / (r2 * r)
                    jw = jac * wb
                    if mode == 0:
                        kv = dot * inv * jw
                    elif mode == 1:
                        kr = param * r
                        kv = (1.0 + kr) * np.exp(-kr) * dot * inv * jw
                    else:
                        kr = param * r
                        if kr < 1e-2:
                            poly = -0.5 + kr * (
                                (1.0 / 3.0)
                                + kr
                                * (
                                    -0.125
                                    + kr
                                    * (
                                        (1.0 / 30.0)
                                        + kr
                                        * ((-1.0 / 144.0) + kr * (1.0 / 840.0))
                                    )
                                )
                            )
                            fac = (param * param) * poly * (inv4pi / r)
                        else:
                            fac = (np.expm1(-kr) + kr * np.exp(-kr)) * inv
                        kv = fac * dot * jw
                    for q in Fin[ov]:
                        acc[q] = acc[q] + kv * lv[i, b, q]
            for p in Fin[ou]:
                lpw = lu[i, a, p] * wa
                for q in Fin[ov]:
                    out[i, p, q] = out[i, p, q] + lpw * acc[q]


@kernel(non_polyhedral=True)
def bilinear_face_tsinh_helm_knl(
    pos_t: Arr[Fin[nt], Fin[3], T],
    uq: Arr[Fin[nt], Fin[nqu], T],
    wuq: Arr[Fin[nt], Fin[nqu], T],
    lu: Arr[Fin[nt], Fin[nqu], Fin[ou], T],
    vq: Arr[Fin[nt], Fin[nqv], T],
    wvq: Arr[Fin[nt], Fin[nqv], T],
    lv: Arr[Fin[nt], Fin[nqv], Fin[ov], T],
    geom: Arr[Fin[5], Fin[3], T],
    param: T,
    scale: T,
    diff_only: I32,
    out_re: Arr[Fin[nt], Fin[ou], Fin[ov], T],
    out_im: Arr[Fin[nt], Fin[ou], Fin[ov], T],
):
    """Fused flat/bilinear 3D Helmholtz face tensor-product sinh close-eval."""
    inv4pi = _INV_4PI
    p00x, p00y, p00z = geom[0, 0], geom[0, 1], geom[0, 2]
    e1x, e1y, e1z = geom[1, 0], geom[1, 1], geom[1, 2]
    e2x, e2y, e2z = geom[2, 0], geom[2, 1], geom[2, 2]
    d12x, d12y, d12z = geom[3, 0], geom[3, 1], geom[3, 2]
    nx, ny, nz = geom[4, 0], geom[4, 1], geom[4, 2]

    for i in Fin[nt]:
        tx, ty, tz = pos_t[i, 0], pos_t[i, 1], pos_t[i, 2]
        for p in Fin[ou]:
            for q in Fin[ov]:
                out_re[i, p, q] = 0.0
                out_im[i, p, q] = 0.0
        acc_re = local_scratch(Fin[ov], dtype=T)
        acc_im = local_scratch(Fin[ov], dtype=T)
        for a in Fin[nqu]:
            ua = uq[i, a]
            wa = wuq[i, a] * scale
            for q in Fin[ov]:
                acc_re[q] = 0.0
                acc_im[q] = 0.0
            bx0 = p00x + ua * e1x
            by0 = p00y + ua * e1y
            bz0 = p00z + ua * e1z
            t2x = e2x + ua * d12x
            t2y = e2y + ua * d12y
            t2z = e2z + ua * d12z
            for b in Fin[nqv]:
                vb = vq[i, b]
                wb = wvq[i, b]
                sx = bx0 + vb * t2x
                sy = by0 + vb * t2y
                sz = bz0 + vb * t2z
                t1x = e1x + vb * d12x
                t1y = e1y + vb * d12y
                t1z = e1z + vb * d12z
                cx = t1y * t2z - t1z * t2y
                cy = t1z * t2x - t1x * t2z
                cz = t1x * t2y - t1y * t2x
                jac = np.sqrt(cx * cx + cy * cy + cz * cz)
                dx = tx - sx
                dy = ty - sy
                dz = tz - sz
                r2 = dx * dx + dy * dy + dz * dz
                if r2 > 0.0:
                    dot = dx * nx + dy * ny + dz * nz
                    r = np.sqrt(r2)
                    inv = inv4pi / (r2 * r)
                    jw = jac * wb
                    kr = param * r
                    if diff_only != 0:
                        if kr < 1e-2:
                            kr2 = kr * kr
                            re_f = (
                                (param * param)
                                * (
                                    0.5
                                    - kr2
                                    * (
                                        0.125
                                        - kr2
                                        * ((1.0 / 144.0) - kr2 * (1.0 / 5760.0))
                                    )
                                )
                                * (inv4pi / r)
                            )
                            im_f = (
                                (param * param * param)
                                * (
                                    (1.0 / 3.0)
                                    - kr2
                                    * (
                                        (1.0 / 30.0)
                                        - kr2
                                        * ((1.0 / 840.0) - kr2 * (1.0 / 45360.0))
                                    )
                                )
                                * inv4pi
                            )
                        else:
                            sh = np.sin(0.5 * kr)
                            re_f = (-2.0 * sh * sh + kr * np.sin(kr)) * inv
                            im_f = (np.sin(kr) - kr * np.cos(kr)) * inv
                        kre = re_f * dot * jw
                        kim = im_f * dot * jw
                    else:
                        ck = np.cos(kr)
                        sk = np.sin(kr)
                        kre = (ck + kr * sk) * dot * inv * jw
                        kim = (sk - kr * ck) * dot * inv * jw
                    for q in Fin[ov]:
                        lv_q = lv[i, b, q]
                        acc_re[q] = acc_re[q] + kre * lv_q
                        acc_im[q] = acc_im[q] + kim * lv_q
            for p in Fin[ou]:
                lpw = lu[i, a, p] * wa
                for q in Fin[ov]:
                    out_re[i, p, q] = out_re[i, p, q] + lpw * acc_re[q]
                    out_im[i, p, q] = out_im[i, p, q] + lpw * acc_im[q]


# ---------------------------------------------------------------------------
# 3. 3D Closest-Point Projection on Flat & Bilinear Quads
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def closest_point_flat_quad_knl(
    pos_t: Arr[Fin[nt], Fin[3], T],
    geom: Arr[Fin[5], Fin[3], T],
    ua: T,
    ub: T,
    va: T,
    vb: T,
    uc_out: Arr[Fin[nt], T],
    vc_out: Arr[Fin[nt], T],
    dist_out: Arr[Fin[nt], T],
):
    """Exact closed-form closest-point projection onto a flat 3D quad."""
    p00x, p00y, p00z = geom[0, 0], geom[0, 1], geom[0, 2]
    e1x, e1y, e1z = geom[1, 0], geom[1, 1], geom[1, 2]
    e2x, e2y, e2z = geom[2, 0], geom[2, 1], geom[2, 2]
    g11f = e1x * e1x + e1y * e1y + e1z * e1z
    g12f = e1x * e2x + e1y * e2y + e1z * e2z
    g22f = e2x * e2x + e2y * e2y + e2z * e2z
    detf = g11f * g22f - g12f * g12f
    detf = 1e-30 if detf < 1e-30 else detf

    for i in Fin[nt]:
        tx, ty, tz = pos_t[i, 0], pos_t[i, 1], pos_t[i, 2]
        rx, ry, rz = tx - p00x, ty - p00y, tz - p00z
        b1 = rx * e1x + ry * e1y + rz * e1z
        b2 = rx * e2x + ry * e2y + rz * e2z
        up = (g22f * b1 - g12f * b2) / detf
        vp = (-g12f * b1 + g11f * b2) / detf
        if up >= ua and up <= ub and vp >= va and vp <= vb:
            uc = up
            vc = vp
        else:
            bd2 = 1e300
            uc = ua
            vc = va
            for ie in range(2):
                fx = va if ie == 0 else vb
                rsx = rx - fx * e2x
                rsy = ry - fx * e2y
                rsz = rz - fx * e2z
                cc = (rsx * e1x + rsy * e1y + rsz * e1z) / g11f
                if cc < ua:
                    cc = ua
                elif cc > ub:
                    cc = ub
                dx = rsx - cc * e1x
                dy = rsy - cc * e1y
                dz = rsz - cc * e1z
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < bd2:
                    bd2 = d2
                    uc = cc
                    vc = fx
            for ie in range(2):
                fx = ua if ie == 0 else ub
                rsx = rx - fx * e1x
                rsy = ry - fx * e1y
                rsz = rz - fx * e1z
                cc = (rsx * e2x + rsy * e2y + rsz * e2z) / g22f
                if cc < va:
                    cc = va
                elif cc > vb:
                    cc = vb
                dx = rsx - cc * e2x
                dy = rsy - cc * e2y
                dz = rsz - cc * e2z
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < bd2:
                    bd2 = d2
                    uc = fx
                    vc = cc
        dx = tx - (p00x + uc * e1x + vc * e2x)
        dy = ty - (p00y + uc * e1y + vc * e2y)
        dz = tz - (p00z + uc * e1z + vc * e2z)
        uc_out[i] = uc
        vc_out[i] = vc
        dist_out[i] = np.sqrt(dx * dx + dy * dy + dz * dz)


@kernel(non_polyhedral=True)
def closest_point_bilinear_quad_knl(
    pos_t: Arr[Fin[nt], Fin[3], T],
    geom: Arr[Fin[5], Fin[3], T],
    ua: T,
    ub: T,
    va: T,
    vb: T,
    n_iter: I32,
    refine_edges: I32,
    uc_out: Arr[Fin[nt], T],
    vc_out: Arr[Fin[nt], T],
    dist_out: Arr[Fin[nt], T],
    ju_out: Arr[Fin[nt], Fin[3], T],
    jv_out: Arr[Fin[nt], Fin[3], T],
):
    """Analytic-Jacobian Newton closest-point projection on a bilinear quad."""
    p00x, p00y, p00z = geom[0, 0], geom[0, 1], geom[0, 2]
    e1x, e1y, e1z = geom[1, 0], geom[1, 1], geom[1, 2]
    e2x, e2y, e2z = geom[2, 0], geom[2, 1], geom[2, 2]
    d12x, d12y, d12z = geom[3, 0], geom[3, 1], geom[3, 2]
    du_g = 0.25 * (ub - ua)
    dv_g = 0.25 * (vb - va)

    for i in Fin[nt]:
        tx, ty, tz = pos_t[i, 0], pos_t[i, 1], pos_t[i, 2]
        bd2 = 1e300
        uc = ua
        vc = va
        for gu in range(5):
            ug = ua + gu * du_g
            for gv in range(5):
                vg = va + gv * dv_g
                uv = ug * vg
                dx = tx - (p00x + ug * e1x + vg * e2x + uv * d12x)
                dy = ty - (p00y + ug * e1y + vg * e2y + uv * d12y)
                dz = tz - (p00z + ug * e1z + vg * e2z + uv * d12z)
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < bd2:
                    bd2 = d2
                    uc = ug
                    vc = vg
        for _it in range(n_iter):
            uv = uc * vc
            rvx = tx - (p00x + uc * e1x + vc * e2x + uv * d12x)
            rvy = ty - (p00y + uc * e1y + vc * e2y + uv * d12y)
            rvz = tz - (p00z + uc * e1z + vc * e2z + uv * d12z)
            jux = e1x + vc * d12x
            juy = e1y + vc * d12y
            juz = e1z + vc * d12z
            jvx = e2x + uc * d12x
            jvy = e2y + uc * d12y
            jvz = e2z + uc * d12z
            g11 = jux * jux + juy * juy + juz * juz + 1e-18
            g12 = jux * jvx + juy * jvy + juz * jvz
            g22 = jvx * jvx + jvy * jvy + jvz * jvz + 1e-18
            b1 = jux * rvx + juy * rvy + juz * rvz
            b2 = jvx * rvx + jvy * rvy + jvz * rvz
            det = g11 * g22 - g12 * g12
            det = 1e-28 if det < 1e-28 else det
            du = (g22 * b1 - g12 * b2) / det
            dv = (-g12 * b1 + g11 * b2) / det
            un = uc + du
            if un < ua:
                un = ua
            elif un > ub:
                un = ub
            vn = vc + dv
            if vn < va:
                vn = va
            elif vn > vb:
                vn = vb
            if refine_edges != 0:
                uvn = un * vn
                nx0 = tx - (p00x + un * e1x + vn * e2x + uvn * d12x)
                ny0 = ty - (p00y + un * e1y + vn * e2y + uvn * d12y)
                nz0 = tz - (p00z + un * e1z + vn * e2z + uvn * d12z)
                d2n = nx0 * nx0 + ny0 * ny0 + nz0 * nz0
                d2o = rvx * rvx + rvy * rvy + rvz * rvz + 1e-30
                if d2n <= d2o:
                    uc = un
                    vc = vn
                else:
                    uh = uc + 0.5 * du
                    if uh < ua:
                        uh = ua
                    elif uh > ub:
                        uh = ub
                    vh = vc + 0.5 * dv
                    if vh < va:
                        vh = va
                    elif vh > vb:
                        vh = vb
                    uc = uh
                    vc = vh
            else:
                uc = un
                vc = vn
        if refine_edges != 0:
            if uc <= ua + 1e-13 or uc >= ub - 1e-13:
                for _er in range(4):
                    uv = uc * vc
                    rvx = tx - (p00x + uc * e1x + vc * e2x + uv * d12x)
                    rvy = ty - (p00y + uc * e1y + vc * e2y + uv * d12y)
                    rvz = tz - (p00z + uc * e1z + vc * e2z + uv * d12z)
                    jex = e2x + uc * d12x
                    jey = e2y + uc * d12y
                    jez = e2z + uc * d12z
                    st = (jex * rvx + jey * rvy + jez * rvz) / (
                        jex * jex + jey * jey + jez * jez + 1e-18
                    )
                    vc = vc + st
                    if vc < va:
                        vc = va
                    elif vc > vb:
                        vc = vb
            if vc <= va + 1e-13 or vc >= vb - 1e-13:
                for _er in range(4):
                    uv = uc * vc
                    rvx = tx - (p00x + uc * e1x + vc * e2x + uv * d12x)
                    rvy = ty - (p00y + uc * e1y + vc * e2y + uv * d12y)
                    rvz = tz - (p00z + uc * e1z + vc * e2z + uv * d12z)
                    jex = e1x + vc * d12x
                    jey = e1y + vc * d12y
                    jez = e1z + vc * d12z
                    st = (jex * rvx + jey * rvy + jez * rvz) / (
                        jex * jex + jey * jey + jez * jez + 1e-18
                    )
                    uc = uc + st
                    if uc < ua:
                        uc = ua
                    elif uc > ub:
                        uc = ub
        uv = uc * vc
        dx = tx - (p00x + uc * e1x + vc * e2x + uv * d12x)
        dy = ty - (p00y + uc * e1y + vc * e2y + uv * d12y)
        dz = tz - (p00z + uc * e1z + vc * e2z + uv * d12z)
        uc_out[i] = uc
        vc_out[i] = vc
        dist_out[i] = np.sqrt(dx * dx + dy * dy + dz * dz)
        ju_out[i, 0] = e1x + vc * d12x
        ju_out[i, 1] = e1y + vc * d12y
        ju_out[i, 2] = e1z + vc * d12z
        jv_out[i, 0] = e2x + uc * d12x
        jv_out[i, 1] = e2y + uc * d12y
        jv_out[i, 2] = e2z + uc * d12z


# ---------------------------------------------------------------------------
# 4. Batched 1D Barycentric Lagrange Interpolation
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def barycentric_lagrange_batch_knl(
    src_scaled: Arr[Fin[np_ord], T],
    bw: Arr[Fin[np_ord], T],
    mid: T,
    inv_scale: T,
    dst: Arr[Fin[nt], Fin[nq], T],
    out: Arr[Fin[nt], Fin[nq], Fin[np_ord], T],
):
    """Evaluate batched 1D barycentric Lagrange weights with exact-node guard."""
    for i in Fin[nt]:
        for j in Fin[nq]:
            d = (dst[i, j] - mid) * inv_scale
            hit = -1
            for k in Fin[np_ord]:
                if np.abs(d - src_scaled[k]) <= 1e-15:
                    hit = k
            if hit >= 0:
                for k in Fin[np_ord]:
                    out[i, j, k] = 1.0 if k == hit else 0.0
            else:
                denom = 0.0
                for k in Fin[np_ord]:
                    w = bw[k] / (d - src_scaled[k])
                    out[i, j, k] = w
                    denom = denom + w
                inv_d = 1.0 / denom
                for k in Fin[np_ord]:
                    out[i, j, k] = out[i, j, k] * inv_d


# ---------------------------------------------------------------------------
# 5. 2D Laplace DLP, Panel Potential+Gradient, & Far Dirichlet Diff
# ---------------------------------------------------------------------------


@kernel
def dlp_2d_laplace_knl(
    xt: Arr[Fin[nt], Fin[2], T],
    xs: Arr[Fin[ns], Fin[2], T],
    nrm: Arr[Fin[ns], Fin[2], T],
    ws: Arr[Fin[ns], T],
    scale: T,
    out: Arr[Fin[nt], Fin[ns], T],
):
    """Evaluate weighted 2D Laplace double-layer kernel matrix."""
    inv2pi = _INV_2PI
    for i in Fin[nt]:
        x0 = xt[i, 0]
        x1 = xt[i, 1]
        for j in Fin[ns]:
            dx = x0 - xs[j, 0]
            dy = x1 - xs[j, 1]
            r2 = dx * dx + dy * dy
            if r2 > 0.0:
                dot = dx * nrm[j, 0] + dy * nrm[j, 1]
                out[i, j] = (dot * inv2pi / r2) * ws[j] * scale
            else:
                out[i, j] = 0.0


@kernel
def eval_panel_2d_laplace_dlp_knl(
    zt_re: Arr[Fin[nt], T],
    zt_im: Arr[Fin[nt], T],
    ct: Arr[Fin[nt], I32],
    off_t_re: Arr[Fin[nt], T],
    off_t_im: Arr[Fin[nt], T],
    yz_re: Arr[Fin[ns], T],
    yz_im: Arr[Fin[ns], T],
    yc: Arr[Fin[ns], I32],
    yoff_re: Arr[Fin[ns], T],
    yoff_im: Arr[Fin[ns], T],
    ny_re: Arr[Fin[ns], T],
    ny_im: Arr[Fin[ns], T],
    wv: Arr[Fin[ns], T],
    compute_grad: I32,
    pot: Arr[Fin[nt], T],
    gx: Arr[Fin[nt], T],
    gy: Arr[Fin[nt], T],
):
    """Accumulate 2D Laplace Dirichlet DLP potential and optional gradient."""
    inv2pi = _INV_2PI
    for i in Fin[nt]:
        ztr, zti = zt_re[i], zt_im[i]
        ci = ct[i]
        otr, oti = off_t_re[i], off_t_im[i]
        for j in Fin[ns]:
            if ci == yc[j]:
                dx = otr - yoff_re[j]
                dy = oti - yoff_im[j]
            else:
                dx = ztr - yz_re[j]
                dy = zti - yz_im[j]
            r2 = dx * dx + dy * dy
            if r2 > 0.0:
                w = wv[j]
                inv_r2 = 1.0 / r2
                nx, ny = ny_re[j], ny_im[j]
                dot = dx * nx + dy * ny
                fac = inv2pi * inv_r2
                pot[i] = pot[i] + (fac * dot) * w
                if compute_grad != 0:
                    ur2 = dot * inv_r2
                    gx[i] = gx[i] + fac * (nx - 2.0 * ur2 * dx) * w
                    gy[i] = gy[i] + fac * (ny - 2.0 * ur2 * dy) * w


@kernel
def eval_panel_2d_laplace_slp_knl(
    zt_re: Arr[Fin[nt], T],
    zt_im: Arr[Fin[nt], T],
    ct: Arr[Fin[nt], I32],
    off_t_re: Arr[Fin[nt], T],
    off_t_im: Arr[Fin[nt], T],
    yz_re: Arr[Fin[ns], T],
    yz_im: Arr[Fin[ns], T],
    yc: Arr[Fin[ns], I32],
    yoff_re: Arr[Fin[ns], T],
    yoff_im: Arr[Fin[ns], T],
    wv: Arr[Fin[ns], T],
    compute_grad: I32,
    pot: Arr[Fin[nt], T],
    gx: Arr[Fin[nt], T],
    gy: Arr[Fin[nt], T],
):
    """Accumulate 2D Laplace Neumann SLP potential and optional gradient."""
    inv2pi = _INV_2PI
    for i in Fin[nt]:
        ztr, zti = zt_re[i], zt_im[i]
        ci = ct[i]
        otr, oti = off_t_re[i], off_t_im[i]
        for j in Fin[ns]:
            if ci == yc[j]:
                dx = otr - yoff_re[j]
                dy = oti - yoff_im[j]
            else:
                dx = ztr - yz_re[j]
                dy = zti - yz_im[j]
            r2 = dx * dx + dy * dy
            if r2 > 0.0:
                w = wv[j]
                pot[i] = pot[i] + (-0.5 * inv2pi * np.log(r2)) * w
                if compute_grad != 0:
                    fac = -inv2pi / r2
                    gx[i] = gx[i] + (fac * dx) * w
                    gy[i] = gy[i] + (fac * dy) * w


@kernel
def far_dirichlet_diff_2d_knl(
    dz_re: Arr[Fin[nt], T],
    dz_im: Arr[Fin[nt], T],
    d0_re: Arr[Fin[ns], T],
    d0_im: Arr[Fin[ns], T],
    yt_re: Arr[Fin[ns], T],
    yt_im: Arr[Fin[ns], T],
    wv: Arr[Fin[ns], T],
    out: Arr[Fin[nt], T],
):
    """Accumulate cancellation-free 2D Laplace far Dirichlet difference."""
    invpi = _INV_PI
    for i in Fin[nt]:
        dzr = dz_re[i]
        dzi = dz_im[i]
        for j in Fin[ns]:
            d0r = d0_re[j]
            d0i = d0_im[j]
            sdr = d0r + dzr
            sdi = d0i + dzi
            nr = yt_re[j] * dzr - yt_im[j] * dzi
            ni = yt_re[j] * dzi + yt_im[j] * dzr
            dr = sdr * d0r - sdi * d0i
            di = sdr * d0i + sdi * d0r
            d2 = dr * dr + di * di
            if d2 > 0.0:
                out[i] = out[i] + ((ni * dr - nr * di) * invpi / d2) * wv[j]


# ---------------------------------------------------------------------------
# 6. 3D Axisymmetric DLP Kernel (Spherical Lens)
# ---------------------------------------------------------------------------


@kernel
def dlp_axi_3d_real_knl(
    rt: T,
    zt: T,
    rs: Arr[Fin[nu_q], T],
    zs: Arr[Fin[nu_q], T],
    nrs: Arr[Fin[nu_q], T],
    nzs: Arr[Fin[nu_q], T],
    js: Arr[Fin[nu_q], T],
    wu: Arr[Fin[nu_q], T],
    dphi: Arr[Fin[nphi_q], T],
    wphi: Arr[Fin[nphi_q], T],
    param: T,
    scale: T,
    is_yukawa: I32,
    out: Arr[Fin[nphi_q], Fin[nu_q], T],
):
    """Evaluate weighted 3D axisymmetric real DLP on ``(dphi, u)``."""
    inv4pi = _INV_4PI
    for ip in Fin[nphi_q]:
        sh = np.sin(0.5 * dphi[ip])
        sh2 = sh * sh
        wp = wphi[ip] * scale
        for iu in Fin[nu_q]:
            dr = rt - rs[iu]
            dz = zt - zs[iu]
            r2 = dr * dr + 4.0 * rt * rs[iu] * sh2 + dz * dz
            if r2 > 0.0:
                r = np.sqrt(r2)
                dot = (dr - 2.0 * rt * sh2) * nrs[iu] + dz * nzs[iu]
                fac = (dot * inv4pi / (r2 * r)) * js[iu] * wu[iu] * wp
                if is_yukawa == 0:
                    out[ip, iu] = fac
                else:
                    kr = param * r
                    out[ip, iu] = (1.0 + kr) * np.exp(-kr) * fac
            else:
                out[ip, iu] = 0.0


@kernel
def dlp_axi_3d_helm_knl(
    rt: T,
    zt: T,
    rs: Arr[Fin[nu_q], T],
    zs: Arr[Fin[nu_q], T],
    nrs: Arr[Fin[nu_q], T],
    nzs: Arr[Fin[nu_q], T],
    js: Arr[Fin[nu_q], T],
    wu: Arr[Fin[nu_q], T],
    dphi: Arr[Fin[nphi_q], T],
    wphi: Arr[Fin[nphi_q], T],
    param: T,
    scale: T,
    out_re: Arr[Fin[nphi_q], Fin[nu_q], T],
    out_im: Arr[Fin[nphi_q], Fin[nu_q], T],
):
    """Evaluate weighted 3D axisymmetric Helmholtz DLP on ``(dphi, u)``."""
    inv4pi = _INV_4PI
    for ip in Fin[nphi_q]:
        sh = np.sin(0.5 * dphi[ip])
        sh2 = sh * sh
        wp = wphi[ip] * scale
        for iu in Fin[nu_q]:
            dr = rt - rs[iu]
            dz = zt - zs[iu]
            r2 = dr * dr + 4.0 * rt * rs[iu] * sh2 + dz * dz
            if r2 > 0.0:
                r = np.sqrt(r2)
                dot = (dr - 2.0 * rt * sh2) * nrs[iu] + dz * nzs[iu]
                fac = (dot * inv4pi / (r2 * r)) * js[iu] * wu[iu] * wp
                kr = param * r
                ck = np.cos(kr)
                sk = np.sin(kr)
                out_re[ip, iu] = (ck + kr * sk) * fac
                out_im[ip, iu] = (sk - kr * ck) * fac
            else:
                out_re[ip, iu] = 0.0
                out_im[ip, iu] = 0.0
