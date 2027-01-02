# SPDX-License-Identifier: MIT
"""Idiomatic Loopty ``@kernel`` definitions for 2D/3D RCIP & corner power-band."""
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Const, DType, Fin, Real, dims, kernel, local_scratch


T = DType("T", default=Real, kind="floating")
TC = DType("TC", default=Real, kind="real_or_complex")
I32 = DType("I32", default=np.int32, kind="integer")
nt, ns, nrhs, nqu, nqv, ou, ov, nq, np_ord, nphi_q, nu_q = dims(
    "nt ns nrhs nqu nqv ou ov nq np_ord nphi_q nu_q"
)
_INV_4PI = 1.0 / (4.0 * math.pi)
_INV_2PI, _INV_PI = 1.0 / (2.0 * math.pi), 1.0 / math.pi

@kernel
def dlp_3d_block_knl(
    xt: Arr[Fin[nt], Fin[3], T], xs: Arr[Fin[ns], Fin[3], T],
    nrm: Arr[Fin[ns], Fin[3], T], ws: Arr[Fin[ns], T],
    param: T, scale: T, mode: I32, is_helm: Const[bool],
    out: Arr[Fin[nt], Fin[ns], TC],
):
    """Weighted 3D DLP block (real Laplace/Yukawa/diff or Helmholtz full/diff)."""
    inv4pi = _INV_4PI
    for i in Fin[nt]:
        x0, x1, x2 = xt[i, 0], xt[i, 1], xt[i, 2]
        for j in Fin[ns]:
            dx, dy, dz = x0 - xs[j, 0], x1 - xs[j, 1], x2 - xs[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            dot = dx * nrm[j, 0] + dy * nrm[j, 1] + dz * nrm[j, 2]
            sw = scale * ws[j]
            if r2 > 0.0:
                r = np.sqrt(r2)
                inv = inv4pi / (r2 * r)
                if is_helm:
                    kr = param * r
                    if mode != 0:
                        if kr < 1e-2:
                            k2 = kr * kr
                            pr = 0.5 - k2 * (0.125 - k2 * (1 / 144 - k2 / 5760))
                            pi = 1 / 3 - k2 * (1 / 30 - k2 * (1 / 840 - k2 / 45360))
                            re_f = (param * param) * pr * (inv4pi / r)
                            im_f = (param * param * param) * pi * inv4pi
                        else:
                            sh = np.sin(0.5 * kr)
                            re_f = (-2.0 * sh * sh + kr * np.sin(kr)) * inv
                            im_f = (np.sin(kr) - kr * np.cos(kr)) * inv
                        out[i, j] = (re_f * dot * sw) + 1j * (im_f * dot * sw)
                    else:
                        ck, sk = np.cos(kr), np.sin(kr)
                        out[i, j] = ((ck + kr * sk) * dot * inv * sw) + 1j * (
                            (sk - kr * ck) * dot * inv * sw
                        )
                elif mode == 0:
                    out[i, j] = dot * inv * sw
                elif mode == 1:
                    kr = param * r
                    out[i, j] = (1.0 + kr) * np.exp(-kr) * dot * inv * sw
                else:
                    kr = param * r
                    if kr < 1e-2:
                        p0 = 1 / 30 + kr * (-1 / 144 + kr / 840)
                        poly = -0.5 + kr * (1 / 3 + kr * (-0.125 + kr * p0))
                        fac = (param * param) * poly * (inv4pi / r)
                    else:
                        fac = (np.expm1(-kr) + kr * np.exp(-kr)) * inv
                    out[i, j] = fac * dot * sw
            else:
                out[i, j] = 0.0 + 0.0j if is_helm else 0.0

@kernel
def dlp_3d_matvec_knl(
    xt: Arr[Fin[nt], Fin[3], T], xs: Arr[Fin[ns], Fin[3], T],
    nrm: Arr[Fin[ns], Fin[3], T], ws: Arr[Fin[ns], T],
    sig: Arr[Fin[ns], Fin[nrhs], TC],
    param: T, scale: T, is_yukawa: I32, is_helm: Const[bool],
    out: Arr[Fin[nt], Fin[nrhs], TC],
):
    """Accumulate matrix-free 3D Laplace/Yukawa/Helmholtz DLP into ``out``."""
    inv4pi = _INV_4PI
    for i in Fin[nt]:
        x0, x1, x2 = xt[i, 0], xt[i, 1], xt[i, 2]
        for j in Fin[ns]:
            dx, dy, dz = x0 - xs[j, 0], x1 - xs[j, 1], x2 - xs[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 > 0.0:
                dot = dx * nrm[j, 0] + dy * nrm[j, 1] + dz * nrm[j, 2]
                r = np.sqrt(r2)
                base = dot * (inv4pi / (r2 * r)) * scale * ws[j]
                if is_helm:
                    kr = param * r
                    ck, sk = np.cos(kr), np.sin(kr)
                    kv = ((ck + kr * sk) * base) + 1j * ((sk - kr * ck) * base)
                elif is_yukawa == 0:
                    kv = base
                else:
                    kr = param * r
                    kv = (1.0 + kr) * np.exp(-kr) * base
                for r_idx in Fin[nrhs]:
                    out[i, r_idx] = out[i, r_idx] + kv * sig[j, r_idx]

@kernel(non_polyhedral=True)
def bilinear_face_tsinh_knl(
    pos_t: Arr[Fin[nt], Fin[3], T],
    uq: Arr[Fin[nt], Fin[nqu], T], wuq: Arr[Fin[nt], Fin[nqu], T],
    lu: Arr[Fin[nt], Fin[nqu], Fin[ou], T],
    vq: Arr[Fin[nt], Fin[nqv], T], wvq: Arr[Fin[nt], Fin[nqv], T],
    lv: Arr[Fin[nt], Fin[nqv], Fin[ov], T],
    geom: Arr[Fin[5], Fin[3], T],
    param: T, scale: T, mode: I32, is_flat: I32, is_helm: Const[bool],
    out: Arr[Fin[nt], Fin[ou], Fin[ov], TC],
):
    """Fused flat/bilinear 3D face tensor-product sinh close-eval."""
    inv4pi = _INV_4PI
    p00x, p00y, p00z = geom[0, 0], geom[0, 1], geom[0, 2]
    e1x, e1y, e1z = geom[1, 0], geom[1, 1], geom[1, 2]
    e2x, e2y, e2z = geom[2, 0], geom[2, 1], geom[2, 2]
    d12x, d12y, d12z = geom[3, 0], geom[3, 1], geom[3, 2]
    nx, ny, nz = geom[4, 0], geom[4, 1], geom[4, 2]
    fcx, fcy = e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z
    fcz = e1x * e2y - e1y * e2x
    flat_jac = np.sqrt(fcx * fcx + fcy * fcy + fcz * fcz)
    for i in Fin[nt]:
        tx, ty, tz = pos_t[i, 0], pos_t[i, 1], pos_t[i, 2]
        for p in Fin[ou]:
            for q in Fin[ov]:
                out[i, p, q] = 0.0 + 0.0j if is_helm else 0.0
        acc_re = local_scratch(Fin[ov], dtype=T)
        if is_helm:
            acc_im = local_scratch(Fin[ov], dtype=T)
        for a in Fin[nqu]:
            ua, wa = uq[i, a], wuq[i, a] * scale
            for q in Fin[ov]:
                acc_re[q] = 0.0
                if is_helm:
                    acc_im[q] = 0.0
            bx0, by0, bz0 = p00x + ua * e1x, p00y + ua * e1y, p00z + ua * e1z
            t2x, t2y, t2z = e2x + ua * d12x, e2y + ua * d12y, e2z + ua * d12z
            for b in Fin[nqv]:
                vb, wb = vq[i, b], wvq[i, b]
                sx = bx0 + vb * (e2x if is_flat != 0 else t2x)
                sy = by0 + vb * (e2y if is_flat != 0 else t2y)
                sz = bz0 + vb * (e2z if is_flat != 0 else t2z)
                jac = flat_jac
                if is_flat == 0:
                    t1x, t1y, t1z = e1x + vb * d12x, e1y + vb * d12y, e1z + vb * d12z
                    cx = t1y * t2z - t1z * t2y
                    cy = t1z * t2x - t1x * t2z
                    cz = t1x * t2y - t1y * t2x
                    jac = np.sqrt(cx * cx + cy * cy + cz * cz)
                dx, dy, dz = tx - sx, ty - sy, tz - sz
                r2 = dx * dx + dy * dy + dz * dz
                if r2 > 0.0:
                    dot, r = dx * nx + dy * ny + dz * nz, np.sqrt(r2)
                    inv, jw = inv4pi / (r2 * r), jac * wb
                    if is_helm:
                        kr = param * r
                        if mode != 0:
                            if kr < 1e-2:
                                k2 = kr * kr
                                pr = 0.5 - k2 * (0.125 - k2 * (1 / 144 - k2 / 5760))
                                pi = 1 / 3 - k2 * (
                                    1 / 30 - k2 * (1 / 840 - k2 / 45360)
                                )
                                re_f = (param * param) * pr * (inv4pi / r)
                                im_f = (param * param * param) * pi * inv4pi
                            else:
                                sh = np.sin(0.5 * kr)
                                re_f = (-2.0 * sh * sh + kr * np.sin(kr)) * inv
                                im_f = (np.sin(kr) - kr * np.cos(kr)) * inv
                            kre, kim = re_f * dot * jw, im_f * dot * jw
                        else:
                            ck, sk = np.cos(kr), np.sin(kr)
                            kre = (ck + kr * sk) * dot * inv * jw
                            kim = (sk - kr * ck) * dot * inv * jw
                        for q in Fin[ov]:
                            lv_q = lv[i, b, q]
                            acc_re[q] = acc_re[q] + kre * lv_q
                            acc_im[q] = acc_im[q] + kim * lv_q
                    else:
                        if mode == 0:
                            kv = dot * inv * jw
                        elif mode == 1:
                            kr = param * r
                            kv = (1.0 + kr) * np.exp(-kr) * dot * inv * jw
                        else:
                            kr = param * r
                            if kr < 1e-2:
                                p0 = 1 / 30 + kr * (-1 / 144 + kr / 840)
                                poly = -0.5 + kr * (1 / 3 + kr * (-0.125 + kr * p0))
                                fac = (param * param) * poly * (inv4pi / r)
                            else:
                                fac = (np.expm1(-kr) + kr * np.exp(-kr)) * inv
                            kv = fac * dot * jw
                        for q in Fin[ov]:
                            acc_re[q] = acc_re[q] + kv * lv[i, b, q]
            for p in Fin[ou]:
                lpw = lu[i, a, p] * wa
                for q in Fin[ov]:
                    if is_helm:
                        out[i, p, q] = out[i, p, q] + lpw * (
                            acc_re[q] + 1j * acc_im[q]
                        )
                    else:
                        out[i, p, q] = out[i, p, q] + lpw * acc_re[q]

@kernel(non_polyhedral=True)
def closest_point_flat_quad_knl(
    pos_t: Arr[Fin[nt], Fin[3], T], geom: Arr[Fin[5], Fin[3], T],
    ua: T, ub: T, va: T, vb: T,
    uc_out: Arr[Fin[nt], T], vc_out: Arr[Fin[nt], T], dist_out: Arr[Fin[nt], T],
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
        b1, b2 = rx * e1x + ry * e1y + rz * e1z, rx * e2x + ry * e2y + rz * e2z
        up, vp = (g22f * b1 - g12f * b2) / detf, (-g12f * b1 + g11f * b2) / detf
        if up >= ua and up <= ub and vp >= va and vp <= vb:
            uc, vc = up, vp
        else:
            bd2, uc, vc = 1e300, ua, va
            for ie in range(4):
                is_v = ie < 2
                fx = (va if ie == 0 else vb) if is_v else (ua if ie == 2 else ub)
                ax = e2x if is_v else e1x
                ay = e2y if is_v else e1y
                az = e2z if is_v else e1z
                bx = e1x if is_v else e2x
                by = e1y if is_v else e2y
                bz = e1z if is_v else e2z
                rsx, rsy, rsz = rx - fx * ax, ry - fx * ay, rz - fx * az
                cc = (rsx * bx + rsy * by + rsz * bz) / (g11f if is_v else g22f)
                lo = ua if is_v else va
                hi = ub if is_v else vb
                cc = lo if cc < lo else (hi if cc > hi else cc)
                dx, dy, dz = rsx - cc * bx, rsy - cc * by, rsz - cc * bz
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < bd2:
                    bd2 = d2
                    uc = cc if is_v else fx
                    vc = fx if is_v else cc
        dx = tx - (p00x + uc * e1x + vc * e2x)
        dy = ty - (p00y + uc * e1y + vc * e2y)
        dz = tz - (p00z + uc * e1z + vc * e2z)
        uc_out[i] = uc
        vc_out[i] = vc
        dist_out[i] = np.sqrt(dx * dx + dy * dy + dz * dz)

@kernel(non_polyhedral=True)
def closest_point_bilinear_quad_knl(
    pos_t: Arr[Fin[nt], Fin[3], T], geom: Arr[Fin[5], Fin[3], T],
    ua: T, ub: T, va: T, vb: T, n_iter: I32, refine_edges: I32,
    uc_out: Arr[Fin[nt], T], vc_out: Arr[Fin[nt], T], dist_out: Arr[Fin[nt], T],
    ju_out: Arr[Fin[nt], Fin[3], T], jv_out: Arr[Fin[nt], Fin[3], T],
):
    """Analytic-Jacobian Newton closest-point projection on a bilinear quad."""
    p00x, p00y, p00z = geom[0, 0], geom[0, 1], geom[0, 2]
    e1x, e1y, e1z = geom[1, 0], geom[1, 1], geom[1, 2]
    e2x, e2y, e2z = geom[2, 0], geom[2, 1], geom[2, 2]
    d12x, d12y, d12z = geom[3, 0], geom[3, 1], geom[3, 2]
    du_g, dv_g = 0.25 * (ub - ua), 0.25 * (vb - va)
    for i in Fin[nt]:
        tx, ty, tz = pos_t[i, 0], pos_t[i, 1], pos_t[i, 2]
        bd2, uc, vc = 1e300, ua, va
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
                    bd2, uc, vc = d2, ug, vg
        for _it in range(n_iter):
            uv = uc * vc
            rvx = tx - (p00x + uc * e1x + vc * e2x + uv * d12x)
            rvy = ty - (p00y + uc * e1y + vc * e2y + uv * d12y)
            rvz = tz - (p00z + uc * e1z + vc * e2z + uv * d12z)
            jux, juy, juz = e1x + vc * d12x, e1y + vc * d12y, e1z + vc * d12z
            jvx, jvy, jvz = e2x + uc * d12x, e2y + uc * d12y, e2z + uc * d12z
            g11 = jux * jux + juy * juy + juz * juz + 1e-18
            g12 = jux * jvx + juy * jvy + juz * jvz
            g22 = jvx * jvx + jvy * jvy + jvz * jvz + 1e-18
            b1 = jux * rvx + juy * rvy + juz * rvz
            b2 = jvx * rvx + jvy * rvy + jvz * rvz
            det = g11 * g22 - g12 * g12
            det = 1e-28 if det < 1e-28 else det
            du, dv = (g22 * b1 - g12 * b2) / det, (-g12 * b1 + g11 * b2) / det
            un = uc + du
            un = ua if un < ua else (ub if un > ub else un)
            vn = vc + dv
            vn = va if vn < va else (vb if vn > vb else vn)
            if refine_edges != 0:
                uvn = un * vn
                nx0 = tx - (p00x + un * e1x + vn * e2x + uvn * d12x)
                ny0 = ty - (p00y + un * e1y + vn * e2y + uvn * d12y)
                nz0 = tz - (p00z + un * e1z + vn * e2z + uvn * d12z)
                if (
                    nx0 * nx0 + ny0 * ny0 + nz0 * nz0
                    <= rvx * rvx + rvy * rvy + rvz * rvz + 1e-30
                ):
                    uc, vc = un, vn
                else:
                    uh, vh = uc + 0.5 * du, vc + 0.5 * dv
                    uc = ua if uh < ua else (ub if uh > ub else uh)
                    vc = va if vh < va else (vb if vh > vb else vh)
            else:
                uc, vc = un, vn
        if refine_edges != 0:
            for ax in range(2):
                on_b = (
                    (uc <= ua + 1e-13 or uc >= ub - 1e-13) if ax == 0
                    else (vc <= va + 1e-13 or vc >= vb - 1e-13)
                )
                if on_b:
                    for _er in range(4):
                        uv = uc * vc
                        rvx = tx - (p00x + uc * e1x + vc * e2x + uv * d12x)
                        rvy = ty - (p00y + uc * e1y + vc * e2y + uv * d12y)
                        rvz = tz - (p00z + uc * e1z + vc * e2z + uv * d12z)
                        jex = (e2x + uc * d12x) if ax == 0 else (e1x + vc * d12x)
                        jey = (e2y + uc * d12y) if ax == 0 else (e1y + vc * d12y)
                        jez = (e2z + uc * d12z) if ax == 0 else (e1z + vc * d12z)
                        st = (jex * rvx + jey * rvy + jez * rvz) / (
                            jex * jex + jey * jey + jez * jez + 1e-18
                        )
                        if ax == 0:
                            vn = vc + st
                            vc = va if vn < va else (vb if vn > vb else vn)
                        else:
                            un = uc + st
                            uc = ua if un < ua else (ub if un > ub else un)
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

@kernel(non_polyhedral=True)
def barycentric_lagrange_batch_knl(
    src_scaled: Arr[Fin[np_ord], T], bw: Arr[Fin[np_ord], T],
    mid: T, inv_scale: T, dst: Arr[Fin[nt], Fin[nq], T],
    out: Arr[Fin[nt], Fin[nq], Fin[np_ord], T],
):
    """Evaluate batched 1D barycentric Lagrange weights with exact-node guard."""
    for i in Fin[nt]:
        for j in Fin[nq]:
            d, hit = (dst[i, j] - mid) * inv_scale, -1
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

@kernel
def dlp_2d_laplace_knl(
    xt: Arr[Fin[nt], Fin[2], T], xs: Arr[Fin[ns], Fin[2], T],
    nrm: Arr[Fin[ns], Fin[2], T], ws: Arr[Fin[ns], T], scale: T,
    out: Arr[Fin[nt], Fin[ns], T],
):
    """Evaluate weighted 2D Laplace double-layer kernel matrix."""
    inv2pi = _INV_2PI
    for i in Fin[nt]:
        x0, x1 = xt[i, 0], xt[i, 1]
        for j in Fin[ns]:
            dx, dy = x0 - xs[j, 0], x1 - xs[j, 1]
            r2 = dx * dx + dy * dy
            if r2 > 0.0:
                dot = dx * nrm[j, 0] + dy * nrm[j, 1]
                out[i, j] = (dot * inv2pi / r2) * ws[j] * scale
            else:
                out[i, j] = 0.0

@kernel
def eval_panel_2d_laplace_knl(
    zt_re: Arr[Fin[nt], T], zt_im: Arr[Fin[nt], T], ct: Arr[Fin[nt], I32],
    off_t_re: Arr[Fin[nt], T], off_t_im: Arr[Fin[nt], T],
    yz_re: Arr[Fin[ns], T], yz_im: Arr[Fin[ns], T], yc: Arr[Fin[ns], I32],
    yoff_re: Arr[Fin[ns], T], yoff_im: Arr[Fin[ns], T],
    ny_re: Arr[Fin[ns], T], ny_im: Arr[Fin[ns], T],
    wv: Arr[Fin[ns], T], is_dirichlet: I32, compute_grad: I32,
    pot: Arr[Fin[nt], T], gx: Arr[Fin[nt], T], gy: Arr[Fin[nt], T],
):
    """Accumulate 2D Laplace panel DLP or SLP potential and optional gradient."""
    inv2pi = _INV_2PI
    for i in Fin[nt]:
        ztr, zti, ci = zt_re[i], zt_im[i], ct[i]
        otr, oti = off_t_re[i], off_t_im[i]
        for j in Fin[ns]:
            if ci == yc[j]:
                dx, dy = otr - yoff_re[j], oti - yoff_im[j]
            else:
                dx, dy = ztr - yz_re[j], zti - yz_im[j]
            r2 = dx * dx + dy * dy
            if r2 > 0.0:
                w, inv_r2 = wv[j], 1.0 / r2
                if is_dirichlet != 0:
                    nx, ny = ny_re[j], ny_im[j]
                    dot, fac = dx * nx + dy * ny, inv2pi * inv_r2
                    pot[i] = pot[i] + (fac * dot) * w
                    if compute_grad != 0:
                        ur2 = dot * inv_r2
                        gx[i] = gx[i] + fac * (nx - 2.0 * ur2 * dx) * w
                        gy[i] = gy[i] + fac * (ny - 2.0 * ur2 * dy) * w
                else:
                    pot[i] = pot[i] + (-0.5 * inv2pi * np.log(r2)) * w
                    if compute_grad != 0:
                        fac = -inv2pi * inv_r2
                        gx[i] = gx[i] + (fac * dx) * w
                        gy[i] = gy[i] + (fac * dy) * w

@kernel
def far_dirichlet_diff_2d_knl(
    dz_re: Arr[Fin[nt], T], dz_im: Arr[Fin[nt], T],
    d0_re: Arr[Fin[ns], T], d0_im: Arr[Fin[ns], T],
    yt_re: Arr[Fin[ns], T], yt_im: Arr[Fin[ns], T],
    wv: Arr[Fin[ns], T], out: Arr[Fin[nt], T],
):
    """Accumulate cancellation-free 2D Laplace far Dirichlet difference."""
    invpi = _INV_PI
    for i in Fin[nt]:
        dzr, dzi = dz_re[i], dz_im[i]
        for j in Fin[ns]:
            d0r, d0i = d0_re[j], d0_im[j]
            sdr, sdi = d0r + dzr, d0i + dzi
            nr = yt_re[j] * dzr - yt_im[j] * dzi
            ni = yt_re[j] * dzi + yt_im[j] * dzr
            dr, di = sdr * d0r - sdi * d0i, sdr * d0i + sdi * d0r
            d2 = dr * dr + di * di
            if d2 > 0.0:
                out[i] = out[i] + ((ni * dr - nr * di) * invpi / d2) * wv[j]

@kernel
def dlp_axi_3d_knl(
    rt: T, zt: T, rs: Arr[Fin[nu_q], T], zs: Arr[Fin[nu_q], T],
    nrs: Arr[Fin[nu_q], T], nzs: Arr[Fin[nu_q], T],
    js: Arr[Fin[nu_q], T], wu: Arr[Fin[nu_q], T],
    dphi: Arr[Fin[nphi_q], T], wphi: Arr[Fin[nphi_q], T],
    param: T, scale: T, is_yukawa: I32, is_helm: Const[bool],
    out: Arr[Fin[nphi_q], Fin[nu_q], TC],
):
    """Evaluate weighted 3D axisymmetric DLP (real or Helmholtz) on ``(dphi, u)``."""
    inv4pi = _INV_4PI
    for ip in Fin[nphi_q]:
        sh = np.sin(0.5 * dphi[ip])
        sh2, wp = sh * sh, wphi[ip] * scale
        for iu in Fin[nu_q]:
            dr, dz = rt - rs[iu], zt - zs[iu]
            r2 = dr * dr + 4.0 * rt * rs[iu] * sh2 + dz * dz
            if r2 > 0.0:
                r = np.sqrt(r2)
                dot = (dr - 2.0 * rt * sh2) * nrs[iu] + dz * nzs[iu]
                fac = (dot * inv4pi / (r2 * r)) * js[iu] * wu[iu] * wp
                if is_helm:
                    kr = param * r
                    ck, sk = np.cos(kr), np.sin(kr)
                    out[ip, iu] = (
                        ((ck + kr * sk) * fac) + 1j * ((sk - kr * ck) * fac)
                    )
                elif is_yukawa == 0:
                    out[ip, iu] = fac
                else:
                    kr = param * r
                    out[ip, iu] = (1.0 + kr) * np.exp(-kr) * fac
            else:
                out[ip, iu] = 0.0 + 0.0j if is_helm else 0.0
