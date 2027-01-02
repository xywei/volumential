# SPDX-License-Identifier: MIT
"""Unified 3D face quadrature, closest-point projection, and shell operators."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from . import _loopty_bundle as _lb, primitives as _pr, vertex_domains as _vd


def _quad_orders(order) -> tuple[int, int]:
    return (
        (int(order[0]), int(order[1]))
        if isinstance(order, tuple) else (int(order), int(order))
    )

def _quad_n_dof(order) -> int:
    ou, ov = _quad_orders(order)
    return ou * ov

def _eval_face_quad_nodes(face, ua: float, ub: float, va: float, vb: float, order):
    ou, ov = _quad_orders(order)
    u, wu = _pr.gl_panel(ou, ua, ub)
    v, wv = _pr.gl_panel(ov, va, vb)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pos, nrm, jac = face.eval_fn(uu, vv)
    return (
        pos.reshape(-1, 3), nrm.reshape(-1, 3),
        (wu[:, None] * wv[None, :] * jac).ravel(),
    )

def _eval_dlp_3d_weighted(
    xt: np.ndarray, xs: np.ndarray, nrms: np.ndarray, wts: np.ndarray,
    pde: str, param: float, *, scale: float = 1.0, diff_only: bool = False,
) -> np.ndarray:
    """Evaluate weighted 3D DLP ``scale * K(xt, xs) * wts`` via Loopty or NumPy."""
    if (lp := _lb.eval_dlp_3d_block_loopty(
        xt, xs, nrms, wts, pde, param, scale=scale, diff_only=diff_only,
    )) is not None:
        return lp
    k = (
        _pr.dlp_kernel_3d_diff_from_laplace(
            xt[:, None], xs[None], nrms[None], pde, param,
        )
        if diff_only else _pr.dlp_kernel_3d_split(
            xt[:, None], xs[None], nrms[None], 1.0, pde, param, "full",
        )
    )
    return (scale * k) * wts[None]

def _composite_gl_nodes(edges: np.ndarray, tr: np.ndarray, wr: np.ndarray):
    de = edges[1:, None] - edges[:-1, None]
    return (edges[:-1, None] + de * tr[None]).ravel(), (de * wr[None]).ravel()

def _composite_sinh_1d_batch(a, b, x0_arr, delta_arr, xi_step=2.6, n_per=10):
    delta = np.maximum(delta_arr, 1e-14)
    xa, xb = np.arcsinh((a - x0_arr) / delta), np.arcsinh((b - x0_arr) / delta)
    tr, wr = _pr.gl_panel(n_per, 0.0, 1.0)
    px, pw = [], []
    for ms, lo, hi in (
        (
            float(np.max(np.maximum(-xa, 0.0))),
            np.minimum(xa, np.minimum(xb, 0.0)), np.minimum(xb, 0.0),
        ),
        (
            float(np.max(np.maximum(xb, 0.0))),
            np.maximum(xa, 0.0), np.maximum(xb, np.maximum(xa, 0.0)),
        ),
    ):
        if ms > 1e-12:
            ed = np.linspace(0.0, 1.0, max(1, min(8, math.ceil(ms / xi_step))) + 1)
            s, ws = _composite_gl_nodes(ed, tr, wr)
            sp = hi - lo
            px.append(lo[:, None] + sp[:, None] * s[None])
            pw.append(sp[:, None] * ws[None])
    xi = np.concatenate(px, 1) if px else np.zeros((len(x0_arr), 1))
    wxi = np.concatenate(pw, 1) if pw else np.zeros((len(x0_arr), 1))
    d = delta[:, None]
    return x0_arr[:, None] + d * np.sinh(xi), d * np.cosh(xi) * wxi

def _closest_point_flat_quad(pos_t, flat_geom, ua, ub, va, vb):
    os, e1, e2, _ = flat_geom
    rel = pos_t - os[None]
    g11, g12, g22 = float(e1 @ e1), float(e1 @ e2), float(e2 @ e2)
    det = max(g11 * g22 - g12 * g12, 1e-30)
    b1, b2 = rel @ e1, rel @ e2
    up, vp = (g22 * b1 - g12 * b2) / det, (-g12 * b1 + g11 * b2) / det
    inside = (up >= ua) & (up <= ub) & (vp >= va) & (vp <= vb)
    uc, vc = np.clip(up, ua, ub), np.clip(vp, va, vb)
    if not np.all(inside):
        oi = np.where(~inside)[0]
        ro, bd2 = rel[oi], np.full(len(oi), np.inf)
        bu, bv = np.empty(len(oi)), np.empty(len(oi))
        for is_u, fixes, ef, ev, gv, lo, hi in (
            (False, (va, vb), e2, e1, g11, ua, ub),
            (True, (ua, ub), e1, e2, g22, va, vb),
        ):
            for fx in fixes:
                rs = ro - fx * ef[None]
                cc = np.clip((rs @ ev) / gv, lo, hi)
                d2 = np.sum((rs - cc[:, None] * ev[None]) ** 2, axis=-1)
                bet = d2 < bd2
                bd2 = np.where(bet, d2, bd2)
                bu = np.where(bet, fx if is_u else cc, bu)
                bv = np.where(bet, cc if is_u else fx, bv)
        uc[oi], vc[oi] = bu, bv
    pcl = os[None] + uc[:, None] * e1[None] + vc[:, None] * e2[None]
    return uc, vc, np.linalg.norm(pos_t - pcl, axis=-1)

def _quad_dist_and_diam(pos_t, face, ua, ub, va, vb, *, pc=None, order=None):
    """Estimate target distance and diameter for a flat or general 3D quad."""
    if face.flat_geom is not None:
        _, e1, e2, _ = face.flat_geom
        cp_fl = (
            _lb.closest_point_flat_quad_loopty(
                pos_t, face.bilinear_geom, ua, ub, va, vb,
            )
            if (face.bilinear_geom is not None and len(pos_t) >= 8) else None
        )
        uc, vc, dest = (
            _closest_point_flat_quad(pos_t, face.flat_geom, ua, ub, va, vb)
            if cp_fl is None else cp_fl
        )
        d1, d2 = (ub - ua) * e1, (vb - va) * e2
        diam = max(
            float(np.linalg.norm(d1 + d2)), float(np.linalg.norm(d1 - d2)), 1e-14,
        )
        return uc, vc, dest, diam
    pts = _eval_face_quad_nodes(face, ua, ub, va, vb, order)[0] if pc is None else pc
    pmin, pmax = np.min(pts, axis=0), np.max(pts, axis=0)
    hd = float(np.linalg.norm(0.5 * (pmax - pmin)))
    dest = np.maximum(
        np.linalg.norm(pos_t - 0.5 * (pmin + pmax)[None], axis=-1) - hd, 0.0,
    )
    return np.empty(0), np.empty(0), dest, max(2.0 * hd, 1e-14)

def _closest_point_general_quad(
    pos_t, face, ua, ub, va, vb, *, n_iter: int = 6, refine_edges: bool = True,
):
    ug, vg = np.meshgrid(
        np.linspace(ua, ub, 5), np.linspace(va, vb, 5), indexing="ij",
    )
    pg = face.eval_fn(ug, vg)[0].reshape(-1, 3)
    im = np.argmin(np.linalg.norm(pos_t[:, None] - pg[None], axis=-1), axis=1)
    uc, vc = ug.ravel()[im].copy(), vg.ravel()[im].copy()
    eu, ev = 1e-6 * max(ub - ua, 1e-8), 1e-6 * max(vb - va, 1e-8)

    def _jac(u, v):
        return (
            (face.eval_fn(u + eu, v)[0] - face.eval_fn(u - eu, v)[0]) / (2 * eu),
            (face.eval_fn(u, v + ev)[0] - face.eval_fn(u, v - ev)[0]) / (2 * ev),
        )

    for _ in range(n_iter):
        rv = pos_t - face.eval_fn(uc, vc)[0]
        ju, jv = _jac(uc, vc)
        g11 = np.sum(ju * ju, -1) + 1e-18
        g12, g22 = np.sum(ju * jv, -1), np.sum(jv * jv, -1) + 1e-18
        b1, b2 = np.sum(ju * rv, -1), np.sum(jv * rv, -1)
        det = np.maximum(g11 * g22 - g12 * g12, 1e-28)
        du, dv = (g22 * b1 - g12 * b2) / det, (-g12 * b1 + g11 * b2) / det
        un, vn = np.clip(uc + du, ua, ub), np.clip(vc + dv, va, vb)
        if refine_edges:
            d2n = np.sum((pos_t - face.eval_fn(un, vn)[0]) ** 2, -1)
            imp = d2n <= np.sum(rv * rv, -1) + 1e-30
            uc = np.where(imp, un, np.clip(uc + 0.5 * du, ua, ub))
            vc = np.where(imp, vn, np.clip(vc + 0.5 * dv, va, vb))
        else:
            uc, vc = un, vn
    if refine_edges:
        for mask, vary_u in (
            ((uc <= ua + 1e-13) | (uc >= ub - 1e-13), False),
            ((vc <= va + 1e-13) | (vc >= vb - 1e-13), True),
        ):
            if np.any(mask):
                idx = np.where(mask)[0]
                for _ in range(4):
                    p0 = face.eval_fn(uc[idx], vc[idx])[0]
                    je = _jac(uc[idx], vc[idx])[0 if vary_u else 1]
                    st = np.sum(je * (pos_t[idx] - p0), -1) / (
                        np.sum(je * je, -1) + 1e-18
                    )
                    if vary_u:
                        uc[idx] = np.clip(uc[idx] + st, ua, ub)
                    else:
                        vc[idx] = np.clip(vc[idx] + st, va, vb)
    ju, jv = _jac(uc, vc)
    return uc, vc, np.linalg.norm(pos_t - face.eval_fn(uc, vc)[0], axis=-1), ju, jv

def composite_polar_sinh_quad(
    ua: float, ub: float, va: float, vb: float, u0: float, v0: float, dist: float,
    ju: np.ndarray, jv: np.ndarray,
    n_theta: int = 16, n_r_per: int = 10, xi_step: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build metric-isotropic composite polar-``sinh`` quadrature on a rectangle."""
    juv, jvv = np.asarray(ju, float), np.asarray(jv, float)
    a11 = max(float(np.linalg.norm(juv)), 1e-12)
    ex = juv / a11
    a12 = float(jvv @ ex)
    a22 = max(float(np.linalg.norm(jvv - a12 * ex)), 1e-12)
    inv_d, deff = 1.0 / (a11 * a22), max(float(dist), 1e-14)
    corners = tuple(
        np.array([a11 * (uv - u0) + a12 * (vv - v0), a22 * (vv - v0)], float)
        for uv, vv in ((ua, va), (ub, va), (ub, vb), (ua, vb))
    )
    tr, wr = _pr.gl_panel(n_r_per, 0.0, 1.0)
    ntg = max(10, min(14, n_theta)) if n_theta >= 14 else max(8, n_theta)
    tgl, wgl = _pr.gl_panel(ntg, 0.0, 1.0)
    usa, vsa, wsa = [], [], []
    for i in range(4):
        p0, p1 = corners[i], corners[(i + 1) % 4]
        if (el := float(np.linalg.norm(ed := p1 - p0))) <= 1e-15:
            continue
        th = ed / el
        nh = np.array([th[1], -th[0]], float)
        perp, s0, s1 = float(p0 @ nh), float(p0 @ th), float(p1 @ th)
        if perp <= 1e-15 or s1 <= s0 + 1e-15:
            continue
        t0, t1 = math.asinh(s0 / perp), math.asinh(s1 / perp)
        ted = (
            np.concatenate([
                np.linspace(t0, 0.0, max(1, math.ceil(abs(t0) / 1.5)) + 1)[:-1],
                np.linspace(0.0, t1, max(1, math.ceil(abs(t1) / 1.5)) + 1),
            ])
            if (t0 < -1e-12 and t1 > 1e-12)
            else np.linspace(t0, t1, max(1, math.ceil(abs(t1 - t0) / 1.5)) + 1)
        )
        tau, wtau = _composite_gl_nodes(ted, tgl, wgl)
        ct, st = np.cosh(tau), np.sinh(tau)
        xm = np.arcsinh((perp * ct) / deff)
        sn, sw = _composite_gl_nodes(
            np.linspace(0, 1, max(1, math.ceil(float(np.max(xm)) / xi_step)) + 1),
            tr, wr,
        )
        xi = xm[:, None] * sn[None]
        r = deff * np.sinh(xi)
        wxy = (wtau / ct)[:, None] * (xm[:, None] * sw[None]) * (
            deff * np.cosh(xi) * r
        )
        rc, rs = r / ct[:, None], r * (st / ct)[:, None]
        dvp = (rc * nh[1] + rs * th[1]) / a22
        dup = ((rc * nh[0] + rs * th[0]) - a12 * dvp) / a11
        usa.append(np.clip(u0 + dup, ua, ub).ravel())
        vsa.append(np.clip(v0 + dvp, va, vb).ravel())
        wsa.append((wxy * inv_d).ravel())
    if not usa:
        return np.array([u0]), np.array([v0]), np.array([0.0])
    return np.concatenate(usa), np.concatenate(vsa), np.concatenate(wsa)

def _eval_face_quad_block(
    pos_t, face, ua, ub, va, vb, order, pde, param,
    same_quad=False, diff_only=False, nq_hi=20, target_plane_id=-2, *,
    hardened=False, high_accuracy_close=False,
):
    dt, nt = _pr._pde_dtype(pde), len(pos_t)
    ou, ov = _quad_orders(order)
    ns = ou * ov
    if face.plane_id >= 0 and target_plane_id == face.plane_id:
        return np.zeros((nt, ns), dt)
    pinfo = (
        face.plane_info if face.plane_info is not None
        else (
            (face.flat_geom[0], face.flat_geom[3])
            if face.flat_geom is not None else None
        )
    )
    if pinfo is not None:
        dp = pos_t - pinfo[0][None]
        if np.all(np.abs(dp @ pinfo[1]) <= 1e-14 * np.linalg.norm(dp, axis=-1)):
            return np.zeros((nt, ns), dt)
    ps, nrms, ws = _eval_face_quad_nodes(face, ua, ub, va, vb, (ou, ov))
    uc_a, vc_a, dest, diam = _quad_dist_and_diam(
        pos_t, face, ua, ub, va, vb, pc=ps,
    )

    def _keval(xt, xs, nrm):
        if diff_only:
            return _pr.dlp_kernel_3d_diff_from_laplace(xt, xs, nrm, pde, param)
        return _pr.dlp_kernel_3d_split(xt, xs, nrm, 1.0, pde, param, "full")

    us, vs = _pr.gl_panel(ou, ua, ub)[0], _pr.gl_panel(ov, va, vb)[0]

    def _cpt(it, uq, vq, wq):
        pq, nq, jq = face.eval_fn(uq, vq)
        kv = _keval(pos_t[it, None], pq, nq) * jq * wq
        b2 = (
            _pr._bary_matrix_quiet(us, uq)[:, :, None]
            * _pr._bary_matrix_quiet(vs, vq)[:, None, :]
        )
        return kv @ b2.reshape(len(uq), ns)

    if same_quad:
        if face.plane_id >= 0:
            return np.zeros((nt, ns), dt)
        km = np.zeros((nt, ns), dt)
        um, vm, eps = 0.5 * (ua + ub), 0.5 * (va + vb), 1e-4 * min(ub - ua, vb - va)
        sx = max(float(np.linalg.norm(
            face.eval_fn(np.array([um + eps]), np.array([vm]))[0]
            - face.eval_fn(np.array([um - eps]), np.array([vm]))[0],
        )) / (2 * eps), 1e-6)
        sy = max(float(np.linalg.norm(
            face.eval_fn(np.array([um]), np.array([vm + eps]))[0]
            - face.eval_fn(np.array([um]), np.array([vm - eps]))[0],
        )) / (2 * eps), 1e-6)
        om = max(ou, ov)
        for ia, u0 in enumerate(us):
            for ib, v0 in enumerate(vs):
                q_p = _pr.sinh_polar_rect_quad(
                    ua, ub, va, vb, float(u0), float(v0), sx, sy,
                    n_tau=max(10, om + 3), n_r=max(14, om + 7),
                    tau_breaks=(-3.0, -1.5, 0.0, 1.5, 3.0),
                )
                km[ia * ov + ib] = _cpt(ia * ov + ib, *q_p)
        return km
    km = np.zeros((nt, ns), dt)
    fth, mth, uth = (
        (1.2, 0.25, 0.0) if diff_only else (
            (1.8, 0.65, 0.15) if (hardened and high_accuracy_close)
            else ((1.5, 0.55, 0.0) if hardened else (1.5, 0.6, 0.0))
        )
    )
    far, mid = dest > fth * diam, (dest <= fth * diam) & (dest > mth * diam)
    ci = np.where((~far) & (~mid))[0]
    ucc = vcc = dc = np.empty(0, float)
    juc = jvc = np.empty((0, 3), float)
    if len(ci) > 0:
        if face.flat_geom is not None:
            ucc, vcc, dc = uc_a[ci], vc_a[ci], dest[ci]
            juc = np.broadcast_to(face.flat_geom[1], (len(ci), 3))
            jvc = np.broadcast_to(face.flat_geom[2], (len(ci), 3))
        else:
            ni = 6 if hardened else 3
            cp_bl = (
                _lb.closest_point_bilinear_quad_loopty(
                    pos_t[ci], face.bilinear_geom, ua, ub, va, vb,
                    n_iter=ni, refine_edges=hardened,
                )
                if face.bilinear_geom is not None else None
            )
            ucc, vcc, dc, juc, jvc = (
                _closest_point_general_quad(
                    pos_t[ci], face, ua, ub, va, vb, n_iter=ni,
                    refine_edges=hardened,
                )
                if cp_bl is None else cp_bl
            )
            if hardened:
                rf, rm = dc > fth * diam, (dc <= fth * diam) & (dc > mth * diam)
                far[ci[rf]], mid[ci[rm]] = True, True
                kp = (~rf) & (~rm)
                ci, ucc, vcc, dc, juc, jvc = (
                    ci[kp], ucc[kp], vcc[kp], dc[kp], juc[kp], jvc[kp],
                )
    if np.any(far):
        km[far] = _eval_dlp_3d_weighted(
            pos_t[far], ps, nrms, ws, pde, param, diff_only=diff_only,
        )
    if np.any(mid):
        hi_c = hardened and high_accuracy_close
        nmu = max(14, ou + 6) if hi_c else max(12, ou + 4)
        nmv = max(14, ov + 6) if hi_c else max(12, ov + 4)
        um, wum = _pr.gl_panel(nmu, ua, ub)
        vm, wvm = _pr.gl_panel(nmv, va, vb)
        lum, lvm = _pr._bary_matrix_quiet(us, um), _pr._bary_matrix_quiet(vs, vm)
        uum, vvm = np.meshgrid(um, vm, indexing="ij")
        pm, nma, jm = face.eval_fn(uum, vvm)
        wm = (wum[:, None] * wvm[None] * jm).ravel()
        k_mw = _eval_dlp_3d_weighted(
            pos_t[mid], pm.reshape(-1, 3), nma.reshape(-1, 3), wm,
            pde, param, diff_only=diff_only,
        )
        km[mid] = np.matmul(
            lum.T, np.matmul(k_mw.reshape(-1, nmu, nmv), lvm),
        ).reshape(-1, ns)
    if len(ci) > 0:
        su = np.maximum(np.linalg.norm(juc, axis=-1), 1e-12)
        sv = np.maximum(np.linalg.norm(jvc, axis=-1), 1e-12)

        def _tsinh(ixs, uq, wuq, vq, wvq):
            ptn = pos_t[ixs]
            lu = _pr.barycentric_lagrange_batch(us, uq)
            lv = _pr.barycentric_lagrange_batch(vs, vq)
            if (
                face.bilinear_geom is not None
                and (blk_lp := _lb.eval_bilinear_face_tsinh_3d_loopty(
                    ptn, uq, wuq, lu, vq, wvq, lv, face.bilinear_geom, pde, param,
                    diff_only=diff_only, is_flat=(face.flat_geom is not None),
                )) is not None
            ):
                km[ixs] = blk_lp
                return
            shp = (len(ptn), uq.shape[1], vq.shape[1])
            pq, nq, jq = face.eval_fn(
                np.broadcast_to(uq[:, :, None], shp),
                np.broadcast_to(vq[:, None, :], shp),
            )
            kv = (
                _keval(ptn[:, None, None], pq, nq)
                * jq * wuq[:, :, None] * wvq[:, None]
            )
            km[ixs] = np.matmul(
                np.swapaxes(lu, -1, -2), np.matmul(kv, lv),
            ).reshape(-1, ns)

        if not hardened:
            tiers = (
                ((np.ones(len(ci), bool), 14),) if diff_only
                else ((dc > 0.15 * diam, 14), (dc <= 0.15 * diam, nq_hi))
            )
            for ms, nq in tiers:
                if np.any(ms):
                    _tsinh(
                        ci[ms],
                        *_pr.sinh_quad_1d_batch(
                            ua, ub, ucc[ms], dc[ms] / su[ms], nq,
                        ),
                        *_pr.sinh_quad_1d_batch(
                            va, vb, vcc[ms], dc[ms] / sv[ms], nq,
                        ),
                    )
        else:
            mside = np.minimum((ub - ua) * su, (vb - va) * sv)
            csk = np.abs(np.sum(juc * jvc, axis=-1)) / (su * sv)
            is_u = (
                (dc <= uth * mside) | ((csk > 0.35) & (dc <= 0.25 * mside))
                if uth > 0.0 else np.zeros(len(ci), bool)
            )
            if np.any(nu := ~is_u):
                xs, np_ = (
                    (4.5, 7) if diff_only
                    else ((1.6, 12) if high_accuracy_close else (2.8, 9))
                )
                _tsinh(
                    ci[nu],
                    *_composite_sinh_1d_batch(
                        ua, ub, ucc[nu], dc[nu] / su[nu], xs, np_,
                    ),
                    *_composite_sinh_1d_batch(
                        va, vb, vcc[nu], dc[nu] / sv[nu], xs, np_,
                    ),
                )
            if np.any(is_u):
                nth, nrp, xs = (
                    (22, 12, 1.8) if high_accuracy_close else (14, 8, 2.4)
                )
                for li in np.where(is_u)[0]:
                    gi = int(ci[li])
                    qp = composite_polar_sinh_quad(
                        ua, ub, va, vb, float(ucc[li]), float(vcc[li]),
                        float(dc[li]), juc[li], jvc[li],
                        n_theta=nth, n_r_per=nrp, xi_step=xs,
                    )
                    km[gi] = _cpt(gi, *qp)
    return km

def eval_face_quad_block_hardened(
    pos_t: np.ndarray, face: _vd.VertexFace3D,
    ua: float, ub: float, va: float, vb: float,
    order: int | tuple[int, int], pde: str, param: float,
    same_quad: bool = False, diff_only: bool = False,
    target_plane_id: int = -2, high_accuracy_close: bool = False,
) -> np.ndarray:
    """Assemble ``(nt, order_u*order_v)`` DLP block with close-eval hardening."""
    return _eval_face_quad_block(
        pos_t, face, ua, ub, va, vb, order, pde, param,
        same_quad=same_quad, diff_only=diff_only, target_plane_id=target_plane_id,
        hardened=True, high_accuracy_close=high_accuracy_close,
    )

def _assemble_quad_group_mat(
    quads_t, quads_s, pde, param, *, faces=None,
    same_group=False, diff_only=False, hardened=False,
):
    def _f(ref):
        return faces[ref] if (faces is not None and isinstance(ref, int)) else ref

    pt = np.vstack([
        _eval_face_quad_nodes(_f(f), ua, ub, va, vb, qo)[0]
        for f, ua, ub, va, vb, qo in quads_t
    ])
    ts = [_quad_n_dof(q[5]) for q in quads_t]
    ss = [_quad_n_dof(q[5]) for q in quads_s]
    to = np.cumsum([0, *ts[:-1]]).tolist() if ts else []
    so = np.cumsum([0, *ss[:-1]]).tolist() if ss else []
    mat = np.zeros((sum(ts), sum(ss)), dtype=_pr._pde_dtype(pde))
    tpl = [_f(f).plane_id for f, *_ in quads_t]
    for j, (fref, ua, ub, va, vb, qos) in enumerate(quads_s):
        fs, csl = _f(fref), slice(so[j], so[j] + ss[j])
        if same_group and fs.plane_id < 0:
            rsl = slice(to[j], to[j] + ts[j])
            mat[rsl, csl] = _eval_face_quad_block(
                pt[rsl], fs, ua, ub, va, vb, qos, pde, param,
                same_quad=True, diff_only=diff_only, hardened=hardened,
            )
        act = [
            i for i, tp in enumerate(tpl)
            if not (same_group and i == j)
            and not (fs.plane_id >= 0 and tp == fs.plane_id)
        ]
        if act:
            idx = np.concatenate([np.arange(to[i], to[i] + ts[i]) for i in act])
            mat[idx, csl] = _eval_face_quad_block(
                pt[idx], fs, ua, ub, va, vb, qos, pde, param,
                same_quad=False, diff_only=diff_only, hardened=hardened,
            )
    return mat

def _cluster_at_origin(cluster: _vd.VertexCluster3D) -> _vd.VertexCluster3D:
    if any(f.at_origin is None for f in cluster.faces):
        return cluster
    f0 = tuple(f.at_origin() for f in cluster.faces if f.at_origin)
    return _vd.VertexCluster3D(
        cluster.kind, f0, np.zeros(3), cluster.congruence_key,
        cluster.scale_invariant,
    )

def _normalize_vertex_face_cuts(n_faces: int, cuts):
    if cuts and isinstance(cuts[0], (int, float)):
        ct = tuple(float(c) for c in cuts)
        return tuple((ct, ct) for _ in range(n_faces))
    return tuple(
        (tuple(float(x) for x in u), tuple(float(x) for x in v)) for u, v in cuts
    )

def _build_cluster_step_ops(kind, n_faces, p_shell, edge_cuts, p_core=None):
    p, pc = p_shell, p_shell if p_core is None else p_core
    p2, pc2 = p * p, pc * pc
    tc, wc = _pr.gl_panel(pc, 0.0, 1.0)
    plc, pwlc = _pr._bary_pw_1d(tc, wc, pc, 0.0, 0.5)
    phs, pwhs = _pr._bary_pw_1d(tc, wc, p, 0.5, 1.0)
    if kind == "edge":
        pvcs, pwv = _pr._bary_pw_1d(tc, wc, p, 0.0, 1.0)
        epc, nc, ns = np.eye(pc), n_faces * pc2, n_faces * p2
        ps, pws = np.zeros((nc + ns, nc)), np.zeros((nc, nc + ns))
        plo, phi = np.kron(plc, epc), np.kron(phs, pvcs)
        pwlo, pwhi = np.kron(pwlc, epc), np.kron(pwhs, pwv)
        for f in range(n_faces):
            sc = slice(f * pc2, (f + 1) * pc2)
            ss = slice(nc + f * p2, nc + (f + 1) * p2)
            ps[sc, sc], ps[ss, sc], pws[sc, sc], pws[sc, ss] = plo, phi, pwlo, pwhi
        return ps, pws, nc, ns
    fcuts = _normalize_vertex_face_cuts(n_faces, edge_cuts)
    nc = n_faces * pc2
    ns = sum(((len(u) - 1) + (len(v) - 1) + 1) * p2 for u, v in fcuts)
    ps, pws, soff = np.zeros((nc + ns, nc)), np.zeros((nc, nc + ns)), nc
    for f, (uc, vc) in enumerate(fcuts):
        sc = slice(f * pc2, (f + 1) * pc2)
        ps[sc, sc], pws[sc, sc] = np.kron(plc, plc), np.kron(pwlc, pwlc)
        for is_u, cuts_ax in ((True, uc), (False, vc)):
            for a, b in pairwise(cuts_ax):
                pe, pwe = _pr._bary_pw_1d(tc, wc, p, 0.5 * a, 0.5 * b)
                sb = slice(soff, soff + p2)
                ps[sb, sc] = np.kron(pe, phs) if is_u else np.kron(phs, pe)
                pws[sc, sb] = np.kron(pwe, pwhs) if is_u else np.kron(pwhs, pwe)
                soff += p2
        sb = slice(soff, soff + p2)
        ps[sb, sc], pws[sc, sb] = np.kron(phs, phs), np.kron(pwhs, pwhs)
        soff += p2
    return ps, pws, nc, ns

def _cluster_shell_quads(
    kind, n_faces, r_in, r_out, shell_type, edge_cuts, p_shell,
    p_core=None, face_r_scales=None,
):
    pc = p_shell if p_core is None else p_core
    if kind == "smooth":
        return [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in range(n_faces)]
    if kind == "edge":
        return [
            (
                f, 0.0 if shell_type == "core" else r_in * sc, r_out * sc, 0.0, 1.0,
                pc if shell_type == "core" else p_shell,
            )
            for f in range(n_faces)
            for sc in (1.0 if face_r_scales is None else float(face_r_scales[f]),)
        ]
    quads = []
    for f, (uc, vc) in enumerate(_normalize_vertex_face_cuts(n_faces, edge_cuts)):
        if shell_type == "core":
            quads.append((f, 0.0, r_out, 0.0, r_out, pc))
        else:
            quads.extend(
                (f, r_in * a, r_in * b, r_in, r_out, p_shell)
                for a, b in pairwise(uc)
            )
            quads.extend(
                (f, r_in, r_out, r_in * a, r_in * b, p_shell)
                for a, b in pairwise(vc)
            )
            quads.append((f, r_in, r_out, r_in, r_out, p_shell))
    return quads

def _edge_cluster_dihedral_and_ratio(cluster):
    up, vp = np.array([0.0, 1e-6]), np.array([0.5, 0.5])
    p0, n0, _ = cluster.faces[0].eval_fn(up, vp)
    p1 = cluster.faces[1].eval_fn(up, vp)[0]
    t0, t1 = p0[1] - p0[0], p1[1] - p1[0]
    l0, l1 = float(np.linalg.norm(t0)), float(np.linalg.norm(t1))
    u0, u1 = t0 / max(l0, 1e-300), t1 / max(l1, 1e-300)
    ang = math.acos(float(np.clip(u0 @ u1, -1.0, 1.0)))
    dih = 2.0 * math.pi - ang if float(u1 @ n0[0]) > 0.0 else ang
    return dih, l1 / max(l0, 1e-300)
