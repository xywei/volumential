# SPDX-License-Identifier: MIT
"""Unified 3D face quadrature, closest-point projection, and shell operators."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np

from volumential.fmm.recursive_3d_rcip.primitives import (
    _bary_matrix_quiet,
    barycentric_lagrange_batch,
    dlp_kernel_3d_diff_from_laplace,
    dlp_kernel_3d_split,
    gl_panel,
    sinh_polar_rect_quad,
    sinh_quad_1d_batch,
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    VertexCluster3D,
    VertexFace3D,
)


def _quad_orders(order: int | tuple[int, int]) -> tuple[int, int]:
    """Unpack isotropic ``int`` or anisotropic ``(order_u, order_v)`` order."""
    if isinstance(order, tuple):
        return int(order[0]), int(order[1])
    o = int(order)
    return o, o


def _quad_n_dof(order: int | tuple[int, int]) -> int:
    """Return total tensor-product DOF count ``order_u * order_v``."""
    ou, ov = _quad_orders(order)
    return ou * ov


def _eval_face_quad_nodes(
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int | tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D positions, normals, and quadrature weights on a face quad."""
    ou, ov = _quad_orders(order)
    u, wu = gl_panel(ou, ua, ub)
    v, wv = gl_panel(ov, va, vb)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pos, nrm, jac = face.eval_fn(uu, vv)
    wts = (wu[:, None] * wv[None, :] * jac).ravel()
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), wts


def _composite_sinh_1d_batch(
    a: float,
    b: float,
    x0_arr: np.ndarray,
    delta_arr: np.ndarray,
    xi_step: float = 2.6,
    n_per: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized composite split 1D ``sinh``-clustered Gauss-Legendre rule."""
    delta = np.maximum(delta_arr, 1e-14)
    xi_a = np.arcsinh((a - x0_arr) / delta)
    xi_b = np.arcsinh((b - x0_arr) / delta)
    t_ref, w_ref = gl_panel(n_per, 0.0, 1.0)
    parts_xi: list[np.ndarray] = []
    parts_w: list[np.ndarray] = []

    for max_span, lo, hi in (
        (
            float(np.max(np.maximum(-xi_a, 0.0))),
            np.minimum(xi_a, np.minimum(xi_b, 0.0)),
            np.minimum(xi_b, 0.0),
        ),
        (
            float(np.max(np.maximum(xi_b, 0.0))),
            np.maximum(xi_a, 0.0),
            np.maximum(xi_b, np.maximum(xi_a, 0.0)),
        ),
    ):
        if max_span > 1e-12:
            n_seg = max(1, min(8, math.ceil(max_span / xi_step)))
            edges = np.linspace(0.0, 1.0, n_seg + 1)
            de = edges[1:, None] - edges[:-1, None]
            s = (edges[:-1, None] + de * t_ref[None, :]).ravel()
            ws = (de * w_ref[None, :]).ravel()
            span = hi - lo
            parts_xi.append(lo[:, None] + span[:, None] * s[None, :])
            parts_w.append(span[:, None] * ws[None, :])

    if not parts_xi:
        xi = np.zeros((len(x0_arr), 1), dtype=float)
        w_xi = np.zeros((len(x0_arr), 1), dtype=float)
    else:
        xi = np.concatenate(parts_xi, axis=1)
        w_xi = np.concatenate(parts_w, axis=1)
    return (
        x0_arr[:, None] + delta[:, None] * np.sinh(xi),
        delta[:, None] * np.cosh(xi) * w_xi,
    )


def _closest_point_flat_quad(
    pos_t: np.ndarray,
    flat_geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ua: float,
    ub: float,
    va: float,
    vb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact closest parametric point on a flat parallelogram."""
    o_s, e1_s, e2_s, _ = flat_geom
    rel = pos_t - o_s[None, :]
    g11 = float(np.dot(e1_s, e1_s))
    g12 = float(np.dot(e1_s, e2_s))
    g22 = float(np.dot(e2_s, e2_s))
    det = max(g11 * g22 - g12 * g12, 1e-30)
    b1 = rel @ e1_s
    b2 = rel @ e2_s
    up = (g22 * b1 - g12 * b2) / det
    vp = (-g12 * b1 + g11 * b2) / det
    inside = (up >= ua) & (up <= ub) & (vp >= va) & (vp <= vb)
    u_cl = np.clip(up, ua, ub)
    v_cl = np.clip(vp, va, vb)

    if not np.all(inside):
        out_idx = np.where(~inside)[0]
        r_out = rel[out_idx]
        best_d2 = np.full(len(out_idx), np.inf, dtype=float)
        best_u = np.empty(len(out_idx), dtype=float)
        best_v = np.empty(len(out_idx), dtype=float)
        for v_fix in (va, vb):
            r_seg = r_out - v_fix * e2_s[None, :]
            uc = np.clip((r_seg @ e1_s) / g11, ua, ub)
            d2 = np.sum((r_seg - uc[:, None] * e1_s[None, :]) ** 2, axis=-1)
            bet = d2 < best_d2
            best_d2, best_u, best_v = (
                np.where(bet, d2, best_d2),
                np.where(bet, uc, best_u),
                np.where(bet, v_fix, best_v),
            )
        for u_fix in (ua, ub):
            r_seg = r_out - u_fix * e1_s[None, :]
            vc = np.clip((r_seg @ e2_s) / g22, va, vb)
            d2 = np.sum((r_seg - vc[:, None] * e2_s[None, :]) ** 2, axis=-1)
            bet = d2 < best_d2
            best_d2, best_u, best_v = (
                np.where(bet, d2, best_d2),
                np.where(bet, u_fix, best_u),
                np.where(bet, vc, best_v),
            )
        u_cl[out_idx], v_cl[out_idx] = best_u, best_v

    p_cl = (
        o_s[None, :] + u_cl[:, None] * e1_s[None, :] + v_cl[:, None] * e2_s[None, :]
    )
    return u_cl, v_cl, np.linalg.norm(pos_t - p_cl, axis=-1)


def _closest_point_general_quad(
    pos_t: np.ndarray,
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    *,
    n_iter: int = 6,
    refine_edges: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute closest point and tangent vectors on a general parametric quad."""
    uug, vvg = np.meshgrid(
        np.linspace(ua, ub, 5), np.linspace(va, vb, 5), indexing="ij"
    )
    pg_flat = face.eval_fn(uug, vvg)[0].reshape(-1, 3)
    idx_min = np.argmin(
        np.linalg.norm(pos_t[:, None, :] - pg_flat[None, :, :], axis=-1), axis=1
    )
    u_cl = uug.ravel()[idx_min].copy()
    v_cl = vvg.ravel()[idx_min].copy()
    eps_u = 1e-6 * max(ub - ua, 1e-8)
    eps_v = 1e-6 * max(vb - va, 1e-8)

    for _ in range(n_iter):
        p0 = face.eval_fn(u_cl, v_cl)[0]
        ju = (
            face.eval_fn(u_cl + eps_u, v_cl)[0] - face.eval_fn(u_cl - eps_u, v_cl)[0]
        ) / (2.0 * eps_u)
        jv = (
            face.eval_fn(u_cl, v_cl + eps_v)[0] - face.eval_fn(u_cl, v_cl - eps_v)[0]
        ) / (2.0 * eps_v)
        res_v = pos_t - p0
        g11 = np.sum(ju * ju, axis=-1) + 1e-18
        g12 = np.sum(ju * jv, axis=-1)
        g22 = np.sum(jv * jv, axis=-1) + 1e-18
        b1 = np.sum(ju * res_v, axis=-1)
        b2 = np.sum(jv * res_v, axis=-1)
        det = np.maximum(g11 * g22 - g12 * g12, 1e-28)
        du_s = (g22 * b1 - g12 * b2) / det
        dv_s = (-g12 * b1 + g11 * b2) / det
        u_new = np.clip(u_cl + du_s, ua, ub)
        v_new = np.clip(v_cl + dv_s, va, vb)
        if refine_edges:
            p_new = face.eval_fn(u_new, v_new)[0]
            imp = (
                np.sum((pos_t - p_new) ** 2, axis=-1)
                <= np.sum(res_v**2, axis=-1) + 1e-30
            )
            u_cl = np.where(imp, u_new, np.clip(u_cl + 0.5 * du_s, ua, ub))
            v_cl = np.where(imp, v_new, np.clip(v_cl + 0.5 * dv_s, va, vb))
        else:
            u_cl, v_cl = u_new, v_new

    if refine_edges:
        for on_edge, vary_u in (
            ((u_cl <= ua + 1e-13) | (u_cl >= ub - 1e-13), False),
            ((v_cl <= va + 1e-13) | (v_cl >= vb - 1e-13), True),
        ):
            if np.any(on_edge):
                idx = np.where(on_edge)[0]
                for _ in range(4):
                    p0 = face.eval_fn(u_cl[idx], v_cl[idx])[0]
                    if vary_u:
                        j_e = (
                            face.eval_fn(u_cl[idx] + eps_u, v_cl[idx])[0]
                            - face.eval_fn(u_cl[idx] - eps_u, v_cl[idx])[0]
                        ) / (2.0 * eps_u)
                        step = np.sum(j_e * (pos_t[idx] - p0), axis=-1) / (
                            np.sum(j_e * j_e, axis=-1) + 1e-18
                        )
                        u_cl[idx] = np.clip(u_cl[idx] + step, ua, ub)
                    else:
                        j_e = (
                            face.eval_fn(u_cl[idx], v_cl[idx] + eps_v)[0]
                            - face.eval_fn(u_cl[idx], v_cl[idx] - eps_v)[0]
                        ) / (2.0 * eps_v)
                        step = np.sum(j_e * (pos_t[idx] - p0), axis=-1) / (
                            np.sum(j_e * j_e, axis=-1) + 1e-18
                        )
                        v_cl[idx] = np.clip(v_cl[idx] + step, va, vb)

    p_cl = face.eval_fn(u_cl, v_cl)[0]
    ju = (
        face.eval_fn(u_cl + eps_u, v_cl)[0] - face.eval_fn(u_cl - eps_u, v_cl)[0]
    ) / (2.0 * eps_u)
    jv = (
        face.eval_fn(u_cl, v_cl + eps_v)[0] - face.eval_fn(u_cl, v_cl - eps_v)[0]
    ) / (2.0 * eps_v)
    return u_cl, v_cl, np.linalg.norm(pos_t - p_cl, axis=-1), ju, jv


def composite_polar_sinh_quad(
    ua: float,
    ub: float,
    va: float,
    vb: float,
    u0: float,
    v0: float,
    dist: float,
    ju: np.ndarray,
    jv: np.ndarray,
    n_theta: int = 16,
    n_r_per: int = 10,
    xi_step: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build metric-isotropic composite polar-``sinh`` quadrature on a rectangle.

    Maps ``[ua, ub] x [va, vb]`` around ``(u0, v0)`` into an orthonormal
    tangent plane spanned by ``(ju, jv)`` so near-singular peaks are strictly
    radial even on severely skewed faces, achieving ``< 1e-11`` accuracy down
    to ``dist = 1e-8 h``.

    Parameters:
        ua: Lower ``u`` bound.
        ub: Upper ``u`` bound.
        va: Lower ``v`` bound.
        vb: Upper ``v`` bound.
        u0: Closest-point ``u`` coordinate in ``[ua, ub]``.
        v0: Closest-point ``v`` coordinate in ``[va, vb]``.
        dist: Physical target distance from the surface at ``(u0, v0)``.
        ju: 3D tangent vector ``dx/du`` at ``(u0, v0)``.
        jv: 3D tangent vector ``dx/dv`` at ``(u0, v0)``.
        n_theta: Angular Gauss-Legendre nodes per triangular sector.
        n_r_per: Radial Gauss-Legendre nodes per ``sinh`` sub-panel.
        xi_step: Maximum ``xi`` panel width.

    Returns:
        Tuple ``(uq, vq, wq)`` of 1D parameter nodes and ``du dv`` weights.
    """
    ju_v = np.asarray(ju, dtype=float)
    jv_v = np.asarray(jv, dtype=float)
    a11 = max(float(np.linalg.norm(ju_v)), 1e-12)
    ex = ju_v / a11
    a12 = float(np.dot(jv_v, ex))
    a22 = max(float(np.linalg.norm(jv_v - a12 * ex)), 1e-12)
    inv_det = 1.0 / (a11 * a22)

    corners = tuple(
        np.array(
            [a11 * (u_v - u0) + a12 * (v_v - v0), a22 * (v_v - v0)], dtype=float
        )
        for u_v, v_v in ((ua, va), (ub, va), (ub, vb), (ua, vb))
    )
    d_eff = max(float(dist), 1e-14)
    t_ref, w_ref = gl_panel(n_r_per, 0.0, 1.0)
    n_th_per = max(10, min(14, n_theta)) if n_theta >= 14 else max(8, n_theta)
    t_gl, w_gl = gl_panel(n_th_per, 0.0, 1.0)

    us_all: list[np.ndarray] = []
    vs_all: list[np.ndarray] = []
    ws_all: list[np.ndarray] = []
    for i in range(4):
        p0, p1 = corners[i], corners[(i + 1) % 4]
        edge = p1 - p0
        e_len = float(np.linalg.norm(edge))
        if e_len <= 1e-15:
            continue
        t_hat = edge / e_len
        n_hat = np.array([t_hat[1], -t_hat[0]], dtype=float)
        perp = float(np.dot(p0, n_hat))
        s_lo, s_hi = float(np.dot(p0, t_hat)), float(np.dot(p1, t_hat))
        if perp <= 1e-15 or s_hi <= s_lo + 1e-15:
            continue

        tau_lo, tau_hi = math.asinh(s_lo / perp), math.asinh(s_hi / perp)
        if tau_lo < -1e-12 and tau_hi > 1e-12:
            t_edges = np.concatenate(
                [
                    np.linspace(
                        tau_lo, 0.0, max(1, math.ceil(abs(tau_lo) / 1.5)) + 1
                    )[:-1],
                    np.linspace(
                        0.0, tau_hi, max(1, math.ceil(abs(tau_hi) / 1.5)) + 1
                    ),
                ]
            )
        else:
            t_edges = np.linspace(
                tau_lo, tau_hi, max(1, math.ceil(abs(tau_hi - tau_lo) / 1.5)) + 1
            )

        dt = t_edges[1:, None] - t_edges[:-1, None]
        tau = (t_edges[:-1, None] + dt * t_gl[None, :]).ravel()
        w_tau = (dt * w_gl[None, :]).ravel()
        ch_tau, sh_tau = np.cosh(tau), np.sinh(tau)
        xi_max = np.arcsinh((perp * ch_tau) / d_eff)
        n_seg = max(1, math.ceil(float(np.max(xi_max)) / xi_step))
        edges = np.linspace(0.0, 1.0, n_seg + 1)
        de = edges[1:, None] - edges[:-1, None]
        s_nodes = (edges[:-1, None] + de * t_ref[None, :]).ravel()
        s_wts = (de * w_ref[None, :]).ravel()

        xi = xi_max[:, None] * s_nodes[None, :]
        r = d_eff * np.sinh(xi)
        w_xy = (
            (w_tau / ch_tau)[:, None]
            * (xi_max[:, None] * s_wts[None, :])
            * (d_eff * np.cosh(xi) * r)
        )
        rc = r / ch_tau[:, None]
        rs = r * (sh_tau / ch_tau)[:, None]
        dv_pt = (rc * n_hat[1] + rs * t_hat[1]) / a22
        du_pt = ((rc * n_hat[0] + rs * t_hat[0]) - a12 * dv_pt) / a11
        us_all.append(np.clip(u0 + du_pt, ua, ub).ravel())
        vs_all.append(np.clip(v0 + dv_pt, va, vb).ravel())
        ws_all.append((w_xy * inv_det).ravel())

    if not us_all:
        return (
            np.array([u0], dtype=float),
            np.array([v0], dtype=float),
            np.array([0.0], dtype=float),
        )
    return np.concatenate(us_all), np.concatenate(vs_all), np.concatenate(ws_all)


def _eval_face_quad_block(
    pos_t: np.ndarray,
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int | tuple[int, int],
    pde: str,
    param: float,
    same_quad: bool = False,
    diff_only: bool = False,
    nq_hi: int = 20,
    target_plane_id: int = -2,
    *,
    hardened: bool = False,
    high_accuracy_close: bool = False,
) -> np.ndarray:
    """Assemble ``(nt, order_u*order_v)`` DLP block (standard or hardened)."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_t = len(pos_t)
    order_u, order_v = _quad_orders(order)
    n_s = order_u * order_v

    if face.plane_id >= 0 and target_plane_id == face.plane_id:
        return np.zeros((n_t, n_s), dtype=dtype)
    if face.plane_info is not None:
        p_pl, n_pl = face.plane_info
        d_pl = pos_t - p_pl[None, :]
        hp_pl = np.abs(d_pl @ n_pl)
        ref_pl = np.linalg.norm(d_pl, axis=-1)
        if bool(np.all(hp_pl <= 1e-14 * ref_pl)):
            return np.zeros((n_t, n_s), dtype=dtype)

    u_cl_all = np.empty(0, dtype=float)
    v_cl_all = np.empty(0, dtype=float)
    if face.flat_geom is not None:
        o_s, e1_s, e2_s, n_s_vec = face.flat_geom
        d_fl = pos_t - o_s[None, :]
        hp_all = np.abs(d_fl @ n_s_vec)
        ref_fl = np.linalg.norm(d_fl, axis=-1)
        if bool(np.all(hp_all <= 1e-14 * ref_fl)):
            return np.zeros((n_t, n_s), dtype=dtype)
        u_cl_all, v_cl_all, dist_est = _closest_point_flat_quad(
            pos_t, face.flat_geom, ua, ub, va, vb
        )
        d1, d2 = (ub - ua) * e1_s, (vb - va) * e2_s
        diam = max(
            float(np.linalg.norm(d1 + d2)), float(np.linalg.norm(d1 - d2)), 1e-14
        )
    else:
        ps_chk = _eval_face_quad_nodes(face, ua, ub, va, vb, (order_u, order_v))[0]
        p_min, p_max = np.min(ps_chk, axis=0), np.max(ps_chk, axis=0)
        ctr = 0.5 * (p_min + p_max)
        half_d = float(np.linalg.norm(0.5 * (p_max - p_min)))
        diam = max(2.0 * half_d, 1e-14)
        dist_est = np.maximum(
            np.linalg.norm(pos_t - ctr[None, :], axis=-1) - half_d, 0.0
        )

    def _keval(xt: np.ndarray, xs: np.ndarray, ns: np.ndarray) -> np.ndarray:
        if diff_only:
            return dlp_kernel_3d_diff_from_laplace(xt, xs, ns, pde, param)
        return dlp_kernel_3d_split(xt, xs, ns, 1.0, pde, param, "full")

    us, _ = gl_panel(order_u, ua, ub)
    vs, _ = gl_panel(order_v, va, vb)

    if same_quad:
        if face.plane_id >= 0:
            return np.zeros((n_t, n_s), dtype=dtype)
        k_mat = np.zeros((n_t, n_s), dtype=dtype)
        um, vm = 0.5 * (ua + ub), 0.5 * (va + vb)
        eps = 1e-4 * min(ub - ua, vb - va)
        sx = max(
            float(
                np.linalg.norm(
                    face.eval_fn(np.array([um + eps]), np.array([vm]))[0]
                    - face.eval_fn(np.array([um - eps]), np.array([vm]))[0]
                )
            )
            / (2.0 * eps),
            1e-6,
        )
        sy = max(
            float(
                np.linalg.norm(
                    face.eval_fn(np.array([um]), np.array([vm + eps]))[0]
                    - face.eval_fn(np.array([um]), np.array([vm - eps]))[0]
                )
            )
            / (2.0 * eps),
            1e-6,
        )
        ord_m = max(order_u, order_v)
        for ia, u0 in enumerate(us):
            for ib, v0 in enumerate(vs):
                it = ia * order_v + ib
                uq, vq, wq = sinh_polar_rect_quad(
                    ua,
                    ub,
                    va,
                    vb,
                    float(u0),
                    float(v0),
                    sx,
                    sy,
                    n_tau=max(10, ord_m + 3),
                    n_r=max(14, ord_m + 7),
                    tau_breaks=(-3.0, -1.5, 0.0, 1.5, 3.0),
                )
                pos_q, nrm_q, jac_q = face.eval_fn(uq, vq)
                kv = _keval(pos_t[it, None, :], pos_q, nrm_q) * jac_q * wq
                lu = _bary_matrix_quiet(us, uq)
                lv = _bary_matrix_quiet(vs, vq)
                k_mat[it] = kv @ (lu[:, :, None] * lv[:, None, :]).reshape(
                    len(uq), n_s
                )
        return k_mat

    ps, ns, ws = _eval_face_quad_nodes(face, ua, ub, va, vb, (order_u, order_v))
    k_mat = np.zeros((n_t, n_s), dtype=dtype)

    if diff_only:
        far_th, mid_th, ultra_th = 1.2, 0.25, 0.0
    elif hardened and high_accuracy_close:
        far_th, mid_th, ultra_th = 1.8, 0.65, 0.15
    elif hardened:
        far_th, mid_th, ultra_th = 1.5, 0.55, 0.0
    else:
        far_th, mid_th, ultra_th = 1.5, 0.6, 0.0

    far = dist_est > far_th * diam
    mid = (~far) & (dist_est > mid_th * diam)
    close_idx = np.where((~far) & (~mid))[0]
    u_cl_c = v_cl_c = dist_c = np.empty(0, dtype=float)
    ju_c = jv_c = np.empty((0, 3), dtype=float)

    if len(close_idx) > 0:
        if face.flat_geom is not None:
            _, e1_s, e2_s, _ = face.flat_geom
            u_cl_c, v_cl_c, dist_c = (
                u_cl_all[close_idx],
                v_cl_all[close_idx],
                dist_est[close_idx],
            )
            ju_c = np.broadcast_to(e1_s, (len(close_idx), 3))
            jv_c = np.broadcast_to(e2_s, (len(close_idx), 3))
        else:
            u_cl_c, v_cl_c, dist_c, ju_c, jv_c = _closest_point_general_quad(
                pos_t[close_idx],
                face,
                ua,
                ub,
                va,
                vb,
                n_iter=6 if hardened else 3,
                refine_edges=hardened,
            )
            if hardened:
                re_far = dist_c > far_th * diam
                re_mid = (~re_far) & (dist_c > mid_th * diam)
                far[close_idx[re_far]] = True
                mid[close_idx[re_mid]] = True
                keep = (~re_far) & (~re_mid)
                close_idx = close_idx[keep]
                u_cl_c, v_cl_c, dist_c = u_cl_c[keep], v_cl_c[keep], dist_c[keep]
                ju_c, jv_c = ju_c[keep], jv_c[keep]

    if np.any(far):
        k_mat[far] = (
            _keval(pos_t[far, None, :], ps[None, :, :], ns[None, :, :]) * ws[None, :]
        )

    if np.any(mid):
        nm_u = (
            max(14, order_u + 6)
            if (hardened and high_accuracy_close)
            else max(12, order_u + 4)
        )
        nm_v = (
            max(14, order_v + 6)
            if (hardened and high_accuracy_close)
            else max(12, order_v + 4)
        )
        um, wum = gl_panel(nm_u, ua, ub)
        vm, wvm = gl_panel(nm_v, va, vb)
        lu_m, lv_m = _bary_matrix_quiet(us, um), _bary_matrix_quiet(vs, vm)
        uum, vvm = np.meshgrid(um, vm, indexing="ij")
        pm, nm_a, jm = face.eval_fn(uum, vvm)
        wm = (wum[:, None] * wvm[None, :] * jm).ravel()
        km = (
            _keval(pos_t[mid, None, :], pm.reshape(1, -1, 3), nm_a.reshape(1, -1, 3))
            * wm[None, :]
        ).reshape(-1, nm_u, nm_v)
        k_mat[mid] = np.matmul(lu_m.T, np.matmul(km, lv_m)).reshape(-1, n_s)

    if len(close_idx) > 0:
        su_all = np.maximum(np.linalg.norm(ju_c, axis=-1), 1e-12)
        sv_all = np.maximum(np.linalg.norm(jv_c, axis=-1), 1e-12)

        def _tensor_sinh(
            idx_s: np.ndarray,
            uq: np.ndarray,
            wuq: np.ndarray,
            vq: np.ndarray,
            wvq: np.ndarray,
        ) -> None:
            pt_n = pos_t[idx_s]
            lu = barycentric_lagrange_batch(us, uq)
            lv = barycentric_lagrange_batch(vs, vq)
            shp = (len(pt_n), uq.shape[1], vq.shape[1])
            pos_q, nrm_q, jac_q = face.eval_fn(
                np.broadcast_to(uq[:, :, None], shp),
                np.broadcast_to(vq[:, None, :], shp),
            )
            kv = (
                _keval(pt_n[:, None, None, :], pos_q, nrm_q)
                * jac_q
                * wuq[:, :, None]
                * wvq[:, None, :]
            )
            k_mat[idx_s] = np.matmul(
                np.swapaxes(lu, -1, -2), np.matmul(kv, lv)
            ).reshape(-1, n_s)

        if not hardened:
            tiers: tuple[tuple[np.ndarray, int], ...] = (
                ((np.ones(len(close_idx), dtype=bool), 14),)
                if diff_only
                else ((dist_c > 0.15 * diam, 14), (dist_c <= 0.15 * diam, nq_hi))
            )
            for m_sub, nq in tiers:
                if np.any(m_sub):
                    uq, wuq = sinh_quad_1d_batch(
                        ua, ub, u_cl_c[m_sub], dist_c[m_sub] / su_all[m_sub], nq
                    )
                    vq, wvq = sinh_quad_1d_batch(
                        va, vb, v_cl_c[m_sub], dist_c[m_sub] / sv_all[m_sub], nq
                    )
                    _tensor_sinh(close_idx[m_sub], uq, wuq, vq, wvq)
        else:
            min_side = np.minimum((ub - ua) * su_all, (vb - va) * sv_all)
            cos_skew = np.abs(np.sum(ju_c * jv_c, axis=-1)) / (su_all * sv_all)
            is_ultra = (
                (dist_c <= ultra_th * min_side)
                | ((cos_skew > 0.35) & (dist_c <= 0.25 * min_side))
                if ultra_th > 0.0
                else np.zeros(len(close_idx), dtype=bool)
            )
            is_near = ~is_ultra
            if np.any(is_near):
                xi_st = 4.5 if diff_only else (1.6 if high_accuracy_close else 2.8)
                n_per = 7 if diff_only else (12 if high_accuracy_close else 9)
                uq, wuq = _composite_sinh_1d_batch(
                    ua,
                    ub,
                    u_cl_c[is_near],
                    dist_c[is_near] / su_all[is_near],
                    xi_st,
                    n_per,
                )
                vq, wvq = _composite_sinh_1d_batch(
                    va,
                    vb,
                    v_cl_c[is_near],
                    dist_c[is_near] / sv_all[is_near],
                    xi_st,
                    n_per,
                )
                _tensor_sinh(close_idx[is_near], uq, wuq, vq, wvq)
            if np.any(is_ultra):
                n_th = 22 if high_accuracy_close else 14
                n_rp = 12 if high_accuracy_close else 8
                xi_st = 1.8 if high_accuracy_close else 2.4
                for li in np.where(is_ultra)[0]:
                    gi = int(close_idx[li])
                    uq, vq, wq = composite_polar_sinh_quad(
                        ua,
                        ub,
                        va,
                        vb,
                        float(u_cl_c[li]),
                        float(v_cl_c[li]),
                        dist=float(dist_c[li]),
                        ju=ju_c[li],
                        jv=jv_c[li],
                        n_theta=n_th,
                        n_r_per=n_rp,
                        xi_step=xi_st,
                    )
                    pos_q, nrm_q, jac_q = face.eval_fn(uq, vq)
                    kv = _keval(pos_t[gi, None, :], pos_q, nrm_q) * jac_q * wq
                    lu, lv = _bary_matrix_quiet(us, uq), _bary_matrix_quiet(vs, vq)
                    k_mat[gi] = kv @ (lu[:, :, None] * lv[:, None, :]).reshape(
                        len(uq), n_s
                    )
    return k_mat


def eval_face_quad_block_hardened(
    pos_t: np.ndarray,
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int | tuple[int, int],
    pde: str,
    param: float,
    same_quad: bool = False,
    diff_only: bool = False,
    target_plane_id: int = -2,
    high_accuracy_close: bool = False,
) -> np.ndarray:
    """Assemble ``(nt, order_u*order_v)`` DLP block with close-eval hardening."""
    return _eval_face_quad_block(
        pos_t,
        face,
        ua,
        ub,
        va,
        vb,
        order,
        pde,
        param,
        same_quad=same_quad,
        diff_only=diff_only,
        target_plane_id=target_plane_id,
        hardened=True,
        high_accuracy_close=high_accuracy_close,
    )


def _assemble_quad_group_mat(
    quads_t: Sequence[tuple[Any, float, float, float, float, int | tuple[int, int]]],
    quads_s: Sequence[tuple[Any, float, float, float, float, int | tuple[int, int]]],
    pde: str,
    param: float,
    *,
    faces: Sequence[VertexFace3D] | None = None,
    same_group: bool = False,
    diff_only: bool = False,
    hardened: bool = False,
) -> np.ndarray:
    """Assemble DLP kernel matrix between two quad groups."""

    def _face(ref: Any) -> VertexFace3D:
        return faces[ref] if (faces is not None and isinstance(ref, int)) else ref

    dt = np.complex128 if pde == "helmholtz" else np.float64
    pt_t = np.vstack(
        [
            _eval_face_quad_nodes(_face(f), ua, ub, va, vb, qo)[0]
            for f, ua, ub, va, vb, qo in quads_t
        ]
    )
    t_sizes = [_quad_n_dof(q[5]) for q in quads_t]
    s_sizes = [_quad_n_dof(q[5]) for q in quads_s]
    t_offs = np.cumsum([0, *t_sizes[:-1]]).tolist() if t_sizes else []
    s_offs = np.cumsum([0, *s_sizes[:-1]]).tolist() if s_sizes else []
    mat = np.zeros((sum(t_sizes), sum(s_sizes)), dtype=dt)
    t_planes = [_face(f).plane_id for f, *_ in quads_t]

    for j, (f_ref, ua, ub, va, vb, qo_s) in enumerate(quads_s):
        fs = _face(f_ref)
        col_sl = slice(s_offs[j], s_offs[j] + s_sizes[j])
        if same_group and fs.plane_id < 0:
            row_sl = slice(t_offs[j], t_offs[j] + t_sizes[j])
            mat[row_sl, col_sl] = _eval_face_quad_block(
                pt_t[row_sl],
                fs,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=True,
                diff_only=diff_only,
                hardened=hardened,
            )
        active = [
            i
            for i, tp in enumerate(t_planes)
            if not (same_group and i == j)
            and not (fs.plane_id >= 0 and tp == fs.plane_id)
        ]
        if active:
            idx = np.concatenate(
                [np.arange(t_offs[i], t_offs[i] + t_sizes[i]) for i in active]
            )
            mat[idx, col_sl] = _eval_face_quad_block(
                pt_t[idx],
                fs,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
                diff_only=diff_only,
                hardened=hardened,
            )
    return mat


def _cluster_at_origin(cluster: VertexCluster3D) -> VertexCluster3D:
    """Return ``cluster`` moved so that its vertex is the origin, if possible."""
    if any(f.at_origin is None for f in cluster.faces):
        return cluster
    return VertexCluster3D(
        kind=cluster.kind,
        faces=tuple(f.at_origin() for f in cluster.faces if f.at_origin),
        anchor=np.zeros(3),
        congruence_key=cluster.congruence_key,
        scale_invariant=cluster.scale_invariant,
    )


def _normalize_vertex_face_cuts(
    n_faces: int, cuts: Sequence[Any]
) -> tuple[tuple[tuple[float, ...], tuple[float, ...]], ...]:
    """Normalize uniform ``edge_cuts`` or per-face ``(u_cuts, v_cuts)`` tuples."""
    if cuts and isinstance(cuts[0], (int, float)):
        c_tup = tuple(float(c) for c in cuts)
        return tuple((c_tup, c_tup) for _ in range(n_faces))
    return tuple(
        (tuple(float(x) for x in u), tuple(float(x) for x in v)) for u, v in cuts
    )


def _build_cluster_step_ops(
    kind: str,
    n_faces: int,
    p_shell: int,
    edge_cuts: Sequence[Any],
    p_core: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Build exact ``(P_step, PW_step, n_c, n_s)`` for uniform or per-face cuts."""
    p = p_shell
    pc = p_shell if p_core is None else p_core
    p2_dof, pc2_dof = p * p, pc * pc
    tc, wc = gl_panel(pc, 0.0, 1.0)
    t_lo_c, w_lo_c = gl_panel(pc, 0.0, 0.5)
    t_hi_s, w_hi_s = gl_panel(p, 0.5, 1.0)
    p_lo_c, p_hi_s = _bary_matrix_quiet(tc, t_lo_c), _bary_matrix_quiet(tc, t_hi_s)
    pw_lo_c = (p_lo_c.T * w_lo_c[None, :]) / wc[:, None]
    pw_hi_s = (p_hi_s.T * w_hi_s[None, :]) / wc[:, None]

    if kind == "edge":
        t_v_c, w_v_c = gl_panel(pc, 0.0, 1.0)
        t_v_s, w_v_s = gl_panel(p, 0.0, 1.0)
        p_v_cs = _bary_matrix_quiet(t_v_c, t_v_s)
        pw_v_sc = (p_v_cs.T * w_v_s[None, :]) / w_v_c[:, None]
        eye_pc = np.eye(pc, dtype=float)
        n_c, n_s = n_faces * pc2_dof, n_faces * p2_dof
        p_step = np.zeros((n_c + n_s, n_c), dtype=float)
        pw_step = np.zeros((n_c, n_c + n_s), dtype=float)
        p_u_lo, p_u_hi = np.kron(p_lo_c, eye_pc), np.kron(p_hi_s, p_v_cs)
        pw_u_lo, pw_u_hi = np.kron(pw_lo_c, eye_pc), np.kron(pw_hi_s, pw_v_sc)
        for f in range(n_faces):
            sl_c = slice(f * pc2_dof, (f + 1) * pc2_dof)
            sl_s = slice(n_c + f * p2_dof, n_c + (f + 1) * p2_dof)
            p_step[sl_c, sl_c], p_step[sl_s, sl_c] = p_u_lo, p_u_hi
            pw_step[sl_c, sl_c], pw_step[sl_c, sl_s] = pw_u_lo, pw_u_hi
        return p_step, pw_step, n_c, n_s

    face_cuts = _normalize_vertex_face_cuts(n_faces, edge_cuts)
    n_c = n_faces * pc2_dof
    n_s = sum(((len(uc) - 1) + (len(vc) - 1) + 1) * p2_dof for uc, vc in face_cuts)
    p_step = np.zeros((n_c + n_s, n_c), dtype=float)
    pw_step = np.zeros((n_c, n_c + n_s), dtype=float)
    shell_off = n_c
    for f, (u_cuts, v_cuts) in enumerate(face_cuts):
        sl_c = slice(f * pc2_dof, (f + 1) * pc2_dof)
        p_step[sl_c, sl_c] = np.kron(p_lo_c, p_lo_c)
        pw_step[sl_c, sl_c] = np.kron(pw_lo_c, pw_lo_c)
        for a, b in pairwise(u_cuts):
            te, we = gl_panel(p, 0.5 * a, 0.5 * b)
            pe = _bary_matrix_quiet(tc, te)
            sl_b = slice(shell_off, shell_off + p2_dof)
            p_step[sl_b, sl_c] = np.kron(pe, p_hi_s)
            pw_step[sl_c, sl_b] = np.kron(
                (pe.T * we[None, :]) / wc[:, None], pw_hi_s
            )
            shell_off += p2_dof
        for a, b in pairwise(v_cuts):
            te, we = gl_panel(p, 0.5 * a, 0.5 * b)
            pe = _bary_matrix_quiet(tc, te)
            sl_b = slice(shell_off, shell_off + p2_dof)
            p_step[sl_b, sl_c] = np.kron(p_hi_s, pe)
            pw_step[sl_c, sl_b] = np.kron(
                pw_hi_s, (pe.T * we[None, :]) / wc[:, None]
            )
            shell_off += p2_dof
        sl_b = slice(shell_off, shell_off + p2_dof)
        p_step[sl_b, sl_c] = np.kron(p_hi_s, p_hi_s)
        pw_step[sl_c, sl_b] = np.kron(pw_hi_s, pw_hi_s)
        shell_off += p2_dof
    return p_step, pw_step, n_c, n_s


def _cluster_shell_quads(
    kind: str,
    n_faces: int,
    r_in: float,
    r_out: float,
    shell_type: str,
    edge_cuts: Sequence[Any],
    p_shell: int,
    p_core: int | None = None,
    face_r_scales: Sequence[float] | None = None,
) -> list[tuple[int, float, float, float, float, int]]:
    """Enumerate ``(face_idx, ua, ub, va, vb, order)`` quads in a cluster shell."""
    pc = p_shell if p_core is None else p_core
    if kind == "smooth":
        return [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in range(n_faces)]
    if kind == "edge":
        return [
            (
                f,
                0.0
                if shell_type == "core"
                else r_in
                * (1.0 if face_r_scales is None else float(face_r_scales[f])),
                r_out * (1.0 if face_r_scales is None else float(face_r_scales[f])),
                0.0,
                1.0,
                pc if shell_type == "core" else p_shell,
            )
            for f in range(n_faces)
        ]
    face_cuts = _normalize_vertex_face_cuts(n_faces, edge_cuts)
    quads: list[tuple[int, float, float, float, float, int]] = []
    for f, (u_cuts, v_cuts) in enumerate(face_cuts):
        if shell_type == "core":
            quads.append((f, 0.0, r_out, 0.0, r_out, pc))
        else:
            quads.extend(
                (f, r_in * a, r_in * b, r_in, r_out, p_shell)
                for a, b in pairwise(u_cuts)
            )
            quads.extend(
                (f, r_in, r_out, r_in * a, r_in * b, p_shell)
                for a, b in pairwise(v_cuts)
            )
            quads.append((f, r_in, r_out, r_in, r_out, p_shell))
    return quads


def _edge_cluster_dihedral_and_ratio(
    cluster: VertexCluster3D,
) -> tuple[float, float]:
    """Compute interior dihedral angle and arm ratio of an edge cluster."""
    u_pr, v_pr = (
        np.array([0.0, 1e-6], dtype=float),
        np.array([0.5, 0.5], dtype=float),
    )
    p0, n0, _ = cluster.faces[0].eval_fn(u_pr, v_pr)
    p1, _, _ = cluster.faces[1].eval_fn(u_pr, v_pr)
    t0, t1 = p0[1] - p0[0], p1[1] - p1[0]
    l0, l1 = float(np.linalg.norm(t0)), float(np.linalg.norm(t1))
    u0, u1 = t0 / max(l0, 1e-300), t1 / max(l1, 1e-300)
    angle = math.acos(float(np.clip(np.dot(u0, u1), -1.0, 1.0)))
    if float(np.dot(u1, n0[0])) > 0.0:
        angle = 2.0 * math.pi - angle
    return angle, l1 / max(l0, 1e-300)
