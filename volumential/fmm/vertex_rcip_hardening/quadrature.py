# SPDX-License-Identifier: MIT
"""Metric-isotropic closest-point projection and composite polar-sinh close eval."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.recursive_3d_rcip import (
    VertexFace3D,
    barycentric_lagrange_batch,
    barycentric_lagrange_matrix,
    dlp_kernel_3d_diff_from_laplace,
    dlp_kernel_3d_split,
    sinh_polar_rect_quad,
)


@lru_cache(maxsize=128)
def _leggauss_cached(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached Gauss-Legendre rule on ``[-1, 1]``."""
    t, w = leggauss(order)
    t.setflags(write=False)
    w.setflags(write=False)
    return t, w


def _gl_panel(order: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Fast cached Gauss-Legendre rule mapped to ``[a, b]``."""
    t, w = _leggauss_cached(order)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return half * t + mid, half * w


def _composite_sinh_1d_batch(
    a: float,
    b: float,
    x0_arr: np.ndarray,
    delta_arr: np.ndarray,
    xi_step: float = 2.6,
    n_per: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized composite split 1D ``sinh``-clustered Gauss-Legendre rule.

    Subdivides ``[xi_a, 0]`` and ``[0, xi_b]`` into uniform panels of width at
    most ``xi_step`` so high-aspect-ratio edge strips and close targets reach
    ``< 1e-11`` accuracy in a single vectorized BLAS pass.
    """
    delta = np.maximum(delta_arr, 1e-14)
    xi_a = np.arcsinh((a - x0_arr) / delta)
    xi_b = np.arcsinh((b - x0_arr) / delta)
    max_left = float(np.max(np.maximum(-xi_a, 0.0)))
    max_right = float(np.max(np.maximum(xi_b, 0.0)))
    t_ref, w_ref = _gl_panel(n_per, 0.0, 1.0)

    parts_xi: list[np.ndarray] = []
    parts_w: list[np.ndarray] = []
    if max_left > 1e-12:
        n_l = max(1, min(8, math.ceil(max_left / xi_step)))
        edges_l = np.linspace(0.0, 1.0, n_l + 1)
        s_l = (
            edges_l[:-1, None]
            + (edges_l[1:, None] - edges_l[:-1, None]) * t_ref[None, :]
        ).ravel()
        ws_l = ((edges_l[1:, None] - edges_l[:-1, None]) * w_ref[None, :]).ravel()
        # Map s_l in [0, 1] -> [xi_a, min(0, xi_b)] when xi_a < 0
        hi_l = np.minimum(xi_b, 0.0)
        lo_l = np.minimum(xi_a, hi_l)
        span_l = hi_l - lo_l
        parts_xi.append(lo_l[:, None] + span_l[:, None] * s_l[None, :])
        parts_w.append(span_l[:, None] * ws_l[None, :])

    if max_right > 1e-12:
        n_r = max(1, min(8, math.ceil(max_right / xi_step)))
        edges_r = np.linspace(0.0, 1.0, n_r + 1)
        s_r = (
            edges_r[:-1, None]
            + (edges_r[1:, None] - edges_r[:-1, None]) * t_ref[None, :]
        ).ravel()
        ws_r = ((edges_r[1:, None] - edges_r[:-1, None]) * w_ref[None, :]).ravel()
        lo_r = np.maximum(xi_a, 0.0)
        hi_r = np.maximum(xi_b, lo_r)
        span_r = hi_r - lo_r
        parts_xi.append(lo_r[:, None] + span_r[:, None] * s_r[None, :])
        parts_w.append(span_r[:, None] * ws_r[None, :])

    if not parts_xi:
        xi = np.zeros((len(x0_arr), 1), dtype=float)
        w_xi = np.zeros((len(x0_arr), 1), dtype=float)
    else:
        xi = np.concatenate(parts_xi, axis=1)
        w_xi = np.concatenate(parts_w, axis=1)
    nodes = x0_arr[:, None] + delta[:, None] * np.sinh(xi)
    weights = delta[:, None] * np.cosh(xi) * w_xi
    return nodes, weights


def _closest_point_flat_quad(
    pos_t: np.ndarray,
    flat_geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ua: float,
    ub: float,
    va: float,
    vb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact closest parametric point on a flat parallelogram.

    Solves the exact 2x2 Gram system (supporting arbitrary skew angles) and
    checks all four boundary segments when the unconstrained projection lies
    outside ``[ua, ub] x [va, vb]``.
    """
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
        # Evaluate exact 1D closest point on each of the 4 boundary segments
        best_d2 = np.full(len(out_idx), np.inf, dtype=float)
        best_u = np.empty(len(out_idx), dtype=float)
        best_v = np.empty(len(out_idx), dtype=float)

        # Segments with fixed v = va or v = vb (varying u in [ua, ub])
        for v_fix in (va, vb):
            r_seg = r_out - v_fix * e2_s[None, :]
            u_cand = np.clip((r_seg @ e1_s) / g11, ua, ub)
            diff = r_seg - u_cand[:, None] * e1_s[None, :]
            d2 = np.sum(diff * diff, axis=-1)
            better = d2 < best_d2
            best_d2 = np.where(better, d2, best_d2)
            best_u = np.where(better, u_cand, best_u)
            best_v = np.where(better, v_fix, best_v)

        # Segments with fixed u = ua or u = ub (varying v in [va, vb])
        for u_fix in (ua, ub):
            r_seg = r_out - u_fix * e1_s[None, :]
            v_cand = np.clip((r_seg @ e2_s) / g22, va, vb)
            diff = r_seg - v_cand[:, None] * e2_s[None, :]
            d2 = np.sum(diff * diff, axis=-1)
            better = d2 < best_d2
            best_d2 = np.where(better, d2, best_d2)
            best_u = np.where(better, u_fix, best_u)
            best_v = np.where(better, v_cand, best_v)

        u_cl[out_idx] = best_u
        v_cl[out_idx] = best_v

    p_cl = (
        o_s[None, :] + u_cl[:, None] * e1_s[None, :] + v_cl[:, None] * e2_s[None, :]
    )
    dist = np.linalg.norm(pos_t - p_cl, axis=-1)
    return u_cl, v_cl, dist


def _closest_point_general_quad(
    pos_t: np.ndarray,
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact closest point and tangent vectors on a general parametric quad.

    Uses a 5x5 coarse seed followed by 6 projected Gauss-Newton iterations and
    1D boundary edge refinement for boundary-clamped points.
    """
    ug = np.linspace(ua, ub, 5)
    vg = np.linspace(va, vb, 5)
    uug, vvg = np.meshgrid(ug, vg, indexing="ij")
    pg, _, _ = face.eval_fn(uug, vvg)
    pg_flat = pg.reshape(-1, 3)
    d_grid = np.linalg.norm(pos_t[:, None, :] - pg_flat[None, :, :], axis=-1)
    idx_min = np.argmin(d_grid, axis=1)
    u_cl = uug.ravel()[idx_min].copy()
    v_cl = vvg.ravel()[idx_min].copy()

    eps_u = 1e-6 * max(ub - ua, 1e-8)
    eps_v = 1e-6 * max(vb - va, 1e-8)
    for _ in range(6):
        p0, _, _ = face.eval_fn(u_cl, v_cl)
        pu1, _, _ = face.eval_fn(u_cl + eps_u, v_cl)
        pu0, _, _ = face.eval_fn(u_cl - eps_u, v_cl)
        pv1, _, _ = face.eval_fn(u_cl, v_cl + eps_v)
        pv0, _, _ = face.eval_fn(u_cl, v_cl - eps_v)
        ju = (pu1 - pu0) / (2.0 * eps_u)
        jv = (pv1 - pv0) / (2.0 * eps_v)
        res_v = pos_t - p0
        g11 = np.sum(ju * ju, axis=-1) + 1e-18
        g12 = np.sum(ju * jv, axis=-1)
        g22 = np.sum(jv * jv, axis=-1) + 1e-18
        b1 = np.sum(ju * res_v, axis=-1)
        b2 = np.sum(jv * res_v, axis=-1)
        det = np.maximum(g11 * g22 - g12 * g12, 1e-28)
        du_step = (g22 * b1 - g12 * b2) / det
        dv_step = (-g12 * b1 + g11 * b2) / det
        u_new = np.clip(u_cl + du_step, ua, ub)
        v_new = np.clip(v_cl + dv_step, va, vb)
        p_new, _, _ = face.eval_fn(u_new, v_new)
        # Accept step if it reduces distance; otherwise damp
        d0_sq = np.sum((pos_t - p0) ** 2, axis=-1)
        dn_sq = np.sum((pos_t - p_new) ** 2, axis=-1)
        improved = dn_sq <= d0_sq + 1e-30
        u_cl = np.where(improved, u_new, np.clip(u_cl + 0.5 * du_step, ua, ub))
        v_cl = np.where(improved, v_new, np.clip(v_cl + 0.5 * dv_step, va, vb))

    # Refine 1D along active boundary edges so edge-projected targets are exact
    on_u_edge = (u_cl <= ua + 1e-13) | (u_cl >= ub - 1e-13)
    if np.any(on_u_edge):
        idx = np.where(on_u_edge)[0]
        for _ in range(4):
            p0, _, _ = face.eval_fn(u_cl[idx], v_cl[idx])
            pv1, _, _ = face.eval_fn(u_cl[idx], v_cl[idx] + eps_v)
            pv0, _, _ = face.eval_fn(u_cl[idx], v_cl[idx] - eps_v)
            jv_e = (pv1 - pv0) / (2.0 * eps_v)
            denom = np.sum(jv_e * jv_e, axis=-1) + 1e-18
            step = np.sum(jv_e * (pos_t[idx] - p0), axis=-1) / denom
            v_cl[idx] = np.clip(v_cl[idx] + step, va, vb)

    on_v_edge = (v_cl <= va + 1e-13) | (v_cl >= vb - 1e-13)
    if np.any(on_v_edge):
        idx = np.where(on_v_edge)[0]
        for _ in range(4):
            p0, _, _ = face.eval_fn(u_cl[idx], v_cl[idx])
            pu1, _, _ = face.eval_fn(u_cl[idx] + eps_u, v_cl[idx])
            pu0, _, _ = face.eval_fn(u_cl[idx] - eps_u, v_cl[idx])
            ju_e = (pu1 - pu0) / (2.0 * eps_u)
            denom = np.sum(ju_e * ju_e, axis=-1) + 1e-18
            step = np.sum(ju_e * (pos_t[idx] - p0), axis=-1) / denom
            u_cl[idx] = np.clip(u_cl[idx] + step, ua, ub)

    p_cl, _, _ = face.eval_fn(u_cl, v_cl)
    dist = np.linalg.norm(pos_t - p_cl, axis=-1)
    pu1, _, _ = face.eval_fn(u_cl + eps_u, v_cl)
    pu0, _, _ = face.eval_fn(u_cl - eps_u, v_cl)
    pv1, _, _ = face.eval_fn(u_cl, v_cl + eps_v)
    pv0, _, _ = face.eval_fn(u_cl, v_cl - eps_v)
    ju = (pu1 - pu0) / (2.0 * eps_u)
    jv = (pv1 - pv0) / (2.0 * eps_v)
    return u_cl, v_cl, dist, ju, jv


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

    Maps the parameter rectangle ``[ua, ub] x [va, vb]`` around ``(u0, v0)``
    into an orthonormal physical tangent plane spanned by ``(ju, jv)`` so the
    near-singular kernel peak ``1 / (r^2 + dist^2)^(3/2)`` is strictly radial
    even on severely skewed faces.  Each of the up to four triangular sectors
    connecting ``(u0, v0)`` to the parallelogram sides is integrated with
    Gauss-Legendre in angle and composite ``sinh``-clustered Gauss-Legendre in
    radius, achieving ``< 1e-11`` accuracy down to ``dist = 1e-8 h``.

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
        xi_step: Maximum ``xi`` panel width (controls Bernstein ellipse rate).

    Returns:
        Tuple ``(uq, vq, wq)`` of 1D arrays giving parameter nodes and
        ``du dv`` integration weights on ``[ua, ub] x [va, vb]``.
    """
    ju_v = np.asarray(ju, dtype=float)
    jv_v = np.asarray(jv, dtype=float)
    su = max(float(np.linalg.norm(ju_v)), 1e-12)
    ex = ju_v / su
    jv_perp = jv_v - float(np.dot(jv_v, ex)) * ex
    sv_perp = max(float(np.linalg.norm(jv_perp)), 1e-12)

    # Linear map A: [du, dv] -> [X, Y] in orthonormal tangent plane
    # X = a11*du + a12*dv, Y = a22*dv  (upper triangular with a11=su, a22=sv_perp)
    a11 = su
    a12 = float(np.dot(jv_v, ex))
    a22 = sv_perp
    inv_det = 1.0 / (a11 * a22)

    def _to_xy(u_val: float, v_val: float) -> np.ndarray:
        du = u_val - u0
        dv = v_val - v0
        return np.array([a11 * du + a12 * dv, a22 * dv], dtype=float)

    # Counter-clockwise corners of the rectangle in tangent (X, Y) plane
    corners = (
        _to_xy(ua, va),
        _to_xy(ub, va),
        _to_xy(ub, vb),
        _to_xy(ua, vb),
    )
    d_eff = max(float(dist), 1e-14)
    t_ref, w_ref = _gl_panel(n_r_per, 0.0, 1.0)

    us_all: list[np.ndarray] = []
    vs_all: list[np.ndarray] = []
    ws_all: list[np.ndarray] = []

    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        edge = p1 - p0
        e_len = float(np.linalg.norm(edge))
        if e_len <= 1e-15:
            continue
        t_hat = edge / e_len
        # Outward unit normal in 2D CCW polygon: (t_hat_y, -t_hat_x)
        n_hat = np.array([t_hat[1], -t_hat[0]], dtype=float)
        perp = float(np.dot(p0, n_hat))
        if perp <= 1e-15:
            continue
        s_lo = float(np.dot(p0, t_hat))
        s_hi = float(np.dot(p1, t_hat))
        if s_hi <= s_lo + 1e-15:
            continue

        tau_lo = math.asinh(s_lo / perp)
        tau_hi = math.asinh(s_hi / perp)
        # Split tau at 0 if 0 lies strictly inside (tau_lo, tau_hi), and
        # subdivide any wide tau interval so skewed sectors integrate to 1e-15.
        tau_step = 1.5
        if tau_lo < -1e-12 and tau_hi > 1e-12:
            n_t1 = max(1, math.ceil(abs(tau_lo) / tau_step))
            n_t2 = max(1, math.ceil(abs(tau_hi) / tau_step))
            t_edges = np.concatenate(
                [
                    np.linspace(tau_lo, 0.0, n_t1 + 1)[:-1],
                    np.linspace(0.0, tau_hi, n_t2 + 1),
                ]
            )
        else:
            n_t = max(1, math.ceil(abs(tau_hi - tau_lo) / tau_step))
            t_edges = np.linspace(tau_lo, tau_hi, n_t + 1)

        n_th_per = max(10, min(14, n_theta)) if n_theta >= 14 else max(8, n_theta)
        t_gl, w_gl = _gl_panel(n_th_per, 0.0, 1.0)
        tau = (
            t_edges[:-1, None]
            + (t_edges[1:, None] - t_edges[:-1, None]) * t_gl[None, :]
        ).ravel()
        w_tau = ((t_edges[1:, None] - t_edges[:-1, None]) * w_gl[None, :]).ravel()
        # tan(al) = sinh(tau) => cos(al) = 1/cosh(tau), sin(al) = tanh(tau),
        # d(al) = d(tau)/cosh(tau), r_max(tau) = perp * cosh(tau)
        ch_tau = np.cosh(tau)
        sh_tau = np.sinh(tau)
        wal = w_tau / ch_tau
        r_max = perp * ch_tau
        xi_max = np.arcsinh(r_max / d_eff)
        n_seg = max(1, math.ceil(float(np.max(xi_max)) / xi_step))
        edges = np.linspace(0.0, 1.0, n_seg + 1)
        s_nodes = (
            edges[:-1, None] + (edges[1:, None] - edges[:-1, None]) * t_ref[None, :]
        ).ravel()
        s_wts = ((edges[1:, None] - edges[:-1, None]) * w_ref[None, :]).ravel()

        xi = xi_max[:, None] * s_nodes[None, :]
        w_xi = xi_max[:, None] * s_wts[None, :]
        r = d_eff * np.sinh(xi)
        jac_r = d_eff * np.cosh(xi) * r
        w_xy = wal[:, None] * w_xi * jac_r

        # Tangent plane coordinates: r * cos(al) * n_hat + r * sin(al) * t_hat
        rc = r / ch_tau[:, None]
        rs = r * (sh_tau / ch_tau)[:, None]
        x_pt = rc * n_hat[0] + rs * t_hat[0]
        y_pt = rc * n_hat[1] + rs * t_hat[1]

        # Invert upper-triangular A: dv = Y / a22, du = (X - a12 * dv) / a11
        dv_pt = y_pt / a22
        du_pt = (x_pt - a12 * dv_pt) / a11
        us_all.append(np.clip(u0 + du_pt, ua, ub).ravel())
        vs_all.append(np.clip(v0 + dv_pt, va, vb).ravel())
        ws_all.append((w_xy * inv_det).ravel())

    if not us_all:
        # Degenerate zero-area quad fallback
        return (
            np.array([u0], dtype=float),
            np.array([v0], dtype=float),
            np.array([0.0], dtype=float),
        )
    return np.concatenate(us_all), np.concatenate(vs_all), np.concatenate(ws_all)


def _quad_orders(order: int | tuple[int, int]) -> tuple[int, int]:
    """Unpack isotropic ``int`` or anisotropic ``(order_u, order_v)`` quad order."""
    if isinstance(order, tuple):
        return int(order[0]), int(order[1])
    o = int(order)
    return o, o


def _quad_n_dof(order: int | tuple[int, int]) -> int:
    """Return total tensor-product DOF count ``order_u * order_v`` for a quad."""
    ou, ov = _quad_orders(order)
    return ou * ov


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
    """Assemble ``(nt, order_u*order_v)`` DLP block with close-eval hardening.

    Correctly handles non-orthogonal skewed parallelograms, bilinear quads,
    curved patches, anisotropic ``(order_u, order_v)`` edge-strip quads, and
    ultra-close targets down to :math:`10^{-6} h` via
    :func:`composite_polar_sinh_quad`.

    Parameters:
        pos_t: Target coordinates of shape ``(nt, 3)``.
        face: Source :class:`~volumential.fmm.recursive_3d_rcip.VertexFace3D`.
        ua: Lower ``u`` bound on ``face``.
        ub: Upper ``u`` bound on ``face``.
        va: Lower ``v`` bound on ``face``.
        vb: Upper ``v`` bound on ``face``.
        order: Gauss-Legendre order per axis on the source quad, either an
            isotropic integer ``p`` or an anisotropic tuple
            ``(order_u, order_v)``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: PDE screening parameter or wavenumber.
        same_quad: ``True`` if targets coincide with the source quad's own nodes.
        diff_only: ``True`` to evaluate only the bounded perturbation
            ``d(G_k - G_0)/dn_y``.
        target_plane_id: Plane group ID of targets for coplanar zero-skip.
        high_accuracy_close: Enable full composite polar-``sinh`` quadrature for
            targets within ``0.15 * min_side`` (and skewed close targets) for
            target evaluation down to ``1e-6 h``.

    Returns:
        2D DLP kernel matrix of shape ``(len(pos_t), order_u * order_v)``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_t = len(pos_t)
    order_u, order_v = _quad_orders(order)
    n_s = order_u * order_v

    if face.plane_id >= 0 and target_plane_id == face.plane_id:
        return np.zeros((n_t, n_s), dtype=dtype)

    if face.plane_info is not None:
        p_pl, n_pl = face.plane_info
        if float(np.max(np.abs((pos_t - p_pl[None, :]) @ n_pl))) < 1e-14:
            return np.zeros((n_t, n_s), dtype=dtype)

    if face.flat_geom is not None:
        o_s, e1_s, e2_s, n_s_vec = face.flat_geom
        hp_all = np.abs((pos_t - o_s[None, :]) @ n_s_vec)
        if float(np.max(hp_all)) < 1e-14:
            return np.zeros((n_t, n_s), dtype=dtype)
        u_cl_all, v_cl_all, dist_est = _closest_point_flat_quad(
            pos_t, face.flat_geom, ua, ub, va, vb
        )
        d1 = (ub - ua) * e1_s
        d2 = (vb - va) * e2_s
        diam = max(
            float(np.linalg.norm(d1 + d2)),
            float(np.linalg.norm(d1 - d2)),
            1e-14,
        )
    else:
        u_chk, _ = _gl_panel(order_u, ua, ub)
        v_chk, _ = _gl_panel(order_v, va, vb)
        uu_c, vv_c = np.meshgrid(u_chk, v_chk, indexing="ij")
        ps_chk, _, _ = face.eval_fn(uu_c, vv_c)
        ps_flat = ps_chk.reshape(-1, 3)
        p_min = np.min(ps_flat, axis=0)
        p_max = np.max(ps_flat, axis=0)
        ctr = 0.5 * (p_min + p_max)
        half_d = float(np.linalg.norm(0.5 * (p_max - p_min)))
        diam = max(2.0 * half_d, 1e-14)
        dist_est = np.maximum(
            np.linalg.norm(pos_t - ctr[None, :], axis=-1) - half_d, 0.0
        )
        u_cl_all = np.empty(0, dtype=float)
        v_cl_all = np.empty(0, dtype=float)

    def _keval(xt: np.ndarray, xs: np.ndarray, ns: np.ndarray) -> np.ndarray:
        if diff_only:
            return dlp_kernel_3d_diff_from_laplace(xt, xs, ns, pde, param)
        return dlp_kernel_3d_split(xt, xs, ns, 1.0, pde, param, "full")

    us, wus = _gl_panel(order_u, ua, ub)
    vs, wvs = _gl_panel(order_v, va, vb)

    def _bary_safe(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return barycentric_lagrange_matrix(src, dst)

    def _bary_batch_safe(src: np.ndarray, dst_2d: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return barycentric_lagrange_batch(src, dst_2d)

    if same_quad:
        if face.plane_id >= 0:
            return np.zeros((n_t, n_s), dtype=dtype)
        k_mat = np.zeros((n_t, n_s), dtype=dtype)
        du = ub - ua
        dv = vb - va
        um = 0.5 * (ua + ub)
        vm = 0.5 * (va + vb)
        eps = 1e-4 * min(du, dv)
        p_u1, _, _ = face.eval_fn(np.array([um + eps]), np.array([vm]))
        p_u0, _, _ = face.eval_fn(np.array([um - eps]), np.array([vm]))
        p_v1, _, _ = face.eval_fn(np.array([um]), np.array([vm + eps]))
        p_v0, _, _ = face.eval_fn(np.array([um]), np.array([vm - eps]))
        sx = max(float(np.linalg.norm(p_u1 - p_u0)) / (2.0 * eps), 1e-6)
        sy = max(float(np.linalg.norm(p_v1 - p_v0)) / (2.0 * eps), 1e-6)
        ord_max = max(order_u, order_v)
        n_tau_seg = max(10, ord_max + 3)
        n_r_seg = max(14, ord_max + 7)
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
                    n_tau=n_tau_seg,
                    n_r=n_r_seg,
                    tau_breaks=(-3.0, -1.5, 0.0, 1.5, 3.0),
                )
                pos_q, nrm_q, jac_q = face.eval_fn(uq, vq)
                kv = _keval(pos_t[it, None, :], pos_q, nrm_q) * jac_q * wq
                l_u = _bary_safe(us, uq)
                l_v = _bary_safe(vs, vq)
                basis = (l_u[:, :, None] * l_v[:, None, :]).reshape(len(uq), n_s)
                k_mat[it] = kv @ basis
        return k_mat

    uu, vv = np.meshgrid(us, vs, indexing="ij")
    ps_grid, ns_grid, jac_grid = face.eval_fn(uu, vv)
    ps = ps_grid.reshape(-1, 3)
    ns = ns_grid.reshape(-1, 3)
    ws = (wus[:, None] * wvs[None, :] * jac_grid).ravel()
    k_mat = np.zeros((n_t, n_s), dtype=dtype)

    if diff_only:
        far_thresh = 1.2
        mid_thresh = 0.25
        ultra_thresh = 0.0
    elif high_accuracy_close:
        far_thresh = 1.8
        mid_thresh = 0.65
        ultra_thresh = 0.15
    else:
        far_thresh = 1.5
        mid_thresh = 0.55
        ultra_thresh = 0.0

    far = dist_est > far_thresh * diam
    mid = (~far) & (dist_est > mid_thresh * diam)
    close_cand = (~far) & (~mid)

    # For general (non-parallelogram) quads, compute exact closest point on
    # close_cand once so bounding-sphere false positives stay on fast GL/sinh.
    u_cl_c = np.empty(0, dtype=float)
    v_cl_c = np.empty(0, dtype=float)
    dist_c = np.empty(0, dtype=float)
    ju_c = np.empty((0, 3), dtype=float)
    jv_c = np.empty((0, 3), dtype=float)
    close_idx = np.where(close_cand)[0]
    if len(close_idx) > 0:
        if face.flat_geom is not None:
            _, e1_s, e2_s, _ = face.flat_geom
            u_cl_c = u_cl_all[close_idx]
            v_cl_c = v_cl_all[close_idx]
            dist_c = dist_est[close_idx]
            ju_c = np.broadcast_to(e1_s, (len(close_idx), 3))
            jv_c = np.broadcast_to(e2_s, (len(close_idx), 3))
        else:
            u_cl_c, v_cl_c, dist_c, ju_c, jv_c = _closest_point_general_quad(
                pos_t[close_idx], face, ua, ub, va, vb
            )
            re_far = dist_c > far_thresh * diam
            re_mid = (~re_far) & (dist_c > mid_thresh * diam)
            if np.any(re_far):
                far[close_idx[re_far]] = True
            if np.any(re_mid):
                mid[close_idx[re_mid]] = True
            keep = (~re_far) & (~re_mid)
            close_idx = close_idx[keep]
            u_cl_c = u_cl_c[keep]
            v_cl_c = v_cl_c[keep]
            dist_c = dist_c[keep]
            ju_c = ju_c[keep]
            jv_c = jv_c[keep]

    if np.any(far):
        k_mat[far] = (
            _keval(pos_t[far, None, :], ps[None, :, :], ns[None, :, :]) * ws[None, :]
        )

    if np.any(mid):
        nm_u = max(14, order_u + 6) if high_accuracy_close else max(12, order_u + 4)
        nm_v = max(14, order_v + 6) if high_accuracy_close else max(12, order_v + 4)
        um, wum = _gl_panel(nm_u, ua, ub)
        vm, wvm = _gl_panel(nm_v, va, vb)
        lu_m = _bary_safe(us, um)
        lv_m = _bary_safe(vs, vm)
        uum, vvm = np.meshgrid(um, vm, indexing="ij")
        pm, nm_v_arr, jm = face.eval_fn(uum, vvm)
        wm = (wum[:, None] * wvm[None, :] * jm).ravel()
        km = (
            _keval(
                pos_t[mid, None, :],
                pm.reshape(1, -1, 3),
                nm_v_arr.reshape(1, -1, 3),
            )
            * wm[None, :]
        ).reshape(-1, nm_u, nm_v)
        k_mat[mid] = np.matmul(lu_m.T, np.matmul(km, lv_m)).reshape(-1, n_s)

    if len(close_idx) > 0:
        scale_u_all = np.maximum(np.linalg.norm(ju_c, axis=-1), 1e-12)
        scale_v_all = np.maximum(np.linalg.norm(jv_c, axis=-1), 1e-12)
        min_side = np.minimum((ub - ua) * scale_u_all, (vb - va) * scale_v_all)
        cos_skew = np.abs(np.sum(ju_c * jv_c, axis=-1)) / (
            scale_u_all * scale_v_all
        )
        is_ultra = (
            (dist_c <= ultra_thresh * min_side)
            | ((cos_skew > 0.35) & (dist_c <= 0.25 * min_side))
            if ultra_thresh > 0.0
            else np.zeros(len(close_idx), dtype=bool)
        )
        is_near = ~is_ultra

        if np.any(is_near):
            near_idx = close_idx[is_near]
            pt_n = pos_t[near_idx]
            scale_u = scale_u_all[is_near]
            scale_v = scale_v_all[is_near]
            xi_step = 4.5 if diff_only else (1.6 if high_accuracy_close else 2.8)
            n_per = 7 if diff_only else (12 if high_accuracy_close else 9)
            uq, wuq = _composite_sinh_1d_batch(
                ua, ub, u_cl_c[is_near], dist_c[is_near] / scale_u, xi_step, n_per
            )
            vq, wvq = _composite_sinh_1d_batch(
                va, vb, v_cl_c[is_near], dist_c[is_near] / scale_v, xi_step, n_per
            )
            l_u = _bary_batch_safe(us, uq)
            l_v = _bary_batch_safe(vs, vq)
            n_qu = uq.shape[1]
            n_qv = vq.shape[1]
            uu_3d = np.broadcast_to(uq[:, :, None], (len(pt_n), n_qu, n_qv))
            vv_3d = np.broadcast_to(vq[:, None, :], (len(pt_n), n_qu, n_qv))
            pos_q, nrm_q, jac_q = face.eval_fn(uu_3d, vv_3d)
            kv = (
                _keval(pt_n[:, None, None, :], pos_q, nrm_q)
                * jac_q
                * wuq[:, :, None]
                * wvq[:, None, :]
            )
            res = np.matmul(np.swapaxes(l_u, -1, -2), np.matmul(kv, l_v))
            k_mat[near_idx] = res.reshape(-1, n_s)

        if np.any(is_ultra):
            u_loc = np.where(is_ultra)[0]
            n_th = 22 if high_accuracy_close else 14
            n_rp = 12 if high_accuracy_close else 8
            xi_st = 1.8 if high_accuracy_close else 2.4
            for li in u_loc:
                glob_i = int(close_idx[li])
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
                kv = _keval(pos_t[glob_i, None, :], pos_q, nrm_q) * jac_q * wq
                l_u = _bary_safe(us, uq)
                l_v = _bary_safe(vs, vq)
                basis = (l_u[:, :, None] * l_v[:, None, :]).reshape(len(uq), n_s)
                k_mat[glob_i] = kv @ basis

    return k_mat


def _eval_face_quad_nodes_fast(
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int | tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Gauss-Legendre positions, normals, and weights on a face quad."""
    order_u, order_v = _quad_orders(order)
    u, wu = _gl_panel(order_u, ua, ub)
    v, wv = _gl_panel(order_v, va, vb)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pos, nrm, jac = face.eval_fn(uu, vv)
    wts = (wu[:, None] * wv[None, :] * jac).ravel()
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), wts


def _bary_matrix_quiet(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Call ``barycentric_lagrange_matrix`` without benign zero-div warnings."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return barycentric_lagrange_matrix(src, dst)
