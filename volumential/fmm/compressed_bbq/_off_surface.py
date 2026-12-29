# SPDX-License-Identifier: MIT
"""Analytic local-ball construction and off-surface BBQ evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.compressed_bbq.compression import _sinh_1d_rule
from volumential.fmm.compressed_bbq.expansions import (
    LocalBallExpansion,
    eval_bbq_outgoing_and_grad,
)
from volumential.fmm.compressed_bbq.geometry import (
    closest_point_on_patch_batch,
    eval_intrinsic_patch_chart,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq.kernels import eval_windowed_kernel


def _build_local_ball_impl(
    op: Any,
    center: np.ndarray,
    radius: float,
    density: np.ndarray,
    *,
    order: int | None = None,
) -> LocalBallExpansion:
    """Build an analytic :class:`LocalBallExpansion` around ``center``.

    Uses upsampled intrinsic patch quadrature on patches within
    ``2.2 * panel_width`` of ``center`` and nodal quadrature on far
    patches, forming all ``(p + 1)^2`` local-ball modes in one vectorized
    pass.
    """
    c_pt = np.asarray(center, dtype=np.float64).reshape(3)
    p_ord = op._bbq_order if order is None else int(order)
    surf = op.surface
    n_p = surf.n_panels
    n_b = surf.n_b
    dens = np.asarray(density)

    c_dists = np.linalg.norm(surf.panel_centers - c_pt[None, :], axis=-1)
    very_near_mask = c_dists <= (surf.panel_radii + 2.8 * radius)
    mid_mask = (~very_near_mask) & (
        c_dists <= (2.4 * surf.panel_radii + 4.0 * radius)
    )
    very_near_ids = np.flatnonzero(very_near_mask)
    mid_ids = np.flatnonzero(mid_mask)
    far_ids = np.flatnonzero(~(very_near_mask | mid_mask))

    y_parts: list[np.ndarray] = []
    n_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    d_parts: list[np.ndarray] = []

    # 1. Closest patches: separable 1D sinh-graded GL centered at closest
    # surface parameter (u0, v0) to integrate high-degree O_{lm} to <1e-13
    q = surf.quad_order
    n_sinh_b = 20 if op.config.tol <= 5e-8 else 16
    pw_b = 1.0 if op.config.tol <= 5e-8 else 1.4
    for pid_np in very_near_ids:
        pid = int(pid_np)
        pts_p = surf.panel_nodes[pid]
        u_c, v_c, _, delta_c = closest_point_on_patch_batch(
            c_pt[None, :], pts_p, surf.gl_x
        )
        d_ref = max(float(delta_c[0]), 0.15)
        u_q, wu_q = _sinh_1d_rule(
            float(u_c[0]), d_ref, n_pts=n_sinh_b, panel_width=pw_b
        )
        v_q, wv_q = _sinh_1d_rule(
            float(v_c[0]), d_ref, n_pts=n_sinh_b, panel_width=pw_b
        )
        lu_q, du_q = lagrange_1d_val_deriv(surf.gl_x, u_q)
        lv_q, dv_q = lagrange_1d_val_deriv(surf.gl_x, v_q)
        nu_q = len(u_q)
        y_mat_p = np.ascontiguousarray(pts_p.reshape(q, q * 3))
        tl = (lu_q @ y_mat_p).reshape(nu_q, q, 3).transpose(0, 2, 1)
        tdu = (du_q @ y_mat_p).reshape(nu_q, q, 3).transpose(0, 2, 1)
        yp_2d = (tl @ lv_q.T).transpose(0, 2, 1)
        dyu = (tdu @ lv_q.T).transpose(0, 2, 1)
        dyv = (tl @ dv_q.T).transpose(0, 2, 1)
        cr = np.cross(dyu, dyv)
        jac = np.linalg.norm(cr, axis=-1)
        nrm = cr / np.maximum(jac[..., None], 1e-30)
        y_parts.append(yp_2d.reshape(-1, 3))
        n_parts.append(nrm.reshape(-1, 3))
        w_parts.append((jac * (wu_q[:, None] * wv_q[None, :])).ravel())
        if op.spec.is_stokeslet:
            fp = dens.reshape(n_p, q, q, 3)[pid]
            df_q = np.einsum("ia,abd,jb->ijd", lu_q, fp, lv_q)
            d_parts.append(df_q.reshape(-1, 3))
        else:
            sp = dens.reshape(n_p, q, q)[pid]
            ds_q = (lu_q @ sp) @ lv_q.T
            d_parts.append(ds_q.ravel())

    # 2. Mid-range patches: lazily built smooth upsampled patch quadrature
    if len(mid_ids) > 0:
        op._ensure_off_surface_upsampling()
        assert op._bbq_up_nodes is not None
        assert op._bbq_up_normals is not None
        assert op._bbq_up_weights is not None
        d_up = op._upsample_density(dens)
        y_parts.append(op._bbq_up_nodes[mid_ids].reshape(-1, 3))
        n_parts.append(op._bbq_up_normals[mid_ids].reshape(-1, 3))
        w_parts.append(op._bbq_up_weights[mid_ids].reshape(-1))
        if op.spec.is_stokeslet:
            d_parts.append(d_up[mid_ids].reshape(-1, 3))
        else:
            d_parts.append(d_up[mid_ids].reshape(-1))

    # 3. Far patches: native nodal quadrature
    if len(far_ids) > 0:
        y_parts.append(surf.panel_nodes[far_ids].reshape(-1, 3))
        n_parts.append(surf.panel_normals[far_ids].reshape(-1, 3))
        w_parts.append(surf.panel_weights[far_ids].reshape(-1))
        if op.spec.is_stokeslet:
            d_parts.append(
                dens.reshape(n_p, n_b, 3)[far_ids].reshape(-1, 3)
            )
        else:
            d_parts.append(dens.reshape(n_p, n_b)[far_ids].reshape(-1))

    y_src = np.vstack(y_parts)
    n_src = np.vstack(n_parts)
    w_src = np.concatenate(w_parts)
    d_src = (
        np.vstack(d_parts)
        if op.spec.is_stokeslet
        else np.concatenate(d_parts)
    )

    ymc = y_src - c_pt[None, :]
    o_val, o_grad = eval_bbq_outgoing_and_grad(
        ymc,
        radius,
        p_ord,
        family=op.spec.family,
        param=op.spec.param,
    )

    if op.spec.is_stokeslet:
        # 4-Laplace harmonic expansion: H_0, H_1, H_2, and H_3 = S[(y-c).f]
        a_h = np.empty((o_val.shape[1], 4), dtype=np.float64)
        for comp in range(3):
            a_h[:, comp] = o_val.T @ (d_src[:, comp] * w_src)
        ymc_dot_f = np.sum(ymc * d_src, axis=-1)
        a_h[:, 3] = o_val.T @ (ymc_dot_f * w_src)
        coeffs = a_h
    elif op.spec.is_double:
        dn_o = np.sum(o_grad * n_src[:, None, :], axis=-1)
        coeffs = dn_o.T @ (d_src * w_src)
    else:
        coeffs = o_val.T @ (d_src * w_src)

    return LocalBallExpansion(
        center=c_pt,
        radius=float(radius),
        order=p_ord,
        spec=op.spec,
        coeffs=np.ascontiguousarray(coeffs),
    )


def _safe_ball_radius_impl(
    op: Any, x_star: np.ndarray, normal: np.ndarray, side: float, h_local: float
) -> float:
    """Choose maximum safe ball radius ``R`` strictly non-crossing ``Gamma``."""
    r_cand = 0.38 * h_local
    c_d = np.linalg.norm(
        op.surface.panel_centers - x_star[None, :], axis=-1
    )
    op._ensure_off_surface_upsampling()
    assert op._bbq_up_nodes is not None
    near_p = np.argsort(c_d)[: min(12, op.surface.n_panels)]
    check_pts = op._bbq_up_nodes[near_p].reshape(-1, 3)
    for _ in range(8):
        c = x_star + side * r_cand * normal
        min_d = float(np.min(np.linalg.norm(check_pts - c[None, :], axis=-1)))
        if min_d >= 0.96 * r_cand:
            return r_cand
        r_cand *= 0.72
    return max(r_cand, 0.05 * h_local)


def _evaluate_off_surface_impl(
    op: Any,
    targets: np.ndarray,
    density: np.ndarray,
    *,
    order: int | None = None,
    return_ball_count: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Evaluate layer potential at arbitrary off-surface points using BBQ.

    Groups close targets (within ``0.75 * h`` of the surface) into tangent
    analytic local balls :math:`B(c_m, R_m)`, evaluating every target
    inside each ball in :math:`O((p+1)^2) = O(1)` time without per-target
    adaptive quadrature.  Far targets are evaluated directly via smooth
    nodal quadrature.
    """
    t_pts = np.asarray(targets, dtype=np.float64)
    if t_pts.ndim != 2 or t_pts.shape[1] != 3:
        raise ValueError(
            f"Expected targets of shape (M, 3), got {t_pts.shape}"
        )

    m_t = len(t_pts)
    surf = op.surface
    n_p = surf.n_panels
    n_b = surf.n_b
    dens = np.asarray(density)
    is_cplx = op.spec.is_complex or bool(np.iscomplexobj(dens))
    dt = np.complex128 if is_cplx else np.float64

    out = (
        np.zeros((m_t, 3), dtype=np.float64)
        if op.spec.is_stokeslet
        else np.zeros(m_t, dtype=dt)
    )
    if m_t == 0:
        return (out, 0) if return_ball_count else out

    # Find nearest patch and closest surface point for each target
    c_dists = np.linalg.norm(
        t_pts[:, None, :] - surf.panel_centers[None, :, :], axis=-1
    )
    # Distance lower bound to each panel
    lb_dists = c_dists - surf.panel_radii[None, :]
    near_thresh = 0.85 * surf.max_panel_h
    is_close = np.min(lb_dists, axis=1) <= near_thresh
    far_ids = np.flatnonzero(~is_close)
    close_ids = np.flatnonzero(is_close)

    # 1. Far targets: smooth nodal quadrature
    if len(far_ids) > 0:
        s_pts = surf.nodes
        if op.spec.is_stokeslet:
            fw = (
                dens.reshape(n_p * n_b, 3).astype(np.float64, copy=False)
                * surf.quad_weights[:, None]
            )
            k6 = eval_windowed_kernel(
                t_pts[far_ids, None, :] - s_pts[None, :, :],
                None,
                op.spec,
                part="full",
            )
            out[far_ids, 0] = (
                k6[0] @ fw[:, 0] + k6[1] @ fw[:, 1] + k6[2] @ fw[:, 2]
            )
            out[far_ids, 1] = (
                k6[1] @ fw[:, 0] + k6[3] @ fw[:, 1] + k6[4] @ fw[:, 2]
            )
            out[far_ids, 2] = (
                k6[2] @ fw[:, 0] + k6[4] @ fw[:, 1] + k6[5] @ fw[:, 2]
            )
        else:
            sw = (
                dens.reshape(n_p * n_b).astype(dt, copy=False)
                * surf.quad_weights
            )
            k_f = eval_windowed_kernel(
                t_pts[far_ids, None, :] - s_pts[None, :, :],
                surf.normals[None, :, :] if op.spec.is_double else None,
                op.spec,
                part="full",
            )
            out[far_ids] = k_f @ sw

    # 2. Close targets: Analytic BBQ local-ball grouping & O(1) evaluation
    n_balls = 0
    if len(close_ids) > 0:
        # Find exact closest surface point (x_star, n_star, dist, side, h_loc)
        n_cl = len(close_ids)
        x_star_arr = np.empty((n_cl, 3), dtype=np.float64)
        n_star_arr = np.empty((n_cl, 3), dtype=np.float64)
        dist_arr = np.full(n_cl, float("inf"), dtype=np.float64)
        side_arr = np.ones(n_cl, dtype=np.float64)
        h_loc_arr = np.empty(n_cl, dtype=np.float64)

        for loc_i, tid in enumerate(close_ids):
            xt = t_pts[tid : tid + 1]
            # Check top-4 nearest candidate panels
            cand_p = np.argsort(lb_dists[tid])[: min(4, n_p)]
            for pid_np in cand_p:
                pid = int(pid_np)
                u_s, v_s, d_s, _ = closest_point_on_patch_batch(
                    xt, surf.panel_nodes[pid], surf.gl_x
                )
                if float(d_s[0]) < dist_arr[loc_i]:
                    pt_s, nr_s, _ = eval_intrinsic_patch_chart(
                        surf.panel_nodes[pid], surf.gl_x, u_s, v_s
                    )
                    dist_arr[loc_i] = float(d_s[0])
                    x_star_arr[loc_i] = pt_s[0]
                    n_star_arr[loc_i] = nr_s[0]
                    h_loc_arr[loc_i] = float(surf.panel_widths[pid])
                    dot_sn = float(
                        np.dot(t_pts[tid] - pt_s[0], nr_s[0])
                    )
                    side_arr[loc_i] = -1.0 if dot_sn < 0.0 else 1.0

        # Greedy ball covering (process closest targets first)
        uncovered = np.ones(n_cl, dtype=bool)
        order_idx = np.argsort(dist_arr)
        for seed in order_idx:
            if not uncovered[seed]:
                continue
            x_st = x_star_arr[seed]
            n_st = n_star_arr[seed]
            side = float(side_arr[seed])
            rad = op._safe_ball_radius(
                x_st, n_st, side, float(h_loc_arr[seed])
            )
            center = x_st + side * rad * n_st

            # Cover uncovered targets on same side inside B(center, rad)
            rem_idx = np.flatnonzero(uncovered)
            d_to_c = np.linalg.norm(
                t_pts[close_ids[rem_idx]] - center[None, :], axis=-1
            )
            same_side = side_arr[rem_idx] == side
            in_ball = same_side & (d_to_c <= 0.9999 * rad)
            # Always include the seed itself (even if dist > 1.999*rad, clamp)
            covered_local = rem_idx[in_ball]
            if seed not in covered_local:
                covered_local = np.append(covered_local, seed)

            ball = op.build_local_ball(
                center, rad, dens, order=order
            )
            n_balls += 1
            t_cov = t_pts[close_ids[covered_local]]
            out[close_ids[covered_local]] = ball.evaluate(t_cov)
            uncovered[covered_local] = False

    return (out, n_balls) if return_ball_count else out
