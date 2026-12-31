# SPDX-License-Identifier: MIT
"""Analytic local-ball construction and off-surface BBQ evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.compressed_bbq.compression import _sinh_1d_rule
from volumential.fmm.compressed_bbq.expansions import (
    LocalBallExpansion,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
)
from volumential.fmm.compressed_bbq.geometry import (
    closest_point_on_patch_batch,
    eval_intrinsic_patch_chart,
    eval_patch_tensor_grid,
)
from volumential.fmm.compressed_bbq.kernels import eval_windowed_kernel


def _apply_sym6_vec(k6: np.ndarray, fw: np.ndarray) -> np.ndarray:
    """Apply symmetric 6-channel Stokeslet kernel ``(6, M, N)`` to ``(N, 3)``."""
    f0, f1, f2 = fw[:, 0], fw[:, 1], fw[:, 2]
    return np.stack(
        [
            k6[0] @ f0 + k6[1] @ f1 + k6[2] @ f2,
            k6[1] @ f0 + k6[3] @ f1 + k6[4] @ f2,
            k6[2] @ f0 + k6[4] @ f1 + k6[5] @ f2,
        ],
        axis=-1,
    )


def _assemble_ball_quad_sources(
    op: Any,
    c_pt: np.ndarray,
    radius: float,
    densities: np.ndarray,
    *,
    order: int,
    multi_rhs: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble adaptive very-near/mid/far quadrature sources for one local ball."""
    surf, n_p, n_b, q = (
        op.surface,
        op.surface.n_panels,
        op.surface.n_b,
        op.surface.quad_order,
    )
    c_dists = np.linalg.norm(surf.panel_centers - c_pt[None, :], axis=-1)
    if multi_rhs:
        node_dists = np.min(
            np.linalg.norm(surf.panel_nodes - c_pt[None, None, :], axis=-1), axis=1
        )
        vn_mask = node_dists <= max(2.2 * radius, 0.55 * surf.mean_panel_h)
        mid_mask = (~vn_mask) & (
            (node_dists <= max(4.0 * radius, 1.2 * surf.mean_panel_h))
            | (c_dists <= 1.8 * surf.panel_radii + 2.5 * radius)
        )
        n_sh = 20 if order >= 18 else (16 if op.config.tol <= 5e-8 else 14)
        pw_b = 1.0 if order >= 18 else (1.1 if op.config.tol <= 5e-8 else 1.4)
        d_floor = 0.12
    else:
        vn_mask = c_dists <= (surf.panel_radii + 2.8 * radius)
        mid_mask = (~vn_mask) & (c_dists <= (2.4 * surf.panel_radii + 4.0 * radius))
        n_sh = 20 if op.config.tol <= 5e-8 else 16
        pw_b = 1.0 if op.config.tol <= 5e-8 else 1.4
        d_floor = 0.15
    vn_ids, mid_ids, far_ids = (
        np.flatnonzero(vn_mask),
        np.flatnonzero(mid_mask),
        np.flatnonzero(~(vn_mask | mid_mask)),
    )

    y_parts, n_parts, w_parts, d_parts = [], [], [], []
    n_rhs = densities.shape[0] if multi_rhs else 1
    d_grid = densities.reshape(n_rhs, n_p, q, q) if multi_rhs else None
    for pid in map(int, vn_ids):
        pts_p = surf.panel_nodes[pid]
        u_c, v_c, _, delta_c = closest_point_on_patch_batch(
            c_pt[None, :], pts_p, surf.gl_x
        )
        d_ref = max(float(delta_c[0]), d_floor)
        u_q, wu_q = _sinh_1d_rule(float(u_c[0]), d_ref, n_pts=n_sh, panel_width=pw_b)
        v_q, wv_q = _sinh_1d_rule(float(v_c[0]), d_ref, n_pts=n_sh, panel_width=pw_b)
        yp_2d, nrm, jac, lu_q, lv_q = eval_patch_tensor_grid(
            np.ascontiguousarray(pts_p.reshape(q, q * 3)), surf.gl_x, u_q, v_q
        )
        y_parts.append(yp_2d.reshape(-1, 3))
        n_parts.append(nrm.reshape(-1, 3))
        w_parts.append((jac * (wu_q[:, None] * wv_q[None, :])).ravel())
        if multi_rhs:
            assert d_grid is not None
            d_parts.append(
                np.matmul(np.matmul(lu_q, d_grid[:, pid, :, :]), lv_q.T)
                .reshape(n_rhs, -1)
                .T
            )
        elif op.spec.is_stokeslet:
            d_parts.append(
                np.einsum(
                    "ia,abd,jb->ijd",
                    lu_q,
                    densities.reshape(n_p, q, q, 3)[pid],
                    lv_q,
                ).reshape(-1, 3)
            )
        else:
            d_parts.append(
                ((lu_q @ densities.reshape(n_p, q, q)[pid]) @ lv_q.T).ravel()
            )

    if len(mid_ids) > 0:
        op._ensure_off_surface_upsampling()
        assert (
            op._bbq_up_nodes is not None
            and op._bbq_up_normals is not None
            and op._bbq_up_weights is not None
        )
        y_parts.append(op._bbq_up_nodes[mid_ids].reshape(-1, 3))
        n_parts.append(op._bbq_up_normals[mid_ids].reshape(-1, 3))
        w_parts.append(op._bbq_up_weights[mid_ids].reshape(-1))
        if multi_rhs:
            d_parts.append(
                np.column_stack(
                    [
                        op._upsample_density(densities[r_i])[mid_ids].reshape(-1)
                        for r_i in range(n_rhs)
                    ]
                )
            )
        else:
            d_up = op._upsample_density(densities)
            d_parts.append(
                d_up[mid_ids].reshape(-1, 3)
                if op.spec.is_stokeslet
                else d_up[mid_ids].reshape(-1)
            )

    if len(far_ids) > 0:
        y_parts.append(surf.panel_nodes[far_ids].reshape(-1, 3))
        n_parts.append(surf.panel_normals[far_ids].reshape(-1, 3))
        w_parts.append(surf.panel_weights[far_ids].reshape(-1))
        if multi_rhs:
            d_parts.append(
                densities.reshape(n_rhs, n_p, n_b)[:, far_ids, :]
                .reshape(n_rhs, -1)
                .T
            )
        else:
            d_parts.append(
                densities.reshape(n_p, n_b, 3)[far_ids].reshape(-1, 3)
                if op.spec.is_stokeslet
                else densities.reshape(n_p, n_b)[far_ids].reshape(-1)
            )

    d_src = (
        np.vstack(d_parts)
        if (multi_rhs or op.spec.is_stokeslet)
        else np.concatenate(d_parts)
    )
    return np.vstack(y_parts), np.vstack(n_parts), np.concatenate(w_parts), d_src


def _build_local_ball_impl(
    op: Any,
    center: np.ndarray,
    radius: float,
    density: np.ndarray,
    *,
    order: int | None = None,
) -> LocalBallExpansion:
    """Build an analytic :class:`LocalBallExpansion` around ``center``."""
    c_pt = np.asarray(center, dtype=np.float64).reshape(3)
    p_ord = op._bbq_order if order is None else int(order)
    y_src, n_src, w_src, d_src = _assemble_ball_quad_sources(
        op, c_pt, float(radius), np.asarray(density), order=p_ord, multi_rhs=False
    )
    ymc = y_src - c_pt[None, :]
    o_val, o_grad = eval_bbq_outgoing_and_grad(
        ymc, radius, p_ord, family=op.spec.family, param=op.spec.param
    )
    if op.spec.is_stokeslet:
        coeffs = np.column_stack(
            [
                *(o_val.T @ (d_src[:, c] * w_src) for c in range(3)),
                o_val.T @ (np.sum(ymc * d_src, axis=-1) * w_src),
            ]
        )
    elif op.spec.is_double:
        coeffs = np.sum(o_grad * n_src[:, None, :], axis=-1).T @ (d_src * w_src)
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
    op._ensure_off_surface_upsampling()
    assert op._bbq_up_nodes is not None
    near_p = np.argsort(
        np.linalg.norm(op.surface.panel_centers - x_star[None, :], axis=-1)
    )[: min(12, op.surface.n_panels)]
    check_pts = op._bbq_up_nodes[near_p].reshape(-1, 3)
    for _ in range(8):
        if (
            float(
                np.min(
                    np.linalg.norm(
                        check_pts - (x_star + side * r_cand * normal)[None, :],
                        axis=-1,
                    )
                )
            )
            >= 0.96 * r_cand
        ):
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
    ball_radius_scale: float | None = None,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Evaluate layer potential at arbitrary off-surface points (1 or many RHS)."""
    t_pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    if t_pts.ndim != 2 or t_pts.shape[1] != 3:
        raise ValueError(f"Expected targets of shape (M, 3), got {t_pts.shape}")
    m_t, surf = len(t_pts), op.surface
    n_p, n_b, dens = surf.n_panels, surf.n_b, np.asarray(density)
    multi_rhs = (not op.spec.is_stokeslet) and dens.ndim == 2
    dt = (
        np.complex128
        if (op.spec.is_complex or bool(np.iscomplexobj(dens)))
        else np.float64
    )
    out = (
        np.zeros((dens.shape[0], m_t), dtype=dt)
        if multi_rhs
        else (
            np.zeros((m_t, 3), dtype=np.float64)
            if op.spec.is_stokeslet
            else np.zeros(m_t, dtype=dt)
        )
    )
    if m_t == 0:
        return (out, 0) if return_ball_count else out

    lb_dists = (
        np.linalg.norm(t_pts[:, None, :] - surf.panel_centers[None, :, :], axis=-1)
        - surf.panel_radii[None, :]
    )
    thresh = (
        (0.55 if surf.quad_order >= 10 else 0.75)
        if (multi_rhs or ball_radius_scale is not None)
        else 0.85
    )
    is_close = np.min(lb_dists, axis=1) <= thresh * surf.max_panel_h
    far_ids, close_ids = np.flatnonzero(~is_close), np.flatnonzero(is_close)

    if len(far_ids) > 0:
        diff_f = t_pts[far_ids, None, :] - surf.nodes[None, :, :]
        if op.spec.is_stokeslet:
            fw = (
                dens.reshape(n_p * n_b, 3).astype(np.float64, copy=False)
                * surf.quad_weights[:, None]
            )
            out[far_ids] = _apply_sym6_vec(
                eval_windowed_kernel(diff_f, None, op.spec, part="full"), fw
            )
        else:
            k_f = eval_windowed_kernel(
                diff_f,
                surf.normals[None, :, :] if op.spec.is_double else None,
                op.spec,
                part="full",
            )
            if multi_rhs:
                out[:, far_ids] = (
                    dens.astype(dt, copy=False) * surf.quad_weights[None, :]
                ) @ k_f.T
            else:
                out[far_ids] = k_f @ (
                    dens.reshape(n_p * n_b).astype(dt, copy=False)
                    * surf.quad_weights
                )

    n_balls = 0
    if len(close_ids) > 0:
        n_cl, p_ord = (
            len(close_ids),
            (op._bbq_order if order is None else int(order)),
        )
        x_star_arr, n_star_arr = np.empty((n_cl, 3)), np.empty((n_cl, 3))
        dist_arr, side_arr, h_loc_arr = (
            np.full(n_cl, float("inf")),
            np.ones(n_cl),
            np.empty(n_cl),
        )
        n_chk = 5 if (multi_rhs or ball_radius_scale is not None) else 4
        for loc_i, tid in enumerate(close_ids):
            for pid in map(int, np.argsort(lb_dists[tid])[: min(n_chk, n_p)]):
                u_s, v_s, d_s, _ = closest_point_on_patch_batch(
                    t_pts[tid : tid + 1], surf.panel_nodes[pid], surf.gl_x
                )
                if float(d_s[0]) < dist_arr[loc_i]:
                    pt_s, nr_s, _ = eval_intrinsic_patch_chart(
                        surf.panel_nodes[pid], surf.gl_x, u_s, v_s
                    )
                    dist_arr[loc_i], x_star_arr[loc_i], n_star_arr[loc_i] = (
                        float(d_s[0]),
                        pt_s[0],
                        nr_s[0],
                    )
                    h_loc_arr[loc_i] = float(surf.panel_widths[pid])
                    side_arr[loc_i] = (
                        -1.0
                        if float(np.dot(t_pts[tid] - pt_s[0], nr_s[0])) < 0.0
                        else 1.0
                    )

        uncovered = np.ones(n_cl, dtype=bool)
        for seed in np.argsort(dist_arr):
            if not uncovered[seed]:
                continue
            x_st, n_st, side, h_loc, d_seed = (
                x_star_arr[seed],
                n_star_arr[seed],
                float(side_arr[seed]),
                float(h_loc_arr[seed]),
                float(dist_arr[seed]),
            )
            safe_r = op._safe_ball_radius(x_st, n_st, side, h_loc)
            if ball_radius_scale is not None:
                rad = max(
                    min(
                        safe_r, max(float(ball_radius_scale) * h_loc, 0.65 * d_seed)
                    ),
                    0.05 * h_loc,
                )
                if d_seed > 1.85 * rad:
                    rad = min(safe_r, 0.65 * d_seed)
            else:
                rad = safe_r
            center = x_st + side * rad * n_st
            rem_idx = np.flatnonzero(uncovered)
            in_ball = (side_arr[rem_idx] == side) & (
                np.linalg.norm(t_pts[close_ids[rem_idx]] - center[None, :], axis=-1)
                <= 0.9999999 * rad
            )
            cov = rem_idx[in_ball]
            if seed not in cov:
                cov = np.append(cov, seed)
            n_balls += 1
            if multi_rhs:
                y_src, n_src, w_src, d_mat = _assemble_ball_quad_sources(
                    op, center, rad, dens, order=p_ord, multi_rhs=True
                )
                o_val, o_grad = eval_bbq_outgoing_and_grad(
                    y_src - center[None, :],
                    rad,
                    p_ord,
                    family=op.spec.family,
                    param=op.spec.param,
                )
                b_mat = (
                    np.sum(o_grad * n_src[:, None, :], axis=-1)
                    if op.spec.is_double
                    else o_val
                )
                b_val = eval_bbq_regular_basis(
                    t_pts[close_ids[cov]] - center[None, :],
                    rad,
                    p_ord,
                    family=op.spec.family,
                    param=op.spec.param,
                )[0]
                out[:, close_ids[cov]] = (
                    b_val @ (b_mat.T @ (d_mat * w_src[:, None]))
                ).T
            else:
                ball = op.build_local_ball(center, rad, dens, order=p_ord)
                out[close_ids[cov]] = ball.evaluate(t_pts[close_ids[cov]])
            uncovered[cov] = False

    return (out, n_balls) if return_ball_count else out
