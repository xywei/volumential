# SPDX-License-Identifier: MIT
"""Mechanism 2: Variable-coefficient corner peeling and uniform box integrals."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.compressed_bbq.geometry import lagrange_1d_val_deriv
from volumential.fmm.singular_lifting._boundaries import (
    build_lshape_uniform_boxes_2d,
)
from volumential.fmm.singular_lifting._kernels import (
    _polyharmonic_radial_jet_2d,
    _polyharmonic_radial_jet_3d,
)
from volumential.fmm.singular_lifting._types import (
    BoundaryMesh2D,
    BoxField,
    CompositeField,
    SingularField,
    _as_points,
)


def polyharmonic_polynomial_lift_kernel(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    *,
    corner: np.ndarray,
    c0: float = 0.0,
    c1: np.ndarray | None = None,
    q_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate kernel :math:`K(x, y)` and :math:`\\partial_{n_y} K(x, y)`."""
    ndim = boundary_points.shape[1]
    if ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D points, got ndim={ndim}.")
    x, y, n_vec = (
        _as_points(targets, ndim),
        _as_points(boundary_points, ndim),
        _as_points(boundary_normals, ndim),
    )
    x_star = np.asarray(corner, dtype=np.float64).reshape(ndim)
    diff = y[None, :, :] - x[:, None, :]
    s = np.sum(diff * diff, axis=-1)
    n_dot_d = np.sum(diff * n_vec[None, :, :], axis=-1)
    xi = y - x_star[None, :]
    jet = (
        _polyharmonic_radial_jet_2d(s)
        if ndim == 2
        else _polyharmonic_radial_jet_3d(s)
    )
    f1, f1_p, f2, f2_p, f2_pp, f3_p, f3_pp, f3_ppp = (
        jet["f1"],
        jet["f1_p"],
        jet["f2"],
        jet["f2_p"],
        jet["f2_pp"],
        jet["f3_p"],
        jet["f3_pp"],
        jet["f3_ppp"],
    )
    k_val = float(c0) * f1
    dn_k = (2.0 * float(c0)) * f1_p * n_dot_d

    if c1 is not None:
        c1_v = np.asarray(c1, dtype=np.float64).reshape(ndim)
        c1_xi, c1_n, c1_d = (
            xi @ c1_v,
            n_vec @ c1_v,
            np.einsum("ijk,k->ij", diff, c1_v),
        )
        k_val = k_val + c1_xi[None, :] * f1 - 4.0 * f2_p * c1_d
        dn_k = (
            dn_k
            + (f1 - 4.0 * f2_p) * c1_n[None, :]
            + (2.0 * f1_p * c1_xi[None, :] - 8.0 * f2_pp * c1_d) * n_dot_d
        )

    if q_mat is not None:
        q = np.asarray(q_mat, dtype=np.float64).reshape(ndim, ndim)
        q = 0.5 * (q + q.T)
        tr_q = float(np.trace(q))
        q_xi = xi @ q
        xi_q_xi, n_q_xi = np.sum(xi * q_xi, axis=-1), np.sum(n_vec * q_xi, axis=-1)
        q_d = np.einsum("ijk,kl->ijl", diff, q)
        xi_q_d, d_q_d, n_q_d = (
            np.einsum("ijk,jk->ij", diff, q_xi),
            np.sum(diff * q_d, axis=-1),
            np.sum(n_vec[None, :, :] * q_d, axis=-1),
        )
        k_val = (
            k_val
            + xi_q_xi[None, :] * f1
            - 8.0 * f2_p * xi_q_d
            + tr_q * (16.0 * f3_p - 2.0 * f2)
            + 32.0 * f3_pp * d_q_d
        )
        dn_k = (
            dn_k
            + (2.0 * f1 - 8.0 * f2_p) * n_q_xi[None, :]
            + (64.0 * f3_pp - 8.0 * f2_p) * n_q_d
            + (
                2.0 * f1_p * xi_q_xi[None, :]
                - 16.0 * f2_pp * xi_q_d
                + tr_q * (32.0 * f3_pp - 4.0 * f2_p)
                + 64.0 * f3_ppp * d_q_d
            )
            * n_dot_d
        )
    return k_val, dn_k


def lift_polynomial_harmonic_product(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    *,
    corner: np.ndarray,
    c0: float = 0.0,
    c1: np.ndarray | None = None,
    q_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Lift :math:`\\int_\\Omega G(x-y)\\,P_2(y)\\,w(y)\\,dy` onto the boundary."""
    k_val, dn_k = polyharmonic_polynomial_lift_kernel(
        targets,
        boundary_points,
        boundary_normals,
        corner=corner,
        c0=c0,
        c1=c1,
        q_mat=q_mat,
    )
    return (
        dn_k * np.asarray(w_boundary)[None, :]
        - k_val * np.asarray(dn_w_boundary)[None, :]
    ) @ np.asarray(boundary_weights, dtype=np.float64)


def _estimate_taylor_2d(
    coeff_fn: Callable[[np.ndarray], np.ndarray],
    corner: np.ndarray,
    step: float = 1e-4,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate ``(c0, grad_c, 0.5 * hess_c)`` at *corner* via central stencils."""
    x0, h = np.asarray(corner, dtype=np.float64).reshape(2), float(step)
    e0, e1 = np.array([h, 0.0]), np.array([0.0, h])
    vals = np.asarray(
        coeff_fn(
            np.array(
                [
                    x0,
                    x0 + e0,
                    x0 - e0,
                    x0 + 2 * e0,
                    x0 - 2 * e0,
                    x0 + e1,
                    x0 - e1,
                    x0 + 2 * e1,
                    x0 - 2 * e1,
                    x0 + e0 + e1,
                    x0 + e0 - e1,
                    x0 - e0 + e1,
                    x0 - e0 - e1,
                    x0 + 2 * e0 + 2 * e1,
                    x0 + 2 * e0 - 2 * e1,
                    x0 - 2 * e0 + 2 * e1,
                    x0 - 2 * e0 - 2 * e1,
                ],
                dtype=np.float64,
            )
        ),
        dtype=np.float64,
    ).reshape(-1)
    c1 = np.array(
        [
            (-vals[3] + 8 * vals[1] - 8 * vals[2] + vals[4]) / (12 * h),
            (-vals[7] + 8 * vals[5] - 8 * vals[6] + vals[8]) / (12 * h),
        ]
    )
    d2_xx = (-vals[3] + 16 * vals[1] - 30 * vals[0] + 16 * vals[2] - vals[4]) / (
        12 * h * h
    )
    d2_yy = (-vals[7] + 16 * vals[5] - 30 * vals[0] + 16 * vals[6] - vals[8]) / (
        12 * h * h
    )
    d2_xy = (
        4.0 * (vals[9] - vals[10] - vals[11] + vals[12]) / (4 * h * h)
        - (vals[13] - vals[14] - vals[15] + vals[16]) / (16 * h * h)
    ) / 3.0
    return (
        float(vals[0]),
        c1,
        0.5 * np.array([[d2_xx, d2_xy], [d2_xy, d2_yy]], dtype=np.float64),
    )


def _barycentric_weights_1d(nodes: np.ndarray) -> np.ndarray:
    """Compute 1D barycentric Lagrange interpolation weights."""
    diff = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diff, 1.0)
    return 1.0 / np.prod(diff, axis=1)


def _lagrange_interp_matrix_1d(
    src_nodes: np.ndarray, eval_nodes: np.ndarray
) -> np.ndarray:
    """Return 1D Lagrange interpolation matrix of shape ``(len(eval), len(src))``."""
    return lagrange_1d_val_deriv(src_nodes, eval_nodes)[0]


def _duffy_box_log_integral_2d(
    target: np.ndarray,
    box: np.ndarray,
    box_coeffs: np.ndarray,
    gl_nodes: np.ndarray,
    *,
    n_u: int = 18,
    n_v: int = 28,
) -> float:
    """Integrate :math:`G_{2\\mathrm{D}}(x-y) I_{B,p}[f](y)` via sinh-Duffy."""
    x0, x1, y0, y1 = (float(box[k]) for k in range(4))
    t_ref, wt_ref = leggauss(n_u)
    t_pts, wt_pts = 0.5 * (t_ref + 1.0), 0.5 * wt_ref
    u_pts, du_dt = t_pts**3, 3.0 * (t_pts**2)
    sig_ref, wsig_ref = leggauss(n_v)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    cx, hx, cy, hy = (
        0.5 * (x0 + x1),
        0.5 * (x1 - x0),
        0.5 * (y0 + y1),
        0.5 * (y1 - y0),
    )
    total = 0.0
    for edge_idx in range(4):
        p1, p2 = corners[edge_idx], corners[(edge_idx + 1) % 4]
        edge = p2 - p1
        t_hat = edge / float(np.linalg.norm(edge))
        n_hat = np.array([t_hat[1], -t_hat[0]], dtype=np.float64)
        d_perp = float(np.dot(p1 - target, n_hat))
        if d_perp < 1e-15:
            continue
        sig1, sig2 = (
            math.asinh(float(np.dot(p1 - target, t_hat)) / d_perp),
            math.asinh(float(np.dot(p2 - target, t_hat)) / d_perp),
        )
        sig, wsig = (
            0.5 * (sig2 - sig1) * sig_ref + 0.5 * (sig1 + sig2),
            0.5 * (sig2 - sig1) * wsig_ref,
        )
        ds_dsig = d_perp * np.cosh(sig)
        dirs = (
            d_perp * n_hat[None, :]
            + (d_perp * np.sinh(sig))[:, None] * t_hat[None, :]
        )
        y_pts = target[None, None, :] + u_pts[:, None, None] * dirs[None, :, :]
        mat_x = _lagrange_interp_matrix_1d(
            gl_nodes, ((y_pts[..., 0] - cx) / hx).ravel()
        )
        mat_y = _lagrange_interp_matrix_1d(
            gl_nodes, ((y_pts[..., 1] - cy) / hy).ravel()
        )
        f_interp = np.sum((mat_x @ box_coeffs) * mat_y, axis=-1).reshape(n_u, n_v)
        g_val = (1.0 / (2.0 * np.pi)) * np.log(u_pts[:, None] * ds_dsig[None, :])
        total += float(
            np.sum(
                g_val
                * f_interp
                * (d_perp * (u_pts * du_dt)[:, None] * ds_dsig[None, :])
                * wt_pts[:, None]
                * wsig[None, :]
            )
        )
    return total


def _sinh_box_log_integral_2d(
    target: np.ndarray,
    box: np.ndarray,
    box_coeffs: np.ndarray,
    gl_nodes: np.ndarray,
    *,
    n_pts: int = 24,
) -> float:
    """Integrate :math:`G_{2\\mathrm{D}}(x-y) I_{B,p}[f](y)` for near targets."""
    x0, x1, y0, y1 = (float(box[k]) for k in range(4))
    tx, ty = float(target[0]), float(target[1])
    d_box = max(
        math.hypot(max(x0 - tx, 0.0, tx - x1), max(y0 - ty, 0.0, ty - y1)), 1e-12
    )

    def _sinh_1d(a: float, b: float, c_tgt: float) -> tuple[np.ndarray, np.ndarray]:
        if a < c_tgt < b:
            p1, w1 = _sinh_1d(a, c_tgt, c_tgt)
            p2, w2 = _sinh_1d(c_tgt, b, c_tgt)
            return np.concatenate([p1, p2]), np.concatenate([w1, w2])
        s1, s2 = math.asinh((a - c_tgt) / d_box), math.asinh((b - c_tgt) / d_box)
        sr, wsr = leggauss(max(n_pts, math.ceil(2.5 * abs(s2 - s1))))
        sig, wsig = 0.5 * (s2 - s1) * sr + 0.5 * (s1 + s2), 0.5 * (s2 - s1) * wsr
        return c_tgt + d_box * np.sinh(sig), d_box * np.cosh(sig) * wsig

    sx, wx = _sinh_1d(x0, x1, tx)
    sy, wy = _sinh_1d(y0, y1, ty)
    mx = _lagrange_interp_matrix_1d(
        gl_nodes, (sx - 0.5 * (x0 + x1)) / (0.5 * (x1 - x0))
    )
    my = _lagrange_interp_matrix_1d(
        gl_nodes, (sy - 0.5 * (y0 + y1)) / (0.5 * (y1 - y0))
    )
    g_s = (1.0 / (2.0 * np.pi)) * np.log(
        np.hypot(sx[:, None] - tx, sy[None, :] - ty)
    )
    return float(np.sum(g_s * (mx @ box_coeffs @ my.T) * wx[:, None] * wy[None, :]))


def evaluate_uniform_box_potential_2d(
    targets: np.ndarray,
    boxes: np.ndarray,
    density_fn: Callable[[np.ndarray], np.ndarray],
    *,
    box_order: int = 8,
    near_subdiv: int = 4,
    duffy_order: int = 18,
) -> np.ndarray:
    """Evaluate 2D Laplace volume potential on a uniform ungraded box mesh."""
    tgts = _as_points(targets, 2)
    box_arr = np.asarray(boxes, dtype=np.float64)
    if box_arr.ndim != 2 or box_arr.shape[1] != 4:
        raise ValueError(
            f"Expected boxes of shape (n_boxes, 4), got {box_arr.shape}."
        )
    gl_x, gl_w = leggauss(box_order)
    n_boxes = box_arr.shape[0]
    cx, cy = (
        0.5 * (box_arr[:, 0] + box_arr[:, 1]),
        0.5 * (box_arr[:, 2] + box_arr[:, 3]),
    )
    hx, hy = (
        0.5 * (box_arr[:, 1] - box_arr[:, 0]),
        0.5 * (box_arr[:, 3] - box_arr[:, 2]),
    )
    grid_x = np.broadcast_to(
        (cx[:, None] + hx[:, None] * gl_x[None, :])[:, :, None],
        (n_boxes, box_order, box_order),
    )
    grid_y = np.broadcast_to(
        (cy[:, None] + hy[:, None] * gl_x[None, :])[:, None, :],
        (n_boxes, box_order, box_order),
    )
    box_vals = np.asarray(
        density_fn(np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)),
        dtype=np.float64,
    ).reshape(n_boxes, box_order, box_order)
    box_wts = (hx * hy)[:, None, None] * gl_w[None, :, None] * gl_w[None, None, :]

    sub_x, sub_w = leggauss(max(box_order + 6, 14))
    edges = np.linspace(-1.0, 1.0, near_subdiv + 1)
    sub_xi = np.concatenate(
        [
            0.5 * (edges[i + 1] - edges[i]) * sub_x + 0.5 * (edges[i] + edges[i + 1])
            for i in range(near_subdiv)
        ]
    )
    sub_wi = np.concatenate(
        [0.5 * (edges[i + 1] - edges[i]) * sub_w for i in range(near_subdiv)]
    )
    sub_interp = _lagrange_interp_matrix_1d(gl_x, sub_xi)

    out = np.zeros(tgts.shape[0], dtype=np.float64)
    box_h = np.maximum(box_arr[:, 1] - box_arr[:, 0], box_arr[:, 3] - box_arr[:, 2])
    for ti, tgt in enumerate(tgts):
        is_near = np.maximum(np.abs(tgt[0] - cx), np.abs(tgt[1] - cy)) < 2.2 * box_h
        far_idx = np.where(~is_near)[0]
        if far_idx.size:
            diff_far = (
                np.stack([grid_x[far_idx], grid_y[far_idx]], axis=-1)
                - tgt[None, None, None, :]
            )
            out[ti] += float(
                np.sum(
                    (1.0 / (2.0 * np.pi))
                    * np.log(np.sqrt(np.sum(diff_far * diff_far, axis=-1)))
                    * box_vals[far_idx]
                    * box_wts[far_idx]
                )
            )
        for bi in np.where(is_near)[0]:
            b = box_arr[bi]
            if (
                b[0] - 1e-12 <= tgt[0] <= b[1] + 1e-12
                and b[2] - 1e-12 <= tgt[1] <= b[3] + 1e-12
            ):
                out[ti] += _duffy_box_log_integral_2d(
                    tgt, b, box_vals[bi], gl_x, n_u=duffy_order, n_v=duffy_order + 10
                )
            elif (
                math.hypot(
                    max(b[0] - tgt[0], 0.0, tgt[0] - b[1]),
                    max(b[2] - tgt[1], 0.0, tgt[1] - b[3]),
                )
                < 0.25 * box_h[bi]
            ):
                out[ti] += _sinh_box_log_integral_2d(
                    tgt, b, box_vals[bi], gl_x, n_pts=max(duffy_order + 8, 26)
                )
            else:
                f_sub = sub_interp @ box_vals[bi] @ sub_interp.T
                sx, sy = cx[bi] + hx[bi] * sub_xi, cy[bi] + hy[bi] * sub_xi
                g_s = (1.0 / (2.0 * np.pi)) * np.log(
                    np.hypot(sx[:, None] - tgt[0], sy[None, :] - tgt[1])
                )
                out[ti] += float(
                    np.sum(
                        g_s
                        * f_sub
                        * ((hx[bi] * hy[bi]) * sub_wi[:, None] * sub_wi[None, :])
                    )
                )
    return out


def compute_box_l2_approximation_error_2d(
    boxes: np.ndarray,
    density_fn: Callable[[np.ndarray], np.ndarray],
    *,
    box_order: int = 8,
    ref_order: int = 20,
) -> float:
    """Measure the :math:`L^2` box-interpolation error of *density_fn*."""
    gl_x, _ = leggauss(box_order)
    ref_x, ref_w = leggauss(ref_order)
    interp = _lagrange_interp_matrix_1d(gl_x, ref_x)
    err_sq = 0.0
    for b in np.asarray(boxes, dtype=np.float64):
        cx, cy, hx, hy = (
            0.5 * (b[0] + b[1]),
            0.5 * (b[2] + b[3]),
            0.5 * (b[1] - b[0]),
            0.5 * (b[3] - b[2]),
        )
        gx, gy = np.meshgrid(cx + hx * gl_x, cy + hy * gl_x, indexing="ij")
        f_box = np.asarray(
            density_fn(np.column_stack([gx.ravel(), gy.ravel()])), dtype=np.float64
        ).reshape(box_order, box_order)
        rgx, rgy = np.meshgrid(cx + hx * ref_x, cy + hy * ref_x, indexing="ij")
        f_ref = np.asarray(
            density_fn(np.column_stack([rgx.ravel(), rgy.ravel()])), dtype=np.float64
        ).reshape(ref_order, ref_order)
        err_sq += float(
            np.sum(
                ((f_ref - interp @ f_box @ interp.T) ** 2)
                * ((hx * hy) * ref_w[:, None] * ref_w[None, :])
            )
        )
    return float(np.sqrt(err_sq))


def peel_variable_coeff_corner(
    boundary: BoundaryMesh2D,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    coeff_fn: Callable[[np.ndarray], np.ndarray],
    w_fn: Callable[[np.ndarray], np.ndarray],
    *,
    corner: tuple[float, float] = (0.0, 0.0),
    peel_order: int = 2,
    boxes: np.ndarray | None = None,
    n_boxes_per_unit: int = 8,
    box_order: int = 8,
    coeff_taylor: tuple[float, np.ndarray | None, np.ndarray | None] | None = None,
) -> CompositeField:
    """Build a :class:`CompositeField` for a variable-coefficient corner product."""
    if peel_order not in (-1, 0, 1, 2):
        raise ValueError(f"peel_order must be in {{-1, 0, 1, 2}}, got {peel_order}.")
    x_star = np.asarray(corner, dtype=np.float64).reshape(2)
    box_mesh = (
        build_lshape_uniform_boxes_2d(n_per_unit=n_boxes_per_unit)
        if boxes is None
        else np.asarray(boxes, dtype=np.float64)
    )
    if peel_order == -1:
        c0_use, c1_use, q_use = 0.0, None, None
    else:
        c0_a, c1_a, q_a = (
            _estimate_taylor_2d(coeff_fn, x_star)
            if coeff_taylor is None
            else coeff_taylor
        )
        c0_use = float(c0_a)
        c1_use = (
            None
            if (peel_order < 1 or c1_a is None)
            else np.asarray(c1_a, dtype=np.float64).reshape(2)
        )
        q_use = (
            None
            if (peel_order < 2 or q_a is None)
            else np.asarray(q_a, dtype=np.float64).reshape(2, 2)
        )

    def _peeled_poly(pts: np.ndarray) -> np.ndarray:
        if peel_order == -1:
            return np.zeros(pts.shape[0], dtype=np.float64)
        xi = pts - x_star[None, :]
        val = np.full(pts.shape[0], c0_use, dtype=np.float64)
        if c1_use is not None:
            val = val + xi @ c1_use
        if q_use is not None:
            val = val + np.einsum("ij,jk,ik->i", xi, q_use, xi)
        return val

    def _remainder_density(pts: np.ndarray) -> np.ndarray:
        return (
            np.asarray(coeff_fn(pts), dtype=np.float64) - _peeled_poly(pts)
        ) * np.asarray(w_fn(pts), dtype=np.float64)

    box_field = BoxField(
        ndim=2,
        eval_fn=lambda t: evaluate_uniform_box_potential_2d(
            t, box_mesh, _remainder_density, box_order=box_order
        ),
        n_boxes=box_mesh.shape[0],
        order=box_order,
        description=(
            f"Uniform box remainder (peel_order={peel_order}, "
            f"n_boxes={box_mesh.shape[0]}, p={box_order})"
        ),
        metadata={
            "peel_order": peel_order,
            "remainder_density_fn": _remainder_density,
        },
    )
    if peel_order == -1:
        return CompositeField(box_field=box_field, singular_field=None)
    w_b, dn_w_b = np.asarray(w_boundary).copy(), np.asarray(dn_w_boundary).copy()
    singular_field = SingularField(
        ndim=2,
        kind="variable_coeff_peel",
        eval_fn=lambda t: lift_polynomial_harmonic_product(
            t,
            boundary.points,
            boundary.normals,
            boundary.weights,
            w_b,
            dn_w_b,
            corner=x_star,
            c0=c0_use,
            c1=c1_use,
            q_mat=q_use,
        ),
        n_boundary_nodes=boundary.points.shape[0],
        description=(
            f"Polyharmonic variable-coeff peel (order={peel_order}) "
            f"on {boundary.points.shape[0]} boundary nodes"
        ),
        metadata={"peel_order": peel_order, "corner": tuple(x_star.tolist())},
    )
    return CompositeField(box_field=box_field, singular_field=singular_field)
