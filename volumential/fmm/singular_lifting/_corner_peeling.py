# SPDX-License-Identifier: MIT
"""Mechanism 2: Variable-coefficient corner peeling and uniform box integrals."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss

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


# ---------------------------------------------------------------------------
# Mechanism 2: Variable-Coefficient Corner Peeling (Polyharmonic Almansi Lift)
# ---------------------------------------------------------------------------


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
    """Evaluate lifting kernel :math:`K(x, y)` and :math:`\\partial_{n_y} K(x, y)`.

    Constructs the exact polyharmonic lifting kernel satisfying

    .. math::

        \\Delta_y K(x, y)
        = \\big(c_0 + c_1 \\cdot \\xi + \\xi^T Q \\xi\\big)\\,G(x - y),
        \\qquad \\xi = y - x_*,

    in 2D or 3D, where :math:`Q = Q^T = \\frac{1}{2}\\nabla^2 c(x_*)`.
    Applying Green's second identity to :math:`K` and any harmonic field
    :math:`w` (:math:`\\Delta w = 0`) lifts the entire polynomial-weighted
    product :math:`P_2(y) w(y)` onto :math:`\\partial\\Omega` using only
    :math:`(w, \\partial_n w)` on :math:`\\partial\\Omega`.

    Parameters
    ----------
    targets : numpy.ndarray
        Target points of shape ``(n_targets, ndim)``.
    boundary_points : numpy.ndarray
        Boundary points of shape ``(n_boundary, ndim)``.
    boundary_normals : numpy.ndarray
        Outward unit normals of shape ``(n_boundary, ndim)``.
    corner : numpy.ndarray
        Expansion center :math:`x_*` of shape ``(ndim,)``.
    c0 : float
        Constant Taylor coefficient :math:`c(x_*)`.
    c1 : numpy.ndarray or None
        Linear Taylor coefficient :math:`\\nabla c(x_*)` of shape ``(ndim,)``.
    q_mat : numpy.ndarray or None
        Symmetric quadratic matrix :math:`Q = \\frac{1}{2}\\nabla^2 c(x_*)`
        of shape ``(ndim, ndim)``.

    Returns
    -------
    k_val : numpy.ndarray
        Kernel values :math:`K(x_i, y_j)` of shape ``(n_targets, n_boundary)``.
    dn_k : numpy.ndarray
        Outward normal derivatives :math:`\\partial_{n_y} K(x_i, y_j)` of
        shape ``(n_targets, n_boundary)``.
    """
    ndim = boundary_points.shape[1]
    if ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D points, got ndim={ndim}.")

    x = _as_points(targets, ndim)
    y = _as_points(boundary_points, ndim)
    n_vec = _as_points(boundary_normals, ndim)
    x_star = np.asarray(corner, dtype=np.float64).reshape(ndim)

    diff = y[None, :, :] - x[:, None, :]  # (nt, nb, d)
    s = np.sum(diff * diff, axis=-1)  # (nt, nb)
    n_dot_d = np.sum(diff * n_vec[None, :, :], axis=-1)  # (nt, nb)
    xi = y - x_star[None, :]  # (nb, d)

    jet = (
        _polyharmonic_radial_jet_2d(s)
        if ndim == 2
        else _polyharmonic_radial_jet_3d(s)
    )
    f1 = jet["f1"]
    f1_p = jet["f1_p"]
    f2 = jet["f2"]
    f2_p = jet["f2_p"]
    f2_pp = jet["f2_pp"]
    f3_p = jet["f3_p"]
    f3_pp = jet["f3_pp"]
    f3_ppp = jet["f3_ppp"]

    k_val = float(c0) * f1
    dn_k = (2.0 * float(c0)) * f1_p * n_dot_d

    if c1 is not None:
        c1_vec = np.asarray(c1, dtype=np.float64).reshape(ndim)
        c1_dot_xi = xi @ c1_vec  # (nb,)
        c1_dot_n = n_vec @ c1_vec  # (nb,)
        c1_dot_d = np.einsum("ijk,k->ij", diff, c1_vec)  # (nt, nb)

        k_val = k_val + c1_dot_xi[None, :] * f1 - 4.0 * f2_p * c1_dot_d
        dn_k = (
            dn_k
            + (f1 - 4.0 * f2_p) * c1_dot_n[None, :]
            + (2.0 * f1_p * c1_dot_xi[None, :] - 8.0 * f2_pp * c1_dot_d)
            * n_dot_d
        )

    if q_mat is not None:
        q = np.asarray(q_mat, dtype=np.float64).reshape(ndim, ndim)
        q = 0.5 * (q + q.T)
        tr_q = float(np.trace(q))

        q_xi = xi @ q  # (nb, d)
        xi_q_xi = np.sum(xi * q_xi, axis=-1)  # (nb,)
        n_q_xi = np.sum(n_vec * q_xi, axis=-1)  # (nb,)

        q_d = np.einsum("ijk,kl->ijl", diff, q)  # (nt, nb, d)
        xi_q_d = np.einsum("ijk,jk->ij", diff, q_xi)  # (nt, nb)
        d_q_d = np.sum(diff * q_d, axis=-1)  # (nt, nb)
        n_q_d = np.sum(n_vec[None, :, :] * q_d, axis=-1)  # (nt, nb)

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
    """Lift :math:`\\int_\\Omega G(x-y)\\,P_2(y)\\,w(y)\\,dy` onto the boundary.

    Evaluates the exact volume potential of
    :math:`(c_0 + c_1 \\cdot (y - x_*) + (y - x_*)^T Q (y - x_*)) w(y)` for
    any harmonic function :math:`w` in 2D or 3D purely from boundary data
    :math:`(w, \\partial_n w)`.
    """
    wts = np.asarray(boundary_weights, dtype=np.float64)
    w_val = np.asarray(w_boundary)
    dn_w = np.asarray(dn_w_boundary)

    k_val, dn_k = polyharmonic_polynomial_lift_kernel(
        targets,
        boundary_points,
        boundary_normals,
        corner=corner,
        c0=c0,
        c1=c1,
        q_mat=q_mat,
    )
    integrand = dn_k * w_val[None, :] - k_val * dn_w[None, :]
    return integrand @ wts


def _estimate_taylor_2d(
    coeff_fn: Callable[[np.ndarray], np.ndarray],
    corner: np.ndarray,
    step: float = 1e-4,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate ``(c0, grad_c, 0.5 * hess_c)`` at *corner* via central stencils."""
    x0 = np.asarray(corner, dtype=np.float64).reshape(2)
    h = float(step)
    e0 = np.array([h, 0.0])
    e1 = np.array([0.0, h])
    stencil = np.array(
        [
            x0,
            x0 + e0,
            x0 - e0,
            x0 + 2.0 * e0,
            x0 - 2.0 * e0,
            x0 + e1,
            x0 - e1,
            x0 + 2.0 * e1,
            x0 - 2.0 * e1,
            x0 + e0 + e1,
            x0 + e0 - e1,
            x0 - e0 + e1,
            x0 - e0 - e1,
        ],
        dtype=np.float64,
    )
    vals = np.asarray(coeff_fn(stencil), dtype=np.float64).reshape(-1)
    c0 = float(vals[0])
    # 4th-order central first derivatives
    dc_dx = (-vals[3] + 8.0 * vals[1] - 8.0 * vals[2] + vals[4]) / (12.0 * h)
    dc_dy = (-vals[7] + 8.0 * vals[5] - 8.0 * vals[6] + vals[8]) / (12.0 * h)
    c1 = np.array([dc_dx, dc_dy], dtype=np.float64)
    # 4th-order diagonal and mixed second derivatives
    d2_xx = (
        -vals[3] + 16.0 * vals[1] - 30.0 * vals[0] + 16.0 * vals[2] - vals[4]
    ) / (12.0 * h * h)
    d2_yy = (
        -vals[7] + 16.0 * vals[5] - 30.0 * vals[0] + 16.0 * vals[6] - vals[8]
    ) / (12.0 * h * h)
    d2_xy_1 = (vals[9] - vals[10] - vals[11] + vals[12]) / (4.0 * h * h)
    stencil2 = np.array(
        [
            x0 + 2.0 * e0 + 2.0 * e1,
            x0 + 2.0 * e0 - 2.0 * e1,
            x0 - 2.0 * e0 + 2.0 * e1,
            x0 - 2.0 * e0 - 2.0 * e1,
        ],
        dtype=np.float64,
    )
    v2 = np.asarray(coeff_fn(stencil2), dtype=np.float64).reshape(-1)
    d2_xy_2 = (v2[0] - v2[1] - v2[2] + v2[3]) / (16.0 * h * h)
    d2_xy = (4.0 * d2_xy_1 - d2_xy_2) / 3.0
    q_mat = 0.5 * np.array([[d2_xx, d2_xy], [d2_xy, d2_yy]], dtype=np.float64)
    return c0, c1, q_mat


def _barycentric_weights_1d(nodes: np.ndarray) -> np.ndarray:
    """Compute 1D barycentric Lagrange interpolation weights."""
    diff = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diff, 1.0)
    return 1.0 / np.prod(diff, axis=1)


def _lagrange_interp_matrix_1d(
    src_nodes: np.ndarray, eval_nodes: np.ndarray
) -> np.ndarray:
    """Return 1D Lagrange interpolation matrix of shape ``(len(eval), len(src))``."""
    bary = _barycentric_weights_1d(src_nodes)
    diff = eval_nodes[:, None] - src_nodes[None, :]
    exact = np.abs(diff) < 1e-14
    safe_diff = np.where(exact, 1.0, diff)
    mat = bary[None, :] / safe_diff
    mat /= np.sum(mat, axis=1, keepdims=True)
    # Fix rows where an evaluation node coincides with a source node
    hit_rows, hit_cols = np.where(exact)
    if hit_rows.size:
        mat[hit_rows, :] = 0.0
        mat[hit_rows, hit_cols] = 1.0
    return mat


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
    x0, x1, y0, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])

    # Four triangles connecting target x to the four edges of the box.
    # Cubic radial mapping u = t^3 desingularizes u * log(u) to t^5 * log(t),
    # and s = d_perp * sinh(sigma) removes edge-proximity poles completely.
    t_ref, wt_ref = leggauss(n_u)
    t_pts = 0.5 * (t_ref + 1.0)
    wt_pts = 0.5 * wt_ref
    u_pts = t_pts**3
    du_dt = 3.0 * (t_pts**2)

    sig_ref, wsig_ref = leggauss(n_v)

    corners = np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64
    )
    total = 0.0
    hx = 0.5 * (x1 - x0)
    cx = 0.5 * (x0 + x1)
    hy = 0.5 * (y1 - y0)
    cy = 0.5 * (y0 + y1)

    for edge_idx in range(4):
        p1 = corners[edge_idx]
        p2 = corners[(edge_idx + 1) % 4]
        edge = p2 - p1
        elen = float(np.linalg.norm(edge))
        t_hat = edge / elen
        # Outward normal for CCW box edges
        n_hat = np.array([t_hat[1], -t_hat[0]], dtype=np.float64)
        d_perp = float(np.dot(p1 - target, n_hat))
        if d_perp < 1e-15:
            continue

        s1 = float(np.dot(p1 - target, t_hat))
        s2 = float(np.dot(p2 - target, t_hat))
        sig1 = math.asinh(s1 / d_perp)
        sig2 = math.asinh(s2 / d_perp)
        sig = 0.5 * (sig2 - sig1) * sig_ref + 0.5 * (sig1 + sig2)
        wsig = 0.5 * (sig2 - sig1) * wsig_ref

        s_pts = d_perp * np.sinh(sig)
        ds_dsig = d_perp * np.cosh(sig)
        dirs = d_perp * n_hat[None, :] + s_pts[:, None] * t_hat[None, :]
        dir_norm = ds_dsig  # sqrt(d_perp^2 + s^2) = d_perp * cosh(sig)

        # Points y(u, sig) = target + u * dir(sig), shape (n_u, n_v, 2)
        y_pts = target[None, None, :] + u_pts[:, None, None] * dirs[None, :, :]
        xi = (y_pts[..., 0] - cx) / hx
        eta = (y_pts[..., 1] - cy) / hy

        mat_x = _lagrange_interp_matrix_1d(gl_nodes, xi.ravel())
        mat_y = _lagrange_interp_matrix_1d(gl_nodes, eta.ravel())
        tmp = mat_x @ box_coeffs
        f_interp = np.sum(tmp * mat_y, axis=-1).reshape(n_u, n_v)

        r = u_pts[:, None] * dir_norm[None, :]
        g_val = (1.0 / (2.0 * np.pi)) * np.log(r)
        # Area element: d_perp * (u * du_dt) * ds_dsig * dt * dsig
        jac = d_perp * (u_pts * du_dt)[:, None] * ds_dsig[None, :]
        total += float(
            np.sum(g_val * f_interp * jac * wt_pts[:, None] * wsig[None, :])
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
    """Integrate :math:`G_{2\\mathrm{D}}(x-y) I_{B,p}[f](y)` for near targets.

    Uses the 1D sinh substitution :math:`z = t_k + d_{\\mathrm{box}} \\sinh(\\sigma)`
    along each axis so every quadrature node stays strictly inside the box
    while clustering exponentially near the closest boundary point.
    """
    x0, x1, y0, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    tx, ty = float(target[0]), float(target[1])
    dx_out = max(x0 - tx, 0.0, tx - x1)
    dy_out = max(y0 - ty, 0.0, ty - y1)
    d_box = max(math.hypot(dx_out, dy_out), 1e-12)

    def _sinh_1d(a: float, b: float, c_tgt: float) -> tuple[np.ndarray, np.ndarray]:
        if a < c_tgt < b:
            p1, w1 = _sinh_1d(a, c_tgt, c_tgt)
            p2, w2 = _sinh_1d(c_tgt, b, c_tgt)
            return np.concatenate([p1, p2]), np.concatenate([w1, w2])
        sig1 = math.asinh((a - c_tgt) / d_box)
        sig2 = math.asinh((b - c_tgt) / d_box)
        n_use = max(n_pts, math.ceil(2.5 * abs(sig2 - sig1)))
        sr, wsr = leggauss(n_use)
        sig = 0.5 * (sig2 - sig1) * sr + 0.5 * (sig1 + sig2)
        wsig = 0.5 * (sig2 - sig1) * wsr
        pts = c_tgt + d_box * np.sinh(sig)
        wts = d_box * np.cosh(sig) * wsig
        return pts, wts

    sx, wx = _sinh_1d(x0, x1, tx)
    sy, wy = _sinh_1d(y0, y1, ty)

    cx = 0.5 * (x0 + x1)
    hx = 0.5 * (x1 - x0)
    cy = 0.5 * (y0 + y1)
    hy = 0.5 * (y1 - y0)
    mx = _lagrange_interp_matrix_1d(gl_nodes, (sx - cx) / hx)
    my = _lagrange_interp_matrix_1d(gl_nodes, (sy - cy) / hy)
    f_sub = mx @ box_coeffs @ my.T

    dx_s = sx[:, None] - tx
    dy_s = sy[None, :] - ty
    r_s = np.hypot(dx_s, dy_s)
    g_s = (1.0 / (2.0 * np.pi)) * np.log(r_s)
    return float(np.sum(g_s * f_sub * wx[:, None] * wy[None, :]))


def evaluate_uniform_box_potential_2d(
    targets: np.ndarray,
    boxes: np.ndarray,
    density_fn: Callable[[np.ndarray], np.ndarray],
    *,
    box_order: int = 8,
    near_subdiv: int = 4,
    duffy_order: int = 18,
) -> np.ndarray:
    """Evaluate 2D Laplace volume potential on a uniform ungraded box mesh.

    Represents *density_fn* on each box by its tensor-product Gauss--Legendre
    interpolant :math:`I_{B,p}[f]` of order ``box_order`` and integrates
    :math:`G_{2\\mathrm{D}}(x-y)\\,I_{B,p}[f](y)` over every box using:

    - Exact Duffy polar-triangle quadrature for the box containing *x*,
    - Subdivided high-order Gauss--Legendre quadrature for colleague boxes
      within :math:`1.6 h` of *x*,
    - Direct ``box_order x box_order`` Gauss--Legendre quadrature for far
      boxes.

    This isolates pure volume-density approximation error on a uniform box
    mesh with zero near-target kernel quadrature error.

    Parameters
    ----------
    targets : numpy.ndarray
        Target coordinates of shape ``(n_targets, 2)``.
    boxes : numpy.ndarray
        Uniform box bounds ``[x0, x1, y0, y1]`` of shape ``(n_boxes, 4)``.
    density_fn : collections.abc.Callable
        Volume density :math:`f(y)` mapping ``(n, 2)`` to ``(n,)``.
    box_order : int
        1D Gauss--Legendre order per box (default 8).
    near_subdiv : int
        Number of 1D sub-panels per axis on near non-self boxes (default 4).
    duffy_order : int
        1D Gauss--Legendre order for Duffy self-box integration (default 18).

    Returns
    -------
    numpy.ndarray
        Volume potential values at *targets*, shape ``(n_targets,)``.
    """
    tgts = _as_points(targets, 2)
    box_arr = np.asarray(boxes, dtype=np.float64)
    if box_arr.ndim != 2 or box_arr.shape[1] != 4:
        raise ValueError(
            f"Expected boxes of shape (n_boxes, 4), got {box_arr.shape}."
        )

    gl_x, gl_w = leggauss(box_order)
    n_boxes = box_arr.shape[0]

    # Sample density on p x p Gauss-Legendre nodes of every box
    cx = 0.5 * (box_arr[:, 0] + box_arr[:, 1])
    cy = 0.5 * (box_arr[:, 2] + box_arr[:, 3])
    hx = 0.5 * (box_arr[:, 1] - box_arr[:, 0])
    hy = 0.5 * (box_arr[:, 3] - box_arr[:, 2])

    xs = cx[:, None] + hx[:, None] * gl_x[None, :]  # (nb, p)
    ys = cy[:, None] + hy[:, None] * gl_x[None, :]  # (nb, p)
    grid_x = np.broadcast_to(xs[:, :, None], (n_boxes, box_order, box_order))
    grid_y = np.broadcast_to(ys[:, None, :], (n_boxes, box_order, box_order))
    all_pts = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)
    box_vals = np.asarray(density_fn(all_pts), dtype=np.float64).reshape(
        n_boxes, box_order, box_order
    )
    box_wts = (
        (hx * hy)[:, None, None] * gl_w[None, :, None] * gl_w[None, None, :]
    )  # (nb, p, p)

    # Precompute subdivided Gauss-Legendre interpolation rule for near boxes
    sub_gl_x, sub_gl_w = leggauss(max(box_order + 6, 14))
    sub_nodes_list = []
    sub_wts_list = []
    edges = np.linspace(-1.0, 1.0, near_subdiv + 1)
    for idx in range(near_subdiv):
        a, b = edges[idx], edges[idx + 1]
        sub_nodes_list.append(0.5 * (b - a) * sub_gl_x + 0.5 * (a + b))
        sub_wts_list.append(0.5 * (b - a) * sub_gl_w)
    sub_xi = np.concatenate(sub_nodes_list)
    sub_wi = np.concatenate(sub_wts_list)
    sub_interp = _lagrange_interp_matrix_1d(gl_x, sub_xi)  # (m, p)

    out = np.zeros(tgts.shape[0], dtype=np.float64)
    box_h = np.maximum(box_arr[:, 1] - box_arr[:, 0], box_arr[:, 3] - box_arr[:, 2])

    for ti, tgt in enumerate(tgts):
        dx_c = tgt[0] - cx
        dy_c = tgt[1] - cy
        cheb_dist = np.maximum(np.abs(dx_c), np.abs(dy_c))

        # Far boxes: vectorized p x p Gauss-Legendre
        is_near = cheb_dist < 2.2 * box_h
        far_idx = np.where(~is_near)[0]
        if far_idx.size:
            pts_far = np.stack(
                [grid_x[far_idx], grid_y[far_idx]], axis=-1
            )  # (nf, p, p, 2)
            diff_far = pts_far - tgt[None, None, None, :]
            r_far = np.sqrt(np.sum(diff_far * diff_far, axis=-1))
            g_far = (1.0 / (2.0 * np.pi)) * np.log(r_far)
            out[ti] += float(np.sum(g_far * box_vals[far_idx] * box_wts[far_idx]))

        # Near boxes: sinh-Duffy for self/boundary-touching, subdivided GL otherwise
        for bi in np.where(is_near)[0]:
            b = box_arr[bi]
            inside_or_edge = (
                b[0] - 1e-12 <= tgt[0] <= b[1] + 1e-12
                and b[2] - 1e-12 <= tgt[1] <= b[3] + 1e-12
            )
            if inside_or_edge:
                out[ti] += _duffy_box_log_integral_2d(
                    tgt,
                    b,
                    box_vals[bi],
                    gl_x,
                    n_u=duffy_order,
                    n_v=duffy_order + 10,
                )
            else:
                dx_out = max(b[0] - tgt[0], 0.0, tgt[0] - b[1])
                dy_out = max(b[2] - tgt[1], 0.0, tgt[1] - b[3])
                if math.hypot(dx_out, dy_out) < 0.25 * box_h[bi]:
                    out[ti] += _sinh_box_log_integral_2d(
                        tgt,
                        b,
                        box_vals[bi],
                        gl_x,
                        n_pts=max(duffy_order + 8, 26),
                    )
                else:
                    f_sub = sub_interp @ box_vals[bi] @ sub_interp.T  # (m, m)
                    sx = cx[bi] + hx[bi] * sub_xi
                    sy = cy[bi] + hy[bi] * sub_xi
                    dx_s = sx[:, None] - tgt[0]
                    dy_s = sy[None, :] - tgt[1]
                    r_s = np.sqrt(dx_s * dx_s + dy_s * dy_s)
                    g_s = (1.0 / (2.0 * np.pi)) * np.log(r_s)
                    w_s = (hx[bi] * hy[bi]) * sub_wi[:, None] * sub_wi[None, :]
                    out[ti] += float(np.sum(g_s * f_sub * w_s))

    return out


def compute_box_l2_approximation_error_2d(
    boxes: np.ndarray,
    density_fn: Callable[[np.ndarray], np.ndarray],
    *,
    box_order: int = 8,
    ref_order: int = 20,
) -> float:
    """Measure the :math:`L^2` box-interpolation error of *density_fn*.

    Uses a higher-order Gauss--Legendre grid (with corner subdivision on boxes
    touching the origin) to measure how accurately a uniform box mesh of order
    ``box_order`` resolves *density_fn*.
    """
    box_arr = np.asarray(boxes, dtype=np.float64)
    gl_x, _ = leggauss(box_order)
    ref_x, ref_w = leggauss(ref_order)
    interp_mat = _lagrange_interp_matrix_1d(gl_x, ref_x)

    err_sq = 0.0
    for b in box_arr:
        cx = 0.5 * (b[0] + b[1])
        cy = 0.5 * (b[2] + b[3])
        hx = 0.5 * (b[1] - b[0])
        hy = 0.5 * (b[3] - b[2])

        xs = cx + hx * gl_x
        ys = cy + hy * gl_x
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        f_box = np.asarray(
            density_fn(np.column_stack([gx.ravel(), gy.ravel()])),
            dtype=np.float64,
        ).reshape(box_order, box_order)

        rx = cx + hx * ref_x
        ry = cy + hy * ref_x
        rgx, rgy = np.meshgrid(rx, ry, indexing="ij")
        f_ref = np.asarray(
            density_fn(np.column_stack([rgx.ravel(), rgy.ravel()])),
            dtype=np.float64,
        ).reshape(ref_order, ref_order)

        f_interp = interp_mat @ f_box @ interp_mat.T
        w_ref = (hx * hy) * ref_w[:, None] * ref_w[None, :]
        err_sq += float(np.sum(((f_ref - f_interp) ** 2) * w_ref))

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
    """Build a :class:`CompositeField` for a variable-coefficient corner product.

    Decomposes the 2D Lippmann--Schwinger volume potential
    :math:`\\int_\\Omega G_{2\\mathrm{D}}(x-y)\\,c(y)\\,w(y)\\,dy` as

    .. math::

        u(x) = u_{\\mathrm{box}}(x) + u_{\\mathrm{sing}}(x),

    where:

    - :math:`u_{\\mathrm{sing}}` lifts the Taylor polynomial part
      :math:`P_m(y)\\,w(y)` (degree ``peel_order`` in ``{-1, 0, 1, 2}``)
      around ``corner`` purely onto :math:`\\partial\\Omega` via the exact
      polyharmonic kernels :math:`H^{(1)}, H^{(2)}, H^{(3)}`, and
    - :math:`u_{\\mathrm{box}}` integrates the smoothed remainder
      :math:`(c(y) - P_m(y))\\,w(y)` on an ungraded uniform box mesh.

    Setting ``peel_order=-1`` produces the unpeeled baseline (all work in
    ``box_field``, ``singular_field=None``).

    Parameters
    ----------
    boundary : BoundaryMesh2D
        Boundary quadrature discretization of :math:`\\partial\\Omega`.
    w_boundary : numpy.ndarray
        Dirichlet trace :math:`w|_{\\partial\\Omega}`.
    dn_w_boundary : numpy.ndarray
        Outward Neumann trace :math:`\\partial_n w|_{\\partial\\Omega}`.
    coeff_fn : collections.abc.Callable
        Smooth variable coefficient :math:`c(y)`, mapping ``(n, 2)`` to ``(n,)``.
    w_fn : collections.abc.Callable
        Harmonic corner-singular field :math:`w(y)`, mapping ``(n, 2)`` to ``(n,)``.
    corner : tuple
        Corner coordinates :math:`x_*` (default ``(0.0, 0.0)``).
    peel_order : int
        Polynomial peeling order: ``-1`` (none), ``0`` (constant :math:`c_0`),
        ``1`` (constant + linear :math:`c_0 + c_1 \\cdot \\xi`), or ``2``
        (through quadratic :math:`\\xi^T Q \\xi`). Defaults to ``2``.
    boxes : numpy.ndarray or None
        Uniform box mesh of shape ``(n_boxes, 4)``. If ``None``, builds a
        uniform L-shape mesh on :math:`[-1, 1]^2 \\setminus (0, 1)^2` with
        ``n_boxes_per_unit`` boxes per unit length.
    n_boxes_per_unit : int
        Uniform boxes per unit edge when ``boxes is None`` (default 8).
    box_order : int
        1D Gauss--Legendre polynomial order per box (default 8).
    coeff_taylor : tuple or None
        Exact ``(c0, c1, q_mat)`` Taylor data at ``corner`` where
        ``q_mat = 0.5 * hess_c(corner)``. If omitted, estimated by 4th-order
        central differences.

    Returns
    -------
    CompositeField
        Composite ``BoxField ⊕ SingularField`` representation.
    """
    if peel_order not in (-1, 0, 1, 2):
        raise ValueError(
            f"peel_order must be in {{-1, 0, 1, 2}}, got {peel_order}."
        )

    x_star = np.asarray(corner, dtype=np.float64).reshape(2)
    box_mesh = (
        build_lshape_uniform_boxes_2d(n_per_unit=n_boxes_per_unit)
        if boxes is None
        else np.asarray(boxes, dtype=np.float64)
    )

    if peel_order == -1:
        c0_use = 0.0
        c1_use: np.ndarray | None = None
        q_use: np.ndarray | None = None
    else:
        if coeff_taylor is None:
            c0_all, c1_all, q_all = _estimate_taylor_2d(coeff_fn, x_star)
        else:
            c0_all, c1_all, q_all = coeff_taylor
        c0_use = float(c0_all)
        c1_use = (
            None
            if peel_order < 1 or c1_all is None
            else np.asarray(c1_all, dtype=np.float64).reshape(2)
        )
        q_use = (
            None
            if peel_order < 2 or q_all is None
            else np.asarray(q_all, dtype=np.float64).reshape(2, 2)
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
        rem_coeff = np.asarray(coeff_fn(pts), dtype=np.float64) - _peeled_poly(pts)
        return rem_coeff * np.asarray(w_fn(pts), dtype=np.float64)

    def _eval_box(targets: np.ndarray) -> np.ndarray:
        return evaluate_uniform_box_potential_2d(
            targets,
            box_mesh,
            _remainder_density,
            box_order=box_order,
        )

    box_field = BoxField(
        ndim=2,
        eval_fn=_eval_box,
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

    w_b = np.asarray(w_boundary).copy()
    dn_w_b = np.asarray(dn_w_boundary).copy()

    def _eval_sing(targets: np.ndarray) -> np.ndarray:
        return lift_polynomial_harmonic_product(
            targets,
            boundary.points,
            boundary.normals,
            boundary.weights,
            w_b,
            dn_w_b,
            corner=x_star,
            c0=c0_use,
            c1=c1_use,
            q_mat=q_use,
        )

    singular_field = SingularField(
        ndim=2,
        kind="variable_coeff_peel",
        eval_fn=_eval_sing,
        n_boundary_nodes=boundary.points.shape[0],
        description=(
            f"Polyharmonic variable-coeff peel (order={peel_order}) "
            f"on {boundary.points.shape[0]} boundary nodes"
        ),
        metadata={"peel_order": peel_order, "corner": tuple(x_star.tolist())},
    )
    return CompositeField(box_field=box_field, singular_field=singular_field)
