# SPDX-License-Identifier: MIT
"""Mechanism 2: Variable-coefficient corner peeling and uniform box integrals."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from volumential.fmm._bie_common.quadrature import (
    _composite_gl,
    barycentric_weights_1d as _barycentric_weights_1d,
    cached_leggauss,
    lagrange_1d_val_deriv,
)
from volumential.fmm.singular_lifting._core import (
    BoundaryMesh2D,
    BoxField,
    CompositeField,
    SingularField,
    _as_points,
    _polyharmonic_radial_jet_2d,
    _polyharmonic_radial_jet_3d,
    build_lshape_uniform_boxes_2d,
)


def _lagrange_interp_matrix_1d(
    src_nodes: np.ndarray, eval_nodes: np.ndarray
) -> np.ndarray:
    """Return 1D Lagrange interpolation matrix of shape ``(len(eval), len(src))``."""
    return lagrange_1d_val_deriv(src_nodes, eval_nodes)[0]


def polyharmonic_polynomial_lift_kernel(
    targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, *, corner: np.ndarray, c0: float = 0.0,
    c1: np.ndarray | None = None, q_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate kernel :math:`K(x, y)` and :math:`\\partial_{n_y} K(x, y)`."""
    ndim = boundary_points.shape[1]
    if ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D points, got ndim={ndim}.")
    x = _as_points(targets, ndim)
    y = _as_points(boundary_points, ndim)
    nv = _as_points(boundary_normals, ndim)
    xs = np.asarray(corner, dtype=np.float64).reshape(ndim)
    diff = y[None, :, :] - x[:, None, :]
    s = np.sum(diff * diff, axis=-1)
    nd, xi = np.sum(diff * nv[None, :, :], axis=-1), y - xs[None, :]
    j = (
        _polyharmonic_radial_jet_2d(s)
        if ndim == 2
        else _polyharmonic_radial_jet_3d(s)
    )
    f1, f1p, f2, f2p, f2pp, f3p, f3pp, f3ppp = (
        j["f1"], j["f1_p"], j["f2"], j["f2_p"],
        j["f2_pp"], j["f3_p"], j["f3_pp"], j["f3_ppp"],
    )
    kv, dnk = float(c0) * f1, (2.0 * float(c0)) * f1p * nd
    if c1 is not None:
        c1v = np.asarray(c1, dtype=np.float64).reshape(ndim)
        c1x, c1n, c1d = xi @ c1v, nv @ c1v, np.einsum("ijk,k->ij", diff, c1v)
        kv = kv + c1x[None, :] * f1 - 4.0 * f2p * c1d
        dnk = (
            dnk + (f1 - 4.0 * f2p) * c1n[None, :]
            + (2.0 * f1p * c1x[None, :] - 8.0 * f2pp * c1d) * nd
        )
    if q_mat is not None:
        q = np.asarray(q_mat, dtype=np.float64).reshape(ndim, ndim)
        q = 0.5 * (q + q.T)
        trq, qx = float(np.trace(q)), xi @ q
        xqx, nqx = np.sum(xi * qx, axis=-1), np.sum(nv * qx, axis=-1)
        qd = np.einsum("ijk,kl->ijl", diff, q)
        xqd = np.einsum("ijk,jk->ij", diff, qx)
        dqd = np.sum(diff * qd, axis=-1)
        nqd = np.sum(nv[None, :, :] * qd, axis=-1)
        kv = (
            kv + xqx[None, :] * f1 - 8.0 * f2p * xqd
            + trq * (16.0 * f3p - 2.0 * f2) + 32.0 * f3pp * dqd
        )
        dnk = (
            dnk + (2.0 * f1 - 8.0 * f2p) * nqx[None, :]
            + (64.0 * f3pp - 8.0 * f2p) * nqd
            + (
                2.0 * f1p * xqx[None, :] - 16.0 * f2pp * xqd
                + trq * (32.0 * f3pp - 4.0 * f2p) + 64.0 * f3ppp * dqd
            )
            * nd
        )
    return kv, dnk


def lift_polynomial_harmonic_product(
    targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *, corner: np.ndarray,
    c0: float = 0.0, c1: np.ndarray | None = None, q_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Lift :math:`\\int_\\Omega G(x-y)\\,P_2(y)\\,w(y)\\,dy` onto the boundary."""
    kv, dnk = polyharmonic_polynomial_lift_kernel(
        targets, boundary_points, boundary_normals,
        corner=corner, c0=c0, c1=c1, q_mat=q_mat,
    )
    return (
        dnk * np.asarray(w_boundary)[None, :]
        - kv * np.asarray(dn_w_boundary)[None, :]
    ) @ np.asarray(boundary_weights, dtype=np.float64)


def _estimate_taylor_2d(
    coeff_fn: Callable[[np.ndarray], np.ndarray],
    corner: np.ndarray,
    step: float = 1e-4,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate ``(c0, grad_c, 0.5 * hess_c)`` at *corner* via central stencils."""
    x0, h = np.asarray(corner, dtype=np.float64).reshape(2), float(step)
    e0, e1 = np.array([h, 0.0]), np.array([0.0, h])
    v = np.asarray(coeff_fn(np.array([
        x0, x0 + e0, x0 - e0, x0 + 2 * e0, x0 - 2 * e0,
        x0 + e1, x0 - e1, x0 + 2 * e1, x0 - 2 * e1,
        x0 + e0 + e1, x0 + e0 - e1, x0 - e0 + e1, x0 - e0 - e1,
        x0 + 2 * e0 + 2 * e1, x0 + 2 * e0 - 2 * e1,
        x0 - 2 * e0 + 2 * e1, x0 - 2 * e0 - 2 * e1,
    ], dtype=np.float64)), dtype=np.float64).reshape(-1)
    c1 = np.array([
        (-v[3] + 8 * v[1] - 8 * v[2] + v[4]) / (12 * h),
        (-v[7] + 8 * v[5] - 8 * v[6] + v[8]) / (12 * h),
    ])
    dxx = (-v[3] + 16 * v[1] - 30 * v[0] + 16 * v[2] - v[4]) / (12 * h * h)
    dyy = (-v[7] + 16 * v[5] - 30 * v[0] + 16 * v[6] - v[8]) / (12 * h * h)
    dxy = (
        4.0 * (v[9] - v[10] - v[11] + v[12]) / (4 * h * h)
        - (v[13] - v[14] - v[15] + v[16]) / (16 * h * h)
    ) / 3.0
    q = 0.5 * np.array([[dxx, dxy], [dxy, dyy]], dtype=np.float64)
    return float(v[0]), c1, q


def _duffy_box_log_integral_2d(
    target: np.ndarray, box: np.ndarray, box_coeffs: np.ndarray,
    gl_nodes: np.ndarray, *, n_u: int = 18, n_v: int = 28,
) -> float:
    """Integrate :math:`G_{2\\mathrm{D}}(x-y) I_{B,p}[f](y)` via sinh-Duffy."""
    x0, x1, y0, y1 = (float(box[k]) for k in range(4))
    tr, wtr = cached_leggauss(n_u)
    tp, wtp = 0.5 * (tr + 1.0), 0.5 * wtr
    up, dudt = tp**3, 3.0 * (tp**2)
    sr, wsr = cached_leggauss(n_v)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    cx, hx = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    cy, hy = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
    tot = 0.0
    for ei in range(4):
        p1, p2 = corners[ei], corners[(ei + 1) % 4]
        e = p2 - p1
        th = e / float(np.linalg.norm(e))
        nh = np.array([th[1], -th[0]], dtype=np.float64)
        dp = float(np.dot(p1 - target, nh))
        if dp < 1e-15:
            continue
        s1 = math.asinh(float(np.dot(p1 - target, th)) / dp)
        s2 = math.asinh(float(np.dot(p2 - target, th)) / dp)
        sig, wsig = 0.5 * (s2 - s1) * sr + 0.5 * (s1 + s2), 0.5 * (s2 - s1) * wsr
        ds = dp * np.cosh(sig)
        dirs = dp * nh[None, :] + (dp * np.sinh(sig))[:, None] * th[None, :]
        yp = target[None, None, :] + up[:, None, None] * dirs[None, :, :]
        mx = _lagrange_interp_matrix_1d(gl_nodes, ((yp[..., 0] - cx) / hx).ravel())
        my = _lagrange_interp_matrix_1d(gl_nodes, ((yp[..., 1] - cy) / hy).ravel())
        fi = np.sum((mx @ box_coeffs) * my, axis=-1).reshape(n_u, n_v)
        g = (1.0 / (2.0 * np.pi)) * np.log(up[:, None] * ds[None, :])
        tot += float(np.sum(
            g * fi * (dp * (up * dudt)[:, None] * ds[None, :])
            * wtp[:, None] * wsig[None, :]
        ))
    return tot


def _sinh_box_log_integral_2d(
    target: np.ndarray, box: np.ndarray, box_coeffs: np.ndarray,
    gl_nodes: np.ndarray, *, n_pts: int = 24,
) -> float:
    """Integrate :math:`G_{2\\mathrm{D}}(x-y) I_{B,p}[f](y)` for near targets."""
    x0, x1, y0, y1 = (float(box[k]) for k in range(4))
    tx, ty = float(target[0]), float(target[1])
    db = max(
        math.hypot(max(x0 - tx, 0.0, tx - x1), max(y0 - ty, 0.0, ty - y1)), 1e-12
    )

    def _s1(a: float, b: float, ct: float) -> tuple[np.ndarray, np.ndarray]:
        if a < ct < b:
            p1, w1 = _s1(a, ct, ct)
            p2, w2 = _s1(ct, b, ct)
            return np.concatenate([p1, p2]), np.concatenate([w1, w2])
        s1, s2 = math.asinh((a - ct) / db), math.asinh((b - ct) / db)
        sr, wsr = cached_leggauss(max(n_pts, math.ceil(2.5 * abs(s2 - s1))))
        sig, wsig = 0.5 * (s2 - s1) * sr + 0.5 * (s1 + s2), 0.5 * (s2 - s1) * wsr
        return ct + db * np.sinh(sig), db * np.cosh(sig) * wsig

    sx, wx = _s1(x0, x1, tx)
    sy, wy = _s1(y0, y1, ty)
    mx = _lagrange_interp_matrix_1d(
        gl_nodes, (sx - 0.5 * (x0 + x1)) / (0.5 * (x1 - x0))
    )
    my = _lagrange_interp_matrix_1d(
        gl_nodes, (sy - 0.5 * (y0 + y1)) / (0.5 * (y1 - y0))
    )
    gs = (1.0 / (2.0 * np.pi)) * np.log(np.hypot(sx[:, None] - tx, sy[None, :] - ty))
    return float(np.sum(gs * (mx @ box_coeffs @ my.T) * wx[:, None] * wy[None, :]))


def evaluate_uniform_box_potential_2d(
    targets: np.ndarray, boxes: np.ndarray,
    density_fn: Callable[[np.ndarray], np.ndarray], *,
    box_order: int = 8, near_subdiv: int = 4, duffy_order: int = 18,
) -> np.ndarray:
    """Evaluate 2D Laplace volume potential on a uniform ungraded box mesh."""
    tgts, ba = _as_points(targets, 2), np.asarray(boxes, dtype=np.float64)
    if ba.ndim != 2 or ba.shape[1] != 4:
        raise ValueError(f"Expected boxes of shape (n_boxes, 4), got {ba.shape}.")
    gx, gw = cached_leggauss(box_order)
    nb = ba.shape[0]
    cx, cy = 0.5 * (ba[:, 0] + ba[:, 1]), 0.5 * (ba[:, 2] + ba[:, 3])
    hx, hy = 0.5 * (ba[:, 1] - ba[:, 0]), 0.5 * (ba[:, 3] - ba[:, 2])
    grx = np.broadcast_to(
        (cx[:, None] + hx[:, None] * gx[None, :])[:, :, None],
        (nb, box_order, box_order),
    )
    gry = np.broadcast_to(
        (cy[:, None] + hy[:, None] * gx[None, :])[:, None, :],
        (nb, box_order, box_order),
    )
    bvals = np.asarray(
        density_fn(np.stack([grx, gry], axis=-1).reshape(-1, 2)), dtype=np.float64
    ).reshape(nb, box_order, box_order)
    bwts = (hx * hy)[:, None, None] * gw[None, :, None] * gw[None, None, :]
    sxi, swi = _composite_gl(
        np.linspace(-1.0, 1.0, near_subdiv + 1), max(box_order + 6, 14)
    )
    s_int = _lagrange_interp_matrix_1d(gx, sxi)
    out = np.zeros(tgts.shape[0], dtype=np.float64)
    bh = np.maximum(ba[:, 1] - ba[:, 0], ba[:, 3] - ba[:, 2])
    for ti, tgt in enumerate(tgts):
        near = np.maximum(np.abs(tgt[0] - cx), np.abs(tgt[1] - cy)) < 2.2 * bh
        fi = np.where(~near)[0]
        if fi.size:
            df = np.stack([grx[fi], gry[fi]], axis=-1) - tgt[None, None, None, :]
            out[ti] += float(np.sum(
                (1.0 / (2.0 * np.pi))
                * np.log(np.sqrt(np.sum(df * df, axis=-1)))
                * bvals[fi] * bwts[fi]
            ))
        for bi in np.where(near)[0]:
            b = ba[bi]
            if (
                b[0] - 1e-12 <= tgt[0] <= b[1] + 1e-12
                and b[2] - 1e-12 <= tgt[1] <= b[3] + 1e-12
            ):
                out[ti] += _duffy_box_log_integral_2d(
                    tgt, b, bvals[bi], gx, n_u=duffy_order, n_v=duffy_order + 10
                )
            elif (
                math.hypot(
                    max(b[0] - tgt[0], 0.0, tgt[0] - b[1]),
                    max(b[2] - tgt[1], 0.0, tgt[1] - b[3]),
                )
                < 0.25 * bh[bi]
            ):
                out[ti] += _sinh_box_log_integral_2d(
                    tgt, b, bvals[bi], gx, n_pts=max(duffy_order + 8, 26)
                )
            else:
                fs = s_int @ bvals[bi] @ s_int.T
                sx, sy = cx[bi] + hx[bi] * sxi, cy[bi] + hy[bi] * sxi
                gs = (1.0 / (2.0 * np.pi)) * np.log(
                    np.hypot(sx[:, None] - tgt[0], sy[None, :] - tgt[1])
                )
                out[ti] += float(np.sum(
                    gs * fs * ((hx[bi] * hy[bi]) * swi[:, None] * swi[None, :])
                ))
    return out


def compute_box_l2_approximation_error_2d(
    boxes: np.ndarray, density_fn: Callable[[np.ndarray], np.ndarray], *,
    box_order: int = 8, ref_order: int = 20,
) -> float:
    """Measure the :math:`L^2` box-interpolation error of *density_fn*."""
    gx, _ = cached_leggauss(box_order)
    rx, rw = cached_leggauss(ref_order)
    ip, esq = _lagrange_interp_matrix_1d(gx, rx), 0.0
    for b in np.asarray(boxes, dtype=np.float64):
        cx, cy = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])
        hx, hy = 0.5 * (b[1] - b[0]), 0.5 * (b[3] - b[2])
        g1, g2 = np.meshgrid(cx + hx * gx, cy + hy * gx, indexing="ij")
        fb = np.asarray(
            density_fn(np.column_stack([g1.ravel(), g2.ravel()])), dtype=np.float64
        ).reshape(box_order, box_order)
        r1, r2 = np.meshgrid(cx + hx * rx, cy + hy * rx, indexing="ij")
        fr = np.asarray(
            density_fn(np.column_stack([r1.ravel(), r2.ravel()])), dtype=np.float64
        ).reshape(ref_order, ref_order)
        esq += float(np.sum(
            ((fr - ip @ fb @ ip.T) ** 2) * ((hx * hy) * rw[:, None] * rw[None, :])
        ))
    return float(np.sqrt(esq))


def peel_variable_coeff_corner(
    boundary: BoundaryMesh2D, w_boundary: np.ndarray, dn_w_boundary: np.ndarray,
    coeff_fn: Callable[[np.ndarray], np.ndarray],
    w_fn: Callable[[np.ndarray], np.ndarray], *,
    corner: tuple[float, float] = (0.0, 0.0), peel_order: int = 2,
    boxes: np.ndarray | None = None, n_boxes_per_unit: int = 8,
    box_order: int = 8,
    coeff_taylor: tuple[float, np.ndarray | None, np.ndarray | None] | None = None,
) -> CompositeField:
    """Build a :class:`CompositeField` for a variable-coefficient corner product."""
    if peel_order not in (-1, 0, 1, 2):
        raise ValueError(f"peel_order must be in {{-1, 0, 1, 2}}, got {peel_order}.")
    xs = np.asarray(corner, dtype=np.float64).reshape(2)
    bm = (
        build_lshape_uniform_boxes_2d(n_per_unit=n_boxes_per_unit)
        if boxes is None
        else np.asarray(boxes, dtype=np.float64)
    )
    if peel_order == -1:
        c0u, c1u, qu = 0.0, None, None
    else:
        c0a, c1a, qa = (
            _estimate_taylor_2d(coeff_fn, xs)
            if coeff_taylor is None
            else coeff_taylor
        )
        c0u = float(c0a)
        c1u = (
            None
            if (peel_order < 1 or c1a is None)
            else np.asarray(c1a, dtype=np.float64).reshape(2)
        )
        qu = (
            None
            if (peel_order < 2 or qa is None)
            else np.asarray(qa, dtype=np.float64).reshape(2, 2)
        )

    def _peeled(pts: np.ndarray) -> np.ndarray:
        if peel_order == -1:
            return np.zeros(pts.shape[0], dtype=np.float64)
        xi = pts - xs[None, :]
        val = np.full(pts.shape[0], c0u, dtype=np.float64)
        if c1u is not None:
            val = val + xi @ c1u
        if qu is not None:
            val = val + np.einsum("ij,jk,ik->i", xi, qu, xi)
        return val

    def _rem(pts: np.ndarray) -> np.ndarray:
        return (
            np.asarray(coeff_fn(pts), dtype=np.float64) - _peeled(pts)
        ) * np.asarray(w_fn(pts), dtype=np.float64)

    bf = BoxField(
        2,
        lambda t: evaluate_uniform_box_potential_2d(
            t, bm, _rem, box_order=box_order
        ),
        bm.shape[0], box_order,
        f"Uniform box remainder (peel_order={peel_order}, "
        f"n_boxes={bm.shape[0]}, p={box_order})",
        {"peel_order": peel_order, "remainder_density_fn": _rem},
    )
    if peel_order == -1:
        return CompositeField(box_field=bf, singular_field=None)
    wb, dnw = np.asarray(w_boundary).copy(), np.asarray(dn_w_boundary).copy()
    sf = SingularField(
        2, "variable_coeff_peel",
        lambda t: lift_polynomial_harmonic_product(
            t, boundary.points, boundary.normals, boundary.weights, wb, dnw,
            corner=xs, c0=c0u, c1=c1u, q_mat=qu,
        ),
        boundary.points.shape[0],
        f"Polyharmonic variable-coeff peel (order={peel_order}) "
        f"on {boundary.points.shape[0]} boundary nodes",
        {"peel_order": peel_order, "corner": tuple(xs.tolist())},
    )
    return CompositeField(box_field=bf, singular_field=sf)


__all__ = [
    "_barycentric_weights_1d",
    "_duffy_box_log_integral_2d",
    "_estimate_taylor_2d",
    "_lagrange_interp_matrix_1d",
    "_sinh_box_log_integral_2d",
    "compute_box_l2_approximation_error_2d",
    "evaluate_uniform_box_potential_2d",
    "lift_polynomial_harmonic_product",
    "peel_variable_coeff_corner",
    "polyharmonic_polynomial_lift_kernel",
]
