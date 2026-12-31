# SPDX-License-Identifier: MIT
"""3D cut-cell clipped-face, near-singular plain-face, and curved-cap quadrature."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from volumential.fmm._cutcell_core.basis import _cached_leggauss
from volumential.fmm._cutcell_core.sinh_duffy import (
    _assemble_3d_points,
    _duffy_rect_quadrature,
    _sinh_1d_bucketed,
    _sinh_1d_composite_scalar,
    _solve_1d_root_indexed,
)
from volumential.fmm.cutcell_high_order_bvp._quad_2d import (
    _quad_2d_implicit_domain,
)
from volumential.fmm.cutcell_high_order_bvp.closest_point import (
    _closest_point_on_surface,
)
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D


def _face_quadrature(
    box_min: np.ndarray,
    box_max: np.ndarray,
    axis: int,
    side: int,
    domain: SmoothDomain3D,
    region_sign: float,
    ng: int,
    *,
    target: np.ndarray | None = None,
    sinh_n_per: int = 14,
    max_depth_2d: int = 6,
    hit_max_depth: list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on one clipped box face ``region_sign * phi >= 0``.

    When ``target`` is provided and close to the face, activates 2D separable
    composite-sinh quadrature directly on the curved clipped trapezoids.
    """
    other = [d for d in range(3) if d != axis]
    face_coord = float(box_min[axis] if side < 0 else box_max[axis])
    u0, u1 = float(box_min[other[0]]), float(box_max[other[0]])
    v0, v1 = float(box_min[other[1]]), float(box_max[other[1]])

    sinh_center: tuple[float, float, float] | None = None
    if target is not None:
        u_t = float(target[other[0]])
        v_t = float(target[other[1]])
        d_p = abs(float(target[axis]) - face_coord)
        du = max(u0 - u_t, 0.0, u_t - u1)
        dv = max(v0 - v_t, 0.0, v_t - v1)
        dist = math.sqrt(du * du + dv * dv + d_p * d_p)
        diam = math.hypot(u1 - u0, v1 - v0)
        if dist < 1.6 * diam:
            sinh_center = (u_t, v_t, d_p)

    def psi_fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return region_sign * domain.phi(_assemble_3d_points(axis, face_coord, u, v))

    def psi_grad(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = region_sign * domain.grad_phi(
            _assemble_3d_points(axis, face_coord, u, v)
        )
        return g[:, other[0]], g[:, other[1]]

    uq, vq, wq = _quad_2d_implicit_domain(
        [(psi_fn, psi_grad)],
        u0,
        u1,
        v0,
        v1,
        ng=ng,
        sinh_center=sinh_center,
        sinh_n_per=sinh_n_per,
        max_depth=max_depth_2d,
        hit_max_depth=hit_max_depth,
    )
    if len(wq) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    pts = _assemble_3d_points(axis, face_coord, uq, vq)
    nrm = np.zeros_like(pts)
    nrm[:, axis] = float(side)
    return pts, nrm, wq


def _plain_face_quadrature_near(
    target: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    axis: int,
    side: int,
    ng: int,
    *,
    sinh_n_per: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance-adaptive composite-sinh / Duffy rule on an unclipped box face."""
    other = [d for d in range(3) if d != axis]
    face_coord = float(box_min[axis] if side < 0 else box_max[axis])
    u0, u1 = float(box_min[other[0]]), float(box_max[other[0]])
    v0, v1 = float(box_min[other[1]]), float(box_max[other[1]])

    u_t = float(target[other[0]])
    v_t = float(target[other[1]])
    d_p = abs(float(target[axis]) - face_coord)
    du = max(u0 - u_t, 0.0, u_t - u1)
    dv = max(v0 - v_t, 0.0, v_t - v1)
    dist = math.sqrt(du * du + dv * dv + d_p * d_p)
    diam = math.hypot(u1 - u0, v1 - v0)

    if dist >= 1.25 * diam:
        t, w = _cached_leggauss(ng)
        ug = 0.5 * (u1 - u0) * t + 0.5 * (u0 + u1)
        wu = 0.5 * (u1 - u0) * w
        vg = 0.5 * (v1 - v0) * t + 0.5 * (v0 + v1)
        wv = 0.5 * (v1 - v0) * w
        uu, vv = np.meshgrid(ug, vg, indexing="ij")
        pts = _assemble_3d_points(axis, face_coord, uu.ravel(), vv.ravel())
        nrm = np.zeros_like(pts)
        nrm[:, axis] = float(side)
        return pts, nrm, np.outer(wu, wv).ravel()

    # Exact 4-triangle Duffy when target lies directly on the face (d_p ~ 0)!
    if d_p < 1e-8 * diam and du == 0.0 and dv == 0.0:
        uq, vq, wq = _duffy_rect_quadrature(
            u0, u1, v0, v1, u_t, v_t, n_duffy=sinh_n_per
        )
        pts = _assemble_3d_points(axis, face_coord, uq, vq)
        nrm = np.zeros_like(pts)
        nrm[:, axis] = float(side)
        return pts, nrm, wq

    delta_u = max(math.hypot(dv, d_p), 0.5 * du, 1e-12 * diam)
    ug, wu = _sinh_1d_composite_scalar(
        u0, u1, u_t, delta_u, n_per=sinh_n_per, ds_max=2.4
    )
    dv_arr = np.hypot(ug - u_t, d_p)
    r_idx, vg, wv = _sinh_1d_bucketed(
        np.full(len(ug), v0),
        np.full(len(ug), v1),
        v_t,
        dv_arr,
        n_per=sinh_n_per,
        ds_max=2.4,
    )
    pts = _assemble_3d_points(axis, face_coord, ug[r_idx], vg)
    nrm = np.zeros_like(pts)
    nrm[:, axis] = float(side)
    return pts, nrm, wu[r_idx] * wv


def _curved_cap_quadrature(
    box_min: np.ndarray,
    box_max: np.ndarray,
    domain: SmoothDomain3D,
    ng: int,
    *,
    target: np.ndarray | None = None,
    sinh_n_per: int = 14,
    depth: int = 0,
    max_depth: int = 4,
    max_depth_2d: int = 6,
    root_max: np.ndarray | None = None,
    unresolved_out: (
        list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ]
        | None
    ) = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on curved surface cap ``partial Omega cap K``.

    Returns ``(points, outward_normals, surface_weights)``. When ``target`` is
    given and close to the cap, centers a 2D separable composite-sinh map at the
    closest boundary point ``(u*, v*)`` on the height-function base domain.
    """
    r_max = box_max if root_max is None else root_max
    g1 = [np.linspace(box_min[d], box_max[d], 4) for d in range(3)]
    gx, gy, gz = np.meshgrid(g1[0], g1[1], g1[2], indexing="ij")
    sample_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    vals = domain.phi(sample_pts)
    grads = domain.grad_phi(sample_pts)
    gnorm = np.linalg.norm(grads, axis=1)
    step = 0.5 * float(np.linalg.norm(box_max - box_min)) / 3.0
    val_max = float(np.max(np.abs(vals)))
    gmax_s = float(np.max(gnorm))
    margin = 1.6 * gmax_s * step + 1e-14 * max(val_max, gmax_s * step)

    if np.all(vals > margin) or np.all(vals < -margin):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

    best_axis = -1
    best_score = -1.0
    for ax in range(3):
        ga = grads[:, ax]
        if np.all(ga > 0.0) or np.all(ga < 0.0):
            score = float(np.min(np.abs(ga)) / (gmax_s + 1e-300))
            if score > best_score:
                best_score = score
                best_axis = ax

    needs_split = best_axis < 0 or best_score < 0.25
    if needs_split and depth < max_depth:
        mid = 0.5 * (box_min + box_max)
        p_all, n_all, w_all = [], [], []
        for ix in range(2):
            for iy in range(2):
                for iz in range(2):
                    lo = np.array(
                        [
                            box_min[0] if ix == 0 else mid[0],
                            box_min[1] if iy == 0 else mid[1],
                            box_min[2] if iz == 0 else mid[2],
                        ],
                        dtype=np.float64,
                    )
                    hi = np.array(
                        [
                            mid[0] if ix == 0 else box_max[0],
                            mid[1] if iy == 0 else box_max[1],
                            mid[2] if iz == 0 else box_max[2],
                        ],
                        dtype=np.float64,
                    )
                    pq, nq, wq = _curved_cap_quadrature(
                        lo,
                        hi,
                        domain,
                        ng,
                        target=target,
                        sinh_n_per=sinh_n_per,
                        depth=depth + 1,
                        max_depth=max_depth,
                        max_depth_2d=max_depth_2d,
                        root_max=r_max,
                        unresolved_out=unresolved_out,
                    )
                    if len(wq) > 0:
                        p_all.append(pq)
                        n_all.append(nq)
                        w_all.append(wq)
        if not w_all:
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
        return np.vstack(p_all), np.vstack(n_all), np.concatenate(w_all)

    if best_axis < 0:
        best_axis = int(np.argmax(np.mean(np.abs(grads), axis=0)))

    inc = float(np.mean(grads[:, best_axis])) > 0.0
    other = [d for d in range(3) if d != best_axis]
    w0, w1 = float(box_min[best_axis]), float(box_max[best_axis])
    u0, u1 = float(box_min[other[0]]), float(box_max[other[0]])
    v0, v1 = float(box_min[other[1]]), float(box_max[other[1]])

    sgn_lo = -1.0 if inc else 1.0
    sgn_hi = 1.0 if inc else -1.0
    r_max_ax = float(r_max[best_axis])
    is_internal_hi = w1 < r_max_ax - 1e-14 * max(w1 - w0, abs(w1), abs(r_max_ax))
    hi_eps = 1e-13 * (w1 - w0) if is_internal_hi else 0.0

    def psi_lo(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return sgn_lo * domain.phi(_assemble_3d_points(best_axis, w0, u, v))

    def grad_lo(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = sgn_lo * domain.grad_phi(_assemble_3d_points(best_axis, w0, u, v))
        return g[:, other[0]], g[:, other[1]]

    def psi_hi(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return sgn_hi * domain.phi(_assemble_3d_points(best_axis, w1 - hi_eps, u, v))

    def grad_hi(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = sgn_hi * domain.grad_phi(
            _assemble_3d_points(best_axis, w1 - hi_eps, u, v)
        )
        return g[:, other[0]], g[:, other[1]]

    sinh_center: tuple[float, float, float] | None = None
    if target is not None:
        d_box = float(
            np.linalg.norm(
                np.maximum(np.maximum(box_min - target, 0.0), target - box_max)
            )
        )
        diam_box = float(np.linalg.norm(box_max - box_min))
        if d_box < 1.6 * diam_box:
            y_star, d_surf = _closest_point_on_surface(
                target, domain, box_min, box_max
            )
            # Metric tilt factor: du_scale ~ d_surf / sec(tilt) = d_surf * |n_w|
            g_y = domain.grad_phi(y_star[None, :])[0]
            g_ym = max(float(np.linalg.norm(g_y)), 1e-30)
            cos_tilt = max(abs(float(g_y[best_axis])) / g_ym, 0.25)
            # Include box distance so neighboring cut boxes avoid 1e-11*h clustering
            d_eff_cap = max(d_surf * cos_tilt, 0.5 * d_box, 1e-12 * diam_box)
            sinh_center = (
                float(y_star[other[0]]),
                float(y_star[other[1]]),
                d_eff_cap,
            )

    uq, vq, wq = _quad_2d_implicit_domain(
        [(psi_lo, grad_lo), (psi_hi, grad_hi)],
        u0,
        u1,
        v0,
        v1,
        ng=ng,
        sinh_center=sinh_center,
        sinh_n_per=sinh_n_per,
        max_depth=max_depth_2d,
    )
    if len(wq) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

    w_root = _solve_1d_root_indexed(
        lambda idx_s, ww: domain.phi(
            _assemble_3d_points(best_axis, ww, uq[idx_s], vq[idx_s])
        ),
        lambda idx_s, ww: domain.grad_phi(
            _assemble_3d_points(best_axis, ww, uq[idx_s], vq[idx_s])
        )[:, best_axis],
        np.full(len(uq), w0),
        np.full(len(uq), w1),
    )
    if is_internal_hi:
        keep = w_root < w1 - 1e-13 * (w1 - w0)
        if not np.any(keep):
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
        uq, vq, wq, w_root = uq[keep], vq[keep], wq[keep], w_root[keep]

    pts = _assemble_3d_points(best_axis, w_root, uq, vq)
    g_surf = domain.grad_phi(pts)
    g_mag = np.linalg.norm(g_surf, axis=1)
    nrm = g_surf / np.maximum(g_mag[:, None], 1e-300)
    surf_w = wq * (g_mag / np.maximum(np.abs(g_surf[:, best_axis]), 1e-300))
    if needs_split and unresolved_out is not None:
        unresolved_out.append(
            (box_min.copy(), box_max.copy(), pts, nrm, surf_w)
        )
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    return pts, nrm, surf_w


@dataclass(frozen=True)
class CutCellBoundaryQuadrature:
    """High-order surface quadrature for both ``partial K_in`` and ``partial K_ext``.

    Volume fraction ``theta`` and interior/exterior centroids are computed
    directly from the boundary quadrature via Gauss's divergence theorem with
    zero 3D volume quadrature overhead.

    Args:
        box_center: Center ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        in_face_points: Clipped interior face nodes ``partial K cap Omega``.
        in_face_normals: Outward box normals on interior faces.
        in_face_weights: Quadrature weights on interior faces.
        ext_face_points: Clipped exterior face nodes ``partial K cap Omega^c``.
        ext_face_normals: Outward box normals on exterior faces.
        ext_face_weights: Quadrature weights on exterior faces.
        cap_points: Curved surface cap nodes ``partial Omega cap K``.
        cap_normals: Outward domain unit normals ``n_Omega`` on the cap.
        cap_weights: Surface quadrature weights on the cap.
        volume_fraction: Interior volume fraction ``theta_K = |K_in| / h^3``.
        interior_centroid: Centroid ``c_in`` of ``K_in``.
        exterior_centroid: Centroid ``c_ext`` of ``K_ext``.
        mean_normal: Area-weighted mean outward normal on ``partial Omega cap K``.
        in_faces_by_side: Per-face list of ``(axis, side, pts, nrm, wts)`` for
            fast selective near-face refinement.
        ext_faces_by_side: Per-face list of ``(axis, side, pts, nrm, wts)`` for
            exterior clipped faces.
        divergence_defect: Dimensionless Gauss divergence closure error
            ``||sum(w * n)|| / h^2`` over ``partial K_in``.
    """

    box_center: np.ndarray
    box_width: float
    in_face_points: np.ndarray
    in_face_normals: np.ndarray
    in_face_weights: np.ndarray
    ext_face_points: np.ndarray
    ext_face_normals: np.ndarray
    ext_face_weights: np.ndarray
    cap_points: np.ndarray
    cap_normals: np.ndarray
    cap_weights: np.ndarray
    volume_fraction: float
    interior_centroid: np.ndarray
    exterior_centroid: np.ndarray
    mean_normal: np.ndarray
    in_faces_by_side: tuple[
        tuple[int, int, np.ndarray, np.ndarray, np.ndarray], ...
    ] = ()
    ext_faces_by_side: tuple[
        tuple[int, int, np.ndarray, np.ndarray, np.ndarray], ...
    ] = ()
    divergence_defect: float = 0.0


def build_cutcell_boundary_quadrature(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    *,
    quad_order: int = 10,
    face_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    warn_on_defect: bool = True,
) -> CutCellBoundaryQuadrature:
    """Build boundary quadrature for ``partial K_in`` and ``partial K_ext``.

    Uses Gauss's divergence theorem on ``partial K_in`` to obtain exact
    high-order volume fraction ``theta`` and centroids ``c_in``, ``c_ext``
    without building a 3D cut-cell volume rule.

    Args:
        box_center: Center coordinates ``(3,)`` of box ``K``.
        box_width: Side length ``h`` of box ``K``.
        domain: Smooth 3D domain.
        quad_order: Default 1D Gauss-Legendre order per smooth subpanel.
        face_quad_order: Optional override for clipped planar face order.
        cap_quad_order: Optional override for curved surface cap order.
        warn_on_defect: When ``True`` (default), emit a :class:`UserWarning`
            if the normalized Gauss divergence closure defect remains above
            ``1e-9`` after retry.

    Returns:
        A :class:`CutCellBoundaryQuadrature`.
    """
    c = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    bmin = c - 0.5 * h
    bmax = c + 0.5 * h
    ng_face = (
        int(face_quad_order) if face_quad_order is not None else int(quad_order)
    )
    ng_cap = int(cap_quad_order) if cap_quad_order is not None else int(quad_order)

    def _assemble_faces(
        nf_ord: int, md_2d: int, *, include_ext: bool = True
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
        list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
        bool,
    ]:
        in_p, in_n, in_w = [], [], []
        ex_p, ex_n, ex_w = [], [], []
        in_fl: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        ex_fl: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        hit_flag = [False]
        for axis in range(3):
            for side in (-1, 1):
                pi, ni, wi = _face_quadrature(
                    bmin,
                    bmax,
                    axis,
                    side,
                    domain,
                    -1.0,
                    nf_ord,
                    max_depth_2d=md_2d,
                    hit_max_depth=hit_flag,
                )
                if len(wi) > 0:
                    in_p.append(pi)
                    in_n.append(ni)
                    in_w.append(wi)
                    in_fl.append((axis, side, pi, ni, wi))
                if include_ext:
                    pe, ne, we = _face_quadrature(
                        bmin,
                        bmax,
                        axis,
                        side,
                        domain,
                        +1.0,
                        nf_ord,
                        max_depth_2d=md_2d,
                    )
                    if len(we) > 0:
                        ex_p.append(pe)
                        ex_n.append(ne)
                        ex_w.append(we)
                        ex_fl.append((axis, side, pe, ne, we))

        ip = np.vstack(in_p) if in_p else np.empty((0, 3), dtype=np.float64)
        inn = np.vstack(in_n) if in_n else np.empty((0, 3), dtype=np.float64)
        iw = np.concatenate(in_w) if in_w else np.empty(0, dtype=np.float64)
        ep = np.vstack(ex_p) if ex_p else np.empty((0, 3), dtype=np.float64)
        en = np.vstack(ex_n) if ex_n else np.empty((0, 3), dtype=np.float64)
        ew = np.concatenate(ex_w) if ex_w else np.empty(0, dtype=np.float64)
        return ip, inn, iw, ep, en, ew, in_fl, ex_fl, hit_flag[0]

    def _calc_div_defect(
        iw: np.ndarray, inn: np.ndarray, cw: np.ndarray, cn: np.ndarray
    ) -> float:
        s_div = np.zeros(3, dtype=np.float64)
        if len(iw) > 0:
            s_div += np.sum(iw[:, None] * inn, axis=0)
        if len(cw) > 0:
            s_div += np.sum(cw[:, None] * cn, axis=0)
        return float(np.linalg.norm(s_div) / max(h * h, 1e-300))

    (
        in_pts,
        in_nrm,
        in_wts,
        ex_pts,
        ex_nrm,
        ex_wts,
        in_faces_list,
        ext_faces_list,
        face_hit_depth,
    ) = _assemble_faces(ng_face, 6, include_ext=True)

    unresolved_leaves: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    cap_res_p, cap_res_n, cap_res_w = _curved_cap_quadrature(
        bmin,
        bmax,
        domain,
        ng_cap,
        max_depth=4,
        max_depth_2d=6,
        unresolved_out=unresolved_leaves,
    )
    if unresolved_leaves:
        p_parts = ([cap_res_p] if len(cap_res_w) > 0 else []) + [
            item[2] for item in unresolved_leaves
        ]
        n_parts = ([cap_res_n] if len(cap_res_w) > 0 else []) + [
            item[3] for item in unresolved_leaves
        ]
        w_parts = ([cap_res_w] if len(cap_res_w) > 0 else []) + [
            item[4] for item in unresolved_leaves
        ]
        cap_pts = np.vstack(p_parts)
        cap_nrm = np.vstack(n_parts)
        cap_wts = np.concatenate(w_parts)
    else:
        cap_pts, cap_nrm, cap_wts = cap_res_p, cap_res_n, cap_res_w

    div_defect = _calc_div_defect(in_wts, in_nrm, cap_wts, cap_nrm)

    # Free per-box Gauss divergence closure check: first refine only the
    # unresolved 3D cap leaves (avoiding redundant work on already-resolved
    # faces and cap sub-boxes); cap retry point budget on severely under-
    # resolved coarse boxes (where pass 1 already exceeds the point budget)
    # and fall back to bumping order/depth only when low base order or
    # unresolved 2D faces caused the defect.
    closure_tol = 1e-9
    pass1_pts = len(in_wts) + len(cap_wts)
    retry_pts_budget = 160_000
    retry_order_budget = 80_000
    retry_leaf_budget = 24
    if (
        div_defect > closure_tol
        and pass1_pts <= retry_pts_budget
        and len(unresolved_leaves) <= retry_leaf_budget
    ):
        if (
            unresolved_leaves
            and ng_cap >= 16
            and ng_face >= 16
            and not face_hit_depth
        ):
            ref_p = [cap_res_p] if len(cap_res_w) > 0 else []
            ref_n = [cap_res_n] if len(cap_res_w) > 0 else []
            ref_w = [cap_res_w] if len(cap_res_w) > 0 else []
            for lo_l, hi_l, _, _, _ in unresolved_leaves:
                pq, nq, wq = _curved_cap_quadrature(
                    lo_l,
                    hi_l,
                    domain,
                    ng_cap,
                    max_depth=1,
                    max_depth_2d=8,
                    root_max=bmax,
                )
                if len(wq) > 0:
                    ref_p.append(pq)
                    ref_n.append(nq)
                    ref_w.append(wq)
            cand_cp = (
                np.vstack(ref_p) if ref_p else np.empty((0, 3), dtype=np.float64)
            )
            cand_cn = (
                np.vstack(ref_n) if ref_n else np.empty((0, 3), dtype=np.float64)
            )
            cand_cw = (
                np.concatenate(ref_w) if ref_w else np.empty(0, dtype=np.float64)
            )
            cand_def = _calc_div_defect(in_wts, in_nrm, cand_cw, cand_cn)
            if cand_def < div_defect:
                cap_pts, cap_nrm, cap_wts = cand_cp, cand_cn, cand_cw
                div_defect = cand_def
        if div_defect > closure_tol and (
            ng_face < 16
            or ng_cap < 16
            or face_hit_depth
            or pass1_pts <= retry_order_budget
        ):
            bump_order = (
                ng_face < 16
                or ng_cap < 16
                or pass1_pts <= retry_order_budget
            )
            retry_nf = max(ng_face + 8, 20) if bump_order else ng_face
            retry_nc = max(ng_cap + 8, 20) if bump_order else ng_cap
            retry_md_2d = 10 if (face_hit_depth or unresolved_leaves) else 6
            retry_md_3d = 5 if unresolved_leaves else 4
            need_face_retry = face_hit_depth or (retry_nf != ng_face)
            if need_face_retry:
                c_ip, c_inn, c_iw, _, _, _, c_ifl, _, _ = _assemble_faces(
                    retry_nf, retry_md_2d, include_ext=False
                )
            else:
                c_ip, c_inn, c_iw, c_ifl = (
                    in_pts,
                    in_nrm,
                    in_wts,
                    in_faces_list,
                )
            c_cp, c_cn, c_cw = _curved_cap_quadrature(
                bmin,
                bmax,
                domain,
                retry_nc,
                max_depth=retry_md_3d,
                max_depth_2d=retry_md_2d,
            )
            cand_def = _calc_div_defect(c_iw, c_inn, c_cw, c_cn)
            if cand_def < div_defect:
                in_pts, in_nrm, in_wts, in_faces_list = c_ip, c_inn, c_iw, c_ifl
                cap_pts, cap_nrm, cap_wts = c_cp, c_cn, c_cw
                div_defect = cand_def
                if need_face_retry:
                    ex_p2, ex_n2, ex_w2 = [], [], []
                    ex_fl2: list[
                        tuple[int, int, np.ndarray, np.ndarray, np.ndarray]
                    ] = []
                    for axis in range(3):
                        for side in (-1, 1):
                            pe, ne, we = _face_quadrature(
                                bmin,
                                bmax,
                                axis,
                                side,
                                domain,
                                +1.0,
                                retry_nf,
                                max_depth_2d=retry_md_2d,
                            )
                            if len(we) > 0:
                                ex_p2.append(pe)
                                ex_n2.append(ne)
                                ex_w2.append(we)
                                ex_fl2.append((axis, side, pe, ne, we))
                    ex_pts = (
                        np.vstack(ex_p2)
                        if ex_p2
                        else np.empty((0, 3), dtype=np.float64)
                    )
                    ex_nrm = (
                        np.vstack(ex_n2)
                        if ex_n2
                        else np.empty((0, 3), dtype=np.float64)
                    )
                    ex_wts = (
                        np.concatenate(ex_w2)
                        if ex_w2
                        else np.empty(0, dtype=np.float64)
                    )
                    ext_faces_list = ex_fl2
    if warn_on_defect and div_defect > closure_tol:
        warnings.warn(
            f"Cut-cell boundary quadrature closure defect "
            f"divergence_defect={div_defect:.2e} exceeds {closure_tol:.1e} "
            f"after retry on box center {tuple(round(float(v), 4) for v in c)} "
            f"(h={h:.4g}); refine the grid or increase quad_order.",
            UserWarning,
            stacklevel=2,
        )

    # Exact volume and centroid via Divergence Theorem on partial K_in:
    # Vol = (1/3) int_{dK_in} (y - c) . n dS
    # int_{K_in} (y_k - c_k) dy = (1/2) int_{dK_in} (y_k - c_k)^2 n_k dS
    vol_box = h**3
    if len(in_wts) + len(cap_wts) > 0:
        b_pts = (
            np.vstack([in_pts, cap_pts])
            if (len(in_wts) > 0 and len(cap_wts) > 0)
            else (in_pts if len(in_wts) > 0 else cap_pts)
        )
        b_nrm = (
            np.vstack([in_nrm, cap_nrm])
            if (len(in_wts) > 0 and len(cap_wts) > 0)
            else (in_nrm if len(in_wts) > 0 else cap_nrm)
        )
        b_wts = (
            np.concatenate([in_wts, cap_wts])
            if (len(in_wts) > 0 and len(cap_wts) > 0)
            else (in_wts if len(in_wts) > 0 else cap_wts)
        )
        p0 = np.mean(cap_pts, axis=0) if len(cap_wts) > 0 else c
        rel = b_pts - p0[None, :]
        vol_in = float(np.sum(b_wts * np.sum(rel * b_nrm, axis=1)) / 3.0)
        vol_in = max(0.0, min(vol_box, vol_in))
        theta = vol_in / vol_box
        if vol_in > 1e-18 * vol_box:
            mom_in = 0.5 * np.sum((b_wts[:, None] * (rel * rel) * b_nrm), axis=0)
            c_in = p0 + mom_in / vol_in
        else:
            c_in = p0.copy()
    else:
        vol_in = 0.0
        theta = 0.0
        c_in = c.copy()

    vol_ext = max(0.0, vol_box - vol_in)
    if vol_ext > 1e-18 * vol_box:
        c_ext = (vol_box * c - vol_in * c_in) / vol_ext
    else:
        c_ext = c.copy()

    if len(cap_wts) > 0:
        n_avg = np.sum(cap_wts[:, None] * cap_nrm, axis=0)
        n_mag = float(np.linalg.norm(n_avg))
        mean_n = (
            n_avg / n_mag if n_mag > 1e-15 else domain.outward_normal(c[None, :])[0]
        )
    else:
        mean_n = domain.outward_normal(c[None, :])[0]

    return CutCellBoundaryQuadrature(
        box_center=c.copy(),
        box_width=h,
        in_face_points=in_pts,
        in_face_normals=in_nrm,
        in_face_weights=in_wts,
        ext_face_points=ex_pts,
        ext_face_normals=ex_nrm,
        ext_face_weights=ex_wts,
        cap_points=cap_pts,
        cap_normals=cap_nrm,
        cap_weights=cap_wts,
        volume_fraction=float(theta),
        interior_centroid=c_in,
        exterior_centroid=c_ext,
        mean_normal=mean_n,
        in_faces_by_side=tuple(in_faces_list),
        ext_faces_by_side=tuple(ext_faces_list),
        divergence_defect=div_defect,
    )
