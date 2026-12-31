# SPDX-License-Identifier: MIT
"""Green-identity exterior-cap, direct-interior, and dual-switch potentials."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from volumential.fmm._cutcell_core.basis import (
    _cached_leggauss,
    _orthonormal_frame_from_normal,
    _recenter_and_rotate_monomial,
)
from volumential.fmm._cutcell_core.greens import eval_sl_dl_kernels
from volumential.fmm._cutcell_core.sinh_duffy import _assemble_3d_points
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D
from volumential.fmm.cutcell_high_order_bvp.particular import (
    ParticularSolution,
    polynomial_particular_solution,
)
from volumential.fmm.cutcell_high_order_bvp.quadrature import (
    CutCellBoundaryQuadrature,
    _curved_cap_quadrature,
    _face_quadrature,
    _plain_face_quadrature_near,
    build_cutcell_boundary_quadrature,
)


def _eval_green_and_normal_deriv(
    target: np.ndarray,
    pts: np.ndarray,
    nrm: np.ndarray,
    kernel: str,
    k_or_kappa: float,
    *,
    dmk_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(G, dG/dn_y, dG_lap/dn_y, dG_reg/dn_y)`` at source points ``pts``."""
    g_val, dg_dn, dg_lap, dg_reg = eval_sl_dl_kernels(
        target[None, :] - pts, nrm, kernel, k_or_kappa, sign=-1.0,
        dmk_sigma=dmk_sigma,
    )
    assert dg_dn is not None and dg_lap is not None and dg_reg is not None
    return g_val, dg_dn, dg_lap, dg_reg


def _eval_closed_surface_green(
    target: np.ndarray,
    face_pts: np.ndarray,
    face_nrm: np.ndarray,
    face_wts: np.ndarray,
    cap_pts: np.ndarray,
    cap_nrm: np.ndarray,
    cap_wts: np.ndarray,
    particular_sol: ParticularSolution,
    kernel: str,
    k_or_kappa: float,
    *,
    subtract_constant: bool = True,
) -> tuple[complex | float, complex | float]:
    """Evaluate ``int_D G L u_p dy`` via Green's identity split into face + cap."""
    is_c = kernel.lower() == "helmholtz"
    zero: complex | float = 0.0j if is_c else 0.0
    u_tgt = (
        float(particular_sol.eval_value_and_grad(target[None, :])[0][0])
        if subtract_constant
        else 0.0
    )

    def _part(pts: np.ndarray, nrm: np.ndarray, wts: np.ndarray) -> complex | float:
        if len(wts) == 0:
            return zero
        u_p, grad_u = particular_sol.eval_value_and_grad(pts)
        du_dn = np.sum(grad_u * nrm, axis=1)
        g_v, dg_dn, dg_lap, dg_reg = _eval_green_and_normal_deriv(
            target, pts, nrm, kernel, k_or_kappa
        )
        integ = (
            g_v * du_dn - dg_lap * (u_p - u_tgt) - dg_reg * u_p
            if subtract_constant
            else g_v * du_dn - dg_dn * u_p
        )
        val = np.sum(wts * integ)
        return complex(val) if is_c else float(np.real(val))

    return _part(face_pts, face_nrm, face_wts), _part(cap_pts, cap_nrm, cap_wts)


@dataclass(frozen=True)
class CurvedCapLayerData:
    """Equivalent single/double layer data on the curved cap ``Gamma cap K``."""

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    u_p: np.ndarray
    du_p_dn: np.ndarray


@dataclass(frozen=True)
class ExteriorCapResult:
    """Result of :func:`exterior_cap_green_correction`."""

    total_correction: np.ndarray
    flat_face_contribution: np.ndarray
    curved_cap_contribution: np.ndarray
    cap_layer_data: CurvedCapLayerData


def _point_in_box(pt: np.ndarray, b_min: np.ndarray, b_max: np.ndarray) -> bool:
    """Check whether ``pt`` lies inside the closed box ``[b_min, b_max]``."""
    return bool(np.all(pt >= b_min) and np.all(pt <= b_max))


def _box_dist(tgts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Euclidean distance from each target to axis-aligned box ``[lo, hi]``."""
    return np.linalg.norm(
        np.maximum(np.maximum(lo[None, :] - tgts, 0.0), tgts - hi[None, :]),
        axis=1,
    )


def _eval_face_u_du(
    psol: ParticularSolution, axis: int, fp_fast: tuple | None,
    pts: np.ndarray, nrm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``(u_p, du_p/dn)`` on a flat axis-aligned face."""
    if fp_fast is not None:
        return psol.eval_axis_face_val_and_du_dn(axis, fp_fast[0], fp_fast[1], pts)
    u_p, g_p = psol.eval_value_and_grad(pts)
    return u_p, np.sum(g_p * nrm, axis=1)


def _eval_surface_batch_far(
    targets: np.ndarray, pts: np.ndarray, nrm: np.ndarray, wts: np.ndarray,
    u_p: np.ndarray, du_dn: np.ndarray, kernel: str, k_or_kappa: float,
    *, u_tgt: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized Green surface integral with optional solid-angle cancellation."""
    g_m, dg_dn, dg_lap, dg_reg = eval_sl_dl_kernels(
        targets[:, None, :] - pts[None, :, :], nrm[None, :, :],
        kernel, k_or_kappa, sign=-1.0,
    )
    assert dg_dn is not None and dg_lap is not None and dg_reg is not None
    w_du, w_u = wts * du_dn, wts * u_p
    if u_tgt is None:
        return g_m @ w_du - dg_dn @ w_u
    out = g_m @ w_du - dg_lap @ w_u + u_tgt * (dg_lap @ wts)
    return out if kernel.lower() == "laplace" else (out - dg_reg @ w_u)


def _eval_cut_region_green(
    tgts: np.ndarray, box_min: np.ndarray, box_max: np.ndarray, h: float,
    domain: SmoothDomain3D, psol: ParticularSolution,
    bquad: CutCellBoundaryQuadrature, kern: str, k_or_kappa: float,
    *, region_sign: float, quad_order: int, near_tol: float, sinh_n_per: int,
    fq_ord: int, cq_ord: int, use_flat_sinh: bool, use_cap_sinh: bool,
    cap_u: np.ndarray | None = None, cap_du_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Green integral on ``K_ext`` (``+1``) or ``K_in`` (``-1``)."""
    is_ext = region_sign > 0.0
    faces = bquad.ext_faces_by_side if is_ext else bquad.in_faces_by_side
    f_pts = bquad.ext_face_points if is_ext else bquad.in_face_points
    f_nrm = bquad.ext_face_normals if is_ext else bquad.in_face_normals
    f_wts = bquad.ext_face_weights if is_ext else bquad.in_face_weights
    cap_sign = -1.0 if is_ext else 1.0
    cap_nrm = cap_sign * bquad.cap_normals

    if len(bquad.cap_weights) > 0:
        if cap_u is None or cap_du_in is None:
            cu, cg = psol.eval_value_and_grad(bquad.cap_points)
            cdu = np.sum(cg * cap_nrm, axis=1)
        else:
            cu, cdu = cap_u, cap_sign * cap_du_in
    else:
        cu = np.empty(0, dtype=np.float64)
        cdu = np.empty(0, dtype=np.float64)

    dtype = np.complex128 if kern == "helmholtz" else np.float64
    face_out = np.zeros(len(tgts), dtype=dtype)
    cap_out = np.zeros(len(tgts), dtype=dtype)
    far_mask = _box_dist(tgts, box_min, box_max) >= near_tol * math.sqrt(3.0) * h
    near_idx = np.nonzero(~far_mask)[0]

    if np.any(far_mask):
        far_t = tgts[far_mask]
        if len(f_wts) > 0:
            fu, fg = psol.eval_value_and_grad(f_pts)
            face_out[far_mask] = _eval_surface_batch_far(
                far_t, f_pts, f_nrm, f_wts, fu, np.sum(fg * f_nrm, axis=1),
                kern, k_or_kappa,
            )
        if len(bquad.cap_weights) > 0:
            cap_out[far_mask] = _eval_surface_batch_far(
                far_t, bquad.cap_points, cap_nrm, bquad.cap_weights,
                cu, cdu, kern, k_or_kappa,
            )

    if len(near_idx) > 0:
        n_tgts = tgts[near_idx]
        u_tgt, _ = psol.eval_value_and_grad(n_tgts)
        reg_pts = [p for p in (f_pts, bquad.cap_points) if len(p) > 0]
        if reg_pts:
            all_r = np.vstack(reg_pts)
            d_reg = _box_dist(n_tgts, np.min(all_r, axis=0), np.max(all_r, axis=0))
            u_tgt = np.where(d_reg >= 0.05 * h, 0.0, u_tgt)
        panel_cut = 0.65 * h

        acc_f = np.zeros(len(near_idx), dtype=dtype)
        for axis, side, pf, nf, wf in faces:
            df = _box_dist(n_tgts, np.min(pf, axis=0), np.max(pf, axis=0))
            f_far = df >= panel_cut
            f_near = ~f_far
            fc = float(box_min[axis] if side < 0 else box_max[axis])
            fp_fast = psol.precompute_axis_face_polys(axis, fc, side)
            if np.any(f_far):
                uf, duf = _eval_face_u_du(psol, axis, fp_fast, pf, nf)
                acc_f[f_far] += _eval_surface_batch_far(
                    n_tgts[f_far], pf, nf, wf, uf, duf, kern, k_or_kappa,
                    u_tgt=u_tgt[f_far],
                )
            if np.any(f_near) and not use_flat_sinh:
                pf_o, nf_o, wf_o = (
                    (pf, nf, wf) if fq_ord == quad_order
                    else _face_quadrature(
                        box_min, box_max, axis, side, domain, region_sign,
                        fq_ord, target=None,
                    )
                )
                if len(wf_o) > 0:
                    uf_o, duf_o = _eval_face_u_du(psol, axis, fp_fast, pf_o, nf_o)
                    acc_f[f_near] += _eval_surface_batch_far(
                        n_tgts[f_near], pf_o, nf_o, wf_o, uf_o, duf_o,
                        kern, k_or_kappa, u_tgt=u_tgt[f_near],
                    )
            elif np.any(f_near):
                for loc_i in np.nonzero(f_near)[0]:
                    xt, ut_i = n_tgts[loc_i], float(u_tgt[loc_i])
                    pq, nq, wq = _face_quadrature(
                        box_min, box_max, axis, side, domain, region_sign,
                        fq_ord, target=xt, sinh_n_per=sinh_n_per,
                    )
                    if len(wq) == 0:
                        continue
                    uq, duq = _eval_face_u_du(psol, axis, fp_fast, pq, nq)
                    gv, _, dgl, dgr = _eval_green_and_normal_deriv(
                        xt, pq, nq, kern, k_or_kappa
                    )
                    acc_f[loc_i] += np.sum(
                        wq * (gv * duq - dgl * (uq - ut_i) - dgr * uq)
                    )

        acc_c = np.zeros(len(near_idx), dtype=dtype)
        if len(bquad.cap_weights) > 0:
            dc = _box_dist(
                n_tgts, np.min(bquad.cap_points, axis=0),
                np.max(bquad.cap_points, axis=0),
            )
            c_far = dc >= panel_cut
            c_near = ~c_far
            if np.any(c_far):
                acc_c[c_far] += _eval_surface_batch_far(
                    n_tgts[c_far], bquad.cap_points, cap_nrm, bquad.cap_weights,
                    cu, cdu, kern, k_or_kappa, u_tgt=u_tgt[c_far],
                )
            if np.any(c_near) and not use_cap_sinh:
                if cq_ord == quad_order:
                    cp_o, cn_o, cw_o, cu_o, cdu_o = (
                        bquad.cap_points, cap_nrm, bquad.cap_weights, cu, cdu
                    )
                else:
                    cp_o, cn_r, cw_o = _curved_cap_quadrature(
                        box_min, box_max, domain, cq_ord, target=None
                    )
                    cn_o = cap_sign * cn_r
                    cu_o, cg_o = psol.eval_value_and_grad(cp_o)
                    cdu_o = np.sum(cg_o * cn_o, axis=1)
                if len(cw_o) > 0:
                    acc_c[c_near] += _eval_surface_batch_far(
                        n_tgts[c_near], cp_o, cn_o, cw_o, cu_o, cdu_o,
                        kern, k_or_kappa, u_tgt=u_tgt[c_near],
                    )
            elif np.any(c_near):
                for loc_i in np.nonzero(c_near)[0]:
                    xt, ut_i = n_tgts[loc_i], float(u_tgt[loc_i])
                    cq, cnq, cwq = _curved_cap_quadrature(
                        box_min, box_max, domain, cq_ord,
                        target=xt, sinh_n_per=sinh_n_per,
                    )
                    if len(cwq) == 0:
                        continue
                    cn_s = cap_sign * cnq
                    uq, gq = psol.eval_value_and_grad(cq)
                    duq = np.sum(gq * cn_s, axis=1)
                    gv, _, dgl, dgr = _eval_green_and_normal_deriv(
                        xt, cq, cn_s, kern, k_or_kappa
                    )
                    acc_c[loc_i] += np.sum(
                        cwq * (gv * duq - dgl * (uq - ut_i) - dgr * uq)
                    )

        face_out[near_idx] = acc_f
        cap_out[near_idx] = acc_c

    return face_out, cap_out


def exterior_cap_green_correction(
    targets: np.ndarray,
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    particular_sol: ParticularSolution,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    boundary_quad: CutCellBoundaryQuadrature | None = None,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 14,
    flat_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> ExteriorCapResult:
    """Compute exact exterior-cap Green subtraction ``-int_{K_ext} G f_tilde dy``."""
    kern = kernel.lower()
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    fq = int(flat_quad_order) if flat_quad_order is not None else int(quad_order)
    cq = int(cap_quad_order) if cap_quad_order is not None else int(quad_order)
    bquad = (
        boundary_quad if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )
    if len(bquad.cap_weights) > 0:
        cap_u, cap_g = particular_sol.eval_value_and_grad(bquad.cap_points)
        cap_du = np.sum(cap_g * bquad.cap_normals, axis=1)
    else:
        cap_u = np.empty(0, dtype=np.float64)
        cap_du = np.empty(0, dtype=np.float64)
    layer = CurvedCapLayerData(
        points=bquad.cap_points, normals=bquad.cap_normals,
        weights=bquad.cap_weights, u_p=cap_u, du_p_dn=cap_du,
    )
    f_out, c_out = _eval_cut_region_green(
        tgts, center - 0.5 * h, center + 0.5 * h, h, domain, particular_sol,
        bquad, kern, k_or_kappa, region_sign=+1.0, quad_order=quad_order,
        near_tol=near_tol, sinh_n_per=sinh_n_per, fq_ord=fq, cq_ord=cq,
        use_flat_sinh=use_flat_sinh, use_cap_sinh=use_cap_sinh,
        cap_u=cap_u, cap_du_in=cap_du,
    )
    return ExteriorCapResult(
        total_correction=-(f_out + c_out),
        flat_face_contribution=-f_out,
        curved_cap_contribution=-c_out,
        cap_layer_data=layer,
    )


def _full_box_green_potential(
    targets: np.ndarray,
    box_center: np.ndarray,
    box_width: float,
    particular_sol: ParticularSolution,
    kernel: str,
    k_or_kappa: float,
    *,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 12,
    flat_quad_order: int | None = None,
    use_flat_sinh: bool = True,
) -> np.ndarray:
    """Evaluate exact full-box volume potential ``int_K G(x-y) f_tilde(y) dy``."""
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    h = float(box_width)
    b_min, b_max = box_center - 0.5 * h, box_center + 0.5 * h
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    out = np.zeros(len(tgts), dtype=dtype)
    if len(tgts) == 0:
        return out

    base_ord = (
        int(flat_quad_order) if flat_quad_order is not None else max(quad_order, 16)
    )
    t, w = _cached_leggauss(base_ord)
    face_data = []
    for axis in range(3):
        other = [d for d in range(3) if d != axis]
        ug = 0.5 * h * t + box_center[other[0]]
        vg = 0.5 * h * t + box_center[other[1]]
        wu = 0.5 * h * w
        uu, vv = np.meshgrid(ug, vg, indexing="ij")
        wf = np.outer(wu, wu).ravel()
        for side, coord in ((-1, float(b_min[axis])), (1, float(b_max[axis]))):
            pf = _assemble_3d_points(axis, coord, uu.ravel(), vv.ravel())
            nf = np.zeros_like(pf)
            nf[:, axis] = float(side)
            fp = particular_sol.precompute_axis_face_polys(axis, coord, side)
            uf, duf = _eval_face_u_du(particular_sol, axis, fp, pf, nf)
            face_data.append((axis, side, coord, fp, pf, nf, wf, uf, duf))

    far_mask = _box_dist(tgts, b_min, b_max) >= near_tol * math.sqrt(3.0) * h
    if np.any(far_mask):
        out[far_mask] = _eval_surface_batch_far(
            tgts[far_mask],
            np.vstack([fd[4] for fd in face_data]),
            np.vstack([fd[5] for fd in face_data]),
            np.concatenate([fd[6] for fd in face_data]),
            np.concatenate([fd[7] for fd in face_data]),
            np.concatenate([fd[8] for fd in face_data]),
            kern, k_or_kappa,
        )
    if np.all(far_mask):
        return out

    near_idx = np.nonzero(~far_mask)[0]
    n_tgts = tgts[near_idx]
    u_tgt, _ = particular_sol.eval_value_and_grad(n_tgts)
    acc = np.zeros(len(near_idx), dtype=dtype)
    cut = 0.55 * h

    for axis, side, fc, fp, pf, nf, wf, uf, duf in face_data:
        f_lo, f_hi = b_min.copy(), b_max.copy()
        f_lo[axis] = f_hi[axis] = fc
        f_far = (
            np.ones(len(n_tgts), dtype=bool)
            if not use_flat_sinh
            else (_box_dist(n_tgts, f_lo, f_hi) >= cut)
        )
        if np.any(f_far):
            acc[f_far] += _eval_surface_batch_far(
                n_tgts[f_far], pf, nf, wf, uf, duf, kern, k_or_kappa,
                u_tgt=u_tgt[f_far],
            )
        for loc_i in np.nonzero(~f_far)[0]:
            xt, ut_i = n_tgts[loc_i], float(u_tgt[loc_i])
            pq, nq, wq = _plain_face_quadrature_near(
                xt, b_min, b_max, axis, side, quad_order, sinh_n_per=sinh_n_per
            )
            uq, duq = _eval_face_u_du(particular_sol, axis, fp, pq, nq)
            gv, _, dgl, dgr = _eval_green_and_normal_deriv(
                xt, pq, nq, kern, k_or_kappa
            )
            acc[loc_i] += np.sum(wq * (gv * duq - dgl * (uq - ut_i) - dgr * uq))

    out[near_idx] = acc
    return out


def direct_interior_green_potential(
    targets: np.ndarray,
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    monomial_coeffs: np.ndarray,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    boundary_quad: CutCellBoundaryQuadrature | None = None,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 14,
    flat_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> np.ndarray:
    """Route 1: Direct interior Green potential on ``partial K_in``."""
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    fq = int(flat_quad_order) if flat_quad_order is not None else int(quad_order)
    cq = int(cap_quad_order) if cap_quad_order is not None else int(quad_order)
    kern = kernel.lower()
    bquad = (
        boundary_quad if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    if bquad.volume_fraction <= 0.0:
        return np.zeros(len(tgts), dtype=dtype)

    rot = _orthonormal_frame_from_normal(bquad.mean_normal)
    c_sliv = _recenter_and_rotate_monomial(
        monomial_coeffs, center, 0.5 * h, bquad.interior_centroid, 0.5 * h,
        rotation=rot,
    )
    psol = polynomial_particular_solution(
        c_sliv, kern, k_or_kappa, box_width=h, center=bquad.interior_centroid,
        mode="normal_aligned", rotation=rot,
    )
    f_out, c_out = _eval_cut_region_green(
        tgts, center - 0.5 * h, center + 0.5 * h, h, domain, psol, bquad,
        kern, k_or_kappa, region_sign=-1.0, quad_order=quad_order,
        near_tol=near_tol, sinh_n_per=sinh_n_per, fq_ord=fq, cq_ord=cq,
        use_flat_sinh=use_flat_sinh, use_cap_sinh=use_cap_sinh,
    )
    return f_out + c_out


def cut_cell_volume_potential_dual_switch(
    targets: np.ndarray,
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    monomial_coeffs: np.ndarray,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    route: str = "dual_switch",
    switch_threshold: float = 0.5,
    boundary_quad: CutCellBoundaryQuadrature | None = None,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 14,
    flat_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> tuple[np.ndarray, str, float]:
    """Evaluate cut-cell potential via Route 1, Route 2, or ``theta=0.5`` switch."""
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    bquad = (
        boundary_quad if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )
    theta = bquad.volume_fraction
    if route not in {"dual_switch", "interior", "exterior_cap"}:
        raise ValueError(f"unsupported route {route!r}")
    chosen = (
        ("interior" if theta < switch_threshold else "exterior_cap")
        if route == "dual_switch"
        else route
    )
    if chosen == "interior":
        pot = direct_interior_green_potential(
            targets, center, h, domain, monomial_coeffs, kernel, k_or_kappa,
            boundary_quad=bquad, quad_order=quad_order, near_tol=near_tol,
            sinh_n_per=sinh_n_per, flat_quad_order=flat_quad_order,
            cap_quad_order=cap_quad_order, use_flat_sinh=use_flat_sinh,
            use_cap_sinh=use_cap_sinh,
        )
        return pot, "interior", theta

    psol_box = polynomial_particular_solution(
        monomial_coeffs, kernel, k_or_kappa, box_width=h, center=center
    )
    full_box = _full_box_green_potential(
        targets, center, h, psol_box, kernel, k_or_kappa,
        quad_order=quad_order, near_tol=near_tol, sinh_n_per=sinh_n_per,
        flat_quad_order=flat_quad_order, use_flat_sinh=use_flat_sinh,
    )
    if 1.0 - theta < 0.25 and theta < 1.0:
        rot = _orthonormal_frame_from_normal(bquad.mean_normal)
        c_ext = _recenter_and_rotate_monomial(
            monomial_coeffs, center, 0.5 * h, bquad.exterior_centroid, 0.5 * h,
            rotation=rot,
        )
        psol_ext = polynomial_particular_solution(
            c_ext, kernel, k_or_kappa, box_width=h, center=bquad.exterior_centroid,
            mode="normal_aligned", rotation=rot,
        )
    else:
        psol_ext = psol_box

    ext_res = exterior_cap_green_correction(
        targets, center, h, domain, psol_ext, kernel, k_or_kappa,
        boundary_quad=bquad, quad_order=quad_order, near_tol=near_tol,
        sinh_n_per=sinh_n_per, flat_quad_order=flat_quad_order,
        cap_quad_order=cap_quad_order, use_flat_sinh=use_flat_sinh,
        use_cap_sinh=use_cap_sinh,
    )
    return full_box + ext_res.total_correction, "exterior_cap", theta
