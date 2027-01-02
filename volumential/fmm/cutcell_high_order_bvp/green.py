# SPDX-License-Identifier: MIT
"""Green-identity exterior-cap, direct-interior, and dual-switch potentials."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm._cutcell_core import (
    basis as _cb,
    greens as _cg,
    sinh_duffy as _sd,
)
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


if TYPE_CHECKING:
    from collections.abc import Callable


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

def _choose_route(route: str, theta: float, switch_threshold: float) -> str:
    if route not in {"dual_switch", "interior", "exterior_cap"}:
        raise ValueError(f"unsupported route {route!r}")
    return ("interior" if theta < switch_threshold else "exterior_cap") if (
        route == "dual_switch"
    ) else route

def _eval_face_u_du(
    psol: ParticularSolution, axis: int, fp_fast: tuple | None,
    pts: np.ndarray, nrm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if fp_fast is not None:
        return psol.eval_axis_face_val_and_du_dn(axis, fp_fast[0], fp_fast[1], pts)
    up, gp = psol.eval_value_and_grad(pts)
    return up, np.sum(gp * nrm, axis=1)

def _build_normal_aligned_psol(
    monomial_coeffs: np.ndarray, box_center: np.ndarray, h: float,
    new_center: np.ndarray, mean_normal: np.ndarray, kern: str, k_or_kappa: float,
) -> ParticularSolution:
    rot = _cb._orthonormal_frame_from_normal(mean_normal)
    c_rot = _cb._recenter_and_rotate_monomial(
        monomial_coeffs, box_center, 0.5 * h, new_center, 0.5 * h, rotation=rot
    )
    return polynomial_particular_solution(
        c_rot, kern, k_or_kappa, box_width=h, center=new_center,
        mode="normal_aligned", rotation=rot,
    )

def _eval_surface_batch_far(
    targets: np.ndarray, pts: np.ndarray, nrm: np.ndarray, wts: np.ndarray,
    u_p: np.ndarray, du_dn: np.ndarray, kernel: str, k_or_kappa: float,
    *, u_tgt: np.ndarray | None = None,
) -> np.ndarray:
    gm, dgd, dgl, dgr = _cg.eval_sl_dl_kernels(
        targets[:, None, :] - pts[None, :, :], nrm[None, :, :],
        kernel, k_or_kappa, sign=-1.0,
    )
    assert dgd is not None and dgl is not None and dgr is not None
    w_du, w_u = wts * du_dn, wts * u_p
    if u_tgt is None:
        return gm @ w_du - dgd @ w_u
    out = gm @ w_du - dgl @ w_u + u_tgt * (dgl @ wts)
    return out if kernel.lower() == "laplace" else (out - dgr @ w_u)

def _accum_panel_green(
    acc: np.ndarray, n_tgts: np.ndarray, u_tgt: np.ndarray,
    p_lo: np.ndarray, p_hi: np.ndarray, panel_cut: float,
    base_pnw: tuple[np.ndarray, np.ndarray, np.ndarray],
    eval_u_du: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    use_sinh: bool, kern: str, k_or_kappa: float, *,
    alt_quad: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    sinh_quad: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] | None = None,
    base_u_du: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    pf, nf, wf = base_pnw
    f_far = (
        np.ones(len(n_tgts), bool) if (not use_sinh and alt_quad is None)
        else (_cb._box_dist(n_tgts, p_lo[None], p_hi[None]) >= panel_cut)
    )
    if np.any(f_far):
        uf, duf = eval_u_du(pf, nf) if base_u_du is None else base_u_du
        acc[f_far] += _eval_surface_batch_far(
            n_tgts[f_far], pf, nf, wf, uf, duf, kern, k_or_kappa, u_tgt=u_tgt[f_far]
        )
    if not np.any(f_near := ~f_far):
        return
    if not use_sinh:
        po, no, wo = base_pnw if alt_quad is None else alt_quad()
        if len(wo):
            uo, duo = (
                base_u_du if (alt_quad is None and base_u_du is not None)
                else eval_u_du(po, no)
            )
            acc[f_near] += _eval_surface_batch_far(
                n_tgts[f_near], po, no, wo, uo, duo, kern, k_or_kappa,
                u_tgt=u_tgt[f_near],
            )
    elif sinh_quad is not None:
        for i in np.nonzero(f_near)[0]:
            xt = n_tgts[i]
            pq, nq, wq = sinh_quad(xt)
            if len(wq):
                uq, duq = eval_u_du(pq, nq)
                gv, _, dgl, dgr = _cg.eval_sl_dl_kernels(
                    xt[None] - pq, nq, kern, k_or_kappa, sign=-1.0
                )
                assert dgl is not None and dgr is not None
                du_i = uq - float(u_tgt[i])
                acc[i] += np.sum(wq * (gv * duq - dgl * du_i - dgr * uq))

def _eval_cut_region_green(
    tgts: np.ndarray, b_min: np.ndarray, b_max: np.ndarray, h: float,
    domain: SmoothDomain3D, psol: ParticularSolution,
    bquad: CutCellBoundaryQuadrature, kern: str, k_or_kappa: float, *,
    region_sign: float, quad_order: int, near_tol: float, sinh_n_per: int,
    fq_ord: int, cq_ord: int, use_flat_sinh: bool, use_cap_sinh: bool,
    cap_u: np.ndarray | None = None, cap_du_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    is_ext = region_sign > 0.0
    faces = bquad.ext_faces_by_side if is_ext else bquad.in_faces_by_side
    f_pts = bquad.ext_face_points if is_ext else bquad.in_face_points
    f_nrm = bquad.ext_face_normals if is_ext else bquad.in_face_normals
    f_wts = bquad.ext_face_weights if is_ext else bquad.in_face_weights
    csgn = -1.0 if is_ext else 1.0
    cap_nrm = csgn * bquad.cap_normals
    if len(bquad.cap_weights):
        if cap_u is None or cap_du_in is None:
            cu, cg = psol.eval_value_and_grad(bquad.cap_points)
            cdu = np.sum(cg * cap_nrm, axis=1)
        else:
            cu, cdu = cap_u, csgn * cap_du_in
    else:
        cu = cdu = np.empty(0, float)
    dt = np.complex128 if kern == "helmholtz" else np.float64
    f_out, c_out = np.zeros(len(tgts), dt), np.zeros(len(tgts), dt)
    cut_d = near_tol * math.sqrt(3.0) * h
    far_m = _cb._box_dist(tgts, b_min[None], b_max[None]) >= cut_d
    if np.any(far_m):
        ft = tgts[far_m]
        if len(f_wts):
            fu, fg = psol.eval_value_and_grad(f_pts)
            f_out[far_m] = _eval_surface_batch_far(
                ft, f_pts, f_nrm, f_wts, fu, np.sum(fg * f_nrm, 1), kern, k_or_kappa
            )
        if len(bquad.cap_weights):
            c_out[far_m] = _eval_surface_batch_far(
                ft, bquad.cap_points, cap_nrm, bquad.cap_weights, cu, cdu,
                kern, k_or_kappa,
            )
    if len(near_i := np.nonzero(~far_m)[0]) == 0:
        return f_out, c_out
    nt = tgts[near_i]
    ut = psol.eval_value_and_grad(nt)[0]
    if rp := [p for p in (f_pts, bquad.cap_points) if len(p)]:
        ar = np.vstack(rp)
        dr = _cb._box_dist(nt, np.min(ar, 0)[None], np.max(ar, 0)[None])
        ut = np.where(dr >= 0.05 * h, 0.0, ut)
    af, ac = np.zeros(len(near_i), dt), np.zeros(len(near_i), dt)
    for ax, side, pf, nf, wf in faces:
        fc = float(b_min[ax] if side < 0 else b_max[ax])
        fp = psol.precompute_axis_face_polys(ax, fc, side)
        _accum_panel_green(
            af, nt, ut, np.min(pf, 0), np.max(pf, 0), 0.65 * h, (pf, nf, wf),
            lambda p, n, a=ax, f=fp: _eval_face_u_du(psol, a, f, p, n),
            use_flat_sinh, kern, k_or_kappa,
            alt_quad=None if fq_ord == quad_order else (
                lambda a=ax, s=side: _face_quadrature(
                    b_min, b_max, a, s, domain, region_sign, fq_ord
                )
            ),
            sinh_quad=lambda xt, a=ax, s=side: _face_quadrature(
                b_min, b_max, a, s, domain, region_sign, fq_ord,
                target=xt, sinh_n_per=sinh_n_per,
            ),
        )
    if len(bquad.cap_weights):
        def _cap_u(p: np.ndarray, n: np.ndarray):
            u, g = psol.eval_value_and_grad(p)
            return u, np.sum(g * n, axis=1)
        def _cap_q(xt: np.ndarray | None = None):
            kw = {} if xt is None else {"target": xt, "sinh_n_per": sinh_n_per}
            p, n, w = _curved_cap_quadrature(b_min, b_max, domain, cq_ord, **kw)
            return p, csgn * n, w
        _accum_panel_green(
            ac, nt, ut, np.min(bquad.cap_points, 0), np.max(bquad.cap_points, 0),
            0.65 * h, (bquad.cap_points, cap_nrm, bquad.cap_weights), _cap_u,
            use_cap_sinh, kern, k_or_kappa,
            alt_quad=None if cq_ord == quad_order else _cap_q,
            sinh_quad=_cap_q, base_u_du=(cu, cdu),
        )
    f_out[near_i], c_out[near_i] = af, ac
    return f_out, c_out

def _prep_bq(
    box_center, box_width: float, domain: SmoothDomain3D,
    boundary_quad: CutCellBoundaryQuadrature | None, quad_order: int,
    flat_quad_order: int | None, cap_quad_order: int | None,
):
    ctr, h = np.asarray(box_center, float), float(box_width)
    bq = boundary_quad or build_cutcell_boundary_quadrature(
        ctr, h, domain, quad_order=quad_order
    )
    fq = int(quad_order if flat_quad_order is None else flat_quad_order)
    cq = int(quad_order if cap_quad_order is None else cap_quad_order)
    return ctr, h, bq, fq, cq

def exterior_cap_green_correction(
    targets: np.ndarray, box_center: np.ndarray | tuple[float, float, float],
    box_width: float, domain: SmoothDomain3D, particular_sol: ParticularSolution,
    kernel: str = "laplace", k_or_kappa: float = 0.0, *,
    boundary_quad: CutCellBoundaryQuadrature | None = None, quad_order: int = 12,
    near_tol: float = 1.5, sinh_n_per: int = 14, flat_quad_order: int | None = None,
    cap_quad_order: int | None = None, use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> ExteriorCapResult:
    """Compute exact exterior-cap Green subtraction ``-int_{K_ext} G f_tilde dy``."""
    kern, tgts = kernel.lower(), np.atleast_2d(np.asarray(targets, float))
    ctr, h, bq, fq, cq = _prep_bq(
        box_center, box_width, domain, boundary_quad, quad_order,
        flat_quad_order, cap_quad_order,
    )
    if len(bq.cap_weights):
        cu, cg = particular_sol.eval_value_and_grad(bq.cap_points)
        cdu = np.sum(cg * bq.cap_normals, axis=1)
    else:
        cu = cdu = np.empty(0, float)
    layer = CurvedCapLayerData(
        bq.cap_points, bq.cap_normals, bq.cap_weights, cu, cdu
    )
    fo, co = _eval_cut_region_green(
        tgts, ctr - 0.5 * h, ctr + 0.5 * h, h, domain, particular_sol, bq, kern,
        k_or_kappa, region_sign=+1.0, quad_order=quad_order, near_tol=near_tol,
        sinh_n_per=sinh_n_per, fq_ord=fq, cq_ord=cq, use_flat_sinh=use_flat_sinh,
        use_cap_sinh=use_cap_sinh, cap_u=cu, cap_du_in=cdu,
    )
    return ExteriorCapResult(-(fo + co), -fo, -co, layer)

def _full_box_green_potential(
    targets: np.ndarray, box_center: np.ndarray, box_width: float,
    particular_sol: ParticularSolution, kernel: str, k_or_kappa: float, *,
    quad_order: int = 12, near_tol: float = 1.5, sinh_n_per: int = 12,
    flat_quad_order: int | None = None, use_flat_sinh: bool = True,
) -> np.ndarray:
    tgts, h = np.atleast_2d(np.asarray(targets, float)), float(box_width)
    bmin, bmax, kern = box_center - 0.5 * h, box_center + 0.5 * h, kernel.lower()
    dt = np.complex128 if kern == "helmholtz" else np.float64
    out = np.zeros(len(tgts), dt)
    if len(tgts) == 0:
        return out
    t, w = _cb._cached_leggauss(
        max(quad_order, 16) if flat_quad_order is None else int(flat_quad_order)
    )
    wf, fdata = np.outer(0.5 * h * w, 0.5 * h * w).ravel(), []
    for ax in range(3):
        oth = [d for d in range(3) if d != ax]
        uu, vv = np.meshgrid(
            0.5 * h * t + box_center[oth[0]], 0.5 * h * t + box_center[oth[1]],
            indexing="ij",
        )
        for side, coord in ((-1, float(bmin[ax])), (1, float(bmax[ax]))):
            pf = _sd._assemble_3d_points(ax, coord, uu.ravel(), vv.ravel())
            nf = np.zeros_like(pf)
            nf[:, ax] = float(side)
            fp = particular_sol.precompute_axis_face_polys(ax, coord, side)
            uf, duf = _eval_face_u_du(particular_sol, ax, fp, pf, nf)
            fdata.append((ax, side, coord, fp, pf, nf, wf, uf, duf))
    far_m = _cb._box_dist(tgts, bmin[None], bmax[None]) >= (
        near_tol * math.sqrt(3.0) * h
    )
    if np.any(far_m):
        out[far_m] = _eval_surface_batch_far(
            tgts[far_m], np.vstack([d[4] for d in fdata]),
            np.vstack([d[5] for d in fdata]), np.concatenate([d[6] for d in fdata]),
            np.concatenate([d[7] for d in fdata]),
            np.concatenate([d[8] for d in fdata]), kern, k_or_kappa,
        )
    if np.all(far_m):
        return out
    ni = np.nonzero(~far_m)[0]
    nt, acc = tgts[ni], np.zeros(len(ni), dt)
    ut = particular_sol.eval_value_and_grad(nt)[0]
    for ax, side, fc, fp, pf, nf, w_i, uf, duf in fdata:
        flo, fhi = bmin.copy(), bmax.copy()
        flo[ax] = fhi[ax] = fc
        _accum_panel_green(
            acc, nt, ut, flo, fhi, 0.55 * h, (pf, nf, w_i),
            lambda p, n, a=ax, f=fp: _eval_face_u_du(particular_sol, a, f, p, n),
            use_flat_sinh, kern, k_or_kappa,
            sinh_quad=lambda xt, a=ax, s=side: _plain_face_quadrature_near(
                xt, bmin, bmax, a, s, quad_order, sinh_n_per=sinh_n_per
            ),
            base_u_du=(uf, duf),
        )
    out[ni] = acc
    return out

def direct_interior_green_potential(
    targets: np.ndarray, box_center: np.ndarray | tuple[float, float, float],
    box_width: float, domain: SmoothDomain3D, monomial_coeffs: np.ndarray,
    kernel: str = "laplace", k_or_kappa: float = 0.0, *,
    boundary_quad: CutCellBoundaryQuadrature | None = None, quad_order: int = 12,
    near_tol: float = 1.5, sinh_n_per: int = 14, flat_quad_order: int | None = None,
    cap_quad_order: int | None = None, use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> np.ndarray:
    """Route 1: Direct interior Green potential on ``partial K_in``."""
    tgts, kern = np.atleast_2d(np.asarray(targets, float)), kernel.lower()
    ctr, h, bq, fq, cq = _prep_bq(
        box_center, box_width, domain, boundary_quad, quad_order,
        flat_quad_order, cap_quad_order,
    )
    if bq.volume_fraction <= 0.0:
        dt = np.complex128 if kern == "helmholtz" else np.float64
        return np.zeros(len(tgts), dt)
    psol = _build_normal_aligned_psol(
        monomial_coeffs, ctr, h, bq.interior_centroid, bq.mean_normal,
        kern, k_or_kappa,
    )
    fo, co = _eval_cut_region_green(
        tgts, ctr - 0.5 * h, ctr + 0.5 * h, h, domain, psol, bq, kern, k_or_kappa,
        region_sign=-1.0, quad_order=quad_order, near_tol=near_tol,
        sinh_n_per=sinh_n_per, fq_ord=fq, cq_ord=cq, use_flat_sinh=use_flat_sinh,
        use_cap_sinh=use_cap_sinh,
    )
    return fo + co

def cut_cell_volume_potential_dual_switch(
    targets: np.ndarray, box_center: np.ndarray | tuple[float, float, float],
    box_width: float, domain: SmoothDomain3D, monomial_coeffs: np.ndarray,
    kernel: str = "laplace", k_or_kappa: float = 0.0, *, route: str = "dual_switch",
    switch_threshold: float = 0.5,
    boundary_quad: CutCellBoundaryQuadrature | None = None, quad_order: int = 12,
    near_tol: float = 1.5, sinh_n_per: int = 14, flat_quad_order: int | None = None,
    cap_quad_order: int | None = None, use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> tuple[np.ndarray, str, float]:
    """Evaluate cut-cell potential via Route 1, Route 2, or ``theta=0.5`` switch."""
    ctr, h, bq, _, _ = _prep_bq(
        box_center, box_width, domain, boundary_quad, quad_order,
        flat_quad_order, cap_quad_order,
    )
    th = bq.volume_fraction
    chosen = _choose_route(route, th, switch_threshold)
    kw = {
        "boundary_quad": bq, "quad_order": quad_order, "near_tol": near_tol,
        "sinh_n_per": sinh_n_per, "flat_quad_order": flat_quad_order,
        "cap_quad_order": cap_quad_order, "use_flat_sinh": use_flat_sinh,
        "use_cap_sinh": use_cap_sinh,
    }
    if chosen == "interior":
        return direct_interior_green_potential(
            targets, ctr, h, domain, monomial_coeffs, kernel, k_or_kappa, **kw
        ), "interior", th
    p_box = polynomial_particular_solution(
        monomial_coeffs, kernel, k_or_kappa, box_width=h, center=ctr
    )
    full = _full_box_green_potential(
        targets, ctr, h, p_box, kernel, k_or_kappa, quad_order=quad_order,
        near_tol=near_tol, sinh_n_per=sinh_n_per, flat_quad_order=flat_quad_order,
        use_flat_sinh=use_flat_sinh,
    )
    p_ext = _build_normal_aligned_psol(
        monomial_coeffs, ctr, h, bq.exterior_centroid, bq.mean_normal,
        kernel, k_or_kappa,
    ) if (1.0 - th < 0.25 and th < 1.0) else p_box
    ext = exterior_cap_green_correction(
        targets, ctr, h, domain, p_ext, kernel, k_or_kappa, **kw
    )
    return full + ext.total_correction, "exterior_cap", th
