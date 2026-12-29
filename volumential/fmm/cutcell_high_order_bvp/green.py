# SPDX-License-Identifier: MIT
"""Green-identity exterior-cap, direct-interior, and dual-switch potentials."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _cached_leggauss,
    _orthonormal_frame_from_normal,
    _recenter_and_rotate_monomial,
)
from volumential.fmm.cutcell_high_order_bvp._quad_2d import _assemble_3d_points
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
    diff = target[None, :] - pts
    r2 = np.sum(diff * diff, axis=1)
    zero_mask = r2 <= 1e-290
    r2_safe = np.where(zero_mask, 1.0, r2)
    r = np.sqrt(r2_safe)
    inv_r = np.where(zero_mask, 0.0, 1.0 / r)
    inv_r3 = np.where(zero_mask, 0.0, 1.0 / (r * r2_safe))
    dot_n = np.sum(diff * nrm, axis=1)
    inv_4pi = 1.0 / (4.0 * math.pi)

    dg_lap = -inv_4pi * dot_n * inv_r3
    kern = kernel.lower()
    if dmk_sigma is not None:
        sig = float(dmk_sigma)
        u = r / sig
        erfc_u = erfc(u)
        gauss_term = (2.0 / math.sqrt(math.pi)) * u * np.exp(-(u * u))
        g_val = -inv_4pi * erfc_u * inv_r
        dg_dn = -inv_4pi * (erfc_u + gauss_term) * dot_n * inv_r3
        return g_val, dg_dn, dg_lap, dg_dn - dg_lap

    if kern == "laplace":
        g_val = -inv_4pi * inv_r
        return g_val, dg_lap, dg_lap, np.zeros_like(dg_lap)

    param = float(k_or_kappa)
    if kern == "yukawa":
        ek = np.exp(-param * r)
        g_val = -inv_4pi * ek * inv_r
        dg_dn = -inv_4pi * ek * (1.0 + param * r) * dot_n * inv_r3
        # Cancellation-free regular part: ek*(1 + k*r) - 1
        kr = param * r
        reg_fac = np.where(
            kr < 1e-3,
            -0.5 * kr * kr + (kr**3) / 3.0 - (kr**4) / 8.0,
            ek * (1.0 + kr) - 1.0,
        )
        dg_reg = -inv_4pi * reg_fac * dot_n * inv_r3
        return g_val, dg_dn, dg_lap, dg_reg

    if kern == "helmholtz":
        eik = np.exp(1j * param * r)
        g_val = -inv_4pi * eik * inv_r
        dg_dn = -inv_4pi * eik * (1.0 - 1j * param * r) * dot_n * inv_r3
        kr = param * r
        reg_fac = np.where(
            kr < 1e-3,
            0.5 * kr * kr + (1j / 3.0) * (kr**3) - (kr**4) / 8.0,
            eik * (1.0 - 1j * kr) - 1.0,
        )
        dg_reg = -inv_4pi * reg_fac * dot_n * inv_r3
        return g_val, dg_dn, dg_lap, dg_reg

    raise ValueError(f"unsupported kernel {kernel!r}")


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
    """Evaluate ``int_D G L u_p dy`` via Green's identity split into face + cap.

    ``face_nrm`` and ``cap_nrm`` must both point OUTWARD from the closed region
    ``D``. When ``subtract_constant=True``, uses the exact solid-angle
    cancellation identity:

    .. math::

        \\int_D G L u_p\\,dy
        = \\int_{\\partial D}
          \\left[G \\frac{\\partial u_p}{\\partial n}
          - \\frac{\\partial G_{\\text{Lap}}}{\\partial n}(u_p - u_p(x))
          - \\frac{\\partial G_{\\text{reg}}}{\\partial n} u_p\\right] dS,

    in which the ``Omega_D(x) u_p(x)`` self term cancels identically for EVERY
    ``x in R^3`` (strictly inside, strictly outside, on a face, edge, or corner).
    """
    is_complex = kernel.lower() == "helmholtz"
    zero: complex | float = 0.0j if is_complex else 0.0
    u_tgt = (
        float(particular_sol.eval_value_and_grad(target[None, :])[0][0])
        if subtract_constant
        else 0.0
    )

    def _eval_part(
        pts: np.ndarray, nrm: np.ndarray, wts: np.ndarray
    ) -> complex | float:
        if len(wts) == 0:
            return zero
        u_p, grad_u = particular_sol.eval_value_and_grad(pts)
        du_dn = np.sum(grad_u * nrm, axis=1)
        g_val, dg_dn, dg_lap_dn, dg_reg_dn = _eval_green_and_normal_deriv(
            target, pts, nrm, kernel, k_or_kappa
        )
        if subtract_constant:
            integrand = g_val * du_dn - dg_lap_dn * (u_p - u_tgt) - dg_reg_dn * u_p
        else:
            integrand = g_val * du_dn - dg_dn * u_p
        val = np.sum(wts * integrand)
        return complex(val) if is_complex else float(val)

    val_face = _eval_part(face_pts, face_nrm, face_wts)
    val_cap = _eval_part(cap_pts, cap_nrm, cap_wts)
    return val_face, val_cap


@dataclass(frozen=True)
class CurvedCapLayerData:
    """Boundary layer data on ``partial Omega cap K`` for BIE RHS fusion.

    Args:
        points: Surface quadrature nodes ``(n, 3)`` on ``partial Omega cap K``.
        normals: Outward domain unit normals ``(n, 3)``.
        weights: Surface quadrature weights ``(n,)``.
        u_p: Particular solution values ``u_p(y)`` of shape ``(n,)``.
        du_p_dn: Outward normal derivative ``partial_{n_Omega} u_p(y)``.
    """

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    u_p: np.ndarray
    du_p_dn: np.ndarray


@dataclass(frozen=True)
class ExteriorCapResult:
    """Output of :func:`exterior_cap_green_correction`.

    Args:
        total_correction: Exterior-cap subtraction ``-int_{K_ext} G f_tilde dy``.
        flat_face_contribution: Flat exterior box-face part.
        curved_cap_contribution: Curved surface-cap part.
        cap_layer_data: Standard ``(S, D)`` boundary layer data on the cap.
    """

    total_correction: np.ndarray
    flat_face_contribution: np.ndarray
    curved_cap_contribution: np.ndarray
    cap_layer_data: CurvedCapLayerData


def _point_in_box(pt: np.ndarray, box_min: np.ndarray, box_max: np.ndarray) -> bool:
    """Return True if ``pt`` lies inside ``[box_min, box_max]``."""
    return bool(np.all(pt >= box_min) and np.all(pt <= box_max))


def _eval_surface_batch_far(
    targets: np.ndarray,
    pts: np.ndarray,
    nrm: np.ndarray,
    wts: np.ndarray,
    u_p: np.ndarray,
    du_dn: np.ndarray,
    kernel: str,
    k_or_kappa: float,
) -> np.ndarray:
    """Vectorized Green surface integral for well-separated targets ``(M, 3)``."""
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    if len(wts) == 0 or len(targets) == 0:
        return np.zeros(len(targets), dtype=dtype)

    diff = targets[:, None, :] - pts[None, :, :]  # (M, N, 3)
    r2 = np.sum(diff * diff, axis=2)
    z_m = r2 <= 1e-290
    r2_s = np.where(z_m, 1.0, r2)
    r = np.sqrt(r2_s)
    inv_r = np.where(z_m, 0.0, 1.0 / r)
    inv_r3 = np.where(z_m, 0.0, 1.0 / (r * r2_s))
    dot_n = np.sum(diff * nrm[None, :, :], axis=2)
    inv_4pi = 1.0 / (4.0 * math.pi)

    if kern == "laplace":
        g_val = -inv_4pi * inv_r
        dg_dn = -inv_4pi * dot_n * inv_r3
    elif kern == "yukawa":
        p = float(k_or_kappa)
        ek = np.exp(-p * r)
        g_val = -inv_4pi * ek * inv_r
        dg_dn = -inv_4pi * ek * (1.0 + p * r) * dot_n * inv_r3
    else:
        p = float(k_or_kappa)
        eik = np.exp(1j * p * r)
        g_val = -inv_4pi * eik * inv_r
        dg_dn = -inv_4pi * eik * (1.0 - 1j * p * r) * dot_n * inv_r3

    w_du = wts * du_dn
    w_u = wts * u_p
    return g_val @ w_du - dg_dn @ w_u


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
    """Compute exact exterior-cap Green subtraction ``-int_{K_ext} G f_tilde dy``.

    Uses batched vectorized evaluation for far targets and distance-adaptive 2D
    separable composite-sinh quadrature + constant subtraction for near targets.

    Args:
        targets: Target coordinates ``(n_targets, 3)`` in ``Omega``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        particular_sol: Exact particular solution ``L u_p = f_tilde``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        quad_order: Base 1D Gauss-Legendre order for far subpanels.
        near_tol: Trigger ratio ``dist / box_diam`` for sinh near-singular rules.
        sinh_n_per: Gauss-Legendre order per sinh subsegment.
        flat_quad_order: Optional override for flat-face Gauss-Legendre order.
        cap_quad_order: Optional override for curved-cap Gauss-Legendre order.
        use_flat_sinh: Whether to enable composite-sinh on near flat faces.
        use_cap_sinh: Whether to enable composite-sinh on near curved caps.

    Returns:
        An :class:`ExteriorCapResult`.
    """
    kern = kernel.lower()
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    box_min = center - 0.5 * h
    box_max = center + 0.5 * h
    fq_ord = int(flat_quad_order) if flat_quad_order is not None else int(quad_order)
    cq_ord = int(cap_quad_order) if cap_quad_order is not None else int(quad_order)
    bquad = (
        boundary_quad
        if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )

    if len(bquad.cap_weights) > 0:
        cap_u, cap_grad = particular_sol.eval_value_and_grad(bquad.cap_points)
        cap_du_dn = np.sum(cap_grad * bquad.cap_normals, axis=1)
    else:
        cap_u = np.empty(0, dtype=np.float64)
        cap_du_dn = np.empty(0, dtype=np.float64)
    layer_data = CurvedCapLayerData(
        points=bquad.cap_points,
        normals=bquad.cap_normals,
        weights=bquad.cap_weights,
        u_p=cap_u,
        du_p_dn=cap_du_dn,
    )

    dtype = np.complex128 if kern == "helmholtz" else np.float64
    flat_out = np.zeros(len(tgts), dtype=dtype)
    cap_out = np.zeros(len(tgts), dtype=dtype)
    box_diam = math.sqrt(3.0) * h

    d_box_all = np.linalg.norm(
        np.maximum(
            np.maximum(box_min[None, :] - tgts, 0.0), tgts - box_max[None, :]
        ),
        axis=1,
    )
    far_mask = d_box_all >= near_tol * box_diam
    near_indices = np.nonzero(~far_mask)[0]

    # 1. Vectorized far targets
    if np.any(far_mask):
        far_tgts = tgts[far_mask]
        if len(bquad.ext_face_weights) > 0:
            fu, fg = particular_sol.eval_value_and_grad(bquad.ext_face_points)
            fdu = np.sum(fg * bquad.ext_face_normals, axis=1)
            flat_out[far_mask] = -_eval_surface_batch_far(
                far_tgts,
                bquad.ext_face_points,
                bquad.ext_face_normals,
                bquad.ext_face_weights,
                fu,
                fdu,
                kern,
                k_or_kappa,
            )
        if len(bquad.cap_weights) > 0:
            # Outward from K_ext = -n_Omega -> du_dn_ext = -cap_du_dn
            cap_out[far_mask] = -_eval_surface_batch_far(
                far_tgts,
                bquad.cap_points,
                -bquad.cap_normals,
                bquad.cap_weights,
                cap_u,
                -cap_du_dn,
                kern,
                k_or_kappa,
            )

    # 2. Near targets: reuse precomputed faces/cap whenever dist >= 0.65 * h via
    #    vectorized GEMM, invoking composite-sinh ONLY on faces/caps genuinely close!
    if len(near_indices) > 0:
        n_tgts = tgts[near_indices]
        u_tgt_near, _ = particular_sol.eval_value_and_grad(n_tgts)
        # Targets in Omega are outside K_ext; zeroing ut when well separated from
        # partial K_ext avoids O(eps / (1-theta)) roundoff on tiny exterior caps.
        kext_pts_list = []
        if len(bquad.ext_face_points) > 0:
            kext_pts_list.append(bquad.ext_face_points)
        if len(bquad.cap_points) > 0:
            kext_pts_list.append(bquad.cap_points)
        if kext_pts_list:
            kext_all = np.vstack(kext_pts_list)
            kext_min = np.min(kext_all, axis=0)
            kext_max = np.max(kext_all, axis=0)
            d_kext = np.linalg.norm(
                np.maximum(
                    np.maximum(kext_min[None, :] - n_tgts, 0.0),
                    n_tgts - kext_max[None, :],
                ),
                axis=1,
            )
            u_tgt_near = np.where(d_kext >= 0.05 * h, 0.0, u_tgt_near)
        inv_4pi = 1.0 / (4.0 * math.pi)
        param = float(k_or_kappa)
        panel_cut = 0.65 * h

        def _eval_panel_batch_const_sub(
            tx: np.ndarray,
            ut: np.ndarray,
            pp: np.ndarray,
            nn: np.ndarray,
            ww: np.ndarray,
            up: np.ndarray,
            dup: np.ndarray,
        ) -> np.ndarray:
            diff = tx[:, None, :] - pp[None, :, :]
            r2 = np.sum(diff * diff, axis=2)
            z_m = r2 <= 1e-290
            r2_s = np.where(z_m, 1.0, r2)
            r = np.sqrt(r2_s)
            inv_r = np.where(z_m, 0.0, 1.0 / r)
            inv_r3 = np.where(z_m, 0.0, 1.0 / (r * r2_s))
            dot_n = np.sum(diff * nn[None, :, :], axis=2)
            dg_lap = -inv_4pi * dot_n * inv_r3
            if kern == "laplace":
                g_m = -inv_4pi * inv_r
                return g_m @ (ww * dup) - dg_lap @ (ww * up) + ut * (dg_lap @ ww)
            if kern == "yukawa":
                ek = np.exp(-param * r)
                g_m = -inv_4pi * ek * inv_r
                dg_reg = -inv_4pi * (ek * (1.0 + param * r) - 1.0) * dot_n * inv_r3
            else:
                eik = np.exp(1j * param * r)
                g_m = -inv_4pi * eik * inv_r
                dg_reg = (
                    -inv_4pi * (eik * (1.0 - 1j * param * r) - 1.0) * dot_n * inv_r3
                )
            return (
                g_m @ (ww * dup)
                - dg_lap @ (ww * up)
                + ut * (dg_lap @ ww)
                - dg_reg @ (ww * up)
            )

        acc_face = np.zeros(len(near_indices), dtype=dtype)
        for axis, side, pf, nf, wf in bquad.ext_faces_by_side:
            f_min = np.min(pf, axis=0)
            f_max = np.max(pf, axis=0)
            df_all = np.linalg.norm(
                np.maximum(
                    np.maximum(f_min[None, :] - n_tgts, 0.0), n_tgts - f_max[None, :]
                ),
                axis=1,
            )
            f_far = df_all >= panel_cut
            f_near = ~f_far
            fcoord = float(box_min[axis] if side < 0 else box_max[axis])
            fp_fast = particular_sol.precompute_axis_face_polys(axis, fcoord, side)
            if np.any(f_far):
                if fp_fast is not None:
                    uf, duf = particular_sol.eval_axis_face_val_and_du_dn(
                        axis, fp_fast[0], fp_fast[1], pf
                    )
                else:
                    uf, gf = particular_sol.eval_value_and_grad(pf)
                    duf = np.sum(gf * nf, axis=1)
                acc_face[f_far] += _eval_panel_batch_const_sub(
                    n_tgts[f_far], u_tgt_near[f_far], pf, nf, wf, uf, duf
                )
            if np.any(f_near) and not use_flat_sinh:
                pf_o, nf_o, wf_o = (
                    (pf, nf, wf)
                    if fq_ord == quad_order
                    else _face_quadrature(
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        +1.0,
                        fq_ord,
                        target=None,
                    )
                )
                if len(wf_o) > 0:
                    if fp_fast is not None:
                        uf_o, duf_o = particular_sol.eval_axis_face_val_and_du_dn(
                            axis, fp_fast[0], fp_fast[1], pf_o
                        )
                    else:
                        uf_o, gf_o = particular_sol.eval_value_and_grad(pf_o)
                        duf_o = np.sum(gf_o * nf_o, axis=1)
                    acc_face[f_near] += _eval_panel_batch_const_sub(
                        n_tgts[f_near],
                        u_tgt_near[f_near],
                        pf_o,
                        nf_o,
                        wf_o,
                        uf_o,
                        duf_o,
                    )
            elif np.any(f_near):
                for loc_i in np.nonzero(f_near)[0]:
                    x_t = n_tgts[loc_i]
                    ut_i = float(u_tgt_near[loc_i])
                    pq, nq, wq = _face_quadrature(
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        +1.0,
                        fq_ord,
                        target=x_t,
                        sinh_n_per=sinh_n_per,
                    )
                    if len(wq) == 0:
                        continue
                    if fp_fast is not None:
                        uq, duq = particular_sol.eval_axis_face_val_and_du_dn(
                            axis, fp_fast[0], fp_fast[1], pq
                        )
                    else:
                        uq, gq = particular_sol.eval_value_and_grad(pq)
                        duq = np.sum(gq * nq, axis=1)
                    g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                        x_t, pq, nq, kern, k_or_kappa
                    )
                    acc_face[loc_i] += np.sum(
                        wq * (g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq)
                    )

        acc_cap = np.zeros(len(near_indices), dtype=dtype)
        if len(bquad.cap_weights) > 0:
            c_min = np.min(bquad.cap_points, axis=0)
            c_max = np.max(bquad.cap_points, axis=0)
            dc_all = np.linalg.norm(
                np.maximum(
                    np.maximum(c_min[None, :] - n_tgts, 0.0), n_tgts - c_max[None, :]
                ),
                axis=1,
            )
            c_far = dc_all >= panel_cut
            c_near = ~c_far
            if np.any(c_far):
                acc_cap[c_far] += _eval_panel_batch_const_sub(
                    n_tgts[c_far],
                    u_tgt_near[c_far],
                    bquad.cap_points,
                    -bquad.cap_normals,
                    bquad.cap_weights,
                    cap_u,
                    -cap_du_dn,
                )
            if np.any(c_near) and not use_cap_sinh:
                if cq_ord == quad_order:
                    cp_o, cn_o, cw_o, cu_o, cdu_o = (
                        bquad.cap_points,
                        -bquad.cap_normals,
                        bquad.cap_weights,
                        cap_u,
                        -cap_du_dn,
                    )
                else:
                    cp_o, cn_raw, cw_o = _curved_cap_quadrature(
                        box_min, box_max, domain, cq_ord, target=None
                    )
                    cn_o = -cn_raw
                    cu_o, cg_o = particular_sol.eval_value_and_grad(cp_o)
                    cdu_o = np.sum(cg_o * cn_o, axis=1)
                if len(cw_o) > 0:
                    acc_cap[c_near] += _eval_panel_batch_const_sub(
                        n_tgts[c_near],
                        u_tgt_near[c_near],
                        cp_o,
                        cn_o,
                        cw_o,
                        cu_o,
                        cdu_o,
                    )
            elif np.any(c_near):
                for loc_i in np.nonzero(c_near)[0]:
                    x_t = n_tgts[loc_i]
                    ut_i = float(u_tgt_near[loc_i])
                    cq, cnq, cwq = _curved_cap_quadrature(
                        box_min,
                        box_max,
                        domain,
                        cq_ord,
                        target=x_t,
                        sinh_n_per=sinh_n_per,
                    )
                    if len(cwq) == 0:
                        continue
                    uq, gq = particular_sol.eval_value_and_grad(cq)
                    duq = np.sum(gq * (-cnq), axis=1)
                    g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                        x_t, cq, -cnq, kern, k_or_kappa
                    )
                    acc_cap[loc_i] += np.sum(
                        cwq * (g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq)
                    )

        flat_out[near_indices] = -acc_face
        cap_out[near_indices] = -acc_cap

    return ExteriorCapResult(
        total_correction=flat_out + cap_out,
        flat_face_contribution=flat_out,
        curved_cap_contribution=cap_out,
        cap_layer_data=layer_data,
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
    """Evaluate exact full-box volume potential ``int_K G(x-y) f_tilde(y) dy``.

    Precomputes the 6 base Gauss-Legendre face rules ONCE per box and evaluates
    every ``(target, face)`` pair with ``dist_face >= 1.25 * face_diam`` via
    batched vectorized BLAS matmuls, invoking composite-sinh / Duffy quadrature
    strictly on the 1--3 faces genuinely near each target. Uses the exact
    solid-angle cancellation identity so targets on faces, edges, or corners
    of ``K`` are evaluated without jump errors.
    """
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    h = float(box_width)
    box_min = box_center - 0.5 * h
    box_max = box_center + 0.5 * h
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    out = np.zeros(len(tgts), dtype=dtype)
    if len(tgts) == 0:
        return out

    box_diam = math.sqrt(3.0) * h

    # Precompute all 6 faces' base GL nodes ONCE per box so any target at
    # dist_face >= 0.55 * h is evaluated via a single BLAS matmul!
    base_face_ord = (
        int(flat_quad_order) if flat_quad_order is not None else max(quad_order, 16)
    )
    t, w = _cached_leggauss(base_face_ord)
    face_data: list[
        tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for axis in range(3):
        other = [d for d in range(3) if d != axis]
        ug = 0.5 * h * t + box_center[other[0]]
        vg = 0.5 * h * t + box_center[other[1]]
        wu = 0.5 * h * w
        uu, vv = np.meshgrid(ug, vg, indexing="ij")
        wf = np.outer(wu, wu).ravel()
        for side, coord in ((-1, float(box_min[axis])), (1, float(box_max[axis]))):
            pf = _assemble_3d_points(axis, coord, uu.ravel(), vv.ravel())
            nf = np.zeros_like(pf)
            nf[:, axis] = float(side)
            fp_fast = particular_sol.precompute_axis_face_polys(axis, coord, side)
            if fp_fast is not None:
                uf, duf = particular_sol.eval_axis_face_val_and_du_dn(
                    axis, fp_fast[0], fp_fast[1], pf
                )
            else:
                uf, gf = particular_sol.eval_value_and_grad(pf)
                duf = np.sum(gf * nf, axis=1)
            face_data.append((axis, side, pf, nf, wf, uf, duf))

    d_box_all = np.linalg.norm(
        np.maximum(
            np.maximum(box_min[None, :] - tgts, 0.0), tgts - box_max[None, :]
        ),
        axis=1,
    )
    far_mask = d_box_all >= near_tol * box_diam
    near_mask = ~far_mask

    # 1. Far targets: all 6 faces in one batched GEMV (no constant subtraction)
    if np.any(far_mask):
        b_pts = np.vstack([fd[2] for fd in face_data])
        b_nrm = np.vstack([fd[3] for fd in face_data])
        b_wts = np.concatenate([fd[4] for fd in face_data])
        b_u = np.concatenate([fd[5] for fd in face_data])
        b_du = np.concatenate([fd[6] for fd in face_data])
        out[far_mask] = _eval_surface_batch_far(
            tgts[far_mask], b_pts, b_nrm, b_wts, b_u, b_du, kern, k_or_kappa
        )

    # 2. Near / inside targets: exact solid-angle cancellation identity!
    #    int_K G L u_p = sum_F int_F [G du/dn - dG_lap/dn (u-u(x)) - dG_reg/dn u] dS
    if not np.any(near_mask):
        return out

    near_idx = np.nonzero(near_mask)[0]
    n_tgts = tgts[near_idx]
    u_tgt_near, _ = particular_sol.eval_value_and_grad(n_tgts)
    inv_4pi = 1.0 / (4.0 * math.pi)
    param = float(k_or_kappa)
    acc_near = np.zeros(len(near_idx), dtype=dtype)
    face_sinh_cut = 0.55 * h

    for axis, side, pf, nf, wf, uf, duf in face_data:
        other = [d for d in range(3) if d != axis]
        fcoord = float(box_min[axis] if side < 0 else box_max[axis])
        du_v = np.maximum(
            np.maximum(box_min[other[0]] - n_tgts[:, other[0]], 0.0),
            n_tgts[:, other[0]] - box_max[other[0]],
        )
        dv_v = np.maximum(
            np.maximum(box_min[other[1]] - n_tgts[:, other[1]], 0.0),
            n_tgts[:, other[1]] - box_max[other[1]],
        )
        dp_v = np.abs(n_tgts[:, axis] - fcoord)
        df_all = np.sqrt(du_v * du_v + dv_v * dv_v + dp_v * dp_v)

        f_far = (
            np.ones(len(n_tgts), dtype=bool)
            if not use_flat_sinh
            else (df_all >= face_sinh_cut)
        )
        f_near = ~f_far

        # Vectorized batched evaluation for all targets far from THIS face!
        if np.any(f_far):
            tx = n_tgts[f_far]
            ut = u_tgt_near[f_far]
            diff = tx[:, None, :] - pf[None, :, :]
            r2 = np.sum(diff * diff, axis=2)
            z_m = r2 <= 1e-290
            r2_s = np.where(z_m, 1.0, r2)
            r = np.sqrt(r2_s)
            inv_r = np.where(z_m, 0.0, 1.0 / r)
            inv_r3 = np.where(z_m, 0.0, 1.0 / (r * r2_s))
            dot_n = np.sum(diff * nf[None, :, :], axis=2)
            dg_lap = -inv_4pi * dot_n * inv_r3
            if kern == "laplace":
                g_m = -inv_4pi * inv_r
                dg_reg = 0.0
            elif kern == "yukawa":
                ek = np.exp(-param * r)
                g_m = -inv_4pi * ek * inv_r
                dg_reg = -inv_4pi * (ek * (1.0 + param * r) - 1.0) * dot_n * inv_r3
            else:
                eik = np.exp(1j * param * r)
                g_m = -inv_4pi * eik * inv_r
                dg_reg = (
                    -inv_4pi * (eik * (1.0 - 1j * param * r) - 1.0) * dot_n * inv_r3
                )
            # int [G du/dn - dG_lap/dn (u - u(x)) - dG_reg/dn u] dS
            # = G@(wf*duf) - dG_lap@(wf*uf) + u(x)*(dG_lap@wf) - dG_reg@(wf*uf)
            val_f = g_m @ (wf * duf) - dg_lap @ (wf * uf) + ut * (dg_lap @ wf)
            if kern != "laplace":
                val_f = val_f - dg_reg @ (wf * uf)
            acc_near[f_far] += val_f

        # Composite-sinh / Duffy ONLY for targets genuinely close to THIS face!
        face_polys = particular_sol.precompute_axis_face_polys(axis, fcoord, side)
        for loc_i in np.nonzero(f_near)[0]:
            x_t = n_tgts[loc_i]
            ut_i = float(u_tgt_near[loc_i])
            p_q, n_q, w_q = _plain_face_quadrature_near(
                x_t, box_min, box_max, axis, side, quad_order, sinh_n_per=sinh_n_per
            )
            if face_polys is not None:
                uq, duq = particular_sol.eval_axis_face_val_and_du_dn(
                    axis, face_polys[0], face_polys[1], p_q
                )
            else:
                uq, gq = particular_sol.eval_value_and_grad(p_q)
                duq = np.sum(gq * n_q, axis=1)
            g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                x_t, p_q, n_q, kern, k_or_kappa
            )
            integ = g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq
            acc_near[loc_i] += np.sum(w_q * integ)

    out[near_idx] = acc_near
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
    """Route 1: Direct interior Green potential on ``partial K_in``.

    Evaluates ``int_{K_in} G(x-y) f_tilde(y) dy`` directly via Green's second
    identity on ``partial K_in`` with a normal-aligned Cauchy-zero particular
    solution centered at ``c_in`` and distance-adaptive 2D composite-sinh
    quadrature on near clipped faces and curved caps.

    Args:
        targets: Target coordinates ``(n_targets, 3)``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        monomial_coeffs: Box-local degree-``q`` polynomial coefficients.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        quad_order: Base 1D Gauss-Legendre order.
        near_tol: Trigger ratio ``dist / box_diam`` for sinh near-singular rules.
        sinh_n_per: Gauss-Legendre order per sinh subsegment.
        flat_quad_order: Optional override for flat-face Gauss-Legendre order.
        cap_quad_order: Optional override for curved-cap Gauss-Legendre order.
        use_flat_sinh: Whether to enable composite-sinh on near flat faces.
        use_cap_sinh: Whether to enable composite-sinh on near curved caps.

    Returns:
        Volume potential array of shape ``(n_targets,)``.
    """
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    box_min = center - 0.5 * h
    box_max = center + 0.5 * h
    fq_ord = int(flat_quad_order) if flat_quad_order is not None else int(quad_order)
    cq_ord = int(cap_quad_order) if cap_quad_order is not None else int(quad_order)
    kern = kernel.lower()
    bquad = (
        boundary_quad
        if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    if bquad.volume_fraction <= 0.0:
        return np.zeros(len(tgts), dtype=dtype)

    rot = _orthonormal_frame_from_normal(bquad.mean_normal)
    c_sliver = _recenter_and_rotate_monomial(
        monomial_coeffs,
        center,
        0.5 * h,
        bquad.interior_centroid,
        0.5 * h,
        rotation=rot,
    )
    psol = polynomial_particular_solution(
        c_sliver,
        kern,
        k_or_kappa,
        box_width=h,
        center=bquad.interior_centroid,
        mode="normal_aligned",
        rotation=rot,
    )

    out = np.zeros(len(tgts), dtype=dtype)
    box_diam = math.sqrt(3.0) * h
    d_box_all = np.linalg.norm(
        np.maximum(
            np.maximum(box_min[None, :] - tgts, 0.0), tgts - box_max[None, :]
        ),
        axis=1,
    )
    far_mask = d_box_all >= near_tol * box_diam
    near_indices = np.nonzero(~far_mask)[0]

    # 1. Vectorized far targets
    if np.any(far_mask):
        far_tgts = tgts[far_mask]
        if len(bquad.in_face_weights) > 0:
            fu, fg = psol.eval_value_and_grad(bquad.in_face_points)
            fdu = np.sum(fg * bquad.in_face_normals, axis=1)
            out[far_mask] += _eval_surface_batch_far(
                far_tgts,
                bquad.in_face_points,
                bquad.in_face_normals,
                bquad.in_face_weights,
                fu,
                fdu,
                kern,
                k_or_kappa,
            )
        if len(bquad.cap_weights) > 0:
            cu, cg = psol.eval_value_and_grad(bquad.cap_points)
            cdu = np.sum(cg * bquad.cap_normals, axis=1)
            out[far_mask] += _eval_surface_batch_far(
                far_tgts,
                bquad.cap_points,
                bquad.cap_normals,
                bquad.cap_weights,
                cu,
                cdu,
                kern,
                k_or_kappa,
            )

    # 2. Near targets: selective per-face/cap sinh refinement + vectorized GEMM
    #    on non-touching panels; uses exact solid-angle cancellation identity!
    if len(near_indices) > 0:
        n_tgts = tgts[near_indices]
        u_tgt_near, _ = psol.eval_value_and_grad(n_tgts)
        # Outside K_in (well away from partial K_in), int dG_lap/dn = 0 identically;
        # zeroing ut prevents O(eps / theta) roundoff cancellation on tiny slivers.
        kin_pts_list = []
        if len(bquad.in_face_points) > 0:
            kin_pts_list.append(bquad.in_face_points)
        if len(bquad.cap_points) > 0:
            kin_pts_list.append(bquad.cap_points)
        if kin_pts_list:
            kin_all = np.vstack(kin_pts_list)
            kin_min = np.min(kin_all, axis=0)
            kin_max = np.max(kin_all, axis=0)
            d_kin = np.linalg.norm(
                np.maximum(
                    np.maximum(kin_min[None, :] - n_tgts, 0.0),
                    n_tgts - kin_max[None, :],
                ),
                axis=1,
            )
            u_tgt_near = np.where(d_kin >= 0.05 * h, 0.0, u_tgt_near)
        inv_4pi = 1.0 / (4.0 * math.pi)
        param = float(k_or_kappa)
        panel_cut = 0.65 * h

        def _eval_panel_batch_in(
            tx: np.ndarray,
            ut: np.ndarray,
            pp: np.ndarray,
            nn: np.ndarray,
            ww: np.ndarray,
            up: np.ndarray,
            dup: np.ndarray,
        ) -> np.ndarray:
            diff = tx[:, None, :] - pp[None, :, :]
            r2 = np.sum(diff * diff, axis=2)
            z_m = r2 <= 1e-290
            r2_s = np.where(z_m, 1.0, r2)
            r = np.sqrt(r2_s)
            inv_r = np.where(z_m, 0.0, 1.0 / r)
            inv_r3 = np.where(z_m, 0.0, 1.0 / (r * r2_s))
            dot_n = np.sum(diff * nn[None, :, :], axis=2)
            dg_lap = -inv_4pi * dot_n * inv_r3
            if kern == "laplace":
                g_m = -inv_4pi * inv_r
                return g_m @ (ww * dup) - dg_lap @ (ww * up) + ut * (dg_lap @ ww)
            if kern == "yukawa":
                ek = np.exp(-param * r)
                g_m = -inv_4pi * ek * inv_r
                dg_reg = -inv_4pi * (ek * (1.0 + param * r) - 1.0) * dot_n * inv_r3
            else:
                eik = np.exp(1j * param * r)
                g_m = -inv_4pi * eik * inv_r
                dg_reg = (
                    -inv_4pi * (eik * (1.0 - 1j * param * r) - 1.0) * dot_n * inv_r3
                )
            return (
                g_m @ (ww * dup)
                - dg_lap @ (ww * up)
                + ut * (dg_lap @ ww)
                - dg_reg @ (ww * up)
            )

        acc_near = np.zeros(len(near_indices), dtype=dtype)
        for axis, side, pf, nf, wf in bquad.in_faces_by_side:
            f_min = np.min(pf, axis=0)
            f_max = np.max(pf, axis=0)
            df_all = np.linalg.norm(
                np.maximum(
                    np.maximum(f_min[None, :] - n_tgts, 0.0), n_tgts - f_max[None, :]
                ),
                axis=1,
            )
            f_far = df_all >= panel_cut
            f_near = ~f_far
            if np.any(f_far):
                uf, gf = psol.eval_value_and_grad(pf)
                duf = np.sum(gf * nf, axis=1)
                acc_near[f_far] += _eval_panel_batch_in(
                    n_tgts[f_far], u_tgt_near[f_far], pf, nf, wf, uf, duf
                )
            if np.any(f_near) and not use_flat_sinh:
                pf_o, nf_o, wf_o = (
                    (pf, nf, wf)
                    if fq_ord == quad_order
                    else _face_quadrature(
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        -1.0,
                        fq_ord,
                        target=None,
                    )
                )
                if len(wf_o) > 0:
                    uf_o, gf_o = psol.eval_value_and_grad(pf_o)
                    duf_o = np.sum(gf_o * nf_o, axis=1)
                    acc_near[f_near] += _eval_panel_batch_in(
                        n_tgts[f_near],
                        u_tgt_near[f_near],
                        pf_o,
                        nf_o,
                        wf_o,
                        uf_o,
                        duf_o,
                    )
            elif np.any(f_near):
                for loc_i in np.nonzero(f_near)[0]:
                    x_t = n_tgts[loc_i]
                    ut_i = float(u_tgt_near[loc_i])
                    pq, nq, wq = _face_quadrature(
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        -1.0,
                        fq_ord,
                        target=x_t,
                        sinh_n_per=sinh_n_per,
                    )
                    if len(wq) == 0:
                        continue
                    uq, gq = psol.eval_value_and_grad(pq)
                    duq = np.sum(gq * nq, axis=1)
                    g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                        x_t, pq, nq, kern, k_or_kappa
                    )
                    acc_near[loc_i] += np.sum(
                        wq * (g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq)
                    )

        if len(bquad.cap_weights) > 0:
            c_min = np.min(bquad.cap_points, axis=0)
            c_max = np.max(bquad.cap_points, axis=0)
            dc_all = np.linalg.norm(
                np.maximum(
                    np.maximum(c_min[None, :] - n_tgts, 0.0), n_tgts - c_max[None, :]
                ),
                axis=1,
            )
            c_far = dc_all >= panel_cut
            c_near = ~c_far
            if np.any(c_far):
                cu, cg = psol.eval_value_and_grad(bquad.cap_points)
                cdu = np.sum(cg * bquad.cap_normals, axis=1)
                acc_near[c_far] += _eval_panel_batch_in(
                    n_tgts[c_far],
                    u_tgt_near[c_far],
                    bquad.cap_points,
                    bquad.cap_normals,
                    bquad.cap_weights,
                    cu,
                    cdu,
                )
            if np.any(c_near) and not use_cap_sinh:
                cp_o, cn_o, cw_o = (
                    (bquad.cap_points, bquad.cap_normals, bquad.cap_weights)
                    if cq_ord == quad_order
                    else _curved_cap_quadrature(
                        box_min, box_max, domain, cq_ord, target=None
                    )
                )
                if len(cw_o) > 0:
                    cu_o, cg_o = psol.eval_value_and_grad(cp_o)
                    cdu_o = np.sum(cg_o * cn_o, axis=1)
                    acc_near[c_near] += _eval_panel_batch_in(
                        n_tgts[c_near],
                        u_tgt_near[c_near],
                        cp_o,
                        cn_o,
                        cw_o,
                        cu_o,
                        cdu_o,
                    )
            elif np.any(c_near):
                for loc_i in np.nonzero(c_near)[0]:
                    x_t = n_tgts[loc_i]
                    ut_i = float(u_tgt_near[loc_i])
                    cq, cnq, cwq = _curved_cap_quadrature(
                        box_min,
                        box_max,
                        domain,
                        cq_ord,
                        target=x_t,
                        sinh_n_per=sinh_n_per,
                    )
                    if len(cwq) == 0:
                        continue
                    uq, gq = psol.eval_value_and_grad(cq)
                    duq = np.sum(gq * cnq, axis=1)
                    g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                        x_t, cq, cnq, kern, k_or_kappa
                    )
                    acc_near[loc_i] += np.sum(
                        cwq * (g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq)
                    )

        out[near_indices] = acc_near
    return out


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
    """Evaluate cut-cell potential via Route 1, Route 2, or ``theta=0.5`` switch.

    - ``route="interior"`` (Route 1): direct interior Green on ``partial K_in``.
    - ``route="exterior_cap"`` (Route 2): full box minus exterior cap.
    - ``route="dual_switch"``: selects Route 1 when ``theta < switch_threshold``
      (eliminating sliver cancellation) and Route 2 when ``theta >= threshold``
      (keeping clipped flat faces outside ``Omega``).

    Args:
        targets: Target coordinates ``(n_targets, 3)``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        monomial_coeffs: Box-local degree-``q`` polynomial coefficients.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        route: ``"dual_switch"``, ``"interior"``, or ``"exterior_cap"``.
        switch_threshold: Volume-fraction threshold (default ``0.5``).
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        quad_order: Base 1D Gauss-Legendre order.
        near_tol: Trigger ratio ``dist / box_diam`` for sinh quadrature.
        sinh_n_per: Gauss-Legendre order per sinh subsegment.
        flat_quad_order: Optional override for flat-face Gauss-Legendre order.
        cap_quad_order: Optional override for curved-cap Gauss-Legendre order.
        use_flat_sinh: Whether to enable composite-sinh on near flat faces.
        use_cap_sinh: Whether to enable composite-sinh on near curved caps.

    Returns:
        Tuple ``(potential, selected_route, volume_fraction)``.
    """
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    bquad = (
        boundary_quad
        if boundary_quad is not None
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
            targets,
            center,
            h,
            domain,
            monomial_coeffs,
            kernel,
            k_or_kappa,
            boundary_quad=bquad,
            quad_order=quad_order,
            near_tol=near_tol,
            sinh_n_per=sinh_n_per,
            flat_quad_order=flat_quad_order,
            cap_quad_order=cap_quad_order,
            use_flat_sinh=use_flat_sinh,
            use_cap_sinh=use_cap_sinh,
        )
        return pot, "interior", theta

    psol_box = polynomial_particular_solution(
        monomial_coeffs, kernel, k_or_kappa, box_width=h, center=center
    )
    full_box = _full_box_green_potential(
        targets,
        center,
        h,
        psol_box,
        kernel,
        k_or_kappa,
        quad_order=quad_order,
        near_tol=near_tol,
        sinh_n_per=sinh_n_per,
        flat_quad_order=flat_quad_order,
        use_flat_sinh=use_flat_sinh,
    )
    if 1.0 - theta < 0.25 and theta < 1.0:
        rot = _orthonormal_frame_from_normal(bquad.mean_normal)
        c_ext = _recenter_and_rotate_monomial(
            monomial_coeffs,
            center,
            0.5 * h,
            bquad.exterior_centroid,
            0.5 * h,
            rotation=rot,
        )
        psol_ext = polynomial_particular_solution(
            c_ext,
            kernel,
            k_or_kappa,
            box_width=h,
            center=bquad.exterior_centroid,
            mode="normal_aligned",
            rotation=rot,
        )
    else:
        psol_ext = psol_box

    ext_res = exterior_cap_green_correction(
        targets,
        center,
        h,
        domain,
        psol_ext,
        kernel,
        k_or_kappa,
        boundary_quad=bquad,
        quad_order=quad_order,
        near_tol=near_tol,
        sinh_n_per=sinh_n_per,
        flat_quad_order=flat_quad_order,
        cap_quad_order=cap_quad_order,
        use_flat_sinh=use_flat_sinh,
        use_cap_sinh=use_cap_sinh,
    )
    return full_box + ext_res.total_correction, "exterior_cap", theta
