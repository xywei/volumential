# SPDX-License-Identifier: MIT
"""Coupled 3D cut-cell Dirichlet BVP solver and work-overhead estimator."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm.cutcell_high_order_bvp.bie import (
    IntrinsicBIEOperator,
    build_intrinsic_bie_operator,
)
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D
from volumential.fmm.cutcell_high_order_bvp.extension import (
    _validate_extension_reg_args,
    fit_legendre_agglomerated_extension,
)
from volumential.fmm.cutcell_high_order_bvp.particular import (
    ParticularSolution,
    polynomial_particular_solution,
)
from volumential.fmm.cutcell_high_order_bvp.volume import (
    _classify_grid_boxes,
    _eval_full_boxes_fast,
    _fit_monomial_on_interior_box_with_residual,
    _resolve_cutcell_quadrature_orders,
    solve_cutcell_volume_potential_3d,
)


if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class BVPResult3D:
    """Output of :func:`solve_cutcell_bvp_3d`."""

    solution: np.ndarray
    particular_potential: np.ndarray
    homogeneous_potential: np.ndarray
    mode: str
    box_width: float
    n_active_boxes: int
    n_cut_boxes: int
    max_condition_number: float
    bie_boundary_residual: float
    cost_scope: str = "full_bvp_with_exact_cap_and_bie"
    bie_offnode_residual: float = 0.0
    gauss_identity_error: float = 0.0
    max_fit_residual: float = 0.0
    max_divergence_defect: float = 0.0


def _solve_bie_for_particular(
    op: IntrinsicBIEOperator,
    dirichlet_bc_fn: Callable[[np.ndarray], np.ndarray],
    tgts: np.ndarray,
    u_part_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Solve homogeneous BIE from concatenated ``[tgts, surf_pts, off_pts]``
    potential."""
    n_t, n_s, n_off = len(tgts), len(op.boundary_points), len(
        op.offnode_boundary_points
    )
    u_part_tgt = u_part_all[:n_t]
    g_res = dirichlet_bc_fn(op.boundary_points) - u_part_all[n_t : n_t + n_s]
    u_bie, b_res = op.solve_and_evaluate(g_res, tgts, warn_tol=None)
    if n_off > 0:
        g_off_res = dirichlet_bc_fn(
            op.offnode_boundary_points
        ) - u_part_all[n_t + n_s :]
        offnode_res = op.evaluate_offnode_residual(
            g_res, offnode_data=g_off_res, warn_tol=None
        )
    else:
        offnode_res = op.evaluate_offnode_residual(g_res, warn_tol=None)
    if offnode_res > 1e-8:
        warnings.warn(
            f"BIE off-node boundary residual bie_offnode_residual={offnode_res:.2e} "
            "exceeds 1.0e-8; increase bie_order or duffy_order to resolve boundary "
            "data.",
            UserWarning, stacklevel=3,
        )
    return u_part_tgt, u_bie, b_res, offnode_res


def solve_cutcell_bvp_3d(
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_bc_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    n_per_axis: int = 8,
    degree: int = 8,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    mode: str = "fused_cap_bie",
    quad_order: int | None = None,
    near_tol: float = 1.5,
    sinh_n_per: int | None = None,
    cond_target: float = 200.0,
    bie_operator: IntrinsicBIEOperator | None = None,
    bie_order: int | None = None,
    duffy_order: int | str = "auto",
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    noise_floor: float = 0.0,
    extension_reg: str = "none",
    sobolev_order: float = 2.0,
    reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
) -> BVPResult3D:
    """Solve 3D interior Dirichlet BVP ``L u = f`` in ``Omega``, ``u = g`` on wall.
    """
    if mode not in {"extension_only", "fused_cap_bie"}:
        raise ValueError(f"unsupported BVP mode {mode!r}")
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    kern = kernel.lower()
    op = (
        bie_operator
        if bie_operator is not None
        else build_intrinsic_bie_operator(
            domain, kern, k_or_kappa, bie_order=bie_order, duffy_order=duffy_order
        )
    )
    surf_pts, off_pts = op.boundary_points, op.offnode_boundary_points

    if mode == "fused_cap_bie":
        eff_ext_reg, eff_nf, eff_lam = extension_reg, noise_floor, reg_lambda
        if extension_reg != "none":
            warnings.warn(
                f"extension_reg={extension_reg!r} targets exterior extrapolation in "
                "mode='extension_only' and is bypassed in mode='fused_cap_bie'.",
                UserWarning, stacklevel=2,
            )
            eff_ext_reg, eff_nf, eff_lam = "none", 0.0, None
        _, h_est, _, _ = _classify_grid_boxes(
            domain, n_per_axis, grid_offset=grid_offset
        )
        inner_surf = surf_pts - 1e-11 * h_est * domain.outward_normal(surf_pts)
        all_pts = (
            np.vstack([
                tgts, inner_surf,
                off_pts - 1e-11 * h_est * domain.outward_normal(off_pts)
            ])
            if len(off_pts) > 0
            else np.vstack([tgts, inner_surf])
        )
        vol = solve_cutcell_volume_potential_3d(
            domain, source_fn, all_pts, n_per_axis=n_per_axis, degree=degree,
            kernel=kern, k_or_kappa=k_or_kappa, quad_order=quad_order,
            near_tol=near_tol,
            sinh_n_per=sinh_n_per, cond_target=cond_target, grid_offset=grid_offset,
            noise_floor=eff_nf, extension_reg=eff_ext_reg,
            sobolev_order=sobolev_order,
            reg_lambda=eff_lam, max_ext_amp=max_ext_amp,
        )
        u_pt, u_bie, b_res, off_res = _solve_bie_for_particular(
            op, dirichlet_bc_fn, tgts, vol.potentials
        )
        return BVPResult3D(
            solution=u_pt + u_bie, particular_potential=u_pt,
            homogeneous_potential=u_bie,
            mode=mode, box_width=vol.box_width,
            n_active_boxes=vol.n_interior_boxes + vol.n_cut_boxes,
            n_cut_boxes=vol.n_cut_boxes,
            max_condition_number=vol.max_condition_number,
            bie_boundary_residual=b_res,
            cost_scope="full_bvp_with_exact_cap_and_bie",
            bie_offnode_residual=off_res,
            gauss_identity_error=op.gauss_identity_error,
            max_fit_residual=vol.max_fit_residual,
            max_divergence_defect=vol.max_divergence_defect,
        )

    centers, h, is_int, is_cut = _classify_grid_boxes(
        domain, n_per_axis, grid_offset=grid_offset
    )
    int_c, cut_c = centers[is_int], centers[is_cut]
    q_ord, s_ord = _resolve_cutcell_quadrature_orders(
        domain, h, degree, quad_order, sinh_n_per, cut_centers=cut_c
    )

    act_c: list[np.ndarray] = []
    act_m: list[np.ndarray] = []
    act_p: list[ParticularSolution] = []
    max_cond, max_fit_res, n_cut_used = 0.0, 0.0, 0

    for bc in int_c:
        cm, res = _fit_monomial_on_interior_box_with_residual(
            bc, h, source_fn, degree
        )
        max_fit_res = max(max_fit_res, res)
        act_c.append(bc)
        act_m.append(cm)
        act_p.append(polynomial_particular_solution(
            cm, kern, k_or_kappa, box_width=h, center=bc
        ))

    t5 = np.linspace(-0.5 * h, 0.5 * h, 5)
    gx, gy, gz = np.meshgrid(t5, t5, t5, indexing="ij")
    probe = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    for bc in cut_c:
        phi_p = domain.phi(bc[None, :] + probe)
        if np.all(phi_p > 0.0):
            g_p = np.linalg.norm(domain.grad_phi(bc[None, :] + probe), axis=1)
            if float(np.min(phi_p)) > 0.4 * float(np.max(g_p)) * h:
                continue
        n_cut_used += 1
        fit = fit_legendre_agglomerated_extension(
            bc, h, domain, source_fn, degree, cond_target=cond_target,
            interior_box_centers=int_c, noise_floor=noise_floor,
            extension_reg=extension_reg,
            sobolev_order=sobolev_order, reg_lambda=reg_lambda,
            max_ext_amp=max_ext_amp,
            interior_only_reg=False,
        )
        max_cond = max(max_cond, fit.condition_number)
        max_fit_res = max(max_fit_res, fit.fit_residual)
        act_c.append(bc)
        act_m.append(fit.monomial_coeffs)
        act_p.append(polynomial_particular_solution(
            fit.monomial_coeffs, kern, k_or_kappa, box_width=h, center=bc
        ))

    res_warn_tol = max(5e-5, 10.0 * float(noise_floor))
    if max_fit_res > res_warn_tol:
        warnings.warn(
            f"Source polynomial fit residual max_fit_residual={max_fit_res:.2e} "
            f"exceeds {res_warn_tol:.1e}.",
            UserWarning, stacklevel=2,
        )

    all_eval = np.vstack([
        tgts, surf_pts, off_pts
    ]) if len(off_pts) > 0 else np.vstack([tgts, surf_pts])
    u_all = _eval_full_boxes_fast(
        all_eval, np.asarray(
            act_c, dtype=np.float64
        ), act_m, act_p, h, kern, k_or_kappa,
        quad_order=q_ord, near_tol=near_tol, sinh_n_per=s_ord,
    )
    u_pt, u_bie, b_res, off_res = _solve_bie_for_particular(
        op, dirichlet_bc_fn, tgts, u_all
    )
    return BVPResult3D(
        solution=u_pt + u_bie, particular_potential=u_pt,
        homogeneous_potential=u_bie,
        mode=mode, box_width=h, n_active_boxes=len(act_c), n_cut_boxes=n_cut_used,
        max_condition_number=max_cond, bie_boundary_residual=b_res,
        cost_scope="volume_extension_only_excluding_boundary_solve",
        bie_offnode_residual=off_res, gauss_identity_error=op.gauss_identity_error,
        max_fit_residual=max_fit_res, max_divergence_defect=0.0,
    )


@dataclass(frozen=True)
class CutCellWorkOverhead:
    """Counted arithmetic work and storage overhead vs an uncut 3D boxcode."""

    n_per_axis: int
    degree: int
    mode: str
    n_active_boxes: int
    n_cut_boxes: int
    cut_box_fraction: float
    uncut_work_flops: int
    extension_apply_flops: int
    particular_sol_flops: int
    flat_face_flops: int
    curved_cap_layer_flops: int
    cutcell_addon_flops: int
    work_ratio: float
    uncut_storage_bytes: int
    cutcell_addon_bytes: int
    storage_ratio: float
    cost_scope: str = "volume_extension_only_excluding_boundary_solve"

    def to_dict(self) -> dict[str, int | float | str]:
        """Serialize counted overhead report to a JSON-ready dictionary."""
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


def estimate_cutcell_work_overhead(
    domain: SmoothDomain3D,
    n_per_axis: int,
    degree: int,
    *,
    mode: str = "extension_only",
    quad_order: int | None = None,
) -> CutCellWorkOverhead:
    """Count arithmetic work and storage overhead vs an uncut 3D boxcode."""
    if mode not in {"extension_only", "exact_volume"}:
        raise ValueError(f"unsupported overhead mode {mode!r}")
    q = int(degree)
    q_ord = int(quad_order) if quad_order is not None else q + 2
    _, _, is_int, is_cut = _classify_grid_boxes(domain, n_per_axis)
    n_cut = int(np.sum(is_cut))
    n_act = max(int(np.sum(is_int)) + n_cut, 1)

    uncut_flops = n_act * (54 * (q**6) + 378 * ((q + 2) ** 3))
    n_modes = math.comb(q + 3, 3)
    ext_flops = n_cut * (4 * n_modes * n_modes)
    if mode == "extension_only":
        psol_f = face_f = cap_f = 0
        addon_f, addon_b = ext_flops, n_cut * n_modes * 8
        scope = "volume_extension_only_excluding_boundary_solve"
    else:
        psol_f = n_cut * (12 * (q**4))
        face_f = n_cut * (96 * (q**5))
        cap_f = n_cut * (56 * (q**3) * (q_ord**2) + 2 * (q_ord**2) * ((q + 2) ** 3))
        addon_f = ext_flops + psol_f + face_f + cap_f
        addon_b = n_cut * (n_modes + 7 * round(2.5 * (q_ord**2))) * 8
        scope = "standalone_exact_volume_potential"
    uncut_b = n_act * (2 * (q**3) + 2 * ((q + 2) ** 3)) * 8
    return CutCellWorkOverhead(
        n_per_axis=int(n_per_axis), degree=q, mode=mode, n_active_boxes=n_act,
        n_cut_boxes=n_cut, cut_box_fraction=float(n_cut / n_act),
        uncut_work_flops=int(uncut_flops), extension_apply_flops=int(ext_flops),
        particular_sol_flops=int(psol_f), flat_face_flops=int(face_f),
        curved_cap_layer_flops=int(cap_f), cutcell_addon_flops=int(addon_f),
        work_ratio=float((uncut_flops + addon_f) / max(uncut_flops, 1)),
        uncut_storage_bytes=int(uncut_b), cutcell_addon_bytes=int(addon_b),
        storage_ratio=float((uncut_b + addon_b) / max(uncut_b, 1)), cost_scope=scope,
    )
