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
    """Output of :func:`solve_cutcell_bvp_3d`.

    Args:
        solution: Total BVP solution ``u(x) = u_part(x) + u_bie(x)`` at ``targets``.
        particular_potential: Volume particular solution ``u_part(x)`` at targets.
        homogeneous_potential: Homogeneous intrinsic BIE correction ``u_bie(x)``.
        mode: BVP formulation used (``"fused_cap_bie"`` or ``"extension_only"``).
        box_width: Leaf box width ``h``.
        n_active_boxes: Total active (interior + cut) boxes.
        n_cut_boxes: Cut boxes intersecting ``partial Omega``.
        max_condition_number: Worst extension LSQ condition number.
        bie_boundary_residual: Discrete relative residual of the BIE linear
            solve / spectral projection at collocation nodes (does not detect
            quadrature or inter-node aliasing error; see
            :attr:`bie_offnode_residual` and :attr:`gauss_identity_error`).
        cost_scope: Explicit scope label for associated cut-cell work overhead
            (``"full_bvp_with_exact_cap_and_bie"`` for ``mode="fused_cap_bie"``
            or ``"volume_extension_only_excluding_boundary_solve"`` for
            ``mode="extension_only"``).
        bie_offnode_residual: Relative Dirichlet boundary residual evaluated
            strictly between BIE collocation nodes at representative boundary
            midpoints.
        gauss_identity_error: Max Laplace double-layer row-sum residual
            ``|sum_j D_ij - 1/2|`` from the BIE operator (0.0 for spectral ball).
        max_fit_residual: Maximum relative polynomial source fit residual
            across all interior and cut boxes.
        max_divergence_defect: Maximum dimensionless Gauss divergence closure
            defect ``||sum(w * n)|| / h^2`` across all cut boxes (``0.0`` in
            ``mode="extension_only"``).
    """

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

    Works uniformly on verified ``"ball"``, ``"torus"``, and ``"wavy_torus"``
    domains for Laplace, Yukawa, and Helmholtz kernels.

    - ``mode="fused_cap_bie"`` (default): forms the exact free-space volume
      potential on ``Omega`` followed by the intrinsic-chart homogeneous BIE
      solve, yielding a :math:`C^\\infty` Dirichlet trace on ``partial Omega``
      and high-order convergence down to ``1e-11``--``1e-12+`` at fixed
      spectral ``bie_order``.
    - ``mode="extension_only"``: forms ``u_part = sum_{K active} int_K G f_tilde``
      over unclipped full boxes (avoiding exterior-cap subtraction), then solves
      ``L u_bie = 0``, ``u_bie = g - u_part`` via the intrinsic-chart BIE.
      Because the active-box outer staircase ``partial U`` carries an ``O(1)``
      source jump at distance ``<= O(h)`` from ``partial Omega``, the Dirichlet
      trace ``u_part|_{partial Omega}`` has ``O(h)``-scale boundary-layer
      variations: at fixed ``bie_order`` its accuracy floors around
      ``1e-7``--``1e-5`` near the wall as ``N`` refines, and achieving high
      accuracy requires scaling ``bie_order`` with ``N``.

    Args:
        domain: Verified smooth 3D domain (ball, torus, or wavy torus).
        source_fn: Smooth source function ``f(pts) -> (n,)``.
        dirichlet_bc_fn: Boundary Dirichlet data ``g(pts) -> (n,)``.
        targets: Target points ``(n_targets, 3)`` inside ``Omega``.
        n_per_axis: Leaf boxes along the longest bounding-box axis.
        degree: Polynomial approximation degree ``q``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        mode: ``"fused_cap_bie"`` (default) or ``"extension_only"``.
        quad_order: Base 1D Gauss-Legendre order (auto-selected when ``None``).
        near_tol: Near-target threshold ``dist / box_diam``.
        sinh_n_per: Gauss-Legendre order per sinh subsegment (auto-selected
            when ``None``).
        cond_target: Condition-number ceiling for host-box agglomeration.
        bie_operator: Optional precomputed :class:`IntrinsicBIEOperator` to
            reuse across grid-refinement sweeps.
        bie_order: Optional BIE resolution parameter when building a new operator.
        duffy_order: Toroidal Duffy quadrature order (``"auto"`` or integer
            ``>= 4``) used when building a new toroidal BIE operator.
        grid_offset: Optional 3D shift applied to the cubic box grid origin.
        noise_floor: Assumed source-data noise standard deviation ``epsilon``
            for Morozov discrepancy regularization (default ``0.0``).
        extension_reg: Cut-cell exterior extension regularization mode for
            ``mode="extension_only"``: ``"none"`` (default), ``"tikhonov"``,
            ``"sobolev_h2"``, or ``"adaptive_degree"``. In
            ``mode="fused_cap_bie"``, exact interior integration already
            smooths source noise with ``< 1x`` amplification, so exterior
            regularization is bypassed with a warning.
        sobolev_order: Sobolev exponent ``s`` for ``"sobolev_h2"``.
        reg_lambda: Optional explicit penalty weight overriding auto selection.
        max_ext_amp: Target maximum exterior noise amplification ceiling
            (default ``25.0``; active only when ``noise_floor > 0`` or
            ``reg_lambda`` is set).

    Returns:
        A :class:`BVPResult3D`.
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
    surf_pts = op.boundary_points
    off_pts = op.offnode_boundary_points
    n_t = len(tgts)
    n_s = len(surf_pts)
    n_off = len(off_pts)

    if mode == "fused_cap_bie":
        eff_ext_reg = extension_reg
        eff_noise_floor = noise_floor
        eff_reg_lambda = reg_lambda
        if extension_reg != "none":
            warnings.warn(
                f"extension_reg={extension_reg!r} targets exterior extrapolation "
                "in mode='extension_only' and is bypassed in mode='fused_cap_bie', "
                "where exact interior volume integration already smooths source "
                "noise with <1x amplification.",
                UserWarning,
                stacklevel=2,
            )
            eff_ext_reg = "none"
            eff_noise_floor = 0.0
            eff_reg_lambda = None

        _, h_est, _, _ = _classify_grid_boxes(
            domain, n_per_axis, grid_offset=grid_offset
        )
        nrm_s = domain.outward_normal(surf_pts)
        # Tiny 1e-11*h inward nudge avoids exact r=0 on curved caps while
        # keeping Taylor trace shift |du/dn| * 1e-11 * h < 1e-11!
        inner_surf = surf_pts - 1e-11 * h_est * nrm_s
        if n_off > 0:
            nrm_off = domain.outward_normal(off_pts)
            inner_off = off_pts - 1e-11 * h_est * nrm_off
            all_pts = np.vstack([tgts, inner_surf, inner_off])
        else:
            all_pts = np.vstack([tgts, inner_surf])
        vol_all = solve_cutcell_volume_potential_3d(
            domain,
            source_fn,
            all_pts,
            n_per_axis=n_per_axis,
            degree=degree,
            kernel=kern,
            k_or_kappa=k_or_kappa,
            quad_order=quad_order,
            near_tol=near_tol,
            sinh_n_per=sinh_n_per,
            cond_target=cond_target,
            grid_offset=grid_offset,
            noise_floor=eff_noise_floor,
            extension_reg=eff_ext_reg,
            sobolev_order=sobolev_order,
            reg_lambda=eff_reg_lambda,
            max_ext_amp=max_ext_amp,
        )
        u_part_tgt = vol_all.potentials[:n_t]
        u_part_surf = vol_all.potentials[n_t : n_t + n_s]
        g_res = dirichlet_bc_fn(surf_pts) - u_part_surf
        u_bie, b_res = op.solve_and_evaluate(g_res, tgts, warn_tol=None)
        if n_off > 0:
            u_part_off = vol_all.potentials[n_t + n_s :]
            g_off_res = dirichlet_bc_fn(off_pts) - u_part_off
            offnode_res = op.evaluate_offnode_residual(
                g_res, offnode_data=g_off_res, warn_tol=None
            )
        else:
            offnode_res = op.evaluate_offnode_residual(g_res, warn_tol=None)
        if offnode_res > 1e-8:
            warnings.warn(
                f"BIE off-node boundary residual "
                f"bie_offnode_residual={offnode_res:.2e} exceeds 1.0e-8; "
                "increase bie_order or duffy_order to resolve boundary data.",
                UserWarning,
                stacklevel=2,
            )
        return BVPResult3D(
            solution=u_part_tgt + u_bie,
            particular_potential=u_part_tgt,
            homogeneous_potential=u_bie,
            mode=mode,
            box_width=vol_all.box_width,
            n_active_boxes=vol_all.n_interior_boxes + vol_all.n_cut_boxes,
            n_cut_boxes=vol_all.n_cut_boxes,
            max_condition_number=vol_all.max_condition_number,
            bie_boundary_residual=b_res,
            cost_scope="full_bvp_with_exact_cap_and_bie",
            bie_offnode_residual=offnode_res,
            gauss_identity_error=op.gauss_identity_error,
            max_fit_residual=vol_all.max_fit_residual,
            max_divergence_defect=vol_all.max_divergence_defect,
        )

    # mode == "extension_only": ZERO exterior-cap subtraction!
    centers, h, is_interior, is_cut = _classify_grid_boxes(
        domain, n_per_axis, grid_offset=grid_offset
    )
    int_centers = centers[is_interior]
    cut_centers = centers[is_cut]
    q_ord, sinh_ord = _resolve_cutcell_quadrature_orders(
        domain, h, degree, quad_order, sinh_n_per, cut_centers=cut_centers
    )

    active_centers: list[np.ndarray] = []
    active_monos: list[np.ndarray] = []
    active_psols: list[ParticularSolution] = []
    max_cond = 0.0
    max_fit_res = 0.0
    n_cut_used = 0

    for bc in int_centers:
        cm, int_res = _fit_monomial_on_interior_box_with_residual(
            bc, h, source_fn, degree
        )
        max_fit_res = max(max_fit_res, int_res)
        ps = polynomial_particular_solution(
            cm, kern, k_or_kappa, box_width=h, center=bc
        )
        active_centers.append(bc)
        active_monos.append(cm)
        active_psols.append(ps)

    # Only include cut boxes that actually intersect Omega!
    t_chk = np.linspace(-0.5 * h, 0.5 * h, 5)
    gx, gy, gz = np.meshgrid(t_chk, t_chk, t_chk, indexing="ij")
    chk_probe = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    for bc in cut_centers:
        phi_p = domain.phi(bc[None, :] + chk_probe)
        if np.all(phi_p > 0.0):
            # Confirm no sliver near corners via conservative gradient margin
            g_p = np.linalg.norm(domain.grad_phi(bc[None, :] + chk_probe), axis=1)
            if float(np.min(phi_p)) > 0.4 * float(np.max(g_p)) * h:
                continue
        n_cut_used += 1
        fit = fit_legendre_agglomerated_extension(
            bc,
            h,
            domain,
            source_fn,
            degree,
            cond_target=cond_target,
            interior_box_centers=int_centers,
            noise_floor=noise_floor,
            extension_reg=extension_reg,
            sobolev_order=sobolev_order,
            reg_lambda=reg_lambda,
            max_ext_amp=max_ext_amp,
            interior_only_reg=False,
        )
        max_cond = max(max_cond, fit.condition_number)
        max_fit_res = max(max_fit_res, fit.fit_residual)
        ps = polynomial_particular_solution(
            fit.monomial_coeffs, kern, k_or_kappa, box_width=h, center=bc
        )
        active_centers.append(bc)
        active_monos.append(fit.monomial_coeffs)
        active_psols.append(ps)

    res_warn_tol = max(5e-5, 10.0 * float(noise_floor))
    if max_fit_res > res_warn_tol:
        warnings.warn(
            f"Source polynomial fit residual max_fit_residual={max_fit_res:.2e} "
            f"exceeds {res_warn_tol:.1e}; the grid (n_per_axis={n_per_axis}, "
            f"degree={degree}) may not resolve the source function.",
            UserWarning,
            stacklevel=2,
        )

    act_c_arr = np.asarray(active_centers, dtype=np.float64)
    # Evaluate u_part on targets AND BIE boundary nodes in a SINGLE batched call!
    if n_off > 0:
        all_eval = np.vstack([tgts, surf_pts, off_pts])
    else:
        all_eval = np.vstack([tgts, surf_pts])
    u_part_all = _eval_full_boxes_fast(
        all_eval,
        act_c_arr,
        active_monos,
        active_psols,
        h,
        kern,
        k_or_kappa,
        quad_order=q_ord,
        near_tol=near_tol,
        sinh_n_per=sinh_ord,
    )
    u_part_tgt = u_part_all[:n_t]
    u_part_surf = u_part_all[n_t : n_t + n_s]

    g_res = dirichlet_bc_fn(surf_pts) - u_part_surf
    u_bie, b_res = op.solve_and_evaluate(g_res, tgts, warn_tol=None)
    if n_off > 0:
        u_part_off = u_part_all[n_t + n_s :]
        g_off_res = dirichlet_bc_fn(off_pts) - u_part_off
        offnode_res = op.evaluate_offnode_residual(
            g_res, offnode_data=g_off_res, warn_tol=None
        )
    else:
        offnode_res = op.evaluate_offnode_residual(g_res, warn_tol=None)
    if offnode_res > 1e-8:
        warnings.warn(
            f"BIE off-node boundary residual "
            f"bie_offnode_residual={offnode_res:.2e} exceeds 1.0e-8; "
            "increase bie_order or duffy_order to resolve boundary data.",
            UserWarning,
            stacklevel=2,
        )

    return BVPResult3D(
        solution=u_part_tgt + u_bie,
        particular_potential=u_part_tgt,
        homogeneous_potential=u_bie,
        mode=mode,
        box_width=h,
        n_active_boxes=len(active_centers),
        n_cut_boxes=n_cut_used,
        max_condition_number=max_cond,
        bie_boundary_residual=b_res,
        cost_scope="volume_extension_only_excluding_boundary_solve",
        bie_offnode_residual=offnode_res,
        gauss_identity_error=op.gauss_identity_error,
        max_fit_residual=max_fit_res,
        max_divergence_defect=0.0,
    )


# }}}


# {{{ Counted work & storage overhead accounting


@dataclass(frozen=True)
class CutCellWorkOverhead:
    """Counted arithmetic work and storage overhead vs an uncut 3D boxcode.

    Separates standalone free-space volume-potential overhead (explicitly
    including the curved-boundary ``(S, D)`` layer potential cost,
    ``cost_scope="standalone_exact_volume_potential"``) from extension-only
    volume-box overhead
    (``cost_scope="volume_extension_only_excluding_boundary_solve"``,
    which measures strictly the cut-cell polynomial extension cost relative to
    an uncut volume boxcode and **excludes** the homogeneous boundary integral
    equation solve cost).

    Args:
        n_per_axis: Grid boxes along the longest axis.
        degree: Polynomial approximation order ``q``.
        mode: Accounting mode (``"extension_only"`` or ``"exact_volume"``).
        n_active_boxes: Total active (interior + cut) boxes.
        n_cut_boxes: Cut boxes intersecting ``partial Omega``.
        cut_box_fraction: Fraction ``n_cut_boxes / n_active_boxes``.
        uncut_work_flops: Counted FLOPs for an uncut 3D boxcode.
        extension_apply_flops: Per-solve FLOPs for cut-cell Legendre extensions.
        particular_sol_flops: Per-solve FLOPs for exact Almansi particular solutions.
        flat_face_flops: Per-solve FLOPs for clipped flat-face Green integrals.
        curved_cap_layer_flops: Per-solve FLOPs for curved-boundary ``(S, D)``
            layer potential evaluation (included in ``"exact_volume"``, zero in
            ``"extension_only"`` where the boundary solve is excluded).
        cutcell_addon_flops: Total per-solve FLOPs for the cut-cell add-on.
        work_ratio: Total work ratio ``(uncut + addon) / uncut`` within
            :attr:`cost_scope`.
        uncut_storage_bytes: Volume DOF storage for uncut boxcode.
        cutcell_addon_bytes: Extra storage for cut-cell data.
        storage_ratio: Total storage ratio ``(uncut + addon) / uncut`` within
            :attr:`cost_scope`.
        cost_scope: Explicit scope label preventing confusion with total BVP cost:
            ``"volume_extension_only_excluding_boundary_solve"`` for
            ``mode="extension_only"`` or ``"standalone_exact_volume_potential"``
            for ``mode="exact_volume"``.
    """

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
        return {
            "n_per_axis": self.n_per_axis,
            "degree": self.degree,
            "mode": self.mode,
            "cost_scope": self.cost_scope,
            "n_active_boxes": self.n_active_boxes,
            "n_cut_boxes": self.n_cut_boxes,
            "cut_box_fraction": self.cut_box_fraction,
            "uncut_work_flops": self.uncut_work_flops,
            "extension_apply_flops": self.extension_apply_flops,
            "particular_sol_flops": self.particular_sol_flops,
            "flat_face_flops": self.flat_face_flops,
            "curved_cap_layer_flops": self.curved_cap_layer_flops,
            "cutcell_addon_flops": self.cutcell_addon_flops,
            "work_ratio": self.work_ratio,
            "uncut_storage_bytes": self.uncut_storage_bytes,
            "cutcell_addon_bytes": self.cutcell_addon_bytes,
            "storage_ratio": self.storage_ratio,
        }


def estimate_cutcell_work_overhead(
    domain: SmoothDomain3D,
    n_per_axis: int,
    degree: int,
    *,
    mode: str = "extension_only",
    quad_order: int | None = None,
) -> CutCellWorkOverhead:
    """Count arithmetic work and storage overhead vs an uncut 3D boxcode.

    In ``mode="extension_only"``
    (``cost_scope="volume_extension_only_excluding_boundary_solve"``), cut boxes
    skip exterior-cap subtraction and only apply the precomputed Legendre
    extension operator (``2 * m_s * n_modes`` FLOPs per cut box), giving a
    ``1.001x``--``1.02x`` **volume-extension-only work ratio excluding the
    homogeneous boundary integral solve** (not total BVP cost!). In
    ``mode="exact_volume"`` (``cost_scope="standalone_exact_volume_potential"``),
    explicitly counts:

    1. Cut-cell Legendre extension apply (``2 * m_s * n_modes`` FLOPs/cut box).
    2. Exact Almansi/Helmholtz particular solution (``12 * q^4`` FLOPs/cut box).
    3. Local 1-collar clipped flat-face Green apply (``4 * q^3 * 2 q^2 * 12``
       FLOPs/cut box).
    4. Curved-boundary ``(S, D)`` layer potential apply on
       ``partial Omega cap K`` (local 1-collar near apply ``4 * q^3 * q_ord^2 * 14``
       plus smooth surface FMM pass ``2 * q_ord^2 * (q+2)^3`` FLOPs/cut box).

    Args:
        domain: Smooth 3D domain.
        n_per_axis: Grid boxes along the longest axis.
        degree: Polynomial order ``q``.
        mode: Either ``"extension_only"``
            (``cost_scope="volume_extension_only_excluding_boundary_solve"``) or
            ``"exact_volume"`` (``cost_scope="standalone_exact_volume_potential"``).
        quad_order: Surface quadrature order (default ``degree + 2``).

    Returns:
        A :class:`CutCellWorkOverhead` report carrying explicit ``cost_scope``.
    """
    if mode not in {"extension_only", "exact_volume"}:
        raise ValueError(f"unsupported overhead mode {mode!r}")
    q = int(degree)
    q_ord = int(quad_order) if quad_order is not None else q + 2
    _, _, is_int, is_cut = _classify_grid_boxes(domain, n_per_axis)
    n_int = int(np.sum(is_int))
    n_cut = int(np.sum(is_cut))
    n_act = max(n_int + n_cut, 1)

    # Uncut 3D boxcode baseline per active box:
    # 27 List-1 dense box-to-box matvecs + 189 far-field M2L sweeps
    list1_flops_per_box = 27 * 2 * (q**6)
    fmm_flops_per_box = 189 * 2 * ((q + 2) ** 3)
    uncut_flops = n_act * (list1_flops_per_box + fmm_flops_per_box)

    n_modes = math.comb(q + 3, 3)
    m_samples = 2 * n_modes
    ext_flops = n_cut * (2 * m_samples * n_modes)

    if mode == "extension_only":
        psol_flops = 0
        face_flops = 0
        cap_layer_flops = 0
        addon_flops = ext_flops
        addon_bytes = n_cut * n_modes * 8
        cost_scope = "volume_extension_only_excluding_boundary_solve"
    else:
        psol_flops = n_cut * (12 * (q**4))
        face_flops = n_cut * (4 * (q**3) * (2 * q * q) * 12)
        # Explicit curved-boundary (S, D) layer potential cost (near + surface FMM)
        cap_near = 4 * (q**3) * (q_ord * q_ord) * 14
        cap_fmm = 2 * (q_ord * q_ord) * ((q + 2) ** 3)
        cap_layer_flops = n_cut * (cap_near + cap_fmm)
        addon_flops = ext_flops + psol_flops + face_flops + cap_layer_flops
        n_surf_nodes = round(2.5 * (q_ord**2))
        addon_bytes = n_cut * (n_modes + 7 * n_surf_nodes) * 8
        cost_scope = "standalone_exact_volume_potential"

    uncut_bytes = n_act * (2 * (q**3) + 2 * ((q + 2) ** 3)) * 8
    return CutCellWorkOverhead(
        n_per_axis=int(n_per_axis),
        degree=q,
        mode=mode,
        n_active_boxes=n_act,
        n_cut_boxes=n_cut,
        cut_box_fraction=float(n_cut / n_act),
        uncut_work_flops=int(uncut_flops),
        extension_apply_flops=int(ext_flops),
        particular_sol_flops=int(psol_flops),
        flat_face_flops=int(face_flops),
        curved_cap_layer_flops=int(cap_layer_flops),
        cutcell_addon_flops=int(addon_flops),
        work_ratio=float((uncut_flops + addon_flops) / max(uncut_flops, 1)),
        uncut_storage_bytes=int(uncut_bytes),
        cutcell_addon_bytes=int(addon_bytes),
        storage_ratio=float((uncut_bytes + addon_bytes) / max(uncut_bytes, 1)),
        cost_scope=cost_scope,
    )
