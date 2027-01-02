# SPDX-License-Identifier: MIT
"""Coupled 3D cut-cell Dirichlet BVP solver and work-overhead estimator."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm._cutcell_core import basis as _cb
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
    polynomial_particular_solution,
)
from volumential.fmm.cutcell_high_order_bvp.volume import (
    _classify_grid_boxes,
    _eval_full_boxes_fast,
    _init_grid_and_interior,
    _warn_fit_res,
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
    op: IntrinsicBIEOperator, dirichlet_bc_fn: Callable[[np.ndarray], np.ndarray],
    tgts: np.ndarray, u_part_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    n_t, n_s = len(tgts), len(op.boundary_points)
    g_res = dirichlet_bc_fn(op.boundary_points) - u_part_all[n_t : n_t + n_s]
    u_bie, b_res = op.solve_and_evaluate(g_res, tgts, warn_tol=None)
    off_d = (
        dirichlet_bc_fn(op.offnode_boundary_points) - u_part_all[n_t + n_s :]
        if len(op.offnode_boundary_points) else None
    )
    off_res = op.evaluate_offnode_residual(g_res, offnode_data=off_d, warn_tol=None)
    if off_res > 1e-8:
        warnings.warn(
            f"BIE off-node residual bie_offnode_residual={off_res:.2e} > 1.0e-8; "
            "increase bie_order or duffy_order.",
            UserWarning, stacklevel=3,
        )
    return u_part_all[:n_t], u_bie, b_res, off_res

def solve_cutcell_bvp_3d(
    domain: SmoothDomain3D, source_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_bc_fn: Callable[[np.ndarray], np.ndarray], targets: np.ndarray, *,
    n_per_axis: int = 8, degree: int = 8, kernel: str = "laplace",
    k_or_kappa: float = 0.0, mode: str = "fused_cap_bie",
    quad_order: int | None = None, near_tol: float = 1.5,
    sinh_n_per: int | None = None, cond_target: float = 200.0,
    bie_operator: IntrinsicBIEOperator | None = None, bie_order: int | None = None,
    duffy_order: int | str = "auto",
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    noise_floor: float = 0.0, extension_reg: str = "none",
    sobolev_order: float = 2.0, reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
) -> BVPResult3D:
    """Solve 3D interior Dirichlet BVP ``L u = f`` in ``Omega``, ``u = g``."""
    if mode not in {"extension_only", "fused_cap_bie"}:
        raise ValueError(f"unsupported BVP mode {mode!r}")
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    tgts, kern = np.atleast_2d(np.asarray(targets, float)), kernel.lower()
    op = bie_operator or build_intrinsic_bie_operator(
        domain, kern, k_or_kappa, bie_order=bie_order, duffy_order=duffy_order
    )
    spts, opts = op.boundary_points, op.offnode_boundary_points
    if mode == "fused_cap_bie":
        ereg, enf, elam = extension_reg, noise_floor, reg_lambda
        if extension_reg != "none":
            warnings.warn(
                f"extension_reg={extension_reg!r} is bypassed in "
                "mode='fused_cap_bie'.",
                UserWarning, stacklevel=2,
            )
            ereg, enf, elam = "none", 0.0, None
        _, h_e, _, _ = _classify_grid_boxes(
            domain, n_per_axis, grid_offset=grid_offset
        )
        ins = spts - 1e-11 * h_e * domain.outward_normal(spts)
        apts = (
            np.vstack([tgts, ins, opts - 1e-11 * h_e * domain.outward_normal(opts)])
            if len(opts) else np.vstack([tgts, ins])
        )
        vol = solve_cutcell_volume_potential_3d(
            domain, source_fn, apts, n_per_axis=n_per_axis, degree=degree,
            kernel=kern, k_or_kappa=k_or_kappa, quad_order=quad_order,
            near_tol=near_tol, sinh_n_per=sinh_n_per, cond_target=cond_target,
            grid_offset=grid_offset, noise_floor=enf, extension_reg=ereg,
            sobolev_order=sobolev_order, reg_lambda=elam, max_ext_amp=max_ext_amp,
        )
        up, ub, br, or_ = _solve_bie_for_particular(
            op, dirichlet_bc_fn, tgts, vol.potentials
        )
        return BVPResult3D(
            up + ub, up, ub, mode, vol.box_width,
            vol.n_interior_boxes + vol.n_cut_boxes, vol.n_cut_boxes,
            vol.max_condition_number, br, "full_bvp_with_exact_cap_and_bie",
            or_, op.gauss_identity_error, vol.max_fit_residual,
            vol.max_divergence_defect,
        )
    h, int_c, cut_c, qo, so, ac, am, ap, _, mres = _init_grid_and_interior(
        domain, n_per_axis, grid_offset, source_fn, degree, kern, k_or_kappa,
        quad_order, sinh_n_per,
    )
    mcond, ncu, probe = 0.0, 0, _cb._grid_3d(np.linspace(-0.5 * h, 0.5 * h, 5))
    for bc in cut_c:
        pp = domain.phi(bc[None] + probe)
        if np.all(pp > 0.0):
            gp = np.linalg.norm(domain.grad_phi(bc[None] + probe), axis=1)
            if float(np.min(pp)) > 0.4 * float(np.max(gp)) * h:
                continue
        ncu += 1
        fit = fit_legendre_agglomerated_extension(
            bc, h, domain, source_fn, degree, cond_target=cond_target,
            interior_box_centers=int_c, noise_floor=noise_floor,
            extension_reg=extension_reg, sobolev_order=sobolev_order,
            reg_lambda=reg_lambda, max_ext_amp=max_ext_amp, interior_only_reg=False,
        )
        mcond, mres = max(mcond, fit.condition_number), max(mres, fit.fit_residual)
        ac.append(bc)
        am.append(fit.monomial_coeffs)
        ap.append(polynomial_particular_solution(
            fit.monomial_coeffs, kern, k_or_kappa, box_width=h, center=bc
        ))
    _warn_fit_res(mres, noise_floor)
    ae = np.vstack([tgts, spts, opts]) if len(opts) else np.vstack([tgts, spts])
    uall = _eval_full_boxes_fast(
        ae, np.asarray(ac, float), am, ap, h, kern, k_or_kappa,
        quad_order=qo, near_tol=near_tol, sinh_n_per=so,
    )
    up, ub, br, or_ = _solve_bie_for_particular(op, dirichlet_bc_fn, tgts, uall)
    return BVPResult3D(
        up + ub, up, ub, mode, h, len(ac), ncu, mcond, br,
        "volume_extension_only_excluding_boundary_solve", or_,
        op.gauss_identity_error, mres, 0.0,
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
    domain: SmoothDomain3D, n_per_axis: int, degree: int, *,
    mode: str = "extension_only", quad_order: int | None = None,
) -> CutCellWorkOverhead:
    """Count arithmetic work and storage overhead vs an uncut 3D boxcode."""
    if mode not in {"extension_only", "exact_volume"}:
        raise ValueError(f"unsupported overhead mode {mode!r}")
    q, qo = int(degree), int(degree) + 2 if quad_order is None else int(quad_order)
    _, _, is_int, is_cut = _classify_grid_boxes(domain, n_per_axis)
    nc, na = int(np.sum(is_cut)), max(int(np.sum(is_int)) + int(np.sum(is_cut)), 1)
    uf, nm = na * (54 * q**6 + 378 * (q + 2) ** 3), math.comb(q + 3, 3)
    ef = nc * 4 * nm * nm
    if mode == "extension_only":
        pf, ff, cf, af, ab = 0, 0, 0, ef, nc * nm * 8
        scope = "volume_extension_only_excluding_boundary_solve"
    else:
        pf, ff = nc * 12 * q**4, nc * 96 * q**5
        cf = nc * (56 * q**3 * qo**2 + 2 * qo**2 * (q + 2) ** 3)
        af, ab = ef + pf + ff + cf, nc * (nm + 7 * round(2.5 * qo**2)) * 8
        scope = "standalone_exact_volume_potential"
    ub = na * (2 * q**3 + 2 * (q + 2) ** 3) * 8
    return CutCellWorkOverhead(
        int(n_per_axis), q, mode, na, nc, float(nc / na), int(uf), int(ef),
        int(pf), int(ff), int(cf), int(af), float((uf + af) / max(uf, 1)),
        int(ub), int(ab), float((ub + ab) / max(ub, 1)), scope,
    )
