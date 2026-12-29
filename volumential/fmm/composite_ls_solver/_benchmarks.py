# SPDX-License-Identifier: MIT
"""End-to-end benchmark driver for composite LS solver and collar collapse."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from volumential.fmm.composite_ls_solver._ball_3d import (
    make_3d_ball_manufactured_problem,
    solve_ball_3d_composite_ls,
    verify_cube_3d_almansi_green_lift,
)
from volumential.fmm.composite_ls_solver._collar import (
    evaluate_collar_potential_3d,
    make_ellipse_2d,
    make_ellipsoid_3d,
    make_starfish_2d,
    make_wavy_torus_3d,
    solve_singular_rhs_poisson_bvp_2d,
)
from volumential.fmm.composite_ls_solver._kernels import (
    QuadraticCoeff,
    verify_iterated_kernel_identities,
)
from volumential.fmm.composite_ls_solver._lshape_solver import (
    compare_lshape_naive_vs_composite,
)


def run_composite_ls_benchmarks(
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run all three composite solver and normal-collar benchmark suites.

    Optionally writes the structured benchmark summary JSON to ``output_json``.
    """
    kern_id = verify_iterated_kernel_identities(wavenumber=2.0)

    # Deliverable 1: 2D L-shape closed-loop GMRES vs naive boxcode
    d1_comp = compare_lshape_naive_vs_composite(
        n_per_unit_list=(2, 4), box_order=8
    )

    # Deliverable 2: 3D variable-coefficient Laplace & Helmholtz closed GMRES
    c3 = QuadraticCoeff(c0=1.2, c1=(0.3, -0.25, 0.2), c2=0.45)
    ex_lap3, rhs_lap3, bc_lap3 = make_3d_ball_manufactured_problem(
        c3, wavenumber=0.0
    )
    res_lap3 = solve_ball_3d_composite_ls(
        c3,
        rhs_lap3,
        bc_lap3,
        wavenumber=0.0,
        n_radial=10,
        l_max=8,
        n_theta_bdy=22,
        lift_enabled=True,
        exact_fn=ex_lap3,
    )
    ex_helm3, rhs_helm3, bc_helm3 = make_3d_ball_manufactured_problem(
        c3, wavenumber=2.0
    )
    res_helm3 = solve_ball_3d_composite_ls(
        c3,
        rhs_helm3,
        bc_helm3,
        wavenumber=2.0,
        n_radial=10,
        l_max=8,
        n_theta_bdy=22,
        lift_enabled=True,
        exact_fn=ex_helm3,
    )
    res_cube3 = verify_cube_3d_almansi_green_lift(
        c3, n_face_gl=20, box_order_ref=12
    )

    # Deliverable 3: Variable-curvature 2D & 3D Normal-Collar Scale Collapse + BVP
    ell2 = make_ellipse_2d(1.5, 0.8)
    star2 = make_starfish_2d(0.2, 3)
    bvp_ell2 = solve_singular_rhs_poisson_bvp_2d(
        ell2, delta=0.12, alpha=-0.5, n_normal=16, n_bdy=160, box_n=4, box_order=10
    )
    bvp_star2 = solve_singular_rhs_poisson_bvp_2d(
        star2, delta=0.12, alpha=-0.5, n_normal=16, n_bdy=160, box_n=4, box_order=10
    )

    ell3 = make_ellipsoid_3d((1.0, 1.5, 2.5), n_theta=28, n_phi=56)
    g_ell3 = 1.0 + 0.3 * ell3.points[:, 0] - 0.2 * ell3.points[:, 2] ** 2
    t_ell3 = np.array([[0.15, -0.20, 0.30], [-0.25, 0.35, -0.40]])
    v_ell3_16 = evaluate_collar_potential_3d(
        ell3, t_ell3, g_ell3, delta=0.12, alpha=-0.5, n_normal=16
    )
    v_ell3_32 = evaluate_collar_potential_3d(
        ell3, t_ell3, g_ell3, delta=0.12, alpha=-0.5, n_normal=32
    )
    err_ell3 = float(
        np.linalg.norm(v_ell3_16 - v_ell3_32) / np.linalg.norm(v_ell3_32)
    )

    tor3 = make_wavy_torus_3d(2.0, 0.65, 0.08, n_theta=32, n_phi=64)
    g_tor3 = 1.0 + 0.25 * np.cos(tor3.points[:, 0]) + 0.2 * tor3.points[:, 2]
    t_tor3 = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.05], [-1.95, 0.2, -0.05]])
    v_tor3_16 = evaluate_collar_potential_3d(
        tor3, t_tor3, g_tor3, delta=0.10, alpha=-0.5, n_normal=16
    )
    v_tor3_32 = evaluate_collar_potential_3d(
        tor3, t_tor3, g_tor3, delta=0.10, alpha=-0.5, n_normal=32
    )
    err_tor3 = float(
        np.linalg.norm(v_tor3_16 - v_tor3_32) / np.linalg.norm(v_tor3_32)
    )

    report: dict[str, Any] = {
        "zero_volume_grading": True,
        "kernel_pde_identities": kern_id,
        "deliverable_1_lshape_2d_gmres": d1_comp,
        "deliverable_2_3d_closed_gmres": {
            "ball_3d_laplace": {
                "rel_err_interior": res_lap3.rel_err_interior,
                "max_err_interior": res_lap3.max_err_interior,
                "gmres_iters": res_lap3.gmres_iters,
                "gmres_residual": res_lap3.gmres_residual,
                "n_volume_dofs": res_lap3.n_volume_dofs,
                "n_boundary_dofs": res_lap3.n_boundary_dofs,
                "solve_ms": round(res_lap3.solve_ms, 2),
            },
            "ball_3d_helmholtz_k2": {
                "wavenumber": res_helm3.wavenumber,
                "rel_err_interior": res_helm3.rel_err_interior,
                "max_err_interior": res_helm3.max_err_interior,
                "gmres_iters": res_helm3.gmres_iters,
                "gmres_residual": res_helm3.gmres_residual,
                "n_volume_dofs": res_helm3.n_volume_dofs,
                "n_boundary_dofs": res_helm3.n_boundary_dofs,
                "solve_ms": round(res_helm3.solve_ms, 2),
            },
            "cube_3d_almansi_green_lift": res_cube3,
        },
        "deliverable_3_variable_curvature_collar": {
            "bvp_2d_ellipse": {
                "domain": bvp_ell2.domain,
                "delta": bvp_ell2.delta,
                "n_normal_nodes": bvp_ell2.n_normal_nodes,
                "n_volume_boxes": bvp_ell2.n_volume_boxes,
                "rel_err_interior": bvp_ell2.rel_err_interior,
                "max_err_interior": bvp_ell2.max_err_interior,
                "bdy_residual_max": bvp_ell2.bdy_residual_max,
                "solve_ms": round(bvp_ell2.solve_ms, 2),
            },
            "bvp_2d_starfish": {
                "domain": bvp_star2.domain,
                "delta": bvp_star2.delta,
                "n_normal_nodes": bvp_star2.n_normal_nodes,
                "n_volume_boxes": bvp_star2.n_volume_boxes,
                "rel_err_interior": bvp_star2.rel_err_interior,
                "max_err_interior": bvp_star2.max_err_interior,
                "bdy_residual_max": bvp_star2.bdy_residual_max,
                "solve_ms": round(bvp_star2.solve_ms, 2),
            },
            "collar_3d_ellipsoid_1_1p5_2p5": {
                "max_abs_curvature": ell3.max_abs_curvature,
                "delta": 0.12,
                "n_normal_nodes": 16,
                "n_surface_nodes": len(ell3.points),
                "n_volume_boxes": 0,
                "rel_err_vs_32node_ref": err_ell3,
            },
            "collar_3d_wavy_torus": {
                "max_abs_curvature": tor3.max_abs_curvature,
                "min_gaussian_curvature": float(np.min(tor3.kappa1 * tor3.kappa2)),
                "max_gaussian_curvature": float(np.max(tor3.kappa1 * tor3.kappa2)),
                "delta": 0.10,
                "n_normal_nodes": 16,
                "n_surface_nodes": len(tor3.points),
                "n_volume_boxes": 0,
                "rel_err_vs_32node_ref": err_tor3,
            },
        },
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    return report
