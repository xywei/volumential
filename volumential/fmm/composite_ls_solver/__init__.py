# SPDX-License-Identifier: MIT
"""Composite closed-loop Lippmann-Schwinger solver and normal-collar collapse.

Implements a unified ``BoxField + SingularField`` solver with zero volume mesh
grading for 2D L-shape variable-coefficient PDEs (RCIP + Almansi iterated-Green
lifting), 3D Laplace/Helmholtz ball and cube lifting, and 2D/3D curved-domain
normal-collar scale collapse with exact Weingarten principal curvatures.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from volumential.fmm.composite_ls_solver._core import (
    Curve2DGeometry,
    QuadraticCoeff,
    SingularRHSBVPResult,
    Surface3DGeometry,
    _get_gl as _get_gl,
    _rel_err,
    collar_cutoff_chi,
    evaluate_collar_potential_2d,
    evaluate_collar_potential_2d_on_boundary,
    evaluate_collar_potential_3d,
    helmholtz_3d_iterated_kernel,
    laplace_2d_iterated_kernel,
    laplace_3d_iterated_kernel,
    make_ellipse_2d,
    make_ellipsoid_3d,
    make_starfish_2d,
    make_wavy_torus_3d,
    solve_singular_rhs_poisson_bvp_2d,
    verify_iterated_kernel_identities,
)
from volumential.fmm.composite_ls_solver._solvers import (
    Ball3DCompositeLSResult,
    CompositeLSSolveResult,
    ExactLShapeSingularSolution,
    LShapeRCIPBoundary,
    UniformLShapeBoxMesh,
    _ball_3d_polar_lift_counts as _ball_3d_polar_lift_counts,
    _eval_3d_almansi_green_lift as _eval_3d_almansi_green_lift,
    _real_spherical_harmonics_basis as _real_spherical_harmonics_basis,
    build_lshape_rcip_boundary,
    build_lshape_uniform_boxes,
    compare_lshape_naive_vs_composite,
    make_3d_ball_manufactured_problem,
    solve_ball_3d_composite_ls,
    solve_lshape_composite_ls,
    verify_cube_3d_almansi_green_lift,
)


def run_composite_ls_benchmarks(
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run all three composite solver and normal-collar benchmark suites."""
    def _pick(obj: Any, keys: tuple[str, ...]) -> dict[str, Any]:
        d = asdict(obj)
        return {k: d[k] for k in keys} | {"solve_ms": round(obj.solve_ms, 2)}

    def _c3(
        s: Surface3DGeometry, pts: list[list[float]], g: np.ndarray, d: float,
        *, gauss: bool = False,
    ) -> dict[str, Any]:
        t = np.array(pts)
        v16 = evaluate_collar_potential_3d(s, t, g, delta=d, alpha=-0.5, n_normal=16)
        v32 = evaluate_collar_potential_3d(s, t, g, delta=d, alpha=-0.5, n_normal=32)
        kg = s.kappa1 * s.kappa2
        ex = {"min_gaussian_curvature": float(np.min(kg)),
              "max_gaussian_curvature": float(np.max(kg))} if gauss else {}
        return ex | {
            "max_abs_curvature": s.max_abs_curvature, "delta": d,
            "n_normal_nodes": 16, "n_surface_nodes": len(s.points),
            "n_volume_boxes": 0, "rel_err_vs_32node_ref": _rel_err(v16 - v32, v32),
        }

    c3 = QuadraticCoeff(c0=1.2, c1=(0.3, -0.25, 0.2), c2=0.45)
    bk = ("rel_err_interior", "max_err_interior", "gmres_iters", "gmres_residual",
          "n_volume_dofs", "n_boundary_dofs")
    vk = ("domain", "delta", "n_normal_nodes", "n_volume_boxes", "rel_err_interior",
          "max_err_interior", "bdy_residual_max")
    ball: dict[str, Any] = {}
    for key, k in (("ball_3d_laplace", 0.0), ("ball_3d_helmholtz_k2", 2.0)):
        ex, rhs, bc = make_3d_ball_manufactured_problem(c3, wavenumber=k)
        r = solve_ball_3d_composite_ls(
            c3, rhs, bc, wavenumber=k, n_theta_bdy=22, exact_fn=ex
        )
        ball[key] = ({"wavenumber": r.wavenumber} if k > 0.0 else {}) | _pick(r, bk)
    ell = make_ellipsoid_3d(n_theta=28, n_phi=56)
    tor = make_wavy_torus_3d(n_theta=32, n_phi=64)
    pe, pt = ell.points, tor.points
    report: dict[str, Any] = {
        "zero_volume_grading": True,
        "kernel_pde_identities": verify_iterated_kernel_identities(),
        "deliverable_1_lshape_2d_gmres": compare_lshape_naive_vs_composite(),
        "deliverable_2_3d_closed_gmres": ball | {
            "cube_3d_almansi_green_lift": verify_cube_3d_almansi_green_lift(
                c3, n_face_gl=20, box_order_ref=12
            ),
        },
        "deliverable_3_variable_curvature_collar": {
            "bvp_2d_ellipse": _pick(
                solve_singular_rhs_poisson_bvp_2d(make_ellipse_2d()), vk
            ),
            "bvp_2d_starfish": _pick(
                solve_singular_rhs_poisson_bvp_2d(make_starfish_2d()), vk
            ),
            "collar_3d_ellipsoid_1_1p5_2p5": _c3(
                ell, [[0.15, -0.20, 0.30], [-0.25, 0.35, -0.40]],
                1.0 + 0.3 * pe[:, 0] - 0.2 * (pe[:, 2] ** 2), 0.12,
            ),
            "collar_3d_wavy_torus": _c3(
                tor, [[2.0, 0.0, 0.0], [0.0, 2.0, 0.05], [-1.95, 0.2, -0.05]],
                1.0 + 0.25 * np.cos(pt[:, 0]) + 0.2 * pt[:, 2], 0.10, gauss=True,
            ),
        },
    }
    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


__all__ = [
    "Ball3DCompositeLSResult", "CompositeLSSolveResult", "Curve2DGeometry",
    "ExactLShapeSingularSolution", "LShapeRCIPBoundary", "QuadraticCoeff",
    "SingularRHSBVPResult", "Surface3DGeometry", "UniformLShapeBoxMesh",
    "build_lshape_rcip_boundary", "build_lshape_uniform_boxes",
    "collar_cutoff_chi", "compare_lshape_naive_vs_composite",
    "evaluate_collar_potential_2d", "evaluate_collar_potential_2d_on_boundary",
    "evaluate_collar_potential_3d", "helmholtz_3d_iterated_kernel",
    "laplace_2d_iterated_kernel", "laplace_3d_iterated_kernel",
    "make_3d_ball_manufactured_problem", "make_ellipse_2d",
    "make_ellipsoid_3d", "make_starfish_2d", "make_wavy_torus_3d",
    "run_composite_ls_benchmarks", "solve_ball_3d_composite_ls",
    "solve_lshape_composite_ls", "solve_singular_rhs_poisson_bvp_2d",
    "verify_cube_3d_almansi_green_lift", "verify_iterated_kernel_identities",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
