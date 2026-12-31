# SPDX-License-Identifier: MIT
"""Unified PDE-conforming orthonormal-basis FMM for non-classical 3D PDEs."""

from __future__ import annotations

import contextlib

from volumential.fmm.nonclassical_pde_fmm._basis_svd import (
    OrthonormalPDEBasis,
    VectorLegendrePDEBasis,
    _build_m2l_dict_for_basis as _build_m2l_dict_for_basis,
    b3_canonical_orbit,
    build_navier_all_orthant_m2m as build_navier_all_orthant_m2m,
    build_navier_orthonormal_basis,
    build_orthonormal_pde_basis,
    eval_navier_orthonormal_basis,
    select_orthonormal_order,
)
from volumential.fmm.nonclassical_pde_fmm._solvers import (
    DirectEvalResult,
    LevelInteractionList,
    NonClassicalFMMResult,
    OrthonormalPDEFMM3D,
    ProxySurfaceKIFMM3D,
    UniformOctree3D,
    build_uniform_octree_3d,
    compute_potential_errors,
    direct_evaluate_3d,
    kifmm_cube_surface_points,
    make_smooth_test_distribution,
    run_nonclassical_pde_comparison,
    select_kifmm_order,
    verify_geometric_convergence,
)
from volumential.fmm.nonclassical_pde_fmm._specs import (
    DEFAULT_ADVECTION_DRIFT,
    DEFAULT_ANISOTROPIC_EIGENVALUES,
    DEFAULT_MODIFIED_BIHARMONIC_KAPPA,
    DEFAULT_NAVIER_MU,
    DEFAULT_NAVIER_NU,
    NonClassicalPDESpec,
    _default_rotation_3d as _default_rotation_3d,
    a_priori_error_bound,
    basis_dimension_comparison,
    make_advection_diffusion_pde,
    make_anisotropic_diffusion_pde,
    make_biharmonic_pde,
    make_modified_biharmonic_pde,
    make_navier_elasticity_pde,
)


__all__ = [
    "DEFAULT_ADVECTION_DRIFT", "DEFAULT_ANISOTROPIC_EIGENVALUES",
    "DEFAULT_MODIFIED_BIHARMONIC_KAPPA", "DEFAULT_NAVIER_MU", "DEFAULT_NAVIER_NU",
    "DirectEvalResult", "LevelInteractionList", "NonClassicalFMMResult",
    "NonClassicalPDESpec", "OrthonormalPDEBasis", "OrthonormalPDEFMM3D",
    "ProxySurfaceKIFMM3D", "UniformOctree3D", "VectorLegendrePDEBasis",
    "a_priori_error_bound", "b3_canonical_orbit", "basis_dimension_comparison",
    "build_navier_orthonormal_basis", "build_orthonormal_pde_basis",
    "build_uniform_octree_3d", "compute_potential_errors", "direct_evaluate_3d",
    "eval_navier_orthonormal_basis", "kifmm_cube_surface_points",
    "make_advection_diffusion_pde", "make_anisotropic_diffusion_pde",
    "make_biharmonic_pde", "make_modified_biharmonic_pde",
    "make_navier_elasticity_pde", "make_smooth_test_distribution",
    "run_nonclassical_pde_comparison", "select_kifmm_order",
    "select_orthonormal_order", "verify_geometric_convergence",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
