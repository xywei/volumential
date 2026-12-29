# SPDX-License-Identifier: MIT
"""Unified PDE-conforming orthonormal-basis FMM for non-classical 3D PDEs.

Demonstrates one unified, spherical-harmonic-free 3D FMM built on the
orthonormal Legendre PDE-nullspace framework of
:mod:`volumential.fmm.taylor_m2l.legendre_basis`, operating across four
constant-coefficient 3D PDE families that have no classical isotropic
spherical-harmonic expansion in unstretched Cartesian boxes:

1. **3D Anisotropic Diffusion**:
   :math:`-\\nabla \\cdot (A \\nabla u) = f` with a genuinely rotated,
   non-axis-aligned symmetric positive-definite tensor :math:`A = Q
   \\operatorname{diag}(\\lambda_1, \\lambda_2, \\lambda_3) Q^T` and exact
   Green's function
   :math:`G_A(\\mathbf{r}) = (4\\pi \\sqrt{\\det A}\\,
   \\sqrt{\\mathbf{r}^T A^{-1} \\mathbf{r}})^{-1}`.
2. **3D Advection--Diffusion**:
   :math:`-\\Delta u + 2\\mathbf{b} \\cdot \\nabla u = f` with non-symmetric
   Green's function
   :math:`G(\\mathbf{r}) = \\exp(\\mathbf{b}\\cdot\\mathbf{r} -
   \\|\\mathbf{b}\\| r) / (4\\pi r)`, requiring distinct target
   (:math:`\\ker \\mathcal{L}`) and formal-adjoint source
   (:math:`\\ker \\mathcal{L}^*`) bases.
3. **3D Biharmonic and Modified Biharmonic (Brinkman-like)**:
   fourth-order scalar PDEs :math:`\\Delta^2 u = f` with
   :math:`G(r) = -r / (8\\pi)` and
   :math:`\\Delta(\\Delta - \\kappa^2) u = f` with
   :math:`G(r) = (1 - e^{-\\kappa r}) / (4\\pi \\kappa^2 r)`.
4. **3D Navier Linear Elasticity (Kelvinlet)**:
   coupled :math:`3 \\times 3` vector PDE
   :math:`-\\mu \\Delta \\mathbf{u} - (\\lambda + \\mu) \\nabla(\\nabla \\cdot
   \\mathbf{u}) = \\mathbf{f}` with Poisson ratio :math:`\\nu`, compressed
   directly via the parity-blocked vector polynomial nullspace of dimension
   :math:`3(p + 1)^2` (half the component-wise biharmonic dimension).

Also provides two apples-to-apples baselines operating on the exact same 3D
octree and exact same near-field List-1 evaluator:

- **Direct Summation** (:func:`direct_evaluate_3d`): exact :math:`O(N^2)`
  reference evaluator.
- **Proxy-Surface Kernel-Independent FMM** (:class:`ProxySurfaceKIFMM3D`):
  Ying--Biros--Zorin cube equivalent/check-surface KIFMM with factored-SVD
  Tikhonov regularization (single-shell for 2nd-order PDEs, two-shell for
  4th-order PDEs) and offset-batched BLAS GEMM M2L translations.
"""

from __future__ import annotations

import contextlib
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401

from volumential.fmm.nonclassical_pde_fmm._b3_svd import (
    _CONE_B3_MAPS as _CONE_B3_MAPS,
    _S3_PERMS as _S3_PERMS,
    _B3BasisRep as _B3BasisRep,
    _batched_collocation_m2l_scalar as _batched_collocation_m2l_scalar,
    _build_advdiff_yukawa_b3_factors as _build_advdiff_yukawa_b3_factors,
    _build_cone_svd_b3_orbits as _build_cone_svd_b3_orbits,
    _build_cone_svd_proxy_shell as _build_cone_svd_proxy_shell,
    _build_m2l_dict_for_basis as _build_m2l_dict_for_basis,
    _classify_cone_3d as _classify_cone_3d,
    _compress_cone_m2l_svd as _compress_cone_m2l_svd,
    _cone_pullback_to_plus_z as _cone_pullback_to_plus_z,
    _ConeSVDM2L as _ConeSVDM2L,
    _inversion_involution_matrix as _inversion_involution_matrix,
    _sample_cone_proxy_points as _sample_cone_proxy_points,
    b3_canonical_orbit,
    select_orthonormal_order,
)
from volumential.fmm.nonclassical_pde_fmm._basis import (
    OrthonormalPDEBasis,
    VectorLegendrePDEBasis,
    _build_pde_collocation as _build_pde_collocation,
    _extract_mode_parities as _extract_mode_parities,
    _gl_two_shell_nodes_3d as _gl_two_shell_nodes_3d,
    _gl_two_shell_pos_octant_nodes_3d as _gl_two_shell_pos_octant_nodes_3d,
    _mono_to_leg_1d as _mono_to_leg_1d,
    _octant_sign_table as _octant_sign_table,
    _walsh_hadamard_8 as _walsh_hadamard_8,
    build_navier_all_orthant_m2m as build_navier_all_orthant_m2m,
    build_navier_orthonormal_basis,
    build_orthonormal_pde_basis,
    eval_navier_orthonormal_basis,
)
from volumential.fmm.nonclassical_pde_fmm._kifmm import (
    ProxySurfaceKIFMM3D,
    _apply_factored_svd_rows as _apply_factored_svd_rows,
    _eval_kernel_block_matrix as _eval_kernel_block_matrix,
    _factor_tikhonov_svd as _factor_tikhonov_svd,
    _kifmm_shell_nodes as _kifmm_shell_nodes,
    _KIFMMLevelOps as _KIFMMLevelOps,
    kifmm_cube_surface_points,
    select_kifmm_order,
)
from volumential.fmm.nonclassical_pde_fmm._octree import (
    DirectEvalResult,
    LevelInteractionList,
    NonClassicalFMMResult,
    UniformOctree3D,
    _build_near_offsets_for_pde as _build_near_offsets_for_pde,
    _encode_grid_index as _encode_grid_index,
    _evaluate_list1_near_field as _evaluate_list1_near_field,
    build_uniform_octree_3d,
    direct_evaluate_3d,
)
from volumential.fmm.nonclassical_pde_fmm._orthonormal import (
    OrthonormalPDEFMM3D,
    _OrthoLevelOps as _OrthoLevelOps,
)
from volumential.fmm.nonclassical_pde_fmm._specs import (
    _ISOTROPIC_MAC_RATIO as _ISOTROPIC_MAC_RATIO,
    DEFAULT_ADVECTION_DRIFT,
    DEFAULT_ANISOTROPIC_EIGENVALUES,
    DEFAULT_MODIFIED_BIHARMONIC_KAPPA,
    DEFAULT_NAVIER_MU,
    DEFAULT_NAVIER_NU,
    NonClassicalPDESpec,
    _analytic_contour_modulus_bound as _analytic_contour_modulus_bound,
    _default_rotation_3d as _default_rotation_3d,
    _real_kernel_min_modulus as _real_kernel_min_modulus,
    a_priori_error_bound,
    basis_dimension_comparison,
    make_advection_diffusion_pde,
    make_anisotropic_diffusion_pde,
    make_biharmonic_pde,
    make_modified_biharmonic_pde,
    make_navier_elasticity_pde,
)
from volumential.fmm.nonclassical_pde_fmm._validation import (
    compute_potential_errors,
    make_smooth_test_distribution,
    run_nonclassical_pde_comparison,
    verify_geometric_convergence,
)


__all__ = [
    "DEFAULT_ADVECTION_DRIFT",
    "DEFAULT_ANISOTROPIC_EIGENVALUES",
    "DEFAULT_MODIFIED_BIHARMONIC_KAPPA",
    "DEFAULT_NAVIER_MU",
    "DEFAULT_NAVIER_NU",
    "DirectEvalResult",
    "LevelInteractionList",
    "NonClassicalFMMResult",
    "NonClassicalPDESpec",
    "OrthonormalPDEBasis",
    "OrthonormalPDEFMM3D",
    "ProxySurfaceKIFMM3D",
    "UniformOctree3D",
    "VectorLegendrePDEBasis",
    "a_priori_error_bound",
    "b3_canonical_orbit",
    "basis_dimension_comparison",
    "build_navier_orthonormal_basis",
    "build_orthonormal_pde_basis",
    "build_uniform_octree_3d",
    "compute_potential_errors",
    "direct_evaluate_3d",
    "eval_navier_orthonormal_basis",
    "kifmm_cube_surface_points",
    "make_advection_diffusion_pde",
    "make_anisotropic_diffusion_pde",
    "make_biharmonic_pde",
    "make_modified_biharmonic_pde",
    "make_navier_elasticity_pde",
    "make_smooth_test_distribution",
    "run_nonclassical_pde_comparison",
    "select_kifmm_order",
    "select_orthonormal_order",
    "verify_geometric_convergence",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
