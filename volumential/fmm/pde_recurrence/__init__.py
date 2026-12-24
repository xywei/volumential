# SPDX-License-Identifier: MIT
"""Wave-14d Symbolic PDE Symmetry Detector & :math:`L^2(B^d)` Recurrence Engine.

Provides three clean, self-contained components for PDE-conforming FMMs:

1. :mod:`volumential.fmm.pde_recurrence.symmetry` — exact symbolic PDE
   symmetry detection
   (:func:`~volumential.fmm.pde_recurrence.symmetry.detect_pde_symmetry`) and
   automatic basis selection
   (:func:`~volumential.fmm.pde_recurrence.symmetry.select_pde_basis`) across
   scalar 2nd-order elliptic / convection--diffusion, higher-order
   affine-isotropic / polyharmonic / multi-Helmholtz, and 2D/3D isotropic
   vector systems (Stokes, Navier, Maxwell).
2. :mod:`volumential.fmm.pde_recurrence.recurrences` — numerically stable,
   :math:`L^2(\\hat{B}^d)`-orthonormal recurrence evaluators (2D/3D Laplace
   with both ``"orthonormal_ball"`` and ``"schmidt"`` normalizations, Miller
   downward Helmholtz/Yukawa, anisotropic/convection--diffusion,
   Almansi--Jacobi polyharmonic, screened biharmonic, 2D/3D Stokes, 3D Navier,
   3D Maxwell), exact analytic derivatives, volume-grid ``P2M``/``L2P``
   operators, and conditioning audits.
3. :mod:`volumential.fmm.pde_recurrence.compiled_kernels` — Loopty-verified
   (``0 REFUTED`` ISL facts) AVX-512/OpenMP :math:`O(p^2)` scattered-point
   ``P2M`` and ``L2P`` kernels over batched multi-box CSR point layouts, plus
   clean NumPy fallbacks.
"""

from __future__ import annotations

from volumential.fmm.pde_recurrence.compiled_kernels import (
    MAX_FUSED_BESSEL_ORDER,
    KernelBackend,
    ScatteredBoxChunks,
    affine_gauge_3d_loopty_kernel,
    l2p_anisotropic_3d,
    l2p_helmholtz_2d,
    l2p_helmholtz_3d,
    l2p_laplace_2d,
    l2p_laplace_2d_loopty_kernel,
    l2p_laplace_3d,
    l2p_laplace_3d_loopty_kernel,
    l2p_laplace_3d_mrhs_loopty_kernel,
    l2p_laplace_grad_3d,
    l2p_stokes_3d,
    l2p_weighted_2d_loopty_kernel,
    l2p_weighted_3d_loopty_kernel,
    l2p_yukawa_3d,
    miller_bessel_2d_loopty_kernel,
    miller_bessel_3d_loopty_kernel,
    p2m_anisotropic_3d,
    p2m_helmholtz_2d,
    p2m_helmholtz_3d,
    p2m_laplace_2d,
    p2m_laplace_2d_loopty_kernel,
    p2m_laplace_3d,
    p2m_laplace_3d_loopty_kernel,
    p2m_laplace_3d_mrhs_loopty_kernel,
    p2m_laplace_dipole_3d,
    p2m_stokes_3d,
    p2m_weighted_2d_loopty_kernel,
    p2m_weighted_3d_loopty_kernel,
    p2m_yukawa_3d,
    pack_csr_box_chunks,
    stokes_3d_mode_slices,
)
from volumential.fmm.pde_recurrence.recurrences import (
    ConditioningReport,
    GridP2ML2POperators,
    SolidHarmonicNormalization,
    StokesBasisEvaluation,
    build_grid_p2m_l2p,
    eval_anisotropic_elliptic,
    eval_helmholtz_2d,
    eval_helmholtz_3d,
    eval_laplace_2d,
    eval_laplace_3d,
    eval_maxwell_3d,
    eval_multi_helmholtz,
    eval_navier_3d,
    eval_pde_recurrence_basis,
    eval_polyharmonic,
    eval_screened_biharmonic,
    eval_stokes_2d,
    eval_stokes_3d,
    eval_yukawa_2d,
    eval_yukawa_3d,
    laplace_3d_recurrence_tables,
    measure_basis_conditioning,
    reduced_cylindrical_bessel_i,
    reduced_cylindrical_bessel_j,
    reduced_spherical_bessel_i,
    reduced_spherical_bessel_j,
    scalar_mode_count,
)
from volumential.fmm.pde_recurrence.symmetry import (
    BasisChoice,
    DomainChoice,
    PDESymmetryResult,
    SymmetryFamily,
    detect_pde_symmetry,
    select_pde_basis,
)


__all__ = [
    "MAX_FUSED_BESSEL_ORDER",
    "BasisChoice",
    "ConditioningReport",
    "DomainChoice",
    "GridP2ML2POperators",
    "KernelBackend",
    "PDESymmetryResult",
    "ScatteredBoxChunks",
    "SolidHarmonicNormalization",
    "StokesBasisEvaluation",
    "SymmetryFamily",
    "affine_gauge_3d_loopty_kernel",
    "build_grid_p2m_l2p",
    "detect_pde_symmetry",
    "eval_anisotropic_elliptic",
    "eval_helmholtz_2d",
    "eval_helmholtz_3d",
    "eval_laplace_2d",
    "eval_laplace_3d",
    "eval_maxwell_3d",
    "eval_multi_helmholtz",
    "eval_navier_3d",
    "eval_pde_recurrence_basis",
    "eval_polyharmonic",
    "eval_screened_biharmonic",
    "eval_stokes_2d",
    "eval_stokes_3d",
    "eval_yukawa_2d",
    "eval_yukawa_3d",
    "l2p_anisotropic_3d",
    "l2p_helmholtz_2d",
    "l2p_helmholtz_3d",
    "l2p_laplace_2d",
    "l2p_laplace_2d_loopty_kernel",
    "l2p_laplace_3d",
    "l2p_laplace_3d_loopty_kernel",
    "l2p_laplace_3d_mrhs_loopty_kernel",
    "l2p_laplace_grad_3d",
    "l2p_stokes_3d",
    "l2p_weighted_2d_loopty_kernel",
    "l2p_weighted_3d_loopty_kernel",
    "l2p_yukawa_3d",
    "laplace_3d_recurrence_tables",
    "measure_basis_conditioning",
    "miller_bessel_2d_loopty_kernel",
    "miller_bessel_3d_loopty_kernel",
    "p2m_anisotropic_3d",
    "p2m_helmholtz_2d",
    "p2m_helmholtz_3d",
    "p2m_laplace_2d",
    "p2m_laplace_2d_loopty_kernel",
    "p2m_laplace_3d",
    "p2m_laplace_3d_loopty_kernel",
    "p2m_laplace_3d_mrhs_loopty_kernel",
    "p2m_laplace_dipole_3d",
    "p2m_stokes_3d",
    "p2m_weighted_2d_loopty_kernel",
    "p2m_weighted_3d_loopty_kernel",
    "p2m_yukawa_3d",
    "pack_csr_box_chunks",
    "reduced_cylindrical_bessel_i",
    "reduced_cylindrical_bessel_j",
    "reduced_spherical_bessel_i",
    "reduced_spherical_bessel_j",
    "scalar_mode_count",
    "select_pde_basis",
    "stokes_3d_mode_slices",
]
