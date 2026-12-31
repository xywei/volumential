# SPDX-License-Identifier: MIT
"""Exact :math:`O(p)` / :math:`O(p^2)` PDE recurrence FMM basis & kernels."""

from __future__ import annotations

from typing import Any

from volumential.fmm.pde_recurrence import (
    compiled_kernels as _ck,
    recurrences as _rec,
    symmetry as _sym,
)
from volumential.fmm.pde_recurrence.compiled_kernels import (
    KernelBackend as KernelBackend,
    ScatteredBoxChunks as ScatteredBoxChunks,
)
from volumential.fmm.pde_recurrence.recurrences import (
    ConditioningReport as ConditioningReport,
    GridP2ML2POperators as GridP2ML2POperators,
    SolidHarmonicNormalization as SolidHarmonicNormalization,
    StokesBasisEvaluation as StokesBasisEvaluation,
)
from volumential.fmm.pde_recurrence.symmetry import (
    BasisChoice as BasisChoice,
    DomainChoice as DomainChoice,
    PDESymmetryResult as PDESymmetryResult,
    SymmetryFamily as SymmetryFamily,
)


__all__ = [
    "MAX_FUSED_BESSEL_ORDER", "BasisChoice", "ConditioningReport", "DomainChoice",
    "GridP2ML2POperators", "KernelBackend", "PDESymmetryResult",
    "ScatteredBoxChunks", "SolidHarmonicNormalization", "StokesBasisEvaluation",
    "SymmetryFamily", "affine_gauge_3d_loopty_kernel", "build_grid_p2m_l2p",
    "detect_pde_symmetry", "eval_anisotropic_elliptic", "eval_helmholtz_2d",
    "eval_helmholtz_3d", "eval_laplace_2d", "eval_laplace_3d", "eval_maxwell_3d",
    "eval_multi_helmholtz", "eval_navier_3d", "eval_pde_recurrence_basis",
    "eval_polyharmonic", "eval_screened_biharmonic", "eval_stokes_2d",
    "eval_stokes_3d", "eval_yukawa_2d", "eval_yukawa_3d", "l2p_anisotropic_3d",
    "l2p_helmholtz_2d", "l2p_helmholtz_3d", "l2p_laplace_2d",
    "l2p_laplace_2d_loopty_kernel", "l2p_laplace_3d",
    "l2p_laplace_3d_loopty_kernel", "l2p_laplace_3d_mrhs_loopty_kernel",
    "l2p_laplace_grad_3d", "l2p_stokes_3d", "l2p_weighted_2d_loopty_kernel",
    "l2p_weighted_3d_loopty_kernel", "l2p_yukawa_3d",
    "laplace_3d_recurrence_tables", "measure_basis_conditioning",
    "miller_bessel_2d_loopty_kernel", "miller_bessel_3d_loopty_kernel",
    "p2m_anisotropic_3d", "p2m_helmholtz_2d", "p2m_helmholtz_3d",
    "p2m_laplace_2d", "p2m_laplace_2d_loopty_kernel", "p2m_laplace_3d",
    "p2m_laplace_3d_loopty_kernel", "p2m_laplace_3d_mrhs_loopty_kernel",
    "p2m_laplace_dipole_3d", "p2m_stokes_3d", "p2m_weighted_2d_loopty_kernel",
    "p2m_weighted_3d_loopty_kernel", "p2m_yukawa_3d", "pack_csr_box_chunks",
    "reduced_cylindrical_bessel_i", "reduced_cylindrical_bessel_j",
    "reduced_spherical_bessel_i", "reduced_spherical_bessel_j",
    "scalar_mode_count", "select_pde_basis", "stokes_3d_mode_slices",
]

for _m in (_ck, _rec, _sym):
    for _n in __all__:
        if _n not in globals() and hasattr(_m, _n):
            globals()[_n] = getattr(_m, _n)
del _m, _n

def __getattr__(name: str) -> Any:
    """Resolve dynamic package attributes for static type checkers."""
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
