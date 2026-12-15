"""Dual-Space Multilevel Kernel-Splitting (DMK) mathematical core.

Exports the kernel-splitting families (Laplace, Yukawa, Stokes, Helmholtz,
and Maxwell) together with multilevel scale and plane-wave parameter
selection.
"""

from __future__ import annotations

from volumential.dmk.box_dmk import (
    BoxDMKLocalEvaluator,
    SOGDecomposition,
    build_1d_gaussian_box_matrices,
    build_1d_second_derivative_matrix,
    build_sog_decomposition,
    make_box_dmk_solver,
)
from volumential.dmk.kernels import (
    DMKKernel,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    MaxwellDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
)
from volumential.dmk.loopy_kernels import (
    DMKExecutorCache,
    box_dmk_apply_laplacian_tail,
    box_dmk_csr_sog,
    box_dmk_directional_sog,
    contract_axis,
    pw_colleague_translate,
    pw_directional_colleague_translate,
    tensor_contract_nd,
)
from volumential.dmk.pydmk_backend import (
    DMKComparisonResult,
    PYDMK_KERNEL_IDS,
    PyDMKParticleSolver,
    PyDMKVolumeSolver,
    compare_with_pydmk,
    make_pydmk_volume_solver,
)
from volumential.dmk.solver import DMKBoxTreeSolver
from volumential.dmk.splitting import (
    DMKLevelSpec,
    DMKPlanSpec,
    select_dmk_parameters,
)
from volumential.dmk.volume_list1 import (
    VolumeDMKList1Evaluator,
    make_volume_dmk_solver,
)


__all__ = [
    "BoxDMKLocalEvaluator",
    "DMKBoxTreeSolver",
    "DMKComparisonResult",
    "DMKExecutorCache",
    "DMKKernel",
    "DMKLevelSpec",
    "DMKPlanSpec",
    "HelmholtzDMKKernel",
    "LaplaceDMKKernel",
    "MaxwellDMKKernel",
    "PYDMK_KERNEL_IDS",
    "PyDMKParticleSolver",
    "PyDMKVolumeSolver",
    "SOGDecomposition",
    "StokesDMKKernel",
    "VolumeDMKList1Evaluator",
    "YukawaDMKKernel",
    "box_dmk_apply_laplacian_tail",
    "box_dmk_csr_sog",
    "box_dmk_directional_sog",
    "build_1d_gaussian_box_matrices",
    "build_1d_second_derivative_matrix",
    "build_sog_decomposition",
    "compare_with_pydmk",
    "contract_axis",
    "make_box_dmk_solver",
    "make_pydmk_volume_solver",
    "make_volume_dmk_solver",
    "pw_colleague_translate",
    "pw_directional_colleague_translate",
    "select_dmk_parameters",
    "tensor_contract_nd",
]
