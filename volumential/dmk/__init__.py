"""Dual-Space Multilevel Kernel-Splitting (DMK) mathematical core.

Exports the kernel-splitting families (Laplace, Yukawa, Stokes, Helmholtz,
and Maxwell) together with multilevel scale and plane-wave parameter
selection, native Loopty DMK / Box-DMK solvers, and optional Flatiron
``dmk`` (``pdmk``) and ``BoxDMK`` (``libboxdmk``) backends.
"""

from __future__ import annotations

from volumential._runtime.precision import (
    PrecisionMode,
    PrecisionReport,
    PrecisionStageError,
    PrecisionTrace,
    per_box_rescale,
    per_box_unscale,
    resolve_precision,
)
from volumential.dmk.box_dmk import (
    BoxDMKLocalEvaluator,
    SOGDecomposition,
    build_1d_gaussian_box_matrices,
    build_1d_second_derivative_matrix,
    build_sog_decomposition,
    make_box_dmk_solver,
)
from volumential.dmk.flatiron_bdmk import (
    BDMK_KERNEL_IDS,
    BDMK_SUMPY_SCALES,
    BDMKResult,
    BDMKTreeLayout,
    FlatironBoxDMKSolver,
    boxtree_to_bdmk_tree,
    load_boxdmk_library,
    make_flatiron_bdmk_solver,
)
from volumential.dmk.kernels import (
    DMKKernel,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    MaxwellDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
)
from volumential.dmk.ops import (
    box_dmk_apply_laplacian_tail,
    box_dmk_csr_sog,
    box_dmk_directional_sog,
    contract_axis,
    pw_colleague_translate,
    pw_directional_colleague_translate,
    tensor_contract_nd,
)
from volumential.dmk.pydmk_backend import (
    PYDMK_KERNEL_IDS,
    DMKComparisonResult,
    PersistentPDMKTree,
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
    "BDMK_KERNEL_IDS",
    "BDMK_SUMPY_SCALES",
    "PYDMK_KERNEL_IDS",
    "BDMKResult",
    "BDMKTreeLayout",
    "BoxDMKLocalEvaluator",
    "DMKBoxTreeSolver",
    "DMKComparisonResult",
    "DMKKernel",
    "DMKLevelSpec",
    "DMKPlanSpec",
    "FlatironBoxDMKSolver",
    "HelmholtzDMKKernel",
    "LaplaceDMKKernel",
    "MaxwellDMKKernel",
    "PersistentPDMKTree",
    "PrecisionMode",
    "PrecisionReport",
    "PrecisionStageError",
    "PrecisionTrace",
    "PyDMKParticleSolver",
    "PyDMKVolumeSolver",
    "SOGDecomposition",
    "StokesDMKKernel",
    "VolumeDMKList1Evaluator",
    "YukawaDMKKernel",
    "box_dmk_apply_laplacian_tail",
    "box_dmk_csr_sog",
    "box_dmk_directional_sog",
    "boxtree_to_bdmk_tree",
    "build_1d_gaussian_box_matrices",
    "build_1d_second_derivative_matrix",
    "build_sog_decomposition",
    "compare_with_pydmk",
    "contract_axis",
    "load_boxdmk_library",
    "make_box_dmk_solver",
    "make_flatiron_bdmk_solver",
    "make_pydmk_volume_solver",
    "make_volume_dmk_solver",
    "per_box_rescale",
    "per_box_unscale",
    "pw_colleague_translate",
    "pw_directional_colleague_translate",
    "resolve_precision",
    "select_dmk_parameters",
    "tensor_contract_nd",
]
