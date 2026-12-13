"""Dual-Space Multilevel Kernel-Splitting (DMK) mathematical core.

Exports the kernel-splitting families (Laplace, Yukawa, Stokes, Helmholtz,
and Maxwell) together with multilevel scale and plane-wave parameter
selection.
"""

from __future__ import annotations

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
    contract_axis,
    pw_colleague_translate,
    tensor_contract_nd,
)
from volumential.dmk.solver import DMKBoxTreeSolver
from volumential.dmk.splitting import (
    DMKLevelSpec,
    DMKPlanSpec,
    select_dmk_parameters,
)


__all__ = [
    "DMKBoxTreeSolver",
    "DMKExecutorCache",
    "DMKKernel",
    "DMKLevelSpec",
    "DMKPlanSpec",
    "HelmholtzDMKKernel",
    "LaplaceDMKKernel",
    "MaxwellDMKKernel",
    "StokesDMKKernel",
    "YukawaDMKKernel",
    "contract_axis",
    "pw_colleague_translate",
    "select_dmk_parameters",
    "tensor_contract_nd",
]
