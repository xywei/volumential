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
from volumential.dmk.splitting import (
    DMKLevelSpec,
    DMKPlanSpec,
    select_dmk_parameters,
)


__all__ = [
    "DMKKernel",
    "DMKLevelSpec",
    "DMKPlanSpec",
    "HelmholtzDMKKernel",
    "LaplaceDMKKernel",
    "MaxwellDMKKernel",
    "StokesDMKKernel",
    "YukawaDMKKernel",
    "select_dmk_parameters",
]
