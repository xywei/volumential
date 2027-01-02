# SPDX-License-Identifier: MIT
"""High-order 3D cut-cell volume potentials and Dirichlet BVP solvers."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import (
    basis as _cb,
    closest_point as _cc,
    sinh_duffy as _sd,
)
from volumential.fmm.cutcell_high_order_bvp import (
    _quad_2d,
    bie,
    bvp,
    closest_point,
    domains,
    extension,
    green,
    particular,
    quadrature,
    volume,
)
from volumential.fmm.cutcell_high_order_bvp.bie import (
    IntrinsicBIEOperator,
    build_intrinsic_bie_operator,
)
from volumential.fmm.cutcell_high_order_bvp.bvp import (
    BVPResult3D,
    CutCellWorkOverhead,
    estimate_cutcell_work_overhead,
    solve_cutcell_bvp_3d,
)
from volumential.fmm.cutcell_high_order_bvp.closest_point import (
    ClosestPointValidationReport,
    validate_closest_points,
)
from volumential.fmm.cutcell_high_order_bvp.domains import (
    SmoothDomain3D,
    make_ball_domain,
    make_halfspace_domain,
    make_parametric_domain,
    make_torus_domain,
    make_wavy_torus_domain,
)
from volumential.fmm.cutcell_high_order_bvp.extension import (
    AgglomeratedExtensionFit,
    fit_legendre_agglomerated_extension,
    fit_naive_monomial_extension,
)
from volumential.fmm.cutcell_high_order_bvp.green import (
    CurvedCapLayerData,
    ExteriorCapResult,
    cut_cell_volume_potential_dual_switch,
    direct_interior_green_potential,
    exterior_cap_green_correction,
)
from volumential.fmm.cutcell_high_order_bvp.particular import (
    ParticularSolution,
    polynomial_particular_solution,
)
from volumential.fmm.cutcell_high_order_bvp.quadrature import (
    CutCellBoundaryQuadrature,
    build_cutcell_boundary_quadrature,
)
from volumential.fmm.cutcell_high_order_bvp.volume import (
    VolumePotentialResult3D,
    solve_cutcell_volume_potential_3d,
)


_SUBMODS = (
    bie, bvp, closest_point, domains, extension, green, particular,
    quadrature, volume, _quad_2d, _cb, _sd, _cc,
)

def __getattr__(name: str) -> Any:
    """Resolve private helper re-exports from submodules and ``_cutcell_core``."""
    for mod in _SUBMODS:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AgglomeratedExtensionFit", "BVPResult3D", "ClosestPointValidationReport",
    "CurvedCapLayerData", "CutCellBoundaryQuadrature", "CutCellWorkOverhead",
    "ExteriorCapResult", "IntrinsicBIEOperator", "ParticularSolution",
    "SmoothDomain3D", "VolumePotentialResult3D",
    "build_cutcell_boundary_quadrature", "build_intrinsic_bie_operator",
    "cut_cell_volume_potential_dual_switch", "direct_interior_green_potential",
    "estimate_cutcell_work_overhead", "exterior_cap_green_correction",
    "fit_legendre_agglomerated_extension", "fit_naive_monomial_extension",
    "make_ball_domain", "make_halfspace_domain", "make_parametric_domain",
    "make_torus_domain", "make_wavy_torus_domain",
    "polynomial_particular_solution", "solve_cutcell_bvp_3d",
    "solve_cutcell_volume_potential_3d", "validate_closest_points",
]
for _nm in __all__:
    _obj = globals().get(_nm)
    if _obj is not None and getattr(_obj, "__module__", "").startswith(
        (f"{__name__}.", "volumential.fmm._cutcell_core.")
    ):
        _obj.__module__ = __name__
del _nm, _obj
