# SPDX-License-Identifier: MIT
"""High-order 3D cut-cell volume potentials and Dirichlet BVP solvers."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import (
    agglomerated_ext as _ae,
    basis as _cb,
    closest_point as _cc,
    domains as _cd,
    green_bvp as _gb,
    intrinsic_bie as _ib,
    quadrature as _cq,
)
from volumential.fmm._cutcell_core.agglomerated_ext import (
    AgglomeratedExtensionFit,
    fit_legendre_agglomerated_extension,
    fit_naive_monomial_extension,
)
from volumential.fmm._cutcell_core.closest_point import (
    ClosestPointValidationReport,
    validate_closest_points,
)
from volumential.fmm._cutcell_core.domains import (
    SmoothDomain3D,
    make_ball_domain,
    make_halfspace_domain,
    make_parametric_domain,
    make_torus_domain,
    make_wavy_torus_domain,
)
from volumential.fmm._cutcell_core.green_bvp import (
    BVPResult3D,
    CurvedCapLayerData,
    CutCellWorkOverhead,
    ExteriorCapResult,
    ParticularSolution,
    VolumePotentialResult3D,
    cut_cell_volume_potential_dual_switch,
    direct_interior_green_potential,
    estimate_cutcell_work_overhead,
    exterior_cap_green_correction,
    polynomial_particular_solution,
    solve_cutcell_bvp_3d,
    solve_cutcell_volume_potential_3d,
)
from volumential.fmm._cutcell_core.intrinsic_bie import (
    IntrinsicBIEOperator,
    build_intrinsic_bie_operator,
)
from volumential.fmm._cutcell_core.quadrature import (
    CutCellBoundaryQuadrature,
    build_cutcell_boundary_quadrature,
)


_SUBMODS = (_ib, _gb, _cc, _cd, _ae, _cq, _cb)


def __getattr__(name: str) -> Any:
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
