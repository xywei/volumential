# SPDX-License-Identifier: MIT
"""2D corner fixed-band-of-powers density basis and RCIP-compatible operators."""

from __future__ import annotations

import numpy as np  # noqa: F401 (runtime namespace for get_type_hints)

from . import (
    _dd_linalg as _dd,
    _tables_data as _td,
    basis as _bs,
    eval as _ev,
    geometry as _g,
    mixed as _mx,
    operator as _op,
    solver as _so,
)
from ._precond import (
    CornerBlockPreconditioner,
    build_corner_bie_linear_operator,
    build_corner_block_preconditioner,
)
from .basis import (
    PowerBandCornerBasis,
    PowerBandTable,
    build_power_band_basis,
    generate_power_band_table,
    get_power_band_table,
    select_dirichlet_constant_node,
)
from .eval import CornerBVPSolution
from .geometry import (
    BoundaryPoints2D,
    PolygonDomain2D,
    ShiftedChebyshevSideFit,
    make_benchmark_polygon,
)
from .mixed import MixedCornerBVPSolution, solve_polygon_laplace_mixed
from .operator import (
    CornerBlock,
    CornerOptions,
    build_dyadic_rcip_corner_operator,
    build_power_band_corner_operator,
)
from .solver import solve_polygon_laplace_power_band


for _mod, _names in (
    (_dd, (
        "_DD_UNDERFLOW_GUARD _DEKKER_SPLIT _dd_add _dd_matmul _dd_mul "
        "_dd_two_prod _dd_two_sum _decimal_to_dd _eval_basis_dd "
        "_eval_dyadic_fine_basis_dd _gauss_legendre_rule _gauss_unit_interval "
        "_invert_collocation_decimal _legendre_interp_matrix"
    )),
    (_td, "_STANDARD_ZHAO_SERKH_TABLES _TableEntry"),
    (_bs, "_canonical_tol_key"),
    (_ev, (
        "_dirichlet_kernel_diff_from_corner _evaluate_panel_potential_and_grad "
        "_mgs_gmres"
    )),
    (_g, (
        "_bie_kernel_matrix _boundary_displacements _BoundaryPanel "
        "_coarse_polygon_mesh _panel_points _sinc_rad _shifted_chebyshev_and_diff"
    )),
    (_mx, "_eval_mixed_harmonic_basis _mixed_ds_kernel_matrix"),
    (_op, (
        "_ccw_to_rcip3d_permutation _DyadicShellLevel _rcip_step_ccw "
        "_rcip_prolong_restrict_1d _wedge_6panel_blocks_ccw _wedge_opposite_kernel"
    )),
    (_so, "_build_curved_corner_operator_hybrid _solve_direct_power_band"),
):
    for _n in _names.split():
        globals()[_n] = getattr(_mod, _n)

__all__ = [
    "BoundaryPoints2D", "CornerBVPSolution", "CornerBlock",
    "CornerBlockPreconditioner", "CornerOptions",
    "MixedCornerBVPSolution", "PolygonDomain2D", "PowerBandCornerBasis",
    "PowerBandTable", "ShiftedChebyshevSideFit",
    "build_corner_bie_linear_operator", "build_corner_block_preconditioner",
    "build_dyadic_rcip_corner_operator", "build_power_band_basis",
    "build_power_band_corner_operator", "generate_power_band_table",
    "get_power_band_table", "make_benchmark_polygon",
    "select_dirichlet_constant_node", "solve_polygon_laplace_mixed",
    "solve_polygon_laplace_power_band",
]

for _n in __all__:
    if (
        (_o := globals().get(_n)) is not None
        and getattr(_o, "__module__", "").startswith(f"{__name__}.")
    ):
        _o.__module__ = __name__
del _mod, _names, _n, _o
