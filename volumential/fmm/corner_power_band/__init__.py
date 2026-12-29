# SPDX-License-Identifier: MIT
"""2D corner fixed-band-of-powers density basis and RCIP-compatible operators.

Implements a universal fixed-band-of-powers boundary density basis on a 2D
corner zone :math:`t \\in (0, 1]`,

.. math::

   \\rho(t) = c_0 + \\sum_{i=1}^{m} c_i t^{\\beta_i} \\quad (\\text{Dirichlet}),
   \\qquad
   \\rho(t) = \\sum_{i=1}^{m} c_i t^{\\beta_i - 1} \\quad (\\text{Neumann}),

with exponents :math:`\\beta_i \\in [\\beta_{\\min}, \\beta_{\\max}]`
(default :math:`[1/2, 50]`) and collocation nodes :math:`t_j \\in (0, 1)`
derived from the singular functions of the truncated Laplace transform.
Because all non-zero straight-wedge Laplace density exponents satisfy
:math:`\\beta > 1/2` (Dirichlet double layer) or :math:`\\beta - 1 > -1/2`
(Neumann single layer) for every interior opening angle
:math:`0 < \\omega < 2\\pi`, one universal table serves every opening angle
without knowing the corner angle or searching for exponents.

Key capabilities
----------------

1. **Universal power-band basis** (:class:`PowerBandCornerBasis`,
   :func:`build_power_band_basis`, :func:`get_power_band_table`,
   :func:`generate_power_band_table`):
   forms the ill-conditioned collocation inverse :math:`B^{-1}` in extended
   decimal precision using Python's standard-library :mod:`decimal` module
   (requiring only ``numpy`` and ``scipy`` at runtime, with ``mpmath``
   optional for custom non-tabulated bands) and evaluates the universal
   interpolation matrix :math:`E(t) = f(t) B^{-1}` in vectorized double-double
   arithmetic.
2. **RCIP-compatible compressed corner operator** (:class:`CornerOptions`,
   :class:`CornerBlock`, :func:`build_power_band_corner_operator`,
   :func:`build_dyadic_rcip_corner_operator`):
   builds the compressed corner inverse :math:`R = W_c^{-1} M A_{bb}^{-1} P`
   on the standard 4-panel corner star (in both counterclockwise 2D polygon
   ordering and the ``[C+, C-, B+, B-]`` ordering of 3D edge RCIP), and
   supports plugging :math:`R_0 = R_{\\text{power\\_band}}` into
   :math:`m \\ge 0` outer dyadic RCIP shells with exact downward density
   reconstruction.
3. **Polygon / curved-arc Laplace BIE solver, corner value split, and
   near-corner gradient evaluation** (:class:`PolygonDomain2D`,
   :class:`ShiftedChebyshevSideFit`, :class:`CornerBVPSolution`,
   :func:`solve_polygon_laplace_power_band`, :func:`make_benchmark_polygon`):
   uses exact corner-relative coordinate offsets, solves interior Dirichlet
   and Neumann Laplace problems, and provides cancellation-free corner value
   splitting (:math:`\\rho = b_j + \\rho_1`) and optional ring projection to
   preserve near-corner gradient accuracy down to :math:`r = 10^{-12}` even at
   convex corners.

References
----------

- Z. Zhao and K. Serkh, *On the approximation of singular functions by
  series of powers*, arXiv:2308.10439.
- J. Hoskins, V. Rokhlin, and K. Serkh, *On the numerical solution of
  elliptic partial differential equations on polygonal domains*, SIAM Journal
  on Scientific Computing 41(4), A2552--A2578, 2019, doi:10.1137/18M1199034.
- J. Bremer, V. Rokhlin, and I. Sammis, *Universal quadratures for boundary
  integral equations on two-dimensional domains with corners*, Journal of
  Computational Physics 229(22), 8259--8280, 2010,
  doi:10.1016/j.jcp.2010.06.040; and J. Bremer and V. Rokhlin, 2010.
- K. Serkh and V. Rokhlin, *On the solution of elliptic partial differential
  equations on regions with corners*, Journal of Computational Physics 305,
  150--171, 2016.
- J. Hoskins and M. Rachh, arXiv:1907.10718 and arXiv:2001.05434.
- J. Helsing, *Solving integral equations on piecewise smooth boundaries
  using the RCIP method: a tutorial*, arXiv:1207.6737, and arXiv:2102.03504,
  arXiv:2411.05761.
- B. Beckermann and A. Townsend, *On the singular values of matrices with
  displacement structure*, arXiv:1609.09494.
- A. Gopal and L. N. Trefethen, *Solving Laplace problems with corner
  singularities via rational functions*, arXiv:1905.02960.
- R. Kress / arXiv:1310.6170 (subtraction of the corner density value).
"""

from __future__ import annotations

import numpy as np  # noqa: F401 (runtime namespace for get_type_hints on rebound dataclasses)

from volumential.fmm.corner_power_band._dd_linalg import (
    _DD_UNDERFLOW_GUARD as _DD_UNDERFLOW_GUARD,
    _DEKKER_SPLIT as _DEKKER_SPLIT,
    _dd_add as _dd_add,
    _dd_matmul as _dd_matmul,
    _dd_mul as _dd_mul,
    _dd_two_prod as _dd_two_prod,
    _dd_two_sum as _dd_two_sum,
    _decimal_to_dd as _decimal_to_dd,
    _eval_basis_dd as _eval_basis_dd,
    _eval_dyadic_fine_basis_dd as _eval_dyadic_fine_basis_dd,
    _gauss_legendre_rule as _gauss_legendre_rule,
    _gauss_unit_interval as _gauss_unit_interval,
    _invert_collocation_decimal as _invert_collocation_decimal,
    _legendre_interp_matrix as _legendre_interp_matrix,
)
from volumential.fmm.corner_power_band._tables_data import (
    _STANDARD_ZHAO_SERKH_TABLES as _STANDARD_ZHAO_SERKH_TABLES,
    _TableEntry as _TableEntry,
)
from volumential.fmm.corner_power_band.basis import (
    PowerBandCornerBasis,
    PowerBandTable,
    _canonical_tol_key as _canonical_tol_key,
    build_power_band_basis,
    generate_power_band_table,
    get_power_band_table,
    select_dirichlet_constant_node,
)
from volumential.fmm.corner_power_band.eval import (
    CornerBVPSolution,
    _dirichlet_kernel_diff_from_corner as _dirichlet_kernel_diff_from_corner,
    _evaluate_panel_potential_and_grad as _evaluate_panel_potential_and_grad,
    _mgs_gmres as _mgs_gmres,
)
from volumential.fmm.corner_power_band.geometry import (
    BoundaryPoints2D,
    PolygonDomain2D,
    ShiftedChebyshevSideFit,
    _bie_kernel_matrix as _bie_kernel_matrix,
    _boundary_displacements as _boundary_displacements,
    _BoundaryPanel as _BoundaryPanel,
    _coarse_polygon_mesh as _coarse_polygon_mesh,
    _panel_points as _panel_points,
    _shifted_chebyshev_and_diff as _shifted_chebyshev_and_diff,
    _sinc_rad as _sinc_rad,
    make_benchmark_polygon,
)
from volumential.fmm.corner_power_band.mixed import (
    MixedCornerBVPSolution,
    _eval_mixed_harmonic_basis as _eval_mixed_harmonic_basis,
    _mixed_ds_kernel_matrix as _mixed_ds_kernel_matrix,
    solve_polygon_laplace_mixed,
)
from volumential.fmm.corner_power_band.operator import (
    CornerBlock,
    CornerOptions,
    _ccw_to_rcip3d_permutation as _ccw_to_rcip3d_permutation,
    _DyadicShellLevel as _DyadicShellLevel,
    _rcip_prolong_restrict_1d as _rcip_prolong_restrict_1d,
    _rcip_step_ccw as _rcip_step_ccw,
    _wedge_6panel_blocks_ccw as _wedge_6panel_blocks_ccw,
    _wedge_opposite_kernel as _wedge_opposite_kernel,
    build_dyadic_rcip_corner_operator,
    build_power_band_corner_operator,
)
from volumential.fmm.corner_power_band.solver import (
    _build_curved_corner_operator_hybrid as _build_curved_corner_operator_hybrid,
    _solve_direct_power_band as _solve_direct_power_band,
    solve_polygon_laplace_power_band,
)


__all__ = [
    "BoundaryPoints2D",
    "CornerBVPSolution",
    "CornerBlock",
    "CornerOptions",
    "MixedCornerBVPSolution",
    "PolygonDomain2D",
    "PowerBandCornerBasis",
    "PowerBandTable",
    "ShiftedChebyshevSideFit",
    "build_dyadic_rcip_corner_operator",
    "build_power_band_basis",
    "build_power_band_corner_operator",
    "generate_power_band_table",
    "get_power_band_table",
    "make_benchmark_polygon",
    "select_dirichlet_constant_node",
    "solve_polygon_laplace_mixed",
    "solve_polygon_laplace_power_band",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
