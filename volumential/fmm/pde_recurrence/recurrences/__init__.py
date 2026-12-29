# SPDX-License-Identifier: MIT
"""Exact :math:`L^2(B^d)` orthonormal PDE recurrence evaluators (2D & 3D).

Provides numerically rock-solid, vectorized basis and derivative evaluators for
every symmetric PDE family detected by
:mod:`volumential.fmm.pde_recurrence.symmetry`:

- **2D & 3D Laplace**: real circular/solid-harmonic recurrences orthonormal on
  the unit ball :math:`\\hat{B}^d`, with exact 1--2 term gradients and arbitrary
  higher derivatives :math:`\\partial^{\\boldsymbol{j}}`.
- **2D & 3D Helmholtz & Yukawa**: unconditionally stable Miller downward
  recurrence for reduced cylindrical/spherical Bessel functions
  :math:`f_n(z) = (2n+1)!!\\, j_n(z)/z^n` (and :math:`i_n, J_n, I_n`), smooth at
  :math:`z = 0` and :math:`k \\to 0`, with exact 2-term Cartesian gradients.
- **Anisotropic 2nd-order elliptic & convection--diffusion**: automatic affine
  transform :math:`\\tilde{\\mathbf{x}} = L^{-1}\\mathbf{x}` and exponential
  gauge :math:`e^{-\\tilde{\\mathbf{b}}\\cdot\\tilde{\\mathbf{x}}}` with exact
  chain- and product-rule derivatives.
- **Polyharmonic (:math:`\\Delta^m u = 0`) & Screened Biharmonic /
  Multi-Helmholtz**: exact :math:`L^2(\\hat{B}^d)`-orthonormal Almansi--Jacobi
  basis and smooth radial Gram--Schmidt Laplace+Yukawa/Helmholtz sums.
- **Vector PDE systems**: 2D Goursat & 3D Lamb Stokes (velocity, pressure,
  stress/traction), 3D Papkovich--Neuber / Lamb Navier elasticity, and 3D
  time-harmonic Debye Maxwell (:math:`\\mathbf{M}_{n,m}, \\mathbf{N}_{n,m}`).
- **Volume-grid ``P2M`` / ``L2P`` builder & conditioning audit helpers**.
"""


from __future__ import annotations

import contextlib
from typing import Any, Literal  # noqa: F401

import numpy as np  # noqa: F401

from volumential.fmm.pde_recurrence.recurrences.bessel import (
    _eval_bessel_2d as _eval_bessel_2d,
    _eval_bessel_3d as _eval_bessel_3d,
    _f0_f1_spherical_j as _f0_f1_spherical_j,
    _quantize_param as _quantize_param,
    _radial_l2_norms_bessel as _radial_l2_norms_bessel,
    eval_helmholtz_2d,
    eval_helmholtz_3d,
    eval_yukawa_2d,
    eval_yukawa_3d,
    reduced_cylindrical_bessel_i,
    reduced_cylindrical_bessel_j,
    reduced_spherical_bessel_i,
    reduced_spherical_bessel_j,
)
from volumential.fmm.pde_recurrence.recurrences.dispatch import (
    ConditioningReport,
    GridP2ML2POperators,
    _sample_unit_ball_quadrature as _sample_unit_ball_quadrature,
    _weighted_cond as _weighted_cond,
    build_grid_p2m_l2p,
    eval_pde_recurrence_basis,
    measure_basis_conditioning,
)
from volumential.fmm.pde_recurrence.recurrences.higher_order import (
    _jacobi_p0_beta as _jacobi_p0_beta,
    _screened_biharmonic_radial_gram as _screened_biharmonic_radial_gram,
    eval_anisotropic_elliptic,
    eval_multi_helmholtz,
    eval_polyharmonic,
    eval_screened_biharmonic,
)
from volumential.fmm.pde_recurrence.recurrences.laplace import (
    SolidHarmonicNormalization,
    _as_points as _as_points,
    _column_equilibrate as _column_equilibrate,
    _default_radius as _default_radius,
    _laplace_2d_raw_cs as _laplace_2d_raw_cs,
    _laplace_2d_weights as _laplace_2d_weights,
    _laplace_3d_diff_ops_raw as _laplace_3d_diff_ops_raw,
    _laplace_3d_raw_cs as _laplace_3d_raw_cs,
    _laplace_3d_raw_grad as _laplace_3d_raw_grad,
    _schmidt_perm_from_orthonormal as _schmidt_perm_from_orthonormal,
    _schmidt_weights_in_schmidt_order as _schmidt_weights_in_schmidt_order,
    eval_laplace_2d,
    eval_laplace_3d,
    laplace_3d_recurrence_tables,
    scalar_mode_count,
)
from volumential.fmm.pde_recurrence.recurrences.vector import (
    StokesBasisEvaluation,
    eval_maxwell_3d,
    eval_navier_3d,
    eval_stokes_2d,
    eval_stokes_3d,
)
from volumential.fmm.pde_recurrence.symmetry import (  # noqa: F401
    PDESymmetryResult,
)


__all__ = [
    "ConditioningReport",
    "GridP2ML2POperators",
    "SolidHarmonicNormalization",
    "StokesBasisEvaluation",
    "build_grid_p2m_l2p",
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
    "laplace_3d_recurrence_tables",
    "measure_basis_conditioning",
    "reduced_cylindrical_bessel_i",
    "reduced_cylindrical_bessel_j",
    "reduced_spherical_bessel_i",
    "reduced_spherical_bessel_j",
    "scalar_mode_count",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
