# SPDX-License-Identifier: MIT
"""Pluggable O(p^2) 6-cone M2L operators: symbolic ``monomial_exp`` and universal
``svd``.

Implements the two pluggable 6-cone M2L compressors sharing one Loopty runtime:

1. **Flagship ``m2l_mode="monomial_exp"`` (Zero Special Functions,
   Register-Resident)**:

   - Uses pure-algebraic degree-block Cartesian-to-Fourier transforms (exact
     trigonometric polynomial expansion of :math:`(\\cos\\phi)^\\alpha
     (\\sin\\phi)^\\beta`, zero Legendre/Bessel calls).
   - Evaluates radial polynomials via register-resident Horner in
     :math:`(\\rho\\lambda_k)^2` and MSB binary exponentiation directly from
     1D ``lam_rho`` (zero ``lam_pow_deg`` tables).
   - Evaluates azimuthal synthesis and adjoint projections via zero-trig-loop
     Goertzel--Clenshaw and Reinsch-stabilized recurrences in scalar shift
     registers (zero dense ``az`` tables, zero inner-loop trig calls).
   - Computes all 98 List-2 exponential translation shifts from tiny 1D factor
     tables (no dense ``98 x n_exp`` shift tables).
   - Lifts **3D Biharmonic** (:math:`r` via exact :math:`-\\partial_\\lambda`
     ``(1 + lam*z) exp(-lam*z)``) directly in exponential space.

2. **Universal ``m2l_mode="svd"`` (Works for EVERY Symbolic Kernel)**:

   - Symbolically/recursively builds the exact PDE-compressed M2L matrices on
     the 32 canonical :math:`+z`-cone quadrant offsets (``0 <= dx, dy <= 3``,
     ``dz in {2, 3}``).
   - Compresses them via 3D-parity-preserving SVD to rank
     :math:`r(\\varepsilon) \\ll n_{\\text{modes}}` verified to ``< tol`` across
     all 316 List-2 offsets.
   - Maps to all 6 cones via exact Cartesian axis swaps (with per-axis-pair
     compression for anisotropic tensor components such as
     Stokeslet/Elasticity).
"""

from __future__ import annotations

import contextlib
from typing import Any as Any

import numpy as np  # noqa: F401

from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel as ParsedTaylorKernel,
    TaylorBasisSpec as TaylorBasisSpec,
)
from volumential.fmm.taylor_m2l.operators._monomial import (
    MonomialExpOperators,
    _build_monomial_exp_ops_cached as _build_monomial_exp_ops_cached,
    _monomial_trig_fourier_coeffs as _monomial_trig_fourier_coeffs,
    build_monomial_exp_operators,
)
from volumential.fmm.taylor_m2l.operators._quadrature import (
    _EULER_GAMMA as _EULER_GAMMA,
    _PRECOMPUTED_LAPLACE_GGQ as _PRECOMPUTED_LAPLACE_GGQ,
    CONE_AXIS as _CONE_AXIS,
    CONE_NAMES as _CONE_NAMES,
    CONE_SIGN as _CONE_SIGN,
    TaylorQuadratureRule,
    _build_biharmonic_radial_nodes as _build_biharmonic_radial_nodes,
    _build_laplace_2d_radial_nodes as _build_laplace_2d_radial_nodes,
    _build_taylor_quadrature_cached as _build_taylor_quadrature_cached,
    _build_yukawa_2d_radial_nodes as _build_yukawa_2d_radial_nodes,
    _build_yukawa_radial_nodes as _build_yukawa_radial_nodes,
    _pick_azimuthal_ring_counts as _pick_azimuthal_ring_counts,
    build_taylor_quadrature,
    canonical_list2_cone_tables,
    classify_list2_offset,
    cone_names_for_dim,
    offset_to_local_frame,
    select_taylor_m2l_order,
)
from volumential.fmm.taylor_m2l.operators._svd import (
    SVDConePairOps,
    SVDOperators,
    _build_svd_ops_cached as _build_svd_ops_cached,
    _canonical_quadrant_offsets as _canonical_quadrant_offsets,
    _compress_cone_pair_svd as _compress_cone_pair_svd,
    _PermutedSymbolicKernel as _PermutedSymbolicKernel,
    _rotate_parsed_kernel_for_axis as _rotate_parsed_kernel_for_axis,
    build_svd_operators,
    compute_m2l_memory_metrics,
    symbolic_kernel_axis_refl_signs as symbolic_kernel_axis_refl_signs,
)


#: Canonical names of the 6 half-space directional cones in 3D.
CONE_NAMES: tuple[str, ...] = _CONE_NAMES

#: Axis-pair index for each 3D cone (0 for ±z, 1 for ±y, 2 for ±x).
CONE_AXIS: tuple[int, ...] = _CONE_AXIS

#: Sign (+1 or -1) of the primary axis displacement for each 3D cone.
CONE_SIGN: tuple[int, ...] = _CONE_SIGN


__all__ = [
    "CONE_AXIS",
    "CONE_NAMES",
    "CONE_SIGN",
    "MonomialExpOperators",
    "SVDConePairOps",
    "SVDOperators",
    "TaylorQuadratureRule",
    "build_monomial_exp_operators",
    "build_svd_operators",
    "build_taylor_quadrature",
    "canonical_list2_cone_tables",
    "classify_list2_offset",
    "compute_m2l_memory_metrics",
    "cone_names_for_dim",
    "offset_to_local_frame",
    "select_taylor_m2l_order",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
