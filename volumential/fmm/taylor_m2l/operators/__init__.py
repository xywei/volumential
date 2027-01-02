# SPDX-License-Identifier: MIT
"""Directional quadrature rules, monomial-exponential, and SVD M2L operators."""

from __future__ import annotations

from volumential.fmm.taylor_m2l.basis._kernel_parser import _bind_subpackage
from volumential.fmm.taylor_m2l.operators import _ggq_tables
from volumential.fmm.taylor_m2l.operators._ggq_tables import (
    _PRECOMPUTED_LAPLACE_GGQ,
)


__all__ = [
    "CONE_AXIS", "CONE_NAMES", "CONE_SIGN", "MonomialExpOperators",
    "SVDConePairOps", "SVDOperators", "TaylorQuadratureRule",
    "build_monomial_exp_operators", "build_svd_operators",
    "build_taylor_quadrature", "canonical_list2_cone_tables",
    "classify_list2_offset", "compute_m2l_memory_metrics",
    "cone_names_for_dim", "offset_to_local_frame", "select_taylor_m2l_order",
    "symbolic_kernel_axis_refl_signs",
]

_bind_subpackage(
    globals(), __name__, ("_quadrature", "_monomial", "_svd"), __all__,
    extra={
        "_ggq_tables": _ggq_tables,
        "_PRECOMPUTED_LAPLACE_GGQ": _PRECOMPUTED_LAPLACE_GGQ,
    },
)
