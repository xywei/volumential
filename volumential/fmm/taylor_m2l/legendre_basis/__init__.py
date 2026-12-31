# SPDX-License-Identifier: MIT
"""Orthonormal PDE-conforming Legendre basis and Spherical Bessel M2L projection.

Implements Wave-14a's unconditionally well-conditioned (:math:`\\kappa_2(Q) = 1`)
orthonormal Legendre polynomial basis on :math:`[-\\tfrac{1}{2}, \\tfrac{1}{2}]^d`
for :math:`d \\in \\{1, 2, 3\\}`:

1. **Orthonormal Tensor Legendre & Exact Differentiation**:
   :math:`\\hat{P}_n(u) = \\sqrt{2n + 1}\\, P_n(2u)` with exact sparse
   upper-triangular differentiation matrices :math:`D_x, D_y, D_z`.
2. **Parity-Blocked Constant-Coefficient PDE Nullspace**:
   Computes :math:`Q = \\ker(\\Pi_{\\mathbb{P}_{p-m}} \\mathcal{L}(D_x, D_y, D_z))`
   via automatic reflection-parity-blocked Householder QR for arbitrary
   constant-coefficient linear PDEs
   :math:`\\mathcal{L}(\\partial) = \\sum c_{\\boldsymbol{\\beta}}
   \\partial^{\\boldsymbol{\\beta}}`
   (including fast specialized paths for Laplace, Yukawa, Helmholtz, Biharmonic,
   and shifted-PDE envelopes :math:`\\Delta + 2\\mathbf{a}\\cdot\\nabla`, plus
   arbitrary anisotropic elliptic, convection--diffusion, modified biharmonic,
   and symbolic SymPy/Pymbolic/:mod:`sumpy` PDEs), achieving
   :math:`\\kappa_2(Q) = 1.000` and strictly unitary axis swaps
   (:math:`\\|W^H W - I\\| < 10^{-13}`) even at :math:`p = 48, kb = 40`.
3. **Spherical Bessel / 1D-FFT-Bessel Plane-Wave Projection + :math:`L_z`
   Azimuthal Decoupling**:
   Projects orthonormal Legendre modes directly onto directional exponential
   rings using closed-form spherical Bessel transforms (:math:`j_a(\\lambda/2)`,
   :math:`i_g(s/2)`) in 1D/2D and 1D-FFT-Bessel in 3D, with exact
   :math:`L_z = x\\partial_y - y\\partial_x` azimuthal block-decoupling
   (:math:`O(n_\\lambda p^2)` radial T2E/E2T without matrix inversion) for
   axisymmetric homogeneous PDEs.
4. **Resonance-Free 2-Shell Collocation M2L / M2P / P2L & Per-Level Adaptive
   Order :math:`p(L)`**:
   Builds derivative-free, monomial-free M2L, M2P, and P2L operators for
   arbitrary kernels (including intermediate-frequency Helmholtz up to large
   :math:`kb`) and supports rectangular :math:`p_{\\text{child}} \\to
   p_{\\text{parent}}` Walsh--Hadamard M2M/L2L across tree levels.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping as Mapping, Sequence as Sequence
from typing import Any as Any

import numpy as np  # noqa: F401

from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel as ParsedTaylorKernel,
)
from volumential.fmm.taylor_m2l.legendre_basis._bessel_exp import (
    LegendreBesselExpOperators,
    _build_legendre_bessel_exp_ops_cached as _build_legendre_bessel_exp_ops_cached,
    _pack_bessel_t2e_e2t_tables as _pack_bessel_t2e_e2t_tables,
    build_legendre_bessel_exp_operators,
)
from volumential.fmm.taylor_m2l.legendre_basis._collocation_svd import (
    AUTO_LEGENDRE_KB_THRESHOLD as _AUTO_LEGENDRE_KB_THRESHOLD,
    AUTO_LEGENDRE_ORDER_THRESHOLD as _AUTO_LEGENDRE_ORDER_THRESHOLD,
    _build_legendre_svd_ops_cached as _build_legendre_svd_ops_cached,
    _collocation_for_basis as _collocation_for_basis,
    _collocation_nodes_and_pinv as _collocation_nodes_and_pinv,
    _collocation_nodes_and_pinv_general as _collocation_nodes_and_pinv_general,
    _kernel_has_axis_refl_symmetry as _kernel_has_axis_refl_symmetry,
    _resolve_source_basis as _resolve_source_basis,
    build_legendre_m2l_matrices,
    build_legendre_svd_operators,
    eval_legendre_m2p_kernel_mat,
    eval_legendre_p2l_kernel_mat,
    resolve_basis_kind,
    select_adaptive_orders_by_level,
)
from volumential.fmm.taylor_m2l.legendre_basis._ops_1d import (
    LegendreBasisSpec,
    _quantize_pde_terms as _quantize_pde_terms,
    _quantize_shift_vec as _quantize_shift_vec,
    _rotate_pde_terms as _rotate_pde_terms,
    _to_scalar_coeff as _to_scalar_coeff,
    adjoint_pde_terms,
    detect_pde_parity_axes,
    is_self_adjoint_pde,
    legendre_coord_matrix_1d,
    legendre_diff_matrix_1d,
    legendre_diff_power_1d,
    legendre_exp_moments_1d,
    legendre_shift_matrix_1d,
    normalize_pde_terms,
    parse_symbolic_pde,
    pde_order_from_terms,
)
from volumential.fmm.taylor_m2l.legendre_basis._pde_basis import (
    _align_constant_mode_first as _align_constant_mode_first,
    _assemble_general_pde_block_rows as _assemble_general_pde_block_rows,
    _assemble_pde_block_rows as _assemble_pde_block_rows,
    _build_legendre_basis_cached as _build_legendre_basis_cached,
    _build_legendre_basis_general_cached as _build_legendre_basis_general_cached,
    _qr_nullspace_trailing as _qr_nullspace_trailing,
    build_legendre_basis,
    build_legendre_pde_basis,
    eval_legendre_basis,
)
from volumential.fmm.taylor_m2l.legendre_basis._transforms import (
    LegendreLzDecoupling,
    _build_legendre_axis_swaps_cached as _build_legendre_axis_swaps_cached,
    _build_legendre_axis_swaps_general_cached as _build_legendre_axis_swaps_general_cached,  # noqa: E501
    _build_legendre_octant_m2m_cached as _build_legendre_octant_m2m_cached,
    _compute_legendre_m2m_for_signs as _compute_legendre_m2m_for_signs,
    build_legendre_all_orthant_m2m,
    build_legendre_axis_swaps,
    build_legendre_lz_decoupling,
    build_legendre_octant_m2m,
)
from volumential.fmm.taylor_m2l.operators import (
    SVDOperators as SVDOperators,
    TaylorQuadratureRule as TaylorQuadratureRule,
    _rotate_parsed_kernel_for_axis as _rotate_parsed_kernel_for_axis,
)
from volumential.fmm.taylor_m2l.operators._svd import (
    _compress_cone_pair_svd_unblocked as _compress_cone_pair_svd_unblocked,
)


#: Expansion order threshold above which ``basis_kind="auto"`` selects Legendre.
AUTO_LEGENDRE_ORDER_THRESHOLD: int = _AUTO_LEGENDRE_ORDER_THRESHOLD

#: Helmholtz :math:`kb` threshold above which ``basis_kind="auto"`` selects Legendre.
AUTO_LEGENDRE_KB_THRESHOLD: float = _AUTO_LEGENDRE_KB_THRESHOLD


__all__ = [
    "AUTO_LEGENDRE_KB_THRESHOLD",
    "AUTO_LEGENDRE_ORDER_THRESHOLD",
    "LegendreBasisSpec",
    "LegendreBesselExpOperators",
    "LegendreLzDecoupling",
    "adjoint_pde_terms",
    "build_legendre_all_orthant_m2m",
    "build_legendre_axis_swaps",
    "build_legendre_basis",
    "build_legendre_bessel_exp_operators",
    "build_legendre_lz_decoupling",
    "build_legendre_m2l_matrices",
    "build_legendre_octant_m2m",
    "build_legendre_pde_basis",
    "build_legendre_svd_operators",
    "detect_pde_parity_axes",
    "eval_legendre_basis",
    "eval_legendre_m2p_kernel_mat",
    "eval_legendre_p2l_kernel_mat",
    "is_self_adjoint_pde",
    "legendre_coord_matrix_1d",
    "legendre_diff_matrix_1d",
    "legendre_diff_power_1d",
    "legendre_exp_moments_1d",
    "legendre_shift_matrix_1d",
    "normalize_pde_terms",
    "parse_symbolic_pde",
    "pde_order_from_terms",
    "resolve_basis_kind",
    "select_adaptive_orders_by_level",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
