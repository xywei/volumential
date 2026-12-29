# SPDX-License-Identifier: MIT
"""Modal bases, particular-solution operators, muted bubbles, and octant folding.

Provides the pure-NumPy/OpenCL mathematical building blocks shared by the Sumpy
and FMMLib PDE-conforming leaf engines:

- Chebyshev modal truncation (:func:`select_chebyshev_mode_indices`),
- exact :math:`O_h`-symmetric particular solvers and derivative projections for
  2D/3D Laplace, Helmholtz, Yukawa, Biharmonic, Stokeslet, Stresslet,
  Elasticity (Navier--Cauchy), and Brinkmanlet PDEs,
- parity-preserving oblique muted-bubble stripping,
- :math:`2^d`-way positive-octant butterfly metadata and modal/Walsh--Hadamard
  folding,
- column-equilibrated weighted least-squares projectors and CSR parity packing.
"""

from __future__ import annotations

import contextlib
import math as math
from collections.abc import Sequence as Sequence
from dataclasses import dataclass as dataclass
from functools import lru_cache as lru_cache
from itertools import permutations as permutations, product as product
from typing import Any as Any

import numpy as np  # noqa: F401
from numpy.polynomial.chebyshev import chebvander as chebvander
from numpy.polynomial.legendre import leggauss as leggauss

from volumential.fmm.pde_conforming.basis._bd_symmetry import (
    _BD_PERM_TO_IDX as _BD_PERM_TO_IDX,
    _BD_PERMS as _BD_PERMS_IMPL,
    BDEquivariantTargetBasis,
    _permute_parity_bits as _permute_parity_bits,
    bd_grid_node_perm,
    build_bd_equivariant_target_basis,
    build_bd_source_mode_maps,
    decode_bd_code,
    encode_bd_code,
    infer_bd_code_from_node_perm,
)
from volumential.fmm.pde_conforming.basis._chebyshev import (
    _add_deriv_axes as _add_deriv_axes,
    _build_1d_gl_to_cheb as _build_1d_gl_to_cheb,
    _build_1d_gl_to_cheb_cached as _build_1d_gl_to_cheb_cached,
    _cheb_to_monomial_1d as _cheb_to_monomial_1d,
    _detect_symmetric_tensor_octant as _detect_symmetric_tensor_octant,
    _fmmlib_expansion_degrees as _fmmlib_expansion_degrees,
    _homogeneous_monomial_layer as _homogeneous_monomial_layer,
    _homogeneous_monomial_layer_data as _homogeneous_monomial_layer_data,
    _laplacian_parity_blocks as _laplacian_parity_blocks,
    _mode_parity as _mode_parity,
    _octant_host_tables as _octant_host_tables,
    _pts_cache_key as _pts_cache_key,
    select_chebyshev_mode_indices,
)
from volumential.fmm.pde_conforming.basis._octant_parity import (
    _build_octant_butterfly_meta as _build_octant_butterfly_meta,
    _fold_general_to_octant_matrix as _fold_general_to_octant_matrix,
    _fold_modal_to_octant_matrix as _fold_modal_to_octant_matrix,
    _OctantButterflyMeta as _OctantButterflyMeta,
    _pack_parity_matrix as _pack_parity_matrix,
    _ParitySparseMatrixDev as _ParitySparseMatrixDev,
    _residual_fold_tol as _residual_fold_tol,
    _sparsify_projected_matrix as _sparsify_projected_matrix,
    _verify_octant_reconstruction as _verify_octant_reconstruction,
)
from volumential.fmm.pde_conforming.basis._particular import (
    _build_exact_oh_symmetric_particular_solver_cheb,  # noqa: F401
    _build_particular_solver_derivatives as _build_particular_solver_derivatives,
    _build_particular_solver_derivatives_cached,  # noqa: F401
    _degree_priority_pivots as _degree_priority_pivots,
    _strip_muted_bubbles_basis as _strip_muted_bubbles_basis,
    _strip_muted_bubbles_basis_cached as _strip_muted_bubbles_basis_cached,
    _whole_density_particular_operator as _whole_density_particular_operator,
)
from volumential.fmm.pde_conforming.basis._projectors import (
    _MAX_3D_RECURRENCE_HARM_DEG as _MAX_3D_RECURRENCE_HARM_DEG,
    _MAX_3D_SECOND_ORDER_HARM_DEG as _MAX_3D_SECOND_ORDER_HARM_DEG,
    _MAX_P_ACT_NORM as _MAX_P_ACT_NORM,
    _PROJECTOR_RANK_RTOL as _PROJECTOR_RANK_RTOL,
    _RECURRENCE_3D_PDE_KINDS as _RECURRENCE_3D_PDE_KINDS,
    _align_constant_mode_first as _align_constant_mode_first,
    _build_equilibrated_projector as _build_equilibrated_projector,
    _build_equilibrated_projector_with_orthonormal,  # noqa: F401
    _default_harm_deg as _default_harm_deg,
    _eval_3d_recurrence_target_basis as _eval_3d_recurrence_target_basis,
    _eval_conforming_taylor_basis_numpy as _eval_conforming_taylor_basis_numpy,
    _grid_reflection_perms as _grid_reflection_perms,
    _mask_cross_parity as _mask_cross_parity,
    _node_projection_lebesgue as _node_projection_lebesgue,
    _required_harm_deg as _required_harm_deg,
    _restrict_rows_to_parity as _restrict_rows_to_parity,
    _solid_harmonic_axis_parities_3d as _solid_harmonic_axis_parities_3d,
)


#: Lexicographically ordered axis permutations :math:`S_d` for ``dim in (2, 3)``.
_BD_PERMS: dict[int, tuple[tuple[int, ...], ...]] = _BD_PERMS_IMPL


__all__ = [
    "BDEquivariantTargetBasis",
    "bd_grid_node_perm",
    "build_bd_equivariant_target_basis",
    "build_bd_source_mode_maps",
    "decode_bd_code",
    "encode_bd_code",
    "infer_bd_code_from_node_perm",
    "select_chebyshev_mode_indices",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
