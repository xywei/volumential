# SPDX-License-Identifier: MIT
"""Compiled C99/OpenMP classical kernel & derivative matrix on adaptive 2D/3D trees.

Extends :mod:`volumential.fmm.adaptive_native_fmm` with full second-derivative
(Hessian, ``pg = 3``) evaluation across 2D & 3D Laplace, Yukawa, and low/mid-k
Helmholtz (real and complex wavenumbers with :math:`\\operatorname{Im} k \\ge 0`)
and adds compiled C99+OpenMP composite FMM evaluators for classical vector and
higher-order PDEs sharing a single adaptive quadtree/octree and fused List-1 P2P:

- :class:`AdaptiveClassicalFMM`: 2D & 3D Laplace, Yukawa, and low/mid-:math:`k`
  Helmholtz with ``pg in {1, 2, 3}`` (potential, gradient, symmetric Hessian:
  3 components ``(u_xx, u_xy, u_yy)`` in 2D and 6 components
  ``(u_xx, u_xy, u_xz, u_yy, u_yz, u_zz)`` in 3D), charges, dipoles, charges +
  dipoles, ``nd >= 1``, and ``sources == targets`` or ``sources != targets``.
- :class:`AdaptiveStokes3DFMM`: 3D Stokeslet + Stresslet to velocity, pressure,
  and velocity gradient via the exact 4-scalar 3D Laplace harmonic decomposition
  plus fused C99+OpenMP List-1 P2P.
- :class:`AdaptiveMaxwell3DFMM`: 3D time-harmonic Maxwell equations at real or
  complex wavenumber :math:`k` (:math:`\\operatorname{Im} k \\ge 0`, including
  the static :math:`k = 0` limit) supporting both physical electromagnetic fields
  :math:`(\\mathbf{E}, \\mathbf{H})` from electric/magnetic currents and charges
  and the ``emfmm3d`` interface :math:`(\\mathbf{E}, \\nabla\\times\\mathbf{E},
  \\nabla\\cdot\\mathbf{E})` via compiled 3D Helmholtz/Laplace far-field calls
  plus fused C99+OpenMP List-1 P2P.
- :class:`AdaptiveStokes2DFMM`: 2D Stokeslet + Stresslet to velocity, pressure,
  and velocity gradient via the exact 3-scalar 2D Laplace decomposition plus
  fused C99+OpenMP List-1 P2P.
- :class:`AdaptiveBiharmonic2DFMM`: 2D scalar biharmonic
  (:math:`r^2 \\log r` + dipoles to potential, gradient, and Hessian) and complex
  Goursat biharmonic (``bhfmm2d`` parity plus Hessian) via exact 2D Laplace /
  Cauchy decompositions plus fused C99+OpenMP List-1 P2P.

All evaluators default to compiled C99+OpenMP (cached privately under ``0o700``)
and automatically fall back to pure-NumPy/SciPy when no C99 compiler is present.
"""

from __future__ import annotations

import contextlib
from typing import Any, Literal  # noqa: F401 (get_type_hints on rebound exports)

import numpy as np  # noqa: F401 (get_type_hints on rebound exports)

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveBackendMode as AdaptiveBackendMode,
    AdaptiveFMMTiming as AdaptiveFMMTiming,
    AdaptiveKernelKind as AdaptiveKernelKind,
    AdaptiveTree as AdaptiveTree,
    AdaptiveTreeConfig as AdaptiveTreeConfig,
    KernelNormalization as KernelNormalization,
    PointsLayout as PointsLayout,
    _Level3DConePlan as _Level3DConePlan,
)
from volumential.fmm.classical_kernels_native._helm3d_ops import (
    _build_helm3d_radial_rule as _build_helm3d_radial_rule,
    _build_m2l_3d_helm_ops_cached as _build_m2l_3d_helm_ops_cached,
    _build_octant_m2m_helm3d_cached as _build_octant_m2m_helm3d_cached,
    _M2L3DHelmOperators as _M2L3DHelmOperators,
    _pick_azimuthal_rings_helm3d as _pick_azimuthal_rings_helm3d,
)
from volumential.fmm.classical_kernels_native._lap2d_loopty import (
    _eval_cauchy2d_far_loopty as _eval_cauchy2d_far_loopty,
    _eval_lap2d_far_loopty as _eval_lap2d_far_loopty,
    _get_lap2d_far_workspace as _get_lap2d_far_workspace,
    _get_lap2d_tree_plan as _get_lap2d_tree_plan,
    _group_m2m_parent_slots as _group_m2m_parent_slots,
    _Lap2DTreePlan as _Lap2DTreePlan,
)
from volumential.fmm.classical_kernels_native._numpy_eval_2d import (
    _apply_csr_np as _apply_csr_np,
    _apply_csr_t_np as _apply_csr_t_np,
    _eval_bessel2d_far_np as _eval_bessel2d_far_np,
    _eval_cauchy2d_far_np as _eval_cauchy2d_far_np,
    _eval_lap2d_far_np as _eval_lap2d_far_np,
)
from volumential.fmm.classical_kernels_native._numpy_eval_3d import (
    _eval_fmm3d_far_np as _eval_fmm3d_far_np,
)
from volumential.fmm.classical_kernels_native.biharmonic2d import (
    AdaptiveBiharmonic2DFMM,
    _direct_bh2d_goursat_numpy as _direct_bh2d_goursat_numpy,
    _direct_bh2d_scalar_numpy as _direct_bh2d_scalar_numpy,
    biharmonic2d_direct_eval,
    biharmonic2d_goursat_direct_eval,
)
from volumential.fmm.classical_kernels_native.maxwell3d import (
    AdaptiveMaxwell3DFMM,
    _direct_maxwell3d_numpy as _direct_maxwell3d_numpy,
    em3d_direct_eval,
    maxwell3d_direct_eval,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _CLASSICAL_AOT_HOLDER as _CLASSICAL_AOT_HOLDER,
    _CLASSICAL_AOT_LOCK as _CLASSICAL_AOT_LOCK,
    _EMPTY_F64 as _EMPTY_F64,
    _EMPTY_I32 as _EMPTY_I32,
    _EMPTY_U8 as _EMPTY_U8,
    _P2P_W as _P2P_W,
    _binom_table_2d as _binom_table_2d,
    _classical_cache_dir as _classical_cache_dir,
    _f64 as _f64,
    _get_classical_aot_lib as _get_classical_aot_lib,
    _get_classical_native_kernel as _get_classical_native_kernel,
    _get_list1_tile_plan as _get_list1_tile_plan,
    _get_stream2d_list1_plan as _get_stream2d_list1_plan,
    _helm3d_wh_tables as _helm3d_wh_tables,
    _i32 as _i32,
    _List1TilePlan as _List1TilePlan,
    _pack_src_tiles as _pack_src_tiles,
    _pack_src_tiles_into as _pack_src_tiles_into,
    _pad_targets_w4 as _pad_targets_w4,
    _run_adaptive_fmm3d_l2l_compat as _run_adaptive_fmm3d_l2l_compat,
    _run_adaptive_fmm3d_m2l_compat as _run_adaptive_fmm3d_m2l_compat,
    _run_adaptive_fmm3d_m2m_compat as _run_adaptive_fmm3d_m2m_compat,
    _run_adaptive_fmm3d_p2m_compat as _run_adaptive_fmm3d_p2m_compat,
    _run_list1_2d_lap_loopty as _run_list1_2d_lap_loopty,
    _run_list1_3d_helm_loopty as _run_list1_3d_helm_loopty,
    _run_list1_3d_real_loopty as _run_list1_3d_real_loopty,
    _Stream2DList1Plan as _Stream2DList1Plan,
    _u8 as _u8,
    classical_kernels_c_available,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
    classical_fmm_eval,
)
from volumential.fmm.classical_kernels_native.stokes2d import (
    AdaptiveStokes2DFMM,
    _direct_stokes2d_numpy as _direct_stokes2d_numpy,
    stokes2d_direct_eval,
)
from volumential.fmm.classical_kernels_native.stokes3d import (
    AdaptiveStokes3DFMM,
    _direct_stokes3d_numpy as _direct_stokes3d_numpy,
    stokes3d_direct_eval,
)
from volumential.fmm.classical_kernels_native.types import (
    _INV_2PI as _INV_2PI,
    _INV_4PI as _INV_4PI,
    _INV_8PI as _INV_8PI,
    Biharmonic2DFMMResult,
    ClassicalScalarFMMResult,
    MaxwellFMMResult,
    StokesFMMResult,
    _check_nd_consistency as _check_nd_consistency,
    _kernel_scale_classical as _kernel_scale_classical,
    _norm_scalar_field as _norm_scalar_field,
    _norm_vec_field as _norm_vec_field,
    _select_order_classical as _select_order_classical,
)


__all__ = [
    "AdaptiveBiharmonic2DFMM",
    "AdaptiveClassicalFMM",
    "AdaptiveMaxwell3DFMM",
    "AdaptiveStokes2DFMM",
    "AdaptiveStokes3DFMM",
    "Biharmonic2DFMMResult",
    "ClassicalScalarFMMResult",
    "MaxwellFMMResult",
    "StokesFMMResult",
    "biharmonic2d_direct_eval",
    "biharmonic2d_goursat_direct_eval",
    "classical_direct_eval",
    "classical_fmm_eval",
    "classical_kernels_c_available",
    "em3d_direct_eval",
    "maxwell3d_direct_eval",
    "stokes2d_direct_eval",
    "stokes3d_direct_eval",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
