# SPDX-License-Identifier: MIT
"""Compiled C99+OpenMP 3D wideband Helmholtz FMM (low- to high-frequency).

Provides a self-contained, pure-host 3D Helmholtz fast multipole method
(:class:`WidebandHelmholtz3DFMM` and :func:`wideband_helmholtz_3d_fmm`)
spanning seamlessly from deep sub-wavelength clusters (:math:`k D \\ll 1`)
to high-frequency multi-wavelength regimes (:math:`k D \\ge 128+`):

1. **Adaptive 3D Octree & Exact Four-List Decomposition**:
   Builds a sparse pointerless adaptive 3D octree and exact
   Carrier--Greengard--Rokhlin interaction lists (List 1 near-field P2P,
   List 2 same-level M2L, List 3 finer-to-coarser M2P, and List 4
   coarser-to-finer P2L) directly in compiled C99 for both uniform and
   adaptive 3D point clouds (``sources == targets`` and
   ``sources != targets``), with leaf-contiguous Structure-of-Arrays (SoA)
   particle buffers.
2. **Low- and Mid-Frequency Regime (:math:`k h < k h_{\\mathrm{cross}}`)**:
   Uses double-factorial scaled spherical harmonics
   :math:`\\widetilde{M}_n^m, \\widetilde{L}_n^m` (completely immune to
   underflow/overflow down to :math:`k h \\to 0^+`), singularity-free
   Cartesian modal derivative operators for dipoles and gradients
   (``pg = 1, 2``), Wigner point-and-shoot coaxial M2M/L2L, and a
   streaming 6-cone propagating-plus-evanescent Sommerfeld plane-wave
   diagonal M2L operator that processes one axis pair (:math:`\\pm z`,
   :math:`\\pm y`, :math:`\\pm x`) at a time to keep peak memory small.
3. **High-Frequency Regime (:math:`k h \\ge k h_{\\mathrm{cross}}`)**:
   Uses Rokhlin's diagonalized 3D spherical far-field signature
   representation sampled on Gauss--Legendre polar (:math:`N_\\theta`)
   :math:`\\times` 5-smooth equispaced azimuthal (:math:`N_\\phi`) grids
   with compiled C99+OpenMP mixed-radix 2/3/4/5 Stockham azimuthal FFTs
   and equatorial-symmetric exact Legendre polar interpolation/anterpolation
   for M2M/L2L, plus zero-table L1-resident Clenshaw :math:`T_L` diagonal
   M2L from a 15-radius spherical Hankel table.
4. **Seamless Exact Low-to-High Crossover & Level-by-Level Streaming**:
   Connects low-frequency scaled spherical harmonics and high-frequency
   spherical signatures via the exact spherical harmonic transform at the
   crossover level, freeing each level's multipoles immediately after
   List-2 M2L, List-3 M2P, and upward M2M so peak RSS remains strictly
   bounded even at :math:`N = 262{,}144`, :math:`k D = 128`.
5. **Fast Compiled Near-Field & Reference Direct Evaluator**:
   Includes a compiled C99+OpenMP direct summation kernel
   (:func:`direct_helmholtz_3d`) supporting real :math:`k > 0` and complex
   damped wavenumbers (:math:`\\operatorname{Im} k \\ge 0`), charges,
   dipoles, and ``pg = 1, 2``, with a complete pure-NumPy/SciPy fallback.
"""

from __future__ import annotations

from volumential.fmm.wideband_helmholtz_3d._ggq_table import (
    _EVANESCENT_GGQ_TABLE as _EVANESCENT_GGQ_TABLE,
    _get_evanescent_ggq as _get_evanescent_ggq,
)
from volumential.fmm.wideband_helmholtz_3d._operators import (
    _CANONICAL_3D_R2 as _CANONICAL_3D_R2,
    _R2_TO_RAD_ID as _R2_TO_RAD_ID,
    _apply_block_wigner_np as _apply_block_wigner_np,
    _build_axis_wigner_tables as _build_axis_wigner_tables,
    _build_coaxial_m2m_l2l as _build_coaxial_m2m_l2l,
    _build_crossover_bridge_mats as _build_crossover_bridge_mats,
    _build_octant_phase_shifts as _build_octant_phase_shifts,
    _build_octant_wigner_tables as _build_octant_wigner_tables,
    _build_pw_level_plans as _build_pw_level_plans,
    _build_rokhlin_grid as _build_rokhlin_grid,
    _build_rokhlin_polar_transfer as _build_rokhlin_polar_transfer,
    _build_rotation_blocks as _build_rotation_blocks,
    _eval_phi_tilde_batch_np as _eval_phi_tilde_batch_np,
    _eval_psi_tilde_batch_np as _eval_psi_tilde_batch_np,
    _eval_q_tilde_rad as _eval_q_tilde_rad,
    _modal_deriv_np as _modal_deriv_np,
    _modal_deriv_transpose_np as _modal_deriv_transpose_np,
    _next_5smooth_even as _next_5smooth_even,
    _select_crossover_kh as _select_crossover_kh,
    _select_default_ncrit as _select_default_ncrit,
    _select_low_order as _select_low_order,
    _select_rokhlin_bandwidth as _select_rokhlin_bandwidth,
)
from volumential.fmm.wideband_helmholtz_3d.fmm import (
    WidebandHelmholtz3DFMM,
    direct_helmholtz_3d,
    wideband_helmholtz_3d_fmm,
)
from volumential.fmm.wideband_helmholtz_3d.specs import (
    _DUMMY_F64 as _DUMMY_F64,
    _DUMMY_I32 as _DUMMY_I32,
    _INV_4PI as _INV_4PI,
    ROKHLIN_TILE_WIDTH as ROKHLIN_TILE_WIDTH,
    Helmholtz3DNormalization,
    PointsLayout3D,
    WidebandHelmholtz3DConfig,
    WidebandHelmholtz3DResult,
    _build_octree_and_lists_numpy as _build_octree_and_lists_numpy,
    _LevelOp3D as _LevelOp3D,
    _load_c_lib as _load_c_lib,
    _normalize_dipoles_3d as _normalize_dipoles_3d,
    _normalize_points_3d as _normalize_points_3d,
    _PWAxisPlan as _PWAxisPlan,
    _RokhlinGrid3D as _RokhlinGrid3D,
    _rows as _rows,
    native_c_wideband_3d_kernel as native_c_wideband_3d_kernel,
    wideband_helmholtz_3d_c_available,
)


__all__ = [
    "Helmholtz3DNormalization",
    "PointsLayout3D",
    "WidebandHelmholtz3DConfig",
    "WidebandHelmholtz3DFMM",
    "WidebandHelmholtz3DResult",
    "direct_helmholtz_3d",
    "wideband_helmholtz_3d_c_available",
    "wideband_helmholtz_3d_fmm",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
