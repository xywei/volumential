# SPDX-License-Identifier: MIT
"""Compiled Loopty 3D wideband Helmholtz FMM (low- to high-frequency)."""

from __future__ import annotations

from volumential.fmm.wideband_helmholtz_3d._ggq_table import (
    _EVANESCENT_GGQ_TABLE as _EVANESCENT_GGQ_TABLE,
    _get_evanescent_ggq as _get_evanescent_ggq,
)
from volumential.fmm.wideband_helmholtz_3d._operators import (
    _CANONICAL_3D_R2 as _CANONICAL_3D_R2,
    _R2_TO_RAD_ID as _R2_TO_RAD_ID,
    _build_axis_wigner_tables as _build_axis_wigner_tables,
    _build_coaxial_m2m_l2l as _build_coaxial_m2m_l2l,
    _build_crossover_bridge_mats as _build_crossover_bridge_mats,
    _build_octant_phase_shifts as _build_octant_phase_shifts,
    _build_octant_wigner_tables as _build_octant_wigner_tables,
    _build_pw_level_plans as _build_pw_level_plans,
    _build_rokhlin_grid as _build_rokhlin_grid,
    _build_rokhlin_polar_transfer as _build_rokhlin_polar_transfer,
    _build_rotation_blocks as _build_rotation_blocks,
    _eval_q_tilde_rad as _eval_q_tilde_rad,
    _next_5smooth_even as _next_5smooth_even,
    _select_crossover_kh as _select_crossover_kh,
    _select_default_ncrit as _select_default_ncrit,
    _select_low_order as _select_low_order,
    _select_rokhlin_bandwidth as _select_rokhlin_bandwidth,
)
from volumential.fmm.wideband_helmholtz_3d.fmm import (
    WidebandHelmholtz3DFMM,
    WidebandVolumeFarFieldAdapter,
    direct_helmholtz_3d,
    make_wideband_far_field_evaluator,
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
    "WidebandVolumeFarFieldAdapter",
    "direct_helmholtz_3d",
    "make_wideband_far_field_evaluator",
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
