# SPDX-License-Identifier: MIT
"""Compiled Loopty 2D wideband Helmholtz FMM (low- to high-frequency)."""

from __future__ import annotations

from volumential.fmm.wideband_helmholtz_2d._math import (
    _CANONICAL_L2_BASE7 as _CANONICAL_L2_BASE7,
    _CANONICAL_L2_MAP as _CANONICAL_L2_MAP,
    _CANONICAL_L2_OFFSETS as _CANONICAL_L2_OFFSETS,
    _L2_OFF_BASE as _L2_OFF_BASE,
    _L2_OFF_FLIP as _L2_OFF_FLIP,
    _L2_OFF_ROTQ as _L2_OFF_ROTQ,
    _build_canonical_list2_offsets as _build_canonical_list2_offsets,
    _build_l2_d4_symmetry_map as _build_l2_d4_symmetry_map,
    _debye_eta as _debye_eta,
    _log_abs_hankel1_ratio as _log_abs_hankel1_ratio,
    _log_abs_hn_ratio_debye as _log_abs_hn_ratio_debye,
    _log_abs_jn_debye as _log_abs_jn_debye,
    _log_truncation_ratio as _log_truncation_ratio,
    _next_smooth_235_even as _next_smooth_235_even,
    _next_smooth_235_mult4 as _next_smooth_235_mult4,
    _rokhlin_mode_tables as _rokhlin_mode_tables,
    _scaled_bessel_seq as _scaled_bessel_seq,
    _scaled_hankel_seq as _scaled_hankel_seq,
    _select_multipole_order as _select_multipole_order,
    _select_rokhlin_params as _select_rokhlin_params,
)
from volumential.fmm.wideband_helmholtz_2d.fmm import (
    WidebandHelmholtz2DFMM,
    WidebandVolumeFarFieldAdapter,
    direct_helmholtz_2d,
    make_wideband_far_field_evaluator,
    wideband_helmholtz_2d_fmm,
)
from volumential.fmm.wideband_helmholtz_2d.specs import (
    _MAX_PERSISTENT_WS_BYTES as _MAX_PERSISTENT_WS_BYTES,
    _SIG_CHUNK_BYTES as _SIG_CHUNK_BYTES,
    Helmholtz2DNormalization,
    PointsLayout2D,
    WidebandHelmholtz2DConfig,
    WidebandHelmholtz2DResult,
    _auto_ncrit as _auto_ncrit,
    _build_tree_and_lists_numpy as _build_tree_and_lists_numpy,
    _LevelOps as _LevelOps,
    _load_c_lib as _load_c_lib,
    _make_readonly as _make_readonly,
    _normalize_dipoles_2d as _normalize_dipoles_2d,
    _normalize_points_2d as _normalize_points_2d,
    _rows as _rows,
    wideband_helmholtz_2d_c_available,
)


__all__ = [
    "Helmholtz2DNormalization",
    "PointsLayout2D",
    "WidebandHelmholtz2DConfig",
    "WidebandHelmholtz2DFMM",
    "WidebandHelmholtz2DResult",
    "WidebandVolumeFarFieldAdapter",
    "direct_helmholtz_2d",
    "make_wideband_far_field_evaluator",
    "wideband_helmholtz_2d_c_available",
    "wideband_helmholtz_2d_fmm",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
