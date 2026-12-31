# SPDX-License-Identifier: MIT
"""Volume FMM driver and wrangler protocol."""

from __future__ import annotations

import contextlib
from typing import Any

from volumential.fmm.driver._drive import (
    _finalize_potentials as _finalize_potentials,
    _invoke_wrangler_stage as _invoke_wrangler_stage,
    _prepare_source_fields as _prepare_source_fields,
    _run_fmm_stages as _run_fmm_stages,
    drive_volume_fmm,
)
from volumential.fmm.driver._factory import (
    _resolve_wrangler_near_field as _resolve_wrangler_near_field,
    make_volume_fmm_wrangler,
)
from volumential.fmm.driver._helpers import (
    _add_array_inplace as _add_array_inplace,
    _add_obj_arrays as _add_obj_arrays,
    _apply_extent_close_lists as _apply_extent_close_lists,
    _as_obj_array as _as_obj_array,
    _axes_allclose as _axes_allclose,
    _build_inverse_user_permutation as _build_inverse_user_permutation,
    _cast_source_field_dtype as _cast_source_field_dtype,
    _CombinedTimingFuture as _CombinedTimingFuture,
    _consume_stage_zero as _consume_stage_zero,
    _contains_nonfinite as _contains_nonfinite,
    _env_flag_enabled as _env_flag_enabled,
    _get_extent_close_lists as _get_extent_close_lists,
    _is_cl_array as _is_cl_array,
    _is_obj_array as _is_obj_array,
    _looks_like_coincident_source_target_setup as _looks_like_coincident_source_target_setup,  # noqa: E501
    _maybe_guard_coincident_source_target_tree as _maybe_guard_coincident_source_target_tree,  # noqa: E501
    _normalize_matrix_source_fields as _normalize_matrix_source_fields,
    _normalize_source_fields as _normalize_source_fields,
    _require_pyopencl as _require_pyopencl,
)
from volumential.fmm.driver._protocols import (
    ExpansionWranglerInterface,
    ExtentAwareWranglerProtocol as ExtentAwareWranglerProtocol,
    TimingRecorder as TimingRecorder,
    TreeIndependentDataForWranglerInterface,
    WranglerProtocol,
    logger as logger,
)


_COINCIDENT_TREE_WARNING_EMITTED = False
type FMMArray = Any
type BoxIndexArray = Any
type StageResult = Any

__all__ = [
    "BoxIndexArray", "ExpansionWranglerInterface", "FMMArray", "StageResult",
    "TreeIndependentDataForWranglerInterface", "WranglerProtocol",
    "drive_volume_fmm", "make_volume_fmm_wrangler",
]

for _n in __all__:
    if (_o := globals().get(_n)) is not None and getattr(
        _o, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
