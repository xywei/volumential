# SPDX-License-Identifier: MIT
"""Volume FMM driver and wrangler protocol.

Defines the stage-by-stage contract (:class:`WranglerProtocol` and
:class:`ExpansionWranglerInterface`) implemented by concrete wranglers in
:mod:`volumential.fmm`, together with :func:`drive_volume_fmm` which executes
the two-pass FMM with table-driven List 1 near-field evaluation.
"""

from __future__ import annotations

import contextlib
from typing import Any

import pyopencl as cl
import pyopencl.array

from volumential.fmm.driver._drive import drive_volume_fmm
from volumential.fmm.driver._factory import (
    _resolve_wrangler_near_field as _resolve_wrangler_near_field,
    make_volume_fmm_wrangler,
)
from volumential.fmm.driver._helpers import (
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
    _is_obj_array as _is_obj_array,
    _looks_like_coincident_source_target_setup as _looks_like_coincident_source_target_setup,  # noqa: E501
    _maybe_guard_coincident_source_target_tree as _maybe_guard_coincident_source_target_tree,  # noqa: E501
    _normalize_matrix_source_fields as _normalize_matrix_source_fields,
    _normalize_source_fields as _normalize_source_fields,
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

#: Whatever array flavour a stage hands to the next one: a
#: :class:`pyopencl.array.Array`, a :class:`numpy.ndarray`, or an object array
#: holding one of those per output kernel.
type FMMArray = Any

#: A per-box or per-box-pair index array, in tree order.
type BoxIndexArray = Any

#: What one FMM stage hands back: the stage's array paired with a timing future
#: for the driver's profiling hooks, or ``None`` when the backend does not time
#: the stage.
type StageResult = Any

__all__ = [
    "BoxIndexArray",
    "ExpansionWranglerInterface",
    "FMMArray",
    "StageResult",
    "TreeIndependentDataForWranglerInterface",
    "WranglerProtocol",
    "drive_volume_fmm",
    "make_volume_fmm_wrangler",
]

for _export_name, _export_obj in list(globals().items()):
    if _export_name.startswith("__"):
        continue
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
_cl_mod = cl
del _cl_mod
