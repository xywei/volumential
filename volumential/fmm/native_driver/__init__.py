# SPDX-License-Identifier: MIT
"""Boxtree-free native volume FMM driver built on ``volumential._runtime``.

Provides :class:`NativeTraversalAdapter`, :class:`NativeFMMPlan`,
:func:`build_native_fmm_plan`, and :func:`drive_native_fmm`: a complete 6-stage
FMM driver that executes upward pass (P2M + M2M), far-field List 2 (M2L),
adaptive cross-level List 3 (M2P) and List 4 (P2L), downward pass (L2L + L2P),
and near-field List 1 directly from ``volumential._runtime.traversal``
(``"implicit_morton"``, ``"dual_tree"``, ``"explicit_csr"``, ``"auto"``) and
``volumential._runtime.out_of_core`` without ever calling
``boxtree.traversal`` or ``boxtree.fmm.drive_fmm``.
"""

from __future__ import annotations

import contextlib
from typing import Any  # noqa: F401 (runtime namespace for get_type_hints)

import numpy as np  # noqa: F401 (runtime namespace for get_type_hints)

import pyopencl as cl  # noqa: F401 (runtime namespace for get_type_hints)
import pyopencl.array as cla  # noqa: F401 (runtime namespace for get_type_hints)

from volumential._runtime.device import (
    SumpyTimingFuture as SumpyTimingFuture,
    to_host as to_host,
)
from volumential._runtime.out_of_core import (  # noqa: F401
    OutOfCoreSubtreeDriver,
    StreamRunStats,
    SubtreeChunkPlan,
    SubtreeStreamConfig,
)
from volumential._runtime.traversal import (  # noqa: F401
    NativeTreeGeometry,
    ResolvedTraversalMode,
    TraversalMemoryReport,
    TraversalMode,
    TraversalPlan,
)
from volumential.fmm.driver import (  # noqa: F401
    ExpansionWranglerInterface,
    FMMArray,
    TimingRecorder,
    WranglerProtocol,
)
from volumential.fmm.native_driver._helpers import (
    VALID_FMM_TRAVERSAL_MODES,
    VALID_NATIVE_TRAVERSAL_MODES,
    FMMTraversalMode,
    NativeTraversalMode,
    _array_nbytes as _array_nbytes,
    _call_stage as _call_stage,
    _canonical_list2_offsets as _canonical_list2_offsets,
    _encode_list2_edge_classes as _encode_list2_edge_classes,
    _extract_structural_box_lists as _extract_structural_box_lists,
    _group_boxes_by_level as _group_boxes_by_level,
    _is_boxtree_style_wrangler as _is_boxtree_style_wrangler,
    _is_sumpy_preprocessed_m2l as _is_sumpy_preprocessed_m2l,
    _m2l_work_layout as _m2l_work_layout,
    _resolve_wrangler_actx as _resolve_wrangler_actx,
    _to_dev_if_queue as _to_dev_if_queue,
    _to_host_np as _to_host_np,
    _tree_to_host as _tree_to_host,
    logger as logger,
    validate_traversal_mode,
)
from volumential.fmm.native_driver._m2l import (
    _execute_native_m2l as _execute_native_m2l,
    _execute_native_m2l_sumpy_preprocessed as _execute_native_m2l_sumpy_preprocessed,
    _invalidate_m2l_tc_caches as _invalidate_m2l_tc_caches,
    _query_list2_for_level as _query_list2_for_level,
)
from volumential.fmm.native_driver._near_lists import (
    _execute_list1_out_of_core_field as _execute_list1_out_of_core_field,
    _execute_native_list1 as _execute_native_list1,
    _execute_native_list3 as _execute_native_list3,
    _execute_native_list4 as _execute_native_list4,
)
from volumential.fmm.native_driver.batch import (
    _apply_batch_rows as _apply_batch_rows,
    _execute_list1_out_of_core_batch as _execute_list1_out_of_core_batch,
    _execute_native_m2l_batch as _execute_native_m2l_batch,
    _normalize_batch_field_2d as _normalize_batch_field_2d,
    _reorder_batch_rows as _reorder_batch_rows,
    _stack_batch_rows as _stack_batch_rows,
    drive_native_fmm_batch,
)
from volumential.fmm.native_driver.driver import drive_native_fmm
from volumential.fmm.native_driver.plan import (
    NativeFMMMemoryReport,
    NativeFMMPlan,
    NativeSepSmallerLevelInfo,
    NativeTranslationClassesInfo,
    NativeTraversalAdapter,
    _build_list3_by_level_host as _build_list3_by_level_host,
    _plan_auto_ooc_stream as _plan_auto_ooc_stream,
    _populate_memory_stats as _populate_memory_stats,
    _register_arraycontext_container as _register_arraycontext_container,
    build_native_fmm_plan,
    build_native_traversal,
)


__all__ = [
    "VALID_FMM_TRAVERSAL_MODES",
    "VALID_NATIVE_TRAVERSAL_MODES",
    "FMMTraversalMode",
    "NativeFMMMemoryReport",
    "NativeFMMPlan",
    "NativeSepSmallerLevelInfo",
    "NativeTranslationClassesInfo",
    "NativeTraversalAdapter",
    "NativeTraversalMode",
    "build_native_fmm_plan",
    "build_native_traversal",
    "drive_native_fmm",
    "drive_native_fmm_batch",
    "validate_traversal_mode",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
