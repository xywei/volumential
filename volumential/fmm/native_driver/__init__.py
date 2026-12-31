# SPDX-License-Identifier: MIT
"""Boxtree-free native volume FMM driver built on ``volumential._runtime``."""

from __future__ import annotations

import contextlib
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401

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
    WranglerProtocol,
)
from volumential.fmm.native_driver._helpers import (
    VALID_FMM_TRAVERSAL_MODES,
    VALID_NATIVE_TRAVERSAL_MODES,
    FMMTraversalMode,
    NativeTraversalMode,
    _canonical_list2_offsets as _canonical_list2_offsets,
    _to_dev_if_queue as _to_dev_if_queue,
    logger as logger,
    validate_traversal_mode,
)
from volumential.fmm.native_driver._near_lists import (
    _execute_list1_out_of_core_field as _execute_list1_out_of_core_field,
    _execute_native_list1 as _execute_native_list1,
    _execute_native_list3 as _execute_native_list3,
    _execute_native_list4 as _execute_native_list4,
)
from volumential.fmm.native_driver.batch import drive_native_fmm_batch
from volumential.fmm.native_driver.driver import drive_native_fmm
from volumential.fmm.native_driver.plan import (
    NativeFMMMemoryReport,
    NativeFMMPlan,
    NativeSepSmallerLevelInfo,
    NativeTranslationClassesInfo,
    NativeTraversalAdapter,
    _build_list3_by_level_host as _build_list3_by_level_host,
    _populate_memory_stats as _populate_memory_stats,
    build_native_fmm_plan,
    build_native_traversal,
)


__all__ = [
    "VALID_FMM_TRAVERSAL_MODES", "VALID_NATIVE_TRAVERSAL_MODES",
    "FMMTraversalMode", "NativeFMMMemoryReport", "NativeFMMPlan",
    "NativeSepSmallerLevelInfo", "NativeTranslationClassesInfo",
    "NativeTraversalAdapter", "NativeTraversalMode", "build_native_fmm_plan",
    "build_native_traversal", "drive_native_fmm", "drive_native_fmm_batch",
    "validate_traversal_mode",
]

for _n in __all__:
    if (_o := globals().get(_n)) is not None and getattr(
        _o, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
