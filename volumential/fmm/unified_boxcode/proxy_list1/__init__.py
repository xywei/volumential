# SPDX-License-Identifier: MIT
"""Dimension-independent :math:`B_d` proxy-volume and direct List-1 evaluators."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Literal  # noqa: F401

import numpy as np  # noqa: F401
from loopty import Rows  # noqa: F401

from volumential.fmm.unified_boxcode.kernels._common import (
    _require_pyopencl as _require_pyopencl,
)
from volumential.fmm.unified_boxcode.proxy_list1._direct_apply import (
    apply_direct_list1,
)
from volumential.fmm.unified_boxcode.proxy_list1._geometry import (
    MAX_PROXY_NODAL_POINTS,
    VALID_LIST1_MODES,
    BoxPartition,
    ChunkedPointGrid,
    List1Mode,
    ProxyWindowedList1Plan,
    SubCellGrid,
    build_ball_modes,
    build_box_partition,
    canonical_bd_offset,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.proxy_list1._proxy_apply import (
    _apply_real_smooth_orbits as _apply_real_smooth_orbits,
    _apply_real_smooth_orbits_mrhs as _apply_real_smooth_orbits_mrhs,
    _run_anterp_modes as _run_anterp_modes,
    _run_anterp_real as _run_anterp_real,
    _run_gemm_dense as _run_gemm_dense,
    _run_interp_modes as _run_interp_modes,
    _run_interp_real as _run_interp_real,
    apply_proxy_list1,
    build_cheb_tables_c,
    build_proxy_list1_plan,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind as KernelKind,
    WindowKind as WindowKind,
    WindowSplitSpec as WindowSplitSpec,
)


if TYPE_CHECKING:
    import pyopencl as cl  # noqa: F401


__all__ = [
    "MAX_PROXY_NODAL_POINTS",
    "VALID_LIST1_MODES",
    "BoxPartition",
    "ChunkedPointGrid",
    "List1Mode",
    "ProxyWindowedList1Plan",
    "SubCellGrid",
    "apply_direct_list1",
    "apply_proxy_list1",
    "build_ball_modes",
    "build_box_partition",
    "build_cheb_tables_c",
    "build_proxy_list1_plan",
    "canonical_bd_offset",
    "select_list1_mode",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
