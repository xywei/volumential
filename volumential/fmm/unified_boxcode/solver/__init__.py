# SPDX-License-Identifier: MIT
"""Unified 1D/2D/3D Box-Code Engine for Point, Layer, and Volume Potentials."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Literal  # noqa: F401

import numpy as np  # noqa: F401

from volumential._runtime.native_c_backend import CPUBackend  # noqa: F401
from volumential.fmm.unified_boxcode.proxy_list1 import List1Mode  # noqa: F401
from volumential.fmm.unified_boxcode.solver._bridges import (
    _cheb_to_gl_transfer_matrix as _cheb_to_gl_transfer_matrix,
    _NativeCPUFarFieldBridge as _NativeCPUFarFieldBridge,
    _TaylorFarFieldBridge as _TaylorFarFieldBridge,
)
from volumential.fmm.unified_boxcode.solver._solver import (
    BackendChoice,
    FarFieldP2MMode,
    M2LModeChoice,
    UnifiedBoxCodeConfig,
    UnifiedBoxCodeResult,
    UnifiedBoxCodeSolver,
    make_unified_boxcode_solver,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,  # noqa: F401
    WindowKind,  # noqa: F401
)


if TYPE_CHECKING:
    import pyopencl as cl  # noqa: F401


__all__ = [
    "BackendChoice",
    "FarFieldP2MMode",
    "M2LModeChoice",
    "UnifiedBoxCodeConfig",
    "UnifiedBoxCodeResult",
    "UnifiedBoxCodeSolver",
    "make_unified_boxcode_solver",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
