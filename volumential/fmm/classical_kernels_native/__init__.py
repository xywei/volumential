# SPDX-License-Identifier: MIT
"""Compiled Loopty AOT/Native-C classical FMM evaluators on adaptive 2D/3D trees."""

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
)
from volumential.fmm.classical_kernels_native.biharmonic2d import (
    AdaptiveBiharmonic2DFMM,
    biharmonic2d_direct_eval,
    biharmonic2d_goursat_direct_eval,
)
from volumential.fmm.classical_kernels_native.maxwell3d import (
    AdaptiveMaxwell3DFMM,
    em3d_direct_eval,
    maxwell3d_direct_eval,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _classical_cache_dir as _classical_cache_dir,
    _get_classical_aot_lib as _get_classical_aot_lib,
    classical_kernels_c_available,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
    classical_fmm_eval,
)
from volumential.fmm.classical_kernels_native.stokes2d import (
    AdaptiveStokes2DFMM,
    stokes2d_direct_eval,
)
from volumential.fmm.classical_kernels_native.stokes3d import (
    AdaptiveStokes3DFMM,
    stokes3d_direct_eval,
)
from volumential.fmm.classical_kernels_native.types import (
    Biharmonic2DFMMResult,
    ClassicalScalarFMMResult,
    MaxwellFMMResult,
    StokesFMMResult,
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
