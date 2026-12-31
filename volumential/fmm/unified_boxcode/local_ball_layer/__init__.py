# SPDX-License-Identifier: MIT
"""Local-Ball Singular Quadrature + Unified List-1 + FMM Layer-Potential Engine."""

from __future__ import annotations

import contextlib
from collections.abc import Callable  # noqa: F401 (get_type_hints)
from typing import Any, Literal  # noqa: F401 (get_type_hints)

import numpy as np  # noqa: F401 (get_type_hints on rebound dataclasses)

from volumential.fmm.unified_boxcode.local_ball_layer.far_field import (
    SparseSurfaceFarFieldBridge,
)
from volumential.fmm.unified_boxcode.local_ball_layer.local_ball import (
    LocalBallPlan2D,
    LocalBallPlan3D,
    apply_local_ball_2d,
    apply_local_ball_3d,
    build_local_ball_plan_2d,
    build_local_ball_plan_3d,
)
from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    VALID_LAYER_KERNELS,
    VALID_LAYER_LIST1_MODES,
    CurvePanelMesh2D,
    LayerKernelKind,
    LayerList1Mode,
    PotentialKind,
    SurfacePanelMesh3D,
    make_bumpy_sphere_mesh_3d,
    make_circle_mesh_2d,
    make_sphere_mesh_3d,
    make_star_curve_mesh_2d,
    make_torus_mesh_3d,
)
from volumential.fmm.unified_boxcode.local_ball_layer.qbx_reference import (
    QBXReferenceResult,
    evaluate_qbx_equivalent_reference,
    qbx_max_allowed_level,
)
from volumential.fmm.unified_boxcode.local_ball_layer.solver import (
    LocalBallLayerConfig,
    LocalBallLayerResult,
    LocalBallLayerSolver,
)
from volumential.fmm.unified_boxcode.windows import (  # noqa: F401
    KernelKind,
    WindowKind,
)


__all__ = [
    "VALID_LAYER_KERNELS", "VALID_LAYER_LIST1_MODES", "CurvePanelMesh2D",
    "LayerKernelKind", "LayerList1Mode", "LocalBallLayerConfig",
    "LocalBallLayerResult", "LocalBallLayerSolver", "LocalBallPlan2D",
    "LocalBallPlan3D", "PotentialKind", "QBXReferenceResult",
    "SparseSurfaceFarFieldBridge", "SurfacePanelMesh3D", "apply_local_ball_2d",
    "apply_local_ball_3d", "build_local_ball_plan_2d", "build_local_ball_plan_3d",
    "evaluate_qbx_equivalent_reference", "make_bumpy_sphere_mesh_3d",
    "make_circle_mesh_2d", "make_sphere_mesh_3d", "make_star_curve_mesh_2d",
    "make_torus_mesh_3d", "qbx_max_allowed_level",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
