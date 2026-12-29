# SPDX-License-Identifier: MIT
"""Local-Ball Singular Quadrature + Unified List-1 + FMM Layer-Potential Engine.

Decomposes 2D curve and 3D surface layer potentials (Laplace, Yukawa,
Helmholtz single/double layer, and 3D Stokeslet single layer) into three
exact non-overlapping parts:

.. math::

    \\mathcal{L}[\\sigma](x)
      = \\mathcal{L}_{\\mathrm{ball}}[\\sigma](x)
      + \\mathcal{L}_{\\mathrm{List\text{-}1,\\,off\text{-}ball}}[\\sigma](x)
      + \\mathcal{L}_{\\mathrm{far}}[\\sigma](x).

Key architectural properties:

1. **Local-ball singular quadrature** (2D graded composite Gauss--Legendre;
   3D Duffy on the self panel + sinh-radial Duffy on nearest edge/corner
   neighbors) is strictly confined to the target's immediate panel neighborhood,
   freeing the FMM tree to refine to its unconstrained optimal depth :math:`L^*`
   without QBX expansion-ball clearance constraints or ``stage-2-quad``
   :math:`4\times\text{--}8\times` source oversampling.
2. **Off-ball List-1** plugs directly into
   :mod:`volumential.fmm.unified_boxcode`, supporting ``"cheb_direct"``
   (zero-gather AVX-512 Chebyshev/Estrin direct P2P with
   :math:`r \\ge r_{\\mathrm{ball}}` masking), ``"proxy_windowed"``
   (compact-support ``pswf0`` windowed-proxy boxcode with :math:`B_d` Orbit-SVD
   GEMMs and real short-range micro-cores), and ``"auto"`` dispatching via
   :func:`~volumential.fmm.unified_boxcode.proxy_list1.select_list1_mode`.
3. **Far field (List-2+)** runs on an occupied-only sparse surface/curve box
   tree through :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`
   with full batched multi-RHS AVX-512 ``solve_batch(..., exclude_list1=True)``
   and exact Chebyshev gradient evaluation (for double-layer and 4-Laplace 3D
   Stokeslet potentials).
4. **Honest QBX-equivalent reference benchmark** measures real compiled
   AVX-512 wall-clock cost of ``stage-2-quad`` (:math:`4\times` upsampling),
   ``P2QBXL + QBXL2P`` at the QBX-constrained shallower tree depth
   :math:`L_{\\mathrm{qbx}}`, and ``TaylorM2L`` far-field FMM on the identical
   geometry and tolerance."""

from __future__ import annotations

import contextlib
from collections.abc import Callable  # noqa: F401 (get_type_hints)
from typing import Any, Literal  # noqa: F401 (get_type_hints)

import numpy as np  # noqa: F401 (get_type_hints on rebound dataclasses)

from volumential.fmm.unified_boxcode.local_ball_layer.far_field import (
    SparseSurfaceFarFieldBridge,
    _build_cheb_val_deriv_tables_c as _build_cheb_val_deriv_tables_c,
    _interp_cheb_grad_c as _interp_cheb_grad_c,
)
from volumential.fmm.unified_boxcode.local_ball_layer.list1 import (
    _apply_direct_2d_laplace_mrhs as _apply_direct_2d_laplace_mrhs,
    _apply_direct_dl_list1 as _apply_direct_dl_list1,
    _apply_direct_stokeslet_list1 as _apply_direct_stokeslet_list1,
    _apply_proxy_dl_list1 as _apply_proxy_dl_list1,
    _apply_proxy_stokeslet_list1 as _apply_proxy_stokeslet_list1,
)
from volumential.fmm.unified_boxcode.local_ball_layer.local_ball import (
    LocalBallPlan2D,
    LocalBallPlan3D,
    _eval_dl_kernel_2d as _eval_dl_kernel_2d,
    _eval_dl_kernel_3d as _eval_dl_kernel_3d,
    _safe_local_mask_radius_2d as _safe_local_mask_radius_2d,
    _safe_local_mask_radius_3d as _safe_local_mask_radius_3d,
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
    _build_curve_mesh_2d as _build_curve_mesh_2d,
    _build_sphere_like_mesh_3d as _build_sphere_like_mesh_3d,
    _rhombic_dodecahedron_faces as _rhombic_dodecahedron_faces,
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
from volumential.fmm.unified_boxcode.local_ball_layer.quadrature import (
    _build_3d_quadrant_topology as _build_3d_quadrant_topology,
    _build_3d_ref_duffy_tables as _build_3d_ref_duffy_tables,
    _build_d4_permutations as _build_d4_permutations,
    _duffy_square_rule as _duffy_square_rule,
    _graded_rule_1d as _graded_rule_1d,
    _lagrange_matrix_1d as _lagrange_matrix_1d,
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
    "VALID_LAYER_KERNELS",
    "VALID_LAYER_LIST1_MODES",
    "CurvePanelMesh2D",
    "LayerKernelKind",
    "LayerList1Mode",
    "LocalBallLayerConfig",
    "LocalBallLayerResult",
    "LocalBallLayerSolver",
    "LocalBallPlan2D",
    "LocalBallPlan3D",
    "PotentialKind",
    "QBXReferenceResult",
    "SparseSurfaceFarFieldBridge",
    "SurfacePanelMesh3D",
    "apply_local_ball_2d",
    "apply_local_ball_3d",
    "build_local_ball_plan_2d",
    "build_local_ball_plan_3d",
    "evaluate_qbx_equivalent_reference",
    "make_bumpy_sphere_mesh_3d",
    "make_circle_mesh_2d",
    "make_sphere_mesh_3d",
    "make_star_curve_mesh_2d",
    "make_torus_mesh_3d",
    "qbx_max_allowed_level",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
