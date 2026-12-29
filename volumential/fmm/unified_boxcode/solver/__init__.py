# SPDX-License-Identifier: MIT
"""Unified 1D/2D/3D Box-Code Engine for Point, Layer, and Volume Potentials.

Combines:

1. **Far Field (List 2 / 3 / 4)**:
   :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`
   (``monomial_exp`` / ``svd``, ``backend="loopty-c"`` or ``"opencl"``) acting
   on the leaf Gauss--Legendre proxy grid (zero per-particle P2M/L2P work!).
2. **Near Field (List 1)**: selectable via ``list1_mode``:

   - ``"proxy_windowed"``: leaf-scale compact-support (``pswf0`` / Kaiser--Bessel)
     or Gaussian windowed-RKE split sending :math:`K_{\\mathrm{smooth}}` through
     :math:`B_d`-canonical parity-blocked / Orbit-SVD GEMMs and restricting
     direct P2P strictly to :math:`r < r_{\\mathrm{cut}}` via sub-bucketed
     branchless Horner micro-cores (purely real even for Helmholtz!).
   - ``"direct_p2p"``: direct :math:`3^d`-box Loopty P2P List 1.
   - ``"auto"``: selects ``"proxy_windowed"`` vs ``"direct_p2p"`` automatically
     from calibrated ``(dim, avg_leaf_density, tol, kernel_type)`` crossovers.
"""

from __future__ import annotations

import contextlib
import math as math
import time as time
from dataclasses import dataclass as dataclass
from typing import TYPE_CHECKING, Any as Any, Literal as Literal, cast as cast

import numpy as np  # noqa: F401
from loopty import Rows as Rows
from numpy.polynomial.legendre import leggauss as leggauss

from volumential._runtime.device import to_host as to_host
from volumential._runtime.native_c_backend import (
    CPUBackend as CPUBackend,
    native_c_available as native_c_available,
)
from volumential.fmm.pde_recurrence import (
    eval_yukawa_2d as eval_yukawa_2d,
    l2p_helmholtz_2d as l2p_helmholtz_2d,
    l2p_helmholtz_3d as l2p_helmholtz_3d,
    l2p_laplace_2d as l2p_laplace_2d,
    l2p_laplace_3d as l2p_laplace_3d,
    l2p_yukawa_3d as l2p_yukawa_3d,
    p2m_helmholtz_2d as p2m_helmholtz_2d,
    p2m_helmholtz_3d as p2m_helmholtz_3d,
    p2m_laplace_2d as p2m_laplace_2d,
    p2m_laplace_3d as p2m_laplace_3d,
    p2m_yukawa_3d as p2m_yukawa_3d,
)
from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_tab_c as compile_anterpolate_tab_c,
    compile_dense_gemm_c as compile_dense_gemm_c,
    compile_interpolate_tab_c as compile_interpolate_tab_c,
    launch_opencl_1d as launch_opencl_1d,
    launch_opencl_2d as launch_opencl_2d,
    to_cl as to_cl,
    unified_anterpolate_schedule as unified_anterpolate_schedule,
    unified_dense_gemm_schedule as unified_dense_gemm_schedule,
    unified_interpolate_schedule as unified_interpolate_schedule,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    MAX_PROXY_NODAL_POINTS as MAX_PROXY_NODAL_POINTS,
    VALID_LIST1_MODES as VALID_LIST1_MODES,
    BoxPartition as BoxPartition,
    List1Mode as List1Mode,
    ProxyWindowedList1Plan as ProxyWindowedList1Plan,
    apply_direct_list1 as apply_direct_list1,
    apply_proxy_list1 as apply_proxy_list1,
    build_box_partition as build_box_partition,
    build_cheb_tables_c as build_cheb_tables_c,
    build_proxy_list1_plan as build_proxy_list1_plan,
    select_list1_mode as select_list1_mode,
)
from volumential.fmm.unified_boxcode.solver._config import (
    BackendChoice as _BackendChoice,
    FarFieldP2MMode as _FarFieldP2MMode,
    M2LModeChoice as _M2LModeChoice,
    UnifiedBoxCodeConfig,
    UnifiedBoxCodeResult,
    _cheb_to_gl_transfer_matrix as _cheb_to_gl_transfer_matrix,
    _require_pyopencl as _require_pyopencl,
)
from volumential.fmm.unified_boxcode.solver._native_bridge import (
    _NativeCPUFarFieldBridge as _NativeCPUFarFieldBridge,
)
from volumential.fmm.unified_boxcode.solver._solver import (
    UnifiedBoxCodeSolver,
    make_unified_boxcode_solver,
)
from volumential.fmm.unified_boxcode.solver._taylor_bridge import (
    _TaylorFarFieldBridge as _TaylorFarFieldBridge,
)
from volumential.fmm.unified_boxcode.windows import (
    VALID_KERNEL_KINDS as VALID_KERNEL_KINDS,
    VALID_WINDOW_KINDS as VALID_WINDOW_KINDS,
    KernelKind as KernelKind,
    WindowKind as WindowKind,
    eval_free_space_kernel as eval_free_space_kernel,
    select_window_parameters as select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl  # noqa: F401


#: Supported compute backend selectors for UnifiedBoxCodeSolver.
BackendChoice = _BackendChoice

#: Supported far-field M2L mode selectors for UnifiedBoxCodeSolver.
M2LModeChoice = _M2LModeChoice

#: Supported far-field P2M/L2P strategy selectors for UnifiedBoxCodeSolver.
FarFieldP2MMode = _FarFieldP2MMode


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
