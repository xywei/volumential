# SPDX-License-Identifier: MIT
"""Dimension-independent :math:`B_d` proxy-volume and direct List-1 evaluators.

Implements both List-1 strategies of the Wave-13 unified box-code engine for
:math:`d \\in \\{1, 2, 3\\}` on both ``backend="loopty-c"`` (zero-copy Native-C
AVX-512 OpenMP) and ``backend="opencl"`` (portable PyOpenCL):

1. **Windowed Proxy-Volume List 1** (``list1_mode="proxy_windowed"``):

   - Anterpolates arbitrary unstructured point or layer-potential charges onto
     each leaf's :math:`B_d`-invariant Euclidean-ball Chebyshev modal basis
     (:math:`\\|\\boldsymbol{\\alpha}\\|_2 \\le q - 1`, sorted by :math:`d`-bit
     parity).
   - Evaluates the globally smooth List-1 kernel :math:`K_{\\mathrm{smooth}}`
     using only the :math:`d + 1` canonical :math:`B_d` orbits (exact
     :math:`2^d`-block parity diagonal for the self box, and batched Orbit-SVD
     GEMMs for face/edge/corner orbits).
   - Interpolates smooth potentials back to target points with analytic
     :math:`K_{\\mathrm{smooth}}(0) w_i` diagonal self-subtraction.
   - Adds the localized short-range correction :math:`K_{\\mathrm{short}}(r)`
     strictly inside :math:`r < r_{\\mathrm{cut}}` via a sub-bucketed cell grid
     with exact cell-bbox-to-point distance pruning and branchless Horner P2P
     (purely real even for complex Helmholtz!).

2. **Direct :math:`3^d`-Box P2P List 1** (``list1_mode="direct_p2p"``):

   - Evaluates exact pairwise :math:`K_\\zeta(r)` across all :math:`3^d` List-1
     neighbor boxes via verified :mod:`loopty` ``Ragged`` kernels (with exact
     SciPy Bessel evaluation for 2D Yukawa/Helmholtz direct P2P).
"""

from __future__ import annotations

import contextlib
from typing import (
    TYPE_CHECKING,
    Any,  # noqa: F401 (get_type_hints on rebound exports)
    Literal,  # noqa: F401 (get_type_hints on rebound exports)
)

import numpy as np  # noqa: F401 (get_type_hints on rebound exports)
from loopty import Rows  # noqa: F401 (get_type_hints on rebound exports)

from volumential.fmm.unified_boxcode.proxy_list1._direct_apply import (
    apply_direct_list1,
)
from volumential.fmm.unified_boxcode.proxy_list1._geometry import (
    _POLY3D_DEGS as _POLY3D_DEGS,
    _build_chunked_point_grid as _build_chunked_point_grid,
    _build_subcell_grid as _build_subcell_grid,
    _cheb_nodal_to_modal_1d as _cheb_nodal_to_modal_1d,
    _eval_estrin_np as _eval_estrin_np,
    _fit_2d_bessel_poly as _fit_2d_bessel_poly,
    _fit_3d_helmholtz_poly as _fit_3d_helmholtz_poly,
    _fit_3d_yukawa_poly as _fit_3d_yukawa_poly,
    _fit_centered_mono as _fit_centered_mono,
    _mode_perm_and_signs as _mode_perm_and_signs,
    _project_nodal_to_modes as _project_nodal_to_modes,
    build_ball_modes,
    build_box_partition,
    canonical_bd_offset,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.proxy_list1._plan import (
    _apply_real_smooth_orbits as _apply_real_smooth_orbits,
    _apply_real_smooth_orbits_mrhs as _apply_real_smooth_orbits_mrhs,
    _pack_orbit_real_block as _pack_orbit_real_block,
    _run_gemm_c as _run_gemm_c,
    _run_gemm_opencl as _run_gemm_opencl,
    build_proxy_list1_plan,
)
from volumential.fmm.unified_boxcode.proxy_list1._proxy_apply import (
    _run_anterp_real as _run_anterp_real,
    _run_interp_real as _run_interp_real,
    _run_microcore_real as _run_microcore_real,
    apply_proxy_list1,
    build_cheb_tables_c,
)
from volumential.fmm.unified_boxcode.proxy_list1._types import (
    MAX_PROXY_NODAL_POINTS,
    VALID_LIST1_MODES,
    BoxPartition,
    ChunkedPointGrid,
    List1Mode,
    ProxyWindowedList1Plan,
    SubCellGrid,
    _require_pyopencl as _require_pyopencl,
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
