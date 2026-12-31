# SPDX-License-Identifier: MIT
"""Unified PDE-conforming leaf-stage acceleration engines for Sumpy and FMMLib."""

from __future__ import annotations

from volumential.fmm.pde_conforming._orbit_fold import (
    wants_orbit_fold as wants_orbit_fold,
)
from volumential.fmm.pde_conforming.engine._base import BasePDEConformingEngine
from volumential.fmm.pde_conforming.engine._boxcode import (
    PDEConformingBoxcodeEngine,
)
from volumential.fmm.pde_conforming.engine._fmmlib import (
    FMMLibPDEConformingEngine,
)
from volumential.fmm.pde_conforming.engine._helpers import (
    _MAX_NODE_LEBESGUE as _MAX_NODE_LEBESGUE,
    _PACKAGE_DIR as _PACKAGE_DIR,
    _coerce_real_if_real_dtype as _coerce_real_if_real_dtype,
    _factorize_orbit_low_rank as _factorize_orbit_low_rank,
    _gauss_probe as _gauss_probe,
    _match_starts_to_compact as _match_starts_to_compact,
    _nearfield_payload_for_kernel as _nearfield_payload_for_kernel,
    _PDEConformingFallbackError as _PDEConformingFallbackError,
    _PDEList1Plan as _PDEList1Plan,
    _project_orbit_cases as _project_orbit_cases,
    _resolve_list1_traversal_arrays as _resolve_list1_traversal_arrays,
    _TargetKernelState as _TargetKernelState,
    _unwrap_single as _unwrap_single,
    _zero_svd_result as _zero_svd_result,
    logger as logger,
)


__all__ = [
    "BasePDEConformingEngine",
    "FMMLibPDEConformingEngine",
    "PDEConformingBoxcodeEngine",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        _o.__module__ = __name__
del _n, _o
