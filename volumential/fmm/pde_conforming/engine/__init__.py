# SPDX-License-Identifier: MIT
"""Unified PDE-conforming leaf-stage acceleration engines for Sumpy and FMMLib.

Deduplicates compatibility validation, canonical GL geometry setup, Chebyshev
source encoding, oblique muted-bubble elimination, compressed List 1 CSR setup,
octant-folded online particular-solution evaluation, and fused L2P decoding in
:class:`BasePDEConformingEngine`, with thin backend specializations:

- :class:`PDEConformingBoxcodeEngine` for
  :class:`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler` (2D/3D Laplace,
  Helmholtz, Yukawa, Biharmonic, Stokeslet, Stresslet, Elasticity, and
  Brinkmanlet with arbitrary target/source axis derivatives).
- :class:`FMMLibPDEConformingEngine` for
  :class:`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler` (2D/3D Laplace
  and Helmholtz potentials and gradients in native FMMLib expansion format).
"""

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

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if (
        _export_obj is not None
        and getattr(_export_obj, "__module__", "").startswith(f"{__name__}.")
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
