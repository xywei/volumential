# SPDX-License-Identifier: MIT
"""Factored :math:`O(q^4)` 3D List 1 boxcode tables via muted-mode removal,
PDE-conforming orthonormal bases, and :math:`B_3` orbit sharing.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping as Mapping, Sequence as Sequence
from typing import Any as Any, Literal as Literal

import numpy as np  # noqa: F401

from ._symmetry import (
    _apply_separable_3d as _apply_separable_3d,
    _build_parity_blocked_self_core as _build_parity_blocked_self_core,
    _compress_orbit_svd as _compress_orbit_svd,
    _decode_orbit_b_code as _decode_orbit_b_code,
    _eval_3d_pde_conforming_basis as _eval_3d_pde_conforming_basis,
    _evaluate_windowed_rke_rows as _evaluate_windowed_rke_rows,
    _orbit_row_representatives_3d as _orbit_row_representatives_3d,
    _stabilizer_b_codes_3d as _stabilizer_b_codes_3d,
    _unfold_stabilizer_rows as _unfold_stabilizer_rows,
    _WeylCompressedSelf as _WeylCompressedSelf,
    build_canonical_dense_list1_tables,
    reconstruct_dense_neighbor_via_b3,
)
from ._table import (
    List1FactoredTable,
    build_list1_factored_table,
    factor_near_field_table,
)
from ._types import (
    _CANON_KEY_TO_ORBIT_ID as _CANON_KEY_TO_ORBIT_ID,
    ALL_NONSELF_OFFSETS_3D,
    CANONICAL_CROSS_SIZE_QUARTER_VECS_3D,
    CANONICAL_NONSELF_OFFSETS_3D,
    CANONICAL_ORBIT_NAMES_3D,
    FactoringMode as _FactoringMode,
    KernelKind as _KernelKind,
    List1FactoredConfig,
    MemoryReport,
    _CanonicalOrbitFactor as _CanonicalOrbitFactor,
    _default_harm_deg_3d as _default_harm_deg_3d,
    _parallel_matmul as _parallel_matmul,
    _ParityBlockDiagSelf as _ParityBlockDiagSelf,
    _solid_harmonic_axis_parities_3d as _solid_harmonic_axis_parities_3d,
    _unit_box_gl_grid_3d as _unit_box_gl_grid_3d,
    _validate_kernel_and_param as _validate_kernel_and_param,
)
from volumential.fmm.list1_fold import List1Fold as List1Fold


#: Supported constant-coefficient 3D elliptic PDE kernel families.
KernelKind = _KernelKind

#: Supported List 1 table factoring strategies.
FactoringMode = _FactoringMode


__all__ = [
    "ALL_NONSELF_OFFSETS_3D", "CANONICAL_CROSS_SIZE_QUARTER_VECS_3D",
    "CANONICAL_NONSELF_OFFSETS_3D", "CANONICAL_ORBIT_NAMES_3D",
    "FactoringMode", "KernelKind", "List1FactoredConfig", "List1FactoredTable",
    "MemoryReport", "build_canonical_dense_list1_tables",
    "build_list1_factored_table", "factor_near_field_table",
    "reconstruct_dense_neighbor_via_b3",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
