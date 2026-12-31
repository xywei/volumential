# SPDX-License-Identifier: MIT
"""Factored :math:`O(q^4)` 3D List 1 boxcode tables via muted-mode removal and
PDE-conforming orthonormal bases.

Standard 3D order-:math:`q` List 1 boxcode tables store up to 26 dense
non-self neighbor matrices plus 1 self-interaction matrix of shape
:math:`q^3 \\times q^3` (:math:`O(q^6)` storage and work per neighbor).
For constant-coefficient elliptic PDE kernels (3D Laplace, Yukawa, and
Helmholtz), this module reduces per-neighbor table storage and application
from :math:`O(q^6)` to :math:`O(q^4)` while sharing only **3** canonical
non-self core tables across all 26 neighbors via the 48-element
hyperoctahedral group :math:`B_3`:

1. **Source-side muted-mode removal**:
   Double-vanishing interior bubble sources
   :math:`f_{\\mathrm{mut}} = \\mathcal{L}(\\Phi^2 w)` with
   :math:`\\Phi(\\hat{\\mathbf{x}}) = \\prod_{a=1}^3 (1 - 4\\hat{x}_a^2)`
   generate identically zero potential outside the source box by Green's
   second identity and have exact analytic self-potential :math:`\\Phi^2 w`
   inside the source box. Stripping them in the Chebyshev basis cuts active
   source DOFs from :math:`q^3` to
   :math:`M_{\\mathrm{src}} = q^3 - \\max(0, q - 4)^3 = 12 q^2 - 48 q + 64 = O(q^2)`
   with exact :math:`B_3` equivariance and machine-precision accuracy.

2. **Target-side PDE-conforming orthonormal basis & exact orbit factoring**:
   Two complementary factoring modes are provided:

   - ``"pde_conforming"``: Projects target potentials (after subtracting the
     exact :math:`O_h`-symmetric local polynomial particular solution
     :math:`u_p` of the whole density on the self box) onto a
     :math:`B_3`-equivariant :math:`L^2(w)`-orthonormal homogeneous PDE basis
     :math:`U_{\\mathrm{pde}} \\in \\mathbb{K}^{q^3 \\times M_{\\mathrm{tgt}}}`
     with :math:`M_{\\mathrm{tgt}} \\le (p + 1)^2 = O(q^2)` built from
     :mod:`volumential.fmm.pde_recurrence`. Taking :math:`u_p` of the active
     part alone would leave a homogeneous remainder of degree up to
     :math:`3 q - 3` that :math:`U_{\\mathrm{pde}}` cannot represent; the muted
     modes' share of the self-residual is known analytically, so it is folded
     into the stored particular operator. The self core keeps its
     :math:`M_{\\mathrm{src}}` active columns, and storage and apply cost do
     not change. Only **3** canonical
     :math:`M_{\\mathrm{tgt}} \\times M_{\\mathrm{src}}` (:math:`O(q^4)`) core
     tables (face, edge, vertex) and 1 parity-block-diagonal self-residual
     core are stored; box-level encoding and octant-folded decoding are
     amortized across all 26 neighbors.
   - ``"exact_orbit"``: Keeps exact muted-mode source stripping and compresses
     each of the **3** canonical non-self orbits via truncated SVD at relative
     tolerance ``svd_tol`` (e.g. ``1e-13``), plus exact 48-element :math:`B_3`
     Weyl-chamber compression of the self-interaction matrix. Reconstructs
     every individual dense :math:`q^3 \\times q^3` neighbor and self matrix
     to ``< svd_tol`` (even on non-smooth nodal inputs).

3. **Hyperoctahedral :math:`B_3` symmetry sharing**:
   All 26 non-self List 1 offsets
   :math:`\\Delta \\in \\{-1, 0, 1\\}^3 \\setminus \\{(0, 0, 0)\\}` partition
   into 3 :math:`B_3` orbits (6 face, 12 edge, 8 vertex), and the self box
   is invariant under all 48 elements of :math:`B_3`.
"""


from __future__ import annotations

import contextlib
from collections.abc import Mapping as Mapping, Sequence as Sequence
from typing import Any as Any, Literal as Literal

import numpy as np  # noqa: F401

from volumential.fmm.list1_factored_table._symmetry import (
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
from volumential.fmm.list1_factored_table._table import (
    List1FactoredTable,
    build_list1_factored_table,
    factor_near_field_table,
)
from volumential.fmm.list1_factored_table._types import (
    _CANON_KEY_TO_ORBIT_ID as _CANON_KEY_TO_ORBIT_ID,
    ALL_NONSELF_OFFSETS_3D as _ALL_NONSELF_OFFSETS_3D,
    CANONICAL_CROSS_SIZE_QUARTER_VECS_3D as _CANONICAL_CROSS_SIZE_QUARTER_VECS_3D,
    CANONICAL_NONSELF_OFFSETS_3D as _CANONICAL_NONSELF_OFFSETS_3D,
    CANONICAL_ORBIT_NAMES_3D as _CANONICAL_ORBIT_NAMES_3D,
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

#: Canonical integer box-unit offsets for the 3 non-self 3D List 1 orbits.
CANONICAL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = (
    _CANONICAL_NONSELF_OFFSETS_3D
)

#: Canonical quarter-box offsets for the 6 cross-size 3D 2-to-1 List 1 orbits.
CANONICAL_CROSS_SIZE_QUARTER_VECS_3D: tuple[tuple[int, int, int], ...] = (
    _CANONICAL_CROSS_SIZE_QUARTER_VECS_3D
)

#: Canonical orbit names corresponding to :data:`CANONICAL_NONSELF_OFFSETS_3D`.
CANONICAL_ORBIT_NAMES_3D: tuple[str, ...] = _CANONICAL_ORBIT_NAMES_3D

#: All 26 non-self 3D same-level List 1 integer offsets.
ALL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = _ALL_NONSELF_OFFSETS_3D


__all__ = [
    "ALL_NONSELF_OFFSETS_3D",
    "CANONICAL_CROSS_SIZE_QUARTER_VECS_3D",
    "CANONICAL_NONSELF_OFFSETS_3D",
    "CANONICAL_ORBIT_NAMES_3D",
    "FactoringMode",
    "KernelKind",
    "List1FactoredConfig",
    "List1FactoredTable",
    "MemoryReport",
    "build_canonical_dense_list1_tables",
    "build_list1_factored_table",
    "factor_near_field_table",
    "reconstruct_dense_neighbor_via_b3",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
