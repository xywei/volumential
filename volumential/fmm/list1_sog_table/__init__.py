# SPDX-License-Identifier: MIT
"""Separable Sum-of-Gaussians (SOG) 3D List 1 near-field boxcode tables.

Implements a compact, cache-resident engineering representation of 3D same-level
List 1 volume-potential interactions on Gauss--Legendre tensor-product boxes by
combining published Sum-of-Gaussians kernel approximations (Beylkin & Monzon
2005, 2010; Askham & Cerfon 2017; Greengard & Jiang 2018) with exact 1D
localized Gauss--Legendre box-integral quadrature and a 3-stage separable
tensor sweep.

Mathematical structure
----------------------

For a 3D radial Green's function :math:`G(r)` (Laplace :math:`1/(4\\pi r)`,
Yukawa :math:`e^{-\\kappa r}/(4\\pi r)`, or Helmholtz
:math:`e^{i k r}/(4\\pi r)`) on the List 1 interaction domain
:math:`r \\in (0, 2\\sqrt{3}\\,h]`, we represent :math:`G(r)` as

.. math::

    G(r) \\approx \\sum_{m=1}^{M} w_m\\, e^{-\\alpha_m r^2}
    + \\Delta G_{\\mathrm{tail}}(r),

constructed as follows:

1. **Infinite-line trapezoidal quadrature in log-scale**
   (:math:`t = e^s`, :math:`\\alpha = t^2`): exploits the exact Gaussian
   integral identity

   .. math::

       \\frac{e^{-\\kappa r}}{4\\pi r}
       = \\frac{1}{2\\pi^{3/2}} \\int_{-\\infty}^{\\infty}
         \\exp\\!\\left(-r^2 e^{2s} - \\frac{\\kappa^2}{4} e^{-2s} + s\\right) ds,

   whose Poisson-summation aliasing error decays super-exponentially as
   :math:`O(e^{-\\pi^2 / (2 h_s)})` with zero truncation endpoint error.
2. **Beylkin--Monzon HSVD / Matrix-Pencil compression of smooth tails**:

   - For Laplace and low-screening Yukawa, the infinite small-:math:`\\alpha`
     sum (:math:`\\alpha_k r_{\\max}^2 \\le 1`) is compressed into a handful of
     real Gaussians on :math:`u = r^2 \\in [0, r_{\\max}^2]`.
   - For Helmholtz, the real singular sum for :math:`t \\ge t_0` cancels every
     singular odd power of :math:`r`, leaving an even smooth remainder
     :math:`R(r) = F(r^2)` that HSVD compresses into :math:`\\sim 10\\text{--}20`
     complex Gaussians while keeping all singular terms strictly real.

3. **Exact analytic large-:math:`\\alpha` tail moments**:
   Above :math:`t_{\\max}` chosen so the remaining Gaussians vanish before the
   nearest box face from every Gauss--Legendre node, the 3D box integral of
   :math:`\\Delta G_{\\mathrm{tail}}` equals the full-space Gaussian
   convolution :math:`c_0 f + c_1 \\Delta f + c_2 \\Delta^2 f` to target
   tolerance, where :math:`c_0, c_1, c_2` are exact discrete tail moments and
   :math:`\\Delta` is applied via a single separable 1D second-derivative matrix
   :math:`D_2`.
4. **Separable 1D box integrals, parity folding, and low-rank off-box factors**:
   Each Gaussian factors exactly as
   :math:`e^{-\\alpha_m r^2} = \\prod_{a=1}^{3} e^{-\\alpha_m (x_a - x_a')^2}`.
   Only two 1D :math:`q \\times q` matrices (:math:`\\Delta = 0` and
   :math:`\\Delta = +1`) are needed per term because :math:`\\Delta = -1` is
   the exact index-reversed copy of :math:`\\Delta = +1` and
   :math:`\\Delta = 0` is centrosymmetric (halving storage and FLOPs via
   even/odd parity blocks). Off-box factors :math:`\\Delta = \\pm 1` are
   skipped when negligible (self-only terms) and SVD-factored when
   :math:`2 r < q`.
5. **3-stage separable grid apply**:
   All 27 List 1 interactions for a grid of boxes factor into 3 sequential 1D
   sweeps (Z, Y, X) costing :math:`O(M q^4)` FLOPs per box with
   :math:`O(M q^2)` L1/L2-hot storage, executed by a cached C99 + OpenMP
   kernel with an exact pure-NumPy fallback.
"""


from __future__ import annotations

import contextlib
from collections.abc import Mapping as Mapping
from typing import Any as Any, Literal as Literal

import numpy as np  # noqa: F401

from volumential.fmm.list1_sog_table._expansion import (
    _build_1d_gaussian_matrices as _build_1d_gaussian_matrices,
    _hsvd_exponential_fit as _hsvd_exponential_fit,
    _pack_term_group as _pack_term_group,
    _prepare_loopty_group as _prepare_loopty_group,
    build_sog_kernel_expansion,
    sog_native_c_available,
)
from volumential.fmm.list1_sog_table._table import (
    List1SOGTable,
    build_list1_sog_table,
)
from volumential.fmm.list1_sog_table._types import (
    _MAX_C_Q as _MAX_C_Q,
    ALL_NONSELF_OFFSETS_3D as _ALL_NONSELF_OFFSETS_3D,
    CANONICAL_NONSELF_OFFSETS_3D as _CANONICAL_NONSELF_OFFSETS_3D,
    MAX_HELMHOLTZ_KH as _MAX_HELMHOLTZ_KH,
    ApplyBackend as _ApplyBackend,
    KernelKind as _KernelKind,
    List1SOGConfig,
    SOGFlopReport,
    SOGKernelExpansion,
    SOGMemoryReport,
    _apply_parity_1d_last as _apply_parity_1d_last,
    _centrosymmetric_parity_blocks as _centrosymmetric_parity_blocks,
    _DenseBatch as _DenseBatch,
    _gl_second_derivative_1d as _gl_second_derivative_1d,
    _LooptyGroupCache as _LooptyGroupCache,
    _LowrankBatch as _LowrankBatch,
    _PackedTermGroup as _PackedTermGroup,
    _validate_kernel_and_param as _validate_kernel_and_param,
)


#: Supported constant-coefficient 3D elliptic PDE kernel families.
KernelKind = _KernelKind

#: Execution backend selector for List 1 SOG application.
ApplyBackend = _ApplyBackend

#: Canonical integer box-unit offsets for the 3 non-self 3D List 1 orbits.
CANONICAL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = (
    _CANONICAL_NONSELF_OFFSETS_3D
)

#: All 26 non-self 3D same-level List 1 integer offsets.
ALL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = _ALL_NONSELF_OFFSETS_3D

#: Maximum supported Helmholtz dimensionless wavenumber ``k * h`` for SOG tables.
MAX_HELMHOLTZ_KH: float = _MAX_HELMHOLTZ_KH


__all__ = [
    "ALL_NONSELF_OFFSETS_3D",
    "CANONICAL_NONSELF_OFFSETS_3D",
    "MAX_HELMHOLTZ_KH",
    "ApplyBackend",
    "KernelKind",
    "List1SOGConfig",
    "List1SOGTable",
    "SOGFlopReport",
    "SOGKernelExpansion",
    "SOGMemoryReport",
    "build_list1_sog_table",
    "build_sog_kernel_expansion",
    "sog_native_c_available",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
