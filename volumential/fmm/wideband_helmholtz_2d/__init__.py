# SPDX-License-Identifier: MIT
"""Compiled C99+OpenMP 2D wideband Helmholtz FMM (low- to high-frequency).

Provides a self-contained, pure-host 2D Helmholtz fast multipole method
(:class:`WidebandHelmholtz2DFMM` and :func:`wideband_helmholtz_2d_fmm`)
spanning seamlessly from deep sub-wavelength clusters (:math:`k D \\ll 1`)
to extreme high-frequency regimes (:math:`k D \\ge 10^5`):

1. **Adaptive 2D Quadtree & Exact Four-List Decomposition**:
   Builds a sparse adaptive quadtree and exact Carrier--Greengard--Rokhlin
   interaction lists (List 1 near-field P2P, List 2 same-level M2L, List 3
   finer-to-coarser M2P, and List 4 coarser-to-finer P2L) directly in
   compiled C99 for both uniform and adaptive point clouds
   (``sources == targets`` and ``sources != targets``).
2. **Low-Frequency Regime (:math:`k h \\lesssim k h_{\\mathrm{switch}}`)**:
   Uses :math:`r_{\\mathrm{scale}}`-normalized cylindrical Bessel/Hankel
   multipole and local expansions with Graf's addition theorem for M2M, M2L,
   and L2L, remaining completely immune to low-frequency diagonal breakdown
   and underflow/overflow down to :math:`k h \\to 0^+`.
3. **High-Frequency Regime (:math:`k h \\gtrsim k h_{\\mathrm{switch}}`)**:
   Uses Rokhlin's diagonalized far-field signature representation sampled on
   5-smooth equispaced angular grids :math:`P(k h, \\epsilon)` with compiled
   C99 mixed-radix 2/3/5 Stockham FFT interpolation/anterpolation for M2M
   and L2L, pure :math:`O(P)` pointwise complex multiply-add M2L using shared
   7-orbit :math:`D_4`-symmetric translation tables, and thread-local signature
   accumulation so peak memory stays minimal even at :math:`k D = 10^6`.
4. **Seamless Exact Crossover**:
   Connects low-frequency Bessel/Hankel levels and high-frequency signature
   levels via the exact Fourier identity
   :math:`\\widehat{S}_n = i^{-n} M_n` and
   :math:`\\widehat{L}_n = i^{-n} L_n` (with :math:`r_{\\mathrm{scale}} = 1`),
   automatically selecting the FP64-safe crossover threshold for any requested
   tolerance :math:`\\epsilon` and real or complex damped wavenumber
   :math:`k` (:math:`\\operatorname{Im} k \\ge 0`).
5. **Fast Compiled Near-Field & Reference Direct Evaluator**:
   Includes a portable C99 + OpenMP Hankel evaluator (:math:`H_0^{(1)}` and
   :math:`H_1^{(1)}`) using piecewise Chebyshev/asymptotic approximations for
   real arguments and power series plus Watson's non-oscillatory integral for
   complex arguments in the upper half-plane, supporting charges, dipoles,
   and potential/gradient outputs (``pg = 1, 2``), with a full pure-NumPy
   fallback.
"""

from __future__ import annotations

from volumential.fmm.wideband_helmholtz_2d._math import (
    _CANONICAL_L2_BASE7 as _CANONICAL_L2_BASE7,
    _CANONICAL_L2_MAP as _CANONICAL_L2_MAP,
    _CANONICAL_L2_OFFSETS as _CANONICAL_L2_OFFSETS,
    _L2_OFF_BASE as _L2_OFF_BASE,
    _L2_OFF_FLIP as _L2_OFF_FLIP,
    _L2_OFF_ROTQ as _L2_OFF_ROTQ,
    _build_canonical_list2_offsets as _build_canonical_list2_offsets,
    _build_l2_d4_symmetry_map as _build_l2_d4_symmetry_map,
    _debye_eta as _debye_eta,
    _log_abs_hankel1_ratio as _log_abs_hankel1_ratio,
    _log_abs_hn_ratio_debye as _log_abs_hn_ratio_debye,
    _log_abs_jn_debye as _log_abs_jn_debye,
    _log_truncation_ratio as _log_truncation_ratio,
    _next_smooth_235_even as _next_smooth_235_even,
    _next_smooth_235_mult4 as _next_smooth_235_mult4,
    _rokhlin_mode_tables as _rokhlin_mode_tables,
    _scaled_bessel_seq as _scaled_bessel_seq,
    _scaled_hankel_seq as _scaled_hankel_seq,
    _select_multipole_order as _select_multipole_order,
    _select_rokhlin_params as _select_rokhlin_params,
)
from volumential.fmm.wideband_helmholtz_2d.fmm import (
    WidebandHelmholtz2DFMM,
    direct_helmholtz_2d,
    wideband_helmholtz_2d_fmm,
)
from volumential.fmm.wideband_helmholtz_2d.specs import (
    _MAX_PERSISTENT_WS_BYTES as _MAX_PERSISTENT_WS_BYTES,
    _SIG_CHUNK_BYTES as _SIG_CHUNK_BYTES,
    Helmholtz2DNormalization,
    PointsLayout2D,
    WidebandHelmholtz2DConfig,
    WidebandHelmholtz2DResult,
    _auto_ncrit as _auto_ncrit,
    _build_tree_and_lists_numpy as _build_tree_and_lists_numpy,
    _LevelOps as _LevelOps,
    _load_c_lib as _load_c_lib,
    _make_readonly as _make_readonly,
    _normalize_dipoles_2d as _normalize_dipoles_2d,
    _normalize_points_2d as _normalize_points_2d,
    _rows as _rows,
    wideband_helmholtz_2d_c_available,
)


__all__ = [
    "Helmholtz2DNormalization",
    "PointsLayout2D",
    "WidebandHelmholtz2DConfig",
    "WidebandHelmholtz2DFMM",
    "WidebandHelmholtz2DResult",
    "direct_helmholtz_2d",
    "wideband_helmholtz_2d_c_available",
    "wideband_helmholtz_2d_fmm",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
