# SPDX-License-Identifier: MIT
"""Checked Loopty kernels & StageBundle for universal O(p) local layers.

1. Four precision-generic (``float32`` / ``float64``), multi-target
   (``c``/``opencl``/``wasm``) polyhedral Loopty ``@kernel``s in :mod:`._poly`.
2. Twelve verified ``@kernel(non_polyhedral=True)`` target-specific and
   shared-ball kernels in :mod:`._ts_nonpoly`, :mod:`._sb_nonpoly`, and
   :mod:`._helpers`, compiled together in one disk-cached
   :class:`~loopty.StageBundle` via :mod:`._bundle`.
"""

from __future__ import annotations

from volumential.fmm._universal_ts_kernels._bundle import (
    _uts_ext_func_specs as _uts_ext_func_specs,
    load_universal_ts_aot_helpers,
    universal_ts_aot_helpers_available,
)
from volumential.fmm._universal_ts_kernels._poly import (
    _UNIVERSAL_TS_KERNELS as _UNIVERSAL_TS_KERNELS,
    _apply_uts_c_schedule as _apply_uts_c_schedule,
    _specialize_uts_kernel as _specialize_uts_kernel,
    cached_l_tables,
    make_uts_rows,
    native_c_universal_ts_kernel,
    ts_biharmonic_3d_kernel,
    ts_elasticity_3d_kernel,
    ts_fractional_laplacian_3d_kernel,
    ts_laplace_3d_kernel,
    universal_ts_schedule,
)


__all__ = [
    "cached_l_tables",
    "load_universal_ts_aot_helpers",
    "make_uts_rows",
    "native_c_universal_ts_kernel",
    "ts_biharmonic_3d_kernel",
    "ts_elasticity_3d_kernel",
    "ts_fractional_laplacian_3d_kernel",
    "ts_laplace_3d_kernel",
    "universal_ts_aot_helpers_available",
    "universal_ts_schedule",
]
