# SPDX-License-Identifier: MIT
"""Universal / Automatic Target-Specific O(p) Local Expansion Layer for 3D PDEs."""

from __future__ import annotations

import contextlib
from collections.abc import Callable  # noqa: F401
from typing import Any, Literal  # noqa: F401

import numpy as np  # noqa: F401

from volumential.fmm.universal_target_specific._backend import (
    _build_uts_src_tgt_rows as _build_uts_src_tgt_rows,
    _cached_uts_bound_plan as _cached_uts_bound_plan,
    _cached_uts_src_tgt_rows as _cached_uts_src_tgt_rows,
    _gegenbauer_to_legendre_matrix as _gegenbauer_to_legendre_matrix,
    _normalize_batched_inputs as _normalize_batched_inputs,
    _run_uts_poly_kernel as _run_uts_poly_kernel,
    _set_uts_omp_threads as _set_uts_omp_threads,
    universal_ts_c_available,
)
from volumential.fmm.universal_target_specific._evaluators import (
    evaluate_direct,
    evaluate_shared_ball,
    evaluate_target_specific,
)
from volumential.fmm.universal_target_specific._fallback import (
    _numpy_ts_fallback as _numpy_ts_fallback,
)
from volumential.fmm.universal_target_specific._specs import (
    _INV_4PI as _INV_4PI,
    _INV_8PI as _INV_8PI,
    ALL_UNIVERSAL_PDE_KINDS,
    DEFAULT_ADVECTION_DRIFT as DEFAULT_ADVECTION_DRIFT,
    DEFAULT_ANISOTROPIC_EIGENVALUES as DEFAULT_ANISOTROPIC_EIGENVALUES,
    DEFAULT_FRACTIONAL_S,
    DEFAULT_HELMHOLTZ_WAVENUMBER,
    DEFAULT_MODIFIED_BIHARMONIC_KAPPA as DEFAULT_MODIFIED_BIHARMONIC_KAPPA,
    DEFAULT_NAVIER_MU as DEFAULT_NAVIER_MU,
    DEFAULT_NAVIER_NU as DEFAULT_NAVIER_NU,
    DEFAULT_WINDOWED_RKE_SIGMA,
    DEFAULT_YUKAWA_KAPPA,
    LocalExpansionStrategy,
    PDESymmetryKind,
    UniversalPDEKind,
    UniversalPDESpec,
    _default_rotation_3d as _default_rotation_3d,
    make_all_default_pde_specs,
    make_universal_pde_spec,
)
from volumential.fmm.universal_target_specific._strategy import (
    StrategyRecommendation,
    analyze_local_expansion_strategy,
    check_zonal_reducibility,
    eval_nonreducible_cubic_kernel,
    evaluate_ellipsoid_offgrid_close,
    evaluate_nonreducible_cubic_shared_ball,
    sample_triaxial_ellipsoid_surface,
    select_local_expansion_strategy,
)
from volumential.fmm.universal_target_specific._zonal import (
    AutomaticZonalExtractor,
    ScalarZonalTable,
    VectorZonalTable,
    _auto_build_table_for_data as _auto_build_table_for_data,
    _choose_meridian_quadrature as _choose_meridian_quadrature,
    _numpy_auto_zonal_scalar as _numpy_auto_zonal_scalar,
    _numpy_auto_zonal_vector as _numpy_auto_zonal_vector,
)


__all__ = [
    "ALL_UNIVERSAL_PDE_KINDS", "DEFAULT_FRACTIONAL_S",
    "DEFAULT_HELMHOLTZ_WAVENUMBER", "DEFAULT_WINDOWED_RKE_SIGMA",
    "DEFAULT_YUKAWA_KAPPA", "AutomaticZonalExtractor", "LocalExpansionStrategy",
    "PDESymmetryKind", "ScalarZonalTable", "StrategyRecommendation",
    "UniversalPDEKind", "UniversalPDESpec", "VectorZonalTable",
    "analyze_local_expansion_strategy", "check_zonal_reducibility",
    "eval_nonreducible_cubic_kernel", "evaluate_direct",
    "evaluate_ellipsoid_offgrid_close", "evaluate_nonreducible_cubic_shared_ball",
    "evaluate_shared_ball", "evaluate_target_specific", "make_all_default_pde_specs",
    "make_universal_pde_spec", "sample_triaxial_ellipsoid_surface",
    "select_local_expansion_strategy", "universal_ts_c_available",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
