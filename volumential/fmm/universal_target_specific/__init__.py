# SPDX-License-Identifier: MIT
"""Universal O(p) target-specific local expansion layer across 11 3D PDEs."""

from __future__ import annotations

import contextlib

from volumential.fmm.universal_target_specific._backend import (
    _cached_uts_bound_plan as _cached_uts_bound_plan,
    universal_ts_c_available,
)
from volumential.fmm.universal_target_specific._evaluators import (
    evaluate_direct,
    evaluate_shared_ball,
    evaluate_target_specific,
)
from volumential.fmm.universal_target_specific._specs import (
    ALL_UNIVERSAL_PDE_KINDS,
    DEFAULT_ADVECTION_DRIFT,
    DEFAULT_ANISOTROPIC_EIGENVALUES,
    DEFAULT_FRACTIONAL_S,
    DEFAULT_HELMHOLTZ_WAVENUMBER,
    DEFAULT_MODIFIED_BIHARMONIC_KAPPA,
    DEFAULT_NAVIER_MU,
    DEFAULT_NAVIER_NU,
    DEFAULT_WINDOWED_RKE_SIGMA,
    DEFAULT_YUKAWA_KAPPA,
    LocalExpansionStrategy,
    PDESymmetryKind,
    UniversalPDEKind,
    UniversalPDESpec,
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
)


__all__ = [
    "ALL_UNIVERSAL_PDE_KINDS", "DEFAULT_ADVECTION_DRIFT",
    "DEFAULT_ANISOTROPIC_EIGENVALUES", "DEFAULT_FRACTIONAL_S",
    "DEFAULT_HELMHOLTZ_WAVENUMBER", "DEFAULT_MODIFIED_BIHARMONIC_KAPPA",
    "DEFAULT_NAVIER_MU", "DEFAULT_NAVIER_NU", "DEFAULT_WINDOWED_RKE_SIGMA",
    "DEFAULT_YUKAWA_KAPPA", "AutomaticZonalExtractor", "LocalExpansionStrategy",
    "PDESymmetryKind", "ScalarZonalTable", "StrategyRecommendation",
    "UniversalPDEKind", "UniversalPDESpec", "VectorZonalTable",
    "analyze_local_expansion_strategy", "check_zonal_reducibility",
    "eval_nonreducible_cubic_kernel", "evaluate_direct",
    "evaluate_ellipsoid_offgrid_close", "evaluate_nonreducible_cubic_shared_ball",
    "evaluate_shared_ball", "evaluate_target_specific",
    "make_all_default_pde_specs", "make_universal_pde_spec",
    "sample_triaxial_ellipsoid_surface", "select_local_expansion_strategy",
    "universal_ts_c_available",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
