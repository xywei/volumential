# SPDX-License-Identifier: MIT
"""Universal / Automatic Target-Specific O(p) Local Expansion Layer for 3D PDEs.

Provides a unified, compiled C99+OpenMP (with pure-NumPy fallback)
target-specific :math:`O(p)` local expansion layer across Volumential's
entire 3D orthonormal-sphere PDE family, together with an automatic
formula-free 1D meridian zonal extractor (:class:`AutomaticZonalExtractor`),
exact apples-to-apples compiled :math:`O(p^2)` orthonormal sphere local
expansion baselines, an explicit complexity regime selector
(:func:`select_local_expansion_strategy`), and an honest non-reducible
anisotropic control case (:func:`eval_nonreducible_cubic_kernel`).

For any :math:`O(3)`-invariant scalar kernel
:math:`G(\\|\\mathbf{u} - \\mathbf{v}\\|)` (or any PDE reducible to one by an
exact affine whitening map or exponential gauge transform), the spherical
harmonic addition theorem yields the exact algebraic identity

.. math::

    \\sum_{\\ell=0}^{p} g_{\\ell}(r, R)
    \\left[
        \\frac{4\\pi}{2\\ell + 1}
        \\sum_{m=-\\ell}^{\\ell} Y_{\\ell m}(\\hat{\\mathbf{u}})
        \\, Y_{\\ell m}(\\hat{\\mathbf{v}})
    \\right]
    \\equiv
    \\sum_{\\ell=0}^{p} g_{\\ell}(r, R)\\, P_{\\ell}(\\hat{\\mathbf{u}} \\cdot
    \\hat{\\mathbf{v}}),

collapsing the :math:`O(p^2)` local expansion to :math:`O(p)` per
source--target pair with zero extra approximation error.

Supported PDE families
----------------------
1. **3D Laplace** (:math:`\\Delta u = 0`): pole-free scaled Legendre
   :math:`S_\\ell = (r/R)^\\ell P_\\ell(t)`.
2. **3D Yukawa** (:math:`(-\\Delta + \\kappa^2) u = 0`): unconditionally
   stable continued-fraction spherical Bessel ratio
   :math:`(2\\ell+1) i_\\ell(\\kappa r) \\tilde{k}_\\ell(\\kappa R) P_\\ell(t)`.
3. **3D Helmholtz** (:math:`(\\Delta + k^2) u = 0`): Miller-downward
   :math:`j_\\ell` and upward :math:`y_\\ell` giving full-FP64
   :math:`(2\\ell+1) j_\\ell(k r) h_\\ell^{(1)}(k R) P_\\ell(t)`.
4. **3D Biharmonic** (:math:`\\Delta^2 u = 0`): exact 2-mode Almansi/Legendre
   recurrence.
5. **3D Modified Biharmonic / Brinkman**
   (:math:`\\Delta(\\Delta - \\kappa^2) u = 0`): exact Laplace minus Yukawa.
6. **Rotated 3D Anisotropic Diffusion**
   (:math:`-\\nabla \\cdot (A \\nabla u) = 0`): exact whitening
   :math:`\\tilde{\\mathbf{x}} = A^{-1/2} \\mathbf{x}` to :math:`O(p)` Laplace.
7. **3D Advection--Diffusion**
   (:math:`-\\Delta u + 2\\mathbf{b} \\cdot \\nabla u = 0`): exact gauge
   factor :math:`e^{\\mathbf{b} \\cdot (\\mathbf{x} - \\mathbf{y})}` to
   :math:`O(p)` Yukawa with :math:`\\kappa = \\|\\mathbf{b}\\|`.
8. **3D Stokes (Stokeslet) & 3D Navier Linear Elasticity (Kelvinlet)**:
   exact symmetric, divergence-free/Navier-nullspace :math:`3 \\times 3`
   zonal tensor recurrence from :math:`S_\\ell, D_\\ell, E_\\ell` using 4
   scalar accumulators.
9. **Black-Box Radial Kernels**:
   **Fractional Laplacian** (:math:`G_s(r) = c_s r^{2s - 3}`, exact
   :math:`O(p)` Gegenbauer recurrence :math:`C_\\ell^{(3/2-s)}(t)`) and
   **Windowed RKE / DMK Smooth Kernel**
   (:math:`\\operatorname{erf}(r/\\sigma)/(4\\pi r)`,
   extracted formula-free via :class:`AutomaticZonalExtractor` with zero
   runtime quadrature).
"""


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
    "ALL_UNIVERSAL_PDE_KINDS",
    "DEFAULT_FRACTIONAL_S",
    "DEFAULT_HELMHOLTZ_WAVENUMBER",
    "DEFAULT_WINDOWED_RKE_SIGMA",
    "DEFAULT_YUKAWA_KAPPA",
    "AutomaticZonalExtractor",
    "LocalExpansionStrategy",
    "PDESymmetryKind",
    "ScalarZonalTable",
    "StrategyRecommendation",
    "UniversalPDEKind",
    "UniversalPDESpec",
    "VectorZonalTable",
    "analyze_local_expansion_strategy",
    "check_zonal_reducibility",
    "eval_nonreducible_cubic_kernel",
    "evaluate_direct",
    "evaluate_ellipsoid_offgrid_close",
    "evaluate_nonreducible_cubic_shared_ball",
    "evaluate_shared_ball",
    "evaluate_target_specific",
    "make_all_default_pde_specs",
    "make_universal_pde_spec",
    "sample_triaxial_ellipsoid_surface",
    "select_local_expansion_strategy",
    "universal_ts_c_available",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
