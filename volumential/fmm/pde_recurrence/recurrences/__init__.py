# SPDX-License-Identifier: MIT
"""Exact :math:`L^2(B^d)`-orthonormal recurrence basis evaluators."""

from __future__ import annotations

import contextlib
from typing import Any

from volumential.fmm.pde_recurrence.recurrences import _scalar, _vector
from volumential.fmm.pde_recurrence.recurrences._scalar import (
    SolidHarmonicNormalization as SolidHarmonicNormalization,
)
from volumential.fmm.pde_recurrence.recurrences._vector import (
    ConditioningReport as ConditioningReport,
    GridP2ML2POperators as GridP2ML2POperators,
    StokesBasisEvaluation as StokesBasisEvaluation,
)


__all__ = [
    "ConditioningReport", "GridP2ML2POperators", "SolidHarmonicNormalization",
    "StokesBasisEvaluation", "build_grid_p2m_l2p", "eval_anisotropic_elliptic",
    "eval_helmholtz_2d", "eval_helmholtz_3d", "eval_laplace_2d",
    "eval_laplace_3d", "eval_maxwell_3d", "eval_multi_helmholtz",
    "eval_navier_3d", "eval_pde_recurrence_basis", "eval_polyharmonic",
    "eval_screened_biharmonic", "eval_stokes_2d", "eval_stokes_3d",
    "eval_yukawa_2d", "eval_yukawa_3d", "laplace_3d_recurrence_tables",
    "measure_basis_conditioning", "reduced_cylindrical_bessel_i",
    "reduced_cylindrical_bessel_j", "reduced_spherical_bessel_i",
    "reduced_spherical_bessel_j", "scalar_mode_count",
]

for _m in (_scalar, _vector):
    for _k, _v in vars(_m).items():
        if (not _k.startswith("__") and _k not in globals()
                and (_k in __all__ or _k.startswith("_"))):
            globals()[_k] = _v
for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _m, _k, _v, _n, _o

def __getattr__(name: str) -> Any:
    """Resolve dynamic package attributes for static type checkers."""
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
