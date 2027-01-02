# SPDX-License-Identifier: MIT
"""Compatibility facade for local cut-leaf fitting (monkeypatch-safe)."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import local_fit as _lf
from volumential.fmm._cutcell_core.basis import (
    _CANDIDATE_SCHEDULE,
    _DEG_NB,
    _eval_interpolated_basis_on_leaf,
    _eval_test_family,
    _qr_factor_design,
    _sym_largest_eig,
    eval_legendre_product_basis,
)
from volumential.fmm._cutcell_core.cut_sampling import (
    CutPieceGeometry,
    _candidate_box_bounds,
    _certify_simple_connectivity,
    _vectorized_line_intervals,
    compute_cut_piece,
    filter_connected_samples,
)
from volumential.fmm._cutcell_core.local_fit import (
    CutCellFitRecord,
    select_ordinary_leaf_degree,
)


def _fit_single_cut_leaf(*args: Any, **kwargs: Any) -> CutCellFitRecord | None:
    return _lf._fit_single_cut_leaf(
        *args, _sched=_CANDIDATE_SCHEDULE, _qr_fn=_qr_factor_design,
        _eval_basis_fn=eval_legendre_product_basis,
        _eval_interp_fn=_eval_interpolated_basis_on_leaf,
        _eval_fam_fn=_eval_test_family, **kwargs,
    )


def __getattr__(name: str) -> Any:
    return getattr(_lf, name)


__all__ = [
    "_CANDIDATE_SCHEDULE", "_DEG_NB", "CutCellFitRecord", "CutPieceGeometry",
    "_candidate_box_bounds", "_certify_simple_connectivity",
    "_eval_interpolated_basis_on_leaf", "_eval_test_family",
    "_fit_single_cut_leaf", "_qr_factor_design", "_sym_largest_eig",
    "_vectorized_line_intervals", "compute_cut_piece",
    "eval_legendre_product_basis", "filter_connected_samples",
    "select_ordinary_leaf_degree",
]
