# SPDX-License-Identifier: MIT
"""Verified sparse block packing, equilibration, and conditioning audits."""

from __future__ import annotations

from dataclasses import make_dataclass
from typing import Any, Literal

import loopty
import numpy as np


_PackMode = Literal["structural", "relative", "row_relative", "frobenius"]

class FallbackConditioningReport(make_dataclass("_CondBase", [
    ("name", str), ("ok", bool), ("warnings", tuple[str, ...]),
    ("errors", tuple[str, ...]), ("dynamic_range", float),
    ("min_col_norm", float), ("max_col_norm", float),
    ("dead_columns", tuple[int, ...]), ("dead_rows", tuple[int, ...]),
    ("cond_2", Any, None), ("max_col_rel_err", float, 0.0),
    ("frobenius_rel_err", float, 0.0),
], frozen=True)):
    """Compatibility conditioning report type retained for legacy callers."""

def pack_sparse_block_verified(
    mat: np.ndarray, *, tol: float = 1e-14, mode: _PackMode = "relative",
    allow_dropped_columns: bool = False, allow_dropped_rows: bool = True,
    name: str = "sparse_block",
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``(n_out, n_in)`` into verified ``(k_max, n_out)`` tables."""
    arr = np.asarray(mat)
    if arr.ndim != 2:
        raise ValueError(f"{name}: expected 2D matrix, got shape {arr.shape}")
    n_out, n_in = arr.shape
    if n_out == 0 or n_in == 0:
        sz = max(n_out, 1)
        return np.zeros((1, sz), arr.dtype), np.zeros((1, sz), np.int32)
    pk: Any = loopty.pack_sparse_verified(
        arr, tol=tol, mode=mode, allow_dropped_columns=allow_dropped_columns,
        allow_dropped_rows=allow_dropped_rows, name=name,
    )
    if int(pk.val.shape[1]) == 0:
        return np.zeros((1, n_out), arr.dtype), np.zeros((1, n_out), np.int32)
    return (
        np.ascontiguousarray(pk.val.T, arr.dtype),
        np.ascontiguousarray(pk.col.T, np.int32),
    )

_pack_sparse_verified_fallback = pack_sparse_block_verified

def _pack_opt_sparse(mat: Any, name: str) -> tuple[Any, Any]:
    if mat is None:
        return None, None
    v, c = pack_sparse_block_verified(mat, tol=1e-14, name=name)
    v.setflags(write=False)
    c.setflags(write=False)
    return v, c

def equilibrate_operator_pair_verified(
    b_mat: np.ndarray, a_mat: np.ndarray, *, radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2", name: str = "operator_pair",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equilibrate ``B @ A`` into ``(B @ diag(d), diag(1/d) @ A, d)``."""
    eq: Any = loopty.equilibrate_operator_pair(
        b_mat, a_mat, radix2=radix2, norm=norm, name=name
    )
    return (
        np.asarray(eq.B_scaled), np.asarray(eq.A_scaled),
        np.asarray(eq.scale, float),
    )

def audit_operator_conditioning(
    matrix_or_tables: Any, *, name: str = "operator",
    dynamic_range_warn: float = 1e8, dynamic_range_fail: float = 1e12,
    compute_svd_cond: bool = True,
) -> Any:
    """Audit operator conditioning via ``loopty.check_conditioning``."""
    return loopty.check_conditioning(
        matrix_or_tables, name=name, dynamic_range_warn=dynamic_range_warn,
        dynamic_range_fail=dynamic_range_fail, compute_svd_cond=compute_svd_cond,
    )

def audit_sparse_pack(
    dense: np.ndarray, vals: np.ndarray, cols: np.ndarray, *, tol: float = 1e-14,
    name: str = "sparse_operator", allow_dropped_columns: bool = False,
) -> Any:
    """Verify ``(k_max, n_out)`` sparse tables via ``loopty.check_sparse_pack``."""
    return loopty.check_sparse_pack(
        dense, vals.T, cols.T, tol=tol, name=name,
        allow_dropped_columns=allow_dropped_columns,
    )

def pack_sparse_block_matrix(
    mat: np.ndarray, *, tol: float = 1e-14
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a sparse ``(n_out, n_in)`` matrix into ``(k_max, n_out)``."""
    return pack_sparse_block_verified(mat, tol=tol, name="sparse_block")
