# SPDX-License-Identifier: MIT
"""Verified sparse block packing, operator equilibration, and conditioning audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import loopty
import numpy as np


@dataclass(frozen=True)
class FallbackConditioningReport:
    """Compatibility conditioning report type retained for legacy callers."""

    name: str
    ok: bool
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    dynamic_range: float
    min_col_norm: float
    max_col_norm: float
    dead_columns: tuple[int, ...]
    dead_rows: tuple[int, ...]
    cond_2: float | None = None
    max_col_rel_err: float = 0.0
    frobenius_rel_err: float = 0.0


def pack_sparse_block_verified(
    mat: np.ndarray,
    *,
    tol: float = 1e-14,
    mode: Literal[
        "structural", "relative", "row_relative", "frobenius"
    ] = "relative",
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "sparse_block",
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a sparse ``(n_out, n_in)`` matrix into verified ``(k_max, n_out)``
    value/column tables via ``loopty.pack_sparse_verified``.
    """
    arr = np.asarray(mat)
    if arr.ndim != 2:
        raise ValueError(f"{name}: expected 2D matrix, got shape {arr.shape}")
    n_out, n_in = arr.shape
    if n_out == 0 or n_in == 0:
        return (
            np.zeros((1, max(n_out, 1)), dtype=arr.dtype),
            np.zeros((1, max(n_out, 1)), dtype=np.int32),
        )
    packed: Any = loopty.pack_sparse_verified(
        arr,
        tol=tol,
        mode=mode,
        allow_dropped_columns=allow_dropped_columns,
        allow_dropped_rows=allow_dropped_rows,
        name=name,
    )
    if int(packed.val.shape[1]) == 0:
        return (
            np.zeros((1, n_out), dtype=arr.dtype),
            np.zeros((1, n_out), dtype=np.int32),
        )
    return (
        np.ascontiguousarray(packed.val.T, dtype=arr.dtype),
        np.ascontiguousarray(packed.col.T, dtype=np.int32),
    )


_pack_sparse_verified_fallback = pack_sparse_block_verified


def equilibrate_operator_pair_verified(
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    *,
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    name: str = "operator_pair",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equilibrate ``B @ A`` into ``(B @ diag(d), diag(1/d) @ A, d)``."""
    eq: Any = loopty.equilibrate_operator_pair(
        b_mat, a_mat, radix2=radix2, norm=norm, name=name
    )
    return (
        np.asarray(eq.B_scaled),
        np.asarray(eq.A_scaled),
        np.asarray(eq.scale, dtype=np.float64),
    )


def audit_operator_conditioning(
    matrix_or_tables: Any,
    *,
    name: str = "operator",
    dynamic_range_warn: float = 1e8,
    dynamic_range_fail: float = 1e12,
    compute_svd_cond: bool = True,
) -> Any:
    """Audit operator conditioning via ``loopty.check_conditioning``."""
    return loopty.check_conditioning(
        matrix_or_tables,
        name=name,
        dynamic_range_warn=dynamic_range_warn,
        dynamic_range_fail=dynamic_range_fail,
        compute_svd_cond=compute_svd_cond,
    )


def audit_sparse_pack(
    dense: np.ndarray,
    vals: np.ndarray,
    cols: np.ndarray,
    *,
    tol: float = 1e-14,
    name: str = "sparse_operator",
    allow_dropped_columns: bool = False,
) -> Any:
    """Verify ``(k_max, n_out)`` sparse tables via ``loopty.check_sparse_pack``."""
    return loopty.check_sparse_pack(
        dense,
        vals.T,
        cols.T,
        tol=tol,
        name=name,
        allow_dropped_columns=allow_dropped_columns,
    )


def pack_sparse_block_matrix(
    mat: np.ndarray, *, tol: float = 1e-14
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a structurally sparse ``(n_out, n_in)`` matrix into ``(k_max, n_out)``
    value/col arrays using column-relative verified compression.
    """
    return pack_sparse_block_verified(
        mat,
        tol=tol,
        mode="relative",
        allow_dropped_columns=False,
        name="sparse_block",
    )
