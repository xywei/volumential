# SPDX-License-Identifier: MIT
"""int64 CSR index-width helpers and chunk-local int32 remapping (100B-1T DOFs)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


#: Maximum signed 32-bit integer representable in chunk-local kernel indices.
INT32_MAX: int = (1 << 31) - 1


def normalize_csr_row_ptr_i64(
    row_ptr: np.ndarray | Sequence[int],
    *,
    validate: bool = True,
) -> np.ndarray:
    """Return a C-contiguous ``int64`` CSR ``row_ptr`` / ``box_starts`` array.

    Enforces ``int64`` storage for ``O(n_boxes)`` offset arrays so cumulative
    edge or DOF offsets never overflow ``int32`` on ``100B-1T`` DOF problems.
    """
    arr = np.ascontiguousarray(row_ptr, dtype=np.int64)
    if validate:
        if arr.ndim != 1 or arr.size < 1:
            raise ValueError(
                f"CSR row_ptr must be 1D with length >= 1, got shape {arr.shape!r}"
            )
        if int(arr[0]) < 0:
            raise ValueError(f"CSR row_ptr[0] must be >= 0, got {int(arr[0])}")
        if arr.size > 1 and bool(np.any(arr[1:] < arr[:-1])):
            raise ValueError("CSR row_ptr must be monotonically non-decreasing")
    return arr


def select_col_idx_dtype(n_entries: int) -> np.dtype[Any]:
    """Select polymorphic CSR ``col_idx`` dtype (``int32`` or ``int64``).

    Returns ``np.dtype(np.int32)`` whenever ``n_entries <= INT32_MAX``
    (preserving 2x lower memory bandwidth on small/medium trees) and promotes
    to ``np.dtype(np.int64)`` automatically above ``2**31 - 1``.
    """
    if isinstance(n_entries, bool) or not isinstance(n_entries, (int, np.integer)):
        raise TypeError(
            f"n_entries must be an integer, got {type(n_entries).__name__}"
        )
    n_int = int(n_entries)
    if n_int < 0:
        raise ValueError(f"n_entries must be >= 0, got {n_int}")
    return np.dtype(np.int32) if n_int <= INT32_MAX else np.dtype(np.int64)


def normalize_csr_col_idx(
    col_idx: np.ndarray | Sequence[int],
    *,
    n_entries: int | None = None,
) -> np.ndarray:
    """Normalize CSR column indices to polymorphic ``int32`` or ``int64``."""
    raw = np.asarray(col_idx)
    if raw.ndim != 1:
        raise ValueError(f"CSR col_idx must be 1D, got shape {raw.shape!r}")
    if raw.size == 0:
        dt = select_col_idx_dtype(0 if n_entries is None else n_entries)
        return np.empty(0, dtype=dt)
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"CSR col_idx must have integer dtype, got {raw.dtype}")
    min_val = int(raw.min())
    if min_val < 0:
        raise ValueError(f"CSR col_idx entries must be >= 0, got min={min_val}")
    max_val = int(raw.max())
    eff_entries = max(max_val + 1, 0 if n_entries is None else int(n_entries))
    if n_entries is not None and max_val >= int(n_entries):
        raise ValueError(
            f"CSR col_idx contains {max_val} >= n_entries={int(n_entries)}"
        )
    dt = select_col_idx_dtype(eff_entries)
    return np.ascontiguousarray(raw, dtype=dt)


@dataclass(frozen=True)
class ChunkLocalCSR:
    """Chunk-local ``int32`` CSR structure remapped from ``int64`` global IDs."""

    row_ptr: np.ndarray
    row_ptr_i32: np.ndarray
    col_idx: np.ndarray
    n_owned: int
    n_halo: int
    nnz: int
    owned_global_ids: np.ndarray
    halo_global_ids: np.ndarray


def remap_chunk_csr_to_local_i32(
    row_ptr_global: np.ndarray | Sequence[int],
    col_idx_global: np.ndarray | Sequence[int],
    owned_global_ids: np.ndarray | Sequence[int],
    halo_global_ids: np.ndarray | Sequence[int] | None = None,
    *,
    row_slice_is_owned: bool = False,
) -> ChunkLocalCSR:
    """Remap ``int64`` global CSR adjacency onto compact chunk-local ``int32``.

    Raises :class:`OverflowError` if ``n_owned + n_halo > INT32_MAX`` or if
    the extracted chunk edge count exceeds ``INT32_MAX``. Works in
    ``O(nnz log(n_owned + n_halo))`` with zero ``O(N_global)`` allocation,
    supporting global IDs exceeding ``2**40`` (``1T+`` DOFs).
    """
    rp = normalize_csr_row_ptr_i64(row_ptr_global, validate=True)
    cols_all = np.ascontiguousarray(col_idx_global, dtype=np.int64)
    if cols_all.ndim != 1:
        raise ValueError(
            f"col_idx_global must be 1D, got shape {cols_all.shape!r}"
        )

    owned = np.ascontiguousarray(owned_global_ids, dtype=np.int64)
    if owned.ndim != 1:
        raise ValueError(
            f"owned_global_ids must be 1D, got shape {owned.shape!r}"
        )
    n_owned = int(owned.size)
    if n_owned > INT32_MAX:
        raise OverflowError(
            f"chunk n_owned={n_owned} exceeds int32 capacity ({INT32_MAX})"
        )

    n_rows_rp = int(rp.size) - 1
    direct_sliced = row_slice_is_owned or (
        n_rows_rp == n_owned and n_owned > 0 and int(owned.max()) >= n_rows_rp
    )

    if direct_sliced:
        if n_rows_rp != n_owned:
            raise ValueError(
                f"row_ptr_global has {n_rows_rp} rows, expected n_owned={n_owned}"
            )
        p_starts = rp[:-1]
        p_ends = rp[1:]
        base_offset = int(rp[0])
        local_rp = rp - np.int64(base_offset)
        nnz = int(local_rp[-1])
        if nnz > INT32_MAX:
            raise OverflowError(
                f"chunk nnz={nnz} exceeds int32 capacity ({INT32_MAX})"
            )
        chunk_cols_g = cols_all[base_offset : base_offset + nnz]
    else:
        if n_owned > 0 and (int(owned.min()) < 0 or int(owned.max()) >= n_rows_rp):
            raise ValueError(
                "owned_global_ids out of bounds for row_ptr_global; pass "
                "row_slice_is_owned=True for pre-sliced bricks"
            )
        p_starts = rp[owned]
        p_ends = rp[owned + 1]
        counts = p_ends - p_starts
        local_rp = np.zeros(n_owned + 1, dtype=np.int64)
        np.cumsum(counts, out=local_rp[1:])
        nnz = int(local_rp[-1])
        if nnz > INT32_MAX:
            raise OverflowError(
                f"chunk nnz={nnz} exceeds int32 capacity ({INT32_MAX})"
            )
        if nnz == 0:
            chunk_cols_g = np.empty(0, dtype=np.int64)
        elif (
            n_owned > 0
            and int(p_ends[-1] - p_starts[0]) == nnz
            and bool(np.all(p_starts[1:] == p_ends[:-1]))
        ):
            chunk_cols_g = cols_all[int(p_starts[0]) : int(p_ends[-1])]
        else:
            chunk_cols_g = np.empty(nnz, dtype=np.int64)
            cursor = 0
            for i in range(n_owned):
                s0 = int(p_starts[i])
                s1 = int(p_ends[i])
                ln = s1 - s0
                if ln > 0:
                    chunk_cols_g[cursor : cursor + ln] = cols_all[s0:s1]
                    cursor += ln

    owned_ord = np.argsort(owned, kind="mergesort")
    owned_sorted = owned[owned_ord]
    if n_owned > 1 and bool(np.any(owned_sorted[1:] == owned_sorted[:-1])):
        raise ValueError("owned_global_ids must contain unique box IDs")

    if halo_global_ids is None:
        if chunk_cols_g.size == 0:
            halo = np.empty(0, dtype=np.int64)
        else:
            uniq_c = np.unique(chunk_cols_g)
            if n_owned == 0:
                halo = uniq_c
            else:
                pos = np.searchsorted(owned_sorted, uniq_c)
                in_owned = (pos < n_owned) & (
                    owned_sorted[np.minimum(pos, n_owned - 1)] == uniq_c
                )
                halo = np.ascontiguousarray(uniq_c[~in_owned], dtype=np.int64)
    else:
        halo = np.ascontiguousarray(halo_global_ids, dtype=np.int64)
        if halo.ndim != 1:
            raise ValueError(
                f"halo_global_ids must be 1D, got shape {halo.shape!r}"
            )

    n_halo = int(halo.size)
    if n_owned + n_halo > INT32_MAX:
        raise OverflowError(
            f"chunk total boxes n_owned + n_halo = {n_owned + n_halo} exceeds "
            f"int32 capacity ({INT32_MAX})"
        )

    all_global = np.concatenate([owned, halo]) if n_halo > 0 else owned
    all_local = np.arange(n_owned + n_halo, dtype=np.int32)
    ord_all = np.argsort(all_global, kind="mergesort")
    sorted_global = all_global[ord_all]
    sorted_local = all_local[ord_all]

    if chunk_cols_g.size == 0:
        local_cols = np.empty(0, dtype=np.int32)
    else:
        n_tot = sorted_global.size
        if n_tot == 0:
            raise ValueError(
                "chunk CSR references column IDs not present in owned union halo"
            )
        pos = np.searchsorted(sorted_global, chunk_cols_g)
        clamped = np.minimum(pos, n_tot - 1)
        valid = (pos < n_tot) & (sorted_global[clamped] == chunk_cols_g)
        if not bool(np.all(valid)):
            bad_idx = int(np.flatnonzero(~valid)[0])
            raise ValueError(
                f"chunk CSR column ID {int(chunk_cols_g[bad_idx])} is outside "
                "owned union halo"
            )
        local_cols = np.ascontiguousarray(sorted_local[clamped], dtype=np.int32)

    return ChunkLocalCSR(
        row_ptr=local_rp,
        row_ptr_i32=np.ascontiguousarray(local_rp, dtype=np.int32),
        col_idx=local_cols,
        n_owned=n_owned,
        n_halo=n_halo,
        nnz=nnz,
        owned_global_ids=owned,
        halo_global_ids=halo,
    )
