# SPDX-License-Identifier: MIT
"""Compatibility facade re-exporting batched multi-RHS List 1 execution helpers."""

from __future__ import annotations

from volumential.tables.list1._execute import (
    _choose_list1_batch_tile_k,
    _copy_back_batch_output,
    _launch_batch_tiled_k,
    _normalize_batch_rhs_axis,
    apply_list1_tables_batch,
    execute_list1_implicit_bd_batch,
    execute_list1_loopy_batch,
)


__all__ = [
    "_choose_list1_batch_tile_k", "_copy_back_batch_output",
    "_launch_batch_tiled_k", "_normalize_batch_rhs_axis",
    "apply_list1_tables_batch", "execute_list1_implicit_bd_batch",
    "execute_list1_loopy_batch",
]
