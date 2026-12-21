# SPDX-License-Identifier: MIT
"""The List 1 payload preparation of release commit 8921634, kept as an oracle.

These functions are copied verbatim from ``volumential/tables/table.py``,
``volumential/tables/orbits.py`` and ``volumential/tables/list1.py`` at commit
8921634 (only their imports are gathered here and the internal
``build_grouped_orbit_matrices`` import of ``_unpack_raw_orbit_matrices``
points at the copy below).  They form the per-entry arrays over the whole
table that the package no longer forms, and the tests hold the package's
payloads to theirs bit for bit.  Not part of the package; never edited.
"""

# ruff: noqa

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.tables.list1 import GroupedOrbitMatrices, build_grouped_orbit_metadata
from volumential.tables.orbits import (
    _entry_has_odd_reconstruction_stabilizer,
    _kernel_axis_preserving_arithmetic_symmetry,
    build_arithmetic_case_metadata,
    decode_mode_axes_all,
    evaluate_case_compact_arithmetic_entries,
)
from volumential.tables.table import NearFieldInteractionTable


def _has_entries(table, entry_ids) -> bool:
    if hasattr(table, "has_entry_data_for_full_indices"):
        return bool(table.has_entry_data_for_full_indices(entry_ids))
    return bool(np.all(np.isfinite(table.data[entry_ids])))


def _pack_level_tables(
    table_levels, layout_entry_ids, layout_entry_scales, table_value_dtype
):
    """Verify availability across levels and stack table values + normalizers."""
    used_mask = layout_entry_ids >= 0
    used_ids = layout_entry_ids[used_mask]
    used_scales = layout_entry_scales[used_mask]
    if len(used_ids) == 0:
        raise RuntimeError("near-field reconstruction layout contains no entries")
    if not _has_entries(table_levels[0], used_ids):
        raise RuntimeError("near-field reconstruction layout references missing data")
    for table in table_levels[1:]:
        if not _has_entries(table, used_ids):
            raise RuntimeError(
                "near-field levels disagree on reconstruction layout availability"
            )

    table0 = table_levels[0]
    n_lev = len(table_levels)
    table_data = np.zeros((n_lev, len(layout_entry_ids)), dtype=table_value_dtype)
    mode_nmlz = np.zeros(
        (n_lev, len(table0.mode_normalizers)), dtype=table0.mode_normalizers.dtype
    )
    ext_nmlz = np.zeros(
        (n_lev, len(table0.kernel_exterior_normalizers)),
        dtype=table0.kernel_exterior_normalizers.dtype,
    )
    for lev, table in enumerate(table_levels):
        vals = (
            table.get_entry_data_for_full_indices(used_ids)
            if hasattr(table, "get_entry_data_for_full_indices")
            else table.data[used_ids]
        )
        table_data[lev, used_mask] = vals * used_scales
        mode_nmlz[lev, :] = table.mode_normalizers
        ext_nmlz[lev, :] = table.kernel_exterior_normalizers
    return table_data, mode_nmlz, ext_nmlz


def _prepare_table_data_and_entry_map(table_levels):
    """Combine per-level near-field tables into flat host arrays.

    :returns: ``(table_data, mode_nmlz, exterior_mode_nmlz, entry_ids,
        entry_scales, reconstruction_info)``, where the first three are
        ``(n_levels, ...)`` arrays and *reconstruction_info* describes how the
        near-field kernel is to expand the stored representatives back into
        full table entries.
    """
    if not table_levels:
        raise ValueError("table_levels cannot be empty")

    table0 = table_levels[0]
    if hasattr(table0, "n_cases") and hasattr(table0, "n_pairs"):
        n_full_entries = int(table0.n_cases * table0.n_pairs)
    else:
        n_full_entries = len(table0.data)

    reduced_flags = [
        bool(getattr(table, "table_data_is_symmetry_reduced", False))
        for table in table_levels
    ]
    if any(flag != reduced_flags[0] for flag in reduced_flags[1:]):
        raise RuntimeError("mixed full/reduced near-field table storage across levels")

    if hasattr(table0, "dtype"):
        table_value_dtype = np.dtype(table0.dtype)
    elif hasattr(table0, "get_reduced_table_data"):
        _, table0_values = table0.get_reduced_table_data()
        table_value_dtype = np.asarray(table0_values).dtype
    else:
        table_value_dtype = np.asarray(table0.data).dtype

    if reduced_flags[0]:
        fast_reconstruction_info = _build_fast_scalar_arithmetic_orbit_reconstruction(
            table0
        )
        if fast_reconstruction_info is not None:
            layout_entry_ids = np.asarray(
                fast_reconstruction_info["layout_entry_ids"], dtype=np.int64
            )
            layout_entry_scales = np.asarray(
                fast_reconstruction_info["layout_entry_scales"], dtype=table_value_dtype
            )
            table_data_combined, mode_nmlz_combined, exterior_mode_nmlz_combined = (
                _pack_level_tables(
                    table_levels, layout_entry_ids, layout_entry_scales, table_value_dtype
                )
            )
            return (
                table_data_combined,
                mode_nmlz_combined,
                exterior_mode_nmlz_combined,
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=table_value_dtype),
                fast_reconstruction_info,
            )

        table_entry_scales = np.ones(n_full_entries, dtype=table_value_dtype)
        orbit_info = (
            table0._get_orbit_canonical_info()
            if hasattr(table0, "_get_orbit_canonical_info")
            else None
        )

        if orbit_info is not None and "canonical_entry_ids" in orbit_info:
            canonical_entry_ids = np.asarray(
                orbit_info["canonical_entry_ids"], dtype=np.int64
            )
            kept_entry_ids = np.asarray(orbit_info["entry_ids"], dtype=np.int64)
            if len(kept_entry_ids) == 0:
                raise RuntimeError("near-field table contains no canonical entries")
            if not _has_entries(table0, kept_entry_ids):
                raise RuntimeError(
                    "near-field table is missing finite values for canonical entries"
                )
            for table in table_levels[1:]:
                if not _has_entries(table, kept_entry_ids):
                    raise RuntimeError(
                        "near-field levels disagree on canonical entry availability"
                    )

            compact_ids = np.full(n_full_entries, -1, dtype=np.int32)
            compact_ids[kept_entry_ids] = np.arange(len(kept_entry_ids), dtype=np.int32)
            table_entry_ids = compact_ids[canonical_entry_ids]
            if "canonical_scales" in orbit_info:
                table_entry_scales = np.asarray(
                    orbit_info["canonical_scales"], dtype=table_value_dtype
                )
        else:
            if hasattr(table0, "get_reduced_table_data"):
                kept_entry_ids = np.asarray(
                    table0.get_reduced_table_data()[0], dtype=np.int64
                )
                finite_mask = None
            else:
                finite_mask = np.isfinite(table0.data)
                kept_entry_ids = np.flatnonzero(finite_mask).astype(np.int64)
            for table in table_levels[1:]:
                if hasattr(table, "get_reduced_table_data"):
                    level_matches = np.array_equal(
                        table.get_reduced_table_data()[0], kept_entry_ids
                    )
                else:
                    level_matches = np.array_equal(np.isfinite(table.data), finite_mask)
                if not level_matches:
                    raise RuntimeError(
                        "near-field levels disagree on symmetry-reduced entry ids"
                    )

            if len(kept_entry_ids) == 0:
                raise RuntimeError("near-field table contains no finite entries")

            table_entry_ids = np.full(n_full_entries, -1, dtype=np.int32)
            table_entry_ids[kept_entry_ids] = np.arange(
                len(kept_entry_ids), dtype=np.int32
            )
    else:
        for table in table_levels:
            if not np.all(np.isfinite(table.data)):
                raise RuntimeError("full near-field table contains non-finite entries")
        kept_entry_ids = np.arange(n_full_entries, dtype=np.int64)
        table_entry_ids = np.arange(n_full_entries, dtype=np.int32)
        table_entry_scales = np.ones(n_full_entries, dtype=table_value_dtype)

    reconstruction_info = _build_scalar_arithmetic_orbit_reconstruction(
        table0, table_entry_ids, table_entry_scales
    )
    if reconstruction_info is None:
        reconstruction_info = {
            "kind": "dense",
            "metadata_bytes": int(table_entry_ids.nbytes + table_entry_scales.nbytes),
        }

    layout_entry_ids = np.asarray(
        reconstruction_info.get("layout_entry_ids", kept_entry_ids), dtype=np.int64
    )
    layout_entry_scales = reconstruction_info.get("layout_entry_scales")
    layout_entry_scales = (
        np.ones(len(layout_entry_ids), dtype=table_value_dtype)
        if layout_entry_scales is None
        else np.asarray(layout_entry_scales, dtype=table_value_dtype)
    )
    if layout_entry_scales.shape != layout_entry_ids.shape:
        raise RuntimeError("reconstruction layout entry scales have incompatible shape")

    table_data_combined, mode_nmlz_combined, exterior_mode_nmlz_combined = (
        _pack_level_tables(
            table_levels, layout_entry_ids, layout_entry_scales, table_value_dtype
        )
    )

    return (
        table_data_combined,
        mode_nmlz_combined,
        exterior_mode_nmlz_combined,
        table_entry_ids,
        table_entry_scales,
        reconstruction_info,
    )


def _build_arithmetic_orbit_reconstruction(
    table,
    table_entry_ids,
    table_entry_scales,
):
    if not hasattr(table, "_get_orbit_reconstruction_maps"):
        return None
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return None
    if table.dim not in (2, 3):
        return None

    reconstruction_maps = table._get_orbit_reconstruction_maps()
    arithmetic_symmetry = _kernel_axis_preserving_arithmetic_symmetry(
        table,
        reconstruction_maps,
    )
    if arithmetic_symmetry is None:
        return None

    if table.n_q_points > np.iinfo(np.uint16).max:
        return None

    meta = build_arithmetic_case_metadata(table, arithmetic_symmetry)
    if meta is None:
        return None

    case_orbit_ranks = meta["case_orbit_ranks"]
    case_axis_perm = meta["case_axis_perm"]
    case_axis_sign = meta["case_axis_sign"]
    case_axis_group = meta["case_axis_group"]
    case_value_offsets = meta["case_value_offsets"]
    axis_sign_power = meta["axis_sign_power"]
    axis_direction_signs = meta["axis_direction_signs"]
    direction_sign_axis = meta["direction_sign_axis"]
    unique_canonical_case_ids = meta["canonical_case_ids"]
    n_compact_entries = meta["n_compact_entries"]
    layout_entry_ids = np.full(n_compact_entries, -1, dtype=np.int64)
    layout_entry_scales = np.ones(n_compact_entries, dtype=np.int8)
    sign_convention_conflict_count = 0
    representative_entry_ids = np.asarray(
        table._get_orbit_canonical_info()["entry_ids"], dtype=np.int64
    )
    table_entry_ids = np.asarray(table_entry_ids, dtype=np.int32)
    expected_scales = np.real(np.asarray(table_entry_scales)).astype(np.int8)

    q_order = int(table.quad_order)
    dim = int(table.dim)
    n_q = int(table.n_q_points)
    n_pairs = int(table.n_pairs)
    axes_raw = decode_mode_axes_all(n_q, q_order, dim)
    s_raw = axes_raw[:, None, :]
    t_raw = axes_raw[None, :, :]

    for case_id in range(int(table.n_cases)):
        rows_2d, signs_2d = evaluate_case_compact_arithmetic_entries(
            case_id,
            s_raw=s_raw,
            t_raw=t_raw,
            case_orbit_ranks=case_orbit_ranks,
            case_value_offsets=case_value_offsets,
            case_axis_perm=case_axis_perm,
            case_axis_sign=case_axis_sign,
            case_axis_group=case_axis_group,
            axis_sign_power=axis_sign_power,
            axis_direction_signs=axis_direction_signs,
            direction_sign_axis=int(direction_sign_axis),
            q_order=q_order,
            dim=dim,
        )
        rows = rows_2d.ravel()
        signs = signs_2d.ravel()

        base_full = case_id * n_pairs
        rep_ids = representative_entry_ids[
            table_entry_ids[base_full : base_full + n_pairs]
        ]
        lscales = (
            expected_scales[base_full : base_full + n_pairs] * signs
        ).astype(np.int8, copy=False)

        # Populate unseen compact rows using the smallest pair_id (first writer)
        uniq_rows, first_idx = np.unique(rows, return_index=True)
        new_mask = layout_entry_ids[uniq_rows] < 0
        if np.any(new_mask):
            new_rows = uniq_rows[new_mask]
            new_first = first_idx[new_mask]
            layout_entry_ids[new_rows] = rep_ids[new_first]
            layout_entry_scales[new_rows] = lscales[new_first]

        if np.any(layout_entry_ids[rows] != rep_ids):
            raise RuntimeError("arithmetic ORBIT row layout is inconsistent")

        mismatch_pids = np.flatnonzero(layout_entry_scales[rows] != lscales)
        if mismatch_pids.size > 0:
            for pid in mismatch_pids.tolist():
                source_mode_id = pid // n_q
                target_point_id = pid % n_q
                if _entry_has_odd_reconstruction_stabilizer(
                    case_id,
                    source_mode_id,
                    target_point_id,
                    reconstruction_maps,
                ):
                    sign_convention_conflict_count += 1
                    continue
                raise RuntimeError("arithmetic ORBIT row sign layout is inconsistent")

    metadata_arrays = (
        case_orbit_ranks,
        case_axis_perm,
        case_axis_sign,
        case_axis_group,
        axis_sign_power,
        case_value_offsets,
    )
    if direction_sign_axis >= 0:
        metadata_arrays += (axis_direction_signs,)
    kind = (
        "signed-arithmetic-orbit"
        if np.any(axis_sign_power) or direction_sign_axis >= 0
        else "scalar-arithmetic-orbit"
    )
    used_layout_entry_ids = layout_entry_ids[layout_entry_ids >= 0]
    distinct_layout_entry_count = len(np.unique(used_layout_entry_ids))

    return {
        "kind": kind,
        "case_orbit_ranks": case_orbit_ranks,
        "case_axis_perm": case_axis_perm,
        "case_axis_sign": case_axis_sign,
        "case_axis_group": case_axis_group,
        "case_value_offsets": case_value_offsets,
        "axis_sign_power": axis_sign_power,
        "axis_direction_signs": axis_direction_signs,
        "direction_sign_axis": int(direction_sign_axis),
        "layout_entry_ids": layout_entry_ids,
        "layout_entry_scales": layout_entry_scales,
        "n_case_orbits": len(unique_canonical_case_ids),
        "metadata_bytes": int(sum(arr.nbytes for arr in metadata_arrays)),
        "dense_arithmetic_layout_entry_count": int(
            len(unique_canonical_case_ids) * table.n_pairs
        ),
        "compact_value_entry_count": int(n_compact_entries),
        "representative_entry_count": len(representative_entry_ids),
        "distinct_layout_entry_count": distinct_layout_entry_count,
        "duplicate_layout_entry_count": int(
            len(used_layout_entry_ids) - distinct_layout_entry_count
        ),
        "unused_layout_entry_count": int(np.count_nonzero(layout_entry_ids < 0)),
        "sign_convention_conflict_count": int(sign_convention_conflict_count),
    }


def _build_fast_scalar_arithmetic_orbit_reconstruction(table):
    if not hasattr(table, "_get_scalar_arithmetic_invariant_entry_info"):
        return None
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return None

    invariant_info = table._get_scalar_arithmetic_invariant_entry_info()
    if invariant_info is None:
        return None

    metadata = invariant_info.get("arithmetic_metadata")
    if metadata is None:
        return None

    layout_entry_ids = np.asarray(invariant_info["entry_ids"], dtype=np.int64)
    layout_entry_scales = np.ones(len(layout_entry_ids), dtype=np.int8)
    axis_direction_signs = np.asarray(
        metadata["axis_direction_signs"], dtype=np.int8
    )
    direction_sign_axis = int(metadata["direction_sign_axis"])

    metadata_arrays = (
        np.asarray(metadata["case_orbit_ranks"], dtype=np.uint16),
        np.asarray(metadata["case_axis_perm"], dtype=np.uint8),
        np.asarray(metadata["case_axis_sign"], dtype=np.int8),
        np.asarray(metadata["case_axis_group"], dtype=np.uint8),
        np.asarray(metadata["axis_sign_power"], dtype=np.uint8),
        np.asarray(metadata["case_value_offsets"], dtype=np.int32),
    )
    if direction_sign_axis >= 0:
        metadata_arrays += (axis_direction_signs,)

    n_case_orbits = int(metadata_arrays[5].size - 1)
    distinct_layout_entry_count = len(np.unique(layout_entry_ids))
    return {
        "kind": "scalar-arithmetic-orbit",
        "case_orbit_ranks": metadata_arrays[0],
        "case_axis_perm": metadata_arrays[1],
        "case_axis_sign": metadata_arrays[2],
        "case_axis_group": metadata_arrays[3],
        "case_value_offsets": metadata_arrays[5],
        "axis_sign_power": metadata_arrays[4],
        "axis_direction_signs": axis_direction_signs,
        "direction_sign_axis": direction_sign_axis,
        "layout_entry_ids": layout_entry_ids,
        "layout_entry_scales": layout_entry_scales,
        "n_case_orbits": n_case_orbits,
        "metadata_bytes": int(sum(arr.nbytes for arr in metadata_arrays)),
        "dense_arithmetic_layout_entry_count": int(
            n_case_orbits * table.n_pairs
        ),
        "compact_value_entry_count": len(layout_entry_ids),
        "representative_entry_count": len(layout_entry_ids),
        "distinct_layout_entry_count": distinct_layout_entry_count,
        "duplicate_layout_entry_count": int(
            len(layout_entry_ids) - distinct_layout_entry_count
        ),
        "unused_layout_entry_count": 0,
        "sign_convention_conflict_count": 0,
    }


def _unpack_arithmetic_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    recon: dict[str, Any],
    q_order: int,
    dim: int,
) -> np.ndarray:
    """Vectorized unpacking of canonical case matrices from arithmetic ORBIT data."""
    from volumential.tables.orbits import (
        decode_mode_axes_all,
        evaluate_case_compact_arithmetic_entries,
    )

    n_tables = table_data.shape[0]
    n_q = q_order**dim
    n_orbits = len(canon_cases)
    out = np.empty((n_tables, n_orbits, n_q, n_q), dtype=table_data.dtype)

    axes_raw = decode_mode_axes_all(n_q, q_order, dim)
    s_raw = axes_raw[:, None, :]  # (n_q, 1, dim)
    t_raw = axes_raw[None, :, :]  # (1, n_q, dim)

    case_orbit_ranks = recon["case_orbit_ranks"]
    case_axis_perm = recon["case_axis_perm"]
    case_axis_sign = recon["case_axis_sign"]
    case_axis_group = recon["case_axis_group"]
    case_value_offsets = recon["case_value_offsets"]
    axis_sign_power = recon["axis_sign_power"]
    axis_direction_signs = recon["axis_direction_signs"]
    direction_sign_axis = int(recon["direction_sign_axis"])

    for o_idx, c0_raw in enumerate(canon_cases.tolist()):
        entry_id, entry_sign = evaluate_case_compact_arithmetic_entries(
            int(c0_raw),
            s_raw=s_raw,
            t_raw=t_raw,
            case_orbit_ranks=case_orbit_ranks,
            case_value_offsets=case_value_offsets,
            case_axis_perm=case_axis_perm,
            case_axis_sign=case_axis_sign,
            case_axis_group=case_axis_group,
            axis_sign_power=axis_sign_power,
            axis_direction_signs=axis_direction_signs,
            direction_sign_axis=direction_sign_axis,
            q_order=q_order,
            dim=dim,
        )
        out[:, o_idx, :, :] = table_data[:, entry_id] * entry_sign[None, :, :]

    return np.ascontiguousarray(out)


def _unpack_dense_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray],
    n_q: int,
) -> np.ndarray:
    """Vectorized unpacking of canonical case matrices from dense ORBIT maps."""
    n_tables = table_data.shape[0]
    n_orbits = len(canon_cases)
    mode_qpoint_map = symmetry_maps["mode_qpoint_map"]
    mode_case_map = symmetry_maps["mode_case_map"]
    mode_case_scale = symmetry_maps.get("mode_case_scale")
    if mode_case_scale is None:
        mode_case_scale = np.ones(
            (n_q, mode_case_map.shape[1]), dtype=table_data.dtype
        )

    s_idx = np.arange(n_q, dtype=np.int64)[:, None]  # (n_q, 1)
    t_idx = np.arange(n_q, dtype=np.int64)[None, :]  # (1, n_q)
    s_sym = mode_qpoint_map[s_idx, s_idx]  # (n_q, 1)
    t_sym = mode_qpoint_map[s_idx, t_idx]  # (n_q, n_q)
    pair_sym = s_sym * n_q + t_sym  # (n_q, n_q)

    out = np.empty((n_tables, n_orbits, n_q, n_q), dtype=table_data.dtype)
    for o_idx, c0_raw in enumerate(canon_cases.tolist()):
        c0 = int(c0_raw)
        c_sym = mode_case_map[s_idx, c0]  # (n_q, 1)
        m_sign = mode_case_scale[s_idx, c0]  # (n_q, 1)
        full_id = c_sym * (n_q * n_q) + pair_sym
        eid = table_entry_ids[full_id]
        esign = table_entry_scales[full_id] * m_sign
        valid = eid >= 0
        safe_eid = np.where(valid, eid, 0)
        vals = table_data[:, safe_eid] * esign[None, :, :]
        if not np.all(valid):
            vals = np.where(valid[None, :, :], vals, 0)
        out[:, o_idx, :, :] = vals

    return np.ascontiguousarray(out)


def unpack_single_orbit_matrix(
    table_data_combined: np.ndarray,
    orbit_meta: GroupedOrbitMetadata,
    tlev: int,
    oid: int,
    reconstruction_info: dict[str, Any],
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Unpack one ``(n_q, n_q)`` canonical orbit matrix for ``(tlev, oid)`` on demand."""
    n_q = int(orbit_meta.n_q_points)
    q_order = int(orbit_meta.quad_order)
    dim = int(orbit_meta.dim)
    c0 = int(orbit_meta.canon_cases[int(oid)])
    row_data = table_data_combined[int(tlev)]
    kind = reconstruction_info["kind"]

    if kind in ("scalar-arithmetic-orbit", "signed-arithmetic-orbit"):
        from volumential.tables.orbits import (
            decode_mode_axes_all,
            evaluate_case_compact_arithmetic_entries,
        )

        axes_raw = decode_mode_axes_all(n_q, q_order, dim)
        entry_id, entry_sign = evaluate_case_compact_arithmetic_entries(
            c0,
            s_raw=axes_raw[:, None, :],
            t_raw=axes_raw[None, :, :],
            case_orbit_ranks=reconstruction_info["case_orbit_ranks"],
            case_value_offsets=reconstruction_info["case_value_offsets"],
            case_axis_perm=reconstruction_info["case_axis_perm"],
            case_axis_sign=reconstruction_info["case_axis_sign"],
            case_axis_group=reconstruction_info["case_axis_group"],
            axis_sign_power=reconstruction_info["axis_sign_power"],
            axis_direction_signs=reconstruction_info["axis_direction_signs"],
            direction_sign_axis=int(reconstruction_info["direction_sign_axis"]),
            q_order=q_order,
            dim=dim,
        )
        mat = row_data[entry_id]
        mat *= entry_sign
        return np.ascontiguousarray(mat)

    assert symmetry_maps is not None
    mode_qpoint_map = symmetry_maps["mode_qpoint_map"]
    mode_case_map = symmetry_maps["mode_case_map"]
    mode_case_scale = symmetry_maps.get("mode_case_scale")
    if mode_case_scale is None:
        mode_case_scale = np.ones(
            (n_q, mode_case_map.shape[1]), dtype=row_data.dtype
        )

    s_idx = np.arange(n_q, dtype=np.int64)[:, None]
    t_idx = np.arange(n_q, dtype=np.int64)[None, :]
    s_sym = mode_qpoint_map[s_idx, s_idx]
    t_sym = mode_qpoint_map[s_idx, t_idx]
    pair_sym = s_sym * n_q + t_sym

    c_sym = mode_case_map[s_idx, c0]
    m_sign = mode_case_scale[s_idx, c0]
    full_id = c_sym * (n_q * n_q) + pair_sym
    eid = table_entry_ids[full_id]
    esign = table_entry_scales[full_id] * m_sign
    valid = eid >= 0
    safe_eid = np.where(valid, eid, 0)
    vals = row_data[safe_eid] * esign
    if not np.all(valid):
        vals = np.where(valid, vals, 0)
    return np.ascontiguousarray(vals)


def build_grouped_orbit_matrices(
    table0,
    table_data_combined: np.ndarray,
    mode_nmlz_combined: np.ndarray,
    exterior_mode_nmlz_combined: np.ndarray,
    reconstruction_info: dict[str, Any],
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None,
    base: int,
    shift: int,
) -> GroupedOrbitMatrices:
    """Unpack canonical case orbits and per-case symmetry permutations once."""
    meta = build_grouped_orbit_metadata(
        table0, int(table_data_combined.shape[0]), base, shift
    )
    kind = reconstruction_info["kind"]
    if kind in ("scalar-arithmetic-orbit", "signed-arithmetic-orbit"):
        canon_mats = _unpack_arithmetic_canonical_matrices(
            table_data_combined,
            meta.canon_cases,
            reconstruction_info,
            meta.quad_order,
            meta.dim,
        )
    else:
        assert symmetry_maps is not None
        canon_mats = _unpack_dense_canonical_matrices(
            table_data_combined,
            meta.canon_cases,
            table_entry_ids,
            table_entry_scales,
            symmetry_maps,
            meta.n_q_points,
        )

    return GroupedOrbitMatrices(
        canonical_matrices=canon_mats,
        case_to_orbit=meta.case_to_orbit,
        case_fwd_perm=meta.case_fwd_perm,
        case_inv_perm=meta.case_inv_perm,
        case_sign=meta.case_sign,
        mode_nmlz=np.ascontiguousarray(mode_nmlz_combined),
        exterior_mode_nmlz=np.ascontiguousarray(exterior_mode_nmlz_combined),
        case_indices=meta.case_indices,
        encoding_base=meta.encoding_base,
        encoding_shift=meta.encoding_shift,
        n_q_points=meta.n_q_points,
        n_tables=meta.n_tables,
        dim=meta.dim,
        canon_cases=meta.canon_cases,
    )


def _unpack_raw_orbit_matrices(
    tables: list[NearFieldInteractionTable],
    eval_dtype: np.dtype,
):
    """Unpack canonical-orbit matrices from *tables* into host arrays."""
    table0 = tables[0]
    distinct_numbers = {
        int(cvc) for vec in table0.interaction_case_vecs for cvc in vec
    }
    lo = min(distinct_numbers)
    hi = max(distinct_numbers)
    base = hi - lo + 1
    shift = -lo

    (
        table_data_combined,
        mode_nmlz_combined,
        exterior_mode_nmlz_combined,
        table_entry_ids,
        table_entry_scales,
        reconstruction_info,
    ) = _prepare_table_data_and_entry_map(tables)

    if table_data_combined.dtype != eval_dtype:
        table_data_combined = table_data_combined.astype(eval_dtype)
    if mode_nmlz_combined.dtype != eval_dtype:
        mode_nmlz_combined = mode_nmlz_combined.astype(eval_dtype)
    if exterior_mode_nmlz_combined.dtype != eval_dtype:
        exterior_mode_nmlz_combined = exterior_mode_nmlz_combined.astype(eval_dtype)

    symmetry_maps = None
    if reconstruction_info["kind"] == "dense":
        raw_sym = table0._get_online_symmetry_maps()
        mode_case_scale = raw_sym.get("mode_case_scale")
        if mode_case_scale is None:
            mode_case_scale = np.ones(
                (table0.n_q_points, table0.n_cases), dtype=eval_dtype
            )
        elif mode_case_scale.dtype != eval_dtype:
            mode_case_scale = mode_case_scale.astype(eval_dtype)
        if table_entry_scales.dtype != eval_dtype:
            table_entry_scales = table_entry_scales.astype(eval_dtype)
        symmetry_maps = {
            "mode_qpoint_map": np.asarray(raw_sym["mode_qpoint_map"], dtype=np.int32),
            "mode_case_map": np.asarray(raw_sym["mode_case_map"], dtype=np.int32),
            "mode_case_scale": np.asarray(mode_case_scale, dtype=eval_dtype),
        }

    return build_grouped_orbit_matrices(
        table0=table0,
        table_data_combined=table_data_combined,
        mode_nmlz_combined=mode_nmlz_combined,
        exterior_mode_nmlz_combined=exterior_mode_nmlz_combined,
        reconstruction_info=reconstruction_info,
        table_entry_ids=table_entry_ids,
        table_entry_scales=table_entry_scales,
        symmetry_maps=symmetry_maps,
        base=base,
        shift=shift,
    )


_build_scalar_arithmetic_orbit_reconstruction = _build_arithmetic_orbit_reconstruction
