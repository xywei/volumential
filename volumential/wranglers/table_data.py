# SPDX-License-Identifier: MIT
__doc__ = """Marshalling of near-field interaction tables into device-ready arrays.

Flattens a per-level list of tables into combined value/normalizer arrays
plus the reconstruction metadata that the near-field OpenCL kernels need.
"""

import hashlib

import numpy as np

from volumential.nearfield_potential_table import NearFieldInteractionTable
from volumential.wranglers.arithmetic_orbits import (
    _build_fast_scalar_arithmetic_orbit_reconstruction,
    _build_scalar_arithmetic_orbit_reconstruction,
)


def normalize_near_field_tables(target_kernels, near_field_table):
    """Normalize *near_field_table* into ``({repr(knl): [tables]}, n_tables)``."""
    if isinstance(near_field_table, list):
        assert len(target_kernels) == 1
        return {repr(target_kernels[0]): near_field_table}, len(near_field_table)

    if isinstance(near_field_table, NearFieldInteractionTable):
        assert len(target_kernels) == 1
        return {repr(target_kernels[0]): [near_field_table]}, 1

    if isinstance(near_field_table, dict):
        n_tables = {}
        for out_knl in target_kernels:
            kname = repr(out_knl)
            if kname not in near_field_table:
                raise RuntimeError(f"Missing nearfield table for {kname}.")
            if isinstance(near_field_table[kname], NearFieldInteractionTable):
                near_field_table[kname] = [near_field_table[kname]]
            else:
                assert isinstance(near_field_table[kname], list)
            n_tables[kname] = len(near_field_table[kname])
        return near_field_table, n_tables

    raise RuntimeError("Table type unrecognized.")


def validate_near_field_tables(
    target_kernels, near_field_table, n_tables, quad_order, tree
) -> tuple[float, int]:
    """Validate built near-field tables against *tree* and return ``(root_extent, start_level)``."""
    kname0 = repr(target_kernels[0])
    root_extent = near_field_table[kname0][0].source_box_extent
    starting_level = int(np.round(np.log(tree.root_extent / root_extent) / np.log(2)))
    is_multi_level_scalar = not isinstance(n_tables, dict) and n_tables > 1

    for out_knl in target_kernels:
        kname = repr(out_knl)
        tables = near_field_table[kname]
        for lev, table in enumerate(tables):
            assert table.quad_order == quad_order
            if not table.is_built:
                raise RuntimeError(
                    "Near field interaction table needs to be built prior to being used"
                )
            table_root_extent = table.source_box_extent * 2**lev
            assert abs(root_extent - table_root_extent) < 1e-15
            if is_multi_level_scalar and not (
                abs(
                    int(tree.root_extent / table_root_extent) * table_root_extent
                    - tree.root_extent
                )
                < 1e-15
            ):
                raise RuntimeError(
                    "Incompatible list of tables: the source_box_extent of the root "
                    "table must divide the bounding box's extent by an integer."
                )

        if is_multi_level_scalar and not tree.nlevels <= len(tables) + starting_level:
            raise RuntimeError(
                "Insufficient list of tables: the finest level mesh cells at level "
                f"{tree.nlevels} are not covered."
            )

    return root_extent, starting_level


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


def _table_data_fingerprint(arr, sample_bytes=4096) -> tuple:
    """Cheap content fingerprint of a table array, for cache keys.

    Hashes only the first and last *sample_bytes* so that keying a device
    upload on it stays cheap for large tables.
    """
    narr = np.asarray(arr)
    nbytes = int(narr.nbytes)
    if nbytes == 0:
        return (str(narr.dtype), tuple(int(s) for s in narr.shape), 0, "")

    raw = narr.view(np.uint8).reshape(-1)
    if nbytes <= 2 * sample_bytes:
        sample = bytes(raw)
    else:
        sample = bytes(raw[:sample_bytes]) + bytes(raw[-sample_bytes:])

    digest = hashlib.sha256(sample).hexdigest()
    return (str(narr.dtype), tuple(int(s) for s in narr.shape), nbytes, digest)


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

# vim: filetype=pyopencl:foldmethod=marker
