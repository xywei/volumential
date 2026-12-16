# SPDX-License-Identifier: MIT
"""Marshalling of near-field interaction tables into device-ready arrays.

Flattens a per-level list of tables into combined value/normalizer arrays
plus the reconstruction metadata that the near-field OpenCL kernels need.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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


def _normalize_table_list(
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
) -> list[NearFieldInteractionTable]:
    """Normalize a single table or sequence of tables into a non-empty list."""
    if isinstance(near_field_table, NearFieldInteractionTable):
        return [near_field_table]
    tables = list(near_field_table)
    if not tables:
        raise ValueError("near_field_table cannot be empty")
    for tbl in tables:
        if not isinstance(tbl, NearFieldInteractionTable):
            raise TypeError(
                "near_field_table entries must be NearFieldInteractionTable instances, "
                f"got {type(tbl).__name__}"
            )
    return tables


def _unpack_raw_orbit_matrices(
    tables: list[NearFieldInteractionTable],
    eval_dtype: np.dtype,
):
    """Unpack canonical-orbit matrices from *tables* into host arrays."""
    from volumential.wranglers.list1_gemm import build_grouped_orbit_matrices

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


def _extract_table_kernel_provenance(
    table: NearFieldInteractionTable,
) -> tuple[str | None, dict[str, complex]]:
    """Extract ``(kernel_family, param_dict)`` provenance from *table*."""
    family: str | None = None
    params: dict[str, complex] = {}

    raw_params = getattr(table, "_table_kernel_parameters", None)
    if isinstance(raw_params, Mapping):
        for key, val in raw_params.items():
            params[str(key)] = complex(val)

    kfunc = getattr(table, "kernel_func", None)
    if kfunc is not None:
        kf_params = getattr(kfunc, "_parameter_values", None)
        if isinstance(kf_params, Mapping):
            for key, val in kf_params.items():
                params.setdefault(str(key), complex(val))

    # Resolve canonical family from the stored sumpy kernel object first so
    # arbitrary cache identifiers (e.g. "custom-laplace") never override it.
    sknl = getattr(table, "integral_knl", None)
    if sknl is None and kfunc is not None:
        sknl = getattr(kfunc, "_sumpy_knl", None)
    if sknl is not None:
        cname = type(sknl).__name__
        if cname.endswith("Kernel"):
            family = cname[: -len("Kernel")]
        else:
            family = cname

    # Fall back to the cache request tag only when no kernel object is present
    # and the tag itself is a recognized canonical kernel family name.
    if family is None:
        raw_tag = getattr(table, "_table_cache_request_kernel_type", None)
        if isinstance(raw_tag, str):
            tag_norm = raw_tag.strip()
            canonical_tags = {
                "laplace": "Laplace",
                "helmholtz": "Helmholtz",
                "yukawa": "Yukawa",
                "biharmonic": "Biharmonic",
                "stokeslet": "Stokeslet",
            }
            if tag_norm.lower() in canonical_tags:
                family = canonical_tags[tag_norm.lower()]

    return family, params

# vim: filetype=pyopencl:foldmethod=marker
