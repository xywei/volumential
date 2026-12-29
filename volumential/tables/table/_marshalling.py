# SPDX-License-Identifier: MIT
"""Near-field table marshalling, validation, fingerprinting, and cell constants."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import numpy as np

from volumential.tables.orbits import (
    ORBIT_BLOCK_WINDOW_ENTRIES,
    _build_fast_scalar_arithmetic_orbit_reconstruction,
    _build_scalar_arithmetic_orbit_reconstruction,
    reduced_entry_map,
)
from volumential.tables.table._helpers import EXTERNAL_TABLE_BUILD_METHOD
from volumential.tables.table._nearfield_table import NearFieldInteractionTable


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
        for knl in target_kernels:
            kname = repr(knl)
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
    """Validate built near-field tables against *tree*.

    Returns ``(root_extent, start_level)``.
    """
    root_extent = near_field_table[repr(target_kernels[0])][0].source_box_extent
    starting_level = int(np.round(np.log2(tree.root_extent / root_extent)))
    multi_scalar = not isinstance(n_tables, dict) and n_tables > 1

    for knl in target_kernels:
        tables = near_field_table[repr(knl)]
        for lev, tbl in enumerate(tables):
            assert tbl.quad_order == quad_order
            if not tbl.is_built:
                raise RuntimeError(
                    "Near field interaction table needs to be built prior "
                    "to being used"
                )
            t_root = tbl.source_box_extent * (2**lev)
            assert abs(root_extent - t_root) < 1e-15
            if (
                multi_scalar
                and abs(int(tree.root_extent / t_root) * t_root - tree.root_extent)
                >= 1e-15
            ):
                raise RuntimeError(
                    "Incompatible list of tables: the source_box_extent of the root "
                    "table must divide the bounding box's extent by an integer."
                )
        if multi_scalar and not tree.nlevels <= len(tables) + starting_level:
            raise RuntimeError(
                "Insufficient list of tables: the finest level mesh cells "
                f"at level {tree.nlevels} are not covered."
            )
    return root_extent, starting_level


def _has_entries(table, entry_ids, *, chunk=ORBIT_BLOCK_WINDOW_ENTRIES) -> bool:
    """Whether *table* stores a finite value at every id of *entry_ids*."""
    ids = np.asarray(entry_ids)
    step = max(1, int(chunk))
    for start in range(0, max(1, ids.size), step):
        part = ids[start : start + step]
        ok = (
            bool(table.has_entry_data_for_full_indices(part))
            if hasattr(table, "has_entry_data_for_full_indices")
            else bool(np.all(np.isfinite(table.data[part])))
        )
        if not ok:
            return False
    return True


def _pack_level_tables(
    table_levels,
    layout_entry_ids,
    layout_entry_scales,
    table_value_dtype,
    *,
    chunk=ORBIT_BLOCK_WINDOW_ENTRIES,
):
    """Verify availability across levels and stack table values + normalizers."""
    n_layout = len(layout_entry_ids)
    step = max(1, int(chunk))
    windows = [(s, min(n_layout, s + step)) for s in range(0, n_layout, step)]
    if not any(np.any(layout_entry_ids[a:b] >= 0) for a, b in windows):
        raise RuntimeError("near-field reconstruction layout contains no entries")

    for lev, tbl in enumerate(table_levels):
        for a, b in windows:
            ids = layout_entry_ids[a:b]
            used = ids[ids >= 0]
            if used.size and not _has_entries(tbl, used, chunk=step):
                raise RuntimeError(
                    "near-field reconstruction layout references missing data"
                    if lev == 0
                    else (
                        "near-field levels disagree on reconstruction layout "
                        "availability"
                    )
                )

    t0, n_lev = table_levels[0], len(table_levels)
    table_data = np.zeros((n_lev, n_layout), dtype=table_value_dtype)
    mode_nmlz = np.zeros(
        (n_lev, len(t0.mode_normalizers)), dtype=t0.mode_normalizers.dtype
    )
    ext_nmlz = np.zeros(
        (n_lev, len(t0.kernel_exterior_normalizers)),
        dtype=t0.kernel_exterior_normalizers.dtype,
    )
    for lev, tbl in enumerate(table_levels):
        for a, b in windows:
            ids = layout_entry_ids[a:b]
            mask = ids >= 0
            used = ids[mask]
            if not used.size:
                continue
            vals = (
                tbl.get_entry_data_for_full_indices(used)
                if hasattr(tbl, "get_entry_data_for_full_indices")
                else tbl.data[used]
            )
            table_data[lev, a:b][mask] = vals * np.asarray(
                layout_entry_scales[a:b][mask], dtype=table_value_dtype
            )
        mode_nmlz[lev] = tbl.mode_normalizers
        ext_nmlz[lev] = tbl.kernel_exterior_normalizers
    return table_data, mode_nmlz, ext_nmlz


def _table_data_fingerprint(arr, sample_bytes=4096) -> tuple:
    """Cheap content fingerprint of a table array, for cache keys."""
    narr = np.asarray(arr)
    nbytes = int(narr.nbytes)
    if nbytes == 0:
        return (str(narr.dtype), tuple(int(s) for s in narr.shape), 0, "")
    raw = narr.view(np.uint8).reshape(-1)
    sample = (
        bytes(raw)
        if nbytes <= 2 * sample_bytes
        else bytes(raw[:sample_bytes]) + bytes(raw[-sample_bytes:])
    )
    return (
        str(narr.dtype),
        tuple(int(s) for s in narr.shape),
        nbytes,
        hashlib.sha256(sample).hexdigest(),
    )


def _require_canonical_entries_across_levels(table_levels, kept_entry_ids):
    if len(kept_entry_ids) == 0:
        raise RuntimeError("near-field table contains no canonical entries")
    if not _has_entries(table_levels[0], kept_entry_ids):
        raise RuntimeError(
            "near-field table is missing finite values for canonical entries"
        )
    for tbl in table_levels[1:]:
        if not _has_entries(tbl, kept_entry_ids):
            raise RuntimeError(
                "near-field levels disagree on canonical entry availability"
            )


def _prepare_from_entry_map(table_levels, entry_map, table_value_dtype):
    """The List 1 payload of reduced tables whose symmetry has an orbit structure."""
    kept = entry_map.stored_ids
    _require_canonical_entries_across_levels(table_levels, kept)
    recon = _build_scalar_arithmetic_orbit_reconstruction(table_levels[0])
    if recon is None:
        recon = {
            "kind": "dense",
            "metadata_bytes": int(kept.nbytes),
            "entry_map": entry_map,
        }
        layout_ids = np.asarray(kept, dtype=np.int64)
        layout_scales = np.ones(len(layout_ids), dtype=np.int8)
    else:
        layout_ids = np.asarray(recon["layout_entry_ids"], dtype=np.int64)
        layout_scales = np.asarray(recon["layout_entry_scales"])
    td, mn, en = _pack_level_tables(
        table_levels, layout_ids, layout_scales, table_value_dtype
    )
    return (
        td,
        mn,
        en,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=table_value_dtype),
        recon,
    )


def _prepare_table_data_and_entry_map(table_levels):
    """Combine per-level near-field tables into flat host arrays."""
    if not table_levels:
        raise ValueError("table_levels cannot be empty")
    t0 = table_levels[0]
    n_full = (
        int(t0.n_cases * t0.n_pairs)
        if hasattr(t0, "n_cases") and hasattr(t0, "n_pairs")
        else len(t0.data)
    )
    reduced = [
        bool(getattr(t, "table_data_is_symmetry_reduced", False))
        for t in table_levels
    ]
    if any(f != reduced[0] for f in reduced[1:]):
        raise RuntimeError(
            "mixed full/reduced near-field table storage across levels"
        )

    if hasattr(t0, "dtype"):
        val_dtype = np.dtype(t0.dtype)
    elif hasattr(t0, "get_reduced_table_data"):
        val_dtype = np.asarray(t0.get_reduced_table_data()[1]).dtype
    else:
        val_dtype = np.asarray(t0.data).dtype

    if reduced[0]:
        fast = _build_fast_scalar_arithmetic_orbit_reconstruction(t0)
        if fast is not None:
            td, mn, en = _pack_level_tables(
                table_levels,
                np.asarray(fast["layout_entry_ids"], dtype=np.int64),
                np.asarray(fast["layout_entry_scales"]),
                val_dtype,
            )
            return (
                td,
                mn,
                en,
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=val_dtype),
                fast,
            )

        entry_map = reduced_entry_map(t0)
        if entry_map is not None:
            return _prepare_from_entry_map(table_levels, entry_map, val_dtype)

        table_entry_scales = np.ones(n_full, dtype=val_dtype)
        orbit_info = (
            t0._get_orbit_canonical_info()
            if hasattr(t0, "_get_orbit_canonical_info")
            else None
        )
        if orbit_info is not None and "canonical_entry_ids" in orbit_info:
            c_ids = np.asarray(orbit_info["canonical_entry_ids"], dtype=np.int64)
            kept = np.asarray(orbit_info["entry_ids"], dtype=np.int64)
            _require_canonical_entries_across_levels(table_levels, kept)
            compact = np.full(n_full, -1, dtype=np.int32)
            compact[kept] = np.arange(len(kept), dtype=np.int32)
            table_entry_ids = compact[c_ids]
            if "canonical_scales" in orbit_info:
                table_entry_scales = np.asarray(
                    orbit_info["canonical_scales"], dtype=val_dtype
                )
        else:
            if hasattr(t0, "get_reduced_table_data"):
                kept = np.asarray(t0.get_reduced_table_data()[0], dtype=np.int64)
                fmask = None
            else:
                fmask = np.isfinite(t0.data)
                kept = np.flatnonzero(fmask).astype(np.int64)
            for tbl in table_levels[1:]:
                ok = (
                    np.array_equal(tbl.get_reduced_table_data()[0], kept)
                    if hasattr(tbl, "get_reduced_table_data")
                    else np.array_equal(np.isfinite(tbl.data), fmask)
                )
                if not ok:
                    raise RuntimeError(
                        "near-field levels disagree on symmetry-reduced entry ids"
                    )
            if len(kept) == 0:
                raise RuntimeError("near-field table contains no finite entries")
            table_entry_ids = np.full(n_full, -1, dtype=np.int32)
            table_entry_ids[kept] = np.arange(len(kept), dtype=np.int32)
    else:
        for tbl in table_levels:
            if not np.all(np.isfinite(tbl.data)):
                raise RuntimeError(
                    "full near-field table contains non-finite entries"
                )
        kept = np.arange(n_full, dtype=np.int64)
        table_entry_ids = np.arange(n_full, dtype=np.int32)
        table_entry_scales = np.ones(n_full, dtype=val_dtype)

    recon = _build_scalar_arithmetic_orbit_reconstruction(
        t0, table_entry_ids, table_entry_scales
    )
    if recon is None:
        recon = {
            "kind": "dense",
            "metadata_bytes": int(
                table_entry_ids.nbytes + table_entry_scales.nbytes
            ),
        }
    layout_ids = np.asarray(recon.get("layout_entry_ids", kept), dtype=np.int64)
    raw_scales = recon.get("layout_entry_scales")
    layout_scales = (
        np.ones(len(layout_ids), dtype=val_dtype)
        if raw_scales is None
        else np.asarray(raw_scales, dtype=val_dtype)
    )
    if layout_scales.shape != layout_ids.shape:
        raise RuntimeError(
            "reconstruction layout entry scales have incompatible shape"
        )
    td, mn, en = _pack_level_tables(
        table_levels, layout_ids, layout_scales, val_dtype
    )
    return td, mn, en, table_entry_ids, table_entry_scales, recon


def _normalize_table_list(
    near_field_table: NearFieldInteractionTable
    | Sequence[NearFieldInteractionTable],
) -> list[NearFieldInteractionTable]:
    if isinstance(near_field_table, NearFieldInteractionTable):
        return [near_field_table]
    tables = list(near_field_table)
    if not tables:
        raise ValueError("near_field_table cannot be empty")
    for tbl in tables:
        if not isinstance(tbl, NearFieldInteractionTable):
            raise TypeError(
                "near_field_table entries must be NearFieldInteractionTable "
                f"instances, got {type(tbl).__name__}"
            )
    return tables


def _unpack_raw_orbit_matrices(
    tables: list[NearFieldInteractionTable], eval_dtype: np.dtype
):
    """Unpack canonical-orbit matrices from *tables* into host arrays."""
    from volumential.tables.list1 import build_grouped_orbit_matrices

    t0 = tables[0]
    nums = {int(c) for vec in t0.interaction_case_vecs for c in vec}
    lo, hi = min(nums), max(nums)
    td, mn, en, eids, escales, recon = _prepare_table_data_and_entry_map(tables)
    td = td.astype(eval_dtype, copy=False)
    mn = mn.astype(eval_dtype, copy=False)
    en = en.astype(eval_dtype, copy=False)

    sym_maps = None
    if recon["kind"] == "dense":
        raw_sym = t0._get_online_symmetry_maps()
        mcs = raw_sym.get("mode_case_scale")
        mcs = (
            np.ones((t0.n_q_points, t0.n_cases), dtype=eval_dtype)
            if mcs is None
            else mcs.astype(eval_dtype, copy=False)
        )
        escales = escales.astype(eval_dtype, copy=False)
        sym_maps = {
            "mode_qpoint_map": np.asarray(
                raw_sym["mode_qpoint_map"], dtype=np.int32
            ),
            "mode_case_map": np.asarray(raw_sym["mode_case_map"], dtype=np.int32),
            "mode_case_scale": np.asarray(mcs, dtype=eval_dtype),
        }

    return build_grouped_orbit_matrices(
        table0=t0,
        table_data_combined=td,
        mode_nmlz_combined=mn,
        exterior_mode_nmlz_combined=en,
        reconstruction_info=recon,
        table_entry_ids=eids,
        table_entry_scales=escales,
        symmetry_maps=sym_maps,
        base=hi - lo + 1,
        shift=-lo,
    )


def _extract_table_kernel_provenance(
    table: NearFieldInteractionTable,
) -> tuple[str | None, dict[str, complex]]:
    """Extract ``(kernel_family, param_dict)`` provenance from *table*."""
    family: str | None = None
    params: dict[str, complex] = {}
    raw_params = getattr(table, "_table_kernel_parameters", None)
    if isinstance(raw_params, Mapping):
        for k, v in raw_params.items():
            params[str(k)] = complex(v)
    kfunc = getattr(table, "kernel_func", None)
    if kfunc is not None and isinstance(
        getattr(kfunc, "_parameter_values", None), Mapping
    ):
        for k, v in kfunc._parameter_values.items():
            params.setdefault(str(k), complex(v))

    sknl = getattr(table, "integral_knl", None)
    if sknl is None and kfunc is not None:
        sknl = getattr(kfunc, "_sumpy_knl", None)
    if sknl is not None:
        cname = type(sknl).__name__
        family = cname[:-6] if cname.endswith("Kernel") else cname

    if family is None:
        raw_tag = getattr(table, "_table_cache_request_kernel_type", None)
        if isinstance(raw_tag, str):
            family = {
                "laplace": "Laplace",
                "helmholtz": "Helmholtz",
                "yukawa": "Yukawa",
                "biharmonic": "Biharmonic",
                "stokeslet": "Stokeslet",
            }.get(raw_tag.strip().lower())
    return family, params


def fractional_cell_constant_table(
    dim, s, source_box_extent, *, integration_order=24
):
    """Build the integral fractional-Laplacian table for cell-center constants."""
    from volumential.kernels.free_space import (
        FractionalLaplacianExterior,
        FractionalLaplacianKernel,
        fractional_laplacian_constant,
    )

    config = FractionalLaplacianExterior(s)
    if dim not in (1, 2, 3):
        raise ValueError("fractional cell tables require dimension 1, 2, or 3")
    if not np.isfinite(source_box_extent) or source_box_extent <= 0:
        raise ValueError("source box extent must be positive and finite")
    if not isinstance(integration_order, int) or integration_order < 2:
        raise ValueError("integration_order must be an integer of at least 2")

    constant = fractional_laplacian_constant(dim, s)
    power = -(dim + 2 * s) / 2
    kernel = FractionalLaplacianKernel(dim, s)
    table = NearFieldInteractionTable(
        1,
        dim=dim,
        sumpy_kernel=kernel,
        source_box_extent=source_box_extent,
        precomputed_q_points=np.full((1, dim), source_box_extent / 2.0),
        progress_bar=False,
    )
    nodes, weights = np.polynomial.legendre.leggauss(integration_order)
    coords = np.stack(
        np.meshgrid(*[(nodes + 1) / 2] * dim, indexing="ij"), axis=-1
    ).reshape(-1, dim)
    qw = np.prod(np.meshgrid(*[weights / 2] * dim, indexing="ij"), axis=0).ravel()
    data = np.zeros(table.n_cases)
    pref = -constant * source_box_extent ** (-2 * s)
    for case, vec in enumerate(table.interaction_case_vecs):
        if any(vec):
            target = 0.5 + np.asarray(vec) / 4.0
            data[case] = pref * (
                qw @ (np.sum((target - coords) ** 2, axis=1) ** power)
            )
    table.data = data
    table.mode_normalizers[:] = source_box_extent**dim
    table.build_kernel_exterior_normalizer_table(config=config)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    table.is_built = True
    return table
