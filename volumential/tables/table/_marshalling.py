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
from volumential.tables.table import _helpers as _h
from volumential.tables.table._nearfield_table import NearFieldInteractionTable


_PROVENANCE_TAGS = {
    "laplace": "Laplace", "helmholtz": "Helmholtz", "yukawa": "Yukawa",
    "biharmonic": "Biharmonic", "stokeslet": "Stokeslet",
}


def normalize_near_field_tables(target_kernels, near_field_table):
    """Normalize *near_field_table* into ``({repr(knl): [tables]}, n_tables)``."""
    if isinstance(near_field_table, (list, NearFieldInteractionTable)):
        assert len(target_kernels) == 1
        tbls = (
            near_field_table
            if isinstance(near_field_table, list) else [near_field_table]
        )
        return {repr(target_kernels[0]): tbls}, len(tbls)
    if isinstance(near_field_table, dict):
        n_tables = {}
        for knl in target_kernels:
            if (kname := repr(knl)) not in near_field_table:
                raise RuntimeError(f"Missing nearfield table for {kname}.")
            entry = near_field_table[kname]
            if isinstance(entry, NearFieldInteractionTable):
                near_field_table[kname] = [entry]
            else:
                assert isinstance(entry, list)
            n_tables[kname] = len(near_field_table[kname])
        return near_field_table, n_tables
    raise RuntimeError("Table type unrecognized.")


def validate_near_field_tables(
    target_kernels, near_field_table, n_tables, quad_order, tree
) -> tuple[float, int]:
    """Validate near-field tables against *tree*; return ``(extent, level)``."""
    root_ext = near_field_table[repr(target_kernels[0])][0].source_box_extent
    start_lev = int(np.round(np.log2(tree.root_extent / root_ext)))
    multi = not isinstance(n_tables, dict) and n_tables > 1
    for knl in target_kernels:
        tables = near_field_table[repr(knl)]
        for lev, tbl in enumerate(tables):
            assert tbl.quad_order == quad_order
            if not tbl.is_built:
                raise RuntimeError("Near field table must be built prior to use")
            t_root = tbl.source_box_extent * (2**lev)
            assert abs(root_ext - t_root) < 1e-15
            rext = tree.root_extent
            if multi and abs(int(rext / t_root) * t_root - rext) >= 1e-15:
                raise RuntimeError(
                    "Incompatible tables: root extent must divide tree root extent."
                )
        if multi and not tree.nlevels <= len(tables) + start_lev:
            raise RuntimeError(
                f"Insufficient tables for finest level {tree.nlevels}."
            )
    return root_ext, start_lev


def _has_entries(table, entry_ids, *, chunk=ORBIT_BLOCK_WINDOW_ENTRIES) -> bool:
    """Return whether *table* stores a finite value at every id of *entry_ids*."""
    ids, step = np.asarray(entry_ids), max(1, int(chunk))
    has_fn = getattr(table, "has_entry_data_for_full_indices", None)
    return all(
        bool(has_fn(ids[s : s + step])) if has_fn is not None
        else bool(np.all(np.isfinite(table.data[ids[s : s + step]])))
        for s in range(0, max(1, ids.size), step)
    )


def _pack_level_tables(
    table_levels, layout_entry_ids, layout_entry_scales, table_value_dtype,
    *, chunk=ORBIT_BLOCK_WINDOW_ENTRIES,
):
    """Verify availability across levels and stack table values + normalizers."""
    n_layout, step = len(layout_entry_ids), max(1, int(chunk))
    windows = [(s, min(n_layout, s + step)) for s in range(0, n_layout, step)]
    if not any(np.any(layout_entry_ids[a:b] >= 0) for a, b in windows):
        raise RuntimeError("near-field reconstruction layout contains no entries")
    t0, n_lev = table_levels[0], len(table_levels)
    tdata = np.zeros((n_lev, n_layout), dtype=table_value_dtype)
    mnmlz = np.zeros((n_lev, len(t0.mode_normalizers)), t0.mode_normalizers.dtype)
    enmlz = np.zeros(
        (n_lev, len(t0.kernel_exterior_normalizers)),
        t0.kernel_exterior_normalizers.dtype,
    )
    for lev, tbl in enumerate(table_levels):
        get_fn = getattr(tbl, "get_entry_data_for_full_indices", None)
        for a, b in windows:
            ids = layout_entry_ids[a:b]
            if not (used := ids[mask := ids >= 0]).size:
                continue
            if not _has_entries(tbl, used, chunk=step):
                raise RuntimeError(
                    "near-field reconstruction layout references missing data"
                    if lev == 0
                    else "near-field levels disagree on layout availability"
                )
            vals = get_fn(used) if get_fn is not None else tbl.data[used]
            tdata[lev, a:b][mask] = vals * np.asarray(
                layout_entry_scales[a:b][mask], dtype=table_value_dtype
            )
        mnmlz[lev] = tbl.mode_normalizers
        enmlz[lev] = tbl.kernel_exterior_normalizers
    return tdata, mnmlz, enmlz


def _table_data_fingerprint(arr, sample_bytes=4096) -> tuple:
    """Return a cheap content fingerprint of a table array for cache keys."""
    narr = np.asarray(arr)
    nbytes, shape = int(narr.nbytes), tuple(int(s) for s in narr.shape)
    if nbytes == 0:
        return (str(narr.dtype), shape, 0, "")
    raw = narr.view(np.uint8).reshape(-1)
    sample = (
        bytes(raw) if nbytes <= 2 * sample_bytes
        else bytes(raw[:sample_bytes]) + bytes(raw[-sample_bytes:])
    )
    return (str(narr.dtype), shape, nbytes, hashlib.sha256(sample).hexdigest())


def _require_canonical_entries_across_levels(table_levels, kept_entry_ids):
    """Assert that every level in *table_levels* has finite canonical entries."""
    if len(kept_entry_ids) == 0:
        raise RuntimeError("near-field table contains no canonical entries")
    for lev, tbl in enumerate(table_levels):
        if not _has_entries(tbl, kept_entry_ids):
            raise RuntimeError(
                "near-field table is missing finite values for canonical entries"
                if lev == 0
                else "near-field levels disagree on canonical entry availability"
            )


def _compact_map(n_full: int, kept: np.ndarray) -> np.ndarray:
    """Build ``int32`` compact-position lookup table for sorted *kept* IDs."""
    m = np.full(n_full, -1, dtype=np.int32)
    m[kept] = np.arange(len(kept), dtype=np.int32)
    return m


def _pack_empty(table_levels, ids, scales, val_dtype, recon):
    """Pack *table_levels* and return with empty dense-map arrays."""
    td, mn, en = _pack_level_tables(table_levels, ids, scales, val_dtype)
    return td, mn, en, np.empty(0, np.int32), np.empty(0, val_dtype), recon


def _prepare_table_data_and_entry_map(table_levels):
    """Combine per-level near-field tables into flat host arrays."""
    if not table_levels:
        raise ValueError("table_levels cannot be empty")
    t0 = table_levels[0]
    n_full = (
        int(t0.n_cases * t0.n_pairs)
        if hasattr(t0, "n_cases") and hasattr(t0, "n_pairs") else len(t0.data)
    )
    red = [
        bool(getattr(t, "table_data_is_symmetry_reduced", False))
        for t in table_levels
    ]
    if any(f != red[0] for f in red[1:]):
        raise RuntimeError("mixed full/reduced near-field storage across levels")
    vdt = (
        np.dtype(t0.dtype) if hasattr(t0, "dtype")
        else (
            np.asarray(t0.get_reduced_table_data()[1]).dtype
            if hasattr(t0, "get_reduced_table_data") else np.asarray(t0.data).dtype
        )
    )
    if red[0]:
        fast = _build_fast_scalar_arithmetic_orbit_reconstruction(t0)
        if fast is not None:
            return _pack_empty(
                table_levels, np.asarray(fast["layout_entry_ids"], np.int64),
                np.asarray(fast["layout_entry_scales"]), vdt, fast,
            )
        if (emap := reduced_entry_map(t0)) is not None:
            _require_canonical_entries_across_levels(table_levels, emap.stored_ids)
            if (recon := _build_scalar_arithmetic_orbit_reconstruction(t0)) is None:
                recon = {
                    "kind": "dense", "metadata_bytes": int(emap.stored_ids.nbytes),
                    "entry_map": emap,
                }
                ids = np.asarray(emap.stored_ids, np.int64)
                scales = np.ones(len(ids), np.int8)
            else:
                ids = np.asarray(recon["layout_entry_ids"], np.int64)
                scales = np.asarray(recon["layout_entry_scales"])
            return _pack_empty(table_levels, ids, scales, vdt, recon)
        escales = np.ones(n_full, dtype=vdt)
        info = (
            t0._get_orbit_canonical_info()
            if hasattr(t0, "_get_orbit_canonical_info") else None
        )
        if info is not None and "canonical_entry_ids" in info:
            kept = np.asarray(info["entry_ids"], np.int64)
            _require_canonical_entries_across_levels(table_levels, kept)
            eids = _compact_map(n_full, kept)[
                np.asarray(info["canonical_entry_ids"], np.int64)
            ]
            if "canonical_scales" in info:
                escales = np.asarray(info["canonical_scales"], dtype=vdt)
        else:
            if hasattr(t0, "get_reduced_table_data"):
                kept = np.asarray(t0.get_reduced_table_data()[0], np.int64)
                fmask = None
            else:
                fmask = np.isfinite(t0.data)
                kept = np.flatnonzero(fmask).astype(np.int64)
            for tbl in table_levels[1:]:
                ok = (
                    np.array_equal(tbl.get_reduced_table_data()[0], kept)
                    if hasattr(tbl, "get_reduced_table_data")
                    else (
                        fmask is not None
                        and np.array_equal(np.isfinite(tbl.data), fmask)
                    )
                )
                if not ok:
                    raise RuntimeError(
                        "near-field levels disagree on reduced entry ids"
                    )
            if len(kept) == 0:
                raise RuntimeError("near-field table contains no finite entries")
            eids = _compact_map(n_full, kept)
    else:
        if any(not np.all(np.isfinite(tbl.data)) for tbl in table_levels):
            raise RuntimeError("full near-field table has non-finite entries")
        kept = np.arange(n_full, dtype=np.int64)
        eids = np.arange(n_full, dtype=np.int32)
        escales = np.ones(n_full, dtype=vdt)

    recon = _build_scalar_arithmetic_orbit_reconstruction(t0, eids, escales) or {
        "kind": "dense", "metadata_bytes": int(eids.nbytes + escales.nbytes),
    }
    l_ids = np.asarray(recon.get("layout_entry_ids", kept), np.int64)
    raw_sc = recon.get("layout_entry_scales")
    l_sc = np.ones(len(l_ids), vdt) if raw_sc is None else np.asarray(raw_sc, vdt)
    if l_sc.shape != l_ids.shape:
        raise RuntimeError("reconstruction layout scales have incompatible shape")
    td, mn, en = _pack_level_tables(table_levels, l_ids, l_sc, vdt)
    return td, mn, en, eids, escales, recon


def _normalize_table_list(
    near_field_table: (
        NearFieldInteractionTable | Sequence[NearFieldInteractionTable]
    ),
) -> list[NearFieldInteractionTable]:
    """Validate and coerce one or more tables into a non-empty list."""
    if isinstance(near_field_table, NearFieldInteractionTable):
        return [near_field_table]
    if not (tables := list(near_field_table)):
        raise ValueError("near_field_table cannot be empty")
    for tbl in tables:
        if not isinstance(tbl, NearFieldInteractionTable):
            raise TypeError(
                f"Expected NearFieldInteractionTable, got {type(tbl).__name__}"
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
    td, mn, en = (a.astype(eval_dtype, copy=False) for a in (td, mn, en))
    sym_maps = None
    if recon["kind"] == "dense":
        raw = t0._get_online_symmetry_maps()
        mcs = raw.get("mode_case_scale")
        mcs = (
            np.ones((t0.n_q_points, t0.n_cases), eval_dtype)
            if mcs is None else mcs.astype(eval_dtype, copy=False)
        )
        escales = escales.astype(eval_dtype, copy=False)
        sym_maps = {
            "mode_qpoint_map": np.asarray(raw["mode_qpoint_map"], np.int32),
            "mode_case_map": np.asarray(raw["mode_case_map"], np.int32),
            "mode_case_scale": np.asarray(mcs, dtype=eval_dtype),
        }
    return build_grouped_orbit_matrices(
        table0=t0, table_data_combined=td, mode_nmlz_combined=mn,
        exterior_mode_nmlz_combined=en, reconstruction_info=recon,
        table_entry_ids=eids, table_entry_scales=escales, symmetry_maps=sym_maps,
        base=hi - lo + 1, shift=-lo,
    )


def _extract_table_kernel_provenance(
    table: NearFieldInteractionTable,
) -> tuple[str | None, dict[str, complex]]:
    """Extract ``(kernel_family, param_dict)`` provenance from *table*."""
    family: str | None = None
    params: dict[str, complex] = {}
    for src in (
        getattr(table, "_table_kernel_parameters", None),
        getattr(getattr(table, "kernel_func", None), "_parameter_values", None),
    ):
        if isinstance(src, Mapping):
            for k, v in src.items():
                params.setdefault(str(k), complex(v))
    sknl = getattr(table, "integral_knl", None) or getattr(
        getattr(table, "kernel_func", None), "_sumpy_knl", None
    )
    if sknl is not None:
        cname = type(sknl).__name__
        family = cname[:-6] if cname.endswith("Kernel") else cname
    elif isinstance(
        tag := getattr(table, "_table_cache_request_kernel_type", None), str
    ):
        family = _PROVENANCE_TAGS.get(tag.strip().lower())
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
    power = -(dim + 2 * s) / 2
    table = NearFieldInteractionTable(
        1, dim=dim, sumpy_kernel=FractionalLaplacianKernel(dim, s),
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
    pref = -fractional_laplacian_constant(dim, s) * source_box_extent ** (-2 * s)
    for case, vec in enumerate(table.interaction_case_vecs):
        if any(vec):
            tgt = 0.5 + np.asarray(vec) / 4.0
            data[case] = pref * (qw @ (np.sum((tgt - coords) ** 2, axis=1) ** power))
    table.data = data
    table.mode_normalizers[:] = source_box_extent**dim
    table.build_kernel_exterior_normalizer_table(config=config)
    table.build_method, table.is_built = _h.EXTERNAL_TABLE_BUILD_METHOD, True
    return table
