# SPDX-License-Identifier: MIT
"""List 1 payloads read from symmetry-reduced tables, and chunked cache payloads.

The List 1 evaluator multiplies by one dense block per case orbit and level;
everything else it needs from a symmetry-reduced table is where the value of
an entry is stored and with which sign.  These tests hold the payload that
prepares those blocks, read through the closed-form orbit maps a window of
rows at a time, to the payload of the release before it (the oracle module
``_list1_payload_reference``, a verbatim copy that forms per-entry arrays over
the whole table), bit for bit, for every kind of symmetry group, value dtype
and evaluation dtype; they check that no whole-table map is formed and that
the result does not depend on the window.  The cache tests hold a payload
larger than SQLite's value limit to being stored in chunks and read back
unchanged, and an existing cache to working as before.
"""

from __future__ import annotations

import hashlib
import sqlite3

import numpy as np
import pytest

from volumential.fmm._base import NearFieldPayloadCacheMixin
from volumential.tables import cache as cache_mod, list1, orbits
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import (
    NearFieldInteractionTable,
    _pack_level_tables,
    _prepare_table_data_and_entry_map,
    _unpack_raw_orbit_matrices,
)


try:
    import _list1_payload_reference as oracle
except ImportError:
    from test import _list1_payload_reference as oracle


FULL = pytest.mark.full_accuracy


# {{{ helpers


def _kernel(dim, kind):
    """The sumpy kernel and symmetry direction of a kind of symmetry group."""
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        DirectionalSourceDerivative,
        LaplaceKernel,
    )

    from volumential.kernels.free_space import stokes_stress, stokes_velocity

    base = LaplaceKernel(dim)
    directions = {
        "directional-axis": [1.0] + [0.0] * (dim - 1),
        "directional-diagonal": [1.0] * dim,
        "directional-unequal": [1.0, -2.0] if dim == 2 else [1.0, -2.0, 3.0],
    }
    if kind == "scalar":
        return base, None
    if kind in ("target-dx", "target-dy", "target-dz"):
        return AxisTargetDerivative("xyz".index(kind[-1]), base), None
    if kind == "target-dx-source-dy":
        return AxisTargetDerivative(0, AxisSourceDerivative(1, base)), None
    if kind == "tensor-01":
        return stokes_velocity(dim, 0, 1), None
    if kind == "tensor-00":
        return stokes_velocity(dim, 0, 0), None
    if kind == "tensor-stress-012":
        return stokes_stress(dim, 0, 1, 2), None
    if kind in directions:
        return (DirectionalSourceDerivative(base, dir_vec_name="d"),
                directions[kind])
    raise ValueError(kind)


KINDS = {
    2: ("scalar", "target-dx", "target-dy", "target-dx-source-dy", "tensor-01",
        "tensor-00", "directional-axis", "directional-diagonal",
        "directional-unequal"),
    3: ("scalar", "target-dx", "target-dz", "target-dx-source-dy", "tensor-01",
        "tensor-00", "tensor-stress-012", "directional-axis",
        "directional-diagonal", "directional-unequal"),
}


def _values(rng, n, dtype):
    """Random values with planted signed zeros (in each component)."""
    vals = rng.standard_normal(n)
    if np.dtype(dtype).kind == "c":
        vals = (vals + 1j * rng.standard_normal(n)).astype(dtype)
        k = max(1, n // 16)
        pick = rng.permutation(n)
        vals.real[pick[:k]] = -0.0
        vals.imag[pick[k:2 * k]] = -0.0
        vals.real[pick[2 * k:3 * k]] = 0.0
        return vals
    vals = vals.astype(dtype)
    k = max(1, n // 16)
    pick = rng.permutation(n)
    vals[pick[:k]] = -0.0
    vals[pick[k:2 * k]] = 0.0
    return vals


def _reduced_table(dim, q, kind, dtype=np.float64, seed=0):
    """A table of *kind* storing random values at its orbit representatives."""
    knl, direction = _kernel(dim, kind)
    table = NearFieldInteractionTable(
        quad_order=q, dim=dim, sumpy_kernel=knl, derive_kernel_func=False,
        symmetry_source_direction=direction, dtype=dtype, progress_bar=False)
    rng = np.random.default_rng(seed)
    ids = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    table.set_reduced_table_data(ids, _values(rng, ids.size, dtype))
    table.mode_normalizers[:] = _values(rng, table.n_q_points, dtype)
    table.kernel_exterior_normalizers[:] = _values(rng, table.n_q_points, dtype)
    table.is_built = True
    return table


def _levels(dim, q, kind, dtype=np.float64):
    return [_reduced_table(dim, q, kind, dtype, seed=s) for s in (1, 2)]


def _same(a, b):
    """Bitwise equality, signed zeros and dtype included."""
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _payload(prepare, tables, eval_dtype):
    """Unpack inputs of a wrangler payload, as the wrangler prepares them."""
    td, _, _, ids, scales, recon = prepare(tables)
    eval_dtype = np.dtype(eval_dtype)
    if td.dtype != eval_dtype:
        td = td.astype(eval_dtype)
    maps = None
    if recon["kind"] == "dense":
        raw = tables[0]._get_online_symmetry_maps()
        if scales.dtype != eval_dtype:
            scales = scales.astype(eval_dtype)
        maps = {
            "mode_qpoint_map": np.asarray(raw["mode_qpoint_map"], dtype=np.int32),
            "mode_case_map": np.asarray(raw["mode_case_map"], dtype=np.int32),
            "mode_case_scale": np.asarray(raw["mode_case_scale"], dtype=eval_dtype),
        }
    return td, ids, scales, recon, maps


def _singles(unpack, tables, eval_dtype, prepare):
    td, ids, scales, recon, maps = _payload(prepare, tables, eval_dtype)
    meta = list1.build_grouped_orbit_metadata(tables[0], len(tables), 1, 0)
    return [unpack(td, meta, lev, oid, recon, ids, scales, maps)
            for lev in range(len(tables)) for oid in range(meta.n_orbits)]


def _assert_payload_equals_oracle(tables, eval_dtype):
    new = _prepare_table_data_and_entry_map(tables)
    old = oracle._prepare_table_data_and_entry_map(tables)
    for k in range(3):
        assert _same(new[k], old[k]), k
    # no per-entry arrays over the whole table
    assert new[3].size == 0
    assert new[4].size == 0
    new_recon, old_recon = new[5], old[5]
    assert new_recon["kind"] == old_recon["kind"]
    for key, value in old_recon.items():
        if isinstance(value, np.ndarray):
            assert _same(new_recon[key], value), key
        elif key != "metadata_bytes" or old_recon["kind"] != "dense":
            assert new_recon[key] == value, key

    new_blocks = _unpack_raw_orbit_matrices(tables, np.dtype(eval_dtype))
    old_blocks = oracle._unpack_raw_orbit_matrices(tables, np.dtype(eval_dtype))
    for field in ("canonical_matrices", "case_to_orbit", "case_fwd_perm",
                  "case_inv_perm", "case_sign", "mode_nmlz",
                  "exterior_mode_nmlz", "case_indices", "canon_cases"):
        assert _same(getattr(new_blocks, field), getattr(old_blocks, field)), field

    new_singles = _singles(list1.unpack_single_orbit_matrix, tables, eval_dtype,
                           _prepare_table_data_and_entry_map)
    old_singles = _singles(oracle.unpack_single_orbit_matrix, tables, eval_dtype,
                           oracle._prepare_table_data_and_entry_map)
    assert all(_same(a, b) for a, b in zip(new_singles, old_singles, strict=True))

# }}}


# {{{ payloads against the release before, bit for bit


@pytest.mark.parametrize(("dim", "q", "kind", "dtype", "eval_dtype"), [
    (2, 3, "scalar", np.float64, np.float64),
    (2, 3, "target-dx", np.float64, np.float64),
    (2, 3, "target-dx", np.complex128, np.complex128),
    (2, 3, "target-dx", np.float64, np.float32),
    (2, 2, "tensor-01", np.float64, np.float64),
    (2, 2, "tensor-01", np.complex128, np.complex64),
    (2, 3, "directional-diagonal", np.float64, np.float64),
    (3, 2, "target-dx", np.float64, np.float64),
    (3, 2, "tensor-stress-012", np.float64, np.float64),
])
def test_payloads_equal_the_release_before(dim, q, kind, dtype, eval_dtype):
    _assert_payload_equals_oracle(_levels(dim, q, kind, dtype), eval_dtype)


@FULL
@pytest.mark.parametrize(("dim", "q", "kind"), [
    (dim, q, kind)
    for dim, orders in ((2, range(1, 7)), (3, range(1, 4)))
    for q in orders for kind in KINDS[dim]])
def test_payloads_equal_the_release_before_for_every_kind(dim, q, kind):
    _assert_payload_equals_oracle(_levels(dim, q, kind), np.float64)
    if q <= 3:
        _assert_payload_equals_oracle(_levels(dim, q, kind, np.complex128),
                                      np.complex64)


def test_payloads_form_no_whole_table_map(monkeypatch):
    def refuse(self):
        raise AssertionError("a whole-table orbit map was formed")

    monkeypatch.setattr(NearFieldInteractionTable, "_get_orbit_canonical_info",
                        refuse)
    for dim, q, kind in ((3, 3, "target-dx"), (2, 3, "tensor-01"),
                         (3, 2, "tensor-00")):
        tables = _levels(dim, q, kind)
        td, _, _, ids, scales, recon = _prepare_table_data_and_entry_map(tables)
        assert ids.size == 0
        assert scales.size == 0
        assert td.shape[1] < tables[0].n_cases * tables[0].n_pairs
        blocks = _unpack_raw_orbit_matrices(tables, np.dtype(np.float64))
        assert blocks.canonical_matrices.shape[:2] == (2, blocks.n_orbits)
        cache = NearFieldPayloadCacheMixin()
        cache._init_nearfield_caches()
        payload = cache._get_cached_nearfield_payload(
            "k", None, tables[0], tables, np.dtype(np.float64))
        assert _same(payload["unpack_orbit_matrix"](1, 0),
                     blocks.canonical_matrices[1, 0])
        assert recon["kind"] != "scalar-arithmetic-orbit"


@pytest.mark.parametrize(("dim", "q", "kind"), [
    (3, 2, "target-dx"), (2, 4, "tensor-01"), (2, 3, "scalar")])
def test_payloads_do_not_depend_on_the_window(dim, q, kind):
    tables = _levels(dim, q, kind)
    table0 = tables[0]
    td, _, _, _, _, recon = _prepare_table_data_and_entry_map(tables)
    if recon["kind"] != "scalar-arithmetic-orbit":
        for window in (1, 997):
            small = orbits._build_arithmetic_orbit_reconstruction(
                table0, window=window)
            if small is None:
                assert recon["kind"] == "dense"
                break
            for key in ("layout_entry_ids", "layout_entry_scales"):
                assert _same(small[key], recon[key]), (window, key)
            assert (small["sign_convention_conflict_count"]
                    == recon["sign_convention_conflict_count"])

    ids = np.asarray(
        recon.get("layout_entry_ids", recon.get("entry_map") and
                  recon["entry_map"].stored_ids), dtype=np.int64)
    scales = np.asarray(recon.get("layout_entry_scales", np.ones(ids.size)),
                        dtype=table0.dtype)
    for chunk in (1, 5, 997):
        packed = _pack_level_tables(tables, ids, scales, table0.dtype, chunk=chunk)
        assert _same(packed[0], td)

    meta = list1.build_grouped_orbit_metadata(table0, 2, 1, 0)
    if recon["kind"] == "dense":
        _, _, sc, rc, maps = _payload(_prepare_table_data_and_entry_map, tables,
                                      np.float64)
        assert maps is not None
        whole = list1._unpack_dense_canonical_matrices(
            td, meta.canon_cases, np.empty(0, np.int32), sc, maps,
            table0.n_q_points, entry_map=rc["entry_map"])
        for window in (1, 997):
            part = list1._unpack_dense_canonical_matrices(
                td, meta.canon_cases, np.empty(0, np.int32), sc, maps,
                table0.n_q_points, entry_map=rc["entry_map"], window=window)
            assert _same(part, whole)
    else:
        whole = list1._unpack_arithmetic_canonical_matrices(
            td, meta.canon_cases, recon, table0.quad_order, table0.dim)
        for window in (1, 997):
            part = list1._unpack_arithmetic_canonical_matrices(
                td, meta.canon_cases, recon, table0.quad_order, table0.dim,
                window=window)
            assert _same(part, whole)


@pytest.mark.parametrize(("dim", "q", "kinds"), [
    (2, 3, KINDS[2]),
    (3, 2, ("scalar", "target-dx", "target-dx-source-dy", "tensor-stress-012")),
    pytest.param(3, 2, KINDS[3], marks=FULL),
    pytest.param(3, 3, KINDS[3], marks=FULL),
])
def test_the_row_fold_equals_the_fold_of_the_ids(dim, q, kinds):
    for kind in kinds:
        knl, direction = _kernel(dim, kind)
        table = NearFieldInteractionTable(
            quad_order=q, dim=dim, sumpy_kernel=knl, derive_kernel_func=False,
            symmetry_source_direction=direction, progress_bar=False)
        structure = orbits.build_orbit_structure(table)
        if structure is None:
            continue
        n_q, n_pairs = table.n_q_points, table.n_pairs
        for case_id in range(table.n_cases):
            for s0, s1 in ((0, n_q), (1, min(n_q, 3))):
                ids = np.arange(case_id * n_pairs + s0 * n_q,
                                case_id * n_pairs + s1 * n_q, dtype=np.int64)
                rep, sign = orbits._fold_case_rows(structure, case_id, s0, s1)
                want = orbits.canonicalize_entries(structure, ids)
                assert _same(rep, want[0]), (kind, case_id, s0)
                assert _same(sign, want[1]), (kind, case_id, s0)


def test_distinct_counts_equal_numpy_unique():
    rng = np.random.default_rng(5)
    cases = [np.arange(0), np.arange(1), np.arange(10, 40, 3),
             rng.integers(0, 50, 1000), np.sort(rng.integers(0, 50, 1000)),
             np.full(17, 4)]
    for ids in cases:
        for chunk in (1, 7, 1 << 20):
            assert (orbits._distinct_count(ids.astype(np.int64), chunk=chunk)
                    == len(np.unique(ids)))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128, np.float32])
def test_packing_casts_narrow_signs_as_a_whole_cast_would(dtype):
    tables = _levels(2, 3, "target-dx", dtype)
    ids, _ = tables[0].get_reduced_table_data()
    rng = np.random.default_rng(9)
    layout = np.where(rng.random(ids.size) < 0.1, -1, ids).astype(np.int64)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), ids.size)
    narrow = _pack_level_tables(tables, layout, signs, np.dtype(dtype), chunk=7)
    wide = _pack_level_tables(tables, layout, signs.astype(dtype), np.dtype(dtype))
    assert all(_same(a, b) for a, b in zip(narrow, wide, strict=True))


def test_reduced_entry_map_reads_every_entry_as_the_unfold():
    table = _reduced_table(3, 2, "target-dx")
    emap = orbits.reduced_entry_map(table)
    assert emap is not None
    stored, values = table.get_reduced_table_data()
    assert np.array_equal(emap.stored_ids, stored)
    ids = np.arange(emap.n_full_entries, dtype=np.int64)
    pos, sign = emap.positions_and_signs(ids)
    full = orbits.unfold_reduced_entries(emap.structure, stored, values)
    assert _same(sign.astype(values.dtype) * values[pos], full)
    assert orbits.reduced_entry_map(NearFieldInteractionTable(
        quad_order=2, dim=3, progress_bar=False)) is None

# }}}


# {{{ whole tables at high order


@FULL
@pytest.mark.parametrize(("kernel_type", "q"), [("Laplace-Dx", 12),
                                                 ("Laplace", 16)])
def test_whole_tables_give_their_list1_blocks_without_whole_table_maps(
        monkeypatch, kernel_type, q):
    # every List 1 block entry is the table's value at that entry, read
    # independently by the closed-form unfold, except the sign at entries an
    # odd-character transform fixes (their value is zero up to rounding)
    from volumential.tables.identity import build_identity_table

    def refuse(self):
        raise AssertionError("a whole-table orbit map was formed")

    monkeypatch.setattr(NearFieldInteractionTable, "_get_orbit_canonical_info",
                        refuse)
    table, _ = build_identity_table(3, kernel_type, q)
    blocks = _unpack_raw_orbit_matrices([table], np.dtype(np.float64))
    structure = table._get_orbit_structure()
    assert structure is not None
    stored, values = table.get_reduced_table_data()
    order = np.argsort(stored)
    stored, values = stored[order], values[order]
    rmaps = table._get_orbit_reconstruction_maps()
    n_q, n_pairs = table.n_q_points, table.n_pairs
    pairs = np.arange(n_pairs, dtype=np.int64)
    for k, c0 in enumerate(blocks.canon_cases.tolist()):
        want = orbits.unfold_reduced_entries(
            structure, stored, values, entry_ids=c0 * n_pairs + pairs)
        got = blocks.canonical_matrices[0, k].ravel()
        odd = orbits._odd_stabilizer_mask(c0, pairs // n_q, pairs % n_q, rmaps)
        assert _same(got[~odd], want[~odd]), k
        assert np.array_equal(np.abs(got[odd]), np.abs(want[odd])), k


@FULL
def test_a_whole_gradient_table_at_order_14_registers_and_loads(tmp_path):
    from volumential.tables.identity import register_identity_table

    path = str(tmp_path / "nft.sqlite")
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        _, certificate = register_identity_table(mgr, 3, "Laplace-Dx", 14)
        payload_bytes = mgr.last_register_timings["payload_bytes"]
    assert payload_bytes > 1_000_000_000
    chunks, head = _table_rows(path)
    assert head == b"VLPCHNK1"
    assert chunks == -(-payload_bytes // cache_mod.PAYLOAD_CHUNK_BYTES)
    with NearFieldInteractionTableManager(path, root_extent=1.0, read_only=True,
                                          progress_bar=False) as mgr:
        loaded = mgr.load_saved_table(3, "Laplace-Dx", 14)
    ids, vals = loaded.get_reduced_table_data()
    assert ids.size == certificate.n_representatives
    assert np.all(np.isfinite(vals))

# }}}


# {{{ chunked cache payloads


def _table_rows(path):
    con = sqlite3.connect(path)
    try:
        names = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        chunks = (con.execute(
            "SELECT COUNT(*) FROM nearfield_cache_payload_chunks").fetchone()[0]
            if "nearfield_cache_payload_chunks" in names else None)
        blob = con.execute("SELECT payload FROM nearfield_cache").fetchone()[0]
    finally:
        con.close()
    return chunks, bytes(blob[:8])


def _arrays(table):
    ids, vals = table.get_reduced_table_data()
    return [np.asarray(ids), np.asarray(vals), np.asarray(table.mode_normalizers),
            np.asarray(table.kernel_exterior_normalizers)]


def test_payloads_above_the_value_limit_are_stored_in_chunks(tmp_path):
    path = str(tmp_path / "nft.sqlite")
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        mgr.datafile.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8192)
        table, _ = mgr.get_table(2, "Laplace", 4)
        payload_bytes = mgr.last_compute_timings["payload_bytes"]
    assert payload_bytes > 8192
    chunks, head = _table_rows(path)
    assert head == b"VLPCHNK1"
    assert chunks == -(-payload_bytes // 4096)

    for read_only in (True, False):
        with NearFieldInteractionTableManager(path, root_extent=1.0,
                                              read_only=read_only,
                                              progress_bar=False) as mgr:
            loaded = mgr.load_saved_table(2, "Laplace", 4)
            assert mgr.last_load_timings["payload_bytes"] == payload_bytes
        assert all(_same(a, b) for a, b in
                   zip(_arrays(loaded), _arrays(table), strict=True))

    # rewriting the slot below the limit leaves no chunk behind, and above
    # it again stores fresh chunks
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        mgr.get_table(2, "Laplace", 4, force_recompute=True)
    chunks, head = _table_rows(path)
    assert chunks == 0
    assert head[:4] == b"PK\x03\x04"
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        mgr.datafile.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16384)
        mgr.get_table(2, "Laplace", 4, force_recompute=True)
    chunks, head = _table_rows(path)
    assert head == b"VLPCHNK1"
    assert chunks == -(-payload_bytes // 8192)


def test_a_damaged_chunked_payload_is_rebuilt_or_refused(tmp_path):
    path = str(tmp_path / "nft.sqlite")
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        mgr.datafile.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8192)
        table, _ = mgr.get_table(2, "Laplace", 4)
    con = sqlite3.connect(path)
    con.execute("DELETE FROM nearfield_cache_payload_chunks WHERE chunk_index=1")
    con.commit()
    con.close()

    with NearFieldInteractionTableManager(path, root_extent=1.0, read_only=True,
                                          progress_bar=False) as mgr:
        with pytest.raises(KeyError, match="corrupted"):
            mgr.load_saved_table(2, "Laplace", 4)
        with pytest.raises(RuntimeError, match="read-only"):
            mgr.get_table(2, "Laplace", 4)
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        rebuilt, _ = mgr.get_table(2, "Laplace", 4)
    assert all(_same(a, b) for a, b in
               zip(_arrays(rebuilt), _arrays(table), strict=True))
    assert _table_rows(path)[0] == 0


@pytest.mark.parametrize(("field", "value"), [
    ("total_bytes", 10**20), ("total_bytes", -1), ("n_chunks", 10**20),
    ("n_chunks", 0)])
def test_a_manifest_of_an_impossible_size_is_rebuilt_or_refused(tmp_path, field,
                                                                value):
    import json

    path = str(tmp_path / "nft.sqlite")
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        mgr.datafile.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8192)
        table, _ = mgr.get_table(2, "Laplace", 4)
    con = sqlite3.connect(path)
    blob = bytes(con.execute("SELECT payload FROM nearfield_cache").fetchone()[0])
    manifest = json.loads(blob[8:])
    manifest[field] = value
    con.execute("UPDATE nearfield_cache SET payload=?",
                (blob[:8] + json.dumps(manifest).encode(),))
    con.commit()
    con.close()

    # no buffer of the stated size is allocated: the record reads as corrupt
    with NearFieldInteractionTableManager(path, root_extent=1.0, read_only=True,
                                          progress_bar=False) as mgr:
        with pytest.raises(KeyError, match="corrupted"):
            mgr.load_saved_table(2, "Laplace", 4)
        with pytest.raises(RuntimeError, match="read-only"):
            mgr.get_table(2, "Laplace", 4)
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        rebuilt, _ = mgr.get_table(2, "Laplace", 4)
    assert all(_same(a, b) for a, b in
               zip(_arrays(rebuilt), _arrays(table), strict=True))
    assert _table_rows(path)[0] == 0


@pytest.mark.parametrize("chunk_index", [0, -1])
def test_an_altered_chunk_is_refused(tmp_path, chunk_index):
    path = str(tmp_path / "nft.sqlite")
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        mgr.datafile.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8192)
        mgr.get_table(2, "Laplace", 4)
    con = sqlite3.connect(path)
    index, data = con.execute(
        "SELECT chunk_index, data FROM nearfield_cache_payload_chunks "
        "ORDER BY chunk_index").fetchall()[chunk_index]
    data = bytearray(data)
    data[len(data) // 2] ^= 0x01
    con.execute("UPDATE nearfield_cache_payload_chunks SET data=? "
                "WHERE chunk_index=?", (bytes(data), index))
    con.commit()
    con.close()
    with (NearFieldInteractionTableManager(path, root_extent=1.0, read_only=True,
                                           progress_bar=False) as mgr,
          pytest.raises(KeyError, match="corrupted")):
        mgr.load_saved_table(2, "Laplace", 4)


def test_npy_members_read_as_numpy_reads_them():
    import io

    from numpy.lib import format as npy_format

    rng = np.random.default_rng(4)
    arrays = [rng.standard_normal(7), rng.standard_normal(5).astype(">f4"),
              (rng.standard_normal(6) + 1j).astype(np.complex128),
              np.arange(12, dtype=np.int64).reshape(3, 4),
              np.asfortranarray(rng.standard_normal((3, 5))),
              np.array(["identity"]), np.array(3.5), np.empty(0),
              np.empty((0, 4), dtype=np.int32)]
    for arr in arrays:
        for version in ((1, 0), (2, 0), (3, 0)):
            buf = io.BytesIO()
            npy_format.write_array(buf, arr, version=version)
            raw = buf.getvalue()
            want = npy_format.read_array(io.BytesIO(raw), allow_pickle=False)
            got = cache_mod._read_npy_member(memoryview(raw))
            assert got.dtype == want.dtype and got.shape == want.shape
            assert got.flags.f_contiguous == want.flags.f_contiguous
            assert got.flags.writeable
            assert got.tobytes(order="A") == want.tobytes(order="A")
            with pytest.raises(ValueError):
                cache_mod._read_npy_member(memoryview(raw)[:-1] if arr.size
                                           else memoryview(raw)[:8])
    buf = io.BytesIO()
    npy_format.write_array(buf, np.array([{}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        cache_mod._read_npy_member(memoryview(buf.getvalue()))


def test_npy_members_of_zero_width_dtypes_read_as_numpy_reads_them():
    import io

    from numpy.lib import format as npy_format

    for arr in (np.empty(3, dtype="V0"), np.empty((2, 3), dtype="V0"),
                np.empty(0, dtype="V0")):
        for version in ((1, 0), (2, 0), (3, 0)):
            buf = io.BytesIO()
            npy_format.write_array(buf, arr, version=version)
            raw = buf.getvalue()
            want = npy_format.read_array(io.BytesIO(raw), allow_pickle=False)
            got = cache_mod._read_npy_member(memoryview(raw))
            assert got.dtype == want.dtype and got.shape == want.shape

    # the same members inside an archive, as a cached payload holds them
    buf = io.BytesIO()
    np.savez(buf, empty=np.empty(3, dtype="V0"), values=np.arange(4.0))
    (got,) = cache_mod.decompress_orbit_blobs([buf.getvalue()])
    with np.load(io.BytesIO(buf.getvalue())) as want:
        assert got["empty"].dtype == want["empty"].dtype
        assert got["empty"].shape == want["empty"].shape == (3,)
        assert _same(got["values"], want["values"])


def test_an_existing_cache_without_the_chunk_table_keeps_working(tmp_path):
    path = str(tmp_path / "nft.sqlite")
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        table, _ = mgr.get_table(2, "Laplace", 3)
    # an earlier release's file: the same schema version, no chunk table
    con = sqlite3.connect(path)
    con.execute("DROP TABLE nearfield_cache_payload_chunks")
    con.commit()
    con.close()
    assert _table_rows(path)[0] is None

    with NearFieldInteractionTableManager(path, root_extent=1.0, read_only=True,
                                          progress_bar=False) as mgr:
        loaded = mgr.load_saved_table(2, "Laplace", 3)
    assert all(_same(a, b) for a, b in
               zip(_arrays(loaded), _arrays(table), strict=True))
    assert _table_rows(path)[0] is None
    with NearFieldInteractionTableManager(path, root_extent=1.0,
                                          progress_bar=False) as mgr:
        loaded = mgr.load_saved_table(2, "Laplace", 3)
    assert all(_same(a, b) for a, b in
               zip(_arrays(loaded), _arrays(table), strict=True))
    assert _table_rows(path)[0] == 0


def test_chunking_leaves_the_payload_and_its_checksum_unchanged(tmp_path,
                                                                 monkeypatch):
    from volumential.tables.identity import build_identity_table

    table, certificate = build_identity_table(3, "Laplace-Dx", 2)
    blobs = {}
    original = cache_mod._serialize_table_payload

    def keep(*args, **kwargs):
        blob = original(*args, **kwargs)
        blobs["last"] = blob
        return blob

    monkeypatch.setattr(cache_mod, "_serialize_table_payload", keep)
    request = cache_mod.TableRequest.from_args(3, "Laplace-Dx", 2)
    digests = {}
    for name, chunk in (("whole", None), ("chunked", 1000)):
        if chunk is not None:
            monkeypatch.setattr(cache_mod, "PAYLOAD_CHUNK_BYTES", chunk)
        path = str(tmp_path / f"{name}.sqlite")
        with NearFieldInteractionTableManager(path, root_extent=1.0,
                                              progress_bar=False) as mgr:
            mgr.register_external_table(3, "Laplace-Dx", 2, table,
                                        provenance=certificate.as_provenance())
            record, kwargs = mgr._load_record_with_kwargs(request)
            stored = hashlib.sha256(bytes(record["payload"])).hexdigest()
            written = hashlib.sha256(blobs["last"]).hexdigest()
            loaded = mgr.load_saved_table(3, "Laplace-Dx", 2)
        digests[name] = (kwargs["external_payload_checksum"], stored == written,
                         *(hashlib.sha256(a.tobytes()).hexdigest()
                           for a in _arrays(loaded)))
    assert _table_rows(str(tmp_path / "chunked.sqlite"))[1] == b"VLPCHNK1"
    assert _table_rows(str(tmp_path / "whole.sqlite"))[1][:4] == b"PK\x03\x04"
    # the checksum is over the arrays, the record reads back as the
    # serialized bytes, and the loaded arrays are the same
    assert digests["whole"] == digests["chunked"]
    assert digests["whole"][1]

# }}}


# vim: foldmethod=marker
