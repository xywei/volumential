# SPDX-License-Identifier: MIT
"""Wave-8d tests: atomic binary projected-table cache and parallel SQLite orbit
blob decompression.
"""

from __future__ import annotations

import io
import os
import threading
import time
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from volumential.fmm.pde_conforming._projected_cache import (
    PROJECTED_CACHE_SCHEMA_VERSION,
    ProjectedTableCache,
    ProjectedTablePayload,
    default_projected_cache_dir,
    get_or_build_projected_table,
    get_use_projected_cache,
    load_projected_table,
    make_projected_table_key,
    parallel_unpack_orbits,
    project_orbits_to_cases_parallel,
    projected_cache_enabled,
    save_projected_table,
    set_use_projected_cache,
)
from volumential.tables.cache import (
    NearFieldInteractionTableManager,
    TableRequest,
    _deserialize_table_payload,
    _serialize_table_payload,
    decompress_orbit_blobs,
)


def _rand_arr(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: Any
) -> np.ndarray:
    """Return a contiguous random float64 or complex128 array."""
    arr = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        arr = arr + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(arr, dtype=dtype)


# {{{ 1. Bit-exact cold build vs warm cache load (including Wave-8a SVD factors)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_projected_cache_bit_exact_roundtrip_with_svd_factors(
    tmp_path: Path, dtype: Any
) -> None:
    """Cold build and warm cache load match bit-for-bit (0.00e+00 max diff)."""
    rng = np.random.default_rng(8001 if dtype == np.float64 else 8002)
    t_cases = _rand_arr(rng, (27, 48, 64), dtype)
    u1 = _rand_arr(rng, (48, 12), dtype)
    v1 = _rand_arr(rng, (12, 64), dtype)
    u2 = _rand_arr(rng, (48, 7), dtype)
    v2 = _rand_arr(rng, (7, 64), dtype)
    extra_ids = np.arange(27, dtype=np.int32)
    empty_arr = np.empty((0, 4), dtype=dtype)

    svd_factors = {
        1: (u1, v1),
        "corner": {"U": u2, "V": v2, "rank": 7, "tol": 1e-12},
        "self_mask": np.array([True, False, True], dtype=bool),
    }

    is_complex = np.dtype(dtype).kind == "c"
    key = make_projected_table_key(
        "Helmholtz" if is_complex else "Laplace",
        dim=3,
        q=8,
        harm_deg=19,
        dtype=dtype,
        extra_key={
            "k": (2.5 + 0.1j) if is_complex else 0.0,
            "cases": extra_ids,
        },
    )
    cache = ProjectedTableCache(cache_dir=tmp_path)

    build_calls = 0

    def _builder() -> ProjectedTablePayload:
        nonlocal build_calls
        build_calls += 1
        return ProjectedTablePayload(
            T_cases=t_cases,
            svd_factors=svd_factors,
            extra_arrays={"case_ids": extra_ids, "empty": empty_arr},
            metadata={"order": 8, "homogeneous": True},
        )

    cold = cache.get_or_build(key, _builder)
    assert build_calls == 1
    assert cold.from_cache is False

    warm = cache.get_or_build(key, _builder)
    assert build_calls == 1  # Warm hit must not re-invoke builder
    assert warm.from_cache is True

    # Bit-exact 0.00e+00 parity across T_cases, SVD factors, and extra arrays
    assert np.array_equal(cold.T_cases, warm.T_cases)
    assert float(np.max(np.abs(cold.T_cases - warm.T_cases))) == 0.0
    assert warm.T_cases.dtype == np.dtype(dtype)
    assert warm.T_cases.flags.c_contiguous
    assert warm.T_cases.flags.writeable

    assert warm.svd_factors is not None
    assert set(warm.svd_factors.keys()) == {1, "corner", "self_mask"}
    assert isinstance(warm.svd_factors[1], tuple) and len(warm.svd_factors[1]) == 2
    assert np.array_equal(warm.svd_factors[1][0], u1)
    assert np.array_equal(warm.svd_factors[1][1], v1)
    assert np.array_equal(warm.svd_factors["corner"]["U"], u2)
    assert np.array_equal(warm.svd_factors["corner"]["V"], v2)
    assert warm.svd_factors["corner"]["rank"] == 7
    assert warm.svd_factors["corner"]["tol"] == 1e-12
    assert np.array_equal(warm.svd_factors["self_mask"], svd_factors["self_mask"])
    assert np.array_equal(warm.extra_arrays["case_ids"], extra_ids)
    assert warm.extra_arrays["empty"].shape == (0, 4)
    assert warm.metadata == {"order": 8, "homogeneous": True}

    # Verify update_svd_factors atomically updates an existing cache entry
    u3 = _rand_arr(rng, (48, 5), dtype)
    v3 = _rand_arr(rng, (5, 64), dtype)
    updated_path = cache.update_svd_factors(key, {2: (u3, v3)})
    assert updated_path is not None and updated_path.exists()
    reloaded = cache.load(key)
    assert reloaded is not None
    assert np.array_equal(reloaded.T_cases, t_cases)
    assert reloaded.svd_factors is not None
    assert list(reloaded.svd_factors.keys()) == [2]
    assert np.array_equal(reloaded.svd_factors[2][0], u3)
    assert np.array_equal(reloaded.svd_factors[2][1], v3)


def test_projected_cache_key_uniqueness_and_zero_private_paths(
    tmp_path: Path,
) -> None:
    """Every key field affects the digest and private paths are rejected/absent."""
    base = make_projected_table_key(
        "Laplace",
        dim=3,
        q=10,
        harm_deg=25,
        dtype=np.float64,
        extra_key={"a": 1, "b": -0.0},
    )
    same = make_projected_table_key(
        "Laplace",
        dim=3,
        q=10,
        harm_deg=25,
        dtype="<f8",
        extra_key={"b": 0.0, "a": 1},
    )
    assert base == same
    assert base.digest() == same.digest()
    assert base.filename() == same.filename()

    extra = {"a": 1, "b": 0.0}
    variants = [
        make_projected_table_key(
            "Helmholtz", dim=3, q=10, harm_deg=25, dtype=np.float64, extra_key=extra
        ),
        make_projected_table_key(
            "Laplace", dim=2, q=10, harm_deg=25, dtype=np.float64, extra_key=extra
        ),
        make_projected_table_key(
            "Laplace", dim=3, q=12, harm_deg=25, dtype=np.float64, extra_key=extra
        ),
        make_projected_table_key(
            "Laplace", dim=3, q=10, harm_deg=28, dtype=np.float64, extra_key=extra
        ),
        make_projected_table_key(
            "Laplace",
            dim=3,
            q=10,
            harm_deg=25,
            dtype=np.complex128,
            extra_key=extra,
        ),
        make_projected_table_key(
            "Laplace",
            dim=3,
            q=10,
            harm_deg=25,
            dtype=np.float64,
            extra_key={"a": 2, "b": 0.0},
        ),
        make_projected_table_key(
            "Laplace",
            dim=3,
            q=10,
            harm_deg=25,
            dtype=np.float64,
            extra_key=extra,
            schema_version=PROJECTED_CACHE_SCHEMA_VERSION + 1,
        ),
    ]
    digests = {base.digest()} | {v.digest() for v in variants}
    assert len(digests) == 1 + len(variants)

    # Private filesystem paths must be rejected in extra_key and metadata
    with pytest.raises(TypeError, match="PathLike"):
        make_projected_table_key(
            "Laplace",
            dim=3,
            q=6,
            harm_deg=13,
            dtype=np.float64,
            extra_key={"dir": tmp_path},
        )

    cache = ProjectedTableCache(cache_dir=tmp_path)
    arr = np.ones((4, 3, 2), dtype=np.float64)
    with pytest.raises(TypeError, match="PathLike"):
        cache.save(
            base, ProjectedTablePayload(T_cases=arr, metadata={"path": tmp_path})
        )

    # Saved cache file & filename must never embed the private tmp_path
    saved_path = cache.save(base, arr)
    assert saved_path is not None
    raw_bytes = saved_path.read_bytes()
    assert str(tmp_path).encode("utf-8") not in raw_bytes
    assert str(tmp_path) not in base.filename()

    # Sibling cache dir resolution from an SQLite cache path
    sqlite_path = tmp_path / "nft.sqlite"
    assert default_projected_cache_dir(sqlite_path) == tmp_path / "projected_tables"


# }}}


# {{{ 2. Atomic overwrite safety & corrupt-file recovery


@pytest.mark.parametrize(
    "corruption_mode",
    [
        "empty",
        "bad_magic",
        "truncated_header",
        "corrupt_json",
        "bitflip_payload",
        "trailing_garbage",
        "wrong_key_file",
    ],
)
def test_projected_cache_corrupt_file_recovery(
    tmp_path: Path, corruption_mode: str
) -> None:
    """Every corruption mode is detected, discarded, and cleanly rebuilt."""
    rng = np.random.default_rng(8101)
    ref = _rand_arr(rng, (8, 16, 20), np.float64)
    key = make_projected_table_key(
        "Laplace", dim=3, q=6, harm_deg=13, dtype=np.float64
    )
    other_key = make_projected_table_key(
        "Yukawa", dim=3, q=6, harm_deg=13, dtype=np.float64
    )

    cache = ProjectedTableCache(cache_dir=tmp_path)
    path = cache.save(key, ref)
    assert path is not None and path.exists()
    original = bytearray(path.read_bytes())

    if corruption_mode == "empty":
        path.write_bytes(b"")
    elif corruption_mode == "bad_magic":
        bad = bytearray(original)
        bad[:8] = b"BADMAGIC"
        path.write_bytes(bytes(bad))
    elif corruption_mode == "truncated_header":
        path.write_bytes(bytes(original[:60]))
    elif corruption_mode == "corrupt_json":
        bad = bytearray(original)
        bad[48:56] = b"{{{{{{{{"
        path.write_bytes(bytes(bad))
    elif corruption_mode == "bitflip_payload":
        bad = bytearray(original)
        bad[-17] ^= 0x01
        path.write_bytes(bytes(bad))
    elif corruption_mode == "trailing_garbage":
        path.write_bytes(bytes(original) + b"\x00\x01\x02")
    elif corruption_mode == "wrong_key_file":
        other_path = cache.save(other_key, ref * 2.0)
        assert other_path is not None
        path.write_bytes(other_path.read_bytes())

    # Direct load must return None (not crash) and clean up corrupt file
    assert cache.load(key) is None
    assert not path.exists()

    # get_or_build must rebuild cleanly and produce a valid warm cache entry
    rebuilds = 0

    def _rebuild() -> np.ndarray:
        nonlocal rebuilds
        rebuilds += 1
        return ref.copy()

    rebuilt = cache.get_or_build(key, _rebuild)
    assert rebuilds == 1
    assert rebuilt.from_cache is False
    assert np.array_equal(rebuilt.T_cases, ref)

    warm = cache.get_or_build(key, _rebuild)
    assert rebuilds == 1
    assert warm.from_cache is True
    assert np.array_equal(warm.T_cases, ref)


def test_projected_cache_atomic_concurrent_overwrite_safety(
    tmp_path: Path,
) -> None:
    """Concurrent writers and readers never observe torn files or stray temps."""
    key = make_projected_table_key(
        "Laplace", dim=3, q=6, harm_deg=13, dtype=np.float64
    )
    cache = ProjectedTableCache(cache_dir=tmp_path)

    # Pre-seed valid versions; every writer writes a distinct constant array so
    # any torn/mixed read would immediately fail uniformity verification.
    n_versions = 8
    versions = [
        np.full((6, 32, 32), float(v + 1), dtype=np.float64)
        for v in range(n_versions)
    ]
    valid_vals = {float(v + 1) for v in range(n_versions)}
    cache.save(key, versions[0])

    errors: list[BaseException] = []
    reads_checked = 0
    reads_lock = threading.Lock()

    def _worker(tid: int) -> None:
        nonlocal reads_checked
        try:
            for step in range(12):
                if (tid + step) % 2 == 0:
                    ver = versions[(tid + step) % n_versions]
                    cache.save(key, ver)
                else:
                    loaded = cache.load(key)
                    if loaded is not None:
                        arr = loaded.T_cases
                        val = arr.flat[0]
                        assert np.all(arr == val), "Detected torn/mixed read!"
                        assert val in valid_vals
                        with reads_lock:
                            reads_checked += 1
        except BaseException as exc:  # pragma: no cover - asserted empty below
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent cache errors: {errors!r}"
    assert reads_checked > 0
    # Zero leftover .tmp files
    assert list(tmp_path.glob("*.tmp")) == []
    final = cache.load(key)
    assert final is not None
    assert np.all(final.T_cases == final.T_cases.flat[0])


# }}}


# {{{ 3. use_projected_cache toggle (clean & thread-safe)


def test_use_projected_cache_toggle_and_thread_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``use_projected_cache=False`` completely bypasses disk reads/writes."""
    key = make_projected_table_key(
        "Laplace", dim=3, q=4, harm_deg=7, dtype=np.float64
    )
    arr1 = np.full((3, 8, 8), 1.25, dtype=np.float64)
    arr2 = np.full((3, 8, 8), 2.50, dtype=np.float64)

    # Instance toggle False: never writes to disk
    disabled_cache = ProjectedTableCache(
        cache_dir=tmp_path, use_projected_cache=False
    )
    calls = 0

    def _build_1() -> np.ndarray:
        nonlocal calls
        calls += 1
        return arr1

    p1 = disabled_cache.get_or_build(key, _build_1)
    p2 = disabled_cache.get_or_build(key, _build_1)
    assert calls == 2
    assert p1.from_cache is False and p2.from_cache is False
    assert list(tmp_path.glob("*.vpt")) == []

    # Save via convenience helper, then bypass with per-call override
    save_projected_table(key, arr1, cache_dir=tmp_path)
    assert load_projected_table(key, cache_dir=tmp_path) is not None
    bypassed = get_or_build_projected_table(
        key, lambda: arr2, cache_dir=tmp_path, use_projected_cache=False
    )
    assert bypassed.from_cache is False
    assert np.array_equal(bypassed.T_cases, arr2)
    # Original cached entry on disk remains intact
    still_cached = load_projected_table(key, cache_dir=tmp_path)
    assert still_cached is not None and np.array_equal(still_cached.T_cases, arr1)

    # Context manager + env var toggle
    set_use_projected_cache(None)
    monkeypatch.setenv("VOLUMENTIAL_USE_PROJECTED_CACHE", "0")
    assert get_use_projected_cache() is False
    with projected_cache_enabled(True):
        assert get_use_projected_cache() is True
    assert get_use_projected_cache() is False
    monkeypatch.delenv("VOLUMENTIAL_USE_PROJECTED_CACHE", raising=False)
    assert get_use_projected_cache() is True

    # Thread-safe property mutation on a shared cache instance
    shared_cache = ProjectedTableCache(cache_dir=tmp_path, use_projected_cache=True)
    toggle_errors: list[BaseException] = []

    def _toggle_worker(flag: bool) -> None:
        try:
            for _ in range(50):
                shared_cache.use_projected_cache = flag
                _ = shared_cache.use_projected_cache
        except BaseException as exc:  # pragma: no cover
            toggle_errors.append(exc)

    t_a = threading.Thread(target=_toggle_worker, args=(True,))
    t_b = threading.Thread(target=_toggle_worker, args=(False,))
    t_a.start()
    t_b.start()
    t_a.join()
    t_b.join()
    assert not toggle_errors


# }}}


# {{{ 4. Parallel orbit projection & warm-load vs cold-build speedup


def _make_synthetic_3d_orbit_fixture(
    *,
    n_q: int = 216,
    n_src: int = 120,
    n_tgt_h: int = 169,
    n_orbits: int = 4,
    n_cases: int = 27,
    seed: int = 8201,
) -> dict[str, Any]:
    """Create a realistic 3D canonical-orbit projection problem (q=6..8 scale)."""
    rng = np.random.default_rng(seed)
    canon_mats = [
        _rand_arr(rng, (n_q, n_q), np.float64) for _ in range(n_orbits)
    ]
    # Case 0 -> orbit 0 (self); remaining cases across orbits 1..n_orbits-1
    case_to_orbit = np.array(
        [0] + [1 + (c % (n_orbits - 1)) for c in range(n_cases - 1)],
        dtype=np.int32,
    )
    case_fwd_perm = np.stack(
        [rng.permutation(n_q).astype(np.int32) for _ in range(n_cases)], axis=0
    )
    case_sign = np.ones(n_cases, dtype=np.int8)
    orbit_meta = SimpleNamespace(
        case_to_orbit=case_to_orbit,
        case_fwd_perm=case_fwd_perm,
        case_sign=case_sign,
    )
    c_to_tbl = rng.permutation(n_q).astype(np.int64)
    v_src = _rand_arr(rng, (n_q, n_src), np.float64)
    p_h = _rand_arr(rng, (n_tgt_h, n_q), np.float64)
    s_act = _rand_arr(rng, (n_q, n_src), np.float64)
    keys_by_orbit: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for cid in range(n_cases):
        oid = int(case_to_orbit[cid])
        keys_by_orbit.setdefault((0, oid), []).append((cid, 0, cid))

    # Store canonical matrices as zlib-compressed blobs to model cold SQLite load
    orbit_blobs: dict[tuple[int, int], bytes] = {}
    for oid, mat in enumerate(canon_mats):
        buf = io.BytesIO()
        np.save(buf, mat, allow_pickle=False)
        orbit_blobs[(0, oid)] = zlib.compress(buf.getvalue(), level=1)

    def _unpack_orbit(tlev: int, oid: int) -> np.ndarray:
        raw = zlib.decompress(orbit_blobs[(tlev, oid)])
        return np.lib.format.read_array(io.BytesIO(raw), allow_pickle=False)

    return {
        "keys_by_orbit": keys_by_orbit,
        "unpack_orbit_matrix": _unpack_orbit,
        "orbit_blobs": orbit_blobs,
        "orbit_meta": orbit_meta,
        "c_to_tbl": c_to_tbl,
        "v_src": v_src,
        "p_h_base_unit": p_h,
        "p_h_base_by_lev": {},
        "is_homogeneous": True,
        "self_cids": {0},
        "tables": [SimpleNamespace(source_box_extent=1.0)],
        "s_up_unit_by_alpha": {(0, 0, 0): (s_act, s_act)},
        "s_up_lev_by_alpha": {},
        "d_alpha": (0, 0, 0),
        "d_sgn": 1.0,
        "up_pow": 2,
        "inv_scale_factor": 1.0,
        "out_dtype": np.float64,
        "n_comp_cases": n_cases,
        "n_tgt_h": n_tgt_h,
    }


def test_parallel_orbit_projection_parity_and_warm_cache_speedup(
    tmp_path: Path,
) -> None:
    """Parallel projection matches sequential 0.00e+00; warm load is < 0.3 s."""
    fx = _make_synthetic_3d_orbit_fixture(
        n_q=343, n_src=180, n_tgt_h=225, n_orbits=4, n_cases=27, seed=8202
    )
    proj_kwargs = {k: v for k, v in fx.items() if k != "orbit_blobs"}

    # 1. Parallel vs sequential orbit unpacking & projection parity
    orbit_keys = list(fx["keys_by_orbit"].keys())
    unpacked_seq = parallel_unpack_orbits(
        orbit_keys, fx["unpack_orbit_matrix"], max_workers=1
    )
    unpacked_par = parallel_unpack_orbits(
        orbit_keys, fx["unpack_orbit_matrix"], max_workers=4
    )
    assert set(unpacked_seq) == set(unpacked_par)
    for k in orbit_keys:
        assert np.array_equal(unpacked_seq[k], unpacked_par[k])

    t0_seq = time.perf_counter()
    t_cases_seq = project_orbits_to_cases_parallel(**proj_kwargs, max_workers=1)
    cold_seq_s = time.perf_counter() - t0_seq

    t_cases_par = project_orbits_to_cases_parallel(**proj_kwargs, max_workers=4)
    assert np.array_equal(t_cases_seq, t_cases_par)
    assert float(np.max(np.abs(t_cases_seq - t_cases_par))) == 0.0

    # 2. Cold build vs warm projected-table cache load speedup
    cache = ProjectedTableCache(cache_dir=tmp_path)
    key = make_projected_table_key(
        "Laplace", dim=3, q=7, harm_deg=14, dtype=np.float64
    )

    t0_cold = time.perf_counter()
    cold_payload = cache.get_or_build(
        key,
        lambda: project_orbits_to_cases_parallel(**proj_kwargs, max_workers=4),
    )
    cold_s = time.perf_counter() - t0_cold
    assert cold_payload.from_cache is False
    assert np.array_equal(cold_payload.T_cases, t_cases_seq)

    def _fail_rebuild() -> np.ndarray:
        raise AssertionError("warm cache hit must not invoke builder")

    # Measure best-of-3 warm loads (eliminating one-off OS jitter)
    warm_times: list[float] = []
    warm_payload = None
    for _ in range(3):
        t0_w = time.perf_counter()
        warm_payload = cache.get_or_build(key, _fail_rebuild)
        warm_times.append(time.perf_counter() - t0_w)

    assert warm_payload is not None
    assert warm_payload.from_cache is True
    assert np.array_equal(warm_payload.T_cases, t_cases_seq)
    assert float(np.max(np.abs(warm_payload.T_cases - t_cases_seq))) == 0.0

    best_warm_s = min(warm_times)
    assert best_warm_s < 0.3, (
        f"Warm projected cache load too slow: {best_warm_s:.3f}s"
    )
    assert best_warm_s * 2.0 < max(cold_s, cold_seq_s), (
        f"Expected warm cache load ({best_warm_s:.4f}s) to beat cold build "
        f"(cold_par={cold_s:.4f}s, cold_seq={cold_seq_s:.4f}s)"
    )


# }}}


# {{{ 5. Parallel SQLite orbit blob decompression parity & speedup


@pytest.mark.parametrize("compressed", [False, True])
def test_sqlite_payload_parallel_deserialize_parity_and_crc_check(
    compressed: bool,
) -> None:
    """``_deserialize_table_payload`` matches sequential bit-for-bit."""
    rng = np.random.default_rng(8301 if compressed else 8302)
    arrays = {
        "q_points": _rand_arr(rng, (3, 64), np.float64),
        "mode_normalizers": _rand_arr(rng, (64,), np.float64),
        "kernel_exterior_normalizers": _rand_arr(rng, (64,), np.float64),
        "interaction_case_vecs": rng.integers(-2, 3, size=(27, 3), dtype=np.int64),
        "case_indices": np.arange(27, dtype=np.int64),
        "reduced_entry_ids": np.arange(150_000, dtype=np.int64),
        "reduced_data": _rand_arr(rng, (150_000,), np.complex128),
        "build_routing": np.array(["batched"]),
    }
    blob = _serialize_table_payload(None, _payload=arrays, compressed=compressed)

    seq = _deserialize_table_payload(blob, max_workers=1)
    par = _deserialize_table_payload(blob, max_workers=4)

    assert list(seq.keys()) == list(par.keys())
    for k, expected in arrays.items():
        assert np.array_equal(seq[k], expected)
        assert np.array_equal(par[k], seq[k])

    # Flip a byte inside the compressed/stored payload -> must raise BadZipFile
    tampered = bytearray(blob)
    tampered[len(tampered) // 2] ^= 0xFF
    with pytest.raises((zipfile.BadZipFile, ValueError, EOFError)):
        _deserialize_table_payload(bytes(tampered), max_workers=2)


def test_decompress_orbit_blobs_parallel_parity_and_speedup() -> None:
    """``decompress_orbit_blobs`` gives bit-exact parity and real speedup."""
    rng = np.random.default_rng(8401)
    n_blobs = 12
    raw_arrays = [_rand_arr(rng, (256, 256), np.float64) for _ in range(n_blobs)]
    z_blobs: list[bytes] = []
    for arr in raw_arrays:
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        z_blobs.append(zlib.compress(buf.getvalue(), level=1))

    t0 = time.perf_counter()
    seq = decompress_orbit_blobs(z_blobs, max_workers=1)
    t_seq = time.perf_counter() - t0

    workers = min(4, os.cpu_count() or 1)
    t1 = time.perf_counter()
    par = decompress_orbit_blobs(z_blobs, max_workers=workers)
    t_par = time.perf_counter() - t1

    assert len(seq) == len(par) == n_blobs
    for ref, a, b in zip(raw_arrays, seq, par, strict=True):
        assert np.array_equal(a, ref)
        assert np.array_equal(b, ref)

    # Also verify mapping interface with mixed blob types (.npy, zlib-.npy, .npz)
    npz_buf = io.BytesIO()
    np.savez_compressed(npz_buf, orbit=raw_arrays[0])
    npy_buf = io.BytesIO()
    np.save(npy_buf, raw_arrays[1], allow_pickle=False)
    mixed = {
        "zlib_npy": z_blobs[2],
        "raw_npy": npy_buf.getvalue(),
        "npz": npz_buf.getvalue(),
    }
    mixed_seq = decompress_orbit_blobs(mixed, max_workers=1)
    mixed_par = decompress_orbit_blobs(mixed, max_workers=3)
    assert np.array_equal(mixed_par["zlib_npy"], raw_arrays[2])
    assert np.array_equal(mixed_par["raw_npy"], raw_arrays[1])
    assert np.array_equal(mixed_par["npz"]["orbit"], raw_arrays[0])
    assert np.array_equal(mixed_par["zlib_npy"], mixed_seq["zlib_npy"])

    # The wall-clock comparison means something only on cores the test has to
    # itself.  Under pytest-xdist the other workers keep every core busy, and
    # the twelve blobs take a few hundredths of a second either way, so the
    # two timings differ by noise (0.024 s against 0.023 s in one CI run).
    shares_cores = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")) > 1
    if workers >= 2 and not shares_cores:
        assert t_par < t_seq, (
            f"Expected parallel decompression ({t_par:.3f}s) "
            f"to beat sequential ({t_seq:.3f}s)"
        )


def test_table_manager_load_saved_tables_parallel_sqlite_parity(
    tmp_path: Path,
) -> None:
    """``load_saved_tables_parallel`` matches sequential SQLite loads bit-exact."""
    db_path = tmp_path / "wave8_parallel.sqlite"

    requests = [
        TableRequest.from_args(2, "Laplace", 2, source_box_level=0),
        TableRequest.from_args(2, "Laplace", 2, source_box_level=1),
        TableRequest.from_args(3, "Laplace", 3, source_box_level=0),
        TableRequest.from_args(3, "Laplace", 3, source_box_level=1),
    ]

    with NearFieldInteractionTableManager(
        str(db_path), root_extent=1.0, progress_bar=False
    ) as mgr:
        for req in requests:
            mgr.get_table_from_request(req, builder="identity")

        # Re-encode stored blobs with zlib to exercise parallel deflate path
        rows = mgr.datafile.execute(
            "SELECT dim, kernel_type, q_order, source_box_level, payload "
            "FROM nearfield_cache"
        ).fetchall()
        for row in rows:
            arrays = _deserialize_table_payload(row["payload"], max_workers=1)
            comp_blob = _serialize_table_payload(
                None, _payload=arrays, compressed=True
            )
            mgr.datafile.execute(
                "UPDATE nearfield_cache SET payload=? "
                "WHERE dim=? AND kernel_type=? AND q_order=? "
                "AND source_box_level=?",
                (
                    comp_blob,
                    row["dim"],
                    row["kernel_type"],
                    row["q_order"],
                    row["source_box_level"],
                ),
            )
        mgr.datafile.commit()

        seq_tables = [
            mgr.load_saved_table_from_request(req, builder="identity")
            for req in requests
        ]
        par_tables = mgr.load_saved_tables_parallel(
            requests, max_workers=4, builder="identity"
        )

    assert len(par_tables) == len(seq_tables)
    for t_seq, t_par in zip(seq_tables, par_tables, strict=True):
        assert np.array_equal(t_par.q_points, t_seq.q_points)
        assert np.array_equal(t_par.mode_normalizers, t_seq.mode_normalizers)
        assert np.array_equal(
            t_par.kernel_exterior_normalizers, t_seq.kernel_exterior_normalizers
        )
        assert (
            t_par.table_data_is_symmetry_reduced
            == t_seq.table_data_is_symmetry_reduced
        )
        if t_seq.table_data_is_symmetry_reduced:
            ids_s, vals_s = t_seq.get_reduced_table_data()
            ids_p, vals_p = t_par.get_reduced_table_data()
            assert np.array_equal(ids_p, ids_s)
            assert np.array_equal(vals_p, vals_s)
        else:
            assert np.array_equal(t_par.data, t_seq.data)


def test_parallel_workers_validation_and_empty_inputs() -> None:
    """Invalid ``max_workers`` raises ``ValueError`` and empty inputs succeed."""
    assert decompress_orbit_blobs([]) == []
    assert decompress_orbit_blobs({}) == {}
    assert parallel_unpack_orbits([], lambda _l, _o: np.zeros((1, 1))) == {}

    with pytest.raises(ValueError, match="max_workers"):
        decompress_orbit_blobs([b"dummy"], max_workers=0)
    with pytest.raises(ValueError, match="max_workers"):
        parallel_unpack_orbits(
            [(0, 0)], lambda _l, _o: np.zeros((1, 1)), max_workers=0
        )
    with pytest.raises(ValueError, match="max_workers"):
        ProjectedTableCache(max_workers=0)


# }}}
