# SPDX-License-Identifier: MIT
"""Chunked BLAKE2b hashing and atomic 64-byte-aligned binary cache I/O."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from volumential.fmm.pde_conforming._projected_cache._config import (
    _ALIGNMENT,
    _FIXED_HEADER_STRUCT,
    _HASH_CHUNK_BYTES,
    _MAGIC,
    _MAX_HEADER_BYTES,
    ProjectedTableKey,
    ProjectedTablePayload,
    _CorruptCacheError,
    _resolve_workers,
)


def _to_le_contiguous(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr)
    if out.dtype.kind == "O":
        raise TypeError("object-dtype arrays cannot be stored in projected cache")
    le_dt = out.dtype.newbyteorder("<")
    return (
        out
        if out.dtype == le_dt
        else np.ascontiguousarray(out.astype(le_dt, copy=False))
    )


def _to_native(arr: np.ndarray) -> np.ndarray:
    return (
        arr
        if arr.dtype.isnative
        else np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("=")))
    )


def _align_up(offset: int, alignment: int = _ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _hash_single_chunk(chunk: memoryview) -> bytes:
    return hashlib.blake2b(chunk, digest_size=16).digest()


def _compute_chunked_root_digest(
    header_bytes: bytes,
    arrays: Sequence[np.ndarray],
    *,
    max_workers: int | None = None,
) -> bytes:
    chunks: list[memoryview] = []
    for arr in arrays:
        nbytes = int(arr.nbytes)
        if nbytes == 0:
            continue
        mv = memoryview(arr).cast("B")
        for start in range(0, nbytes, _HASH_CHUNK_BYTES):
            chunks.append(mv[start : min(start + _HASH_CHUNK_BYTES, nbytes)])

    workers = 1 if len(chunks) <= 1 else _resolve_workers(len(chunks), max_workers)
    if workers <= 1:
        chunk_digests = [_hash_single_chunk(c) for c in chunks]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            chunk_digests = list(ex.map(_hash_single_chunk, chunks))

    root = hashlib.blake2b(digest_size=32)
    root.update(header_bytes)
    for d in chunk_digests:
        root.update(d)
    return root.digest()


def _validate_json_metadata(value: Any, *, field_name: str) -> Any:
    if isinstance(value, os.PathLike):
        raise TypeError(
            f"os.PathLike values are forbidden in projected-table cache {field_name}"
        )
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Mapping):
        return {
            str(k): _validate_json_metadata(v, field_name=field_name)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_validate_json_metadata(v, field_name=field_name) for v in value]
    raise TypeError(
        f"Unsupported metadata value type {type(value).__name__!r} in {field_name}"
    )


def _pack_payload_manifest(
    key: ProjectedTableKey, payload: ProjectedTablePayload
) -> tuple[dict[str, Any], list[np.ndarray], int]:
    arrays_meta: list[dict[str, Any]] = []
    arrays_list: list[np.ndarray] = []
    cur_offset = 0

    def _register(name: str, arr_in: np.ndarray) -> str:
        nonlocal cur_offset
        arr = _to_le_contiguous(arr_in)
        cur_offset = _align_up(cur_offset, _ALIGNMENT)
        nbytes = int(arr.nbytes)
        arrays_meta.append(
            {
                "name": name,
                "dtype": arr.dtype.str,
                "shape": [int(s) for s in arr.shape],
                "offset": cur_offset,
                "nbytes": nbytes,
            }
        )
        arrays_list.append(arr)
        cur_offset += nbytes
        return name

    _register("T_cases", np.asarray(payload.T_cases))

    extra_names: list[str] = []
    for name in sorted(payload.extra_arrays):
        if not isinstance(name, str) or not name:
            raise ValueError("extra_arrays keys must be non-empty strings")
        _register(f"extra/{name}", np.asarray(payload.extra_arrays[name]))
        extra_names.append(name)

    svd_manifest: list[dict[str, Any]] | None = None
    if payload.svd_factors is not None:
        svd_manifest = []
        sorted_items = sorted(
            payload.svd_factors.items(),
            key=lambda kv: (
                (0, f"{kv[0]:020d}") if isinstance(kv[0], int) else (1, str(kv[0]))
            ),
        )
        for idx, (raw_k, raw_v) in enumerate(sorted_items):
            if isinstance(raw_k, (int, np.integer)) and not isinstance(raw_k, bool):
                key_type, key_val = "int", int(raw_k)
            elif isinstance(raw_k, str):
                key_type, key_val = "str", raw_k
            else:
                raise TypeError(
                    "svd_factors keys must be int or str, "
                    f"got {type(raw_k).__name__}"
                )

            entry: dict[str, Any] = {"key_type": key_type, "key": key_val}
            if isinstance(raw_v, np.ndarray):
                entry.update(kind="array", array=_register(f"svd/{idx}/arr", raw_v))
            elif isinstance(raw_v, tuple):
                entry.update(
                    kind="tuple",
                    arrays=[
                        _register(f"svd/{idx}/t{j}", np.asarray(it))
                        for j, it in enumerate(raw_v)
                    ],
                )
            elif isinstance(raw_v, Mapping):
                sub_arrays: dict[str, str] = {}
                sub_scalars: dict[str, Any] = {}
                for sk in sorted(raw_v):
                    sv, sk_s = raw_v[sk], str(sk)
                    if isinstance(sv, np.ndarray):
                        sub_arrays[sk_s] = _register(f"svd/{idx}/d/{sk_s}", sv)
                    else:
                        sub_scalars[sk_s] = _validate_json_metadata(
                            sv, field_name=f"svd_factors[{raw_k!r}][{sk_s!r}]"
                        )
                entry.update(kind="dict", arrays=sub_arrays, scalars=sub_scalars)
            else:
                raise TypeError(
                    f"svd_factors[{raw_k!r}] must be an ndarray, tuple of ndarrays, "
                    f"or dict, got {type(raw_v).__name__}"
                )
            svd_manifest.append(entry)

    manifest = {
        "schema_version": int(key.schema_version),
        "key_digest": key.digest(),
        "key_meta": {
            "pde_key": key.pde_key,
            "dim": int(key.dim),
            "q": int(key.q),
            "harm_deg": int(key.harm_deg),
            "dtype": key.dtype,
        },
        "metadata": _validate_json_metadata(
            dict(payload.metadata), field_name="metadata"
        ),
        "extra_array_names": extra_names,
        "arrays": arrays_meta,
        "svd_entries": svd_manifest,
        "data_nbytes": cur_offset,
    }
    return manifest, arrays_list, cur_offset


def _write_payload_atomic(
    target_path: Path,
    key: ProjectedTableKey,
    payload: ProjectedTablePayload,
    *,
    max_workers: int | None = None,
) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    manifest, arrays_list, total_data_nbytes = _pack_payload_manifest(key, payload)
    header_bytes = json.dumps(
        manifest, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if len(header_bytes) > _MAX_HEADER_BYTES:
        raise ValueError(
            f"Projected cache manifest exceeds {_MAX_HEADER_BYTES} bytes"
        )

    root_digest = _compute_chunked_root_digest(
        header_bytes, arrays_list, max_workers=max_workers
    )
    fixed_header = _FIXED_HEADER_STRUCT.pack(_MAGIC, len(header_bytes), root_digest)
    data_start = _align_up(len(fixed_header) + len(header_bytes), _ALIGNMENT)
    header_pad = b"\x00" * (data_start - len(fixed_header) - len(header_bytes))

    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent, prefix=f".{target_path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(fixed_header)
            fh.write(header_bytes)
            if header_pad:
                fh.write(header_pad)
            written = 0
            for entry, arr in zip(manifest["arrays"], arrays_list, strict=True):
                off = int(entry["offset"])
                if off > written:
                    fh.write(b"\x00" * (off - written))
                    written = off
                if arr.nbytes > 0:
                    fh.write(memoryview(arr).cast("B"))
                    written += int(arr.nbytes)
            if written != total_data_nbytes:
                raise RuntimeError("Internal size mismatch writing projected cache")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _read_exact_into(fh: Any, buf: memoryview) -> None:
    pos, total = 0, len(buf)
    while pos < total:
        n = fh.readinto(buf[pos:])
        if not n:
            raise _CorruptCacheError("unexpected EOF reading projected cache array")
        pos += n


def _require_array(
    loaded_by_name: dict[str, np.ndarray], name: Any, label: str
) -> np.ndarray:
    if name not in loaded_by_name:
        raise _CorruptCacheError(f"missing {label} {name!r}")
    return _to_native(loaded_by_name[name])


def _read_payload_verified(
    path: Path, key: ProjectedTableKey, *, max_workers: int | None = None
) -> ProjectedTablePayload:
    with open(path, "rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        if file_size < _FIXED_HEADER_STRUCT.size:
            raise _CorruptCacheError("projected cache file truncated before header")
        fixed_raw = fh.read(_FIXED_HEADER_STRUCT.size)
        if len(fixed_raw) != _FIXED_HEADER_STRUCT.size:
            raise _CorruptCacheError("short read on fixed header")
        magic, header_len, expected_digest = _FIXED_HEADER_STRUCT.unpack(fixed_raw)
        if magic != _MAGIC:
            raise _CorruptCacheError(f"invalid magic bytes: {magic!r}")
        if header_len == 0 or header_len > _MAX_HEADER_BYTES:
            raise _CorruptCacheError(f"invalid header length: {header_len}")

        data_start = _align_up(_FIXED_HEADER_STRUCT.size + header_len, _ALIGNMENT)
        if file_size < data_start:
            raise _CorruptCacheError("projected cache file truncated inside header")
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise _CorruptCacheError("short read on JSON manifest")

        try:
            manifest = json.loads(header_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _CorruptCacheError("corrupt JSON manifest") from exc

        if not isinstance(manifest, dict):
            raise _CorruptCacheError("manifest root must be a JSON object")
        if manifest.get("schema_version") != int(key.schema_version):
            raise _CorruptCacheError("schema version mismatch")
        if manifest.get("key_digest") != key.digest():
            raise _CorruptCacheError("cache key digest mismatch")

        data_nbytes = manifest.get("data_nbytes")
        if not isinstance(data_nbytes, int) or data_nbytes < 0:
            raise _CorruptCacheError("invalid data_nbytes in manifest")
        if file_size != data_start + data_nbytes:
            raise _CorruptCacheError(
                f"file size mismatch: got {file_size}, "
                f"expected {data_start + data_nbytes}"
            )

        arrays_meta = manifest.get("arrays")
        if not isinstance(arrays_meta, list) or not arrays_meta:
            raise _CorruptCacheError("manifest missing arrays table")

        loaded_ordered: list[np.ndarray] = []
        loaded_by_name: dict[str, np.ndarray] = {}
        for entry in arrays_meta:
            if not isinstance(entry, dict):
                raise _CorruptCacheError("malformed array descriptor")
            name, dt_str, shape_raw, offset, nbytes = (
                entry.get("name"),
                entry.get("dtype"),
                entry.get("shape"),
                entry.get("offset"),
                entry.get("nbytes"),
            )
            if (
                not isinstance(name, str)
                or not isinstance(dt_str, str)
                or not isinstance(shape_raw, list)
                or not isinstance(offset, int)
                or not isinstance(nbytes, int)
                or offset < 0
                or nbytes < 0
                or offset + nbytes > data_nbytes
            ):
                raise _CorruptCacheError(f"invalid array descriptor for {name!r}")
            try:
                dt = np.dtype(dt_str)
            except TypeError as exc:
                raise _CorruptCacheError(f"invalid dtype {dt_str!r}") from exc
            if dt.kind == "O":
                raise _CorruptCacheError("object dtype forbidden in cache")
            shape = tuple(int(s) for s in shape_raw)
            if any(s < 0 for s in shape):
                raise _CorruptCacheError(f"negative dimension in shape {shape}")
            expected_nbytes = int(math.prod(shape)) * int(dt.itemsize)
            if expected_nbytes != nbytes:
                raise _CorruptCacheError(
                    f"nbytes mismatch for {name!r}: {nbytes} != {expected_nbytes}"
                )

            arr = np.empty(shape, dtype=dt)
            if nbytes > 0:
                fh.seek(data_start + offset)
                _read_exact_into(fh, memoryview(arr).cast("B"))
            loaded_ordered.append(arr)
            loaded_by_name[name] = arr

    actual_digest = _compute_chunked_root_digest(
        header_bytes, loaded_ordered, max_workers=max_workers
    )
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise _CorruptCacheError("BLAKE2b integrity digest mismatch")

    t_cases = _require_array(loaded_by_name, "T_cases", "manifest array")
    extra_names = manifest.get("extra_array_names", [])
    if not isinstance(extra_names, list):
        raise _CorruptCacheError("malformed extra_array_names")
    extra_arrays = {
        str(en): _require_array(loaded_by_name, f"extra/{en}", "extra array")
        for en in extra_names
    }

    svd_entries = manifest.get("svd_entries")
    svd_factors: dict[int | str, Any] | None = None
    if svd_entries is not None:
        if not isinstance(svd_entries, list):
            raise _CorruptCacheError("malformed svd_entries")
        svd_factors = {}
        for item in svd_entries:
            if not isinstance(item, dict):
                raise _CorruptCacheError("malformed svd entry")
            key_type, raw_k, kind = (
                item.get("key_type"),
                item.get("key"),
                item.get("kind"),
            )
            if key_type == "int":
                k_out: int | str = int(raw_k)
            elif key_type == "str":
                k_out = str(raw_k)
            else:
                raise _CorruptCacheError(f"unknown svd key_type {key_type!r}")

            if kind == "array":
                svd_factors[k_out] = _require_array(
                    loaded_by_name, item.get("array"), "svd array"
                )
            elif kind == "tuple":
                anames = item.get("arrays")
                if not isinstance(anames, list):
                    raise _CorruptCacheError("malformed svd tuple arrays")
                svd_factors[k_out] = tuple(
                    _require_array(loaded_by_name, a, "svd array") for a in anames
                )
            elif kind == "dict":
                arr_map, scalar_map = item.get("arrays", {}), item.get("scalars", {})
                if not isinstance(arr_map, dict) or not isinstance(scalar_map, dict):
                    raise _CorruptCacheError("malformed svd dict entry")
                entry_dict: dict[str, Any] = dict(scalar_map)
                for sk, aname in arr_map.items():
                    entry_dict[str(sk)] = _require_array(
                        loaded_by_name, aname, "svd array"
                    )
                svd_factors[k_out] = entry_dict
            else:
                raise _CorruptCacheError(f"unknown svd entry kind {kind!r}")

    metadata = manifest.get("metadata", {})
    if not isinstance(metadata, dict):
        raise _CorruptCacheError("malformed metadata object")

    return ProjectedTablePayload(
        T_cases=t_cases,
        svd_factors=svd_factors,
        extra_arrays=extra_arrays,
        metadata=metadata,
        from_cache=True,
    )
