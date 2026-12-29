# SPDX-License-Identifier: MIT
"""Atomic binary projected-table cache and parallel orbit projection helpers.

Stores already-projected PDE-conforming List 1 interaction tables ``T_cases``
(and optional Wave-8a low-rank SVD factors) in a flat, 64-byte-aligned binary
format with chunked parallel BLAKE2b integrity verification and atomic
temp-file + :func:`os.replace` publishing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import struct
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


logger = logging.getLogger(__name__)

#: On-disk binary format schema version for projected-table cache files.
PROJECTED_CACHE_SCHEMA_VERSION = 1

_MAGIC = b"VPTBL001"
_FIXED_HEADER_STRUCT = struct.Struct("<8sQ32s")
_ALIGNMENT = 64
_HASH_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB deterministic BLAKE2b chunk size
_MAX_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB sanity guard against corrupt files
_PROJECTED_SUBDIR = "projected_tables"
_ENV_CACHE_DIR = "VOLUMENTIAL_PROJECTED_CACHE_DIR"
_ENV_USE_CACHE = "VOLUMENTIAL_USE_PROJECTED_CACHE"

_TOGGLE_LOCK = threading.RLock()
_TOGGLE_STATE: dict[str, bool | None] = {"override": None}
_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS: dict[str, threading.RLock] = {}


class _CorruptCacheError(ValueError):
    """Internal exception raised when an on-disk cache file fails validation."""


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("0", "false", "no", "off"):
        return False
    return True if norm in ("1", "true", "yes", "on") else default


def get_use_projected_cache() -> bool:
    """Return the thread-safe default state of ``use_projected_cache``."""
    with _TOGGLE_LOCK:
        override = _TOGGLE_STATE["override"]
        if override is not None:
            return override
    return _parse_bool_env(_ENV_USE_CACHE, True)


def set_use_projected_cache(enabled: bool | None) -> None:
    """Set (or reset with ``None``) the process-wide projected cache toggle."""
    if enabled is not None and not isinstance(enabled, bool):
        raise TypeError(
            "use_projected_cache must be a bool or None, "
            f"got {type(enabled).__name__}"
        )
    with _TOGGLE_LOCK:
        _TOGGLE_STATE["override"] = enabled


@contextmanager
def projected_cache_enabled(enabled: bool) -> Iterator[None]:
    """Context manager temporarily overriding ``use_projected_cache``."""
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be a bool, got {type(enabled).__name__}")
    with _TOGGLE_LOCK:
        prev = _TOGGLE_STATE["override"]
        _TOGGLE_STATE["override"] = enabled
    try:
        yield
    finally:
        with _TOGGLE_LOCK:
            _TOGGLE_STATE["override"] = prev


def _default_base_table_cache_dir() -> Path:
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = (
        Path(os.path.expanduser(xdg_cache))
        if xdg_cache
        else Path(os.path.expanduser("~")) / ".cache"
    )
    primary = base / "volumential"
    try:
        primary.mkdir(parents=True, exist_ok=True)
        if os.access(primary, os.W_OK | os.X_OK):
            return primary
    except OSError:
        pass
    uid_suffix = (
        f"volumential-{os.getuid()}" if hasattr(os, "getuid") else "volumential"
    )
    fallback = Path(tempfile.gettempdir()) / uid_suffix
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def default_projected_cache_dir(
    table_cache_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the directory used to store projected binary table caches."""
    if table_cache_path is not None:
        raw_path = Path(os.fspath(table_cache_path))
        if raw_path.suffix.lower() in (".sqlite", ".sqlite3", ".db"):
            return raw_path.parent / _PROJECTED_SUBDIR
        return raw_path / _PROJECTED_SUBDIR
    env_dir = os.environ.get(_ENV_CACHE_DIR, "").strip()
    return (
        Path(os.path.expanduser(env_dir))
        if env_dir
        else _default_base_table_cache_dir() / _PROJECTED_SUBDIR
    )


def _canonical_float(val: float) -> str:
    f = float(val)
    if math.isnan(f):
        return "nan"
    return (0.0 if f == 0.0 else f).hex()


def _canonicalize_extra_value(value: Any) -> Any:
    if isinstance(value, os.PathLike):
        raise TypeError(
            "os.PathLike values are forbidden in projected-table cache keys "
            "to prevent private filesystem paths from leaking into cache identity"
        )
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return {"__float__": _canonical_float(float(value))}
    if isinstance(value, (complex, np.complexfloating)):
        c = complex(value)
        return {"__complex__": [_canonical_float(c.real), _canonical_float(c.imag)]}
    if isinstance(value, np.dtype):
        return {"__dtype__": value.newbyteorder("<").str}
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        if arr.dtype.kind == "O":
            raise TypeError(
                "object-dtype numpy arrays are not allowed in cache keys"
            )
        if arr.dtype.kind != "U":
            arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
            raw, dt_str = arr.tobytes(order="C"), arr.dtype.str
        else:
            raw, dt_str = (
                b"\x00".join(str(s).encode("utf-8") for s in arr.ravel()),
                "U",
            )
        return {
            "__ndarray__": {
                "shape": [int(s) for s in arr.shape],
                "dtype": dt_str,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        }
    if isinstance(value, Mapping):
        return [
            [str(k), _canonicalize_extra_value(v)]
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        ]
    if isinstance(value, (list, tuple)):
        return [_canonicalize_extra_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            [_canonicalize_extra_value(v) for v in value],
            key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")),
        )
    raise TypeError(
        f"Unsupported type {type(value).__name__!r} in projected-table cache "
        "extra_key"
    )


def _freeze_canonical(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_freeze_canonical(v) for v in value)
    if isinstance(value, dict):
        return tuple(
            (str(k), _freeze_canonical(v))
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        )
    return value


@dataclass(frozen=True)
class ProjectedTableKey:
    """Canonical identity for a cached projected PDE-conforming List 1 table.

    Keyed strictly by ``(pde_key, dim, q, harm_deg, dtype, extra_key,
    schema_version)`` with zero filesystem paths or host-specific state.
    """

    pde_key: str
    dim: int
    q: int
    harm_deg: int
    dtype: str
    extra_key: tuple[Any, ...] = ()
    schema_version: int = PROJECTED_CACHE_SCHEMA_VERSION

    def _canonical_payload_bytes(self) -> bytes:
        obj = {
            "pde_key": self.pde_key,
            "dim": int(self.dim),
            "q": int(self.q),
            "harm_deg": int(self.harm_deg),
            "dtype": self.dtype,
            "extra_key": self.extra_key,
            "schema_version": int(self.schema_version),
        }
        return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def digest(self) -> str:
        """Return the 64-character lowercase SHA-256 hex digest of this key."""
        return hashlib.sha256(self._canonical_payload_bytes()).hexdigest()

    def filename(self) -> str:
        """Return a safe, path-free cache filename for this key."""
        return (
            f"ptbl_v{int(self.schema_version)}_d{int(self.dim)}"
            f"_q{int(self.q)}_h{int(self.harm_deg)}_{self.digest()[:32]}.vpt"
        )


def make_projected_table_key(
    pde_key: str,
    dim: int,
    q: int,
    harm_deg: int,
    dtype: Any,
    *,
    extra_key: Any = None,
    schema_version: int = PROJECTED_CACHE_SCHEMA_VERSION,
) -> ProjectedTableKey:
    """Construct a validated, path-free :class:`ProjectedTableKey`."""
    pde_str = str(pde_key).strip()
    if not pde_str:
        raise ValueError("pde_key must be a non-empty string")
    dim_i, q_i, h_i, sv_i = int(dim), int(q), int(harm_deg), int(schema_version)
    if dim_i <= 0:
        raise ValueError(f"dim must be positive, got {dim_i}")
    if q_i <= 0:
        raise ValueError(f"q must be positive, got {q_i}")
    if h_i < 0:
        raise ValueError(f"harm_deg must be non-negative, got {h_i}")
    if sv_i <= 0:
        raise ValueError(f"schema_version must be positive, got {sv_i}")

    np_dt = np.dtype(dtype)
    if np_dt.kind == "O":
        raise TypeError("object dtype is not supported for projected table cache")
    if extra_key is None:
        frozen_extra: tuple[Any, ...] = ()
    else:
        frozen = _freeze_canonical(_canonicalize_extra_value(extra_key))
        frozen_extra = frozen if isinstance(frozen, tuple) else (frozen,)

    return ProjectedTableKey(
        pde_key=pde_str,
        dim=dim_i,
        q=q_i,
        harm_deg=h_i,
        dtype=np_dt.newbyteorder("<").str,
        extra_key=frozen_extra,
        schema_version=sv_i,
    )


@dataclass
class ProjectedTablePayload:
    """In-memory payload for a cached projected List 1 interaction table."""

    T_cases: np.ndarray
    svd_factors: dict[int | str, Any] | None = None
    extra_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    from_cache: bool = False


def _coerce_payload(
    payload: ProjectedTablePayload | np.ndarray, *, copy_containers: bool = False
) -> ProjectedTablePayload:
    if isinstance(payload, ProjectedTablePayload):
        if copy_containers:
            return ProjectedTablePayload(
                T_cases=payload.T_cases,
                svd_factors=payload.svd_factors,
                extra_arrays=dict(payload.extra_arrays),
                metadata=dict(payload.metadata),
                from_cache=False,
            )
        return payload
    return ProjectedTablePayload(T_cases=np.asarray(payload), from_cache=False)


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


def _resolve_workers(n_items: int, max_workers: int | None, *, cap: int = 8) -> int:
    if max_workers is not None:
        w = int(max_workers)
        if w < 1:
            raise ValueError(f"max_workers must be >= 1, got {w}")
        return min(w, max(n_items, 1))
    return min(max(n_items, 1), os.cpu_count() or 1, cap)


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


def _lock_for_path(path: Path) -> threading.RLock:
    key = str(path)
    with _KEY_LOCKS_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _KEY_LOCKS[key] = lock
        return lock


class ProjectedTableCache:
    """Thread-safe, atomic disk cache for projected PDE-conforming tables."""

    def __init__(
        self,
        cache_dir: str | os.PathLike[str] | None = None,
        *,
        table_cache_path: str | os.PathLike[str] | None = None,
        use_projected_cache: bool = True,
        max_workers: int | None = None,
    ) -> None:
        if not isinstance(use_projected_cache, bool):
            raise TypeError(
                "use_projected_cache must be a bool, "
                f"got {type(use_projected_cache).__name__}"
            )
        if max_workers is not None and int(max_workers) < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self._cache_dir = (
            Path(os.fspath(cache_dir))
            if cache_dir is not None
            else default_projected_cache_dir(table_cache_path)
        )
        self._lock = threading.RLock()
        self._use_projected_cache = use_projected_cache
        self._max_workers = int(max_workers) if max_workers is not None else None

    @property
    def cache_dir(self) -> Path:
        """Directory where ``.vpt`` projected cache files are stored."""
        return self._cache_dir

    @property
    def use_projected_cache(self) -> bool:
        """Whether disk reads and writes are enabled for this cache instance."""
        with self._lock:
            return self._use_projected_cache

    @use_projected_cache.setter
    def use_projected_cache(self, value: bool) -> None:
        """Enable or disable disk reads and writes for this cache instance."""
        if not isinstance(value, bool):
            raise TypeError(
                f"use_projected_cache must be a bool, got {type(value).__name__}"
            )
        with self._lock:
            self._use_projected_cache = value

    def _effective_enabled(self, override: bool | None) -> bool:
        if override is not None:
            if not isinstance(override, bool):
                raise TypeError(
                    "use_projected_cache must be a bool or None, "
                    f"got {type(override).__name__}"
                )
            return override
        return self.use_projected_cache and get_use_projected_cache()

    def cache_path(self, key: ProjectedTableKey) -> Path:
        """Return the on-disk path for *key*."""
        return self._cache_dir / key.filename()

    def load(
        self, key: ProjectedTableKey, *, use_projected_cache: bool | None = None
    ) -> ProjectedTablePayload | None:
        """Load and verify a cached projected table for *key*, or return ``None``."""
        if not self._effective_enabled(use_projected_cache):
            return None
        path = self.cache_path(key)
        if not path.exists():
            return None
        try:
            return _read_payload_verified(path, key, max_workers=self._max_workers)
        except (_CorruptCacheError, OSError) as exc:
            logger.warning(
                "Projected table cache entry %s failed validation (%s); discarding.",
                path.name,
                exc,
            )
            with suppress(OSError):
                path.unlink(missing_ok=True)
            return None

    def save(
        self,
        key: ProjectedTableKey,
        payload: ProjectedTablePayload | np.ndarray,
        *,
        use_projected_cache: bool | None = None,
    ) -> Path | None:
        """Atomically persist *payload* under *key*, returning its file path."""
        if not self._effective_enabled(use_projected_cache):
            return None
        path = self.cache_path(key)
        _write_payload_atomic(
            path, key, _coerce_payload(payload), max_workers=self._max_workers
        )
        return path

    def get_or_build(
        self,
        key: ProjectedTableKey,
        builder: Callable[[], ProjectedTablePayload | np.ndarray],
        *,
        use_projected_cache: bool | None = None,
    ) -> ProjectedTablePayload:
        """Return the cached payload for *key*, or invoke *builder* and cache it."""
        if not self._effective_enabled(use_projected_cache):
            return _coerce_payload(builder(), copy_containers=True)

        cached = self.load(key, use_projected_cache=True)
        if cached is not None:
            return cached

        path = self.cache_path(key)
        with _lock_for_path(path):
            cached = self.load(key, use_projected_cache=True)
            if cached is not None:
                return cached
            payload = _coerce_payload(builder())
            payload.from_cache = False
            try:
                _write_payload_atomic(
                    path, key, payload, max_workers=self._max_workers
                )
            except OSError as exc:
                logger.warning(
                    "Unable to persist projected table cache %s (%s); "
                    "continuing uncached.",
                    path.name,
                    exc,
                )
            return payload

    def update_svd_factors(
        self,
        key: ProjectedTableKey,
        svd_factors: dict[int | str, Any],
        *,
        use_projected_cache: bool | None = None,
    ) -> Path | None:
        """Atomically attach or replace ``svd_factors`` on a cached entry."""
        if not self._effective_enabled(use_projected_cache):
            return None
        path = self.cache_path(key)
        with _lock_for_path(path):
            existing = self.load(key, use_projected_cache=True)
            if existing is None:
                return None
            updated = ProjectedTablePayload(
                T_cases=existing.T_cases,
                svd_factors=dict(svd_factors),
                extra_arrays=dict(existing.extra_arrays),
                metadata=dict(existing.metadata),
                from_cache=False,
            )
            _write_payload_atomic(path, key, updated, max_workers=self._max_workers)
            return path

    def invalidate(self, key: ProjectedTableKey) -> bool:
        """Delete the cached file for *key*, returning ``True`` if removed."""
        try:
            self.cache_path(key).unlink()
            return True
        except FileNotFoundError:
            return False

    def clear(self) -> int:
        """Remove all ``.vpt`` cache files inside :attr:`cache_dir`."""
        if not self._cache_dir.exists():
            return 0
        removed = 0
        for item in self._cache_dir.glob("*.vpt"):
            with suppress(FileNotFoundError):
                item.unlink()
                removed += 1
        return removed


def _make_cache(
    cache_dir: str | os.PathLike[str] | None,
    table_cache_path: str | os.PathLike[str] | None,
    use_projected_cache: bool | None,
    max_workers: int | None,
) -> ProjectedTableCache:
    return ProjectedTableCache(
        cache_dir=cache_dir,
        table_cache_path=table_cache_path,
        use_projected_cache=True
        if use_projected_cache is None
        else use_projected_cache,
        max_workers=max_workers,
    )


def load_projected_table(
    key: ProjectedTableKey,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    table_cache_path: str | os.PathLike[str] | None = None,
    use_projected_cache: bool | None = None,
    max_workers: int | None = None,
) -> ProjectedTablePayload | None:
    """Convenience wrapper loading a cached projected table for *key*."""
    return _make_cache(
        cache_dir, table_cache_path, use_projected_cache, max_workers
    ).load(key, use_projected_cache=use_projected_cache)


def save_projected_table(
    key: ProjectedTableKey,
    payload: ProjectedTablePayload | np.ndarray,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    table_cache_path: str | os.PathLike[str] | None = None,
    use_projected_cache: bool | None = None,
    max_workers: int | None = None,
) -> Path | None:
    """Convenience wrapper atomically saving *payload* under *key*."""
    return _make_cache(
        cache_dir, table_cache_path, use_projected_cache, max_workers
    ).save(key, payload, use_projected_cache=use_projected_cache)


def get_or_build_projected_table(
    key: ProjectedTableKey,
    builder: Callable[[], ProjectedTablePayload | np.ndarray],
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    table_cache_path: str | os.PathLike[str] | None = None,
    use_projected_cache: bool | None = None,
    max_workers: int | None = None,
) -> ProjectedTablePayload:
    """Convenience wrapper loading *key* or invoking *builder* and caching it."""
    return _make_cache(
        cache_dir, table_cache_path, use_projected_cache, max_workers
    ).get_or_build(key, builder, use_projected_cache=use_projected_cache)


def parallel_unpack_orbits(
    orbit_keys: Sequence[tuple[int, int]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    *,
    max_workers: int | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Unpack canonical orbit matrices concurrently using a thread pool."""
    keys = list(orbit_keys)
    if not keys:
        return {}
    workers = _resolve_workers(len(keys), max_workers)
    if workers <= 1:
        return {k: unpack_orbit_matrix(k[0], k[1]) for k in keys}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(lambda k: (k, unpack_orbit_matrix(k[0], k[1])), keys))


def project_orbits_to_cases_parallel(
    *,
    keys_by_orbit: Mapping[tuple[int, int], Sequence[tuple[int, int, int]]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    orbit_meta: Any,
    c_to_tbl: np.ndarray,
    v_src: np.ndarray,
    p_h_base_unit: np.ndarray | None,
    p_h_base_by_lev: Mapping[int, np.ndarray],
    is_homogeneous: bool,
    self_cids: set[int],
    tables: Sequence[Any],
    s_up_unit_by_alpha: Mapping[Any, tuple[np.ndarray, np.ndarray]],
    s_up_lev_by_alpha: Mapping[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any,
    d_sgn: float,
    up_pow: int,
    inv_scale_factor: float,
    out_dtype: Any,
    n_comp_cases: int,
    n_tgt_h: int,
    max_workers: int | None = None,
) -> np.ndarray:
    """Project canonical orbit matrices into ``T_cases_T_host`` in parallel."""
    n_q, n_src = int(v_src.shape[0]), int(v_src.shape[1])
    out_dt = np.dtype(out_dtype)
    t_cases_t_host = np.empty((int(n_comp_cases), n_src, int(n_tgt_h)), dtype=out_dt)
    ar_nq = np.arange(n_q, dtype=np.int64)

    self_proj_by_lev: dict[int, np.ndarray] = {}
    if self_cids:
        for orbit_items in keys_by_orbit.values():
            for _idx_k, tgt_lv, cid in orbit_items:
                if cid in self_cids and tgt_lv not in self_proj_by_lev:
                    p_h_use = (
                        p_h_base_unit if is_homogeneous else p_h_base_by_lev[tgt_lv]
                    )
                    assert p_h_use is not None
                    s_act = (
                        s_up_unit_by_alpha[d_alpha][0]
                        if is_homogeneous
                        else s_up_lev_by_alpha[(tgt_lv, d_alpha)][0]
                    )
                    self_proj_by_lev[tgt_lv] = np.ascontiguousarray(
                        (p_h_use @ s_act).T
                    )

    orbit_list = list(keys_by_orbit.items())
    if not orbit_list:
        return t_cases_t_host

    def _project_one_orbit(
        item: tuple[tuple[int, int], Sequence[tuple[int, int, int]]],
    ) -> None:
        (tlev, oid), orbit_items = item
        mc = unpack_orbit_matrix(tlev, oid)
        for idx_k, tgt_lv, cid in orbit_items:
            inv_perm = np.empty(n_q, dtype=np.int64)
            inv_perm[orbit_meta.case_fwd_perm[cid][c_to_tbl]] = ar_nq
            p_h_use = p_h_base_unit if is_homogeneous else p_h_base_by_lev[tgt_lv]
            assert p_h_use is not None
            v_perm, p_perm_t = v_src[inv_perm, :], p_h_use[:, inv_perm].T
            r_t = (
                (v_perm.T @ (mc @ p_perm_t))
                if n_tgt_h <= n_src
                else ((v_perm.T @ mc) @ p_perm_t)
            )
            if cid in self_cids:
                r_t = (
                    r_t
                    - (
                        float(orbit_meta.case_sign[cid])
                        * d_sgn
                        * (float(tables[tlev].source_box_extent) ** up_pow)
                    )
                    * self_proj_by_lev[tgt_lv]
                )
            t_cases_t_host[idx_k] = (inv_scale_factor * r_t).astype(
                out_dt, copy=False
            )

    workers = _resolve_workers(len(orbit_list), max_workers)
    if workers <= 1:
        for item in orbit_list:
            _project_one_orbit(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_project_one_orbit, orbit_list))

    return t_cases_t_host


def _permute_refl_mask_out(refl_in: int, pi: Sequence[int]) -> int:
    """Convert pre-permutation reflection bits *refl_in* to post-permutation bits."""
    out = 0
    for a, src_a in enumerate(pi):
        if (refl_in >> int(src_a)) & 1:
            out |= 1 << a
    return out


def is_orbit_svd_profitable(
    n_src: int,
    n_tgt: int,
    rank: int,
    *,
    rank_ratio: float = 0.65,
) -> bool:
    """Return ``True`` when factored SVD matmul beats dense FLOPs.

    Checks the strict FLOP-profitability inequality
    ``rank * (n_src + n_tgt) < rank_ratio * (n_src * n_tgt)`` so high-rank
    orbits remain dense instead of paying two-stage matmul and launch overhead.

    :arg n_src: Number of active source Chebyshev modes.
    :arg n_tgt: Number of target harmonic/conforming modes.
    :arg rank: Truncated singular-value rank ``r``.
    :arg rank_ratio: Maximum ratio of factored to dense FLOPs (default ``0.65``).
    :returns: ``True`` if factored SVD application is FLOP-profitable.
    """
    ns, nt, r = int(n_src), int(n_tgt), int(rank)
    if ns <= 0 or nt <= 0 or r < 0:
        return False
    return float(r * (ns + nt)) < float(rank_ratio) * float(ns * nt)


def _svd_compress_orbit_matrix(
    t_orb: np.ndarray,
    *,
    svd_tol: float,
    svd_rank_ratio: float,
    out_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(U_orb, V_orb)`` if *t_orb* compresses below *svd_rank_ratio*."""
    n_src, n_tgt = int(t_orb.shape[0]), int(t_orb.shape[1])
    if n_src <= 0 or n_tgt <= 0 or t_orb.size == 0:
        return None
    if not is_orbit_svd_profitable(n_src, n_tgt, 1, rank_ratio=svd_rank_ratio):
        return None
    out_dt = np.dtype(out_dtype)
    if np.iscomplexobj(t_orb) and (
        out_dt.kind != "c" or float(np.max(np.abs(np.imag(t_orb)))) == 0.0
    ):
        max_im = float(np.max(np.abs(np.imag(t_orb))))
        scale = max(float(np.max(np.abs(np.real(t_orb)))), 1.0)
        if out_dt.kind != "c" and max_im > 1e-12 * scale:
            raise ValueError(
                f"orbit matrix has non-negligible imaginary part ({max_im:.2e}) "
                f"for real dtype {out_dt}"
            )
        t_orb = np.ascontiguousarray(np.real(t_orb), dtype=np.float64)
    work_dt = np.complex128 if np.iscomplexobj(t_orb) else np.float64
    u_m, s_v, vh_m = np.linalg.svd(
        np.asarray(t_orb, dtype=work_dt), full_matrices=False
    )
    if s_v.size == 0 or float(s_v[0]) == 0.0:
        return (
            np.zeros((n_src, 0), dtype=out_dtype),
            np.zeros((0, n_tgt), dtype=out_dtype),
        )
    r_val = int(np.sum(s_v > float(svd_tol) * float(s_v[0])))
    if not is_orbit_svd_profitable(n_src, n_tgt, r_val, rank_ratio=svd_rank_ratio):
        return None
    u_orb = np.ascontiguousarray(
        (u_m[:, :r_val] * s_v[None, :r_val]).astype(out_dtype, copy=False)
    )
    v_orb = np.ascontiguousarray(vh_m[:r_val, :].astype(out_dtype, copy=False))
    return u_orb, v_orb


@dataclass(frozen=True)
class OrbitResidentProjectedTables:
    """Compact canonical-orbit projected List 1 tables avoiding 139-case expansion.

    Stores only the canonical orbit matrices ``T_orbits`` of shape
    ``(n_orbits_total, n_src, n_tgt)`` (or sparse/dict orbit-level SVD factors
    and/or FP16 packed orbits) together with 1-byte per-case 6-bit :math:`B_d`
    group codes ``case_b_code_u8`` and tiny parity/permutation tables.
    """

    dim: int
    n_src: int
    n_tgt: int
    n_comp_cases: int
    n_orbits_total: int
    symmetry_mode: str
    dtype: np.dtype[Any]
    T_orbits_host: dict[int, np.ndarray] | None
    T_orbits_dev: dict[int, Any] | None
    case_orbit_id: np.ndarray
    case_b_code_u8: np.ndarray
    case_tgt_transform_id: np.ndarray
    src_mode_parity: np.ndarray
    tgt_mode_parity: np.ndarray
    src_perm_gather: np.ndarray
    tgt_perm_mats: tuple[np.ndarray | None, ...]
    T_orbits_packed_dev: Any = None
    T_orbits_fp16_bits_host: dict[int, np.ndarray] | None = None
    T_orbits_fp16_scales_host: dict[int, np.ndarray] | None = None
    T_orbits_fp16_bits_dev: dict[int, Any] | None = None
    T_orbits_fp16_scales_dev: dict[int, Any] | None = None
    svd_orbits_host: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    svd_orbits_dev: dict[int, tuple[Any, Any]] | None = None
    svd_orbit_ranks: dict[int, int] = field(default_factory=dict)
    src_mode_parity_dev: Any = None
    tgt_mode_parity_dev: Any = None
    src_perm_gather_dev: Any = None
    src_perm_rows_dev: tuple[Any, ...] = ()
    tgt_perm_mats_dev: tuple[Any, ...] = ()
    dense_expanded_bytes: int = 0
    orbit_table_bytes: int = 0
    orbit_device_bytes: int = 0

    @property
    def vram_reduction_ratio(self) -> float:
        """Ratio of expanded all-case table bytes to compact orbit-resident bytes."""
        denom = (
            self.orbit_device_bytes
            if self.orbit_device_bytes > 0
            else self.orbit_table_bytes
        )
        return float(self.dense_expanded_bytes) / float(max(denom, 1))

    @property
    def uses_fp16(self) -> bool:
        """Whether dense canonical orbits use per-column rescaled binary16."""
        return (
            self.T_orbits_fp16_bits_dev is not None
            or self.T_orbits_fp16_bits_host is not None
        )

    @property
    def uses_svd(self) -> bool:
        """Whether at least one canonical orbit is stored in low-rank SVD form."""
        return bool(self.svd_orbit_ranks)

    def to_device(
        self, queue: Any, *, keep_host: bool = False
    ) -> OrbitResidentProjectedTables:
        """Upload canonical orbit matrices and compact metadata to OpenCL *queue*."""
        import pyopencl.array as cla

        dev_bytes = 0
        t_orbs_packed_dev: Any = self.T_orbits_packed_dev
        t_orbs_dev: dict[int, Any] | None = None
        if self.T_orbits_dev is not None:
            t_orbs_dev = self.T_orbits_dev
            if t_orbs_packed_dev is not None:
                dev_bytes += int(t_orbs_packed_dev.nbytes)
            else:
                dev_bytes += sum(int(a.nbytes) for a in t_orbs_dev.values())
        elif self.T_orbits_host is not None:
            if (
                len(self.T_orbits_host) == self.n_orbits_total
                and self.n_orbits_total > 0
                and not self.uses_svd
                and not self.uses_fp16
            ):
                stacked = np.ascontiguousarray(
                    np.stack(
                        [self.T_orbits_host[i] for i in range(self.n_orbits_total)],
                        axis=0,
                    )
                )
                t_orbs_packed_dev = cla.to_device(queue, stacked)
                t_orbs_dev = {
                    oid: t_orbs_packed_dev[oid]
                    for oid in range(self.n_orbits_total)
                }
                dev_bytes += int(t_orbs_packed_dev.nbytes)
            else:
                t_orbs_dev = {
                    oid: cla.to_device(queue, np.ascontiguousarray(arr))
                    for oid, arr in self.T_orbits_host.items()
                }
                dev_bytes += sum(int(a.nbytes) for a in t_orbs_dev.values())

        fp16_bits_dev: dict[int, Any] | None = None
        fp16_scales_dev: dict[int, Any] | None = None
        if (
            self.T_orbits_fp16_bits_dev is not None
            and self.T_orbits_fp16_scales_dev is not None
        ):
            fp16_bits_dev = self.T_orbits_fp16_bits_dev
            fp16_scales_dev = self.T_orbits_fp16_scales_dev
            dev_bytes += sum(int(a.nbytes) for a in fp16_bits_dev.values())
            dev_bytes += sum(int(a.nbytes) for a in fp16_scales_dev.values())
        elif (
            self.T_orbits_fp16_bits_host is not None
            and self.T_orbits_fp16_scales_host is not None
        ):
            fp16_bits_dev = {
                oid: cla.to_device(queue, np.ascontiguousarray(arr))
                for oid, arr in self.T_orbits_fp16_bits_host.items()
            }
            fp16_scales_dev = {
                oid: cla.to_device(queue, np.ascontiguousarray(arr))
                for oid, arr in self.T_orbits_fp16_scales_host.items()
            }
            dev_bytes += sum(int(a.nbytes) for a in fp16_bits_dev.values())
            dev_bytes += sum(int(a.nbytes) for a in fp16_scales_dev.values())

        svd_dev: dict[int, tuple[Any, Any]] | None = None
        if self.svd_orbits_dev is not None:
            svd_dev = self.svd_orbits_dev
            dev_bytes += sum(int(u.nbytes + v.nbytes) for u, v in svd_dev.values())
        elif self.svd_orbits_host is not None:
            svd_dev = {
                oid: (
                    cla.to_device(queue, np.ascontiguousarray(u)),
                    cla.to_device(queue, np.ascontiguousarray(v)),
                )
                for oid, (u, v) in self.svd_orbits_host.items()
            }
            dev_bytes += sum(int(u.nbytes + v.nbytes) for u, v in svd_dev.values())

        src_par_dev = (
            self.src_mode_parity_dev
            if self.src_mode_parity_dev is not None
            else cla.to_device(
                queue, np.ascontiguousarray(self.src_mode_parity, dtype=np.uint8)
            )
        )
        tgt_par_dev = (
            self.tgt_mode_parity_dev
            if self.tgt_mode_parity_dev is not None
            else cla.to_device(
                queue, np.ascontiguousarray(self.tgt_mode_parity, dtype=np.uint8)
            )
        )
        src_gather_dev = (
            self.src_perm_gather_dev
            if self.src_perm_gather_dev is not None
            else cla.to_device(
                queue, np.ascontiguousarray(self.src_perm_gather, dtype=np.int32)
            )
        )
        src_perm_rows_dev = (
            self.src_perm_rows_dev
            if self.src_perm_rows_dev
            else tuple(
                src_gather_dev[p_i] for p_i in range(int(src_gather_dev.shape[0]))
            )
        )
        dev_bytes += int(
            src_par_dev.nbytes + tgt_par_dev.nbytes + src_gather_dev.nbytes
        )

        if self.tgt_perm_mats_dev:
            tgt_mats_dev = self.tgt_perm_mats_dev
        else:
            from volumential.fmm.pde_conforming.basis import _pack_parity_matrix

            tgt_mats_dev = tuple(
                None
                if mat is None
                else _pack_parity_matrix(
                    queue, np.ascontiguousarray(mat, dtype=self.dtype)
                )
                for mat in self.tgt_perm_mats
            )
        for pmat in tgt_mats_dev:
            if pmat is not None:
                dev_bytes += int(
                    pmat.mat_vals_dev.nbytes
                    + pmat.row_starts_dev.nbytes
                    + pmat.col_idx_dev.nbytes
                )

        fp16_b_keep = self.T_orbits_fp16_bits_host if keep_host else None
        fp16_s_keep = self.T_orbits_fp16_scales_host if keep_host else None
        return OrbitResidentProjectedTables(
            dim=self.dim,
            n_src=self.n_src,
            n_tgt=self.n_tgt,
            n_comp_cases=self.n_comp_cases,
            n_orbits_total=self.n_orbits_total,
            symmetry_mode=self.symmetry_mode,
            dtype=self.dtype,
            T_orbits_host=self.T_orbits_host if keep_host else None,
            T_orbits_dev=t_orbs_dev,
            case_orbit_id=self.case_orbit_id,
            case_b_code_u8=self.case_b_code_u8,
            case_tgt_transform_id=self.case_tgt_transform_id,
            src_mode_parity=self.src_mode_parity,
            tgt_mode_parity=self.tgt_mode_parity,
            src_perm_gather=self.src_perm_gather,
            tgt_perm_mats=self.tgt_perm_mats,
            T_orbits_packed_dev=t_orbs_packed_dev,
            T_orbits_fp16_bits_host=fp16_b_keep,
            T_orbits_fp16_scales_host=fp16_s_keep,
            T_orbits_fp16_bits_dev=fp16_bits_dev,
            T_orbits_fp16_scales_dev=fp16_scales_dev,
            svd_orbits_host=self.svd_orbits_host if keep_host else None,
            svd_orbits_dev=svd_dev,
            svd_orbit_ranks=self.svd_orbit_ranks,
            src_mode_parity_dev=src_par_dev,
            tgt_mode_parity_dev=tgt_par_dev,
            src_perm_gather_dev=src_gather_dev,
            src_perm_rows_dev=src_perm_rows_dev,
            tgt_perm_mats_dev=tgt_mats_dev,
            dense_expanded_bytes=self.dense_expanded_bytes,
            orbit_table_bytes=self.orbit_table_bytes,
            orbit_device_bytes=dev_bytes,
        )


def build_orbit_resident_projected_tables(
    *,
    dim: int,
    q: int,
    keys_by_orbit: Mapping[tuple[int, int], Sequence[tuple[int, int, int]]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    orbit_meta: Any,
    c_to_tbl: np.ndarray,
    v_src: np.ndarray,
    modes_src_act: Sequence[tuple[int, ...]],
    p_tgt_unit: np.ndarray | None,
    p_tgt_by_lev: Mapping[int, np.ndarray],
    tgt_parities: Sequence[int],
    tgt_perm_mats_unit: Sequence[np.ndarray | None] | None,
    tgt_perm_mats_by_lev: Mapping[int, Sequence[np.ndarray | None]],
    is_homogeneous: bool,
    self_cids: set[int],
    tables: Sequence[Any],
    s_up_unit_by_alpha: Mapping[Any, tuple[np.ndarray, np.ndarray]],
    s_up_lev_by_alpha: Mapping[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any,
    d_sgn: float,
    up_pow: int,
    inv_scale_factor: float,
    out_dtype: Any,
    n_comp_cases: int,
    allow_sd: bool = True,
    svd_tol: float | None = None,
    svd_rank_ratio: float = 0.65,
    use_fp16_storage: bool = False,
    queue: Any = None,
    keep_host: bool = False,
) -> OrbitResidentProjectedTables:
    """Build compact :class:`OrbitResidentProjectedTables` without expanding cases.

    Projects each canonical orbit matrix once into
    ``T_orb = V_src^T M_c^{(c)} P_tgt^T`` (in full :math:`B_d` mode when both
    source and target bases are :math:`S_d`-equivariant, falling back seamlessly
    to :math:`\\mathbb{Z}_2^d` reflection orbits otherwise). Optionally applies
    orbit-level low-rank SVD compression and/or per-column rescaled FP16
    packing, and uploads to *queue* when supplied.
    """
    from volumential._runtime.precision import per_box_rescale
    from volumential.fmm.pde_conforming.basis import (
        _BD_PERMS,
        bd_grid_node_perm,
        build_bd_source_mode_maps,
        encode_bd_code,
        infer_bd_code_from_node_perm,
    )

    dim_i, q_i = int(dim), int(q)
    n_q, n_src = int(v_src.shape[0]), int(v_src.shape[1])
    out_dt = np.dtype(out_dtype)
    if p_tgt_unit is not None:
        n_tgt = int(p_tgt_unit.shape[0])
    elif p_tgt_by_lev:
        n_tgt = int(next(iter(p_tgt_by_lev.values())).shape[0])
    else:
        n_tgt = len(tgt_parities)

    c_to_tbl_i = np.asarray(c_to_tbl, dtype=np.int64)
    tbl_to_c = np.empty(n_q, dtype=np.int64)
    tbl_to_c[c_to_tbl_i] = np.arange(n_q, dtype=np.int64)

    src_par_i32, src_perm_gather, is_sd_src = build_bd_source_mode_maps(
        modes_src_act, dim_i
    )
    src_par_u8 = np.ascontiguousarray(src_par_i32, dtype=np.uint8)
    tgt_par_u8 = np.ascontiguousarray(tgt_parities, dtype=np.uint8)

    perms = _BD_PERMS[dim_i]
    n_perms = len(perms)

    def _p_tgt_for(tgt_lv: int) -> np.ndarray:
        p_use = p_tgt_unit if is_homogeneous else p_tgt_by_lev[tgt_lv]
        assert p_use is not None
        return p_use

    def _tgt_perm_mats_for(tgt_lv: int) -> Sequence[np.ndarray | None] | None:
        if is_homogeneous:
            return tgt_perm_mats_unit
        return tgt_perm_mats_by_lev.get(tgt_lv)

    active_lvs = {
        tgt_lv for items in keys_by_orbit.values() for _, tgt_lv, _ in items
    }
    all_sd_tgt = bool(allow_sd) and is_sd_src and bool(active_lvs)
    if all_sd_tgt:
        for lv in active_lvs:
            mats_lv = _tgt_perm_mats_for(lv)
            if mats_lv is None or len(mats_lv) != n_perms or any(
                mats_lv[p_i] is None for p_i in range(1, n_perms)
            ):
                all_sd_tgt = False
                break

    symmetry_mode = "bd" if all_sd_tgt else "z2"
    id_perm = tuple(range(dim_i))

    # Map each unique (tgt_lv, perm_idx) to a compact post-transform id (0 = id)
    tgt_perm_mats_list: list[np.ndarray | None] = [None]
    tgt_tf_lookup: dict[tuple[int, int], int] = {}

    def _get_tgt_tf_id(tgt_lv: int, perm_idx: int) -> int:
        if perm_idx == 0 or symmetry_mode != "bd":
            return 0
        key_tf = (0 if is_homogeneous else int(tgt_lv), int(perm_idx))
        existing = tgt_tf_lookup.get(key_tf)
        if existing is not None:
            return existing
        mats_lv = _tgt_perm_mats_for(tgt_lv)
        assert mats_lv is not None
        mat_p = mats_lv[perm_idx]
        if mat_p is None:
            tgt_tf_lookup[key_tf] = 0
            return 0
        tf_id = len(tgt_perm_mats_list)
        tgt_perm_mats_list.append(np.ascontiguousarray(mat_p, dtype=out_dt))
        tgt_tf_lookup[key_tf] = tf_id
        return tf_id

    n_cases_i = int(n_comp_cases)
    case_orbit_id = np.zeros(n_cases_i, dtype=np.int32)
    case_b_code_u8 = np.zeros(n_cases_i, dtype=np.uint8)
    case_tgt_tf_id = np.zeros(n_cases_i, dtype=np.int32)

    t_orbits_host: dict[int, np.ndarray] = {}
    svd_orbits_host: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    svd_orbit_ranks: dict[int, int] = {}
    fp16_bits_host: dict[int, np.ndarray] = {}
    fp16_scales_host: dict[int, np.ndarray] = {}
    self_proj_by_lev: dict[int, np.ndarray] = {}

    next_slot = 0
    for (tlev, oid), orbit_items in keys_by_orbit.items():
        if not orbit_items:
            continue
        mc_tbl = unpack_orbit_matrix(tlev, oid)
        if out_dt.kind != "c" and np.iscomplexobj(mc_tbl):
            max_im = float(np.max(np.abs(np.imag(mc_tbl)))) if mc_tbl.size else 0.0
            max_re = float(np.max(np.abs(np.real(mc_tbl)))) if mc_tbl.size else 1.0
            scale = max(max_re, 1.0)
            if max_im > 1e-12 * scale:
                raise ValueError(
                    f"orbit matrix (tlev={tlev}, oid={oid}) has non-negligible "
                    f"imaginary part ({max_im:.2e}) for real dtype {out_dt}"
                )
            mc_tbl = np.ascontiguousarray(np.real(mc_tbl), dtype=np.float64)
        mc_canon = np.ascontiguousarray(mc_tbl[np.ix_(c_to_tbl_i, c_to_tbl_i)])

        decoded_items: list[
            tuple[int, int, int, int, int, int, np.ndarray]
        ] = []
        for idx_k, tgt_lv, cid in orbit_items:
            fwd_c = tbl_to_c[orbit_meta.case_fwd_perm[cid][c_to_tbl_i]]
            b_code = infer_bd_code_from_node_perm(fwd_c, q_i, dim_i)
            perm_idx = b_code >> 3
            refl_in = b_code & 7
            decoded_items.append(
                (idx_k, tgt_lv, cid, b_code, perm_idx, refl_in, fwd_c)
            )

        # Group by (tgt_lv) in B_d mode or (tgt_lv, perm_idx) in Z_2^d mode.
        # Self cases always take their own canonical slot (b_code = 0).
        groups: dict[
            tuple[int, int, bool],
            list[tuple[int, int, int, int, int, int, np.ndarray]],
        ] = {}
        for rec in decoded_items:
            idx_k, tgt_lv, cid, b_code, perm_idx, refl_in, fwd_c = rec
            is_self = cid in self_cids
            lv_key = 0 if is_homogeneous else int(tgt_lv)
            sub_k = (
                cid
                if is_self
                else (0 if symmetry_mode == "bd" else perm_idx)
            )
            groups.setdefault((lv_key, sub_k, is_self), []).append(rec)

        for (_lv_k, grp_sub, is_self), grp_recs in groups.items():
            slot = next_slot
            next_slot += 1
            rep_tgt_lv = grp_recs[0][1]
            p_tgt_use = _p_tgt_for(rep_tgt_lv)

            if is_self:
                _idx_k0, tgt_lv0, cid0, _bc0, _pi0, _ri0, fwd_c0 = grp_recs[0]
                inv_c0 = np.argsort(fwd_c0)
                v_p = v_src[inv_c0, :]
                p_pt = p_tgt_use[:, inv_c0].T
                r_t = (
                    (v_p.T @ (mc_canon @ p_pt))
                    if n_tgt <= n_src
                    else ((v_p.T @ mc_canon) @ p_pt)
                )
                self_proj = self_proj_by_lev.get(tgt_lv0)
                if self_proj is None:
                    s_act = (
                        s_up_unit_by_alpha[d_alpha][0]
                        if is_homogeneous
                        else s_up_lev_by_alpha[(tgt_lv0, d_alpha)][0]
                    )
                    self_proj = np.ascontiguousarray((p_tgt_use @ s_act).T)
                    self_proj_by_lev[tgt_lv0] = self_proj
                r_t = r_t - (
                    float(orbit_meta.case_sign[cid0])
                    * float(d_sgn)
                    * (float(tables[tlev].source_box_extent) ** up_pow)
                ) * self_proj
                t_orb = np.ascontiguousarray(
                    (inv_scale_factor * r_t).astype(out_dt, copy=False)
                )
                for idx_k, _tlv, _cid, _bc, _pi, _ri, _fc in grp_recs:
                    case_orbit_id[idx_k] = slot
                    case_b_code_u8[idx_k] = 0
                    case_tgt_tf_id[idx_k] = 0
            elif symmetry_mode == "bd":
                r_t = (
                    (v_src.T @ (mc_canon @ p_tgt_use.T))
                    if n_tgt <= n_src
                    else ((v_src.T @ mc_canon) @ p_tgt_use.T)
                )
                t_orb = np.ascontiguousarray(
                    (inv_scale_factor * r_t).astype(out_dt, copy=False)
                )
                for idx_k, tgt_lv, _cid, b_code, perm_idx, _ri, _fc in grp_recs:
                    case_orbit_id[idx_k] = slot
                    case_b_code_u8[idx_k] = np.uint8(b_code)
                    case_tgt_tf_id[idx_k] = _get_tgt_tf_id(tgt_lv, perm_idx)
            else:
                # Z_2^d fallback: bake pure axis permutation pi into canonical slot
                pi_tup = perms[grp_sub]
                fwd_pi = bd_grid_node_perm(q_i, dim_i, pi_tup, 0)
                inv_pi = np.argsort(fwd_pi)
                v_p = v_src[inv_pi, :]
                p_pt = p_tgt_use[:, inv_pi].T
                r_t = (
                    (v_p.T @ (mc_canon @ p_pt))
                    if n_tgt <= n_src
                    else ((v_p.T @ mc_canon) @ p_pt)
                )
                t_orb = np.ascontiguousarray(
                    (inv_scale_factor * r_t).astype(out_dt, copy=False)
                )
                for idx_k, _tlv, _cid, _bc, _pi_i, refl_in, _fc in grp_recs:
                    refl_out = _permute_refl_mask_out(refl_in, pi_tup)
                    case_orbit_id[idx_k] = slot
                    case_b_code_u8[idx_k] = np.uint8(
                        encode_bd_code(id_perm, refl_out)
                    )
                    case_tgt_tf_id[idx_k] = 0

            compressed_svd = None
            if svd_tol is not None and not is_self:
                compressed_svd = _svd_compress_orbit_matrix(
                    t_orb,
                    svd_tol=float(svd_tol),
                    svd_rank_ratio=float(svd_rank_ratio),
                    out_dtype=out_dt,
                )
            if compressed_svd is not None:
                u_o, v_o = compressed_svd
                svd_orbits_host[slot] = (u_o, v_o)
                svd_orbit_ranks[slot] = int(u_o.shape[1])
            elif use_fp16_storage and out_dt == np.dtype(np.float32):
                f16_t, sc_col = per_box_rescale(
                    np.ascontiguousarray(t_orb.T, dtype=np.float32)
                )
                fp16_bits_host[slot] = np.ascontiguousarray(f16_t.T.view(np.uint16))
                fp16_scales_host[slot] = np.ascontiguousarray(
                    sc_col, dtype=np.float32
                )
            else:
                t_orbits_host[slot] = t_orb

    if symmetry_mode != "bd":
        src_perm_gather = np.broadcast_to(
            np.arange(n_src, dtype=np.int32)[None, :], (n_perms, n_src)
        ).copy()

    dense_expanded_bytes = n_cases_i * n_src * n_tgt * int(out_dt.itemsize)
    post_mat_bytes = 0
    for mat_p in tgt_perm_mats_list:
        if mat_p is not None:
            n_out = int(mat_p.shape[0])
            if mat_p.size:
                abs_m = np.abs(mat_p)
                row_max = np.max(abs_m, axis=1, keepdims=True)
                col_max = np.max(abs_m, axis=0, keepdims=True)
                nnz = int(
                    np.count_nonzero(abs_m > (1e-14 * np.minimum(row_max, col_max)))
                )
            else:
                nnz = 0
            post_mat_bytes += nnz * (int(out_dt.itemsize) + 4) + (n_out + 1) * 4
    orbit_table_bytes = (
        sum(int(a.nbytes) for a in t_orbits_host.values())
        + sum(int(u.nbytes + v.nbytes) for u, v in svd_orbits_host.values())
        + sum(int(a.nbytes) for a in fp16_bits_host.values())
        + sum(int(a.nbytes) for a in fp16_scales_host.values())
        + int(src_par_u8.nbytes + tgt_par_u8.nbytes + src_perm_gather.nbytes)
        + post_mat_bytes
    )

    result = OrbitResidentProjectedTables(
        dim=dim_i,
        n_src=n_src,
        n_tgt=n_tgt,
        n_comp_cases=n_cases_i,
        n_orbits_total=next_slot,
        symmetry_mode=symmetry_mode,
        dtype=out_dt,
        T_orbits_host=t_orbits_host if t_orbits_host else None,
        T_orbits_dev=None,
        case_orbit_id=case_orbit_id,
        case_b_code_u8=case_b_code_u8,
        case_tgt_transform_id=case_tgt_tf_id,
        src_mode_parity=src_par_u8,
        tgt_mode_parity=tgt_par_u8,
        src_perm_gather=src_perm_gather,
        tgt_perm_mats=tuple(tgt_perm_mats_list),
        T_orbits_fp16_bits_host=fp16_bits_host if fp16_bits_host else None,
        T_orbits_fp16_scales_host=fp16_scales_host if fp16_scales_host else None,
        svd_orbits_host=svd_orbits_host if svd_orbits_host else None,
        svd_orbit_ranks=svd_orbit_ranks,
        dense_expanded_bytes=dense_expanded_bytes,
        orbit_table_bytes=orbit_table_bytes,
        orbit_device_bytes=0,
    )
    if queue is not None:
        return result.to_device(queue, keep_host=keep_host)
    return result


__all__ = [
    "PROJECTED_CACHE_SCHEMA_VERSION",
    "OrbitResidentProjectedTables",
    "ProjectedTableCache",
    "ProjectedTableKey",
    "ProjectedTablePayload",
    "build_orbit_resident_projected_tables",
    "default_projected_cache_dir",
    "get_or_build_projected_table",
    "get_use_projected_cache",
    "is_orbit_svd_profitable",
    "load_projected_table",
    "make_projected_table_key",
    "parallel_unpack_orbits",
    "project_orbits_to_cases_parallel",
    "projected_cache_enabled",
    "save_projected_table",
    "set_use_projected_cache",
]
