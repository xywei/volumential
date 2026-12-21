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


__all__ = [
    "PROJECTED_CACHE_SCHEMA_VERSION",
    "ProjectedTableCache",
    "ProjectedTableKey",
    "ProjectedTablePayload",
    "default_projected_cache_dir",
    "get_or_build_projected_table",
    "get_use_projected_cache",
    "load_projected_table",
    "make_projected_table_key",
    "parallel_unpack_orbits",
    "project_orbits_to_cases_parallel",
    "projected_cache_enabled",
    "save_projected_table",
    "set_use_projected_cache",
]
