# SPDX-License-Identifier: MIT
"""Atomic binary projected-table cache and parallel orbit projection helpers."""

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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np


logger = logging.getLogger(__name__)
PROJECTED_CACHE_SCHEMA_VERSION = 1

_MAGIC = b"VPTBL001"
_FIXED_HEADER_STRUCT = struct.Struct("<8sQ32s")
_ALIGNMENT = 64
_HASH_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_PROJECTED_SUBDIR = "projected_tables"
_ENV_CACHE_DIR = "VOLUMENTIAL_PROJECTED_CACHE_DIR"
_ENV_USE_CACHE = "VOLUMENTIAL_USE_PROJECTED_CACHE"
_TOGGLE_LOCK = threading.RLock()
_TOGGLE_STATE: dict[str, bool | None] = {"override": None}
_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS: dict[str, threading.RLock] = {}


class _CorruptCacheError(ValueError):
    """Internal exception raised when an on-disk cache file fails validation."""


def _require(cond: bool, msg: str) -> None:
    """Raise :class:`_CorruptCacheError` with *msg* when *cond* is false."""
    if not cond:
        raise _CorruptCacheError(msg)


def _check_bool(val: Any, name: str, *, allow_none: bool = False) -> None:
    """Validate that *val* is a ``bool`` (or ``None`` if *allow_none*)."""
    if not ((allow_none and val is None) or isinstance(val, bool)):
        raise TypeError(f"{name} must be a bool, got {type(val).__name__}")


def _parallel_map(
    fn: Callable[[Any], Any], items: Sequence[Any], max_workers: int | None
) -> list[Any]:
    """Evaluate *fn* over *items* sequentially or on a bounded thread pool."""
    if not items:
        return []
    if max_workers is not None:
        if int(max_workers) < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        workers = min(int(max_workers), len(items))
    else:
        workers = min(len(items), os.cpu_count() or 1, 8)
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def get_use_projected_cache() -> bool:
    """Return the thread-safe default state of ``use_projected_cache``."""
    with _TOGGLE_LOCK:
        if _TOGGLE_STATE["override"] is not None:
            return _TOGGLE_STATE["override"]
    raw = os.environ.get(_ENV_USE_CACHE, "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def set_use_projected_cache(enabled: bool | None) -> None:
    """Set (or reset with ``None``) the process-wide projected cache toggle."""
    _check_bool(enabled, "use_projected_cache", allow_none=True)
    with _TOGGLE_LOCK:
        _TOGGLE_STATE["override"] = enabled


@contextmanager
def projected_cache_enabled(enabled: bool) -> Iterator[None]:
    """Context manager temporarily overriding ``use_projected_cache``."""
    _check_bool(enabled, "enabled")
    with _TOGGLE_LOCK:
        prev, _TOGGLE_STATE["override"] = _TOGGLE_STATE["override"], enabled
    try:
        yield
    finally:
        with _TOGGLE_LOCK:
            _TOGGLE_STATE["override"] = prev


def default_projected_cache_dir(
    table_cache_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the directory used to store projected binary table caches."""
    if table_cache_path is not None:
        raw = Path(os.fspath(table_cache_path))
        is_db = raw.suffix.lower() in (".sqlite", ".sqlite3", ".db")
        return (raw.parent if is_db else raw) / _PROJECTED_SUBDIR
    if env_dir := os.environ.get(_ENV_CACHE_DIR, "").strip():
        return Path(os.path.expanduser(env_dir))
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(os.path.expanduser(xdg)) if xdg else Path.home() / ".cache"
    primary = base / "volumential"
    with suppress(OSError):
        primary.mkdir(parents=True, exist_ok=True)
        if os.access(primary, os.W_OK | os.X_OK):
            return primary / _PROJECTED_SUBDIR
    uid = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
    fallback = Path(tempfile.gettempdir()) / f"volumential{uid}"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback / _PROJECTED_SUBDIR


def _sanitize_value(value: Any, *, for_key: bool, field_name: str) -> Any:
    """Sanitize path-free key or JSON metadata *value*."""
    if isinstance(value, os.PathLike):
        raise TypeError(f"os.PathLike forbidden in cache {field_name}")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    def _hx(x: float) -> str:
        """Format finite or NaN float as canonical hex string."""
        return "nan" if math.isnan(x) else (0.0 if x == 0.0 else x).hex()

    if isinstance(value, (float, np.floating)):
        f = float(value)
        return {"__float__": _hx(f)} if for_key else f
    if for_key and isinstance(value, (complex, np.complexfloating)):
        c = complex(value)
        return {"__complex__": [_hx(c.real), _hx(c.imag)]}
    if for_key and isinstance(value, np.dtype):
        return {"__dtype__": value.newbyteorder("<").str}
    if for_key and isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        if arr.dtype.kind == "O":
            raise TypeError("object-dtype numpy arrays forbidden in cache keys")
        if arr.dtype.kind != "U":
            arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
            raw, dt_s = arr.tobytes(order="C"), arr.dtype.str
        else:
            raw, dt_s = b"\x00".join(str(s).encode() for s in arr.ravel()), "U"
        return {
            "__ndarray__": {
                "shape": [int(s) for s in arr.shape], "dtype": dt_s,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        }
    if isinstance(value, Mapping):
        if for_key:
            return [
                [str(k), _sanitize_value(v, for_key=True, field_name=field_name)]
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            ]
        return {
            str(k): _sanitize_value(v, for_key=False, field_name=field_name)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _sanitize_value(v, for_key=for_key, field_name=field_name)
            for v in value
        ]
    if for_key and isinstance(value, (set, frozenset)):
        return sorted(
            [_sanitize_value(v, for_key=True, field_name=field_name) for v in value],
            key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")),
        )
    raise TypeError(f"Unsupported type {type(value).__name__!r} in {field_name}")


def _freeze_canonical(value: Any) -> Any:
    """Convert canonical JSON containers into hashable nested tuples."""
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
    """Canonical path-free identity for a cached projected List 1 table."""

    pde_key: str
    dim: int
    q: int
    harm_deg: int
    dtype: str
    extra_key: tuple[Any, ...] = ()
    schema_version: int = PROJECTED_CACHE_SCHEMA_VERSION

    def _canonical_payload_bytes(self) -> bytes:
        """Encode canonical JSON bytes representing this cache key."""
        obj = {
            "pde_key": self.pde_key, "dim": int(self.dim), "q": int(self.q),
            "harm_deg": int(self.harm_deg), "dtype": self.dtype,
            "extra_key": self.extra_key, "schema_version": int(self.schema_version),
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
    pde_key: str, dim: int, q: int, harm_deg: int, dtype: Any, *,
    extra_key: Any = None, schema_version: int = PROJECTED_CACHE_SCHEMA_VERSION,
) -> ProjectedTableKey:
    """Construct a validated, path-free :class:`ProjectedTableKey`."""
    pde_str = str(pde_key).strip()
    dim_i, q_i, h_i, sv_i = int(dim), int(q), int(harm_deg), int(schema_version)
    if not pde_str or dim_i <= 0 or q_i <= 0 or h_i < 0 or sv_i <= 0:
        raise ValueError(
            f"invalid cache key ({pde_str!r}, {dim_i}, {q_i}, {h_i}, {sv_i})"
        )
    np_dt = np.dtype(dtype)
    if np_dt.kind == "O":
        raise TypeError("object dtype is not supported for projected table cache")
    if extra_key is None:
        frozen: tuple[Any, ...] = ()
    else:
        san = _sanitize_value(extra_key, for_key=True, field_name="extra_key")
        frz = _freeze_canonical(san)
        frozen = frz if isinstance(frz, tuple) else (frz,)
    return ProjectedTableKey(
        pde_str, dim_i, q_i, h_i, np_dt.newbyteorder("<").str, frozen, sv_i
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
    """Coerce raw array or payload into a :class:`ProjectedTablePayload`."""
    if not isinstance(payload, ProjectedTablePayload):
        return ProjectedTablePayload(T_cases=np.asarray(payload), from_cache=False)
    if not copy_containers:
        return payload
    return ProjectedTablePayload(
        payload.T_cases, payload.svd_factors, dict(payload.extra_arrays),
        dict(payload.metadata), False,
    )


def _compute_chunked_root_digest(
    header_bytes: bytes, arrays: Sequence[np.ndarray], *,
    max_workers: int | None = None,
) -> bytes:
    """Compute 32-byte BLAKE2b root digest over header and chunked payloads."""
    chunks = [
        memoryview(arr).cast("B")[s : min(s + _HASH_CHUNK_BYTES, arr.nbytes)]
        for arr in arrays if arr.nbytes > 0
        for s in range(0, arr.nbytes, _HASH_CHUNK_BYTES)
    ]
    digests = _parallel_map(
        lambda c: hashlib.blake2b(c, digest_size=16).digest(), chunks, max_workers
    )
    root = hashlib.blake2b(digest_size=32)
    root.update(header_bytes)
    for d in digests:
        root.update(d)
    return root.digest()


def _pack_payload_manifest(
    key: ProjectedTableKey, payload: ProjectedTablePayload
) -> tuple[dict[str, Any], list[np.ndarray], int]:
    """Pack *payload* arrays into a 64-byte-aligned JSON manifest."""
    arrays_meta: list[dict[str, Any]] = []
    arrays_list: list[np.ndarray] = []
    cur_off = 0

    def _reg(name: str, arr_in: np.ndarray) -> str:
        """Register little-endian contiguous *arr_in* at aligned offset."""
        nonlocal cur_off
        arr = np.ascontiguousarray(arr_in)
        if arr.dtype.kind == "O":
            raise TypeError("object-dtype arrays cannot be stored in cache")
        le_dt = arr.dtype.newbyteorder("<")
        if arr.dtype != le_dt:
            arr = np.ascontiguousarray(arr.astype(le_dt, copy=False))
        cur_off = (cur_off + _ALIGNMENT - 1) & ~(_ALIGNMENT - 1)
        nb = int(arr.nbytes)
        arrays_meta.append({
            "name": name, "dtype": arr.dtype.str,
            "shape": [int(s) for s in arr.shape], "offset": cur_off, "nbytes": nb,
        })
        arrays_list.append(arr)
        cur_off += nb
        return name

    _reg("T_cases", np.asarray(payload.T_cases))
    extra_names = sorted(payload.extra_arrays)
    for name in extra_names:
        if not isinstance(name, str) or not name:
            raise ValueError("extra_arrays keys must be non-empty strings")
        _reg(f"extra/{name}", np.asarray(payload.extra_arrays[name]))

    svd_manifest: list[dict[str, Any]] | None = None
    if payload.svd_factors is not None:
        svd_manifest = []
        s_items = sorted(
            payload.svd_factors.items(),
            key=lambda kv: (
                (0, f"{kv[0]:020d}") if isinstance(kv[0], int) else (1, str(kv[0]))
            ),
        )
        for idx, (rk, rv) in enumerate(s_items):
            if isinstance(rk, (int, np.integer)) and not isinstance(rk, bool):
                entry: dict[str, Any] = {"key_type": "int", "key": int(rk)}
            elif isinstance(rk, str):
                entry = {"key_type": "str", "key": rk}
            else:
                raise TypeError(f"svd_factors key must be int/str, got {type(rk)}")
            if isinstance(rv, np.ndarray):
                entry.update(kind="array", array=_reg(f"svd/{idx}/arr", rv))
            elif isinstance(rv, tuple):
                entry.update(
                    kind="tuple",
                    arrays=[
                        _reg(f"svd/{idx}/t{j}", np.asarray(it))
                        for j, it in enumerate(rv)
                    ],
                )
            elif isinstance(rv, Mapping):
                sa, ss = {}, {}
                for sk in sorted(rv):
                    sv, sk_s = rv[sk], str(sk)
                    if isinstance(sv, np.ndarray):
                        sa[sk_s] = _reg(f"svd/{idx}/d/{sk_s}", sv)
                    else:
                        fn = f"svd_factors[{rk!r}][{sk_s!r}]"
                        ss[sk_s] = _sanitize_value(sv, for_key=False, field_name=fn)
                entry.update(kind="dict", arrays=sa, scalars=ss)
            else:
                raise TypeError(f"invalid svd_factors[{rk!r}] type {type(rv)}")
            svd_manifest.append(entry)

    manifest = {
        "schema_version": int(key.schema_version), "key_digest": key.digest(),
        "key_meta": {
            "pde_key": key.pde_key, "dim": int(key.dim), "q": int(key.q),
            "harm_deg": int(key.harm_deg), "dtype": key.dtype,
        },
        "metadata": _sanitize_value(
            dict(payload.metadata), for_key=False, field_name="metadata"
        ),
        "extra_array_names": extra_names, "arrays": arrays_meta,
        "svd_entries": svd_manifest, "data_nbytes": cur_off,
    }
    return manifest, arrays_list, cur_off


def _write_payload_atomic(
    target_path: Path, key: ProjectedTableKey, payload: ProjectedTablePayload, *,
    max_workers: int | None = None,
) -> None:
    """Write *payload* atomically with 64-byte alignment and BLAKE2b root digest."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    manifest, arrays_list, total_nb = _pack_payload_manifest(key, payload)
    hdr = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(hdr) > _MAX_HEADER_BYTES:
        raise ValueError(f"cache manifest exceeds {_MAX_HEADER_BYTES} bytes")
    digest = _compute_chunked_root_digest(hdr, arrays_list, max_workers=max_workers)
    fixed = _FIXED_HEADER_STRUCT.pack(_MAGIC, len(hdr), digest)
    h_raw = len(fixed) + len(hdr)
    hpad = b"\x00" * (((h_raw + _ALIGNMENT - 1) & ~(_ALIGNMENT - 1)) - h_raw)
    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent, prefix=f".{target_path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(fixed)
            fh.write(hdr)
            if hpad:
                fh.write(hpad)
            written = 0
            for entry, arr in zip(manifest["arrays"], arrays_list, strict=True):
                if (off := int(entry["offset"])) > written:
                    fh.write(b"\x00" * (off - written))
                    written = off
                if arr.nbytes > 0:
                    fh.write(memoryview(arr).cast("B"))
                    written += int(arr.nbytes)
            if written != total_nb:
                raise RuntimeError("Internal size mismatch writing projected cache")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _read_payload_verified(
    path: Path, key: ProjectedTableKey, *, max_workers: int | None = None
) -> ProjectedTablePayload:
    """Read and cryptographically verify a ``.vpt`` cache file."""
    with open(path, "rb") as fh:
        fsize = os.fstat(fh.fileno()).st_size
        _require(fsize >= _FIXED_HEADER_STRUCT.size, "truncated before header")
        fixed = fh.read(_FIXED_HEADER_STRUCT.size)
        _require(len(fixed) == _FIXED_HEADER_STRUCT.size, "short fixed header")
        magic, hlen, exp_dig = _FIXED_HEADER_STRUCT.unpack(fixed)
        _require(magic == _MAGIC and 0 < hlen <= _MAX_HEADER_BYTES, "bad header")
        dstart = (_FIXED_HEADER_STRUCT.size + hlen + _ALIGNMENT - 1) & ~(
            _ALIGNMENT - 1
        )
        _require(fsize >= dstart, "truncated inside header")
        hbytes = fh.read(hlen)
        _require(len(hbytes) == hlen, "short read on JSON manifest")
        try:
            manifest = json.loads(hbytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _CorruptCacheError("corrupt JSON manifest") from exc
        _require(
            isinstance(manifest, dict)
            and manifest.get("schema_version") == int(key.schema_version)
            and manifest.get("key_digest") == key.digest(),
            "manifest schema/key mismatch",
        )
        dnb, ameta = manifest.get("data_nbytes"), manifest.get("arrays")
        _require(
            isinstance(dnb, int) and dnb >= 0 and fsize == dstart + dnb
            and isinstance(ameta, list) and bool(ameta),
            "invalid manifest size/arrays",
        )
        assert isinstance(dnb, int) and isinstance(ameta, list)
        loaded_ord: list[np.ndarray] = []
        loaded_map: dict[str, np.ndarray] = {}
        for entry in ameta:
            _require(isinstance(entry, dict), "malformed array descriptor")
            name, dts, sh_r, off, nb = (
                entry.get(k) for k in ("name", "dtype", "shape", "offset", "nbytes")
            )
            _require(
                isinstance(name, str) and isinstance(dts, str)
                and isinstance(sh_r, list) and isinstance(off, int)
                and isinstance(nb, int) and off >= 0 and nb >= 0 and off + nb <= dnb,
                f"invalid array descriptor for {name!r}",
            )
            try:
                dt = np.dtype(dts)
            except TypeError as exc:
                raise _CorruptCacheError(f"invalid dtype {dts!r}") from exc
            shape = tuple(int(s) for s in sh_r)
            _require(
                dt.kind != "O" and all(s >= 0 for s in shape)
                and int(math.prod(shape)) * dt.itemsize == nb,
                f"invalid array shape/dtype for {name!r}",
            )
            arr = np.empty(shape, dtype=dt)
            if nb > 0:
                fh.seek(dstart + off)
                buf, pos = memoryview(arr).cast("B"), 0
                while pos < len(buf):
                    n_read = fh.readinto(buf[pos:])
                    _require(bool(n_read), "unexpected EOF reading cache array")
                    pos += n_read
            loaded_ord.append(arr)
            loaded_map[name] = arr

    dig = _compute_chunked_root_digest(hbytes, loaded_ord, max_workers=max_workers)
    _require(hmac.compare_digest(dig, exp_dig), "BLAKE2b integrity mismatch")

    def _req_arr(name: Any, label: str) -> np.ndarray:
        """Fetch *name* from loaded arrays and normalize to native byte order."""
        _require(name in loaded_map, f"missing {label} {name!r}")
        a = loaded_map[name]
        if a.dtype.isnative:
            return a
        return np.ascontiguousarray(a.astype(a.dtype.newbyteorder("=")))

    t_cases = _req_arr("T_cases", "manifest array")
    ex_names = manifest.get("extra_array_names", [])
    _require(isinstance(ex_names, list), "malformed extra_array_names")
    extra = {str(en): _req_arr(f"extra/{en}", "extra array") for en in ex_names}

    svd_entries = manifest.get("svd_entries")
    svd_factors: dict[int | str, Any] | None = None
    if svd_entries is not None:
        _require(isinstance(svd_entries, list), "malformed svd_entries")
        svd_factors = {}
        for item in svd_entries:
            _require(isinstance(item, dict), "malformed svd entry")
            kt, rk, kind = item.get("key_type"), item.get("key"), item.get("kind")
            _require(kt in ("int", "str"), f"unknown svd key_type {kt!r}")
            ko: int | str = int(rk) if kt == "int" and rk is not None else str(rk)
            if kind == "array":
                svd_factors[ko] = _req_arr(item.get("array"), "svd array")
            elif kind == "tuple":
                an = item.get("arrays")
                _require(isinstance(an, list), "malformed svd tuple arrays")
                svd_factors[ko] = tuple(_req_arr(a, "svd array") for a in an)
            elif kind == "dict":
                am, sm = item.get("arrays", {}), item.get("scalars", {})
                _require(isinstance(am, dict) and isinstance(sm, dict), "bad dict")
                svd_factors[ko] = {
                    **sm,
                    **{str(sk): _req_arr(a, "svd array") for sk, a in am.items()},
                }
            else:
                raise _CorruptCacheError(f"unknown svd entry kind {kind!r}")

    metadata = manifest.get("metadata", {})
    _require(isinstance(metadata, dict), "malformed metadata")
    return ProjectedTablePayload(t_cases, svd_factors, extra, metadata, True)


class ProjectedTableCache:
    """Thread-safe, atomic disk cache for projected PDE-conforming tables."""

    def __init__(
        self, cache_dir: str | os.PathLike[str] | None = None, *,
        table_cache_path: str | os.PathLike[str] | None = None,
        use_projected_cache: bool = True, max_workers: int | None = None,
    ) -> None:
        """Initialize projected table cache backed by *cache_dir*."""
        _check_bool(use_projected_cache, "use_projected_cache")
        if max_workers is not None and int(max_workers) < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self._cache_dir = (
            Path(os.fspath(cache_dir)) if cache_dir is not None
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
        _check_bool(value, "use_projected_cache")
        with self._lock:
            self._use_projected_cache = value

    def _target_path(
        self, key: ProjectedTableKey, override: bool | None
    ) -> Path | None:
        """Return cache file path for *key* if enabled, else ``None``."""
        _check_bool(override, "use_projected_cache", allow_none=True)
        enabled = (
            override if override is not None
            else (self.use_projected_cache and get_use_projected_cache())
        )
        return (self._cache_dir / key.filename()) if enabled else None

    def cache_path(self, key: ProjectedTableKey) -> Path:
        """Return the on-disk path for *key*."""
        return self._cache_dir / key.filename()

    def load(
        self, key: ProjectedTableKey, *, use_projected_cache: bool | None = None
    ) -> ProjectedTablePayload | None:
        """Load and verify a cached projected table for *key*, or ``None``."""
        path = self._target_path(key, use_projected_cache)
        if path is None or not path.exists():
            return None
        try:
            return _read_payload_verified(path, key, max_workers=self._max_workers)
        except (_CorruptCacheError, OSError) as exc:
            logger.warning("Cache %s invalid (%s); discarding.", path.name, exc)
            with suppress(OSError):
                path.unlink(missing_ok=True)
            return None

    def save(
        self, key: ProjectedTableKey, payload: ProjectedTablePayload | np.ndarray, *,
        use_projected_cache: bool | None = None,
    ) -> Path | None:
        """Atomically persist *payload* under *key*, returning its file path."""
        if (path := self._target_path(key, use_projected_cache)) is None:
            return None
        _write_payload_atomic(
            path, key, _coerce_payload(payload), max_workers=self._max_workers
        )
        return path

    def get_or_build(
        self, key: ProjectedTableKey,
        builder: Callable[[], ProjectedTablePayload | np.ndarray], *,
        use_projected_cache: bool | None = None,
    ) -> ProjectedTablePayload:
        """Return cached payload for *key*, or invoke *builder* and cache it."""
        if (path := self._target_path(key, use_projected_cache)) is None:
            return _coerce_payload(builder(), copy_containers=True)
        if (cached := self.load(key, use_projected_cache=True)) is not None:
            return cached
        with _KEY_LOCKS_GUARD:
            lock = _KEY_LOCKS.setdefault(str(path), threading.RLock())
        with lock:
            if (cached := self.load(key, use_projected_cache=True)) is not None:
                return cached
            payload = _coerce_payload(builder())
            payload.from_cache = False
            try:
                _write_payload_atomic(
                    path, key, payload, max_workers=self._max_workers
                )
            except OSError as exc:
                logger.warning("Unable to persist %s (%s).", path.name, exc)
            return payload

    def update_svd_factors(
        self, key: ProjectedTableKey, svd_factors: dict[int | str, Any], *,
        use_projected_cache: bool | None = None,
    ) -> Path | None:
        """Atomically attach or replace ``svd_factors`` on a cached entry."""
        if (path := self._target_path(key, use_projected_cache)) is None:
            return None
        with _KEY_LOCKS_GUARD:
            lock = _KEY_LOCKS.setdefault(str(path), threading.RLock())
        with lock:
            if (ex := self.load(key, use_projected_cache=True)) is None:
                return None
            upd = ProjectedTablePayload(
                ex.T_cases, dict(svd_factors), dict(ex.extra_arrays),
                dict(ex.metadata), False,
            )
            _write_payload_atomic(path, key, upd, max_workers=self._max_workers)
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


def load_projected_table(
    key: ProjectedTableKey, *, cache_dir: str | os.PathLike[str] | None = None,
    table_cache_path: str | os.PathLike[str] | None = None,
    use_projected_cache: bool | None = None, max_workers: int | None = None,
) -> ProjectedTablePayload | None:
    """Convenience wrapper loading a cached projected table for *key*."""
    flag = True if use_projected_cache is None else use_projected_cache
    return ProjectedTableCache(
        cache_dir, table_cache_path=table_cache_path,
        use_projected_cache=flag, max_workers=max_workers,
    ).load(key, use_projected_cache=use_projected_cache)


def save_projected_table(
    key: ProjectedTableKey, payload: ProjectedTablePayload | np.ndarray, *,
    cache_dir: str | os.PathLike[str] | None = None,
    table_cache_path: str | os.PathLike[str] | None = None,
    use_projected_cache: bool | None = None, max_workers: int | None = None,
) -> Path | None:
    """Convenience wrapper atomically saving *payload* under *key*."""
    flag = True if use_projected_cache is None else use_projected_cache
    return ProjectedTableCache(
        cache_dir, table_cache_path=table_cache_path,
        use_projected_cache=flag, max_workers=max_workers,
    ).save(key, payload, use_projected_cache=use_projected_cache)


def get_or_build_projected_table(
    key: ProjectedTableKey,
    builder: Callable[[], ProjectedTablePayload | np.ndarray], *,
    cache_dir: str | os.PathLike[str] | None = None,
    table_cache_path: str | os.PathLike[str] | None = None,
    use_projected_cache: bool | None = None, max_workers: int | None = None,
) -> ProjectedTablePayload:
    """Convenience wrapper loading *key* or invoking *builder* and caching it."""
    flag = True if use_projected_cache is None else use_projected_cache
    return ProjectedTableCache(
        cache_dir, table_cache_path=table_cache_path,
        use_projected_cache=flag, max_workers=max_workers,
    ).get_or_build(key, builder, use_projected_cache=use_projected_cache)


def _project_bilinear(
    v_p: np.ndarray, mc: np.ndarray, p_pt: np.ndarray
) -> np.ndarray:
    """Compute ``v_p.T @ mc @ p_pt`` in optimal contraction order."""
    return (
        (v_p.T @ (mc @ p_pt))
        if p_pt.shape[1] <= v_p.shape[1] else ((v_p.T @ mc) @ p_pt)
    )


def _ensure_real_if_needed(
    arr: np.ndarray, out_dt: np.dtype[Any], label: str
) -> np.ndarray:
    """Strip negligible imaginary part when *out_dt* is real, else raise."""
    if not np.iscomplexobj(arr) or not arr.size:
        return arr
    max_im = float(np.max(np.abs(np.imag(arr))))
    if out_dt.kind == "c" and max_im != 0.0:
        return arr
    scale = max(float(np.max(np.abs(np.real(arr)))), 1.0)
    if out_dt.kind != "c" and max_im > 1e-12 * scale:
        raise ValueError(f"{label} has imag part {max_im:.2e} for {out_dt}")
    return np.ascontiguousarray(np.real(arr), dtype=np.float64)


def _self_particular_term(
    self_proj: dict[int, np.ndarray], tgt_lv: int, p_use: np.ndarray,
    is_homogeneous: bool, s_up_unit: Mapping[Any, tuple[np.ndarray, np.ndarray]],
    s_up_lev: Mapping[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any, scale: float,
) -> np.ndarray:
    """Return scaled own-box particular-solution correction for *tgt_lv*."""
    if tgt_lv not in self_proj:
        s_act = (
            s_up_unit[d_alpha][0] if is_homogeneous
            else s_up_lev[(tgt_lv, d_alpha)][0]
        )
        self_proj[tgt_lv] = np.ascontiguousarray((p_use @ s_act).T)
    return scale * self_proj[tgt_lv]


def parallel_unpack_orbits(
    orbit_keys: Sequence[tuple[int, int]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray], *,
    max_workers: int | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Unpack canonical orbit matrices concurrently using a thread pool."""
    return dict(
        _parallel_map(
            lambda k: (k, unpack_orbit_matrix(k[0], k[1])),
            list(orbit_keys), max_workers,
        )
    )


def project_orbits_to_cases_parallel(
    *, keys_by_orbit: Mapping[tuple[int, int], Sequence[tuple[int, int, int]]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    orbit_meta: Any, c_to_tbl: np.ndarray, v_src: np.ndarray,
    p_h_base_unit: np.ndarray | None, p_h_base_by_lev: Mapping[int, np.ndarray],
    is_homogeneous: bool, self_cids: set[int], tables: Sequence[Any],
    s_up_unit_by_alpha: Mapping[Any, tuple[np.ndarray, np.ndarray]],
    s_up_lev_by_alpha: Mapping[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any, d_sgn: float, up_pow: int, inv_scale_factor: float,
    out_dtype: Any, n_comp_cases: int, n_tgt_h: int, max_workers: int | None = None,
) -> np.ndarray:
    """Project canonical orbit matrices into ``T_cases_T_host`` in parallel."""
    n_q, n_src = int(v_src.shape[0]), int(v_src.shape[1])
    out_dt = np.dtype(out_dtype)
    t_cases_t = np.empty((int(n_comp_cases), n_src, int(n_tgt_h)), dtype=out_dt)
    ar_nq, self_proj = np.arange(n_q, dtype=np.int64), {}
    for items in keys_by_orbit.values():
        for _, tlv, cid in items:
            if cid in self_cids and tlv not in self_proj:
                pu = p_h_base_unit if is_homogeneous else p_h_base_by_lev[tlv]
                assert pu is not None
                _self_particular_term(
                    self_proj, tlv, pu, is_homogeneous, s_up_unit_by_alpha,
                    s_up_lev_by_alpha, d_alpha, 1.0,
                )

    def _project_one(
        item: tuple[tuple[int, int], Sequence[tuple[int, int, int]]]
    ) -> None:
        """Project all cases sharing canonical orbit *(tlev, oid)*."""
        (tlev, oid), items = item
        mc = unpack_orbit_matrix(tlev, oid)
        ext_p = float(tables[tlev].source_box_extent) ** up_pow
        for idx_k, tlv, cid in items:
            inv_p = np.empty(n_q, dtype=np.int64)
            inv_p[orbit_meta.case_fwd_perm[cid][c_to_tbl]] = ar_nq
            pu = p_h_base_unit if is_homogeneous else p_h_base_by_lev[tlv]
            assert pu is not None
            r_t = _project_bilinear(v_src[inv_p], mc, pu[:, inv_p].T)
            if cid in self_cids:
                sc = float(orbit_meta.case_sign[cid]) * d_sgn * ext_p
                r_t = r_t - _self_particular_term(
                    self_proj, tlv, pu, is_homogeneous, s_up_unit_by_alpha,
                    s_up_lev_by_alpha, d_alpha, sc,
                )
            t_cases_t[idx_k] = (inv_scale_factor * r_t).astype(out_dt, copy=False)

    _parallel_map(_project_one, list(keys_by_orbit.items()), max_workers)
    return t_cases_t


def is_orbit_svd_profitable(
    n_src: int, n_tgt: int, rank: int, *, rank_ratio: float = 0.65
) -> bool:
    """Return ``True`` when factored SVD matmul beats dense FLOPs."""
    ns, nt, r = int(n_src), int(n_tgt), int(rank)
    return (
        ns > 0 and nt > 0 and r >= 0
        and r * (ns + nt) < float(rank_ratio) * ns * nt
    )


def _svd_compress_orbit_matrix(
    t_orb: np.ndarray, *, svd_tol: float, svd_rank_ratio: float,
    out_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(U_orb, V_orb)`` if *t_orb* compresses below *svd_rank_ratio*."""
    ns, nt = int(t_orb.shape[0]), int(t_orb.shape[1])
    if not (
        ns > 0 and nt > 0
        and is_orbit_svd_profitable(ns, nt, 1, rank_ratio=svd_rank_ratio)
    ):
        return None
    t_orb = _ensure_real_if_needed(t_orb, np.dtype(out_dtype), "orbit matrix")
    w_dt = np.complex128 if np.iscomplexobj(t_orb) else np.float64
    u_m, s_v, vh_m = np.linalg.svd(np.asarray(t_orb, w_dt), full_matrices=False)
    if s_v.size == 0 or float(s_v[0]) == 0.0:
        return np.zeros((ns, 0), out_dtype), np.zeros((0, nt), out_dtype)
    rv = int(np.sum(s_v > float(svd_tol) * float(s_v[0])))
    if not is_orbit_svd_profitable(ns, nt, rv, rank_ratio=svd_rank_ratio):
        return None
    u_scaled = (u_m[:, :rv] * s_v[None, :rv]).astype(out_dtype, copy=False)
    return (
        np.ascontiguousarray(u_scaled),
        np.ascontiguousarray(vh_m[:rv].astype(out_dtype, copy=False)),
    )


@dataclass(frozen=True)
class OrbitResidentProjectedTables:
    """Compact canonical-orbit projected List 1 tables."""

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
        return float(self.dense_expanded_bytes) / float(
            max(self.orbit_device_bytes or self.orbit_table_bytes, 1)
        )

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

        from volumential.fmm.pde_conforming.basis import _pack_parity_matrix

        def _up(arr: np.ndarray, dt: Any = None) -> Any:
            """Upload contiguous *arr* (optionally cast to *dt*) to *queue*."""
            c = (
                np.ascontiguousarray(arr) if dt is None
                else np.ascontiguousarray(arr, dt)
            )
            return cla.to_device(queue, c)

        def _up_d(dev_c: Any, host_c: Any) -> tuple[Any, int]:
            """Upload optional orbit-array dict and return ``(dev_dict, bytes)``."""
            d = dev_c if dev_c is not None else (
                {k: _up(v) for k, v in host_c.items()}
                if host_c is not None else None
            )
            return d, (sum(int(a.nbytes) for a in d.values()) if d else 0)

        dev_b, t_pk, t_dev = 0, self.T_orbits_packed_dev, self.T_orbits_dev
        if t_dev is not None:
            dev_b += (
                int(t_pk.nbytes) if t_pk is not None
                else sum(int(a.nbytes) for a in t_dev.values())
            )
        elif self.T_orbits_host is not None:
            n_o = self.n_orbits_total
            if (
                len(self.T_orbits_host) == n_o > 0
                and not (self.uses_svd or self.uses_fp16)
            ):
                t_pk = _up(np.stack([self.T_orbits_host[i] for i in range(n_o)]))
                t_dev = {i: t_pk[i] for i in range(n_o)}
                dev_b += int(t_pk.nbytes)
            else:
                t_dev, nb = _up_d(None, self.T_orbits_host)
                dev_b += nb
        fp16_b_d, nb1 = _up_d(
            self.T_orbits_fp16_bits_dev, self.T_orbits_fp16_bits_host
        )
        fp16_s_d, nb2 = _up_d(
            self.T_orbits_fp16_scales_dev, self.T_orbits_fp16_scales_host
        )
        dev_b += nb1 + nb2
        svd_d = self.svd_orbits_dev
        if svd_d is None and self.svd_orbits_host is not None:
            svd_d = {
                k: (_up(u), _up(v)) for k, (u, v) in self.svd_orbits_host.items()
            }
        if svd_d is not None:
            dev_b += sum(int(u.nbytes + v.nbytes) for u, v in svd_d.values())
        sp_d = (
            self.src_mode_parity_dev if self.src_mode_parity_dev is not None
            else _up(self.src_mode_parity, np.uint8)
        )
        tp_d = (
            self.tgt_mode_parity_dev if self.tgt_mode_parity_dev is not None
            else _up(self.tgt_mode_parity, np.uint8)
        )
        sg_d = (
            self.src_perm_gather_dev if self.src_perm_gather_dev is not None
            else _up(self.src_perm_gather, np.int32)
        )
        sr_d = self.src_perm_rows_dev or tuple(
            sg_d[i] for i in range(sg_d.shape[0])
        )
        dev_b += int(sp_d.nbytes + tp_d.nbytes + sg_d.nbytes)
        tm_d = self.tgt_perm_mats_dev or tuple(
            None if m is None
            else _pack_parity_matrix(queue, np.ascontiguousarray(m, self.dtype))
            for m in self.tgt_perm_mats
        )
        dev_b += sum(
            int(
                p.mat_vals_dev.nbytes
                + p.row_starts_dev.nbytes
                + p.col_idx_dev.nbytes
            )
            for p in tm_d if p is not None
        )
        kh = keep_host
        return replace(
            self,
            T_orbits_host=self.T_orbits_host if kh else None,
            T_orbits_dev=t_dev, T_orbits_packed_dev=t_pk,
            T_orbits_fp16_bits_host=self.T_orbits_fp16_bits_host if kh else None,
            T_orbits_fp16_scales_host=self.T_orbits_fp16_scales_host if kh else None,
            T_orbits_fp16_bits_dev=fp16_b_d, T_orbits_fp16_scales_dev=fp16_s_d,
            svd_orbits_host=self.svd_orbits_host if kh else None,
            svd_orbits_dev=svd_d, src_mode_parity_dev=sp_d,
            tgt_mode_parity_dev=tp_d, src_perm_gather_dev=sg_d,
            src_perm_rows_dev=sr_d, tgt_perm_mats_dev=tm_d,
            orbit_device_bytes=dev_b,
        )


def build_orbit_resident_projected_tables(
    *, dim: int, q: int,
    keys_by_orbit: Mapping[tuple[int, int], Sequence[tuple[int, int, int]]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    orbit_meta: Any, c_to_tbl: np.ndarray, v_src: np.ndarray,
    modes_src_act: Sequence[tuple[int, ...]], p_tgt_unit: np.ndarray | None,
    p_tgt_by_lev: Mapping[int, np.ndarray], tgt_parities: Sequence[int],
    tgt_perm_mats_unit: Sequence[np.ndarray | None] | None,
    tgt_perm_mats_by_lev: Mapping[int, Sequence[np.ndarray | None]],
    is_homogeneous: bool, self_cids: set[int], tables: Sequence[Any],
    s_up_unit_by_alpha: Mapping[Any, tuple[np.ndarray, np.ndarray]],
    s_up_lev_by_alpha: Mapping[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any, d_sgn: float, up_pow: int, inv_scale_factor: float,
    out_dtype: Any, n_comp_cases: int, allow_sd: bool = True,
    svd_tol: float | None = None, svd_rank_ratio: float = 0.65,
    use_fp16_storage: bool = False, queue: Any = None, keep_host: bool = False,
) -> OrbitResidentProjectedTables:
    """Build compact :class:`OrbitResidentProjectedTables` without case expansion."""
    from volumential._runtime.precision import per_box_rescale
    from volumential.fmm.pde_conforming import basis as _b

    dim_i, q_i, out_dt = int(dim), int(q), np.dtype(out_dtype)
    n_q, n_src = int(v_src.shape[0]), int(v_src.shape[1])
    n_tgt = (
        int(p_tgt_unit.shape[0]) if p_tgt_unit is not None
        else (
            int(next(iter(p_tgt_by_lev.values())).shape[0])
            if p_tgt_by_lev else len(tgt_parities)
        )
    )
    c2t = np.asarray(c_to_tbl, dtype=np.int64)
    tbl_to_c = np.empty(n_q, dtype=np.int64)
    tbl_to_c[c2t] = np.arange(n_q, dtype=np.int64)
    sp_i32, src_gather, is_sd_src = _b.build_bd_source_mode_maps(
        modes_src_act, dim_i
    )
    src_par_u8 = np.ascontiguousarray(sp_i32, dtype=np.uint8)
    tgt_par_u8 = np.ascontiguousarray(tgt_parities, dtype=np.uint8)
    perms, n_perms = _b._BD_PERMS[dim_i], len(_b._BD_PERMS[dim_i])

    def tmats_for(lv: int) -> Sequence[np.ndarray | None] | None:
        """Return target permutation matrices for level *lv*."""
        return tgt_perm_mats_unit if is_homogeneous else tgt_perm_mats_by_lev.get(lv)
    active_lvs = {tlv for items in keys_by_orbit.values() for _, tlv, _ in items}
    all_sd = bool(allow_sd) and is_sd_src and bool(active_lvs) and all(
        (ms := tmats_for(lv)) is not None and len(ms) == n_perms
        and all(ms[i] is not None for i in range(1, n_perms))
        for lv in active_lvs
    )
    sym_mode, id_perm = ("bd" if all_sd else "z2"), tuple(range(dim_i))
    tgt_mats_list: list[np.ndarray | None] = [None]
    tf_lookup: dict[tuple[int, int], int] = {}

    def _get_tf_id(tgt_lv: int, p_idx: int) -> int:
        """Return deduplicated target-transform slot ID for *(tgt_lv, p_idx)*."""
        if p_idx == 0 or sym_mode != "bd":
            return 0
        ktf = (0 if is_homogeneous else int(tgt_lv), int(p_idx))
        if (ex := tf_lookup.get(ktf)) is not None:
            return ex
        mats_lv = tmats_for(tgt_lv)
        assert mats_lv is not None
        if (mp := mats_lv[p_idx]) is None:
            tf_lookup[ktf] = 0
            return 0
        tf_id = len(tgt_mats_list)
        tgt_mats_list.append(np.ascontiguousarray(mp, dtype=out_dt))
        tf_lookup[ktf] = tf_id
        return tf_id

    n_cases_i = int(n_comp_cases)
    case_oid = np.zeros(n_cases_i, dtype=np.int32)
    case_bc = np.zeros(n_cases_i, dtype=np.uint8)
    case_tf = np.zeros(n_cases_i, dtype=np.int32)
    t_orbs_h: dict[int, np.ndarray] = {}
    svd_h: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    svd_ranks: dict[int, int] = {}
    fp16_b_h: dict[int, np.ndarray] = {}
    fp16_s_h: dict[int, np.ndarray] = {}
    self_proj: dict[int, np.ndarray] = {}
    next_slot = 0

    for (tlev, oid), orbit_items in keys_by_orbit.items():
        if not orbit_items:
            continue
        mc_tbl = _ensure_real_if_needed(
            unpack_orbit_matrix(tlev, oid), out_dt, f"orbit ({tlev}, {oid})"
        )
        mc_c = np.ascontiguousarray(mc_tbl[np.ix_(c2t, c2t)])
        groups: dict[tuple[int, int, bool], list[Any]] = {}
        for idx_k, tgt_lv, cid in orbit_items:
            fwd_c = tbl_to_c[orbit_meta.case_fwd_perm[cid][c2t]]
            bc = _b.infer_bd_code_from_node_perm(fwd_c, q_i, dim_i)
            pi_i, ri, is_self = bc >> 3, bc & 7, cid in self_cids
            key_g = (
                0 if is_homogeneous else int(tgt_lv),
                cid if is_self else (0 if sym_mode == "bd" else pi_i), is_self,
            )
            groups.setdefault(key_g, []).append(
                (idx_k, tgt_lv, cid, bc, pi_i, ri, fwd_c)
            )

        for (_, grp_sub, is_self), recs in groups.items():
            slot, next_slot = next_slot, next_slot + 1
            p_tgt = p_tgt_unit if is_homogeneous else p_tgt_by_lev[recs[0][1]]
            assert p_tgt is not None
            if is_self:
                _, tlv0, cid0, _, _, _, fc0 = recs[0]
                inv_c = np.argsort(fc0)
                r_t = _project_bilinear(v_src[inv_c], mc_c, p_tgt[:, inv_c].T)
                sc = float(orbit_meta.case_sign[cid0]) * float(d_sgn) * (
                    float(tables[tlev].source_box_extent) ** up_pow
                )
                r_t = r_t - _self_particular_term(
                    self_proj, tlv0, p_tgt, is_homogeneous, s_up_unit_by_alpha,
                    s_up_lev_by_alpha, d_alpha, sc,
                )
                for idx_k, *_ in recs:
                    case_oid[idx_k], case_bc[idx_k], case_tf[idx_k] = slot, 0, 0
            elif sym_mode == "bd":
                r_t = _project_bilinear(v_src, mc_c, p_tgt.T)
                for idx_k, tlv, _, bc, pi_i, _, _ in recs:
                    case_oid[idx_k], case_bc[idx_k] = slot, np.uint8(bc)
                    case_tf[idx_k] = _get_tf_id(tlv, pi_i)
            else:
                pi_t = perms[grp_sub]
                inv_pi = np.argsort(_b.bd_grid_node_perm(q_i, dim_i, pi_t, 0))
                r_t = _project_bilinear(v_src[inv_pi], mc_c, p_tgt[:, inv_pi].T)
                for idx_k, _, _, _, _, ri, _ in recs:
                    r_out = _b._permute_parity_bits(ri, pi_t)
                    case_oid[idx_k], case_tf[idx_k] = slot, 0
                    case_bc[idx_k] = np.uint8(_b.encode_bd_code(id_perm, r_out))

            t_orb = np.ascontiguousarray(
                (inv_scale_factor * r_t).astype(out_dt, copy=False)
            )
            comp = (
                _svd_compress_orbit_matrix(
                    t_orb, svd_tol=float(svd_tol),
                    svd_rank_ratio=float(svd_rank_ratio), out_dtype=out_dt,
                )
                if (svd_tol is not None and not is_self) else None
            )
            if comp is not None:
                svd_h[slot], svd_ranks[slot] = comp, int(comp[0].shape[1])
            elif use_fp16_storage and out_dt == np.dtype(np.float32):
                f16_t, sc_c = per_box_rescale(
                    np.ascontiguousarray(t_orb.T, np.float32)
                )
                fp16_b_h[slot] = np.ascontiguousarray(f16_t.T.view(np.uint16))
                fp16_s_h[slot] = np.ascontiguousarray(sc_c, dtype=np.float32)
            else:
                t_orbs_h[slot] = t_orb

    if sym_mode != "bd":
        src_gather = np.broadcast_to(
            np.arange(n_src, dtype=np.int32), (n_perms, n_src)
        ).copy()
    post_b = 0
    for mp in tgt_mats_list:
        if mp is not None:
            am = np.abs(mp)
            if mp.size:
                lim = 1e-14 * np.minimum(
                    am.max(1, keepdims=True), am.max(0, keepdims=True)
                )
                nnz = int(np.count_nonzero(am > lim))
            else:
                nnz = 0
            post_b += nnz * (out_dt.itemsize + 4) + (mp.shape[0] + 1) * 4
    arrs = (*t_orbs_h.values(), *fp16_b_h.values(), *fp16_s_h.values())
    orb_b = (
        sum(int(a.nbytes) for a in arrs)
        + sum(int(u.nbytes + v.nbytes) for u, v in svd_h.values())
        + int(src_par_u8.nbytes + tgt_par_u8.nbytes + src_gather.nbytes) + post_b
    )
    res = OrbitResidentProjectedTables(
        dim_i, n_src, n_tgt, n_cases_i, next_slot, sym_mode, out_dt,
        t_orbs_h or None, None, case_oid, case_bc, case_tf, src_par_u8, tgt_par_u8,
        src_gather, tuple(tgt_mats_list), T_orbits_fp16_bits_host=fp16_b_h or None,
        T_orbits_fp16_scales_host=fp16_s_h or None, svd_orbits_host=svd_h or None,
        svd_orbit_ranks=svd_ranks,
        dense_expanded_bytes=n_cases_i * n_src * n_tgt * int(out_dt.itemsize),
        orbit_table_bytes=orb_b,
    )
    return res.to_device(queue, keep_host=keep_host) if queue is not None else res


__all__ = [
    "PROJECTED_CACHE_SCHEMA_VERSION", "OrbitResidentProjectedTables",
    "ProjectedTableCache", "ProjectedTableKey", "ProjectedTablePayload",
    "build_orbit_resident_projected_tables", "default_projected_cache_dir",
    "get_or_build_projected_table", "get_use_projected_cache",
    "is_orbit_svd_profitable", "load_projected_table", "make_projected_table_key",
    "parallel_unpack_orbits", "project_orbits_to_cases_parallel",
    "projected_cache_enabled", "save_projected_table", "set_use_projected_cache",
]
