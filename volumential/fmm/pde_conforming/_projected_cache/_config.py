# SPDX-License-Identifier: MIT
"""Schema constants, runtime cache toggles, keys, payloads, and locks."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import struct
import tempfile
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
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


def _resolve_workers(n_items: int, max_workers: int | None, *, cap: int = 8) -> int:
    if max_workers is not None:
        w = int(max_workers)
        if w < 1:
            raise ValueError(f"max_workers must be >= 1, got {w}")
        return min(w, max(n_items, 1))
    return min(max(n_items, 1), os.cpu_count() or 1, cap)


def _lock_for_path(path: Path) -> threading.RLock:
    key = str(path)
    with _KEY_LOCKS_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _KEY_LOCKS[key] = lock
        return lock
