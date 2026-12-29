# SPDX-License-Identifier: MIT
"""ProjectedTableCache store and convenience load/save/build entry points."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from volumential.fmm.pde_conforming._projected_cache._config import (
    ProjectedTableKey,
    ProjectedTablePayload,
    _coerce_payload,
    _CorruptCacheError,
    _lock_for_path,
    default_projected_cache_dir,
    get_use_projected_cache,
    logger,
)
from volumential.fmm.pde_conforming._projected_cache._io import (
    _read_payload_verified,
    _write_payload_atomic,
)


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
