# SPDX-License-Identifier: MIT
"""ABA-safe weak-keyed caches and monotonic object identity tokens.

Replaces bare ``id(obj)``-keyed caches across :mod:`volumential` so GC'd
objects can never collide on recycled memory addresses or leak entries.
"""

from __future__ import annotations

import itertools
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from typing import Any


class _IdentityRef[K](weakref.ref[K]):
    """Hashable identity-comparing weakref supporting unhashable referents.

    Hashes via ``object.__hash__`` (identity hash, never calling a referent's
    ``__hash__``) and compares live referents by ``is``. Once dead, a ref is
    equal only to itself, so GC eviction can never remove a newly allocated
    object that later hashes to the same slot.
    """

    __slots__ = ("_hash",)
    _hash: int

    def __new__(
        cls, obj: K, callback: Callable[[weakref.ref[K]], Any] | None = None
    ) -> _IdentityRef[K]:
        """Create an identity-hashed weakref to *obj*."""
        self = super().__new__(cls, obj, callback)
        self._hash = object.__hash__(obj)
        return self

    def __hash__(self) -> int:
        """Return the referent's cached identity hash."""
        return self._hash

    def __eq__(self, other: object) -> bool:
        """Compare live referents by object identity (``is``)."""
        if self is other:
            return True
        if not isinstance(other, _IdentityRef):
            return False
        referent = self()
        return referent is not None and referent is other()


class WeakIdentityMap[K, V]:
    """Thread-safe, ABA-safe weak map keyed by object identity (``is``).

    Supports unhashable weak-referenceable keys (such as frozen dataclasses
    holding :class:`numpy.ndarray` fields). Both lookups and GC callbacks use
    :class:`_IdentityRef` so address reuse after GC never returns stale data or
    evicts a live entry.
    """

    def __init__(
        self,
        *,
        maxsize: int | None = None,
        on_evict: Callable[[V], None] | None = None,
    ) -> None:
        """Initialize an empty weak identity map with optional LRU *maxsize*."""
        if maxsize is not None and maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize!r}")
        self._maxsize = maxsize
        self._on_evict = on_evict
        self._lock = threading.RLock()
        self._entries: OrderedDict[_IdentityRef[K], V] = OrderedDict()

    def _evict_dead(self, dead_ref: weakref.ref[K]) -> None:
        """Remove *dead_ref* from the map and invoke ``on_evict`` if present."""
        evicted_val: V | None = None
        has_evicted = False
        with self._lock:
            if isinstance(dead_ref, _IdentityRef) and dead_ref in self._entries:
                evicted_val = self._entries.pop(dead_ref)
                has_evicted = True
        if has_evicted and self._on_evict is not None and evicted_val is not None:
            self._on_evict(evicted_val)

    def _make_ref(self, key: K) -> _IdentityRef[K]:
        """Create an identity weakref whose GC callback never retains *self*."""
        self_ref: weakref.ref[Any] = weakref.ref(self)

        def _on_gc(
            dead_ref: weakref.ref[K],
            _sref: weakref.ref[Any] = self_ref,
        ) -> None:
            owner = _sref()
            if owner is not None:
                owner._evict_dead(dead_ref)

        return _IdentityRef(key, _on_gc)

    def _insert_locked(self, key: K, value: V) -> list[V]:
        """Insert ``(key, value)`` under ``self._lock`` and return evictions."""
        probe = _IdentityRef(key)
        evicted: list[V] = []
        if probe in self._entries:
            self._entries[probe] = value
            if self._maxsize is not None:
                self._entries.move_to_end(probe)
        else:
            ref = self._make_ref(key)
            self._entries[ref] = value
            if self._maxsize is not None:
                self._entries.move_to_end(ref)
                while len(self._entries) > self._maxsize:
                    _, old_val = self._entries.popitem(last=False)
                    evicted.append(old_val)
        return evicted

    def get[T](self, key: K, default: T = None) -> V | T:  # type: ignore[assignment]
        """Return the value associated with *key* (by identity), or *default*."""
        try:
            probe = _IdentityRef(key)
        except TypeError:
            return default
        with self._lock:
            if probe in self._entries:
                if self._maxsize is not None:
                    self._entries.move_to_end(probe)
                return self._entries[probe]
            return default

    def __contains__(self, key: object) -> bool:
        """Return ``True`` if *key* is currently live in the map."""
        try:
            probe: _IdentityRef[Any] = _IdentityRef(key)
        except TypeError:
            return False
        with self._lock:
            return probe in self._entries

    def __getitem__(self, key: K) -> V:
        """Return the value for *key*, raising :class:`KeyError` if absent."""
        sentinel: Any = object()
        val = self.get(key, sentinel)
        if val is sentinel:
            raise KeyError(key)
        return val

    def __setitem__(self, key: K, value: V) -> None:
        """Associate *value* with *key*, evicting LRU entries if over capacity."""
        with self._lock:
            evicted = self._insert_locked(key, value)
        if self._on_evict is not None:
            for old_val in evicted:
                self._on_evict(old_val)

    def get_or_create(self, key: K, factory: Callable[[], V]) -> V:
        """Atomically look up *key* or populate it with ``factory()``."""
        sentinel: Any = object()
        found = self.get(key, sentinel)
        if found is not sentinel:
            return found
        val = factory()
        with self._lock:
            probe = _IdentityRef(key)
            if probe in self._entries:
                return self._entries[probe]
            evicted = self._insert_locked(key, val)
        if self._on_evict is not None:
            for old_val in evicted:
                self._on_evict(old_val)
        return val

    def pop[T](self, key: K, default: T = None) -> V | T:  # type: ignore[assignment]
        """Remove and return the value for *key*, or *default* if absent."""
        try:
            probe = _IdentityRef(key)
        except TypeError:
            return default
        with self._lock:
            return self._entries.pop(probe, default)

    def clear(self) -> None:
        """Remove all entries from the map."""
        with self._lock:
            self._entries.clear()

    def cache_clear(self) -> None:
        """Alias for :meth:`clear` for automatic test-fixture cache reclamation."""
        self.clear()

    def __len__(self) -> int:
        """Return the number of currently live entries."""
        with self._lock:
            for ref in [r for r in self._entries if r() is None]:
                self._entries.pop(ref, None)
            return len(self._entries)

    def __iter__(self) -> Iterator[K]:
        """Yield currently live keys."""
        with self._lock:
            live = [
                obj for ref in list(self._entries) if (obj := ref()) is not None
            ]
        return iter(live)


class WeakContextSubkeyLRUCache[K, S, V]:
    """Thread-safe weak-keyed per-context bounded LRU cache."""

    def __init__(self, *, maxsize: int = 64) -> None:
        """Initialize a weak context subkey LRU cache with *maxsize* per context."""
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize!r}")
        self._maxsize = maxsize
        self._lock = threading.RLock()
        self._buckets: weakref.WeakKeyDictionary[K, OrderedDict[S, V]] = (
            weakref.WeakKeyDictionary()
        )

    def get(self, ctx: K, subkey: S) -> V | None:
        """Return cached value for ``(ctx, subkey)`` or ``None`` if absent."""
        with self._lock:
            bucket = self._buckets.get(ctx)
            if bucket is None:
                return None
            val = bucket.get(subkey)
            if val is not None:
                bucket.move_to_end(subkey)
            return val

    def put(self, ctx: K, subkey: S, value: V) -> None:
        """Store *value* under ``(ctx, subkey)``, evicting LRU if over capacity."""
        with self._lock:
            bucket = self._buckets.get(ctx)
            if bucket is None:
                bucket = OrderedDict()
                self._buckets[ctx] = bucket
            bucket[subkey] = value
            bucket.move_to_end(subkey)
            while len(bucket) > self._maxsize:
                bucket.popitem(last=False)

    def clear(self) -> None:
        """Remove all cached entries across all contexts."""
        with self._lock:
            self._buckets.clear()

    def cache_clear(self) -> None:
        """Alias for :meth:`clear` for automatic test-fixture cache reclamation."""
        self.clear()

    def __len__(self) -> int:
        """Return total number of cached entries across all live contexts."""
        with self._lock:
            return sum(len(bucket) for bucket in self._buckets.values())


_TOKEN_COUNTER = itertools.count(1)
_OBJECT_TOKENS: WeakIdentityMap[Any, int] = WeakIdentityMap()


def weak_object_token(obj: Any) -> int:
    """Return a strictly monotonic, never-reused positive ``int`` token for *obj*."""
    return _OBJECT_TOKENS.get_or_create(obj, lambda: next(_TOKEN_COUNTER))


def queue_identity_token(queue: Any | None) -> int:
    """Return a collision-free integer token for an OpenCL queue/context or mock."""
    if queue is None:
        return 0
    ptr = getattr(queue, "int_ptr", None)
    if isinstance(ptr, int):
        return int(ptr)
    return -weak_object_token(queue)
