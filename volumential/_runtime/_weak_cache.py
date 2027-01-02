# SPDX-License-Identifier: MIT
"""ABA-safe weak-keyed caches and monotonic object identity tokens."""

from __future__ import annotations

import itertools
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from typing import Any


class _IdentityRef[K](weakref.ref[K]):
    """Hashable identity-comparing weakref supporting unhashable referents."""

    __slots__ = ("_hash",)
    _hash: int

    def __new__(
        cls, obj: K, callback: Callable[[weakref.ref[K]], Any] | None = None
    ) -> _IdentityRef[K]:
        self = super().__new__(cls, obj, callback)
        self._hash = object.__hash__(obj)
        return self

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, _IdentityRef):
            return False
        referent = self()
        return referent is not None and referent is other()


class WeakIdentityMap[K, V]:
    """Thread-safe, ABA-safe weak map keyed by object identity (``is``)."""

    def __init__(
        self, *, maxsize: int | None = None,
        on_evict: Callable[[V], None] | None = None,
    ) -> None:
        if maxsize is not None and maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize!r}")
        self._maxsize, self._on_evict = maxsize, on_evict
        self._lock = threading.RLock()
        self._entries: OrderedDict[_IdentityRef[K], V] = OrderedDict()

    def _evict_dead(self, dead_ref: weakref.ref[K]) -> None:
        evicted: V | None = None
        found = False
        with self._lock:
            if isinstance(dead_ref, _IdentityRef) and dead_ref in self._entries:
                evicted, found = self._entries.pop(dead_ref), True
        if found and self._on_evict is not None and evicted is not None:
            self._on_evict(evicted)

    def _make_ref(self, key: K) -> _IdentityRef[K]:
        sref: weakref.ref[Any] = weakref.ref(self)

        def _on_gc(dead: weakref.ref[K], _s: weakref.ref[Any] = sref) -> None:
            if (owner := _s()) is not None:
                owner._evict_dead(dead)

        return _IdentityRef(key, _on_gc)

    def _insert_locked(self, key: K, value: V) -> list[V]:
        probe, evicted = _IdentityRef(key), []
        ref = probe if probe in self._entries else self._make_ref(key)
        self._entries[ref] = value
        if self._maxsize is not None:
            self._entries.move_to_end(ref)
            while len(self._entries) > self._maxsize:
                evicted.append(self._entries.popitem(last=False)[1])
        return evicted

    def _notify_evicted(self, evicted: list[V]) -> None:
        if self._on_evict is not None:
            for old_val in evicted:
                self._on_evict(old_val)

    def get[T](self, key: K, default: T = None) -> V | T:  # type: ignore[assignment]
        """Return the value associated with *key* (by identity), or *default*."""
        try:
            probe = _IdentityRef(key)
        except TypeError:
            return default
        with self._lock:
            if probe not in self._entries:
                return default
            if self._maxsize is not None:
                self._entries.move_to_end(probe)
            return self._entries[probe]

    def __contains__(self, key: object) -> bool:
        try:
            probe: _IdentityRef[Any] = _IdentityRef(key)
        except TypeError:
            return False
        with self._lock:
            return probe in self._entries

    def __getitem__(self, key: K) -> V:
        sentinel: Any = object()
        if (val := self.get(key, sentinel)) is sentinel:
            raise KeyError(key)
        return val

    def __setitem__(self, key: K, value: V) -> None:
        with self._lock:
            evicted = self._insert_locked(key, value)
        self._notify_evicted(evicted)

    def get_or_create(self, key: K, factory: Callable[[], V]) -> V:
        """Atomically look up *key* or populate it with ``factory()``."""
        sentinel: Any = object()
        if (found := self.get(key, sentinel)) is not sentinel:
            return found
        val = factory()
        with self._lock:
            probe = _IdentityRef(key)
            if probe in self._entries:
                return self._entries[probe]
            evicted = self._insert_locked(key, val)
        self._notify_evicted(evicted)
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

    cache_clear = clear

    def __len__(self) -> int:
        with self._lock:
            for r in [r for r in self._entries if r() is None]:
                self._entries.pop(r, None)
            return len(self._entries)

    def __iter__(self) -> Iterator[K]:
        with self._lock:
            return iter([o for r in list(self._entries) if (o := r()) is not None])


class WeakContextSubkeyLRUCache[K, S, V]:
    """Thread-safe weak-keyed per-context bounded LRU cache."""

    def __init__(self, *, maxsize: int = 64) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize!r}")
        self._maxsize, self._lock = maxsize, threading.RLock()
        self._buckets: weakref.WeakKeyDictionary[K, OrderedDict[S, V]] = (
            weakref.WeakKeyDictionary()
        )

    def get(self, ctx: K, subkey: S) -> V | None:
        """Return cached value for ``(ctx, subkey)`` or ``None`` if absent."""
        with self._lock:
            if (b := self._buckets.get(ctx)) is None or (v := b.get(subkey)) is None:
                return None
            b.move_to_end(subkey)
            return v

    def put(self, ctx: K, subkey: S, value: V) -> None:
        """Store *value* under ``(ctx, subkey)``, evicting LRU if over capacity."""
        with self._lock:
            if (b := self._buckets.get(ctx)) is None:
                b = self._buckets[ctx] = OrderedDict()
            b[subkey] = value
            b.move_to_end(subkey)
            while len(b) > self._maxsize:
                b.popitem(last=False)

    def clear(self) -> None:
        """Remove all cached entries across all contexts."""
        with self._lock:
            self._buckets.clear()

    cache_clear = clear

    def __len__(self) -> int:
        with self._lock:
            return sum(len(b) for b in self._buckets.values())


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
    return int(ptr) if isinstance(ptr, int) else -weak_object_token(queue)
