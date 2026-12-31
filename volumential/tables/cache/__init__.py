# SPDX-License-Identifier: MIT
"""SQLite-backed caching and registration for near-field interaction tables."""

from __future__ import annotations

import contextlib

from volumential.tables.cache import _payload as _pl, _types as _t
from volumential.tables.cache._manager import NearFieldInteractionTableManager
from volumential.tables.cache._payload import decompress_orbit_blobs
from volumential.tables.cache._types import (
    TABLE_CACHE_SCHEMA_VERSION,
    KernelSpec,
    TableDiscretization,
    TableKernelBundle,
    TableRequest,
    UnverifiedBuildRoutingError,
    logger as logger,
)
from volumential.tables.table import (
    EXTERNAL_TABLE_BUILD_METHOD as EXTERNAL_TABLE_BUILD_METHOD,
)


#: Larger payloads are stored in chunks of at most this size with a CRC-32 manifest.
PAYLOAD_CHUNK_BYTES: int = _t.PAYLOAD_CHUNK_BYTES


__all__ = [
    "PAYLOAD_CHUNK_BYTES", "TABLE_CACHE_SCHEMA_VERSION", "KernelSpec",
    "NearFieldInteractionTableManager", "TableDiscretization", "TableKernelBundle",
    "TableRequest", "UnverifiedBuildRoutingError", "decompress_orbit_blobs",
]
_MOD_T = type(contextlib)
for _m in (_t, _pl):
    for _k, _v in vars(_m).items():
        if _k[:1] == "_" and _k[:2] != "__" and not isinstance(_v, _MOD_T):
            globals().setdefault(_k, _v)
for _k, _v in list(globals().items()):
    if _k[:2] != "__" and getattr(_v, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _v.__module__ = __name__
del _k, _v, _m, _MOD_T, contextlib, _pl, _t
