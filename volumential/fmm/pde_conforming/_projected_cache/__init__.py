# SPDX-License-Identifier: MIT
"""Atomic binary projected-table cache and parallel orbit projection helpers.

Stores already-projected PDE-conforming List 1 interaction tables ``T_cases``
(and optional Wave-8a low-rank SVD factors) in a flat, 64-byte-aligned binary
format with chunked parallel BLAKE2b integrity verification and atomic
temp-file + :func:`os.replace` publishing.
"""

from __future__ import annotations

import contextlib
import hashlib as hashlib
import hmac as hmac
import json as json
import logging as logging
import math as math
import os as os
import struct as struct
import tempfile as tempfile
import threading as threading
from collections.abc import (
    Callable as Callable,
    Iterator as Iterator,
    Mapping as Mapping,
    Sequence as Sequence,
)
from concurrent.futures import ThreadPoolExecutor as ThreadPoolExecutor
from contextlib import (
    contextmanager as contextmanager,
    suppress as suppress,
)
from dataclasses import dataclass as dataclass, field as field
from pathlib import Path as Path
from typing import Any as Any

import numpy as np  # noqa: F401

from volumential.fmm.pde_conforming._projected_cache._config import (
    _ALIGNMENT as _ALIGNMENT,
    _ENV_CACHE_DIR as _ENV_CACHE_DIR,
    _ENV_USE_CACHE as _ENV_USE_CACHE,
    _FIXED_HEADER_STRUCT as _FIXED_HEADER_STRUCT,
    _HASH_CHUNK_BYTES as _HASH_CHUNK_BYTES,
    _KEY_LOCKS as _KEY_LOCKS,
    _KEY_LOCKS_GUARD as _KEY_LOCKS_GUARD,
    _MAGIC as _MAGIC,
    _MAX_HEADER_BYTES as _MAX_HEADER_BYTES,
    _PROJECTED_SUBDIR as _PROJECTED_SUBDIR,
    _TOGGLE_LOCK as _TOGGLE_LOCK,
    _TOGGLE_STATE as _TOGGLE_STATE,
    PROJECTED_CACHE_SCHEMA_VERSION as _PROJECTED_CACHE_SCHEMA_VERSION,
    ProjectedTableKey,
    ProjectedTablePayload,
    _canonical_float as _canonical_float,
    _canonicalize_extra_value as _canonicalize_extra_value,
    _coerce_payload as _coerce_payload,
    _CorruptCacheError as _CorruptCacheError,
    _default_base_table_cache_dir as _default_base_table_cache_dir,
    _freeze_canonical as _freeze_canonical,
    _lock_for_path as _lock_for_path,
    _parse_bool_env as _parse_bool_env,
    _resolve_workers as _resolve_workers,
    default_projected_cache_dir,
    get_use_projected_cache,
    logger as logger,
    make_projected_table_key,
    projected_cache_enabled,
    set_use_projected_cache,
)
from volumential.fmm.pde_conforming._projected_cache._io import (
    _align_up as _align_up,
    _compute_chunked_root_digest as _compute_chunked_root_digest,
    _hash_single_chunk as _hash_single_chunk,
    _pack_payload_manifest as _pack_payload_manifest,
    _read_exact_into as _read_exact_into,
    _read_payload_verified as _read_payload_verified,
    _require_array as _require_array,
    _to_le_contiguous as _to_le_contiguous,
    _to_native as _to_native,
    _validate_json_metadata as _validate_json_metadata,
    _write_payload_atomic as _write_payload_atomic,
)
from volumential.fmm.pde_conforming._projected_cache._orbits import (
    OrbitResidentProjectedTables,
    _permute_refl_mask_out as _permute_refl_mask_out,
    _svd_compress_orbit_matrix as _svd_compress_orbit_matrix,
    build_orbit_resident_projected_tables,
    is_orbit_svd_profitable,
    parallel_unpack_orbits,
    project_orbits_to_cases_parallel,
)
from volumential.fmm.pde_conforming._projected_cache._store import (
    ProjectedTableCache,
    _make_cache as _make_cache,
    get_or_build_projected_table,
    load_projected_table,
    save_projected_table,
)


#: On-disk binary format schema version for projected-table cache files.
PROJECTED_CACHE_SCHEMA_VERSION: int = _PROJECTED_CACHE_SCHEMA_VERSION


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


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
