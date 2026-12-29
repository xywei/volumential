# SPDX-License-Identifier: MIT
"""SQLite-backed caching and registration for near-field interaction tables."""

from __future__ import annotations

import contextlib

from volumential.tables.cache import _types as _types_mod
from volumential.tables.cache._manager import NearFieldInteractionTableManager
from volumential.tables.cache._payload import (
    _build_table_payload_dict as _build_table_payload_dict,
    _coerce_sqlite_int as _coerce_sqlite_int,
    _decode_zip_member as _decode_zip_member,
    _decompress_single_orbit_blob as _decompress_single_orbit_blob,
    _describe_slot as _describe_slot,
    _deserialize_scalar as _deserialize_scalar,
    _deserialize_table_payload as _deserialize_table_payload,
    _direct_build_fallback_reason as _direct_build_fallback_reason,
    _direct_build_routing as _direct_build_routing,
    _external_payload_checksum as _external_payload_checksum,
    _external_registration_checksum as _external_registration_checksum,
    _float64_table_as_dtype as _float64_table_as_dtype,
    _is_duffy_build_method as _is_duffy_build_method,
    _is_payload_manifest as _is_payload_manifest,
    _LazySumpyKernelCallable as _LazySumpyKernelCallable,
    _normalize_symmetry_source_direction as _normalize_symmetry_source_direction,
    _parse_npy_header_cached as _parse_npy_header_cached,
    _payload_checksum_arrays as _payload_checksum_arrays,
    _read_npy_member as _read_npy_member,
    _refuse_unverified_build_routing as _refuse_unverified_build_routing,
    _resolve_decompress_workers as _resolve_decompress_workers,
    _serialize_scalar as _serialize_scalar,
    _serialize_table_payload as _serialize_table_payload,
    _sqlite_uri as _sqlite_uri,
    _table_exceeds_dtype_range as _table_exceeds_dtype_range,
    _to_stable_jsonable as _to_stable_jsonable,
    _unsafe_payload_dtype as _unsafe_payload_dtype,
    _validate_builder as _validate_builder,
    decompress_orbit_blobs,
)
from volumential.tables.cache._types import (
    _ACCEPTED_BUILD_METHODS as _ACCEPTED_BUILD_METHODS,
    _CHECKSUMMED_RECORD_FIELDS as _CHECKSUMMED_RECORD_FIELDS,
    _DTYPE_CONSTRAINED_PAYLOAD_ARRAYS as _DTYPE_CONSTRAINED_PAYLOAD_ARRAYS,
    _IDENTITY_BENIGN_TABLE_KWARGS as _IDENTITY_BENIGN_TABLE_KWARGS,
    _NPY_MAGIC_PREFIX as _NPY_MAGIC_PREFIX,
    _PARALLEL_DECOMPRESS_MIN_BYTES as _PARALLEL_DECOMPRESS_MIN_BYTES,
    _PAYLOAD_MANIFEST_MAGIC as _PAYLOAD_MANIFEST_MAGIC,
    _PAYLOAD_OWNED_ATTRIBUTES as _PAYLOAD_OWNED_ATTRIBUTES,
    _REGISTERED_KERNELS as _REGISTERED_KERNELS,
    _SLOT_WHERE as _SLOT_WHERE,
    _SUPPORTED_KERNELS as _SUPPORTED_KERNELS,
    _TABLE_BUILD_METHOD as _TABLE_BUILD_METHOD,
    _VALID_BUILDERS as _VALID_BUILDERS,
    _ZIP_EOCD_MAGIC as _ZIP_EOCD_MAGIC,
    _ZIP_LOCAL_HEADER_MAGIC as _ZIP_LOCAL_HEADER_MAGIC,
    TABLE_CACHE_SCHEMA_VERSION,
    KernelSpec,
    TableDiscretization,
    TableKernelBundle,
    TableRequest,
    UnverifiedBuildRoutingError,
    _WindowedRequest as _WindowedRequest,
    logger as logger,
)
from volumential.tables.table import (
    EXTERNAL_TABLE_BUILD_METHOD as EXTERNAL_TABLE_BUILD_METHOD,
)


#: Request options the automatic builder accepts for an identity build; the
#: kernel options only where they describe the ``kernel_type``'s own kernel.
_IDENTITY_AUTO_REQUEST_KWARGS = _types_mod._IDENTITY_AUTO_REQUEST_KWARGS

#: Table dtypes narrower than the identity builder's float64: such a request
#: is built and stored in float64 and cast when the table is materialized.
_IDENTITY_CAST_DTYPES = _types_mod._IDENTITY_CAST_DTYPES

#: Largest serialized table payload, in bytes, stored as one SQLite value.
#: Larger payloads are stored in chunks of at most this size (and at most half
#: ``SQLITE_LIMIT_LENGTH``) with a CRC-32 manifest in ``payload``.
PAYLOAD_CHUNK_BYTES = _types_mod.PAYLOAD_CHUNK_BYTES

#: The names above whose tables :mod:`volumential.tables.recipes` assembles.
_RECIPE_KERNELS = _types_mod._RECIPE_KERNELS

#: Bases of recipes, stored and served by name but not offered as kernels: the
#: biharmonic's second and third target derivatives, the axes in increasing order.
_INTERNAL_KERNELS = _types_mod._INTERNAL_KERNELS

#: Record entry with the wave number of a Maxwell vector potential component.
_MAXWELL_WAVE_NUMBER_KEY = _types_mod._MAXWELL_WAVE_NUMBER_KEY

__all__ = [
    "PAYLOAD_CHUNK_BYTES",
    "TABLE_CACHE_SCHEMA_VERSION",
    "KernelSpec",
    "NearFieldInteractionTableManager",
    "TableDiscretization",
    "TableKernelBundle",
    "TableRequest",
    "UnverifiedBuildRoutingError",
    "decompress_orbit_blobs",
]

for _export_name, _export_obj in list(globals().items()):
    if _export_name.startswith("__"):
        continue
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib, _types_mod
