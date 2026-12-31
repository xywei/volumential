# SPDX-License-Identifier: MIT
"""Payload serialization, decompression, checksums, and scalar codecs for cache."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import struct
import zipfile
import zlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from functools import lru_cache
from urllib.parse import quote

import numpy as np
from numpy.lib import format as _np_format

from volumential.tables import table as _table_mod
from volumential.tables.cache._types import (
    _CHECKSUMMED_RECORD_FIELDS,
    _DTYPE_CONSTRAINED_PAYLOAD_ARRAYS,
    _NPY_MAGIC_PREFIX,
    _PARALLEL_DECOMPRESS_MIN_BYTES,
    _PAYLOAD_MANIFEST_MAGIC,
    _TABLE_BUILD_METHOD,
    _VALID_BUILDERS,
    _ZIP_EOCD_MAGIC,
    _ZIP_LOCAL_HEADER_MAGIC,
    UnverifiedBuildRoutingError,
)
from volumential.tables.table import (
    DUFFY_BUILD_ROUTINGS,
    DUFFY_BUILDER_REVISION,
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
    _duffy_fallback_is_disabled,
    _is_auto_quad_order,
    default_duffy_quad_orders,
)


def _validate_builder(builder):
    if builder not in _VALID_BUILDERS:
        raise ValueError(
            f"Unknown builder {builder!r}; expected one of {_VALID_BUILDERS}"
        )
    return builder


def _is_duffy_build_method(build_method):
    return build_method is None or build_method == _TABLE_BUILD_METHOD


def _describe_slot(req):
    return (
        f"(dim={req.dim}, kernel={req.kernel_type!r}, "
        f"q={req.q_order}, level={req.source_box_level})"
    )


def _sqlite_uri(filename, mode):
    return f"file:{quote(str(filename), safe='/\\:')}?mode={mode}"


def _build_table_payload_dict(table):
    is_red = bool(getattr(table, "table_data_is_symmetry_reduced", False))
    arrays = {
        "q_points": np.asarray(table.q_points),
        "mode_normalizers": np.asarray(table.mode_normalizers),
        "kernel_exterior_normalizers": np.asarray(
            table.kernel_exterior_normalizers
        ),
        "interaction_case_vecs": np.asarray(table.interaction_case_vecs),
        "case_indices": np.asarray(table.case_indices),
        "table_data_is_symmetry_reduced": np.array(
            [1 if is_red else 0], dtype=np.int8
        ),
    }
    if getattr(table, "symmetry_source_direction", None) is not None:
        arrays["symmetry_source_direction"] = np.asarray(
            table.symmetry_source_direction, dtype=np.float64
        )
    if is_red and hasattr(table, "get_reduced_table_data"):
        rids, rvals = table.get_reduced_table_data()
        arrays["reduced_entry_ids"] = np.asarray(rids, dtype=np.int64)
        arrays["reduced_data"] = np.asarray(rvals)
    else:
        arrays["data"] = np.asarray(table.data)

    for attr in ("build_routing", "build_fallback_reason"):
        val = getattr(table, attr, None)
        if val is not None:
            arrays[attr] = np.array([str(val)])
    if getattr(table, "builder_revision", None) is not None:
        arrays["builder_revision"] = np.array(
            [int(table.builder_revision)], dtype=np.int64
        )
    duffy_cfg = getattr(table, "duffy_build_config", None)
    if duffy_cfg is not None:
        if duffy_cfg.regular_quad_order is not None:
            arrays["duffy_regular_quad_order"] = np.array(
                [int(duffy_cfg.regular_quad_order)], dtype=np.int64
            )
        if duffy_cfg.radial_quad_order is not None:
            arrays["duffy_radial_quad_order"] = np.array(
                [int(duffy_cfg.radial_quad_order)], dtype=np.int64
            )
        if duffy_cfg.radial_rule is not None:
            arrays["duffy_radial_rule"] = np.array([str(duffy_cfg.radial_rule)])
    return arrays


def _serialize_table_payload(table, *, _payload=None, compressed=False):
    buf = io.BytesIO()
    arrays = _build_table_payload_dict(table) if _payload is None else _payload
    (np.savez_compressed if compressed else np.savez)(buf, **arrays)
    return buf.getvalue()


def _resolve_decompress_workers(n_tasks, total_bytes, max_workers):
    if max_workers is not None:
        w = int(max_workers)
        if w < 1:
            raise ValueError(f"max_workers must be >= 1, got {w}")
        return min(w, max(int(n_tasks), 1))
    if n_tasks <= 1 or total_bytes < _PARALLEL_DECOMPRESS_MIN_BYTES:
        return 1
    return min(int(n_tasks), os.cpu_count() or 1, 16)


@lru_cache(maxsize=256)
def _parse_npy_header_cached(version: tuple[int, int], header_bytes: bytes):
    """Parse a v1.0/v2.0 ``.npy`` header once per distinct header byte string."""
    buf = io.BytesIO(header_bytes)
    reader = (
        _np_format.read_array_header_1_0
        if version == (1, 0)
        else _np_format.read_array_header_2_0
    )
    return reader(buf)


def _read_npy_member(raw):
    """Read one ``.npy`` member without copying its buffer twice."""
    mv = memoryview(raw).cast("B")
    if len(mv) < 10 or bytes(mv[:6]) != _NPY_MAGIC_PREFIX:
        return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)
    ver = (int(mv[6]), int(mv[7]))
    if ver == (1, 0):
        hdr_len = struct.unpack_from("<H", mv, 8)[0]
        offset = 10 + hdr_len
    elif ver == (2, 0):
        if len(mv) < 12:
            return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)
        hdr_len = struct.unpack_from("<I", mv, 8)[0]
        offset = 12 + hdr_len
    else:
        return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)
    if offset > len(mv):
        return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)
    shape, fortran, dtype = _parse_npy_header_cached(ver, bytes(mv[8:offset]))
    if dtype.hasobject or dtype.itemsize == 0:
        return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)
    count = 1
    for ext in shape:
        count *= int(ext)
    if len(mv) - offset < count * dtype.itemsize:
        raise ValueError("npy member is shorter than its header states")
    data = (
        np.frombuffer(mv, dtype=dtype, count=count, offset=offset).copy()
        if count
        else np.ndarray(0, dtype=dtype)
    )
    return data.reshape(shape[::-1]).transpose() if fortran else data.reshape(shape)


def _decode_zip_member(mv, blob, info):
    """Decompress and decode one ``.npy`` ZIP archive member thread-safely."""
    name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
    raw = None
    off = info.header_offset
    if (
        not (info.flag_bits & 0x1)
        and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
        and off >= 0
        and off + 30 <= len(mv)
        and mv[off : off + 4] == _ZIP_LOCAL_HEADER_MAGIC
    ):
        fn_len, ex_len = struct.unpack_from("<HH", mv, off + 26)
        start = off + 30 + fn_len + ex_len
        end = start + info.compress_size
        if end <= len(mv):
            if (
                info.compress_type == zipfile.ZIP_STORED
                and info.compress_size == info.file_size
            ):
                raw_slice = mv[start:end]
                if (zlib.crc32(raw_slice) & 0xFFFFFFFF) != info.CRC:
                    raise zipfile.BadZipFile(
                        f"Bad CRC-32 for file {info.filename!r}"
                    )
                raw = raw_slice
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                try:
                    raw_bytes = zlib.decompress(mv[start:end], -zlib.MAX_WBITS)
                except zlib.error as exc:
                    raise zipfile.BadZipFile(
                        f"Corrupt deflate stream for file {info.filename!r}"
                    ) from exc
                if (
                    len(raw_bytes) != info.file_size
                    or (zlib.crc32(raw_bytes) & 0xFFFFFFFF) != info.CRC
                ):
                    raise zipfile.BadZipFile(
                        f"Bad CRC-32 for file {info.filename!r}"
                    )
                raw = raw_bytes
    if raw is None:
        with zipfile.ZipFile(io.BytesIO(blob), "r") as zf:
            raw = zf.read(info.filename)
    return name, _read_npy_member(raw)


def _deserialize_table_payload(blob, *, max_workers=None):
    """Deserialize an SQLite ``.npz`` payload BLOB (parallelized above 4 MiB)."""
    mv = memoryview(blob).cast("B")
    with zipfile.ZipFile(io.BytesIO(mv), "r") as zf:
        infos = zf.infolist()
    if not infos:
        return {}
    total = sum(max(int(i.compress_size), int(i.file_size)) for i in infos)
    workers = _resolve_decompress_workers(len(infos), total, max_workers)
    if workers <= 1:
        return dict(_decode_zip_member(mv, blob, info) for info in infos)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(lambda info: _decode_zip_member(mv, blob, info), infos))


def _decompress_single_orbit_blob(blob):
    mv = memoryview(blob).cast("B")
    prefix = bytes(mv[:6])
    if prefix.startswith((_ZIP_LOCAL_HEADER_MAGIC, _ZIP_EOCD_MAGIC)):
        return _deserialize_table_payload(blob, max_workers=1)
    if prefix.startswith(_NPY_MAGIC_PREFIX):
        return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)
    try:
        raw = zlib.decompress(mv)
    except zlib.error as exc:
        raise ValueError(
            "orbit blob is neither a valid .npz/.npy nor zlib stream"
        ) from exc
    if raw.startswith((_ZIP_LOCAL_HEADER_MAGIC, _ZIP_EOCD_MAGIC)):
        return _deserialize_table_payload(raw, max_workers=1)
    return _np_format.read_array(io.BytesIO(raw), allow_pickle=False)


def decompress_orbit_blobs(blobs, *, max_workers=None):
    """Decompress and unpack SQLite/orbit blobs in parallel via ThreadPoolExecutor.

    Accepts either a mapping ``{key: blob}`` or a sequence ``[blob, ...]`` and
    returns a matching ``dict`` or ``list`` with bit-exact parity against
    sequential ``max_workers=1`` execution.
    """
    is_map = isinstance(blobs, Mapping)
    keys = list(blobs.keys()) if is_map else None
    items = [blobs[k] for k in keys] if is_map else list(blobs)
    if not items:
        return {} if is_map else []
    total = sum(len(memoryview(b).cast("B")) for b in items)
    workers = _resolve_decompress_workers(len(items), total, max_workers)
    if workers <= 1:
        decoded = [_decompress_single_orbit_blob(b) for b in items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            decoded = list(ex.map(_decompress_single_orbit_blob, items))
    return dict(zip(keys, decoded, strict=True)) if is_map else decoded


def _is_payload_manifest(blob):
    return (
        blob is not None
        and bytes(memoryview(blob).cast("B")[: len(_PAYLOAD_MANIFEST_MAGIC)])
        == _PAYLOAD_MANIFEST_MAGIC
    )


def _payload_checksum_arrays(payload):
    if "reduced_entry_ids" in payload and "reduced_data" in payload:
        return payload["reduced_entry_ids"], payload["reduced_data"]
    if "data" in payload:
        data = np.asarray(payload["data"])
        return np.arange(data.size, dtype=np.int64), data
    raise KeyError("payload is missing table data arrays")


def _external_payload_checksum(payload):
    h = hashlib.sha256()
    for name in sorted(payload):
        arr = np.ascontiguousarray(payload[name])
        if arr.dtype.kind == "U":
            h.update(f"{name}:U:{arr.shape}:".encode("ascii"))
            h.update(b"\x00".join(str(s).encode("utf-8") for s in arr.ravel()))
        else:
            arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
            h.update(f"{name}:{arr.dtype.str}:{arr.shape}:".encode("ascii"))
            h.update(memoryview(arr).cast("B"))
        h.update(b"\x01")
    return h.hexdigest()


def _to_stable_jsonable(value):
    if is_dataclass(value) and not isinstance(value, type):
        return _to_stable_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _to_stable_jsonable(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_to_stable_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _to_stable_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _to_stable_jsonable(value.item())
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    return value


def _external_registration_checksum(payload, req, cache_kwargs, record_fields):
    filtered = {}
    for k, v in cache_kwargs.items():
        if k == "external_payload_checksum" or v is None:
            continue
        try:
            _serialize_scalar(v)
        except TypeError:
            continue
        filtered[k] = v
    identity = {
        "slot": {
            "dim": int(req.dim),
            "kernel_type": str(req.kernel_type),
            "q_order": int(req.q_order),
            "source_box_level": int(req.source_box_level),
        },
        "record": {k: record_fields[k] for k in _CHECKSUMMED_RECORD_FIELDS},
        "kwargs": _to_stable_jsonable(filtered),
    }
    h = hashlib.sha256()
    h.update(_external_payload_checksum(payload).encode("ascii"))
    h.update(b":")
    h.update(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return h.hexdigest()


def _unsafe_payload_dtype(payload, target_dtype):
    target = np.dtype(target_dtype)
    data_key = "reduced_data" if "reduced_data" in payload else "data"
    for name in (data_key, *_DTYPE_CONSTRAINED_PAYLOAD_ARRAYS):
        if name in payload:
            arr_dt = np.asarray(payload[name]).dtype
            if not np.can_cast(arr_dt, target, casting="safe"):
                return name, arr_dt
    return None


def _table_exceeds_dtype_range(table):
    """Whether a reduced table cast from float64 holds unrepresentable values."""
    return not np.all(np.isfinite(table.get_reduced_table_data()[1]))


def _float64_table_as_dtype(table, table_dtype):
    """The just-built double precision *table* cast to *table_dtype*."""
    out = copy.copy(table)
    out.dtype = np.dtype(table_dtype).type
    out._orbit_info_cache = {}  # holds signs of the table's dtype
    out.q_points = np.asarray(table.q_points, dtype=out._get_geom_dtype())
    out.mode_normalizers = table.mode_normalizers.astype(out.dtype)
    out.kernel_exterior_normalizers = table.kernel_exterior_normalizers.astype(
        out.dtype
    )
    with np.errstate(over="ignore"):
        out.set_reduced_table_data(*table.get_reduced_table_data())
    if _table_exceeds_dtype_range(out):
        raise ValueError(
            f"the table's entries exceed the range of dtype "
            f"{np.dtype(table_dtype)!s}"
        )
    return out


def _normalize_symmetry_source_direction(direction):
    if direction is None:
        return None
    vec = np.asarray(direction, dtype=np.float64).ravel()
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        raise ValueError(
            "symmetry_source_direction must be a finite non-empty vector"
        )
    return [float(v) for v in vec]


def _serialize_scalar(value):
    if isinstance(value, (bool, np.bool_)):
        return "bool", "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)):
        return "int", str(int(value))
    if isinstance(value, (float, np.floating)):
        return "float", repr(float(value))
    if isinstance(value, (complex, np.complexfloating)):
        return "complex", json.dumps([float(value.real), float(value.imag)])
    if isinstance(value, str):
        return "str", value
    raise TypeError(
        f"unsupported scalar cache value type: {type(value).__name__}"
    )


def _deserialize_scalar(value_type, value_text):
    if value_type == "bool":
        return value_text in ("1", "true", "True")
    if value_type == "int":
        return int(value_text)
    if value_type == "float":
        return float(value_text)
    if value_type == "complex":
        re, im = json.loads(value_text)
        return complex(re, im)
    if value_type == "str":
        return str(value_text)
    raise ValueError(f"unsupported cached scalar value_type: {value_type!r}")


def _coerce_sqlite_int(value, field_name="value"):
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) in (4, 8):
            dt = np.int32 if len(raw) == 4 else np.int64
            return int(np.frombuffer(raw, dtype=dt)[0])
    raise TypeError(f"cannot coerce SQLite {field_name}={value!r} to int")


def _direct_build_routing(table):
    routing = getattr(table, "build_routing", None)
    return "unknown" if routing is None else str(routing)


def _direct_build_fallback_reason(table):
    return getattr(table, "build_fallback_reason", None)


def _restore_duffy_payload_metadata(table, payload):
    """Restore persisted Duffy quadrature rule metadata onto *table*."""
    if (
        "duffy_regular_quad_order" not in payload
        or "duffy_radial_quad_order" not in payload
    ):
        return
    reg = int(payload["duffy_regular_quad_order"].item())
    rad = int(payload["duffy_radial_quad_order"].item())
    rule = (
        str(payload["duffy_radial_rule"][0])
        if "duffy_radial_rule" in payload
        else "tanh-sinh-fast"
    )
    table.duffy_build_config = DuffyBuildConfig(
        radial_rule=rule,
        regular_quad_order=reg,
        radial_quad_order=rad,
    )
    table.last_duffy_order_selection = {
        "selected_regular_quad_order": reg,
        "selected_radial_quad_order": rad,
    }


def _legacy_duffy_default_orders(dim: int) -> tuple[int, int]:
    """Return the pre-revision-3 fixed default Duffy quadrature orders."""
    d = int(dim)
    return (2 if d == 1 else (16 if d == 3 else 20), 41 if d == 1 else 61)


def _validate_cached_duffy_rule(
    req,
    build_method,
    table,
    loaded_kwargs,
    kwargs,
    *,
    build_config_json_fn,
    decode_build_config_fn,
):
    """Validate cached Duffy builder revision and quadrature rule compatibility.

    Rejects pre-revision-3 Duffy records whose implicit/automatic quadrature
    orders changed under order-adaptive defaults, and rejects any cached Duffy
    record whose concrete quadrature rule differs from an explicit request.
    """
    stored_json = loaded_kwargs.get("build_config_json")
    try:
        stored_cfg = decode_build_config_fn(stored_json)
    except Exception:
        stored_cfg = None

    if build_method != EXTERNAL_TABLE_BUILD_METHOD:
        rev = getattr(table, "builder_revision", None)
        is_pre_rev3 = rev is None or int(rev) < DUFFY_BUILDER_REVISION
        stored_has_auto = (
            stored_cfg is None
            or _is_auto_quad_order(stored_cfg.regular_quad_order)
            or _is_auto_quad_order(stored_cfg.radial_quad_order)
        )
        if is_pre_rev3 and stored_has_auto:
            rule = (
                "tanh-sinh-fast"
                if stored_cfg is None
                else str(stored_cfg.radial_rule)
            )
            if _legacy_duffy_default_orders(req.dim) != default_duffy_quad_orders(
                req.dim, req.q_order, radial_rule=rule
            ):
                raise KeyError(
                    "cached Duffy table predates order-adaptive defaults; "
                    "rebuild required"
                )

    req_cfg_json = build_config_json_fn(kwargs)
    if req_cfg_json is None:
        return
    req_cfg = kwargs.get("build_config")
    if isinstance(req_cfg, DuffyBuildConfig):
        req_key = req_cfg.cache_key(req.dim, req.q_order)
        table_cfg = getattr(table, "duffy_build_config", None)
        if isinstance(stored_cfg, DuffyBuildConfig):
            stored_key = stored_cfg.cache_key(req.dim, req.q_order)
        elif isinstance(table_cfg, DuffyBuildConfig):
            stored_key = table_cfg.cache_key(req.dim, req.q_order)
        else:
            stored_key = None
        if stored_key != req_key:
            raise KeyError("cached build_config mismatch")
        return

    if stored_json != req_cfg_json:
        norm = (
            build_config_json_fn({"build_config": stored_cfg})
            if stored_cfg is not None
            else None
        )
        if norm != req_cfg_json:
            raise KeyError("cached build_config mismatch")


def _refuse_unverified_build_routing(table, req, build_method=None):
    if (
        not _duffy_fallback_is_disabled()
        or build_method == EXTERNAL_TABLE_BUILD_METHOD
    ):
        return
    routing = _direct_build_routing(table)
    if routing in DUFFY_BUILD_ROUTINGS and routing != "scalar-fallback":
        return
    reason = (
        _direct_build_fallback_reason(table)
        if routing == "scalar-fallback"
        else None
    )
    detail = f"routing={routing!r}" + (f" ({reason})" if reason else "")
    raise UnverifiedBuildRoutingError(
        f"cached table (dim={req.dim}, kernel={req.kernel_type}, "
        f"q={req.q_order}, level={req.source_box_level}) rejected under "
        f"VOLUMENTIAL_DUFFY_NO_FALLBACK: {detail}"
    )


class _LazySumpyKernelCallable:
    """Defer SymPy lambdification until a scalar fallback actually evaluates it."""

    def __init__(self, sumpy_knl, dim, parameter_values):
        self._sumpy_knl = sumpy_knl
        self._dim = dim
        self._parameter_values = dict(parameter_values)
        self._fn = None

    def __call__(self, *coords):
        if self._fn is None:
            self._fn = _table_mod.sumpy_kernel_to_lambda(
                self._sumpy_knl,
                fallback_dim=self._dim,
                parameter_values=self._parameter_values,
            )
        return self._fn(*coords)
