# SPDX-License-Identifier: MIT
"""Payload serialization, decompression, checksums, and scalar codecs for cache."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import struct
import sys
import zipfile
import zlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from typing import Any
from urllib.parse import quote

import numpy as np
from numpy.lib import format as _np_format

from volumential.tables import table as _tbl
from volumential.tables.cache import _types as _t


_CORRUPT_ERRS = (
    OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile, zlib.error,
)
_PAYLOAD_CORRUPT_ERRORS = _CORRUPT_ERRS
_REQUIRED_ARRAYS = (
    "q_points", "mode_normalizers", "kernel_exterior_normalizers",
    "interaction_case_vecs", "case_indices",
)
_OPT_META = (
    ("build_routing", "build_routing", str, None),
    ("build_fallback_reason", "build_fallback_reason", str, None),
    ("builder_revision", "builder_revision", int, np.int64),
)
_DUFFY_META = (
    ("regular_quad_order", "duffy_regular_quad_order", int, np.int64),
    ("radial_quad_order", "duffy_radial_quad_order", int, np.int64),
    ("radial_rule", "duffy_radial_rule", str, None),
)
_SCALAR_CODECS = (
    ((bool, np.bool_), "bool", lambda v: "1" if v else "0"),
    ((int, np.integer), "int", lambda v: str(int(v))),
    ((float, np.floating), "float", lambda v: repr(float(v))),
    ((complex, np.complexfloating), "complex",
     lambda v: json.dumps([float(v.real), float(v.imag)])),
    (str, "str", lambda v: v),
)
_SCALAR_DECODERS = {
    "bool": lambda s: s in ("1", "true", "True"),
    "int": int, "float": float, "str": str,
    "complex": lambda s: complex(*json.loads(s)),
}

def _cache_pkg_attr(name, default):
    pkg = sys.modules.get("volumential.tables.cache")
    val = None if pkg is None else getattr(pkg, name, None)
    return default if val is None else val
def _free_space_attr(name):
    try:
        from volumential.kernels import free_space
    except ImportError:
        return None
    return getattr(free_space, name, None)
def _parallel_map(fn, items, workers):
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))
def _validate_builder(builder):
    if builder not in _t._VALID_BUILDERS:
        raise ValueError(
            f"Unknown builder {builder!r}; expected {_t._VALID_BUILDERS}"
        )
    return builder
def _is_duffy_build_method(bm):
    return bm is None or bm == _t._TABLE_BUILD_METHOD
def _describe_slot(req):
    return (
        f"(dim={req.dim}, kernel={req.kernel_type!r}, "
        f"q={req.q_order}, level={req.source_box_level})"
    )
def _sqlite_uri(filename, mode):
    return f"file:{quote(str(filename), safe='/\\:')}?mode={mode}"

def _add_opt_meta(arrs, obj, specs):
    if obj is None:
        return
    for attr, key, cast, dt in specs:
        if (val := getattr(obj, attr, None)) is not None:
            arrs[key] = np.array([cast(val)], dtype=dt)

def _build_table_payload_dict(table):
    is_red = bool(getattr(table, "table_data_is_symmetry_reduced", False))
    arrs = {k: np.asarray(getattr(table, k)) for k in _REQUIRED_ARRAYS}
    arrs["table_data_is_symmetry_reduced"] = np.array([int(is_red)], dtype=np.int8)
    if (sym := getattr(table, "symmetry_source_direction", None)) is not None:
        arrs["symmetry_source_direction"] = np.asarray(sym, dtype=np.float64)
    if is_red and hasattr(table, "get_reduced_table_data"):
        rids, rvals = table.get_reduced_table_data()
        arrs["reduced_entry_ids"] = np.asarray(rids, dtype=np.int64)
        arrs["reduced_data"] = np.asarray(rvals)
    else:
        arrs["data"] = np.asarray(table.data)
    _add_opt_meta(arrs, table, _OPT_META)
    _add_opt_meta(arrs, getattr(table, "duffy_build_config", None), _DUFFY_META)
    return arrs

def _serialize_table_payload(table, *, _payload=None, compressed=False):
    buf = io.BytesIO()
    arrs = _build_table_payload_dict(table) if _payload is None else _payload
    saver: Any = np.savez_compressed if compressed else np.savez
    saver(buf, **arrs)
    return buf.getvalue()
def _resolve_decompress_workers(n_tasks, total_bytes, max_workers):
    if max_workers is not None:
        if (w := int(max_workers)) < 1:
            raise ValueError(f"max_workers must be >= 1, got {w}")
        return min(w, max(int(n_tasks), 1))
    if n_tasks <= 1 or total_bytes < _t._PARALLEL_DECOMPRESS_MIN_BYTES:
        return 1
    return min(int(n_tasks), os.cpu_count() or 1, 16)

def _read_npy_member(raw):
    arr = _np_format.read_array(io.BytesIO(raw), allow_pickle=False)
    return arr if arr.flags.writeable else arr.copy()
def _decode_zip_member(mv, blob, info):
    """Decompress and decode one ``.npy`` ZIP archive member without copying."""
    name = info.filename.removesuffix(".npy")
    raw = None
    off = info.header_offset
    if (
        not (info.flag_bits & 0x1)
        and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
        and off >= 0
        and off + 30 <= len(mv)
        and mv[off : off + 4] == _t._ZIP_LOCAL_HEADER_MAGIC
    ):
        fn_len, ex_len = struct.unpack_from("<HH", mv, off + 26)
        start = off + 30 + fn_len + ex_len
        end = start + info.compress_size
        if end <= len(mv):
            if (
                info.compress_type == zipfile.ZIP_STORED
                and info.compress_size == info.file_size
            ):
                sl = mv[start:end]
                if (zlib.crc32(sl) & 0xFFFFFFFF) != info.CRC:
                    raise zipfile.BadZipFile(f"Bad CRC-32 for {info.filename!r}")
                raw = sl
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                try:
                    raw_b = zlib.decompress(mv[start:end], -zlib.MAX_WBITS)
                except zlib.error as exc:
                    raise zipfile.BadZipFile(
                        f"Corrupt deflate stream for {info.filename!r}"
                    ) from exc
                if (
                    len(raw_b) != info.file_size
                    or (zlib.crc32(raw_b) & 0xFFFFFFFF) != info.CRC
                ):
                    raise zipfile.BadZipFile(f"Bad CRC-32 for {info.filename!r}")
                raw = raw_b
    if raw is None:
        with zipfile.ZipFile(io.BytesIO(blob), "r") as zf:
            raw = zf.read(info.filename)
    return name, _read_npy_member(raw)

def _deserialize_table_payload(blob, *, max_workers=None):
    mv = memoryview(blob).cast("B")
    with zipfile.ZipFile(io.BytesIO(mv), "r") as zf:
        infos = zf.infolist()
    if not infos:
        return {}
    tot = sum(max(int(i.compress_size), int(i.file_size)) for i in infos)
    w = _resolve_decompress_workers(len(infos), tot, max_workers)
    return dict(_parallel_map(lambda i: _decode_zip_member(mv, blob, i), infos, w))
def _deserialize_blob(blob, *, max_workers=None):
    fn = _cache_pkg_attr("_deserialize_table_payload", _deserialize_table_payload)
    try:
        return fn(blob) if max_workers is None else fn(blob, max_workers=max_workers)
    except _CORRUPT_ERRS as exc:
        raise KeyError("table cache payload is corrupted") from exc

def _decompress_single_orbit_blob(blob):
    mv = memoryview(blob).cast("B")
    zm = (_t._ZIP_LOCAL_HEADER_MAGIC, _t._ZIP_EOCD_MAGIC)
    if not bytes(mv[:6]).startswith((*zm, _t._NPY_MAGIC_PREFIX)):
        try:
            mv = memoryview(zlib.decompress(mv)).cast("B")
        except zlib.error as exc:
            raise ValueError("orbit blob is neither .npz/.npy nor zlib") from exc
    if bytes(mv[:4]).startswith(zm):
        return _deserialize_table_payload(mv, max_workers=1)
    return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)

def decompress_orbit_blobs(blobs, *, max_workers=None):
    """Decompress and unpack SQLite/orbit blobs in parallel via threads."""
    if isinstance(blobs, Mapping):
        keys, items = list(blobs.keys()), list(blobs.values())
    else:
        keys, items = None, list(blobs)
    if not items:
        return {} if keys is not None else []
    tot = sum(len(memoryview(b).cast("B")) for b in items)
    w = _resolve_decompress_workers(len(items), tot, max_workers)
    dec = _parallel_map(_decompress_single_orbit_blob, items, w)
    return dict(zip(keys, dec, strict=True)) if keys is not None else dec

def _is_payload_manifest(blob):
    mg = _t._PAYLOAD_MANIFEST_MAGIC
    return blob is not None and bytes(memoryview(blob).cast("B")[: len(mg)]) == mg
def _payload_checksum_arrays(pl):
    if "reduced_entry_ids" in pl and "reduced_data" in pl:
        return pl["reduced_entry_ids"], pl["reduced_data"]
    if "data" in pl:
        data = np.asarray(pl["data"])
        return np.arange(data.size, dtype=np.int64), data
    raise KeyError("payload is missing table data arrays")

def _external_payload_checksum(pl):
    h = hashlib.sha256()
    for name in sorted(pl):
        arr = np.ascontiguousarray(pl[name])
        if arr.dtype.kind == "U":
            h.update(f"{name}:U:{arr.shape}:".encode("ascii"))
            h.update(b"\x00".join(str(s).encode() for s in arr.ravel()))
        else:
            arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
            h.update(f"{name}:{arr.dtype.str}:{arr.shape}:".encode("ascii"))
            h.update(memoryview(arr).cast("B"))
        h.update(b"\x01")
    return h.hexdigest()

def _to_stable_jsonable(v):
    if is_dataclass(v) and not isinstance(v, type):
        return _to_stable_jsonable(asdict(v))
    if isinstance(v, dict):
        return {str(k): _to_stable_jsonable(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [_to_stable_jsonable(x) for x in v]
    if isinstance(v, (np.ndarray, np.generic)):
        val = v.tolist() if isinstance(v, np.ndarray) else v.item()
        return _to_stable_jsonable(val)
    if isinstance(v, complex):
        return {"real": float(v.real), "imag": float(v.imag)}
    return v

def _external_registration_checksum(pl, req, ckw, rf):
    filt = {}
    for k, v in ckw.items():
        if k == "external_payload_checksum" or v is None:
            continue
        try:
            _serialize_scalar(v)
        except TypeError:
            continue
        filt[k] = v
    ident = {
        "slot": {
            "dim": int(req.dim), "kernel_type": str(req.kernel_type),
            "q_order": int(req.q_order),
            "source_box_level": int(req.source_box_level),
        },
        "record": {k: rf[k] for k in _t._CHECKSUMMED_RECORD_FIELDS},
        "kwargs": _to_stable_jsonable(filt),
    }
    raw = (
        f"{_external_payload_checksum(pl)}:"
        f"{json.dumps(ident, sort_keys=True, separators=(',', ':'))}"
    ).encode()
    return hashlib.sha256(raw).hexdigest()

def _unsafe_payload_dtype(pl, target_dtype):
    target = np.dtype(target_dtype)
    dk = "reduced_data" if "reduced_data" in pl else "data"
    for name in (dk, *_t._DTYPE_CONSTRAINED_PAYLOAD_ARRAYS):
        if name in pl and not np.can_cast(
            (dt := np.asarray(pl[name]).dtype), target, casting="safe"
        ):
            return name, dt
    return None
def _table_exceeds_dtype_range(table):
    return not np.all(np.isfinite(table.get_reduced_table_data()[1]))

def _float64_table_as_dtype(table, dt):
    out = copy.copy(table)
    out.dtype, out._orbit_info_cache = np.dtype(dt).type, {}
    out.q_points = np.asarray(table.q_points, dtype=out._get_geom_dtype())
    out.mode_normalizers = table.mode_normalizers.astype(out.dtype)
    out.kernel_exterior_normalizers = (
        table.kernel_exterior_normalizers.astype(out.dtype)
    )
    with np.errstate(over="ignore"):
        out.set_reduced_table_data(*table.get_reduced_table_data())
    if _table_exceeds_dtype_range(out):
        raise ValueError(
            f"the table's entries exceed the range of dtype {np.dtype(dt)!s}"
        )
    return out

def _normalize_symmetry_source_direction(direction):
    if direction is None:
        return None
    vec = np.asarray(direction, dtype=np.float64).ravel()
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        raise ValueError("symmetry_source_direction must be finite and non-empty")
    return [float(v) for v in vec]
def _serialize_scalar(value):
    for typ, tag, enc in _SCALAR_CODECS:
        if isinstance(value, typ):
            return tag, enc(value)
    raise TypeError(f"unsupported scalar cache value type: {type(value).__name__}")
def _deserialize_scalar(vt, vx):
    if (fn := _SCALAR_DECODERS.get(vt)) is None:
        raise ValueError(f"unsupported cached scalar value_type: {vt!r}")
    return fn(vx)
def _coerce_sqlite_int(value, field_name="value"):
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if (
        isinstance(value, (bytes, bytearray, memoryview))
        and len(raw := bytes(value)) in (4, 8)
    ):
        dt = np.int32 if len(raw) == 4 else np.int64
        return int(np.frombuffer(raw, dtype=dt)[0])
    raise TypeError(f"cannot coerce SQLite {field_name}={value!r} to int")
def _direct_build_routing(table):
    r = getattr(table, "build_routing", None)
    return "unknown" if r is None else str(r)

def _restore_duffy_payload_metadata(table, pl):
    if "duffy_regular_quad_order" not in pl or "duffy_radial_quad_order" not in pl:
        return
    reg = int(pl["duffy_regular_quad_order"].item())
    rad = int(pl["duffy_radial_quad_order"].item())
    rule = (
        str(pl["duffy_radial_rule"][0])
        if "duffy_radial_rule" in pl else "tanh-sinh-fast"
    )
    table.duffy_build_config = _tbl.DuffyBuildConfig(
        radial_rule=rule, regular_quad_order=reg, radial_quad_order=rad
    )
    table.last_duffy_order_selection = {
        "selected_regular_quad_order": reg, "selected_radial_quad_order": rad,
    }

def _validate_cached_duffy_rule(
    req, bm, table, lkw, kw, *, build_config_json_fn, decode_build_config_fn
):
    sjson = lkw.get("build_config_json")
    try:
        scfg = decode_build_config_fn(sjson)
    except Exception:
        scfg = None
    if bm != _tbl.EXTERNAL_TABLE_BUILD_METHOD:
        rev = getattr(table, "builder_revision", None)
        auto = (
            scfg is None
            or _tbl._is_auto_quad_order(scfg.regular_quad_order)
            or _tbl._is_auto_quad_order(scfg.radial_quad_order)
        )
        if (rev is None or int(rev) < _tbl.DUFFY_BUILDER_REVISION) and auto:
            rule = "tanh-sinh-fast" if scfg is None else str(scfg.radial_rule)
            cur = _tbl.default_duffy_quad_orders(
                req.dim, req.q_order, radial_rule=rule
            )
            d = int(req.dim)
            leg = (2 if d == 1 else (16 if d == 3 else 20), 41 if d == 1 else 61)
            if leg != cur:
                raise KeyError("cached Duffy table predates order-adaptive defaults")
    if (rjson := build_config_json_fn(kw)) is None:
        return
    dcls = _tbl.DuffyBuildConfig
    if isinstance((rcfg := kw.get("build_config")), dcls):
        cfg = (
            scfg if isinstance(scfg, dcls)
            else getattr(table, "duffy_build_config", None)
        )
        skey = cfg.cache_key(req.dim, req.q_order) if isinstance(cfg, dcls) else None
        if skey != rcfg.cache_key(req.dim, req.q_order):
            raise KeyError("cached build_config mismatch")
    elif sjson != rjson and (
        scfg is None or build_config_json_fn({"build_config": scfg}) != rjson
    ):
        raise KeyError("cached build_config mismatch")

def _refuse_unverified_build_routing(table, req, bm=None):
    if (
        not _tbl._duffy_fallback_is_disabled()
        or bm == _tbl.EXTERNAL_TABLE_BUILD_METHOD
    ):
        return
    rt = _direct_build_routing(table)
    if rt in _tbl.DUFFY_BUILD_ROUTINGS and rt != "scalar-fallback":
        return
    rsn = (
        getattr(table, "build_fallback_reason", None)
        if rt == "scalar-fallback" else None
    )
    detail = f"routing={rt!r}" + (f" ({rsn})" if rsn else "")
    raise _t.UnverifiedBuildRoutingError(
        f"cached table {_describe_slot(req)} rejected under "
        f"VOLUMENTIAL_DUFFY_NO_FALLBACK: {detail}"
    )

class _LazySumpyKernelCallable:
    """Defer SymPy lambdification until a scalar fallback actually evaluates it."""
    def __init__(self, sumpy_knl, dim, parameter_values):
        self._sumpy_knl, self._dim = sumpy_knl, dim
        self._parameter_values, self._fn = dict(parameter_values), None
    def __call__(self, *coords):
        if self._fn is None:
            self._fn = _tbl.sumpy_kernel_to_lambda(
                self._sumpy_knl, fallback_dim=self._dim,
                parameter_values=self._parameter_values,
            )
        return self._fn(*coords)
