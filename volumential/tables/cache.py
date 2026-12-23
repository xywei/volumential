# SPDX-License-Identifier: MIT
"""SQLite-backed caching and registration for near-field interaction tables."""

import copy
import hashlib
import io
import json
import logging
import numbers
import os
import sqlite3
import struct
import tempfile
import time
import warnings
import zipfile
import zlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, is_dataclass
from functools import lru_cache
from urllib.parse import quote

import numpy as np
from numpy.lib import format as _np_format

from volumential.kernels.free_space import (
    CahnHilliardKernel,
    ConstantKernel,
    _CahnHilliardLaplacianKernel,
    _extract_cahn_hilliard_coefficients,
    _uses_screened_derivative_table,
    _uses_tensor_component_symmetry,
    maxwell_wave_number,
)
from volumential.tables import table as _table_mod
from volumential.tables.orbits import _cached_list1_gallery, _make_case_encoder
from volumential.tables.table import (
    DUFFY_BUILD_ROUTINGS,
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
    NearFieldInteractionTable,
    _duffy_fallback_is_disabled,
    _require_integrable_duffy_kernel,
)

logger = logging.getLogger("NearFieldInteractionTableManager")

_TABLE_BUILD_METHOD = "DuffyRadial"
_ACCEPTED_BUILD_METHODS = (_TABLE_BUILD_METHOD, EXTERNAL_TABLE_BUILD_METHOD)
_VALID_BUILDERS = ("auto", "identity", "duffy")
_IDENTITY_BENIGN_TABLE_KWARGS = frozenset({"progress_bar", "queue", "cl_ctx", "verbose"})
#: Request options the automatic builder accepts for an identity build; the
#: kernel options only where they describe the ``kernel_type``'s own kernel.
_IDENTITY_AUTO_REQUEST_KWARGS = frozenset({"dtype", "identity_config", "sumpy_knl", "kernel_extra_kwargs"})
#: Table dtypes narrower than the identity builder's float64: such a request
#: is built and stored in float64 and cast when the table is materialized.
_IDENTITY_CAST_DTYPES = (np.float32, np.complex64)
TABLE_CACHE_SCHEMA_VERSION = "5.0"

#: Largest serialized table payload, in bytes, stored as one SQLite value.
#: Larger payloads are stored in chunks of at most this size (and at most half
#: ``SQLITE_LIMIT_LENGTH``) with a CRC-32 manifest in ``payload``.
PAYLOAD_CHUNK_BYTES = 1 << 28
_PAYLOAD_MANIFEST_MAGIC = b"VLPCHNK1"

_PAYLOAD_OWNED_ATTRIBUTES = frozenset(
    {"build_routing", "build_fallback_reason", "builder_revision"}
)
_DTYPE_CONSTRAINED_PAYLOAD_ARRAYS = ("mode_normalizers", "kernel_exterior_normalizers")
_CHECKSUMMED_RECORD_FIELDS = (
    "n_q_points", "quad_order", "n_pairs", "source_box_extent",
    "case_encoding_base", "case_encoding_shift", "build_method", "kernel_type_cached",
)
_SUPPORTED_KERNELS = (
    "Laplace", "Laplace-Dx", "Laplace-Dy", "Laplace-Dz",
    "Laplace-SrcDx", "Laplace-SrcDy", "Laplace-SrcDz",
    "Biharmonic", "Biharmonic-Dx", "Biharmonic-Dy", "Biharmonic-Dz",
    "Biharmonic-SrcDx", "Biharmonic-SrcDy", "Biharmonic-SrcDz",
    "Constant", "Yukawa", "Yukawa-Dx", "Yukawa-Dy", "Yukawa-Dz",
    "Cahn-Hilliard", "Cahn-Hilliard-Laplacian", "Cahn-Hilliard-Dx",
    "Cahn-Hilliard-Dy", "Cahn-Hilliard-Laplacian-Dx", "Cahn-Hilliard-Laplacian-Dy",
)
#: The names above whose tables :mod:`volumential.tables.recipes` assembles.
_RECIPE_KERNELS = (
    "Constant", "Laplace-SrcDx", "Laplace-SrcDy", "Laplace-SrcDz",
    "Biharmonic-SrcDx", "Biharmonic-SrcDy", "Biharmonic-SrcDz",
)
#: Bases of recipes, stored and served by name but not offered as kernels: the
#: biharmonic's second and third target derivatives, the axes in increasing order.
_INTERNAL_KERNELS = (
    "Biharmonic-Dxx", "Biharmonic-Dxy", "Biharmonic-Dxz",
    "Biharmonic-Dyy", "Biharmonic-Dyz", "Biharmonic-Dzz",
    "Biharmonic-Dxxx", "Biharmonic-Dxxy", "Biharmonic-Dxxz", "Biharmonic-Dxyy",
    "Biharmonic-Dxyz", "Biharmonic-Dxzz", "Biharmonic-Dyyy", "Biharmonic-Dyyz",
    "Biharmonic-Dyzz", "Biharmonic-Dzzz",
)
_REGISTERED_KERNELS = _SUPPORTED_KERNELS + _INTERNAL_KERNELS
_SLOT_WHERE = "dim=? AND kernel_type=? AND q_order=? AND source_box_level=?"
_ZIP_LOCAL_HEADER_MAGIC = b"PK\x03\x04"
_ZIP_EOCD_MAGIC = b"PK\x05\x06"
_NPY_MAGIC_PREFIX = b"\x93NUMPY"
_PARALLEL_DECOMPRESS_MIN_BYTES = 4 * 1024 * 1024


# {{{ request / spec dataclasses


@dataclass(frozen=True)
class KernelSpec:
    """Identifies the kernel dimension and canonical cache name."""

    dim: int
    kernel_type: str

    @classmethod
    def from_args(cls, dim, kernel_type):
        """Normalize raw *dim* and *kernel_type* arguments."""
        d = int(dim)
        if d <= 0:
            raise ValueError(f"dim must be positive, got {d}")
        return cls(dim=d, kernel_type=str(kernel_type))


@dataclass(frozen=True)
class TableDiscretization:
    """Identifies the quadrature order and source-box level of a table slot."""

    q_order: int
    source_box_level: int = 0

    @classmethod
    def from_args(cls, q_order, source_box_level=0):
        """Normalize raw *q_order* and *source_box_level* arguments."""
        q, lev = int(q_order), int(source_box_level)
        if q <= 0:
            raise ValueError(f"q_order must be positive, got {q}")
        if lev < 0:
            raise ValueError(f"source_box_level must be non-negative, got {lev}")
        return cls(q_order=q, source_box_level=lev)


@dataclass(frozen=True)
class TableRequest:
    """Composite cache key ``(kernel, discretization)`` for a table slot."""

    kernel: KernelSpec
    discretization: TableDiscretization

    @classmethod
    def from_args(cls, dim, kernel_type, q_order, source_box_level=0):
        """Build a :class:`TableRequest` from scalar slot arguments."""
        return cls(
            kernel=KernelSpec.from_args(dim=dim, kernel_type=kernel_type),
            discretization=TableDiscretization.from_args(
                q_order=q_order, source_box_level=source_box_level
            ),
        )

    @property
    def kernel_spec(self):
        """Alias for :attr:`kernel`."""
        return self.kernel

    @property
    def dim(self):
        """Spatial dimension."""
        return self.kernel.dim

    @property
    def kernel_type(self):
        """Kernel cache identifier."""
        return self.kernel.kernel_type

    @property
    def q_order(self):
        """1D quadrature order per axis."""
        return self.discretization.q_order

    @property
    def source_box_level(self):
        """Tree level of the template source box."""
        return self.discretization.source_box_level


@dataclass(frozen=True)
class TableKernelBundle:
    """Resolved kernel callable, scaling class, and sumpy kernel object."""

    kernel_func: object
    kernel_scale_type: object
    sumpy_kernel: object


#: Record entry with the wave number of a Maxwell vector potential component.
_MAXWELL_WAVE_NUMBER_KEY = "maxwell_wave_number"


@dataclass(frozen=True)
class _WindowedRequest:
    """A request the automatic builder assembles from windowed channels."""

    table: object  # the WindowedTable
    kernel: object  # the sumpy kernel asked for
    options: dict  # the request's options, with the parameter as a number


class UnverifiedBuildRoutingError(RuntimeError):
    """Raised when ``VOLUMENTIAL_DUFFY_NO_FALLBACK`` rejects a cached table."""


# }}}


# {{{ serialization, decompression, and checksums


def _validate_builder(builder):
    if builder not in _VALID_BUILDERS:
        raise ValueError(f"Unknown builder {builder!r}; expected one of {_VALID_BUILDERS}")
    return builder


def _is_duffy_build_method(build_method):
    return build_method is None or build_method == _TABLE_BUILD_METHOD


def _describe_slot(req):
    return f"(dim={req.dim}, kernel={req.kernel_type!r}, q={req.q_order}, level={req.source_box_level})"


def _sqlite_uri(filename, mode):
    return f"file:{quote(str(filename), safe='/\\:')}?mode={mode}"


def _build_table_payload_dict(table):
    is_red = bool(getattr(table, "table_data_is_symmetry_reduced", False))
    arrays = {
        "q_points": np.asarray(table.q_points),
        "mode_normalizers": np.asarray(table.mode_normalizers),
        "kernel_exterior_normalizers": np.asarray(table.kernel_exterior_normalizers),
        "interaction_case_vecs": np.asarray(table.interaction_case_vecs),
        "case_indices": np.asarray(table.case_indices),
        "table_data_is_symmetry_reduced": np.array([1 if is_red else 0], dtype=np.int8),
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
        arrays["builder_revision"] = np.array([int(table.builder_revision)], dtype=np.int64)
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
    reader = _np_format.read_array_header_1_0 if version == (1, 0) else _np_format.read_array_header_2_0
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
            if info.compress_type == zipfile.ZIP_STORED and info.compress_size == info.file_size:
                raw_slice = mv[start:end]
                if (zlib.crc32(raw_slice) & 0xFFFFFFFF) != info.CRC:
                    raise zipfile.BadZipFile(f"Bad CRC-32 for file {info.filename!r}")
                raw = raw_slice
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                try:
                    raw_bytes = zlib.decompress(mv[start:end], -zlib.MAX_WBITS)
                except zlib.error as exc:
                    raise zipfile.BadZipFile(f"Corrupt deflate stream for file {info.filename!r}") from exc
                if len(raw_bytes) != info.file_size or (zlib.crc32(raw_bytes) & 0xFFFFFFFF) != info.CRC:
                    raise zipfile.BadZipFile(f"Bad CRC-32 for file {info.filename!r}")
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
        raise ValueError("orbit blob is neither a valid .npz/.npy nor zlib stream") from exc
    if raw.startswith((_ZIP_LOCAL_HEADER_MAGIC, _ZIP_EOCD_MAGIC)):
        return _deserialize_table_payload(raw, max_workers=1)
    return _np_format.read_array(io.BytesIO(raw), allow_pickle=False)


def decompress_orbit_blobs(blobs, *, max_workers=None):
    """Decompress and unpack SQLite/orbit blobs in parallel via ``ThreadPoolExecutor``.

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
    return blob is not None and bytes(memoryview(blob).cast("B")[: len(_PAYLOAD_MANIFEST_MAGIC)]) == _PAYLOAD_MANIFEST_MAGIC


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
            "dim": int(req.dim), "kernel_type": str(req.kernel_type),
            "q_order": int(req.q_order), "source_box_level": int(req.source_box_level),
        },
        "record": {k: record_fields[k] for k in _CHECKSUMMED_RECORD_FIELDS},
        "kwargs": _to_stable_jsonable(filtered),
    }
    h = hashlib.sha256()
    h.update(_external_payload_checksum(payload).encode("ascii"))
    h.update(b":")
    h.update(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8"))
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
    """Whether a reduced table cast from float64 holds values its dtype cannot represent."""
    return not np.all(np.isfinite(table.get_reduced_table_data()[1]))


def _float64_table_as_dtype(table, table_dtype):
    """The just-built double precision *table* with its values cast to *table_dtype*."""
    out = copy.copy(table)
    out.dtype = np.dtype(table_dtype).type
    out._orbit_info_cache = {}  # holds signs of the table's dtype
    out.q_points = np.asarray(table.q_points, dtype=out._get_geom_dtype())
    out.mode_normalizers = table.mode_normalizers.astype(out.dtype)
    out.kernel_exterior_normalizers = table.kernel_exterior_normalizers.astype(out.dtype)
    with np.errstate(over="ignore"):
        out.set_reduced_table_data(*table.get_reduced_table_data())
    if _table_exceeds_dtype_range(out):
        raise ValueError(f"the table's entries exceed the range of dtype {np.dtype(table_dtype)!s}")
    return out


def _normalize_symmetry_source_direction(direction):
    if direction is None:
        return None
    vec = np.asarray(direction, dtype=np.float64).ravel()
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        raise ValueError("symmetry_source_direction must be a finite non-empty vector")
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
    raise TypeError(f"unsupported scalar cache value type: {type(value).__name__}")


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
            return int(np.frombuffer(raw, dtype=np.int32 if len(raw) == 4 else np.int64)[0])
    raise TypeError(f"cannot coerce SQLite {field_name}={value!r} to int")


def _direct_build_routing(table):
    routing = getattr(table, "build_routing", None)
    return "unknown" if routing is None else str(routing)


def _direct_build_fallback_reason(table):
    return getattr(table, "build_fallback_reason", None)


def _refuse_unverified_build_routing(table, req, build_method=None):
    if not _duffy_fallback_is_disabled() or build_method == EXTERNAL_TABLE_BUILD_METHOD:
        return
    routing = _direct_build_routing(table)
    if routing in DUFFY_BUILD_ROUTINGS and routing != "scalar-fallback":
        return
    reason = _direct_build_fallback_reason(table) if routing == "scalar-fallback" else None
    detail = f"routing={routing!r}" + (f" ({reason})" if reason else "")
    raise UnverifiedBuildRoutingError(
        f"cached table (dim={req.dim}, kernel={req.kernel_type}, q={req.q_order}, "
        f"level={req.source_box_level}) rejected under VOLUMENTIAL_DUFFY_NO_FALLBACK: {detail}"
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
                self._sumpy_knl, fallback_dim=self._dim, parameter_values=self._parameter_values
            )
        return self._fn(*coords)


# }}}


class NearFieldInteractionTableManager:
    """Manages SQLite-cached construction, lookup, and external registration of
    :class:`~volumential.tables.table.NearFieldInteractionTable` objects.

    Tables are keyed by ``(dim, kernel_type, q_order, source_box_level)`` inside
    a single SQLite file and stored in their compact symmetry-reduced ORBIT
    representation.
    """

    _LEGACY_REMOVED_BUILD_CONFIG_KEYS = frozenset({
        "auto_tune", "auto_tune_tol", "auto_tune_max_regular_order", "auto_tune_max_radial_order",
    })

    def __init__(
        self, dataset_filename="nft.sqlite", root_extent=1, dtype=np.float64,
        read_only="auto", **kwargs,
    ):
        self.dtype = dtype
        self.filename = dataset_filename
        self.root_extent = root_extent
        self.table_extra_kwargs = kwargs
        self.supported_kernels = list(_SUPPORTED_KERNELS)
        self.last_compute_timings = None
        self.last_load_timings = None
        self.last_get_table_timings = None
        self.last_register_timings = None

        if read_only == "auto":
            try:
                self._read_only = False
                conn = sqlite3.connect(_sqlite_uri(self.filename, "rwc"), uri=True)
            except sqlite3.OperationalError:
                self._read_only = True
                conn = sqlite3.connect(_sqlite_uri(self.filename, "ro"), uri=True)
        else:
            self._read_only = bool(read_only)
            conn = sqlite3.connect(_sqlite_uri(self.filename, "ro" if self._read_only else "rwc"), uri=True)

        self.datafile = conn
        self.datafile.row_factory = sqlite3.Row
        self._configure_connection(conn)
        self._init_schema()
        self._initialize_root_extent()

    def _configure_connection(self, conn):
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA cache_size = -200000")
            if not self._read_only:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.DatabaseError:
            logger.warning("Failed to apply SQLite tuning pragmas")

    def _create_tables(self):
        slot_cols = "dim INTEGER NOT NULL, kernel_type TEXT NOT NULL, q_order INTEGER NOT NULL, source_box_level INTEGER NOT NULL"
        slot_fk = "FOREIGN KEY (dim, kernel_type, q_order, source_box_level) REFERENCES nearfield_cache (dim, kernel_type, q_order, source_box_level) ON DELETE CASCADE"
        for ddl in (
            f"CREATE TABLE IF NOT EXISTS nearfield_cache ({slot_cols}, n_q_points INTEGER NOT NULL, quad_order INTEGER NOT NULL, n_pairs INTEGER NOT NULL, source_box_extent REAL NOT NULL, source_box_level_stored INTEGER NOT NULL, case_encoding_base INTEGER, case_encoding_shift INTEGER, build_method TEXT, kernel_type_cached TEXT, payload BLOB, PRIMARY KEY (dim, kernel_type, q_order, source_box_level))",
            f"CREATE TABLE IF NOT EXISTS nearfield_cache_kwargs ({slot_cols}, key TEXT NOT NULL, value_type TEXT NOT NULL, value_text TEXT NOT NULL, PRIMARY KEY (dim, kernel_type, q_order, source_box_level, key), {slot_fk})",
            f"CREATE TABLE IF NOT EXISTS nearfield_cache_payload_chunks ({slot_cols}, chunk_index INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY (dim, kernel_type, q_order, source_box_level, chunk_index), {slot_fk})",
            "CREATE TABLE IF NOT EXISTS nearfield_cache_meta (key TEXT PRIMARY KEY, value_type TEXT NOT NULL, value_text TEXT NOT NULL)",
        ):
            self.datafile.execute(ddl)

    def _table_exists(self, name):
        return (
            self.datafile.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
            is not None
        )

    def _inspect_schema(self):
        has_cache = self._table_exists("nearfield_cache")
        has_meta = self._table_exists("nearfield_cache_meta")
        cols = {r["name"] for r in self.datafile.execute("PRAGMA table_info(nearfield_cache)")} if has_cache else set()
        ver = self._get_meta_value("schema_version") if has_meta else None
        return has_cache, has_meta, cols, ver

    def _init_schema(self):
        if self._read_only:
            has_cache, has_meta, cols, ver = self._inspect_schema()
            if not has_cache or not has_meta:
                raise RuntimeError(f"Table cache {self.filename} is missing required schema tables.")
            if "payload" not in cols or ver != TABLE_CACHE_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Table cache {self.filename} has incompatible schema {ver!r} (expected {TABLE_CACHE_SCHEMA_VERSION!r})."
                )
            self.cache_schema_version = ver
            return

        self.datafile.execute("BEGIN IMMEDIATE")
        try:
            has_cache, has_meta, cols, ver = self._inspect_schema()
            if not has_cache and not has_meta:
                self._create_tables()
                self._store_meta_value("schema_version", TABLE_CACHE_SCHEMA_VERSION)
                self.cache_schema_version = TABLE_CACHE_SCHEMA_VERSION
                self.datafile.commit()
                return
            rcnt = self.datafile.execute("SELECT COUNT(*) FROM nearfield_cache").fetchone()[0] if has_cache else 0
            if "payload" in cols and (ver == TABLE_CACHE_SCHEMA_VERSION or (ver is None and rcnt == 0)):
                self._create_tables()
                if ver is None:
                    self._store_meta_value("schema_version", TABLE_CACHE_SCHEMA_VERSION)
                self.cache_schema_version = TABLE_CACHE_SCHEMA_VERSION
                self.datafile.commit()
                return
            self.datafile.rollback()
            raise RuntimeError(
                f"Table cache {self.filename} has incompatible or missing schema version {ver!r} "
                f"(expected {TABLE_CACHE_SCHEMA_VERSION!r}). Existing cache contents were preserved; "
                "remove the legacy file or open a fresh cache path."
            )
        except Exception:
            if self.datafile.in_transaction:
                self.datafile.rollback()
            raise

    def _get_meta_value(self, key):
        row = self.datafile.execute(
            "SELECT value_type, value_text FROM nearfield_cache_meta WHERE key=?", (key,)
        ).fetchone()
        return None if row is None else _deserialize_scalar(row["value_type"], row["value_text"])

    def _store_meta_value(self, key, value):
        vt, vx = _serialize_scalar(value)
        self.datafile.execute(
            "INSERT INTO nearfield_cache_meta (key, value_type, value_text) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_type=excluded.value_type, value_text=excluded.value_text",
            (key, vt, vx),
        )

    def _initialize_root_extent(self):
        stored = self._get_meta_value("root_extent")
        if stored is None:
            if not self._read_only:
                self._store_meta_value("root_extent", float(self.root_extent))
                self.datafile.commit()
            return
        if abs(float(stored) - float(self.root_extent)) >= 1e-15:
            raise RuntimeError(
                f"Table cache {self.filename} was built with root_extent={stored}, "
                f"which differs from requested root_extent={self.root_extent}"
            )

    def close(self):
        """Commit pending transactions and close the SQLite connection."""
        if not self._read_only:
            self.datafile.commit()
        self.datafile.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.close()

    # {{{ SQLite row helpers

    def _slot_key(self, req):
        return (req.dim, req.kernel_type, req.q_order, req.source_box_level)

    def _record_exists(self, req):
        return self._record_build_method(req)[0]

    def _record_build_method(self, req):
        row = self.datafile.execute(
            f"SELECT build_method FROM nearfield_cache WHERE {_SLOT_WHERE}", self._slot_key(req)
        ).fetchone()
        return (False, None) if row is None else (True, row["build_method"])

    def _load_record_with_kwargs(self, req):
        conn = self.datafile
        started = not conn.in_transaction
        if started:
            conn.execute("BEGIN")
        try:
            key = self._slot_key(req)
            record = conn.execute(f"SELECT * FROM nearfield_cache WHERE {_SLOT_WHERE}", key).fetchone()
            rows = conn.execute(
                f"SELECT key, value_type, value_text FROM nearfield_cache_kwargs WHERE {_SLOT_WHERE}", key
            ).fetchall()
            loaded_kwargs = {r["key"]: _deserialize_scalar(r["value_type"], r["value_text"]) for r in rows}
            if record is not None and _is_payload_manifest(record["payload"]):
                record = dict(record)
                record["payload"] = self._read_payload_chunks(key, record["payload"])
        finally:
            if started and conn.in_transaction:
                conn.execute("ROLLBACK")
        return record, loaded_kwargs

    def _payload_chunk_bytes(self):
        return max(1, min(int(PAYLOAD_CHUNK_BYTES), int(self.datafile.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)) // 2))

    def _read_payload_chunks(self, key, manifest_blob):
        try:
            manifest = json.loads(bytes(manifest_blob[len(_PAYLOAD_MANIFEST_MAGIC) :]).decode("utf-8"))
            n_chunks, total = int(manifest["n_chunks"]), int(manifest["total_bytes"])
            if n_chunks < 1 or not self._table_exists("nearfield_cache_payload_chunks"):
                return None
            stored = self.datafile.execute(
                f"SELECT COUNT(*), COALESCE(SUM(LENGTH(data)), 0) FROM nearfield_cache_payload_chunks "
                f"WHERE {_SLOT_WHERE} AND chunk_index >= 0 AND chunk_index < ?",
                (*key, n_chunks),
            ).fetchone()
            if stored[0] != n_chunks or stored[1] != total:
                return None
            payload = bytearray(total)
            offset = 0
            for idx in range(n_chunks):
                row = self.datafile.execute(
                    f"SELECT data FROM nearfield_cache_payload_chunks WHERE {_SLOT_WHERE} AND chunk_index=?",
                    (*key, idx),
                ).fetchone()
                if row is None:
                    return None
                data = memoryview(row["data"]).cast("B")
                if offset + len(data) > total:
                    return None
                payload[offset : offset + len(data)] = data
                offset += len(data)
            if offset != total or (zlib.crc32(payload) & 0xFFFFFFFF) != int(manifest["crc32"]):
                return None
        except (KeyError, TypeError, ValueError, OverflowError, UnicodeDecodeError):
            return None
        return payload

    def _write_cache_entry(self, req, record_values, cache_kwargs):
        conn = self.datafile
        payload = record_values[-1]
        chunk_bytes = self._payload_chunk_bytes()
        chunks = None
        if payload is not None and len(payload) > chunk_bytes:
            view = memoryview(payload).cast("B")
            chunks = [view[s : s + chunk_bytes] for s in range(0, len(view), chunk_bytes)]
            manifest = _PAYLOAD_MANIFEST_MAGIC + json.dumps(
                {
                    "n_chunks": len(chunks), "total_bytes": len(view),
                    "chunk_bytes": chunk_bytes, "crc32": zlib.crc32(view) & 0xFFFFFFFF,
                },
                sort_keys=True,
            ).encode("utf-8")
            record_values = (*record_values[:-1], manifest)

        key = self._slot_key(req)
        had_tx = conn.in_transaction
        conn.execute("SAVEPOINT table_cache_entry")
        try:
            conn.execute(
                """
                INSERT INTO nearfield_cache (
                    dim, kernel_type, q_order, source_box_level,
                    n_q_points, quad_order, n_pairs,
                    source_box_extent, source_box_level_stored,
                    case_encoding_base, case_encoding_shift,
                    build_method, kernel_type_cached, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dim, kernel_type, q_order, source_box_level) DO UPDATE SET
                    n_q_points=excluded.n_q_points, quad_order=excluded.quad_order,
                    n_pairs=excluded.n_pairs, source_box_extent=excluded.source_box_extent,
                    source_box_level_stored=excluded.source_box_level_stored,
                    case_encoding_base=excluded.case_encoding_base,
                    case_encoding_shift=excluded.case_encoding_shift,
                    build_method=excluded.build_method,
                    kernel_type_cached=excluded.kernel_type_cached,
                    payload=excluded.payload
                """,
                record_values,
            )
            conn.execute(f"DELETE FROM nearfield_cache_payload_chunks WHERE {_SLOT_WHERE}", key)
            for idx, data in enumerate(chunks or ()):
                conn.execute(
                    "INSERT INTO nearfield_cache_payload_chunks "
                    "(dim, kernel_type, q_order, source_box_level, chunk_index, data) VALUES (?, ?, ?, ?, ?, ?)",
                    (*key, idx, data),
                )
            conn.execute(f"DELETE FROM nearfield_cache_kwargs WHERE {_SLOT_WHERE}", key)
            rows = []
            for k, v in cache_kwargs.items():
                if v is None:
                    continue
                try:
                    vt, vx = _serialize_scalar(v)
                except TypeError:
                    continue
                rows.append((*key, k, vt, str(vx)))
            if rows:
                conn.executemany(
                    "INSERT INTO nearfield_cache_kwargs "
                    "(dim, kernel_type, q_order, source_box_level, key, value_type, value_text) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
            conn.commit()
        except BaseException:
            if had_tx and conn.in_transaction:
                conn.execute("ROLLBACK TO table_cache_entry")
                conn.execute("RELEASE table_cache_entry")
            else:
                conn.rollback()
            raise

    # }}}

    # {{{ request & kernel resolution

    def _source_box_extent_for_level(self, source_box_level):
        return self.root_extent * (2 ** (-source_box_level))

    @staticmethod
    def _coerce_table_request(table_request):
        if not isinstance(table_request, TableRequest):
            raise TypeError("table_request must be a TableRequest")
        return TableRequest.from_args(
            table_request.dim, table_request.kernel_type,
            table_request.q_order, table_request.source_box_level,
        )

    @classmethod
    def _decode_build_config(cls, cfg_json):
        if not cfg_json:
            return None
        dec = json.loads(cfg_json)
        if not isinstance(dec, dict):
            raise TypeError("stored build_config_json must decode to a dict")
        return DuffyBuildConfig(**{k: v for k, v in dec.items() if k not in cls._LEGACY_REMOVED_BUILD_CONFIG_KEYS})

    @staticmethod
    def _build_config_json(kwargs):
        cfg = kwargs.get("build_config")
        if cfg is None:
            return None
        if not (is_dataclass(cfg) and not isinstance(cfg, type)):
            raise TypeError("build_config must be a dataclass instance")
        return json.dumps(_to_stable_jsonable(cfg), sort_keys=True, separators=(",", ":"))

    def _resolve_table_dtype(self, kwargs):
        req_dtype = kwargs.get("dtype")
        return np.dtype(self.dtype if req_dtype is None else req_dtype).type

    def _kwargs_for_cache_storage(self, kwargs):
        ckw = dict(kwargs)
        ckw.pop("dtype", None)
        kextra = ckw.pop("kernel_extra_kwargs", None)
        if kextra is not None:
            if not isinstance(kextra, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            for k, v in kextra.items():
                ckw[f"kernel_arg:{k}"] = v
        sym_dir = _normalize_symmetry_source_direction(ckw.pop("symmetry_source_direction", None))
        if sym_dir is not None:
            ckw["symmetry_source_direction_json"] = json.dumps(sym_dir)
        cfg_json = self._build_config_json(kwargs)
        if cfg_json is not None:
            ckw["build_config_json"] = cfg_json
            ckw.pop("build_config", None)
        # a Maxwell component carries its wave number itself
        wave_number = maxwell_wave_number(kwargs.get("sumpy_knl"))
        if wave_number is not None:
            ckw[_MAXWELL_WAVE_NUMBER_KEY] = wave_number
        return ckw

    def _kwargs_with_cached_build_config(self, req, kwargs):
        if "build_config" in kwargs:
            return kwargs
        _, loaded_kwargs = self._load_record_with_kwargs(req)
        cfg_json = loaded_kwargs.get("build_config_json")
        if not cfg_json:
            return kwargs
        try:
            cfg = self._decode_build_config(cfg_json)
        except Exception:
            return kwargs
        if cfg is None:
            return kwargs
        return {**kwargs, "build_config": cfg}

    def _rebuild_kwargs(self, req, builder, kwargs):
        if builder == "identity" or (builder == "auto" and self._auto_builds_off_duffy(req, kwargs)):
            return kwargs
        return self._kwargs_with_cached_build_config(req, kwargs)

    def _attach_runtime_table_metadata(self, table, req, request_kwargs):
        meta = {
            "_table_cache_filename": self.filename,
            "_table_cache_root_extent": float(self.root_extent),
            "_table_cache_request_dim": int(req.dim),
            "_table_cache_request_kernel_type": str(req.kernel_type),
            "_table_cache_request_q_order": int(req.q_order),
            "_table_cache_request_source_box_level": int(req.source_box_level),
        }
        cfg = request_kwargs.get("build_config")
        if cfg is None and isinstance(getattr(table, "build_config_json", None), str):
            try:
                cfg = DuffyBuildConfig(**json.loads(table.build_config_json))
            except Exception:
                cfg = None
        if cfg is not None:
            meta["_table_cache_build_config"] = cfg
        for attr, val in meta.items():
            try:
                setattr(table, attr, val)
            except (AttributeError, TypeError):
                pass

    def _extract_kernel_parameter_values(self, sumpy_knl, kwargs):
        if sumpy_knl is None:
            return {}
        kextra = kwargs.get("kernel_extra_kwargs")
        if kextra is not None and not isinstance(kextra, Mapping):
            raise TypeError("kernel_extra_kwargs must be a mapping")
        base = sumpy_knl.get_base_kernel() if hasattr(sumpy_knl, "get_base_kernel") else sumpy_knl
        params = {}
        for attr in ("helmholtz_k_name", "yukawa_lambda_name"):
            pname = getattr(base, attr, None)
            if not isinstance(pname, str) or not pname:
                continue
            val = kextra[pname] if (kextra is not None and pname in kextra) else kwargs.get(pname)
            if val is None:
                raise TypeError(f"missing kernel parameter {pname!r} for {sumpy_knl.__class__.__name__}")
            try:
                complex(val)
            except Exception as exc:
                raise TypeError(
                    f"kernel parameter {pname!r} must be numeric for {sumpy_knl.__class__.__name__}"
                ) from exc
            params[pname] = val
        return params

    @staticmethod
    def _kernel_parameter_values_match(loaded_value, requested_value):
        lc, rc = complex(loaded_value), complex(requested_value)
        if np.isclose(lc, rc, rtol=1e-12, atol=1e-15):
            return True
        eps32 = np.finfo(np.float32).eps
        return bool(np.isclose(np.complex64(lc), np.complex64(rc), rtol=64 * eps32, atol=64 * eps32))

    def _resolve_kernel_bundle(self, req, kwargs, require_sumpy_kernel):
        from volumential.tables.recipes import kernel_arguments_from_options

        ch_kw = {k: kwargs[k] for k in ("b", "c", "approx_at_origin") if k in kwargs}
        if kwargs.get("sumpy_knl") is not None:
            if ch_kw:
                raise TypeError("cannot mix sumpy_knl with Cahn-Hilliard coefficients b/c")
            sknl = kwargs["sumpy_knl"]
        else:
            try:
                sknl = self.get_sumpy_kernel(req.dim, req.kernel_type, **ch_kw)
            except NotImplementedError:
                sknl = None
        scale_type = self.get_kernel_function_type(req.dim, req.kernel_type)
        if require_sumpy_kernel and sknl is None:
            raise RuntimeError(
                f"DuffyRadial table builder requires a sumpy kernel; kernel_type={req.kernel_type!r} is unsupported."
            )
        kfunc = (
            _LazySumpyKernelCallable(sknl, req.dim, {
                **kernel_arguments_from_options(sknl, kwargs),
                **self._extract_kernel_parameter_values(sknl, kwargs),
            })
            if sknl is not None
            else None
        )
        return TableKernelBundle(kernel_func=kfunc, kernel_scale_type=scale_type, sumpy_kernel=sknl)

    def get_kernel_function(self, dim, kernel_type, **kwargs):
        """Return a numerical kernel callable derived from a sumpy kernel."""
        unknown = sorted(set(kwargs) - {"sumpy_knl", "b", "c", "approx_at_origin"})
        if unknown:
            raise TypeError(f"unsupported kwargs for get_kernel_function: {', '.join(unknown)}")
        ch_kw = {k: kwargs[k] for k in ("b", "c", "approx_at_origin") if k in kwargs}
        sknl = kwargs.get("sumpy_knl")
        if sknl is not None and ch_kw:
            raise TypeError("get_kernel_function cannot mix sumpy_knl with b/c")
        if sknl is None:
            sknl = self.get_sumpy_kernel(dim, kernel_type, **ch_kw)
        if sknl is None:
            raise RuntimeError(f"kernel_type={kernel_type!r} has no sumpy kernel")
        return _table_mod.sumpy_kernel_to_lambda(sknl)

    def get_sumpy_kernel(self, dim, kernel_type, **kwargs):
        """Return the symbolic :mod:`sumpy` kernel for *(dim, kernel_type)*."""
        unknown = sorted(set(kwargs) - {"b", "c", "approx_at_origin"})
        if unknown:
            raise TypeError(f"unsupported kwargs for get_sumpy_kernel: {', '.join(unknown)}")
        ch_kw = {k: kwargs[k] for k in ("b", "c", "approx_at_origin") if k in kwargs}
        if ch_kw and not kernel_type.startswith("Cahn-Hilliard"):
            raise TypeError("Cahn-Hilliard coefficients b/c require a Cahn-Hilliard kernel_type")

        if kernel_type == "Constant":
            return ConstantKernel(dim)
        if kernel_type in ("Laplace", "Biharmonic", "Yukawa"):
            from sumpy.kernel import BiharmonicKernel, LaplaceKernel, YukawaKernel

            return {"Laplace": LaplaceKernel, "Biharmonic": BiharmonicKernel, "Yukawa": YukawaKernel}[kernel_type](dim)

        base_name, _, suffix = kernel_type.rpartition("-")
        if base_name in ("Laplace", "Biharmonic") and suffix in ("SrcDx", "SrcDy", "SrcDz"):
            from sumpy.kernel import AxisSourceDerivative

            axis = ("SrcDx", "SrcDy", "SrcDz").index(suffix)
            if axis >= dim:
                raise ValueError(f"{kernel_type} requires dimension at least {axis + 1}")
            return AxisSourceDerivative(axis, self.get_sumpy_kernel(dim, base_name))

        if suffix in ("Dx", "Dy", "Dz") and base_name in (
            "Laplace", "Biharmonic", "Yukawa", "Cahn-Hilliard", "Cahn-Hilliard-Laplacian",
        ):
            from sumpy.kernel import AxisTargetDerivative

            axis = ("Dx", "Dy", "Dz").index(suffix)
            if axis >= dim:
                raise ValueError(f"{kernel_type} requires dimension at least {axis + 1}")
            return AxisTargetDerivative(axis, self.get_sumpy_kernel(dim, base_name, **kwargs))

        if kernel_type in _INTERNAL_KERNELS:
            from sumpy.kernel import AxisTargetDerivative

            axes = ["xyz".index(axis) for axis in suffix[1:]]
            if max(axes) >= dim:
                raise ValueError(f"{kernel_type} requires dimension at least {max(axes) + 1}")
            sknl = self.get_sumpy_kernel(dim, base_name)
            for axis in reversed(axes):
                sknl = AxisTargetDerivative(axis, sknl)
            return sknl

        if kernel_type.startswith("Cahn-Hilliard"):
            coeffs = _extract_cahn_hilliard_coefficients(ch_kw, "get_sumpy_kernel")
            if coeffs is None:
                from sumpy.kernel import FactorizedBiharmonicKernel

                base_knl = FactorizedBiharmonicKernel(dim)
            else:
                if kernel_type == "Cahn-Hilliard-Laplacian":
                    return _CahnHilliardLaplacianKernel(dim, b=coeffs[0], c=coeffs[1])
                base_knl = CahnHilliardKernel(dim, b=coeffs[0], c=coeffs[1])
            if kernel_type == "Cahn-Hilliard":
                return base_knl
            if kernel_type == "Cahn-Hilliard-Laplacian":
                from sumpy.kernel import LaplacianTargetDerivative

                return LaplacianTargetDerivative(base_knl)

        raise NotImplementedError(f"Kernel type {kernel_type!r} not supported.")

    def get_kernel_function_type(self, dim, kernel_type):
        """Return the homogeneous scaling class (``'log'``, ``'inv_power'``, ``'const'``, or ``None``)."""
        if kernel_type == "Laplace":
            if dim == 2:
                return "log"
            if dim >= 3:
                return "inv_power"
            raise NotImplementedError("Kernel scaling not supported")
        if kernel_type == "Constant":
            if 1 <= dim <= 3:
                return "const"
            raise NotImplementedError("Kernel scaling not supported")
        return None

    # }}}

    # {{{ public cache interface

    def _require_identity_kernel(self, req, kwargs):
        sknl = kwargs.get("sumpy_knl")
        if sknl is not None:
            own = self.get_sumpy_kernel(req.dim, req.kernel_type)
            if not (type(sknl) is type(own) and sknl == own):
                raise ValueError(
                    f"builder='identity' builds the table of {own}, the kernel of "
                    f"kernel_type={req.kernel_type!r}; sumpy_knl={sknl} is another kernel"
                )
        kextra = kwargs.get("kernel_extra_kwargs")
        if kextra is not None:
            if not isinstance(kextra, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            given = sorted(str(k) for k, v in kextra.items() if v is not None)
            if given:
                raise ValueError(
                    f"builder='identity' builds tables without kernel arguments; "
                    f"got kernel_extra_kwargs for {', '.join(given)}"
                )

    def _requests_own_kernel(self, req, kwargs):
        """Whether the kernel options of *kwargs* describe the ``kernel_type``'s own kernel."""
        try:
            self._require_identity_kernel(req, kwargs)
        except (TypeError, ValueError):
            return False
        return True

    def _should_use_identity_builder(self, req, builder, kwargs):
        from volumential.tables.identity import (
            AUTOMATIC_IDENTITY_KERNELS,
            INTERNAL_IDENTITY_KERNELS,
            SUPPORTED_IDENTITY_KERNELS,
            max_identity_order,
        )

        builder = _validate_builder(builder)
        has_duffy = kwargs.get("build_config") is not None or kwargs.get("duffy_config") is not None
        id_cfg = kwargs.get("identity_config")
        if builder == "duffy":
            if id_cfg is not None:
                raise TypeError("identity_config cannot be used with builder='duffy'")
            return False

        table_dtype = self._resolve_table_dtype(kwargs)
        dtype_ok = self._builds_in_float64_for(table_dtype)
        if builder == "identity":
            if has_duffy:
                raise ValueError("cannot combine builder='identity' with build_config")
            if (req.dim, req.kernel_type) not in SUPPORTED_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS:
                s = ", ".join(f"({d}, {k!r})" for d, k in SUPPORTED_IDENTITY_KERNELS)
                raise NotImplementedError(
                    f"builder='identity' does not support dim={req.dim!r}, "
                    f"kernel_type={req.kernel_type!r}; supported: {s}"
                )
            if not dtype_ok:
                raise ValueError(
                    f"builder='identity' produces float64 tables, which are not cast to {table_dtype!r}"
                )
            self._require_identity_kernel(req, kwargs)
            return True

        if (req.dim, req.kernel_type) not in AUTOMATIC_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS:
            return False
        # an option given as None is not given
        given = {k for k, v in kwargs.items() if v is not None}
        if (
            not dtype_ok
            or req.q_order > max_identity_order(req.dim, req.kernel_type, id_cfg)
            or bool(given - _IDENTITY_AUTO_REQUEST_KWARGS)
            or not self._requests_own_kernel(req, kwargs)
        ):
            return False
        return self._has_only_benign_table_options()

    @staticmethod
    def _builds_in_float64_for(table_dtype):
        """Whether a float64 build serves a table of *table_dtype*, as it is or cast."""
        return table_dtype in _IDENTITY_CAST_DTYPES or bool(
            np.can_cast(np.float64, table_dtype, casting="safe")
        )

    def _has_only_benign_table_options(self):
        return all(
            k in _IDENTITY_BENIGN_TABLE_KWARGS or (k == "use_symmetry" and bool(v))
            for k, v in self.table_extra_kwargs.items()
        )

    def _recipe_kernel(self, req, kwargs):
        """The kernel of a request that may have a recipe, else *None*.

        A registered ``kernel_type`` names its kernel, which a ``sumpy_knl``
        must equal; for any other name the ``sumpy_knl`` is all there is to
        go by.
        """
        sknl = kwargs.get("sumpy_knl")
        if req.kernel_type not in _REGISTERED_KERNELS:
            return sknl
        if req.kernel_type not in _RECIPE_KERNELS:
            return None
        try:
            own = self.get_sumpy_kernel(req.dim, req.kernel_type)
        except ValueError:  # an axis the dimension does not have
            return None
        return own if sknl is None or (type(sknl) is type(own) and sknl == own) else None

    @staticmethod
    def _find_recipe(kernel, kwargs):
        """*kernel*'s recipe for the source direction and constants *kwargs* give, or *None*."""
        from volumential.tables.recipes import (
            find_recipe,
            kernel_arguments_from_options,
            source_direction_from_options,
        )

        return find_recipe(
            kernel,
            source_direction=source_direction_from_options(kernel, kwargs),
            kernel_arguments=kernel_arguments_from_options(kernel, kwargs),
        )

    def _recipe_for_request(self, req, builder, kwargs):
        """The recipe the automatic builder assembles the request's table by, or *None*.

        Only where the identity builder makes every base table at the
        requested order and the request has no option a recipe does not take.
        """
        if _validate_builder(builder) != "auto":
            return None
        from volumential.tables.recipes import (
            recipe_argument_names,
            source_direction_argument_names,
        )

        kernel = self._recipe_kernel(req, kwargs)
        if kernel is None or getattr(kernel, "dim", None) != req.dim:
            return None
        kextra = kwargs.get("kernel_extra_kwargs")
        if kextra is not None and not isinstance(kextra, Mapping):
            return None
        names = set(recipe_argument_names(kernel))
        own_options = (
            {"symmetry_source_direction", *names} if source_direction_argument_names(kernel) else names
        )
        # an option given as None is not given
        given = {k for k, v in kwargs.items() if v is not None}
        given_kernel_args = {k for k, v in (kextra or {}).items() if v is not None}
        if (
            given - _IDENTITY_AUTO_REQUEST_KWARGS - own_options
            or given_kernel_args - names
            or not self._builds_in_float64_for(self._resolve_table_dtype(kwargs))
            or not self._has_only_benign_table_options()
        ):
            return None
        recipe = self._find_recipe(kernel, kwargs)
        if recipe is None:
            return None
        base_options = {"dtype": np.float64, "identity_config": kwargs.get("identity_config")}
        for base in recipe.base_tables:
            base_req = TableRequest.from_args(req.dim, base, req.q_order, req.source_box_level)
            if not self._should_use_identity_builder(base_req, "auto", base_options):
                return None
        return recipe

    def _windowed_kernel(self, req, kwargs):
        """The kernel of a request that may have a windowed table, else *None*."""
        sknl = kwargs.get("sumpy_knl")
        if req.kernel_type in _REGISTERED_KERNELS:
            if req.kernel_type != "Yukawa":
                return None
            from sumpy.kernel import YukawaKernel

            if sknl is None:
                sknl = self.get_sumpy_kernel(req.dim, "Yukawa") if req.dim in (2, 3) else None
            elif type(sknl) is not YukawaKernel:
                return None
        return sknl if getattr(sknl, "dim", None) == req.dim else None

    def _windowed_request(self, req, builder, kwargs):
        """``(request, reason)`` of a request the automatic builder may assemble from windowed channels.

        *request* is a :class:`_WindowedRequest` if it does.  Otherwise it is
        *None*, and *reason* says which limit a request for a Helmholtz or
        Yukawa table exceeds; it is *None* for any other request.
        """
        if _validate_builder(builder) != "auto":
            return None, None
        kernel = self._windowed_kernel(req, kwargs)
        if kernel is None:
            return None, None
        from volumential.tables.windowed_rke import (
            find_windowed_table,
            kernel_parameter_name,
            scalar_kernel_parameter,
        )

        kextra = kwargs.get("kernel_extra_kwargs")
        if kextra is not None and not isinstance(kextra, Mapping):
            return None, None
        name = kernel_parameter_name(kernel)
        # an option given as None is not given
        given = {k: v for k, v in kwargs.items() if v is not None}
        given_args = {k: v for k, v in (kextra or {}).items() if v is not None}
        values = [] if name is None else [src[name] for src in (given_args, given) if name in src]
        if (
            set(given) - {"dtype", "sumpy_knl", "kernel_extra_kwargs", name}
            or set(given_args) - {name}
            or len({scalar_kernel_parameter(v) for v in values}) > 1
            or not self._has_only_benign_table_options()
        ):
            return None, None
        table = find_windowed_table(kernel, values[0] if values else None)
        if table is None:
            return None, None
        dtype = self._resolve_table_dtype(kwargs)
        if not (
            np.can_cast(table.value_dtype, dtype, casting="safe")
            or (dtype in _IDENTITY_CAST_DTYPES
                and np.can_cast(table.value_dtype, dtype, casting="same_kind"))
        ):
            return None, None
        reason = table.limit_exceeded(
            req.q_order, self._source_box_extent_for_level(req.source_box_level))
        if reason is not None:
            return None, reason
        options = {"dtype": kwargs.get("dtype"), "sumpy_knl": kernel}
        if name is not None:
            options["kernel_extra_kwargs"] = {name: table.parameter}
        return _WindowedRequest(table=table, kernel=kernel, options=options), None

    @staticmethod
    def _recorded_kernel_parameter(loaded_kwargs, name):
        """The value a record holds for its kernel's parameter *name*, or *None*.

        For a Maxwell component, which has no such argument, *name* is *None*.
        """
        if name is not None:
            for key in (f"kernel_arg:{name}", name):
                if loaded_kwargs.get(key) is not None:
                    return loaded_kwargs[key]
        elif loaded_kwargs.get(_MAXWELL_WAVE_NUMBER_KEY) is not None:
            return loaded_kwargs[_MAXWELL_WAVE_NUMBER_KEY]
        # the automatic builder's record, whatever the parameter's name
        from volumential.tables.windowed_rke import WINDOWED_PROVENANCE_METHOD

        if loaded_kwargs.get("provenance_method") == WINDOWED_PROVENANCE_METHOD:
            return loaded_kwargs.get("provenance_parameter")
        return None

    def _slot_holds_windowed_table(self, req, windowed):
        """The build method of *req*'s record if it is for *windowed*'s parameter, else *None*.

        The values are compared exactly.  A record that does not hold the
        value, as older ones of a Maxwell component do not, does not count.
        """
        exists, build_method = self._record_build_method(req)
        if not exists:
            return None
        build_method = build_method or _TABLE_BUILD_METHOD
        from volumential.tables.windowed_rke import (
            kernel_parameter_name,
            scalar_kernel_parameter,
        )

        name = kernel_parameter_name(windowed.kernel)
        rows = self.datafile.execute(
            f"SELECT key, value_type, value_text FROM nearfield_cache_kwargs WHERE {_SLOT_WHERE} "
            "AND key IN (?, ?, ?, 'provenance_method', 'provenance_parameter')",
            (*self._slot_key(req), f"kernel_arg:{name}", str(name), _MAXWELL_WAVE_NUMBER_KEY),
        ).fetchall()
        recorded = self._recorded_kernel_parameter(
            {r["key"]: _deserialize_scalar(r["value_type"], r["value_text"]) for r in rows}, name
        )
        same = scalar_kernel_parameter(recorded) == windowed.table.parameter
        return build_method if same else None

    def _windowed_slot(self, req, windowed, *, replace_duffy):
        """``(slot, superseded)``: the slot a windowed request reads and writes.

        It is the one of its parameter value, unless the slot the request
        names holds a table for the same value that the user registered, or
        one built by Duffy quadrature that is not to be replaced
        (*replace_duffy* is false) while the parameter's own slot is empty.
        *superseded* says that such a Duffy record is there and is replaced.
        """
        slot = TableRequest.from_args(
            req.dim, windowed.table.cache_name, req.q_order, req.source_box_level)
        if slot == req:
            return slot, False
        build_method = self._slot_holds_windowed_table(req, windowed)
        if build_method == EXTERNAL_TABLE_BUILD_METHOD:
            return req, False
        if _is_duffy_build_method(build_method) and build_method and not self._record_exists(slot):
            return (slot, True) if replace_duffy else (req, False)
        return slot, False

    def _slot_and_options(self, req, builder, kwargs, *, replace_duffy=False):
        """``(slot, options, superseded)`` for a request, as :meth:`_windowed_slot` gives them."""
        windowed, _ = self._windowed_request(req, builder, kwargs)
        if windowed is None:
            return req, kwargs, False
        slot, superseded = self._windowed_slot(req, windowed, replace_duffy=replace_duffy)
        return slot, dict(windowed.options), superseded

    def _warn_of_duffy_fallback(self, req, builder, kwargs):
        """Warn that a Helmholtz or Yukawa table goes to Duffy quadrature because of a limit."""
        _, reason = self._windowed_request(req, builder, kwargs)
        if reason is not None:
            warnings.warn(
                f"building the table {_describe_slot(req)} by Duffy quadrature, not from "
                f"windowed channels: {reason}. Pass builder='duffy' to ask for the Duffy "
                "table without this warning.",
                RuntimeWarning, stacklevel=3,
            )

    def _automatic_build_method(self, req, kwargs):
        """``"identity"``, ``"recipe"`` or ``"windowed"`` where ``builder="auto"`` builds by it, else *None*."""
        if self._should_use_identity_builder(req, "auto", kwargs):
            return "identity"
        if self._recipe_for_request(req, "auto", kwargs) is not None:
            return "recipe"
        return None if self._windowed_request(req, "auto", kwargs)[0] is None else "windowed"

    def _auto_builds_off_duffy(self, req, kwargs):
        return self._automatic_build_method(req, kwargs) is not None

    def _keeps_record_from_duffy_build(self, req, kwargs):
        exists, bmethod = self._record_build_method(req)
        if not (exists and bmethod == EXTERNAL_TABLE_BUILD_METHOD):
            return False
        request = {}
        if not self._auto_builds_off_duffy(req, request):
            # a slot whose name alone does not say what its kernel is
            from volumential.tables.recipes import recipe_argument_names

            from volumential.tables.windowed_rke import kernel_parameter_name

            sknl = kwargs.get("sumpy_knl")
            kernel_options = (
                "sumpy_knl", "kernel_extra_kwargs", "symmetry_source_direction",
                *recipe_argument_names(sknl),
                kernel_parameter_name(self._windowed_kernel(req, kwargs)),
            )
            request = {k: kwargs[k] for k in kernel_options if k in kwargs}
            if not self._auto_builds_off_duffy(req, request):
                return False
        saved_timings = self.last_load_timings
        try:
            self._load_saved_table_for_request(req, **request)
        except (KeyError, AssertionError):
            return False
        finally:
            self.last_load_timings = saved_timings
        return True

    def get_table(
        self, dim, kernel_type, q_order, source_box_level=0,
        force_recompute=False, queue=None, builder="auto", **kwargs,
    ):
        """Fetch a cached near-field table or build and cache it on demand.

        Supports ``builder`` in ``("auto", "identity", "duffy")`` and returns
        ``(table, is_recomputed)``.  ``"auto"`` builds the pairs of
        :data:`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS`
        by the identity builder where it builds the request, assembles the
        kernels of :mod:`~volumential.tables.recipes` (source derivatives, the
        Stokeslet, the Kelvin displacement, their stresses and others) from identity-built
        tables, which it caches as well, assembles Helmholtz and Yukawa
        potentials from windowed channels
        (:mod:`~volumential.tables.windowed_rke`), one record for each
        parameter value, and builds everything else by Duffy quadrature.  It
        warns where a Helmholtz or Yukawa potential is outside the windowed
        builder's limits.  A record of the first three kinds holds double
        precision values; a ``float32`` or ``complex64`` request gets them
        cast.
        """
        req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        return self.get_table_from_request(
            req, force_recompute=force_recompute, queue=queue, builder=builder, **kwargs
        )

    def get_table_from_request(
        self, table_request, force_recompute=False, queue=None, builder="auto", **kwargs
    ):
        """Fetch or build the table identified by *table_request*."""
        t0 = time.perf_counter()
        builder = _validate_builder(builder)
        rkw = dict(kwargs)
        req = self._coerce_table_request(table_request)
        is_recomputed = False
        asked = (req, builder, rkw)
        req, rkw, superseded = self._slot_and_options(
            req, builder, rkw, replace_duffy=not self._read_only)

        exists, stored_bm = self._record_build_method(req)
        auto_method = self._automatic_build_method(req, rkw) if builder == "auto" else None
        replace_duffy = (
            auto_method is not None and exists and not force_recompute
            and not self._read_only and _is_duffy_build_method(stored_bm)
        )
        if replace_duffy:
            logger.warning(
                "Replacing the cached table %s, built by Duffy quadrature, by the automatic builder's %s build",
                _describe_slot(asked[0]), auto_method,
            )
        elif superseded:
            logger.warning(
                "Replacing the cached table %s, built by Duffy quadrature, by the automatic builder's %s build "
                "for automatic requests, stored as %r; the Duffy record stays for builder='duffy'",
                _describe_slot(asked[0]), auto_method, req.kernel_type,
            )

        if exists and not force_recompute and not replace_duffy:
            try:
                table = self._load_saved_table_for_request(req, builder=builder, **rkw)
            except KeyError as exc:
                if self._read_only:
                    raise RuntimeError("Cached table data is unavailable in read-only mode.") from exc
                is_recomputed = True
                self._warn_of_duffy_fallback(*asked)
                table = self._compute_and_update_table_for_request(
                    req, queue=queue, builder=builder, **self._rebuild_kwargs(req, builder, rkw)
                )
            else:
                if self._read_only and auto_method is not None and _is_duffy_build_method(table.build_method):
                    warnings.warn(
                        f"The read-only table cache {self.filename} holds a table {_describe_slot(req)} "
                        f"built by Duffy quadrature, which the automatic builder builds by the {auto_method} "
                        "builder; serving the cached Duffy table. Open the cache writable to replace it "
                        "once, or pass builder='duffy' to ask for the Duffy table.",
                        RuntimeWarning, stacklevel=2,
                    )
        else:
            if self._read_only:
                raise RuntimeError(
                    "force_recompute is not supported in read-only mode"
                    if exists
                    else f"Table cache miss in read-only mode for {req}."
                )
            is_recomputed = True
            self._warn_of_duffy_fallback(*asked)
            kw = self._rebuild_kwargs(req, builder, rkw) if exists else rkw
            table = self._compute_and_update_table_for_request(
                req, queue=queue, builder=builder, force_recompute=force_recompute, **kw
            )

        self.last_get_table_timings = {
            "total_s": time.perf_counter() - t0,
            "is_recomputed": bool(is_recomputed),
            "compute": self.last_compute_timings if is_recomputed else None,
            "load": self.last_load_timings if not is_recomputed else None,
        }
        self._attach_runtime_table_metadata(table, req, rkw)
        return table, is_recomputed

    def load_saved_table(self, dim, kernel_type, q_order, source_box_level=0, **kwargs):
        """Load an existing cached table without triggering a rebuild."""
        return self.load_saved_table_from_request(
            TableRequest.from_args(dim, kernel_type, q_order, source_box_level), **kwargs
        )

    def load_saved_table_from_request(self, table_request, **kwargs):
        """Load an existing cached table identified by *table_request*."""
        kwargs = dict(kwargs)
        builder = kwargs.pop("builder", "auto")
        req, options, _ = self._slot_and_options(
            self._coerce_table_request(table_request), builder, kwargs)
        return self._load_saved_table_for_request(req, builder=builder, **options)

    def load_saved_tables_parallel(self, table_requests, *, max_workers=None, builder="auto", **kwargs):
        """Load multiple cached SQLite tables with parallel blob decompression."""
        reqs = [self._coerce_table_request(r) for r in table_requests]
        if not reqs:
            return []
        builder = _validate_builder(builder)
        rkw = dict(kwargs)
        table_dtype = self._resolve_table_dtype(rkw)

        fetched = []
        for asked in reqs:
            req, options, _ = self._slot_and_options(asked, builder, rkw)
            rec, lkw = self._load_record_with_kwargs(req)
            bundle, blob = self._prepare_saved_record(req, rec, lkw, builder, options)
            fetched.append((req, rec, lkw, bundle, blob, options))

        blobs = [f[4] for f in fetched]
        workers = _resolve_decompress_workers(len(blobs), sum(len(memoryview(b).cast("B")) for b in blobs), max_workers)

        def _unpack(blob):
            try:
                return _deserialize_table_payload(blob, max_workers=1 if workers > 1 else max_workers)
            except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as exc:
                raise KeyError("table cache payload is corrupted") from exc

        if workers <= 1:
            payloads = [_unpack(b) for b in blobs]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                payloads = list(ex.map(_unpack, blobs))

        return [
            self._materialize_saved_table(req, rec, lkw, pl, bundle, table_dtype, builder, options)
            for (req, rec, lkw, bundle, _, options), pl in zip(fetched, payloads, strict=True)
        ]

    def compute_and_update_table(
        self, dim, kernel_type, q_order, source_box_level=0,
        cl_ctx=None, queue=None, builder="auto", **kwargs,
    ):
        """Build a near-field table and store it in the SQLite cache."""
        return self.compute_and_update_table_for_request(
            TableRequest.from_args(dim, kernel_type, q_order, source_box_level),
            cl_ctx=cl_ctx, queue=queue, builder=builder, **kwargs,
        )

    def compute_and_update_table_for_request(
        self, table_request, cl_ctx=None, queue=None, builder="auto",
        force_recompute=False, **kwargs,
    ):
        """Build and cache the table identified by *table_request*."""
        req = self._coerce_table_request(table_request)
        self._warn_of_duffy_fallback(req, builder, kwargs)
        req, options, _ = self._slot_and_options(req, builder, dict(kwargs), replace_duffy=True)
        return self._compute_and_update_table_for_request(
            req, cl_ctx=cl_ctx, queue=queue, builder=builder,
            force_recompute=force_recompute, **options,
        )

    # }}}

    # {{{ load, build, and external registration internals

    def _prepare_saved_record(self, req, record, loaded_kwargs, builder, kwargs):
        if record is None:
            raise KeyError("missing table record")
        if req.dim != record["dim"] or req.q_order != record["quad_order"]:
            raise AssertionError("cache record discretization mismatch")
        bm = record["build_method"]
        if bm is not None and bm not in _ACCEPTED_BUILD_METHODS:
            raise KeyError(f"unsupported cached build_method {bm!r}")
        if builder == "identity":
            if loaded_kwargs.get("provenance_method") != "identity":
                raise KeyError("cached table was not built with identity builder")
            self._require_identity_kernel(req, kwargs)
        if builder == "duffy" and bm != _TABLE_BUILD_METHOD:
            raise KeyError("cached table was not built with duffy builder")
        bundle = self._resolve_kernel_bundle(req, kwargs, require_sumpy_kernel=False)
        blob = record["payload"]
        if blob is None and isinstance(record, dict):
            raise KeyError("table cache payload is corrupted")
        if not blob:
            raise KeyError("table cache payload is missing")
        return bundle, blob

    def _refuse_identity_record_of_another_kernel(self, req, kwargs):
        """Refuse an identity-built record to a ``sumpy_knl`` other than its kernel.

        The slot's name says which kernel the record is of, and a caller may use
        that name for a kernel of their own.
        """
        from volumential.tables.identity import (
            INTERNAL_IDENTITY_KERNELS,
            SUPPORTED_IDENTITY_KERNELS,
        )

        sknl = kwargs.get("sumpy_knl")
        if sknl is None or (req.dim, req.kernel_type) not in (
                SUPPORTED_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS):
            return
        if sknl != self.get_sumpy_kernel(req.dim, req.kernel_type):
            raise KeyError("cached table was built by the identity for another kernel")

    def _casts_float64_record(self, req, loaded_kwargs, builder, kwargs):
        """Whether a double precision record is cast to the narrower dtype requested.

        Only for a record of one of the automatic builders and a request
        that builder takes: the record holds the table that request would build.
        """
        if self._resolve_table_dtype(kwargs) not in _IDENTITY_CAST_DTYPES:
            return False
        method = loaded_kwargs.get("provenance_method")
        if method == "identity":
            return self._should_use_identity_builder(req, builder, kwargs)
        if method == "recipe":
            return self._recipe_for_request(req, builder, kwargs) is not None
        from volumential.tables.windowed_rke import WINDOWED_PROVENANCE_METHOD

        return (
            method == WINDOWED_PROVENANCE_METHOD
            and self._windowed_request(req, builder, kwargs)[0] is not None
        )

    def _kwargs_in_recipe_terms(self, req, loaded_kwargs, builder, kwargs):
        """*kwargs* without the kernel arguments a recipe's record was checked for here.

        A source direction is given as ``symmetry_source_direction``, the name
        such a record stores it under however the request that built it spelled
        it.  Material constants are part of the recipe's terms, which are
        compared exactly.  Other records take *kwargs* as is.
        A recipe's record is refused to a request for any kernel but the one
        it was assembled for, whether or not that kernel has a recipe.
        """
        if loaded_kwargs.get("provenance_method") != "recipe":
            return kwargs
        from volumential.tables.recipes import recipe_argument_names

        recipe = self._recipe_for_request(req, builder, kwargs)
        if recipe is None:
            sknl = kwargs.get("sumpy_knl")
            if sknl is None:  # the slot's name is all the request gives
                return kwargs
            recipe = self._find_recipe(sknl, kwargs)
        if (
            recipe is None or recipe.dim != req.dim
            or loaded_kwargs.get("provenance_terms") != recipe.expression
        ):
            raise KeyError("cached table was assembled for another kernel")
        names = recipe_argument_names(kwargs.get("sumpy_knl"))
        if not names:
            return kwargs

        out = {k: v for k, v in kwargs.items() if k not in {"kernel_extra_kwargs", *names}}
        if recipe.source_direction is not None:
            out["symmetry_source_direction"] = recipe.source_direction
        return out

    def _populate_table_from_payload(
        self, req, record, payload, kernel_bundle, table_dtype, allow_cast=False
    ):
        unsafe = None if allow_cast else _unsafe_payload_dtype(payload, table_dtype)
        if unsafe is not None:
            raise KeyError(
                f"cached table {unsafe[0]} dtype {unsafe[1]!s} cannot be safely cast to {table_dtype!s}"
            )
        base = _coerce_sqlite_int(record["case_encoding_base"], "case_encoding_base")
        shift = _coerce_sqlite_int(record["case_encoding_shift"], "case_encoding_shift")
        case_encode = _make_case_encoder(base, shift)
        expected_vecs, _, expected_ci = _cached_list1_gallery(req.dim)
        expected_n_cases = len(expected_vecs)

        try:
            gallery_arr = np.asarray(payload["interaction_case_vecs"])
            if gallery_arr.shape != (expected_n_cases, req.dim):
                raise KeyError(
                    f"cached interaction_case_vecs shape {gallery_arr.shape} "
                    f"does not match expected {(expected_n_cases, req.dim)}"
                )
            ci_arr = np.asarray(payload["case_indices"])
            if ci_arr.shape != expected_ci.shape:
                raise ValueError("cached case_indices shape mismatch")
            extra = dict(self.table_extra_kwargs)
            extra.pop("precomputed_q_points", None)
            extra["progress_bar"] = False
            table = NearFieldInteractionTable(
                quad_order=req.q_order, dim=req.dim, dtype=table_dtype,
                build_method=_TABLE_BUILD_METHOD,
                kernel_func=kernel_bundle.kernel_func,
                kernel_type=kernel_bundle.kernel_scale_type,
                sumpy_kernel=kernel_bundle.sumpy_kernel,
                derive_kernel_func=False,
                source_box_extent=self._source_box_extent_for_level(req.source_box_level),
                precomputed_q_points=payload["q_points"],
                _precomputed_gallery=(gallery_arr.tolist(), case_encode, ci_arr.astype(int, copy=True)),
                **extra,
            )
            assert abs(table.source_box_extent - record["source_box_extent"]) < 1e-15
            assert req.source_box_level == record["source_box_level_stored"]

            with np.errstate(over="ignore" if allow_cast else "warn"):
                if "data" in payload:
                    table.data[:] = payload["data"]
                elif "reduced_entry_ids" in payload and "reduced_data" in payload:
                    table.set_reduced_table_data(payload["reduced_entry_ids"], payload["reduced_data"])
                else:
                    raise KeyError("payload is missing table data arrays")
            if allow_cast and _table_exceeds_dtype_range(table):
                raise KeyError(f"cached table entries exceed the range of {np.dtype(table_dtype)!s}")

            table.mode_normalizers[:] = payload["mode_normalizers"]
            table.kernel_exterior_normalizers[:] = payload["kernel_exterior_normalizers"]
            table.symmetry_source_direction = (
                np.asarray(payload["symmetry_source_direction"], dtype=np.float64)
                if "symmetry_source_direction" in payload
                else None
            )
            if "table_data_is_symmetry_reduced" in payload:
                table.table_data_is_symmetry_reduced = bool(payload["table_data_is_symmetry_reduced"][0])
            for attr in ("build_routing", "build_fallback_reason"):
                if attr in payload:
                    setattr(table, attr, str(payload[attr][0]))
            if "builder_revision" in payload:
                table.builder_revision = int(payload["builder_revision"].item())
        except KeyError:
            raise
        except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as exc:
            raise KeyError("table cache payload is corrupted") from exc

        bm = record["build_method"]
        table.source_box_level = req.source_box_level
        table.case_encoding_base = base
        table.case_encoding_shift = shift
        table.build_method = bm if bm in _ACCEPTED_BUILD_METHODS else _TABLE_BUILD_METHOD
        table.kernel_type_cached = record["kernel_type_cached"]
        return table

    def _validate_loaded_table_metadata(self, req, record, loaded_kwargs, payload, kernel_bundle, table, kwargs):
        bm = record["build_method"]
        sknl = kernel_bundle.sumpy_kernel
        if loaded_kwargs.get("provenance_method") == "identity":
            self._refuse_identity_record_of_another_kernel(req, kwargs)
        if bm != EXTERNAL_TABLE_BUILD_METHOD:
            _require_integrable_duffy_kernel(sknl)
            if _uses_screened_derivative_table(sknl) and loaded_kwargs.get("screened_derivative_version") != 1:
                raise KeyError("cached 2D screened derivative predates corrected build")
            if _uses_tensor_component_symmetry(sknl) and loaded_kwargs.get("tensor_symmetry_version") != 1:
                raise KeyError("cached tensor-component table predates corrected symmetry rules; rebuild required")

        if (
            "reduced_entry_ids" in payload
            and _uses_tensor_component_symmetry(sknl)
            and not table.has_entry_data_for_full_indices(table._get_invariant_entry_ids())
        ):
            raise KeyError("cached compact tensor-component table is missing required orbit representatives; rebuild required")

        stored_ck = loaded_kwargs.get("external_payload_checksum")
        if stored_ck is None and bm == EXTERNAL_TABLE_BUILD_METHOD:
            raise KeyError("externally registered table is missing its payload checksum")
        if stored_ck is not None:
            computed = _external_registration_checksum(
                payload, req, loaded_kwargs, {n: record[n] for n in _CHECKSUMMED_RECORD_FIELDS}
            )
            if computed != stored_ck:
                raise KeyError("externally registered table payload failed checksum")

        req_sym = _normalize_symmetry_source_direction(kwargs.get("symmetry_source_direction"))
        loaded_sym_json = loaded_kwargs.get("symmetry_source_direction_json")
        loaded_sym = None
        if loaded_sym_json is not None:
            try:
                loaded_sym = _normalize_symmetry_source_direction(json.loads(loaded_sym_json))
            except Exception as exc:
                raise KeyError("malformed symmetry_source_direction metadata") from exc
        if req_sym != loaded_sym:
            raise KeyError("cached symmetry_source_direction mismatch")

        req_cfg_json = self._build_config_json(kwargs)
        if req_cfg_json is not None and loaded_kwargs.get("build_config_json") != req_cfg_json:
            try:
                cfg = self._decode_build_config(loaded_kwargs.get("build_config_json"))
                norm = self._build_config_json({"build_config": cfg}) if cfg is not None else None
            except Exception:
                norm = None
            if norm != req_cfg_json:
                raise KeyError("cached build_config mismatch")

        from volumential.tables.windowed_rke import scalar_kernel_parameter

        kernel_parameters = self._extract_kernel_parameter_values(sknl, kwargs)
        for pname, pval in kernel_parameters.items():
            # exactly: another parameter value is another table
            lval = scalar_kernel_parameter(self._recorded_kernel_parameter(loaded_kwargs, pname))
            if lval is None or lval != scalar_kernel_parameter(pval):
                raise KeyError(f"cached kernel parameter {pname!r} mismatch")
        self._require_windowed_parameter(req, loaded_kwargs, kwargs)
        wave_number = scalar_kernel_parameter(maxwell_wave_number(kwargs.get("sumpy_knl")))
        recorded = scalar_kernel_parameter(loaded_kwargs.get(_MAXWELL_WAVE_NUMBER_KEY))
        if wave_number is not None and recorded is not None and recorded != wave_number:
            raise KeyError("cached table was built for another wave number")

        req_kextra = kwargs.get("kernel_extra_kwargs")
        if req_kextra is not None:
            if not isinstance(req_kextra, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            for kname, kval in req_kextra.items():
                if kval is None or kname in kernel_parameters:
                    continue
                lval = loaded_kwargs.get(f"kernel_arg:{kname}", loaded_kwargs.get(kname))
                if lval is None or (
                    not self._kernel_parameter_values_match(lval, kval)
                    if (isinstance(kval, numbers.Number) and not isinstance(kval, bool))
                    else lval != kval
                ):
                    raise KeyError(f"cached kernel argument {kname!r} mismatch")

        base_knl = sknl.get_base_kernel() if sknl is not None and hasattr(sknl, "get_base_kernel") else sknl
        if isinstance(base_knl, CahnHilliardKernel):
            for ch_key in ("b", "c", "approx_at_origin"):
                rp = kwargs.get(ch_key) is not None
                lp_ = loaded_kwargs.get(ch_key) is not None
                if rp != lp_ or (rp and not self._kernel_parameter_values_match(loaded_kwargs[ch_key], kwargs[ch_key])):
                    raise KeyError(f"cached Cahn-Hilliard coefficient {ch_key!r} mismatch")

    def _require_windowed_parameter(self, req, loaded_kwargs, kwargs):
        """Refuse the record of a parameter value's slot to a kernel that carries another value."""
        windowed, _ = self._windowed_request(req, "auto", kwargs)
        if windowed is None or req.kernel_type != windowed.table.cache_name:
            return
        from volumential.tables.windowed_rke import (
            kernel_parameter_name,
            scalar_kernel_parameter,
        )

        recorded = self._recorded_kernel_parameter(
            loaded_kwargs, kernel_parameter_name(windowed.kernel))
        if scalar_kernel_parameter(recorded) != windowed.table.parameter:
            raise KeyError("cached table was built for another parameter value")

    def _materialize_saved_table(
        self, req, record, loaded_kwargs, payload, kernel_bundle, table_dtype, builder, kwargs
    ):
        table = self._populate_table_from_payload(
            req, record, payload, kernel_bundle, table_dtype,
            allow_cast=self._casts_float64_record(req, loaded_kwargs, builder, kwargs),
        )
        kwargs = self._kwargs_in_recipe_terms(req, loaded_kwargs, builder, kwargs)
        self._validate_loaded_table_metadata(req, record, loaded_kwargs, payload, kernel_bundle, table, kwargs)
        for k, v in loaded_kwargs.items():
            if k not in _PAYLOAD_OWNED_ATTRIBUTES and not k.startswith("kernel_arg:"):
                setattr(table, k, v)
        _refuse_unverified_build_routing(table, req, record["build_method"])
        table.is_built = True
        return table

    def _load_saved_table_for_request(self, req, builder="auto", **kwargs):
        t0 = time.perf_counter()
        builder = _validate_builder(builder)
        record, loaded_kwargs = self._load_record_with_kwargs(req)
        t_fetch = time.perf_counter()
        bundle, blob = self._prepare_saved_record(req, record, loaded_kwargs, builder, kwargs)
        table_dtype = self._resolve_table_dtype(kwargs)
        t_d0 = time.perf_counter()
        try:
            payload = _deserialize_table_payload(blob)
        except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as exc:
            raise KeyError("table cache payload is corrupted") from exc
        t_d1 = time.perf_counter()
        table = self._materialize_saved_table(req, record, loaded_kwargs, payload, bundle, table_dtype, builder, kwargs)
        self.last_load_timings = {
            "record_fetch_s": t_fetch - t0,
            "payload_deserialize_s": t_d1 - t_d0,
            "total_s": time.perf_counter() - t0,
            "used_payload": True,
            "payload_bytes": len(blob),
        }
        return table

    @staticmethod
    def _case_encoding_params(table):
        arr = np.asarray(table.interaction_case_vecs)
        cmin, cmax = int(arr.min()), int(arr.max())
        return cmax - cmin + 1, -cmin

    def _recipe_base_table(self, base_req, identity_config, force_recompute):
        """The identity-built float64 table of a recipe's base, from the cache if it holds one.

        A table the user registered in the base's slot is neither used nor
        replaced.  The table served is checked as well as the record, since
        another writer of the cache may register one in between.
        """
        exists, build_method = self._record_build_method(base_req)
        registered = False
        if exists and not _is_duffy_build_method(build_method):
            # the record's table is dropped before the next one is loaded
            loaded_kwargs = self._load_record_with_kwargs(base_req)[1]
            registered = loaded_kwargs.get("provenance_method") != "identity"
        if not registered:
            table, _ = self.get_table_from_request(
                base_req, force_recompute=force_recompute, builder="auto",
                dtype=np.float64, identity_config=identity_config,
            )
            if getattr(table, "provenance_method", None) == "identity":
                return table
        from volumential.tables.identity import build_identity_table

        return build_identity_table(
            base_req.dim, base_req.kernel_type, base_req.q_order,
            source_box_level=base_req.source_box_level,
            root_extent=float(self.root_extent), config=identity_config,
        )[0]

    def _assemble_and_store_recipe_table(self, req, recipe, force_recompute, kwargs):
        from volumential.tables.recipes import (
            assemble_recipe_table,
            kernel_arguments_from_options,
        )

        table_dtype = self._resolve_table_dtype(kwargs)
        kernel = self._recipe_kernel(req, kwargs)
        t0 = time.perf_counter()
        base_tables_s = 0.0

        def take_base(base):
            nonlocal base_tables_s
            t_a = time.perf_counter()
            base_table = self._recipe_base_table(
                TableRequest.from_args(req.dim, base, req.q_order, req.source_box_level),
                kwargs.get("identity_config"), force_recompute,
            )
            base_tables_s += time.perf_counter() - t_a
            return base_table

        # one base at a time: at high order each is several GB
        table, provenance = assemble_recipe_table(
            recipe, kernel, req.q_order, take_base,
            source_box_level=req.source_box_level, root_extent=float(self.root_extent),
            kernel_scale_type=self.get_kernel_function_type(req.dim, req.kernel_type),
        )
        t_b = time.perf_counter()
        table.case_encoding_base, table.case_encoding_shift = self._case_encoding_params(table)
        table.kernel_func = self._resolve_kernel_bundle(
            req, {**kwargs, "sumpy_knl": kernel}, require_sumpy_kernel=True).kernel_func
        self.register_external_table(
            req.dim, req.kernel_type, req.q_order, table,
            source_box_level=req.source_box_level, provenance=provenance,
            sumpy_knl=kernel, symmetry_source_direction=recipe.source_direction,
            kernel_extra_kwargs=kernel_arguments_from_options(kernel, kwargs) or None,
            # the record keeps double precision whatever dtype is asked for
            dtype=np.result_type(np.float64, table_dtype).type,
        )
        t_r = time.perf_counter()
        if np.dtype(table.dtype) != np.dtype(table_dtype):
            table = _float64_table_as_dtype(table, table_dtype)
        self.last_compute_timings = {
            "table_build_s": t_b - t0, "base_tables_s": base_tables_s,
            "payload_serialize_s": 0.0, "db_write_commit_s": t_r - t_b,
            "total_s": t_r - t0,
            "payload_bytes": int((self.last_register_timings or {}).get("payload_bytes", 0)),
            "builder": "recipe",
        }
        return table

    def _build_and_store_windowed_table(self, req, windowed, force_recompute):
        from volumential.tables.windowed_rke import build_windowed_table

        options = windowed.options
        table_dtype = self._resolve_table_dtype(options)
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as scratch:
            in_memory = str(self.filename) in ("", ":memory:")
            table, provenance = build_windowed_table(
                os.path.join(scratch, "channels") if in_memory else self.filename,
                windowed.table, req.q_order, kernel=windowed.kernel,
                source_box_level=req.source_box_level, root_extent=float(self.root_extent),
                force_channel_recompute=force_recompute,
            )
        t_b = time.perf_counter()
        table.case_encoding_base, table.case_encoding_shift = self._case_encoding_params(table)
        table.kernel_func = self._resolve_kernel_bundle(
            req, options, require_sumpy_kernel=True).kernel_func
        self.register_external_table(
            req.dim, req.kernel_type, req.q_order, table,
            source_box_level=req.source_box_level, provenance=provenance,
            # the record keeps double precision whatever dtype is asked for
            **{**options, "dtype": np.result_type(table.dtype, table_dtype).type},
        )
        t_r = time.perf_counter()
        if np.dtype(table.dtype) != np.dtype(table_dtype):
            table = _float64_table_as_dtype(table, table_dtype)
        self.last_compute_timings = {
            "table_build_s": t_b - t0, "payload_serialize_s": 0.0,
            "db_write_commit_s": t_r - t_b, "total_s": t_r - t0,
            "payload_bytes": int((self.last_register_timings or {}).get("payload_bytes", 0)),
            "builder": "windowed",
        }
        return table

    def _compute_and_update_table_for_request(
        self, req, cl_ctx=None, queue=None, builder="auto", force_recompute=False, **kwargs
    ):
        recipe = self._recipe_for_request(req, builder, kwargs)
        if recipe is not None:
            return self._assemble_and_store_recipe_table(req, recipe, force_recompute, kwargs)

        windowed, _ = self._windowed_request(req, builder, kwargs)
        if windowed is not None:
            return self._build_and_store_windowed_table(req, windowed, force_recompute)

        if self._should_use_identity_builder(req, builder, kwargs):
            from volumential.tables.identity import build_identity_table

            table_dtype = self._resolve_table_dtype(kwargs)
            t0 = time.perf_counter()
            table, cert = build_identity_table(
                req.dim, req.kernel_type, req.q_order,
                source_box_level=req.source_box_level,
                root_extent=float(self.root_extent),
                config=kwargs.get("identity_config"),
            )
            t_b = time.perf_counter()
            table.case_encoding_base, table.case_encoding_shift = self._case_encoding_params(table)
            t_r0 = time.perf_counter()
            self.register_external_table(
                req.dim, req.kernel_type, req.q_order, table,
                source_box_level=req.source_box_level, provenance=cert.as_provenance(),
                # the record keeps the build's double precision whatever dtype is asked for
                dtype=np.result_type(np.float64, table_dtype).type,
            )
            t_r1 = time.perf_counter()
            if np.dtype(table.dtype) != np.dtype(table_dtype):
                table = _float64_table_as_dtype(table, table_dtype)
            self.last_compute_timings = {
                "table_build_s": t_b - t0, "payload_serialize_s": 0.0,
                "db_write_commit_s": t_r1 - t_r0, "total_s": t_r1 - t0,
                "payload_bytes": int((self.last_register_timings or {}).get("payload_bytes", 0)),
                "builder": "identity",
            }
            return table

        bundle = self._resolve_kernel_bundle(req, kwargs, require_sumpy_kernel=True)
        table_dtype = self._resolve_table_dtype(kwargs)
        init_kw = dict(self.table_extra_kwargs)
        build_kw = dict(kwargs)
        build_kw.pop("dtype", None)
        sym_dir = build_kw.pop("symmetry_source_direction", None)
        if sym_dir is not None:
            init_kw["symmetry_source_direction"] = sym_dir

        extent = self._source_box_extent_for_level(req.source_box_level)
        table = NearFieldInteractionTable(
            dim=req.dim, quad_order=req.q_order, dtype=table_dtype,
            kernel_func=bundle.kernel_func, kernel_type=bundle.kernel_scale_type,
            sumpy_kernel=bundle.sumpy_kernel, derive_kernel_func=False,
            build_method=_TABLE_BUILD_METHOD, source_box_extent=extent, **init_kw,
        )
        t_b0 = time.perf_counter()
        table.build_table(cl_ctx=cl_ctx, queue=queue, **build_kw)
        t_b1 = time.perf_counter()
        assert table.is_built

        ckw = self._kwargs_for_cache_storage(kwargs)
        if _uses_screened_derivative_table(bundle.sumpy_kernel):
            ckw["screened_derivative_version"] = 1
        if _uses_tensor_component_symmetry(bundle.sumpy_kernel):
            ckw["tensor_symmetry_version"] = 1

        if self._keeps_record_from_duffy_build(req, kwargs):
            logger.info(
                "Built the table %s by Duffy quadrature without storing it: keeping automatic builder's record",
                _describe_slot(req),
            )
            payload_bytes = 0
            t_s0 = t_s1 = t_w0 = t_w1 = time.perf_counter()
        else:
            t_s0 = time.perf_counter()
            blob = _serialize_table_payload(table)
            t_s1 = time.perf_counter()
            payload_bytes = len(blob)
            base, shift = self._case_encoding_params(table)
            rec_vals = (
                req.dim, req.kernel_type, req.q_order, req.source_box_level,
                int(table.n_q_points), int(table.quad_order), int(table.n_pairs),
                float(extent), req.source_box_level, base, shift,
                _TABLE_BUILD_METHOD, bundle.kernel_scale_type, blob,
            )
            t_w0 = time.perf_counter()
            self._write_cache_entry(req, rec_vals, ckw)
            t_w1 = time.perf_counter()

        self.last_compute_timings = {
            "table_build_s": t_b1 - t_b0, "payload_serialize_s": t_s1 - t_s0,
            "db_write_commit_s": t_w1 - t_w0, "total_s": t_w1 - t_b0,
            "payload_bytes": payload_bytes, "builder": "duffy",
        }
        table.source_box_level = req.source_box_level
        table.kernel_type_cached = bundle.kernel_scale_type
        return table

    def register_external_table(
        self, dim, kernel_type, q_order, table, source_box_level=0, provenance=None, **kwargs
    ):
        """Register an externally assembled table (e.g. windowed RKE or identity) in the cache."""
        if self._read_only:
            raise RuntimeError("register_external_table is not supported in read-only mode")
        req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        if not isinstance(table, NearFieldInteractionTable):
            raise TypeError("register_external_table requires a NearFieldInteractionTable")
        if not bool(getattr(table, "is_built", False)):
            raise ValueError("cannot register a table that is not built")
        if int(table.dim) != req.dim or int(table.quad_order) != req.q_order:
            raise ValueError("table discretization does not match request")

        exp_ext = self._source_box_extent_for_level(req.source_box_level)
        if not abs(float(table.source_box_extent) - exp_ext) < 1e-13 * max(1.0, exp_ext):
            raise ValueError(
                f"table source_box_extent {float(table.source_box_extent):g} does not match expected {exp_ext:g}"
            )
        exp_nq = req.q_order**req.dim
        if int(table.n_q_points) != exp_nq or int(table.n_pairs) != exp_nq**2:
            raise ValueError("table mode/pair counts do not match request")
        garr = np.asarray(table.interaction_case_vecs)
        if garr.shape != (int(table.n_cases), req.dim):
            raise ValueError(
                f"table interaction_case_vecs shape {garr.shape} does not match expected {(int(table.n_cases), req.dim)}"
            )

        bundle = self._resolve_kernel_bundle(req, kwargs, require_sumpy_kernel=False)
        self._extract_kernel_parameter_values(bundle.sumpy_kernel, kwargs)
        table_dtype = self._resolve_table_dtype(kwargs)

        t0 = time.perf_counter()
        payload = _build_table_payload_dict(table)
        unsafe = _unsafe_payload_dtype(payload, table_dtype)
        if unsafe is not None:
            raise ValueError(
                f"table {unsafe[0]} dtype {unsafe[1]!s} cannot be safely represented by manager dtype {table_dtype!r}"
            )
        if np.asarray(_payload_checksum_arrays(payload)[1]).size == 0:
            raise ValueError("cannot register a table with no entry data")
        for name in sorted(payload):
            arr = np.asarray(payload[name])
            if arr.dtype.kind in "fc" and not np.all(np.isfinite(arr)):
                raise ValueError(f"cannot register a table with non-finite values in '{name}'")
        blob = _serialize_table_payload(table, _payload=payload)

        base, shift = self._case_encoding_params(table)
        rec_fields = {
            "n_q_points": int(table.n_q_points), "quad_order": int(table.quad_order),
            "n_pairs": int(table.n_pairs), "source_box_extent": float(exp_ext),
            "case_encoding_base": base, "case_encoding_shift": shift,
            "build_method": EXTERNAL_TABLE_BUILD_METHOD,
            "kernel_type_cached": bundle.kernel_scale_type,
        }
        ckw = self._kwargs_for_cache_storage(kwargs)
        ckw.setdefault("table_provenance", "external_assembly")
        if provenance is not None:
            if not isinstance(provenance, dict):
                raise TypeError("provenance must be a dict of scalars")
            for k, v in provenance.items():
                if v is not None:
                    _serialize_scalar(v)
                    ckw[f"provenance_{k}"] = v
        ckw["external_payload_checksum"] = _external_registration_checksum(payload, req, ckw, rec_fields)

        rec_vals = (
            req.dim, req.kernel_type, req.q_order, req.source_box_level,
            rec_fields["n_q_points"], rec_fields["quad_order"], rec_fields["n_pairs"],
            rec_fields["source_box_extent"], req.source_box_level, base, shift,
            EXTERNAL_TABLE_BUILD_METHOD, bundle.kernel_scale_type, blob,
        )
        self._write_cache_entry(req, rec_vals, ckw)
        self.last_register_timings = {"total_s": time.perf_counter() - t0, "payload_bytes": len(blob)}
        return req

    def get_covariant_derivative_table_set(
        self,
        dim,
        base_kernel_type,
        q_order,
        *,
        order=1,
        symmetric=True,
        source_box_level=0,
        component_kernel_types=None,
        component_kernel_factory=None,
        force_recompute=False,
        queue=None,
        builder="auto",
        **kwargs,
    ):
        """Fetch or build only the canonical :math:`B_d` component tables in SQLite.

        For first-order gradients (``order=1``), caches only the ``Dx`` slot
        (e.g. ``"Laplace-Dx"`` instead of ``Dx/Dy/Dz``), cutting cache storage
        and Duffy build work by ``dim``-fold. For second-order symmetric
        derivatives or tensors (``order=2``), caches only the two canonical
        slots ``(0, 0)`` and ``(0, 1)``.

        :returns: ``(table_set, any_recomputed)`` where ``table_set`` is a
            :class:`~volumential.tables.table.CovariantDerivativeTableSet`.
        """
        from volumential.tables.orbits import CovariantDerivativeOrbitSpec
        from volumential.tables.table import CovariantDerivativeTableSet

        d = int(dim)
        ord_i = int(order)
        spec = CovariantDerivativeOrbitSpec(dim=d, order=ord_i, symmetric=bool(symmetric))
        axis_names = ("x", "y", "z")

        def _default_ktype(comp):
            if ord_i == 0:
                return str(base_kernel_type)
            if ord_i == 1:
                return f"{base_kernel_type}-D{axis_names[comp[0]]}"
            suffix = "".join(axis_names[a] for a in comp)
            return f"{base_kernel_type}-D{suffix}"

        t0 = time.perf_counter()
        canonical_tables = {}
        component_kernels = {}
        per_comp_s = {}
        per_comp_reps = {}
        any_recomputed = False

        for comp in spec.canonical_components:
            ktype = (
                component_kernel_types[comp]
                if component_kernel_types is not None and comp in component_kernel_types
                else _default_ktype(comp)
            )
            call_kw = dict(kwargs)
            if component_kernel_factory is not None:
                call_kw["sumpy_knl"] = component_kernel_factory(comp)
            tc0 = time.perf_counter()
            tbl, recomp = self.get_table(
                d,
                ktype,
                int(q_order),
                source_box_level=int(source_box_level),
                force_recompute=force_recompute,
                queue=queue,
                builder=builder,
                **call_kw,
            )
            per_comp_s[comp] = time.perf_counter() - tc0
            per_comp_reps[comp] = len(tbl.get_reduced_entry_ids())
            canonical_tables[comp] = tbl
            component_kernels[comp] = tbl.integral_knl
            any_recomputed = any_recomputed or bool(recomp)

        for comp in spec.full_components:
            if comp not in component_kernels:
                if component_kernel_factory is not None:
                    component_kernels[comp] = component_kernel_factory(comp)
                else:
                    ktype = (
                        component_kernel_types[comp]
                        if component_kernel_types is not None and comp in component_kernel_types
                        else _default_ktype(comp)
                    )
                    try:
                        component_kernels[comp] = self.get_sumpy_kernel(d, ktype)
                    except NotImplementedError:
                        component_kernels[comp] = None

        table_set = CovariantDerivativeTableSet(
            spec=spec,
            canonical_tables=canonical_tables,
            component_kernels=component_kernels,
            build_timings={
                "total_s": time.perf_counter() - t0,
                "per_canonical_component_s": per_comp_s,
                "per_canonical_component_reps": per_comp_reps,
                "n_canonical_components": len(spec.canonical_components),
                "n_total_components": len(spec.components),
                "n_full_components": len(spec.full_components),
                "compression_factor": spec.compression_factor(),
                "full_matrix_compression_factor": spec.compression_factor(full_matrix=True),
            },
        )
        return table_set, any_recomputed

    def reconstruct_covariant_table_from_cache(
        self,
        dim,
        base_kernel_type,
        component,
        q_order,
        *,
        symmetric=True,
        source_box_level=0,
        component_kernel_types=None,
        component_kernel_factory=None,
        symmetry_reduced=True,
        force_recompute=False,
        queue=None,
        builder="auto",
        **kwargs,
    ):
        """Reconstruct a component table from its canonical cached :math:`B_d` partner.

        Loads or builds ONLY the canonical component slot (e.g. ``Laplace-Dx``
        when requesting ``component=(1,)`` or ``(2,)``) and reconstructs the
        requested component table via covariant :math:`B_d` symmetry without
        running Duffy quadrature for the non-canonical component.

        :returns: ``(table, canonical_recomputed)``.
        """
        comp = tuple(int(a) for a in component)
        table_set, recomp = self.get_covariant_derivative_table_set(
            dim,
            base_kernel_type,
            q_order,
            order=len(comp),
            symmetric=symmetric,
            source_box_level=source_box_level,
            component_kernel_types=component_kernel_types,
            component_kernel_factory=component_kernel_factory,
            force_recompute=force_recompute,
            queue=queue,
            builder=builder,
            **kwargs,
        )
        tbl = table_set.reconstruct_component_table(
            comp, symmetry_reduced=symmetry_reduced
        )
        return tbl, recomp

    # }}}
