# SPDX-License-Identifier: MIT
"""SQLite-backed caching and registration for near-field interaction tables."""

import hashlib
import io
import json
import logging
import numbers
import os
import sqlite3
import struct
import time
import warnings
import zipfile
import zlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, is_dataclass
from urllib.parse import quote

import numpy as np
from numpy.lib import format as _np_format

from volumential.tables import table as _table_mod
from volumential.kernels.free_space import (
    CahnHilliardKernel,
    ConstantKernel,
    _CahnHilliardLaplacianKernel,
    _compute_cahn_hilliard_lambdas,
    _extract_cahn_hilliard_coefficients,
    _uses_screened_derivative_table,
    _uses_tensor_component_symmetry,
)
from volumential.tables.table import (
    DUFFY_BUILD_ROUTINGS,
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
    NearFieldInteractionTable,
    _duffy_fallback_is_disabled,
    _real_points,
    _require_integrable_duffy_kernel,
)

logger = logging.getLogger("NearFieldInteractionTableManager")

_TABLE_BUILD_METHOD = "DuffyRadial"
_ACCEPTED_BUILD_METHODS = (_TABLE_BUILD_METHOD, EXTERNAL_TABLE_BUILD_METHOD)
_VALID_BUILDERS = ("auto", "identity", "duffy")
_IDENTITY_BENIGN_TABLE_KWARGS = frozenset({"progress_bar", "queue", "cl_ctx", "verbose"})
TABLE_CACHE_SCHEMA_VERSION = "5.0"

#: Largest serialized table payload, in bytes, the cache stores as one SQLite
#: value.  A larger payload is stored in chunks of at most this many bytes
#: (and never more than half the connection's ``SQLITE_LIMIT_LENGTH``, the
#: largest value SQLite accepts, 1e9 bytes by default), with a small manifest
#: in the record's ``payload`` column; reading reassembles it and checks its
#: length and CRC-32 before the record's own checksum is checked as usual.
#: The serialized bytes, and so every stored array and checksum, are the same
#: either way.
PAYLOAD_CHUNK_BYTES = 1 << 28
_PAYLOAD_MANIFEST_MAGIC = b"VLPCHNK1"

_PAYLOAD_OWNED_ATTRIBUTES = frozenset({
    "build_routing",
    "build_fallback_reason",
    "builder_revision",
})
_DTYPE_CONSTRAINED_PAYLOAD_ARRAYS = (
    "mode_normalizers",
    "kernel_exterior_normalizers",
)
_CHECKSUMMED_RECORD_FIELDS = (
    "n_q_points",
    "quad_order",
    "n_pairs",
    "source_box_extent",
    "case_encoding_base",
    "case_encoding_shift",
    "build_method",
    "kernel_type_cached",
)
_SUPPORTED_KERNELS = (
    "Biharmonic",
    "Laplace",
    "Laplace-Dx",
    "Laplace-Dy",
    "Laplace-Dz",
    "Constant",
    "Yukawa",
    "Yukawa-Dx",
    "Yukawa-Dy",
    "Yukawa-Dz",
    "Cahn-Hilliard",
    "Cahn-Hilliard-Laplacian",
    "Cahn-Hilliard-Dx",
    "Cahn-Hilliard-Dy",
    "Cahn-Hilliard-Laplacian-Dx",
    "Cahn-Hilliard-Laplacian-Dy",
)


# {{{ request / spec dataclasses


@dataclass(frozen=True)
class KernelSpec:
    """Identifies the kernel dimension and canonical cache name."""

    dim: int
    kernel_type: str

    @classmethod
    def from_args(cls, dim, kernel_type):
        """Normalize raw *dim* and *kernel_type* arguments."""
        dim_int = int(dim)
        if dim_int <= 0:
            raise ValueError(f"dim must be positive, got {dim_int}")
        return cls(dim=dim_int, kernel_type=str(kernel_type))


@dataclass(frozen=True)
class TableDiscretization:
    """Identifies the quadrature order and source-box level of a table slot."""

    q_order: int
    source_box_level: int = 0

    @classmethod
    def from_args(cls, q_order, source_box_level=0):
        """Normalize raw *q_order* and *source_box_level* arguments."""
        q_order_int = int(q_order)
        level_int = int(source_box_level)
        if q_order_int <= 0:
            raise ValueError(f"q_order must be positive, got {q_order_int}")
        if level_int < 0:
            raise ValueError(
                f"source_box_level must be non-negative, got {level_int}"
            )
        return cls(q_order=q_order_int, source_box_level=level_int)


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


class UnverifiedBuildRoutingError(RuntimeError):
    """Raised when ``VOLUMENTIAL_DUFFY_NO_FALLBACK`` rejects a cached table."""


# }}}


# {{{ serialization and checksums


def _validate_builder(builder):
    """Validate and return the table-builder routing mode."""
    if builder not in _VALID_BUILDERS:
        raise ValueError(
            f"Unknown builder {builder!r}; expected one of {_VALID_BUILDERS}"
        )
    return builder


def _is_duffy_build_method(build_method):
    """Return ``True`` for the ``build_method`` of a record Duffy quadrature built."""
    return build_method is None or build_method == _TABLE_BUILD_METHOD


def _describe_slot(req):
    return (
        f"(dim={req.dim}, kernel={req.kernel_type!r}, q={req.q_order}, "
        f"level={req.source_box_level})"
    )


def _sqlite_uri(filename, mode):
    quoted = quote(str(filename), safe="/\\:")
    return f"file:{quoted}?mode={mode}"


def _build_table_payload_dict(table):
    arrays = {
        "q_points": np.asarray(table.q_points),
        "mode_normalizers": np.asarray(table.mode_normalizers),
        "kernel_exterior_normalizers": np.asarray(table.kernel_exterior_normalizers),
        "interaction_case_vecs": np.asarray(table.interaction_case_vecs),
        "case_indices": np.asarray(table.case_indices),
        "table_data_is_symmetry_reduced": np.array(
            [1 if getattr(table, "table_data_is_symmetry_reduced", False) else 0],
            dtype=np.int8,
        ),
    }
    if getattr(table, "symmetry_source_direction", None) is not None:
        arrays["symmetry_source_direction"] = np.asarray(
            table.symmetry_source_direction, dtype=np.float64
        )
    if getattr(table, "table_data_is_symmetry_reduced", False) and hasattr(
        table, "get_reduced_table_data"
    ):
        reduced_ids, reduced_vals = table.get_reduced_table_data()
        arrays["reduced_entry_ids"] = np.asarray(reduced_ids, dtype=np.int64)
        arrays["reduced_data"] = np.asarray(reduced_vals)
    else:
        arrays["data"] = np.asarray(table.data)

    for attr in ("build_routing", "build_fallback_reason"):
        val = getattr(table, attr, None)
        if val is not None:
            arrays[attr] = np.array([str(val)])
    if getattr(table, "builder_revision", None) is not None:
        arrays["builder_revision"] = np.array([int(table.builder_revision)], dtype=np.int64)
    return arrays


_ZIP_LOCAL_HEADER_MAGIC = b"PK\x03\x04"
_ZIP_EOCD_MAGIC = b"PK\x05\x06"
_NPY_MAGIC_PREFIX = b"\x93NUMPY"
_PARALLEL_DECOMPRESS_MIN_BYTES = 64 * 1024


def _serialize_table_payload(table, *, _payload=None, compressed=False):
    buf = io.BytesIO()
    arrays = _build_table_payload_dict(table) if _payload is None else _payload
    if compressed:
        np.savez_compressed(buf, **arrays)
    else:
        np.savez(buf, **arrays)
    return buf.getvalue()


def _resolve_decompress_workers(n_tasks, total_bytes, max_workers):
    if max_workers is not None:
        workers = int(max_workers)
        if workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {workers}")
        return min(workers, max(int(n_tasks), 1))
    if n_tasks <= 1 or total_bytes < _PARALLEL_DECOMPRESS_MIN_BYTES:
        return 1
    return min(int(n_tasks), os.cpu_count() or 1, 16)


def _decode_zip_member(mv, blob, info):
    """Decompress and decode one ``.npy`` ZIP archive member thread-safely."""
    name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
    raw = None
    if (
        not (info.flag_bits & 0x1)
        and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
        and info.header_offset >= 0
        and info.header_offset + 30 <= len(mv)
        and mv[info.header_offset : info.header_offset + 4] == _ZIP_LOCAL_HEADER_MAGIC
    ):
        fname_len, extra_len = struct.unpack_from("<HH", mv, info.header_offset + 26)
        data_start = info.header_offset + 30 + fname_len + extra_len
        data_end = data_start + info.compress_size
        if data_end <= len(mv):
            if (
                info.compress_type == zipfile.ZIP_STORED
                and info.compress_size == info.file_size
            ):
                raw_slice = mv[data_start:data_end]
                if (zlib.crc32(raw_slice) & 0xFFFFFFFF) != info.CRC:
                    raise zipfile.BadZipFile(f"Bad CRC-32 for file {info.filename!r}")
                raw = raw_slice
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                comp_slice = mv[data_start:data_end]
                try:
                    raw_bytes = zlib.decompress(comp_slice, -zlib.MAX_WBITS)
                except zlib.error as exc:
                    raise zipfile.BadZipFile(
                        f"Corrupt deflate stream for file {info.filename!r}"
                    ) from exc
                if (
                    len(raw_bytes) != info.file_size
                    or (zlib.crc32(raw_bytes) & 0xFFFFFFFF) != info.CRC
                ):
                    raise zipfile.BadZipFile(f"Bad CRC-32 for file {info.filename!r}")
                raw = raw_bytes

    if raw is None:
        with zipfile.ZipFile(io.BytesIO(blob), "r") as zf:
            raw = zf.read(info.filename)

    return name, _read_npy_member(raw)


def _read_npy_member(raw):
    """The array of one ``.npy`` member, read without a copy of the member's bytes.

    The same array as ``numpy.lib.format.read_array(io.BytesIO(raw),
    allow_pickle=False)``: the header is parsed from its first bytes and the
    data copied once, straight from *raw* into the array.  Headers of other
    versions, object dtypes (which that call refuses) and zero-width dtypes
    (which hold no data to copy) are left to it.
    """
    mv = memoryview(raw).cast("B")
    header = io.BytesIO(mv[:min(len(mv), 1 << 18)])
    version = _np_format.read_magic(header)
    if version == (1, 0):
        read_header = _np_format.read_array_header_1_0
    elif version == (2, 0):
        read_header = _np_format.read_array_header_2_0
    else:
        return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)
    shape, fortran_order, dtype = read_header(header)
    if dtype.hasobject or dtype.itemsize == 0:
        return _np_format.read_array(io.BytesIO(mv), allow_pickle=False)
    count = 1
    for extent in shape:
        count *= int(extent)
    offset = header.tell()
    if len(mv) - offset < count * dtype.itemsize:
        raise ValueError("npy member is shorter than its header states")
    data = (
        np.frombuffer(mv, dtype=dtype, count=count, offset=offset).copy()
        if count
        else np.ndarray(0, dtype=dtype)
    )
    if fortran_order:
        return data.reshape(shape[::-1]).transpose()
    return data.reshape(shape)


def _deserialize_table_payload(blob, *, max_workers=None):
    """Deserialize an SQLite ``.npz`` payload BLOB with parallel thread decompression.

    Extracts ZIP members concurrently via :class:`~concurrent.futures.ThreadPoolExecutor`
    using GIL-releasing ``zlib`` decompression and CRC-32 verification while
    preserving exact compatibility with :func:`numpy.load`.
    """
    mv = memoryview(blob).cast("B")
    with zipfile.ZipFile(io.BytesIO(mv), "r") as zf:
        infos = zf.infolist()
    if not infos:
        return {}

    total_bytes = sum(max(int(i.compress_size), int(i.file_size)) for i in infos)
    workers = _resolve_decompress_workers(len(infos), total_bytes, max_workers)
    if workers <= 1:
        return dict(_decode_zip_member(mv, blob, info) for info in infos)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        decoded = list(ex.map(lambda info: _decode_zip_member(mv, blob, info), infos))
    return dict(decoded)


def _decompress_single_orbit_blob(blob):
    """Decompress one ``.npz``, raw ``.npy``, or ``zlib``-compressed orbit blob."""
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

    Accepts either a mapping ``{key: blob}`` or a sequence ``[blob, ...]`` where
    each blob is a ``zlib``-compressed ``.npy`` buffer, an uncompressed ``.npy``
    buffer, or a ``.npz`` (ZIP) archive. Returns a matching ``dict`` or ``list``
    with bit-exact parity against sequential ``max_workers=1`` execution.
    """
    is_mapping = isinstance(blobs, Mapping)
    if is_mapping:
        keys = list(blobs.keys())
        items = [blobs[k] for k in keys]
    else:
        keys = None
        items = list(blobs)

    if not items:
        return {} if is_mapping else []

    total_bytes = sum(len(memoryview(b).cast("B")) for b in items)
    workers = _resolve_decompress_workers(len(items), total_bytes, max_workers)
    if workers <= 1:
        decoded = [_decompress_single_orbit_blob(b) for b in items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            decoded = list(ex.map(_decompress_single_orbit_blob, items))

    if is_mapping:
        assert keys is not None
        return dict(zip(keys, decoded, strict=True))
    return decoded


def _is_payload_manifest(blob):
    """Whether a record's ``payload`` value is the manifest of a chunked payload."""
    if blob is None:
        return False
    head = memoryview(blob).cast("B")[:len(_PAYLOAD_MANIFEST_MAGIC)]
    return bytes(head) == _PAYLOAD_MANIFEST_MAGIC


def _payload_checksum_arrays(payload):
    if "reduced_entry_ids" in payload and "reduced_data" in payload:
        return payload["reduced_entry_ids"], payload["reduced_data"]
    if "data" in payload:
        data = np.asarray(payload["data"])
        return np.arange(data.size, dtype=np.int64), data
    raise KeyError("payload is missing table data arrays")


def _external_payload_checksum(payload):
    """SHA-256 content digest over all numerical arrays in *payload*."""
    h = hashlib.sha256()
    for name in sorted(payload):
        arr = np.ascontiguousarray(payload[name])
        if arr.dtype.kind == "U":
            encoded = b"\x00".join(str(s).encode("utf-8") for s in arr.ravel())
            h.update(f"{name}:U:{arr.shape}:".encode("ascii"))
            h.update(encoded)
        else:
            arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
            h.update(f"{name}:{arr.dtype.str}:{arr.shape}:".encode("ascii"))
            h.update(arr.tobytes(order="C"))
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


def _external_registration_checksum(payload, table_request, cache_kwargs, record_fields):
    """Content + identity SHA-256 digest binding an externally registered table."""
    filtered_kwargs = {}
    for k, v in cache_kwargs.items():
        if k == "external_payload_checksum" or v is None:
            continue
        try:
            _serialize_scalar(v)
        except TypeError:
            continue
        filtered_kwargs[k] = v
    identity = {
        "slot": {
            "dim": int(table_request.dim),
            "kernel_type": str(table_request.kernel_type),
            "q_order": int(table_request.q_order),
            "source_box_level": int(table_request.source_box_level),
        },
        "record": {k: record_fields[k] for k in _CHECKSUMMED_RECORD_FIELDS},
        "kwargs": _to_stable_jsonable(filtered_kwargs),
    }
    h = hashlib.sha256()
    h.update(_external_payload_checksum(payload).encode("ascii"))
    h.update(b":")
    h.update(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _unsafe_payload_dtype(payload, target_dtype):
    """Return ``(name, dtype)`` if any payload array loses precision on cast."""
    target = np.dtype(target_dtype)
    data_key = "reduced_data" if "reduced_data" in payload else "data"
    for name in (data_key, *_DTYPE_CONSTRAINED_PAYLOAD_ARRAYS):
        if name not in payload:
            continue
        arr_dtype = np.asarray(payload[name]).dtype
        if not np.can_cast(arr_dtype, target, casting="safe"):
            return name, arr_dtype
    return None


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
        if len(raw) == 4:
            return int(np.frombuffer(raw, dtype=np.int32)[0])
        if len(raw) == 8:
            return int(np.frombuffer(raw, dtype=np.int64)[0])
    raise TypeError(f"cannot coerce SQLite {field_name}={value!r} to int")


def _direct_build_routing(table):
    """Return the recorded direct-build routing for *table*, or ``'unknown'``."""
    routing = getattr(table, "build_routing", None)
    return "unknown" if routing is None else str(routing)


def _direct_build_fallback_reason(table):
    """Return the recorded scalar-fallback reason for *table*, if any."""
    return getattr(table, "build_fallback_reason", None)


def _refuse_unverified_build_routing(table, table_request, build_method=None):
    if not _duffy_fallback_is_disabled() or build_method == EXTERNAL_TABLE_BUILD_METHOD:
        return
    routing = _direct_build_routing(table)
    if routing in DUFFY_BUILD_ROUTINGS and routing != "scalar-fallback":
        return
    reason = _direct_build_fallback_reason(table) if routing == "scalar-fallback" else None
    detail = f"routing={routing!r}" + (f" ({reason})" if reason else "")
    raise UnverifiedBuildRoutingError(
        f"cached table (dim={table_request.dim}, kernel={table_request.kernel_type}, "
        f"q={table_request.q_order}, level={table_request.source_box_level}) rejected "
        f"under VOLUMENTIAL_DUFFY_NO_FALLBACK: {detail}"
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
            from volumential.tables.table import sumpy_kernel_to_lambda

            self._fn = sumpy_kernel_to_lambda(
                self._sumpy_knl,
                fallback_dim=self._dim,
                parameter_values=self._parameter_values,
            )
        return self._fn(*coords)


# }}}


class NearFieldInteractionTableManager:
    """Manages SQLite-cached construction, lookup, and external registration of
    :class:`~volumential.tables.table.NearFieldInteractionTable`
    objects.

    Tables are keyed by ``(dim, kernel_type, q_order, source_box_level)`` inside
    a single SQLite file and stored in their compact symmetry-reduced ORBIT
    representation.
    """

    def __init__(
        self,
        dataset_filename="nft.sqlite",
        root_extent=1,
        dtype=np.float64,
        read_only="auto",
        **kwargs,
    ):
        """Open or initialize the SQLite table cache at *dataset_filename*."""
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
        elif read_only:
            self._read_only = True
            conn = sqlite3.connect(_sqlite_uri(self.filename, "ro"), uri=True)
        else:
            self._read_only = False
            conn = sqlite3.connect(_sqlite_uri(self.filename, "rwc"), uri=True)

        self.datafile = conn
        self.datafile.row_factory = sqlite3.Row
        self._configure_connection(self.datafile)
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
        self.datafile.execute(
            """
            CREATE TABLE IF NOT EXISTS nearfield_cache (
                dim INTEGER NOT NULL,
                kernel_type TEXT NOT NULL,
                q_order INTEGER NOT NULL,
                source_box_level INTEGER NOT NULL,
                n_q_points INTEGER NOT NULL,
                quad_order INTEGER NOT NULL,
                n_pairs INTEGER NOT NULL,
                source_box_extent REAL NOT NULL,
                source_box_level_stored INTEGER NOT NULL,
                case_encoding_base INTEGER,
                case_encoding_shift INTEGER,
                build_method TEXT,
                kernel_type_cached TEXT,
                payload BLOB,
                PRIMARY KEY (dim, kernel_type, q_order, source_box_level)
            )
            """
        )
        self.datafile.execute(
            """
            CREATE TABLE IF NOT EXISTS nearfield_cache_kwargs (
                dim INTEGER NOT NULL,
                kernel_type TEXT NOT NULL,
                q_order INTEGER NOT NULL,
                source_box_level INTEGER NOT NULL,
                key TEXT NOT NULL,
                value_type TEXT NOT NULL,
                value_text TEXT NOT NULL,
                PRIMARY KEY (dim, kernel_type, q_order, source_box_level, key),
                FOREIGN KEY (dim, kernel_type, q_order, source_box_level)
                    REFERENCES nearfield_cache (
                        dim, kernel_type, q_order, source_box_level
                    ) ON DELETE CASCADE
            )
            """
        )
        self.datafile.execute(
            """
            CREATE TABLE IF NOT EXISTS nearfield_cache_payload_chunks (
                dim INTEGER NOT NULL,
                kernel_type TEXT NOT NULL,
                q_order INTEGER NOT NULL,
                source_box_level INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                data BLOB NOT NULL,
                PRIMARY KEY (dim, kernel_type, q_order, source_box_level, chunk_index),
                FOREIGN KEY (dim, kernel_type, q_order, source_box_level)
                    REFERENCES nearfield_cache (
                        dim, kernel_type, q_order, source_box_level
                    ) ON DELETE CASCADE
            )
            """
        )
        self.datafile.execute(
            """
            CREATE TABLE IF NOT EXISTS nearfield_cache_meta (
                key TEXT PRIMARY KEY,
                value_type TEXT NOT NULL,
                value_text TEXT NOT NULL
            )
            """
        )

    def _table_exists(self, table_name):
        row = self.datafile.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        return row is not None

    def _inspect_schema(self):
        has_cache = self._table_exists("nearfield_cache")
        has_meta = self._table_exists("nearfield_cache_meta")
        cols = (
            {row["name"] for row in self.datafile.execute("PRAGMA table_info(nearfield_cache)")}
            if has_cache
            else set()
        )
        ver = self._get_meta_value("schema_version") if has_meta else None
        return has_cache, has_meta, cols, ver

    def _init_schema(self):
        if self._read_only:
            has_cache, has_meta, cols, ver = self._inspect_schema()
            if not has_cache or not has_meta:
                raise RuntimeError(f"Table cache {self.filename} is missing required schema tables.")
            if "payload" not in cols or ver != TABLE_CACHE_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Table cache {self.filename} has incompatible schema "
                    f"{ver!r} (expected {TABLE_CACHE_SCHEMA_VERSION!r})."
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
            row_count = (
                self.datafile.execute("SELECT COUNT(*) FROM nearfield_cache").fetchone()[0]
                if has_cache
                else 0
            )
            if "payload" in cols and (ver == TABLE_CACHE_SCHEMA_VERSION or (ver is None and row_count == 0)):
                self._create_tables()
                if ver is None:
                    self._store_meta_value("schema_version", TABLE_CACHE_SCHEMA_VERSION)
                self.cache_schema_version = TABLE_CACHE_SCHEMA_VERSION
                self.datafile.commit()
                return
            self.datafile.rollback()
            raise RuntimeError(
                f"Table cache {self.filename} has incompatible or missing schema "
                f"version {ver!r} (expected {TABLE_CACHE_SCHEMA_VERSION!r}). "
                "Existing cache contents were preserved; remove the legacy file or "
                "open a fresh cache path."
            )
        except Exception:
            if self.datafile.in_transaction:
                self.datafile.rollback()
            raise

    def _get_meta_value(self, key):
        row = self.datafile.execute(
            "SELECT value_type, value_text FROM nearfield_cache_meta WHERE key=?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return _deserialize_scalar(row["value_type"], row["value_text"])

    def _store_meta_value(self, key, value):
        value_type, value_text = _serialize_scalar(value)
        self.datafile.execute(
            "INSERT INTO nearfield_cache_meta (key, value_type, value_text) "
            "VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
            "value_type=excluded.value_type, value_text=excluded.value_text",
            (key, value_type, value_text),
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
        """Return ``(exists, build_method)`` of the record in *req*'s slot."""
        row = self.datafile.execute(
            "SELECT build_method FROM nearfield_cache WHERE dim=? AND kernel_type=? "
            "AND q_order=? AND source_box_level=?",
            self._slot_key(req),
        ).fetchone()
        if row is None:
            return False, None
        return True, row["build_method"]

    def _load_record_with_kwargs(self, req):
        conn = self.datafile
        started = not conn.in_transaction
        if started:
            conn.execute("BEGIN")
        try:
            key = self._slot_key(req)
            record = conn.execute(
                "SELECT * FROM nearfield_cache WHERE dim=? AND kernel_type=? "
                "AND q_order=? AND source_box_level=?",
                key,
            ).fetchone()
            rows = conn.execute(
                "SELECT key, value_type, value_text FROM nearfield_cache_kwargs "
                "WHERE dim=? AND kernel_type=? AND q_order=? AND source_box_level=?",
                key,
            ).fetchall()
            loaded_kwargs = {
                r["key"]: _deserialize_scalar(r["value_type"], r["value_text"])
                for r in rows
            }
            if record is not None and _is_payload_manifest(record["payload"]):
                record = dict(record)
                record["payload"] = self._read_payload_chunks(key, record["payload"])
        finally:
            if started and conn.in_transaction:
                conn.execute("ROLLBACK")
        return record, loaded_kwargs

    def _payload_chunk_bytes(self):
        """Bytes per stored payload chunk for this connection."""
        limit = self.datafile.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
        return max(1, min(int(PAYLOAD_CHUNK_BYTES), int(limit) // 2))

    def _read_payload_chunks(self, key, manifest_blob):
        """Reassemble a chunked payload, or ``None`` if it is incomplete or altered."""
        try:
            manifest = json.loads(
                bytes(manifest_blob[len(_PAYLOAD_MANIFEST_MAGIC):]).decode("utf-8")
            )
            n_chunks = int(manifest["n_chunks"])
            total = int(manifest["total_bytes"])
            if not self._table_exists("nearfield_cache_payload_chunks"):
                return None
            # the stored chunks must add up to the manifest's size before a
            # buffer of that size is allocated (SQLite reads a BLOB's length
            # without its content)
            stored = self.datafile.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(data)), 0) "
                "FROM nearfield_cache_payload_chunks WHERE dim=? "
                "AND kernel_type=? AND q_order=? AND source_box_level=? "
                "AND chunk_index >= 0 AND chunk_index < ?",
                (*key, n_chunks),
            ).fetchone()
            if n_chunks < 1 or stored[0] != n_chunks or stored[1] != total:
                return None
            payload = bytearray(total)
            offset = 0
            for index in range(n_chunks):
                row = self.datafile.execute(
                    "SELECT data FROM nearfield_cache_payload_chunks WHERE dim=? "
                    "AND kernel_type=? AND q_order=? AND source_box_level=? "
                    "AND chunk_index=?",
                    (*key, index),
                ).fetchone()
                if row is None:
                    return None
                data = memoryview(row["data"]).cast("B")
                if offset + len(data) > total:
                    return None
                payload[offset:offset + len(data)] = data
                offset += len(data)
            if offset != total:
                return None
            if (zlib.crc32(payload) & 0xFFFFFFFF) != int(manifest["crc32"]):
                return None
        except (KeyError, TypeError, ValueError, OverflowError,
                UnicodeDecodeError):
            return None
        return payload

    def _write_cache_entry(self, req, record_values, cache_kwargs):
        conn = self.datafile
        payload = record_values[-1]
        chunk_bytes = self._payload_chunk_bytes()
        chunks = None
        if payload is not None and len(payload) > chunk_bytes:
            view = memoryview(payload).cast("B")
            chunks = [
                view[start:start + chunk_bytes]
                for start in range(0, len(view), chunk_bytes)
            ]
            manifest = _PAYLOAD_MANIFEST_MAGIC + json.dumps(
                {
                    "n_chunks": len(chunks),
                    "total_bytes": len(view),
                    "chunk_bytes": chunk_bytes,
                    "crc32": zlib.crc32(view) & 0xFFFFFFFF,
                },
                sort_keys=True,
            ).encode("utf-8")
            record_values = (*record_values[:-1], manifest)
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
                    n_q_points=excluded.n_q_points,
                    quad_order=excluded.quad_order,
                    n_pairs=excluded.n_pairs,
                    source_box_extent=excluded.source_box_extent,
                    source_box_level_stored=excluded.source_box_level_stored,
                    case_encoding_base=excluded.case_encoding_base,
                    case_encoding_shift=excluded.case_encoding_shift,
                    build_method=excluded.build_method,
                    kernel_type_cached=excluded.kernel_type_cached,
                    payload=excluded.payload
                """,
                record_values,
            )
            # an update in place does not cascade: a slot never keeps the
            # chunks of the payload it had before
            conn.execute(
                "DELETE FROM nearfield_cache_payload_chunks WHERE dim=? "
                "AND kernel_type=? AND q_order=? AND source_box_level=?",
                self._slot_key(req),
            )
            for index, data in enumerate(chunks or ()):
                conn.execute(
                    "INSERT INTO nearfield_cache_payload_chunks "
                    "(dim, kernel_type, q_order, source_box_level, chunk_index, data) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (*self._slot_key(req), index, data),
                )
            conn.execute(
                "DELETE FROM nearfield_cache_kwargs WHERE dim=? AND kernel_type=? "
                "AND q_order=? AND source_box_level=?",
                self._slot_key(req),
            )
            rows = []
            for key, value in cache_kwargs.items():
                if value is None:
                    continue
                try:
                    vtype, vtext = _serialize_scalar(value)
                except TypeError:
                    continue
                rows.append((*self._slot_key(req), key, vtype, str(vtext)))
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
            dim=table_request.dim,
            kernel_type=table_request.kernel_type,
            q_order=table_request.q_order,
            source_box_level=table_request.source_box_level,
        )

    _LEGACY_REMOVED_BUILD_CONFIG_KEYS = frozenset(
        {
            "auto_tune",
            "auto_tune_tol",
            "auto_tune_max_regular_order",
            "auto_tune_max_radial_order",
        }
    )

    @classmethod
    def _decode_build_config(cls, cfg_json):
        if not cfg_json:
            return None
        decoded = json.loads(cfg_json)
        if not isinstance(decoded, dict):
            raise TypeError("stored build_config_json must decode to a dict")
        filtered = {
            k: v
            for k, v in decoded.items()
            if k not in cls._LEGACY_REMOVED_BUILD_CONFIG_KEYS
        }
        return DuffyBuildConfig(**filtered)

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
        cache_kwargs = dict(kwargs)
        cache_kwargs.pop("dtype", None)
        kernel_extra = cache_kwargs.pop("kernel_extra_kwargs", None)
        if kernel_extra is not None:
            if not isinstance(kernel_extra, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            for k, v in kernel_extra.items():
                cache_kwargs[f"kernel_arg:{k}"] = v
        sym_dir = _normalize_symmetry_source_direction(
            cache_kwargs.pop("symmetry_source_direction", None)
        )
        if sym_dir is not None:
            cache_kwargs["symmetry_source_direction_json"] = json.dumps(sym_dir)
        cfg_json = self._build_config_json(kwargs)
        if cfg_json is not None:
            cache_kwargs["build_config_json"] = cfg_json
            cache_kwargs.pop("build_config", None)
        return cache_kwargs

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
        updated = dict(kwargs)
        updated["build_config"] = cfg
        return updated

    def _rebuild_kwargs(self, req, builder, kwargs):
        """Request options for rebuilding the stored record of *req*'s slot.

        A table that Duffy quadrature rebuilds keeps the Duffy build
        configuration cached with the record it replaces, unless the request
        gives its own.  A table that another builder builds takes the request
        as given: the cached configuration would send it to Duffy quadrature.
        """
        if builder == "identity" or (
            builder == "auto" and self._auto_builds_off_duffy(req, kwargs)
        ):
            return kwargs
        return self._kwargs_with_cached_build_config(req, kwargs)

    def _attach_runtime_table_metadata(self, table, req, request_kwargs):
        for attr, val in (
            ("_table_cache_filename", self.filename),
            ("_table_cache_root_extent", float(self.root_extent)),
            ("_table_cache_request_dim", int(req.dim)),
            ("_table_cache_request_kernel_type", str(req.kernel_type)),
            ("_table_cache_request_q_order", int(req.q_order)),
            ("_table_cache_request_source_box_level", int(req.source_box_level)),
        ):
            try:
                setattr(table, attr, val)
            except (AttributeError, TypeError):
                pass
        cfg = request_kwargs.get("build_config")
        if cfg is None and isinstance(getattr(table, "build_config_json", None), str):
            try:
                cfg = DuffyBuildConfig(**json.loads(table.build_config_json))
            except Exception:
                cfg = None
        if cfg is not None:
            try:
                setattr(table, "_table_cache_build_config", cfg)
            except (AttributeError, TypeError):
                pass

    def _extract_kernel_parameter_values(self, sumpy_knl, kwargs):
        if sumpy_knl is None:
            return {}
        kernel_extra = kwargs.get("kernel_extra_kwargs")
        if kernel_extra is not None and not isinstance(kernel_extra, Mapping):
            raise TypeError("kernel_extra_kwargs must be a mapping")
        base = sumpy_knl.get_base_kernel() if hasattr(sumpy_knl, "get_base_kernel") else sumpy_knl
        params = {}
        for attr in ("helmholtz_k_name", "yukawa_lambda_name"):
            pname = getattr(base, attr, None)
            if not isinstance(pname, str) or not pname:
                continue
            if kernel_extra is not None and pname in kernel_extra:
                val = kernel_extra[pname]
            else:
                val = kwargs.get(pname)
            if val is None:
                raise TypeError(
                    f"missing kernel parameter {pname!r} for {sumpy_knl.__class__.__name__}"
                )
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
        ch_kwargs = {k: kwargs[k] for k in ("b", "c", "approx_at_origin") if k in kwargs}
        if "sumpy_knl" in kwargs:
            if ch_kwargs:
                raise TypeError("cannot mix sumpy_knl with Cahn-Hilliard coefficients b/c")
            sumpy_knl = kwargs["sumpy_knl"]
        else:
            try:
                sumpy_knl = self.get_sumpy_kernel(req.dim, req.kernel_type, **ch_kwargs)
            except NotImplementedError:
                sumpy_knl = None

        scale_type = self.get_kernel_function_type(req.dim, req.kernel_type)
        if require_sumpy_kernel and sumpy_knl is None:
            raise RuntimeError(
                f"DuffyRadial table builder requires a sumpy kernel; "
                f"kernel_type={req.kernel_type!r} is unsupported."
            )

        kernel_func = None
        if sumpy_knl is not None:
            params = self._extract_kernel_parameter_values(sumpy_knl, kwargs)
            kernel_func = _LazySumpyKernelCallable(sumpy_knl, req.dim, params)

        return TableKernelBundle(
            kernel_func=kernel_func,
            kernel_scale_type=scale_type,
            sumpy_kernel=sumpy_knl,
        )

    def get_kernel_function(self, dim, kernel_type, **kwargs):
        """Return a numerical kernel callable derived from a sumpy kernel."""
        allowed = {"sumpy_knl", "b", "c", "approx_at_origin"}
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise TypeError(f"unsupported kwargs for get_kernel_function: {', '.join(unknown)}")
        ch_kwargs = {k: kwargs[k] for k in ("b", "c", "approx_at_origin") if k in kwargs}
        sumpy_knl = kwargs.get("sumpy_knl")
        if sumpy_knl is not None and ch_kwargs:
            raise TypeError("get_kernel_function cannot mix sumpy_knl with b/c")
        if sumpy_knl is None:
            sumpy_knl = self.get_sumpy_kernel(dim, kernel_type, **ch_kwargs)
        if sumpy_knl is None:
            raise RuntimeError(f"kernel_type={kernel_type!r} has no sumpy kernel")
        return _table_mod.sumpy_kernel_to_lambda(sumpy_knl)

    def get_sumpy_kernel(self, dim, kernel_type, **kwargs):
        """Return the symbolic :mod:`sumpy` kernel for *(dim, kernel_type)*."""
        allowed = {"b", "c", "approx_at_origin"}
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise TypeError(f"unsupported kwargs for get_sumpy_kernel: {', '.join(unknown)}")
        ch_kwargs = {k: kwargs[k] for k in ("b", "c", "approx_at_origin") if k in kwargs}
        if ch_kwargs and not kernel_type.startswith("Cahn-Hilliard"):
            raise TypeError("Cahn-Hilliard coefficients b/c require a Cahn-Hilliard kernel_type")

        if kernel_type == "Laplace":
            from sumpy.kernel import LaplaceKernel

            return LaplaceKernel(dim)
        if kernel_type == "Biharmonic":
            from sumpy.kernel import BiharmonicKernel

            return BiharmonicKernel(dim)
        if kernel_type == "Constant":
            return ConstantKernel(dim)
        if kernel_type == "Yukawa":
            from sumpy.kernel import YukawaKernel

            return YukawaKernel(dim)

        base_name, _, suffix = kernel_type.rpartition("-")
        if base_name in (
            "Laplace", "Yukawa", "Cahn-Hilliard", "Cahn-Hilliard-Laplacian"
        ) and suffix in ("Dx", "Dy", "Dz"):
            from sumpy.kernel import AxisTargetDerivative

            axis = ("Dx", "Dy", "Dz").index(suffix)
            if axis >= dim:
                raise ValueError(f"{kernel_type} requires dimension at least {axis + 1}")
            return AxisTargetDerivative(
                axis, self.get_sumpy_kernel(dim, base_name, **kwargs)
            )

        if kernel_type.startswith("Cahn-Hilliard"):
            coeffs = _extract_cahn_hilliard_coefficients(ch_kwargs, "get_sumpy_kernel")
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
        """Refuse kernel options that an identity-built table does not follow.

        The identity builder builds the table of *req*'s own kernel, the one
        :meth:`get_sumpy_kernel` gives for its ``kernel_type``, without kernel
        arguments.  A ``sumpy_knl`` that is another kernel, or kernel
        arguments, describe another table: they are refused here, on the
        build and on the load of an identity-built record, never ignored.
        """
        sumpy_knl = kwargs.get("sumpy_knl")
        if sumpy_knl is not None:
            own = self.get_sumpy_kernel(req.dim, req.kernel_type)
            if not (type(sumpy_knl) is type(own) and sumpy_knl == own):
                raise ValueError(
                    f"builder='identity' builds the table of {own}, the kernel "
                    f"of kernel_type={req.kernel_type!r}; sumpy_knl={sumpy_knl} "
                    "is another kernel"
                )
        kernel_extra = kwargs.get("kernel_extra_kwargs")
        if kernel_extra is not None:
            if not isinstance(kernel_extra, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            given = sorted(str(k) for k, v in kernel_extra.items() if v is not None)
            if given:
                raise ValueError(
                    "builder='identity' builds tables without kernel arguments; "
                    f"got kernel_extra_kwargs for {', '.join(given)}"
                )

    def _should_use_identity_builder(self, req, builder, kwargs):
        """Return ``True`` if *req* should build via :mod:`volumential.tables.identity`."""
        from volumential.tables.identity import (
            AUTOMATIC_IDENTITY_KERNELS,
            SUPPORTED_IDENTITY_KERNELS,
            max_identity_order,
        )

        builder = _validate_builder(builder)
        has_duffy_cfg = (
            kwargs.get("build_config") is not None
            or kwargs.get("duffy_config") is not None
        )
        identity_cfg = kwargs.get("identity_config")
        if builder == "duffy":
            if identity_cfg is not None:
                raise TypeError("identity_config cannot be used with builder='duffy'")
            return False

        table_dtype = self._resolve_table_dtype(kwargs)
        dtype_ok = bool(np.can_cast(np.float64, table_dtype, casting="safe"))
        supported = (req.dim, req.kernel_type) in SUPPORTED_IDENTITY_KERNELS

        if builder == "identity":
            if has_duffy_cfg:
                raise ValueError("cannot combine builder='identity' with build_config")
            if not supported:
                supported_str = ", ".join(
                    f"({d}, {k!r})" for d, k in SUPPORTED_IDENTITY_KERNELS
                )
                raise NotImplementedError(
                    f"builder='identity' does not support dim={req.dim!r}, "
                    f"kernel_type={req.kernel_type!r}; supported: {supported_str}"
                )
            if not dtype_ok:
                raise ValueError(
                    f"builder='identity' produces float64 tables, which cannot be "
                    f"safely cast to {table_dtype!r}"
                )
            self._require_identity_kernel(req, kwargs)
            return True

        # builder == "auto": the automatic pairs, up to their order limit
        if (req.dim, req.kernel_type) not in AUTOMATIC_IDENTITY_KERNELS:
            return False
        max_q = max_identity_order(req.dim, req.kernel_type, identity_cfg)
        if has_duffy_cfg or not dtype_ok or req.q_order > max_q:
            return False
        if (
            "sumpy_knl" in kwargs
            or kwargs.get("kernel_extra_kwargs") is not None
            or kwargs.get("symmetry_source_direction") is not None
        ):
            return False
        if set(kwargs) - {"dtype", "identity_config"}:
            return False
        for k, v in self.table_extra_kwargs.items():
            if k in _IDENTITY_BENIGN_TABLE_KWARGS:
                continue
            if k == "use_symmetry" and bool(v):
                continue
            return False
        return True

    def _auto_builds_off_duffy(self, req, kwargs):
        """Return ``True`` if ``builder="auto"`` builds *req* with *kwargs*
        by a builder other than Duffy quadrature (today: the identity builder).
        """
        return self._should_use_identity_builder(req, "auto", kwargs)

    def _keeps_record_from_duffy_build(self, req):
        """Return ``True`` if a Duffy build must not replace the record in *req*'s slot.

        That is a record another builder made (``ExternalAssembly``), in a
        slot that the automatic builder builds by another builder for a
        request without options, which such a request loads.  Automatic
        requests are served that record; a Duffy record in its place would
        be served to them by a read-only cache, and rebuilt by the next of
        them otherwise.  A record they cannot load is not kept.
        """
        exists, build_method = self._record_build_method(req)
        if not (
            exists
            and build_method == EXTERNAL_TABLE_BUILD_METHOD
            and self._auto_builds_off_duffy(req, {})
        ):
            return False
        load_timings = self.last_load_timings
        try:
            self._load_saved_table_for_request(req)
        except (KeyError, AssertionError):
            return False
        finally:
            self.last_load_timings = load_timings
        return True

    def get_table(
        self,
        dim,
        kernel_type,
        q_order,
        source_box_level=0,
        force_recompute=False,
        queue=None,
        builder="auto",
        **kwargs,
    ):
        """Fetch a cached near-field table or build and cache it on demand.

        Parameters
        ----------
        builder:
            Table builder routing policy: ``"auto"`` (default), ``"identity"``,
            or ``"duffy"``.  Under ``"auto"``, supported homogeneous kernels
            (2D/3D ``"Laplace"`` and ``"Biharmonic"``, plus 2D ``"Laplace-Dx"``
            / ``"Laplace-Dy"``; the pairs of
            ``volumential.tables.identity.AUTOMATIC_IDENTITY_KERNELS``) build
            via the OpenCL-free :mod:`volumential.tables.identity` builder
            when the request is one it builds: an order up to the identity
            configuration's ``max_q_order`` (16 by default), a table dtype
            that float64 casts to safely (``float64``, ``complex128``), no
            ``build_config`` or other Duffy option, no ``sumpy_knl``,
            kernel arguments or other request option besides ``dtype`` and
            ``identity_config``, and no manager table option besides
            ``progress_bar``, ``queue``, ``cl_ctx``, ``verbose`` and
            ``use_symmetry=True``.  Any other request builds by Duffy
            quadrature.  The 3D ``"Laplace-Dx"`` / ``"-Dy"`` / ``"-Dz"``
            tables build by Duffy quadrature under ``"auto"`` and by the
            identity under ``"identity"`` (up to order 14).  ``"identity"``
            builds the table of the ``kernel_type``'s own kernel and refuses
            a ``sumpy_knl`` that is another kernel, and kernel arguments,
            with :exc:`ValueError`.

        Returns
        -------
        tuple[NearFieldInteractionTable, bool]
            ``(table, is_recomputed)`` where *is_recomputed* is ``True``
            when the table was freshly built.

        Notes
        -----
        The cache keeps one record per slot ``(dim, kernel_type, q_order,
        source_box_level)``.  Under ``"auto"``, a stored record that Duffy
        quadrature built, for a request that ``"auto"`` builds by the
        identity builder, is rebuilt once by the identity builder and
        replaced when the cache is writable, and served with a
        :exc:`RuntimeWarning` when it is read-only.  A rebuild of a stored
        record (after a load that fails, or on *force_recompute*) re-applies
        the Duffy ``build_config`` cached with the record only when the
        rebuild builds by Duffy quadrature.  A table built by Duffy
        quadrature (``builder="duffy"``, or a ``build_config``) is returned
        but not stored when the slot holds a record another builder made,
        ``"auto"`` builds the slot by another builder for a request without
        options, and such a request loads that record: it stays the one
        automatic requests are served.  Keep such Duffy tables in a cache
        file of their own to reuse them.
        """
        req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        return self.get_table_from_request(
            req, force_recompute=force_recompute, queue=queue, builder=builder, **kwargs
        )

    def get_table_from_request(
        self,
        table_request,
        force_recompute=False,
        queue=None,
        builder="auto",
        **kwargs,
    ):
        """Fetch or build the table identified by *table_request*."""
        t0 = time.perf_counter()
        builder = _validate_builder(builder)
        request_kwargs = dict(kwargs)
        req = self._coerce_table_request(table_request)
        is_recomputed = False

        record_exists, stored_build_method = self._record_build_method(req)
        auto_off_duffy = builder == "auto" and self._auto_builds_off_duffy(
            req, request_kwargs
        )
        # a record that Duffy quadrature built, in a slot the automatic
        # builder now builds by another builder, is rebuilt once
        replace_duffy_record = (
            auto_off_duffy
            and record_exists
            and not force_recompute
            and not self._read_only
            and _is_duffy_build_method(stored_build_method)
        )
        if replace_duffy_record:
            logger.warning(
                "Replacing the cached table %s, built by Duffy quadrature, by "
                "the automatic builder's identity build",
                _describe_slot(req),
            )

        if record_exists and not force_recompute and not replace_duffy_record:
            try:
                table = self._load_saved_table_for_request(
                    req, builder=builder, **request_kwargs
                )
            except KeyError as exc:
                if self._read_only:
                    raise RuntimeError("Cached table data is unavailable in read-only mode.") from exc
                is_recomputed = True
                table = self._compute_and_update_table_for_request(
                    req,
                    queue=queue,
                    builder=builder,
                    **self._rebuild_kwargs(req, builder, request_kwargs),
                )
            else:
                if (
                    self._read_only
                    and auto_off_duffy
                    and _is_duffy_build_method(table.build_method)
                ):
                    warnings.warn(
                        f"The read-only table cache {self.filename} holds a "
                        f"table {_describe_slot(req)} built by Duffy "
                        "quadrature, which the automatic builder builds by the "
                        "identity builder; serving the cached Duffy table. "
                        "Open the cache writable to replace it once, or pass "
                        "builder='duffy' to ask for the Duffy table.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        else:
            if self._read_only:
                msg = (
                    "force_recompute is not supported in read-only mode"
                    if record_exists
                    else f"Table cache miss in read-only mode for {req}."
                )
                raise RuntimeError(msg)
            is_recomputed = True
            kw = (
                self._rebuild_kwargs(req, builder, request_kwargs)
                if record_exists
                else request_kwargs
            )
            table = self._compute_and_update_table_for_request(
                req, queue=queue, builder=builder, **kw
            )

        self.last_get_table_timings = {
            "total_s": time.perf_counter() - t0,
            "is_recomputed": bool(is_recomputed),
            "compute": self.last_compute_timings if is_recomputed else None,
            "load": self.last_load_timings if not is_recomputed else None,
        }
        self._attach_runtime_table_metadata(table, req, request_kwargs)
        return table, is_recomputed

    def load_saved_table(self, dim, kernel_type, q_order, source_box_level=0, **kwargs):
        """Load an existing cached table without triggering a rebuild."""
        req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        return self.load_saved_table_from_request(req, **kwargs)

    def load_saved_table_from_request(self, table_request, **kwargs):
        """Load an existing cached table identified by *table_request*."""
        request_kwargs = dict(kwargs)
        return self._load_saved_table_for_request(
            self._coerce_table_request(table_request), **request_kwargs
        )

    def load_saved_tables_parallel(
        self, table_requests, *, max_workers=None, builder="auto", **kwargs
    ):
        """Load multiple cached SQLite tables with parallel blob decompression.

        Fetches all SQLite rows sequentially on the calling thread to respect
        SQLite connection thread-affinity, then decompresses and unpacks all
        payload blobs concurrently using
        :class:`~concurrent.futures.ThreadPoolExecutor`.
        """
        reqs = [self._coerce_table_request(r) for r in table_requests]
        if not reqs:
            return []

        builder = _validate_builder(builder)
        request_kwargs = dict(kwargs)
        table_dtype = self._resolve_table_dtype(request_kwargs)

        fetched = []
        for req in reqs:
            record, loaded_kwargs = self._load_record_with_kwargs(req)
            kernel_bundle, payload_blob = self._prepare_saved_record(
                req, record, loaded_kwargs, builder, request_kwargs
            )
            fetched.append((req, record, loaded_kwargs, kernel_bundle, payload_blob))

        blobs = [item[4] for item in fetched]
        total_bytes = sum(len(memoryview(b).cast("B")) for b in blobs)
        workers = _resolve_decompress_workers(len(blobs), total_bytes, max_workers)

        def _unpack_one(blob):
            try:
                return _deserialize_table_payload(
                    blob, max_workers=1 if workers > 1 else max_workers
                )
            except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as exc:
                raise KeyError("table cache payload is corrupted") from exc

        if workers <= 1:
            payloads = [_unpack_one(b) for b in blobs]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                payloads = list(ex.map(_unpack_one, blobs))

        tables = []
        for (req, record, loaded_kwargs, kernel_bundle, _blob), payload in zip(
            fetched, payloads, strict=True
        ):
            table = self._materialize_saved_table(
                req,
                record,
                loaded_kwargs,
                payload,
                kernel_bundle,
                table_dtype,
                request_kwargs,
            )
            tables.append(table)
        return tables

    def compute_and_update_table(
        self,
        dim,
        kernel_type,
        q_order,
        source_box_level=0,
        cl_ctx=None,
        queue=None,
        builder="auto",
        **kwargs,
    ):
        """Build a near-field table and store it in the SQLite cache.

        A table built by Duffy quadrature is not stored over a record that
        the automatic builder serves in its place (see the notes of
        :meth:`get_table`); it is returned all the same.
        """
        req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        return self.compute_and_update_table_for_request(
            req, cl_ctx=cl_ctx, queue=queue, builder=builder, **kwargs
        )

    def compute_and_update_table_for_request(
        self, table_request, cl_ctx=None, queue=None, builder="auto", **kwargs
    ):
        """Build and cache the table identified by *table_request*."""
        request_kwargs = dict(kwargs)
        return self._compute_and_update_table_for_request(
            self._coerce_table_request(table_request),
            cl_ctx=cl_ctx,
            queue=queue,
            builder=builder,
            **request_kwargs,
        )

    # }}}

    # {{{ load, build, and external registration internals

    def _prepare_saved_record(self, req, record, loaded_kwargs, builder, kwargs):
        """Validate SQLite metadata headers and resolve the kernel bundle."""
        if record is None:
            raise KeyError("missing table record")

        if req.dim != record["dim"] or req.q_order != record["quad_order"]:
            raise AssertionError("cache record discretization mismatch")

        stored_build_method = record["build_method"]
        if (
            stored_build_method is not None
            and stored_build_method not in _ACCEPTED_BUILD_METHODS
        ):
            raise KeyError(f"unsupported cached build_method {stored_build_method!r}")
        if builder == "identity":
            if loaded_kwargs.get("provenance_method") != "identity":
                raise KeyError("cached table was not built with identity builder")
            self._require_identity_kernel(req, kwargs)
        if builder == "duffy" and stored_build_method != _TABLE_BUILD_METHOD:
            raise KeyError("cached table was not built with duffy builder")

        kernel_bundle = self._resolve_kernel_bundle(req, kwargs, require_sumpy_kernel=False)
        payload_blob = record["payload"]
        if payload_blob is None and isinstance(record, dict):
            raise KeyError("table cache payload is corrupted")
        if not payload_blob:
            raise KeyError("table cache payload is missing")
        return kernel_bundle, payload_blob

    def _materialize_saved_table(
        self, req, record, loaded_kwargs, payload, kernel_bundle, table_dtype, kwargs
    ):
        """Construct and validate a :class:`NearFieldInteractionTable` from *payload*."""
        stored_build_method = record["build_method"]
        try:
            unsafe = _unsafe_payload_dtype(payload, table_dtype)
            if unsafe is not None:
                raise KeyError(
                    f"cached table {unsafe[0]} dtype {unsafe[1]!s} cannot be "
                    f"safely cast to {table_dtype!s}"
                )

            extra = dict(self.table_extra_kwargs)
            extra.pop("precomputed_q_points", None)
            table = NearFieldInteractionTable(
                quad_order=req.q_order,
                dim=req.dim,
                dtype=table_dtype,
                build_method=_TABLE_BUILD_METHOD,
                kernel_func=kernel_bundle.kernel_func,
                kernel_type=kernel_bundle.kernel_scale_type,
                sumpy_kernel=kernel_bundle.sumpy_kernel,
                derive_kernel_func=False,
                source_box_extent=self._source_box_extent_for_level(req.source_box_level),
                precomputed_q_points=payload["q_points"],
                **extra,
            )
            assert abs(table.source_box_extent - record["source_box_extent"]) < 1e-15
            assert req.source_box_level == record["source_box_level_stored"]

            if "data" in payload:
                table.data[:] = payload["data"]
            elif "reduced_entry_ids" in payload and "reduced_data" in payload:
                table.set_reduced_table_data(
                    payload["reduced_entry_ids"], payload["reduced_data"]
                )
            else:
                raise KeyError("payload is missing table data arrays")

            table.mode_normalizers[:] = payload["mode_normalizers"]
            table.kernel_exterior_normalizers[:] = payload["kernel_exterior_normalizers"]
            gallery_arr = np.asarray(payload["interaction_case_vecs"])
            if gallery_arr.shape != (table.n_cases, table.dim):
                raise KeyError(
                    f"cached interaction_case_vecs shape {gallery_arr.shape} "
                    f"does not match expected {(table.n_cases, table.dim)}"
                )
            table.interaction_case_vecs = [list(vec) for vec in gallery_arr]
            table.case_indices[:] = payload["case_indices"]
            table.symmetry_source_direction = (
                np.asarray(payload["symmetry_source_direction"], dtype=np.float64)
                if "symmetry_source_direction" in payload
                else None
            )
            if "table_data_is_symmetry_reduced" in payload:
                table.table_data_is_symmetry_reduced = bool(
                    payload["table_data_is_symmetry_reduced"][0]
                )
            if "build_routing" in payload:
                table.build_routing = str(payload["build_routing"][0])
            if "build_fallback_reason" in payload:
                table.build_fallback_reason = str(payload["build_fallback_reason"][0])
            if "builder_revision" in payload:
                table.builder_revision = int(payload["builder_revision"].item())
        except KeyError:
            raise
        except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as exc:
            raise KeyError("table cache payload is corrupted") from exc

        base = _coerce_sqlite_int(record["case_encoding_base"], "case_encoding_base")
        shift = _coerce_sqlite_int(record["case_encoding_shift"], "case_encoding_shift")

        def case_encode(case_vec):
            table_id = 0
            for comp in case_vec:
                table_id = table_id * base + (comp + shift)
            return int(table_id)

        table.case_encode = case_encode
        table.source_box_level = req.source_box_level
        table.case_encoding_base = base
        table.case_encoding_shift = shift
        table.build_method = (
            stored_build_method
            if stored_build_method in _ACCEPTED_BUILD_METHODS
            else _TABLE_BUILD_METHOD
        )
        table.kernel_type_cached = record["kernel_type_cached"]

        if stored_build_method != EXTERNAL_TABLE_BUILD_METHOD:
            _require_integrable_duffy_kernel(kernel_bundle.sumpy_kernel)
            if (
                _uses_screened_derivative_table(kernel_bundle.sumpy_kernel)
                and loaded_kwargs.get("screened_derivative_version") != 1
            ):
                raise KeyError("cached 2D screened derivative predates corrected build")
            if (
                _uses_tensor_component_symmetry(kernel_bundle.sumpy_kernel)
                and loaded_kwargs.get("tensor_symmetry_version") != 1
            ):
                raise KeyError(
                    "cached tensor-component table predates corrected symmetry rules; rebuild required"
                )

        if (
            "reduced_entry_ids" in payload
            and _uses_tensor_component_symmetry(kernel_bundle.sumpy_kernel)
        ):
            required_ids = table._get_invariant_entry_ids()
            if not table.has_entry_data_for_full_indices(required_ids):
                raise KeyError(
                    "cached compact tensor-component table is missing required orbit "
                    "representatives; rebuild required"
                )

        stored_checksum = loaded_kwargs.get("external_payload_checksum")
        if stored_checksum is None and stored_build_method == EXTERNAL_TABLE_BUILD_METHOD:
            raise KeyError("externally registered table is missing its payload checksum")
        if stored_checksum is not None:
            computed = _external_registration_checksum(
                payload,
                req,
                loaded_kwargs,
                {name: record[name] for name in _CHECKSUMMED_RECORD_FIELDS},
            )
            if computed != stored_checksum:
                raise KeyError("externally registered table payload failed checksum")

        req_sym_dir = _normalize_symmetry_source_direction(
            kwargs.get("symmetry_source_direction")
        )
        loaded_sym_json = loaded_kwargs.get("symmetry_source_direction_json")
        loaded_sym_dir = None
        if loaded_sym_json is not None:
            try:
                loaded_sym_dir = _normalize_symmetry_source_direction(
                    json.loads(loaded_sym_json)
                )
            except Exception as exc:
                raise KeyError("malformed symmetry_source_direction metadata") from exc
        if req_sym_dir != loaded_sym_dir:
            raise KeyError("cached symmetry_source_direction mismatch")

        req_cfg_json = self._build_config_json(kwargs)
        if req_cfg_json is not None:
            loaded_cfg_json = loaded_kwargs.get("build_config_json")
            if loaded_cfg_json != req_cfg_json:
                try:
                    loaded_cfg = self._decode_build_config(loaded_cfg_json)
                    normalized_loaded = (
                        self._build_config_json({"build_config": loaded_cfg})
                        if loaded_cfg is not None
                        else None
                    )
                except Exception:
                    normalized_loaded = None
                if normalized_loaded != req_cfg_json:
                    raise KeyError("cached build_config mismatch")

        for pname, pvalue in self._extract_kernel_parameter_values(
            kernel_bundle.sumpy_kernel, kwargs
        ).items():
            loaded_val = loaded_kwargs.get(
                f"kernel_arg:{pname}", loaded_kwargs.get(pname)
            )
            if loaded_val is None or not self._kernel_parameter_values_match(loaded_val, pvalue):
                raise KeyError(f"cached kernel parameter {pname!r} mismatch")

        req_kernel_extra = kwargs.get("kernel_extra_kwargs")
        if req_kernel_extra is not None:
            if not isinstance(req_kernel_extra, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            for kname, kval in req_kernel_extra.items():
                if kval is None:
                    continue
                loaded_val = loaded_kwargs.get(
                    f"kernel_arg:{kname}", loaded_kwargs.get(kname)
                )
                if loaded_val is None:
                    raise KeyError(f"cached kernel argument {kname!r} mismatch")
                if isinstance(kval, numbers.Number) and not isinstance(kval, bool):
                    if not self._kernel_parameter_values_match(loaded_val, kval):
                        raise KeyError(f"cached kernel argument {kname!r} mismatch")
                elif loaded_val != kval:
                    raise KeyError(f"cached kernel argument {kname!r} mismatch")

        base_knl = (
            kernel_bundle.sumpy_kernel.get_base_kernel()
            if kernel_bundle.sumpy_kernel is not None
            and hasattr(kernel_bundle.sumpy_kernel, "get_base_kernel")
            else kernel_bundle.sumpy_kernel
        )
        if isinstance(base_knl, CahnHilliardKernel):
            for ch_key in ("b", "c", "approx_at_origin"):
                req_present = ch_key in kwargs and kwargs[ch_key] is not None
                loaded_present = ch_key in loaded_kwargs and loaded_kwargs[ch_key] is not None
                if req_present != loaded_present:
                    raise KeyError(f"cached Cahn-Hilliard coefficient {ch_key!r} mismatch")
                if req_present and not self._kernel_parameter_values_match(
                    loaded_kwargs[ch_key], kwargs[ch_key]
                ):
                    raise KeyError(f"cached Cahn-Hilliard coefficient {ch_key!r} mismatch")

        for k, v in loaded_kwargs.items():
            if k not in _PAYLOAD_OWNED_ATTRIBUTES and not k.startswith("kernel_arg:"):
                setattr(table, k, v)

        _refuse_unverified_build_routing(table, req, stored_build_method)
        table.is_built = True
        return table

    def _load_saved_table_for_request(self, req, builder="auto", **kwargs):
        t_start = time.perf_counter()
        builder = _validate_builder(builder)
        record, loaded_kwargs = self._load_record_with_kwargs(req)
        t_fetch = time.perf_counter()
        kernel_bundle, payload_blob = self._prepare_saved_record(
            req, record, loaded_kwargs, builder, kwargs
        )

        table_dtype = self._resolve_table_dtype(kwargs)
        t_deser_start = time.perf_counter()
        try:
            payload = _deserialize_table_payload(payload_blob)
        except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as exc:
            raise KeyError("table cache payload is corrupted") from exc
        t_deser_end = time.perf_counter()

        table = self._materialize_saved_table(
            req,
            record,
            loaded_kwargs,
            payload,
            kernel_bundle,
            table_dtype,
            kwargs,
        )

        t_end = time.perf_counter()
        self.last_load_timings = {
            "record_fetch_s": t_fetch - t_start,
            "payload_deserialize_s": t_deser_end - t_deser_start,
            "total_s": t_end - t_start,
            "used_payload": True,
            "payload_bytes": len(payload_blob),
        }
        return table

    @staticmethod
    def _case_encoding_params(table):
        comps = [c for vec in table.interaction_case_vecs for c in vec]
        cmin, cmax = min(comps), max(comps)
        return int(cmax - cmin + 1), int(-cmin)

    def _compute_and_update_table_for_request(
        self, req, cl_ctx=None, queue=None, builder="auto", **kwargs
    ):
        if self._should_use_identity_builder(req, builder, kwargs):
            from volumential.tables.identity import build_identity_table

            identity_cfg = kwargs.get("identity_config")
            table_dtype = self._resolve_table_dtype(kwargs)
            t_build_start = time.perf_counter()
            table, certificate = build_identity_table(
                req.dim,
                req.kernel_type,
                req.q_order,
                source_box_level=req.source_box_level,
                root_extent=float(self.root_extent),
                config=identity_cfg,
            )
            t_build_end = time.perf_counter()
            base, shift = self._case_encoding_params(table)
            table.case_encoding_base = base
            table.case_encoding_shift = shift

            t_reg_start = time.perf_counter()
            self.register_external_table(
                req.dim,
                req.kernel_type,
                req.q_order,
                table,
                source_box_level=req.source_box_level,
                provenance=certificate.as_provenance(),
                dtype=table_dtype,
            )
            t_reg_end = time.perf_counter()
            if np.dtype(table.dtype) != np.dtype(table_dtype):
                table = self._load_saved_table_for_request(req, dtype=table_dtype)
            self.last_compute_timings = {
                "table_build_s": t_build_end - t_build_start,
                "payload_serialize_s": 0.0,
                "db_write_commit_s": t_reg_end - t_reg_start,
                "total_s": t_reg_end - t_build_start,
                "payload_bytes": int(
                    (self.last_register_timings or {}).get("payload_bytes", 0)
                ),
                "builder": "identity",
            }
            return table

        kernel_bundle = self._resolve_kernel_bundle(req, kwargs, require_sumpy_kernel=True)
        table_dtype = self._resolve_table_dtype(kwargs)
        table_init_kwargs = dict(self.table_extra_kwargs)
        build_kwargs = dict(kwargs)
        build_kwargs.pop("dtype", None)
        sym_dir = build_kwargs.pop("symmetry_source_direction", None)
        if sym_dir is not None:
            table_init_kwargs["symmetry_source_direction"] = sym_dir

        extent = self._source_box_extent_for_level(req.source_box_level)
        table = NearFieldInteractionTable(
            dim=req.dim,
            quad_order=req.q_order,
            dtype=table_dtype,
            kernel_func=kernel_bundle.kernel_func,
            kernel_type=kernel_bundle.kernel_scale_type,
            sumpy_kernel=kernel_bundle.sumpy_kernel,
            derive_kernel_func=False,
            build_method=_TABLE_BUILD_METHOD,
            source_box_extent=extent,
            **table_init_kwargs,
        )

        t_build_start = time.perf_counter()
        table.build_table(cl_ctx=cl_ctx, queue=queue, **build_kwargs)
        t_build_end = time.perf_counter()
        assert table.is_built

        cache_kwargs = self._kwargs_for_cache_storage(kwargs)
        if _uses_screened_derivative_table(kernel_bundle.sumpy_kernel):
            cache_kwargs["screened_derivative_version"] = 1
        if _uses_tensor_component_symmetry(kernel_bundle.sumpy_kernel):
            cache_kwargs["tensor_symmetry_version"] = 1

        if self._keeps_record_from_duffy_build(req):
            # the table is returned, not stored: the slot keeps the record
            # that automatic requests are served
            logger.info(
                "Built the table %s by Duffy quadrature without storing it: "
                "the cache keeps the slot's record, which another builder "
                "made and the automatic builder serves",
                _describe_slot(req),
            )
            payload_bytes = 0
            t_serialize_start = t_serialize_end = time.perf_counter()
            t_write_start = t_write_end = t_serialize_end
        else:
            t_serialize_start = time.perf_counter()
            payload_blob = _serialize_table_payload(table)
            t_serialize_end = time.perf_counter()
            payload_bytes = len(payload_blob)

            base, shift = self._case_encoding_params(table)
            record_values = (
                req.dim, req.kernel_type, req.q_order, req.source_box_level,
                int(table.n_q_points), int(table.quad_order), int(table.n_pairs),
                float(extent), req.source_box_level, base, shift,
                _TABLE_BUILD_METHOD, kernel_bundle.kernel_scale_type, payload_blob,
            )

            t_write_start = time.perf_counter()
            self._write_cache_entry(req, record_values, cache_kwargs)
            t_write_end = time.perf_counter()

        self.last_compute_timings = {
            "table_build_s": t_build_end - t_build_start,
            "payload_serialize_s": t_serialize_end - t_serialize_start,
            "db_write_commit_s": t_write_end - t_write_start,
            "total_s": t_write_end - t_build_start,
            "payload_bytes": payload_bytes,
            "builder": "duffy",
        }
        table.source_box_level = req.source_box_level
        table.kernel_type_cached = kernel_bundle.kernel_scale_type
        return table

    def register_external_table(
        self,
        dim,
        kernel_type,
        q_order,
        table,
        source_box_level=0,
        provenance=None,
        **kwargs,
    ):
        """Register an externally assembled table (e.g. windowed RKE) in the cache.

        Verifies discretization, extent, dtype safety, and finiteness of all
        numerical arrays, then stores the compact payload with a SHA-256 content
        and identity checksum.
        """
        if self._read_only:
            raise RuntimeError("register_external_table is not supported in read-only mode")
        req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)

        if not isinstance(table, NearFieldInteractionTable):
            raise TypeError("register_external_table requires a NearFieldInteractionTable")
        if not bool(getattr(table, "is_built", False)):
            raise ValueError("cannot register a table that is not built")
        if int(table.dim) != req.dim or int(table.quad_order) != req.q_order:
            raise ValueError("table discretization does not match request")

        expected_extent = self._source_box_extent_for_level(req.source_box_level)
        if not abs(float(table.source_box_extent) - expected_extent) < 1e-13 * max(
            1.0, expected_extent
        ):
            raise ValueError(
                f"table source_box_extent {float(table.source_box_extent):g} "
                f"does not match expected {expected_extent:g}"
            )
        expected_nq = req.q_order**req.dim
        if int(table.n_q_points) != expected_nq or int(table.n_pairs) != expected_nq**2:
            raise ValueError("table mode/pair counts do not match request")
        gallery_arr = np.asarray(table.interaction_case_vecs)
        if gallery_arr.shape != (int(table.n_cases), req.dim):
            raise ValueError(
                f"table interaction_case_vecs shape {gallery_arr.shape} "
                f"does not match expected {(int(table.n_cases), req.dim)}"
            )

        kernel_bundle = self._resolve_kernel_bundle(req, kwargs, require_sumpy_kernel=False)
        self._extract_kernel_parameter_values(kernel_bundle.sumpy_kernel, kwargs)

        table_dtype = self._resolve_table_dtype(kwargs)
        t0 = time.perf_counter()
        payload = _build_table_payload_dict(table)
        unsafe = _unsafe_payload_dtype(payload, table_dtype)
        if unsafe is not None:
            raise ValueError(
                f"table {unsafe[0]} dtype {unsafe[1]!s} cannot be safely represented "
                f"by manager dtype {table_dtype!r}"
            )
        _, values = _payload_checksum_arrays(payload)
        if np.asarray(values).size == 0:
            raise ValueError("cannot register a table with no entry data")
        for name in sorted(payload):
            arr = np.asarray(payload[name])
            if arr.dtype.kind in "fc" and not np.all(np.isfinite(arr)):
                raise ValueError(f"cannot register a table with non-finite values in '{name}'")
        payload_blob = _serialize_table_payload(table, _payload=payload)

        base, shift = self._case_encoding_params(table)
        record_values = (
            req.dim, req.kernel_type, req.q_order, req.source_box_level,
            int(table.n_q_points), int(table.quad_order), int(table.n_pairs),
            float(expected_extent), req.source_box_level, base, shift,
            EXTERNAL_TABLE_BUILD_METHOD, kernel_bundle.kernel_scale_type, payload_blob,
        )
        cache_kwargs = self._kwargs_for_cache_storage(kwargs)
        cache_kwargs.setdefault("table_provenance", "external_assembly")
        if provenance is not None:
            if not isinstance(provenance, dict):
                raise TypeError("provenance must be a dict of scalars")
            for k, v in provenance.items():
                if v is not None:
                    _serialize_scalar(v)
                    cache_kwargs[f"provenance_{k}"] = v

        cache_kwargs["external_payload_checksum"] = _external_registration_checksum(
            payload,
            req,
            cache_kwargs,
            {
                "n_q_points": int(table.n_q_points),
                "quad_order": int(table.quad_order),
                "n_pairs": int(table.n_pairs),
                "source_box_extent": float(expected_extent),
                "case_encoding_base": base,
                "case_encoding_shift": shift,
                "build_method": EXTERNAL_TABLE_BUILD_METHOD,
                "kernel_type_cached": kernel_bundle.kernel_scale_type,
            },
        )
        self._write_cache_entry(req, record_values, cache_kwargs)
        self.last_register_timings = {
            "total_s": time.perf_counter() - t0,
            "payload_bytes": len(payload_blob),
        }
        return req

    # }}}
