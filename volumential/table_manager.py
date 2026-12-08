__copyright__ = "Copyright (C) 2017 - 2018 Xiaoyu Wei"

__doc__ = """Near-field interaction tables and the manager that owns them.

Tables are stored in SQLite format and managed through
:class:`NearFieldInteractionTableManager`, which resolves a
:class:`TableRequest` -- a :class:`KernelSpec` plus a
:class:`TableDiscretization` -- to a table that is built, loaded from the
database, or reconstructed from a symmetry-reduced one.
"""

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import logging
import json
import os
import re
import sqlite3
import time
import zipfile
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
from io import BytesIO
from urllib.parse import quote

import numpy as np

from sumpy.kernel import ExpressionKernel

import volumential as vm
from volumential.nearfield_potential_table import (
    DUFFY_NO_FALLBACK_ENV_VAR,
    DuffyBuildConfig,
    NearFieldInteractionTable,
    _duffy_fallback_is_disabled,
    _real_points,
    _require_integrable_duffy_kernel,
)


logger = logging.getLogger(__name__)


_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


TABLE_CACHE_SCHEMA_VERSION = "2.1.0"
TABLE_CACHE_MIN_READABLE_SCHEMA_VERSION = TABLE_CACHE_SCHEMA_VERSION
_LEGACY_CACHE_BLOB_COLUMNS = {
    "q_points",
    "data",
    "mode_normalizers",
    "kernel_exterior_normalizers",
    "interaction_case_vecs",
    "case_indices",
}
_LEGACY_UNVERSIONED_SCHEMA_VERSION = "1.0.0"
_TABLE_BUILD_METHOD = "DuffyRadial"

# Build-method label recorded for tables that were assembled outside the
# manager (e.g. windowed RKE offline assembly) and registered through
# :meth:`NearFieldInteractionTableManager.register_external_table`.  The
# label keeps the provenance honest: a registered table is not a DuffyRadial
# build, but it loads through the standard cache path exactly like one.
#: ``build_method`` recorded for a table handed to the manager from
#: outside its own builders (see
#: :meth:`NearFieldInteractionTableManager.register_external_table`).
EXTERNAL_TABLE_BUILD_METHOD = "ExternalAssembly"

#: Table attributes that the serialized payload owns.  A cache kwarg of the
#: same name must not overwrite them on load: they are provenance the
#: builder recorded, not a request the caller made.
_PAYLOAD_OWNED_ATTRIBUTES = frozenset({
    "build_routing",
    "build_fallback_reason",
    "builder_revision",
})
_ACCEPTED_BUILD_METHODS = (_TABLE_BUILD_METHOD, EXTERNAL_TABLE_BUILD_METHOD)


@dataclass(frozen=True)
class KernelSpec:
    """What a table is a table *of*: a dimension and a kernel type name."""

    dim: int
    kernel_type: str

    @classmethod
    def from_args(cls, dim, kernel_type):
        """Build a :class:`KernelSpec`, coercing and validating *dim*."""
        dim = int(dim)
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")

        return cls(dim=dim, kernel_type=kernel_type)


@dataclass(frozen=True)
class TableDiscretization:
    """How a table is discretized: quadrature order and source box level.

    The level is what fixes the source box extent, and therefore the scale a
    cached table is valid at; see the table-build routing page of the
    documentation.
    """

    q_order: int
    source_box_level: int = 0

    @classmethod
    def from_args(cls, q_order, source_box_level=0):
        """Build a :class:`TableDiscretization`, coercing and validating both."""
        q_order = int(q_order)
        if q_order < 1:
            raise ValueError(f"q_order must be >= 1, got {q_order}")

        source_box_level = int(source_box_level)
        if source_box_level < 0:
            raise ValueError(f"source_box_level must be >= 0, got {source_box_level}")

        return cls(
            q_order=q_order,
            source_box_level=source_box_level,
        )


@dataclass(frozen=True)
class TableRequest:
    """One table's identity: a :class:`KernelSpec` and a
    :class:`TableDiscretization`.

    This is the key the manager looks a table up by, builds it under, and
    stores it against, so the properties below are read far more often than
    the two nested records.
    """

    kernel: KernelSpec
    discretization: TableDiscretization

    @classmethod
    def from_args(cls, dim, kernel_type, q_order, source_box_level=0):
        """Build a :class:`TableRequest` from the four scalar fields."""
        return cls(
            kernel=KernelSpec.from_args(dim=dim, kernel_type=kernel_type),
            discretization=TableDiscretization.from_args(
                q_order=q_order,
                source_box_level=source_box_level,
            ),
        )

    @property
    def dim(self):
        """Shorthand for ``self.kernel.dim``."""
        return self.kernel.dim

    @property
    def kernel_type(self):
        """Shorthand for ``self.kernel.kernel_type``."""
        return self.kernel.kernel_type

    @property
    def q_order(self):
        """Shorthand for ``self.discretization.q_order``."""
        return self.discretization.q_order

    @property
    def source_box_level(self):
        """Shorthand for ``self.discretization.source_box_level``."""
        return self.discretization.source_box_level


@dataclass(frozen=True)
class TableKernelBundle:
    """The three kernel objects a table build needs, resolved together.

    ``sumpy_kernel`` is the symbolic kernel the request resolved to (``None``
    when the kernel type has no sumpy form), ``kernel_func`` the plain
    callable :func:`~volumential.nearfield_potential_table.sumpy_kernel_to_lambda`
    derived from it for the quadrature, and ``kernel_scale_type`` the scaling
    rule lookups apply when they move an entry from the template box to a real
    one.
    """

    kernel_func: object
    kernel_scale_type: object
    sumpy_kernel: object


def _parse_semver(version_text, what="version"):
    if not isinstance(version_text, str):
        raise ValueError(f"Invalid {what}: expected string, got {type(version_text)!r}")

    match = re.match(r"^(\d+)\.(\d+)\.(\d+)$", version_text)
    if match is None:
        raise ValueError(
            f"Invalid {what} {version_text!r}: expected semantic version MAJOR.MINOR.PATCH"
        )

    return tuple(int(part) for part in match.groups())


def _quote_sqlite_path(path):
    return "file:{}".format(quote(str(path), safe="/"))


def _sqlite_uri(path, mode):
    return "{}?mode={}".format(_quote_sqlite_path(path), mode)


def _serialize_array(array):
    with BytesIO() as f:
        np.save(f, np.array(array), allow_pickle=False)
        return f.getvalue()


def _deserialize_array(blob):
    with BytesIO(blob) as f:
        return np.load(f, allow_pickle=False)


def _serialize_table_payload(table):
    table_data_is_symmetry_reduced = bool(
        getattr(table, "table_data_is_symmetry_reduced", False)
    )

    payload = {
        "q_points": np.array(table.q_points),
        "mode_normalizers": np.array(table.mode_normalizers),
        "kernel_exterior_normalizers": np.array(table.kernel_exterior_normalizers),
        "interaction_case_vecs": np.array(table.interaction_case_vecs),
        "case_indices": np.array(table.case_indices),
        "table_data_is_symmetry_reduced": np.array(
            [int(table_data_is_symmetry_reduced)],
            dtype=np.int8,
        ),
    }

    symmetry_source_direction = getattr(table, "symmetry_source_direction", None)
    if symmetry_source_direction is not None:
        payload["symmetry_source_direction"] = np.array(
            symmetry_source_direction, dtype=np.float64
        )

    # Which DuffyRadial builder produced the data, so a cached table still
    # answers "was this a batched build or a scalar fallback?".  Stored as
    # one-element unicode arrays (npz-safe without pickle); both keys are
    # absent from payloads written before the routing was recorded, and the
    # loader treats absence as unknown.
    build_routing = getattr(table, "build_routing", None)
    if build_routing is not None:
        payload["build_routing"] = np.array([str(build_routing)])
    build_fallback_reason = getattr(table, "build_fallback_reason", None)
    if build_fallback_reason is not None:
        payload["build_fallback_reason"] = np.array([str(build_fallback_reason)])
    # The revision of the builder, so the loader can tell which builder
    # fixes a cached table predates (_stale_complex_2d_scalar_build,
    # _stale_tanh_sinh_node_set_build).
    # Absent from payloads written before it was recorded.
    builder_revision = getattr(table, "builder_revision", None)
    if builder_revision is not None:
        payload["builder_revision"] = np.array(
            [int(builder_revision)], dtype=np.int64
        )

    if table_data_is_symmetry_reduced:
        if hasattr(table, "get_reduced_table_data"):
            reduced_entry_ids, reduced_data = table.get_reduced_table_data()
            reduced_entry_ids = np.asarray(reduced_entry_ids, dtype=np.int64)
            reduced_data = np.asarray(reduced_data)
        else:
            data = np.array(table.data)
            reduced_entry_ids = np.flatnonzero(np.isfinite(data)).astype(np.int64)
            reduced_data = data[reduced_entry_ids]
        payload["reduced_entry_ids"] = reduced_entry_ids
        payload["reduced_data"] = reduced_data
    else:
        data = np.array(table.data)
        payload["data"] = data

    with BytesIO() as f:
        np.savez(f, **payload)
        return f.getvalue()


def _deserialize_table_payload(blob):
    with BytesIO(blob) as f:
        with np.load(f, allow_pickle=False) as payload:
            return {name: payload[name] for name in payload.files}


class UnverifiedBuildRoutingError(RuntimeError):
    """A cached table's recorded build routing is refused by strict mode."""


def _request_identity(table_request):
    """The fields that name a cache slot, for messages about its table."""
    return (
        f"dim={table_request.dim} kernel={table_request.kernel_type} "
        f"q_order={table_request.q_order} "
        f"source_box_level={table_request.source_box_level}"
    )


def _refuse_unverified_build_routing(table, table_request, build_method=None):
    """Refuse a cached table whose routing strict mode would not have produced.

    ``VOLUMENTIAL_DUFFY_NO_FALLBACK`` turns the batched-to-scalar Duffy
    fallback into a build-time error, but a *cached* table skips the builder
    entirely.  Without this check a strict campaign that had already warmed
    its cache would load and use exactly the differently converged
    scalar-fallback data the switch exists to refuse -- and, because the
    routing is faithfully restored from the payload, would even report it
    correctly while doing so.

    ``unknown`` (a payload written before the routing was recorded) is
    refused too: strict mode's contract is that every table in the campaign
    has a verified provenance, and an unrecorded Duffy build cannot be
    vouched for.  Both cases name the remedy, since the operator's options --
    rebuild, or accept the table by unsetting the switch -- are a judgement
    call and not ours to make silently.

    An :data:`EXTERNAL_TABLE_BUILD_METHOD` record is exempt, and this is not
    a loophole.  The switch governs one specific substitution: a batched
    DuffyRadial build silently becoming a scalar one.  An externally
    assembled table was not produced by DuffyRadial at all, which is exactly
    why the assemblers clear ``build_routing``; its provenance is carried by
    ``build_method``, ``provenance_kind`` and the payload checksum the load
    path already verifies, not by a routing field that does not apply.
    Without the exemption strict mode would reject every windowed RKE
    assembly on reload, which is the documented ``--include-windowed``
    campaign flow.
    """
    if not _duffy_fallback_is_disabled():
        return

    if build_method == EXTERNAL_TABLE_BUILD_METHOD:
        return

    import volumential.opcounters as opcounters

    from volumential.nearfield_potential_table import DUFFY_BUILD_ROUTINGS

    routing = opcounters.direct_build_routing(table)
    # Anything outside the recognized set is corrupt provenance, not
    # verified provenance: a damaged payload whose routing reads
    # "scalar-fallbac" says nothing about which builder ran, so strict
    # mode must not accept it as a batched build.
    recognized = routing in DUFFY_BUILD_ROUTINGS
    if recognized and routing != "scalar-fallback":
        return

    identity = _request_identity(table_request)
    if routing == "scalar-fallback":
        reason = opcounters.direct_build_fallback_reason(table)
        detail = (
            "was produced by the scalar Duffy fallback"
            + (f" ({reason})" if reason else "")
        )
    elif routing == "unknown":
        detail = (
            "records no build routing (its payload predates routing "
            "recording), so it cannot be shown to be a batched build"
        )
    else:
        detail = (
            f"records the unrecognized build routing {routing!r} (expected "
            "one of " + ", ".join(DUFFY_BUILD_ROUTINGS) + "), so its "
            "provenance is damaged and it cannot be shown to be a batched "
            "build"
        )

    raise UnverifiedBuildRoutingError(
        f"cached near-field table [{identity}] {detail}, and "
        f"{DUFFY_NO_FALLBACK_ENV_VAR} is set. Rebuild it with "
        "force_recompute=True (which will fail loudly if the batched build "
        f"still cannot run), or unset {DUFFY_NO_FALLBACK_ENV_VAR} to accept "
        "the cached data."
    )


#: The first :data:`~volumential.nearfield_potential_table.DUFFY_BUILDER_REVISION`
#: whose 2D scalar rule keeps complex values.
_COMPLEX_2D_SCALAR_FIX_REVISION = 1


def _stale_complex_2d_scalar_build(
        table, table_request, build_method, payload, sumpy_kernel):
    """Why a cached table is a 2D scalar build of a complex kernel from
    before the fix of #180, or *None* when it is not one.

    Before builder revision 1 the 2D scalar DuffyRadial rule cast every
    integrand value to ``float``, so a table it built holds the real part of
    the right table: as real entries in a real table, or as entries with an
    imaginary part of exactly zero in a complex one.  The payload loads
    cleanly, and the routing alone does not date the build.  Nor does the
    payload's dtype say which manager will read it: the cache key does not
    hold the dtype, and a complex manager reads a real payload as complex
    entries with a zero imaginary part.  The loader reads such a table as a
    cache miss, which ``get_table`` rebuilds, when all of these hold:

    - it is a DuffyRadial table of dimension 2: an external assembly never
      went through the rule, and the 3D rule always kept complex values;
    - it records no builder revision, or one older than the fix;
    - its routing is not ``batched``, the one builder never affected; an
      ``unknown`` or unrecognized routing cannot be shown to be batched;
    - its entries are real, or complex with every imaginary part zero, which
      is what the cast leaves, so a table with any nonzero imaginary part
      was not built by the old rule;
    - its kernel can be complex valued: the cast loses nothing for a kernel
      whose ``is_complex_valued`` is false, and a load without a sumpy
      kernel, or with one that does not say, cannot tell.

    2D Yukawa meets all five, since sumpy reports it as complex valued and
    its imaginary part is zero in fact, so a Yukawa table cached before the
    fix is rebuilt once too: nothing in the cache tells it apart from a
    Helmholtz table that lost its imaginary part.  The rebuilt table records
    the revision and loads from then on.  A real manager cannot rebuild a
    table of a kernel whose imaginary part is not negligible, such as 2D
    Helmholtz: the scalar builder now refuses one, as the batched builder
    always did, so ``get_table`` raises where it used to serve the real
    part.
    """
    if build_method == EXTERNAL_TABLE_BUILD_METHOD or table_request.dim != 2:
        return None

    revision = getattr(table, "builder_revision", None)
    if revision is not None and revision >= _COMPLEX_2D_SCALAR_FIX_REVISION:
        return None

    from volumential import opcounters

    routing = opcounters.direct_build_routing(table)
    if routing == "batched":
        return None

    values = np.asarray(_payload_checksum_arrays(payload)[1])
    if np.iscomplexobj(values) and np.any(values.imag):
        return None

    # None when there is no kernel or it does not say: possibly complex
    complex_valued = getattr(sumpy_kernel, "is_complex_valued", None)
    if complex_valued is not None and not complex_valued:
        return None

    kernel_note = (
        "" if sumpy_kernel is not None
        else " (no sumpy kernel was given to say whether it is real valued; "
        "pass sumpy_knl)"
    )
    return (
        f"cached near-field table [{_request_identity(table_request)}] may "
        "hold only the real part of the table of a kernel that can be "
        f"complex valued{kernel_note}: its routing is {routing!r} and it "
        "records no builder revision of "
        f"{_COMPLEX_2D_SCALAR_FIX_REVISION} or later, so it predates the fix "
        "that keeps complex values on the 2D scalar DuffyRadial path; "
        "discarding the cached data"
    )


#: The first :data:`~volumential.nearfield_potential_table.DUFFY_BUILDER_REVISION`
#: whose ``"tanh-sinh"`` node set is the whole rule of its level.
_TANH_SINH_NODE_SET_FIX_REVISION = 2

#: Builder routings that never used the radial node set in 2D: the 2D scalar
#: rule integrates ``"tanh-sinh"`` with ``mpmath.quadts``.
_SCALAR_ROUTINGS = frozenset({"scalar", "scalar-adaptive", "scalar-fallback"})


def _cached_radial_rule(loaded_kwargs):
    """The radial rule a cached DuffyRadial table was built with.

    The manager stores a build's :class:`DuffyBuildConfig` as JSON among the
    cache kwargs, and a build without one used the default rule.  A row
    written while the manager still took the Duffy knobs one by one holds
    the rule as a ``radial_rule`` kwarg of its own.  The manager writes the
    same JSON under two keys, so when one copy cannot be read the other is
    tried.  *None* when the row stores a build config and neither copy can
    be read.
    """
    stored = [
        loaded_kwargs[key]
        for key in ("build_config_json", "build_config_fingerprint")
        if loaded_kwargs.get(key) is not None
    ]
    for text in stored:
        try:
            decoded = json.loads(text)
        except (TypeError, ValueError):
            continue
        if not isinstance(decoded, dict):
            continue
        return str(decoded.get("radial_rule", DuffyBuildConfig.radial_rule))
    if stored:
        return None

    legacy_rule = loaded_kwargs.get("radial_rule")
    if legacy_rule is not None:
        return str(legacy_rule)
    return DuffyBuildConfig.radial_rule


def _stale_tanh_sinh_node_set_build(
        table, table_request, build_method, loaded_kwargs):
    """Why a cached table was built from the ``"tanh-sinh"`` node set before
    builder revision 2 fixed it, or *None* when it was not.

    Before revision 2 the node set of the ``"tanh-sinh"`` radial rule held
    only the nodes its level adds to the level below, with weights that left
    out the step, so they summed to ``2**(level - 1)`` instead of 1 and every
    entry built from them is wrong.  The batched builder takes its radial
    nodes from that node set in every dimension, and so does the scalar
    builder in 1D and 3D; the 2D scalar builder integrates ``"tanh-sinh"``
    with ``mpmath.quadts`` and was right.  The loader reads a cached table
    as a cache miss, which ``get_table`` rebuilds, when all of these hold:

    - it is a DuffyRadial table: an external assembly never went through
      the rule;
    - its build config names the ``"tanh-sinh"`` radial rule;
    - it records no builder revision, or one older than the fix;
    - it is not a 2D table whose routing is a scalar one (``scalar``,
      ``scalar-adaptive`` or ``scalar-fallback``); a 2D table whose routing
      is ``unknown`` or unrecognized cannot be shown to be one.

    Every other table, ``"tanh-sinh-fast"`` ones above all, loads as before.
    """
    if build_method == EXTERNAL_TABLE_BUILD_METHOD:
        return None

    if _cached_radial_rule(loaded_kwargs) != "tanh-sinh":
        return None

    revision = getattr(table, "builder_revision", None)
    if revision is not None and revision >= _TANH_SINH_NODE_SET_FIX_REVISION:
        return None

    from volumential import opcounters

    routing = opcounters.direct_build_routing(table)
    if table_request.dim == 2 and routing in _SCALAR_ROUTINGS:
        return None

    return (
        f"cached near-field table [{_request_identity(table_request)}] may "
        "hold entries built from the old node set of the 'tanh-sinh' radial "
        "rule, whose weights left out the step: its build config names that "
        f"rule, its routing is {routing!r} in dimension {table_request.dim}, "
        "and it records no builder revision of "
        f"{_TANH_SINH_NODE_SET_FIX_REVISION} or later; discarding the cached "
        "data"
    )


def _external_payload_checksum(payload):
    """Checksum over the *whole* numerical payload of an externally
    registered table (PR #131 discipline: cached numerical evidence carries
    a content checksum, not just a key).

    Every array, not only the entry identities and values: ``q_points``,
    ``interaction_case_vecs``, ``case_indices`` and the two normalizer
    arrays decide which interaction case and which basis geometry the
    evaluator reads an entry under, so a same-shape corruption in any of
    them silently produces wrong potentials from data whose entries are
    intact.  Keys are hashed in sorted order with their dtype and shape,
    so a renamed, added or dropped array changes the digest too.

    The payload is written and read back through ``np.savez`` with
    ``allow_pickle=False``, so every value here is a plain non-object
    ndarray and ``tobytes()`` is a faithful, reproducible encoding.
    """
    import hashlib

    digest = hashlib.sha256()
    for key in sorted(payload):
        array = np.ascontiguousarray(np.asarray(payload[key]))
        digest.update(str(key).encode("utf-8") + b"\0")
        digest.update(str(array.dtype.str).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


#: Cache-kwarg keys the registration digest cannot cover: the digest is
#: stored under this name, so hashing it would be self-referential.
_CHECKSUM_EXCLUDED_KWARGS = frozenset({"external_payload_checksum"})


#: Record columns the registration digest binds the payload to.  The
#: case encoding is the load-bearing pair: the loader rebuilds
#: ``table.case_encode`` from ``case_encoding_base`` and
#: ``case_encoding_shift``, and symmetry-reduced reconstruction maps
#: interaction cases through it, so an in-range mutation there
#: reconstructs entries from the wrong cases.  The shape and extent
#: columns ride along for the same reason.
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


def _external_identity_checksum(table_request, cache_kwargs, record_fields):
    """Digest of the identity an external payload is registered *under*.

    The payload digest alone protects the numbers; it says nothing about
    which request they answer.  The kernel parameters (``lam``, a
    Helmholtz ``k``, ...) live in ``nearfield_cache_kwargs``, and the case
    encoding lives in the record columns -- both outside the payload, and
    the loader compares the parameters against the *request*: corrupt a
    stored ``lam`` from A to B and a request for B matches, the payload
    still verifies, and the table assembled for A is evaluated as B.

    Hashed in the canonical ``(value_type, value_text)`` form the values
    are stored in, so the digest computed here at registration and the one
    recomputed from the stored row at load are identical by construction
    -- ``repr`` round-trips a float64, and the int, bool, str and complex
    forms round-trip exactly too.

    Values ``_store_record_kwargs`` would not store are skipped exactly as
    it skips them: ``None``, and anything ``_serialize_scalar`` refuses.
    A caller may legitimately pass a reconstruction-only object such as a
    ``sumpy_knl`` kernel among the cache kwargs; it never reaches the
    table, so it must not reach the digest either.
    """
    import hashlib

    digest = hashlib.sha256()
    for label, value in (
        ("dim", table_request.dim),
        ("kernel_type", table_request.kernel_type),
        ("q_order", table_request.q_order),
        ("source_box_level", table_request.source_box_level),
    ):
        digest.update(f"{label}\0{value}\0".encode())

    for name in _CHECKSUMMED_RECORD_FIELDS:
        value = record_fields[name]
        if value is None:
            digest.update(f"{name}\0none\0\0".encode())
            continue
        value_type, value_text = _serialize_scalar(value)
        digest.update(f"{name}\0{value_type}\0{value_text!s}\0".encode())

    for key in sorted(cache_kwargs):
        if key in _CHECKSUM_EXCLUDED_KWARGS:
            continue
        value = cache_kwargs[key]
        if value is None:
            continue
        try:
            value_type, value_text = _serialize_scalar(value)
        except TypeError:
            # not storable, so the loader never sees it: the digest must
            # not depend on it either
            continue
        digest.update(f"{key}\0{value_type}\0{value_text!s}\0".encode())
    return digest.hexdigest()


def _external_registration_checksum(
        payload, table_request, cache_kwargs, record_fields):
    """The stored ``external_payload_checksum``: the payload digest bound
    to the identity it was registered under."""
    return (
        f"{_external_payload_checksum(payload)}"
        f":{_external_identity_checksum(table_request, cache_kwargs, record_fields)}"
    )


#: Payload arrays the loader assigns into ``dtype``-constrained table
#: buffers.  The entry values are handled through
#: :func:`_payload_checksum_arrays`, since they live under one of two
#: layout-dependent names.
_DTYPE_CONSTRAINED_PAYLOAD_ARRAYS = (
    "mode_normalizers",
    "kernel_exterior_normalizers",
)


def _unsafe_payload_dtype(payload, dtype):
    """The first payload array that ``dtype`` cannot represent, or None.

    Every one of these is assigned element-wise into a buffer allocated at
    the table's ``dtype``, so a wider or complex array is cast on the way
    in -- discarding the imaginary part behind a ``ComplexWarning``
    nobody reads -- and the reloaded table then evaluates differently from
    the registered one.
    """
    candidates = [("entry data", _payload_checksum_arrays(payload)[1])]
    candidates += [
        (name, payload[name])
        for name in _DTYPE_CONSTRAINED_PAYLOAD_ARRAYS
        if name in payload
    ]
    for name, array in candidates:
        array_dtype = np.asarray(array).dtype
        if not np.can_cast(array_dtype, dtype, casting="safe"):
            return name, array_dtype
    return None


def _payload_checksum_arrays(payload):
    """``(entry_ids, values)`` arrays of a deserialized payload, whichever
    of the two data layouts it uses.

    The checksum hashes the whole payload; this picks out the entry values
    for the emptiness and finiteness checks at registration.
    """
    if "reduced_entry_ids" in payload and "reduced_data" in payload:
        return payload["reduced_entry_ids"], payload["reduced_data"]
    if "data" in payload:
        data = np.asarray(payload["data"])
        return np.arange(len(data), dtype=np.int64), data
    raise KeyError("payload is missing table data arrays")


def _to_stable_jsonable(value):
    if isinstance(value, np.generic):
        return _to_stable_jsonable(value.item())

    if isinstance(value, np.ndarray):
        return _to_stable_jsonable(value.tolist())

    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    if is_dataclass(value) and not isinstance(value, type):
        return _to_stable_jsonable(
            {name: getattr(value, name) for name in value.__dataclass_fields__}
        )

    if isinstance(value, (list, tuple)):
        return [_to_stable_jsonable(item) for item in value]

    if isinstance(value, dict):
        return {
            str(key): _to_stable_jsonable(val)
            for key, val in sorted(value.items(), key=lambda item: str(item[0]))
        }

    raise TypeError(f"unsupported value type for stable serialization: {type(value)!r}")


def _normalize_symmetry_source_direction(value):
    if value is None:
        return None

    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 0:
        return None
    return tuple(float(v) for v in arr.tolist())


def _serialize_scalar(value):
    if isinstance(value, (bool, np.bool_)):
        return "bool", int(value)

    if isinstance(value, (int, np.integer)):
        return "int", int(value)

    if isinstance(value, (float, np.floating)):
        return "float", repr(float(value))

    if isinstance(value, (complex, np.complexfloating)):
        return "complex", repr(complex(value))

    if isinstance(value, str):
        return "str", value

    raise TypeError(f"Unsupported value type: {type(value)!r}")


def _deserialize_scalar(ty, value):
    if ty == "bool":
        return bool(int(value))

    if ty == "int":
        return int(value)

    if ty == "float":
        return float(value)

    if ty == "complex":
        return complex(value)

    if ty == "str":
        return str(value)

    raise ValueError("Unsupported serialized value type: %s" % ty)


def _coerce_sqlite_int(value, field_name):
    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, str):
        return int(value)

    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)

        # Legacy rows could contain numpy scalar bytes if sqlite adapters
        # treated numpy integers as blobs.
        if len(raw) == 4:
            return int(np.frombuffer(raw, dtype=np.int32)[0])

        if len(raw) == 8:
            return int(np.frombuffer(raw, dtype=np.int64)[0])

        return int(raw.decode("ascii"))

    raise TypeError(f"unsupported integer value for {field_name}: {type(value)!r}")


def _looks_like_hdf5_file(path):
    try:
        with open(path, "rb") as f:
            return f.read(len(_HDF5_SIGNATURE)) == _HDF5_SIGNATURE
    except OSError:
        return False


def _backup_cache_file(path):
    if not os.path.exists(path):
        return None

    backup_path = f"{path}.bak"
    suffix = 1
    while os.path.exists(backup_path):
        backup_path = f"{path}.bak.{suffix}"
        suffix += 1

    os.replace(path, backup_path)

    for sidecar_suffix in ("-wal", "-shm"):
        sidecar = f"{path}{sidecar_suffix}"
        if os.path.exists(sidecar):
            os.replace(sidecar, f"{backup_path}{sidecar_suffix}")

    return backup_path


# {{{ constant sumpy kernel


class ConstantKernel(ExpressionKernel):
    """The kernel that is identically one, as a :mod:`sumpy` expression kernel.

    Tabulating it gives the plain volume integral of the density over each
    near-field case, which is what the scale-adjustment and normalizer paths
    are checked against.
    """

    init_arg_names = ("dim",)

    def __init__(self, dim=None):

        expr = 1
        scaling = 1

        super().__init__(dim, expression=expr, global_scaling_const=scaling)

    has_efficient_scale_adjustment = True

    @property
    def is_complex_valued(self):
        """``False``: the constant kernel is real."""
        return False

    def adjust_for_kernel_scaling(self, expr, rscale, nderivatives):
        """Divide *expr* by *rscale*.

        The :mod:`sumpy` hook that rescales a term for a box of radius
        *rscale*; ``has_efficient_scale_adjustment`` above is what advertises
        that this kernel implements it.
        """
        return expr / rscale

    def __getinitargs__(self):
        return (self.dim,)

    def __repr__(self):
        return "CstKnl%dD" % self.dim

    mapper_method = "map_expression_kernel"


# }}} End constant sumpy kernel


# {{{ cahn-hilliard sumpy kernels


def _extract_cahn_hilliard_coefficients(kwargs, where):
    has_b = "b" in kwargs
    has_c = "c" in kwargs
    has_approx = "approx_at_origin" in kwargs

    if has_b != has_c:
        raise TypeError(f"{where}: Cahn-Hilliard requires both b and c together")

    if has_approx and not (has_b and has_c):
        raise TypeError(
            f"{where}: Cahn-Hilliard requires both b and c when approx_at_origin "
            "is specified"
        )

    if not (has_b and has_c):
        return None

    if kwargs.get("approx_at_origin", False):
        raise TypeError(
            f"{where}: approx_at_origin is unsupported for sumpy Cahn-Hilliard kernels"
        )

    b = kwargs["b"]
    c = kwargs["c"]
    if isinstance(b, np.generic):
        b = b.item()
    if isinstance(c, np.generic):
        c = c.item()

    if not np.isscalar(b) or not np.isscalar(c):
        raise TypeError(f"{where}: Cahn-Hilliard coefficients must be scalars")

    if isinstance(b, (bytes, bytearray, memoryview)) or isinstance(
        c, (bytes, bytearray, memoryview)
    ):
        raise TypeError(f"{where}: Cahn-Hilliard coefficients must be numeric scalars")

    try:
        b = complex(b)
        c = complex(c)
    except Exception as exc:
        raise TypeError(
            f"{where}: failed to parse Cahn-Hilliard coefficients b/c as scalars"
        ) from exc

    return b, c


def _compute_cahn_hilliard_lambdas(b, c):
    roots = np.roots(np.array([1.0, -b, c], dtype=np.complex128))
    lambdas = [np.lib.scimath.sqrt(root) for root in roots]
    lambdas.sort(key=abs, reverse=True)

    lam1, lam2 = lambdas
    if abs(lam1**2 - lam2**2) < 1e-15:
        raise ValueError(
            "degenerate Cahn-Hilliard coefficients: expected distinct roots"
        )

    return lam1, lam2


class CahnHilliardKernel(ExpressionKernel):
    r"""The 2D Cahn-Hilliard kernel as a :mod:`sumpy` expression kernel.

    With :math:`\lambda_1^2` and :math:`\lambda_2^2` the two roots of
    :math:`\lambda^2 - b\lambda + c`, the kernel is

    .. math::

        -\frac{1}{2\pi(\lambda_1^2 - \lambda_2^2)}
        \bigl( K_0(\lambda_1 r) - K_0(\lambda_2 r) \bigr),

    written in the Hankel form :math:`K_0(z) = \tfrac{\pi}{2}
    \mathrm{i}\, H^{(1)}_0(\mathrm{i}z)` that sumpy's Bessel callables
    provide.

    The constructor rejects near-degenerate coefficients, and the test is an
    absolute one: :math:`\lvert \lambda_1^2 - \lambda_2^2 \rvert < 10^{-15}`
    raises, which catches coincident roots and also genuinely distinct roots
    whose separation is that small in absolute terms -- at coefficient scales
    near :math:`10^{-16}`, say, where no pair of distinct roots passes.
    """

    init_arg_names = ("dim", "b", "c")
    _apply_laplacian = False

    def __init__(self, dim: int | None = None, b: complex = 0j, c: complex = 0j):
        if dim != 2:
            raise NotImplementedError(
                f"Cahn-Hilliard sumpy kernel only supports dim=2 (got {dim})"
            )

        from pymbolic import var
        from pymbolic.primitives import make_sym_vector
        from sumpy.symbolic import pymbolic_real_norm_2

        lam1, lam2 = _compute_cahn_hilliard_lambdas(b, c)
        denom = lam1**2 - lam2**2

        r = pymbolic_real_norm_2(make_sym_vector("d", dim))
        term1 = var("hankel_1")(0, var("I") * lam1 * r)
        term2 = var("hankel_1")(0, var("I") * lam2 * r)
        # Each modified Helmholtz Green function has the same delta term;
        # they cancel in the difference when taking the Laplacian.
        expr = lam1**2 * term1 - lam2**2 * term2 if self._apply_laplacian else term1 - term2
        # Sumpy emits the global scaling as a standalone Loopy temporary.
        # A purely imaginary Python constant there has no inferable precision.
        # Fold the Hankel prefactor into the typed expression instead.
        expr = (-var("I") / (4*denom)) * expr
        super().__init__(dim, expression=expr, global_scaling_const=1)

        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", c)

    @property
    def is_complex_valued(self):
        """``True``: the Hankel form above is complex even for real *b*, *c*."""
        return True

    def prepare_loopy_kernel(self, loopy_knl):
        """Register sumpy's Bessel callables on *loopy_knl*.

        Without them the generated code has no ``hankel_1`` to call.
        """
        from sumpy.codegen import register_bessel_callables

        return register_bessel_callables(loopy_knl)

    def __getinitargs__(self):
        return (self.dim, self.b, self.c)

    def __repr__(self):
        return f"CahnHilliardKnl{self.dim}D(b={self.b}, c={self.c})"

    mapper_method = "map_expression_kernel"


class _CahnHilliardLaplacianKernel(CahnHilliardKernel):
    """Free-space Laplacian of the factorized 2D Green function."""

    _apply_laplacian = True

    def __repr__(self):
        return f"CahnHilliardLaplacianKnl{self.dim}D(b={self.b}, c={self.c})"


def _uses_screened_derivative_table(kernel):
    """These 2D tables may contain scalar Hankel derivatives from old builders."""
    from sumpy.kernel import HelmholtzKernel, YukawaKernel

    if getattr(kernel, "dim", None) != 2 or not hasattr(kernel, "inner_kernel"):
        return False
    return isinstance(kernel.get_base_kernel(), (HelmholtzKernel, YukawaKernel, CahnHilliardKernel))


# }}} End cahn-hilliard sumpy kernels

# {{{ table dataset manager class


class NearFieldInteractionTableManager:
    """
    A class that manages near field interaction table computation and
    storage.

    Tables are stored in an SQLite database and keyed by
    (dimension, kernel_type, quadrature order, source_box_level).

    Only one table manager can exist for a dataset file with write access.
    The access can be controlled with the read_only argument. By default,
    the constructor tries to open the dataset with write access, and falls
    back to read-only if that fails.
    """

    def __init__(
        self,
        dataset_filename="nft.hdf5",
        root_extent=1,
        dtype=np.float64,
        read_only="auto",
        **kwargs,
    ):
        """Constructor."""

        self.dtype = dtype

        self.filename = dataset_filename
        self.root_extent = root_extent
        self.last_compute_timings = None
        self.last_load_timings = None
        self.last_get_table_timings = None
        self.last_register_timings = None

        if read_only == "auto":
            try:
                self._read_only = False
                conn = sqlite3.connect(_sqlite_uri(self.filename, "rwc"), uri=True)
            except sqlite3.OperationalError as e:
                from warnings import warn

                warn("Trying to open in read/write mode failed: %s" % str(e))
                warn("Opening table dataset %s in read-only mode." % self.filename)
                self._read_only = True
                conn = sqlite3.connect(_sqlite_uri(self.filename, "ro"), uri=True)
        elif read_only:
            self._read_only = True
            conn = sqlite3.connect(_sqlite_uri(self.filename, "ro"), uri=True)
        else:
            # Read/write if exists, create otherwise
            self._read_only = False
            conn = sqlite3.connect(_sqlite_uri(self.filename, "rwc"), uri=True)

        self.datafile = conn
        self.datafile.row_factory = sqlite3.Row
        self._configure_connection(self.datafile)

        try:
            self._init_schema()
            self._initialize_root_extent()
        except RuntimeError as exc:
            self.datafile.close()
            if self._read_only or not self._should_rebuild_from_init_error(exc):
                raise

            backup_path = _backup_cache_file(self.filename)
            logger.warning(
                "Invalid table cache detected at %s; moved to %s and rebuilding.",
                self.filename,
                backup_path,
            )

            conn = sqlite3.connect(_sqlite_uri(self.filename, "rwc"), uri=True)
            self.datafile = conn
            self.datafile.row_factory = sqlite3.Row
            self._configure_connection(self.datafile)
            self._init_schema()
            self._initialize_root_extent()
        except sqlite3.DatabaseError as exc:
            self.datafile.close()
            if _looks_like_hdf5_file(self.filename):
                if not self._read_only:
                    backup_path = _backup_cache_file(self.filename)
                    logger.warning(
                        "Legacy HDF5 cache detected at %s; moved to %s and rebuilding.",
                        self.filename,
                        backup_path,
                    )
                    conn = sqlite3.connect(_sqlite_uri(self.filename, "rwc"), uri=True)
                    self.datafile = conn
                    self.datafile.row_factory = sqlite3.Row
                    self._configure_connection(self.datafile)
                    self._init_schema()
                    self._initialize_root_extent()
                    self.table_extra_kwargs = kwargs
                    self.supported_kernels = [
                        "Laplace",
                        "Laplace-Dx",
                        "Laplace-Dy",
                        "Laplace-Dz",
                        "Constant",
                        "Biharmonic",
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
                    ]
                    return
                raise RuntimeError(
                    f"The table cache file {self.filename} appears to be in "
                    "the legacy HDF5 format. SQLite is now required. Remove "
                    "this file to rebuild the cache."
                ) from exc
            raise

        self.table_extra_kwargs = kwargs

        self.supported_kernels = [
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
        ]

    def _configure_connection(self, conn):
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA cache_size = -200000")
            if not self._read_only:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.DatabaseError:
            logger.warning("Failed to apply one or more SQLite tuning pragmas")

    @staticmethod
    def _should_rebuild_from_init_error(exc):
        msg = str(exc)
        return (
            "unsupported legacy schema" in msg
            or "missing schema_version" in msg
            or "invalid schema_version" in msg
        )

    def _init_schema(self):
        """Create missing tables for a new cache file."""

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

                PRIMARY KEY (
                    dim, kernel_type, q_order, source_box_level, key
                ),
                FOREIGN KEY (
                    dim, kernel_type, q_order, source_box_level
                ) REFERENCES nearfield_cache (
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

        columns = {
            row["name"]
            for row in self.datafile.execute("PRAGMA table_info(nearfield_cache)")
        }
        if "payload" not in columns or self._has_legacy_blob_columns(columns):
            raise RuntimeError(
                f"The table cache file {self.filename} uses an unsupported "
                "legacy schema. Rebuild the cache with schema "
                f"{TABLE_CACHE_SCHEMA_VERSION}."
            )

        self._initialize_schema_version(columns)

        self.datafile.commit()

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
            "INSERT OR REPLACE INTO nearfield_cache_meta (key, value_type, value_text) "
            "VALUES (?, ?, ?)",
            (key, value_type, str(value_text)),
        )

    def _infer_schema_version_from_columns(self, cache_columns):
        if "payload" in cache_columns and not self._has_legacy_blob_columns(
            cache_columns
        ):
            return TABLE_CACHE_SCHEMA_VERSION
        if "payload" in cache_columns:
            return "2.0.0"
        return _LEGACY_UNVERSIONED_SCHEMA_VERSION

    def _has_legacy_blob_columns(self, cache_columns):
        return any(col in cache_columns for col in _LEGACY_CACHE_BLOB_COLUMNS)

    def _migrate_drop_legacy_blob_columns(self):
        logger.info(
            "Migrating table cache schema in %s to drop legacy blob columns",
            self.filename,
        )
        self.datafile.execute("PRAGMA foreign_keys=OFF")
        self.datafile.execute(
            """
            CREATE TABLE nearfield_cache_new (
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
            INSERT INTO nearfield_cache_new (
                dim, kernel_type, q_order, source_box_level,
                n_q_points, quad_order, n_pairs,
                source_box_extent, source_box_level_stored,
                case_encoding_base, case_encoding_shift,
                build_method, kernel_type_cached, payload
            )
            SELECT
                dim, kernel_type, q_order, source_box_level,
                n_q_points, quad_order, n_pairs,
                source_box_extent, source_box_level_stored,
                case_encoding_base, case_encoding_shift,
                build_method, kernel_type_cached, payload
            FROM nearfield_cache
            """
        )
        self.datafile.execute("DROP TABLE nearfield_cache")
        self.datafile.execute(
            "ALTER TABLE nearfield_cache_new RENAME TO nearfield_cache"
        )
        self.datafile.execute("PRAGMA foreign_keys=ON")

    def _initialize_schema_version(self, cache_columns):
        current_version_tuple = _parse_semver(
            TABLE_CACHE_SCHEMA_VERSION,
            what="current table cache schema version",
        )
        min_readable_version_tuple = _parse_semver(
            TABLE_CACHE_MIN_READABLE_SCHEMA_VERSION,
            what="minimum readable table cache schema version",
        )

        stored_schema_version = self._get_meta_value("schema_version")
        has_stored_schema_version = stored_schema_version is not None

        has_cache_rows = (
            self.datafile.execute("SELECT 1 FROM nearfield_cache LIMIT 1").fetchone()
            is not None
        )

        if not has_stored_schema_version:
            if not has_cache_rows:
                if not self._read_only:
                    self._store_meta_value("schema_version", TABLE_CACHE_SCHEMA_VERSION)
                self.cache_schema_version = TABLE_CACHE_SCHEMA_VERSION
                return

            raise RuntimeError(
                f"The table cache file {self.filename} is missing "
                "schema_version metadata and is unsupported. Rebuild the "
                f"cache with schema {TABLE_CACHE_SCHEMA_VERSION}."
            )

        if not isinstance(stored_schema_version, str):
            raise RuntimeError(
                f"The table cache file {self.filename} has invalid "
                f"schema_version metadata type {type(stored_schema_version)}"
            )
        schema_version = stored_schema_version

        try:
            schema_version_tuple = _parse_semver(
                schema_version,
                what="table cache schema version",
            )
        except ValueError as exc:
            raise RuntimeError(
                f"The table cache file {self.filename} has invalid "
                f"schema_version metadata: {exc}"
            ) from exc

        if schema_version_tuple[0] > current_version_tuple[0]:
            raise RuntimeError(
                f"The table cache file {self.filename} uses incompatible "
                f"schema version {schema_version}. This build supports "
                f"{TABLE_CACHE_MIN_READABLE_SCHEMA_VERSION} through "
                f"{TABLE_CACHE_SCHEMA_VERSION}."
            )

        if schema_version_tuple < min_readable_version_tuple:
            raise RuntimeError(
                f"The table cache file {self.filename} uses unsupported "
                f"legacy schema version {schema_version}. Rebuild with "
                f"schema {TABLE_CACHE_SCHEMA_VERSION}."
            )

        self.cache_schema_version = schema_version

    def _initialize_root_extent(self):
        stored_root_extent = self._get_meta_value("root_extent")

        if stored_root_extent is None:
            if self._read_only:
                return

            self._store_root_extent(self.root_extent)
            return

        stored_root_extent = float(stored_root_extent)
        if abs(stored_root_extent - float(self.root_extent)) >= 1e-15:
            raise RuntimeError(
                f"The table cache file {self.filename} was built with "
                f"root_extent = {stored_root_extent}, which is different "
                f"from the requested value {self.root_extent}"
            )

    def _store_root_extent(self, root_extent):
        self._store_meta_value("root_extent", root_extent)
        self.datafile.commit()

    def _record_exists(self, table_request):
        row = self.datafile.execute(
            "SELECT 1 FROM nearfield_cache WHERE dim=? AND kernel_type=? "
            "AND q_order=? AND source_box_level=?",
            (
                table_request.dim,
                table_request.kernel_type,
                table_request.q_order,
                table_request.source_box_level,
            ),
        ).fetchone()

        return row is not None

    def _load_record(self, table_request):
        return self.datafile.execute(
            "SELECT * FROM nearfield_cache WHERE dim=? AND kernel_type=? "
            "AND q_order=? AND source_box_level=?",
            (
                table_request.dim,
                table_request.kernel_type,
                table_request.q_order,
                table_request.source_box_level,
            ),
        ).fetchone()

    def _load_record_with_kwargs(self, table_request):
        """The cache record of *table_request* and its kwargs, both from one
        committed version of the row.

        A writer replaces the record and its kwargs in one transaction
        (:meth:`_write_cache_entry`), but two separate reads could still fall
        on either side of its commit and pair an old payload with new kwargs.
        So both are read in one read transaction, unless this connection
        already has one open, whose reads see one version already.
        """
        conn = self.datafile
        if conn.in_transaction:
            record = self._load_record(table_request)
            loaded_kwargs = self._load_record_kwargs(table_request)
            return record, loaded_kwargs

        conn.execute("BEGIN")
        try:
            record = self._load_record(table_request)
            loaded_kwargs = self._load_record_kwargs(table_request)
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        return record, loaded_kwargs

    def _load_record_kwargs(self, table_request):
        rows = self.datafile.execute(
            "SELECT key, value_type, value_text FROM nearfield_cache_kwargs "
            "WHERE dim=? AND kernel_type=? AND q_order=? AND source_box_level=?",
            (
                table_request.dim,
                table_request.kernel_type,
                table_request.q_order,
                table_request.source_box_level,
            ),
        ).fetchall()

        kwargs = {}
        for row in rows:
            kwargs[row["key"]] = _deserialize_scalar(
                row["value_type"], row["value_text"]
            )

        return kwargs

    def _store_record_kwargs(self, table_request, kwargs):
        self.datafile.execute(
            "DELETE FROM nearfield_cache_kwargs WHERE dim=? AND kernel_type=? "
            "AND q_order=? AND source_box_level=?",
            (
                table_request.dim,
                table_request.kernel_type,
                table_request.q_order,
                table_request.source_box_level,
            ),
        )

        rows = []
        for key, value in kwargs.items():
            if value is None:
                continue

            try:
                value_type, value_text = _serialize_scalar(value)
            except TypeError:
                continue

            if isinstance(value, str):
                value_text = str(value)

            rows.append(
                (
                    table_request.dim,
                    table_request.kernel_type,
                    table_request.q_order,
                    table_request.source_box_level,
                    key,
                    value_type,
                    str(value_text),
                )
            )

        if rows:
            self.datafile.executemany(
                "INSERT INTO nearfield_cache_kwargs "
                "(dim, kernel_type, q_order, source_box_level, key, value_type, value_text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        self.datafile.commit()
        self.datafile.close()

    def _normalize_table_request(self, dim, kernel_type, q_order, source_box_level=0):
        return TableRequest.from_args(
            dim=dim,
            kernel_type=kernel_type,
            q_order=q_order,
            source_box_level=source_box_level,
        )

    def _coerce_table_request(self, table_request):
        if not isinstance(table_request, TableRequest):
            raise TypeError("table_request must be a TableRequest")

        return self._normalize_table_request(
            dim=table_request.dim,
            kernel_type=table_request.kernel_type,
            q_order=table_request.q_order,
            source_box_level=table_request.source_box_level,
        )

    def _source_box_extent_for_level(self, source_box_level):
        return self.root_extent * (2 ** (-source_box_level))

    def _reject_removed_compute_method_kwarg(self, kwargs, where):
        if kwargs.get("inverse_droste"):
            raise ValueError(f"inverse_droste is unsupported by the Duffy builder ({where})")
        if "compute_method" in kwargs:
            raise TypeError(
                "compute_method has been removed; DuffyRadial is used for all "
                f"table builds ({where})"
            )

    def _build_config_fingerprint(self, kwargs):
        build_config = kwargs.get("build_config")
        if build_config is None:
            return None

        if not (is_dataclass(build_config) and not isinstance(build_config, type)):
            raise TypeError("build_config must be a dataclass instance")

        return json.dumps(
            _to_stable_jsonable(build_config),
            sort_keys=True,
            separators=(",", ":"),
        )

    def _reject_removed_top_level_duffy_knobs(self, kwargs, where):
        removed_knobs = (
            "radial_rule",
            "regular_quad_order",
            "radial_quad_order",
            "deg_theta",
            "mp_dps",
            "auto_tune_orders",
            "auto_tune_samples",
            "auto_tune_floor_factor",
            "auto_tune_candidates",
        )
        specified = [key for key in removed_knobs if key in kwargs]
        if specified:
            raise TypeError(
                "top-level Duffy knobs have been removed; pass a "
                "nearfield_potential_table.DuffyBuildConfig as build_config "
                f"({where}; got {', '.join(specified)})"
            )

    def _reject_removed_knl_func_kwarg(self, kwargs, where):
        if "knl_func" in kwargs:
            raise TypeError(
                f"knl_func has been removed; pass sumpy_knl instead ({where})"
            )

    def _kwargs_for_cache_storage(self, kwargs):
        cache_kwargs = dict(kwargs)
        symmetry_dir = _normalize_symmetry_source_direction(
            cache_kwargs.pop("symmetry_source_direction", None)
        )
        if symmetry_dir is not None:
            cache_kwargs["symmetry_source_direction_json"] = json.dumps(symmetry_dir)

        build_config_fingerprint = self._build_config_fingerprint(kwargs)
        if build_config_fingerprint is not None:
            cache_kwargs["build_config_fingerprint"] = build_config_fingerprint
            cache_kwargs["build_config_json"] = build_config_fingerprint
            cache_kwargs.pop("build_config", None)

        return cache_kwargs

    def _deserialize_build_config(self, build_config_json):
        from volumential.nearfield_potential_table import DuffyBuildConfig

        decoded = json.loads(build_config_json)
        if not isinstance(decoded, dict):
            raise ValueError("build_config_json must decode to an object")

        return DuffyBuildConfig(**decoded)

    def _cached_build_config(self, loaded_kwargs):
        """The :class:`DuffyBuildConfig` a cached row was built with, or
        *None* when the row records none that can be read.

        The manager writes the build config as JSON under two keys, so when
        one copy cannot be read the other is tried.  A row written while the
        manager still took the Duffy knobs one by one stores them as kwargs
        of their own (``radial_rule``, ``radial_quad_order``, ...); they make
        up its build config.  Such a row may hold ``deg_theta``, the old name
        of the regular order; as in the builder of that time, a ``deg_theta``
        that is not *None* is the ``regular_quad_order``, even when the row
        also stores one.
        """
        stored = [
            loaded_kwargs[key]
            for key in ("build_config_json", "build_config_fingerprint")
            if loaded_kwargs.get(key) is not None
        ]
        for build_config_json in stored:
            try:
                return self._deserialize_build_config(build_config_json)
            except Exception:
                continue
        if stored:
            logger.warning("Ignoring malformed cached build_config_json")
            return None

        legacy_knobs = {
            field.name: loaded_kwargs[field.name]
            for field in dataclass_fields(DuffyBuildConfig)
            if loaded_kwargs.get(field.name) is not None
        }
        if loaded_kwargs.get("deg_theta") is not None:
            legacy_knobs["regular_quad_order"] = loaded_kwargs["deg_theta"]
        if not legacy_knobs:
            return None
        try:
            return DuffyBuildConfig(**legacy_knobs)
        except Exception:
            logger.warning("Ignoring malformed cached Duffy build kwargs")
            return None

    def _kwargs_with_cached_build_config(self, table_request, kwargs):
        if "build_config" in kwargs:
            return kwargs

        cached_build_config = self._cached_build_config(
            self._load_record_kwargs(table_request)
        )
        if cached_build_config is None:
            return kwargs

        updated_kwargs = dict(kwargs)
        updated_kwargs["build_config"] = cached_build_config
        return updated_kwargs

    def _runtime_build_config_for_table(self, table, request_kwargs):
        if (
            "build_config" in request_kwargs
            and request_kwargs["build_config"] is not None
        ):
            return request_kwargs["build_config"]

        build_config_json = getattr(table, "build_config_json", None)
        if not isinstance(build_config_json, str):
            return None

        try:
            return self._deserialize_build_config(build_config_json)
        except Exception:
            logger.warning("Ignoring malformed runtime build_config_json")
            return None

    def _attach_runtime_table_metadata(self, table, table_request, request_kwargs):
        def attach_attr(attr_name, value):
            try:
                setattr(table, attr_name, value)
            except (AttributeError, TypeError):
                return False
            else:
                return True

        attach_attr("_table_cache_filename", self.filename)
        attach_attr("_table_cache_root_extent", float(self.root_extent))
        attach_attr("_table_cache_request_dim", int(table_request.dim))
        attach_attr("_table_cache_request_kernel_type", str(table_request.kernel_type))
        attach_attr("_table_cache_request_q_order", int(table_request.q_order))
        attach_attr(
            "_table_cache_request_source_box_level",
            int(table_request.source_box_level),
        )

        build_config = self._runtime_build_config_for_table(table, request_kwargs)
        if build_config is not None:
            attach_attr("_table_cache_build_config", build_config)

    def _resolve_kernel_bundle(self, table_request, kwargs, require_sumpy_kernel):
        self._reject_removed_knl_func_kwarg(kwargs, "_resolve_kernel_bundle")

        ch_kwargs = {
            key: kwargs[key] for key in ("b", "c", "approx_at_origin") if key in kwargs
        }

        if "sumpy_knl" in kwargs:
            if ch_kwargs:
                raise TypeError(
                    "_resolve_kernel_bundle cannot mix sumpy_knl with "
                    "Cahn-Hilliard coefficients b/c"
                )
            sumpy_knl = kwargs["sumpy_knl"]
        else:
            try:
                sumpy_knl = self.get_sumpy_kernel(
                    table_request.dim,
                    table_request.kernel_type,
                    **ch_kwargs,
                )
            except NotImplementedError:
                sumpy_knl = None

        kernel_scale_type = self.get_kernel_function_type(
            table_request.dim,
            table_request.kernel_type,
        )

        if require_sumpy_kernel and sumpy_knl is None:
            raise RuntimeError(
                "DuffyRadial table builder requires a sumpy kernel; "
                f"kernel_type={table_request.kernel_type!r} is unsupported "
                "for loopy table build."
            )

        kernel_func = None
        if sumpy_knl is not None:
            from volumential.nearfield_potential_table import sumpy_kernel_to_lambda

            parameter_values = self._extract_kernel_parameter_values(sumpy_knl, kwargs)
            kernel_func = sumpy_kernel_to_lambda(
                sumpy_knl,
                fallback_dim=table_request.dim,
                parameter_values=parameter_values,
            )

        return TableKernelBundle(
            kernel_func=kernel_func,
            kernel_scale_type=kernel_scale_type,
            sumpy_kernel=sumpy_knl,
        )

    def _extract_kernel_parameter_values(self, sumpy_knl, kwargs):
        base_knl = sumpy_knl
        get_base_kernel = getattr(sumpy_knl, "get_base_kernel", None)
        if callable(get_base_kernel):
            try:
                base_knl = get_base_kernel()
            except Exception:
                base_knl = sumpy_knl

        parameter_values = {}
        for attr_name in ("helmholtz_k_name", "yukawa_lambda_name"):
            param_name = getattr(base_knl, attr_name, None)
            if not isinstance(param_name, str) or not param_name:
                continue

            if param_name not in kwargs:
                raise TypeError(
                    "missing kernel parameter "
                    + repr(param_name)
                    + " for "
                    + sumpy_knl.__class__.__name__
                )

            param_value = kwargs[param_name]
            if param_value is None:
                raise TypeError(
                    "missing kernel parameter "
                    + repr(param_name)
                    + " for "
                    + sumpy_knl.__class__.__name__
                )

            try:
                complex(param_value)
            except Exception as exc:
                raise TypeError(
                    "kernel parameter "
                    + repr(param_name)
                    + " must be numeric for "
                    + sumpy_knl.__class__.__name__
                ) from exc

            parameter_values[param_name] = param_value

        return parameter_values

    @staticmethod
    def _kernel_parameter_values_match(loaded_value, requested_value):
        loaded_c = complex(loaded_value)
        requested_c = complex(requested_value)

        if np.isclose(loaded_c, requested_c, rtol=1.0e-12, atol=1.0e-15):
            return True

        loaded_c64 = np.complex64(loaded_c)
        requested_c64 = np.complex64(requested_c)
        c64_eps = np.finfo(np.float32).eps
        return bool(
            np.isclose(
                loaded_c64,
                requested_c64,
                rtol=64.0 * c64_eps,
                atol=64.0 * c64_eps,
            )
        )

    def _warn_on_loaded_kwarg_mismatch(self, table, kwargs):
        for kkey, kval in kwargs.items():
            if kval is not None:
                if kkey == "build_config":
                    continue

                try:
                    tbval = getattr(table, kkey)
                    if isinstance(kval, (bool, int, str)):
                        if not kval == tbval:
                            from warnings import warn

                            warn(
                                "Table data loaded with a different value "
                                + kkey
                                + " = "
                                + str(tbval)
                                + " (expected "
                                + str(kval)
                                + ")"
                            )
                    elif isinstance(kval, (float, complex)):
                        tbval = kval.__class__(tbval)
                        if not abs(kval - tbval) < 1e-12:
                            from warnings import warn

                            warn(
                                "Table data loaded with a different value "
                                + kkey
                                + " = "
                                + str(tbval)
                                + " (expected "
                                + str(kval)
                                + ")"
                            )
                    else:
                        continue

                except AttributeError as e:
                    strict_loading = False
                    if "debug" in kwargs:
                        if "strict_loading" in kwargs["debug"]:
                            strict_loading = kwargs["debug"]["strict_loading"]

                    if strict_loading:
                        from warnings import warn

                        warn(
                            "Consistency is not fully ensured "
                            "(kwarg specified but cannot be loaded). "
                            "NOTE: this is most likely due to non-standard "
                            "arguments being passed, since only "
                            "(int, float, complex, bool, str) "
                            "are stored in the cache. "
                            "Also, some parameters related to method for "
                            "table building are not critical for "
                            "consistency."
                        )
                        print(e)

    def get_table(
        self,
        dim,
        kernel_type,
        q_order,
        source_box_level=0,
        force_recompute=False,
        queue=None,
        **kwargs,
    ):
        """Primary user interface. Get or build a cached table."""
        table_request = self._normalize_table_request(
            dim=dim,
            kernel_type=kernel_type,
            q_order=q_order,
            source_box_level=source_box_level,
        )

        return self.get_table_from_request(
            table_request,
            force_recompute=force_recompute,
            queue=queue,
            **kwargs,
        )

    def get_table_from_request(
        self,
        table_request,
        force_recompute=False,
        queue=None,
        **kwargs,
    ):
        """Get or build a table using a :class:`volumential.table_manager.TableRequest`."""

        t_get_start = time.perf_counter()
        request_kwargs = dict(kwargs)
        self._reject_removed_compute_method_kwarg(
            request_kwargs,
            "get_table_from_request",
        )
        self._reject_removed_top_level_duffy_knobs(
            request_kwargs,
            "get_table_from_request",
        )
        self._reject_removed_knl_func_kwarg(
            request_kwargs,
            "get_table_from_request",
        )

        table_request = self._coerce_table_request(table_request)

        is_recomputed = False

        if not self._record_exists(table_request):
            if self._read_only:
                raise RuntimeError(
                    "Table cache miss in read-only mode for "
                    f"(dim={table_request.dim}, "
                    f"kernel_type={table_request.kernel_type}, "
                    f"q_order={table_request.q_order}, "
                    f"source_box_level={table_request.source_box_level})."
                )
            logger.info("Table cache missing. Invoking fresh computation.")
            is_recomputed = True
            table = self._compute_and_update_table_for_request(
                table_request,
                queue=queue,
                **request_kwargs,
            )

        elif force_recompute:
            if self._read_only:
                raise RuntimeError("force_recompute is not supported in read-only mode")

            logger.info("Invoking fresh computation since force_recompute is set")
            is_recomputed = True
            recompute_kwargs = self._kwargs_with_cached_build_config(
                table_request,
                request_kwargs,
            )
            table = self._compute_and_update_table_for_request(
                table_request,
                queue=queue,
                **recompute_kwargs,
            )

        else:
            try:
                table = self._load_saved_table_for_request(
                    table_request,
                    **request_kwargs,
                )

            except KeyError as exc:
                import traceback

                logger.debug(traceback.format_exc())

                if self._read_only:
                    raise RuntimeError(
                        "Cached table data is unavailable in read-only mode and "
                        "cannot be recomputed."
                    ) from exc

                logger.info("Recomputing due to cache miss/corruption.")
                is_recomputed = True
                recompute_kwargs = self._kwargs_with_cached_build_config(
                    table_request,
                    request_kwargs,
                )
                table = self._compute_and_update_table_for_request(
                    table_request,
                    queue=queue,
                    **recompute_kwargs,
                )

            self._warn_on_loaded_kwarg_mismatch(table, request_kwargs)

        t_get_end = time.perf_counter()
        self.last_get_table_timings = {
            "total_s": t_get_end - t_get_start,
            "is_recomputed": bool(is_recomputed),
            "compute": self.last_compute_timings if is_recomputed else None,
            "load": self.last_load_timings if not is_recomputed else None,
        }

        self._attach_runtime_table_metadata(table, table_request, request_kwargs)

        return table, is_recomputed

    def load_saved_table(
        self,
        dim,
        kernel_type,
        q_order,
        source_box_level=0,
        **kwargs,
    ):
        """Load a table saved in the SQLite cache."""
        table_request = self._normalize_table_request(
            dim=dim,
            kernel_type=kernel_type,
            q_order=q_order,
            source_box_level=source_box_level,
        )

        return self.load_saved_table_from_request(table_request, **kwargs)

    def load_saved_table_from_request(self, table_request, **kwargs):
        """Load a cached table using a :class:`volumential.table_manager.TableRequest`."""

        request_kwargs = dict(kwargs)
        self._reject_removed_compute_method_kwarg(
            request_kwargs,
            "load_saved_table_from_request",
        )
        self._reject_removed_top_level_duffy_knobs(
            request_kwargs,
            "load_saved_table_from_request",
        )
        self._reject_removed_knl_func_kwarg(
            request_kwargs,
            "load_saved_table_from_request",
        )
        table_request = self._coerce_table_request(table_request)

        return self._load_saved_table_for_request(table_request, **request_kwargs)

    def _load_saved_table_for_request(self, table_request, **kwargs):
        t_load_start = time.perf_counter()

        # the payload and the kwargs that decide whether it is stale have to
        # come from one version of the row
        record, loaded_kwargs = self._load_record_with_kwargs(table_request)
        t_record_fetch_end = time.perf_counter()
        if record is None:
            raise KeyError("missing table record")

        if table_request.dim != record["dim"]:
            raise AssertionError("cache record dimension mismatch")
        if table_request.q_order != record["quad_order"]:
            raise AssertionError("cache record quad order mismatch")

        stored_build_method = record["build_method"]
        if (
            stored_build_method is not None
            and stored_build_method not in _ACCEPTED_BUILD_METHODS
        ):
            raise KeyError(
                "cached build_method is unsupported; expected one of "
                + ", ".join(_ACCEPTED_BUILD_METHODS)
            )

        kernel_bundle = self._resolve_kernel_bundle(
            table_request,
            kwargs,
            require_sumpy_kernel=False,
        )

        payload_blob = record["payload"] if "payload" in record.keys() else None
        used_payload = bool(payload_blob)
        t_payload_deser_start = time.perf_counter()
        try:
            if used_payload:
                payload = _deserialize_table_payload(payload_blob)
            else:
                raise KeyError("table cache payload is missing")

            t_payload_deser_end = time.perf_counter()

            precomputed_q_points = None
            if "q_points" in payload:
                precomputed_q_points = payload["q_points"]

            table_extra_kwargs = dict(self.table_extra_kwargs)
            table_extra_kwargs.pop("precomputed_q_points", None)

            table = NearFieldInteractionTable(
                quad_order=table_request.q_order,
                dim=table_request.dim,
                dtype=self.dtype,
                build_method=_TABLE_BUILD_METHOD,
                kernel_func=kernel_bundle.kernel_func,
                kernel_type=kernel_bundle.kernel_scale_type,
                sumpy_kernel=kernel_bundle.sumpy_kernel,
                derive_kernel_func=False,
                source_box_extent=self._source_box_extent_for_level(
                    table_request.source_box_level
                ),
                precomputed_q_points=precomputed_q_points,
                **table_extra_kwargs,
            )

            assert abs(table.source_box_extent - record["source_box_extent"]) < 1e-15
            assert table_request.source_box_level == record["source_box_level_stored"]

            # The payload's own dtype has to survive this manager, and
            # the checks at registration only proved it fitted the manager
            # that wrote it.  A complex Helmholtz table reopened through a
            # default float manager would otherwise be cast element-wise
            # by the assignments below -- every imaginary part discarded
            # behind a ComplexWarning nobody reads -- and then serve wrong
            # potentials from a payload that checksums perfectly.
            _unsafe = _unsafe_payload_dtype(payload, self.dtype)
            if _unsafe is not None:
                raise KeyError(
                    f"cached table {_unsafe[0]} dtype {_unsafe[1]!s} cannot "
                    "be safely represented by this manager's dtype "
                    f"{np.dtype(self.dtype)!s}"
                )

            table.q_points[:] = _real_points(payload["q_points"], table.q_points.dtype)
            if "data" in payload:
                table.data[:] = payload["data"]
            elif "reduced_entry_ids" in payload and "reduced_data" in payload:
                if hasattr(table, "set_reduced_table_data"):
                    table.set_reduced_table_data(
                        payload["reduced_entry_ids"], payload["reduced_data"]
                    )
                else:
                    table.data[:] = np.nan
                    table.data[payload["reduced_entry_ids"]] = payload["reduced_data"]
            else:
                raise KeyError("payload is missing table data arrays")

            table.mode_normalizers[:] = payload["mode_normalizers"]
            table.kernel_exterior_normalizers[:] = payload[
                "kernel_exterior_normalizers"
            ]

            tmp_case_vecs = np.array(table.interaction_case_vecs)
            tmp_case_vecs[...] = payload["interaction_case_vecs"]
            table.interaction_case_vecs = [list(vec) for vec in tmp_case_vecs]

            table.case_indices[:] = payload["case_indices"]
            if "symmetry_source_direction" in payload:
                table.symmetry_source_direction = np.asarray(
                    payload["symmetry_source_direction"], dtype=np.float64
                )
            else:
                table.symmetry_source_direction = None
            if "table_data_is_symmetry_reduced" in payload:
                table.table_data_is_symmetry_reduced = bool(
                    payload["table_data_is_symmetry_reduced"][0]
                )

            if "build_routing" in payload:
                table.build_routing = str(payload["build_routing"][0])
            if "build_fallback_reason" in payload:
                table.build_fallback_reason = str(
                    payload["build_fallback_reason"][0]
                )
            if "builder_revision" in payload:
                table.builder_revision = int(payload["builder_revision"].item())

        except KeyError:
            raise
        except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as exc:
            raise KeyError("table cache payload is corrupted") from exc

        assert table.n_q_points == record["n_q_points"]
        assert table.n_pairs == record["n_pairs"]
        assert table.quad_order == record["quad_order"]

        base = _coerce_sqlite_int(
            record["case_encoding_base"],
            field_name="case_encoding_base",
        )
        shift = _coerce_sqlite_int(
            record["case_encoding_shift"],
            field_name="case_encoding_shift",
        )

        def case_encode(case_vec):
            table_id = 0
            for case_vec_comp in case_vec:
                table_id = table_id * base + (case_vec_comp + shift)
            return int(table_id)

        table.case_encode = case_encode

        table.source_box_level = table_request.source_box_level
        table.dim = record["dim"]
        table.n_q_points = record["n_q_points"]
        table.n_pairs = record["n_pairs"]
        table.case_encoding_base = base
        table.case_encoding_shift = shift
        table.build_method = (
            stored_build_method
            if stored_build_method in _ACCEPTED_BUILD_METHODS
            else _TABLE_BUILD_METHOD
        )
        table.kernel_type_cached = record["kernel_type_cached"]
        table.source_box_extent = record["source_box_extent"]

        t_kwargs_load_start = time.perf_counter()

        if stored_build_method != EXTERNAL_TABLE_BUILD_METHOD:
            _require_integrable_duffy_kernel(kernel_bundle.sumpy_kernel)
        if (stored_build_method != EXTERNAL_TABLE_BUILD_METHOD
                and _uses_screened_derivative_table(kernel_bundle.sumpy_kernel)
                and loaded_kwargs.get("screened_derivative_version") != 1):
            raise KeyError("cached 2D screened derivative predates corrected Hankel evaluation")

        stored_payload_checksum = loaded_kwargs.get("external_payload_checksum")
        if (
            stored_payload_checksum is None
            and stored_build_method == EXTERNAL_TABLE_BUILD_METHOD
        ):
            # Every external registration writes this row, so its absence
            # on an ExternalAssembly record is a damaged cache, not a
            # legacy record to accept unchecked -- and accepting it
            # unchecked is exactly the hole the checksum exists to close.
            raise KeyError(
                "externally registered table is missing its payload "
                "checksum; discarding the cached data"
            )
        if stored_payload_checksum is not None:
            # Recomputed from the row as stored, not from the request, so a
            # corrupted kernel parameter fails here rather than passing the
            # request comparison below against a table assembled for a
            # different parameter.
            computed_checksum = _external_registration_checksum(
                payload,
                table_request,
                loaded_kwargs,
                {name: record[name] for name in _CHECKSUMMED_RECORD_FIELDS},
            )
            if computed_checksum != stored_payload_checksum:
                raise KeyError(
                    "externally registered table payload failed its checksum; "
                    "discarding the cached data"
                )

        requested_symmetry_dir = _normalize_symmetry_source_direction(
            kwargs.get("symmetry_source_direction", None)
        )
        loaded_symmetry_dir_json = loaded_kwargs.get("symmetry_source_direction_json")
        loaded_symmetry_dir = None
        if loaded_symmetry_dir_json is not None:
            try:
                loaded_symmetry_dir = _normalize_symmetry_source_direction(
                    json.loads(loaded_symmetry_dir_json)
                )
            except Exception:
                raise KeyError("cached symmetry_source_direction metadata is malformed")
        if requested_symmetry_dir != loaded_symmetry_dir:
            raise KeyError("cached symmetry_source_direction mismatch")

        requested_build_config_fingerprint = self._build_config_fingerprint(kwargs)
        if requested_build_config_fingerprint is not None:
            loaded_build_config_fingerprint = loaded_kwargs.get(
                "build_config_fingerprint"
            )
            if loaded_build_config_fingerprint != requested_build_config_fingerprint:
                raise KeyError("cached build_config mismatch")

        requested_kernel_params = self._extract_kernel_parameter_values(
            kernel_bundle.sumpy_kernel,
            kwargs,
        )
        for pname, pvalue in requested_kernel_params.items():
            loaded_value = loaded_kwargs.get(pname)
            if loaded_value is None:
                raise KeyError(f"cached kernel parameter '{pname}' is missing")

            if not self._kernel_parameter_values_match(loaded_value, pvalue):
                raise KeyError(f"cached kernel parameter '{pname}' mismatch")

        for atkey, atval in loaded_kwargs.items():
            if atkey in _PAYLOAD_OWNED_ATTRIBUTES:
                # A caller can pass any scalar as a cache kwarg, and this
                # loop would let one named build_routing overwrite the
                # provenance the payload just restored -- so a
                # scalar-fallback table could reload as "batched" and walk
                # past the strict-mode refusal below.  The payload owns
                # these names.
                continue
            setattr(table, atkey, atval)
        t_kwargs_load_end = time.perf_counter()

        # A cache miss like the checks above, so before the strict-mode
        # refusal: a table known to hold the wrong values is rebuilt, not
        # refused with a request to rebuild it.
        stale = _stale_complex_2d_scalar_build(
            table, table_request, stored_build_method, payload,
            kernel_bundle.sumpy_kernel,
        )
        if stale is None:
            stale = _stale_tanh_sinh_node_set_build(
                table, table_request, stored_build_method, loaded_kwargs,
            )
        if stale is not None:
            logger.warning("%s", stale)
            raise KeyError(stale)

        # Last, after every compatibility check above.  Those raise KeyError,
        # which get_table reads as a cache miss and recomputes; refusing the
        # routing first would turn "this cached entry is for a different
        # parameter" into a hard UnverifiedBuildRoutingError, so a strict
        # request for lam=5 would fail merely because the slot still holds a
        # fallback table for lam=3.  The refusal is only meaningful once the
        # payload has been established as eligible to satisfy *this* request.
        _refuse_unverified_build_routing(
            table, table_request, stored_build_method
        )

        table.is_built = True

        t_load_end = time.perf_counter()
        self.last_load_timings = {
            "record_fetch_s": t_record_fetch_end - t_load_start,
            "payload_deserialize_s": t_payload_deser_end - t_payload_deser_start,
            "kwargs_load_s": t_kwargs_load_end - t_kwargs_load_start,
            "postprocess_s": t_load_end - t_kwargs_load_end,
            "total_s": t_load_end - t_load_start,
            "used_payload": used_payload,
            "payload_bytes": len(payload_blob) if payload_blob else 0,
        }

        return table

    def get_kernel_function(self, dim, kernel_type, **kwargs):
        """Return a numerical kernel callable derived from a sumpy kernel."""
        allowed = {"sumpy_knl", "b", "c", "approx_at_origin"}
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise TypeError(
                "get_kernel_function only accepts sumpy_knl, b, c, and "
                f"approx_at_origin; got {', '.join(unknown)}"
            )

        ch_kwargs = {
            key: kwargs[key] for key in ("b", "c", "approx_at_origin") if key in kwargs
        }

        sumpy_knl = kwargs.get("sumpy_knl")
        if sumpy_knl is not None and ch_kwargs:
            raise TypeError(
                "get_kernel_function cannot mix sumpy_knl with Cahn-Hilliard "
                "coefficients b/c"
            )

        if sumpy_knl is None:
            sumpy_knl = self.get_sumpy_kernel(dim, kernel_type, **ch_kwargs)

        if sumpy_knl is None:
            raise RuntimeError(
                "Kernel function derivation requires a sumpy kernel; "
                f"kernel_type={kernel_type!r} is unsupported."
            )

        return vm.nearfield_potential_table.sumpy_kernel_to_lambda(sumpy_knl)

    def get_sumpy_kernel(self, dim, kernel_type, **kwargs):
        """Sumpy (symbolic) version of the kernel."""

        allowed = {"b", "c", "approx_at_origin"}
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise TypeError(
                "get_sumpy_kernel only accepts optional Cahn-Hilliard "
                f"kwargs b/c/approx_at_origin; got {', '.join(unknown)}"
            )

        ch_kwargs = {
            key: kwargs[key] for key in ("b", "c", "approx_at_origin") if key in kwargs
        }
        has_ch_coeffs = bool(ch_kwargs)
        if has_ch_coeffs and not kernel_type.startswith("Cahn-Hilliard"):
            raise TypeError(
                "Cahn-Hilliard coefficients b/c are only valid when "
                "kernel_type starts with 'Cahn-Hilliard'"
            )

        if kernel_type == "Laplace":
            from sumpy.kernel import LaplaceKernel

            return LaplaceKernel(dim)

        if kernel_type == "Biharmonic":
            from sumpy.kernel import BiharmonicKernel

            return BiharmonicKernel(dim)

        base_name, _, suffix = kernel_type.rpartition("-")
        if base_name in ("Laplace", "Yukawa", "Cahn-Hilliard",
                         "Cahn-Hilliard-Laplacian") and suffix in ("Dx", "Dy", "Dz"):
            from sumpy.kernel import AxisTargetDerivative

            axis = ("Dx", "Dy", "Dz").index(suffix)
            if axis >= dim:
                raise ValueError(f"{kernel_type} requires dimension at least {axis+1}")
            return AxisTargetDerivative(
                axis, self.get_sumpy_kernel(dim, base_name, **kwargs))

        elif kernel_type == "Constant":
            return ConstantKernel(dim)

        elif kernel_type == "Yukawa":
            from sumpy.kernel import YukawaKernel

            return YukawaKernel(dim)

        elif kernel_type.startswith("Cahn-Hilliard"):
            coeffs = _extract_cahn_hilliard_coefficients(ch_kwargs, "get_sumpy_kernel")
            if coeffs is None:
                try:
                    from sumpy.kernel import FactorizedBiharmonicKernel

                    base_knl = FactorizedBiharmonicKernel(dim)
                except (ImportError, AttributeError) as exc:
                    raise TypeError(
                        "Cahn-Hilliard kernels require both b and c when "
                        "FactorizedBiharmonicKernel is unavailable in sumpy"
                    ) from exc
            else:
                if kernel_type == "Cahn-Hilliard-Laplacian":
                    return _CahnHilliardLaplacianKernel(dim, b=coeffs[0], c=coeffs[1])
                base_knl = CahnHilliardKernel(dim, b=coeffs[0], c=coeffs[1])

            if kernel_type == "Cahn-Hilliard":
                return base_knl

            if kernel_type == "Cahn-Hilliard-Laplacian":
                from sumpy.kernel import LaplacianTargetDerivative

                return LaplacianTargetDerivative(base_knl)

            raise NotImplementedError("Kernel type not supported.")

        elif kernel_type in self.supported_kernels:
            return None

        else:
            raise NotImplementedError("Kernel type not supported.")

    def get_kernel_function_type(self, dim, kernel_type):
        """Determines how and to what extend the table data can be rescaled
        and reused.
        """

        if kernel_type == "Laplace":
            if dim == 2:
                return "log"
            elif dim >= 3:
                return "inv_power"
            else:
                raise NotImplementedError("Kernel scaling not supported")

        elif kernel_type == "Constant":
            if dim >= 1 and dim <= 3:
                return "const"
            else:
                raise NotImplementedError("Kernel scaling not supported")

        else:
            return None

    def compute_and_update_table(
        self,
        dim,
        kernel_type,
        q_order,
        source_box_level=0,
        cl_ctx=None,
        queue=None,
        **kwargs,
    ):
        """Performs the precomputation and stores the results."""
        table_request = self._normalize_table_request(
            dim=dim,
            kernel_type=kernel_type,
            q_order=q_order,
            source_box_level=source_box_level,
        )

        return self.compute_and_update_table_for_request(
            table_request,
            cl_ctx=cl_ctx,
            queue=queue,
            **kwargs,
        )

    def compute_and_update_table_for_request(
        self,
        table_request,
        cl_ctx=None,
        queue=None,
        **kwargs,
    ):
        """Build/update a cached table using a :class:`volumential.table_manager.TableRequest`."""

        request_kwargs = dict(kwargs)
        self._reject_removed_compute_method_kwarg(
            request_kwargs,
            "compute_and_update_table_for_request",
        )
        self._reject_removed_top_level_duffy_knobs(
            request_kwargs,
            "compute_and_update_table_for_request",
        )
        table_request = self._coerce_table_request(table_request)

        return self._compute_and_update_table_for_request(
            table_request,
            cl_ctx=cl_ctx,
            queue=queue,
            **request_kwargs,
        )

    def _compute_and_update_table_for_request(
        self,
        table_request,
        cl_ctx=None,
        queue=None,
        **kwargs,
    ):
        """Performs the precomputation and stores the results."""

        kernel_bundle = self._resolve_kernel_bundle(
            table_request,
            kwargs,
            require_sumpy_kernel=True,
        )

        logger.debug("Start computing interaction table.")
        table_init_kwargs = dict(self.table_extra_kwargs)
        build_kwargs = dict(kwargs)
        symmetry_source_direction = build_kwargs.pop("symmetry_source_direction", None)
        if symmetry_source_direction is not None:
            table_init_kwargs["symmetry_source_direction"] = symmetry_source_direction

        table = NearFieldInteractionTable(
            dim=table_request.dim,
            quad_order=table_request.q_order,
            dtype=self.dtype,
            kernel_func=kernel_bundle.kernel_func,
            kernel_type=kernel_bundle.kernel_scale_type,
            sumpy_kernel=kernel_bundle.sumpy_kernel,
            derive_kernel_func=False,
            build_method=_TABLE_BUILD_METHOD,
            source_box_extent=self._source_box_extent_for_level(
                table_request.source_box_level
            ),
            **table_init_kwargs,
        )

        if 0:
            if "delta" in kwargs:
                delta = kwargs.pop("delta") * (2 ** (-table_request.source_box_level))
                kwargs["delta"] = delta

        t_compute_start = time.perf_counter()
        table.build_table(cl_ctx=cl_ctx, queue=queue, **build_kwargs)
        t_compute_end = time.perf_counter()
        assert table.is_built

        logger.debug("Start updating database.")

        source_box_extent = self._source_box_extent_for_level(
            table_request.source_box_level
        )
        t_payload_serialize_start = time.perf_counter()
        payload_blob = _serialize_table_payload(table)
        t_payload_serialize_end = time.perf_counter()

        distinct_numbers = set()
        for vec in table.interaction_case_vecs:
            for case_vec_comp in vec:
                distinct_numbers.add(case_vec_comp)
        base = int(len(range(min(distinct_numbers), max(distinct_numbers) + 1)))
        shift = int(-min(distinct_numbers))

        record_values = (
            table_request.dim,
            table_request.kernel_type,
            table_request.q_order,
            table_request.source_box_level,
            table.n_q_points,
            table.quad_order,
            table.n_pairs,
            source_box_extent,
            table_request.source_box_level,
            base,
            shift,
            _TABLE_BUILD_METHOD,
            kernel_bundle.kernel_scale_type,
            payload_blob,
        )

        t_db_write_start = time.perf_counter()
        cache_kwargs = self._kwargs_for_cache_storage(kwargs)
        if _uses_screened_derivative_table(kernel_bundle.sumpy_kernel):
            cache_kwargs["screened_derivative_version"] = 1
        self._write_cache_entry(table_request, record_values, cache_kwargs)
        t_db_write_end = time.perf_counter()

        self.last_compute_timings = {
            "table_build_s": t_compute_end - t_compute_start,
            "payload_serialize_s": t_payload_serialize_end - t_payload_serialize_start,
            "db_write_commit_s": t_db_write_end - t_db_write_start,
            "total_s": t_db_write_end - t_compute_start,
            "payload_bytes": len(payload_blob),
        }

        table.source_box_level = table_request.source_box_level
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
        """Register an externally assembled table for a cache slot.

        Stores a built :class:`~volumential.nearfield_potential_table.\
NearFieldInteractionTable` (for example the product of
        :func:`volumential.rke_table_assembly.\
assemble_windowed_parameterized_table`) under the standard
        ``(dim, kernel_type, q_order, source_box_level)`` cache slot, so that
        subsequent :meth:`get_table` calls load and apply it exactly like a
        direct-built fixed-parameter table.  As for direct builds, the kernel
        parameter itself (e.g. ``lam`` or ``k``) is carried in the stored
        scalar kwargs and validated on load, so a load request with a
        different parameter value misses the cache instead of silently
        returning the wrong table.

        The stored payload keeps the table's compact symmetry-reduced (ORBIT)
        representation and carries a content checksum over the entry IDs and
        values that is verified on every load; the record's build method is
        :data:`EXTERNAL_TABLE_BUILD_METHOD`, so the provenance remains
        distinguishable from a DuffyRadial build.

        :arg table: a built table whose geometry (dimension, quadrature
            order, source-box extent for the requested level under this
            manager's root extent) matches the requested slot.
        :arg provenance: optional dict of scalar provenance entries (e.g.
            certificate fields); stored as ``provenance_<key>`` kwargs.
        :arg kwargs: stored alongside the record like build kwargs; must
            include the kernel parameters the slot's kernel type requires
            (validated exactly as on load).
        :returns: the normalized :class:`TableRequest` of the stored slot.
        """
        if self._read_only:
            raise RuntimeError(
                "register_external_table is not supported in read-only mode"
            )

        table_request = self._normalize_table_request(
            dim=dim,
            kernel_type=kernel_type,
            q_order=q_order,
            source_box_level=source_box_level,
        )
        self._reject_removed_compute_method_kwarg(
            kwargs, "register_external_table"
        )
        self._reject_removed_top_level_duffy_knobs(
            kwargs, "register_external_table"
        )
        self._reject_removed_knl_func_kwarg(kwargs, "register_external_table")

        if not isinstance(table, NearFieldInteractionTable):
            raise TypeError(
                "register_external_table requires a NearFieldInteractionTable"
            )
        if not bool(getattr(table, "is_built", False)):
            raise ValueError("cannot register a table that is not built")
        if int(table.dim) != table_request.dim:
            raise ValueError(
                f"table dimension {int(table.dim)} does not match the "
                f"requested dimension {table_request.dim}"
            )
        if int(table.quad_order) != table_request.q_order:
            raise ValueError(
                f"table quadrature order {int(table.quad_order)} does not "
                f"match the requested q_order {table_request.q_order}"
            )
        expected_extent = self._source_box_extent_for_level(
            table_request.source_box_level
        )
        if not abs(float(table.source_box_extent) - expected_extent) < (
            1e-13 * max(1.0, expected_extent)
        ):
            raise ValueError(
                f"table source-box extent {float(table.source_box_extent):g} "
                f"does not match {expected_extent:g} for source_box_level "
                f"{table_request.source_box_level} under root extent "
                f"{float(self.root_extent):g}"
            )
        expected_n_q_points = table_request.q_order**table_request.dim
        if int(table.n_q_points) != expected_n_q_points or int(
            table.n_pairs
        ) != expected_n_q_points**2:
            raise ValueError(
                "table mode/pair counts do not match the requested "
                "discretization"
            )
        if not np.can_cast(
            np.asarray(table.data if not table.table_data_is_symmetry_reduced
                       else table.get_reduced_table_data()[1]).dtype,
            self.dtype,
            casting="safe",
        ):
            raise ValueError(
                "table data dtype cannot be safely represented by this "
                f"manager's dtype {np.dtype(self.dtype)!r}"
            )
        # The auxiliary arrays are reconstructed into dtype-constrained
        # buffers too, so a complex normalizer on an otherwise float table
        # would register and checksum cleanly and then lose its imaginary
        # part on every reload.
        for _name in _DTYPE_CONSTRAINED_PAYLOAD_ARRAYS:
            _array_dtype = np.asarray(getattr(table, _name)).dtype
            if not np.can_cast(_array_dtype, self.dtype, casting="safe"):
                raise ValueError(
                    f"table {_name} dtype {_array_dtype!s} cannot be safely "
                    f"represented by this manager's dtype "
                    f"{np.dtype(self.dtype)!r}"
                )

        # Resolving the kernel bundle here mirrors the load path exactly, so
        # a registration missing a required kernel parameter (e.g. lam) fails
        # now rather than on first load.
        kernel_bundle = self._resolve_kernel_bundle(
            table_request, kwargs, require_sumpy_kernel=False
        )
        if kernel_bundle.sumpy_kernel is not None:
            self._extract_kernel_parameter_values(
                kernel_bundle.sumpy_kernel, kwargs
            )

        t_register_start = time.perf_counter()
        payload_blob = _serialize_table_payload(table)
        # Checksum exactly what was stored (round-tripped through the
        # serializer), not what the caller handed in, and refuse non-finite
        # payloads: a poisoned registered table would otherwise apply at full
        # direct-warm speed with no build step left to catch it.
        payload = _deserialize_table_payload(payload_blob)
        _checksum_ids, checksum_values = _payload_checksum_arrays(payload)
        if np.asarray(checksum_values).size == 0:
            raise ValueError("cannot register a table with no entry data")
        # Every floating array of the payload, not only the entry values:
        # the List 1 evaluator also consumes q_points and the two
        # normalizer arrays, so a table with finite entries and one nan
        # normalizer would register, checksum cleanly, and produce
        # non-finite solves on every reload with no build step left to
        # catch it.
        entry_value_key = (
            "reduced_data" if "reduced_data" in payload else "data"
        )
        for name in sorted(payload):
            array = np.asarray(payload[name])
            if array.dtype.kind not in "fc":
                continue
            if not np.all(np.isfinite(array)):
                raise ValueError(
                    "cannot register a table with non-finite "
                    + ("entry data" if name == entry_value_key
                       else f"values in '{name}'")
                )

        distinct_numbers = set()
        for vec in table.interaction_case_vecs:
            for case_vec_comp in vec:
                distinct_numbers.add(case_vec_comp)
        base = int(len(range(min(distinct_numbers), max(distinct_numbers) + 1)))
        shift = int(-min(distinct_numbers))

        record_values = (
            table_request.dim,
            table_request.kernel_type,
            table_request.q_order,
            table_request.source_box_level,
            int(table.n_q_points),
            int(table.quad_order),
            int(table.n_pairs),
            expected_extent,
            table_request.source_box_level,
            base,
            shift,
            EXTERNAL_TABLE_BUILD_METHOD,
            kernel_bundle.kernel_scale_type,
            payload_blob,
        )

        cache_kwargs = self._kwargs_for_cache_storage(kwargs)
        cache_kwargs.setdefault("table_provenance", "external_assembly")
        if provenance is not None:
            if not isinstance(provenance, dict):
                raise TypeError("provenance must be a dict of scalars")
            for key, value in provenance.items():
                if value is None:
                    continue
                # validate eagerly so a non-scalar provenance entry fails
                # loudly instead of being dropped by the kwargs writer
                _serialize_scalar(value)
                cache_kwargs[f"provenance_{key}"] = value
        # Last, once every stored kwarg exists: the digest binds the payload
        # to the whole identity it is registered under, so tampering with
        # any of it -- a kernel parameter, the build config, the recorded
        # provenance -- invalidates the entry instead of silently
        # re-labelling the table.
        cache_kwargs["external_payload_checksum"] = (
            _external_registration_checksum(
                payload,
                table_request,
                cache_kwargs,
                {
                    "n_q_points": int(table.n_q_points),
                    "quad_order": int(table.quad_order),
                    "n_pairs": int(table.n_pairs),
                    # SQLite REAL round-trips a float64 exactly, but the
                    # column is only float when what goes in is
                    "source_box_extent": float(expected_extent),
                    "case_encoding_base": base,
                    "case_encoding_shift": shift,
                    "build_method": EXTERNAL_TABLE_BUILD_METHOD,
                    "kernel_type_cached": kernel_bundle.kernel_scale_type,
                },
            )
        )

        self._write_cache_entry(table_request, record_values, cache_kwargs)

        self.last_register_timings = {
            "total_s": time.perf_counter() - t_register_start,
            "payload_bytes": len(payload_blob),
        }

        return table_request

    def _write_cache_entry(self, table_request, record_values, cache_kwargs):
        """Publish the table payload and its build parameters together."""
        # Keep earlier work on this connection intact if the write fails.
        # On success, commit before returning as both public writers promise.
        conn = self.datafile
        had_transaction = conn.in_transaction
        conn.execute("SAVEPOINT table_cache_entry")
        try:
            self._upsert_record(record_values)
            self._store_record_kwargs(table_request, cache_kwargs)
            conn.commit()
        except BaseException:
            if had_transaction and conn.in_transaction:
                conn.execute("ROLLBACK TO table_cache_entry")
                conn.execute("RELEASE table_cache_entry")
            else:
                # SQLite may already have rolled back on an I/O error.
                conn.rollback()
            raise

    def _upsert_record(self, record_values):
        self.datafile.execute(
            """
            INSERT INTO nearfield_cache (
                dim, kernel_type, q_order, source_box_level,
                n_q_points, quad_order, n_pairs,
                source_box_extent, source_box_level_stored,
                case_encoding_base, case_encoding_shift,
                build_method, kernel_type_cached, payload
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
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


# }}} End table dataset manager class

# vim: filetype=pyopencl:foldmethod=marker
