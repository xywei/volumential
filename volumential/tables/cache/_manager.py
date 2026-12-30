# SPDX-License-Identifier: MIT
"""NearFieldInteractionTableManager implementation."""

from __future__ import annotations

import json
import numbers
import os
import sqlite3
import sys
import tempfile
import time
import warnings
import zipfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from volumential.tables.cache._payload import (
    _build_table_payload_dict,
    _coerce_sqlite_int,
    _describe_slot,
    _deserialize_table_payload,
    _external_registration_checksum,
    _float64_table_as_dtype,
    _is_duffy_build_method,
    _normalize_symmetry_source_direction,
    _payload_checksum_arrays,
    _refuse_unverified_build_routing,
    _resolve_decompress_workers,
    _serialize_scalar,
    _serialize_table_payload,
    _sqlite_uri,
    _table_exceeds_dtype_range,
    _unsafe_payload_dtype,
    _validate_builder,
)
from volumential.tables.cache._routing_mixin import _TableCacheRoutingMixin
from volumential.tables.cache._sqlite_mixin import _TableCacheSQLiteMixin
from volumential.tables.cache._types import (
    _ACCEPTED_BUILD_METHODS,
    _CHECKSUMMED_RECORD_FIELDS,
    _IDENTITY_CAST_DTYPES,
    _MAXWELL_WAVE_NUMBER_KEY,
    _PAYLOAD_OWNED_ATTRIBUTES,
    _SUPPORTED_KERNELS,
    _TABLE_BUILD_METHOD,
    TableRequest,
    logger,
)
from volumential.tables.orbits import _cached_list1_gallery, _make_case_encoder
from volumential.tables.table import (
    EXTERNAL_TABLE_BUILD_METHOD,
    NearFieldInteractionTable,
    _require_integrable_duffy_kernel,
)


def _uses_screened_derivative_table_lazy(sknl) -> bool:
    """Return ``True`` when *sknl* uses screened derivative table routing."""
    if sknl is None:
        return False
    try:
        from volumential.kernels.free_space import _uses_screened_derivative_table
    except ImportError:
        return False
    return bool(_uses_screened_derivative_table(sknl))


def _uses_tensor_component_symmetry_lazy(sknl) -> bool:
    """Return ``True`` when *sknl* uses tensor-component symmetry rules."""
    if sknl is None:
        return False
    try:
        from volumential.kernels.free_space import _uses_tensor_component_symmetry
    except ImportError:
        return False
    return bool(_uses_tensor_component_symmetry(sknl))


def _maxwell_wave_number_lazy(sknl):
    """Return the Maxwell wave number for *sknl*, or ``None``."""
    if sknl is None:
        return None
    try:
        from volumential.kernels.free_space import maxwell_wave_number
    except ImportError:
        return None
    return maxwell_wave_number(sknl)


def _is_cahn_hilliard_kernel(base_knl) -> bool:
    """Return ``True`` when *base_knl* is a ``CahnHilliardKernel`` instance."""
    if base_knl is None:
        return False
    try:
        from volumential.kernels.free_space import CahnHilliardKernel
    except ImportError:
        return False
    return isinstance(base_knl, CahnHilliardKernel)


def _current_serialize_table_payload():
    pkg = sys.modules.get("volumential.tables.cache")
    if pkg is not None:
        fn = getattr(pkg, "_serialize_table_payload", None)
        if fn is not None:
            return fn
    return _serialize_table_payload


def _current_deserialize_table_payload():
    pkg = sys.modules.get("volumential.tables.cache")
    if pkg is not None:
        fn = getattr(pkg, "_deserialize_table_payload", None)
        if fn is not None:
            return fn
    return _deserialize_table_payload


class NearFieldInteractionTableManager(
    _TableCacheSQLiteMixin, _TableCacheRoutingMixin
):
    """Manages SQLite-cached construction, lookup, and external registration of
    :class:`~volumential.tables.table.NearFieldInteractionTable` objects.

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
                conn = sqlite3.connect(
                    _sqlite_uri(self.filename, "rwc"), uri=True
                )
            except sqlite3.OperationalError:
                self._read_only = True
                conn = sqlite3.connect(
                    _sqlite_uri(self.filename, "ro"), uri=True
                )
        else:
            self._read_only = bool(read_only)
            mode = "ro" if self._read_only else "rwc"
            conn = sqlite3.connect(_sqlite_uri(self.filename, mode), uri=True)

        self.datafile = conn
        self.datafile.row_factory = sqlite3.Row
        self._configure_connection(conn)
        self._init_schema()
        self._initialize_root_extent()

    # {{{ public cache interface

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

        Supports ``builder`` in ``("auto", "identity", "duffy")`` and returns
        ``(table, is_recomputed)``.  ``"auto"`` builds the pairs of
        :data:`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS`
        by the identity builder where it builds the request, assembles the
        kernels of :mod:`~volumential.tables.recipes` (source derivatives, the
        Stokeslet, the Kelvin displacement, their stresses and others) from
        identity-built tables, which it caches as well, assembles Helmholtz and
        Yukawa potentials from windowed channels
        (:mod:`~volumential.tables.windowed_rke`), one record for each
        parameter value, and builds everything else by Duffy quadrature.  It
        warns where a Helmholtz or Yukawa potential is outside the windowed
        builder's limits.  A record of the first three kinds holds double
        precision values; a ``float32`` or ``complex64`` request gets them
        cast.
        """
        req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        return self.get_table_from_request(
            req,
            force_recompute=force_recompute,
            queue=queue,
            builder=builder,
            **kwargs,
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
        rkw = dict(kwargs)
        req = self._coerce_table_request(table_request)
        is_recomputed = False
        asked = (req, builder, rkw)
        req, rkw, superseded = self._slot_and_options(
            req, builder, rkw, replace_duffy=not self._read_only
        )

        exists, stored_bm = self._record_build_method(req)
        auto_method = (
            self._automatic_build_method(req, rkw) if builder == "auto" else None
        )
        replace_duffy = (
            auto_method is not None
            and exists
            and not force_recompute
            and not self._read_only
            and _is_duffy_build_method(stored_bm)
        )
        if replace_duffy:
            logger.warning(
                "Replacing the cached table %s, built by Duffy quadrature, "
                "by the automatic builder's %s build",
                _describe_slot(asked[0]),
                auto_method,
            )
        elif superseded:
            logger.warning(
                "Replacing the cached table %s, built by Duffy quadrature, "
                "by the automatic builder's %s build "
                "for automatic requests, stored as %r; "
                "the Duffy record stays for builder='duffy'",
                _describe_slot(asked[0]),
                auto_method,
                req.kernel_type,
            )

        if exists and not force_recompute and not replace_duffy:
            try:
                table = self._load_saved_table_for_request(
                    req, builder=builder, **rkw
                )
            except KeyError as exc:
                if self._read_only:
                    raise RuntimeError(
                        "Cached table data is unavailable in read-only mode."
                    ) from exc
                is_recomputed = True
                self._warn_of_duffy_fallback(*asked)
                table = self._compute_and_update_table_for_request(
                    req,
                    queue=queue,
                    builder=builder,
                    **self._rebuild_kwargs(req, builder, rkw),
                )
            else:
                if (
                    self._read_only
                    and auto_method is not None
                    and _is_duffy_build_method(table.build_method)
                ):
                    warnings.warn(
                        f"The read-only table cache {self.filename} holds a table "
                        f"{_describe_slot(req)} built by Duffy quadrature, which "
                        f"the automatic builder builds by the {auto_method} "
                        "builder; serving the cached Duffy table. Open the cache "
                        "writable to replace it once, or pass builder='duffy' to "
                        "ask for the Duffy table.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                elif _is_duffy_build_method(table.build_method):
                    self._warn_of_duffy_fallback(*asked, from_cache=True)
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
                req,
                queue=queue,
                builder=builder,
                force_recompute=force_recompute,
                **kw,
            )

        self.last_get_table_timings = {
            "total_s": time.perf_counter() - t0,
            "is_recomputed": bool(is_recomputed),
            "compute": self.last_compute_timings if is_recomputed else None,
            "load": self.last_load_timings if not is_recomputed else None,
        }
        self._attach_runtime_table_metadata(table, req, rkw)
        return table, is_recomputed

    def load_saved_table(
        self, dim, kernel_type, q_order, source_box_level=0, **kwargs
    ):
        """Load an existing cached table without triggering a rebuild."""
        return self.load_saved_table_from_request(
            TableRequest.from_args(dim, kernel_type, q_order, source_box_level),
            **kwargs,
        )

    def load_saved_table_from_request(self, table_request, **kwargs):
        """Load an existing cached table identified by *table_request*."""
        kwargs = dict(kwargs)
        builder = kwargs.pop("builder", "auto")
        req, options, _ = self._slot_and_options(
            self._coerce_table_request(table_request), builder, kwargs
        )
        return self._load_saved_table_for_request(req, builder=builder, **options)

    def load_saved_tables_parallel(
        self, table_requests, *, max_workers=None, builder="auto", **kwargs
    ):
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
            bundle, blob = self._prepare_saved_record(
                req, rec, lkw, builder, options
            )
            fetched.append((req, rec, lkw, bundle, blob, options))

        blobs = [f[4] for f in fetched]
        total_bytes = sum(len(memoryview(b).cast("B")) for b in blobs)
        workers = _resolve_decompress_workers(len(blobs), total_bytes, max_workers)
        deserialize = _current_deserialize_table_payload()

        def _unpack(blob):
            try:
                return deserialize(
                    blob, max_workers=1 if workers > 1 else max_workers
                )
            except (
                OSError,
                EOFError,
                TypeError,
                ValueError,
                zipfile.BadZipFile,
            ) as exc:
                raise KeyError("table cache payload is corrupted") from exc

        if workers <= 1:
            payloads = [_unpack(b) for b in blobs]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                payloads = list(ex.map(_unpack, blobs))

        return [
            self._materialize_saved_table(
                req, rec, lkw, pl, bundle, table_dtype, builder, options
            )
            for (req, rec, lkw, bundle, _, options), pl in zip(
                fetched, payloads, strict=True
            )
        ]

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
        """Build a near-field table and store it in the SQLite cache."""
        return self.compute_and_update_table_for_request(
            TableRequest.from_args(dim, kernel_type, q_order, source_box_level),
            cl_ctx=cl_ctx,
            queue=queue,
            builder=builder,
            **kwargs,
        )

    def compute_and_update_table_for_request(
        self,
        table_request,
        cl_ctx=None,
        queue=None,
        builder="auto",
        force_recompute=False,
        **kwargs,
    ):
        """Build and cache the table identified by *table_request*."""
        req = self._coerce_table_request(table_request)
        self._warn_of_duffy_fallback(req, builder, kwargs)
        req, options, _ = self._slot_and_options(
            req, builder, dict(kwargs), replace_duffy=True
        )
        return self._compute_and_update_table_for_request(
            req,
            cl_ctx=cl_ctx,
            queue=queue,
            builder=builder,
            force_recompute=force_recompute,
            **options,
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
            SUPPORTED_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS
        ):
            return
        if sknl != self.get_sumpy_kernel(req.dim, req.kernel_type):
            raise KeyError(
                "cached table was built by the identity for another kernel"
            )

    def _casts_float64_record(self, req, loaded_kwargs, builder, kwargs):
        """Whether a double precision record is cast to the narrower dtype.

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
        """*kwargs* without kernel arguments checked here for a recipe record.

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
            recipe is None
            or recipe.dim != req.dim
            or loaded_kwargs.get("provenance_terms") != recipe.expression
        ):
            raise KeyError("cached table was assembled for another kernel")
        names = recipe_argument_names(kwargs.get("sumpy_knl"))
        if not names:
            return kwargs

        out = {
            k: v
            for k, v in kwargs.items()
            if k not in {"kernel_extra_kwargs", *names}
        }
        if recipe.source_direction is not None:
            out["symmetry_source_direction"] = recipe.source_direction
        return out

    def _populate_table_from_payload(
        self, req, record, payload, kernel_bundle, table_dtype, allow_cast=False
    ):
        unsafe = None if allow_cast else _unsafe_payload_dtype(payload, table_dtype)
        if unsafe is not None:
            raise KeyError(
                f"cached table {unsafe[0]} dtype {unsafe[1]!s} cannot be safely "
                f"cast to {table_dtype!s}"
            )
        base = _coerce_sqlite_int(
            record["case_encoding_base"], "case_encoding_base"
        )
        shift = _coerce_sqlite_int(
            record["case_encoding_shift"], "case_encoding_shift"
        )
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
                quad_order=req.q_order,
                dim=req.dim,
                dtype=table_dtype,
                build_method=_TABLE_BUILD_METHOD,
                kernel_func=kernel_bundle.kernel_func,
                kernel_type=kernel_bundle.kernel_scale_type,
                sumpy_kernel=kernel_bundle.sumpy_kernel,
                derive_kernel_func=False,
                source_box_extent=self._source_box_extent_for_level(
                    req.source_box_level
                ),
                precomputed_q_points=payload["q_points"],
                _precomputed_gallery=(
                    gallery_arr.tolist(),
                    case_encode,
                    ci_arr.astype(int, copy=True),
                ),
                **extra,
            )
            assert abs(table.source_box_extent - record["source_box_extent"]) < 1e-15
            assert req.source_box_level == record["source_box_level_stored"]

            with np.errstate(over="ignore" if allow_cast else "warn"):
                if "data" in payload:
                    table.data[:] = payload["data"]
                elif "reduced_entry_ids" in payload and "reduced_data" in payload:
                    table.set_reduced_table_data(
                        payload["reduced_entry_ids"], payload["reduced_data"]
                    )
                else:
                    raise KeyError("payload is missing table data arrays")
            if allow_cast and _table_exceeds_dtype_range(table):
                raise KeyError(
                    f"cached table entries exceed the range of "
                    f"{np.dtype(table_dtype)!s}"
                )

            table.mode_normalizers[:] = payload["mode_normalizers"]
            table.kernel_exterior_normalizers[:] = payload[
                "kernel_exterior_normalizers"
            ]
            table.symmetry_source_direction = (
                np.asarray(payload["symmetry_source_direction"], dtype=np.float64)
                if "symmetry_source_direction" in payload
                else None
            )
            if "table_data_is_symmetry_reduced" in payload:
                table.table_data_is_symmetry_reduced = bool(
                    payload["table_data_is_symmetry_reduced"][0]
                )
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
        table.build_method = (
            bm if bm in _ACCEPTED_BUILD_METHODS else _TABLE_BUILD_METHOD
        )
        table.kernel_type_cached = record["kernel_type_cached"]
        return table

    def _validate_loaded_table_metadata(
        self, req, record, loaded_kwargs, payload, kernel_bundle, table, kwargs
    ):
        bm = record["build_method"]
        sknl = kernel_bundle.sumpy_kernel
        if loaded_kwargs.get("provenance_method") == "identity":
            self._refuse_identity_record_of_another_kernel(req, kwargs)
        if bm != EXTERNAL_TABLE_BUILD_METHOD:
            _require_integrable_duffy_kernel(sknl)
            if (
                _uses_screened_derivative_table_lazy(sknl)
                and loaded_kwargs.get("screened_derivative_version") != 1
            ):
                raise KeyError(
                    "cached 2D screened derivative predates corrected build"
                )
            if (
                _uses_tensor_component_symmetry_lazy(sknl)
                and loaded_kwargs.get("tensor_symmetry_version") != 1
            ):
                raise KeyError(
                    "cached tensor-component table predates corrected symmetry "
                    "rules; rebuild required"
                )

        if (
            "reduced_entry_ids" in payload
            and _uses_tensor_component_symmetry_lazy(sknl)
            and not table.has_entry_data_for_full_indices(
                table._get_invariant_entry_ids()
            )
        ):
            raise KeyError(
                "cached compact tensor-component table is missing required orbit "
                "representatives; rebuild required"
            )

        stored_ck = loaded_kwargs.get("external_payload_checksum")
        if stored_ck is None and bm == EXTERNAL_TABLE_BUILD_METHOD:
            raise KeyError(
                "externally registered table is missing its payload checksum"
            )
        if stored_ck is not None:
            computed = _external_registration_checksum(
                payload,
                req,
                loaded_kwargs,
                {n: record[n] for n in _CHECKSUMMED_RECORD_FIELDS},
            )
            if computed != stored_ck:
                raise KeyError("externally registered table payload failed checksum")

        req_sym = _normalize_symmetry_source_direction(
            kwargs.get("symmetry_source_direction")
        )
        loaded_sym_json = loaded_kwargs.get("symmetry_source_direction_json")
        loaded_sym = None
        if loaded_sym_json is not None:
            try:
                loaded_sym = _normalize_symmetry_source_direction(
                    json.loads(loaded_sym_json)
                )
            except Exception as exc:
                raise KeyError(
                    "malformed symmetry_source_direction metadata"
                ) from exc
        if req_sym != loaded_sym:
            raise KeyError("cached symmetry_source_direction mismatch")

        req_cfg_json = self._build_config_json(kwargs)
        if (
            req_cfg_json is not None
            and loaded_kwargs.get("build_config_json") != req_cfg_json
        ):
            try:
                cfg = self._decode_build_config(
                    loaded_kwargs.get("build_config_json")
                )
                norm = (
                    self._build_config_json({"build_config": cfg})
                    if cfg is not None
                    else None
                )
            except Exception:
                norm = None
            if norm != req_cfg_json:
                raise KeyError("cached build_config mismatch")

        from volumential.tables.windowed_rke import scalar_kernel_parameter

        kernel_parameters = self._extract_kernel_parameter_values(sknl, kwargs)
        for pname, pval in kernel_parameters.items():
            # exactly: another parameter value is another table
            lval = scalar_kernel_parameter(
                self._recorded_kernel_parameter(loaded_kwargs, pname)
            )
            if lval is None or lval != scalar_kernel_parameter(pval):
                raise KeyError(f"cached kernel parameter {pname!r} mismatch")
        self._require_windowed_parameter(req, loaded_kwargs, kwargs)
        wave_number = scalar_kernel_parameter(
            _maxwell_wave_number_lazy(kwargs.get("sumpy_knl"))
        )
        recorded = scalar_kernel_parameter(
            loaded_kwargs.get(_MAXWELL_WAVE_NUMBER_KEY)
        )
        if (
            wave_number is not None
            and recorded is not None
            and recorded != wave_number
        ):
            raise KeyError("cached table was built for another wave number")

        req_kextra = kwargs.get("kernel_extra_kwargs")
        if req_kextra is not None:
            if not isinstance(req_kextra, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            for kname, kval in req_kextra.items():
                if kval is None or kname in kernel_parameters:
                    continue
                lval = loaded_kwargs.get(
                    f"kernel_arg:{kname}", loaded_kwargs.get(kname)
                )
                if lval is None or (
                    not self._kernel_parameter_values_match(lval, kval)
                    if (
                        isinstance(kval, numbers.Number)
                        and not isinstance(kval, bool)
                    )
                    else lval != kval
                ):
                    raise KeyError(f"cached kernel argument {kname!r} mismatch")

        base_knl = (
            sknl.get_base_kernel()
            if sknl is not None and hasattr(sknl, "get_base_kernel")
            else sknl
        )
        if _is_cahn_hilliard_kernel(base_knl):
            for ch_key in ("b", "c", "approx_at_origin"):
                rp = kwargs.get(ch_key) is not None
                lp_ = loaded_kwargs.get(ch_key) is not None
                if rp != lp_ or (
                    rp
                    and not self._kernel_parameter_values_match(
                        loaded_kwargs[ch_key], kwargs[ch_key]
                    )
                ):
                    raise KeyError(
                        f"cached Cahn-Hilliard coefficient {ch_key!r} mismatch"
                    )

    def _require_windowed_parameter(self, req, loaded_kwargs, kwargs):
        """Refuse a parameter slot's record when the kernel carries another value."""
        windowed, _ = self._windowed_request(req, "auto", kwargs)
        if windowed is None or req.kernel_type != windowed.table.cache_name:
            return
        from volumential.tables.windowed_rke import (
            kernel_parameter_name,
            scalar_kernel_parameter,
        )

        recorded = self._recorded_kernel_parameter(
            loaded_kwargs, kernel_parameter_name(windowed.kernel)
        )
        if scalar_kernel_parameter(recorded) != windowed.table.parameter:
            raise KeyError("cached table was built for another parameter value")

    def _materialize_saved_table(
        self,
        req,
        record,
        loaded_kwargs,
        payload,
        kernel_bundle,
        table_dtype,
        builder,
        kwargs,
    ):
        table = self._populate_table_from_payload(
            req,
            record,
            payload,
            kernel_bundle,
            table_dtype,
            allow_cast=self._casts_float64_record(
                req, loaded_kwargs, builder, kwargs
            ),
        )
        kwargs = self._kwargs_in_recipe_terms(req, loaded_kwargs, builder, kwargs)
        self._validate_loaded_table_metadata(
            req, record, loaded_kwargs, payload, kernel_bundle, table, kwargs
        )
        for k, v in loaded_kwargs.items():
            if k not in _PAYLOAD_OWNED_ATTRIBUTES and not k.startswith(
                "kernel_arg:"
            ):
                setattr(table, k, v)
        _refuse_unverified_build_routing(table, req, record["build_method"])
        table.is_built = True
        return table

    def _load_saved_table_for_request(self, req, builder="auto", **kwargs):
        t0 = time.perf_counter()
        builder = _validate_builder(builder)
        record, loaded_kwargs = self._load_record_with_kwargs(req)
        t_fetch = time.perf_counter()
        bundle, blob = self._prepare_saved_record(
            req, record, loaded_kwargs, builder, kwargs
        )
        table_dtype = self._resolve_table_dtype(kwargs)
        t_d0 = time.perf_counter()
        deserialize = _current_deserialize_table_payload()
        try:
            payload = deserialize(blob)
        except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as exc:
            raise KeyError("table cache payload is corrupted") from exc
        t_d1 = time.perf_counter()
        table = self._materialize_saved_table(
            req, record, loaded_kwargs, payload, bundle, table_dtype, builder, kwargs
        )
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
        """The identity-built float64 table of a recipe's base.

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
                base_req,
                force_recompute=force_recompute,
                builder="auto",
                dtype=np.float64,
                identity_config=identity_config,
            )
            if getattr(table, "provenance_method", None) == "identity":
                return table
        from volumential.tables.identity import build_identity_table

        return build_identity_table(
            base_req.dim,
            base_req.kernel_type,
            base_req.q_order,
            source_box_level=base_req.source_box_level,
            root_extent=float(self.root_extent),
            config=identity_config,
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
                TableRequest.from_args(
                    req.dim, base, req.q_order, req.source_box_level
                ),
                kwargs.get("identity_config"),
                force_recompute,
            )
            base_tables_s += time.perf_counter() - t_a
            return base_table

        # one base at a time: at high order each is several GB
        table, provenance = assemble_recipe_table(
            recipe,
            kernel,
            req.q_order,
            take_base,
            source_box_level=req.source_box_level,
            root_extent=float(self.root_extent),
            kernel_scale_type=self.get_kernel_function_type(
                req.dim, req.kernel_type
            ),
        )
        t_b = time.perf_counter()
        table.case_encoding_base, table.case_encoding_shift = (
            self._case_encoding_params(table)
        )
        table.kernel_func = self._resolve_kernel_bundle(
            req, {**kwargs, "sumpy_knl": kernel}, require_sumpy_kernel=True
        ).kernel_func
        self.register_external_table(
            req.dim,
            req.kernel_type,
            req.q_order,
            table,
            source_box_level=req.source_box_level,
            provenance=provenance,
            sumpy_knl=kernel,
            symmetry_source_direction=recipe.source_direction,
            kernel_extra_kwargs=kernel_arguments_from_options(kernel, kwargs)
            or None,
            # the record keeps double precision whatever dtype is asked for
            dtype=np.result_type(np.float64, table_dtype).type,
        )
        t_r = time.perf_counter()
        if np.dtype(table.dtype) != np.dtype(table_dtype):
            table = _float64_table_as_dtype(table, table_dtype)
        self.last_compute_timings = {
            "table_build_s": t_b - t0,
            "base_tables_s": base_tables_s,
            "payload_serialize_s": 0.0,
            "db_write_commit_s": t_r - t_b,
            "total_s": t_r - t0,
            "payload_bytes": int(
                (self.last_register_timings or {}).get("payload_bytes", 0)
            ),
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
                windowed.table,
                req.q_order,
                kernel=windowed.kernel,
                source_box_level=req.source_box_level,
                root_extent=float(self.root_extent),
                force_channel_recompute=force_recompute,
            )
        t_b = time.perf_counter()
        table.case_encoding_base, table.case_encoding_shift = (
            self._case_encoding_params(table)
        )
        table.kernel_func = self._resolve_kernel_bundle(
            req, options, require_sumpy_kernel=True
        ).kernel_func
        self.register_external_table(
            req.dim,
            req.kernel_type,
            req.q_order,
            table,
            source_box_level=req.source_box_level,
            provenance=provenance,
            # the record keeps double precision whatever dtype is asked for
            **{**options, "dtype": np.result_type(table.dtype, table_dtype).type},
        )
        t_r = time.perf_counter()
        if np.dtype(table.dtype) != np.dtype(table_dtype):
            table = _float64_table_as_dtype(table, table_dtype)
        self.last_compute_timings = {
            "table_build_s": t_b - t0,
            "payload_serialize_s": 0.0,
            "db_write_commit_s": t_r - t_b,
            "total_s": t_r - t0,
            "payload_bytes": int(
                (self.last_register_timings or {}).get("payload_bytes", 0)
            ),
            "builder": "windowed",
        }
        return table

    def _compute_and_update_table_for_request(
        self,
        req,
        cl_ctx=None,
        queue=None,
        builder="auto",
        force_recompute=False,
        **kwargs,
    ):
        recipe = self._recipe_for_request(req, builder, kwargs)
        if recipe is not None:
            return self._assemble_and_store_recipe_table(
                req, recipe, force_recompute, kwargs
            )

        windowed, _ = self._windowed_request(req, builder, kwargs)
        if windowed is not None:
            return self._build_and_store_windowed_table(
                req, windowed, force_recompute
            )

        if self._should_use_identity_builder(req, builder, kwargs):
            from volumential.tables.identity import build_identity_table

            table_dtype = self._resolve_table_dtype(kwargs)
            t0 = time.perf_counter()
            table, cert = build_identity_table(
                req.dim,
                req.kernel_type,
                req.q_order,
                source_box_level=req.source_box_level,
                root_extent=float(self.root_extent),
                config=kwargs.get("identity_config"),
            )
            t_b = time.perf_counter()
            table.case_encoding_base, table.case_encoding_shift = (
                self._case_encoding_params(table)
            )
            t_r0 = time.perf_counter()
            self.register_external_table(
                req.dim,
                req.kernel_type,
                req.q_order,
                table,
                source_box_level=req.source_box_level,
                provenance=cert.as_provenance(),
                # the record keeps the build's double precision
                dtype=np.result_type(np.float64, table_dtype).type,
            )
            t_r1 = time.perf_counter()
            if np.dtype(table.dtype) != np.dtype(table_dtype):
                table = _float64_table_as_dtype(table, table_dtype)
            self.last_compute_timings = {
                "table_build_s": t_b - t0,
                "payload_serialize_s": 0.0,
                "db_write_commit_s": t_r1 - t_r0,
                "total_s": t_r1 - t0,
                "payload_bytes": int(
                    (self.last_register_timings or {}).get("payload_bytes", 0)
                ),
                "builder": "identity",
            }
            return table

        bundle = self._resolve_kernel_bundle(req, kwargs, require_sumpy_kernel=True)
        table_dtype = self._resolve_table_dtype(kwargs)
        init_kw = dict(self.table_extra_kwargs)
        build_kw = dict(kwargs)
        build_kw.pop("dtype", None)
        build_kw.pop("identity_config", None)
        sym_dir = build_kw.pop("symmetry_source_direction", None)
        if sym_dir is not None:
            init_kw["symmetry_source_direction"] = sym_dir

        extent = self._source_box_extent_for_level(req.source_box_level)
        table = NearFieldInteractionTable(
            dim=req.dim,
            quad_order=req.q_order,
            dtype=table_dtype,
            kernel_func=bundle.kernel_func,
            kernel_type=bundle.kernel_scale_type,
            sumpy_kernel=bundle.sumpy_kernel,
            derive_kernel_func=False,
            build_method=_TABLE_BUILD_METHOD,
            source_box_extent=extent,
            **init_kw,
        )
        t_b0 = time.perf_counter()
        table.build_table(cl_ctx=cl_ctx, queue=queue, **build_kw)
        t_b1 = time.perf_counter()
        assert table.is_built

        ckw = self._kwargs_for_cache_storage(kwargs)
        if _uses_screened_derivative_table_lazy(bundle.sumpy_kernel):
            ckw["screened_derivative_version"] = 1
        if _uses_tensor_component_symmetry_lazy(bundle.sumpy_kernel):
            ckw["tensor_symmetry_version"] = 1

        if self._keeps_record_from_duffy_build(req, kwargs):
            logger.info(
                "Built the table %s by Duffy quadrature without storing it: "
                "keeping automatic builder's record",
                _describe_slot(req),
            )
            payload_bytes = 0
            t_s0 = t_s1 = t_w0 = t_w1 = time.perf_counter()
        else:
            serialize = _current_serialize_table_payload()
            t_s0 = time.perf_counter()
            blob = serialize(table)
            t_s1 = time.perf_counter()
            payload_bytes = len(blob)
            base, shift = self._case_encoding_params(table)
            rec_vals = (
                req.dim,
                req.kernel_type,
                req.q_order,
                req.source_box_level,
                int(table.n_q_points),
                int(table.quad_order),
                int(table.n_pairs),
                float(extent),
                req.source_box_level,
                base,
                shift,
                _TABLE_BUILD_METHOD,
                bundle.kernel_scale_type,
                blob,
            )
            t_w0 = time.perf_counter()
            self._write_cache_entry(req, rec_vals, ckw)
            t_w1 = time.perf_counter()

        self.last_compute_timings = {
            "table_build_s": t_b1 - t_b0,
            "payload_serialize_s": t_s1 - t_s0,
            "db_write_commit_s": t_w1 - t_w0,
            "total_s": t_w1 - t_b0,
            "payload_bytes": payload_bytes,
            "builder": "duffy",
        }
        table.source_box_level = req.source_box_level
        table.kernel_type_cached = bundle.kernel_scale_type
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
        """Register an externally assembled table (e.g. windowed RKE or identity)."""
        if self._read_only:
            raise RuntimeError(
                "register_external_table is not supported in read-only mode"
            )
        req = TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        if not isinstance(table, NearFieldInteractionTable):
            raise TypeError(
                "register_external_table requires a NearFieldInteractionTable"
            )
        if not bool(getattr(table, "is_built", False)):
            raise ValueError("cannot register a table that is not built")
        if int(table.dim) != req.dim or int(table.quad_order) != req.q_order:
            raise ValueError("table discretization does not match request")

        exp_ext = self._source_box_extent_for_level(req.source_box_level)
        if not abs(float(table.source_box_extent) - exp_ext) < 1e-13 * max(
            1.0, exp_ext
        ):
            raise ValueError(
                f"table source_box_extent {float(table.source_box_extent):g} "
                f"does not match expected {exp_ext:g}"
            )
        exp_nq = req.q_order**req.dim
        if int(table.n_q_points) != exp_nq or int(table.n_pairs) != exp_nq**2:
            raise ValueError("table mode/pair counts do not match request")
        garr = np.asarray(table.interaction_case_vecs)
        if garr.shape != (int(table.n_cases), req.dim):
            raise ValueError(
                f"table interaction_case_vecs shape {garr.shape} "
                f"does not match expected {(int(table.n_cases), req.dim)}"
            )

        bundle = self._resolve_kernel_bundle(req, kwargs, require_sumpy_kernel=False)
        self._extract_kernel_parameter_values(bundle.sumpy_kernel, kwargs)
        table_dtype = self._resolve_table_dtype(kwargs)

        t0 = time.perf_counter()
        payload = _build_table_payload_dict(table)
        unsafe = _unsafe_payload_dtype(payload, table_dtype)
        if unsafe is not None:
            raise ValueError(
                f"table {unsafe[0]} dtype {unsafe[1]!s} cannot be safely "
                f"represented by manager dtype {table_dtype!r}"
            )
        if np.asarray(_payload_checksum_arrays(payload)[1]).size == 0:
            raise ValueError("cannot register a table with no entry data")
        for name in sorted(payload):
            arr = np.asarray(payload[name])
            if arr.dtype.kind in "fc" and not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"cannot register a table with non-finite values in '{name}'"
                )
        serialize = _current_serialize_table_payload()
        blob = serialize(table, _payload=payload)

        base, shift = self._case_encoding_params(table)
        rec_fields = {
            "n_q_points": int(table.n_q_points),
            "quad_order": int(table.quad_order),
            "n_pairs": int(table.n_pairs),
            "source_box_extent": float(exp_ext),
            "case_encoding_base": base,
            "case_encoding_shift": shift,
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
        ckw["external_payload_checksum"] = _external_registration_checksum(
            payload, req, ckw, rec_fields
        )

        rec_vals = (
            req.dim,
            req.kernel_type,
            req.q_order,
            req.source_box_level,
            rec_fields["n_q_points"],
            rec_fields["quad_order"],
            rec_fields["n_pairs"],
            rec_fields["source_box_extent"],
            req.source_box_level,
            base,
            shift,
            EXTERNAL_TABLE_BUILD_METHOD,
            bundle.kernel_scale_type,
            blob,
        )
        self._write_cache_entry(req, rec_vals, ckw)
        self.last_register_timings = {
            "total_s": time.perf_counter() - t0,
            "payload_bytes": len(blob),
        }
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
        spec = CovariantDerivativeOrbitSpec(
            dim=d, order=ord_i, symmetric=bool(symmetric)
        )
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
                if component_kernel_types is not None
                and comp in component_kernel_types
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
                        if component_kernel_types is not None
                        and comp in component_kernel_types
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
                "full_matrix_compression_factor": spec.compression_factor(
                    full_matrix=True
                ),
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
        """  # noqa: E501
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
