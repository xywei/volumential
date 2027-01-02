# SPDX-License-Identifier: MIT
"""NearFieldInteractionTableManager implementation."""

from __future__ import annotations

import json
import numbers
import os
import sqlite3
import tempfile
import time
import warnings

import numpy as np

from volumential.tables import table as _tbl
from volumential.tables.cache import _payload as _pl, _types as _t
from volumential.tables.cache._routing_mixin import (
    _kextra_mapping,
    _maxwell_wave_number_lazy,
    _TableCacheRoutingMixin,
)
from volumential.tables.cache._sqlite_mixin import _TableCacheSQLiteMixin
from volumential.tables.orbits import _cached_list1_gallery, _make_case_encoder


_DUFFY_VERSION_GUARDS = (
    ("_uses_screened_derivative_table", "screened_derivative_version",
     "cached 2D screened derivative predates corrected build"),
    ("_uses_tensor_component_symmetry", "tensor_symmetry_version",
     "cached tensor-component table predates corrected symmetry rules"),
)
_PAYLOAD_SCALAR_RESTORE = (
    ("table_data_is_symmetry_reduced", lambda a: bool(a[0])),
    ("build_routing", lambda a: str(a[0])),
    ("build_fallback_reason", lambda a: str(a[0])),
    ("builder_revision", lambda a: int(a.item())),
)

def _fs_flag(name: str, obj) -> bool:
    fn = None if obj is None else _pl._free_space_attr(name)
    return bool(fn and fn(obj))
def _is_cahn_hilliard_kernel(base_knl) -> bool:
    cls = None if base_knl is None else _pl._free_space_attr("CahnHilliardKernel")
    return bool(cls is not None and isinstance(base_knl, cls))

class NearFieldInteractionTableManager(
    _TableCacheSQLiteMixin, _TableCacheRoutingMixin
):
    """SQLite-backed manager for constructing, caching, and registering
    :class:`~volumential.tables.table.NearFieldInteractionTable` objects.
    """

    def __init__(
        self, dataset_filename="nft.sqlite", root_extent=1,
        dtype=np.float64, read_only="auto", **kwargs,
    ):
        self.dtype, self.filename = dtype, dataset_filename
        self.root_extent, self.table_extra_kwargs = root_extent, kwargs
        self.supported_kernels = list(_t._SUPPORTED_KERNELS)
        self.last_compute_timings = self.last_load_timings = None
        self.last_get_table_timings = self.last_register_timings = None
        modes = (
            ("rwc", "ro") if read_only == "auto"
            else (("ro",) if read_only else ("rwc",))
        )
        conn: sqlite3.Connection | None = None
        for mode in modes:
            try:
                self._read_only = mode == "ro"
                uri = _pl._sqlite_uri(self.filename, mode)
                conn = sqlite3.connect(uri, uri=True)
                break
            except sqlite3.OperationalError:
                if mode == modes[-1]:
                    raise
        assert conn is not None
        self.datafile = conn
        self.datafile.row_factory = sqlite3.Row
        self._configure_connection(conn)
        self._init_schema()
        self._initialize_root_extent()

    def _slot_opts(self, req):
        return {
            "source_box_level": req.source_box_level,
            "root_extent": float(self.root_extent),
        }

    def _make_table(self, req, bundle, dt, **extra):
        ext = self._source_box_extent_for_level(req.source_box_level)
        return _tbl.NearFieldInteractionTable(
            dim=req.dim, quad_order=req.q_order, dtype=dt,
            build_method=_t._TABLE_BUILD_METHOD, kernel_func=bundle.kernel_func,
            kernel_type=bundle.kernel_scale_type, sumpy_kernel=bundle.sumpy_kernel,
            derive_kernel_func=False, source_box_extent=ext, **extra,
        )

    def get_table(
        self, dim, kernel_type, q_order, source_box_level=0,
        force_recompute=False, queue=None, builder="auto", **kwargs,
    ):
        """Fetch a cached near-field table or build and cache it on demand."""
        req = _t.TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        return self.get_table_from_request(
            req, force_recompute=force_recompute, queue=queue,
            builder=builder, **kwargs,
        )

    def get_table_from_request(
        self, table_request, force_recompute=False, queue=None,
        builder="auto", **kwargs,
    ):
        """Fetch or build the table identified by *table_request*."""
        t0, builder = time.perf_counter(), _pl._validate_builder(builder)
        rkw = dict(kwargs)
        asked = (self._coerce_table_request(table_request), builder, rkw)
        req, rkw, sup = self._slot_and_options(
            asked[0], builder, rkw, replace_duffy=not self._read_only
        )
        exists, sbm = self._record_build_method(req)
        auto = self._automatic_build_method(req, rkw) if builder == "auto" else None
        rep = (
            auto is not None and exists and not force_recompute
            and not self._read_only and _pl._is_duffy_build_method(sbm)
        )
        if rep or sup:
            ext = (
                f" for automatic requests, stored as {req.kernel_type!r}; "
                "the Duffy record stays for builder='duffy'"
                if sup and not rep else ""
            )
            _t.logger.warning(
                "Replacing the cached table %s, built by Duffy quadrature, "
                "by the automatic builder's %s build%s",
                _pl._describe_slot(asked[0]), auto, ext,
            )

        def _reb_kw():
            if builder == "identity" or (
                builder == "auto" and self._auto_builds_off_duffy(req, rkw)
            ):
                return rkw
            return self._kwargs_with_cached_build_config(req, rkw)

        tbl, recomp, bkw = None, False, None
        if exists and not force_recompute and not rep:
            try:
                tbl = self._load_saved_table_for_request(req, builder=builder, **rkw)
            except KeyError as exc:
                if self._read_only:
                    raise RuntimeError(
                        "Cached table data unavailable in read-only mode."
                    ) from exc
                bkw = _reb_kw()
            else:
                if (
                    self._read_only
                    and auto is not None
                    and _pl._is_duffy_build_method(tbl.build_method)
                ):
                    warnings.warn(
                        f"Read-only cache {self.filename} holds table "
                        f"{_pl._describe_slot(req)} built by Duffy quadrature "
                        f"(auto uses {auto}); serving cached Duffy table.",
                        RuntimeWarning, stacklevel=2,
                    )
                elif _pl._is_duffy_build_method(tbl.build_method):
                    self._warn_of_duffy_fallback(*asked, from_cache=True)
        else:
            if self._read_only:
                raise RuntimeError(
                    "force_recompute is not supported in read-only mode" if exists
                    else f"Table cache miss in read-only mode for {req}."
                )
            bkw = _reb_kw() if exists else rkw

        if tbl is None:
            recomp = True
            self._warn_of_duffy_fallback(*asked)
            tbl = self._compute_and_update_table_for_request(
                req, queue=queue, builder=builder,
                force_recompute=force_recompute, **(bkw or {}),
            )

        self.last_get_table_timings = {
            "total_s": time.perf_counter() - t0, "is_recomputed": bool(recomp),
            "compute": self.last_compute_timings if recomp else None,
            "load": self.last_load_timings if not recomp else None,
        }
        self._attach_runtime_table_metadata(tbl, req, rkw)
        return tbl, recomp

    def load_saved_table(
        self, dim, kernel_type, q_order, source_box_level=0, **kwargs
    ):
        """Load an existing cached table without triggering a rebuild."""
        req = _t.TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        return self.load_saved_table_from_request(req, **kwargs)

    def load_saved_table_from_request(self, table_request, **kwargs):
        """Load an existing cached table identified by *table_request*."""
        kw = dict(kwargs)
        builder = kw.pop("builder", "auto")
        req, opts, _ = self._slot_and_options(
            self._coerce_table_request(table_request), builder, kw
        )
        return self._load_saved_table_for_request(req, builder=builder, **opts)

    def load_saved_tables_parallel(
        self, table_requests, *, max_workers=None, builder="auto", **kwargs
    ):
        """Load multiple cached SQLite tables with parallel blob decompression."""
        reqs = [self._coerce_table_request(r) for r in table_requests]
        if not reqs:
            return []
        builder, rkw = _pl._validate_builder(builder), dict(kwargs)
        dt, fetched = self._resolve_table_dtype(rkw), []
        for asked in reqs:
            req, opts, _ = self._slot_and_options(asked, builder, rkw)
            rec, lkw = self._load_record_with_kwargs(req)
            bundle, blob = self._prepare_saved_record(req, rec, lkw, builder, opts)
            fetched.append((req, rec, lkw, bundle, blob, opts))
        blobs = [f[4] for f in fetched]
        tot = sum(len(memoryview(b).cast("B")) for b in blobs)
        w = _pl._resolve_decompress_workers(len(blobs), tot, max_workers)
        inner = 1 if w > 1 else max_workers
        pls = _pl._parallel_map(
            lambda b: _pl._deserialize_blob(b, max_workers=inner), blobs, w
        )
        return [
            self._materialize_saved_table(req, rec, lkw, pl, bdl, dt, builder, opts)
            for (req, rec, lkw, bdl, _, opts), pl in zip(fetched, pls, strict=True)
        ]

    def compute_and_update_table(
        self, dim, kernel_type, q_order, source_box_level=0,
        cl_ctx=None, queue=None, builder="auto", **kwargs,
    ):
        """Build a near-field table and store it in the SQLite cache."""
        req = _t.TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        return self.compute_and_update_table_for_request(
            req, cl_ctx=cl_ctx, queue=queue, builder=builder, **kwargs,
        )

    def compute_and_update_table_for_request(
        self, table_request, cl_ctx=None, queue=None,
        builder="auto", force_recompute=False, **kwargs,
    ):
        """Build and cache the table identified by *table_request*."""
        req = self._coerce_table_request(table_request)
        self._warn_of_duffy_fallback(req, builder, kwargs)
        req, opts, _ = self._slot_and_options(
            req, builder, dict(kwargs), replace_duffy=True
        )
        return self._compute_and_update_table_for_request(
            req, cl_ctx=cl_ctx, queue=queue, builder=builder,
            force_recompute=force_recompute, **opts,
        )

    def _prepare_saved_record(self, req, rec, lkw, builder, kw):
        if rec is None:
            raise KeyError("missing table record")
        if req.dim != rec["dim"] or req.q_order != rec["quad_order"]:
            raise AssertionError("cache record discretization mismatch")
        bm, blob = rec["build_method"], rec["payload"]
        if bm is not None and bm not in _t._ACCEPTED_BUILD_METHODS:
            raise KeyError(f"unsupported cached build_method {bm!r}")
        if builder == "identity":
            if lkw.get("provenance_method") != "identity":
                raise KeyError("cached table was not built with identity builder")
            self._require_identity_kernel(req, kw)
        if builder == "duffy" and bm != _t._TABLE_BUILD_METHOD:
            raise KeyError("cached table was not built with duffy builder")
        bundle = self._resolve_kernel_bundle(req, kw, False)
        if blob is None and isinstance(rec, dict):
            raise KeyError("table cache payload is corrupted")
        if not blob:
            raise KeyError("table cache payload is missing")
        return bundle, blob

    def _kwargs_in_recipe_terms(self, req, lkw, builder, kw):
        if lkw.get("provenance_method") != "recipe":
            return kw
        from volumential.tables.recipes import recipe_argument_names

        recipe = self._recipe_for_request(req, builder, kw)
        if recipe is None:
            if (sknl := kw.get("sumpy_knl")) is None:
                return kw
            recipe = self._find_recipe(sknl, kw)
        if (
            recipe is None
            or recipe.dim != req.dim
            or lkw.get("provenance_terms") != recipe.expression
        ):
            raise KeyError("cached table was assembled for another kernel")
        if not (names := recipe_argument_names(kw.get("sumpy_knl"))):
            return kw
        out = {
            k: v for k, v in kw.items() if k not in {"kernel_extra_kwargs", *names}
        }
        if recipe.source_direction is not None:
            out["symmetry_source_direction"] = recipe.source_direction
        return out

    def _populate_table_from_payload(
        self, req, rec, pl, bundle, dt, allow_cast=False
    ):
        if not allow_cast and (u := _pl._unsafe_payload_dtype(pl, dt)) is not None:
            raise KeyError(
                f"cached table {u[0]} dtype {u[1]!s} cannot be safely cast to {dt!s}"
            )
        base, shift = (
            _pl._coerce_sqlite_int(rec[f"case_encoding_{k}"], f"case_encoding_{k}")
            for k in ("base", "shift")
        )
        exp_vecs, _, exp_ci = _cached_list1_gallery(req.dim)
        try:
            garr = np.asarray(pl["interaction_case_vecs"])
            ci = np.asarray(pl["case_indices"])
            if garr.shape != (len(exp_vecs), req.dim):
                raise KeyError(f"cached interaction_case_vecs shape {garr.shape}")
            if ci.shape != exp_ci.shape:
                raise ValueError("cached case_indices shape mismatch")
            extra = {**self.table_extra_kwargs, "progress_bar": False}
            extra.pop("precomputed_q_points", None)
            extra.pop("window_theta", None)
            tbl = self._make_table(
                req, bundle, dt, precomputed_q_points=pl["q_points"],
                _precomputed_gallery=(
                    garr.tolist(), _make_case_encoder(base, shift),
                    ci.astype(int, copy=True),
                ),
                **extra,
            )
            assert abs(tbl.source_box_extent - rec["source_box_extent"]) < 1e-15
            assert req.source_box_level == rec["source_box_level_stored"]
            with np.errstate(over="ignore" if allow_cast else "warn"):
                if "data" in pl:
                    tbl.data[:] = pl["data"]
                elif "reduced_entry_ids" in pl and "reduced_data" in pl:
                    tbl.set_reduced_table_data(
                        pl["reduced_entry_ids"], pl["reduced_data"]
                    )
                else:
                    raise KeyError("payload is missing table data arrays")
            if allow_cast and _pl._table_exceeds_dtype_range(tbl):
                raise KeyError(
                    f"cached table entries exceed the range of {np.dtype(dt)!s}"
                )
            for k in ("mode_normalizers", "kernel_exterior_normalizers"):
                getattr(tbl, k)[:] = pl[k]
            tbl.symmetry_source_direction = (
                np.asarray(pl["symmetry_source_direction"], dtype=np.float64)
                if "symmetry_source_direction" in pl else None
            )
            for attr, fn in _PAYLOAD_SCALAR_RESTORE:
                if attr in pl:
                    setattr(tbl, attr, fn(pl[attr]))
            _pl._restore_duffy_payload_metadata(tbl, pl)
        except KeyError:
            raise
        except _pl._PAYLOAD_CORRUPT_ERRORS as exc:
            raise KeyError("table cache payload is corrupted") from exc

        bm = rec["build_method"]
        tbl.build_method = (
            bm if bm in _t._ACCEPTED_BUILD_METHODS else _t._TABLE_BUILD_METHOD
        )
        for k, v in (
            ("source_box_level", req.source_box_level), ("case_encoding_base", base),
            ("case_encoding_shift", shift),
            ("kernel_type_cached", rec["kernel_type_cached"]),
        ):
            setattr(tbl, k, v)
        return tbl

    def _validate_loaded_table_metadata(self, req, rec, lkw, pl, bundle, tbl, kw):
        bm, sknl = rec["build_method"], bundle.sumpy_kernel
        if (
            lkw.get("provenance_method") == "identity"
            and (rknl := kw.get("sumpy_knl")) is not None
        ):
            from volumential.tables import identity as idm

            id_all = idm.SUPPORTED_IDENTITY_KERNELS + idm.INTERNAL_IDENTITY_KERNELS
            if (
                (req.dim, req.kernel_type) in id_all
                and rknl != self.get_sumpy_kernel(req.dim, req.kernel_type)
            ):
                raise KeyError("cached identity table is for another kernel")
        if bm != _tbl.EXTERNAL_TABLE_BUILD_METHOD:
            _tbl._require_integrable_duffy_kernel(sknl)
            for fn_name, ver_key, msg in _DUFFY_VERSION_GUARDS:
                if _fs_flag(fn_name, sknl) and lkw.get(ver_key) != 1:
                    raise KeyError(msg)
        if (
            "reduced_entry_ids" in pl
            and _fs_flag("_uses_tensor_component_symmetry", sknl)
            and not tbl.has_entry_data_for_full_indices(
                tbl._get_invariant_entry_ids()
            )
        ):
            raise KeyError("cached tensor table missing orbit representatives")

        sck = lkw.get("external_payload_checksum")
        if sck is None and bm == _tbl.EXTERNAL_TABLE_BUILD_METHOD:
            raise KeyError("externally registered table missing payload checksum")
        if sck is not None:
            rf = {n: rec[n] for n in _t._CHECKSUMMED_RECORD_FIELDS}
            if _pl._external_registration_checksum(pl, req, lkw, rf) != sck:
                raise KeyError("externally registered table payload failed checksum")

        req_sym = _pl._normalize_symmetry_source_direction(
            kw.get("symmetry_source_direction")
        )
        lsym = None
        if (ls_json := lkw.get("symmetry_source_direction_json")) is not None:
            try:
                lsym = _pl._normalize_symmetry_source_direction(json.loads(ls_json))
            except Exception as exc:
                raise KeyError("malformed symmetry_source_direction") from exc
        if req_sym != lsym:
            raise KeyError("cached symmetry_source_direction mismatch")

        _pl._validate_cached_duffy_rule(
            req, bm, tbl, lkw, kw,
            build_config_json_fn=self._build_config_json,
            decode_build_config_fn=self._decode_build_config,
        )

        from volumential.tables import windowed_rke as wrke

        sp = wrke.scalar_kernel_parameter
        kparams = self._extract_kernel_parameter_values(sknl, kw)
        for pname, pval in kparams.items():
            lv = sp(self._recorded_kernel_parameter(lkw, pname))
            if lv is None or lv != sp(pval):
                raise KeyError(f"cached kernel parameter {pname!r} mismatch")
        win, _ = self._windowed_request(req, "auto", kw)
        if win is not None and req.kernel_type == win.table.cache_name:
            rp = self._recorded_kernel_parameter(
                lkw, wrke.kernel_parameter_name(win.kernel)
            )
            if sp(rp) != win.table.parameter:
                raise KeyError("cached table was built for another parameter value")
        wn = sp(_maxwell_wave_number_lazy(kw.get("sumpy_knl")))
        rwn = sp(lkw.get(_t._MAXWELL_WAVE_NUMBER_KEY))
        if wn is not None and rwn is not None and rwn != wn:
            raise KeyError("cached table was built for another wave number")

        if (kextra := _kextra_mapping(kw)) is not None:
            for kn, kv in kextra.items():
                if kv is None or kn in kparams:
                    continue
                lv = lkw.get(f"kernel_arg:{kn}", lkw.get(kn))
                num = isinstance(kv, numbers.Number) and not isinstance(kv, bool)
                if lv is None or (
                    not self._kernel_parameter_values_match(lv, kv)
                    if num else lv != kv
                ):
                    raise KeyError(f"cached kernel argument {kn!r} mismatch")

        base = (
            sknl.get_base_kernel()
            if sknl is not None and hasattr(sknl, "get_base_kernel") else sknl
        )
        if _is_cahn_hilliard_kernel(base):
            for ck in ("b", "c", "approx_at_origin"):
                rp, lp = kw.get(ck) is not None, lkw.get(ck) is not None
                if rp != lp or (
                    rp and not self._kernel_parameter_values_match(lkw[ck], kw[ck])
                ):
                    raise KeyError(f"cached Cahn-Hilliard coeff {ck!r} mismatch")

    def _materialize_saved_table(self, req, rec, lkw, pl, bundle, dt, builder, kw):
        allow_cast = False
        if self._resolve_table_dtype(kw) in _t._IDENTITY_CAST_DTYPES:
            m = lkw.get("provenance_method")
            if m == "identity":
                allow_cast = self._should_use_identity_builder(req, builder, kw)
            elif m == "recipe":
                allow_cast = self._recipe_for_request(req, builder, kw) is not None
            else:
                from volumential.tables.windowed_rke import (
                    WINDOWED_PROVENANCE_METHOD,
                )

                allow_cast = (
                    m == WINDOWED_PROVENANCE_METHOD
                    and self._windowed_request(req, builder, kw)[0] is not None
                )
        tbl = self._populate_table_from_payload(
            req, rec, pl, bundle, dt, allow_cast=allow_cast
        )
        kw = self._kwargs_in_recipe_terms(req, lkw, builder, kw)
        self._validate_loaded_table_metadata(req, rec, lkw, pl, bundle, tbl, kw)
        for k, v in lkw.items():
            if k not in _t._PAYLOAD_OWNED_ATTRIBUTES and not k.startswith(
                "kernel_arg:"
            ):
                setattr(tbl, k, v)
        _pl._refuse_unverified_build_routing(tbl, req, rec["build_method"])
        tbl.is_built = True
        return tbl

    def _load_saved_table_for_request(self, req, builder="auto", **kwargs):
        t0, builder = time.perf_counter(), _pl._validate_builder(builder)
        rec, lkw = self._load_record_with_kwargs(req)
        t_f = time.perf_counter()
        bundle, blob = self._prepare_saved_record(req, rec, lkw, builder, kwargs)
        t_d0 = time.perf_counter()
        pl = _pl._deserialize_blob(blob)
        t_d1 = time.perf_counter()
        tbl = self._materialize_saved_table(
            req, rec, lkw, pl, bundle,
            self._resolve_table_dtype(kwargs), builder, kwargs,
        )
        self.last_load_timings = {
            "record_fetch_s": t_f - t0, "payload_deserialize_s": t_d1 - t_d0,
            "total_s": time.perf_counter() - t0, "used_payload": True,
            "payload_bytes": len(blob),
        }
        return tbl

    @staticmethod
    def _case_encoding_params(table):
        arr = np.asarray(table.interaction_case_vecs)
        cmin, cmax = int(arr.min()), int(arr.max())
        return cmax - cmin + 1, -cmin

    @staticmethod
    def _pack_record_values(req, tbl, ext, base, shift, bm, scale, blob):
        return (
            req.dim, req.kernel_type, req.q_order, req.source_box_level,
            int(tbl.n_q_points), int(tbl.quad_order), int(tbl.n_pairs),
            float(ext), req.source_box_level, base, shift, bm, scale, blob,
        )

    def _finalize_auto_table(
        self, req, tbl, dt, bname, prov, t0, *,
        reg_kw=None, base_dt=np.float64, kopts=None, extra_t=None,
    ):
        t_b = time.perf_counter()
        tbl.case_encoding_base, tbl.case_encoding_shift = (
            self._case_encoding_params(tbl)
        )
        if kopts is not None:
            bdl = self._resolve_kernel_bundle(req, kopts, True)
            tbl.kernel_func = bdl.kernel_func
        t_r0 = time.perf_counter()
        self.register_external_table(
            req.dim, req.kernel_type, req.q_order, tbl,
            source_box_level=req.source_box_level, provenance=prov,
            **(reg_kw or {}), dtype=np.result_type(base_dt, dt).type,
        )
        t_r1 = time.perf_counter()
        if np.dtype(tbl.dtype) != np.dtype(dt):
            tbl = _pl._float64_table_as_dtype(tbl, dt)
        pbytes = int((self.last_register_timings or {}).get("payload_bytes", 0))
        self.last_compute_timings = {
            "table_build_s": t_b - t0, **(extra_t or {}), "payload_serialize_s": 0.0,
            "db_write_commit_s": t_r1 - t_r0, "total_s": t_r1 - t0,
            "payload_bytes": pbytes, "builder": bname,
        }
        return tbl

    def _recipe_base_table(self, base_req, identity_config, force_recompute):
        exists, bm = self._record_build_method(base_req)
        reg = (
            exists and not _pl._is_duffy_build_method(bm)
            and self._load_record_with_kwargs(base_req)[1].get("provenance_method")
            != "identity"
        )
        if not reg:
            tbl, _ = self.get_table_from_request(
                base_req, force_recompute=force_recompute, builder="auto",
                dtype=np.float64, identity_config=identity_config,
            )
            if getattr(tbl, "provenance_method", None) == "identity":
                return tbl
        from volumential.tables.identity import build_identity_table

        return build_identity_table(
            base_req.dim, base_req.kernel_type, base_req.q_order,
            config=identity_config, **self._slot_opts(base_req),
        )[0]

    def _compute_and_update_table_for_request(
        self, req, cl_ctx=None, queue=None, builder="auto",
        force_recompute=False, **kwargs,
    ):
        sopts, dt = self._slot_opts(req), self._resolve_table_dtype(kwargs)
        if (recipe := self._recipe_for_request(req, builder, kwargs)) is not None:
            from volumential.tables import recipes as rmod

            knl = self._recipe_kernel(req, kwargs)
            t0, bt_s = time.perf_counter(), 0.0

            def take_base(base):
                nonlocal bt_s
                ta = time.perf_counter()
                breq = _t.TableRequest.from_args(
                    req.dim, base, req.q_order, req.source_box_level
                )
                t = self._recipe_base_table(
                    breq, kwargs.get("identity_config"), force_recompute
                )
                bt_s += time.perf_counter() - ta
                return t

            tbl, prov = rmod.assemble_recipe_table(
                recipe, knl, req.q_order, take_base,
                kernel_scale_type=self.get_kernel_function_type(
                    req.dim, req.kernel_type
                ),
                **sopts,
            )
            kargs = rmod.kernel_arguments_from_options(knl, kwargs) or None
            return self._finalize_auto_table(
                req, tbl, dt, "recipe", prov, t0,
                kopts={**kwargs, "sumpy_knl": knl},
                reg_kw={
                    "sumpy_knl": knl, "kernel_extra_kwargs": kargs,
                    "symmetry_source_direction": recipe.source_direction,
                },
                extra_t={"base_tables_s": bt_s},
            )

        if (win := self._windowed_request(req, builder, kwargs)[0]) is not None:
            from volumential.tables.windowed_rke import build_windowed_table

            opts, t0 = win.options, time.perf_counter()
            with tempfile.TemporaryDirectory() as scratch:
                in_mem = str(self.filename) in ("", ":memory:")
                tbl, prov = build_windowed_table(
                    os.path.join(scratch, "channels") if in_mem else self.filename,
                    win.table, req.q_order, kernel=win.kernel,
                    window_theta=win.window_theta,
                    force_channel_recompute=force_recompute, **sopts,
                )
            return self._finalize_auto_table(
                req, tbl, self._resolve_table_dtype(opts), "windowed", prov, t0,
                kopts=opts, base_dt=tbl.dtype,
                reg_kw={
                    k: v for k, v in opts.items()
                    if k not in ("dtype", "window_theta")
                },
            )

        if self._should_use_identity_builder(req, builder, kwargs):
            from volumential.tables.identity import build_identity_table

            t0 = time.perf_counter()
            tbl, cert = build_identity_table(
                req.dim, req.kernel_type, req.q_order,
                config=kwargs.get("identity_config"), **sopts,
            )
            return self._finalize_auto_table(
                req, tbl, dt, "identity", cert.as_provenance(), t0,
            )

        bundle = self._resolve_kernel_bundle(req, kwargs, True)
        init_kw, build_kw = dict(self.table_extra_kwargs), dict(kwargs)
        init_kw.pop("window_theta", None)
        for drop in ("dtype", "identity_config", "window_theta"):
            build_kw.pop(drop, None)
        if (sym := build_kw.pop("symmetry_source_direction", None)) is not None:
            init_kw["symmetry_source_direction"] = sym
        tbl = self._make_table(req, bundle, dt, **init_kw)
        t_b0 = time.perf_counter()
        tbl.build_table(cl_ctx=cl_ctx, queue=queue, **build_kw)
        t_b1 = time.perf_counter()
        assert tbl.is_built

        ckw = self._kwargs_for_cache_storage(kwargs)
        for fn_name, ver_key, _ in _DUFFY_VERSION_GUARDS:
            if _fs_flag(fn_name, bundle.sumpy_kernel):
                ckw[ver_key] = 1

        if self._keeps_record_from_duffy_build(req, kwargs):
            _t.logger.info(
                "Built %s by Duffy without storing: keeping auto record",
                _pl._describe_slot(req),
            )
            pbytes, t_s0 = 0, time.perf_counter()
            t_s1 = t_w0 = t_w1 = t_s0
        else:
            ser = _pl._cache_pkg_attr(
                "_serialize_table_payload", _pl._serialize_table_payload
            )
            t_s0 = time.perf_counter()
            blob = ser(tbl)
            t_s1, pbytes = time.perf_counter(), len(blob)
            base, shift = self._case_encoding_params(tbl)
            ext = self._source_box_extent_for_level(req.source_box_level)
            rvals = self._pack_record_values(
                req, tbl, ext, base, shift,
                _t._TABLE_BUILD_METHOD, bundle.kernel_scale_type, blob,
            )
            t_w0 = time.perf_counter()
            self._write_cache_entry(req, rvals, ckw)
            t_w1 = time.perf_counter()

        self.last_compute_timings = {
            "table_build_s": t_b1 - t_b0, "payload_serialize_s": t_s1 - t_s0,
            "db_write_commit_s": t_w1 - t_w0, "total_s": t_w1 - t_b0,
            "payload_bytes": pbytes, "builder": "duffy",
        }
        for k, v in (
            ("source_box_level", req.source_box_level),
            ("kernel_type_cached", bundle.kernel_scale_type),
        ):
            setattr(tbl, k, v)
        return tbl

    def register_external_table(
        self, dim, kernel_type, q_order, table,
        source_box_level=0, provenance=None, **kwargs,
    ):
        """Register an externally assembled table (e.g. windowed RKE or identity)."""
        if self._read_only:
            raise RuntimeError(
                "register_external_table is not supported in read-only mode"
            )
        req = _t.TableRequest.from_args(dim, kernel_type, q_order, source_box_level)
        if not isinstance(table, _tbl.NearFieldInteractionTable):
            raise TypeError(
                "register_external_table requires a NearFieldInteractionTable"
            )
        ext = self._source_box_extent_for_level(req.source_box_level)
        nq = req.q_order**req.dim
        garr = np.asarray(table.interaction_case_vecs)
        tbl_ext = float(table.source_box_extent)
        gshape = (int(table.n_cases), req.dim)
        for bad, msg in (
            (not bool(getattr(table, "is_built", False)),
             "cannot register a table that is not built"),
            (int(table.dim) != req.dim or int(table.quad_order) != req.q_order,
             "table discretization mismatch"),
            (abs(tbl_ext - ext) >= 1e-13 * max(1.0, ext),
             f"table source_box_extent {tbl_ext:g} != {ext:g}"),
            (int(table.n_q_points) != nq or int(table.n_pairs) != nq**2,
             "table mode/pair counts mismatch"),
            (garr.shape != gshape,
             f"table interaction_case_vecs shape {garr.shape} != {gshape}"),
        ):
            if bad:
                raise ValueError(msg)

        bundle = self._resolve_kernel_bundle(req, kwargs, False)
        self._extract_kernel_parameter_values(bundle.sumpy_kernel, kwargs)
        dt, t0 = self._resolve_table_dtype(kwargs), time.perf_counter()
        pl = _pl._build_table_payload_dict(table)
        if (u := _pl._unsafe_payload_dtype(pl, dt)) is not None:
            raise ValueError(
                f"table {u[0]} dtype {u[1]!s} cannot be safely represented by {dt!r}"
            )
        if np.asarray(_pl._payload_checksum_arrays(pl)[1]).size == 0:
            raise ValueError("cannot register a table with no entry data")
        for name in sorted(pl):
            arr = np.asarray(pl[name])
            if arr.dtype.kind in "fc" and not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"cannot register a table with non-finite values in '{name}'"
                )
        ser = _pl._cache_pkg_attr(
            "_serialize_table_payload", _pl._serialize_table_payload
        )
        blob = ser(table, _payload=pl)
        base, shift = self._case_encoding_params(table)
        rvals = self._pack_record_values(
            req, table, ext, base, shift,
            _tbl.EXTERNAL_TABLE_BUILD_METHOD, bundle.kernel_scale_type, blob,
        )
        rf = dict(
            zip(
                _t._CHECKSUMMED_RECORD_FIELDS,
                (*rvals[4:8], *rvals[9:13]), strict=True,
            )
        )
        ckw = self._kwargs_for_cache_storage(kwargs)
        ckw.setdefault("table_provenance", "external_assembly")
        if provenance is not None:
            if not isinstance(provenance, dict):
                raise TypeError("provenance must be a dict of scalars")
            for k, v in provenance.items():
                if v is not None:
                    _pl._serialize_scalar(v)
                    ckw[f"provenance_{k}"] = v
        ckw["external_payload_checksum"] = _pl._external_registration_checksum(
            pl, req, ckw, rf
        )
        self._write_cache_entry(req, rvals, ckw)
        self.last_register_timings = {
            "total_s": time.perf_counter() - t0, "payload_bytes": len(blob),
        }
        return req

    def get_covariant_derivative_table_set(
        self, dim, base_kernel_type, q_order, *, order=1, symmetric=True,
        source_box_level=0, component_kernel_types=None,
        component_kernel_factory=None, force_recompute=False,
        queue=None, builder="auto", **kwargs,
    ):
        """Fetch or build only the canonical :math:`B_d` component tables."""
        from volumential.tables.orbits import CovariantDerivativeOrbitSpec
        from volumential.tables.table import CovariantDerivativeTableSet

        d, ord_i, lev = int(dim), int(order), int(source_box_level)
        spec = CovariantDerivativeOrbitSpec(
            dim=d, order=ord_i, symmetric=bool(symmetric)
        )

        def _ktype(comp):
            if component_kernel_types is not None and comp in component_kernel_types:
                return component_kernel_types[comp]
            return str(base_kernel_type) if ord_i == 0 else (
                f"{base_kernel_type}-D{''.join(_t._AXES[a] for a in comp)}"
            )

        t0, any_recomp = time.perf_counter(), False
        canon_tbls, comp_knls, per_s, per_reps = {}, {}, {}, {}
        for comp in spec.canonical_components:
            ckw = dict(kwargs)
            if component_kernel_factory is not None:
                ckw["sumpy_knl"] = component_kernel_factory(comp)
            tc0 = time.perf_counter()
            tbl, recomp = self.get_table(
                d, _ktype(comp), int(q_order), source_box_level=lev,
                force_recompute=force_recompute, queue=queue, builder=builder, **ckw,
            )
            per_s[comp] = time.perf_counter() - tc0
            per_reps[comp] = len(tbl.get_reduced_entry_ids())
            canon_tbls[comp], comp_knls[comp] = tbl, tbl.integral_knl
            any_recomp = any_recomp or bool(recomp)

        for comp in spec.full_components:
            if comp in comp_knls:
                continue
            if component_kernel_factory is not None:
                comp_knls[comp] = component_kernel_factory(comp)
            else:
                try:
                    comp_knls[comp] = self.get_sumpy_kernel(d, _ktype(comp))
                except NotImplementedError:
                    comp_knls[comp] = None

        from volumential.tables.table._covariant import _covariant_build_timings

        return CovariantDerivativeTableSet(
            spec=spec, canonical_tables=canon_tbls, component_kernels=comp_knls,
            build_timings=_covariant_build_timings(spec, t0, per_s, per_reps),
        ), any_recomp

    def reconstruct_covariant_table_from_cache(
        self, dim, base_kernel_type, component, q_order, *,
        symmetry_reduced=True, **kwargs,
    ):
        """Reconstruct a component table from its canonical cached partner."""
        comp = tuple(int(a) for a in component)
        tset, recomp = self.get_covariant_derivative_table_set(
            dim, base_kernel_type, q_order, order=len(comp), **kwargs
        )
        tbl = tset.reconstruct_component_table(
            comp, symmetry_reduced=symmetry_reduced
        )
        return tbl, recomp
