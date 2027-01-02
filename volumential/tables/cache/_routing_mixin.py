# SPDX-License-Identifier: MIT
"""Kernel resolution and automatic builder routing mixin for table cache."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import warnings
from collections.abc import Mapping
from dataclasses import is_dataclass
from typing import Any

import numpy as np

from volumential.tables import table as _tbl
from volumential.tables.cache import _payload as _pl, _types as _t


_BASE_SUMPY_KERNELS = {
    "Laplace": "LaplaceKernel", "Biharmonic": "BiharmonicKernel",
    "Yukawa": "YukawaKernel", "Helmholtz": "HelmholtzKernel",
}
_TARGET_DERIV_BASES = (
    *_BASE_SUMPY_KERNELS, "Cahn-Hilliard", "Cahn-Hilliard-Laplacian",
)
_CH_KWARGS = frozenset({"b", "c", "approx_at_origin"})

def _maxwell_wave_number_lazy(sknl):
    fn = None if sknl is None else _pl._free_space_attr("maxwell_wave_number")
    return None if fn is None else fn(sknl)
def _require_sumpy_kernel_mod():
    try:
        import sumpy.kernel as sknl_mod
    except ImportError as exc:
        raise ImportError(
            "Symbolic near-field kernel lookup requires optional BIE "
            "dependencies ('sumpy'). Install volumential[bie] "
            "(or volumential[inducer])."
        ) from exc
    return sknl_mod
def _kextra_mapping(kwargs) -> Mapping[str, Any] | None:
    kextra = kwargs.get("kernel_extra_kwargs")
    if kextra is not None and not isinstance(kextra, Mapping):
        raise TypeError("kernel_extra_kwargs must be a mapping")
    return kextra
def _non_none(mapping):
    return {k: v for k, v in (mapping or {}).items() if v is not None}
def _check_axis(dim, axis, kernel_type):
    if axis >= dim:
        raise ValueError(f"{kernel_type} requires dimension at least {axis + 1}")

class _TableCacheRoutingMixin:
    """Request normalization, kernel bundle lookup, and builder routing mixin."""
    datafile: sqlite3.Connection
    filename: str
    root_extent: float
    dtype: Any
    table_extra_kwargs: dict[str, Any]
    last_load_timings: dict[str, Any] | None

    _LEGACY_REMOVED_BUILD_CONFIG_KEYS = frozenset({
        "auto_tune", "auto_tune_tol",
        "auto_tune_max_regular_order", "auto_tune_max_radial_order",
    })
    _WINDOWED_REGISTERED_KERNELS = frozenset(
        {"Yukawa", *(f"Yukawa-D{a}" for a in _t._AXES)}
    )
    _WINDOWED_NAMED_KERNELS = frozenset({
        *(f"Yukawa-SrcD{a}" for a in _t._AXES), "Helmholtz",
        *(f"Helmholtz-D{a}" for a in _t._AXES),
        *(f"Helmholtz-SrcD{a}" for a in _t._AXES),
    })

    def _source_box_extent_for_level(self, lev):
        return self.root_extent * (2 ** (-lev))
    @staticmethod
    def _coerce_table_request(req):
        if not isinstance(req, _t.TableRequest):
            raise TypeError("table_request must be a TableRequest")
        return _t.TableRequest.from_args(
            req.dim, req.kernel_type, req.q_order, req.source_box_level
        )
    @classmethod
    def _decode_build_config(cls, cfg_json):
        if not cfg_json:
            return None
        if not isinstance(dec := json.loads(cfg_json), dict):
            raise TypeError("stored build_config_json must decode to a dict")
        drop = cls._LEGACY_REMOVED_BUILD_CONFIG_KEYS
        return _tbl.DuffyBuildConfig(
            **{k: v for k, v in dec.items() if k not in drop}
        )
    @staticmethod
    def _build_config_json(kwargs):
        if (cfg := kwargs.get("build_config")) is None:
            return None
        if not (is_dataclass(cfg) and not isinstance(cfg, type)):
            raise TypeError("build_config must be a dataclass instance")
        return json.dumps(
            _pl._to_stable_jsonable(cfg), sort_keys=True, separators=(",", ":")
        )
    def _resolve_table_dtype(self, kwargs):
        dt = kwargs.get("dtype")
        return np.dtype(self.dtype if dt is None else dt).type

    def _kwargs_for_cache_storage(self, kwargs):
        ckw, kextra = dict(kwargs), _kextra_mapping(kwargs)
        ckw.pop("dtype", None)
        ckw.pop("kernel_extra_kwargs", None)
        ckw.pop("window_theta", None)
        for k, v in (kextra or {}).items():
            ckw[f"kernel_arg:{k}"] = v
        if (sym := _pl._normalize_symmetry_source_direction(
            ckw.pop("symmetry_source_direction", None)
        )) is not None:
            ckw["symmetry_source_direction_json"] = json.dumps(sym)
        if (cj := self._build_config_json(kwargs)) is not None:
            ckw["build_config_json"] = cj
            ckw.pop("build_config", None)
        if (wn := _maxwell_wave_number_lazy(kwargs.get("sumpy_knl"))) is not None:
            ckw[_t._MAXWELL_WAVE_NUMBER_KEY] = wn
        return ckw

    def _kwargs_with_cached_build_config(self, req, kwargs):
        if "build_config" in kwargs:
            return kwargs
        lkw = self._load_record_with_kwargs(req)[1]  # type: ignore[attr-defined]
        if not (cj := lkw.get("build_config_json")):
            return kwargs
        try:
            cfg = self._decode_build_config(cj)
        except Exception:
            return kwargs
        return kwargs if cfg is None else {**kwargs, "build_config": cfg}

    def _attach_runtime_table_metadata(self, table, req, rkw):
        cfg = rkw.get("build_config")
        if cfg is None and isinstance(
            getattr(table, "build_config_json", None), str
        ):
            with contextlib.suppress(Exception):
                cfg = _tbl.DuffyBuildConfig(**json.loads(table.build_config_json))
        items = [
            ("filename", self.filename), ("root_extent", float(self.root_extent)),
            ("request_dim", int(req.dim)),
            ("request_kernel_type", str(req.kernel_type)),
            ("request_q_order", int(req.q_order)),
            ("request_source_box_level", int(req.source_box_level)),
        ]
        if cfg is not None:
            items.append(("build_config", cfg))
        for k, v in items:
            with contextlib.suppress(AttributeError, TypeError):
                setattr(table, f"_table_cache_{k}", v)

    def _extract_kernel_parameter_values(self, sknl, kwargs):
        if sknl is None:
            return {}
        kextra = _kextra_mapping(kwargs)
        base = sknl.get_base_kernel() if hasattr(sknl, "get_base_kernel") else sknl
        params, cname = {}, sknl.__class__.__name__
        for attr in ("helmholtz_k_name", "yukawa_lambda_name"):
            pname = getattr(base, attr, None)
            if not isinstance(pname, str) or not pname:
                continue
            val = (
                kextra[pname]
                if (kextra is not None and pname in kextra) else kwargs.get(pname)
            )
            if val is None:
                raise TypeError(f"missing kernel parameter {pname!r} for {cname}")
            try:
                complex(val)
            except Exception as exc:
                raise TypeError(
                    f"kernel parameter {pname!r} must be numeric for {cname}"
                ) from exc
            params[pname] = val
        return params

    @staticmethod
    def _kernel_parameter_values_match(lval, rval):
        lc, rc = complex(lval), complex(rval)
        if np.isclose(lc, rc, rtol=1e-12, atol=1e-15):
            return True
        t = 64 * np.finfo(np.float32).eps
        return bool(np.isclose(np.complex64(lc), np.complex64(rc), rtol=t, atol=t))

    def _resolve_sumpy_kernel(self, dim, kt, kwargs, *, allow_missing=False):
        ch_kw = {k: kwargs[k] for k in _CH_KWARGS if k in kwargs}
        if (sknl := kwargs.get("sumpy_knl")) is not None:
            if ch_kw:
                raise TypeError("cannot mix sumpy_knl with Cahn-Hilliard b/c")
            return sknl
        try:
            return self.get_sumpy_kernel(dim, kt, **ch_kw)
        except NotImplementedError:
            if allow_missing:
                return None
            raise

    def _resolve_kernel_bundle(self, req, kwargs, require_sumpy_kernel):
        from volumential.tables.recipes import kernel_arguments_from_options

        sknl = self._resolve_sumpy_kernel(
            req.dim, req.kernel_type, kwargs, allow_missing=True
        )
        scale = self.get_kernel_function_type(req.dim, req.kernel_type)
        if require_sumpy_kernel and sknl is None:
            raise RuntimeError(
                f"DuffyRadial requires sumpy kernel; {req.kernel_type!r} unsupported"
            )
        kfunc = (
            _pl._LazySumpyKernelCallable(
                sknl, req.dim,
                {
                    **kernel_arguments_from_options(sknl, kwargs),
                    **self._extract_kernel_parameter_values(sknl, kwargs),
                },
            )
            if sknl is not None else None
        )
        return _t.TableKernelBundle(kfunc, scale, sknl)

    def get_kernel_function(self, dim, kernel_type, **kwargs):
        """Return a numerical kernel callable derived from a sumpy kernel."""
        if unk := sorted(set(kwargs) - {"sumpy_knl", *_CH_KWARGS}):
            raise TypeError(f"unsupported kwargs: {', '.join(unk)}")
        if (sknl := self._resolve_sumpy_kernel(dim, kernel_type, kwargs)) is None:
            raise RuntimeError(f"kernel_type={kernel_type!r} has no sumpy kernel")
        return _tbl.sumpy_kernel_to_lambda(sknl)

    def get_sumpy_kernel(self, dim, kernel_type, **kwargs):
        """Return the symbolic :mod:`sumpy` kernel for *(dim, kernel_type)*."""
        if unk := sorted(set(kwargs) - _CH_KWARGS):
            raise TypeError(f"unsupported kwargs: {', '.join(unk)}")
        ch_kw = {k: kwargs[k] for k in _CH_KWARGS if k in kwargs}
        if ch_kw and not kernel_type.startswith("Cahn-Hilliard"):
            raise TypeError("Cahn-Hilliard b/c require a Cahn-Hilliard kernel_type")
        if kernel_type == "Constant":
            from volumential.kernels.free_space import ConstantKernel

            return ConstantKernel(dim)
        if kernel_type in _BASE_SUMPY_KERNELS:
            sm = _require_sumpy_kernel_mod()
            return getattr(sm, _BASE_SUMPY_KERNELS[kernel_type])(dim)

        base, _, suf = kernel_type.rpartition("-")
        is_src = base in _BASE_SUMPY_KERNELS and suf in ("SrcDx", "SrcDy", "SrcDz")
        is_tgt = (
            suf in ("Dx", "Dy", "Dz") and base in _TARGET_DERIV_BASES
        ) or kernel_type in _t._INTERNAL_KERNELS
        if is_src or is_tgt:
            axes = ["xyz".index(a) for a in (suf[-1:] if is_src else suf[1:])]
            _check_axis(dim, max(axes), kernel_type)
            sm = _require_sumpy_kernel_mod()
            sknl = self.get_sumpy_kernel(dim, base, **({} if is_src else kwargs))
            op = sm.AxisSourceDerivative if is_src else sm.AxisTargetDerivative
            for ax in reversed(axes):
                sknl = op(ax, sknl)
            return sknl
        if kernel_type in ("Cahn-Hilliard", "Cahn-Hilliard-Laplacian"):
            from volumential.kernels.free_space import (
                CahnHilliardKernel,
                _CahnHilliardLaplacianKernel,
                _extract_cahn_hilliard_coefficients,
            )

            coeffs = _extract_cahn_hilliard_coefficients(ch_kw, "get_sumpy_kernel")
            is_lap = kernel_type == "Cahn-Hilliard-Laplacian"
            if coeffs is None:
                sm = _require_sumpy_kernel_mod()
                knl = sm.FactorizedBiharmonicKernel(dim)
                return sm.LaplacianTargetDerivative(knl) if is_lap else knl
            cls = _CahnHilliardLaplacianKernel if is_lap else CahnHilliardKernel
            return cls(dim, b=coeffs[0], c=coeffs[1])
        raise NotImplementedError(f"Kernel type {kernel_type!r} not supported.")

    def get_kernel_function_type(self, dim, kernel_type):
        """Return the homogeneous scaling class or ``None``."""
        if kernel_type == "Laplace" and dim >= 2:
            return "log" if dim == 2 else "inv_power"
        if kernel_type == "Constant" and 1 <= dim <= 3:
            return "const"
        if kernel_type in ("Laplace", "Constant"):
            raise NotImplementedError("Kernel scaling not supported")
        return None

    def _own_sumpy_kernel(self, req):
        try:
            return self.get_sumpy_kernel(req.dim, req.kernel_type)
        except ValueError:
            return None

    def _require_identity_kernel(self, req, kwargs):
        if (sknl := kwargs.get("sumpy_knl")) is not None:
            own = self.get_sumpy_kernel(req.dim, req.kernel_type)
            if not (type(sknl) is type(own) and sknl == own):
                raise ValueError(
                    f"builder='identity' builds {own} for {req.kernel_type!r}; "
                    f"sumpy_knl={sknl} is another kernel"
                )
        if (kextra := _kextra_mapping(kwargs)) is not None and (
            given := sorted(str(k) for k, v in kextra.items() if v is not None)
        ):
            raise ValueError(
                f"builder='identity' takes no kernel args; got {', '.join(given)}"
            )

    def _auto_identity_options_ok(self, req, kwargs):
        if (
            not self._builds_in_float64_for(self._resolve_table_dtype(kwargs))
            or bool(set(_non_none(kwargs)) - _t._IDENTITY_AUTO_REQUEST_KWARGS)
            or not self._has_only_benign_table_options()
        ):
            return False
        try:
            self._require_identity_kernel(req, kwargs)
        except (TypeError, ValueError):
            return False
        return True

    def _should_use_identity_builder(self, req, builder, kwargs):
        from volumential.tables import identity as idm

        builder = _pl._validate_builder(builder)
        id_cfg = kwargs.get("identity_config")
        if builder == "duffy":
            if id_cfg is not None:
                raise TypeError("identity_config cannot be used with duffy")
            return False
        dt, pair = self._resolve_table_dtype(kwargs), (req.dim, req.kernel_type)
        if builder == "identity":
            if (
                kwargs.get("build_config") is not None
                or kwargs.get("duffy_config") is not None
            ):
                raise ValueError(
                    "cannot combine builder='identity' with build_config"
                )
            sup_all = idm.SUPPORTED_IDENTITY_KERNELS + idm.INTERNAL_IDENTITY_KERNELS
            if pair not in sup_all:
                sup = ", ".join(
                    f"({d}, {k!r})" for d, k in idm.SUPPORTED_IDENTITY_KERNELS
                )
                raise NotImplementedError(
                    f"builder='identity' does not support {pair!r}; supported: {sup}"
                )
            if not self._builds_in_float64_for(dt):
                raise ValueError(
                    f"builder='identity' float64 tables are not cast to {dt!r}"
                )
            self._require_identity_kernel(req, kwargs)
            return True
        auto_all = idm.AUTOMATIC_IDENTITY_KERNELS + idm.INTERNAL_IDENTITY_KERNELS
        return (
            pair in auto_all
            and req.q_order
            <= idm.max_identity_order(req.dim, req.kernel_type, id_cfg)
            and self._auto_identity_options_ok(req, kwargs)
        )

    @staticmethod
    def _builds_in_float64_for(dt):
        return dt in _t._IDENTITY_CAST_DTYPES or bool(
            np.can_cast(np.float64, dt, casting="safe")
        )
    def _has_only_benign_table_options(self):
        return all(
            k in _t._IDENTITY_BENIGN_TABLE_KWARGS
            or (k == "use_symmetry" and bool(v))
            for k, v in self.table_extra_kwargs.items()
        )

    def _recipe_kernel(self, req, kwargs):
        sknl = kwargs.get("sumpy_knl")
        if req.kernel_type not in _t._REGISTERED_KERNELS:
            return sknl
        if req.kernel_type not in _t._RECIPE_KERNELS:
            return None
        own = self._own_sumpy_kernel(req)
        if own is not None and (
            sknl is None or (type(sknl) is type(own) and sknl == own)
        ):
            return own
        return None

    @staticmethod
    def _find_recipe(kernel, kwargs):
        from volumential.tables import recipes as rmod

        return rmod.find_recipe(
            kernel,
            source_direction=rmod.source_direction_from_options(kernel, kwargs),
            kernel_arguments=rmod.kernel_arguments_from_options(kernel, kwargs),
        )

    def _recipe_candidate(self, req, kwargs):
        from volumential.tables import recipes as rmod

        knl = self._recipe_kernel(req, kwargs)
        kex = kwargs.get("kernel_extra_kwargs")
        if (
            knl is None or getattr(knl, "dim", None) != req.dim
            or (kex is not None and not isinstance(kex, Mapping))
        ):
            return None
        names = set(rmod.recipe_argument_names(knl))
        opts = (
            {"symmetry_source_direction", *names}
            if rmod.source_direction_argument_names(knl) else names
        )
        if (
            set(_non_none(kwargs)) - _t._IDENTITY_AUTO_REQUEST_KWARGS - opts
            or set(_non_none(kex)) - names
            or not self._builds_in_float64_for(self._resolve_table_dtype(kwargs))
            or not self._has_only_benign_table_options()
        ):
            return None
        return self._find_recipe(knl, kwargs)

    def _recipe_for_request(self, req, builder, kwargs):
        if _pl._validate_builder(builder) != "auto":
            return None
        if (recipe := self._recipe_candidate(req, kwargs)) is None:
            return None
        bopts = {
            "dtype": np.float64, "identity_config": kwargs.get("identity_config"),
        }
        ok = all(
            self._should_use_identity_builder(
                _t.TableRequest.from_args(
                    req.dim, b, req.q_order, req.source_box_level
                ),
                "auto", bopts,
            )
            for b in recipe.base_tables
        )
        return recipe if ok else None

    def _windowed_kernel(self, req, kwargs):
        sknl, kt = kwargs.get("sumpy_knl"), req.kernel_type
        reg = kt in _t._REGISTERED_KERNELS
        if reg and (
            kt not in self._WINDOWED_REGISTERED_KERNELS or req.dim not in (2, 3)
        ):
            return None
        named = (
            sknl is None
            and req.dim in (2, 3)
            and kt in self._WINDOWED_NAMED_KERNELS
        )
        if reg or named:
            if (own := self._own_sumpy_kernel(req)) is None:
                return None
            if sknl is None:
                sknl = own
            elif type(sknl) is not type(own) or (
                hasattr(own, "axis") and (
                    getattr(sknl, "axis", None) != getattr(own, "axis", None)
                    or type(getattr(sknl, "inner_kernel", None))
                    is not type(getattr(own, "inner_kernel", None))
                )
            ):
                return None
        return sknl if getattr(sknl, "dim", None) == req.dim else None

    def _windowed_request(self, req, builder, kwargs):
        if _pl._validate_builder(builder) != "auto":
            return None, None
        knl = self._windowed_kernel(req, kwargs)
        kex = kwargs.get("kernel_extra_kwargs")
        if knl is None or (kex is not None and not isinstance(kex, Mapping)):
            return None, None
        from volumential.tables import windowed_rke as wrke

        name, given, gargs = (
            wrke.kernel_parameter_name(knl), _non_none(kwargs), _non_none(kex)
        )
        vals = [] if name is None else [s[name] for s in (gargs, given) if name in s]
        if (
            set(given)
            - {"dtype", "sumpy_knl", "kernel_extra_kwargs", "window_theta", name}
            or set(gargs) - {name}
            or len({wrke.scalar_kernel_parameter(v) for v in vals}) > 1
            or not self._has_only_benign_table_options()
        ):
            return None, None
        if (tbl := wrke.find_windowed_table(knl, vals[0] if vals else None)) is None:
            return None, None
        dt = self._resolve_table_dtype(kwargs)
        if not (
            np.can_cast(tbl.value_dtype, dt, casting="safe")
            or (
                dt in _t._IDENTITY_CAST_DTYPES
                and np.can_cast(tbl.value_dtype, dt, casting="same_kind")
            )
        ):
            return None, None
        w_th = (
            given["window_theta"]
            if "window_theta" in given
            else self.table_extra_kwargs.get("window_theta")
        )
        if w_th is None:
            w_th = wrke.AUTOMATIC_WINDOW_THETA
        ext = self._source_box_extent_for_level(req.source_box_level)
        rsn = tbl.limit_exceeded(req.q_order, ext, window_theta=w_th)
        if rsn is not None:
            return None, rsn
        eff_w = wrke.resolve_window_theta(
            abs(tbl.parameter) * ext, w_th, dim=tbl.dim
        )
        kopt = tbl.kernel if kwargs.get("sumpy_knl") is None else knl
        opts: dict[str, Any] = {"dtype": kwargs.get("dtype"), "sumpy_knl": kopt}
        if name is not None:
            opts["kernel_extra_kwargs"] = {name: tbl.parameter}
        if eff_w != wrke.AUTOMATIC_WINDOW_THETA or "window_theta" in given:
            opts["window_theta"] = eff_w
        return _t._WindowedRequest(tbl, kopt, opts, window_theta=eff_w), None

    @staticmethod
    def _recorded_kernel_parameter(lkw, name):
        if name is not None:
            for key in (f"kernel_arg:{name}", name):
                if lkw.get(key) is not None:
                    return lkw[key]
        elif lkw.get(_t._MAXWELL_WAVE_NUMBER_KEY) is not None:
            return lkw[_t._MAXWELL_WAVE_NUMBER_KEY]
        from volumential.tables.windowed_rke import WINDOWED_PROVENANCE_METHOD

        if lkw.get("provenance_method") == WINDOWED_PROVENANCE_METHOD:
            return lkw.get("provenance_parameter")
        return None

    def _slot_and_options(self, req, builder, kwargs, *, replace_duffy=False):
        win, _ = self._windowed_request(req, builder, kwargs)
        if win is None:
            return req, kwargs, False
        slot = _t.TableRequest.from_args(
            req.dim, win.table.cache_name, req.q_order, req.source_box_level
        )
        opts = dict(win.options)
        if slot == req:
            return slot, opts, False
        exists, bm = self._record_build_method(req)  # type: ignore[attr-defined]
        if exists:
            from volumential.tables import windowed_rke as wrke

            name = wrke.kernel_parameter_name(win.kernel)
            skey = self._slot_key(req)  # type: ignore[attr-defined]
            params = (
                *skey, f"kernel_arg:{name}", str(name),
                _t._MAXWELL_WAVE_NUMBER_KEY,
            )
            rows = self.datafile.execute(
                "SELECT key, value_type, value_text FROM nearfield_cache_kwargs "
                f"WHERE {_t._SLOT_WHERE} AND key IN "
                "(?, ?, ?, 'provenance_method', 'provenance_parameter')", params,
            ).fetchall()
            rec = self._recorded_kernel_parameter(
                {r[0]: _pl._deserialize_scalar(r[1], r[2]) for r in rows}, name
            )
            same = wrke.scalar_kernel_parameter(rec) == win.table.parameter
            bm = (bm or _t._TABLE_BUILD_METHOD) if same else None
        else:
            bm = None
        if bm == _tbl.EXTERNAL_TABLE_BUILD_METHOD:
            return req, opts, False
        has_slot = self._record_exists(slot)  # type: ignore[attr-defined]
        if _pl._is_duffy_build_method(bm) and bm and not has_slot:
            return (slot if replace_duffy else req), opts, replace_duffy
        return slot, opts, False

    def _warn_of_duffy_fallback(self, req, builder, kwargs, *, from_cache=False):
        if _pl._validate_builder(builder) != "auto":
            return
        from volumential.tables import identity as idm

        pairs = idm.AUTOMATIC_IDENTITY_KERNELS + idm.INTERNAL_IDENTITY_KERNELS
        id_cfg, rsn = kwargs.get("identity_config"), None
        if (req.dim, req.kernel_type) in pairs:
            m = idm.max_identity_order(req.dim, req.kernel_type, id_cfg)
            if req.q_order > m and self._auto_identity_options_ok(req, kwargs):
                rsn = (
                    f"q_order={req.q_order} exceeds max_q_order={m} "
                    f"for {req.dim}D {req.kernel_type!r}"
                )
        elif (recipe := self._recipe_candidate(req, kwargs)) and recipe.base_tables:
            bopts, over = {"dtype": np.float64, "identity_config": id_cfg}, []
            for b in recipe.base_tables:
                breq = _t.TableRequest.from_args(
                    req.dim, b, req.q_order, req.source_box_level
                )
                if self._should_use_identity_builder(breq, "auto", bopts):
                    continue
                if (req.dim, b) not in pairs or req.q_order <= (
                    bm := idm.max_identity_order(req.dim, b, id_cfg)
                ):
                    over = []
                    break
                over.append((bm, b))
            if over:
                mm, wb = min(over)
                rsn = (
                    f"q_order={req.q_order} exceeds max_q_order={mm} for base "
                    f"{req.dim}D {wb!r} required by {req.dim}D {req.kernel_type!r}"
                )
        if rsn is not None:
            act = "Serving cached table" if from_cache else "Building the table"
            prep = "built by" if from_cache else "by"
            warnings.warn(
                f"{act} {_pl._describe_slot(req)} {prep} Duffy quadrature instead "
                f"of identity: {rsn}. Pass builder='duffy' to silence or "
                "identity_config=IdentityBuildConfig(max_q_order=...) to raise.",
                UserWarning, stacklevel=3,
            )
            return
        if not from_cache and (
            wrsn := self._windowed_request(req, builder, kwargs)[1]
        ):
            warnings.warn(
                f"building {_pl._describe_slot(req)} by Duffy quadrature, not from "
                f"windowed channels: {wrsn}. Pass builder='duffy' to silence or "
                "window_theta='auto' for matched high-theta windows.",
                RuntimeWarning, stacklevel=3,
            )

    def _automatic_build_method(self, req, kwargs):
        if self._should_use_identity_builder(req, "auto", kwargs):
            return "identity"
        if self._recipe_for_request(req, "auto", kwargs) is not None:
            return "recipe"
        return "windowed" if self._windowed_request(req, "auto", kwargs)[0] else None
    def _auto_builds_off_duffy(self, req, kwargs):
        return self._automatic_build_method(req, kwargs) is not None

    def _keeps_record_from_duffy_build(self, req, kwargs):
        exists, bm = self._record_build_method(req)  # type: ignore[attr-defined]
        if not (exists and bm == _tbl.EXTERNAL_TABLE_BUILD_METHOD):
            return False
        request: dict[str, Any] = {}
        if not self._auto_builds_off_duffy(req, request):
            from volumential.tables.recipes import recipe_argument_names
            from volumential.tables.windowed_rke import kernel_parameter_name

            opts = (
                "sumpy_knl", "kernel_extra_kwargs", "symmetry_source_direction",
                "window_theta",
                *recipe_argument_names(kwargs.get("sumpy_knl")),
                kernel_parameter_name(self._windowed_kernel(req, kwargs)),
            )
            request = {k: kwargs[k] for k in opts if k is not None and k in kwargs}
            if not self._auto_builds_off_duffy(req, request):
                return False
        saved = self.last_load_timings
        try:
            fn = self._load_saved_table_for_request  # type: ignore[attr-defined]
            fn(req, **request)
        except (KeyError, AssertionError):
            return False
        finally:
            self.last_load_timings = saved
        return True
