# SPDX-License-Identifier: MIT
"""Kernel resolution and automatic builder routing mixin for table cache."""

from __future__ import annotations

import contextlib
import json
import warnings
from collections.abc import Mapping
from dataclasses import is_dataclass

import numpy as np

from volumential.tables import table as _table_mod
from volumential.tables.cache._payload import (
    _describe_slot,
    _deserialize_scalar,
    _is_duffy_build_method,
    _LazySumpyKernelCallable,
    _normalize_symmetry_source_direction,
    _to_stable_jsonable,
    _validate_builder,
)
from volumential.tables.cache._types import (
    _IDENTITY_AUTO_REQUEST_KWARGS,
    _IDENTITY_BENIGN_TABLE_KWARGS,
    _IDENTITY_CAST_DTYPES,
    _INTERNAL_KERNELS,
    _MAXWELL_WAVE_NUMBER_KEY,
    _RECIPE_KERNELS,
    _REGISTERED_KERNELS,
    _SLOT_WHERE,
    _TABLE_BUILD_METHOD,
    TableKernelBundle,
    TableRequest,
    _WindowedRequest,
)
from volumential.tables.table import EXTERNAL_TABLE_BUILD_METHOD, DuffyBuildConfig


def _maxwell_wave_number_lazy(sknl):
    """Return the Maxwell wave number for *sknl*, or ``None``."""
    if sknl is None:
        return None
    try:
        from volumential.kernels.free_space import maxwell_wave_number
    except ImportError:
        return None
    return maxwell_wave_number(sknl)


def _require_sumpy_kernel_mod():
    """Lazily import ``sumpy.kernel`` with an actionable ``[bie]`` hint."""
    try:
        import sumpy.kernel as sknl_mod
    except ImportError as exc:
        raise ImportError(
            "Symbolic near-field kernel lookup requires optional BIE "
            "dependencies ('sumpy'). Install volumential[bie] "
            "(or volumential[inducer])."
        ) from exc
    return sknl_mod


class _TableCacheRoutingMixin:
    """Request normalization, kernel bundle lookup, and builder routing mixin."""

    _LEGACY_REMOVED_BUILD_CONFIG_KEYS = frozenset(
        {
            "auto_tune",
            "auto_tune_tol",
            "auto_tune_max_regular_order",
            "auto_tune_max_radial_order",
        }
    )

    # {{{ request & kernel resolution

    def _source_box_extent_for_level(self, source_box_level):
        return self.root_extent * (2 ** (-source_box_level))

    @staticmethod
    def _coerce_table_request(table_request):
        if not isinstance(table_request, TableRequest):
            raise TypeError("table_request must be a TableRequest")
        return TableRequest.from_args(
            table_request.dim,
            table_request.kernel_type,
            table_request.q_order,
            table_request.source_box_level,
        )

    @classmethod
    def _decode_build_config(cls, cfg_json):
        if not cfg_json:
            return None
        dec = json.loads(cfg_json)
        if not isinstance(dec, dict):
            raise TypeError("stored build_config_json must decode to a dict")
        return DuffyBuildConfig(
            **{
                k: v
                for k, v in dec.items()
                if k not in cls._LEGACY_REMOVED_BUILD_CONFIG_KEYS
            }
        )

    @staticmethod
    def _build_config_json(kwargs):
        cfg = kwargs.get("build_config")
        if cfg is None:
            return None
        if not (is_dataclass(cfg) and not isinstance(cfg, type)):
            raise TypeError("build_config must be a dataclass instance")
        return json.dumps(
            _to_stable_jsonable(cfg), sort_keys=True, separators=(",", ":")
        )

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
        sym_dir = _normalize_symmetry_source_direction(
            ckw.pop("symmetry_source_direction", None)
        )
        if sym_dir is not None:
            ckw["symmetry_source_direction_json"] = json.dumps(sym_dir)
        cfg_json = self._build_config_json(kwargs)
        if cfg_json is not None:
            ckw["build_config_json"] = cfg_json
            ckw.pop("build_config", None)
        # a Maxwell component carries its wave number itself
        wave_number = _maxwell_wave_number_lazy(kwargs.get("sumpy_knl"))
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
        if builder == "identity" or (
            builder == "auto" and self._auto_builds_off_duffy(req, kwargs)
        ):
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
        if cfg is None and isinstance(
            getattr(table, "build_config_json", None), str
        ):
            try:
                cfg = DuffyBuildConfig(**json.loads(table.build_config_json))
            except Exception:
                cfg = None
        if cfg is not None:
            meta["_table_cache_build_config"] = cfg
        for attr, val in meta.items():
            with contextlib.suppress(AttributeError, TypeError):
                setattr(table, attr, val)

    def _extract_kernel_parameter_values(self, sumpy_knl, kwargs):
        if sumpy_knl is None:
            return {}
        kextra = kwargs.get("kernel_extra_kwargs")
        if kextra is not None and not isinstance(kextra, Mapping):
            raise TypeError("kernel_extra_kwargs must be a mapping")
        base = (
            sumpy_knl.get_base_kernel()
            if hasattr(sumpy_knl, "get_base_kernel")
            else sumpy_knl
        )
        params = {}
        for attr in ("helmholtz_k_name", "yukawa_lambda_name"):
            pname = getattr(base, attr, None)
            if not isinstance(pname, str) or not pname:
                continue
            val = (
                kextra[pname]
                if (kextra is not None and pname in kextra)
                else kwargs.get(pname)
            )
            if val is None:
                raise TypeError(
                    f"missing kernel parameter {pname!r} for "
                    f"{sumpy_knl.__class__.__name__}"
                )
            try:
                complex(val)
            except Exception as exc:
                raise TypeError(
                    f"kernel parameter {pname!r} must be numeric for "
                    f"{sumpy_knl.__class__.__name__}"
                ) from exc
            params[pname] = val
        return params

    @staticmethod
    def _kernel_parameter_values_match(loaded_value, requested_value):
        lc, rc = complex(loaded_value), complex(requested_value)
        if np.isclose(lc, rc, rtol=1e-12, atol=1e-15):
            return True
        eps32 = np.finfo(np.float32).eps
        return bool(
            np.isclose(
                np.complex64(lc),
                np.complex64(rc),
                rtol=64 * eps32,
                atol=64 * eps32,
            )
        )

    def _resolve_kernel_bundle(self, req, kwargs, require_sumpy_kernel):
        from volumential.tables.recipes import kernel_arguments_from_options

        ch_kw = {k: kwargs[k] for k in ("b", "c", "approx_at_origin") if k in kwargs}
        if kwargs.get("sumpy_knl") is not None:
            if ch_kw:
                raise TypeError(
                    "cannot mix sumpy_knl with Cahn-Hilliard coefficients b/c"
                )
            sknl = kwargs["sumpy_knl"]
        else:
            try:
                sknl = self.get_sumpy_kernel(req.dim, req.kernel_type, **ch_kw)
            except NotImplementedError:
                sknl = None
        scale_type = self.get_kernel_function_type(req.dim, req.kernel_type)
        if require_sumpy_kernel and sknl is None:
            raise RuntimeError(
                "DuffyRadial table builder requires a sumpy kernel; "
                f"kernel_type={req.kernel_type!r} is unsupported."
            )
        kfunc = (
            _LazySumpyKernelCallable(
                sknl,
                req.dim,
                {
                    **kernel_arguments_from_options(sknl, kwargs),
                    **self._extract_kernel_parameter_values(sknl, kwargs),
                },
            )
            if sknl is not None
            else None
        )
        return TableKernelBundle(
            kernel_func=kfunc, kernel_scale_type=scale_type, sumpy_kernel=sknl
        )

    def get_kernel_function(self, dim, kernel_type, **kwargs):
        """Return a numerical kernel callable derived from a sumpy kernel."""
        unknown = sorted(set(kwargs) - {"sumpy_knl", "b", "c", "approx_at_origin"})
        if unknown:
            raise TypeError(
                f"unsupported kwargs for get_kernel_function: {', '.join(unknown)}"
            )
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
            raise TypeError(
                f"unsupported kwargs for get_sumpy_kernel: {', '.join(unknown)}"
            )
        ch_kw = {k: kwargs[k] for k in ("b", "c", "approx_at_origin") if k in kwargs}
        if ch_kw and not kernel_type.startswith("Cahn-Hilliard"):
            raise TypeError(
                "Cahn-Hilliard coefficients b/c require a Cahn-Hilliard kernel_type"
            )

        if kernel_type == "Constant":
            from volumential.kernels.free_space import ConstantKernel

            return ConstantKernel(dim)
        if kernel_type in ("Laplace", "Biharmonic", "Yukawa", "Helmholtz"):
            sknl_mod = _require_sumpy_kernel_mod()

            return {
                "Laplace": sknl_mod.LaplaceKernel,
                "Biharmonic": sknl_mod.BiharmonicKernel,
                "Yukawa": sknl_mod.YukawaKernel,
                "Helmholtz": sknl_mod.HelmholtzKernel,
            }[kernel_type](dim)

        base_name, _, suffix = kernel_type.rpartition("-")
        if base_name in (
            "Laplace",
            "Biharmonic",
            "Yukawa",
            "Helmholtz",
        ) and suffix in (
            "SrcDx",
            "SrcDy",
            "SrcDz",
        ):
            sknl_mod = _require_sumpy_kernel_mod()

            axis = ("SrcDx", "SrcDy", "SrcDz").index(suffix)
            if axis >= dim:
                raise ValueError(
                    f"{kernel_type} requires dimension at least {axis + 1}"
                )
            return sknl_mod.AxisSourceDerivative(
                axis, self.get_sumpy_kernel(dim, base_name)
            )

        if suffix in ("Dx", "Dy", "Dz") and base_name in (
            "Laplace",
            "Biharmonic",
            "Yukawa",
            "Helmholtz",
            "Cahn-Hilliard",
            "Cahn-Hilliard-Laplacian",
        ):
            sknl_mod = _require_sumpy_kernel_mod()

            axis = ("Dx", "Dy", "Dz").index(suffix)
            if axis >= dim:
                raise ValueError(
                    f"{kernel_type} requires dimension at least {axis + 1}"
                )
            return sknl_mod.AxisTargetDerivative(
                axis, self.get_sumpy_kernel(dim, base_name, **kwargs)
            )

        if kernel_type in _INTERNAL_KERNELS:
            sknl_mod = _require_sumpy_kernel_mod()

            axes = ["xyz".index(axis) for axis in suffix[1:]]
            if max(axes) >= dim:
                raise ValueError(
                    f"{kernel_type} requires dimension at least {max(axes) + 1}"
                )
            sknl = self.get_sumpy_kernel(dim, base_name)
            for axis in reversed(axes):
                sknl = sknl_mod.AxisTargetDerivative(axis, sknl)
            return sknl

        if kernel_type.startswith("Cahn-Hilliard"):
            from volumential.kernels.free_space import (
                CahnHilliardKernel,
                _CahnHilliardLaplacianKernel,
                _extract_cahn_hilliard_coefficients,
            )

            coeffs = _extract_cahn_hilliard_coefficients(ch_kw, "get_sumpy_kernel")
            if coeffs is None:
                sknl_mod = _require_sumpy_kernel_mod()

                base_knl = sknl_mod.FactorizedBiharmonicKernel(dim)
            else:
                if kernel_type == "Cahn-Hilliard-Laplacian":
                    return _CahnHilliardLaplacianKernel(
                        dim, b=coeffs[0], c=coeffs[1]
                    )
                base_knl = CahnHilliardKernel(dim, b=coeffs[0], c=coeffs[1])
            if kernel_type == "Cahn-Hilliard":
                return base_knl
            if kernel_type == "Cahn-Hilliard-Laplacian":
                sknl_mod = _require_sumpy_kernel_mod()

                return sknl_mod.LaplacianTargetDerivative(base_knl)

        raise NotImplementedError(f"Kernel type {kernel_type!r} not supported.")

    def get_kernel_function_type(self, dim, kernel_type):
        """Return the homogeneous scaling class (``'log'``, ``'inv_power'``, ``'const'``, or ``None``)."""  # noqa: E501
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

    # {{{ builder routing (identity, recipe, windowed, duffy)

    def _require_identity_kernel(self, req, kwargs):
        sknl = kwargs.get("sumpy_knl")
        if sknl is not None:
            own = self.get_sumpy_kernel(req.dim, req.kernel_type)
            if not (type(sknl) is type(own) and sknl == own):
                raise ValueError(
                    f"builder='identity' builds the table of {own}, the kernel of "
                    f"kernel_type={req.kernel_type!r}; sumpy_knl={sknl} is "
                    "another kernel"
                )
        kextra = kwargs.get("kernel_extra_kwargs")
        if kextra is not None:
            if not isinstance(kextra, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            given = sorted(str(k) for k, v in kextra.items() if v is not None)
            if given:
                raise ValueError(
                    "builder='identity' builds tables without kernel arguments; "
                    f"got kernel_extra_kwargs for {', '.join(given)}"
                )

    def _requests_own_kernel(self, req, kwargs):
        """Whether the kernel options of *kwargs* describe the slot's own kernel."""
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
        has_duffy = (
            kwargs.get("build_config") is not None
            or kwargs.get("duffy_config") is not None
        )
        id_cfg = kwargs.get("identity_config")
        if builder == "duffy":
            if id_cfg is not None:
                raise TypeError(
                    "identity_config cannot be used with builder='duffy'"
                )
            return False

        table_dtype = self._resolve_table_dtype(kwargs)
        dtype_ok = self._builds_in_float64_for(table_dtype)
        if builder == "identity":
            if has_duffy:
                raise ValueError(
                    "cannot combine builder='identity' with build_config"
                )
            if (
                req.dim,
                req.kernel_type,
            ) not in SUPPORTED_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS:
                s = ", ".join(
                    f"({d}, {k!r})" for d, k in SUPPORTED_IDENTITY_KERNELS
                )
                raise NotImplementedError(
                    f"builder='identity' does not support dim={req.dim!r}, "
                    f"kernel_type={req.kernel_type!r}; supported: {s}"
                )
            if not dtype_ok:
                raise ValueError(
                    "builder='identity' produces float64 tables, which are not "
                    f"cast to {table_dtype!r}"
                )
            self._require_identity_kernel(req, kwargs)
            return True

        if (
            req.dim,
            req.kernel_type,
        ) not in AUTOMATIC_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS:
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
        """Whether a float64 build serves *table_dtype*, as-is or cast."""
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
        if sknl is None or (type(sknl) is type(own) and sknl == own):
            return own
        return None

    @staticmethod
    def _find_recipe(kernel, kwargs):
        """*kernel*'s recipe for the source direction and constants in *kwargs*."""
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

    def _recipe_candidate(self, req, kwargs):
        """Return the matching :class:`KernelRecipe` before base-order checks."""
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
            {"symmetry_source_direction", *names}
            if source_direction_argument_names(kernel)
            else names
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
        return self._find_recipe(kernel, kwargs)

    def _recipe_for_request(self, req, builder, kwargs):
        """The recipe the automatic builder uses for *req*, or *None*.

        Only where the identity builder makes every base table at the
        requested order and the request has no option a recipe does not take.
        """
        if _validate_builder(builder) != "auto":
            return None
        recipe = self._recipe_candidate(req, kwargs)
        if recipe is None:
            return None
        base_options = {
            "dtype": np.float64,
            "identity_config": kwargs.get("identity_config"),
        }
        for base in recipe.base_tables:
            base_req = TableRequest.from_args(
                req.dim, base, req.q_order, req.source_box_level
            )
            if not self._should_use_identity_builder(base_req, "auto", base_options):
                return None
        return recipe

    _WINDOWED_REGISTERED_KERNELS = frozenset(
        {"Yukawa", "Yukawa-Dx", "Yukawa-Dy", "Yukawa-Dz"}
    )
    _WINDOWED_NAMED_KERNELS = frozenset(
        {
            "Yukawa-SrcDx",
            "Yukawa-SrcDy",
            "Yukawa-SrcDz",
            "Helmholtz",
            "Helmholtz-Dx",
            "Helmholtz-Dy",
            "Helmholtz-Dz",
            "Helmholtz-SrcDx",
            "Helmholtz-SrcDy",
            "Helmholtz-SrcDz",
        }
    )

    def _windowed_kernel(self, req, kwargs):
        """The kernel of a request that may have a windowed table, else *None*."""
        sknl = kwargs.get("sumpy_knl")
        if req.kernel_type in _REGISTERED_KERNELS:
            if req.kernel_type not in self._WINDOWED_REGISTERED_KERNELS:
                return None
            if req.dim not in (2, 3):
                return None
            try:
                own = self.get_sumpy_kernel(req.dim, req.kernel_type)
            except ValueError:
                return None
            if sknl is None:
                sknl = own
            elif type(sknl) is not type(own) or (
                hasattr(own, "axis")
                and (
                    getattr(sknl, "axis", None) != own.axis
                    or type(getattr(sknl, "inner_kernel", None))
                    is not type(own.inner_kernel)
                )
            ):
                return None
        elif (
            sknl is None
            and req.dim in (2, 3)
            and req.kernel_type in self._WINDOWED_NAMED_KERNELS
        ):
            try:
                sknl = self.get_sumpy_kernel(req.dim, req.kernel_type)
            except ValueError:
                return None
        return sknl if getattr(sknl, "dim", None) == req.dim else None

    def _windowed_request(self, req, builder, kwargs):
        """``(request, reason)`` for a windowed-channel auto-build candidate.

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
        values = (
            []
            if name is None
            else [src[name] for src in (given_args, given) if name in src]
        )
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
            or (
                dtype in _IDENTITY_CAST_DTYPES
                and np.can_cast(table.value_dtype, dtype, casting="same_kind")
            )
        ):
            return None, None
        reason = table.limit_exceeded(
            req.q_order, self._source_box_extent_for_level(req.source_box_level)
        )
        if reason is not None:
            return None, reason
        kernel_opt = table.kernel if kwargs.get("sumpy_knl") is None else kernel
        options = {"dtype": kwargs.get("dtype"), "sumpy_knl": kernel_opt}
        if name is not None:
            options["kernel_extra_kwargs"] = {name: table.parameter}
        return (
            _WindowedRequest(table=table, kernel=kernel_opt, options=options),
            None,
        )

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
        """Build method of *req*'s record if it matches *windowed*'s parameter.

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
            "SELECT key, value_type, value_text FROM nearfield_cache_kwargs "
            f"WHERE {_SLOT_WHERE} "
            "AND key IN (?, ?, ?, 'provenance_method', 'provenance_parameter')",
            (
                *self._slot_key(req),
                f"kernel_arg:{name}",
                str(name),
                _MAXWELL_WAVE_NUMBER_KEY,
            ),
        ).fetchall()
        recorded = self._recorded_kernel_parameter(
            {
                r["key"]: _deserialize_scalar(r["value_type"], r["value_text"])
                for r in rows
            },
            name,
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
            req.dim, windowed.table.cache_name, req.q_order, req.source_box_level
        )
        if slot == req:
            return slot, False
        build_method = self._slot_holds_windowed_table(req, windowed)
        if build_method == EXTERNAL_TABLE_BUILD_METHOD:
            return req, False
        if (
            _is_duffy_build_method(build_method)
            and build_method
            and not self._record_exists(slot)
        ):
            return (slot, True) if replace_duffy else (req, False)
        return slot, False

    def _slot_and_options(self, req, builder, kwargs, *, replace_duffy=False):
        """``(slot, options, superseded)`` as :meth:`_windowed_slot` gives them."""
        windowed, _ = self._windowed_request(req, builder, kwargs)
        if windowed is None:
            return req, kwargs, False
        slot, superseded = self._windowed_slot(
            req, windowed, replace_duffy=replace_duffy
        )
        return slot, dict(windowed.options), superseded

    def _identity_order_limit_fallback_reason(self, req, builder, kwargs):
        """Return a reason when an identity or recipe table exceeds its order cap."""
        if _validate_builder(builder) != "auto":
            return None
        from volumential.tables.identity import (
            AUTOMATIC_IDENTITY_KERNELS,
            INTERNAL_IDENTITY_KERNELS,
            max_identity_order,
        )

        id_cfg = kwargs.get("identity_config")
        if (
            req.dim,
            req.kernel_type,
        ) in AUTOMATIC_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS:
            max_ord = max_identity_order(req.dim, req.kernel_type, id_cfg)
            if req.q_order <= max_ord:
                return None
            table_dtype = self._resolve_table_dtype(kwargs)
            given = {k for k, v in kwargs.items() if v is not None}
            if (
                not self._builds_in_float64_for(table_dtype)
                or bool(given - _IDENTITY_AUTO_REQUEST_KWARGS)
                or not self._requests_own_kernel(req, kwargs)
                or not self._has_only_benign_table_options()
            ):
                return None
            return (
                f"q_order={req.q_order} exceeds the identity builder limit "
                f"max_q_order={max_ord} for {req.dim}D {req.kernel_type!r}"
            )

        recipe = self._recipe_candidate(req, kwargs)
        if recipe is None or not recipe.base_tables:
            return None
        base_options = {"dtype": np.float64, "identity_config": id_cfg}
        exceeded: list[tuple[int, str]] = []
        for base in recipe.base_tables:
            base_req = TableRequest.from_args(
                req.dim, base, req.q_order, req.source_box_level
            )
            if self._should_use_identity_builder(base_req, "auto", base_options):
                continue
            if (
                req.dim,
                base,
            ) not in AUTOMATIC_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS:
                return None
            base_max = max_identity_order(req.dim, base, id_cfg)
            if req.q_order <= base_max:
                return None
            exceeded.append((base_max, base))
        if not exceeded:
            return None
        min_max, worst_base = min(exceeded)
        return (
            f"q_order={req.q_order} exceeds the identity builder limit "
            f"max_q_order={min_max} for base table {req.dim}D {worst_base!r} "
            f"required by {req.dim}D {req.kernel_type!r}"
        )

    def _warn_of_duffy_fallback(self, req, builder, kwargs, *, from_cache=False):
        """Warn when an automatic table request falls back to Duffy quadrature."""
        id_reason = self._identity_order_limit_fallback_reason(
            req, builder, kwargs
        )
        if id_reason is not None:
            action = "Serving cached table" if from_cache else "Building the table"
            prep = "built by" if from_cache else "by"
            warnings.warn(
                f"{action} {_describe_slot(req)} {prep} Duffy quadrature "
                f"instead of the identity builder: {id_reason}. Default Duffy "
                "quadrature can have large single-entry errors at high orders; "
                "pass builder='duffy' to silence this warning or "
                "identity_config=IdentityBuildConfig(max_q_order=...) to raise "
                "the limit where supported.",
                UserWarning,
                stacklevel=3,
            )
            return
        if from_cache:
            return
        _, reason = self._windowed_request(req, builder, kwargs)
        if reason is not None:
            warnings.warn(
                f"building the table {_describe_slot(req)} by Duffy quadrature, "
                f"not from windowed channels: {reason}. Pass builder='duffy' to "
                "ask for the Duffy table without this warning.",
                RuntimeWarning,
                stacklevel=3,
            )

    def _automatic_build_method(self, req, kwargs):
        """``"identity"``, ``"recipe"``, or ``"windowed"`` if auto-built."""
        if self._should_use_identity_builder(req, "auto", kwargs):
            return "identity"
        if self._recipe_for_request(req, "auto", kwargs) is not None:
            return "recipe"
        if self._windowed_request(req, "auto", kwargs)[0] is None:
            return None
        return "windowed"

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
                "sumpy_knl",
                "kernel_extra_kwargs",
                "symmetry_source_direction",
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

    # }}}
