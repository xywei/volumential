# SPDX-License-Identifier: MIT
"""Factory and near-field selection resolver for volume FMM wranglers."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from volumential.fmm.near_field_selection import (
    DensityKind,
    NearFieldChoice,
    NearFieldOption,
)


if TYPE_CHECKING:
    import pyopencl as cl

    from volumential.fmm.fmmlib import FPNDFMMLibExpansionWrangler
    from volumential.fmm.sumpy import FPNDSumpyExpansionWrangler


def _cfg_get(cfg: Any, key: str) -> Any:
    return cfg.get(key) if isinstance(cfg, Mapping) else getattr(cfg, key, None)


def _default_quad_tol(q: int) -> float:
    return 1e-5 if int(q) <= 4 else 1e-9


def _tier_tol(rep: Any, active_tol: float | None, *, default_fp64: float) -> float:
    if active_tol is not None:
        return float(active_tol)
    return default_fp64 if rep is None else {
        "fp16": 1e-2, "fp32": 1e-5, "mixed": 1e-5
    }.get(rep.resolved, default_fp64)


def _resolve_precision_report(
    prec_mode: str, *, tol: float | None, policy: Any, quad_order: int, dim: int,
    pde_conforming: bool, backend: str, device: Any,
    is_complex: bool = False, warn_on_tol_floor: bool = True,
) -> Any:
    from volumential._runtime.precision import (
        DEFAULT_PRECISION_POLICY,
        auto_precision_tol_for_quad_order,
        device_has_native_fp16,
        device_supports_fp16,
        resolve_precision,
    )

    req_eps = float(tol) if tol is not None else _default_quad_tol(quad_order)
    eff_pol = DEFAULT_PRECISION_POLICY if policy is None else policy
    if prec_mode == "auto":
        eff_eps: float | None = auto_precision_tol_for_quad_order(
            req_eps, quad_order=int(quad_order), dim=int(dim),
            pde_conforming=pde_conforming,
            fp64_max_tol=eff_pol.fp64_max_tol, fp32_max_tol=eff_pol.fp32_max_tol,
        )
        has_fp16 = device_has_native_fp16(device, backend=backend)
    else:
        eff_eps = None if (tol is None and prec_mode in ("fp16", "fp16_mixed")) else req_eps  # noqa: E501
        has_fp16 = device_supports_fp16(device)
    rep = resolve_precision(
        prec_mode, eps=eff_eps, has_fp16=has_fp16, is_complex=is_complex,
        policy=policy, warn_on_tol_floor=warn_on_tol_floor,
    )
    if eff_eps is not None and eff_eps < req_eps and (
        reason := {
            "fp64": "high_order_fp32_conditioning",
            "fp32": "high_order_fp16_conditioning",
        }.get(rep.resolved)
    ):
        return replace(rep, eps=req_eps, fallback_reason=reason)
    return rep


def _merge_precision_cfg(
    pde_conforming: Any, precision: str | None, precision_tol: float | None,
    precision_policy: Any, cl_dev: Any, eff_be: str,
) -> Any:
    if not any(o is not None for o in (precision, precision_tol, precision_policy)):
        return pde_conforming
    from volumential._runtime.precision import (
        device_has_native_fp16,
        device_supports_fp16,
        resolve_precision,
    )
    from volumential.fmm.pde_conforming.config import PDEConformingConfig

    eff = "auto" if precision is None else precision
    resolve_precision(
        eff, eps=None if precision_tol is None else float(precision_tol),
        has_fp16=(
            device_has_native_fp16(cl_dev, backend=eff_be)
            if eff == "auto" else device_supports_fp16(cl_dev)
        ),
        policy=precision_policy, warn_on_tol_floor=False,
    )
    upd: dict[str, Any] = {
        k: v for k, v in (
            ("precision_tol", precision_tol), ("precision_policy", precision_policy)
        ) if v is not None
    }
    if pde_conforming is True or pde_conforming == "auto":
        return PDEConformingConfig(precision=eff, **upd)
    if isinstance(pde_conforming, Mapping):
        merged = dict(pde_conforming, **upd)
        if precision is not None or "precision" not in merged:
            merged["precision"] = eff
        return merged
    if isinstance(pde_conforming, PDEConformingConfig):
        if precision is not None or (
            precision_tol is not None and pde_conforming.precision == "fp64"
        ):
            upd["precision"] = eff
        return replace(pde_conforming, **upd) if upd else pde_conforming
    return pde_conforming


def _resolve_fmm_order(
    req_ord: Any, fmm_level_to_order: Callable[..., int] | None, *,
    auto_trigger: bool, prec_rep: Any, a_tol: float | None, quad_order: int,
    dim_ref: int, tknls: list[Any], k_kw: dict[str, Any], tree_ref: Any,
) -> tuple[Callable[..., int], int | None, bool]:
    if fmm_level_to_order is not None:
        return fmm_level_to_order, None, False
    from volumential.fmm.pde_conforming.config import select_fmm_order

    auto_ord = req_ord == "auto" or (req_ord is None and auto_trigger)
    if auto_ord:
        rext = getattr(tree_ref, "root_extent", None)
        const_ord = select_fmm_order(
            _tier_tol(prec_rep, a_tol, default_fp64=_default_quad_tol(quad_order)),
            dim_ref, tknls, kernel_extra_kwargs=k_kw,
            box_extent=None if rext is None else 0.25 * float(rext),
        )
    elif req_ord is not None:
        if isinstance(req_ord, str):
            raise ValueError(
                f"unknown fmm_order={req_ord!r}; expected 'auto', int >= 1, or None"
            )
        if isinstance(req_ord, bool) or not isinstance(req_ord, (int, np.integer)):
            raise TypeError(f"fmm_order must be int/'auto'/None, got {type(req_ord).__name__}")  # noqa: E501
        if (const_ord := int(req_ord)) < 1:
            raise ValueError(f"fmm_order must be >= 1, got {const_ord}")
    else:
        const_ord = min(16, max(10, 2 * int(quad_order) + 4))
    return (lambda _k, _ka, _t, _lv, _o=const_ord: _o), const_ord, auto_ord


def _resolve_wrangler_near_field(
    near_field: Any, density: Any, pde_conforming: Any, *,
    kernel: Any, quad_order: int, precision: str | None,
    precision_tol: float | None, precision_policy: Any, queue: Any,
) -> tuple[Any, NearFieldChoice]:
    from volumential.fmm.near_field_selection import (
        refuse_near_field_method,
        select_near_field_method,
        validate_density_kind,
        validate_near_field,
    )
    from volumential.fmm.pde_conforming._orbit_fold import wants_orbit_fold
    from volumential.fmm.pde_conforming.config import (
        PDEConformingConfig,
        normalize_pde_conforming_config,
    )

    requested = validate_near_field(near_field)
    density = validate_density_kind(density)
    is_default = isinstance(pde_conforming, str) and pde_conforming == "auto"
    cfg = normalize_pde_conforming_config(pde_conforming)
    cl_mod = sys.modules.get("pyopencl")
    dev_type = getattr(getattr(queue, "device", None), "type", 0)
    is_gpu = bool(cl_mod is not None and (dev_type & cl_mod.device_type.GPU))
    use_c = cfg is not None and cfg.effective_backend == "loopty-c"
    has_prec = any(
        o is not None for o in (precision, precision_tol, precision_policy)
    )
    if cfg is not None:
        if precision is None:
            precision = cfg.precision
            if isinstance(pde_conforming, PDEConformingConfig):
                if precision_tol is not None and precision == "fp64":
                    precision = "auto"
            elif has_prec and not (
                isinstance(pde_conforming, Mapping) and "precision" in pde_conforming
            ):
                precision = "auto"
        precision_tol = cfg.precision_tol if precision_tol is None else precision_tol
        precision_policy = (
            cfg.precision_policy if precision_policy is None else precision_policy
        )
    nf_rep = _resolve_precision_report(
        "fp64" if precision is None else precision, tol=precision_tol,
        policy=precision_policy, quad_order=quad_order, dim=int(kernel.dim),
        pde_conforming=cfg is not None, backend="loopty-c" if use_c else "opencl",
        device=getattr(queue, "device", None), warn_on_tol_floor=False,
    )
    is_fp16 = nf_rep.resolved == "fp16"

    def choose(method: Any, dkind: Any) -> NearFieldChoice:
        return select_near_field_method(
            kernel, dim=int(kernel.dim), quad_order=quad_order,
            target="gpu" if is_gpu and not use_c else "cpu",
            execution="c" if use_c else "opencl",
            dtype="fp16" if is_fp16 else "fp64",
            density=dkind, solver="wrangler", near_field=method,
        )

    if requested == "auto" and density == "resolved":
        choice = choose("auto", density)
        if is_default and not has_prec:
            return pde_conforming, choice
        given = "plain"
        if cfg is not None:
            folds = cfg.list1_fold is True or wants_orbit_fold(
                cfg, dim=int(kernel.dim), quad_order=quad_order, dtype=None,
                precision_mode="fp16" if is_fp16 else "fp64", pure_modes=True,
            )
            given = "folded_pde" if folds else "pde"
        if given not in choice.supported_methods:
            return pde_conforming, choice
        src = "a precision option" if is_default else "the argument pde_conforming"
        return pde_conforming, replace(
            choice, method=given, rationale=f"{given!r}: {src} asks for it.",
            alternatives=(),
        )

    choice = choose(requested, density)
    if choice.method == "plain":
        if not is_default and cfg is not None:
            raise ValueError(
                f"near_field={requested!r} with density={density!r} uses plain "
                "tables, but pde_conforming asks for compressed ones"
            )
        return False, choice
    if cfg is None:
        raise ValueError(
            f"near_field={requested!r} contradicts pde_conforming={pde_conforming!r}"
        )
    folded = choice.method == "folded_pde"
    if cfg.list1_fold != "auto" and cfg.list1_fold is not folded:
        raise ValueError(
            f"near_field={requested!r} contradicts list1_fold={cfg.list1_fold}"
        )
    if folded and cfg.orbit_resident_tables is False:
        raise refuse_near_field_method(
            "folded_pde",
            "it needs orbit-resident tables, and "
            "orbit_resident_tables=False was given",
            [n for n in choice.supported_methods if n != "folded_pde"],
        )
    if isinstance(pde_conforming, PDEConformingConfig):
        return (
            replace(pde_conforming, list1_fold=folded, allow_fallback=False),
            choice,
        )
    opts = dict(pde_conforming) if isinstance(pde_conforming, Mapping) else {}
    return {**opts, "list1_fold": folded, "allow_fallback": False}, choice


def make_volume_fmm_wrangler(
    queue: cl.CommandQueue, traversal: Any, target_kernels: Any,
    near_field_table: Any, quad_order: int, *,
    fmm_order: int | Literal["auto"] | None = None,
    fmm_level_to_order: Callable[..., int] | None = None,
    backend: Literal["sumpy", "fmmlib"] = "sumpy",
    dtype: Any = None, expansion_factory: Any = None,
    kernel_extra_kwargs: Mapping[str, Any] | None = None,
    source_extra_kwargs: Mapping[str, Any] | None = None,
    pde_conforming: Any = "auto", near_field: NearFieldOption = "auto",
    density: DensityKind = "resolved", precision: str | None = None,
    precision_tol: float | None = None, precision_policy: Any = None,
    list4_upsampling: float | Literal["auto"] | None = None,
    exclude_self: bool = True,
    traversal_mode: Literal[
        "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
    ] = "boxtree",
    max_vram_bytes: int | None = None, n_rhs_hint: int = 1,
    **wrangler_kwargs: Any,
) -> FPNDSumpyExpansionWrangler | FPNDFMMLibExpansionWrangler:
    """Assemble a volume FMM wrangler for the ``sumpy`` or ``fmmlib`` backend."""
    from pytools import single_valued

    try:
        from sumpy.expansion import DefaultExpansionFactory
        from sumpy.kernel import Kernel
    except ImportError as exc:
        raise ImportError(
            "make_volume_fmm_wrangler requires optional 'sumpy'. "
            "Install volumential[inducer] (or volumential[gpu,bie])."
        ) from exc

    from volumential.fmm.native_driver import (
        NativeFMMPlan,
        NativeTraversalAdapter,
        build_native_traversal,
        validate_traversal_mode,
    )
    from volumential.fmm.pde_conforming.config import (
        normalize_pde_conforming_config,
        select_list4_upsampling,
    )

    validate_traversal_mode(traversal_mode, allow_boxtree=True)
    if isinstance(traversal, NativeFMMPlan):
        traversal = traversal.traversal
    if traversal_mode != "boxtree" and (
        not isinstance(traversal, NativeTraversalAdapter)
        or traversal.requested_mode != traversal_mode
    ):
        traversal = build_native_traversal(
            getattr(traversal, "tree", traversal), traversal_mode=traversal_mode,
            queue=queue, n_rhs_hint=n_rhs_hint, max_vram_bytes=max_vram_bytes,
        )
    if isinstance(traversal, NativeTraversalAdapter):
        if backend == "sumpy" and traversal.queue is None:
            traversal = traversal.to_device(queue)
        elif backend == "fmmlib" and traversal.queue is not None:
            traversal = traversal.get(queue)

    if backend not in ("sumpy", "fmmlib"):
        raise ValueError(
            f"Unknown FMM wrangler backend {backend!r}; expected 'sumpy'/'fmmlib'"
        )
    if fmm_order is not None and fmm_level_to_order is not None:
        raise TypeError("may not specify both fmm_order and fmm_level_to_order")
    if quad_order < 1:
        raise ValueError(f"quad_order must be >= 1, got {quad_order}")
    tknls = (
        [target_kernels] if isinstance(target_kernels, Kernel)
        else list(target_kernels)
    )
    if not tknls:
        raise ValueError("target_kernels must not be empty")
    try:
        fmm_kernel = single_valued(knl.get_base_kernel() for knl in tknls)
    except ValueError as exc:
        raise ValueError("target_kernels must share a single base kernel") from exc

    k_kw, s_kw = dict(kernel_extra_kwargs or {}), dict(source_extra_kwargs or {})
    pde_conforming, near_field_choice = _resolve_wrangler_near_field(
        near_field, density, pde_conforming, kernel=fmm_kernel,
        quad_order=int(quad_order), precision=precision,
        precision_tol=precision_tol, precision_policy=precision_policy, queue=queue,
    )
    cl_dev = getattr(queue, "device", None)
    norm_cfg = normalize_pde_conforming_config(pde_conforming)
    eff_be = norm_cfg.effective_backend if norm_cfg is not None else "opencl"
    pde_conforming = _merge_precision_cfg(
        pde_conforming, precision, precision_tol, precision_policy, cl_dev, eff_be
    )
    is_cplx = any(getattr(k, "is_complex_valued", False) for k in tknls) or any(
        isinstance(v, (complex, np.complexfloating)) for v in k_kw.values()
    )
    eff_pp, eff_pt = (
        _cfg_get(pde_conforming, "precision"),
        _cfg_get(pde_conforming, "precision_tol"),
    )
    a_prec = precision if eff_pp is None else eff_pp
    a_tol = precision_tol if eff_pt is None else eff_pt
    a_pol = _cfg_get(pde_conforming, "precision_policy") or precision_policy
    tree_ref = getattr(traversal, "tree", None)
    dim_ref = int(getattr(fmm_kernel, "dim", getattr(tree_ref, "dimensions", 3)))
    prec_rep = (
        _resolve_precision_report(
            a_prec, tol=a_tol, policy=a_pol, quad_order=int(quad_order),
            dim=dim_ref, pde_conforming=pde_conforming is not False,
            backend=eff_be, device=cl_dev, is_complex=is_cplx,
        )
        if a_prec is not None else None
    )
    req_ord = (
        fmm_order if fmm_order is not None else _cfg_get(pde_conforming, "fmm_order")
    )
    level_to_order, res_ord, auto_ord = _resolve_fmm_order(
        req_ord, fmm_level_to_order,
        auto_trigger=(
            precision == "auto" or precision_tol is not None
            or eff_pp == "auto" or eff_pt is not None
        ),
        prec_rep=prec_rep, a_tol=a_tol, quad_order=quad_order, dim_ref=dim_ref,
        tknls=tknls, k_kw=k_kw, tree_ref=tree_ref,
    )
    fp32 = (
        dtype is None and backend == "sumpy" and prec_rep is not None
        and prec_rep.resolved in ("fp32", "fp16")
    )
    res_dt = np.dtype(
        dtype if dtype is not None
        else (np.complex64 if is_cplx else np.float32) if fp32
        else (np.complex128 if is_cplx else np.float64)
    )
    efac = (
        DefaultExpansionFactory() if expansion_factory is None else expansion_factory
    )
    mp_fac = partial(efac.get_multipole_expansion_class(fmm_kernel), fmm_kernel)
    lc_fac = partial(efac.get_local_expansion_class(fmm_kernel), fmm_kernel)
    extra = dict(wrangler_kwargs)
    req_l4 = (
        list4_upsampling if list4_upsampling is not None
        else _cfg_get(pde_conforming, "list4_upsampling")
    )
    if req_l4 == "auto" or (req_l4 is None and auto_ord and a_tol is not None):
        extra["list4_upsampling"] = select_list4_upsampling(
            _tier_tol(prec_rep, a_tol, default_fp64=1e-9), dim=dim_ref
        )
    elif req_l4 is not None:
        if isinstance(req_l4, str):
            raise ValueError(
                f"unknown list4_upsampling={req_l4!r}; expected 'auto'/float/None"
            )
        extra["list4_upsampling"] = req_l4

    common_kw: dict[str, Any] = {
        "queue": queue, "traversal": traversal, "dtype": res_dt,
        "fmm_level_to_order": level_to_order, "near_field_table": near_field_table,
        "quad_order": int(quad_order), "source_extra_kwargs": s_kw,
        "kernel_extra_kwargs": k_kw, "pde_conforming": pde_conforming,
    }
    if backend == "sumpy":
        from volumential.fmm.sumpy import (
            FPNDSumpyExpansionWrangler,
            FPNDSumpyTreeIndependentDataForWrangler,
        )

        ti = FPNDSumpyTreeIndependentDataForWrangler(
            queue.context, mp_fac, lc_fac, tknls, exclude_self=exclude_self,
            use_rscale=extra.pop("use_rscale", None),
            strength_usage=extra.pop("strength_usage", None),
            source_kernels=extra.pop("source_kernels", None), queue=queue,
        )
        self_ex = extra.pop("self_extra_kwargs", None)
        if (
            self_ex is None and exclude_self and tree_ref is not None
            and getattr(tree_ref, "sources_are_targets", False)
        ):
            self_ex = {
                "target_to_source": np.arange(tree_ref.ntargets, dtype=np.int32)
            }
        if (
            isinstance(traversal, NativeTraversalAdapter)
            and "translation_classes_data" not in extra
        ):
            extra["translation_classes_data"] = (
                traversal.build_translation_classes_data(queue=queue)
            )
        wrangler: Any = FPNDSumpyExpansionWrangler(
            tree_indep=ti, self_extra_kwargs=self_ex, **common_kw, **extra
        )
    else:
        from volumential.fmm.fmmlib import (
            FPNDFMMLibExpansionWrangler,
            FPNDFMMLibTreeIndependentDataForWrangler,
        )

        ti_f = FPNDFMMLibTreeIndependentDataForWrangler(
            queue.context, mp_fac, lc_fac, tknls, exclude_self=exclude_self
        )
        wrangler = FPNDFMMLibExpansionWrangler(
            tree_indep=ti_f, tree=traversal.tree, **common_kw, **extra
        )

    if prec_rep is not None:
        wrangler.precision_report = prec_rep
    if res_ord is not None:
        wrangler.selected_fmm_order = res_ord
    wrangler.near_field_choice = near_field_choice
    return wrangler
