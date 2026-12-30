# SPDX-License-Identifier: MIT
"""Factory and near-field selection resolver for volume FMM wranglers."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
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


def _resolve_wrangler_near_field(
    near_field: Any,
    density: Any,
    pde_conforming: Any,
    *,
    kernel: Any,
    quad_order: int,
    precision: str | None,
    precision_tol: float | None,
    precision_policy: Any,
    queue: Any,
) -> tuple[Any, NearFieldChoice]:
    """Translate ``near_field`` to the ``pde_conforming`` argument.

    With ``near_field="auto"`` and a resolved density the argument is returned
    as it is. The choice then describes what it leads to, and does not raise.
    """
    from dataclasses import replace

    from volumential._runtime.precision import (
        auto_precision_tol_for_quad_order,
        device_has_native_fp16,
        device_supports_fp16,
        resolve_precision,
    )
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
    config = normalize_pde_conforming_config(pde_conforming)
    cl_mod = sys.modules.get("pyopencl")
    is_gpu = bool(
        cl_mod is not None
        and (
            getattr(getattr(queue, "device", None), "type", 0)
            & cl_mod.device_type.GPU
        )
    )
    use_c = config is not None and config.effective_backend == "loopty-c"
    # A precision option turns the default into a request for compressed tables.
    has_precision = any(
        opt is not None for opt in (precision, precision_tol, precision_policy)
    )
    if config is not None:
        # The rules of the caller, which merges these options.
        if precision is None:
            precision = config.precision
            if isinstance(pde_conforming, PDEConformingConfig):
                if precision_tol is not None and precision == "fp64":
                    precision = "auto"
            elif has_precision and not (
                isinstance(pde_conforming, Mapping)
                and "precision" in pde_conforming
            ):
                precision = "auto"
        if precision_tol is None:
            precision_tol = config.precision_tol
        if precision_policy is None:
            precision_policy = config.precision_policy
    eff_nf_prec = "fp64" if precision is None else precision
    eff_nf_eps: float | None = (
        None
        if (precision_tol is None and eff_nf_prec in ("fp16", "fp16_mixed"))
        else (
            (1e-5 if quad_order <= 4 else 1e-9)
            if precision_tol is None
            else float(precision_tol)
        )
    )
    if eff_nf_prec == "auto" and config is not None and eff_nf_eps is not None:
        pol_nf = precision_policy
        eff_nf_eps = auto_precision_tol_for_quad_order(
            eff_nf_eps,
            quad_order=quad_order,
            dim=int(kernel.dim),
            pde_conforming=True,
            fp64_max_tol=pol_nf.fp64_max_tol if pol_nf is not None else 1e-6,
            fp32_max_tol=pol_nf.fp32_max_tol if pol_nf is not None else 1e-3,
        )
    cl_dev_nf = getattr(queue, "device", None)
    nf_backend = "loopty-c" if use_c else "opencl"
    nf_has_fp16 = (
        device_has_native_fp16(cl_dev_nf, backend=nf_backend)
        if eff_nf_prec == "auto"
        else device_supports_fp16(cl_dev_nf)
    )
    is_fp16 = (
        resolve_precision(
            eff_nf_prec,
            eps=eff_nf_eps,
            has_fp16=nf_has_fp16,
            policy=precision_policy,
            warn_on_tol_floor=False,
        ).resolved
        == "fp16"
    )

    def choose(method: Any, density_kind: Any) -> NearFieldChoice:
        return select_near_field_method(
            kernel,
            dim=int(kernel.dim),
            quad_order=quad_order,
            target="gpu" if is_gpu and not use_c else "cpu",
            execution="c" if use_c else "opencl",
            dtype="fp16" if is_fp16 else "fp64",
            density=density_kind,
            solver="wrangler",
            near_field=method,
        )

    if requested == "auto" and density == "resolved":
        choice = choose("auto", density)
        if is_default and not has_precision:
            return pde_conforming, choice
        # The caller decided with the other arguments.
        given = "plain"
        if config is not None:
            folds = config.list1_fold is True or wants_orbit_fold(
                config,
                dim=int(kernel.dim),
                quad_order=quad_order,
                dtype=None,
                precision_mode="fp16" if is_fp16 else "fp64",
                pure_modes=True,
            )
            given = "folded_pde" if folds else "pde"
        if given not in choice.supported_methods:
            return pde_conforming, choice
        source = (
            "a precision option" if is_default else "the argument pde_conforming"
        )
        return pde_conforming, replace(
            choice,
            method=given,
            rationale=f"{given!r}: {source} asks for it.",
            alternatives=(),
        )

    choice = choose(requested, density)
    if choice.method == "plain":
        if not is_default and config is not None:
            raise ValueError(
                f"near_field={requested!r} with density={density!r} uses the "
                "plain tables, but pde_conforming asks for the compressed ones"
            )
        return False, choice
    if config is None:
        raise ValueError(
            f"near_field={requested!r} contradicts "
            f"pde_conforming={pde_conforming!r}"
        )
    folded = choice.method == "folded_pde"
    if config.list1_fold != "auto" and config.list1_fold is not folded:
        raise ValueError(
            f"near_field={requested!r} contradicts "
            f"list1_fold={config.list1_fold} in pde_conforming"
        )
    if folded and config.orbit_resident_tables is False:
        raise refuse_near_field_method(
            "folded_pde",
            "it needs orbit-resident tables, and orbit_resident_tables=False "
            "was given",
            [name for name in choice.supported_methods if name != "folded_pde"],
        )
    if isinstance(pde_conforming, PDEConformingConfig):
        config = replace(pde_conforming, list1_fold=folded, allow_fallback=False)
        return config, choice
    # A mapping leaves precision open so the caller merges precision options.
    options = (
        dict(pde_conforming) if isinstance(pde_conforming, Mapping) else {}
    )
    return {**options, "list1_fold": folded, "allow_fallback": False}, choice


def make_volume_fmm_wrangler(
    queue: cl.CommandQueue,
    traversal: Any,
    target_kernels: Any,
    near_field_table: Any,
    quad_order: int,
    *,
    fmm_order: int | Literal["auto"] | None = None,
    fmm_level_to_order: Callable[..., int] | None = None,
    backend: Literal["sumpy", "fmmlib"] = "sumpy",
    dtype: Any = None,
    expansion_factory: Any = None,
    kernel_extra_kwargs: Mapping[str, Any] | None = None,
    source_extra_kwargs: Mapping[str, Any] | None = None,
    pde_conforming: Any = "auto",
    near_field: NearFieldOption = "auto",
    density: DensityKind = "resolved",
    precision: str | None = None,
    precision_tol: float | None = None,
    precision_policy: Any = None,
    list4_upsampling: float | Literal["auto"] | None = None,
    exclude_self: bool = True,
    traversal_mode: Literal[
        "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
    ] = "boxtree",
    max_vram_bytes: int | None = None,
    n_rhs_hint: int = 1,
    **wrangler_kwargs: Any,
) -> FPNDSumpyExpansionWrangler | FPNDFMMLibExpansionWrangler:
    """Assemble a volume FMM wrangler for the ``sumpy`` or ``fmmlib`` backend.

    Encapsulates expansion-factory lookup, level-to-order policy,
    tree-independent data setup, self-exclusion mapping, and wrangler
    construction into a single factory call.

    Parameters
    ----------
    queue:
        OpenCL command queue used by the wrangler.
    traversal:
        :mod:`boxtree` FMM traversal info (with ``traversal.tree``), a
        :class:`~volumential.fmm.native_driver.NativeTraversalAdapter`, a
        :class:`~volumential.fmm.native_driver.NativeFMMPlan`, or a particle
        tree when ``traversal_mode != "boxtree"``.
    target_kernels:
        Single ``sumpy.kernel.Kernel`` or sequence of target kernels sharing
        a common base kernel.
    near_field_table:
        Precomputed :class:`~volumential.tables.table.NearFieldInteractionTable`,
        list of per-level tables, or kernel-keyed dictionary thereof.
    quad_order:
        1D Gauss-Legendre quadrature order per box axis (``>= 1``).
    fmm_order:
        Optional constant multipole/local expansion order, or ``"auto"`` to
        calibrate via
        :func:`~volumential.fmm.pde_conforming.config.select_fmm_order`
        (mutually exclusive with *fmm_level_to_order*). When omitted and
        ``precision="auto"`` or *precision_tol* is supplied, automatically
        calibrates the far-field order from the target tolerance.
    fmm_level_to_order:
        Optional callable ``(kernel, kernel_args, tree, level) -> int``.
    backend:
        ``"sumpy"`` (default) or ``"fmmlib"``.
    dtype:
        Optional output/expansion dtype; inferred from *target_kernels* and
        *kernel_extra_kwargs* when omitted.
    expansion_factory:
        Optional :mod:`sumpy` expansion factory (defaults to
        ``sumpy.expansion.DefaultExpansionFactory()``).
    kernel_extra_kwargs:
        Optional mapping of kernel parameters (e.g. ``{"k": k}`` or
        ``{"mu": mu}``).
    source_extra_kwargs:
        Optional mapping of source-side kernel parameters.
    pde_conforming:
        PDE-conforming leaf acceleration setting (default ``"auto"``).
    near_field:
        Near-field method: ``"auto"`` (default), ``"folded_pde"``, ``"pde"`` or
        ``"plain"``, see :mod:`volumential.fmm.near_field_selection`. ``"auto"``
        leaves the decision to *pde_conforming* and to the checks of the engine.
        A named method is used as asked or raises
        :class:`~volumential.fmm.near_field_selection.NearFieldUnsupportedError`,
        some checks only in the first pass. It can be combined with a
        *pde_conforming* configuration, for example one that sets the backend.
        ``wrangler.near_field_report()`` says what is in use.
    density:
        ``"resolved"`` (default), or ``"any"`` for densities that the boxes do
        not resolve. ``"any"`` rules the PDE-conforming methods out.
    precision:
        Optional precision mode (``"auto"``, ``"fp64"``, ``"fp32"``, ``"fp16"``,
        ``"fp16_mixed"``, or ``"mixed"``). Propagated into *pde_conforming* and
        used to infer *dtype* when ``dtype is None``.
    precision_tol:
        Optional target accuracy tolerance for ``precision="auto"``. When
        specified without *precision*, selects ``precision="auto"``.
    precision_policy:
        Optional :class:`~volumential._runtime.precision.PrecisionPolicy`
        governing auto tolerance thresholds and dynamic-range fallback.
    list4_upsampling:
        Optional List 4 upsampling factor (``>= 1``, where ``1`` disables
        upsampling), or ``"auto"`` to select via
        :func:`~volumential.fmm.pde_conforming.config.select_list4_upsampling`
        from the active accuracy tolerance.
    exclude_self:
        Whether to exclude coincident self interactions in direct P2P
        (default ``True``).
    traversal_mode:
        Traversal strategy: ``"boxtree"`` (default, backwards-compatible),
        ``"auto"``, ``"implicit_morton"``, ``"dual_tree"``, or
        ``"explicit_csr"``. When set to a native mode (or when *traversal* is
        a :class:`~volumential.fmm.native_driver.NativeTraversalAdapter` /
        :class:`~volumential.fmm.native_driver.NativeFMMPlan`), builds a
        zero-``boxtree.traversal`` adapter and native translation classes.
    max_vram_bytes:
        Optional interaction-list VRAM budget in bytes for native mode.
    n_rhs_hint:
        Expected multi-RHS reuse count for ``traversal_mode="auto"``.
    **wrangler_kwargs:
        Additional keyword arguments forwarded to the tree-independent data
        container (``source_kernels``, ``use_rscale``, ``strength_usage``) or
        to the concrete wrangler constructor.

    Returns
    -------
    FPNDSumpyExpansionWrangler | FPNDFMMLibExpansionWrangler
        Configured expansion wrangler ready for :func:`drive_volume_fmm` or
        :func:`~volumential.fmm.native_driver.drive_native_fmm`.
    """
    from dataclasses import replace as _dc_replace

    from pytools import single_valued

    try:
        from sumpy.expansion import DefaultExpansionFactory
        from sumpy.kernel import Kernel
    except ImportError as exc:
        raise ImportError(
            "make_volume_fmm_wrangler requires optional symbolic FMM "
            "dependencies ('sumpy'). Install volumential[inducer] "
            "(or volumential[gpu,bie])."
        ) from exc

    from dataclasses import replace as _prec_replace

    from volumential._runtime.precision import (
        DEFAULT_PRECISION_POLICY,
        auto_precision_tol_for_quad_order,
        device_has_native_fp16,
        device_supports_fp16,
        resolve_precision,
    )
    from volumential.fmm.native_driver import (
        NativeFMMPlan,
        NativeTraversalAdapter,
        build_native_traversal,
        validate_traversal_mode,
    )
    from volumential.fmm.pde_conforming.config import (
        select_fmm_order,
        select_list4_upsampling,
    )

    validate_traversal_mode(traversal_mode, allow_boxtree=True)
    if isinstance(traversal, NativeFMMPlan):
        traversal = traversal.traversal
    if traversal_mode != "boxtree" and (
        not isinstance(traversal, NativeTraversalAdapter)
        or traversal.requested_mode != traversal_mode
    ):
        base_tree = getattr(traversal, "tree", traversal)
        traversal = build_native_traversal(
            base_tree,
            traversal_mode=traversal_mode,
            queue=queue,
            n_rhs_hint=n_rhs_hint,
            max_vram_bytes=max_vram_bytes,
        )
    if isinstance(traversal, NativeTraversalAdapter):
        if backend == "sumpy" and traversal.queue is None:
            traversal = traversal.to_device(queue)
        elif backend == "fmmlib" and traversal.queue is not None:
            traversal = traversal.get(queue)

    if backend not in ("sumpy", "fmmlib"):
        raise ValueError(
            f"Unknown FMM wrangler backend {backend!r}; "
            "expected 'sumpy' or 'fmmlib'"
        )
    if fmm_order is not None and fmm_level_to_order is not None:
        raise TypeError(
            "may not specify both fmm_order and fmm_level_to_order"
        )
    if quad_order < 1:
        raise ValueError(f"quad_order must be >= 1, got {quad_order}")

    tknls = (
        [target_kernels]
        if isinstance(target_kernels, Kernel)
        else list(target_kernels)
    )
    if not tknls:
        raise ValueError("target_kernels must not be empty")

    try:
        fmm_kernel = single_valued(knl.get_base_kernel() for knl in tknls)
    except ValueError as exc:
        raise ValueError(
            "target_kernels must share a single base kernel"
        ) from exc

    kernel_kwargs = (
        dict(kernel_extra_kwargs) if kernel_extra_kwargs is not None else {}
    )
    source_kwargs = (
        dict(source_extra_kwargs) if source_extra_kwargs is not None else {}
    )

    pde_conforming, near_field_choice = _resolve_wrangler_near_field(
        near_field,
        density,
        pde_conforming,
        kernel=fmm_kernel,
        quad_order=int(quad_order),
        precision=precision,
        precision_tol=precision_tol,
        precision_policy=precision_policy,
        queue=queue,
    )

    cl_dev = getattr(queue, "device", None)
    from volumential.fmm.pde_conforming.config import (
        normalize_pde_conforming_config,
    )

    norm_pde_cfg = normalize_pde_conforming_config(pde_conforming)
    eff_pde_backend = (
        norm_pde_cfg.effective_backend if norm_pde_cfg is not None else "opencl"
    )

    # Merge explicit precision / precision_tol / precision_policy arguments into
    # pde_conforming configuration when enabled.
    if (
        precision is not None
        or precision_tol is not None
        or precision_policy is not None
    ):
        eff_req_prec = precision if precision is not None else "auto"
        # Validate eagerly before touching pde_conforming config
        resolve_precision(
            eff_req_prec,
            eps=float(precision_tol) if precision_tol is not None else None,
            has_fp16=(
                device_has_native_fp16(cl_dev, backend=eff_pde_backend)
                if eff_req_prec == "auto"
                else device_supports_fp16(cl_dev)
            ),
            policy=precision_policy,
            warn_on_tol_floor=False,
        )
        if pde_conforming is True or pde_conforming == "auto":
            from volumential.fmm.pde_conforming.config import PDEConformingConfig

            pde_conforming = PDEConformingConfig(
                precision=eff_req_prec,
                precision_tol=precision_tol,
                precision_policy=precision_policy,
            )
        elif isinstance(pde_conforming, Mapping):
            merged = dict(pde_conforming)
            if precision is not None or "precision" not in merged:
                merged["precision"] = eff_req_prec
            if precision_tol is not None:
                merged["precision_tol"] = precision_tol
            if precision_policy is not None:
                merged["precision_policy"] = precision_policy
            pde_conforming = merged
        elif pde_conforming is not None and pde_conforming is not False:
            from volumential.fmm.pde_conforming.config import PDEConformingConfig

            if isinstance(pde_conforming, PDEConformingConfig):
                upd: dict[str, Any] = {}
                if precision is not None or (
                    precision_tol is not None
                    and pde_conforming.precision == "fp64"
                ):
                    upd["precision"] = eff_req_prec
                if precision_tol is not None:
                    upd["precision_tol"] = precision_tol
                if precision_policy is not None:
                    upd["precision_policy"] = precision_policy
                if upd:
                    pde_conforming = _dc_replace(pde_conforming, **upd)

    is_complex_knl = any(
        getattr(knl, "is_complex_valued", False) for knl in tknls
    ) or any(
        isinstance(val, (complex, np.complexfloating))
        for val in kernel_kwargs.values()
    )

    eff_pde_prec = (
        pde_conforming.get("precision")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "precision", None)
    )
    eff_pde_tol = (
        pde_conforming.get("precision_tol")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "precision_tol", None)
    )
    eff_pde_pol = (
        pde_conforming.get("precision_policy")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "precision_policy", None)
    )
    eff_pde_fmm_order = (
        pde_conforming.get("fmm_order")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "fmm_order", None)
    )
    eff_pde_list4 = (
        pde_conforming.get("list4_upsampling")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "list4_upsampling", None)
    )
    active_prec = eff_pde_prec if eff_pde_prec is not None else precision
    active_tol = eff_pde_tol if eff_pde_tol is not None else precision_tol
    active_pol = eff_pde_pol if eff_pde_pol is not None else precision_policy

    # Resolve far-field expansion order (explicit, callable, or adaptive).
    tree_ref = getattr(traversal, "tree", None)
    dim_ref = int(
        getattr(fmm_kernel, "dim", getattr(tree_ref, "dimensions", 3))
    )

    wrangler_prec_report = None
    if active_prec is not None:
        req_eps = (
            float(active_tol)
            if active_tol is not None
            else (1e-5 if int(quad_order) <= 4 else 1e-9)
        )
        eff_pol = (
            DEFAULT_PRECISION_POLICY if active_pol is None else active_pol
        )
        uses_pde_near = pde_conforming is not False
        eff_eps: float | None = (
            auto_precision_tol_for_quad_order(
                req_eps,
                quad_order=int(quad_order),
                dim=dim_ref,
                pde_conforming=uses_pde_near,
                fp64_max_tol=eff_pol.fp64_max_tol,
                fp32_max_tol=eff_pol.fp32_max_tol,
            )
            if active_prec == "auto"
            else (
                None
                if (
                    active_tol is None
                    and active_prec in ("fp16", "fp16_mixed")
                )
                else req_eps
            )
        )
        has_fp16_w = (
            device_has_native_fp16(cl_dev, backend=eff_pde_backend)
            if active_prec == "auto"
            else device_supports_fp16(cl_dev)
        )
        wrangler_prec_report = resolve_precision(
            active_prec,
            eps=eff_eps,
            has_fp16=has_fp16_w,
            is_complex=is_complex_knl,
            policy=active_pol,
        )
        if eff_eps is not None and eff_eps < req_eps:
            if wrangler_prec_report.resolved == "fp64":
                wrangler_prec_report = _prec_replace(
                    wrangler_prec_report,
                    eps=req_eps,
                    fallback_reason="high_order_fp32_conditioning",
                )
            elif wrangler_prec_report.resolved == "fp32":
                wrangler_prec_report = _prec_replace(
                    wrangler_prec_report,
                    eps=req_eps,
                    fallback_reason="high_order_fp16_conditioning",
                )
    root_ext_ref = getattr(tree_ref, "root_extent", None)
    req_fmm_order = fmm_order if fmm_order is not None else eff_pde_fmm_order
    auto_fmm_order_active = False
    resolved_const_order: int | None = None

    if fmm_level_to_order is not None:
        level_to_order = fmm_level_to_order
    else:
        if req_fmm_order == "auto" or (
            req_fmm_order is None
            and (
                precision == "auto"
                or precision_tol is not None
                or eff_pde_prec == "auto"
                or eff_pde_tol is not None
            )
        ):
            auto_fmm_order_active = True
            if active_tol is not None:
                order_tol = float(active_tol)
            elif wrangler_prec_report is not None:
                tier_tol_map = {
                    "fp16": 1e-2,
                    "fp32": 1e-5,
                    "mixed": 1e-5,
                    "fp64": 1e-5 if int(quad_order) <= 4 else 1e-9,
                }
                order_tol = tier_tol_map.get(
                    wrangler_prec_report.resolved,
                    1e-5 if int(quad_order) <= 4 else 1e-9,
                )
            else:
                order_tol = 1e-5 if int(quad_order) <= 4 else 1e-9
            box_ext_l2 = (
                0.25 * float(root_ext_ref) if root_ext_ref is not None else None
            )
            const_order = select_fmm_order(
                order_tol,
                dim_ref,
                tknls,
                kernel_extra_kwargs=kernel_kwargs,
                box_extent=box_ext_l2,
            )
        elif req_fmm_order is not None:
            if isinstance(req_fmm_order, str):
                raise ValueError(
                    f"unknown fmm_order={req_fmm_order!r}; expected 'auto', "
                    "a positive int, or None"
                )
            if isinstance(req_fmm_order, bool) or not isinstance(
                req_fmm_order, (int, np.integer)
            ):
                raise TypeError(
                    "fmm_order must be an int, 'auto', or None, got "
                    f"{type(req_fmm_order).__name__}"
                )
            const_order = int(req_fmm_order)
            if const_order < 1:
                raise ValueError(f"fmm_order must be >= 1, got {const_order}")
        else:
            const_order = min(16, max(10, 2 * int(quad_order) + 4))

        resolved_const_order = const_order

        def level_to_order(
            kernel: Any,
            kernel_args: Any,
            tree: Any,
            level: int,
            _order: int = const_order,
        ) -> int:
            return _order

    if dtype is None:
        use_fp32_wrangler = (
            backend == "sumpy"
            and wrangler_prec_report is not None
            and wrangler_prec_report.resolved in ("fp32", "fp16")
        )
        if use_fp32_wrangler:
            resolved_dtype = np.dtype(
                np.complex64 if is_complex_knl else np.float32
            )
        else:
            resolved_dtype = np.dtype(
                np.complex128 if is_complex_knl else np.float64
            )
    else:
        resolved_dtype = np.dtype(dtype)

    expn_factory = (
        DefaultExpansionFactory()
        if expansion_factory is None
        else expansion_factory
    )
    mpole_cls = expn_factory.get_multipole_expansion_class(fmm_kernel)
    local_cls = expn_factory.get_local_expansion_class(fmm_kernel)
    mpole_factory = partial(mpole_cls, fmm_kernel)
    local_factory = partial(local_cls, fmm_kernel)

    extra = dict(wrangler_kwargs)
    req_list4 = (
        list4_upsampling if list4_upsampling is not None else eff_pde_list4
    )
    if req_list4 == "auto" or (
        req_list4 is None
        and auto_fmm_order_active
        and active_tol is not None
    ):
        l4_tol = (
            float(active_tol)
            if active_tol is not None
            else (
                1e-2
                if (
                    wrangler_prec_report is not None
                    and wrangler_prec_report.resolved == "fp16"
                )
                else (
                    1e-5
                    if (
                        wrangler_prec_report is not None
                        and wrangler_prec_report.resolved in ("fp32", "mixed")
                    )
                    else 1e-9
                )
            )
        )
        extra["list4_upsampling"] = select_list4_upsampling(l4_tol, dim=dim_ref)
    elif req_list4 is not None:
        if isinstance(req_list4, str):
            raise ValueError(
                f"unknown list4_upsampling={req_list4!r}; expected 'auto', "
                "a float >= 1, or None"
            )
        extra["list4_upsampling"] = req_list4

    if backend == "sumpy":
        from volumential.fmm.sumpy import (
            FPNDSumpyExpansionWrangler,
            FPNDSumpyTreeIndependentDataForWrangler,
        )

        source_kernels = extra.pop("source_kernels", None)
        use_rscale = extra.pop("use_rscale", None)
        strength_usage = extra.pop("strength_usage", None)
        tree_indep = FPNDSumpyTreeIndependentDataForWrangler(
            queue.context,
            mpole_factory,
            local_factory,
            tknls,
            exclude_self=exclude_self,
            use_rscale=use_rscale,
            strength_usage=strength_usage,
            source_kernels=source_kernels,
            queue=queue,
        )
        self_extra = extra.pop("self_extra_kwargs", None)
        tree = getattr(traversal, "tree", None)
        if (
            self_extra is None
            and exclude_self
            and tree is not None
            and getattr(tree, "sources_are_targets", False)
        ):
            self_extra = {
                "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
            }
        if (
            isinstance(traversal, NativeTraversalAdapter)
            and "translation_classes_data" not in extra
        ):
            extra["translation_classes_data"] = (
                traversal.build_translation_classes_data(queue=queue)
            )
        wrangler_sumpy = FPNDSumpyExpansionWrangler(
            tree_indep=tree_indep,
            queue=queue,
            traversal=traversal,
            dtype=resolved_dtype,
            fmm_level_to_order=level_to_order,
            near_field_table=near_field_table,
            quad_order=int(quad_order),
            source_extra_kwargs=source_kwargs,
            kernel_extra_kwargs=kernel_kwargs,
            self_extra_kwargs=self_extra,
            pde_conforming=pde_conforming,
            **extra,
        )
        if wrangler_prec_report is not None:
            wrangler_sumpy.precision_report = wrangler_prec_report
        if resolved_const_order is not None:
            wrangler_sumpy.selected_fmm_order = resolved_const_order
        wrangler_sumpy.near_field_choice = near_field_choice
        return wrangler_sumpy

    from volumential.fmm.fmmlib import (
        FPNDFMMLibExpansionWrangler,
        FPNDFMMLibTreeIndependentDataForWrangler,
    )

    tree_indep_fmmlib = FPNDFMMLibTreeIndependentDataForWrangler(
        queue.context,
        mpole_factory,
        local_factory,
        tknls,
        exclude_self=exclude_self,
    )
    wrangler_fmmlib = FPNDFMMLibExpansionWrangler(
        tree_indep=tree_indep_fmmlib,
        queue=queue,
        tree=traversal.tree,
        traversal=traversal,
        near_field_table=near_field_table,
        dtype=resolved_dtype,
        fmm_level_to_order=level_to_order,
        quad_order=int(quad_order),
        source_extra_kwargs=source_kwargs,
        kernel_extra_kwargs=kernel_kwargs,
        pde_conforming=pde_conforming,
        **extra,
    )
    if wrangler_prec_report is not None:
        wrangler_fmmlib.precision_report = wrangler_prec_report
    if resolved_const_order is not None:
        wrangler_fmmlib.selected_fmm_order = resolved_const_order
    wrangler_fmmlib.near_field_choice = near_field_choice
    return wrangler_fmmlib
