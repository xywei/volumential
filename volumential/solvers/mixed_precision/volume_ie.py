# SPDX-License-Identifier: MIT
"""High-level mixed-precision driver for second-kind volume integral equations."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np

from volumential.solvers.mixed_precision._fgmres import (
    MixedPrecisionSolveResult,
    _is_cl_array,
)
from volumential.solvers.mixed_precision.refinement import (
    _normalize_tier_name,
    _tier_work_dtype,
    mixed_precision_fgmres,
    mixed_precision_iterative_refinement,
)


# ---------------------------------------------------------------------------
# 4. High-Level Volumential Volume Integral Equation Convenience Wrapper
# ---------------------------------------------------------------------------


def _resolve_dmk_kernel(
    kernel: Any,
    dim: int,
    *,
    lam: float | None = None,
    k: float | None = None,
) -> Any:
    """Resolve a kernel name or DMKKernel object into a concrete DMKKernel."""
    from volumential.dmk.kernels import (
        DMKKernel,
        HelmholtzDMKKernel,
        LaplaceDMKKernel,
        YukawaDMKKernel,
    )

    if isinstance(kernel, DMKKernel):
        return kernel
    if isinstance(kernel, str):
        name = kernel.strip().lower()
        if name == "laplace":
            return LaplaceDMKKernel(dim)
        if name == "yukawa":
            if lam is None:
                raise ValueError("Yukawa kernel requires lam=...")
            return YukawaDMKKernel(dim, lam=float(lam))
        if name == "helmholtz":
            if k is None:
                raise ValueError("Helmholtz kernel requires k=...")
            return HelmholtzDMKKernel(dim, k=float(k))
    raise TypeError(
        f"Unsupported DMK kernel specification {kernel!r}; pass a DMKKernel "
        "instance or one of 'laplace', 'yukawa', 'helmholtz'"
    )


def _resolve_sumpy_kernel(
    kernel: Any,
    dim: int,
    *,
    lam: float | None = None,
    k: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Resolve a kernel name or sumpy kernel into ``(sumpy_knl, extra_kwargs)``."""
    import sumpy.kernel as sknl

    base_cls = getattr(sknl, "ScalarKernel", sknl.Kernel)
    if isinstance(kernel, base_cls):
        extra: dict[str, Any] = {}
        if lam is not None:
            extra["lam"] = float(lam)
        if k is not None:
            extra["k"] = float(k)
        return kernel, extra
    if isinstance(kernel, str):
        name = kernel.strip().lower()
        if name == "laplace":
            return sknl.LaplaceKernel(dim), {}
        if name == "yukawa":
            if lam is None:
                raise ValueError("Yukawa kernel requires lam=...")
            return sknl.YukawaKernel(dim), {"lam": float(lam)}
        if name == "helmholtz":
            if k is None:
                raise ValueError("Helmholtz kernel requires k=...")
            return sknl.HelmholtzKernel(dim), {"k": float(k)}
    from volumential.dmk.kernels import (
        HelmholtzDMKKernel,
        LaplaceDMKKernel,
        YukawaDMKKernel,
    )

    if isinstance(kernel, LaplaceDMKKernel):
        return sknl.LaplaceKernel(kernel.dim), {}
    if isinstance(kernel, YukawaDMKKernel):
        return sknl.YukawaKernel(kernel.dim), {"lam": float(kernel.lam)}
    if isinstance(kernel, HelmholtzDMKKernel):
        return sknl.HelmholtzKernel(kernel.dim), {"k": float(kernel.k)}
    raise TypeError(f"Unsupported sumpy kernel specification {kernel!r}")


def _make_second_kind_op(
    k_apply: Callable[[Any], Any],
    contrast: Any,
    *,
    contrast_side: Literal["left", "right"],
    is_device: bool,
    queue: Any | None,
    work_dtype: np.dtype[Any],
) -> Callable[[Any], Any]:
    """Wrap volume potential ``K`` into ``I + diag(c) K`` or ``I + K diag(c)``."""
    scalar_contrast = np.isscalar(contrast)
    if scalar_contrast:
        c_val = (
            work_dtype.type(complex(np.asarray(contrast).item()))
            if work_dtype.kind == "c"
            else work_dtype.type(float(np.real(contrast)))
        )

        def _op_scalar(v: Any) -> Any:
            kv = k_apply(v)
            if is_device:
                return v.mul_add(work_dtype.type(1.0), kv, c_val, queue=queue)
            return v + c_val * kv

        return _op_scalar

    if is_device:
        import pyopencl.array as cla

        assert queue is not None
        if _is_cl_array(contrast):
            c_arr = contrast.with_queue(queue).astype(work_dtype, queue=queue)
        else:
            c_arr = cla.to_device(
                queue, np.ascontiguousarray(np.asarray(contrast, dtype=work_dtype))
            )

        if contrast_side == "left":

            def _op_dev_left(v: Any) -> Any:
                kv = k_apply(v)
                return v + c_arr * kv

            return _op_dev_left

        def _op_dev_right(v: Any) -> Any:
            cv = c_arr * v
            return v + k_apply(cv)

        return _op_dev_right

    c_np = np.asarray(contrast, dtype=work_dtype)
    if contrast_side == "left":

        def _op_host_left(v: Any) -> Any:
            return v + c_np * k_apply(v)

        return _op_host_left

    def _op_host_right(v: Any) -> Any:
        return v + k_apply(c_np * v)

    return _op_host_right


def _default_inner_eps(tier: str, outer_eps: float) -> float:
    """Choose a matching solver tolerance for an inner precision tier."""
    if tier == "fp16_mixed":
        return max(outer_eps, 1e-2)
    if tier == "fp32":
        return max(outer_eps, 1e-5)
    return outer_eps


def solve_volume_ie_mixed_precision(
    queue: Any,
    tree: Any,
    kernel: Any,
    rhs: Any,
    contrast: Any = 1.0,
    *,
    trav: Any | None = None,
    backend: Literal[
        "vol_box_dmk",
        "vol_dmk",
        "dmk",
        "pde_conforming",
        "taylor_m2l",
        "loopty-c",
    ] = "vol_box_dmk",
    cpu_backend: Literal["opencl", "loopty-c"] = "opencl",
    use_native_c: bool = False,
    m2l_mode: str = "auto",
    method: Literal["fgmres", "iterative_refinement"] = "fgmres",
    inner_precision: Literal["fp32", "fp16_mixed", "cascade"] = "fp32",
    rtol: float = 1e-10,
    atol: float = 0.0,
    outer_eps: float | None = None,
    inner_eps: float | None = None,
    q_order: int | None = None,
    q_weights: Any | None = None,
    in_tree_order: bool = False,
    contrast_side: Literal["left", "right"] = "left",
    lam: float | None = None,
    k: float | None = None,
    near_field_table: Any | None = None,
    fmm_order: int = 8,
    pde_conforming_config: Any | None = None,
    use_native_fmm: bool = True,
    device_resident: bool | Literal["auto"] = "auto",
    max_outer_iter: int = 30,
    outer_restart: int | None = None,
    inner_rtol: float | None = None,
    inner_rtol_max: float | None = None,
    inner_tol_schedule: Literal[
        "adaptive", "eisenstat_walker", "fixed"
    ] = "adaptive",
    inner_maxiter: int = 80,
    inner_restart: int | None = None,
    x0: Any | None = None,
    verify_true_residual: bool = False,
    transform: str = "auto",
    outer_solver: Any | None = None,
    inner_solvers: Mapping[str, Any] | None = None,
) -> MixedPrecisionSolveResult:
    """Solve a 2D/3D second-kind volume IE with mixed-precision FGMRES or IR.

    Solves

    .. math::

        (I + \\operatorname{diag}(c)\\,K)\\sigma = f
        \\quad\\text{(``contrast_side="left"``)}
        \\qquad\\text{or}\\qquad
        (I + K\\operatorname{diag}(c))u = f
        \\quad\\text{(``contrast_side="right"``)}

    to full ``FP64`` accuracy (``rtol=1e-10``--``1e-12``) by automatically
    building paired ``FP64`` outer and ``FP32`` / ``FP16-mixed`` (or 2-tier
    ``"cascade"``) inner operators on the **exact same tree and geometry**.

    Supported backends:

    - ``"vol_box_dmk"`` (default): table-free Box-DMK
      (:func:`~volumential.dmk.box_dmk.make_box_dmk_solver`) for 2D/3D Laplace
      and Yukawa kernels.
    - ``"vol_dmk"``: table-backed DMK
      (:func:`~volumential.dmk.volume_list1.make_volume_dmk_solver`) for
      Laplace, Yukawa, and complex Helmholtz kernels with a precomputed
      ``near_field_table``.
    - ``"dmk"``: general :class:`~volumential.dmk.solver.DMKBoxTreeSolver`
      (including point-quadrature Helmholtz/Laplace/Yukawa DMK without a
      near-field table).
    - ``"pde_conforming"``: PDE-conforming volume FMM
      (:func:`~volumential.fmm.driver.make_volume_fmm_wrangler` +
      :func:`~volumential.fmm.native_driver.drive_native_fmm` or
      :func:`~volumential.fmm.driver.drive_volume_fmm`) with orbit-resident
      tables.
    - ``"taylor_m2l"`` / ``"loopty-c"``: Wave-11 Cartesian Taylor 6-cone FMM
      (:func:`~volumential.fmm.taylor_m2l.engine.make_taylor_m2l_solver`) supporting
      both ``cpu_backend="opencl"`` and native AVX-512 OpenMP CPU execution
      via ``cpu_backend="loopty-c"`` (or shorthand ``backend="loopty-c"``,
      zero OpenCL launches on warm FGMRES solves).

    Parameters
    ----------
    queue:
        OpenCL :class:`pyopencl.CommandQueue`.
    tree:
        :class:`boxtree.Tree` geometry (or pre-built
        :class:`~volumential.fmm.native_driver.NativeFMMPlan`) shared between
        outer and inner solvers.
    kernel:
        A DMK kernel (:class:`~volumential.dmk.kernels.DMKKernel`), a
        :mod:`sumpy` kernel, or a kernel name (``"laplace"``, ``"yukawa"``,
        ``"helmholtz"``).
    rhs:
        Right-hand side vector (:class:`numpy.ndarray` or
        :class:`pyopencl.array.Array`).
    contrast:
        Scalar :math:`\\alpha` or pointwise contrast array :math:`c(x)`.
    trav:
        Optional precomputed :class:`boxtree.traversal.FMMTraversalInfo`.
    backend:
        Operator backend (``"vol_box_dmk"``, ``"vol_dmk"``, ``"dmk"``,
        ``"pde_conforming"``, ``"taylor_m2l"``, or ``"loopty-c"``).
    cpu_backend:
        Low-level CPU execution backend (``"opencl"`` or ``"loopty-c"``) used
        by ``backend="taylor_m2l"`` (automatically ``"loopty-c"`` when
        ``backend="loopty-c"`` or ``use_native_c=True``).
    use_native_c:
        Convenience boolean selecting ``cpu_backend="loopty-c"``.
    m2l_mode:
        M2L compression mode for ``backend="taylor_m2l"`` / ``"loopty-c"``
        (``"auto"``, ``"monomial_exp"``, or ``"svd"``).
    method:
        Outer solver algorithm: ``"fgmres"`` (default) or
        ``"iterative_refinement"``.
    inner_precision:
        Inner precision tier: ``"fp32"`` (default), ``"fp16_mixed"``, or
        ``"cascade"`` (builds both ``fp16_mixed`` and ``fp32`` inner operators).
    rtol:
        Target outer ``FP64`` relative residual tolerance.
    atol:
        Target outer ``FP64`` absolute residual tolerance.
    outer_eps:
        Accuracy parameter ``eps`` for the outer ``FP64`` solver (defaults to
        ``min(1e-10, 0.1 * rtol)`` clamped to ``>= 1e-13``).
    inner_eps:
        Optional accuracy parameter ``eps`` override for the inner solver(s).
    q_order:
        Quadrature order per box axis (required for ``pde_conforming`` and
        recommended for ``vol_box_dmk`` / ``vol_dmk``).
    q_weights:
        Quadrature weights array (required for ``pde_conforming``; optional
        for ``vol_box_dmk``).
    in_tree_order:
        Whether ``rhs``, ``contrast``, and ``q_weights`` are already in tree
        source order (DMK backends).
    contrast_side:
        ``"left"`` for :math:`(I + \\operatorname{diag}(c) K)\\sigma = f` or
        ``"right"`` for :math:`(I + K \\operatorname{diag}(c))u = f`.
    lam:
        Yukawa screening parameter when ``kernel="yukawa"``.
    k:
        Helmholtz wavenumber when ``kernel="helmholtz"``.
    near_field_table:
        Precomputed :class:`~volumential.tables.table.NearFieldInteractionTable`
        (required for ``backend="vol_dmk"``, ``backend="pde_conforming"``,
        ``backend="taylor_m2l"``, and ``backend="loopty-c"``).
    fmm_order:
        Multipole/local expansion order for ``backend="pde_conforming"``.
    pde_conforming_config:
        Optional :class:`~volumential.fmm.pde_conforming.config.PDEConformingConfig`
        for ``backend="pde_conforming"``.
    use_native_fmm:
        If ``True`` (default), uses
        :func:`~volumential.fmm.native_driver.drive_native_fmm` with
        ``traversal_mode="auto"`` for ``backend="pde_conforming"``; else uses
        :func:`~volumential.fmm.driver.drive_volume_fmm`.
    device_resident:
        ``True`` keeps Krylov vectors resident on the OpenCL device
        (:class:`pyopencl.array.Array`); ``False`` uses NumPy host vectors;
        ``"auto"`` matches ``rhs`` residency.
    max_outer_iter:
        Maximum outer FGMRES or iterative-refinement iterations.
    outer_restart:
        Optional outer FGMRES restart depth (``None`` = restart-free).
    inner_rtol:
        Optional lower bound / fixed inner GMRES tolerance.
    inner_rtol_max:
        Optional upper bound for adaptive inner GMRES tolerance.
    inner_tol_schedule:
        Inner tolerance schedule (``"adaptive"``, ``"eisenstat_walker"``, or
        ``"fixed"``).
    inner_maxiter:
        Maximum inner GMRES iterations per outer step.
    inner_restart:
        Optional inner GMRES restart depth.
    x0:
        Optional initial guess.
    verify_true_residual:
        If ``True``, computes explicit post-solve :math:`\\|b - A_{64} x\\|/\\|b\\|`.
    transform:
        Loopty transform selector (``"auto"``, ``"cpu"``, or ``"gpu"``).
    outer_solver:
        Optional pre-built outer ``FP64`` solver/wrangler to reuse (skips
        setup cost on repeated solves).
    inner_solvers:
        Optional mapping ``{tier_name: solver_or_wrangler}`` of pre-built
        inner operators to reuse.

    Returns
    -------
    MixedPrecisionSolveResult
        Solution vector, convergence history, timing breakdown, and combined
        device VRAM telemetry.
    """
    if contrast_side not in ("left", "right"):
        raise ValueError(
            f"contrast_side must be 'left' or 'right', got {contrast_side!r}"
        )
    if method not in ("fgmres", "iterative_refinement"):
        raise ValueError(
            f"method must be 'fgmres' or 'iterative_refinement', got {method!r}"
        )

    from volumential._runtime.native_c_backend import normalize_cpu_backend

    if backend == "loopty-c":
        eff_cpu_backend = normalize_cpu_backend("loopty-c", use_native_c=False)
    elif use_native_c and cpu_backend == "opencl":
        eff_cpu_backend = normalize_cpu_backend(None, use_native_c=True)
    else:
        eff_cpu_backend = normalize_cpu_backend(
            cpu_backend, use_native_c=use_native_c
        )
    tree_obj = (
        tree.traversal.tree
        if hasattr(tree, "traversal") and hasattr(tree.traversal, "tree")
        else tree
    )
    dim = int(tree_obj.dimensions)
    if device_resident == "auto":
        use_dev = (
            False
            if (
                eff_cpu_backend == "loopty-c"
                and backend in ("taylor_m2l", "loopty-c")
            )
            else _is_cl_array(rhs)
        )
    else:
        use_dev = bool(device_resident)
    eff_outer_eps = (
        float(outer_eps)
        if outer_eps is not None
        else max(1e-13, min(1e-10, 0.1 * float(rtol)))
    )

    tier_list = (
        ["fp16_mixed", "fp32"]
        if inner_precision == "cascade"
        else [_normalize_tier_name(inner_precision)]
    )

    t_setup0 = time.perf_counter()
    vram_bytes: dict[str, int] = {}

    if backend in ("vol_box_dmk", "vol_dmk", "dmk"):
        from volumential.dmk.box_dmk import make_box_dmk_solver
        from volumential.dmk.solver import DMKBoxTreeSolver
        from volumential.dmk.splitting import select_dmk_parameters
        from volumential.dmk.volume_list1 import make_volume_dmk_solver

        dmk_knl = _resolve_dmk_kernel(kernel, dim, lam=lam, k=k)
        is_complex = bool(dmk_knl.is_complex) or (np.dtype(rhs.dtype).kind == "c")
        outer_dt = np.dtype(np.complex128 if is_complex else np.float64)

        def _build_dmk(tier: str, eps_val: float) -> Any:
            if backend == "vol_box_dmk":
                return make_box_dmk_solver(
                    queue,
                    tree,
                    dmk_knl,
                    trav=trav,
                    eps=eps_val,
                    q_order=q_order,
                    transform=transform,
                    precision=tier,
                    return_work_dtype=(tier != "fp64"),
                )
            if backend == "vol_dmk":
                if near_field_table is None:
                    raise ValueError(
                        "backend='vol_dmk' requires near_field_table=..."
                    )
                return make_volume_dmk_solver(
                    queue,
                    tree,
                    trav,
                    dmk_knl,
                    near_field_table,
                    eps=eps_val,
                    quad_order=q_order,
                    transform=transform,
                    precision=tier,
                    return_work_dtype=(tier != "fp64"),
                )
            box_levels = np.asarray(tree.box_levels.get(queue), dtype=np.int32)
            n_levels = int(np.max(box_levels)) + 1 if box_levels.size else 1
            plan = select_dmk_parameters(
                dim,
                dmk_knl,
                eps=eps_val,
                root_extent=float(tree.root_extent),
                nlevels=n_levels,
            )
            return DMKBoxTreeSolver(
                queue,
                tree,
                dmk_knl,
                plan,
                trav=trav,
                q_order=q_order,
                transform=transform,
                precision=tier,
                return_work_dtype=(tier != "fp64"),
            )

        s_fp64 = (
            outer_solver
            if outer_solver is not None
            else _build_dmk("fp64", eff_outer_eps)
        )
        vram_bytes["fp64_bytes"] = int(getattr(s_fp64, "proxy_memory_bytes", 0))

        s_low_map: dict[str, Any] = {}
        inner_vram_total = 0
        for tier in tier_list:
            if inner_solvers is not None and tier in inner_solvers:
                s_lo = inner_solvers[tier]
            else:
                e_lo = (
                    float(inner_eps)
                    if inner_eps is not None
                    else _default_inner_eps(tier, eff_outer_eps)
                )
                s_lo = _build_dmk(tier, e_lo)
            s_low_map[tier] = s_lo
            b_lo = int(getattr(s_lo, "proxy_memory_bytes", 0))
            vram_bytes[f"{tier}_bytes"] = b_lo
            inner_vram_total += b_lo

        vram_bytes["inner_bytes"] = inner_vram_total
        vram_bytes["total_bytes"] = vram_bytes["fp64_bytes"] + inner_vram_total

        def _wrap_dmk_k(sol: Any, work_dt: np.dtype[Any]) -> Callable[[Any], Any]:
            ret_work = work_dt != outer_dt
            qw = q_weights
            if qw is not None and use_dev and not _is_cl_array(qw):
                import pyopencl.array as cla

                real_dt = (
                    np.float32
                    if work_dt in (np.float32, np.complex64)
                    else np.float64
                )
                qw = cla.to_device(
                    queue, np.ascontiguousarray(np.asarray(qw, dtype=real_dt))
                )

            def _apply(v: Any) -> Any:
                return sol.evaluate(
                    v,
                    q_weights=qw,
                    in_tree_order=in_tree_order,
                    transform=transform,
                    return_device=use_dev,
                    return_work_dtype=ret_work,
                )

            return _apply

        a_fp64_op = _make_second_kind_op(
            _wrap_dmk_k(s_fp64, outer_dt),
            contrast,
            contrast_side=contrast_side,
            is_device=use_dev,
            queue=queue,
            work_dtype=outer_dt,
        )
        a_low_ops: dict[str, Callable[[Any], Any]] = {}
        for tier, s_lo in s_low_map.items():
            w_dt = _tier_work_dtype(tier, is_complex)
            a_low_ops[tier] = _make_second_kind_op(
                _wrap_dmk_k(s_lo, w_dt),
                contrast,
                contrast_side=contrast_side,
                is_device=use_dev,
                queue=queue,
                work_dtype=w_dt,
            )

    elif backend == "pde_conforming":
        import pyopencl.array as cla

        from volumential.fmm import (
            PDEConformingConfig,
            drive_native_fmm,
            drive_volume_fmm,
            make_volume_fmm_wrangler,
        )

        if near_field_table is None:
            raise ValueError(
                "backend='pde_conforming' requires near_field_table=..."
            )
        if q_order is None:
            raise ValueError("backend='pde_conforming' requires q_order=...")
        if q_weights is None:
            raise ValueError("backend='pde_conforming' requires q_weights=...")

        sknl_obj, extra_kw = _resolve_sumpy_kernel(kernel, dim, lam=lam, k=k)
        base_cfg = (
            pde_conforming_config
            if pde_conforming_config is not None
            else PDEConformingConfig(
                orbit_resident_tables=True, transform=transform
            )
        )
        is_complex = (
            bool(getattr(sknl_obj, "is_complex_valued", False))
            or (np.dtype(rhs.dtype).kind == "c")
            or ("k" in extra_kw)
        )
        outer_dt = np.dtype(np.complex128 if is_complex else np.float64)

        def _build_wrangler(tier: str, tol_val: float | None) -> Any:
            tree_or_trav = tree if use_native_fmm else trav
            if tree_or_trav is None:
                raise ValueError("trav=... is required when use_native_fmm=False")
            return make_volume_fmm_wrangler(
                queue,
                tree_or_trav,
                sknl_obj,
                near_field_table,
                quad_order=int(q_order),
                fmm_order=int(fmm_order),
                pde_conforming=base_cfg,
                precision=tier,
                precision_tol=tol_val,
                traversal_mode="auto" if use_native_fmm else "boxtree",
                kernel_extra_kwargs=extra_kw or None,
            )

        w_fp64 = (
            outer_solver
            if outer_solver is not None
            else _build_wrangler("fp64", None)
        )
        eng64 = getattr(w_fp64, "_pde_conforming_engine", None)
        if eng64 is not None:
            eng64.ensure_ready()
        vram_bytes["fp64_bytes"] = int(getattr(eng64, "table_bytes", 0))

        w_low_map: dict[str, Any] = {}
        inner_vram_total = 0
        for tier in tier_list:
            if inner_solvers is not None and tier in inner_solvers:
                w_lo = inner_solvers[tier]
            else:
                e_lo = (
                    float(inner_eps)
                    if inner_eps is not None
                    else _default_inner_eps(tier, eff_outer_eps)
                )
                w_lo = _build_wrangler(tier, e_lo)
            eng_lo = getattr(w_lo, "_pde_conforming_engine", None)
            if eng_lo is not None:
                eng_lo.ensure_ready()
            b_lo = int(getattr(eng_lo, "table_bytes", 0))
            w_low_map[tier] = w_lo
            vram_bytes[f"{tier}_bytes"] = b_lo
            inner_vram_total += b_lo

        vram_bytes["inner_bytes"] = inner_vram_total
        vram_bytes["total_bytes"] = vram_bytes["fp64_bytes"] + inner_vram_total

        qw_host = (
            q_weights.get(queue=queue)
            if _is_cl_array(q_weights)
            else np.asarray(q_weights)
        )

        def _wrap_fmm_k(
            wrangler: Any, work_dt: np.dtype[Any]
        ) -> Callable[[Any], Any]:
            w_dt = np.dtype(wrangler.dtype)
            qw_dev = cla.to_device(
                queue, np.ascontiguousarray(qw_host, dtype=w_dt)
            )
            trav_obj = wrangler.traversal if use_native_fmm else trav

            def _apply(v: Any) -> Any:
                if _is_cl_array(v):
                    sf = v.with_queue(queue).astype(w_dt, queue=queue)
                else:
                    sf = cla.to_device(
                        queue, np.ascontiguousarray(np.asarray(v, dtype=w_dt))
                    )
                sw = sf * qw_dev
                if use_native_fmm:
                    pot = drive_native_fmm(trav_obj, wrangler, sw, sf)[0]
                else:
                    pot = drive_volume_fmm(trav_obj, wrangler, sw, sf)[0]
                if use_dev:
                    return (
                        pot.with_queue(queue).astype(work_dt, queue=queue)
                        if np.dtype(pot.dtype) != work_dt
                        else pot
                    )
                return np.asarray(pot.get(queue=queue), dtype=work_dt)

            return _apply

        a_fp64_op = _make_second_kind_op(
            _wrap_fmm_k(w_fp64, outer_dt),
            contrast,
            contrast_side=contrast_side,
            is_device=use_dev,
            queue=queue,
            work_dtype=outer_dt,
        )
        a_low_ops = {}
        for tier, w_lo in w_low_map.items():
            w_dt = _tier_work_dtype(tier, is_complex)
            a_low_ops[tier] = _make_second_kind_op(
                _wrap_fmm_k(w_lo, w_dt),
                contrast,
                contrast_side=contrast_side,
                is_device=use_dev,
                queue=queue,
                work_dtype=w_dt,
            )
    elif backend in ("taylor_m2l", "loopty-c"):
        from volumential.fmm.native_driver import (
            NativeFMMPlan,
            build_native_fmm_plan,
        )
        from volumential.fmm.taylor_m2l import make_taylor_m2l_solver

        if q_order is None:
            raise ValueError(f"backend={backend!r} requires q_order=...")
        if q_weights is None:
            raise ValueError(f"backend={backend!r} requires q_weights=...")
        if near_field_table is None and outer_solver is None:
            raise ValueError(
                f"backend={backend!r} requires near_field_table=..."
            )

        sknl_obj, extra_kw = _resolve_sumpy_kernel(kernel, dim, lam=lam, k=k)
        k_cls_name = type(sknl_obj).__name__.lower()
        kernel_is_complex = (
            ("helmholtz" in k_cls_name)
            or ("k" in extra_kw)
            or (
                bool(getattr(sknl_obj, "is_complex_valued", False))
                and "yukawa" not in k_cls_name
            )
            or (lam is not None and bool(np.iscomplexobj(lam)))
        )
        is_complex = kernel_is_complex or (np.dtype(rhs.dtype).kind == "c")
        outer_dt = np.dtype(np.complex128 if is_complex else np.float64)
        if "helmholtz" in k_cls_name or "k" in extra_kw:
            k_type = "helmholtz"
            kappa_val = 0.0
            hk_val = float(extra_kw.get("k", 0.0 if k is None else k))
        elif "yukawa" in k_cls_name or "lam" in extra_kw:
            k_type = "yukawa"
            kappa_val = float(extra_kw.get("lam", 0.0 if lam is None else lam))
            hk_val = 0.0
        else:
            k_type = "laplace"
            kappa_val = 0.0
            hk_val = 0.0

        native_plan = (
            tree
            if isinstance(tree, NativeFMMPlan)
            else build_native_fmm_plan(
                tree_obj, traversal_mode="implicit_morton", queue=queue
            )
        )
        pde_arg: Any = (
            pde_conforming_config
            if pde_conforming_config is not None
            else ("auto" if near_field_table is not None else False)
        )

        def _build_taylor(tier: str, tol_val: float) -> Any:
            w_dt = _tier_work_dtype(tier, kernel_is_complex)
            return make_taylor_m2l_solver(
                queue,
                native_plan,
                quad_order=int(q_order),
                near_field_table=near_field_table,
                tol=float(tol_val),
                m2l_mode=m2l_mode,
                precision=tier,
                transform=transform,
                pde_conforming=pde_arg,
                kernel=sknl_obj,
                kernel_type=k_type,
                kappa=kappa_val,
                helmholtz_k=hk_val,
                dtype=w_dt,
                kernel_extra_kwargs=extra_kw or None,
                backend=eff_cpu_backend,
            )

        def _taylor_mem_bytes(sol: Any) -> int:
            total_b = 0
            pde_e = getattr(sol, "_pde_conforming_engine", None)
            if pde_e is not None:
                pde_e.ensure_ready()
                total_b += int(getattr(pde_e, "table_bytes", 0))
            metrics = sol.memory_metrics()
            total_b += int(
                metrics.get(
                    "table_bytes_total", metrics.get("m2l_table_bytes", 0)
                )
            )
            return total_b

        t_fp64 = (
            outer_solver
            if outer_solver is not None
            else _build_taylor("fp64", eff_outer_eps)
        )
        vram_bytes["fp64_bytes"] = _taylor_mem_bytes(t_fp64)

        t_low_map: dict[str, Any] = {}
        inner_vram_total = 0
        for tier in tier_list:
            if inner_solvers is not None and tier in inner_solvers:
                t_lo = inner_solvers[tier]
            else:
                e_lo = (
                    float(inner_eps)
                    if inner_eps is not None
                    else _default_inner_eps(tier, eff_outer_eps)
                )
                t_lo = _build_taylor(tier, e_lo)
            t_low_map[tier] = t_lo
            b_lo = _taylor_mem_bytes(t_lo)
            vram_bytes[f"{tier}_bytes"] = b_lo
            inner_vram_total += b_lo

        vram_bytes["inner_bytes"] = inner_vram_total
        vram_bytes["total_bytes"] = vram_bytes["fp64_bytes"] + inner_vram_total

        qw_host = (
            q_weights.get(queue=queue)
            if _is_cl_array(q_weights)
            else np.asarray(q_weights)
        )

        def _wrap_taylor_k(
            solver: Any, work_dt: np.dtype[Any]
        ) -> Callable[[Any], Any]:
            s_dt = np.dtype(solver.dtype)
            split_complex = bool(
                np.issubdtype(work_dt, np.complexfloating)
                and not getattr(solver, "is_complex", False)
            )
            real_dt = np.dtype(np.float32 if s_dt == np.dtype(np.complex64) else (
                s_dt if not np.issubdtype(s_dt, np.complexfloating) else np.float64
            ))
            qw_s = np.ascontiguousarray(
                qw_host, dtype=(real_dt if split_complex else s_dt)
            )
            use_nc = bool(getattr(solver, "_use_native_c", False)) and not use_dev

            def _unwrap_p(pot_raw: Any) -> Any:
                return (
                    pot_raw[0]
                    if isinstance(pot_raw, np.ndarray) and pot_raw.dtype == object
                    else pot_raw
                )

            if use_nc:

                def _apply_nc(v: Any) -> Any:
                    if split_complex:
                        v_arr = np.asarray(v, dtype=work_dt)
                        sf_r = np.ascontiguousarray(np.real(v_arr), dtype=real_dt)
                        sf_i = np.ascontiguousarray(np.imag(v_arr), dtype=real_dt)
                        pr = np.asarray(
                            _unwrap_p(
                                solver.solve(
                                    sf_r * qw_s, sf_r, canonical_src_weights=True
                                )
                            ),
                            dtype=real_dt,
                        )
                        pi = np.asarray(
                            _unwrap_p(
                                solver.solve(
                                    sf_i * qw_s, sf_i, canonical_src_weights=True
                                )
                            ),
                            dtype=real_dt,
                        )
                        return (pr + 1j * pi).astype(work_dt, copy=False)
                    sf = np.ascontiguousarray(v, dtype=s_dt)
                    sw = sf * qw_s
                    pot = _unwrap_p(
                        solver.solve(sw, sf, canonical_src_weights=True)
                    )
                    return np.asarray(pot, dtype=work_dt)

                return _apply_nc

            import pyopencl.array as cla

            qw_dev = cla.to_device(queue, qw_s)

            def _apply_cl(v: Any) -> Any:
                if split_complex:
                    v_h = (
                        np.asarray(v.get(queue=queue), dtype=work_dt)
                        if _is_cl_array(v)
                        else np.asarray(v, dtype=work_dt)
                    )
                    sf_r = cla.to_device(
                        queue, np.ascontiguousarray(np.real(v_h), dtype=real_dt)
                    )
                    sf_i = cla.to_device(
                        queue, np.ascontiguousarray(np.imag(v_h), dtype=real_dt)
                    )
                    pr_raw = _unwrap_p(
                        solver.solve(
                            sf_r * qw_dev, sf_r, canonical_src_weights=True
                        )
                    )
                    pi_raw = _unwrap_p(
                        solver.solve(
                            sf_i * qw_dev, sf_i, canonical_src_weights=True
                        )
                    )
                    pr_h = (
                        pr_raw.get(queue=queue)
                        if _is_cl_array(pr_raw)
                        else np.asarray(pr_raw)
                    )
                    pi_h = (
                        pi_raw.get(queue=queue)
                        if _is_cl_array(pi_raw)
                        else np.asarray(pi_raw)
                    )
                    out_c = (pr_h + 1j * pi_h).astype(work_dt, copy=False)
                    return cla.to_device(queue, out_c) if use_dev else out_c
                if _is_cl_array(v):
                    sf = v.with_queue(queue).astype(s_dt, queue=queue)
                else:
                    sf = cla.to_device(
                        queue, np.ascontiguousarray(np.asarray(v, dtype=s_dt))
                    )
                sw = sf * qw_dev
                pot_any: Any = _unwrap_p(
                    solver.solve(sw, sf, canonical_src_weights=True)
                )
                if use_dev:
                    if _is_cl_array(pot_any):
                        return (
                            pot_any.with_queue(queue).astype(work_dt, queue=queue)
                            if np.dtype(pot_any.dtype) != work_dt
                            else pot_any
                        )
                    return cla.to_device(
                        queue, np.ascontiguousarray(pot_any, dtype=work_dt)
                    )
                if _is_cl_array(pot_any):
                    return np.asarray(pot_any.get(queue=queue), dtype=work_dt)
                return np.asarray(pot_any, dtype=work_dt)

            return _apply_cl

        contrast_eff = (
            contrast.get(queue=queue)
            if (_is_cl_array(contrast) and not use_dev)
            else contrast
        )
        a_fp64_op = _make_second_kind_op(
            _wrap_taylor_k(t_fp64, outer_dt),
            contrast_eff,
            contrast_side=contrast_side,
            is_device=use_dev,
            queue=queue,
            work_dtype=outer_dt,
        )
        a_low_ops = {}
        for tier, t_lo in t_low_map.items():
            w_dt = _tier_work_dtype(tier, is_complex)
            a_low_ops[tier] = _make_second_kind_op(
                _wrap_taylor_k(t_lo, w_dt),
                contrast_eff,
                contrast_side=contrast_side,
                is_device=use_dev,
                queue=queue,
                work_dtype=w_dt,
            )
    else:
        raise ValueError(
            f"Unknown backend={backend!r}; expected 'vol_box_dmk', 'vol_dmk', "
            "'dmk', 'pde_conforming', 'taylor_m2l', or 'loopty-c'"
        )

    setup_time_s = time.perf_counter() - t_setup0

    rhs_in: Any
    x0_in: Any = x0
    if use_dev and not _is_cl_array(rhs):
        import pyopencl.array as cla

        rhs_in = cla.to_device(
            queue, np.ascontiguousarray(np.asarray(rhs, dtype=outer_dt))
        )
        if x0 is not None and not _is_cl_array(x0):
            x0_in = cla.to_device(
                queue, np.ascontiguousarray(np.asarray(x0, dtype=outer_dt))
            )
    elif not use_dev and _is_cl_array(rhs):
        rhs_in = np.asarray(rhs.get(queue=queue), dtype=outer_dt)
        if x0 is not None and _is_cl_array(x0):
            x0_in = np.asarray(x0.get(queue=queue), dtype=outer_dt)
    else:
        rhs_in = rhs

    if method == "fgmres":
        res = mixed_precision_fgmres(
            a_fp64_op,
            a_low_ops,
            rhs_in,
            x0=x0_in,
            rtol=rtol,
            atol=atol,
            max_outer_iter=max_outer_iter,
            outer_restart=outer_restart,
            inner_precision=tier_list[0],
            inner_rtol=inner_rtol,
            inner_rtol_max=inner_rtol_max,
            inner_tol_schedule=inner_tol_schedule,
            inner_maxiter=inner_maxiter,
            inner_restart=inner_restart,
            verify_true_residual=verify_true_residual,
            queue=queue if use_dev else None,
        )
    else:
        res = mixed_precision_iterative_refinement(
            a_fp64_op,
            a_low_ops,
            rhs_in,
            x0=x0_in,
            rtol=rtol,
            atol=atol,
            max_outer_iter=max_outer_iter,
            inner_precision=tier_list[0],
            inner_rtol=inner_rtol,
            inner_rtol_max=inner_rtol_max,
            inner_tol_schedule=inner_tol_schedule,
            inner_maxiter=inner_maxiter,
            inner_restart=inner_restart,
            queue=queue if use_dev else None,
        )

    res.backend = backend
    res.vram_bytes = vram_bytes
    res.speedup_breakdown["setup_time_s"] = setup_time_s
    res.speedup_breakdown["device_resident"] = use_dev
    res.speedup_breakdown["cpu_backend"] = eff_cpu_backend
    if vram_bytes.get("fp64_bytes", 0) > 0:
        res.speedup_breakdown["vram_overhead_ratio"] = (
            vram_bytes["inner_bytes"] / vram_bytes["fp64_bytes"]
        )
    return res
