# SPDX-License-Identifier: MIT
"""High-level mixed-precision driver for second-kind volume integral equations."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np

from volumential.kernels.registry import UnsupportedCapabilityError, resolve_kernel
from volumential.solvers.mixed_precision._fgmres import (
    MixedPrecisionSolveResult,
    _is_cl_array,
    _match_residency,
    _normalize_tier_name,
    _tier_work_dtype,
    mixed_precision_fgmres,
    mixed_precision_iterative_refinement,
)


_TIER_DEFAULT_EPS = {"fp16_mixed": 1e-2, "fp32": 1e-5}
_KERNEL_PARAMS = {"laplace": None, "yukawa": "lam", "helmholtz": "k"}


def _canonical_kernel(
    kernel: str, *, lam: float | None, k: float | None
) -> tuple[str, dict[str, float]]:
    try:
        name = resolve_kernel(kernel).name
    except UnsupportedCapabilityError as exc:
        raise TypeError(f"Unsupported kernel specification {kernel!r}") from exc
    if name not in _KERNEL_PARAMS:
        raise TypeError(f"Unsupported kernel specification {kernel!r}")
    if (pname := _KERNEL_PARAMS[name]) is None:
        return name, {}
    if (val := lam if pname == "lam" else k) is None:
        raise ValueError(f"{name.title()} kernel requires {pname}=...")
    return name, {pname: float(val)}


def _resolve_backend_kernel(
    kernel: Any, dim: int, *, for_dmk: bool,
    lam: float | None = None, k: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    if for_dmk:
        from volumential.dmk.kernels import (
            DMKKernel,
            HelmholtzDMKKernel,
            LaplaceDMKKernel,
            YukawaDMKKernel,
        )

        if isinstance(kernel, DMKKernel):
            return kernel, {}
        if isinstance(kernel, str):
            name, kw = _canonical_kernel(kernel, lam=lam, k=k)
            return {"laplace": LaplaceDMKKernel, "yukawa": YukawaDMKKernel,
                    "helmholtz": HelmholtzDMKKernel}[name](dim, **kw), kw
        raise TypeError(f"Unsupported DMK kernel specification {kernel!r}")

    import sumpy.kernel as sknl

    if isinstance(kernel, getattr(sknl, "ScalarKernel", sknl.Kernel)):
        return kernel, {
            p: float(v) for p, v in (("lam", lam), ("k", k)) if v is not None
        }
    s_map = {"laplace": sknl.LaplaceKernel, "yukawa": sknl.YukawaKernel,
             "helmholtz": sknl.HelmholtzKernel}
    if isinstance(kernel, str):
        name, extra = _canonical_kernel(kernel, lam=lam, k=k)
        return s_map[name](dim), extra
    for base in type(kernel).__mro__:
        if base.__name__.endswith("DMKKernel") and hasattr(kernel, "dim"):
            name, extra = _canonical_kernel(
                base.__name__[:-9],
                lam=getattr(kernel, "lam", None),
                k=getattr(kernel, "k", None),
            )
            return s_map[name](int(kernel.dim)), extra
    raise TypeError(f"Unsupported sumpy kernel specification {kernel!r}")


def _make_second_kind_op(
    k_apply: Callable[[Any], Any], contrast: Any, *,
    contrast_side: Literal["left", "right"], is_device: bool,
    queue: Any | None, work_dtype: np.dtype[Any],
) -> Callable[[Any], Any]:
    if np.isscalar(contrast):
        raw = np.asarray(contrast).item()
        c_val = work_dtype.type(
            complex(raw) if work_dtype.kind == "c" else float(np.real(raw))
        )
        one = work_dtype.type(1.0)
        return (
            (lambda v: v.mul_add(one, k_apply(v), c_val, queue=queue))
            if is_device else (lambda v: v + c_val * k_apply(v))
        )
    c_arr = _match_residency(contrast, is_device, queue, work_dtype)
    return (
        (lambda v: v + c_arr * k_apply(v)) if contrast_side == "left"
        else (lambda v: v + k_apply(c_arr * v))
    )


def _solver_mem_bytes(sol: Any) -> int:
    total = int(getattr(sol, "proxy_memory_bytes", 0))
    if (eng := getattr(sol, "_pde_conforming_engine", None)) is not None:
        eng.ensure_ready()
        total += int(getattr(eng, "table_bytes", 0))
    if callable(mm := getattr(sol, "memory_metrics", None)):
        m: Any = mm()
        total += int(m.get("table_bytes_total", m.get("m2l_table_bytes", 0)))
    return total


def solve_volume_ie_mixed_precision(
    queue: Any, tree: Any, kernel: Any, rhs: Any, contrast: Any = 1.0, *,
    trav: Any | None = None,
    backend: Literal[
        "vol_box_dmk", "vol_dmk", "dmk", "pde_conforming", "taylor_m2l", "loopty-c"
    ] = "vol_box_dmk",
    cpu_backend: Literal["opencl", "loopty-c"] = "opencl",
    use_native_c: bool = False, m2l_mode: str = "auto",
    method: Literal["fgmres", "iterative_refinement"] = "fgmres",
    inner_precision: Literal["fp32", "fp16_mixed", "cascade"] = "fp32",
    rtol: float = 1e-10, atol: float = 0.0,
    outer_eps: float | None = None, inner_eps: float | None = None,
    q_order: int | None = None, q_weights: Any | None = None,
    in_tree_order: bool = False,
    contrast_side: Literal["left", "right"] = "left",
    lam: float | None = None, k: float | None = None,
    near_field_table: Any | None = None, fmm_order: int = 8,
    pde_conforming_config: Any | None = None, use_native_fmm: bool = True,
    device_resident: bool | Literal["auto"] = "auto",
    max_outer_iter: int = 30, outer_restart: int | None = None,
    inner_rtol: float | None = None, inner_rtol_max: float | None = None,
    inner_tol_schedule: Literal["adaptive", "eisenstat_walker", "fixed"] = (
        "adaptive"
    ),
    inner_maxiter: int = 80, inner_restart: int | None = None,
    x0: Any | None = None, verify_true_residual: bool = False,
    transform: str = "auto", outer_solver: Any | None = None,
    inner_solvers: Mapping[str, Any] | None = None,
) -> MixedPrecisionSolveResult:
    """Solve a 2D/3D second-kind volume IE with mixed-precision FGMRES or IR."""
    if contrast_side not in ("left", "right"):
        raise ValueError(f"contrast_side must be left/right, got {contrast_side!r}")
    if method not in ("fgmres", "iterative_refinement"):
        raise ValueError(f"Unknown method={method!r}")
    from volumential._runtime.native_c_backend import normalize_cpu_backend

    eff_cpu = normalize_cpu_backend(
        "loopty-c" if backend == "loopty-c"
        else (None if use_native_c and cpu_backend == "opencl" else cpu_backend),
        use_native_c=(use_native_c and backend != "loopty-c"),
    )
    tree_obj = (
        tree.traversal.tree
        if hasattr(tree, "traversal") and hasattr(tree.traversal, "tree") else tree
    )
    dim = int(tree_obj.dimensions)
    use_dev = (
        (False if eff_cpu == "loopty-c" and backend in ("taylor_m2l", "loopty-c")
         else _is_cl_array(rhs))
        if device_resident == "auto" else bool(device_resident)
    )
    eff_outer_eps = (
        float(outer_eps) if outer_eps is not None
        else max(1e-13, min(1e-10, 0.1 * float(rtol)))
    )
    tier_list = (
        ["fp16_mixed", "fp32"] if inner_precision == "cascade"
        else [_normalize_tier_name(inner_precision)]
    )
    t_setup0, contrast_eff = time.perf_counter(), contrast
    outer_eps_arg: float | None = eff_outer_eps
    build_fn: Callable[[str, float | None], Any]
    wrap_k: Callable[[Any, np.dtype[Any]], Callable[[Any], Any]]

    if backend in ("vol_box_dmk", "vol_dmk", "dmk"):
        from volumential.dmk.box_dmk import make_box_dmk_solver
        from volumential.dmk.solver import DMKBoxTreeSolver
        from volumential.dmk.splitting import select_dmk_parameters
        from volumential.dmk.volume_list1 import make_volume_dmk_solver

        dmk_knl, _ = _resolve_backend_kernel(kernel, dim, for_dmk=True, lam=lam, k=k)
        is_c = bool(dmk_knl.is_complex) or (np.dtype(rhs.dtype).kind == "c")
        outer_dt = np.dtype(np.complex128 if is_c else np.float64)

        def _build_dmk(tier: str, eps_val: float | None) -> Any:
            assert eps_val is not None
            dkw = {"transform": transform, "precision": tier,
                   "return_work_dtype": tier != "fp64"}
            if backend == "vol_box_dmk":
                return make_box_dmk_solver(
                    queue, tree, dmk_knl, trav=trav, eps=eps_val,
                    q_order=q_order, **dkw,
                )
            if backend == "vol_dmk":
                if near_field_table is None:
                    raise ValueError("vol_dmk requires near_field_table=...")
                return make_volume_dmk_solver(
                    queue, tree, trav, dmk_knl, near_field_table,
                    eps=eps_val, quad_order=q_order, **dkw,
                )
            blev = np.asarray(tree.box_levels.get(queue), dtype=np.int32)
            plan = select_dmk_parameters(
                dim, dmk_knl, eps=eps_val, root_extent=float(tree.root_extent),
                nlevels=int(np.max(blev)) + 1 if blev.size else 1,
            )
            return DMKBoxTreeSolver(
                queue, tree, dmk_knl, plan, trav=trav, q_order=q_order, **dkw
            )

        def _wrap_dmk(sol: Any, w_dt: np.dtype[Any]) -> Callable[[Any], Any]:
            qw = q_weights
            if qw is not None and use_dev and not _is_cl_array(qw):
                qw = _match_residency(
                    qw, True, queue, np.empty(0, dtype=w_dt).real.dtype
                )
            return lambda v: sol.evaluate(
                v, q_weights=qw, in_tree_order=in_tree_order, transform=transform,
                return_device=use_dev, return_work_dtype=(w_dt != outer_dt),
            )

        build_fn, wrap_k = _build_dmk, _wrap_dmk

    elif backend in ("pde_conforming", "taylor_m2l", "loopty-c"):
        if q_order is None or q_weights is None:
            raise ValueError(f"backend={backend!r} requires q_order & q_weights")
        if near_field_table is None and (
            backend == "pde_conforming" or outer_solver is None
        ):
            raise ValueError(f"backend={backend!r} requires near_field_table=...")
        sknl_obj, extra_kw = _resolve_backend_kernel(
            kernel, dim, for_dmk=False, lam=lam, k=k
        )
        qw_host = (
            q_weights.get(queue=queue)
            if _is_cl_array(q_weights) else np.asarray(q_weights)
        )
        k_cls = type(sknl_obj).__name__.lower()
        k_type = (
            "helmholtz" if ("helmholtz" in k_cls or "k" in extra_kw) else (
                "yukawa" if ("yukawa" in k_cls or "lam" in extra_kw) else "laplace"
            )
        )
        k_is_c = (
            k_type == "helmholtz"
            or (k_type != "yukawa"
                and bool(getattr(sknl_obj, "is_complex_valued", False)))
            or (lam is not None and bool(np.iscomplexobj(lam)))
        )
        is_c = k_is_c or (np.dtype(rhs.dtype).kind == "c")
        outer_dt = np.dtype(np.complex128 if is_c else np.float64)

        if backend == "pde_conforming":
            from volumential.fmm import (
                PDEConformingConfig,
                drive_native_fmm,
                drive_volume_fmm,
                make_volume_fmm_wrangler,
            )

            outer_eps_arg = None
            base_cfg = pde_conforming_config or PDEConformingConfig(
                orbit_resident_tables=True, transform=transform
            )

            def _build_pde(tier: str, tol_val: float | None) -> Any:
                target = tree if use_native_fmm else trav
                if target is None:
                    raise ValueError("trav=... required when use_native_fmm=False")
                return make_volume_fmm_wrangler(
                    queue, target, sknl_obj, near_field_table,
                    quad_order=int(q_order), fmm_order=int(fmm_order),
                    pde_conforming=base_cfg, precision=tier, precision_tol=tol_val,
                    traversal_mode="auto" if use_native_fmm else "boxtree",
                    kernel_extra_kwargs=extra_kw or None,
                )

            def _wrap_pde(w: Any, w_dt: np.dtype[Any]) -> Callable[[Any], Any]:
                wr_dt = np.dtype(w.dtype)
                qw_d = _match_residency(qw_host, True, queue, wr_dt)
                tr_o = w.traversal if use_native_fmm else trav
                drv = drive_native_fmm if use_native_fmm else drive_volume_fmm
                return lambda v: _match_residency(
                    drv(
                        tr_o, w,
                        (sf := _match_residency(v, True, queue, wr_dt)) * qw_d, sf,
                    )[0],
                    use_dev, queue, w_dt,
                )

            build_fn, wrap_k = _build_pde, _wrap_pde
        else:
            from volumential.fmm.native_driver import (
                NativeFMMPlan,
                build_native_fmm_plan,
            )
            from volumential.fmm.taylor_m2l import make_taylor_m2l_solver

            kappa = (float(extra_kw.get("lam", lam or 0.0))
                     if k_type == "yukawa" else 0.0)
            hk = (float(extra_kw.get("k", k or 0.0))
                  if k_type == "helmholtz" else 0.0)
            plan = (
                tree if isinstance(tree, NativeFMMPlan)
                else build_native_fmm_plan(
                    tree_obj, traversal_mode="implicit_morton", queue=queue
                )
            )
            pde_arg: Any = (
                pde_conforming_config if pde_conforming_config is not None
                else ("auto" if near_field_table is not None else False)
            )
            if _is_cl_array(contrast) and not use_dev:
                contrast_eff = contrast.get(queue=queue)

            def _build_taylor(tier: str, tol_val: float | None) -> Any:
                assert tol_val is not None
                return make_taylor_m2l_solver(
                    queue, plan, quad_order=int(q_order),
                    near_field_table=near_field_table, tol=float(tol_val),
                    m2l_mode=m2l_mode, precision=tier, transform=transform,
                    pde_conforming=pde_arg, kernel=sknl_obj, kernel_type=k_type,
                    kappa=kappa, helmholtz_k=hk,
                    dtype=_tier_work_dtype(tier, k_is_c),
                    kernel_extra_kwargs=extra_kw or None, backend=eff_cpu,
                )

            def _wrap_taylor(sol: Any, w_dt: np.dtype[Any]) -> Callable[[Any], Any]:
                s_dt = np.dtype(sol.dtype)
                split_c = (
                    np.issubdtype(w_dt, np.complexfloating)
                    and not getattr(sol, "is_complex", False)
                )
                r_dt = np.empty(0, dtype=s_dt).real.dtype
                in_dt = r_dt if split_c else s_dt
                use_nc = bool(getattr(sol, "_use_native_c", False)) and not use_dev
                qw_s = np.ascontiguousarray(qw_host, dtype=in_dt)
                qw_op = qw_s if use_nc else _match_residency(
                    qw_s, True, queue, in_dt
                )

                def _ev(arr: Any, dev: bool, odt: np.dtype[Any]) -> Any:
                    sf = (
                        np.ascontiguousarray(arr, dtype=in_dt) if use_nc
                        else _match_residency(arr, True, queue, in_dt)
                    )
                    pot = sol.solve(sf * qw_op, sf, canonical_src_weights=True)
                    if isinstance(pot, np.ndarray) and pot.dtype == object:
                        pot = pot[0]
                    return _match_residency(pot, dev, queue, odt)

                if not split_c:
                    return lambda v: _ev(v, use_dev, w_dt)
                return lambda v: _match_residency(
                    (_ev(np.real(vh := _match_residency(v, False, queue, w_dt)),
                         False, r_dt) + 1j * _ev(np.imag(vh), False, r_dt)
                     ).astype(w_dt, copy=False),
                    use_dev, queue, w_dt,
                )

            build_fn, wrap_k = _build_taylor, _wrap_taylor
    else:
        raise ValueError(f"Unknown backend={backend!r}")

    s64 = (
        outer_solver if outer_solver is not None else build_fn("fp64", outer_eps_arg)
    )
    vram = {"fp64_bytes": _solver_mem_bytes(s64)}
    op_kw = {"contrast_side": contrast_side, "is_device": use_dev, "queue": queue}
    a_fp64 = _make_second_kind_op(
        wrap_k(s64, outer_dt), contrast_eff, work_dtype=outer_dt, **op_kw
    )
    a_low, inner_total = {}, 0
    for tier in tier_list:
        e_lo = (float(inner_eps) if inner_eps is not None
                else max(eff_outer_eps, _TIER_DEFAULT_EPS.get(tier, 0.0)))
        s_lo = (inner_solvers[tier] if (inner_solvers and tier in inner_solvers)
                else build_fn(tier, e_lo))
        vram[f"{tier}_bytes"] = b_lo = _solver_mem_bytes(s_lo)
        inner_total += b_lo
        w_dt = _tier_work_dtype(tier, is_c)
        a_low[tier] = _make_second_kind_op(
            wrap_k(s_lo, w_dt), contrast_eff, work_dtype=w_dt, **op_kw
        )
    vram["inner_bytes"] = inner_total
    vram["total_bytes"] = vram["fp64_bytes"] + inner_total
    setup_t = time.perf_counter() - t_setup0
    rhs_in = (_match_residency(rhs, use_dev, queue, outer_dt)
              if use_dev != _is_cl_array(rhs) else rhs)
    x0_in = (_match_residency(x0, use_dev, queue, outer_dt)
             if (x0 is not None and use_dev != _is_cl_array(x0)) else x0)
    kw: dict[str, Any] = {
        "x0": x0_in, "rtol": rtol, "atol": atol, "max_outer_iter": max_outer_iter,
        "inner_precision": tier_list[0], "inner_rtol": inner_rtol,
        "inner_rtol_max": inner_rtol_max, "inner_tol_schedule": inner_tol_schedule,
        "inner_maxiter": inner_maxiter, "inner_restart": inner_restart,
        "queue": queue if use_dev else None,
    }
    res = (
        mixed_precision_fgmres(
            a_fp64, a_low, rhs_in, outer_restart=outer_restart,
            verify_true_residual=verify_true_residual, **kw,
        )
        if method == "fgmres"
        else mixed_precision_iterative_refinement(a_fp64, a_low, rhs_in, **kw)
    )
    res.backend, res.vram_bytes = backend, vram
    res.speedup_breakdown.update(
        setup_time_s=setup_t, device_resident=use_dev, cpu_backend=eff_cpu
    )
    if vram["fp64_bytes"] > 0:
        res.speedup_breakdown["vram_overhead_ratio"] = (
            vram["inner_bytes"] / vram["fp64_bytes"]
        )
    return res
