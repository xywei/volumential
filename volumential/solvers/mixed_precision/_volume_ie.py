# SPDX-License-Identifier: MIT
"""High-level mixed-precision driver for second-kind volume integral equations."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from volumential.kernels.registry import UnsupportedCapabilityError, resolve_kernel
from volumential.solvers.mixed_precision._fgmres import (
    _is_cl_array,
    _match_residency,
    _normalize_tier_name,
    _SchedKind,
    _tier_work_dtype,
    mixed_precision_fgmres,
    mixed_precision_iterative_refinement,
)


_TIER_EPS = {"fp16_mixed": 1e-2, "fp32": 1e-5}
_KPARAM = {"laplace": None, "yukawa": "lam", "helmholtz": "k"}

def _canon_knl(kernel: str, *, lam, k):
    try:
        name = resolve_kernel(kernel).name
    except UnsupportedCapabilityError as exc:
        raise TypeError(f"Unsupported kernel specification {kernel!r}") from exc
    if name not in _KPARAM:
        raise TypeError(f"Unsupported kernel specification {kernel!r}")
    if (pn := _KPARAM[name]) is None:
        return name, {}
    if (v := lam if pn == "lam" else k) is None:
        raise ValueError(f"{name.title()} kernel requires {pn}=...")
    return name, {pn: float(v)}

def _resolve_knl(kernel, dim: int, *, for_dmk: bool, lam=None, k=None):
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
            name, kw = _canon_knl(kernel, lam=lam, k=k)
            return {"laplace": LaplaceDMKKernel, "yukawa": YukawaDMKKernel,
                    "helmholtz": HelmholtzDMKKernel}[name](dim, **kw), kw
        raise TypeError(f"Unsupported DMK kernel specification {kernel!r}")
    import sumpy.kernel as sk

    if isinstance(kernel, getattr(sk, "ScalarKernel", sk.Kernel)):
        return kernel, {p: float(v) for p, v in (("lam", lam), ("k", k))
                        if v is not None}
    sm = {"laplace": sk.LaplaceKernel, "yukawa": sk.YukawaKernel,
          "helmholtz": sk.HelmholtzKernel}
    if isinstance(kernel, str):
        name, ex = _canon_knl(kernel, lam=lam, k=k)
        return sm[name](dim), ex
    for b in type(kernel).__mro__:
        if b.__name__.endswith("DMKKernel") and hasattr(kernel, "dim"):
            name, ex = _canon_knl(b.__name__[:-9], lam=getattr(kernel, "lam", None),
                                  k=getattr(kernel, "k", None))
            return sm[name](int(kernel.dim)), ex
    raise TypeError(f"Unsupported sumpy kernel specification {kernel!r}")

def _second_kind(k_apply, contrast, *, side, is_dev: bool, q, dt):
    if np.isscalar(contrast):
        raw = np.asarray(contrast).item()
        cv = dt.type(complex(raw) if dt.kind == "c" else float(np.real(raw)))
        return ((lambda v: v.mul_add(dt.type(1.0), k_apply(v), cv, queue=q))
                if is_dev else (lambda v: v + cv * k_apply(v)))
    ca = _match_residency(contrast, is_dev, q, dt)
    return (lambda v: v + ca * k_apply(v)) if side == "left" else (
        lambda v: v + k_apply(ca * v)
    )

def _mem_bytes(sol) -> int:
    tot = int(getattr(sol, "proxy_memory_bytes", 0))
    if (eng := getattr(sol, "_pde_conforming_engine", None)) is not None:
        eng.ensure_ready()
        tot += int(getattr(eng, "table_bytes", 0))
    if callable(mm := getattr(sol, "memory_metrics", None)):
        m = mm()
        tot += int(m.get("table_bytes_total", m.get("m2l_table_bytes", 0)))
    return tot

def solve_volume_ie_mixed_precision(
    queue: Any, tree: Any, kernel: Any, rhs: Any, contrast: Any = 1.0, *,
    trav: Any | None = None,
    backend: Literal["vol_box_dmk", "vol_dmk", "dmk", "pde_conforming",
                     "taylor_m2l", "loopty-c"] = "vol_box_dmk",
    cpu_backend: Literal["opencl", "loopty-c"] = "opencl",
    use_native_c: bool = False, m2l_mode: str = "auto",
    method: Literal["fgmres", "iterative_refinement"] = "fgmres",
    inner_precision: Literal["fp32", "fp16_mixed", "cascade"] = "fp32",
    rtol: float = 1e-10, atol: float = 0.0, outer_eps: float | None = None,
    inner_eps: float | None = None, q_order: int | None = None,
    q_weights: Any | None = None, in_tree_order: bool = False,
    contrast_side: Literal["left", "right"] = "left", lam: float | None = None,
    k: float | None = None, near_field_table: Any | None = None,
    fmm_order: int = 8, pde_conforming_config: Any | None = None,
    use_native_fmm: bool = True, device_resident: bool | Literal["auto"] = "auto",
    max_outer_iter: int = 30, outer_restart: int | None = None,
    inner_rtol: float | None = None, inner_rtol_max: float | None = None,
    inner_tol_schedule: _SchedKind = "adaptive",
    inner_maxiter: int = 80, inner_restart: int | None = None,
    x0: Any | None = None, verify_true_residual: bool = False,
    transform: str = "auto", outer_solver: Any | None = None,
    inner_solvers: Mapping[str, Any] | None = None,
) -> Any:
    """Solve a 2D/3D second-kind volume IE with mixed-precision FGMRES or IR."""
    if contrast_side not in ("left", "right") or method not in (
        "fgmres", "iterative_refinement"
    ):
        raise ValueError(f"Invalid contrast_side/method: {contrast_side}/{method}")
    from volumential._runtime.native_c_backend import normalize_cpu_backend

    eff_cpu = normalize_cpu_backend(
        "loopty-c" if backend == "loopty-c"
        else (None if use_native_c and cpu_backend == "opencl" else cpu_backend),
        use_native_c=(use_native_c and backend != "loopty-c"),
    )
    tr_attr = getattr(tree, "traversal", None)
    tobj = tr_attr.tree if hasattr(tr_attr, "tree") else tree
    dim = int(tobj.dimensions)
    nc_t = eff_cpu == "loopty-c" and backend in ("taylor_m2l", "loopty-c")
    use_dev = ((False if nc_t else _is_cl_array(rhs))
               if device_resident == "auto" else bool(device_resident))
    oeps = (float(outer_eps) if outer_eps is not None
            else max(1e-13, min(1e-10, 0.1 * float(rtol))))
    tiers = (["fp16_mixed", "fp32"] if inner_precision == "cascade"
             else [_normalize_tier_name(inner_precision)])
    t0, c_eff, oeps_arg = time.perf_counter(), contrast, oeps

    if backend in ("vol_box_dmk", "vol_dmk", "dmk"):
        from volumential.dmk.box_dmk import make_box_dmk_solver
        from volumential.dmk.solver import DMKBoxTreeSolver
        from volumential.dmk.splitting import select_dmk_parameters
        from volumential.dmk.volume_list1 import make_volume_dmk_solver

        dk, _ = _resolve_knl(kernel, dim, for_dmk=True, lam=lam, k=k)
        is_c = bool(dk.is_complex) or (np.dtype(rhs.dtype).kind == "c")
        odt = np.dtype(np.complex128 if is_c else np.float64)

        def build_fn(tier, eps):
            kw = {"transform": transform, "precision": tier,
                  "return_work_dtype": tier != "fp64"}
            if backend == "vol_box_dmk":
                return make_box_dmk_solver(queue, tree, dk, trav=trav, eps=eps,
                                           q_order=q_order, **kw)
            if backend == "vol_dmk":
                if near_field_table is None:
                    raise ValueError("vol_dmk requires near_field_table=...")
                return make_volume_dmk_solver(
                    queue, tree, trav, dk, near_field_table, eps=eps,
                    quad_order=q_order, **kw,
                )
            bl = np.asarray(tree.box_levels.get(queue), np.int32)
            nlv = int(np.max(bl)) + 1 if bl.size else 1
            plan = select_dmk_parameters(
                dim, dk, eps=eps, root_extent=float(tree.root_extent), nlevels=nlv
            )
            return DMKBoxTreeSolver(
                queue, tree, dk, plan, trav=trav, q_order=q_order, **kw
            )

        def wrap_k(sol, wdt):
            rdt = np.empty(0, wdt).real.dtype
            qw = (_match_residency(q_weights, True, queue, rdt)
                  if (q_weights is not None and use_dev
                      and not _is_cl_array(q_weights)) else q_weights)
            return lambda v: sol.evaluate(
                v, q_weights=qw, in_tree_order=in_tree_order, transform=transform,
                return_device=use_dev, return_work_dtype=(wdt != odt),
            )
    elif backend in ("pde_conforming", "taylor_m2l", "loopty-c"):
        if q_order is None or q_weights is None or (
            near_field_table is None
            and (backend == "pde_conforming" or outer_solver is None)
        ):
            raise ValueError(
                f"backend={backend!r} missing q_order/q_weights/near_field_table"
            )
        sk, ex = _resolve_knl(kernel, dim, for_dmk=False, lam=lam, k=k)
        qwh = (q_weights.get(queue=queue) if _is_cl_array(q_weights)
               else np.asarray(q_weights))
        kn = type(sk).__name__.lower()
        kt = ("helmholtz" if ("helmholtz" in kn or "k" in ex) else
              ("yukawa" if ("yukawa" in kn or "lam" in ex) else "laplace"))
        kc = (kt == "helmholtz"
              or (kt != "yukawa" and bool(getattr(sk, "is_complex_valued", False)))
              or (lam is not None and bool(np.iscomplexobj(lam))))
        is_c = kc or (np.dtype(rhs.dtype).kind == "c")
        odt = np.dtype(np.complex128 if is_c else np.float64)
        if backend == "pde_conforming":
            from volumential.fmm import (
                PDEConformingConfig,
                drive_native_fmm,
                drive_volume_fmm,
                make_volume_fmm_wrangler,
            )

            oeps_arg = None
            cfg = pde_conforming_config or PDEConformingConfig(
                orbit_resident_tables=True, transform=transform
            )

            def build_fn(tier, tol):
                if (tgt := tree if use_native_fmm else trav) is None:
                    raise ValueError("trav=... required when use_native_fmm=False")
                tmode = "auto" if use_native_fmm else "boxtree"
                return make_volume_fmm_wrangler(
                    queue, tgt, sk, near_field_table, quad_order=int(q_order),
                    fmm_order=int(fmm_order), pde_conforming=cfg, precision=tier,
                    precision_tol=tol, traversal_mode=tmode,
                    kernel_extra_kwargs=ex or None,
                )

            def wrap_k(w, wdt):
                wr_dt = np.dtype(w.dtype)
                qwd = _match_residency(qwh, True, queue, wr_dt)
                tr, drv = ((w.traversal, drive_native_fmm) if use_native_fmm
                           else (trav, drive_volume_fmm))
                return lambda v: _match_residency(
                    drv(tr, w, (sf := _match_residency(v, True, queue, wr_dt)) * qwd,
                        sf)[0], use_dev, queue, wdt,
                )
        else:
            from volumential.fmm.native_driver import (
                NativeFMMPlan,
                build_native_fmm_plan,
            )
            from volumential.fmm.taylor_m2l import make_taylor_m2l_solver

            plan = (tree if isinstance(tree, NativeFMMPlan)
                    else build_native_fmm_plan(
                        tobj, traversal_mode="implicit_morton", queue=queue))
            pde_a = (pde_conforming_config if pde_conforming_config is not None
                     else ("auto" if near_field_table is not None else False))
            if _is_cl_array(contrast) and not use_dev:
                c_eff = contrast.get(queue=queue)

            def build_fn(tier, tol):
                kap = float(ex.get("lam", lam or 0.0)) if kt == "yukawa" else 0.0
                hk = float(ex.get("k", k or 0.0)) if kt == "helmholtz" else 0.0
                return make_taylor_m2l_solver(
                    queue, plan, quad_order=int(q_order),
                    near_field_table=near_field_table, tol=float(tol),
                    m2l_mode=m2l_mode, precision=tier, transform=transform,
                    pde_conforming=pde_a, kernel=sk, kernel_type=kt, kappa=kap,
                    helmholtz_k=hk, dtype=_tier_work_dtype(tier, kc),
                    kernel_extra_kwargs=ex or None, backend=eff_cpu,
                )

            def wrap_k(sol, wdt):
                sdt = np.dtype(sol.dtype)
                split = (np.issubdtype(wdt, np.complexfloating)
                         and not getattr(sol, "is_complex", False))
                rdt = np.empty(0, sdt).real.dtype
                idt = rdt if split else sdt
                nc = bool(getattr(sol, "_use_native_c", False)) and not use_dev
                qws = np.ascontiguousarray(qwh, idt)
                qwo = qws if nc else _match_residency(qws, True, queue, idt)

                def _ev(arr, dev, dt_o):
                    sf = (np.ascontiguousarray(arr, idt) if nc
                          else _match_residency(arr, True, queue, idt))
                    p = sol.solve(sf * qwo, sf, canonical_src_weights=True)
                    p0 = (p[0] if isinstance(p, np.ndarray) and p.dtype == object
                          else p)
                    return _match_residency(p0, dev, queue, dt_o)

                if not split:
                    return lambda v: _ev(v, use_dev, wdt)
                return lambda v: _match_residency(
                    (_ev(np.real(vh := _match_residency(v, False, queue, wdt)),
                         False, rdt) + 1j * _ev(np.imag(vh), False, rdt)
                     ).astype(wdt, copy=False), use_dev, queue, wdt,
                )
    else:
        raise ValueError(f"Unknown backend={backend!r}")

    s64 = outer_solver if outer_solver is not None else build_fn("fp64", oeps_arg)
    vram = {"fp64_bytes": _mem_bytes(s64)}
    op_kw = {"side": contrast_side, "is_dev": use_dev, "q": queue}
    a64 = _second_kind(wrap_k(s64, odt), c_eff, dt=odt, **op_kw)
    a_lo, in_tot = {}, 0
    for tier in tiers:
        elo = (float(inner_eps) if inner_eps is not None
               else max(oeps, _TIER_EPS.get(tier, 0.0)))
        slo = (inner_solvers[tier] if (inner_solvers and tier in inner_solvers)
               else build_fn(tier, elo))
        vram[f"{tier}_bytes"] = blo = _mem_bytes(slo)
        in_tot += blo
        wdt = _tier_work_dtype(tier, is_c)
        a_lo[tier] = _second_kind(wrap_k(slo, wdt), c_eff, dt=wdt, **op_kw)
    vram.update(inner_bytes=in_tot, total_bytes=vram["fp64_bytes"] + in_tot)
    setup_t = time.perf_counter() - t0
    rhs_in = (_match_residency(rhs, use_dev, queue, odt)
              if use_dev != _is_cl_array(rhs) else rhs)
    x0_in = (_match_residency(x0, use_dev, queue, odt)
             if (x0 is not None and use_dev != _is_cl_array(x0)) else x0)
    kw = {"x0": x0_in, "rtol": rtol, "atol": atol, "max_outer_iter": max_outer_iter,
          "inner_precision": tiers[0], "inner_rtol": inner_rtol,
          "inner_rtol_max": inner_rtol_max, "inner_tol_schedule": inner_tol_schedule,
          "inner_maxiter": inner_maxiter, "inner_restart": inner_restart,
          "queue": queue if use_dev else None}
    res = (mixed_precision_fgmres(a64, a_lo, rhs_in, outer_restart=outer_restart,
                                  verify_true_residual=verify_true_residual, **kw)
           if method == "fgmres"
           else mixed_precision_iterative_refinement(a64, a_lo, rhs_in, **kw))
    res.backend, res.vram_bytes = backend, vram
    res.speedup_breakdown.update(
        setup_time_s=setup_t, device_resident=use_dev, cpu_backend=eff_cpu
    )
    if vram["fp64_bytes"] > 0:
        res.speedup_breakdown["vram_overhead_ratio"] = in_tot / vram["fp64_bytes"]
    return res
