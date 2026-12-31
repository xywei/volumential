# SPDX-License-Identifier: MIT
"""Downward pass (L2L, L2P) and solve/batch orchestration for TaylorM2L."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.native_driver import drive_native_fmm
from volumential.fmm.taylor_m2l.engine._far_upward import (
    _run_hier_general_host,
    _run_hier_real_array,
    _run_hierarchy_pass,
    _run_leaf_stage,
)
from volumential.fmm.taylor_m2l.engine._schedules import (
    _engine_to_host as to_host,
    _is_cl_array,
    _require_pyopencl,
)
from volumential.fmm.taylor_m2l.plans import LevelHierarchyPlan


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _run_l2l_general_host_impl(
    self: Any, hplan: LevelHierarchyPlan, loc_parent: np.ndarray,
    loc_child: np.ndarray,
) -> None:
    """Apply exact per-orthant general L2L on host arrays."""
    _run_hier_general_host(self, hplan, loc_parent, loc_child, upward=False)


def _run_l2l_real_array_impl(
    self: Any, hplan: LevelHierarchyPlan, loc_parent: pyopencl.array.Array,
    loc_child: pyopencl.array.Array, wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply 8x octant WH (or general / RSR) L2L to one real array pair."""
    return _run_hier_real_array(
        self, hplan, loc_parent, loc_child, wait_for, upward=False
    )


def _refine_locals_impl(
    self: Any, level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray, local_exps: Any,
) -> StageResult:
    """L2L: propagate parent local expansions downward via 8x WH butterfly."""
    _ = (level_start_target_or_target_parent_box_nrs, target_or_target_parent_boxes)
    return _run_hierarchy_pass(self, local_exps, upward=False)


def _eval_locals_impl(
    self: Any, level_start_target_box_nrs: BoxIndexArray,
    target_boxes: BoxIndexArray, local_exps: Any,
) -> StageResult:
    """L2P: evaluate Cartesian Taylor local expansions at all target leaves."""
    return _run_leaf_stage(
        self, level_start_target_box_nrs, target_boxes, local_exps, is_p2m=False
    )


def _scale_fmm_array(
    self: Any, val: Any, fac: float, *, div: bool = False
) -> Any:
    """Rescale an FMM array or object array in float64/complex128."""
    if isinstance(val, np.ndarray) and val.dtype == object:
        return obj_array_1d([_scale_fmm_array(self, x, fac, div=div) for x in val])
    if isinstance(val, (list, tuple)):
        return type(val)(_scale_fmm_array(self, x, fac, div=div) for x in val)
    dev = _is_cl_array(val)
    ah = np.asarray(to_host(self.queue, val) if dev else val)
    wdt = (
        np.complex128 if ah.dtype.kind == "c" or self.dtype.kind == "c"
        else np.float64
    )
    a64 = ah.astype(wdt, copy=False)
    oh = np.ascontiguousarray(a64 / fac if div else a64 * fac, dtype=self.dtype)
    return _require_pyopencl()[1].to_device(self.queue, oh) if dev else oh


def _solve_impl(
    self: Any, src_weights: FMMArray, src_func: FMMArray | None = None, *,
    timing_data: dict[str, Any] | None = None,
    memory_stats: dict[str, Any] | None = None,
    reorder_sources: bool = True, reorder_potentials: bool = True,
    list1_only: bool = False, exclude_list1: bool = False,
    check_finite: bool = False, canonical_src_weights: bool = False,
) -> FMMArray:
    """Evaluate the volume potential via Wave-9c native traversal and M2L."""
    if src_func is None:
        src_func = src_weights
    gscale = 1.0
    if self.work_dtype == np.dtype(np.float32):
        from volumential._runtime.precision import compute_linear_rescale_factor

        def _hlist(v: Any) -> list[np.ndarray]:
            seq = (
                v if (isinstance(v, np.ndarray) and v.dtype == object)
                or isinstance(v, (list, tuple)) else (v,)
            )
            return [np.asarray(to_host(self.queue, x)) for x in seq]

        hin = _hlist(src_weights) + (
            [] if src_func is src_weights else _hlist(src_func)
        )
        gscale = compute_linear_rescale_factor(hin)
        if gscale != 1.0:
            same = src_func is src_weights
            src_weights = _scale_fmm_array(self, src_weights, gscale, div=True)
            src_func = (
                src_weights if same
                else _scale_fmm_array(self, src_func, gscale, div=True)
            )

    use_driver = list1_only or (
        self.native_plan.resolved_mode == "explicit_csr"
        if getattr(self, "_drive_on_explicit_csr", False)
        else self.native_plan.out_of_core
    )
    cmn = {
        "timing_data": timing_data, "memory_stats": memory_stats,
        "reorder_sources": reorder_sources, "reorder_potentials": reorder_potentials,
        "exclude_list1": exclude_list1, "check_finite": check_finite,
        "canonical_src_weights": canonical_src_weights,
    }
    if use_driver:
        with self._solver_calls.solving(keep=False):
            out = drive_native_fmm(
                self.native_plan, self, src_weights, src_func,
                traversal_mode=self.native_plan.requested_mode,
                out_of_core=self.native_plan.out_of_core,
                list1_only=list1_only, transform=self.config.transform, **cmn,
            )
    else:
        with self._solver_calls.solving(keep=not self.native_plan.out_of_core):
            out = self._solver_calls.release(
                self._solve_in_memory(src_weights, src_func, **cmn)
            )
    return _scale_fmm_array(self, out, gscale) if gscale != 1.0 else out


def _solve_in_memory_impl(
    self: Any, src_weights: FMMArray, src_func: FMMArray, *,
    timing_data: dict[str, Any] | None, memory_stats: dict[str, Any] | None,
    reorder_sources: bool, reorder_potentials: bool, exclude_list1: bool,
    check_finite: bool, canonical_src_weights: bool,
) -> FMMArray:
    """Run the stages of :meth:`solve` in one pass."""
    from volumential.fmm import driver as _dr, native_driver as _nd

    ad, rec, ns = self.traversal, _dr.TimingRecorder(), int(self.tree.nsources)
    sw = _dr._normalize_source_fields(
        src_weights, self.dtype, expected_length=ns, field_name="src_weights"
    )
    sf = _dr._normalize_source_fields(
        src_func, self.dtype, expected_length=ns, field_name="src_func"
    )
    if len(sw) != len(sf):
        raise ValueError(
            f"src_weights ({len(sw)} fields) and src_func ({len(sf)} fields) "
            "must have the same number of fields"
        )
    self.validate_source_fields(len(sw), list1_only=False)
    _, sw, sf, _ = self.prepare_driver_inputs(ad, sw, sf, self.queue)
    if reorder_sources:
        for i in range(len(sw)):
            sw[i], sf[i] = self.reorder_sources(sw[i]), self.reorder_sources(sf[i])

    eff_cf = bool(check_finite) or (
        os.environ.get("VOLUMENTIAL_CHECK_FINITE", "").strip().lower()
        in ("1", "true", "yes", "on")
    )
    with self.fmm_pass_context(
        direct_evaluation=False, list1_only=False, n_fields=len(sw),
        check_finite=eff_cf or bool(self.native_plan.out_of_core),
        canonical_src_weights=canonical_src_weights,
    ):
        mps, fut = self.form_multipoles(
            ad.level_start_source_box_nrs, ad.source_boxes, sw
        )
        rec.add("form_multipoles", fut)
        mps, fut = self.coarsen_multipoles(
            ad.level_start_source_parent_box_nrs, ad.source_parent_boxes, mps
        )
        rec.add("coarsen_multipoles", fut)

        pots, fut, _, self.native_plan.last_ooc_stats = _nd._execute_native_list1(
            self.native_plan, self, sf, actx=None, queue=self.queue,
            boxtree_style=False, check_finite=eff_cf,
            exclude_list1=exclude_list1, list1_only=False,
        )
        if fut is not None:
            rec.add("eval_direct", fut)

        ls_t, totp = (
            ad.level_start_target_or_target_parent_box_nrs,
            ad.target_or_target_parent_boxes,
        )
        locs, fut = self.multipole_to_local(ls_t, totp, None, None, mps)
        rec.add("multipole_to_local", fut)

        if self._use_native_c:
            l3 = self._ensure_nc_l3_inputs()
            mp_res, fut = (
                self.eval_multipoles(*l3, mps) if l3 is not None
                else (None, None)
            )
            if l3 is None:
                self._last_stage_zero = True
        else:
            mp_res, fut, _ = _nd._execute_native_list3(
                self.native_plan, self, mps, actx=None, boxtree_style=False
            )
        del mps
        if fut is not None:
            rec.add("eval_multipoles", fut)
        if not _dr._consume_stage_zero(self) and mp_res is not None:
            pots = _dr._add_obj_arrays(
                pots, mp_res, inplace=True, empty=self._solver_calls.empty
            )
        del mp_res

        if self._use_native_c:
            l4 = self._ensure_nc_l4_inputs()
            lo_res, fut = (
                self.form_locals(ls_t, totp, *l4, sw) if l4 is not None
                else (None, None)
            )
            if l4 is None:
                self._last_stage_zero = True
        else:
            lo_res, fut, _ = _nd._execute_native_list4(
                self.native_plan, self, sw, actx=None, boxtree_style=False
            )
        if fut is not None:
            rec.add("form_locals", fut)
        if not _dr._consume_stage_zero(self) and lo_res is not None:
            for lev in range(self.nlevels):
                locs[lev] += lo_res[lev]
        del lo_res

        locs, fut = self.refine_locals(ls_t, totp, locs)
        rec.add("refine_locals", fut)

        acc_ip = bool(self._pde_driver_pass_active)
        if acc_ip:
            self._pde_accumulate_pot = pots
        try:
            lpot, fut = self.eval_locals(
                ad.level_start_target_box_nrs, ad.target_boxes, locs
            )
        finally:
            if acc_ip:
                self._pde_accumulate_pot = None
        del locs
        rec.add("eval_locals", fut)
        if lpot is not pots:
            pots = _dr._add_obj_arrays(
                pots, lpot, inplace=True, empty=self._solver_calls.empty
            )
        del lpot

    res = self.finalize_potentials(
        self.reorder_potentials(pots) if reorder_potentials else pots
    )
    if timing_data is not None:
        timing_data.update(rec.summarize())
    if memory_stats is not None:
        _nd._populate_memory_stats(memory_stats, self.native_plan)
        self._populate_engine_memory_stats(memory_stats)
    return res


def _validate_batch_inputs(
    eng: Any, sw_in: Any, sf_in: Any, rhs_axis: int
) -> tuple[np.ndarray, np.ndarray, bool, int, int]:
    """Validate and convert ``solve_batch`` inputs to 2D host arrays."""
    sw_h = np.asarray(to_host(eng.queue, sw_in))
    sf_h = np.asarray(to_host(eng.queue, sf_in))
    if sw_h.ndim != 2 or sf_h.ndim != 2 or sw_h.shape != sf_h.shape:
        raise ValueError(
            "solve_batch expects 2D matching shapes, "
            f"got {sw_h.shape} and {sf_h.shape}"
        )
    if rhs_axis not in (0, -1, 1):
        raise ValueError(f"rhs_axis must be 0 or -1, got {rhs_axis!r}")
    tr = rhs_axis != 0
    n_pts, n_rhs = (
        (int(sw_h.shape[0]), int(sw_h.shape[1])) if tr
        else (int(sw_h.shape[1]), int(sw_h.shape[0]))
    )
    if n_pts != int(eng.tree.nsources):
        raise ValueError(
            f"Expected n_pts={int(eng.tree.nsources)}, "
            f"got {sw_h.shape} for rhs_axis={rhs_axis}"
        )
    return sw_h, sf_h, tr, n_pts, n_rhs


def _solve_one_batch_col(
    eng: Any, k: int, sw: np.ndarray, sf: np.ndarray, out: np.ndarray, *,
    tr: bool, totals: dict[str, float] | None, solve_kw: dict[str, Any],
) -> None:
    """Evaluate a single column *k* of ``solve_batch`` and accumulate timings."""
    td: dict[str, Any] | None = {} if totals is not None else None
    res = eng.solve(
        np.ascontiguousarray(sw[:, k] if tr else sw[k]),
        np.ascontiguousarray(sf[:, k] if tr else sf[k]),
        timing_data=td, **solve_kw,
    )
    arr = res[0] if isinstance(res, np.ndarray) and res.dtype == object else res
    p1 = np.asarray(to_host(eng.queue, arr), dtype=eng.dtype)
    if tr:
        out[:, k] = p1
    else:
        out[k] = p1
    if totals is not None and td is not None:
        for nm, val in td.items():
            if isinstance(val, dict) and "wall_elapsed" in val:
                totals[nm] = totals.get(nm, 0.0) + float(val["wall_elapsed"])
            elif isinstance(val, (int, float)):
                totals[nm] = totals.get(nm, 0.0) + float(val)


def _solve_batch_impl(
    self: Any, src_weights_batch: Any, src_func_batch: Any, *, rhs_axis: int = 0,
    timing_data: dict[str, Any] | None = None, reorder_sources: bool = True,
    reorder_potentials: bool = True, list1_only: bool = False,
    exclude_list1: bool = False, max_k_chunk: int | None = None,
) -> np.ndarray:
    """Evaluate ``K`` simultaneous RHS densities reusing M2L & List-1 tables."""
    if self._use_native_c and not self.native_plan.out_of_core:
        from volumential.fmm.taylor_m2l._batch_native_c import (
            run_taylor_solve_batch_native_c,
        )

        with self._solver_calls.solving():
            return run_taylor_solve_batch_native_c(
                self, src_weights_batch, src_func_batch, rhs_axis=rhs_axis,
                timing_data=timing_data, reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials, list1_only=list1_only,
                exclude_list1=exclude_list1, max_k_chunk=max_k_chunk,
            )

    sw_h, sf_h, tr, n_pts, n_rhs = _validate_batch_inputs(
        self, src_weights_batch, src_func_batch, rhs_axis
    )
    out = np.empty((n_pts, n_rhs) if tr else (n_rhs, n_pts), dtype=self.dtype)
    totals: dict[str, float] | None = {} if timing_data is not None else None
    skw = {
        "reorder_sources": reorder_sources,
        "reorder_potentials": reorder_potentials,
        "list1_only": list1_only, "exclude_list1": exclude_list1,
    }
    for k in range(n_rhs):
        _solve_one_batch_col(
            self, k, sw_h, sf_h, out, tr=tr, totals=totals, solve_kw=skw
        )
    if timing_data is not None and totals is not None:
        timing_data.update(totals)
    return out


_eval_batch_impl = _solve_batch_impl
