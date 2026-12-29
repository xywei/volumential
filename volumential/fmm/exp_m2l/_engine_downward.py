# SPDX-License-Identifier: MIT
"""Downward (L2L/L2P) and end-to-end solve helpers for ExpM2LFarFieldEngine."""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import SumpyTimingFuture, to_host
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.exp_m2l.kernels import (
    _exp_l2p_volume_overwrite_schedule,
    _is_cl_array,
    _launch_2d,
    _require_pyopencl,
    exp_l2l_apply_wh_schedule,
    exp_octant_wh_backward_schedule,
)
from volumential.fmm.exp_m2l.plans import _HostTimingFuture
from volumential.fmm.exp_m2l.rsr import apply_exp_rsr_l2l_numpy
from volumential.fmm.native_driver import drive_native_fmm


if TYPE_CHECKING:
    import pyopencl.array


logger = logging.getLogger("volumential.fmm.exp_m2l")


def _refine_locals_impl(
    self,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    local_exps: list[Any],
) -> StageResult:
    """L2L: translate parent local expansions downward via octant
    Walsh--Hadamard.
    """
    _ = (
        level_start_target_or_target_parent_box_nrs,
        target_or_target_parent_boxes,
    )
    if self._use_native_c:
        from volumential.fmm._exp_m2l_native_c import (
            run_exp_l2l_native_c,
            run_exp_rsr_l2l_native_c,
        )

        t_s = time.perf_counter()
        for parent_lev in range(2, self.nlevels - 1):
            hplan = self._get_hierarchy_plan(parent_lev)
            if hplan is None:
                continue
            if hplan.use_rsr_m2m:
                self._solver_calls.run(
                    ("l2l", parent_lev),
                    run_exp_rsr_l2l_native_c,
                    self.queue,
                    hplan,
                    local_exps[parent_lev],
                    local_exps[hplan.child_level],
                    self._nc_scratch,
                )
            else:
                self._solver_calls.run(
                    ("l2l", parent_lev),
                    run_exp_l2l_native_c,
                    self.queue,
                    hplan,
                    self._wh_signs_host,
                    local_exps[parent_lev],
                    local_exps[hplan.child_level],
                    self._nc_scratch,
                )
        return local_exps, _HostTimingFuture(time.perf_counter() - t_s)

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    evt = t0
    spec_3 = (
        ("T_val", self.work_dtype),
        ("T_mat", self.work_dtype),
        ("T_out", self.work_dtype),
    )

    for parent_lev in range(2, self.nlevels - 1):
        hplan = self._get_hierarchy_plan(parent_lev)
        if hplan is None:
            continue
        loc_parent = local_exps[parent_lev]
        loc_child = local_exps[hplan.child_level]
        if hplan.use_rsr_m2m:
            assert hplan.rsr_ops is not None
            if hplan.rsr_ops.is_cyclic:
                from volumential.fmm._exp_m2l_native_c import (
                    run_exp_rsr_cyclic_l2l_opencl,
                )

                cl_evt = run_exp_rsr_cyclic_l2l_opencl(
                    self.queue,
                    hplan,
                    loc_parent,
                    loc_child,
                    wait_for=[evt],
                    allocator=self._mem_pool,
                )
                if cl_evt is not None:
                    evt = cl_evt
                    loc_child.add_event(evt)
                    continue
            cl.wait_for_events([evt])
            lp_h = np.ascontiguousarray(
                to_host(self.queue, loc_parent), dtype=self.work_dtype
            )
            lc_h = np.ascontiguousarray(
                to_host(self.queue, loc_child), dtype=self.work_dtype
            ).copy()
            if native_c_available():
                from volumential.fmm._exp_m2l_native_c import (
                    run_exp_rsr_l2l_native_c,
                )

                run_exp_rsr_l2l_native_c(
                    self.queue, hplan, lp_h, lc_h, self._nc_scratch
                )
            else:
                apply_exp_rsr_l2l_numpy(
                    hplan.rsr_ops,
                    lp_h,
                    np.asarray(to_host(self.queue, hplan.parent_local_ids_dev)),
                    np.asarray(
                        to_host(self.queue, hplan.active_child_parent_dev)
                    ),
                    np.asarray(to_host(self.queue, hplan.active_child_oct_dev)),
                    np.asarray(to_host(self.queue, hplan.active_child_dst_dev)),
                    lc_h,
                )
            loc_child.set(np.ascontiguousarray(lc_h), queue=self.queue)
            evt = cl.enqueue_marker(self.queue)
            loc_child.add_event(evt)
            continue
        wh_loc = cla.empty(
            self.queue,
            (hplan.n_parents, 8, self.n_sh),
            dtype=self.work_dtype,
            allocator=self._mem_pool,
        )
        evt = _launch_2d(
            exp_l2l_apply_wh_schedule,
            self.queue,
            self.config.transform,
            self.n_sh,
            hplan.n_parents,
            spec_3,
            {
                "loc_parent": loc_parent,
                "src_parent": hplan.parent_local_ids_dev,
                "t_l2l_val": hplan.t_l2l_val_dev,
                "t_l2l_row": hplan.t_l2l_row_dev,
                "wh_loc": wh_loc,
            },
            wait_for=[evt],
        )
        evt = _launch_2d(
            exp_octant_wh_backward_schedule,
            self.queue,
            self.config.transform,
            self.n_sh,
            hplan.n_active_children,
            spec_3,
            {
                "wh_loc": wh_loc,
                "wh_signs": self._wh_signs_dev,
                "child_parent_idx": hplan.active_child_parent_dev,
                "child_oct": hplan.active_child_oct_dev,
                "child_dst": hplan.active_child_dst_dev,
                "loc_child": loc_child,
            },
            wait_for=[evt],
        )
        loc_child.add_event(evt)
        del wh_loc

    self._mem_pool.free_held()
    return local_exps, SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )


def _eval_locals_impl(
    self,
    level_start_target_box_nrs: BoxIndexArray,
    target_boxes: BoxIndexArray,
    local_exps: list[pyopencl.array.Array],
) -> StageResult:
    """L2P: evaluate local expansions at leaf nodes (or fused into
    PDE-conforming).
    """
    if (
        self._pde_conforming_active()
        and self._pde_conforming_engine is not None
        and level_start_target_box_nrs
        is self.traversal.level_start_target_box_nrs
        and target_boxes is self.traversal.target_boxes
    ):
        return self._pde_conforming_engine.eval_locals(
            level_start_target_box_nrs,
            target_boxes,
            local_exps,
            out_pot=self._pde_accumulate_pot,
        )

    if self._use_native_c:
        from volumential.fmm._exp_m2l_native_c import run_exp_l2p_native_c

        t_s = time.perf_counter()
        pot_h = self._solver_calls.zeros(
            "pot far", (int(self.tree.ntargets),), self.dtype
        )
        lstarts = (
            self.traversal._structural_host["level_start_target_box_nrs"]
            if level_start_target_box_nrs
            is self.traversal.level_start_target_box_nrs
            else np.asarray(
                to_host(self.queue, level_start_target_box_nrs), dtype=np.int64
            )
        )
        tboxes = (
            self.traversal._structural_host["target_boxes"]
            if target_boxes is self.traversal.target_boxes
            else np.asarray(to_host(self.queue, target_boxes), dtype=np.int32)
        )
        for lev in range(self.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = tboxes[s0:s1]
            gidx_h, src_ids_h, _, l2p_h = (
                self._get_leaf_box_gather_and_mats_host(lev, lev_boxes)
            )
            run_exp_l2p_native_c(
                np.asarray(to_host(self.queue, local_exps[lev])),
                src_ids_h,
                l2p_h,
                gidx_h,
                pot_h,
                accumulate=False,
            )
        return obj_array_1d([pot_h]), _HostTimingFuture(
            time.perf_counter() - t_s
        )

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    pot_arr = cla.zeros(
        self.queue,
        (int(self.tree.ntargets),),
        dtype=self.dtype,
        allocator=self._mem_pool,
    )
    lstarts = np.asarray(
        to_host(self.queue, level_start_target_box_nrs), dtype=np.int64
    )
    tboxes = np.asarray(to_host(self.queue, target_boxes), dtype=np.int32)
    n_q = self.quad_order**3
    evt = t0

    for lev in range(self.nlevels):
        s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
        if s0 == s1:
            continue
        lev_boxes = tboxes[s0:s1]
        gidx_dev, src_ids_dev, _, l2p_mat_dev = (
            self._get_leaf_box_gather_and_mats(lev, lev_boxes)
        )
        evt = _launch_2d(
            _exp_l2p_volume_overwrite_schedule,
            self.queue,
            self.config.transform,
            n_q,
            int(lev_boxes.size),
            (
                ("T_val", self.work_dtype),
                ("T_mat", self.work_dtype),
                ("T_out", self.dtype),
            ),
            {
                "loc": local_exps[lev],
                "src_idx": src_ids_dev,
                "l2p_mat": l2p_mat_dev,
                "box_gidx": gidx_dev,
                "pot": pot_arr,
            },
            wait_for=[evt],
        )
        pot_arr.add_event(evt)

    return obj_array_1d([pot_arr]), SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )


def _solve_impl(
    self,
    src_weights: Any,
    src_func: Any = None,
    *,
    timing_data: dict | None = None,
    memory_stats: dict | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    check_finite: bool = False,
    canonical_src_weights: bool = False,
) -> FMMArray:
    """Execute a full volume FMM solve using Wave-9c native traversal and 6-dir
    ExpM2L.

    Zero ``boxtree.traversal``, zero :mod:`sumpy` far-field codegen, zero
    external Fortran ``fmmlib``/``fmm3d``. Reuses cached per-level 6-cone
    M2L plans and Wave-9d :math:`B_3` orbit-resident List 1 tables across
    warm solves.
    """
    if src_func is None:
        src_func = src_weights

    # For narrow-precision (FP32 / FP16) linear solves, rescale inputs whose
    # magnitude lies outside the safe normal exponent window so neither
    # far-field nor near-field stages underflow into subnormals or overflow.
    global_scale = 1.0
    if self.work_dtype == np.dtype(np.float32):
        from volumential._runtime.precision import compute_linear_rescale_factor

        def _as_host_list(val: Any) -> list[np.ndarray]:
            if isinstance(val, np.ndarray) and val.dtype == object:
                return [np.asarray(to_host(self.queue, x)) for x in val]
            if isinstance(val, (list, tuple)):
                return [np.asarray(to_host(self.queue, x)) for x in val]
            return [np.asarray(to_host(self.queue, val))]

        def _scale_field(val: Any, factor: float, *, divide: bool = False) -> Any:
            if isinstance(val, np.ndarray) and val.dtype == object:
                return obj_array_1d(
                    [_scale_field(x, factor, divide=divide) for x in val]
                )
            if isinstance(val, (list, tuple)):
                return type(val)(
                    _scale_field(x, factor, divide=divide) for x in val
                )
            is_dev = _is_cl_array(val)
            arr_h = np.asarray(to_host(self.queue, val) if is_dev else val)
            work_dt = (
                np.complex128
                if arr_h.dtype.kind == "c" or self.dtype.kind == "c"
                else np.float64
            )
            scaled = (
                arr_h.astype(work_dt, copy=False) / factor
                if divide
                else arr_h.astype(work_dt, copy=False) * factor
            )
            out_h = np.ascontiguousarray(scaled, dtype=self.dtype)
            if is_dev:
                _, cla = _require_pyopencl()
                return cla.to_device(self.queue, out_h)
            return out_h

        host_inputs = _as_host_list(src_weights)
        if src_func is not src_weights:
            host_inputs.extend(_as_host_list(src_func))
        global_scale = compute_linear_rescale_factor(host_inputs)
        if global_scale != 1.0:
            same_obj = src_func is src_weights
            src_weights = _scale_field(src_weights, global_scale, divide=True)
            src_func = (
                src_weights
                if same_obj
                else _scale_field(src_func, global_scale, divide=True)
            )

    # When running with cached per-level ExpM2L plans, avoid per-solve
    # ephemeral List-2 CSR rebuilds by invoking drive_native_fmm when
    # list1_only / explicit_csr or directly driving our cached stages.
    if list1_only or self.native_plan.resolved_mode == "explicit_csr":
        # Nothing is kept here, but a second thread has to wait.
        with self._solver_calls.solving(keep=False):
            out = drive_native_fmm(
                self.native_plan,
                self,
                src_weights,
                src_func,
                traversal_mode=self.native_plan.requested_mode,
                out_of_core=self.native_plan.out_of_core,
                timing_data=timing_data,
                memory_stats=memory_stats,
                reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials,
                list1_only=list1_only,
                exclude_list1=exclude_list1,
                check_finite=check_finite,
                canonical_src_weights=canonical_src_weights,
                transform=self.config.transform,
            )
        if global_scale != 1.0:
            out = _scale_field(out, global_scale)
        return out

    with self._solver_calls.solving(keep=not self.native_plan.out_of_core):
        result = self._solve_in_memory(
            src_weights,
            src_func,
            timing_data=timing_data,
            memory_stats=memory_stats,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            exclude_list1=exclude_list1,
            check_finite=check_finite,
            canonical_src_weights=canonical_src_weights,
        )
        out = self._solver_calls.release(result)
        if global_scale != 1.0:
            out = _scale_field(out, global_scale)
        return out


def _solve_in_memory_impl(
    self,
    src_weights: FMMArray,
    src_func: FMMArray,
    *,
    timing_data: dict[str, Any] | None,
    memory_stats: dict[str, Any] | None,
    reorder_sources: bool,
    reorder_potentials: bool,
    exclude_list1: bool,
    check_finite: bool,
    canonical_src_weights: bool,
) -> FMMArray:
    """Run the stages of :meth:`solve` in one pass."""
    # Fast zero-CSR native 6-stage pass reusing cached per-level ExpM2L plans!
    from volumential.fmm import driver as _fmm_driver
    from volumential.fmm.driver import (
        _add_obj_arrays,
        _consume_stage_zero,
        _normalize_source_fields,
    )
    from volumential.fmm.native_driver import (
        _execute_native_list1,
        _execute_native_list3,
        _execute_native_list4,
        _populate_memory_stats,
    )

    adapter = self.traversal
    recorder = _fmm_driver.TimingRecorder()
    sw = _normalize_source_fields(
        src_weights,
        self.dtype,
        expected_length=int(self.tree.nsources),
        field_name="src_weights",
    )
    sf = _normalize_source_fields(
        src_func,
        self.dtype,
        expected_length=int(self.tree.nsources),
        field_name="src_func",
    )
    if len(sw) != len(sf):
        raise ValueError(
            f"src_weights ({len(sw)} fields) and src_func ({len(sf)} fields) "
            "must have the same number of fields"
        )
    self.validate_source_fields(len(sw), list1_only=False)
    _, sw, sf, _ = self.prepare_driver_inputs(adapter, sw, sf, self.queue)
    if reorder_sources:
        for i in range(len(sw)):
            sw[i] = self.reorder_sources(sw[i])
            sf[i] = self.reorder_sources(sf[i])

    env_cf = os.environ.get("VOLUMENTIAL_CHECK_FINITE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    eff_check_finite = bool(check_finite) or env_cf

    with self.fmm_pass_context(
        direct_evaluation=False,
        list1_only=False,
        n_fields=len(sw),
        check_finite=eff_check_finite or bool(self.native_plan.out_of_core),
        canonical_src_weights=canonical_src_weights,
    ):
        mpole_exps, fut = self.form_multipoles(
            adapter.level_start_source_box_nrs, adapter.source_boxes, sw
        )
        recorder.add("form_multipoles", fut)

        mpole_exps, fut = self.coarsen_multipoles(
            adapter.level_start_source_parent_box_nrs,
            adapter.source_parent_boxes,
            mpole_exps,
        )
        recorder.add("coarsen_multipoles", fut)

        potentials, fut, _, ooc_stats = _execute_native_list1(
            self.native_plan,
            self,
            sf,
            actx=None,
            queue=self.queue,
            boxtree_style=False,
            check_finite=eff_check_finite,
            exclude_list1=exclude_list1,
            list1_only=False,
        )
        self.native_plan.last_ooc_stats = ooc_stats
        if fut is not None:
            recorder.add("eval_direct", fut)

        local_exps, fut = self.multipole_to_local(
            adapter.level_start_target_or_target_parent_box_nrs,
            adapter.target_or_target_parent_boxes,
            None,
            None,
            mpole_exps,
        )
        recorder.add("multipole_to_local", fut)

        if self._use_native_c:
            if not self._nc_l3_inputs_built:
                from volumential.fmm.native_driver import (
                    _build_list3_by_level_host,
                )

                l3_t, l3_s = self.native_plan.traversal_plan.query_list3_pairs(
                    queue=None
                )
                if l3_t.size > 0:
                    self._nc_l3_inputs_cache = _build_list3_by_level_host(
                        l3_t,
                        l3_s,
                        adapter._structural_host["target_boxes"],
                        self.geometry.box_levels,
                        self.geometry.n_boxes,
                        adapter.nlevels,
                    )
                else:
                    self._nc_l3_inputs_cache = None
                self._nc_l3_inputs_built = True
            if self._nc_l3_inputs_cache is not None:
                tb_h, inf_h = self._nc_l3_inputs_cache
                mpole_res, fut = self.eval_multipoles(tb_h, inf_h, mpole_exps)
            else:
                mpole_res, fut = None, None
                self._last_stage_zero = True
        else:
            mpole_res, fut, _ = _execute_native_list3(
                self.native_plan,
                self,
                mpole_exps,
                actx=None,
                boxtree_style=False,
            )
        del mpole_exps
        if fut is not None:
            recorder.add("eval_multipoles", fut)
        if not _consume_stage_zero(self) and mpole_res is not None:
            potentials = _add_obj_arrays(
                potentials,
                mpole_res,
                inplace=True,
                empty=self._solver_calls.empty,
            )
        del mpole_res

        if self._use_native_c:
            if not self._nc_l4_inputs_built:
                from volumential._runtime.traversal import _pairs_to_csr

                l4_t, l4_s = self.native_plan.traversal_plan.query_list4_pairs(
                    queue=None
                )
                if l4_t.size > 0:
                    totp_h = adapter._structural_host[
                        "target_or_target_parent_boxes"
                    ]
                    _, st_h, ls_h = _pairs_to_csr(totp_h, l4_t, l4_s)
                    self._nc_l4_inputs_cache = (st_h, ls_h)
                else:
                    self._nc_l4_inputs_cache = None
                self._nc_l4_inputs_built = True
            if self._nc_l4_inputs_cache is not None:
                st_h, ls_h = self._nc_l4_inputs_cache
                local_res, fut = self.form_locals(
                    adapter.level_start_target_or_target_parent_box_nrs,
                    adapter.target_or_target_parent_boxes,
                    st_h,
                    ls_h,
                    sw,
                )
            else:
                local_res, fut = None, None
                self._last_stage_zero = True
        else:
            local_res, fut, _ = _execute_native_list4(
                self.native_plan, self, sw, actx=None, boxtree_style=False
            )
        if fut is not None:
            recorder.add("form_locals", fut)
        if not _consume_stage_zero(self) and local_res is not None:
            for lev in range(self.nlevels):
                local_exps[lev] += local_res[lev]
        del local_res

        local_exps, fut = self.refine_locals(
            adapter.level_start_target_or_target_parent_box_nrs,
            adapter.target_or_target_parent_boxes,
            local_exps,
        )
        recorder.add("refine_locals", fut)

        acc_inplace = bool(self._pde_driver_pass_active)
        if acc_inplace:
            self._pde_accumulate_pot = potentials
        try:
            local_pot, fut = self.eval_locals(
                adapter.level_start_target_box_nrs,
                adapter.target_boxes,
                local_exps,
            )
        finally:
            if acc_inplace:
                self._pde_accumulate_pot = None
        del local_exps
        recorder.add("eval_locals", fut)
        if local_pot is not potentials:
            potentials = _add_obj_arrays(
                potentials,
                local_pot,
                inplace=True,
                empty=self._solver_calls.empty,
            )
        del local_pot

    result = (
        self.reorder_potentials(potentials) if reorder_potentials else potentials
    )
    result = self.finalize_potentials(result)
    if timing_data is not None:
        timing_data.update(recorder.summarize())
    if memory_stats is not None:
        _populate_memory_stats(memory_stats, self.native_plan)
        memory_stats["exp_m2l_mode_counts"] = self.mode_counts
        memory_stats["exp_m2l_avg_modes"] = self.avg_mode_count
        memory_stats["exp_m2l_order"] = self.order
        memory_stats["exp_m2l_m2m_mode"] = self.m2m_mode
        memory_stats["precision"] = self.precision_report.to_dict()
    return result
