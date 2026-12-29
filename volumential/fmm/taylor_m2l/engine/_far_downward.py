# SPDX-License-Identifier: MIT
"""Downward pass (L2L, L2P) and solve/batch orchestration for TaylorM2L."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    SumpyTimingFuture,
)
from volumential._runtime.native_c_backend import (
    native_c_available,
)
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.native_driver import (
    drive_native_fmm,
)
from volumential.fmm.taylor_m2l.engine._schedules import (
    _engine_to_host as to_host,
    _HostTimingFuture,
    _is_cl_array,
    _l2p_ow_sched,
    _require_pyopencl,
    _SplitComplexLevel,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_2d,
    taylor_l2l_apply_wh_schedule,
    taylor_octant_wh_backward_schedule,
)
from volumential.fmm.taylor_m2l.plans import (
    LevelHierarchyPlan,
)
from volumential.fmm.taylor_m2l.rsr_m2m import (
    apply_rsr_l2l_numpy,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _run_l2l_general_host_impl(
    self,
    hplan: LevelHierarchyPlan,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
) -> None:
    """Apply exact per-orthant general L2L on host arrays when mixed
    derivatives or convection break :math:`B_d` orthant parity."""
    t_by_oct = (
        hplan.t_l2l_by_oct_host
        if hplan.t_l2l_by_oct_host is not None
        else hplan.t_m2m_by_oct_host
    )
    assert (
        t_by_oct is not None
        and hplan.oct_parent_locs_host is not None
        and hplan.oct_child_locs_host is not None
    )
    for oct_id in range(self.n_orth):
        c_locs = hplan.oct_child_locs_host[oct_id]
        if c_locs.size == 0:
            continue
        p_locs = hplan.oct_parent_locs_host[oct_id]
        t_oct = t_by_oct[oct_id]
        loc_child[c_locs] += loc_parent[p_locs] @ t_oct


def _run_l2l_real_array_impl(
    self,
    hplan: LevelHierarchyPlan,
    loc_parent: pyopencl.array.Array,
    loc_child: pyopencl.array.Array,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply 8x octant Walsh--Hadamard (or general per-orthant / RSR) L2L to
    one real array pair."""
    cl, cla = _require_pyopencl()
    if hplan.use_rsr_m2m:
        from volumential.fmm.taylor_m2l._rsr_gpu import (
            can_run_rsr_cyclic_opencl,
            run_rsr_cyclic_l2l_opencl,
        )

        if can_run_rsr_cyclic_opencl(hplan.rsr_ops):
            return run_rsr_cyclic_l2l_opencl(
                self.queue, hplan, loc_parent, loc_child, wait_for=list(wait_for)
            )
        cl.wait_for_events(list(wait_for))
        lp_h = np.asarray(to_host(self.queue, loc_parent), dtype=self.work_dtype)
        lc_h = np.asarray(
            to_host(self.queue, loc_child), dtype=self.work_dtype
        ).copy()
        if native_c_available():
            from volumential.fmm.taylor_m2l._native_c import (
                run_taylor_rsr_l2l_native_c,
            )

            run_taylor_rsr_l2l_native_c(
                self.queue, hplan, lp_h, lc_h, self._nc_scratch
            )
        else:
            apply_rsr_l2l_numpy(
                hplan.rsr_ops,
                lp_h,
                np.asarray(to_host(self.queue, hplan.parent_local_ids_dev)),
                np.asarray(to_host(self.queue, hplan.active_child_parent_dev)),
                np.asarray(to_host(self.queue, hplan.active_child_oct_dev)),
                np.asarray(to_host(self.queue, hplan.active_child_dst_dev)),
                lc_h,
            )
        loc_child.set(np.ascontiguousarray(lc_h), queue=self.queue)
        return cl.enqueue_marker(self.queue)
    if hplan.use_general_m2m:
        cl.wait_for_events(list(wait_for))
        lp_h = np.asarray(to_host(self.queue, loc_parent), dtype=self.work_dtype)
        lc_h = np.asarray(
            to_host(self.queue, loc_child), dtype=self.work_dtype
        ).copy()
        self._run_l2l_general_host(hplan, lp_h, lc_h)
        loc_child.set(np.ascontiguousarray(lc_h), queue=self.queue)
        return cl.enqueue_marker(self.queue)
    dt = self.work_dtype
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    n_ch_m = int(loc_child.shape[1])
    wh_loc = cla.empty(
        self.queue,
        (hplan.n_parents, self.n_orth, n_ch_m),
        dtype=dt,
        allocator=self._mem_pool,
    )
    evt = launch_2d(
        taylor_l2l_apply_wh_schedule,
        self.queue,
        self.config.transform,
        n_ch_m,
        hplan.n_parents,
        spec_3,
        {
            "loc_parent": loc_parent,
            "src_parent": hplan.parent_local_ids_dev,
            "t_l2l_val": hplan.t_l2l_val_dev,
            "t_l2l_row": hplan.t_l2l_row_dev,
            "wh_loc": wh_loc,
        },
        wait_for=wait_for,
    )
    evt = launch_2d(
        taylor_octant_wh_backward_schedule,
        self.queue,
        self.config.transform,
        n_ch_m,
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
    return evt


def _refine_locals_impl(
    self,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    local_exps: Any,
) -> StageResult:
    """L2L: propagate parent local expansions downward via 8x Walsh--Hadamard
    butterfly.
    """
    _ = (
        level_start_target_or_target_parent_box_nrs,
        target_or_target_parent_boxes,
    )
    if self._use_native_c:
        from volumential.fmm.taylor_m2l._native_c import (
            run_taylor_l2l_native_c,
            run_taylor_rsr_l2l_native_c,
        )

        t_s = time.perf_counter()
        for parent_lev in range(2, self.nlevels - 1):
            hplan = self._get_hierarchy_plan(parent_lev)
            if hplan is None:
                continue
            if hplan.use_rsr_m2m:
                if self.is_complex:
                    run_taylor_rsr_l2l_native_c(
                        self.queue,
                        hplan,
                        cast(np.ndarray, local_exps[parent_lev].re),
                        cast(np.ndarray, local_exps[hplan.child_level].re),
                        self._nc_scratch,
                    )
                    run_taylor_rsr_l2l_native_c(
                        self.queue,
                        hplan,
                        cast(np.ndarray, local_exps[parent_lev].im),
                        cast(np.ndarray, local_exps[hplan.child_level].im),
                        self._nc_scratch,
                    )
                else:
                    self._run_native_c_stage(
                        "l2l",
                        parent_lev,
                        run_taylor_rsr_l2l_native_c,
                        self.queue,
                        hplan,
                        local_exps[parent_lev],
                        local_exps[hplan.child_level],
                        self._nc_scratch,
                    )
            elif hplan.use_general_m2m:
                if self.is_complex:
                    self._run_l2l_general_host(
                        hplan,
                        cast(np.ndarray, local_exps[parent_lev].re),
                        cast(np.ndarray, local_exps[hplan.child_level].re),
                    )
                    self._run_l2l_general_host(
                        hplan,
                        cast(np.ndarray, local_exps[parent_lev].im),
                        cast(np.ndarray, local_exps[hplan.child_level].im),
                    )
                else:
                    self._run_l2l_general_host(
                        hplan,
                        local_exps[parent_lev],
                        local_exps[hplan.child_level],
                    )
            elif self.is_complex:
                run_taylor_l2l_native_c(
                    self.queue,
                    hplan,
                    self._wh_signs_host,
                    cast(np.ndarray, local_exps[parent_lev].re),
                    cast(np.ndarray, local_exps[hplan.child_level].re),
                    self._nc_scratch,
                )
                run_taylor_l2l_native_c(
                    self.queue,
                    hplan,
                    self._wh_signs_host,
                    cast(np.ndarray, local_exps[parent_lev].im),
                    cast(np.ndarray, local_exps[hplan.child_level].im),
                    self._nc_scratch,
                )
            else:
                self._run_native_c_stage(
                    "l2l",
                    parent_lev,
                    run_taylor_l2l_native_c,
                    self.queue,
                    hplan,
                    self._wh_signs_host,
                    local_exps[parent_lev],
                    local_exps[hplan.child_level],
                    self._nc_scratch,
                )
        return local_exps, _HostTimingFuture(time.perf_counter() - t_s)

    cl, _ = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    evt = t0
    for parent_lev in range(2, self.nlevels - 1):
        hplan = self._get_hierarchy_plan(parent_lev)
        if hplan is None:
            continue
        if self.is_complex:
            evt = self._run_l2l_real_array(
                hplan,
                local_exps[parent_lev].re,
                local_exps[hplan.child_level].re,
                [evt],
            )
            evt = self._run_l2l_real_array(
                hplan,
                local_exps[parent_lev].im,
                local_exps[hplan.child_level].im,
                [evt],
            )
        else:
            evt = self._run_l2l_real_array(
                hplan,
                local_exps[parent_lev],
                local_exps[hplan.child_level],
                [evt],
            )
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
    local_exps: Any,
) -> StageResult:
    """L2P: evaluate Cartesian Taylor local expansions at all target leaves."""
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
        from volumential.fmm.taylor_m2l._native_c import run_taylor_l2p_native_c

        t_s = time.perf_counter()
        pot_re = self._pot_zeros("far re")
        pot_im = self._pot_zeros("far im") if self.is_complex else None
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
            gidx_h, dst_h, _, l2p_h = self._get_leaf_box_gather_and_mats_host(
                lev, lev_boxes
            )
            l2p_t = self._leaf_mat_transposed("l2p", lev, l2p_h)
            if self.is_complex:
                assert pot_im is not None
                lo_ch: _SplitComplexLevel = local_exps[lev]
                run_taylor_l2p_native_c(
                    cast(np.ndarray, lo_ch.re),
                    dst_h,
                    l2p_h,
                    gidx_h,
                    pot_re,
                    accumulate=False,
                    l2p_mat_t=l2p_t,
                    scratch_pool=self._nc_scratch,
                )
                run_taylor_l2p_native_c(
                    cast(np.ndarray, lo_ch.im),
                    dst_h,
                    l2p_h,
                    gidx_h,
                    pot_im,
                    accumulate=False,
                    l2p_mat_t=l2p_t,
                    scratch_pool=self._nc_scratch,
                )
            else:
                run_taylor_l2p_native_c(
                    local_exps[lev],
                    dst_h,
                    l2p_h,
                    gidx_h,
                    pot_re,
                    accumulate=False,
                    l2p_mat_t=l2p_t,
                    scratch_pool=self._nc_scratch,
                )
        if self.is_complex:
            assert pot_im is not None
            out_h = np.ascontiguousarray(
                pot_re.astype(np.float64) + 1j * pot_im.astype(np.float64),
                dtype=self.dtype,
            )
            return obj_array_1d([out_h]), _HostTimingFuture(
                time.perf_counter() - t_s
            )
        return obj_array_1d([pot_re]), _HostTimingFuture(
            time.perf_counter() - t_s
        )

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    n_q = self.quad_order**self.dim
    dt = self.work_dtype
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    pot_re = cla.zeros(
        self.queue,
        (int(self.tree.ntargets),),
        dtype=dt,
        allocator=self._mem_pool,
    )
    pot_im = (
        cla.zeros(
            self.queue,
            (int(self.tree.ntargets),),
            dtype=dt,
            allocator=self._mem_pool,
        )
        if self.is_complex
        else None
    )

    lstarts = np.asarray(
        to_host(self.queue, level_start_target_box_nrs), dtype=np.int64
    )
    tboxes = np.asarray(to_host(self.queue, target_boxes), dtype=np.int32)
    evt = t0

    for lev in range(self.nlevels):
        s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
        if s0 == s1:
            continue
        lev_boxes = tboxes[s0:s1]
        gidx_dev, dst_dev, _, l2p_mat_dev = self._get_leaf_box_gather_and_mats(
            lev, lev_boxes
        )
        if self.is_complex:
            assert pot_im is not None
            lo_c: _SplitComplexLevel = local_exps[lev]
            evt = launch_2d(
                _l2p_ow_sched,
                self.queue,
                self.config.transform,
                n_q,
                int(lev_boxes.size),
                spec_3,
                {
                    "loc": lo_c.re,
                    "src_idx": dst_dev,
                    "l2p_mat": l2p_mat_dev,
                    "box_gidx": gidx_dev,
                    "pot": pot_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _l2p_ow_sched,
                self.queue,
                self.config.transform,
                n_q,
                int(lev_boxes.size),
                spec_3,
                {
                    "loc": lo_c.im,
                    "src_idx": dst_dev,
                    "l2p_mat": l2p_mat_dev,
                    "box_gidx": gidx_dev,
                    "pot": pot_im,
                },
                wait_for=[evt],
            )
        else:
            evt = launch_2d(
                _l2p_ow_sched,
                self.queue,
                self.config.transform,
                n_q,
                int(lev_boxes.size),
                spec_3,
                {
                    "loc": local_exps[lev],
                    "src_idx": dst_dev,
                    "l2p_mat": l2p_mat_dev,
                    "box_gidx": gidx_dev,
                    "pot": pot_re,
                },
                wait_for=[evt],
            )

    if self.is_complex:
        assert pot_im is not None
        evt.wait()
        comb = np.asarray(
            to_host(self.queue, pot_re), dtype=np.float64
        ) + 1j * np.asarray(to_host(self.queue, pot_im), dtype=np.float64)
        pot_out = cla.to_device(
            self.queue, np.ascontiguousarray(comb, dtype=self.dtype)
        )
        del pot_re, pot_im
        return obj_array_1d([pot_out]), SumpyTimingFuture(
            self.queue, [], markers=(t0, cl.enqueue_marker(self.queue))
        )

    pot_re.add_event(evt)
    return obj_array_1d([pot_re]), SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )


def _solve_impl(
    self,
    src_weights: FMMArray,
    src_func: FMMArray,
    *,
    timing_data: dict[str, Any] | None = None,
    memory_stats: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    check_finite: bool = False,
    canonical_src_weights: bool = False,
) -> FMMArray:
    """Evaluate the 3D volume potential via Wave-9c native traversal + Wave-11
    Taylor M2L.
    """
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

    if list1_only or self.native_plan.out_of_core:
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

    with self._solver_calls.solving():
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
        check_finite=eff_check_finite,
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
        memory_stats["taylor_m2l"] = self.memory_metrics()
        memory_stats["precision"] = self.precision_report.to_dict()
    return result


def _solve_batch_impl(
    self,
    src_weights_batch: Any,
    src_func_batch: Any,
    *,
    rhs_axis: int = 0,
    timing_data: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    max_k_chunk: int | None = None,
) -> np.ndarray:
    """Evaluate ``K`` simultaneous RHS densities reusing M2L & List-1 tables.

    On ``backend="loopty-c"``, executes the dedicated batched AVX-512
    Native-C pipeline with trailing unit-stride batch axis ``(..., K)``
    and zero OpenCL launches. On ``backend="opencl"``, falls back cleanly
    to per-RHS :meth:`solve` calls.

    Parameters
    ----------
    src_weights_batch:
        Weighted source densities of shape ``(K, n_pts)`` (``rhs_axis=0``)
        or ``(n_pts, K)`` (``rhs_axis=-1``).
    src_func_batch:
        Unweighted source densities matching *src_weights_batch*.
    rhs_axis:
        Batch axis (``0`` for ``(K, n_pts)`` or ``-1`` for ``(n_pts, K)``).
    timing_data:
        Optional dictionary populated with stage timings in seconds.
    reorder_sources:
        Whether inputs are in user source order.
    reorder_potentials:
        Whether to reorder output potentials back to user target order.
    list1_only:
        If ``True``, evaluate only the List-1 near-field interaction.
    exclude_list1:
        If ``True``, evaluate only the far-field interaction.
    max_k_chunk:
        Optional cap on simultaneous RHS columns per Native-C pass.

    Returns
    -------
    numpy.ndarray
        Potentials matching the input batch shape and ``self.dtype``.
    """
    if self._use_native_c and not self.native_plan.out_of_core:
        from volumential.fmm.taylor_m2l._batch_native_c import (
            run_taylor_solve_batch_native_c,
        )

        with self._solver_calls.solving():
            return run_taylor_solve_batch_native_c(
                self,
                src_weights_batch,
                src_func_batch,
                rhs_axis=rhs_axis,
                timing_data=timing_data,
                reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials,
                list1_only=list1_only,
                exclude_list1=exclude_list1,
                max_k_chunk=max_k_chunk,
            )

    sw_h = np.asarray(to_host(self.queue, src_weights_batch))
    sf_h = np.asarray(to_host(self.queue, src_func_batch))
    if sw_h.ndim != 2 or sf_h.ndim != 2 or sw_h.shape != sf_h.shape:
        raise ValueError(
            "solve_batch expects 2D src_weights_batch and src_func_batch "
            f"of matching shape, got {sw_h.shape} and {sf_h.shape}"
        )
    if rhs_axis not in (0, -1, 1):
        raise ValueError(f"rhs_axis must be 0 or -1, got {rhs_axis!r}")
    trailing = rhs_axis != 0
    n_rhs = int(sw_h.shape[1] if trailing else sw_h.shape[0])
    n_pts = int(sw_h.shape[0] if trailing else sw_h.shape[1])
    out = np.empty(
        (n_pts, n_rhs) if trailing else (n_rhs, n_pts), dtype=self.dtype
    )
    stage_totals: dict[str, float] | None = (
        {} if timing_data is not None else None
    )
    for k_i in range(n_rhs):
        sw_k = np.ascontiguousarray(sw_h[:, k_i] if trailing else sw_h[k_i])
        sf_k = np.ascontiguousarray(sf_h[:, k_i] if trailing else sf_h[k_i])
        td_k: dict[str, Any] | None = {} if stage_totals is not None else None
        res_k = self.solve(
            sw_k,
            sf_k,
            timing_data=td_k,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            list1_only=list1_only,
            exclude_list1=exclude_list1,
        )
        val_k = (
            res_k[0]
            if isinstance(res_k, np.ndarray) and res_k.dtype == object
            else res_k
        )
        arr_k = np.asarray(to_host(self.queue, val_k), dtype=self.dtype)
        if trailing:
            out[:, k_i] = arr_k
        else:
            out[k_i, :] = arr_k
        if stage_totals is not None and td_k is not None:
            for st_name, st_val in td_k.items():
                if isinstance(st_val, dict) and "wall_elapsed" in st_val:
                    v = float(st_val["wall_elapsed"])
                elif isinstance(st_val, (int, float)):
                    v = float(st_val)
                else:
                    continue
                stage_totals[st_name] = stage_totals.get(st_name, 0.0) + v
    if timing_data is not None and stage_totals is not None:
        timing_data.update(stage_totals)
    return out


def _eval_batch_impl(
    self,
    src_weights_batch: Any,
    src_func_batch: Any,
    *,
    rhs_axis: int = 0,
    timing_data: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    max_k_chunk: int | None = None,
) -> np.ndarray:
    """Alias for :meth:`solve_batch`."""
    return self.solve_batch(
        src_weights_batch,
        src_func_batch,
        rhs_axis=rhs_axis,
        timing_data=timing_data,
        reorder_sources=reorder_sources,
        reorder_potentials=reorder_potentials,
        list1_only=list1_only,
        exclude_list1=exclude_list1,
        max_k_chunk=max_k_chunk,
    )
