# SPDX-License-Identifier: MIT
"""Upward pass (P2M, M2M) and List-1 direct evaluation for TaylorM2L."""

from __future__ import annotations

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
from volumential.fmm._base import warn_missing_near_field
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.taylor_m2l.engine._schedules import (
    _engine_to_host as to_host,
    _HostTimingFuture,
    _is_cl_array,
    _m2m_acc_sched,
    _require_pyopencl,
    _SplitComplexLevel,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_2d,
    taylor_octant_wh_forward_schedule,
    taylor_p2m_volume_schedule,
)
from volumential.fmm.taylor_m2l.plans import (
    LevelHierarchyPlan,
)
from volumential.fmm.taylor_m2l.rsr_m2m import (
    apply_rsr_m2m_numpy,
)
from volumential.tables.list1 import apply_list1_tables


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _form_multipoles_impl(
    self,
    level_start_source_box_nrs: BoxIndexArray,
    source_boxes: BoxIndexArray,
    src_weights: FMMArray,
) -> StageResult:
    """P2M: form PDE-compressed Cartesian Taylor multipoles at all source
    leaves."""
    self.validate_source_fields(len(src_weights), list1_only=False)
    if (
        self._pde_conforming_active()
        and self._pde_conforming_engine is not None
        and level_start_source_box_nrs
        is self.traversal.level_start_source_box_nrs
        and source_boxes is self.traversal.source_boxes
    ):
        return self._pde_conforming_engine.form_multipoles(
            level_start_source_box_nrs, source_boxes, src_weights
        )

    if self._use_native_c:
        from volumential.fmm.taylor_m2l._native_c import run_taylor_p2m_native_c

        t_s = time.perf_counter()
        mpoles = self._stage_level_zeros("mpole")
        lstarts = (
            self.traversal._structural_host["level_start_source_box_nrs"]
            if level_start_source_box_nrs
            is self.traversal.level_start_source_box_nrs
            else np.asarray(
                to_host(self.queue, level_start_source_box_nrs), dtype=np.int64
            )
        )
        sboxes = (
            self.traversal._structural_host["source_boxes"]
            if source_boxes is self.traversal.source_boxes
            else np.asarray(to_host(self.queue, source_boxes), dtype=np.int32)
        )
        sw_re, sw_im = self._split_real_imag_host(src_weights[0])
        for lev in range(self.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = sboxes[s0:s1]
            gidx_h, dst_h, p2m_h, _ = self._get_leaf_box_gather_and_mats_host(
                lev, lev_boxes
            )
            p2m_t = self._leaf_mat_transposed("p2m", lev, p2m_h)
            if self.is_complex:
                assert sw_im is not None
                mp_ch: _SplitComplexLevel = mpoles[lev]
                run_taylor_p2m_native_c(
                    sw_re,
                    gidx_h,
                    p2m_h,
                    dst_h,
                    cast(np.ndarray, mp_ch.re),
                    p2m_mat_t=p2m_t,
                    scratch_pool=self._nc_scratch,
                )
                run_taylor_p2m_native_c(
                    sw_im,
                    gidx_h,
                    p2m_h,
                    dst_h,
                    cast(np.ndarray, mp_ch.im),
                    p2m_mat_t=p2m_t,
                    scratch_pool=self._nc_scratch,
                )
            else:
                run_taylor_p2m_native_c(
                    sw_re,
                    gidx_h,
                    p2m_h,
                    dst_h,
                    mpoles[lev],
                    p2m_mat_t=p2m_t,
                    scratch_pool=self._nc_scratch,
                )
        return mpoles, _HostTimingFuture(time.perf_counter() - t_s)

    cl, _ = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    mpoles = self.multipole_expansion_zeros()
    lstarts = np.asarray(
        to_host(self.queue, level_start_source_box_nrs), dtype=np.int64
    )
    sboxes = np.asarray(to_host(self.queue, source_boxes), dtype=np.int32)
    sw_re, sw_im = self._split_real_imag_dev(
        src_weights[0].with_queue(self.queue)
    )
    spec_3 = (
        ("T_val", self.work_dtype),
        ("T_mat", self.work_dtype),
        ("T_out", self.work_dtype),
    )

    evt = t0
    for lev in range(self.nlevels):
        s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
        if s0 == s1:
            continue
        lev_boxes = sboxes[s0:s1]
        gidx_dev, dst_dev, p2m_mat_dev, _ = self._get_leaf_box_gather_and_mats(
            lev, lev_boxes
        )
        nm_lv = self.n_modes_for_level(lev)
        if self.is_complex:
            assert sw_im is not None
            mp_c: _SplitComplexLevel = mpoles[lev]
            evt = launch_2d(
                taylor_p2m_volume_schedule,
                self.queue,
                self.config.transform,
                nm_lv,
                int(lev_boxes.size),
                spec_3,
                {
                    "src_weights": sw_re,
                    "box_gidx": gidx_dev,
                    "p2m_mat": p2m_mat_dev,
                    "dst_idx": dst_dev,
                    "mpole": mp_c.re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                taylor_p2m_volume_schedule,
                self.queue,
                self.config.transform,
                nm_lv,
                int(lev_boxes.size),
                spec_3,
                {
                    "src_weights": sw_im,
                    "box_gidx": gidx_dev,
                    "p2m_mat": p2m_mat_dev,
                    "dst_idx": dst_dev,
                    "mpole": mp_c.im,
                },
                wait_for=[evt],
            )
            mp_c.re.add_event(evt)
            mp_c.im.add_event(evt)
        else:
            evt = launch_2d(
                taylor_p2m_volume_schedule,
                self.queue,
                self.config.transform,
                nm_lv,
                int(lev_boxes.size),
                spec_3,
                {
                    "src_weights": sw_re,
                    "box_gidx": gidx_dev,
                    "p2m_mat": p2m_mat_dev,
                    "dst_idx": dst_dev,
                    "mpole": mpoles[lev],
                },
                wait_for=[evt],
            )
            mpoles[lev].add_event(evt)

    return mpoles, SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )


def _run_m2m_general_host_impl(
    self,
    hplan: LevelHierarchyPlan,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
) -> None:
    """Apply exact per-orthant general M2M on host arrays when mixed
    derivatives or convection break :math:`B_d` orthant parity."""
    assert (
        hplan.t_m2m_by_oct_host is not None
        and hplan.oct_parent_locs_host is not None
        and hplan.oct_child_locs_host is not None
    )
    for oct_id in range(self.n_orth):
        p_locs = hplan.oct_parent_locs_host[oct_id]
        if p_locs.size == 0:
            continue
        c_locs = hplan.oct_child_locs_host[oct_id]
        t_oct = hplan.t_m2m_by_oct_host[oct_id]
        # p_locs has unique parent indices within a single orthant
        mp_parent[p_locs] += mp_child[c_locs] @ t_oct.T


def _run_m2m_real_array_impl(
    self,
    hplan: LevelHierarchyPlan,
    mp_child: pyopencl.array.Array,
    mp_parent: pyopencl.array.Array,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply 8x octant Walsh--Hadamard (or general per-orthant / RSR) M2M to
    one real array pair."""
    cl, cla = _require_pyopencl()
    if hplan.use_rsr_m2m:
        from volumential.fmm.taylor_m2l._rsr_gpu import (
            can_run_rsr_cyclic_opencl,
            run_rsr_cyclic_m2m_opencl,
        )

        if can_run_rsr_cyclic_opencl(hplan.rsr_ops):
            return run_rsr_cyclic_m2m_opencl(
                self.queue, hplan, mp_child, mp_parent, wait_for=list(wait_for)
            )
        cl.wait_for_events(list(wait_for))
        mc_h = np.asarray(to_host(self.queue, mp_child), dtype=self.work_dtype)
        mp_h = np.asarray(
            to_host(self.queue, mp_parent), dtype=self.work_dtype
        ).copy()
        if native_c_available():
            from volumential.fmm.taylor_m2l._native_c import (
                run_taylor_rsr_m2m_native_c,
            )

            run_taylor_rsr_m2m_native_c(
                self.queue, hplan, mc_h, mp_h, self._nc_scratch
            )
        else:
            apply_rsr_m2m_numpy(
                hplan.rsr_ops,
                mc_h,
                np.asarray(to_host(self.queue, hplan.child_ids_dev)),
                np.asarray(to_host(self.queue, hplan.child_valid_dev)),
                np.asarray(to_host(self.queue, hplan.parent_local_ids_dev)),
                mp_h,
            )
        mp_parent.set(np.ascontiguousarray(mp_h), queue=self.queue)
        return cl.enqueue_marker(self.queue)
    if hplan.use_general_m2m:
        cl.wait_for_events(list(wait_for))
        mc_h = np.asarray(to_host(self.queue, mp_child), dtype=self.work_dtype)
        mp_h = np.asarray(
            to_host(self.queue, mp_parent), dtype=self.work_dtype
        ).copy()
        self._run_m2m_general_host(hplan, mc_h, mp_h)
        mp_parent.set(np.ascontiguousarray(mp_h), queue=self.queue)
        return cl.enqueue_marker(self.queue)
    dt = self.work_dtype
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    n_ch_m = int(mp_child.shape[1])
    n_par_m = int(mp_parent.shape[1])
    par_xor_dev = (
        hplan.par_xor_dev if hplan.par_xor_dev is not None else self._par_xor_dev
    )
    wh_buf = cla.empty(
        self.queue,
        (hplan.n_parents, self.n_orth, n_ch_m),
        dtype=dt,
        allocator=self._mem_pool,
    )
    evt = launch_2d(
        taylor_octant_wh_forward_schedule,
        self.queue,
        self.config.transform,
        n_ch_m,
        hplan.n_parents,
        spec_3,
        {
            "mpole_child": mp_child,
            "child_ids": hplan.child_ids_dev,
            "child_valid": hplan.child_valid_dev,
            "wh_signs": self._wh_signs_dev,
            "wh_buf": wh_buf,
        },
        wait_for=wait_for,
    )
    evt = launch_2d(
        _m2m_acc_sched,
        self.queue,
        self.config.transform,
        n_par_m,
        hplan.n_parents,
        spec_3,
        {
            "wh_buf": wh_buf,
            "t_m2m": hplan.t_m2m_dev,
            "par_xor": par_xor_dev,
            "dst_parent": hplan.parent_local_ids_dev,
            "mpole_parent": mp_parent,
        },
        wait_for=[evt],
    )
    mp_parent.add_event(evt)
    del wh_buf
    return evt


def _coarsen_multipoles_impl(
    self,
    level_start_source_parent_box_nrs: BoxIndexArray,
    source_parent_boxes: BoxIndexArray,
    mpoles: Any,
) -> StageResult:
    """M2M: translate child multipoles upward via 8x octant Walsh--Hadamard
    butterfly.
    """
    _ = (level_start_source_parent_box_nrs, source_parent_boxes)
    if self._use_native_c:
        from volumential.fmm.taylor_m2l._native_c import (
            run_taylor_m2m_native_c,
            run_taylor_rsr_m2m_native_c,
        )

        t_s = time.perf_counter()
        for parent_lev in range(self.nlevels - 2, 1, -1):
            hplan = self._get_hierarchy_plan(parent_lev)
            if hplan is None:
                continue
            if hplan.use_rsr_m2m:
                if self.is_complex:
                    run_taylor_rsr_m2m_native_c(
                        self.queue,
                        hplan,
                        cast(np.ndarray, mpoles[hplan.child_level].re),
                        cast(np.ndarray, mpoles[parent_lev].re),
                        self._nc_scratch,
                    )
                    run_taylor_rsr_m2m_native_c(
                        self.queue,
                        hplan,
                        cast(np.ndarray, mpoles[hplan.child_level].im),
                        cast(np.ndarray, mpoles[parent_lev].im),
                        self._nc_scratch,
                    )
                else:
                    self._run_native_c_stage(
                        "m2m",
                        parent_lev,
                        run_taylor_rsr_m2m_native_c,
                        self.queue,
                        hplan,
                        mpoles[hplan.child_level],
                        mpoles[parent_lev],
                        self._nc_scratch,
                    )
            elif hplan.use_general_m2m:
                if self.is_complex:
                    self._run_m2m_general_host(
                        hplan,
                        cast(np.ndarray, mpoles[hplan.child_level].re),
                        cast(np.ndarray, mpoles[parent_lev].re),
                    )
                    self._run_m2m_general_host(
                        hplan,
                        cast(np.ndarray, mpoles[hplan.child_level].im),
                        cast(np.ndarray, mpoles[parent_lev].im),
                    )
                else:
                    self._run_m2m_general_host(
                        hplan, mpoles[hplan.child_level], mpoles[parent_lev]
                    )
            elif self.is_complex:
                run_taylor_m2m_native_c(
                    self.queue,
                    hplan,
                    self._wh_signs_host,
                    self._par_xor_host,
                    cast(np.ndarray, mpoles[hplan.child_level].re),
                    cast(np.ndarray, mpoles[parent_lev].re),
                    self._nc_scratch,
                )
                run_taylor_m2m_native_c(
                    self.queue,
                    hplan,
                    self._wh_signs_host,
                    self._par_xor_host,
                    cast(np.ndarray, mpoles[hplan.child_level].im),
                    cast(np.ndarray, mpoles[parent_lev].im),
                    self._nc_scratch,
                )
            else:
                self._run_native_c_stage(
                    "m2m",
                    parent_lev,
                    run_taylor_m2m_native_c,
                    self.queue,
                    hplan,
                    self._wh_signs_host,
                    self._par_xor_host,
                    mpoles[hplan.child_level],
                    mpoles[parent_lev],
                    self._nc_scratch,
                )
        return mpoles, _HostTimingFuture(time.perf_counter() - t_s)

    cl, _ = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    evt = t0
    for parent_lev in range(self.nlevels - 2, 1, -1):
        hplan = self._get_hierarchy_plan(parent_lev)
        if hplan is None:
            continue
        if self.is_complex:
            evt = self._run_m2m_real_array(
                hplan, mpoles[hplan.child_level].re, mpoles[parent_lev].re, [evt]
            )
            evt = self._run_m2m_real_array(
                hplan, mpoles[hplan.child_level].im, mpoles[parent_lev].im, [evt]
            )
        else:
            evt = self._run_m2m_real_array(
                hplan, mpoles[hplan.child_level], mpoles[parent_lev], [evt]
            )
    self._mem_pool.free_held()
    return mpoles, SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )


def _eval_direct_impl(
    self,
    target_boxes: BoxIndexArray,
    neighbor_sources_starts: BoxIndexArray,
    neighbor_sources_lists: BoxIndexArray,
    *args: Any,
) -> StageResult:
    """List 1: evaluate near-field via Wave-9d PDE-conforming or table
    backend."""
    src_func = args[0]
    if (
        self._pde_conforming_active()
        and self._pde_conforming_engine is not None
        and target_boxes is self.traversal.target_boxes
    ):
        return self._pde_conforming_engine.eval_direct(
            src_func, defer_decode=bool(self._pde_defer_list1_decode)
        )
    if not self._has_near_field:
        warn_missing_near_field(type(self).__name__)
        return self.output_zeros(), None

    knl_repr = repr(self.kernel)
    tables = self.near_field_table[knl_repr]
    table_root_extent = tables[0].source_box_extent
    table_starting_level = int(
        np.round(np.log(self.tree.root_extent / table_root_extent) / np.log(2))
    )
    t_host_start = time.perf_counter() if self._use_native_c else 0.0
    cl, cla = _require_pyopencl()
    pot_arr = cla.zeros(self.queue, (int(self.tree.ntargets),), dtype=self.dtype)
    t0 = cl.enqueue_marker(self.queue)
    src_func_dev = (
        src_func.with_queue(self.queue)
        if _is_cl_array(src_func)
        else cla.to_device(
            self.queue, np.ascontiguousarray(src_func, dtype=self.dtype)
        )
    )
    pot_arr, evt = apply_list1_tables(
        self,
        queue=self.queue,
        tree=self.tree,
        out_pot=pot_arr,
        out_kernel=self.kernel,
        near_field_tables=tables,
        list1_extra_kwargs=self.list1_extra_kwargs,
        table_root_extent=table_root_extent,
        table_starting_level=table_starting_level,
        target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_sources_starts,
        neighbor_source_boxes_lists=neighbor_sources_lists,
        mode_coefs=src_func_dev,
    )
    if self._use_native_c:
        evt.wait()
        pot_host = pot_arr.get(queue=self.queue)
        return obj_array_1d([pot_host]), _HostTimingFuture(
            time.perf_counter() - t_host_start
        )
    return obj_array_1d([pot_arr]), SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )
