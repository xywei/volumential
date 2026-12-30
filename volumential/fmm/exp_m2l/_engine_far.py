# SPDX-License-Identifier: MIT
"""Upward (P2M/M2M), List-1 direct, and 6-cone M2L helpers for ExpM2L."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import SumpyTimingFuture, collect_events, to_host
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._base import warn_missing_near_field
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.exp_m2l.kernels import (
    _exp_e2l_radial_acc_schedule,
    _exp_e2l_radial_overwrite_schedule,
    _exp_m2m_apply_wh_acc_schedule,
    _exp_wigner_rotate_acc_schedule,
    _exp_wigner_rotate_overwrite_schedule,
    _is_cl_array,
    _launch_2d,
    _require_pyopencl,
    _run_e2e_csr,
    exp_e2e_merge_schedule,
    exp_e2e_split_y_schedule,
    exp_e2e_split_z_schedule,
    exp_e2l_azimuthal_schedule,
    exp_m2e_azimuthal_schedule,
    exp_m2e_radial_schedule,
    exp_octant_wh_forward_schedule,
    exp_p2m_volume_schedule,
)
from volumential.fmm.exp_m2l.plans import _HostTimingFuture, _LevelM2LPlan
from volumential.fmm.exp_m2l.rsr import apply_exp_rsr_m2m_numpy
from volumential.tables.list1 import apply_list1_tables


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


logger = logging.getLogger("volumential.fmm.exp_m2l")


def _form_multipoles_impl(
    self,
    level_start_source_box_nrs: BoxIndexArray,
    source_boxes: BoxIndexArray,
    src_weights: FMMArray,
) -> StageResult:
    """P2M: form real spherical-harmonic multipoles at all source leaf levels."""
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
        from volumential.fmm._exp_m2l_native_c import (
            flush_fp32_subnormals_native_c,
            run_exp_p2m_native_c,
        )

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
        src_w0_h = np.asarray(to_host(self.queue, src_weights[0]))
        if (
            self.work_dtype == np.dtype(np.float32)
            and src_w0_h.size > 0
            and np.dtype(src_w0_h.dtype).itemsize > 4
        ):
            max_abs = float(np.max(np.abs(src_w0_h)))
            if not math.isfinite(max_abs) or max_abs > float(
                np.finfo(np.float32).max
            ):
                raise OverflowError(
                    "Source weights exceed float32 dynamic range before "
                    f"casting to {self.work_dtype} (max_abs={max_abs:.3e})"
                )
        src_w0_h = self._solver_calls.hold("weights", src_w0_h, self.work_dtype)
        if self.work_dtype == np.dtype(np.float32) and src_w0_h.size > 0:
            src_w0_h = flush_fp32_subnormals_native_c(
                src_w0_h,
                out=self._solver_calls.empty(
                    "weights ftz", src_w0_h.shape, np.float32
                ),
                thresh_buf=self._solver_calls.empty(
                    "weights ftz thresh", (1,), np.float32
                ),
            )
        for lev in range(self.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = sboxes[s0:s1]
            gidx_h, dst_h, p2m_h, _ = self._get_leaf_box_gather_and_mats_host(
                lev, lev_boxes
            )
            run_exp_p2m_native_c(src_w0_h, gidx_h, p2m_h, dst_h, mpoles[lev])
        return mpoles, _HostTimingFuture(time.perf_counter() - t_s)

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    mpoles = self.multipole_expansion_zeros()
    lstarts = np.asarray(
        to_host(self.queue, level_start_source_box_nrs), dtype=np.int64
    )
    sboxes = np.asarray(to_host(self.queue, source_boxes), dtype=np.int32)
    src_w0 = src_weights[0].with_queue(self.queue)
    if np.dtype(src_w0.dtype) != self.work_dtype:
        if (
            self.work_dtype == np.dtype(np.float32)
            and src_w0.size > 0
            and np.dtype(src_w0.dtype).itemsize > 4
        ):
            lo_v = float(
                np.asarray(
                    to_host(self.queue, cla.min(src_w0, queue=self.queue))
                ).item()
            )
            hi_v = float(
                np.asarray(
                    to_host(self.queue, cla.max(src_w0, queue=self.queue))
                ).item()
            )
            max_abs = max(abs(lo_v), abs(hi_v))
            if not math.isfinite(max_abs) or max_abs > float(
                np.finfo(np.float32).max
            ):
                raise OverflowError(
                    "Source weights exceed float32 dynamic range before "
                    f"casting to {self.work_dtype} (max_abs={max_abs:.3e})"
                )
        src_w0 = src_w0.astype(self.work_dtype, queue=self.queue)

    evt = t0
    for lev in range(self.nlevels):
        s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
        if s0 == s1:
            continue
        lev_boxes = sboxes[s0:s1]
        gidx_dev, dst_dev, p2m_mat_dev, _ = self._get_leaf_box_gather_and_mats(
            lev, lev_boxes
        )
        evt = _launch_2d(
            exp_p2m_volume_schedule,
            self.queue,
            self.config.transform,
            self.n_sh,
            int(lev_boxes.size),
            (
                ("T_val", self.work_dtype),
                ("T_mat", self.work_dtype),
                ("T_out", self.work_dtype),
            ),
            {
                "src_weights": src_w0,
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


def _coarsen_multipoles_impl(
    self,
    level_start_source_parent_box_nrs: BoxIndexArray,
    source_parent_boxes: BoxIndexArray,
    mpoles: list[Any],
) -> StageResult:
    """M2M: translate child multipoles via 8-point octant Walsh--Hadamard
    or :math:`O(p^3)` 4-diagonal Rotate--:math:`z`-Shift--Rotate."""
    _ = (level_start_source_parent_box_nrs, source_parent_boxes)
    if self._use_native_c:
        from volumential.fmm._exp_m2l_native_c import (
            run_exp_m2m_native_c,
            run_exp_rsr_m2m_native_c,
        )

        t_s = time.perf_counter()
        for parent_lev in range(self.nlevels - 2, 1, -1):
            hplan = self._get_hierarchy_plan(parent_lev)
            if hplan is None:
                continue
            if hplan.use_rsr_m2m:
                self._solver_calls.run(
                    ("m2m", parent_lev),
                    run_exp_rsr_m2m_native_c,
                    self.queue,
                    hplan,
                    mpoles[hplan.child_level],
                    mpoles[parent_lev],
                    self._nc_scratch,
                )
            else:
                self._solver_calls.run(
                    ("m2m", parent_lev),
                    run_exp_m2m_native_c,
                    self.queue,
                    hplan,
                    self._wh_signs_host,
                    self._par_xor_host,
                    mpoles[hplan.child_level],
                    mpoles[parent_lev],
                    self._nc_scratch,
                )
        return mpoles, _HostTimingFuture(time.perf_counter() - t_s)

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    evt = t0

    for parent_lev in range(self.nlevels - 2, 1, -1):
        hplan = self._get_hierarchy_plan(parent_lev)
        if hplan is None:
            continue
        mp_child = mpoles[hplan.child_level]
        mp_parent = mpoles[parent_lev]
        if hplan.use_rsr_m2m:
            assert hplan.rsr_ops is not None
            if hplan.rsr_ops.is_cyclic:
                from volumential.fmm._exp_m2l_native_c import (
                    run_exp_rsr_cyclic_m2m_opencl,
                )

                cl_evt = run_exp_rsr_cyclic_m2m_opencl(
                    self.queue,
                    hplan,
                    mp_child,
                    mp_parent,
                    wait_for=[evt],
                    allocator=self._mem_pool,
                )
                if cl_evt is not None:
                    evt = cl_evt
                    mp_parent.add_event(evt)
                    continue
            cl.wait_for_events([evt])
            mc_h = np.ascontiguousarray(
                to_host(self.queue, mp_child), dtype=self.work_dtype
            )
            mp_h = np.ascontiguousarray(
                to_host(self.queue, mp_parent), dtype=self.work_dtype
            ).copy()
            if native_c_available():
                from volumential.fmm._exp_m2l_native_c import (
                    run_exp_rsr_m2m_native_c,
                )

                run_exp_rsr_m2m_native_c(
                    self.queue, hplan, mc_h, mp_h, self._nc_scratch
                )
            else:
                apply_exp_rsr_m2m_numpy(
                    hplan.rsr_ops,
                    mc_h,
                    np.asarray(to_host(self.queue, hplan.child_ids_dev)),
                    np.asarray(to_host(self.queue, hplan.child_valid_dev)),
                    np.asarray(to_host(self.queue, hplan.parent_local_ids_dev)),
                    mp_h,
                )
            mp_parent.set(np.ascontiguousarray(mp_h), queue=self.queue)
            evt = cl.enqueue_marker(self.queue)
            mp_parent.add_event(evt)
            continue
        wh_buf = cla.empty(
            self.queue,
            (hplan.n_parents, 8, self.n_sh),
            dtype=self.work_dtype,
            allocator=self._mem_pool,
        )
        evt = _launch_2d(
            exp_octant_wh_forward_schedule,
            self.queue,
            self.config.transform,
            self.n_sh,
            hplan.n_parents,
            (
                ("T_val", self.work_dtype),
                ("T_mat", self.work_dtype),
                ("T_out", self.work_dtype),
            ),
            {
                "mpole_child": mp_child,
                "child_ids": hplan.child_ids_dev,
                "child_valid": hplan.child_valid_dev,
                "wh_signs": self._wh_signs_dev,
                "wh_buf": wh_buf,
            },
            wait_for=[evt],
        )
        evt = _launch_2d(
            _exp_m2m_apply_wh_acc_schedule,
            self.queue,
            self.config.transform,
            self.n_sh,
            hplan.n_parents,
            (
                ("T_val", self.work_dtype),
                ("T_mat", self.work_dtype),
                ("T_out", self.work_dtype),
            ),
            {
                "wh_buf": wh_buf,
                "t_m2m": hplan.t_m2m_dev,
                "par_xor": self._par_xor_dev,
                "dst_parent": hplan.parent_local_ids_dev,
                "mpole_parent": mp_parent,
            },
            wait_for=[evt],
        )
        mp_parent.add_event(evt)
        del wh_buf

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
    """List 1: evaluate near-field via PDE-conforming or table backend."""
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
    extra_l1 = self.list1_extra_kwargs or {}
    if (
        self._use_native_c
        and extra_l1.get("list1_backend", "auto") == "auto"
        and extra_l1.get("list1_transform", "auto") != "gpu"
    ):
        pot_host = np.zeros((int(self.tree.ntargets),), dtype=self.dtype)
        src_host = np.ascontiguousarray(
            to_host(self.queue, src_func), dtype=self.dtype
        )
        pot_host, _ = apply_list1_tables(
            self,
            queue=self.queue,
            tree=self.tree,
            out_pot=pot_host,
            out_kernel=self.kernel,
            near_field_tables=tables,
            list1_extra_kwargs=self.list1_extra_kwargs,
            table_root_extent=table_root_extent,
            table_starting_level=table_starting_level,
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_sources_starts,
            neighbor_source_boxes_lists=neighbor_sources_lists,
            mode_coefs=src_host,
        )
        return obj_array_1d([pot_host]), _HostTimingFuture(
            time.perf_counter() - t_host_start
        )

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


def _run_level_exp_m2l_impl(
    self,
    plan_lv: _LevelM2LPlan,
    mp_lev: pyopencl.array.Array,
    loc_lev: pyopencl.array.Array,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Execute ``M2E -> E2E (6 cones) -> E2L`` on one tree level."""
    cl, cla = _require_pyopencl()
    if plan_lv.n_total_pairs == 0 or plan_lv.n_src_lev == 0:
        return cl.enqueue_marker(self.queue, wait_for=list(wait_for) or None)

    queue = self.queue
    alloc = self._mem_pool
    tf = self.config.transform
    dt = self.work_dtype
    ops = plan_lv.ops
    n_b = plan_lv.n_src_lev
    n_sh = ops.n_sh
    n_ch = ops.n_ch
    n_lam = ops.n_lam
    inv_b = dt.type(1.0 / (4.0 * math.pi * ops.box_extent))
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))

    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)

    # Reusable per-axis-pair radial ring buffers
    c_pos = cla.empty(queue, (n_b, n_lam, n_ch), dtype=dt, allocator=alloc)
    c_neg = cla.empty(queue, (n_b, n_lam, n_ch), dtype=dt, allocator=alloc)
    d_pos = cla.empty(queue, (n_b, n_lam, n_ch), dtype=dt, allocator=alloc)
    d_neg = cla.empty(queue, (n_b, n_lam, n_ch), dtype=dt, allocator=alloc)
    rot_tmp = cla.empty(queue, (n_b, n_sh), dtype=dt, allocator=alloc)
    loc_rot = cla.empty(queue, (n_b, n_sh), dtype=dt, allocator=alloc)

    # Process the 3 axis pairs: ax=0 (±z), ax=1 (±y), ax=2 (±x)
    for ax in range(3):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        # Step 1a: Wigner rotate multipoles into axis-pair frame (no-op for ±z)
        if ax == 0:
            mp_frame = mp_lev
        else:
            w_fwd = ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev
            evt = _launch_2d(
                _exp_wigner_rotate_overwrite_schedule,
                queue,
                tf,
                n_sh,
                n_b,
                spec_3,
                {
                    "inp": mp_lev,
                    "w_val": w_fwd,
                    "w_col": ops.w_col_dev,
                    "out": rot_tmp,
                },
                wait_for=[evt],
            )
            mp_frame = rot_tmp

        # Step 1b: Factored radial M2E (computes BOTH +d and -d rings in one
        # pass!)
        evt = _launch_2d(
            exp_m2e_radial_schedule,
            queue,
            tf,
            n_ch,
            n_b,
            spec_3,
            {
                "mpole": mp_frame,
                "rad_even_val": ops.rad_even_val_dev,
                "rad_even_col": ops.rad_even_col_dev,
                "rad_odd_val": ops.rad_odd_val_dev,
                "rad_odd_col": ops.rad_odd_col_dev,
                "c_pos": c_pos,
                "c_neg": c_neg,
            },
            wait_for=[evt],
        )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        w_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        v_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        v_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)

        for cone_id, c_ring, d_ring, is_active in (
            (cone_pos, c_pos, d_pos, has_pos),
            (cone_neg, c_neg, d_neg, has_neg),
        ):
            if not is_active:
                d_ring.fill(0, queue=queue)
                evt = cl.enqueue_marker(
                    queue, wait_for=collect_events([evt], d_ring)
                )
                continue

            # Step 1c: Azimuthal M2E (even-k real, odd-k imag)
            evt = _launch_2d(
                exp_m2e_azimuthal_schedule,
                queue,
                tf,
                n_exp_ax,
                n_b,
                spec_3,
                {
                    "c_ring": c_ring,
                    "ring_of_mode": ops.ring_of_mode_dev[ax],
                    "ch_re_idx": ops.ch_re_idx_dev,
                    "ch_im_idx": ops.ch_im_idx_dev,
                    "az_re": ops.az_m2e_re_dev[ax],
                    "az_im": ops.az_m2e_im_dev[ax],
                    "w_re": w_re,
                    "w_im": w_im,
                },
                wait_for=[evt],
            )

            # Step 2: Diagonal E2E (CGR99 merge-shift on ±z / ±y, direct CSR on
            # ±x)
            ms_z = (
                plan_lv.merge_z_pos
                if cone_id == 0
                else (plan_lv.merge_z_neg if cone_id == 1 else None)
            )
            ms_y = (
                plan_lv.merge_y_pos
                if cone_id == 2
                else (plan_lv.merge_y_neg if cone_id == 3 else None)
            )

            if ms_z is not None:
                u_re = cla.empty(
                    queue,
                    (ms_z.n_src_slabs, n_exp_ax),
                    dtype=dt,
                    allocator=alloc,
                )
                u_im = cla.empty(
                    queue,
                    (ms_z.n_src_slabs, n_exp_ax),
                    dtype=dt,
                    allocator=alloc,
                )
                q_re = cla.empty(
                    queue,
                    (ms_z.n_tgt_slabs, n_exp_ax),
                    dtype=dt,
                    allocator=alloc,
                )
                q_im = cla.empty(
                    queue,
                    (ms_z.n_tgt_slabs, n_exp_ax),
                    dtype=dt,
                    allocator=alloc,
                )
                evt = _launch_2d(
                    exp_e2e_merge_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    ms_z.n_src_slabs,
                    spec_3,
                    {
                        "w_re": w_re,
                        "w_im": w_im,
                        "slab_children": ms_z.src_children_dev,
                        "slab_valid": ms_z.src_valid_dev,
                        "sh_re": ms_z.merge_re_dev,
                        "sh_im": ms_z.merge_im_dev,
                        "u_re": u_re,
                        "u_im": u_im,
                    },
                    wait_for=[evt],
                )
                evt = _run_e2e_csr(
                    queue,
                    u_re,
                    u_im,
                    ms_z.slab_phi_re_dev,
                    ms_z.slab_phi_im_dev,
                    ms_z.slab_starts_dev,
                    ms_z.slab_sbox_dev,
                    ms_z.slab_cid_dev,
                    q_re,
                    q_im,
                    use_fp16_storage=self._use_fp16_e2e,
                    transform=tf,
                    allocator=alloc,
                    wait_for=[evt],
                )
                evt = _launch_2d(
                    exp_e2e_split_z_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    n_b,
                    spec_3,
                    {
                        "q_re": q_re,
                        "q_im": q_im,
                        "tgt_slab0": ms_z.tgt_slab0_dev,
                        "tgt_slab1": ms_z.tgt_slab1_dev,
                        "tgt_has1": ms_z.tgt_has1_dev,
                        "tgt_use_decay0": ms_z.tgt_use_decay0_dev,
                        "tgt_xy_id": ms_z.tgt_xy_id_dev,
                        "decay_one": ms_z.decay_one_dev,
                        "xy_re": ms_z.split_xy_re_dev,
                        "xy_im": ms_z.split_xy_im_dev,
                        "v_re": v_re,
                        "v_im": v_im,
                    },
                    wait_for=[evt],
                )
                del u_re, u_im, q_re, q_im
            elif ms_y is not None:
                u_re = cla.empty(
                    queue,
                    (ms_y.n_src_slabs, n_exp_ax),
                    dtype=dt,
                    allocator=alloc,
                )
                u_im = cla.empty(
                    queue,
                    (ms_y.n_src_slabs, n_exp_ax),
                    dtype=dt,
                    allocator=alloc,
                )
                q_re = cla.empty(
                    queue,
                    (ms_y.n_tgt_slabs, n_exp_ax),
                    dtype=dt,
                    allocator=alloc,
                )
                q_im = cla.empty(
                    queue,
                    (ms_y.n_tgt_slabs, n_exp_ax),
                    dtype=dt,
                    allocator=alloc,
                )
                evt = _launch_2d(
                    exp_e2e_merge_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    ms_y.n_src_slabs,
                    spec_3,
                    {
                        "w_re": w_re,
                        "w_im": w_im,
                        "slab_children": ms_y.src_children_dev,
                        "slab_valid": ms_y.src_valid_dev,
                        "sh_re": ms_y.merge_re_dev,
                        "sh_im": ms_y.merge_im_dev,
                        "u_re": u_re,
                        "u_im": u_im,
                    },
                    wait_for=[evt],
                )
                evt = _run_e2e_csr(
                    queue,
                    u_re,
                    u_im,
                    ms_y.slab_phi_re_dev,
                    ms_y.slab_phi_im_dev,
                    ms_y.slab_starts_dev,
                    ms_y.slab_sbox_dev,
                    ms_y.slab_cid_dev,
                    q_re,
                    q_im,
                    use_fp16_storage=self._use_fp16_e2e,
                    transform=tf,
                    allocator=alloc,
                    wait_for=[evt],
                )
                evt = _launch_2d(
                    exp_e2e_split_y_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    n_b,
                    spec_3,
                    {
                        "q_re": q_re,
                        "q_im": q_im,
                        "tgt_slab": ms_y.tgt_slab_dev,
                        "tgt_x_id": ms_y.tgt_x_id_dev,
                        "x_re": ms_y.split_x_re_dev,
                        "x_im": ms_y.split_x_im_dev,
                        "v_re": v_re,
                        "v_im": v_im,
                    },
                    wait_for=[evt],
                )
                del u_re, u_im, q_re, q_im
            else:
                csr_c = plan_lv.direct_cones[cone_id]
                evt = _run_e2e_csr(
                    queue,
                    w_re,
                    w_im,
                    ops.shift_re_dev[cone_id],
                    ops.shift_im_dev[cone_id],
                    csr_c.starts_dev,
                    csr_c.sbox_dev,
                    csr_c.cid_dev,
                    v_re,
                    v_im,
                    use_fp16_storage=self._use_fp16_e2e,
                    transform=tf,
                    allocator=alloc,
                    wait_for=[evt],
                )

            # Step 3a: Adjoint azimuthal E2L
            evt = _launch_2d(
                exp_e2l_azimuthal_schedule,
                queue,
                tf,
                n_ch,
                n_b,
                spec_3,
                {
                    "v_re": v_re,
                    "v_im": v_im,
                    "ring_mode_idx": Rows(
                        ops.ring_mode_idx_dev[ax],
                        offsets=ops.ring_starts_dev[ax],
                    ),
                    "az_adj": ops.az_e2l_dev[ax],
                    "ch_is_imag": ops.ch_is_imag_dev,
                    "d_ring": d_ring,
                },
                wait_for=[evt],
            )

        del w_re, w_im, v_re, v_im

        # Step 3b: Paired radial E2L (+d and -d combined!) + inverse Wigner
        # rotation
        if ax == 0:
            evt = _launch_2d(
                _exp_e2l_radial_acc_schedule,
                queue,
                tf,
                n_sh,
                n_b,
                spec_3,
                {
                    "d_pos": d_pos,
                    "d_neg": d_neg,
                    "rad_adj": ops.rad_e2l_val_dev,
                    "sh_to_ch": ops.sh_to_ch_dev,
                    "sh_z_par": ops.sh_z_par_dev,
                    "inv_box_ext": inv_b,
                    "loc_out": loc_lev,
                },
                wait_for=[evt],
            )
        else:
            evt = _launch_2d(
                _exp_e2l_radial_overwrite_schedule,
                queue,
                tf,
                n_sh,
                n_b,
                spec_3,
                {
                    "d_pos": d_pos,
                    "d_neg": d_neg,
                    "rad_adj": ops.rad_e2l_val_dev,
                    "sh_to_ch": ops.sh_to_ch_dev,
                    "sh_z_par": ops.sh_z_par_dev,
                    "inv_box_ext": inv_b,
                    "loc_out": loc_rot,
                },
                wait_for=[evt],
            )
            w_inv = ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev
            evt = _launch_2d(
                _exp_wigner_rotate_acc_schedule,
                queue,
                tf,
                n_sh,
                n_b,
                spec_3,
                {
                    "inp": loc_rot,
                    "w_val": w_inv,
                    "w_col": ops.w_col_dev,
                    "out": loc_lev,
                },
                wait_for=[evt],
            )

    del c_pos, c_neg, d_pos, d_neg, rot_tmp, loc_rot
    loc_lev.add_event(evt)
    return evt


def _multipole_to_local_impl(
    self,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray,
    lists: BoxIndexArray,
    mpole_exps: list[Any],
) -> StageResult:
    """List 2 M2L: 6-directional ``M2E -> E2E -> E2L`` across levels."""
    _ = (target_or_target_parent_boxes, starts, lists)
    if self._use_native_c:
        from volumential.fmm._exp_m2l_native_c import run_exp_level_m2l_native_c

        t_s = time.perf_counter()
        local_exps = self._stage_level_zeros("local")
        lstarts = (
            self.traversal._structural_host[
                "level_start_target_or_target_parent_box_nrs"
            ]
            if level_start_target_or_target_parent_box_nrs
            is self.traversal.level_start_target_or_target_parent_box_nrs
            else np.asarray(
                to_host(self.queue, level_start_target_or_target_parent_box_nrs),
                dtype=np.int64,
            )
        )
        for lev in range(2, self.nlevels):
            if int(lstarts[lev + 1]) <= int(lstarts[lev]):
                continue
            plan_lv = self._get_m2l_level_plan(lev)
            self._solver_calls.run(
                ("m2l", lev),
                run_exp_level_m2l_native_c,
                self.queue,
                plan_lv,
                mpole_exps[lev],
                local_exps[lev],
                use_fp16_e2e=self._use_fp16_e2e,
                scratch_pool=self._nc_scratch,
            )
        return local_exps, _HostTimingFuture(time.perf_counter() - t_s)

    cl, _ = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    local_exps = self.local_expansion_zeros()
    lstarts = np.asarray(
        to_host(self.queue, level_start_target_or_target_parent_box_nrs),
        dtype=np.int64,
    )

    evt = t0
    for lev in range(2, self.nlevels):
        if int(lstarts[lev + 1]) <= int(lstarts[lev]):
            continue
        plan_lv = self._get_m2l_level_plan(lev)
        evt = self._run_level_exp_m2l(
            plan_lv, mpole_exps[lev], local_exps[lev], [evt]
        )

    self._mem_pool.free_held()
    return local_exps, SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )
