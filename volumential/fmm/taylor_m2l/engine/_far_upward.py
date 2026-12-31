# SPDX-License-Identifier: MIT
"""Upward/leaf (P2M, M2M, L2P) and List-1 direct stages for TaylorM2L."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._base import warn_missing_near_field
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l.engine._schedules import (
    _combine_complex_pot,
    _complex_pairs,
    _engine_to_host as to_host,
    _HostTimingFuture,
    _is_cl_array,
    _iter_nonempty_levels,
    _l2p_ow_sched,
    _m2m_acc_sched,
    _opencl_timing,
    _require_pyopencl,
    _resolve_host_idx,
    _spec3,
)
from volumential.fmm.taylor_m2l.plans import LevelHierarchyPlan
from volumential.fmm.taylor_m2l.rsr_m2m import (
    apply_rsr_l2l_numpy,
    apply_rsr_m2m_numpy,
)
from volumential.tables.list1 import apply_list1_tables


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _run_host_hier_fallback(
    self: Any, src_dev: Any, dst_dev: Any, wait_for: Sequence[Any],
    host_fn: Callable[[np.ndarray, np.ndarray], None],
) -> Any:
    """Download *src_dev*/*dst_dev*, apply *host_fn*, and upload *dst_dev*."""
    cl, _ = _require_pyopencl()
    cl.wait_for_events(list(wait_for))
    s_h = np.asarray(to_host(self.queue, src_dev), dtype=self.work_dtype)
    d_h = np.asarray(to_host(self.queue, dst_dev), dtype=self.work_dtype).copy()
    host_fn(s_h, d_h)
    dst_dev.set(np.ascontiguousarray(d_h), queue=self.queue)
    return cl.enqueue_marker(self.queue)


def _run_hier_general_host(
    self: Any, hplan: LevelHierarchyPlan, src_h: np.ndarray, dst_h: np.ndarray, *,
    upward: bool,
) -> None:
    """Apply exact per-orthant general M2M or L2L on host arrays."""
    t_oct = (
        hplan.t_m2m_by_oct_host if upward
        else (
            hplan.t_l2l_by_oct_host if hplan.t_l2l_by_oct_host is not None
            else hplan.t_m2m_by_oct_host
        )
    )
    assert (
        t_oct is not None
        and hplan.oct_parent_locs_host is not None
        and hplan.oct_child_locs_host is not None
    )
    for oid in range(self.n_orth):
        pl, cl_i = hplan.oct_parent_locs_host[oid], hplan.oct_child_locs_host[oid]
        if upward and pl.size > 0:
            dst_h[pl] += src_h[cl_i] @ t_oct[oid].T
        elif not upward and cl_i.size > 0:
            dst_h[cl_i] += src_h[pl] @ t_oct[oid]


def _run_hier_real_array(
    self: Any, hplan: LevelHierarchyPlan, src_d: Any, dst_d: Any,
    wait_for: Sequence[Any], *, upward: bool,
) -> Any:
    """Apply 8x octant WH (or general / RSR) M2M or L2L on one real array pair."""
    if hplan.use_rsr_m2m:
        from volumential.fmm.taylor_m2l import _rsr_gpu as _rg

        if _rg.can_run_rsr_cyclic_opencl(hplan.rsr_ops):
            fn = (
                _rg.run_rsr_cyclic_m2m_opencl if upward
                else _rg.run_rsr_cyclic_l2l_opencl
            )
            return fn(self.queue, hplan, src_d, dst_d, wait_for=list(wait_for))

        def _rsr_host(s_h: np.ndarray, d_h: np.ndarray) -> None:
            if native_c_available():
                from volumential.fmm.taylor_m2l import _native_c as _nc

                fn_c = (
                    _nc.run_taylor_rsr_m2m_native_c if upward
                    else _nc.run_taylor_rsr_l2l_native_c
                )
                fn_c(self.queue, hplan, s_h, d_h, self._nc_scratch)
            elif upward:
                apply_rsr_m2m_numpy(
                    hplan.rsr_ops, s_h,
                    np.asarray(to_host(self.queue, hplan.child_ids_dev)),
                    np.asarray(to_host(self.queue, hplan.child_valid_dev)),
                    np.asarray(to_host(self.queue, hplan.parent_local_ids_dev)), d_h,
                )
            else:
                apply_rsr_l2l_numpy(
                    hplan.rsr_ops, s_h,
                    np.asarray(to_host(self.queue, hplan.parent_local_ids_dev)),
                    np.asarray(to_host(self.queue, hplan.active_child_parent_dev)),
                    np.asarray(to_host(self.queue, hplan.active_child_oct_dev)),
                    np.asarray(to_host(self.queue, hplan.active_child_dst_dev)), d_h,
                )

        return _run_host_hier_fallback(self, src_d, dst_d, wait_for, _rsr_host)
    if hplan.use_general_m2m:
        gen = self._run_m2m_general_host if upward else self._run_l2l_general_host
        return _run_host_hier_fallback(
            self, src_d, dst_d, wait_for, lambda s, d: gen(hplan, s, d)
        )

    _, cla = _require_pyopencl()
    q, tf, dt = self.queue, self.config.transform, self.work_dtype
    sp3 = _spec3(dt)
    n_ch = int(src_d.shape[1] if upward else dst_d.shape[1])
    wh = cla.empty(
        q, (hplan.n_parents, self.n_orth, n_ch), dtype=dt, allocator=self._mem_pool
    )
    if upward:
        px = (
            hplan.par_xor_dev if hplan.par_xor_dev is not None else self._par_xor_dev
        )
        evt = _tk.launch_2d(
            _tk.taylor_octant_wh_forward_schedule, q, tf, n_ch, hplan.n_parents, sp3,
            {"mpole_child": src_d, "child_ids": hplan.child_ids_dev,
             "child_valid": hplan.child_valid_dev, "wh_signs": self._wh_signs_dev,
             "wh_buf": wh},
            wait_for=wait_for,
        )
        evt = _tk.launch_2d(
            _m2m_acc_sched, q, tf, int(dst_d.shape[1]), hplan.n_parents, sp3,
            {"wh_buf": wh, "t_m2m": hplan.t_m2m_dev, "par_xor": px,
             "dst_parent": hplan.parent_local_ids_dev, "mpole_parent": dst_d},
            wait_for=[evt],
        )
    else:
        evt = _tk.launch_2d(
            _tk.taylor_l2l_apply_wh_schedule, q, tf, n_ch, hplan.n_parents, sp3,
            {"loc_parent": src_d, "src_parent": hplan.parent_local_ids_dev,
             "t_l2l_val": hplan.t_l2l_val_dev, "t_l2l_row": hplan.t_l2l_row_dev,
             "wh_loc": wh},
            wait_for=wait_for,
        )
        evt = _tk.launch_2d(
            _tk.taylor_octant_wh_backward_schedule, q, tf, n_ch,
            hplan.n_active_children, sp3,
            {"wh_loc": wh, "wh_signs": self._wh_signs_dev,
             "child_parent_idx": hplan.active_child_parent_dev,
             "child_oct": hplan.active_child_oct_dev,
             "child_dst": hplan.active_child_dst_dev, "loc_child": dst_d},
            wait_for=[evt],
        )
    dst_d.add_event(evt)
    del wh
    return evt


def _run_hierarchy_pass(self: Any, exps: Any, *, upward: bool) -> StageResult:
    """Shared M2M (upward) / L2L (downward) level loop for Native-C & OpenCL."""
    levels = (
        range(self.nlevels - 2, 1, -1) if upward else range(2, self.nlevels - 1)
    )
    if self._use_native_c:
        from volumential.fmm.taylor_m2l import _native_c as _nc

        t_s = time.perf_counter()
        rsr_fn = (
            _nc.run_taylor_rsr_m2m_native_c if upward
            else _nc.run_taylor_rsr_l2l_native_c
        )
        wh_fn = (
            _nc.run_taylor_m2m_native_c if upward else _nc.run_taylor_l2l_native_c
        )
        gen_fn = self._run_m2m_general_host if upward else self._run_l2l_general_host
        st_name = "m2m" if upward else "l2l"
        for plev in levels:
            if (hp := self._get_hierarchy_plan(plev)) is None:
                continue
            s_lv, d_lv = (hp.child_level, plev) if upward else (plev, hp.child_level)
            for s_a, d_a in _complex_pairs(exps[s_lv], exps[d_lv], self.is_complex):
                if hp.use_general_m2m:
                    gen_fn(hp, s_a, d_a)
                    continue
                if hp.use_rsr_m2m:
                    fn, args = rsr_fn, (self.queue, hp, s_a, d_a, self._nc_scratch)
                else:
                    fn = wh_fn
                    args = (
                        (self.queue, hp, self._wh_signs_host, self._par_xor_host,
                         s_a, d_a, self._nc_scratch)
                        if upward
                        else (self.queue, hp, self._wh_signs_host, s_a, d_a,
                              self._nc_scratch)
                    )
                if self.is_complex:
                    fn(*args)
                else:
                    self._run_native_c_stage(st_name, plev, fn, *args)
        return exps, _HostTimingFuture(time.perf_counter() - t_s)

    cl, _ = _require_pyopencl()
    t0 = evt = cl.enqueue_marker(self.queue)
    real_fn = self._run_m2m_real_array if upward else self._run_l2l_real_array
    for plev in levels:
        if (hp := self._get_hierarchy_plan(plev)) is None:
            continue
        s_lv, d_lv = (hp.child_level, plev) if upward else (plev, hp.child_level)
        for s_a, d_a in _complex_pairs(exps[s_lv], exps[d_lv], self.is_complex):
            evt = real_fn(hp, s_a, d_a, [evt])
    self._mem_pool.free_held()
    return exps, _opencl_timing(self.queue, t0, evt)


def _run_leaf_stage(
    self: Any, lstarts_in: BoxIndexArray, boxes_in: BoxIndexArray,
    payload: Any, *, is_p2m: bool,
) -> StageResult:
    """Shared P2M (``is_p2m=True``) and L2P (``is_p2m=False``) stage driver."""
    ks = (
        ("level_start_source_box_nrs", "source_boxes")
        if is_p2m else ("level_start_target_box_nrs", "target_boxes")
    )
    if is_p2m:
        self.validate_source_fields(len(payload), list1_only=False)
    if (
        self._pde_conforming_active()
        and self._pde_conforming_engine is not None
        and lstarts_in is getattr(self.traversal, ks[0])
        and boxes_in is getattr(self.traversal, ks[1])
    ):
        pe = self._pde_conforming_engine
        return (
            pe.form_multipoles(lstarts_in, boxes_in, payload) if is_p2m
            else pe.eval_locals(
                lstarts_in, boxes_in, payload, out_pot=self._pde_accumulate_pot
            )
        )

    nc, cplx = self._use_native_c, self.is_complex
    st = self.traversal._structural_host
    ls = _resolve_host_idx(
        self.queue, lstarts_in, getattr(self.traversal, ks[0]), st[ks[0]], np.int64
    )
    bx = _resolve_host_idx(
        self.queue, boxes_in, getattr(self.traversal, ks[1]), st[ks[1]], np.int32
    )
    if nc:
        from volumential.fmm.taylor_m2l import _native_c as _nc

        t_s = time.perf_counter()
        if is_p2m:
            mps = self._stage_level_zeros("mpole")
            sr, si = self._split_real_imag_host(payload[0])
        else:
            pr = self._pot_zeros("far re")
            pi = self._pot_zeros("far im") if cplx else None
        for lev, s0, s1 in _iter_nonempty_levels(ls, self.nlevels):
            gh, dh, p2m_h, l2p_h = self._get_leaf_box_gather_and_mats_host(
                lev, bx[s0:s1]
            )
            if is_p2m:
                pt = self._leaf_mat_transposed("p2m", lev, p2m_h)
                for sw_p, mp_p in (
                    ((sr, mps[lev].re), (si, mps[lev].im))
                    if cplx else ((sr, mps[lev]),)
                ):
                    _nc.run_taylor_p2m_native_c(
                        sw_p, gh, p2m_h, dh, mp_p,
                        p2m_mat_t=pt, scratch_pool=self._nc_scratch,
                    )
            else:
                lt = self._leaf_mat_transposed("l2p", lev, l2p_h)
                for lo_p, po_p in (
                    ((payload[lev].re, pr), (payload[lev].im, pi))
                    if cplx else ((payload[lev], pr),)
                ):
                    assert po_p is not None
                    _nc.run_taylor_l2p_native_c(
                        lo_p, dh, l2p_h, gh, po_p, accumulate=False,
                        l2p_mat_t=lt, scratch_pool=self._nc_scratch,
                    )
        fut = _HostTimingFuture(time.perf_counter() - t_s)
        if is_p2m:
            return mps, fut
        oh = (
            _combine_complex_pot(self.queue, pr, pi, self.dtype, on_device=False)
            if cplx and pi is not None else pr
        )
        return obj_array_1d([oh]), fut

    cl, cla = _require_pyopencl()
    q, tf, dt = self.queue, self.config.transform, self.work_dtype
    t0 = evt = cl.enqueue_marker(q)
    sp3 = _spec3(dt)
    if is_p2m:
        mps = self.multipole_expansion_zeros()
        sr, si = self._split_real_imag_dev(payload[0].with_queue(q))
    else:
        nt, n_q = (int(self.tree.ntargets),), self.quad_order**self.dim
        pr = cla.zeros(q, nt, dtype=dt, allocator=self._mem_pool)
        pi = cla.zeros(q, nt, dtype=dt, allocator=self._mem_pool) if cplx else None

    for lev, s0, s1 in _iter_nonempty_levels(ls, self.nlevels):
        lb = bx[s0:s1]
        gd, dd, p2m_d, l2p_d = self._get_leaf_box_gather_and_mats(lev, lb)
        if is_p2m:
            nm_l = self.n_modes_for_level(lev)
            for sw_p, mp_p in (
                ((sr, mps[lev].re), (si, mps[lev].im))
                if cplx else ((sr, mps[lev]),)
            ):
                evt = _tk.launch_2d(
                    _tk.taylor_p2m_volume_schedule, q, tf, nm_l, int(lb.size), sp3,
                    {"src_weights": sw_p, "box_gidx": gd, "p2m_mat": p2m_d,
                     "dst_idx": dd, "mpole": mp_p},
                    wait_for=[evt],
                )
                mp_p.add_event(evt)
        else:
            for lo_p, po_p in (
                ((payload[lev].re, pr), (payload[lev].im, pi))
                if cplx else ((payload[lev], pr),)
            ):
                evt = _tk.launch_2d(
                    _l2p_ow_sched, q, tf, n_q, int(lb.size), sp3,
                    {"loc": lo_p, "src_idx": dd, "l2p_mat": l2p_d,
                     "box_gidx": gd, "pot": po_p},
                    wait_for=[evt],
                )
    if is_p2m:
        return mps, _opencl_timing(q, t0, evt)
    if cplx:
        assert pi is not None
        evt.wait()
        pout = _combine_complex_pot(q, pr, pi, self.dtype, on_device=True)
        del pr, pi
        return obj_array_1d([pout]), _opencl_timing(q, t0, None)
    pr.add_event(evt)
    return obj_array_1d([pr]), _opencl_timing(q, t0, evt)


def _form_multipoles_impl(
    self: Any, level_start_source_box_nrs: BoxIndexArray,
    source_boxes: BoxIndexArray, src_weights: FMMArray,
) -> StageResult:
    """P2M: form PDE-compressed Cartesian Taylor multipoles at source leaves."""
    return _run_leaf_stage(
        self, level_start_source_box_nrs, source_boxes, src_weights, is_p2m=True
    )


def _run_m2m_general_host_impl(
    self: Any, hplan: LevelHierarchyPlan, mp_child: np.ndarray,
    mp_parent: np.ndarray,
) -> None:
    """Apply exact per-orthant general M2M on host arrays."""
    _run_hier_general_host(self, hplan, mp_child, mp_parent, upward=True)


def _run_m2m_real_array_impl(
    self: Any, hplan: LevelHierarchyPlan, mp_child: pyopencl.array.Array,
    mp_parent: pyopencl.array.Array, wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply 8x octant WH (or general / RSR) M2M to one real array pair."""
    return _run_hier_real_array(
        self, hplan, mp_child, mp_parent, wait_for, upward=True
    )


def _coarsen_multipoles_impl(
    self: Any, level_start_source_parent_box_nrs: BoxIndexArray,
    source_parent_boxes: BoxIndexArray, mpoles: Any,
) -> StageResult:
    """M2M: translate child multipoles upward via 8x Walsh--Hadamard butterfly."""
    _ = (level_start_source_parent_box_nrs, source_parent_boxes)
    return _run_hierarchy_pass(self, mpoles, upward=True)


def _eval_direct_impl(
    self: Any, target_boxes: BoxIndexArray, neighbor_sources_starts: BoxIndexArray,
    neighbor_sources_lists: BoxIndexArray, *args: Any,
) -> StageResult:
    """List 1: evaluate near-field via Wave-9d PDE-conforming or table backend."""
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

    tables = self.near_field_table[repr(self.kernel)]
    t_ext = tables[0].source_box_extent
    t_lev = int(np.round(np.log(self.tree.root_extent / t_ext) / np.log(2)))
    t_h0 = time.perf_counter() if self._use_native_c else 0.0
    extra_l1 = self.list1_extra_kwargs or {}
    if (
        self._use_native_c
        and extra_l1.get("list1_backend", "auto") == "auto"
        and extra_l1.get("list1_transform", "auto") != "gpu"
    ):
        pot_h = np.zeros((int(self.tree.ntargets),), dtype=self.dtype)
        src_h = np.ascontiguousarray(to_host(self.queue, src_func), dtype=self.dtype)
        pot_h, _ = apply_list1_tables(
            self, queue=self.queue, tree=self.tree, out_pot=pot_h,
            out_kernel=self.kernel, near_field_tables=tables,
            list1_extra_kwargs=self.list1_extra_kwargs,
            table_root_extent=t_ext, table_starting_level=t_lev,
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_sources_starts,
            neighbor_source_boxes_lists=neighbor_sources_lists,
            mode_coefs=src_h,
        )
        return obj_array_1d([pot_h]), _HostTimingFuture(time.perf_counter() - t_h0)
    cl, cla = _require_pyopencl()
    pot = cla.zeros(self.queue, (int(self.tree.ntargets),), dtype=self.dtype)
    t0 = cl.enqueue_marker(self.queue)
    sf_d = (
        src_func.with_queue(self.queue) if _is_cl_array(src_func)
        else cla.to_device(
            self.queue, np.ascontiguousarray(src_func, dtype=self.dtype)
        )
    )
    pot, evt = apply_list1_tables(
        self, queue=self.queue, tree=self.tree, out_pot=pot, out_kernel=self.kernel,
        near_field_tables=tables, list1_extra_kwargs=self.list1_extra_kwargs,
        table_root_extent=t_ext, table_starting_level=t_lev,
        target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_sources_starts,
        neighbor_source_boxes_lists=neighbor_sources_lists, mode_coefs=sf_d,
    )
    if self._use_native_c:
        evt.wait()
        return obj_array_1d([pot.get(queue=self.queue)]), _HostTimingFuture(
            time.perf_counter() - t_h0
        )
    return obj_array_1d([pot]), _opencl_timing(self.queue, t0, evt)
