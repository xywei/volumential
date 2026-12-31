# SPDX-License-Identifier: MIT
"""Leaf (P2M/L2P), hierarchy (M2M/L2L), and 6-cone M2L drivers for ExpM2L."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from loopty import Rows

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import SumpyTimingFuture, collect_events, to_host
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.exp_m2l import kernels as _k, rsr as _r
from volumential.fmm.exp_m2l.plans import _HostTimingFuture, _LevelM2LPlan
from volumential.fmm.taylor_m2l.engine._far_upward import _eval_direct_impl


def _enc() -> Any:
    """Lazily import the Loopty Native-C ExpM2L backend module."""
    from volumential.fmm import _exp_m2l_native_c as enc
    return enc

def _check_fp32_range(max_abs: float, work_dtype: np.dtype[Any]) -> None:
    """Raise ``OverflowError`` if *max_abs* exceeds finite float32 range."""
    if not math.isfinite(max_abs) or max_abs > float(np.finfo(np.float32).max):
        raise OverflowError(
            "Source weights exceed float32 dynamic range before "
            f"casting to {work_dtype} (max_abs={max_abs:.3e})"
        )

def _split_real_imag_host_impl(
    self: Any, arr: Any
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return host weights cast to ``work_dtype`` with FP32 range/FTZ guards."""
    h, f32 = np.asarray(to_host(self.queue, arr)), np.dtype(np.float32)
    if self.work_dtype == f32 and h.size > 0 and np.dtype(h.dtype).itemsize > 4:
        _check_fp32_range(float(np.max(np.abs(h))), self.work_dtype)
    sc = self._solver_calls
    h = sc.hold("weights", h, self.work_dtype)
    if self.work_dtype == f32 and h.size > 0:
        h = _enc().flush_fp32_subnormals_native_c(
            h, out=sc.empty("weights ftz", h.shape, np.float32),
            thresh_buf=sc.empty("weights ftz thresh", (1,), np.float32),
        )
    return h, None

def _split_real_imag_dev_impl(self: Any, arr: Any) -> tuple[Any, Any | None]:
    """Return device weights cast to ``work_dtype`` with FP32 range guard."""
    _, cla = _k._require_pyopencl()
    q, f32 = self.queue, np.dtype(np.float32)
    dev = (
        arr.with_queue(q) if _k._is_cl_array(arr)
        else cla.to_device(q, np.asarray(arr))
    )
    if np.dtype(dev.dtype) != self.work_dtype:
        if (
            self.work_dtype == f32 and dev.size > 0
            and np.dtype(dev.dtype).itemsize > 4
        ):
            lo = float(np.asarray(to_host(q, cla.min(dev, queue=q))))
            hi = float(np.asarray(to_host(q, cla.max(dev, queue=q))))
            _check_fp32_range(max(abs(lo), abs(hi)), self.work_dtype)
        dev = dev.astype(self.work_dtype, queue=q)
    return dev, None

def _host_struct_or_read(self: Any, arr: Any, key: str, dtype: Any) -> np.ndarray:
    """Return cached structural host array if *arr* matches traversal, else copy."""
    if arr is getattr(self.traversal, key):
        return self.traversal._structural_host[key]
    return np.asarray(to_host(self.queue, arr), dtype=dtype)

def _spec_same(dt: np.dtype[Any]) -> tuple[tuple[str, np.dtype[Any]], ...]:
    """Return uniform ``(T_val, T_mat, T_out)`` specialization tuple."""
    return (("T_val", dt), ("T_mat", dt), ("T_out", dt))

def _devs(obj: Any, *specs: str) -> dict[str, Any]:
    """Collect ``{param: getattr(obj, f'{attr}_dev')}`` from ``'param[:attr]'``."""
    return {(p := s.split(":"))[0]: getattr(obj, f"{p[-1]}_dev") for s in specs}

def _run_leaf_stage(
    self: Any, lstarts_in: BoxIndexArray, boxes_in: BoxIndexArray,
    payload: Any, *, is_p2m: bool,
) -> StageResult:
    """Shared P2M (``is_p2m=True``) / L2P (``is_p2m=False``) leaf stage driver."""
    ks = (
        ("level_start_source_box_nrs", "source_boxes") if is_p2m
        else ("level_start_target_box_nrs", "target_boxes")
    )
    if is_p2m:
        self.validate_source_fields(len(payload), list1_only=False)
    eng = self._pde_conforming_engine
    if (
        self._pde_conforming_active() and eng is not None
        and lstarts_in is getattr(self.traversal, ks[0])
        and boxes_in is getattr(self.traversal, ks[1])
    ):
        if is_p2m:
            return eng.form_multipoles(lstarts_in, boxes_in, payload)
        return eng.eval_locals(
            lstarts_in, boxes_in, payload, out_pot=self._pde_accumulate_pot
        )
    ls = _host_struct_or_read(self, lstarts_in, ks[0], np.int64)
    bx = _host_struct_or_read(self, boxes_in, ks[1], np.int32)
    active = [
        (lv, bx[int(ls[lv]) : int(ls[lv + 1])])
        for lv in range(self.nlevels) if int(ls[lv]) < int(ls[lv + 1])
    ]
    if self._use_native_c:
        enc, t_s = _enc(), time.perf_counter()
        out: Any = (
            self._stage_level_zeros("mpole") if is_p2m else self._solver_calls.zeros(
                "pot far", (int(self.tree.ntargets),), self.dtype
            )
        )
        w0_h = self._split_real_imag_host(payload[0])[0] if is_p2m else None
        for lv, lb in active:
            gh, ih, p2m_h, l2p_h = self._get_leaf_box_gather_and_mats_host(lv, lb)
            if is_p2m:
                assert w0_h is not None
                enc.run_exp_p2m_native_c(w0_h, gh, p2m_h, ih, out[lv])
            else:
                enc.run_exp_l2p_native_c(
                    np.asarray(to_host(self.queue, payload[lv])),
                    ih, l2p_h, gh, out, accumulate=False,
                )
        res = out if is_p2m else obj_array_1d([out])
        return res, _HostTimingFuture(time.perf_counter() - t_s)
    cl, cla = _k._require_pyopencl()
    q, tf, dt = self.queue, self.config.transform, self.work_dtype
    t0 = evt = cl.enqueue_marker(q)
    if is_p2m:
        out, w0_d = self.multipole_expansion_zeros(), self._split_real_imag_dev(
            payload[0])[0]
        spec, inner, sched = _spec_same(dt), self.n_sh, _k.exp_p2m_volume_schedule
    else:
        nt = int(self.tree.ntargets)
        out = cla.zeros(q, (nt,), self.dtype, allocator=self._mem_pool)
        w0_d, spec = None, (("T_val", dt), ("T_mat", dt), ("T_out", self.dtype))
        inner, sched = self.quad_order**3, _k._exp_l2p_volume_overwrite_schedule
    for lv, lb in active:
        gd, id_, p2m_d, l2p_d = self._get_leaf_box_gather_and_mats(lv, lb)
        args = (
            {"src_weights": w0_d, "box_gidx": gd, "p2m_mat": p2m_d,
             "dst_idx": id_, "mpole": out[lv]} if is_p2m else
            {"loc": payload[lv], "src_idx": id_, "l2p_mat": l2p_d,
             "box_gidx": gd, "pot": out})
        evt = _k._launch_2d(
            sched, q, tf, inner, int(lb.size), spec, args, wait_for=[evt])
        if is_p2m:
            out[lv].add_event(evt)
    if not is_p2m:
        out.add_event(evt)
    return (out if is_p2m else obj_array_1d([out])), SumpyTimingFuture(
        q, [], markers=(t0, cl.enqueue_marker(q, wait_for=[evt])))

def _form_multipoles_impl(
    self: Any, level_start_source_box_nrs: BoxIndexArray,
    source_boxes: BoxIndexArray, src_weights: FMMArray,
) -> StageResult:
    """P2M: form real spherical-harmonic multipoles at all source leaf levels."""
    return _run_leaf_stage(
        self, level_start_source_box_nrs, source_boxes, src_weights, is_p2m=True
    )

def _run_rsr_host_fallback(
    self: Any, hp: Any, src: Any, dst: Any, *, upward: bool
) -> None:
    """Execute host RSR M2M/L2L fallback for OpenCL buffers."""
    q, dt = self.queue, self.work_dtype
    src_h = np.ascontiguousarray(to_host(q, src), dt)
    dst_h = np.ascontiguousarray(to_host(q, dst), dt).copy()
    if native_c_available():
        enc = _enc()
        (enc.run_exp_rsr_m2m_native_c if upward else enc.run_exp_rsr_l2l_native_c)(
            q, hp, src_h, dst_h, self._nc_scratch
        )
    else:
        ks = (
            ("child_ids_dev", "child_valid_dev", "parent_local_ids_dev") if upward
            else ("parent_local_ids_dev", "active_child_parent_dev",
                  "active_child_oct_dev", "active_child_dst_dev")
        )
        fn: Any = (
            _r.apply_exp_rsr_m2m_numpy if upward else _r.apply_exp_rsr_l2l_numpy
        )
        fn(hp.rsr_ops, src_h, *(np.asarray(to_host(q, getattr(hp, k))) for k in ks),
           dst_h)
    dst.set(np.ascontiguousarray(dst_h), queue=q)

def _run_hierarchy_stage(self: Any, exps: list[Any], *, upward: bool) -> StageResult:
    """Shared M2M (``upward=True``) / L2L (``upward=False``) stage driver."""
    levels = range(self.nlevels - 2, 1, -1) if upward else range(2, self.nlevels - 1)
    plans = [
        (pl, hp, exps[hp.child_level] if upward else exps[pl],
         exps[pl] if upward else exps[hp.child_level])
        for pl in levels if (hp := self._get_hierarchy_plan(pl)) is not None
    ]
    if self._use_native_c:
        enc, t_s = _enc(), time.perf_counter()
        rsr_nc = (
            enc.run_exp_rsr_m2m_native_c if upward else enc.run_exp_rsr_l2l_native_c
        )
        wh_nc = enc.run_exp_m2m_native_c if upward else enc.run_exp_l2l_native_c
        tag = "m2m" if upward else "l2l"
        wh_ex = (self._wh_signs_host, *((self._par_xor_host,) if upward else ()))
        for pl, hp, src, dst in plans:
            fn, ex = (rsr_nc, ()) if hp.use_rsr_m2m else (wh_nc, wh_ex)
            self._solver_calls.run(
                (tag, pl), fn, self.queue, hp, *ex, src, dst, self._nc_scratch
            )
        return exps, _HostTimingFuture(time.perf_counter() - t_s)
    cl, cla = _k._require_pyopencl()
    q, tf, dt = self.queue, self.config.transform, self.work_dtype
    t0 = evt = cl.enqueue_marker(q)
    spec_3 = _spec_same(dt)
    for _, hp, src, dst in plans:
        if hp.use_rsr_m2m:
            assert hp.rsr_ops is not None
            cl_e = None
            if hp.rsr_ops.is_cyclic:
                enc = _enc()
                cl_fn = (
                    enc.run_exp_rsr_cyclic_m2m_opencl if upward
                    else enc.run_exp_rsr_cyclic_l2l_opencl
                )
                cl_e = cl_fn(
                    q, hp, src, dst, wait_for=[evt], allocator=self._mem_pool
                )
            if cl_e is not None:
                evt = cl_e
            else:
                cl.wait_for_events([evt])
                _run_rsr_host_fallback(self, hp, src, dst, upward=upward)
                evt = cl.enqueue_marker(q)
            dst.add_event(evt)
            continue
        wh = cla.empty(
            q, (hp.n_parents, 8, self.n_sh), dtype=dt, allocator=self._mem_pool
        )
        steps = (
            ((_k.exp_octant_wh_forward_schedule, hp.n_parents, {
                "mpole_child": src, "wh_signs": self._wh_signs_dev, "wh_buf": wh,
                **_devs(hp, "child_ids", "child_valid")}),
             (_k._exp_m2m_apply_wh_acc_schedule, hp.n_parents, {
                "wh_buf": wh, "par_xor": self._par_xor_dev, "mpole_parent": dst,
                **_devs(hp, "t_m2m", "dst_parent:parent_local_ids")}))
            if upward else
            ((_k.exp_l2l_apply_wh_schedule, hp.n_parents, {
                "loc_parent": src, "wh_loc": wh, **_devs(
                    hp, "src_parent:parent_local_ids", "t_l2l_val", "t_l2l_row")}),
             (_k.exp_octant_wh_backward_schedule, hp.n_active_children, {
                "wh_loc": wh, "wh_signs": self._wh_signs_dev, "loc_child": dst,
                **_devs(hp, "child_parent_idx:active_child_parent",
                        "child_oct:active_child_oct",
                        "child_dst:active_child_dst")}))
        )
        for sched, n_out, args in steps:
            evt = _k._launch_2d(
                sched, q, tf, self.n_sh, n_out, spec_3, args, wait_for=[evt]
            )
        dst.add_event(evt)
        del wh
    self._mem_pool.free_held()
    return exps, SumpyTimingFuture(
        q, [], markers=(t0, cl.enqueue_marker(q, wait_for=[evt]))
    )

def _coarsen_multipoles_impl(
    self: Any, level_start_source_parent_box_nrs: BoxIndexArray,
    source_parent_boxes: BoxIndexArray, mpoles: list[Any],
) -> StageResult:
    """M2M: translate child multipoles via WH or 4-diagonal/cyclic RSR."""
    del level_start_source_parent_box_nrs, source_parent_boxes
    return _run_hierarchy_stage(self, mpoles, upward=True)

def _run_level_exp_m2l_impl(
    self: Any, plan_lv: _LevelM2LPlan, mp_lev: Any, loc_lev: Any,
    wait_for: Sequence[Any],
) -> Any:
    """Execute ``M2E -> E2E (6 cones) -> E2L`` on one tree level."""
    cl, cla = _k._require_pyopencl()
    if plan_lv.n_total_pairs == 0 or plan_lv.n_src_lev == 0:
        return cl.enqueue_marker(self.queue, wait_for=list(wait_for) or None)
    q, alloc, tf = self.queue, self._mem_pool, self.config.transform
    dt, ops, n_b = self.work_dtype, plan_lv.ops, plan_lv.n_src_lev
    n_sh, n_ch, n_lam = ops.n_sh, ops.n_ch, ops.n_lam
    inv_b, spec_3 = dt.type(1.0 / (4.0 * math.pi * ops.box_extent)), _spec_same(dt)
    evt = cl.enqueue_marker(q, wait_for=list(wait_for) or None)
    def _buf(shape: tuple[int, ...]) -> Any:
        return cla.empty(q, shape, dtype=dt, allocator=alloc)
    def _run(sched: Any, inner: int, args: dict[str, Any], outer: int = n_b) -> None:
        nonlocal evt
        evt = _k._launch_2d(sched, q, tf, inner, outer, spec_3, args, wait_for=[evt])
    def _e2e(*args: Any) -> None:
        nonlocal evt
        evt = _k._run_e2e_csr(
            q, *args, use_fp16_storage=self._use_fp16_e2e, transform=tf,
            allocator=alloc, wait_for=[evt],
        )
    c_pos, c_neg, d_pos, d_neg = (_buf((n_b, n_lam, n_ch)) for _ in range(4))
    rot_tmp, loc_rot = _buf((n_b, n_sh)), _buf((n_b, n_sh))
    ms_map = (
        plan_lv.merge_z_pos, plan_lv.merge_z_neg,
        plan_lv.merge_y_pos, plan_lv.merge_y_neg, None, None,
    )
    rad_d = _devs(ops, "rad_even_val", "rad_even_col", "rad_odd_val", "rad_odd_col")
    ch_d = _devs(ops, "ch_re_idx", "ch_im_idx")
    e2l_d = _devs(ops, "sh_to_ch", "sh_z_par")
    dc = plan_lv.direct_cones
    for ax in range(3):
        c_p, c_n = 2 * ax, 2 * ax + 1
        hp, hn = dc[c_p].n_pairs > 0, dc[c_n].n_pairs > 0
        if not hp and not hn:
            continue
        mp_f = mp_lev
        if ax != 0:
            _run(_k._exp_wigner_rotate_overwrite_schedule, n_sh, {
                "inp": mp_lev, "w_val": ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev,
                "w_col": ops.w_col_dev, "out": rot_tmp})
            mp_f = rot_tmp
        _run(_k.exp_m2e_radial_schedule, n_ch, {
            "mpole": mp_f, "c_pos": c_pos, "c_neg": c_neg, **rad_d})
        ne = ops.rule.mode_counts_by_axis[ax]
        w_re, w_im, v_re, v_im = (_buf((n_b, ne)) for _ in range(4))
        for cid, c_ring, d_ring, act in (
            (c_p, c_pos, d_pos, hp), (c_n, c_neg, d_neg, hn)
        ):
            if not act:
                d_ring.fill(0, queue=q)
                evt = cl.enqueue_marker(q, wait_for=collect_events([evt], d_ring))
                continue
            _run(_k.exp_m2e_azimuthal_schedule, ne, {
                "c_ring": c_ring, "ring_of_mode": ops.ring_of_mode_dev[ax], **ch_d,
                "az_re": ops.az_m2e_re_dev[ax], "az_im": ops.az_m2e_im_dev[ax],
                "w_re": w_re, "w_im": w_im})
            if (ms := ms_map[cid]) is not None:
                u_re, u_im = _buf((ms.n_src_slabs, ne)), _buf((ms.n_src_slabs, ne))
                q_re, q_im = _buf((ms.n_tgt_slabs, ne)), _buf((ms.n_tgt_slabs, ne))
                _run(_k.exp_e2e_merge_schedule, ne, {
                    "w_re": w_re, "w_im": w_im, "u_re": u_re, "u_im": u_im, **_devs(
                        ms, "slab_children:src_children", "slab_valid:src_valid",
                        "sh_re:merge_re", "sh_im:merge_im")}, ms.n_src_slabs)
                _e2e(u_re, u_im, ms.slab_phi_re_dev, ms.slab_phi_im_dev,
                     ms.slab_starts_dev, ms.slab_sbox_dev, ms.slab_cid_dev,
                     q_re, q_im)
                base = {"q_re": q_re, "q_im": q_im, "v_re": v_re, "v_im": v_im}
                sp = (
                    (_k.exp_e2e_split_z_schedule, {**base, **_devs(
                        ms, "tgt_slab0", "tgt_slab1", "tgt_has1", "tgt_use_decay0",
                        "tgt_xy_id", "decay_one", "xy_re:split_xy_re",
                        "xy_im:split_xy_im")}) if cid < 2 else (
                        _k.exp_e2e_split_y_schedule, {**base, **_devs(
                            ms, "tgt_slab", "tgt_x_id", "x_re:split_x_re",
                            "x_im:split_x_im")}))
                _run(sp[0], ne, sp[1])
                del u_re, u_im, q_re, q_im
            else:
                cc = dc[cid]
                _e2e(w_re, w_im, ops.shift_re_dev[cid], ops.shift_im_dev[cid],
                     cc.starts_dev, cc.sbox_dev, cc.cid_dev, v_re, v_im)
            _run(_k.exp_e2l_azimuthal_schedule, n_ch, {
                "v_re": v_re, "v_im": v_im, "az_adj": ops.az_e2l_dev[ax],
                "ring_mode_idx": Rows(
                    ops.ring_mode_idx_dev[ax], offsets=ops.ring_starts_dev[ax]),
                "ch_is_imag": ops.ch_is_imag_dev, "d_ring": d_ring})
        del w_re, w_im, v_re, v_im
        _run(_k._exp_e2l_radial_acc_schedule if ax == 0
             else _k._exp_e2l_radial_overwrite_schedule, n_sh, {
                 "d_pos": d_pos, "d_neg": d_neg, "rad_adj": ops.rad_e2l_val_dev,
                 **e2l_d, "inv_box_ext": inv_b,
                 "loc_out": loc_lev if ax == 0 else loc_rot})
        if ax != 0:
            _run(_k._exp_wigner_rotate_acc_schedule, n_sh, {
                "inp": loc_rot, "w_val": ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev,
                "w_col": ops.w_col_dev, "out": loc_lev})
    del c_pos, c_neg, d_pos, d_neg, rot_tmp, loc_rot
    loc_lev.add_event(evt)
    return evt

def _multipole_to_local_impl(
    self: Any, level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray, starts: BoxIndexArray,
    lists: BoxIndexArray, mpole_exps: list[Any],
) -> StageResult:
    """List 2 M2L: 6-directional ``M2E -> E2E -> E2L`` across levels."""
    del target_or_target_parent_boxes, starts, lists
    ls = _host_struct_or_read(
        self, level_start_target_or_target_parent_box_nrs,
        "level_start_target_or_target_parent_box_nrs", np.int64,
    )
    active = [lv for lv in range(2, self.nlevels) if int(ls[lv + 1]) > int(ls[lv])]
    if self._use_native_c:
        t_s, local_exps = time.perf_counter(), self._stage_level_zeros("local")
        for lv in active:
            self._solver_calls.run(
                ("m2l", lv), _enc().run_exp_level_m2l_native_c, self.queue,
                self._get_m2l_level_plan(lv), mpole_exps[lv], local_exps[lv],
                use_fp16_e2e=self._use_fp16_e2e, scratch_pool=self._nc_scratch)
        return local_exps, _HostTimingFuture(time.perf_counter() - t_s)
    cl, _ = _k._require_pyopencl()
    t0 = evt = cl.enqueue_marker(self.queue)
    local_exps = self.local_expansion_zeros()
    for lv in active:
        evt = self._run_level_exp_m2l(
            self._get_m2l_level_plan(lv), mpole_exps[lv], local_exps[lv], [evt])
    self._mem_pool.free_held()
    return local_exps, SumpyTimingFuture(
        self.queue, [], markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])))

__all__ = [
    "_coarsen_multipoles_impl", "_eval_direct_impl", "_form_multipoles_impl",
    "_multipole_to_local_impl", "_run_level_exp_m2l_impl",
]
