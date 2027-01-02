# SPDX-License-Identifier: MIT
"""Hierarchy (M2M/L2L) and 6-cone M2L drivers for ExpM2LFarFieldEngine."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import collect_events, to_host
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.driver import BoxIndexArray, StageResult
from volumential.fmm.exp_m2l import kernels as _k, rsr as _r
from volumential.fmm.exp_m2l.plans import _HostTimingFuture, _LevelM2LPlan
from volumential.fmm.taylor_m2l.engine._far_upward import (
    _eval_direct_impl,
    _form_multipoles_impl,
    _run_hier_real_array,
    _run_host_hier_fallback,
)
from volumential.fmm.taylor_m2l.engine._schedules import (
    _opencl_timing,
    _resolve_host_idx,
    _spec3,
)


def _enc() -> Any:
    from volumential.fmm import _exp_m2l_native_c as enc

    return enc


def _check_fp32_range(max_abs: float, work_dtype: np.dtype[Any]) -> None:
    if not math.isfinite(max_abs) or max_abs > float(np.finfo(np.float32).max):
        raise OverflowError(
            "Source weights exceed float32 dynamic range before "
            f"casting to {work_dtype} (max_abs={max_abs:.3e})"
        )


def _split_real_imag_host_impl(
    self: Any, arr: Any
) -> tuple[np.ndarray, np.ndarray | None]:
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


def _devs(obj: Any, *specs: str) -> dict[str, Any]:
    return {(p := s.split(":"))[0]: getattr(obj, f"{p[-1]}_dev") for s in specs}


def _run_hierarchy_stage(self: Any, exps: list[Any], *, upward: bool) -> StageResult:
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
    cl, _ = _k._require_pyopencl()
    q = self.queue
    t0 = evt = cl.enqueue_marker(q)
    for _, hp, src, dst in plans:
        if not hp.use_rsr_m2m:
            evt = _run_hier_real_array(self, hp, src, dst, [evt], upward=upward)
            continue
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
            def _rsr_h(s_h: np.ndarray, d_h: np.ndarray, _hp: Any = hp) -> None:
                if native_c_available():
                    enc = _enc()
                    (enc.run_exp_rsr_m2m_native_c if upward
                     else enc.run_exp_rsr_l2l_native_c)(
                         q, _hp, s_h, d_h, self._nc_scratch
                     )
                    return
                ks = (
                    ("child_ids_dev", "child_valid_dev", "parent_local_ids_dev")
                    if upward else (
                        "parent_local_ids_dev", "active_child_parent_dev",
                        "active_child_oct_dev", "active_child_dst_dev",
                    )
                )
                fn: Any = (
                    _r.apply_exp_rsr_m2m_numpy if upward
                    else _r.apply_exp_rsr_l2l_numpy
                )
                fn(_hp.rsr_ops, s_h, *(
                    np.asarray(to_host(q, getattr(_hp, k))) for k in ks
                ), d_h)

            evt = _run_host_hier_fallback(self, src, dst, [evt], _rsr_h)
        dst.add_event(evt)
    self._mem_pool.free_held()
    return exps, _opencl_timing(q, t0, evt)


def _coarsen_multipoles_impl(
    self: Any, _ls: BoxIndexArray, _bx: BoxIndexArray, mpoles: list[Any],
) -> StageResult:
    return _run_hierarchy_stage(self, mpoles, upward=True)


def _run_level_exp_m2l_impl(
    self: Any, plan_lv: _LevelM2LPlan, mp_lev: Any, loc_lev: Any,
    wait_for: Sequence[Any],
) -> Any:
    cl, cla = _k._require_pyopencl()
    if plan_lv.n_total_pairs == 0 or plan_lv.n_src_lev == 0:
        return cl.enqueue_marker(self.queue, wait_for=list(wait_for) or None)
    q, alloc, tf = self.queue, self._mem_pool, self.config.transform
    dt, ops, n_b = self.work_dtype, plan_lv.ops, plan_lv.n_src_lev
    n_sh, n_ch, n_lam = ops.n_sh, ops.n_ch, ops.n_lam
    inv_b, sp3 = dt.type(1.0 / (4.0 * math.pi * ops.box_extent)), _spec3(dt)
    evt = cl.enqueue_marker(q, wait_for=list(wait_for) or None)

    def _buf(sh: tuple[int, ...]) -> Any:
        return cla.empty(q, sh, dtype=dt, allocator=alloc)

    def _run(sc: Any, inn: int, args: dict[str, Any], out: int = n_b) -> None:
        nonlocal evt
        evt = _k._launch_2d(sc, q, tf, inn, out, sp3, args, wait_for=[evt])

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
                "w_col": ops.w_col_dev, "out": rot_tmp,
            })
            mp_f = rot_tmp
        _run(_k.exp_m2e_radial_schedule, n_ch, {
            "mpole": mp_f, "c_pos": c_pos, "c_neg": c_neg, **rad_d,
        })
        ne = ops.rule.mode_counts_by_axis[ax]
        w_re, w_im, v_re, v_im = (_buf((n_b, ne)) for _ in range(4))
        for cid, cr, dr, act in ((c_p, c_pos, d_pos, hp), (c_n, c_neg, d_neg, hn)):
            if not act:
                dr.fill(0, queue=q)
                evt = cl.enqueue_marker(q, wait_for=collect_events([evt], dr))
                continue
            _run(_k.exp_m2e_azimuthal_schedule, ne, {
                "c_ring": cr, "ring_of_mode": ops.ring_of_mode_dev[ax], **ch_d,
                "az_re": ops.az_m2e_re_dev[ax], "az_im": ops.az_m2e_im_dev[ax],
                "w_re": w_re, "w_im": w_im,
            })
            if (ms := ms_map[cid]) is not None:
                u_re, u_im = _buf((ms.n_src_slabs, ne)), _buf((ms.n_src_slabs, ne))
                q_re, q_im = _buf((ms.n_tgt_slabs, ne)), _buf((ms.n_tgt_slabs, ne))
                _run(_k.exp_e2e_merge_schedule, ne, {
                    "w_re": w_re, "w_im": w_im, "u_re": u_re, "u_im": u_im,
                    **_devs(
                        ms, "slab_children:src_children", "slab_valid:src_valid",
                        "sh_re:merge_re", "sh_im:merge_im",
                    ),
                }, ms.n_src_slabs)
                _e2e(
                    u_re, u_im, ms.slab_phi_re_dev, ms.slab_phi_im_dev,
                    ms.slab_starts_dev, ms.slab_sbox_dev, ms.slab_cid_dev,
                    q_re, q_im,
                )
                base = {"q_re": q_re, "q_im": q_im, "v_re": v_re, "v_im": v_im}
                sp = (
                    (_k.exp_e2e_split_z_schedule, {**base, **_devs(
                        ms, "tgt_slab0", "tgt_slab1", "tgt_has1", "tgt_use_decay0",
                        "tgt_xy_id", "decay_one", "xy_re:split_xy_re",
                        "xy_im:split_xy_im",
                    )}) if cid < 2 else (
                        _k.exp_e2e_split_y_schedule, {**base, **_devs(
                            ms, "tgt_slab", "tgt_x_id", "x_re:split_x_re",
                            "x_im:split_x_im",
                        )}
                    )
                )
                _run(sp[0], ne, sp[1])
            else:
                cc = dc[cid]
                _e2e(
                    w_re, w_im, ops.shift_re_dev[cid], ops.shift_im_dev[cid],
                    cc.starts_dev, cc.sbox_dev, cc.cid_dev, v_re, v_im,
                )
            _run(_k.exp_e2l_azimuthal_schedule, n_ch, {
                "v_re": v_re, "v_im": v_im, "az_adj": ops.az_e2l_dev[ax],
                "ring_mode_idx": Rows(
                    ops.ring_mode_idx_dev[ax], offsets=ops.ring_starts_dev[ax]
                ),
                "ch_is_imag": ops.ch_is_imag_dev, "d_ring": dr,
            })
        _run(
            _k._exp_e2l_radial_acc_schedule if ax == 0
            else _k._exp_e2l_radial_overwrite_schedule, n_sh, {
                "d_pos": d_pos, "d_neg": d_neg, "rad_adj": ops.rad_e2l_val_dev,
                **e2l_d, "inv_box_ext": inv_b,
                "loc_out": loc_lev if ax == 0 else loc_rot,
            },
        )
        if ax != 0:
            _run(_k._exp_wigner_rotate_acc_schedule, n_sh, {
                "inp": loc_rot, "w_val": ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev,
                "w_col": ops.w_col_dev, "out": loc_lev,
            })
    loc_lev.add_event(evt)
    return evt


def _multipole_to_local_impl(
    self: Any, ls_in: BoxIndexArray, _bx: BoxIndexArray, _st: BoxIndexArray,
    _lists: BoxIndexArray, mpole_exps: list[Any],
) -> StageResult:
    key = "level_start_target_or_target_parent_box_nrs"
    ls = _resolve_host_idx(
        self.queue, ls_in, getattr(self.traversal, key),
        self.traversal._structural_host[key], np.int64,
    )
    active = [lv for lv in range(2, self.nlevels) if int(ls[lv + 1]) > int(ls[lv])]
    if self._use_native_c:
        t_s, local_exps = time.perf_counter(), self._stage_level_zeros("local")
        for lv in active:
            self._solver_calls.run(
                ("m2l", lv), _enc().run_exp_level_m2l_native_c, self.queue,
                self._get_m2l_level_plan(lv), mpole_exps[lv], local_exps[lv],
                use_fp16_e2e=self._use_fp16_e2e, scratch_pool=self._nc_scratch,
            )
        return local_exps, _HostTimingFuture(time.perf_counter() - t_s)
    cl, _ = _k._require_pyopencl()
    t0 = evt = cl.enqueue_marker(self.queue)
    local_exps = self.local_expansion_zeros()
    for lv in active:
        evt = self._run_level_exp_m2l(
            self._get_m2l_level_plan(lv), mpole_exps[lv], local_exps[lv], [evt]
        )
    self._mem_pool.free_held()
    return local_exps, _opencl_timing(self.queue, t0, evt)


__all__ = [
    "_coarsen_multipoles_impl", "_eval_direct_impl", "_form_multipoles_impl",
    "_multipole_to_local_impl", "_run_level_exp_m2l_impl",
]
