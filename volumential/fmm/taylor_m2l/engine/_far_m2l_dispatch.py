# SPDX-License-Identifier: MIT
"""Universal SVD M2L stage and top-level M2L dispatch for TaylorM2LFarFieldEngine."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import (
    SumpyTimingFuture,
    collect_events,
)
from volumential.fmm.driver import BoxIndexArray, StageResult
from volumential.fmm.taylor_m2l.engine._schedules import (
    _dense_acc_sched,
    _dense_cplx_acc_sched,
    _dense_cplx_ow_sched,
    _dense_ow_sched,
    _engine_to_host as to_host,
    _HostTimingFuture,
    _require_pyopencl,
    _sparse_acc_sched,
    _sparse_ow_sched,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_2d,
    taylor_svd_m2l_complex_csr_schedule,
    taylor_svd_m2l_csr_schedule,
)
from volumential.fmm.taylor_m2l.plans import (
    LevelM2LPlan,
)


if TYPE_CHECKING:
    import pyopencl as cl


def _run_level_svd_m2l_impl(
    self,
    plan_lv: LevelM2LPlan,
    mp_lev: Any,
    loc_lev: Any,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Execute universal 6-cone SVD M2L (real or split-complex Helmholtz)."""
    cl, cla = _require_pyopencl()
    assert plan_lv.svd_ops is not None
    sdev = plan_lv.svd_ops
    queue = self.queue
    alloc = self._mem_pool
    tf = self.config.transform
    dt = self.work_dtype
    n_b = plan_lv.n_src_lev
    n_modes = (
        int(mp_lev.re.shape[1]) if self.is_complex else int(mp_lev.shape[1])
    )
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    one = dt.type(1.0)
    ext_sc = dt.type(sdev.extent_scale)
    is_cplx = self.is_complex

    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
    rot_re = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
    loc_rot_re = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
    if is_cplx:
        rot_im = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        loc_rot_im = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
    else:
        rot_im = loc_rot_im = None

    mp_re = mp_lev.re if is_cplx else mp_lev
    mp_im = mp_lev.im if is_cplx else None
    lo_re = loc_lev.re if is_cplx else loc_lev
    lo_im = loc_lev.im if is_cplx else None

    for ax in range(self.dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        # Step 1a: Exact Cartesian axis swap into axis-pair frame
        if ax == 0:
            mf_re, mf_im = mp_re, mp_im
        else:
            sw_v = sdev.swap_z2y_val_dev if ax == 1 else sdev.swap_z2x_val_dev
            sw_c = sdev.swap_z2y_col_dev if ax == 1 else sdev.swap_z2x_col_dev
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                tf,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": mp_re,
                    "w_val": sw_v,
                    "w_col": sw_c,
                    "scale": one,
                    "out": rot_re,
                },
                wait_for=[evt],
            )
            if is_cplx:
                assert mp_im is not None and rot_im is not None
                evt = launch_2d(
                    _sparse_ow_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": mp_im,
                        "w_val": sw_v,
                        "w_col": sw_c,
                        "scale": one,
                        "out": rot_im,
                    },
                    wait_for=[evt],
                )
            mf_re, mf_im = rot_re, rot_im

        cp_dev = sdev.cone_pair_dev[ax]
        rank = cp_dev.rank
        w_re = cla.empty(queue, (n_b, rank), dtype=dt, allocator=alloc)
        v_re = cla.empty(queue, (n_b, rank), dtype=dt, allocator=alloc)
        if is_cplx:
            w_im = cla.empty(queue, (n_b, rank), dtype=dt, allocator=alloc)
            v_im = cla.empty(queue, (n_b, rank), dtype=dt, allocator=alloc)
        else:
            w_im = v_im = None

        if ax > 0:
            loc_rot_re.fill(0, queue=queue)
            if is_cplx and loc_rot_im is not None:
                loc_rot_im.fill(0, queue=queue)
            evt = cl.enqueue_marker(
                queue,
                wait_for=collect_events(
                    [evt],
                    loc_rot_re,
                    *([loc_rot_im] if loc_rot_im is not None else ()),
                ),
            )

        dst_re = lo_re if ax == 0 else loc_rot_re
        dst_im = lo_im if ax == 0 else loc_rot_im

        for cone_id, is_pos, is_active in (
            (cone_pos, True, has_pos),
            (cone_neg, False, has_neg),
        ):
            if not is_active:
                continue
            csr_c = plan_lv.direct_cones[cone_id]
            assert (
                csr_c.pair_sbox_rows is not None
                and csr_c.pair_cid_rows is not None
            )
            vh_re = cp_dev.v_h_pos_re if is_pos else cp_dev.v_h_neg_re
            ut_re = cp_dev.u_t_pos_re if is_pos else cp_dev.u_t_neg_re

            if not is_cplx:
                # Project: W = V^H @ M
                evt = launch_2d(
                    _dense_ow_sched,
                    queue,
                    tf,
                    rank,
                    n_b,
                    spec_3,
                    {"inp": mf_re, "mat_t": vh_re, "scale": one, "out": w_re},
                    wait_for=[evt],
                )
                # M2L in compressed rank-r space (32 quadrant cores + parity
                # signs)
                evt = launch_2d(
                    taylor_svd_m2l_csr_schedule,
                    queue,
                    tf,
                    rank,
                    n_b,
                    spec_3,
                    {
                        "w_src": w_re,
                        "c_quad_t": cp_dev.c_quad_t_re,
                        "u_sx": cp_dev.u_sx_dev,
                        "u_sy": cp_dev.u_sy_dev,
                        "v_sx": cp_dev.v_sx_dev,
                        "v_sy": cp_dev.v_sy_dev,
                        "cid_qid": sdev.cid_qid_dev[cone_id],
                        "cid_fx": sdev.cid_fx_dev[cone_id],
                        "cid_fy": sdev.cid_fy_dev[cone_id],
                        "pair_sbox": csr_c.pair_sbox_rows,
                        "pair_cid": csr_c.pair_cid_rows,
                        "v_out": v_re,
                    },
                    wait_for=[evt],
                )
                # Lift: L += ext_scale * U @ V
                evt = launch_2d(
                    _dense_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": v_re,
                        "mat_t": ut_re,
                        "scale": ext_sc,
                        "out": dst_re,
                    },
                    wait_for=[evt],
                )
            else:
                vh_im = cp_dev.v_h_pos_im if is_pos else cp_dev.v_h_neg_im
                ut_im = cp_dev.u_t_pos_im if is_pos else cp_dev.u_t_neg_im
                assert (
                    mf_im is not None
                    and w_im is not None
                    and v_im is not None
                    and dst_im is not None
                    and vh_im is not None
                    and ut_im is not None
                    and cp_dev.c_quad_t_im is not None
                )
                evt = launch_2d(
                    _dense_cplx_ow_sched,
                    queue,
                    tf,
                    rank,
                    n_b,
                    spec_3,
                    {
                        "inp_re": mf_re,
                        "inp_im": mf_im,
                        "mat_re_t": vh_re,
                        "mat_im_t": vh_im,
                        "scale": one,
                        "out_re": w_re,
                        "out_im": w_im,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    taylor_svd_m2l_complex_csr_schedule,
                    queue,
                    tf,
                    rank,
                    n_b,
                    spec_3,
                    {
                        "w_re": w_re,
                        "w_im": w_im,
                        "c_re_t": cp_dev.c_quad_t_re,
                        "c_im_t": cp_dev.c_quad_t_im,
                        "u_sx": cp_dev.u_sx_dev,
                        "u_sy": cp_dev.u_sy_dev,
                        "v_sx": cp_dev.v_sx_dev,
                        "v_sy": cp_dev.v_sy_dev,
                        "cid_qid": sdev.cid_qid_dev[cone_id],
                        "cid_fx": sdev.cid_fx_dev[cone_id],
                        "cid_fy": sdev.cid_fy_dev[cone_id],
                        "pair_sbox": csr_c.pair_sbox_rows,
                        "pair_cid": csr_c.pair_cid_rows,
                        "v_re": v_re,
                        "v_im": v_im,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    _dense_cplx_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp_re": v_re,
                        "inp_im": v_im,
                        "mat_re_t": ut_re,
                        "mat_im_t": ut_im,
                        "scale": ext_sc,
                        "out_re": dst_re,
                        "out_im": dst_im,
                    },
                    wait_for=[evt],
                )

        del w_re, v_re
        if is_cplx:
            del w_im, v_im

        if ax > 0:
            sw_tv = (
                sdev.swap_y2z_t_val_dev if ax == 1 else sdev.swap_x2z_t_val_dev
            )
            sw_tc = (
                sdev.swap_y2z_t_col_dev if ax == 1 else sdev.swap_x2z_t_col_dev
            )
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                tf,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": loc_rot_re,
                    "w_val": sw_tv,
                    "w_col": sw_tc,
                    "scale": one,
                    "out": lo_re,
                },
                wait_for=[evt],
            )
            if is_cplx:
                assert loc_rot_im is not None and lo_im is not None
                evt = launch_2d(
                    _sparse_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": loc_rot_im,
                        "w_val": sw_tv,
                        "w_col": sw_tc,
                        "scale": one,
                        "out": lo_im,
                    },
                    wait_for=[evt],
                )

    del rot_re, loc_rot_re
    if is_cplx:
        del rot_im, loc_rot_im
        assert lo_im is not None
        lo_re.add_event(evt)
        lo_im.add_event(evt)
    else:
        lo_re.add_event(evt)
    return evt


def _multipole_to_local_impl(
    self,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray,
    lists: BoxIndexArray,
    mpole_exps: Any,
) -> StageResult:
    """List 2 M2L: 6-cone ``monomial_exp`` or ``svd`` across all active
    levels."""
    _ = (target_or_target_parent_boxes, starts, lists)
    if self._use_native_c:
        from volumential.fmm.taylor_m2l._native_c import (
            run_taylor_level_bessel_exp_m2l_native_c,
            run_taylor_level_monomial_exp_m2l_native_c,
            run_taylor_level_svd_m2l_native_c,
        )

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
            if not plan_lv.has_work:
                continue
            nm_lv = self.n_modes_for_level(lev)
            if plan_lv.bessel_ops is not None:
                self._run_native_c_stage(
                    "m2l",
                    lev,
                    run_taylor_level_bessel_exp_m2l_native_c,
                    self.queue,
                    plan_lv,
                    mpole_exps[lev],
                    local_exps[lev],
                    dim=self.dim,
                    n_modes=nm_lv,
                    use_fp16_e2e=self._use_fp16_e2e,
                    scratch_pool=self._nc_scratch,
                )
            elif self.m2l_mode == "monomial_exp":
                if self.is_complex:
                    from volumential.fmm.taylor_m2l._helmholtz_exp import (
                        run_helmholtz_prop_m2l_native_c,
                    )

                    mp_c = mpole_exps[lev]
                    lo_c = local_exps[lev]
                    run_taylor_level_monomial_exp_m2l_native_c(
                        self.queue,
                        plan_lv,
                        mp_c.re,
                        lo_c.re,
                        dim=self.dim,
                        n_modes=nm_lv,
                        use_fp16_e2e=self._use_fp16_e2e,
                        scratch_pool=self._nc_scratch,
                    )
                    run_taylor_level_monomial_exp_m2l_native_c(
                        self.queue,
                        plan_lv,
                        mp_c.im,
                        lo_c.im,
                        dim=self.dim,
                        n_modes=nm_lv,
                        use_fp16_e2e=self._use_fp16_e2e,
                        scratch_pool=self._nc_scratch,
                    )
                    run_helmholtz_prop_m2l_native_c(
                        self.queue,
                        plan_lv,
                        mp_c.re,
                        mp_c.im,
                        lo_c.re,
                        lo_c.im,
                        dim=self.dim,
                        n_modes=nm_lv,
                        scratch_pool=self._nc_scratch,
                    )
                else:
                    run_taylor_level_monomial_exp_m2l_native_c(
                        self.queue,
                        plan_lv,
                        mpole_exps[lev],
                        local_exps[lev],
                        dim=self.dim,
                        n_modes=nm_lv,
                        use_fp16_e2e=self._use_fp16_e2e,
                        scratch_pool=self._nc_scratch,
                    )
            else:
                run_taylor_level_svd_m2l_native_c(
                    self.queue,
                    plan_lv,
                    mpole_exps[lev],
                    local_exps[lev],
                    dim=self.dim,
                    n_modes=nm_lv,
                    is_complex=self.is_complex,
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
        if not plan_lv.has_work:
            continue
        if plan_lv.bessel_ops is not None:
            evt = self._run_level_bessel_exp_m2l(
                plan_lv, mpole_exps[lev], local_exps[lev], [evt]
            )
        elif self.m2l_mode == "monomial_exp":
            if self.is_complex:
                from volumential.fmm.taylor_m2l._helmholtz_exp import (
                    run_helmholtz_prop_m2l_opencl,
                )

                mp_c = mpole_exps[lev]
                lo_c = local_exps[lev]
                evt = self._run_level_monomial_exp_m2l(
                    plan_lv, mp_c.re, lo_c.re, [evt]
                )
                evt = self._run_level_monomial_exp_m2l(
                    plan_lv, mp_c.im, lo_c.im, [evt]
                )
                evt = run_helmholtz_prop_m2l_opencl(
                    self.queue,
                    plan_lv,
                    mp_c.re,
                    mp_c.im,
                    lo_c.re,
                    lo_c.im,
                    dim=self.dim,
                    n_modes=self.n_modes_for_level(lev),
                    work_dtype=self.work_dtype,
                    transform=self.config.transform,
                    allocator=self._mem_pool,
                    wait_for=[evt],
                )
            else:
                evt = self._run_level_monomial_exp_m2l(
                    plan_lv, mpole_exps[lev], local_exps[lev], [evt]
                )
        else:
            evt = self._run_level_svd_m2l(
                plan_lv, mpole_exps[lev], local_exps[lev], [evt]
            )

    self._mem_pool.free_held()
    return local_exps, SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )
