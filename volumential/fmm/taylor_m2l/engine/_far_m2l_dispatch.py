# SPDX-License-Identifier: MIT
"""Universal SVD M2L stage and top-level M2L dispatch for TaylorM2LFarFieldEngine."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import collect_events
from volumential.fmm.driver import BoxIndexArray, StageResult
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l.engine._schedules import (
    _complex_pairs,
    _dense_acc_sched,
    _dense_cplx_acc_sched,
    _dense_cplx_ow_sched,
    _dense_ow_sched,
    _HostTimingFuture,
    _opencl_timing,
    _require_pyopencl,
    _resolve_host_idx,
    _sparse_acc_sched,
    _sparse_ow_sched,
    _spec3,
)
from volumential.fmm.taylor_m2l.plans import LevelM2LPlan


if TYPE_CHECKING:
    import pyopencl as cl


def _run_level_svd_m2l_impl(
    self: Any, plan_lv: LevelM2LPlan, mp_lev: Any, loc_lev: Any,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Execute universal 6-cone SVD M2L (real or split-complex Helmholtz)."""
    cl, cla = _require_pyopencl()
    assert plan_lv.svd_ops is not None
    sdev = plan_lv.svd_ops
    q, alloc, tf = self.queue, self._mem_pool, self.config.transform
    dt = self.work_dtype
    nb, cplx = plan_lv.n_src_lev, self.is_complex
    n_modes = int(mp_lev.re.shape[1]) if cplx else int(mp_lev.shape[1])
    sp3, one, esc = _spec3(dt), dt.type(1.0), dt.type(sdev.extent_scale)

    def _mk(sh: tuple[int, ...]) -> Any:
        return cla.empty(q, sh, dtype=dt, allocator=alloc)

    def _dense(
        acc: bool, n_out: int, ir: Any, ii: Any, mr: Any, mi: Any,
        sc: Any, or_: Any, oi: Any, ev: Any,
    ) -> Any:
        if not cplx:
            return _tk.launch_2d(
                _dense_acc_sched if acc else _dense_ow_sched,
                q, tf, n_out, nb, sp3,
                {"inp": ir, "mat_t": mr, "scale": sc, "out": or_}, wait_for=[ev],
            )
        return _tk.launch_2d(
            _dense_cplx_acc_sched if acc else _dense_cplx_ow_sched,
            q, tf, n_out, nb, sp3,
            {"inp_re": ir, "inp_im": ii, "mat_re_t": mr, "mat_im_t": mi,
             "scale": sc, "out_re": or_, "out_im": oi},
            wait_for=[ev],
        )

    evt = cl.enqueue_marker(q, wait_for=list(wait_for) or None)
    rot_r, lrot_r = _mk((nb, n_modes)), _mk((nb, n_modes))
    rot_i = _mk((nb, n_modes)) if cplx else None
    lrot_i = _mk((nb, n_modes)) if cplx else None
    mp_r, mp_i = (mp_lev.re, mp_lev.im) if cplx else (mp_lev, None)
    lo_r, lo_i = (loc_lev.re, loc_lev.im) if cplx else (loc_lev, None)

    for ax in range(self.dim):
        cp, cn = 2 * ax, 2 * ax + 1
        hp = plan_lv.direct_cones[cp].n_pairs > 0
        hn = plan_lv.direct_cones[cn].n_pairs > 0
        if not hp and not hn:
            continue
        if ax == 0:
            mf_r, mf_i, dst_r, dst_i = mp_r, mp_i, lo_r, lo_i
        else:
            sv = sdev.swap_z2y_val_dev if ax == 1 else sdev.swap_z2x_val_dev
            sc = sdev.swap_z2y_col_dev if ax == 1 else sdev.swap_z2x_col_dev
            for sa, da in ((mp_r, rot_r), *([(mp_i, rot_i)] if cplx else [])):
                evt = _tk.launch_2d(
                    _sparse_ow_sched, q, tf, n_modes, nb, sp3,
                    {"inp": sa, "w_val": sv, "w_col": sc, "scale": one, "out": da},
                    wait_for=[evt],
                )
            lrot_r.fill(0, queue=q)
            if lrot_i is not None:
                lrot_i.fill(0, queue=q)
            wf = collect_events(
                [evt], lrot_r, *([lrot_i] if lrot_i is not None else ())
            )
            evt = cl.enqueue_marker(q, wait_for=wf)
            mf_r, mf_i, dst_r, dst_i = rot_r, rot_i, lrot_r, lrot_i

        cpd = sdev.cone_pair_dev[ax]
        rk = cpd.rank
        w_r, v_r = _mk((nb, rk)), _mk((nb, rk))
        w_i, v_i = (_mk((nb, rk)), _mk((nb, rk))) if cplx else (None, None)

        for cid, pos, act in ((cp, True, hp), (cn, False, hn)):
            if not act:
                continue
            csr = plan_lv.direct_cones[cid]
            vhr = cpd.v_h_pos_re if pos else cpd.v_h_neg_re
            vhi = (cpd.v_h_pos_im if pos else cpd.v_h_neg_im) if cplx else None
            utr = cpd.u_t_pos_re if pos else cpd.u_t_neg_re
            uti = (cpd.u_t_pos_im if pos else cpd.u_t_neg_im) if cplx else None
            evt = _dense(False, rk, mf_r, mf_i, vhr, vhi, one, w_r, w_i, evt)
            cmn = {
                "u_sx": cpd.u_sx_dev, "u_sy": cpd.u_sy_dev,
                "v_sx": cpd.v_sx_dev, "v_sy": cpd.v_sy_dev,
                "cid_qid": sdev.cid_qid_dev[cid], "cid_fx": sdev.cid_fx_dev[cid],
                "cid_fy": sdev.cid_fy_dev[cid], "pair_sbox": csr.pair_sbox_rows,
                "pair_cid": csr.pair_cid_rows,
            }
            if not cplx:
                m2l_sc, m2l_a = _tk.taylor_svd_m2l_csr_schedule, {
                    "w_src": w_r, "c_quad_t": cpd.c_quad_t_re, "v_out": v_r, **cmn,
                }
            else:
                m2l_sc, m2l_a = _tk.taylor_svd_m2l_complex_csr_schedule, {
                    "w_re": w_r, "w_im": w_i, "c_re_t": cpd.c_quad_t_re,
                    "c_im_t": cpd.c_quad_t_im, "v_re": v_r, "v_im": v_i, **cmn,
                }
            evt = _tk.launch_2d(m2l_sc, q, tf, rk, nb, sp3, m2l_a, wait_for=[evt])
            evt = _dense(True, n_modes, v_r, v_i, utr, uti, esc, dst_r, dst_i, evt)

        del w_r, v_r, w_i, v_i
        if ax > 0:
            stv = sdev.swap_y2z_t_val_dev if ax == 1 else sdev.swap_x2z_t_val_dev
            stc = sdev.swap_y2z_t_col_dev if ax == 1 else sdev.swap_x2z_t_col_dev
            for sa, da in ((lrot_r, lo_r), *([(lrot_i, lo_i)] if cplx else [])):
                evt = _tk.launch_2d(
                    _sparse_acc_sched, q, tf, n_modes, nb, sp3,
                    {"inp": sa, "w_val": stv, "w_col": stc, "scale": one, "out": da},
                    wait_for=[evt],
                )

    del rot_r, lrot_r, rot_i, lrot_i
    lo_r.add_event(evt)
    if lo_i is not None:
        lo_i.add_event(evt)
    return evt


def _multipole_to_local_impl(
    self: Any, level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray, starts: BoxIndexArray,
    lists: BoxIndexArray, mpole_exps: Any,
) -> StageResult:
    """List 2 M2L: 6-cone ``monomial_exp``, ``bessel_exp``, or ``svd``."""
    _ = (target_or_target_parent_boxes, starts, lists)
    nc = self._use_native_c
    t_s = time.perf_counter() if nc else 0.0
    t0 = None if nc else _require_pyopencl()[0].enqueue_marker(self.queue)
    locs = self._stage_level_zeros("local") if nc else self.local_expansion_zeros()
    st_k = "level_start_target_or_target_parent_box_nrs"
    lstarts = _resolve_host_idx(
        self.queue, level_start_target_or_target_parent_box_nrs,
        getattr(self.traversal, st_k),
        self.traversal._structural_host[st_k], np.int64,
    )
    evt: Any = t0

    for lev in range(2, self.nlevels):
        if int(lstarts[lev + 1]) <= int(lstarts[lev]):
            continue
        plv = self._get_m2l_level_plan(lev)
        if not plv.has_work:
            continue
        if nc:
            from volumential.fmm.taylor_m2l import _native_c as _nc

            kw = {
                "dim": self.dim, "n_modes": self.n_modes_for_level(lev),
                "scratch_pool": self._nc_scratch,
            }
            if plv.bessel_ops is not None:
                self._run_native_c_stage(
                    "m2l", lev, _nc.run_taylor_level_bessel_exp_m2l_native_c,
                    self.queue, plv, mpole_exps[lev], locs[lev],
                    use_fp16_e2e=self._use_fp16_e2e, **kw,
                )
            elif self.m2l_mode == "monomial_exp":
                for mp_p, lo_p in _complex_pairs(
                    mpole_exps[lev], locs[lev], self.is_complex
                ):
                    _nc.run_taylor_level_monomial_exp_m2l_native_c(
                        self.queue, plv, mp_p, lo_p,
                        use_fp16_e2e=self._use_fp16_e2e, **kw,
                    )
                if self.is_complex:
                    from volumential.fmm.taylor_m2l._helmholtz_exp import (
                        run_helmholtz_prop_m2l_native_c,
                    )

                    mc, lc = mpole_exps[lev], locs[lev]
                    run_helmholtz_prop_m2l_native_c(
                        self.queue, plv, mc.re, mc.im, lc.re, lc.im, **kw
                    )
            else:
                _nc.run_taylor_level_svd_m2l_native_c(
                    self.queue, plv, mpole_exps[lev], locs[lev],
                    is_complex=self.is_complex, **kw,
                )
        elif plv.bessel_ops is not None:
            evt = self._run_level_bessel_exp_m2l(
                plv, mpole_exps[lev], locs[lev], [evt]
            )
        elif self.m2l_mode == "monomial_exp":
            for mp_p, lo_p in _complex_pairs(
                mpole_exps[lev], locs[lev], self.is_complex
            ):
                evt = self._run_level_monomial_exp_m2l(plv, mp_p, lo_p, [evt])
            if self.is_complex:
                from volumential.fmm.taylor_m2l._helmholtz_exp import (
                    run_helmholtz_prop_m2l_opencl,
                )

                mc, lc = mpole_exps[lev], locs[lev]
                evt = run_helmholtz_prop_m2l_opencl(
                    self.queue, plv, mc.re, mc.im, lc.re, lc.im, dim=self.dim,
                    n_modes=self.n_modes_for_level(lev), work_dtype=self.work_dtype,
                    transform=self.config.transform, allocator=self._mem_pool,
                    wait_for=[evt],
                )
        else:
            evt = self._run_level_svd_m2l(plv, mpole_exps[lev], locs[lev], [evt])

    if nc:
        return locs, _HostTimingFuture(time.perf_counter() - t_s)
    self._mem_pool.free_held()
    return locs, _opencl_timing(self.queue, t0, evt)
