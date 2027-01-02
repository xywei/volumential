# SPDX-License-Identifier: MIT
"""Universal SVD M2L stage and top-level M2L dispatch for TaylorM2L."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import collect_events
from volumential.fmm.driver import BoxIndexArray, StageResult
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l._native_c._executors import _run_svd_m2l_driver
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
    q, alloc, tf, dt = self.queue, self._mem_pool, self.config.transform, (
        self.work_dtype
    )
    nb, cplx = plan_lv.n_src_lev, self.is_complex
    n_modes = int(mp_lev.re.shape[1]) if cplx else int(mp_lev.shape[1])
    sp3, one = _spec3(dt), dt.type(1.0)
    ev = [cl.enqueue_marker(q, wait_for=list(wait_for) or None)]

    def _run(sc: Any, nc: int, args: dict[str, Any]) -> None:
        ev[0] = _tk.launch_2d(sc, q, tf, nc, nb, sp3, args, wait_for=[ev[0]])

    def _zero(arrs: list[Any]) -> None:
        for a in arrs:
            a.fill(0, queue=q)
        ev[0] = cl.enqueue_marker(q, wait_for=collect_events([ev[0]], *arrs))

    def _dense(
        acc: bool, n_out: int, ir: Any, ii: Any, mr: Any, mi: Any,
        sc: Any, _s: float, or_: Any, oi: Any,
    ) -> None:
        sc_d = dt.type(sc)
        if not cplx:
            _run(
                _dense_acc_sched if acc else _dense_ow_sched, n_out,
                {"inp": ir, "mat_t": mr, "scale": sc_d, "out": or_},
            )
            return
        _run(
            _dense_cplx_acc_sched if acc else _dense_cplx_ow_sched, n_out,
            {"inp_re": ir, "inp_im": ii, "mat_re_t": mr, "mat_im_t": mi,
             "scale": sc_d, "out_re": or_, "out_im": oi},
        )

    def _svd(
        cpd: Any, cid: int, csr: Any, wr: Any, wi: Any, vr: Any, vi: Any, rk: int
    ) -> None:
        cmn = {
            "u_sx": cpd.u_sx_dev, "u_sy": cpd.u_sy_dev, "v_sx": cpd.v_sx_dev,
            "v_sy": cpd.v_sy_dev, "cid_qid": sdev.cid_qid_dev[cid],
            "cid_fx": sdev.cid_fx_dev[cid], "cid_fy": sdev.cid_fy_dev[cid],
            "pair_sbox": csr.pair_sbox_rows, "pair_cid": csr.pair_cid_rows,
        }
        if not cplx:
            _run(_tk.taylor_svd_m2l_csr_schedule, rk,
                 {"w_src": wr, "c_quad_t": cpd.c_quad_t_re, "v_out": vr, **cmn})
            return
        _run(_tk.taylor_svd_m2l_complex_csr_schedule, rk, {
            "w_re": wr, "w_im": wi, "c_re_t": cpd.c_quad_t_re,
            "c_im_t": cpd.c_quad_t_im, "v_re": vr, "v_im": vi, **cmn,
        })

    _run_svd_m2l_driver(
        self.dim, plan_lv.direct_cones, sdev, mp_lev, loc_lev, n_modes=n_modes,
        is_complex=cplx, pair_attr="cone_pair_dev", suf="_dev",
        alloc=lambda _nm, nc: cla.empty(q, (nb, nc), dtype=dt, allocator=alloc),
        zero=_zero,
        sparse=lambda acc, sa, wv, wc, da: _run(
            _sparse_acc_sched if acc else _sparse_ow_sched, n_modes,
            {"inp": sa, "w_val": wv, "w_col": wc, "scale": one, "out": da},
        ),
        dense=_dense, svd=_svd,
    )
    for lo_a in ((loc_lev.re, loc_lev.im) if cplx else (loc_lev,)):
        lo_a.add_event(ev[0])
    return ev[0]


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
