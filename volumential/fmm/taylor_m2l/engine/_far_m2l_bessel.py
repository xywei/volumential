# SPDX-License-Identifier: MIT
"""Spherical Bessel plane-wave M2L stage for TaylorM2LFarFieldEngine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l.engine._schedules import (
    _e2t_bessel_acc_sched,
    _e2t_bessel_ow_sched,
    _run_opencl_sep_2d_cone_m2l,
    _spec3,
)
from volumential.fmm.taylor_m2l.plans import LevelM2LPlan


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _run_level_bessel_exp_m2l_impl(
    self: Any, plan_lv: LevelM2LPlan, mp_lev: pyopencl.array.Array,
    loc_lev: pyopencl.array.Array, wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Execute orthonormal Legendre Spherical Bessel :math:`2d`-cone M2L."""
    assert plan_lv.bessel_ops is not None
    bdev = plan_lv.bessel_ops
    ops, q, tf, dt = bdev.ops, self.queue, self.config.transform, self.work_dtype
    nb, n_modes = plan_lv.n_src_lev, int(mp_lev.shape[1])
    nm, is_bih = ops.n_m, ops.n_gamma == 4
    sp3, gsc = _spec3(dt), dt.type(ops.global_scale)

    def _t2e(mfr: Any, cp0: Any, cn0: Any, cp1: Any, cn1: Any, evt: Any) -> Any:
        ch: list[tuple[Any, Any, Any, Any]] = [
            (bdev.w_ev0_dev, bdev.w_od0_dev, cp0, cn0)
        ]
        if is_bih:
            ch.append((bdev.w_ev1_dev, bdev.w_od1_dev, cp1, cn1))
        for we, wo, cpb, cnb in ch:
            evt = _tk.launch_2d(
                _tk.taylor_t2e_bessel_radial_schedule, q, tf, 2 * nm, nb, sp3,
                {"mp_frame": mfr, "w_ev": we, "idx_ev": bdev.idx_ev_dev,
                 "w_od": wo, "idx_od": bdev.idx_od_dev, "c_pos": cpb, "c_neg": cnb},
                wait_for=[evt],
            )
        return evt

    def _e2t(
        dp0: Any, dn0: Any, dp1: Any, dn1: Any, direct: bool, out_a: Any, evt: Any
    ) -> Any:
        cmn = {
            "ch_cs": bdev.e2t_cs_dev, "ch_m": bdev.e2t_m_dev,
            "pz_sgn": bdev.e2t_pz_sgn_dev, "scale": gsc, "loc_out": out_a,
        }
        evt = _tk.launch_2d(
            _e2t_bessel_acc_sched if direct else _e2t_bessel_ow_sched,
            q, tf, n_modes, nb, sp3,
            {"d_pos": dp0, "d_neg": dn0, "w_e2t": bdev.e2t_w0_dev, **cmn},
            wait_for=[evt],
        )
        if is_bih:
            evt = _tk.launch_2d(
                _e2t_bessel_acc_sched, q, tf, n_modes, nb, sp3,
                {"d_pos": dp1, "d_neg": dn1, "w_e2t": bdev.e2t_w1_dev, **cmn},
                wait_for=[evt],
            )
        return evt

    return _run_opencl_sep_2d_cone_m2l(
        self, plan_lv, bdev, mp_lev, loc_lev, wait_for,
        pre_swap=lambda ax: (
            bdev.pre_val_dev_by_axis[ax], bdev.pre_col_dev_by_axis[ax]
        ),
        post_swap=lambda ax: (
            bdev.post_val_dev_by_axis[ax], bdev.post_col_dev_by_axis[ax]
        ),
        rad_t2e=_t2e, rad_e2t=_e2t,
    )
