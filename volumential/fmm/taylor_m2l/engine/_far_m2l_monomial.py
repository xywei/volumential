# SPDX-License-Identifier: MIT
"""Separable monomial-exponential 2d-cone M2L stage for TaylorM2LFarFieldEngine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l.engine._schedules import (
    _require_pyopencl,
    _run_opencl_sep_2d_cone_m2l,
    _sparse_acc_sched,
    _sparse_ow_sched,
    _spec3,
)
from volumential.fmm.taylor_m2l.plans import LevelM2LPlan


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _run_level_monomial_exp_m2l_impl(
    self: Any, plan_lv: LevelM2LPlan, mp_lev: pyopencl.array.Array,
    loc_lev: pyopencl.array.Array, wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Execute flagship register-resident ``monomial_exp`` 6-cone M2L."""
    _, cla = _require_pyopencl()
    assert plan_lv.monomial_ops is not None
    mdev = plan_lv.monomial_ops
    ops, lops = mdev.ops, mdev.lifting_ops
    q, alloc, tf = self.queue, self._mem_pool, self.config.transform
    dt = self.work_dtype
    nb, n_modes = plan_lv.n_src_lev, int(mp_lev.shape[1])
    ng, nm, nrad = ops.n_gamma, ops.n_m, ops.n_rad_slots
    nch, nf, is_bih = 2 * nm, ng * nrad * (2 * nm), ng == 4
    sp3, one = _spec3(dt), dt.type(1.0)
    gsc = dt.type(lops.global_scale if lops is not None else ops.global_scale)
    f_buf = cla.empty(q, (nb, nf), dtype=dt, allocator=alloc)
    f_loc = cla.empty(q, (nb, nf), dtype=dt, allocator=alloc)
    f_buf_4 = f_buf.reshape((nb, ng, nrad, nch))
    f_loc_5 = f_loc.reshape((nb, ng, nrad, 2, nm))

    def _pre(ax: int) -> tuple[Any, Any]:
        if ax == 0:
            return None, None
        return (
            (mdev.swap_z2y_val_dev, mdev.swap_z2y_col_dev) if ax == 1
            else (mdev.swap_z2x_val_dev, mdev.swap_z2x_col_dev)
        )

    def _post(ax: int) -> tuple[Any, Any]:
        if ax == 0:
            return None, None
        return (
            (mdev.swap_y2z_t_val_dev, mdev.swap_y2z_t_col_dev) if ax == 1
            else (mdev.swap_x2z_t_val_dev, mdev.swap_x2z_t_col_dev)
        )

    def _t2e(mfr: Any, cp0: Any, cn0: Any, cp1: Any, cn1: Any, evt: Any) -> Any:
        evt = _tk.launch_2d(
            _sparse_ow_sched, q, tf, nf, nb, sp3,
            {"inp": mfr, "w_val": mdev.c2f_val_dev, "w_col": mdev.c2f_col_dev,
             "scale": one, "out": f_buf},
            wait_for=[evt],
        )
        sc = (
            _tk.taylor_t2e_biharmonic_radial_horner_schedule
            if is_bih else _tk.taylor_t2e_radial_horner_schedule
        )
        outs = (
            {"c_pos0": cp0, "c_neg0": cn0, "c_pos1": cp1, "c_neg1": cn1}
            if is_bih else {"c_pos": cp0, "c_neg": cn0}
        )
        return _tk.launch_2d(
            sc, q, tf, nch, nb, sp3,
            {"f_buf": f_buf_4, "lam_pows": mdev.lam_pows_dev,
             "s_rho": mdev.s_rho_dev, "ch_bits_lsb": mdev.ch_bits_lsb_dev, **outs},
            wait_for=[evt],
        )

    def _e2t(
        dp0: Any, dn0: Any, dp1: Any, dn1: Any, direct: bool, out_a: Any, evt: Any
    ) -> Any:
        sc = (
            _tk.taylor_e2t_biharmonic_radial_horner_schedule
            if is_bih else _tk.taylor_e2t_radial_horner_schedule
        )
        ins = (
            {"d_pos0": dp0, "d_neg0": dn0, "d_pos1": dp1, "d_neg1": dn1}
            if is_bih else {"d_pos": dp0, "d_neg": dn0}
        )
        evt = _tk.launch_2d(
            sc, q, tf, nm, nb, sp3,
            {**ins, "lam_pows": mdev.lam_pows_dev, "s_rho": mdev.s_rho_dev,
             "m_bits_lsb": mdev.m_bits_lsb_dev, "r_valid_m": mdev.r_valid_m_dev,
             "f_loc": f_loc_5},
            wait_for=[evt],
        )
        return _tk.launch_2d(
            _sparse_acc_sched if direct else _sparse_ow_sched,
            q, tf, n_modes, nb, sp3,
            {"inp": f_loc, "w_val": mdev.f2c_val_dev, "w_col": mdev.f2c_col_dev,
             "scale": gsc, "out": out_a},
            wait_for=[evt],
        )

    return _run_opencl_sep_2d_cone_m2l(
        self, plan_lv, mdev, mp_lev, loc_lev, wait_for,
        pre_swap=_pre, post_swap=_post, rad_t2e=_t2e, rad_e2t=_e2t,
        lifting_ops=lops,
    )
