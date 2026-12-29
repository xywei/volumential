# SPDX-License-Identifier: MIT
"""OpenCL and Native-C level executors for propagating-band Helmholtz M2L."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import collect_events, to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._device_ops import (
    HelmholtzPropDeviceOps,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._quadrature import (
    HelmholtzPropQuadratureRule,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._schedules import (
    _prop_e2e_sep_knl,
    _prop_e2t_azimuthal_knl,
    _prop_e2t_radial_knl,
    _prop_t2e_azimuthal_knl,
    _prop_t2e_radial_knl,
    _sparse_acc_sched,
    _sparse_ow_sched,
    helmholtz_prop_e2e_sep_csr_schedule,
    helmholtz_prop_e2t_azimuthal_rec_schedule,
    helmholtz_prop_e2t_radial_schedule,
    helmholtz_prop_t2e_azimuthal_rec_schedule,
    helmholtz_prop_t2e_radial_schedule,
)
from volumential.fmm.taylor_m2l.kernels import launch_2d


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None


def run_helmholtz_prop_m2l_opencl(
    queue: cl.CommandQueue,
    plan_lv: Any,
    mp_re: pyopencl.array.Array,
    mp_im: pyopencl.array.Array,
    loc_re: pyopencl.array.Array,
    loc_im: pyopencl.array.Array,
    *,
    dim: int,
    n_modes: int,
    work_dtype: np.dtype[Any],
    transform: str,
    allocator: Any,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Accumulate propagating-band Helmholtz ``monomial_exp`` M2L on OpenCL."""
    mdev = plan_lv.monomial_ops
    assert mdev is not None and mdev.helmholtz_prop is not None
    pdev: HelmholtzPropDeviceOps = mdev.helmholtz_prop
    ops = mdev.ops
    prule = pdev.rule
    dt = np.dtype(work_dtype)
    n_b = int(plan_lv.n_src_lev)
    n_m = int(ops.n_m)
    n_ch_p = 2 * n_m
    n_rad = int(ops.n_rad_slots)
    n_lam_p = prule.n_lam
    n_f = 2 * n_rad * n_ch_p
    n_jm_p = n_lam_p * n_m
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    one = dt.type(1.0)
    g_scale = dt.type(ops.global_scale)

    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)

    rot_re = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=allocator)
    rot_im = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=allocator)
    loc_rot_re = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=allocator)
    loc_rot_im = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=allocator)
    f_re = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=allocator)
    f_im = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=allocator)
    f_loc_re = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=allocator)
    f_loc_im = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=allocator)
    f_re_4d = f_re.reshape((n_b, 2, n_rad, n_ch_p))
    f_im_4d = f_im.reshape((n_b, 2, n_rad, n_ch_p))
    f_loc_re_5d = f_loc_re.reshape((n_b, 2, n_rad, 2, n_m))
    f_loc_im_5d = f_loc_im.reshape((n_b, 2, n_rad, 2, n_m))

    c_pos_re = cla.empty(
        queue, (n_b, n_lam_p, n_ch_p), dtype=dt, allocator=allocator
    )
    c_pos_im = cla.empty(
        queue, (n_b, n_lam_p, n_ch_p), dtype=dt, allocator=allocator
    )
    c_neg_re = cla.empty(
        queue, (n_b, n_lam_p, n_ch_p), dtype=dt, allocator=allocator
    )
    c_neg_im = cla.empty(
        queue, (n_b, n_lam_p, n_ch_p), dtype=dt, allocator=allocator
    )
    c_pos_re_4d = c_pos_re.reshape((n_b, n_lam_p, 2, n_m))
    c_pos_im_4d = c_pos_im.reshape((n_b, n_lam_p, 2, n_m))
    c_neg_re_4d = c_neg_re.reshape((n_b, n_lam_p, 2, n_m))
    c_neg_im_4d = c_neg_im.reshape((n_b, n_lam_p, 2, n_m))

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mf_re, mf_im = mp_re, mp_im
        else:
            sw_v = mdev.swap_z2y_val_dev if ax == 1 else mdev.swap_z2x_val_dev
            sw_c = mdev.swap_z2y_col_dev if ax == 1 else mdev.swap_z2x_col_dev
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                transform,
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
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                transform,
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

        evt = launch_2d(
            _sparse_ow_sched,
            queue,
            transform,
            n_f,
            n_b,
            spec_3,
            {
                "inp": mf_re,
                "w_val": mdev.c2f_val_dev,
                "w_col": mdev.c2f_col_dev,
                "scale": one,
                "out": f_re,
            },
            wait_for=[evt],
        )
        evt = launch_2d(
            _sparse_ow_sched,
            queue,
            transform,
            n_f,
            n_b,
            spec_3,
            {
                "inp": mf_im,
                "w_val": mdev.c2f_val_dev,
                "w_col": mdev.c2f_col_dev,
                "scale": one,
                "out": f_im,
            },
            wait_for=[evt],
        )

        evt = launch_2d(
            helmholtz_prop_t2e_radial_schedule,
            queue,
            transform,
            n_ch_p,
            n_b,
            spec_3,
            {
                "f_re": f_re_4d,
                "f_im": f_im_4d,
                "xi_pows": pdev.xi_pows_dev,
                "kz_rho": pdev.kz_rho_dev,
                "ch_bits_lsb": mdev.ch_bits_lsb_dev,
                "c_pos_re": c_pos_re,
                "c_pos_im": c_pos_im,
                "c_neg_re": c_neg_re,
                "c_neg_im": c_neg_im,
            },
            wait_for=[evt],
        )

        n_exp_ax = prule.mode_counts_by_axis[ax]
        w_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=allocator)
        w_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=allocator)
        v_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=allocator)
        v_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=allocator)
        d_pos_re = cla.empty(
            queue, (n_b, 2, n_lam_p, n_m), dtype=dt, allocator=allocator
        )
        d_pos_im = cla.empty(
            queue, (n_b, 2, n_lam_p, n_m), dtype=dt, allocator=allocator
        )
        d_neg_re = cla.empty(
            queue, (n_b, 2, n_lam_p, n_m), dtype=dt, allocator=allocator
        )
        d_neg_im = cla.empty(
            queue, (n_b, 2, n_lam_p, n_m), dtype=dt, allocator=allocator
        )

        for cone_id, cr_re, cr_im, dr_re, dr_im, is_active in (
            (cone_pos, c_pos_re_4d, c_pos_im_4d, d_pos_re, d_pos_im, has_pos),
            (cone_neg, c_neg_re_4d, c_neg_im_4d, d_neg_re, d_neg_im, has_neg),
        ):
            if not is_active:
                dr_re.fill(0, queue=queue)
                dr_im.fill(0, queue=queue)
                evt = cl.enqueue_marker(
                    queue, wait_for=collect_events([evt], dr_re, dr_im)
                )
                continue

            evt = launch_2d(
                helmholtz_prop_t2e_azimuthal_rec_schedule,
                queue,
                transform,
                n_exp_ax,
                n_b,
                spec_3,
                {
                    "c_re": cr_re,
                    "c_im": cr_im,
                    "ring_of_mode": pdev.ring_of_mode_dev[ax],
                    "cos_phi": pdev.cos_phi_dev[ax],
                    "sin_phi": pdev.sin_phi_dev[ax],
                    "c2_mode": pdev.c2_mode_dev[ax],
                    "s2_mode": pdev.s2_mode_dev[ax],
                    "sgn2_mode": pdev.sgn2_mode_dev[ax],
                    "coef2_mode": pdev.coef2_mode_dev[ax],
                    "even_m_rev": mdev.even_m_rev_dev,
                    "odd_m_rev": mdev.odd_m_rev_dev,
                    "zero_m": mdev.zero_m_dev,
                    "w_re": w_re,
                    "w_im": w_im,
                },
                wait_for=[evt],
            )

            csr_c = plan_lv.direct_cones[cone_id]
            assert (
                csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
            )
            evt = launch_2d(
                helmholtz_prop_e2e_sep_csr_schedule,
                queue,
                transform,
                n_exp_ax,
                n_b,
                spec_3,
                {
                    "w_re": w_re,
                    "w_im": w_im,
                    "dec_re_pow": pdev.dec_re_pow_dev[ax],
                    "dec_im_pow": pdev.dec_im_pow_dev[ax],
                    "u_re_pow": pdev.u_re_pow_dev[ax],
                    "u_im_pow": pdev.u_im_pow_dev[ax],
                    "v_re_pow": pdev.v_re_pow_dev[ax],
                    "v_im_pow": pdev.v_im_pow_dev[ax],
                    "cid_du_abs": mdev.cid_du_abs_dev[cone_id],
                    "cid_du_sgn": mdev.cid_du_sgn_dev[cone_id],
                    "cid_dv_abs": mdev.cid_dv_abs_dev[cone_id],
                    "cid_dv_sgn": mdev.cid_dv_sgn_dev[cone_id],
                    "cid_dd_idx": mdev.cid_dd3_dev[cone_id],
                    "pair_sbox": csr_c.pair_sbox_rows,
                    "pair_cid": csr_c.pair_cid_rows,
                    "v_re": v_re,
                    "v_im": v_im,
                },
                wait_for=[evt],
            )

            evt = launch_2d(
                helmholtz_prop_e2t_azimuthal_rec_schedule,
                queue,
                transform,
                n_jm_p,
                n_b,
                spec_3,
                {
                    "v_re": v_re,
                    "v_im": v_im,
                    "ring_mode_rev_idx": pdev.ring_mode_rev_idx_dev[ax],
                    "ring_valid": pdev.ring_valid_dev[ax],
                    "jm_ring": pdev.jm_ring_dev,
                    "jm_is_odd": pdev.jm_is_odd_dev,
                    "reinsch_coeff": pdev.e2t_reinsch_coeff_dev[ax],
                    "reinsch_sgn": pdev.e2t_reinsch_sgn_dev[ax],
                    "half_c": pdev.e2t_half_c_dev[ax],
                    "sin_c": pdev.e2t_sin_c_dev[ax],
                    "w_scale": pdev.e2t_w_scale_dev[ax],
                    "d_re": dr_re.reshape((n_b, 2, n_jm_p)),
                    "d_im": dr_im.reshape((n_b, 2, n_jm_p)),
                },
                wait_for=[evt],
            )

        del w_re, w_im, v_re, v_im

        evt = launch_2d(
            helmholtz_prop_e2t_radial_schedule,
            queue,
            transform,
            n_m,
            n_b,
            spec_3,
            {
                "d_pos_re": d_pos_re,
                "d_pos_im": d_pos_im,
                "d_neg_re": d_neg_re,
                "d_neg_im": d_neg_im,
                "xi_pows": pdev.xi_pows_dev,
                "kz_rho": pdev.kz_rho_dev,
                "m_bits_lsb": mdev.m_bits_lsb_dev,
                "r_valid_m": mdev.r_valid_m_dev,
                "f_loc_re": f_loc_re_5d,
                "f_loc_im": f_loc_im_5d,
            },
            wait_for=[evt],
        )
        del d_pos_re, d_pos_im, d_neg_re, d_neg_im

        if ax == 0:
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": f_loc_re,
                    "w_val": mdev.f2c_val_dev,
                    "w_col": mdev.f2c_col_dev,
                    "scale": g_scale,
                    "out": loc_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": f_loc_im,
                    "w_val": mdev.f2c_val_dev,
                    "w_col": mdev.f2c_col_dev,
                    "scale": g_scale,
                    "out": loc_im,
                },
                wait_for=[evt],
            )
        else:
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": f_loc_re,
                    "w_val": mdev.f2c_val_dev,
                    "w_col": mdev.f2c_col_dev,
                    "scale": g_scale,
                    "out": loc_rot_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": f_loc_im,
                    "w_val": mdev.f2c_val_dev,
                    "w_col": mdev.f2c_col_dev,
                    "scale": g_scale,
                    "out": loc_rot_im,
                },
                wait_for=[evt],
            )
            sw_tv = mdev.swap_y2z_t_val_dev if ax == 1 else mdev.swap_x2z_t_val_dev
            sw_tc = mdev.swap_y2z_t_col_dev if ax == 1 else mdev.swap_x2z_t_col_dev
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": loc_rot_re,
                    "w_val": sw_tv,
                    "w_col": sw_tc,
                    "scale": one,
                    "out": loc_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": loc_rot_im,
                    "w_val": sw_tv,
                    "w_col": sw_tc,
                    "scale": one,
                    "out": loc_im,
                },
                wait_for=[evt],
            )

    del rot_re, rot_im, loc_rot_re, loc_rot_im, f_re, f_im, f_loc_re, f_loc_im
    del c_pos_re, c_pos_im, c_neg_re, c_neg_im
    loc_re.add_event(evt)
    loc_im.add_event(evt)
    return evt


# --- Native-C AVX-512 Host Mirror & Executor ---


@dataclass(frozen=True)
class _HelmholtzPropHost:
    """Host mirror of :class:`HelmholtzPropDeviceOps` for Native-C execution."""

    rule: HelmholtzPropQuadratureRule
    work_dtype: np.dtype[Any]
    xi_pows: np.ndarray
    kz_rho: np.ndarray
    ring_of_mode: tuple[np.ndarray, ...]
    ring_mode_rows: tuple[Rows, ...]
    az_t2e_re_t: tuple[np.ndarray, ...]
    az_t2e_im_t: tuple[np.ndarray, ...]
    az_e2t_cos_re: tuple[np.ndarray, ...]
    az_e2t_cos_im: tuple[np.ndarray, ...]
    az_e2t_sin_re: tuple[np.ndarray, ...]
    az_e2t_sin_im: tuple[np.ndarray, ...]
    dec_re_pow: tuple[np.ndarray, ...]
    dec_im_pow: tuple[np.ndarray, ...]
    u_re_pow: tuple[np.ndarray, ...]
    u_im_pow: tuple[np.ndarray, ...]
    v_re_pow: tuple[np.ndarray, ...]
    v_im_pow: tuple[np.ndarray, ...]


def _h_arr(queue: Any, dev: Any) -> np.ndarray:
    return np.ascontiguousarray(to_host(queue, dev))


def _mirror_helmholtz_prop_ops(
    queue: Any, pdev: HelmholtzPropDeviceOps, n_m: int
) -> _HelmholtzPropHost:
    cached = getattr(pdev, "_native_c_host", None)
    if cached is not None:
        return cached
    rule = pdev.rule
    dt = np.dtype(pdev.work_dtype)
    d = rule.dim
    m_arr = np.arange(n_m, dtype=np.int64)
    even_mask = (m_arr & 1) == 0
    odd_mask = ~even_mask

    rm_rows_list: list[Rows] = []
    t2e_re_list: list[np.ndarray] = []
    t2e_im_list: list[np.ndarray] = []
    e2t_cre_list: list[np.ndarray] = []
    e2t_cim_list: list[np.ndarray] = []
    e2t_sre_list: list[np.ndarray] = []
    e2t_sim_list: list[np.ndarray] = []

    for ax in range(d):
        n_exp_ax = int(rule.mode_counts_by_axis[ax])
        starts_ax = np.ascontiguousarray(
            rule.ring_starts_by_axis[ax], dtype=np.int32
        )
        rm_rows_list.append(
            Rows(np.arange(n_exp_ax, dtype=np.int32), offsets=starts_ax)
        )
        az_re = np.zeros((n_exp_ax, 2 * n_m), dtype=np.float64)
        az_im = np.zeros((n_exp_ax, 2 * n_m), dtype=np.float64)
        c_re = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        c_im = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        s_re = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        s_im = np.zeros((n_exp_ax, n_m), dtype=np.float64)

        rom_ax = np.asarray(rule.ring_of_mode_by_axis[ax], dtype=np.int64)
        m_cnts = np.asarray(rule.ring_counts_by_axis[ax], dtype=np.float64)
        rw = np.asarray(rule.rad_weights, dtype=np.float64)
        w_sc = (rw[rom_ax] / m_cnts[rom_ax])[:, None]

        if d == 2:
            c1 = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
            az_re[:, 0] = 1.0
            az_im[:, 1] = c1
            c_re[:, 0] = w_sc[:, 0]
            c_im[:, 1] = w_sc[:, 0] * c1
        else:
            phi = np.asarray(rule.phi_mode_by_axis[ax], dtype=np.float64)
            ang = phi[:, None] * m_arr[None, :].astype(np.float64)
            cm = np.cos(ang)
            sm = np.sin(ang)
            az_re[:, :n_m] = np.where(even_mask[None, :], cm, 0.0)
            az_re[:, n_m:] = np.where(even_mask[None, :], sm, 0.0)
            az_im[:, :n_m] = np.where(odd_mask[None, :], cm, 0.0)
            az_im[:, n_m:] = np.where(odd_mask[None, :], sm, 0.0)
            c_re = np.where(even_mask[None, :], w_sc * cm, 0.0)
            c_im = np.where(odd_mask[None, :], w_sc * cm, 0.0)
            s_re = np.where(even_mask[None, :], w_sc * sm, 0.0)
            s_im = np.where(odd_mask[None, :], w_sc * sm, 0.0)

        t2e_re_list.append(np.ascontiguousarray(az_re, dtype=dt))
        t2e_im_list.append(np.ascontiguousarray(az_im, dtype=dt))
        e2t_cre_list.append(np.ascontiguousarray(c_re, dtype=dt))
        e2t_cim_list.append(np.ascontiguousarray(c_im, dtype=dt))
        e2t_sre_list.append(np.ascontiguousarray(s_re, dtype=dt))
        e2t_sim_list.append(np.ascontiguousarray(s_im, dtype=dt))

    host = _HelmholtzPropHost(
        rule=rule,
        work_dtype=dt,
        xi_pows=_h_arr(queue, pdev.xi_pows_dev),
        kz_rho=_h_arr(queue, pdev.kz_rho_dev),
        ring_of_mode=tuple(_h_arr(queue, a) for a in pdev.ring_of_mode_dev),
        ring_mode_rows=tuple(rm_rows_list),
        az_t2e_re_t=tuple(t2e_re_list),
        az_t2e_im_t=tuple(t2e_im_list),
        az_e2t_cos_re=tuple(e2t_cre_list),
        az_e2t_cos_im=tuple(e2t_cim_list),
        az_e2t_sin_re=tuple(e2t_sre_list),
        az_e2t_sin_im=tuple(e2t_sim_list),
        dec_re_pow=tuple(_h_arr(queue, a) for a in pdev.dec_re_pow_dev),
        dec_im_pow=tuple(_h_arr(queue, a) for a in pdev.dec_im_pow_dev),
        u_re_pow=tuple(_h_arr(queue, a) for a in pdev.u_re_pow_dev),
        u_im_pow=tuple(_h_arr(queue, a) for a in pdev.u_im_pow_dev),
        v_re_pow=tuple(_h_arr(queue, a) for a in pdev.v_re_pow_dev),
        v_im_pow=tuple(_h_arr(queue, a) for a in pdev.v_im_pow_dev),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(pdev, "_native_c_host", host)
    return host


def run_helmholtz_prop_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_re: np.ndarray,
    mp_im: np.ndarray,
    loc_re: np.ndarray,
    loc_im: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    scratch_pool: HostScratchPool,
) -> None:
    """Accumulate propagating-band Helmholtz ``monomial_exp`` M2L in Native-C."""
    from volumential.fmm.taylor_m2l._native_c import (
        _mirror_level_m2l_plan,
        _sparse_apply_knl,
    )

    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.monomial_ops is not None
    assert plan_lv_dev.monomial_ops.helmholtz_prop is not None
    mh = plan_lv.monomial_ops
    ops = mh.ops
    ph = _mirror_helmholtz_prop_ops(
        queue, plan_lv_dev.monomial_ops.helmholtz_prop, int(ops.n_m)
    )
    prule = ph.rule
    dt = np.dtype(mh.work_dtype)
    dt_str = dt.str
    n_b = plan_lv.n_src_lev
    n_m = int(ops.n_m)
    n_ch_p = 2 * n_m
    n_rad = int(ops.n_rad_slots)
    n_lam_p = prule.n_lam
    n_f = 2 * n_rad * n_ch_p
    one = 1.0
    g_scale = float(ops.global_scale)

    sparse_ow = _sparse_apply_knl(dt_str, False)
    sparse_acc = _sparse_apply_knl(dt_str, True)
    t2e_rad = _prop_t2e_radial_knl(dt_str)
    t2e_az = _prop_t2e_azimuthal_knl(dt_str)
    e2e_sep = _prop_e2e_sep_knl(dt_str)
    e2t_az = _prop_e2t_azimuthal_knl(dt_str)
    e2t_rad = _prop_e2t_radial_knl(dt_str)

    rot_re = scratch_pool.get("hp_rot_re", (n_b, n_modes), dt)
    rot_im = scratch_pool.get("hp_rot_im", (n_b, n_modes), dt)
    loc_rot_re = scratch_pool.get("hp_lrot_re", (n_b, n_modes), dt)
    loc_rot_im = scratch_pool.get("hp_lrot_im", (n_b, n_modes), dt)
    f_re = scratch_pool.get("hp_f_re", (n_b, n_f), dt)
    f_im = scratch_pool.get("hp_f_im", (n_b, n_f), dt)
    f_loc_re = scratch_pool.get("hp_floc_re", (n_b, n_f), dt)
    f_loc_im = scratch_pool.get("hp_floc_im", (n_b, n_f), dt)
    f_re_4d = f_re.reshape((n_b, 2, n_rad, n_ch_p))
    f_im_4d = f_im.reshape((n_b, 2, n_rad, n_ch_p))
    f_loc_re_5d = f_loc_re.reshape((n_b, 2, n_rad, 2, n_m))
    f_loc_im_5d = f_loc_im.reshape((n_b, 2, n_rad, 2, n_m))

    c_pos_re = scratch_pool.get("hp_cpr", (n_b, n_lam_p, n_ch_p), dt)
    c_pos_im = scratch_pool.get("hp_cpi", (n_b, n_lam_p, n_ch_p), dt)
    c_neg_re = scratch_pool.get("hp_cnr", (n_b, n_lam_p, n_ch_p), dt)
    c_neg_im = scratch_pool.get("hp_cni", (n_b, n_lam_p, n_ch_p), dt)

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mf_re, mf_im = mp_re, mp_im
        else:
            sw_v = mh.swap_z2y_val if ax == 1 else mh.swap_z2x_val
            sw_c = mh.swap_z2y_col if ax == 1 else mh.swap_z2x_col
            sparse_ow(inp=mp_re, w_val=sw_v, w_col=sw_c, scale=one, out=rot_re)
            sparse_ow(inp=mp_im, w_val=sw_v, w_col=sw_c, scale=one, out=rot_im)
            mf_re, mf_im = rot_re, rot_im

        sparse_ow(
            inp=mf_re, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=one, out=f_re
        )
        sparse_ow(
            inp=mf_im, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=one, out=f_im
        )

        t2e_rad(
            f_re=f_re_4d,
            f_im=f_im_4d,
            xi_pows=ph.xi_pows,
            kz_rho=ph.kz_rho,
            ch_bits_lsb=mh.ch_bits_lsb,
            c_pos_re=c_pos_re,
            c_pos_im=c_pos_im,
            c_neg_re=c_neg_re,
            c_neg_im=c_neg_im,
        )

        n_exp_ax = prule.mode_counts_by_axis[ax]
        w_re = scratch_pool.get("hp_w_re", (n_b, n_exp_ax), dt)
        w_im = scratch_pool.get("hp_w_im", (n_b, n_exp_ax), dt)
        v_re = scratch_pool.get("hp_v_re", (n_b, n_exp_ax), dt)
        v_im = scratch_pool.get("hp_v_im", (n_b, n_exp_ax), dt)
        d_pos_re = scratch_pool.get("hp_dpr", (n_b, 2, n_lam_p, n_m), dt)
        d_pos_im = scratch_pool.get("hp_dpi", (n_b, 2, n_lam_p, n_m), dt)
        d_neg_re = scratch_pool.get("hp_dnr", (n_b, 2, n_lam_p, n_m), dt)
        d_neg_im = scratch_pool.get("hp_dni", (n_b, 2, n_lam_p, n_m), dt)

        for cone_id, cr_re, cr_im, dr_re, dr_im, is_active in (
            (cone_pos, c_pos_re, c_pos_im, d_pos_re, d_pos_im, has_pos),
            (cone_neg, c_neg_re, c_neg_im, d_neg_re, d_neg_im, has_neg),
        ):
            if not is_active:
                zero_array_native_c(dr_re)
                zero_array_native_c(dr_im)
                continue

            t2e_az(
                c_re=cr_re,
                c_im=cr_im,
                ring_of_mode=ph.ring_of_mode[ax],
                az_re_t=ph.az_t2e_re_t[ax],
                az_im_t=ph.az_t2e_im_t[ax],
                w_re=w_re,
                w_im=w_im,
            )

            csr_c = plan_lv.direct_cones[cone_id]
            assert (
                csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
            )
            e2e_sep(
                w_re=w_re,
                w_im=w_im,
                dec_re_pow=ph.dec_re_pow[ax],
                dec_im_pow=ph.dec_im_pow[ax],
                u_re_pow=ph.u_re_pow[ax],
                u_im_pow=ph.u_im_pow[ax],
                v_re_pow=ph.v_re_pow[ax],
                v_im_pow=ph.v_im_pow[ax],
                cid_du_abs=mh.cid_du_abs[cone_id],
                cid_du_sgn=mh.cid_du_sgn[cone_id],
                cid_dv_abs=mh.cid_dv_abs[cone_id],
                cid_dv_sgn=mh.cid_dv_sgn[cone_id],
                cid_dd_idx=mh.cid_dd3[cone_id],
                pair_sbox=csr_c.pair_sbox_rows,
                pair_cid=csr_c.pair_cid_rows,
                v_re=v_re,
                v_im=v_im,
            )

            e2t_az(
                v_re=v_re,
                v_im=v_im,
                ring_mode_idx=ph.ring_mode_rows[ax],
                az_cos_re=ph.az_e2t_cos_re[ax],
                az_cos_im=ph.az_e2t_cos_im[ax],
                az_sin_re=ph.az_e2t_sin_re[ax],
                az_sin_im=ph.az_e2t_sin_im[ax],
                d_re=dr_re,
                d_im=dr_im,
            )

        e2t_rad(
            d_pos_re=d_pos_re,
            d_pos_im=d_pos_im,
            d_neg_re=d_neg_re,
            d_neg_im=d_neg_im,
            xi_pows=ph.xi_pows,
            kz_rho=ph.kz_rho,
            m_bits_lsb=mh.m_bits_lsb,
            r_valid_m=mh.r_valid_m,
            f_loc_re=f_loc_re_5d,
            f_loc_im=f_loc_im_5d,
        )

        if ax == 0:
            sparse_acc(
                inp=f_loc_re,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_re,
            )
            sparse_acc(
                inp=f_loc_im,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_im,
            )
        else:
            sparse_ow(
                inp=f_loc_re,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_rot_re,
            )
            sparse_ow(
                inp=f_loc_im,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_rot_im,
            )
            sw_tv = mh.swap_y2z_t_val if ax == 1 else mh.swap_x2z_t_val
            sw_tc = mh.swap_y2z_t_col if ax == 1 else mh.swap_x2z_t_col
            sparse_acc(
                inp=loc_rot_re, w_val=sw_tv, w_col=sw_tc, scale=one, out=loc_re
            )
            sparse_acc(
                inp=loc_rot_im, w_val=sw_tv, w_col=sw_tc, scale=one, out=loc_im
            )
