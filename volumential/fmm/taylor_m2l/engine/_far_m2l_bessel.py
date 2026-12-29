# SPDX-License-Identifier: MIT
"""Spherical Bessel plane-wave M2L stage for TaylorM2LFarFieldEngine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from volumential._runtime.device import (
    collect_events,
)
from volumential.fmm.taylor_m2l.engine._schedules import (
    _e2t_bessel_acc_sched,
    _e2t_bessel_ow_sched,
    _require_pyopencl,
    _run_sep_e2e_csr,
    _sparse_acc_sched,
    _sparse_ow_sched,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_1d,
    launch_2d,
    taylor_biharmonic_monopole_csr_schedule,
    taylor_e2e_biharmonic_sep_csr_schedule,
    taylor_e2e_merge_schedule,
    taylor_e2e_split_y_schedule,
    taylor_e2e_split_z_schedule,
    taylor_e2t_azimuthal_rec_schedule,
    taylor_t2e_azimuthal_rec_schedule,
    taylor_t2e_bessel_radial_schedule,
)
from volumential.fmm.taylor_m2l.plans import (
    LevelM2LPlan,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _run_level_bessel_exp_m2l_impl(
    self,
    plan_lv: LevelM2LPlan,
    mp_lev: pyopencl.array.Array,
    loc_lev: pyopencl.array.Array,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Execute orthonormal Legendre Spherical Bessel :math:`2d`-cone M2L."""
    cl, cla = _require_pyopencl()
    assert plan_lv.bessel_ops is not None
    bdev = plan_lv.bessel_ops
    ops = bdev.ops
    queue = self.queue
    alloc = self._mem_pool
    tf = self.config.transform
    dt = self.work_dtype
    n_b = plan_lv.n_src_lev
    n_modes = int(mp_lev.shape[1])
    n_gamma = ops.n_gamma
    n_m = ops.n_m
    n_ch_p = 2 * n_m
    n_lam = ops.rule.n_lam
    is_bih = n_gamma == 4
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    one = dt.type(1.0)
    g_scale = dt.type(ops.global_scale)

    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)

    rot_tmp = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
    loc_rot = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
    c_pos0 = cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
    c_neg0 = cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
    c_pos0_4d = c_pos0.reshape((n_b, n_lam, 2, n_m))
    c_neg0_4d = c_neg0.reshape((n_b, n_lam, 2, n_m))
    if is_bih:
        c_pos1 = cla.empty(
            queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc
        )
        c_neg1 = cla.empty(
            queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc
        )
        c_pos1_4d = c_pos1.reshape((n_b, n_lam, 2, n_m))
        c_neg1_4d = c_neg1.reshape((n_b, n_lam, 2, n_m))
    else:
        c_pos1 = c_neg1 = None
        c_pos1_4d = c_neg1_4d = None

    n_jm = n_lam * n_m

    for ax in range(self.dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        # Step 1a: Orthogonal axis swap (fused with L_z decoupling when active)
        pre_v = bdev.pre_val_dev_by_axis[ax]
        pre_c = bdev.pre_col_dev_by_axis[ax]
        if pre_v is None or pre_c is None:
            mp_frame = mp_lev
        else:
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                tf,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": mp_lev,
                    "w_val": pre_v,
                    "w_col": pre_c,
                    "scale": one,
                    "out": rot_tmp,
                },
                wait_for=[evt],
            )
            mp_frame = rot_tmp

        # Step 1b: Spherical Bessel / 1D-FFT-Bessel radial T2E (+d and -d)
        evt = launch_2d(
            taylor_t2e_bessel_radial_schedule,
            queue,
            tf,
            n_ch_p,
            n_b,
            spec_3,
            {
                "mp_frame": mp_frame,
                "w_ev": bdev.w_ev0_dev,
                "idx_ev": bdev.idx_ev_dev,
                "w_od": bdev.w_od0_dev,
                "idx_od": bdev.idx_od_dev,
                "c_pos": c_pos0,
                "c_neg": c_neg0,
            },
            wait_for=[evt],
        )
        if is_bih:
            assert (
                bdev.w_ev1_dev is not None
                and bdev.w_od1_dev is not None
                and c_pos1 is not None
                and c_neg1 is not None
            )
            evt = launch_2d(
                taylor_t2e_bessel_radial_schedule,
                queue,
                tf,
                n_ch_p,
                n_b,
                spec_3,
                {
                    "mp_frame": mp_frame,
                    "w_ev": bdev.w_ev1_dev,
                    "idx_ev": bdev.idx_ev_dev,
                    "w_od": bdev.w_od1_dev,
                    "idx_od": bdev.idx_od_dev,
                    "c_pos": c_pos1,
                    "c_neg": c_neg1,
                },
                wait_for=[evt],
            )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w0_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        w0_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        v0_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        v0_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        if is_bih:
            w1_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            w1_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            v1_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            v1_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        else:
            w1_re = w1_im = v1_re = v1_im = None

        d_pos0 = cla.empty(
            queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
        )
        d_neg0 = cla.empty(
            queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
        )
        if is_bih:
            d_pos1: pyopencl.array.Array | None = cla.empty(
                queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
            )
            d_neg1: pyopencl.array.Array | None = cla.empty(
                queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
            )
        else:
            d_pos1 = d_neg1 = None

        cone_tuples = (
            (cone_pos, c_pos0_4d, c_pos1_4d, d_pos0, d_pos1, has_pos),
            (cone_neg, c_neg0_4d, c_neg1_4d, d_neg0, d_neg1, has_neg),
        )
        for cone_id, cr0, cr1, dr0, dr1, is_active in cone_tuples:
            if not is_active:
                fill_arrs: list[pyopencl.array.Array] = [dr0]
                dr0.fill(0, queue=queue)
                if is_bih and dr1 is not None:
                    dr1.fill(0, queue=queue)
                    fill_arrs.append(dr1)
                evt = cl.enqueue_marker(
                    queue, wait_for=collect_events([evt], *fill_arrs)
                )
                continue

            # Step 1c: Zero-trig-loop Goertzel-Clenshaw azimuthal synthesis
            evt = launch_2d(
                taylor_t2e_azimuthal_rec_schedule,
                queue,
                tf,
                n_exp_ax,
                n_b,
                spec_3,
                {
                    "c_ring": cr0,
                    "ring_of_mode": bdev.ring_of_mode_dev[ax],
                    "cos_phi": bdev.cos_phi_dev[ax],
                    "sin_phi": bdev.sin_phi_dev[ax],
                    "c2_mode": bdev.c2_mode_dev[ax],
                    "s2_mode": bdev.s2_mode_dev[ax],
                    "sgn2_mode": bdev.sgn2_mode_dev[ax],
                    "coef2_mode": bdev.coef2_mode_dev[ax],
                    "even_m_rev": bdev.even_m_rev_dev,
                    "odd_m_rev": bdev.odd_m_rev_dev,
                    "zero_m": bdev.zero_m_dev,
                    "w_re": w0_re,
                    "w_im": w0_im,
                },
                wait_for=[evt],
            )
            if is_bih:
                assert (
                    cr1 is not None and w1_re is not None and w1_im is not None
                )
                evt = launch_2d(
                    taylor_t2e_azimuthal_rec_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    n_b,
                    spec_3,
                    {
                        "c_ring": cr1,
                        "ring_of_mode": bdev.ring_of_mode_dev[ax],
                        "cos_phi": bdev.cos_phi_dev[ax],
                        "sin_phi": bdev.sin_phi_dev[ax],
                        "c2_mode": bdev.c2_mode_dev[ax],
                        "s2_mode": bdev.s2_mode_dev[ax],
                        "sgn2_mode": bdev.sgn2_mode_dev[ax],
                        "coef2_mode": bdev.coef2_mode_dev[ax],
                        "even_m_rev": bdev.even_m_rev_dev,
                        "odd_m_rev": bdev.odd_m_rev_dev,
                        "zero_m": bdev.zero_m_dev,
                        "w_re": w1_re,
                        "w_im": w1_im,
                    },
                    wait_for=[evt],
                )

            # Step 2: Separable E2E (with CGR99 merge-shift for 2nd-order)
            if is_bih:
                assert (
                    w1_re is not None
                    and w1_im is not None
                    and v1_re is not None
                    and v1_im is not None
                )
                csr_c = plan_lv.direct_cones[cone_id]
                assert (
                    csr_c.pair_sbox_rows is not None
                    and csr_c.pair_cid_rows is not None
                )
                evt = launch_2d(
                    taylor_e2e_biharmonic_sep_csr_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    n_b,
                    spec_3,
                    {
                        "w0_re": w0_re,
                        "w0_im": w0_im,
                        "w1_re": w1_re,
                        "w1_im": w1_im,
                        "f_dd_pow": bdev.f_dd_pow_dev[ax],
                        "dec_pow": bdev.dec_pow_dev[ax],
                        "u_re_pow": bdev.u_re_pow_dev[ax],
                        "u_im_pow": bdev.u_im_pow_dev[ax],
                        "v_re_pow": bdev.v_re_pow_dev[ax],
                        "v_im_pow": bdev.v_im_pow_dev[ax],
                        "cid_du_abs": bdev.cid_du_abs_dev[cone_id],
                        "cid_du_sgn": bdev.cid_du_sgn_dev[cone_id],
                        "cid_dv_abs": bdev.cid_dv_abs_dev[cone_id],
                        "cid_dv_sgn": bdev.cid_dv_sgn_dev[cone_id],
                        "cid_dd_idx": bdev.cid_dd3_dev[cone_id],
                        "pair_sbox": csr_c.pair_sbox_rows,
                        "pair_cid": csr_c.pair_cid_rows,
                        "v0_re": v0_re,
                        "v0_im": v0_im,
                        "v1_re": v1_re,
                        "v1_im": v1_im,
                    },
                    wait_for=[evt],
                )
            else:
                ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
                ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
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
                    evt = launch_2d(
                        taylor_e2e_merge_schedule,
                        queue,
                        tf,
                        n_exp_ax,
                        ms_z.n_src_slabs,
                        spec_3,
                        {
                            "w_re": w0_re,
                            "w_im": w0_im,
                            "slab_children": ms_z.src_children_dev,
                            "slab_valid": ms_z.src_valid_dev,
                            "sh_re": ms_z.merge_re_dev,
                            "sh_im": ms_z.merge_im_dev,
                            "u_re": u_re,
                            "u_im": u_im,
                        },
                        wait_for=[evt],
                    )
                    evt = _run_sep_e2e_csr(
                        queue,
                        u_re,
                        u_im,
                        bdev.dec_pow_dev[ax],
                        bdev.u_re_pow_dev[ax],
                        bdev.u_im_pow_dev[ax],
                        bdev.v_re_pow_dev[ax],
                        bdev.v_im_pow_dev[ax],
                        ms_z.slab_du_abs_dev,
                        ms_z.slab_du_sgn_dev,
                        ms_z.slab_dv_abs_dev,
                        ms_z.slab_dv_sgn_dev,
                        ms_z.slab_dd3_dev,
                        ms_z.slab_sbox_rows,
                        ms_z.slab_cid_rows,
                        q_re,
                        q_im,
                        use_fp16_storage=self._use_fp16_e2e,
                        transform=tf,
                        allocator=alloc,
                        wait_for=[evt],
                    )
                    evt = launch_2d(
                        taylor_e2e_split_z_schedule,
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
                            "v_re": v0_re,
                            "v_im": v0_im,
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
                    evt = launch_2d(
                        taylor_e2e_merge_schedule,
                        queue,
                        tf,
                        n_exp_ax,
                        ms_y.n_src_slabs,
                        spec_3,
                        {
                            "w_re": w0_re,
                            "w_im": w0_im,
                            "slab_children": ms_y.src_children_dev,
                            "slab_valid": ms_y.src_valid_dev,
                            "sh_re": ms_y.merge_re_dev,
                            "sh_im": ms_y.merge_im_dev,
                            "u_re": u_re,
                            "u_im": u_im,
                        },
                        wait_for=[evt],
                    )
                    evt = _run_sep_e2e_csr(
                        queue,
                        u_re,
                        u_im,
                        bdev.dec_pow_dev[ax],
                        bdev.u_re_pow_dev[ax],
                        bdev.u_im_pow_dev[ax],
                        bdev.v_re_pow_dev[ax],
                        bdev.v_im_pow_dev[ax],
                        ms_y.slab_du_abs_dev,
                        ms_y.slab_du_sgn_dev,
                        ms_y.slab_dv_abs_dev,
                        ms_y.slab_dv_sgn_dev,
                        ms_y.slab_dd3_dev,
                        ms_y.slab_sbox_rows,
                        ms_y.slab_cid_rows,
                        q_re,
                        q_im,
                        use_fp16_storage=self._use_fp16_e2e,
                        transform=tf,
                        allocator=alloc,
                        wait_for=[evt],
                    )
                    evt = launch_2d(
                        taylor_e2e_split_y_schedule,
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
                            "v_re": v0_re,
                            "v_im": v0_im,
                        },
                        wait_for=[evt],
                    )
                    del u_re, u_im, q_re, q_im
                else:
                    csr_c = plan_lv.direct_cones[cone_id]
                    assert (
                        csr_c.pair_sbox_rows is not None
                        and csr_c.pair_cid_rows is not None
                    )
                    evt = _run_sep_e2e_csr(
                        queue,
                        w0_re,
                        w0_im,
                        bdev.dec_pow_dev[ax],
                        bdev.u_re_pow_dev[ax],
                        bdev.u_im_pow_dev[ax],
                        bdev.v_re_pow_dev[ax],
                        bdev.v_im_pow_dev[ax],
                        bdev.cid_du_abs_dev[cone_id],
                        bdev.cid_du_sgn_dev[cone_id],
                        bdev.cid_dv_abs_dev[cone_id],
                        bdev.cid_dv_sgn_dev[cone_id],
                        bdev.cid_dd3_dev[cone_id],
                        csr_c.pair_sbox_rows,
                        csr_c.pair_cid_rows,
                        v0_re,
                        v0_im,
                        use_fp16_storage=self._use_fp16_e2e,
                        transform=tf,
                        allocator=alloc,
                        wait_for=[evt],
                    )

            # Step 3a: Single-launch Reinsch Goertzel-Clenshaw adjoint E2T
            evt = launch_2d(
                taylor_e2t_azimuthal_rec_schedule,
                queue,
                tf,
                n_jm,
                n_b,
                spec_3,
                {
                    "v_re": v0_re,
                    "v_im": v0_im,
                    "ring_mode_rev_idx": bdev.ring_mode_rev_idx_dev[ax],
                    "ring_valid": bdev.ring_valid_dev[ax],
                    "jm_ring": bdev.jm_ring_dev,
                    "jm_is_odd": bdev.jm_is_odd_dev,
                    "reinsch_coeff": bdev.e2t_reinsch_coeff_dev[ax],
                    "reinsch_sgn": bdev.e2t_reinsch_sgn_dev[ax],
                    "cos_out_scale": bdev.e2t_cos_out_scale_dev[ax],
                    "sin_out_scale": bdev.e2t_sin_out_scale_dev[ax],
                    "d_out": dr0.reshape((n_b, 2, n_jm)),
                },
                wait_for=[evt],
            )
            if is_bih:
                assert (
                    v1_re is not None and v1_im is not None and dr1 is not None
                )
                evt = launch_2d(
                    taylor_e2t_azimuthal_rec_schedule,
                    queue,
                    tf,
                    n_jm,
                    n_b,
                    spec_3,
                    {
                        "v_re": v1_re,
                        "v_im": v1_im,
                        "ring_mode_rev_idx": bdev.ring_mode_rev_idx_dev[ax],
                        "ring_valid": bdev.ring_valid_dev[ax],
                        "jm_ring": bdev.jm_ring_dev,
                        "jm_is_odd": bdev.jm_is_odd_dev,
                        "reinsch_coeff": bdev.e2t_reinsch_coeff_dev[ax],
                        "reinsch_sgn": bdev.e2t_reinsch_sgn_dev[ax],
                        "cos_out_scale": bdev.e2t_cos_out_scale_dev[ax],
                        "sin_out_scale": bdev.e2t_sin_out_scale_dev[ax],
                        "d_out": dr1.reshape((n_b, 2, n_jm)),
                    },
                    wait_for=[evt],
                )

        del w0_re, w0_im, v0_re, v0_im
        if is_bih:
            del w1_re, w1_im, v1_re, v1_im

        # Step 3b: Spherical Bessel radial E2T + orthogonal inverse swap
        post_v = bdev.post_val_dev_by_axis[ax]
        post_c = bdev.post_col_dev_by_axis[ax]
        if post_v is None or post_c is None:
            evt = launch_2d(
                _e2t_bessel_acc_sched,
                queue,
                tf,
                n_modes,
                n_b,
                spec_3,
                {
                    "d_pos": d_pos0,
                    "d_neg": d_neg0,
                    "w_e2t": bdev.e2t_w0_dev,
                    "ch_cs": bdev.e2t_cs_dev,
                    "ch_m": bdev.e2t_m_dev,
                    "pz_sgn": bdev.e2t_pz_sgn_dev,
                    "scale": g_scale,
                    "loc_out": loc_lev,
                },
                wait_for=[evt],
            )
            if is_bih:
                assert (
                    bdev.e2t_w1_dev is not None
                    and d_pos1 is not None
                    and d_neg1 is not None
                )
                evt = launch_2d(
                    _e2t_bessel_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "d_pos": d_pos1,
                        "d_neg": d_neg1,
                        "w_e2t": bdev.e2t_w1_dev,
                        "ch_cs": bdev.e2t_cs_dev,
                        "ch_m": bdev.e2t_m_dev,
                        "pz_sgn": bdev.e2t_pz_sgn_dev,
                        "scale": g_scale,
                        "loc_out": loc_lev,
                    },
                    wait_for=[evt],
                )
        else:
            evt = launch_2d(
                _e2t_bessel_ow_sched,
                queue,
                tf,
                n_modes,
                n_b,
                spec_3,
                {
                    "d_pos": d_pos0,
                    "d_neg": d_neg0,
                    "w_e2t": bdev.e2t_w0_dev,
                    "ch_cs": bdev.e2t_cs_dev,
                    "ch_m": bdev.e2t_m_dev,
                    "pz_sgn": bdev.e2t_pz_sgn_dev,
                    "scale": g_scale,
                    "loc_out": loc_rot,
                },
                wait_for=[evt],
            )
            if is_bih:
                assert (
                    bdev.e2t_w1_dev is not None
                    and d_pos1 is not None
                    and d_neg1 is not None
                )
                evt = launch_2d(
                    _e2t_bessel_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "d_pos": d_pos1,
                        "d_neg": d_neg1,
                        "w_e2t": bdev.e2t_w1_dev,
                        "ch_cs": bdev.e2t_cs_dev,
                        "ch_m": bdev.e2t_m_dev,
                        "pz_sgn": bdev.e2t_pz_sgn_dev,
                        "scale": g_scale,
                        "loc_out": loc_rot,
                    },
                    wait_for=[evt],
                )
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                tf,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": loc_rot,
                    "w_val": post_v,
                    "w_col": post_c,
                    "scale": one,
                    "out": loc_lev,
                },
                wait_for=[evt],
            )

        del d_pos0, d_neg0
        if is_bih:
            del d_pos1, d_neg1

    if (
        abs(ops.monopole_const) > 0.0
        and plan_lv.all_cousins_sbox_rows is not None
    ):
        const_sc = dt.type(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        evt = launch_1d(
            taylor_biharmonic_monopole_csr_schedule,
            queue,
            tf,
            spec_3,
            {
                "mpole": mp_lev,
                "pair_sbox": plan_lv.all_cousins_sbox_rows,
                "zero_mode": bdev.zero_mode_dev,
                "const_scale": const_sc,
                "loc": loc_lev,
            },
            wait_for=[evt],
        )

    del rot_tmp, loc_rot, c_pos0, c_neg0
    if is_bih:
        del c_pos1, c_neg1
    loc_lev.add_event(evt)
    return evt
