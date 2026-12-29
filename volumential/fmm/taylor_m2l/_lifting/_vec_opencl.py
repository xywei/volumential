# SPDX-License-Identifier: MIT
"""OpenCL shared-T2E/E2E vector lifted M2L level execution."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from volumential._runtime.device import collect_events
from volumential.fmm.taylor_m2l._lifting._kernels import (
    _lift_1ch_acc_sched,
    _lift_2ch_acc_sched,
    taylor_exp_lift_1ch_schedule,
    taylor_exp_lift_2ch_schedule,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_1d,
    launch_2d,
    taylor_biharmonic_monopole_csr_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

    from volumential.fmm.taylor_m2l._lifting._engine import (
        VectorLiftedTaylorM2LEngine,
    )


def _run_level_vec_m2l_opencl_impl(
    self: VectorLiftedTaylorM2LEngine,
    level: int,
    mp_list: Sequence[pyopencl.array.Array],
    loc_list: Sequence[pyopencl.array.Array],
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Run shared-``T2E``/``E2E`` vector lifted M2L on OpenCL for *level*."""
    import pyopencl as cl
    import pyopencl.array as cla

    from volumential.fmm.taylor_m2l.engine import (
        _run_sep_e2e_csr,
        _sparse_acc_sched,
        _sparse_ow_sched,
    )
    from volumential.fmm.taylor_m2l.kernels import (
        taylor_e2e_biharmonic_sep_csr_schedule,
        taylor_e2e_merge_schedule,
        taylor_e2e_split_y_schedule,
        taylor_e2e_split_z_schedule,
        taylor_e2t_azimuthal_rec_schedule,
        taylor_e2t_biharmonic_radial_horner_schedule,
        taylor_e2t_radial_horner_schedule,
        taylor_t2e_azimuthal_rec_schedule,
        taylor_t2e_biharmonic_radial_horner_schedule,
        taylor_t2e_radial_horner_schedule,
    )

    plan_lv = self._anchor._get_m2l_level_plan(level)
    if not plan_lv.has_work:
        return cl.enqueue_marker(self.queue, wait_for=list(wait_for) or None)
    assert plan_lv.monomial_ops is not None
    mdev = plan_lv.monomial_ops
    ops = mdev.ops
    vtbl = self._get_vec_tables(level)
    queue = self.queue
    alloc = self._anchor._mem_pool
    tf = self.config.transform
    dt = self.work_dtype
    n_b = plan_lv.n_src_lev
    n_modes = self.n_modes
    n_gamma = ops.n_gamma
    n_m = ops.n_m
    n_ch_p = 2 * n_m
    n_rad = ops.n_rad_slots
    n_lam = ops.rule.n_lam
    n_f = n_gamma * n_rad * n_ch_p
    is_bih = self.n_channels == 2
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    one = dt.type(1.0)
    g_scale = dt.type(vtbl.global_scale)
    n_jm = n_lam * n_m

    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
    rot_tmp = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
    loc_rot = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
    f_buf = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=alloc)
    f_loc = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=alloc)
    f_buf_4d = f_buf.reshape((n_b, n_gamma, n_rad, n_ch_p))
    f_loc_5d = f_loc.reshape((n_b, n_gamma, n_rad, 2, n_m))

    c_pos0_l = [
        cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
        for _ in range(self.n_src)
    ]
    c_neg0_l = [
        cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
        for _ in range(self.n_src)
    ]
    c_pos1_l = (
        [
            cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
            for _ in range(self.n_src)
        ]
        if is_bih
        else None
    )
    c_neg1_l = (
        [
            cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
            for _ in range(self.n_src)
        ]
        if is_bih
        else None
    )

    for ax in range(self.dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        # Step 1a-c: Shared scalar T2E radial across n_src source components
        for j in range(self.n_src):
            if ax == 0:
                mp_frame = mp_list[j]
            else:
                sw_v = (
                    mdev.swap_z2y_val_dev if ax == 1 else mdev.swap_z2x_val_dev
                )
                sw_c = (
                    mdev.swap_z2y_col_dev if ax == 1 else mdev.swap_z2x_col_dev
                )
                evt = launch_2d(
                    _sparse_ow_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": mp_list[j],
                        "w_val": sw_v,
                        "w_col": sw_c,
                        "scale": one,
                        "out": rot_tmp,
                    },
                    wait_for=[evt],
                )
                mp_frame = rot_tmp

            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                tf,
                n_f,
                n_b,
                spec_3,
                {
                    "inp": mp_frame,
                    "w_val": mdev.c2f_val_dev,
                    "w_col": mdev.c2f_col_dev,
                    "scale": one,
                    "out": f_buf,
                },
                wait_for=[evt],
            )
            if not is_bih:
                evt = launch_2d(
                    taylor_t2e_radial_horner_schedule,
                    queue,
                    tf,
                    n_ch_p,
                    n_b,
                    spec_3,
                    {
                        "f_buf": f_buf_4d,
                        "lam_pows": mdev.lam_pows_dev,
                        "s_rho": mdev.s_rho_dev,
                        "ch_bits_lsb": mdev.ch_bits_lsb_dev,
                        "c_pos": c_pos0_l[j],
                        "c_neg": c_neg0_l[j],
                    },
                    wait_for=[evt],
                )
            else:
                assert c_pos1_l is not None and c_neg1_l is not None
                evt = launch_2d(
                    taylor_t2e_biharmonic_radial_horner_schedule,
                    queue,
                    tf,
                    n_ch_p,
                    n_b,
                    spec_3,
                    {
                        "f_buf": f_buf_4d,
                        "lam_pows": mdev.lam_pows_dev,
                        "s_rho": mdev.s_rho_dev,
                        "ch_bits_lsb": mdev.ch_bits_lsb_dev,
                        "c_pos0": c_pos0_l[j],
                        "c_neg0": c_neg0_l[j],
                        "c_pos1": c_pos1_l[j],
                        "c_neg1": c_neg1_l[j],
                    },
                    wait_for=[evt],
                )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w0_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        w0_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
        v0_re_src = [
            cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            for _ in range(self.n_src)
        ]
        v0_im_src = [
            cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            for _ in range(self.n_src)
        ]
        o0_re_out = [
            cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            for _ in range(self.n_out)
        ]
        o0_im_out = [
            cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            for _ in range(self.n_out)
        ]
        if is_bih:
            w1_re: pyopencl.array.Array | None = cla.empty(
                queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc
            )
            w1_im: pyopencl.array.Array | None = cla.empty(
                queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc
            )
            v1_re_src: list[pyopencl.array.Array] | None = [
                cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                for _ in range(self.n_src)
            ]
            v1_im_src: list[pyopencl.array.Array] | None = [
                cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                for _ in range(self.n_src)
            ]
            o1_re_out: list[pyopencl.array.Array] | None = [
                cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                for _ in range(self.n_out)
            ]
            o1_im_out: list[pyopencl.array.Array] | None = [
                cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                for _ in range(self.n_out)
            ]
        else:
            w1_re = w1_im = v1_re_src = v1_im_src = o1_re_out = o1_im_out = None

        d_pos0_out = [
            cla.empty(queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc)
            for _ in range(self.n_out)
        ]
        d_neg0_out = [
            cla.empty(queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc)
            for _ in range(self.n_out)
        ]
        d_pos1_out = (
            [
                cla.empty(
                    queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
                )
                for _ in range(self.n_out)
            ]
            if is_bih
            else None
        )
        d_neg1_out = (
            [
                cla.empty(
                    queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
                )
                for _ in range(self.n_out)
            ]
            if is_bih
            else None
        )

        for cone_id, c0_list, c1_list, d0_list, d1_list, is_active in (
            (cone_pos, c_pos0_l, c_pos1_l, d_pos0_out, d_pos1_out, has_pos),
            (cone_neg, c_neg0_l, c_neg1_l, d_neg0_out, d_neg1_out, has_neg),
        ):
            if not is_active:
                fills: list[pyopencl.array.Array] = []
                for i in range(self.n_out):
                    d0_list[i].fill(0, queue=queue)
                    fills.append(d0_list[i])
                    if is_bih and d1_list is not None:
                        d1_list[i].fill(0, queue=queue)
                        fills.append(d1_list[i])
                evt = cl.enqueue_marker(
                    queue, wait_for=collect_events([evt], *fills)
                )
                continue

            # Step 1d + Step 2: ONE scalar T2E & E2E per source component j
            for j in range(self.n_src):
                v0r_j = v0_re_src[j]
                v0i_j = v0_im_src[j]
                evt = launch_2d(
                    taylor_t2e_azimuthal_rec_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    n_b,
                    spec_3,
                    {
                        "c_ring": c0_list[j].reshape((n_b, n_lam, 2, n_m)),
                        "ring_of_mode": mdev.ring_of_mode_dev[ax],
                        "cos_phi": mdev.cos_phi_dev[ax],
                        "sin_phi": mdev.sin_phi_dev[ax],
                        "c2_mode": mdev.c2_mode_dev[ax],
                        "s2_mode": mdev.s2_mode_dev[ax],
                        "sgn2_mode": mdev.sgn2_mode_dev[ax],
                        "coef2_mode": mdev.coef2_mode_dev[ax],
                        "even_m_rev": mdev.even_m_rev_dev,
                        "odd_m_rev": mdev.odd_m_rev_dev,
                        "zero_m": mdev.zero_m_dev,
                        "w_re": w0_re,
                        "w_im": w0_im,
                    },
                    wait_for=[evt],
                )
                if is_bih:
                    assert (
                        c1_list is not None
                        and w1_re is not None
                        and w1_im is not None
                        and v1_re_src is not None
                        and v1_im_src is not None
                    )
                    evt = launch_2d(
                        taylor_t2e_azimuthal_rec_schedule,
                        queue,
                        tf,
                        n_exp_ax,
                        n_b,
                        spec_3,
                        {
                            "c_ring": c1_list[j].reshape((n_b, n_lam, 2, n_m)),
                            "ring_of_mode": mdev.ring_of_mode_dev[ax],
                            "cos_phi": mdev.cos_phi_dev[ax],
                            "sin_phi": mdev.sin_phi_dev[ax],
                            "c2_mode": mdev.c2_mode_dev[ax],
                            "s2_mode": mdev.s2_mode_dev[ax],
                            "sgn2_mode": mdev.sgn2_mode_dev[ax],
                            "coef2_mode": mdev.coef2_mode_dev[ax],
                            "even_m_rev": mdev.even_m_rev_dev,
                            "odd_m_rev": mdev.odd_m_rev_dev,
                            "zero_m": mdev.zero_m_dev,
                            "w_re": w1_re,
                            "w_im": w1_im,
                        },
                        wait_for=[evt],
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
                            "f_dd_pow": mdev.f_dd_pow_dev[ax],
                            "dec_pow": mdev.dec_pow_dev[ax],
                            "u_re_pow": mdev.u_re_pow_dev[ax],
                            "u_im_pow": mdev.u_im_pow_dev[ax],
                            "v_re_pow": mdev.v_re_pow_dev[ax],
                            "v_im_pow": mdev.v_im_pow_dev[ax],
                            "cid_du_abs": mdev.cid_du_abs_dev[cone_id],
                            "cid_du_sgn": mdev.cid_du_sgn_dev[cone_id],
                            "cid_dv_abs": mdev.cid_dv_abs_dev[cone_id],
                            "cid_dv_sgn": mdev.cid_dv_sgn_dev[cone_id],
                            "cid_dd_idx": mdev.cid_dd3_dev[cone_id],
                            "pair_sbox": csr_c.pair_sbox_rows,
                            "pair_cid": csr_c.pair_cid_rows,
                            "v0_re": v0r_j,
                            "v0_im": v0i_j,
                            "v1_re": v1_re_src[j],
                            "v1_im": v1_im_src[j],
                        },
                        wait_for=[evt],
                    )
                else:
                    ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
                    ms_y = (
                        plan_lv.merge_y[cone_id - 2]
                        if 2 <= cone_id < 4
                        else None
                    )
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
                            mdev.dec_pow_dev[ax],
                            mdev.u_re_pow_dev[ax],
                            mdev.u_im_pow_dev[ax],
                            mdev.v_re_pow_dev[ax],
                            mdev.v_im_pow_dev[ax],
                            ms_z.slab_du_abs_dev,
                            ms_z.slab_du_sgn_dev,
                            ms_z.slab_dv_abs_dev,
                            ms_z.slab_dv_sgn_dev,
                            ms_z.slab_dd3_dev,
                            ms_z.slab_sbox_rows,
                            ms_z.slab_cid_rows,
                            q_re,
                            q_im,
                            use_fp16_storage=False,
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
                                "v_re": v0r_j,
                                "v_im": v0i_j,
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
                            mdev.dec_pow_dev[ax],
                            mdev.u_re_pow_dev[ax],
                            mdev.u_im_pow_dev[ax],
                            mdev.v_re_pow_dev[ax],
                            mdev.v_im_pow_dev[ax],
                            ms_y.slab_du_abs_dev,
                            ms_y.slab_du_sgn_dev,
                            ms_y.slab_dv_abs_dev,
                            ms_y.slab_dv_sgn_dev,
                            ms_y.slab_dd3_dev,
                            ms_y.slab_sbox_rows,
                            ms_y.slab_cid_rows,
                            q_re,
                            q_im,
                            use_fp16_storage=False,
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
                                "v_re": v0r_j,
                                "v_im": v0i_j,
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
                            mdev.dec_pow_dev[ax],
                            mdev.u_re_pow_dev[ax],
                            mdev.u_im_pow_dev[ax],
                            mdev.v_re_pow_dev[ax],
                            mdev.v_im_pow_dev[ax],
                            mdev.cid_du_abs_dev[cone_id],
                            mdev.cid_du_sgn_dev[cone_id],
                            mdev.cid_dv_abs_dev[cone_id],
                            mdev.cid_dv_sgn_dev[cone_id],
                            mdev.cid_dd3_dev[cone_id],
                            csr_c.pair_sbox_rows,
                            csr_c.pair_cid_rows,
                            v0r_j,
                            v0i_j,
                            use_fp16_storage=False,
                            transform=tf,
                            allocator=alloc,
                            wait_for=[evt],
                        )

            # Step 2b: Symbolic vector lifting contraction across (i, j)
            if not is_bih:
                s00r_g = vtbl.s00_re_dev_grid[cone_id]
                s00i_g = vtbl.s00_im_dev_grid[cone_id]
                for i in range(self.n_out):
                    for j in range(self.n_src):
                        sched_fn = (
                            _lift_1ch_acc_sched
                            if j > 0
                            else taylor_exp_lift_1ch_schedule
                        )
                        evt = launch_2d(
                            sched_fn,
                            queue,
                            tf,
                            n_exp_ax,
                            n_b,
                            spec_3,
                            {
                                "v_re": v0_re_src[j],
                                "v_im": v0_im_src[j],
                                "sym_re": s00r_g[i][j],
                                "sym_im": s00i_g[i][j],
                                "out_re": o0_re_out[i],
                                "out_im": o0_im_out[i],
                            },
                            wait_for=[evt],
                        )
            else:
                assert (
                    v1_re_src is not None
                    and v1_im_src is not None
                    and o1_re_out is not None
                    and o1_im_out is not None
                )
                s00r_g = vtbl.s00_re_dev_grid[cone_id]
                s00i_g = vtbl.s00_im_dev_grid[cone_id]
                s01r_g = vtbl.s01_re_dev_grid[cone_id]
                s01i_g = vtbl.s01_im_dev_grid[cone_id]
                s11r_g = vtbl.s11_re_dev_grid[cone_id]
                s11i_g = vtbl.s11_im_dev_grid[cone_id]
                assert (
                    s01r_g is not None
                    and s01i_g is not None
                    and s11r_g is not None
                    and s11i_g is not None
                )
                for i in range(self.n_out):
                    for j in range(self.n_src):
                        sched_fn = (
                            _lift_2ch_acc_sched
                            if j > 0
                            else taylor_exp_lift_2ch_schedule
                        )
                        evt = launch_2d(
                            sched_fn,
                            queue,
                            tf,
                            n_exp_ax,
                            n_b,
                            spec_3,
                            {
                                "v0_re": v0_re_src[j],
                                "v0_im": v0_im_src[j],
                                "v1_re": v1_re_src[j],
                                "v1_im": v1_im_src[j],
                                "s00_re": s00r_g[i][j],
                                "s00_im": s00i_g[i][j],
                                "s01_re": s01r_g[i][j],
                                "s01_im": s01i_g[i][j],
                                "s11_re": s11r_g[i][j],
                                "s11_im": s11i_g[i][j],
                                "o0_re": o0_re_out[i],
                                "o0_im": o0_im_out[i],
                                "o1_re": o1_re_out[i],
                                "o1_im": o1_im_out[i],
                            },
                            wait_for=[evt],
                        )

            # Step 3a: Adjoint azimuthal E2T once per output component i
            for i in range(self.n_out):
                evt = launch_2d(
                    taylor_e2t_azimuthal_rec_schedule,
                    queue,
                    tf,
                    n_jm,
                    n_b,
                    spec_3,
                    {
                        "v_re": o0_re_out[i],
                        "v_im": o0_im_out[i],
                        "ring_mode_rev_idx": mdev.ring_mode_rev_idx_dev[ax],
                        "ring_valid": mdev.ring_valid_dev[ax],
                        "jm_ring": mdev.jm_ring_dev,
                        "jm_is_odd": mdev.jm_is_odd_dev,
                        "reinsch_coeff": mdev.e2t_reinsch_coeff_dev[ax],
                        "reinsch_sgn": mdev.e2t_reinsch_sgn_dev[ax],
                        "cos_out_scale": mdev.e2t_cos_out_scale_dev[ax],
                        "sin_out_scale": mdev.e2t_sin_out_scale_dev[ax],
                        "d_out": d0_list[i].reshape((n_b, 2, n_jm)),
                    },
                    wait_for=[evt],
                )
                if is_bih:
                    assert (
                        o1_re_out is not None
                        and o1_im_out is not None
                        and d1_list is not None
                    )
                    evt = launch_2d(
                        taylor_e2t_azimuthal_rec_schedule,
                        queue,
                        tf,
                        n_jm,
                        n_b,
                        spec_3,
                        {
                            "v_re": o1_re_out[i],
                            "v_im": o1_im_out[i],
                            "ring_mode_rev_idx": mdev.ring_mode_rev_idx_dev[ax],
                            "ring_valid": mdev.ring_valid_dev[ax],
                            "jm_ring": mdev.jm_ring_dev,
                            "jm_is_odd": mdev.jm_is_odd_dev,
                            "reinsch_coeff": mdev.e2t_reinsch_coeff_dev[ax],
                            "reinsch_sgn": mdev.e2t_reinsch_sgn_dev[ax],
                            "cos_out_scale": mdev.e2t_cos_out_scale_dev[ax],
                            "sin_out_scale": mdev.e2t_sin_out_scale_dev[ax],
                            "d_out": d1_list[i].reshape((n_b, 2, n_jm)),
                        },
                        wait_for=[evt],
                    )

        del w0_re, w0_im, v0_re_src, v0_im_src, o0_re_out, o0_im_out
        if is_bih:
            del w1_re, w1_im, v1_re_src, v1_im_src, o1_re_out, o1_im_out

        # Step 3b-c: Radial E2T + F2C + inverse swap once per output i
        for i in range(self.n_out):
            if not is_bih:
                evt = launch_2d(
                    taylor_e2t_radial_horner_schedule,
                    queue,
                    tf,
                    n_m,
                    n_b,
                    spec_3,
                    {
                        "d_pos": d_pos0_out[i],
                        "d_neg": d_neg0_out[i],
                        "lam_pows": mdev.lam_pows_dev,
                        "s_rho": mdev.s_rho_dev,
                        "m_bits_lsb": mdev.m_bits_lsb_dev,
                        "r_valid_m": mdev.r_valid_m_dev,
                        "f_loc": f_loc_5d,
                    },
                    wait_for=[evt],
                )
            else:
                assert d_pos1_out is not None and d_neg1_out is not None
                evt = launch_2d(
                    taylor_e2t_biharmonic_radial_horner_schedule,
                    queue,
                    tf,
                    n_m,
                    n_b,
                    spec_3,
                    {
                        "d_pos0": d_pos0_out[i],
                        "d_neg0": d_neg0_out[i],
                        "d_pos1": d_pos1_out[i],
                        "d_neg1": d_neg1_out[i],
                        "lam_pows": mdev.lam_pows_dev,
                        "s_rho": mdev.s_rho_dev,
                        "m_bits_lsb": mdev.m_bits_lsb_dev,
                        "r_valid_m": mdev.r_valid_m_dev,
                        "f_loc": f_loc_5d,
                    },
                    wait_for=[evt],
                )
            if ax == 0:
                evt = launch_2d(
                    _sparse_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": f_loc,
                        "w_val": mdev.f2c_val_dev,
                        "w_col": mdev.f2c_col_dev,
                        "scale": g_scale,
                        "out": loc_list[i],
                    },
                    wait_for=[evt],
                )
            else:
                evt = launch_2d(
                    _sparse_ow_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": f_loc,
                        "w_val": mdev.f2c_val_dev,
                        "w_col": mdev.f2c_col_dev,
                        "scale": g_scale,
                        "out": loc_rot,
                    },
                    wait_for=[evt],
                )
                sw_tv = (
                    mdev.swap_y2z_t_val_dev
                    if ax == 1
                    else mdev.swap_x2z_t_val_dev
                )
                sw_tc = (
                    mdev.swap_y2z_t_col_dev
                    if ax == 1
                    else mdev.swap_x2z_t_col_dev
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
                        "w_val": sw_tv,
                        "w_col": sw_tc,
                        "scale": one,
                        "out": loc_list[i],
                    },
                    wait_for=[evt],
                )

        del d_pos0_out, d_neg0_out
        if is_bih:
            del d_pos1_out, d_neg1_out

    # Per-cone analytic monopole constants (2D Stokeslet / Elasticity)
    b_norm_sq = float(ops.monopole_b_norm) ** 2
    for c_id, m_mat in enumerate(vtbl.monopole_const_by_cone):
        csr_c = plan_lv.direct_cones[c_id]
        if csr_c.n_pairs == 0 or csr_c.pair_sbox_rows is None:
            continue
        for i in range(self.n_out):
            for j in range(self.n_src):
                mc = float(m_mat[i, j])
                if abs(mc) <= 0.0:
                    continue
                const_sc = dt.type(vtbl.global_scale * mc * b_norm_sq)
                evt = launch_1d(
                    taylor_biharmonic_monopole_csr_schedule,
                    queue,
                    tf,
                    spec_3,
                    {
                        "mpole": mp_list[j],
                        "pair_sbox": csr_c.pair_sbox_rows,
                        "zero_mode": mdev.zero_mode_dev,
                        "const_scale": const_sc,
                        "loc": loc_list[i],
                    },
                    wait_for=[evt],
                )

    del rot_tmp, loc_rot, f_buf, f_loc, c_pos0_l, c_neg0_l
    if is_bih:
        del c_pos1_l, c_neg1_l
    for arr in loc_list:
        arr.add_event(evt)
    return evt
