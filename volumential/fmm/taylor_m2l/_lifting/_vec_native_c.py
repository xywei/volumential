# SPDX-License-Identifier: MIT
"""Native-C AVX-512 shared-T2E/E2E vector lifted M2L level execution."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from volumential._runtime.native_c_backend import zero_array_native_c
from volumential.fmm.taylor_m2l._lifting._kernels import (
    _lift_1ch_vec_c_knl,
    _lift_2ch_vec_c_knl,
)


if TYPE_CHECKING:
    from volumential.fmm.taylor_m2l._lifting._engine import (
        VectorLiftedTaylorM2LEngine,
    )


def _run_level_vec_m2l_native_c_impl(
    self: VectorLiftedTaylorM2LEngine,
    level: int,
    mp_list: Sequence[np.ndarray],
    loc_list: Sequence[np.ndarray],
) -> None:
    """Run shared-``T2E``/``E2E`` vector lifted M2L on Native-C AVX-512."""
    from volumential.fmm.taylor_m2l._native_c import (
        _bih_monopole_knl,
        _e2e_bih_sep_knl,
        _e2e_merge_knl,
        _e2e_split_y_knl,
        _e2e_split_z_knl,
        _e2t_azimuthal_knl,
        _e2t_radial_knl,
        _mirror_level_m2l_plan,
        _run_sep_e2e_csr_native_c,
        _sparse_apply_knl,
        _t2e_azimuthal_knl,
        _t2e_radial_knl,
    )

    plan_lv_dev = self._anchor._get_m2l_level_plan(level)
    plan_lv = _mirror_level_m2l_plan(self.queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.monomial_ops is not None
    mh = plan_lv.monomial_ops
    ops = mh.ops
    vtbl = self._get_vec_tables(level)
    dt = np.dtype(mh.work_dtype)
    dt_str = dt.str
    n_b = plan_lv.n_src_lev
    n_modes = self.n_modes
    n_gamma = ops.n_gamma
    n_m = ops.n_m
    n_ch_p = 2 * n_m
    n_rad = ops.n_rad_slots
    n_lam = ops.rule.n_lam
    n_f = n_gamma * n_rad * n_ch_p
    is_bih = self.n_channels == 2
    one = 1.0
    g_scale = float(vtbl.global_scale)
    sp = self._nc_scratch

    sparse_ow = _sparse_apply_knl(dt_str, False)
    sparse_acc = _sparse_apply_knl(dt_str, True)
    t2e_rad = _t2e_radial_knl(dt_str, is_bih)
    t2e_az = _t2e_azimuthal_knl(dt_str)
    e2t_az = _e2t_azimuthal_knl(dt_str)
    e2t_rad = _e2t_radial_knl(dt_str, is_bih)

    rot_tmp = sp.get("vec_rot_tmp", (n_b, n_modes), dt)
    loc_rot = sp.get("vec_loc_rot", (n_b, n_modes), dt)
    f_buf = sp.get("vec_f_buf", (n_b, n_f), dt)
    f_loc = sp.get("vec_f_loc", (n_b, n_f), dt)
    f_buf_4d = f_buf.reshape((n_b, n_gamma, n_rad, n_ch_p))
    f_loc_5d = f_loc.reshape((n_b, n_gamma, n_rad, 2, n_m))

    c_pos0_l = [
        sp.get(f"vec_cp0_{j}", (n_b, n_lam, n_ch_p), dt)
        for j in range(self.n_src)
    ]
    c_neg0_l = [
        sp.get(f"vec_cn0_{j}", (n_b, n_lam, n_ch_p), dt)
        for j in range(self.n_src)
    ]
    c_pos1_l = (
        [
            sp.get(f"vec_cp1_{j}", (n_b, n_lam, n_ch_p), dt)
            for j in range(self.n_src)
        ]
        if is_bih
        else None
    )
    c_neg1_l = (
        [
            sp.get(f"vec_cn1_{j}", (n_b, n_lam, n_ch_p), dt)
            for j in range(self.n_src)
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

        for j in range(self.n_src):
            if ax == 0:
                mp_frame = mp_list[j]
            else:
                sw_v = mh.swap_z2y_val if ax == 1 else mh.swap_z2x_val
                sw_c = mh.swap_z2y_col if ax == 1 else mh.swap_z2x_col
                sparse_ow(
                    inp=mp_list[j],
                    w_val=sw_v,
                    w_col=sw_c,
                    scale=one,
                    out=rot_tmp,
                )
                mp_frame = rot_tmp
            sparse_ow(
                inp=mp_frame,
                w_val=mh.c2f_val,
                w_col=mh.c2f_col,
                scale=one,
                out=f_buf,
            )
            if not is_bih:
                t2e_rad(
                    f_buf=f_buf_4d,
                    lam_pows=mh.lam_pows,
                    s_rho=mh.s_rho,
                    ch_bits_lsb=mh.ch_bits_lsb,
                    c_pos=c_pos0_l[j],
                    c_neg=c_neg0_l[j],
                )
            else:
                assert c_pos1_l is not None and c_neg1_l is not None
                t2e_rad(
                    f_buf=f_buf_4d,
                    lam_pows=mh.lam_pows,
                    s_rho=mh.s_rho,
                    ch_bits_lsb=mh.ch_bits_lsb,
                    c_pos0=c_pos0_l[j],
                    c_neg0=c_neg0_l[j],
                    c_pos1=c_pos1_l[j],
                    c_neg1=c_neg1_l[j],
                )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w0_re = sp.get("vec_w0_re", (n_b, n_exp_ax), dt)
        w0_im = sp.get("vec_w0_im", (n_b, n_exp_ax), dt)
        v0_re_src = sp.get("vec_v0_re_src", (self.n_src, n_b, n_exp_ax), dt)
        v0_im_src = sp.get("vec_v0_im_src", (self.n_src, n_b, n_exp_ax), dt)
        o0_re_out = sp.get("vec_o0_re_out", (self.n_out, n_b, n_exp_ax), dt)
        o0_im_out = sp.get("vec_o0_im_out", (self.n_out, n_b, n_exp_ax), dt)
        if is_bih:
            w1_re: np.ndarray | None = sp.get("vec_w1_re", (n_b, n_exp_ax), dt)
            w1_im: np.ndarray | None = sp.get("vec_w1_im", (n_b, n_exp_ax), dt)
            v1_re_src: np.ndarray | None = sp.get(
                "vec_v1_re_src", (self.n_src, n_b, n_exp_ax), dt
            )
            v1_im_src: np.ndarray | None = sp.get(
                "vec_v1_im_src", (self.n_src, n_b, n_exp_ax), dt
            )
            o1_re_out: np.ndarray | None = sp.get(
                "vec_o1_re_out", (self.n_out, n_b, n_exp_ax), dt
            )
            o1_im_out: np.ndarray | None = sp.get(
                "vec_o1_im_out", (self.n_out, n_b, n_exp_ax), dt
            )
        else:
            w1_re = w1_im = v1_re_src = v1_im_src = o1_re_out = o1_im_out = None

        d_pos0_out = [
            sp.get(f"vec_dp0_{i}", (n_b, 2, n_lam, n_m), dt)
            for i in range(self.n_out)
        ]
        d_neg0_out = [
            sp.get(f"vec_dn0_{i}", (n_b, 2, n_lam, n_m), dt)
            for i in range(self.n_out)
        ]
        d_pos1_out = (
            [
                sp.get(f"vec_dp1_{i}", (n_b, 2, n_lam, n_m), dt)
                for i in range(self.n_out)
            ]
            if is_bih
            else None
        )
        d_neg1_out = (
            [
                sp.get(f"vec_dn1_{i}", (n_b, 2, n_lam, n_m), dt)
                for i in range(self.n_out)
            ]
            if is_bih
            else None
        )

        for cone_id, c0_list, c1_list, d0_list, d1_list, is_active in (
            (cone_pos, c_pos0_l, c_pos1_l, d_pos0_out, d_pos1_out, has_pos),
            (cone_neg, c_neg0_l, c_neg1_l, d_neg0_out, d_neg1_out, has_neg),
        ):
            if not is_active:
                for i in range(self.n_out):
                    zero_array_native_c(d0_list[i])
                    if is_bih and d1_list is not None:
                        zero_array_native_c(d1_list[i])
                continue

            for j in range(self.n_src):
                v0r_j = v0_re_src[j]
                v0i_j = v0_im_src[j]
                t2e_az(
                    c_flat=c0_list[j],
                    ring_of_mode=mh.ring_of_mode[ax],
                    az_re_t=mh.az_t2e_re_t[ax],
                    az_im_t=mh.az_t2e_im_t[ax],
                    w_re=w0_re,
                    w_im=w0_im,
                )
                if is_bih:
                    assert (
                        c1_list is not None
                        and w1_re is not None
                        and w1_im is not None
                        and v1_re_src is not None
                        and v1_im_src is not None
                    )
                    t2e_az(
                        c_flat=c1_list[j],
                        ring_of_mode=mh.ring_of_mode[ax],
                        az_re_t=mh.az_t2e_re_t[ax],
                        az_im_t=mh.az_t2e_im_t[ax],
                        w_re=w1_re,
                        w_im=w1_im,
                    )
                    csr_c = plan_lv.direct_cones[cone_id]
                    assert (
                        csr_c.pair_sbox_rows is not None
                        and csr_c.pair_cid_rows is not None
                    )
                    _e2e_bih_sep_knl(dt_str)(
                        w0_re=w0_re,
                        w0_im=w0_im,
                        w1_re=w1_re,
                        w1_im=w1_im,
                        f_dd_pow=mh.f_dd_pow[ax],
                        dec_pow=mh.dec_pow[ax],
                        u_re_pow=mh.u_re_pow[ax],
                        u_im_pow=mh.u_im_pow[ax],
                        v_re_pow=mh.v_re_pow[ax],
                        v_im_pow=mh.v_im_pow[ax],
                        cid_du_abs=mh.cid_du_abs[cone_id],
                        cid_du_sgn=mh.cid_du_sgn[cone_id],
                        cid_dv_abs=mh.cid_dv_abs[cone_id],
                        cid_dv_sgn=mh.cid_dv_sgn[cone_id],
                        cid_dd_idx=mh.cid_dd3[cone_id],
                        pair_sbox=csr_c.pair_sbox_rows,
                        pair_cid=csr_c.pair_cid_rows,
                        v0_re=v0r_j,
                        v0_im=v0i_j,
                        v1_re=v1_re_src[j],
                        v1_im=v1_im_src[j],
                    )
                else:
                    ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
                    ms_y = (
                        plan_lv.merge_y[cone_id - 2]
                        if 2 <= cone_id < 4
                        else None
                    )
                    if ms_z is not None:
                        u_re = sp.get(
                            "vec_ms_u_re", (ms_z.n_src_slabs, n_exp_ax), dt
                        )
                        u_im = sp.get(
                            "vec_ms_u_im", (ms_z.n_src_slabs, n_exp_ax), dt
                        )
                        q_re = sp.get(
                            "vec_ms_q_re", (ms_z.n_tgt_slabs, n_exp_ax), dt
                        )
                        q_im = sp.get(
                            "vec_ms_q_im", (ms_z.n_tgt_slabs, n_exp_ax), dt
                        )
                        _e2e_merge_knl(dt_str)(
                            w_re=w0_re,
                            w_im=w0_im,
                            slab_children=ms_z.src_children,
                            slab_valid=ms_z.src_valid,
                            sh_re=ms_z.merge_re,
                            sh_im=ms_z.merge_im,
                            u_re=u_re,
                            u_im=u_im,
                        )
                        _run_sep_e2e_csr_native_c(
                            u_re,
                            u_im,
                            mh.dec_pow[ax],
                            mh.u_re_pow[ax],
                            mh.u_im_pow[ax],
                            mh.v_re_pow[ax],
                            mh.v_im_pow[ax],
                            ms_z.slab_du_abs,
                            ms_z.slab_du_sgn,
                            ms_z.slab_dv_abs,
                            ms_z.slab_dv_sgn,
                            ms_z.slab_dd3,
                            ms_z.slab_sbox_rows,
                            ms_z.slab_cid_rows,
                            q_re,
                            q_im,
                            use_fp16_storage=False,
                        )
                        _e2e_split_z_knl(dt_str)(
                            q_re=q_re,
                            q_im=q_im,
                            tgt_slab0=ms_z.tgt_slab0,
                            tgt_slab1=ms_z.tgt_slab1,
                            tgt_has1=ms_z.tgt_has1,
                            tgt_use_decay0=ms_z.tgt_use_decay0,
                            tgt_xy_id=ms_z.tgt_xy_id,
                            decay_one=ms_z.decay_one,
                            xy_re=ms_z.split_xy_re,
                            xy_im=ms_z.split_xy_im,
                            v_re=v0r_j,
                            v_im=v0i_j,
                        )
                    elif ms_y is not None:
                        u_re = sp.get(
                            "vec_ms_u_re", (ms_y.n_src_slabs, n_exp_ax), dt
                        )
                        u_im = sp.get(
                            "vec_ms_u_im", (ms_y.n_src_slabs, n_exp_ax), dt
                        )
                        q_re = sp.get(
                            "vec_ms_q_re", (ms_y.n_tgt_slabs, n_exp_ax), dt
                        )
                        q_im = sp.get(
                            "vec_ms_q_im", (ms_y.n_tgt_slabs, n_exp_ax), dt
                        )
                        _e2e_merge_knl(dt_str)(
                            w_re=w0_re,
                            w_im=w0_im,
                            slab_children=ms_y.src_children,
                            slab_valid=ms_y.src_valid,
                            sh_re=ms_y.merge_re,
                            sh_im=ms_y.merge_im,
                            u_re=u_re,
                            u_im=u_im,
                        )
                        _run_sep_e2e_csr_native_c(
                            u_re,
                            u_im,
                            mh.dec_pow[ax],
                            mh.u_re_pow[ax],
                            mh.u_im_pow[ax],
                            mh.v_re_pow[ax],
                            mh.v_im_pow[ax],
                            ms_y.slab_du_abs,
                            ms_y.slab_du_sgn,
                            ms_y.slab_dv_abs,
                            ms_y.slab_dv_sgn,
                            ms_y.slab_dd3,
                            ms_y.slab_sbox_rows,
                            ms_y.slab_cid_rows,
                            q_re,
                            q_im,
                            use_fp16_storage=False,
                        )
                        _e2e_split_y_knl(dt_str)(
                            q_re=q_re,
                            q_im=q_im,
                            tgt_slab=ms_y.tgt_slab,
                            tgt_x_id=ms_y.tgt_x_id,
                            x_re=ms_y.split_x_re,
                            x_im=ms_y.split_x_im,
                            v_re=v0r_j,
                            v_im=v0i_j,
                        )
                    else:
                        csr_c = plan_lv.direct_cones[cone_id]
                        assert (
                            csr_c.pair_sbox_rows is not None
                            and csr_c.pair_cid_rows is not None
                        )
                        _run_sep_e2e_csr_native_c(
                            w0_re,
                            w0_im,
                            mh.dec_pow[ax],
                            mh.u_re_pow[ax],
                            mh.u_im_pow[ax],
                            mh.v_re_pow[ax],
                            mh.v_im_pow[ax],
                            mh.cid_du_abs[cone_id],
                            mh.cid_du_sgn[cone_id],
                            mh.cid_dv_abs[cone_id],
                            mh.cid_dv_sgn[cone_id],
                            mh.cid_dd3[cone_id],
                            csr_c.pair_sbox_rows,
                            csr_c.pair_cid_rows,
                            v0r_j,
                            v0i_j,
                            use_fp16_storage=False,
                        )

            # ONE vectorized lifting contraction across all (i, j)
            if not is_bih:
                _lift_1ch_vec_c_knl(dt_str)(
                    v_re=v0_re_src,
                    v_im=v0_im_src,
                    sym_re=vtbl.s00_re_host[cone_id],
                    sym_im=vtbl.s00_im_host[cone_id],
                    out_re=o0_re_out,
                    out_im=o0_im_out,
                )
            else:
                assert (
                    v1_re_src is not None
                    and v1_im_src is not None
                    and o1_re_out is not None
                    and o1_im_out is not None
                )
                s01r = vtbl.s01_re_host[cone_id]
                s01i = vtbl.s01_im_host[cone_id]
                s11r = vtbl.s11_re_host[cone_id]
                s11i = vtbl.s11_im_host[cone_id]
                assert (
                    s01r is not None
                    and s01i is not None
                    and s11r is not None
                    and s11i is not None
                )
                _lift_2ch_vec_c_knl(dt_str)(
                    v0_re=v0_re_src,
                    v0_im=v0_im_src,
                    v1_re=v1_re_src,
                    v1_im=v1_im_src,
                    s00_re=vtbl.s00_re_host[cone_id],
                    s00_im=vtbl.s00_im_host[cone_id],
                    s01_re=s01r,
                    s01_im=s01i,
                    s11_re=s11r,
                    s11_im=s11i,
                    o0_re=o0_re_out,
                    o0_im=o0_im_out,
                    o1_re=o1_re_out,
                    o1_im=o1_im_out,
                )

            for i in range(self.n_out):
                e2t_az(
                    v_re=o0_re_out[i],
                    v_im=o0_im_out[i],
                    ring_mode_idx=mh.ring_mode_rows[ax],
                    az_cos_re=mh.az_e2t_cos_re[ax],
                    az_cos_im=mh.az_e2t_cos_im[ax],
                    az_sin_re=mh.az_e2t_sin_re[ax],
                    az_sin_im=mh.az_e2t_sin_im[ax],
                    d_out=d0_list[i],
                )
                if is_bih:
                    assert (
                        o1_re_out is not None
                        and o1_im_out is not None
                        and d1_list is not None
                    )
                    e2t_az(
                        v_re=o1_re_out[i],
                        v_im=o1_im_out[i],
                        ring_mode_idx=mh.ring_mode_rows[ax],
                        az_cos_re=mh.az_e2t_cos_re[ax],
                        az_cos_im=mh.az_e2t_cos_im[ax],
                        az_sin_re=mh.az_e2t_sin_re[ax],
                        az_sin_im=mh.az_e2t_sin_im[ax],
                        d_out=d1_list[i],
                    )

        for i in range(self.n_out):
            if not is_bih:
                e2t_rad(
                    d_pos=d_pos0_out[i],
                    d_neg=d_neg0_out[i],
                    lam_pows=mh.lam_pows,
                    s_rho=mh.s_rho,
                    m_bits_lsb=mh.m_bits_lsb,
                    r_valid_m=mh.r_valid_m,
                    f_loc=f_loc_5d,
                )
            else:
                assert d_pos1_out is not None and d_neg1_out is not None
                e2t_rad(
                    d_pos0=d_pos0_out[i],
                    d_neg0=d_neg0_out[i],
                    d_pos1=d_pos1_out[i],
                    d_neg1=d_neg1_out[i],
                    lam_pows=mh.lam_pows,
                    s_rho=mh.s_rho,
                    m_bits_lsb=mh.m_bits_lsb,
                    r_valid_m=mh.r_valid_m,
                    f_loc=f_loc_5d,
                )
            if ax == 0:
                sparse_acc(
                    inp=f_loc,
                    w_val=mh.f2c_val,
                    w_col=mh.f2c_col,
                    scale=g_scale,
                    out=loc_list[i],
                )
            else:
                sparse_ow(
                    inp=f_loc,
                    w_val=mh.f2c_val,
                    w_col=mh.f2c_col,
                    scale=g_scale,
                    out=loc_rot,
                )
                sw_tv = (
                    mh.swap_y2z_t_val if ax == 1 else mh.swap_x2z_t_val
                )
                sw_tc = (
                    mh.swap_y2z_t_col if ax == 1 else mh.swap_x2z_t_col
                )
                sparse_acc(
                    inp=loc_rot,
                    w_val=sw_tv,
                    w_col=sw_tc,
                    scale=one,
                    out=loc_list[i],
                )

    b_norm_sq = float(ops.monopole_b_norm) ** 2
    mono_knl = _bih_monopole_knl(dt_str)
    for c_id, m_mat in enumerate(vtbl.monopole_const_by_cone):
        csr_c = plan_lv.direct_cones[c_id]
        if csr_c.n_pairs == 0 or csr_c.pair_sbox_rows is None:
            continue
        for i in range(self.n_out):
            for j in range(self.n_src):
                mc = float(m_mat[i, j])
                if abs(mc) <= 0.0:
                    continue
                const_sc = float(vtbl.global_scale * mc * b_norm_sq)
                mono_knl(
                    mpole=mp_list[j],
                    pair_sbox=csr_c.pair_sbox_rows,
                    zero_mode=mh.zero_mode,
                    const_scale=const_sc,
                    loc=loc_list[i],
                )
