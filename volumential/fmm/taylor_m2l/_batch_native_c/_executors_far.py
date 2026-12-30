# SPDX-License-Identifier: MIT
"""Batched far-field M2L & solve executors backed by :class:`~loopty.StageBundle`."""

from __future__ import annotations

import contextlib
import sys
import time
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    packed,
    per_box_rescale_native_c,
    temporary_for,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._bundle import (
    _b_e2e_fp16_knl,
    _b_far_bundle,
    _b_far_list34_bundle,
    _b_far_svd_bundle,
    _b_pack_bundle,
    _is_tiled_k,
)
from volumential.fmm.taylor_m2l._batch_native_c._executors_pde import (
    _run_parity_matvec_batch_native_c,
    decode_pde_u_h_batch_native_c,
    encode_pde_src_modes_batch_native_c,
    eval_pde_direct_batch_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._kernels_far import _M2L_BOX_CHUNK
from volumential.fmm.taylor_m2l._native_c import (
    _mirror_hierarchy_plan,
    _mirror_level_m2l_plan,
    _mirror_list4_plan,
    _mirror_list34_level_plan,
)


def _tile_k_for(n_rhs: int) -> int | None:
    return int(n_rhs) if _is_tiled_k(n_rhs) else None


def _cached_transpose_2d(owner: Any, attr: str, arr: np.ndarray) -> np.ndarray:
    """Return a cached contiguous 2D transpose ``arr.T`` attached to *owner*."""
    cached = getattr(owner, attr, None)
    if cached is not None:
        return cached
    out = np.ascontiguousarray(arr.T)
    with contextlib.suppress(Exception):
        object.__setattr__(owner, attr, out)
    return out


def _cached_transpose_last2(owner: Any, attr: str, arr: np.ndarray) -> np.ndarray:
    """Return a cached contiguous ``arr.swapaxes(-2, -1)`` attached to *owner*."""
    cached = getattr(owner, attr, None)
    if cached is not None:
        return cached
    out = np.ascontiguousarray(np.swapaxes(arr, -2, -1))
    with contextlib.suppress(Exception):
        object.__setattr__(owner, attr, out)
    return out


def _run_batch_e2e_precomp_native_c(
    w_re: np.ndarray,
    w_im: np.ndarray,
    phi_re: np.ndarray,
    phi_im: np.ndarray,
    pair_sbox_rows: Rows,
    pair_cid_rows: Rows,
    v_re: np.ndarray,
    v_im: np.ndarray,
    *,
    use_fp16_storage: bool,
) -> None:
    """Execute peeled register-tiled precomputed-shift E2E across ``K`` RHSs."""
    if v_re.size == 0:
        return
    n_s, n_e, n_k = w_re.shape
    tk = _tile_k_for(n_k)
    if use_fp16_storage:

        def rounded(name: str, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            w_bk = temporary_for(f"{name} by rhs", w, (n_s, n_k, n_e), np.float32)
            np.copyto(w_bk, np.swapaxes(w, 1, 2), casting="same_kind")
            bits, scales = per_box_rescale_native_c(
                w_bk.reshape(n_s * n_k, n_e), temporary=True
            )
            bits = np.swapaxes(bits.reshape(n_s, n_k, n_e), 1, 2)
            return packed(bits), scales.reshape(n_s, n_k)

        wr_b3, wr_s2 = rounded("re", w_re)
        wi_b3, wi_s2 = rounded("im", w_im)
        _b_e2e_fp16_knl(tk)(
            w_re_bits=wr_b3,
            w_im_bits=wi_b3,
            w_re_scales=wr_s2,
            w_im_scales=wi_s2,
            phi_re=phi_re,
            phi_im=phi_im,
            pair_sbox=pair_sbox_rows,
            pair_cid=pair_cid_rows,
            v_re=v_re,
            v_im=v_im,
        )
        return

    _b_far_bundle(np.dtype(v_re.dtype).str, tk)["e2e_precomp"](
        w_re=w_re,
        w_im=w_im,
        phi_re=phi_re,
        phi_im=phi_im,
        pair_sbox=pair_sbox_rows,
        pair_cid=pair_cid_rows,
        v_re=v_re,
        v_im=v_im,
    )


def run_taylor_level_monomial_exp_m2l_batch_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    use_fp16_e2e: bool,
    scratch_pool: HostScratchPool,
) -> None:
    """Execute L3-resident box-chunked batched ``monomial_exp`` M2L."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.monomial_ops is not None
    mh = plan_lv.monomial_ops
    ops = mh.ops
    dt = np.dtype(mh.work_dtype)
    n_b = int(plan_lv.n_src_lev)
    n_rhs = int(mp_lev.shape[2])
    n_gamma = int(ops.n_gamma)
    n_m = int(ops.n_m)
    n_ch_p = 2 * n_m
    n_rad = int(ops.n_rad_slots)
    n_lam = int(ops.rule.n_lam)
    n_f = n_gamma * n_rad * n_ch_p
    if n_gamma != 2:
        from volumential.fmm.taylor_m2l._native_c import (
            run_taylor_level_monomial_exp_m2l_native_c,
        )

        for k_i in range(n_rhs):
            mp_k = packed(mp_lev[:, :, k_i])
            loc_k = packed(loc_lev[:, :, k_i])
            run_taylor_level_monomial_exp_m2l_native_c(
                queue,
                plan_lv_dev,
                mp_k,
                loc_k,
                dim=dim,
                n_modes=n_modes,
                use_fp16_e2e=use_fp16_e2e,
                scratch_pool=scratch_pool,
            )
            loc_lev[:, :, k_i] = loc_k
        return

    one = 1.0
    g_scale = float(ops.global_scale)
    far_b = _b_far_bundle(dt.str, _tile_k_for(n_rhs))
    sp_ow = far_b["sparse_ow"]
    sp_acc = far_b["sparse_acc"]
    t2e_rad = far_b["t2e_rad"]
    t2e_az = far_b["t2e_az"]
    e2t_az = far_b["e2t_az"]
    e2t_rad = far_b["e2t_rad"]
    merge_knl = far_b["e2e_merge"]
    split_z_knl = far_b["e2e_split_z"]
    split_y_knl = far_b["e2e_split_y"]

    c2f_val_t = _cached_transpose_2d(mh, "_b_c2f_val_t", mh.c2f_val)
    c2f_col_t = _cached_transpose_2d(mh, "_b_c2f_col_t", mh.c2f_col)
    f2c_val_t = _cached_transpose_2d(mh, "_b_f2c_val_t", mh.f2c_val)
    f2c_col_t = _cached_transpose_2d(mh, "_b_f2c_col_t", mh.f2c_col)
    sw_z2y_v_t = _cached_transpose_2d(mh, "_b_sw_z2y_v_t", mh.swap_z2y_val)
    sw_z2y_c_t = _cached_transpose_2d(mh, "_b_sw_z2y_c_t", mh.swap_z2y_col)
    sw_z2x_v_t = _cached_transpose_2d(mh, "_b_sw_z2x_v_t", mh.swap_z2x_val)
    sw_z2x_c_t = _cached_transpose_2d(mh, "_b_sw_z2x_c_t", mh.swap_z2x_col)
    sw_y2z_v_t = _cached_transpose_2d(mh, "_b_sw_y2z_v_t", mh.swap_y2z_t_val)
    sw_y2z_c_t = _cached_transpose_2d(mh, "_b_sw_y2z_c_t", mh.swap_y2z_t_col)
    sw_x2z_v_t = _cached_transpose_2d(mh, "_b_sw_x2z_v_t", mh.swap_x2z_t_val)
    sw_x2z_c_t = _cached_transpose_2d(mh, "_b_sw_x2z_c_t", mh.swap_x2z_t_col)

    b_chunk = min(n_b, _M2L_BOX_CHUNK)
    rot_ch = scratch_pool.get("b_rot_ch", (b_chunk, n_modes, n_rhs), dt)
    loc_rot_ch = scratch_pool.get("b_loc_rot_ch", (b_chunk, n_modes, n_rhs), dt)
    f_ch = scratch_pool.get("b_f_ch", (b_chunk, n_f, n_rhs), dt)
    f_loc_ch = scratch_pool.get("b_f_loc_ch", (b_chunk, n_f, n_rhs), dt)
    c_ch = scratch_pool.get("b_c_ch", (b_chunk, n_lam, n_ch_p, n_rhs), dt)
    d_ch = scratch_pool.get("b_d_ch", (b_chunk, 2, n_lam, n_m, n_rhs), dt)

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        n_exp_ax = int(ops.rule.mode_counts_by_axis[ax])
        w0_re = scratch_pool.get("b_w0_re", (n_b, n_exp_ax, n_rhs), dt)
        w0_im = scratch_pool.get("b_w0_im", (n_b, n_exp_ax, n_rhs), dt)
        v0_re = scratch_pool.get("b_v0_re", (n_b, n_exp_ax, n_rhs), dt)
        v0_im = scratch_pool.get("b_v0_im", (n_b, n_exp_ax, n_rhs), dt)

        for cone_id, odd_sgn, w1_sgn, is_active in (
            (cone_pos, 1.0, -1.0, has_pos),
            (cone_neg, -1.0, 1.0, has_neg),
        ):
            if not is_active:
                continue

            for b0 in range(0, n_b, b_chunk):
                b1 = min(n_b, b0 + b_chunk)
                nb = b1 - b0
                mp_sl = mp_lev[b0:b1]
                if ax == 0:
                    mp_fr = mp_sl
                else:
                    rot_v = rot_ch[:nb]
                    sp_ow(
                        inp=mp_sl,
                        w_val_t=(sw_z2y_v_t if ax == 1 else sw_z2x_v_t),
                        w_col_t=(sw_z2y_c_t if ax == 1 else sw_z2x_c_t),
                        scale=one,
                        out=rot_v,
                    )
                    mp_fr = rot_v

                f_v = f_ch[:nb]
                c_v = c_ch[:nb]
                sp_ow(
                    inp=mp_fr,
                    w_val_t=c2f_val_t,
                    w_col_t=c2f_col_t,
                    scale=one,
                    out=f_v,
                )
                t2e_rad(
                    f_buf=f_v.reshape(nb, n_gamma, n_rad, n_ch_p, n_rhs),
                    lam2=mh.lam2,
                    t2e_lm=mh.t2e_lm,
                    t2e_lm_srho=mh.t2e_lm_srho,
                    odd_sgn=odd_sgn,
                    c_out=c_v,
                )
                t2e_az(
                    c_flat=c_v,
                    ring_mode_idx=mh.ring_mode_rows[ax],
                    even_ch_idx=mh.even_ch_idx,
                    odd_ch_idx=mh.odd_ch_idx,
                    az_ev_t=mh.az_t2e_ev_t[ax],
                    az_od_t=mh.az_t2e_od_t[ax],
                    w_re=w0_re[b0:b1],
                    w_im=w0_im[b0:b1],
                )

            ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
            ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
            if ms_z is not None:
                u_re = scratch_pool.get(
                    "b_ms_u_re", (ms_z.n_src_slabs, n_exp_ax, n_rhs), dt
                )
                u_im = scratch_pool.get(
                    "b_ms_u_im", (ms_z.n_src_slabs, n_exp_ax, n_rhs), dt
                )
                q_re = scratch_pool.get(
                    "b_ms_q_re", (ms_z.n_tgt_slabs, n_exp_ax, n_rhs), dt
                )
                q_im = scratch_pool.get(
                    "b_ms_q_im", (ms_z.n_tgt_slabs, n_exp_ax, n_rhs), dt
                )
                merge_knl(
                    w_re=w0_re,
                    w_im=w0_im,
                    slab_children=ms_z.src_children,
                    slab_valid=ms_z.src_valid,
                    sh_re=ms_z.merge_re,
                    sh_im=ms_z.merge_im,
                    u_re=u_re,
                    u_im=u_im,
                )
                _run_batch_e2e_precomp_native_c(
                    u_re,
                    u_im,
                    ms_z.slab_phi_re,
                    ms_z.slab_phi_im,
                    ms_z.slab_sbox_rows,
                    ms_z.slab_cid_rows,
                    q_re,
                    q_im,
                    use_fp16_storage=use_fp16_e2e,
                )
                split_z_knl(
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
                    v_re=v0_re,
                    v_im=v0_im,
                )
            elif ms_y is not None:
                u_re = scratch_pool.get(
                    "b_ms_u_re", (ms_y.n_src_slabs, n_exp_ax, n_rhs), dt
                )
                u_im = scratch_pool.get(
                    "b_ms_u_im", (ms_y.n_src_slabs, n_exp_ax, n_rhs), dt
                )
                q_re = scratch_pool.get(
                    "b_ms_q_re", (ms_y.n_tgt_slabs, n_exp_ax, n_rhs), dt
                )
                q_im = scratch_pool.get(
                    "b_ms_q_im", (ms_y.n_tgt_slabs, n_exp_ax, n_rhs), dt
                )
                merge_knl(
                    w_re=w0_re,
                    w_im=w0_im,
                    slab_children=ms_y.src_children,
                    slab_valid=ms_y.src_valid,
                    sh_re=ms_y.merge_re,
                    sh_im=ms_y.merge_im,
                    u_re=u_re,
                    u_im=u_im,
                )
                _run_batch_e2e_precomp_native_c(
                    u_re,
                    u_im,
                    ms_y.slab_phi_re,
                    ms_y.slab_phi_im,
                    ms_y.slab_sbox_rows,
                    ms_y.slab_cid_rows,
                    q_re,
                    q_im,
                    use_fp16_storage=use_fp16_e2e,
                )
                split_y_knl(
                    q_re=q_re,
                    q_im=q_im,
                    tgt_slab=ms_y.tgt_slab,
                    tgt_x_id=ms_y.tgt_x_id,
                    x_re=ms_y.split_x_re,
                    x_im=ms_y.split_x_im,
                    v_re=v0_re,
                    v_im=v0_im,
                )
            else:
                csr_c = plan_lv.direct_cones[cone_id]
                assert (
                    csr_c.pair_sbox_rows is not None
                    and csr_c.pair_cid_rows is not None
                )
                _run_batch_e2e_precomp_native_c(
                    w0_re,
                    w0_im,
                    mh.cone_phi_re[cone_id],
                    mh.cone_phi_im[cone_id],
                    csr_c.pair_sbox_rows,
                    csr_c.pair_cid_rows,
                    v0_re,
                    v0_im,
                    use_fp16_storage=use_fp16_e2e,
                )

            for b0 in range(0, n_b, b_chunk):
                b1 = min(n_b, b0 + b_chunk)
                nb = b1 - b0
                d_v = d_ch[:nb]
                fl_v = f_loc_ch[:nb]
                e2t_az(
                    v_re=v0_re[b0:b1],
                    v_im=v0_im[b0:b1],
                    ring_mode_idx=mh.ring_mode_rows[ax],
                    even_m_idx=mh.even_m_idx,
                    odd_m_idx=mh.odd_m_idx,
                    az_c_ev_t=mh.az_e2t_c_ev_t[ax],
                    az_s_ev_t=mh.az_e2t_s_ev_t[ax],
                    az_c_od_t=mh.az_e2t_c_od_t[ax],
                    az_s_od_t=mh.az_e2t_s_od_t[ax],
                    d_out=d_v,
                )
                e2t_rad(
                    d_cone=d_v,
                    e2t_w0=mh.e2t_w0,
                    e2t_w1=mh.e2t_w1,
                    w1_sgn=w1_sgn,
                    f_loc=fl_v.reshape(nb, n_gamma, n_rad, 2, n_m, n_rhs),
                )
                if ax == 0:
                    sp_acc(
                        inp=fl_v,
                        w_val_t=f2c_val_t,
                        w_col_t=f2c_col_t,
                        scale=g_scale,
                        out=loc_lev[b0:b1],
                    )
                else:
                    lr_v = loc_rot_ch[:nb]
                    sp_ow(
                        inp=fl_v,
                        w_val_t=f2c_val_t,
                        w_col_t=f2c_col_t,
                        scale=g_scale,
                        out=lr_v,
                    )
                    sp_acc(
                        inp=lr_v,
                        w_val_t=(sw_y2z_v_t if ax == 1 else sw_x2z_v_t),
                        w_col_t=(sw_y2z_c_t if ax == 1 else sw_x2z_c_t),
                        scale=one,
                        out=loc_lev[b0:b1],
                    )

    if abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        const_sc = float(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        far_b["monopole"](
            mpole=mp_lev,
            pair_sbox=plan_lv.all_cousins_sbox_rows,
            zero_mode=mh.zero_mode,
            const_scale=const_sc,
            loc=loc_lev,
        )


def run_taylor_level_svd_m2l_batch_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    scratch_pool: HostScratchPool,
) -> None:
    """Execute batched real :math:`2d`-cone SVD M2L across ``K`` RHSs."""
    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.svd_ops is not None
    sh = plan_lv.svd_ops
    dt = np.dtype(sh.work_dtype)
    n_b = int(plan_lv.n_src_lev)
    n_rhs = int(mp_lev.shape[2])
    one = 1.0
    ext_sc = float(sh.extent_scale)

    tk = _tile_k_for(n_rhs)
    far_b = _b_far_bundle(dt.str, tk)
    svd_b = _b_far_svd_bundle(dt.str, tk)
    sp_ow = far_b["sparse_ow"]
    sp_acc = far_b["sparse_acc"]
    dm_ow = svd_b["dense_ow"]
    dm_acc = svd_b["dense_acc"]
    svd_knl = svd_b["svd_m2l"]

    sw_z2y_v_t = _cached_transpose_2d(sh, "_b_sw_z2y_v_t", sh.swap_z2y_val)
    sw_z2y_c_t = _cached_transpose_2d(sh, "_b_sw_z2y_c_t", sh.swap_z2y_col)
    sw_z2x_v_t = _cached_transpose_2d(sh, "_b_sw_z2x_v_t", sh.swap_z2x_val)
    sw_z2x_c_t = _cached_transpose_2d(sh, "_b_sw_z2x_c_t", sh.swap_z2x_col)
    sw_y2z_v_t = _cached_transpose_2d(sh, "_b_sw_y2z_v_t", sh.swap_y2z_t_val)
    sw_y2z_c_t = _cached_transpose_2d(sh, "_b_sw_y2z_c_t", sh.swap_y2z_t_col)
    sw_x2z_v_t = _cached_transpose_2d(sh, "_b_sw_x2z_v_t", sh.swap_x2z_t_val)
    sw_x2z_c_t = _cached_transpose_2d(sh, "_b_sw_x2z_c_t", sh.swap_x2z_t_col)

    rot_re = scratch_pool.get("b_svd_rot", (n_b, n_modes, n_rhs), dt)
    loc_rot = scratch_pool.get("b_svd_loc_rot", (n_b, n_modes, n_rhs), dt)

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mf = mp_lev
        else:
            sp_ow(
                inp=mp_lev,
                w_val_t=(sw_z2y_v_t if ax == 1 else sw_z2x_v_t),
                w_col_t=(sw_z2y_c_t if ax == 1 else sw_z2x_c_t),
                scale=one,
                out=rot_re,
            )
            mf = rot_re

        cp_h = sh.cone_pair[ax]
        rank = int(cp_h.rank)
        w_re = scratch_pool.get("b_svd_w", (n_b, rank, n_rhs), dt)
        v_re = scratch_pool.get("b_svd_v", (n_b, rank, n_rhs), dt)
        if ax > 0:
            zero_array_native_c(loc_rot)
        dst = loc_lev if ax == 0 else loc_rot

        vh_pos = _cached_transpose_2d(cp_h, "_b_vh_pos", cp_h.v_h_pos_re)
        vh_neg = _cached_transpose_2d(cp_h, "_b_vh_neg", cp_h.v_h_neg_re)
        ut_pos = _cached_transpose_2d(cp_h, "_b_ut_pos", cp_h.u_t_pos_re)
        ut_neg = _cached_transpose_2d(cp_h, "_b_ut_neg", cp_h.u_t_neg_re)
        c_quad = _cached_transpose_last2(cp_h, "_b_c_quad", cp_h.c_quad_t_re)

        for cone_id, is_pos, is_active in (
            (cone_pos, True, has_pos),
            (cone_neg, False, has_neg),
        ):
            if not is_active:
                continue
            csr_c = plan_lv.direct_cones[cone_id]
            assert (
                csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
            )
            dm_ow(inp=mf, mat=(vh_pos if is_pos else vh_neg), scale=one, out=w_re)
            svd_knl(
                w_src=w_re,
                c_quad=c_quad,
                u_sgn_lut=cp_h.u_sgn_lut,
                v_sgn_lut=cp_h.v_sgn_lut,
                cid_qid=sh.cid_qid[cone_id],
                cid_fxy=sh.cid_fxy[cone_id],
                pair_sbox=csr_c.pair_sbox_rows,
                pair_cid=csr_c.pair_cid_rows,
                v_out=v_re,
            )
            dm_acc(
                inp=v_re, mat=(ut_pos if is_pos else ut_neg), scale=ext_sc, out=dst
            )

        if ax > 0:
            sp_acc(
                inp=loc_rot,
                w_val_t=(sw_y2z_v_t if ax == 1 else sw_x2z_v_t),
                w_col_t=(sw_y2z_c_t if ax == 1 else sw_x2z_c_t),
                scale=one,
                out=loc_lev,
            )


def _unwrap_single_pot(queue: Any, res: Any, dtype: np.dtype[Any]) -> np.ndarray:
    """Extract a 1D host potential array from a single-RHS ``solve`` result."""
    arr = res[0] if isinstance(res, np.ndarray) and res.dtype == object else res
    return np.asarray(to_host(queue, arr), dtype=dtype)


def _decompose_k_chunks(n_rhs: int, max_chunk: int) -> list[int]:
    """Decompose *n_rhs* into AVX-512 tile-aligned chunk sizes ``<= max_chunk``."""
    allowed = [c for c in (16, 8, 4) if c <= max_chunk]
    chunks: list[int] = []
    rem = int(n_rhs)
    while rem > 0:
        picked = 0
        for c in allowed:
            if rem >= c:
                picked = c
                break
        if picked == 0:
            picked = min(rem, max_chunk)
        chunks.append(picked)
        rem -= picked
    return chunks


def _run_chunk_solve_batch_native_c(
    engine: Any,
    sw_tree: np.ndarray,
    sf_tree: np.ndarray,
    *,
    list1_only: bool,
    exclude_list1: bool,
    stage_totals: dict[str, float] | None,
) -> np.ndarray:
    """Execute one tree-ordered chunk ``(n_pts, k_chunk)`` through batched FMM."""
    n_pts, n_rhs = int(sw_tree.shape[0]), int(sw_tree.shape[1])
    dt = np.dtype(engine.dtype)
    far_dt = np.dtype(engine.work_dtype)
    adapter = engine.traversal
    scratch = engine._nc_scratch
    tk = _tile_k_for(n_rhs)

    def _rec(stage: str, elapsed: float) -> None:
        if stage_totals is not None:
            stage_totals[stage] = stage_totals.get(stage, 0.0) + elapsed

    pde_active = bool(
        engine._pde_conforming_active() and engine._pde_conforming_engine is not None
    )
    pde_eng = engine._pde_conforming_engine if pde_active else None
    if pde_eng is not None:
        pde_eng._ensure_setup()
        pde_eng._ensure_native_c_host_state()

    pot_tree = scratch.get("b_pot_tree", (n_pts, n_rhs), dt)
    zero_array_native_c(pot_tree)

    if list1_only:
        if pde_eng is not None:
            t0 = time.perf_counter()
            src_raw_b, src_act_b = encode_pde_src_modes_batch_native_c(
                pde_eng, sf_tree, is_weighted=False
            )
            eval_pde_direct_batch_native_c(
                pde_eng, src_raw_b, src_act_b, pot_tree, defer_decode=False
            )
            _rec("eval_direct", time.perf_counter() - t0)
        else:
            for k_i in range(n_rhs):
                res_k = engine.solve(
                    sw_tree[:, k_i],
                    sf_tree[:, k_i],
                    reorder_sources=False,
                    reorder_potentials=False,
                    list1_only=True,
                )
                pot_tree[:, k_i] = _unwrap_single_pot(engine.queue, res_k, dt)
        return pot_tree

    far_b = _b_far_bundle(far_dt.str, tk)
    pack_far = _b_pack_bundle(far_dt.str)

    # 1. Form multipoles (P2M)
    t0 = time.perf_counter()
    mpole_exps: list[np.ndarray] = []
    for lev in range(engine.nlevels):
        n_b_lv = int(
            engine._level_start_box_nrs[lev + 1] - engine._level_start_box_nrs[lev]
        )
        mp_lv = scratch.get(f"b_mp_{lev}", (n_b_lv, engine.n_modes, n_rhs), far_dt)
        zero_array_native_c(mp_lv)
        mpole_exps.append(mp_lv)
    cached_src_raw: np.ndarray | None = None
    cached_src_act: np.ndarray | None = None

    if pde_eng is not None:
        src_raw_b, src_act_b = encode_pde_src_modes_batch_native_c(
            pde_eng, sw_tree, is_weighted=True
        )
        if pde_eng.config.reuse_encoded_src:
            cached_src_raw = src_raw_b
            cached_src_act = src_act_b
        src_act_far = (
            src_act_b
            if np.dtype(src_act_b.dtype) == far_dt
            else packed(src_act_b, far_dt)
        )
        lstarts_s = adapter._structural_host["level_start_source_box_nrs"]
        sboxes = adapter._structural_host["source_boxes"]
        for lev in range(engine.nlevels):
            s0, s1 = int(lstarts_s[lev]), int(lstarts_s[lev + 1])
            if s0 == s1:
                continue
            lev_start_ibox = int(engine._level_start_box_nrs[lev])
            if lev not in pde_eng._p2m_box_host_cache:
                lev_boxes = sboxes[s0:s1]
                act_ids = np.ascontiguousarray(
                    pde_eng._box_to_active[lev_boxes], dtype=np.int32
                )
                dst_ids = np.ascontiguousarray(
                    lev_boxes - lev_start_ibox, dtype=np.int32
                )
                _, vol_scale_init = pde_eng._p2m_by_lev[lev]
                box_sc_h = (
                    np.full(int(dst_ids.size), vol_scale_init, dtype=far_dt)
                    if vol_scale_init != 1.0
                    else None
                )
                pde_eng._p2m_box_host_cache[lev] = (act_ids, dst_ids, box_sc_h)
            act_ids_h, dst_ids_h, box_sc_h = pde_eng._p2m_box_host_cache[lev]
            pmat, _ = pde_eng._p2m_by_lev[lev]
            _run_parity_matvec_batch_native_c(
                src_act_far,
                pmat,
                mpole_exps[lev],
                src_idx=act_ids_h,
                dst_idx=dst_ids_h,
                box_scale=box_sc_h,
                accumulate=False,
                queue=engine.queue,
            )
    else:
        lstarts_s = adapter._structural_host["level_start_source_box_nrs"]
        sboxes = adapter._structural_host["source_boxes"]
        sw_far = (
            sw_tree if np.dtype(sw_tree.dtype) == far_dt else packed(sw_tree, far_dt)
        )
        p2m_knl = far_b["p2m"]
        for lev in range(engine.nlevels):
            s0, s1 = int(lstarts_s[lev]), int(lstarts_s[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = sboxes[s0:s1]
            box_gidx_h, dst_idx, p2m_mat_h, _ = (
                engine._get_leaf_box_gather_and_mats_host(lev, lev_boxes)
            )
            p2m_mat_t = engine._leaf_mat_transposed("p2m", lev, p2m_mat_h)
            p2m_knl(
                src_weights=sw_far,
                box_gidx=box_gidx_h,
                p2m_mat_t=p2m_mat_t,
                dst_idx=dst_idx,
                mpole=mpole_exps[lev],
            )
    _rec("form_multipoles", time.perf_counter() - t0)

    # 2. Coarsen multipoles (M2M)
    t0 = time.perf_counter()
    wh_signs_h = engine._wh_signs_host
    par_xor_t = _cached_transpose_2d(engine, "_b_par_xor_t", engine._par_xor_host)
    wh_fwd_knl = far_b["wh_fwd"]
    m2m_acc_knl = far_b["m2m_acc"]
    n_orth = int(wh_signs_h.shape[0])
    for parent_lev in range(engine.nlevels - 2, 1, -1):
        hplan_dev = engine._get_hierarchy_plan(parent_lev)
        if hplan_dev is None:
            continue
        hplan = _mirror_hierarchy_plan(engine.queue, hplan_dev)
        if hplan.n_parents == 0:
            continue
        wh_buf = scratch.get(
            "b_wh_buf", (hplan.n_parents, n_orth, engine.n_modes, n_rhs), far_dt
        )
        wh_fwd_knl(
            mpole_child=mpole_exps[parent_lev + 1],
            child_ids=hplan.child_ids,
            child_valid=hplan.child_valid,
            wh_signs=wh_signs_h,
            wh_buf=wh_buf,
        )
        t_m2m_t = _cached_transpose_2d(hplan, "_b_t_m2m_t", hplan.t_m2m)
        m2m_acc_knl(
            wh_buf=wh_buf,
            t_m2m_t=t_m2m_t,
            par_xor_t=par_xor_t,
            dst_parent=hplan.parent_local_ids,
            mpole_parent=mpole_exps[parent_lev],
        )
    _rec("coarsen_multipoles", time.perf_counter() - t0)

    # 3. Direct near-field (List 1)
    pending_u_h: np.ndarray | None = None
    if not exclude_list1:
        t0 = time.perf_counter()
        if pde_eng is not None:
            can_reuse = cached_src_raw is not None and cached_src_act is not None
            if can_reuse and pde_eng.config.verify_reuse_encoded_src:
                from volumential.fmm.pde_conforming._native_c import (
                    run_verify_canonical_weights_native_c,
                )

                is_narrow = np.dtype(pde_eng.dtype) == np.dtype(np.float32)
                for k_chk in range(n_rhs):
                    diff_max, ref_max = run_verify_canonical_weights_native_c(
                        packed(sw_tree[:, k_chk]),
                        packed(sf_tree[:, k_chk]),
                        pde_eng._box_gidx_c_host,
                        pde_eng._nc_inv_w_unit_f64_host,
                        pde_eng._act_inv_vol_host,
                    )
                    if diff_max > (
                        (1e-5 if is_narrow else 1e-12) * max(ref_max, 1.0)
                        + (1e-6 if is_narrow else 1e-13)
                    ):
                        can_reuse = False
                        break
            if can_reuse:
                assert cached_src_raw is not None and cached_src_act is not None
                sr_b, sa_b = cached_src_raw, cached_src_act
            else:
                sr_b, sa_b = encode_pde_src_modes_batch_native_c(
                    pde_eng, sf_tree, is_weighted=False
                )
            defer_dec = bool(pde_eng.config.fuse_l2p)
            pending_u_h = eval_pde_direct_batch_native_c(
                pde_eng, sr_b, sa_b, pot_tree, defer_decode=defer_dec
            )
        elif engine._has_near_field:
            for k_i in range(n_rhs):
                res_k = engine.solve(
                    sw_tree[:, k_i],
                    sf_tree[:, k_i],
                    reorder_sources=False,
                    reorder_potentials=False,
                    list1_only=True,
                )
                pot_tree[:, k_i] += _unwrap_single_pot(engine.queue, res_k, dt)
        else:
            from volumential.fmm._base import warn_missing_near_field

            warn_missing_near_field(type(engine).__name__)
        _rec("eval_direct", time.perf_counter() - t0)

    # 4. Multipole-to-local (M2L)
    t0 = time.perf_counter()
    local_exps: list[np.ndarray] = []
    for lev in range(engine.nlevels):
        n_b_lv = int(
            engine._level_start_box_nrs[lev + 1] - engine._level_start_box_nrs[lev]
        )
        loc_lv = scratch.get(f"b_loc_{lev}", (n_b_lv, engine.n_modes, n_rhs), far_dt)
        zero_array_native_c(loc_lv)
        local_exps.append(loc_lv)
    lstarts_totp = adapter._structural_host[
        "level_start_target_or_target_parent_box_nrs"
    ]
    for lev in range(2, engine.nlevels):
        if int(lstarts_totp[lev + 1]) <= int(lstarts_totp[lev]):
            continue
        plan_lv = engine._get_m2l_level_plan(lev)
        if not plan_lv.has_work:
            continue
        if engine.m2l_mode == "monomial_exp":
            run_taylor_level_monomial_exp_m2l_batch_native_c(
                engine.queue,
                plan_lv,
                mpole_exps[lev],
                local_exps[lev],
                dim=engine.dim,
                n_modes=engine.n_modes,
                use_fp16_e2e=engine._use_fp16_e2e,
                scratch_pool=scratch,
            )
        else:
            run_taylor_level_svd_m2l_batch_native_c(
                engine.queue,
                plan_lv,
                mpole_exps[lev],
                local_exps[lev],
                dim=engine.dim,
                n_modes=engine.n_modes,
                scratch_pool=scratch,
            )
    _rec("multipole_to_local", time.perf_counter() - t0)

    # 5. Adaptive 2:1 List 3 (M2P)
    t0 = time.perf_counter()
    if not engine._nc_l3_inputs_built:
        from volumential.fmm.native_driver import _build_list3_by_level_host

        l3_t, l3_s = engine.native_plan.traversal_plan.query_list3_pairs(queue=None)
        if l3_t.size > 0:
            engine._nc_l3_inputs_cache = _build_list3_by_level_host(
                l3_t,
                l3_s,
                adapter._structural_host["target_boxes"],
                engine.geometry.box_levels,
                engine.geometry.n_boxes,
                adapter.nlevels,
            )
        else:
            engine._nc_l3_inputs_cache = None
        engine._nc_l3_inputs_built = True
    if engine._nc_l3_inputs_cache is not None:
        tb_h, inf_h = engine._nc_l3_inputs_cache
        n_q_cell = int(engine.quad_order**engine.dim)
        l3_ow = _b_far_list34_bundle(far_dt.str, tk)["list34_ow"]
        sc_knl = pack_far["scatter_pot"]
        if far_dt == dt:
            pot_far = pot_tree
        else:
            pot_far = scratch.get("b_pot_far_l3", (n_pts, n_rhs), far_dt)
            zero_array_native_c(pot_far)
        sep_list = (
            inf_h[0]
            if isinstance(inf_h, (list, tuple))
            and inf_h
            and isinstance(inf_h[0], (list, tuple))
            else inf_h
        )
        if engine._unequal_lists.active:
            engine._unequal_lists.list3(
                tb_h, sep_list, [mpole_exps], [pot_far], n_rhs=n_rhs
            )
            sep_list = []
        for src_lev in range(len(sep_list)):
            info_lv = sep_list[src_lev]
            if info_lv is None or int(getattr(info_lv, "count", 0)) == 0:
                continue
            plan_l3_dev = engine._list3_plan_cache.get(src_lev)
            if plan_l3_dev is None:
                tboxes_lv = np.asarray(
                    to_host(engine.queue, tb_h[src_lev]), dtype=np.int32
                )
                plan_l3_dev = engine._build_list3_level_plan(
                    src_lev, tboxes_lv, info_lv
                )
            if plan_l3_dev is None:
                continue
            pl3 = _mirror_list34_level_plan(engine.queue, plan_l3_dev)
            assert pl3.box_gidx is not None
            cm_l3 = _cached_transpose_last2(pl3, "_b_cm_re", pl3.case_mats_t_re)
            y_b = scratch.get("b_l3_y", (pl3.n_tgt_boxes, n_q_cell, n_rhs), far_dt)
            l3_ow(
                x_src=mpole_exps[src_lev],
                case_mats=cm_l3,
                pair_sbox=pl3.pair_sbox_rows,
                pair_case=pl3.pair_case_rows,
                pair_scale=pl3.pair_scale_rows,
                dst_idx=pl3.dst_idx,
                y_out=y_b,
            )
            sc_knl(y_box=y_b, box_gidx=pl3.box_gidx, pot=pot_far)
        if pot_far is not pot_tree:
            pot_tree += pot_far.astype(dt, copy=False)
    _rec("eval_multipoles", time.perf_counter() - t0)

    # 6. Adaptive 2:1 List 4 (P2L)
    t0 = time.perf_counter()
    if not engine._nc_l4_inputs_built:
        from volumential._runtime.traversal import _pairs_to_csr

        l4_t, l4_s = engine.native_plan.traversal_plan.query_list4_pairs(queue=None)
        if l4_t.size > 0:
            totp_h = adapter._structural_host["target_or_target_parent_boxes"]
            _, st_h, ls_h = _pairs_to_csr(totp_h, l4_t, l4_s)
            engine._nc_l4_inputs_cache = (st_h, ls_h)
        else:
            engine._nc_l4_inputs_cache = None
        engine._nc_l4_inputs_built = True
    if engine._nc_l4_inputs_cache is not None:
        st_h, ls_h = engine._nc_l4_inputs_cache
        n_q_cell = int(engine.quad_order**engine.dim)
        totp_arr = adapter.target_or_target_parent_boxes
        if engine._unequal_lists.active:
            engine._unequal_lists.list4(
                totp_arr,
                st_h,
                ls_h,
                [packed(sw_tree, far_dt)],
                [local_exps],
                n_rhs=n_rhs,
            )
            st_h = None
    if engine._nc_l4_inputs_cache is not None and st_h is not None:
        cache_key = (int(ls_h.size), int(st_h.size), int(totp_arr.size))
        if cache_key not in engine._list4_plan_cache:
            engine._list4_plan_cache[cache_key] = engine._build_list4_device_plan(
                adapter.level_start_target_or_target_parent_box_nrs,
                totp_arr,
                st_h,
                ls_h,
            )
        plan_l4_dev = engine._list4_plan_cache[cache_key]
        if plan_l4_dev is not None:
            pl4 = _mirror_list4_plan(engine.queue, plan_l4_dev)
            sw_far = packed(sw_tree, far_dt)
            x_src_b = scratch.get(
                "b_l4_x", (pl4.n_src_boxes, n_q_cell, n_rhs), far_dt
            )
            pack_far["gather_leaf"](
                src_weights=sw_far, box_gidx=pl4.src_gidx, x_src=x_src_b
            )
            l4_acc = _b_far_list34_bundle(far_dt.str, tk)["list34_acc"]
            for lev, plv in pl4.level_plans:
                cm_l4 = _cached_transpose_last2(plv, "_b_cm_re", plv.case_mats_t_re)
                l4_acc(
                    x_src=x_src_b,
                    case_mats=cm_l4,
                    pair_sbox=plv.pair_sbox_rows,
                    pair_case=plv.pair_case_rows,
                    pair_scale=plv.pair_scale_rows,
                    dst_idx=plv.dst_idx,
                    y_out=local_exps[lev],
                )
    _rec("form_locals", time.perf_counter() - t0)

    # 7. Refine locals (L2L)
    t0 = time.perf_counter()
    l2l_knl = far_b["l2l"]
    wh_bwd_knl = far_b["wh_bwd"]
    for parent_lev in range(2, engine.nlevels - 1):
        hplan_dev = engine._get_hierarchy_plan(parent_lev)
        if hplan_dev is None:
            continue
        hplan = _mirror_hierarchy_plan(engine.queue, hplan_dev)
        if hplan.n_parents == 0 or hplan.n_active_children == 0:
            continue
        wh_loc = scratch.get(
            "b_wh_loc", (hplan.n_parents, n_orth, engine.n_modes, n_rhs), far_dt
        )
        l2l_knl(
            loc_parent=local_exps[parent_lev],
            src_parent=hplan.parent_local_ids,
            t_l2l_val=hplan.t_l2l_val,
            t_l2l_row=hplan.t_l2l_row,
            wh_loc=wh_loc,
        )
        wh_bwd_knl(
            wh_loc=wh_loc,
            wh_signs=wh_signs_h,
            child_parent_idx=hplan.active_child_parent,
            child_oct=hplan.active_child_oct,
            child_dst=hplan.active_child_dst,
            loc_child=local_exps[parent_lev + 1],
        )
    _rec("refine_locals", time.perf_counter() - t0)

    # 8. Evaluate locals (L2P)
    t0 = time.perf_counter()
    lstarts_t = adapter._structural_host["level_start_target_box_nrs"]
    tboxes_h = adapter._structural_host["target_boxes"]
    if pde_eng is not None:
        plan_pde = pde_eng.plan
        st0 = pde_eng._target_states[0]
        pde_dt = np.dtype(pde_eng.dtype)
        if pending_u_h is not None:
            u_h_b = pending_u_h
        else:
            u_h_b = pde_eng._nc_scratch.get(
                "b_u_h_l2p", (plan_pde.n_tboxes, pde_eng.n_tgt_H, n_rhs), pde_dt
            )
            zero_array_native_c(u_h_b)
        extra_tail_by_lev: dict[
            int, tuple[np.ndarray, Any, np.ndarray, np.ndarray | None]
        ] = {}
        for lev in range(engine.nlevels):
            s0, s1 = int(lstarts_t[lev]), int(lstarts_t[lev + 1])
            if s0 == s1:
                continue
            loc_view = local_exps[lev]
            lev_start_ibox = int(engine._level_start_box_nrs[lev])
            if lev not in pde_eng._l2p_box_host_cache:
                tboxes_lv = tboxes_h[s0:s1].astype(np.int32)
                tgt_pos = pde_eng._box_to_tgt_pos[tboxes_lv].astype(np.int32)
                valid = tgt_pos >= 0
                tboxes_lv, tgt_pos = tboxes_lv[valid], tgt_pos[valid]
                loc_ids = np.ascontiguousarray(
                    tboxes_lv - lev_start_ibox, dtype=np.int32
                )
                tgt_gidx_lv = (
                    None
                    if pde_eng.is_homogeneous
                    else np.ascontiguousarray(
                        pde_eng._tgt_gidx_c_host[tgt_pos], dtype=np.int32
                    )
                )
                pde_eng._l2p_box_host_cache[lev] = (
                    np.ascontiguousarray(tgt_pos, dtype=np.int32),
                    loc_ids,
                    tgt_gidx_lv,
                )
            tgt_pos_h, loc_ids_h, tgt_gidx_lv_h = pde_eng._l2p_box_host_cache[lev]
            if int(tgt_pos_h.size) == 0:
                continue
            loc_in = (
                loc_view
                if np.dtype(loc_view.dtype) == pde_dt
                else packed(loc_view, pde_dt)
            )
            info = st0.l2p_by_lev[lev]
            _run_parity_matvec_batch_native_c(
                loc_in,
                info["D_pmat"],
                u_h_b,
                src_idx=loc_ids_h,
                dst_idx=tgt_pos_h,
                accumulate=True,
                queue=engine.queue,
            )
            if info["tail_oct_pmat"] is not None:
                loc_lv_h = engine._solver_calls.hold(
                    f"b leaf tail {lev}", loc_in[loc_ids_h]
                )
                extra_tail_by_lev[lev] = (
                    loc_lv_h,
                    info["tail_oct_pmat"],
                    tgt_pos_h,
                    tgt_gidx_lv_h,
                )
        decode_pde_u_h_batch_native_c(
            pde_eng,
            u_h_b,
            pot_tree,
            accumulate=True,
            extra_tail_by_lev=extra_tail_by_lev or None,
        )
    else:
        l2p_knl = far_b["l2p_acc"]
        if far_dt == dt:
            pot_far = pot_tree
        else:
            pot_far = scratch.get("b_pot_far_l2p", (n_pts, n_rhs), far_dt)
            zero_array_native_c(pot_far)
        for lev in range(engine.nlevels):
            s0, s1 = int(lstarts_t[lev]), int(lstarts_t[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = tboxes_h[s0:s1]
            box_gidx_h, src_idx, _, l2p_mat_h = (
                engine._get_leaf_box_gather_and_mats_host(lev, lev_boxes)
            )
            l2p_mat_t = engine._leaf_mat_transposed("l2p", lev, l2p_mat_h)
            l2p_knl(
                loc=local_exps[lev],
                src_idx=src_idx,
                l2p_mat_t=l2p_mat_t,
                box_gidx=box_gidx_h,
                pot=pot_far,
            )
        if pot_far is not pot_tree:
            pot_tree += pot_far.astype(dt, copy=False)
    _rec("eval_locals", time.perf_counter() - t0)
    return pot_tree


def run_taylor_solve_batch_native_c(
    engine: Any,
    src_weights_batch: np.ndarray,
    src_func_batch: np.ndarray,
    *,
    rhs_axis: int = 0,
    timing_data: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    max_k_chunk: int | None = None,
) -> np.ndarray:
    """Solve ``K`` simultaneous RHS densities on :class:`TaylorM2LFarFieldEngine`.

    Parameters
    ----------
    engine:
        A :class:`~volumential.fmm.taylor_m2l.TaylorM2LFarFieldEngine` configured
        with ``backend="loopty-c"``.
    src_weights_batch:
        Weighted source densities of shape ``(K, n_pts)`` (``rhs_axis=0``) or
        ``(n_pts, K)`` (``rhs_axis=-1``).
    src_func_batch:
        Unweighted source densities matching *src_weights_batch* shape.
    rhs_axis:
        Batch axis (``0`` for ``(K, n_pts)``, ``-1`` or ``1`` for ``(n_pts, K)``).
    timing_data:
        Optional dictionary populated with stage timings in seconds.
    reorder_sources:
        Whether inputs are in user source order and must be reordered to tree order.
    reorder_potentials:
        Whether to reorder output potentials back to user target order.
    list1_only:
        If ``True``, evaluate only the near-field List-1 operator.
    exclude_list1:
        If ``True``, evaluate only the far-field operator (omitting List 1).
    max_k_chunk:
        Optional upper cap on simultaneous RHS columns processed per native-C
        pass (defaults to ``16`` for ``fp32`` and ``8`` for ``fp64`` so
        L2/L3 caches stay hot even for large ``K``).

    Returns
    -------
    numpy.ndarray
        Potentials matching the input batch layout and ``engine.dtype``.
    """
    sw_in = np.asarray(to_host(engine.queue, src_weights_batch))
    sf_in = np.asarray(to_host(engine.queue, src_func_batch))
    if sw_in.ndim != 2 or sf_in.ndim != 2 or sw_in.shape != sf_in.shape:
        raise ValueError(
            "solve_batch expects 2D src_weights_batch and src_func_batch of "
            f"matching shape, got {sw_in.shape} and {sf_in.shape}"
        )
    if rhs_axis not in (0, -1, 1):
        raise ValueError(f"rhs_axis must be 0 or -1, got {rhs_axis!r}")
    trailing = rhs_axis != 0
    n_pts_exp = int(engine.tree.nsources)
    if trailing:
        n_pts, n_rhs = int(sw_in.shape[0]), int(sw_in.shape[1])
    else:
        n_rhs, n_pts = int(sw_in.shape[0]), int(sw_in.shape[1])
    if n_pts != n_pts_exp:
        raise ValueError(
            f"Expected n_pts={n_pts_exp}, got shape {sw_in.shape} for "
            f"rhs_axis={rhs_axis}"
        )

    dt = np.dtype(engine.dtype)
    if n_rhs == 0:
        out_shape = (n_pts, 0) if trailing else (0, n_pts)
        return np.zeros(out_shape, dtype=dt)

    if (
        n_rhs == 1
        or engine.is_complex
        or (
            engine.m2l_mode == "monomial_exp"
            and engine.basis_kind in ("legendre", "recurrence")
        )
        or engine.m2m_mode == "rotate_shift_rotate"
    ):
        out_cols = np.empty((n_pts, n_rhs), dtype=dt)
        stage_totals_1: dict[str, float] | None = (
            {} if timing_data is not None else None
        )
        for k_i in range(n_rhs):
            sw_k = sw_in[:, k_i] if trailing else sw_in[k_i]
            sf_k = sf_in[:, k_i] if trailing else sf_in[k_i]
            td_k: dict[str, Any] | None = {} if stage_totals_1 is not None else None
            res_k = engine.solve(
                sw_k,
                sf_k,
                timing_data=td_k,
                reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials,
                list1_only=list1_only,
                exclude_list1=exclude_list1,
            )
            out_cols[:, k_i] = _unwrap_single_pot(engine.queue, res_k, dt)
            if stage_totals_1 is not None and td_k is not None:
                for st_name, st_val in td_k.items():
                    if isinstance(st_val, dict) and "wall_elapsed" in st_val:
                        v = float(st_val["wall_elapsed"])
                    elif isinstance(st_val, (int, float)):
                        v = float(st_val)
                    else:
                        continue
                    stage_totals_1[st_name] = stage_totals_1.get(st_name, 0.0) + v
        if timing_data is not None and stage_totals_1 is not None:
            timing_data.update(stage_totals_1)
        return out_cols if trailing else np.ascontiguousarray(out_cols.T)

    pack_b = _b_pack_bundle(dt.str)
    scratch = engine._nc_scratch
    u2t_i32: np.ndarray | None = None
    if reorder_sources:
        if engine._user_source_ids_host is None:
            engine._user_source_ids_host = np.ascontiguousarray(
                to_host(engine.queue, engine.tree.user_source_ids)
            )
        u2t_i32 = getattr(engine, "_user_source_ids_i32_host", None)
        if u2t_i32 is None:
            u2t_i32 = np.ascontiguousarray(
                engine._user_source_ids_host, dtype=np.int32
            )
            engine._user_source_ids_i32_host = u2t_i32
    s2u_i32: np.ndarray | None = None
    if reorder_potentials:
        if engine._sorted_target_ids_host is None:
            engine._sorted_target_ids_host = np.ascontiguousarray(
                to_host(engine.queue, engine.tree.sorted_target_ids)
            )
        s2u_i32 = getattr(engine, "_sorted_target_ids_i32_host", None)
        if s2u_i32 is None:
            s2u_i32 = np.ascontiguousarray(
                engine._sorted_target_ids_host, dtype=np.int32
            )
            engine._sorted_target_ids_i32_host = s2u_i32

    sw_c = np.ascontiguousarray(sw_in, dtype=dt)
    sf_c = np.ascontiguousarray(sf_in, dtype=dt)
    max_c = (
        (16 if np.dtype(engine.work_dtype) == np.dtype(np.float32) else 8)
        if max_k_chunk is None
        else max(1, int(max_k_chunk))
    )

    chunks = _decompose_k_chunks(n_rhs, max_c)
    stage_totals: dict[str, float] | None = {} if timing_data is not None else None
    out_arr = np.empty((n_pts, n_rhs) if trailing else (n_rhs, n_pts), dtype=dt)
    pkg = sys.modules["volumential.fmm.taylor_m2l._batch_native_c"]
    k0 = 0
    for c_sz in chunks:
        k1 = k0 + c_sz
        if c_sz == 1:
            sw_1 = np.ascontiguousarray(sw_c[:, k0] if trailing else sw_c[k0])
            sf_1 = np.ascontiguousarray(sf_c[:, k0] if trailing else sf_c[k0])
            td_k = {} if stage_totals is not None else None
            res_k = engine.solve(
                sw_1,
                sf_1,
                timing_data=td_k,
                reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials,
                list1_only=list1_only,
                exclude_list1=exclude_list1,
            )
            p_1 = _unwrap_single_pot(engine.queue, res_k, dt)
            if trailing:
                out_arr[:, k0] = p_1
            else:
                out_arr[k0] = p_1
            if stage_totals is not None and td_k is not None:
                for st_name, st_val in td_k.items():
                    if isinstance(st_val, dict) and "wall_elapsed" in st_val:
                        v = float(st_val["wall_elapsed"])
                    elif isinstance(st_val, (int, float)):
                        v = float(st_val)
                    else:
                        continue
                    stage_totals[st_name] = stage_totals.get(st_name, 0.0) + v
            k0 = k1
            continue

        if not trailing:
            sw_tree = scratch.get("b_sw_tree", (n_pts, c_sz), dt)
            sf_tree = scratch.get("b_sf_tree", (n_pts, c_sz), dt)
            if u2t_i32 is not None:
                pk_knl = pack_b["pack_lead_perm"]
                pk_knl.call_once(src_k_n=sw_c[k0:k1], perm=u2t_i32, dst_n_k=sw_tree)
                pk_knl.call_once(src_k_n=sf_c[k0:k1], perm=u2t_i32, dst_n_k=sf_tree)
            else:
                tr_knl = pack_b["transpose"]
                tr_knl.call_once(src=sw_c[k0:k1], dst=sw_tree)
                tr_knl.call_once(src=sf_c[k0:k1], dst=sf_tree)
        else:
            sw_sl = np.ascontiguousarray(sw_c[:, k0:k1], dtype=dt)
            sf_sl = np.ascontiguousarray(sf_c[:, k0:k1], dtype=dt)
            if u2t_i32 is not None:
                sw_tree = scratch.get("b_sw_tree", (n_pts, c_sz), dt)
                sf_tree = scratch.get("b_sf_tree", (n_pts, c_sz), dt)
                pk_t = pack_b["pack_trail_perm"]
                pk_t.call_once(src_n_k=sw_sl, perm=u2t_i32, dst_n_k=sw_tree)
                pk_t.call_once(src_n_k=sf_sl, perm=u2t_i32, dst_n_k=sf_tree)
            else:
                sw_tree = engine._solver_calls.hold("b weights", sw_sl)
                sf_tree = engine._solver_calls.hold("b values", sf_sl)

        # Look up via package module so unit-test monkeypatching works.
        pot_tree = pkg._run_chunk_solve_batch_native_c(
            engine,
            sw_tree,
            sf_tree,
            list1_only=list1_only,
            exclude_list1=exclude_list1,
            stage_totals=stage_totals,
        )

        if not trailing:
            if s2u_i32 is not None:
                pack_b["unpack_lead_perm"](
                    src_n_k=pot_tree, perm=s2u_i32, dst_k_n=out_arr[k0:k1]
                )
            else:
                pack_b["transpose"](src=pot_tree, dst=out_arr[k0:k1])
        elif s2u_i32 is not None:
            if c_sz == n_rhs:
                pack_b["pack_trail_perm"](
                    src_n_k=pot_tree, perm=s2u_i32, dst_n_k=out_arr
                )
            else:
                pot_u = scratch.get("b_pot_u", (n_pts, c_sz), dt)
                pack_b["pack_trail_perm"](
                    src_n_k=pot_tree, perm=s2u_i32, dst_n_k=pot_u
                )
                out_arr[:, k0:k1] = pot_u
        else:
            out_arr[:, k0:k1] = pot_tree
        k0 = k1

    if timing_data is not None and stage_totals is not None:
        timing_data.update(stage_totals)

    return out_arr
