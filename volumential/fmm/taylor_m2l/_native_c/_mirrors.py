# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Cached host NumPy mirrors for Wave-11 :mod:`taylor_m2l` level plans & ops."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_host
from volumential.fmm.pde_conforming._native_c import _cached_host_mirror


def _h_arr(queue: Any, arr: Any) -> np.ndarray:
    """Return a C-contiguous host NumPy mirror of *arr*."""
    return np.ascontiguousarray(to_host(queue, arr))


def _h_arr_opt(queue: Any, arr: Any) -> np.ndarray | None:
    """Return a C-contiguous host NumPy mirror of optional *arr*."""
    return None if arr is None else _h_arr(queue, arr)


def _h_tuple(queue: Any, seq: Any) -> tuple[np.ndarray, ...]:
    """Mirror a sequence of arrays to a tuple of host NumPy arrays."""
    return tuple(_h_arr(queue, a) for a in seq)


def _h_opt_tuple(queue: Any, seq: Any) -> tuple[np.ndarray | None, ...]:
    """Mirror a sequence of optional arrays to a tuple of host NumPy arrays."""
    return tuple(_h_arr_opt(queue, a) for a in seq)


def _h_rows(queue: Any, rows: Rows | None) -> Rows | None:
    """Return a host NumPy :class:`loopty.Rows` mirror of *rows*."""
    if rows is None:
        return None
    return Rows(_h_arr(queue, rows.values), offsets=_h_arr(queue, rows.offsets))


@dataclass(frozen=True)
class _DirectConeHost:
    """Host mirror of :class:`DirectConeCSR`."""

    n_pairs: int
    pair_sbox_rows: Rows | None
    pair_cid_rows: Rows | None


@dataclass(frozen=True)
class _MergeShiftBaseHost:
    """Common slab-merge & shift host mirror fields for z and y cones."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children: np.ndarray
    src_valid: np.ndarray
    merge_re: np.ndarray
    merge_im: np.ndarray
    slab_sbox_rows: Rows
    slab_cid_rows: Rows
    slab_du_abs: np.ndarray
    slab_du_sgn: np.ndarray
    slab_dv_abs: np.ndarray
    slab_dv_sgn: np.ndarray
    slab_dd3: np.ndarray
    slab_phi_re: np.ndarray
    slab_phi_im: np.ndarray


@dataclass(frozen=True)
class _MergeShiftZHost(_MergeShiftBaseHost):
    """Host mirror of :class:`MergeShiftZPlan`."""

    tgt_slab0: np.ndarray
    tgt_slab1: np.ndarray
    tgt_has1: np.ndarray
    tgt_use_decay0: np.ndarray
    tgt_xy_id: np.ndarray
    decay_one: np.ndarray
    split_xy_re: np.ndarray
    split_xy_im: np.ndarray


@dataclass(frozen=True)
class _MergeShiftYHost(_MergeShiftBaseHost):
    """Host mirror of :class:`MergeShiftYPlan`."""

    tgt_slab: np.ndarray
    tgt_x_id: np.ndarray
    split_x_re: np.ndarray
    split_x_im: np.ndarray


@dataclass(frozen=True)
class _MonomialOpsHost:
    """Host mirror of :class:`MonomialLevelDeviceOps`."""

    ops: Any
    work_dtype: np.dtype[Any]
    c2f_val: np.ndarray
    c2f_col: np.ndarray
    f2c_val: np.ndarray
    f2c_col: np.ndarray
    lam_pows: np.ndarray
    s_rho: np.ndarray
    ch_bits_lsb: np.ndarray
    m_bits_lsb: np.ndarray
    r_valid_m: np.ndarray
    even_m_rev: np.ndarray
    odd_m_rev: np.ndarray
    zero_m: np.ndarray
    zero_mode: np.ndarray
    ring_of_mode: tuple[np.ndarray, ...]
    ring_mode_rev_idx: tuple[np.ndarray, ...]
    ring_valid: tuple[np.ndarray, ...]
    jm_ring: np.ndarray
    jm_is_odd: np.ndarray
    e2t_reinsch_coeff: tuple[np.ndarray, ...]
    e2t_reinsch_sgn: tuple[np.ndarray, ...]
    e2t_cos_out_scale: tuple[np.ndarray, ...]
    e2t_sin_out_scale: tuple[np.ndarray, ...]
    cos_phi: tuple[np.ndarray, ...]
    sin_phi: tuple[np.ndarray, ...]
    c2_mode: tuple[np.ndarray, ...]
    s2_mode: tuple[np.ndarray, ...]
    sgn2_mode: tuple[np.ndarray, ...]
    coef2_mode: tuple[np.ndarray, ...]
    f_dd_pow: tuple[np.ndarray, ...]
    dec_pow: tuple[np.ndarray, ...]
    u_re_pow: tuple[np.ndarray, ...]
    u_im_pow: tuple[np.ndarray, ...]
    v_re_pow: tuple[np.ndarray, ...]
    v_im_pow: tuple[np.ndarray, ...]
    cid_du_abs: tuple[np.ndarray, ...]
    cid_du_sgn: tuple[np.ndarray, ...]
    cid_dv_abs: tuple[np.ndarray, ...]
    cid_dv_sgn: tuple[np.ndarray, ...]
    cid_dd3: tuple[np.ndarray, ...]
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    ring_mode_rows: tuple[Rows, ...]
    az_t2e_re_t: tuple[np.ndarray, ...]
    az_t2e_im_t: tuple[np.ndarray, ...]
    az_e2t_cos_re: tuple[np.ndarray, ...]
    az_e2t_cos_im: tuple[np.ndarray, ...]
    az_e2t_sin_re: tuple[np.ndarray, ...]
    az_e2t_sin_im: tuple[np.ndarray, ...]
    lam2: np.ndarray
    t2e_lm: np.ndarray
    t2e_lm_srho: np.ndarray
    e2t_w0: np.ndarray
    e2t_w1: np.ndarray
    ring_starts: tuple[np.ndarray, ...]
    even_ch_idx: np.ndarray
    odd_ch_idx: np.ndarray
    even_m_idx: np.ndarray
    odd_m_idx: np.ndarray
    az_t2e_ev: tuple[np.ndarray, ...]
    az_t2e_od: tuple[np.ndarray, ...]
    az_t2e_ev_t: tuple[np.ndarray, ...]
    az_t2e_od_t: tuple[np.ndarray, ...]
    az_e2t_c_ev: tuple[np.ndarray, ...]
    az_e2t_s_ev: tuple[np.ndarray, ...]
    az_e2t_c_od: tuple[np.ndarray, ...]
    az_e2t_s_od: tuple[np.ndarray, ...]
    az_e2t_c_ev_t: tuple[np.ndarray, ...]
    az_e2t_s_ev_t: tuple[np.ndarray, ...]
    az_e2t_c_od_t: tuple[np.ndarray, ...]
    az_e2t_s_od_t: tuple[np.ndarray, ...]
    cone_phi_re: tuple[np.ndarray, ...]
    cone_phi_im: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _BesselOpsHost:
    """Host mirror of :class:`BesselLevelDeviceOps`."""

    ops: Any
    work_dtype: np.dtype[Any]
    w_ev0: np.ndarray
    w_od0: np.ndarray
    w_ev1: np.ndarray | None
    w_od1: np.ndarray | None
    idx_ev: np.ndarray
    idx_od: np.ndarray
    e2t_w0: np.ndarray
    e2t_w1: np.ndarray | None
    e2t_cs: np.ndarray
    e2t_m: np.ndarray
    e2t_pz_sgn: np.ndarray
    zero_mode: np.ndarray
    ring_of_mode: tuple[np.ndarray, ...]
    f_dd_pow: tuple[np.ndarray, ...]
    dec_pow: tuple[np.ndarray, ...]
    u_re_pow: tuple[np.ndarray, ...]
    u_im_pow: tuple[np.ndarray, ...]
    v_re_pow: tuple[np.ndarray, ...]
    v_im_pow: tuple[np.ndarray, ...]
    cid_du_abs: tuple[np.ndarray, ...]
    cid_du_sgn: tuple[np.ndarray, ...]
    cid_dv_abs: tuple[np.ndarray, ...]
    cid_dv_sgn: tuple[np.ndarray, ...]
    cid_dd3: tuple[np.ndarray, ...]
    pre_val_by_axis: tuple[np.ndarray | None, ...]
    pre_col_by_axis: tuple[np.ndarray | None, ...]
    post_val_by_axis: tuple[np.ndarray | None, ...]
    post_col_by_axis: tuple[np.ndarray | None, ...]
    ring_mode_rows: tuple[Rows, ...]
    az_t2e_re_t: tuple[np.ndarray, ...]
    az_t2e_im_t: tuple[np.ndarray, ...]
    az_e2t_cos_re: tuple[np.ndarray, ...]
    az_e2t_cos_im: tuple[np.ndarray, ...]
    az_e2t_sin_re: tuple[np.ndarray, ...]
    az_e2t_sin_im: tuple[np.ndarray, ...]
    can_use_tiled_3d: bool
    tiled_ev_id: Rows | None
    tiled_od_id: Rows | None
    tiled_ev_mode_flat: np.ndarray | None
    tiled_od_mode_flat: np.ndarray | None
    tiled_rad_ev_val0: np.ndarray | None
    tiled_rad_od_val0: np.ndarray | None
    tiled_rad_e2t_ev0: np.ndarray | None
    tiled_rad_e2t_od0: np.ndarray | None
    tiled_ch_re_idx: np.ndarray | None
    tiled_ch_im_idx: np.ndarray | None
    tiled_az_re_t: tuple[np.ndarray, ...]
    tiled_az_im_t: tuple[np.ndarray, ...]
    tiled_az_adj_re_t: tuple[np.ndarray, ...]
    tiled_az_adj_im_t: tuple[np.ndarray, ...]
    pre_val_axpy_by_axis: tuple[np.ndarray | None, ...]
    pre_col_axpy_by_axis: tuple[np.ndarray | None, ...]
    post_val_axpy_by_axis: tuple[np.ndarray | None, ...]
    post_col_axpy_by_axis: tuple[np.ndarray | None, ...]
    cone_phi_re: tuple[np.ndarray, ...]
    cone_phi_im: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _SVDConePairHost:
    """Host mirror of :class:`SVDConePairDeviceOps` with precomputed 4-sign LUTs."""

    rank: int
    v_h_pos_re: np.ndarray
    v_h_pos_im: np.ndarray | None
    v_h_neg_re: np.ndarray
    v_h_neg_im: np.ndarray | None
    u_t_pos_re: np.ndarray
    u_t_pos_im: np.ndarray | None
    u_t_neg_re: np.ndarray
    u_t_neg_im: np.ndarray | None
    c_quad_t_re: np.ndarray
    c_quad_t_im: np.ndarray | None
    u_sgn_lut: np.ndarray
    v_sgn_lut: np.ndarray


@dataclass(frozen=True)
class _SVDOpsHost:
    """Host mirror of :class:`SVDLevelDeviceOps`."""

    ops: Any
    work_dtype: np.dtype[Any]
    extent_scale: float
    cone_pair: tuple[_SVDConePairHost, ...]
    cid_qid: tuple[np.ndarray, ...]
    cid_fxy: tuple[np.ndarray, ...]
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray


@dataclass(frozen=True)
class _LevelM2LHost:
    """Host mirror of :class:`LevelM2LPlan`."""

    level: int
    n_src_lev: int
    n_tgt_lev: int
    has_work: bool
    monomial_ops: _MonomialOpsHost | None
    svd_ops: _SVDOpsHost | None
    direct_cones: tuple[_DirectConeHost, ...]
    all_cousins_sbox_rows: Rows | None
    merge_z: tuple[_MergeShiftZHost | None, _MergeShiftZHost | None]
    merge_y: tuple[_MergeShiftYHost | None, _MergeShiftYHost | None]
    bessel_ops: _BesselOpsHost | None = None


@dataclass(frozen=True)
class _RSROpsHost:
    """Host mirror of cyclic :class:`RSROperators` with Loopty :class:`Rows`."""

    n_modes_mid: int
    wm_col: Rows
    wm_val: Rows
    wm_t_col: Rows
    wm_t_val: Rows
    wp_col: Rows
    wp_val: Rows
    wp_t_col: Rows
    wp_t_val: Rows
    t1_col: Rows
    t1_val: Rows
    t1_l2l_ev_col: Rows
    t1_l2l_ev_val: Rows
    t1_l2l_od_col: Rows
    t1_l2l_od_val: Rows
    t2_col: Rows
    t2_val: Rows
    t2_l2l_ev_col: Rows
    t2_l2l_ev_val: Rows
    t2_l2l_od_col: Rows
    t2_l2l_od_val: Rows
    t3_col: Rows
    t3_val: Rows
    t3_l2l_ev_col: Rows
    t3_l2l_ev_val: Rows
    t3_l2l_od_col: Rows
    t3_l2l_od_val: Rows
    ch_sz: np.ndarray
    mid_sz: np.ndarray
    mid_pz: np.ndarray
    par_pz: np.ndarray


@dataclass(frozen=True)
class _HierarchyHost:
    """Host mirror of :class:`LevelHierarchyPlan`."""

    parent_level: int
    child_level: int
    n_parents: int
    n_active_children: int
    child_ids: np.ndarray
    child_valid: np.ndarray
    parent_local_ids: np.ndarray
    active_child_parent: np.ndarray
    active_child_oct: np.ndarray
    active_child_dst: np.ndarray
    t_m2m: np.ndarray
    t_l2l_val: np.ndarray
    t_l2l_row: np.ndarray
    par_xor: np.ndarray | None = None
    rsr_ops: _RSROpsHost | None = None
    grp_child_dst_bulk8: Rows | None = None
    grp_child_bi_bulk8: Rows | None = None
    grp_child_oct_bulk8: Rows | None = None
    grp_child_dst_tail1: Rows | None = None
    grp_child_bi_tail1: Rows | None = None
    grp_child_oct_tail1: Rows | None = None


@dataclass(frozen=True)
class _List34LevelHost:
    """Host mirror of :class:`List34LevelPlan`."""

    n_tgt_boxes: int
    n_pairs: int
    case_mats_t_re: np.ndarray
    case_mats_t_im: np.ndarray | None
    pair_sbox_rows: Rows
    pair_case_rows: Rows
    pair_scale_rows: Rows
    dst_idx: np.ndarray
    box_gidx: np.ndarray | None


@dataclass(frozen=True)
class _List4Host:
    """Host mirror of :class:`List4DevicePlan`."""

    n_src_boxes: int
    n_cases: int
    src_gidx: np.ndarray
    level_plans: tuple[tuple[int, _List34LevelHost], ...]


def _precompute_e2e_phi(
    dec_pow: np.ndarray,
    u_re_pow: np.ndarray,
    u_im_pow: np.ndarray,
    v_re_pow: np.ndarray,
    v_im_pow: np.ndarray,
    cid_du_abs: np.ndarray,
    cid_du_sgn: np.ndarray,
    cid_dv_abs: np.ndarray,
    cid_dv_sgn: np.ndarray,
    cid_dd_idx: np.ndarray,
    dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute dense ``(n_cids, n_exp)`` complex shift arrays on host."""
    d_val = np.asarray(dec_pow, dtype=np.float64)[cid_dd_idx]
    ur = np.asarray(u_re_pow, dtype=np.float64)[cid_du_abs]
    ui = (
        np.asarray(cid_du_sgn, dtype=np.float64)[:, None]
        * np.asarray(u_im_pow, dtype=np.float64)[cid_du_abs]
    )
    vr = np.asarray(v_re_pow, dtype=np.float64)[cid_dv_abs]
    vi = (
        np.asarray(cid_dv_sgn, dtype=np.float64)[:, None]
        * np.asarray(v_im_pow, dtype=np.float64)[cid_dv_abs]
    )
    phi_re = np.ascontiguousarray(d_val * (ur * vr - ui * vi), dtype=dtype)
    phi_im = np.ascontiguousarray(d_val * (ur * vi + ui * vr), dtype=dtype)
    return phi_re, phi_im


def _build_azimuthal_tables(
    rule: Any, d: int, n_m: int, dt: np.dtype[Any]
) -> tuple[
    tuple[Rows, ...],
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
]:
    """Build per-axis ring CSR rows and azimuthal T2E/E2T tables."""
    m_arr = np.arange(n_m, dtype=np.int64)
    even_mask = (m_arr & 1) == 0
    odd_mask = ~even_mask
    rm_rows: list[Rows] = []
    ring_starts: list[np.ndarray] = []
    t2e_re: list[np.ndarray] = []
    t2e_im: list[np.ndarray] = []
    e2t_cre: list[np.ndarray] = []
    e2t_cim: list[np.ndarray] = []
    e2t_sre: list[np.ndarray] = []
    e2t_sim: list[np.ndarray] = []
    for ax in range(d):
        n_exp_ax = int(rule.mode_counts_by_axis[ax])
        starts_ax = np.ascontiguousarray(
            rule.ring_starts_by_axis[ax], dtype=np.int32
        )
        rm_rows.append(Rows(np.arange(n_exp_ax, dtype=np.int32), offsets=starts_ax))
        ring_starts.append(np.ascontiguousarray(starts_ax[:-1], dtype=np.int32))
        az_re = np.zeros((n_exp_ax, 2 * n_m), dtype=np.float64)
        az_im = np.zeros((n_exp_ax, 2 * n_m), dtype=np.float64)
        c_re = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        c_im = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        s_re = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        s_im = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        if d < 3:
            az_re[:, 0] = 1.0
            if n_m > 2:
                az_re[:, 2] = 1.0
            if n_m > 1:
                az_im[:, 1] = 1.0
            rw = np.asarray(rule.rad_weights, dtype=np.float64)
            c_re[:, 0] = rw
            if n_m > 1:
                c_im[:, 1] = rw
        else:
            c1 = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
            s1 = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
            ang = np.arctan2(s1, c1)[:, None] * m_arr[None, :].astype(np.float64)
            cm, sm = np.cos(ang), np.sin(ang)
            az_re[:, :n_m] = np.where(even_mask[None, :], cm, 0.0)
            az_re[:, n_m:] = np.where(even_mask[None, :], sm, 0.0)
            az_im[:, :n_m] = np.where(odd_mask[None, :], cm, 0.0)
            az_im[:, n_m:] = np.where(odd_mask[None, :], sm, 0.0)
            rom_ax = np.asarray(rule.ring_of_mode_by_axis[ax], dtype=np.int64)
            h_ax = np.asarray(rule.ring_counts_by_axis[ax], dtype=np.float64)
            rw = np.asarray(rule.rad_weights, dtype=np.float64)
            w_sc = (rw[rom_ax] / h_ax[rom_ax])[:, None]
            c_re = np.where(even_mask[None, :], w_sc * cm, 0.0)
            c_im = np.where(odd_mask[None, :], w_sc * cm, 0.0)
            s_re = np.where(even_mask[None, :], w_sc * sm, 0.0)
            s_im = np.where(odd_mask[None, :], w_sc * sm, 0.0)
        t2e_re.append(np.ascontiguousarray(az_re, dtype=dt))
        t2e_im.append(np.ascontiguousarray(az_im, dtype=dt))
        e2t_cre.append(np.ascontiguousarray(c_re, dtype=dt))
        e2t_cim.append(np.ascontiguousarray(c_im, dtype=dt))
        e2t_sre.append(np.ascontiguousarray(s_re, dtype=dt))
        e2t_sim.append(np.ascontiguousarray(s_im, dtype=dt))
    return (
        tuple(rm_rows),
        tuple(ring_starts),
        tuple(t2e_re),
        tuple(t2e_im),
        tuple(e2t_cre),
        tuple(e2t_cim),
        tuple(e2t_sre),
        tuple(e2t_sim),
    )


def _mirror_e2e_cone_tables(
    queue: Any, dev: Any, d: int, dt: np.dtype[Any]
) -> dict[str, tuple[np.ndarray, ...]]:
    """Mirror 1D-factored E2E shift tables and precompute dense ``phi``."""
    dec_pow = _h_tuple(queue, dev.dec_pow_dev)
    u_re_pow = _h_tuple(queue, dev.u_re_pow_dev)
    u_im_pow = _h_tuple(queue, dev.u_im_pow_dev)
    v_re_pow = _h_tuple(queue, dev.v_re_pow_dev)
    v_im_pow = _h_tuple(queue, dev.v_im_pow_dev)
    cid_du_abs = _h_tuple(queue, dev.cid_du_abs_dev)
    cid_du_sgn = _h_tuple(queue, dev.cid_du_sgn_dev)
    cid_dv_abs = _h_tuple(queue, dev.cid_dv_abs_dev)
    cid_dv_sgn = _h_tuple(queue, dev.cid_dv_sgn_dev)
    cid_dd3 = _h_tuple(queue, dev.cid_dd3_dev)
    phi_re, phi_im = [], []
    for cid_i in range(2 * d):
        ax = cid_i // 2
        pr, pi = _precompute_e2e_phi(
            dec_pow[ax], u_re_pow[ax], u_im_pow[ax], v_re_pow[ax], v_im_pow[ax],
            cid_du_abs[cid_i], cid_du_sgn[cid_i], cid_dv_abs[cid_i],
            cid_dv_sgn[cid_i], cid_dd3[cid_i], dt,
        )
        phi_re.append(pr)
        phi_im.append(pi)
    return {
        "f_dd_pow": _h_tuple(queue, dev.f_dd_pow_dev),
        "dec_pow": dec_pow,
        "u_re_pow": u_re_pow,
        "u_im_pow": u_im_pow,
        "v_re_pow": v_re_pow,
        "v_im_pow": v_im_pow,
        "cid_du_abs": cid_du_abs,
        "cid_du_sgn": cid_du_sgn,
        "cid_dv_abs": cid_dv_abs,
        "cid_dv_sgn": cid_dv_sgn,
        "cid_dd3": cid_dd3,
        "cone_phi_re": tuple(phi_re),
        "cone_phi_im": tuple(phi_im),
    }


def _mirror_monomial_ops(queue: Any, mdev: Any) -> _MonomialOpsHost:
    """Mirror :class:`MonomialLevelDeviceOps` to cached host NumPy tables."""

    def _build() -> _MonomialOpsHost:
        ops = mdev.ops
        dt = np.dtype(mdev.work_dtype)
        d, n_m = len(mdev.ring_of_mode_dev), int(ops.n_m)
        if d < 3:
            ev_ch_list = [0, 2] if n_m > 2 else [0]
            od_ch_list = [1] if n_m > 1 else [0]
            ev_m_list, od_m_list = [0], ([1] if n_m > 1 else [0])
        else:
            ev_ch_list = list(range(0, n_m, 2)) + [
                n_m + m for m in range(2, n_m, 2)
            ]
            od_ch_list = (
                list(range(1, n_m, 2)) + [n_m + m for m in range(1, n_m, 2)]
            ) or [0]
            ev_m_list = list(range(0, n_m, 2))
            od_m_list = list(range(1, n_m, 2)) or [0]
        even_ch_idx = np.ascontiguousarray(ev_ch_list, dtype=np.int32)
        odd_ch_idx = np.ascontiguousarray(od_ch_list, dtype=np.int32)
        even_m_idx = np.ascontiguousarray(ev_m_list, dtype=np.int32)
        odd_m_idx = np.ascontiguousarray(od_m_list, dtype=np.int32)

        (
            rm_rows, ring_starts, t2e_re, t2e_im,
            e2t_cre, e2t_cim, e2t_sre, e2t_sim,
        ) = _build_azimuthal_tables(ops.rule, d, n_m, dt)

        az_t2e_ev = tuple(
            np.ascontiguousarray(a[:, even_ch_idx].T, dtype=dt) for a in t2e_re
        )
        az_t2e_od = tuple(
            np.ascontiguousarray(a[:, odd_ch_idx].T, dtype=dt) for a in t2e_im
        )
        az_e2t_c_ev = tuple(
            np.ascontiguousarray(a[:, even_m_idx].T, dtype=dt) for a in e2t_cre
        )
        az_e2t_s_ev = tuple(
            np.ascontiguousarray(a[:, even_m_idx].T, dtype=dt) for a in e2t_sre
        )
        az_e2t_c_od = tuple(
            np.ascontiguousarray(a[:, odd_m_idx].T, dtype=dt) for a in e2t_cim
        )
        az_e2t_s_od = tuple(
            np.ascontiguousarray(a[:, odd_m_idx].T, dtype=dt) for a in e2t_sim
        )

        lam_pows_h = _h_arr(queue, mdev.lam_pows_dev)
        s_rho_h = _h_arr(queue, mdev.s_rho_dev)
        ch_bits_h = _h_arr(queue, mdev.ch_bits_lsb_dev)
        m_bits_h = _h_arr(queue, mdev.m_bits_lsb_dev)
        r_valid_m_h = _h_arr(queue, mdev.r_valid_m_dev)
        lam_pows_64 = np.asarray(lam_pows_h, dtype=np.float64)
        s_rho_64 = np.asarray(s_rho_h, dtype=np.float64)
        n_lam, n_rad = int(lam_pows_64.shape[1]), int(r_valid_m_h.shape[0])
        lam2_h = np.ascontiguousarray(lam_pows_h[1], dtype=dt)

        t2e_lm_64 = np.ones((n_lam, 2 * n_m), dtype=np.float64)
        for bit in range(5):
            t2e_lm_64[:, ch_bits_h[bit] != 0] *= lam_pows_64[bit, :, None]
        t2e_lm_h = np.ascontiguousarray(t2e_lm_64, dtype=dt)
        t2e_lm_srho_h = np.ascontiguousarray(
            t2e_lm_64 * s_rho_64[:, None], dtype=dt
        )

        lp_64 = np.zeros((n_lam, n_rad, n_m), dtype=np.float64)
        lp_r0 = np.ones((n_lam, n_m), dtype=np.float64)
        for bit in range(5):
            lp_r0[:, m_bits_h[bit] != 0] *= lam_pows_64[bit, :, None]
        r_valid_64 = np.asarray(r_valid_m_h, dtype=np.float64)
        lp_64[:, 0, :] = lp_r0
        for r_i in range(1, n_rad):
            lp_64[:, r_i, :] = (
                lp_64[:, r_i - 1, :]
                * lam_pows_64[1, :, None]
                * r_valid_64[r_i, None, :]
            )
        e2t_w0_64 = np.transpose(lp_64[:, ::-1, :], (1, 0, 2))
        e2t_w0_h = np.ascontiguousarray(e2t_w0_64, dtype=dt)
        e2t_w1_h = np.ascontiguousarray(
            e2t_w0_64 * s_rho_64[None, :, None], dtype=dt
        )
        cone_t = _mirror_e2e_cone_tables(queue, mdev, d, dt)
        return _MonomialOpsHost(
            ops=ops,
            work_dtype=mdev.work_dtype,
            c2f_val=_h_arr(queue, mdev.c2f_val_dev),
            c2f_col=_h_arr(queue, mdev.c2f_col_dev),
            f2c_val=_h_arr(queue, mdev.f2c_val_dev),
            f2c_col=_h_arr(queue, mdev.f2c_col_dev),
            lam_pows=lam_pows_h,
            s_rho=s_rho_h,
            ch_bits_lsb=ch_bits_h,
            m_bits_lsb=m_bits_h,
            r_valid_m=r_valid_m_h,
            even_m_rev=_h_arr(queue, mdev.even_m_rev_dev),
            odd_m_rev=_h_arr(queue, mdev.odd_m_rev_dev),
            zero_m=_h_arr(queue, mdev.zero_m_dev),
            zero_mode=_h_arr(queue, mdev.zero_mode_dev),
            ring_of_mode=_h_tuple(queue, mdev.ring_of_mode_dev),
            ring_mode_rev_idx=_h_tuple(queue, mdev.ring_mode_rev_idx_dev),
            ring_valid=_h_tuple(queue, mdev.ring_valid_dev),
            jm_ring=_h_arr(queue, mdev.jm_ring_dev),
            jm_is_odd=_h_arr(queue, mdev.jm_is_odd_dev),
            e2t_reinsch_coeff=_h_tuple(queue, mdev.e2t_reinsch_coeff_dev),
            e2t_reinsch_sgn=_h_tuple(queue, mdev.e2t_reinsch_sgn_dev),
            e2t_cos_out_scale=_h_tuple(queue, mdev.e2t_cos_out_scale_dev),
            e2t_sin_out_scale=_h_tuple(queue, mdev.e2t_sin_out_scale_dev),
            cos_phi=_h_tuple(queue, mdev.cos_phi_dev),
            sin_phi=_h_tuple(queue, mdev.sin_phi_dev),
            c2_mode=_h_tuple(queue, mdev.c2_mode_dev),
            s2_mode=_h_tuple(queue, mdev.s2_mode_dev),
            sgn2_mode=_h_tuple(queue, mdev.sgn2_mode_dev),
            coef2_mode=_h_tuple(queue, mdev.coef2_mode_dev),
            swap_z2y_val=_h_arr(queue, mdev.swap_z2y_val_dev),
            swap_z2y_col=_h_arr(queue, mdev.swap_z2y_col_dev),
            swap_z2x_val=_h_arr(queue, mdev.swap_z2x_val_dev),
            swap_z2x_col=_h_arr(queue, mdev.swap_z2x_col_dev),
            swap_y2z_t_val=_h_arr(queue, mdev.swap_y2z_t_val_dev),
            swap_y2z_t_col=_h_arr(queue, mdev.swap_y2z_t_col_dev),
            swap_x2z_t_val=_h_arr(queue, mdev.swap_x2z_t_val_dev),
            swap_x2z_t_col=_h_arr(queue, mdev.swap_x2z_t_col_dev),
            ring_mode_rows=rm_rows,
            az_t2e_re_t=t2e_re,
            az_t2e_im_t=t2e_im,
            az_e2t_cos_re=e2t_cre,
            az_e2t_cos_im=e2t_cim,
            az_e2t_sin_re=e2t_sre,
            az_e2t_sin_im=e2t_sim,
            lam2=lam2_h,
            t2e_lm=t2e_lm_h,
            t2e_lm_srho=t2e_lm_srho_h,
            e2t_w0=e2t_w0_h,
            e2t_w1=e2t_w1_h,
            ring_starts=ring_starts,
            even_ch_idx=even_ch_idx,
            odd_ch_idx=odd_ch_idx,
            even_m_idx=even_m_idx,
            odd_m_idx=odd_m_idx,
            az_t2e_ev=az_t2e_ev,
            az_t2e_od=az_t2e_od,
            az_t2e_ev_t=tuple(np.ascontiguousarray(a.T) for a in az_t2e_ev),
            az_t2e_od_t=tuple(np.ascontiguousarray(a.T) for a in az_t2e_od),
            az_e2t_c_ev=az_e2t_c_ev,
            az_e2t_s_ev=az_e2t_s_ev,
            az_e2t_c_od=az_e2t_c_od,
            az_e2t_s_od=az_e2t_s_od,
            az_e2t_c_ev_t=tuple(np.ascontiguousarray(a.T) for a in az_e2t_c_ev),
            az_e2t_s_ev_t=tuple(np.ascontiguousarray(a.T) for a in az_e2t_s_ev),
            az_e2t_c_od_t=tuple(np.ascontiguousarray(a.T) for a in az_e2t_c_od),
            az_e2t_s_od_t=tuple(np.ascontiguousarray(a.T) for a in az_e2t_s_od),
            **cone_t,
        )

    return _cached_host_mirror(mdev, _build)


def _mirror_bessel_ops(queue: Any, bdev: Any) -> _BesselOpsHost:
    """Mirror :class:`BesselLevelDeviceOps` to cached host NumPy tables."""

    def _build() -> _BesselOpsHost:
        ops = bdev.ops
        dt = np.dtype(bdev.work_dtype)
        d, n_m = len(bdev.ring_of_mode_dev), int(ops.n_m)
        (
            rm_rows, _, t2e_re, t2e_im, e2t_cre, e2t_cim, e2t_sre, e2t_sim
        ) = _build_azimuthal_tables(ops.rule, d, n_m, dt)

        w_ev0_h = _h_arr(queue, bdev.w_ev0_dev)
        w_od0_h = _h_arr(queue, bdev.w_od0_dev)
        idx_ev_h = _h_arr(queue, bdev.idx_ev_dev)
        idx_od_h = _h_arr(queue, bdev.idx_od_dev)
        e2t_w0_h = _h_arr(queue, bdev.e2t_w0_dev)
        e2t_cs_h = _h_arr(queue, bdev.e2t_cs_dev)
        e2t_m_h = _h_arr(queue, bdev.e2t_m_dev)
        e2t_pz_sgn_h = _h_arr(queue, bdev.e2t_pz_sgn_dev)
        pre_v = _h_opt_tuple(queue, bdev.pre_val_dev_by_axis)
        pre_c = _h_opt_tuple(queue, bdev.pre_col_dev_by_axis)
        post_v = _h_opt_tuple(queue, bdev.post_val_dev_by_axis)
        post_c = _h_opt_tuple(queue, bdev.post_col_dev_by_axis)

        can_tiled = bool(
            d == 3
            and int(ops.n_gamma) == 2
            and bool(ops.use_lz_decoupling)
            and int(e2t_w0_h.shape[0]) == 1
            and int(e2t_w0_h.shape[2]) > 1
        )
        tiled_ev_id = tiled_od_id = None
        tiled_ev_flat = tiled_od_flat = None
        tiled_rad_ev0 = tiled_rad_od0 = tiled_e2t_ev0 = tiled_e2t_od0 = None
        tiled_ch_re = tiled_ch_im = None
        tiled_az_re: list[np.ndarray] = []
        tiled_az_im: list[np.ndarray] = []
        tiled_az_adj_re: list[np.ndarray] = []
        tiled_az_adj_im: list[np.ndarray] = []

        if can_tiled:
            n_ch_p, n_modes_b = 2 * n_m, int(e2t_w0_h.shape[2])
            mode_ch = (
                e2t_cs_h[0].astype(np.int64) * n_m + e2t_m_h[0].astype(np.int64)
            )
            ev_offs = np.zeros(n_ch_p + 1, dtype=np.int32)
            od_offs = np.zeros(n_ch_p + 1, dtype=np.int32)
            ev_modes: list[int] = []
            od_modes: list[int] = []
            ev_t2e_cols: list[np.ndarray] = []
            od_t2e_cols: list[np.ndarray] = []
            ev_e2t_cols: list[np.ndarray] = []
            od_e2t_cols: list[np.ndarray] = []
            for c in range(n_ch_p):
                ev_map = {
                    int(idx_ev_h[r, c]): r
                    for r in range(idx_ev_h.shape[0])
                    if float(np.max(np.abs(w_ev0_h[r, :, c]))) > 0.0
                }
                od_map = {
                    int(idx_od_h[r, c]): r
                    for r in range(idx_od_h.shape[0])
                    if float(np.max(np.abs(w_od0_h[r, :, c]))) > 0.0
                }
                for mu in range(n_modes_b):
                    if int(mode_ch[mu]) != c:
                        continue
                    if float(e2t_pz_sgn_h[mu]) > 0.0:
                        r_slot = ev_map.get(mu)
                        if r_slot is not None:
                            ev_modes.append(mu)
                            ev_t2e_cols.append(w_ev0_h[r_slot, :, c])
                            ev_e2t_cols.append(e2t_w0_h[0, :, mu])
                    else:
                        r_slot = od_map.get(mu)
                        if r_slot is not None:
                            od_modes.append(mu)
                            od_t2e_cols.append(w_od0_h[r_slot, :, c])
                            od_e2t_cols.append(e2t_w0_h[0, :, mu])
                ev_offs[c + 1], od_offs[c + 1] = len(ev_modes), len(od_modes)

            ch_re = [
                cs * n_m + m
                for cs in (0, 1)
                for m in range(n_m)
                if (m & 1) == 0 and not (cs == 1 and m == 0)
            ]
            ch_im = [
                cs * n_m + m
                for cs in (0, 1)
                for m in range(n_m)
                if (m & 1) == 1
            ]
            if (
                not ev_modes
                or not od_modes
                or (len(ev_modes) + len(od_modes) != n_modes_b)
                or not ch_re
                or not ch_im
            ):
                can_tiled = False
            else:
                tiled_ev_id = Rows(
                    np.arange(len(ev_modes), dtype=np.int32), offsets=ev_offs
                )
                tiled_od_id = Rows(
                    np.arange(len(od_modes), dtype=np.int32), offsets=od_offs
                )
                tiled_ev_flat = np.ascontiguousarray(ev_modes, dtype=np.int32)
                tiled_od_flat = np.ascontiguousarray(od_modes, dtype=np.int32)
                tiled_rad_ev0 = np.ascontiguousarray(
                    np.stack(ev_t2e_cols, axis=1), dtype=dt
                )
                tiled_rad_od0 = np.ascontiguousarray(
                    np.stack(od_t2e_cols, axis=1), dtype=dt
                )
                tiled_e2t_ev0 = np.ascontiguousarray(
                    np.stack(ev_e2t_cols, axis=1), dtype=dt
                )
                tiled_e2t_od0 = np.ascontiguousarray(
                    np.stack(od_e2t_cols, axis=1), dtype=dt
                )
                tiled_ch_re = np.ascontiguousarray(ch_re, dtype=np.int32)
                tiled_ch_im = np.ascontiguousarray(ch_im, dtype=np.int32)
                for ax in range(d):
                    tiled_az_re.append(
                        np.ascontiguousarray(t2e_re[ax][:, ch_re], dtype=dt)
                    )
                    tiled_az_im.append(
                        np.ascontiguousarray(t2e_im[ax][:, ch_im], dtype=dt)
                    )
                    n_exp_ax = int(t2e_re[ax].shape[0])
                    adj_re = np.empty((n_exp_ax, len(ch_re)), dtype=dt)
                    for i_c, ch_id in enumerate(ch_re):
                        cs_i, m_i = divmod(ch_id, n_m)
                        adj_re[:, i_c] = (
                            e2t_cre[ax][:, m_i] if cs_i == 0 else e2t_sre[ax][:, m_i]
                        )
                    adj_im = np.empty((n_exp_ax, len(ch_im)), dtype=dt)
                    for i_c, ch_id in enumerate(ch_im):
                        cs_i, m_i = divmod(ch_id, n_m)
                        adj_im[:, i_c] = (
                            e2t_cim[ax][:, m_i] if cs_i == 0 else e2t_sim[ax][:, m_i]
                        )
                    tiled_az_adj_re.append(np.ascontiguousarray(adj_re, dtype=dt))
                    tiled_az_adj_im.append(np.ascontiguousarray(adj_im, dtype=dt))

        cone_t = _mirror_e2e_cone_tables(queue, bdev, d, dt)
        return _BesselOpsHost(
            ops=ops,
            work_dtype=dt,
            w_ev0=w_ev0_h,
            w_od0=w_od0_h,
            w_ev1=_h_arr_opt(queue, bdev.w_ev1_dev),
            w_od1=_h_arr_opt(queue, bdev.w_od1_dev),
            idx_ev=idx_ev_h,
            idx_od=idx_od_h,
            e2t_w0=e2t_w0_h,
            e2t_w1=_h_arr_opt(queue, bdev.e2t_w1_dev),
            e2t_cs=e2t_cs_h,
            e2t_m=e2t_m_h,
            e2t_pz_sgn=e2t_pz_sgn_h,
            zero_mode=_h_arr(queue, bdev.zero_mode_dev),
            ring_of_mode=_h_tuple(queue, bdev.ring_of_mode_dev),
            pre_val_by_axis=pre_v,
            pre_col_by_axis=pre_c,
            post_val_by_axis=post_v,
            post_col_by_axis=post_c,
            ring_mode_rows=rm_rows,
            az_t2e_re_t=t2e_re,
            az_t2e_im_t=t2e_im,
            az_e2t_cos_re=e2t_cre,
            az_e2t_cos_im=e2t_cim,
            az_e2t_sin_re=e2t_sre,
            az_e2t_sin_im=e2t_sim,
            can_use_tiled_3d=can_tiled,
            tiled_ev_id=tiled_ev_id,
            tiled_od_id=tiled_od_id,
            tiled_ev_mode_flat=tiled_ev_flat,
            tiled_od_mode_flat=tiled_od_flat,
            tiled_rad_ev_val0=tiled_rad_ev0,
            tiled_rad_od_val0=tiled_rad_od0,
            tiled_rad_e2t_ev0=tiled_e2t_ev0,
            tiled_rad_e2t_od0=tiled_e2t_od0,
            tiled_ch_re_idx=tiled_ch_re,
            tiled_ch_im_idx=tiled_ch_im,
            tiled_az_re_t=tuple(tiled_az_re),
            tiled_az_im_t=tuple(tiled_az_im),
            tiled_az_adj_re_t=tuple(tiled_az_adj_re),
            tiled_az_adj_im_t=tuple(tiled_az_adj_im),
            pre_val_axpy_by_axis=pre_v,
            pre_col_axpy_by_axis=pre_c,
            post_val_axpy_by_axis=post_v,
            post_col_axpy_by_axis=post_c,
            **cone_t,
        )

    return _cached_host_mirror(bdev, _build)


def _mirror_svd_ops(queue: Any, sdev: Any) -> _SVDOpsHost:
    """Mirror :class:`SVDLevelDeviceOps` with precomputed 4-sign LUTs."""

    def _build() -> _SVDOpsHost:
        dt = np.dtype(sdev.work_dtype)
        pairs: list[_SVDConePairHost] = []
        for cp in sdev.cone_pair_dev:
            usx, usy = _h_arr(queue, cp.u_sx_dev), _h_arr(queue, cp.u_sy_dev)
            vsx, vsy = _h_arr(queue, cp.v_sx_dev), _h_arr(queue, cp.v_sy_dev)
            ones = np.ones_like(usx)
            pairs.append(
                _SVDConePairHost(
                    rank=int(cp.rank),
                    v_h_pos_re=_h_arr(queue, cp.v_h_pos_re),
                    v_h_pos_im=_h_arr_opt(queue, cp.v_h_pos_im),
                    v_h_neg_re=_h_arr(queue, cp.v_h_neg_re),
                    v_h_neg_im=_h_arr_opt(queue, cp.v_h_neg_im),
                    u_t_pos_re=_h_arr(queue, cp.u_t_pos_re),
                    u_t_pos_im=_h_arr_opt(queue, cp.u_t_pos_im),
                    u_t_neg_re=_h_arr(queue, cp.u_t_neg_re),
                    u_t_neg_im=_h_arr_opt(queue, cp.u_t_neg_im),
                    c_quad_t_re=_h_arr(queue, cp.c_quad_t_re),
                    c_quad_t_im=_h_arr_opt(queue, cp.c_quad_t_im),
                    u_sgn_lut=np.ascontiguousarray(
                        np.stack([ones, usx, usy, usx * usy], axis=0), dtype=dt
                    ),
                    v_sgn_lut=np.ascontiguousarray(
                        np.stack([ones, vsx, vsy, vsx * vsy], axis=0), dtype=dt
                    ),
                )
            )
        cid_fxy = tuple(
            np.ascontiguousarray(
                (_h_arr(queue, fx) != 0).astype(np.int32)
                | ((_h_arr(queue, fy) != 0).astype(np.int32) << 1),
                dtype=np.int32,
            )
            for fx, fy in zip(sdev.cid_fx_dev, sdev.cid_fy_dev, strict=True)
        )
        return _SVDOpsHost(
            ops=sdev.ops,
            work_dtype=dt,
            extent_scale=float(sdev.extent_scale),
            cone_pair=tuple(pairs),
            cid_qid=_h_tuple(queue, sdev.cid_qid_dev),
            cid_fxy=cid_fxy,
            swap_z2y_val=_h_arr(queue, sdev.swap_z2y_val_dev),
            swap_z2y_col=_h_arr(queue, sdev.swap_z2y_col_dev),
            swap_z2x_val=_h_arr(queue, sdev.swap_z2x_val_dev),
            swap_z2x_col=_h_arr(queue, sdev.swap_z2x_col_dev),
            swap_y2z_t_val=_h_arr(queue, sdev.swap_y2z_t_val_dev),
            swap_y2z_t_col=_h_arr(queue, sdev.swap_y2z_t_col_dev),
            swap_x2z_t_val=_h_arr(queue, sdev.swap_x2z_t_val_dev),
            swap_x2z_t_col=_h_arr(queue, sdev.swap_x2z_t_col_dev),
        )

    return _cached_host_mirror(sdev, _build)


def _mirror_merge_common(
    queue: Any, mp: Any, mh: _MonomialOpsHost | _BesselOpsHost, ax: int
) -> dict[str, Any]:
    """Mirror common CGR99 slab-merge fields and precompute slab ``phi``."""
    sbox_r = _h_rows(queue, mp.slab_sbox_rows)
    cid_r = _h_rows(queue, mp.slab_cid_rows)
    assert sbox_r is not None and cid_r is not None
    du_abs = _h_arr(queue, mp.slab_du_abs_dev)
    du_sgn = _h_arr(queue, mp.slab_du_sgn_dev)
    dv_abs = _h_arr(queue, mp.slab_dv_abs_dev)
    dv_sgn = _h_arr(queue, mp.slab_dv_sgn_dev)
    dd3 = _h_arr(queue, mp.slab_dd3_dev)
    phi_re, phi_im = _precompute_e2e_phi(
        mh.dec_pow[ax], mh.u_re_pow[ax], mh.u_im_pow[ax],
        mh.v_re_pow[ax], mh.v_im_pow[ax],
        du_abs, du_sgn, dv_abs, dv_sgn, dd3, np.dtype(mh.work_dtype),
    )
    return {
        "n_src_slabs": int(mp.n_src_slabs),
        "n_tgt_slabs": int(mp.n_tgt_slabs),
        "src_children": _h_arr(queue, mp.src_children_dev),
        "src_valid": _h_arr(queue, mp.src_valid_dev),
        "merge_re": _h_arr(queue, mp.merge_re_dev),
        "merge_im": _h_arr(queue, mp.merge_im_dev),
        "slab_sbox_rows": sbox_r,
        "slab_cid_rows": cid_r,
        "slab_du_abs": du_abs,
        "slab_du_sgn": du_sgn,
        "slab_dv_abs": dv_abs,
        "slab_dv_sgn": dv_sgn,
        "slab_dd3": dd3,
        "slab_phi_re": phi_re,
        "slab_phi_im": phi_im,
    }


def _mirror_merge_z(
    queue: Any, mz: Any, mh: _MonomialOpsHost | _BesselOpsHost | None
) -> _MergeShiftZHost | None:
    """Mirror :class:`MergeShiftZPlan` onto host NumPy arrays."""
    if mz is None:
        return None
    assert mh is not None
    return _MergeShiftZHost(
        **_mirror_merge_common(queue, mz, mh, 0),
        tgt_slab0=_h_arr(queue, mz.tgt_slab0_dev),
        tgt_slab1=_h_arr(queue, mz.tgt_slab1_dev),
        tgt_has1=_h_arr(queue, mz.tgt_has1_dev),
        tgt_use_decay0=_h_arr(queue, mz.tgt_use_decay0_dev),
        tgt_xy_id=_h_arr(queue, mz.tgt_xy_id_dev),
        decay_one=_h_arr(queue, mz.decay_one_dev),
        split_xy_re=_h_arr(queue, mz.split_xy_re_dev),
        split_xy_im=_h_arr(queue, mz.split_xy_im_dev),
    )


def _mirror_merge_y(
    queue: Any, my: Any, mh: _MonomialOpsHost | _BesselOpsHost | None
) -> _MergeShiftYHost | None:
    """Mirror :class:`MergeShiftYPlan` onto host NumPy arrays."""
    if my is None:
        return None
    assert mh is not None
    return _MergeShiftYHost(
        **_mirror_merge_common(queue, my, mh, 1),
        tgt_slab=_h_arr(queue, my.tgt_slab_dev),
        tgt_x_id=_h_arr(queue, my.tgt_x_id_dev),
        split_x_re=_h_arr(queue, my.split_x_re_dev),
        split_x_im=_h_arr(queue, my.split_x_im_dev),
    )


def _mirror_level_m2l_plan(queue: Any, plan_lv: Any) -> _LevelM2LHost:
    """Mirror :class:`LevelM2LPlan` onto cached host NumPy tables."""

    def _build() -> _LevelM2LHost:
        mh = (
            _mirror_monomial_ops(queue, plan_lv.monomial_ops)
            if plan_lv.monomial_ops is not None
            else None
        )
        bh = (
            _mirror_bessel_ops(queue, plan_lv.bessel_ops)
            if getattr(plan_lv, "bessel_ops", None) is not None
            else None
        )
        exp_ops = mh if mh is not None else bh
        return _LevelM2LHost(
            level=int(plan_lv.level),
            n_src_lev=int(plan_lv.n_src_lev),
            n_tgt_lev=int(plan_lv.n_tgt_lev),
            has_work=bool(plan_lv.has_work),
            monomial_ops=mh,
            svd_ops=(
                _mirror_svd_ops(queue, plan_lv.svd_ops)
                if plan_lv.svd_ops is not None
                else None
            ),
            direct_cones=tuple(
                _DirectConeHost(
                    n_pairs=int(c.n_pairs),
                    pair_sbox_rows=_h_rows(queue, c.pair_sbox_rows),
                    pair_cid_rows=_h_rows(queue, c.pair_cid_rows),
                )
                for c in plan_lv.direct_cones
            ),
            all_cousins_sbox_rows=_h_rows(queue, plan_lv.all_cousins_sbox_rows),
            merge_z=(
                _mirror_merge_z(queue, plan_lv.merge_z[0], exp_ops),
                _mirror_merge_z(queue, plan_lv.merge_z[1], exp_ops),
            ),
            merge_y=(
                _mirror_merge_y(queue, plan_lv.merge_y[0], exp_ops),
                _mirror_merge_y(queue, plan_lv.merge_y[1], exp_ops),
            ),
            bessel_ops=bh,
        )

    return _cached_host_mirror(plan_lv, _build)


def _mirror_rsr_ops(rsr: Any, dt: np.dtype[Any]) -> _RSROpsHost:
    """Cast cyclic :class:`RSROperators` tables to *dt* with :class:`Rows`."""
    cache = getattr(rsr, "_native_c_host_by_dt", None)
    if isinstance(cache, dict) and dt.str in cache:
        return cache[dt.str]

    def _rp(prefix: str) -> tuple[Rows, Rows]:
        offs = np.ascontiguousarray(getattr(rsr, f"{prefix}_offs"), dtype=np.int32)
        cols = np.ascontiguousarray(getattr(rsr, f"{prefix}_cols"), dtype=np.int32)
        vals = np.ascontiguousarray(getattr(rsr, f"{prefix}_vals"), dtype=dt)
        return Rows(cols, offsets=offs), Rows(vals, offsets=offs)

    wm_col, wm_val = _rp("wm")
    wm_t_col, wm_t_val = _rp("wm_t")
    wp_col, wp_val = _rp("wp")
    wp_t_col, wp_t_val = _rp("wp_t")
    t1_col, t1_val = _rp("t1_m2m")
    t1e_col, t1e_val = _rp("t1_l2l_ev")
    t1o_col, t1o_val = _rp("t1_l2l_od")
    t2_col, t2_val = _rp("t2_m2m")
    t2e_col, t2e_val = _rp("t2_l2l_ev")
    t2o_col, t2o_val = _rp("t2_l2l_od")
    t3_col, t3_val = _rp("t3_m2m")
    t3e_col, t3e_val = _rp("t3_l2l_ev")
    t3o_col, t3o_val = _rp("t3_l2l_od")
    host = _RSROpsHost(
        n_modes_mid=int(rsr.basis_mid.n_modes),
        wm_col=wm_col, wm_val=wm_val, wm_t_col=wm_t_col, wm_t_val=wm_t_val,
        wp_col=wp_col, wp_val=wp_val, wp_t_col=wp_t_col, wp_t_val=wp_t_val,
        t1_col=t1_col, t1_val=t1_val,
        t1_l2l_ev_col=t1e_col, t1_l2l_ev_val=t1e_val,
        t1_l2l_od_col=t1o_col, t1_l2l_od_val=t1o_val,
        t2_col=t2_col, t2_val=t2_val,
        t2_l2l_ev_col=t2e_col, t2_l2l_ev_val=t2e_val,
        t2_l2l_od_col=t2o_col, t2_l2l_od_val=t2o_val,
        t3_col=t3_col, t3_val=t3_val,
        t3_l2l_ev_col=t3e_col, t3_l2l_ev_val=t3e_val,
        t3_l2l_od_col=t3o_col, t3_l2l_od_val=t3o_val,
        ch_sz=np.ascontiguousarray(rsr.ch_sz, dtype=dt),
        mid_sz=np.ascontiguousarray(rsr.mid_sz, dtype=dt),
        mid_pz=np.ascontiguousarray(rsr.mid_pz, dtype=np.int32),
        par_pz=np.ascontiguousarray(rsr.par_pz, dtype=np.int32),
    )
    with contextlib.suppress(Exception):
        if not isinstance(cache, dict):
            cache = {}
            object.__setattr__(rsr, "_native_c_host_by_dt", cache)
        cache[dt.str] = host
    return host


def _build_grp_child_scatter_rows(
    act_p: np.ndarray,
    act_o: np.ndarray,
    act_d: np.ndarray,
    p_start: int,
    p_end: int,
    tile_p: int,
) -> tuple[Rows, Rows, Rows]:
    """Build per-group ``(dst, bi, oct)`` ragged CSR scatter tables."""
    n_g = int(p_end - p_start) // int(tile_p)
    mask = (act_p >= p_start) & (act_p < p_end)
    offs = np.zeros(n_g + 1, dtype=np.int32)
    if np.any(mask):
        p_rel = act_p[mask] - p_start
        g_id = p_rel // int(tile_p)
        order = np.argsort(g_id, kind="stable")
        counts = np.bincount(g_id[order], minlength=n_g).astype(np.int32)
        np.cumsum(counts, out=offs[1:])
        bi_id = (p_rel % int(tile_p)).astype(np.int32)
        return (
            Rows(
                np.ascontiguousarray(act_d[mask][order], dtype=np.int32),
                offsets=offs,
            ),
            Rows(np.ascontiguousarray(bi_id[order], dtype=np.int32), offsets=offs),
            Rows(
                np.ascontiguousarray(act_o[mask][order], dtype=np.int32),
                offsets=offs,
            ),
        )
    empty = np.zeros(0, dtype=np.int32)
    return Rows(empty, offsets=offs), Rows(empty, offsets=offs), Rows(
        empty, offsets=offs
    )


def _mirror_hierarchy_plan(queue: Any, hplan: Any) -> _HierarchyHost:
    """Mirror :class:`LevelHierarchyPlan` onto cached host NumPy tables."""

    def _build() -> _HierarchyHost:
        child_valid = _h_arr(queue, hplan.child_valid_dev)
        rsr_raw = getattr(hplan, "rsr_ops", None)
        rsr_host = (
            _mirror_rsr_ops(rsr_raw, np.dtype(child_valid.dtype))
            if rsr_raw is not None
            else None
        )
        act_p = _h_arr(queue, hplan.active_child_parent_dev)
        act_o = _h_arr(queue, hplan.active_child_oct_dev)
        act_d = _h_arr(queue, hplan.active_child_dst_dev)
        n_par = int(hplan.n_parents)
        g_dst8 = g_bi8 = g_oct8 = g_dst1 = g_bi1 = g_oct1 = None
        if rsr_host is not None and n_par > 0:
            n_bulk = (n_par // 8) * 8
            if n_bulk > 0:
                g_dst8, g_bi8, g_oct8 = _build_grp_child_scatter_rows(
                    act_p, act_o, act_d, 0, n_bulk, 8
                )
            if n_bulk < n_par:
                g_dst1, g_bi1, g_oct1 = _build_grp_child_scatter_rows(
                    act_p, act_o, act_d, n_bulk, n_par, 1
                )
        return _HierarchyHost(
            parent_level=int(hplan.parent_level),
            child_level=int(hplan.child_level),
            n_parents=n_par,
            n_active_children=int(hplan.n_active_children),
            child_ids=_h_arr(queue, hplan.child_ids_dev),
            child_valid=child_valid,
            parent_local_ids=_h_arr(queue, hplan.parent_local_ids_dev),
            active_child_parent=act_p,
            active_child_oct=act_o,
            active_child_dst=act_d,
            t_m2m=_h_arr(queue, hplan.t_m2m_dev),
            t_l2l_val=_h_arr(queue, hplan.t_l2l_val_dev),
            t_l2l_row=_h_arr(queue, hplan.t_l2l_row_dev),
            par_xor=_h_arr_opt(queue, getattr(hplan, "par_xor_dev", None)),
            rsr_ops=rsr_host,
            grp_child_dst_bulk8=g_dst8,
            grp_child_bi_bulk8=g_bi8,
            grp_child_oct_bulk8=g_oct8,
            grp_child_dst_tail1=g_dst1,
            grp_child_bi_tail1=g_bi1,
            grp_child_oct_tail1=g_oct1,
        )

    return _cached_host_mirror(hplan, _build)


def _mirror_list34_level_plan(queue: Any, plan_lv: Any) -> _List34LevelHost:
    """Mirror :class:`List34LevelPlan` onto cached host NumPy tables."""

    def _build() -> _List34LevelHost:
        ps = _h_rows(queue, plan_lv.pair_sbox_rows)
        pc = _h_rows(queue, plan_lv.pair_case_rows)
        psc = _h_rows(queue, plan_lv.pair_scale_rows)
        assert ps is not None and pc is not None and psc is not None
        return _List34LevelHost(
            n_tgt_boxes=int(plan_lv.n_tgt_boxes),
            n_pairs=int(plan_lv.n_pairs),
            case_mats_t_re=_h_arr(queue, plan_lv.case_mats_t_re_dev),
            case_mats_t_im=_h_arr_opt(queue, plan_lv.case_mats_t_im_dev),
            pair_sbox_rows=ps,
            pair_case_rows=pc,
            pair_scale_rows=psc,
            dst_idx=_h_arr(queue, plan_lv.dst_idx_dev),
            box_gidx=_h_arr_opt(queue, plan_lv.box_gidx_dev),
        )

    return _cached_host_mirror(plan_lv, _build)


def _mirror_list4_plan(queue: Any, plan_l4: Any) -> _List4Host:
    """Mirror :class:`List4DevicePlan` onto cached host NumPy tables."""

    def _build() -> _List4Host:
        return _List4Host(
            n_src_boxes=int(plan_l4.n_src_boxes),
            n_cases=int(plan_l4.n_cases),
            src_gidx=_h_arr(queue, plan_l4.src_gidx_dev),
            level_plans=tuple(
                (int(lev), _mirror_list34_level_plan(queue, plv))
                for lev, plv in plan_l4.level_plans
            ),
        )

    return _cached_host_mirror(plan_l4, _build)
