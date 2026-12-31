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


def _h_dev_fields(
    queue: Any, src: Any, names: tuple[str, ...]
) -> dict[str, Any]:
    """Mirror ``<name>_dev`` attributes of *src* to host NumPy arrays."""
    return {nm: _h_arr(queue, getattr(src, f"{nm}_dev")) for nm in names}


_SWAP_FIELDS = (
    "swap_z2y_val",
    "swap_z2y_col",
    "swap_z2x_val",
    "swap_z2x_col",
    "swap_y2z_t_val",
    "swap_y2z_t_col",
    "swap_x2z_t_val",
    "swap_x2z_t_col",
)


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
class _ExpConeOpsBaseHost:
    """Shared host mirror fields for monomial and Bessel exponential M2L ops."""

    ops: Any
    work_dtype: np.dtype[Any]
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
    ring_mode_rows: tuple[Rows, ...]
    az_t2e_re_t: tuple[np.ndarray, ...]
    az_t2e_im_t: tuple[np.ndarray, ...]
    az_e2t_cos_re: tuple[np.ndarray, ...]
    az_e2t_cos_im: tuple[np.ndarray, ...]
    az_e2t_sin_re: tuple[np.ndarray, ...]
    az_e2t_sin_im: tuple[np.ndarray, ...]
    cone_phi_re: tuple[np.ndarray, ...]
    cone_phi_im: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _MonomialOpsHost(_ExpConeOpsBaseHost):
    """Host mirror of :class:`MonomialLevelDeviceOps`."""

    c2f_val: np.ndarray
    c2f_col: np.ndarray
    f2c_val: np.ndarray
    f2c_col: np.ndarray
    lam_pows: np.ndarray
    s_rho: np.ndarray
    ch_bits_lsb: np.ndarray
    m_bits_lsb: np.ndarray
    r_valid_m: np.ndarray
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    lam2: np.ndarray
    t2e_lm: np.ndarray
    t2e_lm_srho: np.ndarray
    e2t_w0: np.ndarray
    e2t_w1: np.ndarray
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


@dataclass(frozen=True)
class _BesselOpsHost(_ExpConeOpsBaseHost):
    """Host mirror of :class:`BesselLevelDeviceOps`."""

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
    pre_val_by_axis: tuple[np.ndarray | None, ...]
    pre_col_by_axis: tuple[np.ndarray | None, ...]
    post_val_by_axis: tuple[np.ndarray | None, ...]
    post_col_by_axis: tuple[np.ndarray | None, ...]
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


@dataclass(frozen=True)
class _SVDConePairHost:
    """Host mirror of :class:`SVDConePairDeviceOps` with 4-sign LUTs."""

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
    return (
        np.ascontiguousarray(d_val * (ur * vr - ui * vi), dtype=dtype),
        np.ascontiguousarray(d_val * (ur * vi + ui * vr), dtype=dtype),
    )


def _mirror_exp_cone_common(
    queue: Any, dev: Any, d: int, n_m: int, dt: np.dtype[Any]
) -> dict[str, Any]:
    """Mirror shared azimuthal & separable E2E cone tables for exp M2L ops."""
    rule = dev.ops.rule
    m_arr = np.arange(n_m, dtype=np.int64)
    ev_m, od_m = (m_arr & 1) == 0, (m_arr & 1) == 1
    rm_rows: list[Rows] = []
    buckets: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "az_t2e_re_t",
            "az_t2e_im_t",
            "az_e2t_cos_re",
            "az_e2t_cos_im",
            "az_e2t_sin_re",
            "az_e2t_sin_im",
        )
    }
    for ax in range(d):
        ne = int(rule.mode_counts_by_axis[ax])
        st = np.ascontiguousarray(rule.ring_starts_by_axis[ax], dtype=np.int32)
        rm_rows.append(Rows(np.arange(ne, dtype=np.int32), offsets=st))
        az_re, az_im = np.zeros((ne, 2 * n_m)), np.zeros((ne, 2 * n_m))
        c_re, c_im = np.zeros((ne, n_m)), np.zeros((ne, n_m))
        s_re, s_im = np.zeros((ne, n_m)), np.zeros((ne, n_m))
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
            phi = np.arctan2(
                np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64),
                np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64),
            )
            ang = phi[:, None] * m_arr[None, :].astype(np.float64)
            cm, sm = np.cos(ang), np.sin(ang)
            az_re[:, :n_m] = np.where(ev_m[None, :], cm, 0.0)
            az_re[:, n_m:] = np.where(ev_m[None, :], sm, 0.0)
            az_im[:, :n_m] = np.where(od_m[None, :], cm, 0.0)
            az_im[:, n_m:] = np.where(od_m[None, :], sm, 0.0)
            rom = np.asarray(rule.ring_of_mode_by_axis[ax], dtype=np.int64)
            rc = np.asarray(rule.ring_counts_by_axis[ax], dtype=np.float64)[rom]
            ws = (np.asarray(rule.rad_weights, dtype=np.float64)[rom] / rc)[:, None]
            c_re = np.where(ev_m[None, :], ws * cm, 0.0)
            c_im = np.where(od_m[None, :], ws * cm, 0.0)
            s_re = np.where(ev_m[None, :], ws * sm, 0.0)
            s_im = np.where(od_m[None, :], ws * sm, 0.0)
        for k, arr in (
            ("az_t2e_re_t", az_re),
            ("az_t2e_im_t", az_im),
            ("az_e2t_cos_re", c_re),
            ("az_e2t_cos_im", c_im),
            ("az_e2t_sin_re", s_re),
            ("az_e2t_sin_im", s_im),
        ):
            buckets[k].append(np.ascontiguousarray(arr, dtype=dt))

    tf = {
        nm: _h_tuple(queue, getattr(dev, f"{nm}_dev"))
        for nm in (
            "ring_of_mode",
            "f_dd_pow",
            "dec_pow",
            "u_re_pow",
            "u_im_pow",
            "v_re_pow",
            "v_im_pow",
            "cid_du_abs",
            "cid_du_sgn",
            "cid_dv_abs",
            "cid_dv_sgn",
            "cid_dd3",
        )
    }
    phis = [
        _precompute_e2e_phi(
            tf["dec_pow"][c // 2],
            tf["u_re_pow"][c // 2],
            tf["u_im_pow"][c // 2],
            tf["v_re_pow"][c // 2],
            tf["v_im_pow"][c // 2],
            tf["cid_du_abs"][c],
            tf["cid_du_sgn"][c],
            tf["cid_dv_abs"][c],
            tf["cid_dv_sgn"][c],
            tf["cid_dd3"][c],
            dt,
        )
        for c in range(2 * d)
    ]
    phi_re, phi_im = zip(*phis, strict=True)
    return {
        "ops": dev.ops,
        "work_dtype": dt,
        "zero_mode": _h_arr(queue, dev.zero_mode_dev),
        **tf,
        "ring_mode_rows": tuple(rm_rows),
        **{k: tuple(v) for k, v in buckets.items()},
        "cone_phi_re": tuple(phi_re),
        "cone_phi_im": tuple(phi_im),
    }


def _mirror_monomial_ops(queue: Any, mdev: Any) -> _MonomialOpsHost:
    """Mirror :class:`MonomialLevelDeviceOps` to cached host NumPy tables."""

    def _build() -> _MonomialOpsHost:
        dt = np.dtype(mdev.work_dtype)
        d, n_m = len(mdev.ring_of_mode_dev), int(mdev.ops.n_m)
        common = _mirror_exp_cone_common(queue, mdev, d, n_m, dt)
        if d < 3:
            ev_ch = [0, 2] if n_m > 2 else [0]
            od_ch = [1] if n_m > 1 else [0]
            ev_m, od_m = [0], ([1] if n_m > 1 else [0])
        else:
            ev_ch = list(range(0, n_m, 2)) + [n_m + m for m in range(2, n_m, 2)]
            od_ch = (
                list(range(1, n_m, 2)) + [n_m + m for m in range(1, n_m, 2)]
            ) or [0]
            ev_m = list(range(0, n_m, 2))
            od_m = list(range(1, n_m, 2)) or [0]
        ech = np.ascontiguousarray(ev_ch, dtype=np.int32)
        och = np.ascontiguousarray(od_ch, dtype=np.int32)
        em = np.ascontiguousarray(ev_m, dtype=np.int32)
        om = np.ascontiguousarray(od_m, dtype=np.int32)

        def _pk(src_key: str, idx: np.ndarray) -> tuple[np.ndarray, ...]:
            return tuple(
                np.ascontiguousarray(a[:, idx].T, dtype=dt) for a in common[src_key]
            )

        az_ev = _pk("az_t2e_re_t", ech)
        az_od = _pk("az_t2e_im_t", och)
        c_ev = _pk("az_e2t_cos_re", em)
        s_ev = _pk("az_e2t_sin_re", em)
        c_od = _pk("az_e2t_cos_im", om)
        s_od = _pk("az_e2t_sin_im", om)

        f = _h_dev_fields(
            queue,
            mdev,
            (
                "c2f_val",
                "c2f_col",
                "f2c_val",
                "f2c_col",
                "lam_pows",
                "s_rho",
                "ch_bits_lsb",
                "m_bits_lsb",
                "r_valid_m",
                *_SWAP_FIELDS,
            ),
        )
        lp64 = np.asarray(f["lam_pows"], dtype=np.float64)
        sr64 = np.asarray(f["s_rho"], dtype=np.float64)
        ch_b, m_b = f["ch_bits_lsb"], f["m_bits_lsb"]
        n_lam, n_rad = int(lp64.shape[1]), int(f["r_valid_m"].shape[0])
        t2e_64 = np.ones((n_lam, 2 * n_m), dtype=np.float64)
        lp_r0 = np.ones((n_lam, n_m), dtype=np.float64)
        for bit in range(5):
            t2e_64[:, ch_b[bit] != 0] *= lp64[bit, :, None]
            lp_r0[:, m_b[bit] != 0] *= lp64[bit, :, None]
        lp_64 = np.zeros((n_lam, n_rad, n_m), dtype=np.float64)
        lp_64[:, 0, :] = lp_r0
        rv64 = np.asarray(f["r_valid_m"], dtype=np.float64)
        for ri in range(1, n_rad):
            lp_64[:, ri, :] = lp_64[:, ri - 1, :] * lp64[1, :, None] * rv64[ri]
        e2t_w0_64 = np.transpose(lp_64[:, ::-1, :], (1, 0, 2))
        tr = lambda seq: tuple(np.ascontiguousarray(a.T) for a in seq)  # noqa: E731
        return _MonomialOpsHost(
            **common,
            **f,
            lam2=np.ascontiguousarray(f["lam_pows"][1], dtype=dt),
            t2e_lm=np.ascontiguousarray(t2e_64, dtype=dt),
            t2e_lm_srho=np.ascontiguousarray(t2e_64 * sr64[:, None], dtype=dt),
            e2t_w0=np.ascontiguousarray(e2t_w0_64, dtype=dt),
            e2t_w1=np.ascontiguousarray(e2t_w0_64 * sr64[None, :, None], dtype=dt),
            even_ch_idx=ech,
            odd_ch_idx=och,
            even_m_idx=em,
            odd_m_idx=om,
            az_t2e_ev=az_ev,
            az_t2e_od=az_od,
            az_t2e_ev_t=tr(az_ev),
            az_t2e_od_t=tr(az_od),
            az_e2t_c_ev=c_ev,
            az_e2t_s_ev=s_ev,
            az_e2t_c_od=c_od,
            az_e2t_s_od=s_od,
            az_e2t_c_ev_t=tr(c_ev),
            az_e2t_s_ev_t=tr(s_ev),
            az_e2t_c_od_t=tr(c_od),
            az_e2t_s_od_t=tr(s_od),
        )

    return _cached_host_mirror(mdev, _build)


def _mirror_bessel_ops(queue: Any, bdev: Any) -> _BesselOpsHost:
    """Mirror :class:`BesselLevelDeviceOps` to cached host NumPy tables."""

    def _build() -> _BesselOpsHost:
        ops, dt = bdev.ops, np.dtype(bdev.work_dtype)
        d, n_m = len(bdev.ring_of_mode_dev), int(ops.n_m)
        common = _mirror_exp_cone_common(queue, bdev, d, n_m, dt)
        f = _h_dev_fields(
            queue,
            bdev,
            (
                "w_ev0",
                "w_od0",
                "idx_ev",
                "idx_od",
                "e2t_w0",
                "e2t_cs",
                "e2t_m",
                "e2t_pz_sgn",
            ),
        )
        pre_v = _h_opt_tuple(queue, bdev.pre_val_dev_by_axis)
        pre_c = _h_opt_tuple(queue, bdev.pre_col_dev_by_axis)
        post_v = _h_opt_tuple(queue, bdev.post_val_dev_by_axis)
        post_c = _h_opt_tuple(queue, bdev.post_col_dev_by_axis)
        w_ev0_h, w_od0_h = f["w_ev0"], f["w_od0"]
        idx_ev_h, idx_od_h = f["idx_ev"], f["idx_od"]
        e2t_w0_h, e2t_cs_h, e2t_m_h, e2t_pz_h = (
            f["e2t_w0"],
            f["e2t_cs"],
            f["e2t_m"],
            f["e2t_pz_sgn"],
        )

        can_tiled = bool(
            d == 3
            and int(ops.n_gamma) == 2
            and bool(ops.use_lz_decoupling)
            and int(e2t_w0_h.shape[0]) == 1
            and int(e2t_w0_h.shape[2]) > 1
        )
        tkw: dict[str, Any] = dict.fromkeys(
            (
                "tiled_ev_id",
                "tiled_od_id",
                "tiled_ev_mode_flat",
                "tiled_od_mode_flat",
                "tiled_rad_ev_val0",
                "tiled_rad_od_val0",
                "tiled_rad_e2t_ev0",
                "tiled_rad_e2t_od0",
                "tiled_ch_re_idx",
                "tiled_ch_im_idx",
            )
        )
        tkw.update(
            tiled_az_re_t=(),
            tiled_az_im_t=(),
            tiled_az_adj_re_t=(),
            tiled_az_adj_im_t=(),
        )
        if can_tiled:
            n_ch_p, n_mb = 2 * n_m, int(e2t_w0_h.shape[2])
            mode_ch = (
                e2t_cs_h[0].astype(np.int64) * n_m + e2t_m_h[0].astype(np.int64)
            )
            ev_o = np.zeros(n_ch_p + 1, dtype=np.int32)
            od_o = np.zeros(n_ch_p + 1, dtype=np.int32)
            ev_m, od_m, ev_t2e, od_t2e, ev_e2t, od_e2t = [], [], [], [], [], []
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
                for mu in range(n_mb):
                    if int(mode_ch[mu]) != c:
                        continue
                    is_ev = float(e2t_pz_h[mu]) > 0.0
                    rs = (ev_map if is_ev else od_map).get(mu)
                    if rs is not None:
                        (ev_m if is_ev else od_m).append(mu)
                        (ev_t2e if is_ev else od_t2e).append(
                            (w_ev0_h if is_ev else w_od0_h)[rs, :, c]
                        )
                        (ev_e2t if is_ev else od_e2t).append(e2t_w0_h[0, :, mu])
                ev_o[c + 1], od_o[c + 1] = len(ev_m), len(od_m)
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
                not ev_m
                or not od_m
                or len(ev_m) + len(od_m) != n_mb
                or not ch_re
                or not ch_im
            ):
                can_tiled = False
            else:
                taz_re, taz_im, tadj_re, tadj_im = [], [], [], []
                for ax in range(d):
                    taz_re.append(
                        np.ascontiguousarray(common["az_t2e_re_t"][ax][:, ch_re], dt)
                    )
                    taz_im.append(
                        np.ascontiguousarray(common["az_t2e_im_t"][ax][:, ch_im], dt)
                    )
                    cre = common["az_e2t_cos_re"][ax]
                    sre = common["az_e2t_sin_re"][ax]
                    cim = common["az_e2t_cos_im"][ax]
                    sim = common["az_e2t_sin_im"][ax]
                    tadj_re.append(
                        np.ascontiguousarray(
                            np.column_stack(
                                [
                                    (cre if ch // n_m == 0 else sre)[:, ch % n_m]
                                    for ch in ch_re
                                ]
                            ),
                            dt,
                        )
                    )
                    tadj_im.append(
                        np.ascontiguousarray(
                            np.column_stack(
                                [
                                    (cim if ch // n_m == 0 else sim)[:, ch % n_m]
                                    for ch in ch_im
                                ]
                            ),
                            dt,
                        )
                    )
                tkw.update(
                    tiled_ev_id=Rows(
                        np.arange(len(ev_m), dtype=np.int32), offsets=ev_o
                    ),
                    tiled_od_id=Rows(
                        np.arange(len(od_m), dtype=np.int32), offsets=od_o
                    ),
                    tiled_ev_mode_flat=np.ascontiguousarray(ev_m, dtype=np.int32),
                    tiled_od_mode_flat=np.ascontiguousarray(od_m, dtype=np.int32),
                    tiled_rad_ev_val0=np.ascontiguousarray(np.stack(ev_t2e, 1), dt),
                    tiled_rad_od_val0=np.ascontiguousarray(np.stack(od_t2e, 1), dt),
                    tiled_rad_e2t_ev0=np.ascontiguousarray(np.stack(ev_e2t, 1), dt),
                    tiled_rad_e2t_od0=np.ascontiguousarray(np.stack(od_e2t, 1), dt),
                    tiled_ch_re_idx=np.ascontiguousarray(ch_re, dtype=np.int32),
                    tiled_ch_im_idx=np.ascontiguousarray(ch_im, dtype=np.int32),
                    tiled_az_re_t=tuple(taz_re),
                    tiled_az_im_t=tuple(taz_im),
                    tiled_az_adj_re_t=tuple(tadj_re),
                    tiled_az_adj_im_t=tuple(tadj_im),
                )

        return _BesselOpsHost(
            **common,
            **f,
            w_ev1=_h_arr_opt(queue, bdev.w_ev1_dev),
            w_od1=_h_arr_opt(queue, bdev.w_od1_dev),
            e2t_w1=_h_arr_opt(queue, bdev.e2t_w1_dev),
            pre_val_by_axis=pre_v,
            pre_col_by_axis=pre_c,
            post_val_by_axis=post_v,
            post_col_by_axis=post_c,
            can_use_tiled_3d=can_tiled,
            pre_val_axpy_by_axis=pre_v,
            pre_col_axpy_by_axis=pre_c,
            post_val_axpy_by_axis=post_v,
            post_col_axpy_by_axis=post_c,
            **tkw,
        )

    return _cached_host_mirror(bdev, _build)


def _mirror_svd_ops(queue: Any, sdev: Any) -> _SVDOpsHost:
    """Mirror :class:`SVDLevelDeviceOps` with precomputed 4-sign LUTs."""

    def _build() -> _SVDOpsHost:
        dt = np.dtype(sdev.work_dtype)
        pairs = []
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
            **_h_dev_fields(queue, sdev, _SWAP_FIELDS),
        )

    return _cached_host_mirror(sdev, _build)


def _mirror_merge_common(
    queue: Any, mp: Any, mh: _MonomialOpsHost | _BesselOpsHost, ax: int
) -> dict[str, Any]:
    """Mirror common CGR99 slab-merge fields and precompute slab ``phi``."""
    sbox_r = _h_rows(queue, mp.slab_sbox_rows)
    cid_r = _h_rows(queue, mp.slab_cid_rows)
    assert sbox_r is not None and cid_r is not None
    f = _h_dev_fields(
        queue,
        mp,
        (
            "src_children",
            "src_valid",
            "merge_re",
            "merge_im",
            "slab_du_abs",
            "slab_du_sgn",
            "slab_dv_abs",
            "slab_dv_sgn",
            "slab_dd3",
        ),
    )
    phi_re, phi_im = _precompute_e2e_phi(
        mh.dec_pow[ax],
        mh.u_re_pow[ax],
        mh.u_im_pow[ax],
        mh.v_re_pow[ax],
        mh.v_im_pow[ax],
        f["slab_du_abs"],
        f["slab_du_sgn"],
        f["slab_dv_abs"],
        f["slab_dv_sgn"],
        f["slab_dd3"],
        np.dtype(mh.work_dtype),
    )
    return {
        "n_src_slabs": int(mp.n_src_slabs),
        "n_tgt_slabs": int(mp.n_tgt_slabs),
        "slab_sbox_rows": sbox_r,
        "slab_cid_rows": cid_r,
        "slab_phi_re": phi_re,
        "slab_phi_im": phi_im,
        **f,
    }


def _mirror_merge_z(
    queue: Any, mz: Any, mh: _MonomialOpsHost | _BesselOpsHost | None
) -> _MergeShiftZHost | None:
    """Mirror :class:`MergeShiftZPlan` onto host NumPy arrays."""
    if mz is None:
        return None
    assert mh is not None
    extra = _h_dev_fields(
        queue,
        mz,
        (
            "tgt_slab0",
            "tgt_slab1",
            "tgt_has1",
            "tgt_use_decay0",
            "tgt_xy_id",
            "decay_one",
            "split_xy_re",
            "split_xy_im",
        ),
    )
    return _MergeShiftZHost(**_mirror_merge_common(queue, mz, mh, 0), **extra)


def _mirror_merge_y(
    queue: Any, my: Any, mh: _MonomialOpsHost | _BesselOpsHost | None
) -> _MergeShiftYHost | None:
    """Mirror :class:`MergeShiftYPlan` onto host NumPy arrays."""
    if my is None:
        return None
    assert mh is not None
    extra = _h_dev_fields(
        queue, my, ("tgt_slab", "tgt_x_id", "split_x_re", "split_x_im")
    )
    return _MergeShiftYHost(**_mirror_merge_common(queue, my, mh, 1), **extra)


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
        eo = mh if mh is not None else bh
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
                    int(c.n_pairs),
                    _h_rows(queue, c.pair_sbox_rows),
                    _h_rows(queue, c.pair_cid_rows),
                )
                for c in plan_lv.direct_cones
            ),
            all_cousins_sbox_rows=_h_rows(queue, plan_lv.all_cousins_sbox_rows),
            merge_z=(
                _mirror_merge_z(queue, plan_lv.merge_z[0], eo),
                _mirror_merge_z(queue, plan_lv.merge_z[1], eo),
            ),
            merge_y=(
                _mirror_merge_y(queue, plan_lv.merge_y[0], eo),
                _mirror_merge_y(queue, plan_lv.merge_y[1], eo),
            ),
            bessel_ops=bh,
        )

    return _cached_host_mirror(plan_lv, _build)


def _mirror_rsr_ops(rsr: Any, dt: np.dtype[Any]) -> _RSROpsHost:
    """Cast cyclic :class:`RSROperators` tables to *dt* with :class:`Rows`."""
    cache = getattr(rsr, "_native_c_host_by_dt", None)
    if isinstance(cache, dict) and dt.str in cache:
        return cache[dt.str]
    kw: dict[str, Any] = {}
    for field, pfx in (
        ("wm", "wm"),
        ("wm_t", "wm_t"),
        ("wp", "wp"),
        ("wp_t", "wp_t"),
        ("t1", "t1_m2m"),
        ("t1_l2l_ev", "t1_l2l_ev"),
        ("t1_l2l_od", "t1_l2l_od"),
        ("t2", "t2_m2m"),
        ("t2_l2l_ev", "t2_l2l_ev"),
        ("t2_l2l_od", "t2_l2l_od"),
        ("t3", "t3_m2m"),
        ("t3_l2l_ev", "t3_l2l_ev"),
        ("t3_l2l_od", "t3_l2l_od"),
    ):
        offs = np.ascontiguousarray(getattr(rsr, f"{pfx}_offs"), dtype=np.int32)
        kw[f"{field}_col"] = Rows(
            np.ascontiguousarray(getattr(rsr, f"{pfx}_cols"), dtype=np.int32),
            offsets=offs,
        )
        kw[f"{field}_val"] = Rows(
            np.ascontiguousarray(getattr(rsr, f"{pfx}_vals"), dtype=dt),
            offsets=offs,
        )
    host = _RSROpsHost(
        n_modes_mid=int(rsr.basis_mid.n_modes),
        **kw,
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
        np.cumsum(
            np.bincount(g_id[order], minlength=n_g).astype(np.int32), out=offs[1:]
        )
        return (
            Rows(np.ascontiguousarray(act_d[mask][order], np.int32), offsets=offs),
            Rows(
                np.ascontiguousarray((p_rel % int(tile_p))[order], np.int32),
                offsets=offs,
            ),
            Rows(np.ascontiguousarray(act_o[mask][order], np.int32), offsets=offs),
        )
    empty = np.zeros(0, dtype=np.int32)
    return (
        Rows(empty, offsets=offs),
        Rows(empty, offsets=offs),
        Rows(empty, offsets=offs),
    )


def _mirror_hierarchy_plan(queue: Any, hplan: Any) -> _HierarchyHost:
    """Mirror :class:`LevelHierarchyPlan` onto cached host NumPy tables."""

    def _build() -> _HierarchyHost:
        f = _h_dev_fields(
            queue,
            hplan,
            (
                "child_ids",
                "child_valid",
                "parent_local_ids",
                "active_child_parent",
                "active_child_oct",
                "active_child_dst",
                "t_m2m",
                "t_l2l_val",
                "t_l2l_row",
            ),
        )
        rsr_raw = getattr(hplan, "rsr_ops", None)
        rsr_h = (
            _mirror_rsr_ops(rsr_raw, np.dtype(f["child_valid"].dtype))
            if rsr_raw is not None
            else None
        )
        ap, ao, ad = (
            f["active_child_parent"],
            f["active_child_oct"],
            f["active_child_dst"],
        )
        n_par = int(hplan.n_parents)
        nb = (n_par // 8) * 8
        g8 = (
            _build_grp_child_scatter_rows(ap, ao, ad, 0, nb, 8)
            if rsr_h is not None and n_par >= 8
            else (None, None, None)
        )
        g1 = (
            _build_grp_child_scatter_rows(ap, ao, ad, nb, n_par, 1)
            if rsr_h is not None and (n_par % 8) > 0
            else (None, None, None)
        )
        return _HierarchyHost(
            parent_level=int(hplan.parent_level),
            child_level=int(hplan.child_level),
            n_parents=n_par,
            n_active_children=int(hplan.n_active_children),
            **f,
            par_xor=_h_arr_opt(queue, getattr(hplan, "par_xor_dev", None)),
            rsr_ops=rsr_h,
            grp_child_dst_bulk8=g8[0],
            grp_child_bi_bulk8=g8[1],
            grp_child_oct_bulk8=g8[2],
            grp_child_dst_tail1=g1[0],
            grp_child_bi_tail1=g1[1],
            grp_child_oct_tail1=g1[2],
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
