# SPDX-License-Identifier: MIT
"""Cached host mirrors for static 3D :mod:`exp_m2l` operators and plans."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_host


def _h_arr(queue: Any, arr: Any) -> np.ndarray:
    """Copy a device or host array to a C-contiguous NumPy buffer."""
    return np.ascontiguousarray(to_host(queue, arr))


@dataclass(frozen=True)
class _ExpDirectConeHost:
    """Host mirror of ``_DirectConeCSR``."""

    starts: np.ndarray
    sbox: np.ndarray
    cid: np.ndarray
    n_pairs: int


@dataclass(frozen=True)
class _ExpMergeShiftZHost:
    """Host mirror of ``_MergeShiftZPlan``."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children: np.ndarray
    src_valid: np.ndarray
    merge_re: np.ndarray
    merge_im: np.ndarray
    slab_starts: np.ndarray
    slab_sbox: np.ndarray
    slab_cid: np.ndarray
    slab_phi_re: np.ndarray
    slab_phi_im: np.ndarray
    tgt_slab0: np.ndarray
    tgt_slab1: np.ndarray
    tgt_has1: np.ndarray
    tgt_use_decay0: np.ndarray
    tgt_xy_id: np.ndarray
    decay_one: np.ndarray
    split_xy_re: np.ndarray
    split_xy_im: np.ndarray


@dataclass(frozen=True)
class _ExpMergeShiftYHost:
    """Host mirror of ``_MergeShiftYPlan``."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children: np.ndarray
    src_valid: np.ndarray
    merge_re: np.ndarray
    merge_im: np.ndarray
    slab_starts: np.ndarray
    slab_sbox: np.ndarray
    slab_cid: np.ndarray
    slab_phi_re: np.ndarray
    slab_phi_im: np.ndarray
    tgt_slab: np.ndarray
    tgt_x_id: np.ndarray
    split_x_re: np.ndarray
    split_x_im: np.ndarray


@dataclass(frozen=True)
class _ExpOpsHost:
    """Host mirror of ``_LevelM2LDeviceOps``."""

    order: int
    n_sh: int
    n_ch: int
    n_lam: int
    box_extent: float
    kappa_b: float
    rule: Any
    w_z2y: np.ndarray
    w_z2x: np.ndarray
    w_y2z: np.ndarray
    w_x2z: np.ndarray
    w_col: np.ndarray
    rad_even_val: np.ndarray
    rad_even_col: np.ndarray
    rad_odd_val: np.ndarray
    rad_odd_col: np.ndarray
    ch_re_idx: np.ndarray
    ch_im_idx: np.ndarray
    ch_is_imag: np.ndarray
    rad_e2l_val: np.ndarray
    sh_to_ch: np.ndarray
    sh_z_par: np.ndarray
    ring_of_mode: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_mode_rows: tuple[Rows, Rows, Rows]
    az_m2e_re_t: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_t: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_re: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_im: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_re_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_re_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_re_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_im_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_re_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_im_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    ev_id_rows: Rows
    od_id_rows: Rows
    ev_sh_flat: np.ndarray
    od_sh_flat: np.ndarray
    rad_m2e_ev: np.ndarray
    rad_m2e_od: np.ndarray
    rad_e2l_ev: np.ndarray
    rad_e2l_od: np.ndarray
    shift_re: tuple[np.ndarray, ...]
    shift_im: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _ExpLevelM2LHost:
    """Host mirror of ``_LevelM2LPlan``."""

    level: int
    n_src_lev: int
    n_tgt_lev: int
    ops: _ExpOpsHost
    direct_cones: tuple[_ExpDirectConeHost, ...]
    merge_z_pos: _ExpMergeShiftZHost | None
    merge_z_neg: _ExpMergeShiftZHost | None
    merge_y_pos: _ExpMergeShiftYHost | None
    merge_y_neg: _ExpMergeShiftYHost | None
    n_total_pairs: int


@dataclass(frozen=True)
class _ExpRSRHost:
    """Host mirror of :class:`~volumential.fmm.exp_m2l.ExpRSROperators`."""

    is_cyclic: bool
    dy_t_col: Rows
    dy_t_val: Rows
    dy_col: Rows
    dy_val: Rows
    z_m2m_col: Rows
    z_m2m_val: Rows
    z_m2m_row_eo: np.ndarray
    z_l2l_ev_col: Rows
    z_l2l_ev_val: Rows
    z_l2l_od_col: Rows
    z_l2l_od_val: Rows
    rz_cos: np.ndarray
    rz_sin: np.ndarray
    rz_partner: np.ndarray
    s_inv: np.ndarray
    dk_signs: np.ndarray
    oct_signs: np.ndarray
    oct_pos_lut: np.ndarray
    oct_neg_lut: np.ndarray
    oct_to_k: np.ndarray
    oct_odd_sgn: np.ndarray
    c_col: Rows
    c_val: Rows
    ct_col: Rows
    ct_val: Rows
    tz_col: Rows
    tz_val: Rows
    tz_ev_col: Rows
    tz_ev_val: Rows
    tz_od_col: Rows
    tz_od_val: Rows
    sz_par: np.ndarray
    sz_sign: np.ndarray
    half_pow: np.ndarray


@dataclass(frozen=True)
class _ExpHierarchyHost:
    """Host mirror of ``_LevelHierarchyPlan``."""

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
    use_rsr_m2m: bool = False
    rsr_ops: _ExpRSRHost | None = None
    par_child_dst: Rows | None = None
    par_child_oct: Rows | None = None
    cyclic_slot_cache: (
        dict[int, tuple[Rows, Rows, Rows, Rows, Rows, Rows]] | None
    ) = None


def _mirror_exp_ops(queue: Any, ops: Any) -> _ExpOpsHost:
    cached = getattr(ops, "_native_c_host", None)
    if cached is not None:
        return cached
    rom = tuple(_h_arr(queue, a) for a in ops.ring_of_mode_dev)
    rm_rows = tuple(
        Rows(
            _h_arr(queue, ops.ring_mode_idx_dev[ax]),
            offsets=_h_arr(queue, ops.ring_starts_dev[ax]),
        )
        for ax in range(3)
    )
    ch_re_idx = _h_arr(queue, ops.ch_re_idx_dev)
    ch_im_idx = _h_arr(queue, ops.ch_im_idx_dev)
    ch_is_imag = _h_arr(queue, ops.ch_is_imag_dev)
    n_sh, n_ch, n_lam = int(ops.n_sh), int(ops.n_ch), int(ops.n_lam)
    az_lists: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "m2e_re_t",
            "m2e_im_t",
            "e2l_re",
            "e2l_im",
            "m2e_re_p",
            "m2e_im_p",
            "m2e_re_pt",
            "m2e_im_pt",
            "e2l_re_p",
            "e2l_im_p",
            "e2l_re_pt",
            "e2l_im_pt",
        )
    }
    is_im_mask = ch_is_imag != 0
    for ax in range(3):
        a_re = _h_arr(queue, ops.az_m2e_re_dev[ax])
        a_im = _h_arr(queue, ops.az_m2e_im_dev[ax])
        a_e2l = _h_arr(queue, ops.az_e2l_dev[ax])
        n_exp_ax = int(a_e2l.shape[0])
        dt_a = a_e2l.dtype
        re_full = np.zeros((n_exp_ax, n_ch), dtype=dt_a)
        im_full = np.zeros((n_exp_ax, n_ch), dtype=dt_a)
        re_full[:, ch_re_idx] = a_re.T
        im_full[:, ch_im_idx] = a_im.T
        az_lists["m2e_re_t"].append(np.ascontiguousarray(re_full))
        az_lists["m2e_im_t"].append(np.ascontiguousarray(im_full))
        az_lists["e2l_re"].append(
            np.ascontiguousarray(
                np.where(is_im_mask[None, :], 0.0, a_e2l), dtype=dt_a
            )
        )
        az_lists["e2l_im"].append(
            np.ascontiguousarray(
                np.where(is_im_mask[None, :], a_e2l, 0.0), dtype=dt_a
            )
        )
        az_lists["m2e_re_p"].append(np.ascontiguousarray(a_re, dtype=dt_a))
        az_lists["m2e_im_p"].append(np.ascontiguousarray(a_im, dtype=dt_a))
        az_lists["m2e_re_pt"].append(np.ascontiguousarray(a_re.T, dtype=dt_a))
        az_lists["m2e_im_pt"].append(np.ascontiguousarray(a_im.T, dtype=dt_a))
        e2l_re_pt = np.ascontiguousarray(a_e2l[:, ch_re_idx], dtype=dt_a)
        e2l_im_pt = np.ascontiguousarray(a_e2l[:, ch_im_idx], dtype=dt_a)
        az_lists["e2l_re_pt"].append(e2l_re_pt)
        az_lists["e2l_im_pt"].append(e2l_im_pt)
        az_lists["e2l_re_p"].append(np.ascontiguousarray(e2l_re_pt.T, dtype=dt_a))
        az_lists["e2l_im_p"].append(np.ascontiguousarray(e2l_im_pt.T, dtype=dt_a))

    rad_even_val = _h_arr(queue, ops.rad_even_val_dev)
    rad_even_col = _h_arr(queue, ops.rad_even_col_dev)
    rad_odd_val = _h_arr(queue, ops.rad_odd_val_dev)
    rad_odd_col = _h_arr(queue, ops.rad_odd_col_dev)
    rad_e2l_val = _h_arr(queue, ops.rad_e2l_val_dev)
    sh_to_ch = _h_arr(queue, ops.sh_to_ch_dev)
    sh_z_par = _h_arr(queue, ops.sh_z_par_dev)
    dt_rad = rad_e2l_val.dtype

    ev_offsets = np.zeros(n_ch + 1, dtype=np.int32)
    od_offsets = np.zeros(n_ch + 1, dtype=np.int32)
    ev_sh_list: list[int] = []
    od_sh_list: list[int] = []
    m2e_ev_cols: list[np.ndarray] = []
    m2e_od_cols: list[np.ndarray] = []
    e2l_ev_cols: list[np.ndarray] = []
    e2l_od_cols: list[np.ndarray] = []
    for ch in range(n_ch):
        ev_sh_ids = [
            sh
            for sh in range(n_sh)
            if int(sh_to_ch[sh]) == ch and float(sh_z_par[sh]) > 0.0
        ]
        od_sh_ids = [
            sh
            for sh in range(n_sh)
            if int(sh_to_ch[sh]) == ch and float(sh_z_par[sh]) < 0.0
        ]
        for r_i, sh in enumerate(ev_sh_ids):
            if int(rad_even_col[r_i, ch]) != sh:
                raise AssertionError(
                    f"rad_even_col mismatch at ch={ch}, r={r_i}: "
                    f"expected {sh}, got {int(rad_even_col[r_i, ch])}"
                )
            ev_sh_list.append(sh)
            m2e_ev_cols.append(rad_even_val[:, r_i, ch])
            e2l_ev_cols.append(rad_e2l_val[:, sh])
        for r_i, sh in enumerate(od_sh_ids):
            if int(rad_odd_col[r_i, ch]) != sh:
                raise AssertionError(
                    f"rad_odd_col mismatch at ch={ch}, r={r_i}: "
                    f"expected {sh}, got {int(rad_odd_col[r_i, ch])}"
                )
            od_sh_list.append(sh)
            m2e_od_cols.append(rad_odd_val[:, r_i, ch])
            e2l_od_cols.append(rad_e2l_val[:, sh])
        ev_offsets[ch + 1] = len(ev_sh_list)
        od_offsets[ch + 1] = len(od_sh_list)

    n_sh_ev, n_sh_od = len(ev_sh_list), len(od_sh_list)
    ev_id_rows = Rows(np.arange(n_sh_ev, dtype=np.int32), offsets=ev_offsets)
    od_id_rows = Rows(np.arange(n_sh_od, dtype=np.int32), offsets=od_offsets)
    ev_sh_flat = np.ascontiguousarray(ev_sh_list, dtype=np.int32)
    od_sh_flat = np.ascontiguousarray(od_sh_list, dtype=np.int32)

    def _stack_or_empty(cols: list[np.ndarray]) -> np.ndarray:
        return (
            np.ascontiguousarray(np.stack(cols, axis=1), dtype=dt_rad)
            if cols
            else np.zeros((n_lam, 0), dtype=dt_rad)
        )

    def _t3(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs = az_lists[key]
        return (xs[0], xs[1], xs[2])

    host = _ExpOpsHost(
        order=int(ops.order),
        n_sh=n_sh,
        n_ch=n_ch,
        n_lam=n_lam,
        box_extent=float(ops.box_extent),
        kappa_b=float(ops.kappa_b),
        rule=ops.rule,
        w_z2y=_h_arr(queue, ops.w_z2y_dev),
        w_z2x=_h_arr(queue, ops.w_z2x_dev),
        w_y2z=_h_arr(queue, ops.w_y2z_dev),
        w_x2z=_h_arr(queue, ops.w_x2z_dev),
        w_col=_h_arr(queue, ops.w_col_dev),
        rad_even_val=rad_even_val,
        rad_even_col=rad_even_col,
        rad_odd_val=rad_odd_val,
        rad_odd_col=rad_odd_col,
        ch_re_idx=ch_re_idx,
        ch_im_idx=ch_im_idx,
        ch_is_imag=ch_is_imag,
        rad_e2l_val=rad_e2l_val,
        sh_to_ch=sh_to_ch,
        sh_z_par=sh_z_par,
        ring_of_mode=(rom[0], rom[1], rom[2]),
        ring_mode_rows=(rm_rows[0], rm_rows[1], rm_rows[2]),
        az_m2e_re_t=_t3("m2e_re_t"),
        az_m2e_im_t=_t3("m2e_im_t"),
        az_e2l_re=_t3("e2l_re"),
        az_e2l_im=_t3("e2l_im"),
        az_m2e_re_p=_t3("m2e_re_p"),
        az_m2e_im_p=_t3("m2e_im_p"),
        az_m2e_re_pt=_t3("m2e_re_pt"),
        az_m2e_im_pt=_t3("m2e_im_pt"),
        az_e2l_re_p=_t3("e2l_re_p"),
        az_e2l_im_p=_t3("e2l_im_p"),
        az_e2l_re_pt=_t3("e2l_re_pt"),
        az_e2l_im_pt=_t3("e2l_im_pt"),
        ev_id_rows=ev_id_rows,
        od_id_rows=od_id_rows,
        ev_sh_flat=ev_sh_flat,
        od_sh_flat=od_sh_flat,
        rad_m2e_ev=_stack_or_empty(m2e_ev_cols),
        rad_m2e_od=_stack_or_empty(m2e_od_cols),
        rad_e2l_ev=_stack_or_empty(e2l_ev_cols),
        rad_e2l_od=_stack_or_empty(e2l_od_cols),
        shift_re=tuple(_h_arr(queue, a) for a in ops.shift_re_dev),
        shift_im=tuple(_h_arr(queue, a) for a in ops.shift_im_dev),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(ops, "_native_c_host", host)
    return host


def _mirror_exp_merge_z(queue: Any, mz: Any) -> _ExpMergeShiftZHost | None:
    if mz is None:
        return None
    return _ExpMergeShiftZHost(
        n_src_slabs=int(mz.n_src_slabs),
        n_tgt_slabs=int(mz.n_tgt_slabs),
        src_children=_h_arr(queue, mz.src_children_dev),
        src_valid=_h_arr(queue, mz.src_valid_dev),
        merge_re=_h_arr(queue, mz.merge_re_dev),
        merge_im=_h_arr(queue, mz.merge_im_dev),
        slab_starts=_h_arr(queue, mz.slab_starts_dev),
        slab_sbox=_h_arr(queue, mz.slab_sbox_dev),
        slab_cid=_h_arr(queue, mz.slab_cid_dev),
        slab_phi_re=_h_arr(queue, mz.slab_phi_re_dev),
        slab_phi_im=_h_arr(queue, mz.slab_phi_im_dev),
        tgt_slab0=_h_arr(queue, mz.tgt_slab0_dev),
        tgt_slab1=_h_arr(queue, mz.tgt_slab1_dev),
        tgt_has1=_h_arr(queue, mz.tgt_has1_dev),
        tgt_use_decay0=_h_arr(queue, mz.tgt_use_decay0_dev),
        tgt_xy_id=_h_arr(queue, mz.tgt_xy_id_dev),
        decay_one=_h_arr(queue, mz.decay_one_dev),
        split_xy_re=_h_arr(queue, mz.split_xy_re_dev),
        split_xy_im=_h_arr(queue, mz.split_xy_im_dev),
    )


def _mirror_exp_merge_y(queue: Any, my: Any) -> _ExpMergeShiftYHost | None:
    if my is None:
        return None
    return _ExpMergeShiftYHost(
        n_src_slabs=int(my.n_src_slabs),
        n_tgt_slabs=int(my.n_tgt_slabs),
        src_children=_h_arr(queue, my.src_children_dev),
        src_valid=_h_arr(queue, my.src_valid_dev),
        merge_re=_h_arr(queue, my.merge_re_dev),
        merge_im=_h_arr(queue, my.merge_im_dev),
        slab_starts=_h_arr(queue, my.slab_starts_dev),
        slab_sbox=_h_arr(queue, my.slab_sbox_dev),
        slab_cid=_h_arr(queue, my.slab_cid_dev),
        slab_phi_re=_h_arr(queue, my.slab_phi_re_dev),
        slab_phi_im=_h_arr(queue, my.slab_phi_im_dev),
        tgt_slab=_h_arr(queue, my.tgt_slab_dev),
        tgt_x_id=_h_arr(queue, my.tgt_x_id_dev),
        split_x_re=_h_arr(queue, my.split_x_re_dev),
        split_x_im=_h_arr(queue, my.split_x_im_dev),
    )


def _mirror_exp_level_m2l_plan(queue: Any, plan_lv: Any) -> _ExpLevelM2LHost:
    cached = getattr(plan_lv, "_native_c_host", None)
    if cached is not None:
        return cached
    host = _ExpLevelM2LHost(
        level=int(plan_lv.level),
        n_src_lev=int(plan_lv.n_src_lev),
        n_tgt_lev=int(plan_lv.n_tgt_lev),
        ops=_mirror_exp_ops(queue, plan_lv.ops),
        direct_cones=tuple(
            _ExpDirectConeHost(
                starts=_h_arr(queue, c.starts_dev),
                sbox=_h_arr(queue, c.sbox_dev),
                cid=_h_arr(queue, c.cid_dev),
                n_pairs=int(c.n_pairs),
            )
            for c in plan_lv.direct_cones
        ),
        merge_z_pos=_mirror_exp_merge_z(queue, plan_lv.merge_z_pos),
        merge_z_neg=_mirror_exp_merge_z(queue, plan_lv.merge_z_neg),
        merge_y_pos=_mirror_exp_merge_y(queue, plan_lv.merge_y_pos),
        merge_y_neg=_mirror_exp_merge_y(queue, plan_lv.merge_y_neg),
        n_total_pairs=int(plan_lv.n_total_pairs),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(plan_lv, "_native_c_host", host)
    return host


def _csr_pair(
    cols: Any, vals: Any, offs: Any, dt: np.dtype[Any]
) -> tuple[Rows, Rows]:
    o = np.ascontiguousarray(offs, dtype=np.int32)
    return (
        Rows(np.ascontiguousarray(cols, dtype=np.int32), offsets=o),
        Rows(np.ascontiguousarray(vals, dtype=dt), offsets=o),
    )


def _mirror_exp_rsr_ops(rsr_ops: Any, dt: np.dtype[Any]) -> _ExpRSRHost:
    """Cast :class:`ExpRSROperators` tables into contiguous host ``Rows``/arrays."""
    n_sh = int(rsr_ops.n_sh)
    is_cyclic = bool(getattr(rsr_ops, "is_cyclic", False))
    dk = np.ascontiguousarray(rsr_ops.dk_signs, dtype=dt)
    s_inv = np.ascontiguousarray(rsr_ops.s_inv, dtype=dt)
    oct_signs = np.zeros((8, n_sh), dtype=dt)
    if not is_cyclic:
        for k in range(4):
            oct_signs[k] = dk[k]
            oct_signs[k ^ 7] = dk[k] * s_inv
    dy_t_col, dy_t_val = _csr_pair(
        rsr_ops.dy_t_cols, rsr_ops.dy_t_vals, rsr_ops.dy_t_offs, dt
    )
    dy_col, dy_val = _csr_pair(rsr_ops.dy_cols, rsr_ops.dy_vals, rsr_ops.dy_offs, dt)
    z_m2m_col, z_m2m_val = _csr_pair(
        rsr_ops.z_m2m_cols, rsr_ops.z_m2m_vals, rsr_ops.z_m2m_offs, dt
    )
    z_l2l_ev_col, z_l2l_ev_val = _csr_pair(
        rsr_ops.z_l2l_ev_cols, rsr_ops.z_l2l_ev_vals, rsr_ops.z_l2l_ev_offs, dt
    )
    z_l2l_od_col, z_l2l_od_val = _csr_pair(
        rsr_ops.z_l2l_od_cols, rsr_ops.z_l2l_od_vals, rsr_ops.z_l2l_od_offs, dt
    )
    c_col, c_val = _csr_pair(rsr_ops.c_cols, rsr_ops.c_vals, rsr_ops.c_offs, dt)
    ct_col, ct_val = _csr_pair(rsr_ops.ct_cols, rsr_ops.ct_vals, rsr_ops.ct_offs, dt)
    tz_col, tz_val = _csr_pair(rsr_ops.tz_cols, rsr_ops.tz_vals, rsr_ops.tz_offs, dt)
    tz_ev_col, tz_ev_val = _csr_pair(
        rsr_ops.tz_l2l_ev_cols, rsr_ops.tz_l2l_ev_vals, rsr_ops.tz_l2l_ev_offs, dt
    )
    tz_od_col, tz_od_val = _csr_pair(
        rsr_ops.tz_l2l_od_cols, rsr_ops.tz_l2l_od_vals, rsr_ops.tz_l2l_od_offs, dt
    )
    return _ExpRSRHost(
        is_cyclic=is_cyclic,
        dy_t_col=dy_t_col,
        dy_t_val=dy_t_val,
        dy_col=dy_col,
        dy_val=dy_val,
        z_m2m_col=z_m2m_col,
        z_m2m_val=z_m2m_val,
        z_m2m_row_eo=np.ascontiguousarray(rsr_ops.z_m2m_row_eo, dtype=np.int32),
        z_l2l_ev_col=z_l2l_ev_col,
        z_l2l_ev_val=z_l2l_ev_val,
        z_l2l_od_col=z_l2l_od_col,
        z_l2l_od_val=z_l2l_od_val,
        rz_cos=np.ascontiguousarray(rsr_ops.rz_cos, dtype=dt),
        rz_sin=np.ascontiguousarray(rsr_ops.rz_sin, dtype=dt),
        rz_partner=np.ascontiguousarray(rsr_ops.rz_partner, dtype=np.int32),
        s_inv=s_inv,
        dk_signs=dk,
        oct_signs=np.ascontiguousarray(oct_signs, dtype=dt),
        oct_pos_lut=np.array([0, 1, 2, 3], dtype=np.int32),
        oct_neg_lut=np.array([7, 6, 5, 4], dtype=np.int32),
        oct_to_k=np.array([0, 1, 2, 3, 3, 2, 1, 0], dtype=np.int32),
        oct_odd_sgn=np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=dt),
        c_col=c_col,
        c_val=c_val,
        ct_col=ct_col,
        ct_val=ct_val,
        tz_col=tz_col,
        tz_val=tz_val,
        tz_ev_col=tz_ev_col,
        tz_ev_val=tz_ev_val,
        tz_od_col=tz_od_col,
        tz_od_val=tz_od_val,
        sz_par=np.ascontiguousarray(rsr_ops.sz_par, dtype=np.int32),
        sz_sign=np.ascontiguousarray(rsr_ops.sz_sign, dtype=dt),
        half_pow=np.ascontiguousarray(rsr_ops.half_pow, dtype=dt),
    )


def _build_cyclic_group_slots(
    active_child_parent: np.ndarray,
    active_child_oct: np.ndarray,
    active_child_dst: np.ndarray,
    n_parents: int,
    tile_p: int,
) -> tuple[Rows, Rows, Rows, Rows, Rows, Rows]:
    """Build per-group CSR ``(dst, oct, tp)`` for main and remainder groups."""
    n_g = n_parents // tile_p
    n_main = n_g * tile_p
    n_rem = n_parents - n_main

    def _pack_slots(
        mask: np.ndarray, p_base: int, n_groups: int, tp_width: int
    ) -> tuple[Rows, Rows, Rows]:
        if n_groups == 0 or not np.any(mask):
            empty_v = np.zeros(0, dtype=np.int32)
            empty_o = np.zeros(n_groups + 1, dtype=np.int32)
            return (
                Rows(empty_v, offsets=empty_o),
                Rows(empty_v, offsets=empty_o),
                Rows(empty_v, offsets=empty_o),
            )
        p_loc = active_child_parent[mask] - p_base
        oc = active_child_oct[mask]
        dst = active_child_dst[mask]
        grp = p_loc // tp_width
        tp = p_loc - grp * tp_width
        ord_idx = np.argsort(grp, kind="stable")
        grp_s = grp[ord_idx]
        cnts = np.bincount(grp_s, minlength=n_groups)
        offs = np.zeros(n_groups + 1, dtype=np.int32)
        np.cumsum(cnts, out=offs[1:])
        return (
            Rows(np.ascontiguousarray(dst[ord_idx], dtype=np.int32), offsets=offs),
            Rows(np.ascontiguousarray(oc[ord_idx], dtype=np.int32), offsets=offs),
            Rows(np.ascontiguousarray(tp[ord_idx], dtype=np.int32), offsets=offs),
        )

    m_dst, m_oct, m_tp = _pack_slots(active_child_parent < n_main, 0, n_g, tile_p)
    r_dst, r_oct, r_tp = _pack_slots(active_child_parent >= n_main, n_main, n_rem, 1)
    return m_dst, m_oct, m_tp, r_dst, r_oct, r_tp


def _mirror_exp_hierarchy_plan(queue: Any, hplan: Any) -> _ExpHierarchyHost:
    cached = getattr(hplan, "_native_c_host", None)
    if cached is not None:
        return cached
    child_valid = _h_arr(queue, hplan.child_valid_dev)
    child_ids = _h_arr(queue, hplan.child_ids_dev)
    n_parents = int(hplan.n_parents)
    use_rsr = bool(getattr(hplan, "use_rsr_m2m", False))
    rsr_raw = getattr(hplan, "rsr_ops", None)
    rsr_host = (
        _mirror_exp_rsr_ops(rsr_raw, np.dtype(child_valid.dtype))
        if (use_rsr and rsr_raw is not None)
        else None
    )
    active_child_parent = _h_arr(queue, hplan.active_child_parent_dev)
    active_child_oct = _h_arr(queue, hplan.active_child_oct_dev)
    active_child_dst = _h_arr(queue, hplan.active_child_dst_dev)
    par_child_dst: Rows | None = None
    par_child_oct: Rows | None = None
    if use_rsr and n_parents > 0:
        order_p = np.argsort(active_child_parent, kind="stable")
        p_sorted = active_child_parent[order_p]
        cnts = np.bincount(p_sorted, minlength=n_parents)
        offs = np.zeros(n_parents + 1, dtype=np.int32)
        np.cumsum(cnts, out=offs[1:])
        par_child_dst = Rows(
            np.ascontiguousarray(active_child_dst[order_p], dtype=np.int32),
            offsets=offs,
        )
        par_child_oct = Rows(
            np.ascontiguousarray(active_child_oct[order_p], dtype=np.int32),
            offsets=offs,
        )
    host = _ExpHierarchyHost(
        n_parents=n_parents,
        n_active_children=int(hplan.n_active_children),
        child_ids=child_ids,
        child_valid=child_valid,
        parent_local_ids=_h_arr(queue, hplan.parent_local_ids_dev),
        active_child_parent=active_child_parent,
        active_child_oct=active_child_oct,
        active_child_dst=active_child_dst,
        t_m2m=_h_arr(queue, hplan.t_m2m_dev),
        t_l2l_val=_h_arr(queue, hplan.t_l2l_val_dev),
        t_l2l_row=_h_arr(queue, hplan.t_l2l_row_dev),
        use_rsr_m2m=use_rsr,
        rsr_ops=rsr_host,
        par_child_dst=par_child_dst,
        par_child_oct=par_child_oct,
        cyclic_slot_cache=(
            {} if (use_rsr and rsr_host is not None and rsr_host.is_cyclic) else None
        ),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(hplan, "_native_c_host", host)
    return host
