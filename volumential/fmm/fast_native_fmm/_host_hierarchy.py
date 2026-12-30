# SPDX-License-Identifier: MIT
"""Pure-host 6-cone exponential M2L hierarchy planner and execution engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.native_c_backend import SolverCalls
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    PrecisionPolicy,
    device_has_native_fp16,
    device_supports_fp16,
    resolve_precision,
)
from volumential.fmm._exp_m2l_native_c import (
    run_exp_l2l_native_c,
    run_exp_level_m2l_native_c,
    run_exp_m2m_native_c,
    run_exp_rsr_l2l_native_c,
    run_exp_rsr_m2m_native_c,
)
from volumential.fmm.fast_native_fmm._types import FastKernelKind


if TYPE_CHECKING:
    from volumential.fmm.exp_m2l import ExpM2LQuadratureRule


# ---------------------------------------------------------------------------
# 2. Pure-Host Native-C ExpM2L Far-Field Engine Adapter (Zero PyOpenCL)
# ---------------------------------------------------------------------------


@dataclass
class _HostDirectCone:
    """Pure-host mirror container compatible with ``_mirror_exp_level_m2l_plan``."""

    starts_dev: np.ndarray
    sbox_dev: np.ndarray
    cid_dev: np.ndarray
    n_pairs: int


@dataclass
class _HostMergeShiftZ:
    """Pure-host CGR99 ``±z`` merge-and-shift plan container."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children_dev: np.ndarray
    src_valid_dev: np.ndarray
    merge_re_dev: np.ndarray
    merge_im_dev: np.ndarray
    slab_starts_dev: np.ndarray
    slab_sbox_dev: np.ndarray
    slab_cid_dev: np.ndarray
    slab_phi_re_dev: np.ndarray
    slab_phi_im_dev: np.ndarray
    tgt_slab0_dev: np.ndarray
    tgt_slab1_dev: np.ndarray
    tgt_has1_dev: np.ndarray
    tgt_use_decay0_dev: np.ndarray
    tgt_xy_id_dev: np.ndarray
    decay_one_dev: np.ndarray
    split_xy_re_dev: np.ndarray
    split_xy_im_dev: np.ndarray


@dataclass
class _HostMergeShiftY:
    """Pure-host CGR99 ``±y`` merge-and-shift plan container."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children_dev: np.ndarray
    src_valid_dev: np.ndarray
    merge_re_dev: np.ndarray
    merge_im_dev: np.ndarray
    slab_starts_dev: np.ndarray
    slab_sbox_dev: np.ndarray
    slab_cid_dev: np.ndarray
    slab_phi_re_dev: np.ndarray
    slab_phi_im_dev: np.ndarray
    tgt_slab_dev: np.ndarray
    tgt_x_id_dev: np.ndarray
    split_x_re_dev: np.ndarray
    split_x_im_dev: np.ndarray


@dataclass
class _HostLevelM2LOps:
    """Pure-host level M2E/E2E/E2L operators compatible with ``_mirror_exp_ops``."""

    order: int
    n_sh: int
    n_ch: int
    n_lam: int
    box_extent: float
    kappa_b: float
    rule: ExpM2LQuadratureRule
    w_z2y_dev: np.ndarray
    w_z2x_dev: np.ndarray
    w_y2z_dev: np.ndarray
    w_x2z_dev: np.ndarray
    w_col_dev: np.ndarray
    rad_even_val_dev: np.ndarray
    rad_even_col_dev: np.ndarray
    rad_odd_val_dev: np.ndarray
    rad_odd_col_dev: np.ndarray
    ch_re_idx_dev: np.ndarray
    ch_im_idx_dev: np.ndarray
    ch_is_imag_dev: np.ndarray
    rad_e2l_val_dev: np.ndarray
    sh_to_ch_dev: np.ndarray
    sh_z_par_dev: np.ndarray
    ring_of_mode_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_starts_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_mode_idx_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_re_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_re_dev: tuple[np.ndarray, ...]
    shift_im_dev: tuple[np.ndarray, ...]


@dataclass
class _HostLevelM2LPlan:
    """Pure-host level M2L plan compatible with ``run_exp_level_m2l_native_c``."""

    level: int
    n_src_lev: int
    n_tgt_lev: int
    ops: _HostLevelM2LOps
    direct_cones: tuple[_HostDirectCone, ...]
    merge_z_pos: _HostMergeShiftZ | None
    merge_z_neg: _HostMergeShiftZ | None
    merge_y_pos: _HostMergeShiftY | None
    merge_y_neg: _HostMergeShiftY | None
    n_total_pairs: int


@dataclass
class _HostHierarchyPlan:
    """Pure-host M2M/L2L plan compatible with ``run_exp_*_native_c``."""

    parent_level: int
    child_level: int
    n_parents: int
    n_active_children: int
    child_ids_dev: np.ndarray
    child_valid_dev: np.ndarray
    parent_local_ids_dev: np.ndarray
    active_child_parent_dev: np.ndarray
    active_child_oct_dev: np.ndarray
    active_child_dst_dev: np.ndarray
    t_m2m_dev: np.ndarray
    t_l2l_val_dev: np.ndarray
    t_l2l_row_dev: np.ndarray
    use_rsr_m2m: bool
    rsr_ops: Any


@lru_cache(maxsize=64)
def _build_host_level_m2l_ops_cached(
    order: int,
    gamma_key: float,
    tol: float,
    work_dtype_str: str,
) -> _HostLevelM2LOps:
    """Build and cache pure-host M2E/E2E/E2L operators for ``(order, kb, tol)``."""
    from volumential.fmm.exp_m2l import (
        _pack_wigner_block_diag,
        build_exp_m2l_quadrature,
        build_m2e_e2l_operators,
        build_wigner_axis_rotations,
    )

    dt = np.dtype(work_dtype_str)
    rule = build_exp_m2l_quadrature(float(tol), kappa_b=float(gamma_key))
    ops_h = build_m2e_e2l_operators(int(order), rule)
    w_z2y, w_z2x, w_y2z, w_x2z = build_wigner_axis_rotations(int(order))
    w_z2y_v, w_col_h = _pack_wigner_block_diag(int(order), w_z2y)
    w_z2x_v, _ = _pack_wigner_block_diag(int(order), w_z2x)
    w_y2z_v, _ = _pack_wigner_block_diag(int(order), w_y2z)
    w_x2z_v, _ = _pack_wigner_block_diag(int(order), w_x2z)

    def _c(a: np.ndarray, cast_dt: Any = dt) -> np.ndarray:
        return np.ascontiguousarray(a, dtype=cast_dt)

    return _HostLevelM2LOps(
        order=ops_h.order,
        n_sh=ops_h.n_sh,
        n_ch=ops_h.n_ch,
        n_lam=ops_h.n_lam,
        box_extent=1.0,
        kappa_b=float(gamma_key),
        rule=rule,
        w_z2y_dev=_c(w_z2y_v),
        w_z2x_dev=_c(w_z2x_v),
        w_y2z_dev=_c(w_y2z_v),
        w_x2z_dev=_c(w_x2z_v),
        w_col_dev=_c(w_col_h, np.int32),
        rad_even_val_dev=_c(np.transpose(ops_h.rad_even_val, (1, 2, 0))),
        rad_even_col_dev=_c(ops_h.rad_even_col.T, np.int32),
        rad_odd_val_dev=_c(np.transpose(ops_h.rad_odd_val, (1, 2, 0))),
        rad_odd_col_dev=_c(ops_h.rad_odd_col.T, np.int32),
        ch_re_idx_dev=_c(ops_h.ch_re_idx, np.int32),
        ch_im_idx_dev=_c(ops_h.ch_im_idx, np.int32),
        ch_is_imag_dev=_c(ops_h.ch_is_imag, np.int32),
        rad_e2l_val_dev=_c(ops_h.rad_e2l_val.T),
        sh_to_ch_dev=_c(ops_h.sh_to_ch, np.int32),
        sh_z_par_dev=_c(ops_h.sh_z_par),
        ring_of_mode_dev=(
            _c(rule.ring_of_mode_by_axis[0], np.int32),
            _c(rule.ring_of_mode_by_axis[1], np.int32),
            _c(rule.ring_of_mode_by_axis[2], np.int32),
        ),
        ring_starts_dev=(
            _c(rule.ring_starts_by_axis[0], np.int32),
            _c(rule.ring_starts_by_axis[1], np.int32),
            _c(rule.ring_starts_by_axis[2], np.int32),
        ),
        ring_mode_idx_dev=(
            _c(np.arange(rule.mode_counts_by_axis[0], dtype=np.int32), np.int32),
            _c(np.arange(rule.mode_counts_by_axis[1], dtype=np.int32), np.int32),
            _c(np.arange(rule.mode_counts_by_axis[2], dtype=np.int32), np.int32),
        ),
        az_m2e_re_dev=(
            _c(ops_h.az_m2e_re_by_axis[0].T),
            _c(ops_h.az_m2e_re_by_axis[1].T),
            _c(ops_h.az_m2e_re_by_axis[2].T),
        ),
        az_m2e_im_dev=(
            _c(ops_h.az_m2e_im_by_axis[0].T),
            _c(ops_h.az_m2e_im_by_axis[1].T),
            _c(ops_h.az_m2e_im_by_axis[2].T),
        ),
        az_e2l_dev=(
            _c(ops_h.az_e2l_by_axis[0]),
            _c(ops_h.az_e2l_by_axis[1]),
            _c(ops_h.az_e2l_by_axis[2]),
        ),
        shift_re_dev=tuple(_c(rule.shift_re_by_cone[c]) for c in range(6)),
        shift_im_dev=tuple(_c(rule.shift_im_by_cone[c]) for c in range(6)),
    )


def _get_host_level_m2l_ops(
    order: int,
    box_extent: float,
    kappa: float,
    tol: float,
    work_dtype: np.dtype[Any],
) -> _HostLevelM2LOps:
    """Return pure-host M2L operators instantiated for *box_extent*."""
    gamma = float(kappa) * float(box_extent)
    gamma_key = 0.0 if gamma == 0.0 else float(f"{gamma:.12g}")
    base = _build_host_level_m2l_ops_cached(
        int(order), gamma_key, float(tol), np.dtype(work_dtype).str
    )
    return _HostLevelM2LOps(
        order=base.order,
        n_sh=base.n_sh,
        n_ch=base.n_ch,
        n_lam=base.n_lam,
        box_extent=float(box_extent),
        kappa_b=gamma,
        rule=base.rule,
        w_z2y_dev=base.w_z2y_dev,
        w_z2x_dev=base.w_z2x_dev,
        w_y2z_dev=base.w_y2z_dev,
        w_x2z_dev=base.w_x2z_dev,
        w_col_dev=base.w_col_dev,
        rad_even_val_dev=base.rad_even_val_dev,
        rad_even_col_dev=base.rad_even_col_dev,
        rad_odd_val_dev=base.rad_odd_val_dev,
        rad_odd_col_dev=base.rad_odd_col_dev,
        ch_re_idx_dev=base.ch_re_idx_dev,
        ch_im_idx_dev=base.ch_im_idx_dev,
        ch_is_imag_dev=base.ch_is_imag_dev,
        rad_e2l_val_dev=base.rad_e2l_val_dev,
        sh_to_ch_dev=base.sh_to_ch_dev,
        sh_z_par_dev=base.sh_z_par_dev,
        ring_of_mode_dev=base.ring_of_mode_dev,
        ring_starts_dev=base.ring_starts_dev,
        ring_mode_idx_dev=base.ring_mode_idx_dev,
        az_m2e_re_dev=base.az_m2e_re_dev,
        az_m2e_im_dev=base.az_m2e_im_dev,
        az_e2l_dev=base.az_e2l_dev,
        shift_re_dev=base.shift_re_dev,
        shift_im_dev=base.shift_im_dev,
    )


def _build_host_merge_shift_z(
    sign_z: int,
    coords: np.ndarray,
    nb: int,
    rule: ExpM2LQuadratureRule,
    work_dtype: np.dtype[Any],
) -> _HostMergeShiftZ | None:
    """Build pure-host CGR99 ``±z`` merge-and-shift plan vectorized over *coords*."""
    n_b = int(coords.shape[0])
    if n_b == 0:
        return None
    dt = np.dtype(work_dtype)
    nb_p = nb >> 1
    if nb_p < 2:
        return None

    ku = rule.k_u_by_axis[0]
    kv = rule.k_v_by_axis[0]
    s_m = rule.s_mode_by_axis[0]

    px = coords[:, 0] >> 1
    py = coords[:, 1] >> 1
    pz = coords[:, 2] >> 1
    qx = coords[:, 0] & 1
    qy = coords[:, 1] & 1
    qz = coords[:, 2] & 1

    # Vectorized source-slab mapping keyed by ((px * nb_p + py) * nb_p + pz) * 2 + qz
    slab_keys = (((px * nb_p + py) * nb_p + pz) * 2 + qz).astype(np.int64)
    uniq_skeys, inv_s = np.unique(slab_keys, return_inverse=True)
    n_src_slabs = int(uniq_skeys.size)
    if n_src_slabs == 0:
        return None

    src_children = np.zeros((n_src_slabs, 4), dtype=np.int32)
    src_valid = np.zeros((n_src_slabs, 4), dtype=dt)
    xy_slot = ((qx << 1) | qy).astype(np.int64)
    src_children[inv_s, xy_slot] = np.arange(n_b, dtype=np.int32)
    src_valid[inv_s, xy_slot] = dt.type(1.0)

    # Dense lookup table for source slabs (size 2 * nb_p^3 <= 2 * 64^3 = 524k int32)
    n_parent_grid = nb_p * nb_p * nb_p
    skey_to_slab = np.full(2 * n_parent_grid, -1, dtype=np.int32)
    skey_to_slab[uniq_skeys] = np.arange(n_src_slabs, dtype=np.int32)

    # Unique target parents
    pkeys = ((px * nb_p + py) * nb_p + pz).astype(np.int64)
    uniq_pkeys, inv_p = np.unique(pkeys, return_inverse=True)
    n_tgt_parents = int(uniq_pkeys.size)
    n_tgt_slabs = 2 * n_tgt_parents

    tpz = uniq_pkeys % nb_p
    rem = uniq_pkeys // nb_p
    tpy = rem % nb_p
    tpx = rem // nb_p

    primary_qz = 0 if sign_z > 0 else 1
    secondary_qz = 1 - primary_qz
    dz_parent = -sign_z
    jz = tpz + dz_parent

    # Vectorized 9-neighbor parent lookup for both layers (0=primary, 1=secondary)
    tslab_ids_list: list[np.ndarray] = []
    sbox_ids_list: list[np.ndarray] = []
    cid_ids_list: list[np.ndarray] = []
    valid_z = (jz >= 0) & (jz < nb_p)
    pid_all = np.arange(n_tgt_parents, dtype=np.int32)
    for layer, req_qz in ((0, primary_qz), (1, secondary_qz)):
        tsl_base = 2 * pid_all + layer
        cid = 0
        for dx_p in (-1, 0, 1):
            jx = tpx + dx_p
            vx = valid_z & (jx >= 0) & (jx < nb_p)
            for dy_p in (-1, 0, 1):
                jy = tpy + dy_p
                vxy = vx & (jy >= 0) & (jy < nb_p)
                if np.any(vxy):
                    idx_v = np.flatnonzero(vxy)
                    skeys = (
                        (jx[idx_v] * nb_p + jy[idx_v]) * nb_p + jz[idx_v]
                    ) * 2 + req_qz
                    ssl = skey_to_slab[skeys]
                    hit = ssl >= 0
                    if np.any(hit):
                        tslab_ids_list.append(tsl_base[idx_v[hit]])
                        sbox_ids_list.append(ssl[hit])
                        cid_ids_list.append(
                            np.full(int(np.sum(hit)), cid, dtype=np.int32)
                        )
                cid += 1

    if not tslab_ids_list:
        return None

    tslab_cat = np.concatenate(tslab_ids_list)
    sbox_cat = np.concatenate(sbox_ids_list)
    cid_cat = np.concatenate(cid_ids_list)
    order_t = np.argsort(tslab_cat, kind="stable")
    tslab_s = tslab_cat[order_t]
    slab_sbox = np.ascontiguousarray(sbox_cat[order_t], dtype=np.int32)
    slab_cid = np.ascontiguousarray(cid_cat[order_t], dtype=np.int32)
    cnts = np.bincount(tslab_s, minlength=n_tgt_slabs)
    slab_starts = np.zeros(n_tgt_slabs + 1, dtype=np.int32)
    np.cumsum(cnts, out=slab_starts[1:])

    xy_q = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    ph_merge = -(xy_q[:, 0:1] * ku[None, :] + xy_q[:, 1:2] * kv[None, :])
    merge_re = np.ascontiguousarray(np.cos(ph_merge), dtype=dt)
    merge_im = np.ascontiguousarray(np.sin(ph_merge), dtype=dt)
    split_xy_re = merge_re.copy()
    split_xy_im = np.ascontiguousarray(-merge_im, dtype=dt)

    dp_arr = np.asarray(
        [(dx_p, dy_p) for dx_p in (-1, 0, 1) for dy_p in (-1, 0, 1)],
        dtype=np.float64,
    )
    decay2 = np.exp(-2.0 * s_m)[None, :]
    ph_p = -2.0 * (dp_arr[:, 0:1] * ku[None, :] + dp_arr[:, 1:2] * kv[None, :])
    slab_phi_re = np.ascontiguousarray(decay2 * np.cos(ph_p), dtype=dt)
    slab_phi_im = np.ascontiguousarray(decay2 * np.sin(ph_p), dtype=dt)
    decay_one = np.ascontiguousarray(np.exp(-s_m), dtype=dt)

    tgt_slab0 = np.ascontiguousarray(2 * inv_p, dtype=np.int32)
    tgt_slab1 = np.ascontiguousarray(2 * inv_p + 1, dtype=np.int32)
    is_far_side = (qz == 1) if sign_z > 0 else (qz == 0)
    tgt_use_decay0 = np.ascontiguousarray(is_far_side.astype(np.int32))
    tgt_has1 = np.ascontiguousarray(is_far_side.astype(dt))
    tgt_xy_id = np.ascontiguousarray(xy_slot, dtype=np.int32)

    return _HostMergeShiftZ(
        n_src_slabs=n_src_slabs,
        n_tgt_slabs=n_tgt_slabs,
        src_children_dev=src_children,
        src_valid_dev=src_valid,
        merge_re_dev=merge_re,
        merge_im_dev=merge_im,
        slab_starts_dev=slab_starts,
        slab_sbox_dev=slab_sbox,
        slab_cid_dev=slab_cid,
        slab_phi_re_dev=slab_phi_re,
        slab_phi_im_dev=slab_phi_im,
        tgt_slab0_dev=tgt_slab0,
        tgt_slab1_dev=tgt_slab1,
        tgt_has1_dev=tgt_has1,
        tgt_use_decay0_dev=tgt_use_decay0,
        tgt_xy_id_dev=tgt_xy_id,
        decay_one_dev=decay_one,
        split_xy_re_dev=split_xy_re,
        split_xy_im_dev=split_xy_im,
    )


def _build_host_merge_shift_y(
    sign_y: int,
    coords: np.ndarray,
    nb: int,
    rule: ExpM2LQuadratureRule,
    work_dtype: np.dtype[Any],
) -> _HostMergeShiftY | None:
    """Build pure-host CGR99 ``±y`` merge-and-shift plan vectorized over *coords*."""
    n_b = int(coords.shape[0])
    if n_b == 0:
        return None
    dt = np.dtype(work_dtype)
    nb_p = nb >> 1
    if nb_p < 2:
        return None

    ku = rule.k_u_by_axis[1]
    kv = rule.k_v_by_axis[1]
    s_m = rule.s_mode_by_axis[1]

    sx = coords[:, 0]
    sy = coords[:, 1]
    sz = coords[:, 2]
    px = sx >> 1
    qx = sx & 1

    # Slabs keyed by (px, y, z)
    slab_keys = ((px * nb + sy) * nb + sz).astype(np.int64)
    uniq_skeys, inv_s = np.unique(slab_keys, return_inverse=True)
    n_slabs = int(uniq_skeys.size)
    if n_slabs == 0:
        return None

    src_children = np.zeros((n_slabs, 2), dtype=np.int32)
    src_valid = np.zeros((n_slabs, 2), dtype=dt)
    src_children[inv_s, qx] = np.arange(n_b, dtype=np.int32)
    src_valid[inv_s, qx] = dt.type(1.0)

    skey_to_slab = np.full(nb_p * nb * nb, -1, dtype=np.int32)
    skey_to_slab[uniq_skeys] = np.arange(n_slabs, dtype=np.int32)

    tz = uniq_skeys % nb
    rem = uniq_skeys // nb
    ty = rem % nb
    tpx = rem // nb
    iy_p = ty >> 1
    iz_p = tz >> 1
    jy_p = iy_p - sign_y

    cid_table: dict[tuple[int, int, int], int] = {}
    phi_re_list: list[np.ndarray] = []
    phi_im_list: list[np.ndarray] = []
    for du in (-1, 0, 1):
        for dx_p in (-1, 0, 1):
            for dd in (2, 3):
                cid_table[(du, dx_p, dd)] = len(phi_re_list)
                dec = np.exp(-float(dd) * s_m)
                ph = float(du) * ku - float(2 * dx_p) * kv
                phi_re_list.append(dec * np.cos(ph))
                phi_im_list.append(dec * np.sin(ph))

    tsl_ids_list: list[np.ndarray] = []
    sbox_ids_list: list[np.ndarray] = []
    cid_ids_list: list[np.ndarray] = []
    tsl_all = np.arange(n_slabs, dtype=np.int32)

    for qy_src in (0, 1):
        sy_cand = 2 * jy_p + qy_src
        dd_arr = sign_y * (ty - sy_cand)
        vy = (sy_cand >= 0) & (sy_cand < nb) & ((dd_arr == 2) | (dd_arr == 3))
        if not np.any(vy):
            continue
        for du in (-1, 0, 1):
            sz_cand = tz - du
            vyz = (
                vy
                & (sz_cand >= 0)
                & (sz_cand < nb)
                & (np.abs((sz_cand >> 1) - iz_p) <= 1)
            )
            if not np.any(vyz):
                continue
            for dx_p in (-1, 0, 1):
                spx_cand = tpx + dx_p
                v = vyz & (spx_cand >= 0) & (spx_cand < nb_p)
                if not np.any(v):
                    continue
                idx_v = np.flatnonzero(v)
                skeys = (spx_cand[idx_v] * nb + sy_cand[idx_v]) * nb + sz_cand[idx_v]
                ssl = skey_to_slab[skeys]
                hit = ssl >= 0
                if not np.any(hit):
                    continue
                ih = idx_v[hit]
                dd_h = dd_arr[ih]
                c_dd2 = cid_table[(du, dx_p, 2)]
                c_dd3 = cid_table[(du, dx_p, 3)]
                cids = np.where(dd_h == 2, c_dd2, c_dd3).astype(np.int32)
                tsl_ids_list.append(tsl_all[ih])
                sbox_ids_list.append(ssl[hit])
                cid_ids_list.append(cids)

    if not tsl_ids_list:
        return None

    tsl_cat = np.concatenate(tsl_ids_list)
    sbox_cat = np.concatenate(sbox_ids_list)
    cid_cat = np.concatenate(cid_ids_list)
    order_t = np.argsort(tsl_cat, kind="stable")
    tsl_s = tsl_cat[order_t]
    slab_sbox = np.ascontiguousarray(sbox_cat[order_t], dtype=np.int32)
    slab_cid = np.ascontiguousarray(cid_cat[order_t], dtype=np.int32)
    cnts = np.bincount(tsl_s, minlength=n_slabs)
    slab_starts = np.zeros(n_slabs + 1, dtype=np.int32)
    np.cumsum(cnts, out=slab_starts[1:])

    merge_re = np.ascontiguousarray(
        np.vstack([np.ones_like(kv), np.cos(-kv)]), dtype=dt
    )
    merge_im = np.ascontiguousarray(
        np.vstack([np.zeros_like(kv), np.sin(-kv)]), dtype=dt
    )
    split_re = merge_re.copy()
    split_im = np.ascontiguousarray(-merge_im, dtype=dt)

    return _HostMergeShiftY(
        n_src_slabs=n_slabs,
        n_tgt_slabs=n_slabs,
        src_children_dev=src_children,
        src_valid_dev=src_valid,
        merge_re_dev=merge_re,
        merge_im_dev=merge_im,
        slab_starts_dev=slab_starts,
        slab_sbox_dev=slab_sbox,
        slab_cid_dev=slab_cid,
        slab_phi_re_dev=np.ascontiguousarray(phi_re_list, dtype=dt),
        slab_phi_im_dev=np.ascontiguousarray(phi_im_list, dtype=dt),
        tgt_slab_dev=np.ascontiguousarray(inv_s, dtype=np.int32),
        tgt_x_id_dev=np.ascontiguousarray(qx, dtype=np.int32),
        split_x_re_dev=split_re,
        split_x_im_dev=split_im,
    )


def _build_host_level_m2l_plan(
    level: int,
    coords: np.ndarray,
    nb: int,
    ops: _HostLevelM2LOps,
    work_dtype: np.dtype[Any],
    *,
    use_merge_shift: bool = True,
) -> _HostLevelM2LPlan:
    """Build pure-host 6-cone M2L plan directly from level integer *coords*."""
    from volumential.fmm.exp_m2l import canonical_list2_cone_tables

    n_lev = int(coords.shape[0])
    _, cone_lut, cid_lut = canonical_list2_cone_tables()

    # Dense grid lookup for this level (nb^3 <= 128^3)
    cell_keys = ((coords[:, 0] * nb + coords[:, 1]) * nb + coords[:, 2]).astype(
        np.int64
    )
    cell_to_box = np.full(nb * nb * nb, -1, dtype=np.int32)
    cell_to_box[cell_keys] = np.arange(n_lev, dtype=np.int32)

    merge_z_pos = merge_z_neg = None
    merge_y_pos = merge_y_neg = None
    if use_merge_shift and n_lev >= 16 and nb >= 4:
        merge_z_pos = _build_host_merge_shift_z(+1, coords, nb, ops.rule, work_dtype)
        merge_z_neg = _build_host_merge_shift_z(-1, coords, nb, ops.rule, work_dtype)
        merge_y_pos = _build_host_merge_shift_y(+1, coords, nb, ops.rule, work_dtype)
        merge_y_neg = _build_host_merge_shift_y(-1, coords, nb, ops.rule, work_dtype)

    # Which cones actually need direct CSR pairs?
    # Note: run_exp_level_m2l_native_c checks direct_cones[cone].n_pairs > 0 to
    # decide whether a cone is active, and uses merge_z / merge_y for cones 0..3
    # when present, and direct CSR ONLY for cones 4 & 5 (or when merge is None).
    t_par = coords >> 1
    direct_cones: list[_HostDirectCone] = []
    n_total_pairs = 0

    # Pre-group canonical List-2 offsets (target - source) by cone_id
    offsets_by_cone: list[list[tuple[int, int, int, int]]] = [[] for _ in range(6)]
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                packed = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                cone_id = int(cone_lut[packed])
                cid = int(cid_lut[packed])
                offsets_by_cone[cone_id].append((dx, dy, dz, cid))

    merge_handles = (merge_z_pos, merge_z_neg, merge_y_pos, merge_y_neg, None, None)

    for cone_id in range(6):
        mh = merge_handles[cone_id]
        if mh is not None:
            # Cone handled by CGR99 merge-and-shift: only needs n_pairs > 0 sentinel
            n_est = int(mh.slab_sbox_dev.size)
            n_total_pairs += n_est
            direct_cones.append(
                _HostDirectCone(
                    starts_dev=np.zeros(n_lev + 1, dtype=np.int32),
                    sbox_dev=np.empty(0, dtype=np.int32),
                    cid_dev=np.empty(0, dtype=np.int32),
                    n_pairs=n_est,
                )
            )
            continue

        t_list: list[np.ndarray] = []
        s_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        t_all = np.arange(n_lev, dtype=np.int32)
        for dx, dy, dz, cid in offsets_by_cone[cone_id]:
            # target - source = (dx, dy, dz) => source = target - (dx, dy, dz)
            sx = coords[:, 0] - dx
            sy = coords[:, 1] - dy
            sz = coords[:, 2] - dz
            in_b = (
                (sx >= 0) & (sx < nb) & (sy >= 0) & (sy < nb) & (sz >= 0) & (sz < nb)
            )
            if not np.any(in_b):
                continue
            idx_b = np.flatnonzero(in_b)
            # Parent colleague condition: |t_par - s_par| <= 1 in all 3 axes
            spx = sx[idx_b] >> 1
            spy = sy[idx_b] >> 1
            spz = sz[idx_b] >> 1
            col = (
                (np.abs(t_par[idx_b, 0] - spx) <= 1)
                & (np.abs(t_par[idx_b, 1] - spy) <= 1)
                & (np.abs(t_par[idx_b, 2] - spz) <= 1)
            )
            if not np.any(col):
                continue
            idx_c = idx_b[col]
            skeys = (sx[idx_c] * nb + sy[idx_c]) * nb + sz[idx_c]
            sbox = cell_to_box[skeys]
            hit = sbox >= 0
            if not np.any(hit):
                continue
            t_list.append(t_all[idx_c[hit]])
            s_list.append(sbox[hit])
            c_list.append(np.full(int(np.sum(hit)), cid, dtype=np.int32))

        if not t_list:
            direct_cones.append(
                _HostDirectCone(
                    starts_dev=np.zeros(n_lev + 1, dtype=np.int32),
                    sbox_dev=np.empty(0, dtype=np.int32),
                    cid_dev=np.empty(0, dtype=np.int32),
                    n_pairs=0,
                )
            )
            continue

        ct = np.concatenate(t_list)
        cs = np.concatenate(s_list)
        cc = np.concatenate(c_list)
        order_t = np.argsort(ct, kind="stable")
        ct_s = ct[order_t]
        cs_s = np.ascontiguousarray(cs[order_t], dtype=np.int32)
        cc_s = np.ascontiguousarray(cc[order_t], dtype=np.int32)
        cnts = np.bincount(ct_s, minlength=n_lev)
        starts = np.zeros(n_lev + 1, dtype=np.int32)
        np.cumsum(cnts, out=starts[1:])
        n_pairs_c = int(cs_s.size)
        n_total_pairs += n_pairs_c
        direct_cones.append(
            _HostDirectCone(
                starts_dev=starts,
                sbox_dev=cs_s,
                cid_dev=cc_s,
                n_pairs=n_pairs_c,
            )
        )

    return _HostLevelM2LPlan(
        level=int(level),
        n_src_lev=n_lev,
        n_tgt_lev=n_lev,
        ops=ops,
        direct_cones=tuple(direct_cones),
        merge_z_pos=merge_z_pos,
        merge_z_neg=merge_z_neg,
        merge_y_pos=merge_y_pos,
        merge_y_neg=merge_y_neg,
        n_total_pairs=n_total_pairs,
    )


def _build_host_hierarchy_plan(
    parent_level: int,
    parent_coords: np.ndarray,
    child_coords: np.ndarray,
    *,
    order: int,
    root_extent: float,
    kappa: float,
    work_dtype: np.dtype[Any],
    use_rsr: bool,
) -> _HostHierarchyPlan | None:
    """Build pure-host M2M/L2L octant-butterfly or RSR hierarchy plan."""
    child_level = parent_level + 1
    n_ch = int(child_coords.shape[0])
    n_p_tot = int(parent_coords.shape[0])
    if n_ch == 0 or n_p_tot == 0:
        return None
    dt = np.dtype(work_dtype)
    nb_p = 1 << parent_level

    # Map parent coords to parent local indices
    p_keys = (
        (parent_coords[:, 0] * nb_p + parent_coords[:, 1]) * nb_p
        + parent_coords[:, 2]
    ).astype(np.int64)
    p_lookup = np.full(nb_p * nb_p * nb_p, -1, dtype=np.int32)
    p_lookup[p_keys] = np.arange(n_p_tot, dtype=np.int32)

    c_par_coords = child_coords >> 1
    c_par_keys = (
        (c_par_coords[:, 0] * nb_p + c_par_coords[:, 1]) * nb_p + c_par_coords[:, 2]
    ).astype(np.int64)
    child_parents = p_lookup[c_par_keys]

    # Exact octant flip convention matching ExpM2LFarFieldEngine._get_hierarchy_plan:
    # bit a = 0 means +0.25 (odd coord), bit a = 1 means -0.25 (even coord).
    child_octs = (
        (1 - (child_coords[:, 0] & 1))
        | ((1 - (child_coords[:, 1] & 1)) << 1)
        | ((1 - (child_coords[:, 2] & 1)) << 2)
    ).astype(np.int32)

    uniq_parents, inv_p = np.unique(child_parents, return_inverse=True)
    n_par = int(uniq_parents.size)
    if n_par == 0:
        return None

    c_local = np.arange(n_ch, dtype=np.int32)
    c_ids = np.zeros((n_par, 8), dtype=np.int32)
    c_val = np.zeros((n_par, 8), dtype=dt)
    c_ids[inv_p, child_octs] = c_local
    c_val[inv_p, child_octs] = dt.type(1.0)
    p_local = np.ascontiguousarray(uniq_parents, dtype=np.int32)

    b_child = float(root_extent) * (0.5**child_level)
    n_sh = (int(order) + 1) ** 2
    if use_rsr:
        from volumential.fmm.exp_m2l import build_exp_rsr_m2m_operators

        rsr_ops = build_exp_rsr_m2m_operators(
            int(order), kappa_b_child=float(kappa) * b_child
        )
        t_m2m_h = np.zeros((1, 1), dtype=dt)
        t_l2l_val_h = np.zeros((1, 1, 1), dtype=dt)
        t_l2l_row_h = np.zeros((1, 1, 1), dtype=np.int32)
    else:
        from volumential.fmm.exp_m2l import (
            _sh_mode_parities,
            build_octant_m2m_matrix,
        )

        rsr_ops = None
        t_m2m_raw = build_octant_m2m_matrix(
            int(order), kappa_b_child=float(kappa) * b_child
        )
        t_m2m_h = np.ascontiguousarray(t_m2m_raw.T, dtype=dt)
        sh_pars = _sh_mode_parities(int(order))
        par_groups = [
            np.flatnonzero(sh_pars == kp).astype(np.int32) for kp in range(8)
        ]
        k_par_max = max(int(g.size) for g in par_groups)
        t_l2l_val_h = np.zeros((8, k_par_max, n_sh), dtype=dt)
        t_l2l_row_h = np.zeros((8, k_par_max, n_sh), dtype=np.int32)
        for mu in range(n_sh):
            p_mu = int(sh_pars[mu])
            for k in range(8):
                rows = par_groups[k ^ p_mu]
                nr = int(rows.size)
                if nr > 0:
                    t_l2l_val_h[k, :nr, mu] = t_m2m_raw[rows, mu].astype(
                        dt, copy=False
                    )
                    t_l2l_row_h[k, :nr, mu] = rows

    return _HostHierarchyPlan(
        parent_level=parent_level,
        child_level=child_level,
        n_parents=n_par,
        n_active_children=n_ch,
        child_ids_dev=c_ids,
        child_valid_dev=c_val,
        parent_local_ids_dev=p_local,
        active_child_parent_dev=np.ascontiguousarray(inv_p, dtype=np.int32),
        active_child_oct_dev=np.ascontiguousarray(child_octs, dtype=np.int32),
        active_child_dst_dev=c_local,
        t_m2m_dev=t_m2m_h,
        t_l2l_val_dev=np.ascontiguousarray(t_l2l_val_h),
        t_l2l_row_dev=np.ascontiguousarray(t_l2l_row_h),
        use_rsr_m2m=use_rsr,
        rsr_ops=rsr_ops,
    )


class _PureHostExpM2LHierarchy:
    """Pure-host native-C 6-cone ExpM2L upward/M2L/downward executor.

    Drives :mod:`volumential.fmm._exp_m2l_native_c` directly on NumPy buffers
    with zero PyOpenCL context creation and zero ``boxtree`` overhead.
    """

    def __init__(
        self,
        leaf_coords: np.ndarray,
        *,
        level: int,
        root_extent: float,
        kernel: FastKernelKind,
        kappa: float,
        tol: float,
        order: int | None = None,
        precision: str = "auto",
        precision_policy: PrecisionPolicy | None = None,
        use_merge_shift: bool = True,
        m2m_mode: str = "auto",
        calls: SolverCalls | None = None,
    ) -> None:
        self.level = int(level)
        self.nlevels = self.level + 1
        self.root_extent = float(root_extent)
        self.kernel: FastKernelKind = kernel
        self.kappa = float(kappa)
        self.tol = float(tol)

        policy = (
            DEFAULT_PRECISION_POLICY
            if precision_policy is None
            else precision_policy
        )
        has_fp16 = (
            device_has_native_fp16(None, backend="loopty-c")
            if precision == "auto"
            else device_supports_fp16(None)
        )
        self.precision_report = resolve_precision(
            precision,
            eps=float(tol),
            has_fp16=has_fp16,
            dtype=np.dtype(np.float64),
            is_complex=False,
            policy=policy,
        )
        self.use_fp16_e2e = self.precision_report.resolved in (
            "fp16",
            "mixed",
        ) or precision in ("fp16_mixed", "fp16", "mixed")
        if self.precision_report.resolved == "fp64" and not self.use_fp16_e2e:
            self.work_dtype = np.dtype(np.float64)
        else:
            self.work_dtype = np.dtype(np.float32)

        from volumential.fmm.exp_m2l import (
            _sh_mode_parities,
            _walsh_hadamard_8,
            resolve_exp_m2m_mode,
            select_exp_m2l_order,
        )

        max_kappa_b = (
            self.kappa * self.root_extent * (0.5 ** min(2, max(0, self.level)))
        )
        self.order = (
            select_exp_m2l_order(self.tol, kappa_b=max_kappa_b)
            if order is None
            else int(order)
        )
        self.n_sh = (self.order + 1) ** 2
        self.m2m_mode = resolve_exp_m2m_mode(
            m2m_mode,
            self.order,
            backend="loopty-c",
            device=None,
            dtype=self.work_dtype,
            kappa=self.kappa,
        )
        self.use_rsr = self.m2m_mode == "rotate_shift_rotate"
        self._wh_signs = np.ascontiguousarray(
            _walsh_hadamard_8(), dtype=self.work_dtype
        )
        if not self.use_rsr:
            sh_pars = _sh_mode_parities(self.order)
            self._par_xor = np.ascontiguousarray(
                np.bitwise_xor(sh_pars[:, None], sh_pars[None, :]), dtype=np.int32
            )
        else:
            self._par_xor = np.zeros((1, 1), dtype=np.int32)

        # Arrays and bound calls that stay from one solve to the next.
        self._solver_calls = SolverCalls() if calls is None else calls
        self._scratch = self._solver_calls.scratch

        # Build per-level active integer coordinates from leaves upward to level 2
        self.coords_by_level: dict[int, np.ndarray] = {}
        cur = np.ascontiguousarray(leaf_coords, dtype=np.int64)
        self.coords_by_level[self.level] = cur
        for lev in range(self.level - 1, 1, -1):
            nb_l = 1 << lev
            p_c = cur >> 1
            keys = ((p_c[:, 0] * nb_l + p_c[:, 1]) * nb_l + p_c[:, 2]).astype(
                np.int64
            )
            uniq = np.unique(keys)
            pz = uniq % nb_l
            rem = uniq // nb_l
            py = rem % nb_l
            px = rem // nb_l
            cur = np.ascontiguousarray(np.column_stack((px, py, pz)), dtype=np.int64)
            self.coords_by_level[lev] = cur

        # Prebuild per-level M2L plans and M2M/L2L hierarchy plans for levels >= 2
        self.m2l_plans: dict[int, _HostLevelM2LPlan] = {}
        self.hier_plans: dict[int, _HostHierarchyPlan] = {}
        for lev in range(2, self.nlevels):
            b_l = self.root_extent * (0.5**lev)
            ops = _get_host_level_m2l_ops(
                self.order, b_l, self.kappa, self.tol, self.work_dtype
            )
            self.m2l_plans[lev] = _build_host_level_m2l_plan(
                lev,
                self.coords_by_level[lev],
                1 << lev,
                ops,
                self.work_dtype,
                use_merge_shift=use_merge_shift,
            )
        for plev in range(2, self.level):
            hplan = _build_host_hierarchy_plan(
                plev,
                self.coords_by_level[plev],
                self.coords_by_level[plev + 1],
                order=self.order,
                root_extent=self.root_extent,
                kappa=self.kappa,
                work_dtype=self.work_dtype,
                use_rsr=self.use_rsr,
            )
            if hplan is not None:
                self.hier_plans[plev] = hplan

    def run_m2m_m2l_l2l(
        self,
        leaf_mpoles: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float]:
        """Run upward M2M, 6-cone M2L, and downward L2L, returning leaf locals.

        Returns
        -------
        tuple[np.ndarray, float, float, float]
            ``(leaf_locals, t_m2m_s, t_m2l_s, t_l2l_s)``. Inside a solve of the
            owner, the next call writes to the same ``leaf_locals`` again.
        """
        dt = self.work_dtype
        if self.level < 2:
            return np.zeros_like(leaf_mpoles, dtype=dt), 0.0, 0.0, 0.0
        calls = self._solver_calls
        if calls.enabled and not calls.active:
            with calls.solving():
                leaf_locals, t_m2m, t_m2l, t_l2l = self.run_m2m_m2l_l2l(leaf_mpoles)
                return calls.release(leaf_locals), t_m2m, t_m2l, t_l2l

        shapes = {
            lev: (int(self.coords_by_level[lev].shape[0]), self.n_sh)
            for lev in range(2, self.nlevels)
        }
        mpoles = {
            lev: calls.zeros(f"mpole {lev}", shape, dt)
            for lev, shape in shapes.items()
            if lev < self.level
        }
        mpoles[self.level] = calls.hold(f"mpole {self.level}", leaf_mpoles, dt)
        locals_by_lev = {
            lev: calls.zeros(f"local {lev}", shape, dt)
            for lev, shape in shapes.items()
        }

        # Upward pass: M2M
        t0 = time.perf_counter()
        for plev in range(self.level - 1, 1, -1):
            hplan = self.hier_plans.get(plev)
            if hplan is None:
                continue
            if hplan.use_rsr_m2m:
                calls.run(
                    ("m2m", plev),
                    run_exp_rsr_m2m_native_c,
                    None,
                    hplan,
                    mpoles[plev + 1],
                    mpoles[plev],
                    self._scratch,
                )
            else:
                calls.run(
                    ("m2m", plev),
                    run_exp_m2m_native_c,
                    None,
                    hplan,
                    self._wh_signs,
                    self._par_xor,
                    mpoles[plev + 1],
                    mpoles[plev],
                    self._scratch,
                )
        t_m2m = time.perf_counter() - t0

        # Far-field: 6-cone merge-and-shift ExpM2L
        t0 = time.perf_counter()
        for lev in range(2, self.nlevels):
            calls.run(
                ("m2l", lev),
                run_exp_level_m2l_native_c,
                None,
                self.m2l_plans[lev],
                mpoles[lev],
                locals_by_lev[lev],
                use_fp16_e2e=self.use_fp16_e2e,
                scratch_pool=self._scratch,
            )
        t_m2l = time.perf_counter() - t0

        # Downward pass: L2L
        t0 = time.perf_counter()
        for plev in range(2, self.level):
            hplan = self.hier_plans.get(plev)
            if hplan is None:
                continue
            if hplan.use_rsr_m2m:
                calls.run(
                    ("l2l", plev),
                    run_exp_rsr_l2l_native_c,
                    None,
                    hplan,
                    locals_by_lev[plev],
                    locals_by_lev[plev + 1],
                    self._scratch,
                )
            else:
                calls.run(
                    ("l2l", plev),
                    run_exp_l2l_native_c,
                    None,
                    hplan,
                    self._wh_signs,
                    locals_by_lev[plev],
                    locals_by_lev[plev + 1],
                    self._scratch,
                )
        t_l2l = time.perf_counter() - t0

        return locals_by_lev[self.level], t_m2m, t_m2l, t_l2l


