# SPDX-License-Identifier: MIT
"""Device M2L plans, CGR99 merge-and-shift builders, and ExpM2L configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.native_c_backend import (
    CPUBackend,
    NativeCUnavailableError,
    native_c_available,
    normalize_cpu_backend,
)
from volumential._runtime.precision import PrecisionPolicy
from volumential._runtime.traversal import NativeTreeGeometry, TraversalPlan
from volumential.fmm.exp_m2l.harmonics import (
    _pack_wigner_block_diag,
    build_wigner_axis_rotations,
)
from volumential.fmm.exp_m2l.kernels import _require_pyopencl
from volumential.fmm.exp_m2l.operators import build_m2e_e2l_operators
from volumential.fmm.exp_m2l.quadrature import (
    ExpM2LQuadratureRule,
    build_exp_m2l_quadrature,
    canonical_list2_cone_tables,
)
from volumential.fmm.exp_m2l.rsr import ExpRSROperators
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.unequal_lists import check_unequal_lists_route


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


@dataclass
class _DirectConeCSR:
    """Device CSR descriptors for one directional cone."""

    starts_dev: pyopencl.array.Array
    sbox_dev: pyopencl.array.Array
    cid_dev: pyopencl.array.Array
    n_pairs: int


@dataclass
class _MergeShiftZPlan:
    """CGR99 2D parent-level merge-and-shift plan for ``+z`` or ``-z`` cone."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children_dev: pyopencl.array.Array  # (n_src_slabs, 4) int32
    src_valid_dev: pyopencl.array.Array  # (n_src_slabs, 4) work_dtype
    merge_re_dev: pyopencl.array.Array  # (4, n_exp)
    merge_im_dev: pyopencl.array.Array  # (4, n_exp)
    slab_starts_dev: pyopencl.array.Array  # (n_tgt_slabs + 1,) int32
    slab_sbox_dev: pyopencl.array.Array  # (n_slab_pairs,) int32
    slab_cid_dev: pyopencl.array.Array  # (n_slab_pairs,) int32
    slab_phi_re_dev: pyopencl.array.Array  # (9, n_exp)
    slab_phi_im_dev: pyopencl.array.Array  # (9, n_exp)
    tgt_slab0_dev: pyopencl.array.Array  # (n_tgt_lev,) int32
    tgt_slab1_dev: pyopencl.array.Array  # (n_tgt_lev,) int32
    tgt_has1_dev: pyopencl.array.Array  # (n_tgt_lev,) work_dtype
    tgt_use_decay0_dev: pyopencl.array.Array  # (n_tgt_lev,) int32
    tgt_xy_id_dev: pyopencl.array.Array  # (n_tgt_lev,) int32
    decay_one_dev: pyopencl.array.Array  # (n_exp,) work_dtype
    split_xy_re_dev: pyopencl.array.Array  # (4, n_exp)
    split_xy_im_dev: pyopencl.array.Array  # (4, n_exp)


@dataclass
class _MergeShiftYPlan:
    """CGR99 1D ``x``-merged slab shift plan for ``+y`` or ``-y`` cone."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children_dev: pyopencl.array.Array  # (n_src_slabs, 2) int32
    src_valid_dev: pyopencl.array.Array  # (n_src_slabs, 2) work_dtype
    merge_re_dev: pyopencl.array.Array  # (2, n_exp)
    merge_im_dev: pyopencl.array.Array  # (2, n_exp)
    slab_starts_dev: pyopencl.array.Array  # (n_tgt_slabs + 1,) int32
    slab_sbox_dev: pyopencl.array.Array  # (n_slab_pairs,) int32
    slab_cid_dev: pyopencl.array.Array  # (n_slab_pairs,) int32
    slab_phi_re_dev: pyopencl.array.Array  # (18, n_exp)
    slab_phi_im_dev: pyopencl.array.Array  # (18, n_exp)
    tgt_slab_dev: pyopencl.array.Array  # (n_tgt_lev,) int32
    tgt_x_id_dev: pyopencl.array.Array  # (n_tgt_lev,) int32
    split_x_re_dev: pyopencl.array.Array  # (2, n_exp)
    split_x_im_dev: pyopencl.array.Array  # (2, n_exp)


@dataclass
class _LevelM2LDeviceOps:
    """Device-resident M2E / E2E / E2L operator tables for one tree level."""

    order: int
    n_sh: int
    n_ch: int
    n_lam: int
    box_extent: float
    kappa_b: float
    rule: ExpM2LQuadratureRule
    w_z2y_dev: pyopencl.array.Array
    w_z2x_dev: pyopencl.array.Array
    w_y2z_dev: pyopencl.array.Array
    w_x2z_dev: pyopencl.array.Array
    w_col_dev: pyopencl.array.Array
    rad_even_val_dev: pyopencl.array.Array
    rad_even_col_dev: pyopencl.array.Array
    rad_odd_val_dev: pyopencl.array.Array
    rad_odd_col_dev: pyopencl.array.Array
    ch_re_idx_dev: pyopencl.array.Array
    ch_im_idx_dev: pyopencl.array.Array
    ch_is_imag_dev: pyopencl.array.Array
    rad_e2l_val_dev: pyopencl.array.Array
    sh_to_ch_dev: pyopencl.array.Array
    sh_z_par_dev: pyopencl.array.Array
    ring_of_mode_dev: tuple[
        pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array
    ]
    ring_starts_dev: tuple[
        pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array
    ]
    ring_mode_idx_dev: tuple[
        pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array
    ]
    az_m2e_re_dev: tuple[
        pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array
    ]
    az_m2e_im_dev: tuple[
        pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array
    ]
    az_e2l_dev: tuple[
        pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array
    ]
    shift_re_dev: tuple[pyopencl.array.Array, ...]
    shift_im_dev: tuple[pyopencl.array.Array, ...]


@dataclass
class _LevelM2LPlan:
    """Cached per-level 6-cone M2L plan (direct CSR + optional CGR99 merge-shift)."""

    level: int
    n_src_lev: int
    n_tgt_lev: int
    src_lev_start: int
    tgt_lev_start: int
    ops: _LevelM2LDeviceOps
    direct_cones: tuple[_DirectConeCSR, ...]
    merge_z_pos: _MergeShiftZPlan | None
    merge_z_neg: _MergeShiftZPlan | None
    merge_y_pos: _MergeShiftYPlan | None
    merge_y_neg: _MergeShiftYPlan | None
    n_total_pairs: int


@dataclass
class _LevelHierarchyPlan:
    """Cached per-level M2M / L2L octant-butterfly geometry plan."""

    parent_level: int
    child_level: int
    n_parents: int
    n_active_children: int
    child_ids_dev: pyopencl.array.Array  # (n_parents, 8) int32 -> child local index
    child_valid_dev: pyopencl.array.Array  # (n_parents, 8) work_dtype
    parent_local_ids_dev: pyopencl.array.Array  # (n_parents,) int32 parent idx
    active_child_parent_dev: pyopencl.array.Array  # (n_active_children,) int32
    active_child_oct_dev: pyopencl.array.Array  # (n_active_children,) int32
    active_child_dst_dev: pyopencl.array.Array  # (n_active_children,) int32
    t_m2m_dev: pyopencl.array.Array  # (n_sh, n_sh) work_dtype (1x1 if RSR)
    t_l2l_val_dev: pyopencl.array.Array  # (8, k_par_l2l, n_sh) work_dtype (or dummy)
    t_l2l_row_dev: pyopencl.array.Array  # (8, k_par_l2l, n_sh) int32 (or dummy)
    use_rsr_m2m: bool = False
    rsr_ops: ExpRSROperators | None = None


@dataclass
class _List34LevelPlan:
    """Cached 2:1 adaptive List-3 M2P or List-4 P2L canonical-offset CSR plan."""

    n_pairs: int
    starts_dev: pyopencl.array.Array
    sbox_dev: pyopencl.array.Array
    case_dev: pyopencl.array.Array
    scale_dev: pyopencl.array.Array
    dst_idx_dev: pyopencl.array.Array
    case_mats_dev: pyopencl.array.Array
    target_boxes_host: np.ndarray


def _upload_level_m2l_ops(
    queue: cl.CommandQueue,
    order: int,
    box_extent: float,
    kappa: float,
    tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[int, float, float, str], _LevelM2LDeviceOps],
) -> _LevelM2LDeviceOps:
    """Build or retrieve cached device-resident M2E/E2E/E2L level operators."""
    _, cla = _require_pyopencl()
    gamma = float(kappa) * float(box_extent)
    gamma_key = 0.0 if gamma == 0.0 else float(f"{gamma:.12g}")
    key = (int(order), gamma_key, float(tol), np.dtype(work_dtype).str)
    cached = cache.get(key)
    if cached is not None:
        return _LevelM2LDeviceOps(
            order=cached.order,
            n_sh=cached.n_sh,
            n_ch=cached.n_ch,
            n_lam=cached.n_lam,
            box_extent=float(box_extent),
            kappa_b=gamma,
            rule=cached.rule,
            w_z2y_dev=cached.w_z2y_dev,
            w_z2x_dev=cached.w_z2x_dev,
            w_y2z_dev=cached.w_y2z_dev,
            w_x2z_dev=cached.w_x2z_dev,
            w_col_dev=cached.w_col_dev,
            rad_even_val_dev=cached.rad_even_val_dev,
            rad_even_col_dev=cached.rad_even_col_dev,
            rad_odd_val_dev=cached.rad_odd_val_dev,
            rad_odd_col_dev=cached.rad_odd_col_dev,
            ch_re_idx_dev=cached.ch_re_idx_dev,
            ch_im_idx_dev=cached.ch_im_idx_dev,
            ch_is_imag_dev=cached.ch_is_imag_dev,
            rad_e2l_val_dev=cached.rad_e2l_val_dev,
            sh_to_ch_dev=cached.sh_to_ch_dev,
            sh_z_par_dev=cached.sh_z_par_dev,
            ring_of_mode_dev=cached.ring_of_mode_dev,
            ring_starts_dev=cached.ring_starts_dev,
            ring_mode_idx_dev=cached.ring_mode_idx_dev,
            az_m2e_re_dev=cached.az_m2e_re_dev,
            az_m2e_im_dev=cached.az_m2e_im_dev,
            az_e2l_dev=cached.az_e2l_dev,
            shift_re_dev=cached.shift_re_dev,
            shift_im_dev=cached.shift_im_dev,
        )

    dt = np.dtype(work_dtype)
    rule = build_exp_m2l_quadrature(tol, kappa_b=gamma)
    ops_h = build_m2e_e2l_operators(order, rule)
    w_z2y, w_z2x, w_y2z, w_x2z = build_wigner_axis_rotations(order)
    w_z2y_v, w_col_h = _pack_wigner_block_diag(order, w_z2y)
    w_z2x_v, _ = _pack_wigner_block_diag(order, w_z2x)
    w_y2z_v, _ = _pack_wigner_block_diag(order, w_y2z)
    w_x2z_v, _ = _pack_wigner_block_diag(order, w_x2z)

    def _up(a: np.ndarray, cast_dt: Any = dt) -> pyopencl.array.Array:
        return cla.to_device(queue, np.ascontiguousarray(a, dtype=cast_dt))

    ring_of_mode_dev = tuple(
        _up(rule.ring_of_mode_by_axis[ax], np.int32) for ax in range(3)
    )
    ring_starts_dev = tuple(
        _up(rule.ring_starts_by_axis[ax], np.int32) for ax in range(3)
    )
    ring_mode_idx_dev = tuple(
        _up(np.arange(rule.mode_counts_by_axis[ax], dtype=np.int32), np.int32)
        for ax in range(3)
    )
    az_m2e_re_dev = tuple(_up(ops_h.az_m2e_re_by_axis[ax].T) for ax in range(3))
    az_m2e_im_dev = tuple(_up(ops_h.az_m2e_im_by_axis[ax].T) for ax in range(3))
    az_e2l_dev = tuple(_up(ops_h.az_e2l_by_axis[ax]) for ax in range(3))
    shift_re_dev = tuple(_up(rule.shift_re_by_cone[c]) for c in range(6))
    shift_im_dev = tuple(_up(rule.shift_im_by_cone[c]) for c in range(6))

    built = _LevelM2LDeviceOps(
        order=ops_h.order,
        n_sh=ops_h.n_sh,
        n_ch=ops_h.n_ch,
        n_lam=ops_h.n_lam,
        box_extent=float(box_extent),
        kappa_b=gamma,
        rule=rule,
        w_z2y_dev=_up(w_z2y_v),
        w_z2x_dev=_up(w_z2x_v),
        w_y2z_dev=_up(w_y2z_v),
        w_x2z_dev=_up(w_x2z_v),
        w_col_dev=_up(w_col_h, np.int32),
        rad_even_val_dev=_up(np.transpose(ops_h.rad_even_val, (1, 2, 0))),
        rad_even_col_dev=_up(ops_h.rad_even_col.T, np.int32),
        rad_odd_val_dev=_up(np.transpose(ops_h.rad_odd_val, (1, 2, 0))),
        rad_odd_col_dev=_up(ops_h.rad_odd_col.T, np.int32),
        ch_re_idx_dev=_up(ops_h.ch_re_idx, np.int32),
        ch_im_idx_dev=_up(ops_h.ch_im_idx, np.int32),
        ch_is_imag_dev=_up(ops_h.ch_is_imag, np.int32),
        rad_e2l_val_dev=_up(ops_h.rad_e2l_val.T),
        sh_to_ch_dev=_up(ops_h.sh_to_ch, np.int32),
        sh_z_par_dev=_up(ops_h.sh_z_par),
        ring_of_mode_dev=(
            ring_of_mode_dev[0],
            ring_of_mode_dev[1],
            ring_of_mode_dev[2],
        ),
        ring_starts_dev=(
            ring_starts_dev[0],
            ring_starts_dev[1],
            ring_starts_dev[2],
        ),
        ring_mode_idx_dev=(
            ring_mode_idx_dev[0],
            ring_mode_idx_dev[1],
            ring_mode_idx_dev[2],
        ),
        az_m2e_re_dev=(az_m2e_re_dev[0], az_m2e_re_dev[1], az_m2e_re_dev[2]),
        az_m2e_im_dev=(az_m2e_im_dev[0], az_m2e_im_dev[1], az_m2e_im_dev[2]),
        az_e2l_dev=(az_e2l_dev[0], az_e2l_dev[1], az_e2l_dev[2]),
        shift_re_dev=shift_re_dev,
        shift_im_dev=shift_im_dev,
    )
    cache[key] = built
    return built


def _build_merge_shift_z_plan(
    queue: cl.CommandQueue,
    sign_z: int,
    src_local_coords: np.ndarray,
    tgt_local_coords: np.ndarray,
    rule: ExpM2LQuadratureRule,
    work_dtype: np.dtype[Any],
) -> _MergeShiftZPlan | None:
    """Build CGR99 2D parent-level merge-and-shift plan for ``+z`` or ``-z``.

    Parameters
    ----------
    sign_z:
        ``+1`` for ``+z`` (``D_z = -1``) or ``-1`` for ``-z`` (``D_z = +1``).
    src_local_coords:
        Integer ``(n_src_lev, 3)`` grid coordinates of source boxes at level.
    tgt_local_coords:
        Integer ``(n_tgt_lev, 3)`` grid coordinates of target boxes at level.
    """
    n_src = int(src_local_coords.shape[0])
    n_tgt = int(tgt_local_coords.shape[0])
    if n_src == 0 or n_tgt == 0:
        return None
    _, cla = _require_pyopencl()

    dt = np.dtype(work_dtype)
    ku = rule.k_u_by_axis[0]
    kv = rule.k_v_by_axis[0]
    s_m = rule.s_mode_by_axis[0]

    # Map source boxes into (parent_coord, q_z) slabs (each has 4 xy children)
    src_p = src_local_coords >> 1
    src_q = src_local_coords & 1
    src_slab_map: dict[tuple[int, int, int, int], int] = {}
    src_children_list: list[list[int]] = []
    src_valid_list: list[list[float]] = []

    for s_idx in range(n_src):
        px, py, pz = int(src_p[s_idx, 0]), int(src_p[s_idx, 1]), int(src_p[s_idx, 2])
        qx, qy, qz = int(src_q[s_idx, 0]), int(src_q[s_idx, 1]), int(src_q[s_idx, 2])
        key = (px, py, pz, qz)
        sl = src_slab_map.get(key)
        if sl is None:
            sl = len(src_children_list)
            src_slab_map[key] = sl
            src_children_list.append([0, 0, 0, 0])
            src_valid_list.append([0.0, 0.0, 0.0, 0.0])
        xy_slot = (qx << 1) | qy
        src_children_list[sl][xy_slot] = s_idx
        src_valid_list[sl][xy_slot] = 1.0

    n_src_slabs = len(src_children_list)
    if n_src_slabs == 0:
        return None

    # Target parent slabs: for each unique target parent I = (Ix, Iy, Iz) and
    # layer tag l in {0, 1} (for +z: l=q_z in {0,1}; for -z: l=1-q_z in {0,1}):
    #   slab_0 collects source parents with J_z = I_z - sign_z and primary q_z (0 for
    # +z, 1 for -z)
    #   slab_1 collects source parents with J_z = I_z - sign_z and secondary q_z (1
    # for +z, 0 for -z)
    tgt_p = tgt_local_coords >> 1
    tgt_q = tgt_local_coords & 1
    tgt_parent_map: dict[tuple[int, int, int], int] = {}
    tgt_parent_coords: list[tuple[int, int, int]] = []
    for t_idx in range(n_tgt):
        pkey = (int(tgt_p[t_idx, 0]), int(tgt_p[t_idx, 1]), int(tgt_p[t_idx, 2]))
        if pkey not in tgt_parent_map:
            tgt_parent_map[pkey] = len(tgt_parent_coords)
            tgt_parent_coords.append(pkey)

    n_tgt_parents = len(tgt_parent_coords)
    # Two target slabs per target parent: slab_id = 2*pid + layer (layer 0 = far,
    # layer 1 = near)
    n_tgt_slabs = 2 * n_tgt_parents
    primary_qz = 0 if sign_z > 0 else 1
    secondary_qz = 1 - primary_qz
    dz_parent = -sign_z  # J_z = I_z + dz_parent

    slab_starts = np.zeros(n_tgt_slabs + 1, dtype=np.int32)
    slab_sbox_list: list[int] = []
    slab_cid_list: list[int] = []

    for pid, (ix, iy, iz) in enumerate(tgt_parent_coords):
        jz = iz + dz_parent
        for layer, req_qz in ((0, primary_qz), (1, secondary_qz)):
            tslab = 2 * pid + layer
            cnt = 0
            cid = 0
            for dx_p in (-1, 0, 1):
                for dy_p in (-1, 0, 1):
                    src_sl = src_slab_map.get((ix + dx_p, iy + dy_p, jz, req_qz))
                    if src_sl is not None:
                        slab_sbox_list.append(src_sl)
                        slab_cid_list.append(cid)
                        cnt += 1
                    cid += 1
            slab_starts[tslab + 1] = slab_starts[tslab] + cnt

    if not slab_sbox_list:
        return None

    # Precompute 4 xy merge phases: e^{-i(ku*qx + kv*qy)} for xy_slot = 2*qx + qy
    xy_q = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    ph_merge = -(xy_q[:, 0:1] * ku[None, :] + xy_q[:, 1:2] * kv[None, :])
    merge_re = np.cos(ph_merge)
    merge_im = np.sin(ph_merge)
    # Split xy phases: e^{+i(ku*px + kv*py)} = conj(merge)
    split_xy_re = merge_re.copy()
    split_xy_im = -merge_im

    # 9 parent shift classes: (dx_p, dy_p) in {-1, 0, 1}^2 -> e^{-2*s - 2i(ku*dx_p +
    # kv*dy_p)}
    dp_list = [(dx_p, dy_p) for dx_p in (-1, 0, 1) for dy_p in (-1, 0, 1)]
    dp_arr = np.asarray(dp_list, dtype=np.float64)
    decay2 = np.exp(-2.0 * s_m)[None, :]
    ph_p = -2.0 * (dp_arr[:, 0:1] * ku[None, :] + dp_arr[:, 1:2] * kv[None, :])
    slab_phi_re = decay2 * np.cos(ph_p)
    slab_phi_im = decay2 * np.sin(ph_p)
    decay_one = np.exp(-s_m)

    # Target box dispatch tables
    tgt_slab0 = np.empty(n_tgt, dtype=np.int32)
    tgt_slab1 = np.empty(n_tgt, dtype=np.int32)
    tgt_has1 = np.empty(n_tgt, dtype=dt)
    tgt_use_decay0 = np.empty(n_tgt, dtype=np.int32)
    tgt_xy_id = np.empty(n_tgt, dtype=np.int32)

    for t_idx in range(n_tgt):
        pkey = (int(tgt_p[t_idx, 0]), int(tgt_p[t_idx, 1]), int(tgt_p[t_idx, 2]))
        pid = tgt_parent_map[pkey]
        px, py, pz = int(tgt_q[t_idx, 0]), int(tgt_q[t_idx, 1]), int(tgt_q[t_idx, 2])
        tgt_slab0[t_idx] = 2 * pid
        tgt_slab1[t_idx] = 2 * pid + 1
        # For +z: pz==1 uses decay0 (dd=3 from qz=0) AND gets slab1 (dd=2 from qz=1)
        # For -z: pz==0 uses decay0 (dd=3 from qz=1) AND gets slab1 (dd=2 from qz=0)
        is_far_side = (pz == 1) if sign_z > 0 else (pz == 0)
        tgt_use_decay0[t_idx] = 1 if is_far_side else 0
        tgt_has1[t_idx] = dt.type(1.0) if is_far_side else dt.type(0.0)
        tgt_xy_id[t_idx] = (px << 1) | py

    return _MergeShiftZPlan(
        n_src_slabs=n_src_slabs,
        n_tgt_slabs=n_tgt_slabs,
        src_children_dev=cla.to_device(
            queue, np.ascontiguousarray(src_children_list, dtype=np.int32)
        ),
        src_valid_dev=cla.to_device(
            queue, np.ascontiguousarray(src_valid_list, dtype=dt)
        ),
        merge_re_dev=cla.to_device(queue, np.ascontiguousarray(merge_re, dtype=dt)),
        merge_im_dev=cla.to_device(queue, np.ascontiguousarray(merge_im, dtype=dt)),
        slab_starts_dev=cla.to_device(queue, slab_starts),
        slab_sbox_dev=cla.to_device(
            queue, np.ascontiguousarray(slab_sbox_list, dtype=np.int32)
        ),
        slab_cid_dev=cla.to_device(
            queue, np.ascontiguousarray(slab_cid_list, dtype=np.int32)
        ),
        slab_phi_re_dev=cla.to_device(
            queue, np.ascontiguousarray(slab_phi_re, dtype=dt)
        ),
        slab_phi_im_dev=cla.to_device(
            queue, np.ascontiguousarray(slab_phi_im, dtype=dt)
        ),
        tgt_slab0_dev=cla.to_device(queue, tgt_slab0),
        tgt_slab1_dev=cla.to_device(queue, tgt_slab1),
        tgt_has1_dev=cla.to_device(queue, tgt_has1),
        tgt_use_decay0_dev=cla.to_device(queue, tgt_use_decay0),
        tgt_xy_id_dev=cla.to_device(queue, tgt_xy_id),
        decay_one_dev=cla.to_device(
            queue, np.ascontiguousarray(decay_one, dtype=dt)
        ),
        split_xy_re_dev=cla.to_device(
            queue, np.ascontiguousarray(split_xy_re, dtype=dt)
        ),
        split_xy_im_dev=cla.to_device(
            queue, np.ascontiguousarray(split_xy_im, dtype=dt)
        ),
    )


def _build_merge_shift_y_plan(
    queue: cl.CommandQueue,
    sign_y: int,
    src_local_coords: np.ndarray,
    tgt_local_coords: np.ndarray,
    rule: ExpM2LQuadratureRule,
    work_dtype: np.dtype[Any],
) -> _MergeShiftYPlan | None:
    """Build CGR99 1D ``x``-merged slab plan for ``+y`` or ``-y`` cone.

    In the ``±y`` local frame ``(u, v, d) = (z, x, ±y)``, ``x`` is the ``v``
    axis and is completely unconstrained across ``D_x in {-1, 0, 1}`` and
    ``p_x, q_x in {0, 1}``. Merging pairs along ``x`` yields a 4x pair
    reduction on both uniform and adaptive 2:1 trees.
    """
    n_src = int(src_local_coords.shape[0])
    n_tgt = int(tgt_local_coords.shape[0])
    if n_src == 0 or n_tgt == 0:
        return None
    _, cla = _require_pyopencl()

    dt = np.dtype(work_dtype)
    ku = rule.k_u_by_axis[1]  # z axis
    kv = rule.k_v_by_axis[1]  # x axis
    s_m = rule.s_mode_by_axis[1]

    # Source slabs keyed by (parent_x, y_coord, z_coord) merging q_x in {0, 1}
    src_slab_map: dict[tuple[int, int, int], int] = {}
    src_children_list: list[list[int]] = []
    src_valid_list: list[list[float]] = []

    for s_idx in range(n_src):
        sx, sy, sz = (
            int(src_local_coords[s_idx, 0]),
            int(src_local_coords[s_idx, 1]),
            int(src_local_coords[s_idx, 2]),
        )
        key = (sx >> 1, sy, sz)
        sl = src_slab_map.get(key)
        if sl is None:
            sl = len(src_children_list)
            src_slab_map[key] = sl
            src_children_list.append([0, 0])
            src_valid_list.append([0.0, 0.0])
        qx = sx & 1
        src_children_list[sl][qx] = s_idx
        src_valid_list[sl][qx] = 1.0

    # Target slabs keyed by (parent_x, y_coord, z_coord)
    tgt_slab_map: dict[tuple[int, int, int], int] = {}
    tgt_slab_keys: list[tuple[int, int, int]] = []
    tgt_slab_of_box = np.empty(n_tgt, dtype=np.int32)
    tgt_x_id = np.empty(n_tgt, dtype=np.int32)
    for t_idx in range(n_tgt):
        tx, ty, tz = (
            int(tgt_local_coords[t_idx, 0]),
            int(tgt_local_coords[t_idx, 1]),
            int(tgt_local_coords[t_idx, 2]),
        )
        key = (tx >> 1, ty, tz)
        sl = tgt_slab_map.get(key)
        if sl is None:
            sl = len(tgt_slab_keys)
            tgt_slab_map[key] = sl
            tgt_slab_keys.append(key)
        tgt_slab_of_box[t_idx] = sl
        tgt_x_id[t_idx] = tx & 1

    n_src_slabs = len(src_children_list)
    n_tgt_slabs = len(tgt_slab_keys)

    # Canonical 18 slab shift classes: (du in {-1,0,1}, dx_p in {-1,0,1}, dd in
    # {2,3})
    # Shift = e^{-dd*s + i(du*ku - 2*dx_p*kv)}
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

    slab_starts = np.zeros(n_tgt_slabs + 1, dtype=np.int32)
    slab_sbox_list: list[int] = []
    slab_cid_list: list[int] = []

    for tsl, (ix_p, ty, tz) in enumerate(tgt_slab_keys):
        iy_p = ty >> 1
        iz_p = tz >> 1
        # Source parent must be a colleague of (ix_p, iy_p, iz_p):
        # J_y = iy_p - sign_y, |sy - ty| >= 2, |sz - tz| <= 1, and |J_z - iz_p| <= 1!
        jy_p = iy_p - sign_y
        cnt = 0
        for sy in (2 * jy_p, 2 * jy_p + 1):
            dd = sign_y * (ty - sy)
            if dd < 2 or dd > 3:
                continue
            for du in (-1, 0, 1):
                sz = tz - du
                if abs((sz >> 1) - iz_p) > 1:
                    continue
                for dx_p in (-1, 0, 1):
                    src_sl = src_slab_map.get((ix_p + dx_p, sy, sz))
                    if src_sl is not None:
                        slab_sbox_list.append(src_sl)
                        slab_cid_list.append(cid_table[(du, dx_p, dd)])
                        cnt += 1
        slab_starts[tsl + 1] = slab_starts[tsl] + cnt

    if not slab_sbox_list:
        return None

    merge_re = np.vstack([np.ones_like(kv), np.cos(-kv)])
    merge_im = np.vstack([np.zeros_like(kv), np.sin(-kv)])
    split_re = merge_re.copy()
    split_im = -merge_im

    return _MergeShiftYPlan(
        n_src_slabs=n_src_slabs,
        n_tgt_slabs=n_tgt_slabs,
        src_children_dev=cla.to_device(
            queue, np.ascontiguousarray(src_children_list, dtype=np.int32)
        ),
        src_valid_dev=cla.to_device(
            queue, np.ascontiguousarray(src_valid_list, dtype=dt)
        ),
        merge_re_dev=cla.to_device(queue, np.ascontiguousarray(merge_re, dtype=dt)),
        merge_im_dev=cla.to_device(queue, np.ascontiguousarray(merge_im, dtype=dt)),
        slab_starts_dev=cla.to_device(queue, slab_starts),
        slab_sbox_dev=cla.to_device(
            queue, np.ascontiguousarray(slab_sbox_list, dtype=np.int32)
        ),
        slab_cid_dev=cla.to_device(
            queue, np.ascontiguousarray(slab_cid_list, dtype=np.int32)
        ),
        slab_phi_re_dev=cla.to_device(
            queue, np.ascontiguousarray(phi_re_list, dtype=dt)
        ),
        slab_phi_im_dev=cla.to_device(
            queue, np.ascontiguousarray(phi_im_list, dtype=dt)
        ),
        tgt_slab_dev=cla.to_device(queue, tgt_slab_of_box),
        tgt_x_id_dev=cla.to_device(queue, tgt_x_id),
        split_x_re_dev=cla.to_device(
            queue, np.ascontiguousarray(split_re, dtype=dt)
        ),
        split_x_im_dev=cla.to_device(
            queue, np.ascontiguousarray(split_im, dtype=dt)
        ),
    )


def _build_level_m2l_plan(
    queue: cl.CommandQueue,
    level: int,
    geom: NativeTreeGeometry,
    plan: TraversalPlan,
    level_start_box_nrs: np.ndarray,
    totp_lev_boxes: np.ndarray,
    ops: _LevelM2LDeviceOps,
    work_dtype: np.dtype[Any],
    *,
    use_merge_shift: bool,
) -> _LevelM2LPlan:
    """Build cached 6-cone List-2 CSR and CGR99 merge-shift plans for *level*."""
    _, cla = _require_pyopencl()
    b_start = int(level_start_box_nrs[level])
    b_stop = int(level_start_box_nrs[level + 1])
    n_lev = b_stop - b_start

    # Query List-2 pairs for this level directly from Wave-9c TraversalPlan!
    if plan.resolved_mode == "explicit_csr" and plan.explicit_csr is not None:
        ec = plan.explicit_csr
        all_t = ec.list2_targets
        mask_lv = geom.box_levels[all_t] == level
        t_rows = np.flatnonzero(mask_lv)
        if t_rows.size > 0:
            t_list: list[np.ndarray] = []
            s_list: list[np.ndarray] = []
            for r in t_rows:
                p0, p1 = int(ec.list2_starts[r]), int(ec.list2_starts[r + 1])
                if p1 > p0:
                    t_list.append(np.full(p1 - p0, all_t[r], dtype=np.int32))
                    s_list.append(ec.list2_lists[p0:p1].astype(np.int32, copy=False))
            if t_list:
                t_lev = np.concatenate(t_list)
                s_lev = np.concatenate(s_list)
            else:
                t_lev = np.empty(0, dtype=np.int32)
                s_lev = np.empty(0, dtype=np.int32)
        else:
            t_lev = np.empty(0, dtype=np.int32)
            s_lev = np.empty(0, dtype=np.int32)
    elif plan.resolved_mode == "implicit_morton":
        t_lev, s_lev = plan._query_list2_morton_for_boxes(totp_lev_boxes, queue=None)
    else:
        all_t2, all_s2 = plan.query_list2_pairs(queue=None)
        m = geom.box_levels[all_t2] == level
        t_lev = all_t2[m]
        s_lev = all_s2[m]

    _, cone_lut, cid_lut = canonical_list2_cone_tables()
    coords = geom.box_coords
    lev_coords = coords[b_start:b_stop]

    if t_lev.size > 0:
        diff = coords[t_lev] - coords[s_lev]
        packed = ((diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)) * 7 + (diff[:, 2] + 3)
        pair_cones = cone_lut[packed]
        pair_cids = cid_lut[packed]
        t_local = (t_lev - b_start).astype(np.int32, copy=False)
        s_local = (s_lev - b_start).astype(np.int32, copy=False)
    else:
        pair_cones = np.empty(0, dtype=np.int32)
        pair_cids = np.empty(0, dtype=np.int32)
        t_local = np.empty(0, dtype=np.int32)
        s_local = np.empty(0, dtype=np.int32)

    direct_cones: list[_DirectConeCSR] = []
    for cone_id in range(6):
        cmask = pair_cones == cone_id
        if not np.any(cmask):
            st_d = cla.to_device(queue, np.zeros(n_lev + 1, dtype=np.int32))
            empty_i32 = cla.to_device(queue, np.empty(0, dtype=np.int32))
            direct_cones.append(_DirectConeCSR(st_d, empty_i32, empty_i32, 0))
            continue
        ct = t_local[cmask]
        cs = s_local[cmask]
        cc = pair_cids[cmask]
        order = np.argsort(ct, kind="stable")
        ct_s = ct[order]
        cs_s = np.ascontiguousarray(cs[order], dtype=np.int32)
        cc_s = np.ascontiguousarray(cc[order], dtype=np.int32)
        cnts = np.bincount(ct_s, minlength=n_lev)
        starts = np.zeros(n_lev + 1, dtype=np.int32)
        np.cumsum(cnts, out=starts[1:])
        direct_cones.append(
            _DirectConeCSR(
                starts_dev=cla.to_device(queue, starts),
                sbox_dev=cla.to_device(queue, cs_s),
                cid_dev=cla.to_device(queue, cc_s),
                n_pairs=int(cs_s.size),
            )
        )

    merge_z_pos = merge_z_neg = None
    merge_y_pos = merge_y_neg = None
    if use_merge_shift and t_lev.size > 0 and n_lev >= 16:
        merge_z_pos = _build_merge_shift_z_plan(
            queue, +1, lev_coords, lev_coords, ops.rule, work_dtype
        )
        merge_z_neg = _build_merge_shift_z_plan(
            queue, -1, lev_coords, lev_coords, ops.rule, work_dtype
        )
        merge_y_pos = _build_merge_shift_y_plan(
            queue, +1, lev_coords, lev_coords, ops.rule, work_dtype
        )
        merge_y_neg = _build_merge_shift_y_plan(
            queue, -1, lev_coords, lev_coords, ops.rule, work_dtype
        )

    return _LevelM2LPlan(
        level=level,
        n_src_lev=n_lev,
        n_tgt_lev=n_lev,
        src_lev_start=b_start,
        tgt_lev_start=b_start,
        ops=ops,
        direct_cones=tuple(direct_cones),
        merge_z_pos=merge_z_pos,
        merge_z_neg=merge_z_neg,
        merge_y_pos=merge_y_pos,
        merge_y_neg=merge_y_neg,
        n_total_pairs=int(t_lev.size),
    )


# }}}


# {{{ Configuration & Wave-9d B3 Orbit-Resident PDE-Conforming Leaf Engine


@dataclass(frozen=True)
class ExpM2LConfig:
    """Configuration for :class:`ExpM2LFarFieldEngine`.

    Parameters
    ----------
    tol:
        Target relative far-field accuracy in ``(0, 0.1]`` (default ``1e-9``).
    order:
        Optional explicit spherical-harmonic expansion order :math:`p`. When
        ``None``, selected automatically via :func:`select_exp_m2l_order`.
    precision:
        Precision tier: ``"auto"``, ``"fp64"``, ``"fp32"``, or
        ``"fp16_mixed"`` (per-box rescaled IEEE-754 binary16 E2E storage with
        FP32 accumulation).
    precision_policy:
        Optional :class:`~volumential._runtime.precision.PrecisionPolicy`.
    transform:
        Loopty schedule target: ``"auto"``, ``"cpu"``, or ``"gpu"``.
    use_merge_shift:
        Enable Cheng--Greengard--Rokhlin (1999) parent-level merge-and-shift
        on ``±z`` (2D merge) and ``±y`` (1D merge) cones (default ``True``).
    pde_conforming:
        Wave-9d PDE-conforming List 1 acceleration config: ``"auto"``,
        ``bool``,
        :class:`~volumential.fmm.pde_conforming.config.PDEConformingConfig`,
        or ``dict``.
    traversal_mode:
        Wave-9c native traversal strategy: ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``.
    list4_upsampling:
        List-4 source upsampling factor (``None`` uses default ``1.5``). It has
        no effect where ``unequal_lists`` takes plane waves, also by ``"auto"``.
    kernel_type:
        Kernel family: ``"laplace"`` or ``"yukawa"``.
    kappa:
        Yukawa screening parameter :math:`\\kappa \\ge 0` (must be ``> 0``
        when ``kernel_type == "yukawa"``).
    backend : str
        CPU execution backend: ``"opencl"`` (default) or ``"loopty-c"``
        (compiled Native-C AVX-512 OpenMP kernels running directly on host
        NumPy arrays with zero PyOpenCL / PoCL dispatch overhead).
    use_native_c:
        Convenience boolean selecting ``backend="loopty-c"`` when ``backend``
        is left at its default.
    m2m_mode:
        M2M / L2L translation algorithm: ``"auto"`` (selects :math:`O(p^3)`
        4-diagonal ``"rotate_shift_rotate"`` for :math:`p \\ge 10` and
        :math:`O(p^4)` 8x Walsh--Hadamard ``"dense_wh"`` at lower orders),
        ``"dense_wh"``, or ``"rotate_shift_rotate"``.
    unequal_lists:
        How List 3 and List 4 are done: ``"planewave"`` (through plane waves,
        for Laplace only, see :mod:`volumential.fmm.unequal_waves`),
        ``"symmetric"`` (one matrix per symmetry class of box positions, see
        :mod:`volumential.fmm.unequal_lists`), ``"stored"`` (one matrix per box
        position), or ``"auto"``. With ``backend="loopty-c"``, ``"auto"`` takes
        plane waves for Laplace from ``quad_order=8`` on, if they need few
        enough operations, and else ``"symmetric"``. With OpenCL it takes
        ``"stored"``.
    """

    tol: float = 1e-9
    order: int | None = None
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    transform: str = "auto"
    use_merge_shift: bool = True
    pde_conforming: bool | str | PDEConformingConfig | dict | None = "auto"
    traversal_mode: str = "auto"
    list4_upsampling: float | None = None
    kernel_type: str = "laplace"
    kappa: float = 0.0
    backend: CPUBackend = "opencl"
    use_native_c: bool = False
    m2m_mode: str = "auto"
    unequal_lists: str = "auto"

    @property
    def effective_backend(self) -> CPUBackend:
        """Resolved CPU execution backend (``'opencl'`` or ``'loopty-c'``)."""
        if self.backend == "loopty-c" or self.use_native_c:
            return "loopty-c"
        return "opencl"

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        tol_f = float(self.tol)
        if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if self.order is not None and int(self.order) < 2:
            raise ValueError(f"order must be >= 2, got {self.order!r}")
        if self.transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={self.transform!r}; "
                "expected 'auto', 'cpu', or 'gpu'"
            )
        if self.kernel_type not in ("laplace", "yukawa"):
            raise ValueError(
                f"unknown kernel_type={self.kernel_type!r}; "
                "expected 'laplace' or 'yukawa'"
            )
        kap = float(self.kappa)
        if not math.isfinite(kap) or kap < 0.0:
            raise ValueError(f"kappa must be finite and >= 0, got {self.kappa!r}")
        if self.kernel_type == "yukawa" and kap == 0.0:
            raise ValueError("kernel_type='yukawa' requires kappa > 0")
        if self.m2m_mode not in ("auto", "dense_wh", "rotate_shift_rotate"):
            raise ValueError(
                f"unknown m2m_mode={self.m2m_mode!r}; "
                "expected 'auto', 'dense_wh', or 'rotate_shift_rotate'"
            )
        check_unequal_lists_route(self.unequal_lists)
        if not isinstance(self.use_native_c, bool):
            raise TypeError(
                "use_native_c must be a bool, "
                f"got {type(self.use_native_c).__name__}"
            )
        resolved = normalize_cpu_backend(
            None
            if (self.use_native_c and self.backend == "opencl")
            else self.backend,
            use_native_c=self.use_native_c,
        )
        object.__setattr__(self, "backend", resolved)
        if resolved == "loopty-c" and not native_c_available():
            raise NativeCUnavailableError(
                "ExpM2LConfig(backend='loopty-c') requires a working C99 "
                "compiler; install gcc/clang or use backend='opencl'."
            )


class _HostTimingFuture:
    """Zero-OpenCL wall-time future compatible with :class:`TimingRecorder`."""

    def __init__(self, elapsed_s: float) -> None:
        """Record elapsed host wall time in seconds."""
        self._elapsed_s = float(elapsed_s)

    def __call__(self) -> float:
        """Return recorded wall time in seconds."""
        return self._elapsed_s
