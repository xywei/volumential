# SPDX-License-Identifier: MIT
"""Dataclass plans, device-operator containers, and separable offset LUT encoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential.fmm.taylor_m2l.legendre_basis import LegendreBesselExpOperators
from volumential.fmm.taylor_m2l.operators import (
    MonomialExpOperators,
    SVDOperators,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None


@dataclass
class DirectConeCSR:
    """Direct per-cone CSR List-2 cousin interaction list for one level."""

    n_pairs: int
    pair_sbox_rows: Rows | None
    pair_cid_rows: Rows | None


@dataclass
class MergeShiftZPlan:
    """CGR99 2D parent-level merge-and-shift plan for ``+z`` or ``-z``."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children_dev: cla.Array
    src_valid_dev: cla.Array
    merge_re_dev: cla.Array
    merge_im_dev: cla.Array
    slab_sbox_rows: Rows
    slab_cid_rows: Rows
    slab_du_abs_dev: cla.Array
    slab_du_sgn_dev: cla.Array
    slab_dv_abs_dev: cla.Array
    slab_dv_sgn_dev: cla.Array
    slab_dd3_dev: cla.Array
    tgt_slab0_dev: cla.Array
    tgt_slab1_dev: cla.Array
    tgt_has1_dev: cla.Array
    tgt_use_decay0_dev: cla.Array
    tgt_xy_id_dev: cla.Array
    decay_one_dev: cla.Array
    split_xy_re_dev: cla.Array
    split_xy_im_dev: cla.Array


@dataclass
class MergeShiftYPlan:
    """CGR99 1D parent-level merge-and-shift plan for ``+y`` or ``-y``."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children_dev: cla.Array
    src_valid_dev: cla.Array
    merge_re_dev: cla.Array
    merge_im_dev: cla.Array
    slab_sbox_rows: Rows
    slab_cid_rows: Rows
    slab_du_abs_dev: cla.Array
    slab_du_sgn_dev: cla.Array
    slab_dv_abs_dev: cla.Array
    slab_dv_sgn_dev: cla.Array
    slab_dd3_dev: cla.Array
    tgt_slab_dev: cla.Array
    tgt_x_id_dev: cla.Array
    split_x_re_dev: cla.Array
    split_x_im_dev: cla.Array


@dataclass
class MonomialLevelDeviceOps:
    """Device-resident compact ``monomial_exp`` tables for one tree level."""

    ops: MonomialExpOperators
    work_dtype: np.dtype[Any]
    c2f_val_dev: cla.Array
    c2f_col_dev: cla.Array
    f2c_val_dev: cla.Array
    f2c_col_dev: cla.Array
    lam_pows_dev: cla.Array
    s_rho_dev: cla.Array
    ch_bits_lsb_dev: cla.Array
    m_bits_lsb_dev: cla.Array
    r_valid_m_dev: cla.Array
    even_m_rev_dev: cla.Array
    odd_m_rev_dev: cla.Array
    zero_m_dev: cla.Array
    zero_mode_dev: cla.Array
    # Per axis (length dim)
    ring_of_mode_dev: tuple[cla.Array, ...]
    ring_mode_rev_idx_dev: tuple[cla.Array, ...]
    ring_valid_dev: tuple[cla.Array, ...]
    jm_ring_dev: cla.Array
    jm_is_odd_dev: cla.Array
    e2t_reinsch_coeff_dev: tuple[cla.Array, ...]
    e2t_reinsch_sgn_dev: tuple[cla.Array, ...]
    e2t_cos_out_scale_dev: tuple[cla.Array, ...]
    e2t_sin_out_scale_dev: tuple[cla.Array, ...]
    cos_phi_dev: tuple[cla.Array, ...]
    sin_phi_dev: tuple[cla.Array, ...]
    c2_mode_dev: tuple[cla.Array, ...]
    s2_mode_dev: tuple[cla.Array, ...]
    sgn2_mode_dev: tuple[cla.Array, ...]
    coef2_mode_dev: tuple[cla.Array, ...]
    f_dd_pow_dev: tuple[cla.Array, ...]
    dec_pow_dev: tuple[cla.Array, ...]
    u_re_pow_dev: tuple[cla.Array, ...]
    u_im_pow_dev: tuple[cla.Array, ...]
    v_re_pow_dev: tuple[cla.Array, ...]
    v_im_pow_dev: tuple[cla.Array, ...]
    # Per cone (2*dim cones) tiny offset-sign LUTs
    cid_du_abs_dev: tuple[cla.Array, ...]
    cid_du_sgn_dev: tuple[cla.Array, ...]
    cid_dv_abs_dev: tuple[cla.Array, ...]
    cid_dv_sgn_dev: tuple[cla.Array, ...]
    cid_dd3_dev: tuple[cla.Array, ...]
    # Packed sparse Cartesian axis swaps
    swap_z2y_val_dev: cla.Array
    swap_z2y_col_dev: cla.Array
    swap_z2x_val_dev: cla.Array
    swap_z2x_col_dev: cla.Array
    swap_y2z_t_val_dev: cla.Array
    swap_y2z_t_col_dev: cla.Array
    swap_x2z_t_val_dev: cla.Array
    swap_x2z_t_col_dev: cla.Array
    # Optional symbolic differential-operator lifting bundle
    lifting_ops: Any = None
    helmholtz_prop: Any | None = None


@dataclass
class BesselLevelDeviceOps:
    """Device-resident Spherical Bessel ``legendre`` M2L tables for one level."""

    ops: LegendreBesselExpOperators
    work_dtype: np.dtype[Any]
    w_ev0_dev: cla.Array
    w_od0_dev: cla.Array
    w_ev1_dev: cla.Array | None
    w_od1_dev: cla.Array | None
    idx_ev_dev: cla.Array
    idx_od_dev: cla.Array
    e2t_w0_dev: cla.Array
    e2t_w1_dev: cla.Array | None
    e2t_cs_dev: cla.Array
    e2t_m_dev: cla.Array
    e2t_pz_sgn_dev: cla.Array
    even_m_rev_dev: cla.Array
    odd_m_rev_dev: cla.Array
    zero_m_dev: cla.Array
    zero_mode_dev: cla.Array
    # Per axis (length dim)
    ring_of_mode_dev: tuple[cla.Array, ...]
    ring_mode_rev_idx_dev: tuple[cla.Array, ...]
    ring_valid_dev: tuple[cla.Array, ...]
    jm_ring_dev: cla.Array
    jm_is_odd_dev: cla.Array
    e2t_reinsch_coeff_dev: tuple[cla.Array, ...]
    e2t_reinsch_sgn_dev: tuple[cla.Array, ...]
    e2t_cos_out_scale_dev: tuple[cla.Array, ...]
    e2t_sin_out_scale_dev: tuple[cla.Array, ...]
    cos_phi_dev: tuple[cla.Array, ...]
    sin_phi_dev: tuple[cla.Array, ...]
    c2_mode_dev: tuple[cla.Array, ...]
    s2_mode_dev: tuple[cla.Array, ...]
    sgn2_mode_dev: tuple[cla.Array, ...]
    coef2_mode_dev: tuple[cla.Array, ...]
    f_dd_pow_dev: tuple[cla.Array, ...]
    dec_pow_dev: tuple[cla.Array, ...]
    u_re_pow_dev: tuple[cla.Array, ...]
    u_im_pow_dev: tuple[cla.Array, ...]
    v_re_pow_dev: tuple[cla.Array, ...]
    v_im_pow_dev: tuple[cla.Array, ...]
    # Per cone (2*dim cones) tiny offset-sign LUTs
    cid_du_abs_dev: tuple[cla.Array, ...]
    cid_du_sgn_dev: tuple[cla.Array, ...]
    cid_dv_abs_dev: tuple[cla.Array, ...]
    cid_dv_sgn_dev: tuple[cla.Array, ...]
    cid_dd3_dev: tuple[cla.Array, ...]
    # Packed sparse per-axis pre/post transforms (fused with L_z when enabled)
    pre_val_dev_by_axis: tuple[cla.Array | None, ...]
    pre_col_dev_by_axis: tuple[cla.Array | None, ...]
    post_val_dev_by_axis: tuple[cla.Array | None, ...]
    post_col_dev_by_axis: tuple[cla.Array | None, ...]


@dataclass
class SVDConePairDeviceOps:
    """Device-resident SVD operators for one axis pair (real or split-complex)."""

    rank: int
    # Forward projection V^H (shape (n_modes, rank)) for +d and -d cones
    v_h_pos_re: cla.Array
    v_h_pos_im: cla.Array | None
    v_h_neg_re: cla.Array
    v_h_neg_im: cla.Array | None
    # Lift U^T (shape (rank, n_modes)) for +d and -d cones
    u_t_pos_re: cla.Array
    u_t_pos_im: cla.Array | None
    u_t_neg_re: cla.Array
    u_t_neg_im: cla.Array | None
    # 32 transposed quadrant cores (32, rank, rank)
    c_quad_t_re: cla.Array
    c_quad_t_im: cla.Array | None
    # Reflection sign masks (rank,)
    u_sx_dev: cla.Array
    u_sy_dev: cla.Array
    v_sx_dev: cla.Array
    v_sy_dev: cla.Array


@dataclass
class SVDLevelDeviceOps:
    """Device-resident :math:`2d`-cone SVD operators for one tree level."""

    ops: SVDOperators
    work_dtype: np.dtype[Any]
    extent_scale: float
    cone_pair_dev: tuple[SVDConePairDeviceOps, ...]
    # Per cone (2*dim cones) quadrant mapping LUTs
    cid_qid_dev: tuple[cla.Array, ...]
    cid_fx_dev: tuple[cla.Array, ...]
    cid_fy_dev: tuple[cla.Array, ...]
    # Packed sparse Cartesian axis swaps
    swap_z2y_val_dev: cla.Array
    swap_z2y_col_dev: cla.Array
    swap_z2x_val_dev: cla.Array
    swap_z2x_col_dev: cla.Array
    swap_y2z_t_val_dev: cla.Array
    swap_y2z_t_col_dev: cla.Array
    swap_x2z_t_val_dev: cla.Array
    swap_x2z_t_col_dev: cla.Array
    # Optional symbolic differential-operator lifting bundle
    lifting_ops: Any = None


@dataclass
class LevelM2LPlan:
    """Complete per-level :math:`2d`-cone M2L plan (supports ``monomial_exp``,
    Legendre ``bessel``, and ``svd``).
    """

    level: int
    n_src_lev: int
    n_tgt_lev: int
    has_work: bool
    monomial_ops: MonomialLevelDeviceOps | None
    svd_ops: SVDLevelDeviceOps | None
    direct_cones: tuple[DirectConeCSR, ...]
    all_cousins_sbox_rows: Rows | None
    merge_z: tuple[MergeShiftZPlan | None, MergeShiftZPlan | None]
    merge_y: tuple[MergeShiftYPlan | None, MergeShiftYPlan | None]
    bessel_ops: BesselLevelDeviceOps | None = None


@dataclass
class LevelHierarchyPlan:
    """Cached :math:`2^d` Walsh--Hadamard octant butterfly M2M/L2L plan for one
    parent level (supports both uniform and per-level adaptive orders)."""

    parent_level: int
    child_level: int
    n_parents: int
    n_active_children: int
    child_ids_dev: cla.Array
    child_valid_dev: cla.Array
    parent_local_ids_dev: cla.Array
    active_child_parent_dev: cla.Array
    active_child_oct_dev: cla.Array
    active_child_dst_dev: cla.Array
    t_m2m_dev: cla.Array
    t_l2l_val_dev: cla.Array
    t_l2l_row_dev: cla.Array
    par_xor_dev: cla.Array | None = None
    use_general_m2m: bool = False
    t_m2m_by_oct_host: np.ndarray | None = None
    t_l2l_by_oct_host: np.ndarray | None = None
    oct_parent_locs_host: tuple[np.ndarray, ...] | None = None
    oct_child_locs_host: tuple[np.ndarray, ...] | None = None
    use_rsr_m2m: bool = False
    rsr_ops: Any = None


@dataclass
class List34LevelPlan:
    """Canonical 2:1 adaptive List-3 M2P or List-4 P2L CSR plan for one level."""

    n_tgt_boxes: int
    n_pairs: int
    case_mats_t_re_dev: cla.Array
    case_mats_t_im_dev: cla.Array | None
    pair_sbox_rows: Rows
    pair_case_rows: Rows
    pair_scale_rows: Rows
    dst_idx_dev: cla.Array
    box_gidx_dev: cla.Array | None = None


@dataclass
class List4DevicePlan:
    """Cached device-CSR plan for 2:1 adaptive List-4 P2L across all target
    levels."""

    n_src_boxes: int
    n_cases: int
    src_gidx_dev: cla.Array
    case_mats_t_re_dev: cla.Array
    case_mats_t_im_dev: cla.Array | None
    level_plans: tuple[tuple[int, List34LevelPlan], ...]


def _encode_sep_offset_luts(
    queue: cl.CommandQueue, offs: np.ndarray, dt: np.dtype[Any]
) -> tuple[cla.Array, cla.Array, cla.Array, cla.Array, cla.Array]:
    """Encode 1D/2D/3D local cone integer offsets into separable step-power LUTs."""
    d = int(offs.shape[1])
    n_c = int(offs.shape[0])
    if d == 3:
        du = offs[:, 0]
        dv = offs[:, 1]
        dd = offs[:, 2]
        du_abs = np.abs(du).astype(np.int32)
        du_sgn = np.where(du < 0, -1.0, 1.0).astype(dt)
        dv_abs = np.abs(dv).astype(np.int32)
        dv_sgn = np.where(dv < 0, -1.0, 1.0).astype(dt)
    elif d == 2:
        du = offs[:, 0]
        dd = offs[:, 1]
        du_abs = np.abs(du).astype(np.int32)
        du_sgn = np.where(du < 0, -1.0, 1.0).astype(dt)
        dv_abs = np.zeros(n_c, dtype=np.int32)
        dv_sgn = np.ones(n_c, dtype=dt)
    else:
        dd = offs[:, 0]
        du_abs = np.zeros(n_c, dtype=np.int32)
        du_sgn = np.ones(n_c, dtype=dt)
        dv_abs = np.zeros(n_c, dtype=np.int32)
        dv_sgn = np.ones(n_c, dtype=dt)
    dd3 = (dd == 3).astype(np.int32)
    return (
        cla.to_device(queue, np.ascontiguousarray(du_abs)),
        cla.to_device(queue, np.ascontiguousarray(du_sgn)),
        cla.to_device(queue, np.ascontiguousarray(dv_abs)),
        cla.to_device(queue, np.ascontiguousarray(dv_sgn)),
        cla.to_device(queue, np.ascontiguousarray(dd3)),
    )
