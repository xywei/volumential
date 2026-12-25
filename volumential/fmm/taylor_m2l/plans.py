# SPDX-License-Identifier: MIT
"""Device operator uploads, 6-cone CSR/merge-shift plans, and hierarchy plans."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.traversal import NativeTreeGeometry, TraversalPlan
from volumential.fmm.taylor_m2l.basis import ParsedTaylorKernel
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBesselExpOperators,
    build_legendre_bessel_exp_operators,
    build_legendre_svd_operators,
)
from volumential.fmm.taylor_m2l.operators import (
    MonomialExpOperators,
    SVDOperators,
    TaylorQuadratureRule,
    build_monomial_exp_operators,
    build_svd_operators,
    canonical_list2_cone_tables,
)
from volumential.fmm.taylor_m2l.rsr_m2m import (
    build_so3_bessel_exp_operators,
    build_so3_svd_operators,
)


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


def upload_monomial_level_ops(
    queue: cl.CommandQueue,
    order: int,
    kind: str,
    box_extent: float,
    kappa: float,
    tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], MonomialLevelDeviceOps],
    *,
    dim: int = 3,
    lifting_spec: Any = None,
) -> MonomialLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident ``monomial_exp`` tables."""
    d = int(dim)
    dt = np.dtype(work_dtype)
    b_key = float(f"{float(box_extent):.12g}")
    key = (
        d,
        int(order),
        kind,
        b_key,
        float(kappa),
        float(tol),
        dt.str,
        lifting_spec,
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    ops = build_monomial_exp_operators(
        order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa, dim=d
    )
    rule = ops.rule
    p = ops.basis.order
    n_m = ops.n_m
    n_rad = ops.n_rad_slots
    if p > 31:
        raise ValueError(
            f"monomial_exp radial binary powers support order <= 31, got {p}"
        )

    lam_f64 = np.asarray(ops.lam_rho, dtype=np.float64)
    lam_pows = np.ones((5, rule.n_lam), dtype=np.float64)
    for kb in range(5):
        pwr = 1 << kb
        if (d == 3 and (pwr <= p or kb <= 1)) or (d < 3 and kb <= 1):
            lam_pows[kb, :] = lam_f64**pwr
    m_arr = np.arange(n_m, dtype=np.int32)
    ch_m_arr = np.concatenate([m_arr, m_arr])
    n_ch_p = 2 * n_m
    ch_bits_lsb = np.empty((5, n_ch_p), dtype=np.int32)
    m_bits_lsb = np.empty((5, n_m), dtype=np.int32)
    for kb in range(5):
        ch_bits_lsb[kb, :] = (ch_m_arr >> kb) & 1
        m_bits_lsb[kb, :] = (m_arr >> kb) & 1
    r_arr = np.arange(n_rad, dtype=np.int32)[:, None]
    if d == 3:
        r_valid_m = np.where((m_arr[None, :] + 2 * r_arr) <= p, 1.0, 0.0).astype(dt)
        even_m_rev = np.asarray(list(range((p // 2) * 2, 0, -2)), dtype=np.int32)
        odd_m_rev = np.asarray(
            list(range(((p - 1) // 2) * 2 + 1, 0, -2)), dtype=np.int32
        )
    else:
        r_valid_m = np.where(
            (m_arr[None, :] < 2) & ((m_arr[None, :] + 2 * r_arr) <= p), 1.0, 0.0
        ).astype(dt)
        even_m_rev = np.asarray([2], dtype=np.int32)
        odd_m_rev = np.asarray([1], dtype=np.int32)
    zero_m = np.asarray([0], dtype=np.int32)
    zero_mode = np.asarray([0], dtype=np.int32)

    ring_of_devs: list[cla.Array] = []
    ring_rev_idx_devs: list[cla.Array] = []
    ring_valid_devs: list[cla.Array] = []
    e2t_rc_devs: list[cla.Array] = []
    e2t_rs_devs: list[cla.Array] = []
    e2t_cs_devs: list[cla.Array] = []
    e2t_ss_devs: list[cla.Array] = []
    cos_phi_devs: list[cla.Array] = []
    sin_phi_devs: list[cla.Array] = []
    c2_mode_devs: list[cla.Array] = []
    s2_mode_devs: list[cla.Array] = []
    sgn2_mode_devs: list[cla.Array] = []
    coef2_mode_devs: list[cla.Array] = []
    f_dd_devs: list[cla.Array] = []
    dec_devs: list[cla.Array] = []
    u_re_devs: list[cla.Array] = []
    u_im_devs: list[cla.Array] = []
    v_re_devs: list[cla.Array] = []
    v_im_devs: list[cla.Array] = []

    m_f = m_arr.astype(np.float64)
    jm_ring_np = np.repeat(np.arange(rule.n_lam, dtype=np.int32), n_m)
    jm_is_odd_np = np.tile((m_arr & 1).astype(np.int32), rule.n_lam)

    for ax in range(d):
        ring_of_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rule.ring_of_mode_by_axis[ax]))
        )
        starts = rule.ring_starts_by_axis[ax]
        h_arr = rule.ring_counts_by_axis[ax]
        c1_ax = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
        s1_ax = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
        c2_ax = c1_ax * c1_ax - s1_ax * s1_ax
        s2_ax = 2.0 * s1_ax * c1_ax
        pos2_ax = c2_ax >= 0.0
        sgn2_ax = np.where(pos2_ax, 1.0, -1.0)
        coef2_ax = np.where(pos2_ax, -4.0 * s1_ax * s1_ax, 4.0 * c1_ax * c1_ax)
        cos_phi_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c1_ax, dtype=dt))
        )
        sin_phi_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s1_ax, dtype=dt))
        )
        c2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c2_ax, dtype=dt))
        )
        s2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s2_ax, dtype=dt))
        )
        sgn2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(sgn2_ax, dtype=dt))
        )
        coef2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(coef2_ax, dtype=dt))
        )

        r_coeff = np.empty((rule.n_lam, n_m), dtype=np.float64)
        r_sgn = np.empty((rule.n_lam, n_m), dtype=np.float64)
        c_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        s_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        if d < 3:
            rev_dense = np.arange(rule.n_lam, dtype=np.int32)[:, None]
            val_dense = np.ones((rule.n_lam, 1), dtype=dt)
            r_coeff.fill(0.0)
            r_sgn.fill(1.0)
            c_sc[:, 0] = rule.rad_weights
            c_sc[:, 1] = rule.rad_weights
            c_sc[:, 2] = 0.0
            s_sc.fill(0.0)
        else:
            n_rmax_ax = int(np.max(h_arr))
            rev_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=np.int32)
            val_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=dt)
            for k_ring in range(rule.n_lam):
                s0 = int(starts[k_ring])
                s1 = int(starts[k_ring + 1])
                hk = s1 - s0
                pad = n_rmax_ax - hk
                rev_dense[k_ring, :pad] = s0
                rev_dense[k_ring, pad:] = np.arange(
                    s1 - 1, s0 - 1, -1, dtype=np.int32
                )
                val_dense[k_ring, pad:] = dt.type(1.0)
                h_k = float(h_arr[k_ring])
                dphi = math.pi / h_k
                phi0 = 0.5 * dphi
                alpha = m_f * phi0
                beta = m_f * dphi
                cb = np.cos(beta)
                ca = np.cos(alpha)
                sa = np.sin(alpha)
                pos = cb >= 0.0
                r_sgn[k_ring] = np.where(pos, 1.0, -1.0)
                r_coeff[k_ring] = np.where(pos, -4.0 * sa * sa, 4.0 * ca * ca)
                w_sc = float(rule.rad_weights[k_ring]) / h_k
                c_sc[k_ring] = w_sc * ca
                s_sc[k_ring] = w_sc * sa

        ring_rev_idx_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rev_dense))
        )
        ring_valid_devs.append(cla.to_device(queue, np.ascontiguousarray(val_dense)))
        e2t_rc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_coeff.ravel(), dtype=dt))
        )
        e2t_rs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_sgn.ravel(), dtype=dt))
        )
        e2t_cs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c_sc.ravel(), dtype=dt))
        )
        e2t_ss_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s_sc.ravel(), dtype=dt))
        )
        lm = rule.lam_mode_by_axis[ax]
        f_dd = np.vstack([1.0 + 2.0 * lm, 1.0 + 3.0 * lm]).astype(dt)
        f_dd_devs.append(cla.to_device(queue, np.ascontiguousarray(f_dd)))
        d1 = rule.d1_step_by_axis[ax]
        dec_p = np.vstack([d1 * d1, d1 * d1 * d1]).astype(dt)
        dec_devs.append(cla.to_device(queue, np.ascontiguousarray(dec_p)))
        ku = rule.k_u_by_axis[ax]
        kv = rule.k_v_by_axis[ax]
        p_idx = np.arange(4, dtype=np.float64)[:, None]
        u_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * ku[None, :]), dtype=dt)
            )
        )
        u_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * ku[None, :]), dtype=dt)
            )
        )
        v_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * kv[None, :]), dtype=dt)
            )
        )
        v_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * kv[None, :]), dtype=dt)
            )
        )

    cone_offs, _, _ = canonical_list2_cone_tables(d)
    du_abs_l, du_sgn_l, dv_abs_l, dv_sgn_l, dd3_l = [], [], [], [], []
    for c_id in range(2 * d):
        ua, us, va, vs, d3 = _encode_sep_offset_luts(queue, cone_offs[c_id], dt)
        du_abs_l.append(ua)
        du_sgn_l.append(us)
        dv_abs_l.append(va)
        dv_sgn_l.append(vs)
        dd3_l.append(d3)

    lifting_ops_dev: Any = None
    if lifting_spec is not None:
        from volumential.fmm.taylor_m2l._lifting import upload_monomial_lifting_ops

        lifting_ops_dev = upload_monomial_lifting_ops(
            queue, lifting_spec, rule, box_extent, dt
        )

    hprop: Any | None = None
    if ops.helmholtz_prop_rule is not None:
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            upload_helmholtz_prop_ops,
        )

        hprop = upload_helmholtz_prop_ops(
            queue, ops.helmholtz_prop_rule, p, n_m, ops.basis.rho, dt
        )

    built = MonomialLevelDeviceOps(
        ops=ops,
        work_dtype=dt,
        c2f_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.c2f_val, dtype=dt)
        ),
        c2f_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.c2f_col, dtype=np.int32)
        ),
        f2c_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.f2c_val, dtype=dt)
        ),
        f2c_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.f2c_col, dtype=np.int32)
        ),
        lam_pows_dev=cla.to_device(queue, np.ascontiguousarray(lam_pows, dtype=dt)),
        s_rho_dev=cla.to_device(queue, np.ascontiguousarray(ops.s_rho, dtype=dt)),
        ch_bits_lsb_dev=cla.to_device(queue, np.ascontiguousarray(ch_bits_lsb)),
        m_bits_lsb_dev=cla.to_device(queue, np.ascontiguousarray(m_bits_lsb)),
        r_valid_m_dev=cla.to_device(queue, np.ascontiguousarray(r_valid_m)),
        even_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(even_m_rev)),
        odd_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(odd_m_rev)),
        zero_m_dev=cla.to_device(queue, zero_m),
        zero_mode_dev=cla.to_device(queue, zero_mode),
        ring_of_mode_dev=tuple(ring_of_devs),
        ring_mode_rev_idx_dev=tuple(ring_rev_idx_devs),
        ring_valid_dev=tuple(ring_valid_devs),
        jm_ring_dev=cla.to_device(queue, np.ascontiguousarray(jm_ring_np)),
        jm_is_odd_dev=cla.to_device(queue, np.ascontiguousarray(jm_is_odd_np)),
        e2t_reinsch_coeff_dev=tuple(e2t_rc_devs),
        e2t_reinsch_sgn_dev=tuple(e2t_rs_devs),
        e2t_cos_out_scale_dev=tuple(e2t_cs_devs),
        e2t_sin_out_scale_dev=tuple(e2t_ss_devs),
        cos_phi_dev=tuple(cos_phi_devs),
        sin_phi_dev=tuple(sin_phi_devs),
        c2_mode_dev=tuple(c2_mode_devs),
        s2_mode_dev=tuple(s2_mode_devs),
        sgn2_mode_dev=tuple(sgn2_mode_devs),
        coef2_mode_dev=tuple(coef2_mode_devs),
        f_dd_pow_dev=tuple(f_dd_devs),
        dec_pow_dev=tuple(dec_devs),
        u_re_pow_dev=tuple(u_re_devs),
        u_im_pow_dev=tuple(u_im_devs),
        v_re_pow_dev=tuple(v_re_devs),
        v_im_pow_dev=tuple(v_im_devs),
        cid_du_abs_dev=tuple(du_abs_l),
        cid_du_sgn_dev=tuple(du_sgn_l),
        cid_dv_abs_dev=tuple(dv_abs_l),
        cid_dv_sgn_dev=tuple(dv_sgn_l),
        cid_dd3_dev=tuple(dd3_l),
        swap_z2y_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2y_val, dtype=dt)
        ),
        swap_z2y_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2y_col, dtype=np.int32)
        ),
        swap_z2x_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2x_val, dtype=dt)
        ),
        swap_z2x_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2x_col, dtype=np.int32)
        ),
        swap_y2z_t_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_y2z_t_val, dtype=dt)
        ),
        swap_y2z_t_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_y2z_t_col, dtype=np.int32)
        ),
        swap_x2z_t_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_x2z_t_val, dtype=dt)
        ),
        swap_x2z_t_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_x2z_t_col, dtype=np.int32)
        ),
        lifting_ops=lifting_ops_dev,
        helmholtz_prop=hprop,
    )
    cache[key] = built
    return built


def upload_bessel_level_ops(
    queue: cl.CommandQueue,
    order: int,
    kind: str,
    box_extent: float,
    kappa: float,
    tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], BesselLevelDeviceOps],
    *,
    dim: int = 3,
    use_so3: bool = False,
    use_recurrence: bool = False,
) -> BesselLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident Bessel M2L tables."""
    d = int(dim)
    dt = np.dtype(work_dtype)
    b_key = float(f"{float(box_extent):.12g}")
    key = (
        "bessel",
        bool(use_so3),
        bool(use_recurrence),
        d,
        int(order),
        kind,
        b_key,
        float(kappa),
        float(tol),
        dt.str,
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    if use_so3:
        ops = build_so3_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa
        )
    elif use_recurrence and d == 2:
        from volumential.fmm.taylor_m2l.recurrence_basis import (
            build_recurrence_bessel_exp_operators,
        )

        ops = build_recurrence_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, param=kappa, dim=d
        )
    else:
        ops = build_legendre_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa, dim=d
        )
    rule = ops.rule
    n_m = ops.n_m
    m_max = n_m - 1
    m_arr = np.arange(n_m, dtype=np.int32)
    if d == 3:
        even_m_rev = np.asarray(list(range((m_max // 2) * 2, 0, -2)), dtype=np.int32)
        odd_m_rev = np.asarray(
            list(range(((m_max - 1) // 2) * 2 + 1, 0, -2)), dtype=np.int32
        )
        if even_m_rev.size == 0:
            even_m_rev = np.asarray([0], dtype=np.int32)
        if odd_m_rev.size == 0:
            odd_m_rev = np.asarray([1], dtype=np.int32)
    else:
        even_m_rev = np.asarray([2], dtype=np.int32)
        odd_m_rev = np.asarray([1], dtype=np.int32)
    zero_m = np.asarray([0], dtype=np.int32)
    zero_mode = np.asarray([0], dtype=np.int32)

    ring_of_devs: list[cla.Array] = []
    ring_rev_idx_devs: list[cla.Array] = []
    ring_valid_devs: list[cla.Array] = []
    e2t_rc_devs: list[cla.Array] = []
    e2t_rs_devs: list[cla.Array] = []
    e2t_cs_devs: list[cla.Array] = []
    e2t_ss_devs: list[cla.Array] = []
    cos_phi_devs: list[cla.Array] = []
    sin_phi_devs: list[cla.Array] = []
    c2_mode_devs: list[cla.Array] = []
    s2_mode_devs: list[cla.Array] = []
    sgn2_mode_devs: list[cla.Array] = []
    coef2_mode_devs: list[cla.Array] = []
    f_dd_devs: list[cla.Array] = []
    dec_devs: list[cla.Array] = []
    u_re_devs: list[cla.Array] = []
    u_im_devs: list[cla.Array] = []
    v_re_devs: list[cla.Array] = []
    v_im_devs: list[cla.Array] = []

    m_f = m_arr.astype(np.float64)
    jm_ring_np = np.repeat(np.arange(rule.n_lam, dtype=np.int32), n_m)
    jm_is_odd_np = np.tile((m_arr & 1).astype(np.int32), rule.n_lam)

    for ax in range(d):
        ring_of_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rule.ring_of_mode_by_axis[ax]))
        )
        starts = rule.ring_starts_by_axis[ax]
        h_arr = rule.ring_counts_by_axis[ax]
        c1_ax = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
        s1_ax = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
        c2_ax = c1_ax * c1_ax - s1_ax * s1_ax
        s2_ax = 2.0 * s1_ax * c1_ax
        pos2_ax = c2_ax >= 0.0
        sgn2_ax = np.where(pos2_ax, 1.0, -1.0)
        coef2_ax = np.where(pos2_ax, -4.0 * s1_ax * s1_ax, 4.0 * c1_ax * c1_ax)
        cos_phi_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c1_ax, dtype=dt))
        )
        sin_phi_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s1_ax, dtype=dt))
        )
        c2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c2_ax, dtype=dt))
        )
        s2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s2_ax, dtype=dt))
        )
        sgn2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(sgn2_ax, dtype=dt))
        )
        coef2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(coef2_ax, dtype=dt))
        )

        r_coeff = np.empty((rule.n_lam, n_m), dtype=np.float64)
        r_sgn = np.empty((rule.n_lam, n_m), dtype=np.float64)
        c_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        s_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        if d < 3:
            rev_dense = np.arange(rule.n_lam, dtype=np.int32)[:, None]
            val_dense = np.ones((rule.n_lam, 1), dtype=dt)
            r_coeff.fill(0.0)
            r_sgn.fill(1.0)
            c_sc[:, 0] = rule.rad_weights
            c_sc[:, 1] = rule.rad_weights
            c_sc[:, 2] = 0.0
            s_sc.fill(0.0)
        else:
            n_rmax_ax = int(np.max(h_arr))
            rev_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=np.int32)
            val_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=dt)
            for k_ring in range(rule.n_lam):
                s0 = int(starts[k_ring])
                s1 = int(starts[k_ring + 1])
                hk = s1 - s0
                pad = n_rmax_ax - hk
                rev_dense[k_ring, :pad] = s0
                rev_dense[k_ring, pad:] = np.arange(
                    s1 - 1, s0 - 1, -1, dtype=np.int32
                )
                val_dense[k_ring, pad:] = dt.type(1.0)
                h_k = float(h_arr[k_ring])
                dphi = math.pi / h_k
                phi0 = 0.5 * dphi
                alpha = m_f * phi0
                beta = m_f * dphi
                cb = np.cos(beta)
                ca = np.cos(alpha)
                sa = np.sin(alpha)
                pos = cb >= 0.0
                r_sgn[k_ring] = np.where(pos, 1.0, -1.0)
                r_coeff[k_ring] = np.where(pos, -4.0 * sa * sa, 4.0 * ca * ca)
                w_sc = float(rule.rad_weights[k_ring]) / h_k
                c_sc[k_ring] = w_sc * ca
                s_sc[k_ring] = w_sc * sa

        ring_rev_idx_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rev_dense))
        )
        ring_valid_devs.append(cla.to_device(queue, np.ascontiguousarray(val_dense)))
        e2t_rc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_coeff.ravel(), dtype=dt))
        )
        e2t_rs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_sgn.ravel(), dtype=dt))
        )
        e2t_cs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c_sc.ravel(), dtype=dt))
        )
        e2t_ss_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s_sc.ravel(), dtype=dt))
        )
        lm = rule.lam_mode_by_axis[ax]
        f_dd = np.vstack([1.0 + 2.0 * lm, 1.0 + 3.0 * lm]).astype(dt)
        f_dd_devs.append(cla.to_device(queue, np.ascontiguousarray(f_dd)))
        d1 = rule.d1_step_by_axis[ax]
        dec_p = np.vstack([d1 * d1, d1 * d1 * d1]).astype(dt)
        dec_devs.append(cla.to_device(queue, np.ascontiguousarray(dec_p)))
        ku = rule.k_u_by_axis[ax]
        kv = rule.k_v_by_axis[ax]
        p_idx = np.arange(4, dtype=np.float64)[:, None]
        u_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * ku[None, :]), dtype=dt)
            )
        )
        u_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * ku[None, :]), dtype=dt)
            )
        )
        v_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * kv[None, :]), dtype=dt)
            )
        )
        v_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * kv[None, :]), dtype=dt)
            )
        )

    cone_offs, _, _ = canonical_list2_cone_tables(d)
    du_abs_l, du_sgn_l, dv_abs_l, dv_sgn_l, dd3_l = [], [], [], [], []
    for c_id in range(2 * d):
        ua, us, va, vs, d3 = _encode_sep_offset_luts(queue, cone_offs[c_id], dt)
        du_abs_l.append(ua)
        du_sgn_l.append(us)
        dv_abs_l.append(va)
        dv_sgn_l.append(vs)
        dd3_l.append(d3)

    e2t_cs_np = np.ascontiguousarray(ops.e2t_ch // n_m, dtype=np.int32)
    e2t_m_np = np.ascontiguousarray(ops.e2t_ch % n_m, dtype=np.int32)

    pre_v_devs = tuple(
        cla.to_device(queue, np.ascontiguousarray(a, dtype=dt))
        if a is not None
        else None
        for a in ops.pre_val_by_axis
    )
    pre_c_devs = tuple(
        cla.to_device(queue, np.ascontiguousarray(a, dtype=np.int32))
        if a is not None
        else None
        for a in ops.pre_col_by_axis
    )
    post_v_devs = tuple(
        cla.to_device(queue, np.ascontiguousarray(a, dtype=dt))
        if a is not None
        else None
        for a in ops.post_val_by_axis
    )
    post_c_devs = tuple(
        cla.to_device(queue, np.ascontiguousarray(a, dtype=np.int32))
        if a is not None
        else None
        for a in ops.post_col_by_axis
    )

    built = BesselLevelDeviceOps(
        ops=ops,
        work_dtype=dt,
        w_ev0_dev=cla.to_device(queue, np.ascontiguousarray(ops.w_ev0, dtype=dt)),
        w_od0_dev=cla.to_device(queue, np.ascontiguousarray(ops.w_od0, dtype=dt)),
        w_ev1_dev=(
            cla.to_device(queue, np.ascontiguousarray(ops.w_ev1, dtype=dt))
            if ops.w_ev1 is not None
            else None
        ),
        w_od1_dev=(
            cla.to_device(queue, np.ascontiguousarray(ops.w_od1, dtype=dt))
            if ops.w_od1 is not None
            else None
        ),
        idx_ev_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.idx_ev, dtype=np.int32)
        ),
        idx_od_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.idx_od, dtype=np.int32)
        ),
        e2t_w0_dev=cla.to_device(queue, np.ascontiguousarray(ops.e2t_w0, dtype=dt)),
        e2t_w1_dev=(
            cla.to_device(queue, np.ascontiguousarray(ops.e2t_w1, dtype=dt))
            if ops.e2t_w1 is not None
            else None
        ),
        e2t_cs_dev=cla.to_device(queue, e2t_cs_np),
        e2t_m_dev=cla.to_device(queue, e2t_m_np),
        e2t_pz_sgn_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.e2t_pz_sgn, dtype=dt)
        ),
        even_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(even_m_rev)),
        odd_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(odd_m_rev)),
        zero_m_dev=cla.to_device(queue, zero_m),
        zero_mode_dev=cla.to_device(queue, zero_mode),
        ring_of_mode_dev=tuple(ring_of_devs),
        ring_mode_rev_idx_dev=tuple(ring_rev_idx_devs),
        ring_valid_dev=tuple(ring_valid_devs),
        jm_ring_dev=cla.to_device(queue, np.ascontiguousarray(jm_ring_np)),
        jm_is_odd_dev=cla.to_device(queue, np.ascontiguousarray(jm_is_odd_np)),
        e2t_reinsch_coeff_dev=tuple(e2t_rc_devs),
        e2t_reinsch_sgn_dev=tuple(e2t_rs_devs),
        e2t_cos_out_scale_dev=tuple(e2t_cs_devs),
        e2t_sin_out_scale_dev=tuple(e2t_ss_devs),
        cos_phi_dev=tuple(cos_phi_devs),
        sin_phi_dev=tuple(sin_phi_devs),
        c2_mode_dev=tuple(c2_mode_devs),
        s2_mode_dev=tuple(s2_mode_devs),
        sgn2_mode_dev=tuple(sgn2_mode_devs),
        coef2_mode_dev=tuple(coef2_mode_devs),
        f_dd_pow_dev=tuple(f_dd_devs),
        dec_pow_dev=tuple(dec_devs),
        u_re_pow_dev=tuple(u_re_devs),
        u_im_pow_dev=tuple(u_im_devs),
        v_re_pow_dev=tuple(v_re_devs),
        v_im_pow_dev=tuple(v_im_devs),
        cid_du_abs_dev=tuple(du_abs_l),
        cid_du_sgn_dev=tuple(du_sgn_l),
        cid_dv_abs_dev=tuple(dv_abs_l),
        cid_dv_sgn_dev=tuple(dv_sgn_l),
        cid_dd3_dev=tuple(dd3_l),
        pre_val_dev_by_axis=pre_v_devs,
        pre_col_dev_by_axis=pre_c_devs,
        post_val_dev_by_axis=post_v_devs,
        post_col_dev_by_axis=post_c_devs,
    )
    cache[key] = built
    return built


def _kernel_axis_refl_signs(
    parsed: ParsedTaylorKernel, axis_pair: int
) -> tuple[float, float, float]:
    """Return kernel reflection parity ``(sgn_u, sgn_v, sgn_d)`` in local cone
    frame."""
    if parsed.kind == "stresslet" and len(parsed.tensor_comps) == 3:
        g_sgns = [
            (-1.0 if sum(1 for c in parsed.tensor_comps if c == a) % 2 else 1.0)
            for a in range(parsed.dim)
        ]
    elif parsed.tensor_comps and len(parsed.tensor_comps) == 2:
        ic, jc = parsed.tensor_comps
        g_sgns = [
            (-1.0 if ((ic == a) != (jc == a)) else 1.0) for a in range(parsed.dim)
        ]
    elif (
        parsed.kind == "symbolic"
        and not parsed.is_isotropic
        and parsed.dim in (2, 3)
    ):
        from volumential.fmm.taylor_m2l.operators import (
            symbolic_kernel_axis_refl_signs,
        )

        g_sgns = list(symbolic_kernel_axis_refl_signs(parsed))
    else:
        return (1.0, 1.0, 1.0)
    if parsed.dim == 2:
        if axis_pair == 0:
            return (g_sgns[0], 1.0, g_sgns[1])
        return (g_sgns[1], 1.0, g_sgns[0])
    if axis_pair == 0:
        return (g_sgns[0], g_sgns[1], g_sgns[2])
    if axis_pair == 1:
        return (g_sgns[2], g_sgns[0], g_sgns[1])
    return (g_sgns[1], g_sgns[2], g_sgns[0])


def upload_svd_level_ops(
    queue: cl.CommandQueue,
    order: int,
    parsed: ParsedTaylorKernel,
    box_extent: float,
    tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], SVDLevelDeviceOps],
    *,
    basis_kind: str = "monomial",
    pde_terms_phys: tuple[tuple[tuple[int, ...], complex], ...] | None = None,
    use_so3: bool = False,
) -> SVDLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident :math:`2d`-cone SVD ops."""
    d = parsed.dim
    dt = np.dtype(work_dtype)
    use_homog = parsed.is_homogeneous and pde_terms_phys is None
    eff_ext = 1.0 if use_homog else float(f"{float(box_extent):.12g}")
    ext_scale = parsed.extent_scale(box_extent) if use_homog else 1.0
    key = (
        basis_kind,
        bool(use_so3),
        d,
        int(order),
        parsed,
        eff_ext,
        float(tol),
        dt.str,
        float(f"{ext_scale:.12g}"),
        pde_terms_phys,
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    if use_so3:
        ops = build_so3_svd_operators(order, parsed, tol=tol, box_extent=eff_ext)
    elif basis_kind == "recurrence":
        from volumential.fmm.taylor_m2l.recurrence_basis import (
            build_recurrence_svd_operators,
        )

        ops = build_recurrence_svd_operators(
            order,
            parsed,
            tol=tol,
            box_extent=eff_ext,
            pde_terms_phys=(
                dict(pde_terms_phys) if pde_terms_phys is not None else None
            ),
        )
    elif basis_kind == "legendre":
        ops = build_legendre_svd_operators(
            order,
            parsed,
            tol=tol,
            box_extent=eff_ext,
            pde_terms_phys=(
                dict(pde_terms_phys) if pde_terms_phys is not None else None
            ),
        )
    else:
        ops = build_svd_operators(order, parsed, tol=tol, box_extent=eff_ext)
    is_cplx = ops.is_complex
    full_signed = bool(ops.full_signed_cones)

    pair_devs: list[SVDConePairDeviceOps] = []
    cached_by_id: dict[int, SVDConePairDeviceOps] = {}
    signed_1d = (d == 1 and not parsed.is_isotropic) or full_signed
    for ax in range(d):
        cp = ops.cone_pair_ops[ax]
        if id(cp) in cached_by_id and parsed.is_isotropic and pde_terms_phys is None:
            pair_devs.append(cached_by_id[id(cp)])
            continue
        if full_signed:
            ks_u, ks_v, ks_d = 1.0, 1.0, 1.0
        else:
            ks_u, ks_v, ks_d = _kernel_axis_refl_signs(parsed, ax)
        u_sx = (cp.u_sgn_x * ks_u).astype(dt)
        u_sy = (cp.u_sgn_y * ks_v).astype(dt)
        u_sz = (cp.u_sgn_z * ks_d).astype(dt)
        v_sx = cp.v_sgn_x.astype(dt)
        v_sy = cp.v_sgn_y.astype(dt)
        v_sz = cp.v_sgn_z.astype(dt)

        v_pos = cp.v_mat.conj()
        v_neg = v_pos if signed_1d else (v_pos * v_sz[None, :])
        u_pos = cp.u_mat.T
        u_neg = u_pos if signed_1d else (u_pos * u_sz[:, None])
        c_t = np.transpose(cp.c_quad, (0, 2, 1))

        if is_cplx:
            dev_cp = SVDConePairDeviceOps(
                rank=cp.rank,
                v_h_pos_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(v_pos), dtype=dt)
                ),
                v_h_pos_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(v_pos), dtype=dt)
                ),
                v_h_neg_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(v_neg), dtype=dt)
                ),
                v_h_neg_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(v_neg), dtype=dt)
                ),
                u_t_pos_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(u_pos), dtype=dt)
                ),
                u_t_pos_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(u_pos), dtype=dt)
                ),
                u_t_neg_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(u_neg), dtype=dt)
                ),
                u_t_neg_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(u_neg), dtype=dt)
                ),
                c_quad_t_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(c_t), dtype=dt)
                ),
                c_quad_t_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(c_t), dtype=dt)
                ),
                u_sx_dev=cla.to_device(queue, np.ascontiguousarray(u_sx)),
                u_sy_dev=cla.to_device(queue, np.ascontiguousarray(u_sy)),
                v_sx_dev=cla.to_device(queue, np.ascontiguousarray(v_sx)),
                v_sy_dev=cla.to_device(queue, np.ascontiguousarray(v_sy)),
            )
        else:
            dev_cp = SVDConePairDeviceOps(
                rank=cp.rank,
                v_h_pos_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(v_pos), dtype=dt)
                ),
                v_h_pos_im=None,
                v_h_neg_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(v_neg), dtype=dt)
                ),
                v_h_neg_im=None,
                u_t_pos_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(u_pos), dtype=dt)
                ),
                u_t_pos_im=None,
                u_t_neg_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(u_neg), dtype=dt)
                ),
                u_t_neg_im=None,
                c_quad_t_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(c_t), dtype=dt)
                ),
                c_quad_t_im=None,
                u_sx_dev=cla.to_device(queue, np.ascontiguousarray(u_sx)),
                u_sy_dev=cla.to_device(queue, np.ascontiguousarray(u_sy)),
                v_sx_dev=cla.to_device(queue, np.ascontiguousarray(v_sx)),
                v_sy_dev=cla.to_device(queue, np.ascontiguousarray(v_sy)),
            )
        cached_by_id[id(cp)] = dev_cp
        pair_devs.append(dev_cp)

    cone_offs, _, _ = canonical_list2_cone_tables(d)
    qid_l, fx_l, fy_l = [], [], []
    for c_id in range(2 * d):
        offs = cone_offs[c_id]
        n_offs_c = int(offs.shape[0])
        if full_signed:
            ax = c_id // 2
            n_pos = int(cone_offs[2 * ax].shape[0])
            q_off = n_pos if (c_id & 1) == 1 else 0
            qid = np.arange(q_off, q_off + n_offs_c, dtype=np.int32)
            fx = np.zeros(n_offs_c, dtype=np.int32)
            fy = np.zeros(n_offs_c, dtype=np.int32)
        elif d == 3:
            du, dv, dd = offs[:, 0], offs[:, 1], offs[:, 2]
            qid = ((dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)).astype(np.int32)
            fx = (du < 0).astype(np.int32)
            fy = (dv < 0).astype(np.int32)
        elif d == 2:
            du, dd = offs[:, 0], offs[:, 1]
            qid = ((dd - 2) * 4 + np.abs(du)).astype(np.int32)
            fx = (du < 0).astype(np.int32)
            fy = np.zeros(n_offs_c, dtype=np.int32)
        else:
            dd = offs[:, 0]
            q_off = 2 if (signed_1d and c_id == 1) else 0
            qid = (dd - 2 + q_off).astype(np.int32)
            fx = np.zeros(n_offs_c, dtype=np.int32)
            fy = np.zeros(n_offs_c, dtype=np.int32)
        qid_l.append(cla.to_device(queue, np.ascontiguousarray(qid)))
        fx_l.append(cla.to_device(queue, np.ascontiguousarray(fx)))
        fy_l.append(cla.to_device(queue, np.ascontiguousarray(fy)))

    built = SVDLevelDeviceOps(
        ops=ops,
        work_dtype=dt,
        extent_scale=float(ext_scale),
        cone_pair_dev=tuple(pair_devs),
        cid_qid_dev=tuple(qid_l),
        cid_fx_dev=tuple(fx_l),
        cid_fy_dev=tuple(fy_l),
        swap_z2y_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2y_val, dtype=dt)
        ),
        swap_z2y_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2y_col, dtype=np.int32)
        ),
        swap_z2x_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2x_val, dtype=dt)
        ),
        swap_z2x_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2x_col, dtype=np.int32)
        ),
        swap_y2z_t_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_y2z_t_val, dtype=dt)
        ),
        swap_y2z_t_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_y2z_t_col, dtype=np.int32)
        ),
        swap_x2z_t_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_x2z_t_val, dtype=dt)
        ),
        swap_x2z_t_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_x2z_t_col, dtype=np.int32)
        ),
    )
    cache[key] = built
    return built


def _build_merge_shift_z_plan(
    queue: cl.CommandQueue,
    sign_z: int,
    src_local_coords: np.ndarray,
    tgt_local_coords: np.ndarray,
    rule: TaylorQuadratureRule,
    work_dtype: np.dtype[Any],
) -> MergeShiftZPlan | None:
    """Build CGR99 2D parent-level merge-and-shift plan for ``+z`` or ``-z``."""
    n_src = int(src_local_coords.shape[0])
    n_tgt = int(tgt_local_coords.shape[0])
    if n_src == 0 or n_tgt == 0:
        return None

    dt = np.dtype(work_dtype)
    ku = rule.k_u_by_axis[0]
    kv = rule.k_v_by_axis[0]
    s_m = rule.s_mode_by_axis[0]

    src_p = src_local_coords >> 1
    src_q = src_local_coords & 1
    src_slab_map: dict[tuple[int, int, int, int], int] = {}
    src_children_list: list[list[int]] = []
    src_valid_list: list[list[float]] = []

    for s_idx in range(n_src):
        key = (
            int(src_p[s_idx, 0]),
            int(src_p[s_idx, 1]),
            int(src_p[s_idx, 2]),
            int(src_q[s_idx, 2]),
        )
        sl = src_slab_map.get(key)
        if sl is None:
            sl = len(src_children_list)
            src_slab_map[key] = sl
            src_children_list.append([0, 0, 0, 0])
            src_valid_list.append([0.0, 0.0, 0.0, 0.0])
        xy_slot = (int(src_q[s_idx, 0]) << 1) | int(src_q[s_idx, 1])
        src_children_list[sl][xy_slot] = s_idx
        src_valid_list[sl][xy_slot] = 1.0

    n_src_slabs = len(src_children_list)
    if n_src_slabs == 0:
        return None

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
    n_tgt_slabs = 2 * n_tgt_parents
    primary_qz = 0 if sign_z > 0 else 1
    secondary_qz = 1 - primary_qz
    dz_parent = -sign_z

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

    xy_q = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    ph_merge = -(xy_q[:, 0:1] * ku[None, :] + xy_q[:, 1:2] * kv[None, :])
    merge_re = np.cos(ph_merge)
    merge_im = np.sin(ph_merge)
    split_xy_re = merge_re.copy()
    split_xy_im = -merge_im

    # 9 parent shift classes encoded into separable LUTs (du = -2*dx_p, dv = -2*dy_p,
    # dd = 2)!
    slab_offs = np.array(
        [[-2 * dx_p, -2 * dy_p, 2] for dx_p in (-1, 0, 1) for dy_p in (-1, 0, 1)],
        dtype=np.int32,
    )
    ua, us, va, vs, d3 = _encode_sep_offset_luts(queue, slab_offs, dt)
    decay_one = np.exp(-s_m)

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
        is_far_side = (pz == 1) if sign_z > 0 else (pz == 0)
        tgt_use_decay0[t_idx] = 1 if is_far_side else 0
        tgt_has1[t_idx] = dt.type(1.0) if is_far_side else dt.type(0.0)
        tgt_xy_id[t_idx] = (px << 1) | py

    starts_dev = cla.to_device(queue, slab_starts)
    return MergeShiftZPlan(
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
        slab_sbox_rows=Rows(
            cla.to_device(
                queue, np.ascontiguousarray(slab_sbox_list, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        slab_cid_rows=Rows(
            cla.to_device(
                queue, np.ascontiguousarray(slab_cid_list, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        slab_du_abs_dev=ua,
        slab_du_sgn_dev=us,
        slab_dv_abs_dev=va,
        slab_dv_sgn_dev=vs,
        slab_dd3_dev=d3,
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
    rule: TaylorQuadratureRule,
    work_dtype: np.dtype[Any],
) -> MergeShiftYPlan | None:
    """Build CGR99 1D parent-level merge-and-shift plan for ``+y`` or ``-y``."""
    n_src = int(src_local_coords.shape[0])
    n_tgt = int(tgt_local_coords.shape[0])
    if n_src == 0 or n_tgt == 0:
        return None

    dt = np.dtype(work_dtype)
    kv = rule.k_v_by_axis[1]  # local v = x

    src_px = src_local_coords[:, 0] >> 1
    src_qx = src_local_coords[:, 0] & 1
    src_slab_map: dict[tuple[int, int, int], int] = {}
    src_children_list: list[list[int]] = []
    src_valid_list: list[list[float]] = []

    for s_idx in range(n_src):
        key = (
            int(src_px[s_idx]),
            int(src_local_coords[s_idx, 1]),
            int(src_local_coords[s_idx, 2]),
        )
        sl = src_slab_map.get(key)
        if sl is None:
            sl = len(src_children_list)
            src_slab_map[key] = sl
            src_children_list.append([0, 0])
            src_valid_list.append([0.0, 0.0])
        qx = int(src_qx[s_idx])
        src_children_list[sl][qx] = s_idx
        src_valid_list[sl][qx] = 1.0

    n_src_slabs = len(src_children_list)
    if n_src_slabs == 0:
        return None

    tgt_px = tgt_local_coords[:, 0] >> 1
    tgt_qx = tgt_local_coords[:, 0] & 1
    tgt_slab_map: dict[tuple[int, int, int], int] = {}
    tgt_slab_keys: list[tuple[int, int, int]] = []
    tgt_slab_id = np.empty(n_tgt, dtype=np.int32)
    tgt_x_id = np.empty(n_tgt, dtype=np.int32)

    for t_idx in range(n_tgt):
        tkey = (
            int(tgt_px[t_idx]),
            int(tgt_local_coords[t_idx, 1]),
            int(tgt_local_coords[t_idx, 2]),
        )
        tsl = tgt_slab_map.get(tkey)
        if tsl is None:
            tsl = len(tgt_slab_keys)
            tgt_slab_map[tkey] = tsl
            tgt_slab_keys.append(tkey)
        tgt_slab_id[t_idx] = tsl
        tgt_x_id[t_idx] = int(tgt_qx[t_idx])

    n_tgt_slabs = len(tgt_slab_keys)
    # 18 shift classes: (dx_p in {-1, 0, 1}, dz in {-1, 0, 1}, dd in {2, 3})
    # Local coords: du = dz in {-1, 0, 1}, dv = -2*dx_p in {-2, 0, 2}, dd in {2, 3}
    class_offs: list[tuple[int, int, int]] = []
    class_lut: dict[tuple[int, int, int], int] = {}
    for dd in (2, 3):
        for dx_p in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cid = len(class_offs)
                class_lut[(dx_p, dz, dd)] = cid
                class_offs.append((dz, -2 * dx_p, dd))

    slab_starts = np.zeros(n_tgt_slabs + 1, dtype=np.int32)
    slab_sbox_list: list[int] = []
    slab_cid_list: list[int] = []

    for tsl, (ix_p, ty, tz) in enumerate(tgt_slab_keys):
        py_t = ty >> 1
        cnt = 0
        for dd in (2, 3):
            sy = ty - sign_y * dd
            if abs((sy >> 1) - py_t) > 1:
                continue
            for dx_p in (-1, 0, 1):
                sx_p = ix_p + dx_p
                for dz in (-1, 0, 1):
                    sz = tz - dz
                    if abs((sz >> 1) - (tz >> 1)) > 1:
                        continue
                    src_sl = src_slab_map.get((sx_p, sy, sz))
                    if src_sl is not None:
                        slab_sbox_list.append(src_sl)
                        slab_cid_list.append(class_lut[(dx_p, dz, dd)])
                        cnt += 1
        slab_starts[tsl + 1] = slab_starts[tsl] + cnt

    if not slab_sbox_list:
        return None

    x_q = np.array([0.0, 1.0], dtype=np.float64)
    ph_m = -x_q[:, None] * kv[None, :]
    merge_re = np.cos(ph_m)
    merge_im = np.sin(ph_m)
    split_x_re = merge_re.copy()
    split_x_im = -merge_im

    ua, us, va, vs, d3 = _encode_sep_offset_luts(
        queue, np.asarray(class_offs, dtype=np.int32), dt
    )
    starts_dev = cla.to_device(queue, slab_starts)
    return MergeShiftYPlan(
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
        slab_sbox_rows=Rows(
            cla.to_device(
                queue, np.ascontiguousarray(slab_sbox_list, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        slab_cid_rows=Rows(
            cla.to_device(
                queue, np.ascontiguousarray(slab_cid_list, dtype=np.int32)
            ),
            offsets=starts_dev,
        ),
        slab_du_abs_dev=ua,
        slab_du_sgn_dev=us,
        slab_dv_abs_dev=va,
        slab_dv_sgn_dev=vs,
        slab_dd3_dev=d3,
        tgt_slab_dev=cla.to_device(queue, tgt_slab_id),
        tgt_x_id_dev=cla.to_device(queue, tgt_x_id),
        split_x_re_dev=cla.to_device(
            queue, np.ascontiguousarray(split_x_re, dtype=dt)
        ),
        split_x_im_dev=cla.to_device(
            queue, np.ascontiguousarray(split_x_im, dtype=dt)
        ),
    )


def build_level_m2l_plan(
    queue: cl.CommandQueue,
    level: int,
    geometry: NativeTreeGeometry,
    traversal_plan: TraversalPlan,
    level_start_box_nrs: np.ndarray,
    totp_level_boxes: np.ndarray,
    *,
    monomial_ops: MonomialLevelDeviceOps | None,
    svd_ops: SVDLevelDeviceOps | None,
    work_dtype: np.dtype[Any],
    use_merge_shift: bool = True,
    need_all_cousins_csr: bool = False,
    all_list2_pairs: tuple[np.ndarray, np.ndarray] | None = None,
    bessel_ops: BesselLevelDeviceOps | None = None,
) -> LevelM2LPlan:
    """Build per-level :math:`2d`-cone CSR and optional 3D merge-shift plans."""
    d = int(geometry.dim)
    n_cones = 2 * d
    lev_start = int(level_start_box_nrs[level])
    lev_stop = int(level_start_box_nrs[level + 1])
    n_lev = lev_stop - lev_start
    if n_lev <= 0 or totp_level_boxes.size == 0:
        empty_cones = tuple(DirectConeCSR(0, None, None) for _ in range(n_cones))
        return LevelM2LPlan(
            level=level,
            n_src_lev=n_lev,
            n_tgt_lev=n_lev,
            has_work=False,
            monomial_ops=monomial_ops,
            svd_ops=svd_ops,
            direct_cones=empty_cones,
            all_cousins_sbox_rows=None,
            merge_z=(None, None),
            merge_y=(None, None),
            bessel_ops=bessel_ops,
        )

    if all_list2_pairs is None:
        all_tgt_ids, all_src_ids = traversal_plan.query_list2_pairs(queue=None)
    else:
        all_tgt_ids, all_src_ids = all_list2_pairs
    lev_mask = (all_tgt_ids >= lev_start) & (all_tgt_ids < lev_stop)
    tgt_ids = all_tgt_ids[lev_mask]
    src_ids = all_src_ids[lev_mask]
    if tgt_ids.size == 0:
        empty_cones = tuple(DirectConeCSR(0, None, None) for _ in range(n_cones))
        return LevelM2LPlan(
            level=level,
            n_src_lev=n_lev,
            n_tgt_lev=n_lev,
            has_work=False,
            monomial_ops=monomial_ops,
            svd_ops=svd_ops,
            direct_cones=empty_cones,
            all_cousins_sbox_rows=None,
            merge_z=(None, None),
            merge_y=(None, None),
            bessel_ops=bessel_ops,
        )

    coords = geometry.box_coords
    d_xyz = coords[tgt_ids] - coords[src_ids]
    if d == 1:
        keys = d_xyz[:, 0] + 3
    elif d == 2:
        keys = (d_xyz[:, 0] + 3) * 7 + (d_xyz[:, 1] + 3)
    else:
        keys = ((d_xyz[:, 0] + 3) * 7 + (d_xyz[:, 1] + 3)) * 7 + (d_xyz[:, 2] + 3)
    _, cone_lut, cid_lut = canonical_list2_cone_tables(d)
    pair_cones = cone_lut[keys]
    pair_cids = cid_lut[keys]
    t_loc = (tgt_ids - lev_start).astype(np.int32)
    s_loc = (src_ids - lev_start).astype(np.int32)

    direct_cones_list: list[DirectConeCSR] = []
    for c_id in range(n_cones):
        mask = pair_cones == c_id
        n_p = int(np.count_nonzero(mask))
        if n_p == 0:
            direct_cones_list.append(DirectConeCSR(0, None, None))
            continue
        tc = t_loc[mask]
        sc = s_loc[mask]
        cc = pair_cids[mask].astype(np.int32)
        order = np.argsort(tc, kind="mergesort")
        tc, sc, cc = tc[order], sc[order], cc[order]
        counts = np.bincount(tc, minlength=n_lev).astype(np.int32)
        starts = np.zeros(n_lev + 1, dtype=np.int32)
        np.cumsum(counts, out=starts[1:])
        starts_dev = cla.to_device(queue, starts)
        direct_cones_list.append(
            DirectConeCSR(
                n_pairs=n_p,
                pair_sbox_rows=Rows(
                    cla.to_device(queue, np.ascontiguousarray(sc)),
                    offsets=starts_dev,
                ),
                pair_cid_rows=Rows(
                    cla.to_device(queue, np.ascontiguousarray(cc)),
                    offsets=starts_dev,
                ),
            )
        )

    all_cousins_rows: Rows | None = None
    if need_all_cousins_csr:
        order_all = np.argsort(t_loc, kind="mergesort")
        t_all = t_loc[order_all]
        s_all = s_loc[order_all]
        cnt_all = np.bincount(t_all, minlength=n_lev).astype(np.int32)
        st_all = np.zeros(n_lev + 1, dtype=np.int32)
        np.cumsum(cnt_all, out=st_all[1:])
        all_cousins_rows = Rows(
            cla.to_device(queue, np.ascontiguousarray(s_all)),
            offsets=cla.to_device(queue, st_all),
        )

    merge_z: tuple[MergeShiftZPlan | None, MergeShiftZPlan | None] = (None, None)
    merge_y: tuple[MergeShiftYPlan | None, MergeShiftYPlan | None] = (None, None)
    exp_ops_any: Any = monomial_ops if monomial_ops is not None else bessel_ops
    if (
        d == 3
        and use_merge_shift
        and exp_ops_any is not None
        and exp_ops_any.ops.n_gamma == 2
        and n_lev >= 64
    ):
        lev_coords = coords[lev_start:lev_stop]
        rule = exp_ops_any.ops.rule
        mz_pos = (
            _build_merge_shift_z_plan(
                queue, 1, lev_coords, lev_coords, rule, work_dtype
            )
            if direct_cones_list[0].n_pairs > 0
            else None
        )
        mz_neg = (
            _build_merge_shift_z_plan(
                queue, -1, lev_coords, lev_coords, rule, work_dtype
            )
            if direct_cones_list[1].n_pairs > 0
            else None
        )
        my_pos = (
            _build_merge_shift_y_plan(
                queue, 1, lev_coords, lev_coords, rule, work_dtype
            )
            if direct_cones_list[2].n_pairs > 0
            else None
        )
        my_neg = (
            _build_merge_shift_y_plan(
                queue, -1, lev_coords, lev_coords, rule, work_dtype
            )
            if direct_cones_list[3].n_pairs > 0
            else None
        )
        merge_z = (mz_pos, mz_neg)
        merge_y = (my_pos, my_neg)

    return LevelM2LPlan(
        level=level,
        n_src_lev=n_lev,
        n_tgt_lev=n_lev,
        has_work=True,
        monomial_ops=monomial_ops,
        svd_ops=svd_ops,
        direct_cones=tuple(direct_cones_list),
        all_cousins_sbox_rows=all_cousins_rows,
        merge_z=merge_z,
        merge_y=merge_y,
        bessel_ops=bessel_ops,
    )


# ---------------------------------------------------------------------------
# Lightweight 1D Dyadic Tree & 2-Cone Native Plan (Uniform & 2:1 Adaptive)
# ---------------------------------------------------------------------------


@dataclass
class DyadicTreeGeometry1D:
    """Lightweight 1D dyadic tree geometry matching ``NativeTreeGeometry``."""

    dim: int
    box_centers: np.ndarray
    box_levels: np.ndarray
    level_start_box_nrs: np.ndarray
    root_origin: np.ndarray
    root_extent: float
    box_coords: np.ndarray
    leaf_box_ids: np.ndarray
    parent_box_ids: np.ndarray

    @property
    def n_boxes(self) -> int:
        """Total number of boxes in the 1D dyadic tree."""
        return int(self.box_levels.size)

    @property
    def n_leaves(self) -> int:
        """Number of leaf boxes in the 1D dyadic tree."""
        return int(self.leaf_box_ids.size)

    def ensure_hierarchy(self) -> None:
        """No-op hook matching ``NativeTreeGeometry``."""


class DyadicTraversalPlan1D:
    """Lightweight 1D List-1/2/3/4 interaction-pair container."""

    def __init__(
        self,
        list1_pairs: tuple[np.ndarray, np.ndarray],
        list2_pairs: tuple[np.ndarray, np.ndarray],
        list3_pairs: tuple[np.ndarray, np.ndarray],
        list4_pairs: tuple[np.ndarray, np.ndarray],
        *,
        n_boxes: int = 0,
        n_leaves: int = 0,
        leaf_level_span: int = 0,
    ) -> None:
        """Store precomputed 1D List-1/2/3/4 ``(tgt_ids, src_ids)`` arrays."""
        self.requested_mode = "dual_tree"
        self.resolved_mode = "dual_tree"
        self._l1 = list1_pairs
        self._l2 = list2_pairs
        self._l3 = list3_pairs
        self._l4 = list4_pairs
        self._n_boxes = int(n_boxes)
        self._n_leaves = int(n_leaves)
        self._leaf_level_span = int(leaf_level_span)

    @property
    def memory_report(self) -> Any:
        """Return a ``TraversalMemoryReport`` for this 1D dyadic plan."""
        from volumential._runtime.traversal import TraversalMemoryReport

        l1_b = int(self._l1[0].nbytes + self._l1[1].nbytes)
        l2_b = int(self._l2[0].nbytes + self._l2[1].nbytes)
        l3_b = int(self._l3[0].nbytes + self._l3[1].nbytes)
        l4_b = int(self._l4[0].nbytes + self._l4[1].nbytes)
        tot_b = l1_b + l2_b + l3_b + l4_b
        return TraversalMemoryReport(
            n_boxes=self._n_boxes,
            n_leaves=self._n_leaves,
            dim=1,
            is_2to1_balanced=True,
            max_level_jump=min(1, self._leaf_level_span),
            selected_mode="dual_tree",
            selection_reason="1D dyadic tree interaction-pair plan",
            morton_hash_bytes=0,
            per_case_compactor_peak_bytes=0,
            explicit_list1_csr_bytes=l1_b,
            explicit_list2_csr_bytes=l2_b,
            explicit_total_csr_bytes=tot_b,
            vram_reduction_ratio=1.0,
            leaf_level_span=self._leaf_level_span,
            spatial_occupancy=1.0,
        )

    def query_list1_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-1 pairs."""
        _ = queue
        return self._l1

    def query_list2_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-2 pairs."""
        _ = queue
        return self._l2

    def query_list3_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-3 pairs."""
        _ = queue
        return self._l3

    def query_list4_pairs(self, queue: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tgt_box_ids, src_box_ids)`` for all 1D List-4 pairs."""
        _ = queue
        return self._l4


@dataclass
class DyadicTree1D:
    """Device-backed 1D dyadic box tree matching ``boxtree`` particle-tree fields."""

    dimensions: int
    sources_are_targets: bool
    root_extent: float
    nboxes: int
    nlevels: int
    nsources: int
    ntargets: int
    level_start_box_nrs: cla.Array
    box_centers: cla.Array
    box_levels: cla.Array
    box_source_starts: cla.Array
    box_source_counts_nonchild: cla.Array
    box_target_starts: cla.Array
    box_target_counts_nonchild: cla.Array
    sources: tuple[cla.Array, ...]
    targets: tuple[cla.Array, ...]
    user_source_ids: cla.Array
    sorted_target_ids: cla.Array


@dataclass
class DyadicTraversalAdapter1D:
    """Lightweight 1D traversal adapter for Taylor M2L far-field evaluation."""

    tree: DyadicTree1D
    queue: cl.CommandQueue
    nlevels: int
    level_start_source_box_nrs: cla.Array
    source_boxes: cla.Array
    level_start_source_parent_box_nrs: cla.Array
    source_parent_boxes: cla.Array
    level_start_target_or_target_parent_box_nrs: cla.Array
    target_or_target_parent_boxes: cla.Array
    level_start_target_box_nrs: cla.Array
    target_boxes: cla.Array
    _structural_host: dict[str, np.ndarray]

    @property
    def resident_interaction_list_bytes(self) -> int:
        """Resident device bytes for interaction-list metadata (zero for 1D)."""
        return 0

    @property
    def materialized_csr_bytes(self) -> int:
        """Total materialized CSR bytes on device (zero for 1D dyadic plan)."""
        return 0


def build_1d_dyadic_plan(
    queue: cl.CommandQueue,
    *,
    quad_order: int = 8,
    level: int = 4,
    a: float = -1.0,
    b: float = 1.0,
    refine_predicate: Callable[[float, float, int], bool] | None = None,
    max_refine_steps: int = 4,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a uniform or 2:1-balanced adaptive 1D dyadic FMM plan.

    Parameters
    ----------
    queue:
        OpenCL command queue.
    quad_order:
        Number of Gauss--Legendre quadrature nodes per 1D leaf cell.
    level:
        Initial uniform dyadic refinement level (``>= 2``).
    a, b:
        Interval endpoints with ``b > a``.
    refine_predicate:
        Optional callback ``(center, extent, box_level) -> bool`` marking leaf
        intervals for adaptive refinement (2:1 balance is enforced
        automatically).
    max_refine_steps:
        Maximum adaptive refinement passes when *refine_predicate* is given.

    Returns
    -------
    tuple[NativeFMMPlan, np.ndarray, np.ndarray]
        ``(plan_1d, q_points, q_weights)`` where ``q_points`` and ``q_weights``
        are 1D FP64 arrays of length ``n_leaves * quad_order``.
    """
    from volumential.fmm.native_driver import NativeFMMPlan

    q = int(quad_order)
    base_lev = int(level)
    if base_lev < 2:
        raise ValueError(f"1D dyadic plan requires level >= 2, got {level!r}")
    root_ext = float(b) - float(a)
    if root_ext <= 0.0:
        raise ValueError(f"interval must satisfy b > a, got [{a}, {b}]")

    # Represent active leaves as a set of (lev, coord) tuples.
    leaves: set[tuple[int, int]] = {(base_lev, c) for c in range(1 << base_lev)}
    if refine_predicate is not None:
        for _ in range(int(max_refine_steps)):
            to_split = []
            for lv, c in sorted(leaves):
                ext = root_ext * (0.5**lv)
                ctr = float(a) + (c + 0.5) * ext
                if refine_predicate(ctr, ext, lv):
                    to_split.append((lv, c))
            if not to_split:
                break
            for lv, c in to_split:
                leaves.remove((lv, c))
                leaves.add((lv + 1, 2 * c))
                leaves.add((lv + 1, 2 * c + 1))
            # Enforce strict 2:1 balance across adjacent 1D intervals
            changed = True
            while changed:
                changed = False
                leaf_list = sorted(leaves, key=lambda x: x[0])
                for lv, c in leaf_list:
                    if (lv, c) not in leaves:
                        continue
                    x0 = float(a) + c * root_ext * (0.5**lv)
                    x1 = float(a) + (c + 1) * root_ext * (0.5**lv)
                    need_split = False
                    for lv2, c2 in leaves:
                        if lv2 <= lv + 1:
                            continue
                        ext2 = root_ext * (0.5**lv2)
                        y0 = float(a) + c2 * ext2
                        y1 = float(a) + (c2 + 1) * ext2
                        if (
                            abs(y0 - x1) < 1e-12 * ext2
                            or abs(y1 - x0) < 1e-12 * ext2
                        ):
                            need_split = True
                            break
                    if need_split:
                        leaves.remove((lv, c))
                        leaves.add((lv + 1, 2 * c))
                        leaves.add((lv + 1, 2 * c + 1))
                        changed = True

    # Collect all ancestor boxes up to root (0, 0)
    all_boxes_set: set[tuple[int, int]] = set(leaves)
    for lv, c in list(leaves):
        cl, cc = lv, c
        while cl > 0:
            cl -= 1
            cc >>= 1
            all_boxes_set.add((cl, cc))

    max_lev = max(lv for lv, _ in all_boxes_set)
    nlevels = max_lev + 1
    boxes_by_lev: list[list[int]] = [[] for _ in range(nlevels)]
    for lv, c in all_boxes_set:
        boxes_by_lev[lv].append(c)
    for lv in range(nlevels):
        boxes_by_lev[lv].sort()

    box_id_of: dict[tuple[int, int], int] = {}
    level_starts = np.zeros(nlevels + 1, dtype=np.int32)
    coords_list: list[int] = []
    levels_list: list[int] = []
    centers_list: list[float] = []
    is_leaf_list: list[bool] = []

    for lv in range(nlevels):
        ext = root_ext * (0.5**lv)
        for c in boxes_by_lev[lv]:
            bid = len(coords_list)
            box_id_of[(lv, c)] = bid
            coords_list.append(c)
            levels_list.append(lv)
            centers_list.append(float(a) + (c + 0.5) * ext)
            is_leaf_list.append((lv, c) in leaves)
        level_starts[lv + 1] = len(coords_list)

    nboxes = len(coords_list)
    box_coords = np.asarray(coords_list, dtype=np.int32)[:, None]
    box_levels = np.asarray(levels_list, dtype=np.int32)
    box_centers = np.asarray(centers_list, dtype=np.float64)[None, :]
    parent_box_ids = np.full(nboxes, -1, dtype=np.int32)
    for lv in range(1, nlevels):
        for c in boxes_by_lev[lv]:
            parent_box_ids[box_id_of[(lv, c)]] = box_id_of[(lv - 1, c >> 1)]

    leaf_ids = np.asarray(
        [i for i, flag in enumerate(is_leaf_list) if flag], dtype=np.int32
    )
    nonleaf_ids = np.asarray(
        [i for i, flag in enumerate(is_leaf_list) if not flag], dtype=np.int32
    )
    all_ids = np.arange(nboxes, dtype=np.int32)

    # Place q Gauss-Legendre points in each leaf box
    xi_1d, wi_1d = leggauss(q)
    xi_u = 0.5 * xi_1d
    wi_u = 0.5 * wi_1d
    n_pts = int(leaf_ids.size) * q
    q_pts = np.empty(n_pts, dtype=np.float64)
    q_wts = np.empty(n_pts, dtype=np.float64)
    box_starts = np.zeros(nboxes, dtype=np.int32)
    box_counts = np.zeros(nboxes, dtype=np.int32)

    cursor = 0
    for bid in leaf_ids.tolist():
        ext = root_ext * (0.5 ** int(box_levels[bid]))
        ctr = float(box_centers[0, bid])
        q_pts[cursor : cursor + q] = ctr + ext * xi_u
        q_wts[cursor : cursor + q] = ext * wi_u
        box_starts[bid] = cursor
        box_counts[bid] = q
        cursor += q

    def _level_starts_for(ids_arr: np.ndarray) -> np.ndarray:
        ls = np.zeros(nlevels + 1, dtype=np.int32)
        if ids_arr.size > 0:
            cnts = np.bincount(box_levels[ids_arr], minlength=nlevels)
            np.cumsum(cnts, out=ls[1:])
        return ls

    # Build exact 1D List-1, List-2, List-3, List-4 interaction pairs
    def _touches(b1: int, b2: int) -> bool:
        h1 = root_ext * (0.5 ** int(box_levels[b1]))
        h2 = root_ext * (0.5 ** int(box_levels[b2]))
        c1 = float(box_centers[0, b1])
        c2 = float(box_centers[0, b2])
        return abs(c1 - c2) <= 0.5 * (h1 + h2) + 1e-12 * min(h1, h2)

    l1_t, l1_s = [], []
    for tb in leaf_ids.tolist():
        for sb in leaf_ids.tolist():
            if _touches(tb, sb):
                l1_t.append(tb)
                l1_s.append(sb)

    l2_t, l2_s = [], []
    for lv in range(2, nlevels):
        for ct in boxes_by_lev[lv]:
            tb = box_id_of[(lv, ct)]
            pt = ct >> 1
            for off in (-3, -2, 2, 3):
                cs = ct + off
                if abs((cs >> 1) - pt) <= 1 and (lv, cs) in box_id_of:
                    l2_t.append(tb)
                    l2_s.append(box_id_of[(lv, cs)])

    l3_t, l3_s = [], []
    for tb in leaf_ids.tolist():
        lt = int(box_levels[tb])
        for sb in range(nboxes):
            ls_b = int(box_levels[sb])
            if ls_b <= lt:
                continue
            ps = int(parent_box_ids[sb])
            if not _touches(tb, sb) and _touches(tb, ps):
                l3_t.append(tb)
                l3_s.append(sb)

    l4_t, l4_s = [], []
    for tb in range(1, nboxes):
        lt = int(box_levels[tb])
        pt = int(parent_box_ids[tb])
        for sb in leaf_ids.tolist():
            ls_b = int(box_levels[sb])
            if ls_b >= lt:
                continue
            if not _touches(tb, sb) and _touches(pt, sb):
                l4_t.append(tb)
                l4_s.append(sb)

    def _pair_arrs(ts: list[int], ss: list[int]) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(ts, dtype=np.int32),
            np.asarray(ss, dtype=np.int32),
        )

    geom = DyadicTreeGeometry1D(
        dim=1,
        box_centers=box_centers,
        box_levels=box_levels,
        level_start_box_nrs=level_starts,
        root_origin=np.array([float(a)], dtype=np.float64),
        root_extent=root_ext,
        box_coords=box_coords,
        leaf_box_ids=leaf_ids,
        parent_box_ids=parent_box_ids,
    )
    leaf_lvs = box_levels[leaf_ids]
    leaf_span = int(np.max(leaf_lvs) - np.min(leaf_lvs)) if leaf_lvs.size > 0 else 0
    tplan = DyadicTraversalPlan1D(
        _pair_arrs(l1_t, l1_s),
        _pair_arrs(l2_t, l2_s),
        _pair_arrs(l3_t, l3_s),
        _pair_arrs(l4_t, l4_s),
        n_boxes=nboxes,
        n_leaves=int(leaf_ids.size),
        leaf_level_span=leaf_span,
    )

    pts_dev = cla.to_device(queue, np.ascontiguousarray(q_pts))
    ident_ids = cla.to_device(queue, np.arange(n_pts, dtype=np.int32))
    tree = DyadicTree1D(
        dimensions=1,
        sources_are_targets=True,
        root_extent=root_ext,
        nboxes=nboxes,
        nlevels=nlevels,
        nsources=n_pts,
        ntargets=n_pts,
        level_start_box_nrs=cla.to_device(queue, level_starts),
        box_centers=cla.to_device(queue, np.ascontiguousarray(box_centers)),
        box_levels=cla.to_device(queue, box_levels),
        box_source_starts=cla.to_device(queue, box_starts),
        box_source_counts_nonchild=cla.to_device(queue, box_counts),
        box_target_starts=cla.to_device(queue, box_starts),
        box_target_counts_nonchild=cla.to_device(queue, box_counts),
        sources=(pts_dev,),
        targets=(pts_dev,),
        user_source_ids=ident_ids,
        sorted_target_ids=ident_ids,
    )

    ls_leaf = _level_starts_for(leaf_ids)
    ls_nonleaf = _level_starts_for(nonleaf_ids)
    ls_all = _level_starts_for(all_ids)
    adapter = DyadicTraversalAdapter1D(
        tree=tree,
        queue=queue,
        nlevels=nlevels,
        level_start_source_box_nrs=cla.to_device(queue, ls_leaf),
        source_boxes=cla.to_device(queue, leaf_ids),
        level_start_source_parent_box_nrs=cla.to_device(queue, ls_nonleaf),
        source_parent_boxes=cla.to_device(queue, nonleaf_ids),
        level_start_target_or_target_parent_box_nrs=cla.to_device(queue, ls_all),
        target_or_target_parent_boxes=cla.to_device(queue, all_ids),
        level_start_target_box_nrs=cla.to_device(queue, ls_leaf),
        target_boxes=cla.to_device(queue, leaf_ids),
        _structural_host={
            "level_start_source_box_nrs": ls_leaf,
            "source_boxes": leaf_ids,
            "level_start_source_parent_box_nrs": ls_nonleaf,
            "source_parent_boxes": nonleaf_ids,
            "level_start_target_or_target_parent_box_nrs": ls_all,
            "target_or_target_parent_boxes": all_ids,
            "level_start_target_box_nrs": ls_leaf,
            "target_boxes": leaf_ids,
        },
    )
    plan = NativeFMMPlan(
        traversal=adapter,  # type: ignore[arg-type]
        traversal_plan=tplan,  # type: ignore[arg-type]
        geometry=geom,  # type: ignore[arg-type]
        out_of_core=False,
    )
    return plan, q_pts, q_wts


__all__ = [
    "BesselLevelDeviceOps",
    "DirectConeCSR",
    "DyadicTraversalAdapter1D",
    "DyadicTraversalPlan1D",
    "DyadicTree1D",
    "DyadicTreeGeometry1D",
    "LevelHierarchyPlan",
    "LevelM2LPlan",
    "List4DevicePlan",
    "List34LevelPlan",
    "MergeShiftYPlan",
    "MergeShiftZPlan",
    "MonomialLevelDeviceOps",
    "SVDConePairDeviceOps",
    "SVDLevelDeviceOps",
    "build_1d_dyadic_plan",
    "build_level_m2l_plan",
    "upload_bessel_level_ops",
    "upload_monomial_level_ops",
    "upload_svd_level_ops",
]
