# SPDX-License-Identifier: MIT
"""Device operator uploads, 6-cone CSR/merge-shift plans, and hierarchy plans."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from loopty import Rows

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.traversal import NativeTreeGeometry, TraversalPlan
from volumential.fmm.taylor_m2l.basis import ParsedTaylorKernel
from volumential.fmm.taylor_m2l.operators import (
    MonomialExpOperators,
    SVDOperators,
    TaylorQuadratureRule,
    build_monomial_exp_operators,
    build_svd_operators,
    canonical_list2_cone_tables,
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
    # Per axis (0, 1, 2)
    ring_of_mode_dev: tuple[cla.Array, cla.Array, cla.Array]
    ring_mode_rev_idx_dev: tuple[cla.Array, cla.Array, cla.Array]
    ring_valid_dev: tuple[cla.Array, cla.Array, cla.Array]
    jm_ring_dev: cla.Array
    jm_is_odd_dev: cla.Array
    e2t_reinsch_coeff_dev: tuple[cla.Array, cla.Array, cla.Array]
    e2t_reinsch_sgn_dev: tuple[cla.Array, cla.Array, cla.Array]
    e2t_cos_out_scale_dev: tuple[cla.Array, cla.Array, cla.Array]
    e2t_sin_out_scale_dev: tuple[cla.Array, cla.Array, cla.Array]
    cos_phi_dev: tuple[cla.Array, cla.Array, cla.Array]
    sin_phi_dev: tuple[cla.Array, cla.Array, cla.Array]
    c2_mode_dev: tuple[cla.Array, cla.Array, cla.Array]
    s2_mode_dev: tuple[cla.Array, cla.Array, cla.Array]
    sgn2_mode_dev: tuple[cla.Array, cla.Array, cla.Array]
    coef2_mode_dev: tuple[cla.Array, cla.Array, cla.Array]
    f_dd_pow_dev: tuple[cla.Array, cla.Array, cla.Array]
    dec_pow_dev: tuple[cla.Array, cla.Array, cla.Array]
    u_re_pow_dev: tuple[cla.Array, cla.Array, cla.Array]
    u_im_pow_dev: tuple[cla.Array, cla.Array, cla.Array]
    v_re_pow_dev: tuple[cla.Array, cla.Array, cla.Array]
    v_im_pow_dev: tuple[cla.Array, cla.Array, cla.Array]
    # Per cone (0..5) tiny offset-sign LUTs (98/42/18 entries)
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
    """Device-resident 6-cone SVD operators for one tree level."""

    ops: SVDOperators
    work_dtype: np.dtype[Any]
    extent_scale: float
    cone_pair_dev: tuple[
        SVDConePairDeviceOps, SVDConePairDeviceOps, SVDConePairDeviceOps
    ]
    # Per cone (0..5) quadrant mapping LUTs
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


@dataclass
class LevelM2LPlan:
    """Complete per-level 6-cone M2L plan (supports both ``monomial_exp`` and
    ``svd``).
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


@dataclass
class LevelHierarchyPlan:
    """Cached 8x Walsh--Hadamard octant butterfly M2M/L2L plan for one parent
    level."""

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
    """Encode ``(du, dv, dd)`` integer offsets into separable step-power LUTs."""
    du = offs[:, 0]
    dv = offs[:, 1]
    dd = offs[:, 2]
    du_abs = np.abs(du).astype(np.int32)
    du_sgn = np.where(du < 0, -1.0, 1.0).astype(dt)
    dv_abs = np.abs(dv).astype(np.int32)
    dv_sgn = np.where(dv < 0, -1.0, 1.0).astype(dt)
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
) -> MonomialLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident ``monomial_exp`` tables."""
    dt = np.dtype(work_dtype)
    # Homogeneous Laplace/Biharmonic reuse identical operators across levels up to
    # global_scale!
    b_key = float(f"{float(box_extent):.12g}")
    key = (int(order), kind, b_key, float(kappa), float(tol), dt.str)
    hit = cache.get(key)
    if hit is not None:
        return hit

    ops = build_monomial_exp_operators(
        order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa
    )
    rule = ops.rule
    p = ops.basis.order
    n_m = ops.n_m
    n_rad = ops.n_rad_slots
    if p > 31:
        raise ValueError(
            f"monomial_exp radial binary powers support order <= 31, got {p}"
        )

    # 5-row binary power table [lam^1, lam^2, lam^4, lam^8, lam^16] (clamped to 1
    # for unused high bits so FP32 never overflows) + LSB-first masks over planar
    # channels (2*n_m,) and radial validity mask r_valid_mask[r, c]
    lam_f64 = np.asarray(ops.lam_rho, dtype=np.float64)
    lam_pows = np.ones((5, rule.n_lam), dtype=np.float64)
    for kb in range(5):
        pwr = 1 << kb
        if pwr <= p or kb <= 1:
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
    r_valid_m = np.where((m_arr[None, :] + 2 * r_arr) <= p, 1.0, 0.0).astype(dt)

    # Reversed even (m >= 2) and odd (m >= 1) harmonic orders for Goertzel-Clenshaw
    even_m_rev = np.asarray(list(range((p // 2) * 2, 0, -2)), dtype=np.int32)
    odd_m_rev = np.asarray(
        list(range(((p - 1) // 2) * 2 + 1, 0, -2)), dtype=np.int32
    )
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

    for ax in range(3):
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

        # Reinsch-stabilized Goertzel-Clenshaw parameters for single-launch E2T
        r_coeff = np.empty((rule.n_lam, n_m), dtype=np.float64)
        r_sgn = np.empty((rule.n_lam, n_m), dtype=np.float64)
        c_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        s_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        n_rmax_ax = int(np.max(h_arr))
        rev_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=np.int32)
        val_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=dt)
        for k_ring in range(rule.n_lam):
            s0 = int(starts[k_ring])
            s1 = int(starts[k_ring + 1])
            hk = s1 - s0
            pad = n_rmax_ax - hk
            rev_dense[k_ring, :pad] = s0
            rev_dense[k_ring, pad:] = np.arange(s1 - 1, s0 - 1, -1, dtype=np.int32)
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
        ring_valid_devs.append(
            cla.to_device(queue, np.ascontiguousarray(val_dense))
        )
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

    cone_offs, _, _ = canonical_list2_cone_tables()
    du_abs_l, du_sgn_l, dv_abs_l, dv_sgn_l, dd3_l = [], [], [], [], []
    for c_id in range(6):
        ua, us, va, vs, d3 = _encode_sep_offset_luts(queue, cone_offs[c_id], dt)
        du_abs_l.append(ua)
        du_sgn_l.append(us)
        dv_abs_l.append(va)
        dv_sgn_l.append(vs)
        dd3_l.append(d3)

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
        lam_pows_dev=cla.to_device(
            queue, np.ascontiguousarray(lam_pows, dtype=dt)
        ),
        s_rho_dev=cla.to_device(queue, np.ascontiguousarray(ops.s_rho, dtype=dt)),
        ch_bits_lsb_dev=cla.to_device(queue, np.ascontiguousarray(ch_bits_lsb)),
        m_bits_lsb_dev=cla.to_device(queue, np.ascontiguousarray(m_bits_lsb)),
        r_valid_m_dev=cla.to_device(queue, np.ascontiguousarray(r_valid_m)),
        even_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(even_m_rev)),
        odd_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(odd_m_rev)),
        zero_m_dev=cla.to_device(queue, zero_m),
        zero_mode_dev=cla.to_device(queue, zero_mode),
        ring_of_mode_dev=(ring_of_devs[0], ring_of_devs[1], ring_of_devs[2]),
        ring_mode_rev_idx_dev=(
            ring_rev_idx_devs[0],
            ring_rev_idx_devs[1],
            ring_rev_idx_devs[2],
        ),
        ring_valid_dev=(
            ring_valid_devs[0],
            ring_valid_devs[1],
            ring_valid_devs[2],
        ),
        jm_ring_dev=cla.to_device(queue, np.ascontiguousarray(jm_ring_np)),
        jm_is_odd_dev=cla.to_device(queue, np.ascontiguousarray(jm_is_odd_np)),
        e2t_reinsch_coeff_dev=(e2t_rc_devs[0], e2t_rc_devs[1], e2t_rc_devs[2]),
        e2t_reinsch_sgn_dev=(e2t_rs_devs[0], e2t_rs_devs[1], e2t_rs_devs[2]),
        e2t_cos_out_scale_dev=(e2t_cs_devs[0], e2t_cs_devs[1], e2t_cs_devs[2]),
        e2t_sin_out_scale_dev=(e2t_ss_devs[0], e2t_ss_devs[1], e2t_ss_devs[2]),
        cos_phi_dev=(cos_phi_devs[0], cos_phi_devs[1], cos_phi_devs[2]),
        sin_phi_dev=(sin_phi_devs[0], sin_phi_devs[1], sin_phi_devs[2]),
        c2_mode_dev=(c2_mode_devs[0], c2_mode_devs[1], c2_mode_devs[2]),
        s2_mode_dev=(s2_mode_devs[0], s2_mode_devs[1], s2_mode_devs[2]),
        sgn2_mode_dev=(sgn2_mode_devs[0], sgn2_mode_devs[1], sgn2_mode_devs[2]),
        coef2_mode_dev=(
            coef2_mode_devs[0],
            coef2_mode_devs[1],
            coef2_mode_devs[2],
        ),
        f_dd_pow_dev=(f_dd_devs[0], f_dd_devs[1], f_dd_devs[2]),
        dec_pow_dev=(dec_devs[0], dec_devs[1], dec_devs[2]),
        u_re_pow_dev=(u_re_devs[0], u_re_devs[1], u_re_devs[2]),
        u_im_pow_dev=(u_im_devs[0], u_im_devs[1], u_im_devs[2]),
        v_re_pow_dev=(v_re_devs[0], v_re_devs[1], v_re_devs[2]),
        v_im_pow_dev=(v_im_devs[0], v_im_devs[1], v_im_devs[2]),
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
    )
    cache[key] = built
    return built


def _kernel_axis_refl_signs(
    parsed: ParsedTaylorKernel, axis_pair: int
) -> tuple[float, float, float]:
    """Return kernel reflection parity ``(sgn_u, sgn_v, sgn_d)`` in local cone
    frame."""
    if not parsed.tensor_comps or len(parsed.tensor_comps) != 2:
        return (1.0, 1.0, 1.0)
    ic, jc = parsed.tensor_comps
    g_sgns = [(-1.0 if ((ic == a) != (jc == a)) else 1.0) for a in range(3)]
    if axis_pair == 0:
        return (g_sgns[0], g_sgns[1], g_sgns[2])
    if axis_pair == 1:
        # local (u, v, d) = (z, x, y)
        return (g_sgns[2], g_sgns[0], g_sgns[1])
    # local (u, v, d) = (y, z, x)
    return (g_sgns[1], g_sgns[2], g_sgns[0])


def upload_svd_level_ops(
    queue: cl.CommandQueue,
    order: int,
    parsed: ParsedTaylorKernel,
    box_extent: float,
    tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], SVDLevelDeviceOps],
) -> SVDLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident 6-cone SVD operators."""
    dt = np.dtype(work_dtype)
    eff_ext = 1.0 if parsed.is_homogeneous else float(f"{float(box_extent):.12g}")
    ext_scale = parsed.extent_scale(box_extent) if parsed.is_homogeneous else 1.0
    key = (
        int(order),
        parsed,
        eff_ext,
        float(tol),
        dt.str,
        float(f"{ext_scale:.12g}"),
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    ops = build_svd_operators(order, parsed, tol=tol, box_extent=eff_ext)
    is_cplx = ops.is_complex

    pair_devs: list[SVDConePairDeviceOps] = []
    cached_by_id: dict[int, SVDConePairDeviceOps] = {}
    for ax in range(3):
        cp = ops.cone_pair_ops[ax]
        if id(cp) in cached_by_id and parsed.is_isotropic:
            pair_devs.append(cached_by_id[id(cp)])
            continue
        ks_u, ks_v, ks_d = _kernel_axis_refl_signs(parsed, ax)
        u_sx = (cp.u_sgn_x * ks_u).astype(dt)
        u_sy = (cp.u_sgn_y * ks_v).astype(dt)
        u_sz = (cp.u_sgn_z * ks_d).astype(dt)
        v_sx = cp.v_sgn_x.astype(dt)
        v_sy = cp.v_sgn_y.astype(dt)
        v_sz = cp.v_sgn_z.astype(dt)

        # V^H transposed for coalesced (n_modes, rank) matvec: v_h_t = V.conj()
        v_pos = cp.v_mat.conj()
        v_neg = v_pos * v_sz[None, :]
        # U^T (rank, n_modes) for coalesced lift
        u_pos = cp.u_mat.T
        u_neg = u_pos * u_sz[:, None]
        # C_quad transposed to (32, r_in, r_out)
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

    cone_offs, _, _ = canonical_list2_cone_tables()
    qid_l, fx_l, fy_l = [], [], []
    for c_id in range(6):
        offs = cone_offs[c_id]
        du, dv, dd = offs[:, 0], offs[:, 1], offs[:, 2]
        qid = ((dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)).astype(np.int32)
        fx = (du < 0).astype(np.int32)
        fy = (dv < 0).astype(np.int32)
        qid_l.append(cla.to_device(queue, np.ascontiguousarray(qid)))
        fx_l.append(cla.to_device(queue, np.ascontiguousarray(fx)))
        fy_l.append(cla.to_device(queue, np.ascontiguousarray(fy)))

    built = SVDLevelDeviceOps(
        ops=ops,
        work_dtype=dt,
        extent_scale=float(ext_scale),
        cone_pair_dev=(pair_devs[0], pair_devs[1], pair_devs[2]),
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
) -> LevelM2LPlan:
    """Build per-level 6-cone CSR and optional CGR99 merge-shift plans."""
    lev_start = int(level_start_box_nrs[level])
    lev_stop = int(level_start_box_nrs[level + 1])
    n_lev = lev_stop - lev_start
    if n_lev <= 0 or totp_level_boxes.size == 0:
        empty_cones = tuple(DirectConeCSR(0, None, None) for _ in range(6))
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
        )

    if all_list2_pairs is None:
        all_tgt_ids, all_src_ids = traversal_plan.query_list2_pairs(queue=None)
    else:
        all_tgt_ids, all_src_ids = all_list2_pairs
    lev_mask = (all_tgt_ids >= lev_start) & (all_tgt_ids < lev_stop)
    tgt_ids = all_tgt_ids[lev_mask]
    src_ids = all_src_ids[lev_mask]
    if tgt_ids.size == 0:
        empty_cones = tuple(DirectConeCSR(0, None, None) for _ in range(6))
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
        )

    coords = geometry.box_coords
    d_xyz = coords[tgt_ids] - coords[src_ids]
    keys = ((d_xyz[:, 0] + 3) * 7 + (d_xyz[:, 1] + 3)) * 7 + (d_xyz[:, 2] + 3)
    _, cone_lut, cid_lut = canonical_list2_cone_tables()
    pair_cones = cone_lut[keys]
    pair_cids = cid_lut[keys]
    t_loc = (tgt_ids - lev_start).astype(np.int32)
    s_loc = (src_ids - lev_start).astype(np.int32)

    direct_cones_list: list[DirectConeCSR] = []
    for c_id in range(6):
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
    if (
        use_merge_shift
        and monomial_ops is not None
        and monomial_ops.ops.n_gamma == 2
        and n_lev >= 64
    ):
        lev_coords = coords[lev_start:lev_stop]
        rule = monomial_ops.ops.rule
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
    )


__all__ = [
    "DirectConeCSR",
    "LevelHierarchyPlan",
    "LevelM2LPlan",
    "List4DevicePlan",
    "List34LevelPlan",
    "MergeShiftYPlan",
    "MergeShiftZPlan",
    "MonomialLevelDeviceOps",
    "SVDConePairDeviceOps",
    "SVDLevelDeviceOps",
    "build_level_m2l_plan",
    "upload_monomial_level_ops",
    "upload_svd_level_ops",
]
