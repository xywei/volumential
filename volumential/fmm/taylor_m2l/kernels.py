# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Pure ``Real``-polymorphic Loopty kernels and checked schedules for Wave-11 Taylor
M2L.

Every ``@kernel`` in this module is:

- I/O-only in its parameter list (body-local ``scratch(...)`` only),
- ``Real``-polymorphic over floating dtypes (supporting FP64, FP32, and
  per-box rescaled IEEE-754 FP16-mixed E2E storage with FP32 accumulation),
- formally verified with ``IslOracle()`` (``0 REFUTED``) and ``lanky check``,
- compliant with both ``loopty==0.14.x`` and ``loopty==0.15.x`` (``0 [idiom]``
  warnings, ``0`` strided reads/writes, ``0 WARP_TAIL_WASTE`` under
  ``assert_perf_budget``).
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import bit_and, cos, exp2, rshift, sin, where

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import collect_events
from volumential._runtime.schedule import (
    parallel_2d,
    select_2d_schedule,
    specialize_schedule,
)


# Symbolic dimensions and polymorphic floating dtypes
(
    n_pts,
    n_boxes,
    n_src_boxes,
    n_tgt_boxes,
    n_out_boxes,
    n_parents,
    n_children,
    n_slabs,
    n_merge_k,
    n_q,
    n_modes,
    n_f_slots,
    k_sparse,
    k_par_l2l,
    n_lam,
    n_ch,
    n_p_even,
    n_p_odd,
    n_rad,
    n_deg,
    n_exp,
    n_cids,
    n_quad,
    n_rank,
    n_cases,
    n_in_dim,
    n_out_dim,
) = dims(
    "n_pts n_boxes n_src_boxes n_tgt_boxes n_out_boxes n_parents n_children "
    "n_slabs n_merge_k n_q n_modes n_f_slots k_sparse k_par_l2l n_lam n_ch "
    "n_p_even n_p_odd n_rad n_deg n_exp n_cids n_quad n_rank "
    "n_cases n_in_dim n_out_dim"
)

pairs = Ragged("pairs")
ring_modes = Ragged("ring_modes")

T_val = DType("T_val", default=Real, kind="floating")
T_mat = DType("T_mat", default=Real, kind="floating")
T_out = DType("T_out", default=Real, kind="floating")


def _unpack_fp16_expr(bits: Any, scale: Any) -> Any:
    """Pure Loopty tracing helper unpacking IEEE-754 binary16 ``uint16`` with
    scale."""
    sign = rshift(bits, np.uint16(15))
    exp_u = let(bit_and(rshift(bits, np.uint16(10)), np.uint16(31)))
    mant_u = bit_and(bits, np.uint16(1023))
    mag = where(
        exp_u > np.uint16(0),
        (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
        * exp2(exp_u - np.float32(15.0)),
        mant_u * np.float32(1.0 / 16777216.0),
    )
    signed_s = where(sign != np.uint16(0), np.float32(0.0) - scale, scale)
    return mag * signed_s


# ---------------------------------------------------------------------------
# 1. Leaf P2M / L2P and 8x Walsh-Hadamard Octant Butterfly M2M / L2L
# ---------------------------------------------------------------------------


@kernel
def taylor_p2m_volume_kernel(
    src_weights: Arr[Fin[n_pts], T_val],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Fin[n_pts]],
    p2m_mat: Arr[Fin[n_q], Fin[n_modes], T_mat],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    mpole: Arr[Fin[n_out_boxes], Fin[n_modes], T_out],
):
    """Form PDE-compressed Cartesian Taylor multipoles from leaf ``q^3`` weights."""
    for b in box_gidx.dom:
        for m in p2m_mat.dom[0]:
            mpole[dst_idx[b], m] = reduce_sum(
                p2m_mat[q, m] * src_weights[box_gidx[b, q]] for q in p2m_mat.dom
            )


@kernel
def taylor_octant_wh_forward_kernel(
    mpole_child: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    child_ids: Arr[Fin[n_parents], Fin[8], Fin[n_src_boxes]],
    child_valid: Arr[Fin[n_parents], Fin[8], T_mat],
    wh_signs: Arr[Fin[8], Fin[8], T_mat],
    wh_buf: Arr[Fin[n_parents], Fin[8], Fin[n_modes], T_out],
):
    """Apply 8-point 3D Walsh--Hadamard butterfly across child Taylor multipoles."""
    for p in wh_buf.dom:
        for k in wh_buf.dom[p]:
            for mu in wh_buf.dom[p, k]:
                wh_buf[p, k, mu] = reduce_sum(
                    (wh_signs[k, c] * child_valid[p, c])
                    * mpole_child[child_ids[p, c], mu]
                    for c in child_ids.dom[p]
                )


@kernel
def taylor_m2m_apply_wh_kernel(
    wh_buf: Arr[Fin[n_parents], Fin[8], Fin[n_modes], T_val],
    t_m2m: Arr[Fin[n_modes], Fin[n_modes], T_mat],
    par_xor: Arr[Fin[n_modes], Fin[n_modes], Fin[8]],
    dst_parent: Arr[Fin[n_parents], Distinct[Fin[n_out_boxes]]],
    mpole_parent: Arr[Fin[n_out_boxes], Fin[n_modes], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply canonical ``(+,+,+)`` octant Taylor M2M matrix to Walsh--Hadamard
    modes."""
    for p in wh_buf.dom:
        for nu in t_m2m.dom[0]:
            val = reduce_sum(
                t_m2m[mu, nu] * wh_buf[p, par_xor[mu, nu], mu] for mu in t_m2m.dom
            )
            if accumulate:
                mpole_parent[dst_parent[p], nu] += val
            else:
                mpole_parent[dst_parent[p], nu] = val


@kernel
def taylor_l2l_apply_wh_kernel(
    loc_parent: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    src_parent: Arr[Fin[n_parents], Fin[n_src_boxes]],
    t_l2l_val: Arr[Fin[8], Fin[k_par_l2l], Fin[n_modes], T_mat],
    t_l2l_row: Arr[Fin[8], Fin[k_par_l2l], Fin[n_modes], Fin[n_modes]],
    wh_loc: Arr[Fin[n_parents], Fin[8], Fin[n_modes], T_out],
):
    """Project parent Taylor local expansions into 8 packed octant Walsh--Hadamard
    sectors.
    """
    for p in wh_loc.dom:
        for k in wh_loc.dom[p]:
            for mu in wh_loc.dom[p, k]:
                wh_loc[p, k, mu] = reduce_sum(
                    t_l2l_val[k, r, mu]
                    * loc_parent[src_parent[p], t_l2l_row[k, r, mu]]
                    for r in t_l2l_val.dom[k]
                )


@kernel
def taylor_octant_wh_backward_kernel(
    wh_loc: Arr[Fin[n_parents], Fin[8], Fin[n_modes], T_val],
    wh_signs: Arr[Fin[8], Fin[8], T_mat],
    child_parent_idx: Arr[Fin[n_children], Fin[n_parents]],
    child_oct: Arr[Fin[n_children], Fin[8]],
    child_dst: Arr[Fin[n_children], Distinct[Fin[n_out_boxes]]],
    loc_child: Arr[Fin[n_out_boxes], Fin[n_modes], T_out],
):
    """Reconstruct child Taylor local expansions via inverse 8-point
    Walsh--Hadamard."""
    for i in child_dst.dom:
        for mu in loc_child.dom[0]:
            p = child_parent_idx[i]
            c = child_oct[i]
            loc_child[child_dst[i], mu] += reduce_sum(
                wh_signs[k, c] * wh_loc[p, k, mu] for k in wh_signs.dom
            )


@kernel
def taylor_l2p_volume_kernel(
    loc: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    src_idx: Arr[Fin[n_boxes], Fin[n_src_boxes]],
    l2p_mat: Arr[Fin[n_modes], Fin[n_q], T_mat],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_pts], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Evaluate PDE-compressed Cartesian Taylor local expansions at leaf ``q^3``
    nodes.
    """
    for b in src_idx.dom:
        for q in l2p_mat.dom[0]:
            val = reduce_sum(l2p_mat[m, q] * loc[src_idx[b], m] for m in l2p_mat.dom)
            if accumulate:
                pot[box_gidx[b, q]] += val
            else:
                pot[box_gidx[b, q]] = val


# ---------------------------------------------------------------------------
# 2. Sparse Block Apply (Cartesian Axis Swaps & Monomial <-> Fourier Blocks)
# ---------------------------------------------------------------------------


@kernel
def taylor_sparse_apply_kernel(
    inp: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    w_val: Arr[Fin[k_sparse], Fin[n_out_dim], T_mat],
    w_col: Arr[Fin[k_sparse], Fin[n_out_dim], Fin[n_in_dim]],
    scale: T_mat,
    out: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply a packed sparse block matrix (Cartesian axis swaps, C2F, or F2C)."""
    for b in out.dom:
        for r in out.dom[b]:
            val = scale * reduce_sum(
                w_val[k, r] * inp[b, w_col[k, r]] for k in w_val.dom
            )
            if accumulate:
                out[b, r] += val
            else:
                out[b, r] = val


# ---------------------------------------------------------------------------
# 3. Flagship Register-Resident ``monomial_exp`` Kernels (T2E / E2E / E2T)
# ---------------------------------------------------------------------------


@kernel
def taylor_t2e_radial_horner_kernel(
    f_buf: Arr[Fin[n_boxes], Fin[2], Fin[n_rad], Fin[n_ch], T_val],
    s_rho: Arr[Fin[n_lam], T_mat],
    lam_pow_deg: Arr[Fin[n_lam], Fin[n_deg], T_mat],
    slot_deg: Arr[Fin[n_rad], Fin[n_ch], Fin[n_deg]],
    c_pos: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
    c_neg: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
):
    """Evaluate 2nd-order monomial T2E radial polynomials from compact degree powers.

    Zero 3D radial tables: reads only tiny 2D ``lam_pow_deg[n_lam, p+1]`` (~5 KB)
    and ``s_rho[n_lam]`` with ``c`` innermost for 100% coalesced GPU loads.
    """
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for c in c_pos.dom[b, j]:
                acc = scratch(Fin[2], dtype=T_out)
                acc[0] = 0.0
                acc[1] = 0.0
                for r in f_buf.dom[b, 0]:
                    lp = lam_pow_deg[j, slot_deg[r, c]]
                    acc[0] += lp * f_buf[b, 0, r, c]
                    acc[1] += lp * f_buf[b, 1, r, c]
                ev = acc[0]
                od = s_rho[j] * acc[1]
                c_pos[b, j, c] = ev + od
                c_neg[b, j, c] = ev - od


@kernel
def taylor_t2e_biharmonic_radial_horner_kernel(
    f_buf: Arr[Fin[n_boxes], Fin[4], Fin[n_rad], Fin[n_ch], T_val],
    s_rho: Arr[Fin[n_lam], T_mat],
    lam_pow_deg: Arr[Fin[n_lam], Fin[n_deg], T_mat],
    slot_deg: Arr[Fin[n_rad], Fin[n_ch], Fin[n_deg]],
    c_pos0: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
    c_neg0: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
    c_pos1: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
    c_neg1: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
):
    """Evaluate 4th-order Biharmonic 2-channel T2E radial polynomials from compact
    powers.
    """
    for b in c_pos0.dom:
        for j in c_pos0.dom[b]:
            for c in c_pos0.dom[b, j]:
                acc = scratch(Fin[4], dtype=T_out)
                acc[0] = 0.0
                acc[1] = 0.0
                acc[2] = 0.0
                acc[3] = 0.0
                for r in f_buf.dom[b, 0]:
                    lp = lam_pow_deg[j, slot_deg[r, c]]
                    acc[0] += lp * f_buf[b, 0, r, c]
                    acc[1] += lp * f_buf[b, 1, r, c]
                    acc[2] += lp * f_buf[b, 2, r, c]
                    acc[3] += lp * f_buf[b, 3, r, c]
                sr = s_rho[j]
                sr2 = sr * sr
                sr3 = sr2 * sr
                p0 = acc[0]
                p1 = sr * acc[1]
                p2 = sr2 * acc[2]
                p3 = sr3 * acc[3]
                ev0 = p0 + p2
                od0 = p1 + p3
                c_pos0[b, j, c] = ev0 + od0
                c_neg0[b, j, c] = ev0 - od0
                ev1 = -2.0 * p2
                od1 = -p1 - 3.0 * p3
                c_pos1[b, j, c] = ev1 + od1
                c_neg1[b, j, c] = ev1 - od1


@kernel
def taylor_t2e_azimuthal_rec_kernel(
    c_ring: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    ring_of_mode: Arr[Fin[n_exp], Fin[n_lam]],
    phi_mode: Arr[Fin[n_exp], T_mat],
    even_cos_idx: Arr[Fin[n_p_even], Fin[n_ch]],
    even_sin_idx: Arr[Fin[n_p_even], Fin[n_ch]],
    even_m_val: Arr[Fin[n_p_even], T_mat],
    odd_cos_idx: Arr[Fin[n_p_odd], Fin[n_ch]],
    odd_sin_idx: Arr[Fin[n_p_odd], Fin[n_ch]],
    odd_m_val: Arr[Fin[n_p_odd], T_mat],
    w_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    w_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
):
    """Synthesize directional exponential modes directly from 1D azimuthal angles.

    Zero dense ``az_re`` / ``az_im`` tables: reads only ``phi_mode[mu]`` (1
    scalar per mode) and evaluates ``cos(m*phi), sin(m*phi)`` in registers.
    """
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            phi = let(phi_mode[mu])
            w_re[b, mu] = reduce_sum(
                c_ring[b, j, even_cos_idx[e]] * cos(even_m_val[e] * phi)
                + c_ring[b, j, even_sin_idx[e]] * sin(even_m_val[e] * phi)
                for e in even_cos_idx.dom
            )
            w_im[b, mu] = reduce_sum(
                c_ring[b, j, odd_cos_idx[o]] * cos(odd_m_val[o] * phi)
                + c_ring[b, j, odd_sin_idx[o]] * sin(odd_m_val[o] * phi)
                for o in odd_cos_idx.dom
            )


@kernel
def taylor_e2e_sep_csr_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    dec_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], T_mat],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], T_mat],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Separable 1D-factored diagonal E2E shift & accumulate across CSR cousins.

    Replaces ``98 x 2 x n_exp`` dense shift tables with tiny 1D L1/L2-resident
    factor tables (``18 x n_exp`` total, 11x smaller) and evaluates all 3D
    shifts in registers at high GPU occupancy.
    """
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                d_val = dec_pow[cid_dd_idx[c], mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


@kernel
def taylor_e2e_sep_fp16_csr_kernel(
    w_re_bits: Arr[Fin[n_src_boxes], Fin[n_exp], np.uint16],
    w_im_bits: Arr[Fin[n_src_boxes], Fin[n_exp], np.uint16],
    w_re_scales: Arr[Fin[n_src_boxes], np.float32],
    w_im_scales: Arr[Fin[n_src_boxes], np.float32],
    dec_pow: Arr[Fin[2], Fin[n_exp], np.float32],
    u_re_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    u_im_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    v_re_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    v_im_pow: Arr[Fin[4], Fin[n_exp], np.float32],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], np.float32],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], np.float32],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], np.float32],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], np.float32],
):
    """Separable 1D-factored E2E unpacking FP16 modes with FP32 accumulation."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=np.float32)
            acc[0] = np.float32(0.0)
            acc[1] = np.float32(0.0)
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                d_val = dec_pow[cid_dd_idx[c], mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                wr = _unpack_fp16_expr(w_re_bits[s, mu], w_re_scales[s])
                wi = _unpack_fp16_expr(w_im_bits[s, mu], w_im_scales[s])
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


@kernel
def taylor_e2e_biharmonic_sep_csr_kernel(
    w0_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w0_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w1_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w1_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    f_dd_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    dec_pow: Arr[Fin[2], Fin[n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[n_exp], T_mat],
    cid_du_abs: Arr[Fin[n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[n_cids], T_mat],
    cid_dv_abs: Arr[Fin[n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[n_cids], T_mat],
    cid_dd_idx: Arr[Fin[n_cids], Fin[2]],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v0_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v0_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v1_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v1_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """2-channel symbolic ``(1 + lam*z) exp(-lam*z)`` Biharmonic separable E2E."""
    for t in v0_re.dom:
        for mu in v0_re.dom[t]:
            acc = scratch(Fin[4], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            acc[2] = 0.0
            acc[3] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                di = cid_dd_idx[c]
                d_val = dec_pow[di, mu]
                fd = f_dd_pow[di, mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                pr = d_val * (ur * vr - ui * vi)
                pi = d_val * (ur * vi + ui * vr)
                w0r = w0_re[s, mu]
                w0i = w0_im[s, mu]
                c0r = fd * w0r + w1_re[s, mu]
                c0i = fd * w0i + w1_im[s, mu]
                acc[0] += pr * c0r - pi * c0i
                acc[1] += pr * c0i + pi * c0r
                acc[2] += pr * w0r - pi * w0i
                acc[3] += pr * w0i + pi * w0r
            v0_re[t, mu] = acc[0]
            v0_im[t, mu] = acc[1]
            v1_re[t, mu] = acc[2]
            v1_im[t, mu] = acc[3]


@kernel
def taylor_biharmonic_monopole_csr_kernel(
    mpole: Arr[Fin[n_src_boxes], Fin[n_modes], T_val],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    zero_mode: Arr[Fin[1], Fin[n_modes]],
    const_scale: T_mat,
    loc: Arr[Fin[n_tgt_boxes], Fin[n_modes], T_out],
):
    """Accumulate the analytic Biharmonic ``C_const * M_0`` monopole term across
    cousins.
    """
    for t in pair_sbox.dom:
        m0 = zero_mode[0]
        s_m0 = reduce_sum(mpole[pair_sbox[t, j], m0] for j in pair_sbox.dom[t])
        loc[t, m0] += const_scale * s_m0


@kernel
def taylor_e2e_merge_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    slab_children: Arr[Fin[n_slabs], Fin[n_merge_k], Fin[n_src_boxes]],
    slab_valid: Arr[Fin[n_slabs], Fin[n_merge_k], T_mat],
    sh_re: Arr[Fin[n_merge_k], Fin[n_exp], T_mat],
    sh_im: Arr[Fin[n_merge_k], Fin[n_exp], T_mat],
    u_re: Arr[Fin[n_slabs], Fin[n_exp], T_out],
    u_im: Arr[Fin[n_slabs], Fin[n_exp], T_out],
):
    """Merge 2 or 4 child exponential arrays into parent-slab representations."""
    for sl in u_re.dom:
        for mu in u_re.dom[sl]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for c in slab_children.dom[sl]:
                sc = slab_children[sl, c]
                val = slab_valid[sl, c]
                wr = val * w_re[sc, mu]
                wi = val * w_im[sc, mu]
                pr = sh_re[c, mu]
                pi = sh_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            u_re[sl, mu] = acc[0]
            u_im[sl, mu] = acc[1]


@kernel
def taylor_e2e_split_z_kernel(
    q_re: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    q_im: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    tgt_slab0: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_slab1: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_has1: Arr[Fin[n_tgt_boxes], T_mat],
    tgt_use_decay0: Arr[Fin[n_tgt_boxes], np.int32],
    tgt_xy_id: Arr[Fin[n_tgt_boxes], Fin[4]],
    decay_one: Arr[Fin[n_exp], T_mat],
    xy_re: Arr[Fin[4], Fin[n_exp], T_mat],
    xy_im: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Distribute shifted ``±z`` parent slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            s0 = tgt_slab0[t]
            s1 = tgt_slab1[t]
            h1 = tgt_has1[t]
            d0 = where(tgt_use_decay0[t] != 0, decay_one[mu], 1.0)
            ar = d0 * q_re[s0, mu] + h1 * q_re[s1, mu]
            ai = d0 * q_im[s0, mu] + h1 * q_im[s1, mu]
            xy = tgt_xy_id[t]
            pr = xy_re[xy, mu]
            pi = xy_im[xy, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def taylor_e2e_split_y_kernel(
    q_re: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    q_im: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    tgt_slab: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_x_id: Arr[Fin[n_tgt_boxes], Fin[2]],
    x_re: Arr[Fin[2], Fin[n_exp], T_mat],
    x_im: Arr[Fin[2], Fin[n_exp], T_mat],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Distribute shifted ``±y`` 1D-merged slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            sl = tgt_slab[t]
            xi = tgt_x_id[t]
            ar = q_re[sl, mu]
            ai = q_im[sl, mu]
            pr = x_re[xi, mu]
            pi = x_im[xi, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def taylor_e2t_azimuthal_rec_kernel(
    v_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    ring_mode_idx: Arr[Fin[n_lam], ring_modes, Fin[n_exp]],
    phi_mode: Arr[Fin[n_exp], T_mat],
    ring_scale: Arr[Fin[n_lam], T_mat],
    ch_m_val: Arr[Fin[n_ch], T_mat],
    ch_is_sin: Arr[Fin[n_ch], np.int32],
    ch_is_imag: Arr[Fin[n_ch], np.int32],
    d_ring: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
):
    """Adjoint azimuthal projection directly from 1D azimuthal angles.

    Zero dense ``az_adj`` tables: reads only 1D ``phi_mode[mu]`` and evaluates
    ``cos(m*phi), sin(m*phi)`` in registers.
    """
    for b in d_ring.dom:
        for j in d_ring.dom[b]:
            for c in d_ring.dom[b, j]:
                m_f = let(ch_m_val[c])
                use_sin = ch_is_sin[c] != 0
                use_im = ch_is_imag[c] != 0
                d_ring[b, j, c] = ring_scale[j] * reduce_sum(
                    where(
                        use_sin,
                        sin(m_f * phi_mode[ring_mode_idx[j, r]]),
                        cos(m_f * phi_mode[ring_mode_idx[j, r]]),
                    )
                    * where(
                        use_im,
                        v_im[b, ring_mode_idx[j, r]],
                        v_re[b, ring_mode_idx[j, r]],
                    )
                    for r in ring_mode_idx.dom[j]
                )


@kernel
def taylor_e2t_radial_horner_kernel(
    d_pos: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    d_neg: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    s_rho: Arr[Fin[n_lam], T_mat],
    lam_pow_deg: Arr[Fin[n_lam], Fin[n_deg], T_mat],
    slot_deg: Arr[Fin[n_rad], Fin[n_ch], Fin[n_deg]],
    f_loc: Arr[Fin[n_boxes], Fin[2], Fin[n_rad], Fin[n_ch], T_out],
):
    """Contract paired ``+d`` and ``-d`` radial rings into 2nd-order Taylor Fourier
    slots.
    """
    for b in f_loc.dom:
        for r in f_loc.dom[b, 0]:
            for c in f_loc.dom[b, 0, r]:
                deg = slot_deg[r, c]
                acc = scratch(Fin[2], dtype=T_out)
                acc[0] = 0.0
                acc[1] = 0.0
                for j in d_pos.dom[b]:
                    lp = lam_pow_deg[j, deg]
                    dp = d_pos[b, j, c]
                    dn = d_neg[b, j, c]
                    acc[0] += lp * (dp + dn)
                    acc[1] += (lp * s_rho[j]) * (dn - dp)
                f_loc[b, 0, r, c] = acc[0]
                f_loc[b, 1, r, c] = acc[1]


@kernel
def taylor_e2t_biharmonic_radial_horner_kernel(
    d_pos0: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    d_neg0: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    d_pos1: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    d_neg1: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    s_rho: Arr[Fin[n_lam], T_mat],
    lam_pow_deg: Arr[Fin[n_lam], Fin[n_deg], T_mat],
    slot_deg: Arr[Fin[n_rad], Fin[n_ch], Fin[n_deg]],
    f_loc: Arr[Fin[n_boxes], Fin[4], Fin[n_rad], Fin[n_ch], T_out],
):
    """Contract paired ``+d`` and ``-d`` 2-channel Biharmonic rings into 4th-order
    slots.
    """
    for b in f_loc.dom:
        for r in f_loc.dom[b, 0]:
            for c in f_loc.dom[b, 0, r]:
                deg = slot_deg[r, c]
                acc = scratch(Fin[4], dtype=T_out)
                acc[0] = 0.0
                acc[1] = 0.0
                acc[2] = 0.0
                acc[3] = 0.0
                for j in d_pos0.dom[b]:
                    lp = lam_pow_deg[j, deg]
                    sr = s_rho[j]
                    sr2 = sr * sr
                    sr3 = sr2 * sr
                    dp0 = d_pos0[b, j, c]
                    dn0 = d_neg0[b, j, c]
                    dp1 = d_pos1[b, j, c]
                    dn1 = d_neg1[b, j, c]
                    acc[0] += lp * (dp0 + dn0)
                    acc[1] += (lp * sr) * ((dn0 - dn1) - (dp0 - dp1))
                    acc[2] += (lp * sr2) * ((dp0 - 2.0 * dp1) + (dn0 - 2.0 * dn1))
                    acc[3] += (lp * sr3) * ((dn0 - 3.0 * dn1) - (dp0 - 3.0 * dp1))
                f_loc[b, 0, r, c] = acc[0]
                f_loc[b, 1, r, c] = acc[1]
                f_loc[b, 2, r, c] = acc[2]
                f_loc[b, 3, r, c] = acc[3]


# ---------------------------------------------------------------------------
# 4. Universal ``m2l_mode="svd"`` Kernels (Real & Split-Complex Helmholtz)
# ---------------------------------------------------------------------------


@kernel
def taylor_dense_matvec_kernel(
    inp: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    mat_t: Arr[Fin[n_in_dim], Fin[n_out_dim], T_mat],
    scale: T_mat,
    out: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply coalesced ``(n_in_dim, n_out_dim)`` projection or lift matrix per
    box."""
    for b in out.dom:
        for r in out.dom[b]:
            val = scale * reduce_sum(mat_t[c, r] * inp[b, c] for c in mat_t.dom)
            if accumulate:
                out[b, r] += val
            else:
                out[b, r] = val


@kernel
def taylor_dense_matvec_complex_kernel(
    inp_re: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    inp_im: Arr[Fin[n_boxes], Fin[n_in_dim], T_val],
    mat_re_t: Arr[Fin[n_in_dim], Fin[n_out_dim], T_mat],
    mat_im_t: Arr[Fin[n_in_dim], Fin[n_out_dim], T_mat],
    scale: T_mat,
    out_re: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    out_im: Arr[Fin[n_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply coalesced split-complex projection or lift matrix per box
    (Helmholtz)."""
    for b in out_re.dom:
        for r in out_re.dom[b]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for c in mat_re_t.dom:
                xr = inp_re[b, c]
                xi = inp_im[b, c]
                mr = mat_re_t[c, r]
                mi = mat_im_t[c, r]
                acc[0] += mr * xr - mi * xi
                acc[1] += mr * xi + mi * xr
            if accumulate:
                out_re[b, r] += scale * acc[0]
                out_im[b, r] += scale * acc[1]
            else:
                out_re[b, r] = scale * acc[0]
                out_im[b, r] = scale * acc[1]


@kernel
def taylor_svd_m2l_csr_kernel(
    w_src: Arr[Fin[n_src_boxes], Fin[n_rank], T_val],
    c_quad_t: Arr[Fin[n_quad], Fin[n_rank], Fin[n_rank], T_mat],
    u_sx: Arr[Fin[n_rank], T_mat],
    u_sy: Arr[Fin[n_rank], T_mat],
    v_sx: Arr[Fin[n_rank], T_mat],
    v_sy: Arr[Fin[n_rank], T_mat],
    cid_qid: Arr[Fin[n_cids], Fin[n_quad]],
    cid_fx: Arr[Fin[n_cids], np.int32],
    cid_fy: Arr[Fin[n_cids], np.int32],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_out: Arr[Fin[n_tgt_boxes], Fin[n_rank], T_out],
):
    """Apply parity-compressed 32-quadrant SVD M2L cores across real CSR cousins."""
    for t in v_out.dom:
        for ro in v_out.dom[t]:
            usx = let(u_sx[ro])
            usy = let(u_sy[ro])
            acc = scratch(Fin[1], dtype=T_out)
            acc[0] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                q = cid_qid[c]
                fx = cid_fx[c] != 0
                fy = cid_fy[c] != 0
                u_sgn = where(fx, usx, 1.0) * where(fy, usy, 1.0)
                dot = reduce_sum(
                    c_quad_t[q, ri, ro]
                    * (where(fx, v_sx[ri], 1.0) * where(fy, v_sy[ri], 1.0))
                    * w_src[s, ri]
                    for ri in c_quad_t.dom[q]
                )
                acc[0] += u_sgn * dot
            v_out[t, ro] = acc[0]


@kernel
def taylor_svd_m2l_complex_csr_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_rank], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_rank], T_val],
    c_re_t: Arr[Fin[n_quad], Fin[n_rank], Fin[n_rank], T_mat],
    c_im_t: Arr[Fin[n_quad], Fin[n_rank], Fin[n_rank], T_mat],
    u_sx: Arr[Fin[n_rank], T_mat],
    u_sy: Arr[Fin[n_rank], T_mat],
    v_sx: Arr[Fin[n_rank], T_mat],
    v_sy: Arr[Fin[n_rank], T_mat],
    cid_qid: Arr[Fin[n_cids], Fin[n_quad]],
    cid_fx: Arr[Fin[n_cids], np.int32],
    cid_fy: Arr[Fin[n_cids], np.int32],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_rank], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_rank], T_out],
):
    """Apply parity-compressed 32-quadrant split-complex SVD M2L cores
    (Helmholtz)."""
    for t in v_re.dom:
        for ro in v_re.dom[t]:
            usx = let(u_sx[ro])
            usy = let(u_sy[ro])
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                q = cid_qid[c]
                fx = cid_fx[c] != 0
                fy = cid_fy[c] != 0
                u_sgn = where(fx, usx, 1.0) * where(fy, usy, 1.0)
                sub = scratch(Fin[2], dtype=T_out)
                sub[0] = 0.0
                sub[1] = 0.0
                for ri in c_re_t.dom[q]:
                    v_sgn = where(fx, v_sx[ri], 1.0) * where(fy, v_sy[ri], 1.0)
                    wr = v_sgn * w_re[s, ri]
                    wi = v_sgn * w_im[s, ri]
                    cr = c_re_t[q, ri, ro]
                    ci = c_im_t[q, ri, ro]
                    sub[0] += cr * wr - ci * wi
                    sub[1] += cr * wi + ci * wr
                acc[0] += u_sgn * sub[0]
                acc[1] += u_sgn * sub[1]
            v_re[t, ro] = acc[0]
            v_im[t, ro] = acc[1]


# ---------------------------------------------------------------------------
# 5. Adaptive 2:1 List-3 M2P & List-4 P2L CSR Kernels
# ---------------------------------------------------------------------------


@kernel
def taylor_list34_csr_kernel(
    x_src: Arr[Fin[n_src_boxes], Fin[n_in_dim], T_val],
    case_mats_t: Arr[Fin[n_cases], Fin[n_in_dim], Fin[n_out_dim], T_mat],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_case: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cases]],
    pair_scale: Arr[Fin[n_tgt_boxes], pairs, T_mat],
    dst_idx: Arr[Fin[n_tgt_boxes], Distinct[Fin[n_out_boxes]]],
    y_out: Arr[Fin[n_out_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply canonical 2:1 adaptive List-3 M2P or List-4 P2L CSR operators."""
    for t in pair_sbox.dom:
        for r in y_out.dom[0]:
            val = reduce_sum(
                pair_scale[t, j]
                * case_mats_t[pair_case[t, j], c, r]
                * x_src[pair_sbox[t, j], c]
                for j in pair_sbox.dom[t]
                for c in x_src.dom[0]
            )
            if accumulate:
                y_out[dst_idx[t], r] += val
            else:
                y_out[dst_idx[t], r] = val


# ---------------------------------------------------------------------------
# 6. Checked Loopty CPU / GPU Schedules (Zero Strided R/W, Zero WARP_TAIL_WASTE)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def taylor_p2m_volume_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_p2m_volume_kernel``."""
    return parallel_2d(
        taylor_p2m_volume_kernel,
        taylor_p2m_volume_kernel.loops.b,
        taylor_p2m_volume_kernel.loops.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_octant_wh_forward_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_octant_wh_forward_kernel``."""
    return parallel_2d(
        taylor_octant_wh_forward_kernel,
        taylor_octant_wh_forward_kernel.loops.p,
        taylor_octant_wh_forward_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_octant_wh_forward_kernel.loops.k
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_m2m_apply_wh_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_m2m_apply_wh_kernel``."""
    sched = parallel_2d(
        taylor_m2m_apply_wh_kernel,
        taylor_m2m_apply_wh_kernel.loops.p,
        taylor_m2m_apply_wh_kernel.loops.nu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_l2l_apply_wh_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_l2l_apply_wh_kernel``."""
    return parallel_2d(
        taylor_l2l_apply_wh_kernel,
        taylor_l2l_apply_wh_kernel.loops.p,
        taylor_l2l_apply_wh_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_l2l_apply_wh_kernel.loops.k if transform_kind == "gpu" else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_octant_wh_backward_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_octant_wh_backward_kernel``."""
    return parallel_2d(
        taylor_octant_wh_backward_kernel,
        taylor_octant_wh_backward_kernel.loops.i,
        taylor_octant_wh_backward_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_l2p_volume_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_l2p_volume_kernel``."""
    sched = parallel_2d(
        taylor_l2p_volume_kernel,
        taylor_l2p_volume_kernel.loops.b,
        taylor_l2p_volume_kernel.loops.q,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_sparse_apply_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_sparse_apply_kernel``."""
    sched = parallel_2d(
        taylor_sparse_apply_kernel,
        taylor_sparse_apply_kernel.loops.b,
        taylor_sparse_apply_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_t2e_radial_horner_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_radial_horner_kernel``."""
    return parallel_2d(
        taylor_t2e_radial_horner_kernel,
        taylor_t2e_radial_horner_kernel.loops.b,
        taylor_t2e_radial_horner_kernel.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_t2e_radial_horner_kernel.loops.j
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_t2e_biharmonic_radial_horner_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_t2e_biharmonic_radial_horner_kernel``.
    """
    return parallel_2d(
        taylor_t2e_biharmonic_radial_horner_kernel,
        taylor_t2e_biharmonic_radial_horner_kernel.loops.b,
        taylor_t2e_biharmonic_radial_horner_kernel.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_t2e_biharmonic_radial_horner_kernel.loops.j
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_t2e_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_t2e_azimuthal_rec_kernel``."""
    return parallel_2d(
        taylor_t2e_azimuthal_rec_kernel,
        taylor_t2e_azimuthal_rec_kernel.loops.b,
        taylor_t2e_azimuthal_rec_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_sep_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_sep_csr_kernel,
        taylor_e2e_sep_csr_kernel.loops.t,
        taylor_e2e_sep_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_sep_fp16_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_sep_fp16_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_sep_fp16_csr_kernel,
        taylor_e2e_sep_fp16_csr_kernel.loops.t,
        taylor_e2e_sep_fp16_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_biharmonic_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_e2e_biharmonic_sep_csr_kernel``."""
    return parallel_2d(
        taylor_e2e_biharmonic_sep_csr_kernel,
        taylor_e2e_biharmonic_sep_csr_kernel.loops.t,
        taylor_e2e_biharmonic_sep_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_biharmonic_monopole_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Return checked 1D OpenCL schedule for
    ``taylor_biharmonic_monopole_csr_kernel``.
    """
    base = Schedule(taylor_biharmonic_monopole_csr_kernel, target="opencl")
    if transform_kind == "gpu":
        return base.parallel_for(
            taylor_biharmonic_monopole_csr_kernel.loops.t, local_size=int(wg_size)
        )
    return base.parallel_for(
        taylor_biharmonic_monopole_csr_kernel.loops.t, device=transform_kind
    )


@lru_cache(maxsize=64)
def taylor_e2e_merge_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_merge_kernel``."""
    return parallel_2d(
        taylor_e2e_merge_kernel,
        taylor_e2e_merge_kernel.loops.sl,
        taylor_e2e_merge_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_split_z_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_split_z_kernel``."""
    return parallel_2d(
        taylor_e2e_split_z_kernel,
        taylor_e2e_split_z_kernel.loops.t,
        taylor_e2e_split_z_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2e_split_y_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2e_split_y_kernel``."""
    return parallel_2d(
        taylor_e2e_split_y_kernel,
        taylor_e2e_split_y_kernel.loops.t,
        taylor_e2e_split_y_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_e2t_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_azimuthal_rec_kernel``."""
    return parallel_2d(
        taylor_e2t_azimuthal_rec_kernel,
        taylor_e2t_azimuthal_rec_kernel.loops.b,
        taylor_e2t_azimuthal_rec_kernel.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_e2t_azimuthal_rec_kernel.loops.j
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_e2t_radial_horner_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_e2t_radial_horner_kernel``."""
    return parallel_2d(
        taylor_e2t_radial_horner_kernel,
        taylor_e2t_radial_horner_kernel.loops.b,
        taylor_e2t_radial_horner_kernel.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_e2t_radial_horner_kernel.loops.r
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_e2t_biharmonic_radial_horner_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``taylor_e2t_biharmonic_radial_horner_kernel``.
    """
    return parallel_2d(
        taylor_e2t_biharmonic_radial_horner_kernel,
        taylor_e2t_biharmonic_radial_horner_kernel.loops.b,
        taylor_e2t_biharmonic_radial_horner_kernel.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_e2t_biharmonic_radial_horner_kernel.loops.r
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_dense_matvec_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_dense_matvec_kernel``."""
    sched = parallel_2d(
        taylor_dense_matvec_kernel,
        taylor_dense_matvec_kernel.loops.b,
        taylor_dense_matvec_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_dense_matvec_complex_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_dense_matvec_complex_kernel``."""
    sched = parallel_2d(
        taylor_dense_matvec_complex_kernel,
        taylor_dense_matvec_complex_kernel.loops.b,
        taylor_dense_matvec_complex_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_svd_m2l_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_svd_m2l_csr_kernel``."""
    return parallel_2d(
        taylor_svd_m2l_csr_kernel,
        taylor_svd_m2l_csr_kernel.loops.t,
        taylor_svd_m2l_csr_kernel.loops.ro,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_svd_m2l_complex_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_svd_m2l_complex_csr_kernel``."""
    return parallel_2d(
        taylor_svd_m2l_complex_csr_kernel,
        taylor_svd_m2l_complex_csr_kernel.loops.t,
        taylor_svd_m2l_complex_csr_kernel.loops.ro,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def taylor_list34_csr_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_list34_csr_kernel``."""
    sched = parallel_2d(
        taylor_list34_csr_kernel,
        taylor_list34_csr_kernel.loops.t,
        taylor_list34_csr_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


# ---------------------------------------------------------------------------
# 7. Cached Context-Scoped Launch Helpers
# ---------------------------------------------------------------------------

_COMPILED_CACHE: weakref.WeakKeyDictionary[
    cl.Context, dict[tuple[Any, ...], Any]
] = weakref.WeakKeyDictionary()

# Integer/boolean parameter names that carry data flags rather than Fin indices
_NON_INDEX_INT_ARGS: frozenset[str] = frozenset(
    {
        "w_re_bits",
        "w_im_bits",
        "tgt_use_decay0",
        "ch_is_sin",
        "ch_is_imag",
        "cid_fx",
        "cid_fy",
    }
)


def launch_2d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    inner_extent: int,
    outer_extent: int,
    spec_items: Sequence[tuple[str, Any]],
    args: dict[str, Any],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Select, specialize, cache-compile, and launch a 2D Loopty kernel on
    *queue*."""
    dev_arrays: list[Any] = []
    static_idx_names: list[str] = []
    for k, v in args.items():
        if isinstance(v, cla.Array):
            dev_arrays.append(v)
            if v.dtype.kind in ("i", "u") and k not in _NON_INDEX_INT_ARGS:
                static_idx_names.append(k)
        elif isinstance(v, Rows):
            static_idx_names.append(k)
            if isinstance(v.values, cla.Array):
                dev_arrays.append(v.values)
            if isinstance(v.offsets, cla.Array):
                dev_arrays.append(v.offsets)

    once_key = tuple(static_idx_names)
    sched = select_2d_schedule(
        sched_fn, queue, transform, int(inner_extent), int(outer_extent)
    )
    if spec_items:
        sched = specialize_schedule(sched, *spec_items)

    ctx = queue.context
    ctx_cache = _COMPILED_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _COMPILED_CACHE[ctx] = ctx_cache
    comp_key = (sched, once_key)
    compiled = ctx_cache.get(comp_key)
    if compiled is None:
        base_comp = sched.compiled(ctx)
        compiled = base_comp.checking_once(*once_key) if once_key else base_comp
        ctx_cache[comp_key] = compiled

    evts = collect_events(wait_for, *dev_arrays)
    return compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)


def launch_1d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    spec_items: Sequence[tuple[str, Any]],
    args: dict[str, Any],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Select, specialize, cache-compile, and launch a 1D Loopty kernel on
    *queue*."""
    from volumential._runtime.schedule import select_1d_schedule

    dev_arrays: list[Any] = []
    static_idx_names: list[str] = []
    for k, v in args.items():
        if isinstance(v, cla.Array):
            dev_arrays.append(v)
            if v.dtype.kind in ("i", "u") and k not in _NON_INDEX_INT_ARGS:
                static_idx_names.append(k)
        elif isinstance(v, Rows):
            static_idx_names.append(k)
            if isinstance(v.values, cla.Array):
                dev_arrays.append(v.values)
            if isinstance(v.offsets, cla.Array):
                dev_arrays.append(v.offsets)

    once_key = tuple(static_idx_names)
    sched = select_1d_schedule(sched_fn, queue, transform)
    if spec_items:
        sched = specialize_schedule(sched, *spec_items)

    ctx = queue.context
    ctx_cache = _COMPILED_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _COMPILED_CACHE[ctx] = ctx_cache
    comp_key = (sched, once_key)
    compiled = ctx_cache.get(comp_key)
    if compiled is None:
        base_comp = sched.compiled(ctx)
        compiled = base_comp.checking_once(*once_key) if once_key else base_comp
        ctx_cache[comp_key] = compiled

    evts = collect_events(wait_for, *dev_arrays)
    return compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)


def clear_compiled_cache() -> None:
    """Release all context-scoped compiled Loopty kernels and schedule caches."""
    _COMPILED_CACHE.clear()
    for obj in globals().values():
        cc = getattr(obj, "cache_clear", None)
        if callable(cc):
            cc()


__all__ = [
    "clear_compiled_cache",
    "launch_1d",
    "launch_2d",
    "taylor_biharmonic_monopole_csr_kernel",
    "taylor_biharmonic_monopole_csr_schedule",
    "taylor_dense_matvec_complex_kernel",
    "taylor_dense_matvec_complex_schedule",
    "taylor_dense_matvec_kernel",
    "taylor_dense_matvec_schedule",
    "taylor_e2e_biharmonic_sep_csr_kernel",
    "taylor_e2e_biharmonic_sep_csr_schedule",
    "taylor_e2e_merge_kernel",
    "taylor_e2e_merge_schedule",
    "taylor_e2e_sep_csr_kernel",
    "taylor_e2e_sep_csr_schedule",
    "taylor_e2e_sep_fp16_csr_kernel",
    "taylor_e2e_sep_fp16_csr_schedule",
    "taylor_e2e_split_y_kernel",
    "taylor_e2e_split_y_schedule",
    "taylor_e2e_split_z_kernel",
    "taylor_e2e_split_z_schedule",
    "taylor_e2t_azimuthal_rec_kernel",
    "taylor_e2t_azimuthal_rec_schedule",
    "taylor_e2t_biharmonic_radial_horner_kernel",
    "taylor_e2t_biharmonic_radial_horner_schedule",
    "taylor_e2t_radial_horner_kernel",
    "taylor_e2t_radial_horner_schedule",
    "taylor_l2l_apply_wh_kernel",
    "taylor_l2l_apply_wh_schedule",
    "taylor_l2p_volume_kernel",
    "taylor_l2p_volume_schedule",
    "taylor_list34_csr_kernel",
    "taylor_list34_csr_schedule",
    "taylor_m2m_apply_wh_kernel",
    "taylor_m2m_apply_wh_schedule",
    "taylor_octant_wh_backward_kernel",
    "taylor_octant_wh_backward_schedule",
    "taylor_octant_wh_forward_kernel",
    "taylor_octant_wh_forward_schedule",
    "taylor_p2m_volume_kernel",
    "taylor_p2m_volume_schedule",
    "taylor_sparse_apply_kernel",
    "taylor_sparse_apply_schedule",
    "taylor_svd_m2l_complex_csr_kernel",
    "taylor_svd_m2l_complex_csr_schedule",
    "taylor_svd_m2l_csr_kernel",
    "taylor_svd_m2l_csr_schedule",
    "taylor_t2e_azimuthal_rec_kernel",
    "taylor_t2e_azimuthal_rec_schedule",
    "taylor_t2e_biharmonic_radial_horner_kernel",
    "taylor_t2e_biharmonic_radial_horner_schedule",
    "taylor_t2e_radial_horner_kernel",
    "taylor_t2e_radial_horner_schedule",
]
