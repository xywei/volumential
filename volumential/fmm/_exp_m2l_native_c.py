# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Loopty Native-C AVX-512 OpenMP CPU backend for 3D :mod:`exp_m2l`.

Compiles verified, zero-refuted :mod:`loopty` ``Schedule(..., target="c")``
kernels directly into cached native shared libraries via
:mod:`volumential._runtime.native_c_backend` and runs every 3D ``ExpM2L`` stage
(uniform & adaptive 2:1, ``fp64`` / ``fp32`` / ``fp16_mixed``, direct CSR &
CGR99 merge-and-shift) directly on host NumPy buffers with zero PyOpenCL /
PoCL dispatch overhead.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from weakref import WeakKeyDictionary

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
from loopty.math import bit_and, exp2, rshift, where

from volumential._runtime.device import inner_opencl_context, to_host
from volumential._runtime.native_c_backend import (
    DIRECT_CALLS,
    DirectCalls,
    HostScratchPool,
    NativeCKernel,
    compile_native_c_kernel,
    per_box_rescale_native_c,
)


def _unpack_fp16_expr(bits: Any, scale: Any) -> Any:
    """Pure Loopty tracing helper unpacking IEEE-754 binary16 ``uint16``."""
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
# 1. CPU Unit-Stride AVX-512 Loopty Kernels for 3D ExpM2L
# ---------------------------------------------------------------------------

(
    _n_boxes_e,
    _n_g_e,
    _n_gp_e,
    _n_gp8_e,
    _n_par_e,
    _n_par8_e,
    _n_par_box_e,
    _n_ch_box_e,
    _n_act_ch_e,
    _n_src_e,
    _n_tgt_e,
    _n_slabs_e,
    _n_merge_k_e,
    _n_lam_e,
    _n_sh_e,
    _n_sh_ev_e,
    _n_sh_od_e,
    _n_deg_e,
    _n_bw_e,
    _k_rad_e,
    _k_rad_o,
    _n_ch_e,
    _n_ch_re_e,
    _n_ch_im_e,
    _n_exp_e,
    _n_cids_e,
    _n_ftz_e,
    _n_one_e,
) = dims(
    "n_boxes_e n_g_e n_gp_e n_gp8_e n_par_e n_par8_e n_par_box_e n_ch_box_e "
    "n_act_ch_e n_src_e n_tgt_e n_slabs_e n_merge_k_e n_lam_e n_sh_e "
    "n_sh_ev_e n_sh_od_e n_deg_e n_bw_e k_rad_e "
    "k_rad_o n_ch_e n_ch_re_e n_ch_im_e n_exp_e n_cids_e n_ftz_e n_one_e"
)

_pairs_e = Ragged("pairs_e")
_ring_modes_e = Ragged("ring_modes_e")
_rad_ev_e = Ragged("rad_ev_e")
_rad_od_e = Ragged("rad_od_e")
_rsr_nnz_dyt_e = Ragged("rsr_nnz_dyt_e")
_rsr_nnz_dy_e = Ragged("rsr_nnz_dy_e")
_rsr_nnz_z_e = Ragged("rsr_nnz_z_e")
_rsr_nnz_ev_e = Ragged("rsr_nnz_ev_e")
_rsr_nnz_od_e = Ragged("rsr_nnz_od_e")
_rsr_par_ch_e = Ragged("rsr_par_ch_e")
_rsr_nnz_c_e = Ragged("rsr_nnz_c_e")
_rsr_nnz_ct_e = Ragged("rsr_nnz_ct_e")
_rsr_nnz_tz_e = Ragged("rsr_nnz_tz_e")
_rsr_nnz_tzev_e = Ragged("rsr_nnz_tzev_e")
_rsr_nnz_tzod_e = Ragged("rsr_nnz_tzod_e")
_rsr_slot_e = Ragged("rsr_slot_e")

#: L1-friendly scratch capacities for even/odd packed radial harmonics.
_TILED_SH_HALF_BUCKETS: tuple[int, ...] = (64, 160, 320, 600)
_MAX_TILED_SH_HALF: int = _TILED_SH_HALF_BUCKETS[-1]

#: L1-friendly scratch capacities for real/imag azimuthal channel halves.
_TILED_CH_HALF_BUCKETS: tuple[int, ...] = (32, 64, 128)
_DEFAULT_TILED_CH_HALF: int = _TILED_CH_HALF_BUCKETS[0]

#: L1-friendly scratch capacities for box-tiled Wigner axis rotations.
_WIGNER_SH_BUCKETS: tuple[int, ...] = (128, 400, 700, 1400)
_DEFAULT_WIGNER_SH: int = _WIGNER_SH_BUCKETS[1]

#: L1/L2-resident per-parent scratch capacities for fused 4-diagonal RSR M2M/L2L.
_RSR_SH_BUCKETS: tuple[int, ...] = (128, 400, 700, 1400, 2704)
_MAX_RSR_SH: int = _RSR_SH_BUCKETS[-1]

#: L1/L2-resident scratch buckets for fused lockstep cyclic 8->4->2->1 RSR.
_CYCLIC_SH_BUCKETS: tuple[int, ...] = (128, 400, 700, 1400, 2500)
_MAX_CYCLIC_SH: int = _CYCLIC_SH_BUCKETS[-1]

#: GPU workgroup ``__local`` shared-memory ``(n_deg, n_ch)`` buckets (< 48 KiB).
_GPU_CYCLIC_DEG_BUCKETS_F64: tuple[tuple[int, int], ...] = (
    (11, 21),
    (15, 29),
    (19, 37),
)
_GPU_CYCLIC_DEG_BUCKETS_F32: tuple[tuple[int, int], ...] = (
    (11, 21),
    (15, 29),
    (19, 37),
    (25, 49),
)


def _select_tiled_sh_half_cap(n_sh_ev: int, n_sh_od: int) -> int | None:
    """Return the smallest scratch bucket covering *n_sh_ev* and *n_sh_od*."""
    need = max(int(n_sh_ev), int(n_sh_od))
    for cap in _TILED_SH_HALF_BUCKETS:
        if need <= cap:
            return cap
    return None


def _select_tiled_ch_half_cap(n_ch_re: int, n_ch_im: int) -> int | None:
    """Return the smallest scratch bucket covering *n_ch_re* and *n_ch_im*."""
    need = max(int(n_ch_re), int(n_ch_im))
    for cap in _TILED_CH_HALF_BUCKETS:
        if need <= cap:
            return cap
    return None


def _select_wigner_sh_cap(n_sh: int) -> int | None:
    """Return the smallest L1 scratch bucket covering *n_sh* for tiled Wigner."""
    need = int(n_sh)
    for cap in _WIGNER_SH_BUCKETS:
        if need <= cap:
            return cap
    return None


def _select_rsr_sh_cap(n_sh: int) -> int | None:
    """Return the smallest L1/L2 scratch bucket covering *n_sh*."""
    need = int(n_sh)
    for cap in _RSR_SH_BUCKETS:
        if need <= cap:
            return cap
    return None


def _select_cyclic_sh_cap(n_sh: int) -> tuple[int, int] | None:
    """Return ``(max_sh, tile_p)`` for fused cyclic CPU RSR covering *n_sh*."""
    need = int(n_sh)
    for cap in _CYCLIC_SH_BUCKETS:
        if need <= cap:
            tile_p = 8 if cap <= 1400 else 4
            return cap, tile_p
    return None


def _select_gpu_cyclic_deg_cap(
    order: int, dt: np.dtype[Any]
) -> tuple[int, int] | None:
    """Return the smallest GPU ``__local`` ``(n_deg_cap, n_ch_cap)`` bucket."""
    buckets = (
        _GPU_CYCLIC_DEG_BUCKETS_F32
        if dt == np.dtype(np.float32)
        else _GPU_CYCLIC_DEG_BUCKETS_F64
    )
    need_deg = int(order) + 1
    need_ch = 2 * int(order) + 1
    for deg_cap, ch_cap in buckets:
        if need_deg <= deg_cap and need_ch <= ch_cap:
            return deg_cap, ch_cap
    return None


_T_val_e = DType("T_val_e", default=Real, kind="floating")
_T_mat_e = DType("T_mat_e", default=Real, kind="floating")
_T_out_e = DType("T_out_e", default=Real, kind="floating")


@kernel
def exp_rsr_m2m_fused_cpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_val_e],
    child_ids: Arr[Fin[_n_par_e], Fin[8], Fin[_n_ch_box_e]],
    child_valid: Arr[Fin[_n_par_e], Fin[8], _T_mat_e],
    oct_pos_lut: Arr[Fin[4], Fin[8]],
    oct_neg_lut: Arr[Fin[4], Fin[8]],
    dk_signs: Arr[Fin[4], Fin[_n_sh_e], _T_mat_e],
    s_inv: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_cos: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_sin: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_partner: Arr[Fin[_n_sh_e], Fin[_n_sh_e]],
    dy_t_col: Arr[Fin[_n_sh_e], _rsr_nnz_dyt_e, Fin[_n_sh_e]],
    dy_t_val: Arr[Fin[_n_sh_e], _rsr_nnz_dyt_e, _T_mat_e],
    z_m2m_col: Arr[Fin[_n_sh_e], _rsr_nnz_z_e, Fin[_n_sh_e]],
    z_m2m_val: Arr[Fin[_n_sh_e], _rsr_nnz_z_e, _T_mat_e],
    row_eo: Arr[Fin[_n_sh_e], Fin[2]],
    dy_col: Arr[Fin[_n_sh_e], _rsr_nnz_dy_e, Fin[_n_sh_e]],
    dy_val: Arr[Fin[_n_sh_e], _rsr_nnz_dy_e, _T_mat_e],
    dst_parent: Arr[Fin[_n_par_e], Distinct[Fin[_n_par_box_e]]],
    mpole_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_out_e],
    *,
    max_sh: Const[int] = _MAX_RSR_SH,
):
    """Fused per-parent L1/L2-resident :math:`O(p^3)` 4-diagonal RSR M2M."""
    for p in child_ids.dom:
        if _n_sh_e <= max_sh:
            eo_in = scratch((max_sh, 8), dtype=_T_out_e)
            eo_rot = scratch((max_sh, 2, 4), dtype=_T_out_e)
            z_out = scratch((max_sh, 4), dtype=_T_out_e)
            par_rot = scratch((max_sh, 4), dtype=_T_out_e)

            # Stage 1: gather 8 children into 4 opposite-diagonal even/odd pairs
            # + R_z(-pi/4)^T.
            for k in oct_pos_lut.dom:
                op = oct_pos_lut[k]
                on = oct_neg_lut[k]
                c_pos = child_ids[p, op]
                v_pos = let(child_valid[p, op])
                c_neg = child_ids[p, on]
                v_neg = let(child_valid[p, on])
                for mu in rz_cos.dom:
                    pt = rz_partner[mu]
                    sp_mu = dk_signs[k, mu]
                    sn_mu = sp_mu * s_inv[mu]
                    mp_mu = v_pos * mpole_child[c_pos, mu] * sp_mu
                    mn_mu = v_neg * mpole_child[c_neg, mu] * sn_mu
                    e_mu = mp_mu + mn_mu
                    o_mu = mp_mu - mn_mu
                    sp_pt = dk_signs[k, pt]
                    sn_pt = sp_pt * s_inv[pt]
                    mp_pt = v_pos * mpole_child[c_pos, pt] * sp_pt
                    mn_pt = v_neg * mpole_child[c_neg, pt] * sn_pt
                    e_pt = mp_pt + mn_pt
                    o_pt = mp_pt - mn_pt
                    ca = rz_cos[mu]
                    sa = rz_sin[mu]
                    eo_in[mu, k] = ca * e_mu - sa * e_pt
                    eo_in[mu, k + 4] = ca * o_mu - sa * o_pt

            # Stage 2: D_y^T CSR (8-wide 512-bit AVX-512 FMA over even+odd lanes)
            for r1 in dy_t_col.dom:
                acc8 = scratch(Fin[8], dtype=_T_out_e)
                for d0 in acc8.dom:
                    acc8[d0] = 0.0
                for j1 in dy_t_col.dom[r1]:
                    c1 = dy_t_col[r1, j1]
                    v1 = let(dy_t_val[r1, j1])
                    for d1 in acc8.dom:
                        acc8[d1] += v1 * eo_in[c1, d1]
                for d1s in oct_pos_lut.dom:
                    eo_rot[r1, 0, d1s] = acc8[d1s]
                    eo_rot[r1, 1, d1s] = acc8[d1s + 4]

            # Stage 3: axial Z(+r_0) CSR (4-wide AVX-512 FMA, even/odd parity)
            for r2 in z_m2m_col.dom:
                eo = row_eo[r2]
                acc4_z = scratch(Fin[4], dtype=_T_out_e)
                for d20 in acc4_z.dom:
                    acc4_z[d20] = 0.0
                for j2 in z_m2m_col.dom[r2]:
                    c2 = z_m2m_col[r2, j2]
                    v2 = let(z_m2m_val[r2, j2])
                    for d2 in acc4_z.dom:
                        acc4_z[d2] += v2 * eo_rot[c2, eo, d2]
                for d2s in acc4_z.dom:
                    z_out[r2, d2s] = acc4_z[d2s]

            # Stage 4: D_y CSR (4-wide AVX-512 FMA over 4 diagonals)
            for r3 in dy_col.dom:
                acc4_p = scratch(Fin[4], dtype=_T_out_e)
                for d30 in acc4_p.dom:
                    acc4_p[d30] = 0.0
                for j3 in dy_col.dom[r3]:
                    c3 = dy_col[r3, j3]
                    v3 = let(dy_val[r3, j3])
                    for d3 in acc4_p.dom:
                        acc4_p[d3] += v3 * z_out[c3, d3]
                for d3s in acc4_p.dom:
                    par_rot[r3, d3s] = acc4_p[d3s]

            # Stage 5: R_z(+pi/4) + D_k + sum over 4 diagonals -> mpole_parent
            dp = dst_parent[p]
            for r4 in rz_cos.dom:
                pt4 = rz_partner[r4]
                ca4 = let(rz_cos[r4])
                sa4 = let(rz_sin[r4])
                mpole_parent[dp, r4] += reduce_sum(
                    dk_signs[k4, r4]
                    * (ca4 * par_rot[r4, k4] + sa4 * par_rot[pt4, k4])
                    for k4 in oct_pos_lut.dom
                )


@kernel
def exp_rsr_l2l_fused_cpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_val_e],
    src_parent: Arr[Fin[_n_par_e], Fin[_n_par_box_e]],
    dk_signs: Arr[Fin[4], Fin[_n_sh_e], _T_mat_e],
    rz_cos: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_sin: Arr[Fin[_n_sh_e], _T_mat_e],
    rz_partner: Arr[Fin[_n_sh_e], Fin[_n_sh_e]],
    dy_t_col: Arr[Fin[_n_sh_e], _rsr_nnz_dyt_e, Fin[_n_sh_e]],
    dy_t_val: Arr[Fin[_n_sh_e], _rsr_nnz_dyt_e, _T_mat_e],
    z_ev_col: Arr[Fin[_n_sh_e], _rsr_nnz_ev_e, Fin[_n_sh_e]],
    z_ev_val: Arr[Fin[_n_sh_e], _rsr_nnz_ev_e, _T_mat_e],
    z_od_col: Arr[Fin[_n_sh_e], _rsr_nnz_od_e, Fin[_n_sh_e]],
    z_od_val: Arr[Fin[_n_sh_e], _rsr_nnz_od_e, _T_mat_e],
    dy_col: Arr[Fin[_n_sh_e], _rsr_nnz_dy_e, Fin[_n_sh_e]],
    dy_val: Arr[Fin[_n_sh_e], _rsr_nnz_dy_e, _T_mat_e],
    oct_signs: Arr[Fin[8], Fin[_n_sh_e], _T_mat_e],
    oct_to_k: Arr[Fin[8], Fin[4]],
    oct_odd_sgn: Arr[Fin[8], _T_mat_e],
    par_child_dst: Arr[Fin[_n_par_e], _rsr_par_ch_e, Distinct[Fin[_n_ch_box_e]]],
    par_child_oct: Arr[Fin[_n_par_e], _rsr_par_ch_e, Fin[8]],
    loc_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_out_e],
    *,
    max_sh: Const[int] = _MAX_RSR_SH,
):
    """Fused per-parent L1/L2-resident exact-transpose 4-diagonal RSR L2L."""
    for p in src_parent.dom:
        if _n_sh_e <= max_sh:
            par_in = scratch((max_sh, 4), dtype=_T_out_e)
            par_rot = scratch((max_sh, 4), dtype=_T_out_e)
            eo_out = scratch((max_sh, 8), dtype=_T_out_e)
            ch_rot = scratch((max_sh, 2, 4), dtype=_T_out_e)

            # Stage 1: gather parent local across 4 diagonals + R_z(-pi/4)^T D_k
            sp = src_parent[p]
            for r0 in rz_cos.dom:
                pt0 = rz_partner[r0]
                ca0 = let(rz_cos[r0])
                sa0 = let(rz_sin[r0])
                lr0 = let(loc_parent[sp, r0])
                lp0 = let(loc_parent[sp, pt0])
                for k0 in dk_signs.dom:
                    par_in[r0, k0] = ca0 * (dk_signs[k0, r0] * lr0) - sa0 * (
                        dk_signs[k0, pt0] * lp0
                    )

            # Stage 2: D_y^T CSR (4-wide AVX-512 FMA)
            for r1 in dy_t_col.dom:
                acc4_r = scratch(Fin[4], dtype=_T_out_e)
                for d10 in acc4_r.dom:
                    acc4_r[d10] = 0.0
                for j1 in dy_t_col.dom[r1]:
                    c1 = dy_t_col[r1, j1]
                    v1 = let(dy_t_val[r1, j1])
                    for d1 in acc4_r.dom:
                        acc4_r[d1] += v1 * par_in[c1, d1]
                for d1s in acc4_r.dom:
                    par_rot[r1, d1s] = acc4_r[d1s]

            # Stage 3: adjoint Z_ev^T & Z_od^T CSR (4-wide + 4-wide -> 8 lanes)
            for r2 in z_ev_col.dom:
                acc_ev = scratch(Fin[4], dtype=_T_out_e)
                acc_od = scratch(Fin[4], dtype=_T_out_e)
                for d20 in acc_ev.dom:
                    acc_ev[d20] = 0.0
                    acc_od[d20] = 0.0
                for je in z_ev_col.dom[r2]:
                    ce = z_ev_col[r2, je]
                    ve = let(z_ev_val[r2, je])
                    for d_ev in acc_ev.dom:
                        acc_ev[d_ev] += ve * par_rot[ce, d_ev]
                for jo in z_od_col.dom[r2]:
                    co = z_od_col[r2, jo]
                    vo = let(z_od_val[r2, jo])
                    for d_od in acc_od.dom:
                        acc_od[d_od] += vo * par_rot[co, d_od]
                for d2s in acc_ev.dom:
                    eo_out[r2, d2s] = acc_ev[d2s]
                    eo_out[r2, d2s + 4] = acc_od[d2s]

            # Stage 4: D_y CSR (8-wide 512-bit AVX-512 FMA over even+odd lanes)
            for r3 in dy_col.dom:
                acc8 = scratch(Fin[8], dtype=_T_out_e)
                for d30 in acc8.dom:
                    acc8[d30] = 0.0
                for j3 in dy_col.dom[r3]:
                    c3 = dy_col[r3, j3]
                    v3 = let(dy_val[r3, j3])
                    for d3 in acc8.dom:
                        acc8[d3] += v3 * eo_out[c3, d3]
                for d3s in dk_signs.dom:
                    ch_rot[r3, 0, d3s] = acc8[d3s]
                    ch_rot[r3, 1, d3s] = acc8[d3s + 4]

            # Stage 5: R_z(+pi/4) + opposite-pair recombine -> active children
            for ic in par_child_dst.dom[p]:
                dst = par_child_dst[p, ic]
                oc = par_child_oct[p, ic]
                k_ch = oct_to_k[oc]
                s_odd = let(oct_odd_sgn[oc])
                for mu in loc_child.dom[dst]:
                    pt_m = rz_partner[mu]
                    ca_m = rz_cos[mu]
                    sa_m = rz_sin[mu]
                    ue = ca_m * ch_rot[mu, 0, k_ch] + sa_m * ch_rot[pt_m, 0, k_ch]
                    uo = ca_m * ch_rot[mu, 1, k_ch] + sa_m * ch_rot[pt_m, 1, k_ch]
                    loc_child[dst, mu] += oct_signs[oc, mu] * (ue + s_odd * uo)


@kernel
def exp_rsr_cyclic_m2m_cpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_val_e],
    child_ids: Arr[Fin[_n_gp_e], Fin[tile_p], Fin[8], Fin[_n_ch_box_e]],  # noqa: F821
    child_valid: Arr[Fin[_n_gp_e], Fin[tile_p], Fin[8], _T_mat_e],  # noqa: F821
    tz_col: Arr[Fin[_n_sh_e], _rsr_nnz_tz_e, Fin[_n_sh_e]],
    tz_val: Arr[Fin[_n_sh_e], _rsr_nnz_tz_e, _T_mat_e],
    c_col: Arr[Fin[_n_sh_e], _rsr_nnz_c_e, Fin[_n_sh_e]],
    c_val: Arr[Fin[_n_sh_e], _rsr_nnz_c_e, _T_mat_e],
    sz_par: Arr[Fin[_n_sh_e], Fin[2]],
    sz_sign: Arr[Fin[_n_sh_e], _T_mat_e],
    half_pow: Arr[Fin[_n_sh_e], _T_mat_e],
    dst_parent: Arr[
        Fin[_n_gp_e], Fin[tile_p], Distinct[Fin[_n_par_box_e]]  # noqa: F821
    ],
    mpole_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_out_e],
    *,
    tile_p: Const[int] = 8,
    max_sh: Const[int] = _MAX_CYCLIC_SH,
):
    """Fused ``tile_p``-lockstep AVX-512 cyclic ``8 -> 4 -> 2 -> 1`` M2M
    (``4.67 p^3`` FMAs/parent, ``tile_p``x L1 reuse of ``C'`` and ``T_z``).
    """
    for g in child_ids.dom:
        if _n_sh_e <= max_sh:
            buf4 = scratch((4, max_sh, tile_p), dtype=_T_out_e)
            buf2 = scratch((2, max_sh, tile_p), dtype=_T_out_e)

            # Stage 1: z-collapse (8 children -> 4 xy slots) with 2^{-ell} scaling
            for s1 in buf4.dom:
                w_eo1 = scratch((max_sh, 2, tile_p), dtype=_T_out_e)
                tmp1 = scratch((max_sh, tile_p), dtype=_T_out_e)
                for tp1 in child_ids.dom[g]:
                    cp = child_ids[g, tp1, s1]
                    vp = let(child_valid[g, tp1, s1])
                    cn = child_ids[g, tp1, s1 + 4]
                    vn = let(child_valid[g, tp1, s1 + 4])
                    for mu1 in sz_sign.dom:
                        hp = half_pow[mu1]
                        a_p = vp * hp * mpole_child[cp, mu1]
                        a_n = vn * hp * sz_sign[mu1] * mpole_child[cn, mu1]
                        w_eo1[mu1, 0, tp1] = a_p + a_n
                        w_eo1[mu1, 1, tp1] = a_p - a_n
                for r1a in tz_col.dom:
                    eo1 = sz_par[r1a]
                    for d10 in child_ids.dom[g]:
                        tmp1[r1a, d10] = 0.0
                    for j1a in tz_col.dom[r1a]:
                        col1a = tz_col[r1a, j1a]
                        val1a = let(tz_val[r1a, j1a])
                        for d1a in child_ids.dom[g]:
                            tmp1[r1a, d1a] += val1a * w_eo1[col1a, eo1, d1a]
                for r1b in c_col.dom:
                    for d11 in child_ids.dom[g]:
                        buf4[s1, r1b, d11] = 0.0
                    for j1b in c_col.dom[r1b]:
                        col1b = c_col[r1b, j1b]
                        val1b = let(c_val[r1b, j1b])
                        for d1b in child_ids.dom[g]:
                            buf4[s1, r1b, d1b] += val1b * tmp1[col1b, d1b]

            # Stage 2: y-collapse (4 -> 2 x slots)
            for s2 in buf2.dom:
                w_eo2 = scratch((max_sh, 2, tile_p), dtype=_T_out_e)
                tmp2 = scratch((max_sh, tile_p), dtype=_T_out_e)
                for mu2 in sz_sign.dom:
                    sgn2 = let(sz_sign[mu2])
                    for d2g in child_ids.dom[g]:
                        bp = buf4[s2, mu2, d2g]
                        bn = sgn2 * buf4[s2 + 2, mu2, d2g]
                        w_eo2[mu2, 0, d2g] = bp + bn
                        w_eo2[mu2, 1, d2g] = bp - bn
                for r2a in tz_col.dom:
                    eo2 = sz_par[r2a]
                    for d20 in child_ids.dom[g]:
                        tmp2[r2a, d20] = 0.0
                    for j2a in tz_col.dom[r2a]:
                        col2a = tz_col[r2a, j2a]
                        val2a = let(tz_val[r2a, j2a])
                        for d2a in child_ids.dom[g]:
                            tmp2[r2a, d2a] += val2a * w_eo2[col2a, eo2, d2a]
                for r2b in c_col.dom:
                    for d21 in child_ids.dom[g]:
                        buf2[s2, r2b, d21] = 0.0
                    for j2b in c_col.dom[r2b]:
                        col2b = c_col[r2b, j2b]
                        val2b = let(c_val[r2b, j2b])
                        for d2b in child_ids.dom[g]:
                            buf2[s2, r2b, d2b] += val2b * tmp2[col2b, d2b]

            # Stage 3: x-collapse (2 -> 1 parent) + accumulate into mpole_parent
            w_eo3 = scratch((max_sh, 2, tile_p), dtype=_T_out_e)
            tmp3 = scratch((max_sh, tile_p), dtype=_T_out_e)
            for mu3 in sz_sign.dom:
                sgn3 = let(sz_sign[mu3])
                for d3g in child_ids.dom[g]:
                    xp = buf2[0, mu3, d3g]
                    xn = sgn3 * buf2[1, mu3, d3g]
                    w_eo3[mu3, 0, d3g] = xp + xn
                    w_eo3[mu3, 1, d3g] = xp - xn
            for r3a in tz_col.dom:
                eo3 = sz_par[r3a]
                for d30 in child_ids.dom[g]:
                    tmp3[r3a, d30] = 0.0
                for j3a in tz_col.dom[r3a]:
                    col3a = tz_col[r3a, j3a]
                    val3a = let(tz_val[r3a, j3a])
                    for d3a in child_ids.dom[g]:
                        tmp3[r3a, d3a] += val3a * w_eo3[col3a, eo3, d3a]
            for r3b in c_col.dom:
                for d31 in child_ids.dom[g]:
                    buf2[0, r3b, d31] = 0.0
                for j3b in c_col.dom[r3b]:
                    col3b = c_col[r3b, j3b]
                    val3b = let(c_val[r3b, j3b])
                    for d3b in child_ids.dom[g]:
                        buf2[0, r3b, d3b] += val3b * tmp3[col3b, d3b]
            for tp3 in dst_parent.dom[g]:
                dp = dst_parent[g, tp3]
                for r3o in mpole_parent.dom[dp]:
                    mpole_parent[dp, r3o] += buf2[0, r3o, tp3]


@kernel
def exp_rsr_cyclic_l2l_cpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_val_e],
    src_parent: Arr[Fin[_n_gp_e], Fin[tile_p], Fin[_n_par_box_e]],  # noqa: F821
    ct_col: Arr[Fin[_n_sh_e], _rsr_nnz_ct_e, Fin[_n_sh_e]],
    ct_val: Arr[Fin[_n_sh_e], _rsr_nnz_ct_e, _T_mat_e],
    tz_ev_col: Arr[Fin[_n_sh_e], _rsr_nnz_tzev_e, Fin[_n_sh_e]],
    tz_ev_val: Arr[Fin[_n_sh_e], _rsr_nnz_tzev_e, _T_mat_e],
    tz_od_col: Arr[Fin[_n_sh_e], _rsr_nnz_tzod_e, Fin[_n_sh_e]],
    tz_od_val: Arr[Fin[_n_sh_e], _rsr_nnz_tzod_e, _T_mat_e],
    sz_sign: Arr[Fin[_n_sh_e], _T_mat_e],
    half_pow: Arr[Fin[_n_sh_e], _T_mat_e],
    grp_child_dst: Arr[Fin[_n_gp_e], _rsr_slot_e, Distinct[Fin[_n_ch_box_e]]],
    grp_child_oct: Arr[Fin[_n_gp_e], _rsr_slot_e, Fin[8]],
    grp_child_tp: Arr[Fin[_n_gp_e], _rsr_slot_e, Fin[tile_p]],  # noqa: F821
    loc_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_out_e],
    *,
    tile_p: Const[int] = 8,
    max_sh: Const[int] = _MAX_CYCLIC_SH,
):
    """Fused ``tile_p``-lockstep AVX-512 exact-transpose cyclic ``1 -> 2 -> 4 -> 8``
    L2L (``4.67 p^3`` FMAs/parent, zero intermediate DRAM traffic).
    """
    for g in src_parent.dom:
        if _n_sh_e <= max_sh:
            buf2 = scratch((2, max_sh, tile_p), dtype=_T_out_e)
            buf4 = scratch((4, max_sh, tile_p), dtype=_T_out_e)
            out8 = scratch((8, max_sh, tile_p), dtype=_T_out_e)
            tmp1 = scratch((max_sh, tile_p), dtype=_T_out_e)
            q_eo1 = scratch((2, max_sh, tile_p), dtype=_T_out_e)

            # Stage 1: x-expand (1 parent -> 2 x slots)
            for tp1 in src_parent.dom[g]:
                sp = src_parent[g, tp1]
                for mu1 in sz_sign.dom:
                    q_eo1[0, mu1, tp1] = loc_parent[sp, mu1]
            for r1a in ct_col.dom:
                for d10 in src_parent.dom[g]:
                    tmp1[r1a, d10] = 0.0
                for j1a in ct_col.dom[r1a]:
                    col1a = ct_col[r1a, j1a]
                    val1a = let(ct_val[r1a, j1a])
                    for d1a in src_parent.dom[g]:
                        tmp1[r1a, d1a] += val1a * q_eo1[0, col1a, d1a]
            for r1b in tz_ev_col.dom:
                for d11 in src_parent.dom[g]:
                    q_eo1[0, r1b, d11] = 0.0
                    q_eo1[1, r1b, d11] = 0.0
                for j1e in tz_ev_col.dom[r1b]:
                    ce1 = tz_ev_col[r1b, j1e]
                    ve1 = let(tz_ev_val[r1b, j1e])
                    for d1e in src_parent.dom[g]:
                        q_eo1[0, r1b, d1e] += ve1 * tmp1[ce1, d1e]
                for j1o in tz_od_col.dom[r1b]:
                    co1 = tz_od_col[r1b, j1o]
                    vo1 = let(tz_od_val[r1b, j1o])
                    for d1o in src_parent.dom[g]:
                        q_eo1[1, r1b, d1o] += vo1 * tmp1[co1, d1o]
                sgn1 = let(sz_sign[r1b])
                for d1bs in src_parent.dom[g]:
                    e1 = q_eo1[0, r1b, d1bs]
                    o1 = q_eo1[1, r1b, d1bs]
                    buf2[0, r1b, d1bs] = e1 + o1
                    buf2[1, r1b, d1bs] = sgn1 * (e1 - o1)

            # Stage 2: y-expand (2 -> 4 xy slots)
            for s2 in buf2.dom:
                tmp2 = scratch((max_sh, tile_p), dtype=_T_out_e)
                q_eo2 = scratch((2, max_sh, tile_p), dtype=_T_out_e)
                for r2a in ct_col.dom:
                    for d20 in src_parent.dom[g]:
                        tmp2[r2a, d20] = 0.0
                    for j2a in ct_col.dom[r2a]:
                        col2a = ct_col[r2a, j2a]
                        val2a = let(ct_val[r2a, j2a])
                        for d2a in src_parent.dom[g]:
                            tmp2[r2a, d2a] += val2a * buf2[s2, col2a, d2a]
                for r2b in tz_ev_col.dom:
                    for d21 in src_parent.dom[g]:
                        q_eo2[0, r2b, d21] = 0.0
                        q_eo2[1, r2b, d21] = 0.0
                    for j2e in tz_ev_col.dom[r2b]:
                        ce2 = tz_ev_col[r2b, j2e]
                        ve2 = let(tz_ev_val[r2b, j2e])
                        for d2e in src_parent.dom[g]:
                            q_eo2[0, r2b, d2e] += ve2 * tmp2[ce2, d2e]
                    for j2o in tz_od_col.dom[r2b]:
                        co2 = tz_od_col[r2b, j2o]
                        vo2 = let(tz_od_val[r2b, j2o])
                        for d2o in src_parent.dom[g]:
                            q_eo2[1, r2b, d2o] += vo2 * tmp2[co2, d2o]
                    sgn2 = let(sz_sign[r2b])
                    for d2bs in src_parent.dom[g]:
                        e2 = q_eo2[0, r2b, d2bs]
                        o2 = q_eo2[1, r2b, d2bs]
                        buf4[s2, r2b, d2bs] = e2 + o2
                        buf4[s2 + 2, r2b, d2bs] = sgn2 * (e2 - o2)

            # Stage 3: z-expand (4 -> 8 children) + 2^{-ell} + active scatter
            for s3 in buf4.dom:
                tmp3 = scratch((max_sh, tile_p), dtype=_T_out_e)
                q_eo3 = scratch((2, max_sh, tile_p), dtype=_T_out_e)
                for r3a in ct_col.dom:
                    for d30 in src_parent.dom[g]:
                        tmp3[r3a, d30] = 0.0
                    for j3a in ct_col.dom[r3a]:
                        col3a = ct_col[r3a, j3a]
                        val3a = let(ct_val[r3a, j3a])
                        for d3a in src_parent.dom[g]:
                            tmp3[r3a, d3a] += val3a * buf4[s3, col3a, d3a]
                for r3b in tz_ev_col.dom:
                    for d31 in src_parent.dom[g]:
                        q_eo3[0, r3b, d31] = 0.0
                        q_eo3[1, r3b, d31] = 0.0
                    for j3e in tz_ev_col.dom[r3b]:
                        ce3 = tz_ev_col[r3b, j3e]
                        ve3 = let(tz_ev_val[r3b, j3e])
                        for d3e in src_parent.dom[g]:
                            q_eo3[0, r3b, d3e] += ve3 * tmp3[ce3, d3e]
                    for j3o in tz_od_col.dom[r3b]:
                        co3 = tz_od_col[r3b, j3o]
                        vo3 = let(tz_od_val[r3b, j3o])
                        for d3o in src_parent.dom[g]:
                            q_eo3[1, r3b, d3o] += vo3 * tmp3[co3, d3o]
                    hp3 = let(half_pow[r3b])
                    hp_s3 = let(hp3 * sz_sign[r3b])
                    for d3bs in src_parent.dom[g]:
                        e3 = q_eo3[0, r3b, d3bs]
                        o3 = q_eo3[1, r3b, d3bs]
                        out8[s3, r3b, d3bs] = hp3 * (e3 + o3)
                        out8[s3 + 4, r3b, d3bs] = hp_s3 * (e3 - o3)
            for ic in grp_child_dst.dom[g]:
                dst = grp_child_dst[g, ic]
                oc = grp_child_oct[g, ic]
                tp = grp_child_tp[g, ic]
                for mu_c in loc_child.dom[dst]:
                    loc_child[dst, mu_c] += out8[oc, mu_c, tp]


@kernel
def exp_rsr_cyclic_m2m_gpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_val_e],
    child_ids: Arr[Fin[_n_par_e], Fin[8], Fin[_n_ch_box_e]],
    child_valid: Arr[Fin[_n_par_e], Fin[8], _T_mat_e],
    sh_of_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], Fin[_n_sh_e]],
    mask_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    sz_sign_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    half_pow_n: Arr[Fin[_n_deg_e], _T_mat_e],
    tz_ev: Arr[Fin[_n_deg_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    tz_od: Arr[Fin[_n_deg_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    c_mat: Arr[Fin[_n_ch_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    mpole_parent_2d: Arr[Fin[_n_par_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_out_e],
):
    """Workgroup shared-memory (``__local``) fused GPU cyclic ``8 -> 4 -> 2 -> 1``
    M2M with ping-pong ``__local`` scratchpads and zero global round-trips.
    """
    ping = scratch(
        (child_ids.dom, Fin[3], Fin[4], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    pong = scratch(
        (child_ids.dom, Fin[2], Fin[4], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    for p in child_ids.dom:
        # Stage 1a: gather + 2^{-ell} + T_z(+1/4) (8 -> 4)
        for s1a in ping.dom[p, 0]:
            cp = child_ids[p, s1a]
            vp = let(child_valid[p, s1a])
            cn = child_ids[p, s1a + 4]
            vn = let(child_valid[p, s1a + 4])
            for n1a in sz_sign_nch.dom:
                for c1a in sz_sign_nch.dom[n1a]:
                    ping[p, 0, s1a, n1a, c1a] = reduce_sum(
                        (
                            tz_ev[nc1, n1a, c1a]
                            * (
                                vp
                                * half_pow_n[nc1]
                                * mask_nch[nc1, c1a]
                                * mpole_child[cp, sh_of_nch[nc1, c1a]]
                                + vn
                                * half_pow_n[nc1]
                                * mask_nch[nc1, c1a]
                                * sz_sign_nch[nc1, c1a]
                                * mpole_child[cn, sh_of_nch[nc1, c1a]]
                            )
                            + tz_od[nc1, n1a, c1a]
                            * (
                                vp
                                * half_pow_n[nc1]
                                * mask_nch[nc1, c1a]
                                * mpole_child[cp, sh_of_nch[nc1, c1a]]
                                - vn
                                * half_pow_n[nc1]
                                * mask_nch[nc1, c1a]
                                * sz_sign_nch[nc1, c1a]
                                * mpole_child[cn, sh_of_nch[nc1, c1a]]
                            )
                        )
                        for nc1 in tz_ev.dom
                    )
        # Stage 1b: C' on 4 slots
        for s1b in pong.dom[p, 0]:
            for n1b in sz_sign_nch.dom:
                for c1b in sz_sign_nch.dom[n1b]:
                    pong[p, 0, s1b, n1b, c1b] = reduce_sum(
                        c_mat[ci1, n1b, c1b] * ping[p, 0, s1b, n1b, ci1]
                        for ci1 in c_mat.dom
                    )
        # Stage 2a: T_z(+1/4) (4 -> 2)
        for s2a in pong.dom[p]:
            for n2a in sz_sign_nch.dom:
                for c2a in sz_sign_nch.dom[n2a]:
                    ping[p, 1, s2a, n2a, c2a] = reduce_sum(
                        (
                            tz_ev[nc2, n2a, c2a]
                            * (
                                pong[p, 0, s2a, nc2, c2a]
                                + sz_sign_nch[nc2, c2a]
                                * pong[p, 0, s2a + 2, nc2, c2a]
                            )
                            + tz_od[nc2, n2a, c2a]
                            * (
                                pong[p, 0, s2a, nc2, c2a]
                                - sz_sign_nch[nc2, c2a]
                                * pong[p, 0, s2a + 2, nc2, c2a]
                            )
                        )
                        for nc2 in tz_ev.dom
                    )
        # Stage 2b: C' on 2 slots
        for s2b in pong.dom[p]:
            for n2b in sz_sign_nch.dom:
                for c2b in sz_sign_nch.dom[n2b]:
                    pong[p, 1, s2b, n2b, c2b] = reduce_sum(
                        c_mat[ci2, n2b, c2b] * ping[p, 1, s2b, n2b, ci2]
                        for ci2 in c_mat.dom
                    )
        # Stage 3a: T_z(+1/4) (2 -> 1)
        for n3a in sz_sign_nch.dom:
            for c3a in sz_sign_nch.dom[n3a]:
                ping[p, 2, 0, n3a, c3a] = reduce_sum(
                    (
                        tz_ev[nc3, n3a, c3a]
                        * (
                            pong[p, 1, 0, nc3, c3a]
                            + sz_sign_nch[nc3, c3a] * pong[p, 1, 1, nc3, c3a]
                        )
                        + tz_od[nc3, n3a, c3a]
                        * (
                            pong[p, 1, 0, nc3, c3a]
                            - sz_sign_nch[nc3, c3a] * pong[p, 1, 1, nc3, c3a]
                        )
                    )
                    for nc3 in tz_ev.dom
                )
        # Stage 3b: C' -> coalesced parent 2D output
        for n3b in sz_sign_nch.dom:
            for c3b in sz_sign_nch.dom[n3b]:
                mpole_parent_2d[p, n3b, c3b] = reduce_sum(
                    c_mat[ci3, n3b, c3b] * ping[p, 2, 0, n3b, ci3]
                    for ci3 in c_mat.dom
                )


@kernel
def exp_rsr_cyclic_m2m_unpack_gpu_kernel(
    mpole_parent_2d: Arr[Fin[_n_par_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_val_e],
    deg_of_sh: Arr[Fin[_n_sh_e], Fin[_n_deg_e]],
    ch_of_sh: Arr[Fin[_n_sh_e], Fin[_n_ch_e]],
    dst_parent: Arr[Fin[_n_par_e], Distinct[Fin[_n_par_box_e]]],
    mpole_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_out_e],
):
    """Coalesced unpack from ``(n_deg, n_ch)`` into ``mpole_parent``."""
    for p in dst_parent.dom:
        dp = dst_parent[p]
        for mu in mpole_parent.dom[dp]:
            mpole_parent[dp, mu] += mpole_parent_2d[p, deg_of_sh[mu], ch_of_sh[mu]]


@kernel
def exp_rsr_cyclic_l2l_gpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_e], Fin[_n_sh_e], _T_val_e],
    src_parent: Arr[Fin[_n_par_e], Fin[_n_par_box_e]],
    sh_of_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], Fin[_n_sh_e]],
    mask_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    sz_sign_nch: Arr[Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    half_pow_n: Arr[Fin[_n_deg_e], _T_mat_e],
    ct_mat: Arr[Fin[_n_ch_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    tz_l2l_ev: Arr[Fin[_n_deg_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    tz_l2l_od: Arr[Fin[_n_deg_e], Fin[_n_deg_e], Fin[_n_ch_e], _T_mat_e],
    loc_child_oct_2d: Arr[
        Fin[_n_par_e], Fin[8], Fin[_n_deg_e], Fin[_n_ch_e], _T_out_e
    ],
):
    """Workgroup shared-memory (``__local``) fused GPU exact-transpose cyclic
    ``1 -> 2 -> 4 -> 8`` L2L with ping-pong ``__local`` scratchpads and zero
    global round-trips.
    """
    ping_p = scratch(
        (src_parent.dom, Fin[3], Fin[2], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    ping_n = scratch(
        (src_parent.dom, Fin[2], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    pong_p = scratch(
        (src_parent.dom, Fin[2], Fin[2], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    pong_n = scratch(
        (src_parent.dom, Fin[2], Fin[2], Fin[_n_deg_e], Fin[_n_ch_e]),
        dtype=_T_out_e,
    )
    for p in src_parent.dom:
        sp = src_parent[p]
        # Stage 1a: gather parent local -> C'^T -> ping_p[0, 0]
        for n1a in sz_sign_nch.dom:
            for c1a in sz_sign_nch.dom[n1a]:
                ping_p[p, 0, 0, n1a, c1a] = reduce_sum(
                    ct_mat[ci1, n1a, c1a]
                    * mask_nch[n1a, ci1]
                    * loc_parent[sp, sh_of_nch[n1a, ci1]]
                    for ci1 in ct_mat.dom
                )
        # Stage 1b: T_z^T (1 -> 2) -> pong_p[0, 0] (+x), pong_n[0, 0] (-x)
        for n1b in sz_sign_nch.dom:
            for c1b in sz_sign_nch.dom[n1b]:
                qe1 = let(
                    reduce_sum(
                        tz_l2l_ev[np1, n1b, c1b] * ping_p[p, 0, 0, np1, c1b]
                        for np1 in tz_l2l_ev.dom
                    )
                )
                qo1 = let(
                    reduce_sum(
                        tz_l2l_od[np1o, n1b, c1b] * ping_p[p, 0, 0, np1o, c1b]
                        for np1o in tz_l2l_od.dom
                    )
                )
                pong_p[p, 0, 0, n1b, c1b] = qe1 + qo1
                pong_n[p, 0, 0, n1b, c1b] = sz_sign_nch[n1b, c1b] * (qe1 - qo1)
        # Stage 2a: C'^T on 2 slots -> ping_p[1, 0..1]
        for s2a in ping_p.dom[p, 1]:
            for n2a in sz_sign_nch.dom:
                for c2a in sz_sign_nch.dom[n2a]:
                    ping_p[p, 1, s2a, n2a, c2a] = reduce_sum(
                        ct_mat[ci2, n2a, c2a]
                        * where(
                            s2a == 0,
                            pong_p[p, 0, 0, n2a, ci2],
                            pong_n[p, 0, 0, n2a, ci2],
                        )
                        for ci2 in ct_mat.dom
                    )
        # Stage 2b: T_z^T (2 -> 4) -> pong_p[1, 0..1] (+y), pong_n[1, 0..1] (-y)
        for s2b in ping_p.dom[p, 1]:
            for n2b in sz_sign_nch.dom:
                for c2b in sz_sign_nch.dom[n2b]:
                    qe2 = let(
                        reduce_sum(
                            tz_l2l_ev[np2, n2b, c2b] * ping_p[p, 1, s2b, np2, c2b]
                            for np2 in tz_l2l_ev.dom
                        )
                    )
                    qo2 = let(
                        reduce_sum(
                            tz_l2l_od[np2o, n2b, c2b] * ping_p[p, 1, s2b, np2o, c2b]
                            for np2o in tz_l2l_od.dom
                        )
                    )
                    pong_p[p, 1, s2b, n2b, c2b] = qe2 + qo2
                    pong_n[p, 1, s2b, n2b, c2b] = sz_sign_nch[n2b, c2b] * (qe2 - qo2)
        # Stage 3a: C'^T on 4 slots -> ping_p[2, 0..1] (+y), ping_n[0..1] (-y)
        for s3a in ping_p.dom[p, 2]:
            for n3a in sz_sign_nch.dom:
                for c3a in sz_sign_nch.dom[n3a]:
                    ping_p[p, 2, s3a, n3a, c3a] = reduce_sum(
                        ct_mat[ci3, n3a, c3a] * pong_p[p, 1, s3a, n3a, ci3]
                        for ci3 in ct_mat.dom
                    )
                    ping_n[p, s3a, n3a, c3a] = reduce_sum(
                        ct_mat[ci3n, n3a, c3a] * pong_n[p, 1, s3a, n3a, ci3n]
                        for ci3n in ct_mat.dom
                    )
        # Stage 3b: T_z^T (4 -> 8) + 2^{-ell} -> coalesced 8-octant output
        for s3b in ping_p.dom[p, 2]:
            for n3b in sz_sign_nch.dom:
                hp3 = let(half_pow_n[n3b])
                for c3b in sz_sign_nch.dom[n3b]:
                    qe3p = let(
                        reduce_sum(
                            tz_l2l_ev[np3, n3b, c3b] * ping_p[p, 2, s3b, np3, c3b]
                            for np3 in tz_l2l_ev.dom
                        )
                    )
                    qo3p = let(
                        reduce_sum(
                            tz_l2l_od[np3o, n3b, c3b] * ping_p[p, 2, s3b, np3o, c3b]
                            for np3o in tz_l2l_od.dom
                        )
                    )
                    qe3n = let(
                        reduce_sum(
                            tz_l2l_ev[np3n, n3b, c3b] * ping_n[p, s3b, np3n, c3b]
                            for np3n in tz_l2l_ev.dom
                        )
                    )
                    qo3n = let(
                        reduce_sum(
                            tz_l2l_od[np3no, n3b, c3b] * ping_n[p, s3b, np3no, c3b]
                            for np3no in tz_l2l_od.dom
                        )
                    )
                    sgn3 = let(sz_sign_nch[n3b, c3b])
                    loc_child_oct_2d[p, s3b, n3b, c3b] = hp3 * (qe3p + qo3p)
                    loc_child_oct_2d[p, s3b + 4, n3b, c3b] = (
                        hp3 * sgn3 * (qe3p - qo3p)
                    )
                    loc_child_oct_2d[p, s3b + 2, n3b, c3b] = hp3 * (qe3n + qo3n)
                    loc_child_oct_2d[p, s3b + 6, n3b, c3b] = (
                        hp3 * sgn3 * (qe3n - qo3n)
                    )


@kernel
def exp_rsr_cyclic_l2l_scatter_gpu_kernel(
    loc_child_oct_2d: Arr[
        Fin[_n_par_e], Fin[8], Fin[_n_deg_e], Fin[_n_ch_e], _T_val_e
    ],
    deg_of_sh: Arr[Fin[_n_sh_e], Fin[_n_deg_e]],
    ch_of_sh: Arr[Fin[_n_sh_e], Fin[_n_ch_e]],
    child_parent_idx: Arr[Fin[_n_act_ch_e], Fin[_n_par_e]],
    child_oct: Arr[Fin[_n_act_ch_e], Fin[8]],
    child_dst: Arr[Fin[_n_act_ch_e], Distinct[Fin[_n_ch_box_e]]],
    loc_child: Arr[Fin[_n_ch_box_e], Fin[_n_sh_e], _T_out_e],
):
    """Coalesced active-child unpack from ``(8, n_deg, n_ch)`` into ``loc_child``."""
    for i in child_dst.dom:
        p = child_parent_idx[i]
        oc = child_oct[i]
        dst = child_dst[i]
        for mu in loc_child.dom[dst]:
            loc_child[dst, mu] += loc_child_oct_2d[
                p, oc, deg_of_sh[mu], ch_of_sh[mu]
            ]


@kernel
def exp_wigner_rotate_cpu_kernel(
    inp: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_val_e],
    w_val: Arr[Fin[_n_bw_e], Fin[_n_sh_e], _T_mat_e],
    w_col: Arr[Fin[_n_bw_e], Fin[_n_sh_e], Fin[_n_sh_e]],
    out: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_out_e],
    *,
    accumulate: Const[bool] = False,
):
    """Unit-stride AVX-512 AXPY block-diagonal Wigner axis rotation."""
    for b in out.dom:
        if not accumulate:
            for r0 in out.dom[b]:
                out[b, r0] = 0.0
        for k in w_val.dom:
            for r in out.dom[b]:
                out[b, r] += w_val[k, r] * inp[b, w_col[k, r]]


@kernel
def exp_wigner_rotate_tiled_cpu_kernel(
    inp: Arr[Fin[_n_g_e], Fin[tile_b], Fin[_n_sh_e], _T_val_e],  # noqa: F821
    w_val: Arr[Fin[_n_bw_e], Fin[_n_sh_e], _T_mat_e],
    w_col: Arr[Fin[_n_bw_e], Fin[_n_sh_e], Fin[_n_sh_e]],
    out: Arr[Fin[_n_g_e], Fin[tile_b], Fin[_n_sh_e], _T_out_e],  # noqa: F821
    *,
    tile_b: Const[int] = 8,
    max_sh: Const[int] = _DEFAULT_WIGNER_SH,
    accumulate: Const[bool] = False,
):
    """Box-tiled gather-free AVX-512 Wigner axis rotation (8x table reuse)."""
    for g in out.dom:
        if _n_sh_e <= max_sh:
            inp_t = scratch((max_sh, tile_b), dtype=_T_val_e)
            out_t = scratch((max_sh, tile_b), dtype=_T_out_e)
            for s0 in w_val.dom[0]:
                for bi_l in out.dom[g]:
                    inp_t[s0, bi_l] = inp[g, bi_l, s0]
                    out_t[s0, bi_l] = 0.0
            for k in w_val.dom:
                for r in w_val.dom[k]:
                    wv = let(w_val[k, r])
                    wc = w_col[k, r]
                    if wc < max_sh:
                        for bi in out.dom[g]:
                            out_t[r, bi] += wv * inp_t[wc, bi]
            for r_o in w_val.dom[0]:
                for bi_o in out.dom[g]:
                    if accumulate:
                        out[g, bi_o, r_o] += out_t[r_o, bi_o]
                    else:
                        out[g, bi_o, r_o] = out_t[r_o, bi_o]


@kernel
def _exp_copy_rows_cpu_kernel(
    src: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_val_e],
    dst: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_out_e],
):
    """Copy a contiguous ``(n_boxes, n_sh)`` expansion slice in parallel."""
    for b in dst.dom:
        for s in dst.dom[b]:
            dst[b, s] = src[b, s]


@kernel
def _exp_accum_rows_cpu_kernel(
    src: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_val_e],
    dst: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_out_e],
):
    """Accumulate ``dst += src`` over a contiguous ``(n_boxes, n_sh)`` slice."""
    for b in dst.dom:
        for s in dst.dom[b]:
            dst[b, s] += src[b, s]


@kernel
def flush_fp32_subnormals_cpu_kernel(
    x: Arr[Fin[_n_ftz_e], _T_val_e],
    thresh: Arr[Fin[_n_one_e], _T_val_e],
    out: Arr[Fin[_n_ftz_e], _T_val_e],
):
    """Flush float32 values with ``|x[i]| < thresh[0]`` to exact zero."""
    for i in out.dom:
        if _n_one_e >= 1:
            t = let(thresh[0])
            v = let(x[i])
            out[i] = 0.0 if abs(v) < t else v


@kernel
def exp_m2e_radial_cpu_kernel(
    mpole: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_val_e],
    rad_even_val: Arr[Fin[_n_lam_e], Fin[_k_rad_e], Fin[_n_ch_e], _T_mat_e],
    rad_even_col: Arr[Fin[_k_rad_e], Fin[_n_ch_e], Fin[_n_sh_e]],
    rad_odd_val: Arr[Fin[_n_lam_e], Fin[_k_rad_o], Fin[_n_ch_e], _T_mat_e],
    rad_odd_col: Arr[Fin[_k_rad_o], Fin[_n_ch_e], Fin[_n_sh_e]],
    c_pos: Arr[Fin[_n_boxes_e], Fin[_n_lam_e], Fin[_n_ch_e], _T_out_e],
    c_neg: Arr[Fin[_n_boxes_e], Fin[_n_lam_e], Fin[_n_ch_e], _T_out_e],
):
    """Unit-stride AVX-512 parity-split radial M2E contraction kernel."""
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for c0 in c_pos.dom[b, j]:
                c_pos[b, j, c0] = 0.0
                c_neg[b, j, c0] = 0.0
            for re in rad_even_val.dom[j]:
                for c1 in c_pos.dom[b, j]:
                    term_e = let(
                        rad_even_val[j, re, c1] * mpole[b, rad_even_col[re, c1]]
                    )
                    c_pos[b, j, c1] += term_e
                    c_neg[b, j, c1] += term_e
            for ro in rad_odd_val.dom[j]:
                for c2 in c_pos.dom[b, j]:
                    term_o = let(
                        rad_odd_val[j, ro, c2] * mpole[b, rad_odd_col[ro, c2]]
                    )
                    c_pos[b, j, c2] += term_o
                    c_neg[b, j, c2] -= term_o


@kernel
def exp_m2e_radial_tiled_cpu_kernel(
    mpole: Arr[Fin[_n_g_e], Fin[tile_b], Fin[_n_sh_e], _T_val_e],  # noqa: F821
    ev_id: Arr[Fin[_n_ch_e], _rad_ev_e, Fin[_n_sh_ev_e]],
    od_id: Arr[Fin[_n_ch_e], _rad_od_e, Fin[_n_sh_od_e]],
    ev_sh_flat: Arr[Fin[_n_sh_ev_e], Fin[_n_sh_e]],
    od_sh_flat: Arr[Fin[_n_sh_od_e], Fin[_n_sh_e]],
    rad_ev_val: Arr[Fin[_n_lam_e], Fin[_n_sh_ev_e], _T_mat_e],
    rad_od_val: Arr[Fin[_n_lam_e], Fin[_n_sh_od_e], _T_mat_e],
    c_pos_t: Arr[
        Fin[_n_g_e], Fin[_n_lam_e], Fin[_n_ch_e], Fin[tile_b], _T_out_e  # noqa: F821
    ],
    c_neg_t: Arr[
        Fin[_n_g_e], Fin[_n_lam_e], Fin[_n_ch_e], Fin[tile_b], _T_out_e  # noqa: F821
    ],
    *,
    tile_b: Const[int] = 8,
    max_sh_half: Const[int] = _MAX_TILED_SH_HALF,
):
    """Box-tiled gather-free AVX-512 parity-split radial M2E (8x table reuse)."""
    for g in mpole.dom:
        if _n_sh_ev_e <= max_sh_half and _n_sh_od_e <= max_sh_half:
            mp_ev_t = scratch((max_sh_half, tile_b), dtype=_T_val_e)
            mp_od_t = scratch((max_sh_half, tile_b), dtype=_T_val_e)
            for ie0 in ev_sh_flat.dom:
                se0 = ev_sh_flat[ie0]
                for bi_p in mpole.dom[g]:
                    mp_ev_t[ie0, bi_p] = mpole[g, bi_p, se0]
            for io0 in od_sh_flat.dom:
                so0 = od_sh_flat[io0]
                for bi_q in mpole.dom[g]:
                    mp_od_t[io0, bi_q] = mpole[g, bi_q, so0]
            for j in c_pos_t.dom[g]:
                for c in c_pos_t.dom[g, j]:
                    acc_ev = scratch(Fin[tile_b], dtype=_T_out_e)
                    acc_od = scratch(Fin[tile_b], dtype=_T_out_e)
                    for bi0 in acc_ev.dom:
                        acc_ev[bi0] = 0.0
                        acc_od[bi0] = 0.0
                    for re in ev_id.dom[c]:
                        ie = ev_id[c, re]
                        w_e = let(rad_ev_val[j, ie])
                        for bi in acc_ev.dom:
                            acc_ev[bi] += w_e * mp_ev_t[ie, bi]
                    for ro in od_id.dom[c]:
                        io = od_id[c, ro]
                        w_o = let(rad_od_val[j, io])
                        for bi2 in acc_od.dom:
                            acc_od[bi2] += w_o * mp_od_t[io, bi2]
                    for bi_o in acc_ev.dom:
                        c_pos_t[g, j, c, bi_o] = acc_ev[bi_o] + acc_od[bi_o]
                        c_neg_t[g, j, c, bi_o] = acc_ev[bi_o] - acc_od[bi_o]


@kernel
def exp_m2e_azimuthal_ring_cpu_kernel(
    c_ring: Arr[Fin[_n_boxes_e], Fin[_n_lam_e], Fin[_n_ch_e], _T_val_e],
    ring_mode_idx: Arr[Fin[_n_lam_e], _ring_modes_e, Distinct[Fin[_n_exp_e]]],
    ch_re_idx: Arr[Fin[_n_ch_re_e], Fin[_n_ch_e]],
    ch_im_idx: Arr[Fin[_n_ch_im_e], Fin[_n_ch_e]],
    az_re: Arr[Fin[_n_ch_re_e], Fin[_n_exp_e], _T_mat_e],
    az_im: Arr[Fin[_n_ch_im_e], Fin[_n_exp_e], _T_mat_e],
    w_re: Arr[Fin[_n_boxes_e], Fin[_n_exp_e], _T_out_e],
    w_im: Arr[Fin[_n_boxes_e], Fin[_n_exp_e], _T_out_e],
):
    """Parity-packed unit-stride AVX-512 ring-contiguous azimuthal M2E."""
    for b in w_re.dom:
        for j in ring_mode_idx.dom:
            rl = ring_mode_idx.dom[j].size
            if rl > 0:
                st = ring_mode_idx[j, 0]
                if st + rl <= _n_exp_e:
                    for r0 in ring_mode_idx.dom[j]:
                        w_re[b, st + r0] = 0.0
                        w_im[b, st + r0] = 0.0
                    for ce in ch_re_idx.dom:
                        cv = let(c_ring[b, j, ch_re_idx[ce]])
                        for r in ring_mode_idx.dom[j]:
                            w_re[b, st + r] += cv * az_re[ce, st + r]
                    for co in ch_im_idx.dom:
                        cv2 = let(c_ring[b, j, ch_im_idx[co]])
                        for r2 in ring_mode_idx.dom[j]:
                            w_im[b, st + r2] += cv2 * az_im[co, st + r2]


@kernel
def exp_m2e_azimuthal_tiled_cpu_kernel(
    c_ring_t: Arr[
        Fin[_n_g_e], Fin[_n_lam_e], Fin[_n_ch_e], Fin[tile_b], _T_val_e  # noqa: F821
    ],
    ring_mode_idx: Arr[Fin[_n_lam_e], _ring_modes_e, Distinct[Fin[_n_exp_e]]],
    ch_re_idx: Arr[Fin[_n_ch_re_e], Fin[_n_ch_e]],
    ch_im_idx: Arr[Fin[_n_ch_im_e], Fin[_n_ch_e]],
    az_re_t: Arr[Fin[_n_exp_e], Fin[_n_ch_re_e], _T_mat_e],
    az_im_t: Arr[Fin[_n_exp_e], Fin[_n_ch_im_e], _T_mat_e],
    w_re: Arr[Fin[_n_g_e], Fin[tile_b], Fin[_n_exp_e], _T_out_e],  # noqa: F821
    w_im: Arr[Fin[_n_g_e], Fin[tile_b], Fin[_n_exp_e], _T_out_e],  # noqa: F821
    *,
    tile_b: Const[int] = 8,
    max_ch: Const[int] = _DEFAULT_TILED_CH_HALF,
):
    """Box-tiled L1-packed parity-packed azimuthal M2E (8x az-table reuse)."""
    for g in w_re.dom:
        if _n_ch_re_e <= max_ch and _n_ch_im_e <= max_ch:
            c_re_loc = scratch((max_ch, tile_b), dtype=_T_val_e)
            c_im_loc = scratch((max_ch, tile_b), dtype=_T_val_e)
            for j in ring_mode_idx.dom:
                for ce0 in ch_re_idx.dom:
                    c_e0 = ch_re_idx[ce0]
                    for bi_l0 in w_re.dom[g]:
                        c_re_loc[ce0, bi_l0] = c_ring_t[g, j, c_e0, bi_l0]
                for co0 in ch_im_idx.dom:
                    c_o0 = ch_im_idx[co0]
                    for bi_l1 in w_re.dom[g]:
                        c_im_loc[co0, bi_l1] = c_ring_t[g, j, c_o0, bi_l1]
                for r in ring_mode_idx.dom[j]:
                    mu = ring_mode_idx[j, r]
                    acc_re = scratch(Fin[tile_b], dtype=_T_out_e)
                    acc_im = scratch(Fin[tile_b], dtype=_T_out_e)
                    for bi0 in acc_re.dom:
                        acc_re[bi0] = 0.0
                        acc_im[bi0] = 0.0
                    for ce in ch_re_idx.dom:
                        ae = let(az_re_t[mu, ce])
                        for bi in acc_re.dom:
                            acc_re[bi] += ae * c_re_loc[ce, bi]
                    for co in ch_im_idx.dom:
                        ao = let(az_im_t[mu, co])
                        for bi2 in acc_im.dom:
                            acc_im[bi2] += ao * c_im_loc[co, bi2]
                    for bi_o in acc_re.dom:
                        w_re[g, bi_o, mu] = acc_re[bi_o]
                        w_im[g, bi_o, mu] = acc_im[bi_o]
        else:
            for j_fb in ring_mode_idx.dom:
                for r_fb in ring_mode_idx.dom[j_fb]:
                    mu_fb = ring_mode_idx[j_fb, r_fb]
                    acc_re_fb = scratch(Fin[tile_b], dtype=_T_out_e)
                    acc_im_fb = scratch(Fin[tile_b], dtype=_T_out_e)
                    for bi0_fb in acc_re_fb.dom:
                        acc_re_fb[bi0_fb] = 0.0
                        acc_im_fb[bi0_fb] = 0.0
                    for ce_fb in ch_re_idx.dom:
                        c_e_fb = ch_re_idx[ce_fb]
                        ae_fb = let(az_re_t[mu_fb, ce_fb])
                        for bi_fb in acc_re_fb.dom:
                            acc_re_fb[bi_fb] += (
                                ae_fb * c_ring_t[g, j_fb, c_e_fb, bi_fb]
                            )
                    for co_fb in ch_im_idx.dom:
                        c_o_fb = ch_im_idx[co_fb]
                        ao_fb = let(az_im_t[mu_fb, co_fb])
                        for bi2_fb in acc_im_fb.dom:
                            acc_im_fb[bi2_fb] += (
                                ao_fb * c_ring_t[g, j_fb, c_o_fb, bi2_fb]
                            )
                    for bi_o_fb in acc_re_fb.dom:
                        w_re[g, bi_o_fb, mu_fb] = acc_re_fb[bi_o_fb]
                        w_im[g, bi_o_fb, mu_fb] = acc_im_fb[bi_o_fb]


@kernel
def exp_e2l_azimuthal_ring_cpu_kernel(
    v_re: Arr[Fin[_n_boxes_e], Fin[_n_exp_e], _T_val_e],
    v_im: Arr[Fin[_n_boxes_e], Fin[_n_exp_e], _T_val_e],
    ring_mode_idx: Arr[Fin[_n_lam_e], _ring_modes_e, Distinct[Fin[_n_exp_e]]],
    ch_re_idx: Arr[Fin[_n_ch_re_e], Distinct[Fin[_n_ch_e]]],
    ch_im_idx: Arr[Fin[_n_ch_im_e], Distinct[Fin[_n_ch_e]]],
    az_adj_re: Arr[Fin[_n_ch_re_e], Fin[_n_exp_e], _T_mat_e],
    az_adj_im: Arr[Fin[_n_ch_im_e], Fin[_n_exp_e], _T_mat_e],
    d_ring: Arr[Fin[_n_boxes_e], Fin[_n_lam_e], Fin[_n_ch_e], _T_out_e],
):
    """Parity-packed unit-stride AVX-512 ring-contiguous adjoint azimuthal E2L."""
    for b in d_ring.dom:
        for j in ring_mode_idx.dom:
            rl = ring_mode_idx.dom[j].size
            for c0 in d_ring.dom[b, j]:
                d_ring[b, j, c0] = 0.0
            if rl > 0:
                st = ring_mode_idx[j, 0]
                if st + rl <= _n_exp_e:
                    for ce in ch_re_idx.dom:
                        c_e = ch_re_idx[ce]
                        d_ring[b, j, c_e] += reduce_sum(
                            az_adj_re[ce, st + r] * v_re[b, st + r]
                            for r in ring_mode_idx.dom[j]
                        )
                    for co in ch_im_idx.dom:
                        c_o = ch_im_idx[co]
                        d_ring[b, j, c_o] += reduce_sum(
                            az_adj_im[co, st + r] * v_im[b, st + r]
                            for r in ring_mode_idx.dom[j]
                        )


@kernel
def exp_e2l_azimuthal_tiled_cpu_kernel(
    v_re: Arr[Fin[_n_g_e], Fin[tile_b], Fin[_n_exp_e], _T_val_e],  # noqa: F821
    v_im: Arr[Fin[_n_g_e], Fin[tile_b], Fin[_n_exp_e], _T_val_e],  # noqa: F821
    ring_mode_idx: Arr[Fin[_n_lam_e], _ring_modes_e, Distinct[Fin[_n_exp_e]]],
    ch_re_idx: Arr[Fin[_n_ch_re_e], Distinct[Fin[_n_ch_e]]],
    ch_im_idx: Arr[Fin[_n_ch_im_e], Distinct[Fin[_n_ch_e]]],
    az_adj_re_t: Arr[Fin[_n_exp_e], Fin[_n_ch_re_e], _T_mat_e],
    az_adj_im_t: Arr[Fin[_n_exp_e], Fin[_n_ch_im_e], _T_mat_e],
    d_ring_t: Arr[
        Fin[_n_g_e], Fin[_n_lam_e], Fin[_n_ch_e], Fin[tile_b], _T_out_e  # noqa: F821
    ],
    *,
    tile_b: Const[int] = 8,
):
    """Box-tiled AVX-512 parity-packed adjoint azimuthal E2L (8x reuse)."""
    for g in d_ring_t.dom:
        for j in ring_mode_idx.dom:
            for c0 in d_ring_t.dom[g, j]:
                for bi0 in d_ring_t.dom[g, j, c0]:
                    d_ring_t[g, j, c0, bi0] = 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                vr = scratch(Fin[tile_b], dtype=_T_val_e)
                vi = scratch(Fin[tile_b], dtype=_T_val_e)
                for bi_l in vr.dom:
                    vr[bi_l] = v_re[g, bi_l, mu]
                    vi[bi_l] = v_im[g, bi_l, mu]
                for ce in ch_re_idx.dom:
                    c_e = ch_re_idx[ce]
                    ae = let(az_adj_re_t[mu, ce])
                    for bi in vr.dom:
                        d_ring_t[g, j, c_e, bi] += ae * vr[bi]
                for co in ch_im_idx.dom:
                    c_o = ch_im_idx[co]
                    ao = let(az_adj_im_t[mu, co])
                    for bi2 in vi.dom:
                        d_ring_t[g, j, c_o, bi2] += ao * vi[bi2]


@kernel
def exp_e2l_radial_cpu_kernel(
    d_pos: Arr[Fin[_n_boxes_e], Fin[_n_lam_e], Fin[_n_ch_e], _T_val_e],
    d_neg: Arr[Fin[_n_boxes_e], Fin[_n_lam_e], Fin[_n_ch_e], _T_val_e],
    rad_adj: Arr[Fin[_n_lam_e], Fin[_n_sh_e], _T_mat_e],
    sh_to_ch: Arr[Fin[_n_sh_e], Fin[_n_ch_e]],
    sh_z_par: Arr[Fin[_n_sh_e], _T_mat_e],
    inv_box_ext: _T_mat_e,
    loc_out: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_out_e],
    *,
    accumulate: Const[bool] = False,
):
    """Unit-stride AVX-512 radial E2L contraction kernel."""
    for b in loc_out.dom:
        if not accumulate:
            for sh0 in loc_out.dom[b]:
                loc_out[b, sh0] = 0.0
        for j in d_pos.dom[b]:
            for sh in loc_out.dom[b]:
                c = sh_to_ch[sh]
                loc_out[b, sh] += inv_box_ext * (
                    rad_adj[j, sh] * (d_pos[b, j, c] + sh_z_par[sh] * d_neg[b, j, c])
                )


@kernel
def exp_e2l_radial_tiled_cpu_kernel(
    d_pos_t: Arr[
        Fin[_n_g_e], Fin[_n_lam_e], Fin[_n_ch_e], Fin[tile_b], _T_val_e  # noqa: F821
    ],
    d_neg_t: Arr[
        Fin[_n_g_e], Fin[_n_lam_e], Fin[_n_ch_e], Fin[tile_b], _T_val_e  # noqa: F821
    ],
    ev_id: Arr[Fin[_n_ch_e], _rad_ev_e, Fin[_n_sh_ev_e]],
    od_id: Arr[Fin[_n_ch_e], _rad_od_e, Fin[_n_sh_od_e]],
    rad_e2l_ev: Arr[Fin[_n_lam_e], Fin[_n_sh_ev_e], _T_mat_e],
    rad_e2l_od: Arr[Fin[_n_lam_e], Fin[_n_sh_od_e], _T_mat_e],
    ev_sh_flat: Arr[Fin[_n_sh_ev_e], Distinct[Fin[_n_sh_e]]],
    od_sh_flat: Arr[Fin[_n_sh_od_e], Distinct[Fin[_n_sh_e]]],
    inv_box_ext: _T_mat_e,
    loc_out: Arr[Fin[_n_g_e], Fin[tile_b], Fin[_n_sh_e], _T_out_e],  # noqa: F821
    *,
    tile_b: Const[int] = 8,
    max_sh_half: Const[int] = _MAX_TILED_SH_HALF,
    accumulate: Const[bool] = False,
):
    """Box-tiled gather-free AVX-512 parity-split radial E2L (8x table reuse)."""
    for g in loc_out.dom:
        if _n_sh_ev_e <= max_sh_half and _n_sh_od_e <= max_sh_half:
            loc_ev_t = scratch((max_sh_half, tile_b), dtype=_T_out_e)
            loc_od_t = scratch((max_sh_half, tile_b), dtype=_T_out_e)
            for ie0 in ev_sh_flat.dom:
                for bi0 in loc_out.dom[g]:
                    loc_ev_t[ie0, bi0] = 0.0
            for io0 in od_sh_flat.dom:
                for bi1 in loc_out.dom[g]:
                    loc_od_t[io0, bi1] = 0.0
            for j in d_pos_t.dom[g]:
                for c in d_pos_t.dom[g, j]:
                    d_sum = scratch(Fin[tile_b], dtype=_T_val_e)
                    d_diff = scratch(Fin[tile_b], dtype=_T_val_e)
                    for bi_d in d_sum.dom:
                        dp = d_pos_t[g, j, c, bi_d]
                        dn = d_neg_t[g, j, c, bi_d]
                        d_sum[bi_d] = dp + dn
                        d_diff[bi_d] = dp - dn
                    for re in ev_id.dom[c]:
                        ie = ev_id[c, re]
                        w_e = let(rad_e2l_ev[j, ie])
                        for bi in d_sum.dom:
                            loc_ev_t[ie, bi] += w_e * d_sum[bi]
                    for ro in od_id.dom[c]:
                        io = od_id[c, ro]
                        w_o = let(rad_e2l_od[j, io])
                        for bi2 in d_diff.dom:
                            loc_od_t[io, bi2] += w_o * d_diff[bi2]
            for ie_o in ev_sh_flat.dom:
                se = ev_sh_flat[ie_o]
                for bi_e in loc_out.dom[g]:
                    if accumulate:
                        loc_out[g, bi_e, se] += inv_box_ext * loc_ev_t[ie_o, bi_e]
                    else:
                        loc_out[g, bi_e, se] = inv_box_ext * loc_ev_t[ie_o, bi_e]
            for io_o in od_sh_flat.dom:
                so = od_sh_flat[io_o]
                for bi_o in loc_out.dom[g]:
                    if accumulate:
                        loc_out[g, bi_o, so] += inv_box_ext * loc_od_t[io_o, bi_o]
                    else:
                        loc_out[g, bi_o, so] = inv_box_ext * loc_od_t[io_o, bi_o]


@kernel
def exp_m2e_azimuthal_cpu_kernel(
    c_ring: Arr[Fin[_n_boxes_e], Fin[_n_lam_e], Fin[_n_ch_e], _T_val_e],
    ring_of_mode: Arr[Fin[_n_exp_e], Fin[_n_lam_e]],
    az_re_t: Arr[Fin[_n_exp_e], Fin[_n_ch_e], _T_mat_e],
    az_im_t: Arr[Fin[_n_exp_e], Fin[_n_ch_e], _T_mat_e],
    w_re: Arr[Fin[_n_boxes_e], Fin[_n_exp_e], _T_out_e],
    w_im: Arr[Fin[_n_boxes_e], Fin[_n_exp_e], _T_out_e],
):
    """Unit-stride AVX-512 azimuthal M2E synthesizing directional exponentials."""
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            w_re[b, mu] = reduce_sum(
                az_re_t[mu, c] * c_ring[b, j, c] for c in c_ring.dom[b, j]
            )
            w_im[b, mu] = reduce_sum(
                az_im_t[mu, c] * c_ring[b, j, c] for c in c_ring.dom[b, j]
            )


@kernel
def exp_e2e_csr_cpu_kernel(
    w_re: Arr[Fin[_n_src_e], Fin[_n_exp_e], _T_val_e],
    w_im: Arr[Fin[_n_src_e], Fin[_n_exp_e], _T_val_e],
    phi_re: Arr[Fin[_n_cids_e], Fin[_n_exp_e], _T_mat_e],
    phi_im: Arr[Fin[_n_cids_e], Fin[_n_exp_e], _T_mat_e],
    pair_sbox: Arr[Fin[_n_tgt_e], _pairs_e, Fin[_n_src_e]],
    pair_cid: Arr[Fin[_n_tgt_e], _pairs_e, Fin[_n_cids_e]],
    v_re: Arr[Fin[_n_tgt_e], Fin[_n_exp_e], _T_out_e],
    v_im: Arr[Fin[_n_tgt_e], Fin[_n_exp_e], _T_out_e],
):
    """Unit-stride AVX-512 diagonal complex FMA E2E shift & accumulate."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = 0.0
            v_im[t, mu0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            for mu in v_re.dom[t]:
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                pr = phi_re[c, mu]
                pi = phi_im[c, mu]
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def exp_e2e_fp16_csr_cpu_kernel(
    w_re_bits: Arr[Fin[_n_src_e], Fin[_n_exp_e], np.uint16],
    w_im_bits: Arr[Fin[_n_src_e], Fin[_n_exp_e], np.uint16],
    w_re_scales: Arr[Fin[_n_src_e], np.float32],
    w_im_scales: Arr[Fin[_n_src_e], np.float32],
    phi_re: Arr[Fin[_n_cids_e], Fin[_n_exp_e], np.float32],
    phi_im: Arr[Fin[_n_cids_e], Fin[_n_exp_e], np.float32],
    pair_sbox: Arr[Fin[_n_tgt_e], _pairs_e, Fin[_n_src_e]],
    pair_cid: Arr[Fin[_n_tgt_e], _pairs_e, Fin[_n_cids_e]],
    v_re: Arr[Fin[_n_tgt_e], Fin[_n_exp_e], np.float32],
    v_im: Arr[Fin[_n_tgt_e], Fin[_n_exp_e], np.float32],
):
    """Unit-stride AVX-512 FP16-storage E2E unpacking with FP32 accumulation."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = np.float32(0.0)
            v_im[t, mu0] = np.float32(0.0)
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            sr = let(w_re_scales[s])
            si = let(w_im_scales[s])
            for mu in v_re.dom[t]:
                wr = _unpack_fp16_expr(w_re_bits[s, mu], sr)
                wi = _unpack_fp16_expr(w_im_bits[s, mu], si)
                pr = phi_re[c, mu]
                pi = phi_im[c, mu]
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def exp_e2e_merge_cpu_kernel(
    w_re: Arr[Fin[_n_src_e], Fin[_n_exp_e], _T_val_e],
    w_im: Arr[Fin[_n_src_e], Fin[_n_exp_e], _T_val_e],
    slab_children: Arr[Fin[_n_slabs_e], Fin[_n_merge_k_e], Fin[_n_src_e]],
    slab_valid: Arr[Fin[_n_slabs_e], Fin[_n_merge_k_e], _T_mat_e],
    sh_re: Arr[Fin[_n_merge_k_e], Fin[_n_exp_e], _T_mat_e],
    sh_im: Arr[Fin[_n_merge_k_e], Fin[_n_exp_e], _T_mat_e],
    u_re: Arr[Fin[_n_slabs_e], Fin[_n_exp_e], _T_out_e],
    u_im: Arr[Fin[_n_slabs_e], Fin[_n_exp_e], _T_out_e],
):
    """Unit-stride AVX-512 CGR99 parent-slab merge kernel for 3D ExpM2L."""
    for sl in u_re.dom:
        for mu0 in u_re.dom[sl]:
            u_re[sl, mu0] = 0.0
            u_im[sl, mu0] = 0.0
        for c in slab_children.dom[sl]:
            sc = slab_children[sl, c]
            val = let(slab_valid[sl, c])
            for mu in u_re.dom[sl]:
                wr = val * w_re[sc, mu]
                wi = val * w_im[sc, mu]
                pr = sh_re[c, mu]
                pi = sh_im[c, mu]
                u_re[sl, mu] += pr * wr - pi * wi
                u_im[sl, mu] += pr * wi + pi * wr


@kernel
def exp_e2l_azimuthal_cpu_kernel(
    v_re: Arr[Fin[_n_boxes_e], Fin[_n_exp_e], _T_val_e],
    v_im: Arr[Fin[_n_boxes_e], Fin[_n_exp_e], _T_val_e],
    ring_mode_idx: Arr[Fin[_n_lam_e], _ring_modes_e, Fin[_n_exp_e]],
    az_adj_re: Arr[Fin[_n_exp_e], Fin[_n_ch_e], _T_mat_e],
    az_adj_im: Arr[Fin[_n_exp_e], Fin[_n_ch_e], _T_mat_e],
    d_ring: Arr[Fin[_n_boxes_e], Fin[_n_lam_e], Fin[_n_ch_e], _T_out_e],
):
    """Unit-stride AVX-512 branch-free adjoint azimuthal projection."""
    for b in d_ring.dom:
        for j in d_ring.dom[b]:
            for c0 in d_ring.dom[b, j]:
                d_ring[b, j, c0] = 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                vr = let(v_re[b, mu])
                vi = let(v_im[b, mu])
                for c in d_ring.dom[b, j]:
                    d_ring[b, j, c] += az_adj_re[mu, c] * vr + az_adj_im[mu, c] * vi


# ---------------------------------------------------------------------------
# 2. Checked Native-C Schedules & Cached Compilers
# ---------------------------------------------------------------------------


def _spec_exp_p2m(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_p2m_volume_kernel

    k = exp_p2m_volume_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_exp_octant_wh_fwd(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_octant_wh_forward_kernel

    k = exp_octant_wh_forward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: (
            s.expand_reduction(k.wh_buf).parallel(k.p).simd(k.mu).with_host_isa()
        ),
    )


def _spec_exp_m2m_wh(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_m2m_apply_wh_kernel

    k = exp_m2m_apply_wh_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.p).with_host_isa()


def _spec_exp_l2l_wh(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_l2l_apply_wh_kernel

    k = exp_l2l_apply_wh_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: (
            s.expand_reduction(k.wh_loc).parallel(k.p).simd(k.mu).with_host_isa()
        ),
    )


def _spec_exp_octant_wh_bwd(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_octant_wh_backward_kernel

    k = exp_octant_wh_backward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: (
            s.expand_reduction(k.loc_child).parallel(k.i).simd(k.mu).with_host_isa()
        ),
    )


def _spec_exp_rsr_m2m_fused(
    dt: np.dtype[Any], max_sh: int = _MAX_RSR_SH
) -> tuple[Any, Any]:
    k = exp_rsr_m2m_fused_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, max_sh=int(max_sh)
    )
    return (
        k,
        lambda s: s.parallel(k.p).simd(k.d1).simd(k.d2).simd(k.d3).with_host_isa(),
    )


def _spec_exp_rsr_l2l_fused(
    dt: np.dtype[Any], max_sh: int = _MAX_RSR_SH
) -> tuple[Any, Any]:
    k = exp_rsr_l2l_fused_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, max_sh=int(max_sh)
    )
    return (
        k,
        lambda s: (
            s.parallel(k.p)
            .simd(k.k0)
            .simd(k.d1)
            .simd(k.d_ev)
            .simd(k.d_od)
            .simd(k.d3)
            .with_host_isa()
        ),
    )


def _spec_exp_rsr_cyclic_m2m(
    dt: np.dtype[Any], tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> tuple[Any, Any]:
    k = exp_rsr_cyclic_m2m_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_p=int(tile_p),
        max_sh=int(max_sh),
    )
    return k, lambda s: s.parallel(k.g).with_host_isa()


def _spec_exp_rsr_cyclic_l2l(
    dt: np.dtype[Any], tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> tuple[Any, Any]:
    k = exp_rsr_cyclic_l2l_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_p=int(tile_p),
        max_sh=int(max_sh),
    )
    return k, lambda s: s.parallel(k.g).with_host_isa()


@lru_cache(maxsize=32)
def exp_rsr_cyclic_m2m_gpu_schedule(
    n_deg_cap: int = 19,
    n_ch_cap: int = 37,
    wg_ch: int = 32,
    wg_deg: int = 16,
    dtype: Any = np.float64,
) -> Schedule:
    """Build a checked OpenCL/CUDA workgroup-shared-memory (``__local``)
    schedule for fused cyclic ``8 -> 4 -> 2 -> 1`` M2M.
    """
    dt = np.dtype(dtype)
    k = exp_rsr_cyclic_m2m_gpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    wc, wd = int(wg_ch), int(wg_deg)
    return (
        Schedule(k, target="opencl")
        .assume(k.n_deg_e <= int(n_deg_cap))
        .assume(k.n_ch_e <= int(n_ch_cap))
        .contract(k.ping, lambda p, st, s, n, c: (s, n, c), memory="local")
        .contract(k.pong, lambda p, st, s, n, c: (s, n, c), memory="local")
        .on_groups(k.p)
        .split(k.c1a, wc)
        .split(k.c1b, wc)
        .split(k.c2a, wc)
        .split(k.c2b, wc)
        .split(k.c3a, wc)
        .split(k.c3b, wc)
        .split(k.n1a, wd)
        .split(k.n1b, wd)
        .split(k.n2a, wd)
        .split(k.n2b, wd)
        .split(k.n3a, wd)
        .split(k.n3b, wd)
        .on_items(
            k.c1a.inner,
            k.c1b.inner,
            k.c2a.inner,
            k.c2b.inner,
            k.c3a.inner,
            k.c3b.inner,
            axis=0,
        )
        .on_items(
            k.n1a.inner,
            k.n1b.inner,
            k.n2a.inner,
            k.n2b.inner,
            k.n3a.inner,
            k.n3b.inner,
            axis=1,
        )
    )


@lru_cache(maxsize=16)
def exp_rsr_cyclic_m2m_unpack_gpu_schedule(
    wg_size: int = 64, dtype: Any = np.float64
) -> Schedule:
    """Coalesced OpenCL/CUDA schedule unpacking 2D M2M output into
    ``mpole_parent``.
    """
    dt = np.dtype(dtype)
    k = exp_rsr_cyclic_m2m_unpack_gpu_kernel.specialize(T_val_e=dt, T_out_e=dt)
    return (
        Schedule(k, target="opencl")
        .on_groups(k.p)
        .split(k.mu, int(wg_size))
        .on_items(k.mu.inner, axis=0)
    )


@lru_cache(maxsize=32)
def exp_rsr_cyclic_l2l_gpu_schedule(
    n_deg_cap: int = 19,
    n_ch_cap: int = 37,
    wg_ch: int = 32,
    wg_deg: int = 16,
    dtype: Any = np.float64,
) -> Schedule:
    """Build a checked OpenCL/CUDA workgroup-shared-memory (``__local``)
    schedule for fused exact-transpose cyclic ``1 -> 2 -> 4 -> 8`` L2L.
    """
    dt = np.dtype(dtype)
    k = exp_rsr_cyclic_l2l_gpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    wc, wd = int(wg_ch), int(wg_deg)
    return (
        Schedule(k, target="opencl")
        .assume(k.n_deg_e <= int(n_deg_cap))
        .assume(k.n_ch_e <= int(n_ch_cap))
        .contract(k.ping_p, lambda p, st, s, n, c: (s, n, c), memory="local")
        .contract(k.ping_n, lambda p, s, n, c: (s, n, c), memory="local")
        .contract(k.pong_p, lambda p, st, s, n, c: (s, n, c), memory="local")
        .contract(k.pong_n, lambda p, st, s, n, c: (s, n, c), memory="local")
        .on_groups(k.p)
        .split(k.c1a, wc)
        .split(k.c1b, wc)
        .split(k.c2a, wc)
        .split(k.c2b, wc)
        .split(k.c3a, wc)
        .split(k.c3b, wc)
        .split(k.n1a, wd)
        .split(k.n1b, wd)
        .split(k.n2a, wd)
        .split(k.n2b, wd)
        .split(k.n3a, wd)
        .split(k.n3b, wd)
        .on_items(
            k.c1a.inner,
            k.c1b.inner,
            k.c2a.inner,
            k.c2b.inner,
            k.c3a.inner,
            k.c3b.inner,
            axis=0,
        )
        .on_items(
            k.n1a.inner,
            k.n1b.inner,
            k.n2a.inner,
            k.n2b.inner,
            k.n3a.inner,
            k.n3b.inner,
            axis=1,
        )
    )


@lru_cache(maxsize=16)
def exp_rsr_cyclic_l2l_scatter_gpu_schedule(
    wg_size: int = 64, dtype: Any = np.float64
) -> Schedule:
    """Coalesced OpenCL/CUDA schedule scattering 2D L2L output to active children."""
    dt = np.dtype(dtype)
    k = exp_rsr_cyclic_l2l_scatter_gpu_kernel.specialize(T_val_e=dt, T_out_e=dt)
    return (
        Schedule(k, target="opencl")
        .on_groups(k.i)
        .split(k.mu, int(wg_size))
        .on_items(k.mu.inner, axis=0)
    )


def all_exp_rsr_gpu_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every GPU OpenCL/CUDA shared-memory RSR ``Schedule`` for ISL &
    ``assert_perf_budget`` verification gates.
    """
    dt = np.dtype(dtype)
    return (
        exp_rsr_cyclic_m2m_gpu_schedule(19, 37, 32, 16, dt),
        exp_rsr_cyclic_m2m_unpack_gpu_schedule(64, dt),
        exp_rsr_cyclic_l2l_gpu_schedule(19, 37, 32, 16, dt),
        exp_rsr_cyclic_l2l_scatter_gpu_schedule(64, dt),
    )


def _spec_exp_wigner(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = exp_wigner_rotate_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.r).with_host_isa()


def _spec_exp_wigner_tiled(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh: int = _DEFAULT_WIGNER_SH,
) -> tuple[Any, Any]:
    k = exp_wigner_rotate_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_sh=int(max_sh),
        accumulate=bool(accumulate),
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).with_host_isa()


def _spec_exp_copy_rows(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = _exp_copy_rows_cpu_kernel.specialize(T_val_e=dt, T_out_e=dt)
    return k, lambda s: s.parallel(k.b).simd(k.s).with_host_isa()


def _spec_exp_accum_rows(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = _exp_accum_rows_cpu_kernel.specialize(T_val_e=dt, T_out_e=dt)
    return k, lambda s: s.parallel(k.b).simd(k.s).with_host_isa()


def _spec_flush_fp32_subnormals() -> tuple[Any, Any]:
    k = flush_fp32_subnormals_cpu_kernel.specialize(T_val_e=np.dtype(np.float32))
    return k, lambda s: s.parallel(k.i).with_host_isa()


def _spec_exp_m2e_radial(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_m2e_radial_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: s.parallel(k.b).simd(k.c1).simd(k.c2).with_host_isa()


def _spec_exp_m2e_radial_tiled(
    dt: np.dtype[Any],
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> tuple[Any, Any]:
    k = exp_m2e_radial_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_sh_half=int(max_sh_half),
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _build_exp_m2e_radial_tiled_sched(
    dt: np.dtype[Any],
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> Schedule:
    return _sched_from_spec(_spec_exp_m2e_radial_tiled(dt, tile_b, max_sh_half))


def _spec_exp_m2e_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_m2e_azimuthal_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_exp_m2e_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_m2e_azimuthal_ring_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_exp_m2e_azimuthal_tiled(
    dt: np.dtype[Any],
    tile_b: int = 8,
    max_ch: int = _DEFAULT_TILED_CH_HALF,
) -> tuple[Any, Any]:
    k = exp_m2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_ch=int(max_ch),
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_exp_e2e_csr(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_e2e_csr_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_exp_e2e_fp16_csr() -> tuple[Any, Any]:
    k = exp_e2e_fp16_csr_cpu_kernel
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_exp_e2e_merge(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_e2e_merge_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: s.parallel(k.sl).simd(k.mu).with_host_isa()


def _spec_exp_e2e_split_z(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_e2e_split_z_kernel

    k = exp_e2e_split_z_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_exp_e2e_split_y(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_e2e_split_y_kernel

    k = exp_e2e_split_y_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: s.parallel(k.t).simd(k.mu).with_host_isa()


def _spec_exp_e2l_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_e2l_azimuthal_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: s.parallel(k.b).simd(k.c).with_host_isa()


def _spec_exp_e2l_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_e2l_azimuthal_ring_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_exp_e2l_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    k = exp_e2l_azimuthal_tiled_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, tile_b=int(tile_b)
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _spec_exp_e2l_radial(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = exp_e2l_radial_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).simd(k.sh).with_host_isa()


def _spec_exp_e2l_radial_tiled(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> tuple[Any, Any]:
    k = exp_e2l_radial_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_sh_half=int(max_sh_half),
        accumulate=bool(accumulate),
    )
    return k, lambda s: s.parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()


def _build_exp_e2l_radial_tiled_sched(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> Schedule:
    return _sched_from_spec(
        _spec_exp_e2l_radial_tiled(dt, accumulate, tile_b, max_sh_half)
    )


def _spec_exp_l2p(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], accumulate: bool
) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_l2p_volume_kernel

    k = exp_l2p_volume_kernel.specialize(
        T_val=val_dt, T_mat=val_dt, T_out=out_dt, accumulate=bool(accumulate)
    )
    return k, lambda s: s.parallel(k.b).with_host_isa()


def _spec_exp_list34(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    # One pair after the other, so that a pair reads one matrix only, and rows in
    # the inner loop, where they vectorize.
    from volumential.fmm.taylor_m2l.kernels import taylor_list34_csr_cpu_kernel

    acc = bool(accumulate)
    k = taylor_list34_csr_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=acc
    )
    return k, lambda s: s.parallel(k.t).simd(k.r if acc else k.r[1]).with_host_isa()


def _sched_from_spec(spec: tuple[Any, Any]) -> Schedule:
    k, fn = spec
    return fn(Schedule(k, target="c"))


def _compile_from_spec(spec: tuple[Any, Any]) -> NativeCKernel:
    k, fn = spec
    return compile_native_c_kernel(k, fn)


def all_exp_native_c_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`exp_m2l` for ISL gates."""
    dt = np.dtype(dtype)
    return tuple(
        _sched_from_spec(sp)
        for sp in (
            _spec_exp_p2m(dt),
            _spec_exp_octant_wh_fwd(dt),
            _spec_exp_m2m_wh(dt, False),
            _spec_exp_m2m_wh(dt, True),
            _spec_exp_l2l_wh(dt),
            _spec_exp_octant_wh_bwd(dt),
            _spec_exp_rsr_m2m_fused(dt),
            _spec_exp_rsr_l2l_fused(dt),
            _spec_exp_rsr_cyclic_m2m(dt, 8, 400),
            _spec_exp_rsr_cyclic_m2m(dt, 1, 400),
            _spec_exp_rsr_cyclic_l2l(dt, 8, 400),
            _spec_exp_rsr_cyclic_l2l(dt, 1, 400),
            _spec_exp_wigner(dt, False),
            _spec_exp_wigner(dt, True),
            _spec_exp_wigner_tiled(dt, False, 8),
            _spec_exp_wigner_tiled(dt, True, 8),
            _spec_exp_copy_rows(dt),
            _spec_exp_accum_rows(dt),
            _spec_flush_fp32_subnormals(),
            _spec_exp_m2e_radial(dt),
            _spec_exp_m2e_radial_tiled(dt, 8),
            _spec_exp_m2e_azimuthal(dt),
            _spec_exp_m2e_azimuthal_ring(dt),
            _spec_exp_m2e_azimuthal_tiled(dt, 8),
            _spec_exp_e2e_csr(dt),
            _spec_exp_e2e_fp16_csr(),
            _spec_exp_e2e_merge(dt),
            _spec_exp_e2e_split_z(dt),
            _spec_exp_e2e_split_y(dt),
            _spec_exp_e2l_azimuthal(dt),
            _spec_exp_e2l_azimuthal_ring(dt),
            _spec_exp_e2l_azimuthal_tiled(dt, 8),
            _spec_exp_e2l_radial(dt, False),
            _spec_exp_e2l_radial(dt, True),
            _spec_exp_e2l_radial_tiled(dt, False, 8),
            _spec_exp_e2l_radial_tiled(dt, True, 8),
            _spec_exp_l2p(dt, dt, False),
            _spec_exp_l2p(dt, dt, True),
            _spec_exp_list34(dt, False),
            _spec_exp_list34(dt, True),
        )
    )


@lru_cache(maxsize=8)
def _exp_p2m_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_p2m(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_wh_fwd_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_octant_wh_fwd(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _exp_m2m_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_m2m_wh(np.dtype(dt_str), bool(accumulate)))


@lru_cache(maxsize=8)
def _exp_l2l_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_l2l_wh(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_wh_bwd_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_octant_wh_bwd(np.dtype(dt_str)))


@lru_cache(maxsize=32)
def _exp_rsr_m2m_fused_knl(dt_str: str, max_sh: int = _MAX_RSR_SH) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_rsr_m2m_fused(np.dtype(dt_str), int(max_sh)))


@lru_cache(maxsize=32)
def _exp_rsr_l2l_fused_knl(dt_str: str, max_sh: int = _MAX_RSR_SH) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_rsr_l2l_fused(np.dtype(dt_str), int(max_sh)))


@lru_cache(maxsize=64)
def _exp_rsr_cyclic_m2m_knl(
    dt_str: str, tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_rsr_cyclic_m2m(np.dtype(dt_str), int(tile_p), int(max_sh))
    )


@lru_cache(maxsize=64)
def _exp_rsr_cyclic_l2l_knl(
    dt_str: str, tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_rsr_cyclic_l2l(np.dtype(dt_str), int(tile_p), int(max_sh))
    )


@lru_cache(maxsize=16)
def _exp_wigner_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_wigner(np.dtype(dt_str), bool(accumulate)))


@lru_cache(maxsize=32)
def _exp_wigner_tiled_knl(
    dt_str: str,
    accumulate: bool,
    tile_b: int = 8,
    max_sh: int = _DEFAULT_WIGNER_SH,
) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_wigner_tiled(
            np.dtype(dt_str), bool(accumulate), int(tile_b), int(max_sh)
        )
    )


@lru_cache(maxsize=8)
def _exp_copy_rows_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_copy_rows(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_accum_rows_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_accum_rows(np.dtype(dt_str)))


@lru_cache(maxsize=2)
def _flush_fp32_subnormals_knl() -> NativeCKernel:
    return _compile_from_spec(_spec_flush_fp32_subnormals())


@lru_cache(maxsize=8)
def _exp_m2e_rad_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_m2e_radial(np.dtype(dt_str)))


@lru_cache(maxsize=32)
def _exp_m2e_rad_tiled_knl(
    dt_str: str, tile_b: int = 8, max_sh_half: int = _MAX_TILED_SH_HALF
) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_m2e_radial_tiled(np.dtype(dt_str), int(tile_b), int(max_sh_half))
    )


@lru_cache(maxsize=8)
def _exp_m2e_az_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_m2e_azimuthal(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_m2e_az_ring_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_m2e_azimuthal_ring(np.dtype(dt_str)))


@lru_cache(maxsize=16)
def _exp_m2e_az_tiled_knl(
    dt_str: str, tile_b: int = 8, max_ch: int = _DEFAULT_TILED_CH_HALF
) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_m2e_azimuthal_tiled(np.dtype(dt_str), int(tile_b), int(max_ch))
    )


@lru_cache(maxsize=8)
def _exp_e2e_csr_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_e2e_csr(np.dtype(dt_str)))


@lru_cache(maxsize=4)
def _exp_e2e_fp16_knl() -> NativeCKernel:
    return _compile_from_spec(_spec_exp_e2e_fp16_csr())


@lru_cache(maxsize=8)
def _exp_e2e_merge_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_e2e_merge(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_e2e_split_z_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_e2e_split_z(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_e2e_split_y_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_e2e_split_y(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_e2l_az_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_e2l_azimuthal(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_e2l_az_ring_knl(dt_str: str) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_e2l_azimuthal_ring(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_e2l_az_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_e2l_azimuthal_tiled(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=16)
def _exp_e2l_rad_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_e2l_radial(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=64)
def _exp_e2l_rad_tiled_knl(
    dt_str: str,
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_e2l_radial_tiled(
            np.dtype(dt_str), bool(accumulate), int(tile_b), int(max_sh_half)
        )
    )


@lru_cache(maxsize=16)
def _exp_l2p_knl(
    val_dt_str: str, out_dt_str: str, accumulate: bool
) -> NativeCKernel:
    return _compile_from_spec(
        _spec_exp_l2p(np.dtype(val_dt_str), np.dtype(out_dt_str), bool(accumulate))
    )


@lru_cache(maxsize=16)
def _exp_list34_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return _compile_from_spec(_spec_exp_list34(np.dtype(dt_str), bool(accumulate)))


def clear_exp_native_c_cache() -> None:
    """Clear all cached compiled Native-C schedules for :mod:`exp_m2l`."""
    for obj in globals().values():
        cc = getattr(obj, "cache_clear", None)
        if callable(cc):
            cc()


# ---------------------------------------------------------------------------
# 3. Cached Host Mirrors for Static ExpM2L Operators & Plans
# ---------------------------------------------------------------------------


def _h_arr(queue: Any, arr: Any) -> np.ndarray:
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
    # Parity-packed azimuthal tables (2x fewer flops):
    # (n_ch_re/im, n_exp) for ring remainder & (n_exp, n_ch_re/im) for tiled.
    az_m2e_re_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_re_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_re_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_im_p: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_re_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_im_pt: tuple[np.ndarray, np.ndarray, np.ndarray]
    # Zero-padding-free packed radial tables for box-tiled M2E & E2L:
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
    n_sh = int(ops.n_sh)
    n_ch = int(ops.n_ch)
    n_lam = int(ops.n_lam)
    az_re_t_list: list[np.ndarray] = []
    az_im_t_list: list[np.ndarray] = []
    az_e2l_re_list: list[np.ndarray] = []
    az_e2l_im_list: list[np.ndarray] = []
    az_m2e_re_p_list: list[np.ndarray] = []
    az_m2e_im_p_list: list[np.ndarray] = []
    az_m2e_re_pt_list: list[np.ndarray] = []
    az_m2e_im_pt_list: list[np.ndarray] = []
    az_e2l_re_p_list: list[np.ndarray] = []
    az_e2l_im_p_list: list[np.ndarray] = []
    az_e2l_re_pt_list: list[np.ndarray] = []
    az_e2l_im_pt_list: list[np.ndarray] = []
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
        az_re_t_list.append(np.ascontiguousarray(re_full))
        az_im_t_list.append(np.ascontiguousarray(im_full))
        az_e2l_re_list.append(
            np.ascontiguousarray(
                np.where(is_im_mask[None, :], 0.0, a_e2l), dtype=dt_a
            )
        )
        az_e2l_im_list.append(
            np.ascontiguousarray(
                np.where(is_im_mask[None, :], a_e2l, 0.0), dtype=dt_a
            )
        )
        az_m2e_re_p_list.append(np.ascontiguousarray(a_re, dtype=dt_a))
        az_m2e_im_p_list.append(np.ascontiguousarray(a_im, dtype=dt_a))
        az_m2e_re_pt_list.append(np.ascontiguousarray(a_re.T, dtype=dt_a))
        az_m2e_im_pt_list.append(np.ascontiguousarray(a_im.T, dtype=dt_a))
        e2l_re_pt = np.ascontiguousarray(a_e2l[:, ch_re_idx], dtype=dt_a)
        e2l_im_pt = np.ascontiguousarray(a_e2l[:, ch_im_idx], dtype=dt_a)
        az_e2l_re_pt_list.append(e2l_re_pt)
        az_e2l_im_pt_list.append(e2l_im_pt)
        az_e2l_re_p_list.append(np.ascontiguousarray(e2l_re_pt.T, dtype=dt_a))
        az_e2l_im_p_list.append(np.ascontiguousarray(e2l_im_pt.T, dtype=dt_a))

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

    n_sh_ev = len(ev_sh_list)
    n_sh_od = len(od_sh_list)
    ev_id_rows = Rows(np.arange(n_sh_ev, dtype=np.int32), offsets=ev_offsets)
    od_id_rows = Rows(np.arange(n_sh_od, dtype=np.int32), offsets=od_offsets)
    ev_sh_flat = np.ascontiguousarray(ev_sh_list, dtype=np.int32)
    od_sh_flat = np.ascontiguousarray(od_sh_list, dtype=np.int32)
    rad_m2e_ev = (
        np.ascontiguousarray(np.stack(m2e_ev_cols, axis=1), dtype=dt_rad)
        if n_sh_ev > 0
        else np.zeros((n_lam, 0), dtype=dt_rad)
    )
    rad_m2e_od = (
        np.ascontiguousarray(np.stack(m2e_od_cols, axis=1), dtype=dt_rad)
        if n_sh_od > 0
        else np.zeros((n_lam, 0), dtype=dt_rad)
    )
    rad_e2l_ev = (
        np.ascontiguousarray(np.stack(e2l_ev_cols, axis=1), dtype=dt_rad)
        if n_sh_ev > 0
        else np.zeros((n_lam, 0), dtype=dt_rad)
    )
    rad_e2l_od = (
        np.ascontiguousarray(np.stack(e2l_od_cols, axis=1), dtype=dt_rad)
        if n_sh_od > 0
        else np.zeros((n_lam, 0), dtype=dt_rad)
    )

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
        az_m2e_re_t=(az_re_t_list[0], az_re_t_list[1], az_re_t_list[2]),
        az_m2e_im_t=(az_im_t_list[0], az_im_t_list[1], az_im_t_list[2]),
        az_e2l_re=(az_e2l_re_list[0], az_e2l_re_list[1], az_e2l_re_list[2]),
        az_e2l_im=(az_e2l_im_list[0], az_e2l_im_list[1], az_e2l_im_list[2]),
        az_m2e_re_p=(
            az_m2e_re_p_list[0],
            az_m2e_re_p_list[1],
            az_m2e_re_p_list[2],
        ),
        az_m2e_im_p=(
            az_m2e_im_p_list[0],
            az_m2e_im_p_list[1],
            az_m2e_im_p_list[2],
        ),
        az_m2e_re_pt=(
            az_m2e_re_pt_list[0],
            az_m2e_re_pt_list[1],
            az_m2e_re_pt_list[2],
        ),
        az_m2e_im_pt=(
            az_m2e_im_pt_list[0],
            az_m2e_im_pt_list[1],
            az_m2e_im_pt_list[2],
        ),
        az_e2l_re_p=(
            az_e2l_re_p_list[0],
            az_e2l_re_p_list[1],
            az_e2l_re_p_list[2],
        ),
        az_e2l_im_p=(
            az_e2l_im_p_list[0],
            az_e2l_im_p_list[1],
            az_e2l_im_p_list[2],
        ),
        az_e2l_re_pt=(
            az_e2l_re_pt_list[0],
            az_e2l_re_pt_list[1],
            az_e2l_re_pt_list[2],
        ),
        az_e2l_im_pt=(
            az_e2l_im_pt_list[0],
            az_e2l_im_pt_list[1],
            az_e2l_im_pt_list[2],
        ),
        ev_id_rows=ev_id_rows,
        od_id_rows=od_id_rows,
        ev_sh_flat=ev_sh_flat,
        od_sh_flat=od_sh_flat,
        rad_m2e_ev=rad_m2e_ev,
        rad_m2e_od=rad_m2e_od,
        rad_e2l_ev=rad_e2l_ev,
        rad_e2l_od=rad_e2l_od,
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
    return _ExpRSRHost(
        is_cyclic=is_cyclic,
        dy_t_col=Rows(
            np.ascontiguousarray(rsr_ops.dy_t_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.dy_t_offs, dtype=np.int32),
        ),
        dy_t_val=Rows(
            np.ascontiguousarray(rsr_ops.dy_t_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.dy_t_offs, dtype=np.int32),
        ),
        dy_col=Rows(
            np.ascontiguousarray(rsr_ops.dy_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.dy_offs, dtype=np.int32),
        ),
        dy_val=Rows(
            np.ascontiguousarray(rsr_ops.dy_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.dy_offs, dtype=np.int32),
        ),
        z_m2m_col=Rows(
            np.ascontiguousarray(rsr_ops.z_m2m_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.z_m2m_offs, dtype=np.int32),
        ),
        z_m2m_val=Rows(
            np.ascontiguousarray(rsr_ops.z_m2m_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.z_m2m_offs, dtype=np.int32),
        ),
        z_m2m_row_eo=np.ascontiguousarray(rsr_ops.z_m2m_row_eo, dtype=np.int32),
        z_l2l_ev_col=Rows(
            np.ascontiguousarray(rsr_ops.z_l2l_ev_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.z_l2l_ev_offs, dtype=np.int32),
        ),
        z_l2l_ev_val=Rows(
            np.ascontiguousarray(rsr_ops.z_l2l_ev_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.z_l2l_ev_offs, dtype=np.int32),
        ),
        z_l2l_od_col=Rows(
            np.ascontiguousarray(rsr_ops.z_l2l_od_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.z_l2l_od_offs, dtype=np.int32),
        ),
        z_l2l_od_val=Rows(
            np.ascontiguousarray(rsr_ops.z_l2l_od_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.z_l2l_od_offs, dtype=np.int32),
        ),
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
        c_col=Rows(
            np.ascontiguousarray(rsr_ops.c_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.c_offs, dtype=np.int32),
        ),
        c_val=Rows(
            np.ascontiguousarray(rsr_ops.c_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.c_offs, dtype=np.int32),
        ),
        ct_col=Rows(
            np.ascontiguousarray(rsr_ops.ct_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.ct_offs, dtype=np.int32),
        ),
        ct_val=Rows(
            np.ascontiguousarray(rsr_ops.ct_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.ct_offs, dtype=np.int32),
        ),
        tz_col=Rows(
            np.ascontiguousarray(rsr_ops.tz_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.tz_offs, dtype=np.int32),
        ),
        tz_val=Rows(
            np.ascontiguousarray(rsr_ops.tz_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.tz_offs, dtype=np.int32),
        ),
        tz_ev_col=Rows(
            np.ascontiguousarray(rsr_ops.tz_l2l_ev_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.tz_l2l_ev_offs, dtype=np.int32),
        ),
        tz_ev_val=Rows(
            np.ascontiguousarray(rsr_ops.tz_l2l_ev_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.tz_l2l_ev_offs, dtype=np.int32),
        ),
        tz_od_col=Rows(
            np.ascontiguousarray(rsr_ops.tz_l2l_od_cols, dtype=np.int32),
            offsets=np.ascontiguousarray(rsr_ops.tz_l2l_od_offs, dtype=np.int32),
        ),
        tz_od_val=Rows(
            np.ascontiguousarray(rsr_ops.tz_l2l_od_vals, dtype=dt),
            offsets=np.ascontiguousarray(rsr_ops.tz_l2l_od_offs, dtype=np.int32),
        ),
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
    """Build per-group CSR ``(dst, oct, tp)`` for main ``tile_p`` groups and
    ``tile_p=1`` remainder parents (row index = group ``g``).
    """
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


# ---------------------------------------------------------------------------
# 4. Native-C Stage Executors for ExpM2LFarFieldEngine
# ---------------------------------------------------------------------------


def _run_exp_e2e_csr_native_c(
    w_re: np.ndarray,
    w_im: np.ndarray,
    phi_re: np.ndarray,
    phi_im: np.ndarray,
    starts: np.ndarray,
    sbox: np.ndarray,
    cid: np.ndarray,
    v_re: np.ndarray,
    v_im: np.ndarray,
    *,
    use_fp16_storage: bool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute diagonal E2E CSR shift-and-accumulate in Native-C."""
    on, zero = calls.on, calls.zero
    if v_re.size == 0:
        return
    if sbox.size == 0:
        zero(v_re)
        zero(v_im)
        return
    pair_sbox = Rows(sbox, offsets=starts)
    pair_cid = Rows(cid, offsets=starts)
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re, temporary=True, calls=calls)
        wi_b, wi_s = per_box_rescale_native_c(w_im, temporary=True, calls=calls)
        on(_exp_e2e_fp16_knl())(
            w_re_bits=wr_b,
            w_im_bits=wi_b,
            w_re_scales=wr_s,
            w_im_scales=wi_s,
            phi_re=phi_re,
            phi_im=phi_im,
            pair_sbox=pair_sbox,
            pair_cid=pair_cid,
            v_re=v_re,
            v_im=v_im,
        )
        return
    on(_exp_e2e_csr_knl(np.dtype(v_re.dtype).str))(
        w_re=w_re,
        w_im=w_im,
        phi_re=phi_re,
        phi_im=phi_im,
        pair_sbox=pair_sbox,
        pair_cid=pair_cid,
        v_re=v_re,
        v_im=v_im,
    )


def run_exp_p2m_native_c(
    src_weights: np.ndarray,
    box_gidx: np.ndarray,
    p2m_mat: np.ndarray,
    dst_idx: np.ndarray,
    mpole: np.ndarray,
) -> None:
    """Run ``exp_p2m_volume_kernel`` directly on host NumPy buffers."""
    if box_gidx.size == 0 or mpole.size == 0:
        return
    _exp_p2m_knl(np.dtype(mpole.dtype).str)(
        src_weights=src_weights,
        box_gidx=box_gidx,
        p2m_mat=p2m_mat,
        dst_idx=dst_idx,
        mpole=mpole,
    )


def run_exp_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    par_xor: np.ndarray,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run 8-point octant Walsh--Hadamard M2M directly on host NumPy buffers."""
    on = calls.on
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    n_sh = int(mp_parent.shape[1])
    wh_buf = scratch_pool.get("exp_wh_buf", (hplan.n_parents, 8, n_sh), dt)
    on(_exp_wh_fwd_knl(dt.str))(
        mpole_child=mp_child,
        child_ids=hplan.child_ids,
        child_valid=hplan.child_valid,
        wh_signs=wh_signs,
        wh_buf=wh_buf,
    )
    on(_exp_m2m_knl(dt.str, True))(
        wh_buf=wh_buf,
        t_m2m=hplan.t_m2m,
        par_xor=par_xor,
        dst_parent=hplan.parent_local_ids,
        mpole_parent=mp_parent,
    )


def run_exp_l2l_native_c(
    queue: Any,
    hplan_dev: Any,
    wh_signs: np.ndarray,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run 8-point octant Walsh--Hadamard L2L directly on host NumPy buffers."""
    on = calls.on
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0 or hplan.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    n_sh = int(loc_child.shape[1])
    wh_loc = scratch_pool.get("exp_wh_loc", (hplan.n_parents, 8, n_sh), dt)
    on(_exp_l2l_knl(dt.str))(
        loc_parent=loc_parent,
        src_parent=hplan.parent_local_ids,
        t_l2l_val=hplan.t_l2l_val,
        t_l2l_row=hplan.t_l2l_row,
        wh_loc=wh_loc,
    )
    on(_exp_wh_bwd_knl(dt.str))(
        wh_loc=wh_loc,
        wh_signs=wh_signs,
        child_parent_idx=hplan.active_child_parent,
        child_oct=hplan.active_child_oct,
        child_dst=hplan.active_child_dst,
        loc_child=loc_child,
    )


def run_exp_rsr_m2m_native_c(
    queue: Any,
    hplan_dev: Any,
    mp_child: np.ndarray,
    mp_parent: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run fused :math:`O(p^3)` RSR M2M on host NumPy buffers (lockstep
    ``tile_p=8`` cyclic ``8 -> 4 -> 2 -> 1`` axial collapse for 3D Laplace;
    fused per-parent 4-diagonal RSR for 3D Yukawa; zero DRAM scratch round-trips).
    """
    on = calls.on
    _ = scratch_pool
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0:
        return
    assert hplan.rsr_ops is not None
    rsr = hplan.rsr_ops
    dt = np.dtype(mp_parent.dtype)
    n_sh = int(mp_parent.shape[1])

    if rsr.is_cyclic:
        cap_tp = _select_cyclic_sh_cap(n_sh)
        if cap_tp is None:
            calls.do_not_keep()
            from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

            apply_exp_rsr_m2m_numpy(
                hplan_dev.rsr_ops,
                mp_child,
                hplan.child_ids,
                hplan.child_valid,
                hplan.parent_local_ids,
                mp_parent,
            )
            return
        max_sh, tile_p = cap_tp
        n_par = hplan.n_parents
        n_g = n_par // tile_p
        n_main = n_g * tile_p
        n_rem = n_par - n_main
        if n_g > 0:
            on(_exp_rsr_cyclic_m2m_knl(dt.str, tile_p, max_sh))(
                mpole_child=mp_child,
                child_ids=hplan.child_ids[:n_main].reshape(n_g, tile_p, 8),
                child_valid=hplan.child_valid[:n_main].reshape(n_g, tile_p, 8),
                tz_col=rsr.tz_col,
                tz_val=rsr.tz_val,
                c_col=rsr.c_col,
                c_val=rsr.c_val,
                sz_par=rsr.sz_par,
                sz_sign=rsr.sz_sign,
                half_pow=rsr.half_pow,
                dst_parent=hplan.parent_local_ids[:n_main].reshape(n_g, tile_p),
                mpole_parent=mp_parent,
            )
        if n_rem > 0:
            on(_exp_rsr_cyclic_m2m_knl(dt.str, 1, max_sh))(
                mpole_child=mp_child,
                child_ids=hplan.child_ids[n_main:].reshape(n_rem, 1, 8),
                child_valid=hplan.child_valid[n_main:].reshape(n_rem, 1, 8),
                tz_col=rsr.tz_col,
                tz_val=rsr.tz_val,
                c_col=rsr.c_col,
                c_val=rsr.c_val,
                sz_par=rsr.sz_par,
                sz_sign=rsr.sz_sign,
                half_pow=rsr.half_pow,
                dst_parent=hplan.parent_local_ids[n_main:].reshape(n_rem, 1),
                mpole_parent=mp_parent,
            )
        return

    sh_cap = _select_rsr_sh_cap(n_sh)
    if sh_cap is None:
        calls.do_not_keep()
        from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

        apply_exp_rsr_m2m_numpy(
            hplan_dev.rsr_ops,
            mp_child,
            hplan.child_ids,
            hplan.child_valid,
            hplan.parent_local_ids,
            mp_parent,
        )
        return

    on(_exp_rsr_m2m_fused_knl(dt.str, sh_cap))(
        mpole_child=mp_child,
        child_ids=hplan.child_ids,
        child_valid=hplan.child_valid,
        oct_pos_lut=rsr.oct_pos_lut,
        oct_neg_lut=rsr.oct_neg_lut,
        dk_signs=rsr.dk_signs,
        s_inv=rsr.s_inv,
        rz_cos=rsr.rz_cos,
        rz_sin=rsr.rz_sin,
        rz_partner=rsr.rz_partner,
        dy_t_col=rsr.dy_t_col,
        dy_t_val=rsr.dy_t_val,
        z_m2m_col=rsr.z_m2m_col,
        z_m2m_val=rsr.z_m2m_val,
        row_eo=rsr.z_m2m_row_eo,
        dy_col=rsr.dy_col,
        dy_val=rsr.dy_val,
        dst_parent=hplan.parent_local_ids,
        mpole_parent=mp_parent,
    )


def run_exp_rsr_l2l_native_c(
    queue: Any,
    hplan_dev: Any,
    loc_parent: np.ndarray,
    loc_child: np.ndarray,
    scratch_pool: HostScratchPool,
    *,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Run fused :math:`O(p^3)` exact-transpose RSR L2L on host NumPy buffers
    (lockstep ``tile_p=8`` cyclic ``1 -> 2 -> 4 -> 8`` for 3D Laplace; fused
    per-parent 4-diagonal RSR for 3D Yukawa; zero DRAM scratch round-trips).
    """
    on = calls.on
    _ = scratch_pool
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0 or hplan.n_active_children == 0:
        return
    assert hplan.rsr_ops is not None
    rsr = hplan.rsr_ops
    dt = np.dtype(loc_child.dtype)
    n_sh = int(loc_child.shape[1])

    if rsr.is_cyclic:
        cap_tp = _select_cyclic_sh_cap(n_sh)
        if cap_tp is None:
            calls.do_not_keep()
            from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

            apply_exp_rsr_l2l_numpy(
                hplan_dev.rsr_ops,
                loc_parent,
                hplan.parent_local_ids,
                hplan.active_child_parent,
                hplan.active_child_oct,
                hplan.active_child_dst,
                loc_child,
            )
            return
        max_sh, tile_p = cap_tp
        n_par = hplan.n_parents
        n_g = n_par // tile_p
        n_main = n_g * tile_p
        n_rem = n_par - n_main
        assert hplan.cyclic_slot_cache is not None
        slots = hplan.cyclic_slot_cache.get(tile_p)
        if slots is None:
            slots = _build_cyclic_group_slots(
                hplan.active_child_parent,
                hplan.active_child_oct,
                hplan.active_child_dst,
                n_par,
                tile_p,
            )
            hplan.cyclic_slot_cache[tile_p] = slots
        main_dst, main_oct, main_tp, rem_dst, rem_oct, rem_tp = slots
        if n_g > 0:
            on(_exp_rsr_cyclic_l2l_knl(dt.str, tile_p, max_sh))(
                loc_parent=loc_parent,
                src_parent=hplan.parent_local_ids[:n_main].reshape(n_g, tile_p),
                ct_col=rsr.ct_col,
                ct_val=rsr.ct_val,
                tz_ev_col=rsr.tz_ev_col,
                tz_ev_val=rsr.tz_ev_val,
                tz_od_col=rsr.tz_od_col,
                tz_od_val=rsr.tz_od_val,
                sz_sign=rsr.sz_sign,
                half_pow=rsr.half_pow,
                grp_child_dst=main_dst,
                grp_child_oct=main_oct,
                grp_child_tp=main_tp,
                loc_child=loc_child,
            )
        if n_rem > 0:
            on(_exp_rsr_cyclic_l2l_knl(dt.str, 1, max_sh))(
                loc_parent=loc_parent,
                src_parent=hplan.parent_local_ids[n_main:].reshape(n_rem, 1),
                ct_col=rsr.ct_col,
                ct_val=rsr.ct_val,
                tz_ev_col=rsr.tz_ev_col,
                tz_ev_val=rsr.tz_ev_val,
                tz_od_col=rsr.tz_od_col,
                tz_od_val=rsr.tz_od_val,
                sz_sign=rsr.sz_sign,
                half_pow=rsr.half_pow,
                grp_child_dst=rem_dst,
                grp_child_oct=rem_oct,
                grp_child_tp=rem_tp,
                loc_child=loc_child,
            )
        return

    assert hplan.par_child_dst is not None and hplan.par_child_oct is not None
    sh_cap = _select_rsr_sh_cap(n_sh)
    if sh_cap is None:
        calls.do_not_keep()
        from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

        apply_exp_rsr_l2l_numpy(
            hplan_dev.rsr_ops,
            loc_parent,
            hplan.parent_local_ids,
            hplan.active_child_parent,
            hplan.active_child_oct,
            hplan.active_child_dst,
            loc_child,
        )
        return

    on(_exp_rsr_l2l_fused_knl(dt.str, sh_cap))(
        loc_parent=loc_parent,
        src_parent=hplan.parent_local_ids,
        dk_signs=rsr.dk_signs,
        rz_cos=rsr.rz_cos,
        rz_sin=rsr.rz_sin,
        rz_partner=rsr.rz_partner,
        dy_t_col=rsr.dy_t_col,
        dy_t_val=rsr.dy_t_val,
        z_ev_col=rsr.z_l2l_ev_col,
        z_ev_val=rsr.z_l2l_ev_val,
        z_od_col=rsr.z_l2l_od_col,
        z_od_val=rsr.z_l2l_od_val,
        dy_col=rsr.dy_col,
        dy_val=rsr.dy_val,
        oct_signs=rsr.oct_signs,
        oct_to_k=rsr.oct_to_k,
        oct_odd_sgn=rsr.oct_odd_sgn,
        par_child_dst=hplan.par_child_dst,
        par_child_oct=hplan.par_child_oct,
        loc_child=loc_child,
    )


_GPU_CYCLIC_CL_CACHE: WeakKeyDictionary[Any, dict[tuple[Any, ...], Any]] = (
    WeakKeyDictionary()
)


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL GPU cyclic RSR execution."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def _get_gpu_cyclic_device_state(
    queue: Any, hplan_dev: Any, dt: np.dtype[Any]
) -> dict[str, Any]:
    """Upload and cache 2D affine GPU cyclic RSR tables on *queue*."""
    cached = getattr(hplan_dev, "_rsr_gpu_cl_state", None)
    if cached is not None and cached["ctx"] is queue.context and cached["dt"] == dt:
        return cached
    cla = _require_pyopencl_array()

    ops = hplan_dev.rsr_ops
    state = {
        "ctx": queue.context,
        "dt": dt,
        "sh_of_nch": cla.to_device(
            queue, np.ascontiguousarray(ops.sh_of_nch, dtype=np.int32)
        ),
        "mask_nch": cla.to_device(
            queue, np.ascontiguousarray(ops.mask_nch, dtype=dt)
        ),
        "deg_of_sh": cla.to_device(
            queue, np.ascontiguousarray(ops.deg_of_sh, dtype=np.int32)
        ),
        "ch_of_sh": cla.to_device(
            queue, np.ascontiguousarray(ops.ch_of_sh, dtype=np.int32)
        ),
        "sz_sign_nch": cla.to_device(
            queue, np.ascontiguousarray(ops.sz_sign_nch, dtype=dt)
        ),
        "half_pow_n": cla.to_device(
            queue, np.ascontiguousarray(ops.half_pow_n, dtype=dt)
        ),
        "tz_ev": cla.to_device(
            queue, np.ascontiguousarray(ops.tz_ev_gpu_2d, dtype=dt)
        ),
        "tz_od": cla.to_device(
            queue, np.ascontiguousarray(ops.tz_od_gpu_2d, dtype=dt)
        ),
        "tz_l2l_ev": cla.to_device(
            queue, np.ascontiguousarray(ops.tz_l2l_ev_gpu_2d, dtype=dt)
        ),
        "tz_l2l_od": cla.to_device(
            queue, np.ascontiguousarray(ops.tz_l2l_od_gpu_2d, dtype=dt)
        ),
        "c_mat": cla.to_device(queue, np.ascontiguousarray(ops.c_gpu_2d, dtype=dt)),
        "ct_mat": cla.to_device(
            queue, np.ascontiguousarray(ops.ct_gpu_2d, dtype=dt)
        ),
    }
    with contextlib.suppress(Exception):
        object.__setattr__(hplan_dev, "_rsr_gpu_cl_state", state)
    return state


def _select_gpu_cyclic_wg_dims(
    queue: Any,
    n_deg: int,
    n_ch: int,
    n_sh: int,
    deg_cap: int,
    ch_cap: int,
    dt: np.dtype[Any],
) -> tuple[int, int, int] | None:
    """Choose device-compatible ``(wg_ch, wg_deg, wg_epilogue)`` or ``None`` if
    the device lacks local memory or work-group capacity for the cyclic kernel.
    """
    local_bytes = 8 * deg_cap * ch_cap * dt.itemsize
    dev = getattr(queue, "device", None)
    max_wg = int(getattr(dev, "max_work_group_size", 512))
    max_local = int(getattr(dev, "local_mem_size", 48 * 1024))
    max_wi = getattr(dev, "max_work_item_sizes", None)
    max_wi0 = int(max_wi[0]) if max_wi and len(max_wi) >= 1 else max_wg
    max_wi1 = int(max_wi[1]) if max_wi and len(max_wi) >= 2 else max_wg
    if local_bytes > max_local:
        return None
    wg_ch = 32 if n_ch >= 32 else 16
    wg_deg = 16 if n_deg >= 16 else 8
    while wg_ch > max_wi0 and wg_ch > 1:
        wg_ch //= 2
    while wg_deg > max_wi1 and wg_deg > 1:
        wg_deg //= 2
    while wg_ch * wg_deg > max_wg:
        if wg_deg >= wg_ch and wg_deg > 1:
            wg_deg //= 2
        elif wg_ch > 1:
            wg_ch //= 2
        else:
            return None
    if wg_ch * wg_deg > max_wg or wg_ch < 1 or wg_deg < 1:
        return None
    wg_ep = 64 if n_sh >= 64 else 32
    while (wg_ep > max_wg or wg_ep > max_wi0) and wg_ep > 1:
        wg_ep //= 2
    if wg_ep < 1:
        return None
    return (wg_ch, wg_deg, wg_ep)


def run_exp_rsr_cyclic_m2m_opencl(
    queue: Any,
    hplan_dev: Any,
    mp_child: Any,
    mp_parent: Any,
    *,
    wait_for: Any = None,
    allocator: Any = None,
) -> Any | None:
    """Launch workgroup shared-memory (``__local``) fused cyclic M2M on OpenCL.

    Returns the completion ``cl.Event``, or ``None`` if *order* exceeds the
    ``< 48 KiB`` shared-memory bucket or device work-group/local-memory limits.
    """
    cla = _require_pyopencl_array()

    from volumential._runtime.device import collect_events

    n_par = int(hplan_dev.n_parents)
    if n_par == 0:
        return None
    ops = hplan_dev.rsr_ops
    dt = np.dtype(mp_parent.dtype)
    caps = _select_gpu_cyclic_deg_cap(int(ops.order), dt)
    if caps is None:
        return None
    deg_cap, ch_cap = caps
    n_deg = int(ops.order) + 1
    n_ch = 2 * int(ops.order) + 1
    n_sh = int(mp_parent.shape[1])
    wg_dims = _select_gpu_cyclic_wg_dims(
        queue, n_deg, n_ch, n_sh, deg_cap, ch_cap, dt
    )
    if wg_dims is None:
        return None
    wg_ch, wg_deg, wg_unp = wg_dims
    state = _get_gpu_cyclic_device_state(queue, hplan_dev, dt)

    ctx_cache = _GPU_CYCLIC_CL_CACHE.setdefault(queue.context, {})
    key_m = ("m2m", deg_cap, ch_cap, wg_ch, wg_deg, dt.str)
    comp_m = ctx_cache.get(key_m)
    if comp_m is None:
        sched_m = exp_rsr_cyclic_m2m_gpu_schedule(deg_cap, ch_cap, wg_ch, wg_deg, dt)
        comp_m = sched_m.compiled(inner_opencl_context(queue.context)).checking_once(
            "child_ids", "sh_of_nch"
        )
        ctx_cache[key_m] = comp_m

    key_u = ("m2m_unpack", wg_unp, dt.str)
    comp_u = ctx_cache.get(key_u)
    if comp_u is None:
        sched_u = exp_rsr_cyclic_m2m_unpack_gpu_schedule(wg_unp, dt)
        comp_u = sched_u.compiled(inner_opencl_context(queue.context)).checking_once(
            "deg_of_sh", "ch_of_sh", "dst_parent"
        )
        ctx_cache[key_u] = comp_u

    mp_2d = cla.empty(queue, (n_par, n_deg, n_ch), dtype=dt, allocator=allocator)
    evts = collect_events(
        wait_for,
        mp_child,
        hplan_dev.child_ids_dev,
        hplan_dev.child_valid_dev,
        state["sh_of_nch"],
        state["mask_nch"],
        state["sz_sign_nch"],
        state["half_pow_n"],
        state["tz_ev"],
        state["tz_od"],
        state["c_mat"],
    )
    e1 = comp_m.launch(
        queue,
        wait_for=evts or None,
        auto_events=True,
        mpole_child=mp_child,
        child_ids=hplan_dev.child_ids_dev,
        child_valid=hplan_dev.child_valid_dev,
        sh_of_nch=state["sh_of_nch"],
        mask_nch=state["mask_nch"],
        sz_sign_nch=state["sz_sign_nch"],
        half_pow_n=state["half_pow_n"],
        tz_ev=state["tz_ev"],
        tz_od=state["tz_od"],
        c_mat=state["c_mat"],
        mpole_parent_2d=mp_2d,
    )
    evts2 = collect_events(
        [e1],
        mp_parent,
        hplan_dev.parent_local_ids_dev,
        state["deg_of_sh"],
        state["ch_of_sh"],
    )
    return comp_u.launch(
        queue,
        wait_for=evts2 or None,
        auto_events=True,
        mpole_parent_2d=mp_2d,
        deg_of_sh=state["deg_of_sh"],
        ch_of_sh=state["ch_of_sh"],
        dst_parent=hplan_dev.parent_local_ids_dev,
        mpole_parent=mp_parent,
    )


def run_exp_rsr_cyclic_l2l_opencl(
    queue: Any,
    hplan_dev: Any,
    loc_parent: Any,
    loc_child: Any,
    *,
    wait_for: Any = None,
    allocator: Any = None,
) -> Any | None:
    """Launch workgroup shared-memory (``__local``) fused cyclic L2L on OpenCL.

    Returns the completion ``cl.Event``, or ``None`` if *order* exceeds the
    ``< 48 KiB`` shared-memory bucket capacity.
    """
    cla = _require_pyopencl_array()

    from volumential._runtime.device import collect_events

    n_par = int(hplan_dev.n_parents)
    if n_par == 0 or int(hplan_dev.n_active_children) == 0:
        return None
    ops = hplan_dev.rsr_ops
    dt = np.dtype(loc_child.dtype)
    caps = _select_gpu_cyclic_deg_cap(int(ops.order), dt)
    if caps is None:
        return None
    deg_cap, ch_cap = caps
    n_deg = int(ops.order) + 1
    n_ch = 2 * int(ops.order) + 1
    n_sh = int(loc_child.shape[1])
    wg_dims = _select_gpu_cyclic_wg_dims(
        queue, n_deg, n_ch, n_sh, deg_cap, ch_cap, dt
    )
    if wg_dims is None:
        return None
    wg_ch, wg_deg, wg_sc = wg_dims
    state = _get_gpu_cyclic_device_state(queue, hplan_dev, dt)

    ctx_cache = _GPU_CYCLIC_CL_CACHE.setdefault(queue.context, {})
    key_l = ("l2l", deg_cap, ch_cap, wg_ch, wg_deg, dt.str)
    comp_l = ctx_cache.get(key_l)
    if comp_l is None:
        sched_l = exp_rsr_cyclic_l2l_gpu_schedule(deg_cap, ch_cap, wg_ch, wg_deg, dt)
        comp_l = sched_l.compiled(inner_opencl_context(queue.context)).checking_once(
            "src_parent", "sh_of_nch"
        )
        ctx_cache[key_l] = comp_l

    key_s = ("l2l_scatter", wg_sc, dt.str)
    comp_s = ctx_cache.get(key_s)
    if comp_s is None:
        sched_s = exp_rsr_cyclic_l2l_scatter_gpu_schedule(wg_sc, dt)
        comp_s = sched_s.compiled(inner_opencl_context(queue.context)).checking_once(
            "deg_of_sh",
            "ch_of_sh",
            "child_parent_idx",
            "child_oct",
            "child_dst",
        )
        ctx_cache[key_s] = comp_s

    lc_oct_2d = cla.empty(
        queue, (n_par, 8, n_deg, n_ch), dtype=dt, allocator=allocator
    )
    evts = collect_events(
        wait_for,
        loc_parent,
        hplan_dev.parent_local_ids_dev,
        state["sh_of_nch"],
        state["mask_nch"],
        state["sz_sign_nch"],
        state["half_pow_n"],
        state["ct_mat"],
        state["tz_l2l_ev"],
        state["tz_l2l_od"],
    )
    e1 = comp_l.launch(
        queue,
        wait_for=evts or None,
        auto_events=True,
        loc_parent=loc_parent,
        src_parent=hplan_dev.parent_local_ids_dev,
        sh_of_nch=state["sh_of_nch"],
        mask_nch=state["mask_nch"],
        sz_sign_nch=state["sz_sign_nch"],
        half_pow_n=state["half_pow_n"],
        ct_mat=state["ct_mat"],
        tz_l2l_ev=state["tz_l2l_ev"],
        tz_l2l_od=state["tz_l2l_od"],
        loc_child_oct_2d=lc_oct_2d,
    )
    evts2 = collect_events(
        [e1],
        loc_child,
        hplan_dev.active_child_parent_dev,
        hplan_dev.active_child_oct_dev,
        hplan_dev.active_child_dst_dev,
        state["deg_of_sh"],
        state["ch_of_sh"],
    )
    return comp_s.launch(
        queue,
        wait_for=evts2 or None,
        auto_events=True,
        loc_child_oct_2d=lc_oct_2d,
        deg_of_sh=state["deg_of_sh"],
        ch_of_sh=state["ch_of_sh"],
        child_parent_idx=hplan_dev.active_child_parent_dev,
        child_oct=hplan_dev.active_child_oct_dev,
        child_dst=hplan_dev.active_child_dst_dev,
        loc_child=loc_child,
    )


def run_exp_l2p_native_c(
    loc: np.ndarray,
    src_idx: np.ndarray,
    l2p_mat: np.ndarray,
    box_gidx: np.ndarray,
    pot: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Run ``exp_l2p_volume_kernel`` directly on host NumPy buffers."""
    if src_idx.size == 0 or pot.size == 0:
        return
    _exp_l2p_knl(np.dtype(loc.dtype).str, np.dtype(pot.dtype).str, bool(accumulate))(
        loc=loc,
        src_idx=src_idx,
        l2p_mat=l2p_mat,
        box_gidx=box_gidx,
        pot=pot,
    )


def run_exp_list34_csr_native_c(
    x_src: np.ndarray,
    case_mats_t: np.ndarray,
    starts: np.ndarray,
    sbox: np.ndarray,
    case_ids: np.ndarray,
    scales: np.ndarray,
    dst_idx: np.ndarray,
    y_out: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Apply List 3 or List 4 on host NumPy buffers.

    *case_mats_t* has axes (case, input, output), transposed against the matrices
    of ``exp_list34_csr_kernel``.
    """
    if dst_idx.size == 0 or y_out.size == 0:
        return
    _exp_list34_knl(np.dtype(y_out.dtype).str, bool(accumulate))(
        x_src=x_src,
        case_mats_t=case_mats_t,
        pair_sbox=Rows(sbox, offsets=starts),
        pair_case=Rows(case_ids, offsets=starts),
        pair_scale=Rows(scales, offsets=starts),
        dst_idx=dst_idx,
        y_out=y_out,
    )


def flush_fp32_subnormals_native_c(
    x: np.ndarray,
    *,
    out: np.ndarray | None = None,
    thresh_buf: np.ndarray | None = None,
    rel_tol: float = 1e-12,
) -> np.ndarray:
    """Zero float32 entries below ``max(FLT_MIN, rel_tol * max_abs)``.

    Prevents x86-64 microcode subnormal traps on far-tail Gaussian densities
    during ``fp32`` FMM solves while leaving ``float64``, empty, zero, and
    non-finite arrays untouched.
    """
    if np.dtype(x.dtype) != np.dtype(np.float32) or x.size == 0:
        return x
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    dst = np.empty_like(x_arr) if out is None else out
    t_buf = np.empty((1,), dtype=np.float32) if thresh_buf is None else thresh_buf
    max_abs = max(abs(float(x_arr.min())), abs(float(x_arr.max())))
    if math.isfinite(max_abs) and max_abs > 0.0:
        t_buf[0] = np.float32(
            max(float(np.finfo(np.float32).tiny), float(rel_tol) * max_abs)
        )
    else:
        t_buf[0] = np.float32(0.0)
    _flush_fp32_subnormals_knl()(
        x=x_arr.ravel(),
        thresh=t_buf.ravel(),
        out=dst.ravel(),
    )
    return dst


def run_exp_level_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    use_fp16_e2e: bool,
    scratch_pool: HostScratchPool,
    calls: DirectCalls = DIRECT_CALLS,
) -> None:
    """Execute 3D ``M2E -> E2E (6 cones) -> E2L`` on host NumPy arrays."""
    on, zero = calls.on, calls.zero
    plan_lv = _mirror_exp_level_m2l_plan(queue, plan_lv_dev)
    if plan_lv.n_total_pairs == 0 or plan_lv.n_src_lev == 0:
        return
    ops = plan_lv.ops
    dt = np.dtype(mp_lev.dtype)
    dt_str = dt.str
    n_b = plan_lv.n_src_lev
    n_sh = ops.n_sh
    n_ch = ops.n_ch
    n_lam = ops.n_lam
    inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))

    wig_ow = on(_exp_wigner_knl(dt_str, False))
    wig_acc = on(_exp_wigner_knl(dt_str, True))
    m2e_rad = on(_exp_m2e_rad_knl(dt_str))
    m2e_az_ring = on(_exp_m2e_az_ring_knl(dt_str))
    e2l_az_ring = on(_exp_e2l_az_ring_knl(dt_str))
    e2l_ow = on(_exp_e2l_rad_knl(dt_str, False))
    e2l_acc = on(_exp_e2l_rad_knl(dt_str, True))

    tile_b = 8
    sh_cap = _select_tiled_sh_half_cap(
        int(ops.ev_sh_flat.size), int(ops.od_sh_flat.size)
    )
    ch_cap = _select_tiled_ch_half_cap(
        int(ops.ch_re_idx.size), int(ops.ch_im_idx.size)
    )
    wig_cap = _select_wigner_sh_cap(n_sh)
    can_tile = n_b >= tile_b and sh_cap is not None
    if can_tile:
        n_g = (n_b + tile_b - 1) // tile_b
        n_b_pad = n_g * tile_b
        use_pad = n_b_pad > n_b
        assert sh_cap is not None
        m2e_rad_t = on(_exp_m2e_rad_tiled_knl(dt_str, tile_b, sh_cap))
        m2e_az_t = on(
            _exp_m2e_az_tiled_knl(
                dt_str,
                tile_b,
                _DEFAULT_TILED_CH_HALF if ch_cap is None else ch_cap,
            )
        )
        e2l_az_t = on(_exp_e2l_az_tiled_knl(dt_str, tile_b))
        e2l_ow_t = on(_exp_e2l_rad_tiled_knl(dt_str, False, tile_b, sh_cap))
        e2l_acc_t = on(_exp_e2l_rad_tiled_knl(dt_str, True, tile_b, sh_cap))
        wig_ow_t = (
            on(_exp_wigner_tiled_knl(dt_str, False, tile_b, wig_cap))
            if wig_cap is not None
            else None
        )
        wig_acc_t = (
            on(_exp_wigner_tiled_knl(dt_str, True, tile_b, wig_cap))
            if wig_cap is not None
            else None
        )
        c_pos_t = scratch_pool.get("exp_c_pos_t", (n_g, n_lam, n_ch, tile_b), dt)
        c_neg_t = scratch_pool.get("exp_c_neg_t", (n_g, n_lam, n_ch, tile_b), dt)
        d_pos_t = scratch_pool.get("exp_d_pos_t", (n_g, n_lam, n_ch, tile_b), dt)
        d_neg_t = scratch_pool.get("exp_d_neg_t", (n_g, n_lam, n_ch, tile_b), dt)
        c_pos_rem = None
        c_neg_rem = None
        d_pos_rem = None
        d_neg_rem = None
    else:
        n_g = 0
        n_b_pad = n_b
        use_pad = False
        m2e_rad_t = None
        m2e_az_t = None
        e2l_az_t = None
        e2l_ow_t = None
        e2l_acc_t = None
        wig_ow_t = None
        wig_acc_t = None
        c_pos_t = None
        c_neg_t = None
        d_pos_t = None
        d_neg_t = None
        c_pos_rem = scratch_pool.get("exp_c_pos", (n_b, n_lam, n_ch), dt)
        c_neg_rem = scratch_pool.get("exp_c_neg", (n_b, n_lam, n_ch), dt)
        d_pos_rem = scratch_pool.get("exp_d_pos", (n_b, n_lam, n_ch), dt)
        d_neg_rem = scratch_pool.get("exp_d_neg", (n_b, n_lam, n_ch), dt)

    if use_pad:
        mp_work = scratch_pool.get("exp_mp_pad", (n_b_pad, n_sh), dt)
        loc_work = scratch_pool.get("exp_loc_pad", (n_b_pad, n_sh), dt)
        on(_exp_copy_rows_knl(dt_str))(src=mp_lev, dst=mp_work[:n_b])
        zero(mp_work[n_b:])
        zero(loc_work)
    else:
        mp_work = mp_lev
        loc_work = loc_lev

    rot_tmp = scratch_pool.get("exp_rot_tmp", (n_b_pad, n_sh), dt)
    loc_rot = scratch_pool.get("exp_loc_rot", (n_b_pad, n_sh), dt)

    for ax in range(3):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mp_frame = mp_work
        else:
            w_fwd = ops.w_z2y if ax == 1 else ops.w_z2x
            if wig_ow_t is not None:
                wig_ow_t(
                    inp=mp_work.reshape(n_g, tile_b, n_sh),
                    w_val=w_fwd,
                    w_col=ops.w_col,
                    out=rot_tmp.reshape(n_g, tile_b, n_sh),
                )
            else:
                wig_ow(inp=mp_work, w_val=w_fwd, w_col=ops.w_col, out=rot_tmp)
            mp_frame = rot_tmp

        if can_tile:
            assert m2e_rad_t is not None
            assert c_pos_t is not None and c_neg_t is not None
            m2e_rad_t(
                mpole=mp_frame.reshape(n_g, tile_b, n_sh),
                ev_id=ops.ev_id_rows,
                od_id=ops.od_id_rows,
                ev_sh_flat=ops.ev_sh_flat,
                od_sh_flat=ops.od_sh_flat,
                rad_ev_val=ops.rad_m2e_ev,
                rad_od_val=ops.rad_m2e_od,
                c_pos_t=c_pos_t,
                c_neg_t=c_neg_t,
            )
        else:
            assert c_pos_rem is not None and c_neg_rem is not None
            m2e_rad(
                mpole=mp_frame,
                rad_even_val=ops.rad_even_val,
                rad_even_col=ops.rad_even_col,
                rad_odd_val=ops.rad_odd_val,
                rad_odd_col=ops.rad_odd_col,
                c_pos=c_pos_rem,
                c_neg=c_neg_rem,
            )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w_re = scratch_pool.get("exp_w_re", (n_b_pad, n_exp_ax), dt)
        w_im = scratch_pool.get("exp_w_im", (n_b_pad, n_exp_ax), dt)
        v_re = scratch_pool.get("exp_v_re", (n_b_pad, n_exp_ax), dt)
        v_im = scratch_pool.get("exp_v_im", (n_b_pad, n_exp_ax), dt)
        w_re_e2e = w_re[:n_b] if use_pad else w_re
        w_im_e2e = w_im[:n_b] if use_pad else w_im
        v_re_e2e = v_re[:n_b] if use_pad else v_re
        v_im_e2e = v_im[:n_b] if use_pad else v_im

        for cone_id, c_t, d_t, c_rem, d_rem, is_active in (
            (cone_pos, c_pos_t, d_pos_t, c_pos_rem, d_pos_rem, has_pos),
            (cone_neg, c_neg_t, d_neg_t, c_neg_rem, d_neg_rem, has_neg),
        ):
            if not is_active:
                if d_t is not None:
                    zero(d_t)
                if d_rem is not None:
                    zero(d_rem)
                continue

            if can_tile:
                assert m2e_az_t is not None and c_t is not None
                m2e_az_t(
                    c_ring_t=c_t,
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_re_t=ops.az_m2e_re_pt[ax],
                    az_im_t=ops.az_m2e_im_pt[ax],
                    w_re=w_re.reshape(n_g, tile_b, n_exp_ax),
                    w_im=w_im.reshape(n_g, tile_b, n_exp_ax),
                )
            else:
                assert c_rem is not None
                m2e_az_ring(
                    c_ring=c_rem,
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_re=ops.az_m2e_re_p[ax],
                    az_im=ops.az_m2e_im_p[ax],
                    w_re=w_re,
                    w_im=w_im,
                )

            ms_z = (
                plan_lv.merge_z_pos
                if cone_id == 0
                else (plan_lv.merge_z_neg if cone_id == 1 else None)
            )
            ms_y = (
                plan_lv.merge_y_pos
                if cone_id == 2
                else (plan_lv.merge_y_neg if cone_id == 3 else None)
            )
            if ms_z is not None:
                u_re = scratch_pool.get(
                    "exp_ms_u_re", (ms_z.n_src_slabs, n_exp_ax), dt
                )
                u_im = scratch_pool.get(
                    "exp_ms_u_im", (ms_z.n_src_slabs, n_exp_ax), dt
                )
                q_re = scratch_pool.get(
                    "exp_ms_q_re", (ms_z.n_tgt_slabs, n_exp_ax), dt
                )
                q_im = scratch_pool.get(
                    "exp_ms_q_im", (ms_z.n_tgt_slabs, n_exp_ax), dt
                )
                on(_exp_e2e_merge_knl(dt_str))(
                    w_re=w_re_e2e,
                    w_im=w_im_e2e,
                    slab_children=ms_z.src_children,
                    slab_valid=ms_z.src_valid,
                    sh_re=ms_z.merge_re,
                    sh_im=ms_z.merge_im,
                    u_re=u_re,
                    u_im=u_im,
                )
                _run_exp_e2e_csr_native_c(
                    u_re,
                    u_im,
                    ms_z.slab_phi_re,
                    ms_z.slab_phi_im,
                    ms_z.slab_starts,
                    ms_z.slab_sbox,
                    ms_z.slab_cid,
                    q_re,
                    q_im,
                    use_fp16_storage=use_fp16_e2e,
                    calls=calls,
                )
                on(_exp_e2e_split_z_knl(dt_str))(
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
                    v_re=v_re_e2e,
                    v_im=v_im_e2e,
                )
            elif ms_y is not None:
                u_re = scratch_pool.get(
                    "exp_ms_u_re", (ms_y.n_src_slabs, n_exp_ax), dt
                )
                u_im = scratch_pool.get(
                    "exp_ms_u_im", (ms_y.n_src_slabs, n_exp_ax), dt
                )
                q_re = scratch_pool.get(
                    "exp_ms_q_re", (ms_y.n_tgt_slabs, n_exp_ax), dt
                )
                q_im = scratch_pool.get(
                    "exp_ms_q_im", (ms_y.n_tgt_slabs, n_exp_ax), dt
                )
                on(_exp_e2e_merge_knl(dt_str))(
                    w_re=w_re_e2e,
                    w_im=w_im_e2e,
                    slab_children=ms_y.src_children,
                    slab_valid=ms_y.src_valid,
                    sh_re=ms_y.merge_re,
                    sh_im=ms_y.merge_im,
                    u_re=u_re,
                    u_im=u_im,
                )
                _run_exp_e2e_csr_native_c(
                    u_re,
                    u_im,
                    ms_y.slab_phi_re,
                    ms_y.slab_phi_im,
                    ms_y.slab_starts,
                    ms_y.slab_sbox,
                    ms_y.slab_cid,
                    q_re,
                    q_im,
                    use_fp16_storage=use_fp16_e2e,
                    calls=calls,
                )
                on(_exp_e2e_split_y_knl(dt_str))(
                    q_re=q_re,
                    q_im=q_im,
                    tgt_slab=ms_y.tgt_slab,
                    tgt_x_id=ms_y.tgt_x_id,
                    x_re=ms_y.split_x_re,
                    x_im=ms_y.split_x_im,
                    v_re=v_re_e2e,
                    v_im=v_im_e2e,
                )
            else:
                csr_c = plan_lv.direct_cones[cone_id]
                _run_exp_e2e_csr_native_c(
                    w_re_e2e,
                    w_im_e2e,
                    ops.shift_re[cone_id],
                    ops.shift_im[cone_id],
                    csr_c.starts,
                    csr_c.sbox,
                    csr_c.cid,
                    v_re_e2e,
                    v_im_e2e,
                    use_fp16_storage=use_fp16_e2e,
                    calls=calls,
                )

            if use_pad:
                zero(v_re[n_b:])
                zero(v_im[n_b:])

            if can_tile:
                assert e2l_az_t is not None and d_t is not None
                e2l_az_t(
                    v_re=v_re.reshape(n_g, tile_b, n_exp_ax),
                    v_im=v_im.reshape(n_g, tile_b, n_exp_ax),
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_adj_re_t=ops.az_e2l_re_pt[ax],
                    az_adj_im_t=ops.az_e2l_im_pt[ax],
                    d_ring_t=d_t,
                )
            else:
                assert d_rem is not None
                e2l_az_ring(
                    v_re=v_re,
                    v_im=v_im,
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_adj_re=ops.az_e2l_re_p[ax],
                    az_adj_im=ops.az_e2l_im_p[ax],
                    d_ring=d_rem,
                )

        if ax == 0:
            if can_tile:
                assert e2l_acc_t is not None
                assert d_pos_t is not None and d_neg_t is not None
                e2l_acc_t(
                    d_pos_t=d_pos_t,
                    d_neg_t=d_neg_t,
                    ev_id=ops.ev_id_rows,
                    od_id=ops.od_id_rows,
                    rad_e2l_ev=ops.rad_e2l_ev,
                    rad_e2l_od=ops.rad_e2l_od,
                    ev_sh_flat=ops.ev_sh_flat,
                    od_sh_flat=ops.od_sh_flat,
                    inv_box_ext=inv_b,
                    loc_out=loc_work.reshape(n_g, tile_b, n_sh),
                )
            else:
                assert d_pos_rem is not None and d_neg_rem is not None
                e2l_acc(
                    d_pos=d_pos_rem,
                    d_neg=d_neg_rem,
                    rad_adj=ops.rad_e2l_val,
                    sh_to_ch=ops.sh_to_ch,
                    sh_z_par=ops.sh_z_par,
                    inv_box_ext=inv_b,
                    loc_out=loc_work,
                )
        else:
            if can_tile:
                assert e2l_ow_t is not None
                assert d_pos_t is not None and d_neg_t is not None
                e2l_ow_t(
                    d_pos_t=d_pos_t,
                    d_neg_t=d_neg_t,
                    ev_id=ops.ev_id_rows,
                    od_id=ops.od_id_rows,
                    rad_e2l_ev=ops.rad_e2l_ev,
                    rad_e2l_od=ops.rad_e2l_od,
                    ev_sh_flat=ops.ev_sh_flat,
                    od_sh_flat=ops.od_sh_flat,
                    inv_box_ext=inv_b,
                    loc_out=loc_rot.reshape(n_g, tile_b, n_sh),
                )
            else:
                assert d_pos_rem is not None and d_neg_rem is not None
                e2l_ow(
                    d_pos=d_pos_rem,
                    d_neg=d_neg_rem,
                    rad_adj=ops.rad_e2l_val,
                    sh_to_ch=ops.sh_to_ch,
                    sh_z_par=ops.sh_z_par,
                    inv_box_ext=inv_b,
                    loc_out=loc_rot,
                )
            w_inv = ops.w_y2z if ax == 1 else ops.w_x2z
            if wig_acc_t is not None:
                wig_acc_t(
                    inp=loc_rot.reshape(n_g, tile_b, n_sh),
                    w_val=w_inv,
                    w_col=ops.w_col,
                    out=loc_work.reshape(n_g, tile_b, n_sh),
                )
            else:
                wig_acc(inp=loc_rot, w_val=w_inv, w_col=ops.w_col, out=loc_work)

    if use_pad:
        on(_exp_accum_rows_knl(dt_str))(src=loc_work[:n_b], dst=loc_lev)


__all__ = [
    "all_exp_native_c_schedules",
    "all_exp_rsr_gpu_schedules",
    "clear_exp_native_c_cache",
    "exp_e2e_csr_cpu_kernel",
    "exp_e2e_fp16_csr_cpu_kernel",
    "exp_e2e_merge_cpu_kernel",
    "exp_e2l_azimuthal_cpu_kernel",
    "exp_e2l_azimuthal_ring_cpu_kernel",
    "exp_e2l_azimuthal_tiled_cpu_kernel",
    "exp_e2l_radial_cpu_kernel",
    "exp_e2l_radial_tiled_cpu_kernel",
    "exp_m2e_azimuthal_cpu_kernel",
    "exp_m2e_azimuthal_ring_cpu_kernel",
    "exp_m2e_azimuthal_tiled_cpu_kernel",
    "exp_m2e_radial_cpu_kernel",
    "exp_m2e_radial_tiled_cpu_kernel",
    "exp_rsr_cyclic_l2l_cpu_kernel",
    "exp_rsr_cyclic_l2l_gpu_kernel",
    "exp_rsr_cyclic_l2l_gpu_schedule",
    "exp_rsr_cyclic_l2l_scatter_gpu_kernel",
    "exp_rsr_cyclic_l2l_scatter_gpu_schedule",
    "exp_rsr_cyclic_m2m_cpu_kernel",
    "exp_rsr_cyclic_m2m_gpu_kernel",
    "exp_rsr_cyclic_m2m_gpu_schedule",
    "exp_rsr_cyclic_m2m_unpack_gpu_kernel",
    "exp_rsr_cyclic_m2m_unpack_gpu_schedule",
    "exp_rsr_l2l_fused_cpu_kernel",
    "exp_rsr_m2m_fused_cpu_kernel",
    "exp_wigner_rotate_cpu_kernel",
    "exp_wigner_rotate_tiled_cpu_kernel",
    "flush_fp32_subnormals_cpu_kernel",
    "flush_fp32_subnormals_native_c",
    "run_exp_l2l_native_c",
    "run_exp_l2p_native_c",
    "run_exp_level_m2l_native_c",
    "run_exp_list34_csr_native_c",
    "run_exp_m2m_native_c",
    "run_exp_p2m_native_c",
    "run_exp_rsr_cyclic_l2l_opencl",
    "run_exp_rsr_cyclic_m2m_opencl",
    "run_exp_rsr_l2l_native_c",
    "run_exp_rsr_m2m_native_c",
]
