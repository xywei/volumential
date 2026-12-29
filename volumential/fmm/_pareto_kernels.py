# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels replacing the raw C99 harness in ``fast_volume_pareto``.

Provides compact, flat-axis, multi-target (Native-C, OpenCL, WebAssembly) and
precision-generic (``float32``/``float64``) Loopty ``@kernel`` definitions and
checked :class:`~loopty.Schedule` builders for:

1. Batched matrix multiply and 1D localized Gaussian box-integral quadrature
   (:func:`pareto_batched_matmul_kernel`, :func:`pareto_build_1d_gauss_mats_kernel`),
2. Parity-folded 3D Sum-of-Gaussians (SOG) List-1 sweeps with flattened
   ``q2 = q * q`` unit-stride inner axes (batched self-only & mode-parallel
   coupled dense/low-rank sweeps, box-parallel sweeps, and cross-level
   separable contractions),
3. Adaptive 3D Schmidt solid-harmonic List-3 M2P, List-4 P2L, and smooth GL P2P
   (:func:`pareto_sh_m2p_kernel`, :func:`pareto_sh_p2l_kernel`,
   :func:`pareto_smooth_p2p_kernel`),
4. 3D Box-DMK separable axis-0 contractions (upward/downward octant transfers
   and batch 3D transforms), parity-folded half-spectrum proxy <-> PW slab
   transforms, and 3-stage colleague PW shifts,
5. 6-cone Exponential M2L (Wigner rotation, radial/azimuthal M2E & E2L,
   CSR/merge/split E2E) and cyclic :math:`O(p^3)` RSR M2M/L2L.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import abs as l_abs, exp, fmax, fmin, sqrt, where

from volumential._runtime.native_c_backend import compile_native_c_kernel


(
    _m_p,
    _n_p,
    _k_p,
    _q_p,
    _q2_p,
    _qo_p,
    _n_sh_p,
    _n_al_p,
    _n_gl_p,
    _n_s0_p,
    _n_s1_p,
    _n_s2_p,
    _n_m_p,
    _rank_p,
    _n_grp_p,
    _n_lv_p,
    _n_bx_p,
    _n_q3_p,
    _ord_p,
    _ord1_p,
    _n_in_p,
    _n_out_p,
    _n_oth_p,
    _n_par_p,
    _n_int_p,
    _n_ph_p,
    _n_pw_p,
    _n_hf_p,
    _n_hz_p,
    _n_xy_pw_p,
    _n_lam_p,
    _n_ch_p,
    _n_chre_p,
    _n_chim_p,
    _n_exp_p,
    _k_ev_p,
    _k_od_p,
    _n_sl_p,
    _n_mk_p,
    _n_tgt_p,
    _n_phi_p,
    _n_xy_p,
    _n_shift_p,
) = dims(
    "m_p n_p k_p q_p q2_p qo_p n_sh_p n_al_p n_gl_p "
    "n_s0_p n_s1_p n_s2_p n_m_p rank_p n_grp_p n_lv_p n_bx_p n_q3_p "
    "ord_p ord1_p n_in_p n_out_p n_oth_p n_par_p n_int_p "
    "n_ph_p n_pw_p n_hf_p n_hz_p n_xy_pw_p n_lam_p n_ch_p n_chre_p n_chim_p "
    "n_exp_p k_ev_p k_od_p n_sl_p n_mk_p n_tgt_p n_phi_p n_xy_p n_shift_p"
)

_grp_pairs_p = Ragged("grp_pairs_p")
_ring_modes_p = Ragged("ring_modes_p")
_e2e_pairs_p = Ragged("e2e_pairs_p")
_tz_rows_p = Ragged("tz_rows_p")
_c_rows_p = Ragged("c_rows_p")
_ct_rows_p = Ragged("ct_rows_p")
_ev_rows_p = Ragged("ev_rows_p")
_od_rows_p = Ragged("od_rows_p")

_T_p = DType("T_p")

_INV_4PI: float = 0.079577471545947667884441881686257181
_SQRT2: float = 1.414213562373095048801688724209698079


# ---------------------------------------------------------------------------
# 1. Batched Matrix Multiply & 1D Localized Gaussian Quadrature Tables
# ---------------------------------------------------------------------------


@kernel
def pareto_batched_matmul_kernel(
    a_mat: Arr[Fin[_m_p], Fin[_k_p], _T_p],  # pyright: ignore
    b_mat: Arr[Fin[_k_p], Fin[_n_p], _T_p],  # pyright: ignore
    c_mat: Arr[Fin[_m_p], Fin[_n_p], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Compute row-major ``C = A @ B`` (or ``C += A @ B``), unit-stride in ``n``."""
    for i in c_mat.dom:
        if not accumulate:
            for j in c_mat.dom[0]:
                c_mat[i, j] = 0.0
        for k in b_mat.dom:
            aik = let(a_mat[i, k])
            for j in b_mat.dom[0]:
                c_mat[i, j] += aik * b_mat[k, j]


@kernel
def pareto_build_1d_gauss_mats_kernel(
    alphas: Arr[Fin[_n_al_p], _T_p],  # pyright: ignore
    shifts: Arr[Fin[_n_shift_p], _T_p],  # pyright: ignore
    scale_t: _T_p,  # pyright: ignore
    scale_s: _T_p,  # pyright: ignore
    xi: Arr[Fin[_q_p], _T_p],  # pyright: ignore
    bw: Arr[Fin[_q_p], _T_p],  # pyright: ignore
    gx: Arr[Fin[_n_gl_p], _T_p],  # pyright: ignore
    gw: Arr[Fin[_n_gl_p], _T_p],  # pyright: ignore
    out_mats: Arr[Fin[_n_shift_p], Fin[_n_al_p], Fin[_q_p], Fin[_q_p], _T_p],  # pyright: ignore
):
    """Build 1D localized Gaussian quadrature tables ``(S, A, q, q)``."""
    for is_i in shifts.dom:
        for m in alphas.dom:
            alpha = let(alphas[m])
            sh = let(shifts[is_i])
            eff_alpha = let(alpha * scale_s * scale_s)
            sigma = let(
                where(
                    eff_alpha > 1.0e-12,
                    1.0 / sqrt(where(eff_alpha > 1.0e-12, eff_alpha, 1.0)),
                    1.0e6,
                )
            )
            r_cut = let(6.5 * sigma)
            lvals = scratch((xi.dom,), dtype=_T_p)
            hit_flags = scratch((xi.dom,), dtype=_T_p)
            cuts = scratch((Fin[5],), dtype=_T_p)
            for i in xi.dom:
                for j in xi.dom:
                    out_mats[is_i, m, i, j] = 0.0
                c_y = let((sh + scale_t * xi[i]) / scale_s)
                lo = let(fmax(-0.5, c_y - r_cut))
                hi = let(fmax(lo, fmin(0.5, c_y + r_cut)))
                cuts[0] = lo
                cuts[1] = where(
                    eff_alpha > 1.5, fmax(lo, fmin(hi, c_y - 2.0 * sigma)), hi
                )
                cuts[2] = where(eff_alpha > 1.5, fmax(lo, fmin(hi, c_y)), hi)
                cuts[3] = where(
                    eff_alpha > 1.5, fmax(lo, fmin(hi, c_y + 2.0 * sigma)), hi
                )
                cuts[4] = hi
                for ip in Fin.loop(4):
                    a_end = let(cuts[ip])
                    b_end = let(cuts[ip + 1])
                    mid = let(0.5 * (a_end + b_end))
                    half = let(0.5 * (b_end - a_end))
                    for ig in gx.dom:
                        y = let(mid + half * gx[ig])
                        diff = let((sh + scale_t * xi[i]) - scale_s * y)
                        arg = let(alpha * diff * diff)
                        arg_c = let(fmin(arg, 700.0))
                        w = let(
                            where(
                                (half > 0.0) & (arg <= 680.0),
                                half * gw[ig] * scale_s * exp(-arg_c),
                                0.0,
                            )
                        )
                        w_use = let(where(l_abs(w) >= 1.0e-300, w, 0.0))
                        sum_w = scratch((1,), dtype=_T_p)
                        any_hit = scratch((1,), dtype=_T_p)
                        sum_w[0] = 0.0
                        any_hit[0] = 0.0
                        for j in xi.dom:
                            d_y = let(y - xi[j])
                            is_hit = let(l_abs(d_y) < 1.0e-14)
                            hf = let(where(is_hit, 1.0, 0.0))
                            hit_flags[j] = hf
                            any_hit[0] += hf
                            safe_d = let(where(is_hit, 1.0, d_y))
                            t_v = let(where(is_hit, 0.0, bw[j] / safe_d))
                            lvals[j] = t_v
                            sum_w[0] += t_v
                        has_hit = let(any_hit[0] > 0.5)
                        safe_s = let(where(has_hit, 1.0, sum_w[0]))
                        inv_s = let(1.0 / safe_s)
                        for j in xi.dom:
                            lj = let(
                                where(has_hit, hit_flags[j], lvals[j] * inv_s)
                            )
                            out_mats[is_i, m, i, j] += w_use * lj
                for j in xi.dom:
                    v_ij = let(out_mats[is_i, m, i, j])
                    out_mats[is_i, m, i, j] = where(
                        l_abs(v_ij) < 1.0e-300, 0.0, v_ij
                    )


# ---------------------------------------------------------------------------
# 2. Flat-Axis Parity-Folded 3D SOG List-1 & Separable Contraction Kernels
# ---------------------------------------------------------------------------


def _emit_parity_flat(
    src_arr: Any,
    e_blk: Any,
    o_blk: Any,
    ve: Any,
    vo: Any,
    ye_row: Any,
    yo_row: Any,
    ybuf: Any,
    *,
    is_odd: bool,
    q2_dom: Any,
    m_prefix: tuple[Any, ...] = (),
    src_prefix: tuple[Any, ...] = (),
    scale_self: Any | None = None,
) -> None:
    """Emit unit-stride ``p``-innermost parity-folded axis-0 matmul."""
    e_dom = Fin[_qo_p + 1] if is_odd else Fin[_qo_p]
    o_dom = Fin[_qo_p]
    q_expr = 2 * _qo_p + 1 if is_odd else 2 * _qo_p

    for j in o_dom:
        for p in q2_dom:
            a = let(src_arr[(*src_prefix, j, p)])
            b_val = let(src_arr[(*src_prefix, q_expr - 1 - j, p)])
            ve[j, p] = a + b_val
            vo[j, p] = a - b_val
    if is_odd:
        for p in q2_dom:
            ve[_qo_p, p] = src_arr[(*src_prefix, _qo_p, p)]

    for i in o_dom:
        for p in q2_dom:
            ye_row[p] = 0.0
            yo_row[p] = 0.0
        for j in e_dom:
            ej = let(e_blk[(*m_prefix, i, j)])
            for p in q2_dom:
                ye_row[p] += ej * ve[j, p]
        for j in o_dom:
            oj = let(o_blk[(*m_prefix, i, j)])
            for p in q2_dom:
                yo_row[p] += oj * vo[j, p]
        if scale_self is not None:
            for p in q2_dom:
                ybuf[i, p] = scale_self * (ye_row[p] + yo_row[p])
                ybuf[q_expr - 1 - i, p] = scale_self * (ye_row[p] - yo_row[p])
        else:
            for p in q2_dom:
                ybuf[i, p] = ye_row[p] + yo_row[p]
                ybuf[q_expr - 1 - i, p] = ye_row[p] - yo_row[p]

    if is_odd:
        for p in q2_dom:
            ye_row[p] = 0.0
        for j in e_dom:
            ejm = let(e_blk[(*m_prefix, _qo_p, j)])
            for p in q2_dom:
                ye_row[p] += ejm * ve[j, p]
        if scale_self is not None:
            for p in q2_dom:
                ybuf[_qo_p, p] = scale_self * ye_row[p]
        else:
            for p in q2_dom:
                ybuf[_qo_p, p] = ye_row[p]


def _emit_parity_batch_body(
    src_arr: Any,
    e_blk: Any,
    o_blk: Any,
    dst_arr: Any,
    *,
    is_odd: bool,
    batched_m: bool,
    src_has_m: bool,
    w_arr: Any | None = None,
    accumulate: bool = False,
) -> None:
    """Emit flat ``(q, q2) -> (q2, q)`` parity-folded sweep (single or batched)."""
    q_expr = 2 * _qo_p + 1 if is_odd else 2 * _qo_p
    q_dom = Fin[q_expr]
    q2_dom = Fin[_q2_p]
    e_dom = Fin[_qo_p + 1] if is_odd else Fin[_qo_p]
    o_dom = Fin[_qo_p]

    if batched_m:
        for m in e_blk.dom:
            ve = scratch((e_dom, q2_dom), dtype=_T_p)
            vo = scratch((o_dom, q2_dom), dtype=_T_p)
            ye_row = scratch((q2_dom,), dtype=_T_p)
            yo_row = scratch((q2_dom,), dtype=_T_p)
            ybuf = scratch((q_dom, q2_dom), dtype=_T_p)
            wm = let(w_arr[m]) if w_arr is not None else let(1.0)
            for b in Fin[_n_s0_p]:
                _emit_parity_flat(
                    src_arr,
                    e_blk,
                    o_blk,
                    ve,
                    vo,
                    ye_row,
                    yo_row,
                    ybuf,
                    is_odd=is_odd,
                    q2_dom=q2_dom,
                    m_prefix=(m,),
                    src_prefix=(m, b) if src_has_m else (b,),
                )
                for p in q2_dom:
                    for i in q_dom:
                        dst_arr[m, b, p, i] = wm * ybuf[i, p]
    else:
        for b in src_arr.dom:
            ve = scratch((e_dom, q2_dom), dtype=_T_p)
            vo = scratch((o_dom, q2_dom), dtype=_T_p)
            ye_row = scratch((q2_dom,), dtype=_T_p)
            yo_row = scratch((q2_dom,), dtype=_T_p)
            ybuf = scratch((q_dom, q2_dom), dtype=_T_p)
            _emit_parity_flat(
                src_arr,
                e_blk,
                o_blk,
                ve,
                vo,
                ye_row,
                yo_row,
                ybuf,
                is_odd=is_odd,
                q2_dom=q2_dom,
                src_prefix=(b,),
            )
            if accumulate:
                for p in q2_dom:
                    for i in q_dom:
                        dst_arr[b, p, i] += ybuf[i, p]
            else:
                for p in q2_dom:
                    for i in q_dom:
                        dst_arr[b, p, i] = ybuf[i, p]


@kernel
def pareto_sog_parity_rot_even_kernel(
    src: Arr[Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_s0_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Single-stage parity-folded axis-0 matmul + cyclic rot (even ``q``)."""
    _emit_parity_batch_body(
        src,
        e_blk,
        o_blk,
        dst,
        is_odd=False,
        batched_m=False,
        src_has_m=False,
        accumulate=accumulate,
    )


@kernel
def pareto_sog_parity_rot_odd_kernel(
    src: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_s0_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Single-stage parity-folded axis-0 matmul + cyclic rot (odd ``q``)."""
    _emit_parity_batch_body(
        src,
        e_blk,
        o_blk,
        dst,
        is_odd=True,
        batched_m=False,
        src_has_m=False,
        accumulate=accumulate,
    )


@kernel
def pareto_sog_self_batch_x_even_kernel(
    src: Arr[Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
):
    """Mode-parallel self-only SOG Stage X across all ``m`` (even ``q``)."""
    _emit_parity_batch_body(
        src, e_blk, o_blk, dst, is_odd=False, batched_m=True, src_has_m=False
    )


@kernel
def pareto_sog_self_batch_x_odd_kernel(
    src: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
):
    """Mode-parallel self-only SOG Stage X across all ``m`` (odd ``q``)."""
    _emit_parity_batch_body(
        src, e_blk, o_blk, dst, is_odd=True, batched_m=True, src_has_m=False
    )


@kernel
def pareto_sog_self_batch_yz_even_kernel(
    src: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    weights: Arr[Fin[_n_m_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
):
    """Mode-parallel self-only SOG Stage Y/Z across all ``m`` (even ``q``)."""
    _emit_parity_batch_body(
        src,
        e_blk,
        o_blk,
        dst,
        is_odd=False,
        batched_m=True,
        src_has_m=True,
        w_arr=weights,
    )


@kernel
def pareto_sog_self_batch_yz_odd_kernel(
    src: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    weights: Arr[Fin[_n_m_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
):
    """Mode-parallel self-only SOG Stage Y/Z across all ``m`` (odd ``q``)."""
    _emit_parity_batch_body(
        src,
        e_blk,
        o_blk,
        dst,
        is_odd=True,
        batched_m=True,
        src_has_m=True,
        w_arr=weights,
    )


def _emit_coupled_flat_stage(
    src_all: Any,
    prev_idx: Any,
    prev_sc: Any,
    self_idx: Any,
    self_sc: Any,
    next_idx: Any,
    next_sc: Any,
    e_blk: Any,
    o_blk: Any,
    g_pos: Any,
    g_neg: Any,
    u_pos: Any | None,
    v_pos: Any | None,
    u_neg: Any | None,
    v_neg: Any | None,
    w_arr: Any | None,
    weight_scale: Any | None,
    dst: Any,
    *,
    is_odd: bool,
    is_lowrank: bool,
    batched_m: bool,
    src_has_m: bool,
    accumulate: bool,
) -> None:
    """Emit flat-axis coupled SOG sweep stage (box-parallel or mode-parallel)."""
    q_expr = 2 * _qo_p + 1 if is_odd else 2 * _qo_p
    q_dom = Fin[q_expr]
    q2_dom = Fin[_q2_p]
    e_dom = Fin[_qo_p + 1] if is_odd else Fin[_qo_p]
    o_dom = Fin[_qo_p]

    def _do_one_box(
        b: Any,
        ve: Any,
        vo: Any,
        ye_row: Any,
        yo_row: Any,
        ybuf: Any,
        lr_tmp: Any | None,
        m_pre: tuple[Any, ...],
        s_pre: tuple[Any, ...],
        d_pre: tuple[Any, ...],
        sc_out: Any,
    ) -> None:
        ss = let(self_sc[b])
        bs = let(self_idx[b])
        if ss != 0.0:
            _emit_parity_flat(
                src_all,
                e_blk,
                o_blk,
                ve,
                vo,
                ye_row,
                yo_row,
                ybuf,
                is_odd=is_odd,
                q2_dom=q2_dom,
                m_prefix=m_pre,
                src_prefix=(*s_pre, bs),
                scale_self=ss,
            )
        else:
            for i in q_dom:
                for p in q2_dom:
                    ybuf[i, p] = 0.0

        sp = let(prev_sc[b])
        bp = let(prev_idx[b])
        if sp != 0.0:
            if is_lowrank:
                assert u_pos is not None and v_pos is not None and lr_tmp is not None
                r_dom = Fin[_rank_p]
                for r in r_dom:
                    for p in q2_dom:
                        lr_tmp[r, p] = 0.0
                    for j in q_dom:
                        vrj = let(v_pos[(*m_pre, r, j)])
                        for p in q2_dom:
                            lr_tmp[r, p] += vrj * src_all[(*s_pre, bp, j, p)]
                for i in q_dom:
                    for r in r_dom:
                        uir = let(sp * u_pos[(*m_pre, i, r)])
                        for p in q2_dom:
                            ybuf[i, p] += uir * lr_tmp[r, p]
            else:
                for i2 in o_dom:
                    r0 = let(2 * i2)
                    r1 = let(2 * i2 + 1)
                    for j in q_dom:
                        gp0 = let(sp * g_pos[(*m_pre, r0, j)])
                        gp1 = let(sp * g_pos[(*m_pre, r1, j)])
                        for p in q2_dom:
                            sv = let(src_all[(*s_pre, bp, j, p)])
                            ybuf[r0, p] += gp0 * sv
                            ybuf[r1, p] += gp1 * sv
                if is_odd:
                    rl = let(2 * _qo_p)
                    for j in q_dom:
                        gpl = let(sp * g_pos[(*m_pre, rl, j)])
                        for p in q2_dom:
                            ybuf[rl, p] += gpl * src_all[(*s_pre, bp, j, p)]

        sn = let(next_sc[b])
        bn = let(next_idx[b])
        if sn != 0.0:
            if is_lowrank:
                assert u_neg is not None and v_neg is not None and lr_tmp is not None
                r_dom = Fin[_rank_p]
                for r in r_dom:
                    for p in q2_dom:
                        lr_tmp[r, p] = 0.0
                    for j in q_dom:
                        vrj = let(v_neg[(*m_pre, r, j)])
                        for p in q2_dom:
                            lr_tmp[r, p] += vrj * src_all[(*s_pre, bn, j, p)]
                for i in q_dom:
                    for r in r_dom:
                        uir = let(sn * u_neg[(*m_pre, i, r)])
                        for p in q2_dom:
                            ybuf[i, p] += uir * lr_tmp[r, p]
            else:
                for i2 in o_dom:
                    r0 = let(2 * i2)
                    r1 = let(2 * i2 + 1)
                    for j in q_dom:
                        gn0 = let(sn * g_neg[(*m_pre, r0, j)])
                        gn1 = let(sn * g_neg[(*m_pre, r1, j)])
                        for p in q2_dom:
                            sv = let(src_all[(*s_pre, bn, j, p)])
                            ybuf[r0, p] += gn0 * sv
                            ybuf[r1, p] += gn1 * sv
                if is_odd:
                    rl = let(2 * _qo_p)
                    for j in q_dom:
                        gnl = let(sn * g_neg[(*m_pre, rl, j)])
                        for p in q2_dom:
                            ybuf[rl, p] += gnl * src_all[(*s_pre, bn, j, p)]

        if accumulate:
            for p in q2_dom:
                for i in q_dom:
                    dst[(*d_pre, b, p, i)] += sc_out * ybuf[i, p]
        else:
            for p in q2_dom:
                for i in q_dom:
                    dst[(*d_pre, b, p, i)] = sc_out * ybuf[i, p]

    if batched_m:
        for m in e_blk.dom:
            ve = scratch((e_dom, q2_dom), dtype=_T_p)
            vo = scratch((o_dom, q2_dom), dtype=_T_p)
            ye_row = scratch((q2_dom,), dtype=_T_p)
            yo_row = scratch((q2_dom,), dtype=_T_p)
            ybuf = scratch((q_dom, q2_dom), dtype=_T_p)
            lr_tmp = (
                scratch((Fin[_rank_p], q2_dom), dtype=_T_p) if is_lowrank else None
            )
            wm = let(w_arr[m]) if w_arr is not None else let(1.0)
            for b in prev_idx.dom:
                _do_one_box(
                    b,
                    ve,
                    vo,
                    ye_row,
                    yo_row,
                    ybuf,
                    lr_tmp,
                    (m,),
                    (m,) if src_has_m else (),
                    (m,),
                    wm,
                )
    else:
        for b in prev_idx.dom:
            ve = scratch((e_dom, q2_dom), dtype=_T_p)
            vo = scratch((o_dom, q2_dom), dtype=_T_p)
            ye_row = scratch((q2_dom,), dtype=_T_p)
            yo_row = scratch((q2_dom,), dtype=_T_p)
            ybuf = scratch((q_dom, q2_dom), dtype=_T_p)
            lr_tmp = (
                scratch((Fin[_rank_p], q2_dom), dtype=_T_p) if is_lowrank else None
            )
            _do_one_box(
                b,
                ve,
                vo,
                ye_row,
                yo_row,
                ybuf,
                lr_tmp,
                (),
                (),
                (),
                weight_scale if weight_scale is not None else 1.0,
            )


@kernel
def pareto_sog_batch_dense_x_even_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    g_pos: Arr[Fin[_n_m_p], Fin[2 * _qo_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    g_neg: Arr[Fin[_n_m_p], Fin[2 * _qo_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
):
    """Mode-parallel dense coupled SOG Stage X (even ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        None,
        None,
        None,
        None,
        None,
        None,
        dst,
        is_odd=False,
        is_lowrank=False,
        batched_m=True,
        src_has_m=False,
        accumulate=False,
    )


@kernel
def pareto_sog_batch_dense_x_odd_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    g_pos: Arr[Fin[_n_m_p], Fin[2 * _qo_p + 1], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    g_neg: Arr[Fin[_n_m_p], Fin[2 * _qo_p + 1], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
):
    """Mode-parallel dense coupled SOG Stage X (odd ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        None,
        None,
        None,
        None,
        None,
        None,
        dst,
        is_odd=True,
        is_lowrank=False,
        batched_m=True,
        src_has_m=False,
        accumulate=False,
    )


@kernel
def pareto_sog_batch_dense_yz_even_kernel(
    src_all: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    g_pos: Arr[Fin[_n_m_p], Fin[2 * _qo_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    g_neg: Arr[Fin[_n_m_p], Fin[2 * _qo_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    weights: Arr[Fin[_n_m_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
):
    """Mode-parallel dense coupled SOG Stage Y/Z (even ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        None,
        None,
        None,
        None,
        weights,
        None,
        dst,
        is_odd=False,
        is_lowrank=False,
        batched_m=True,
        src_has_m=True,
        accumulate=False,
    )


@kernel
def pareto_sog_batch_dense_yz_odd_kernel(
    src_all: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    g_pos: Arr[Fin[_n_m_p], Fin[2 * _qo_p + 1], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    g_neg: Arr[Fin[_n_m_p], Fin[2 * _qo_p + 1], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    weights: Arr[Fin[_n_m_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
):
    """Mode-parallel dense coupled SOG Stage Y/Z (odd ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        None,
        None,
        None,
        None,
        weights,
        None,
        dst,
        is_odd=True,
        is_lowrank=False,
        batched_m=True,
        src_has_m=True,
        accumulate=False,
    )


@kernel
def pareto_sog_batch_lowrank_x_even_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    u_pos: Arr[Fin[_n_m_p], Fin[2 * _qo_p], Fin[_rank_p], _T_p],  # pyright: ignore
    v_pos: Arr[Fin[_n_m_p], Fin[_rank_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    u_neg: Arr[Fin[_n_m_p], Fin[2 * _qo_p], Fin[_rank_p], _T_p],  # pyright: ignore
    v_neg: Arr[Fin[_n_m_p], Fin[_rank_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
):
    """Mode-parallel low-rank coupled SOG Stage X (even ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        None,
        None,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        None,
        None,
        dst,
        is_odd=False,
        is_lowrank=True,
        batched_m=True,
        src_has_m=False,
        accumulate=False,
    )


@kernel
def pareto_sog_batch_lowrank_x_odd_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    u_pos: Arr[Fin[_n_m_p], Fin[2 * _qo_p + 1], Fin[_rank_p], _T_p],  # pyright: ignore
    v_pos: Arr[Fin[_n_m_p], Fin[_rank_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    u_neg: Arr[Fin[_n_m_p], Fin[2 * _qo_p + 1], Fin[_rank_p], _T_p],  # pyright: ignore
    v_neg: Arr[Fin[_n_m_p], Fin[_rank_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
):
    """Mode-parallel low-rank coupled SOG Stage X (odd ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        None,
        None,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        None,
        None,
        dst,
        is_odd=True,
        is_lowrank=True,
        batched_m=True,
        src_has_m=False,
        accumulate=False,
    )


@kernel
def pareto_sog_batch_lowrank_yz_even_kernel(
    src_all: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    u_pos: Arr[Fin[_n_m_p], Fin[2 * _qo_p], Fin[_rank_p], _T_p],  # pyright: ignore
    v_pos: Arr[Fin[_n_m_p], Fin[_rank_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    u_neg: Arr[Fin[_n_m_p], Fin[2 * _qo_p], Fin[_rank_p], _T_p],  # pyright: ignore
    v_neg: Arr[Fin[_n_m_p], Fin[_rank_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    weights: Arr[Fin[_n_m_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
):
    """Mode-parallel low-rank coupled SOG Stage Y/Z (even ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        None,
        None,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        weights,
        None,
        dst,
        is_odd=False,
        is_lowrank=True,
        batched_m=True,
        src_has_m=True,
        accumulate=False,
    )


@kernel
def pareto_sog_batch_lowrank_yz_odd_kernel(
    src_all: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_n_m_p], Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_n_m_p], Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    u_pos: Arr[Fin[_n_m_p], Fin[2 * _qo_p + 1], Fin[_rank_p], _T_p],  # pyright: ignore
    v_pos: Arr[Fin[_n_m_p], Fin[_rank_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    u_neg: Arr[Fin[_n_m_p], Fin[2 * _qo_p + 1], Fin[_rank_p], _T_p],  # pyright: ignore
    v_neg: Arr[Fin[_n_m_p], Fin[_rank_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    weights: Arr[Fin[_n_m_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_m_p], Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
):
    """Mode-parallel low-rank coupled SOG Stage Y/Z (odd ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        None,
        None,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        weights,
        None,
        dst,
        is_odd=True,
        is_lowrank=True,
        batched_m=True,
        src_has_m=True,
        accumulate=False,
    )


@kernel
def pareto_sog_stage_dense_even_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    g_pos: Arr[Fin[2 * _qo_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    g_neg: Arr[Fin[2 * _qo_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    weight_scale: _T_p,  # pyright: ignore
    dst: Arr[Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Box-parallel single-stage dense coupled SOG sweep (even ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        None,
        None,
        None,
        None,
        None,
        weight_scale,
        dst,
        is_odd=False,
        is_lowrank=False,
        batched_m=False,
        src_has_m=False,
        accumulate=accumulate,
    )


@kernel
def pareto_sog_stage_dense_odd_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    g_pos: Arr[Fin[2 * _qo_p + 1], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    g_neg: Arr[Fin[2 * _qo_p + 1], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    weight_scale: _T_p,  # pyright: ignore
    dst: Arr[Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Box-parallel single-stage dense coupled SOG sweep (odd ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        None,
        None,
        None,
        None,
        None,
        weight_scale,
        dst,
        is_odd=True,
        is_lowrank=False,
        batched_m=False,
        src_has_m=False,
        accumulate=accumulate,
    )


@kernel
def pareto_sog_stage_lowrank_even_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    u_pos: Arr[Fin[2 * _qo_p], Fin[_rank_p], _T_p],  # pyright: ignore
    v_pos: Arr[Fin[_rank_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    u_neg: Arr[Fin[2 * _qo_p], Fin[_rank_p], _T_p],  # pyright: ignore
    v_neg: Arr[Fin[_rank_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    weight_scale: _T_p,  # pyright: ignore
    dst: Arr[Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Box-parallel single-stage low-rank coupled SOG sweep (even ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        None,
        None,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        None,
        weight_scale,
        dst,
        is_odd=False,
        is_lowrank=True,
        batched_m=False,
        src_has_m=False,
        accumulate=accumulate,
    )


@kernel
def pareto_sog_stage_lowrank_odd_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + 1], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p + 1], Fin[_qo_p + 1], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    u_pos: Arr[Fin[2 * _qo_p + 1], Fin[_rank_p], _T_p],  # pyright: ignore
    v_pos: Arr[Fin[_rank_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    u_neg: Arr[Fin[2 * _qo_p + 1], Fin[_rank_p], _T_p],  # pyright: ignore
    v_neg: Arr[Fin[_rank_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    weight_scale: _T_p,  # pyright: ignore
    dst: Arr[Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p + 1], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Box-parallel single-stage low-rank coupled SOG sweep (odd ``q``)."""
    _emit_coupled_flat_stage(
        src_all,
        prev_idx,
        prev_sc,
        self_idx,
        self_sc,
        next_idx,
        next_sc,
        e_blk,
        o_blk,
        None,
        None,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        None,
        weight_scale,
        dst,
        is_odd=True,
        is_lowrank=True,
        batched_m=False,
        src_has_m=False,
        accumulate=accumulate,
    )


@kernel
def pareto_sog_accum_modes_kernel(
    out_m: Arr[Fin[_n_m_p], Fin[_n_s0_p], Fin[_n_q3_p], _T_p],  # pyright: ignore
    out_scale: _T_p,  # pyright: ignore
    out_s0: Arr[Fin[_n_s0_p], Fin[_n_q3_p], _T_p],  # pyright: ignore
):
    """Reduce mode-parallel SOG outputs ``out_m[m, b, k]`` into ``out_s0[b, k]``."""
    for b in out_s0.dom:
        for k in out_s0.dom[0]:
            out_s0[b, k] += out_scale * reduce_sum(
                out_m[m, b, k] for m in out_m.dom
            )


@kernel
def pareto_sog_cross_level_kernel(
    tgt_leaf_ids: Arr[Fin[_n_grp_p], Distinct[Fin[_n_lv_p]]],  # pyright: ignore
    pair_src_leaf: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_lv_p]],  # pyright: ignore
    pair_sx: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_shift_p]],  # pyright: ignore
    pair_sy: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_shift_p]],  # pyright: ignore
    pair_sz: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_shift_p]],  # pyright: ignore
    pair_scale: Arr[Fin[_n_grp_p], _grp_pairs_p, _T_p],  # pyright: ignore
    weights: Arr[Fin[_n_m_p], _T_p],  # pyright: ignore
    mats_1d: Arr[Fin[_n_shift_p], Fin[_n_m_p], Fin[_q_p], Fin[_q_p], _T_p],  # pyright: ignore
    active_1d: Arr[Fin[_n_shift_p], Fin[_n_m_p], np.uint8],  # pyright: ignore
    f_leaves: Arr[Fin[_n_lv_p], Fin[_q_p], Fin[_q_p], Fin[_q_p], _T_p],  # pyright: ignore
    out_leaves: Arr[Fin[_n_lv_p], Fin[_q_p], Fin[_q_p], Fin[_q_p], _T_p],  # pyright: ignore
):
    """Cross-level ``Delta ell = +/-1`` 3D separable SOG sweep over CSR groups."""
    q_dom = Fin[_q_p]
    for g in tgt_leaf_ids.dom:
        tl = let(tgt_leaf_ids[g])
        tmp1 = scratch((q_dom, q_dom, q_dom), dtype=_T_p)
        tmp2 = scratch((q_dom, q_dom, q_dom), dtype=_T_p)
        for ip in pair_src_leaf.dom[g]:
            sl = let(pair_src_leaf[g, ip])
            sx = let(pair_sx[g, ip])
            sy = let(pair_sy[g, ip])
            sz = let(pair_sz[g, ip])
            sc = let(pair_scale[g, ip])
            for m in weights.dom:
                act_m = let(active_1d[sx, m] * active_1d[sy, m] * active_1d[sz, m])
                if act_m != 0:
                    w_tot = let(sc * weights[m])
                    for tx in q_dom:
                        for iy in q_dom:
                            for iz in q_dom:
                                tmp1[tx, iy, iz] = 0.0
                        for ix in q_dom:
                            mx_v = let(mats_1d[sx, m, tx, ix])
                            for iy in q_dom:
                                for iz in q_dom:
                                    tmp1[tx, iy, iz] += (
                                        mx_v * f_leaves[sl, ix, iy, iz]
                                    )
                    for tx in q_dom:
                        for ty in q_dom:
                            for iz in q_dom:
                                tmp2[tx, ty, iz] = 0.0
                            for iy in q_dom:
                                my_v = let(mats_1d[sy, m, ty, iy])
                                for iz in q_dom:
                                    tmp2[tx, ty, iz] += my_v * tmp1[tx, iy, iz]
                    for tx in q_dom:
                        for ty in q_dom:
                            for tz in q_dom:
                                acc = let(
                                    reduce_sum(
                                        mats_1d[sz, m, tz, iz] * tmp2[tx, ty, iz]
                                        for iz in q_dom
                                    )
                                )
                                out_leaves[tl, tx, ty, tz] += w_tot * acc


# ---------------------------------------------------------------------------
# 3. Adaptive 3D Schmidt Solid-Harmonic List-3 M2P, List-4 P2L, & Smooth P2P
# ---------------------------------------------------------------------------


def _emit_sh_tables(
    dx: Any,
    dy: Any,
    dz: Any,
    kappa_b: Any,
    a_mat: Any,
    b_mat: Any,
    sec_shift: Any,
    cm_tab: Any,
    sm_tab: Any,
    c_tab: Any,
    s_tab: Any,
    rad_tab: Any,
    term_tab: Any | None,
    *,
    is_yukawa: bool,
) -> None:
    """Fill single-assignment irregular Schmidt SH tables ``(c_tab, s_tab, rad)``."""
    r2 = let(dx * dx + dy * dy + dz * dz)
    r2s = let(where(r2 > 0.0, r2, 1.0))
    inv_r = let(where(r2 > 0.0, 1.0 / sqrt(r2s), 0.0))
    r_val = let(where(r2 > 0.0, sqrt(r2s), 0.0))
    ux = let(dx * inv_r)
    uy = let(dy * inv_r)
    uz = let(dz * inv_r)

    cm_tab[0] = 1.0
    sm_tab[0] = 0.0
    for m_off in Fin[_ord_p]:
        m = let(m_off + 1)
        sc = let(sec_shift[m_off])
        cm_tab[m] = sc * (ux * cm_tab[m_off] - uy * sm_tab[m_off])
        sm_tab[m] = sc * (uy * cm_tab[m_off] + ux * sm_tab[m_off])

    for m in a_mat.dom:
        c_tab[m, m] = cm_tab[m]
        s_tab[m, m] = sm_tab[m]
        if m < _ord_p:
            c_tab[m + 1, m] = a_mat[m + 1, m] * uz * cm_tab[m]
            s_tab[m + 1, m] = a_mat[m + 1, m] * uz * sm_tab[m]
            for n_off in Fin[_ord_p - m - 1]:
                n = let(m + 2 + n_off)
                an_z = let(a_mat[n, m] * uz)
                bn = let(b_mat[n, m])
                c_tab[n, m] = an_z * c_tab[n - 1, m] - bn * c_tab[n - 2, m]
                s_tab[n, m] = an_z * s_tab[n - 1, m] - bn * s_tab[n - 2, m]

    rad_tab[0] = inv_r
    for n_off in Fin[_ord_p]:
        rad_tab[n_off + 1] = rad_tab[n_off] * inv_r

    if is_yukawa:
        assert term_tab is not None
        gr = let(kappa_b * r_val)
        exp_ngr = let(exp(-gr))
        for n in a_mat.dom:
            term_tab[0] = 1.0
            for k_off in Fin[n]:
                k = let(k_off + 1)
                term_tab[k] = (
                    term_tab[k_off]
                    * gr
                    * (2.0 * (n - k + 1))
                    / (k * (2 * n - k + 1))
                )
            poly_v = let(reduce_sum(term_tab[k_i] for k_i in Fin[n + 1]))
            rad_tab[n] = rad_tab[n] * exp_ngr * poly_v


@kernel
def pareto_sh_m2p_kernel(
    tgt_leaf_ids: Arr[Fin[_n_grp_p], Distinct[Fin[_n_lv_p]]],  # pyright: ignore
    pair_src_box: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_bx_p]],  # pyright: ignore
    unit_pts: Arr[Fin[_n_q3_p], Fin[3], _T_p],  # pyright: ignore
    leaf_ctr: Arr[Fin[_n_lv_p], Fin[3], _T_p],  # pyright: ignore
    leaf_h: Arr[Fin[_n_lv_p], _T_p],  # pyright: ignore
    box_ctr: Arr[Fin[_n_bx_p], Fin[3], _T_p],  # pyright: ignore
    box_h: Arr[Fin[_n_bx_p], _T_p],  # pyright: ignore
    kappa: _T_p,  # pyright: ignore
    a_mat: Arr[Fin[_ord1_p], Fin[_ord1_p], _T_p],  # pyright: ignore
    b_mat: Arr[Fin[_ord1_p], Fin[_ord1_p], _T_p],  # pyright: ignore
    sec_shift: Arr[Fin[_ord_p], _T_p],  # pyright: ignore
    sh_cos: Arr[Fin[_ord1_p], Fin[_ord1_p], Fin[_n_sh_p]],  # pyright: ignore
    sh_sin: Arr[Fin[_ord1_p], Fin[_ord1_p], Fin[_n_sh_p]],  # pyright: ignore
    mpoles: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    out_leaves: Arr[Fin[_n_lv_p], Fin[_n_q3_p], _T_p],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Adaptive List-3 Schmidt solid-harmonic M2P (Laplace & Yukawa)."""
    ord1_dom = Fin[_ord1_p]
    for g in tgt_leaf_ids.dom:
        cm_tab = scratch((ord1_dom,), dtype=_T_p)
        sm_tab = scratch((ord1_dom,), dtype=_T_p)
        c_tab = scratch((ord1_dom, ord1_dom), dtype=_T_p)
        s_tab = scratch((ord1_dom, ord1_dom), dtype=_T_p)
        rad_tab = scratch((ord1_dom,), dtype=_T_p)
        term_tab = scratch((ord1_dom,), dtype=_T_p) if is_yukawa else None
        tl = let(tgt_leaf_ids[g])
        tcx = let(leaf_ctr[tl, 0])
        tcy = let(leaf_ctr[tl, 1])
        tcz = let(leaf_ctr[tl, 2])
        th = let(leaf_h[tl])
        for ip in pair_src_box.dom[g]:
            sb = let(pair_src_box[g, ip])
            scx = let(box_ctr[sb, 0])
            scy = let(box_ctr[sb, 1])
            scz = let(box_ctr[sb, 2])
            sh_w = let(box_h[sb])
            inv_sh = let(1.0 / sh_w)
            sc = let(_INV_4PI * inv_sh)
            kb = let(kappa * sh_w)
            for iq in unit_pts.dom:
                dx = let((tcx + th * unit_pts[iq, 0] - scx) * inv_sh)
                dy = let((tcy + th * unit_pts[iq, 1] - scy) * inv_sh)
                dz = let((tcz + th * unit_pts[iq, 2] - scz) * inv_sh)
                _emit_sh_tables(
                    dx,
                    dy,
                    dz,
                    kb,
                    a_mat,
                    b_mat,
                    sec_shift,
                    cm_tab,
                    sm_tab,
                    c_tab,
                    s_tab,
                    rad_tab,
                    term_tab,
                    is_yukawa=is_yukawa,
                )
                for n in a_mat.dom:
                    rv = let(sc * rad_tab[n])
                    out_leaves[tl, iq] += (
                        mpoles[sb, sh_cos[n, 0]] * rv * c_tab[n, 0]
                    )
                    for m_off in Fin[n]:
                        m_i = let(m_off + 1)
                        out_leaves[tl, iq] += (_SQRT2 * rv) * (
                            mpoles[sb, sh_cos[n, m_i]] * c_tab[n, m_i]
                            + mpoles[sb, sh_sin[n, m_i]] * s_tab[n, m_i]
                        )


@kernel
def pareto_sh_p2l_kernel(
    tgt_box_ids: Arr[Fin[_n_grp_p], Distinct[Fin[_n_bx_p]]],  # pyright: ignore
    pair_src_leaf: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_lv_p]],  # pyright: ignore
    unit_pts: Arr[Fin[_n_q3_p], Fin[3], _T_p],  # pyright: ignore
    unit_w: Arr[Fin[_n_q3_p], _T_p],  # pyright: ignore
    leaf_ctr: Arr[Fin[_n_lv_p], Fin[3], _T_p],  # pyright: ignore
    leaf_h: Arr[Fin[_n_lv_p], _T_p],  # pyright: ignore
    box_ctr: Arr[Fin[_n_bx_p], Fin[3], _T_p],  # pyright: ignore
    box_h: Arr[Fin[_n_bx_p], _T_p],  # pyright: ignore
    kappa: _T_p,  # pyright: ignore
    a_mat: Arr[Fin[_ord1_p], Fin[_ord1_p], _T_p],  # pyright: ignore
    b_mat: Arr[Fin[_ord1_p], Fin[_ord1_p], _T_p],  # pyright: ignore
    sec_shift: Arr[Fin[_ord_p], _T_p],  # pyright: ignore
    sh_cos: Arr[Fin[_ord1_p], Fin[_ord1_p], Fin[_n_sh_p]],  # pyright: ignore
    sh_sin: Arr[Fin[_ord1_p], Fin[_ord1_p], Fin[_n_sh_p]],  # pyright: ignore
    f_leaves: Arr[Fin[_n_lv_p], Fin[_n_q3_p], _T_p],  # pyright: ignore
    locals_out: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Adaptive List-4 Schmidt solid-harmonic P2L (Laplace & Yukawa)."""
    ord1_dom = Fin[_ord1_p]
    for g in tgt_box_ids.dom:
        cm_tab = scratch((ord1_dom,), dtype=_T_p)
        sm_tab = scratch((ord1_dom,), dtype=_T_p)
        c_tab = scratch((ord1_dom, ord1_dom), dtype=_T_p)
        s_tab = scratch((ord1_dom, ord1_dom), dtype=_T_p)
        rad_tab = scratch((ord1_dom,), dtype=_T_p)
        term_tab = scratch((ord1_dom,), dtype=_T_p) if is_yukawa else None
        tb = let(tgt_box_ids[g])
        tcx = let(box_ctr[tb, 0])
        tcy = let(box_ctr[tb, 1])
        tcz = let(box_ctr[tb, 2])
        th = let(box_h[tb])
        inv_th = let(1.0 / th)
        kb = let(kappa * th)
        for ip in pair_src_leaf.dom[g]:
            sl = let(pair_src_leaf[g, ip])
            scx = let(leaf_ctr[sl, 0])
            scy = let(leaf_ctr[sl, 1])
            scz = let(leaf_ctr[sl, 2])
            sh_w = let(leaf_h[sl])
            vol_sc = let(sh_w * sh_w * sh_w * _INV_4PI * inv_th)
            for iq in unit_pts.dom:
                qj = let(vol_sc * unit_w[iq] * f_leaves[sl, iq])
                dx = let((scx + sh_w * unit_pts[iq, 0] - tcx) * inv_th)
                dy = let((scy + sh_w * unit_pts[iq, 1] - tcy) * inv_th)
                dz = let((scz + sh_w * unit_pts[iq, 2] - tcz) * inv_th)
                _emit_sh_tables(
                    dx,
                    dy,
                    dz,
                    kb,
                    a_mat,
                    b_mat,
                    sec_shift,
                    cm_tab,
                    sm_tab,
                    c_tab,
                    s_tab,
                    rad_tab,
                    term_tab,
                    is_yukawa=is_yukawa,
                )
                for n in a_mat.dom:
                    rv = let(qj * rad_tab[n])
                    locals_out[tb, sh_cos[n, 0]] += rv * c_tab[n, 0]
                    for m_off in Fin[n]:
                        m_i = let(m_off + 1)
                        locals_out[tb, sh_cos[n, m_i]] += (
                            _SQRT2 * rv * c_tab[n, m_i]
                        )
                        locals_out[tb, sh_sin[n, m_i]] += (
                            _SQRT2 * rv * s_tab[n, m_i]
                        )


@kernel
def pareto_smooth_p2p_kernel(
    tgt_leaf_ids: Arr[Fin[_n_grp_p], Distinct[Fin[_n_lv_p]]],  # pyright: ignore
    pair_src_leaf: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_lv_p]],  # pyright: ignore
    unit_pts: Arr[Fin[_n_q3_p], Fin[3], _T_p],  # pyright: ignore
    unit_w: Arr[Fin[_n_q3_p], _T_p],  # pyright: ignore
    leaf_ctr: Arr[Fin[_n_lv_p], Fin[3], _T_p],  # pyright: ignore
    leaf_h: Arr[Fin[_n_lv_p], _T_p],  # pyright: ignore
    kappa: _T_p,  # pyright: ignore
    f_leaves: Arr[Fin[_n_lv_p], Fin[_n_q3_p], _T_p],  # pyright: ignore
    out_leaves: Arr[Fin[_n_lv_p], Fin[_n_q3_p], _T_p],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Smooth Gauss-Legendre P2P interaction over CSR leaf pairs (Laplace/Yukawa)."""
    for g in tgt_leaf_ids.dom:
        tl = let(tgt_leaf_ids[g])
        tcx = let(leaf_ctr[tl, 0])
        tcy = let(leaf_ctr[tl, 1])
        tcz = let(leaf_ctr[tl, 2])
        th = let(leaf_h[tl])
        for ip in pair_src_leaf.dom[g]:
            sl = let(pair_src_leaf[g, ip])
            scx = let(leaf_ctr[sl, 0])
            scy = let(leaf_ctr[sl, 1])
            scz = let(leaf_ctr[sl, 2])
            sh_w = let(leaf_h[sl])
            vol_sc = let(sh_w * sh_w * sh_w * _INV_4PI)
            for it in unit_pts.dom:
                tx = let(tcx + th * unit_pts[it, 0])
                ty = let(tcy + th * unit_pts[it, 1])
                tz = let(tcz + th * unit_pts[it, 2])
                if is_yukawa:
                    acc = let(
                        reduce_sum(
                            (unit_w[is_i] * f_leaves[sl, is_i])
                            * exp(
                                -kappa
                                * sqrt(
                                    (tx - (scx + sh_w * unit_pts[is_i, 0])) ** 2
                                    + (ty - (scy + sh_w * unit_pts[is_i, 1])) ** 2
                                    + (tz - (scz + sh_w * unit_pts[is_i, 2])) ** 2
                                )
                            )
                            / sqrt(
                                (tx - (scx + sh_w * unit_pts[is_i, 0])) ** 2
                                + (ty - (scy + sh_w * unit_pts[is_i, 1])) ** 2
                                + (tz - (scz + sh_w * unit_pts[is_i, 2])) ** 2
                            )
                            for is_i in unit_pts.dom
                        )
                    )
                    out_leaves[tl, it] += vol_sc * acc
                else:
                    acc = let(
                        reduce_sum(
                            (unit_w[is_i] * f_leaves[sl, is_i])
                            / sqrt(
                                (tx - (scx + sh_w * unit_pts[is_i, 0])) ** 2
                                + (ty - (scy + sh_w * unit_pts[is_i, 1])) ** 2
                                + (tz - (scz + sh_w * unit_pts[is_i, 2])) ** 2
                            )
                            for is_i in unit_pts.dom
                        )
                    )
                    out_leaves[tl, it] += vol_sc * acc


# ---------------------------------------------------------------------------
# 4. 3D Box-DMK Separable Axis Contractions & Parity-Folded PW Kernels
# ---------------------------------------------------------------------------


@kernel
def pareto_dmk_axis0_contract_rot_kernel(
    m_mat: Arr[Fin[_n_out_p], Fin[_n_in_p], _T_p],  # pyright: ignore
    scale: _T_p,  # pyright: ignore
    src: Arr[Fin[_n_bx_p], Fin[_n_in_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_out_p], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Apply axis-0 contraction ``M @ src[b]`` with cyclic transpose."""
    out_dom = Fin[_n_out_p]
    oth_dom = Fin[_n_oth_p]
    for b in src.dom:
        ybuf = scratch((out_dom, oth_dom), dtype=_T_p)
        for tx in out_dom:
            for p in oth_dom:
                ybuf[tx, p] = 0.0
            for sx in m_mat.dom[0]:
                mv = let(scale * m_mat[tx, sx])
                for p in oth_dom:
                    ybuf[tx, p] += mv * src[b, sx, p]
        if accumulate:
            for p in oth_dom:
                for tx in out_dom:
                    dst[b, p, tx] += ybuf[tx, p]
        else:
            for p in oth_dom:
                for tx in out_dom:
                    dst[b, p, tx] = ybuf[tx, p]


@kernel
def pareto_dmk_axis0_octant_select_rot_kernel(
    m_0: Arr[Fin[_n_out_p], Fin[_n_in_p], _T_p],  # pyright: ignore
    m_1: Arr[Fin[_n_out_p], Fin[_n_in_p], _T_p],  # pyright: ignore
    use_right: Arr[Fin[_n_bx_p], np.int32],  # pyright: ignore
    scale: _T_p,  # pyright: ignore
    src: Arr[Fin[_n_bx_p], Fin[_n_in_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_out_p], _T_p],  # pyright: ignore
):
    """Apply per-box left/right octant 1D contraction + cyclic transpose."""
    out_dom = Fin[_n_out_p]
    oth_dom = Fin[_n_oth_p]
    for b in src.dom:
        ur = let(use_right[b] != 0)
        ybuf = scratch((out_dom, oth_dom), dtype=_T_p)
        for tx in out_dom:
            for p in oth_dom:
                ybuf[tx, p] = 0.0
            for sx in m_0.dom[0]:
                mv = let(scale * where(ur, m_1[tx, sx], m_0[tx, sx]))
                for p in oth_dom:
                    ybuf[tx, p] += mv * src[b, sx, p]
        for p in oth_dom:
            for tx in out_dom:
                dst[b, p, tx] = ybuf[tx, p]


@kernel
def pareto_dmk_p2pw_z_kernel(
    c_z: Arr[Fin[_n_hz_p], Fin[_n_ph_p], _T_p],  # pyright: ignore
    s_z: Arr[Fin[_n_hz_p], Fin[_n_ph_p], _T_p],  # pyright: ignore
    val_scale: _T_p,  # pyright: ignore
    pc: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[2 * _n_ph_p], _T_p],  # pyright: ignore
    out_re: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    out_im: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
):
    """DMK forward proxy->PW Z-axis parity-folded transform over slab ``hz``."""
    p_full = 2 * _n_ph_p
    ph_dom = Fin[_n_ph_p]
    for b in pc.dom:
        we = scratch((ph_dom,), dtype=_T_p)
        wo = scratch((ph_dom,), dtype=_T_p)
        for xy in pc.dom[0]:
            for j in ph_dom:
                a_v = let(pc[b, xy, j])
                b_v = let(pc[b, xy, p_full - 1 - j])
                we[j] = a_v + b_v
                wo[j] = a_v - b_v
            for kz in c_z.dom:
                out_re[b, xy, kz] = val_scale * reduce_sum(
                    c_z[kz, jr] * we[jr] for jr in ph_dom
                )
                out_im[b, xy, kz] = (-val_scale) * reduce_sum(
                    s_z[kz, ji] * wo[ji] for ji in ph_dom
                )


@kernel
def pareto_dmk_p2pw_axis_kernel(
    c_fwd: Arr[Fin[_n_hf_p + 1], Fin[_n_ph_p], _T_p],  # pyright: ignore
    s_fwd: Arr[Fin[_n_hf_p + 1], Fin[_n_ph_p], _T_p],  # pyright: ignore
    in_re: Arr[Fin[_n_bx_p], Fin[2 * _n_ph_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    in_im: Arr[Fin[_n_bx_p], Fin[2 * _n_ph_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    out_re: Arr[Fin[_n_bx_p], Fin[2 * _n_hf_p + 1], Fin[_n_oth_p], _T_p],  # pyright: ignore
    out_im: Arr[Fin[_n_bx_p], Fin[2 * _n_hf_p + 1], Fin[_n_oth_p], _T_p],  # pyright: ignore
):
    """DMK forward proxy->PW parity transform along axis 1 (``2*Ph -> 2*M+1``)."""
    p_full = 2 * _n_ph_p
    m_mid = _n_hf_p
    ph_dom = Fin[_n_ph_p]
    oth_dom = Fin[_n_oth_p]

    for b in in_re.dom:
        ae = scratch((ph_dom, oth_dom), dtype=_T_p)
        ao = scratch((ph_dom, oth_dom), dtype=_T_p)
        be = scratch((ph_dom, oth_dom), dtype=_T_p)
        bo = scratch((ph_dom, oth_dom), dtype=_T_p)
        gc_a = scratch((oth_dom,), dtype=_T_p)
        gs_a = scratch((oth_dom,), dtype=_T_p)
        gc_b = scratch((oth_dom,), dtype=_T_p)
        gs_b = scratch((oth_dom,), dtype=_T_p)
        for j in ph_dom:
            for p in oth_dom:
                ra = let(in_re[b, j, p])
                rb = let(in_re[b, p_full - 1 - j, p])
                ia = let(in_im[b, j, p])
                ib = let(in_im[b, p_full - 1 - j, p])
                ae[j, p] = ra + rb
                ao[j, p] = ra - rb
                be[j, p] = ia + ib
                bo[j, p] = ia - ib
        for p in oth_dom:
            gc_a[p] = 0.0
            gs_a[p] = 0.0
            gc_b[p] = 0.0
            gs_b[p] = 0.0
        for j in ph_dom:
            cf0 = let(c_fwd[0, j])
            sf0 = let(s_fwd[0, j])
            for p in oth_dom:
                gc_a[p] += cf0 * ae[j, p]
                gs_a[p] += sf0 * ao[j, p]
                gc_b[p] += cf0 * be[j, p]
                gs_b[p] += sf0 * bo[j, p]
        for p in oth_dom:
            out_re[b, m_mid, p] = gc_a[p] + gs_b[p]
            out_im[b, m_mid, p] = -gs_a[p] + gc_b[p]
        for r_off in Fin[m_mid]:
            r = let(r_off + 1)
            for p in oth_dom:
                gc_a[p] = 0.0
                gs_a[p] = 0.0
                gc_b[p] = 0.0
                gs_b[p] = 0.0
            for j in ph_dom:
                cfr = let(c_fwd[r, j])
                sfr = let(s_fwd[r, j])
                for p in oth_dom:
                    gc_a[p] += cfr * ae[j, p]
                    gs_a[p] += sfr * ao[j, p]
                    gc_b[p] += cfr * be[j, p]
                    gs_b[p] += sfr * bo[j, p]
            for p in oth_dom:
                out_re[b, m_mid + r, p] = gc_a[p] + gs_b[p]
                out_re[b, m_mid - r, p] = gc_a[p] - gs_b[p]
                out_im[b, m_mid + r, p] = -gs_a[p] + gc_b[p]
                out_im[b, m_mid - r, p] = gs_a[p] + gc_b[p]


@kernel
def pareto_dmk_pw2p_axis_kernel(
    c_inv: Arr[Fin[_n_ph_p], Fin[_n_hf_p + 1], _T_p],  # pyright: ignore
    s_inv: Arr[Fin[_n_ph_p], Fin[_n_hf_p + 1], _T_p],  # pyright: ignore
    in_re: Arr[Fin[_n_bx_p], Fin[2 * _n_hf_p + 1], Fin[_n_oth_p], _T_p],  # pyright: ignore
    in_im: Arr[Fin[_n_bx_p], Fin[2 * _n_hf_p + 1], Fin[_n_oth_p], _T_p],  # pyright: ignore
    out_re: Arr[Fin[_n_bx_p], Fin[2 * _n_ph_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    out_im: Arr[Fin[_n_bx_p], Fin[2 * _n_ph_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
):
    """DMK inverse PW->proxy parity transform along axis 1 (``2*M+1 -> 2*Ph``)."""
    p_full = 2 * _n_ph_p
    m_mid = _n_hf_p
    ph_dom = Fin[_n_ph_p]
    hf_dom = Fin[_n_hf_p + 1]
    oth_dom = Fin[_n_oth_p]

    for b in in_re.dom:
        re_e = scratch((hf_dom, oth_dom), dtype=_T_p)
        re_o = scratch((hf_dom, oth_dom), dtype=_T_p)
        im_e = scratch((hf_dom, oth_dom), dtype=_T_p)
        im_o = scratch((hf_dom, oth_dom), dtype=_T_p)
        y_re_e = scratch((oth_dom,), dtype=_T_p)
        y_re_o = scratch((oth_dom,), dtype=_T_p)
        y_im_e = scratch((oth_dom,), dtype=_T_p)
        y_im_o = scratch((oth_dom,), dtype=_T_p)
        for p in oth_dom:
            re_e[0, p] = in_re[b, m_mid, p]
            re_o[0, p] = 0.0
            im_e[0, p] = in_im[b, m_mid, p]
            im_o[0, p] = 0.0
        for r_off in Fin[m_mid]:
            r = let(r_off + 1)
            for p in oth_dom:
                rp = let(in_re[b, m_mid + r, p])
                rm = let(in_re[b, m_mid - r, p])
                ip = let(in_im[b, m_mid + r, p])
                im = let(in_im[b, m_mid - r, p])
                re_e[r, p] = rp + rm
                re_o[r, p] = rp - rm
                im_e[r, p] = ip + im
                im_o[r, p] = ip - im
        for j in ph_dom:
            for p in oth_dom:
                y_re_e[p] = 0.0
                y_re_o[p] = 0.0
                y_im_e[p] = 0.0
                y_im_o[p] = 0.0
            for r in hf_dom:
                cir = let(c_inv[j, r])
                sir = let(s_inv[j, r])
                for p in oth_dom:
                    y_re_e[p] += cir * re_e[r, p]
                    y_im_o[p] += sir * re_o[r, p]
                    y_im_e[p] += cir * im_e[r, p]
                    y_re_o[p] -= sir * im_o[r, p]
            for p in oth_dom:
                out_re[b, j, p] = y_re_e[p] + y_re_o[p]
                out_re[b, p_full - 1 - j, p] = y_re_e[p] - y_re_o[p]
                out_im[b, j, p] = y_im_e[p] + y_im_o[p]
                out_im[b, p_full - 1 - j, p] = y_im_e[p] - y_im_o[p]


@kernel
def pareto_dmk_pw2p_z_kernel(
    c_z_inv: Arr[Fin[_n_ph_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    s_z_inv: Arr[Fin[_n_ph_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    in_re: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    in_im: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    pp: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[2 * _n_ph_p], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = True,  # pyright: ignore
):
    """DMK inverse PW->proxy Z-axis real-part parity transform over slab ``hz``."""
    p_full = 2 * _n_ph_p
    ph_dom = Fin[_n_ph_p]
    hz_dom = Fin[_n_hz_p]
    for b in pp.dom:
        for xy in pp.dom[0]:
            for j in ph_dom:
                ve = let(
                    reduce_sum(
                        c_z_inv[j, kzr] * in_re[b, xy, kzr] for kzr in hz_dom
                    )
                )
                vo = let(
                    -reduce_sum(
                        s_z_inv[j, kzi] * in_im[b, xy, kzi] for kzi in hz_dom
                    )
                )
                if accumulate:
                    pp[b, xy, j] += ve + vo
                    pp[b, xy, p_full - 1 - j] += ve - vo
                else:
                    pp[b, xy, j] = ve + vo
                    pp[b, xy, p_full - 1 - j] = ve - vo


@kernel
def pareto_dmk_pw_shift_x_kernel(
    pw_in_re: Arr[Fin[_n_s0_p], Fin[_n_pw_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    pw_in_im: Arr[Fin[_n_s0_p], Fin[_n_pw_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    xp_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    xp_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    xs_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    xs_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    xn_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    xn_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    sh_re: Arr[Fin[_n_pw_p], _T_p],  # pyright: ignore
    sh_im: Arr[Fin[_n_pw_p], _T_p],  # pyright: ignore
    pw_out_re: Arr[Fin[_n_s1_p], Fin[_n_pw_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    pw_out_im: Arr[Fin[_n_s1_p], Fin[_n_pw_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
):
    """DMK Stage-2a 1D plane-wave X-shift from ``S0`` to ``S1``."""
    for b in xp_idx.dom:
        ss = let(xs_sc[b])
        sp = let(xp_sc[b])
        sn = let(xn_sc[b])
        bs = let(xs_idx[b])
        bp = let(xp_idx[b])
        bn = let(xn_idx[b])
        for kx in sh_re.dom:
            cr = let(sh_re[kx])
            ci = let(sh_im[kx])
            for p in pw_out_re.dom[0, 0]:
                ar = let(ss * pw_in_re[bs, kx, p])
                ai = let(ss * pw_in_im[bs, kx, p])
                pr = let(pw_in_re[bp, kx, p])
                pi = let(pw_in_im[bp, kx, p])
                nr = let(pw_in_re[bn, kx, p])
                ni = let(pw_in_im[bn, kx, p])
                pw_out_re[b, kx, p] = (
                    ar + sp * (cr * pr - ci * pi) + sn * (cr * nr + ci * ni)
                )
                pw_out_im[b, kx, p] = (
                    ai + sp * (cr * pi + ci * pr) + sn * (cr * ni - ci * nr)
                )


@kernel
def pareto_dmk_pw_shift_y_kernel(
    pw_in_re: Arr[Fin[_n_s1_p], Fin[_n_pw_p], Fin[_n_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    pw_in_im: Arr[Fin[_n_s1_p], Fin[_n_pw_p], Fin[_n_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    yp_idx: Arr[Fin[_n_s2_p], Fin[_n_s1_p]],  # pyright: ignore
    yp_sc: Arr[Fin[_n_s2_p], _T_p],  # pyright: ignore
    ys_idx: Arr[Fin[_n_s2_p], Fin[_n_s1_p]],  # pyright: ignore
    ys_sc: Arr[Fin[_n_s2_p], _T_p],  # pyright: ignore
    yn_idx: Arr[Fin[_n_s2_p], Fin[_n_s1_p]],  # pyright: ignore
    yn_sc: Arr[Fin[_n_s2_p], _T_p],  # pyright: ignore
    sh_re: Arr[Fin[_n_pw_p], _T_p],  # pyright: ignore
    sh_im: Arr[Fin[_n_pw_p], _T_p],  # pyright: ignore
    pw_out_re: Arr[Fin[_n_s2_p], Fin[_n_pw_p], Fin[_n_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    pw_out_im: Arr[Fin[_n_s2_p], Fin[_n_pw_p], Fin[_n_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
):
    """DMK Stage-2b 1D plane-wave Y-shift from ``S1`` to ``S2``."""
    for b in yp_idx.dom:
        ss = let(ys_sc[b])
        sp = let(yp_sc[b])
        sn = let(yn_sc[b])
        bs = let(ys_idx[b])
        bp = let(yp_idx[b])
        bn = let(yn_idx[b])
        for kx in pw_out_re.dom[0]:
            for ky in sh_re.dom:
                cr = let(sh_re[ky])
                ci = let(sh_im[ky])
                for kz in pw_out_re.dom[0, 0, 0]:
                    ar = let(ss * pw_in_re[bs, kx, ky, kz])
                    ai = let(ss * pw_in_im[bs, kx, ky, kz])
                    pr = let(pw_in_re[bp, kx, ky, kz])
                    pi = let(pw_in_im[bp, kx, ky, kz])
                    nr = let(pw_in_re[bn, kx, ky, kz])
                    ni = let(pw_in_im[bn, kx, ky, kz])
                    pw_out_re[b, kx, ky, kz] = (
                        ar + sp * (cr * pr - ci * pi) + sn * (cr * nr + ci * ni)
                    )
                    pw_out_im[b, kx, ky, kz] = (
                        ai + sp * (cr * pi + ci * pr) + sn * (cr * ni - ci * nr)
                    )


@kernel
def pareto_dmk_pw_shift_z_mul_kernel(
    pw_in_re: Arr[Fin[_n_s2_p], Fin[_n_xy_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    pw_in_im: Arr[Fin[_n_s2_p], Fin[_n_xy_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    zp_idx: Arr[Fin[_n_s0_p], Fin[_n_s2_p]],  # pyright: ignore
    zp_sc: Arr[Fin[_n_s0_p], _T_p],  # pyright: ignore
    zs_idx: Arr[Fin[_n_s0_p], Fin[_n_s2_p]],  # pyright: ignore
    zs_sc: Arr[Fin[_n_s0_p], _T_p],  # pyright: ignore
    zn_idx: Arr[Fin[_n_s0_p], Fin[_n_s2_p]],  # pyright: ignore
    zn_sc: Arr[Fin[_n_s0_p], _T_p],  # pyright: ignore
    sh_z_re: Arr[Fin[_n_hz_p], _T_p],  # pyright: ignore
    sh_z_im: Arr[Fin[_n_hz_p], _T_p],  # pyright: ignore
    kft_slab: Arr[Fin[_n_xy_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    pw_out_re: Arr[Fin[_n_s0_p], Fin[_n_xy_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    pw_out_im: Arr[Fin[_n_s0_p], Fin[_n_xy_pw_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
):
    """DMK Stage-2c 1D plane-wave Z-shift + real ``kernel_ft`` diagonal multiply."""
    for b in zp_idx.dom:
        ss = let(zs_sc[b])
        sp = let(zp_sc[b])
        sn = let(zn_sc[b])
        bs = let(zs_idx[b])
        bp = let(zp_idx[b])
        bn = let(zn_idx[b])
        for xy in kft_slab.dom:
            for kz in sh_z_re.dom:
                cr = let(sh_z_re[kz])
                ci = let(sh_z_im[kz])
                fk = let(kft_slab[xy, kz])
                ar = let(ss * pw_in_re[bs, xy, kz])
                ai = let(ss * pw_in_im[bs, xy, kz])
                pr = let(pw_in_re[bp, xy, kz])
                pi = let(pw_in_im[bp, xy, kz])
                nr = let(pw_in_re[bn, xy, kz])
                ni = let(pw_in_im[bn, xy, kz])
                pw_out_re[b, xy, kz] = fk * (
                    ar + sp * (cr * pr - ci * pi) + sn * (cr * nr + ci * ni)
                )
                pw_out_im[b, xy, kz] = fk * (
                    ai + sp * (cr * pi + ci * pr) + sn * (cr * ni - ci * nr)
                )


# ---------------------------------------------------------------------------
# 5. 6-Cone Exponential M2L & Cyclic O(p^3) RSR M2M / L2L Kernels
# ---------------------------------------------------------------------------


@kernel
def pareto_exp_wigner_rot_kernel(
    inp: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    w_val: Arr[Fin[_n_ch_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    w_col: Arr[Fin[_n_ch_p], Fin[_n_sh_p], Fin[_n_sh_p]],  # pyright: ignore
    out: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Apply sparse-banded Wigner axis rotation to multipole/local vectors."""
    for b in inp.dom:
        if not accumulate:
            for r in out.dom[0]:
                out[b, r] = 0.0
        for k in w_val.dom:
            for r in w_val.dom[0]:
                out[b, r] += w_val[k, r] * inp[b, w_col[k, r]]


@kernel
def pareto_exp_m2e_rad_kernel(
    mpole: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    rad_ev_val: Arr[Fin[_n_lam_p], Fin[_k_ev_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
    rad_ev_col: Arr[Fin[_k_ev_p], Fin[_n_ch_p], Fin[_n_sh_p]],  # pyright: ignore
    rad_od_val: Arr[Fin[_n_lam_p], Fin[_k_od_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
    rad_od_col: Arr[Fin[_k_od_p], Fin[_n_ch_p], Fin[_n_sh_p]],  # pyright: ignore
    c_pos: Arr[Fin[_n_bx_p], Fin[_n_lam_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
    c_neg: Arr[Fin[_n_bx_p], Fin[_n_lam_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
):
    """Even/odd radial M2E projection into ``(+axis, -axis)`` ring buffers."""
    for b in mpole.dom:
        ev_mp = scratch((Fin[_k_ev_p], Fin[_n_ch_p]), dtype=_T_p)
        od_mp = scratch((Fin[_k_od_p], Fin[_n_ch_p]), dtype=_T_p)
        ev_r = scratch((Fin[_n_ch_p],), dtype=_T_p)
        od_r = scratch((Fin[_n_ch_p],), dtype=_T_p)
        for r in rad_ev_col.dom:
            for c in rad_ev_col.dom[0]:
                ev_mp[r, c] = mpole[b, rad_ev_col[r, c]]
        for r in rad_od_col.dom:
            for c in rad_od_col.dom[0]:
                od_mp[r, c] = mpole[b, rad_od_col[r, c]]
        for j in rad_ev_val.dom:
            for c in c_pos.dom[0, 0]:
                ev_r[c] = 0.0
                od_r[c] = 0.0
            for r in rad_ev_col.dom:
                for c in rad_ev_col.dom[0]:
                    ev_r[c] += rad_ev_val[j, r, c] * ev_mp[r, c]
            for r in rad_od_col.dom:
                for c in rad_od_col.dom[0]:
                    od_r[c] += rad_od_val[j, r, c] * od_mp[r, c]
            for c in c_pos.dom[0, 0]:
                c_pos[b, j, c] = ev_r[c] + od_r[c]
                c_neg[b, j, c] = ev_r[c] - od_r[c]


@kernel
def pareto_exp_m2e_az_kernel(
    c_ring: Arr[Fin[_n_bx_p], Fin[_n_lam_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_p], _ring_modes_p, Fin[_n_exp_p]],  # pyright: ignore
    ch_re_idx: Arr[Fin[_n_chre_p], Fin[_n_ch_p]],  # pyright: ignore
    ch_im_idx: Arr[Fin[_n_chim_p], Fin[_n_ch_p]],  # pyright: ignore
    az_re: Arr[Fin[_n_chre_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    az_im: Arr[Fin[_n_chim_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    w_re: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    w_im: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
):
    """Azimuthal M2E projection across variable-width quadrature rings."""
    for b in c_ring.dom:
        for mu in w_re.dom[0]:
            w_re[b, mu] = 0.0
            w_im[b, mu] = 0.0
        for j in ring_modes.dom:
            for e in ch_re_idx.dom:
                cv = let(c_ring[b, j, ch_re_idx[e]])
                for k in ring_modes.dom[j]:
                    mu = let(ring_modes[j, k])
                    w_re[b, mu] += cv * az_re[e, mu]
            for o in ch_im_idx.dom:
                cv = let(c_ring[b, j, ch_im_idx[o]])
                for k in ring_modes.dom[j]:
                    mu = let(ring_modes[j, k])
                    w_im[b, mu] += cv * az_im[o, mu]


@kernel
def pareto_exp_e2e_csr_kernel(
    w_re: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    w_im: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    phi_re: Arr[Fin[_n_phi_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    phi_im: Arr[Fin[_n_phi_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    sbox: Arr[Fin[_n_tgt_p], _e2e_pairs_p, Fin[_n_bx_p]],  # pyright: ignore
    cid: Arr[Fin[_n_tgt_p], _e2e_pairs_p, Fin[_n_phi_p]],  # pyright: ignore
    v_re: Arr[Fin[_n_tgt_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    v_im: Arr[Fin[_n_tgt_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
):
    """Diagonal complex E2E shift accumulation over CSR target-source lists."""
    for t in v_re.dom:
        for mu in v_re.dom[0]:
            v_re[t, mu] = 0.0
            v_im[t, mu] = 0.0
        for j in sbox.dom[t]:
            sb = let(sbox[t, j])
            ci_id = let(cid[t, j])
            for mu in v_re.dom[0]:
                a = let(w_re[sb, mu])
                b_v = let(w_im[sb, mu])
                cr = let(phi_re[ci_id, mu])
                ci = let(phi_im[ci_id, mu])
                v_re[t, mu] += cr * a - ci * b_v
                v_im[t, mu] += cr * b_v + ci * a


@kernel
def pareto_exp_e2e_merge_kernel(
    w_re: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    w_im: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    slab_children: Arr[Fin[_n_sl_p], Fin[_n_mk_p], Fin[_n_bx_p]],  # pyright: ignore
    slab_valid: Arr[Fin[_n_sl_p], Fin[_n_mk_p], _T_p],  # pyright: ignore
    sh_re: Arr[Fin[_n_mk_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    sh_im: Arr[Fin[_n_mk_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    u_re: Arr[Fin[_n_sl_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    u_im: Arr[Fin[_n_sl_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
):
    """Merge ``k`` child exponential expansions into one parent slab."""
    for sl in u_re.dom:
        for mu in u_re.dom[0]:
            u_re[sl, mu] = 0.0
            u_im[sl, mu] = 0.0
        for c in slab_children.dom[0]:
            val = let(slab_valid[sl, c])
            if val != 0.0:
                sc = let(slab_children[sl, c])
                for mu in u_re.dom[0]:
                    a = let(val * w_re[sc, mu])
                    b_v = let(val * w_im[sc, mu])
                    cr = let(sh_re[c, mu])
                    ci = let(sh_im[c, mu])
                    u_re[sl, mu] += cr * a - ci * b_v
                    u_im[sl, mu] += cr * b_v + ci * a


@kernel
def pareto_exp_e2e_split_z_kernel(
    q_re: Arr[Fin[_n_sl_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    q_im: Arr[Fin[_n_sl_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    tgt_slab0: Arr[Fin[_n_tgt_p], Fin[_n_sl_p]],  # pyright: ignore
    tgt_slab1: Arr[Fin[_n_tgt_p], Fin[_n_sl_p]],  # pyright: ignore
    tgt_has1: Arr[Fin[_n_tgt_p], _T_p],  # pyright: ignore
    tgt_use_decay0: Arr[Fin[_n_tgt_p], np.int32],  # pyright: ignore
    tgt_xy_id: Arr[Fin[_n_tgt_p], Fin[_n_xy_p]],  # pyright: ignore
    decay_one: Arr[Fin[_n_exp_p], _T_p],  # pyright: ignore
    xy_re: Arr[Fin[_n_xy_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    xy_im: Arr[Fin[_n_xy_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    v_re: Arr[Fin[_n_tgt_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    v_im: Arr[Fin[_n_tgt_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
):
    """Split merged Z-slab exponential potentials back to target boxes."""
    for t in v_re.dom:
        s0 = let(tgt_slab0[t])
        s1 = let(tgt_slab1[t])
        h1 = let(tgt_has1[t])
        use_d0 = let(tgt_use_decay0[t] != 0)
        xy = let(tgt_xy_id[t])
        for mu in v_re.dom[0]:
            d0 = let(where(use_d0, decay_one[mu], 1.0))
            ar = let(d0 * q_re[s0, mu] + h1 * q_re[s1, mu])
            ai = let(d0 * q_im[s0, mu] + h1 * q_im[s1, mu])
            pr = let(xy_re[xy, mu])
            pi = let(xy_im[xy, mu])
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def pareto_exp_e2e_split_y_kernel(
    q_re: Arr[Fin[_n_sl_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    q_im: Arr[Fin[_n_sl_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    tgt_slab: Arr[Fin[_n_tgt_p], Fin[_n_sl_p]],  # pyright: ignore
    tgt_x_id: Arr[Fin[_n_tgt_p], Fin[_n_xy_p]],  # pyright: ignore
    x_re: Arr[Fin[_n_xy_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    x_im: Arr[Fin[_n_xy_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    v_re: Arr[Fin[_n_tgt_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    v_im: Arr[Fin[_n_tgt_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
):
    """Split merged Y-slab exponential potentials back to target boxes."""
    for t in v_re.dom:
        sl = let(tgt_slab[t])
        xi_i = let(tgt_x_id[t])
        for mu in v_re.dom[0]:
            ar = let(q_re[sl, mu])
            ai = let(q_im[sl, mu])
            pr = let(x_re[xi_i, mu])
            pi = let(x_im[xi_i, mu])
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def pareto_exp_e2l_az_kernel(
    v_re: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    v_im: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_p], _ring_modes_p, Fin[_n_exp_p]],  # pyright: ignore
    az_e2l: Arr[Fin[_n_exp_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
    ch_is_imag: Arr[Fin[_n_ch_p], np.int32],  # pyright: ignore
    d_ring: Arr[Fin[_n_bx_p], Fin[_n_lam_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
):
    """Azimuthal E2L contraction across variable-width quadrature rings."""
    for b in v_re.dom:
        dr_re = scratch((Fin[_n_ch_p],), dtype=_T_p)
        dr_im = scratch((Fin[_n_ch_p],), dtype=_T_p)
        for j in ring_modes.dom:
            for c in az_e2l.dom[0]:
                dr_re[c] = 0.0
                dr_im[c] = 0.0
            for k in ring_modes.dom[j]:
                mu = let(ring_modes[j, k])
                vrm = let(v_re[b, mu])
                vim = let(v_im[b, mu])
                for c in az_e2l.dom[0]:
                    arow = let(az_e2l[mu, c])
                    dr_re[c] += vrm * arow
                    dr_im[c] += vim * arow
            for c in az_e2l.dom[0]:
                d_ring[b, j, c] = where(ch_is_imag[c] != 0, dr_im[c], dr_re[c])


@kernel
def pareto_exp_e2l_rad_kernel(
    d_pos: Arr[Fin[_n_bx_p], Fin[_n_lam_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
    d_neg: Arr[Fin[_n_bx_p], Fin[_n_lam_p], Fin[_n_ch_p], _T_p],  # pyright: ignore
    rad_adj: Arr[Fin[_n_lam_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    sh_to_ch: Arr[Fin[_n_sh_p], Fin[_n_ch_p]],  # pyright: ignore
    sh_z_par: Arr[Fin[_n_sh_p], _T_p],  # pyright: ignore
    inv_box_ext: _T_p,  # pyright: ignore
    loc_out: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    *,
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Radial E2L projection combining ``(+axis, -axis)`` ring buffers."""
    for b in loc_out.dom:
        acc = scratch((Fin[_n_sh_p],), dtype=_T_p)
        for sh in loc_out.dom[0]:
            acc[sh] = 0.0
        for j in rad_adj.dom:
            for sh in rad_adj.dom[0]:
                c = let(sh_to_ch[sh])
                acc[sh] += rad_adj[j, sh] * (
                    d_pos[b, j, c] + sh_z_par[sh] * d_neg[b, j, c]
                )
        for sh in loc_out.dom[0]:
            if accumulate:
                loc_out[b, sh] += inv_box_ext * acc[sh]
            else:
                loc_out[b, sh] = inv_box_ext * acc[sh]


@kernel
def pareto_exp_rsr_collapse_step_kernel(
    vp: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    vn: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    sz_sign: Arr[Fin[_n_sh_p], _T_p],  # pyright: ignore
    sz_par: Arr[Fin[_n_sh_p], np.int32],  # pyright: ignore
    tz_cols: Arr[Fin[_n_sh_p], _tz_rows_p, Fin[_n_sh_p]],  # pyright: ignore
    tz_vals: Arr[Fin[_n_sh_p], _tz_rows_p, _T_p],  # pyright: ignore
    c_cols: Arr[Fin[_n_sh_p], _c_rows_p, Fin[_n_sh_p]],  # pyright: ignore
    c_vals: Arr[Fin[_n_sh_p], _c_rows_p, _T_p],  # pyright: ignore
    out: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
):
    """Single batched ``2 -> 1`` cyclic RSR M2M collapse step (3D Laplace)."""
    sh_dom = Fin[_n_sh_p]
    for b in out.dom:
        w_ev = scratch((sh_dom,), dtype=_T_p)
        w_od = scratch((sh_dom,), dtype=_T_p)
        tmp = scratch((sh_dom,), dtype=_T_p)
        for mu in sh_dom:
            ns = let(vn[b, mu] * sz_sign[mu])
            w_ev[mu] = vp[b, mu] + ns
            w_od[mu] = vp[b, mu] - ns
        for r in tz_cols.dom:
            par = let(sz_par[r])
            acc = scratch((1,), dtype=_T_p)
            acc[0] = 0.0
            for j in tz_cols.dom[r]:
                col = let(tz_cols[r, j])
                acc[0] += tz_vals[r, j] * where(par == 0, w_ev[col], w_od[col])
            tmp[r] = acc[0]
        for r in c_cols.dom:
            acc2 = scratch((1,), dtype=_T_p)
            acc2[0] = 0.0
            for j in c_cols.dom[r]:
                acc2[0] += c_vals[r, j] * tmp[c_cols[r, j]]
            out[b, r] = acc2[0]


@kernel
def pareto_exp_rsr_expand_step_kernel(
    u_in: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    sz_sign: Arr[Fin[_n_sh_p], _T_p],  # pyright: ignore
    ct_cols: Arr[Fin[_n_sh_p], _ct_rows_p, Fin[_n_sh_p]],  # pyright: ignore
    ct_vals: Arr[Fin[_n_sh_p], _ct_rows_p, _T_p],  # pyright: ignore
    ev_cols: Arr[Fin[_n_sh_p], _ev_rows_p, Fin[_n_sh_p]],  # pyright: ignore
    ev_vals: Arr[Fin[_n_sh_p], _ev_rows_p, _T_p],  # pyright: ignore
    od_cols: Arr[Fin[_n_sh_p], _od_rows_p, Fin[_n_sh_p]],  # pyright: ignore
    od_vals: Arr[Fin[_n_sh_p], _od_rows_p, _T_p],  # pyright: ignore
    out_p: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    out_n: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
):
    """Single batched ``1 -> 2`` cyclic RSR L2L expansion step (3D Laplace)."""
    sh_dom = Fin[_n_sh_p]
    for b in u_in.dom:
        tmp = scratch((sh_dom,), dtype=_T_p)
        for r in ct_cols.dom:
            acc = scratch((1,), dtype=_T_p)
            acc[0] = 0.0
            for j in ct_cols.dom[r]:
                acc[0] += ct_vals[r, j] * u_in[b, ct_cols[r, j]]
            tmp[r] = acc[0]
        for r in ev_cols.dom:
            qe = scratch((1,), dtype=_T_p)
            qo = scratch((1,), dtype=_T_p)
            qe[0] = 0.0
            qo[0] = 0.0
            for j in ev_cols.dom[r]:
                qe[0] += ev_vals[r, j] * tmp[ev_cols[r, j]]
            for j in od_cols.dom[r]:
                qo[0] += od_vals[r, j] * tmp[od_cols[r, j]]
            out_p[b, r] = qe[0] + qo[0]
            out_n[b, r] = (qe[0] - qo[0]) * sz_sign[r]


# ---------------------------------------------------------------------------
# 6. Registry, Multi-Target Schedule Builders, and Native-C / AOT Dispatch
# ---------------------------------------------------------------------------

_PARETO_KERNELS: dict[str, Any] = {
    "batched_matmul": pareto_batched_matmul_kernel,
    "build_1d_gauss_mats": pareto_build_1d_gauss_mats_kernel,
    "sog_parity_rot_even": pareto_sog_parity_rot_even_kernel,
    "sog_parity_rot_odd": pareto_sog_parity_rot_odd_kernel,
    "sog_self_batch_x_even": pareto_sog_self_batch_x_even_kernel,
    "sog_self_batch_x_odd": pareto_sog_self_batch_x_odd_kernel,
    "sog_self_batch_yz_even": pareto_sog_self_batch_yz_even_kernel,
    "sog_self_batch_yz_odd": pareto_sog_self_batch_yz_odd_kernel,
    "sog_batch_dense_x_even": pareto_sog_batch_dense_x_even_kernel,
    "sog_batch_dense_x_odd": pareto_sog_batch_dense_x_odd_kernel,
    "sog_batch_dense_yz_even": pareto_sog_batch_dense_yz_even_kernel,
    "sog_batch_dense_yz_odd": pareto_sog_batch_dense_yz_odd_kernel,
    "sog_batch_lowrank_x_even": pareto_sog_batch_lowrank_x_even_kernel,
    "sog_batch_lowrank_x_odd": pareto_sog_batch_lowrank_x_odd_kernel,
    "sog_batch_lowrank_yz_even": pareto_sog_batch_lowrank_yz_even_kernel,
    "sog_batch_lowrank_yz_odd": pareto_sog_batch_lowrank_yz_odd_kernel,
    "sog_stage_dense_even": pareto_sog_stage_dense_even_kernel,
    "sog_stage_dense_odd": pareto_sog_stage_dense_odd_kernel,
    "sog_stage_lowrank_even": pareto_sog_stage_lowrank_even_kernel,
    "sog_stage_lowrank_odd": pareto_sog_stage_lowrank_odd_kernel,
    "sog_accum_modes": pareto_sog_accum_modes_kernel,
    "sog_cross_level": pareto_sog_cross_level_kernel,
    "sh_m2p": pareto_sh_m2p_kernel,
    "sh_p2l": pareto_sh_p2l_kernel,
    "smooth_p2p": pareto_smooth_p2p_kernel,
    "dmk_axis0_contract_rot": pareto_dmk_axis0_contract_rot_kernel,
    "dmk_axis0_octant_select_rot": pareto_dmk_axis0_octant_select_rot_kernel,
    "dmk_p2pw_z": pareto_dmk_p2pw_z_kernel,
    "dmk_p2pw_axis": pareto_dmk_p2pw_axis_kernel,
    "dmk_pw2p_axis": pareto_dmk_pw2p_axis_kernel,
    "dmk_pw2p_z": pareto_dmk_pw2p_z_kernel,
    "dmk_pw_shift_x": pareto_dmk_pw_shift_x_kernel,
    "dmk_pw_shift_y": pareto_dmk_pw_shift_y_kernel,
    "dmk_pw_shift_z_mul": pareto_dmk_pw_shift_z_mul_kernel,
    "exp_wigner_rot": pareto_exp_wigner_rot_kernel,
    "exp_m2e_rad": pareto_exp_m2e_rad_kernel,
    "exp_m2e_az": pareto_exp_m2e_az_kernel,
    "exp_e2e_csr": pareto_exp_e2e_csr_kernel,
    "exp_e2e_merge": pareto_exp_e2e_merge_kernel,
    "exp_e2e_split_z": pareto_exp_e2e_split_z_kernel,
    "exp_e2e_split_y": pareto_exp_e2e_split_y_kernel,
    "exp_e2l_az": pareto_exp_e2l_az_kernel,
    "exp_e2l_rad": pareto_exp_e2l_rad_kernel,
    "exp_rsr_collapse_step": pareto_exp_rsr_collapse_step_kernel,
    "exp_rsr_expand_step": pareto_exp_rsr_expand_step_kernel,
}

_PAR_LOOP_BY_KIND: dict[str, str] = {
    "batched_matmul": "i",
    "build_1d_gauss_mats": "is_i",
    "sog_parity_rot_even": "b",
    "sog_parity_rot_odd": "b",
    "sog_self_batch_x_even": "m",
    "sog_self_batch_x_odd": "m",
    "sog_self_batch_yz_even": "m",
    "sog_self_batch_yz_odd": "m",
    "sog_batch_dense_x_even": "m",
    "sog_batch_dense_x_odd": "m",
    "sog_batch_dense_yz_even": "m",
    "sog_batch_dense_yz_odd": "m",
    "sog_batch_lowrank_x_even": "m",
    "sog_batch_lowrank_x_odd": "m",
    "sog_batch_lowrank_yz_even": "m",
    "sog_batch_lowrank_yz_odd": "m",
    "sog_stage_dense_even": "b",
    "sog_stage_dense_odd": "b",
    "sog_stage_lowrank_even": "b",
    "sog_stage_lowrank_odd": "b",
    "sog_accum_modes": "b",
    "sog_cross_level": "g",
    "sh_m2p": "g",
    "sh_p2l": "g",
    "smooth_p2p": "g",
    "dmk_axis0_contract_rot": "b",
    "dmk_axis0_octant_select_rot": "b",
    "dmk_p2pw_z": "b",
    "dmk_p2pw_axis": "b",
    "dmk_pw2p_axis": "b",
    "dmk_pw2p_z": "b",
    "dmk_pw_shift_x": "b",
    "dmk_pw_shift_y": "b",
    "dmk_pw_shift_z_mul": "b",
    "exp_wigner_rot": "b",
    "exp_m2e_rad": "b",
    "exp_m2e_az": "b",
    "exp_e2e_csr": "t",
    "exp_e2e_merge": "sl",
    "exp_e2e_split_z": "t",
    "exp_e2e_split_y": "t",
    "exp_e2l_az": "b",
    "exp_e2l_rad": "b",
    "exp_rsr_collapse_step": "b",
    "exp_rsr_expand_step": "b",
}


def _specialize_pareto_kernel(
    kind: str,
    dtype_str: str,
    *,
    accumulate: bool = False,
    is_yukawa: bool = False,
) -> Any:
    """Specialize one Pareto ``@kernel`` for dtype and static flags."""
    if kind not in _PARETO_KERNELS:
        raise ValueError(f"Unknown Pareto kernel kind: {kind!r}")
    base = _PARETO_KERNELS[kind]
    dt = np.dtype(dtype_str)
    if kind in (
        "batched_matmul",
        "sog_parity_rot_even",
        "sog_parity_rot_odd",
        "sog_stage_dense_even",
        "sog_stage_dense_odd",
        "sog_stage_lowrank_even",
        "sog_stage_lowrank_odd",
        "dmk_axis0_contract_rot",
        "dmk_pw2p_z",
        "exp_wigner_rot",
        "exp_e2l_rad",
    ):
        return base.specialize(T_p=dt, accumulate=bool(accumulate))
    if kind in ("sh_m2p", "sh_p2l", "smooth_p2p"):
        return base.specialize(T_p=dt, is_yukawa=bool(is_yukawa))
    return base.specialize(T_p=dt)


def _apply_pareto_assumptions(
    sched: Schedule,
    kern: Any,
    kind: str,
    *,
    target: str = "c",
) -> Schedule:
    """Attach exact affine assumptions needed for ISL discharge and OpenCL."""
    if kind == "build_1d_gauss_mats":
        if target == "opencl":
            return sched.assume(kern.q_p <= 32)
        return sched
    if kind in (
        "sog_parity_rot_even",
        "sog_parity_rot_odd",
        "sog_self_batch_x_even",
        "sog_self_batch_x_odd",
        "sog_self_batch_yz_even",
        "sog_self_batch_yz_odd",
        "sog_batch_dense_x_even",
        "sog_batch_dense_x_odd",
        "sog_batch_dense_yz_even",
        "sog_batch_dense_yz_odd",
        "sog_stage_dense_even",
        "sog_stage_dense_odd",
    ):
        if target == "opencl":
            return sched.assume((kern.qo_p <= 16) & (kern.q2_p <= 1024))
        return sched
    if kind in (
        "sog_batch_lowrank_x_even",
        "sog_batch_lowrank_x_odd",
        "sog_batch_lowrank_yz_even",
        "sog_batch_lowrank_yz_odd",
        "sog_stage_lowrank_even",
        "sog_stage_lowrank_odd",
    ):
        if target == "opencl":
            return sched.assume(
                (kern.qo_p <= 16) & (kern.q2_p <= 1024) & (kern.rank_p <= 16)
            )
        return sched
    if kind == "sog_cross_level":
        if target == "opencl":
            return sched.assume(kern.q_p <= 24)
        return sched
    if kind in ("sh_m2p", "sh_p2l"):
        cond = (kern.ord1_p == kern.ord_p + 1) & (kern.ord_p >= 1)
        if target == "opencl":
            cond = cond & (kern.ord_p <= 34) & (kern.n_sh_p <= 1225)
        return sched.assume(cond)
    if kind in ("dmk_axis0_contract_rot", "dmk_axis0_octant_select_rot"):
        if target == "opencl":
            return sched.assume((kern.n_out_p <= 32) & (kern.n_oth_p <= 1024))
        return sched
    if kind == "dmk_p2pw_z":
        if target == "opencl":
            return sched.assume(kern.n_ph_p <= 16)
        return sched
    if kind in ("dmk_p2pw_axis", "dmk_pw2p_axis"):
        if target == "opencl":
            return sched.assume(
                (kern.n_ph_p <= 16)
                & (kern.n_hf_p <= 32)
                & (kern.n_oth_p <= 1024)
            )
        return sched
    if kind == "dmk_pw2p_z":
        return sched
    if kind == "exp_m2e_rad":
        if target == "opencl":
            return sched.assume(
                (kern.k_ev_p <= 32) & (kern.k_od_p <= 32) & (kern.n_ch_p <= 64)
            )
        return sched
    if kind == "exp_e2l_az":
        if target == "opencl":
            return sched.assume(kern.n_ch_p <= 64)
        return sched
    if kind in ("exp_e2l_rad", "exp_rsr_collapse_step", "exp_rsr_expand_step"):
        if target == "opencl":
            return sched.assume(kern.n_sh_p <= 1225)
        return sched
    return sched


@lru_cache(maxsize=256)
def pareto_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    accumulate: bool = False,
    is_yukawa: bool = False,
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` (c/opencl/wasm)."""
    kern = _specialize_pareto_kernel(
        kind, dtype_str, accumulate=accumulate, is_yukawa=is_yukawa
    )
    sched = Schedule(kern, target=target)
    sched = _apply_pareto_assumptions(sched, kern, kind, target=target)
    par_name = _PAR_LOOP_BY_KIND[kind]
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop(par_name))
        return sched.with_host_isa()
    if target == "opencl":
        return sched.on_groups(sched.loop(par_name), axis=0)
    return sched


_PARETO_AOT_RUNTIME_MAP: dict[tuple[str, bool], str] = {
    ("build_1d_gauss_mats", False): "pareto_build_1d_gauss_mats_f64",
    ("batched_matmul", False): "pareto_batched_matmul_w_f64",
    ("batched_matmul", True): "pareto_batched_matmul_a_f64",
    ("sog_parity_rot_even", False): "pareto_sog_parity_rot_even_w_f64",
    ("sog_parity_rot_even", True): "pareto_sog_parity_rot_even_a_f64",
    ("sog_parity_rot_odd", False): "pareto_sog_parity_rot_odd_w_f64",
    ("sog_parity_rot_odd", True): "pareto_sog_parity_rot_odd_a_f64",
    ("sog_self_batch_x_even", False): "pareto_sog_self_batch_x_even_f64",
    ("sog_self_batch_yz_even", False): "pareto_sog_self_batch_yz_even_f64",
    ("sog_self_batch_x_odd", False): "pareto_sog_self_batch_x_odd_f64",
    ("sog_self_batch_yz_odd", False): "pareto_sog_self_batch_yz_odd_f64",
    ("sog_accum_modes", False): "pareto_sog_accum_modes_f64",
    ("dmk_axis0_contract_rot", False): "pareto_dmk_axis0_contract_w_f64",
    ("dmk_axis0_contract_rot", True): "pareto_dmk_axis0_contract_a_f64",
    ("dmk_axis0_octant_select_rot", False): "pareto_dmk_octant_sel_f64",
    ("dmk_p2pw_z", False): "pareto_dmk_p2pw_z_f64",
    ("dmk_p2pw_axis", False): "pareto_dmk_p2pw_axis_f64",
    ("dmk_pw2p_axis", False): "pareto_dmk_pw2p_axis_f64",
    ("dmk_pw2p_z", False): "pareto_dmk_pw2p_z_w_f64",
    ("dmk_pw2p_z", True): "pareto_dmk_pw2p_z_a_f64",
    ("exp_wigner_rot", False): "pareto_exp_wigner_rot_w_f64",
    ("exp_wigner_rot", True): "pareto_exp_wigner_rot_a_f64",
}

_PARETO_AOT_LIB_CACHE: dict[str, Any] = {}


def _pareto_aot_cache_dir() -> Path:
    """Return a private ``0o700`` cache directory for Pareto AOT libraries."""
    env = os.environ.get("VOLUMENTIAL_PARETO_AOT_CACHE")
    if env:
        root = Path(env)
    else:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        root = Path(tempfile.gettempdir()) / f"volumential_pareto_aot_{uid}"
    root.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(root, 0o700)
    return root


def _pareto_aot_source_digest() -> str:
    """Return a deterministic digest for the Pareto AOT library cache."""
    import loopty

    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(getattr(loopty, "__version__", "0").encode("utf-8"))
    return h.hexdigest()[:16]


def _build_pareto_runtime_aot_specs() -> dict[str, Schedule]:
    """Return all 20 dense FP64 LIR-AOT schedules used by runtime Pareto paths."""
    specs: dict[str, Schedule] = {}
    for (kind, acc), aot_name in _PARETO_AOT_RUNTIME_MAP.items():
        specs[aot_name] = pareto_schedule(
            kind, "<f8", target="c", accumulate=acc, parallel=True
        )
    return specs


def _get_pareto_aot_lib() -> Any:
    """Load or build the cached SHA-256 verified Pareto FP64 ``AOTLibrary``."""
    digest = _pareto_aot_source_digest()
    cached = _PARETO_AOT_LIB_CACHE.get(digest)
    if cached is not None:
        return cached

    from loopty.backends.aot import AOTLibrary, build_library

    from volumential._native.builder import verify_bundle_manifest

    lib_name = f"volumential_pareto_f64_{digest}"
    out_dir = _pareto_aot_cache_dir() / lib_name
    manifest_path = out_dir / "manifest.json"
    so_candidates = [
        out_dir / f"lib{lib_name}.so",
        out_dir / f"lib{lib_name}.dylib",
    ]
    existing_so = next((p for p in so_candidates if p.is_file()), None)
    if existing_so is not None and manifest_path.is_file():
        try:
            verify_bundle_manifest(manifest_path)
            lib = AOTLibrary.load(
                existing_so, manifest_path=manifest_path, verify_sha256=True
            )
            _PARETO_AOT_LIB_CACHE[digest] = lib
            return lib
        except Exception:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    art = build_library(
        _build_pareto_runtime_aot_specs(),
        out_dir,
        name=lib_name,
        target="c",
        openmp=True,
        opt_level=3,
        march_native=True,
        verify_readback=True,
        build_shared=True,
        build_static=False,
    )
    verify_bundle_manifest(art.manifest_path)
    if art.shared_lib_path is None:
        raise RuntimeError(
            f"AOT build for {lib_name!r} did not produce a shared library"
        )
    lib = AOTLibrary.load(
        art.shared_lib_path,
        manifest_path=art.manifest_path,
        verify_sha256=True,
    )
    _PARETO_AOT_LIB_CACHE[digest] = lib
    return lib


@lru_cache(maxsize=256)
def native_c_pareto_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    accumulate: bool = False,
    is_yukawa: bool = False,
    parallel: bool = True,
) -> Any:
    """Compile or load one Native-C Pareto Loopty kernel (AOT-backed when dense)."""
    if dtype_str == "<f8" and not is_yukawa:
        aot_name = _PARETO_AOT_RUNTIME_MAP.get((kind, accumulate))
        if aot_name is not None:
            try:
                return getattr(_get_pareto_aot_lib(), aot_name)
            except Exception:
                pass

    kern = _specialize_pareto_kernel(
        kind, dtype_str, accumulate=accumulate, is_yukawa=is_yukawa
    )
    par_name = _PAR_LOOP_BY_KIND[kind]

    def _sched(s: Schedule) -> Schedule:
        s = _apply_pareto_assumptions(s, kern, kind, target="c")
        if parallel:
            s = s.parallel(s.loop(par_name))
        return s.with_host_isa()

    return compile_native_c_kernel(kern, _sched).auto_checking_once()


def build_pareto_aot_kernels(target: str = "c") -> dict[str, Schedule]:
    """Return dense LIR-AOT checked Loopty schedules for ``pareto_volume`` bundle."""
    eff_target = "c" if target in ("c", "native") else target
    specs: dict[str, Schedule] = {}
    for dt_tag, dt_str in (("f32", "<f4"), ("f64", "<f8")):
        specs[f"pareto_batched_matmul_w_{dt_tag}"] = pareto_schedule(
            "batched_matmul", dt_str, target=eff_target, accumulate=False
        )
        specs[f"pareto_batched_matmul_a_{dt_tag}"] = pareto_schedule(
            "batched_matmul", dt_str, target=eff_target, accumulate=True
        )
        specs[f"pareto_sog_parity_rot_even_w_{dt_tag}"] = pareto_schedule(
            "sog_parity_rot_even", dt_str, target=eff_target, accumulate=False
        )
        specs[f"pareto_sog_parity_rot_odd_w_{dt_tag}"] = pareto_schedule(
            "sog_parity_rot_odd", dt_str, target=eff_target, accumulate=False
        )
        specs[f"pareto_sog_self_batch_x_even_{dt_tag}"] = pareto_schedule(
            "sog_self_batch_x_even", dt_str, target=eff_target
        )
        specs[f"pareto_sog_self_batch_yz_even_{dt_tag}"] = pareto_schedule(
            "sog_self_batch_yz_even", dt_str, target=eff_target
        )
        specs[f"pareto_sog_accum_modes_{dt_tag}"] = pareto_schedule(
            "sog_accum_modes", dt_str, target=eff_target
        )
        specs[f"pareto_dmk_axis0_contract_w_{dt_tag}"] = pareto_schedule(
            "dmk_axis0_contract_rot", dt_str, target=eff_target, accumulate=False
        )
        specs[f"pareto_dmk_axis0_contract_a_{dt_tag}"] = pareto_schedule(
            "dmk_axis0_contract_rot", dt_str, target=eff_target, accumulate=True
        )
        specs[f"pareto_dmk_p2pw_z_{dt_tag}"] = pareto_schedule(
            "dmk_p2pw_z", dt_str, target=eff_target
        )
        specs[f"pareto_dmk_p2pw_axis_{dt_tag}"] = pareto_schedule(
            "dmk_p2pw_axis", dt_str, target=eff_target
        )
        specs[f"pareto_dmk_pw2p_axis_{dt_tag}"] = pareto_schedule(
            "dmk_pw2p_axis", dt_str, target=eff_target
        )
        specs[f"pareto_dmk_pw2p_z_a_{dt_tag}"] = pareto_schedule(
            "dmk_pw2p_z", dt_str, target=eff_target, accumulate=True
        )
    return specs


__all__ = [
    "build_pareto_aot_kernels",
    "native_c_pareto_kernel",
    "pareto_batched_matmul_kernel",
    "pareto_build_1d_gauss_mats_kernel",
    "pareto_dmk_axis0_contract_rot_kernel",
    "pareto_dmk_axis0_octant_select_rot_kernel",
    "pareto_dmk_p2pw_axis_kernel",
    "pareto_dmk_p2pw_z_kernel",
    "pareto_dmk_pw2p_axis_kernel",
    "pareto_dmk_pw2p_z_kernel",
    "pareto_dmk_pw_shift_x_kernel",
    "pareto_dmk_pw_shift_y_kernel",
    "pareto_dmk_pw_shift_z_mul_kernel",
    "pareto_exp_e2e_csr_kernel",
    "pareto_exp_e2e_merge_kernel",
    "pareto_exp_e2e_split_y_kernel",
    "pareto_exp_e2e_split_z_kernel",
    "pareto_exp_e2l_az_kernel",
    "pareto_exp_e2l_rad_kernel",
    "pareto_exp_m2e_az_kernel",
    "pareto_exp_m2e_rad_kernel",
    "pareto_exp_rsr_collapse_step_kernel",
    "pareto_exp_rsr_expand_step_kernel",
    "pareto_exp_wigner_rot_kernel",
    "pareto_schedule",
    "pareto_sh_m2p_kernel",
    "pareto_sh_p2l_kernel",
    "pareto_smooth_p2p_kernel",
    "pareto_sog_accum_modes_kernel",
    "pareto_sog_batch_dense_x_even_kernel",
    "pareto_sog_batch_dense_x_odd_kernel",
    "pareto_sog_batch_dense_yz_even_kernel",
    "pareto_sog_batch_dense_yz_odd_kernel",
    "pareto_sog_batch_lowrank_x_even_kernel",
    "pareto_sog_batch_lowrank_x_odd_kernel",
    "pareto_sog_batch_lowrank_yz_even_kernel",
    "pareto_sog_batch_lowrank_yz_odd_kernel",
    "pareto_sog_cross_level_kernel",
    "pareto_sog_parity_rot_even_kernel",
    "pareto_sog_parity_rot_odd_kernel",
    "pareto_sog_self_batch_x_even_kernel",
    "pareto_sog_self_batch_x_odd_kernel",
    "pareto_sog_self_batch_yz_even_kernel",
    "pareto_sog_self_batch_yz_odd_kernel",
    "pareto_sog_stage_dense_even_kernel",
    "pareto_sog_stage_dense_odd_kernel",
    "pareto_sog_stage_lowrank_even_kernel",
    "pareto_sog_stage_lowrank_odd_kernel",
]
