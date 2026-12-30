# SPDX-License-Identifier: MIT
"""Natural-boundary Loopty kernels for :mod:`volumential.fmm.fast_volume_pareto`.

Provides 18 mathematically natural, multi-target (Native-C, OpenCL, WebAssembly)
and precision-generic (``float32``/``float64``) Loopty ``@kernel`` operators
plus checked :class:`~loopty.Schedule`, :class:`~loopty.StageBundle`, and
SHA-256 verified ``AOTLibrary`` builders covering batched GEMM, 1D Gaussian
quadrature, unified even/odd SOG List-1 sweeps, adaptive Schmidt solid-harmonic
M2P/P2L & GL P2P, Box-DMK parity-folded PW transforms/shifts, and 6-cone
Exponential M2L + cyclic :math:`O(p^3)` RSR M2M/L2L.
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
    StageBundle,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import abs as l_abs, exp, fmax, fmin, sqrt, where


(
    _m_p, _n_p, _k_p, _q_p, _q2_p, _qo_p, _par_p, _n_sh_p, _n_al_p, _n_gl_p,
    _n_s0_p, _n_s1_p, _n_m_p, _rank_p, _n_grp_p, _n_lv_p, _n_bx_p, _n_tgt_p,
    _n_src_p, _n_q3_p, _ord_p, _ord1_p, _n_in_p, _n_out_p, _n_oth_p, _n_pre_p,
    _n_ax_p, _n_post_p, _n_ph_p, _n_hf_p, _n_hz_p, _n_lam_p, _n_ch_p, _n_exp_p,
    _n_phi_p, _n_shift_p,
) = dims(
    "m_p n_p k_p q_p q2_p qo_p par_p n_sh_p n_al_p n_gl_p "
    "n_s0_p n_s1_p n_m_p rank_p n_grp_p n_lv_p n_bx_p n_tgt_p n_src_p n_q3_p "
    "ord_p ord1_p n_in_p n_out_p n_oth_p n_pre_p n_ax_p n_post_p "
    "n_ph_p n_hf_p n_hz_p n_lam_p n_ch_p n_exp_p n_phi_p n_shift_p"
)

_grp_pairs_p = Ragged("grp_pairs_p")
_ring_modes_p = Ragged("ring_modes_p")
_e2e_pairs_p = Ragged("e2e_pairs_p")
_tz_rows_p = Ragged("tz_rows_p")
_c_rows_p = Ragged("c_rows_p")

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
            alpha, sh = let(alphas[m]), let(shifts[is_i])
            eff_alpha = let(alpha * scale_s * scale_s)
            sigma = let(
                where(
                    eff_alpha > 1.0e-12,
                    1.0 / sqrt(where(eff_alpha > 1.0e-12, eff_alpha, 1.0)),
                    1.0e6,
                )
            )
            r_cut = let(6.5 * sigma)
            lvals, hit_flags = (
                scratch((xi.dom,), dtype=_T_p), scratch((xi.dom,), dtype=_T_p)
            )
            cuts = scratch((Fin[5],), dtype=_T_p)
            for i in xi.dom:
                for j in xi.dom:
                    out_mats[is_i, m, i, j] = 0.0
                c_y = let((sh + scale_t * xi[i]) / scale_s)
                lo = let(fmax(-0.5, c_y - r_cut))
                hi = let(fmax(lo, fmin(0.5, c_y + r_cut)))
                cuts[0], cuts[4] = lo, hi
                cuts[1] = where(
                    eff_alpha > 1.5, fmax(lo, fmin(hi, c_y - 2.0 * sigma)), hi
                )
                cuts[2] = where(eff_alpha > 1.5, fmax(lo, fmin(hi, c_y)), hi)
                cuts[3] = where(
                    eff_alpha > 1.5, fmax(lo, fmin(hi, c_y + 2.0 * sigma)), hi
                )
                for ip in Fin.loop(4):
                    a_e, b_e = let(cuts[ip]), let(cuts[ip + 1])
                    mid, half = let(0.5 * (a_e + b_e)), let(0.5 * (b_e - a_e))
                    for ig in gx.dom:
                        y = let(mid + half * gx[ig])
                        diff = let((sh + scale_t * xi[i]) - scale_s * y)
                        arg = let(alpha * diff * diff)
                        w = let(where(
                            (half > 0.0) & (arg <= 680.0),
                            half * gw[ig] * scale_s * exp(-fmin(arg, 700.0)),
                            0.0,
                        ))
                        w_use = let(where(l_abs(w) >= 1.0e-300, w, 0.0))
                        sum_w, any_hit = (
                            scratch((1,), dtype=_T_p), scratch((1,), dtype=_T_p)
                        )
                        sum_w[0], any_hit[0] = 0.0, 0.0
                        for j in xi.dom:
                            d_y = let(y - xi[j])
                            is_hit = let(l_abs(d_y) < 1.0e-14)
                            hf = let(where(is_hit, 1.0, 0.0))
                            hit_flags[j] = hf
                            any_hit[0] += hf
                            t_v = let(
                                where(is_hit, 0.0, bw[j] / where(is_hit, 1.0, d_y))
                            )
                            lvals[j] = t_v
                            sum_w[0] += t_v
                        has_hit = let(any_hit[0] > 0.5)
                        inv_s = let(1.0 / where(has_hit, 1.0, sum_w[0]))
                        for j in xi.dom:
                            out_mats[is_i, m, i, j] += w_use * where(
                                has_hit, hit_flags[j], lvals[j] * inv_s
                            )
                for j in xi.dom:
                    v_ij = let(out_mats[is_i, m, i, j])
                    out_mats[is_i, m, i, j] = where(
                        l_abs(v_ij) < 1.0e-300, 0.0, v_ij
                    )


# ---------------------------------------------------------------------------
# 2. Unified Even/Odd Parity-Folded 3D SOG List-1 & Separable Contractions
# ---------------------------------------------------------------------------


def _emit_parity_flat(
    src_arr: Any, e_blk: Any, o_blk: Any, bufs: tuple[Any, ...],
    *, src_box: Any, scale_self: Any | None = None,
) -> None:
    """Emit unified even/odd (``par_p in {0, 1}``) parity-folded axis-0 matmul."""
    ve, vo, ye_row, yo_row, ybuf = bufs
    e_dom, o_dom = Fin[_qo_p + _par_p], Fin[_qo_p]
    q_expr, q2_dom = 2 * _qo_p + _par_p, Fin[_q2_p]

    for j in o_dom:
        for p in q2_dom:
            a, b_val = let(src_arr[src_box, j, p]), let(
                src_arr[src_box, q_expr - 1 - j, p]
            )
            ve[j, p], vo[j, p] = a + b_val, a - b_val
    for r in Fin[_par_p]:
        for p in q2_dom:
            ve[_qo_p + r, p] = src_arr[src_box, _qo_p + r, p]

    for i in o_dom:
        for p in q2_dom:
            ye_row[p], yo_row[p] = 0.0, 0.0
        for j in e_dom:
            ej = let(e_blk[i, j])
            for p in q2_dom:
                ye_row[p] += ej * ve[j, p]
        for j in o_dom:
            oj = let(o_blk[i, j])
            for p in q2_dom:
                yo_row[p] += oj * vo[j, p]
        for p in q2_dom:
            vp, vm = let(ye_row[p] + yo_row[p]), let(ye_row[p] - yo_row[p])
            ybuf[i, p] = scale_self * vp if scale_self is not None else vp
            ybuf[q_expr - 1 - i, p] = (
                scale_self * vm if scale_self is not None else vm
            )

    for r in Fin[_par_p]:
        for p in q2_dom:
            ye_row[p] = 0.0
        for j in e_dom:
            ejm = let(e_blk[_qo_p + r, j])
            for p in q2_dom:
                ye_row[p] += ejm * ve[j, p]
        for p in q2_dom:
            ybuf[_qo_p + r, p] = (
                scale_self * ye_row[p] if scale_self is not None else ye_row[p]
            )


def _emit_coupled_self(
    src_all: Any, self_idx: Any, self_sc: Any, e_blk: Any, o_blk: Any,
    bufs: tuple[Any, ...], b: Any,
) -> None:
    """Emit the self-box parity block (or zero init) for coupled SOG sweeps."""
    ybuf = bufs[4]
    ss, bs = let(self_sc[b]), let(self_idx[b])
    if ss != 0.0:
        _emit_parity_flat(src_all, e_blk, o_blk, bufs, src_box=bs, scale_self=ss)
    else:
        for i in Fin[2 * _qo_p + _par_p]:
            for p in Fin[_q2_p]:
                ybuf[i, p] = 0.0


def _emit_dense_nbr(
    src_all: Any, nbr_idx: Any, nbr_sc: Any, g_mat: Any, ybuf: Any, b: Any
) -> None:
    """Accumulate one dense neighbor box contribution into ``ybuf``."""
    sc, nb = let(nbr_sc[b]), let(nbr_idx[b])
    q_dom, q2_dom = Fin[2 * _qo_p + _par_p], Fin[_q2_p]
    if sc != 0.0:
        for i2 in Fin[_qo_p]:
            r0, r1 = let(2 * i2), let(2 * i2 + 1)
            for j in q_dom:
                g0, g1 = let(sc * g_mat[r0, j]), let(sc * g_mat[r1, j])
                for p in q2_dom:
                    sv = let(src_all[nb, j, p])
                    ybuf[r0, p] += g0 * sv
                    ybuf[r1, p] += g1 * sv
        for r in Fin[_par_p]:
            rl = let(2 * _qo_p + r)
            for j in q_dom:
                gl = let(sc * g_mat[rl, j])
                for p in q2_dom:
                    ybuf[rl, p] += gl * src_all[nb, j, p]


def _emit_lowrank_nbr(
    src_all: Any, nbr_idx: Any, nbr_sc: Any, u_mat: Any, v_mat: Any,
    lr_tmp: Any, ybuf: Any, b: Any,
) -> None:
    """Accumulate one low-rank ``U @ (V @ src)`` neighbor contribution."""
    sc, nb = let(nbr_sc[b]), let(nbr_idx[b])
    q_dom, q2_dom, r_dom = Fin[2 * _qo_p + _par_p], Fin[_q2_p], Fin[_rank_p]
    if sc != 0.0:
        for r in r_dom:
            for p in q2_dom:
                lr_tmp[r, p] = 0.0
            for j in q_dom:
                vrj = let(v_mat[r, j])
                for p in q2_dom:
                    lr_tmp[r, p] += vrj * src_all[nb, j, p]
        for i in q_dom:
            for r in r_dom:
                uir = let(sc * u_mat[i, r])
                for p in q2_dom:
                    ybuf[i, p] += uir * lr_tmp[r, p]


def _alloc_parity_bufs(
    e_dom: Any, o_dom: Any, q_dom: Any, q2_dom: Any
) -> tuple[Any, ...]:
    """Allocate shared parity-folded SOG scratch buffers."""
    return (
        scratch((e_dom, q2_dom), dtype=_T_p),
        scratch((o_dom, q2_dom), dtype=_T_p),
        scratch((q2_dom,), dtype=_T_p),
        scratch((q2_dom,), dtype=_T_p),
        scratch((q_dom, q2_dom), dtype=_T_p),
    )


@kernel
def pareto_sog_parity_rot_kernel(
    src: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + _par_p], Fin[_q2_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p + _par_p], Fin[_qo_p + _par_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_s0_p], Fin[_q2_p], Fin[2 * _qo_p + _par_p], _T_p],  # pyright: ignore
    *,
    box_parallel: Const[bool] = True,  # pyright: ignore
):
    """Unified even/odd parity-folded axis-0 matmul + cyclic rotation."""
    q_dom, q2_dom = Fin[2 * _qo_p + _par_p], Fin[_q2_p]
    e_dom, o_dom = Fin[_qo_p + _par_p], Fin[_qo_p]
    if not box_parallel:
        bufs = _alloc_parity_bufs(e_dom, o_dom, q_dom, q2_dom)
    for b in src.dom:
        if box_parallel:
            bufs = _alloc_parity_bufs(e_dom, o_dom, q_dom, q2_dom)
        _emit_parity_flat(src, e_blk, o_blk, bufs, src_box=b)
        for p in q2_dom:
            for i in q_dom:
                dst[b, p, i] = bufs[4][i, p]


@kernel
def pareto_sog_coupled_dense_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + _par_p], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p + _par_p], Fin[_qo_p + _par_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    g_pos: Arr[Fin[2 * _qo_p + _par_p], Fin[2 * _qo_p + _par_p], _T_p],  # pyright: ignore
    g_neg: Arr[Fin[2 * _qo_p + _par_p], Fin[2 * _qo_p + _par_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p + _par_p], _T_p],  # pyright: ignore
    *,
    box_parallel: Const[bool] = True,  # pyright: ignore
):
    """Unified even/odd dense 3-neighbor coupled 1D SOG sweep stage."""
    q_dom, q2_dom = Fin[2 * _qo_p + _par_p], Fin[_q2_p]
    e_dom, o_dom = Fin[_qo_p + _par_p], Fin[_qo_p]
    if not box_parallel:
        bufs = _alloc_parity_bufs(e_dom, o_dom, q_dom, q2_dom)
    for b in prev_idx.dom:
        if box_parallel:
            bufs = _alloc_parity_bufs(e_dom, o_dom, q_dom, q2_dom)
        _emit_coupled_self(src_all, self_idx, self_sc, e_blk, o_blk, bufs, b)
        _emit_dense_nbr(src_all, prev_idx, prev_sc, g_pos, bufs[4], b)
        _emit_dense_nbr(src_all, next_idx, next_sc, g_neg, bufs[4], b)
        for p in q2_dom:
            for i in q_dom:
                dst[b, p, i] = bufs[4][i, p]


@kernel
def pareto_sog_coupled_lowrank_kernel(
    src_all: Arr[Fin[_n_s0_p], Fin[2 * _qo_p + _par_p], Fin[_q2_p], _T_p],  # pyright: ignore
    prev_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    prev_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    self_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    self_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    next_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    next_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    e_blk: Arr[Fin[_qo_p + _par_p], Fin[_qo_p + _par_p], _T_p],  # pyright: ignore
    o_blk: Arr[Fin[_qo_p], Fin[_qo_p], _T_p],  # pyright: ignore
    u_pos: Arr[Fin[2 * _qo_p + _par_p], Fin[_rank_p], _T_p],  # pyright: ignore
    v_pos: Arr[Fin[_rank_p], Fin[2 * _qo_p + _par_p], _T_p],  # pyright: ignore
    u_neg: Arr[Fin[2 * _qo_p + _par_p], Fin[_rank_p], _T_p],  # pyright: ignore
    v_neg: Arr[Fin[_rank_p], Fin[2 * _qo_p + _par_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_s1_p], Fin[_q2_p], Fin[2 * _qo_p + _par_p], _T_p],  # pyright: ignore
    *,
    box_parallel: Const[bool] = True,  # pyright: ignore
):
    """Unified even/odd low-rank factored 3-neighbor 1D SOG sweep stage."""
    q_dom, q2_dom = Fin[2 * _qo_p + _par_p], Fin[_q2_p]
    e_dom, o_dom = Fin[_qo_p + _par_p], Fin[_qo_p]
    if not box_parallel:
        bufs = _alloc_parity_bufs(e_dom, o_dom, q_dom, q2_dom)
        lr_tmp = scratch((Fin[_rank_p], q2_dom), dtype=_T_p)
    for b in prev_idx.dom:
        if box_parallel:
            bufs = _alloc_parity_bufs(e_dom, o_dom, q_dom, q2_dom)
            lr_tmp = scratch((Fin[_rank_p], q2_dom), dtype=_T_p)
        ybuf = bufs[4]
        _emit_coupled_self(src_all, self_idx, self_sc, e_blk, o_blk, bufs, b)
        _emit_lowrank_nbr(src_all, prev_idx, prev_sc, u_pos, v_pos, lr_tmp, ybuf, b)
        _emit_lowrank_nbr(src_all, next_idx, next_sc, u_neg, v_neg, lr_tmp, ybuf, b)
        for p in q2_dom:
            for i in q_dom:
                dst[b, p, i] = ybuf[i, p]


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
        tmp1, tmp2 = (
            scratch((q_dom, q_dom, q_dom), dtype=_T_p),
            scratch((q_dom, q_dom, q_dom), dtype=_T_p),
        )
        for ip in pair_src_leaf.dom[g]:
            sl = let(pair_src_leaf[g, ip])
            sx, sy, sz = (
                let(pair_sx[g, ip]), let(pair_sy[g, ip]), let(pair_sz[g, ip])
            )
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
                                acc = let(reduce_sum(
                                    mats_1d[sz, m, tz, iz] * tmp2[tx, ty, iz]
                                    for iz in q_dom
                                ))
                                out_leaves[tl, tx, ty, tz] += w_tot * acc


# ---------------------------------------------------------------------------
# 3. Adaptive 3D Schmidt Solid-Harmonic List-3/4 (M2P & P2L) & Smooth P2P
# ---------------------------------------------------------------------------


def _emit_sh_tables(
    dx: Any, dy: Any, dz: Any, kappa_b: Any, a_mat: Any, b_mat: Any,
    sec_shift: Any, tabs: tuple[Any, ...], *, is_yukawa: bool,
) -> None:
    """Fill irregular Schmidt solid-harmonic tables ``(c_tab, s_tab, rad)``."""
    cm_tab, sm_tab, c_tab, s_tab, rad_tab, term_tab = tabs
    r2 = let(dx * dx + dy * dy + dz * dz)
    r2s = let(where(r2 > 0.0, r2, 1.0))
    inv_r = let(where(r2 > 0.0, 1.0 / sqrt(r2s), 0.0))
    r_val = let(where(r2 > 0.0, sqrt(r2s), 0.0))
    ux, uy, uz = let(dx * inv_r), let(dy * inv_r), let(dz * inv_r)

    cm_tab[0], sm_tab[0] = 1.0, 0.0
    for m_off in Fin[_ord_p]:
        m, sc = let(m_off + 1), let(sec_shift[m_off])
        cm_tab[m] = sc * (ux * cm_tab[m_off] - uy * sm_tab[m_off])
        sm_tab[m] = sc * (uy * cm_tab[m_off] + ux * sm_tab[m_off])

    for m in a_mat.dom:
        c_tab[m, m], s_tab[m, m] = cm_tab[m], sm_tab[m]
        if m < _ord_p:
            c_tab[m + 1, m] = a_mat[m + 1, m] * uz * cm_tab[m]
            s_tab[m + 1, m] = a_mat[m + 1, m] * uz * sm_tab[m]
            for n_off in Fin[_ord_p - m - 1]:
                n = let(m + 2 + n_off)
                an_z, bn = let(a_mat[n, m] * uz), let(b_mat[n, m])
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
                    term_tab[k_off] * gr * (2.0 * (n - k + 1))
                    / (k * (2 * n - k + 1))
                )
            rad_tab[n] = (
                rad_tab[n] * exp_ngr
                * let(reduce_sum(term_tab[k_i] for k_i in Fin[n + 1]))
            )


def _alloc_sh_tabs(ord1_dom: Any, *, is_yukawa: bool) -> tuple[Any, ...]:
    """Allocate per-group Schmidt solid-harmonic recurrence scratch tables."""
    return (
        scratch((ord1_dom,), dtype=_T_p),
        scratch((ord1_dom,), dtype=_T_p),
        scratch((ord1_dom, ord1_dom), dtype=_T_p),
        scratch((ord1_dom, ord1_dom), dtype=_T_p),
        scratch((ord1_dom,), dtype=_T_p),
        scratch((ord1_dom,), dtype=_T_p) if is_yukawa else None,
    )


@kernel
def pareto_sh_m2p_kernel(
    tgt_ids: Arr[Fin[_n_grp_p], Distinct[Fin[_n_tgt_p]]],  # pyright: ignore
    pair_src: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_src_p]],  # pyright: ignore
    unit_pts: Arr[Fin[_n_q3_p], Fin[3], _T_p],  # pyright: ignore
    tgt_ctr: Arr[Fin[_n_tgt_p], Fin[3], _T_p],  # pyright: ignore
    tgt_h: Arr[Fin[_n_tgt_p], _T_p],  # pyright: ignore
    src_ctr: Arr[Fin[_n_src_p], Fin[3], _T_p],  # pyright: ignore
    src_h: Arr[Fin[_n_src_p], _T_p],  # pyright: ignore
    kappa: _T_p,  # pyright: ignore
    a_mat: Arr[Fin[_ord1_p], Fin[_ord1_p], _T_p],  # pyright: ignore
    b_mat: Arr[Fin[_ord1_p], Fin[_ord1_p], _T_p],  # pyright: ignore
    sec_shift: Arr[Fin[_ord_p], _T_p],  # pyright: ignore
    sh_cos: Arr[Fin[_ord1_p], Fin[_ord1_p], Fin[_n_sh_p]],  # pyright: ignore
    sh_sin: Arr[Fin[_ord1_p], Fin[_ord1_p], Fin[_n_sh_p]],  # pyright: ignore
    sh_coeffs: Arr[Fin[_n_src_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    leaf_vals: Arr[Fin[_n_tgt_p], Fin[_n_q3_p], _T_p],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Adaptive List-3 Schmidt solid-harmonic M2P (Laplace/Yukawa)."""
    for g in tgt_ids.dom:
        tabs = _alloc_sh_tabs(Fin[_ord1_p], is_yukawa=is_yukawa)
        c_tab, s_tab, rad_tab = tabs[2], tabs[3], tabs[4]
        tid = let(tgt_ids[g])
        tcx, tcy, tcz = (
            let(tgt_ctr[tid, 0]), let(tgt_ctr[tid, 1]), let(tgt_ctr[tid, 2])
        )
        th = let(tgt_h[tid])
        for ip in pair_src.dom[g]:
            sid = let(pair_src[g, ip])
            scx, scy, scz = (
                let(src_ctr[sid, 0]), let(src_ctr[sid, 1]), let(src_ctr[sid, 2])
            )
            sh_w = let(src_h[sid])
            inv_sh = let(1.0 / sh_w)
            sc, kb = let(_INV_4PI * inv_sh), let(kappa * sh_w)
            for iq in unit_pts.dom:
                _emit_sh_tables(
                    let((tcx + th * unit_pts[iq, 0] - scx) * inv_sh),
                    let((tcy + th * unit_pts[iq, 1] - scy) * inv_sh),
                    let((tcz + th * unit_pts[iq, 2] - scz) * inv_sh),
                    kb, a_mat, b_mat, sec_shift, tabs, is_yukawa=is_yukawa,
                )
                for n in a_mat.dom:
                    rv = let(sc * rad_tab[n])
                    leaf_vals[tid, iq] += (
                        sh_coeffs[sid, sh_cos[n, 0]] * rv * c_tab[n, 0]
                    )
                    for m_off in Fin[n]:
                        m_i = let(m_off + 1)
                        leaf_vals[tid, iq] += (_SQRT2 * rv) * (
                            sh_coeffs[sid, sh_cos[n, m_i]] * c_tab[n, m_i]
                            + sh_coeffs[sid, sh_sin[n, m_i]] * s_tab[n, m_i]
                        )


@kernel
def pareto_sh_p2l_kernel(
    tgt_ids: Arr[Fin[_n_grp_p], Distinct[Fin[_n_tgt_p]]],  # pyright: ignore
    pair_src: Arr[Fin[_n_grp_p], _grp_pairs_p, Fin[_n_src_p]],  # pyright: ignore
    unit_pts: Arr[Fin[_n_q3_p], Fin[3], _T_p],  # pyright: ignore
    pt_weights: Arr[Fin[_n_q3_p], _T_p],  # pyright: ignore
    tgt_ctr: Arr[Fin[_n_tgt_p], Fin[3], _T_p],  # pyright: ignore
    tgt_h: Arr[Fin[_n_tgt_p], _T_p],  # pyright: ignore
    src_ctr: Arr[Fin[_n_src_p], Fin[3], _T_p],  # pyright: ignore
    src_h: Arr[Fin[_n_src_p], _T_p],  # pyright: ignore
    kappa: _T_p,  # pyright: ignore
    a_mat: Arr[Fin[_ord1_p], Fin[_ord1_p], _T_p],  # pyright: ignore
    b_mat: Arr[Fin[_ord1_p], Fin[_ord1_p], _T_p],  # pyright: ignore
    sec_shift: Arr[Fin[_ord_p], _T_p],  # pyright: ignore
    sh_cos: Arr[Fin[_ord1_p], Fin[_ord1_p], Fin[_n_sh_p]],  # pyright: ignore
    sh_sin: Arr[Fin[_ord1_p], Fin[_ord1_p], Fin[_n_sh_p]],  # pyright: ignore
    sh_coeffs: Arr[Fin[_n_tgt_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    leaf_vals: Arr[Fin[_n_src_p], Fin[_n_q3_p], _T_p],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Adaptive List-4 Schmidt solid-harmonic P2L (Laplace/Yukawa)."""
    for g in tgt_ids.dom:
        tabs = _alloc_sh_tabs(Fin[_ord1_p], is_yukawa=is_yukawa)
        c_tab, s_tab, rad_tab = tabs[2], tabs[3], tabs[4]
        tid = let(tgt_ids[g])
        tcx, tcy, tcz = (
            let(tgt_ctr[tid, 0]), let(tgt_ctr[tid, 1]), let(tgt_ctr[tid, 2])
        )
        th = let(tgt_h[tid])
        inv_th, kb = let(1.0 / th), let(kappa * th)
        for ip in pair_src.dom[g]:
            sid = let(pair_src[g, ip])
            scx, scy, scz = (
                let(src_ctr[sid, 0]), let(src_ctr[sid, 1]), let(src_ctr[sid, 2])
            )
            sh_w = let(src_h[sid])
            for iq in unit_pts.dom:
                _emit_sh_tables(
                    let((scx + sh_w * unit_pts[iq, 0] - tcx) * inv_th),
                    let((scy + sh_w * unit_pts[iq, 1] - tcy) * inv_th),
                    let((scz + sh_w * unit_pts[iq, 2] - tcz) * inv_th),
                    kb, a_mat, b_mat, sec_shift, tabs, is_yukawa=is_yukawa,
                )
                qj = let(
                    (sh_w * sh_w * sh_w * _INV_4PI * inv_th)
                    * pt_weights[iq]
                    * leaf_vals[sid, iq]
                )
                for n in a_mat.dom:
                    rv = let(qj * rad_tab[n])
                    sh_coeffs[tid, sh_cos[n, 0]] += rv * c_tab[n, 0]
                    for m_off in Fin[n]:
                        m_i, s2r = let(m_off + 1), let(_SQRT2 * rv)
                        sh_coeffs[tid, sh_cos[n, m_i]] += s2r * c_tab[n, m_i]
                        sh_coeffs[tid, sh_sin[n, m_i]] += s2r * s_tab[n, m_i]


def _p2p_dist(
    t_xyz: tuple[Any, Any, Any], s_xyz: tuple[Any, Any, Any],
    sh_w: Any, unit_pts: Any, is_i: Any,
) -> Any:
    """Return Euclidean distance between target and source quadrature point."""
    tx, ty, tz = t_xyz
    scx, scy, scz = s_xyz
    return sqrt(
        (tx - (scx + sh_w * unit_pts[is_i, 0])) ** 2
        + (ty - (scy + sh_w * unit_pts[is_i, 1])) ** 2
        + (tz - (scz + sh_w * unit_pts[is_i, 2])) ** 2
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
        tc = (let(leaf_ctr[tl, 0]), let(leaf_ctr[tl, 1]), let(leaf_ctr[tl, 2]))
        th = let(leaf_h[tl])
        for ip in pair_src_leaf.dom[g]:
            sl = let(pair_src_leaf[g, ip])
            sc = (let(leaf_ctr[sl, 0]), let(leaf_ctr[sl, 1]), let(leaf_ctr[sl, 2]))
            sh_w = let(leaf_h[sl])
            vol_sc = let(sh_w * sh_w * sh_w * _INV_4PI)
            for it in unit_pts.dom:
                t_pt = (
                    let(tc[0] + th * unit_pts[it, 0]),
                    let(tc[1] + th * unit_pts[it, 1]),
                    let(tc[2] + th * unit_pts[it, 2]),
                )
                acc = let(
                    reduce_sum(
                        (
                            (unit_w[j] * f_leaves[sl, j])
                            * exp(-kappa * _p2p_dist(t_pt, sc, sh_w, unit_pts, j))
                            / _p2p_dist(t_pt, sc, sh_w, unit_pts, j)
                        )
                        if is_yukawa
                        else (
                            (unit_w[j] * f_leaves[sl, j])
                            / _p2p_dist(t_pt, sc, sh_w, unit_pts, j)
                        )
                        for j in unit_pts.dom
                    )
                )
                out_leaves[tl, it] += vol_sc * acc


# ---------------------------------------------------------------------------
# 4. 3D Box-DMK Separable Axis Contractions & Parity-Folded PW Kernels
# ---------------------------------------------------------------------------


@kernel
def pareto_dmk_axis0_contract_rot_kernel(
    m_0: Arr[Fin[_n_out_p], Fin[_n_in_p], _T_p],  # pyright: ignore
    m_1: Arr[Fin[_n_out_p], Fin[_n_in_p], _T_p],  # pyright: ignore
    use_right: Arr[Fin[_n_bx_p], np.int32],  # pyright: ignore
    scale: _T_p,  # pyright: ignore
    src: Arr[Fin[_n_bx_p], Fin[_n_in_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    dst: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_out_p], _T_p],  # pyright: ignore
):
    """Apply axis-0 contraction (uniform or per-box octant select) + transpose."""
    out_dom, oth_dom = Fin[_n_out_p], Fin[_n_oth_p]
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
def pareto_dmk_pw_z_kernel(
    c_z: Arr[Fin[_n_hz_p], Fin[_n_ph_p], _T_p],  # pyright: ignore
    s_z: Arr[Fin[_n_hz_p], Fin[_n_ph_p], _T_p],  # pyright: ignore
    val_scale: _T_p,  # pyright: ignore
    pc: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[2 * _n_ph_p], _T_p],  # pyright: ignore
    pw_re: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    pw_im: Arr[Fin[_n_bx_p], Fin[_n_oth_p], Fin[_n_hz_p], _T_p],  # pyright: ignore
    *,
    forward: Const[bool] = True,  # pyright: ignore
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """DMK forward (``p2pw_z``) & inverse (``pw2p_z``) Z-axis parity transform."""
    p_full, ph_dom, hz_dom = 2 * _n_ph_p, Fin[_n_ph_p], Fin[_n_hz_p]
    for b in pc.dom:
        we, wo = scratch((ph_dom,), dtype=_T_p), scratch((ph_dom,), dtype=_T_p)
        for xy in pc.dom[0]:
            if forward:
                for j in ph_dom:
                    a_v, b_v = let(pc[b, xy, j]), let(pc[b, xy, p_full - 1 - j])
                    we[j], wo[j] = a_v + b_v, a_v - b_v
                for kz in hz_dom:
                    pw_re[b, xy, kz] = val_scale * reduce_sum(
                        c_z[kz, jr] * we[jr] for jr in ph_dom
                    )
                    pw_im[b, xy, kz] = (-val_scale) * reduce_sum(
                        s_z[kz, ji] * wo[ji] for ji in ph_dom
                    )
            else:
                for j in ph_dom:
                    we[j], wo[j] = 0.0, 0.0
                for kz in hz_dom:
                    vr, vi = let(pw_re[b, xy, kz]), let(pw_im[b, xy, kz])
                    for j in ph_dom:
                        we[j] += c_z[kz, j] * vr
                        wo[j] -= s_z[kz, j] * vi
                for j in ph_dom:
                    if accumulate:
                        pc[b, xy, j] += val_scale * (we[j] + wo[j])
                        pc[b, xy, p_full - 1 - j] += val_scale * (we[j] - wo[j])
                    else:
                        pc[b, xy, j] = val_scale * (we[j] + wo[j])
                        pc[b, xy, p_full - 1 - j] = val_scale * (we[j] - wo[j])


def _emit_dmk_fwd_row(
    c_mat: Any, s_mat: Any, r: Any, eo: tuple[Any, ...], acc: tuple[Any, ...],
) -> None:
    """Accumulate one frequency row ``r`` of forward DMK axis parity transform."""
    ae, ao, be, bo = eo
    gc_a, gs_a, gc_b, gs_b = acc
    ph_dom, oth_dom = Fin[_n_ph_p], Fin[_n_oth_p]
    for p in oth_dom:
        gc_a[p], gs_a[p], gc_b[p], gs_b[p] = 0.0, 0.0, 0.0, 0.0
    for j in ph_dom:
        cfr, sfr = let(c_mat[r, j]), let(s_mat[r, j])
        for p in oth_dom:
            gc_a[p] += cfr * ae[j, p]
            gs_a[p] += sfr * ao[j, p]
            gc_b[p] += cfr * be[j, p]
            gs_b[p] += sfr * bo[j, p]


def _alloc_dmk_axis_bufs(
    row_dom: Any, oth_dom: Any
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Allocate 4 matrix and 4 row scratch buffers for DMK parity axis transforms."""
    mats = tuple(scratch((row_dom, oth_dom), dtype=_T_p) for _ in range(4))
    rows = tuple(scratch((oth_dom,), dtype=_T_p) for _ in range(4))
    return mats, rows


@kernel
def pareto_dmk_pw_axis_kernel(
    c_mat: Arr[Fin[_n_hf_p + 1], Fin[_n_ph_p], _T_p],  # pyright: ignore
    s_mat: Arr[Fin[_n_hf_p + 1], Fin[_n_ph_p], _T_p],  # pyright: ignore
    p_re: Arr[Fin[_n_bx_p], Fin[2 * _n_ph_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    p_im: Arr[Fin[_n_bx_p], Fin[2 * _n_ph_p], Fin[_n_oth_p], _T_p],  # pyright: ignore
    pw_re: Arr[Fin[_n_bx_p], Fin[2 * _n_hf_p + 1], Fin[_n_oth_p], _T_p],  # pyright: ignore
    pw_im: Arr[Fin[_n_bx_p], Fin[2 * _n_hf_p + 1], Fin[_n_oth_p], _T_p],  # pyright: ignore
    *,
    forward: Const[bool] = True,  # pyright: ignore
):
    """DMK forward (``2*Ph -> 2*M+1``) & inverse (``2*M+1 -> 2*Ph``) transform."""
    p_full, m_mid = 2 * _n_ph_p, _n_hf_p
    ph_dom, hf_dom, oth_dom = Fin[_n_ph_p], Fin[_n_hf_p + 1], Fin[_n_oth_p]

    for b in p_re.dom:
        if forward:
            eo, acc = _alloc_dmk_axis_bufs(ph_dom, oth_dom)
            ae, ao, be, bo = eo
            gc_a, gs_a, gc_b, gs_b = acc
            for j in ph_dom:
                for p in oth_dom:
                    ra, rb = let(p_re[b, j, p]), let(p_re[b, p_full - 1 - j, p])
                    ia, ib = let(p_im[b, j, p]), let(p_im[b, p_full - 1 - j, p])
                    ae[j, p], ao[j, p] = ra + rb, ra - rb
                    be[j, p], bo[j, p] = ia + ib, ia - ib
            _emit_dmk_fwd_row(c_mat, s_mat, 0, eo, acc)
            for p in oth_dom:
                pw_re[b, m_mid, p] = gc_a[p] + gs_b[p]
                pw_im[b, m_mid, p] = -gs_a[p] + gc_b[p]
            for r_off in Fin[m_mid]:
                r = let(r_off + 1)
                _emit_dmk_fwd_row(c_mat, s_mat, r, eo, acc)
                for p in oth_dom:
                    pw_re[b, m_mid + r, p] = gc_a[p] + gs_b[p]
                    pw_re[b, m_mid - r, p] = gc_a[p] - gs_b[p]
                    pw_im[b, m_mid + r, p] = -gs_a[p] + gc_b[p]
                    pw_im[b, m_mid - r, p] = gs_a[p] + gc_b[p]
        else:
            (re_e, re_o, im_e, im_o), (y_re_e, y_re_o, y_im_e, y_im_o) = (
                _alloc_dmk_axis_bufs(hf_dom, oth_dom)
            )
            for p in oth_dom:
                re_e[0, p], re_o[0, p] = pw_re[b, m_mid, p], 0.0
                im_e[0, p], im_o[0, p] = pw_im[b, m_mid, p], 0.0
            for r_off in Fin[m_mid]:
                r = let(r_off + 1)
                for p in oth_dom:
                    rp, rm = let(pw_re[b, m_mid + r, p]), let(pw_re[b, m_mid - r, p])
                    ip, im = let(pw_im[b, m_mid + r, p]), let(pw_im[b, m_mid - r, p])
                    re_e[r, p], re_o[r, p] = rp + rm, rp - rm
                    im_e[r, p], im_o[r, p] = ip + im, ip - im
            for j in ph_dom:
                for p in oth_dom:
                    y_re_e[p], y_re_o[p] = 0.0, 0.0
                    y_im_e[p], y_im_o[p] = 0.0, 0.0
                for r in hf_dom:
                    cir, sir = let(c_mat[r, j]), let(s_mat[r, j])
                    for p in oth_dom:
                        y_re_e[p] += cir * re_e[r, p]
                        y_im_o[p] += sir * re_o[r, p]
                        y_im_e[p] += cir * im_e[r, p]
                        y_re_o[p] -= sir * im_o[r, p]
                for p in oth_dom:
                    p_re[b, j, p] = y_re_e[p] + y_re_o[p]
                    p_re[b, p_full - 1 - j, p] = y_re_e[p] - y_re_o[p]
                    p_im[b, j, p] = y_im_e[p] + y_im_o[p]
                    p_im[b, p_full - 1 - j, p] = y_im_e[p] - y_im_o[p]


def _emit_pw_shift_cell(
    arrs: tuple[Any, ...], ctx: tuple[Any, ...], cr: Any, ci: Any,
    idx: tuple[Any, ...],
) -> None:
    """Emit one complex 3-point colleague plane-wave shift update."""
    pw_in_re, pw_in_im, pw_out_re, pw_out_im = arrs
    b, bs, bp, bn, ss, sp, sn = ctx
    pre, k, post = idx
    ar = let(ss * pw_in_re[bs, pre, k, post])
    ai = let(ss * pw_in_im[bs, pre, k, post])
    pr, pi = let(pw_in_re[bp, pre, k, post]), let(pw_in_im[bp, pre, k, post])
    nr, ni = let(pw_in_re[bn, pre, k, post]), let(pw_in_im[bn, pre, k, post])
    pw_out_re[b, pre, k, post] = (
        ar + sp * (cr * pr - ci * pi) + sn * (cr * nr + ci * ni)
    )
    pw_out_im[b, pre, k, post] = (
        ai + sp * (cr * pi + ci * pr) + sn * (cr * ni - ci * nr)
    )


@kernel
def pareto_dmk_pw_shift_kernel(
    pw_in_re: Arr[Fin[_n_s0_p], Fin[_n_pre_p], Fin[_n_ax_p], Fin[_n_post_p], _T_p],  # pyright: ignore
    pw_in_im: Arr[Fin[_n_s0_p], Fin[_n_pre_p], Fin[_n_ax_p], Fin[_n_post_p], _T_p],  # pyright: ignore
    p_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    p_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    s_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    s_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    n_idx: Arr[Fin[_n_s1_p], Fin[_n_s0_p]],  # pyright: ignore
    n_sc: Arr[Fin[_n_s1_p], _T_p],  # pyright: ignore
    sh_re: Arr[Fin[_n_shift_p], _T_p],  # pyright: ignore
    sh_im: Arr[Fin[_n_shift_p], _T_p],  # pyright: ignore
    pw_out_re: Arr[Fin[_n_s1_p], Fin[_n_pre_p], Fin[_n_ax_p], Fin[_n_post_p], _T_p],  # pyright: ignore
    pw_out_im: Arr[Fin[_n_s1_p], Fin[_n_pre_p], Fin[_n_ax_p], Fin[_n_post_p], _T_p],  # pyright: ignore
    *,
    is_z_axis: Const[bool] = False,  # pyright: ignore
):
    """Unified DMK Stage-2 1D colleague plane-wave shift along X, Y, or Z."""
    arrs = (pw_in_re, pw_in_im, pw_out_re, pw_out_im)
    for b in p_idx.dom:
        ctx = (
            b, let(s_idx[b]), let(p_idx[b]), let(n_idx[b]),
            let(s_sc[b]), let(p_sc[b]), let(n_sc[b]),
        )
        if is_z_axis:
            for pre in pw_out_re.dom[0]:
                for k in pw_out_re.dom[0, 0]:
                    for post in pw_out_re.dom[0, 0, 0]:
                        _emit_pw_shift_cell(
                            arrs,
                            ctx,
                            let(sh_re[post]),
                            let(sh_im[post]),
                            (pre, k, post),
                        )
        else:
            for pre in pw_out_re.dom[0]:
                for k in pw_out_re.dom[0, 0]:
                    cr, ci = let(sh_re[k]), let(sh_im[k])
                    for post in pw_out_re.dom[0, 0, 0]:
                        _emit_pw_shift_cell(arrs, ctx, cr, ci, (pre, k, post))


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
def pareto_exp_cone_proj_kernel(
    sh_vec: Arr[Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    rad_mat: Arr[Fin[_n_lam_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    sh_to_ch: Arr[Fin[_n_sh_p], Fin[_n_ch_p]],  # pyright: ignore
    sh_z_par: Arr[Fin[_n_sh_p], _T_p],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_p], _ring_modes_p, Fin[_n_exp_p]],  # pyright: ignore
    az_mat: Arr[Fin[_n_ch_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    ch_is_imag: Arr[Fin[_n_ch_p], np.int32],  # pyright: ignore
    exp_re: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    exp_im: Arr[Fin[_n_bx_p], Fin[_n_exp_p], _T_p],  # pyright: ignore
    scale: _T_p,  # pyright: ignore
    cone_sign: _T_p,  # pyright: ignore
    *,
    forward: Const[bool] = True,  # pyright: ignore
    accumulate: Const[bool] = False,  # pyright: ignore
):
    """Fused radial + azimuthal 6-cone M2E (``forward=True``) & E2L adjoint."""
    for b in sh_vec.dom:
        if forward:
            c_ring = scratch((Fin[_n_ch_p],), dtype=_T_p)
            for mu in exp_re.dom[0]:
                exp_re[b, mu], exp_im[b, mu] = 0.0, 0.0
            for j in ring_modes.dom:
                for c in ch_is_imag.dom:
                    c_ring[c] = 0.0
                for sh in sh_to_ch.dom:
                    c = let(sh_to_ch[sh])
                    sgn = let(where(cone_sign < 0.0, sh_z_par[sh], 1.0))
                    c_ring[c] += (scale * sgn * rad_mat[j, sh]) * sh_vec[b, sh]
                for c in ch_is_imag.dom:
                    cv = let(c_ring[c])
                    if ch_is_imag[c] != 0:
                        for k in ring_modes.dom[j]:
                            mu = let(ring_modes[j, k])
                            exp_im[b, mu] += cv * az_mat[c, mu]
                    else:
                        for k in ring_modes.dom[j]:
                            mu = let(ring_modes[j, k])
                            exp_re[b, mu] += cv * az_mat[c, mu]
        else:
            acc = scratch((Fin[_n_sh_p],), dtype=_T_p)
            d_ring = scratch((Fin[_n_ch_p],), dtype=_T_p)
            for sh in sh_to_ch.dom:
                acc[sh] = 0.0
            for j in ring_modes.dom:
                for c in ch_is_imag.dom:
                    d_ring[c] = 0.0
                    if ch_is_imag[c] != 0:
                        for k in ring_modes.dom[j]:
                            mu = let(ring_modes[j, k])
                            d_ring[c] += exp_im[b, mu] * az_mat[c, mu]
                    else:
                        for k in ring_modes.dom[j]:
                            mu = let(ring_modes[j, k])
                            d_ring[c] += exp_re[b, mu] * az_mat[c, mu]
                for sh in sh_to_ch.dom:
                    c = let(sh_to_ch[sh])
                    sgn = let(where(cone_sign < 0.0, sh_z_par[sh], 1.0))
                    acc[sh] += (sgn * rad_mat[j, sh]) * d_ring[c]
            for sh in sh_to_ch.dom:
                if accumulate:
                    sh_vec[b, sh] += scale * acc[sh]
                else:
                    sh_vec[b, sh] = scale * acc[sh]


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
    """Unified diagonal complex E2E shift, slab merge, and Z/Y split over CSR."""
    for t in v_re.dom:
        for mu in v_re.dom[0]:
            v_re[t, mu], v_im[t, mu] = 0.0, 0.0
        for j in sbox.dom[t]:
            sb, ci_id = let(sbox[t, j]), let(cid[t, j])
            for mu in v_re.dom[0]:
                a, b_v = let(w_re[sb, mu]), let(w_im[sb, mu])
                cr, ci = let(phi_re[ci_id, mu]), let(phi_im[ci_id, mu])
                v_re[t, mu] += cr * a - ci * b_v
                v_im[t, mu] += cr * b_v + ci * a


@kernel
def pareto_exp_rsr_step_kernel(
    inp: Arr[Fin[_n_in_p], Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    sz_sign: Arr[Fin[_n_sh_p], _T_p],  # pyright: ignore
    sz_par: Arr[Fin[_n_sh_p], np.int32],  # pyright: ignore
    tz_cols: Arr[Fin[_n_sh_p], _tz_rows_p, Fin[_n_sh_p]],  # pyright: ignore
    tz_vals: Arr[Fin[_n_sh_p], _tz_rows_p, _T_p],  # pyright: ignore
    c_cols: Arr[Fin[_n_sh_p], _c_rows_p, Fin[_n_sh_p]],  # pyright: ignore
    c_vals: Arr[Fin[_n_sh_p], _c_rows_p, _T_p],  # pyright: ignore
    out: Arr[Fin[_n_out_p], Fin[_n_bx_p], Fin[_n_sh_p], _T_p],  # pyright: ignore
    *,
    is_expand: Const[bool] = False,  # pyright: ignore
):
    """Unified cyclic RSR M2M collapse (``2 -> 1``) & L2L expand (``1 -> 2``)."""
    sh_dom = Fin[_n_sh_p]
    for b in out.dom[0]:
        tmp = scratch((sh_dom,), dtype=_T_p)
        if not is_expand:
            w_ev, w_od = (
                scratch((sh_dom,), dtype=_T_p), scratch((sh_dom,), dtype=_T_p)
            )
            for mu in sh_dom:
                ns = let(inp[1, b, mu] * sz_sign[mu])
                w_ev[mu], w_od[mu] = inp[0, b, mu] + ns, inp[0, b, mu] - ns
            for r in tz_cols.dom:
                par = let(sz_par[r])
                tmp[r] = reduce_sum(
                    tz_vals[r, j]
                    * where(par == 0, w_ev[tz_cols[r, j]], w_od[tz_cols[r, j]])
                    for j in tz_cols.dom[r]
                )
            for r in c_cols.dom:
                out[0, b, r] = reduce_sum(
                    c_vals[r, j] * tmp[c_cols[r, j]] for j in c_cols.dom[r]
                )
        else:
            for r in c_cols.dom:
                tmp[r] = reduce_sum(
                    c_vals[r, j] * inp[0, b, c_cols[r, j]] for j in c_cols.dom[r]
                )
            for r in tz_cols.dom:
                qe = let(reduce_sum(
                    where(
                        sz_par[tz_cols[r, j]] == 0,
                        tz_vals[r, j] * tmp[tz_cols[r, j]], 0.0,
                    )
                    for j in tz_cols.dom[r]
                ))
                qo = let(reduce_sum(
                    where(
                        sz_par[tz_cols[r, j]] != 0,
                        tz_vals[r, j] * tmp[tz_cols[r, j]], 0.0,
                    )
                    for j in tz_cols.dom[r]
                ))
                out[0, b, r], out[1, b, r] = qe + qo, (qe - qo) * sz_sign[r]


# ---------------------------------------------------------------------------
# 6. Registry, Multi-Target Schedule Builders, and StageBundle Dispatch
# ---------------------------------------------------------------------------

_BP: dict[str, Any] = {"box_parallel": True}
_MP: dict[str, Any] = {"box_parallel": False}

# Canonical operator table: kind -> (base_kernel, par_loop, const_flags_dict).
_CANON_SPECS: dict[str, tuple[Any, str, dict[str, Any]]] = {
    "batched_matmul": (pareto_batched_matmul_kernel, "i", {"_acc": True}),
    "build_1d_gauss_mats": (pareto_build_1d_gauss_mats_kernel, "is_i", {}),
    "sog_parity_rot": (pareto_sog_parity_rot_kernel, "b", _BP),
    "sog_self_batch_x": (pareto_sog_parity_rot_kernel, "m", _MP),
    "sog_self_batch_yz": (pareto_sog_parity_rot_kernel, "m", _MP),
    "sog_coupled_dense": (pareto_sog_coupled_dense_kernel, "b", _BP),
    "sog_stage_dense": (pareto_sog_coupled_dense_kernel, "b", _BP),
    "sog_batch_dense_x": (pareto_sog_coupled_dense_kernel, "m", _MP),
    "sog_batch_dense_yz": (pareto_sog_coupled_dense_kernel, "m", _MP),
    "sog_coupled_lowrank": (pareto_sog_coupled_lowrank_kernel, "b", _BP),
    "sog_stage_lowrank": (pareto_sog_coupled_lowrank_kernel, "b", _BP),
    "sog_batch_lowrank_x": (pareto_sog_coupled_lowrank_kernel, "m", _MP),
    "sog_batch_lowrank_yz": (pareto_sog_coupled_lowrank_kernel, "m", _MP),
    "sog_accum_modes": (pareto_sog_accum_modes_kernel, "b", {}),
    "sog_cross_level": (pareto_sog_cross_level_kernel, "g", {}),
    "sh_m2p": (pareto_sh_m2p_kernel, "g", {"_yuk": True}),
    "sh_p2l": (pareto_sh_p2l_kernel, "g", {"_yuk": True}),
    "smooth_p2p": (pareto_smooth_p2p_kernel, "g", {"_yuk": True}),
    "dmk_axis0_contract_rot": (pareto_dmk_axis0_contract_rot_kernel, "b", {}),
    "dmk_p2pw_z": (pareto_dmk_pw_z_kernel, "b", {"forward": True}),
    "dmk_pw2p_z": (pareto_dmk_pw_z_kernel, "b", {"forward": False, "_acc": True}),
    "dmk_p2pw_axis": (pareto_dmk_pw_axis_kernel, "b", {"forward": True}),
    "dmk_pw2p_axis": (pareto_dmk_pw_axis_kernel, "b", {"forward": False}),
    "dmk_pw_shift_xy": (pareto_dmk_pw_shift_kernel, "b", {"is_z_axis": False}),
    "dmk_pw_shift_z_mul": (pareto_dmk_pw_shift_kernel, "b", {"is_z_axis": True}),
    "exp_wigner_rot": (pareto_exp_wigner_rot_kernel, "b", {"_acc": True}),
    "exp_m2e_cone": (pareto_exp_cone_proj_kernel, "b", {"forward": True}),
    "exp_e2l_cone": (
        pareto_exp_cone_proj_kernel, "b", {"forward": False, "_acc": True}
    ),
    "exp_e2e_csr": (pareto_exp_e2e_csr_kernel, "t", {}),
    "exp_rsr_collapse_step": (pareto_exp_rsr_step_kernel, "b", {"is_expand": False}),
    "exp_rsr_expand_step": (pareto_exp_rsr_step_kernel, "b", {"is_expand": True}),
}

_PARETO_KERNELS: dict[str, Any] = {
    k: _CANON_SPECS[k][0]
    for k in (
        "batched_matmul", "build_1d_gauss_mats", "sog_parity_rot",
        "sog_coupled_dense", "sog_coupled_lowrank", "sog_accum_modes",
        "sog_cross_level", "sh_m2p", "sh_p2l", "smooth_p2p",
        "dmk_axis0_contract_rot", "dmk_p2pw_z", "dmk_p2pw_axis",
        "dmk_pw_shift_xy", "exp_wigner_rot", "exp_m2e_cone", "exp_e2e_csr",
        "exp_rsr_collapse_step",
    )
}

_KIND_ALIASES: dict[str, str] = {
    **{
        f"{s}_{p}": s
        for s in (
            "sog_parity_rot", "sog_self_batch_x", "sog_self_batch_yz",
            "sog_stage_dense", "sog_batch_dense_x", "sog_batch_dense_yz",
            "sog_stage_lowrank", "sog_batch_lowrank_x", "sog_batch_lowrank_yz",
        )
        for p in ("even", "odd")
    },
    "dmk_axis0_octant_select_rot": "dmk_axis0_contract_rot",
    "dmk_pw_shift_x": "dmk_pw_shift_xy",
    "dmk_pw_shift_y": "dmk_pw_shift_xy",
}

_SHARED_COUPLED_TOPO: tuple[str, ...] = (
    "prev_idx", "prev_sc", "self_idx", "self_sc", "next_idx", "next_sc",
)


def _specialize_pareto_kernel(
    canon: str, dtype_str: str, *, accumulate: bool = False, is_yukawa: bool = False
) -> Any:
    """Specialize the base ``@kernel`` for canonical *canon* and dtype/flags."""
    if canon not in _CANON_SPECS:
        raise ValueError(f"Unknown Pareto kernel kind: {canon!r}")
    base, _par_loop, raw_flags = _CANON_SPECS[canon]
    kw: dict[str, Any] = {"T_p": np.dtype(dtype_str)}
    for k, v in raw_flags.items():
        if k == "_acc":
            kw["accumulate"] = bool(accumulate)
        elif k == "_yuk":
            kw["is_yukawa"] = bool(is_yukawa)
        else:
            kw[k] = v
    return base.specialize(**kw)


def _apply_pareto_transforms(
    sched: Schedule, canon: str, *, accumulate: bool = False
) -> Schedule:
    """Apply checked ``Schedule.batch`` and ``Schedule.scale_output`` transforms."""
    if canon in ("sog_parity_rot", "dmk_axis0_contract_rot") and accumulate:
        return sched.scale_output(accumulate=True)
    if canon == "sog_self_batch_x":
        return sched.batch(
            _n_m_p, axis_name="m", layout="leading", shared_arrays=("src",)
        )
    if canon == "sog_self_batch_yz":
        return sched.batch(_n_m_p, axis_name="m", layout="leading").scale_output(
            "weights", axis=0
        )
    if canon in ("sog_stage_dense", "sog_stage_lowrank"):
        return sched.scale_output(
            "weight_scale", axis="scalar", accumulate=bool(accumulate)
        )
    if canon in ("sog_batch_dense_x", "sog_batch_lowrank_x"):
        return sched.batch(
            _n_m_p, axis_name="m", layout="leading",
            shared_arrays=("src_all", *_SHARED_COUPLED_TOPO),
        )
    if canon in ("sog_batch_dense_yz", "sog_batch_lowrank_yz"):
        return sched.batch(
            _n_m_p,
            axis_name="m",
            layout="leading",
            shared_arrays=_SHARED_COUPLED_TOPO,
        ).scale_output("weights", axis=0)
    if canon == "dmk_pw_shift_z_mul":
        return sched.scale_output(
            "kft_slab", output="pw_out_re", axis=(1, 3)
        ).scale_output("kft_slab", output="pw_out_im", axis=(1, 3))
    return sched


def _apply_pareto_assumptions(
    sched: Schedule, kern: Any, canon: str, *, target: str = "c"
) -> Schedule:
    """Attach exact affine assumptions needed for ISL discharge and OpenCL."""
    cond: Any = None
    if canon in ("sh_m2p", "sh_p2l"):
        cond = (kern.ord1_p == kern.ord_p + 1) & (kern.ord_p >= 1)
    elif canon in ("dmk_pw_shift_xy", "dmk_pw_shift_z_mul"):
        cond = (
            (kern.n_shift_p == kern.n_post_p) & (kern.n_ax_p == 1)
            if canon == "dmk_pw_shift_z_mul"
            else (kern.n_shift_p == kern.n_ax_p)
        )
    elif canon in ("exp_rsr_collapse_step", "exp_rsr_expand_step"):
        cond = (
            (kern.n_in_p == 1) & (kern.n_out_p == 2)
            if canon == "exp_rsr_expand_step"
            else (kern.n_in_p == 2) & (kern.n_out_p == 1)
        )

    if target == "opencl":
        cl_cond: Any = None
        if canon == "build_1d_gauss_mats":
            cl_cond = kern.q_p <= 32
        elif canon.startswith("sog_") and canon not in (
            "sog_accum_modes", "sog_cross_level"
        ):
            cl_cond = (kern.qo_p <= 16) & (kern.par_p <= 1) & (kern.q2_p <= 1024)
            if "lowrank" in canon:
                cl_cond = cl_cond & (kern.rank_p <= 16)
        elif canon == "sog_cross_level":
            cl_cond = kern.q_p <= 24
        elif canon in ("sh_m2p", "sh_p2l"):
            cl_cond = (kern.ord_p <= 34) & (kern.n_sh_p <= 1225)
        elif canon == "dmk_axis0_contract_rot":
            cl_cond = (kern.n_out_p <= 32) & (kern.n_oth_p <= 1024)
        elif canon in ("dmk_p2pw_z", "dmk_pw2p_z"):
            cl_cond = kern.n_ph_p <= 16
        elif canon in ("dmk_p2pw_axis", "dmk_pw2p_axis"):
            cl_cond = (
                (kern.n_ph_p <= 16) & (kern.n_hf_p <= 32) & (kern.n_oth_p <= 1024)
            )
        elif canon in ("exp_m2e_cone", "exp_e2l_cone"):
            cl_cond = (kern.n_ch_p <= 64) & (kern.n_sh_p <= 1225)
        elif canon in ("exp_rsr_collapse_step", "exp_rsr_expand_step"):
            cl_cond = kern.n_sh_p <= 1225
        if cl_cond is not None:
            cond = cl_cond if cond is None else (cond & cl_cond)
    return sched.assume(cond) if cond is not None else sched


@lru_cache(maxsize=256)
def pareto_schedule(
    kind: str, dtype_str: str = "<f8", *, target: str = "c",
    accumulate: bool = False, is_yukawa: bool = False, parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` (c/opencl/wasm)."""
    canon = _KIND_ALIASES.get(kind, kind)
    kern = _specialize_pareto_kernel(
        canon, dtype_str, accumulate=accumulate, is_yukawa=is_yukawa
    )
    sched = _apply_pareto_assumptions(
        Schedule(kern, target=target), kern, canon, target=target
    )
    sched = _apply_pareto_transforms(sched, canon, accumulate=accumulate)
    par_name = _CANON_SPECS[canon][1]
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop(par_name))
        return sched.with_host_isa()
    if target == "opencl":
        return sched.on_groups(sched.loop(par_name), axis=0)
    return sched


# Dense direct-indexed FP64 runtime stages compiled in 1 cc call via StageBundle.
_PARETO_STAGE_BUNDLE_MAP: dict[tuple[str, bool], str] = {
    ("build_1d_gauss_mats", False): "pareto_build_1d_gauss_mats_f64",
    ("batched_matmul", False): "pareto_batched_matmul_w_f64",
    ("batched_matmul", True): "pareto_batched_matmul_a_f64",
    ("sog_parity_rot", False): "pareto_sog_parity_rot_w_f64",
    ("sog_parity_rot", True): "pareto_sog_parity_rot_a_f64",
    ("sog_self_batch_x", False): "pareto_sog_self_batch_x_f64",
    ("sog_self_batch_yz", False): "pareto_sog_self_batch_yz_f64",
    ("sog_accum_modes", False): "pareto_sog_accum_modes_f64",
    ("dmk_axis0_contract_rot", False): "pareto_dmk_axis0_contract_w_f64",
    ("dmk_axis0_contract_rot", True): "pareto_dmk_axis0_contract_a_f64",
    ("dmk_p2pw_z", False): "pareto_dmk_p2pw_z_f64",
    ("dmk_p2pw_axis", False): "pareto_dmk_p2pw_axis_f64",
    ("dmk_pw2p_axis", False): "pareto_dmk_pw2p_axis_f64",
    ("dmk_pw2p_z", False): "pareto_dmk_pw2p_z_w_f64",
    ("dmk_pw2p_z", True): "pareto_dmk_pw2p_z_a_f64",
    ("exp_wigner_rot", False): "pareto_exp_wigner_rot_w_f64",
    ("exp_wigner_rot", True): "pareto_exp_wigner_rot_a_f64",
}

_PARETO_AOT_LIB_CACHE: dict[str, Any] = {}
_PARETO_STAGE_BUNDLE_CACHE: list[Any] = []


def _pareto_aot_cache_dir() -> Path:
    """Return a private ``0o700`` cache directory for Pareto AOT libraries."""
    env = os.environ.get("VOLUMENTIAL_PARETO_AOT_CACHE") or os.environ.get(
        "VOLUMENTIAL_CACHE_DIR"
    )
    uid = os.getuid() if hasattr(os, "getuid") else 0
    root = (
        Path(env) / "pareto_aot"
        if env
        else Path(tempfile.gettempdir()) / f"volumential_pareto_aot_{uid}"
    )
    root.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(root, 0o700)
    return root


def _pareto_dense_f64_stages() -> dict[str, Schedule]:
    """Build the 17 dense FP64 schedules shared by AOT and StageBundle."""
    return {
        name: pareto_schedule(canon, "<f8", target="c", accumulate=acc)
        for (canon, acc), name in _PARETO_STAGE_BUNDLE_MAP.items()
    }


def _get_pareto_aot_lib() -> Any:
    """Load or build the cached SHA-256 Pareto FP64 ``AOTLibrary`` (1 cc call)."""
    import loopty

    h = hashlib.sha256(Path(__file__).read_bytes())
    h.update(getattr(loopty, "__version__", "0").encode("utf-8"))
    digest = h.hexdigest()[:16]
    if digest in _PARETO_AOT_LIB_CACHE:
        return _PARETO_AOT_LIB_CACHE[digest]

    from loopty.backends.aot import build_library

    from volumential._native.builder import atomic_build_and_load_aot_library

    lib_name = f"volumential_pareto_f64_{digest}"

    def _build_into(stage_dir: Path) -> Any:
        try:
            return build_library(
                _pareto_dense_f64_stages(), stage_dir, name=lib_name, target="c",
                openmp=True, opt_level=3, march_native=True, verify_readback=True,
                build_shared=True, build_static=False,
            )
        finally:
            pareto_schedule.cache_clear()

    lib = atomic_build_and_load_aot_library(
        _pareto_aot_cache_dir() / lib_name, lib_name, _build_into,
        auto_build=True, verify_sha256=True,
    )
    _PARETO_AOT_LIB_CACHE[digest] = lib
    return lib


def _get_pareto_stage_bundle() -> Any:
    """Compile or load the dense FP64 :class:`~loopty.StageBundle` (1 cc call)."""
    if _PARETO_STAGE_BUNDLE_CACHE:
        return _PARETO_STAGE_BUNDLE_CACHE[0]
    from volumential._runtime.native_c_backend import _with_volumential_cache_dir

    bundle = StageBundle(
        _pareto_dense_f64_stages(), name="volumential_pareto_dense_f64",
        openmp=True, opt_level=3, native=True, cache=True,
    )
    with _with_volumential_cache_dir():
        compiled = bundle.compile()
    pareto_schedule.cache_clear()
    _PARETO_STAGE_BUNDLE_CACHE.append(compiled)
    return compiled


@lru_cache(maxsize=256)
def native_c_pareto_kernel(
    kind: str, dtype_str: str = "<f8", *,
    accumulate: bool = False, is_yukawa: bool = False, parallel: bool = True,
) -> Any:
    """Compile or load one Native-C Pareto kernel (AOT-backed when dense)."""
    canon = _KIND_ALIASES.get(kind, kind)
    if dtype_str == "<f8" and not is_yukawa:
        stage_name = _PARETO_STAGE_BUNDLE_MAP.get((canon, bool(accumulate)))
        if stage_name is not None:
            try:
                fn = getattr(_get_pareto_aot_lib(), stage_name)
                if canon.startswith(("sog_parity_rot", "sog_self_batch")):
                    return lambda s, eb, ob, *r, _f=fn: _f(
                        s, eb, ob, *r, par_p=int(eb.shape[-1] - ob.shape[-1])
                    )
                return fn
            except Exception:
                pass

    from volumential._runtime.native_c_backend import compile_native_c_kernel

    kern = _specialize_pareto_kernel(
        canon, dtype_str, accumulate=accumulate, is_yukawa=is_yukawa
    )
    par_name = _CANON_SPECS[canon][1]

    def _sched(s: Schedule) -> Schedule:
        s = _apply_pareto_assumptions(s, kern, canon, target="c")
        s = _apply_pareto_transforms(s, canon, accumulate=accumulate)
        return (s.parallel(s.loop(par_name)) if parallel else s).with_host_isa()

    return compile_native_c_kernel(kern, _sched).auto_checking_once()


def build_pareto_aot_kernels(target: str = "c") -> dict[str, Schedule]:
    """Return dense LIR-AOT checked Loopty schedules for ``pareto_volume`` bundle."""
    eff_target = "c" if target in ("c", "native") else target
    return {
        f"{f64_name.removesuffix('_f64')}_{dt_tag}": pareto_schedule(
            canon, dt_str, target=eff_target, accumulate=acc
        )
        for dt_tag, dt_str in (("f32", "<f4"), ("f64", "<f8"))
        for (canon, acc), f64_name in _PARETO_STAGE_BUNDLE_MAP.items()
        if canon not in ("build_1d_gauss_mats", "exp_wigner_rot")
    }


__all__ = [
    "build_pareto_aot_kernels", "native_c_pareto_kernel",
    "pareto_batched_matmul_kernel", "pareto_build_1d_gauss_mats_kernel",
    "pareto_dmk_axis0_contract_rot_kernel", "pareto_dmk_pw_axis_kernel",
    "pareto_dmk_pw_shift_kernel", "pareto_dmk_pw_z_kernel",
    "pareto_exp_cone_proj_kernel", "pareto_exp_e2e_csr_kernel",
    "pareto_exp_rsr_step_kernel", "pareto_exp_wigner_rot_kernel",
    "pareto_schedule", "pareto_sh_m2p_kernel", "pareto_sh_p2l_kernel",
    "pareto_smooth_p2p_kernel",
    "pareto_sog_accum_modes_kernel", "pareto_sog_coupled_dense_kernel",
    "pareto_sog_coupled_lowrank_kernel", "pareto_sog_cross_level_kernel",
    "pareto_sog_parity_rot_kernel",
]
