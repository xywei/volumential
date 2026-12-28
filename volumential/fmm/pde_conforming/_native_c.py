# SPDX-License-Identifier: MIT
"""Loopty Native-C AVX-512 CPU execution engine for ``pde_conforming`` List 1.

Compiles and executes verified :mod:`loopty` ``@kernel`` definitions from
:mod:`volumential.fmm.pde_conforming.kernels` directly on host NumPy arrays via
:mod:`volumential._runtime.native_c_backend` (zero PoCL OpenCL launches,
zero ``cl_mem`` bounce during warm apply, OpenMP + AVX-512 SIMD).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Nat,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_max,
    reduce_sum,
    scratch,
)

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_schedule,
    keep_pool,
    packed,
    temporary_for,
    zero_array_native_c,
)
from volumential.fmm.pde_conforming.kernels import (
    _compact_index_array,
    pde_box_disp_mass,
    pde_compressed_list1_add_disp,
    pde_compressed_list1_csr,
    pde_extract_modes,
    pde_extract_modes_box_scale,
    pde_list1_svd_project,
    pde_list1_svd_reconstruct,
    pde_octant_butterfly_scatter,
    pde_orbit_list1_csr,
    pde_orbit_list1_flat,
    pde_orbit_list1_svd_project,
    pde_orbit_list1_svd_reconstruct,
    pde_parity_matvec,
    pde_parity_matvec_box_scale,
    pde_parity_matvec_out_scale,
    pde_stream_case_list1,
    pde_unpack_fp16_col_scaled,
)


def _is_complex(dt: np.dtype[Any]) -> bool:
    return bool(np.issubdtype(np.dtype(dt), np.complexfloating))


# {{{ Pure-Loopty register-tiled AVX-512 orbit GEMM kernels for Native-C


_n_act_c, _n_src_c, _n_tgt_c, _n_pairs_c, _n_g_c, _n_tboxes_c = dims(
    "n_act_c n_src_c n_tgt_c n_pairs_c n_g_c n_tboxes_c"
)
_T_val_c = DType("T_val_c")


@kernel
def pde_orbit_pack_src_c(
    src_l2: Arr[Fin[_n_act_c], Fin[_n_src_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    src_perm: Arr[Fin[_n_src_c], Fin[_n_src_c]],  # pyright: ignore[reportInvalidTypeForm]
    src_sgn: Arr[Fin[_n_src_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    sbox_idx: Arr[Fin[_n_pairs_c], Fin[_n_act_c]],  # pyright: ignore[reportInvalidTypeForm]
    scale: Arr[Fin[_n_pairs_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    x_packed: Arr[Fin[_n_pairs_c], Fin[_n_src_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
):
    """Gather, permute, and sign-scale source modes into contiguous panel."""
    for p in x_packed.dom:
        sc = scale[p]
        sb = sbox_idx[p]
        for m in x_packed.dom[p]:
            x_packed[p, m] = (sc * src_sgn[m]) * src_l2[sb, src_perm[m]]


@kernel
def pde_orbit_gemm_scatter_c(
    n_gh: Nat,  # pyright: ignore[reportInvalidTypeForm]
    x_packed: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_src_c], _T_val_c],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    t_orb: Arr[Fin[_n_src_c], Fin[_n_tgt_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    tgt_sgn: Arr[Fin[_n_tgt_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    tbox_idx: Arr[Fin[_n_g_c], Fin[tile_b], Distinct[Fin[_n_tboxes_c]]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    u_h: Arr[Fin[_n_tboxes_c], Fin[_n_tgt_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    *,
    tile_b: Const[int] = 6,  # pyright: ignore[reportInvalidTypeForm]
    tile_h: Const[int] = 16,  # pyright: ignore[reportInvalidTypeForm]
):
    """Register-tiled AVX-512 orbit GEMM + sign-scaled target scatter."""
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * tile_h + tile_h <= _n_tgt_c:
                acc = scratch((tile_b, tile_h), dtype=_T_val_c)
                for bi0 in acc.dom:
                    for lh0 in acc.dom[bi0]:
                        acc[bi0, lh0] = 0.0
                for m in t_orb.dom:
                    for bi in acc.dom:
                        xv = x_packed[g, bi, m]
                        for lh in acc.dom[bi]:
                            acc[bi, lh] += xv * t_orb[m, gh * tile_h + lh]
                for bi_o in acc.dom:
                    tb_i = tbox_idx[g, bi_o]
                    for lh_o in acc.dom[bi_o]:
                        u_h[tb_i, gh * tile_h + lh_o] += (
                            tgt_sgn[gh * tile_h + lh_o] * acc[bi_o, lh_o]
                        )


@kernel
def pde_orbit_gemm_scatter_tail_c(
    n_h: Nat,  # pyright: ignore[reportInvalidTypeForm]
    h_offset: Nat,  # pyright: ignore[reportInvalidTypeForm]
    x_packed: Arr[Fin[_n_pairs_c], Fin[_n_src_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    t_orb: Arr[Fin[_n_src_c], Fin[_n_tgt_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    tgt_sgn: Arr[Fin[_n_tgt_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
    tbox_idx: Arr[Fin[_n_pairs_c], Distinct[Fin[_n_tboxes_c]]],  # pyright: ignore[reportInvalidTypeForm]
    u_h: Arr[Fin[_n_tboxes_c], Fin[_n_tgt_c], _T_val_c],  # pyright: ignore[reportInvalidTypeForm]
):
    """Remainder-column / remainder-row orbit GEMM + sign-scaled scatter."""
    for p in tbox_idx.dom:
        for h in Fin[n_h]:
            if h_offset >= 0 and h_offset + h < _n_tgt_c:
                u_h[tbox_idx[p], h_offset + h] += reduce_sum(
                    (x_packed[p, m] * t_orb[m, h_offset + h]) * tgt_sgn[h_offset + h]
                    for m in t_orb.dom
                )


#: L1 stack scratch buckets for fused parity-block GEMM input columns ``K_max``.
_PARITY_FUSED_K_BUCKETS: tuple[int, ...] = (64, 160, 320, 640)


def _select_parity_k_cap(k_max: int) -> int | None:
    """Return the smallest L1 scratch bucket covering *k_max*."""
    need = int(k_max)
    for cap in _PARITY_FUSED_K_BUCKETS:
        if need <= cap:
            return cap
    return None


(
    _n_x_pb,
    _n_in_pb,
    _n_b_pb,
    _n_g_pb,
    _n_blks_pb,
    _n_k_pb,
    _n_r_pb,
    _n_out_pb,
    _n_ob_pb,
    _n_z_pb,
) = dims(
    "n_x_pb n_in_pb n_b_pb n_g_pb n_blks_pb n_k_pb n_r_pb n_out_pb n_ob_pb n_z_pb"
)
_T_pb = DType("T_pb")


@kernel
def pde_parity_fused_gemm_c(
    n_gr: Nat,  # pyright: ignore[reportInvalidTypeForm]
    x: Arr[Fin[_n_x_pb], Fin[_n_in_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    src_idx: Arr[Fin[_n_g_pb], Fin[tile_b], Fin[_n_x_pb]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    dst_idx: Arr[Fin[_n_g_pb], Fin[tile_b], Distinct[Fin[_n_ob_pb]]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    blk_col_idx: Arr[Fin[_n_blks_pb], Fin[_n_k_pb], Fin[_n_in_pb]],  # pyright: ignore[reportInvalidTypeForm]
    blk_mat_t: Arr[Fin[_n_blks_pb], Fin[_n_k_pb], Fin[_n_r_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    blk_row_idx: Arr[Fin[_n_blks_pb], Fin[_n_r_pb], Fin[_n_out_pb]],  # pyright: ignore[reportInvalidTypeForm]
    blk_r_len: Arr[Fin[_n_blks_pb], Fin[_n_r_pb + 1]],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_n_ob_pb], Fin[_n_out_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    *,
    tile_b: Const[int] = 6,  # pyright: ignore[reportInvalidTypeForm]
    tile_r: Const[int] = 8,  # pyright: ignore[reportInvalidTypeForm]
    max_k: Const[int] = 64,  # pyright: ignore[reportInvalidTypeForm]
    accumulate: Const[bool] = False,  # pyright: ignore[reportInvalidTypeForm]
):
    """Single-call L1-packed register-tiled parity-block GEMM + scatter."""
    for g in dst_idx.dom:
        if _n_k_pb <= max_k:
            x_blk = scratch((tile_b, max_k), dtype=_T_pb)
            for blk in blk_mat_t.dom:
                for bi_l in dst_idx.dom[g]:
                    sb = src_idx[g, bi_l]
                    for k_l in blk_col_idx.dom[blk]:
                        x_blk[bi_l, k_l] = x[sb, blk_col_idx[blk, k_l]]
                r_lim = blk_r_len[blk]
                for gr in Fin[n_gr]:
                    if gr * tile_r + tile_r <= _n_r_pb:
                        acc = scratch((tile_b, tile_r), dtype=_T_pb)
                        for bi0 in acc.dom:
                            for lr0 in acc.dom[bi0]:
                                acc[bi0, lr0] = 0.0
                        for k in blk_mat_t.dom[blk]:
                            for bi in acc.dom:
                                xv = let(x_blk[bi, k])
                                for lr in acc.dom[bi]:
                                    acc[bi, lr] += xv * blk_mat_t[
                                        blk, k, gr * tile_r + lr
                                    ]
                        for bi_o in acc.dom:
                            db = dst_idx[g, bi_o]
                            for lr_o in acc.dom[bi_o]:
                                if gr * tile_r + lr_o < r_lim:
                                    rr = blk_row_idx[blk, gr * tile_r + lr_o]
                                    if accumulate:
                                        out[db, rr] += acc[bi_o, lr_o]
                                    else:
                                        out[db, rr] = acc[bi_o, lr_o]


@kernel
def pde_parity_fused_gemm_box_scale_c(
    n_gr: Nat,  # pyright: ignore[reportInvalidTypeForm]
    x: Arr[Fin[_n_x_pb], Fin[_n_in_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    src_idx: Arr[Fin[_n_g_pb], Fin[tile_b], Fin[_n_x_pb]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    dst_idx: Arr[Fin[_n_g_pb], Fin[tile_b], Distinct[Fin[_n_ob_pb]]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    box_scale: Arr[Fin[_n_g_pb], Fin[tile_b], _T_pb],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    blk_col_idx: Arr[Fin[_n_blks_pb], Fin[_n_k_pb], Fin[_n_in_pb]],  # pyright: ignore[reportInvalidTypeForm]
    blk_mat_t: Arr[Fin[_n_blks_pb], Fin[_n_k_pb], Fin[_n_r_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    blk_row_idx: Arr[Fin[_n_blks_pb], Fin[_n_r_pb], Fin[_n_out_pb]],  # pyright: ignore[reportInvalidTypeForm]
    blk_r_len: Arr[Fin[_n_blks_pb], Fin[_n_r_pb + 1]],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_n_ob_pb], Fin[_n_out_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    *,
    tile_b: Const[int] = 6,  # pyright: ignore[reportInvalidTypeForm]
    tile_r: Const[int] = 8,  # pyright: ignore[reportInvalidTypeForm]
    max_k: Const[int] = 64,  # pyright: ignore[reportInvalidTypeForm]
):
    """Single-call L1-packed parity-block GEMM with per-box input scaling."""
    for g in dst_idx.dom:
        if _n_k_pb <= max_k:
            x_blk = scratch((tile_b, max_k), dtype=_T_pb)
            for blk in blk_mat_t.dom:
                for bi_l in dst_idx.dom[g]:
                    sb = src_idx[g, bi_l]
                    bs = let(box_scale[g, bi_l])
                    for k_l in blk_col_idx.dom[blk]:
                        x_blk[bi_l, k_l] = bs * x[sb, blk_col_idx[blk, k_l]]
                r_lim = blk_r_len[blk]
                for gr in Fin[n_gr]:
                    if gr * tile_r + tile_r <= _n_r_pb:
                        acc = scratch((tile_b, tile_r), dtype=_T_pb)
                        for bi0 in acc.dom:
                            for lr0 in acc.dom[bi0]:
                                acc[bi0, lr0] = 0.0
                        for k in blk_mat_t.dom[blk]:
                            for bi in acc.dom:
                                xv = let(x_blk[bi, k])
                                for lr in acc.dom[bi]:
                                    acc[bi, lr] += xv * blk_mat_t[
                                        blk, k, gr * tile_r + lr
                                    ]
                        for bi_o in acc.dom:
                            db = dst_idx[g, bi_o]
                            for lr_o in acc.dom[bi_o]:
                                if gr * tile_r + lr_o < r_lim:
                                    rr = blk_row_idx[blk, gr * tile_r + lr_o]
                                    out[db, rr] = acc[bi_o, lr_o]


@kernel
def pde_parity_fused_gemm_out_scale_c(
    n_gr: Nat,  # pyright: ignore[reportInvalidTypeForm]
    x: Arr[Fin[_n_x_pb], Fin[_n_in_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    src_idx: Arr[Fin[_n_g_pb], Fin[tile_b], Fin[_n_x_pb]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    dst_idx: Arr[Fin[_n_g_pb], Fin[tile_b], Distinct[Fin[_n_ob_pb]]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm,reportUndefinedVariable]
    out_scale: Arr[Fin[_n_out_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    blk_col_idx: Arr[Fin[_n_blks_pb], Fin[_n_k_pb], Fin[_n_in_pb]],  # pyright: ignore[reportInvalidTypeForm]
    blk_mat_t: Arr[Fin[_n_blks_pb], Fin[_n_k_pb], Fin[_n_r_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    blk_row_idx: Arr[Fin[_n_blks_pb], Fin[_n_r_pb], Fin[_n_out_pb]],  # pyright: ignore[reportInvalidTypeForm]
    blk_r_len: Arr[Fin[_n_blks_pb], Fin[_n_r_pb + 1]],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_n_ob_pb], Fin[_n_out_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
    *,
    tile_b: Const[int] = 6,  # pyright: ignore[reportInvalidTypeForm]
    tile_r: Const[int] = 8,  # pyright: ignore[reportInvalidTypeForm]
    max_k: Const[int] = 64,  # pyright: ignore[reportInvalidTypeForm]
    accumulate: Const[bool] = False,  # pyright: ignore[reportInvalidTypeForm]
):
    """Single-call L1-packed parity-block GEMM with per-output-row scaling."""
    for g in dst_idx.dom:
        if _n_k_pb <= max_k:
            x_blk = scratch((tile_b, max_k), dtype=_T_pb)
            for blk in blk_mat_t.dom:
                for bi_l in dst_idx.dom[g]:
                    sb = src_idx[g, bi_l]
                    for k_l in blk_col_idx.dom[blk]:
                        x_blk[bi_l, k_l] = x[sb, blk_col_idx[blk, k_l]]
                r_lim = blk_r_len[blk]
                for gr in Fin[n_gr]:
                    if gr * tile_r + tile_r <= _n_r_pb:
                        acc = scratch((tile_b, tile_r), dtype=_T_pb)
                        for bi0 in acc.dom:
                            for lr0 in acc.dom[bi0]:
                                acc[bi0, lr0] = 0.0
                        for k in blk_mat_t.dom[blk]:
                            for bi in acc.dom:
                                xv = let(x_blk[bi, k])
                                for lr in acc.dom[bi]:
                                    acc[bi, lr] += xv * blk_mat_t[
                                        blk, k, gr * tile_r + lr
                                    ]
                        for bi_o in acc.dom:
                            db = dst_idx[g, bi_o]
                            for lr_o in acc.dom[bi_o]:
                                if gr * tile_r + lr_o < r_lim:
                                    rr = blk_row_idx[blk, gr * tile_r + lr_o]
                                    if accumulate:
                                        out[db, rr] += (
                                            out_scale[rr] * acc[bi_o, lr_o]
                                        )
                                    else:
                                        out[db, rr] = (
                                            out_scale[rr] * acc[bi_o, lr_o]
                                        )


@kernel
def pde_parity_zero_rows_c(
    dst_idx: Arr[Fin[_n_b_pb], Distinct[Fin[_n_ob_pb]]],  # pyright: ignore[reportInvalidTypeForm]
    zero_rows: Arr[Fin[_n_z_pb], Distinct[Fin[_n_out_pb]]],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_n_ob_pb], Fin[_n_out_pb], _T_pb],  # pyright: ignore[reportInvalidTypeForm]
):
    """Zero structurally empty rows of a parity-blocked matrix on ``dst_idx``."""
    for b in dst_idx.dom:
        db = dst_idx[b]
        for z in zero_rows.dom:
            out[db, zero_rows[z]] = 0.0


@lru_cache(maxsize=64)
def _parity_fused_gemm_c_knl(
    val_dt_str: str,
    tile_b: int,
    tile_r: int,
    max_k: int,
    *,
    mode: str,
    accumulate: bool,
) -> NativeCKernel:
    """Return compiled single-call L1-packed parity-block GEMM kernel."""
    dt = np.dtype(val_dt_str)
    if mode == "box_scale":
        k = pde_parity_fused_gemm_box_scale_c.specialize(
            T_pb=dt,
            tile_b=int(tile_b),
            tile_r=int(tile_r),
            max_k=int(max_k),
        )
    elif mode == "out_scale":
        k = pde_parity_fused_gemm_out_scale_c.specialize(
            T_pb=dt,
            tile_b=int(tile_b),
            tile_r=int(tile_r),
            max_k=int(max_k),
            accumulate=bool(accumulate),
        )
    else:
        k = pde_parity_fused_gemm_c.specialize(
            T_pb=dt,
            tile_b=int(tile_b),
            tile_r=int(tile_r),
            max_k=int(max_k),
            accumulate=bool(accumulate),
        )
    sched = Schedule(k, target="c").parallel(k.g).unroll(k.bi).simd(k.lr)
    return compile_native_c_schedule(sched.with_host_isa())


@lru_cache(maxsize=4)
def _parity_zero_rows_c_knl(val_dt_str: str) -> NativeCKernel:
    """Return compiled kernel that zeroes structurally empty output rows."""
    k = pde_parity_zero_rows_c.specialize(T_pb=np.dtype(val_dt_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


_n_act_v, _n_pts_v, n_q = dims("n_act_v n_pts_v n_q")
_T_val_v = DType("T_val_v")


@kernel
def pde_verify_canonical_weights_by_box(
    n_q: Nat,
    src_w: Arr[Fin[_n_pts_v], _T_val_v],
    src_f: Arr[Fin[_n_pts_v], _T_val_v],
    box_gidx: Arr[Fin[_n_act_v], Fin[n_q], Fin[_n_pts_v]],
    inv_w_unit: Arr[Fin[n_q], Real],
    inv_box_vol: Arr[Fin[_n_act_v], Real],
    diff_max: Arr[Fin[_n_act_v], Real],
    diff_sum: Arr[Fin[_n_act_v], Real],
    ref_max: Arr[Fin[_n_act_v], Real],
):
    """Compare unweighted ``src_w`` with ``src_f`` box by box.

    The sum is there because a maximum may pass over a NaN.
    """
    for b in diff_max.dom:
        if n_q > 0:
            diff_max[b] = reduce_max(
                abs(
                    src_w[box_gidx[b, t]] * (inv_box_vol[b] * inv_w_unit[t])
                    - src_f[box_gidx[b, t]]
                )
                for t in Fin[n_q]
            )
            diff_sum[b] = reduce_sum(
                abs(
                    src_w[box_gidx[b, t]] * (inv_box_vol[b] * inv_w_unit[t])
                    - src_f[box_gidx[b, t]]
                )
                for t in Fin[n_q]
            )
            ref_max[b] = reduce_max(abs(src_f[box_gidx[b, t]]) for t in Fin[n_q])


@lru_cache(maxsize=4)
def _verify_weights_knl(val_dt_str: str) -> NativeCKernel:
    k = pde_verify_canonical_weights_by_box.specialize(T_val_v=np.dtype(val_dt_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=16)
def _orbit_pack_src_c_knl(val_dt_str: str) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_orbit_pack_src_c.specialize(T_val_c=dt)
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.x_packed.p).with_host_isa()
    )


@lru_cache(maxsize=16)
def _orbit_gemm_scatter_c_knl(
    val_dt_str: str, tile_b: int, tile_h: int
) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_orbit_gemm_scatter_c.specialize(
        T_val_c=dt, tile_b=int(tile_b), tile_h=int(tile_h)
    )
    sched = Schedule(k, target="c").parallel(k.g)
    if not _is_complex(dt):
        sched = sched.unroll(k.bi).simd(k.lh)
    return compile_native_c_schedule(sched.with_host_isa())


@lru_cache(maxsize=16)
def _orbit_gemm_scatter_tail_c_knl(val_dt_str: str) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_orbit_gemm_scatter_tail_c.specialize(T_val_c=dt)
    sched = Schedule(k, target="c").parallel(k.p)
    return compile_native_c_schedule(sched.with_host_isa())


def _build_parity_sign_lut(par: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    """Precompute ``(8, n)`` reflection sign table ``(-1)**popcount(bc & par)``."""
    bc = np.arange(8, dtype=np.uint8)[:, None]
    bits = bc & (par[None, :] & np.uint8(7))
    odd = (bits ^ (bits >> np.uint8(1)) ^ (bits >> np.uint8(2))) & np.uint8(1)
    signs = np.where(odd == 0, 1.0, -1.0)
    return np.ascontiguousarray(signs, dtype=dtype)


# }}}


# {{{ Cached Native-C compiled schedules for pde_conforming kernels


@lru_cache(maxsize=16)
def _orbit_list1_csr_knl(val_dt_str: str) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_orbit_list1_csr.specialize(T_val=dt)
    sched = Schedule(k, target="c").expand_reduction(k.u_H).parallel(k.ti)
    if not _is_complex(dt):
        sched = sched.simd(k.h)
    return compile_native_c_schedule(sched.with_host_isa())


@lru_cache(maxsize=16)
def _orbit_list1_flat_knl(val_dt_str: str) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_orbit_list1_flat.specialize(T_val=dt)
    sched = Schedule(k, target="c").expand_reduction(k.u_H).parallel(k.b)
    if not _is_complex(dt):
        sched = sched.simd(k.h)
    return compile_native_c_schedule(sched.with_host_isa())


@lru_cache(maxsize=16)
def _orbit_list1_svd_project_knl(val_dt_str: str, tile_b: int) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_orbit_list1_svd_project.specialize(T_val=dt, tile_b=int(tile_b))
    sched = Schedule(k, target="c").parallel(k.g).with_host_isa()
    return compile_native_c_schedule(sched)


@lru_cache(maxsize=16)
def _orbit_list1_svd_reconstruct_knl(val_dt_str: str, tile_b: int) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_orbit_list1_svd_reconstruct.specialize(T_val=dt, tile_b=int(tile_b))
    sched = Schedule(k, target="c").parallel(k.g).with_host_isa()
    return compile_native_c_schedule(sched)


@lru_cache(maxsize=8)
def _unpack_fp16_col_scaled_knl() -> NativeCKernel:
    k = pde_unpack_fp16_col_scaled
    sched = Schedule(k, target="c").parallel(k.m).simd(k.h).with_host_isa()
    return compile_native_c_schedule(sched)


@lru_cache(maxsize=16)
def _compressed_list1_csr_knl(val_dt_str: str) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_compressed_list1_csr.specialize(T_val=dt)
    sched = Schedule(k, target="c").expand_reduction(k.u_H).parallel(k.ti)
    if not _is_complex(dt):
        sched = sched.simd(k.h)
    return compile_native_c_schedule(sched.with_host_isa())


@lru_cache(maxsize=16)
def _stream_case_list1_knl(val_dt_str: str) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_stream_case_list1.specialize(T_val=dt)
    sched = Schedule(k, target="c").expand_reduction(k.u_H).parallel(k.b)
    if not _is_complex(dt):
        sched = sched.simd(k.h)
    return compile_native_c_schedule(sched.with_host_isa())


@lru_cache(maxsize=16)
def _list1_svd_project_knl(val_dt_str: str, tile_b: int) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_list1_svd_project.specialize(T_val=dt, tile_b=int(tile_b))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.g).with_host_isa()
    )


@lru_cache(maxsize=16)
def _list1_svd_reconstruct_knl(val_dt_str: str, tile_b: int) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = pde_list1_svd_reconstruct.specialize(T_val=dt, tile_b=int(tile_b))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.g).with_host_isa()
    )


@lru_cache(maxsize=32)
def _parity_matvec_knl(
    val_dt_str: str,
    out_dt_str: str,
    *,
    mode: str,
    accumulate: bool,
) -> NativeCKernel:
    v_dt = np.dtype(val_dt_str)
    o_dt = np.dtype(out_dt_str)
    if mode == "box_scale":
        k = pde_parity_matvec_box_scale.specialize(T_val=v_dt, T_out=o_dt)
    elif mode == "out_scale":
        k = pde_parity_matvec_out_scale.specialize(
            T_val=v_dt, T_out=o_dt, accumulate=bool(accumulate)
        )
    else:
        k = pde_parity_matvec.specialize(
            T_val=v_dt, T_out=o_dt, accumulate=bool(accumulate)
        )
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=16)
def _octant_butterfly_knl(
    val_dt_str: str, out_dt_str: str, accumulate: bool
) -> NativeCKernel:
    k = pde_octant_butterfly_scatter.specialize(
        T_val=np.dtype(val_dt_str),
        T_out=np.dtype(out_dt_str),
        accumulate=bool(accumulate),
    )
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=8)
def _box_disp_mass_knl(val_dt_str: str) -> NativeCKernel:
    k = pde_box_disp_mass.specialize(T_val=np.dtype(val_dt_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=8)
def _add_disp_knl(val_dt_str: str) -> NativeCKernel:
    k = pde_compressed_list1_add_disp.specialize(T_val=np.dtype(val_dt_str))
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.ti).with_host_isa()
    )


@lru_cache(maxsize=16)
def _extract_modes_knl(val_dt_str: str, with_box_scale: bool) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    if with_box_scale:
        k = pde_extract_modes_box_scale.specialize(T_val=dt)
    else:
        k = pde_extract_modes.specialize(T_val=dt)
    return compile_native_c_schedule(
        Schedule(k, target="c").parallel(k.out.b).with_host_isa()
    )


# }}}


# {{{ Host-resident mirrors for static orbit tables & parity matrices


@dataclass(frozen=True)
class _ParityFusedPackHost:
    """Fused padded multi-block packing of a parity-blocked CSR matrix."""

    blk_col_idx: np.ndarray
    blk_mat_t: np.ndarray
    blk_row_idx: np.ndarray
    blk_r_len: np.ndarray
    n_gr: int
    tile_r: int
    k_cap: int


@dataclass(frozen=True)
class _ParityMatHost:
    """Host NumPy mirror of :class:`_ParitySparseMatrixDev`."""

    n_out: int
    n_in: int
    mat_vals: np.ndarray
    row_starts: np.ndarray
    col_idx: np.ndarray
    fused_pack: _ParityFusedPackHost | None = None
    zero_rows: np.ndarray | None = None


def _extract_parity_fused_pack(
    n_out: int,
    n_in: int,
    mat_vals: np.ndarray,
    row_starts: np.ndarray,
    col_idx: np.ndarray,
) -> tuple[_ParityFusedPackHost | None, np.ndarray | None]:
    """Decompose a real CSR parity matrix into one padded fused GEMM tensor."""
    val_dt = np.dtype(mat_vals.dtype)
    n_nnz = int(mat_vals.size)
    if (
        val_dt not in (np.dtype(np.float32), np.dtype(np.float64))
        or n_nnz < 512
        or n_out <= 0
        or n_in <= 0
    ):
        return None, None

    n_nodes = n_out + n_in
    parent = list(range(n_nodes))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    zero_rows_list: list[int] = []
    active_rows: list[int] = []
    used_cols: set[int] = set()
    for r in range(n_out):
        p0 = int(row_starts[r])
        p1 = int(row_starts[r + 1])
        if p0 == p1:
            zero_rows_list.append(r)
            continue
        active_rows.append(r)
        rr = find(r)
        for p in range(p0, p1):
            c = int(col_idx[p])
            used_cols.add(c)
            rc = find(n_out + c)
            if rc != rr:
                parent[rc] = rr

    if not active_rows:
        return None, None

    comp_rows: dict[int, list[int]] = {}
    comp_cols: dict[int, list[int]] = {}
    for r in active_rows:
        comp_rows.setdefault(find(r), []).append(r)
    for c in sorted(used_cols):
        comp_cols.setdefault(find(n_out + c), []).append(c)

    roots = [
        root
        for root in sorted(comp_rows)
        if comp_rows[root] and comp_cols.get(root)
    ]
    if not roots:
        return None, None

    tile_r = 16 if val_dt == np.dtype(np.float32) else 8
    k_max = max(len(comp_cols[root]) for root in roots)
    r_max = max(len(comp_rows[root]) for root in roots)
    k_cap = _select_parity_k_cap(k_max)
    if k_cap is None:
        return None, None
    n_gr = (r_max + tile_r - 1) // tile_r
    r_pad = n_gr * tile_r
    n_blks = len(roots)
    if n_blks * k_max * r_pad > int(3.0 * n_nnz):
        return None, None

    blk_col_idx = np.zeros((n_blks, k_max), dtype=np.int32)
    blk_mat_t = np.zeros((n_blks, k_max, r_pad), dtype=val_dt)
    blk_row_idx = np.zeros((n_blks, r_pad), dtype=np.int32)
    blk_r_len = np.zeros((n_blks,), dtype=np.int32)
    for bi_b, root in enumerate(roots):
        rows_g = comp_rows[root]
        cols_g = comp_cols[root]
        blk_r_len[bi_b] = len(rows_g)
        blk_col_idx[bi_b, : len(cols_g)] = cols_g
        blk_row_idx[bi_b, : len(rows_g)] = rows_g
        col_pos = {c: idx for idx, c in enumerate(cols_g)}
        for lr, r in enumerate(rows_g):
            p0 = int(row_starts[r])
            p1 = int(row_starts[r + 1])
            for p in range(p0, p1):
                blk_mat_t[bi_b, col_pos[int(col_idx[p])], lr] = mat_vals[p]

    pack = _ParityFusedPackHost(
        blk_col_idx=np.ascontiguousarray(blk_col_idx, dtype=np.int32),
        blk_mat_t=np.ascontiguousarray(blk_mat_t, dtype=val_dt),
        blk_row_idx=np.ascontiguousarray(blk_row_idx, dtype=np.int32),
        blk_r_len=np.ascontiguousarray(blk_r_len, dtype=np.int32),
        n_gr=n_gr,
        tile_r=tile_r,
        k_cap=k_cap,
    )
    zero_rows = (
        np.asarray(zero_rows_list, dtype=np.int32) if zero_rows_list else None
    )
    return pack, zero_rows


def _mirror_parity_mat(queue: Any, pmat: Any) -> _ParityMatHost:
    """Mirror a device parity-blocked CSR matrix to host NumPy with fused blocks."""
    cached = getattr(pmat, "_native_c_host", None)
    if cached is not None:
        return cached
    n_out = int(pmat.n_out)
    n_in = int(pmat.n_in)
    mat_vals = np.ascontiguousarray(to_host(queue, pmat.mat_vals_dev))
    row_starts = np.ascontiguousarray(
        to_host(queue, pmat.row_starts_dev), dtype=np.int32
    )
    col_idx = np.ascontiguousarray(
        to_host(queue, pmat.col_idx_dev), dtype=np.int32
    )
    fused_pack, zero_rows = _extract_parity_fused_pack(
        n_out, n_in, mat_vals, row_starts, col_idx
    )
    host = _ParityMatHost(
        n_out=n_out,
        n_in=n_in,
        mat_vals=mat_vals,
        row_starts=row_starts,
        col_idx=col_idx,
        fused_pack=fused_pack,
        zero_rows=zero_rows,
    )
    with contextlib.suppress(Exception):
        object.__setattr__(pmat, "_native_c_host", host)
    return host


@dataclass(frozen=True)
class _OrbitCSRGroupHost:
    """Host NumPy mirror of :class:`PDEList1OrbitCSRGroup`."""

    tgt_transform_id: int
    perm_idx: int
    n_pairs: int
    csr_starts: np.ndarray
    pair_sbox: np.ndarray
    pair_oid: np.ndarray
    pair_bcode: np.ndarray
    pair_scale: np.ndarray


@dataclass(frozen=True)
class _OrbitStepHost:
    """Host NumPy mirror of :class:`PDEList1OrbitStep`."""

    orbit_id: int
    b_code: np.uint8
    perm_idx: int
    n_pairs: int
    tbox_idx: np.ndarray
    sbox_idx: np.ndarray
    scale: np.ndarray
    tiled_tbox_idx: np.ndarray | None
    tiled_sbox_idx: np.ndarray | None
    tiled_scale: np.ndarray | None


class _OrbitTablesHostMirror:
    """Cached host NumPy mirror of static canonical orbit tables."""

    def __init__(self, queue: Any, orbit_tables: Any) -> None:
        self.src_par = np.ascontiguousarray(
            to_host(queue, orbit_tables.src_mode_parity_dev), dtype=np.uint8
        )
        self.tgt_par = np.ascontiguousarray(
            to_host(queue, orbit_tables.tgt_mode_parity_dev), dtype=np.uint8
        )
        src_gather = np.ascontiguousarray(
            to_host(queue, orbit_tables.src_perm_gather_dev), dtype=np.int32
        )
        self.src_perm_rows = tuple(
            np.ascontiguousarray(src_gather[i], dtype=np.int32)
            for i in range(int(src_gather.shape[0]))
        )
        self.uses_svd = bool(orbit_tables.uses_svd)
        self.uses_fp16 = bool(orbit_tables.uses_fp16)

        t_packed = getattr(orbit_tables, "T_orbits_packed_dev", None)
        self.T_orbits_packed = (
            np.ascontiguousarray(to_host(queue, t_packed))
            if t_packed is not None
            else None
        )
        self.T_orbits: dict[int, np.ndarray] | None = (
            {
                int(oid): np.ascontiguousarray(to_host(queue, arr))
                for oid, arr in orbit_tables.T_orbits_dev.items()
            }
            if orbit_tables.T_orbits_dev is not None
            else None
        )
        self.fp16_bits: dict[int, np.ndarray] | None = (
            {
                int(oid): np.ascontiguousarray(to_host(queue, arr), dtype=np.uint16)
                for oid, arr in orbit_tables.T_orbits_fp16_bits_dev.items()
            }
            if orbit_tables.T_orbits_fp16_bits_dev is not None
            else None
        )
        self.fp16_scales: dict[int, np.ndarray] | None = (
            {
                int(oid): np.ascontiguousarray(to_host(queue, arr), dtype=np.float32)
                for oid, arr in orbit_tables.T_orbits_fp16_scales_dev.items()
            }
            if orbit_tables.T_orbits_fp16_scales_dev is not None
            else None
        )
        self.svd_ranks: dict[int, int] = dict(orbit_tables.svd_orbit_ranks or {})
        self.svd_orbs: dict[int, tuple[np.ndarray, np.ndarray]] | None = (
            {
                int(oid): (
                    np.ascontiguousarray(to_host(queue, uv[0])),
                    np.ascontiguousarray(to_host(queue, uv[1])),
                )
                for oid, uv in orbit_tables.svd_orbits_dev.items()
            }
            if orbit_tables.svd_orbits_dev is not None
            else None
        )
        raw_tperm = orbit_tables.tgt_perm_mats_dev
        tperm_items = (
            raw_tperm.items()
            if isinstance(raw_tperm, dict)
            else enumerate(raw_tperm)
        )
        self.tgt_perm_mats: dict[int, _ParityMatHost | None] = {
            int(tf_id): (None if pmat is None else _mirror_parity_mat(queue, pmat))
            for tf_id, pmat in tperm_items
        }
        self._src_sgn_lut_by_dt: dict[str, np.ndarray] = {}
        self._tgt_sgn_lut_by_dt: dict[str, np.ndarray] = {}

    def get_sign_luts(self, dtype: np.dtype[Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(src_sgn_lut, tgt_sgn_lut)`` of shape ``(8, n)``."""
        key = np.dtype(dtype).str
        src_lut = self._src_sgn_lut_by_dt.get(key)
        tgt_lut = self._tgt_sgn_lut_by_dt.get(key)
        if src_lut is None or tgt_lut is None:
            src_lut = _build_parity_sign_lut(self.src_par, np.dtype(dtype))
            tgt_lut = _build_parity_sign_lut(self.tgt_par, np.dtype(dtype))
            self._src_sgn_lut_by_dt[key] = src_lut
            self._tgt_sgn_lut_by_dt[key] = tgt_lut
        return src_lut, tgt_lut


class _OrbitPlanHostMirror:
    """Cached host NumPy mirror of static :class:`PDEList1OrbitPlan`."""

    def __init__(self, queue: Any, orbit_plan: Any) -> None:
        self.n_tboxes = int(orbit_plan.n_tboxes)
        self.tile_b = int(orbit_plan.tile_b)
        self.pad_rows = int(orbit_plan.pad_rows)
        self.box_range = np.arange(self.n_tboxes, dtype=np.int32)
        self.scratch = HostScratchPool()
        self.csr_groups = tuple(
            _OrbitCSRGroupHost(
                tgt_transform_id=int(g.tgt_transform_id),
                perm_idx=int(g.perm_idx),
                n_pairs=int(g.n_pairs),
                csr_starts=np.ascontiguousarray(
                    to_host(queue, g.csr_starts_dev), dtype=np.int32
                ),
                pair_sbox=np.ascontiguousarray(
                    to_host(queue, g.pair_sbox_dev), dtype=np.int32
                ),
                pair_oid=np.ascontiguousarray(
                    to_host(queue, g.pair_oid_dev), dtype=np.int32
                ),
                pair_bcode=np.ascontiguousarray(
                    to_host(queue, g.pair_bcode_dev), dtype=np.uint8
                ),
                pair_scale=np.ascontiguousarray(to_host(queue, g.pair_scale_dev)),
            )
            for g in orbit_plan.csr_groups
        )
        self.steps_by_tgt_tf = tuple(
            (
                int(tf_id),
                tuple(
                    _OrbitStepHost(
                        orbit_id=int(s.orbit_id),
                        b_code=np.uint8(s.b_code),
                        perm_idx=int(s.perm_idx),
                        n_pairs=int(s.n_pairs),
                        tbox_idx=np.ascontiguousarray(
                            to_host(queue, s.tbox_idx_dev), dtype=np.int32
                        ),
                        sbox_idx=np.ascontiguousarray(
                            to_host(queue, s.sbox_idx_dev), dtype=np.int32
                        ),
                        scale=np.ascontiguousarray(to_host(queue, s.scale_dev)),
                        tiled_tbox_idx=(
                            None
                            if s.tiled_tbox_idx_dev is None
                            else np.ascontiguousarray(
                                to_host(queue, s.tiled_tbox_idx_dev), dtype=np.int32
                            )
                        ),
                        tiled_sbox_idx=(
                            None
                            if s.tiled_sbox_idx_dev is None
                            else np.ascontiguousarray(
                                to_host(queue, s.tiled_sbox_idx_dev), dtype=np.int32
                            )
                        ),
                        tiled_scale=(
                            None
                            if s.tiled_scale_dev is None
                            else np.ascontiguousarray(
                                to_host(queue, s.tiled_scale_dev)
                            )
                        ),
                    )
                    for s in steps
                ),
            )
            for tf_id, steps in orbit_plan.steps_by_tgt_tf
        )
        if not self.steps_by_tgt_tf and self.csr_groups:
            self.steps_by_tgt_tf = _build_gemm_steps_from_csr_groups(self.csr_groups)


def _build_gemm_steps_from_csr_groups(
    csr_groups: tuple[_OrbitCSRGroupHost, ...],
) -> tuple[tuple[int, tuple[_OrbitStepHost, ...]], ...]:
    """Group CSR orbit pairs into conflict-free ``(oid, b_code)`` GEMM steps."""
    by_tf: dict[int, list[_OrbitStepHost]] = {}
    for grp in csr_groups:
        if grp.n_pairs <= 0:
            continue
        counts = np.diff(grp.csr_starts)
        tboxes = np.repeat(np.arange(counts.size, dtype=np.int32), counts)
        sboxes = grp.pair_sbox[: grp.n_pairs]
        oids = grp.pair_oid[: grp.n_pairs]
        bcodes = (grp.pair_bcode[: grp.n_pairs] & np.uint8(7)).astype(np.uint8)
        scales = grp.pair_scale[: grp.n_pairs]

        # Composite key (oid, bcode, tbox) groups identical orbit matrices and
        # makes duplicate target boxes adjacent so we can split them into waves.
        keys = (oids.astype(np.int64) << 3) | bcodes.astype(np.int64)
        order = np.lexsort((tboxes, keys))
        keys_s = keys[order]
        tb_s = tboxes[order]
        sb_s = sboxes[order]
        sc_s = scales[order]

        # Split into contiguous (oid, bcode) runs
        n = int(keys_s.size)
        run_starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
        run_ends = np.r_[run_starts[1:], n]
        steps_list = by_tf.setdefault(grp.tgt_transform_id, [])

        for r0, r1 in zip(run_starts, run_ends, strict=True):
            key_val = int(keys_s[r0])
            oid_val = key_val >> 3
            bc_val = np.uint8(key_val & 7)
            tb_r = tb_s[r0:r1]
            sb_r = sb_s[r0:r1]
            sc_r = sc_s[r0:r1]
            m_len = int(tb_r.size)
            is_new = np.r_[True, tb_r[1:] != tb_r[:-1]]
            idx_arr = np.arange(m_len, dtype=np.int32)
            waves = idx_arr - np.maximum.accumulate(np.where(is_new, idx_arr, 0))
            n_waves = int(waves.max()) + 1
            if n_waves == 1:
                steps_list.append(
                    _OrbitStepHost(
                        orbit_id=oid_val,
                        b_code=bc_val,
                        perm_idx=grp.perm_idx,
                        n_pairs=m_len,
                        tbox_idx=np.ascontiguousarray(tb_r, dtype=np.int32),
                        sbox_idx=np.ascontiguousarray(sb_r, dtype=np.int32),
                        scale=np.ascontiguousarray(sc_r),
                        tiled_tbox_idx=None,
                        tiled_sbox_idx=None,
                        tiled_scale=None,
                    )
                )
            else:
                for w in range(n_waves):
                    mask = waves == w
                    steps_list.append(
                        _OrbitStepHost(
                            orbit_id=oid_val,
                            b_code=bc_val,
                            perm_idx=grp.perm_idx,
                            n_pairs=int(mask.sum()),
                            tbox_idx=np.ascontiguousarray(
                                tb_r[mask], dtype=np.int32
                            ),
                            sbox_idx=np.ascontiguousarray(
                                sb_r[mask], dtype=np.int32
                            ),
                            scale=np.ascontiguousarray(sc_r[mask]),
                            tiled_tbox_idx=None,
                            tiled_sbox_idx=None,
                            tiled_scale=None,
                        )
                    )
    return tuple((tf_id, tuple(st_list)) for tf_id, st_list in by_tf.items())


def _get_orbit_tables_host(queue: Any, orbit_tables: Any) -> _OrbitTablesHostMirror:
    cached = getattr(orbit_tables, "_native_c_host", None)
    if cached is not None:
        return cached
    mirror = _OrbitTablesHostMirror(queue, orbit_tables)
    with contextlib.suppress(Exception):
        object.__setattr__(orbit_tables, "_native_c_host", mirror)
    return mirror


def _get_orbit_plan_host(queue: Any, orbit_plan: Any) -> _OrbitPlanHostMirror:
    cached = getattr(orbit_plan, "_native_c_host", None)
    if cached is not None:
        return cached
    mirror = _OrbitPlanHostMirror(queue, orbit_plan)
    with contextlib.suppress(Exception):
        object.__setattr__(orbit_plan, "_native_c_host", mirror)
    return mirror


# }}}


# {{{ Public Native-C operators for pde_conforming


def run_extract_modes_native_c(
    x: np.ndarray,
    mode_idx: np.ndarray,
    out: np.ndarray,
    *,
    box_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Execute ``pde_extract_modes[_box_scale]`` on host NumPy arrays in Native-C."""
    if out.size == 0:
        return out
    dt = np.dtype(out.dtype)
    x_arr = np.ascontiguousarray(x, dtype=dt)
    midx = np.ascontiguousarray(mode_idx, dtype=np.int32)
    if box_scale is not None:
        knl = _extract_modes_knl(dt.str, True)
        knl(
            n_q=int(x_arr.shape[1]),
            n_modes=int(out.shape[1]),
            x=x_arr,
            mode_idx=midx,
            box_scale=np.ascontiguousarray(box_scale, dtype=dt),
            out=out,
        )
    else:
        knl = _extract_modes_knl(dt.str, False)
        knl(
            n_q=int(x_arr.shape[1]),
            n_modes=int(out.shape[1]),
            x=x_arr,
            mode_idx=midx,
            out=out,
        )
    return out


def run_verify_canonical_weights_native_c(
    src_w: np.ndarray,
    src_f: np.ndarray,
    box_gidx: np.ndarray,
    inv_w_unit: np.ndarray,
    inv_box_vol: np.ndarray,
) -> tuple[float, float]:
    """Compute ``(max_abs_diff, max_abs_ref)`` for canonical weights on host."""
    if box_gidx.size == 0:
        return 0.0, 0.0
    if (
        src_w.dtype == src_f.dtype
        and src_w.dtype.kind == "f"
        and src_w.flags.c_contiguous
        and src_f.flags.c_contiguous
    ):
        n_box = int(box_gidx.shape[0])
        found = temporary_for("weights check", src_w, (3, n_box), np.float64)
        _verify_weights_knl(src_w.dtype.str)(
            n_q=int(box_gidx.shape[1]),
            src_w=src_w,
            src_f=src_f,
            box_gidx=box_gidx,
            inv_w_unit=inv_w_unit,
            inv_box_vol=inv_box_vol,
            diff_max=found[0],
            diff_sum=found[1],
            ref_max=found[2],
        )
        diff_max, diff_sum, ref_max = (float(x) for x in found.max(axis=1))
        return (math.nan if math.isnan(diff_sum) else diff_max), ref_max
    w_leaf = np.asarray(src_w)[box_gidx]
    f_leaf = np.asarray(src_f)[box_gidx]
    unweighted = w_leaf * (inv_box_vol[:, None] * inv_w_unit[None, :])
    diff_max = float(np.max(np.abs(unweighted - f_leaf)))
    ref_max = float(np.max(np.abs(f_leaf)))
    return diff_max, ref_max


def run_parity_matvec_native_c(
    x: np.ndarray,
    pmat: Any,
    out: np.ndarray,
    *,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    box_scale: np.ndarray | None = None,
    out_scale: np.ndarray | None = None,
    accumulate: bool = False,
    queue: Any = None,
) -> np.ndarray:
    """Execute ``pde_parity_matvec*`` directly on host NumPy arrays in Native-C."""
    pm = (
        pmat if isinstance(pmat, _ParityMatHost) else _mirror_parity_mat(queue, pmat)
    )
    if src_idx.size == 0 or out.size == 0:
        return out
    x_arr = np.ascontiguousarray(x)
    s_idx = np.ascontiguousarray(src_idx, dtype=np.int32)
    d_idx = np.ascontiguousarray(dst_idx, dtype=np.int32)
    val_dt = np.dtype(pm.mat_vals.dtype)
    out_dt = np.dtype(out.dtype)
    n_boxes = int(s_idx.size)
    tile_b = 6
    fp = pm.fused_pack
    if (
        fp is not None
        and n_boxes >= tile_b
        and val_dt == out_dt
        and np.dtype(x_arr.dtype) == val_dt
        and val_dt in (np.dtype(np.float32), np.dtype(np.float64))
    ):
        eff_acc = False if box_scale is not None else bool(accumulate)
        mode = (
            "box_scale"
            if box_scale is not None
            else ("out_scale" if out_scale is not None else "plain")
        )
        n_g = n_boxes // tile_b
        n_main = n_g * tile_b
        s_main = s_idx[:n_main].reshape(n_g, tile_b)
        d_main = d_idx[:n_main].reshape(n_g, tile_b)
        knl = _parity_fused_gemm_c_knl(
            val_dt.str,
            tile_b,
            fp.tile_r,
            fp.k_cap,
            mode=mode,
            accumulate=eff_acc,
        )
        if pm.zero_rows is not None and not eff_acc:
            _parity_zero_rows_c_knl(val_dt.str)(
                dst_idx=d_idx[:n_main],
                zero_rows=pm.zero_rows,
                out=out,
            )
        if mode == "box_scale":
            assert box_scale is not None
            bs_arr = np.ascontiguousarray(box_scale, dtype=val_dt)
            knl(
                n_gr=fp.n_gr,
                x=x_arr,
                src_idx=s_main,
                dst_idx=d_main,
                box_scale=bs_arr[:n_main].reshape(n_g, tile_b),
                blk_col_idx=fp.blk_col_idx,
                blk_mat_t=fp.blk_mat_t,
                blk_row_idx=fp.blk_row_idx,
                blk_r_len=fp.blk_r_len,
                out=out,
            )
        elif mode == "out_scale":
            assert out_scale is not None
            knl(
                n_gr=fp.n_gr,
                x=x_arr,
                src_idx=s_main,
                dst_idx=d_main,
                out_scale=np.ascontiguousarray(out_scale, dtype=val_dt),
                blk_col_idx=fp.blk_col_idx,
                blk_mat_t=fp.blk_mat_t,
                blk_row_idx=fp.blk_row_idx,
                blk_r_len=fp.blk_r_len,
                out=out,
            )
        else:
            knl(
                n_gr=fp.n_gr,
                x=x_arr,
                src_idx=s_main,
                dst_idx=d_main,
                blk_col_idx=fp.blk_col_idx,
                blk_mat_t=fp.blk_mat_t,
                blk_row_idx=fp.blk_row_idx,
                blk_r_len=fp.blk_r_len,
                out=out,
            )
        if n_main == n_boxes:
            return out
        # Handle the <= 5 remainder boxes with the existing CSR kernel.
        s_idx = s_idx[n_main:]
        d_idx = d_idx[n_main:]
        if box_scale is not None:
            box_scale = np.ascontiguousarray(box_scale, dtype=val_dt)[n_main:]

    mv_rows = Rows(pm.mat_vals, offsets=pm.row_starts)
    ci_rows = Rows(pm.col_idx, offsets=pm.row_starts)

    if box_scale is not None:
        knl = _parity_matvec_knl(
            val_dt.str, out_dt.str, mode="box_scale", accumulate=False
        )
        knl(
            n_in=int(x_arr.shape[1]),
            n_out=int(out.shape[1]),
            x=x_arr,
            mat_vals=mv_rows,
            col_idx=ci_rows,
            src_idx=s_idx,
            dst_idx=d_idx,
            box_scale=np.ascontiguousarray(box_scale, dtype=val_dt),
            out=out,
        )
    elif out_scale is not None:
        knl = _parity_matvec_knl(
            val_dt.str, out_dt.str, mode="out_scale", accumulate=bool(accumulate)
        )
        knl(
            n_in=int(x_arr.shape[1]),
            n_out=int(out.shape[1]),
            x=x_arr,
            mat_vals=mv_rows,
            col_idx=ci_rows,
            src_idx=s_idx,
            dst_idx=d_idx,
            out_scale=np.ascontiguousarray(out_scale, dtype=val_dt),
            out=out,
        )
    else:
        knl = _parity_matvec_knl(
            val_dt.str, out_dt.str, mode="plain", accumulate=bool(accumulate)
        )
        knl(
            n_in=int(x_arr.shape[1]),
            n_out=int(out.shape[1]),
            x=x_arr,
            mat_vals=mv_rows,
            col_idx=ci_rows,
            src_idx=s_idx,
            dst_idx=d_idx,
            out=out,
        )
    return out


def run_octant_butterfly_scatter_native_c(
    y_oct: np.ndarray,
    node_oct_idx: np.ndarray,
    node_par_signs: np.ndarray,
    tgt_gidx: np.ndarray,
    pot: np.ndarray,
    *,
    accumulate: bool = False,
) -> np.ndarray:
    """Execute ``pde_octant_butterfly_scatter`` on host NumPy arrays in Native-C."""
    if y_oct.size == 0 or pot.size == 0:
        return pot
    y_arr = np.ascontiguousarray(y_oct)
    n_par = int(node_par_signs.shape[1])
    n_oct = int(y_arr.shape[1] // n_par) if y_arr.ndim == 2 else int(y_arr.shape[2])
    y_3d = y_arr.reshape(int(y_arr.shape[0]), n_par, n_oct)
    knl = _octant_butterfly_knl(
        np.dtype(y_3d.dtype).str, np.dtype(pot.dtype).str, bool(accumulate)
    )
    knl(
        n_q=int(node_oct_idx.size),
        n_par=n_par,
        n_oct=n_oct,
        y_oct=y_3d,
        node_oct_idx=np.ascontiguousarray(node_oct_idx, dtype=np.int32),
        node_par_signs=np.ascontiguousarray(node_par_signs, dtype=y_3d.dtype),
        tgt_gidx=_compact_index_array(tgt_gidx),
        pot=pot,
    )
    return pot


def run_box_disp_mass_native_c(
    src_act: np.ndarray,
    disp_w_src: np.ndarray,
    box_scale: np.ndarray,
    out: np.ndarray,
) -> np.ndarray:
    """Execute ``pde_box_disp_mass`` on host NumPy arrays in Native-C."""
    if out.size == 0:
        return out
    knl = _box_disp_mass_knl(np.dtype(out.dtype).str)
    knl(
        n_src=int(src_act.shape[1]),
        src_act=np.ascontiguousarray(src_act, dtype=out.dtype),
        disp_w_src=np.ascontiguousarray(disp_w_src, dtype=out.dtype),
        box_scale=np.ascontiguousarray(box_scale, dtype=out.dtype),
        out=out,
    )
    return out


def _maybe_add_disp_mass_native_c(
    u_h: np.ndarray,
    n_tboxes: int,
    box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None,
    pair_sbox: np.ndarray | None,
    n_pairs: int,
) -> None:
    if box_disp_mass is None or n_pairs <= 0:
        return
    assert csr_starts is not None and pair_sbox is not None
    col0 = packed(u_h[:n_tboxes, 0])
    knl = _add_disp_knl(np.dtype(u_h.dtype).str)
    knl(
        pair_sbox=Rows(
            np.ascontiguousarray(pair_sbox[:n_pairs], dtype=np.int32),
            offsets=_compact_index_array(csr_starts),
        ),
        box_disp_mass=np.ascontiguousarray(box_disp_mass, dtype=u_h.dtype),
        u_H_col0=col0,
    )
    u_h[:n_tboxes, 0] = col0


def run_orbit_resident_list1_native_c(
    src_l2: np.ndarray,
    orbit_tables: Any,
    orbit_plan: Any,
    u_h: np.ndarray,
    *,
    queue: Any = None,
    box_disp_mass: np.ndarray | None = None,
    csr_starts: np.ndarray | None = None,
    pair_sbox: np.ndarray | None = None,
    n_pairs: int = 0,
) -> np.ndarray:
    """Execute orbit-resident List 1 on host NumPy arrays in Native-C AVX-512.

    Supports FP64, FP32, complex128, complex64, FP16 per-orbit unpacked storage,
    and orbit-level low-rank SVD compression with zero OpenCL kernel launches.
    """
    if u_h.size == 0:
        return u_h

    src_arr = np.ascontiguousarray(src_l2)
    val_dt = np.dtype(u_h.dtype)
    n_src_val, n_tgt_val = int(src_arr.shape[1]), int(u_h.shape[1])
    ot = _get_orbit_tables_host(queue, orbit_tables)
    op = _get_orbit_plan_host(queue, orbit_plan)
    scratch_pool = keep_pool(op.scratch)

    # Fast register-tiled AVX-512 GEMM step path for dense / FP16 / SVD orbit plans
    zero_array_native_c(u_h)
    if not op.steps_by_tgt_tf:
        return u_h

    src_sgn_lut, tgt_sgn_lut = ot.get_sign_luts(val_dt)
    pack_knl = _orbit_pack_src_c_knl(val_dt.str)
    tile_b_gemm = 8 if val_dt == np.dtype(np.float32) else 6
    tile_h_gemm = 16
    n_gh_gemm = n_tgt_val // tile_h_gemm
    h_main_gemm = n_gh_gemm * tile_h_gemm
    h_rem_gemm = n_tgt_val - h_main_gemm
    gemm_knl = (
        _orbit_gemm_scatter_c_knl(val_dt.str, tile_b_gemm, tile_h_gemm)
        if n_gh_gemm > 0
        else None
    )
    tail_knl = _orbit_gemm_scatter_tail_c_knl(val_dt.str)

    svd_tb = 1
    svd_proj_knl: NativeCKernel | None = None
    svd_recon_knl: NativeCKernel | None = None
    svd_tmp_buf: np.ndarray | None = None
    if ot.svd_ranks and ot.svd_orbs:
        max_rank = max(ot.svd_ranks.values())
        if max_rank > 0:
            svd_tb = (
                op.tile_b
                if (op.tile_b > 1 and int(u_h.shape[0]) >= op.n_tboxes + op.pad_rows)
                else 1
            )
            svd_proj_knl = _orbit_list1_svd_project_knl(val_dt.str, svd_tb)
            svd_recon_knl = _orbit_list1_svd_reconstruct_knl(val_dt.str, svd_tb)
            max_rows = max(
                int(s.tiled_tbox_idx.size)
                if (svd_tb > 1 and s.tiled_tbox_idx is not None)
                else int(s.n_pairs)
                for _, grp in op.steps_by_tgt_tf
                for s in grp
                if s.orbit_id in ot.svd_ranks
            )
            svd_tmp_buf = scratch_pool.get("svd_tmp", (max_rows * max_rank,), val_dt)

    has_non_id_tf = any(tf_id != 0 for tf_id, _ in op.steps_by_tgt_tf)
    u_pi = scratch_pool.get("u_pi", u_h.shape, val_dt) if has_non_id_tf else None
    fp16_unpack_buf: np.ndarray | None = None
    last_unpacked_oid: int | None = None

    def _get_dense_orbit(oid: int) -> np.ndarray:
        nonlocal fp16_unpack_buf, last_unpacked_oid
        if ot.T_orbits is not None and oid in ot.T_orbits:
            return ot.T_orbits[oid]
        if ot.T_orbits_packed is not None:
            return ot.T_orbits_packed[oid]
        assert ot.fp16_bits is not None and ot.fp16_scales is not None
        if fp16_unpack_buf is None:
            fp16_unpack_buf = scratch_pool.get(
                "fp16_orb", (n_src_val, n_tgt_val), np.float32
            )
        if last_unpacked_oid != oid:
            _unpack_fp16_col_scaled_knl()(
                in_bits=ot.fp16_bits[oid],
                col_scales=ot.fp16_scales[oid],
                out=fp16_unpack_buf,
            )
            last_unpacked_oid = oid
        return fp16_unpack_buf

    for tf_id, steps in op.steps_by_tgt_tf:
        if tf_id == 0:
            u_accum = u_h
        else:
            assert u_pi is not None
            zero_array_native_c(u_pi)
            u_accum = u_pi

        for step in steps:
            oid = step.orbit_id
            src_perm_row = ot.src_perm_rows[step.perm_idx]

            if oid in ot.svd_ranks:
                rank_o = int(ot.svd_ranks[oid])
                if rank_o <= 0:
                    continue
                assert ot.svd_orbs is not None and svd_tmp_buf is not None
                assert svd_proj_knl is not None and svd_recon_knl is not None
                u_orb, v_orb = ot.svd_orbs[oid]
                if svd_tb > 1 and step.tiled_tbox_idx is not None:
                    assert step.tiled_sbox_idx is not None
                    assert step.tiled_scale is not None
                    tbox_s = step.tiled_tbox_idx.reshape(-1, svd_tb)
                    sbox_s = step.tiled_sbox_idx.reshape(-1, svd_tb)
                    scale_s = step.tiled_scale.reshape(-1, svd_tb)
                    u_use = u_accum
                else:
                    tbox_s = step.tbox_idx.reshape(step.n_pairs, 1)
                    sbox_s = step.sbox_idx.reshape(step.n_pairs, 1)
                    scale_s = step.scale.reshape(step.n_pairs, 1)
                    u_use = u_accum[: op.n_tboxes]
                n_g_s = int(sbox_s.shape[0])
                tmp_view = svd_tmp_buf[: n_g_s * svd_tb * rank_o].reshape(
                    n_g_s, svd_tb, rank_o
                )
                svd_proj_knl(
                    n_src=n_src_val,
                    n_rank=rank_o,
                    b_code=step.b_code,
                    src_l2=src_arr,
                    U_orb=u_orb,
                    src_perm=src_perm_row,
                    src_par=ot.src_par,
                    sbox_idx=sbox_s,
                    scale=scale_s,
                    tmp=tmp_view,
                )
                svd_recon_knl(
                    n_rank=rank_o,
                    n_tgt=n_tgt_val,
                    b_code=step.b_code,
                    tmp=tmp_view,
                    V_orb=v_orb,
                    tgt_par=ot.tgt_par,
                    tbox_idx=tbox_s,
                    u_H=u_use,
                )
                continue

            t_orb = _get_dense_orbit(oid)
            bc_idx = int(step.b_code) & 7
            n_p = int(step.n_pairs)
            x_pack = scratch_pool.get("x_pack", (n_p, n_src_val), val_dt)
            pack_knl(
                src_l2=src_arr,
                src_perm=src_perm_row,
                src_sgn=src_sgn_lut[bc_idx],
                sbox_idx=step.sbox_idx,
                scale=step.scale,
                x_packed=x_pack,
            )
            u_view = u_accum[: op.n_tboxes]
            t_sgn = tgt_sgn_lut[bc_idx]
            n_full_g = n_p // tile_b_gemm
            p_main = n_full_g * tile_b_gemm
            if gemm_knl is not None and n_full_g > 0:
                gemm_knl(
                    n_gh=n_gh_gemm,
                    x_packed=x_pack[:p_main].reshape(
                        n_full_g, tile_b_gemm, n_src_val
                    ),
                    t_orb=t_orb,
                    tgt_sgn=t_sgn,
                    tbox_idx=step.tbox_idx[:p_main].reshape(n_full_g, tile_b_gemm),
                    u_h=u_view,
                )
                if h_rem_gemm > 0:
                    tail_knl(
                        n_h=h_rem_gemm,
                        h_offset=h_main_gemm,
                        x_packed=x_pack[:p_main],
                        t_orb=t_orb,
                        tgt_sgn=t_sgn,
                        tbox_idx=step.tbox_idx[:p_main],
                        u_h=u_view,
                    )
                if p_main < n_p:
                    tail_knl(
                        n_h=n_tgt_val,
                        h_offset=0,
                        x_packed=x_pack[p_main:],
                        t_orb=t_orb,
                        tgt_sgn=t_sgn,
                        tbox_idx=step.tbox_idx[p_main:],
                        u_h=u_view,
                    )
            else:
                tail_knl(
                    n_h=n_tgt_val,
                    h_offset=0,
                    x_packed=x_pack,
                    t_orb=t_orb,
                    tgt_sgn=t_sgn,
                    tbox_idx=step.tbox_idx,
                    u_h=u_view,
                )

        if tf_id != 0:
            assert u_pi is not None
            pmat = ot.tgt_perm_mats[tf_id]
            assert pmat is not None
            run_parity_matvec_native_c(
                u_pi[: op.n_tboxes],
                pmat,
                u_h[: op.n_tboxes],
                src_idx=op.box_range,
                dst_idx=op.box_range,
                accumulate=True,
            )

    _maybe_add_disp_mass_native_c(
        u_h, op.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


@dataclass(frozen=True)
class _StreamStepHost:
    """Host NumPy mirror of :class:`PDEList1StreamStep`."""

    case_id: int
    n_pairs: int
    tbox_idx: np.ndarray
    sbox_idx: np.ndarray
    scale: np.ndarray
    tiled_tbox_idx: np.ndarray | None
    tiled_sbox_idx: np.ndarray | None
    tiled_scale: np.ndarray | None


class _StreamPlanHostMirror:
    """Cached host NumPy mirror of :class:`PDEList1StreamPlan`."""

    def __init__(self, queue: Any, stream_plan: Any) -> None:
        self.n_tboxes = int(stream_plan.n_tboxes)
        self.tile_b = int(stream_plan.tile_b)
        self.pad_rows = int(stream_plan.pad_rows)
        self.steps = tuple(
            _StreamStepHost(
                case_id=int(s.case_id),
                n_pairs=int(s.n_pairs),
                tbox_idx=np.ascontiguousarray(
                    to_host(queue, s.tbox_idx_dev), dtype=np.int32
                ),
                sbox_idx=np.ascontiguousarray(
                    to_host(queue, s.sbox_idx_dev), dtype=np.int32
                ),
                scale=np.ascontiguousarray(to_host(queue, s.scale_dev)),
                tiled_tbox_idx=(
                    np.ascontiguousarray(
                        to_host(queue, s.tiled_tbox_idx_dev), dtype=np.int32
                    )
                    if s.tiled_tbox_idx_dev is not None
                    else None
                ),
                tiled_sbox_idx=(
                    np.ascontiguousarray(
                        to_host(queue, s.tiled_sbox_idx_dev), dtype=np.int32
                    )
                    if s.tiled_sbox_idx_dev is not None
                    else None
                ),
                tiled_scale=(
                    np.ascontiguousarray(to_host(queue, s.tiled_scale_dev))
                    if s.tiled_scale_dev is not None
                    else None
                ),
            )
            for s in stream_plan.steps
        )
        self.scratch = HostScratchPool()


def _mirror_stream_plan(queue: Any, stream_plan: Any) -> _StreamPlanHostMirror:
    cached = getattr(stream_plan, "_native_c_host", None)
    if cached is not None:
        return cached
    host = _StreamPlanHostMirror(queue, stream_plan)
    with contextlib.suppress(Exception):
        object.__setattr__(stream_plan, "_native_c_host", host)
    return host


def run_stream_plan_list1_native_c(
    src_l2: np.ndarray,
    stream_plan: Any,
    u_h: np.ndarray,
    *,
    t_cases_host: np.ndarray | dict[int, np.ndarray] | None = None,
    fp16_bits_host: dict[int, np.ndarray] | None = None,
    fp16_scales_host: dict[int, np.ndarray] | None = None,
    svd_ranks: dict[int, int] | None = None,
    svd_factors_host: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    queue: Any = None,
    box_disp_mass: np.ndarray | None = None,
    csr_starts: np.ndarray | None = None,
    pair_sbox: np.ndarray | None = None,
    n_pairs: int = 0,
) -> np.ndarray:
    """Execute case-grouped / FP16 / SVD streamed List 1 on host NumPy arrays.

    Handles dense, per-column rescaled FP16, and low-rank SVD cases in Native-C
    with zero OpenCL kernel launches on warm calls.
    """
    if u_h.size == 0:
        return u_h
    zero_array_native_c(u_h)
    sp = _mirror_stream_plan(queue, stream_plan)
    if not sp.steps:
        return u_h

    val_dt = np.dtype(u_h.dtype)
    scratch_pool = keep_pool(sp.scratch)
    src_arr = np.ascontiguousarray(src_l2, dtype=val_dt)
    n_src_val = int(src_arr.shape[1])
    n_tgt_val = int(u_h.shape[1])
    ranks = svd_ranks or {}

    dense_steps = tuple(s for s in sp.steps if s.case_id not in ranks)
    svd_steps = tuple(
        s for s in sp.steps if s.case_id in ranks and int(ranks[s.case_id]) > 0
    )

    if dense_steps:
        case_knl = _stream_case_list1_knl(val_dt.str)
        u_flat = u_h[: sp.n_tboxes]
        fp16_buf: np.ndarray | None = None
        last_fp16_cid: int | None = None
        for step in dense_steps:
            cid = step.case_id
            if fp16_bits_host is not None and fp16_scales_host is not None:
                if fp16_buf is None:
                    fp16_buf = scratch_pool.get(
                        "fp16_case", (n_src_val, n_tgt_val), np.float32
                    )
                if last_fp16_cid != cid:
                    _unpack_fp16_col_scaled_knl()(
                        in_bits=fp16_bits_host[cid],
                        col_scales=fp16_scales_host[cid],
                        out=fp16_buf,
                    )
                    last_fp16_cid = cid
                t_case = fp16_buf
            else:
                assert t_cases_host is not None
                t_case = np.ascontiguousarray(t_cases_host[cid], dtype=val_dt)
            case_knl(
                n_src=n_src_val,
                n_tgt=n_tgt_val,
                src_l2=src_arr,
                T_case=t_case,
                tbox_idx=step.tbox_idx,
                sbox_idx=step.sbox_idx,
                scale=(
                    step.scale
                    if np.dtype(step.scale.dtype) == val_dt
                    else np.ascontiguousarray(step.scale, dtype=val_dt)
                ),
                u_H=u_flat,
            )

    if svd_steps:
        assert svd_factors_host is not None
        use_tiled = (
            sp.tile_b > 1
            and all(s.tiled_tbox_idx is not None for s in svd_steps)
            and int(u_h.shape[0]) >= sp.n_tboxes + sp.pad_rows
        )
        svd_tb = sp.tile_b if use_tiled else 1
        proj_knl = _list1_svd_project_knl(val_dt.str, svd_tb)
        recon_knl = _list1_svd_reconstruct_knl(val_dt.str, svd_tb)
        max_rank = max(int(ranks[s.case_id]) for s in svd_steps)
        max_rows = max(
            int(s.tiled_tbox_idx.size)
            if (use_tiled and s.tiled_tbox_idx is not None)
            else int(s.n_pairs)
            for s in svd_steps
        )
        svd_tmp = scratch_pool.get("svd_tmp", (max_rows * max_rank,), val_dt)
        u_use = u_h if use_tiled else u_h[: sp.n_tboxes]
        for step in svd_steps:
            cid = step.case_id
            rank_c = int(ranks[cid])
            u_case, v_case = svd_factors_host[cid]
            if use_tiled:
                assert step.tiled_tbox_idx is not None
                assert step.tiled_sbox_idx is not None
                assert step.tiled_scale is not None
                tbox_s = step.tiled_tbox_idx.reshape(-1, svd_tb)
                sbox_s = step.tiled_sbox_idx.reshape(-1, svd_tb)
                scale_s = step.tiled_scale.reshape(-1, svd_tb)
            else:
                tbox_s = step.tbox_idx.reshape(step.n_pairs, 1)
                sbox_s = step.sbox_idx.reshape(step.n_pairs, 1)
                scale_s = step.scale.reshape(step.n_pairs, 1)
            if np.dtype(scale_s.dtype) != val_dt:
                scale_s = np.ascontiguousarray(scale_s, dtype=val_dt)
            n_g = int(sbox_s.shape[0])
            tmp_view = svd_tmp[: n_g * svd_tb * rank_c].reshape(n_g, svd_tb, rank_c)
            proj_knl(
                n_src=n_src_val,
                n_rank=rank_c,
                src_l2=src_arr,
                U_case=u_case,
                sbox_idx=sbox_s,
                scale=scale_s,
                tmp=tmp_view,
            )
            recon_knl(
                n_rank=rank_c,
                n_tgt=n_tgt_val,
                tmp=tmp_view,
                V_case=v_case,
                tbox_idx=tbox_s,
                u_H=u_use,
            )

    _maybe_add_disp_mass_native_c(
        u_h, sp.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


def run_compressed_list1_csr_native_c(
    src_l2: np.ndarray,
    t_cases_t: np.ndarray,
    csr_starts: np.ndarray,
    pair_sbox: np.ndarray,
    pair_cid: np.ndarray,
    pair_scale: np.ndarray,
    u_h: np.ndarray,
    *,
    n_pairs: int,
    box_disp_mass: np.ndarray | None = None,
) -> np.ndarray:
    """Execute standard compressed CSR List 1 on host NumPy arrays in Native-C."""
    if u_h.size == 0:
        return u_h
    n_tb = int(u_h.shape[0])
    if n_pairs <= 0:
        u_h.fill(0)
        return u_h
    knl = _compressed_list1_csr_knl(np.dtype(u_h.dtype).str)
    starts_arr = _compact_index_array(csr_starts)
    sbox_i32 = np.ascontiguousarray(pair_sbox[:n_pairs], dtype=np.int32)
    knl(
        n_src=int(src_l2.shape[1]),
        n_tgt=int(u_h.shape[1]),
        src_l2=np.ascontiguousarray(src_l2, dtype=u_h.dtype),
        T_cases_T=np.ascontiguousarray(t_cases_t, dtype=u_h.dtype),
        pair_sbox=Rows(sbox_i32, offsets=starts_arr),
        pair_case_idx=Rows(
            np.ascontiguousarray(pair_cid[:n_pairs], dtype=np.int32),
            offsets=starts_arr,
        ),
        pair_scale=Rows(
            np.ascontiguousarray(pair_scale[:n_pairs], dtype=u_h.dtype),
            offsets=starts_arr,
        ),
        u_H=u_h,
    )
    _maybe_add_disp_mass_native_c(
        u_h, n_tb, box_disp_mass, starts_arr, sbox_i32, n_pairs
    )
    return u_h


# }}}


__all__ = [
    "run_box_disp_mass_native_c",
    "run_compressed_list1_csr_native_c",
    "run_extract_modes_native_c",
    "run_octant_butterfly_scatter_native_c",
    "run_orbit_resident_list1_native_c",
    "run_parity_matvec_native_c",
    "run_stream_plan_list1_native_c",
    "run_verify_canonical_weights_native_c",
]
