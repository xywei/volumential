# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false
# ruff: noqa: N803
"""Explicit register-blocked outer-product, ``tile_k``, and ``n_pts`` kernels.

These eight ``@kernel`` definitions represent patterns that ``loopty v0.20.0``
cannot yet synthesize purely from a flat single-RHS kernel:

- The six 2D outer-product GPU kernels hold an explicit ``acc[tile_b, tile_h]``
  (or ``acc[tile_k, tile_h]``) private register tile bounded to ``<= 64 B`` so
  FP64/complex128 Hopper runs avoid local-memory spills.
- ``pde_stream_case_list1_batch_tiled`` holds an explicit ``acc[tile_k]``
  register accumulator across ``tile_k`` RHSs so ``T_case[m, h]`` is loaded
  once per ``tile_k`` RHSs (``Schedule.tile_sums`` currently targets C only and
  ``Schedule.expand_reduction(..., into=...)`` rejects ``Distinct`` indirect
  targets).
- ``pde_octant_butterfly_scatter_batch`` binds an explicit ``n_pts: Nat``
  parameter so OpenCL emits ``long const n_pts`` (64-bit stride) rather than an
  auto-generated dynamic stride parameter on the indirect-indexed ``pot`` array.
"""

from __future__ import annotations

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Nat,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)

from volumential.fmm.pde_conforming.kernels._ops import (
    T_out,
    T_val,
    _bd_parity_sign_expr,
    n_active_boxes,
    n_b,
    n_boxes,
    n_cases,
    n_g,
    n_oct,
    n_p,
    n_par,
    n_pts,
    n_q,
    n_rank,
    n_rhs,
    n_src,
    n_tboxes,
    n_tgt,
    tile_b,
)


(n_sb, n_t_tgt, tile_h, tile_k, wg_h) = dims("n_sb n_t_tgt tile_h tile_k wg_h")


@kernel
def pde_compressed_list1_gpu_outer(
    n_src: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[n_sb], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_g], Fin[n_p], Fin[n_sb], Fin[tile_b], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_p], Fin[n_cases]],
    pair_scale: Arr[Fin[n_g], Fin[n_p], Fin[n_sb], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product shared-stencil GPU List 1 kernel."""
    bn = tile_h * wg_h
    for g in tbox_idx.dom:
        for sb in tbox_idx.dom[g]:
            for gh in Fin[n_gh]:
                if gh * bn + bn <= n_tgt:
                    acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                    for lh in acc.dom:
                        for bi0 in acc.dom[lh]:
                            for hi0 in acc.dom[lh, bi0]:
                                acc[lh, bi0, hi0] = 0.0
                        for p in pair_case_idx.dom:
                            for m in src_l2.dom[0]:
                                for bi in acc.dom[lh]:
                                    a_v = let(
                                        pair_scale[g, p, sb, bi]
                                        * src_l2[pair_sbox[g, p, sb, bi], m]
                                    )
                                    for hi in acc.dom[lh, bi]:
                                        acc[lh, bi, hi] += (
                                            a_v
                                            * T_cases_T[
                                                pair_case_idx[p],
                                                m,
                                                gh * bn + hi * wg_h + lh,
                                            ]
                                        )
                        for bi_o in acc.dom[lh]:
                            for hi_o in acc.dom[lh, bi_o]:
                                u_H[
                                    tbox_idx[g, sb, bi_o],
                                    gh * bn + hi_o * wg_h + lh,
                                ] = acc[lh, bi_o, hi_o]


@kernel
def pde_stream_case_list1_outer_gpu(
    n_src: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_t_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product single-case List 1 GPU kernel."""
    bn = tile_h * wg_h
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * bn + bn <= n_t_tgt and gh * bn + bn <= n_tgt:
                acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                for lh in acc.dom:
                    for bi0 in acc.dom[lh]:
                        for hi0 in acc.dom[lh, bi0]:
                            acc[lh, bi0, hi0] = 0.0
                    for m in src_l2.dom[0]:
                        for bi in acc.dom[lh]:
                            a_v = let(src_l2[sbox_idx[g, bi], m])
                            for hi in acc.dom[lh, bi]:
                                acc[lh, bi, hi] += (
                                    a_v * T_case[m, gh * bn + hi * wg_h + lh]
                                )
                    for bi_o in acc.dom[lh]:
                        sc = scale[g, bi_o]
                        for hi_o in acc.dom[lh, bi_o]:
                            u_H[tbox_idx[g, bi_o], gh * bn + hi_o * wg_h + lh] += (
                                sc * acc[lh, bi_o, hi_o]
                            )


@kernel
def pde_orbit_list1_outer_gpu(
    n_src: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_orb: Arr[Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product GPU orbit-resident List 1 kernel."""
    bn = tile_h * wg_h
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * bn + bn <= n_tgt:
                acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                for lh in acc.dom:
                    for bi0 in acc.dom[lh]:
                        for hi0 in acc.dom[lh, bi0]:
                            acc[lh, bi0, hi0] = 0.0
                    for m in src_perm.dom:
                        m_src = src_perm[m]
                        s_sgn = _bd_parity_sign_expr(b_code, src_par[m])
                        for bi in acc.dom[lh]:
                            a_v = let(s_sgn * src_l2[sbox_idx[g, bi], m_src])
                            for hi in acc.dom[lh, bi]:
                                acc[lh, bi, hi] += (
                                    a_v * T_orb[m, gh * bn + hi * wg_h + lh]
                                )
                    for bi_o in acc.dom[lh]:
                        sc = scale[g, bi_o]
                        for hi_o in acc.dom[lh, bi_o]:
                            h_idx = gh * bn + hi_o * wg_h + lh
                            u_H[tbox_idx[g, bi_o], h_idx] += (
                                sc * _bd_parity_sign_expr(b_code, tgt_par[h_idx])
                            ) * acc[lh, bi_o, hi_o]


@kernel
def pde_orbit_list1_batch_outer_gpu(
    n_rhs: Nat,
    n_src: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    n_kg: Nat,
    k_offset: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_rhs], Fin[n_src], T_val],
    T_orb: Arr[Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_tgt], T_val],
    *,
    tile_k: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product GPU orbit GEMM over ``tile_k`` RHSs."""
    bn = tile_h * wg_h
    for b in tbox_idx.dom:
        for kg in Fin[n_kg]:
            for gh in Fin[n_gh]:
                if (
                    k_offset >= 0
                    and k_offset + kg * tile_k + tile_k <= n_rhs
                    and gh * bn + bn <= n_tgt
                ):
                    acc = scratch((wg_h, tile_k, tile_h), dtype=T_val)
                    sbox = sbox_idx[b]
                    tbox = tbox_idx[b]
                    sc = scale[b]
                    for lh in acc.dom:
                        for ki0 in acc.dom[lh]:
                            for hi0 in acc.dom[lh, ki0]:
                                acc[lh, ki0, hi0] = 0.0
                        for m in src_perm.dom:
                            m_src = src_perm[m]
                            s_sgn = _bd_parity_sign_expr(b_code, src_par[m])
                            for ki in acc.dom[lh]:
                                a_v = let(
                                    s_sgn
                                    * src_l2[
                                        sbox, k_offset + kg * tile_k + ki, m_src
                                    ]
                                )
                                for hi in acc.dom[lh, ki]:
                                    acc[lh, ki, hi] += (
                                        a_v * T_orb[m, gh * bn + hi * wg_h + lh]
                                    )
                        for ki_o in acc.dom[lh]:
                            for hi_o in acc.dom[lh, ki_o]:
                                h_idx = gh * bn + hi_o * wg_h + lh
                                u_H[tbox, k_offset + kg * tile_k + ki_o, h_idx] += (
                                    sc * _bd_parity_sign_expr(b_code, tgt_par[h_idx])
                                ) * acc[lh, ki_o, hi_o]


@kernel
def pde_list1_svd_project_outer_gpu(
    n_src: Nat,
    n_rank: Nat,
    n_gk: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    U_case: Arr[Fin[n_src], Fin[n_rank], T_val],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    *,
    tile_b: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product SVD stage-1 projection GPU kernel."""
    bn = tile_h * wg_h
    for g in sbox_idx.dom:
        for gk in Fin[n_gk]:
            if gk * bn + bn <= n_rank:
                acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                for lh in acc.dom:
                    for bi0 in acc.dom[lh]:
                        for hi0 in acc.dom[lh, bi0]:
                            acc[lh, bi0, hi0] = 0.0
                    for m in src_l2.dom[0]:
                        for bi in acc.dom[lh]:
                            a_v = let(src_l2[sbox_idx[g, bi], m])
                            for hi in acc.dom[lh, bi]:
                                acc[lh, bi, hi] += (
                                    a_v * U_case[m, gk * bn + hi * wg_h + lh]
                                )
                    for bi_o in acc.dom[lh]:
                        sc = scale[g, bi_o]
                        for hi_o in acc.dom[lh, bi_o]:
                            tmp[g, bi_o, gk * bn + hi_o * wg_h + lh] = (
                                sc * acc[lh, bi_o, hi_o]
                            )


@kernel
def pde_list1_svd_reconstruct_outer_gpu(
    n_rank: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    V_case: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product SVD stage-2 reconstruction GPU kernel."""
    bn = tile_h * wg_h
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * bn + bn <= n_tgt:
                acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                for lh in acc.dom:
                    for bi0 in acc.dom[lh]:
                        for hi0 in acc.dom[lh, bi0]:
                            acc[lh, bi0, hi0] = 0.0
                    for k in V_case.dom:
                        for bi in acc.dom[lh]:
                            a_v = let(tmp[g, bi, k])
                            for hi in acc.dom[lh, bi]:
                                acc[lh, bi, hi] += (
                                    a_v * V_case[k, gh * bn + hi * wg_h + lh]
                                )
                    for bi_o in acc.dom[lh]:
                        for hi_o in acc.dom[lh, bi_o]:
                            u_H[
                                tbox_idx[g, bi_o], gh * bn + hi_o * wg_h + lh
                            ] += acc[lh, bi_o, hi_o]


@kernel
def pde_octant_butterfly_scatter_batch(
    n_q: Nat,
    n_par: Nat,
    n_oct: Nat,
    n_pts: Nat,
    y_oct: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_par], Fin[n_oct], T_val],
    node_oct_idx: Arr[Fin[n_q], Fin[n_oct]],
    node_par_signs: Arr[Fin[n_q], Fin[n_par], T_val],
    tgt_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_rhs], Fin[n_pts], T_out],
    n_rhs: Nat,
    *,
    accumulate: Const[bool] = False,
):
    """Reconstruct ``q^d`` GL values from positive-octant sectors across RHSs."""
    for b in tgt_gidx.dom:
        for k in y_oct.dom[b]:
            for t in tgt_gidx.dom[b]:
                val = reduce_sum(
                    node_par_signs[t, s] * y_oct[b, k, s, node_oct_idx[t]]
                    for s in y_oct.dom[0, 0]
                )
                if accumulate:
                    pot[k, tgt_gidx[b, t]] += val
                else:
                    pot[k, tgt_gidx[b, t]] = val


@kernel
def pde_stream_case_list1_batch_tiled(
    n_rhs: Nat,
    n_src: Nat,
    n_tgt: Nat,
    n_kg: Nat,
    k_offset: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_rhs], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_tgt], T_val],
    *,
    tile_k: Const[int] = 4,
):
    """Batched dense case-matrix List 1 GEMM sharing ``T_case`` across ``tile_k``
    RHSs.
    """
    for b in tbox_idx.dom:
        for kg in Fin[n_kg]:
            if k_offset >= 0 and k_offset + kg * tile_k + tile_k <= n_rhs:
                for h in u_H.dom[0, 0]:
                    acc = scratch((tile_k,), dtype=T_val)
                    for k0 in acc.dom:
                        acc[k0] = 0.0
                    sbox = sbox_idx[b]
                    for m in src_l2.dom[0, 0]:
                        t_v = T_case[m, h]
                        for ki in acc.dom:
                            acc[ki] += (
                                src_l2[sbox, k_offset + kg * tile_k + ki, m] * t_v
                            )
                    sc = scale[b]
                    tbox = tbox_idx[b]
                    for ko in acc.dom:
                        u_H[tbox, k_offset + kg * tile_k + ko, h] += sc * acc[ko]
