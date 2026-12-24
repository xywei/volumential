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

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_schedule,
    per_box_rescale_native_c,
    zero_array_native_c,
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
    _n_src_e,
    _n_tgt_e,
    _n_slabs_e,
    _n_merge_k_e,
    _n_lam_e,
    _n_sh_e,
    _n_sh_ev_e,
    _n_sh_od_e,
    _n_bw_e,
    _k_rad_e,
    _k_rad_o,
    _n_ch_e,
    _n_ch_re_e,
    _n_ch_im_e,
    _n_exp_e,
    _n_cids_e,
) = dims(
    "n_boxes_e n_g_e n_src_e n_tgt_e n_slabs_e n_merge_k_e n_lam_e "
    "n_sh_e n_sh_ev_e n_sh_od_e n_bw_e k_rad_e k_rad_o n_ch_e "
    "n_ch_re_e n_ch_im_e n_exp_e n_cids_e"
)

_pairs_e = Ragged("pairs_e")
_ring_modes_e = Ragged("ring_modes_e")
_rad_ev_e = Ragged("rad_ev_e")
_rad_od_e = Ragged("rad_od_e")

#: L1-friendly scratch capacities for even/odd packed radial harmonics.
_TILED_SH_HALF_BUCKETS: tuple[int, ...] = (64, 160, 320, 600)
_MAX_TILED_SH_HALF: int = _TILED_SH_HALF_BUCKETS[-1]


def _select_tiled_sh_half_cap(n_sh_ev: int, n_sh_od: int) -> int | None:
    """Return the smallest scratch bucket covering *n_sh_ev* and *n_sh_od*."""
    need = max(int(n_sh_ev), int(n_sh_od))
    for cap in _TILED_SH_HALF_BUCKETS:
        if need <= cap:
            return cap
    return None


_T_val_e = DType("T_val_e", default=Real, kind="floating")
_T_mat_e = DType("T_mat_e", default=Real, kind="floating")
_T_out_e = DType("T_out_e", default=Real, kind="floating")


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
):
    """Box-tiled AVX-512 parity-packed azimuthal M2E (8x az-table reuse)."""
    for g in w_re.dom:
        for j in ring_mode_idx.dom:
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                acc_re = scratch(Fin[tile_b], dtype=_T_out_e)
                acc_im = scratch(Fin[tile_b], dtype=_T_out_e)
                for bi0 in acc_re.dom:
                    acc_re[bi0] = 0.0
                    acc_im[bi0] = 0.0
                for ce in ch_re_idx.dom:
                    c_e = ch_re_idx[ce]
                    ae = let(az_re_t[mu, ce])
                    for bi in acc_re.dom:
                        acc_re[bi] += ae * c_ring_t[g, j, c_e, bi]
                for co in ch_im_idx.dom:
                    c_o = ch_im_idx[co]
                    ao = let(az_im_t[mu, co])
                    for bi2 in acc_im.dom:
                        acc_im[bi2] += ao * c_ring_t[g, j, c_o, bi2]
                for bi_o in acc_re.dom:
                    w_re[g, bi_o, mu] = acc_re[bi_o]
                    w_im[g, bi_o, mu] = acc_im[bi_o]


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
                loc_out[b, sh] += (inv_box_ext * rad_adj[j, sh]) * (
                    d_pos[b, j, c] + sh_z_par[sh] * d_neg[b, j, c]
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


def _build_exp_p2m_sched(dt: np.dtype[Any]) -> Schedule:
    from volumential.fmm.exp_m2l import exp_p2m_volume_kernel

    k = exp_p2m_volume_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_exp_octant_wh_fwd_sched(dt: np.dtype[Any]) -> Schedule:
    from volumential.fmm.exp_m2l import exp_octant_wh_forward_kernel

    k = exp_octant_wh_forward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .expand_reduction(k.wh_buf)
        .parallel(k.p)
        .simd(k.mu)
        .with_host_isa()
    )


def _build_exp_m2m_wh_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    from volumential.fmm.exp_m2l import exp_m2m_apply_wh_kernel

    k = exp_m2m_apply_wh_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.p).with_host_isa()


def _build_exp_l2l_wh_sched(dt: np.dtype[Any]) -> Schedule:
    from volumential.fmm.exp_m2l import exp_l2l_apply_wh_kernel

    k = exp_l2l_apply_wh_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .expand_reduction(k.wh_loc)
        .parallel(k.p)
        .simd(k.mu)
        .with_host_isa()
    )


def _build_exp_octant_wh_bwd_sched(dt: np.dtype[Any]) -> Schedule:
    from volumential.fmm.exp_m2l import exp_octant_wh_backward_kernel

    k = exp_octant_wh_backward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .expand_reduction(k.loc_child)
        .parallel(k.i)
        .simd(k.mu)
        .with_host_isa()
    )


def _build_exp_wigner_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = exp_wigner_rotate_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.r).with_host_isa()


def _build_exp_m2e_radial_sched(dt: np.dtype[Any]) -> Schedule:
    k = exp_m2e_radial_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return (
        Schedule(k, target="c").parallel(k.b).simd(k.c1).simd(k.c2).with_host_isa()
    )


def _build_exp_m2e_radial_tiled_sched(
    dt: np.dtype[Any],
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> Schedule:
    k = exp_m2e_radial_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_sh_half=int(max_sh_half),
    )
    return (
        Schedule(k, target="c").parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()
    )


def _build_exp_m2e_azimuthal_sched(dt: np.dtype[Any]) -> Schedule:
    k = exp_m2e_azimuthal_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_exp_m2e_azimuthal_ring_sched(dt: np.dtype[Any]) -> Schedule:
    k = exp_m2e_azimuthal_ring_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_exp_m2e_azimuthal_tiled_sched(
    dt: np.dtype[Any], tile_b: int = 8
) -> Schedule:
    k = exp_m2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, tile_b=int(tile_b)
    )
    return (
        Schedule(k, target="c").parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()
    )


def _build_exp_e2e_csr_sched(dt: np.dtype[Any]) -> Schedule:
    k = exp_e2e_csr_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_exp_e2e_fp16_csr_sched() -> Schedule:
    k = exp_e2e_fp16_csr_cpu_kernel
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_exp_e2e_merge_sched(dt: np.dtype[Any]) -> Schedule:
    k = exp_e2e_merge_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return Schedule(k, target="c").parallel(k.sl).simd(k.mu).with_host_isa()


def _build_exp_e2e_split_z_sched(dt: np.dtype[Any]) -> Schedule:
    from volumential.fmm.exp_m2l import exp_e2e_split_z_kernel

    k = exp_e2e_split_z_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_exp_e2e_split_y_sched(dt: np.dtype[Any]) -> Schedule:
    from volumential.fmm.exp_m2l import exp_e2e_split_y_kernel

    k = exp_e2e_split_y_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_exp_e2l_azimuthal_sched(dt: np.dtype[Any]) -> Schedule:
    k = exp_e2l_azimuthal_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return Schedule(k, target="c").parallel(k.b).simd(k.c).with_host_isa()


def _build_exp_e2l_azimuthal_ring_sched(dt: np.dtype[Any]) -> Schedule:
    k = exp_e2l_azimuthal_ring_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_exp_e2l_azimuthal_tiled_sched(
    dt: np.dtype[Any], tile_b: int = 8
) -> Schedule:
    k = exp_e2l_azimuthal_tiled_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, tile_b=int(tile_b)
    )
    return (
        Schedule(k, target="c").parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()
    )


def _build_exp_e2l_radial_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    k = exp_e2l_radial_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.sh).with_host_isa()


def _build_exp_e2l_radial_tiled_sched(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> Schedule:
    k = exp_e2l_radial_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_sh_half=int(max_sh_half),
        accumulate=bool(accumulate),
    )
    return (
        Schedule(k, target="c").parallel(k.g).simd(k.bi).simd(k.bi2).with_host_isa()
    )


def _build_exp_l2p_sched(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], accumulate: bool
) -> Schedule:
    from volumential.fmm.exp_m2l import exp_l2p_volume_kernel

    k = exp_l2p_volume_kernel.specialize(
        T_val=val_dt, T_mat=val_dt, T_out=out_dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_exp_list34_sched(dt: np.dtype[Any], accumulate: bool) -> Schedule:
    from volumential.fmm.exp_m2l import exp_list34_csr_kernel

    k = exp_list34_csr_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return Schedule(k, target="c").parallel(k.t).with_host_isa()


def all_exp_native_c_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`exp_m2l` for ISL gates."""
    dt = np.dtype(dtype)
    return (
        _build_exp_p2m_sched(dt),
        _build_exp_octant_wh_fwd_sched(dt),
        _build_exp_m2m_wh_sched(dt, False),
        _build_exp_m2m_wh_sched(dt, True),
        _build_exp_l2l_wh_sched(dt),
        _build_exp_octant_wh_bwd_sched(dt),
        _build_exp_wigner_sched(dt, False),
        _build_exp_wigner_sched(dt, True),
        _build_exp_m2e_radial_sched(dt),
        _build_exp_m2e_radial_tiled_sched(dt, 8),
        _build_exp_m2e_azimuthal_sched(dt),
        _build_exp_m2e_azimuthal_ring_sched(dt),
        _build_exp_m2e_azimuthal_tiled_sched(dt, 8),
        _build_exp_e2e_csr_sched(dt),
        _build_exp_e2e_fp16_csr_sched(),
        _build_exp_e2e_merge_sched(dt),
        _build_exp_e2e_split_z_sched(dt),
        _build_exp_e2e_split_y_sched(dt),
        _build_exp_e2l_azimuthal_sched(dt),
        _build_exp_e2l_azimuthal_ring_sched(dt),
        _build_exp_e2l_azimuthal_tiled_sched(dt, 8),
        _build_exp_e2l_radial_sched(dt, False),
        _build_exp_e2l_radial_sched(dt, True),
        _build_exp_e2l_radial_tiled_sched(dt, False, 8),
        _build_exp_e2l_radial_tiled_sched(dt, True, 8),
        _build_exp_l2p_sched(dt, dt, False),
        _build_exp_l2p_sched(dt, dt, True),
        _build_exp_list34_sched(dt, False),
        _build_exp_list34_sched(dt, True),
    )


@lru_cache(maxsize=8)
def _exp_p2m_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_exp_p2m_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_wh_fwd_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_octant_wh_fwd_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=16)
def _exp_m2m_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_m2m_wh_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _exp_l2l_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_exp_l2l_wh_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_wh_bwd_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_octant_wh_bwd_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=16)
def _exp_wigner_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_wigner_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=8)
def _exp_m2e_rad_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_exp_m2e_radial_sched(np.dtype(dt_str)))


@lru_cache(maxsize=32)
def _exp_m2e_rad_tiled_knl(
    dt_str: str, tile_b: int = 8, max_sh_half: int = _MAX_TILED_SH_HALF
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_m2e_radial_tiled_sched(
            np.dtype(dt_str), int(tile_b), int(max_sh_half)
        )
    )


@lru_cache(maxsize=8)
def _exp_m2e_az_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_m2e_azimuthal_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _exp_m2e_az_ring_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_m2e_azimuthal_ring_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _exp_m2e_az_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_m2e_azimuthal_tiled_sched(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=8)
def _exp_e2e_csr_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_exp_e2e_csr_sched(np.dtype(dt_str)))


@lru_cache(maxsize=4)
def _exp_e2e_fp16_knl() -> NativeCKernel:
    return compile_native_c_schedule(_build_exp_e2e_fp16_csr_sched())


@lru_cache(maxsize=8)
def _exp_e2e_merge_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_exp_e2e_merge_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_e2e_split_z_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_exp_e2e_split_z_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_e2e_split_y_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_exp_e2e_split_y_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _exp_e2l_az_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_e2l_azimuthal_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _exp_e2l_az_ring_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_e2l_azimuthal_ring_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _exp_e2l_az_tiled_knl(dt_str: str, tile_b: int = 8) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_e2l_azimuthal_tiled_sched(np.dtype(dt_str), int(tile_b))
    )


@lru_cache(maxsize=16)
def _exp_e2l_rad_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_e2l_radial_sched(np.dtype(dt_str), bool(accumulate))
    )


@lru_cache(maxsize=64)
def _exp_e2l_rad_tiled_knl(
    dt_str: str,
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_e2l_radial_tiled_sched(
            np.dtype(dt_str), bool(accumulate), int(tile_b), int(max_sh_half)
        )
    )


@lru_cache(maxsize=16)
def _exp_l2p_knl(
    val_dt_str: str, out_dt_str: str, accumulate: bool
) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_l2p_sched(
            np.dtype(val_dt_str), np.dtype(out_dt_str), bool(accumulate)
        )
    )


@lru_cache(maxsize=16)
def _exp_list34_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_exp_list34_sched(np.dtype(dt_str), bool(accumulate))
    )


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


def _mirror_exp_hierarchy_plan(queue: Any, hplan: Any) -> _ExpHierarchyHost:
    cached = getattr(hplan, "_native_c_host", None)
    if cached is not None:
        return cached
    host = _ExpHierarchyHost(
        n_parents=int(hplan.n_parents),
        n_active_children=int(hplan.n_active_children),
        child_ids=_h_arr(queue, hplan.child_ids_dev),
        child_valid=_h_arr(queue, hplan.child_valid_dev),
        parent_local_ids=_h_arr(queue, hplan.parent_local_ids_dev),
        active_child_parent=_h_arr(queue, hplan.active_child_parent_dev),
        active_child_oct=_h_arr(queue, hplan.active_child_oct_dev),
        active_child_dst=_h_arr(queue, hplan.active_child_dst_dev),
        t_m2m=_h_arr(queue, hplan.t_m2m_dev),
        t_l2l_val=_h_arr(queue, hplan.t_l2l_val_dev),
        t_l2l_row=_h_arr(queue, hplan.t_l2l_row_dev),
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
) -> None:
    """Execute diagonal E2E CSR shift-and-accumulate in Native-C."""
    if v_re.size == 0:
        return
    if sbox.size == 0:
        zero_array_native_c(v_re)
        zero_array_native_c(v_im)
        return
    pair_sbox = Rows(sbox, offsets=starts)
    pair_cid = Rows(cid, offsets=starts)
    if use_fp16_storage:
        wr_b, wr_s = per_box_rescale_native_c(w_re)
        wi_b, wi_s = per_box_rescale_native_c(w_im)
        _exp_e2e_fp16_knl()(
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
    _exp_e2e_csr_knl(np.dtype(v_re.dtype).str)(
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
) -> None:
    """Run 8-point octant Walsh--Hadamard M2M directly on host NumPy buffers."""
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0:
        return
    dt = np.dtype(mp_parent.dtype)
    n_sh = int(mp_parent.shape[1])
    wh_buf = scratch_pool.get("exp_wh_buf", (hplan.n_parents, 8, n_sh), dt)
    _exp_wh_fwd_knl(dt.str)(
        mpole_child=mp_child,
        child_ids=hplan.child_ids,
        child_valid=hplan.child_valid,
        wh_signs=wh_signs,
        wh_buf=wh_buf,
    )
    _exp_m2m_knl(dt.str, True)(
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
) -> None:
    """Run 8-point octant Walsh--Hadamard L2L directly on host NumPy buffers."""
    hplan = _mirror_exp_hierarchy_plan(queue, hplan_dev)
    if hplan.n_parents == 0 or hplan.n_active_children == 0:
        return
    dt = np.dtype(loc_child.dtype)
    n_sh = int(loc_child.shape[1])
    wh_loc = scratch_pool.get("exp_wh_loc", (hplan.n_parents, 8, n_sh), dt)
    _exp_l2l_knl(dt.str)(
        loc_parent=loc_parent,
        src_parent=hplan.parent_local_ids,
        t_l2l_val=hplan.t_l2l_val,
        t_l2l_row=hplan.t_l2l_row,
        wh_loc=wh_loc,
    )
    _exp_wh_bwd_knl(dt.str)(
        wh_loc=wh_loc,
        wh_signs=wh_signs,
        child_parent_idx=hplan.active_child_parent,
        child_oct=hplan.active_child_oct,
        child_dst=hplan.active_child_dst,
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
    case_mats: np.ndarray,
    starts: np.ndarray,
    sbox: np.ndarray,
    case_ids: np.ndarray,
    scales: np.ndarray,
    dst_idx: np.ndarray,
    y_out: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Run ``exp_list34_csr_kernel`` directly on host NumPy buffers."""
    if dst_idx.size == 0 or y_out.size == 0:
        return
    _exp_list34_knl(np.dtype(y_out.dtype).str, bool(accumulate))(
        x_src=x_src,
        case_mats=case_mats,
        pair_sbox=Rows(sbox, offsets=starts),
        pair_case=Rows(case_ids, offsets=starts),
        pair_scale=Rows(scales, offsets=starts),
        dst_idx=dst_idx,
        y_out=y_out,
    )


def run_exp_level_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    use_fp16_e2e: bool,
    scratch_pool: HostScratchPool,
) -> None:
    """Execute 3D ``M2E -> E2E (6 cones) -> E2L`` on host NumPy arrays."""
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

    wig_ow = _exp_wigner_knl(dt_str, False)
    wig_acc = _exp_wigner_knl(dt_str, True)
    m2e_rad = _exp_m2e_rad_knl(dt_str)
    m2e_az_ring = _exp_m2e_az_ring_knl(dt_str)
    e2l_az_ring = _exp_e2l_az_ring_knl(dt_str)
    e2l_ow = _exp_e2l_rad_knl(dt_str, False)
    e2l_acc = _exp_e2l_rad_knl(dt_str, True)

    tile_b = 8
    sh_cap = _select_tiled_sh_half_cap(
        int(ops.ev_sh_flat.size), int(ops.od_sh_flat.size)
    )
    can_tile = n_b >= tile_b and sh_cap is not None
    n_g = n_b // tile_b if can_tile else 0
    n_main = n_g * tile_b
    n_rem = n_b - n_main

    if can_tile:
        assert sh_cap is not None
        m2e_rad_t = _exp_m2e_rad_tiled_knl(dt_str, tile_b, sh_cap)
        m2e_az_t = _exp_m2e_az_tiled_knl(dt_str, tile_b)
        e2l_az_t = _exp_e2l_az_tiled_knl(dt_str, tile_b)
        e2l_ow_t = _exp_e2l_rad_tiled_knl(dt_str, False, tile_b, sh_cap)
        e2l_acc_t = _exp_e2l_rad_tiled_knl(dt_str, True, tile_b, sh_cap)
        c_pos_t = scratch_pool.get("exp_c_pos_t", (n_g, n_lam, n_ch, tile_b), dt)
        c_neg_t = scratch_pool.get("exp_c_neg_t", (n_g, n_lam, n_ch, tile_b), dt)
        d_pos_t = scratch_pool.get("exp_d_pos_t", (n_g, n_lam, n_ch, tile_b), dt)
        d_neg_t = scratch_pool.get("exp_d_neg_t", (n_g, n_lam, n_ch, tile_b), dt)
    else:
        m2e_rad_t = None
        m2e_az_t = None
        e2l_az_t = None
        e2l_ow_t = None
        e2l_acc_t = None
        c_pos_t = None
        c_neg_t = None
        d_pos_t = None
        d_neg_t = None

    if n_rem > 0:
        c_pos_rem = scratch_pool.get("exp_c_pos", (n_rem, n_lam, n_ch), dt)
        c_neg_rem = scratch_pool.get("exp_c_neg", (n_rem, n_lam, n_ch), dt)
        d_pos_rem = scratch_pool.get("exp_d_pos", (n_rem, n_lam, n_ch), dt)
        d_neg_rem = scratch_pool.get("exp_d_neg", (n_rem, n_lam, n_ch), dt)
    else:
        c_pos_rem = None
        c_neg_rem = None
        d_pos_rem = None
        d_neg_rem = None

    rot_tmp = scratch_pool.get("exp_rot_tmp", (n_b, n_sh), dt)
    loc_rot = scratch_pool.get("exp_loc_rot", (n_b, n_sh), dt)

    for ax in range(3):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mp_frame = mp_lev
        else:
            w_fwd = ops.w_z2y if ax == 1 else ops.w_z2x
            wig_ow(inp=mp_lev, w_val=w_fwd, w_col=ops.w_col, out=rot_tmp)
            mp_frame = rot_tmp

        if can_tile:
            assert m2e_rad_t is not None
            assert c_pos_t is not None and c_neg_t is not None
            m2e_rad_t(
                mpole=mp_frame[:n_main].reshape(n_g, tile_b, n_sh),
                ev_id=ops.ev_id_rows,
                od_id=ops.od_id_rows,
                ev_sh_flat=ops.ev_sh_flat,
                od_sh_flat=ops.od_sh_flat,
                rad_ev_val=ops.rad_m2e_ev,
                rad_od_val=ops.rad_m2e_od,
                c_pos_t=c_pos_t,
                c_neg_t=c_neg_t,
            )
        if n_rem > 0:
            assert c_pos_rem is not None and c_neg_rem is not None
            m2e_rad(
                mpole=mp_frame[n_main:],
                rad_even_val=ops.rad_even_val,
                rad_even_col=ops.rad_even_col,
                rad_odd_val=ops.rad_odd_val,
                rad_odd_col=ops.rad_odd_col,
                c_pos=c_pos_rem,
                c_neg=c_neg_rem,
            )

        n_exp_ax = ops.rule.mode_counts_by_axis[ax]
        w_re = scratch_pool.get("exp_w_re", (n_b, n_exp_ax), dt)
        w_im = scratch_pool.get("exp_w_im", (n_b, n_exp_ax), dt)
        v_re = scratch_pool.get("exp_v_re", (n_b, n_exp_ax), dt)
        v_im = scratch_pool.get("exp_v_im", (n_b, n_exp_ax), dt)

        for cone_id, c_t, d_t, c_rem, d_rem, is_active in (
            (cone_pos, c_pos_t, d_pos_t, c_pos_rem, d_pos_rem, has_pos),
            (cone_neg, c_neg_t, d_neg_t, c_neg_rem, d_neg_rem, has_neg),
        ):
            if not is_active:
                if d_t is not None:
                    zero_array_native_c(d_t)
                if d_rem is not None:
                    zero_array_native_c(d_rem)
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
                    w_re=w_re[:n_main].reshape(n_g, tile_b, n_exp_ax),
                    w_im=w_im[:n_main].reshape(n_g, tile_b, n_exp_ax),
                )
            if n_rem > 0:
                assert c_rem is not None
                m2e_az_ring(
                    c_ring=c_rem,
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_re=ops.az_m2e_re_p[ax],
                    az_im=ops.az_m2e_im_p[ax],
                    w_re=w_re[n_main:],
                    w_im=w_im[n_main:],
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
                _exp_e2e_merge_knl(dt_str)(
                    w_re=w_re,
                    w_im=w_im,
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
                )
                _exp_e2e_split_z_knl(dt_str)(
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
                    v_re=v_re,
                    v_im=v_im,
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
                _exp_e2e_merge_knl(dt_str)(
                    w_re=w_re,
                    w_im=w_im,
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
                )
                _exp_e2e_split_y_knl(dt_str)(
                    q_re=q_re,
                    q_im=q_im,
                    tgt_slab=ms_y.tgt_slab,
                    tgt_x_id=ms_y.tgt_x_id,
                    x_re=ms_y.split_x_re,
                    x_im=ms_y.split_x_im,
                    v_re=v_re,
                    v_im=v_im,
                )
            else:
                csr_c = plan_lv.direct_cones[cone_id]
                _run_exp_e2e_csr_native_c(
                    w_re,
                    w_im,
                    ops.shift_re[cone_id],
                    ops.shift_im[cone_id],
                    csr_c.starts,
                    csr_c.sbox,
                    csr_c.cid,
                    v_re,
                    v_im,
                    use_fp16_storage=use_fp16_e2e,
                )

            if can_tile:
                assert e2l_az_t is not None and d_t is not None
                e2l_az_t(
                    v_re=v_re[:n_main].reshape(n_g, tile_b, n_exp_ax),
                    v_im=v_im[:n_main].reshape(n_g, tile_b, n_exp_ax),
                    ring_mode_idx=ops.ring_mode_rows[ax],
                    ch_re_idx=ops.ch_re_idx,
                    ch_im_idx=ops.ch_im_idx,
                    az_adj_re_t=ops.az_e2l_re_pt[ax],
                    az_adj_im_t=ops.az_e2l_im_pt[ax],
                    d_ring_t=d_t,
                )
            if n_rem > 0:
                assert d_rem is not None
                e2l_az_ring(
                    v_re=v_re[n_main:],
                    v_im=v_im[n_main:],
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
                    loc_out=loc_lev[:n_main].reshape(n_g, tile_b, n_sh),
                )
            if n_rem > 0:
                assert d_pos_rem is not None and d_neg_rem is not None
                e2l_acc(
                    d_pos=d_pos_rem,
                    d_neg=d_neg_rem,
                    rad_adj=ops.rad_e2l_val,
                    sh_to_ch=ops.sh_to_ch,
                    sh_z_par=ops.sh_z_par,
                    inv_box_ext=inv_b,
                    loc_out=loc_lev[n_main:],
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
                    loc_out=loc_rot[:n_main].reshape(n_g, tile_b, n_sh),
                )
            if n_rem > 0:
                assert d_pos_rem is not None and d_neg_rem is not None
                e2l_ow(
                    d_pos=d_pos_rem,
                    d_neg=d_neg_rem,
                    rad_adj=ops.rad_e2l_val,
                    sh_to_ch=ops.sh_to_ch,
                    sh_z_par=ops.sh_z_par,
                    inv_box_ext=inv_b,
                    loc_out=loc_rot[n_main:],
                )
            w_inv = ops.w_y2z if ax == 1 else ops.w_x2z
            wig_acc(inp=loc_rot, w_val=w_inv, w_col=ops.w_col, out=loc_lev)


__all__ = [
    "all_exp_native_c_schedules",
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
    "exp_wigner_rotate_cpu_kernel",
    "run_exp_l2l_native_c",
    "run_exp_l2p_native_c",
    "run_exp_level_m2l_native_c",
    "run_exp_list34_csr_native_c",
    "run_exp_m2m_native_c",
    "run_exp_p2m_native_c",
]
