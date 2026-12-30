# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Natural-boundary M2L, Wigner, and row-transfer kernels for 3D :mod:`exp_m2l`.

Unifies tiled/untiled Wigner rotations, row copy/accumulate transfers, and
parity-packed azimuthal M2E/E2L sweeps via compile-time ``Const[...]`` flags
while retiring the hand-written ``flush_fp32_subnormals_cpu_kernel`` in favor
of Loopty's native scoped :meth:`~loopty.Schedule.with_ftz`.
"""

from __future__ import annotations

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
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import bit_and, exp2, rshift, where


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
) = dims(
    "n_boxes_e n_g_e n_gp_e n_gp8_e n_par_e n_par8_e n_par_box_e n_ch_box_e "
    "n_act_ch_e n_src_e n_tgt_e n_slabs_e n_merge_k_e n_lam_e n_sh_e "
    "n_sh_ev_e n_sh_od_e n_deg_e n_bw_e k_rad_e "
    "k_rad_o n_ch_e n_ch_re_e n_ch_im_e n_exp_e n_cids_e"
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
def _exp_rows_transfer_cpu_kernel(
    src: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_val_e],
    dst: Arr[Fin[_n_boxes_e], Fin[_n_sh_e], _T_out_e],
    *,
    accumulate: Const[bool] = False,
):
    """Copy or accumulate a contiguous ``(n_boxes, n_sh)`` expansion slice."""
    for b in dst.dom:
        for s in dst.dom[b]:
            if accumulate:
                dst[b, s] += src[b, s]
            else:
                dst[b, s] = src[b, s]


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
    use_l1_tile: Const[bool] = True,
):
    """Unified AVX-512 block-diagonal Wigner rotation (L1-tiled or direct)."""
    for g in out.dom:
        if use_l1_tile:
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
        else:
            for bi_d in out.dom[g]:
                if not accumulate:
                    for r0 in out.dom[g, bi_d]:
                        out[g, bi_d, r0] = 0.0
                for k_d in w_val.dom:
                    for r_d in out.dom[g, bi_d]:
                        out[g, bi_d, r_d] += (
                            w_val[k_d, r_d] * inp[g, bi_d, w_col[k_d, r_d]]
                        )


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
    use_l1_pack: Const[bool] = True,
):
    """Unified parity-packed azimuthal M2E (L1-packed tiled or direct)."""
    for g in w_re.dom:
        if use_l1_pack:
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
    """Unified parity-packed adjoint azimuthal E2L (``tile_b=8`` or ``1``)."""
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


# Backward-compatible specialized aliases for retired splinter clones
_exp_copy_rows_cpu_kernel = _exp_rows_transfer_cpu_kernel.specialize(
    accumulate=False
)
_exp_accum_rows_cpu_kernel = _exp_rows_transfer_cpu_kernel.specialize(
    accumulate=True
)
exp_wigner_rotate_cpu_kernel = exp_wigner_rotate_tiled_cpu_kernel.specialize(
    tile_b=1, use_l1_tile=False
)
exp_m2e_azimuthal_ring_cpu_kernel = exp_m2e_azimuthal_tiled_cpu_kernel.specialize(
    tile_b=1, use_l1_pack=False
)
exp_e2l_azimuthal_ring_cpu_kernel = exp_e2l_azimuthal_tiled_cpu_kernel.specialize(
    tile_b=1
)
exp_e2l_azimuthal_cpu_kernel = exp_e2l_azimuthal_tiled_cpu_kernel.specialize(
    tile_b=1
)
