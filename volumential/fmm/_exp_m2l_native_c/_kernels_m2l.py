# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Natural-boundary M2L, Wigner, and row-transfer kernels for 3D :mod:`exp_m2l`.

Shares canonical E2E and dynamic-scratch tiled M2E/E2L ``@kernel`` definitions
directly with :mod:`volumential.fmm.taylor_m2l._native_c._kernels`, keeping
only the solid-harmonic-specific Wigner rotation, row transfer, and untiled
small-box helpers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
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

from volumential.fmm.taylor_m2l._native_c._kernels import (
    taylor_bessel_e2l_azimuthal_tiled_cpu_kernel,
    taylor_bessel_e2l_radial_tiled_cpu_kernel,
    taylor_bessel_m2e_azimuthal_tiled_cpu_kernel,
    taylor_bessel_m2e_radial_tiled_cpu_kernel,
    taylor_e2e_merge_cpu_kernel,
    taylor_e2e_precomp_csr_cpu_kernel,
    taylor_e2e_precomp_fp16_csr_cpu_kernel,
)
from volumential.fmm.taylor_m2l.kernels import _unpack_fp16_expr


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

#: Backward-compatible scratch bucket constants (tiled M2L now uses dynamic scratch).
_TILED_SH_HALF_BUCKETS: tuple[int, ...] = (64, 160, 320, 600)
_MAX_TILED_SH_HALF: int = _TILED_SH_HALF_BUCKETS[-1]
_TILED_CH_HALF_BUCKETS: tuple[int, ...] = (32, 64, 128)
_DEFAULT_TILED_CH_HALF: int = _TILED_CH_HALF_BUCKETS[0]
_WIGNER_SH_BUCKETS: tuple[int, ...] = (128, 400, 700, 1400)
_DEFAULT_WIGNER_SH: int = _WIGNER_SH_BUCKETS[1]
_RSR_SH_BUCKETS: tuple[int, ...] = (128, 400, 700, 1400, 2704)
_MAX_RSR_SH: int = _RSR_SH_BUCKETS[-1]
_CYCLIC_SH_BUCKETS: tuple[int, ...] = (128, 400, 700, 1400, 2500)
_MAX_CYCLIC_SH: int = _CYCLIC_SH_BUCKETS[-1]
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


def _select_cap(need: int, buckets: tuple[int, ...]) -> int | None:
    """Return the smallest bucket in *buckets* covering *need*, or ``None``."""
    for cap in buckets:
        if need <= cap:
            return cap
    return None


def _select_tiled_sh_half_cap(n_sh_ev: int, n_sh_od: int) -> int | None:
    """Return the smallest scratch bucket covering *n_sh_ev* and *n_sh_od*."""
    return _select_cap(max(int(n_sh_ev), int(n_sh_od)), _TILED_SH_HALF_BUCKETS)


def _select_tiled_ch_half_cap(n_ch_re: int, n_ch_im: int) -> int | None:
    """Return the smallest scratch bucket covering *n_ch_re* and *n_ch_im*."""
    return _select_cap(max(int(n_ch_re), int(n_ch_im)), _TILED_CH_HALF_BUCKETS)


def _select_wigner_sh_cap(n_sh: int) -> int | None:
    """Return the smallest L1 scratch bucket covering *n_sh* for tiled Wigner."""
    return _select_cap(int(n_sh), _WIGNER_SH_BUCKETS)


def _select_rsr_sh_cap(n_sh: int) -> int | None:
    """Return the smallest L1/L2 scratch bucket covering *n_sh*."""
    return _select_cap(int(n_sh), _RSR_SH_BUCKETS)


def _select_cyclic_sh_cap(n_sh: int) -> tuple[int, int] | None:
    """Return ``(max_sh, tile_p)`` for fused cyclic CPU RSR covering *n_sh*."""
    cap = _select_cap(int(n_sh), _CYCLIC_SH_BUCKETS)
    return None if cap is None else (cap, 8 if cap <= 1400 else 4)


def _select_gpu_cyclic_deg_cap(
    order: int, dt: np.dtype[Any]
) -> tuple[int, int] | None:
    """Return the smallest GPU ``__local`` ``(n_deg_cap, n_ch_cap)`` bucket."""
    buckets = (
        _GPU_CYCLIC_DEG_BUCKETS_F32
        if dt == np.dtype(np.float32)
        else _GPU_CYCLIC_DEG_BUCKETS_F64
    )
    need_deg, need_ch = int(order) + 1, 2 * int(order) + 1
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
    accumulate: Const[bool] = False,
    use_l1_tile: Const[bool] = True,
):
    """Unified AVX-512 block-diagonal Wigner rotation (dynamic-scratch or direct)."""
    for g in out.dom:
        if use_l1_tile:
            inp_t = scratch((w_val.dom[0], Fin[tile_b]), dtype=_T_val_e)
            out_t = scratch((w_val.dom[0], Fin[tile_b]), dtype=_T_out_e)
            for s0 in w_val.dom[0]:
                for bi_l in out.dom[g]:
                    inp_t[s0, bi_l] = inp[g, bi_l, s0]
                    out_t[s0, bi_l] = 0.0
            for k in w_val.dom:
                for r in w_val.dom[k]:
                    wv = let(w_val[k, r])
                    wc = w_col[k, r]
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


# Canonical shared kernels from taylor_m2l._native_c._kernels
exp_m2e_radial_tiled_cpu_kernel = taylor_bessel_m2e_radial_tiled_cpu_kernel
exp_m2e_azimuthal_tiled_cpu_kernel = taylor_bessel_m2e_azimuthal_tiled_cpu_kernel
exp_e2l_azimuthal_tiled_cpu_kernel = taylor_bessel_e2l_azimuthal_tiled_cpu_kernel
exp_e2l_radial_tiled_cpu_kernel = (
    taylor_bessel_e2l_radial_tiled_cpu_kernel.specialize(neg_odd=False)
)
exp_e2e_csr_cpu_kernel = taylor_e2e_precomp_csr_cpu_kernel
exp_e2e_fp16_csr_cpu_kernel = taylor_e2e_precomp_fp16_csr_cpu_kernel
exp_e2e_merge_cpu_kernel = taylor_e2e_merge_cpu_kernel

# Backward-compatible specialized aliases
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

__all__ = ["_unpack_fp16_expr"]
