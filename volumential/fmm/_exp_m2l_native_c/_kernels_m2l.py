# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Natural-boundary M2L, Wigner, and row-transfer kernels for 3D :mod:`exp_m2l`."""

from __future__ import annotations

from functools import partial
from typing import Any

import loopty as lt
import numpy as np
from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch

from volumential.fmm.exp_m2l.kernels import (
    exp_e2l_radial_kernel as exp_e2l_radial_cpu_kernel,
    exp_m2e_radial_kernel as exp_m2e_radial_cpu_kernel,
    exp_wigner_rotate_kernel as exp_wigner_rotate_cpu_kernel,
)
from volumential.fmm.taylor_m2l._native_c import _kernels as _tkc
from volumential.fmm.taylor_m2l.kernels import _unpack_fp16_expr


(
    _n_boxes_e, _n_g_e, _n_gp_e, _n_par_e, _n_par_box_e, _n_ch_box_e,
    _n_act_ch_e, _n_lam_e, _n_sh_e, _n_deg_e, _n_bw_e, _n_ch_e, _n_exp_e,
) = lt.dims(
    "n_boxes_e n_g_e n_gp_e n_par_e n_par_box_e n_ch_box_e n_act_ch_e "
    "n_lam_e n_sh_e n_deg_e n_bw_e n_ch_e n_exp_e"
)
(
    _rsr_nnz_dyt_e, _rsr_nnz_dy_e, _rsr_nnz_z_e, _rsr_nnz_ev_e, _rsr_nnz_od_e,
    _rsr_par_ch_e, _rsr_nnz_c_e, _rsr_nnz_ct_e, _rsr_nnz_tz_e, _rsr_nnz_tzev_e,
    _rsr_nnz_tzod_e, _rsr_slot_e,
) = (
    lt.Ragged(f"rsr_{s}_e") for s in (
        "nnz_dyt", "nnz_dy", "nnz_z", "nnz_ev", "nnz_od", "par_ch",
        "nnz_c", "nnz_ct", "nnz_tz", "nnz_tzev", "nnz_tzod", "slot",
    )
)
_T_val_e, _T_mat_e, _T_out_e = (
    lt.DType(f"T_{k}_e", default=lt.Real, kind="floating")
    for k in ("val", "mat", "out")
)
_NB, _NG, _LM, _SH = Fin[_n_boxes_e], Fin[_n_g_e], Fin[_n_lam_e], Fin[_n_sh_e]
_BW, _CH, _EX = Fin[_n_bw_e], Fin[_n_ch_e], Fin[_n_exp_e]
_TILED_SH_HALF_BUCKETS = (64, 160, 320, 600)
_TILED_CH_HALF_BUCKETS = (32, 64, 128)
_WIGNER_SH_BUCKETS = (128, 400, 700, 1400)
_RSR_SH_BUCKETS = (128, 400, 700, 1400, 2704)
_CYCLIC_SH_BUCKETS = (128, 400, 700, 1400, 2500)
_MAX_TILED_SH_HALF, _DEFAULT_TILED_CH_HALF = _TILED_SH_HALF_BUCKETS[-1], 32
_DEFAULT_WIGNER_SH, _MAX_RSR_SH, _MAX_CYCLIC_SH = 400, 2704, 2500
_GPU_CYCLIC_DEG_BUCKETS_F64 = ((11, 21), (15, 29), (19, 37))
_GPU_CYCLIC_DEG_BUCKETS_F32 = (*_GPU_CYCLIC_DEG_BUCKETS_F64, (25, 49))


def _cap(*vals: int, buckets: tuple[int, ...]) -> int | None:
    need = max(int(v) for v in vals)
    return next((c for c in buckets if need <= c), None)


_select_tiled_sh_half_cap = partial(_cap, buckets=_TILED_SH_HALF_BUCKETS)
_select_tiled_ch_half_cap = partial(_cap, buckets=_TILED_CH_HALF_BUCKETS)
_select_wigner_sh_cap = partial(_cap, buckets=_WIGNER_SH_BUCKETS)
_select_rsr_sh_cap = partial(_cap, buckets=_RSR_SH_BUCKETS)


def _select_cyclic_sh_cap(n_sh: int) -> tuple[int, int] | None:
    c = _cap(n_sh, buckets=_CYCLIC_SH_BUCKETS)
    return None if c is None else (c, 8 if c <= 1400 else 4)


def _select_gpu_cyclic_deg_cap(
    order: int, dt: np.dtype[Any]
) -> tuple[int, int] | None:
    bs = (
        _GPU_CYCLIC_DEG_BUCKETS_F32
        if dt == np.dtype(np.float32) else _GPU_CYCLIC_DEG_BUCKETS_F64
    )
    nd, nc = int(order) + 1, 2 * int(order) + 1
    return next(((dc, cc) for dc, cc in bs if nd <= dc and nc <= cc), None)


@kernel
def _exp_rows_transfer_cpu_kernel(
    src: Arr[_NB, _SH, _T_val_e], dst: Arr[_NB, _SH, _T_out_e],
    *, accumulate: Const[bool] = False,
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
    inp: Arr[_NG, Fin[tile_b], _SH, _T_val_e],  # noqa: F821
    w_val: Arr[_BW, _SH, _T_mat_e], w_col: Arr[_BW, _SH, _SH],
    out: Arr[_NG, Fin[tile_b], _SH, _T_out_e],  # noqa: F821
    *, tile_b: Const[int] = 8, accumulate: Const[bool] = False,
):
    """L1-tiled AVX-512 block-diagonal Wigner rotation."""
    for g in out.dom:
        inp_t = scratch((w_val.dom[0], Fin[tile_b]), dtype=_T_val_e)
        out_t = scratch((w_val.dom[0], Fin[tile_b]), dtype=_T_out_e)
        for s0 in w_val.dom[0]:
            for bi_l in out.dom[g]:
                inp_t[s0, bi_l], out_t[s0, bi_l] = inp[g, bi_l, s0], 0.0
        for k in w_val.dom:
            for r in w_val.dom[k]:
                wv, wc = let(w_val[k, r]), w_col[k, r]
                for bi in out.dom[g]:
                    out_t[r, bi] += wv * inp_t[wc, bi]
        for r_o in w_val.dom[0]:
            for bi_o in out.dom[g]:
                if accumulate:
                    out[g, bi_o, r_o] += out_t[r_o, bi_o]
                else:
                    out[g, bi_o, r_o] = out_t[r_o, bi_o]


@kernel
def exp_m2e_azimuthal_cpu_kernel(
    c_ring: Arr[_NB, _LM, _CH, _T_val_e], ring_of_mode: Arr[_EX, _LM],
    az_re_t: Arr[_EX, _CH, _T_mat_e], az_im_t: Arr[_EX, _CH, _T_mat_e],
    w_re: Arr[_NB, _EX, _T_out_e], w_im: Arr[_NB, _EX, _T_out_e],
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


exp_m2e_radial_tiled_cpu_kernel = _tkc.taylor_bessel_m2e_radial_tiled_cpu_kernel
exp_m2e_azimuthal_tiled_cpu_kernel = (
    _tkc.taylor_bessel_m2e_azimuthal_tiled_cpu_kernel
)
exp_e2l_azimuthal_tiled_cpu_kernel = (
    _tkc.taylor_bessel_e2l_azimuthal_tiled_cpu_kernel
)
exp_e2l_radial_tiled_cpu_kernel = (
    _tkc.taylor_bessel_e2l_radial_tiled_cpu_kernel.specialize(neg_odd=False)
)
exp_e2e_csr_cpu_kernel = _tkc.taylor_e2e_precomp_csr_cpu_kernel
exp_e2e_fp16_csr_cpu_kernel = _tkc.taylor_e2e_precomp_fp16_csr_cpu_kernel
exp_e2e_merge_cpu_kernel = _tkc.taylor_e2e_merge_cpu_kernel
_exp_copy_rows_cpu_kernel = _exp_rows_transfer_cpu_kernel.specialize(
    accumulate=False
)
_exp_accum_rows_cpu_kernel = _exp_rows_transfer_cpu_kernel.specialize(
    accumulate=True
)
exp_m2e_azimuthal_ring_cpu_kernel = exp_m2e_azimuthal_tiled_cpu_kernel.specialize(
    tile_b=1, use_l1_pack=False
)
exp_e2l_azimuthal_ring_cpu_kernel = (
    exp_e2l_azimuthal_tiled_cpu_kernel.specialize(tile_b=1)
)
exp_e2l_azimuthal_cpu_kernel = exp_e2l_azimuthal_ring_cpu_kernel
__all__ = [
    "_unpack_fp16_expr", "exp_e2l_radial_cpu_kernel",
    "exp_m2e_radial_cpu_kernel", "exp_wigner_rotate_cpu_kernel",
]
