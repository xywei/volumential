# SPDX-License-Identifier: MIT
"""Checked dtype-polymorphic Loopty LIR high-frequency 3D wideband kernels.

Replaces ``@loopty.foreign`` Stockham FFT FFI with direct checked Loopty
sub-``@kernel`` calls to :func:`volumential.fmm._wideband_core.fft_235_row_sub`,
reuses :func:`._lir_p2p.p2p_pair_add_3d_sub` for near-field List-3/List-4
fallback (eliminating ~160 LOC of duplicated P2P math), and specializes cleanly
across ``float64`` (``complex128``) and ``float32`` (``complex64``) buffers.
"""

from __future__ import annotations

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, local_scratch
from loopty.math import cos, exp, sin, sqrt

from ._lir_p2p import p2p_pair_add_3d_sub
from volumential.fmm._wideband_core import fft_235_row_sub


(
    _n_par_hi,
    _n_ch_hi,
    _n_th_c_hi,
    _n_ph_c_hi,
    _n_th_p_hi,
    _n_ph_p_hi,
    _n_lc1_hi,
    _half_p_hi,
    _half_c_hi,
    _n_pc1_hi,
    _nm_c_hi,
    _n_ell_hi,
    _n_leaf_hi,
    _n_ptr_hi,
    _n_edge_hi,
    _n_box_hi,
    _n_src_hi,
    _n_tgt_hi,
    _n_cr_hi,
    _n_dip_hi,
    _n_grad_hi,
    _n_dir_hi,
    _n_loc_hi,
) = dims(
    "n_par_hi n_ch_hi n_th_c_hi n_ph_c_hi n_th_p_hi n_ph_p_hi "
    "n_lc1_hi half_p_hi half_c_hi n_pc1_hi nm_c_hi n_ell_hi n_leaf_hi "
    "n_ptr_hi n_edge_hi n_box_hi n_src_hi n_tgt_hi n_cr_hi n_dip_hi "
    "n_grad_hi n_dir_hi n_loc_hi"
)

_T_hi = DType("T_hi", default=Real, kind="floating")


# ---------------------------------------------------------------------------
# 1. High-Frequency M2M, L2L & Low<->High Crossover Bridges (Pure Loopty)
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _polar_transfer_3d_sub(
    l_c: np.int32,  # pyright: ignore
    scale_in: Real,  # pyright: ignore
    t_even: Arr[Fin[_n_lc1_hi], Fin[_half_p_hi], Fin[_half_c_hi], Real],  # pyright: ignore
    t_odd: Arr[Fin[_n_lc1_hi], Fin[_half_p_hi], Fin[_half_c_hi], Real],  # pyright: ignore
    spec_in_r: Arr[Fin[_n_th_c_hi], Fin[_n_ph_c_hi], Real],  # pyright: ignore
    spec_in_i: Arr[Fin[_n_th_c_hi], Fin[_n_ph_c_hi], Real],  # pyright: ignore
    spec_out_r: Arr[Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    spec_out_i: Arr[Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
):
    """Equatorial even/odd Legendre polar interpolation or anterpolation."""
    ev_r = local_scratch((_half_c_hi,), Real, init=0.0)
    ev_i = local_scratch((_half_c_hi,), Real, init=0.0)
    od_r = local_scratch((_half_c_hi,), Real, init=0.0)
    od_i = local_scratch((_half_c_hi,), Real, init=0.0)
    for it in Fin[_n_th_p_hi]:
        for q in Fin[_n_ph_p_hi]:
            spec_out_r[it, q] = 0.0
            spec_out_i[it, q] = 0.0
    for m in range(-l_c, l_c + 1):
        am = -m if m < 0 else m
        bi_ = m + _n_ph_c_hi if m < 0 else m
        bo_ = m + _n_ph_p_hi if m < 0 else m
        for j in Fin[_half_c_hi]:
            ar = spec_in_r[j, bi_] * scale_in
            ai = spec_in_i[j, bi_] * scale_in
            br = spec_in_r[_n_th_c_hi - 1 - j, bi_] * scale_in
            bi = spec_in_i[_n_th_c_hi - 1 - j, bi_] * scale_in
            ev_r[j] = 0.5 * (ar + br)
            ev_i[j] = 0.5 * (ai + bi)
            od_r[j] = 0.5 * (ar - br)
            od_i[j] = 0.5 * (ai - bi)
        for i in Fin[_half_p_hi]:
            yer = 0.0
            yei = 0.0
            yor = 0.0
            yoi = 0.0
            for j in Fin[_half_c_hi]:
                re = t_even[am, i, j]
                ro = t_odd[am, i, j]
                yer += re * ev_r[j]
                yei += re * ev_i[j]
                yor += ro * od_r[j]
                yoi += ro * od_i[j]
            spec_out_r[i, bo_] = yer + yor
            spec_out_i[i, bo_] = yei + yoi
            spec_out_r[_n_th_p_hi - 1 - i, bo_] = yer - yor
            spec_out_i[_n_th_p_hi - 1 - i, bo_] = yei - yoi


@kernel(non_polyhedral=True)
def eval_m2m_high_3d_lir(
    parent_children_loc: Arr[Fin[_n_par_hi], Fin[8], np.int32],  # pyright: ignore
    l_c: np.int32,  # pyright: ignore
    i_even: Arr[Fin[_n_lc1_hi], Fin[_half_p_hi], Fin[_half_c_hi], Real],  # pyright: ignore
    i_odd: Arr[Fin[_n_lc1_hi], Fin[_half_p_hi], Fin[_half_c_hi], Real],  # pyright: ignore
    sh_r: Arr[Fin[8], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    sh_i: Arr[Fin[8], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    fc_r: Arr[Fin[_n_ch_hi], Fin[_n_th_c_hi], Fin[_n_ph_c_hi], _T_hi],  # pyright: ignore
    fc_i: Arr[Fin[_n_ch_hi], Fin[_n_th_c_hi], Fin[_n_ph_c_hi], _T_hi],  # pyright: ignore
    fp_r: Arr[Fin[_n_par_hi], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], _T_hi],  # pyright: ignore
    fp_i: Arr[Fin[_n_par_hi], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], _T_hi],  # pyright: ignore
):
    """High-frequency 3D M2M: Loopty Stockham azimuthal FFT + polar interp."""
    inv_nph_c = 1.0 / float(_n_ph_c_hi)
    for pi in Fin[_n_par_hi]:
        spec_c_r = local_scratch((_n_th_c_hi, _n_ph_c_hi), Real, init=0.0)
        spec_c_i = local_scratch((_n_th_c_hi, _n_ph_c_hi), Real, init=0.0)
        spec_p_r = local_scratch((_n_th_p_hi, _n_ph_p_hi), Real, init=0.0)
        spec_p_i = local_scratch((_n_th_p_hi, _n_ph_p_hi), Real, init=0.0)
        row_c_r = local_scratch((_n_ph_c_hi,), Real, init=0.0)
        row_c_i = local_scratch((_n_ph_c_hi,), Real, init=0.0)
        row_r = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        row_i = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        tmp_c_r = local_scratch((_n_ph_c_hi,), Real, init=0.0)
        tmp_c_i = local_scratch((_n_ph_c_hi,), Real, init=0.0)
        tmp_p_r = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        tmp_p_i = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        for oct_i in range(8):
            cloc = parent_children_loc[pi, oct_i]
            if cloc < 0:
                continue
            for it in Fin[_n_th_c_hi]:
                for q in Fin[_n_ph_c_hi]:
                    row_c_r[q] = float(fc_r[cloc, it, q])
                    row_c_i[q] = float(fc_i[cloc, it, q])
                fft_235_row_sub(
                    _n_ph_c_hi, row_c_r, row_c_i,
                    spec_c_r[it, :], spec_c_i[it, :], tmp_c_r, tmp_c_i, -1,
                )
            _polar_transfer_3d_sub(
                l_c,
                inv_nph_c,
                i_even,
                i_odd,
                spec_c_r,
                spec_c_i,
                spec_p_r,
                spec_p_i,
            )
            for it in Fin[_n_th_p_hi]:
                fft_235_row_sub(
                    _n_ph_p_hi, spec_p_r[it, :], spec_p_i[it, :],
                    row_r, row_i, tmp_p_r, tmp_p_i, 1,
                )
                for q in Fin[_n_ph_p_hi]:
                    xr = row_r[q]
                    xi = row_i[q]
                    sr = sh_r[oct_i, it, q]
                    si = sh_i[oct_i, it, q]
                    fp_r[pi, it, q] = float(fp_r[pi, it, q]) + (xr * sr - xi * si)
                    fp_i[pi, it, q] = float(fp_i[pi, it, q]) + (xr * si + xi * sr)


@kernel(non_polyhedral=True)
def eval_l2l_high_3d_lir(
    child_parent_loc: Arr[Fin[_n_ch_hi], np.int32],  # pyright: ignore
    child_oct: Arr[Fin[_n_ch_hi], np.int32],  # pyright: ignore
    l_c: np.int32,  # pyright: ignore
    an_even: Arr[Fin[_n_lc1_hi], Fin[_half_c_hi], Fin[_half_p_hi], Real],  # pyright: ignore
    an_odd: Arr[Fin[_n_lc1_hi], Fin[_half_c_hi], Fin[_half_p_hi], Real],  # pyright: ignore
    sh_r: Arr[Fin[8], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    sh_i: Arr[Fin[8], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    gp_r: Arr[Fin[_n_par_hi], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], _T_hi],  # pyright: ignore
    gp_i: Arr[Fin[_n_par_hi], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], _T_hi],  # pyright: ignore
    gc_r: Arr[Fin[_n_ch_hi], Fin[_n_th_c_hi], Fin[_n_ph_c_hi], _T_hi],  # pyright: ignore
    gc_i: Arr[Fin[_n_ch_hi], Fin[_n_th_c_hi], Fin[_n_ph_c_hi], _T_hi],  # pyright: ignore
):
    """High-frequency 3D L2L (algebraic adjoint of M2M): shift + anterpolation."""
    for ci in Fin[_n_ch_hi]:
        ploc = child_parent_loc[ci]
        if ploc < 0:
            continue
        oct_i = child_oct[ci]
        spec_p_r = local_scratch((_n_th_p_hi, _n_ph_p_hi), Real, init=0.0)
        spec_p_i = local_scratch((_n_th_p_hi, _n_ph_p_hi), Real, init=0.0)
        spec_c_r = local_scratch((_n_th_c_hi, _n_ph_c_hi), Real, init=0.0)
        spec_c_i = local_scratch((_n_th_c_hi, _n_ph_c_hi), Real, init=0.0)
        row_p_r = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        row_p_i = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        row_c_r = local_scratch((_n_ph_c_hi,), Real, init=0.0)
        row_c_i = local_scratch((_n_ph_c_hi,), Real, init=0.0)
        tmp_p_r = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        tmp_p_i = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        tmp_c_r = local_scratch((_n_ph_c_hi,), Real, init=0.0)
        tmp_c_i = local_scratch((_n_ph_c_hi,), Real, init=0.0)
        for it in Fin[_n_th_p_hi]:
            for q in Fin[_n_ph_p_hi]:
                gr = float(gp_r[ploc, it, q])
                gi = float(gp_i[ploc, it, q])
                sr = sh_r[oct_i, it, q]
                si = sh_i[oct_i, it, q]
                row_p_r[q] = gr * sr - gi * si
                row_p_i[q] = gr * si + gi * sr
            fft_235_row_sub(
                _n_ph_p_hi, row_p_r, row_p_i,
                spec_p_r[it, :], spec_p_i[it, :], tmp_p_r, tmp_p_i, 1,
            )
        _polar_transfer_3d_sub(
            l_c, 1.0, an_even, an_odd, spec_p_r, spec_p_i, spec_c_r, spec_c_i,
        )
        for it in Fin[_n_th_c_hi]:
            fft_235_row_sub(
                _n_ph_c_hi, spec_c_r[it, :], spec_c_i[it, :],
                row_c_r, row_c_i, tmp_c_r, tmp_c_i, -1,
            )
            for q in Fin[_n_ph_c_hi]:
                gc_r[ci, it, q] = float(gc_r[ci, it, q]) + row_c_r[q]
                gc_i[ci, it, q] = float(gc_i[ci, it, q]) + row_c_i[q]


@kernel(non_polyhedral=True)
def eval_low_to_high_m2m_3d_lir(
    parent_children_loc: Arr[Fin[_n_par_hi], Fin[8], np.int32],  # pyright: ignore
    p_c: np.int32,  # pyright: ignore
    b_r: Arr[Fin[_n_pc1_hi], Fin[_half_p_hi], Fin[_n_pc1_hi], Real],  # pyright: ignore
    b_i: Arr[Fin[_n_pc1_hi], Fin[_half_p_hi], Fin[_n_pc1_hi], Real],  # pyright: ignore
    sh_r: Arr[Fin[8], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    sh_i: Arr[Fin[8], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    mc_r: Arr[Fin[_n_ch_hi], Fin[_nm_c_hi], _T_hi],  # pyright: ignore
    mc_i: Arr[Fin[_n_ch_hi], Fin[_nm_c_hi], _T_hi],  # pyright: ignore
    fp_r: Arr[Fin[_n_par_hi], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], _T_hi],  # pyright: ignore
    fp_i: Arr[Fin[_n_par_hi], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], _T_hi],  # pyright: ignore
):
    """Upward crossover bridge: low-freq child SH moments -> high-freq parent."""
    for pi in Fin[_n_par_hi]:
        spec_p_r = local_scratch((_n_th_p_hi, _n_ph_p_hi), Real, init=0.0)
        spec_p_i = local_scratch((_n_th_p_hi, _n_ph_p_hi), Real, init=0.0)
        row_r = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        row_i = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        tmp_r = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        tmp_i = local_scratch((_n_ph_p_hi,), Real, init=0.0)

        for oct_i in range(8):
            cloc = parent_children_loc[pi, oct_i]
            if cloc < 0:
                continue

            for it in Fin[_n_th_p_hi]:
                for q in Fin[_n_ph_p_hi]:
                    spec_p_r[it, q] = 0.0
                    spec_p_i[it, q] = 0.0

            for m in range(-p_c, p_c + 1):
                am = -m if m < 0 else m
                bp = m % _n_ph_p_hi
                if bp < 0:
                    bp += _n_ph_p_hi
                for i in Fin[_half_p_hi]:
                    ev_r = 0.0
                    ev_i = 0.0
                    od_r = 0.0
                    od_i = 0.0
                    for n in range(am, p_c + 1, 2):
                        idx = n * n + n + m
                        rr = b_r[am, i, n]
                        ri = b_i[am, i, n]
                        mr_ = float(mc_r[cloc, idx])
                        mi_ = float(mc_i[cloc, idx])
                        ev_r += rr * mr_ - ri * mi_
                        ev_i += rr * mi_ + ri * mr_
                    for n in range(am + 1, p_c + 1, 2):
                        idx = n * n + n + m
                        rr = b_r[am, i, n]
                        ri = b_i[am, i, n]
                        mr_ = float(mc_r[cloc, idx])
                        mi_ = float(mc_i[cloc, idx])
                        od_r += rr * mr_ - ri * mi_
                        od_i += rr * mi_ + ri * mr_
                    spec_p_r[i, bp] += ev_r + od_r
                    spec_p_i[i, bp] += ev_i + od_i
                    spec_p_r[_n_th_p_hi - 1 - i, bp] += ev_r - od_r
                    spec_p_i[_n_th_p_hi - 1 - i, bp] += ev_i - od_i

            for it in Fin[_n_th_p_hi]:
                fft_235_row_sub(
                    _n_ph_p_hi,
                    spec_p_r[it, :],
                    spec_p_i[it, :],
                    row_r,
                    row_i,
                    tmp_r,
                    tmp_i,
                    1,
                )
                for q in Fin[_n_ph_p_hi]:
                    xr = row_r[q]
                    xi = row_i[q]
                    sr = sh_r[oct_i, it, q]
                    si = sh_i[oct_i, it, q]
                    fp_r[pi, it, q] = float(fp_r[pi, it, q]) + (xr * sr - xi * si)
                    fp_i[pi, it, q] = float(fp_i[pi, it, q]) + (xr * si + xi * sr)


@kernel(non_polyhedral=True)
def eval_high_to_low_l2l_3d_lir(
    child_parent_loc: Arr[Fin[_n_ch_hi], np.int32],  # pyright: ignore
    child_oct: Arr[Fin[_n_ch_hi], np.int32],  # pyright: ignore
    p_c: np.int32,  # pyright: ignore
    a_r: Arr[Fin[_n_pc1_hi], Fin[_n_pc1_hi], Fin[_half_p_hi], Real],  # pyright: ignore
    a_i: Arr[Fin[_n_pc1_hi], Fin[_n_pc1_hi], Fin[_half_p_hi], Real],  # pyright: ignore
    sh_r: Arr[Fin[8], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    sh_i: Arr[Fin[8], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], Real],  # pyright: ignore
    gp_r: Arr[Fin[_n_par_hi], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], _T_hi],  # pyright: ignore
    gp_i: Arr[Fin[_n_par_hi], Fin[_n_th_p_hi], Fin[_n_ph_p_hi], _T_hi],  # pyright: ignore
    lc_r: Arr[Fin[_n_ch_hi], Fin[_nm_c_hi], _T_hi],  # pyright: ignore
    lc_i: Arr[Fin[_n_ch_hi], Fin[_nm_c_hi], _T_hi],  # pyright: ignore
):
    """Downward crossover bridge: high-freq parent -> low-freq child SH local."""
    for ci in Fin[_n_ch_hi]:
        ploc = child_parent_loc[ci]
        if ploc < 0:
            continue
        oct_i = child_oct[ci]

        spec_p_r = local_scratch((_n_th_p_hi, _n_ph_p_hi), Real, init=0.0)
        spec_p_i = local_scratch((_n_th_p_hi, _n_ph_p_hi), Real, init=0.0)
        row_r = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        row_i = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        tmp_r = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        tmp_i = local_scratch((_n_ph_p_hi,), Real, init=0.0)
        ev_r = local_scratch((_half_p_hi,), Real, init=0.0)
        ev_i = local_scratch((_half_p_hi,), Real, init=0.0)
        od_r = local_scratch((_half_p_hi,), Real, init=0.0)
        od_i = local_scratch((_half_p_hi,), Real, init=0.0)

        for it in Fin[_n_th_p_hi]:
            for q in Fin[_n_ph_p_hi]:
                gr = float(gp_r[ploc, it, q])
                gi = float(gp_i[ploc, it, q])
                sr = sh_r[oct_i, it, q]
                si = sh_i[oct_i, it, q]
                row_r[q] = gr * sr - gi * si
                row_i[q] = gr * si + gi * sr
            fft_235_row_sub(
                _n_ph_p_hi,
                row_r,
                row_i,
                spec_p_r[it, :],
                spec_p_i[it, :],
                tmp_r,
                tmp_i,
                -1,
            )

        for m in range(-p_c, p_c + 1):
            am = -m if m < 0 else m
            bp = m % _n_ph_p_hi
            if bp < 0:
                bp += _n_ph_p_hi
            for i in Fin[_half_p_hi]:
                ar = spec_p_r[i, bp]
                ai = spec_p_i[i, bp]
                br = spec_p_r[_n_th_p_hi - 1 - i, bp]
                bi = spec_p_i[_n_th_p_hi - 1 - i, bp]
                ev_r[i] = ar + br
                ev_i[i] = ai + bi
                od_r[i] = ar - br
                od_i[i] = ai - bi
            for n in range(am, p_c + 1):
                sr = 0.0
                si = 0.0
                if ((n - am) % 2) == 0:
                    for i in Fin[_half_p_hi]:
                        rr = a_r[am, n, i]
                        ri = a_i[am, n, i]
                        sr += rr * ev_r[i] - ri * ev_i[i]
                        si += rr * ev_i[i] + ri * ev_r[i]
                else:
                    for i in Fin[_half_p_hi]:
                        rr = a_r[am, n, i]
                        ri = a_i[am, n, i]
                        sr += rr * od_r[i] - ri * od_i[i]
                        si += rr * od_i[i] + ri * od_r[i]
                idx = n * n + n + m
                lc_r[ci, idx] = float(lc_r[ci, idx]) + sr
                lc_i[ci, idx] = float(lc_i[ci, idx]) + si


# ---------------------------------------------------------------------------
# 2. High-Frequency Adaptive List-3 (M2P) & List-4 (P2L) with Hankel Fallback
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _eval_sph_hankel1_up_3d(
    ell_max: np.int32,  # pyright: ignore
    zr: Real,  # pyright: ignore
    zi: Real,  # pyright: ignore
    hr: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
    hi: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
):
    """Evaluate upward spherical Hankel h_ell^(1)(z) for ell = 0..L."""
    sr = sin(zr)
    cr = cos(zr)
    damp = exp(-zi) if zi != 0.0 else 1.0
    nr = damp * sr
    ni = -damp * cr
    inv_z2 = 1.0 / (zr * zr + zi * zi)
    inv_zr = zr * inv_z2
    inv_zi = -zi * inv_z2
    hr[0] = nr * inv_zr - ni * inv_zi
    hi[0] = nr * inv_zi + ni * inv_zr
    if ell_max > 0:
        f1r = inv_zr
        f1i = inv_zi - 1.0
        hr[1] = hr[0] * f1r - hi[0] * f1i
        hi[1] = hr[0] * f1i + hi[0] * f1r
        for ell in range(2, ell_max + 1):
            m = float(2 * ell - 1)
            cr_ = m * inv_zr
            ci_ = m * inv_zi
            hr[ell] = (cr_ * hr[ell - 1] - ci_ * hi[ell - 1]) - hr[ell - 2]
            hi[ell] = (cr_ * hi[ell - 1] + ci_ * hr[ell - 1]) - hi[ell - 2]


@kernel(non_polyhedral=True)
def _fill_clenshaw_hankel_coeffs_3d_sub(
    l_eff: np.int32,  # pyright: ignore
    n_ell: np.int32,  # pyright: ignore
    ikr: Real,  # pyright: ignore
    iki: Real,  # pyright: ignore
    hr: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
    hi: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
    cr: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
    ci: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
):
    """Build reversed Clenshaw coefficients from spherical Hankel values."""
    for idx in range(n_ell):
        ell = l_eff - idx
        w_ = float(2 * ell + 1)
        rem = ell % 4
        pr_ = hr[ell]
        pi_h = hi[ell]
        if rem == 1:
            pr_ = -hi[ell]
            pi_h = hr[ell]
        elif rem == 2:
            pr_ = -hr[ell]
            pi_h = -hi[ell]
        elif rem == 3:
            pr_ = hi[ell]
            pi_h = -hr[ell]
        cr[idx] = w_ * (ikr * pr_ - iki * pi_h)
        ci[idx] = w_ * (ikr * pi_h + iki * pr_)


@kernel(non_polyhedral=True)
def _clenshaw_eval_3d_sub(
    n_ell: np.int32,  # pyright: ignore
    mu: Real,  # pyright: ignore
    ar: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
    br: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
    cr: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
    ci: Arr[Fin[_n_ell_hi], Real],  # pyright: ignore
    out2: Arr[Fin[2], Real],  # pyright: ignore
):
    """Evaluate complex Legendre Clenshaw sum into ``out2[0..1]``."""
    b1r = 0.0
    b1i = 0.0
    b2r = 0.0
    b2i = 0.0
    for idx in range(n_ell):
        am = ar[idx] * mu
        bv = br[idx]
        b0r = cr[idx] + am * b1r - bv * b2r
        b0i = ci[idx] + am * b1i - bv * b2i
        b2r, b2i = b1r, b1i
        b1r, b1i = b0r, b0i
    out2[0] = b1r
    out2[1] = b1i


@kernel(non_polyhedral=True)
def eval_list3_high_3d_lir(
    tgt_leaf_ids: Arr[Fin[_n_leaf_hi], np.int32],  # pyright: ignore
    l3_ptr: Arr[Fin[_n_ptr_hi], np.int32],  # pyright: ignore
    l3_src_box_ids: Arr[Fin[_n_edge_hi], np.int32],  # pyright: ignore
    l3_src_loc_ids: Arr[Fin[_n_edge_hi], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_box_hi], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_box_hi], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_box_hi], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_box_hi], np.int32],  # pyright: ignore
    cx: Arr[Fin[_n_box_hi], _T_hi],  # pyright: ignore
    cy: Arr[Fin[_n_box_hi], _T_hi],  # pyright: ignore
    cz: Arr[Fin[_n_box_hi], _T_hi],  # pyright: ignore
    sx: Arr[Fin[_n_src_hi], _T_hi],  # pyright: ignore
    sy: Arr[Fin[_n_src_hi], _T_hi],  # pyright: ignore
    sz: Arr[Fin[_n_src_hi], _T_hi],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr_s: Arr[Fin[_n_cr_hi], _T_hi],  # pyright: ignore
    ci_s: Arr[Fin[_n_cr_hi], _T_hi],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    l_eff: np.int32,  # pyright: ignore
    n_ell: np.int32,  # pyright: ignore
    dir_x: Arr[Fin[_n_dir_hi], Real],  # pyright: ignore
    dir_y: Arr[Fin[_n_dir_hi], Real],  # pyright: ignore
    dir_z: Arr[Fin[_n_dir_hi], Real],  # pyright: ignore
    weights: Arr[Fin[_n_dir_hi], Real],  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    f_r: Arr[Fin[_n_loc_hi], Fin[_n_dir_hi], _T_hi],  # pyright: ignore
    f_i: Arr[Fin[_n_loc_hi], Fin[_n_dir_hi], _T_hi],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
):
    """High-frequency List-3 M2P with Clenshaw T_L and P2P fallback."""
    inv_4pi = 0.079577471545947667884441881686257181
    ikr = -ki * inv_4pi
    iki = kr * inv_4pi

    for ti in Fin[_n_leaf_hi]:
        tb = tgt_leaf_ids[ti]
        ts = tgt_start[tb]
        te = tgt_end[tb]
        p0 = l3_ptr[ti]
        p1 = l3_ptr[ti + 1]
        if ts >= te or p0 >= p1:
            continue
        hr = local_scratch((n_ell,), Real, init=0.0)
        hi = local_scratch((n_ell,), Real, init=0.0)
        cr = local_scratch((n_ell,), Real, init=0.0)
        ci = local_scratch((n_ell,), Real, init=0.0)
        ar = local_scratch((n_ell,), Real, init=0.0)
        br = local_scratch((n_ell,), Real, init=0.0)
        acc8 = local_scratch((8,), Real, init=None)
        cl2 = local_scratch((2,), Real, init=0.0)
        for idx in range(n_ell):
            ell = l_eff - idx
            ar[idx] = float(2 * ell + 1) / float(ell + 1)
            br[idx] = float(ell + 1) / float(ell + 2)

        for e in range(p0, p1):
            sb = l3_src_box_ids[e]
            sloc = l3_src_loc_ids[e]
            bx = float(cx[sb])
            by = float(cy[sb])
            bz = float(cz[sb])
            for i in range(ts, te):
                txi = float(tx[i])
                tyi = float(ty[i])
                tzi = float(tz[i])
                dx = txi - bx
                dy = tyi - by
                dz = tzi - bz
                dist = sqrt(dx * dx + dy * dy + dz * dz)
                _eval_sph_hankel1_up_3d(l_eff, kr * dist, ki * dist, hr, hi)
                if not ((abs(hr[l_eff]) + abs(hi[l_eff])) <= 1.0e4):
                    for c_i in range(8):
                        acc8[c_i] = 0.0
                    for j in range(src_start[sb], src_end[sb]):
                        rx = txi - float(sx[j])
                        ry = tyi - float(sy[j])
                        rz = tzi - float(sz[j])
                        r2 = rx * rx + ry * ry + rz * rz
                        if r2 == 0.0:
                            continue
                        p2p_pair_add_3d_sub(
                            rx, ry, rz, r2, kr, ki, has_chg,
                            float(cr_s[j]) if has_chg != 0 else 0.0,
                            float(ci_s[j]) if has_chg != 0 else 0.0,
                            has_dip,
                            float(pxr[j]) if has_dip != 0 else 0.0,
                            float(pxi[j]) if has_dip != 0 else 0.0,
                            float(pyr[j]) if has_dip != 0 else 0.0,
                            float(pyi[j]) if has_dip != 0 else 0.0,
                            float(pzr[j]) if has_dip != 0 else 0.0,
                            float(pzi[j]) if has_dip != 0 else 0.0,
                            pg, acc8,
                        )
                    pot_r[i] = float(pot_r[i]) + acc8[0]
                    pot_i[i] = float(pot_i[i]) + acc8[1]
                    if pg == 2:
                        gx_r[i] = float(gx_r[i]) + acc8[2]
                        gx_i[i] = float(gx_i[i]) + acc8[3]
                        gy_r[i] = float(gy_r[i]) + acc8[4]
                        gy_i[i] = float(gy_i[i]) + acc8[5]
                        gz_r[i] = float(gz_r[i]) + acc8[6]
                        gz_i[i] = float(gz_i[i]) + acc8[7]
                    continue

                _fill_clenshaw_hankel_coeffs_3d_sub(
                    l_eff, n_ell, ikr, iki, hr, hi, cr, ci
                )
                inv_d = 1.0 / dist
                dxh = dx * inv_d
                dyh = dy * inv_d
                dzh = dz * inv_d
                pr = 0.0
                pi_ = 0.0
                gxr = 0.0
                gxi = 0.0
                gyr = 0.0
                gyi = 0.0
                gzr = 0.0
                gzi = 0.0
                for d in Fin[_n_dir_hi]:
                    mu = dir_x[d] * dxh + dir_y[d] * dyh + dir_z[d] * dzh
                    _clenshaw_eval_3d_sub(n_ell, mu, ar, br, cr, ci, cl2)
                    b1r, b1i = cl2[0], cl2[1]
                    wt = weights[d]
                    fsr_d = float(f_r[sloc, d])
                    fsi_d = float(f_i[sloc, d])
                    vr = wt * (b1r * fsr_d - b1i * fsi_d)
                    vi = wt * (b1r * fsi_d + b1i * fsr_d)
                    pr += vr
                    pi_ += vi
                    if pg == 2:
                        ikv_r = -ki * vr - kr * vi
                        ikv_i = -ki * vi + kr * vr
                        gxr += dir_x[d] * ikv_r
                        gxi += dir_x[d] * ikv_i
                        gyr += dir_y[d] * ikv_r
                        gyi += dir_y[d] * ikv_i
                        gzr += dir_z[d] * ikv_r
                        gzi += dir_z[d] * ikv_i
                pot_r[i] = float(pot_r[i]) + pr
                pot_i[i] = float(pot_i[i]) + pi_
                if pg == 2:
                    gx_r[i] = float(gx_r[i]) + gxr
                    gx_i[i] = float(gx_i[i]) + gxi
                    gy_r[i] = float(gy_r[i]) + gyr
                    gy_i[i] = float(gy_i[i]) + gyi
                    gz_r[i] = float(gz_r[i]) + gzr
                    gz_i[i] = float(gz_i[i]) + gzi


@kernel(non_polyhedral=True)
def eval_list4_high_3d_lir(
    tgt_box_ids: Arr[Fin[_n_leaf_hi], np.int32],  # pyright: ignore
    tgt_loc_ids: Arr[Fin[_n_leaf_hi], np.int32],  # pyright: ignore
    l4_ptr: Arr[Fin[_n_ptr_hi], np.int32],  # pyright: ignore
    l4_src_box_ids: Arr[Fin[_n_edge_hi], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_box_hi], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_box_hi], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_box_hi], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_box_hi], np.int32],  # pyright: ignore
    cx: Arr[Fin[_n_box_hi], _T_hi],  # pyright: ignore
    cy: Arr[Fin[_n_box_hi], _T_hi],  # pyright: ignore
    cz: Arr[Fin[_n_box_hi], _T_hi],  # pyright: ignore
    sx: Arr[Fin[_n_src_hi], _T_hi],  # pyright: ignore
    sy: Arr[Fin[_n_src_hi], _T_hi],  # pyright: ignore
    sz: Arr[Fin[_n_src_hi], _T_hi],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr_s: Arr[Fin[_n_cr_hi], _T_hi],  # pyright: ignore
    ci_s: Arr[Fin[_n_cr_hi], _T_hi],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_hi], _T_hi],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    l_eff: np.int32,  # pyright: ignore
    n_ell: np.int32,  # pyright: ignore
    dir_x: Arr[Fin[_n_dir_hi], Real],  # pyright: ignore
    dir_y: Arr[Fin[_n_dir_hi], Real],  # pyright: ignore
    dir_z: Arr[Fin[_n_dir_hi], Real],  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    g_r: Arr[Fin[_n_loc_hi], Fin[_n_dir_hi], _T_hi],  # pyright: ignore
    g_i: Arr[Fin[_n_loc_hi], Fin[_n_dir_hi], _T_hi],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_hi], _T_hi],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_hi], _T_hi],  # pyright: ignore
):
    """High-frequency List-4 P2L with Clenshaw T_L and P2P fallback."""
    inv_4pi = 0.079577471545947667884441881686257181
    ikr = -ki * inv_4pi
    iki = kr * inv_4pi

    for ti in Fin[_n_leaf_hi]:
        p0 = l4_ptr[ti]
        p1 = l4_ptr[ti + 1]
        if p0 >= p1:
            continue
        tb = tgt_box_ids[ti]
        tloc = tgt_loc_ids[ti]
        bx = float(cx[tb])
        by = float(cy[tb])
        bz = float(cz[tb])
        hr = local_scratch((n_ell,), Real, init=0.0)
        hi = local_scratch((n_ell,), Real, init=0.0)
        cr = local_scratch((n_ell,), Real, init=0.0)
        ci = local_scratch((n_ell,), Real, init=0.0)
        ar = local_scratch((n_ell,), Real, init=0.0)
        br = local_scratch((n_ell,), Real, init=0.0)
        acc8 = local_scratch((8,), Real, init=None)
        cl2 = local_scratch((2,), Real, init=0.0)
        for idx in range(n_ell):
            ell = l_eff - idx
            ar[idx] = float(2 * ell + 1) / float(ell + 1)
            br[idx] = float(ell + 1) / float(ell + 2)

        for e in range(p0, p1):
            sb = l4_src_box_ids[e]
            for j in range(src_start[sb], src_end[sb]):
                sxj = float(sx[j])
                syj = float(sy[j])
                szj = float(sz[j])
                dx = bx - sxj
                dy = by - syj
                dz = bz - szj
                dist = sqrt(dx * dx + dy * dy + dz * dz)
                _eval_sph_hankel1_up_3d(l_eff, kr * dist, ki * dist, hr, hi)
                qr = float(cr_s[j]) if has_chg != 0 else 0.0
                qi = float(ci_s[j]) if has_chg != 0 else 0.0
                x0 = float(pxr[j]) if has_dip != 0 else 0.0
                x1 = float(pxi[j]) if has_dip != 0 else 0.0
                y0 = float(pyr[j]) if has_dip != 0 else 0.0
                y1 = float(pyi[j]) if has_dip != 0 else 0.0
                z0 = float(pzr[j]) if has_dip != 0 else 0.0
                z1 = float(pzi[j]) if has_dip != 0 else 0.0

                if not ((abs(hr[l_eff]) + abs(hi[l_eff])) <= 1.0e4):
                    for i in range(tgt_start[tb], tgt_end[tb]):
                        rx = float(tx[i]) - sxj
                        ry = float(ty[i]) - syj
                        rz = float(tz[i]) - szj
                        r2 = rx * rx + ry * ry + rz * rz
                        if r2 == 0.0:
                            continue
                        for c_i in range(8):
                            acc8[c_i] = 0.0
                        p2p_pair_add_3d_sub(
                            rx, ry, rz, r2, kr, ki, has_chg, qr, qi,
                            has_dip, x0, x1, y0, y1, z0, z1, pg, acc8,
                        )
                        pot_r[i] = float(pot_r[i]) + acc8[0]
                        pot_i[i] = float(pot_i[i]) + acc8[1]
                        if pg == 2:
                            gx_r[i] = float(gx_r[i]) + acc8[2]
                            gx_i[i] = float(gx_i[i]) + acc8[3]
                            gy_r[i] = float(gy_r[i]) + acc8[4]
                            gy_i[i] = float(gy_i[i]) + acc8[5]
                            gz_r[i] = float(gz_r[i]) + acc8[6]
                            gz_i[i] = float(gz_i[i]) + acc8[7]
                    continue

                _fill_clenshaw_hankel_coeffs_3d_sub(
                    l_eff, n_ell, ikr, iki, hr, hi, cr, ci
                )
                inv_d = 1.0 / dist
                dxh = dx * inv_d
                dyh = dy * inv_d
                dzh = dz * inv_d
                for d in Fin[_n_dir_hi]:
                    mu = dir_x[d] * dxh + dir_y[d] * dyh + dir_z[d] * dzh
                    _clenshaw_eval_3d_sub(n_ell, mu, ar, br, cr, ci, cl2)
                    b1r, b1i = cl2[0], cl2[1]
                    wr = qr
                    wi = qi
                    if has_dip != 0:
                        sdp_r = dir_x[d] * x0 + dir_y[d] * y0 + dir_z[d] * z0
                        sdp_i = dir_x[d] * x1 + dir_y[d] * y1 + dir_z[d] * z1
                        wr += ki * sdp_r + kr * sdp_i
                        wi += ki * sdp_i - kr * sdp_r
                    g_r[tloc, d] = float(g_r[tloc, d]) + (wr * b1r - wi * b1i)
                    g_i[tloc, d] = float(g_i[tloc, d]) + (wr * b1i + wi * b1r)


_F64_HI = np.dtype(np.float64)


def build_high_schedules(
    real_dtype: np.dtype = _F64_HI,
    *,
    openmp: bool = True,
) -> dict[str, Schedule]:
    """Build checked Loopty schedules for high-frequency M2M/L2L/bridge/List-3/4."""
    dt = np.dtype(real_dtype)
    s_m2m = Schedule(eval_m2m_high_3d_lir.specialize(T_hi=dt), target="c")
    s_l2l = Schedule(eval_l2l_high_3d_lir.specialize(T_hi=dt), target="c")
    s_l2h = Schedule(eval_low_to_high_m2m_3d_lir.specialize(T_hi=dt), target="c")
    s_h2l = Schedule(eval_high_to_low_l2l_3d_lir.specialize(T_hi=dt), target="c")
    s_l3 = Schedule(eval_list3_high_3d_lir.specialize(T_hi=dt), target="c")
    s_l4 = Schedule(eval_list4_high_3d_lir.specialize(T_hi=dt), target="c")
    if openmp:
        s_m2m = s_m2m.parallelize_disjoint("pi").schedule_dynamic(
            "pi", policy="dynamic", chunk=2
        )
        s_l2l = s_l2l.parallelize_disjoint("ci").schedule_dynamic(
            "ci", policy="dynamic", chunk=2
        )
        s_l2h = s_l2h.parallelize_disjoint("pi").schedule_dynamic(
            "pi", policy="dynamic", chunk=2
        )
        s_h2l = s_h2l.parallelize_disjoint("ci").schedule_dynamic(
            "ci", policy="dynamic", chunk=2
        )
        s_l3 = s_l3.parallelize_disjoint(
            "ti",
            waive_reason=(
                "Distinct target leaves own pairwise-disjoint target ranges."
            ),
        ).schedule_dynamic("ti", policy="dynamic", chunk=2)
        s_l4 = s_l4.parallelize_disjoint(
            "ti",
            waive_reason=(
                "Distinct same-level target boxes own distinct tgt_loc_ids rows "
                "and pairwise-disjoint [tgt_start, tgt_end) fallback intervals."
            ),
        ).schedule_dynamic("ti", policy="dynamic", chunk=2)
    return {
        "eval_m2m_high_3d_lir": s_m2m,
        "eval_l2l_high_3d_lir": s_l2l,
        "eval_low_to_high_m2m_3d_lir": s_l2h,
        "eval_high_to_low_l2l_3d_lir": s_h2l,
        "eval_list3_high_3d_lir": s_l3,
        "eval_list4_high_3d_lir": s_l4,
    }
