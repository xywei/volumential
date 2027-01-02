# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Checked dtype-polymorphic Loopty LIR high-frequency 3D wideband kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, local_scratch
from loopty.math import cos, exp, sin, sqrt

from ._lir_p2p import p2p_pair_add_3d_sub
from volumential.fmm._wideband_core import fft_235_row_sub


(
    _n_par_hi, _n_ch_hi, _n_th_c_hi, _n_ph_c_hi, _n_th_p_hi, _n_ph_p_hi,
    _n_lc1_hi, _half_p_hi, _half_c_hi, _n_pc1_hi, _nm_c_hi, _n_ell_hi,
    _n_leaf_hi, _n_ptr_hi, _n_edge_hi, _n_box_hi, _n_src_hi, _n_tgt_hi,
    _n_cr_hi, _n_dip_hi, _n_grad_hi, _n_dir_hi, _n_loc_hi,
) = dims(
    "n_par_hi n_ch_hi n_th_c_hi n_ph_c_hi n_th_p_hi n_ph_p_hi "
    "n_lc1_hi half_p_hi half_c_hi n_pc1_hi nm_c_hi n_ell_hi n_leaf_hi "
    "n_ptr_hi n_edge_hi n_box_hi n_src_hi n_tgt_hi n_cr_hi n_dip_hi "
    "n_grad_hi n_dir_hi n_loc_hi"
)

_T_hi = DType("T_hi", default=Real, kind="floating")
_I, _A, _F, _R, _T = np.int32, Arr, Fin, Real, _T_hi
_Fpar, _Fch, _Ftc, _Fpc = _F[_n_par_hi], _F[_n_ch_hi], _F[_n_th_c_hi], _F[_n_ph_c_hi]
_Ftp, _Fpp, _Flc1 = _F[_n_th_p_hi], _F[_n_ph_p_hi], _F[_n_lc1_hi]
_Fhp, _Fhc, _Fpc1 = _F[_half_p_hi], _F[_half_c_hi], _F[_n_pc1_hi]
_Fnm, _Fel, _Flf = _F[_nm_c_hi], _F[_n_ell_hi], _F[_n_leaf_hi]
_Fbx, _Fsrc, _Ftgt = _F[_n_box_hi], _F[_n_src_hi], _F[_n_tgt_hi]
_Fdir, _Floc = _F[_n_dir_hi], _F[_n_loc_hi]
_A8sh = _A[_F[8], _Ftp, _Fpp, _R]
_Afc, _Afp = _A[_Fch, _Ftc, _Fpc, _T], _A[_Fpar, _Ftp, _Fpp, _T]
_Ael, _Adr = _A[_Fel, _R], _A[_Fdir, _R]
_Alfi, _Apti = _A[_Flf, _I], _A[_F[_n_ptr_hi], _I]
_Aedi, _Abxi = _A[_F[_n_edge_hi], _I], _A[_Fbx, _I]
_Abx, _Asr, _Atg = _A[_Fbx, _T], _A[_Fsrc, _T], _A[_Ftgt, _T]
_Acr, _Adp = _A[_F[_n_cr_hi], _T], _A[_F[_n_dip_hi], _T]
_Agr, _A_locD = _A[_F[_n_grad_hi], _T], _A[_Floc, _Fdir, _T]
_AspP, _ArowP = _A[_Ftp, _Fpp, _R], _A[_Fpp, _R]


@kernel(non_polyhedral=True)
def _fft_shift_parent_3d_sub(
    oct_i: _I, sh_r: _A8sh, sh_i: _A8sh,
    spec_r: _AspP, spec_i: _AspP, row_r: _ArowP, row_i: _ArowP,
    tmp_r: _ArowP, tmp_i: _ArowP,
):
    """Inverse azimuthal FFT + child phase shift in-place on ``spec``."""
    for it in Fin[_n_th_p_hi]:
        fft_235_row_sub(
            _n_ph_p_hi, spec_r[it, :], spec_i[it, :], row_r, row_i, tmp_r, tmp_i, 1
        )
        for q in Fin[_n_ph_p_hi]:
            xr, xi = row_r[q], row_i[q]
            sr, si = sh_r[oct_i, it, q], sh_i[oct_i, it, q]
            spec_r[it, q] = xr * sr - xi * si
            spec_i[it, q] = xr * si + xi * sr


@kernel(non_polyhedral=True)
def _shift_fft_parent_3d_sub(
    oct_i: _I, sign: _I, sh_r: _A8sh, sh_i: _A8sh,
    row_r: _ArowP, row_i: _ArowP, tmp_r: _ArowP, tmp_i: _ArowP,
    spec_r: _AspP, spec_i: _AspP,
):
    """Apply child downward phase shift in-place on ``spec`` and azimuthal FFT."""
    for it in Fin[_n_th_p_hi]:
        for q in Fin[_n_ph_p_hi]:
            gr, gi = spec_r[it, q], spec_i[it, q]
            sr, si = sh_r[oct_i, it, q], sh_i[oct_i, it, q]
            row_r[q] = gr * sr - gi * si
            row_i[q] = gr * si + gi * sr
        fft_235_row_sub(
            _n_ph_p_hi, row_r, row_i, spec_r[it, :], spec_i[it, :],
            tmp_r, tmp_i, sign,
        )


@kernel(non_polyhedral=True)
def _polar_transfer_3d_sub(
    l_c: _I, scale_in: _R,
    t_even: _A[_Flc1, _Fhp, _Fhc, _R], t_odd: _A[_Flc1, _Fhp, _Fhc, _R],
    spec_in_r: _A[_Ftc, _Fpc, _R], spec_in_i: _A[_Ftc, _Fpc, _R],
    spec_out_r: _AspP, spec_out_i: _AspP,
):
    """Equatorial even/odd Legendre polar interpolation or anterpolation."""
    ev_r = local_scratch((_half_c_hi,), _R, init=0.0)
    ev_i = local_scratch((_half_c_hi,), _R, init=0.0)
    od_r = local_scratch((_half_c_hi,), _R, init=0.0)
    od_i = local_scratch((_half_c_hi,), _R, init=0.0)
    for it in Fin[_n_th_p_hi]:
        for q in Fin[_n_ph_p_hi]:
            spec_out_r[it, q] = 0.0
            spec_out_i[it, q] = 0.0
    for m in range(-l_c, l_c + 1):
        am = -m if m < 0 else m
        bi_ = m + _n_ph_c_hi if m < 0 else m
        bo_ = m + _n_ph_p_hi if m < 0 else m
        for j in Fin[_half_c_hi]:
            ar, ai = spec_in_r[j, bi_] * scale_in, spec_in_i[j, bi_] * scale_in
            br = spec_in_r[_n_th_c_hi - 1 - j, bi_] * scale_in
            bi = spec_in_i[_n_th_c_hi - 1 - j, bi_] * scale_in
            ev_r[j] = 0.5 * (ar + br)
            ev_i[j] = 0.5 * (ai + bi)
            od_r[j] = 0.5 * (ar - br)
            od_i[j] = 0.5 * (ai - bi)
        for i in Fin[_half_p_hi]:
            yer, yei, yor, yoi = 0.0, 0.0, 0.0, 0.0
            for j in Fin[_half_c_hi]:
                re, ro = t_even[am, i, j], t_odd[am, i, j]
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
    parent_children_loc: _A[_Fpar, _F[8], _I], l_c: _I,
    i_even: _A[_Flc1, _Fhp, _Fhc, _R], i_odd: _A[_Flc1, _Fhp, _Fhc, _R],
    sh_r: _A8sh, sh_i: _A8sh, fc_r: _Afc, fc_i: _Afc, fp_r: _Afp, fp_i: _Afp,
):
    """High-frequency 3D M2M: Loopty Stockham azimuthal FFT + polar interp."""
    inv_nph_c = 1.0 / float(_n_ph_c_hi)
    for pi in Fin[_n_par_hi]:
        spec_c_r = local_scratch((_n_th_c_hi, _n_ph_c_hi), _R, init=0.0)
        spec_c_i = local_scratch((_n_th_c_hi, _n_ph_c_hi), _R, init=0.0)
        spec_p_r = local_scratch((_n_th_p_hi, _n_ph_p_hi), _R, init=0.0)
        spec_p_i = local_scratch((_n_th_p_hi, _n_ph_p_hi), _R, init=0.0)
        row_c_r = local_scratch((_n_ph_c_hi,), _R, init=0.0)
        row_c_i = local_scratch((_n_ph_c_hi,), _R, init=0.0)
        row_r = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        row_i = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        tmp_c_r = local_scratch((_n_ph_c_hi,), _R, init=0.0)
        tmp_c_i = local_scratch((_n_ph_c_hi,), _R, init=0.0)
        tmp_p_r = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        tmp_p_i = local_scratch((_n_ph_p_hi,), _R, init=0.0)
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
                l_c, inv_nph_c, i_even, i_odd, spec_c_r, spec_c_i, spec_p_r, spec_p_i
            )
            _fft_shift_parent_3d_sub(
                oct_i, sh_r, sh_i, spec_p_r, spec_p_i, row_r, row_i, tmp_p_r, tmp_p_i
            )
            for it in Fin[_n_th_p_hi]:
                for q in Fin[_n_ph_p_hi]:
                    fp_r[pi, it, q] = float(fp_r[pi, it, q]) + spec_p_r[it, q]
                    fp_i[pi, it, q] = float(fp_i[pi, it, q]) + spec_p_i[it, q]


@kernel(non_polyhedral=True)
def eval_l2l_high_3d_lir(
    child_parent_loc: _A[_Fch, _I], child_oct: _A[_Fch, _I], l_c: _I,
    an_even: _A[_Flc1, _Fhc, _Fhp, _R], an_odd: _A[_Flc1, _Fhc, _Fhp, _R],
    sh_r: _A8sh, sh_i: _A8sh, gp_r: _Afp, gp_i: _Afp, gc_r: _Afc, gc_i: _Afc,
):
    """High-frequency 3D L2L (algebraic adjoint of M2M): shift + anterpolation."""
    for ci in Fin[_n_ch_hi]:
        ploc = child_parent_loc[ci]
        if ploc < 0:
            continue
        spec_p_r = local_scratch((_n_th_p_hi, _n_ph_p_hi), _R, init=0.0)
        spec_p_i = local_scratch((_n_th_p_hi, _n_ph_p_hi), _R, init=0.0)
        spec_c_r = local_scratch((_n_th_c_hi, _n_ph_c_hi), _R, init=0.0)
        spec_c_i = local_scratch((_n_th_c_hi, _n_ph_c_hi), _R, init=0.0)
        row_p_r = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        row_p_i = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        row_c_r = local_scratch((_n_ph_c_hi,), _R, init=0.0)
        row_c_i = local_scratch((_n_ph_c_hi,), _R, init=0.0)
        tmp_p_r = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        tmp_p_i = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        tmp_c_r = local_scratch((_n_ph_c_hi,), _R, init=0.0)
        tmp_c_i = local_scratch((_n_ph_c_hi,), _R, init=0.0)
        for it in Fin[_n_th_p_hi]:
            for q in Fin[_n_ph_p_hi]:
                spec_p_r[it, q] = float(gp_r[ploc, it, q])
                spec_p_i[it, q] = float(gp_i[ploc, it, q])
        _shift_fft_parent_3d_sub(
            child_oct[ci], 1, sh_r, sh_i, row_p_r, row_p_i,
            tmp_p_r, tmp_p_i, spec_p_r, spec_p_i,
        )
        _polar_transfer_3d_sub(
            l_c, 1.0, an_even, an_odd, spec_p_r, spec_p_i, spec_c_r, spec_c_i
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
    parent_children_loc: _A[_Fpar, _F[8], _I], p_c: _I,
    b_r: _A[_Fpc1, _Fhp, _Fpc1, _R], b_i: _A[_Fpc1, _Fhp, _Fpc1, _R],
    sh_r: _A8sh, sh_i: _A8sh,
    mc_r: _A[_Fch, _Fnm, _T], mc_i: _A[_Fch, _Fnm, _T], fp_r: _Afp, fp_i: _Afp,
):
    """Upward crossover bridge: low-freq child SH moments -> high-freq parent."""
    for pi in Fin[_n_par_hi]:
        spec_p_r = local_scratch((_n_th_p_hi, _n_ph_p_hi), _R, init=0.0)
        spec_p_i = local_scratch((_n_th_p_hi, _n_ph_p_hi), _R, init=0.0)
        row_r = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        row_i = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        tmp_r = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        tmp_i = local_scratch((_n_ph_p_hi,), _R, init=0.0)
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
                    ev_r, ev_i, od_r, od_i = 0.0, 0.0, 0.0, 0.0
                    for n in range(am, p_c + 1):
                        idx = n * n + n + m
                        rr, ri = b_r[am, i, n], b_i[am, i, n]
                        mr_, mi_ = float(mc_r[cloc, idx]), float(mc_i[cloc, idx])
                        tr, ti = rr * mr_ - ri * mi_, rr * mi_ + ri * mr_
                        if ((n - am) % 2) == 0:
                            ev_r += tr
                            ev_i += ti
                        else:
                            od_r += tr
                            od_i += ti
                    spec_p_r[i, bp] += ev_r + od_r
                    spec_p_i[i, bp] += ev_i + od_i
                    spec_p_r[_n_th_p_hi - 1 - i, bp] += ev_r - od_r
                    spec_p_i[_n_th_p_hi - 1 - i, bp] += ev_i - od_i
            _fft_shift_parent_3d_sub(
                oct_i, sh_r, sh_i, spec_p_r, spec_p_i, row_r, row_i, tmp_r, tmp_i
            )
            for it in Fin[_n_th_p_hi]:
                for q in Fin[_n_ph_p_hi]:
                    fp_r[pi, it, q] = float(fp_r[pi, it, q]) + spec_p_r[it, q]
                    fp_i[pi, it, q] = float(fp_i[pi, it, q]) + spec_p_i[it, q]


@kernel(non_polyhedral=True)
def eval_high_to_low_l2l_3d_lir(
    child_parent_loc: _A[_Fch, _I], child_oct: _A[_Fch, _I], p_c: _I,
    a_r: _A[_Fpc1, _Fpc1, _Fhp, _R], a_i: _A[_Fpc1, _Fpc1, _Fhp, _R],
    sh_r: _A8sh, sh_i: _A8sh, gp_r: _Afp, gp_i: _Afp,
    lc_r: _A[_Fch, _Fnm, _T], lc_i: _A[_Fch, _Fnm, _T],
):
    """Downward crossover bridge: high-freq parent -> low-freq child SH local."""
    for ci in Fin[_n_ch_hi]:
        ploc = child_parent_loc[ci]
        if ploc < 0:
            continue
        spec_p_r = local_scratch((_n_th_p_hi, _n_ph_p_hi), _R, init=0.0)
        spec_p_i = local_scratch((_n_th_p_hi, _n_ph_p_hi), _R, init=0.0)
        row_r = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        row_i = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        tmp_r = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        tmp_i = local_scratch((_n_ph_p_hi,), _R, init=0.0)
        ev_r = local_scratch((_half_p_hi,), _R, init=0.0)
        ev_i = local_scratch((_half_p_hi,), _R, init=0.0)
        od_r = local_scratch((_half_p_hi,), _R, init=0.0)
        od_i = local_scratch((_half_p_hi,), _R, init=0.0)
        for it in Fin[_n_th_p_hi]:
            for q in Fin[_n_ph_p_hi]:
                spec_p_r[it, q] = float(gp_r[ploc, it, q])
                spec_p_i[it, q] = float(gp_i[ploc, it, q])
        _shift_fft_parent_3d_sub(
            child_oct[ci], -1, sh_r, sh_i, row_r, row_i,
            tmp_r, tmp_i, spec_p_r, spec_p_i,
        )
        for m in range(-p_c, p_c + 1):
            am = -m if m < 0 else m
            bp = m % _n_ph_p_hi
            if bp < 0:
                bp += _n_ph_p_hi
            for i in Fin[_half_p_hi]:
                ar, ai = spec_p_r[i, bp], spec_p_i[i, bp]
                br = spec_p_r[_n_th_p_hi - 1 - i, bp]
                bi = spec_p_i[_n_th_p_hi - 1 - i, bp]
                ev_r[i] = ar + br
                ev_i[i] = ai + bi
                od_r[i] = ar - br
                od_i[i] = ai - bi
            for n in range(am, p_c + 1):
                sr, si, is_ev = 0.0, 0.0, ((n - am) % 2) == 0
                for i in Fin[_half_p_hi]:
                    rr, ri = a_r[am, n, i], a_i[am, n, i]
                    vr = ev_r[i] if is_ev else od_r[i]
                    vi = ev_i[i] if is_ev else od_i[i]
                    sr += rr * vr - ri * vi
                    si += rr * vi + ri * vr
                idx = n * n + n + m
                lc_r[ci, idx] = float(lc_r[ci, idx]) + sr
                lc_i[ci, idx] = float(lc_i[ci, idx]) + si


@kernel(non_polyhedral=True)
def _eval_sph_hankel1_up_3d(
    ell_max: _I, zr: _R, zi: _R, hr: _Ael, hi: _Ael
):
    """Evaluate upward spherical Hankel h_ell^(1)(z) for ell = 0..L."""
    damp = exp(-zi) if zi != 0.0 else 1.0
    nr, ni = damp * sin(zr), -damp * cos(zr)
    inv_z2 = 1.0 / (zr * zr + zi * zi)
    inv_zr, inv_zi = zr * inv_z2, -zi * inv_z2
    hr[0] = nr * inv_zr - ni * inv_zi
    hi[0] = nr * inv_zi + ni * inv_zr
    if ell_max > 0:
        f1r, f1i = inv_zr, inv_zi - 1.0
        hr[1] = hr[0] * f1r - hi[0] * f1i
        hi[1] = hr[0] * f1i + hi[0] * f1r
        for ell in range(2, ell_max + 1):
            m = float(2 * ell - 1)
            cr_, ci_ = m * inv_zr, m * inv_zi
            hr[ell] = (cr_ * hr[ell - 1] - ci_ * hi[ell - 1]) - hr[ell - 2]
            hi[ell] = (cr_ * hi[ell - 1] + ci_ * hr[ell - 1]) - hi[ell - 2]


@kernel(non_polyhedral=True)
def _init_clenshaw_ab_3d_sub(l_eff: _I, n_ell: _I, ar: _Ael, br: _Ael):
    """Initialize reversed Legendre recurrence coefficients ``(ar, br)``."""
    for idx in range(n_ell):
        ell = l_eff - idx
        ar[idx] = float(2 * ell + 1) / float(ell + 1)
        br[idx] = float(ell + 1) / float(ell + 2)


@kernel(non_polyhedral=True)
def _fill_clenshaw_hankel_coeffs_3d_sub(
    l_eff: _I, n_ell: _I, ikr: _R, iki: _R,
    hr: _Ael, hi: _Ael, cr: _Ael, ci: _Ael,
):
    """Build reversed Clenshaw coefficients from spherical Hankel values."""
    for idx in range(n_ell):
        ell = l_eff - idx
        w_, rem = float(2 * ell + 1), ell % 4
        pr_, pi_h = hr[ell], hi[ell]
        if rem == 1:
            pr_, pi_h = -hi[ell], hr[ell]
        elif rem == 2:
            pr_, pi_h = -hr[ell], -hi[ell]
        elif rem == 3:
            pr_, pi_h = hi[ell], -hr[ell]
        cr[idx] = w_ * (ikr * pr_ - iki * pi_h)
        ci[idx] = w_ * (ikr * pi_h + iki * pr_)


@kernel(non_polyhedral=True)
def _clenshaw_eval_3d_sub(
    n_ell: _I, mu: _R, ar: _Ael, br: _Ael, cr: _Ael, ci: _Ael,
    out2: _A[_F[2], _R],
):
    """Evaluate complex Legendre Clenshaw sum into ``out2[0..1]``."""
    b1r, b1i, b2r, b2i = 0.0, 0.0, 0.0, 0.0
    for idx in range(n_ell):
        am, bv = ar[idx] * mu, br[idx]
        b0r = cr[idx] + am * b1r - bv * b2r
        b0i = ci[idx] + am * b1i - bv * b2i
        b2r, b2i = b1r, b1i
        b1r, b1i = b0r, b0i
    out2[0] = b1r
    out2[1] = b1i


@kernel(non_polyhedral=True)
def eval_list3_high_3d_lir(
    tgt_leaf_ids: _Alfi, l3_ptr: _Apti, l3_src_box_ids: _Aedi,
    l3_src_loc_ids: _Aedi, src_start: _Abxi, src_end: _Abxi,
    tgt_start: _Abxi, tgt_end: _Abxi, cx: _Abx, cy: _Abx, cz: _Abx,
    sx: _Asr, sy: _Asr, sz: _Asr, tx: _Atg, ty: _Atg, tz: _Atg,
    has_chg: _I, cr_s: _Acr, ci_s: _Acr, has_dip: _I,
    pxr: _Adp, pxi: _Adp, pyr: _Adp, pyi: _Adp, pzr: _Adp, pzi: _Adp,
    kr: _R, ki: _R, l_eff: _I, n_ell: _I,
    dir_x: _Adr, dir_y: _Adr, dir_z: _Adr, weights: _Adr, pg: _I,
    f_r: _A_locD, f_i: _A_locD, pot_r: _Atg, pot_i: _Atg,
    gx_r: _Agr, gx_i: _Agr, gy_r: _Agr, gy_i: _Agr, gz_r: _Agr, gz_i: _Agr,
):
    """High-frequency List-3 M2P with Clenshaw T_L and P2P fallback."""
    inv_4pi = 0.079577471545947667884441881686257181
    ikr, iki = -ki * inv_4pi, kr * inv_4pi
    for ti in Fin[_n_leaf_hi]:
        tb = tgt_leaf_ids[ti]
        ts, te, p0, p1 = tgt_start[tb], tgt_end[tb], l3_ptr[ti], l3_ptr[ti + 1]
        if ts >= te or p0 >= p1:
            continue
        hr = local_scratch((n_ell,), _R, init=0.0)
        hi = local_scratch((n_ell,), _R, init=0.0)
        cr = local_scratch((n_ell,), _R, init=0.0)
        ci = local_scratch((n_ell,), _R, init=0.0)
        ar = local_scratch((n_ell,), _R, init=0.0)
        br = local_scratch((n_ell,), _R, init=0.0)
        acc8 = local_scratch((8,), _R, init=None)
        cl2 = local_scratch((2,), _R, init=0.0)
        _init_clenshaw_ab_3d_sub(l_eff, n_ell, ar, br)
        for e in range(p0, p1):
            sb, sloc = l3_src_box_ids[e], l3_src_loc_ids[e]
            bx, by, bz = float(cx[sb]), float(cy[sb]), float(cz[sb])
            for i in range(ts, te):
                txi, tyi, tzi = float(tx[i]), float(ty[i]), float(tz[i])
                dx, dy, dz = txi - bx, tyi - by, tzi - bz
                dist = sqrt(dx * dx + dy * dy + dz * dz)
                _eval_sph_hankel1_up_3d(l_eff, kr * dist, ki * dist, hr, hi)
                for c_i in range(8):
                    acc8[c_i] = 0.0
                if not ((abs(hr[l_eff]) + abs(hi[l_eff])) <= 1.0e4):
                    for j in range(src_start[sb], src_end[sb]):
                        rx, ry = txi - float(sx[j]), tyi - float(sy[j])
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
                else:
                    _fill_clenshaw_hankel_coeffs_3d_sub(
                        l_eff, n_ell, ikr, iki, hr, hi, cr, ci
                    )
                    inv_d = 1.0 / dist
                    dxh, dyh, dzh = dx * inv_d, dy * inv_d, dz * inv_d
                    for d in Fin[_n_dir_hi]:
                        mu = dir_x[d] * dxh + dir_y[d] * dyh + dir_z[d] * dzh
                        _clenshaw_eval_3d_sub(n_ell, mu, ar, br, cr, ci, cl2)
                        b1r, b1i, wt = cl2[0], cl2[1], weights[d]
                        fsr_d, fsi_d = float(f_r[sloc, d]), float(f_i[sloc, d])
                        vr = wt * (b1r * fsr_d - b1i * fsi_d)
                        vi = wt * (b1r * fsi_d + b1i * fsr_d)
                        acc8[0] += vr
                        acc8[1] += vi
                        if pg == 2:
                            ikv_r = -ki * vr - kr * vi
                            ikv_i = -ki * vi + kr * vr
                            acc8[2] += dir_x[d] * ikv_r
                            acc8[3] += dir_x[d] * ikv_i
                            acc8[4] += dir_y[d] * ikv_r
                            acc8[5] += dir_y[d] * ikv_i
                            acc8[6] += dir_z[d] * ikv_r
                            acc8[7] += dir_z[d] * ikv_i
                pot_r[i] = float(pot_r[i]) + acc8[0]
                pot_i[i] = float(pot_i[i]) + acc8[1]
                if pg == 2:
                    gx_r[i] = float(gx_r[i]) + acc8[2]
                    gx_i[i] = float(gx_i[i]) + acc8[3]
                    gy_r[i] = float(gy_r[i]) + acc8[4]
                    gy_i[i] = float(gy_i[i]) + acc8[5]
                    gz_r[i] = float(gz_r[i]) + acc8[6]
                    gz_i[i] = float(gz_i[i]) + acc8[7]


@kernel(non_polyhedral=True)
def eval_list4_high_3d_lir(
    tgt_box_ids: _Alfi, tgt_loc_ids: _Alfi, l4_ptr: _Apti,
    l4_src_box_ids: _Aedi, src_start: _Abxi, src_end: _Abxi,
    tgt_start: _Abxi, tgt_end: _Abxi, cx: _Abx, cy: _Abx, cz: _Abx,
    sx: _Asr, sy: _Asr, sz: _Asr, tx: _Atg, ty: _Atg, tz: _Atg,
    has_chg: _I, cr_s: _Acr, ci_s: _Acr, has_dip: _I,
    pxr: _Adp, pxi: _Adp, pyr: _Adp, pyi: _Adp, pzr: _Adp, pzi: _Adp,
    kr: _R, ki: _R, l_eff: _I, n_ell: _I,
    dir_x: _Adr, dir_y: _Adr, dir_z: _Adr, pg: _I,
    g_r: _A_locD, g_i: _A_locD, pot_r: _Atg, pot_i: _Atg,
    gx_r: _Agr, gx_i: _Agr, gy_r: _Agr, gy_i: _Agr, gz_r: _Agr, gz_i: _Agr,
):
    """High-frequency List-4 P2L with Clenshaw T_L and P2P fallback."""
    inv_4pi = 0.079577471545947667884441881686257181
    ikr, iki = -ki * inv_4pi, kr * inv_4pi
    for ti in Fin[_n_leaf_hi]:
        p0, p1 = l4_ptr[ti], l4_ptr[ti + 1]
        if p0 >= p1:
            continue
        tb, tloc = tgt_box_ids[ti], tgt_loc_ids[ti]
        bx, by, bz = float(cx[tb]), float(cy[tb]), float(cz[tb])
        hr = local_scratch((n_ell,), _R, init=0.0)
        hi = local_scratch((n_ell,), _R, init=0.0)
        cr = local_scratch((n_ell,), _R, init=0.0)
        ci = local_scratch((n_ell,), _R, init=0.0)
        ar = local_scratch((n_ell,), _R, init=0.0)
        br = local_scratch((n_ell,), _R, init=0.0)
        acc8 = local_scratch((8,), _R, init=None)
        cl2 = local_scratch((2,), _R, init=0.0)
        _init_clenshaw_ab_3d_sub(l_eff, n_ell, ar, br)
        for e in range(p0, p1):
            sb = l4_src_box_ids[e]
            for j in range(src_start[sb], src_end[sb]):
                sxj, syj, szj = float(sx[j]), float(sy[j]), float(sz[j])
                dx, dy, dz = bx - sxj, by - syj, bz - szj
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
                        rx, ry = float(tx[i]) - sxj, float(ty[i]) - syj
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
                dxh, dyh, dzh = dx * inv_d, dy * inv_d, dz * inv_d
                for d in Fin[_n_dir_hi]:
                    mu = dir_x[d] * dxh + dir_y[d] * dyh + dir_z[d] * dzh
                    _clenshaw_eval_3d_sub(n_ell, mu, ar, br, cr, ci, cl2)
                    b1r, b1i, wr, wi = cl2[0], cl2[1], qr, qi
                    if has_dip != 0:
                        sdp_r = dir_x[d] * x0 + dir_y[d] * y0 + dir_z[d] * z0
                        sdp_i = dir_x[d] * x1 + dir_y[d] * y1 + dir_z[d] * z1
                        wr += ki * sdp_r + kr * sdp_i
                        wi += ki * sdp_i - kr * sdp_r
                    g_r[tloc, d] = float(g_r[tloc, d]) + (wr * b1r - wi * b1i)
                    g_i[tloc, d] = float(g_i[tloc, d]) + (wr * b1i + wi * b1r)


_F64_HI = np.dtype(np.float64)


def build_high_schedules(
    real_dtype: np.dtype = _F64_HI, *, openmp: bool = True
) -> dict[str, Schedule]:
    """Build checked Loopty schedules for high-frequency M2M/L2L/bridge/List-3/4."""
    dt = np.dtype(real_dtype)
    w_l3 = "Distinct target leaves own pairwise-disjoint target ranges."
    w_l4 = (
        "Distinct same-level target boxes own distinct tgt_loc_ids rows "
        "and pairwise-disjoint [tgt_start, tgt_end) fallback intervals."
    )
    specs = (
        ("eval_m2m_high_3d_lir", eval_m2m_high_3d_lir, "pi", None),
        ("eval_l2l_high_3d_lir", eval_l2l_high_3d_lir, "ci", None),
        ("eval_low_to_high_m2m_3d_lir", eval_low_to_high_m2m_3d_lir, "pi", None),
        ("eval_high_to_low_l2l_3d_lir", eval_high_to_low_l2l_3d_lir, "ci", None),
        ("eval_list3_high_3d_lir", eval_list3_high_3d_lir, "ti", w_l3),
        ("eval_list4_high_3d_lir", eval_list4_high_3d_lir, "ti", w_l4),
    )
    out: dict[str, Schedule] = {}
    for name, fn, par, waive in specs:
        s = Schedule(fn.specialize(T_hi=dt), target="c")
        if openmp:
            kw = {"waive_reason": waive} if waive else {}
            s = s.parallelize_disjoint(par, **kw).schedule_dynamic(
                par, policy="dynamic", chunk=2
            )
        out[name] = s
    return out
