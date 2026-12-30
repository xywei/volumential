# SPDX-License-Identifier: MIT
"""Checked Loopty LIR low-frequency 3D M2M, L2L, and plane-wave M2L kernels.

Migrates ``eval_m2m_low_3d_c``, ``eval_l2l_low_3d_c``, and
``eval_m2l_pw_axis_3d_c`` (including real/complex Wigner rotation, azimuthal
z-twist, coaxial point-and-shoot shifts, and 6-cone streaming plane-wave
diagonal M2L) onto checked ``@kernel(non_polyhedral=True)`` Loopty LIR stages.
"""

from __future__ import annotations

import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel, local_scratch


(
    _n_par_lt,
    _n_ch_lt,
    _n_d_lt,
    _n_doff_lt,
    _phi_s_lt,
    _nm_p_lt,
    _nm_c_lt,
    _n_mmin_lt,
    _p_p1_lt,
    _p_c1_lt,
    _n_box_pw,
    _n_rad_pw,
    _n_dir_pw,
    _n_rad1_pw,
    _n_dft_pw,
    _n_rot_pw,
    _n_rotoff_pw,
    _n_ptr_pw,
    _n_pe_pw,
    _n_ne_pw,
    _nm_pw,
    _p1_pw,
) = dims(
    "n_par_lt n_ch_lt n_d_lt n_doff_lt phi_s_lt nm_p_lt nm_c_lt "
    "n_mmin_lt p_p1_lt p_c1_lt n_box_pw n_rad_pw n_dir_pw n_rad1_pw "
    "n_dft_pw n_rot_pw n_rotoff_pw n_ptr_pw n_pe_pw n_ne_pw nm_pw p1_pw"
)


# ---------------------------------------------------------------------------
# 1. Shared Wigner Rotation & Azimuthal Z-Twist Sub-@kernels
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _apply_real_wigner_3d(
    p: np.int32,  # pyright: ignore
    d_flat: Arr[Fin[_n_d_lt], Real],  # pyright: ignore
    d_off: Arr[Fin[_n_doff_lt], np.int32],  # pyright: ignore
    transpose: np.int32,  # pyright: ignore
    in_r: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    in_i: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    out_r: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    out_i: Arr[Fin[_nm_pw], Real],  # pyright: ignore
):
    """Apply block-diagonal real Wigner d-matrix D[n] (or D[n]^T) to SH modes."""
    for n in range(p + 1):
        sz = 2 * n + 1
        base = n * n
        off = d_off[n]
        if transpose == 0:
            for i in range(sz):
                row_off = off + i * sz
                sr = 0.0
                si = 0.0
                for j in range(sz):
                    v = d_flat[row_off + j]
                    sr += v * in_r[base + j]
                    si += v * in_i[base + j]
                out_r[base + i] = sr
                out_i[base + i] = si
        else:
            for i in range(sz):
                out_r[base + i] = 0.0
                out_i[base + i] = 0.0
            for j in range(sz):
                row_off = off + j * sz
                xrj = in_r[base + j]
                xij = in_i[base + j]
                for i in range(sz):
                    v = d_flat[row_off + i]
                    out_r[base + i] += v * xrj
                    out_i[base + i] += v * xij


@kernel(non_polyhedral=True)
def _apply_complex_wigner_3d(
    p: np.int32,  # pyright: ignore
    dr_flat: Arr[Fin[_n_rot_pw], Real],  # pyright: ignore
    di_flat: Arr[Fin[_n_rot_pw], Real],  # pyright: ignore
    d_off: Arr[Fin[_n_rotoff_pw], np.int32],  # pyright: ignore
    adjoint: np.int32,  # pyright: ignore
    in_r: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    in_i: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    out_r: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    out_i: Arr[Fin[_nm_pw], Real],  # pyright: ignore
):
    """Apply block-diagonal complex unitary Wigner rotation D or D^H."""
    for n in range(p + 1):
        sz = 2 * n + 1
        base = n * n
        off = d_off[n]
        if adjoint == 0:
            for i in range(sz):
                row_off = off + i * sz
                sr = 0.0
                si = 0.0
                for j in range(sz):
                    rr = dr_flat[row_off + j]
                    ri = di_flat[row_off + j]
                    xr = in_r[base + j]
                    xi = in_i[base + j]
                    sr += rr * xr - ri * xi
                    si += rr * xi + ri * xr
                out_r[base + i] = sr
                out_i[base + i] = si
        else:
            for i in range(sz):
                out_r[base + i] = 0.0
                out_i[base + i] = 0.0
            for j in range(sz):
                row_off = off + j * sz
                xrj = in_r[base + j]
                xij = in_i[base + j]
                for i in range(sz):
                    rr = dr_flat[row_off + i]
                    ri = di_flat[row_off + i]
                    out_r[base + i] += rr * xrj + ri * xij
                    out_i[base + i] += rr * xij - ri * xrj


@kernel(non_polyhedral=True)
def _apply_z_twist_3d(
    p: np.int32,  # pyright: ignore
    sign: np.int32,  # pyright: ignore
    c_phi: Arr[Fin[_phi_s_lt], Real],  # pyright: ignore
    s_phi: Arr[Fin[_phi_s_lt], Real],  # pyright: ignore
    in_r: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    in_i: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    out_r: Arr[Fin[_nm_pw], Real],  # pyright: ignore
    out_i: Arr[Fin[_nm_pw], Real],  # pyright: ignore
):
    """Apply azimuthal z-twist exp(i * sign * m * phi_q) to SH modes."""
    for n in range(p + 1):
        base = n * n + n
        out_r[base] = in_r[base]
        out_i[base] = in_i[base]
        for m in range(1, n + 1):
            cm = c_phi[m]
            sm = s_phi[m]
            if sign <= 0:
                sm = -sm
            xrp = in_r[base + m]
            xip = in_i[base + m]
            out_r[base + m] = xrp * cm - xip * sm
            out_i[base + m] = xrp * sm + xip * cm
            xrm = in_r[base - m]
            xim = in_i[base - m]
            out_r[base - m] = xrm * cm + xim * sm
            out_i[base - m] = xim * cm - xrm * sm


# ---------------------------------------------------------------------------
# 2. Low-Frequency Coaxial Point-and-Shoot M2M & L2L
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def eval_m2m_low_3d_lir(
    parent_children_loc: Arr[Fin[_n_par_lt], Fin[8], np.int32],  # pyright: ignore
    p_p: np.int32,  # pyright: ignore
    p_c: np.int32,  # pyright: ignore
    p_min: np.int32,  # pyright: ignore
    d_pos_flat: Arr[Fin[_n_d_lt], Real],  # pyright: ignore
    d_neg_flat: Arr[Fin[_n_d_lt], Real],  # pyright: ignore
    d_off: Arr[Fin[_n_doff_lt], np.int32],  # pyright: ignore
    c_phi_tab: Arr[Fin[4], Fin[_phi_s_lt], Real],  # pyright: ignore
    s_phi_tab: Arr[Fin[4], Fin[_phi_s_lt], Real],  # pyright: ignore
    coax_r: Arr[Fin[_n_mmin_lt], Fin[_p_p1_lt], Fin[_p_c1_lt], Real],  # pyright: ignore
    coax_i: Arr[Fin[_n_mmin_lt], Fin[_p_p1_lt], Fin[_p_c1_lt], Real],  # pyright: ignore
    mc_r: Arr[Fin[_n_ch_lt], Fin[_nm_c_lt], Real],  # pyright: ignore
    mc_i: Arr[Fin[_n_ch_lt], Fin[_nm_c_lt], Real],  # pyright: ignore
    mp_r: Arr[Fin[_n_par_lt], Fin[_nm_p_lt], Real],  # pyright: ignore
    mp_i: Arr[Fin[_n_par_lt], Fin[_nm_p_lt], Real],  # pyright: ignore
):
    """Low-frequency 3D coaxial point-and-shoot M2M across 8 child octants."""
    for pi in Fin[_n_par_lt]:
        t0r = local_scratch((_nm_c_lt,), Real, init=0.0)
        t0i = local_scratch((_nm_c_lt,), Real, init=0.0)
        t1r = local_scratch((_nm_c_lt,), Real, init=0.0)
        t1i = local_scratch((_nm_c_lt,), Real, init=0.0)
        t2r = local_scratch((_nm_c_lt,), Real, init=0.0)
        t2i = local_scratch((_nm_c_lt,), Real, init=0.0)
        t3r = local_scratch((_nm_p_lt,), Real, init=0.0)
        t3i = local_scratch((_nm_p_lt,), Real, init=0.0)
        t4r = local_scratch((_nm_p_lt,), Real, init=0.0)
        t4i = local_scratch((_nm_p_lt,), Real, init=0.0)
        cf_row = local_scratch((_phi_s_lt,), Real, init=0.0)
        sf_row = local_scratch((_phi_s_lt,), Real, init=0.0)

        for oct_i in range(8):
            cloc = parent_children_loc[pi, oct_i]
            if cloc < 0:
                continue
            q_xy = oct_i % 4
            oz = oct_i // 4

            for k in Fin[_phi_s_lt]:
                cf_row[k] = c_phi_tab[q_xy, k]
                sf_row[k] = s_phi_tab[q_xy, k]
            for k in Fin[_nm_c_lt]:
                t0r[k] = mc_r[cloc, k]
                t0i[k] = mc_i[cloc, k]

            _apply_z_twist_3d(
                p_c,
                1,
                cf_row,
                sf_row,
                t0r,
                t0i,
                t1r,
                t1i,
            )
            if oz != 0:
                _apply_real_wigner_3d(p_c, d_pos_flat, d_off, 0, t1r, t1i, t2r, t2i)
            else:
                _apply_real_wigner_3d(p_c, d_neg_flat, d_off, 0, t1r, t1i, t2r, t2i)

            for k in Fin[_nm_p_lt]:
                t3r[k] = 0.0
                t3i[k] = 0.0

            for m in range(-p_min, p_min + 1):
                am = m
                if am < 0:
                    am = -am
                for np_ in range(am, p_p + 1):
                    sr = 0.0
                    si = 0.0
                    for nc in range(am, p_c + 1):
                        id_c = nc * nc + nc + m
                        xr = t2r[id_c]
                        xi = t2i[id_c]
                        cr_ = coax_r[am, np_, nc]
                        ci_ = coax_i[am, np_, nc]
                        sr += cr_ * xr - ci_ * xi
                        si += cr_ * xi + ci_ * xr
                    id_p = np_ * np_ + np_ + m
                    t3r[id_p] = sr
                    t3i[id_p] = si

            if oz != 0:
                _apply_real_wigner_3d(p_p, d_pos_flat, d_off, 1, t3r, t3i, t4r, t4i)
            else:
                _apply_real_wigner_3d(p_p, d_neg_flat, d_off, 1, t3r, t3i, t4r, t4i)
            _apply_z_twist_3d(
                p_p,
                -1,
                cf_row,
                sf_row,
                t4r,
                t4i,
                t3r,
                t3i,
            )

            for k in Fin[_nm_p_lt]:
                mp_r[pi, k] += t3r[k]
                mp_i[pi, k] += t3i[k]


@kernel(non_polyhedral=True)
def eval_l2l_low_3d_lir(
    child_parent_loc: Arr[Fin[_n_ch_lt], np.int32],  # pyright: ignore
    child_oct: Arr[Fin[_n_ch_lt], np.int32],  # pyright: ignore
    p_p: np.int32,  # pyright: ignore
    p_c: np.int32,  # pyright: ignore
    p_min: np.int32,  # pyright: ignore
    d_pos_flat: Arr[Fin[_n_d_lt], Real],  # pyright: ignore
    d_neg_flat: Arr[Fin[_n_d_lt], Real],  # pyright: ignore
    d_off: Arr[Fin[_n_doff_lt], np.int32],  # pyright: ignore
    c_phi_tab: Arr[Fin[4], Fin[_phi_s_lt], Real],  # pyright: ignore
    s_phi_tab: Arr[Fin[4], Fin[_phi_s_lt], Real],  # pyright: ignore
    coax_r: Arr[Fin[_n_mmin_lt], Fin[_p_c1_lt], Fin[_p_p1_lt], Real],  # pyright: ignore
    coax_i: Arr[Fin[_n_mmin_lt], Fin[_p_c1_lt], Fin[_p_p1_lt], Real],  # pyright: ignore
    lp_r: Arr[Fin[_n_par_lt], Fin[_nm_p_lt], Real],  # pyright: ignore
    lp_i: Arr[Fin[_n_par_lt], Fin[_nm_p_lt], Real],  # pyright: ignore
    lc_r: Arr[Fin[_n_ch_lt], Fin[_nm_c_lt], Real],  # pyright: ignore
    lc_i: Arr[Fin[_n_ch_lt], Fin[_nm_c_lt], Real],  # pyright: ignore
):
    """Low-frequency 3D coaxial point-and-shoot L2L from parent to child boxes."""
    for ci in Fin[_n_ch_lt]:
        ploc = child_parent_loc[ci]
        if ploc < 0:
            continue
        oct_i = child_oct[ci]
        q_xy = oct_i % 4
        oz = oct_i // 4

        t0r = local_scratch((_nm_p_lt,), Real, init=0.0)
        t0i = local_scratch((_nm_p_lt,), Real, init=0.0)
        t1r = local_scratch((_nm_p_lt,), Real, init=0.0)
        t1i = local_scratch((_nm_p_lt,), Real, init=0.0)
        t2r = local_scratch((_nm_p_lt,), Real, init=0.0)
        t2i = local_scratch((_nm_p_lt,), Real, init=0.0)
        t3r = local_scratch((_nm_c_lt,), Real, init=0.0)
        t3i = local_scratch((_nm_c_lt,), Real, init=0.0)
        t4r = local_scratch((_nm_c_lt,), Real, init=0.0)
        t4i = local_scratch((_nm_c_lt,), Real, init=0.0)
        cf_row = local_scratch((_phi_s_lt,), Real, init=0.0)
        sf_row = local_scratch((_phi_s_lt,), Real, init=0.0)

        for k in Fin[_phi_s_lt]:
            cf_row[k] = c_phi_tab[q_xy, k]
            sf_row[k] = s_phi_tab[q_xy, k]
        for k in Fin[_nm_p_lt]:
            t0r[k] = lp_r[ploc, k]
            t0i[k] = lp_i[ploc, k]

        _apply_z_twist_3d(
            p_p,
            1,
            cf_row,
            sf_row,
            t0r,
            t0i,
            t1r,
            t1i,
        )
        if oz != 0:
            _apply_real_wigner_3d(p_p, d_pos_flat, d_off, 0, t1r, t1i, t2r, t2i)
        else:
            _apply_real_wigner_3d(p_p, d_neg_flat, d_off, 0, t1r, t1i, t2r, t2i)

        for m in range(-p_min, p_min + 1):
            am = m
            if am < 0:
                am = -am
            for nc in range(am, p_c + 1):
                sr = 0.0
                si = 0.0
                for np_ in range(am, p_p + 1):
                    id_p = np_ * np_ + np_ + m
                    xr = t2r[id_p]
                    xi = t2i[id_p]
                    cr_ = coax_r[am, nc, np_]
                    ci_ = coax_i[am, nc, np_]
                    sr += cr_ * xr - ci_ * xi
                    si += cr_ * xi + ci_ * xr
                id_c = nc * nc + nc + m
                t3r[id_c] = sr
                t3i[id_c] = si

        if oz != 0:
            _apply_real_wigner_3d(p_c, d_pos_flat, d_off, 1, t3r, t3i, t4r, t4i)
        else:
            _apply_real_wigner_3d(p_c, d_neg_flat, d_off, 1, t3r, t3i, t4r, t4i)
        _apply_z_twist_3d(
            p_c,
            -1,
            cf_row,
            sf_row,
            t4r,
            t4i,
            t3r,
            t3i,
        )

        for k in Fin[_nm_c_lt]:
            lc_r[ci, k] += t3r[k]
            lc_i[ci, k] += t3i[k]


# ---------------------------------------------------------------------------
# 3. Low-Frequency Streaming 6-Cone Plane-Wave Diagonal M2L (DFT + M2E + E2EL)
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def eval_m2l_pw_dft_prep_3d_lir(
    ring_off: Arr[Fin[_n_rad1_pw], np.int32],  # pyright: ignore
    ring_m: Arr[Fin[_n_rad_pw], np.int32],  # pyright: ignore
    dft_off: Arr[Fin[_n_rad1_pw], np.int32],  # pyright: ignore
    dft_klim: Arr[Fin[_n_rad_pw], np.int32],  # pyright: ignore
    cos_phi: Arr[Fin[_n_dir_pw], Real],  # pyright: ignore
    sin_phi: Arr[Fin[_n_dir_pw], Real],  # pyright: ignore
    dft_c: Arr[Fin[_n_dft_pw], Real],  # pyright: ignore
    dft_s: Arr[Fin[_n_dft_pw], Real],  # pyright: ignore
):
    """Build contiguous per-ring azimuthal cosine/sine DFT lookup tables."""
    for j in Fin[_n_rad_pw]:
        m_ring = ring_m[j]
        kl = dft_klim[j]
        d0 = ring_off[j]
        doff = dft_off[j]
        for k in range(kl + 1):
            base = doff + k * m_ring
            idx_a = 0
            for q in range(m_ring):
                dft_c[base + q] = cos_phi[d0 + idx_a]
                dft_s[base + q] = sin_phi[d0 + idx_a]
                idx_a += k
                if idx_a >= m_ring:
                    idx_a -= m_ring


@kernel(non_polyhedral=True)
def eval_m2l_pw_m2e_3d_lir(
    p: np.int32,  # pyright: ignore
    use_rot: np.int32,  # pyright: ignore
    max_m: np.int32,  # pyright: ignore
    n_what: np.int32,  # pyright: ignore
    rot_r: Arr[Fin[_n_rot_pw], Real],  # pyright: ignore
    rot_i: Arr[Fin[_n_rot_pw], Real],  # pyright: ignore
    rot_off: Arr[Fin[_n_rotoff_pw], np.int32],  # pyright: ignore
    ring_off: Arr[Fin[_n_rad1_pw], np.int32],  # pyright: ignore
    ring_m: Arr[Fin[_n_rad_pw], np.int32],  # pyright: ignore
    dft_off: Arr[Fin[_n_rad1_pw], np.int32],  # pyright: ignore
    dft_klim: Arr[Fin[_n_rad_pw], np.int32],  # pyright: ignore
    dft_c: Arr[Fin[_n_dft_pw], Real],  # pyright: ignore
    dft_s: Arr[Fin[_n_dft_pw], Real],  # pyright: ignore
    qm2e_r: Arr[Fin[_p1_pw], Fin[_n_rad_pw], Fin[_p1_pw], Real],  # pyright: ignore
    qm2e_i: Arr[Fin[_p1_pw], Fin[_n_rad_pw], Fin[_p1_pw], Real],  # pyright: ignore
    m_r: Arr[Fin[_n_box_pw], Fin[_nm_pw], Real],  # pyright: ignore
    m_i: Arr[Fin[_n_box_pw], Fin[_nm_pw], Real],  # pyright: ignore
    wp_r: Arr[Fin[_n_box_pw], Fin[_n_dir_pw], Real],  # pyright: ignore
    wp_i: Arr[Fin[_n_box_pw], Fin[_n_dir_pw], Real],  # pyright: ignore
    wn_r: Arr[Fin[_n_box_pw], Fin[_n_dir_pw], Real],  # pyright: ignore
    wn_i: Arr[Fin[_n_box_pw], Fin[_n_dir_pw], Real],  # pyright: ignore
):
    """Stage 1 of 6-cone plane-wave M2L: convert SH moments to +/-axis waves."""
    for b in Fin[_n_box_pw]:
        mrot_r = local_scratch((_nm_pw,), Real, init=0.0)
        mrot_i = local_scratch((_nm_pw,), Real, init=0.0)
        fp_r = local_scratch((max_m,), Real, init=0.0)
        fp_i = local_scratch((max_m,), Real, init=0.0)
        fn_r = local_scratch((max_m,), Real, init=0.0)
        fn_i = local_scratch((max_m,), Real, init=0.0)
        wp_hat_r = local_scratch((n_what,), Real, init=0.0)
        wp_hat_i = local_scratch((n_what,), Real, init=0.0)
        wn_hat_r = local_scratch((n_what,), Real, init=0.0)
        wn_hat_i = local_scratch((n_what,), Real, init=0.0)

        if use_rot != 0:
            _apply_complex_wigner_3d(
                p, rot_r, rot_i, rot_off, 0, m_r[b, :], m_i[b, :], mrot_r, mrot_i
            )
        else:
            for k in Fin[_nm_pw]:
                mrot_r[k] = m_r[b, k]
                mrot_i[k] = m_i[b, k]

        for j in Fin[_n_rad_pw]:
            m_ring = ring_m[j]
            d0 = ring_off[j]
            kl = dft_klim[j]
            doff = dft_off[j]

            for m in range(-p, p + 1):
                am = m
                if am < 0:
                    am = -am
                ev_r = 0.0
                ev_i = 0.0
                od_r = 0.0
                od_i = 0.0
                for n in range(am, p + 1, 2):
                    idx = n * n + n + m
                    qr = qm2e_r[am, j, n]
                    qi = qm2e_i[am, j, n]
                    mr_ = mrot_r[idx]
                    mi_ = mrot_i[idx]
                    ev_r += qr * mr_ - qi * mi_
                    ev_i += qr * mi_ + qi * mr_
                for n in range(am + 1, p + 1, 2):
                    idx = n * n + n + m
                    qr = qm2e_r[am, j, n]
                    qi = qm2e_i[am, j, n]
                    mr_ = mrot_r[idx]
                    mi_ = mrot_i[idx]
                    od_r += qr * mr_ - qi * mi_
                    od_i += qr * mi_ + qi * mr_
                wp_hat_r[m + p] = ev_r + od_r
                wp_hat_i[m + p] = ev_i + od_i
                wn_hat_r[m + p] = ev_r - od_r
                wn_hat_i[m + p] = ev_i - od_i

            for q in range(m_ring):
                fp_r[q] = 0.0
                fp_i[q] = 0.0
                fn_r[q] = 0.0
                fn_i[q] = 0.0
            for m in range(-p, p + 1):
                k_m = m % m_ring
                if k_m < 0:
                    k_m += m_ring
                fp_r[k_m] += wp_hat_r[m + p]
                fp_i[k_m] += wp_hat_i[m + p]
                fn_r[k_m] += wn_hat_r[m + p]
                fn_i[k_m] += wn_hat_i[m + p]

            f0pr = fp_r[0]
            f0pi = fp_i[0]
            f0nr = fn_r[0]
            f0ni = fn_i[0]
            for q in range(m_ring):
                wp_r[b, d0 + q] = f0pr
                wp_i[b, d0 + q] = f0pi
                wn_r[b, d0 + q] = f0nr
                wn_i[b, d0 + q] = f0ni

            k_pair_end = (m_ring - 1) // 2
            k_pair_end = min(k_pair_end, kl)
            for k in range(1, k_pair_end + 1):
                km = m_ring - k
                p_sr = fp_r[k] + fp_r[km]
                p_si = fp_i[k] + fp_i[km]
                p_dr = -(fp_i[k] - fp_i[km])
                p_di = fp_r[k] - fp_r[km]
                n_sr = fn_r[k] + fn_r[km]
                n_si = fn_i[k] + fn_i[km]
                n_dr = -(fn_i[k] - fn_i[km])
                n_di = fn_r[k] - fn_r[km]
                k_off = doff + k * m_ring
                for q in range(m_ring):
                    ck = dft_c[k_off + q]
                    sk = dft_s[k_off + q]
                    wp_r[b, d0 + q] += p_sr * ck + p_dr * sk
                    wp_i[b, d0 + q] += p_si * ck + p_di * sk
                    wn_r[b, d0 + q] += n_sr * ck + n_dr * sk
                    wn_i[b, d0 + q] += n_si * ck + n_di * sk

            if (m_ring % 2) == 0 and (m_ring // 2) <= kl:
                kh = m_ring // 2
                pr_h = fp_r[kh]
                pi_h = fp_i[kh]
                nr_h = fn_r[kh]
                ni_h = fn_i[kh]
                kh_off = doff + kh * m_ring
                for q in range(m_ring):
                    ck = dft_c[kh_off + q]
                    wp_r[b, d0 + q] += pr_h * ck
                    wp_i[b, d0 + q] += pi_h * ck
                    wn_r[b, d0 + q] += nr_h * ck
                    wn_i[b, d0 + q] += ni_h * ck


@kernel(non_polyhedral=True)
def eval_m2l_pw_e2el_3d_lir(
    p: np.int32,  # pyright: ignore
    use_rot: np.int32,  # pyright: ignore
    max_m: np.int32,  # pyright: ignore
    rot_r: Arr[Fin[_n_rot_pw], Real],  # pyright: ignore
    rot_i: Arr[Fin[_n_rot_pw], Real],  # pyright: ignore
    rot_off: Arr[Fin[_n_rotoff_pw], np.int32],  # pyright: ignore
    ring_off: Arr[Fin[_n_rad1_pw], np.int32],  # pyright: ignore
    ring_m: Arr[Fin[_n_rad_pw], np.int32],  # pyright: ignore
    dft_off: Arr[Fin[_n_rad1_pw], np.int32],  # pyright: ignore
    dft_klim: Arr[Fin[_n_rad_pw], np.int32],  # pyright: ignore
    dft_c: Arr[Fin[_n_dft_pw], Real],  # pyright: ignore
    dft_s: Arr[Fin[_n_dft_pw], Real],  # pyright: ignore
    qe2l_r: Arr[Fin[_p1_pw], Fin[_n_rad_pw], Fin[_p1_pw], Real],  # pyright: ignore
    qe2l_i: Arr[Fin[_p1_pw], Fin[_n_rad_pw], Fin[_p1_pw], Real],  # pyright: ignore
    t_uv_r: Arr[Fin[49], Fin[_n_dir_pw], Real],  # pyright: ignore
    t_uv_i: Arr[Fin[49], Fin[_n_dir_pw], Real],  # pyright: ignore
    t_w_r: Arr[Fin[2], Fin[_n_dir_pw], Real],  # pyright: ignore
    t_w_i: Arr[Fin[2], Fin[_n_dir_pw], Real],  # pyright: ignore
    pos_ptr: Arr[Fin[_n_ptr_pw], np.int32],  # pyright: ignore
    pos_src: Arr[Fin[_n_pe_pw], np.int32],  # pyright: ignore
    pos_uv: Arr[Fin[_n_pe_pw], np.int32],  # pyright: ignore
    pos_dw: Arr[Fin[_n_pe_pw], np.int32],  # pyright: ignore
    neg_ptr: Arr[Fin[_n_ptr_pw], np.int32],  # pyright: ignore
    neg_src: Arr[Fin[_n_ne_pw], np.int32],  # pyright: ignore
    neg_uv: Arr[Fin[_n_ne_pw], np.int32],  # pyright: ignore
    neg_dw: Arr[Fin[_n_ne_pw], np.int32],  # pyright: ignore
    wp_r: Arr[Fin[_n_box_pw], Fin[_n_dir_pw], Real],  # pyright: ignore
    wp_i: Arr[Fin[_n_box_pw], Fin[_n_dir_pw], Real],  # pyright: ignore
    wn_r: Arr[Fin[_n_box_pw], Fin[_n_dir_pw], Real],  # pyright: ignore
    wn_i: Arr[Fin[_n_box_pw], Fin[_n_dir_pw], Real],  # pyright: ignore
    l_r: Arr[Fin[_n_box_pw], Fin[_nm_pw], Real],  # pyright: ignore
    l_i: Arr[Fin[_n_box_pw], Fin[_nm_pw], Real],  # pyright: ignore
):
    """Stage 2 of 6-cone plane-wave M2L: fused E2E + E2L per target box."""
    for t in Fin[_n_box_pw]:
        pp0 = pos_ptr[t]
        pp1 = pos_ptr[t + 1]
        np0 = neg_ptr[t]
        np1 = neg_ptr[t + 1]
        if pp0 >= pp1 and np0 >= np1:
            continue

        a2_r = local_scratch((_n_dir_pw,), Real, init=0.0)
        a2_i = local_scratch((_n_dir_pw,), Real, init=0.0)
        a3_r = local_scratch((_n_dir_pw,), Real, init=0.0)
        a3_i = local_scratch((_n_dir_pw,), Real, init=0.0)
        vp_r = local_scratch((_n_dir_pw,), Real, init=0.0)
        vp_i = local_scratch((_n_dir_pw,), Real, init=0.0)
        vn_r = local_scratch((_n_dir_pw,), Real, init=0.0)
        vn_i = local_scratch((_n_dir_pw,), Real, init=0.0)
        hp_r = local_scratch((max_m,), Real, init=0.0)
        hp_i = local_scratch((max_m,), Real, init=0.0)
        hn_r = local_scratch((max_m,), Real, init=0.0)
        hn_i = local_scratch((max_m,), Real, init=0.0)
        lrot_r = local_scratch((_nm_pw,), Real, init=0.0)
        lrot_i = local_scratch((_nm_pw,), Real, init=0.0)
        lout_r = local_scratch((_nm_pw,), Real, init=0.0)
        lout_i = local_scratch((_nm_pw,), Real, init=0.0)

        has_pos = 0
        if pp0 < pp1:
            has_pos = 1
        has_neg = 0
        if np0 < np1:
            has_neg = 1

        if has_pos != 0:
            used2 = 0
            used3 = 0
            for e in range(pp0, pp1):
                s = pos_src[e]
                uv = pos_uv[e]
                if pos_dw[e] == 2:
                    used2 = 1
                    for d in Fin[_n_dir_pw]:
                        tr = t_uv_r[uv, d]
                        ti = t_uv_i[uv, d]
                        wr = wp_r[s, d]
                        wi = wp_i[s, d]
                        a2_r[d] += tr * wr - ti * wi
                        a2_i[d] += tr * wi + ti * wr
                else:
                    used3 = 1
                    for d in Fin[_n_dir_pw]:
                        tr = t_uv_r[uv, d]
                        ti = t_uv_i[uv, d]
                        wr = wp_r[s, d]
                        wi = wp_i[s, d]
                        a3_r[d] += tr * wr - ti * wi
                        a3_i[d] += tr * wi + ti * wr
            if used2 != 0 and used3 != 0:
                for d in Fin[_n_dir_pw]:
                    vp_r[d] = (t_w_r[0, d] * a2_r[d] - t_w_i[0, d] * a2_i[d]) + (
                        t_w_r[1, d] * a3_r[d] - t_w_i[1, d] * a3_i[d]
                    )
                    vp_i[d] = (t_w_r[0, d] * a2_i[d] + t_w_i[0, d] * a2_r[d]) + (
                        t_w_r[1, d] * a3_i[d] + t_w_i[1, d] * a3_r[d]
                    )
            elif used2 != 0:
                for d in Fin[_n_dir_pw]:
                    vp_r[d] = t_w_r[0, d] * a2_r[d] - t_w_i[0, d] * a2_i[d]
                    vp_i[d] = t_w_r[0, d] * a2_i[d] + t_w_i[0, d] * a2_r[d]
            else:
                for d in Fin[_n_dir_pw]:
                    vp_r[d] = t_w_r[1, d] * a3_r[d] - t_w_i[1, d] * a3_i[d]
                    vp_i[d] = t_w_r[1, d] * a3_i[d] + t_w_i[1, d] * a3_r[d]

        if has_neg != 0:
            for d in Fin[_n_dir_pw]:
                a2_r[d] = 0.0
                a2_i[d] = 0.0
                a3_r[d] = 0.0
                a3_i[d] = 0.0
            used2 = 0
            used3 = 0
            for e in range(np0, np1):
                s = neg_src[e]
                uv = neg_uv[e]
                if neg_dw[e] == 2:
                    used2 = 1
                    for d in Fin[_n_dir_pw]:
                        tr = t_uv_r[uv, d]
                        ti = t_uv_i[uv, d]
                        wr = wn_r[s, d]
                        wi = wn_i[s, d]
                        a2_r[d] += tr * wr - ti * wi
                        a2_i[d] += tr * wi + ti * wr
                else:
                    used3 = 1
                    for d in Fin[_n_dir_pw]:
                        tr = t_uv_r[uv, d]
                        ti = t_uv_i[uv, d]
                        wr = wn_r[s, d]
                        wi = wn_i[s, d]
                        a3_r[d] += tr * wr - ti * wi
                        a3_i[d] += tr * wi + ti * wr
            if used2 != 0 and used3 != 0:
                for d in Fin[_n_dir_pw]:
                    vn_r[d] = (t_w_r[0, d] * a2_r[d] - t_w_i[0, d] * a2_i[d]) + (
                        t_w_r[1, d] * a3_r[d] - t_w_i[1, d] * a3_i[d]
                    )
                    vn_i[d] = (t_w_r[0, d] * a2_i[d] + t_w_i[0, d] * a2_r[d]) + (
                        t_w_r[1, d] * a3_i[d] + t_w_i[1, d] * a3_r[d]
                    )
            elif used2 != 0:
                for d in Fin[_n_dir_pw]:
                    vn_r[d] = t_w_r[0, d] * a2_r[d] - t_w_i[0, d] * a2_i[d]
                    vn_i[d] = t_w_r[0, d] * a2_i[d] + t_w_i[0, d] * a2_r[d]
            else:
                for d in Fin[_n_dir_pw]:
                    vn_r[d] = t_w_r[1, d] * a3_r[d] - t_w_i[1, d] * a3_i[d]
                    vn_i[d] = t_w_r[1, d] * a3_i[d] + t_w_i[1, d] * a3_r[d]

        for j in Fin[_n_rad_pw]:
            m_ring = ring_m[j]
            d0 = ring_off[j]
            kl = dft_klim[j]
            doff = dft_off[j]

            p0r = 0.0
            p0i = 0.0
            n0r = 0.0
            n0i = 0.0
            if has_pos != 0:
                for q in range(m_ring):
                    p0r += vp_r[d0 + q]
                    p0i += vp_i[d0 + q]
            if has_neg != 0:
                for q in range(m_ring):
                    n0r += vn_r[d0 + q]
                    n0i += vn_i[d0 + q]
            hp_r[0] = p0r
            hp_i[0] = p0i
            hn_r[0] = n0r
            hn_i[0] = n0i

            k_pair_end = (m_ring - 1) // 2
            k_pair_end = min(k_pair_end, kl)
            for k in range(1, k_pair_end + 1):
                km = m_ring - k
                k_off = doff + k * m_ring
                pcr = 0.0
                pci = 0.0
                psr = 0.0
                psi = 0.0
                ncr = 0.0
                nci = 0.0
                nsr = 0.0
                nsi = 0.0
                if has_pos != 0:
                    for q in range(m_ring):
                        ck = dft_c[k_off + q]
                        sk = dft_s[k_off + q]
                        pcr += vp_r[d0 + q] * ck
                        pci += vp_i[d0 + q] * ck
                        psr += vp_r[d0 + q] * sk
                        psi += vp_i[d0 + q] * sk
                if has_neg != 0:
                    for q in range(m_ring):
                        ck = dft_c[k_off + q]
                        sk = dft_s[k_off + q]
                        ncr += vn_r[d0 + q] * ck
                        nci += vn_i[d0 + q] * ck
                        nsr += vn_r[d0 + q] * sk
                        nsi += vn_i[d0 + q] * sk
                hp_r[k] = pcr + psi
                hp_i[k] = pci - psr
                hp_r[km] = pcr - psi
                hp_i[km] = pci + psr
                hn_r[k] = ncr + nsi
                hn_i[k] = nci - nsr
                hn_r[km] = ncr - nsi
                hn_i[km] = nci + nsr

            if (m_ring % 2) == 0 and (m_ring // 2) <= kl:
                kh = m_ring // 2
                kh_off = doff + kh * m_ring
                pcr = 0.0
                pci = 0.0
                ncr = 0.0
                nci = 0.0
                if has_pos != 0:
                    for q in range(m_ring):
                        ck = dft_c[kh_off + q]
                        pcr += vp_r[d0 + q] * ck
                        pci += vp_i[d0 + q] * ck
                if has_neg != 0:
                    for q in range(m_ring):
                        ck = dft_c[kh_off + q]
                        ncr += vn_r[d0 + q] * ck
                        nci += vn_i[d0 + q] * ck
                hp_r[kh] = pcr
                hp_i[kh] = pci
                hn_r[kh] = ncr
                hn_i[kh] = nci

            for m in range(-p, p + 1):
                am = m
                if am < 0:
                    am = -am
                k_m = m % m_ring
                if k_m < 0:
                    k_m += m_ring
                ev_r = hp_r[k_m] + hn_r[k_m]
                ev_i = hp_i[k_m] + hn_i[k_m]
                od_r = hp_r[k_m] - hn_r[k_m]
                od_i = hp_i[k_m] - hn_i[k_m]
                for n in range(am, p + 1, 2):
                    idx = n * n + n + m
                    qr = qe2l_r[am, j, n]
                    qi = qe2l_i[am, j, n]
                    lrot_r[idx] += qr * ev_r - qi * ev_i
                    lrot_i[idx] += qr * ev_i + qi * ev_r
                for n in range(am + 1, p + 1, 2):
                    idx = n * n + n + m
                    qr = qe2l_r[am, j, n]
                    qi = qe2l_i[am, j, n]
                    lrot_r[idx] += qr * od_r - qi * od_i
                    lrot_i[idx] += qr * od_i + qi * od_r

        if use_rot != 0:
            _apply_complex_wigner_3d(
                p, rot_r, rot_i, rot_off, 1, lrot_r, lrot_i, lout_r, lout_i
            )
            for k in Fin[_nm_pw]:
                l_r[t, k] += lout_r[k]
                l_i[t, k] += lout_i[k]
        else:
            for k in Fin[_nm_pw]:
                l_r[t, k] += lrot_r[k]
                l_i[t, k] += lrot_i[k]


def build_low_trans_schedules(*, openmp: bool = True) -> dict[str, Schedule]:
    """Build checked Loopty schedules for low-frequency M2M, L2L, and PW M2L."""
    s_m2m = Schedule(eval_m2m_low_3d_lir, target="c")
    s_l2l = Schedule(eval_l2l_low_3d_lir, target="c")
    s_dft = Schedule(eval_m2l_pw_dft_prep_3d_lir, target="c")
    s_m2e = Schedule(eval_m2l_pw_m2e_3d_lir, target="c")
    s_e2el = Schedule(eval_m2l_pw_e2el_3d_lir, target="c")
    if openmp:
        s_m2m = s_m2m.parallelize_disjoint("pi").schedule_dynamic(
            "pi", policy="dynamic", chunk=4
        )
        s_l2l = s_l2l.parallelize_disjoint("ci").schedule_dynamic(
            "ci", policy="dynamic", chunk=4
        )
        s_m2e = s_m2e.parallelize_disjoint("b")
        s_e2el = s_e2el.parallelize_disjoint("t").schedule_dynamic(
            "t", policy="dynamic", chunk=4
        )
    return {
        "eval_m2m_low_3d_lir": s_m2m,
        "eval_l2l_low_3d_lir": s_l2l,
        "eval_m2l_pw_dft_prep_3d_lir": s_dft,
        "eval_m2l_pw_m2e_3d_lir": s_m2e,
        "eval_m2l_pw_e2el_3d_lir": s_e2el,
    }
