# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Pack/unpack & single-cone far-field kernels for batched ``TaylorM2L``."""

from __future__ import annotations

from loopty import Arr, DType, Fin, Ragged, Real, dims, kernel, let, scratch


(
    _nb_pts, _nb_boxes, _nb_d0, _nb_d1, _nb_src, _nb_tgt, _nb_out, _nb_q,
    _nb_modes, _nb_lam, _nb_m, _nb_m_ev, _nb_m_od, _nb_ch_p, _nb_ch_ev,
    _nb_ch_od, _nb_rad, _nb_exp, _nb_rank, _nb_cases, _nb_in, _nb_out_d,
    _nb_par, _nb_oct, _nb_pairs, _nb_rhs,
) = dims(
    "nb_pts nb_boxes nb_d0 nb_d1 nb_src nb_tgt nb_out nb_q nb_modes nb_lam "
    "nb_m nb_m_ev nb_m_od nb_ch_p nb_ch_ev nb_ch_od nb_rad nb_exp nb_rank "
    "nb_cases nb_in nb_out_d nb_par nb_oct nb_pairs nb_rhs"
)
_bpairs, _bring_modes, _bprow = (
    Ragged("bpairs"), Ragged("bring_modes"), Ragged("bprow")
)
_T_val_b = DType("T_val_b", default=Real, kind="floating")
_T_mat_b = DType("T_mat_b", default=Real, kind="floating")
_T_out_b = DType("T_out_b", default=Real, kind="floating")
_M2L_BOX_CHUNK = 256


@kernel
def taylor_batch_transpose_cpu_kernel(
    src: Arr[Fin[_nb_d0], Fin[_nb_d1], _T_val_b],
    dst: Arr[Fin[_nb_d1], Fin[_nb_d0], _T_out_b],
):
    """Parallel OpenMP 2D transpose (pack ``(K, N)->(N, K)`` or unpack)."""
    for i in dst.dom:
        for j in dst.dom[i]:
            dst[i, j] = src[j, i]


@kernel
def taylor_batch_pack_leading_perm_cpu_kernel(
    src_k_n: Arr[Fin[_nb_rhs], Fin[_nb_pts], _T_val_b],
    perm: Arr[Fin[_nb_pts], Fin[_nb_pts]],
    dst_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_out_b],
):
    """Fused OpenMP transpose + reorder ``(K, n_pts) -> (n_pts, K)``."""
    for i in dst_n_k.dom:
        pi = perm[i]
        for k in dst_n_k.dom[i]:
            dst_n_k[i, k] = src_k_n[k, pi]


@kernel
def taylor_batch_pack_trailing_perm_cpu_kernel(
    src_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    perm: Arr[Fin[_nb_pts], Fin[_nb_pts]],
    dst_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_out_b],
):
    """Parallel OpenMP reorder ``src[perm[i], k] -> dst[i, k]``."""
    for i in dst_n_k.dom:
        pi = perm[i]
        for k in dst_n_k.dom[i]:
            dst_n_k[i, k] = src_n_k[pi, k]


@kernel
def taylor_batch_unpack_leading_perm_cpu_kernel(
    src_n_k: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    perm: Arr[Fin[_nb_pts], Fin[_nb_pts]],
    dst_k_n: Arr[Fin[_nb_rhs], Fin[_nb_pts], _T_out_b],
):
    """Fused OpenMP reorder + transpose ``(n_pts, K) -> (K, n_pts)``."""
    for i in perm.dom:
        pi = perm[i]
        for k in dst_k_n.dom:
            dst_k_n[k, i] = src_n_k[pi, k]


@kernel
def taylor_batch_gather_to_k_major_cpu_kernel(
    src_weights: Arr[Fin[_nb_pts], Fin[_nb_rhs], _T_val_b],
    box_gidx: Arr[Fin[_nb_boxes], Fin[_nb_q], Fin[_nb_pts]],
    f_k_act: Arr[Fin[_nb_rhs], Fin[_nb_boxes], Fin[_nb_q], _T_out_b],
):
    """Gather ``(n_pts, K)`` directly into ``(K, n_boxes, n_q)`` in parallel."""
    for b in box_gidx.dom:
        for k in f_k_act.dom:
            for q in box_gidx.dom[b]:
                f_k_act[k, b, q] = src_weights[box_gidx[b, q], k]


@kernel
def taylor_batch_extract_modes_to_k_minor_cpu_kernel(
    cheb_k: Arr[Fin[_nb_rhs], Fin[_nb_boxes], Fin[_nb_q], _T_val_b],
    mode_flat_idx: Arr[Fin[_nb_modes], Fin[_nb_q]],
    src_raw: Arr[Fin[_nb_boxes], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b],
):
    """Extract Chebyshev modes from ``(K, n_b, n_q)`` to ``(n_b, n_m, K)``."""
    for b in src_raw.dom:
        for m in mode_flat_idx.dom:
            mi = mode_flat_idx[m]
            for k in src_raw.dom[b, m]:
                src_raw[b, m, k] = cheb_k[k, b, mi]


@kernel
def taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel(
    cheb_k: Arr[Fin[_nb_rhs], Fin[_nb_boxes], Fin[_nb_q], _T_val_b],
    mode_flat_idx: Arr[Fin[_nb_modes], Fin[_nb_q]],
    box_scale: Arr[Fin[_nb_boxes], _T_mat_b],
    src_raw: Arr[Fin[_nb_boxes], Fin[_nb_modes], Fin[_nb_rhs], _T_out_b],
):
    """Extract and box-scale Chebyshev modes to ``(n_b, n_m, K)``."""
    for b in src_raw.dom:
        sc = let(box_scale[b])
        for m in mode_flat_idx.dom:
            mi = mode_flat_idx[m]
            for k in src_raw.dom[b, m]:
                src_raw[b, m, k] = sc * cheb_k[k, b, mi]


@kernel
def _taylor_t2e_radial_cone_single(
    f_buf: Arr[Fin[_nb_boxes], Fin[2], Fin[_nb_rad], Fin[_nb_ch_p], _T_val_b],
    lam2: Arr[Fin[_nb_lam], _T_mat_b],
    t2e_lm: Arr[Fin[_nb_lam], Fin[_nb_ch_p], _T_mat_b],
    t2e_lm_srho: Arr[Fin[_nb_lam], Fin[_nb_ch_p], _T_mat_b],
    odd_sgn: _T_mat_b,
    c_out: Arr[Fin[_nb_boxes], Fin[_nb_lam], Fin[_nb_ch_p], _T_out_b],
):
    """Single-RHS single-cone Horner radial T2E lifted via ``Schedule.batch``."""
    for b in c_out.dom:
        for j in c_out.dom[b]:
            l2 = let(lam2[j])
            for c in c_out.dom[b, j]:
                lm_v = let(t2e_lm[j, c])
                lms_v = let(odd_sgn * t2e_lm_srho[j, c])
                acc = scratch(Fin[1], dtype=_T_out_b)
                acc[0] = 0.0
                for r in f_buf.dom[b, 0]:
                    acc[0] = acc[0] * l2 + (
                        lm_v * f_buf[b, 0, r, c] + lms_v * f_buf[b, 1, r, c]
                    )
                c_out[b, j, c] = acc[0]


@kernel
def _taylor_t2e_azimuthal_single(
    c_flat: Arr[Fin[_nb_boxes], Fin[_nb_lam], Fin[_nb_ch_p], _T_val_b],
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Fin[_nb_exp]],
    even_ch_idx: Arr[Fin[_nb_ch_ev], Fin[_nb_ch_p]],
    odd_ch_idx: Arr[Fin[_nb_ch_od], Fin[_nb_ch_p]],
    az_ev_t: Arr[Fin[_nb_exp], Fin[_nb_ch_ev], _T_mat_b],
    az_od_t: Arr[Fin[_nb_exp], Fin[_nb_ch_od], _T_mat_b],
    w_re: Arr[Fin[_nb_boxes], Fin[_nb_exp], _T_out_b],
    w_im: Arr[Fin[_nb_boxes], Fin[_nb_exp], _T_out_b],
):
    """Single-RHS parity-packed azimuthal T2E lifted via ``Schedule.batch``."""
    for b in w_re.dom:
        for j in ring_mode_idx.dom:
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                ar = scratch(Fin[1], dtype=_T_out_b)
                ai = scratch(Fin[1], dtype=_T_out_b)
                ar[0] = 0.0
                ai[0] = 0.0
                for ce in even_ch_idx.dom:
                    ar[0] += let(az_ev_t[mu, ce]) * c_flat[b, j, even_ch_idx[ce]]
                for co in odd_ch_idx.dom:
                    ai[0] += let(az_od_t[mu, co]) * c_flat[b, j, odd_ch_idx[co]]
                w_re[b, mu] = ar[0]
                w_im[b, mu] = ai[0]


@kernel
def _taylor_e2t_azimuthal_single(
    v_re: Arr[Fin[_nb_boxes], Fin[_nb_exp], _T_val_b],
    v_im: Arr[Fin[_nb_boxes], Fin[_nb_exp], _T_val_b],
    ring_mode_idx: Arr[Fin[_nb_lam], _bring_modes, Fin[_nb_exp]],
    even_m_idx: Arr[Fin[_nb_m_ev], Fin[_nb_m]],
    odd_m_idx: Arr[Fin[_nb_m_od], Fin[_nb_m]],
    az_c_ev_t: Arr[Fin[_nb_exp], Fin[_nb_m_ev], _T_mat_b],
    az_s_ev_t: Arr[Fin[_nb_exp], Fin[_nb_m_ev], _T_mat_b],
    az_c_od_t: Arr[Fin[_nb_exp], Fin[_nb_m_od], _T_mat_b],
    az_s_od_t: Arr[Fin[_nb_exp], Fin[_nb_m_od], _T_mat_b],
    d_out: Arr[Fin[_nb_boxes], Fin[2], Fin[_nb_lam], Fin[_nb_m], _T_out_b],
):
    """Single-RHS parity-packed adjoint E2T lifted via ``Schedule.batch``."""
    for b in d_out.dom:
        for j in ring_mode_idx.dom:
            dc_ev = scratch(Fin[_nb_m_ev], dtype=_T_out_b)
            ds_ev = scratch(Fin[_nb_m_ev], dtype=_T_out_b)
            dc_od = scratch(Fin[_nb_m_od], dtype=_T_out_b)
            ds_od = scratch(Fin[_nb_m_od], dtype=_T_out_b)
            for me0 in even_m_idx.dom:
                dc_ev[me0] = 0.0
                ds_ev[me0] = 0.0
            for mo0 in odd_m_idx.dom:
                dc_od[mo0] = 0.0
                ds_od[mo0] = 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                for me in even_m_idx.dom:
                    vr = v_re[b, mu]
                    dc_ev[me] += let(az_c_ev_t[mu, me]) * vr
                    ds_ev[me] += let(az_s_ev_t[mu, me]) * vr
                for mo in odd_m_idx.dom:
                    vi = v_im[b, mu]
                    dc_od[mo] += let(az_c_od_t[mu, mo]) * vi
                    ds_od[mo] += let(az_s_od_t[mu, mo]) * vi
            for me1 in even_m_idx.dom:
                m_e = even_m_idx[me1]
                d_out[b, 0, j, m_e] = dc_ev[me1]
                d_out[b, 1, j, m_e] = ds_ev[me1]
            for mo1 in odd_m_idx.dom:
                m_o = odd_m_idx[mo1]
                d_out[b, 0, j, m_o] = dc_od[mo1]
                d_out[b, 1, j, m_o] = ds_od[mo1]


@kernel
def _taylor_e2t_radial_cone_single(
    d_cone: Arr[Fin[_nb_boxes], Fin[2], Fin[_nb_lam], Fin[_nb_m], _T_val_b],
    e2t_w0: Arr[Fin[_nb_rad], Fin[_nb_lam], Fin[_nb_m], _T_mat_b],
    e2t_w1: Arr[Fin[_nb_rad], Fin[_nb_lam], Fin[_nb_m], _T_mat_b],
    w1_sgn: _T_mat_b,
    f_loc: Arr[Fin[_nb_boxes], Fin[2], Fin[_nb_rad], Fin[2], Fin[_nb_m], _T_out_b],
):
    """Single-RHS single-cone radial E2T lifted via ``Schedule.batch``."""
    for b in f_loc.dom:
        for r in e2t_w0.dom:
            for mi in f_loc.dom[b, 0, r, 0]:
                a00 = scratch(Fin[1], dtype=_T_out_b)
                a10 = scratch(Fin[1], dtype=_T_out_b)
                a01 = scratch(Fin[1], dtype=_T_out_b)
                a11 = scratch(Fin[1], dtype=_T_out_b)
                a00[0] = 0.0
                a10[0] = 0.0
                a01[0] = 0.0
                a11[0] = 0.0
                for j in e2t_w0.dom[r]:
                    w0 = let(e2t_w0[r, j, mi])
                    w1 = let(w1_sgn * e2t_w1[r, j, mi])
                    dc, ds = d_cone[b, 0, j, mi], d_cone[b, 1, j, mi]
                    a00[0] += w0 * dc
                    a10[0] += w1 * dc
                    a01[0] += w0 * ds
                    a11[0] += w1 * ds
                f_loc[b, 0, r, 0, mi] = a00[0]
                f_loc[b, 1, r, 0, mi] = a10[0]
                f_loc[b, 0, r, 1, mi] = a01[0]
                f_loc[b, 1, r, 1, mi] = a11[0]
