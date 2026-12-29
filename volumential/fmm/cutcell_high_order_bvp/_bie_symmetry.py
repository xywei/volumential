# SPDX-License-Identifier: MIT
"""Symmetry block-diagonalization, LU residuals, and spectral tails for BIE."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.blas import get_blas_funcs


if TYPE_CHECKING:
    from collections.abc import Callable


def _lu_apply_residual(
    lu_piv: tuple[np.ndarray, np.ndarray],
    sol: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Compute ``(P L U) sol - rhs`` in place via BLAS ``trmv`` (zero copy)."""
    lu, piv = lu_piv
    if len(sol) == 0:
        return np.empty(0, dtype=lu.dtype)
    x_c = np.asarray(sol, dtype=lu.dtype)
    trmv = get_blas_funcs(("trmv",), dtype=lu.dtype)[0]
    y_u = trmv(lu, x_c, lower=0, trans=0, diag=0)
    z_lu = trmv(lu, y_u, lower=1, trans=0, diag=1)
    for idx_i in range(len(piv) - 1, -1, -1):
        p_i = int(piv[idx_i])
        if p_i != idx_i:
            z_lu[idx_i], z_lu[p_i] = z_lu[p_i], z_lu[idx_i]
    return z_lu - np.asarray(rhs, dtype=lu.dtype)


def _torus_spectral_tail_ratio(
    arr_2d: np.ndarray, *, frac: float = 0.04
) -> float:
    """Return physical-space max-norm ratio of high-frequency 2D Fourier tail."""
    n1, n2 = arr_2d.shape
    if n1 < 4 or n2 < 4:
        return 0.0
    denom = float(np.max(np.abs(arr_2d)))
    if denom <= 1e-30:
        return 0.0
    h_spec = np.fft.fft2(arr_2d)
    k1 = np.abs(np.fft.fftfreq(n1, d=1.0 / float(n1)))
    k2 = np.abs(np.fft.fftfreq(n2, d=1.0 / float(n2)))
    nyq1 = n1 // 2
    nyq2 = n2 // 2
    c1 = max(1, nyq1 - int(frac * nyq1))
    c2 = max(1, nyq2 - int(frac * nyq2))
    mask = (k1[:, None] >= c1) | (k2[None, :] >= c2)
    tail_phys = np.fft.ifft2(np.where(mask, h_spec, 0.0))
    return float(np.max(np.abs(tail_phys)) / denom)


def _estimate_toroidal_bie_peak_gb(
    n_phi: int,
    n_theta: int,
    n_sym: int,
    *,
    is_real_kern: bool,
    use_th_mirror: bool,
    use_phi_mirror: bool,
) -> float:
    """Estimate peak dense-operator memory in GB before allocation."""
    n_phi_u = n_phi // n_sym
    n_dof = n_phi * n_theta
    n_u = n_phi_u * n_theta
    n_k_modes = (n_sym // 2 + 1) if is_real_kern else n_sym
    n_phi_src = (n_phi // 2 + 1) if use_phi_mirror else n_phi_u
    n_th_src = (n_theta // 2 + 1) if use_th_mirror else n_theta
    item_bytes = 8 if is_real_kern else 16
    a_rel_bytes = n_phi_src * n_th_src * n_dof * item_bytes
    if use_phi_mirror:
        hp = n_phi // 2
        ht = n_theta // 2
        lu_bytes = (
            ((hp + 1) * (ht + 1)) ** 2
            + ((hp - 1) * (ht + 1)) ** 2
            + ((hp + 1) * (ht - 1)) ** 2
            + ((hp - 1) * (ht - 1)) ** 2
        ) * item_bytes
    else:
        lu_bytes = 0
        if use_th_mirror:
            ht = n_theta // 2
            blk_sq = (n_phi_u * (ht + 1)) ** 2 + (n_phi_u * (ht - 1)) ** 2
        else:
            blk_sq = n_u * n_u
        for ks_e in range(n_k_modes):
            m_real = is_real_kern and (
                ks_e == 0 or (n_sym % 2 == 0 and ks_e == n_sym // 2)
            )
            lu_bytes += blk_sq * (8 if m_real else 16)
    return float(a_rel_bytes + lu_bytes) / 1e9


def _build_toroidal_symmetry_solver(
    a_rel_4d: np.ndarray,
    n_phi: int,
    n_theta: int,
    n_sym: int,
    *,
    is_real_kern: bool,
    use_th_mirror: bool,
    use_phi_mirror: bool,
) -> Callable[[np.ndarray], tuple[np.ndarray, float]]:
    """Factor symmetry-reduced toroidal BIE blocks in place and return solver."""
    dtype = a_rel_4d.dtype
    n_dof = n_phi * n_theta
    n_phi_u = n_phi // n_sym
    n_u = n_phi_u * n_theta
    n_k_modes = (n_sym // 2 + 1) if is_real_kern else n_sym

    if use_phi_mirror:
        hp = n_phi // 2
        ht = n_theta // 2
        n_pe, n_po = hp + 1, hp - 1
        n_te, n_to = ht + 1, ht - 1
        mt_e = (
            np.arange(n_theta)[None, :] - np.arange(n_te)[:, None]
        ) % n_theta
        it_e_idx = np.arange(n_te)[:, None, None]
        pe_idx = np.arange(n_pe)[None, :, None]
        po_idx = np.arange(n_po)[None, :, None]
        m_ee = np.empty((n_pe, n_te, n_pe, n_te), dtype=dtype)
        m_eo = np.empty((n_pe, n_to, n_pe, n_to), dtype=dtype)
        m_oe = np.empty((n_po, n_te, n_po, n_te), dtype=dtype)
        m_oo = np.empty((n_po, n_to, n_po, n_to), dtype=dtype)
        for ip in range(n_pe):
            jp_shift = (np.arange(n_phi) - ip) % n_phi
            r_jp = a_rel_4d[ip][:, jp_shift, :]
            r_pe = np.empty((n_te, n_pe, n_theta), dtype=dtype)
            r_pe[:, 0, :] = r_jp[:, 0, :]
            r_pe[:, hp, :] = r_jp[:, hp, :]
            r_pe[:, 1:hp, :] = r_jp[:, 1:hp, :] + r_jp[:, n_phi - 1 : hp : -1, :]
            r_pe_t = r_pe[it_e_idx, pe_idx, mt_e[:, None, :]]
            m_ee[ip, :, :, 0] = r_pe_t[:, :, 0]
            m_ee[ip, :, :, ht] = r_pe_t[:, :, ht]
            m_ee[ip, :, :, 1:ht] = (
                r_pe_t[:, :, 1:ht] + r_pe_t[:, :, n_theta - 1 : ht : -1]
            )
            m_eo[ip] = (
                r_pe_t[1:ht, :, 1:ht] - r_pe_t[1:ht, :, n_theta - 1 : ht : -1]
            )
            if 1 <= ip < hp:
                r_po = r_jp[:, 1:hp, :] - r_jp[:, n_phi - 1 : hp : -1, :]
                r_po_t = r_po[it_e_idx, po_idx, mt_e[:, None, :]]
                m_oe[ip - 1, :, :, 0] = r_po_t[:, :, 0]
                m_oe[ip - 1, :, :, ht] = r_po_t[:, :, ht]
                m_oe[ip - 1, :, :, 1:ht] = (
                    r_po_t[:, :, 1:ht] + r_po_t[:, :, n_theta - 1 : ht : -1]
                )
                m_oo[ip - 1] = (
                    r_po_t[1:ht, :, 1:ht] - r_po_t[1:ht, :, n_theta - 1 : ht : -1]
                )
        lu_ee = lu_factor(
            m_ee.reshape(n_pe * n_te, n_pe * n_te), overwrite_a=True
        )
        lu_eo = lu_factor(
            m_eo.reshape(n_pe * n_to, n_pe * n_to), overwrite_a=True
        )
        lu_oe = lu_factor(
            m_oe.reshape(n_po * n_te, n_po * n_te), overwrite_a=True
        )
        lu_oo = lu_factor(
            m_oo.reshape(n_po * n_to, n_po * n_to), overwrite_a=True
        )
        del m_ee, m_eo, m_oe, m_oo

        def _solve_phi_mirror(g_vec: np.ndarray) -> tuple[np.ndarray, float]:
            g_2d = g_vec.reshape(n_phi, n_theta)
            g_pe = np.empty((n_pe, n_theta), dtype=dtype)
            g_pe[0] = g_2d[0]
            g_pe[hp] = g_2d[hp]
            g_pe[1:hp] = 0.5 * (g_2d[1:hp] + g_2d[n_phi - 1 : hp : -1])
            g_po = 0.5 * (g_2d[1:hp] - g_2d[n_phi - 1 : hp : -1])

            g_ee = np.empty((n_pe, n_te), dtype=dtype)
            g_ee[:, 0] = g_pe[:, 0]
            g_ee[:, ht] = g_pe[:, ht]
            g_ee[:, 1:ht] = 0.5 * (g_pe[:, 1:ht] + g_pe[:, n_theta - 1 : ht : -1])
            g_eo = 0.5 * (g_pe[:, 1:ht] - g_pe[:, n_theta - 1 : ht : -1])
            g_oe = np.empty((n_po, n_te), dtype=dtype)
            g_oe[:, 0] = g_po[:, 0]
            g_oe[:, ht] = g_po[:, ht]
            g_oe[:, 1:ht] = 0.5 * (g_po[:, 1:ht] + g_po[:, n_theta - 1 : ht : -1])
            g_oo = 0.5 * (g_po[:, 1:ht] - g_po[:, n_theta - 1 : ht : -1])

            s_ee = lu_solve(lu_ee, g_ee.ravel())
            s_eo = lu_solve(lu_eo, g_eo.ravel())
            s_oe = lu_solve(lu_oe, g_oe.ravel())
            s_oo = lu_solve(lu_oo, g_oo.ravel())
            res_max = max(
                float(np.max(np.abs(_lu_apply_residual(lu_ee, s_ee, g_ee.ravel())))),
                float(np.max(np.abs(_lu_apply_residual(lu_eo, s_eo, g_eo.ravel())))),
                float(np.max(np.abs(_lu_apply_residual(lu_oe, s_oe, g_oe.ravel())))),
                float(np.max(np.abs(_lu_apply_residual(lu_oo, s_oo, g_oo.ravel())))),
            )
            s_ee_2 = s_ee.reshape(n_pe, n_te)
            s_eo_2 = s_eo.reshape(n_pe, n_to)
            s_oe_2 = s_oe.reshape(n_po, n_te)
            s_oo_2 = s_oo.reshape(n_po, n_to)

            s_pe = np.empty((n_pe, n_theta), dtype=dtype)
            s_pe[:, 0] = s_ee_2[:, 0]
            s_pe[:, ht] = s_ee_2[:, ht]
            s_pe[:, 1:ht] = s_ee_2[:, 1:ht] + s_eo_2
            s_pe[:, n_theta - 1 : ht : -1] = s_ee_2[:, 1:ht] - s_eo_2

            s_po = np.empty((n_po, n_theta), dtype=dtype)
            s_po[:, 0] = s_oe_2[:, 0]
            s_po[:, ht] = s_oe_2[:, ht]
            s_po[:, 1:ht] = s_oe_2[:, 1:ht] + s_oo_2
            s_po[:, n_theta - 1 : ht : -1] = s_oe_2[:, 1:ht] - s_oo_2

            sig_2d = np.empty((n_phi, n_theta), dtype=dtype)
            sig_2d[0] = s_pe[0]
            sig_2d[hp] = s_pe[hp]
            sig_2d[1:hp] = s_pe[1:hp] + s_po
            sig_2d[n_phi - 1 : hp : -1] = s_pe[1:hp] - s_po
            denom_s = max(float(np.max(np.abs(g_vec))), 1e-30)
            return sig_2d.reshape(n_dof), float(res_max / denom_s)

        return _solve_phi_mirror

    def _mode_phase_params(
        ks: int,
    ) -> tuple[
        bool, type[np.float64] | type[np.complex128], np.ndarray, float | complex
    ]:
        m_real = is_real_kern and (
            ks == 0 or (n_sym % 2 == 0 and ks == n_sym // 2)
        )
        blk_dt: type[np.float64] | type[np.complex128] = (
            np.float64 if m_real else np.complex128
        )
        if ks == 0:
            return m_real, blk_dt, np.ones(n_sym, dtype=np.float64), 1.0
        if n_sym % 2 == 0 and ks == n_sym // 2:
            return (
                m_real,
                blk_dt,
                np.where(np.arange(n_sym) % 2 == 0, 1.0, -1.0),
                -1.0,
            )
        ang_k = 2.0 * math.pi * float(ks) / float(n_sym)
        return (
            m_real,
            blk_dt,
            np.exp(1j * ang_k * np.arange(n_sym)),
            complex(math.cos(ang_k), math.sin(ang_k)),
        )

    cu_vec = np.arange(n_phi_u)
    cu_idx = cu_vec[None, :, None]

    if use_th_mirror:
        ht = n_theta // 2
        n_te, n_to = ht + 1, ht - 1
        a_rel_5d = a_rel_4d.reshape(n_phi_u, n_te, n_sym, n_phi_u, n_theta)
        mt_e = (
            np.arange(n_theta)[None, :] - np.arange(n_te)[:, None]
        ) % n_theta
        it_e_idx = np.arange(n_te)[:, None, None]
        lu_even_list: list[tuple[np.ndarray, np.ndarray]] = []
        lu_odd_list: list[tuple[np.ndarray, np.ndarray]] = []
        mode_real_flags: list[bool] = []
        for ks in range(n_k_modes):
            m_real, blk_dt, phases_k, omega_k = _mode_phase_params(ks)
            mode_real_flags.append(m_real)
            m_ev = np.empty((n_phi_u, n_te, n_phi_u, n_te), dtype=blk_dt)
            m_od = np.empty((n_phi_u, n_to, n_phi_u, n_to), dtype=blk_dt)
            for ru in range(n_phi_u):
                c_ru = np.tensordot(a_rel_5d[ru], phases_k, axes=([1], [0]))
                du = (cu_vec - ru) % n_phi_u
                fac = np.where(cu_vec >= ru, 1.0, omega_k)
                r_cu = c_ru[:, du, :] * fac[None, :, None]
                r_jt = r_cu[it_e_idx, cu_idx, mt_e[:, None, :]]
                m_ev[ru, :, :, 0] = r_jt[:, :, 0]
                m_ev[ru, :, :, ht] = r_jt[:, :, ht]
                m_ev[ru, :, :, 1:ht] = (
                    r_jt[:, :, 1:ht] + r_jt[:, :, n_theta - 1 : ht : -1]
                )
                m_od[ru] = (
                    r_jt[1:ht, :, 1:ht] - r_jt[1:ht, :, n_theta - 1 : ht : -1]
                )
            lu_even_list.append(
                lu_factor(
                    m_ev.reshape(n_phi_u * n_te, n_phi_u * n_te),
                    overwrite_a=True,
                )
            )
            lu_odd_list.append(
                lu_factor(
                    m_od.reshape(n_phi_u * n_to, n_phi_u * n_to),
                    overwrite_a=True,
                )
            )
            del m_ev, m_od

        def _solve_th_mirror(g_vec: np.ndarray) -> tuple[np.ndarray, float]:
            g_3d = g_vec.reshape(n_sym, n_phi_u, n_theta)
            g_hat = (
                np.fft.rfft(g_3d, axis=0)
                if is_real_kern
                else np.fft.fft(g_3d, axis=0)
            )
            sig_hat_blk = np.empty_like(g_hat)
            res_max = 0.0
            for ks in range(n_k_modes):
                gk = np.real(g_hat[ks]) if mode_real_flags[ks] else g_hat[ks]
                g_ev = np.empty((n_phi_u, n_te), dtype=gk.dtype)
                g_ev[:, 0] = gk[:, 0]
                g_ev[:, ht] = gk[:, ht]
                g_ev[:, 1:ht] = 0.5 * (gk[:, 1:ht] + gk[:, n_theta - 1 : ht : -1])
                g_od = 0.5 * (gk[:, 1:ht] - gk[:, n_theta - 1 : ht : -1])
                s_ev = lu_solve(lu_even_list[ks], g_ev.ravel())
                s_od = lu_solve(lu_odd_list[ks], g_od.ravel())
                res_k = max(
                    float(
                        np.max(
                            np.abs(
                                _lu_apply_residual(
                                    lu_even_list[ks], s_ev, g_ev.ravel()
                                )
                            )
                        )
                    ),
                    float(
                        np.max(
                            np.abs(
                                _lu_apply_residual(
                                    lu_odd_list[ks], s_od, g_od.ravel()
                                )
                            )
                        )
                    ),
                )
                res_max = max(res_max, res_k / float(n_sym))
                s_ev_2 = s_ev.reshape(n_phi_u, n_te)
                s_od_2 = s_od.reshape(n_phi_u, n_to)
                sig_hat_blk[ks, :, 0] = s_ev_2[:, 0]
                sig_hat_blk[ks, :, ht] = s_ev_2[:, ht]
                sig_hat_blk[ks, :, 1:ht] = s_ev_2[:, 1:ht] + s_od_2
                sig_hat_blk[ks, :, n_theta - 1 : ht : -1] = (
                    s_ev_2[:, 1:ht] - s_od_2
                )
            sig_out = (
                np.fft.irfft(sig_hat_blk, n=n_sym, axis=0).reshape(n_dof)
                if is_real_kern
                else np.fft.ifft(sig_hat_blk, axis=0).reshape(n_dof)
            )
            denom_s = max(float(np.max(np.abs(g_vec))), 1e-30)
            return sig_out, float(res_max / denom_s)

        return _solve_th_mirror

    a_rel_5d = a_rel_4d.reshape(n_phi_u, n_theta, n_sym, n_phi_u, n_theta)
    src_mt = (
        np.arange(n_theta)[None, :] - np.arange(n_theta)[:, None]
    ) % n_theta
    it_idx = np.arange(n_theta)[:, None, None]
    lu_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    mode_real_flags_fb: list[bool] = []
    for ks in range(n_k_modes):
        m_real, blk_dt, phases_k, omega_k = _mode_phase_params(ks)
        mode_real_flags_fb.append(m_real)
        m_blk = np.empty((n_phi_u, n_theta, n_phi_u, n_theta), dtype=blk_dt)
        for ru in range(n_phi_u):
            c_ru = np.tensordot(a_rel_5d[ru], phases_k, axes=([1], [0]))
            du = (cu_vec - ru) % n_phi_u
            fac = np.where(cu_vec >= ru, 1.0, omega_k)
            r_cu = c_ru[:, du, :] * fac[None, :, None]
            m_blk[ru] = r_cu[it_idx, cu_idx, src_mt[:, None, :]]
        lu_blocks.append(lu_factor(m_blk.reshape(n_u, n_u), overwrite_a=True))
        del m_blk

    def _solve_general(g_vec: np.ndarray) -> tuple[np.ndarray, float]:
        g_2d = g_vec.reshape(n_sym, n_u)
        g_hat = (
            np.fft.rfft(g_2d, axis=0)
            if is_real_kern
            else np.fft.fft(g_2d, axis=0)
        )
        sig_hat_blk = np.empty_like(g_hat)
        res_max = 0.0
        for ks in range(n_k_modes):
            gk = np.real(g_hat[ks]) if mode_real_flags_fb[ks] else g_hat[ks]
            sol_k = lu_solve(lu_blocks[ks], gk)
            sig_hat_blk[ks] = sol_k
            res_k = float(
                np.max(np.abs(_lu_apply_residual(lu_blocks[ks], sol_k, gk)))
            )
            res_max = max(res_max, res_k / float(n_sym))
        sig_out = (
            np.fft.irfft(sig_hat_blk, n=n_sym, axis=0).reshape(n_dof)
            if is_real_kern
            else np.fft.ifft(sig_hat_blk, axis=0).reshape(n_dof)
        )
        denom_s = max(float(np.max(np.abs(g_vec))), 1e-30)
        return sig_out, float(res_max / denom_s)

    return _solve_general
