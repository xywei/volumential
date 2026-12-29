# SPDX-License-Identifier: MIT
"""Real multipole-to-exponential (M2E) and exponential-to-local (E2L) tables."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from volumential.fmm.exp_m2l.quadrature import ExpM2LQuadratureRule


def _scaled_hyperbolic_pnm_table(
    order: int, s_nodes: np.ndarray, kappa_b: float
) -> np.ndarray:
    """Compute overflow-free radial factor ``c_{n,k}(s_j; gamma)`` of shape ``(p+1,
    p+1, n_lam)``.

    Evaluates
    :math:`c_{n,k}(s_j; \\gamma) = \\sqrt{\\frac{(n-k)!}{(n+k)!}} \\tilde{P}_n^k(s_j,
    \\gamma)`
    where :math:`\\tilde{P}_n^k(s, \\gamma) = \\frac{\\gamma^n}{(2n-1)!!}
    P_n^k(s/\\gamma)`
    reduces smoothly to :math:`\\frac{s^n}{\\sqrt{(n-k)!(n+k)!}}` at :math:`\\gamma =
    0`.
    """
    p = int(order)
    gamma = float(kappa_b)
    n_lam = int(s_nodes.size)
    k_tan = np.sqrt(np.maximum(s_nodes * s_nodes - gamma * gamma, 0.0))
    c_tbl = np.zeros((p + 1, p + 1, n_lam), dtype=np.float64)

    for k in range(p + 1):
        # Compute tilde_P_n^k via stable 3-term recurrence
        p_prev2 = np.zeros(n_lam, dtype=np.float64)
        p_prev1 = np.power(k_tan, k)
        # Normalize by sqrt((n-k)! / (n+k)!)
        norm_kk = 1.0 / math.sqrt(float(math.factorial(2 * k)))
        c_tbl[k, k, :] = norm_kk * p_prev1
        if k + 1 <= p:
            p_cur = s_nodes * p_prev1
            norm_kp1 = 1.0 / math.sqrt(float(math.factorial(2 * k + 1)))
            c_tbl[k + 1, k, :] = norm_kp1 * p_cur
            p_prev2, p_prev1 = p_prev1, p_cur
            for n in range(k + 2, p + 1):
                c2 = (
                    float(n + k - 1)
                    * (gamma * gamma)
                    / float((2 * n - 1) * (2 * n - 3))
                )
                p_cur = (s_nodes * p_prev1 - c2 * p_prev2) / float(n - k)
                norm_nk = math.sqrt(
                    float(math.factorial(n - k)) / float(math.factorial(n + k))
                )
                c_tbl[n, k, :] = norm_nk * p_cur
                p_prev2, p_prev1 = p_prev1, p_cur
    return c_tbl


@dataclass(frozen=True)
class M2EE2LOperators:
    """Precomputed factored radial and azimuthal M2E / E2L operator tables."""

    order: int
    n_sh: int
    n_ch: int
    n_lam: int
    k_rad_even: int
    k_rad_odd: int
    # M2E radial tables: (n_ch, n_lam, k_rad) & column indices (n_ch, k_rad)
    rad_even_val: np.ndarray
    rad_even_col: np.ndarray
    rad_odd_val: np.ndarray
    rad_odd_col: np.ndarray
    # M2E azimuthal tables per axis pair (z, y, x)
    ch_re_idx: np.ndarray
    ch_im_idx: np.ndarray
    az_m2e_re_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    # E2L azimuthal tables per axis pair (z, y, x): (n_exp, n_ch) + ch_is_imag
    ch_is_imag: np.ndarray
    az_e2l_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    # E2L radial tables: (n_sh, n_lam), sh_to_ch (n_sh,), sh_z_par (n_sh,)
    rad_e2l_val: np.ndarray
    sh_to_ch: np.ndarray
    sh_z_par: np.ndarray


def build_m2e_e2l_operators(
    order: int, rule: ExpM2LQuadratureRule
) -> M2EE2LOperators:
    """Build factored radial and azimuthal M2E and E2L operator tables."""
    p = int(order)
    n_sh = (p + 1) ** 2
    n_ch = 2 * p + 1
    n_lam = rule.n_lam
    c_tbl = _scaled_hyperbolic_pnm_table(p, rule.s_nodes, rule.kappa_b)

    k_rad_even = (p // 2) + 1
    k_rad_odd = max(1, (p + 1) // 2)
    rad_even_val = np.zeros((n_ch, n_lam, k_rad_even), dtype=np.float64)
    rad_even_col = np.zeros((n_ch, k_rad_even), dtype=np.int32)
    rad_odd_val = np.zeros((n_ch, n_lam, k_rad_odd), dtype=np.float64)
    rad_odd_col = np.zeros((n_ch, k_rad_odd), dtype=np.int32)

    rad_e2l_val = np.zeros((n_sh, n_lam), dtype=np.float64)
    sh_to_ch = np.zeros(n_sh, dtype=np.int32)
    sh_z_par = np.zeros(n_sh, dtype=np.float64)

    # Block-order azimuthal channels: all even-k (real) channels first,
    # all odd-k (imag) channels second for branch-coherent SIMD/warp execution.
    ch_specs: list[tuple[int, bool]] = []
    for ch_raw in range(n_ch):
        k = (ch_raw + 1) // 2
        is_sin = (ch_raw > 0) and ((ch_raw & 1) == 0)
        if (k & 1) == 0:
            ch_specs.append((k, is_sin))
    n_ch_re = len(ch_specs)
    for ch_raw in range(n_ch):
        k = (ch_raw + 1) // 2
        is_sin = (ch_raw > 0) and ((ch_raw & 1) == 0)
        if (k & 1) == 1:
            ch_specs.append((k, is_sin))

    for ch, (k, is_sin) in enumerate(ch_specs):
        # (-i)^k:
        # k even -> real sign (-1)^(k//2)
        # k odd  -> imag coefficient -(-1)^((k-1)//2) (so W_im adds directly)
        phase_sgn = (
            (-1.0 if ((k // 2) & 1) else 1.0)
            if (k & 1) == 0
            else (1.0 if (((k - 1) // 2) & 1) else -1.0)
        )
        sqrt2 = 1.0 if k == 0 else math.sqrt(2.0)
        pref = sqrt2 * phase_sgn

        ie = 0
        io = 0
        for n in range(k, p + 1):
            sh_idx = (
                n * n if k == 0 else (n * n + 2 * k if is_sin else n * n + 2 * k - 1)
            )
            val_vec = pref * c_tbl[n, k, :]
            if ((n - k) & 1) == 0:
                rad_even_val[ch, :, ie] = val_vec
                rad_even_col[ch, ie] = sh_idx
                ie += 1
            else:
                rad_odd_val[ch, :, io] = val_vec
                rad_odd_col[ch, io] = sh_idx
                io += 1

            # E2L: target factor has (-1)^n * M2E(lambda, alpha), and Re((i*b)*V) =
            # -b*Im(V)
            # The minus sign for odd k is folded into az_e2l; rad_e2l folds (-1)^n *
            # pref.
            neg_n = -1.0 if (n & 1) else 1.0
            rad_e2l_val[sh_idx, :] = neg_n * val_vec
            sh_to_ch[sh_idx] = ch
            sh_z_par[sh_idx] = -1.0 if ((n - k) & 1) else 1.0

    ch_re_idx = np.arange(0, n_ch_re, dtype=np.int32)
    ch_im_idx = np.arange(n_ch_re, n_ch, dtype=np.int32)
    ch_is_imag = np.zeros(n_ch, dtype=np.int32)
    ch_is_imag[n_ch_re:] = 1

    az_m2e_re: list[np.ndarray] = []
    az_m2e_im: list[np.ndarray] = []
    az_e2l: list[np.ndarray] = []
    for ax in range(3):
        alphas = rule.alpha_by_axis[ax]
        wm = rule.weight_mode_by_axis[ax]
        n_exp = int(alphas.size)

        a_re = np.empty((n_exp, n_ch_re), dtype=np.float64)
        for idx_e in range(n_ch_re):
            k, is_sin = ch_specs[idx_e]
            a_re[:, idx_e] = np.sin(k * alphas) if is_sin else np.cos(k * alphas)

        a_im = np.empty((n_exp, n_ch - n_ch_re), dtype=np.float64)
        for idx_o in range(n_ch - n_ch_re):
            k, is_sin = ch_specs[n_ch_re + idx_o]
            a_im[:, idx_o] = np.sin(k * alphas) if is_sin else np.cos(k * alphas)

        a_adj = np.empty((n_exp, n_ch), dtype=np.float64)
        for ch, (k, is_sin) in enumerate(ch_specs):
            trig = np.sin(k * alphas) if is_sin else np.cos(k * alphas)
            # Re((a + i*b) * (V_re + i*V_im)) = a*V_re - b*V_im
            sgn = -1.0 if (k & 1) else 1.0
            a_adj[:, ch] = (sgn * wm) * trig

        az_m2e_re.append(np.ascontiguousarray(a_re))
        az_m2e_im.append(np.ascontiguousarray(a_im))
        az_e2l.append(np.ascontiguousarray(a_adj))

    return M2EE2LOperators(
        order=p,
        n_sh=n_sh,
        n_ch=n_ch,
        n_lam=n_lam,
        k_rad_even=k_rad_even,
        k_rad_odd=k_rad_odd,
        rad_even_val=np.ascontiguousarray(rad_even_val),
        rad_even_col=np.ascontiguousarray(rad_even_col),
        rad_odd_val=np.ascontiguousarray(rad_odd_val),
        rad_odd_col=np.ascontiguousarray(rad_odd_col),
        ch_re_idx=ch_re_idx,
        ch_im_idx=ch_im_idx,
        az_m2e_re_by_axis=(az_m2e_re[0], az_m2e_re[1], az_m2e_re[2]),
        az_m2e_im_by_axis=(az_m2e_im[0], az_m2e_im[1], az_m2e_im[2]),
        ch_is_imag=ch_is_imag,
        az_e2l_by_axis=(az_e2l[0], az_e2l[1], az_e2l[2]),
        rad_e2l_val=np.ascontiguousarray(rad_e2l_val),
        sh_to_ch=sh_to_ch,
        sh_z_par=sh_z_par,
    )
