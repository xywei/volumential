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
    """Compute overflow-free radial factor ``c_{n,k}(s_j; gamma)``."""
    p, g2, n_lam = int(order), float(kappa_b) ** 2, int(s_nodes.size)
    k_tan = np.sqrt(np.maximum(s_nodes * s_nodes - g2, 0.0))
    c_tbl = np.zeros((p + 1, p + 1, n_lam), dtype=np.float64)
    for k in range(p + 1):
        p1 = np.power(k_tan, k)
        c_tbl[k, k] = p1 / math.sqrt(float(math.factorial(2 * k)))
        if k + 1 <= p:
            p2, p1 = p1, s_nodes * p1
            c_tbl[k + 1, k] = p1 / math.sqrt(float(math.factorial(2 * k + 1)))
            for n in range(k + 2, p + 1):
                c2 = float(n + k - 1) * g2 / float((2 * n - 1) * (2 * n - 3))
                p_cur = (s_nodes * p1 - c2 * p2) / float(n - k)
                c_tbl[n, k] = p_cur * math.sqrt(
                    float(math.factorial(n - k)) / float(math.factorial(n + k))
                )
                p2, p1 = p1, p_cur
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
    rad_even_val: np.ndarray
    rad_even_col: np.ndarray
    rad_odd_val: np.ndarray
    rad_odd_col: np.ndarray
    ch_re_idx: np.ndarray
    ch_im_idx: np.ndarray
    az_m2e_re_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    ch_is_imag: np.ndarray
    az_e2l_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    rad_e2l_val: np.ndarray
    sh_to_ch: np.ndarray
    sh_z_par: np.ndarray


def build_m2e_e2l_operators(
    order: int, rule: ExpM2LQuadratureRule
) -> M2EE2LOperators:
    """Build factored radial and azimuthal M2E and E2L operator tables."""
    p = int(order)
    n_sh, n_ch, n_lam = (p + 1) ** 2, 2 * p + 1, rule.n_lam
    c_tbl = _scaled_hyperbolic_pnm_table(p, rule.s_nodes, rule.kappa_b)

    k_e, k_o = (p // 2) + 1, max(1, (p + 1) // 2)
    rad_ev, rad_ec = np.zeros((n_ch, n_lam, k_e)), np.zeros((n_ch, k_e), np.int32)
    rad_ov, rad_oc = np.zeros((n_ch, n_lam, k_o)), np.zeros((n_ch, k_o), np.int32)
    rad_e2l = np.zeros((n_sh, n_lam))
    sh_to_ch, sh_z_par = np.zeros(n_sh, np.int32), np.zeros(n_sh)

    raw = [((c + 1) // 2, c > 0 and (c & 1) == 0) for c in range(n_ch)]
    re_sp = [sp for sp in raw if (sp[0] & 1) == 0]
    n_re, ch_specs = len(re_sp), [*re_sp, *(sp for sp in raw if (sp[0] & 1) == 1)]

    for ch, (k, is_sin) in enumerate(ch_specs):
        pref = (1.0 if k == 0 else math.sqrt(2.0)) * (
            -1.0 if (((k + 1) // 2) & 1) else 1.0
        )
        ie = io = 0
        for n in range(k, p + 1):
            sh = n * n if k == 0 else n * n + 2 * k - (0 if is_sin else 1)
            val = pref * c_tbl[n, k]
            if ((n - k) & 1) == 0:
                rad_ev[ch, :, ie], rad_ec[ch, ie] = val, sh
                ie += 1
            else:
                rad_ov[ch, :, io], rad_oc[ch, io] = val, sh
                io += 1
            rad_e2l[sh] = (-1.0 if (n & 1) else 1.0) * val
            sh_to_ch[sh], sh_z_par[sh] = ch, -1.0 if ((n - k) & 1) else 1.0

    ch_is_imag = np.zeros(n_ch, dtype=np.int32)
    ch_is_imag[n_re:] = 1
    sgn = np.where(ch_is_imag != 0, -1.0, 1.0)
    az_re, az_im, az_e2l = [], [], []
    for ax in range(3):
        a, wm = rule.alpha_by_axis[ax], rule.weight_mode_by_axis[ax]
        trig = np.column_stack([
            np.sin(k * a) if is_sin else np.cos(k * a) for k, is_sin in ch_specs
        ])
        az_re.append(np.ascontiguousarray(trig[:, :n_re], np.float64))
        az_im.append(np.ascontiguousarray(trig[:, n_re:], np.float64))
        az_e2l.append(np.ascontiguousarray((wm[:, None] * sgn[None, :]) * trig))

    return M2EE2LOperators(
        p, n_sh, n_ch, n_lam, k_e, k_o, np.ascontiguousarray(rad_ev),
        np.ascontiguousarray(rad_ec), np.ascontiguousarray(rad_ov),
        np.ascontiguousarray(rad_oc), np.arange(0, n_re, dtype=np.int32),
        np.arange(n_re, n_ch, dtype=np.int32), (az_re[0], az_re[1], az_re[2]),
        (az_im[0], az_im[1], az_im[2]), ch_is_imag,
        (az_e2l[0], az_e2l[1], az_e2l[2]), np.ascontiguousarray(rad_e2l),
        sh_to_ch, sh_z_par,
    )
