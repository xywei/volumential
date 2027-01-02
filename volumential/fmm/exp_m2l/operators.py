# SPDX-License-Identifier: MIT
"""Real multipole-to-exponential (M2E) and exponential-to-local (E2L) tables."""

from __future__ import annotations

import math
from dataclasses import make_dataclass

import numpy as np

from volumential.fmm.exp_m2l.quadrature import ExpM2LQuadratureRule


_OP_FIELDS = [
    *((n, int) for n in (
        "order", "n_sh", "n_ch", "n_lam", "k_rad_even", "k_rad_odd"
    )),
    *((n, np.ndarray) for n in (
        "rad_even_val", "rad_even_col", "rad_odd_val", "rad_odd_col",
        "ch_re_idx", "ch_im_idx",
    )),
    ("az_m2e_re_by_axis", tuple[np.ndarray, np.ndarray, np.ndarray]),
    ("az_m2e_im_by_axis", tuple[np.ndarray, np.ndarray, np.ndarray]),
    ("ch_is_imag", np.ndarray),
    ("az_e2l_by_axis", tuple[np.ndarray, np.ndarray, np.ndarray]),
    *((n, np.ndarray) for n in ("rad_e2l_val", "sh_to_ch", "sh_z_par")),
]
_M2EBase = make_dataclass("_M2EBase", _OP_FIELDS, frozen=True)


class M2EE2LOperators(_M2EBase):
    """Precomputed factored radial and azimuthal M2E / E2L operator tables."""


def _scaled_hyperbolic_pnm_table(
    order: int, s_nodes: np.ndarray, kappa_b: float
) -> np.ndarray:
    p, g2, n_lam = int(order), float(kappa_b) ** 2, int(s_nodes.size)
    kt = np.sqrt(np.maximum(s_nodes * s_nodes - g2, 0.0))
    tbl = np.zeros((p + 1, p + 1, n_lam), np.float64)
    for k in range(p + 1):
        p1 = np.power(kt, k)
        tbl[k, k] = p1 / math.sqrt(float(math.factorial(2 * k)))
        if k + 1 <= p:
            p2, p1 = p1, s_nodes * p1
            tbl[k + 1, k] = p1 / math.sqrt(float(math.factorial(2 * k + 1)))
            for n in range(k + 2, p + 1):
                c2 = float(n + k - 1) * g2 / float((2 * n - 1) * (2 * n - 3))
                cur = (s_nodes * p1 - c2 * p2) / float(n - k)
                tbl[n, k] = cur * math.sqrt(
                    float(math.factorial(n - k)) / float(math.factorial(n + k))
                )
                p2, p1 = p1, cur
    return tbl


def build_m2e_e2l_operators(
    order: int, rule: ExpM2LQuadratureRule
) -> M2EE2LOperators:
    """Build factored radial and azimuthal M2E and E2L operator tables."""
    p = int(order)
    n_sh, n_ch, n_lam = (p + 1) ** 2, 2 * p + 1, rule.n_lam
    tbl = _scaled_hyperbolic_pnm_table(p, rule.s_nodes, rule.kappa_b)
    ke, ko = (p // 2) + 1, max(1, (p + 1) // 2)
    rev, rec = np.zeros((n_ch, n_lam, ke)), np.zeros((n_ch, ke), np.int32)
    rov, roc = np.zeros((n_ch, n_lam, ko)), np.zeros((n_ch, ko), np.int32)
    re2l, s2c, szp = (
        np.zeros((n_sh, n_lam)), np.zeros(n_sh, np.int32), np.zeros(n_sh)
    )
    raw = [((c + 1) // 2, c > 0 and (c & 1) == 0) for c in range(n_ch)]
    re_sp = [sp for sp in raw if (sp[0] & 1) == 0]
    n_re, specs = len(re_sp), [*re_sp, *(sp for sp in raw if (sp[0] & 1) == 1)]
    for ch, (k, is_sin) in enumerate(specs):
        pf = (1.0 if k == 0 else math.sqrt(2.0)) * (
            -1.0 if (((k + 1) // 2) & 1) else 1.0
        )
        ie = io = 0
        for n in range(k, p + 1):
            sh = n * n if k == 0 else n * n + 2 * k - (0 if is_sin else 1)
            val = pf * tbl[n, k]
            if ((n - k) & 1) == 0:
                rev[ch, :, ie], rec[ch, ie], ie = val, sh, ie + 1
            else:
                rov[ch, :, io], roc[ch, io], io = val, sh, io + 1
            re2l[sh] = (-1.0 if (n & 1) else 1.0) * val
            s2c[sh], szp[sh] = ch, -1.0 if ((n - k) & 1) else 1.0
    ci = np.zeros(n_ch, np.int32)
    ci[n_re:] = 1
    sgn = np.where(ci != 0, -1.0, 1.0)[None]
    az_r, az_i, az_e = [], [], []
    for ax in range(3):
        a, wm = rule.alpha_by_axis[ax], rule.weight_mode_by_axis[ax]
        tr = np.column_stack([
            np.sin(k * a) if is_sin else np.cos(k * a) for k, is_sin in specs
        ])
        az_r.append(np.ascontiguousarray(tr[:, :n_re], np.float64))
        az_i.append(np.ascontiguousarray(tr[:, n_re:], np.float64))
        az_e.append(np.ascontiguousarray((wm[:, None] * sgn) * tr))
    return M2EE2LOperators(
        p, n_sh, n_ch, n_lam, ke, ko, np.ascontiguousarray(rev),
        np.ascontiguousarray(rec), np.ascontiguousarray(rov),
        np.ascontiguousarray(roc), np.arange(0, n_re, dtype=np.int32),
        np.arange(n_re, n_ch, dtype=np.int32), tuple(az_r), tuple(az_i), ci,
        tuple(az_e), np.ascontiguousarray(re2l), s2c, szp,
    )
