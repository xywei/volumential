# SPDX-License-Identifier: MIT
"""Shared constants, Loopty symbolic domains, and inline math helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import DType, Ragged, dims, let
from loopty.math import cast, exp, sinh, sqrt, where


#: Fixed SIMD tile width for adaptive List-1/3/4 tiled P2P kernels.
P2P_TILE_WIDTH: int = 16

#: Degree-10 Taylor coefficients for scaling-and-squaring ``exp(y)``
#: on ``|y| <= 0.125``.
_EXP_HORNER_C10: tuple[float, ...] = (
    1.0 / 3628800.0,
    1.0 / 362880.0,
    1.0 / 40320.0,
    1.0 / 5040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
    1.0,
    1.0,
)

# Symbolic dimensions shared across adaptive FMM @kernel definitions.
(
    _n_src_af,
    _n_tgt_af,
    _n_stiles_af,
    _n_ttiles_af,
    _n_leaves_af,
    _n_boxes_af,
    _n_act_af,
    _n_act_s_af,
    _n_act_t_af,
    _n_ord_af,
    _n_ord1_af,
    _n_sh_af,
    _n_bw_af,
    _n_ch_af,
    _n_ch_re_af,
    _n_ch_im_af,
    _n_lam_af,
    _n_ke_af,
    _n_ko_af,
    _n_exp_af,
    _n_cpos_af,
    _n_cneg_af,
    _n_mil_af,
    _n_bn_af,
    _n_m2d_af,
) = dims(
    "n_src_af n_tgt_af n_stiles_af n_ttiles_af n_leaves_af n_boxes_af "
    "n_act_af n_act_s_af n_act_t_af n_ord_af n_ord1_af n_sh_af n_bw_af "
    "n_ch_af n_ch_re_af n_ch_im_af n_lam_af n_ke_af n_ko_af n_exp_af "
    "n_cpos_af n_cneg_af n_mil_af n_bn_af n_m2d_af"
)

_tile_nbrs_af = Ragged("tile_nbrs_af")
_leaf_pts_af = Ragged("leaf_pts_af")
_l2_nbrs_af = Ragged("l2_nbrs_af")
_l3_boxes_af = Ragged("l3_boxes_af")
_l4_tiles_af = Ragged("l4_tiles_af")
_cone_pos_af = Ragged("cone_pos_af")
_cone_neg_af = Ragged("cone_neg_af")
_ring_modes_af = Ragged("ring_modes_af")
_T_af = DType("T_af")


# ---------------------------------------------------------------------------
# 1. Shared Inline Math Helpers (100% Affine, Precision-Generic)
# ---------------------------------------------------------------------------


def _horner_exp10(yv: Any) -> Any:
    """Evaluate degree-10 Taylor polynomial of ``exp(yv)`` via Horner's rule."""
    p = _EXP_HORNER_C10[0] * yv + _EXP_HORNER_C10[1]
    for c_val in _EXP_HORNER_C10[2:]:
        p = p * yv + c_val
    return p


def _fast_inv_sqrt_expr(r2_v: Any, *, is_f64: bool) -> Any:
    """Emit branchless ``1 / sqrt(r2)`` (0 at ``r2 == 0``), exact to 53 bits."""
    r2s = let(where(r2_v > 0.0, r2_v, 1.0))
    if not is_f64:
        return where(r2_v > 0.0, 1.0, 0.0) / sqrt(r2s)
    y0 = let(cast(np.float32(1.0) / sqrt(cast(r2s, np.float32)), np.float64))
    y1 = let(y0 * (1.5 - 0.5 * r2s * (y0 * y0)))
    y2 = let(y1 * (1.5 - 0.5 * r2s * (y1 * y1)))
    return where(r2_v > 0.0, 1.0, 0.0) * y2


def _emit_reduced_bessel_i_3d_cf(
    z_val: Any,
    miller_c: Any,
    ratio: Any,
    fn: Any,
    ord_out_dom: Any,
    mil_dom: Any,
) -> None:
    """Compute overflow-free reduced spherical Bessel ``f_n(z)`` via ratio CF."""
    z2 = let(z_val * z_val)
    n_mil = _n_mil_af
    ratio[n_mil] = 0.0
    for step in mil_dom:
        k = let(n_mil - 1 - step)
        ratio[k] = 1.0 / (1.0 + (miller_c[k] * z2) * ratio[k + 1])
    f0 = let(
        where(
            z_val < 1.0e-3,
            1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0)),
            sinh(z_val) / where(z_val >= 1.0e-3, z_val, 1.0),
        )
    )
    fn[0] = f0
    for n_idx in ord_out_dom:
        fn[n_idx + 1] = fn[n_idx] * ratio[n_idx]


def _emit_reduced_bessel_k_3d(
    z_val: Any,
    k_coef: Any,
    gn: Any,
    ord_dom: Any,
) -> None:
    """Compute reduced spherical Bessel ``g_n(z)`` for ``n = 0 .. p + 1``."""
    ez = let(exp(-z_val))
    z2 = let(z_val * z_val)
    gn[0] = ez
    gn[1] = ez * (1.0 + z_val)
    for n_idx in ord_dom:
        gn[n_idx + 2] = gn[n_idx + 1] + (k_coef[n_idx] * z2) * gn[n_idx]


def _emit_eval_sh_2d_to_flat(
    xh: Any,
    yh: Any,
    zh: Any,
    a_mat: Any,
    b_mat: Any,
    sec_c: Any,
    sh_cos_idx: Any,
    sh_sin_idx: Any,
    cm: Any,
    sm: Any,
    c_n: Any,
    s_n: Any,
    hc: Any,
    hs: Any,
    h_buf: Any,
    p_dom: Any,
    ord_dom: Any,
) -> None:
    """Evaluate Schmidt solid harmonics via direct affine 2D scratch then pack."""
    sqrt2 = 1.41421356237309504880
    r2 = let(xh * xh + yh * yh + zh * zh)
    cm[0] = 1.0
    sm[0] = 0.0
    for m_idx in ord_dom:
        sc = let(sec_c[m_idx])
        cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
        sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])
    c_n[0] = 0.0
    s_n[0] = 0.0
    for m in p_dom:
        c_n[m + 1] = cm[m]
        s_n[m + 1] = sm[m]
        hc[m, m] = cm[m]
        hs[m, m] = sm[m]
        for n in p_dom:
            if n > m:
                an_z = let(a_mat[n, m] * zh)
                bn_r2 = let(b_mat[n, m] * r2)
                c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                hc[n, m] = c_n[n + 1]
                hs[n, m] = s_n[n + 1]
    for n1 in p_dom:
        h_buf[sh_cos_idx[n1, 0]] = hc[n1, 0]
        for m1_idx in ord_dom:
            if m1_idx + 1 <= n1:
                h_buf[sh_cos_idx[n1, m1_idx + 1]] = sqrt2 * hc[n1, m1_idx + 1]
                h_buf[sh_sin_idx[n1, m1_idx + 1]] = sqrt2 * hs[n1, m1_idx + 1]
