# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels for Fast BBQ (Ball + RKE) 3D surface evaluation."""

from __future__ import annotations

import math
from typing import Any

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Ragged,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import cos, exp, sin, sqrt, where

from volumential.fmm._bie_common.dispatch import (
    make_cached_registry,
    make_rows as make_bbq_rows,
)


(
    _n_balls, _m_b, _n_modes, _n_tgt_boxes, _n_src_boxes, _n_grps,
    _n_panels, _n_b, _m_src, _n_loc, _n_bp_rows,
) = dims(
    "n_balls m_b n_modes n_tgt_boxes n_src_boxes n_grps "
    "n_panels n_b m_src n_loc n_bp_rows"
)
_r_m2l, _r_smooth = Ragged("bbq_m2l"), Ragged("bbq_smooth")
_r_loc, _r_l2p = Ragged("bbq_bp_loc"), Ragged("bbq_bp_l2p")
_T_bbq, _T_r = DType("T_bbq"), DType("T_r")
_INV_4PI: float = 1.0 / (4.0 * math.pi)

_B_REG = Arr[Fin[_n_balls], Fin[_m_b], Fin[_n_modes], _T_r]  # pyright: ignore
_B_LOC = Arr[Fin[_n_balls], Fin[_n_modes], _T_r]  # pyright: ignore
_B_OUT = Arr[Fin[_n_balls], Fin[_m_b], _T_r]  # pyright: ignore
_P_T = Arr[Fin[_n_panels], Fin[_n_b], _T_r]  # pyright: ignore
_P_S = Arr[Fin[_n_panels], Fin[_m_src], _T_r]  # pyright: ignore


@kernel
def bbq_l2p_add_real_kernel(
    reg_mats: _B_REG, loc_coeffs: _B_LOC, out: _B_OUT,  # pyright: ignore
):
    """Accumulate real ball local expansions into panel target nodes."""
    for b in out.dom:
        for a in out.dom[0]:
            out[b, a] += reduce_sum(
                reg_mats[b, a, c] * loc_coeffs[b, c] for c in loc_coeffs.dom[0]
            )


@kernel
def bbq_l2p_add_complex_kernel(
    reg_mats: _B_REG, loc_re: _B_LOC, loc_im: _B_LOC,  # pyright: ignore
    out_re: _B_OUT, out_im: _B_OUT,  # pyright: ignore
):
    """Accumulate complex ball local expansions via real regular basis."""
    for b in out_re.dom:
        for a in out_re.dom[0]:
            out_re[b, a] += reduce_sum(
                reg_mats[b, a, c] * loc_re[b, c] for c in loc_re.dom[0]
            )
            out_im[b, a] += reduce_sum(
                reg_mats[b, a, c] * loc_im[b, c] for c in loc_im.dom[0]
            )


@kernel
def octree_m2l_apply_mats_kernel(
    pair_src: Arr[Fin[_n_tgt_boxes], _r_m2l, Fin[_n_src_boxes]],  # pyright: ignore
    pair_grp: Arr[Fin[_n_tgt_boxes], _r_m2l, Fin[_n_grps]],  # pyright: ignore
    t_mats: Arr[Fin[_n_grps], Fin[_n_modes], Fin[_n_modes], _T_bbq],  # pyright: ignore
    mult_in: Arr[Fin[_n_src_boxes], Fin[_n_modes], _T_bbq],  # pyright: ignore
    loc_out: Arr[Fin[_n_tgt_boxes], Fin[_n_modes], _T_bbq],  # pyright: ignore
):
    """Apply precomputed octree M2L translation matrices grouped by target box."""
    for b in loc_out.dom:
        for k in pair_src.dom[b]:
            s, g = let(pair_src[b, k]), let(pair_grp[b, k])
            for a in loc_out.dom[0]:
                loc_out[b, a] += reduce_sum(
                    t_mats[g, a, c] * mult_in[s, c] for c in mult_in.dom[0]
                )


@kernel
def bbq_smooth_rows_apply_real_kernel(
    task_tgt_local: Arr[Fin[_n_panels], _r_smooth, Fin[_n_b]],  # pyright: ignore
    task_src_panel: Arr[Fin[_n_panels], _r_smooth, Fin[_n_panels]],  # pyright: ignore
    tx: _P_T, ty: _P_T, tz: _P_T,  # pyright: ignore
    sx: _P_S, sy: _P_S, sz: _P_S,  # pyright: ignore
    snx: _P_S, sny: _P_S, snz: _P_S, sw: _P_S,  # pyright: ignore
    param: _T_r, beta_dl: _T_r, gamma_sl: _T_r,  # pyright: ignore
    out: _P_T, *, is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Evaluate real Laplace/Yukawa smooth quadrature rows grouped by panel."""
    for i in out.dom:
        acc = scratch((Fin[1],), dtype=_T_r)
        for k in task_tgt_local.dom[i]:
            a, j = let(task_tgt_local[i, k]), let(task_src_panel[i, k])
            x0, y0, z0 = let(tx[i, a]), let(ty[i, a]), let(tz[i, a])
            acc[0] = 0.0
            for c in sx.dom[0]:
                dx = let(x0 - sx[j, c])
                dy = let(y0 - sy[j, c])
                dz = let(z0 - sz[j, c])
                r2 = let(dx * dx + dy * dy + dz * dz)
                valid = let(r2 > 1e-28)
                safe_r2 = let(where(valid, r2, 1.0))
                inv_r = let(1.0 / sqrt(safe_r2))
                inv_r2 = let(1.0 / safe_r2)
                ndot = let(dx * snx[j, c] + dy * sny[j, c] + dz * snz[j, c])
                if is_yukawa:
                    kr = let(param * (safe_r2 * inv_r))
                    em = let(exp(-kr) * _INV_4PI * inv_r)
                    kval = let(
                        gamma_sl * em + beta_dl * em * (1.0 + kr) * ndot * inv_r2
                    )
                else:
                    kval = let(
                        gamma_sl * _INV_4PI * inv_r
                        + beta_dl * _INV_4PI * ndot * inv_r * inv_r2
                    )
                acc[0] += where(valid, kval * sw[j, c], 0.0)
            out[i, a] += acc[0]


@kernel
def bbq_smooth_rows_apply_helmholtz_kernel(
    task_tgt_local: Arr[Fin[_n_panels], _r_smooth, Fin[_n_b]],  # pyright: ignore
    task_src_panel: Arr[Fin[_n_panels], _r_smooth, Fin[_n_panels]],  # pyright: ignore
    tx: _P_T, ty: _P_T, tz: _P_T,  # pyright: ignore
    sx: _P_S, sy: _P_S, sz: _P_S,  # pyright: ignore
    snx: _P_S, sny: _P_S, snz: _P_S,  # pyright: ignore
    sw_re: _P_S, sw_im: _P_S,  # pyright: ignore
    param: _T_r, beta_re: _T_r, beta_im: _T_r,  # pyright: ignore
    gamma_re: _T_r, gamma_im: _T_r,  # pyright: ignore
    out_re: _P_T, out_im: _P_T,  # pyright: ignore
):
    """Evaluate complex Helmholtz smooth quadrature rows grouped by panel."""
    for i in out_re.dom:
        acc = scratch((Fin[2],), dtype=_T_r)
        for k in task_tgt_local.dom[i]:
            a, j = let(task_tgt_local[i, k]), let(task_src_panel[i, k])
            x0, y0, z0 = let(tx[i, a]), let(ty[i, a]), let(tz[i, a])
            acc[0], acc[1] = 0.0, 0.0
            for c in sx.dom[0]:
                dx = let(x0 - sx[j, c])
                dy = let(y0 - sy[j, c])
                dz = let(z0 - sz[j, c])
                r2 = let(dx * dx + dy * dy + dz * dz)
                valid = let(r2 > 1e-28)
                safe_r2 = let(where(valid, r2, 1.0))
                inv_r = let(1.0 / sqrt(safe_r2))
                inv_r2 = let(1.0 / safe_r2)
                kr = let(param * (safe_r2 * inv_r))
                cs, sn, sc = let(cos(kr)), let(sin(kr)), let(_INV_4PI * inv_r)
                sr, si = let(sc * cs), let(sc * sn)
                ndot = let(dx * snx[j, c] + dy * sny[j, c] + dz * snz[j, c])
                df = let(sc * ndot * inv_r2)
                dr, di = let(df * (cs + kr * sn)), let(df * (sn - kr * cs))
                kv_r = let(
                    gamma_re * sr - gamma_im * si + beta_re * dr - beta_im * di
                )
                kv_i = let(
                    gamma_re * si + gamma_im * sr + beta_re * di + beta_im * dr
                )
                wr, wi = let(sw_re[j, c]), let(sw_im[j, c])
                acc[0] += where(valid, kv_r * wr - kv_i * wi, 0.0)
                acc[1] += where(valid, kv_r * wi + kv_i * wr, 0.0)
            out_re[i, a] += acc[0]
            out_im[i, a] += acc[1]


@kernel
def bbq_bp_loc_reduce_csr_kernel(
    row_ids: Arr[Fin[_n_loc], _r_loc, Fin[_n_bp_rows]],  # pyright: ignore
    z_bp: Arr[Fin[_n_bp_rows], _T_bbq],  # pyright: ignore
    loc_flat: Arr[Fin[_n_loc], _T_bbq],  # pyright: ignore
):
    """Reduce projected shared-ball P2L rows into per-ball local modes."""
    for m in loc_flat.dom:
        loc_flat[m] = 0.0
        for e in row_ids.dom[m]:
            loc_flat[m] += z_bp[let(row_ids[m, e])]


@kernel
def bbq_real_e_complex_l2p_csr_kernel(
    loc_id: Arr[Fin[_n_panels], _r_l2p, Fin[_n_loc]],  # pyright: ignore
    e_t_modes: Arr[Fin[_n_loc], Fin[_n_b], _T_r],  # pyright: ignore
    loc_re: Arr[Fin[_n_loc], _T_r], loc_im: Arr[Fin[_n_loc], _T_r],  # pyright: ignore
    y_re: _P_T, y_im: _P_T,  # pyright: ignore
):
    """Accumulate complex shared-ball L2P using real transposed basis rows."""
    for i in y_re.dom:
        for e in loc_id.dom[i]:
            m = let(loc_id[i, e])
            lr, li = let(loc_re[m]), let(loc_im[m])
            for a in y_re.dom[0]:
                ev = let(e_t_modes[m, a])
                y_re[i, a] += ev * lr
                y_im[i, a] += ev * li


_BBQ_KERNELS: dict[str, Any] = {
    "bbq_l2p_add_real": bbq_l2p_add_real_kernel,
    "bbq_l2p_add_complex": bbq_l2p_add_complex_kernel,
    "octree_m2l_apply_mats": octree_m2l_apply_mats_kernel,
    "bbq_smooth_rows_apply_real": bbq_smooth_rows_apply_real_kernel,
    "bbq_smooth_rows_apply_helmholtz": bbq_smooth_rows_apply_helmholtz_kernel,
    "bbq_bp_loc_reduce_csr": bbq_bp_loc_reduce_csr_kernel,
    "bbq_real_e_complex_l2p_csr": bbq_real_e_complex_l2p_csr_kernel,
}
_BBQ_COMPLEX_ELIGIBLE = frozenset({"octree_m2l_apply_mats", "bbq_bp_loc_reduce_csr"})
_BBQ_OUTER_LOOP: dict[str, str] = {
    "bbq_l2p_add_real": "b",
    "bbq_l2p_add_complex": "b",
    "octree_m2l_apply_mats": "b",
    "bbq_smooth_rows_apply_real": "i",
    "bbq_smooth_rows_apply_helmholtz": "i",
    "bbq_bp_loc_reduce_csr": "m",
    "bbq_real_e_complex_l2p_csr": "i",
}

_specialize_bbq_kernel, bbq_schedule, native_c_bbq_kernel = make_cached_registry(
    _BBQ_KERNELS, _BBQ_COMPLEX_ELIGIBLE, _BBQ_OUTER_LOOP, "T_bbq",
    frozenset({"bbq_smooth_rows_apply_real"}), "BBQ",
)

__all__ = [
    "bbq_bp_loc_reduce_csr_kernel",
    "bbq_l2p_add_complex_kernel",
    "bbq_l2p_add_real_kernel",
    "bbq_real_e_complex_l2p_csr_kernel",
    "bbq_schedule",
    "bbq_smooth_rows_apply_helmholtz_kernel",
    "bbq_smooth_rows_apply_real_kernel",
    "make_bbq_rows",
    "native_c_bbq_kernel",
    "octree_m2l_apply_mats_kernel",
]
