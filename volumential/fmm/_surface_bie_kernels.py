# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels for compiled 3D surface BIE operators."""

from __future__ import annotations

import math
from typing import Any

from loopty import Arr, Const, DType, Fin, Ragged, dims, kernel, let, reduce_sum
from loopty.math import cos, exp, sin, sqrt, where

from volumential.fmm._bie_common.dispatch import (
    make_cached_registry as _make_cached_registry,
    make_rows,
)


_n_panels, _n_b, _n_c, _n_dblks, _n_modes = dims("n_panels n_b n_c n_dblks n_modes")
_r_dense = Ragged("sbie_dense")
_r_uv = Ragged("sbie_uv")
_r_id_skel = Ragged("sbie_id_skel")
_r_id_rest = Ragged("sbie_id_rest")
_r_far = Ragged("sbie_far")
_T_sbie, _T_r = DType("T_sbie"), DType("T_r")
_INV_4PI: float = 1.0 / (4.0 * math.pi)


@kernel
def dense_csr_apply_kernel(
    blk_src: Arr[Fin[_n_panels], _r_dense, Fin[_n_panels]],  # pyright: ignore
    blk_id: Arr[Fin[_n_panels], _r_dense, Fin[_n_dblks]],  # pyright: ignore
    blocks_t: Arr[Fin[_n_dblks], Fin[_n_b], Fin[_n_b], _T_sbie],  # pyright: ignore
    x: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
    y: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
):
    """Apply target-grouped transposed dense ``(n_b, n_b)`` CSR blocks to ``x``."""
    for i in y.dom:
        for a in y.dom[0]:
            y[i, a] = 0.0
        for k in blk_src.dom[i]:
            j = let(blk_src[i, k])
            b = let(blk_id[i, k])
            for c in x.dom[0]:
                xc = let(x[j, c])
                for a in y.dom[0]:
                    y[i, a] += blocks_t[b, c, a] * xc


@kernel
def mode_v_proj_kernel(
    mode_src: Arr[Fin[_n_modes], Fin[_n_panels]],  # pyright: ignore
    v_modes: Arr[Fin[_n_modes], Fin[_n_b], _T_sbie],  # pyright: ignore
    x: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
    z: Arr[Fin[_n_modes], _T_sbie],  # pyright: ignore
):
    """Project source panels onto low-rank modes ``z[m] = V[m, :] . x[src[m]]``."""
    for m in z.dom:
        j = let(mode_src[m])
        z[m] = reduce_sum(v_modes[m, c] * x[j, c] for c in x.dom[0])


@kernel
def uv_modes_csr_accum_kernel(
    mode_id: Arr[Fin[_n_panels], _r_uv, Fin[_n_modes]],  # pyright: ignore
    u_t_modes: Arr[Fin[_n_modes], Fin[_n_b], _T_sbie],  # pyright: ignore
    z: Arr[Fin[_n_modes], _T_sbie],  # pyright: ignore
    y: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
):
    """Accumulate unit-stride transposed ``U^T`` mode products into ``y``."""
    for i in y.dom:
        for e in mode_id.dom[i]:
            m = let(mode_id[i, e])
            zm = let(z[m])
            for a in y.dom[0]:
                y[i, a] += u_t_modes[m, a] * zm


@kernel
def row_id_skel_csr_add_kernel(
    skel_row: Arr[Fin[_n_panels], _r_id_skel, Fin[_n_b]],  # pyright: ignore
    skel_mid: Arr[Fin[_n_panels], _r_id_skel, Fin[_n_modes]],  # pyright: ignore
    z: Arr[Fin[_n_modes], _T_sbie],  # pyright: ignore
    y: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
):
    """Accumulate Row-ID skeleton entries ``y[i, skel] += z[m]``."""
    for i in y.dom:
        for e in skel_row.dom[i]:
            y[i, let(skel_row[i, e])] += z[let(skel_mid[i, e])]


@kernel
def row_id_rest_csr_add_kernel(
    rest_row: Arr[Fin[_n_panels], _r_id_rest, Fin[_n_b]],  # pyright: ignore
    rest_mid: Arr[Fin[_n_panels], _r_id_rest, Fin[_n_modes]],  # pyright: ignore
    t_val: Arr[Fin[_n_panels], _r_id_rest, _T_sbie],  # pyright: ignore
    z: Arr[Fin[_n_modes], _T_sbie],  # pyright: ignore
    y: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
):
    """Accumulate Row-ID interpolative entries ``y[i, rest] += T * z[m]``."""
    for i in y.dom:
        for e in rest_row.dom[i]:
            y[i, let(rest_row[i, e])] += t_val[i, e] * z[let(rest_mid[i, e])]


@kernel
def far_direct_apply_real_kernel(
    far_src: Arr[Fin[_n_panels], _r_far, Fin[_n_panels]],  # pyright: ignore
    px: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    py: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    pz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    nx: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    ny: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    nz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    sw: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_dl: _T_r,  # pyright: ignore
    gamma_sl: _T_r,  # pyright: ignore
    out: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Evaluate real panel-excluding Laplace/Yukawa far-field potentials."""
    for i in out.dom:
        for a in out.dom[0]:
            tx, ty, tz = let(px[i, a]), let(py[i, a]), let(pz[i, a])
            out[i, a] = 0.0
            for k in far_src.dom[i]:
                j = let(far_src[i, k])
                for c in px.dom[0]:
                    dx = let(tx - px[j, c])
                    dy = let(ty - py[j, c])
                    dz = let(tz - pz[j, c])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    valid = let(r2 > 1e-28)
                    sr2 = let(where(valid, r2, 1.0))
                    ir, ir2 = let(1.0 / sqrt(sr2)), let(1.0 / sr2)
                    nd = let(dx * nx[j, c] + dy * ny[j, c] + dz * nz[j, c])
                    if is_yukawa:
                        kr = let(param * sr2 * ir)
                        em = let(exp(-kr) * _INV_4PI * ir)
                        kv = let(
                            gamma_sl * em + beta_dl * em * (1.0 + kr) * nd * ir2
                        )
                    else:
                        kv = let(_INV_4PI * ir * (gamma_sl + beta_dl * nd * ir2))
                    out[i, a] += where(valid, kv * sw[j, c], 0.0)


@kernel
def far_direct_apply_helmholtz_kernel(
    far_src: Arr[Fin[_n_panels], _r_far, Fin[_n_panels]],  # pyright: ignore
    px: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    py: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    pz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    nx: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    ny: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    nz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    sw_re: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    sw_im: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_re: _T_r,  # pyright: ignore
    beta_im: _T_r,  # pyright: ignore
    gamma_re: _T_r,  # pyright: ignore
    gamma_im: _T_r,  # pyright: ignore
    out_re: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    out_im: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
):
    """Evaluate complex panel-excluding Helmholtz far-field potentials."""
    for i in out_re.dom:
        for a in out_re.dom[0]:
            tx, ty, tz = let(px[i, a]), let(py[i, a]), let(pz[i, a])
            out_re[i, a] = 0.0
            out_im[i, a] = 0.0
            for k in far_src.dom[i]:
                j = let(far_src[i, k])
                for c in px.dom[0]:
                    dx = let(tx - px[j, c])
                    dy = let(ty - py[j, c])
                    dz = let(tz - pz[j, c])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    valid = let(r2 > 1e-28)
                    sr2 = let(where(valid, r2, 1.0))
                    ir, ir2 = let(1.0 / sqrt(sr2)), let(1.0 / sr2)
                    kr = let(param * sr2 * ir)
                    cs, sn, sc = let(cos(kr)), let(sin(kr)), let(_INV_4PI * ir)
                    sr, si = let(sc * cs), let(sc * sn)
                    nd = let(dx * nx[j, c] + dy * ny[j, c] + dz * nz[j, c])
                    df = let(sc * nd * ir2)
                    dr, di = let(df * (cs + kr * sn)), let(df * (sn - kr * cs))
                    kvr = let(
                        gamma_re * sr - gamma_im * si + beta_re * dr - beta_im * di
                    )
                    kvi = let(
                        gamma_re * si + gamma_im * sr + beta_re * di + beta_im * dr
                    )
                    wr, wi = let(sw_re[j, c]), let(sw_im[j, c])
                    out_re[i, a] += where(valid, kvr * wr - kvi * wi, 0.0)
                    out_im[i, a] += where(valid, kvr * wi + kvi * wr, 0.0)


@kernel
def coarse_far_matrix_real_kernel(
    far_src: Arr[Fin[_n_panels], _r_far, Fin[_n_panels]],  # pyright: ignore
    px: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    py: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    pz: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    nx: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    ny: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    nz: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    weights: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_dl: _T_r,  # pyright: ignore
    gamma_sl: _T_r,  # pyright: ignore
    mat: Arr[Fin[_n_panels], Fin[_n_c], Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Assemble real coarse-grid panel-excluding far-field matrix blocks."""
    for i in px.dom:
        for a in px.dom[0]:
            tx, ty, tz = let(px[i, a]), let(py[i, a]), let(pz[i, a])
            for k in far_src.dom[i]:
                j = let(far_src[i, k])
                for c in px.dom[0]:
                    dx = let(tx - px[j, c])
                    dy = let(ty - py[j, c])
                    dz = let(tz - pz[j, c])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    valid = let(r2 > 1e-28)
                    sr2 = let(where(valid, r2, 1.0))
                    ir, ir2 = let(1.0 / sqrt(sr2)), let(1.0 / sr2)
                    nd = let(dx * nx[j, c] + dy * ny[j, c] + dz * nz[j, c])
                    if is_yukawa:
                        kr = let(param * sr2 * ir)
                        em = let(exp(-kr) * _INV_4PI * ir)
                        kv = let(
                            gamma_sl * em + beta_dl * em * (1.0 + kr) * nd * ir2
                        )
                    else:
                        kv = let(_INV_4PI * ir * (gamma_sl + beta_dl * nd * ir2))
                    mat[i, a, j, c] = where(valid, kv * weights[j, c], 0.0)


@kernel
def coarse_far_matrix_helmholtz_kernel(
    far_src: Arr[Fin[_n_panels], _r_far, Fin[_n_panels]],  # pyright: ignore
    px: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    py: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    pz: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    nx: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    ny: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    nz: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    weights: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_re: _T_r,  # pyright: ignore
    beta_im: _T_r,  # pyright: ignore
    gamma_re: _T_r,  # pyright: ignore
    gamma_im: _T_r,  # pyright: ignore
    mat_re: Arr[Fin[_n_panels], Fin[_n_c], Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    mat_im: Arr[Fin[_n_panels], Fin[_n_c], Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
):
    """Assemble complex Helmholtz coarse-grid panel-excluding far matrix."""
    for i in px.dom:
        for a in px.dom[0]:
            tx, ty, tz = let(px[i, a]), let(py[i, a]), let(pz[i, a])
            for k in far_src.dom[i]:
                j = let(far_src[i, k])
                for c in px.dom[0]:
                    dx = let(tx - px[j, c])
                    dy = let(ty - py[j, c])
                    dz = let(tz - pz[j, c])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    valid = let(r2 > 1e-28)
                    sr2 = let(where(valid, r2, 1.0))
                    ir, ir2 = let(1.0 / sqrt(sr2)), let(1.0 / sr2)
                    kr = let(param * sr2 * ir)
                    cs, sn, sc = let(cos(kr)), let(sin(kr)), let(_INV_4PI * ir)
                    sr, si = let(sc * cs), let(sc * sn)
                    nd = let(dx * nx[j, c] + dy * ny[j, c] + dz * nz[j, c])
                    df = let(sc * nd * ir2)
                    dr, di = let(df * (cs + kr * sn)), let(df * (sn - kr * cs))
                    kvr = let(
                        gamma_re * sr - gamma_im * si + beta_re * dr - beta_im * di
                    )
                    kvi = let(
                        gamma_re * si + gamma_im * sr + beta_re * di + beta_im * dr
                    )
                    w = let(weights[j, c])
                    mat_re[i, a, j, c] = where(valid, kvr * w, 0.0)
                    mat_im[i, a, j, c] = where(valid, kvi * w, 0.0)


_SURFACE_BIE_KERNELS: dict[str, Any] = {
    "dense_csr_apply": dense_csr_apply_kernel,
    "mode_v_proj": mode_v_proj_kernel,
    "uv_modes_csr_accum": uv_modes_csr_accum_kernel,
    "row_id_skel_csr_add": row_id_skel_csr_add_kernel,
    "row_id_rest_csr_add": row_id_rest_csr_add_kernel,
    "far_direct_apply_real": far_direct_apply_real_kernel,
    "far_direct_apply_helmholtz": far_direct_apply_helmholtz_kernel,
    "coarse_far_matrix_real": coarse_far_matrix_real_kernel,
    "coarse_far_matrix_helmholtz": coarse_far_matrix_helmholtz_kernel,
}
_COMPLEX_ELIGIBLE = frozenset(
    {
        "dense_csr_apply",
        "mode_v_proj",
        "uv_modes_csr_accum",
        "row_id_skel_csr_add",
        "row_id_rest_csr_add",
    }
)
_OUTER_LOOP_NAME: dict[str, str] = {
    k: ("m" if k == "mode_v_proj" else "i") for k in _SURFACE_BIE_KERNELS
}

(
    _specialize_surface_bie_kernel,
    surface_bie_schedule,
    native_c_surface_bie_kernel,
) = _make_cached_registry(
    _SURFACE_BIE_KERNELS,
    _COMPLEX_ELIGIBLE,
    _OUTER_LOOP_NAME,
    "T_sbie",
    frozenset({"far_direct_apply_real", "coarse_far_matrix_real"}),
    "surface-BIE",
)

__all__ = [
    "coarse_far_matrix_helmholtz_kernel",
    "coarse_far_matrix_real_kernel",
    "dense_csr_apply_kernel",
    "far_direct_apply_helmholtz_kernel",
    "far_direct_apply_real_kernel",
    "make_rows",
    "mode_v_proj_kernel",
    "native_c_surface_bie_kernel",
    "row_id_rest_csr_add_kernel",
    "row_id_skel_csr_add_kernel",
    "surface_bie_schedule",
    "uv_modes_csr_accum_kernel",
]
