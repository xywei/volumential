# SPDX-License-Identifier: MIT
"""Polyhedral multi-target Loopty ``@kernel`` definitions for 3D wideband FMM.

Reuses the shared dim-generic phase-shift kernels and multi-target schedule
compiler from :mod:`volumential.fmm._wideband_core`, supporting ``complex128``
and ``complex64`` across ``c``, ``opencl``, and ``wasm``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Schedule,
    dims,
    kernel,
    let,
    scratch,
)
from loopty.math import cos, exp, sin, sqrt, where

from volumential._runtime.native_c_backend import NativeCKernel
from volumential.fmm._wideband_core import (
    apply_wideband_c_schedule,
    build_wideband_schedule,
    compile_wideband_c_kernel,
    l2l_shift_mul_kernel,
    m2m_shift_accum_kernel,
)


(
    _n_cous_3d,
    _n_box_3d,
    _n_tiles_3d,
    _n_ell_3d,
    _n_leaves_3d,
    _n_src_3d,
    _n_tgt_3d,
    _n_pt_3d,
    _n_dir_3d,
    _n_l1leaf_3d,
) = dims(
    "n_cous_3d n_box_3d n_tiles_3d n_ell_3d n_leaves_3d n_src_3d n_tgt_3d "
    "n_pt_3d n_dir_3d n_l1leaf_3d"
)

_r3d_pairs = Ragged("r3d_pairs")
_r3d_leaf_src = Ragged("r3d_leaf_src")
_r3d_l1_tgt = Ragged("r3d_l1_tgt")
_r3d_l1_pts = Ragged("r3d_l1_pts")

_T_c3d = DType("T_c3d")
_T_r3d = DType("T_r3d")

ROKHLIN_TILE_WIDTH: int = 64


@kernel
def m2l_rokhlin_3d_kernel(
    c_rad: Arr[Fin[_n_cous_3d], Fin[15]],  # pyright: ignore
    c_dx: Arr[Fin[_n_cous_3d], _T_r3d],  # pyright: ignore
    c_dy: Arr[Fin[_n_cous_3d], _T_r3d],  # pyright: ignore
    c_dz: Arr[Fin[_n_cous_3d], _T_r3d],  # pyright: ignore
    p_src: Arr[Fin[_n_cous_3d], _r3d_pairs, Fin[_n_box_3d]],  # pyright: ignore
    p_tgt: Arr[Fin[_n_cous_3d], _r3d_pairs, Fin[_n_box_3d]],  # pyright: ignore
    sx_t: Arr[Fin[_n_tiles_3d], Fin[64], _T_r3d],  # pyright: ignore
    sy_t: Arr[Fin[_n_tiles_3d], Fin[64], _T_r3d],  # pyright: ignore
    sz_t: Arr[Fin[_n_tiles_3d], Fin[64], _T_r3d],  # pyright: ignore
    c_rev: Arr[Fin[15], Fin[_n_ell_3d], _T_c3d],  # pyright: ignore
    a_rev: Arr[Fin[_n_ell_3d], _T_r3d],  # pyright: ignore
    b_rev: Arr[Fin[_n_ell_3d], _T_r3d],  # pyright: ignore
    f_in: Arr[Fin[_n_box_3d], Fin[_n_tiles_3d], Fin[64], _T_c3d],  # pyright: ignore
    g_out: Arr[Fin[_n_box_3d], Fin[_n_tiles_3d], Fin[64], _T_c3d],  # pyright: ignore
):
    """Vectorized 64-lane Clenshaw Rokhlin diagonal 3D M2L kernel."""
    for tile in sx_t.dom:
        mu = scratch(Fin[64], _T_r3d)
        b0 = scratch(Fin[64], _T_c3d)
        b1 = scratch(Fin[64], _T_c3d)
        b2 = scratch(Fin[64], _T_c3d)
        for c in c_rad.dom:
            rad = let(c_rad[c])
            cdx, cdy, cdz = let(c_dx[c]), let(c_dy[c]), let(c_dz[c])
            for k in sx_t.dom[0]:
                mu[k] = (
                    sx_t[tile, k] * cdx + sy_t[tile, k] * cdy + sz_t[tile, k] * cdz
                )
                b1[k] = 0.0
                b2[k] = 0.0
            for idx in a_rev.dom:
                cr, av, bv = let(c_rev[rad, idx]), let(a_rev[idx]), let(b_rev[idx])
                for k in sx_t.dom[0]:
                    b0[k] = cr + (av * mu[k]) * b1[k] - bv * b2[k]
                for k in sx_t.dom[0]:
                    b2[k] = b1[k]
                for k in sx_t.dom[0]:
                    b1[k] = b0[k]
            for e in p_src.dom[c]:
                s, t = let(p_src[c, e]), let(p_tgt[c, e])
                for k in sx_t.dom[0]:
                    g_out[t, tile, k] += b1[k] * f_in[s, tile, k]


@kernel
def p2m_high_3d_kernel(
    leaf_loc: Arr[Fin[_n_leaves_3d], Distinct[Fin[_n_box_3d]]],  # pyright: ignore
    leaf_src: Arr[Fin[_n_leaves_3d], _r3d_leaf_src, Fin[_n_src_3d]],  # pyright: ignore
    leaf_cx: Arr[Fin[_n_leaves_3d], _T_r3d],  # pyright: ignore
    leaf_cy: Arr[Fin[_n_leaves_3d], _T_r3d],  # pyright: ignore
    leaf_cz: Arr[Fin[_n_leaves_3d], _T_r3d],  # pyright: ignore
    sx: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sy: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sz: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    cr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    ci: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    kr: _T_r3d,  # pyright: ignore
    ki: _T_r3d,  # pyright: ignore
    dir_x: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    dir_y: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    dir_z: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    f_r: Arr[Fin[_n_box_3d], Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    f_i: Arr[Fin[_n_box_3d], Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """High-frequency 3D leaf P2M (charges) into spherical Rokhlin signatures."""
    for li in leaf_loc.dom:
        loc = let(leaf_loc[li])
        bx, by, bz = let(leaf_cx[li]), let(leaf_cy[li]), let(leaf_cz[li])
        for j in leaf_src.dom[li]:
            s = let(leaf_src[li, j])
            rx, ry, rz = let(sx[s] - bx), let(sy[s] - by), let(sz[s] - bz)
            qr, qi = let(cr[s]), let(ci[s])
            for d in dir_x.dom:
                dot = let(dir_x[d] * rx + dir_y[d] * ry + dir_z[d] * rz)
                ang = let(-kr * dot)
                amp = let(1.0) if is_real_k else let(exp(ki * dot))
                er, ei = let(amp * cos(ang)), let(amp * sin(ang))
                f_r[loc, d] += qr * er - qi * ei
                f_i[loc, d] += qr * ei + qi * er


@kernel
def p2m_high_dip_3d_kernel(
    leaf_loc: Arr[Fin[_n_leaves_3d], Distinct[Fin[_n_box_3d]]],  # pyright: ignore
    leaf_src: Arr[Fin[_n_leaves_3d], _r3d_leaf_src, Fin[_n_src_3d]],  # pyright: ignore
    leaf_cx: Arr[Fin[_n_leaves_3d], _T_r3d],  # pyright: ignore
    leaf_cy: Arr[Fin[_n_leaves_3d], _T_r3d],  # pyright: ignore
    leaf_cz: Arr[Fin[_n_leaves_3d], _T_r3d],  # pyright: ignore
    sx: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sy: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sz: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    cr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    ci: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    pxr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    pxi: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    pyr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    pyi: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    pzr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    pzi: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    chg_weight: _T_r3d,  # pyright: ignore
    kr: _T_r3d,  # pyright: ignore
    ki: _T_r3d,  # pyright: ignore
    dir_x: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    dir_y: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    dir_z: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    f_r: Arr[Fin[_n_box_3d], Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    f_i: Arr[Fin[_n_box_3d], Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """High-frequency 3D leaf P2M (charges + dipoles) into spherical signatures."""
    for li in leaf_loc.dom:
        loc = let(leaf_loc[li])
        bx, by, bz = let(leaf_cx[li]), let(leaf_cy[li]), let(leaf_cz[li])
        for j in leaf_src.dom[li]:
            s = let(leaf_src[li, j])
            rx, ry, rz = let(sx[s] - bx), let(sy[s] - by), let(sz[s] - bz)
            qr, qi = let(chg_weight * cr[s]), let(chg_weight * ci[s])
            x0, x1 = let(pxr[s]), let(pxi[s])
            y0, y1 = let(pyr[s]), let(pyi[s])
            z0, z1 = let(pzr[s]), let(pzi[s])
            for d in dir_x.dom:
                dx_d, dy_d, dz_d = let(dir_x[d]), let(dir_y[d]), let(dir_z[d])
                dot = let(dx_d * rx + dy_d * ry + dz_d * rz)
                ang = let(-kr * dot)
                amp = let(1.0) if is_real_k else let(exp(ki * dot))
                er, ei = let(amp * cos(ang)), let(amp * sin(ang))
                sdp_r = let(dx_d * x0 + dy_d * y0 + dz_d * z0)
                sdp_i = let(dx_d * x1 + dy_d * y1 + dz_d * z1)
                wr = let(qr + ki * sdp_r + kr * sdp_i)
                wi = let(qi + ki * sdp_i - kr * sdp_r)
                f_r[loc, d] += wr * er - wi * ei
                f_i[loc, d] += wr * ei + wi * er


@kernel
def l2p_high_3d_kernel(
    tgt_idx: Arr[Fin[_n_pt_3d], Distinct[Fin[_n_tgt_3d]]],  # pyright: ignore
    tgt_loc: Arr[Fin[_n_pt_3d], Fin[_n_box_3d]],  # pyright: ignore
    rx_arr: Arr[Fin[_n_pt_3d], _T_r3d],  # pyright: ignore
    ry_arr: Arr[Fin[_n_pt_3d], _T_r3d],  # pyright: ignore
    rz_arr: Arr[Fin[_n_pt_3d], _T_r3d],  # pyright: ignore
    kr: _T_r3d,  # pyright: ignore
    ki: _T_r3d,  # pyright: ignore
    dir_x: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    dir_y: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    dir_z: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    weights: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    g_r: Arr[Fin[_n_box_3d], Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    g_i: Arr[Fin[_n_box_3d], Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Target-parallel high-frequency 3D leaf L2P (potential only)."""
    for p_i in tgt_idx.dom:
        ti, loc = let(tgt_idx[p_i]), let(tgt_loc[p_i])
        rx, ry, rz = let(rx_arr[p_i]), let(ry_arr[p_i]), let(rz_arr[p_i])
        for d in dir_x.dom:
            dot = let(dir_x[d] * rx + dir_y[d] * ry + dir_z[d] * rz)
            ang = let(kr * dot)
            amp = let(weights[d]) if is_real_k else let(exp(-ki * dot) * weights[d])
            er, ei = let(amp * cos(ang)), let(amp * sin(ang))
            gr, gi = let(g_r[loc, d]), let(g_i[loc, d])
            pot_r[ti] += er * gr - ei * gi
            pot_i[ti] += er * gi + ei * gr


@kernel
def l2p_high_grad_3d_kernel(
    tgt_idx: Arr[Fin[_n_pt_3d], Distinct[Fin[_n_tgt_3d]]],  # pyright: ignore
    tgt_loc: Arr[Fin[_n_pt_3d], Fin[_n_box_3d]],  # pyright: ignore
    rx_arr: Arr[Fin[_n_pt_3d], _T_r3d],  # pyright: ignore
    ry_arr: Arr[Fin[_n_pt_3d], _T_r3d],  # pyright: ignore
    rz_arr: Arr[Fin[_n_pt_3d], _T_r3d],  # pyright: ignore
    kr: _T_r3d,  # pyright: ignore
    ki: _T_r3d,  # pyright: ignore
    dir_x: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    dir_y: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    dir_z: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    weights: Arr[Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    g_r: Arr[Fin[_n_box_3d], Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    g_i: Arr[Fin[_n_box_3d], Fin[_n_dir_3d], _T_r3d],  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gx_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gx_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gy_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gy_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gz_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gz_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Target-parallel high-frequency 3D leaf L2P (potential + gradient)."""
    for p_i in tgt_idx.dom:
        ti, loc = let(tgt_idx[p_i]), let(tgt_loc[p_i])
        rx, ry, rz = let(rx_arr[p_i]), let(ry_arr[p_i]), let(rz_arr[p_i])
        for d in dir_x.dom:
            dx_d, dy_d, dz_d = let(dir_x[d]), let(dir_y[d]), let(dir_z[d])
            dot = let(dx_d * rx + dy_d * ry + dz_d * rz)
            ang = let(kr * dot)
            amp = let(weights[d]) if is_real_k else let(exp(-ki * dot) * weights[d])
            er, ei = let(amp * cos(ang)), let(amp * sin(ang))
            gr, gi = let(g_r[loc, d]), let(g_i[loc, d])
            vr, vi = let(er * gr - ei * gi), let(er * gi + ei * gr)
            pot_r[ti] += vr
            pot_i[ti] += vi
            ikv_r, ikv_i = let(-ki * vr - kr * vi), let(-ki * vi + kr * vr)
            gx_r[ti] += dx_d * ikv_r
            gx_i[ti] += dx_d * ikv_i
            gy_r[ti] += dy_d * ikv_r
            gy_i[ti] += dy_d * ikv_i
            gz_r[ti] += dz_d * ikv_r
            gz_i[ti] += dz_d * ikv_i


@kernel
def direct_helmholtz_3d_kernel(
    sx: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sy: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sz: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    cr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    ci: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    kr: _T_r3d,  # pyright: ignore
    ki: _T_r3d,  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Branchless 3D Helmholtz direct charge kernel (potential only)."""
    for i in tx.dom:
        xi, yi, zi = let(tx[i]), let(ty[i]), let(tz[i])
        z0 = let(kr - kr)
        o1 = let(z0 + 1)
        for j in sx.dom:
            dx, dy, dz = let(xi - sx[j]), let(yi - sy[j]), let(zi - sz[j])
            r2 = let(dx * dx + dy * dy + dz * dz)
            r = let(sqrt(where(r2 > z0, r2, o1)))
            inv_r = let(where(r2 > z0, o1 / r, z0))
            amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
            krr = let(kr * r)
            er, ei = let(amp * cos(krr)), let(amp * sin(krr))
            qr, qi = let(cr[j]), let(ci[j])
            pot_r[i] += er * qr - ei * qi
            pot_i[i] += er * qi + ei * qr


@kernel
def direct_helmholtz_grad_3d_kernel(
    sx: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sy: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sz: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    cr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    ci: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    kr: _T_r3d,  # pyright: ignore
    ki: _T_r3d,  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gx_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gx_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gy_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gy_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gz_r: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    gz_i: Arr[Fin[_n_tgt_3d], _T_r3d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Branchless 3D Helmholtz direct charge kernel (potential + gradient)."""
    for i in tx.dom:
        xi, yi, zi = let(tx[i]), let(ty[i]), let(tz[i])
        z0 = let(kr - kr)
        o1 = let(z0 + 1)
        for j in sx.dom:
            dx, dy, dz = let(xi - sx[j]), let(yi - sy[j]), let(zi - sz[j])
            r2 = let(dx * dx + dy * dy + dz * dz)
            safe_r2 = let(where(r2 > z0, r2, o1))
            r = let(sqrt(safe_r2))
            inv_r = let(where(r2 > z0, o1 / r, z0))
            amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
            krr = let(kr * r)
            er, ei = let(amp * cos(krr)), let(amp * sin(krr))
            qr, qi = let(cr[j]), let(ci[j])
            pot_r[i] += er * qr - ei * qi
            pot_i[i] += er * qi + ei * qr
            inv_r2 = let(where(r2 > z0, o1 / safe_r2, z0))
            fr, fi = let((-ki * r - o1) * inv_r2), let(krr * inv_r2)
            gr_, gi_ = let(er * fr - ei * fi), let(er * fi + ei * fr)
            fqr, fqi = let(gr_ * qr - gi_ * qi), let(gr_ * qi + gi_ * qr)
            gx_r[i] += fqr * dx
            gx_i[i] += fqi * dx
            gy_r[i] += fqr * dy
            gy_i[i] += fqi * dy
            gz_r[i] += fqr * dz
            gz_i[i] += fqi * dz


@kernel
def p2p_list1_helmholtz_3d_kernel(
    l1_src_pts: Arr[Fin[_n_l1leaf_3d], _r3d_l1_pts, Fin[_n_src_3d]],  # pyright: ignore
    sx: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sy: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sz: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    tx: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    ty: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    tz: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    cr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    ci: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    kr: _T_r3d,  # pyright: ignore
    ki: _T_r3d,  # pyright: ignore
    pot_r: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    pot_i: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Leaf-parallel branchless 3D List-1 Helmholtz P2P (potential only)."""
    for li in pot_r.dom:
        z0 = let(kr - kr)
        o1 = let(z0 + 1)
        for p in pot_r.dom[li]:
            xi, yi, zi = let(tx[li, p]), let(ty[li, p]), let(tz[li, p])
            for q in l1_src_pts.dom[li]:
                s = let(l1_src_pts[li, q])
                dx, dy, dz = let(xi - sx[s]), let(yi - sy[s]), let(zi - sz[s])
                r2 = let(dx * dx + dy * dy + dz * dz)
                r = let(sqrt(where(r2 > z0, r2, o1)))
                inv_r = let(where(r2 > z0, o1 / r, z0))
                amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
                krr = let(kr * r)
                er, ei = let(amp * cos(krr)), let(amp * sin(krr))
                qr, qi = let(cr[s]), let(ci[s])
                pot_r[li, p] += er * qr - ei * qi
                pot_i[li, p] += er * qi + ei * qr


@kernel
def p2p_list1_helmholtz_grad_3d_kernel(
    l1_src_pts: Arr[Fin[_n_l1leaf_3d], _r3d_l1_pts, Fin[_n_src_3d]],  # pyright: ignore
    sx: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sy: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    sz: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    tx: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    ty: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    tz: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    cr: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    ci: Arr[Fin[_n_src_3d], _T_r3d],  # pyright: ignore
    kr: _T_r3d,  # pyright: ignore
    ki: _T_r3d,  # pyright: ignore
    pot_r: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    pot_i: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    gx_r: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    gx_i: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    gy_r: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    gy_i: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    gz_r: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    gz_i: Arr[Fin[_n_l1leaf_3d], _r3d_l1_tgt, _T_r3d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Leaf-parallel branchless 3D List-1 Helmholtz P2P (potential + grad)."""
    for li in pot_r.dom:
        z0 = let(kr - kr)
        o1 = let(z0 + 1)
        for p in pot_r.dom[li]:
            xi, yi, zi = let(tx[li, p]), let(ty[li, p]), let(tz[li, p])
            for q in l1_src_pts.dom[li]:
                s = let(l1_src_pts[li, q])
                dx, dy, dz = let(xi - sx[s]), let(yi - sy[s]), let(zi - sz[s])
                r2 = let(dx * dx + dy * dy + dz * dz)
                safe_r2 = let(where(r2 > z0, r2, o1))
                r = let(sqrt(safe_r2))
                inv_r = let(where(r2 > z0, o1 / r, z0))
                amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
                krr = let(kr * r)
                er, ei = let(amp * cos(krr)), let(amp * sin(krr))
                qr, qi = let(cr[s]), let(ci[s])
                pot_r[li, p] += er * qr - ei * qi
                pot_i[li, p] += er * qi + ei * qr
                inv_r2 = let(where(r2 > z0, o1 / safe_r2, z0))
                fr, fi = let((-ki * r - o1) * inv_r2), let(krr * inv_r2)
                gr_, gi_ = let(er * fr - ei * fi), let(er * fi + ei * fr)
                fqr, fqi = let(gr_ * qr - gi_ * qi), let(gr_ * qi + gi_ * qr)
                gx_r[li, p] += fqr * dx
                gx_i[li, p] += fqi * dx
                gy_r[li, p] += fqr * dy
                gy_i[li, p] += fqi * dy
                gz_r[li, p] += fqr * dz
                gz_i[li, p] += fqi * dz


m2m_high_shift_accum_3d_kernel = m2m_shift_accum_kernel.specialize(n_ch_shift=8)
l2l_high_shift_mul_3d_kernel = l2l_shift_mul_kernel.specialize(n_ch_shift=8)

_WIDEBAND_3D_KERNELS: dict[str, Any] = {
    "m2l_rokhlin": m2l_rokhlin_3d_kernel,
    "p2m_high": p2m_high_3d_kernel,
    "p2m_high_dip": p2m_high_dip_3d_kernel,
    "l2p_high": l2p_high_3d_kernel,
    "l2p_high_grad": l2p_high_grad_3d_kernel,
    "m2m_high_shift_accum": m2m_high_shift_accum_3d_kernel,
    "l2l_high_shift_mul": l2l_high_shift_mul_3d_kernel,
    "direct_helmholtz": direct_helmholtz_3d_kernel,
    "direct_helmholtz_grad": direct_helmholtz_grad_3d_kernel,
    "p2p_list1_helmholtz": p2p_list1_helmholtz_3d_kernel,
    "p2p_list1_helmholtz_grad": p2p_list1_helmholtz_grad_3d_kernel,
}

_COMPLEX_3D_KINDS: frozenset[str] = frozenset(
    {"m2l_rokhlin", "m2m_high_shift_accum", "l2l_high_shift_mul"}
)

_OUTER_LOOP_NAME_3D: dict[str, str] = {
    "m2l_rokhlin": "tile",
    "p2m_high": "li",
    "p2m_high_dip": "li",
    "l2p_high": "p_i",
    "l2p_high_grad": "p_i",
    "m2m_high_shift_accum": "p_idx",
    "l2l_high_shift_mul": "e",
    "direct_helmholtz": "i",
    "direct_helmholtz_grad": "i",
    "p2p_list1_helmholtz": "li",
    "p2p_list1_helmholtz_grad": "li",
}


def _specialize_wideband_3d_kernel(
    kind: str,
    dtype_str: str,
    *,
    is_real_k: bool = True,
) -> Any:
    """Specialize one symbolic 3D wideband ``@kernel`` for dtype and flags."""
    if kind not in _WIDEBAND_3D_KERNELS:
        raise ValueError(f"Unknown 3D wideband kernel kind: {kind!r}")
    dt = np.dtype(dtype_str)
    real_dt = (
        np.dtype("<f4")
        if dt in (np.dtype("<c8"), np.dtype("<f4"))
        else np.dtype("<f8")
    )
    kern = _WIDEBAND_3D_KERNELS[kind]
    if kind == "m2l_rokhlin":
        return kern.specialize(T_c3d=dt, T_r3d=real_dt)
    if kind in ("m2m_high_shift_accum", "l2l_high_shift_mul"):
        return kern.specialize(T_c_sh=dt)
    return kern.specialize(T_r3d=real_dt, is_real_k=bool(is_real_k))


def _apply_wideband_3d_c_schedule(
    sched: Schedule,
    kind: str,
    dtype_str: str,
    *,
    parallel: bool,
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + outer parallelism)."""
    split_c = kind in _COMPLEX_3D_KINDS and np.dtype(dtype_str).kind == "c"
    return apply_wideband_c_schedule(
        sched, _OUTER_LOOP_NAME_3D[kind], split_complex=split_c, parallel=parallel
    )


@lru_cache(maxsize=256)
def wideband_3d_schedule(
    kind: str,
    dtype_str: str = "<c16",
    *,
    target: str = "c",
    parallel: bool = True,
    is_real_k: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for 3D wideband FMM."""
    kern = _specialize_wideband_3d_kernel(kind, dtype_str, is_real_k=is_real_k)
    split_c = kind in _COMPLEX_3D_KINDS and np.dtype(dtype_str).kind == "c"
    return build_wideband_schedule(
        kern,
        _OUTER_LOOP_NAME_3D[kind],
        split_complex=split_c,
        target=target,
        parallel=parallel,
    )


@lru_cache(maxsize=256)
def native_c_wideband_3d_kernel(
    kind: str,
    dtype_str: str = "<c16",
    *,
    parallel: bool = True,
    is_real_k: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C 3D wideband Loopty kernel."""
    kern = _specialize_wideband_3d_kernel(kind, dtype_str, is_real_k=is_real_k)
    split_c = kind in _COMPLEX_3D_KINDS and np.dtype(dtype_str).kind == "c"
    return compile_wideband_c_kernel(
        kern,
        _OUTER_LOOP_NAME_3D[kind],
        split_complex=split_c,
        parallel=parallel,
    )
