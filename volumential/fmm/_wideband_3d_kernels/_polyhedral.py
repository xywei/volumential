# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Polyhedral multi-target Loopty ``@kernel`` definitions for 3D wideband FMM."""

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
    _n_cous_3d, _n_box_3d, _n_tiles_3d, _n_ell_3d, _n_leaves_3d,
    _n_src_3d, _n_tgt_3d, _n_pt_3d, _n_dir_3d, _n_l1leaf_3d,
) = dims(
    "n_cous_3d n_box_3d n_tiles_3d n_ell_3d n_leaves_3d "
    "n_src_3d n_tgt_3d n_pt_3d n_dir_3d n_l1leaf_3d"
)

_r3d_pairs = Ragged("r3d_pairs")
_r3d_leaf_src = Ragged("r3d_leaf_src")
_r3d_l1_tgt = Ragged("r3d_l1_tgt")
_r3d_l1_pts = Ragged("r3d_l1_pts")

_T_c3d, _T_r3d = DType("T_c3d"), DType("T_r3d")
ROKHLIN_TILE_WIDTH: int = 64

_A, _F, _R, _C = Arr, Fin, _T_r3d, _T_c3d
_Fb, _Fl, _Fs, _Ft = _F[_n_box_3d], _F[_n_leaves_3d], _F[_n_src_3d], _F[_n_tgt_3d]
_Fp, _Fd, _Fl1 = _F[_n_pt_3d], _F[_n_dir_3d], _F[_n_l1leaf_3d]
_Fc, _Fti, _Fel = _F[_n_cous_3d], _F[_n_tiles_3d], _F[_n_ell_3d]
_As, _At, _Al = _A[_Fs, _R], _A[_Ft, _R], _A[_Fl, _R]
_Ap, _Ad = _A[_Fp, _R], _A[_Fd, _R]
_AbD, _Al1t = _A[_Fb, _Fd, _R], _A[_Fl1, _r3d_l1_tgt, _R]
_A_locD, _AtgtD = _A[_Fl, Distinct[_Fb]], _A[_Fp, Distinct[_Ft]]


def _emit_helm3d_pair(
    dx: Any, dy: Any, dz: Any, qr: Any, qi: Any, kr: Any, ki: Any,
    z0: Any, o1: Any, pr_out: Any, pi_out: Any, idx: Any,
    *, is_real_k: bool,
    gxr: Any = None, gxi: Any = None, gyr: Any = None, gyi: Any = None,
    gzr: Any = None, gzi: Any = None,
) -> None:
    """Emit one branchless 3D Helmholtz charge interaction (pot + optional grad)."""
    r2 = let(dx * dx + dy * dy + dz * dz)
    safe_r2 = let(where(r2 > z0, r2, o1))
    r = let(sqrt(safe_r2))
    inv_r = let(where(r2 > z0, o1 / r, z0))
    amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
    krr = let(kr * r)
    er, ei = let(amp * cos(krr)), let(amp * sin(krr))
    pr_out[idx] += er * qr - ei * qi
    pi_out[idx] += er * qi + ei * qr
    if gxr is not None:
        inv_r2 = let(where(r2 > z0, o1 / safe_r2, z0))
        fr, fi = let((-ki * r - o1) * inv_r2), let(krr * inv_r2)
        gr_, gi_ = let(er * fr - ei * fi), let(er * fi + ei * fr)
        fqr, fqi = let(gr_ * qr - gi_ * qi), let(gr_ * qi + gi_ * qr)
        gxr[idx] += fqr * dx
        gxi[idx] += fqi * dx
        gyr[idx] += fqr * dy
        gyi[idx] += fqi * dy
        gzr[idx] += fqr * dz
        gzi[idx] += fqi * dz


@kernel
def m2l_rokhlin_3d_kernel(
    c_rad: _A[_Fc, _F[15]], c_dx: _A[_Fc, _R], c_dy: _A[_Fc, _R], c_dz: _A[_Fc, _R],
    p_src: _A[_Fc, _r3d_pairs, _Fb], p_tgt: _A[_Fc, _r3d_pairs, _Fb],
    sx_t: _A[_Fti, _F[64], _R], sy_t: _A[_Fti, _F[64], _R],
    sz_t: _A[_Fti, _F[64], _R], c_rev: _A[_F[15], _Fel, _C],
    a_rev: _A[_Fel, _R], b_rev: _A[_Fel, _R],
    f_in: _A[_Fb, _Fti, _F[64], _C], g_out: _A[_Fb, _Fti, _F[64], _C],
):
    """Vectorized 64-lane Clenshaw Rokhlin diagonal 3D M2L kernel."""
    for tile in sx_t.dom:
        mu = scratch(_F[64], _R)
        b0, b1, b2 = scratch(_F[64], _C), scratch(_F[64], _C), scratch(_F[64], _C)
        for c in c_rad.dom:
            rad = let(c_rad[c])
            cdx, cdy, cdz = let(c_dx[c]), let(c_dy[c]), let(c_dz[c])
            for k in sx_t.dom[0]:
                mu[k] = (
                    sx_t[tile, k] * cdx + sy_t[tile, k] * cdy + sz_t[tile, k] * cdz
                )
                b1[k], b2[k] = 0.0, 0.0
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
    leaf_loc: _A_locD, leaf_src: _A[_Fl, _r3d_leaf_src, _Fs],
    leaf_cx: _Al, leaf_cy: _Al, leaf_cz: _Al, sx: _As, sy: _As, sz: _As,
    cr: _As, ci: _As, kr: _R, ki: _R, dir_x: _Ad, dir_y: _Ad, dir_z: _Ad,
    f_r: _AbD, f_i: _AbD, *, is_real_k: Const[bool] = True,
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
    leaf_loc: _A_locD, leaf_src: _A[_Fl, _r3d_leaf_src, _Fs],
    leaf_cx: _Al, leaf_cy: _Al, leaf_cz: _Al, sx: _As, sy: _As, sz: _As,
    cr: _As, ci: _As, pxr: _As, pxi: _As, pyr: _As, pyi: _As, pzr: _As, pzi: _As,
    chg_weight: _R, kr: _R, ki: _R, dir_x: _Ad, dir_y: _Ad, dir_z: _Ad,
    f_r: _AbD, f_i: _AbD, *, is_real_k: Const[bool] = True,
):
    """High-frequency 3D leaf P2M (charges + dipoles) into spherical signatures."""
    for li in leaf_loc.dom:
        loc = let(leaf_loc[li])
        bx, by, bz = let(leaf_cx[li]), let(leaf_cy[li]), let(leaf_cz[li])
        for j in leaf_src.dom[li]:
            s = let(leaf_src[li, j])
            rx, ry, rz = let(sx[s] - bx), let(sy[s] - by), let(sz[s] - bz)
            qr, qi = let(chg_weight * cr[s]), let(chg_weight * ci[s])
            x0, x1, y0, y1, z0, z1 = (
                let(pxr[s]), let(pxi[s]), let(pyr[s]),
                let(pyi[s]), let(pzr[s]), let(pzi[s]),
            )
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


def _emit_l2p_high_3d(
    tgt_idx: Any, tgt_loc: Any, rx_arr: Any, ry_arr: Any, rz_arr: Any,
    kr: Any, ki: Any, dir_x: Any, dir_y: Any, dir_z: Any, weights: Any,
    g_r: Any, g_i: Any, pot_r: Any, pot_i: Any, *, is_real_k: bool,
    gx_r: Any = None, gx_i: Any = None, gy_r: Any = None, gy_i: Any = None,
    gz_r: Any = None, gz_i: Any = None,
) -> None:
    """Shared body for high-frequency 3D L2P (potential and optional gradient)."""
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
            if gx_r is not None:
                ikv_r, ikv_i = let(-ki * vr - kr * vi), let(-ki * vi + kr * vr)
                gx_r[ti] += dx_d * ikv_r
                gx_i[ti] += dx_d * ikv_i
                gy_r[ti] += dy_d * ikv_r
                gy_i[ti] += dy_d * ikv_i
                gz_r[ti] += dz_d * ikv_r
                gz_i[ti] += dz_d * ikv_i


@kernel
def l2p_high_3d_kernel(
    tgt_idx: _AtgtD, tgt_loc: _A[_Fp, _Fb],
    rx_arr: _Ap, ry_arr: _Ap, rz_arr: _Ap, kr: _R, ki: _R,
    dir_x: _Ad, dir_y: _Ad, dir_z: _Ad, weights: _Ad,
    g_r: _AbD, g_i: _AbD, pot_r: _At, pot_i: _At,
    *, is_real_k: Const[bool] = True,
):
    """Target-parallel high-frequency 3D leaf L2P (potential only)."""
    _emit_l2p_high_3d(
        tgt_idx, tgt_loc, rx_arr, ry_arr, rz_arr, kr, ki, dir_x, dir_y, dir_z,
        weights, g_r, g_i, pot_r, pot_i, is_real_k=bool(is_real_k),
    )


@kernel
def l2p_high_grad_3d_kernel(
    tgt_idx: _AtgtD, tgt_loc: _A[_Fp, _Fb],
    rx_arr: _Ap, ry_arr: _Ap, rz_arr: _Ap, kr: _R, ki: _R,
    dir_x: _Ad, dir_y: _Ad, dir_z: _Ad, weights: _Ad,
    g_r: _AbD, g_i: _AbD, pot_r: _At, pot_i: _At,
    gx_r: _At, gx_i: _At, gy_r: _At, gy_i: _At, gz_r: _At, gz_i: _At,
    *, is_real_k: Const[bool] = True,
):
    """Target-parallel high-frequency 3D leaf L2P (potential + gradient)."""
    _emit_l2p_high_3d(
        tgt_idx, tgt_loc, rx_arr, ry_arr, rz_arr, kr, ki, dir_x, dir_y, dir_z,
        weights, g_r, g_i, pot_r, pot_i, is_real_k=bool(is_real_k),
        gx_r=gx_r, gx_i=gx_i, gy_r=gy_r, gy_i=gy_i, gz_r=gz_r, gz_i=gz_i,
    )


@kernel
def direct_helmholtz_3d_kernel(
    sx: _As, sy: _As, sz: _As, tx: _At, ty: _At, tz: _At,
    cr: _As, ci: _As, kr: _R, ki: _R, pot_r: _At, pot_i: _At,
    *, is_real_k: Const[bool] = True,
):
    """Branchless 3D Helmholtz direct charge kernel (potential only)."""
    for i in tx.dom:
        xi, yi, zi = let(tx[i]), let(ty[i]), let(tz[i])
        z0 = let(kr - kr)
        o1 = let(z0 + 1)
        for j in sx.dom:
            _emit_helm3d_pair(
                let(xi - sx[j]), let(yi - sy[j]), let(zi - sz[j]),
                let(cr[j]), let(ci[j]), kr, ki, z0, o1, pot_r, pot_i, i,
                is_real_k=bool(is_real_k),
            )


@kernel
def direct_helmholtz_grad_3d_kernel(
    sx: _As, sy: _As, sz: _As, tx: _At, ty: _At, tz: _At,
    cr: _As, ci: _As, kr: _R, ki: _R, pot_r: _At, pot_i: _At,
    gx_r: _At, gx_i: _At, gy_r: _At, gy_i: _At, gz_r: _At, gz_i: _At,
    *, is_real_k: Const[bool] = True,
):
    """Branchless 3D Helmholtz direct charge kernel (potential + gradient)."""
    for i in tx.dom:
        xi, yi, zi = let(tx[i]), let(ty[i]), let(tz[i])
        z0 = let(kr - kr)
        o1 = let(z0 + 1)
        for j in sx.dom:
            _emit_helm3d_pair(
                let(xi - sx[j]), let(yi - sy[j]), let(zi - sz[j]),
                let(cr[j]), let(ci[j]), kr, ki, z0, o1, pot_r, pot_i, i,
                is_real_k=bool(is_real_k),
                gxr=gx_r, gxi=gx_i, gyr=gy_r, gyi=gy_i, gzr=gz_r, gzi=gz_i,
            )


@kernel
def p2p_list1_helmholtz_3d_kernel(
    l1_src_pts: _A[_Fl1, _r3d_l1_pts, _Fs], sx: _As, sy: _As, sz: _As,
    tx: _Al1t, ty: _Al1t, tz: _Al1t, cr: _As, ci: _As, kr: _R, ki: _R,
    pot_r: _Al1t, pot_i: _Al1t, *, is_real_k: Const[bool] = True,
):
    """Leaf-parallel branchless 3D List-1 Helmholtz P2P (potential only)."""
    for li in pot_r.dom:
        z0 = let(kr - kr)
        o1 = let(z0 + 1)
        for p in pot_r.dom[li]:
            xi, yi, zi = let(tx[li, p]), let(ty[li, p]), let(tz[li, p])
            for q in l1_src_pts.dom[li]:
                s = let(l1_src_pts[li, q])
                _emit_helm3d_pair(
                    let(xi - sx[s]), let(yi - sy[s]), let(zi - sz[s]),
                    let(cr[s]), let(ci[s]), kr, ki, z0, o1, pot_r, pot_i, (li, p),
                    is_real_k=bool(is_real_k),
                )


@kernel
def p2p_list1_helmholtz_grad_3d_kernel(
    l1_src_pts: _A[_Fl1, _r3d_l1_pts, _Fs], sx: _As, sy: _As, sz: _As,
    tx: _Al1t, ty: _Al1t, tz: _Al1t, cr: _As, ci: _As, kr: _R, ki: _R,
    pot_r: _Al1t, pot_i: _Al1t, gx_r: _Al1t, gx_i: _Al1t,
    gy_r: _Al1t, gy_i: _Al1t, gz_r: _Al1t, gz_i: _Al1t,
    *, is_real_k: Const[bool] = True,
):
    """Leaf-parallel branchless 3D List-1 Helmholtz P2P (potential + grad)."""
    for li in pot_r.dom:
        z0 = let(kr - kr)
        o1 = let(z0 + 1)
        for p in pot_r.dom[li]:
            xi, yi, zi = let(tx[li, p]), let(ty[li, p]), let(tz[li, p])
            for q in l1_src_pts.dom[li]:
                s = let(l1_src_pts[li, q])
                _emit_helm3d_pair(
                    let(xi - sx[s]), let(yi - sy[s]), let(zi - sz[s]),
                    let(cr[s]), let(ci[s]), kr, ki, z0, o1, pot_r, pot_i, (li, p),
                    is_real_k=bool(is_real_k),
                    gxr=gx_r, gxi=gx_i, gyr=gy_r, gyi=gy_i, gzr=gz_r, gzi=gz_i,
                )


m2m_high_shift_accum_3d_kernel = m2m_shift_accum_kernel.specialize(n_ch_shift=8)
l2l_high_shift_mul_3d_kernel = l2l_shift_mul_kernel.specialize(n_ch_shift=8)

_SPECS_3D: dict[str, tuple[Any, str]] = {
    "m2l_rokhlin": (m2l_rokhlin_3d_kernel, "tile"),
    "p2m_high": (p2m_high_3d_kernel, "li"),
    "p2m_high_dip": (p2m_high_dip_3d_kernel, "li"),
    "l2p_high": (l2p_high_3d_kernel, "p_i"),
    "l2p_high_grad": (l2p_high_grad_3d_kernel, "p_i"),
    "m2m_high_shift_accum": (m2m_high_shift_accum_3d_kernel, "p_idx"),
    "l2l_high_shift_mul": (l2l_high_shift_mul_3d_kernel, "e"),
    "direct_helmholtz": (direct_helmholtz_3d_kernel, "i"),
    "direct_helmholtz_grad": (direct_helmholtz_grad_3d_kernel, "i"),
    "p2p_list1_helmholtz": (p2p_list1_helmholtz_3d_kernel, "li"),
    "p2p_list1_helmholtz_grad": (p2p_list1_helmholtz_grad_3d_kernel, "li"),
}
_WIDEBAND_3D_KERNELS: dict[str, Any] = {k: v[0] for k, v in _SPECS_3D.items()}
_OUTER_LOOP_NAME_3D: dict[str, str] = {k: v[1] for k, v in _SPECS_3D.items()}
_COMPLEX_3D_KINDS: frozenset[str] = frozenset(
    {"m2l_rokhlin", "m2m_high_shift_accum", "l2l_high_shift_mul"}
)


def _specialize_wideband_3d_kernel(
    kind: str, dtype_str: str, *, is_real_k: bool = True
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
    sched: Schedule, kind: str, dtype_str: str, *, parallel: bool
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + outer parallelism)."""
    split_c = kind in _COMPLEX_3D_KINDS and np.dtype(dtype_str).kind == "c"
    return apply_wideband_c_schedule(
        sched, _OUTER_LOOP_NAME_3D[kind], split_complex=split_c, parallel=parallel
    )


@lru_cache(maxsize=256)
def wideband_3d_schedule(
    kind: str, dtype_str: str = "<c16", *, target: str = "c",
    parallel: bool = True, is_real_k: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for 3D wideband FMM."""
    kern = _specialize_wideband_3d_kernel(kind, dtype_str, is_real_k=is_real_k)
    split_c = kind in _COMPLEX_3D_KINDS and np.dtype(dtype_str).kind == "c"
    return build_wideband_schedule(
        kern, _OUTER_LOOP_NAME_3D[kind], split_complex=split_c,
        target=target, parallel=parallel,
    )


@lru_cache(maxsize=256)
def native_c_wideband_3d_kernel(
    kind: str, dtype_str: str = "<c16", *, parallel: bool = True,
    is_real_k: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C 3D wideband Loopty kernel."""
    kern = _specialize_wideband_3d_kernel(kind, dtype_str, is_real_k=is_real_k)
    split_c = kind in _COMPLEX_3D_KINDS and np.dtype(dtype_str).kind == "c"
    return compile_wideband_c_kernel(
        kern, _OUTER_LOOP_NAME_3D[kind], split_complex=split_c, parallel=parallel
    )
