# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and verified AOT helpers for 3D wideband Helmholtz FMM.

Replaces the raw inline C99 high-frequency Rokhlin diagonal M2L, high-frequency
leaf P2M/L2P, List-1 P2P, direct summation, and octant phase-shift loops in
:mod:`volumential.fmm.wideband_helmholtz_3d` with symbolic, precision-generic
(``complex64``/``complex128`` via ``split_complex()``, ``float32``/``float64``),
multi-target (``c``/``opencl``/``wasm``) Loopty ``@kernel`` definitions and
checked :class:`~loopty.Schedule` builders:

1. Vectorized Clenshaw-Legendre Rokhlin diagonal M2L kernel
   (:func:`m2l_rokhlin_3d_kernel`), tiling spherical directions into L1-resident
   fixed-lane blocks (``lane_w`` in ``{64, 48, 32, 24, 16, 12, 8, 4, 2, 1}``)
   with zero atomics and zero barriers across cousin groups.
2. High-frequency leaf P2M (:func:`p2m_high_3d_kernel`) and flat target-parallel
   leaf L2P (:func:`l2p_high_3d_kernel`) supporting real and complex damped
   wavenumbers, charges, dipoles, and gradients.
3. Branchless SIMD 3D Helmholtz direct (:func:`direct_helmholtz_3d_kernel`) and
   List-1 near-field P2P (:func:`p2p_list1_helmholtz_3d_kernel`) kernels.
4. High-frequency 8-octant phase-shift accumulation/multiply kernels
   (:func:`m2m_high_shift_accum_3d_kernel`,
   :func:`l2l_high_shift_mul_3d_kernel`).

Pure algorithmic C99 helpers outside Loopty's polyhedral model (adaptive
octree/four-list construction, low-frequency spherical-harmonic Wigner/plane-wave
translations, Stockham mixed-radix 2/3/4/5 azimuthal FFT transfers, and adaptive
List-3/List-4 Hankel-turning-point routines) are bundled strictly through
:func:`volumential._native.build_external_c_aot_library`
(:class:`~loopty.backends.aot.AOTExternalCModule`) with SHA-256
``manifest.json`` verification and honest ``"external-c-unverified"``
provenance.
"""

from __future__ import annotations

import hashlib
import sys
import threading
from functools import lru_cache
from pathlib import Path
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

from volumential._native.builder import (
    build_external_c_aot_library,
    default_aot_output_dir,
)
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential._runtime.native_compile import load_verified_aot_library


_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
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
    _n_par_3d,
    _n_slots_3d,
    _n_allbox_3d,
    _n_l1leaf_3d,
) = dims(
    "n_cous_3d n_box_3d n_tiles_3d n_ell_3d n_leaves_3d n_src_3d n_tgt_3d "
    "n_pt_3d n_dir_3d n_par_3d n_slots_3d n_allbox_3d n_l1leaf_3d"
)

_r3d_pairs = Ragged("r3d_pairs")
_r3d_leaf_src = Ragged("r3d_leaf_src")
_r3d_m2m_ch = Ragged("r3d_m2m_ch")
_r3d_l1_tgt = Ragged("r3d_l1_tgt")
_r3d_l1_pts = Ragged("r3d_l1_pts")

_T_c3d = DType("T_c3d")
_T_r3d = DType("T_r3d")

ROKHLIN_TILE_WIDTH: int = 64


# ---------------------------------------------------------------------------
# 1. High-Frequency Rokhlin Clenshaw M2L, P2M, L2P & Shift @kernels
# ---------------------------------------------------------------------------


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
            cdx = let(c_dx[c])
            cdy = let(c_dy[c])
            cdz = let(c_dz[c])
            for k in sx_t.dom[0]:
                mu[k] = (
                    sx_t[tile, k] * cdx + sy_t[tile, k] * cdy + sz_t[tile, k] * cdz
                )
                b1[k] = 0.0
                b2[k] = 0.0
            for idx in a_rev.dom:
                cr = let(c_rev[rad, idx])
                av = let(a_rev[idx])
                bv = let(b_rev[idx])
                for k in sx_t.dom[0]:
                    b0[k] = cr + (av * mu[k]) * b1[k] - bv * b2[k]
                for k in sx_t.dom[0]:
                    b2[k] = b1[k]
                for k in sx_t.dom[0]:
                    b1[k] = b0[k]
            for e in p_src.dom[c]:
                s = let(p_src[c, e])
                t = let(p_tgt[c, e])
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
        bx = let(leaf_cx[li])
        by = let(leaf_cy[li])
        bz = let(leaf_cz[li])
        for j in leaf_src.dom[li]:
            s = let(leaf_src[li, j])
            rx = let(sx[s] - bx)
            ry = let(sy[s] - by)
            rz = let(sz[s] - bz)
            qr = let(cr[s])
            qi = let(ci[s])
            for d in dir_x.dom:
                dx_d = let(dir_x[d])
                dy_d = let(dir_y[d])
                dz_d = let(dir_z[d])
                dot = let(dx_d * rx + dy_d * ry + dz_d * rz)
                ang = let(-kr * dot)
                c_v = let(cos(ang))
                s_v = let(sin(ang))
                amp = let(1.0) if is_real_k else let(exp(ki * dot))
                er = let(amp * c_v)
                ei = let(amp * s_v)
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
        bx = let(leaf_cx[li])
        by = let(leaf_cy[li])
        bz = let(leaf_cz[li])
        for j in leaf_src.dom[li]:
            s = let(leaf_src[li, j])
            rx = let(sx[s] - bx)
            ry = let(sy[s] - by)
            rz = let(sz[s] - bz)
            qr = let(chg_weight * cr[s])
            qi = let(chg_weight * ci[s])
            x0 = let(pxr[s])
            x1 = let(pxi[s])
            y0 = let(pyr[s])
            y1 = let(pyi[s])
            z0 = let(pzr[s])
            z1 = let(pzi[s])
            for d in dir_x.dom:
                dx_d = let(dir_x[d])
                dy_d = let(dir_y[d])
                dz_d = let(dir_z[d])
                dot = let(dx_d * rx + dy_d * ry + dz_d * rz)
                ang = let(-kr * dot)
                c_v = let(cos(ang))
                s_v = let(sin(ang))
                amp = let(1.0) if is_real_k else let(exp(ki * dot))
                er = let(amp * c_v)
                ei = let(amp * s_v)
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
        ti = let(tgt_idx[p_i])
        loc = let(tgt_loc[p_i])
        rx = let(rx_arr[p_i])
        ry = let(ry_arr[p_i])
        rz = let(rz_arr[p_i])
        for d in dir_x.dom:
            dot = let(dir_x[d] * rx + dir_y[d] * ry + dir_z[d] * rz)
            ang = let(kr * dot)
            c_v = let(cos(ang))
            s_v = let(sin(ang))
            amp = let(weights[d]) if is_real_k else let(exp(-ki * dot) * weights[d])
            er = let(amp * c_v)
            ei = let(amp * s_v)
            gr = let(g_r[loc, d])
            gi = let(g_i[loc, d])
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
        ti = let(tgt_idx[p_i])
        loc = let(tgt_loc[p_i])
        rx = let(rx_arr[p_i])
        ry = let(ry_arr[p_i])
        rz = let(rz_arr[p_i])
        for d in dir_x.dom:
            dx_d = let(dir_x[d])
            dy_d = let(dir_y[d])
            dz_d = let(dir_z[d])
            dot = let(dx_d * rx + dy_d * ry + dz_d * rz)
            ang = let(kr * dot)
            c_v = let(cos(ang))
            s_v = let(sin(ang))
            amp = let(weights[d]) if is_real_k else let(exp(-ki * dot) * weights[d])
            er = let(amp * c_v)
            ei = let(amp * s_v)
            gr = let(g_r[loc, d])
            gi = let(g_i[loc, d])
            vr = let(er * gr - ei * gi)
            vi = let(er * gi + ei * gr)
            pot_r[ti] += vr
            pot_i[ti] += vi
            ikv_r = let(-ki * vr - kr * vi)
            ikv_i = let(-ki * vi + kr * vr)
            gx_r[ti] += dx_d * ikv_r
            gx_i[ti] += dx_d * ikv_i
            gy_r[ti] += dy_d * ikv_r
            gy_i[ti] += dy_d * ikv_i
            gz_r[ti] += dz_d * ikv_r
            gz_i[ti] += dz_d * ikv_i


@kernel
def m2m_high_shift_accum_3d_kernel(
    child_slot: Arr[Fin[_n_par_3d], _r3d_m2m_ch, Fin[_n_slots_3d]],  # pyright: ignore
    child_oct: Arr[Fin[_n_par_3d], _r3d_m2m_ch, Fin[8]],  # pyright: ignore
    shift_up: Arr[Fin[8], Fin[_n_dir_3d], _T_c3d],  # pyright: ignore
    child_sig: Arr[Fin[_n_slots_3d], Fin[_n_dir_3d], _T_c3d],  # pyright: ignore
    parent_sig: Arr[Fin[_n_par_3d], Fin[_n_dir_3d], _T_c3d],  # pyright: ignore
):
    """Shift-multiply 3D high-frequency child signatures into parent boxes."""
    for p_idx in parent_sig.dom:
        for e in child_slot.dom[p_idx]:
            sl = let(child_slot[p_idx, e])
            oct_id = let(child_oct[p_idx, e])
            for d in parent_sig.dom[0]:
                parent_sig[p_idx, d] += child_sig[sl, d] * shift_up[oct_id, d]


@kernel
def l2l_high_shift_mul_3d_kernel(
    pair_par: Arr[Fin[_n_slots_3d], Fin[_n_par_3d]],  # pyright: ignore
    pair_oct: Arr[Fin[_n_slots_3d], Fin[8]],  # pyright: ignore
    shift_dn: Arr[Fin[8], Fin[_n_dir_3d], _T_c3d],  # pyright: ignore
    parent_sig: Arr[Fin[_n_par_3d], Fin[_n_dir_3d], _T_c3d],  # pyright: ignore
    shifted: Arr[Fin[_n_slots_3d], Fin[_n_dir_3d], _T_c3d],  # pyright: ignore
):
    """Multiply 3D parent signatures by child downward Rokhlin phase shifts."""
    for e in shifted.dom:
        p_idx = let(pair_par[e])
        oct_id = let(pair_oct[e])
        for d in shifted.dom[0]:
            shifted[e, d] = parent_sig[p_idx, d] * shift_dn[oct_id, d]


# ---------------------------------------------------------------------------
# 2. Branchless 3D Helmholtz Direct & List-1 Near-Field P2P @kernels
# ---------------------------------------------------------------------------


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
        xi = let(tx[i])
        yi = let(ty[i])
        zi = let(tz[i])
        for j in sx.dom:
            dx = let(xi - sx[j])
            dy = let(yi - sy[j])
            dz = let(zi - sz[j])
            r2 = let(dx * dx + dy * dy + dz * dz)
            safe_r2 = let(where(r2 > 0.0, r2, 1.0))
            r = let(sqrt(safe_r2))
            inv_r = let(where(r2 > 0.0, 1.0 / r, 0.0))
            amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
            krr = let(kr * r)
            er = let(amp * cos(krr))
            ei = let(amp * sin(krr))
            qr = let(cr[j])
            qi = let(ci[j])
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
        xi = let(tx[i])
        yi = let(ty[i])
        zi = let(tz[i])
        for j in sx.dom:
            dx = let(xi - sx[j])
            dy = let(yi - sy[j])
            dz = let(zi - sz[j])
            r2 = let(dx * dx + dy * dy + dz * dz)
            safe_r2 = let(where(r2 > 0.0, r2, 1.0))
            r = let(sqrt(safe_r2))
            inv_r = let(where(r2 > 0.0, 1.0 / r, 0.0))
            amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
            krr = let(kr * r)
            er = let(amp * cos(krr))
            ei = let(amp * sin(krr))
            qr = let(cr[j])
            qi = let(ci[j])
            pot_r[i] += er * qr - ei * qi
            pot_i[i] += er * qi + ei * qr
            inv_r2 = let(where(r2 > 0.0, 1.0 / safe_r2, 0.0))
            fr = let((-ki * r - 1.0) * inv_r2)
            fi = let(krr * inv_r2)
            gr_ = let(er * fr - ei * fi)
            gi_ = let(er * fi + ei * fr)
            fqr = let(gr_ * qr - gi_ * qi)
            fqi = let(gr_ * qi + gi_ * qr)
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
        for p in pot_r.dom[li]:
            xi = let(tx[li, p])
            yi = let(ty[li, p])
            zi = let(tz[li, p])
            for q in l1_src_pts.dom[li]:
                s = let(l1_src_pts[li, q])
                dx = let(xi - sx[s])
                dy = let(yi - sy[s])
                dz = let(zi - sz[s])
                r2 = let(dx * dx + dy * dy + dz * dz)
                safe_r2 = let(where(r2 > 0.0, r2, 1.0))
                r = let(sqrt(safe_r2))
                inv_r = let(where(r2 > 0.0, 1.0 / r, 0.0))
                amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
                krr = let(kr * r)
                er = let(amp * cos(krr))
                ei = let(amp * sin(krr))
                qr = let(cr[s])
                qi = let(ci[s])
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
        for p in pot_r.dom[li]:
            xi = let(tx[li, p])
            yi = let(ty[li, p])
            zi = let(tz[li, p])
            for q in l1_src_pts.dom[li]:
                s = let(l1_src_pts[li, q])
                dx = let(xi - sx[s])
                dy = let(yi - sy[s])
                dz = let(zi - sz[s])
                r2 = let(dx * dx + dy * dy + dz * dz)
                safe_r2 = let(where(r2 > 0.0, r2, 1.0))
                r = let(sqrt(safe_r2))
                inv_r = let(where(r2 > 0.0, 1.0 / r, 0.0))
                amp = let(inv_r) if is_real_k else let(exp(-ki * r) * inv_r)
                krr = let(kr * r)
                er = let(amp * cos(krr))
                ei = let(amp * sin(krr))
                qr = let(cr[s])
                qi = let(ci[s])
                pot_r[li, p] += er * qr - ei * qi
                pot_i[li, p] += er * qi + ei * qr
                inv_r2 = let(where(r2 > 0.0, 1.0 / safe_r2, 0.0))
                fr = let((-ki * r - 1.0) * inv_r2)
                fi = let(krr * inv_r2)
                gr_ = let(er * fr - ei * fi)
                gi_ = let(er * fi + ei * fr)
                fqr = let(gr_ * qr - gi_ * qi)
                fqi = let(gr_ * qi + gi_ * qr)
                gx_r[li, p] += fqr * dx
                gx_i[li, p] += fqi * dx
                gy_r[li, p] += fqr * dy
                gy_i[li, p] += fqi * dy
                gz_r[li, p] += fqr * dz
                gz_i[li, p] += fqi * dz


# ---------------------------------------------------------------------------
# 3. Multi-Target Checked Schedule & Native-C Compilation Registry
# ---------------------------------------------------------------------------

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
        return kern.specialize(T_c3d=dt)
    return kern.specialize(T_r3d=real_dt, is_real_k=bool(is_real_k))


def _apply_wideband_3d_c_schedule(
    sched: Schedule,
    kind: str,
    dtype_str: str,
    *,
    parallel: bool,
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + outer parallelism)."""
    if kind in _COMPLEX_3D_KINDS and np.dtype(dtype_str).kind == "c":
        sched = sched.split_complex()
    if parallel:
        sched = sched.parallel(sched.loop(_OUTER_LOOP_NAME_3D[kind]))
    return sched.with_host_isa()


@lru_cache(maxsize=256)
def wideband_3d_schedule(
    kind: str,
    dtype_str: str = "<c16",
    *,
    target: str = "c",
    parallel: bool = True,
    is_real_k: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for 3D wideband FMM.

    Supports ``target="c"``, ``"opencl"``, and ``"wasm"`` across complex
    (``complex64``/``complex128`` via ``split_complex()``) and real dtypes.
    """
    kern = _specialize_wideband_3d_kernel(
        kind,
        dtype_str,
        is_real_k=is_real_k,
    )
    sched = Schedule(kern, target=target)
    if target == "c":
        return _apply_wideband_3d_c_schedule(
            sched, kind, dtype_str, parallel=parallel
        )
    if kind in _COMPLEX_3D_KINDS and np.dtype(dtype_str).kind == "c":
        sched = sched.split_complex()
    if target == "opencl":
        return sched.on_groups(sched.loop(_OUTER_LOOP_NAME_3D[kind]), axis=0)
    return sched


@lru_cache(maxsize=256)
def native_c_wideband_3d_kernel(
    kind: str,
    dtype_str: str = "<c16",
    *,
    parallel: bool = True,
    is_real_k: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C 3D wideband Loopty kernel."""
    kern = _specialize_wideband_3d_kernel(
        kind,
        dtype_str,
        is_real_k=is_real_k,
    )
    return compile_native_c_kernel(
        kern,
        lambda s: _apply_wideband_3d_c_schedule(
            s, kind, dtype_str, parallel=parallel
        ),
    ).auto_checking_once()


# ---------------------------------------------------------------------------
# 4. Verified AOT External C99 Helpers via volumential._native (AOTExternalCModule)
# ---------------------------------------------------------------------------

_WIDEBAND_3D_EXT_C_SOURCE: str = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

static inline int _resolve_threads(int num_threads) {
#ifdef _OPENMP
    if (num_threads > 0)
        return num_threads;
    return omp_get_max_threads();
#else
    (void)num_threads;
    return 1;
#endif
}

static inline void _sincos_d(double x, double *s, double *c) {
    /* Branchless FP64 Cody-Waite + degree-13/14 minimax polynomial (error < 2e-16
     * for |x| <= 1e5). Auto-vectorizes cleanly with AVX2/AVX-512 FMA without scalar
     * libm calls. */
    if (fabs(x) > 1.0e5) {
        *s = sin(x);
        *c = cos(x);
        return;
    }
    const double inv_pio2 = 0.636619772367581343075535053490057448;
    const double pio2_hi = 1.57079632673412561417e+00;
    const double pio2_lo = 6.07710050650619224932e-11;
    const double kf = floor(x * inv_pio2 + 0.5);
    const double t = (x - kf * pio2_hi) - kf * pio2_lo;
    const double t2 = t * t;
    const double st =
        t *
        (1.0 + t2 * (-1.66666666666666657415e-01 +
                     t2 * (8.33333333333333321769e-03 +
                           t2 * (-1.98412698412698412525e-04 +
                                 t2 * (2.75573192239858925106e-06 +
                                       t2 * (-2.50521083854417202242e-08 +
                                             t2 * 1.60590438368216133409e-10))))));
    const double ct =
        1.0 +
        t2 * (-5.00000000000000000000e-01 +
              t2 * (4.16666666666666643537e-02 +
                    t2 * (-1.38888888888888894192e-03 +
                          t2 * (2.48015873015873015657e-05 +
                                t2 * (-2.75573192239858882740e-07 +
                                      t2 * (2.08767569878680999850e-09 -
                                            t2 * 1.14707455977297247139e-11))))));
    const int q = (int)((int64_t)kf) & 3;
    const double s0 = (q & 1) ? ct : st;
    const double c0 = (q & 1) ? st : ct;
    *s = (q & 2) ? -s0 : s0;
    *c = ((q + 1) & 2) ? -c0 : c0;
}

/* -------------------------------------------------------------------------
 * A. Mixed-Radix 2/3/4/5 Stockham 1D FFT (sign = -1 forward, +1 unnorm inv)
 * ------------------------------------------------------------------------- */

static int _is_5smooth_c(int n) {
    if (n <= 0)
        return 0;
    while ((n % 2) == 0)
        n /= 2;
    while ((n % 3) == 0)
        n /= 3;
    while ((n % 5) == 0)
        n /= 5;
    return n == 1;
}

static void _fft_235_stockham(int n, const double *in_r, const double *in_i,
                              double *out_r, double *out_i, double *tmp_r,
                              double *tmp_i, int sign) {
    if (n <= 1) {
        if (n == 1) {
            out_r[0] = in_r[0];
            out_i[0] = in_i[0];
        }
        return;
    }
    double *src_r = out_r;
    double *src_i = out_i;
    double *dst_r = tmp_r;
    double *dst_i = tmp_i;
    memcpy(src_r, in_r, (size_t)n * sizeof(double));
    memcpy(src_i, in_i, (size_t)n * sizeof(double));

    int s = 1;
    int m = n;
    const double sgn = (sign < 0) ? -1.0 : 1.0;

    while (m > 1) {
        int r = 0;
        if ((m % 4) == 0)
            r = 4;
        else if ((m % 2) == 0)
            r = 2;
        else if ((m % 3) == 0)
            r = 3;
        else if ((m % 5) == 0)
            r = 5;
        else
            break;

        int q = m / r;
        const double ang_base = sgn * 2.0 * M_PI / (double)(r * s);

        if (r == 2) {
            for (int k = 0; k < s; ++k) {
                double tw_i, tw_r;
                _sincos_d(ang_base * (double)k, &tw_i, &tw_r);
                for (int j = 0; j < q; ++j) {
                    int i0 = j * s + k;
                    int i1 = (j + q) * s + k;
                    double a_r = src_r[i0], a_i = src_i[i0];
                    double b_r = src_r[i1], b_i = src_i[i1];
                    double tb_r = tw_r * b_r - tw_i * b_i;
                    double tb_i = tw_r * b_i + tw_i * b_r;
                    int o0 = (2 * j) * s + k;
                    int o1 = (2 * j + 1) * s + k;
                    dst_r[o0] = a_r + tb_r;
                    dst_i[o0] = a_i + tb_i;
                    dst_r[o1] = a_r - tb_r;
                    dst_i[o1] = a_i - tb_i;
                }
            }
        } else if (r == 4) {
            for (int k = 0; k < s; ++k) {
                double w1_i, w1_r, w2_i, w2_r, w3_i, w3_r;
                _sincos_d(ang_base * (double)k, &w1_i, &w1_r);
                w2_r = w1_r * w1_r - w1_i * w1_i;
                w2_i = 2.0 * w1_r * w1_i;
                w3_r = w2_r * w1_r - w2_i * w1_i;
                w3_i = w2_r * w1_i + w2_i * w1_r;
                for (int j = 0; j < q; ++j) {
                    int i0 = j * s + k;
                    int i1 = (j + q) * s + k;
                    int i2 = (j + 2 * q) * s + k;
                    int i3 = (j + 3 * q) * s + k;
                    double x0r = src_r[i0], x0i = src_i[i0];
                    double b1r = src_r[i1], b1i = src_i[i1];
                    double b2r = src_r[i2], b2i = src_i[i2];
                    double b3r = src_r[i3], b3i = src_i[i3];
                    double x1r = w1_r * b1r - w1_i * b1i;
                    double x1i = w1_r * b1i + w1_i * b1r;
                    double x2r = w2_r * b2r - w2_i * b2i;
                    double x2i = w2_r * b2i + w2_i * b2r;
                    double x3r = w3_r * b3r - w3_i * b3i;
                    double x3i = w3_r * b3i + w3_i * b3r;

                    double t0r = x0r + x2r, t0i = x0i + x2i;
                    double t1r = x0r - x2r, t1i = x0i - x2i;
                    double t2r = x1r + x3r, t2i = x1i + x3i;
                    double t3r = x1r - x3r, t3i = x1i - x3i;
                    /* sgn * i * t3 = (-sgn * t3i, +sgn * t3r) */
                    double j3r = -sgn * t3i;
                    double j3i = sgn * t3r;

                    int o0 = (4 * j) * s + k;
                    int o1 = (4 * j + 1) * s + k;
                    int o2 = (4 * j + 2) * s + k;
                    int o3 = (4 * j + 3) * s + k;
                    dst_r[o0] = t0r + t2r;
                    dst_i[o0] = t0i + t2i;
                    dst_r[o1] = t1r + j3r;
                    dst_i[o1] = t1i + j3i;
                    dst_r[o2] = t0r - t2r;
                    dst_i[o2] = t0i - t2i;
                    dst_r[o3] = t1r - j3r;
                    dst_i[o3] = t1i - j3i;
                }
            }
        } else if (r == 3) {
            const double c1 = -0.5;
            const double s1 = sgn * 0.86602540378443864676372317075294;
            for (int k = 0; k < s; ++k) {
                double w1_i, w1_r, w2_i, w2_r;
                _sincos_d(ang_base * (double)k, &w1_i, &w1_r);
                w2_r = w1_r * w1_r - w1_i * w1_i;
                w2_i = 2.0 * w1_r * w1_i;
                for (int j = 0; j < q; ++j) {
                    int i0 = j * s + k;
                    int i1 = (j + q) * s + k;
                    int i2 = (j + 2 * q) * s + k;
                    double x0r = src_r[i0], x0i = src_i[i0];
                    double b1r = src_r[i1], b1i = src_i[i1];
                    double b2r = src_r[i2], b2i = src_i[i2];
                    double x1r = w1_r * b1r - w1_i * b1i;
                    double x1i = w1_r * b1i + w1_i * b1r;
                    double x2r = w2_r * b2r - w2_i * b2i;
                    double x2i = w2_r * b2i + w2_i * b2r;
                    double sr = x1r + x2r, si = x1i + x2i;
                    double dr = x1r - x2r, di = x1i - x2i;
                    double m1r = x0r + c1 * sr, m1i = x0i + c1 * si;
                    double m2r = -s1 * di, m2i = s1 * dr;
                    int o0 = (3 * j) * s + k;
                    int o1 = (3 * j + 1) * s + k;
                    int o2 = (3 * j + 2) * s + k;
                    dst_r[o0] = x0r + sr;
                    dst_i[o0] = x0i + si;
                    dst_r[o1] = m1r + m2r;
                    dst_i[o1] = m1i + m2i;
                    dst_r[o2] = m1r - m2r;
                    dst_i[o2] = m1i - m2i;
                }
            }
        } else { /* r == 5 */
            const double c1 = 0.30901699437494742410229341718282;
            const double c2 = -0.80901699437494742410229341718282;
            const double s1 = sgn * 0.95105651629515357211643933337938;
            const double s2 = sgn * 0.58778525229247312916870595463907;
            for (int k = 0; k < s; ++k) {
                double w1_i, w1_r, w2_i, w2_r, w3_i, w3_r, w4_i, w4_r;
                _sincos_d(ang_base * (double)k, &w1_i, &w1_r);
                w2_r = w1_r * w1_r - w1_i * w1_i;
                w2_i = 2.0 * w1_r * w1_i;
                w3_r = w2_r * w1_r - w2_i * w1_i;
                w3_i = w2_r * w1_i + w2_i * w1_r;
                w4_r = w2_r * w2_r - w2_i * w2_i;
                w4_i = 2.0 * w2_r * w2_i;
                for (int j = 0; j < q; ++j) {
                    int i0 = j * s + k;
                    int i1 = (j + q) * s + k;
                    int i2 = (j + 2 * q) * s + k;
                    int i3 = (j + 3 * q) * s + k;
                    int i4 = (j + 4 * q) * s + k;
                    double x0r = src_r[i0], x0i = src_i[i0];
                    double x1r = w1_r * src_r[i1] - w1_i * src_i[i1];
                    double x1i = w1_r * src_i[i1] + w1_i * src_r[i1];
                    double x2r = w2_r * src_r[i2] - w2_i * src_i[i2];
                    double x2i = w2_r * src_i[i2] + w2_i * src_r[i2];
                    double x3r = w3_r * src_r[i3] - w3_i * src_i[i3];
                    double x3i = w3_r * src_i[i3] + w3_i * src_r[i3];
                    double x4r = w4_r * src_r[i4] - w4_i * src_i[i4];
                    double x4i = w4_r * src_i[i4] + w4_i * src_r[i4];

                    double s14r = x1r + x4r, s14i = x1i + x4i;
                    double d14r = x1r - x4r, d14i = x1i - x4i;
                    double s23r = x2r + x3r, s23i = x2i + x3i;
                    double d23r = x2r - x3r, d23i = x2i - x3i;

                    int o0 = (5 * j) * s + k;
                    int o1 = (5 * j + 1) * s + k;
                    int o2 = (5 * j + 2) * s + k;
                    int o3 = (5 * j + 3) * s + k;
                    int o4 = (5 * j + 4) * s + k;

                    dst_r[o0] = x0r + s14r + s23r;
                    dst_i[o0] = x0i + s14i + s23i;

                    double a1r = x0r + c1 * s14r + c2 * s23r;
                    double a1i = x0i + c1 * s14i + c2 * s23i;
                    double b1r = -(s1 * d14i + s2 * d23i);
                    double b1i = (s1 * d14r + s2 * d23r);
                    dst_r[o1] = a1r + b1r;
                    dst_i[o1] = a1i + b1i;
                    dst_r[o4] = a1r - b1r;
                    dst_i[o4] = a1i - b1i;

                    double a2r = x0r + c2 * s14r + c1 * s23r;
                    double a2i = x0i + c2 * s14i + c1 * s23i;
                    double b2r = -(s2 * d14i - s1 * d23i);
                    double b2i = (s2 * d14r - s1 * d23r);
                    dst_r[o2] = a2r + b2r;
                    dst_i[o2] = a2i + b2i;
                    dst_r[o3] = a2r - b2r;
                    dst_i[o3] = a2i - b2i;
                }
            }
        }
        double *tr = src_r;
        src_r = dst_r;
        dst_r = tr;
        double *ti = src_i;
        src_i = dst_i;
        dst_i = ti;
        s *= r;
        m = q;
    }

    if (src_r != out_r) {
        memcpy(out_r, src_r, (size_t)n * sizeof(double));
        memcpy(out_i, src_i, (size_t)n * sizeof(double));
    }
}

int32_t test_fft_235_3d_c(int32_t n, const double *in_r, const double *in_i,
                          double *out_r,
                      double *out_i, int32_t sign) {
    if (!_is_5smooth_c(n))
        return -1;
    double *tr = (double *)malloc((size_t)n * sizeof(double));
    double *ti = (double *)malloc((size_t)n * sizeof(double));
    if (!tr || !ti) {
        free(tr);
        free(ti);
        return -2;
    }
    _fft_235_stockham(n, in_r, in_i, out_r, out_i, tr, ti, sign);
    free(tr);
    free(ti);
    return 0;
}

/* -------------------------------------------------------------------------
 * B. Adaptive 3D Octree Builder & Exact Carrier-Greengard-Rokhlin Lists 1-4
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t parent;
    int32_t level;
    int32_t ix, iy, iz;
    int32_t children[8];
    int32_t is_leaf;
    int32_t src_start, src_end;
    int32_t tgt_start, tgt_end;
    double cx, cy, cz, size;
} Box3D;

typedef struct {
    Box3D *boxes;
    int32_t n_boxes;
    int32_t max_level;
} Tree3D;

int32_t build_octree_3d_c(int32_t n_src, const double *sx, const double *sy,
                      const double *sz, int32_t n_tgt, const double *tx,
                      const double *ty, const double *tz, int32_t same_src_tgt,
                      double root_cx, double root_cy, double root_cz,
                      double root_size, int32_t ncrit, int32_t max_level,
                      int32_t *src_perm, int32_t *tgt_perm, int32_t *out_n_boxes,
                      int32_t *out_n_leaves, int32_t *out_max_level,
                      int64_t *out_tree_handle) {
    if (max_level < 0)
        max_level = 0;
    if (max_level > 20)
        max_level = 20;
    if (ncrit < 1)
        ncrit = 1;

    for (int32_t i = 0; i < n_src; ++i)
        src_perm[i] = i;
    if (!same_src_tgt) {
        for (int32_t i = 0; i < n_tgt; ++i)
            tgt_perm[i] = i;
    }

    int32_t cap = 1024;
    Box3D *boxes = (Box3D *)malloc((size_t)cap * sizeof(Box3D));
    int32_t *s_tmp =
        (int32_t *)malloc((size_t)(n_src > 0 ? n_src : 1) * sizeof(int32_t));
    int32_t *t_tmp =
        same_src_tgt
            ? NULL
            : (int32_t *)malloc((size_t)(n_tgt > 0 ? n_tgt : 1) * sizeof(int32_t));
    if (!boxes || !s_tmp || (!same_src_tgt && !t_tmp)) {
        free(boxes);
        free(s_tmp);
        free(t_tmp);
        return -1;
    }

    /* Root box 0 */
    boxes[0].parent = -1;
    boxes[0].level = 0;
    boxes[0].ix = 0;
    boxes[0].iy = 0;
    boxes[0].iz = 0;
    for (int c = 0; c < 8; ++c)
        boxes[0].children[c] = -1;
    boxes[0].is_leaf = 1;
    boxes[0].src_start = 0;
    boxes[0].src_end = n_src;
    boxes[0].tgt_start = 0;
    boxes[0].tgt_end = same_src_tgt ? n_src : n_tgt;
    boxes[0].cx = root_cx;
    boxes[0].cy = root_cy;
    boxes[0].cz = root_cz;
    boxes[0].size = root_size;

    int32_t n_boxes = 1;
    int32_t lvl_start = 0;
    int32_t lvl_end = 1;
    int32_t deepest = 0;

    for (int32_t lvl = 0; lvl < max_level && lvl_start < lvl_end; ++lvl) {
        int32_t next_start = n_boxes;
        for (int32_t b = lvl_start; b < lvl_end; ++b) {
            int32_t ns = boxes[b].src_end - boxes[b].src_start;
            int32_t nt = boxes[b].tgt_end - boxes[b].tgt_start;
            int32_t nmax = (ns > nt) ? ns : nt;
            if (nmax <= ncrit) {
                boxes[b].is_leaf = 1;
                continue;
            }
            boxes[b].is_leaf = 0;
            const double cx = boxes[b].cx;
            const double cy = boxes[b].cy;
            const double cz = boxes[b].cz;
            const double h_child = 0.5 * boxes[b].size;
            const double h_q = 0.25 * boxes[b].size;

            int32_t scnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int32_t tcnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const int32_t ss = boxes[b].src_start;
            const int32_t se = boxes[b].src_end;
            for (int32_t i = ss; i < se; ++i) {
                int32_t p = src_perm[i];
                int oct = (sx[p] >= cx ? 1 : 0) | (sy[p] >= cy ? 2 : 0) |
                          (sz[p] >= cz ? 4 : 0);
                scnt[oct]++;
            }
            int32_t soff[8], sptr[8];
            soff[0] = ss;
            for (int c = 1; c < 8; ++c)
                soff[c] = soff[c - 1] + scnt[c - 1];
            for (int c = 0; c < 8; ++c)
                sptr[c] = soff[c];
            for (int32_t i = ss; i < se; ++i) {
                int32_t p = src_perm[i];
                int oct = (sx[p] >= cx ? 1 : 0) | (sy[p] >= cy ? 2 : 0) |
                          (sz[p] >= cz ? 4 : 0);
                s_tmp[sptr[oct]++ - ss] = p;
            }
            memcpy(src_perm + ss, s_tmp, (size_t)ns * sizeof(int32_t));

            int32_t toff[8], tptr[8];
            if (same_src_tgt) {
                for (int c = 0; c < 8; ++c) {
                    tcnt[c] = scnt[c];
                    toff[c] = soff[c];
                }
            } else {
                const int32_t ts = boxes[b].tgt_start;
                const int32_t te = boxes[b].tgt_end;
                for (int32_t i = ts; i < te; ++i) {
                    int32_t p = tgt_perm[i];
                    int oct = (tx[p] >= cx ? 1 : 0) | (ty[p] >= cy ? 2 : 0) |
                              (tz[p] >= cz ? 4 : 0);
                    tcnt[oct]++;
                }
                toff[0] = ts;
                for (int c = 1; c < 8; ++c)
                    toff[c] = toff[c - 1] + tcnt[c - 1];
                for (int c = 0; c < 8; ++c)
                    tptr[c] = toff[c];
                for (int32_t i = ts; i < te; ++i) {
                    int32_t p = tgt_perm[i];
                    int oct = (tx[p] >= cx ? 1 : 0) | (ty[p] >= cy ? 2 : 0) |
                              (tz[p] >= cz ? 4 : 0);
                    t_tmp[tptr[oct]++ - ts] = p;
                }
                memcpy(tgt_perm + ts, t_tmp, (size_t)nt * sizeof(int32_t));
            }

            if (n_boxes + 8 > cap) {
                int32_t new_cap = cap * 2;
                Box3D *nb =
                    (Box3D *)realloc(boxes, (size_t)new_cap * sizeof(Box3D));
                if (!nb) {
                    free(boxes);
                    free(s_tmp);
                    free(t_tmp);
                    return -1;
                }
                boxes = nb;
                cap = new_cap;
            }

            const int32_t pix = boxes[b].ix;
            const int32_t piy = boxes[b].iy;
            const int32_t piz = boxes[b].iz;
            for (int c = 0; c < 8; ++c) {
                if (scnt[c] == 0 && tcnt[c] == 0) {
                    boxes[b].children[c] = -1;
                    continue;
                }
                int32_t cid = n_boxes++;
                boxes[b].children[c] = cid;
                int ox = c & 1;
                int oy = (c >> 1) & 1;
                int oz = (c >> 2) & 1;
                boxes[cid].parent = b;
                boxes[cid].level = lvl + 1;
                boxes[cid].ix = (pix << 1) | ox;
                boxes[cid].iy = (piy << 1) | oy;
                boxes[cid].iz = (piz << 1) | oz;
                for (int k = 0; k < 8; ++k)
                    boxes[cid].children[k] = -1;
                boxes[cid].is_leaf = 1;
                boxes[cid].src_start = soff[c];
                boxes[cid].src_end = soff[c] + scnt[c];
                boxes[cid].tgt_start = toff[c];
                boxes[cid].tgt_end = toff[c] + tcnt[c];
                boxes[cid].cx = cx + (ox ? h_q : -h_q);
                boxes[cid].cy = cy + (oy ? h_q : -h_q);
                boxes[cid].cz = cz + (oz ? h_q : -h_q);
                boxes[cid].size = h_child;
            }
        }
        if (n_boxes > next_start)
            deepest = lvl + 1;
        lvl_start = next_start;
        lvl_end = n_boxes;
    }

    free(s_tmp);
    free(t_tmp);

    if (same_src_tgt) {
        memcpy(tgt_perm, src_perm, (size_t)n_src * sizeof(int32_t));
    }

    int32_t n_leaves = 0;
    for (int32_t b = 0; b < n_boxes; ++b) {
        if (boxes[b].is_leaf)
            n_leaves++;
    }

    Tree3D *tree = (Tree3D *)malloc(sizeof(Tree3D));
    if (!tree) {
        free(boxes);
        return -1;
    }
    tree->boxes = boxes;
    tree->n_boxes = n_boxes;
    tree->max_level = deepest;

    *out_n_boxes = n_boxes;
    *out_n_leaves = n_leaves;
    *out_max_level = deepest;
    *out_tree_handle = (int64_t)(uintptr_t)tree;
    return 0;
}

void export_octree_3d_c(int64_t tree_handle, int32_t *parent, int32_t *level,
                        int32_t *ix, int32_t *iy, int32_t *iz, int32_t *children,
                        int32_t *is_leaf, int32_t *src_start, int32_t *src_end,
                        int32_t *tgt_start, int32_t *tgt_end, double *cx,
                        double *cy, double *cz, double *size) {
    Tree3D *tree = (Tree3D *)(uintptr_t)tree_handle;
    const int32_t n = tree->n_boxes;
    for (int32_t b = 0; b < n; ++b) {
        const Box3D *bx = &tree->boxes[b];
        parent[b] = bx->parent;
        level[b] = bx->level;
        ix[b] = bx->ix;
        iy[b] = bx->iy;
        iz[b] = bx->iz;
        for (int c = 0; c < 8; ++c)
            children[b * 8 + c] = bx->children[c];
        is_leaf[b] = bx->is_leaf;
        src_start[b] = bx->src_start;
        src_end[b] = bx->src_end;
        tgt_start[b] = bx->tgt_start;
        tgt_end[b] = bx->tgt_end;
        cx[b] = bx->cx;
        cy[b] = bx->cy;
        cz[b] = bx->cz;
        size[b] = bx->size;
    }
}

void free_octree_3d_c(int64_t tree_handle) {
    if (!tree_handle)
        return;
    Tree3D *tree = (Tree3D *)(uintptr_t)tree_handle;
    free(tree->boxes);
    free(tree);
}

/* Open-addressing hash table for (level, ix, iy, iz) -> box_id */
typedef struct {
    uint64_t key;
    int32_t val;
} HashSlot3D;

static inline uint64_t _pack_key_3d(int32_t lvl, int32_t ix, int32_t iy,
                                    int32_t iz) {
    /* 5 bits level (0..20) + 19 bits each for ix, iy, iz (0..524287) = 62 bits */
    return (((uint64_t)(lvl & 31)) << 57) | (((uint64_t)(ix & 0x7FFFF)) << 38) |
           (((uint64_t)(iy & 0x7FFFF)) << 19) | ((uint64_t)(iz & 0x7FFFF));
}

static inline uint64_t _hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

typedef struct {
    int32_t *l1_tgt, *l1_src;
    int32_t n1, cap1;
    int32_t *l2_tgt, *l2_src;
    int32_t n2, cap2;
    int32_t *l3_tgt, *l3_src;
    int32_t n3, cap3;
    int32_t *l4_tgt, *l4_src;
    int32_t n4, cap4;
} Lists3D;

static int _push_pair(int32_t **ta, int32_t **sa, int32_t *n, int32_t *cap,
                      int32_t t, int32_t s) {
    if (*n >= *cap) {
        int32_t nc = (*cap > 0) ? (*cap * 2) : 1024;
        int32_t *nt = (int32_t *)realloc(*ta, (size_t)nc * sizeof(int32_t));
        int32_t *ns = (int32_t *)realloc(*sa, (size_t)nc * sizeof(int32_t));
        if (!nt || !ns) {
            if (nt)
                *ta = nt;
            if (ns)
                *sa = ns;
            return -1;
        }
        *ta = nt;
        *sa = ns;
        *cap = nc;
    }
    (*ta)[*n] = t;
    (*sa)[*n] = s;
    (*n)++;
    return 0;
}

static inline int _boxes_touch_3d(const Box3D *a, const Box3D *b) {
    const double tol = 0.5 * (a->size + b->size) + 1e-12 * (a->size + b->size);
    return (fabs(a->cx - b->cx) <= tol) && (fabs(a->cy - b->cy) <= tol) &&
           (fabs(a->cz - b->cz) <= tol);
}

static int _descend_l1_l3_3d(const Box3D *boxes, int32_t t_leaf, int32_t s_box,
                             Lists3D *L) {
    const Box3D *bt = &boxes[t_leaf];
    const Box3D *bs = &boxes[s_box];
    if (bs->src_end <= bs->src_start)
        return 0;
    if (!_boxes_touch_3d(bt, bs)) {
        return _push_pair(&L->l3_tgt, &L->l3_src, &L->n3, &L->cap3, t_leaf, s_box);
    }
    if (bs->is_leaf) {
        return _push_pair(&L->l1_tgt, &L->l1_src, &L->n1, &L->cap1, t_leaf, s_box);
    }
    for (int c = 0; c < 8; ++c) {
        int32_t ch = bs->children[c];
        if (ch >= 0) {
            if (_descend_l1_l3_3d(boxes, t_leaf, ch, L) != 0)
                return -1;
        }
    }
    return 0;
}

static int _descend_l4_3d(const Box3D *boxes, int32_t t_box, int32_t s_leaf,
                          Lists3D *L) {
    const Box3D *bt = &boxes[t_box];
    const Box3D *bs = &boxes[s_leaf];
    if (bt->tgt_end <= bt->tgt_start)
        return 0;
    if (!_boxes_touch_3d(bt, bs)) {
        return _push_pair(&L->l4_tgt, &L->l4_src, &L->n4, &L->cap4, t_box, s_leaf);
    }
    if (bt->is_leaf) {
        return _push_pair(&L->l1_tgt, &L->l1_src, &L->n1, &L->cap1, t_box, s_leaf);
    }
    for (int c = 0; c < 8; ++c) {
        int32_t ch = bt->children[c];
        if (ch >= 0) {
            if (_descend_l4_3d(boxes, ch, s_leaf, L) != 0)
                return -1;
        }
    }
    return 0;
}

int32_t build_lists_3d_c(int64_t tree_handle, int64_t *out_lists_handle) {
    Tree3D *tree = (Tree3D *)(uintptr_t)tree_handle;
    const Box3D *boxes = tree->boxes;
    const int32_t n = tree->n_boxes;

    /* Build hash map */
    size_t hcap = 16;
    while (hcap < (size_t)n * 3)
        hcap <<= 1;
    HashSlot3D *htab = (HashSlot3D *)malloc(hcap * sizeof(HashSlot3D));
    if (!htab)
        return -1;
    for (size_t i = 0; i < hcap; ++i)
        htab[i].val = -1;
    const size_t hmask = hcap - 1;
    for (int32_t b = 0; b < n; ++b) {
        uint64_t k =
            _pack_key_3d(boxes[b].level, boxes[b].ix, boxes[b].iy, boxes[b].iz);
        size_t slot = (size_t)_hash_u64(k) & hmask;
        while (htab[slot].val >= 0)
            slot = (slot + 1) & hmask;
        htab[slot].key = k;
        htab[slot].val = b;
    }

    Lists3D *L = (Lists3D *)calloc(1, sizeof(Lists3D));
    if (!L) {
        free(htab);
        return -1;
    }

/* Helper lambda-style lookup */
#define LOOKUP_BOX(lvl_, ix_, iy_, iz_, out_id_)                                   \
    do {                                                                           \
        int32_t _lim = (1 << (lvl_));                                              \
        if ((ix_) < 0 || (iy_) < 0 || (iz_) < 0 || (ix_) >= _lim ||                \
            (iy_) >= _lim || (iz_) >= _lim) {                                      \
            (out_id_) = -1;                                                        \
        } else {                                                                   \
            uint64_t _kk = _pack_key_3d((lvl_), (ix_), (iy_), (iz_));              \
            size_t _sl = (size_t)_hash_u64(_kk) & hmask;                           \
            int32_t _res = -1;                                                     \
            while (htab[_sl].val >= 0) {                                           \
                if (htab[_sl].key == _kk) {                                        \
                    _res = htab[_sl].val;                                          \
                    break;                                                         \
                }                                                                  \
                _sl = (_sl + 1) & hmask;                                           \
            }                                                                      \
            (out_id_) = _res;                                                      \
        }                                                                          \
    } while (0)

    for (int32_t b = 0; b < n; ++b) {
        const Box3D *bx = &boxes[b];
        const int32_t has_tgt = (bx->tgt_end > bx->tgt_start);
        const int32_t has_src = (bx->src_end > bx->src_start);
        const int32_t lvl = bx->level;

        /* List 2: non-colleague children of parent's colleagues */
        if (has_tgt && lvl >= 2) {
            const Box3D *par = &boxes[bx->parent];
            const int32_t plvl = par->level;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int32_t pcol = -1;
                        LOOKUP_BOX(plvl, par->ix + dx, par->iy + dy, par->iz + dz,
                                   pcol);
                        if (pcol < 0 || boxes[pcol].is_leaf)
                            continue;
                        for (int c = 0; c < 8; ++c) {
                            int32_t s = boxes[pcol].children[c];
                            if (s < 0 || boxes[s].src_end <= boxes[s].src_start)
                                continue;
                            int32_t ddx = abs(boxes[s].ix - bx->ix);
                            int32_t ddy = abs(boxes[s].iy - bx->iy);
                            int32_t ddz = abs(boxes[s].iz - bx->iz);
                            if (ddx > 1 || ddy > 1 || ddz > 1) {
                                if (_push_pair(&L->l2_tgt, &L->l2_src, &L->n2,
                                               &L->cap2, b, s) != 0)
                                    goto fail;
                            }
                        }
                    }
                }
            }
        }

        /* For target leaves: colleagues -> List 1 (if leaf) or descend for List 1 &
         * List 3 */
        if (bx->is_leaf && has_tgt) {
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int32_t col = -1;
                        LOOKUP_BOX(lvl, bx->ix + dx, bx->iy + dy, bx->iz + dz, col);
                        if (col < 0 || boxes[col].src_end <= boxes[col].src_start)
                            continue;
                        if (boxes[col].is_leaf) {
                            if (_push_pair(&L->l1_tgt, &L->l1_src, &L->n1, &L->cap1,
                                           b, col) != 0)
                                goto fail;
                        } else {
                            for (int c = 0; c < 8; ++c) {
                                int32_t ch = boxes[col].children[c];
                                if (ch >= 0) {
                                    if (_descend_l1_l3_3d(boxes, b, ch, L) != 0)
                                        goto fail;
                                }
                            }
                        }
                    }
                }
            }
        }

        /* For source leaves: non-leaf colleagues -> descend for List 4 (and List 1
         * for touching descendant leaves) */
        if (bx->is_leaf && has_src) {
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0)
                            continue;
                        int32_t col = -1;
                        LOOKUP_BOX(lvl, bx->ix + dx, bx->iy + dy, bx->iz + dz, col);
                        if (col < 0 || boxes[col].is_leaf ||
                            boxes[col].tgt_end <= boxes[col].tgt_start)
                            continue;
                        for (int c = 0; c < 8; ++c) {
                            int32_t ch = boxes[col].children[c];
                            if (ch >= 0) {
                                if (_descend_l4_3d(boxes, ch, b, L) != 0)
                                    goto fail;
                            }
                        }
                    }
                }
            }
        }
    }

#undef LOOKUP_BOX
    free(htab);
    *out_lists_handle = (int64_t)(uintptr_t)L;
    return 0;

fail:
    free(htab);
    free(L->l1_tgt);
    free(L->l1_src);
    free(L->l2_tgt);
    free(L->l2_src);
    free(L->l3_tgt);
    free(L->l3_src);
    free(L->l4_tgt);
    free(L->l4_src);
    free(L);
    return -1;
}

void get_list_counts_3d_c(int64_t lists_handle, int32_t *n1, int32_t *n2,
                          int32_t *n3,
                          int32_t *n4) {
    Lists3D *L = (Lists3D *)(uintptr_t)lists_handle;
    *n1 = L->n1;
    *n2 = L->n2;
    *n3 = L->n3;
    *n4 = L->n4;
}

void export_lists_3d_c(int64_t lists_handle, int32_t *l1_tgt, int32_t *l1_src,
                       int32_t *l2_tgt, int32_t *l2_src, int32_t *l3_tgt,
                       int32_t *l3_src, int32_t *l4_tgt, int32_t *l4_src) {
    Lists3D *L = (Lists3D *)(uintptr_t)lists_handle;
    if (L->n1 > 0) {
        memcpy(l1_tgt, L->l1_tgt, (size_t)L->n1 * sizeof(int32_t));
        memcpy(l1_src, L->l1_src, (size_t)L->n1 * sizeof(int32_t));
    }
    if (L->n2 > 0) {
        memcpy(l2_tgt, L->l2_tgt, (size_t)L->n2 * sizeof(int32_t));
        memcpy(l2_src, L->l2_src, (size_t)L->n2 * sizeof(int32_t));
    }
    if (L->n3 > 0) {
        memcpy(l3_tgt, L->l3_tgt, (size_t)L->n3 * sizeof(int32_t));
        memcpy(l3_src, L->l3_src, (size_t)L->n3 * sizeof(int32_t));
    }
    if (L->n4 > 0) {
        memcpy(l4_tgt, L->l4_tgt, (size_t)L->n4 * sizeof(int32_t));
        memcpy(l4_src, L->l4_src, (size_t)L->n4 * sizeof(int32_t));
    }
}

void free_lists_3d_c(int64_t lists_handle) {
    if (!lists_handle)
        return;
    Lists3D *L = (Lists3D *)(uintptr_t)lists_handle;
    free(L->l1_tgt);
    free(L->l1_src);
    free(L->l2_tgt);
    free(L->l2_src);
    free(L->l3_tgt);
    free(L->l3_src);
    free(L->l4_tgt);
    free(L->l4_src);
    free(L);
}

/* -------------------------------------------------------------------------
 * C. Fast 3D Helmholtz P2P (List 1) & Direct Reference Kernel
 *    Raw kernel: K(x, y) = exp(i k r) / r, r = |x - y|
 *    Dipole: p . grad_y K = (exp(ikr) / r^3) (1 - i k r) (r_vec . p)
 * ------------------------------------------------------------------------- */

static inline void _p2p_pair_accumulate(
    double dx, double dy, double dz, double r2, double kr, double ki, int is_real_k,
    int has_chg, double qr, double qi, int has_dip, double pxr, double pxi,
    double pyr, double pyi, double pzr, double pzi, int pg, double *pr, double *pi,
    double *gxr, double *gxi, double *gyr, double *gyi, double *gzr, double *gzi) {
    const double r = sqrt(r2);
    const double inv_r = 1.0 / r;
    const double inv_r2 = 1.0 / r2;
    double sr, cr;
    _sincos_d(kr * r, &sr, &cr);
    double damp = is_real_k ? inv_r : (exp(-ki * r) * inv_r);
    /* e^{ikr} / r = damp * (cr + i sr) */
    const double er = damp * cr;
    const double ei = damp * sr;

    if (has_chg) {
        *pr += er * qr - ei * qi;
        *pi += er * qi + ei * qr;
        if (pg == 2) {
            /* grad_x (e^{ikr}/r) = (e^{ikr}/r^3) * (i k r - 1) * r_vec
             * i*k*r - 1 = (-ki*r - 1) + i*(kr*r) */
            const double ar = (-ki * r - 1.0) * inv_r2;
            const double ai = (kr * r) * inv_r2;
            const double fr = er * ar - ei * ai;
            const double fi = er * ai + ei * ar;
            const double fqr = fr * qr - fi * qi;
            const double fqi = fr * qi + fi * qr;
            *gxr += fqr * dx;
            *gxi += fqi * dx;
            *gyr += fqr * dy;
            *gyi += fqi * dy;
            *gzr += fqr * dz;
            *gzi += fqi * dz;
        }
    }
    if (has_dip) {
        /* f(r) = (e^{ikr}/r^3) * (1 - i k r) = (e^{ikr}/r) * ((1 + ki*r) -
         * i*(kr*r)) / r^2 */
        const double br = (1.0 + ki * r) * inv_r2;
        const double bi = (-kr * r) * inv_r2;
        const double fr = er * br - ei * bi;
        const double fi = er * bi + ei * br;
        const double rdp_r = dx * pxr + dy * pyr + dz * pzr;
        const double rdp_i = dx * pxi + dy * pyi + dz * pzi;
        *pr += fr * rdp_r - fi * rdp_i;
        *pi += fr * rdp_i + fi * rdp_r;
        if (pg == 2) {
            /* grad_x u_d = f(r) * p + (f'(r)/r) * (r.p) * r
             * f'(r)/r = (e^{ikr}/r^5) * ((k r)^2 - 3(1 - i k r))
             * (k r)^2 = (kr^2 - ki^2)*r^2 + i*(2*kr*ki*r^2) */
            const double inv_r4 = inv_r2 * inv_r2;
            const double kr2_r = (kr * kr - ki * ki) * r2 - 3.0 * (1.0 + ki * r);
            const double kr2_i = (2.0 * kr * ki) * r2 + 3.0 * (kr * r);
            const double dr_ = (er * kr2_r - ei * kr2_i) * inv_r4;
            const double di_ = (er * kr2_i + ei * kr2_r) * inv_r4;
            const double cr_ = dr_ * rdp_r - di_ * rdp_i;
            const double ci_ = dr_ * rdp_i + di_ * rdp_r;
            *gxr += (fr * pxr - fi * pxi) + cr_ * dx;
            *gxi += (fr * pxi + fi * pxr) + ci_ * dx;
            *gyr += (fr * pyr - fi * pyi) + cr_ * dy;
            *gyi += (fr * pyi + fi * pyr) + ci_ * dy;
            *gzr += (fr * pzr - fi * pzi) + cr_ * dz;
            *gzi += (fr * pzi + fi * pzr) + ci_ * dz;
        }
    }
}

void eval_p2p_list1_3d_c(
    int32_t n_tgt_leaves, const int32_t *tgt_leaf_ids, const int32_t *l1_ptr,
    const int32_t *l1_src_boxes, const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end, const double *sx,
    const double *sy, const double *sz, const double *tx, const double *ty,
    const double *tz, int32_t has_chg, const double *cr, const double *ci,
    int32_t has_dip,
    const double *pxr, const double *pxi, const double *pyr, const double *pyi,
    const double *pzr, const double *pzi, double kr, double ki, int32_t same_src_tgt,
    int32_t pg, int32_t num_threads, double *pot_r, double *pot_i, double *gx_r,
    double *gx_i, double *gy_r, double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);
    const int fast_chg_p1 = (has_chg && !has_dip && pg == 1 && is_real_k);

#pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
    for (int32_t li = 0; li < n_tgt_leaves; ++li) {
        const int32_t tb = tgt_leaf_ids[li];
        const int32_t ts = tgt_start[tb];
        const int32_t te = tgt_end[tb];
        const int32_t p0 = l1_ptr[li];
        const int32_t p1 = l1_ptr[li + 1];
        if (ts >= te || p0 >= p1)
            continue;

        if (fast_chg_p1) {
            for (int32_t i = ts; i < te; ++i) {
                const double x = tx[i], y = ty[i], z = tz[i];
                double acc_r = 0.0, acc_i = 0.0;
                for (int32_t k = p0; k < p1; ++k) {
                    const int32_t sb = l1_src_boxes[k];
                    const int32_t ss = src_start[sb];
                    const int32_t se = src_end[sb];
                    if (same_src_tgt && sb == tb) {
                        for (int32_t j = ss; j < i; ++j) {
                            const double dx = x - sx[j];
                            const double dy = y - sy[j];
                            const double dz = z - sz[j];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 == 0.0)
                                continue;
                            const double r = sqrt(r2);
                            const double inv_r = 1.0 / r;
                            double s_, c_;
                            _sincos_d(kr * r, &s_, &c_);
                            const double er = c_ * inv_r;
                            const double ei = s_ * inv_r;
                            acc_r += er * cr[j] - ei * ci[j];
                            acc_i += er * ci[j] + ei * cr[j];
                        }
                        for (int32_t j = i + 1; j < se; ++j) {
                            const double dx = x - sx[j];
                            const double dy = y - sy[j];
                            const double dz = z - sz[j];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 == 0.0)
                                continue;
                            const double r = sqrt(r2);
                            const double inv_r = 1.0 / r;
                            double s_, c_;
                            _sincos_d(kr * r, &s_, &c_);
                            const double er = c_ * inv_r;
                            const double ei = s_ * inv_r;
                            acc_r += er * cr[j] - ei * ci[j];
                            acc_i += er * ci[j] + ei * cr[j];
                        }
                    } else {
                        for (int32_t j = ss; j < se; ++j) {
                            const double dx = x - sx[j];
                            const double dy = y - sy[j];
                            const double dz = z - sz[j];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 == 0.0)
                                continue;
                            const double r = sqrt(r2);
                            const double inv_r = 1.0 / r;
                            double s_, c_;
                            _sincos_d(kr * r, &s_, &c_);
                            const double er = c_ * inv_r;
                            const double ei = s_ * inv_r;
                            acc_r += er * cr[j] - ei * ci[j];
                            acc_i += er * ci[j] + ei * cr[j];
                        }
                    }
                }
                pot_r[i] += acc_r;
                pot_i[i] += acc_i;
            }
        } else {
            for (int32_t i = ts; i < te; ++i) {
                const double x = tx[i], y = ty[i], z = tz[i];
                double pr = 0.0, pi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0,
                       gzi = 0.0;
                for (int32_t k = p0; k < p1; ++k) {
                    const int32_t sb = l1_src_boxes[k];
                    const int32_t ss = src_start[sb];
                    const int32_t se = src_end[sb];
                    for (int32_t j = ss; j < se; ++j) {
                        if (same_src_tgt && sb == tb && j == i)
                            continue;
                        const double dx = x - sx[j];
                        const double dy = y - sy[j];
                        const double dz = z - sz[j];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 == 0.0)
                            continue;
                        _p2p_pair_accumulate(
                            dx, dy, dz, r2, kr, ki, is_real_k, has_chg,
                            has_chg ? cr[j] : 0.0, has_chg ? ci[j] : 0.0, has_dip,
                            has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                            has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                            has_dip ? pzr[j] : 0.0, has_dip ? pzi[j] : 0.0, pg, &pr,
                            &pi, &gxr, &gxi, &gyr, &gyi, &gzr, &gzi);
                    }
                }
                pot_r[i] += pr;
                pot_i[i] += pi;
                if (pg == 2) {
                    gx_r[i] += gxr;
                    gx_i[i] += gxi;
                    gy_r[i] += gyr;
                    gy_i[i] += gyi;
                    gz_r[i] += gzr;
                    gz_i[i] += gzi;
                }
            }
        }
    }
}

void eval_direct_3d_c(int32_t n_src, const double *sx, const double *sy,
                      const double *sz, int32_t n_tgt, const double *tx,
                      const double *ty, const double *tz, int32_t has_self_skip,
                      const int32_t *self_skip, int32_t has_chg, const double *cr,
                      const double *ci, int32_t has_dip,
                      const double *pxr, const double *pxi, const double *pyr,
                      const double *pyi, const double *pzr, const double *pzi,
                      double kr, double ki, int32_t pg, int32_t num_threads,
                      double *pot_r,
                      double *pot_i, double *gx_r, double *gx_i, double *gy_r,
                      double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);
    const int fast_chg_p1 = (has_chg && !has_dip && pg == 1 && is_real_k);

#pragma omp parallel for schedule(static) num_threads(nt)
    for (int32_t i = 0; i < n_tgt; ++i) {
        const double x = tx[i], y = ty[i], z = tz[i];
        const int32_t skip = has_self_skip ? self_skip[i] : -1;
        if (fast_chg_p1) {
            double acc_r = 0.0, acc_i = 0.0;
            for (int32_t j = 0; j < n_src; ++j) {
                if (j == skip)
                    continue;
                const double dx = x - sx[j];
                const double dy = y - sy[j];
                const double dz = z - sz[j];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 == 0.0)
                    continue;
                const double r = sqrt(r2);
                const double inv_r = 1.0 / r;
                double s_, c_;
                _sincos_d(kr * r, &s_, &c_);
                const double er = c_ * inv_r;
                const double ei = s_ * inv_r;
                acc_r += er * cr[j] - ei * ci[j];
                acc_i += er * ci[j] + ei * cr[j];
            }
            pot_r[i] = acc_r;
            pot_i[i] = acc_i;
        } else {
            double pr = 0.0, pi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
            for (int32_t j = 0; j < n_src; ++j) {
                if (j == skip)
                    continue;
                const double dx = x - sx[j];
                const double dy = y - sy[j];
                const double dz = z - sz[j];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 == 0.0)
                    continue;
                _p2p_pair_accumulate(dx, dy, dz, r2, kr, ki, is_real_k, has_chg,
                                     has_chg ? cr[j] : 0.0, has_chg ? ci[j] : 0.0,
                                     has_dip, has_dip ? pxr[j] : 0.0,
                                     has_dip ? pxi[j] : 0.0, has_dip ? pyr[j] : 0.0,
                                     has_dip ? pyi[j] : 0.0, has_dip ? pzr[j] : 0.0,
                                     has_dip ? pzi[j] : 0.0, pg, &pr, &pi, &gxr,
                                     &gxi, &gyr, &gyi, &gzr, &gzi);
            }
            pot_r[i] = pr;
            pot_i[i] = pi;
            if (pg == 2) {
                gx_r[i] = gxr;
                gx_i[i] = gxi;
                gy_r[i] = gyr;
                gy_i[i] = gyi;
                gz_r[i] = gzr;
                gz_i[i] = gzi;
            }
        }
    }
}
/* -------------------------------------------------------------------------
 * D. Low-Frequency Scaled Spherical Harmonics (P2M, L2P, List 3, List 4)
 *    Mode indexing: idx(n, m) = n * n + n + m, 0 <= n <= p, -n <= m <= n
 *    Total modes: (p + 1) * (p + 1)
 * ------------------------------------------------------------------------- */

static inline int _sh_idx(int n, int m) { return n * n + n + m; }

static void _eval_schmidt_pnm(int p, double u, double *P) {
    /* P[n * (p + 1) + m] = tilde_P_n^m(u) for 0 <= m <= n <= p (no CS phase) */
    const int ld = p + 1;
    const double s2 = 1.0 - u * u;
    const double s = (s2 > 0.0) ? sqrt(s2) : 0.0;
    P[0] = 1.0;
    for (int m = 1; m <= p; ++m) {
        double fac = sqrt((double)(2 * m - 1) / (double)(2 * m));
        P[m * ld + m] = fac * s * P[(m - 1) * ld + (m - 1)];
    }
    for (int m = 0; m < p; ++m) {
        P[(m + 1) * ld + m] = sqrt((double)(2 * m + 1)) * u * P[m * ld + m];
        for (int n = m + 2; n <= p; ++n) {
            double denom = sqrt((double)(n * n - m * m));
            double c1 = (double)(2 * n - 1) / denom;
            double c2 = sqrt((double)((n - 1) * (n - 1) - m * m)) / denom;
            P[n * ld + m] = c1 * u * P[(n - 1) * ld + m] - c2 * P[(n - 2) * ld + m];
        }
    }
}

static void _eval_scaled_jn_hat(int p, double zr, double zi, double *jr,
                                double *ji) {
    /* j_hat_n(z) = (2n+1)!! j_n(z) / z^n, accurate for all complex z including z ->
     * 0 */
    const double zabs = hypot(zr, zi);
    const double z2r = zr * zr - zi * zi;
    const double z2i = 2.0 * zr * zi;

    if (zabs < 0.5) {
        for (int n = 0; n <= p; ++n) {
            double tr = 1.0, ti = 0.0;
            double ar = 1.0, ai = 0.0;
            for (int r = 1; r <= 32; ++r) {
                double inv_d = -0.5 / (double)(r * (2 * n + 2 * r + 1));
                double ntr = (tr * z2r - ti * z2i) * inv_d;
                double nti = (tr * z2i + ti * z2r) * inv_d;
                tr = ntr;
                ti = nti;
                ar += tr;
                ai += ti;
                if (fabs(tr) + fabs(ti) < 1e-16 * (fabs(ar) + fabs(ai)))
                    break;
            }
            jr[n] = ar;
            ji[n] = ai;
        }
        return;
    }

    int m_top = p + 25;
    int z_top = (int)ceil(zabs) + 30;
    if (z_top > m_top)
        m_top = z_top;

    /* Backward ratio recurrence: r_n = 1 / (1 - z^2 / ((2n+3)(2n+5)) * r_{n+1}) */
    double rr = 1.0, ri = 0.0;
    /* Store ratios in jr[1..p], ji[1..p] temporarily */
    for (int n = m_top; n >= 0; --n) {
        double sc = 1.0 / (double)((2 * n + 3) * (2 * n + 5));
        double prod_r = (z2r * rr - z2i * ri) * sc;
        double prod_i = (z2r * ri + z2i * rr) * sc;
        double dr = 1.0 - prod_r;
        double di = -prod_i;
        double inv_d2 = 1.0 / (dr * dr + di * di);
        rr = dr * inv_d2;
        ri = -di * inv_d2;
        if (n < p) {
            jr[n + 1] = rr;
            ji[n + 1] = ri;
        }
    }

    /* j_hat_0(z) = sin(z) / z = (sin(zr)cosh(zi) + i cos(zr)sinh(zi)) / (zr + i zi)
     */
    double sin_zr, cos_zr;
    _sincos_d(zr, &sin_zr, &cos_zr);
    double num_r, num_i;
    if (zi == 0.0) {
        num_r = sin_zr;
        num_i = 0.0;
    } else {
        num_r = sin_zr * cosh(zi);
        num_i = cos_zr * sinh(zi);
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    jr[0] = (num_r * zr + num_i * zi) * inv_z2;
    ji[0] = (num_i * zr - num_r * zi) * inv_z2;

    for (int n = 0; n < p; ++n) {
        double cr = jr[n], ci = ji[n];
        double r_r = jr[n + 1], r_i = ji[n + 1];
        jr[n + 1] = cr * r_r - ci * r_i;
        ji[n + 1] = cr * r_i + ci * r_r;
    }
}

static void _eval_scaled_hn(int p, double r, double kr, double ki, double s,
                            double *hr, double *hi) {
    /* H_n(kr; s) = i k (k s)^n / (2n-1)!! * h_n^(1)(kr) */
    const double inv_r = 1.0 / r;
    double sr, cr;
    _sincos_d(kr * r, &sr, &cr);
    double damp = (ki == 0.0) ? inv_r : (exp(-ki * r) * inv_r);
    hr[0] = damp * cr;
    hi[0] = damp * sr;
    if (p == 0)
        return;

    const double sr_rat = s * inv_r;
    /* 1 - i k r = (1 + ki*r) - i*(kr*r) */
    const double f1r = sr_rat * (1.0 + ki * r);
    const double f1i = sr_rat * (-kr * r);
    hr[1] = f1r * hr[0] - f1i * hi[0];
    hi[1] = f1r * hi[0] + f1i * hr[0];

    const double ks2r = (kr * kr - ki * ki) * s * s;
    const double ks2i = (2.0 * kr * ki) * s * s;
    for (int n = 2; n <= p; ++n) {
        const double sc = 1.0 / (double)((2 * n - 1) * (2 * n - 3));
        const double tr = (ks2r * hr[n - 2] - ks2i * hi[n - 2]) * sc;
        const double ti = (ks2r * hi[n - 2] + ks2i * hr[n - 2]) * sc;
        hr[n] = sr_rat * hr[n - 1] - tr;
        hi[n] = sr_rat * hi[n - 1] - ti;
    }
}

/* Evaluate Psi_tilde_n^m(dx, dy, dz; s) = (r/s)^n j_hat_n(kr) tilde_Y_n^m(r_hat)
 * into out_r, out_i of size (p+1)^2 */
static void _eval_psi_tilde_point(int p, double dx, double dy, double dz, double kr,
                                  double ki, double s, double *P_buf,
                                  double *jr_buf, double *ji_buf, double *cm_buf,
                                  double *sm_buf, double *out_r, double *out_i) {
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double u = (r > 0.0) ? (dz / r) : 1.0;
    const double rho = hypot(dx, dy);
    const double cphi = (rho > 0.0) ? (dx / rho) : 1.0;
    const double sphi = (rho > 0.0) ? (dy / rho) : 0.0;

    cm_buf[0] = 1.0;
    sm_buf[0] = 0.0;
    for (int m = 1; m <= p; ++m) {
        cm_buf[m] = cm_buf[m - 1] * cphi - sm_buf[m - 1] * sphi;
        sm_buf[m] = sm_buf[m - 1] * cphi + cm_buf[m - 1] * sphi;
    }

    _eval_schmidt_pnm(p, u, P_buf);
    _eval_scaled_jn_hat(p, kr * r, ki * r, jr_buf, ji_buf);

    const int ld = p + 1;
    const double inv_s = 1.0 / s;
    double rp = 1.0;
    for (int n = 0; n <= p; ++n) {
        const double fr = rp * jr_buf[n];
        const double fi = rp * ji_buf[n];
        const int base = n * n + n;
        const double p0 = P_buf[n * ld];
        out_r[base] = fr * p0;
        out_i[base] = fi * p0;
        for (int m = 1; m <= n; ++m) {
            const double pm = P_buf[n * ld + m];
            const double ar = fr * pm;
            const double ai = fi * pm;
            const double cm = cm_buf[m];
            const double sm = sm_buf[m];
            /* +m: (ar + i ai)(cm + i sm) */
            out_r[base + m] = ar * cm - ai * sm;
            out_i[base + m] = ar * sm + ai * cm;
            /* -m: (ar + i ai)(cm - i sm) */
            out_r[base - m] = ar * cm + ai * sm;
            out_i[base - m] = ai * cm - ar * sm;
        }
        rp *= r * inv_s;
    }
}

static void _eval_phi_tilde_point(int p, double dx, double dy, double dz, double kr,
                                  double ki, double s, double *P_buf,
                                  double *hr_buf, double *hi_buf, double *cm_buf,
                                  double *sm_buf, double *out_r, double *out_i) {
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double u = dz / r;
    const double rho = hypot(dx, dy);
    const double cphi = (rho > 0.0) ? (dx / rho) : 1.0;
    const double sphi = (rho > 0.0) ? (dy / rho) : 0.0;

    cm_buf[0] = 1.0;
    sm_buf[0] = 0.0;
    for (int m = 1; m <= p; ++m) {
        cm_buf[m] = cm_buf[m - 1] * cphi - sm_buf[m - 1] * sphi;
        sm_buf[m] = sm_buf[m - 1] * cphi + cm_buf[m - 1] * sphi;
    }

    _eval_schmidt_pnm(p, u, P_buf);
    _eval_scaled_hn(p, r, kr, ki, s, hr_buf, hi_buf);

    const int ld = p + 1;
    for (int n = 0; n <= p; ++n) {
        const double fr = hr_buf[n];
        const double fi = hi_buf[n];
        const int base = n * n + n;
        const double p0 = P_buf[n * ld];
        out_r[base] = fr * p0;
        out_i[base] = fi * p0;
        for (int m = 1; m <= n; ++m) {
            const double pm = P_buf[n * ld + m];
            const double ar = fr * pm;
            const double ai = fi * pm;
            const double cm = cm_buf[m];
            const double sm = sm_buf[m];
            out_r[base + m] = ar * cm - ai * sm;
            out_i[base + m] = ar * sm + ai * cm;
            out_r[base - m] = ar * cm + ai * sm;
            out_i[base - m] = ai * cm - ar * sm;
        }
    }
}

/* Exact singularity-free modal derivative of Psi_tilde (kind=0) or Phi_tilde
 * (kind=1): Given moments A(n, m) for n <= p+1 (in Psi/Phi basis, NOT flipped),
 * compute (Dx A, Dy A, Dz A) at (n, m) for n <= p. */
static void _apply_modal_deriv(int p, int kind, double kr, double ki, double s,
                               const double *ar, const double *ai, double *dxr,
                               double *dxi, double *dyr, double *dyi, double *dzr,
                               double *dzi) {
    const double inv_s = 1.0 / s;
    const double ks2r = (kr * kr - ki * ki) * s * s;
    const double ks2i = (2.0 * kr * ki) * s * s;

    for (int n = 0; n <= p; ++n) {
        double cdn_r, cdn_i, cup_r, cup_i;
        if (kind == 0) {
            /* Psi_tilde */
            cdn_r = inv_s;
            cdn_i = 0.0;
            double sc = inv_s / (double)((2 * n + 1) * (2 * n + 3));
            cup_r = ks2r * sc;
            cup_i = ks2i * sc;
        } else {
            /* Phi_tilde */
            if (n >= 1) {
                double sc = inv_s / (double)((2 * n - 1) * (2 * n + 1));
                cdn_r = ks2r * sc;
                cdn_i = ks2i * sc;
            } else {
                cdn_r = 0.0;
                cdn_i = 0.0;
            }
            cup_r = inv_s;
            cup_i = 0.0;
        }

        for (int m = -n; m <= n; ++m) {
            const int idx = _sh_idx(n, m);

            /* dz */
            double zr = 0.0, zi = 0.0;
            if (n >= 1 && abs(m) <= n - 1) {
                double w = sqrt((double)(n * n - m * m));
                int id_dn = _sh_idx(n - 1, m);
                zr += w * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn]);
                zi += w * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn]);
            }
            {
                double w = sqrt((double)((n + 1) * (n + 1) - m * m));
                int id_up = _sh_idx(n + 1, m);
                zr -= w * (cup_r * ar[id_up] - cup_i * ai[id_up]);
                zi -= w * (cup_r * ai[id_up] + cup_i * ar[id_up]);
            }
            dzr[idx] = zr;
            dzi[idx] = zi;

            /* d_plus = dx + i dy (shifts m -> m + 1) */
            double a_dn, a_up;
            if (m >= 0) {
                int v = (n - m - 1) * (n - m);
                a_dn = (v > 0) ? -sqrt((double)v) : 0.0;
                a_up = sqrt((double)((n + m + 1) * (n + m + 2)));
            } else {
                int mm = -m;
                a_dn = sqrt((double)((n + mm - 1) * (n + mm)));
                a_up = -sqrt((double)((n - mm + 1) * (n - mm + 2)));
            }
            double dpr = 0.0, dpi = 0.0;
            if (n >= 1 && abs(m + 1) <= n - 1 && a_dn != 0.0) {
                int id_dn = _sh_idx(n - 1, m + 1);
                dpr += a_dn * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn]);
                dpi += a_dn * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn]);
            }
            {
                int id_up = _sh_idx(n + 1, m + 1);
                dpr -= a_up * (cup_r * ar[id_up] - cup_i * ai[id_up]);
                dpi -= a_up * (cup_r * ai[id_up] + cup_i * ar[id_up]);
            }

            /* d_minus = dx - i dy (shifts m -> m - 1) */
            double b_dn, b_up;
            if (m <= 0) {
                int mm = -m;
                int v = (n - mm - 1) * (n - mm);
                b_dn = (v > 0) ? -sqrt((double)v) : 0.0;
                b_up = sqrt((double)((n + mm + 1) * (n + mm + 2)));
            } else {
                b_dn = sqrt((double)((n + m - 1) * (n + m)));
                b_up = -sqrt((double)((n - m + 1) * (n - m + 2)));
            }
            double dmr = 0.0, dmi = 0.0;
            if (n >= 1 && abs(m - 1) <= n - 1 && b_dn != 0.0) {
                int id_dn = _sh_idx(n - 1, m - 1);
                dmr += b_dn * (cdn_r * ar[id_dn] - cdn_i * ai[id_dn]);
                dmi += b_dn * (cdn_r * ai[id_dn] + cdn_i * ar[id_dn]);
            }
            {
                int id_up = _sh_idx(n + 1, m - 1);
                dmr -= b_up * (cup_r * ar[id_up] - cup_i * ai[id_up]);
                dmi -= b_up * (cup_r * ai[id_up] + cup_i * ar[id_up]);
            }

            dxr[idx] = 0.5 * (dpr + dmr);
            dxi[idx] = 0.5 * (dpi + dmi);
            /* dy = -0.5i * (dp - dm) = 0.5 * ((dpi - dmi) - i*(dpr - dmr)) */
            dyr[idx] = 0.5 * (dpi - dmi);
            dyi[idx] = -0.5 * (dpr - dmr);
        }
    }
}

/* Adjoint (transpose, unconjugated) of _apply_modal_deriv:
 * Given coefficients C(n, m) for n <= p, computes C_x, C_y, C_z for n <= p+1
 * such that sum_{n<=p} C * grad(Basis) == sum_{n<=p+1} (C_x, C_y, C_z) * Basis. */
static void _apply_modal_deriv_transpose(int p, int kind, double kr, double ki,
                                         double s, const double *cr,
                                         const double *ci, double *cxr, double *cxi,
                                         double *cyr, double *cyi, double *czr,
                                         double *czi) {
    const int nmodes1 = (p + 2) * (p + 2);
    memset(cxr, 0, (size_t)nmodes1 * sizeof(double));
    memset(cxi, 0, (size_t)nmodes1 * sizeof(double));
    memset(cyr, 0, (size_t)nmodes1 * sizeof(double));
    memset(cyi, 0, (size_t)nmodes1 * sizeof(double));
    memset(czr, 0, (size_t)nmodes1 * sizeof(double));
    memset(czi, 0, (size_t)nmodes1 * sizeof(double));

    const double inv_s = 1.0 / s;
    const double ks2r = (kr * kr - ki * ki) * s * s;
    const double ks2i = (2.0 * kr * ki) * s * s;

    for (int n = 0; n <= p; ++n) {
        double cdn_r, cdn_i, cup_r, cup_i;
        if (kind == 0) {
            cdn_r = inv_s;
            cdn_i = 0.0;
            double sc = inv_s / (double)((2 * n + 1) * (2 * n + 3));
            cup_r = ks2r * sc;
            cup_i = ks2i * sc;
        } else {
            if (n >= 1) {
                double sc = inv_s / (double)((2 * n - 1) * (2 * n + 1));
                cdn_r = ks2r * sc;
                cdn_i = ks2i * sc;
            } else {
                cdn_r = 0.0;
                cdn_i = 0.0;
            }
            cup_r = inv_s;
            cup_i = 0.0;
        }

        for (int m = -n; m <= n; ++m) {
            const int idx = _sh_idx(n, m);
            const double vr = cr[idx], vi = ci[idx];
            if (vr == 0.0 && vi == 0.0)
                continue;

            const double dn_r = cdn_r * vr - cdn_i * vi;
            const double dn_i = cdn_r * vi + cdn_i * vr;
            const double up_r = cup_r * vr - cup_i * vi;
            const double up_i = cup_r * vi + cup_i * vr;

            /* dz */
            if (n >= 1 && abs(m) <= n - 1) {
                double w = sqrt((double)(n * n - m * m));
                int id = _sh_idx(n - 1, m);
                czr[id] += w * dn_r;
                czi[id] += w * dn_i;
            }
            {
                double w = sqrt((double)((n + 1) * (n + 1) - m * m));
                int id = _sh_idx(n + 1, m);
                czr[id] -= w * up_r;
                czi[id] -= w * up_i;
            }

            /* dp contributes +0.5 to dx and -0.5i to dy:
             * -0.5i * (r + i*i_) = 0.5*i_ - 0.5i*r */
            double a_dn, a_up;
            if (m >= 0) {
                int v = (n - m - 1) * (n - m);
                a_dn = (v > 0) ? -sqrt((double)v) : 0.0;
                a_up = sqrt((double)((n + m + 1) * (n + m + 2)));
            } else {
                int mm = -m;
                a_dn = sqrt((double)((n + mm - 1) * (n + mm)));
                a_up = -sqrt((double)((n - mm + 1) * (n - mm + 2)));
            }
            if (n >= 1 && abs(m + 1) <= n - 1 && a_dn != 0.0) {
                int id = _sh_idx(n - 1, m + 1);
                double tr = 0.5 * a_dn * dn_r, ti = 0.5 * a_dn * dn_i;
                cxr[id] += tr;
                cxi[id] += ti;
                cyr[id] += ti;
                cyi[id] -= tr;
            }
            {
                int id = _sh_idx(n + 1, m + 1);
                double tr = -0.5 * a_up * up_r, ti = -0.5 * a_up * up_i;
                cxr[id] += tr;
                cxi[id] += ti;
                cyr[id] += ti;
                cyi[id] -= tr;
            }

            /* dm contributes +0.5 to dx and +0.5i to dy:
             * +0.5i * (r + i*i_) = -0.5*i_ + 0.5i*r */
            double b_dn, b_up;
            if (m <= 0) {
                int mm = -m;
                int v = (n - mm - 1) * (n - mm);
                b_dn = (v > 0) ? -sqrt((double)v) : 0.0;
                b_up = sqrt((double)((n + mm + 1) * (n + mm + 2)));
            } else {
                b_dn = sqrt((double)((n + m - 1) * (n + m)));
                b_up = -sqrt((double)((n - m + 1) * (n - m + 2)));
            }
            if (n >= 1 && abs(m - 1) <= n - 1 && b_dn != 0.0) {
                int id = _sh_idx(n - 1, m - 1);
                double tr = 0.5 * b_dn * dn_r, ti = 0.5 * b_dn * dn_i;
                cxr[id] += tr;
                cxi[id] += ti;
                cyr[id] -= ti;
                cyi[id] += tr;
            }
            {
                int id = _sh_idx(n + 1, m - 1);
                double tr = -0.5 * b_up * up_r, ti = -0.5 * b_up * up_i;
                cxr[id] += tr;
                cxi[id] += ti;
                cyr[id] -= ti;
                cyi[id] += tr;
            }
        }
    }
}

int32_t eval_p2m_low_3d_c(int32_t n_leaves, const int32_t *leaf_box_ids,
                      const int32_t *leaf_loc_ids, const int32_t *src_start,
                      const int32_t *src_end, const double *cx, const double *cy,
                      const double *cz, const double *sx, const double *sy,
                      const double *sz, int32_t has_chg, const double *cr,
                      const double *ci, int32_t has_dip, const double *pxr,
                      const double *pxi, const double *pyr, const double *pyi,
                      const double *pzr, const double *pzi, double kr, double ki,
                      int32_t p, double rscale, int32_t num_threads, double *m_r,
                      double *m_i) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const int p1 = has_dip ? (p + 1) : p;
    const int nmodes1 = (p1 + 1) * (p1 + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *P_buf =
            (double *)malloc((size_t)(p1 + 1) * (p1 + 1) * sizeof(double));
        double *jr = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *ji = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *cm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *sm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *psi_r = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *psi_i = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *axr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *axi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *ayr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *ayi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *azr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *azi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *dxr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dxi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dyr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dyi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dzr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dzi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;

        if (!P_buf || !jr || !ji || !cm || !sm || !psi_r || !psi_i ||
            (has_dip && (!axr || !axi || !ayr || !ayi || !azr || !azi || !dxr ||
                         !dxi || !dyr || !dyi || !dzr || !dzi))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t li = 0; li < n_leaves; ++li) {
                const int32_t b = leaf_box_ids[li];
                const int32_t ss = src_start[b];
                const int32_t se = src_end[b];
                if (ss >= se)
                    continue;
                const int32_t loc = leaf_loc_ids[li];
                double *mr = m_r + (size_t)loc * nmodes;
                double *mi = m_i + (size_t)loc * nmodes;
                const double bx = cx[b], by = cy[b], bz = cz[b];

                if (has_dip) {
                    memset(axr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(axi, 0, (size_t)nmodes1 * sizeof(double));
                    memset(ayr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(ayi, 0, (size_t)nmodes1 * sizeof(double));
                    memset(azr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(azi, 0, (size_t)nmodes1 * sizeof(double));
                }

                for (int32_t j = ss; j < se; ++j) {
                    _eval_psi_tilde_point(p1, sx[j] - bx, sy[j] - by, sz[j] - bz,
                                          kr, ki, rscale, P_buf, jr, ji, cm, sm,
                                          psi_r, psi_i);
                    if (has_chg) {
                        const double qr = cr[j], qi = ci[j];
                        for (int n = 0; n <= p; ++n) {
                            const int base = n * n + n;
                            for (int m = -n; m <= n; ++m) {
                                /* M_tilde(n, m) += q * Psi_tilde(n, -m) */
                                const double pr = psi_r[base - m];
                                const double pi = psi_i[base - m];
                                mr[base + m] += qr * pr - qi * pi;
                                mi[base + m] += qr * pi + qi * pr;
                            }
                        }
                    }
                    if (has_dip) {
                        const double x0 = pxr[j], x1 = pxi[j];
                        const double y0 = pyr[j], y1 = pyi[j];
                        const double z0 = pzr[j], z1 = pzi[j];
                        for (int k = 0; k < nmodes1; ++k) {
                            const double pr = psi_r[k], pi = psi_i[k];
                            axr[k] += x0 * pr - x1 * pi;
                            axi[k] += x0 * pi + x1 * pr;
                            ayr[k] += y0 * pr - y1 * pi;
                            ayi[k] += y0 * pi + y1 * pr;
                            azr[k] += z0 * pr - z1 * pi;
                            azi[k] += z0 * pi + z1 * pr;
                        }
                    }
                }

                if (has_dip) {
                    /* Apply Dx to ax, Dy to ay, Dz to az and scatter (n, -m) ->
                     * M(n, m) */
                    _apply_modal_deriv(p, 0, kr, ki, rscale, axr, axi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            mr[base + m] += dxr[base - m];
                            mi[base + m] += dxi[base - m];
                        }
                    }
                    _apply_modal_deriv(p, 0, kr, ki, rscale, ayr, ayi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            mr[base + m] += dyr[base - m];
                            mi[base + m] += dyi[base - m];
                        }
                    }
                    _apply_modal_deriv(p, 0, kr, ki, rscale, azr, azi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            mr[base + m] += dzr[base - m];
                            mi[base + m] += dzi[base - m];
                        }
                    }
                }
            }
        }
        free(P_buf);
        free(jr);
        free(ji);
        free(cm);
        free(sm);
        free(psi_r);
        free(psi_i);
        free(axr);
        free(axi);
        free(ayr);
        free(ayi);
        free(azr);
        free(azi);
        free(dxr);
        free(dxi);
        free(dyr);
        free(dyi);
        free(dzr);
        free(dzi);
    }
    return alloc_err ? -1 : 0;
}

int32_t eval_l2p_low_3d_c(int32_t n_leaves, const int32_t *leaf_box_ids,
                      const int32_t *leaf_loc_ids, const int32_t *tgt_start,
                      const int32_t *tgt_end, const double *cx, const double *cy,
                      const double *cz, const double *tx, const double *ty,
                      const double *tz, double kr, double ki, int32_t p,
                      double rscale, int32_t pg, int32_t num_threads,
                      const double *l_r, const double *l_i,
                      double *pot_r, double *pot_i, double *gx_r, double *gx_i,
                      double *gy_r, double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const int p1 = (pg == 2) ? (p + 1) : p;
    const int nmodes1 = (p1 + 1) * (p1 + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *P_buf =
            (double *)malloc((size_t)(p1 + 1) * (p1 + 1) * sizeof(double));
        double *jr = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *ji = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *cm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *sm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *psi_r = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *psi_i = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *lxr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lxi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lyr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lyi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lzr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *lzi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;

        if (!P_buf || !jr || !ji || !cm || !sm || !psi_r || !psi_i ||
            (pg == 2 && (!lxr || !lxi || !lyr || !lyi || !lzr || !lzi))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t li = 0; li < n_leaves; ++li) {
                const int32_t b = leaf_box_ids[li];
                const int32_t ts = tgt_start[b];
                const int32_t te = tgt_end[b];
                if (ts >= te)
                    continue;
                const int32_t loc = leaf_loc_ids[li];
                const double *lr = l_r + (size_t)loc * nmodes;
                const double *li_ = l_i + (size_t)loc * nmodes;
                const double bx = cx[b], by = cy[b], bz = cz[b];

                if (pg == 2) {
                    _apply_modal_deriv_transpose(p, 0, kr, ki, rscale, lr, li_, lxr,
                                                 lxi, lyr, lyi, lzr, lzi);
                }

                for (int32_t i = ts; i < te; ++i) {
                    _eval_psi_tilde_point(p1, tx[i] - bx, ty[i] - by, tz[i] - bz,
                                          kr, ki, rscale, P_buf, jr, ji, cm, sm,
                                          psi_r, psi_i);
                    double pr = 0.0, pi = 0.0;
                    for (int k = 0; k < nmodes; ++k) {
                        pr += lr[k] * psi_r[k] - li_[k] * psi_i[k];
                        pi += lr[k] * psi_i[k] + li_[k] * psi_r[k];
                    }
                    pot_r[i] += pr;
                    pot_i[i] += pi;

                    if (pg == 2) {
                        double xr = 0.0, xi = 0.0, yr = 0.0, yi = 0.0, zr = 0.0,
                               zi = 0.0;
                        for (int k = 0; k < nmodes1; ++k) {
                            const double wr = psi_r[k], wi = psi_i[k];
                            xr += lxr[k] * wr - lxi[k] * wi;
                            xi += lxr[k] * wi + lxi[k] * wr;
                            yr += lyr[k] * wr - lyi[k] * wi;
                            yi += lyr[k] * wi + lyi[k] * wr;
                            zr += lzr[k] * wr - lzi[k] * wi;
                            zi += lzr[k] * wi + lzi[k] * wr;
                        }
                        gx_r[i] += xr;
                        gx_i[i] += xi;
                        gy_r[i] += yr;
                        gy_i[i] += yi;
                        gz_r[i] += zr;
                        gz_i[i] += zi;
                    }
                }
            }
        }
        free(P_buf);
        free(jr);
        free(ji);
        free(cm);
        free(sm);
        free(psi_r);
        free(psi_i);
        free(lxr);
        free(lxi);
        free(lyr);
        free(lyi);
        free(lzr);
        free(lzi);
    }
    return alloc_err ? -1 : 0;
}

/* List 3 (M2P) from low-frequency source boxes at one level to target leaves */
int32_t eval_list3_low_3d_c(int32_t n_tgt_leaves, const int32_t *tgt_leaf_ids,
                        const int32_t *l3_ptr, const int32_t *l3_src_box_ids,
                        const int32_t *l3_src_loc_ids, const int32_t *tgt_start,
                        const int32_t *tgt_end, const double *cx, const double *cy,
                        const double *cz, const double *tx, const double *ty,
                        const double *tz, double kr, double ki, int32_t p,
                        double rscale, int32_t pg, int32_t num_threads,
                        const double *m_r,
                        const double *m_i, double *pot_r, double *pot_i,
                        double *gx_r, double *gx_i, double *gy_r, double *gy_i,
                        double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const int p1 = (pg == 2) ? (p + 1) : p;
    const int nmodes1 = (p1 + 1) * (p1 + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *P_buf =
            (double *)malloc((size_t)(p1 + 1) * (p1 + 1) * sizeof(double));
        double *hr = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *hi = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *cm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *sm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *phi_r = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *phi_i = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *mxr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *mxi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *myr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *myi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *mzr =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *mzi =
            (pg == 2) ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;

        if (!P_buf || !hr || !hi || !cm || !sm || !phi_r || !phi_i ||
            (pg == 2 && (!mxr || !mxi || !myr || !myi || !mzr || !mzi))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t ti = 0; ti < n_tgt_leaves; ++ti) {
                const int32_t tb = tgt_leaf_ids[ti];
                const int32_t ts = tgt_start[tb];
                const int32_t te = tgt_end[tb];
                const int32_t p0 = l3_ptr[ti];
                const int32_t p1_ = l3_ptr[ti + 1];
                if (ts >= te || p0 >= p1_)
                    continue;

                for (int32_t e = p0; e < p1_; ++e) {
                    const int32_t sb = l3_src_box_ids[e];
                    const int32_t sloc = l3_src_loc_ids[e];
                    const double bx = cx[sb], by = cy[sb], bz = cz[sb];
                    const double *mr = m_r + (size_t)sloc * nmodes;
                    const double *mi = m_i + (size_t)sloc * nmodes;

                    if (pg == 2) {
                        _apply_modal_deriv_transpose(p, 1, kr, ki, rscale, mr, mi,
                                                     mxr, mxi, myr, myi, mzr, mzi);
                    }

                    for (int32_t i = ts; i < te; ++i) {
                        _eval_phi_tilde_point(p1, tx[i] - bx, ty[i] - by,
                                              tz[i] - bz, kr, ki, rscale, P_buf, hr,
                                              hi, cm, sm, phi_r, phi_i);
                        double pr = 0.0, pi = 0.0;
                        for (int k = 0; k < nmodes; ++k) {
                            pr += mr[k] * phi_r[k] - mi[k] * phi_i[k];
                            pi += mr[k] * phi_i[k] + mi[k] * phi_r[k];
                        }
                        pot_r[i] += pr;
                        pot_i[i] += pi;

                        if (pg == 2) {
                            double xr = 0.0, xi = 0.0, yr = 0.0, yi = 0.0, zr = 0.0,
                                   zi = 0.0;
                            for (int k = 0; k < nmodes1; ++k) {
                                const double wr = phi_r[k], wi = phi_i[k];
                                xr += mxr[k] * wr - mxi[k] * wi;
                                xi += mxr[k] * wi + mxi[k] * wr;
                                yr += myr[k] * wr - myi[k] * wi;
                                yi += myr[k] * wi + myi[k] * wr;
                                zr += mzr[k] * wr - mzi[k] * wi;
                                zi += mzr[k] * wi + mzi[k] * wr;
                            }
                            gx_r[i] += xr;
                            gx_i[i] += xi;
                            gy_r[i] += yr;
                            gy_i[i] += yi;
                            gz_r[i] += zr;
                            gz_i[i] += zi;
                        }
                    }
                }
            }
        }
        free(P_buf);
        free(hr);
        free(hi);
        free(cm);
        free(sm);
        free(phi_r);
        free(phi_i);
        free(mxr);
        free(mxi);
        free(myr);
        free(myi);
        free(mzr);
        free(mzi);
    }
    return alloc_err ? -1 : 0;
}

/* List 4 (P2L) from coarser source leaves into low-frequency target boxes at one
 * level */
int32_t eval_list4_low_3d_c(int32_t n_tgt_boxes, const int32_t *tgt_box_ids,
                        const int32_t *tgt_loc_ids, const int32_t *l4_ptr,
                        const int32_t *l4_src_box_ids, const int32_t *src_start,
                        const int32_t *src_end, const double *cx, const double *cy,
                        const double *cz, const double *sx, const double *sy,
                        const double *sz, int32_t has_chg, const double *cr,
                        const double *ci, int32_t has_dip, const double *pxr,
                        const double *pxi, const double *pyr, const double *pyi,
                        const double *pzr, const double *pzi, double kr, double ki,
                        int32_t p, double rscale, int32_t num_threads, double *l_r,
                        double *l_i) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const int p1 = has_dip ? (p + 1) : p;
    const int nmodes1 = (p1 + 1) * (p1 + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *P_buf =
            (double *)malloc((size_t)(p1 + 1) * (p1 + 1) * sizeof(double));
        double *hr = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *hi = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *cm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *sm = (double *)malloc((size_t)(p1 + 1) * sizeof(double));
        double *phi_r = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *phi_i = (double *)malloc((size_t)nmodes1 * sizeof(double));
        double *axr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *axi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *ayr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *ayi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *azr =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *azi =
            has_dip ? (double *)malloc((size_t)nmodes1 * sizeof(double)) : NULL;
        double *dxr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dxi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dyr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dyi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dzr =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *dzi =
            has_dip ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;

        if (!P_buf || !hr || !hi || !cm || !sm || !phi_r || !phi_i ||
            (has_dip && (!axr || !axi || !ayr || !ayi || !azr || !azi || !dxr ||
                         !dxi || !dyr || !dyi || !dzr || !dzi))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t ti = 0; ti < n_tgt_boxes; ++ti) {
                const int32_t p0 = l4_ptr[ti];
                const int32_t p1_ = l4_ptr[ti + 1];
                if (p0 >= p1_)
                    continue;
                const int32_t tb = tgt_box_ids[ti];
                const int32_t tloc = tgt_loc_ids[ti];
                const double bx = cx[tb], by = cy[tb], bz = cz[tb];
                double *lr = l_r + (size_t)tloc * nmodes;
                double *li_ = l_i + (size_t)tloc * nmodes;

                if (has_dip) {
                    memset(axr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(axi, 0, (size_t)nmodes1 * sizeof(double));
                    memset(ayr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(ayi, 0, (size_t)nmodes1 * sizeof(double));
                    memset(azr, 0, (size_t)nmodes1 * sizeof(double));
                    memset(azi, 0, (size_t)nmodes1 * sizeof(double));
                }

                for (int32_t e = p0; e < p1_; ++e) {
                    const int32_t sb = l4_src_box_ids[e];
                    const int32_t ss = src_start[sb];
                    const int32_t se = src_end[sb];
                    for (int32_t j = ss; j < se; ++j) {
                        _eval_phi_tilde_point(p1, sx[j] - bx, sy[j] - by,
                                              sz[j] - bz, kr, ki, rscale, P_buf, hr,
                                              hi, cm, sm, phi_r, phi_i);
                        if (has_chg) {
                            const double qr = cr[j], qi = ci[j];
                            for (int n = 0; n <= p; ++n) {
                                const int base = n * n + n;
                                for (int m = -n; m <= n; ++m) {
                                    const double pr = phi_r[base - m];
                                    const double pi = phi_i[base - m];
                                    lr[base + m] += qr * pr - qi * pi;
                                    li_[base + m] += qr * pi + qi * pr;
                                }
                            }
                        }
                        if (has_dip) {
                            const double x0 = pxr[j], x1 = pxi[j];
                            const double y0 = pyr[j], y1 = pyi[j];
                            const double z0 = pzr[j], z1 = pzi[j];
                            for (int k = 0; k < nmodes1; ++k) {
                                const double pr = phi_r[k], pi = phi_i[k];
                                axr[k] += x0 * pr - x1 * pi;
                                axi[k] += x0 * pi + x1 * pr;
                                ayr[k] += y0 * pr - y1 * pi;
                                ayi[k] += y0 * pi + y1 * pr;
                                azr[k] += z0 * pr - z1 * pi;
                                azi[k] += z0 * pi + z1 * pr;
                            }
                        }
                    }
                }

                if (has_dip) {
                    _apply_modal_deriv(p, 1, kr, ki, rscale, axr, axi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            lr[base + m] += dxr[base - m];
                            li_[base + m] += dxi[base - m];
                        }
                    }
                    _apply_modal_deriv(p, 1, kr, ki, rscale, ayr, ayi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            lr[base + m] += dyr[base - m];
                            li_[base + m] += dyi[base - m];
                        }
                    }
                    _apply_modal_deriv(p, 1, kr, ki, rscale, azr, azi, dxr, dxi,
                                       dyr, dyi, dzr, dzi);
                    for (int n = 0; n <= p; ++n) {
                        const int base = n * n + n;
                        for (int m = -n; m <= n; ++m) {
                            lr[base + m] += dzr[base - m];
                            li_[base + m] += dzi[base - m];
                        }
                    }
                }
            }
        }
        free(P_buf);
        free(hr);
        free(hi);
        free(cm);
        free(sm);
        free(phi_r);
        free(phi_i);
        free(axr);
        free(axi);
        free(ayr);
        free(ayi);
        free(azr);
        free(azi);
        free(dxr);
        free(dxi);
        free(dyr);
        free(dyi);
        free(dzr);
        free(dzi);
    }
    return alloc_err ? -1 : 0;
}

/* -------------------------------------------------------------------------
 * E. Low-Frequency Point-and-Shoot Coaxial M2M & L2L (Real Wigner d-matrices)
 * ------------------------------------------------------------------------- */

/* Apply block-diagonal real Wigner d-matrix D[n] (size (2n+1)x(2n+1)) or D[n]^T
 * packed sequentially in d_flat with offsets d_off[n]. */
static void _apply_real_wigner(int p, const double *d_flat, const int32_t *d_off,
                               int transpose, const double *in_r,
                               const double *in_i, double *out_r, double *out_i) {
    for (int n = 0; n <= p; ++n) {
        const int sz = 2 * n + 1;
        const int base = n * n;
        const double *Dn = d_flat + d_off[n];
        const double *xr = in_r + base;
        const double *xi = in_i + base;
        double *yr = out_r + base;
        double *yi = out_i + base;
        if (!transpose) {
            for (int i = 0; i < sz; ++i) {
                const double *row = Dn + i * sz;
                double sr = 0.0, si = 0.0;
                for (int j = 0; j < sz; ++j) {
                    const double v = row[j];
                    sr += v * xr[j];
                    si += v * xi[j];
                }
                yr[i] = sr;
                yi[i] = si;
            }
        } else {
            for (int i = 0; i < sz; ++i) {
                yr[i] = 0.0;
                yi[i] = 0.0;
            }
            for (int j = 0; j < sz; ++j) {
                const double *row = Dn + j * sz;
                const double xrj = xr[j], xij = xi[j];
                for (int i = 0; i < sz; ++i) {
                    const double v = row[i];
                    yr[i] += v * xrj;
                    yi[i] += v * xij;
                }
            }
        }
    }
}

/* Apply block-diagonal complex unitary rotation D_conj (conj(D) or D^T) */
static void _apply_complex_wigner(int p, const double *dr_flat,
                                  const double *di_flat, const int32_t *d_off,
                                  int adjoint, const double *in_r,
                                  const double *in_i, double *out_r,
                                  double *out_i) {
    for (int n = 0; n <= p; ++n) {
        const int sz = 2 * n + 1;
        const int base = n * n;
        const double *Dr = dr_flat + d_off[n];
        const double *Di = di_flat + d_off[n];
        const double *xr = in_r + base;
        const double *xi = in_i + base;
        double *yr = out_r + base;
        double *yi = out_i + base;
        if (!adjoint) {
            /* y = D * x */
            for (int i = 0; i < sz; ++i) {
                const double *rr = Dr + i * sz;
                const double *ri = Di + i * sz;
                double sr = 0.0, si = 0.0;
                for (int j = 0; j < sz; ++j) {
                    sr += rr[j] * xr[j] - ri[j] * xi[j];
                    si += rr[j] * xi[j] + ri[j] * xr[j];
                }
                yr[i] = sr;
                yi[i] = si;
            }
        } else {
            /* y = D^H * x */
            for (int i = 0; i < sz; ++i) {
                yr[i] = 0.0;
                yi[i] = 0.0;
            }
            for (int j = 0; j < sz; ++j) {
                const double *rr = Dr + j * sz;
                const double *ri = Di + j * sz;
                const double xrj = xr[j], xij = xi[j];
                for (int i = 0; i < sz; ++i) {
                    /* conj(D_{j,i}) * x_j = (rr - i ri)(xr + i xi) */
                    yr[i] += rr[i] * xrj + ri[i] * xij;
                    yi[i] += rr[i] * xij - ri[i] * xrj;
                }
            }
        }
    }
}

/* Azimuthal twist: out(n, m) = in(n, m) * exp(i * sign * m * phi_q) */
static void _apply_z_twist(int p, int sign, const double *c_phi,
                           const double *s_phi, const double *in_r,
                           const double *in_i, double *out_r, double *out_i) {
    for (int n = 0; n <= p; ++n) {
        const int base = n * n + n;
        out_r[base] = in_r[base];
        out_i[base] = in_i[base];
        for (int m = 1; m <= n; ++m) {
            const double cm = c_phi[m];
            const double sm = (sign > 0) ? s_phi[m] : -s_phi[m];
            /* +m */
            double xr = in_r[base + m], xi = in_i[base + m];
            out_r[base + m] = xr * cm - xi * sm;
            out_i[base + m] = xr * sm + xi * cm;
            /* -m: angle is -m * sign * phi */
            xr = in_r[base - m];
            xi = in_i[base - m];
            out_r[base - m] = xr * cm + xi * sm;
            out_i[base - m] = xi * cm - xr * sm;
        }
    }
}

/* Generic coaxial point-and-shoot shift for M2M (dir=0) or L2L (dir=1):
 * Loops over parent boxes (M2M) or child boxes (L2L) in parallel! */
int32_t eval_m2m_low_3d_c(
    int32_t n_parents,
    const int32_t *parent_children_loc, /* (n_parents, 8), -1 if absent */
    int32_t p_p, int32_t p_c, int32_t phi_stride, const double *d_pos_flat,
    const double *d_neg_flat, const int32_t *d_off, const double *c_phi_tab,
    const double *s_phi_tab, /* (4, phi_stride) */
    const double *coax_r,
    const double *coax_i, /* ((min(p_p,p_c)+1), (p_p+1), (p_c+1)) */
    const double *mc_r, const double *mc_i, double *mp_r, double *mp_i,
    int32_t num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes_p = (p_p + 1) * (p_p + 1);
    const int nmodes_c = (p_c + 1) * (p_c + 1);
    const int p_min = (p_p < p_c) ? p_p : p_c;
    const int stride_m = (p_p + 1) * (p_c + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *t1r = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t1i = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t2r = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t2i = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t3r = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t3i = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t4r = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t4i = (double *)malloc((size_t)nmodes_p * sizeof(double));
        if (!t1r || !t1i || !t2r || !t2i || !t3r || !t3i || !t4r || !t4i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t pi = 0; pi < n_parents; ++pi) {
                double *pr = mp_r + (size_t)pi * nmodes_p;
                double *pi_ = mp_i + (size_t)pi * nmodes_p;
                const int32_t *ch = parent_children_loc + (size_t)pi * 8;
                for (int oct = 0; oct < 8; ++oct) {
                    const int32_t cloc = ch[oct];
                    if (cloc < 0)
                        continue;
                    const int q_xy = oct & 3;
                    const int oz = (oct >> 2) & 1;
                    const double *cf = c_phi_tab + (size_t)q_xy * phi_stride;
                    const double *sf = s_phi_tab + (size_t)q_xy * phi_stride;
                    const double *D_use = oz ? d_pos_flat : d_neg_flat;

                    /* 1. Rotate child to align offset delta along +z: Rz(-phi) then
                     * Ry(-theta) Remember M transforms by conj(D(R)), and
                     * conj(D(Rz(-phi))) = exp(+i m phi) */
                    _apply_z_twist(p_c, +1, cf, sf, mc_r + (size_t)cloc * nmodes_c,
                                   mc_i + (size_t)cloc * nmodes_c, t1r, t1i);
                    _apply_real_wigner(p_c, D_use, d_off, 0, t1r, t1i, t2r, t2i);

                    /* 2. Coaxial +z shift: t3(np, m) = sum_{nc=|m|}^{p_c} C[|m|,
                     * np, nc] * t2(nc, m) */
                    memset(t3r, 0, (size_t)nmodes_p * sizeof(double));
                    memset(t3i, 0, (size_t)nmodes_p * sizeof(double));
                    for (int m = -p_min; m <= p_min; ++m) {
                        const int am = abs(m);
                        const double *Cr = coax_r + (size_t)am * stride_m;
                        const double *Ci = coax_i + (size_t)am * stride_m;
                        for (int np_ = am; np_ <= p_p; ++np_) {
                            const double *row_r = Cr + np_ * (p_c + 1);
                            const double *row_i = Ci + np_ * (p_c + 1);
                            double sr = 0.0, si = 0.0;
                            for (int nc = am; nc <= p_c; ++nc) {
                                const int id_c = _sh_idx(nc, m);
                                const double xr = t2r[id_c], xi = t2i[id_c];
                                sr += row_r[nc] * xr - row_i[nc] * xi;
                                si += row_r[nc] * xi + row_i[nc] * xr;
                            }
                            const int id_p = _sh_idx(np_, m);
                            t3r[id_p] = sr;
                            t3i[id_p] = si;
                        }
                    }

                    /* 3. Rotate back: Ry(+theta) (D^T) then Rz(+phi) (exp(-i m
                     * phi)) */
                    _apply_real_wigner(p_p, D_use, d_off, 1, t3r, t3i, t4r, t4i);
                    _apply_z_twist(p_p, -1, cf, sf, t4r, t4i, t3r, t3i);

                    for (int k = 0; k < nmodes_p; ++k) {
                        pr[k] += t3r[k];
                        pi_[k] += t3i[k];
                    }
                }
            }
        }
        free(t1r);
        free(t1i);
        free(t2r);
        free(t2i);
        free(t3r);
        free(t3i);
        free(t4r);
        free(t4i);
    }
    return alloc_err ? -1 : 0;
}

int32_t eval_l2l_low_3d_c(
    int32_t n_children, const int32_t *child_parent_loc, const int32_t *child_oct,
    int32_t p_p, int32_t p_c, int32_t phi_stride, const double *d_pos_flat,
    const double *d_neg_flat, const int32_t *d_off, const double *c_phi_tab,
    const double *s_phi_tab, const double *coax_r,
    const double *coax_i, /* ((min(p_p,p_c)+1), (p_c+1), (p_p+1)) */
    const double *lp_r, const double *lp_i, double *lc_r, double *lc_i,
    int32_t num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes_p = (p_p + 1) * (p_p + 1);
    const int nmodes_c = (p_c + 1) * (p_c + 1);
    const int p_min = (p_p < p_c) ? p_p : p_c;
    const int stride_m = (p_c + 1) * (p_p + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *t1r = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t1i = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t2r = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t2i = (double *)malloc((size_t)nmodes_p * sizeof(double));
        double *t3r = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t3i = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t4r = (double *)malloc((size_t)nmodes_c * sizeof(double));
        double *t4i = (double *)malloc((size_t)nmodes_c * sizeof(double));
        if (!t1r || !t1i || !t2r || !t2i || !t3r || !t3i || !t4r || !t4i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t ci = 0; ci < n_children; ++ci) {
                const int32_t ploc = child_parent_loc[ci];
                if (ploc < 0)
                    continue;
                const int oct = child_oct[ci];
                const int q_xy = oct & 3;
                const int oz = (oct >> 2) & 1;
                const double *cf = c_phi_tab + (size_t)q_xy * phi_stride;
                const double *sf = s_phi_tab + (size_t)q_xy * phi_stride;
                const double *D_use = oz ? d_pos_flat : d_neg_flat;

                _apply_z_twist(p_p, +1, cf, sf, lp_r + (size_t)ploc * nmodes_p,
                               lp_i + (size_t)ploc * nmodes_p, t1r, t1i);
                _apply_real_wigner(p_p, D_use, d_off, 0, t1r, t1i, t2r, t2i);

                memset(t3r, 0, (size_t)nmodes_c * sizeof(double));
                memset(t3i, 0, (size_t)nmodes_c * sizeof(double));
                for (int m = -p_min; m <= p_min; ++m) {
                    const int am = abs(m);
                    const double *Cr = coax_r + (size_t)am * stride_m;
                    const double *Ci = coax_i + (size_t)am * stride_m;
                    for (int nc = am; nc <= p_c; ++nc) {
                        const double *row_r = Cr + nc * (p_p + 1);
                        const double *row_i = Ci + nc * (p_p + 1);
                        double sr = 0.0, si = 0.0;
                        for (int np_ = am; np_ <= p_p; ++np_) {
                            const int id_p = _sh_idx(np_, m);
                            const double xr = t2r[id_p], xi = t2i[id_p];
                            sr += row_r[np_] * xr - row_i[np_] * xi;
                            si += row_r[np_] * xi + row_i[np_] * xr;
                        }
                        const int id_c = _sh_idx(nc, m);
                        t3r[id_c] = sr;
                        t3i[id_c] = si;
                    }
                }

                _apply_real_wigner(p_c, D_use, d_off, 1, t3r, t3i, t4r, t4i);
                _apply_z_twist(p_c, -1, cf, sf, t4r, t4i, t3r, t3i);

                double *cr_out = lc_r + (size_t)ci * nmodes_c;
                double *ci_out = lc_i + (size_t)ci * nmodes_c;
                for (int k = 0; k < nmodes_c; ++k) {
                    cr_out[k] += t3r[k];
                    ci_out[k] += t3i[k];
                }
            }
        }
        free(t1r);
        free(t1i);
        free(t2r);
        free(t2i);
        free(t3r);
        free(t3i);
        free(t4r);
        free(t4i);
    }
    return alloc_err ? -1 : 0;
}

/* -------------------------------------------------------------------------
 * F. Low-Frequency Streaming 6-Cone Plane-Wave Diagonal M2L (One Axis Pair)
 *    Processes (+axis, -axis) simultaneously using even/odd parity in n - |m|
 * ------------------------------------------------------------------------- */

static inline void _acc_cmul_add(int n, double *restrict acc_r,
                                 double *restrict acc_i, const double *restrict tr,
                                 const double *restrict ti,
                                 const double *restrict wr,
                                 const double *restrict wi) {
    for (int d = 0; d < n; ++d) {
        acc_r[d] += tr[d] * wr[d] - ti[d] * wi[d];
        acc_i[d] += tr[d] * wi[d] + ti[d] * wr[d];
    }
}

int32_t eval_m2l_pw_axis_3d_c(
    int32_t n_boxes, int32_t p, int32_t use_rot, const double *rot_r,
    const double *rot_i,
    const int32_t *rot_off, int32_t n_rad, int32_t n_dir,
    const int32_t *ring_off,                      /* (n_rad + 1) */
    const int32_t *ring_M,                        /* (n_rad) */
    const double *cos_phi, const double *sin_phi, /* (n_dir) */
    const double *qm2e_r,
    const double *qm2e_i, /* ((p+1) * n_rad * (p+1)): [m, j, n] */
    const double *qe2l_r,
    const double *qe2l_i, /* ((p+1) * n_rad * (p+1)): [m, j, n] */
    const double *t_uv_r,
    const double *t_uv_i, /* (49 * n_dir): [(du+3)*7 + (dv+3), d] */
    const double *t_w_r, const double *t_w_i, /* (2 * n_dir): [dw-2, d] */
    /* +axis CSR per target box */
    const int32_t *pos_ptr, const int32_t *pos_src, const int32_t *pos_uv,
    const int32_t *pos_dw,
    /* -axis CSR per target box */
    const int32_t *neg_ptr, const int32_t *neg_src, const int32_t *neg_uv,
    const int32_t *neg_dw, const double *m_r, const double *m_i, double *l_r,
    double *l_i, int32_t num_threads) {
    if (n_boxes <= 0 || n_dir <= 0)
        return 0;
    const int nt = _resolve_threads(num_threads);
    const int nmodes = (p + 1) * (p + 1);
    const size_t total_pw = (size_t)n_boxes * (size_t)n_dir;

    /* Allocate ONLY W_pos and W_neg (source plane waves for this single axis pair).
     * Target V_pos and V_neg are accumulated directly on thread-local stack/heap
     * buffers and immediately converted via E2L -> ZERO global V allocation (2x
     * less memory)! */
    double *wp_r = (double *)malloc(total_pw * sizeof(double));
    double *wp_i = (double *)malloc(total_pw * sizeof(double));
    double *wn_r = (double *)malloc(total_pw * sizeof(double));
    double *wn_i = (double *)malloc(total_pw * sizeof(double));
    if (!wp_r || !wp_i || !wn_r || !wn_i) {
        free(wp_r);
        free(wp_i);
        free(wn_r);
        free(wn_i);
        return -1;
    }

    int max_M = 1;
    for (int j = 0; j < n_rad; ++j)
        if (ring_M[j] > max_M)
            max_M = ring_M[j];

    /* Precompute contiguous per-ring cosine/sine DFT matrices for k = 1..k_lim
     * where k_lim = min(p, M/2) -> enables AVX2 auto-vectorization and 2x-4x less
     * DFT work! */
    size_t dft_size = 0;
    int32_t *dft_off = (int32_t *)malloc((size_t)(n_rad + 1) * sizeof(int32_t));
    int32_t *dft_klim = (int32_t *)malloc((size_t)n_rad * sizeof(int32_t));
    if (!dft_off || !dft_klim) {
        free(dft_off);
        free(dft_klim);
        free(wp_r);
        free(wp_i);
        free(wn_r);
        free(wn_i);
        return -1;
    }
    for (int j = 0; j < n_rad; ++j) {
        dft_off[j] = (int32_t)dft_size;
        const int M = ring_M[j];
        int kl = M / 2;
        if (kl > p)
            kl = p;
        dft_klim[j] = kl;
        dft_size += (size_t)(kl + 1) * (size_t)M;
    }
    dft_off[n_rad] = (int32_t)dft_size;
    double *dft_c =
        (double *)malloc((dft_size > 0 ? dft_size : 1) * sizeof(double));
    double *dft_s =
        (double *)malloc((dft_size > 0 ? dft_size : 1) * sizeof(double));
    if (!dft_c || !dft_s) {
        free(dft_c);
        free(dft_s);
        free(dft_off);
        free(dft_klim);
        free(wp_r);
        free(wp_i);
        free(wn_r);
        free(wn_i);
        return -1;
    }
    for (int j = 0; j < n_rad; ++j) {
        const int M = ring_M[j];
        const int kl = dft_klim[j];
        const int d0 = ring_off[j];
        const double *cp = cos_phi + d0;
        const double *sp = sin_phi + d0;
        double *cr_j = dft_c + dft_off[j];
        double *sr_j = dft_s + dft_off[j];
        for (int k = 0; k <= kl; ++k) {
            double *cr_k = cr_j + (size_t)k * M;
            double *sr_k = sr_j + (size_t)k * M;
            int idx_a = 0;
            for (int q = 0; q < M; ++q) {
                cr_k[q] = cp[idx_a];
                sr_k[q] = sp[idx_a];
                idx_a += k;
                if (idx_a >= M)
                    idx_a -= M;
            }
        }
    }

    int alloc_err = 0;

/* Stage 1: M2E for all source boxes (both +axis and -axis simultaneously!) */
#pragma omp parallel num_threads(nt)
    {
        double *mrot_r =
            use_rot ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *mrot_i =
            use_rot ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *fp_r = (double *)malloc((size_t)max_M * sizeof(double));
        double *fp_i = (double *)malloc((size_t)max_M * sizeof(double));
        double *fn_r = (double *)malloc((size_t)max_M * sizeof(double));
        double *fn_i = (double *)malloc((size_t)max_M * sizeof(double));
        double *wp_hat_r = (double *)malloc((size_t)(2 * p + 1) * sizeof(double));
        double *wp_hat_i = (double *)malloc((size_t)(2 * p + 1) * sizeof(double));
        double *wn_hat_r = (double *)malloc((size_t)(2 * p + 1) * sizeof(double));
        double *wn_hat_i = (double *)malloc((size_t)(2 * p + 1) * sizeof(double));

        if ((use_rot && (!mrot_r || !mrot_i)) || !fp_r || !fp_i || !fn_r || !fn_i ||
            !wp_hat_r || !wp_hat_i || !wn_hat_r || !wn_hat_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(static)
            for (int32_t b = 0; b < n_boxes; ++b) {
                const double *mb_r = m_r + (size_t)b * nmodes;
                const double *mb_i = m_i + (size_t)b * nmodes;
                if (use_rot) {
                    _apply_complex_wigner(p, rot_r, rot_i, rot_off, 0, mb_r, mb_i,
                                          mrot_r, mrot_i);
                    mb_r = mrot_r;
                    mb_i = mrot_i;
                }
                double *out_pr = wp_r + (size_t)b * n_dir;
                double *out_pi = wp_i + (size_t)b * n_dir;
                double *out_nr = wn_r + (size_t)b * n_dir;
                double *out_ni = wn_i + (size_t)b * n_dir;

                for (int j = 0; j < n_rad; ++j) {
                    const int M = ring_M[j];
                    const int d0 = ring_off[j];
                    const int kl = dft_klim[j];
                    const double *cr_j = dft_c + dft_off[j];
                    const double *sr_j = dft_s + dft_off[j];

                    for (int m = -p; m <= p; ++m) {
                        const int am = abs(m);
                        const double *Qr =
                            qm2e_r + ((size_t)am * n_rad + j) * (p + 1);
                        const double *Qi =
                            qm2e_i + ((size_t)am * n_rad + j) * (p + 1);
                        double ev_r = 0.0, ev_i = 0.0, od_r = 0.0, od_i = 0.0;
                        for (int n = am; n <= p; n += 2) {
                            const int id = _sh_idx(n, m);
                            ev_r += Qr[n] * mb_r[id] - Qi[n] * mb_i[id];
                            ev_i += Qr[n] * mb_i[id] + Qi[n] * mb_r[id];
                        }
                        for (int n = am + 1; n <= p; n += 2) {
                            const int id = _sh_idx(n, m);
                            od_r += Qr[n] * mb_r[id] - Qi[n] * mb_i[id];
                            od_i += Qr[n] * mb_i[id] + Qi[n] * mb_r[id];
                        }
                        wp_hat_r[m + p] = ev_r + od_r;
                        wp_hat_i[m + p] = ev_i + od_i;
                        wn_hat_r[m + p] = ev_r - od_r;
                        wn_hat_i[m + p] = ev_i - od_i;
                    }

                    /* Fold modes m in [-p, p] into k in [0, M-1] */
                    memset(fp_r, 0, (size_t)M * sizeof(double));
                    memset(fp_i, 0, (size_t)M * sizeof(double));
                    memset(fn_r, 0, (size_t)M * sizeof(double));
                    memset(fn_i, 0, (size_t)M * sizeof(double));
                    for (int m = -p; m <= p; ++m) {
                        int k = m % M;
                        if (k < 0)
                            k += M;
                        fp_r[k] += wp_hat_r[m + p];
                        fp_i[k] += wp_hat_i[m + p];
                        fn_r[k] += wn_hat_r[m + p];
                        fn_i[k] += wn_hat_i[m + p];
                    }

                    /* Vectorized +/-k paired synthesis over q = 0..M-1 */
                    double *restrict opr = out_pr + d0;
                    double *restrict opi = out_pi + d0;
                    double *restrict onr = out_nr + d0;
                    double *restrict oni = out_ni + d0;
                    const double f0pr = fp_r[0], f0pi = fp_i[0];
                    const double f0nr = fn_r[0], f0ni = fn_i[0];
                    for (int q = 0; q < M; ++q) {
                        opr[q] = f0pr;
                        opi[q] = f0pi;
                        onr[q] = f0nr;
                        oni[q] = f0ni;
                    }
                    const int k_pair_end = (kl < (M - 1) / 2) ? kl : ((M - 1) / 2);
                    for (int k = 1; k <= k_pair_end; ++k) {
                        const int km = M - k;
                        /* f[k]*e^{+i k phi} + f[M-k]*e^{-i k phi}
                         * = (f[k]+f[M-k])*cos(k phi) + i*(f[k]-f[M-k])*sin(k phi)
                         */
                        const double p_sr = fp_r[k] + fp_r[km],
                                     p_si = fp_i[k] + fp_i[km];
                        const double p_dr = -(fp_i[k] - fp_i[km]),
                                     p_di = fp_r[k] - fp_r[km];
                        const double n_sr = fn_r[k] + fn_r[km],
                                     n_si = fn_i[k] + fn_i[km];
                        const double n_dr = -(fn_i[k] - fn_i[km]),
                                     n_di = fn_r[k] - fn_r[km];
                        const double *restrict ck = cr_j + (size_t)k * M;
                        const double *restrict sk = sr_j + (size_t)k * M;
                        for (int q = 0; q < M; ++q) {
                            opr[q] += p_sr * ck[q] + p_dr * sk[q];
                            opi[q] += p_si * ck[q] + p_di * sk[q];
                            onr[q] += n_sr * ck[q] + n_dr * sk[q];
                            oni[q] += n_si * ck[q] + n_di * sk[q];
                        }
                    }
                    /* Nyquist mode if M is even and M/2 <= kl */
                    if ((M & 1) == 0 && (M / 2) <= kl) {
                        const int kh = M / 2;
                        const double p_r = fp_r[kh], p_i = fp_i[kh];
                        const double n_r = fn_r[kh], n_i = fn_i[kh];
                        const double *restrict ck = cr_j + (size_t)kh * M;
                        for (int q = 0; q < M; ++q) {
                            const double c_ = ck[q];
                            opr[q] += p_r * c_;
                            opi[q] += p_i * c_;
                            onr[q] += n_r * c_;
                            oni[q] += n_i * c_;
                        }
                    }
                }
            }
        }
        free(mrot_r);
        free(mrot_i);
        free(fp_r);
        free(fp_i);
        free(fn_r);
        free(fn_i);
        free(wp_hat_r);
        free(wp_hat_i);
        free(wn_hat_r);
        free(wn_hat_i);
    }

    if (alloc_err) {
        free(dft_c);
        free(dft_s);
        free(dft_off);
        free(dft_klim);
        free(wp_r);
        free(wp_i);
        free(wn_r);
        free(wn_i);
        return -1;
    }

    /* Stage 2: Fused E2E + E2L per target box (zero global V memory, zero atomics!)
     */
    const double *tw2_r = t_w_r;
    const double *tw2_i = t_w_i;
    const double *tw3_r = t_w_r + n_dir;
    const double *tw3_i = t_w_i + n_dir;

#pragma omp parallel num_threads(nt)
    {
        double *a2_r = (double *)malloc((size_t)n_dir * sizeof(double));
        double *a2_i = (double *)malloc((size_t)n_dir * sizeof(double));
        double *a3_r = (double *)malloc((size_t)n_dir * sizeof(double));
        double *a3_i = (double *)malloc((size_t)n_dir * sizeof(double));
        double *vp_r = (double *)malloc((size_t)n_dir * sizeof(double));
        double *vp_i = (double *)malloc((size_t)n_dir * sizeof(double));
        double *vn_r = (double *)malloc((size_t)n_dir * sizeof(double));
        double *vn_i = (double *)malloc((size_t)n_dir * sizeof(double));
        double *hp_r = (double *)malloc((size_t)max_M * sizeof(double));
        double *hp_i = (double *)malloc((size_t)max_M * sizeof(double));
        double *hn_r = (double *)malloc((size_t)max_M * sizeof(double));
        double *hn_i = (double *)malloc((size_t)max_M * sizeof(double));
        double *lrot_r = (double *)malloc((size_t)nmodes * sizeof(double));
        double *lrot_i = (double *)malloc((size_t)nmodes * sizeof(double));
        double *lout_r =
            use_rot ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;
        double *lout_i =
            use_rot ? (double *)malloc((size_t)nmodes * sizeof(double)) : NULL;

        if (!a2_r || !a2_i || !a3_r || !a3_i || !vp_r || !vp_i || !vn_r || !vn_i ||
            !hp_r || !hp_i || !hn_r || !hn_i || !lrot_r || !lrot_i ||
            (use_rot && (!lout_r || !lout_i))) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 4)
            for (int32_t t = 0; t < n_boxes; ++t) {
                const int32_t pp0 = pos_ptr[t], pp1 = pos_ptr[t + 1];
                const int32_t np0 = neg_ptr[t], np1 = neg_ptr[t + 1];
                if (pp0 >= pp1 && np0 >= np1)
                    continue;

                const int has_pos = (pp0 < pp1);
                const int has_neg = (np0 < np1);

                /* Accumulate +axis */
                if (has_pos) {
                    memset(a2_r, 0, (size_t)n_dir * sizeof(double));
                    memset(a2_i, 0, (size_t)n_dir * sizeof(double));
                    memset(a3_r, 0, (size_t)n_dir * sizeof(double));
                    memset(a3_i, 0, (size_t)n_dir * sizeof(double));
                    int used2 = 0, used3 = 0;
                    for (int32_t e = pp0; e < pp1; ++e) {
                        const int32_t s = pos_src[e];
                        const int32_t uv = pos_uv[e];
                        const double *wr = wp_r + (size_t)s * n_dir;
                        const double *wi = wp_i + (size_t)s * n_dir;
                        const double *tr = t_uv_r + (size_t)uv * n_dir;
                        const double *ti = t_uv_i + (size_t)uv * n_dir;
                        if (pos_dw[e] == 2) {
                            used2 = 1;
                            _acc_cmul_add(n_dir, a2_r, a2_i, tr, ti, wr, wi);
                        } else {
                            used3 = 1;
                            _acc_cmul_add(n_dir, a3_r, a3_i, tr, ti, wr, wi);
                        }
                    }
                    if (used2 && used3) {
                        for (int d = 0; d < n_dir; ++d) {
                            vp_r[d] = (tw2_r[d] * a2_r[d] - tw2_i[d] * a2_i[d]) +
                                      (tw3_r[d] * a3_r[d] - tw3_i[d] * a3_i[d]);
                            vp_i[d] = (tw2_r[d] * a2_i[d] + tw2_i[d] * a2_r[d]) +
                                      (tw3_r[d] * a3_i[d] + tw3_i[d] * a3_r[d]);
                        }
                    } else if (used2) {
                        for (int d = 0; d < n_dir; ++d) {
                            vp_r[d] = tw2_r[d] * a2_r[d] - tw2_i[d] * a2_i[d];
                            vp_i[d] = tw2_r[d] * a2_i[d] + tw2_i[d] * a2_r[d];
                        }
                    } else {
                        for (int d = 0; d < n_dir; ++d) {
                            vp_r[d] = tw3_r[d] * a3_r[d] - tw3_i[d] * a3_i[d];
                            vp_i[d] = tw3_r[d] * a3_i[d] + tw3_i[d] * a3_r[d];
                        }
                    }
                }

                /* Accumulate -axis */
                if (has_neg) {
                    memset(a2_r, 0, (size_t)n_dir * sizeof(double));
                    memset(a2_i, 0, (size_t)n_dir * sizeof(double));
                    memset(a3_r, 0, (size_t)n_dir * sizeof(double));
                    memset(a3_i, 0, (size_t)n_dir * sizeof(double));
                    int used2 = 0, used3 = 0;
                    for (int32_t e = np0; e < np1; ++e) {
                        const int32_t s = neg_src[e];
                        const int32_t uv = neg_uv[e];
                        const double *wr = wn_r + (size_t)s * n_dir;
                        const double *wi = wn_i + (size_t)s * n_dir;
                        const double *tr = t_uv_r + (size_t)uv * n_dir;
                        const double *ti = t_uv_i + (size_t)uv * n_dir;
                        if (neg_dw[e] == 2) {
                            used2 = 1;
                            _acc_cmul_add(n_dir, a2_r, a2_i, tr, ti, wr, wi);
                        } else {
                            used3 = 1;
                            _acc_cmul_add(n_dir, a3_r, a3_i, tr, ti, wr, wi);
                        }
                    }
                    if (used2 && used3) {
                        for (int d = 0; d < n_dir; ++d) {
                            vn_r[d] = (tw2_r[d] * a2_r[d] - tw2_i[d] * a2_i[d]) +
                                      (tw3_r[d] * a3_r[d] - tw3_i[d] * a3_i[d]);
                            vn_i[d] = (tw2_r[d] * a2_i[d] + tw2_i[d] * a2_r[d]) +
                                      (tw3_r[d] * a3_i[d] + tw3_i[d] * a3_r[d]);
                        }
                    } else if (used2) {
                        for (int d = 0; d < n_dir; ++d) {
                            vn_r[d] = tw2_r[d] * a2_r[d] - tw2_i[d] * a2_i[d];
                            vn_i[d] = tw2_r[d] * a2_i[d] + tw2_i[d] * a2_r[d];
                        }
                    } else {
                        for (int d = 0; d < n_dir; ++d) {
                            vn_r[d] = tw3_r[d] * a3_r[d] - tw3_i[d] * a3_i[d];
                            vn_i[d] = tw3_r[d] * a3_i[d] + tw3_i[d] * a3_r[d];
                        }
                    }
                }

                /* E2L: project V_pos and V_neg directly into lrot */
                memset(lrot_r, 0, (size_t)nmodes * sizeof(double));
                memset(lrot_i, 0, (size_t)nmodes * sizeof(double));

                for (int j = 0; j < n_rad; ++j) {
                    const int M = ring_M[j];
                    const int d0 = ring_off[j];
                    const int kl = dft_klim[j];
                    const double *cr_j = dft_c + dft_off[j];
                    const double *sr_j = dft_s + dft_off[j];
                    const double *restrict vpr = vp_r + d0;
                    const double *restrict vpi = vp_i + d0;
                    const double *restrict vnr = vn_r + d0;
                    const double *restrict vni = vn_i + d0;

                    /* Vectorized +/-k paired forward azimuthal DFT only for k in
                     * [0..kl] & [M-kl..M-1] */
                    {
                        double p0r = 0.0, p0i = 0.0, n0r = 0.0, n0i = 0.0;
                        if (has_pos) {
                            for (int q = 0; q < M; ++q) {
                                p0r += vpr[q];
                                p0i += vpi[q];
                            }
                        }
                        if (has_neg) {
                            for (int q = 0; q < M; ++q) {
                                n0r += vnr[q];
                                n0i += vni[q];
                            }
                        }
                        hp_r[0] = p0r;
                        hp_i[0] = p0i;
                        hn_r[0] = n0r;
                        hn_i[0] = n0i;
                    }
                    const int k_pair_end = (kl < (M - 1) / 2) ? kl : ((M - 1) / 2);
                    for (int k = 1; k <= k_pair_end; ++k) {
                        const int km = M - k;
                        const double *restrict ck = cr_j + (size_t)k * M;
                        const double *restrict sk = sr_j + (size_t)k * M;
                        double pcr = 0.0, pci = 0.0, psr = 0.0, psi = 0.0;
                        double ncr = 0.0, nci = 0.0, nsr = 0.0, nsi = 0.0;
                        if (has_pos) {
                            for (int q = 0; q < M; ++q) {
                                pcr += vpr[q] * ck[q];
                                pci += vpi[q] * ck[q];
                                psr += vpr[q] * sk[q];
                                psi += vpi[q] * sk[q];
                            }
                        }
                        if (has_neg) {
                            for (int q = 0; q < M; ++q) {
                                ncr += vnr[q] * ck[q];
                                nci += vni[q] * ck[q];
                                nsr += vnr[q] * sk[q];
                                nsi += vni[q] * sk[q];
                            }
                        }
                        /* +k: sum V*(c - i s) = (cr + si) + i*(ci - sr)
                         * -k: sum V*(c + i s) = (cr - si) + i*(ci + sr) */
                        hp_r[k] = pcr + psi;
                        hp_i[k] = pci - psr;
                        hp_r[km] = pcr - psi;
                        hp_i[km] = pci + psr;
                        hn_r[k] = ncr + nsi;
                        hn_i[k] = nci - nsr;
                        hn_r[km] = ncr - nsi;
                        hn_i[km] = nci + nsr;
                    }
                    if ((M & 1) == 0 && (M / 2) <= kl) {
                        const int kh = M / 2;
                        const double *restrict ck = cr_j + (size_t)kh * M;
                        double pcr = 0.0, pci = 0.0, ncr = 0.0, nci = 0.0;
                        if (has_pos) {
                            for (int q = 0; q < M; ++q) {
                                pcr += vpr[q] * ck[q];
                                pci += vpi[q] * ck[q];
                            }
                        }
                        if (has_neg) {
                            for (int q = 0; q < M; ++q) {
                                ncr += vnr[q] * ck[q];
                                nci += vni[q] * ck[q];
                            }
                        }
                        hp_r[kh] = pcr;
                        hp_i[kh] = pci;
                        hn_r[kh] = ncr;
                        hn_i[kh] = nci;
                    }

                    for (int m = -p; m <= p; ++m) {
                        const int am = abs(m);
                        int k = m % M;
                        if (k < 0)
                            k += M;
                        const double ev_r = hp_r[k] + hn_r[k];
                        const double ev_i = hp_i[k] + hn_i[k];
                        const double od_r = hp_r[k] - hn_r[k];
                        const double od_i = hp_i[k] - hn_i[k];
                        const double *Qr =
                            qe2l_r + ((size_t)am * n_rad + j) * (p + 1);
                        const double *Qi =
                            qe2l_i + ((size_t)am * n_rad + j) * (p + 1);
                        for (int n = am; n <= p; n += 2) {
                            const int id = _sh_idx(n, m);
                            lrot_r[id] += Qr[n] * ev_r - Qi[n] * ev_i;
                            lrot_i[id] += Qr[n] * ev_i + Qi[n] * ev_r;
                        }
                        for (int n = am + 1; n <= p; n += 2) {
                            const int id = _sh_idx(n, m);
                            lrot_r[id] += Qr[n] * od_r - Qi[n] * od_i;
                            lrot_i[id] += Qr[n] * od_i + Qi[n] * od_r;
                        }
                    }
                }

                double *lt_r = l_r + (size_t)t * nmodes;
                double *lt_i = l_i + (size_t)t * nmodes;
                if (use_rot) {
                    _apply_complex_wigner(p, rot_r, rot_i, rot_off, 1, lrot_r,
                                          lrot_i, lout_r, lout_i);
                    for (int k = 0; k < nmodes; ++k) {
                        lt_r[k] += lout_r[k];
                        lt_i[k] += lout_i[k];
                    }
                } else {
                    for (int k = 0; k < nmodes; ++k) {
                        lt_r[k] += lrot_r[k];
                        lt_i[k] += lrot_i[k];
                    }
                }
            }
        }
        free(a2_r);
        free(a2_i);
        free(a3_r);
        free(a3_i);
        free(vp_r);
        free(vp_i);
        free(vn_r);
        free(vn_i);
        free(hp_r);
        free(hp_i);
        free(hn_r);
        free(hn_i);
        free(lrot_r);
        free(lrot_i);
        free(lout_r);
        free(lout_i);
    }

    free(dft_c);
    free(dft_s);
    free(dft_off);
    free(dft_klim);
    free(wp_r);
    free(wp_i);
    free(wn_r);
    free(wn_i);
    return alloc_err ? -1 : 0;
}

/* -------------------------------------------------------------------------
 * G. High-Frequency Rokhlin 3D Spherical Signatures
 *    - Zero-table L1-resident Clenshaw T_L diagonal M2L
 *    - Exact Stockham azimuthal FFT + Equatorial-Symmetric Legendre M2M / L2L
 *    - Exact Low-to-High & High-to-Low Crossover Bridge
 *    - High-Freq P2M, L2P, List 3, and List 4
 * ------------------------------------------------------------------------- */

/* High-frequency M2M: child signature (n_th_c, n_ph_c) -> parent signature (n_th_p,
 * n_ph_p) Uses exact 5-smooth Stockham azimuthal FFT + equatorial-symmetric
 * Legendre polar interp
 * + 8-child phase shift exp(-i k s_hat . delta_c). */
int32_t eval_m2m_high_3d_c(int32_t n_parents, const int32_t *parent_children_loc,
                       int32_t L_c, int32_t n_th_c, int32_t n_ph_c,
                       int32_t n_th_p, int32_t n_ph_p,
                       const double *i_even,
                       const double *i_odd, /* (L_c+1, half_p, half_c) */
                       const double *sh_r,
                       const double *sh_i, /* (8, n_dir_p): exp(-i k s . delta) */
                       const double *fc_r, const double *fc_i, double *fp_r,
                       double *fp_i, int32_t num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int half_c = n_th_c / 2;
    const int half_p = n_th_p / 2;
    const int n_dir_c = n_th_c * n_ph_c;
    const int n_dir_p = n_th_p * n_ph_p;
    const int stride_m = half_p * half_c;
    const double inv_nph_c = 1.0 / (double)n_ph_c;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *spec_c_r =
            (double *)malloc((size_t)n_th_c * n_ph_c * sizeof(double));
        double *spec_c_i =
            (double *)malloc((size_t)n_th_c * n_ph_c * sizeof(double));
        double *spec_p_r =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_p_i =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *row_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *row_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *ev_r = (double *)malloc((size_t)half_c * sizeof(double));
        double *ev_i = (double *)malloc((size_t)half_c * sizeof(double));
        double *od_r = (double *)malloc((size_t)half_c * sizeof(double));
        double *od_i = (double *)malloc((size_t)half_c * sizeof(double));

        if (!spec_c_r || !spec_c_i || !spec_p_r || !spec_p_i || !row_r || !row_i ||
            !tmp_r || !tmp_i || !ev_r || !ev_i || !od_r || !od_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t pi = 0; pi < n_parents; ++pi) {
                double *out_pr = fp_r + (size_t)pi * n_dir_p;
                double *out_pi = fp_i + (size_t)pi * n_dir_p;
                const int32_t *ch = parent_children_loc + (size_t)pi * 8;

                for (int oct = 0; oct < 8; ++oct) {
                    const int32_t cloc = ch[oct];
                    if (cloc < 0)
                        continue;
                    const double *src_r = fc_r + (size_t)cloc * n_dir_c;
                    const double *src_i = fc_i + (size_t)cloc * n_dir_c;

                    /* 1. Forward azimuthal FFT per child theta row */
                    for (int it = 0; it < n_th_c; ++it) {
                        _fft_235_stockham(n_ph_c, src_r + it * n_ph_c,
                                          src_i + it * n_ph_c,
                                          spec_c_r + it * n_ph_c,
                                          spec_c_i + it * n_ph_c, tmp_r, tmp_i, -1);
                    }

                    /* 2. Exact Legendre polar interpolation per azimuthal mode m in
                     * [-L_c, L_c] */
                    memset(spec_p_r, 0, (size_t)n_th_p * n_ph_p * sizeof(double));
                    memset(spec_p_i, 0, (size_t)n_th_p * n_ph_p * sizeof(double));
                    for (int m = -L_c; m <= L_c; ++m) {
                        const int am = abs(m);
                        const int bc = (m >= 0) ? m : (n_ph_c + m);
                        const int bp = (m >= 0) ? m : (n_ph_p + m);
                        for (int j = 0; j < half_c; ++j) {
                            const double ar = spec_c_r[j * n_ph_c + bc] * inv_nph_c;
                            const double ai = spec_c_i[j * n_ph_c + bc] * inv_nph_c;
                            const double br =
                                spec_c_r[(n_th_c - 1 - j) * n_ph_c + bc] *
                                inv_nph_c;
                            const double bi =
                                spec_c_i[(n_th_c - 1 - j) * n_ph_c + bc] *
                                inv_nph_c;
                            ev_r[j] = 0.5 * (ar + br);
                            ev_i[j] = 0.5 * (ai + bi);
                            od_r[j] = 0.5 * (ar - br);
                            od_i[j] = 0.5 * (ai - bi);
                        }
                        const double *Ie = i_even + (size_t)am * stride_m;
                        const double *Io = i_odd + (size_t)am * stride_m;
                        for (int i = 0; i < half_p; ++i) {
                            const double *re = Ie + i * half_c;
                            const double *ro = Io + i * half_c;
                            double yer = 0.0, yei = 0.0, yor = 0.0, yoi = 0.0;
                            for (int j = 0; j < half_c; ++j) {
                                yer += re[j] * ev_r[j];
                                yei += re[j] * ev_i[j];
                                yor += ro[j] * od_r[j];
                                yoi += ro[j] * od_i[j];
                            }
                            spec_p_r[i * n_ph_p + bp] = yer + yor;
                            spec_p_i[i * n_ph_p + bp] = yei + yoi;
                            spec_p_r[(n_th_p - 1 - i) * n_ph_p + bp] = yer - yor;
                            spec_p_i[(n_th_p - 1 - i) * n_ph_p + bp] = yei - yoi;
                        }
                    }

                    /* 3. Unnormalized inverse azimuthal FFT + octant phase shift &
                     * accumulate */
                    const double *shr = sh_r + (size_t)oct * n_dir_p;
                    const double *shi = sh_i + (size_t)oct * n_dir_p;
                    for (int it = 0; it < n_th_p; ++it) {
                        _fft_235_stockham(n_ph_p, spec_p_r + it * n_ph_p,
                                          spec_p_i + it * n_ph_p, row_r, row_i,
                                          tmp_r, tmp_i, +1);
                        const int base = it * n_ph_p;
                        for (int q = 0; q < n_ph_p; ++q) {
                            const double xr = row_r[q], xi = row_i[q];
                            const double sr = shr[base + q], si = shi[base + q];
                            out_pr[base + q] += xr * sr - xi * si;
                            out_pi[base + q] += xr * si + xi * sr;
                        }
                    }
                }
            }
        }
        free(spec_c_r);
        free(spec_c_i);
        free(spec_p_r);
        free(spec_p_i);
        free(row_r);
        free(row_i);
        free(tmp_r);
        free(tmp_i);
        free(ev_r);
        free(ev_i);
        free(od_r);
        free(od_i);
    }
    return alloc_err ? -1 : 0;
}

/* High-frequency L2L (exact algebraic adjoint of M2M):
 * parent signature G_p -> child signature G_c.
 * Note: an_even/an_odd are (L_c+1, half_c, half_p) = (I_even/w_c)^T, (I_odd/w_c)^T
 * scaled by w_th_p / n_ph_p so no extra weights needed inside inner loop! */
int32_t eval_l2l_high_3d_c(int32_t n_children, const int32_t *child_parent_loc,
                       const int32_t *child_oct, int32_t L_c, int32_t n_th_c,
                       int32_t n_ph_c,
                       int32_t n_th_p, int32_t n_ph_p, const double *an_even,
                       const double *an_odd, /* (L_c+1, half_c, half_p) */
                       const double *sh_r,
                       const double *sh_i, /* (8, n_dir_p): exp(+i k s . delta) */
                       const double *gp_r, const double *gp_i, double *gc_r,
                       double *gc_i, int32_t num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int half_c = n_th_c / 2;
    const int half_p = n_th_p / 2;
    const int n_dir_c = n_th_c * n_ph_c;
    const int n_dir_p = n_th_p * n_ph_p;
    const int stride_m = half_c * half_p;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *spec_p_r =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_p_i =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_c_r =
            (double *)malloc((size_t)n_th_c * n_ph_c * sizeof(double));
        double *spec_c_i =
            (double *)malloc((size_t)n_th_c * n_ph_c * sizeof(double));
        double *row_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *row_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *ev_r = (double *)malloc((size_t)half_p * sizeof(double));
        double *ev_i = (double *)malloc((size_t)half_p * sizeof(double));
        double *od_r = (double *)malloc((size_t)half_p * sizeof(double));
        double *od_i = (double *)malloc((size_t)half_p * sizeof(double));

        if (!spec_p_r || !spec_p_i || !spec_c_r || !spec_c_i || !row_r || !row_i ||
            !tmp_r || !tmp_i || !ev_r || !ev_i || !od_r || !od_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t ci = 0; ci < n_children; ++ci) {
                const int32_t ploc = child_parent_loc[ci];
                if (ploc < 0)
                    continue;
                const int oct = child_oct[ci];
                const double *src_r = gp_r + (size_t)ploc * n_dir_p;
                const double *src_i = gp_i + (size_t)ploc * n_dir_p;
                const double *shr = sh_r + (size_t)oct * n_dir_p;
                const double *shi = sh_i + (size_t)oct * n_dir_p;

                /* 1. Multiply parent G_p by exp(+i k s . delta) and run azimuthal
                 * IFFT (+1) */
                for (int it = 0; it < n_th_p; ++it) {
                    const int base = it * n_ph_p;
                    for (int q = 0; q < n_ph_p; ++q) {
                        const double gr = src_r[base + q], gi = src_i[base + q];
                        const double sr = shr[base + q], si = shi[base + q];
                        row_r[q] = gr * sr - gi * si;
                        row_i[q] = gr * si + gi * sr;
                    }
                    _fft_235_stockham(n_ph_p, row_r, row_i, spec_p_r + base,
                                      spec_p_i + base, tmp_r, tmp_i, +1);
                }

                /* 2. Exact transpose Legendre polar anterpolation */
                memset(spec_c_r, 0, (size_t)n_th_c * n_ph_c * sizeof(double));
                memset(spec_c_i, 0, (size_t)n_th_c * n_ph_c * sizeof(double));
                for (int m = -L_c; m <= L_c; ++m) {
                    const int am = abs(m);
                    const int bp = (m >= 0) ? m : (n_ph_p + m);
                    const int bc = (m >= 0) ? m : (n_ph_c + m);
                    for (int i = 0; i < half_p; ++i) {
                        const double ar = spec_p_r[i * n_ph_p + bp];
                        const double ai = spec_p_i[i * n_ph_p + bp];
                        const double br = spec_p_r[(n_th_p - 1 - i) * n_ph_p + bp];
                        const double bi = spec_p_i[(n_th_p - 1 - i) * n_ph_p + bp];
                        ev_r[i] = 0.5 * (ar + br);
                        ev_i[i] = 0.5 * (ai + bi);
                        od_r[i] = 0.5 * (ar - br);
                        od_i[i] = 0.5 * (ai - bi);
                    }
                    const double *Ae = an_even + (size_t)am * stride_m;
                    const double *Ao = an_odd + (size_t)am * stride_m;
                    for (int j = 0; j < half_c; ++j) {
                        const double *re = Ae + j * half_p;
                        const double *ro = Ao + j * half_p;
                        double yer = 0.0, yei = 0.0, yor = 0.0, yoi = 0.0;
                        for (int i = 0; i < half_p; ++i) {
                            yer += re[i] * ev_r[i];
                            yei += re[i] * ev_i[i];
                            yor += ro[i] * od_r[i];
                            yoi += ro[i] * od_i[i];
                        }
                        spec_c_r[j * n_ph_c + bc] = yer + yor;
                        spec_c_i[j * n_ph_c + bc] = yei + yoi;
                        spec_c_r[(n_th_c - 1 - j) * n_ph_c + bc] = yer - yor;
                        spec_c_i[(n_th_c - 1 - j) * n_ph_c + bc] = yei - yoi;
                    }
                }

                /* 3. Forward azimuthal FFT (-1) into child G_c */
                double *out_r = gc_r + (size_t)ci * n_dir_c;
                double *out_i = gc_i + (size_t)ci * n_dir_c;
                for (int it = 0; it < n_th_c; ++it) {
                    const int base = it * n_ph_c;
                    _fft_235_stockham(n_ph_c, spec_c_r + base, spec_c_i + base,
                                      row_r, row_i, tmp_r, tmp_i, -1);
                    for (int q = 0; q < n_ph_c; ++q) {
                        out_r[base + q] += row_r[q];
                        out_i[base + q] += row_i[q];
                    }
                }
            }
        }
        free(spec_p_r);
        free(spec_p_i);
        free(spec_c_r);
        free(spec_c_i);
        free(row_r);
        free(row_i);
        free(tmp_r);
        free(tmp_i);
        free(ev_r);
        free(ev_i);
        free(od_r);
        free(od_i);
    }
    return alloc_err ? -1 : 0;
}

/* Exact Upward Crossover Bridge: low-freq child M_tilde -> high-freq parent F_p
 * B_r/i[m, i, n] = (-i)^n * (k * s_c)^n / (2n-1)!! * tilde_P_n^m(cos theta_p[i])
 * for i = 0..half_p-1, n = 0..p_c. */
int32_t eval_low_to_high_m2m_3d_c(
    int32_t n_parents, const int32_t *parent_children_loc, int32_t p_c,
    int32_t n_th_p,
    int32_t n_ph_p, const double *b_r,
    const double *b_i,                      /* ((p_c+1) * half_p * (p_c+1)) */
    const double *sh_r, const double *sh_i, /* (8, n_dir_p): exp(-i k s . delta) */
    const double *mc_r, const double *mc_i, double *fp_r, double *fp_i,
    int32_t num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes_c = (p_c + 1) * (p_c + 1);
    const int half_p = n_th_p / 2;
    const int n_dir_p = n_th_p * n_ph_p;
    const int stride_m = half_p * (p_c + 1);
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *spec_p_r =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_p_i =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *row_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *row_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_i = (double *)malloc((size_t)n_ph_p * sizeof(double));

        if (!spec_p_r || !spec_p_i || !row_r || !row_i || !tmp_r || !tmp_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t pi = 0; pi < n_parents; ++pi) {
                double *out_pr = fp_r + (size_t)pi * n_dir_p;
                double *out_pi = fp_i + (size_t)pi * n_dir_p;
                const int32_t *ch = parent_children_loc + (size_t)pi * 8;

                for (int oct = 0; oct < 8; ++oct) {
                    const int32_t cloc = ch[oct];
                    if (cloc < 0)
                        continue;
                    const double *mr = mc_r + (size_t)cloc * nmodes_c;
                    const double *mi = mc_i + (size_t)cloc * nmodes_c;

                    memset(spec_p_r, 0, (size_t)n_th_p * n_ph_p * sizeof(double));
                    memset(spec_p_i, 0, (size_t)n_th_p * n_ph_p * sizeof(double));

                    for (int m = -p_c; m <= p_c; ++m) {
                        const int am = abs(m);
                        int bp = m % n_ph_p;
                        if (bp < 0)
                            bp += n_ph_p;
                        const double *Br = b_r + (size_t)am * stride_m;
                        const double *Bi = b_i + (size_t)am * stride_m;
                        for (int i = 0; i < half_p; ++i) {
                            const double *rr = Br + i * (p_c + 1);
                            const double *ri = Bi + i * (p_c + 1);
                            double ev_r = 0.0, ev_i = 0.0, od_r = 0.0, od_i = 0.0;
                            for (int n = am; n <= p_c; n += 2) {
                                const int id = _sh_idx(n, m);
                                ev_r += rr[n] * mr[id] - ri[n] * mi[id];
                                ev_i += rr[n] * mi[id] + ri[n] * mr[id];
                            }
                            for (int n = am + 1; n <= p_c; n += 2) {
                                const int id = _sh_idx(n, m);
                                od_r += rr[n] * mr[id] - ri[n] * mi[id];
                                od_i += rr[n] * mi[id] + ri[n] * mr[id];
                            }
                            spec_p_r[i * n_ph_p + bp] += ev_r + od_r;
                            spec_p_i[i * n_ph_p + bp] += ev_i + od_i;
                            spec_p_r[(n_th_p - 1 - i) * n_ph_p + bp] += ev_r - od_r;
                            spec_p_i[(n_th_p - 1 - i) * n_ph_p + bp] += ev_i - od_i;
                        }
                    }

                    const double *shr = sh_r + (size_t)oct * n_dir_p;
                    const double *shi = sh_i + (size_t)oct * n_dir_p;
                    for (int it = 0; it < n_th_p; ++it) {
                        const int base = it * n_ph_p;
                        _fft_235_stockham(n_ph_p, spec_p_r + base, spec_p_i + base,
                                          row_r, row_i, tmp_r, tmp_i, +1);
                        for (int q = 0; q < n_ph_p; ++q) {
                            const double xr = row_r[q], xi = row_i[q];
                            const double sr = shr[base + q], si = shi[base + q];
                            out_pr[base + q] += xr * sr - xi * si;
                            out_pi[base + q] += xr * si + xi * sr;
                        }
                    }
                }
            }
        }
        free(spec_p_r);
        free(spec_p_i);
        free(row_r);
        free(row_i);
        free(tmp_r);
        free(tmp_i);
    }
    return alloc_err ? -1 : 0;
}

/* Exact Downward Crossover Bridge: high-freq parent G_p -> low-freq child L_tilde_c
 * A_r/i[m, n, i] = i^n * (k * s_c)^n / (2n-1)!! * w_th_p[i] * (2pi/n_ph_p) *
 * tilde_P_n^m(cos theta_p[i]) */
int32_t eval_high_to_low_l2l_3d_c(
    int32_t n_children, const int32_t *child_parent_loc, const int32_t *child_oct,
    int32_t p_c, int32_t n_th_p, int32_t n_ph_p, const double *a_r,
    const double *a_i,                      /* ((p_c+1) * (p_c+1) * half_p) */
    const double *sh_r, const double *sh_i, /* (8, n_dir_p): exp(+i k s . delta) */
    const double *gp_r, const double *gp_i, double *lc_r, double *lc_i,
    int32_t num_threads) {
    const int nt = _resolve_threads(num_threads);
    const int nmodes_c = (p_c + 1) * (p_c + 1);
    const int half_p = n_th_p / 2;
    const int n_dir_p = n_th_p * n_ph_p;
    const int stride_m = (p_c + 1) * half_p;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *spec_p_r =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *spec_p_i =
            (double *)malloc((size_t)n_th_p * n_ph_p * sizeof(double));
        double *row_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *row_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_r = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *tmp_i = (double *)malloc((size_t)n_ph_p * sizeof(double));
        double *ev_r = (double *)malloc((size_t)half_p * sizeof(double));
        double *ev_i = (double *)malloc((size_t)half_p * sizeof(double));
        double *od_r = (double *)malloc((size_t)half_p * sizeof(double));
        double *od_i = (double *)malloc((size_t)half_p * sizeof(double));

        if (!spec_p_r || !spec_p_i || !row_r || !row_i || !tmp_r || !tmp_i ||
            !ev_r || !ev_i || !od_r || !od_i) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
#pragma omp for schedule(dynamic, 2)
            for (int32_t ci = 0; ci < n_children; ++ci) {
                const int32_t ploc = child_parent_loc[ci];
                if (ploc < 0)
                    continue;
                const int oct = child_oct[ci];
                const double *src_r = gp_r + (size_t)ploc * n_dir_p;
                const double *src_i = gp_i + (size_t)ploc * n_dir_p;
                const double *shr = sh_r + (size_t)oct * n_dir_p;
                const double *shi = sh_i + (size_t)oct * n_dir_p;

                for (int it = 0; it < n_th_p; ++it) {
                    const int base = it * n_ph_p;
                    for (int q = 0; q < n_ph_p; ++q) {
                        const double gr = src_r[base + q], gi = src_i[base + q];
                        const double sr = shr[base + q], si = shi[base + q];
                        row_r[q] = gr * sr - gi * si;
                        row_i[q] = gr * si + gi * sr;
                    }
                    /* Forward azimuthal FFT (-1): sum_q exp(-i m phi_q) * (exp(+ik
                     * s.delta) G_p) */
                    _fft_235_stockham(n_ph_p, row_r, row_i, spec_p_r + base,
                                      spec_p_i + base, tmp_r, tmp_i, -1);
                }

                double *out_r = lc_r + (size_t)ci * nmodes_c;
                double *out_i = lc_i + (size_t)ci * nmodes_c;

                for (int m = -p_c; m <= p_c; ++m) {
                    const int am = abs(m);
                    int bp = m % n_ph_p;
                    if (bp < 0)
                        bp += n_ph_p;
                    for (int i = 0; i < half_p; ++i) {
                        const double ar = spec_p_r[i * n_ph_p + bp];
                        const double ai = spec_p_i[i * n_ph_p + bp];
                        const double br = spec_p_r[(n_th_p - 1 - i) * n_ph_p + bp];
                        const double bi = spec_p_i[(n_th_p - 1 - i) * n_ph_p + bp];
                        ev_r[i] = ar + br;
                        ev_i[i] = ai + bi;
                        od_r[i] = ar - br;
                        od_i[i] = ai - bi;
                    }
                    const double *Ar = a_r + (size_t)am * stride_m;
                    const double *Ai = a_i + (size_t)am * stride_m;
                    for (int n = am; n <= p_c; ++n) {
                        const double *rr = Ar + n * half_p;
                        const double *ri = Ai + n * half_p;
                        const double *vr = (((n - am) & 1) == 0) ? ev_r : od_r;
                        const double *vi = (((n - am) & 1) == 0) ? ev_i : od_i;
                        double sr = 0.0, si = 0.0;
                        for (int i = 0; i < half_p; ++i) {
                            sr += rr[i] * vr[i] - ri[i] * vi[i];
                            si += rr[i] * vi[i] + ri[i] * vr[i];
                        }
                        const int id = _sh_idx(n, m);
                        out_r[id] += sr;
                        out_i[id] += si;
                    }
                }
            }
        }
        free(spec_p_r);
        free(spec_p_i);
        free(row_r);
        free(row_i);
        free(tmp_r);
        free(tmp_i);
        free(ev_r);
        free(ev_i);
        free(od_r);
        free(od_i);
    }
    return alloc_err ? -1 : 0;
}

/* Helper: upward spherical Hankel h_ell^(1)(z) for ell = 0..L_max */
static void _eval_sph_hankel1_up(int L, double zr, double zi, double *hr,
                                 double *hi) {
    /* h_0^(1)(z) = -i * exp(i z) / z */
    double sr, cr;
    _sincos_d(zr, &sr, &cr);
    double damp = (zi == 0.0) ? 1.0 : exp(-zi);
    /* -i * (cr + i sr) = sr - i cr */
    const double nr = damp * sr;
    const double ni = -damp * cr;
    const double inv_z2 = 1.0 / (zr * zr + zi * zi);
    const double inv_zr = zr * inv_z2;
    const double inv_zi = -zi * inv_z2;
    hr[0] = nr * inv_zr - ni * inv_zi;
    hi[0] = nr * inv_zi + ni * inv_zr;
    if (L == 0)
        return;
    /* h_1^(1)(z) = h_0^(1)(z) * (1/z - i) */
    const double f1r = inv_zr;
    const double f1i = inv_zi - 1.0;
    hr[1] = hr[0] * f1r - hi[0] * f1i;
    hi[1] = hr[0] * f1i + hi[0] * f1r;
    for (int ell = 2; ell <= L; ++ell) {
        const double m = (double)(2 * ell - 1);
        const double cr_ = m * inv_zr;
        const double ci_ = m * inv_zi;
        hr[ell] = (cr_ * hr[ell - 1] - ci_ * hi[ell - 1]) - hr[ell - 2];
        hi[ell] = (cr_ * hi[ell - 1] + ci_ * hr[ell - 1]) - hi[ell - 2];
    }
}

/* High-frequency List 3 (M2P) from high-freq source box F_S to target leaf points
 * Uses Clenshaw T_{L_eff} with automatic P2P fallback if |h_{L_eff}(k d)| > 1e4 */
int32_t eval_list3_high_3d_c(
    int32_t n_tgt_leaves, const int32_t *tgt_leaf_ids, const int32_t *l3_ptr,
    const int32_t *l3_src_box_ids, const int32_t *l3_src_loc_ids,
    const int32_t *src_start, const int32_t *src_end, const int32_t *tgt_start,
    const int32_t *tgt_end, const double *cx, const double *cy, const double *cz,
    const double *sx, const double *sy, const double *sz, const double *tx,
    const double *ty, const double *tz, int32_t has_chg, const double *cr_s,
    const double *ci_s, int32_t has_dip, const double *pxr, const double *pxi,
    const double *pyr, const double *pyi, const double *pzr, const double *pzi,
    double kr, double ki, int32_t L_eff, int32_t n_dir, const double *dir_x,
    const double *dir_y, const double *dir_z, const double *weights, int32_t pg,
    int32_t num_threads, const double *f_r, const double *f_i, double *pot_r,
    double *pot_i, double *gx_r, double *gx_i, double *gy_r, double *gy_i,
    double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);
    const int n_ell = L_eff + 1;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *hr = (double *)malloc((size_t)n_ell * sizeof(double));
        double *hi = (double *)malloc((size_t)n_ell * sizeof(double));
        double *cr = (double *)malloc((size_t)n_ell * sizeof(double));
        double *ci = (double *)malloc((size_t)n_ell * sizeof(double));
        double *ar = (double *)malloc((size_t)n_ell * sizeof(double));
        double *br = (double *)malloc((size_t)n_ell * sizeof(double));
        if (!hr || !hi || !cr || !ci || !ar || !br) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
            for (int idx = 0; idx < n_ell; ++idx) {
                int ell = L_eff - idx;
                ar[idx] = (double)(2 * ell + 1) / (double)(ell + 1);
                br[idx] = (double)(ell + 1) / (double)(ell + 2);
            }
#pragma omp for schedule(dynamic, 2)
            for (int32_t ti = 0; ti < n_tgt_leaves; ++ti) {
                const int32_t tb = tgt_leaf_ids[ti];
                const int32_t ts = tgt_start[tb];
                const int32_t te = tgt_end[tb];
                const int32_t p0 = l3_ptr[ti];
                const int32_t p1 = l3_ptr[ti + 1];
                if (ts >= te || p0 >= p1)
                    continue;

                for (int32_t e = p0; e < p1; ++e) {
                    const int32_t sb = l3_src_box_ids[e];
                    const int32_t sloc = l3_src_loc_ids[e];
                    const double bx = cx[sb], by = cy[sb], bz = cz[sb];
                    const double *fsr = f_r + (size_t)sloc * n_dir;
                    const double *fsi = f_i + (size_t)sloc * n_dir;

                    for (int32_t i = ts; i < te; ++i) {
                        const double dx = tx[i] - bx;
                        const double dy = ty[i] - by;
                        const double dz = tz[i] - bz;
                        const double dist = sqrt(dx * dx + dy * dy + dz * dz);
                        _eval_sph_hankel1_up(L_eff, kr * dist, ki * dist, hr, hi);
                        double max_h = fabs(hr[L_eff]) + fabs(hi[L_eff]);
                        if (max_h > 1e4 || !isfinite(max_h)) {
                            /* Safe exact P2P fallback when target is inside Hankel
                             * turning point */
                            double pr = 0.0, pi = 0.0;
                            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0,
                                   gzr = 0.0, gzi = 0.0;
                            const int32_t ss = src_start[sb], se = src_end[sb];
                            for (int32_t j = ss; j < se; ++j) {
                                const double rx = tx[i] - sx[j];
                                const double ry = ty[i] - sy[j];
                                const double rz = tz[i] - sz[j];
                                const double r2 = rx * rx + ry * ry + rz * rz;
                                if (r2 == 0.0)
                                    continue;
                                _p2p_pair_accumulate(
                                    rx, ry, rz, r2, kr, ki, is_real_k, has_chg,
                                    has_chg ? cr_s[j] : 0.0,
                                    has_chg ? ci_s[j] : 0.0, has_dip,
                                    has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                                    has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                                    has_dip ? pzr[j] : 0.0, has_dip ? pzi[j] : 0.0,
                                    pg, &pr, &pi, &gxr, &gxi, &gyr, &gyi, &gzr,
                                    &gzi);
                            }
                            pot_r[i] += pr;
                            pot_i[i] += pi;
                            if (pg == 2) {
                                gx_r[i] += gxr;
                                gx_i[i] += gxi;
                                gy_r[i] += gyr;
                                gy_i[i] += gyi;
                                gz_r[i] += gzr;
                                gz_i[i] += gzi;
                            }
                            continue;
                        }

                        /* Build reversed Clenshaw coeffs c_ell = (ik/(4pi)) * i^ell
                         * * (2ell+1) * h_ell */
                        const double inv_4pi =
                            0.079577471545947667884441881686257181;
                        const double ikr = -ki * inv_4pi;
                        const double iki = kr * inv_4pi;
                        for (int idx = 0; idx < n_ell; ++idx) {
                            int ell = L_eff - idx;
                            double w_ = (double)(2 * ell + 1);
                            /* i^ell * (hr + i hi) */
                            double pr_, pi_;
                            int rem = ell & 3;
                            if (rem == 0) {
                                pr_ = hr[ell];
                                pi_ = hi[ell];
                            } else if (rem == 1) {
                                pr_ = -hi[ell];
                                pi_ = hr[ell];
                            } else if (rem == 2) {
                                pr_ = -hr[ell];
                                pi_ = -hi[ell];
                            } else {
                                pr_ = hi[ell];
                                pi_ = -hr[ell];
                            }
                            cr[idx] = w_ * (ikr * pr_ - iki * pi_);
                            ci[idx] = w_ * (ikr * pi_ + iki * pr_);
                        }

                        const double inv_d = 1.0 / dist;
                        const double dxh = dx * inv_d, dyh = dy * inv_d,
                                     dzh = dz * inv_d;
                        double pr = 0.0, pi = 0.0;
                        double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0,
                               gzr = 0.0, gzi = 0.0;

                        for (int d = 0; d < n_dir; ++d) {
                            const double mu =
                                dir_x[d] * dxh + dir_y[d] * dyh + dir_z[d] * dzh;
                            double b1r = 0.0, b1i = 0.0, b2r = 0.0, b2i = 0.0;
                            for (int idx = 0; idx < n_ell; ++idx) {
                                const double am = ar[idx] * mu;
                                const double bv = br[idx];
                                const double b0r = cr[idx] + am * b1r - bv * b2r;
                                const double b0i = ci[idx] + am * b1i - bv * b2i;
                                b2r = b1r;
                                b2i = b1i;
                                b1r = b0r;
                                b1i = b0i;
                            }
                            const double wt = weights[d];
                            const double vr = wt * (b1r * fsr[d] - b1i * fsi[d]);
                            const double vi = wt * (b1r * fsi[d] + b1i * fsr[d]);
                            pr += vr;
                            pi += vi;
                            if (pg == 2) {
                                const double ikv_r = -ki * vr - kr * vi;
                                const double ikv_i = -ki * vi + kr * vr;
                                gxr += dir_x[d] * ikv_r;
                                gxi += dir_x[d] * ikv_i;
                                gyr += dir_y[d] * ikv_r;
                                gyi += dir_y[d] * ikv_i;
                                gzr += dir_z[d] * ikv_r;
                                gzi += dir_z[d] * ikv_i;
                            }
                        }
                        pot_r[i] += pr;
                        pot_i[i] += pi;
                        if (pg == 2) {
                            gx_r[i] += gxr;
                            gx_i[i] += gxi;
                            gy_r[i] += gyr;
                            gy_i[i] += gyi;
                            gz_r[i] += gzr;
                            gz_i[i] += gzi;
                        }
                    }
                }
            }
        }
        free(hr);
        free(hi);
        free(cr);
        free(ci);
        free(ar);
        free(br);
    }
    return alloc_err ? -1 : 0;
}

/* High-frequency List 4 (P2L) from coarser source leaves to high-freq target box
 * G_T Any source too close for L_eff (|h_{L_eff}| > 1e4) is evaluated directly at
 * targets in T! */
int32_t eval_list4_high_3d_c(
    int32_t n_tgt_boxes, const int32_t *tgt_box_ids, const int32_t *tgt_loc_ids,
    const int32_t *l4_ptr, const int32_t *l4_src_box_ids, const int32_t *src_start,
    const int32_t *src_end, const int32_t *tgt_start, const int32_t *tgt_end,
    const double *cx, const double *cy, const double *cz, const double *sx,
    const double *sy, const double *sz, const double *tx, const double *ty,
    const double *tz, int32_t has_chg, const double *cr_s, const double *ci_s,
    int32_t has_dip, const double *pxr, const double *pxi, const double *pyr,
    const double *pyi, const double *pzr, const double *pzi, double kr, double ki,
    int32_t L_eff, int32_t n_dir, const double *dir_x, const double *dir_y,
    const double *dir_z, int32_t pg, int32_t num_threads, double *g_r, double *g_i,
    double *pot_r, double *pot_i, double *gx_r, double *gx_i, double *gy_r,
    double *gy_i, double *gz_r, double *gz_i) {
    const int nt = _resolve_threads(num_threads);
    const int is_real_k = (ki == 0.0);
    const int n_ell = L_eff + 1;
    int alloc_err = 0;

#pragma omp parallel num_threads(nt)
    {
        double *hr = (double *)malloc((size_t)n_ell * sizeof(double));
        double *hi = (double *)malloc((size_t)n_ell * sizeof(double));
        double *cr = (double *)malloc((size_t)n_ell * sizeof(double));
        double *ci = (double *)malloc((size_t)n_ell * sizeof(double));
        double *ar = (double *)malloc((size_t)n_ell * sizeof(double));
        double *br = (double *)malloc((size_t)n_ell * sizeof(double));
        if (!hr || !hi || !cr || !ci || !ar || !br) {
#pragma omp atomic write
            alloc_err = 1;
        } else {
            for (int idx = 0; idx < n_ell; ++idx) {
                int ell = L_eff - idx;
                ar[idx] = (double)(2 * ell + 1) / (double)(ell + 1);
                br[idx] = (double)(ell + 1) / (double)(ell + 2);
            }
#pragma omp for schedule(dynamic, 2)
            for (int32_t ti = 0; ti < n_tgt_boxes; ++ti) {
                const int32_t p0 = l4_ptr[ti];
                const int32_t p1 = l4_ptr[ti + 1];
                if (p0 >= p1)
                    continue;
                const int32_t tb = tgt_box_ids[ti];
                const int32_t tloc = tgt_loc_ids[ti];
                const double bx = cx[tb], by = cy[tb], bz = cz[tb];
                double *gtr = g_r + (size_t)tloc * n_dir;
                double *gti = g_i + (size_t)tloc * n_dir;

                for (int32_t e = p0; e < p1; ++e) {
                    const int32_t sb = l4_src_box_ids[e];
                    const int32_t ss = src_start[sb], se = src_end[sb];
                    for (int32_t j = ss; j < se; ++j) {
                        /* d = c_T - y */
                        const double dx = bx - sx[j];
                        const double dy = by - sy[j];
                        const double dz = bz - sz[j];
                        const double dist = sqrt(dx * dx + dy * dy + dz * dz);
                        _eval_sph_hankel1_up(L_eff, kr * dist, ki * dist, hr, hi);
                        double max_h = fabs(hr[L_eff]) + fabs(hi[L_eff]);
                        if (max_h > 1e4 || !isfinite(max_h)) {
                            const int32_t ts = tgt_start[tb], te = tgt_end[tb];
                            for (int32_t i = ts; i < te; ++i) {
                                const double rx = tx[i] - sx[j];
                                const double ry = ty[i] - sy[j];
                                const double rz = tz[i] - sz[j];
                                const double r2 = rx * rx + ry * ry + rz * rz;
                                if (r2 == 0.0)
                                    continue;
                                double pr = 0.0, pi = 0.0;
                                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0,
                                       gzr = 0.0, gzi = 0.0;
                                _p2p_pair_accumulate(
                                    rx, ry, rz, r2, kr, ki, is_real_k, has_chg,
                                    has_chg ? cr_s[j] : 0.0,
                                    has_chg ? ci_s[j] : 0.0, has_dip,
                                    has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                                    has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                                    has_dip ? pzr[j] : 0.0, has_dip ? pzi[j] : 0.0,
                                    pg, &pr, &pi, &gxr, &gxi, &gyr, &gyi, &gzr,
                                    &gzi);
#pragma omp atomic
                                pot_r[i] += pr;
#pragma omp atomic
                                pot_i[i] += pi;
                                if (pg == 2) {
#pragma omp atomic
                                    gx_r[i] += gxr;
#pragma omp atomic
                                    gx_i[i] += gxi;
#pragma omp atomic
                                    gy_r[i] += gyr;
#pragma omp atomic
                                    gy_i[i] += gyi;
#pragma omp atomic
                                    gz_r[i] += gzr;
#pragma omp atomic
                                    gz_i[i] += gzi;
                                }
                            }
                            continue;
                        }

                        const double inv_4pi =
                            0.079577471545947667884441881686257181;
                        const double ikr = -ki * inv_4pi;
                        const double iki = kr * inv_4pi;
                        for (int idx = 0; idx < n_ell; ++idx) {
                            int ell = L_eff - idx;
                            double w_ = (double)(2 * ell + 1);
                            double pr_, pi_;
                            int rem = ell & 3;
                            if (rem == 0) {
                                pr_ = hr[ell];
                                pi_ = hi[ell];
                            } else if (rem == 1) {
                                pr_ = -hi[ell];
                                pi_ = hr[ell];
                            } else if (rem == 2) {
                                pr_ = -hr[ell];
                                pi_ = -hi[ell];
                            } else {
                                pr_ = hi[ell];
                                pi_ = -hr[ell];
                            }
                            cr[idx] = w_ * (ikr * pr_ - iki * pi_);
                            ci[idx] = w_ * (ikr * pi_ + iki * pr_);
                        }

                        const double inv_d = 1.0 / dist;
                        const double dxh = dx * inv_d, dyh = dy * inv_d,
                                     dzh = dz * inv_d;
                        const double qr = has_chg ? cr_s[j] : 0.0;
                        const double qi = has_chg ? ci_s[j] : 0.0;
                        const double x0 = has_dip ? pxr[j] : 0.0,
                                     x1 = has_dip ? pxi[j] : 0.0;
                        const double y0 = has_dip ? pyr[j] : 0.0,
                                     y1 = has_dip ? pyi[j] : 0.0;
                        const double z0 = has_dip ? pzr[j] : 0.0,
                                     z1 = has_dip ? pzi[j] : 0.0;

                        for (int d = 0; d < n_dir; ++d) {
                            const double mu =
                                dir_x[d] * dxh + dir_y[d] * dyh + dir_z[d] * dzh;
                            double b1r = 0.0, b1i = 0.0, b2r = 0.0, b2i = 0.0;
                            for (int idx = 0; idx < n_ell; ++idx) {
                                const double am = ar[idx] * mu;
                                const double bv = br[idx];
                                const double b0r = cr[idx] + am * b1r - bv * b2r;
                                const double b0i = ci[idx] + am * b1i - bv * b2i;
                                b2r = b1r;
                                b2i = b1i;
                                b1r = b0r;
                                b1i = b0i;
                            }
                            double wr = qr, wi = qi;
                            if (has_dip) {
                                const double sdp_r =
                                    dir_x[d] * x0 + dir_y[d] * y0 + dir_z[d] * z0;
                                const double sdp_i =
                                    dir_x[d] * x1 + dir_y[d] * y1 + dir_z[d] * z1;
                                wr += ki * sdp_r + kr * sdp_i;
                                wi += ki * sdp_i - kr * sdp_r;
                            }
                            gtr[d] += wr * b1r - wi * b1i;
                            gti[d] += wr * b1i + wi * b1r;
                        }
                    }
                }
            }
        }
        free(hr);
        free(hi);
        free(cr);
        free(ci);
        free(ar);
        free(br);
    }
    return alloc_err ? -1 : 0;
}

void set_omp_threads_3d_c(int32_t num_threads) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#else
    (void)num_threads;
#endif
}


"""


def _wideband_3d_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return exact AOT C ABI specifications for all 3D external helpers."""
    return (
        {
            "name": "test_fft_235_3d_c",
            "arg_names": ("n", "in_r", "in_i", "out_r", "out_i", "sign"),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "build_octree_3d_c",
            "arg_names": (
                "n_src",
                "sx",
                "sy",
                "sz",
                "n_tgt",
                "tx",
                "ty",
                "tz",
                "same_src_tgt",
                "root_cx",
                "root_cy",
                "root_cz",
                "root_size",
                "ncrit",
                "max_level",
                "src_perm",
                "tgt_perm",
                "out_n_boxes",
                "out_n_leaves",
                "out_max_level",
                "out_tree_handle",
            ),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int64 *",
            ),
            "restype": "int32",
        },
        {
            "name": "export_octree_3d_c",
            "arg_names": (
                "tree_handle",
                "parent",
                "level",
                "ix",
                "iy",
                "iz",
                "children",
                "is_leaf",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "cx",
                "cy",
                "cz",
                "size",
            ),
            "arg_dtypes": (
                "int64",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
        },
        {
            "name": "free_octree_3d_c",
            "arg_names": ("tree_handle",),
            "arg_dtypes": ("int64",),
        },
        {
            "name": "build_lists_3d_c",
            "arg_names": ("tree_handle", "out_lists_handle"),
            "arg_dtypes": ("int64", "int64 *"),
            "restype": "int32",
        },
        {
            "name": "get_list_counts_3d_c",
            "arg_names": ("lists_handle", "n1", "n2", "n3", "n4"),
            "arg_dtypes": ("int64", "int32 *", "int32 *", "int32 *", "int32 *"),
        },
        {
            "name": "export_lists_3d_c",
            "arg_names": (
                "lists_handle",
                "l1_tgt",
                "l1_src",
                "l2_tgt",
                "l2_src",
                "l3_tgt",
                "l3_src",
                "l4_tgt",
                "l4_src",
            ),
            "arg_dtypes": (
                "int64",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
            ),
        },
        {
            "name": "free_lists_3d_c",
            "arg_names": ("lists_handle",),
            "arg_dtypes": ("int64",),
        },
        {
            "name": "eval_p2p_list1_3d_c",
            "arg_names": (
                "n_tgt_leaves",
                "tgt_leaf_ids",
                "l1_ptr",
                "l1_src_boxes",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "sx",
                "sy",
                "sz",
                "tx",
                "ty",
                "tz",
                "has_chg",
                "cr",
                "ci",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
                "pzr",
                "pzi",
                "kr",
                "ki",
                "same_src_tgt",
                "pg",
                "num_threads",
                "pot_r",
                "pot_i",
                "gx_r",
                "gx_i",
                "gy_r",
                "gy_i",
                "gz_r",
                "gz_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "int32",
                "int32",
                "int32",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
        },
        {
            "name": "eval_direct_3d_c",
            "arg_names": (
                "n_src",
                "sx",
                "sy",
                "sz",
                "n_tgt",
                "tx",
                "ty",
                "tz",
                "has_self_skip",
                "self_skip",
                "has_chg",
                "cr",
                "ci",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
                "pzr",
                "pzi",
                "kr",
                "ki",
                "pg",
                "num_threads",
                "pot_r",
                "pot_i",
                "gx_r",
                "gx_i",
                "gy_r",
                "gy_i",
                "gz_r",
                "gz_i",
            ),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const int32 *",
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "int32",
                "int32",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
        },
        {
            "name": "eval_p2m_low_3d_c",
            "arg_names": (
                "n_leaves",
                "leaf_box_ids",
                "leaf_loc_ids",
                "src_start",
                "src_end",
                "cx",
                "cy",
                "cz",
                "sx",
                "sy",
                "sz",
                "has_chg",
                "cr",
                "ci",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
                "pzr",
                "pzi",
                "kr",
                "ki",
                "p",
                "rscale",
                "num_threads",
                "m_r",
                "m_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "int32",
                "double",
                "int32",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_l2p_low_3d_c",
            "arg_names": (
                "n_leaves",
                "leaf_box_ids",
                "leaf_loc_ids",
                "tgt_start",
                "tgt_end",
                "cx",
                "cy",
                "cz",
                "tx",
                "ty",
                "tz",
                "kr",
                "ki",
                "p",
                "rscale",
                "pg",
                "num_threads",
                "l_r",
                "l_i",
                "pot_r",
                "pot_i",
                "gx_r",
                "gx_i",
                "gy_r",
                "gy_i",
                "gz_r",
                "gz_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "int32",
                "double",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_list3_low_3d_c",
            "arg_names": (
                "n_tgt_leaves",
                "tgt_leaf_ids",
                "l3_ptr",
                "l3_src_box_ids",
                "l3_src_loc_ids",
                "tgt_start",
                "tgt_end",
                "cx",
                "cy",
                "cz",
                "tx",
                "ty",
                "tz",
                "kr",
                "ki",
                "p",
                "rscale",
                "pg",
                "num_threads",
                "m_r",
                "m_i",
                "pot_r",
                "pot_i",
                "gx_r",
                "gx_i",
                "gy_r",
                "gy_i",
                "gz_r",
                "gz_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "int32",
                "double",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_list4_low_3d_c",
            "arg_names": (
                "n_tgt_boxes",
                "tgt_box_ids",
                "tgt_loc_ids",
                "l4_ptr",
                "l4_src_box_ids",
                "src_start",
                "src_end",
                "cx",
                "cy",
                "cz",
                "sx",
                "sy",
                "sz",
                "has_chg",
                "cr",
                "ci",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
                "pzr",
                "pzi",
                "kr",
                "ki",
                "p",
                "rscale",
                "num_threads",
                "l_r",
                "l_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "int32",
                "double",
                "int32",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_m2m_low_3d_c",
            "arg_names": (
                "n_parents",
                "parent_children_loc",
                "p_p",
                "p_c",
                "phi_stride",
                "d_pos_flat",
                "d_neg_flat",
                "d_off",
                "c_phi_tab",
                "s_phi_tab",
                "coax_r",
                "coax_i",
                "mc_r",
                "mc_i",
                "mp_r",
                "mp_i",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_l2l_low_3d_c",
            "arg_names": (
                "n_children",
                "child_parent_loc",
                "child_oct",
                "p_p",
                "p_c",
                "phi_stride",
                "d_pos_flat",
                "d_neg_flat",
                "d_off",
                "c_phi_tab",
                "s_phi_tab",
                "coax_r",
                "coax_i",
                "lp_r",
                "lp_i",
                "lc_r",
                "lc_i",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_m2l_pw_axis_3d_c",
            "arg_names": (
                "n_boxes",
                "p",
                "use_rot",
                "rot_r",
                "rot_i",
                "rot_off",
                "n_rad",
                "n_dir",
                "ring_off",
                "ring_M",
                "cos_phi",
                "sin_phi",
                "qm2e_r",
                "qm2e_i",
                "qe2l_r",
                "qe2l_i",
                "t_uv_r",
                "t_uv_i",
                "t_w_r",
                "t_w_i",
                "pos_ptr",
                "pos_src",
                "pos_uv",
                "pos_dw",
                "neg_ptr",
                "neg_src",
                "neg_uv",
                "neg_dw",
                "m_r",
                "m_i",
                "l_r",
                "l_i",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const int32 *",
                "int32",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_m2m_high_3d_c",
            "arg_names": (
                "n_parents",
                "parent_children_loc",
                "L_c",
                "n_th_c",
                "n_ph_c",
                "n_th_p",
                "n_ph_p",
                "i_even",
                "i_odd",
                "sh_r",
                "sh_i",
                "fc_r",
                "fc_i",
                "fp_r",
                "fp_i",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "int32",
                "int32",
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_l2l_high_3d_c",
            "arg_names": (
                "n_children",
                "child_parent_loc",
                "child_oct",
                "L_c",
                "n_th_c",
                "n_ph_c",
                "n_th_p",
                "n_ph_p",
                "an_even",
                "an_odd",
                "sh_r",
                "sh_i",
                "gp_r",
                "gp_i",
                "gc_r",
                "gc_i",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "int32",
                "int32",
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_low_to_high_m2m_3d_c",
            "arg_names": (
                "n_parents",
                "parent_children_loc",
                "p_c",
                "n_th_p",
                "n_ph_p",
                "b_r",
                "b_i",
                "sh_r",
                "sh_i",
                "mc_r",
                "mc_i",
                "fp_r",
                "fp_i",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_high_to_low_l2l_3d_c",
            "arg_names": (
                "n_children",
                "child_parent_loc",
                "child_oct",
                "p_c",
                "n_th_p",
                "n_ph_p",
                "a_r",
                "a_i",
                "sh_r",
                "sh_i",
                "gp_r",
                "gp_i",
                "lc_r",
                "lc_i",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_list3_high_3d_c",
            "arg_names": (
                "n_tgt_leaves",
                "tgt_leaf_ids",
                "l3_ptr",
                "l3_src_box_ids",
                "l3_src_loc_ids",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "cx",
                "cy",
                "cz",
                "sx",
                "sy",
                "sz",
                "tx",
                "ty",
                "tz",
                "has_chg",
                "cr_s",
                "ci_s",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
                "pzr",
                "pzi",
                "kr",
                "ki",
                "L_eff",
                "n_dir",
                "dir_x",
                "dir_y",
                "dir_z",
                "weights",
                "pg",
                "num_threads",
                "f_r",
                "f_i",
                "pot_r",
                "pot_i",
                "gx_r",
                "gx_i",
                "gy_r",
                "gy_i",
                "gz_r",
                "gz_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_list4_high_3d_c",
            "arg_names": (
                "n_tgt_boxes",
                "tgt_box_ids",
                "tgt_loc_ids",
                "l4_ptr",
                "l4_src_box_ids",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "cx",
                "cy",
                "cz",
                "sx",
                "sy",
                "sz",
                "tx",
                "ty",
                "tz",
                "has_chg",
                "cr_s",
                "ci_s",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
                "pzr",
                "pzi",
                "kr",
                "ki",
                "L_eff",
                "n_dir",
                "dir_x",
                "dir_y",
                "dir_z",
                "pg",
                "num_threads",
                "g_r",
                "g_i",
                "pot_r",
                "pot_i",
                "gx_r",
                "gx_i",
                "gy_r",
                "gy_i",
                "gz_r",
                "gz_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "int32",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "set_omp_threads_3d_c",
            "arg_names": ("num_threads",),
            "arg_dtypes": ("int32",),
        },
    )


_EXT_LIB_LOCK_3D = threading.Lock()
_EXT_LIB_STATE_3D: dict[str, Any] = {"initialized": False, "handle": None}
_EXT_EXTRA_CFLAGS_3D: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)


def load_wideband_3d_aot_helpers() -> Any | None:
    """Compile (once, with SHA-256 disk cache) and load 3D AOT helper library."""
    if _EXT_LIB_STATE_3D["initialized"]:
        return _EXT_LIB_STATE_3D["handle"]
    with _EXT_LIB_LOCK_3D:
        if _EXT_LIB_STATE_3D["initialized"]:
            return _EXT_LIB_STATE_3D["handle"]
        key_bytes = (
            _WIDEBAND_3D_EXT_C_SOURCE + "|" + " ".join(_EXT_EXTRA_CFLAGS_3D)
        ).encode("utf-8")
        digest = hashlib.sha256(key_bytes).hexdigest()[:16]
        lib_name = f"volumential_wh3d_ext_{digest}"
        out_dir = default_aot_output_dir(f"wh3d_ext_{digest}", target="native")
        so_path = out_dir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}"
        manifest_path = out_dir / "manifest.json"
        handle: Any | None = None
        if so_path.is_file() and manifest_path.is_file():
            try:
                handle = load_verified_aot_library(
                    so_path, manifest_path=manifest_path, verify_sha256=True
                )
            except Exception:
                handle = None
        if handle is None:
            for omp, march in ((True, True), (False, True), (False, False)):
                try:
                    art = build_external_c_aot_library(
                        lib_name,
                        _WIDEBAND_3D_EXT_C_SOURCE,
                        _wideband_3d_ext_func_specs(),
                        output_dir=out_dir,
                        target="native",
                        extra_cflags=_EXT_EXTRA_CFLAGS_3D,
                        link_libs=("m",),
                        openmp=omp,
                        opt_level=3,
                        march_native=march,
                        description=(
                            "3D wideband Helmholtz FMM algorithmic helpers "
                            "(octree/lists, low-freq Wigner/PW, Stockham FFT, "
                            "List-3/4 Hankel)"
                        ),
                    )
                    handle = load_verified_aot_library(
                        Path(art.shared_lib_path),
                        manifest_path=Path(art.manifest_path),
                        verify_sha256=True,
                    )
                    break
                except Exception:
                    continue
        _EXT_LIB_STATE_3D["handle"] = handle
        _EXT_LIB_STATE_3D["initialized"] = True
        return _EXT_LIB_STATE_3D["handle"]


def wideband_3d_aot_helpers_available() -> bool:
    """Return ``True`` when the SHA-256 verified 3D AOT helper library loads."""
    return load_wideband_3d_aot_helpers() is not None


#: Explicit audit rationale for every external C99 symbol retained in
#: :class:`~loopty.backends.aot.AOTExternalCModule` (all pure array/loop
#: translation stages live as multi-target Loopty ``@kernel``s above).
EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {
    "test_fft_235_3d_c": (
        "Test entrypoint for mixed-radix 2/3/4/5 Stockham azimuthal FFT."
    ),
    "build_octree_3d_c": (
        "Dynamic heap-allocated adaptive octree builder returning opaque C handle."
    ),
    "export_octree_3d_c": (
        "Exports dynamic C struct arrays from opaque octree handle."
    ),
    "free_octree_3d_c": "Frees opaque heap-allocated C octree handle.",
    "build_lists_3d_c": (
        "Dynamic 64-bit hash-table 4-list builder returning opaque C handle."
    ),
    "get_list_counts_3d_c": "Reads dynamic 4-list counts from opaque C handle.",
    "export_lists_3d_c": "Exports dynamic 4-list CSR buffers from opaque C handle.",
    "free_lists_3d_c": "Frees opaque heap-allocated 4-list handle.",
    "eval_p2p_list1_3d_c": (
        "Dipole+charge List-1 P2P with Cody-Waite polynomial sincos "
        "(charge-only paths run via Loopty @kernel)."
    ),
    "eval_direct_3d_c": (
        "Dipole+charge direct 3D Helmholtz with Cody-Waite sincos "
        "(charge-only paths run via Loopty @kernel)."
    ),
    "eval_p2m_low_3d_c": (
        "Spherical Bessel Miller j_n(kr) + associated Legendre P_n^m recurrence."
    ),
    "eval_l2p_low_3d_c": (
        "Spherical Bessel Miller j_n(kr) + P_n^m + gradient derivative recurrence."
    ),
    "eval_list3_low_3d_c": (
        "Spherical Hankel h_n^(1)(kr) turning-point + P_n^m recurrence (List 3)."
    ),
    "eval_list4_low_3d_c": (
        "Spherical Hankel h_n^(1)(kr) turning-point + P_n^m recurrence (List 4)."
    ),
    "eval_m2m_low_3d_c": (
        "Quadratic SH indexing n^2+n+m with variable Wigner d_off[n] + malloc."
    ),
    "eval_l2l_low_3d_c": (
        "Quadratic SH indexing n^2+n+m with variable Wigner d_off[n] + malloc."
    ),
    "eval_m2l_pw_axis_3d_c": (
        "Fused 3-axis Wigner rotation + variable-ring plane-wave transfer + malloc."
    ),
    "eval_m2m_high_3d_c": (
        "Fused mixed-radix 2/3/4/5 Stockham FFT + Legendre interpolation + cache."
    ),
    "eval_l2l_high_3d_c": (
        "Fused mixed-radix 2/3/4/5 Stockham FFT + Legendre anterpolation + cache."
    ),
    "eval_low_to_high_m2m_3d_c": (
        "Quadratic SH to high-freq signature bridge via Stockham FFT + malloc."
    ),
    "eval_high_to_low_l2l_3d_c": (
        "High-freq signature to quadratic SH bridge via Stockham FFT + malloc."
    ),
    "eval_list3_high_3d_c": (
        "Adaptive List-3 high-frequency Hankel turning-point recurrence + fallback."
    ),
    "eval_list4_high_3d_c": (
        "Adaptive List-4 high-frequency Hankel turning-point recurrence + fallback."
    ),
    "set_omp_threads_3d_c": "OpenMP runtime omp_set_num_threads control.",
}


__all__ = [
    "EXTERNAL_C_HELPER_RATIONALE",
    "ROKHLIN_TILE_WIDTH",
    "direct_helmholtz_3d_kernel",
    "direct_helmholtz_grad_3d_kernel",
    "l2l_high_shift_mul_3d_kernel",
    "l2p_high_3d_kernel",
    "l2p_high_grad_3d_kernel",
    "load_wideband_3d_aot_helpers",
    "m2l_rokhlin_3d_kernel",
    "m2m_high_shift_accum_3d_kernel",
    "native_c_wideband_3d_kernel",
    "p2m_high_3d_kernel",
    "p2m_high_dip_3d_kernel",
    "p2p_list1_helmholtz_3d_kernel",
    "p2p_list1_helmholtz_grad_3d_kernel",
    "wideband_3d_aot_helpers_available",
    "wideband_3d_schedule",
]
