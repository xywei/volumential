# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportUnboundVariable=false
# ruff: noqa: F821
"""Loopty Native-C AVX-512 OpenMP CPU kernels for Wave-14c Wideband FMM.

Compiles formally verified (``0 REFUTED`` ISL) :mod:`loopty`
``Schedule(..., target="c")`` kernels into cached native shared libraries via
:mod:`volumential._runtime.native_c_backend` for:

1. **Zero-Table L1-Resident Box-Tiled Clenshaw :math:`T_L` M2L**
   (:func:`rokhlin_clenshaw_m2l_tiled_kernel`): synthesizes
   :math:`T_L(\\hat{\\mathbf{s}}_j \\cdot \\hat{\\mathbf{d}}_c)` in a 4-slot
   cyclic L1-resident window (``4 * 64`` doubles = ``2 KB`` per Re/Im) from the
   15-radius (3D) or 7-radius (2D) Hankel coefficient table via unit-stride
   AVX-512 SIMD Clenshaw FMAs, and immediately amortizes the synthesized strip
   across all box pairs (and polarization channels) sharing cousin ``c`` with
   ``0`` DRAM bytes read for :math:`T_L`.
2. **Classical Precomputed Dense-:math:`T_L` M2L Baseline**
   (:func:`rokhlin_dense_m2l_tiled_kernel`): identical loop order, SIMD width,
   and OpenMP parallelism streaming precomputed :math:`T_L` from DRAM for an
   honest apples-to-apples roofline ablation.
3. **Compact ``pswf0`` / Prolate Local :math:`\\theta`-Interpolation & Adjoint**
   (:func:`rokhlin_pswf_theta_interp_kernel`,
   :func:`rokhlin_pswf_theta_anterp_kernel`): applies compact ``2*w``-tap
   polar stencils with exact antipodal meridian half-swap
   (:math:`\\phi \\leftrightarrow \\phi + \\pi`) and polar sign ``+1`` (scalar)
   or ``-1`` (tangential) at 100% unit-stride AVX-512 SIMD over ``half_phi``.
4. **``8x`` Octant Phase Butterfly M2M / L2L**
   (:func:`rokhlin_octant_phase_m2m_kernel`,
   :func:`rokhlin_octant_phase_l2l_kernel`): fuses the 8 child shifts
   :math:`e^{\\pm i k \\hat{\\mathbf{s}} \\cdot \\Delta\\mathbf{x}_\\epsilon}`
   across all 8 :math:`S^2` octants using only the 1st-octant 4-angle phase
   table (``16x`` smaller than naive 8-child storage).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    DType,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
    native_c_available,
)


# ---------------------------------------------------------------------------
# 1. Symbolic Loopty @kernel Specifications (AVX-512 Unit-Stride SoA)
# ---------------------------------------------------------------------------

_n_blk, _n_ell, _n_rad, _n_cousin, _n_box = dims("n_blk n_ell n_rad n_cousin n_box")
_n_b_th, _n_th_in, _n_th_out, _n_sten, _n_half_phi = dims(
    "n_b_th n_th_in n_th_out n_sten n_half_phi"
)
_n_par, _n_ch_tot, _n_p_oct, _n_q_oct = dims("n_par n_ch_tot n_p_oct n_q_oct")

_cpairs = Ragged("cpairs")
_an_taps = Ragged("an_taps")

_T_wb = DType("T_wb", default=Real, kind="floating")


@kernel
def rokhlin_clenshaw_m2l_tiled_kernel(
    sx: Arr[Fin[_n_blk], Fin[64], _T_wb],
    sy: Arr[Fin[_n_blk], Fin[64], _T_wb],
    sz: Arr[Fin[_n_blk], Fin[64], _T_wb],
    dx: Arr[Fin[_n_cousin], _T_wb],
    dy: Arr[Fin[_n_cousin], _T_wb],
    dz: Arr[Fin[_n_cousin], _T_wb],
    cousin_rad: Arr[Fin[_n_cousin], Fin[_n_rad]],
    c_rev_re: Arr[Fin[_n_rad], Fin[_n_ell], _T_wb],
    c_rev_im: Arr[Fin[_n_rad], Fin[_n_ell], _T_wb],
    a_rev: Arr[Fin[_n_ell], _T_wb],
    d_rev: Arr[Fin[_n_ell], _T_wb],
    pair_src: Arr[Fin[_n_cousin], _cpairs, Fin[_n_box]],
    pair_tgt: Arr[Fin[_n_cousin], _cpairs, Fin[_n_box]],
    src_re: Arr[Fin[_n_box], Fin[_n_blk], Fin[64], _T_wb],
    src_im: Arr[Fin[_n_box], Fin[_n_blk], Fin[64], _T_wb],
    out_re: Arr[Fin[_n_box], Fin[_n_blk], Fin[64], _T_wb],
    out_im: Arr[Fin[_n_box], Fin[_n_blk], Fin[64], _T_wb],
):
    """L1-resident box-tiled Clenshaw :math:`T_L` M2L.

    Supports both 3D Legendre and 2D Chebyshev recurrences.
    """
    mu: Arr[Fin[_n_blk], Fin[_n_cousin], Fin[64], _T_wb]
    br: Arr[Fin[_n_blk], Fin[_n_cousin], Fin[_n_ell + 2], Fin[64], _T_wb]
    bi: Arr[Fin[_n_blk], Fin[_n_cousin], Fin[_n_ell + 2], Fin[64], _T_wb]
    for jb in sx.dom:
        for b0 in out_re.dom:
            for jl0 in sx.dom[jb]:
                out_re[b0, jb, jl0] = 0.0
                out_im[b0, jb, jl0] = 0.0
        for c in dx.dom:
            rad = cousin_rad[c]
            dxc = let(dx[c])
            dyc = let(dy[c])
            dzc = let(dz[c])
            for jl1 in sx.dom[jb]:
                mu[jb, c, jl1] = (
                    sx[jb, jl1] * dxc + sy[jb, jl1] * dyc + sz[jb, jl1] * dzc
                )
                br[jb, c, 0, jl1] = 0.0
                br[jb, c, 1, jl1] = 0.0
                bi[jb, c, 0, jl1] = 0.0
                bi[jb, c, 1, jl1] = 0.0
            for k in a_rev.dom:
                ak = let(a_rev[k])
                dk = let(d_rev[k])
                cr = let(c_rev_re[rad, k])
                ci = let(c_rev_im[rad, k])
                for jl2 in sx.dom[jb]:
                    akm = let(ak * mu[jb, c, jl2])
                    br[jb, c, k + 2, jl2] = (
                        cr + akm * br[jb, c, k + 1, jl2] - dk * br[jb, c, k, jl2]
                    )
                    bi[jb, c, k + 2, jl2] = (
                        ci + akm * bi[jb, c, k + 1, jl2] - dk * bi[jb, c, k, jl2]
                    )
            for p in pair_src.dom[c]:
                s = pair_src[c, p]
                t = pair_tgt[c, p]
                for jl3 in sx.dom[jb]:
                    tr = br[jb, c, _n_ell + 1, jl3]
                    ti = bi[jb, c, _n_ell + 1, jl3]
                    sr = src_re[s, jb, jl3]
                    si = src_im[s, jb, jl3]
                    out_re[t, jb, jl3] += tr * sr - ti * si
                    out_im[t, jb, jl3] += tr * si + ti * sr


@kernel
def rokhlin_dense_m2l_tiled_kernel(
    t_re: Arr[Fin[_n_cousin], Fin[_n_blk], Fin[64], _T_wb],
    t_im: Arr[Fin[_n_cousin], Fin[_n_blk], Fin[64], _T_wb],
    pair_src: Arr[Fin[_n_cousin], _cpairs, Fin[_n_box]],
    pair_tgt: Arr[Fin[_n_cousin], _cpairs, Fin[_n_box]],
    src_re: Arr[Fin[_n_box], Fin[_n_blk], Fin[64], _T_wb],
    src_im: Arr[Fin[_n_box], Fin[_n_blk], Fin[64], _T_wb],
    out_re: Arr[Fin[_n_box], Fin[_n_blk], Fin[64], _T_wb],
    out_im: Arr[Fin[_n_box], Fin[_n_blk], Fin[64], _T_wb],
):
    """Classical precomputed dense-:math:`T_L` M2L baseline (same tiling & SIMD)."""
    for jb in src_re.dom[0]:
        for b0 in out_re.dom:
            for jl0 in out_re.dom[b0, jb]:
                out_re[b0, jb, jl0] = 0.0
                out_im[b0, jb, jl0] = 0.0
        for c in t_re.dom:
            for p in pair_src.dom[c]:
                s = pair_src[c, p]
                t = pair_tgt[c, p]
                for jl1 in out_re.dom[t, jb]:
                    tr = t_re[c, jb, jl1]
                    ti = t_im[c, jb, jl1]
                    sr = src_re[s, jb, jl1]
                    si = src_im[s, jb, jl1]
                    out_re[t, jb, jl1] += tr * sr - ti * si
                    out_im[t, jb, jl1] += tr * si + ti * sr


@kernel
def rokhlin_pswf_theta_interp_kernel(
    src_re: Arr[Fin[_n_b_th], Fin[_n_th_in], Fin[2], Fin[_n_half_phi], _T_wb],
    src_im: Arr[Fin[_n_b_th], Fin[_n_th_in], Fin[2], Fin[_n_half_phi], _T_wb],
    sten_th: Arr[Fin[_n_th_out], Fin[_n_sten], Fin[_n_th_in]],
    sten_flip: Arr[Fin[_n_th_out], Fin[_n_sten], Fin[2]],
    sten_w: Arr[Fin[_n_th_out], Fin[_n_sten], _T_wb],
    out_re: Arr[Fin[_n_b_th], Fin[_n_th_out], Fin[2], Fin[_n_half_phi], _T_wb],
    out_im: Arr[Fin[_n_b_th], Fin[_n_th_out], Fin[2], Fin[_n_half_phi], _T_wb],
):
    """Compact ``pswf0`` local :math:`\\theta`-interpolation with antipodal
    half-swap.

    Note that ``sten_w`` already carries the polar parity sign (``+1`` for
    scalar signatures, ``-1`` for tangential :math:`(S_\\theta, S_\\phi)`
    signatures) on flipped taps.
    """
    for b in out_re.dom:
        for i in out_re.dom[b]:
            for h0 in out_re.dom[b, i]:
                for m0 in out_re.dom[b, i, h0]:
                    out_re[b, i, h0, m0] = 0.0
                    out_im[b, i, h0, m0] = 0.0
            for s in sten_th.dom[i]:
                jt = sten_th[i, s]
                fl = sten_flip[i, s]
                wv = let(sten_w[i, s])
                for m1 in out_re.dom[b, i, 0]:
                    out_re[b, i, 0, m1] += wv * src_re[b, jt, fl, m1]
                    out_im[b, i, 0, m1] += wv * src_im[b, jt, fl, m1]
                for m2 in out_re.dom[b, i, 1]:
                    out_re[b, i, 1, m2] += wv * src_re[b, jt, 1 - fl, m2]
                    out_im[b, i, 1, m2] += wv * src_im[b, jt, 1 - fl, m2]


@kernel
def rokhlin_pswf_theta_anterp_kernel(
    src_re: Arr[Fin[_n_b_th], Fin[_n_th_out], Fin[2], Fin[_n_half_phi], _T_wb],
    src_im: Arr[Fin[_n_b_th], Fin[_n_th_out], Fin[2], Fin[_n_half_phi], _T_wb],
    an_tgt_th: Arr[Fin[_n_th_in], _an_taps, Fin[_n_th_out]],
    an_flip: Arr[Fin[_n_th_in], _an_taps, Fin[2]],
    an_w: Arr[Fin[_n_th_in], _an_taps, _T_wb],
    out_re: Arr[Fin[_n_b_th], Fin[_n_th_in], Fin[2], Fin[_n_half_phi], _T_wb],
    out_im: Arr[Fin[_n_b_th], Fin[_n_th_in], Fin[2], Fin[_n_half_phi], _T_wb],
):
    """Exact transpose (anterpolation) of compact ``pswf0``
    :math:`\\theta`-interpolation."""
    for b in out_re.dom:
        for jt in out_re.dom[b]:
            for h0 in out_re.dom[b, jt]:
                for m0 in out_re.dom[b, jt, h0]:
                    out_re[b, jt, h0, m0] = 0.0
                    out_im[b, jt, h0, m0] = 0.0
            for s in an_tgt_th.dom[jt]:
                it = an_tgt_th[jt, s]
                fl = an_flip[jt, s]
                wv = let(an_w[jt, s])
                for m1 in out_re.dom[b, jt, 0]:
                    out_re[b, jt, 0, m1] += wv * src_re[b, it, fl, m1]
                    out_im[b, jt, 0, m1] += wv * src_im[b, it, fl, m1]
                for m2 in out_re.dom[b, jt, 1]:
                    out_re[b, jt, 1, m2] += wv * src_re[b, it, 1 - fl, m2]
                    out_im[b, jt, 1, m2] += wv * src_im[b, it, 1 - fl, m2]


@kernel
def rokhlin_octant_phase_m2m_kernel(
    ch_re: Arr[Fin[_n_ch_tot], Fin[2], Fin[_n_p_oct], Fin[4], Fin[_n_q_oct], _T_wb],
    ch_im: Arr[Fin[_n_ch_tot], Fin[2], Fin[_n_p_oct], Fin[4], Fin[_n_q_oct], _T_wb],
    child_slots: Arr[Fin[_n_par], Fin[8], Fin[_n_ch_tot]],
    child_mask: Arr[Fin[_n_par], Fin[8], _T_wb],
    ph_re: Arr[Fin[4], Fin[_n_p_oct], Fin[_n_q_oct], _T_wb],
    ph_im: Arr[Fin[4], Fin[_n_p_oct], Fin[_n_q_oct], _T_wb],
    oct_pid: Arr[Fin[8], Fin[2], Fin[4], Fin[4]],
    oct_csign: Arr[Fin[8], Fin[2], Fin[4], _T_wb],
    par_re: Arr[Fin[_n_par], Fin[2], Fin[_n_p_oct], Fin[4], Fin[_n_q_oct], _T_wb],
    par_im: Arr[Fin[_n_par], Fin[2], Fin[_n_p_oct], Fin[4], Fin[_n_q_oct], _T_wb],
):
    """Fused ``8x`` octant phase butterfly M2M accumulation (16x smaller phase
    table).

    All 8 children and all 8 :math:`S^2` octants share the 4 positive-octant
    phase tables ``ph_re/ph_im[4, P, Q]`` via quadrant mirroring on ``q`` and
    conjugation sign ``oct_csign``.
    """
    for par in par_re.dom:
        for hemi in par_re.dom[par]:
            for p_idx in par_re.dom[par, hemi]:
                for qsec in par_re.dom[par, hemi, p_idx]:
                    for q0 in par_re.dom[par, hemi, p_idx, qsec]:
                        par_re[par, hemi, p_idx, qsec, q0] = 0.0
                        par_im[par, hemi, p_idx, qsec, q0] = 0.0
                    # Mirror theta in southern hemisphere (hemi == 1) and
                    # mirror phi in odd quadrants (qsec == 1 or qsec == 3).
                    p_ref = p_idx if hemi == 0 else (_n_p_oct - 1 - p_idx)
                    q_flip = qsec % 2
                    for ch_oct in child_slots.dom[par]:
                        slot = child_slots[par, ch_oct]
                        mask = let(child_mask[par, ch_oct])
                        pid = oct_pid[ch_oct, hemi, qsec]
                        cs = let(oct_csign[ch_oct, hemi, qsec])
                        for q in par_re.dom[par, hemi, p_idx, qsec]:
                            q_ref = q if q_flip == 0 else (_n_q_oct - 1 - q)
                            pr = let(mask * ph_re[pid, p_ref, q_ref])
                            pi = let(mask * cs * ph_im[pid, p_ref, q_ref])
                            cr = ch_re[slot, hemi, p_idx, qsec, q]
                            ci = ch_im[slot, hemi, p_idx, qsec, q]
                            par_re[par, hemi, p_idx, qsec, q] += pr * cr - pi * ci
                            par_im[par, hemi, p_idx, qsec, q] += pr * ci + pi * cr


@kernel
def rokhlin_octant_phase_l2l_kernel(
    par_re: Arr[Fin[_n_par], Fin[2], Fin[_n_p_oct], Fin[4], Fin[_n_q_oct], _T_wb],
    par_im: Arr[Fin[_n_par], Fin[2], Fin[_n_p_oct], Fin[4], Fin[_n_q_oct], _T_wb],
    ch_parent: Arr[Fin[_n_ch_tot], Fin[_n_par]],
    ch_octant: Arr[Fin[_n_ch_tot], Fin[8]],
    ph_re: Arr[Fin[4], Fin[_n_p_oct], Fin[_n_q_oct], _T_wb],
    ph_im: Arr[Fin[4], Fin[_n_p_oct], Fin[_n_q_oct], _T_wb],
    oct_pid: Arr[Fin[8], Fin[2], Fin[4], Fin[4]],
    oct_csign: Arr[Fin[8], Fin[2], Fin[4], _T_wb],
    ch_re: Arr[Fin[_n_ch_tot], Fin[2], Fin[_n_p_oct], Fin[4], Fin[_n_q_oct], _T_wb],
    ch_im: Arr[Fin[_n_ch_tot], Fin[2], Fin[_n_p_oct], Fin[4], Fin[_n_q_oct], _T_wb],
):
    """Fused ``8x`` octant phase butterfly L2L shift using the exact same 4-angle
    table."""
    for ch in ch_re.dom:
        par = ch_parent[ch]
        oct_id = ch_octant[ch]
        for hemi in ch_re.dom[ch]:
            for p_idx in ch_re.dom[ch, hemi]:
                p_ref = p_idx if hemi == 0 else (_n_p_oct - 1 - p_idx)
                for qsec in ch_re.dom[ch, hemi, p_idx]:
                    q_flip = qsec % 2
                    pid = oct_pid[oct_id, hemi, qsec]
                    # L2L uses +i*k*(s . dx) = conjugate of M2M's -i*k*(s . dx).
                    cs = let(-oct_csign[oct_id, hemi, qsec])
                    for q in ch_re.dom[ch, hemi, p_idx, qsec]:
                        q_ref = q if q_flip == 0 else (_n_q_oct - 1 - q)
                        pr = ph_re[pid, p_ref, q_ref]
                        pi = cs * ph_im[pid, p_ref, q_ref]
                        xr = par_re[par, hemi, p_idx, qsec, q]
                        xi = par_im[par, hemi, p_idx, qsec, q]
                        ch_re[ch, hemi, p_idx, qsec, q] = pr * xr - pi * xi
                        ch_im[ch, hemi, p_idx, qsec, q] = pr * xi + pi * xr


# ---------------------------------------------------------------------------
# 2. Checked Native-C Schedules & Cached Compilers
# ---------------------------------------------------------------------------


def _build_clenshaw_m2l_sched(dt: np.dtype[Any]) -> Schedule:
    k = rokhlin_clenshaw_m2l_tiled_kernel.specialize(T_wb=dt)
    return (
        Schedule(k, target="c")
        .contract(k.mu, lambda jb, c, jl: (jl,), registers=False)
        .contract(k.br, lambda jb, c, idx, jl: (idx % 4, jl), registers=False)
        .contract(k.bi, lambda jb, c, idx, jl: (idx % 4, jl), registers=False)
        .parallel(k.jb)
        .simd(k.jl0)
        .simd(k.jl1)
        .simd(k.jl2)
        .simd(k.jl3)
        .with_host_isa()
    )


def _build_dense_m2l_sched(dt: np.dtype[Any]) -> Schedule:
    k = rokhlin_dense_m2l_tiled_kernel.specialize(T_wb=dt)
    return (
        Schedule(k, target="c")
        .parallel(k.jb)
        .simd(k.jl0)
        .simd(k.jl1)
        .with_host_isa()
    )


def _build_pswf_theta_interp_sched(dt: np.dtype[Any]) -> Schedule:
    k = rokhlin_pswf_theta_interp_kernel.specialize(T_wb=dt)
    return (
        Schedule(k, target="c")
        .parallel(k.b)
        .simd(k.m0)
        .simd(k.m1)
        .simd(k.m2)
        .with_host_isa()
    )


def _build_pswf_theta_anterp_sched(dt: np.dtype[Any]) -> Schedule:
    k = rokhlin_pswf_theta_anterp_kernel.specialize(T_wb=dt)
    return (
        Schedule(k, target="c")
        .parallel(k.b)
        .simd(k.m0)
        .simd(k.m1)
        .simd(k.m2)
        .with_host_isa()
    )


def _build_octant_phase_m2m_sched(dt: np.dtype[Any]) -> Schedule:
    k = rokhlin_octant_phase_m2m_kernel.specialize(T_wb=dt)
    return (
        Schedule(k, target="c").parallel(k.par).simd(k.q0).simd(k.q).with_host_isa()
    )


def _build_octant_phase_l2l_sched(dt: np.dtype[Any]) -> Schedule:
    k = rokhlin_octant_phase_l2l_kernel.specialize(T_wb=dt)
    return Schedule(k, target="c").parallel(k.ch).simd(k.q).with_host_isa()


def all_wideband_native_c_schedules() -> list[tuple[str, Schedule]]:
    """Return every ``(name, Schedule)`` pair for Wave-14c ISL CI verification."""
    out: list[tuple[str, Schedule]] = []
    for dt in (np.dtype(np.float64), np.dtype(np.float32)):
        tag = dt.name
        out.append(
            (f"rokhlin_clenshaw_m2l_tiled_{tag}", _build_clenshaw_m2l_sched(dt))
        )
        out.append((f"rokhlin_dense_m2l_tiled_{tag}", _build_dense_m2l_sched(dt)))
        out.append(
            (f"rokhlin_pswf_theta_interp_{tag}", _build_pswf_theta_interp_sched(dt))
        )
        out.append(
            (f"rokhlin_pswf_theta_anterp_{tag}", _build_pswf_theta_anterp_sched(dt))
        )
        out.append(
            (f"rokhlin_octant_phase_m2m_{tag}", _build_octant_phase_m2m_sched(dt))
        )
        out.append(
            (f"rokhlin_octant_phase_l2l_{tag}", _build_octant_phase_l2l_sched(dt))
        )
    return out


@lru_cache(maxsize=32)
def _compiled_kernel(kind: str, dt_name: str) -> NativeCKernel:
    dt = np.dtype(dt_name)
    builders = {
        "clenshaw_m2l": _build_clenshaw_m2l_sched,
        "dense_m2l": _build_dense_m2l_sched,
        "pswf_interp": _build_pswf_theta_interp_sched,
        "pswf_anterp": _build_pswf_theta_anterp_sched,
        "octant_m2m": _build_octant_phase_m2m_sched,
        "octant_l2l": _build_octant_phase_l2l_sched,
    }
    sched = builders[kind](dt)
    return compile_native_c_schedule(sched)


def clear_wideband_native_c_cache() -> None:
    """Clear the cached compiled Wave-14c Native-C kernels."""
    _compiled_kernel.cache_clear()


# ---------------------------------------------------------------------------
# 3. High-Level Native-C Execution Helpers (Zero OpenCL)
# ---------------------------------------------------------------------------


def apply_clenshaw_m2l_native_c(
    sx_pad: np.ndarray,
    sy_pad: np.ndarray,
    sz_pad: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    cousin_rad: np.ndarray,
    c_rev_re: np.ndarray,
    c_rev_im: np.ndarray,
    a_rev: np.ndarray,
    d_rev: np.ndarray,
    cousin_ptr: np.ndarray,
    pair_src: np.ndarray,
    pair_tgt: np.ndarray,
    src_re: np.ndarray,
    src_im: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
) -> None:
    """Execute L1-resident box-tiled Clenshaw M2L via Loopty Native-C AVX-512."""
    if out_re.shape[0] == 0 or len(pair_src) == 0 or len(dx) == 0:
        out_re.fill(0.0)
        out_im.fill(0.0)
        return
    dt = np.dtype(out_re.dtype)
    knl = _compiled_kernel("clenshaw_m2l", dt.name)
    knl(
        np.ascontiguousarray(sx_pad, dtype=dt),
        np.ascontiguousarray(sy_pad, dtype=dt),
        np.ascontiguousarray(sz_pad, dtype=dt),
        np.ascontiguousarray(dx, dtype=dt),
        np.ascontiguousarray(dy, dtype=dt),
        np.ascontiguousarray(dz, dtype=dt),
        np.ascontiguousarray(cousin_rad, dtype=np.int32),
        np.ascontiguousarray(c_rev_re, dtype=dt),
        np.ascontiguousarray(c_rev_im, dtype=dt),
        np.ascontiguousarray(a_rev, dtype=dt),
        np.ascontiguousarray(d_rev, dtype=dt),
        Rows(
            np.ascontiguousarray(pair_src, dtype=np.int32),
            offsets=np.ascontiguousarray(cousin_ptr, dtype=np.int32),
        ),
        Rows(
            np.ascontiguousarray(pair_tgt, dtype=np.int32),
            offsets=np.ascontiguousarray(cousin_ptr, dtype=np.int32),
        ),
        src_re,
        src_im,
        out_re,
        out_im,
    )


def apply_dense_m2l_native_c(
    t_re: np.ndarray,
    t_im: np.ndarray,
    cousin_ptr: np.ndarray,
    pair_src: np.ndarray,
    pair_tgt: np.ndarray,
    src_re: np.ndarray,
    src_im: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
) -> None:
    """Execute classical dense-table :math:`T_L` M2L via Loopty Native-C AVX-512."""
    if out_re.shape[0] == 0 or len(pair_src) == 0 or t_re.shape[0] == 0:
        out_re.fill(0.0)
        out_im.fill(0.0)
        return
    dt = np.dtype(out_re.dtype)
    knl = _compiled_kernel("dense_m2l", dt.name)
    knl(
        t_re,
        t_im,
        Rows(
            np.ascontiguousarray(pair_src, dtype=np.int32),
            offsets=np.ascontiguousarray(cousin_ptr, dtype=np.int32),
        ),
        Rows(
            np.ascontiguousarray(pair_tgt, dtype=np.int32),
            offsets=np.ascontiguousarray(cousin_ptr, dtype=np.int32),
        ),
        src_re,
        src_im,
        out_re,
        out_im,
    )


def apply_pswf_theta_interp_native_c(
    src_re: np.ndarray,
    src_im: np.ndarray,
    sten_th: np.ndarray,
    sten_flip: np.ndarray,
    sten_w: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
) -> None:
    """Execute compact ``pswf0`` :math:`\\theta`-interpolation via Native-C."""
    if out_re.shape[0] == 0:
        return
    dt = np.dtype(out_re.dtype)
    knl = _compiled_kernel("pswf_interp", dt.name)
    knl(
        src_re,
        src_im,
        np.ascontiguousarray(sten_th, dtype=np.int32),
        np.ascontiguousarray(sten_flip, dtype=np.int32),
        np.ascontiguousarray(sten_w, dtype=dt),
        out_re,
        out_im,
    )


def apply_pswf_theta_anterp_native_c(
    src_re: np.ndarray,
    src_im: np.ndarray,
    an_ptr: np.ndarray,
    an_tgt_th: np.ndarray,
    an_flip: np.ndarray,
    an_w: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
) -> None:
    """Execute exact-adjoint ``pswf0`` :math:`\\theta`-anterpolation via Native-C."""
    if out_re.shape[0] == 0:
        return
    dt = np.dtype(out_re.dtype)
    knl = _compiled_kernel("pswf_anterp", dt.name)
    ptr_c = np.ascontiguousarray(an_ptr, dtype=np.int32)
    knl(
        src_re,
        src_im,
        Rows(np.ascontiguousarray(an_tgt_th, dtype=np.int32), offsets=ptr_c),
        Rows(np.ascontiguousarray(an_flip, dtype=np.int32), offsets=ptr_c),
        Rows(np.ascontiguousarray(an_w, dtype=dt), offsets=ptr_c),
        out_re,
        out_im,
    )


def apply_octant_phase_m2m_native_c(
    ch_re: np.ndarray,
    ch_im: np.ndarray,
    child_slots: np.ndarray,
    child_mask: np.ndarray,
    ph_re: np.ndarray,
    ph_im: np.ndarray,
    oct_pid: np.ndarray,
    oct_csign: np.ndarray,
    par_re: np.ndarray,
    par_im: np.ndarray,
) -> None:
    """Execute fused ``8x`` octant phase butterfly M2M via Loopty Native-C."""
    if par_re.shape[0] == 0:
        return
    dt = np.dtype(par_re.dtype)
    knl = _compiled_kernel("octant_m2m", dt.name)
    knl(
        ch_re,
        ch_im,
        np.ascontiguousarray(child_slots, dtype=np.int32),
        np.ascontiguousarray(child_mask, dtype=dt),
        np.ascontiguousarray(ph_re, dtype=dt),
        np.ascontiguousarray(ph_im, dtype=dt),
        np.ascontiguousarray(oct_pid, dtype=np.int32),
        np.ascontiguousarray(oct_csign, dtype=dt),
        par_re,
        par_im,
    )


def apply_octant_phase_l2l_native_c(
    par_re: np.ndarray,
    par_im: np.ndarray,
    ch_parent: np.ndarray,
    ch_octant: np.ndarray,
    ph_re: np.ndarray,
    ph_im: np.ndarray,
    oct_pid: np.ndarray,
    oct_csign: np.ndarray,
    ch_re: np.ndarray,
    ch_im: np.ndarray,
) -> None:
    """Execute fused ``8x`` octant phase butterfly L2L via Loopty Native-C."""
    if ch_re.shape[0] == 0:
        return
    dt = np.dtype(ch_re.dtype)
    knl = _compiled_kernel("octant_l2l", dt.name)
    knl(
        par_re,
        par_im,
        np.ascontiguousarray(ch_parent, dtype=np.int32),
        np.ascontiguousarray(ch_octant, dtype=np.int32),
        np.ascontiguousarray(ph_re, dtype=dt),
        np.ascontiguousarray(ph_im, dtype=dt),
        np.ascontiguousarray(oct_pid, dtype=np.int32),
        np.ascontiguousarray(oct_csign, dtype=dt),
        ch_re,
        ch_im,
    )


__all__ = [
    "all_wideband_native_c_schedules",
    "apply_clenshaw_m2l_native_c",
    "apply_dense_m2l_native_c",
    "apply_octant_phase_l2l_native_c",
    "apply_octant_phase_m2m_native_c",
    "apply_pswf_theta_anterp_native_c",
    "apply_pswf_theta_interp_native_c",
    "clear_wideband_native_c_cache",
    "native_c_available",
    "rokhlin_clenshaw_m2l_tiled_kernel",
    "rokhlin_dense_m2l_tiled_kernel",
    "rokhlin_octant_phase_l2l_kernel",
    "rokhlin_octant_phase_m2m_kernel",
    "rokhlin_pswf_theta_anterp_kernel",
    "rokhlin_pswf_theta_interp_kernel",
]
