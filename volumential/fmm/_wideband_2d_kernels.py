# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and verified AOT helpers for 2D wideband Helmholtz FMM.

Replaces the raw inline C99 translation loops in
:mod:`volumential.fmm.wideband_helmholtz_2d` with symbolic, precision-generic
(``complex64``/``complex128`` via ``split_complex()``, ``float32``/``float64``),
multi-target (``c``/``opencl``/``wasm``) Loopty ``@kernel`` definitions and
checked :class:`~loopty.Schedule` builders:

1. Low-frequency Graf translation kernels (:func:`m2m_low_2d_kernel`,
   :func:`l2l_low_2d_kernel`, :func:`m2l_low_2d_kernel`).
2. High-frequency Rokhlin diagonal :math:`D_4` 7-orbit M2L kernel
   (:func:`m2l_high_2d_d4_kernel`) using a mirrored 14-row quadrant layout for
   branchless unit-stride forward SIMD on both ``flip = 0`` and ``flip = 1``.
3. High-frequency Rokhlin shift-table builder and Bessel/signature pack,
   unpack, and shift-multiply kernels (:func:`build_rokhlin_shifts_2d_kernel`,
   :func:`pack_bessel_to_spec_2d_kernel`,
   :func:`unpack_spec_add_bessel_2d_kernel`,
   :func:`m2m_shift_accum_2d_kernel`, :func:`l2l_shift_mul_2d_kernel`,
   :func:`s_sig_add_indexed_2d_kernel`).

Pure algorithmic C99 helpers that fall outside Loopty's polyhedral model
(adaptive quadtree/four-list construction, piecewise Hankel/Bessel Miller
special-function routines, and mixed-radix 2/3/4/5 Stockham FFT) are bundled
strictly through :func:`volumential._native.build_external_c_aot_library`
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
)
from loopty.math import cast, cos, exp, sin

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
    _n_par_2d,
    _n_ch_2d,
    _n_act_2d,
    _n_p_2d,
    _n_c_2d,
    _n_box_2d,
    _n_terms_2d,
    _n_sbox_2d,
    _n_tbox_2d,
    _n_qsig_2d,
    _n_psig_2d,
    _n_chunk_2d,
    _n_outbox_2d,
    _n_slots_2d,
) = dims(
    "n_par_2d n_ch_2d n_act_2d n_p_2d n_c_2d n_box_2d n_terms_2d "
    "n_sbox_2d n_tbox_2d n_qsig_2d n_psig_2d n_chunk_2d n_outbox_2d n_slots_2d"
)

_m2m_ch_2d = Ragged("m2m_ch_2d")
_l2_low_2d = Ragged("l2_low_2d")
_l2_hi_2d = Ragged("l2_hi_2d")
_m2m_hi_2d = Ragged("m2m_hi_2d")

_T_c2d = DType("T_c2d")
_T_r2d = DType("T_r2d")


# ---------------------------------------------------------------------------
# 1. Low-Frequency Graf M2M / L2L / M2L Complex Loopty @kernels
# ---------------------------------------------------------------------------


@kernel
def m2m_low_2d_kernel(
    child_loc: Arr[Fin[_n_par_2d], _m2m_ch_2d, Fin[_n_ch_2d]],  # pyright: ignore
    child_quad: Arr[Fin[_n_par_2d], _m2m_ch_2d, Fin[4]],  # pyright: ignore
    mat_t: Arr[Fin[4], Fin[_n_c_2d], Fin[_n_p_2d], _T_c2d],  # pyright: ignore
    mc: Arr[Fin[_n_ch_2d], Fin[_n_c_2d], _T_c2d],  # pyright: ignore
    mp: Arr[Fin[_n_par_2d], Fin[_n_p_2d], _T_c2d],  # pyright: ignore
):
    """Low-frequency 2D Graf M2M with unit-stride SIMD (transposed ``mat_t``)."""
    for p_idx in mp.dom:
        for e in child_loc.dom[p_idx]:
            c_idx = let(child_loc[p_idx, e])
            q = let(child_quad[p_idx, e])
            for j in mc.dom[0]:
                mc_j = let(mc[c_idx, j])
                for i in mp.dom[0]:
                    mp[p_idx, i] += mat_t[q, j, i] * mc_j


@kernel
def l2l_low_2d_kernel(
    child_ids: Arr[Fin[_n_act_2d], Distinct[Fin[_n_ch_2d]]],  # pyright: ignore
    child_parent: Arr[Fin[_n_act_2d], Fin[_n_par_2d]],  # pyright: ignore
    child_quad: Arr[Fin[_n_act_2d], Fin[4]],  # pyright: ignore
    mat_t: Arr[Fin[4], Fin[_n_p_2d], Fin[_n_c_2d], _T_c2d],  # pyright: ignore
    lp: Arr[Fin[_n_par_2d], Fin[_n_p_2d], _T_c2d],  # pyright: ignore
    lc: Arr[Fin[_n_ch_2d], Fin[_n_c_2d], _T_c2d],  # pyright: ignore
):
    """Low-frequency 2D Graf L2L with unit-stride SIMD (transposed ``mat_t``)."""
    for a in child_ids.dom:
        c_idx = let(child_ids[a])
        p_idx = let(child_parent[a])
        q = let(child_quad[a])
        for j in lp.dom[0]:
            lp_j = let(lp[p_idx, j])
            for i in lc.dom[0]:
                lc[c_idx, i] += mat_t[q, j, i] * lp_j


@kernel
def m2l_low_2d_kernel(
    l2_src: Arr[Fin[_n_box_2d], _l2_low_2d, Fin[_n_box_2d]],  # pyright: ignore
    l2_oid: Arr[Fin[_n_box_2d], _l2_low_2d, Fin[40]],  # pyright: ignore
    mat_t: Arr[Fin[40], Fin[_n_terms_2d], Fin[_n_terms_2d], _T_c2d],  # pyright: ignore
    m_in: Arr[Fin[_n_box_2d], Fin[_n_terms_2d], _T_c2d],  # pyright: ignore
    l_out: Arr[Fin[_n_box_2d], Fin[_n_terms_2d], _T_c2d],  # pyright: ignore
):
    """Low-frequency 2D Graf List-2 M2L with unit-stride output SIMD (``mat_t``)."""
    for b in l_out.dom:
        for e in l2_src.dom[b]:
            s = let(l2_src[b, e])
            oid = let(l2_oid[b, e])
            for j in m_in.dom[0]:
                m_j = let(m_in[s, j])
                for i in l_out.dom[0]:
                    l_out[b, i] += mat_t[oid, j, i] * m_j


# ---------------------------------------------------------------------------
# 2. High-Frequency Rokhlin D4 Diagonal M2L, Shifts & Pack/Unpack @kernels
# ---------------------------------------------------------------------------


@kernel
def m2l_high_2d_d4_kernel(
    l2_src: Arr[Fin[_n_tbox_2d], _l2_hi_2d, Fin[_n_sbox_2d]],  # pyright: ignore
    l2_trow: Arr[Fin[_n_tbox_2d], _l2_hi_2d, Fin[14]],  # pyright: ignore
    l2_rotq: Arr[Fin[_n_tbox_2d], _l2_hi_2d, Fin[4]],  # pyright: ignore
    q_map: Arr[Fin[4], Fin[4], Fin[4]],  # pyright: ignore
    t14: Arr[Fin[14], Fin[4], Fin[_n_qsig_2d], _T_c2d],  # pyright: ignore
    s_sig: Arr[Fin[_n_sbox_2d], Fin[4], Fin[_n_qsig_2d], _T_c2d],  # pyright: ignore
    l_sig: Arr[Fin[_n_tbox_2d], Fin[4], Fin[_n_qsig_2d], _T_c2d],  # pyright: ignore
):
    """High-frequency 2D Rokhlin :math:`D_4` 7-orbit diagonal M2L accumulation."""
    for b in l_sig.dom:
        for q in l_sig.dom[0]:
            for k in l_sig.dom[0, 0]:
                l_sig[b, q, k] = 0.0
            for e in l2_src.dom[b]:
                s = let(l2_src[b, e])
                tr = let(l2_trow[b, e])
                tq = let(q_map[l2_rotq[b, e], q])
                for k in l_sig.dom[0, 0]:
                    l_sig[b, q, k] += t14[tr, tq, k] * s_sig[s, q, k]


@kernel
def build_rokhlin_shifts_2d_kernel(
    sx_q: Arr[Fin[4], _T_r2d],  # pyright: ignore
    sy_q: Arr[Fin[4], _T_r2d],  # pyright: ignore
    hp: _T_r2d,  # pyright: ignore
    dtheta: _T_r2d,  # pyright: ignore
    kr: _T_r2d,  # pyright: ignore
    ki: _T_r2d,  # pyright: ignore
    up_r: Arr[Fin[4], Fin[_n_psig_2d], _T_r2d],  # pyright: ignore
    up_i: Arr[Fin[4], Fin[_n_psig_2d], _T_r2d],  # pyright: ignore
    dn_r: Arr[Fin[4], Fin[_n_psig_2d], _T_r2d],  # pyright: ignore
    dn_i: Arr[Fin[4], Fin[_n_psig_2d], _T_r2d],  # pyright: ignore
    *,
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Build the four 2D Rokhlin child shift vectors ``exp(-/+ i k s . d_q)``."""
    for j in up_r.dom[0]:
        th = let(dtheta * cast(j, float))
        cs = let(cos(th))
        sn = let(sin(th))
        for q in up_r.dom:
            proj = let(hp * (sx_q[q] * cs + sy_q[q] * sn))
            pr = let(kr * proj)
            c_val = let(cos(pr))
            s_val = let(sin(pr))
            if is_real_k:
                up_r[q, j] = c_val
                up_i[q, j] = -s_val
                dn_r[q, j] = c_val
                dn_i[q, j] = s_val
            else:
                pi_val = let(ki * proj)
                e_up = let(exp(pi_val))
                e_dn = let(exp(-pi_val))
                up_r[q, j] = e_up * c_val
                up_i[q, j] = -e_up * s_val
                dn_r[q, j] = e_dn * c_val
                dn_i[q, j] = e_dn * s_val


@kernel
def pack_bessel_to_spec_2d_kernel(
    src_boxes: Arr[Fin[_n_chunk_2d], Fin[_n_sbox_2d]],  # pyright: ignore
    mode_bins: Arr[Fin[_n_terms_2d], Distinct[Fin[_n_psig_2d]]],  # pyright: ignore
    mode_scale: Arr[Fin[_n_terms_2d], _T_c2d],  # pyright: ignore
    m_in: Arr[Fin[_n_sbox_2d], Fin[_n_terms_2d], _T_c2d],  # pyright: ignore
    spec: Arr[Fin[_n_chunk_2d], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
):
    """Pack scaled Bessel modes into zero-padded Fourier spectra of length ``P``."""
    for b in spec.dom:
        for j in spec.dom[0]:
            spec[b, j] = 0.0
        sb = let(src_boxes[b])
        for n in mode_bins.dom:
            dst_j = let(mode_bins[n])
            spec[b, dst_j] = m_in[sb, n] * mode_scale[n]


@kernel
def unpack_spec_add_bessel_2d_kernel(
    dst_boxes: Arr[Fin[_n_chunk_2d], Distinct[Fin[_n_outbox_2d]]],  # pyright: ignore
    mode_bins: Arr[Fin[_n_terms_2d], Fin[_n_psig_2d]],  # pyright: ignore
    mode_scale: Arr[Fin[_n_terms_2d], _T_c2d],  # pyright: ignore
    spec: Arr[Fin[_n_chunk_2d], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
    out: Arr[Fin[_n_outbox_2d], Fin[_n_terms_2d], _T_c2d],  # pyright: ignore
):
    """Unpack scaled Fourier spectra and accumulate into distinct Bessel outputs."""
    for b in dst_boxes.dom:
        db = let(dst_boxes[b])
        for n in mode_bins.dom:
            src_j = let(mode_bins[n])
            out[db, n] += spec[b, src_j] * mode_scale[n]


@kernel
def m2m_shift_accum_2d_kernel(
    child_slot: Arr[Fin[_n_par_2d], _m2m_hi_2d, Fin[_n_slots_2d]],  # pyright: ignore
    child_quad: Arr[Fin[_n_par_2d], _m2m_hi_2d, Fin[4]],  # pyright: ignore
    shift_up: Arr[Fin[4], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
    child_sig: Arr[Fin[_n_slots_2d], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
    parent_sig: Arr[Fin[_n_par_2d], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
):
    """Shift-multiply child signatures and accumulate into parent signatures."""
    for p_idx in parent_sig.dom:
        for e in child_slot.dom[p_idx]:
            sl = let(child_slot[p_idx, e])
            q = let(child_quad[p_idx, e])
            for j in parent_sig.dom[0]:
                parent_sig[p_idx, j] += child_sig[sl, j] * shift_up[q, j]


@kernel
def l2l_shift_mul_2d_kernel(
    pair_par: Arr[Fin[_n_slots_2d], Fin[_n_par_2d]],  # pyright: ignore
    pair_quad: Arr[Fin[_n_slots_2d], Fin[4]],  # pyright: ignore
    shift_dn: Arr[Fin[4], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
    parent_sig: Arr[Fin[_n_par_2d], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
    shifted: Arr[Fin[_n_slots_2d], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
):
    """Multiply parent signatures by child downward Rokhlin shift factors."""
    for e in shifted.dom:
        p_idx = let(pair_par[e])
        q = let(pair_quad[e])
        for j in shifted.dom[0]:
            shifted[e, j] = parent_sig[p_idx, j] * shift_dn[q, j]


@kernel
def s_sig_add_indexed_2d_kernel(
    dst_boxes: Arr[Fin[_n_chunk_2d], Distinct[Fin[_n_outbox_2d]]],  # pyright: ignore
    add_sig: Arr[Fin[_n_chunk_2d], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
    dst_sig: Arr[Fin[_n_outbox_2d], Fin[_n_psig_2d], _T_c2d],  # pyright: ignore
):
    """Accumulate indexed signatures into distinct boxes of ``dst_sig``."""
    for b in dst_boxes.dom:
        db = let(dst_boxes[b])
        for j in add_sig.dom[0]:
            dst_sig[db, j] += add_sig[b, j]


# ---------------------------------------------------------------------------
# 3. Multi-Target Checked Schedule & Native-C Compilation Registry
# ---------------------------------------------------------------------------

_WIDEBAND_2D_KERNELS: dict[str, Any] = {
    "m2m_low": m2m_low_2d_kernel,
    "l2l_low": l2l_low_2d_kernel,
    "m2l_low": m2l_low_2d_kernel,
    "m2l_high_d4": m2l_high_2d_d4_kernel,
    "build_rokhlin_shifts": build_rokhlin_shifts_2d_kernel,
    "pack_bessel_to_spec": pack_bessel_to_spec_2d_kernel,
    "unpack_spec_add_bessel": unpack_spec_add_bessel_2d_kernel,
    "m2m_shift_accum": m2m_shift_accum_2d_kernel,
    "l2l_shift_mul": l2l_shift_mul_2d_kernel,
    "s_sig_add_indexed": s_sig_add_indexed_2d_kernel,
}

_OUTER_LOOP_NAME: dict[str, str] = {
    "m2m_low": "p_idx",
    "l2l_low": "a",
    "m2l_low": "b",
    "m2l_high_d4": "b",
    "build_rokhlin_shifts": "j",
    "pack_bessel_to_spec": "b",
    "unpack_spec_add_bessel": "b",
    "m2m_shift_accum": "p_idx",
    "l2l_shift_mul": "e",
    "s_sig_add_indexed": "b",
}


def _specialize_wideband_2d_kernel(
    kind: str,
    dtype_str: str,
    *,
    is_real_k: bool = True,
) -> Any:
    """Specialize one symbolic 2D wideband ``@kernel`` for dtype and flags."""
    if kind not in _WIDEBAND_2D_KERNELS:
        raise ValueError(f"Unknown 2D wideband kernel kind: {kind!r}")
    kern = _WIDEBAND_2D_KERNELS[kind]
    if kind == "build_rokhlin_shifts":
        return kern.specialize(
            T_r2d=np.dtype(dtype_str),
            is_real_k=bool(is_real_k),
        )
    return kern.specialize(T_c2d=np.dtype(dtype_str))


def _apply_wideband_2d_c_schedule(
    sched: Schedule,
    kind: str,
    dtype_str: str,
    *,
    parallel: bool,
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + outer parallelism)."""
    if kind != "build_rokhlin_shifts" and np.dtype(dtype_str).kind == "c":
        sched = sched.split_complex()
    if parallel:
        sched = sched.parallel(sched.loop(_OUTER_LOOP_NAME[kind]))
    return sched.with_host_isa()


@lru_cache(maxsize=128)
def wideband_2d_schedule(
    kind: str,
    dtype_str: str = "<c16",
    *,
    target: str = "c",
    parallel: bool = True,
    is_real_k: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for 2D wideband FMM.

    Supports ``target="c"``, ``"opencl"``, and ``"wasm"`` across complex
    (``complex64``/``complex128`` via ``split_complex()``) and real dtypes.
    """
    eff_dt = (
        "<f8"
        if kind == "build_rokhlin_shifts" and np.dtype(dtype_str).kind == "c"
        else dtype_str
    )
    kern = _specialize_wideband_2d_kernel(kind, eff_dt, is_real_k=is_real_k)
    sched = Schedule(kern, target=target)
    if target == "c":
        return _apply_wideband_2d_c_schedule(sched, kind, eff_dt, parallel=parallel)
    if kind != "build_rokhlin_shifts" and np.dtype(eff_dt).kind == "c":
        sched = sched.split_complex()
    if target == "opencl":
        return sched.on_groups(sched.loop(_OUTER_LOOP_NAME[kind]), axis=0)
    return sched


@lru_cache(maxsize=128)
def native_c_wideband_2d_kernel(
    kind: str,
    dtype_str: str = "<c16",
    *,
    parallel: bool = True,
    is_real_k: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C 2D wideband Loopty kernel."""
    eff_dt = (
        "<f8"
        if kind == "build_rokhlin_shifts" and np.dtype(dtype_str).kind == "c"
        else dtype_str
    )
    kern = _specialize_wideband_2d_kernel(kind, eff_dt, is_real_k=is_real_k)
    return compile_native_c_kernel(
        kern,
        lambda s: _apply_wideband_2d_c_schedule(s, kind, eff_dt, parallel=parallel),
    ).auto_checking_once()


# Read-only D4 quadrant rotation table: q_map[rotq, q] = (q - rotq) % 4
D4_QUADRANT_MAP: np.ndarray = np.array(
    [
        [0, 1, 2, 3],
        [3, 0, 1, 2],
        [2, 3, 0, 1],
        [1, 2, 3, 0],
    ],
    dtype=np.int32,
)
D4_QUADRANT_MAP.setflags(write=False)

ROKHLIN_CHILD_SX: np.ndarray = np.array([-0.25, 0.25, -0.25, 0.25], dtype=np.float64)
ROKHLIN_CHILD_SY: np.ndarray = np.array([-0.25, -0.25, 0.25, 0.25], dtype=np.float64)
ROKHLIN_CHILD_SX.setflags(write=False)
ROKHLIN_CHILD_SY.setflags(write=False)


# ---------------------------------------------------------------------------
# 4. Verified AOT External C99 Helpers via volumential._native (AOTExternalCModule)
#    (Quadtree/Lists, Hankel/Bessel Miller special functions, Stockham 2/3/4/5 FFT)
# ---------------------------------------------------------------------------

_WIDEBAND_2D_EXT_C_SOURCE: str = r"""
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

#define TWO_OVER_PI 0.636619772367581343075535053490057448
#define INV_SQRT2   0.707106781186547524400844362104849039
#define EULER_GAMMA 0.577215664901532860606512090082402431

/* -------------------------------------------------------------------------
 * A. Fast Full-FP64 Hankel H_0^(1)(z), H_1^(1)(z) (Real & Upper Half-Plane)
 * ------------------------------------------------------------------------- */

static const double CHEB_R1_J0[13] = {
    5.01270809844694687e-02, -6.65223007764405017e-01,
    2.48983703498281222e-01, -3.32527231700355530e-02,
    2.31141793046930888e-03, -9.91127741993627631e-05,
    2.89167086411912244e-06, -6.12108585762438651e-08,
    9.83864975601100866e-10, -1.24232187037609521e-11,
    1.26398891353574072e-13, -7.14706072102444523e-16,
   -2.42861286636752993e-16
};
static const double CHEB_R1_J1[13] = {
    1.91369292433336086e-01, -2.53615218307906398e-01,
    5.01270809844695103e-02, -4.63151480962496753e-03,
    2.47996229415868574e-04, -8.67894868614854653e-06,
    2.14293916972474463e-07, -3.93609307647313500e-09,
    5.59117873527581466e-11, -6.32535690492375124e-13,
    5.82867087928207184e-15,  1.17961196366422882e-16,
   -1.59594559789866253e-16
};
static const double CHEB_R1_Y0[13] = {
    3.47241443109749415e-01,  1.65198517546482904e-01,
   -2.14248185697088811e-01,  3.83362182506312432e-02,
   -3.11035381228595698e-03,  1.47711066775746414e-04,
   -4.64575823563156964e-06,  1.04304431702839651e-07,
   -1.75912805155942209e-09,  2.31304558839795504e-11,
   -2.43860487358915634e-13,  2.16493489801905525e-15,
    1.38777878078144568e-17
};
static const double CHEB_R1_Y1[13] = {
    3.10422388376929079e-02,  1.69102101343426264e-01,
   -5.17966743481080016e-02,  5.83380933783089056e-03,
   -3.52918238798634321e-04,  1.34641269336835401e-05,
   -3.55108411179833050e-07,  6.87712925669103914e-09,
   -1.02080009375948855e-10,  1.19903566242474113e-12,
   -1.11785580791945449e-14, -1.64798730217796674e-16,
    2.04697370165263237e-16
};

static const double CHEB_R2_P0[14] = {
    9.97929098202655296e-01, -1.78851082679752074e-03,
   -1.94484140878382151e-04,  6.28296841794185396e-06,
    8.02895986427935544e-08, -2.43621770208293609e-08,
    1.62868032785802493e-09, -2.10608132241130811e-11,
   -9.04383757425447901e-12,  1.34432334545288214e-12,
   -1.06594471811363560e-13,  2.69065815379743811e-15,
    1.11022302462515654e-15, -8.48994077654531414e-17
};
static const double CHEB_R2_Q0[14] = {
   -2.04192007682674516e-02, -9.95043613865240900e-03,
    9.92421315840330808e-05,  5.20928954554776511e-06,
   -4.09384303037339881e-07,  9.73664538231333587e-09,
    1.00794869570917368e-09, -1.55196283724616935e-10,
    1.06966862859100357e-11, -9.58030631949840660e-14,
   -8.79649702751763928e-14,  1.46737197556155787e-14,
   -1.38196235500905282e-15,  7.44400456308871081e-17
};
static const double CHEB_R2_P1[14] = {
    1.00349726350845647e+00,  3.04001253774549215e-03,
    3.41553869330755413e-04, -8.43007924016389669e-06,
   -1.41363450187500574e-07,  3.12036470126616563e-08,
   -1.89511632530572103e-09,  1.42556946639495113e-11,
    1.11858888165189073e-11, -1.54462064054260890e-12,
    1.14366032983739643e-13, -1.08410012992809393e-15,
   -7.83686840911875182e-16,  4.04904867804468847e-16
};
static const double CHEB_R2_Q1[14] = {
    6.19118623043957567e-02,  3.05855054862389716e-02,
   -1.43231006023461743e-04, -8.06021813999268130e-06,
    5.30037392965986035e-07, -1.02240728836564806e-08,
   -1.33795049753356938e-09,  1.84746523634871096e-10,
   -1.18319226965055314e-11,  2.74339374746713305e-14,
    1.05811193140681326e-13, -1.65394658753073407e-14,
    1.55288363867147347e-15, -4.95926829014545992e-17
};

static const double CHEB_R3_P0[11] = {
    9.99747292248294506e-01, -2.07350976098637680e-04,
   -2.31022419467337897e-05,  1.04250863482609665e-07,
    5.04015701766983641e-09, -1.08353459538079728e-10,
   -1.89282663617026011e-12,  1.57340807049877190e-13,
   -1.70234197109190676e-15, -3.99680288865056364e-16,
    2.07241631263362557e-16
};
static const double CHEB_R3_Q0[11] = {
   -7.14370063580908096e-03, -3.23585655241900990e-03,
    4.11814578712265522e-06,  2.92557667348180173e-07,
   -3.15364710214149913e-09, -1.00327182961842029e-10,
    4.04859670094515083e-12,  1.35158666666098291e-14,
   -6.09379445052719412e-15,  2.00534033822918890e-16,
   -1.07552855510562043e-17
};
static const double CHEB_R3_P1[11] = {
    1.00042190688008281e+00,  3.46513035003666748e-04,
    3.87819742110995209e-05, -1.34949838992426413e-07,
   -6.61567144769984792e-09,  1.29677453960160476e-10,
    2.37549239538263156e-12, -1.82875936616255790e-13,
    2.16123415460363788e-15, -1.48029736616687537e-17,
    8.88178419700125282e-17
};
static const double CHEB_R3_Q1[11] = {
    2.14594645142419313e-02,  9.73846263699286105e-03,
   -5.79153630177302749e-06, -4.14870716125328065e-07,
    3.89111005846820551e-09,  1.26741938934656539e-10,
   -4.74839149481690989e-12, -2.05805280225253760e-14,
    6.98399671428262536e-15, -2.01343571445041404e-16,
    4.16333634234433687e-18
};

/* Asymptotic series coefficients for x >= 32:
 * P_nu(x) = sum_{m=0}^5 (-1)^m a_{2m}(nu) / x^{2m}
 * Q_nu(x) = (1/x) * sum_{m=0}^5 (-1)^m a_{2m+1}(nu) / x^{2m} */
static const double ASYMP_P0[6] = {
    1.0,
   -7.03125000000000000e-02,
    1.12152099609375000e-01,
   -5.72501420974731445e-01,
    6.07404200127348304e+00,
   -1.10017140269246738e+02
};
static const double ASYMP_Q0[6] = {
   -1.25000000000000000e-01,
    7.32421875000000000e-02,
   -2.27108001708984375e-01,
    1.72772750258445740e+00,
   -2.43805296995560639e+01,
    5.51335896122020585e+02
};
static const double ASYMP_P1[6] = {
    1.0,
    1.17187500000000000e-01,
   -1.44195556640625000e-01,
    6.77519083023071289e-01,
   -6.89029166678905487e+00,
    1.21597891876535907e+02
};
static const double ASYMP_Q1[6] = {
    3.75000000000000000e-01,
   -1.02539062500000000e-01,
    2.77576446533203125e-01,
   -1.99353173375129700e+00,
    2.72488273112685418e+01,
   -6.03844076705070200e+02
};

static inline double cheb_clenshaw(const double *c, int n, double t) {
    double two_t = 2.0 * t;
    double b1 = 0.0, b2 = 0.0;
    for (int k = n - 1; k >= 1; --k) {
        double b0 = two_t * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return t * b1 - b2 + c[0];
}

static inline void hankel0_real(
    double x,
    double *h0r, double *h0i
) {
    if (x <= 4.0) {
        double s = x * x;
        double t = s * 0.125 - 1.0;
        double j0v = cheb_clenshaw(CHEB_R1_J0, 13, t);
        double y0v = cheb_clenshaw(CHEB_R1_Y0, 13, t) + (TWO_OVER_PI * log(x)) * j0v;
        *h0r = j0v; *h0i = y0v;
        return;
    }
    double inv_x = 1.0 / x;
    double p0, q0;
    if (x <= 12.0) {
        double t = 12.0 * inv_x - 2.0;
        p0 = cheb_clenshaw(CHEB_R2_P0, 14, t);
        q0 = cheb_clenshaw(CHEB_R2_Q0, 14, t);
    } else if (x <= 32.0) {
        double t = (192.0 * inv_x - 11.0) * 0.2;
        p0 = cheb_clenshaw(CHEB_R3_P0, 11, t);
        q0 = cheb_clenshaw(CHEB_R3_Q0, 11, t);
    } else {
        double u2 = inv_x * inv_x;
        p0 = ASYMP_P0[5];
        q0 = ASYMP_Q0[5];
        for (int m = 4; m >= 0; --m) {
            p0 = p0 * u2 + ASYMP_P0[m];
            q0 = q0 * u2 + ASYMP_Q0[m];
        }
        q0 *= inv_x;
    }
    double sc = sqrt(TWO_OVER_PI * inv_x);
    double cx = cos(x);
    double sx = sin(x);
    double ph_r = (cx + sx) * (INV_SQRT2 * sc);
    double ph_i = (sx - cx) * (INV_SQRT2 * sc);
    *h0r = ph_r * p0 - ph_i * q0;
    *h0i = ph_r * q0 + ph_i * p0;
}

static inline void hankel01_real(
    double x,
    double *h0r, double *h0i,
    double *h1r, double *h1i
) {
    if (x <= 4.0) {
        double s = x * x;
        double t = s * 0.125 - 1.0; /* (2*s - 16)/16 */
        double j0v = cheb_clenshaw(CHEB_R1_J0, 13, t);
        double j1v = x * cheb_clenshaw(CHEB_R1_J1, 13, t);
        double lx = log(x);
        double tlx = TWO_OVER_PI * lx;
        double y0v = cheb_clenshaw(CHEB_R1_Y0, 13, t) + tlx * j0v;
        double y1v = (
            x * cheb_clenshaw(CHEB_R1_Y1, 13, t) + tlx * j1v - TWO_OVER_PI / x
        );
        *h0r = j0v; *h0i = y0v;
        *h1r = j1v; *h1i = y1v;
        return;
    }
    double inv_x = 1.0 / x;
    double p0, q0, p1, q1;
    if (x <= 12.0) {
        /* u = 4/x in [1/3, 1], t = (2*u - 4/3)/(2/3) = 3*u - 2 */
        double t = 12.0 * inv_x - 2.0;
        p0 = cheb_clenshaw(CHEB_R2_P0, 14, t);
        q0 = cheb_clenshaw(CHEB_R2_Q0, 14, t);
        p1 = cheb_clenshaw(CHEB_R2_P1, 14, t);
        q1 = cheb_clenshaw(CHEB_R2_Q1, 14, t);
    } else if (x <= 32.0) {
        /* u = 12/x in [3/8, 1], t = (2*u - 11/8)/(5/8) = (16*u - 11)/5 */
        double u = 12.0 * inv_x;
        double t = (16.0 * u - 11.0) * 0.2;
        p0 = cheb_clenshaw(CHEB_R3_P0, 11, t);
        q0 = cheb_clenshaw(CHEB_R3_Q0, 11, t);
        p1 = cheb_clenshaw(CHEB_R3_P1, 11, t);
        q1 = cheb_clenshaw(CHEB_R3_Q1, 11, t);
    } else {
        double u2 = inv_x * inv_x;
        p0 = ASYMP_P0[5];
        q0 = ASYMP_Q0[5];
        p1 = ASYMP_P1[5];
        q1 = ASYMP_Q1[5];
        for (int m = 4; m >= 0; --m) {
            p0 = p0 * u2 + ASYMP_P0[m];
            q0 = q0 * u2 + ASYMP_Q0[m];
            p1 = p1 * u2 + ASYMP_P1[m];
            q1 = q1 * u2 + ASYMP_Q1[m];
        }
        q0 *= inv_x;
        q1 *= inv_x;
    }
    double sc = sqrt(TWO_OVER_PI * inv_x);
    double cx = cos(x);
    double sx = sin(x);
    /* exp(i*(x - pi/4)) = ((cx + sx) + i*(sx - cx)) / sqrt(2) */
    double ph_r = (cx + sx) * (INV_SQRT2 * sc);
    double ph_i = (sx - cx) * (INV_SQRT2 * sc);
    *h0r = ph_r * p0 - ph_i * q0;
    *h0i = ph_r * q0 + ph_i * p0;
    /* -i * exp(i*(x - pi/4)) = ph_i - i*ph_r */
    double p1r = ph_i;
    double p1i = -ph_r;
    *h1r = p1r * p1 - p1i * q1;
    *h1i = p1r * q1 + p1i * p1;
}

/* Complex square root with non-negative real part (principal branch). */
static inline void csqrt_principal(double ar, double ai, double *rr, double *ri) {
    double mag = hypot(ar, ai);
    if (mag == 0.0) {
        *rr = 0.0; *ri = 0.0;
        return;
    }
    if (ar >= 0.0) {
        double u = sqrt(0.5 * (mag + ar));
        *rr = u;
        *ri = (u > 0.0) ? (0.5 * ai / u) : 0.0;
    } else {
        double v = sqrt(0.5 * (mag - ar));
        if (ai < 0.0) v = -v;
        *rr = (v != 0.0) ? (0.5 * ai / v) : 0.0;
        *ri = v;
    }
}

/* Watson trapezoidal weights (h = 0.22, N = 29 -> U = 6.16, exp(-U^2) = 3e-17) */
#define WATSON_N 29
static const double WATSON_U2[WATSON_N] = {
    0.00000000000000000e+00, 4.83999999999999986e-02, 1.93599999999999994e-01,
    4.35600000000000043e-01, 7.74399999999999977e-01, 1.21000000000000019e+00,
    1.74240000000000017e+00, 2.37159999999999993e+00, 3.09759999999999991e+00,
    3.92039999999999988e+00, 4.84000000000000075e+00, 5.85639999999999983e+00,
    6.96960000000000068e+00, 8.17959999999999887e+00, 9.48639999999999972e+00,
    1.08899999999999988e+01, 1.23903999999999996e+01, 1.39876000000000023e+01,
    1.56815999999999995e+01, 1.74723999999999968e+01, 1.93600000000000030e+01,
    2.13444000000000003e+01, 2.34255999999999993e+01, 2.56035999999999966e+01,
    2.78784000000000027e+01, 3.02500000000000000e+01, 3.27183999999999955e+01,
    3.52836000000000070e+01, 3.79455999999999989e+01
};
static const double WATSON_WE[WATSON_N] = {
    1.10000000000000001e-01, 2.09605574156706415e-01, 1.81277235332974712e-01,
    1.42312813447668551e-01, 1.01415662966383394e-01, 6.56034014745752181e-02,
    3.85219244850249359e-02, 2.05328808756615640e-02, 9.93463907146940016e-03,
    4.36329517658067077e-03, 1.73955189135055564e-03, 6.29535864801268326e-04,
    2.06806345279750969e-04, 6.16690895312597747e-05, 1.66928890830831077e-05,
    4.10162331293370698e-06, 9.14829861542665546e-07, 1.85218851005094693e-07,
    3.40400612928693727e-08, 5.67878955958893393e-09, 8.59966455538267007e-10,
    1.18213626683640307e-10, 1.47507419512260377e-11, 1.67078467826266039e-12,
    1.71785853321621344e-13, 1.60329930108033236e-14, 1.35832002751317254e-15,
    1.04459970568909666e-16, 7.29219021026558863e-18
};

static inline void hankel01_complex(
    double zr, double zi,
    double *h0r, double *h0i,
    double *h1r, double *h1i
) {
    if (zi == 0.0 && zr > 0.0) {
        hankel01_real(zr, h0r, h0i, h1r, h1i);
        return;
    }
    if (zi > 700.0) {
        *h0r = 0.0; *h0i = 0.0; *h1r = 0.0; *h1i = 0.0;
        return;
    }
    double zabs = hypot(zr, zi);
    if (zabs < 5.5) {
        /* Exact complex power series for J_0, J_1, Y_0, Y_1 */
        /* w = -z^2 / 4 */
        double wr = -0.25 * (zr * zr - zi * zi);
        double wi = -0.5 * (zr * zi);
        double j0r = 1.0, j0i = 0.0;
        double tr = 1.0, ti = 0.0;
        double s0r = 0.0, s0i = 0.0;
        /* J_1(z) = (z/2) * sum_{k=0} w^k / (k!(k+1)!) */
        double j1_r = 1.0, j1_i = 0.0;
        double t1r = 1.0, t1i = 0.0;
        double s1r = 1.0, s1i = 0.0; /* k=0: harmonic H_0 + H_1 = 1 */
        double Hk = 0.0;
        for (int k = 1; k <= 26; ++k) {
            double inv_k2 = 1.0 / ((double)k * (double)k);
            double ntr = (tr * wr - ti * wi) * inv_k2;
            double nti = (tr * wi + ti * wr) * inv_k2;
            tr = ntr; ti = nti;
            Hk += 1.0 / (double)k;
            j0r += tr; j0i += ti;
            s0r += Hk * tr; s0i += Hk * ti;

            double inv_kk1 = 1.0 / ((double)k * (double)(k + 1));
            double nt1r = (t1r * wr - t1i * wi) * inv_kk1;
            double nt1i = (t1r * wi + t1i * wr) * inv_kk1;
            t1r = nt1r; t1i = nt1i;
            j1_r += t1r; j1_i += t1i;
            double hk_pair = 2.0 * Hk + 1.0 / (double)(k + 1);
            s1r += hk_pair * t1r; s1i += hk_pair * t1i;
            if (fabs(tr) + fabs(ti) < 1e-18 * (fabs(j0r) + fabs(j0i) + 1e-30)) {
                break;
            }
        }
        /* J_1 = (z/2) * j1_ */
        double hz_r = 0.5 * zr, hz_i = 0.5 * zi;
        double J1r = hz_r * j1_r - hz_i * j1_i;
        double J1i = hz_r * j1_i + hz_i * j1_r;
        double S1r = hz_r * s1r - hz_i * s1i;
        double S1i = hz_r * s1i + hz_i * s1r;

        /* ln(z/2) + gamma */
        double lr = log(0.5 * zabs) + EULER_GAMMA;
        double li = atan2(zi, zr);

        /* Y_0(z) = (2/pi) * ((ln(z/2)+gamma)*J_0(z) - s0) */
        double y0r = TWO_OVER_PI * ((lr * j0r - li * j0i) - s0r);
        double y0i = TWO_OVER_PI * ((lr * j0i + li * j0r) - s0i);

        /* Y_1(z) = (2/pi) * ((ln(z/2)+gamma)*J_1(z) - 1/z - 0.5*S1) */
        double inv_z2 = 1.0 / (zr * zr + zi * zi);
        double izr = zr * inv_z2;
        double izi = -zi * inv_z2;
        double y1r = TWO_OVER_PI * ((lr * J1r - li * J1i) - izr - 0.5 * S1r);
        double y1i = TWO_OVER_PI * ((lr * J1i + li * J1r) - izi - 0.5 * S1i);

        /* H = J + i*Y = (Jr - Yi) + i*(Ji + Yr) */
        *h0r = j0r - y0i;
        *h0i = j0i + y0r;
        *h1r = J1r - y1i;
        *h1i = J1i + y1r;
        return;
    }

    /* Watson's integral for |z| >= 5.5, Im(z) >= 0:
     * H_0^(1)(z) = (2/pi)*sqrt(2/z)*exp(i(z-pi/4))
     *              * sum w_j exp(-u_j^2) / sqrt(1 + i*u_j^2/(2z))
     * H_1^(1)(z) = (4/pi)*sqrt(2/z)*(-i)*exp(i(z-pi/4))
     *              * sum w_j exp(-u_j^2) * u_j^2 * sqrt(1 + i*u_j^2/(2z))
     */
    double inv_2z2 = 0.5 / (zr * zr + zi * zi);
    /* i / (2*z) = i*(zr - i*zi)/(2*|z|^2) = (zi + i*zr) / (2*|z|^2) */
    double iz2_r = zi * inv_2z2;
    double iz2_i = zr * inv_2z2;

    double I0r = 0.0, I0i = 0.0;
    double I1r = 0.0, I1i = 0.0;
    for (int j = 0; j < WATSON_N; ++j) {
        double u2 = WATSON_U2[j];
        double we = WATSON_WE[j];
        double fr, fi;
        csqrt_principal(1.0 + u2 * iz2_r, u2 * iz2_i, &fr, &fi);
        double inv_f2 = 1.0 / (fr * fr + fi * fi);
        I0r += we * fr * inv_f2;
        I0i -= we * fi * inv_f2;
        double weu2 = we * u2;
        I1r += weu2 * fr;
        I1i += weu2 * fi;
    }

    /* 2/z = 2*(zr - i*zi)/|z|^2 */
    double two_over_z_r = 4.0 * zr * inv_2z2;
    double two_over_z_i = -4.0 * zi * inv_2z2;
    double sr, si;
    csqrt_principal(two_over_z_r, two_over_z_i, &sr, &si);

    /* exp(i*(zr + i*zi) - i*pi/4) = exp(-zi) * exp(i*(zr - pi/4)) */
    double damp = exp(-zi) * INV_SQRT2;
    double cz = cos(zr), sz = sin(zr);
    double er = damp * (cz + sz);
    double ei = damp * (sz - cz);

    double pr = sr * er - si * ei;
    double pi_ = sr * ei + si * er;

    *h0r = TWO_OVER_PI * (pr * I0r - pi_ * I0i);
    *h0i = TWO_OVER_PI * (pr * I0i + pi_ * I0r);
    /* -i * (pr + i*pi_) = pi_ - i*pr */
    double p1r = 2.0 * TWO_OVER_PI * pi_;
    double p1i = -2.0 * TWO_OVER_PI * pr;
    *h1r = p1r * I1r - p1i * I1i;
    *h1i = p1r * I1i + p1i * I1r;
}

/* -------------------------------------------------------------------------
 * B. Scaled Bessel J_n(z)/rscale^n and Scaled Hankel rscale^n H_n^(1)(z)
 * ------------------------------------------------------------------------- */

static inline int miller_start_order(int p, double zabs) {
    int iz = (int)ceil(zabs);
    int n0 = (p > iz) ? p : iz;
    int delta = (int)ceil(12.5 * cbrt((double)n0 + 1.0) + 26.0);
    if (delta < 34) delta = 34;
    int M = n0 + delta;
    if (M & 1) M += 1;
    return M;
}

/* Computes jout[n] = J_n(x) / rscale^n for n = 0..p (real x >= 0). */
static void bessel_jn_scaled_real(
    int p, double x, double rscale, double *jout, double *work
) {
    if (x == 0.0) {
        jout[0] = 1.0;
        for (int n = 1; n <= p; ++n) jout[n] = 0.0;
        return;
    }
    if (x < 1e-300) {
        /* Exact small-argument limit: J_n(x)/rscale^n = (x/(2*rscale))^n / n! */
        double r = x / (2.0 * rscale);
        jout[0] = 1.0;
        for (int n = 1; n <= p; ++n) jout[n] = jout[n - 1] * r / (double)n;
        return;
    }
    int M = miller_start_order(p, x);

    double inv_x = 1.0 / x;
    double rs2 = rscale * rscale;
    double two_rs_inv_x = 2.0 * rscale * inv_x;

    work[M + 1] = 0.0;
    work[M] = 1.0;
    int hi_nz = M;
    for (int n = M; n >= 1; --n) {
        double v = ((double)n * two_rs_inv_x) * work[n] - rs2 * work[n + 1];
        work[n - 1] = v;
        double av = fabs(v);
        if (av > 1e100) {
            double sc = 1.0 / av;
            for (int k = n - 1; k <= hi_nz; ++k) work[k] *= sc;
            while (hi_nz > n && work[hi_nz] == 0.0) --hi_nz;
        }
    }
    double inv_norm;
    if (rscale == 1.0 && x >= 10.0) {
        /* Exact least-squares normalization against (J_0(x), J_1(x)) avoids
         * O(sqrt(x)) Neumann-sum cancellation at extreme x = 10^5..10^6. */
        double h0r, h0i, h1r, h1i;
        hankel01_real(x, &h0r, &h0i, &h1r, &h1i);
        double w0 = work[0], w1 = work[1];
        inv_norm = (h0r * w0 + h1r * w1) / (w0 * w0 + w1 * w1);
    } else {
        /* Normalize via 1 = j_0 + 2 * sum_{k=1}^{M/2} rscale^{2k} * j_{2k} */
        double norm = work[0];
        double rs_pow = rs2;
        for (int k = 2; k <= hi_nz; k += 2) {
            norm += 2.0 * rs_pow * work[k];
            rs_pow *= rs2;
            if (rs_pow < 1e-300) break;
        }
        inv_norm = 1.0 / norm;
    }
    for (int n = 0; n <= p; ++n) {
        jout[n] = work[n] * inv_norm;
    }
}

/* Computes (jr[n], ji[n]) = J_n(z) / rscale^n for n = 0..p (complex z, Im(z)>=0). */
static void bessel_jn_scaled_complex(
    int p, double zr, double zi, double rscale,
    double *jr, double *ji, double *wr, double *wi
) {
    if (zi == 0.0 && zr >= 0.0) {
        bessel_jn_scaled_real(p, zr, rscale, jr, wr);
        memset(ji, 0, (size_t)(p + 1) * sizeof(double));
        return;
    }
    double zabs = hypot(zr, zi);
    if (zabs == 0.0) {
        jr[0] = 1.0; ji[0] = 0.0;
        for (int n = 1; n <= p; ++n) { jr[n] = 0.0; ji[n] = 0.0; }
        return;
    }
    if (zabs < 1e-300) {
        /* Exact small-argument limit: J_n(z)/rscale^n = (z/(2*rscale))^n / n! */
        double rr = zr / (2.0 * rscale);
        double ri = zi / (2.0 * rscale);
        jr[0] = 1.0; ji[0] = 0.0;
        for (int n = 1; n <= p; ++n) {
            double inv_n = 1.0 / (double)n;
            double pr = jr[n - 1], pi_ = ji[n - 1];
            jr[n] = (pr * rr - pi_ * ri) * inv_n;
            ji[n] = (pr * ri + pi_ * rr) * inv_n;
        }
        return;
    }
    int M = miller_start_order(p, zabs);

    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double inv_zr = zr * inv_z2;
    double inv_zi = -zi * inv_z2;
    double two_rs = 2.0 * rscale;
    double rs2 = rscale * rscale;

    wr[M + 1] = 0.0; wi[M + 1] = 0.0;
    wr[M] = 1.0;     wi[M] = 0.0;
    int hi_nz = M;
    for (int n = M; n >= 1; --n) {
        double c = (double)n * two_rs;
        double ar = c * inv_zr;
        double ai = c * inv_zi;
        double vr = (ar * wr[n] - ai * wi[n]) - rs2 * wr[n + 1];
        double vi = (ar * wi[n] + ai * wr[n]) - rs2 * wi[n + 1];
        wr[n - 1] = vr;
        wi[n - 1] = vi;
        double av = fabs(vr) + fabs(vi);
        if (av > 1e100) {
            double sc = 1.0 / av;
            for (int k = n - 1; k <= hi_nz; ++k) {
                wr[k] *= sc;
                wi[k] *= sc;
            }
            while (hi_nz > n && wr[hi_nz] == 0.0 && wi[hi_nz] == 0.0) --hi_nz;
        }
    }
    /* Normalize via exp(-i*z) = j_0 + 2 * sum_{k=1}^M (-i * rscale)^k * j_k */
    double nr = wr[0], ni = wi[0];
    double pr = 0.0, pi_ = -rscale; /* (-i * rscale)^1 */
    for (int k = 1; k <= hi_nz; ++k) {
        nr += 2.0 * (pr * wr[k] - pi_ * wi[k]);
        ni += 2.0 * (pr * wi[k] + pi_ * wr[k]);
        /* multiply (pr, pi_) by (-i * rscale): (pi_ * rscale, -pr * rscale) */
        double npr = pi_ * rscale;
        double npi = -pr * rscale;
        pr = npr; pi_ = npi;
        if (fabs(pr) + fabs(pi_) < 1e-300) break;
    }
    /* exp(-i*(zr + i*zi)) = exp(zi) * (cos(zr) - i*sin(zr)) */
    double eg = exp(zi);
    double tr = eg * cos(zr);
    double ti = -eg * sin(zr);
    double inv_n2 = 1.0 / (nr * nr + ni * ni);
    double sr = (tr * nr + ti * ni) * inv_n2;
    double si = (ti * nr - tr * ni) * inv_n2;
    for (int n = 0; n <= p; ++n) {
        jr[n] = wr[n] * sr - wi[n] * si;
        ji[n] = wr[n] * si + wi[n] * sr;
    }
}

/* Computes (hr[n], hi[n]) = rscale^n * H_n^(1)(z) for n = 0..p. */
static void hankel_hn_scaled(
    int p, double zr, double zi, double rscale,
    double *hr, double *hi, double *work
) {
    double h0r, h0i, h1r, h1i;
    hankel01_complex(zr, zi, &h0r, &h0i, &h1r, &h1i);
    hr[0] = h0r; hi[0] = h0i;
    if (p == 0) return;

    if (zi == 0.0 && zr > 0.0) {
        /* Real z > 0: J_n via Miller * rscale^n + Y_n via upward recurrence */
        double rs2 = rscale * rscale;
        double two_rs_inv_x = 2.0 * rscale / zr;
        hi[1] = rscale * h1i;
        for (int n = 1; n < p; ++n) {
            hi[n + 1] = ((double)n * two_rs_inv_x) * hi[n] - rs2 * hi[n - 1];
        }
        /* Compute unscaled J_n(x) via Miller, then multiply by rscale^n */
        bessel_jn_scaled_real(p, zr, 1.0, hr, work);
        double rp = 1.0;
        for (int n = 0; n <= p; ++n) {
            hr[n] *= rp;
            rp *= rscale;
        }
        return;
    }

    /* Complex z (Im(z) > 0): scaled upward recurrence is stable */
    hr[1] = rscale * h1r;
    hi[1] = rscale * h1i;
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double two_rs_iz_r = 2.0 * rscale * zr * inv_z2;
    double two_rs_iz_i = -2.0 * rscale * zi * inv_z2;
    double rs2 = rscale * rscale;
    for (int n = 1; n < p; ++n) {
        double ar = (double)n * two_rs_iz_r;
        double ai = (double)n * two_rs_iz_i;
        hr[n + 1] = (ar * hr[n] - ai * hi[n]) - rs2 * hr[n - 1];
        hi[n + 1] = (ar * hi[n] + ai * hr[n]) - rs2 * hi[n - 1];
    }
}

/* -------------------------------------------------------------------------
 * C. Stockham Mixed-Radix 2/3/4/5 Complex 1D FFT (Precomputed Twiddles)
 * ------------------------------------------------------------------------- */

typedef struct {
    int n;
    int n_stages;
    int rad[40];
    int m_stage[40];
    int q_stage[40];
    int tw_off[40];
    double *tw_r;
    double *tw_i;
} FFTPlan235;

static int fft_plan_init(FFTPlan235 *plan, int n, int num_threads) {
    memset(plan, 0, sizeof(FFTPlan235));
    plan->n = n;
    if (n <= 1) return 0;

    int m = 1;
    int rem = n;
    int ns = 0;
    size_t total_tw = 0;
    while (rem > 1 && ns < 40) {
        int r;
        if ((rem & 3) == 0) r = 4;
        else if ((rem & 1) == 0) r = 2;
        else if ((rem % 3) == 0) r = 3;
        else if ((rem % 5) == 0) r = 5;
        else r = rem;
        int q = rem / r;
        plan->rad[ns] = r;
        plan->m_stage[ns] = m;
        plan->q_stage[ns] = q;
        plan->tw_off[ns] = (int)total_tw;
        if (r == 2 || r == 3 || r == 4 || r == 5) {
            total_tw += (size_t)m;
        }
        m *= r;
        rem = q;
        ++ns;
    }
    plan->n_stages = ns;
    if (total_tw == 0) return 0;

    plan->tw_r = (double *)malloc(total_tw * sizeof(double));
    plan->tw_i = (double *)malloc(total_tw * sizeof(double));
    if (!plan->tw_r || !plan->tw_i) {
        free(plan->tw_r); free(plan->tw_i);
        plan->tw_r = NULL; plan->tw_i = NULL;
        return -1;
    }
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    for (int s = 0; s < ns; ++s) {
        int r = plan->rad[s];
        if (r != 2 && r != 3 && r != 4 && r != 5) continue;
        int ms = plan->m_stage[s];
        int off = plan->tw_off[s];
        double ang_base = (2.0 * M_PI) / (double)(r * ms);
        double *tr = plan->tw_r + off;
        double *ti = plan->tw_i + off;
        if (ms >= 2048) {
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < ms; ++j) {
                double ang = ang_base * (double)j;
                tr[j] = cos(ang);
                ti[j] = sin(ang);
            }
        } else {
            for (int j = 0; j < ms; ++j) {
                double ang = ang_base * (double)j;
                tr[j] = cos(ang);
                ti[j] = sin(ang);
            }
        }
    }
    return 0;
}

static void fft_plan_free(FFTPlan235 *plan) {
    free(plan->tw_r);
    free(plan->tw_i);
    plan->tw_r = NULL;
    plan->tw_i = NULL;
}

static void fft_stockham_exec(
    const FFTPlan235 *plan,
    const double *restrict in_r, const double *restrict in_i,
    double *restrict out_r, double *restrict out_i,
    int sign,
    double *restrict buf_r, double *restrict buf_i
) {
    int n = plan->n;
    if (n <= 1) {
        if (n == 1) {
            out_r[0] = in_r[0];
            out_i[0] = in_i[0];
        }
        return;
    }
    double *ar = out_r, *ai = out_i;
    double *br = buf_r, *bi = buf_i;
    if (in_r != out_r) memcpy(ar, in_r, (size_t)n * sizeof(double));
    if (in_i != out_i) memcpy(ai, in_i, (size_t)n * sizeof(double));

    const double s_sgn = (sign > 0) ? 1.0 : -1.0;
    const double c3_1 = -0.5;
    const double s3_1 = s_sgn * 0.866025403784438646763723170752936183;
    const double c5_1 =  0.309016994374947424102293417182819059;
    const double s5_1 = s_sgn * 0.951056516295153572116439333379382143;
    const double c5_2 = -0.809016994374947424102293417182819059;
    const double s5_2 = s_sgn * 0.587785252292473129168705954639072769;

    for (int st = 0; st < plan->n_stages; ++st) {
        int r = plan->rad[st];
        int m = plan->m_stage[st];
        int q = plan->q_stage[st];
        const double *twr = plan->tw_r + plan->tw_off[st];
        const double *twi = plan->tw_i + plan->tw_off[st];

        if (r == 2) {
            if (m == 1) {
                for (int k = 0; k < q; ++k) {
                    double x0r = ar[k],     x0i = ai[k];
                    double x1r = ar[k + q], x1i = ai[k + q];
                    br[2 * k]     = x0r + x1r; bi[2 * k]     = x0i + x1i;
                    br[2 * k + 1] = x0r - x1r; bi[2 * k + 1] = x0i - x1i;
                }
            } else {
                for (int k = 0; k < q; ++k) {
                    const double *a0r = ar + k * m;
                    const double *a0i = ai + k * m;
                    const double *a1r = ar + (k + q) * m;
                    const double *a1i = ai + (k + q) * m;
                    double *b0r = br + (2 * k) * m;
                    double *b0i = bi + (2 * k) * m;
                    double *b1r = br + (2 * k + 1) * m;
                    double *b1i = bi + (2 * k + 1) * m;
                    for (int j = 0; j < m; ++j) {
                        double wr = twr[j], wi = s_sgn * twi[j];
                        double x0r = a0r[j], x0i = a0i[j];
                        double x1r = a1r[j], x1i = a1i[j];
                        double t1r = wr * x1r - wi * x1i;
                        double t1i = wr * x1i + wi * x1r;
                        b0r[j] = x0r + t1r; b0i[j] = x0i + t1i;
                        b1r[j] = x0r - t1r; b1i[j] = x0i - t1i;
                    }
                }
            }
        } else if (r == 4) {
            if (m == 1) {
                for (int k = 0; k < q; ++k) {
                    double x0r = ar[k],         x0i = ai[k];
                    double x1r = ar[k + q],     x1i = ai[k + q];
                    double x2r = ar[k + 2 * q], x2i = ai[k + 2 * q];
                    double x3r = ar[k + 3 * q], x3i = ai[k + 3 * q];
                    double s0r = x0r + x2r, s0i = x0i + x2i;
                    double s1r = x0r - x2r, s1i = x0i - x2i;
                    double s2r = x1r + x3r, s2i = x1i + x3i;
                    double s3r = x1r - x3r, s3i = x1i - x3i;
                    double j3r = -s_sgn * s3i;
                    double j3i =  s_sgn * s3r;
                    int o0 = 4 * k;
                    br[o0]     = s0r + s2r; bi[o0]     = s0i + s2i;
                    br[o0 + 1] = s1r + j3r; bi[o0 + 1] = s1i + j3i;
                    br[o0 + 2] = s0r - s2r; bi[o0 + 2] = s0i - s2i;
                    br[o0 + 3] = s1r - j3r; bi[o0 + 3] = s1i - j3i;
                }
            } else {
                for (int k = 0; k < q; ++k) {
                    const double *a0r = ar + k * m;
                    const double *a0i = ai + k * m;
                    const double *a1r = ar + (k + q) * m;
                    const double *a1i = ai + (k + q) * m;
                    const double *a2r = ar + (k + 2 * q) * m;
                    const double *a2i = ai + (k + 2 * q) * m;
                    const double *a3r = ar + (k + 3 * q) * m;
                    const double *a3i = ai + (k + 3 * q) * m;
                    double *b0r = br + (4 * k) * m,     *b0i = bi + (4 * k) * m;
                    double *b1r = b0r + m,              *b1i = b0i + m;
                    double *b2r = b0r + 2 * m,          *b2i = b0i + 2 * m;
                    double *b3r = b0r + 3 * m,          *b3i = b0i + 3 * m;
                    for (int j = 0; j < m; ++j) {
                        double w1r = twr[j], w1i = s_sgn * twi[j];
                        double w2r = w1r * w1r - w1i * w1i;
                        double w2i = 2.0 * w1r * w1i;
                        double w3r = w2r * w1r - w2i * w1i;
                        double w3i = w2r * w1i + w2i * w1r;

                        double x0r = a0r[j], x0i = a0i[j];
                        double x1r = w1r * a1r[j] - w1i * a1i[j];
                        double x1i = w1r * a1i[j] + w1i * a1r[j];
                        double x2r = w2r * a2r[j] - w2i * a2i[j];
                        double x2i = w2r * a2i[j] + w2i * a2r[j];
                        double x3r = w3r * a3r[j] - w3i * a3i[j];
                        double x3i = w3r * a3i[j] + w3i * a3r[j];

                        double s0r = x0r + x2r, s0i = x0i + x2i;
                        double s1r = x0r - x2r, s1i = x0i - x2i;
                        double s2r = x1r + x3r, s2i = x1i + x3i;
                        double s3r = x1r - x3r, s3i = x1i - x3i;
                        double j3r = -s_sgn * s3i;
                        double j3i =  s_sgn * s3r;

                        b0r[j] = s0r + s2r; b0i[j] = s0i + s2i;
                        b1r[j] = s1r + j3r; b1i[j] = s1i + j3i;
                        b2r[j] = s0r - s2r; b2i[j] = s0i - s2i;
                        b3r[j] = s1r - j3r; b3i[j] = s1i - j3i;
                    }
                }
            }
        } else if (r == 3) {
            for (int k = 0; k < q; ++k) {
                const double *a0r = ar + k * m,         *a0i = ai + k * m;
                const double *a1r = ar + (k + q) * m,   *a1i = ai + (k + q) * m;
                const double *a2r = ar + (k + 2*q) * m, *a2i = ai + (k + 2*q) * m;
                double *b0r = br + (3 * k) * m, *b0i = bi + (3 * k) * m;
                double *b1r = b0r + m,          *b1i = b0i + m;
                double *b2r = b0r + 2 * m,      *b2i = b0i + 2 * m;
                for (int j = 0; j < m; ++j) {
                    double w1r = twr[j], w1i = s_sgn * twi[j];
                    double w2r = w1r * w1r - w1i * w1i;
                    double w2i = 2.0 * w1r * w1i;
                    double x0r = a0r[j], x0i = a0i[j];
                    double x1r = w1r * a1r[j] - w1i * a1i[j];
                    double x1i = w1r * a1i[j] + w1i * a1r[j];
                    double x2r = w2r * a2r[j] - w2i * a2i[j];
                    double x2i = w2r * a2i[j] + w2i * a2r[j];

                    double s_r = x1r + x2r, s_i = x1i + x2i;
                    double d_r = x1r - x2r, d_i = x1i - x2i;
                    double m1r = x0r + c3_1 * s_r;
                    double m1i = x0i + c3_1 * s_i;
                    double m2r = -s3_1 * d_i;
                    double m2i =  s3_1 * d_r;

                    b0r[j] = x0r + s_r; b0i[j] = x0i + s_i;
                    b1r[j] = m1r + m2r; b1i[j] = m1i + m2i;
                    b2r[j] = m1r - m2r; b2i[j] = m1i - m2i;
                }
            }
        } else if (r == 5) {
            for (int k = 0; k < q; ++k) {
                const double *a0r = ar + k * m,         *a0i = ai + k * m;
                const double *a1r = ar + (k + q) * m,   *a1i = ai + (k + q) * m;
                const double *a2r = ar + (k + 2*q) * m, *a2i = ai + (k + 2*q) * m;
                const double *a3r = ar + (k + 3*q) * m, *a3i = ai + (k + 3*q) * m;
                const double *a4r = ar + (k + 4*q) * m, *a4i = ai + (k + 4*q) * m;
                double *b0r = br + (5 * k) * m, *b0i = bi + (5 * k) * m;
                double *b1r = b0r + m,          *b1i = b0i + m;
                double *b2r = b0r + 2 * m,      *b2i = b0i + 2 * m;
                double *b3r = b0r + 3 * m,      *b3i = b0i + 3 * m;
                double *b4r = b0r + 4 * m,      *b4i = b0i + 4 * m;
                for (int j = 0; j < m; ++j) {
                    double w1r = twr[j], w1i = s_sgn * twi[j];
                    double w2r = w1r * w1r - w1i * w1i;
                    double w2i = 2.0 * w1r * w1i;
                    double w3r = w2r * w1r - w2i * w1i;
                    double w3i = w2r * w1i + w2i * w1r;
                    double w4r = w2r * w2r - w2i * w2i;
                    double w4i = 2.0 * w2r * w2i;

                    double x0r = a0r[j], x0i = a0i[j];
                    double x1r = w1r * a1r[j] - w1i * a1i[j];
                    double x1i = w1r * a1i[j] + w1i * a1r[j];
                    double x2r = w2r * a2r[j] - w2i * a2i[j];
                    double x2i = w2r * a2i[j] + w2i * a2r[j];
                    double x3r = w3r * a3r[j] - w3i * a3i[j];
                    double x3i = w3r * a3i[j] + w3i * a3r[j];
                    double x4r = w4r * a4r[j] - w4i * a4i[j];
                    double x4i = w4r * a4i[j] + w4i * a4r[j];

                    double s1r = x1r + x4r, s1i = x1i + x4i;
                    double d1r = x1r - x4r, d1i = x1i - x4i;
                    double s2r = x2r + x3r, s2i = x2i + x3i;
                    double d2r = x2r - x3r, d2i = x2i - x3i;

                    double m1r = x0r + c5_1 * s1r + c5_2 * s2r;
                    double m1i = x0i + c5_1 * s1i + c5_2 * s2i;
                    double m2r = x0r + c5_2 * s1r + c5_1 * s2r;
                    double m2i = x0i + c5_2 * s1i + c5_1 * s2i;

                    double n1r = -(s5_1 * d1i + s5_2 * d2i);
                    double n1i =  (s5_1 * d1r + s5_2 * d2r);
                    double n2r = -(s5_2 * d1i - s5_1 * d2i);
                    double n2i =  (s5_2 * d1r - s5_1 * d2r);

                    b0r[j] = x0r + s1r + s2r; b0i[j] = x0i + s1i + s2i;
                    b1r[j] = m1r + n1r;       b1i[j] = m1i + n1i;
                    b2r[j] = m2r + n2r;       b2i[j] = m2i + n2i;
                    b3r[j] = m2r - n2r;       b3i[j] = m2i - n2i;
                    b4r[j] = m1r - n1r;       b4i[j] = m1i - n1i;
                }
            }
        } else {
            double ang_base = (s_sgn * 2.0 * M_PI) / (double)(r * m);
            for (int k = 0; k < q; ++k) {
                for (int p = 0; p < r; ++p) {
                    for (int j = 0; j < m; ++j) {
                        double sr = 0.0, si = 0.0;
                        for (int t = 0; t < r; ++t) {
                            int idx = (k + t * q) * m + j;
                            double ang = ang_base * (double)(t * (p * m + j));
                            double wr = cos(ang), wi = sin(ang);
                            sr += wr * ar[idx] - wi * ai[idx];
                            si += wr * ai[idx] + wi * ar[idx];
                        }
                        int o = (r * k + p) * m + j;
                        br[o] = sr; bi[o] = si;
                    }
                }
            }
        }
        double *tr = ar; ar = br; br = tr;
        double *ti = ai; ai = bi; bi = ti;
    }
    if (ar != out_r) {
        memcpy(out_r, ar, (size_t)n * sizeof(double));
        memcpy(out_i, ai, (size_t)n * sizeof(double));
    }
}

static int fft_stockham_235(
    int n,
    const double *restrict in_r, const double *restrict in_i,
    double *restrict out_r, double *restrict out_i,
    int sign,
    double *restrict buf_r, double *restrict buf_i
) {
    FFTPlan235 plan;
    if (fft_plan_init(&plan, n, 1) != 0) return -1;
    fft_stockham_exec(&plan, in_r, in_i, out_r, out_i, sign, buf_r, buf_i);
    fft_plan_free(&plan);
    return 0;
}

/* -------------------------------------------------------------------------
 * D. Compiled C99 Adaptive 2D Quadtree & Exact Four-List Construction
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t level;
    int32_t ix;
    int32_t iy;
    int32_t parent;
    int32_t child[4];
    int32_t src_start;
    int32_t src_end;
    int32_t tgt_start;
    int32_t tgt_end;
    int32_t is_leaf;
    int32_t n_colleagues;
    int32_t colleagues[9];
    double cx;
    double cy;
    double side;
} Box2D;

static int ensure_box_cap(Box2D **boxes, int32_t *cap, int32_t needed) {
    if (needed <= *cap) return 0;
    int32_t ncap = (*cap == 0) ? 256 : (*cap * 2);
    while (ncap < needed) ncap *= 2;
    Box2D *nb = (Box2D *)realloc(*boxes, (size_t)ncap * sizeof(Box2D));
    if (!nb) return -1;
    *boxes = nb;
    *cap = ncap;
    return 0;
}

/* Partition indices[start..end) into 4 quadrants around (cx, cy).
 * Quadrant bit 0: x >= cx, bit 1: y >= cy. */
static void partition_quad(
    const double *px, const double *py,
    int32_t *perm, int32_t *tmp_perm,
    int32_t start, int32_t end,
    double cx, double cy,
    int32_t q_start[4], int32_t q_end[4]
) {
    int32_t cnt[4] = {0, 0, 0, 0};
    for (int32_t i = start; i < end; ++i) {
        int32_t id = perm[i];
        int q = (px[id] >= cx ? 1 : 0) | (py[id] >= cy ? 2 : 0);
        cnt[q] += 1;
    }
    int32_t off[4];
    off[0] = start;
    off[1] = off[0] + cnt[0];
    off[2] = off[1] + cnt[1];
    off[3] = off[2] + cnt[2];
    for (int q = 0; q < 4; ++q) {
        q_start[q] = off[q];
        q_end[q] = off[q] + cnt[q];
    }
    int32_t cur[4] = {off[0], off[1], off[2], off[3]};
    for (int32_t i = start; i < end; ++i) {
        int32_t id = perm[i];
        int q = (px[id] >= cx ? 1 : 0) | (py[id] >= cy ? 2 : 0);
        tmp_perm[cur[q]++] = id;
    }
    memcpy(perm + start, tmp_perm + start, (size_t)(end - start) * sizeof(int32_t));
}

/* Build adaptive quadtree in level-order (BFS) for contiguous levels.
 * Returns 0 on success, -1 on OOM. */
int32_t build_quadtree_2d_c(
    int32_t n_src, const double *sx, const double *sy,
    int32_t n_tgt, const double *tx, const double *ty,
    int32_t same_src_tgt,
    double root_cx, double root_cy, double root_side,
    int32_t ncrit, int32_t max_level,
    int32_t *src_perm, int32_t *tgt_perm,
    int32_t *out_n_boxes, int32_t *out_max_level,
    int32_t *out_lvl_start, int32_t *out_lvl_end,
    int64_t *out_boxes_handle
) {
    for (int32_t i = 0; i < n_src; ++i) src_perm[i] = i;
    if (!same_src_tgt) {
        for (int32_t i = 0; i < n_tgt; ++i) tgt_perm[i] = i;
    }
    size_t n_src_alloc = (size_t)(n_src > 0 ? n_src : 1);
    int32_t *tmp_src = (int32_t *)malloc(n_src_alloc * sizeof(int32_t));
    int32_t *tmp_tgt = same_src_tgt ? NULL :
        (int32_t *)malloc((size_t)(n_tgt > 0 ? n_tgt : 1) * sizeof(int32_t));
    if (!tmp_src || (!same_src_tgt && !tmp_tgt)) {
        free(tmp_src); free(tmp_tgt);
        return -1;
    }

    Box2D *boxes = NULL;
    int32_t cap = 0;
    if (ensure_box_cap(&boxes, &cap, 64) != 0) {
        free(tmp_src); free(tmp_tgt);
        return -1;
    }

    Box2D *root = &boxes[0];
    memset(root, 0, sizeof(Box2D));
    root->level = 0;
    root->ix = 0; root->iy = 0;
    root->parent = -1;
    for (int q = 0; q < 4; ++q) root->child[q] = -1;
    root->src_start = 0; root->src_end = n_src;
    root->tgt_start = 0; root->tgt_end = n_tgt;
    root->is_leaf = 1;
    root->cx = root_cx; root->cy = root_cy; root->side = root_side;

    int32_t n_boxes = 1;
    out_lvl_start[0] = 0;
    out_lvl_end[0] = 1;
    int32_t actual_max_level = 0;

    for (int32_t lvl = 0; lvl < max_level; ++lvl) {
        int32_t b_start = out_lvl_start[lvl];
        int32_t b_end = out_lvl_end[lvl];
        int32_t next_start = n_boxes;
        for (int32_t b = b_start; b < b_end; ++b) {
            int32_t ns = boxes[b].src_end - boxes[b].src_start;
            int32_t nt = boxes[b].tgt_end - boxes[b].tgt_start;
            if (ns <= ncrit && nt <= ncrit) {
                boxes[b].is_leaf = 1;
                continue;
            }
            boxes[b].is_leaf = 0;
            double cx = boxes[b].cx;
            double cy = boxes[b].cy;
            double h_child = 0.5 * boxes[b].side;
            int32_t b_ix = boxes[b].ix;
            int32_t b_iy = boxes[b].iy;
            int32_t s_start = boxes[b].src_start, s_end = boxes[b].src_end;
            int32_t t_start = boxes[b].tgt_start, t_end = boxes[b].tgt_end;

            int32_t sq_s[4], sq_e[4], tq_s[4], tq_e[4];
            partition_quad(
                sx, sy, src_perm, tmp_src, s_start, s_end, cx, cy, sq_s, sq_e
            );
            if (same_src_tgt) {
                for (int q = 0; q < 4; ++q) { tq_s[q] = sq_s[q]; tq_e[q] = sq_e[q]; }
            } else {
                partition_quad(
                    tx, ty, tgt_perm, tmp_tgt, t_start, t_end, cx, cy, tq_s, tq_e
                );
            }

            if (ensure_box_cap(&boxes, &cap, n_boxes + 4) != 0) {
                free(tmp_src); free(tmp_tgt); free(boxes);
                return -1;
            }
            for (int q = 0; q < 4; ++q) {
                if (sq_e[q] == sq_s[q] && tq_e[q] == tq_s[q]) continue;
                int32_t cid = n_boxes++;
                boxes[b].child[q] = cid;
                Box2D *cb = &boxes[cid];
                memset(cb, 0, sizeof(Box2D));
                cb->level = lvl + 1;
                cb->ix = 2 * b_ix + (q & 1);
                cb->iy = 2 * b_iy + ((q >> 1) & 1);
                cb->parent = b;
                for (int c = 0; c < 4; ++c) cb->child[c] = -1;
                cb->src_start = sq_s[q]; cb->src_end = sq_e[q];
                cb->tgt_start = tq_s[q]; cb->tgt_end = tq_e[q];
                cb->is_leaf = 1;
                cb->cx = cx + ((q & 1) ? 0.5 : -0.5) * h_child;
                cb->cy = cy + (((q >> 1) & 1) ? 0.5 : -0.5) * h_child;
                cb->side = h_child;
            }
        }
        if (n_boxes == next_start) {
            break;
        }
        actual_max_level = lvl + 1;
        out_lvl_start[lvl + 1] = next_start;
        out_lvl_end[lvl + 1] = n_boxes;
    }

    if (same_src_tgt) {
        memcpy(tgt_perm, src_perm, (size_t)n_src * sizeof(int32_t));
    }
    free(tmp_src);
    free(tmp_tgt);

    /* Build exact same-level colleagues in O(N_boxes) top-down */
    boxes[0].n_colleagues = 1;
    boxes[0].colleagues[0] = 0;
    for (int32_t lvl = 1; lvl <= actual_max_level; ++lvl) {
        for (int32_t b = out_lvl_start[lvl]; b < out_lvl_end[lvl]; ++b) {
            int32_t p = boxes[b].parent;
            int32_t b_ix = boxes[b].ix;
            int32_t b_iy = boxes[b].iy;
            int32_t nc = 0;
            int32_t p_nc = boxes[p].n_colleagues;
            for (int32_t ci = 0; ci < p_nc; ++ci) {
                int32_t pc = boxes[p].colleagues[ci];
                for (int q = 0; q < 4; ++q) {
                    int32_t cand = boxes[pc].child[q];
                    if (cand < 0) continue;
                    int32_t dx = boxes[cand].ix - b_ix;
                    int32_t dy = boxes[cand].iy - b_iy;
                    if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1) {
                        boxes[b].colleagues[nc++] = cand;
                    }
                }
            }
            boxes[b].n_colleagues = nc;
        }
    }

    *out_n_boxes = n_boxes;
    *out_max_level = actual_max_level;
    *out_boxes_handle = (int64_t)(uintptr_t)boxes;
    return 0;
}

void free_boxes_2d_c(int64_t boxes_handle) {
    free((void *)(uintptr_t)boxes_handle);
}

/* Export basic box metadata arrays to NumPy buffers */
void export_boxes_2d_c(
    int64_t boxes_handle, int32_t n_boxes,
    int32_t *level, int32_t *ix, int32_t *iy, int32_t *parent,
    int32_t *children, int32_t *src_start, int32_t *src_end,
    int32_t *tgt_start, int32_t *tgt_end, int32_t *is_leaf,
    double *cx, double *cy, double *side
) {
    const Box2D *boxes = (const Box2D *)(uintptr_t)boxes_handle;
    for (int32_t b = 0; b < n_boxes; ++b) {
        level[b] = boxes[b].level;
        ix[b] = boxes[b].ix;
        iy[b] = boxes[b].iy;
        parent[b] = boxes[b].parent;
        for (int q = 0; q < 4; ++q) children[4 * b + q] = boxes[b].child[q];
        src_start[b] = boxes[b].src_start;
        src_end[b] = boxes[b].src_end;
        tgt_start[b] = boxes[b].tgt_start;
        tgt_end[b] = boxes[b].tgt_end;
        is_leaf[b] = boxes[b].is_leaf;
        cx[b] = boxes[b].cx;
        cy[b] = boxes[b].cy;
        side[b] = boxes[b].side;
    }
}

/* Exact integer-coordinate adjacency test between boxes a and b (any levels):
 * Box at (lvl, ix, iy) spans [ix*2^(L-lvl), (ix+1)*2^(L-lvl)] in level-L units.
 * Two boxes touch/overlap iff their closed intervals intersect in both x and y.
 * Using 64-bit integer arithmetic at common finer level max(la, lb) gives zero
 * floating-point ambiguity. */
static inline int boxes_adjacent(const Box2D *a, const Box2D *b) {
    int32_t la = a->level, lb = b->level;
    int64_t ax0, ax1, ay0, ay1, bx0, bx1, by0, by1;
    if (la <= lb) {
        int32_t sh = lb - la;
        ax0 = ((int64_t)a->ix) << sh;
        ax1 = ((int64_t)(a->ix + 1)) << sh;
        ay0 = ((int64_t)a->iy) << sh;
        ay1 = ((int64_t)(a->iy + 1)) << sh;
        bx0 = (int64_t)b->ix;
        bx1 = (int64_t)(b->ix + 1);
        by0 = (int64_t)b->iy;
        by1 = (int64_t)(b->iy + 1);
    } else {
        int32_t sh = la - lb;
        ax0 = (int64_t)a->ix;
        ax1 = (int64_t)(a->ix + 1);
        ay0 = (int64_t)a->iy;
        ay1 = (int64_t)(a->iy + 1);
        bx0 = ((int64_t)b->ix) << sh;
        bx1 = ((int64_t)(b->ix + 1)) << sh;
        by0 = ((int64_t)b->iy) << sh;
        by1 = ((int64_t)(b->iy + 1)) << sh;
    }
    return (ax0 <= bx1 && bx0 <= ax1 && ay0 <= by1 && by0 <= ay1);
}

/* Map relative List-2 offset (dx, dy) in [-3..3]^2 \ [-1..1]^2 to 0..39. */
static inline int list2_offset_id(int32_t dx, int32_t dy) {
    int32_t raw = (dy + 3) * 7 + (dx + 3); /* 0..48 */
    /* Skip the 9 inner entries where dx in {-1,0,1} and dy in {-1,0,1}:
     * dy=-1: 16..18; dy=0: 23..25; dy=1: 30..32 */
    int skip = 0;
    if (raw > 18) skip += 3;
    else if (raw >= 16) return -1;
    if (raw > 25) skip += 3;
    else if (raw >= 23) return -1;
    if (raw > 32) skip += 3;
    else if (raw >= 30) return -1;
    return raw - skip;
}

typedef struct {
    int32_t *a;
    int32_t *b;
    int32_t len;
    int32_t cap;
} PairVec;

static int pv_push(PairVec *v, int32_t a, int32_t b) {
    if (v->len >= v->cap) {
        int32_t ncap = (v->cap == 0) ? 256 : (v->cap * 2);
        int32_t *na = (int32_t *)realloc(v->a, (size_t)ncap * sizeof(int32_t));
        if (!na) return -1;
        v->a = na;
        int32_t *nb = (int32_t *)realloc(v->b, (size_t)ncap * sizeof(int32_t));
        if (!nb) return -1;
        v->b = nb;
        v->cap = ncap;
    }
    v->a[v->len] = a;
    v->b[v->len] = b;
    v->len += 1;
    return 0;
}

static void pv_free(PairVec *v) {
    free(v->a); free(v->b);
    v->a = NULL; v->b = NULL; v->len = 0; v->cap = 0;
}

/* Build all 4 exact interaction lists (List 1, List 2, List 3, List 4) in C99.
 * Returns pointer to opaque handle containing flat pair arrays, or NULL on OOM. */
typedef struct {
    PairVec list1; /* (tgt_leaf, src_leaf) */
    PairVec list2; /* (tgt_box, src_box) at same level */
    PairVec list3; /* (tgt_leaf, src_finer_box) */
    PairVec list4; /* (tgt_finer_box, src_leaf) */
} Lists2D;

int32_t build_lists_2d_c(
    int64_t boxes_handle, int32_t n_boxes, int64_t *out_lists_handle
) {
    const Box2D *boxes = (const Box2D *)(uintptr_t)boxes_handle;
    *out_lists_handle = 0;
    Lists2D *L = (Lists2D *)calloc(1, sizeof(Lists2D));
    if (!L) return -1;

    int32_t stack_cap = 256;
    int32_t *stack = (int32_t *)malloc((size_t)stack_cap * sizeof(int32_t));
    if (!stack) { free(L); return -1; }

    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t b_has_tgt = (boxes[b].tgt_end > boxes[b].tgt_start);
        int32_t b_has_src = (boxes[b].src_end > boxes[b].src_start);

        /* 1. List 2 (same-level well-separated children of parent's colleagues) */
        if (b_has_tgt && boxes[b].level >= 2) {
            int32_t p = boxes[b].parent;
            int32_t p_nc = boxes[p].n_colleagues;
            int32_t b_ix = boxes[b].ix, b_iy = boxes[b].iy;
            for (int32_t ci = 0; ci < p_nc; ++ci) {
                int32_t pc = boxes[p].colleagues[ci];
                for (int q = 0; q < 4; ++q) {
                    int32_t cand = boxes[pc].child[q];
                    if (cand < 0) continue;
                    if (boxes[cand].src_end <= boxes[cand].src_start) continue;
                    int32_t dx = b_ix - boxes[cand].ix;
                    int32_t dy = b_iy - boxes[cand].iy;
                    if (abs(dx) > 1 || abs(dy) > 1) {
                        if (pv_push(&L->list2, b, cand) != 0) goto oom;
                    }
                }
            }
        }

        /* 2. For leaf box b: find same-or-finer List 1, List 3, and dual List 4.
         *    Notice: for every leaf b, we traverse b's colleagues c:
         *      - If c == b: add (b, b) to List 1 if b has both src and tgt.
         *      - If c != b is a leaf: add (b, c) to List 1 if active.
         *      - If c is non-leaf: descend into c's descendants d:
         *          * If d is NOT adjacent to b:
         *              - If b has tgt & d has src: (b, d) -> List 3 (M2P: d -> b)
         *              - If b has src & d has tgt: (d, b) -> List 4 (P2L: b -> d)
         *          * If d IS adjacent to b:
         *              - If d is a leaf:
         *                  * If b has tgt & d has src: (b, d) -> List 1
         *                  * If b has src & d has tgt: (d, b) -> List 1 (symmetric!)
         *              - Else: push d's children to stack!
         *    Every unequal-level adjacent leaf pair (coarse leaf b, fine leaf d)
         *    is discovered from the coarse leaf b and BOTH directions (b, d) and
         *    (d, b) are emitted cleanly with zero duplication! */
        if (!boxes[b].is_leaf) continue;

        if (b_has_tgt && b_has_src) {
            if (pv_push(&L->list1, b, b) != 0) goto oom;
        }
        int32_t nc = boxes[b].n_colleagues;
        for (int32_t ci = 0; ci < nc; ++ci) {
            int32_t c = boxes[b].colleagues[ci];
            if (c == b) continue;
            if (boxes[c].is_leaf) {
                if (b_has_tgt && boxes[c].src_end > boxes[c].src_start) {
                    if (pv_push(&L->list1, b, c) != 0) goto oom;
                }
            } else {
                int32_t sp = 0;
                for (int q = 0; q < 4; ++q) {
                    int32_t ch = boxes[c].child[q];
                    if (ch >= 0) stack[sp++] = ch;
                }
                while (sp > 0) {
                    int32_t d = stack[--sp];
                    if (!boxes_adjacent(&boxes[b], &boxes[d])) {
                        if (b_has_tgt && boxes[d].src_end > boxes[d].src_start) {
                            if (pv_push(&L->list3, b, d) != 0) goto oom;
                        }
                        if (b_has_src && boxes[d].tgt_end > boxes[d].tgt_start) {
                            if (pv_push(&L->list4, d, b) != 0) goto oom;
                        }
                    } else if (boxes[d].is_leaf) {
                        if (b_has_tgt && boxes[d].src_end > boxes[d].src_start) {
                            if (pv_push(&L->list1, b, d) != 0) goto oom;
                        }
                        if (b_has_src && boxes[d].tgt_end > boxes[d].tgt_start) {
                            if (pv_push(&L->list1, d, b) != 0) goto oom;
                        }
                    } else {
                        if (sp + 4 > stack_cap) {
                            int32_t ncap = stack_cap * 2;
                            int32_t *ns = (int32_t *)realloc(
                                stack, (size_t)ncap * sizeof(int32_t)
                            );
                            if (!ns) goto oom;
                            stack = ns; stack_cap = ncap;
                        }
                        for (int q = 0; q < 4; ++q) {
                            int32_t ch = boxes[d].child[q];
                            if (ch >= 0) stack[sp++] = ch;
                        }
                    }
                }
            }
        }
    }
    free(stack);
    *out_lists_handle = (int64_t)(uintptr_t)L;
    return 0;

oom:
    free(stack);
    pv_free(&L->list1); pv_free(&L->list2);
    pv_free(&L->list3); pv_free(&L->list4);
    free(L);
    return -1;
}

void get_list_counts_2d_c(
    int64_t lists_handle,
    int32_t *n1, int32_t *n2, int32_t *n3, int32_t *n4
) {
    const Lists2D *L = (const Lists2D *)(uintptr_t)lists_handle;
    *n1 = L->list1.len;
    *n2 = L->list2.len;
    *n3 = L->list3.len;
    *n4 = L->list4.len;
}

void export_lists_2d_c(
    int64_t lists_handle,
    int32_t *l1_t, int32_t *l1_s,
    int32_t *l2_t, int32_t *l2_s,
    int32_t *l3_t, int32_t *l3_s,
    int32_t *l4_t, int32_t *l4_s
) {
    const Lists2D *L = (const Lists2D *)(uintptr_t)lists_handle;
    if (L->list1.len > 0) {
        memcpy(l1_t, L->list1.a, (size_t)L->list1.len * sizeof(int32_t));
        memcpy(l1_s, L->list1.b, (size_t)L->list1.len * sizeof(int32_t));
    }
    if (L->list2.len > 0) {
        memcpy(l2_t, L->list2.a, (size_t)L->list2.len * sizeof(int32_t));
        memcpy(l2_s, L->list2.b, (size_t)L->list2.len * sizeof(int32_t));
    }
    if (L->list3.len > 0) {
        memcpy(l3_t, L->list3.a, (size_t)L->list3.len * sizeof(int32_t));
        memcpy(l3_s, L->list3.b, (size_t)L->list3.len * sizeof(int32_t));
    }
    if (L->list4.len > 0) {
        memcpy(l4_t, L->list4.a, (size_t)L->list4.len * sizeof(int32_t));
        memcpy(l4_s, L->list4.b, (size_t)L->list4.len * sizeof(int32_t));
    }
}

void free_lists_2d_c(int64_t lists_handle) {
    if (!lists_handle) return;
    Lists2D *L = (Lists2D *)(uintptr_t)lists_handle;
    pv_free(&L->list1); pv_free(&L->list2);
    pv_free(&L->list3); pv_free(&L->list4);
    free(L);
}

/* -------------------------------------------------------------------------
 * E. Compiled C99 + OpenMP Near-Field P2P & Direct Summation
 * ------------------------------------------------------------------------- */

/* Pair interaction helper (unscaled H_0^(1) kernel; caller applies alpha). */
static inline void p2p_kernel_add(
    double dx, double dy, double r,
    double kr, double ki, int is_real_k,
    int has_chg, double cr, double ci,
    int has_dip, double pxr, double pxi, double pyr, double pyi,
    int pg,
    double *ur, double *ui,
    double *gxr, double *gxi, double *gyr, double *gyi
) {
    double h0r, h0i, h1r, h1i;
    if (is_real_k) {
        hankel01_real(kr * r, &h0r, &h0i, &h1r, &h1i);
    } else {
        hankel01_complex(kr * r, ki * r, &h0r, &h0i, &h1r, &h1i);
    }
    double inv_r = 1.0 / r;
    double rx = dx * inv_r;
    double ry = dy * inv_r;

    if (has_chg) {
        *ur += cr * h0r - ci * h0i;
        *ui += cr * h0i + ci * h0r;
        if (pg == 2) {
            /* -k * H_1(kr) * c * (dx/r, dy/r) */
            double kh1r = kr * h1r - ki * h1i;
            double kh1i = kr * h1i + ki * h1r;
            double f_r = -(cr * kh1r - ci * kh1i);
            double f_i = -(cr * kh1i + ci * kh1r);
            *gxr += f_r * rx; *gxi += f_i * rx;
            *gyr += f_r * ry; *gyi += f_i * ry;
        }
    }
    if (has_dip) {
        /* u += k * H_1(kr) * (r_hat . p) */
        double kh1r = kr * h1r - ki * h1i;
        double kh1i = kr * h1i + ki * h1r;
        double rdpr = rx * pxr + ry * pyr;
        double rdpi = rx * pxi + ry * pyi;
        *ur += kh1r * rdpr - kh1i * rdpi;
        *ui += kh1r * rdpi + kh1i * rdpr;
        if (pg == 2) {
            /* grad u = (k*H_1/r)*p + (k^2*H_0 - 2*k*H_1/r)*(r_hat . p)*r_hat */
            double a_r = kh1r * inv_r;
            double a_i = kh1i * inv_r;
            double k2r = kr * kr - ki * ki;
            double k2i = 2.0 * kr * ki;
            double b_r = (k2r * h0r - k2i * h0i) - 2.0 * a_r;
            double b_i = (k2r * h0i + k2i * h0r) - 2.0 * a_i;
            double brdp_r = b_r * rdpr - b_i * rdpi;
            double brdp_i = b_r * rdpi + b_i * rdpr;
            *gxr += (a_r * pxr - a_i * pxi) + brdp_r * rx;
            *gxi += (a_r * pxi + a_i * pxr) + brdp_i * rx;
            *gyr += (a_r * pyr - a_i * pyi) + brdp_r * ry;
            *gyi += (a_r * pyi + a_i * pyr) + brdp_i * ry;
        }
    }
}

void eval_p2p_list1_2d_c(
    int32_t n_tgt_leaves,
    const int32_t *tgt_leaf_ids,
    const int32_t *l1_ptr, const int32_t *l1_src_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *sx, const double *sy,
    const double *tx, const double *ty,
    int32_t has_chg, const double *cr, const double *ci,
    int32_t has_dip,
    const double *pxr, const double *pxi,
    const double *pyr, const double *pyi,
    double kr, double ki,
    int32_t same_src_tgt, int32_t pg, int32_t num_threads,
    double *pot_r, double *pot_i,
    double *gx_r, double *gx_i,
    double *gy_r, double *gy_i
) {
    int is_real_k = (ki == 0.0 && kr > 0.0);
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_tgt_leaves; ++li) {
        int32_t tb = tgt_leaf_ids[li];
        int32_t ts = tgt_start[tb], te = tgt_end[tb];
        int32_t p0 = l1_ptr[li], p1 = l1_ptr[li + 1];
        if (ts >= te || p0 >= p1) continue;

        /* Fast path: real k, charges only, pg == 1 */
        if (is_real_k && has_chg && !has_dip && pg == 1) {
            for (int32_t i = ts; i < te; ++i) {
                double xi = tx[i], yi = ty[i];
                double ur = 0.0, ui = 0.0;
                for (int32_t e = p0; e < p1; ++e) {
                    int32_t sb = l1_src_boxes[e];
                    int32_t ss = src_start[sb], se = src_end[sb];
                    int check_self = (same_src_tgt && sb == tb);
                    for (int32_t j = ss; j < se; ++j) {
                        if (check_self && j == i) continue;
                        double dx = xi - sx[j];
                        double dy = yi - sy[j];
                        double r2 = dx * dx + dy * dy;
                        if (r2 == 0.0) continue;
                        double r = sqrt(r2);
                        double h0r, h0i;
                        hankel0_real(kr * r, &h0r, &h0i);
                        double cjr = cr[j], cji = ci[j];
                        ur += cjr * h0r - cji * h0i;
                        ui += cjr * h0i + cji * h0r;
                    }
                }
                pot_r[i] += ur;
                pot_i[i] += ui;
            }
        } else {
            for (int32_t i = ts; i < te; ++i) {
                double xi = tx[i], yi = ty[i];
                double ur = 0.0, ui = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                for (int32_t e = p0; e < p1; ++e) {
                    int32_t sb = l1_src_boxes[e];
                    int32_t ss = src_start[sb], se = src_end[sb];
                    int check_self = (same_src_tgt && sb == tb);
                    for (int32_t j = ss; j < se; ++j) {
                        if (check_self && j == i) continue;
                        double dx = xi - sx[j];
                        double dy = yi - sy[j];
                        double r2 = dx * dx + dy * dy;
                        if (r2 == 0.0) continue;
                        double r = sqrt(r2);
                        p2p_kernel_add(
                            dx, dy, r, kr, ki, is_real_k,
                            has_chg, has_chg ? cr[j] : 0.0, has_chg ? ci[j] : 0.0,
                            has_dip,
                            has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                            has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                            pg, &ur, &ui, &gxr, &gxi, &gyr, &gyi
                        );
                    }
                }
                pot_r[i] += ur;
                pot_i[i] += ui;
                if (pg == 2) {
                    gx_r[i] += gxr; gx_i[i] += gxi;
                    gy_r[i] += gyr; gy_i[i] += gyi;
                }
            }
        }
    }
}

void eval_direct_2d_c(
    int32_t n_src, const double *sx, const double *sy,
    int32_t n_eval, const double *tx, const double *ty,
    int32_t has_self_skip, const int32_t *self_skip_idx,
    int32_t has_chg, const double *cr, const double *ci,
    int32_t has_dip,
    const double *pxr, const double *pxi,
    const double *pyr, const double *pyi,
    double kr, double ki,
    int32_t pg, int32_t num_threads,
    double *pot_r, double *pot_i,
    double *gx_r, double *gx_i,
    double *gy_r, double *gy_i
) {
    int is_real_k = (ki == 0.0 && kr > 0.0);
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_eval; ++i) {
        double xi = tx[i], yi = ty[i];
        int32_t skip_j = has_self_skip ? self_skip_idx[i] : -1;
        double ur = 0.0, ui = 0.0;
        double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
        if (is_real_k && has_chg && !has_dip && pg == 1) {
            for (int32_t j = 0; j < n_src; ++j) {
                if (j == skip_j) continue;
                double dx = xi - sx[j];
                double dy = yi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double h0r, h0i;
                hankel0_real(kr * r, &h0r, &h0i);
                double cjr = cr[j], cji = ci[j];
                ur += cjr * h0r - cji * h0i;
                ui += cjr * h0i + cji * h0r;
            }
        } else {
            for (int32_t j = 0; j < n_src; ++j) {
                if (j == skip_j) continue;
                double dx = xi - sx[j];
                double dy = yi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                p2p_kernel_add(
                    dx, dy, r, kr, ki, is_real_k,
                    has_chg, has_chg ? cr[j] : 0.0, has_chg ? ci[j] : 0.0,
                    has_dip,
                    has_dip ? pxr[j] : 0.0, has_dip ? pxi[j] : 0.0,
                    has_dip ? pyr[j] : 0.0, has_dip ? pyi[j] : 0.0,
                    pg, &ur, &ui, &gxr, &gxi, &gyr, &gyi
                );
            }
        }
        pot_r[i] = ur; pot_i[i] = ui;
        if (pg == 2) {
            gx_r[i] = gxr; gx_i[i] = gxi;
            gy_r[i] = gyr; gy_i[i] = gyi;
        }
    }
}

/* -------------------------------------------------------------------------
 * F. Compiled C99 + OpenMP P2M, L2P, List-3 M2P, List-4 P2L
 * ------------------------------------------------------------------------- */

/* P2M for all leaf boxes at one level into compact scaled multipoles M_tilde:
 * Layout: M_r, M_i of shape (n_lvl_boxes, 2*p + 1), mode n in [-p..p] at idx n+p.
 * Formula:
 *   M_tilde[n] = rscale^{-|n|} * (c * psi_n
 *     + (k/2)*((px-i*py)*psi_{n-1} - (px+i*py)*psi_{n+1}))
 * where psi_n(y) = J_n(k*r) * exp(-i*n*theta), J_{-n} = (-1)^n J_n. */
int32_t eval_p2m_level_2d_c(
    int32_t n_leaves, const int32_t *leaf_local_idx,
    const int32_t *src_start, const int32_t *src_end,
    const double *box_cx, const double *box_cy,
    const double *sx, const double *sy,
    int32_t has_chg, const double *cr, const double *ci,
    int32_t has_dip,
    const double *pxr, const double *pxi,
    const double *pyr, const double *pyi,
    double kr, double ki, double rscale, int32_t p, int32_t num_threads,
    double *M_r, double *M_i
) {
    int nterms = 2 * p + 1;
    int p1 = p + 1;
    double kabs = hypot(kr, ki);
    int work_len = p1 + (int)ceil(1.6 * sqrt((double)p1 + kabs * 2.0) + 40.0) + 64;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        /* Per-thread scratch for J_n(kr) and exp(-i*n*theta) */
        int cur_wlen = work_len;
        double *jr = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *ji = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *wr = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *wi = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *psi_r = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *psi_i = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *inv_rs = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        if (!jr || !ji || !wr || !wi || !psi_r || !psi_i || !inv_rs) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            double rs_inv = 1.0 / rscale;
            inv_rs[0] = 1.0;
            for (int n = 1; n <= p1; ++n) inv_rs[n] = inv_rs[n - 1] * rs_inv;

            #pragma omp for schedule(dynamic, 4)
            for (int32_t li = 0; li < n_leaves; ++li) {
                int32_t b_loc = leaf_local_idx[li];
                int32_t ss = src_start[li], se = src_end[li];
                if (ss >= se) continue;
                double cx = box_cx[li], cy = box_cy[li];
                double *mr = M_r + (size_t)b_loc * (size_t)nterms;
                double *mi = M_i + (size_t)b_loc * (size_t)nterms;

                for (int32_t j = ss; j < se; ++j) {
                    double dx = sx[j] - cx;
                    double dy = sy[j] - cy;
                    double r = hypot(dx, dy);
                    double zabs = kabs * r;
                    int need_w = miller_start_order(p1, zabs) + 4;
                    if (need_w > cur_wlen) {
                        size_t nw_bytes = (size_t)(need_w + 16) * sizeof(double);
                        double *nwr = (double *)realloc(wr, nw_bytes);
                        double *nwi = (double *)realloc(wi, nw_bytes);
                        if (!nwr || !nwi) {
                            if (nwr) wr = nwr;
                            if (nwi) wi = nwi;
                            #pragma omp atomic write
                            err_flag = 1;
                            continue;
                        }
                        wr = nwr; wi = nwi; cur_wlen = need_w + 16;
                    }
                    bessel_jn_scaled_complex(
                        p1, kr * r, ki * r, rscale, jr, ji, wr, wi
                    );
                    double emr = 1.0, emi = 0.0; /* exp(-i*theta) */
                    if (r > 0.0) {
                        double inv_r = 1.0 / r;
                        emr = dx * inv_r;
                        emi = -dy * inv_r;
                    }
                    /* Scaled psi_tilde[n] = rscale^{-|n|} J_n(kr) exp(-in*th)
                     * for n = -p1..p1 at index n + p1. */
                    psi_r[p1] = jr[0];
                    psi_i[p1] = ji[0];
                    double er = 1.0, ei = 0.0;
                    double sgn = -1.0;
                    for (int n = 1; n <= p1; ++n) {
                        double ner = er * emr - ei * emi;
                        double nei = er * emi + ei * emr;
                        er = ner; ei = nei;
                        /* n > 0: J_n/rscale^n * exp(-i*n*theta) */
                        psi_r[p1 + n] = jr[n] * er - ji[n] * ei;
                        psi_i[p1 + n] = jr[n] * ei + ji[n] * er;
                        /* -n: (-1)^n * J_n/rscale^n * exp(+i*n*theta) */
                        psi_r[p1 - n] = sgn * (jr[n] * er + ji[n] * ei);
                        psi_i[p1 - n] = sgn * (ji[n] * er - jr[n] * ei);
                        sgn = -sgn;
                    }
                    if (has_chg) {
                        double cjr = cr[j], cji = ci[j];
                        for (int n = -p; n <= p; ++n) {
                            double pr = psi_r[p1 + n], pi_ = psi_i[p1 + n];
                            mr[p + n] += cjr * pr - cji * pi_;
                            mi[p + n] += cjr * pi_ + cji * pr;
                        }
                    }
                    if (has_dip) {
                        /* (k/2)*(px - i*py) and (k/2)*(px + i*py) */
                        double pm_r = pxr[j] + pyi[j];
                        double pm_i = pxi[j] - pyr[j];
                        double pp_r = pxr[j] - pyi[j];
                        double pp_i = pxi[j] + pyr[j];
                        double dm_r = 0.5 * (kr * pm_r - ki * pm_i);
                        double dm_i = 0.5 * (kr * pm_i + ki * pm_r);
                        double dp_r = 0.5 * (kr * pp_r - ki * pp_i);
                        double dp_i = 0.5 * (kr * pp_i + ki * pp_r);
                        /* Scale psi_tilde[n+/-1] from rscale^{-|n+/-1|}
                         * to rscale^{-|n|}. */
                        for (int n = -p; n <= p; ++n) {
                            double scale_m = (n > 0) ? rs_inv : rscale;
                            double scale_p = (n < 0) ? rs_inv : rscale;
                            double am_r = psi_r[p1 + n - 1] * scale_m;
                            double am_i = psi_i[p1 + n - 1] * scale_m;
                            double ap_r = psi_r[p1 + n + 1] * scale_p;
                            double ap_i = psi_i[p1 + n + 1] * scale_p;
                            mr[p + n] += (dm_r * am_r - dm_i * am_i)
                                - (dp_r * ap_r - dp_i * ap_i);
                            mi[p + n] += (dm_r * am_i + dm_i * am_r)
                                - (dp_r * ap_i + dp_i * ap_r);
                        }
                    }
                }
            }
        }
        free(jr); free(ji); free(wr); free(wi);
        free(psi_r); free(psi_i); free(inv_rs);
    }
    return err_flag ? -1 : 0;
}

/* L2P for all leaf boxes at one level from scaled local expansions L_tilde. */
int32_t eval_l2p_level_2d_c(
    int32_t n_leaves, const int32_t *leaf_local_idx,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *box_cx, const double *box_cy,
    const double *tx, const double *ty,
    double kr, double ki, double rscale, int32_t p, int32_t pg, int32_t num_threads,
    const double *L_r, const double *L_i,
    double *pot_r, double *pot_i,
    double *gx_r, double *gx_i,
    double *gy_r, double *gy_i
) {
    int nterms = 2 * p + 1;
    int p1 = (pg == 2) ? (p + 1) : p;
    double kabs = hypot(kr, ki);
    int work_len = p1 + (int)ceil(1.6 * sqrt((double)p1 + kabs * 2.0) + 40.0) + 64;
    double rs_inv = 1.0 / rscale;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        int cur_wlen = work_len;
        double *jr = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *ji = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *wr = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *wi = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *phi_r = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *phi_i = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        if (!jr || !ji || !wr || !wi || !phi_r || !phi_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 4)
            for (int32_t li = 0; li < n_leaves; ++li) {
                int32_t b_loc = leaf_local_idx[li];
                int32_t ts = tgt_start[li], te = tgt_end[li];
                if (ts >= te) continue;
                double cx = box_cx[li], cy = box_cy[li];
                const double *lr = L_r + (size_t)b_loc * (size_t)nterms;
                const double *li_arr = L_i + (size_t)b_loc * (size_t)nterms;

                for (int32_t i = ts; i < te; ++i) {
                    double dx = tx[i] - cx;
                    double dy = ty[i] - cy;
                    double r = hypot(dx, dy);
                    double zabs = kabs * r;
                    int need_w = miller_start_order(p1, zabs) + 4;
                    if (need_w > cur_wlen) {
                        size_t nw_bytes = (size_t)(need_w + 16) * sizeof(double);
                        double *nwr = (double *)realloc(wr, nw_bytes);
                        double *nwi = (double *)realloc(wi, nw_bytes);
                        if (!nwr || !nwi) {
                            if (nwr) wr = nwr;
                            if (nwi) wi = nwi;
                            #pragma omp atomic write
                            err_flag = 1;
                            continue;
                        }
                        wr = nwr; wi = nwi; cur_wlen = need_w + 16;
                    }
                    bessel_jn_scaled_complex(
                        p1, kr * r, ki * r, rscale, jr, ji, wr, wi
                    );
                    double epr = 1.0, epi = 0.0; /* exp(+i*theta) */
                    if (r > 0.0) {
                        double inv_r = 1.0 / r;
                        epr = dx * inv_r;
                        epi = dy * inv_r;
                    }
                    /* phi_tilde[n] = rscale^{-|n|} * J_n(kr) * exp(+i*n*theta) */
                    phi_r[p1] = jr[0];
                    phi_i[p1] = ji[0];
                    double er = 1.0, ei = 0.0;
                    double sgn = -1.0;
                    for (int n = 1; n <= p1; ++n) {
                        double ner = er * epr - ei * epi;
                        double nei = er * epi + ei * epr;
                        er = ner; ei = nei;
                        phi_r[p1 + n] = jr[n] * er - ji[n] * ei;
                        phi_i[p1 + n] = jr[n] * ei + ji[n] * er;
                        phi_r[p1 - n] = sgn * (jr[n] * er + ji[n] * ei);
                        phi_i[p1 - n] = sgn * (ji[n] * er - jr[n] * ei);
                        sgn = -sgn;
                    }
                    double ur = 0.0, ui = 0.0;
                    for (int n = -p; n <= p; ++n) {
                        double lnr = lr[p + n], lni = li_arr[p + n];
                        double pr = phi_r[p1 + n], pi_ = phi_i[p1 + n];
                        ur += lnr * pr - lni * pi_;
                        ui += lnr * pi_ + lni * pr;
                    }
                    pot_r[i] += ur;
                    pot_i[i] += ui;
                    if (pg == 2) {
                        /* u_x = (k/2) * sum L_n * (phi_{n-1} - phi_{n+1})
                         * u_y = (ik/2) * sum L_n * (phi_{n-1} + phi_{n+1})
                         * Rescale phi_{n+/-1} by rscale^{|n+/-1| - |n|}. */
                        double sxr = 0.0, sxi = 0.0;
                        double syr = 0.0, syi = 0.0;
                        for (int n = -p; n <= p; ++n) {
                            double lnr = lr[p + n], lni = li_arr[p + n];
                            double sm = (n > 0) ? rs_inv : rscale;
                            double sp = (n < 0) ? rs_inv : rscale;
                            double pmr = phi_r[p1 + n - 1] * sm;
                            double pmi = phi_i[p1 + n - 1] * sm;
                            double ppr = phi_r[p1 + n + 1] * sp;
                            double ppi = phi_i[p1 + n + 1] * sp;
                            double dr = pmr - ppr, di = pmi - ppi;
                            double sr_ = pmr + ppr, si_ = pmi + ppi;
                            sxr += lnr * dr - lni * di;
                            sxi += lnr * di + lni * dr;
                            syr += lnr * sr_ - lni * si_;
                            syi += lnr * si_ + lni * sr_;
                        }
                        double hkr = 0.5 * kr, hki = 0.5 * ki;
                        gx_r[i] += hkr * sxr - hki * sxi;
                        gx_i[i] += hkr * sxi + hki * sxr;
                        /* i * (hkr + i*hki) = (-hki + i*hkr) */
                        double ikr = -hki, iki = hkr;
                        gy_r[i] += ikr * syr - iki * syi;
                        gy_i[i] += ikr * syi + iki * syr;
                    }
                }
            }
        }
        free(jr); free(ji); free(wr); free(wi);
        free(phi_r); free(phi_i);
    }
    return err_flag ? -1 : 0;
}

/* List-3 M2P: evaluate source multipoles M_tilde at targets of List-3 leaves. */
int32_t eval_list3_m2p_grouped_2d_c(
    int32_t n_groups, const int32_t *grp_tgt_start, const int32_t *grp_tgt_end,
    const int32_t *grp_ptr, const int32_t *pair_src_loc,
    const double *src_cx, const double *src_cy,
    const double *tx, const double *ty,
    double kr, double ki, double rscale, int32_t p, int32_t pg, int32_t num_threads,
    const double *M_r, const double *M_i,
    double *pot_r, double *pot_i,
    double *gx_r, double *gx_i,
    double *gy_r, double *gy_i
) {
    if (n_groups <= 0) return 0;
    int nterms = 2 * p + 1;
    int p1 = (pg == 2) ? (p + 1) : p;
    double kabs = hypot(kr, ki);
    int work_len = p1 + (int)ceil(1.6 * sqrt((double)p1 + kabs * 4.0) + 40.0) + 64;
    double rs_inv = 1.0 / rscale;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        int cur_wlen = work_len;
        double *hr = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *hi = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *work = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *chi_r = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *chi_i = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        if (!hr || !hi || !work || !chi_r || !chi_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 4)
            for (int32_t gi = 0; gi < n_groups; ++gi) {
                int32_t ts = grp_tgt_start[gi], te = grp_tgt_end[gi];
                int32_t p0 = grp_ptr[gi], p_end = grp_ptr[gi + 1];
                if (ts >= te || p0 >= p_end) continue;
                for (int32_t i = ts; i < te; ++i) {
                    double xi = tx[i], yi = ty[i];
                    double ur = 0.0, ui = 0.0;
                    double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                    for (int32_t e = p0; e < p_end; ++e) {
                        int32_t sl = pair_src_loc[e];
                        double dx = xi - src_cx[sl];
                        double dy = yi - src_cy[sl];
                        double r = hypot(dx, dy);
                        if (r == 0.0) continue;
                        double zabs = kabs * r;
                        int need_w = miller_start_order(p1, zabs) + 4;
                        if (need_w > cur_wlen) {
                            size_t nw_bytes = (size_t)(need_w + 16) * sizeof(double);
                            double *nw = (double *)realloc(work, nw_bytes);
                            if (!nw) {
                                #pragma omp atomic write
                                err_flag = 1;
                                continue;
                            }
                            work = nw; cur_wlen = need_w + 16;
                        }
                        hankel_hn_scaled(p1, kr * r, ki * r, rscale, hr, hi, work);
                        double inv_r = 1.0 / r;
                        double epr = dx * inv_r, epi = dy * inv_r;
                        /* chi_tilde[n] = rscale^{|n|} H_n^(1)(kr) exp(in*th) */
                        chi_r[p1] = hr[0];
                        chi_i[p1] = hi[0];
                        double er = 1.0, ei = 0.0;
                        double sgn = -1.0;
                        for (int n = 1; n <= p1; ++n) {
                            double ner = er * epr - ei * epi;
                            double nei = er * epi + ei * epr;
                            er = ner; ei = nei;
                            chi_r[p1 + n] = hr[n] * er - hi[n] * ei;
                            chi_i[p1 + n] = hr[n] * ei + hi[n] * er;
                            chi_r[p1 - n] = sgn * (hr[n] * er + hi[n] * ei);
                            chi_i[p1 - n] = sgn * (hi[n] * er - hr[n] * ei);
                            sgn = -sgn;
                        }
                        const double *mr = M_r + (size_t)sl * (size_t)nterms;
                        const double *mi = M_i + (size_t)sl * (size_t)nterms;
                        for (int n = -p; n <= p; ++n) {
                            double mnr = mr[p + n], mni = mi[p + n];
                            double cr_ = chi_r[p1 + n], ci_ = chi_i[p1 + n];
                            ur += mnr * cr_ - mni * ci_;
                            ui += mnr * ci_ + mni * cr_;
                        }
                        if (pg == 2) {
                            /* Rescale chi_{n+/-1} by rscale^{|n| - |n+/-1|} */
                            double sxr = 0.0, sxi = 0.0, syr = 0.0, syi = 0.0;
                            for (int n = -p; n <= p; ++n) {
                                double mnr = mr[p + n], mni = mi[p + n];
                                double sm = (n > 0) ? rscale : rs_inv;
                                double sp = (n < 0) ? rscale : rs_inv;
                                double cmr = chi_r[p1 + n - 1] * sm;
                                double cmi = chi_i[p1 + n - 1] * sm;
                                double cpr = chi_r[p1 + n + 1] * sp;
                                double cpi = chi_i[p1 + n + 1] * sp;
                                double dr = cmr - cpr, di = cmi - cpi;
                                double sr_ = cmr + cpr, si_ = cmi + cpi;
                                sxr += mnr * dr - mni * di;
                                sxi += mnr * di + mni * dr;
                                syr += mnr * sr_ - mni * si_;
                                syi += mnr * si_ + mni * sr_;
                            }
                            double hkr = 0.5 * kr, hki = 0.5 * ki;
                            gxr += hkr * sxr - hki * sxi;
                            gxi += hkr * sxi + hki * sxr;
                            gyr += (-hki) * syr - hkr * syi;
                            gyi += (-hki) * syi + hkr * syr;
                        }
                    }
                    pot_r[i] += ur;
                    pot_i[i] += ui;
                    if (pg == 2) {
                        gx_r[i] += gxr; gx_i[i] += gxi;
                        gy_r[i] += gyr; gy_i[i] += gyi;
                    }
                }
            }
        }
        free(hr); free(hi); free(work); free(chi_r); free(chi_i);
    }
    return err_flag ? -1 : 0;
}

/* List-4 P2L: accumulate coarser List-4 leaf sources into target L_tilde. */
int32_t eval_list4_p2l_grouped_2d_c(
    int32_t n_groups, const int32_t *grp_tgt_loc,
    const int32_t *grp_ptr,
    const int32_t *pair_src_start, const int32_t *pair_src_end,
    const double *tgt_cx, const double *tgt_cy,
    const double *sx, const double *sy,
    int32_t has_chg, const double *cr, const double *ci,
    int32_t has_dip,
    const double *pxr, const double *pxi,
    const double *pyr, const double *pyi,
    double kr, double ki, double rscale, int32_t p, int32_t num_threads,
    double *L_r, double *L_i
) {
    if (n_groups <= 0) return 0;
    int nterms = 2 * p + 1;
    int p1 = has_dip ? (p + 1) : p;
    double kabs = hypot(kr, ki);
    int work_len = p1 + (int)ceil(1.6 * sqrt((double)p1 + kabs * 4.0) + 40.0) + 64;
    double rs_inv = 1.0 / rscale;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        int cur_wlen = work_len;
        double *hr = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *hi = (double *)malloc((size_t)(p1 + 2) * sizeof(double));
        double *work = (double *)malloc((size_t)(cur_wlen + 4) * sizeof(double));
        double *chi_r = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        double *chi_i = (double *)malloc((size_t)(2 * p1 + 1) * sizeof(double));
        if (!hr || !hi || !work || !chi_r || !chi_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 4)
            for (int32_t gi = 0; gi < n_groups; ++gi) {
                int32_t tl = grp_tgt_loc[gi];
                int32_t p0 = grp_ptr[gi], p_end = grp_ptr[gi + 1];
                if (p0 >= p_end) continue;
                double cx = tgt_cx[tl], cy = tgt_cy[tl];
                double *lr = L_r + (size_t)tl * (size_t)nterms;
                double *li_arr = L_i + (size_t)tl * (size_t)nterms;

                for (int32_t e = p0; e < p_end; ++e) {
                    int32_t ss = pair_src_start[e], se = pair_src_end[e];
                    for (int32_t j = ss; j < se; ++j) {
                        double dx = cx - sx[j];
                        double dy = cy - sy[j];
                        double d = hypot(dx, dy);
                        if (d == 0.0) continue;
                        double zabs = kabs * d;
                        int need_w = miller_start_order(p1, zabs) + 4;
                        if (need_w > cur_wlen) {
                            size_t nw_bytes = (size_t)(need_w + 16) * sizeof(double);
                            double *nw = (double *)realloc(work, nw_bytes);
                            if (!nw) {
                                #pragma omp atomic write
                                err_flag = 1;
                                continue;
                            }
                            work = nw; cur_wlen = need_w + 16;
                        }
                        hankel_hn_scaled(p1, kr * d, ki * d, rscale, hr, hi, work);
                        double inv_d = 1.0 / d;
                        double epr = dx * inv_d, epi = dy * inv_d;
                        /* chi_tilde[q] = rscale^{|q|} H_q^(1)(kd) exp(iq*phi_d)
                         * Charge: L_tilde[n] += c * chi_tilde[-n]
                         * Dipole: (k/2)*((px-i*py)*chi_{-n+1}
                         *         - (px+i*py)*chi_{-n-1}) * rscale^{|n|} */
                        chi_r[p1] = hr[0];
                        chi_i[p1] = hi[0];
                        double er = 1.0, ei = 0.0;
                        double sgn = -1.0;
                        for (int q = 1; q <= p1; ++q) {
                            double ner = er * epr - ei * epi;
                            double nei = er * epi + ei * epr;
                            er = ner; ei = nei;
                            chi_r[p1 + q] = hr[q] * er - hi[q] * ei;
                            chi_i[p1 + q] = hr[q] * ei + hi[q] * er;
                            chi_r[p1 - q] = sgn * (hr[q] * er + hi[q] * ei);
                            chi_i[p1 - q] = sgn * (hi[q] * er - hr[q] * ei);
                            sgn = -sgn;
                        }
                        if (has_chg) {
                            double cjr = cr[j], cji = ci[j];
                            for (int n = -p; n <= p; ++n) {
                                double ar = chi_r[p1 - n], ai = chi_i[p1 - n];
                                lr[p + n]     += cjr * ar - cji * ai;
                                li_arr[p + n] += cjr * ai + cji * ar;
                            }
                        }
                        if (has_dip) {
                            double pm_r = pxr[j] + pyi[j];
                            double pm_i = pxi[j] - pyr[j];
                            double pp_r = pxr[j] - pyi[j];
                            double pp_i = pxi[j] + pyr[j];
                            double dm_r = 0.5 * (kr * pm_r - ki * pm_i);
                            double dm_i = 0.5 * (kr * pm_i + ki * pm_r);
                            double dp_r = 0.5 * (kr * pp_r - ki * pp_i);
                            double dp_i = 0.5 * (kr * pp_i + ki * pp_r);
                            /* q1 = -n + 1 -> rscale^{|n| - |n-1|}
                             * q2 = -n - 1 -> rscale^{|n| - |n+1|} */
                            for (int n = -p; n <= p; ++n) {
                                double s1 = (n > 0) ? rscale : rs_inv;
                                double s2 = (n < 0) ? rscale : rs_inv;
                                double a1r = chi_r[p1 - n + 1] * s1;
                                double a1i = chi_i[p1 - n + 1] * s1;
                                double a2r = chi_r[p1 - n - 1] * s2;
                                double a2i = chi_i[p1 - n - 1] * s2;
                                lr[p + n] += (dm_r * a1r - dm_i * a1i)
                                    - (dp_r * a2r - dp_i * a2i);
                                li_arr[p + n] += (dm_r * a1i + dm_i * a1r)
                                    - (dp_r * a2i + dp_i * a2r);
                            }
                        }
                    }
                }
            }
        }
        free(hr); free(hi); free(work); free(chi_r); free(chi_i);
    }
    return err_flag ? -1 : 0;
}
/* Build up to 7 canonical D4-orbit Rokhlin tables T7[7, P] in C99+OpenMP. */
int32_t build_rokhlin_tables_7_c(
    int32_t L, int32_t P, double h, double kr, double ki,
    const int32_t *active_orbit, int32_t num_threads,
    double *T7_r, double *T7_i
) {
    static const int BASE_DX[7] = {2, 2, 2, 3, 3, 3, 3};
    static const int BASE_DY[7] = {0, 1, 2, 0, 1, 2, 3};
    FFTPlan235 plan;
    if (fft_plan_init(&plan, P, num_threads) != 0) return -1;

    double kabs = hypot(kr, ki);
    double max_z = kabs * h * sqrt(18.0);
    int max_work = miller_start_order(L, max_z) + 16;
    int err_flag = 0;

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *hr    = (double *)malloc((size_t)(L + 2) * sizeof(double));
        double *hi    = (double *)malloc((size_t)(L + 2) * sizeof(double));
        double *work  = (double *)malloc((size_t)(max_work + 4) * sizeof(double));
        double *that_r = (double *)malloc((size_t)P * sizeof(double));
        double *that_i = (double *)malloc((size_t)P * sizeof(double));
        double *buf_r  = (double *)malloc((size_t)P * sizeof(double));
        double *buf_i  = (double *)malloc((size_t)P * sizeof(double));
        int local_ok = (hr && hi && work && that_r && that_i && buf_r && buf_i);
        if (!local_ok) {
            #pragma omp atomic write
            err_flag = 1;
        }
        #pragma omp for schedule(dynamic, 1)
        for (int o = 0; o < 7; ++o) {
            if (!local_ok || !active_orbit[o]) continue;
            double dx = (double)BASE_DX[o];
            double dy = (double)BASE_DY[o];
            double d_len = h * hypot(dx, dy);
            double phi0 = atan2(dy, dx);
            hankel_hn_scaled(L, kr * d_len, ki * d_len, 1.0, hr, hi, work);

            memset(that_r, 0, (size_t)P * sizeof(double));
            memset(that_i, 0, (size_t)P * sizeof(double));
            that_r[0] = hr[0];
            that_i[0] = hi[0];

            double c1 = cos(phi0), s1 = sin(phi0);
            double cq = 1.0, sq = 0.0;
            for (int q = 1; q <= L; ++q) {
                if ((q & 255) == 0) {
                    double ang = (double)q * phi0;
                    cq = cos(ang);
                    sq = sin(ang);
                } else {
                    double ncq = cq * c1 - sq * s1;
                    double nsq = cq * s1 + sq * c1;
                    cq = ncq;
                    sq = nsq;
                }
                double hqr = hr[q], hqi = hi[q];
                double wr, wi;
                int rot = q & 3;
                if (rot == 0)      { wr =  hqr; wi =  hqi; }
                else if (rot == 1) { wr = -hqi; wi =  hqr; }
                else if (rot == 2) { wr = -hqr; wi = -hqi; }
                else               { wr =  hqi; wi = -hqr; }
                /* +q: w * exp(-i*q*phi0) */
                that_r[q] = wr * cq + wi * sq;
                that_i[q] = wi * cq - wr * sq;
                /* -q: i^(-q)*(-1)^q*H_q = i^q*H_q = w, times exp(+i*q*phi0) */
                that_r[P - q] = wr * cq - wi * sq;
                that_i[P - q] = wi * cq + wr * sq;
            }
            fft_stockham_exec(
                &plan, that_r, that_i,
                T7_r + (size_t)o * (size_t)P,
                T7_i + (size_t)o * (size_t)P,
                +1, buf_r, buf_i
            );
        }
        free(hr); free(hi); free(work);
        free(that_r); free(that_i); free(buf_r); free(buf_i);
    }
    fft_plan_free(&plan);
    return err_flag ? -1 : 0;
}

/* Thread-pool helper, cached Stockham FFT plans, and batched mixed-radix FFT */
void set_omp_threads_2d_c(int32_t num_threads) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#else
    (void)num_threads;
#endif
}

#define WH2D_FFT_CACHE_CAP 32
static FFTPlan235 g_fft_cache_plans[WH2D_FFT_CACHE_CAP];
static int32_t g_fft_cache_ns[WH2D_FFT_CACHE_CAP];
static int32_t g_fft_cache_len = 0;

static const FFTPlan235 *fft_plan_get_cached(int32_t n) {
    const FFTPlan235 *found = NULL;
#ifdef _OPENMP
    #pragma omp critical(wh2d_fft_plan_cache)
#endif
    {
        for (int32_t i = 0; i < g_fft_cache_len; ++i) {
            if (g_fft_cache_ns[i] == n) {
                found = &g_fft_cache_plans[i];
                break;
            }
        }
        if (!found && g_fft_cache_len < WH2D_FFT_CACHE_CAP) {
            FFTPlan235 tmp;
            if (fft_plan_init(&tmp, n, 1) == 0) {
                g_fft_cache_plans[g_fft_cache_len] = tmp;
                g_fft_cache_ns[g_fft_cache_len] = n;
                found = &g_fft_cache_plans[g_fft_cache_len];
                g_fft_cache_len += 1;
            }
        }
    }
    return found;
}

int32_t fft_235_batch_2d_c(
    int32_t n_batch, int32_t n,
    const double *in_r, const double *in_i,
    double *out_r, double *out_i,
    int32_t sign, int32_t num_threads
) {
    if (n_batch <= 0 || n <= 0) return 0;
    const FFTPlan235 *cached = fft_plan_get_cached(n);
    FFTPlan235 local_plan;
    const FFTPlan235 *plan_ptr = cached;
    if (!plan_ptr) {
        if (fft_plan_init(&local_plan, n, num_threads) != 0) return -1;
        plan_ptr = &local_plan;
    }
    int err_flag = 0;
    int use_omp = (
        num_threads != 1 && n_batch >= 4 && (int64_t)n_batch * (int64_t)n >= 16384
    );
    if (!use_omp) {
        double *buf_r = (double *)malloc((size_t)n * sizeof(double));
        double *buf_i = (double *)malloc((size_t)n * sizeof(double));
        if (!buf_r || !buf_i) {
            err_flag = 1;
        } else {
            for (int32_t b = 0; b < n_batch; ++b) {
                size_t off = (size_t)b * (size_t)n;
                fft_stockham_exec(
                    plan_ptr,
                    in_r + off, in_i + off,
                    out_r + off, out_i + off,
                    sign, buf_r, buf_i
                );
            }
        }
        free(buf_r);
        free(buf_i);
        if (!cached) fft_plan_free(&local_plan);
        return err_flag ? -1 : 0;
    }
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *buf_r = (double *)malloc((size_t)n * sizeof(double));
        double *buf_i = (double *)malloc((size_t)n * sizeof(double));
        if (!buf_r || !buf_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 1)
            for (int32_t b = 0; b < n_batch; ++b) {
                size_t off = (size_t)b * (size_t)n;
                fft_stockham_exec(
                    plan_ptr,
                    in_r + off, in_i + off,
                    out_r + off, out_i + off,
                    sign, buf_r, buf_i
                );
            }
        }
        free(buf_r);
        free(buf_i);
    }
    if (!cached) fft_plan_free(&local_plan);
    return err_flag ? -1 : 0;
}

/* Expose C99 Hankel and Stockham FFT for unit testing & verification */
void test_hankel01_batch_c(
    int32_t n, const double *zr, const double *zi,
    double *h0r, double *h0i, double *h1r, double *h1i
) {
    for (int32_t i = 0; i < n; ++i) {
        hankel01_complex(zr[i], zi[i], &h0r[i], &h0i[i], &h1r[i], &h1i[i]);
    }
}

int32_t test_fft_235_c(
    int32_t n, const double *in_r, const double *in_i,
    double *out_r, double *out_i, int32_t sign
) {
    double *br = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *bi = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!br || !bi) { free(br); free(bi); return -1; }
    int rc = fft_stockham_235(n, in_r, in_i, out_r, out_i, sign, br, bi);
    free(br); free(bi);
    return rc;
}
"""


def _wideband_2d_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return typed ``AOTExternalCFunc`` descriptors for 2D algorithmic helpers."""
    return (
        {
            "name": "set_omp_threads_2d_c",
            "arg_names": ("num_threads",),
            "arg_dtypes": ("int32",),
        },
        {
            "name": "build_quadtree_2d_c",
            "arg_names": (
                "n_src",
                "sx",
                "sy",
                "n_tgt",
                "tx",
                "ty",
                "same_src_tgt",
                "root_cx",
                "root_cy",
                "root_side",
                "ncrit",
                "max_level",
                "src_perm",
                "tgt_perm",
                "out_n_boxes",
                "out_max_level",
                "out_lvl_start",
                "out_lvl_end",
                "out_boxes_handle",
            ),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "int32",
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
                "int32 *",
                "int64 *",
            ),
            "restype": "int32",
        },
        {
            "name": "free_boxes_2d_c",
            "arg_names": ("boxes_handle",),
            "arg_dtypes": ("int64",),
        },
        {
            "name": "export_boxes_2d_c",
            "arg_names": (
                "boxes_handle",
                "n_boxes",
                "level",
                "ix",
                "iy",
                "parent",
                "children",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "is_leaf",
                "cx",
                "cy",
                "side",
            ),
            "arg_dtypes": (
                "int64",
                "int32",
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
            ),
        },
        {
            "name": "build_lists_2d_c",
            "arg_names": ("boxes_handle", "n_boxes", "out_lists_handle"),
            "arg_dtypes": ("int64", "int32", "int64 *"),
            "restype": "int32",
        },
        {
            "name": "get_list_counts_2d_c",
            "arg_names": ("lists_handle", "n1", "n2", "n3", "n4"),
            "arg_dtypes": ("int64", "int32 *", "int32 *", "int32 *", "int32 *"),
        },
        {
            "name": "export_lists_2d_c",
            "arg_names": (
                "lists_handle",
                "l1_t",
                "l1_s",
                "l2_t",
                "l2_s",
                "l3_t",
                "l3_s",
                "l4_t",
                "l4_s",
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
            "name": "free_lists_2d_c",
            "arg_names": ("lists_handle",),
            "arg_dtypes": ("int64",),
        },
        {
            "name": "eval_p2p_list1_2d_c",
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
                "tx",
                "ty",
                "has_chg",
                "cr",
                "ci",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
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
                "int32",
                "const double *",
                "const double *",
                "int32",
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
            ),
        },
        {
            "name": "eval_direct_2d_c",
            "arg_names": (
                "n_src",
                "sx",
                "sy",
                "n_eval",
                "tx",
                "ty",
                "has_self_skip",
                "self_skip_idx",
                "has_chg",
                "cr",
                "ci",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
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
            ),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "int32",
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
            ),
        },
        {
            "name": "eval_p2m_level_2d_c",
            "arg_names": (
                "n_leaves",
                "leaf_local_idx",
                "src_start",
                "src_end",
                "box_cx",
                "box_cy",
                "sx",
                "sy",
                "has_chg",
                "cr",
                "ci",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
                "kr",
                "ki",
                "rscale",
                "p",
                "num_threads",
                "M_r",
                "M_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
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
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "eval_l2p_level_2d_c",
            "arg_names": (
                "n_leaves",
                "leaf_local_idx",
                "tgt_start",
                "tgt_end",
                "box_cx",
                "box_cy",
                "tx",
                "ty",
                "kr",
                "ki",
                "rscale",
                "p",
                "pg",
                "num_threads",
                "L_r",
                "L_i",
                "pot_r",
                "pot_i",
                "gx_r",
                "gx_i",
                "gy_r",
                "gy_i",
            ),
            "arg_dtypes": (
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "double",
                "int32",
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
            ),
            "restype": "int32",
        },
        {
            "name": "eval_list3_m2p_grouped_2d_c",
            "arg_names": (
                "n_groups",
                "grp_tgt_start",
                "grp_tgt_end",
                "grp_ptr",
                "pair_src_loc",
                "src_cx",
                "src_cy",
                "tx",
                "ty",
                "kr",
                "ki",
                "rscale",
                "p",
                "pg",
                "num_threads",
                "M_r",
                "M_i",
                "pot_r",
                "pot_i",
                "gx_r",
                "gx_i",
                "gy_r",
                "gy_i",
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
                "double",
                "double",
                "double",
                "int32",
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
            ),
            "restype": "int32",
        },
        {
            "name": "eval_list4_p2l_grouped_2d_c",
            "arg_names": (
                "n_groups",
                "grp_tgt_loc",
                "grp_ptr",
                "pair_src_start",
                "pair_src_end",
                "tgt_cx",
                "tgt_cy",
                "sx",
                "sy",
                "has_chg",
                "cr",
                "ci",
                "has_dip",
                "pxr",
                "pxi",
                "pyr",
                "pyi",
                "kr",
                "ki",
                "rscale",
                "p",
                "num_threads",
                "L_r",
                "L_i",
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
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "build_rokhlin_tables_7_c",
            "arg_names": (
                "L",
                "P",
                "h",
                "kr",
                "ki",
                "active_orbit",
                "num_threads",
                "T7_r",
                "T7_i",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "double",
                "double",
                "double",
                "const int32 *",
                "int32",
                "double *",
                "double *",
            ),
            "restype": "int32",
        },
        {
            "name": "fft_235_batch_2d_c",
            "arg_names": (
                "n_batch",
                "n",
                "in_r",
                "in_i",
                "out_r",
                "out_i",
                "sign",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "test_hankel01_batch_c",
            "arg_names": ("n", "zr", "zi", "h0r", "h0i", "h1r", "h1i"),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
        },
        {
            "name": "test_fft_235_c",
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
    )


_EXT_LIB_LOCK = threading.Lock()
_EXT_LIB_STATE: dict[str, Any] = {"initialized": False, "handle": None}
_EXT_EXTRA_CFLAGS_2D: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)


def load_wideband_2d_aot_helpers() -> Any | None:
    """Compile (once, with SHA-256 disk cache) and load 2D AOT helper library."""
    if _EXT_LIB_STATE["initialized"]:
        return _EXT_LIB_STATE["handle"]
    with _EXT_LIB_LOCK:
        if _EXT_LIB_STATE["initialized"]:
            return _EXT_LIB_STATE["handle"]
        key_bytes = (
            _WIDEBAND_2D_EXT_C_SOURCE + "|" + " ".join(_EXT_EXTRA_CFLAGS_2D)
        ).encode("utf-8")
        digest = hashlib.sha256(key_bytes).hexdigest()[:16]
        lib_name = f"volumential_wh2d_ext_{digest}"
        out_dir = default_aot_output_dir(f"wh2d_ext_{digest}", target="native")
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
                        _WIDEBAND_2D_EXT_C_SOURCE,
                        _wideband_2d_ext_func_specs(),
                        output_dir=out_dir,
                        target="native",
                        extra_cflags=_EXT_EXTRA_CFLAGS_2D,
                        link_libs=("m",),
                        openmp=omp,
                        opt_level=3,
                        march_native=march,
                        description=(
                            "2D wideband Helmholtz FMM algorithmic helpers "
                            "(quadtree/lists, Hankel/Bessel Miller, Stockham FFT)"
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
        _EXT_LIB_STATE["handle"] = handle
        _EXT_LIB_STATE["initialized"] = True
        return _EXT_LIB_STATE["handle"]


def wideband_2d_aot_helpers_available() -> bool:
    """Return ``True`` when the SHA-256 verified 2D AOT helper library loads."""
    return load_wideband_2d_aot_helpers() is not None


#: Explicit audit rationale for every external C99 symbol retained in
#: :class:`~loopty.backends.aot.AOTExternalCModule` (all pure array/loop
#: translation stages live as multi-target Loopty ``@kernel``s above).
EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {
    "set_omp_threads_2d_c": "OpenMP runtime omp_set_num_threads control.",
    "build_quadtree_2d_c": (
        "Dynamic heap-allocated adaptive quadtree builder returning opaque C handle."
    ),
    "free_boxes_2d_c": "Frees opaque heap-allocated C quadtree box handle.",
    "export_boxes_2d_c": (
        "Exports dynamic C struct arrays from opaque quadtree handle."
    ),
    "build_lists_2d_c": (
        "Dynamic pointer/hash 4-list builder returning opaque C handle."
    ),
    "get_list_counts_2d_c": "Reads dynamic 4-list counts from opaque C handle.",
    "export_lists_2d_c": "Exports dynamic 4-list CSR buffers from opaque C handle.",
    "free_lists_2d_c": "Frees opaque heap-allocated 4-list handle.",
    "eval_p2p_list1_2d_c": (
        "Complex Hankel H0^(1)/H1^(1) piecewise Chebyshev + Watson + power series."
    ),
    "eval_direct_2d_c": (
        "Complex Hankel H0^(1)/H1^(1) direct evaluation with piecewise branches."
    ),
    "eval_p2m_level_2d_c": (
        "Downward Miller Bessel J_n(z) recurrence with dynamic M(p, |z|) rescaling."
    ),
    "eval_l2p_level_2d_c": (
        "Downward Miller Bessel J_n(z) recurrence with dynamic M(p, |z|) rescaling."
    ),
    "eval_list3_m2p_grouped_2d_c": (
        "Upward Hankel H_n^(1)(z) recurrence with turning-point scaling (List 3)."
    ),
    "eval_list4_p2l_grouped_2d_c": (
        "Upward Hankel H_n^(1)(z) recurrence with turning-point scaling (List 4)."
    ),
    "build_rokhlin_tables_7_c": (
        "Upward Hankel H_n^(1)(z) table generator for 7 D4 Rokhlin orbits."
    ),
    "fft_235_batch_2d_c": (
        "Mixed-radix 2/3/4/5 Stockham FFT with runtime factorization & plan cache."
    ),
    "test_hankel01_batch_c": (
        "Test entrypoint for piecewise complex Hankel H0^(1)/H1^(1) evaluation."
    ),
    "test_fft_235_c": "Test entrypoint for mixed-radix 2/3/4/5 Stockham FFT.",
}


__all__ = [
    "D4_QUADRANT_MAP",
    "EXTERNAL_C_HELPER_RATIONALE",
    "ROKHLIN_CHILD_SX",
    "ROKHLIN_CHILD_SY",
    "build_rokhlin_shifts_2d_kernel",
    "l2l_low_2d_kernel",
    "l2l_shift_mul_2d_kernel",
    "load_wideband_2d_aot_helpers",
    "m2l_high_2d_d4_kernel",
    "m2l_low_2d_kernel",
    "m2m_low_2d_kernel",
    "m2m_shift_accum_2d_kernel",
    "native_c_wideband_2d_kernel",
    "pack_bessel_to_spec_2d_kernel",
    "s_sig_add_indexed_2d_kernel",
    "unpack_spec_add_bessel_2d_kernel",
    "wideband_2d_aot_helpers_available",
    "wideband_2d_schedule",
]
