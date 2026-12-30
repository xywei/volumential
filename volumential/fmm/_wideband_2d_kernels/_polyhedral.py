# SPDX-License-Identifier: MIT
"""Polyhedral multi-target Loopty ``@kernel`` definitions for 2D wideband FMM.

Contains all 10 ISL-verified, precision-generic (``complex64``/``complex128``
via ``split_complex()``, ``float32``/``float64``), multi-target
(``c``/``opencl``/``wasm``) translation and signature-manipulation kernels for
:mod:`volumential.fmm.wideband_helmholtz_2d`.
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
)
from loopty.math import cast, cos, exp, sin

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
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
