# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Polyhedral multi-target Loopty ``@kernel`` definitions for 2D wideband FMM."""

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

from volumential._runtime.native_c_backend import NativeCKernel
from volumential.fmm._wideband_core import (
    apply_wideband_c_schedule,
    build_wideband_schedule,
    compile_wideband_c_kernel,
    l2l_shift_mul_kernel,
    m2m_shift_accum_kernel,
)


(
    _n_par_2d, _n_ch_2d, _n_act_2d, _n_p_2d, _n_c_2d, _n_box_2d, _n_terms_2d,
    _n_sbox_2d, _n_tbox_2d, _n_qsig_2d, _n_psig_2d, _n_chunk_2d, _n_outbox_2d,
) = dims(
    "n_par_2d n_ch_2d n_act_2d n_p_2d n_c_2d n_box_2d n_terms_2d "
    "n_sbox_2d n_tbox_2d n_qsig_2d n_psig_2d n_chunk_2d n_outbox_2d"
)

_m2m_ch_2d = Ragged("m2m_ch_2d")
_l2_low_2d = Ragged("l2_low_2d")
_l2_hi_2d = Ragged("l2_hi_2d")
_T_c2d, _T_r2d = DType("T_c2d"), DType("T_r2d")

_A, _F, _C, _R = Arr, Fin, _T_c2d, _T_r2d
_Fpar, _Fch, _Fact = _F[_n_par_2d], _F[_n_ch_2d], _F[_n_act_2d]
_Fp, _Fc, _Ftm = _F[_n_p_2d], _F[_n_c_2d], _F[_n_terms_2d]
_Fsb, _Ftb = _F[_n_sbox_2d], _F[_n_tbox_2d]
_Fq, _Fps = _F[_n_qsig_2d], _F[_n_psig_2d]
_Fck, _Fob = _F[_n_chunk_2d], _F[_n_outbox_2d]


@kernel
def _csr_matvec_2d_kernel(
    src_loc: _A[_Fpar, _m2m_ch_2d, _Fch],
    op_id: _A[_Fpar, _m2m_ch_2d, _F[n_ops]],  # noqa: F821
    mat_t: _A[_F[n_ops], _Fc, _Fp, _C],  # noqa: F821
    x_in: _A[_Fch, _Fc, _C], y_out: _A[_Fpar, _Fp, _C],
    *, n_ops: Const[int] = 4,
):
    """Low-frequency 2D Graf CSR matrix-vector accumulation (M2M / M2L)."""
    for p_idx in y_out.dom:
        for e in src_loc.dom[p_idx]:
            s_idx, oid = let(src_loc[p_idx, e]), let(op_id[p_idx, e])
            for j in x_in.dom[0]:
                xj = let(x_in[s_idx, j])
                for i in y_out.dom[0]:
                    y_out[p_idx, i] += mat_t[oid, j, i] * xj


m2m_low_2d_kernel = _csr_matvec_2d_kernel.specialize(n_ops=4)
m2l_low_2d_kernel = _csr_matvec_2d_kernel.specialize(n_ops=40)


@kernel
def l2l_low_2d_kernel(
    child_ids: _A[_Fact, Distinct[_Fch]], child_parent: _A[_Fact, _Fpar],
    child_quad: _A[_Fact, _F[4]], mat_t: _A[_F[4], _Fp, _Fc, _C],
    lp: _A[_Fpar, _Fp, _C], lc: _A[_Fch, _Fc, _C],
):
    """Low-frequency 2D Graf L2L with unit-stride SIMD (transposed ``mat_t``)."""
    for a in child_ids.dom:
        c_idx, p_idx, q = let(child_ids[a]), let(child_parent[a]), let(child_quad[a])
        for j in lp.dom[0]:
            lp_j = let(lp[p_idx, j])
            for i in lc.dom[0]:
                lc[c_idx, i] += mat_t[q, j, i] * lp_j


@kernel
def m2l_high_2d_d4_kernel(
    l2_src: _A[_Ftb, _l2_hi_2d, _Fsb], l2_trow: _A[_Ftb, _l2_hi_2d, _F[14]],
    l2_rotq: _A[_Ftb, _l2_hi_2d, _F[4]], q_map: _A[_F[4], _F[4], _F[4]],
    t14: _A[_F[14], _F[4], _Fq, _C], s_sig: _A[_Fsb, _F[4], _Fq, _C],
    l_sig: _A[_Ftb, _F[4], _Fq, _C],
):
    """High-frequency 2D Rokhlin :math:`D_4` 7-orbit diagonal M2L accumulation."""
    for b in l_sig.dom:
        for q in l_sig.dom[0]:
            for k in l_sig.dom[0, 0]:
                l_sig[b, q, k] = 0.0
            for e in l2_src.dom[b]:
                s, tr = let(l2_src[b, e]), let(l2_trow[b, e])
                tq = let(q_map[l2_rotq[b, e], q])
                for k in l_sig.dom[0, 0]:
                    l_sig[b, q, k] += t14[tr, tq, k] * s_sig[s, q, k]


@kernel
def build_rokhlin_shifts_2d_kernel(
    sx_q: _A[_F[4], _R], sy_q: _A[_F[4], _R],
    hp: _R, dtheta: _R, kr: _R, ki: _R,
    up_r: _A[_F[4], _Fps, _R], up_i: _A[_F[4], _Fps, _R],
    dn_r: _A[_F[4], _Fps, _R], dn_i: _A[_F[4], _Fps, _R],
    *, is_real_k: Const[bool] = True,
):
    """Build the four 2D Rokhlin child shift vectors ``exp(-/+ i k s . d_q)``."""
    for j in up_r.dom[0]:
        th = let(dtheta * cast(j, float))
        cs, sn = let(cos(th)), let(sin(th))
        for q in up_r.dom:
            proj = let(hp * (sx_q[q] * cs + sy_q[q] * sn))
            pr = let(kr * proj)
            c_val, s_val = let(cos(pr)), let(sin(pr))
            if is_real_k:
                up_r[q, j], up_i[q, j] = c_val, -s_val
                dn_r[q, j], dn_i[q, j] = c_val, s_val
            else:
                pi_val = let(ki * proj)
                e_up, e_dn = let(exp(pi_val)), let(exp(-pi_val))
                up_r[q, j], up_i[q, j] = e_up * c_val, -e_up * s_val
                dn_r[q, j], dn_i[q, j] = e_dn * c_val, e_dn * s_val


@kernel
def pack_bessel_to_spec_2d_kernel(
    src_boxes: _A[_Fck, _Fsb], mode_bins: _A[_Ftm, Distinct[_Fps]],
    mode_scale: _A[_Ftm, _C], m_in: _A[_Fsb, _Ftm, _C], spec: _A[_Fck, _Fps, _C],
):
    """Pack scaled Bessel modes into zero-padded Fourier spectra of length ``P``."""
    for b in spec.dom:
        for j in spec.dom[0]:
            spec[b, j] = 0.0
        sb = let(src_boxes[b])
        for n in mode_bins.dom:
            spec[b, let(mode_bins[n])] = m_in[sb, n] * mode_scale[n]


@kernel
def unpack_spec_add_bessel_2d_kernel(
    dst_boxes: _A[_Fck, Distinct[_Fob]], mode_bins: _A[_Ftm, _Fps],
    mode_scale: _A[_Ftm, _C], spec: _A[_Fck, _Fps, _C], out: _A[_Fob, _Ftm, _C],
):
    """Unpack scaled Fourier spectra and accumulate into distinct Bessel outputs."""
    for b in dst_boxes.dom:
        db = let(dst_boxes[b])
        for n in mode_bins.dom:
            out[db, n] += spec[b, let(mode_bins[n])] * mode_scale[n]


@kernel
def s_sig_add_indexed_2d_kernel(
    dst_boxes: _A[_Fck, Distinct[_Fob]],
    add_sig: _A[_Fck, _Fps, _C], dst_sig: _A[_Fob, _Fps, _C],
):
    """Accumulate indexed signatures into distinct boxes of ``dst_sig``."""
    for b in dst_boxes.dom:
        db = let(dst_boxes[b])
        for j in add_sig.dom[0]:
            dst_sig[db, j] += add_sig[b, j]


m2m_shift_accum_2d_kernel = m2m_shift_accum_kernel.specialize(n_ch_shift=4)
l2l_shift_mul_2d_kernel = l2l_shift_mul_kernel.specialize(n_ch_shift=4)

_SPECS_2D: dict[str, tuple[Any, str]] = {
    "m2m_low": (m2m_low_2d_kernel, "p_idx"),
    "l2l_low": (l2l_low_2d_kernel, "a"),
    "m2l_low": (m2l_low_2d_kernel, "p_idx"),
    "m2l_high_d4": (m2l_high_2d_d4_kernel, "b"),
    "build_rokhlin_shifts": (build_rokhlin_shifts_2d_kernel, "j"),
    "pack_bessel_to_spec": (pack_bessel_to_spec_2d_kernel, "b"),
    "unpack_spec_add_bessel": (unpack_spec_add_bessel_2d_kernel, "b"),
    "m2m_shift_accum": (m2m_shift_accum_2d_kernel, "p_idx"),
    "l2l_shift_mul": (l2l_shift_mul_2d_kernel, "e"),
    "s_sig_add_indexed": (s_sig_add_indexed_2d_kernel, "b"),
}
_WIDEBAND_2D_KERNELS: dict[str, Any] = {k: v[0] for k, v in _SPECS_2D.items()}
_OUTER_LOOP_NAME: dict[str, str] = {k: v[1] for k, v in _SPECS_2D.items()}


def _specialize_wideband_2d_kernel(
    kind: str, dtype_str: str, *, is_real_k: bool = True
) -> Any:
    """Specialize one symbolic 2D wideband ``@kernel`` for dtype and flags."""
    if kind not in _WIDEBAND_2D_KERNELS:
        raise ValueError(f"Unknown 2D wideband kernel kind: {kind!r}")
    kern, dt = _WIDEBAND_2D_KERNELS[kind], np.dtype(dtype_str)
    if kind == "build_rokhlin_shifts":
        real_dt = (
            np.dtype("<f4")
            if dt in (np.dtype("<c8"), np.dtype("<f4"))
            else np.dtype("<f8")
        )
        return kern.specialize(T_r2d=real_dt, is_real_k=bool(is_real_k))
    if kind in ("m2m_shift_accum", "l2l_shift_mul"):
        return kern.specialize(T_c_sh=dt)
    return kern.specialize(T_c2d=dt)


def _apply_wideband_2d_c_schedule(
    sched: Schedule, kind: str, dtype_str: str, *, parallel: bool
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + outer parallelism)."""
    split_c = kind != "build_rokhlin_shifts" and np.dtype(dtype_str).kind == "c"
    return apply_wideband_c_schedule(
        sched, _OUTER_LOOP_NAME[kind], split_complex=split_c, parallel=parallel
    )


def _eff_2d_dt(kind: str, dtype_str: str) -> tuple[str, bool]:
    """Return effective dtype string and ``split_complex`` flag for 2D kernel."""
    eff = (
        "<f8"
        if kind == "build_rokhlin_shifts" and np.dtype(dtype_str).kind == "c"
        else dtype_str
    )
    return eff, (kind != "build_rokhlin_shifts" and np.dtype(eff).kind == "c")


@lru_cache(maxsize=128)
def wideband_2d_schedule(
    kind: str, dtype_str: str = "<c16", *, target: str = "c",
    parallel: bool = True, is_real_k: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for 2D wideband FMM."""
    eff_dt, split_c = _eff_2d_dt(kind, dtype_str)
    kern = _specialize_wideband_2d_kernel(kind, eff_dt, is_real_k=is_real_k)
    return build_wideband_schedule(
        kern, _OUTER_LOOP_NAME[kind], split_complex=split_c,
        target=target, parallel=parallel,
    )


@lru_cache(maxsize=128)
def native_c_wideband_2d_kernel(
    kind: str, dtype_str: str = "<c16", *, parallel: bool = True,
    is_real_k: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C 2D wideband Loopty kernel."""
    eff_dt, split_c = _eff_2d_dt(kind, dtype_str)
    kern = _specialize_wideband_2d_kernel(kind, eff_dt, is_real_k=is_real_k)
    return compile_wideband_c_kernel(
        kern, _OUTER_LOOP_NAME[kind], split_complex=split_c, parallel=parallel
    )


D4_QUADRANT_MAP: np.ndarray = np.array(
    [[0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1], [1, 2, 3, 0]], dtype=np.int32
)
D4_QUADRANT_MAP.setflags(write=False)
ROKHLIN_CHILD_SX: np.ndarray = np.array([-0.25, 0.25, -0.25, 0.25], dtype=np.float64)
ROKHLIN_CHILD_SY: np.ndarray = np.array([-0.25, -0.25, 0.25, 0.25], dtype=np.float64)
ROKHLIN_CHILD_SX.setflags(write=False)
ROKHLIN_CHILD_SY.setflags(write=False)
