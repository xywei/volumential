# SPDX-License-Identifier: MIT
"""Polyhedral multi-target Loopty ``@kernel`` definitions for 2D wideband FMM.

All 10 ISL-verified, precision-generic (``complex64``/``complex128`` via
``split_complex()``, ``float32``/``float64``), multi-target
(``c``/``opencl``/``wasm``) translation and signature kernels for
:mod:`volumential.fmm.wideband_helmholtz_2d`, reusing the shared dim-generic
shift kernels and schedule compiler in :mod:`volumential.fmm._wideband_core`.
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

from volumential._runtime.native_c_backend import NativeCKernel
from volumential.fmm._wideband_core import (
    apply_wideband_c_schedule,
    build_wideband_schedule,
    compile_wideband_c_kernel,
    l2l_shift_mul_kernel,
    m2m_shift_accum_kernel,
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
) = dims(
    "n_par_2d n_ch_2d n_act_2d n_p_2d n_c_2d n_box_2d n_terms_2d "
    "n_sbox_2d n_tbox_2d n_qsig_2d n_psig_2d n_chunk_2d n_outbox_2d"
)

_m2m_ch_2d = Ragged("m2m_ch_2d")
_l2_low_2d = Ragged("l2_low_2d")
_l2_hi_2d = Ragged("l2_hi_2d")

_T_c2d = DType("T_c2d")
_T_r2d = DType("T_r2d")


@kernel
def _csr_matvec_2d_kernel(
    src_loc: Arr[Fin[_n_par_2d], _m2m_ch_2d, Fin[_n_ch_2d]],  # pyright: ignore
    op_id: Arr[Fin[_n_par_2d], _m2m_ch_2d, Fin[n_ops]],  # noqa: F821  # pyright: ignore
    mat_t: Arr[Fin[n_ops], Fin[_n_c_2d], Fin[_n_p_2d], _T_c2d],  # noqa: F821  # pyright: ignore
    x_in: Arr[Fin[_n_ch_2d], Fin[_n_c_2d], _T_c2d],  # pyright: ignore
    y_out: Arr[Fin[_n_par_2d], Fin[_n_p_2d], _T_c2d],  # pyright: ignore
    *,
    n_ops: Const[int] = 4,  # pyright: ignore
):
    """Low-frequency 2D Graf CSR matrix-vector accumulation (M2M / M2L)."""
    for p_idx in y_out.dom:
        for e in src_loc.dom[p_idx]:
            s_idx = let(src_loc[p_idx, e])
            oid = let(op_id[p_idx, e])
            for j in x_in.dom[0]:
                xj = let(x_in[s_idx, j])
                for i in y_out.dom[0]:
                    y_out[p_idx, i] += mat_t[oid, j, i] * xj


m2m_low_2d_kernel = _csr_matvec_2d_kernel.specialize(n_ops=4)
m2l_low_2d_kernel = _csr_matvec_2d_kernel.specialize(n_ops=40)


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


m2m_shift_accum_2d_kernel = m2m_shift_accum_kernel.specialize(n_ch_shift=4)
l2l_shift_mul_2d_kernel = l2l_shift_mul_kernel.specialize(n_ch_shift=4)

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
    "m2l_low": "p_idx",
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
    dt = np.dtype(dtype_str)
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
    sched: Schedule,
    kind: str,
    dtype_str: str,
    *,
    parallel: bool,
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + outer parallelism)."""
    split_c = kind != "build_rokhlin_shifts" and np.dtype(dtype_str).kind == "c"
    return apply_wideband_c_schedule(
        sched, _OUTER_LOOP_NAME[kind], split_complex=split_c, parallel=parallel
    )


@lru_cache(maxsize=128)
def wideband_2d_schedule(
    kind: str,
    dtype_str: str = "<c16",
    *,
    target: str = "c",
    parallel: bool = True,
    is_real_k: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for 2D wideband FMM."""
    eff_dt = (
        "<f8"
        if kind == "build_rokhlin_shifts" and np.dtype(dtype_str).kind == "c"
        else dtype_str
    )
    kern = _specialize_wideband_2d_kernel(kind, eff_dt, is_real_k=is_real_k)
    split_c = kind != "build_rokhlin_shifts" and np.dtype(eff_dt).kind == "c"
    return build_wideband_schedule(
        kern,
        _OUTER_LOOP_NAME[kind],
        split_complex=split_c,
        target=target,
        parallel=parallel,
    )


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
    split_c = kind != "build_rokhlin_shifts" and np.dtype(eff_dt).kind == "c"
    return compile_wideband_c_kernel(
        kern,
        _OUTER_LOOP_NAME[kind],
        split_complex=split_c,
        parallel=parallel,
    )


D4_QUADRANT_MAP: np.ndarray = np.array(
    [[0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1], [1, 2, 3, 0]],
    dtype=np.int32,
)
D4_QUADRANT_MAP.setflags(write=False)

ROKHLIN_CHILD_SX: np.ndarray = np.array([-0.25, 0.25, -0.25, 0.25], dtype=np.float64)
ROKHLIN_CHILD_SY: np.ndarray = np.array([-0.25, -0.25, 0.25, 0.25], dtype=np.float64)
ROKHLIN_CHILD_SX.setflags(write=False)
ROKHLIN_CHILD_SY.setflags(write=False)
