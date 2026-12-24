# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Loopty Native-C AVX-512 OpenMP CPU kernels for the Parabolic Directional FMM.

Compiles formally verified (``0 REFUTED`` ISL) :mod:`loopty`
``Schedule(..., target="c")`` kernels into cached native shared libraries via
:mod:`volumential._runtime.native_c_backend` for:

* Directional and isotropic CSR M2L (dense and optional SVD-compressed),
* Unified fixed-fanin gather-matvec covering directional M2M, directional L2L,
  isotropic M2M/L2L, and ``Iso2Dir`` / ``Dir2Iso`` crossover stages,

supporting both real ``float64`` (Yukawa) and split-Re/Im ``float64``
(Helmholtz ``complex128``) with unit-stride AVX-512 SIMD vectorization and
zero OpenCL/PoCL queue launches.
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
    reduce_sum,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
    native_c_available,
)


# ---------------------------------------------------------------------------
# 1. Symbolic Loopty @kernel specifications (unit-stride AVX-512 inner loop)
# ---------------------------------------------------------------------------

(
    _n_src_d,
    _n_tgt_d,
    _n_ops_d,
    _n_fan_d,
    _r_in_d,
    _r_out_d,
    _r_svd_d,
) = dims("n_src_d n_tgt_d n_ops_d n_fan_d r_in_d r_out_d r_svd_d")

_pairs_d = Ragged("pairs_d")

_T_val_d = DType("T_val_d", default=Real, kind="floating")
_T_mat_d = DType("T_mat_d", default=Real, kind="floating")
_T_out_d = DType("T_out_d", default=Real, kind="floating")


@kernel
def dir_m2l_csr_real_kernel(
    src: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    op_t: Arr[Fin[_n_ops_d], Fin[_r_in_d], Fin[_r_out_d], _T_mat_d],
    pair_src: Arr[Fin[_n_tgt_d], _pairs_d, Fin[_n_src_d]],
    pair_op: Arr[Fin[_n_tgt_d], _pairs_d, Fin[_n_ops_d]],
    out: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
):
    """Unit-stride AVX-512 real CSR M2L kernel (Yukawa directional/isotropic)."""
    for t in out.dom:
        for m0 in out.dom[t]:
            out[t, m0] = 0.0
        for j in pair_src.dom[t]:
            s = pair_src[t, j]
            oid = pair_op[t, j]
            for n in src.dom[s]:
                sv = let(src[s, n])
                for m in out.dom[t]:
                    out[t, m] += op_t[oid, n, m] * sv


@kernel
def dir_m2l_csr_complex_kernel(
    src_re: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    src_im: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    op_re_t: Arr[Fin[_n_ops_d], Fin[_r_in_d], Fin[_r_out_d], _T_mat_d],
    op_im_t: Arr[Fin[_n_ops_d], Fin[_r_in_d], Fin[_r_out_d], _T_mat_d],
    pair_src: Arr[Fin[_n_tgt_d], _pairs_d, Fin[_n_src_d]],
    pair_op: Arr[Fin[_n_tgt_d], _pairs_d, Fin[_n_ops_d]],
    out_re: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
    out_im: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
):
    """Unit-stride AVX-512 split-Re/Im CSR M2L kernel (Helmholtz)."""
    for t in out_re.dom:
        for m0 in out_re.dom[t]:
            out_re[t, m0] = 0.0
            out_im[t, m0] = 0.0
        for j in pair_src.dom[t]:
            s = pair_src[t, j]
            oid = pair_op[t, j]
            for n in src_re.dom[s]:
                sr = let(src_re[s, n])
                si = let(src_im[s, n])
                for m in out_re.dom[t]:
                    ar = op_re_t[oid, n, m]
                    ai = op_im_t[oid, n, m]
                    out_re[t, m] += ar * sr - ai * si
                    out_im[t, m] += ar * si + ai * sr


@kernel
def dir_m2l_svd_csr_real_kernel(
    src: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    vh: Arr[Fin[_n_ops_d], Fin[_r_svd_d], Fin[_r_in_d], _T_mat_d],
    u_t: Arr[Fin[_n_ops_d], Fin[_r_svd_d], Fin[_r_out_d], _T_mat_d],
    pair_src: Arr[Fin[_n_tgt_d], _pairs_d, Fin[_n_src_d]],
    pair_op: Arr[Fin[_n_tgt_d], _pairs_d, Fin[_n_ops_d]],
    out: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
):
    """Unit-stride AVX-512 real SVD-compressed CSR M2L kernel."""
    for t in out.dom:
        for m0 in out.dom[t]:
            out[t, m0] = 0.0
        for j in pair_src.dom[t]:
            s = pair_src[t, j]
            oid = pair_op[t, j]
            for k in u_t.dom[oid]:
                tv = let(reduce_sum(vh[oid, k, n] * src[s, n] for n in src.dom[s]))
                for m in out.dom[t]:
                    out[t, m] += u_t[oid, k, m] * tv


@kernel
def dir_m2l_svd_csr_complex_kernel(
    src_re: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    src_im: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    vh_re: Arr[Fin[_n_ops_d], Fin[_r_svd_d], Fin[_r_in_d], _T_mat_d],
    vh_im: Arr[Fin[_n_ops_d], Fin[_r_svd_d], Fin[_r_in_d], _T_mat_d],
    u_re_t: Arr[Fin[_n_ops_d], Fin[_r_svd_d], Fin[_r_out_d], _T_mat_d],
    u_im_t: Arr[Fin[_n_ops_d], Fin[_r_svd_d], Fin[_r_out_d], _T_mat_d],
    pair_src: Arr[Fin[_n_tgt_d], _pairs_d, Fin[_n_src_d]],
    pair_op: Arr[Fin[_n_tgt_d], _pairs_d, Fin[_n_ops_d]],
    out_re: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
    out_im: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
):
    """Unit-stride AVX-512 split-Re/Im SVD-compressed CSR M2L kernel."""
    for t in out_re.dom:
        for m0 in out_re.dom[t]:
            out_re[t, m0] = 0.0
            out_im[t, m0] = 0.0
        for j in pair_src.dom[t]:
            s = pair_src[t, j]
            oid = pair_op[t, j]
            for k in u_re_t.dom[oid]:
                tr = let(
                    reduce_sum(
                        vh_re[oid, k, n] * src_re[s, n]
                        - vh_im[oid, k, n] * src_im[s, n]
                        for n in src_re.dom[s]
                    )
                )
                ti = let(
                    reduce_sum(
                        vh_re[oid, k, n] * src_im[s, n]
                        + vh_im[oid, k, n] * src_re[s, n]
                        for n in src_re.dom[s]
                    )
                )
                for m in out_re.dom[t]:
                    ur = u_re_t[oid, k, m]
                    ui = u_im_t[oid, k, m]
                    out_re[t, m] += ur * tr - ui * ti
                    out_im[t, m] += ur * ti + ui * tr


@kernel
def dir_gather_matvec_real_kernel(
    src: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    op_t: Arr[Fin[_n_ops_d], Fin[_r_in_d], Fin[_r_out_d], _T_mat_d],
    in_slots: Arr[Fin[_n_tgt_d], Fin[_n_fan_d], Fin[_n_src_d]],
    in_ops: Arr[Fin[_n_tgt_d], Fin[_n_fan_d], Fin[_n_ops_d]],
    out: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
):
    """Unified real gather-matvec kernel accumulating into *out*."""
    for t in out.dom:
        for j in in_slots.dom[t]:
            s = in_slots[t, j]
            oid = in_ops[t, j]
            for n in src.dom[s]:
                sv = let(src[s, n])
                for m in out.dom[t]:
                    out[t, m] += op_t[oid, n, m] * sv


@kernel
def dir_gather_matvec_complex_kernel(
    src_re: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    src_im: Arr[Fin[_n_src_d], Fin[_r_in_d], _T_val_d],
    op_re_t: Arr[Fin[_n_ops_d], Fin[_r_in_d], Fin[_r_out_d], _T_mat_d],
    op_im_t: Arr[Fin[_n_ops_d], Fin[_r_in_d], Fin[_r_out_d], _T_mat_d],
    in_slots: Arr[Fin[_n_tgt_d], Fin[_n_fan_d], Fin[_n_src_d]],
    in_ops: Arr[Fin[_n_tgt_d], Fin[_n_fan_d], Fin[_n_ops_d]],
    out_re: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
    out_im: Arr[Fin[_n_tgt_d], Fin[_r_out_d], _T_out_d],
):
    """Unified split-Re/Im gather-matvec kernel accumulating into output."""
    for t in out_re.dom:
        for j in in_slots.dom[t]:
            s = in_slots[t, j]
            oid = in_ops[t, j]
            for n in src_re.dom[s]:
                sr = let(src_re[s, n])
                si = let(src_im[s, n])
                for m in out_re.dom[t]:
                    ar = op_re_t[oid, n, m]
                    ai = op_im_t[oid, n, m]
                    out_re[t, m] += ar * sr - ai * si
                    out_im[t, m] += ar * si + ai * sr


# ---------------------------------------------------------------------------
# 2. Checked Native-C Schedules & Cached Compilers
# ---------------------------------------------------------------------------


def _build_m2l_csr_real_sched(dt: np.dtype[Any]) -> Schedule:
    k = dir_m2l_csr_real_kernel.specialize(T_val_d=dt, T_mat_d=dt, T_out_d=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.m).with_host_isa()


def _build_m2l_csr_complex_sched(dt: np.dtype[Any]) -> Schedule:
    k = dir_m2l_csr_complex_kernel.specialize(T_val_d=dt, T_mat_d=dt, T_out_d=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.m).with_host_isa()


def _build_m2l_svd_csr_real_sched(dt: np.dtype[Any]) -> Schedule:
    k = dir_m2l_svd_csr_real_kernel.specialize(T_val_d=dt, T_mat_d=dt, T_out_d=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.m).with_host_isa()


def _build_m2l_svd_csr_complex_sched(dt: np.dtype[Any]) -> Schedule:
    k = dir_m2l_svd_csr_complex_kernel.specialize(T_val_d=dt, T_mat_d=dt, T_out_d=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.m).with_host_isa()


def _build_gather_matvec_real_sched(dt: np.dtype[Any]) -> Schedule:
    k = dir_gather_matvec_real_kernel.specialize(T_val_d=dt, T_mat_d=dt, T_out_d=dt)
    return Schedule(k, target="c").parallel(k.t).simd(k.m).with_host_isa()


def _build_gather_matvec_complex_sched(dt: np.dtype[Any]) -> Schedule:
    k = dir_gather_matvec_complex_kernel.specialize(
        T_val_d=dt, T_mat_d=dt, T_out_d=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.m).with_host_isa()


def all_directional_native_c_schedules() -> list[tuple[str, Schedule]]:
    """Return every ``(name, Schedule)`` pair for Wave-14b ISL CI verification."""
    out: list[tuple[str, Schedule]] = []
    for dt in (np.dtype(np.float64), np.dtype(np.float32)):
        tag = dt.name
        out.append((f"dir_m2l_csr_real_{tag}", _build_m2l_csr_real_sched(dt)))
        out.append((f"dir_m2l_csr_complex_{tag}", _build_m2l_csr_complex_sched(dt)))
        out.append(
            (f"dir_m2l_svd_csr_real_{tag}", _build_m2l_svd_csr_real_sched(dt))
        )
        out.append(
            (
                f"dir_m2l_svd_csr_complex_{tag}",
                _build_m2l_svd_csr_complex_sched(dt),
            )
        )
        out.append(
            (f"dir_gather_matvec_real_{tag}", _build_gather_matvec_real_sched(dt))
        )
        out.append(
            (
                f"dir_gather_matvec_complex_{tag}",
                _build_gather_matvec_complex_sched(dt),
            )
        )
    return out


@lru_cache(maxsize=32)
def _compiled_kernel(kind: str, dt_name: str) -> NativeCKernel:
    dt = np.dtype(dt_name)
    builders = {
        "m2l_real": _build_m2l_csr_real_sched,
        "m2l_complex": _build_m2l_csr_complex_sched,
        "m2l_svd_real": _build_m2l_svd_csr_real_sched,
        "m2l_svd_complex": _build_m2l_svd_csr_complex_sched,
        "gather_real": _build_gather_matvec_real_sched,
        "gather_complex": _build_gather_matvec_complex_sched,
    }
    sched = builders[kind](dt)
    return compile_native_c_schedule(sched)


def clear_directional_native_c_cache() -> None:
    """Clear the cached compiled Wave-14b Native-C kernels."""
    _compiled_kernel.cache_clear()


# ---------------------------------------------------------------------------
# 3. High-Level Native-C Execution Helpers (Zero OpenCL)
# ---------------------------------------------------------------------------


def apply_m2l_csr_native_c(
    src: np.ndarray,
    op_t: np.ndarray,
    tgt_ptr: np.ndarray,
    src_slot: np.ndarray,
    op_id: np.ndarray,
    out: np.ndarray,
) -> None:
    """Execute CSR M2L on host buffers using compiled Loopty Native-C AVX-512."""
    n_tgt = out.shape[0]
    if n_tgt == 0 or len(src_slot) == 0:
        out.fill(0)
        return
    if np.iscomplexobj(out):
        dt = np.dtype(np.float64 if out.dtype == np.complex128 else np.float32)
        knl = _compiled_kernel("m2l_complex", dt.name)
        src_re = np.ascontiguousarray(np.real(src), dtype=dt)
        src_im = np.ascontiguousarray(np.imag(src), dtype=dt)
        op_re = np.ascontiguousarray(np.real(op_t), dtype=dt)
        op_im = np.ascontiguousarray(np.imag(op_t), dtype=dt)
        out_re = np.empty(out.shape, dtype=dt)
        out_im = np.empty(out.shape, dtype=dt)
        knl(
            src_re,
            src_im,
            op_re,
            op_im,
            Rows(src_slot, offsets=tgt_ptr),
            Rows(op_id, offsets=tgt_ptr),
            out_re,
            out_im,
        )
        out.real = out_re
        out.imag = out_im
    else:
        dt = np.dtype(out.dtype)
        knl = _compiled_kernel("m2l_real", dt.name)
        knl(
            np.ascontiguousarray(src, dtype=dt),
            np.ascontiguousarray(op_t, dtype=dt),
            Rows(src_slot, offsets=tgt_ptr),
            Rows(op_id, offsets=tgt_ptr),
            out,
        )


def apply_m2l_svd_csr_native_c(
    src: np.ndarray,
    vh: np.ndarray,
    u_t: np.ndarray,
    tgt_ptr: np.ndarray,
    src_slot: np.ndarray,
    op_id: np.ndarray,
    out: np.ndarray,
) -> None:
    """Execute SVD-compressed CSR M2L on host buffers using Loopty Native-C."""
    n_tgt = out.shape[0]
    if n_tgt == 0 or len(src_slot) == 0:
        out.fill(0)
        return
    if np.iscomplexobj(out):
        dt = np.dtype(np.float64 if out.dtype == np.complex128 else np.float32)
        knl = _compiled_kernel("m2l_svd_complex", dt.name)
        src_re = np.ascontiguousarray(np.real(src), dtype=dt)
        src_im = np.ascontiguousarray(np.imag(src), dtype=dt)
        vh_re = np.ascontiguousarray(np.real(vh), dtype=dt)
        vh_im = np.ascontiguousarray(np.imag(vh), dtype=dt)
        u_re = np.ascontiguousarray(np.real(u_t), dtype=dt)
        u_im = np.ascontiguousarray(np.imag(u_t), dtype=dt)
        out_re = np.empty(out.shape, dtype=dt)
        out_im = np.empty(out.shape, dtype=dt)
        knl(
            src_re,
            src_im,
            vh_re,
            vh_im,
            u_re,
            u_im,
            Rows(src_slot, offsets=tgt_ptr),
            Rows(op_id, offsets=tgt_ptr),
            out_re,
            out_im,
        )
        out.real = out_re
        out.imag = out_im
    else:
        dt = np.dtype(out.dtype)
        knl = _compiled_kernel("m2l_svd_real", dt.name)
        knl(
            np.ascontiguousarray(src, dtype=dt),
            np.ascontiguousarray(vh, dtype=dt),
            np.ascontiguousarray(u_t, dtype=dt),
            Rows(src_slot, offsets=tgt_ptr),
            Rows(op_id, offsets=tgt_ptr),
            out,
        )


def apply_gather_matvec_native_c(
    src: np.ndarray,
    op_t: np.ndarray,
    in_slots: np.ndarray,
    in_ops: np.ndarray,
    out: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Execute fixed-fanin gather-matvec (M2M / L2L / crossover) via Native-C."""
    if not accumulate:
        out.fill(0)
    if out.shape[0] == 0 or in_slots.shape[1] == 0:
        return
    in_slots_c = np.ascontiguousarray(in_slots, dtype=np.int32)
    in_ops_c = np.ascontiguousarray(in_ops, dtype=np.int32)
    if np.iscomplexobj(out):
        dt = np.dtype(np.float64 if out.dtype == np.complex128 else np.float32)
        knl = _compiled_kernel("gather_complex", dt.name)
        src_re = np.ascontiguousarray(np.real(src), dtype=dt)
        src_im = np.ascontiguousarray(np.imag(src), dtype=dt)
        op_re = np.ascontiguousarray(np.real(op_t), dtype=dt)
        op_im = np.ascontiguousarray(np.imag(op_t), dtype=dt)
        out_re = np.ascontiguousarray(np.real(out), dtype=dt)
        out_im = np.ascontiguousarray(np.imag(out), dtype=dt)
        knl(src_re, src_im, op_re, op_im, in_slots_c, in_ops_c, out_re, out_im)
        out.real = out_re
        out.imag = out_im
    else:
        dt = np.dtype(out.dtype)
        knl = _compiled_kernel("gather_real", dt.name)
        knl(
            np.ascontiguousarray(src, dtype=dt),
            np.ascontiguousarray(op_t, dtype=dt),
            in_slots_c,
            in_ops_c,
            out,
        )


def apply_m2l_csr_split_native_c(
    src_re: np.ndarray,
    src_im: np.ndarray,
    op_re_t: np.ndarray,
    op_im_t: np.ndarray,
    tgt_ptr: np.ndarray,
    src_slot: np.ndarray,
    op_id: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
) -> None:
    """Execute pre-split complex CSR M2L with zero host buffer copies."""
    if out_re.shape[0] == 0 or len(src_slot) == 0:
        out_re.fill(0.0)
        out_im.fill(0.0)
        return
    dt = np.dtype(out_re.dtype)
    knl = _compiled_kernel("m2l_complex", dt.name)
    knl(
        src_re,
        src_im,
        op_re_t,
        op_im_t,
        Rows(src_slot, offsets=tgt_ptr),
        Rows(op_id, offsets=tgt_ptr),
        out_re,
        out_im,
    )


def apply_m2l_svd_csr_split_native_c(
    src_re: np.ndarray,
    src_im: np.ndarray,
    vh_re: np.ndarray,
    vh_im: np.ndarray,
    u_re_t: np.ndarray,
    u_im_t: np.ndarray,
    tgt_ptr: np.ndarray,
    src_slot: np.ndarray,
    op_id: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
) -> None:
    """Execute pre-split complex SVD CSR M2L with zero host buffer copies."""
    if out_re.shape[0] == 0 or len(src_slot) == 0:
        out_re.fill(0.0)
        out_im.fill(0.0)
        return
    dt = np.dtype(out_re.dtype)
    knl = _compiled_kernel("m2l_svd_complex", dt.name)
    knl(
        src_re,
        src_im,
        vh_re,
        vh_im,
        u_re_t,
        u_im_t,
        Rows(src_slot, offsets=tgt_ptr),
        Rows(op_id, offsets=tgt_ptr),
        out_re,
        out_im,
    )


def apply_gather_matvec_split_native_c(
    src_re: np.ndarray,
    src_im: np.ndarray,
    op_re_t: np.ndarray,
    op_im_t: np.ndarray,
    in_slots: np.ndarray,
    in_ops: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Execute pre-split complex gather-matvec with zero host buffer copies."""
    if not accumulate:
        out_re.fill(0.0)
        out_im.fill(0.0)
    if out_re.shape[0] == 0 or in_slots.shape[1] == 0:
        return
    dt = np.dtype(out_re.dtype)
    knl = _compiled_kernel("gather_complex", dt.name)
    knl(src_re, src_im, op_re_t, op_im_t, in_slots, in_ops, out_re, out_im)


__all__ = [
    "all_directional_native_c_schedules",
    "apply_gather_matvec_native_c",
    "apply_gather_matvec_split_native_c",
    "apply_m2l_csr_native_c",
    "apply_m2l_csr_split_native_c",
    "apply_m2l_svd_csr_native_c",
    "apply_m2l_svd_csr_split_native_c",
    "clear_directional_native_c_cache",
    "dir_gather_matvec_complex_kernel",
    "dir_gather_matvec_real_kernel",
    "dir_m2l_csr_complex_kernel",
    "dir_m2l_csr_real_kernel",
    "dir_m2l_svd_csr_complex_kernel",
    "dir_m2l_svd_csr_real_kernel",
    "native_c_available",
]
