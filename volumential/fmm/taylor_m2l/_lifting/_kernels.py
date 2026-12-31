# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false, reportGeneralTypeIssues=false
"""Formally verified real-polymorphic Loopty lifting kernels and schedules."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Arr, Const, DType, Fin, Real, Schedule, dims, kernel, scratch

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
)
from volumential._runtime.schedule import parallel_2d


n_boxes, n_exp, n_src_comp, n_out_comp = dims(
    "n_boxes n_exp n_src_comp n_out_comp"
)
T_val = DType("T_val", default=Real, kind="floating")
T_mat = DType("T_mat", default=Real, kind="floating")
T_out = DType("T_out", default=Real, kind="floating")


@kernel
def taylor_exp_lift_1ch_kernel(
    v_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    sym_re: Arr[Fin[n_exp], T_mat],
    sym_im: Arr[Fin[n_exp], T_mat],
    out_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    out_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply 1-channel complex plane-wave lifting symbol per exponential mode."""
    for b in out_re.dom:
        for mu in out_re.dom[b]:
            vr, vi = v_re[b, mu], v_im[b, mu]
            sr, si = sym_re[mu], sym_im[mu]
            rr, ri = sr * vr - si * vi, sr * vi + si * vr
            if accumulate:
                out_re[b, mu] += rr
                out_im[b, mu] += ri
            else:
                out_re[b, mu], out_im[b, mu] = rr, ri


@kernel
def taylor_exp_lift_2ch_kernel(
    v0_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v0_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v1_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v1_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    s00_re: Arr[Fin[n_exp], T_mat],
    s00_im: Arr[Fin[n_exp], T_mat],
    s01_re: Arr[Fin[n_exp], T_mat],
    s01_im: Arr[Fin[n_exp], T_mat],
    s11_re: Arr[Fin[n_exp], T_mat],
    s11_im: Arr[Fin[n_exp], T_mat],
    o0_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o0_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o1_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o1_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply 2-channel upper-triangular complex Biharmonic lifting symbol."""
    for b in o0_re.dom:
        for mu in o0_re.dom[b]:
            a0r, a0i = v0_re[b, mu], v0_im[b, mu]
            a1r, a1i = v1_re[b, mu], v1_im[b, mu]
            m00r, m00i = s00_re[mu], s00_im[mu]
            m01r, m01i = s01_re[mu], s01_im[mu]
            m11r, m11i = s11_re[mu], s11_im[mu]
            r0r = (m00r * a0r - m00i * a0i) + (m01r * a1r - m01i * a1i)
            r0i = (m00r * a0i + m00i * a0r) + (m01r * a1i + m01i * a1r)
            r1r, r1i = m11r * a1r - m11i * a1i, m11r * a1i + m11i * a1r
            if accumulate:
                o0_re[b, mu] += r0r
                o0_im[b, mu] += r0i
                o1_re[b, mu] += r1r
                o1_im[b, mu] += r1i
            else:
                o0_re[b, mu], o0_im[b, mu] = r0r, r0i
                o1_re[b, mu], o1_im[b, mu] = r1r, r1i


@kernel
def taylor_exp_lift_1ch_vec_kernel(
    v_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    sym_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    sym_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    out_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    out_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
):
    """Contract multi-component 1-channel plane waves across shared E2E modes."""
    for i in out_re.dom:
        for b in out_re.dom[i]:
            for mu in out_re.dom[i, b]:
                acc = scratch(Fin[2], dtype=T_out)
                acc[0], acc[1] = 0.0, 0.0
                for j in v_re.dom:
                    vr, vi = v_re[j, b, mu], v_im[j, b, mu]
                    sr, si = sym_re[i, j, mu], sym_im[i, j, mu]
                    acc[0] += sr * vr - si * vi
                    acc[1] += sr * vi + si * vr
                out_re[i, b, mu], out_im[i, b, mu] = acc[0], acc[1]


@kernel
def taylor_exp_lift_2ch_vec_kernel(
    v0_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v0_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v1_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v1_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    s00_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s00_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s01_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s01_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s11_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s11_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    o0_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o0_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o1_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o1_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
):
    """Contract multi-component 2-channel Biharmonic plane waves across E2E."""
    for i in o0_re.dom:
        for b in o0_re.dom[i]:
            for mu in o0_re.dom[i, b]:
                acc = scratch(Fin[4], dtype=T_out)
                acc[0], acc[1], acc[2], acc[3] = 0.0, 0.0, 0.0, 0.0
                for j in v0_re.dom:
                    a0r, a0i = v0_re[j, b, mu], v0_im[j, b, mu]
                    a1r, a1i = v1_re[j, b, mu], v1_im[j, b, mu]
                    m00r, m00i = s00_re[i, j, mu], s00_im[i, j, mu]
                    m01r, m01i = s01_re[i, j, mu], s01_im[i, j, mu]
                    m11r, m11i = s11_re[i, j, mu], s11_im[i, j, mu]
                    acc[0] += (m00r * a0r - m00i * a0i) + (m01r * a1r - m01i * a1i)
                    acc[1] += (m00r * a0i + m00i * a0r) + (m01r * a1i + m01i * a1r)
                    acc[2] += m11r * a1r - m11i * a1i
                    acc[3] += m11r * a1i + m11i * a1r
                o0_re[i, b, mu], o0_im[i, b, mu] = acc[0], acc[1]
                o1_re[i, b, mu], o1_im[i, b, mu] = acc[2], acc[3]


def _make_lift_sched(kern: Any, *, vec: bool = False) -> Any:
    @lru_cache(maxsize=64)
    def _v(tk: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
        eg = kern.loops.i if tk == "gpu" else None
        return parallel_2d(kern, kern.loops.b, kern.loops.mu, tk, wg, owg,
                           extra_group_loop=eg)

    @lru_cache(maxsize=64)
    def _s(tk: str = "auto", wg: int = 1, owg: int = 1, *,
           accumulate: bool = False) -> Schedule:
        s = parallel_2d(kern, kern.loops.b, kern.loops.mu, tk, wg, owg)
        return s.specialize(accumulate=bool(accumulate))

    fn: Any = _v if vec else _s
    fn.__doc__ = f"Return checked OpenCL schedule for ``{kern.term.name}``."
    return fn


taylor_exp_lift_1ch_schedule = _make_lift_sched(taylor_exp_lift_1ch_kernel)
taylor_exp_lift_2ch_schedule = _make_lift_sched(taylor_exp_lift_2ch_kernel)
taylor_exp_lift_1ch_vec_schedule = _make_lift_sched(
    taylor_exp_lift_1ch_vec_kernel, vec=True
)
taylor_exp_lift_2ch_vec_schedule = _make_lift_sched(
    taylor_exp_lift_2ch_vec_kernel, vec=True
)


def _acc_sched(base_fn: Any) -> Any:
    @lru_cache(maxsize=64)
    def _fn(tk: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
        return base_fn(tk, wg, owg, accumulate=True)

    return _fn


_lift_1ch_acc_sched = _acc_sched(taylor_exp_lift_1ch_schedule)
_lift_2ch_acc_sched = _acc_sched(taylor_exp_lift_2ch_schedule)
_LIFT_SPECS = (
    (taylor_exp_lift_1ch_kernel, False), (taylor_exp_lift_2ch_kernel, False),
    (taylor_exp_lift_1ch_vec_kernel, True), (taylor_exp_lift_2ch_vec_kernel, True),
)


def _build_lift_c_sched(
    kern: Any, dt: np.dtype[Any], *, vec: bool = False
) -> Schedule:
    kw: dict[str, Any] = {"T_val": dt, "T_mat": dt, "T_out": dt}
    if not vec:
        kw["accumulate"] = False
    k = kern.specialize(**kw)
    s = Schedule(k, target="c")
    s = s.interchange(k.b, k.i) if vec else s
    return s.parallel(k.b).simd(k.mu).with_host_isa()


def _make_c_knl(kern: Any, *, vec: bool = False) -> Any:
    @lru_cache(maxsize=8)
    def _fn(dt_str: str) -> NativeCKernel:
        s = _build_lift_c_sched(kern, np.dtype(dt_str), vec=vec)
        return compile_native_c_schedule(s)

    return _fn


(_lift_1ch_c_knl, _lift_2ch_c_knl, _lift_1ch_vec_c_knl, _lift_2ch_vec_c_knl) = (
    _make_c_knl(k, vec=v) for k, v in _LIFT_SPECS
)


def all_lifting_native_c_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return all checked Native-C lifting schedules for formal verification."""
    dt = np.dtype(dtype)
    return tuple(_build_lift_c_sched(k, dt, vec=v) for k, v in _LIFT_SPECS)


def clear_lifting_native_c_cache() -> None:
    """Release cached compiled Native-C lifting kernels."""
    for fn in (_lift_1ch_c_knl, _lift_2ch_c_knl, _lift_1ch_vec_c_knl,
               _lift_2ch_vec_c_knl):
        fn.cache_clear()
