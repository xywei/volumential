# SPDX-License-Identifier: MIT
"""Checked Native-C schedules and cached compiled kernels for DMK."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_kernel as _comp,
)
from volumential.dmk.fast_ops import _kernels as _fk
from volumential.dmk.ops import _kernels as _ops


def _alloc_buf(
    pool: HostScratchPool | None, slot: str, shape: tuple[int, ...], dtype: Any
) -> np.ndarray:
    return pool.get(slot, shape, dtype) if pool else np.empty(shape, dtype)
def _cpar(k: Any, loop_fn: Any) -> NativeCKernel:
    return _comp(k, lambda s: s.parallel(loop_fn(k)).with_host_isa())
def _dt_spec(base: Any, dts: dict[str, str], **extra: Any) -> Any:
    return base.specialize(**{k: np.dtype(v) for k, v in dts.items()}, **extra)
@lru_cache(maxsize=64)
def _sym_pw_knl(
    tag: str, dt: str, cplx: str | None, n_p: int, n_nh: int | None,
    n_full: int | None, flag: bool = False,
) -> NativeCKernel:
    f = bool(flag)
    kw: dict[str, Any] = {
        "n_p": n_p, "n_pe": (n_p + 1) // 2, "n_po": n_p // 2,
        **({"n_nh": n_nh} if n_nh is not None else {}),
        **({"n_full": n_full} if n_full is not None else {}),
    }
    if tag == "p2pw_real_half":
        k = _dt_spec(_fk.p2pw_sym_real_half_kernel, {"T_val": dt}, **kw)
        return _comp(
            k, lambda s: s.expand_reduction(k.out_re, over=k.m)
            .expand_reduction(k.out_im, over=k.m).parallel(k.b).simd(k.m)
            .with_host_isa())
    base, extra, use_c = {
        "p2pw_ax21": (_fk.p2pw_sym_ax21_fused_cpu_kernel, {}, False),
        "p2pw_ax0": (_fk.p2pw_sym_ax0_prefold_cpu_kernel, {}, True),
        "pw2p_ax0": (_fk.pw2p_sym_ax0_prefold_cpu_kernel, {}, True),
        "pw2p_ax12": (_fk.pw2p_sym_ax12_fused_cpu_kernel, {"accumulate": f}, False),
        "p2pw_planar": (_fk.p2pw_sym_planar_to_cplx_gpu_kernel if f
                        else _fk.p2pw_sym_planar_full_gpu_kernel, {}, f),
        "pw2p_full": (_fk.pw2p_sym_cplx_to_planar_gpu_kernel if f
                      else _fk.pw2p_sym_planar_full_gpu_kernel, {}, f),
        "pw2p_half_real": (_fk.pw2p_sym_half_real_kernel, {"accumulate": f}, False),
    }[tag]
    dts = {"T_val": dt, **({"T_cplx": cplx} if use_c and cplx else {})}
    return _cpar(_dt_spec(base, dts, **kw, **extra), lambda k: k.b)
@lru_cache(maxsize=16)
def _real_contract_knl(dt: str, is_last: bool) -> NativeCKernel:
    k = _dt_spec(_fk.dmk_real_contract_last_cpu_kernel if is_last
                 else _fk.dmk_real_contract_mid_cpu_kernel, {"T_val": dt})
    inner = k.out.m if is_last else k.out.r
    return _comp(k, lambda s: s.expand_reduction(k.out, over=inner)
                 .parallel(k.out.b).simd(inner).with_host_isa())
@lru_cache(maxsize=32)
def _octant_knl(
    tag: str, dt: str, flag1: bool = False, flag2: bool = False
) -> NativeCKernel:
    f1, f2 = bool(flag1), bool(flag2)
    tbl: dict[str, tuple[Any, dict[str, str], dict[str, Any], str]] = {
        "gather_oct": (_fk.dmk_gather_octants_3d_fp16_kernel if f1
                       else _fk.dmk_gather_octants_3d_kernel,
                       {} if f1 else {"T_val": dt}, {}, "b"),
        "scatter_oct": (_fk.dmk_scatter_octants_3d_fp16_kernel if f2
                        else _fk.dmk_scatter_octants_3d_kernel,
                        {} if f2 else {"T_val": dt}, {"accumulate": f1}, "idx"),
        "gather_leaves": ({
            (True, True): _fk.dmk_gather_octant_leaves_3d_fp16_kernel,
            (True, False): _fk.dmk_gather_octant_leaves_3d_fp16_unweighted_kernel,
            (False, True): _fk.dmk_gather_octant_leaves_3d_kernel,
            (False, False): _fk.dmk_gather_octant_leaves_3d_unweighted_kernel,
        }[(f2, f1)], {} if f2 else {"T_val": dt}, {}, "b"),
        "scatter_leaves": (
            _fk.dmk_scatter_octant_leaves_3d_kernel, {"T_val": dt}, {}, "idx"),
    }
    base, dts, ex, lp = tbl.get(
        tag, (_fk.scatter_pack_fp16_boxes_kernel, {}, {"accumulate": f1}, "i"))
    k = _dt_spec(base, dts, **ex) if (dts or ex) else base
    return _cpar(k, lambda k_: getattr(k_, lp))
@lru_cache(maxsize=32)
def _pw_colleague_knl(
    dim: int, src_dt: str, sym_dt: str, sh_dt: str, out_dt: str, accumulate: bool
) -> NativeCKernel:
    base = (_ops.pw_colleague_translate_2d_kernel if dim == 2
            else _ops.pw_colleague_translate_3d_kernel)
    k = _dt_spec(base, {"T_src": src_dt, "T_sym": sym_dt, "T_shift": sh_dt,
                        "T_out": out_dt}, accumulate=bool(accumulate))
    return _cpar(k, lambda k_: k_.out_pw.bt)
@lru_cache(maxsize=32)
def _pw_axis_shift_knl(
    src_dt: str, sh_dt: str, out_dt: str, sliced: bool
) -> NativeCKernel:
    base = _ops.pw_axis_shift_slice_kernel if sliced else _ops.pw_axis_shift_kernel
    k = _dt_spec(base, {"T_src": src_dt, "T_shift": sh_dt, "T_out": out_dt})
    return _cpar(k, lambda k_: k_.pw_out.b)
@lru_cache(maxsize=32)
def _pw_axis_shift_symbol_knl(
    src_dt: str, sym_dt: str, sh_dt: str, out_dt: str, accumulate: bool
) -> NativeCKernel:
    k = _dt_spec(
        _ops.pw_axis_shift_symbol_kernel,
        {"T_src": src_dt, "T_sym": sym_dt, "T_shift": sh_dt, "T_out": out_dt},
        accumulate=bool(accumulate))
    return _cpar(k, lambda k_: k_.pw_out.b)
@lru_cache(maxsize=32)
def _sog_self_fused_knl(
    dim: int, q: int, dt: str, accumulate: bool
) -> NativeCKernel:
    base = (_ops.box_dmk_sog_self_2d_fused_kernel if dim == 2
            else _ops.box_dmk_sog_self_3d_fused_kernel)
    ex = {"transposed_a0": False} if dim == 3 else {}
    return _cpar(
        _dt_spec(base, {"T_val": dt}, q_ord=q, accumulate=bool(accumulate), **ex),
        lambda k: k.bt)
@lru_cache(maxsize=32)
def _sog_sweep_knl(dt: str, mode: str, is_first: bool) -> NativeCKernel:
    base = {
        "dir": (_ops.box_dmk_sog_sweep_first_kernel,
                _ops.box_dmk_sog_sweep_mid_kernel),
        "self": (_ops.box_dmk_sog_self_sweep_first_kernel,
                 _ops.box_dmk_sog_self_sweep_mid_kernel),
        "csr": (_ops.box_dmk_csr_sog_axis_first_kernel,
                _ops.box_dmk_csr_sog_axis_mid_kernel),
    }[mode][0 if is_first else 1]
    k = _dt_spec(base, {"T_val": dt})
    out = k.x_out.p_idx if mode == "csr" else k.x_out.bt
    return _comp(k, lambda s: s.expand_reduction(k.x_out)
                 .interchange(out, k.x_out.m).parallel(out)
                 .simd(k.x_out.r).with_host_isa())
@lru_cache(maxsize=32)
def _sog_reduce_knl(dt: str, mode: str, accumulate: bool) -> NativeCKernel:
    base = {
        "dir": _ops.box_dmk_sog_reduce_kernel,
        "self": _ops.box_dmk_sog_self_reduce_kernel,
        "csr": _ops.box_dmk_csr_sog_reduce_kernel,
    }[mode]
    k = _dt_spec(base, {"T_val": dt}, accumulate=bool(accumulate))
    inner = k.x_out.ni if mode == "csr" else k.x_out.i
    return _comp(k, lambda s: s.expand_reduction(k.x_out, over=inner)
                 .parallel(k.x_out.bt).simd(inner).with_host_isa())
@lru_cache(maxsize=16)
def _laplacian_knl(dim: int, dt: str, add_self: bool) -> NativeCKernel:
    base = {
        (2, True): _ops.box_dmk_laplacian_2d_self_kernel,
        (2, False): _ops.box_dmk_laplacian_2d_step_kernel,
        (3, True): _ops.box_dmk_laplacian_3d_self_kernel,
        (3, False): _ops.box_dmk_laplacian_3d_step_kernel,
    }[(dim, bool(add_self))]
    return _cpar(_dt_spec(base, {"T_val": dt}), lambda k: k.lap_out.bt)
@lru_cache(maxsize=8)
def _scaled_add_knl(dt_str: str) -> NativeCKernel:
    k = _dt_spec(_ops.box_dmk_scaled_add_kernel, {"T_val": dt_str})
    return _comp(
        k, lambda s: s.parallel(k.u_out.bt).simd(k.u_out.ni).with_host_isa())
