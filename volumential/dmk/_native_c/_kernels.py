# SPDX-License-Identifier: MIT
"""Checked Native-C schedules and cached compiled kernels for DMK."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.dmk.fast_ops import (
    dmk_gather_octant_leaves_3d_fp16_kernel,
    dmk_gather_octant_leaves_3d_fp16_unweighted_kernel,
    dmk_gather_octant_leaves_3d_kernel,
    dmk_gather_octant_leaves_3d_unweighted_kernel,
    dmk_gather_octants_3d_fp16_kernel,
    dmk_gather_octants_3d_kernel,
    dmk_real_contract_last_cpu_kernel,
    dmk_real_contract_mid_cpu_kernel,
    dmk_scatter_octant_leaves_3d_kernel,
    dmk_scatter_octants_3d_fp16_kernel,
    dmk_scatter_octants_3d_kernel,
    p2pw_sym_ax0_prefold_cpu_kernel,
    p2pw_sym_ax21_fused_cpu_kernel,
    p2pw_sym_planar_full_gpu_kernel,
    p2pw_sym_planar_to_cplx_gpu_kernel,
    p2pw_sym_real_half_kernel,
    pw2p_sym_ax0_prefold_cpu_kernel,
    pw2p_sym_ax12_fused_cpu_kernel,
    pw2p_sym_cplx_to_planar_gpu_kernel,
    pw2p_sym_half_real_kernel,
    pw2p_sym_planar_full_gpu_kernel,
    scatter_pack_fp16_boxes_kernel,
)
from volumential.dmk.ops import (
    box_dmk_csr_sog_axis_first_kernel,
    box_dmk_csr_sog_axis_mid_kernel,
    box_dmk_csr_sog_reduce_kernel,
    box_dmk_laplacian_2d_self_kernel,
    box_dmk_laplacian_2d_step_kernel,
    box_dmk_laplacian_3d_self_kernel,
    box_dmk_laplacian_3d_step_kernel,
    box_dmk_scaled_add_kernel,
    box_dmk_sog_reduce_kernel,
    box_dmk_sog_self_2d_fused_kernel,
    box_dmk_sog_self_3d_fused_kernel,
    box_dmk_sog_self_reduce_kernel,
    box_dmk_sog_self_sweep_first_kernel,
    box_dmk_sog_self_sweep_mid_kernel,
    box_dmk_sog_sweep_first_kernel,
    box_dmk_sog_sweep_mid_kernel,
    pw_axis_shift_kernel,
    pw_axis_shift_slice_kernel,
    pw_axis_shift_symbol_kernel,
    pw_colleague_translate_2d_kernel,
    pw_colleague_translate_3d_kernel,
)


def _to_host_opt(queue: Any, arr: Any) -> np.ndarray | None:
    """Download *arr* to a C-contiguous host ndarray, or return ``None``."""
    if arr is None:
        return None
    return np.ascontiguousarray(to_host(queue, arr))


def _to_host_tuple(
    queue: Any, items: Sequence[Any] | None
) -> tuple[np.ndarray, ...] | None:
    """Download a sequence of device arrays to a tuple of contiguous host arrays."""
    if items is None:
        return None
    return tuple(np.ascontiguousarray(to_host(queue, x)) for x in items)


def _to_host_opt_tuple(
    queue: Any, items: Sequence[Any | None]
) -> tuple[np.ndarray | None, ...]:
    """Download optional device arrays to a tuple of optional host arrays."""
    return tuple(_to_host_opt(queue, x) for x in items)


@lru_cache(maxsize=64)
def _sym_p2pw_ax21_knl(
    dt_str: str, n_p: int, n_nh: int, n_full: int
) -> NativeCKernel:
    n_po, n_pe = n_p // 2, (n_p + 1) // 2
    k = p2pw_sym_ax21_fused_cpu_kernel.specialize(
        T_val=np.dtype(dt_str),
        n_p=n_p,
        n_pe=n_pe,
        n_po=n_po,
        n_nh=n_nh,
        n_full=n_full,
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=64)
def _sym_p2pw_ax0_knl(
    dt_str: str, cplx_dt_str: str, n_p: int, n_nh: int, n_full: int
) -> NativeCKernel:
    n_po, n_pe = n_p // 2, (n_p + 1) // 2
    k = p2pw_sym_ax0_prefold_cpu_kernel.specialize(
        T_val=np.dtype(dt_str),
        T_cplx=np.dtype(cplx_dt_str),
        n_p=n_p,
        n_pe=n_pe,
        n_po=n_po,
        n_nh=n_nh,
        n_full=n_full,
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=64)
def _sym_pw2p_ax0_knl(
    dt_str: str, cplx_dt_str: str, n_p: int, n_nh: int, n_full: int
) -> NativeCKernel:
    n_po, n_pe = n_p // 2, (n_p + 1) // 2
    k = pw2p_sym_ax0_prefold_cpu_kernel.specialize(
        T_val=np.dtype(dt_str),
        T_cplx=np.dtype(cplx_dt_str),
        n_p=n_p,
        n_pe=n_pe,
        n_po=n_po,
        n_nh=n_nh,
        n_full=n_full,
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=64)
def _sym_pw2p_ax12_knl(
    dt_str: str, n_p: int, n_nh: int, n_full: int, accumulate: bool
) -> NativeCKernel:
    n_po, n_pe = n_p // 2, (n_p + 1) // 2
    k = pw2p_sym_ax12_fused_cpu_kernel.specialize(
        T_val=np.dtype(dt_str),
        n_p=n_p,
        n_pe=n_pe,
        n_po=n_po,
        n_nh=n_nh,
        n_full=n_full,
        accumulate=bool(accumulate),
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=32)
def _sym_p2pw_real_half_knl(dt_str: str, n_p: int) -> NativeCKernel:
    n_po, n_pe = n_p // 2, (n_p + 1) // 2
    k = p2pw_sym_real_half_kernel.specialize(
        T_val=np.dtype(dt_str), n_p=n_p, n_pe=n_pe, n_po=n_po
    )
    return compile_native_c_kernel(
        k,
        lambda s: (
            s.expand_reduction(k.out_re, over=k.m)
            .expand_reduction(k.out_im, over=k.m)
            .parallel(k.b)
            .simd(k.m)
            .with_host_isa()
        ),
    )


@lru_cache(maxsize=32)
def _sym_p2pw_planar_knl(
    dt_str: str, cplx_dt_str: str, n_p: int, n_nh: int, n_full: int, to_cplx: bool
) -> NativeCKernel:
    n_po, n_pe = n_p // 2, (n_p + 1) // 2
    if to_cplx:
        k = p2pw_sym_planar_to_cplx_gpu_kernel.specialize(
            T_val=np.dtype(dt_str),
            T_cplx=np.dtype(cplx_dt_str),
            n_p=n_p,
            n_pe=n_pe,
            n_po=n_po,
            n_nh=n_nh,
            n_full=n_full,
        )
    else:
        k = p2pw_sym_planar_full_gpu_kernel.specialize(
            T_val=np.dtype(dt_str),
            n_p=n_p,
            n_pe=n_pe,
            n_po=n_po,
            n_nh=n_nh,
            n_full=n_full,
        )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=32)
def _sym_pw2p_full_knl(
    dt_str: str, cplx_dt_str: str, n_p: int, n_nh: int, n_full: int, from_cplx: bool
) -> NativeCKernel:
    n_po, n_pe = n_p // 2, (n_p + 1) // 2
    if from_cplx:
        k = pw2p_sym_cplx_to_planar_gpu_kernel.specialize(
            T_val=np.dtype(dt_str),
            T_cplx=np.dtype(cplx_dt_str),
            n_p=n_p,
            n_pe=n_pe,
            n_po=n_po,
            n_nh=n_nh,
            n_full=n_full,
        )
    else:
        k = pw2p_sym_planar_full_gpu_kernel.specialize(
            T_val=np.dtype(dt_str),
            n_p=n_p,
            n_pe=n_pe,
            n_po=n_po,
            n_nh=n_nh,
            n_full=n_full,
        )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=32)
def _sym_pw2p_half_real_knl(
    dt_str: str, n_p: int, accumulate: bool
) -> NativeCKernel:
    n_po, n_pe = n_p // 2, (n_p + 1) // 2
    k = pw2p_sym_half_real_kernel.specialize(
        T_val=np.dtype(dt_str),
        n_p=n_p,
        n_pe=n_pe,
        n_po=n_po,
        accumulate=bool(accumulate),
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=16)
def _real_contract_mid_knl(dt_str: str) -> NativeCKernel:
    k = dmk_real_contract_mid_cpu_kernel.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k,
        lambda s: (
            s.expand_reduction(k.out, over=k.out.r)
            .parallel(k.out.b)
            .simd(k.out.r)
            .with_host_isa()
        ),
    )


@lru_cache(maxsize=16)
def _real_contract_last_knl(dt_str: str) -> NativeCKernel:
    k = dmk_real_contract_last_cpu_kernel.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k,
        lambda s: (
            s.expand_reduction(k.out, over=k.out.m)
            .parallel(k.out.b)
            .simd(k.out.m)
            .with_host_isa()
        ),
    )


@lru_cache(maxsize=16)
def _gather_octants_knl(dt_str: str, fp16: bool) -> NativeCKernel:
    if fp16:
        k = dmk_gather_octants_3d_fp16_kernel
    else:
        k = dmk_gather_octants_3d_kernel.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=16)
def _scatter_octants_knl(dt_str: str, accumulate: bool, fp16: bool) -> NativeCKernel:
    if fp16:
        k = dmk_scatter_octants_3d_fp16_kernel.specialize(
            accumulate=bool(accumulate)
        )
    else:
        k = dmk_scatter_octants_3d_kernel.specialize(
            T_val=np.dtype(dt_str), accumulate=bool(accumulate)
        )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.idx).with_host_isa()
    )


@lru_cache(maxsize=32)
def _gather_octant_leaves_knl(
    dt_str: str, weighted: bool, fp16: bool
) -> NativeCKernel:
    if fp16:
        k = (
            dmk_gather_octant_leaves_3d_fp16_kernel
            if weighted
            else dmk_gather_octant_leaves_3d_fp16_unweighted_kernel
        )
    else:
        base = (
            dmk_gather_octant_leaves_3d_kernel
            if weighted
            else dmk_gather_octant_leaves_3d_unweighted_kernel
        )
        k = base.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.b).with_host_isa()
    )


@lru_cache(maxsize=16)
def _scatter_octant_leaves_knl(dt_str: str) -> NativeCKernel:
    k = dmk_scatter_octant_leaves_3d_kernel.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.idx).with_host_isa()
    )


@lru_cache(maxsize=8)
def _scatter_pack_fp16_knl(accumulate: bool) -> NativeCKernel:
    k = scatter_pack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.i).with_host_isa()
    )


@lru_cache(maxsize=32)
def _pw_colleague_knl(
    dim: int,
    src_dt: str,
    sym_dt: str,
    sh_dt: str,
    out_dt: str,
    accumulate: bool,
) -> NativeCKernel:
    base = (
        pw_colleague_translate_2d_kernel
        if dim == 2
        else pw_colleague_translate_3d_kernel
    )
    k = base.specialize(
        T_src=np.dtype(src_dt),
        T_sym=np.dtype(sym_dt),
        T_shift=np.dtype(sh_dt),
        T_out=np.dtype(out_dt),
        accumulate=bool(accumulate),
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.out_pw.bt).with_host_isa()
    )


@lru_cache(maxsize=32)
def _pw_axis_shift_knl(
    src_dt: str, sh_dt: str, out_dt: str, sliced: bool
) -> NativeCKernel:
    base = pw_axis_shift_slice_kernel if sliced else pw_axis_shift_kernel
    k = base.specialize(
        T_src=np.dtype(src_dt), T_shift=np.dtype(sh_dt), T_out=np.dtype(out_dt)
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.pw_out.b).with_host_isa()
    )


@lru_cache(maxsize=32)
def _pw_axis_shift_symbol_knl(
    src_dt: str, sym_dt: str, sh_dt: str, out_dt: str, accumulate: bool
) -> NativeCKernel:
    k = pw_axis_shift_symbol_kernel.specialize(
        T_src=np.dtype(src_dt),
        T_sym=np.dtype(sym_dt),
        T_shift=np.dtype(sh_dt),
        T_out=np.dtype(out_dt),
        accumulate=bool(accumulate),
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.pw_out.b).with_host_isa()
    )


@lru_cache(maxsize=32)
def _sog_self_fused_knl(
    dim: int, q: int, dt_str: str, accumulate: bool
) -> NativeCKernel:
    if dim == 2:
        k = box_dmk_sog_self_2d_fused_kernel.specialize(
            T_val=np.dtype(dt_str), q_ord=q, accumulate=bool(accumulate)
        )
    else:
        k = box_dmk_sog_self_3d_fused_kernel.specialize(
            T_val=np.dtype(dt_str),
            q_ord=q,
            accumulate=bool(accumulate),
            transposed_a0=False,
        )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.bt).with_host_isa()
    )


@lru_cache(maxsize=32)
def _sog_sweep_knl(dt_str: str, is_dir: bool, is_first: bool) -> NativeCKernel:
    if is_dir:
        base = (
            box_dmk_sog_sweep_first_kernel
            if is_first
            else box_dmk_sog_sweep_mid_kernel
        )
    else:
        base = (
            box_dmk_sog_self_sweep_first_kernel
            if is_first
            else box_dmk_sog_self_sweep_mid_kernel
        )
    k = base.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k,
        lambda s: (
            s.expand_reduction(k.x_out)
            .interchange(k.x_out.m, k.x_out.bt)
            .parallel(k.x_out.bt)
            .simd(k.x_out.r)
            .with_host_isa()
        ),
    )


@lru_cache(maxsize=32)
def _sog_reduce_knl(dt_str: str, is_dir: bool, accumulate: bool) -> NativeCKernel:
    base = box_dmk_sog_reduce_kernel if is_dir else box_dmk_sog_self_reduce_kernel
    k = base.specialize(T_val=np.dtype(dt_str), accumulate=bool(accumulate))
    return compile_native_c_kernel(
        k,
        lambda s: (
            s.expand_reduction(k.x_out, over=k.x_out.i)
            .parallel(k.x_out.bt)
            .simd(k.x_out.i)
            .with_host_isa()
        ),
    )


@lru_cache(maxsize=16)
def _csr_sog_axis_knl(dt_str: str, is_first: bool) -> NativeCKernel:
    base = (
        box_dmk_csr_sog_axis_first_kernel
        if is_first
        else box_dmk_csr_sog_axis_mid_kernel
    )
    k = base.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k,
        lambda s: (
            s.expand_reduction(k.x_out)
            .interchange(k.x_out.m, k.x_out.p_idx)
            .parallel(k.x_out.p_idx)
            .simd(k.x_out.r)
            .with_host_isa()
        ),
    )


@lru_cache(maxsize=16)
def _csr_sog_reduce_knl(dt_str: str, accumulate: bool) -> NativeCKernel:
    k = box_dmk_csr_sog_reduce_kernel.specialize(
        T_val=np.dtype(dt_str), accumulate=bool(accumulate)
    )
    return compile_native_c_kernel(
        k,
        lambda s: (
            s.expand_reduction(k.x_out, over=k.x_out.ni)
            .parallel(k.x_out.bt)
            .simd(k.x_out.ni)
            .with_host_isa()
        ),
    )


@lru_cache(maxsize=16)
def _laplacian_knl(dim: int, dt_str: str, add_self: bool) -> NativeCKernel:
    if dim == 2:
        base = (
            box_dmk_laplacian_2d_self_kernel
            if add_self
            else box_dmk_laplacian_2d_step_kernel
        )
    else:
        base = (
            box_dmk_laplacian_3d_self_kernel
            if add_self
            else box_dmk_laplacian_3d_step_kernel
        )
    k = base.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.lap_out.bt).with_host_isa()
    )


@lru_cache(maxsize=8)
def _scaled_add_knl(dt_str: str) -> NativeCKernel:
    k = box_dmk_scaled_add_kernel.specialize(T_val=np.dtype(dt_str))
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.u_out.bt).simd(k.u_out.ni).with_host_isa()
    )


def _alloc_buf(
    pool: HostScratchPool | None,
    slot: str,
    shape: tuple[int, ...],
    dtype: Any,
) -> np.ndarray:
    """Allocate a scratch buffer from *pool* when provided, else ``np.empty``."""
    if pool is not None:
        return pool.get(slot, shape, dtype)
    return np.empty(shape, dtype=dtype)
