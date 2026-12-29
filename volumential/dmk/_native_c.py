# SPDX-License-Identifier: MIT
"""Loopty Native-C AVX-512 CPU execution engine for :mod:`volumential.dmk`.

Compiles and runs DMK's verified :mod:`loopty` ``@kernel`` definitions
directly on host NumPy arrays via :mod:`volumential._runtime.native_c_backend`
(zero PyOpenCL launches, zero ``cl_mem`` copies, OpenMP + AVX-512 SIMD).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows


if TYPE_CHECKING:
    import pyopencl.array as cla

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_kernel,
    gather_boxes_native_c,
    gather_channels_1d_native_c,
    gather_leaf_particles_native_c,
    gather_unpack_fp16_boxes_native_c,
    per_box_rescale_native_c,
    per_box_unscale_native_c,
    scatter_add_leaf_particles_native_c,
    scatter_boxes_native_c,
    tensor_contract_nd_native_c,
    zero_array_native_c,
)
from volumential._runtime.precision import (
    PrecisionReport,
    PrecisionTrace,
    resolve_precision,
)
from volumential.dmk.fast_ops import (
    _CPU_SYM_PW_SCRATCH_CAP,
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
    _CPU_FUSED_SOG_SELF_CAP,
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
    split_neighbor_sentinels,
)


# {{{ Checked Native-C schedules & cached compiled kernels for DMK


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


# }}}


# {{{ Host NumPy Native-C DMK operator wrappers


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


def dmk_sym_proxy2pw_3d_native_c(
    src_proxy: np.ndarray,
    c_fwd: np.ndarray,
    s_fwd: np.ndarray,
    c_fwd_t: np.ndarray,
    s_fwd_t: np.ndarray,
    *,
    pw_shape: tuple[int, int, int],
    out_pw: np.ndarray | None = None,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate 3D real -> complex symmetric Proxy2PW in Native-C AVX-512."""
    n_b, n_ch = int(src_proxy.shape[0]), int(src_proxy.shape[1])
    n_p = int(src_proxy.shape[2])
    n_full, _, n_nh = pw_shape
    batch_total = n_b * n_ch
    real_dt = np.dtype(src_proxy.dtype)
    cplx_dt = np.dtype(
        np.complex64 if real_dt == np.dtype(np.float32) else np.complex128
    )
    out_arr = (
        out_pw
        if out_pw is not None
        else _alloc_buf(
            pool, "p2pw_out", (n_b, n_ch, n_full, n_full, n_nh), cplx_dt
        )
    )
    if batch_total == 0:
        return out_arr

    scratch_bytes = (4 * n_p * n_nh + 4 * n_nh) * real_dt.itemsize
    if scratch_bytes <= _CPU_SYM_PW_SCRATCH_CAP:
        t2_re = _alloc_buf(
            pool, "sym_t2_re", (batch_total, n_p, n_full, n_nh), real_dt
        )
        t2_im = _alloc_buf(
            pool, "sym_t2_im", (batch_total, n_p, n_full, n_nh), real_dt
        )
        _sym_p2pw_ax21_knl(real_dt.str, n_p, n_nh, n_full)(
            x=src_proxy.reshape(batch_total, n_p, n_p, n_p),
            c_mat_t=c_fwd_t,
            s_mat_t=s_fwd_t,
            c_mat=c_fwd,
            s_mat=s_fwd,
            out_re=t2_re,
            out_im=t2_im,
        )
        _sym_p2pw_ax0_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full)(
            in_re=t2_re,
            in_im=t2_im,
            c_mat=c_fwd,
            s_mat=s_fwd,
            out_cplx=out_arr.reshape(batch_total, n_full, n_full, n_nh),
        )
        return out_arr

    t1_re = _alloc_buf(pool, "sym_t1_re", (batch_total, n_p * n_p, n_nh), real_dt)
    t1_im = _alloc_buf(pool, "sym_t1_im", (batch_total, n_p * n_p, n_nh), real_dt)
    _sym_p2pw_real_half_knl(real_dt.str, n_p)(
        x=src_proxy.reshape(batch_total, n_p * n_p, n_p),
        c_mat_t=c_fwd_t,
        s_mat_t=s_fwd_t,
        out_re=t1_re,
        out_im=t1_im,
    )
    t2_re = _alloc_buf(pool, "sym_t2_re", (batch_total, n_p, n_full, n_nh), real_dt)
    t2_im = _alloc_buf(pool, "sym_t2_im", (batch_total, n_p, n_full, n_nh), real_dt)
    _sym_p2pw_planar_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full, False)(
        in_re=t1_re.reshape(batch_total, n_p, n_p, n_nh),
        in_im=t1_im.reshape(batch_total, n_p, n_p, n_nh),
        c_mat=c_fwd,
        s_mat=s_fwd,
        out_re=t2_re,
        out_im=t2_im,
    )
    _sym_p2pw_planar_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full, True)(
        in_re=t2_re.reshape(batch_total, 1, n_p, n_full * n_nh),
        in_im=t2_im.reshape(batch_total, 1, n_p, n_full * n_nh),
        c_mat=c_fwd,
        s_mat=s_fwd,
        out_cplx=out_arr.reshape(batch_total, 1, n_full, n_full * n_nh),
    )
    return out_arr


def dmk_sym_pw2proxy_3d_native_c(
    loc_pw: np.ndarray,
    c_inv_t: np.ndarray,
    s_inv_t: np.ndarray,
    c_half: np.ndarray,
    s_half: np.ndarray,
    *,
    n_proxy: int,
    out: np.ndarray | None = None,
    accumulate: bool = False,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate 3D complex -> real symmetric PW2Proxy in Native-C AVX-512."""
    n_b, n_ch = int(loc_pw.shape[0]), int(loc_pw.shape[1])
    n_full = int(loc_pw.shape[2])
    n_nh = int(loc_pw.shape[4])
    n_p = int(n_proxy)
    batch_total = n_b * n_ch
    real_dt = np.dtype(c_inv_t.dtype)
    cplx_dt = np.dtype(loc_pw.dtype)

    if out is None:
        if accumulate:
            raise ValueError("accumulate=True requires out")
        out_arr = _alloc_buf(
            pool, "pw2p_out", (n_b, n_ch, n_p, n_p, n_p), real_dt
        )
    else:
        out_arr = out
    if batch_total == 0:
        return out_arr

    scratch_bytes = (4 * n_nh * n_nh + 2 * n_p * n_nh) * real_dt.itemsize
    if scratch_bytes <= _CPU_SYM_PW_SCRATCH_CAP:
        t1_re = _alloc_buf(
            pool, "sym_t2_re", (batch_total, n_p, n_full, n_nh), real_dt
        )
        t1_im = _alloc_buf(
            pool, "sym_t2_im", (batch_total, n_p, n_full, n_nh), real_dt
        )
        _sym_pw2p_ax0_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full)(
            in_cplx=loc_pw.reshape(batch_total, n_full, n_full, n_nh),
            c_inv_t=c_inv_t,
            s_inv_t=s_inv_t,
            out_re=t1_re,
            out_im=t1_im,
        )
        _sym_pw2p_ax12_knl(real_dt.str, n_p, n_nh, n_full, bool(accumulate))(
            in_re=t1_re,
            in_im=t1_im,
            c_inv_t=c_inv_t,
            s_inv_t=s_inv_t,
            c_half=c_half,
            s_half=s_half,
            out_real=out_arr.reshape(batch_total, n_p, n_p, n_p),
        )
        return out_arr

    t1_re = _alloc_buf(
        pool, "sym_t2_re", (batch_total, 1, n_p, n_full * n_nh), real_dt
    )
    t1_im = _alloc_buf(
        pool, "sym_t2_im", (batch_total, 1, n_p, n_full * n_nh), real_dt
    )
    _sym_pw2p_full_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full, True)(
        in_cplx=loc_pw.reshape(batch_total, 1, n_full, n_full * n_nh),
        c_inv_t=c_inv_t,
        s_inv_t=s_inv_t,
        out_re=t1_re,
        out_im=t1_im,
    )
    t2_re = _alloc_buf(pool, "sym_t1_re", (batch_total, n_p, n_p, n_nh), real_dt)
    t2_im = _alloc_buf(pool, "sym_t1_im", (batch_total, n_p, n_p, n_nh), real_dt)
    _sym_pw2p_full_knl(real_dt.str, cplx_dt.str, n_p, n_nh, n_full, False)(
        in_re=t1_re.reshape(batch_total, n_p, n_full, n_nh),
        in_im=t1_im.reshape(batch_total, n_p, n_full, n_nh),
        c_inv_t=c_inv_t,
        s_inv_t=s_inv_t,
        out_re=t2_re,
        out_im=t2_im,
    )
    _sym_pw2p_half_real_knl(real_dt.str, n_p, bool(accumulate))(
        in_re=t2_re.reshape(batch_total, n_p * n_p, n_nh),
        in_im=t2_im.reshape(batch_total, n_p * n_p, n_nh),
        c_half=c_half,
        s_half=s_half,
        out_real=out_arr.reshape(batch_total, n_p * n_p, n_p),
    )
    return out_arr


def dmk_real_contract_axis_native_c(
    x: np.ndarray,
    mat: np.ndarray,
    mat_t: np.ndarray | None,
    n_batch: int,
    outer_per_batch: int,
    n_in_val: int,
    n_out_val: int,
    inner_val: int,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized Native-C batched real 1D contraction for 3D octant transfers."""
    dt = np.dtype(x.dtype)
    out_arr = (
        out
        if out is not None
        else np.empty(
            (n_batch, outer_per_batch, n_out_val, inner_val)
            if inner_val > 1
            else (n_batch, outer_per_batch, n_out_val),
            dtype=dt,
        )
    )
    if out_arr.size == 0:
        return out_arr
    total_outer = n_batch * outer_per_batch
    if inner_val == 1 and mat_t is not None:
        _real_contract_last_knl(dt.str)(
            x=x.reshape(total_outer, 1, n_in_val),
            mat_t=mat_t,
            out=out_arr.reshape(total_outer, 1, n_out_val),
        )
    else:
        _real_contract_mid_knl(dt.str)(
            x=x.reshape(total_outer, 1, n_in_val, inner_val),
            mat=mat,
            out=out_arr.reshape(total_outer, 1, n_out_val, inner_val),
        )
    return out_arr


def pw_colleague_translate_native_c(
    src_pw: np.ndarray,
    symbol: np.ndarray,
    shifts_1d: Sequence[np.ndarray],
    csr_starts: np.ndarray,
    pair_sbox: np.ndarray,
    pair_sids_1d: Sequence[np.ndarray],
    *,
    out_pw: np.ndarray | None = None,
    accumulate: bool = False,
) -> np.ndarray:
    """Evaluate CSR diagonal plane-wave colleague translation in Native-C."""
    dim = len(shifts_1d)
    n_tgt_boxes = int(csr_starts.size) - 1
    n_out_val = int(symbol.shape[0])
    pw_shape = tuple(int(s) for s in src_pw.shape[2:])
    out_dt = np.result_type(src_pw.dtype, symbol.dtype, shifts_1d[0].dtype)
    out_arr = (
        out_pw
        if out_pw is not None
        else np.empty((n_tgt_boxes, n_out_val, *pw_shape), dtype=out_dt)
    )
    if n_tgt_boxes == 0 or out_arr.size == 0:
        return out_arr
    if pair_sbox.size == 0:
        if not accumulate:
            out_arr.fill(0)
        return out_arr

    knl = _pw_colleague_knl(
        dim,
        np.dtype(src_pw.dtype).str,
        np.dtype(symbol.dtype).str,
        np.dtype(shifts_1d[0].dtype).str,
        np.dtype(out_arr.dtype).str,
        bool(accumulate),
    )
    kw: dict[str, Any] = {
        "src_pw": src_pw,
        "symbol": symbol,
        "pair_sbox": Rows(pair_sbox, offsets=csr_starts),
        "out_pw": out_arr,
        **{f"shift{a}": shifts_1d[a] for a in range(dim)},
        **{
            f"pair_sid{a}": Rows(pair_sids_1d[a], offsets=csr_starts)
            for a in range(dim)
        },
    }
    knl(**kw)
    return out_arr


def pw_directional_colleague_translate_native_c(
    src_pw: np.ndarray,
    symbol: np.ndarray,
    shifts_minus: Sequence[np.ndarray],
    shifts_plus: Sequence[np.ndarray],
    nbr_minus: Sequence[np.ndarray],
    nbr_plus: Sequence[np.ndarray],
    *,
    has_minus: Sequence[np.ndarray],
    has_plus: Sequence[np.ndarray],
    inner_slice: tuple[int, int] | None = None,
    nbr_self_0: np.ndarray | None = None,
    out_pw: np.ndarray | None = None,
    accumulate: bool = False,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Factored 1D directional plane-wave colleague translation in Native-C."""
    dim = len(shifts_minus)
    n_in_b, n_in_val = int(src_pw.shape[0]), int(src_pw.shape[1])
    n_out_val = int(symbol.shape[0])
    pw_shape = tuple(int(s) for s in src_pw.shape[2:])
    if inner_slice is not None:
        inner_offset, n_out_b = int(inner_slice[0]), int(inner_slice[1])
        self0 = (
            nbr_self_0
            if nbr_self_0 is not None
            else np.arange(inner_offset, inner_offset + n_out_b, dtype=np.int32)
        )
    else:
        n_out_b = n_in_b
        self0 = None

    sh_dt = np.dtype(shifts_minus[0].dtype)
    mid_dt = np.result_type(src_pw.dtype, sh_dt)
    out_dt = np.result_type(src_pw.dtype, symbol.dtype, sh_dt)
    out_arr = (
        out_pw
        if out_pw is not None
        else _alloc_buf(pool, "pw_loc_out", (n_out_b, n_out_val, *pw_shape), out_dt)
    )
    if n_out_b == 0 or out_arr.size == 0:
        return out_arr

    cur = src_pw
    for ax in range(dim - 1):
        n_outer_val = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax_val = pw_shape[ax]
        n_inner_val = int(math.prod(pw_shape[ax + 1 :]))
        n_ch_outer = n_in_val * n_outer_val
        use_slice = ax == 0 and inner_slice is not None
        nxt = _alloc_buf(
            pool, f"pw_dir_nxt_{ax % 2}", (n_out_b, n_in_val, *pw_shape), mid_dt
        )
        in_boxes = n_in_b if use_slice else n_out_b
        knl = _pw_axis_shift_knl(
            np.dtype(cur.dtype).str, sh_dt.str, mid_dt.str, use_slice
        )
        kw: dict[str, Any] = {
            "pw_in": cur.reshape(in_boxes, n_ch_outer, n_ax_val, n_inner_val),
            "pw_out": nxt.reshape(n_out_b, n_ch_outer, n_ax_val, n_inner_val),
            "shift_minus": shifts_minus[ax],
            "shift_plus": shifts_plus[ax],
            "nbr_minus": nbr_minus[ax],
            "has_minus": has_minus[ax],
            "nbr_plus": nbr_plus[ax],
            "has_plus": has_plus[ax],
        }
        if use_slice:
            assert self0 is not None
            kw["nbr_self"] = self0
        knl(**kw)
        cur = nxt

    last_ax = dim - 1
    n_outer_last = int(math.prod(pw_shape[:-1]))
    n_ax_last = pw_shape[last_ax]
    sym_knl = _pw_axis_shift_symbol_knl(
        np.dtype(cur.dtype).str,
        np.dtype(symbol.dtype).str,
        sh_dt.str,
        np.dtype(out_arr.dtype).str,
        bool(accumulate),
    )
    sym_knl(
        pw_in=cur.reshape(n_out_b, n_in_val, n_outer_last, n_ax_last),
        symbol=symbol.reshape(n_out_val, n_in_val, n_outer_last, n_ax_last),
        pw_out=out_arr.reshape(n_out_b, n_out_val, n_outer_last, n_ax_last),
        shift_minus=shifts_minus[last_ax],
        shift_plus=shifts_plus[last_ax],
        nbr_minus=nbr_minus[last_ax],
        has_minus=has_minus[last_ax],
        nbr_plus=nbr_plus[last_ax],
        has_plus=has_plus[last_ax],
    )
    return out_arr


def _run_chunked_sog_sweeps_native_c(
    f_arr: np.ndarray,
    a0: np.ndarray,
    a0_t: np.ndarray,
    c_weights: np.ndarray,
    out_arr: np.ndarray,
    *,
    accumulate: bool,
    max_batch_bytes: int,
    am: np.ndarray | None = None,
    am_t: np.ndarray | None = None,
    ap: np.ndarray | None = None,
    ap_t: np.ndarray | None = None,
    nbr_minus: Sequence[np.ndarray] | None = None,
    has_minus: Sequence[np.ndarray] | None = None,
    nbr_plus: Sequence[np.ndarray] | None = None,
    has_plus: Sequence[np.ndarray] | None = None,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Run chunked directional or self-only Box-DMK SOG sweeps in Native-C."""
    is_dir = am is not None
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q = int(f_arr.shape[1])
    q_shape = (q,) * dim
    n_q = q**dim
    n_m = int(a0.shape[0])
    dt = np.dtype(f_arr.dtype)

    bytes_per_m = max(1, n_leaves * n_q * dt.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_a = _alloc_buf(pool, "sog_buf_a", (m_chunk, n_leaves, *q_shape), dt)
    buf_b = (
        _alloc_buf(pool, "sog_buf_b", (m_chunk, n_leaves, *q_shape), dt)
        if dim > 2
        else None
    )

    first_knl = _sog_sweep_knl(dt.str, is_dir, True)
    mid_knl = _sog_sweep_knl(dt.str, is_dir, False) if dim > 2 else None

    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        cur = f_arr
        for ax in range(dim - 1):
            is_first = ax == 0
            n_outer_val, n_inner_val = q**ax, q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]  # type: ignore[index]
            knl = first_knl if is_first else mid_knl
            assert knl is not None
            kw: dict[str, Any] = {
                "x_in": (
                    cur.reshape(n_leaves, n_outer_val, q, n_inner_val)
                    if is_first
                    else cur.reshape(mc, n_leaves, n_outer_val, q, n_inner_val)
                ),
                "a0": a0[m_start:m_end],
                "x_out": dst.reshape(mc, n_leaves, n_outer_val, q, n_inner_val),
            }
            if is_dir:
                assert am is not None and ap is not None
                assert nbr_minus is not None and has_minus is not None
                assert nbr_plus is not None and has_plus is not None
                kw.update(
                    am=am[m_start:m_end],
                    ap=ap[m_start:m_end],
                    nbr_minus=nbr_minus[ax],
                    has_minus=has_minus[ax],
                    nbr_plus=nbr_plus[ax],
                    has_plus=has_plus[ax],
                )
            knl(**kw)
            cur = dst

        n_outer_last = q ** (dim - 1)
        red_knl = _sog_reduce_knl(dt.str, is_dir, bool(accumulate) or (m_start > 0))
        kw_r: dict[str, Any] = {
            "x_in": cur.reshape(mc, n_leaves, n_outer_last, q),
            "a0": a0_t[m_start:m_end],
            "c_weights": c_weights[m_start:m_end],
            "x_out": out_arr.reshape(n_leaves, n_outer_last, q),
        }
        if is_dir:
            assert am_t is not None and ap_t is not None
            assert nbr_minus is not None and has_minus is not None
            assert nbr_plus is not None and has_plus is not None
            last_ax = dim - 1
            kw_r.update(
                am=am_t[m_start:m_end],
                ap=ap_t[m_start:m_end],
                nbr_minus=nbr_minus[last_ax],
                has_minus=has_minus[last_ax],
                nbr_plus=nbr_plus[last_ax],
                has_plus=has_plus[last_ax],
            )
        red_knl(**kw_r)
    return out_arr


def box_dmk_sog_self_native_c(
    f_leaf: np.ndarray,
    a0: np.ndarray,
    c_weights: np.ndarray,
    *,
    a0_t: np.ndarray | None = None,
    out_leaf: np.ndarray | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate self-only Box-DMK SOG modes via fused L1-scratch Native-C kernel."""
    dim = f_leaf.ndim - 1
    n_leaves = int(f_leaf.shape[0])
    q = int(f_leaf.shape[1])
    n_q = q**dim
    n_m = int(a0.shape[0])
    dt = np.dtype(f_leaf.dtype)
    out_arr = (
        _alloc_buf(pool, "sog_u_leaf", f_leaf.shape, dt)
        if out_leaf is None
        else out_leaf
    )
    if n_leaves == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            zero_array_native_c(out_arr)
        return out_arr

    if (dim - 1) * n_q * dt.itemsize <= _CPU_FUSED_SOG_SELF_CAP:
        _sog_self_fused_knl(dim, q, dt.str, bool(accumulate))(
            x_in=f_leaf, a0=a0, c_weights=c_weights, x_out=out_arr
        )
        return out_arr

    a0_t_arr = (
        a0_t if a0_t is not None else np.ascontiguousarray(np.swapaxes(a0, 1, 2))
    )
    return _run_chunked_sog_sweeps_native_c(
        f_leaf,
        a0,
        a0_t_arr,
        c_weights,
        out_arr,
        accumulate=accumulate,
        max_batch_bytes=max_batch_bytes,
        pool=pool,
    )


def box_dmk_directional_sog_native_c(
    f_leaf: np.ndarray,
    a0: np.ndarray,
    am: np.ndarray,
    ap: np.ndarray,
    c_weights: np.ndarray,
    nbr_minus: Sequence[np.ndarray],
    nbr_plus: Sequence[np.ndarray],
    *,
    has_minus: Sequence[np.ndarray] | None = None,
    has_plus: Sequence[np.ndarray] | None = None,
    a0_t: np.ndarray | None = None,
    am_t: np.ndarray | None = None,
    ap_t: np.ndarray | None = None,
    out_leaf: np.ndarray | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate uniform-grid Box-DMK directional SOG sweeps in Native-C."""
    n_leaves = int(f_leaf.shape[0])
    n_m = int(a0.shape[0])
    out_arr = (
        _alloc_buf(pool, "sog_u_leaf", f_leaf.shape, f_leaf.dtype)
        if out_leaf is None
        else out_leaf
    )
    if n_leaves == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            zero_array_native_c(out_arr)
        return out_arr

    if has_minus is None:
        nb_m_safe, hm = [], []
        for arr in nbr_minus:
            s_arr, h_arr = split_neighbor_sentinels(arr)
            nb_m_safe.append(s_arr)
            hm.append(h_arr)
    else:
        nb_m_safe = list(nbr_minus)
        hm = list(has_minus)

    if has_plus is None:
        nb_p_safe, hp = [], []
        for arr in nbr_plus:
            s_arr, h_arr = split_neighbor_sentinels(arr)
            nb_p_safe.append(s_arr)
            hp.append(h_arr)
    else:
        nb_p_safe = list(nbr_plus)
        hp = list(has_plus)

    a0_t_arr = (
        a0_t if a0_t is not None else np.ascontiguousarray(np.swapaxes(a0, 1, 2))
    )
    am_t_arr = (
        am_t if am_t is not None else np.ascontiguousarray(np.swapaxes(am, 1, 2))
    )
    ap_t_arr = (
        ap_t if ap_t is not None else np.ascontiguousarray(np.swapaxes(ap, 1, 2))
    )
    return _run_chunked_sog_sweeps_native_c(
        f_leaf,
        a0,
        a0_t_arr,
        c_weights,
        out_arr,
        accumulate=accumulate,
        max_batch_bytes=max_batch_bytes,
        am=am,
        am_t=am_t_arr,
        ap=ap,
        ap_t=ap_t_arr,
        nbr_minus=nb_m_safe,
        has_minus=hm,
        nbr_plus=nb_p_safe,
        has_plus=hp,
        pool=pool,
    )


def box_dmk_csr_sog_native_c(
    f_leaf: np.ndarray,
    mats_1d: np.ndarray,
    lev_weights: np.ndarray,
    csr_starts: np.ndarray,
    pair_sbox: np.ndarray,
    pair_lev: np.ndarray,
    pair_mat_ids: np.ndarray,
    *,
    pair_ids: np.ndarray | None = None,
    out_leaf: np.ndarray | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians in Native-C."""
    dim = f_leaf.ndim - 1
    n_leaves = int(f_leaf.shape[0])
    q = int(f_leaf.shape[1])
    q_shape = (q,) * dim
    n_q = q**dim
    n_m = int(mats_1d.shape[0])
    n_pairs = int(pair_sbox.shape[0])
    dt = np.dtype(f_leaf.dtype)
    out_arr = (
        _alloc_buf(pool, "sog_u_leaf", f_leaf.shape, dt)
        if out_leaf is None
        else out_leaf
    )
    if n_leaves == 0 or n_pairs == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            zero_array_native_c(out_arr)
        return out_arr

    pids = pair_ids if pair_ids is not None else np.arange(n_pairs, dtype=np.int32)
    bytes_per_m = max(1, n_pairs * n_q * dt.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_a = _alloc_buf(pool, "csr_buf_a", (m_chunk, n_pairs, *q_shape), dt)
    buf_b = _alloc_buf(pool, "csr_buf_b", (m_chunk, n_pairs, *q_shape), dt)
    pmids_ax = [np.ascontiguousarray(pair_mat_ids[ax]) for ax in range(dim)]

    first_knl = _csr_sog_axis_knl(dt.str, True)
    mid_knl = _csr_sog_axis_knl(dt.str, False)

    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        mats_sub = mats_1d[m_start:m_end]
        lw_sub = lev_weights[m_start:m_end]
        cur = f_leaf
        for ax in range(dim):
            is_first = ax == 0
            n_outer_val, n_inner_val = q**ax, q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            kw: dict[str, Any] = {
                "mats_1d": mats_sub,
                "pair_mat_id": pmids_ax[ax],
                "x_out": dst.reshape(mc, n_pairs, n_outer_val, q, n_inner_val),
                "x_in": (
                    cur.reshape(n_leaves, n_outer_val, q, n_inner_val)
                    if is_first
                    else cur.reshape(mc, n_pairs, n_outer_val, q, n_inner_val)
                ),
            }
            if is_first:
                kw["pair_sbox"] = pair_sbox
                first_knl(**kw)
            else:
                mid_knl(**kw)
            cur = dst

        red_knl = _csr_sog_reduce_knl(dt.str, bool(accumulate) or (m_start > 0))
        red_knl(
            n_m=mc,
            pair_vals=cur.reshape(mc, n_pairs, n_q),
            lev_weights=lw_sub,
            pair_ids=Rows(pids, offsets=csr_starts),
            pair_lev=Rows(pair_lev, offsets=csr_starts),
            x_out=out_arr.reshape(n_leaves, n_q),
        )
    return out_arr


def box_dmk_apply_laplacian_tail_native_c(
    f_leaf: np.ndarray,
    d2: np.ndarray,
    inv_h2: np.ndarray,
    tail_gammas: Sequence[np.ndarray],
    u_leaf: np.ndarray,
    *,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    """Accumulate heat-semigroup tail ``sum_n gamma_n * (Delta^n f)`` in Native-C."""
    dim = f_leaf.ndim - 1
    n_leaves = int(f_leaf.shape[0])
    q = int(f_leaf.shape[1])
    n_q = q**dim
    dt = np.dtype(f_leaf.dtype)
    if n_leaves == 0 or len(tail_gammas) == 0:
        return u_leaf
    if len(tail_gammas) == 1:
        _scaled_add_knl(dt.str)(
            n_q=n_q,
            x_in=f_leaf.reshape(n_leaves, n_q),
            gamma0=tail_gammas[0],
            u_out=u_leaf.reshape(n_leaves, n_q),
        )
        return u_leaf

    buf_a = _alloc_buf(pool, "lap_buf_a", f_leaf.shape, dt)
    buf_b = (
        _alloc_buf(pool, "lap_buf_b", f_leaf.shape, dt)
        if len(tail_gammas) > 2
        else None
    )
    cur = f_leaf
    for step in range(1, len(tail_gammas)):
        add_self = step == 1
        dst = buf_a if (step % 2 == 1) else buf_b
        assert dst is not None
        knl = _laplacian_knl(dim, dt.str, add_self)
        kw: dict[str, Any] = {
            "x_in": cur,
            "d2": d2,
            "inv_h2": inv_h2,
            "gamma_lap": tail_gammas[step],
            "lap_out": dst,
            "u_out": u_leaf,
        }
        if add_self:
            kw["gamma_self"] = tail_gammas[0]
        knl(**kw)
        cur = dst
    return u_leaf


# }}}


# {{{ Host-resident mirrored DMK solver & BoxDMKLocalEvaluator states


@dataclass(frozen=True)
class _PWSlabHost:
    """Host NumPy mirror of :class:`volumential.dmk.solver._PWSlabPlan`."""

    halo_proxy_slots: np.ndarray
    tgt_proxy_slots: np.ndarray
    inner_offset: int
    inner_count: int
    nbr_self_0: np.ndarray
    nbr_minus: tuple[np.ndarray, ...]
    has_minus: tuple[np.ndarray, ...]
    nbr_plus: tuple[np.ndarray, ...]
    has_plus: tuple[np.ndarray, ...]
    halo_start: int
    halo_stop: int
    plane_size: int
    tgt_slice: tuple[int, int] | None


@dataclass(frozen=True)
class _PWCSRChunkHost:
    """Host NumPy mirror of :class:`volumential.dmk.solver._PWCSRChunkPlan`."""

    src_proxy_slots: np.ndarray
    tgt_proxy_slots: np.ndarray
    csr_starts: np.ndarray
    pair_sbox: np.ndarray
    pair_sids_1d: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _LevelPWHost:
    """Host NumPy mirror of :class:`volumential.dmk.solver._LevelPWPlan`."""

    level: int
    n_active: int
    n_pairs: int
    active_boxes: np.ndarray
    active_slice: tuple[int, int] | None
    csr_starts: np.ndarray
    pair_sbox: np.ndarray
    pair_sids_1d: tuple[np.ndarray, ...]
    shifts_1d: tuple[np.ndarray, ...]
    symbol: np.ndarray
    proxy2pw_mats: tuple[np.ndarray, ...]
    pw2proxy_mats: tuple[np.ndarray, ...]
    nbr_minus: tuple[np.ndarray, ...] | None
    has_minus: tuple[np.ndarray, ...] | None
    nbr_plus: tuple[np.ndarray, ...] | None
    has_plus: tuple[np.ndarray, ...] | None
    shifts_minus: tuple[np.ndarray, ...] | None
    shifts_plus: tuple[np.ndarray, ...] | None
    slabs: tuple[_PWSlabHost, ...] | None
    csr_chunks: tuple[_PWCSRChunkHost, ...] | None
    sym_real_mats: tuple[np.ndarray, ...] | None


@dataclass(frozen=True)
class _OctantLevelHost:
    """Host NumPy mirror of :class:`volumential.dmk.solver._OctantLevelMap`."""

    level: int
    slot_children: tuple[np.ndarray | None, ...]
    slot_parents: tuple[np.ndarray | None, ...]
    shared_parents: np.ndarray | None
    shared_parents_slice: tuple[int, int] | None
    oct_children: np.ndarray | None


def _mirror_pw_plan(queue: Any, lp: Any) -> _LevelPWHost:
    slabs_h: tuple[_PWSlabHost, ...] | None = None
    if lp.slabs is not None:
        slabs_h = tuple(
            _PWSlabHost(
                halo_proxy_slots=np.ascontiguousarray(
                    to_host(queue, s.halo_proxy_slots_dev)
                ),
                tgt_proxy_slots=np.ascontiguousarray(
                    to_host(queue, s.tgt_proxy_slots_dev)
                ),
                inner_offset=int(s.inner_offset),
                inner_count=int(s.inner_count),
                nbr_self_0=np.ascontiguousarray(to_host(queue, s.nbr_self_0_dev)),
                nbr_minus=_to_host_tuple(queue, s.nbr_minus_dev) or (),
                has_minus=_to_host_tuple(queue, s.has_minus_dev) or (),
                nbr_plus=_to_host_tuple(queue, s.nbr_plus_dev) or (),
                has_plus=_to_host_tuple(queue, s.has_plus_dev) or (),
                halo_start=int(s.halo_start),
                halo_stop=int(s.halo_stop),
                plane_size=int(s.plane_size),
                tgt_slice=s.tgt_slice,
            )
            for s in lp.slabs
        )
    chunks_h: tuple[_PWCSRChunkHost, ...] | None = None
    if lp.csr_chunks is not None:
        chunks_h = tuple(
            _PWCSRChunkHost(
                src_proxy_slots=np.ascontiguousarray(
                    to_host(queue, ch.src_proxy_slots_dev)
                ),
                tgt_proxy_slots=np.ascontiguousarray(
                    to_host(queue, ch.tgt_proxy_slots_dev)
                ),
                csr_starts=np.ascontiguousarray(to_host(queue, ch.csr_starts_dev)),
                pair_sbox=np.ascontiguousarray(to_host(queue, ch.pair_sbox_dev)),
                pair_sids_1d=_to_host_tuple(queue, ch.pair_sids_1d_dev) or (),
            )
            for ch in lp.csr_chunks
        )
    return _LevelPWHost(
        level=int(lp.level),
        n_active=int(lp.n_active),
        n_pairs=int(lp.n_pairs),
        active_boxes=np.ascontiguousarray(to_host(queue, lp.active_boxes_dev)),
        active_slice=lp.active_slice,
        csr_starts=np.ascontiguousarray(to_host(queue, lp.csr_starts_dev)),
        pair_sbox=np.ascontiguousarray(to_host(queue, lp.pair_sbox_dev)),
        pair_sids_1d=_to_host_tuple(queue, lp.pair_sids_1d_dev) or (),
        shifts_1d=_to_host_tuple(queue, lp.shifts_1d_dev) or (),
        symbol=np.ascontiguousarray(to_host(queue, lp.symbol_dev)),
        proxy2pw_mats=_to_host_tuple(queue, lp.proxy2pw_mats_dev) or (),
        pw2proxy_mats=_to_host_tuple(queue, lp.pw2proxy_mats_dev) or (),
        nbr_minus=_to_host_tuple(queue, lp.nbr_minus_dev),
        has_minus=_to_host_tuple(queue, lp.has_minus_dev),
        nbr_plus=_to_host_tuple(queue, lp.nbr_plus_dev),
        has_plus=_to_host_tuple(queue, lp.has_plus_dev),
        shifts_minus=_to_host_tuple(queue, lp.shifts_minus_dev),
        shifts_plus=_to_host_tuple(queue, lp.shifts_plus_dev),
        slabs=slabs_h,
        csr_chunks=chunks_h,
        sym_real_mats=_to_host_tuple(queue, lp.sym_real_mats_dev),
    )


class _DMKNativeCState:
    """Host NumPy mirror of static DMK solver tables and reusable proxy buffers."""

    def __init__(self, solver: Any) -> None:
        q = solver.queue
        self.root_slot = np.zeros(1, dtype=np.int32)
        self.leaf_gather_idx = np.ascontiguousarray(
            solver.leaf_gather_idx_host, dtype=np.int32
        )
        self.default_gl_weights = _to_host_opt(
            q, solver._default_gl_weights_tree_dev
        )

        self.p2proxy_mats = _to_host_tuple(q, solver.p2proxy_mats_dev) or ()
        self.proxy2p_mats = _to_host_tuple(q, solver.proxy2p_mats_dev) or ()
        self.proxy2parent_mats = tuple(
            _to_host_tuple(q, m) or () for m in solver.proxy2parent_mats_dev
        )
        self.parent2child_mats = tuple(
            _to_host_tuple(q, m) or () for m in solver.parent2child_mats_dev
        )
        self.leaf2parent_mats = tuple(
            _to_host_tuple(q, m) or () for m in solver.leaf2parent_mats_dev
        )
        self.parent2leaf_mats = tuple(
            _to_host_tuple(q, m) or () for m in solver.parent2leaf_mats_dev
        )

        self.m_coa_stack = _to_host_opt(q, getattr(solver, "_m_coa_stack_dev", None))
        self.m_coa_stack_t = (
            np.ascontiguousarray(self.m_coa_stack.T)
            if self.m_coa_stack is not None
            else None
        )
        self.m_ref_stack = _to_host_opt(q, getattr(solver, "_m_ref_stack_dev", None))
        self.m_ref_stack_t = (
            np.ascontiguousarray(self.m_ref_stack.T)
            if self.m_ref_stack is not None
            else None
        )
        self.m_l2p_stack = _to_host_opt(q, getattr(solver, "_m_l2p_stack_dev", None))
        self.m_l2p_stack_t = (
            np.ascontiguousarray(self.m_l2p_stack.T)
            if self.m_l2p_stack is not None
            else None
        )
        self.m_p2l_stack = _to_host_opt(q, getattr(solver, "_m_p2l_stack_dev", None))
        self.m_p2l_stack_t = (
            np.ascontiguousarray(self.m_p2l_stack.T)
            if self.m_p2l_stack is not None
            else None
        )

        self.stored_leaf_gather_idx = _to_host_opt(
            q, solver._stored_leaf_gather_idx_dev
        )
        self.stored_leaf_proxy_slots = _to_host_opt(
            q, solver._stored_leaf_proxy_slots_dev
        )
        self.stored_leaf_pos = _to_host_opt(q, solver._stored_leaf_pos_dev)
        self.streamed_shared_parent_slots = _to_host_opt(
            q, solver._streamed_shared_parent_slots_dev
        )
        self.streamed_shared_parent_slice = solver._streamed_shared_parent_slice
        self.streamed_oct_gidx = _to_host_opt(
            q, getattr(solver, "_streamed_oct_gidx_dev", None)
        )
        self.streamed_oct_lpos = _to_host_opt(
            q, getattr(solver, "_streamed_oct_lpos_dev", None)
        )
        self.streamed_slot_gather_idx = _to_host_opt_tuple(
            q, solver._streamed_slot_gather_idx_dev
        )
        self.streamed_slot_parent_slots = _to_host_opt_tuple(
            q, solver._streamed_slot_parent_slots_dev
        )
        self.streamed_slot_leaf_pos = _to_host_opt_tuple(
            q, solver._streamed_slot_leaf_pos_dev
        )

        self.octant_levels = tuple(
            _OctantLevelHost(
                level=int(om.level),
                slot_children=_to_host_opt_tuple(q, om.slot_children_dev),
                slot_parents=_to_host_opt_tuple(q, om.slot_parents_dev),
                shared_parents=_to_host_opt(q, om.shared_parents_dev),
                shared_parents_slice=om.shared_parents_slice,
                oct_children=_to_host_opt(q, om.oct_children_dev),
            )
            for om in solver.octant_levels
        )

        self.root_pw_plan = _mirror_pw_plan(q, solver.root_pw_plan)
        self.diff_pw_plans = tuple(
            _mirror_pw_plan(q, lp) for lp in solver.diff_pw_plans
        )

        # Reusable host proxy buffers (single contiguous buffer; no 2GB shard split)
        p_shape = (solver.n_proxy,) * solver.dim
        n_pb = solver.n_proxy_boxes
        if solver._use_fp16_storage:
            self.proxy_q = np.zeros((n_pb, solver.n_in, *p_shape), dtype=np.uint16)
            self.proxy_u = np.zeros((n_pb, solver.n_out, *p_shape), dtype=np.uint16)
            self.proxy_q_scales: np.ndarray | None = np.zeros(
                (n_pb, solver.n_in), dtype=np.float32
            )
            self.proxy_u_scales: np.ndarray | None = np.zeros(
                (n_pb, solver.n_out), dtype=np.float32
            )
        else:
            self.proxy_q = np.zeros(
                (n_pb, solver.n_in, *p_shape), dtype=solver.proxy_dtype
            )
            self.proxy_u = np.zeros(
                (n_pb, solver.n_out, *p_shape), dtype=solver.proxy_dtype
            )
            self.proxy_q_scales = None
            self.proxy_u_scales = None

        # Pre-download permutation tables when in_tree_order=False may be used
        self.user_source_ids = np.ascontiguousarray(
            solver.user_source_ids_host, dtype=np.int32
        )
        self.sorted_target_ids = np.ascontiguousarray(
            solver.sorted_target_ids_host, dtype=np.int32
        )
        self.scratch = HostScratchPool()


class _BoxDMKLocalNativeCState:
    """Host-resident NumPy mirror of static :class:`BoxDMKLocalEvaluator` data."""

    def __init__(self, local_eval: Any, queue: Any) -> None:
        self.use_directional = bool(local_eval.use_directional)
        if self.use_directional:
            self.n_self_modes = int(local_eval._n_self_modes)
            self.n_nbr_modes = int(local_eval._n_nbr_modes)
            self.self_a0 = _to_host_opt(queue, local_eval._self_a0_dev)
            self.self_a0_t = (
                np.ascontiguousarray(np.swapaxes(self.self_a0, 1, 2))
                if self.self_a0 is not None
                else None
            )
            self.self_c_weights = _to_host_opt(queue, local_eval._self_c_weights_dev)
            self.a0 = np.ascontiguousarray(to_host(queue, local_eval._a0_dev))
            self.am = np.ascontiguousarray(to_host(queue, local_eval._am_dev))
            self.ap = np.ascontiguousarray(to_host(queue, local_eval._ap_dev))
            self.a0_t = np.ascontiguousarray(np.swapaxes(self.a0, 1, 2))
            self.am_t = np.ascontiguousarray(np.swapaxes(self.am, 1, 2))
            self.ap_t = np.ascontiguousarray(np.swapaxes(self.ap, 1, 2))
            self.c_weights = np.ascontiguousarray(
                to_host(queue, local_eval._c_weights_dev)
            )
            self.nbr_minus = _to_host_tuple(queue, local_eval._nbr_minus_dev) or ()
            self.has_minus = _to_host_tuple(queue, local_eval._has_minus_dev) or ()
            self.nbr_plus = _to_host_tuple(queue, local_eval._nbr_plus_dev) or ()
            self.has_plus = _to_host_tuple(queue, local_eval._has_plus_dev) or ()
        else:
            self.mats_1d = np.ascontiguousarray(
                to_host(queue, local_eval._mats_1d_dev)
            )
            self.lev_weights = np.ascontiguousarray(
                to_host(queue, local_eval._lev_weights_dev)
            )
            self.csr_starts = np.ascontiguousarray(
                to_host(queue, local_eval._csr_starts_dev)
            )
            self.pair_sbox = np.ascontiguousarray(
                to_host(queue, local_eval._pair_sbox_dev)
            )
            self.pair_lev = np.ascontiguousarray(
                to_host(queue, local_eval._pair_lev_dev)
            )
            self.pair_mat_ids = np.ascontiguousarray(
                to_host(queue, local_eval._pair_mat_ids_dev)
            )
            self.pair_ids = np.ascontiguousarray(
                to_host(queue, local_eval._pair_ids_dev)
            )

        self.d2 = np.ascontiguousarray(to_host(queue, local_eval._d2_dev))
        self.inv_h2 = np.ascontiguousarray(to_host(queue, local_eval._inv_h2_dev))
        self.tail_gammas = _to_host_tuple(queue, local_eval._tail_gammas_dev) or ()
        self._inv_gl_weights_tree_host: np.ndarray | None = None
        self._inv_gl_weights_owner_id: int | None = None
        self.scratch = HostScratchPool()

    def get_inv_gl_weights_tree(self, local_eval: Any, solver: Any) -> np.ndarray:
        """Return cached host inverse canonical GL weights in tree order."""
        owner_id = id(solver)
        if (
            self._inv_gl_weights_tree_host is not None
            and self._inv_gl_weights_owner_id == owner_id
        ):
            return self._inv_gl_weights_tree_host
        inv_dev = local_eval._get_inv_gl_weights_tree_dev(solver, solver.queue)
        self._inv_gl_weights_tree_host = np.ascontiguousarray(
            to_host(solver.queue, inv_dev), dtype=local_eval.real_dtype
        )
        self._inv_gl_weights_owner_id = owner_id
        return self._inv_gl_weights_tree_host


def _get_dmk_native_c_state(solver: Any) -> _DMKNativeCState:
    st = getattr(solver, "_native_c_state", None)
    if st is None:
        st = _DMKNativeCState(solver)
        solver._native_c_state = st
    return st


def _get_box_dmk_local_native_c_state(
    local_eval: Any, queue: Any
) -> _BoxDMKLocalNativeCState:
    st = getattr(local_eval, "_native_c_state", None)
    if st is None:
        st = _BoxDMKLocalNativeCState(local_eval, queue)
        local_eval._native_c_state = st
    return st


def eval_box_dmk_local_native_c(
    local_eval: Any,
    solver: Any,
    charges_tree: np.ndarray,
    out_pot_tree: np.ndarray,
    *,
    is_bare_density: bool = False,
    f_leaf_fp16: tuple[np.ndarray, np.ndarray] | None = None,
    weights_tree: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate Box-DMK Stage 7 local residual on host arrays in Native-C."""
    st = _get_box_dmk_local_native_c_state(local_eval, solver.queue)
    dmk_st = _get_dmk_native_c_state(solver)
    max_batch = int(getattr(solver, "max_workspace_bytes", 256 << 20))
    q_shape = (local_eval.q_order,) * local_eval.dim

    if f_leaf_fp16 is not None:
        bits_h, scales_h = f_leaf_fp16
        f_leaf_2d = per_box_unscale_native_c(
            bits_h.reshape(local_eval.n_leaves, local_eval.n_q),
            scales_h.reshape(local_eval.n_leaves),
        )
        f_leaf_flat = f_leaf_2d.reshape(local_eval.n_leaves, 1, local_eval.n_q)
        if not is_bare_density and weights_tree is not None:
            inv_w = st.get_inv_gl_weights_tree(local_eval, solver)
            w_ratio = gather_leaf_particles_native_c(
                weights_tree.reshape(1, solver.n_pts),
                dmk_st.leaf_gather_idx,
                weights=inv_w,
            )
            f_leaf_flat *= w_ratio
    else:
        inv_w = (
            None
            if is_bare_density
            else st.get_inv_gl_weights_tree(local_eval, solver)
        )
        src_ch = (
            charges_tree
            if np.dtype(charges_tree.dtype) == local_eval.real_dtype
            else np.ascontiguousarray(charges_tree, dtype=local_eval.real_dtype)
        )
        f_leaf_flat = gather_leaf_particles_native_c(
            src_ch,
            dmk_st.leaf_gather_idx,
            weights=inv_w,
            out=st.scratch.get(
                "f_leaf_flat",
                (local_eval.n_leaves, 1, local_eval.n_q),
                local_eval.real_dtype,
            ),
        )

    f_leaf_nd = f_leaf_flat.reshape(local_eval.n_leaves, *q_shape)

    if st.use_directional:
        u_leaf_nd: np.ndarray | None = None
        if st.n_self_modes > 0:
            assert st.self_a0 is not None and st.self_c_weights is not None
            u_leaf_nd = box_dmk_sog_self_native_c(
                f_leaf_nd,
                st.self_a0,
                st.self_c_weights,
                a0_t=st.self_a0_t,
                max_batch_bytes=max_batch,
                pool=st.scratch,
            )
        if st.n_nbr_modes > 0 or u_leaf_nd is None:
            u_leaf_nd = box_dmk_directional_sog_native_c(
                f_leaf_nd,
                st.a0,
                st.am,
                st.ap,
                st.c_weights,
                st.nbr_minus,
                st.nbr_plus,
                has_minus=st.has_minus,
                has_plus=st.has_plus,
                a0_t=st.a0_t,
                am_t=st.am_t,
                ap_t=st.ap_t,
                out_leaf=u_leaf_nd,
                accumulate=(u_leaf_nd is not None),
                max_batch_bytes=max_batch,
                pool=st.scratch,
            )
    else:
        u_leaf_nd = box_dmk_csr_sog_native_c(
            f_leaf_nd,
            st.mats_1d,
            st.lev_weights,
            st.csr_starts,
            st.pair_sbox,
            st.pair_lev,
            st.pair_mat_ids,
            pair_ids=st.pair_ids,
            max_batch_bytes=max_batch,
            pool=st.scratch,
        )

    assert u_leaf_nd is not None
    box_dmk_apply_laplacian_tail_native_c(
        f_leaf_nd, st.d2, st.inv_h2, st.tail_gammas, u_leaf_nd, pool=st.scratch
    )
    scatter_add_leaf_particles_native_c(
        u_leaf_nd.reshape(local_eval.n_leaves, 1, local_eval.n_q),
        dmk_st.leaf_gather_idx,
        out_pot_tree,
        accumulate=True,
    )
    return out_pot_tree


# }}}


# {{{ Full 7-stage Native-C DMKBoxTreeSolver evaluation driver


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl.array.Array`` lazily."""
    cla_mod = sys.modules.get("pyopencl.array")
    if cla_mod is None:
        return False
    arr_cls = getattr(cla_mod, "Array", None)
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL device transfers."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def _coerce_to_tree_host(
    solver: Any,
    st: _DMKNativeCState,
    arr: Any,
    *,
    in_tree_order: bool,
    expected_shape: tuple[int, ...],
    target_dtype: np.dtype[Any],
    local_dtype: np.dtype[Any] | None,
    name: str,
    flatten_1d: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Coerce *arr* to contiguous host tree-order ndarray without OpenCL launches."""
    host = (
        to_host(solver.queue, arr) if _is_cl_array(arr) else np.asarray(arr)
    )
    if flatten_1d:
        host = host.ravel()
    if host.shape != expected_shape:
        raise ValueError(f"{name} has shape {host.shape}, expected {expected_shape}")
    if not in_tree_order:
        # Promote float16 (unsupported as a C99 pointer dtype) before native gather,
        # preserving the wider local dtype when mixed precision is active.
        perm_dt = (
            (local_dtype if local_dtype is not None else target_dtype)
            if np.dtype(host.dtype) == np.dtype(np.float16)
            else host.dtype
        )
        if flatten_1d:
            host_2d = np.ascontiguousarray(host.reshape(1, -1), dtype=perm_dt)
            perm_buf = st.scratch.get(
                f"in_perm_{name}", (1, st.user_source_ids.size), host_2d.dtype
            )
            host = gather_channels_1d_native_c(
                host_2d, st.user_source_ids, out=perm_buf
            ).ravel()
        else:
            host_2d = np.ascontiguousarray(host, dtype=perm_dt)
            perm_buf = st.scratch.get(
                f"in_perm_{name}",
                (int(host_2d.shape[0]), st.user_source_ids.size),
                host_2d.dtype,
            )
            host = gather_channels_1d_native_c(
                host_2d, st.user_source_ids, out=perm_buf
            )
    main_arr = np.ascontiguousarray(host, dtype=target_dtype)
    loc_arr = (
        np.ascontiguousarray(host, dtype=local_dtype)
        if local_dtype is not None
        else None
    )
    return main_arr, loc_arr


def _gather_proxy_host(
    solver: Any,
    buf: np.ndarray,
    scales: np.ndarray | None,
    slots: np.ndarray,
) -> np.ndarray:
    if scales is not None:
        n_pb, n_ch = int(buf.shape[0]), int(buf.shape[1])
        p_shape = buf.shape[2:]
        n_q = int(math.prod(p_shape))
        out = gather_unpack_fp16_boxes_native_c(
            buf.reshape(n_pb, n_ch, n_q), scales, slots
        )
        return out.reshape(int(slots.shape[0]), n_ch, *p_shape)
    return gather_boxes_native_c(buf, slots)


def _scatter_proxy_host(
    src: np.ndarray,
    slots: np.ndarray,
    dst: np.ndarray,
    scales: np.ndarray | None,
    *,
    accumulate: bool,
) -> None:
    if scales is not None:
        n_sel, n_ch = int(src.shape[0]), int(src.shape[1])
        n_dst = int(dst.shape[0])
        n_q = int(src.size // max(1, n_sel * n_ch))
        if n_sel == 0 or n_ch == 0 or n_q == 0:
            return
        _scatter_pack_fp16_knl(bool(accumulate))(
            src=src.reshape(n_sel, n_ch, n_q),
            indices=slots,
            out_bits=dst.reshape(n_dst, n_ch, n_q),
            out_scales=scales.reshape(n_dst, n_ch),
        )
        return
    scatter_boxes_native_c(src, slots, dst, accumulate=accumulate)


def _dump_proxy_host(buf: np.ndarray, scales: np.ndarray | None) -> np.ndarray:
    if scales is None:
        return buf.copy()
    n_pb, n_ch = int(buf.shape[0]), int(buf.shape[1])
    p_shape = buf.shape[2:]
    n_q = int(math.prod(p_shape))
    unpacked = per_box_unscale_native_c(
        buf.reshape(n_pb * n_ch, n_q), scales.reshape(n_pb * n_ch)
    )
    return unpacked.reshape(n_pb, n_ch, *p_shape)


def _octant_coarsen_3d_host(
    in_oct: np.ndarray,
    mat: np.ndarray,
    mat_t: np.ndarray | None,
    n_in_ax: int,
    n_out_ax: int,
    *,
    out: np.ndarray | None = None,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    n_b, n_ch = int(in_oct.shape[0]), int(in_oct.shape[1])
    dt = np.dtype(in_oct.dtype)
    t0_buf = _alloc_buf(
        pool, "oct_t0", (n_b * n_ch, 4 * n_in_ax * n_in_ax, n_out_ax), dt
    )
    t0 = dmk_real_contract_axis_native_c(
        in_oct,
        mat,
        mat_t,
        n_b * n_ch,
        4 * n_in_ax * n_in_ax,
        2 * n_in_ax,
        n_out_ax,
        1,
        out=t0_buf,
    )
    t1_buf = _alloc_buf(
        pool, "oct_t1", (n_b * n_ch, 2 * n_in_ax, n_out_ax, n_out_ax), dt
    )
    t1 = dmk_real_contract_axis_native_c(
        t0,
        mat,
        mat_t,
        n_b * n_ch,
        2 * n_in_ax,
        2 * n_in_ax,
        n_out_ax,
        n_out_ax,
        out=t1_buf,
    )
    out_3d = (
        _alloc_buf(
            pool, "oct_t2", (n_b * n_ch, 1, n_out_ax, n_out_ax * n_out_ax), dt
        )
        if out is None
        else out.reshape(n_b * n_ch, 1, n_out_ax, n_out_ax * n_out_ax)
    )
    t2 = dmk_real_contract_axis_native_c(
        t1,
        mat,
        mat_t,
        n_b * n_ch,
        1,
        2 * n_in_ax,
        n_out_ax,
        n_out_ax * n_out_ax,
        out=out_3d,
    )
    return (
        out
        if out is not None
        else t2.reshape(n_b, n_ch, n_out_ax, n_out_ax, n_out_ax)
    )


def _octant_refine_3d_host(
    in_parent: np.ndarray,
    mat: np.ndarray,
    mat_t: np.ndarray | None,
    n_in_ax: int,
    n_out_ax: int,
    *,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    n_b, n_ch = int(in_parent.shape[0]), int(in_parent.shape[1])
    dt = np.dtype(in_parent.dtype)
    t0_buf = _alloc_buf(
        pool, "oct_r0", (n_b * n_ch, 1, 2 * n_out_ax, n_in_ax * n_in_ax), dt
    )
    t0 = dmk_real_contract_axis_native_c(
        in_parent,
        mat,
        mat_t,
        n_b * n_ch,
        1,
        n_in_ax,
        2 * n_out_ax,
        n_in_ax * n_in_ax,
        out=t0_buf,
    )
    t1_buf = _alloc_buf(
        pool, "oct_r1", (n_b * n_ch, 2 * n_out_ax, 2 * n_out_ax, n_in_ax), dt
    )
    t1 = dmk_real_contract_axis_native_c(
        t0,
        mat,
        mat_t,
        n_b * n_ch,
        2 * n_out_ax,
        n_in_ax,
        2 * n_out_ax,
        n_in_ax,
        out=t1_buf,
    )
    t2_buf = _alloc_buf(
        pool, "oct_r2", (n_b * n_ch, 4 * n_out_ax * n_out_ax, 2 * n_out_ax), dt
    )
    t2 = dmk_real_contract_axis_native_c(
        t1,
        mat,
        mat_t,
        n_b * n_ch,
        4 * n_out_ax * n_out_ax,
        n_in_ax,
        2 * n_out_ax,
        1,
        out=t2_buf,
    )
    return t2.reshape(n_b, n_ch, 2, n_out_ax, 2, n_out_ax, 2, n_out_ax)


def _eval_proxy2pw_host(
    solver: Any,
    src_proxy: np.ndarray,
    lp: _LevelPWHost,
    *,
    out_pw: np.ndarray | None = None,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    if lp.sym_real_mats is not None and solver.dim == 3 and not solver.is_complex:
        c_fwd, s_fwd, c_fwd_t, s_fwd_t = lp.sym_real_mats[:4]
        pw_shape = (
            int(lp.symbol.shape[2]),
            int(lp.symbol.shape[3]),
            int(lp.symbol.shape[4]),
        )
        return dmk_sym_proxy2pw_3d_native_c(
            src_proxy,
            c_fwd,
            s_fwd,
            c_fwd_t,
            s_fwd_t,
            pw_shape=pw_shape,
            out_pw=out_pw,
            pool=pool,
        )
    return tensor_contract_nd_native_c(src_proxy, lp.proxy2pw_mats, out=out_pw)


def _eval_pw2proxy_host(
    solver: Any,
    loc_pw: np.ndarray,
    lp: _LevelPWHost,
    *,
    out: np.ndarray | None = None,
    accumulate: bool = False,
    pool: HostScratchPool | None = None,
) -> np.ndarray:
    if lp.sym_real_mats is not None and solver.dim == 3 and not solver.is_complex:
        c_inv_t, s_inv_t, c_half, s_half = lp.sym_real_mats[4:8]
        return dmk_sym_pw2proxy_3d_native_c(
            loc_pw,
            c_inv_t,
            s_inv_t,
            c_half,
            s_half,
            n_proxy=solver.n_proxy,
            out=out,
            accumulate=accumulate,
            pool=pool,
        )
    return tensor_contract_nd_native_c(
        loc_pw,
        lp.pw2proxy_mats,
        out=out,
        out_dtype=solver.proxy_dtype,
        accumulate=accumulate,
    )


def _load_leaf_chunk_host(
    solver: Any,
    charges_tree: np.ndarray,
    weights_tree: np.ndarray | None,
    gidx_slice: np.ndarray,
    leaf_pos_slice: np.ndarray | None,
    leaf_f16: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    if leaf_f16 is not None and leaf_pos_slice is not None:
        bits_h, scales_h = leaf_f16
        f_out = gather_unpack_fp16_boxes_native_c(bits_h, scales_h, leaf_pos_slice)
        if weights_tree is not None:
            w_sub = gather_leaf_particles_native_c(
                weights_tree.reshape(1, solver.n_pts), gidx_slice
            )
            if solver.n_in == 1:
                f_out *= w_sub
            else:
                f_out *= w_sub[:, 0:1, :]
        return f_out
    return gather_leaf_particles_native_c(
        charges_tree, gidx_slice, weights=weights_tree
    )


def eval_dmk_solver_native_c(
    solver: Any,
    charges: cla.Array | np.ndarray,
    *,
    q_weights: cla.Array | np.ndarray | None = None,
    in_tree_order: bool = False,
    include_local: bool = True,
    return_device: bool = False,
    return_work_dtype: bool | None = None,
    trace_precision: bool | None = None,
    _stage_snapshots: dict[str, np.ndarray] | None = None,
) -> cla.Array | np.ndarray:
    """Execute all 7 stages of :class:`DMKBoxTreeSolver` in Loopty Native-C."""
    st = _get_dmk_native_c_state(solver)
    eff_return_work = (
        solver.return_work_dtype
        if return_work_dtype is None
        else bool(return_work_dtype)
    )
    active_trace = (
        solver.trace_precision if trace_precision is None else bool(trace_precision)
    ) and _stage_snapshots is None
    snaps: dict[str, np.ndarray] | None = (
        _stage_snapshots
        if _stage_snapshots is not None
        else ({} if active_trace else None)
    )

    is_1d_input = False
    q_in: Any = charges if _is_cl_array(charges) else np.asarray(charges)
    in_dtype_orig = np.dtype(q_in.dtype)
    if q_in.ndim == 1:
        if solver.n_in != 1:
            raise ValueError(f"1D charges require n_in=1, got n_in={solver.n_in}")
        is_1d_input = True
        q_in = q_in.reshape(1, solver.n_pts)

    # Dynamic-range / overflow safety guard for host inputs in narrow modes
    if (
        not _is_cl_array(q_in)
        and solver.precision_mode in ("fp16", "fp32", "mixed")
        and _stage_snapshots is None
    ):
        dr = solver.precision_policy.check_dynamic_range(q_in, per_box=True)
        solver._last_safety_margin = dr.safety_margin
        if solver.precision_policy.allow_fallback:
            need_fp64 = (not dr.fp32_safe) and dr.reason != "nonfinite_values"
            need_fp32 = (
                solver.precision_mode == "fp16" and not dr.fp16_safe and dr.fp32_safe
            )
            if need_fp64 or need_fp32:
                fb_mode = "fp64" if need_fp64 else "fp32"
                fb_solver = (
                    solver._get_fp64_trace_ref_solver()
                    if need_fp64
                    else solver._get_fp32_fallback_solver()
                )
                fb_rep = resolve_precision(
                    fb_mode,
                    eps=solver.precision_report.eps,
                    has_fp16=False,
                    is_complex=solver.is_complex,
                    policy=solver.precision_policy,
                )
                fb_report = PrecisionReport(
                    requested=solver.precision_report.requested,
                    resolved=fb_rep.resolved,
                    work_real_dtype=fb_rep.work_real_dtype,
                    work_complex_dtype=fb_rep.work_complex_dtype,
                    storage_dtype=fb_rep.storage_dtype,
                    vram_ratio_vs_fp64=fb_rep.vram_ratio_vs_fp64,
                    stage_dtypes=fb_rep.stage_dtypes,
                    eps=solver.precision_report.eps,
                    source="fallback_dynamic_range",
                    dynamic_range_safety_margin=dr.safety_margin,
                    fallback_reason=dr.reason,
                )
                solver.last_precision_trace = PrecisionTrace(
                    report=fb_report,
                    table_bytes=fb_solver.proxy_memory_bytes,
                    fp64_table_bytes=solver.fp64_proxy_memory_bytes,
                    dynamic_range_safety_margin=dr.safety_margin,
                    fallback_reason=dr.reason,
                )
                return fb_solver.evaluate(
                    charges,
                    q_weights=q_weights,
                    in_tree_order=in_tree_order,
                    include_local=include_local,
                    return_device=return_device,
                    return_work_dtype=eff_return_work,
                    trace_precision=False,
                )

    in_is_narrow = in_dtype_orig in (
        np.dtype(np.float16),
        np.dtype(np.float32),
        np.dtype(np.complex64),
    )
    if solver.precision_mode == "fp64" or eff_return_work:
        out_ret_dtype = solver.proxy_dtype
    elif in_is_narrow:
        out_ret_dtype = np.dtype(np.complex64 if solver.is_complex else np.float32)
    else:
        out_ret_dtype = np.dtype(np.complex128 if solver.is_complex else np.float64)

    target_in_dtype = (
        solver.complex_dtype if solver.is_complex else solver.real_dtype
    )
    local_in_dtype = (
        np.dtype(np.complex128 if solver.is_complex else np.float64)
        if solver.precision_mode == "mixed"
        else None
    )
    charges_tree, charges_local_tree = _coerce_to_tree_host(
        solver,
        st,
        q_in,
        in_tree_order=in_tree_order,
        expected_shape=(solver.n_in, solver.n_pts),
        target_dtype=target_in_dtype,
        local_dtype=local_in_dtype,
        name="charges",
    )

    weights_tree: np.ndarray | None = None
    weights_local_tree: np.ndarray | None = None
    if q_weights is not None:
        weights_tree, weights_local_tree = _coerce_to_tree_host(
            solver,
            st,
            q_weights,
            in_tree_order=in_tree_order,
            expected_shape=(solver.n_pts,),
            target_dtype=solver.real_dtype,
            local_dtype=np.dtype(np.float64)
            if solver.precision_mode == "mixed"
            else None,
            name="q_weights",
            flatten_1d=True,
        )
    elif solver.volume_projection:
        weights_tree = st.default_gl_weights

    q_shape = (solver.q_order,) * solver.dim
    bytes_per_leaf_work = (
        2
        * max(solver.n_in, solver.n_out)
        * (max(solver.q_order, solver.n_proxy) ** solver.dim)
        * solver.proxy_dtype.itemsize
    )
    leaf_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_leaf_work))

    # --- Stage 1: P2Proxy + streamed Leaf2Parent ---
    zero_array_native_c(st.proxy_q)
    if st.proxy_q_scales is not None:
        zero_array_native_c(st.proxy_q_scales)

    leaf_f16: tuple[np.ndarray, np.ndarray] | None = None
    if solver._use_fp16_storage and solver.n_leaves > 0:
        raw_leaf = gather_leaf_particles_native_c(charges_tree, st.leaf_gather_idx)
        bits_2d, sc_1d = per_box_rescale_native_c(
            raw_leaf.reshape(solver.n_leaves * solver.n_in, solver.n_q)
        )
        leaf_f16 = (
            bits_2d.reshape(solver.n_leaves, solver.n_in, solver.n_q),
            sc_1d.reshape(solver.n_leaves, solver.n_in),
        )

    if (
        st.stored_leaf_gather_idx is not None
        and st.stored_leaf_proxy_slots is not None
    ):
        for c0 in range(0, solver._n_stored_leaves, leaf_chunk):
            c1 = min(solver._n_stored_leaves, c0 + leaf_chunk)
            leaf_q = _load_leaf_chunk_host(
                solver,
                charges_tree,
                weights_tree,
                st.stored_leaf_gather_idx[c0:c1],
                None if st.stored_leaf_pos is None else st.stored_leaf_pos[c0:c1],
                leaf_f16,
            )
            leaf_proxy_q = tensor_contract_nd_native_c(
                leaf_q.reshape(c1 - c0, solver.n_in, *q_shape), st.p2proxy_mats
            )
            _scatter_proxy_host(
                leaf_proxy_q,
                st.stored_leaf_proxy_slots[c0:c1],
                st.proxy_q,
                st.proxy_q_scales,
                accumulate=False,
            )

    if st.streamed_shared_parent_slots is not None:
        shared_pa = st.streamed_shared_parent_slots
        n_sl = int(shared_pa.size)
        use_oct_factored = (
            solver.dim == 3
            and not solver.is_complex
            and st.streamed_oct_gidx is not None
            and st.m_l2p_stack is not None
        )
        if use_oct_factored:
            assert st.streamed_oct_gidx is not None and st.m_l2p_stack is not None
            bytes_per_pa = (
                max(
                    8 * solver.n_q,
                    4 * solver.q_order * solver.q_order * solver.n_proxy,
                    2 * solver.q_order * solver.n_proxy * solver.n_proxy,
                    solver.n_proxy**3,
                )
                * 2
                * solver.n_in
                * solver.proxy_dtype.itemsize
            )
            oct_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_pa))
            direct_slice = (
                st.streamed_shared_parent_slice
                if not solver._use_fp16_storage
                else None
            )
            q_ord = solver.q_order
            is_fp16_lf = leaf_f16 is not None and st.streamed_oct_lpos is not None
            weighted_lf = weights_tree is not None
            g_oct_lf_knl = _gather_octant_leaves_knl(
                np.dtype(charges_tree.dtype).str, weighted_lf, is_fp16_lf
            )
            for c0 in range(0, n_sl, oct_chunk):
                c1 = min(n_sl, c0 + oct_chunk)
                nb_c = c1 - c0
                out_dt_oct = (
                    np.dtype(np.float32)
                    if is_fp16_lf
                    else np.dtype(charges_tree.dtype)
                )
                in_oct = st.scratch.get(
                    "oct_in_lf",
                    (nb_c, solver.n_in, 2, q_ord, 2, q_ord, 2, q_ord),
                    out_dt_oct,
                )
                sub_gidx = st.streamed_oct_gidx[c0:c1].reshape(
                    nb_c, 8, q_ord, q_ord, q_ord
                )
                if is_fp16_lf:
                    assert leaf_f16 is not None and st.streamed_oct_lpos is not None
                    lb_h, ls_h = leaf_f16
                    kw_lf: dict[str, Any] = {
                        "leaf_bits": lb_h.reshape(
                            solver.n_leaves, solver.n_in, q_ord, q_ord, q_ord
                        ),
                        "leaf_scales": ls_h,
                        "oct_lpos": st.streamed_oct_lpos[c0:c1],
                        "out_oct": in_oct,
                    }
                    if weighted_lf:
                        assert weights_tree is not None
                        kw_lf["weights"] = weights_tree
                        kw_lf["oct_gidx"] = sub_gidx
                    g_oct_lf_knl(**kw_lf)
                elif weighted_lf:
                    assert weights_tree is not None
                    g_oct_lf_knl(
                        values=charges_tree,
                        weights=weights_tree,
                        oct_gidx=sub_gidx,
                        out_oct=in_oct,
                    )
                else:
                    g_oct_lf_knl(
                        values=charges_tree, oct_gidx=sub_gidx, out_oct=in_oct
                    )

                if direct_slice is not None:
                    s0, s1 = direct_slice[0] + c0, direct_slice[0] + c1
                    _octant_coarsen_3d_host(
                        in_oct,
                        st.m_l2p_stack,
                        st.m_l2p_stack_t,
                        q_ord,
                        solver.n_proxy,
                        out=st.proxy_q[s0:s1],
                        pool=st.scratch,
                    )
                else:
                    coarsened_pa = _octant_coarsen_3d_host(
                        in_oct,
                        st.m_l2p_stack,
                        st.m_l2p_stack_t,
                        q_ord,
                        solver.n_proxy,
                        pool=st.scratch,
                    )
                    _scatter_proxy_host(
                        coarsened_pa,
                        shared_pa[c0:c1],
                        st.proxy_q,
                        st.proxy_q_scales,
                        accumulate=False,
                    )
        else:
            active_slots = [
                (slot, gidx, lpos)
                for slot, (gidx, lpos) in enumerate(
                    zip(
                        st.streamed_slot_gather_idx,
                        st.streamed_slot_leaf_pos,
                        strict=True,
                    )
                )
                if gidx is not None
            ]
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                coarsened_accum: np.ndarray | None = None
                for slot, gidx, lpos in active_slots:
                    leaf_q = _load_leaf_chunk_host(
                        solver,
                        charges_tree,
                        weights_tree,
                        gidx[c0:c1],
                        None if lpos is None else lpos[c0:c1],
                        leaf_f16,
                    )
                    coarsened_accum = tensor_contract_nd_native_c(
                        leaf_q.reshape(c1 - c0, solver.n_in, *q_shape),
                        st.leaf2parent_mats[slot],
                        out=coarsened_accum,
                        accumulate=(coarsened_accum is not None),
                    )
                assert coarsened_accum is not None
                _scatter_proxy_host(
                    coarsened_accum,
                    shared_pa[c0:c1],
                    st.proxy_q,
                    st.proxy_q_scales,
                    accumulate=False,
                )
    else:
        for slot, (gidx, pa_slots, lpos) in enumerate(
            zip(
                st.streamed_slot_gather_idx,
                st.streamed_slot_parent_slots,
                st.streamed_slot_leaf_pos,
                strict=True,
            )
        ):
            if gidx is None or pa_slots is None:
                continue
            n_sl = int(pa_slots.size)
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                leaf_q = _load_leaf_chunk_host(
                    solver,
                    charges_tree,
                    weights_tree,
                    gidx[c0:c1],
                    None if lpos is None else lpos[c0:c1],
                    leaf_f16,
                )
                coarsened_q = tensor_contract_nd_native_c(
                    leaf_q.reshape(c1 - c0, solver.n_in, *q_shape),
                    st.leaf2parent_mats[slot],
                )
                _scatter_proxy_host(
                    coarsened_q,
                    pa_slots[c0:c1],
                    st.proxy_q,
                    st.proxy_q_scales,
                    accumulate=True,
                )

    # --- Stage 2: Upward Proxy2Parent ---
    for oct_map in reversed(st.octant_levels):
        if (
            solver.dim == 3
            and not solver.is_complex
            and oct_map.shared_parents is not None
            and oct_map.oct_children is not None
            and st.m_coa_stack is not None
        ):
            shared_pa = oct_map.shared_parents
            n_pa = int(shared_pa.size)
            bytes_per_pa = (
                12 * solver.n_in * (solver.n_proxy**3) * solver.proxy_dtype.itemsize
            )
            oct_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_pa))
            direct_slice = (
                oct_map.shared_parents_slice
                if not solver._use_fp16_storage
                else None
            )
            is_fp16_p = st.proxy_q_scales is not None
            g_oct_knl = _gather_octants_knl(
                np.dtype(st.proxy_q.dtype).str, is_fp16_p
            )
            out_dt_o = (
                np.dtype(np.float32) if is_fp16_p else np.dtype(st.proxy_q.dtype)
            )
            n_p = solver.n_proxy
            for c0 in range(0, n_pa, oct_chunk):
                c1 = min(n_pa, c0 + oct_chunk)
                nb_c = c1 - c0
                in_oct = st.scratch.get(
                    "oct_in_up",
                    (nb_c, solver.n_in, 2, n_p, 2, n_p, 2, n_p),
                    out_dt_o,
                )
                if is_fp16_p:
                    g_oct_knl(
                        src_bits=st.proxy_q,
                        src_scales=st.proxy_q_scales,
                        oct_slots=oct_map.oct_children[c0:c1],
                        out_oct=in_oct,
                    )
                else:
                    g_oct_knl(
                        src_proxy=st.proxy_q,
                        oct_slots=oct_map.oct_children[c0:c1],
                        out_oct=in_oct,
                    )
                if direct_slice is not None:
                    s0, s1 = direct_slice[0] + c0, direct_slice[0] + c1
                    _octant_coarsen_3d_host(
                        in_oct,
                        st.m_coa_stack,
                        st.m_coa_stack_t,
                        n_p,
                        n_p,
                        out=st.proxy_q[s0:s1],
                        pool=st.scratch,
                    )
                else:
                    coarsened_pa = _octant_coarsen_3d_host(
                        in_oct,
                        st.m_coa_stack,
                        st.m_coa_stack_t,
                        n_p,
                        n_p,
                        pool=st.scratch,
                    )
                    _scatter_proxy_host(
                        coarsened_pa,
                        shared_pa[c0:c1],
                        st.proxy_q,
                        st.proxy_q_scales,
                        accumulate=False,
                    )
        elif oct_map.shared_parents is not None:
            accum_up: np.ndarray | None = None
            for slot, ch_arr in enumerate(oct_map.slot_children):
                if ch_arr is None:
                    continue
                child_q = _gather_proxy_host(
                    solver, st.proxy_q, st.proxy_q_scales, ch_arr
                )
                accum_up = tensor_contract_nd_native_c(
                    child_q,
                    st.proxy2parent_mats[slot],
                    out=accum_up,
                    accumulate=(accum_up is not None),
                )
            if accum_up is not None:
                _scatter_proxy_host(
                    accum_up,
                    oct_map.shared_parents,
                    st.proxy_q,
                    st.proxy_q_scales,
                    accumulate=True,
                )
        else:
            for slot, (ch_arr, pa_arr) in enumerate(
                zip(oct_map.slot_children, oct_map.slot_parents, strict=True)
            ):
                if ch_arr is None or pa_arr is None:
                    continue
                child_q = _gather_proxy_host(
                    solver, st.proxy_q, st.proxy_q_scales, ch_arr
                )
                coarsened_q = tensor_contract_nd_native_c(
                    child_q, st.proxy2parent_mats[slot]
                )
                _scatter_proxy_host(
                    coarsened_q,
                    pa_arr,
                    st.proxy_q,
                    st.proxy_q_scales,
                    accumulate=True,
                )

    if snaps is not None:
        snaps["proxy_q_upward"] = _dump_proxy_host(st.proxy_q, st.proxy_q_scales)

    # --- Stage 3 & 4: Root G_root & Multilevel Difference D_ell PW ---
    zero_array_native_c(st.proxy_u)
    if st.proxy_u_scales is not None:
        zero_array_native_c(st.proxy_u_scales)

    rp = st.root_pw_plan
    if solver._use_fp16_storage:
        root_src_p = _gather_proxy_host(
            solver, st.proxy_q, st.proxy_q_scales, st.root_slot
        )
        root_pw_src = _eval_proxy2pw_host(solver, root_src_p, rp)
        root_pw_loc = pw_colleague_translate_native_c(
            root_pw_src,
            rp.symbol,
            rp.shifts_1d,
            rp.csr_starts,
            rp.pair_sbox,
            rp.pair_sids_1d,
        )
        root_loc_p = _eval_pw2proxy_host(solver, root_pw_loc, rp)
        _scatter_proxy_host(
            root_loc_p, st.root_slot, st.proxy_u, st.proxy_u_scales, accumulate=False
        )
    else:
        root_pw_src = _eval_proxy2pw_host(solver, st.proxy_q[0:1], rp)
        root_pw_loc = pw_colleague_translate_native_c(
            root_pw_src,
            rp.symbol,
            rp.shifts_1d,
            rp.csr_starts,
            rp.pair_sbox,
            rp.pair_sids_1d,
        )
        _eval_pw2proxy_host(
            solver, root_pw_loc, rp, out=st.proxy_u[0:1], accumulate=False
        )

    direct_raw = not solver._use_fp16_storage
    for lp in st.diff_pw_plans:
        if lp.n_active == 0 or lp.n_pairs == 0:
            continue
        acc_lvl = lp.level == 0
        if (
            lp.slabs is not None
            and lp.shifts_minus is not None
            and lp.shifts_plus is not None
        ):
            pw_shape = tuple(int(s) for s in lp.symbol.shape[2:])
            box_pw_bytes = (
                solver.n_in
                * int(math.prod(pw_shape))
                * solver.complex_dtype.itemsize
            )
            carry_pw: np.ndarray | None = None
            prev_slab: _PWSlabHost | None = None
            for s_idx, slab in enumerate(lp.slabs):
                n_halo = int(slab.halo_proxy_slots.size)
                overlap_planes = (
                    max(0, prev_slab.halo_stop - slab.halo_start)
                    if (prev_slab is not None and slab.plane_size > 0)
                    else 0
                )
                n_ov = overlap_planes * slab.plane_size
                if carry_pw is not None and 0 < n_ov < n_halo:
                    src_pw = st.scratch.get(
                        "pw_src_slab",
                        (n_halo, solver.n_in, *pw_shape),
                        solver.complex_dtype,
                    )
                    src_pw[:n_ov] = carry_pw
                    carry_pw = None
                    src_new = _gather_proxy_host(
                        solver,
                        st.proxy_q,
                        st.proxy_q_scales,
                        slab.halo_proxy_slots[n_ov:],
                    )
                    _eval_proxy2pw_host(
                        solver,
                        src_new,
                        lp,
                        out_pw=src_pw[n_ov:],
                        pool=st.scratch,
                    )
                else:
                    carry_pw = None
                    src_proxy = _gather_proxy_host(
                        solver, st.proxy_q, st.proxy_q_scales, slab.halo_proxy_slots
                    )
                    src_pw = _eval_proxy2pw_host(
                        solver, src_proxy, lp, pool=st.scratch
                    )

                if s_idx + 1 < len(lp.slabs) and slab.plane_size > 0:
                    nxt_slab = lp.slabs[s_idx + 1]
                    nxt_ov_planes = max(0, slab.halo_stop - nxt_slab.halo_start)
                    nxt_ov = nxt_ov_planes * slab.plane_size
                    if (
                        0 < nxt_ov < n_halo
                        and nxt_ov * box_pw_bytes <= solver.max_workspace_bytes // 2
                    ):
                        carry_pw = st.scratch.get(
                            "pw_carry",
                            (nxt_ov, solver.n_in, *pw_shape),
                            solver.complex_dtype,
                        )
                        np.copyto(carry_pw, src_pw[n_halo - nxt_ov :])

                loc_pw = pw_directional_colleague_translate_native_c(
                    src_pw,
                    lp.symbol,
                    lp.shifts_minus,
                    lp.shifts_plus,
                    slab.nbr_minus,
                    slab.nbr_plus,
                    has_minus=slab.has_minus,
                    has_plus=slab.has_plus,
                    inner_slice=(slab.inner_offset, slab.inner_count),
                    nbr_self_0=slab.nbr_self_0,
                    pool=st.scratch,
                )
                if direct_raw and slab.tgt_slice is not None:
                    _eval_pw2proxy_host(
                        solver,
                        loc_pw,
                        lp,
                        out=st.proxy_u[slab.tgt_slice[0] : slab.tgt_slice[1]],
                        accumulate=acc_lvl,
                        pool=st.scratch,
                    )
                else:
                    loc_proxy = _eval_pw2proxy_host(
                        solver, loc_pw, lp, pool=st.scratch
                    )
                    _scatter_proxy_host(
                        loc_proxy,
                        slab.tgt_proxy_slots,
                        st.proxy_u,
                        st.proxy_u_scales,
                        accumulate=acc_lvl,
                    )
                prev_slab = slab
        elif lp.csr_chunks is not None:
            for ch in lp.csr_chunks:
                src_proxy = _gather_proxy_host(
                    solver, st.proxy_q, st.proxy_q_scales, ch.src_proxy_slots
                )
                src_pw = _eval_proxy2pw_host(solver, src_proxy, lp)
                loc_pw = pw_colleague_translate_native_c(
                    src_pw,
                    lp.symbol,
                    lp.shifts_1d,
                    ch.csr_starts,
                    ch.pair_sbox,
                    ch.pair_sids_1d,
                )
                loc_proxy = _eval_pw2proxy_host(solver, loc_pw, lp)
                _scatter_proxy_host(
                    loc_proxy,
                    ch.tgt_proxy_slots,
                    st.proxy_u,
                    st.proxy_u_scales,
                    accumulate=acc_lvl,
                )
        else:
            if direct_raw and lp.active_slice is not None:
                src_proxy = st.proxy_q[lp.active_slice[0] : lp.active_slice[1]]
            else:
                src_proxy = _gather_proxy_host(
                    solver, st.proxy_q, st.proxy_q_scales, lp.active_boxes
                )
            src_pw = _eval_proxy2pw_host(solver, src_proxy, lp, pool=st.scratch)
            if (
                lp.nbr_minus is not None
                and lp.has_minus is not None
                and lp.nbr_plus is not None
                and lp.has_plus is not None
                and lp.shifts_minus is not None
                and lp.shifts_plus is not None
            ):
                loc_pw = pw_directional_colleague_translate_native_c(
                    src_pw,
                    lp.symbol,
                    lp.shifts_minus,
                    lp.shifts_plus,
                    lp.nbr_minus,
                    lp.nbr_plus,
                    has_minus=lp.has_minus,
                    has_plus=lp.has_plus,
                    pool=st.scratch,
                )
            else:
                loc_pw = pw_colleague_translate_native_c(
                    src_pw,
                    lp.symbol,
                    lp.shifts_1d,
                    lp.csr_starts,
                    lp.pair_sbox,
                    lp.pair_sids_1d,
                )
            if direct_raw and lp.active_slice is not None:
                _eval_pw2proxy_host(
                    solver,
                    loc_pw,
                    lp,
                    out=st.proxy_u[lp.active_slice[0] : lp.active_slice[1]],
                    accumulate=acc_lvl,
                    pool=st.scratch,
                )
            else:
                loc_proxy = _eval_pw2proxy_host(solver, loc_pw, lp, pool=st.scratch)
                _scatter_proxy_host(
                    loc_proxy,
                    lp.active_boxes,
                    st.proxy_u,
                    st.proxy_u_scales,
                    accumulate=acc_lvl,
                )

    if snaps is not None:
        snaps["proxy_u_pw"] = _dump_proxy_host(st.proxy_u, st.proxy_u_scales)

    # --- Stage 5: Downward Parent2Child ---
    for oct_map in st.octant_levels:
        if (
            solver.dim == 3
            and not solver.is_complex
            and oct_map.shared_parents is not None
            and oct_map.oct_children is not None
            and st.m_ref_stack is not None
        ):
            shared_pa = oct_map.shared_parents
            n_pa = int(shared_pa.size)
            bytes_per_pa = (
                12 * solver.n_out * (solver.n_proxy**3) * solver.proxy_dtype.itemsize
            )
            oct_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_pa))
            direct_slice = (
                oct_map.shared_parents_slice
                if not solver._use_fp16_storage
                else None
            )
            is_fp16_u = st.proxy_u_scales is not None
            sc_oct_knl = _scatter_octants_knl(
                np.dtype(st.proxy_u.dtype).str, True, is_fp16_u
            )
            n_p = solver.n_proxy
            for c0 in range(0, n_pa, oct_chunk):
                c1 = min(n_pa, c0 + oct_chunk)
                if direct_slice is not None:
                    parent_u = st.proxy_u[
                        direct_slice[0] + c0 : direct_slice[0] + c1
                    ]
                else:
                    parent_u = _gather_proxy_host(
                        solver, st.proxy_u, st.proxy_u_scales, shared_pa[c0:c1]
                    )
                out_oct = _octant_refine_3d_host(
                    parent_u,
                    st.m_ref_stack,
                    st.m_ref_stack_t,
                    n_p,
                    n_p,
                    pool=st.scratch,
                )
                oct_flat = oct_map.oct_children[c0:c1].reshape(-1)
                if is_fp16_u:
                    sc_oct_knl(
                        in_oct=out_oct,
                        oct_slots=oct_flat,
                        out_bits=st.proxy_u,
                        out_scales=st.proxy_u_scales,
                        n_ch=solver.n_out,
                        n_p=n_p,
                    )
                else:
                    sc_oct_knl(
                        in_oct=out_oct,
                        oct_slots=oct_flat,
                        out_proxy=st.proxy_u,
                        n_ch=solver.n_out,
                        n_p=n_p,
                    )
        elif oct_map.shared_parents is not None:
            parent_u = _gather_proxy_host(
                solver, st.proxy_u, st.proxy_u_scales, oct_map.shared_parents
            )
            for slot, ch_arr in enumerate(oct_map.slot_children):
                if ch_arr is None:
                    continue
                child_u = tensor_contract_nd_native_c(
                    parent_u, st.parent2child_mats[slot]
                )
                _scatter_proxy_host(
                    child_u, ch_arr, st.proxy_u, st.proxy_u_scales, accumulate=True
                )
        else:
            for slot, (ch_arr, pa_arr) in enumerate(
                zip(oct_map.slot_children, oct_map.slot_parents, strict=True)
            ):
                if ch_arr is None or pa_arr is None:
                    continue
                parent_u = _gather_proxy_host(
                    solver, st.proxy_u, st.proxy_u_scales, pa_arr
                )
                child_u = tensor_contract_nd_native_c(
                    parent_u, st.parent2child_mats[slot]
                )
                _scatter_proxy_host(
                    child_u, ch_arr, st.proxy_u, st.proxy_u_scales, accumulate=True
                )

    # --- Stage 6: Proxy2P + streamed Parent2Leaf ---
    out_pot_tree = st.scratch.get(
        "out_pot_tree", (solver.n_out, solver.n_pts), solver.proxy_dtype
    )
    zero_array_native_c(out_pot_tree)

    if (
        st.stored_leaf_gather_idx is not None
        and st.stored_leaf_proxy_slots is not None
    ):
        for c0 in range(0, solver._n_stored_leaves, leaf_chunk):
            c1 = min(solver._n_stored_leaves, c0 + leaf_chunk)
            leaf_proxy_u = _gather_proxy_host(
                solver,
                st.proxy_u,
                st.proxy_u_scales,
                st.stored_leaf_proxy_slots[c0:c1],
            )
            leaf_u = tensor_contract_nd_native_c(leaf_proxy_u, st.proxy2p_mats)
            scatter_add_leaf_particles_native_c(
                leaf_u.reshape(c1 - c0, solver.n_out, solver.n_q),
                st.stored_leaf_gather_idx[c0:c1],
                out_pot_tree,
                accumulate=False,
            )

    if st.streamed_shared_parent_slots is not None:
        shared_pa = st.streamed_shared_parent_slots
        n_sl = int(shared_pa.size)
        use_oct_factored = (
            solver.dim == 3
            and not solver.is_complex
            and st.streamed_oct_gidx is not None
            and st.m_p2l_stack is not None
        )
        if use_oct_factored:
            assert st.streamed_oct_gidx is not None and st.m_p2l_stack is not None
            bytes_per_pa = (
                max(
                    8 * solver.n_q,
                    4 * solver.q_order * solver.q_order * solver.n_proxy,
                    2 * solver.q_order * solver.n_proxy * solver.n_proxy,
                    solver.n_proxy**3,
                )
                * 2
                * solver.n_out
                * solver.proxy_dtype.itemsize
            )
            oct_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_pa))
            direct_slice = (
                st.streamed_shared_parent_slice
                if not solver._use_fp16_storage
                else None
            )
            sc_lf_knl = _scatter_octant_leaves_knl(np.dtype(out_pot_tree.dtype).str)
            q_ord = solver.q_order
            for c0 in range(0, n_sl, oct_chunk):
                c1 = min(n_sl, c0 + oct_chunk)
                nb_c = c1 - c0
                if direct_slice is not None:
                    parent_u = st.proxy_u[
                        direct_slice[0] + c0 : direct_slice[0] + c1
                    ]
                else:
                    parent_u = _gather_proxy_host(
                        solver, st.proxy_u, st.proxy_u_scales, shared_pa[c0:c1]
                    )
                out_oct = _octant_refine_3d_host(
                    parent_u,
                    st.m_p2l_stack,
                    st.m_p2l_stack_t,
                    solver.n_proxy,
                    q_ord,
                    pool=st.scratch,
                )
                sc_lf_knl(
                    in_oct=out_oct,
                    oct_gidx=st.streamed_oct_gidx[c0:c1].reshape(
                        8 * nb_c, q_ord, q_ord, q_ord
                    ),
                    out_pts=out_pot_tree,
                    n_ch=solver.n_out,
                )
        else:
            active_slots_6 = [
                (slot, gidx)
                for slot, gidx in enumerate(st.streamed_slot_gather_idx)
                if gidx is not None
            ]
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                parent_u = _gather_proxy_host(
                    solver, st.proxy_u, st.proxy_u_scales, shared_pa[c0:c1]
                )
                for slot, gidx in active_slots_6:
                    leaf_u = tensor_contract_nd_native_c(
                        parent_u, st.parent2leaf_mats[slot]
                    )
                    scatter_add_leaf_particles_native_c(
                        leaf_u.reshape(c1 - c0, solver.n_out, solver.n_q),
                        gidx[c0:c1],
                        out_pot_tree,
                        accumulate=False,
                    )
    else:
        for slot, (gidx, pa_slots) in enumerate(
            zip(
                st.streamed_slot_gather_idx,
                st.streamed_slot_parent_slots,
                strict=True,
            )
        ):
            if gidx is None or pa_slots is None:
                continue
            n_sl = int(pa_slots.size)
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                parent_u = _gather_proxy_host(
                    solver, st.proxy_u, st.proxy_u_scales, pa_slots[c0:c1]
                )
                leaf_u = tensor_contract_nd_native_c(
                    parent_u, st.parent2leaf_mats[slot]
                )
                scatter_add_leaf_particles_native_c(
                    leaf_u.reshape(c1 - c0, solver.n_out, solver.n_q),
                    gidx[c0:c1],
                    out_pot_tree,
                    accumulate=False,
                )

    if snaps is not None:
        snaps["smooth_potential"] = out_pot_tree.copy()

    if (
        solver.precision_mode == "mixed"
        and np.dtype(out_pot_tree.dtype) != solver.output_accum_dtype
    ):
        out_pot_tree = np.ascontiguousarray(
            out_pot_tree, dtype=solver.output_accum_dtype
        )

    # --- Stage 7: Leaf local residual G_local on List 1 ---
    if include_local:
        if solver.local_evaluator is not None:
            local_charges = (
                charges_local_tree
                if charges_local_tree is not None
                else charges_tree
            )
            local_weights = (
                weights_local_tree
                if (
                    solver.precision_mode == "mixed"
                    and weights_local_tree is not None
                )
                else weights_tree
            )
            use_bare = (
                bool(getattr(solver.local_evaluator, "_accepts_bare_density", False))
                and st.default_gl_weights is not None
                and weights_tree is st.default_gl_weights
            )
            use_fp16 = leaf_f16 is not None and bool(
                getattr(solver.local_evaluator, "_accepts_fp16_leaves", False)
            )
            if bool(getattr(solver.local_evaluator, "_supports_native_c", False)):
                if use_fp16:
                    eval_box_dmk_local_native_c(
                        solver.local_evaluator,
                        solver,
                        local_charges,
                        out_pot_tree,
                        is_bare_density=use_bare,
                        f_leaf_fp16=leaf_f16,
                        weights_tree=weights_tree,
                    )
                elif use_bare:
                    eval_box_dmk_local_native_c(
                        solver.local_evaluator,
                        solver,
                        local_charges,
                        out_pot_tree,
                        is_bare_density=True,
                    )
                else:
                    weighted = (
                        local_charges
                        if local_weights is None
                        else np.ascontiguousarray(
                            local_charges * local_weights[None, :]
                        )
                    )
                    eval_box_dmk_local_native_c(
                        solver.local_evaluator,
                        solver,
                        weighted,
                        out_pot_tree,
                        is_bare_density=False,
                    )
            else:
                # Generic external OpenCL local_evaluator callback fallback
                cla_mod = _require_pyopencl_array()
                q = solver.queue
                if q is None:
                    raise ValueError(
                        "An OpenCL command queue is required for an external OpenCL "
                        "local_evaluator callback."
                    )
                out_dev = cla_mod.to_device(q, out_pot_tree)
                weighted = (
                    local_charges
                    if local_weights is None
                    else np.ascontiguousarray(local_charges * local_weights[None, :])
                )
                w_dev = cla_mod.to_device(q, weighted)
                solver.local_evaluator(solver, w_dev, out_dev, q)
                out_pot_tree = np.ascontiguousarray(out_dev.get(queue=q))
        else:
            if solver.volume_projection:
                raise ValueError(
                    "volume_projection=True requires a volume-consistent "
                    "local_evaluator "
                    "(such as BoxDMKLocalEvaluator) when include_local=True; pass "
                    "include_local=False to evaluate only the smooth volume pass"
                )
            local_q = (
                charges_local_tree
                if charges_local_tree is not None
                else charges_tree
            )
            if weights_tree is not None:
                w_ref = (
                    weights_local_tree
                    if weights_local_tree is not None
                    else weights_tree
                )
                local_q = local_q * w_ref[None, :]
            out_pot_tree = out_pot_tree + solver._eval_local_direct(local_q)

    if snaps is not None:
        snaps["total_potential"] = out_pot_tree.copy()
        if active_trace:
            solver._record_precision_trace(
                snaps,
                charges,
                q_weights=q_weights,
                in_tree_order=in_tree_order,
                include_local=include_local,
                transform=solver.transform,
            )

    if in_tree_order:
        # Return an owned copy so callers never alias the solver's scratch buffer.
        pot_out = out_pot_tree.copy()
    else:
        pot_out = gather_channels_1d_native_c(out_pot_tree, st.sorted_target_ids)
    if np.dtype(pot_out.dtype) != out_ret_dtype:
        pot_out = pot_out.astype(out_ret_dtype, copy=False)
    if is_1d_input and solver.n_out == 1:
        pot_out = pot_out.reshape(solver.n_pts)
    if return_device:
        cla_mod = _require_pyopencl_array()
        if solver.queue is None:
            raise ValueError(
                "return_device=True requires an OpenCL command queue."
            )
        return cla_mod.to_device(solver.queue, np.ascontiguousarray(pot_out))
    return pot_out


# }}}
