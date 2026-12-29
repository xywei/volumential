# SPDX-License-Identifier: MIT
"""Checked OpenCL schedules for fast DMK plane-wave, FP16, and octant kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from loopty import Schedule

from volumential._runtime.schedule import parallel_1d, parallel_2d
from volumential.dmk.fast_ops._pw_kernels import (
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
)
from volumential.dmk.fast_ops._tree_kernels import (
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
    scatter_pack_fp16_boxes_kernel,
    transpose_3d_batch_kernel,
)


def _gpu_3d_sym_sched(
    k: Any, outer: Any, g1: Any, g0: Any, inner: Any, wg: int, out_wg: int
) -> Schedule:
    """Build a 3-group-axis coalesced GPU schedule for symmetric PW kernels."""
    sched = Schedule(k, target="opencl")
    if wg == 1 and out_wg > 1:
        return (
            sched.split(outer, out_wg)
            .on_groups(outer.outer, axis=2)
            .on_items(outer.inner, axis=0)
            .on_groups(g1, axis=1)
            .on_groups(g0, axis=0)
        )
    if out_wg > 1:
        return (
            sched.split(outer, out_wg)
            .on_groups(outer.outer, axis=2)
            .on_items(outer.inner, axis=1)
            .on_groups(g1, axis=1)
            .on_groups(g0, axis=0)
            .split(inner, wg)
            .on_items(inner.inner, axis=0)
        )
    return (
        sched.on_groups(outer, axis=2)
        .on_groups(g1, axis=1)
        .on_groups(g0, axis=0)
        .split(inner, wg)
        .on_items(inner.inner, axis=0)
    )


@lru_cache(maxsize=64)
def p2pw_sym_ax21_fused_cpu_schedule(
    n_p_val: int, n_nh_val: int, n_full_val: int
) -> Schedule:
    """Build checked CPU schedule for ``p2pw_sym_ax21_fused_cpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = p2pw_sym_ax21_fused_cpu_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def p2pw_sym_ax0_prefold_cpu_schedule(
    n_p_val: int, n_nh_val: int, n_full_val: int
) -> Schedule:
    """Build checked CPU schedule for ``p2pw_sym_ax0_prefold_cpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = p2pw_sym_ax0_prefold_cpu_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw2p_sym_ax0_prefold_cpu_schedule(
    n_p_val: int, n_nh_val: int, n_full_val: int
) -> Schedule:
    """Build checked CPU schedule for ``pw2p_sym_ax0_prefold_cpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = pw2p_sym_ax0_prefold_cpu_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw2p_sym_ax12_fused_cpu_schedule(
    n_p_val: int, n_nh_val: int, n_full_val: int, *, accumulate: bool = False
) -> Schedule:
    """Build checked CPU schedule for ``pw2p_sym_ax12_fused_cpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = pw2p_sym_ax12_fused_cpu_kernel.specialize(
        n_p=n_p_val,
        n_pe=n_pe_val,
        n_po=n_po_val,
        n_nh=n_nh_val,
        n_full=n_full_val,
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def p2pw_sym_real_half_schedule(
    n_p_val: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``p2pw_sym_real_half_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = p2pw_sym_real_half_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val
    )
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.o,
            k.m,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.b,
            allow_auto=False,
        )
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.out_re, over=k.m)
        .expand_reduction(k.out_im, over=k.m)
        .on_groups(k.b)
    )


@lru_cache(maxsize=64)
def p2pw_sym_planar_full_gpu_schedule(
    n_p_val: int,
    n_nh_val: int,
    n_full_val: int,
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    to_cplx: bool = False,
) -> Schedule:
    """Build checked schedule for ``p2pw_sym_planar_{full,to_cplx}_gpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    base = (
        p2pw_sym_planar_to_cplx_gpu_kernel
        if to_cplx
        else p2pw_sym_planar_full_gpu_kernel
    )
    k = base.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    if transform_kind == "gpu":
        return _gpu_3d_sym_sched(k, k.b, k.o, k.m, k.r, wg_size, outer_wg_size)
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw2p_sym_full_gpu_schedule(
    n_p_val: int,
    n_nh_val: int,
    n_full_val: int,
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    from_cplx: bool = False,
) -> Schedule:
    """Build checked GPU schedule for ``pw2p_sym_*_gpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    base = (
        pw2p_sym_cplx_to_planar_gpu_kernel
        if from_cplx
        else pw2p_sym_planar_full_gpu_kernel
    )
    k = base.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    if transform_kind == "gpu":
        return _gpu_3d_sym_sched(k, k.b, k.o, k.pe, k.r, wg_size, outer_wg_size)
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw2p_sym_half_real_schedule(
    n_p_val: int,
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``pw2p_sym_half_real_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = pw2p_sym_half_real_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, accumulate=bool(accumulate)
    )
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.o,
            k.pe,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.b,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=32)
def scatter_pack_fp16_boxes_schedule(
    transform_kind: str, wg_size: int = 1, *, accumulate: bool = False
) -> Schedule:
    """Build checked OpenCL schedule for ``scatter_pack_fp16_boxes_kernel``."""
    k = scatter_pack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
    return parallel_1d(k, k.i, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=32)
def transpose_3d_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``transpose_3d_batch_kernel``."""
    k = transpose_3d_batch_kernel
    return parallel_2d(
        k,
        k.j,
        k.i,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.m,
        allow_auto=False,
    )


@lru_cache(maxsize=16)
def dmk_real_contract_mid_cpu_schedule() -> Schedule:
    """Build checked vectorized CPU schedule for ``dmk_real_contract_mid_cpu``."""
    k = dmk_real_contract_mid_cpu_kernel
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.out, over=k.r)
        .on_groups(k.b, axis=2)
        .on_groups(k.o, axis=1)
        .on_groups(k.m, axis=0)
    )


@lru_cache(maxsize=16)
def dmk_real_contract_last_cpu_schedule() -> Schedule:
    """Build checked vectorized CPU schedule for ``dmk_real_contract_last_cpu``."""
    k = dmk_real_contract_last_cpu_kernel
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.out, over=k.m)
        .split(k.o, 8)
        .on_groups(k.b, axis=1)
        .on_groups(k.o.outer, axis=0)
    )


@lru_cache(maxsize=32)
def dmk_gather_octants_3d_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_gather_octants_3d[_fp16]_kernel``."""
    k = dmk_gather_octants_3d_fp16_kernel if fp16 else dmk_gather_octants_3d_kernel
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.b,
            k.i2,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.s0,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=32)
def dmk_scatter_octants_3d_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = True,
    fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_scatter_octants_3d[_fp16]_kernel``."""
    if fp16:
        k = dmk_scatter_octants_3d_fp16_kernel.specialize(
            accumulate=bool(accumulate)
        )
        return parallel_1d(k, k.idx, transform_kind, wg_size, allow_auto=False)
    k = dmk_scatter_octants_3d_kernel.specialize(accumulate=bool(accumulate))
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.idx,
            k.i2,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.i0,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.idx)


@lru_cache(maxsize=32)
def dmk_gather_octant_leaves_3d_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    weighted: bool = True,
    fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_gather_octant_leaves_3d*`` kernels."""
    if fp16:
        k = (
            dmk_gather_octant_leaves_3d_fp16_kernel
            if weighted
            else dmk_gather_octant_leaves_3d_fp16_unweighted_kernel
        )
    else:
        k = (
            dmk_gather_octant_leaves_3d_kernel
            if weighted
            else dmk_gather_octant_leaves_3d_unweighted_kernel
        )
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.b,
            k.i2,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.s0,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=32)
def dmk_scatter_octant_leaves_3d_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_scatter_octant_leaves_3d_kernel``."""
    k = dmk_scatter_octant_leaves_3d_kernel
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.idx,
            k.i2,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.i0,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.idx)
