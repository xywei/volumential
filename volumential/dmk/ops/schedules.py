# SPDX-License-Identifier: MIT
"""Checked CPU and GPU Loopty schedules for all DMK kernels."""

from __future__ import annotations

from functools import lru_cache

from loopty import Schedule

from volumential._runtime.schedule import parallel_1d, parallel_2d
from volumential.dmk.ops._common import (
    _gpu_3d_group_schedule,
    _pw_axis_shift_schedule_impl,
    _sog_sweep_schedule_impl,
    _validate_transform,
)
from volumential.dmk.ops._kernels_pw import (
    dmk_fill_contiguous_leaf_weights_kernel,
    dmk_fill_uniform_leaf_gather_kernel,
    dmk_permute_channels_kernel,
    dmk_verify_uniform_leaf_axis_kernel,
    pw_axis_shift_kernel,
    pw_axis_shift_slice_kernel,
    pw_axis_shift_symbol_batch_kernel,
    pw_axis_shift_symbol_kernel,
    pw_colleague_translate_2d_batch_kernel,
    pw_colleague_translate_2d_kernel,
    pw_colleague_translate_3d_batch_kernel,
    pw_colleague_translate_3d_kernel,
    scale_sog_mats_kernel,
    split_optional_index_kernel,
)
from volumential.dmk.ops._kernels_sog import (
    box_dmk_csr_sog_axis_first_kernel,
    box_dmk_csr_sog_axis_mid_kernel,
    box_dmk_csr_sog_reduce_kernel,
    box_dmk_laplacian_2d_batch_self_kernel,
    box_dmk_laplacian_2d_batch_step_kernel,
    box_dmk_laplacian_2d_self_kernel,
    box_dmk_laplacian_2d_step_kernel,
    box_dmk_laplacian_3d_batch_self_kernel,
    box_dmk_laplacian_3d_batch_step_kernel,
    box_dmk_laplacian_3d_self_kernel,
    box_dmk_laplacian_3d_step_kernel,
    box_dmk_scaled_add_batch_kernel,
    box_dmk_scaled_add_kernel,
    box_dmk_sog_reduce_kernel,
    box_dmk_sog_self_2d_fused_kernel,
    box_dmk_sog_self_3d_fused_kernel,
    box_dmk_sog_self_reduce_kernel,
    box_dmk_sog_self_sweep_first_kernel,
    box_dmk_sog_self_sweep_mid_kernel,
    box_dmk_sog_sweep_first_kernel,
    box_dmk_sog_sweep_mid_kernel,
)


@lru_cache(maxsize=32)
def split_optional_index_schedule(transform_kind: str, wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``split_optional_index_kernel``."""
    return parallel_1d(
        split_optional_index_kernel,
        split_optional_index_kernel.b,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=32)
def scale_sog_mats_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``scale_sog_mats_kernel``."""
    k = scale_sog_mats_kernel
    return parallel_2d(
        k,
        k.i,
        k.j,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.m,
        allow_auto=False,
    )


@lru_cache(maxsize=64)
def pw_colleague_translate_schedule(
    dim: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for 2D/3D ``pw_colleague_translate_*_kernel``.
    """
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = pw_colleague_translate_2d_kernel
        if transform_kind == "gpu":
            return parallel_2d(
                k,
                k.bt,
                k.k1,
                "gpu",
                wg,
                out_wg,
                extra_group_loop=k.k0,
                allow_auto=False,
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    if dim == 3:
        k = pw_colleague_translate_3d_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.k0, k.k1, k.k2, wg, out_wg)
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    raise ValueError(f"pw_colleague_translate supports dim=2 or 3, got {dim}")


@lru_cache(maxsize=64)
def pw_axis_shift_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_kernel``."""
    return _pw_axis_shift_schedule_impl(
        pw_axis_shift_kernel, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def pw_axis_shift_slice_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_slice_kernel``."""
    return _pw_axis_shift_schedule_impl(
        pw_axis_shift_slice_kernel, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def pw_axis_shift_symbol_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_symbol_kernel``."""
    k = pw_axis_shift_symbol_kernel
    return parallel_2d(
        k,
        k.b,
        k.k_ax,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.o,
        allow_auto=False,
    )


@lru_cache(maxsize=64)
def box_dmk_sog_sweep_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    is_first: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_sweep_*_kernel``."""
    k = box_dmk_sog_sweep_first_kernel if is_first else box_dmk_sog_sweep_mid_kernel
    return _sog_sweep_schedule_impl(k, k.bt, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def box_dmk_sog_self_sweep_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    is_first: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_sweep_*_kernel``."""
    k = (
        box_dmk_sog_self_sweep_first_kernel
        if is_first
        else box_dmk_sog_self_sweep_mid_kernel
    )
    return _sog_sweep_schedule_impl(k, k.bt, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def box_dmk_sog_self_fused_schedule(
    dim: int,
    q_order: int,
    *,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
    transposed_a0: bool = False,
    wg0: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_{2d,3d}_fused_kernel``.
    """
    if dim not in (2, 3):
        raise ValueError(f"box_dmk_sog_self supports dim=2 or 3, got {dim!r}")
    if dim == 3 and transform_kind == "gpu" and transposed_a0:
        wg0_int = int(wg0)
        if wg0_int not in (1, 2):
            raise ValueError(f"wg0 must be 1 or 2, got {wg0!r}")
        k = box_dmk_sog_self_3d_fused_kernel.specialize(
            q_ord=int(q_order), accumulate=bool(accumulate), transposed_a0=True
        )
        sched = Schedule(k, target="opencl").contract(
            k.t0, memory="local", pad=(0, 1)
        )
        if wg0_int > 1:
            sched = sched.contract(k.v_buf, memory="local", pad=(0, 1))
        sched = sched.on_groups(k.bt, axis=0).on_items(
            k.i2_z, k.i2_a, k.i2_v, k.i2_c, k.i2_w, axis=0
        )
        if wg0_int > 1:
            return (
                sched.split(k.j1_a, wg0_int)
                .split(k.i1_v, wg0_int)
                .on_items(k.i1_z, k.j1_a.outer, k.i1_v.outer, k.i1_c, k.i1_w, axis=1)
                .split(k.i0_z, wg0_int)
                .split(k.i0_c, wg0_int)
                .split(k.i0_w, wg0_int)
                .on_items(
                    k.i0_z.inner,
                    k.j1_a.inner,
                    k.i1_v.inner,
                    k.i0_c.inner,
                    k.i0_w.inner,
                    axis=2,
                )
                .unroll(k.i0_z.outer)
                .unroll(k.i0_c.outer)
                .unroll(k.i0_w.outer)
            )
        return (
            sched.on_items(k.i1_z, k.j1_a, k.i1_v, k.i1_c, k.i1_w, axis=1)
            .unroll(k.i0_z)
            .unroll(k.i0_c)
            .unroll(k.i0_w)
        )
    base = (
        box_dmk_sog_self_2d_fused_kernel
        if dim == 2
        else box_dmk_sog_self_3d_fused_kernel
    )
    k = base.specialize(q_ord=int(q_order), accumulate=bool(accumulate))
    return parallel_1d(k, k.bt, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def box_dmk_sog_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_reduce_kernel``."""
    k = box_dmk_sog_reduce_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .expand_reduction(k.x_out, over=k.i)
            .on_groups(k.bt)
        )
    return parallel_2d(
        k,
        k.bt,
        k.i,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.o,
        allow_auto=False,
    )


@lru_cache(maxsize=64)
def box_dmk_sog_self_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_reduce_kernel``."""
    k = box_dmk_sog_self_reduce_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .expand_reduction(k.x_out, over=k.i)
            .on_groups(k.bt)
        )
    return parallel_2d(
        k,
        k.bt,
        k.i,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.o,
        allow_auto=False,
    )


@lru_cache(maxsize=64)
def box_dmk_csr_sog_axis_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    is_first: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_csr_sog_axis_*_kernel``."""
    k = (
        box_dmk_csr_sog_axis_first_kernel
        if is_first
        else box_dmk_csr_sog_axis_mid_kernel
    )
    return _sog_sweep_schedule_impl(
        k, k.p_idx, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def box_dmk_csr_sog_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_csr_sog_reduce_kernel``."""
    k = box_dmk_csr_sog_reduce_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .expand_reduction(k.x_out, over=k.ni)
            .on_groups(k.bt)
        )
    return parallel_2d(
        k, k.bt, k.ni, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def box_dmk_laplacian_schedule(
    dim: int,
    transform_kind: str,
    wg_size: int = 1,
    *,
    add_self: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_laplacian_{2d,3d}_*_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = (
            box_dmk_laplacian_2d_self_kernel
            if add_self
            else box_dmk_laplacian_2d_step_kernel
        )
        return parallel_2d(
            k,
            k.bt,
            k.i1,
            transform_kind,
            wg,
            out_wg,
            extra_group_loop=k.i0,
            allow_auto=False,
        )
    if dim == 3:
        k = (
            box_dmk_laplacian_3d_self_kernel
            if add_self
            else box_dmk_laplacian_3d_step_kernel
        )
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.i0, k.i1, k.i2, wg, out_wg)
        return Schedule(k, target="opencl").on_groups(k.bt)
    raise ValueError(f"box_dmk_apply_laplacian_tail supports dim=2 or 3, got {dim}")


@lru_cache(maxsize=64)
def box_dmk_scaled_add_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_scaled_add_kernel``."""
    k = box_dmk_scaled_add_kernel
    return parallel_2d(
        k, k.bt, k.ni, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=16)
def dmk_verify_uniform_leaf_axis_schedule(
    transform_kind: str, wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``dmk_verify_uniform_leaf_axis_kernel``.
    """
    k = dmk_verify_uniform_leaf_axis_kernel
    return parallel_1d(k, k.b, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def dmk_fill_uniform_leaf_gather_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``dmk_fill_uniform_leaf_gather_kernel``.
    """
    k = dmk_fill_uniform_leaf_gather_kernel
    return parallel_2d(
        k, k.b, k.k, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def dmk_fill_contiguous_leaf_weights_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build OpenCL schedule for ``dmk_fill_contiguous_leaf_weights_kernel``."""
    k = dmk_fill_contiguous_leaf_weights_kernel
    return parallel_2d(
        k, k.b, k.k, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def pw_colleague_translate_batch_schedule(
    dim: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for 2D/3D
    ``pw_colleague_translate_*_batch_kernel``.
    """
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = pw_colleague_translate_2d_batch_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.r, k.k0, k.k1, wg, out_wg)
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    if dim == 3:
        k = pw_colleague_translate_3d_batch_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.r, k.k0, k.k2, wg, out_wg)
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    raise ValueError(f"pw_colleague_translate_batch supports dim=2 or 3, got {dim}")


@lru_cache(maxsize=64)
def pw_axis_shift_symbol_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_symbol_batch_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    k = pw_axis_shift_symbol_batch_kernel
    if transform_kind == "gpu":
        return _gpu_3d_group_schedule(k, k.b, k.r, k.o, k.k_ax, wg, out_wg)
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def box_dmk_laplacian_batch_schedule(
    dim: int,
    transform_kind: str,
    wg_size: int = 1,
    *,
    add_self: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build OpenCL schedule for ``box_dmk_laplacian_{2d,3d}_batch_*_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = (
            box_dmk_laplacian_2d_batch_self_kernel
            if add_self
            else box_dmk_laplacian_2d_batch_step_kernel
        )
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.r, k.i0, k.i1, wg, out_wg)
        return Schedule(k, target="opencl").on_groups(k.bt)
    if dim == 3:
        k = (
            box_dmk_laplacian_3d_batch_self_kernel
            if add_self
            else box_dmk_laplacian_3d_batch_step_kernel
        )
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.r, k.i0, k.i2, wg, out_wg)
        return Schedule(k, target="opencl").on_groups(k.bt)
    raise ValueError(
        f"box_dmk_apply_laplacian_tail_batch supports dim=2 or 3, got {dim}"
    )


@lru_cache(maxsize=64)
def box_dmk_scaled_add_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_scaled_add_batch_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    k = box_dmk_scaled_add_batch_kernel
    if transform_kind == "gpu":
        return parallel_2d(
            k, k.bt, k.ni, "gpu", wg, out_wg, extra_group_loop=k.r, allow_auto=False
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


@lru_cache(maxsize=64)
def dmk_permute_channels_schedule(
    transform_kind: str, wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``dmk_permute_channels_kernel``."""
    wg, _ = _validate_transform(transform_kind, wg_size)
    k = dmk_permute_channels_kernel
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.i, wg)
            .on_groups(k.c, axis=1)
            .on_groups(k.i.outer, axis=0)
            .on_items(k.i.inner, axis=0)
        )
    return (
        Schedule(k, target="opencl")
        .split(k.i, 256)
        .on_groups(k.c, axis=1)
        .on_groups(k.i.outer, axis=0)
    )
