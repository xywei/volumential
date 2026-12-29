# SPDX-License-Identifier: MIT
"""Checked OpenCL schedules for ``volumential._runtime.tensor_ops`` kernels."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule

from volumential._runtime.schedule import (
    nat_size_handle,
    next_pow2_at_least,
    parallel_1d,
    parallel_2d,
)
from volumential._runtime.tensor_ops._common import (
    _DEFAULT_PRIVATE_SLICE_CAP,
    T_mat,
    T_out,
    T_work,
    T_x,
    _choose_contract_order,
    _device_3d_box_wg_limits,
    _device_wg_limits,
    _is_complex_dtype,
    _local_mem_budget_bytes,
    _pkg_attr,
    _prev_pow2,
)
from volumential._runtime.tensor_ops.kernels_contract import (
    contract_2d_fwd_program,
    contract_2d_rev_program,
    contract_3d_box_fused,
    contract_3d_fwd_program,
    contract_3d_rev_program,
    contract_3d_slab_fwd_program,
    contract_axis_kernel,
    contract_last_axis_gpu_kernel,
    pack_int_to_inexact_kernel,
    transpose_2d_kernel,
)
from volumential._runtime.tensor_ops.kernels_ops import (
    copy_2d_contiguous_kernel,
    count_indexed_mismatch_kernel,
    count_nonfinite_kernel,
    count_out_of_range_kernel,
    expand_csr_row_ids_kernel,
    gather_boxes_kernel,
    gather_leaf_particles_kernel,
    gather_leaf_particles_weighted_kernel,
    gather_unpack_fp16_boxes_kernel,
    invert_permutation_kernel,
    modulo_int_kernel,
    per_box_absmax_tiled_kernel,
    per_box_quantize_fp16_kernel,
    per_box_unpack_fp16_kernel,
    permute_leaf_factored_kernel,
    permute_leaf_local_kernel,
    scatter_add_leaf_particles_kernel,
    scatter_boxes_kernel,
)


def _make_1d_sched(
    kern: Any, loop: Any, doc: str, *, default_tf: str = "cpu", default_wg: int = 64
):
    """Return a cached 1D checked OpenCL ``Schedule`` builder for *kern*."""

    @lru_cache(maxsize=16)
    def _sched(
        transform_kind: str = default_tf, wg_size: int = default_wg
    ) -> Schedule:
        return parallel_1d(kern, loop, transform_kind, wg_size, allow_auto=False)

    _sched.__doc__ = doc
    return _sched


def _make_2d_sched(
    kern: Any, outer: Any, inner: Any, doc: str, *, extra_group: Any = None
):
    """Return a cached 2D checked OpenCL ``Schedule`` builder for *kern*."""

    @lru_cache(maxsize=64)
    def _sched(
        transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
    ) -> Schedule:
        return parallel_2d(
            kern,
            outer,
            inner,
            transform_kind,
            wg_size,
            outer_wg_size,
            extra_group_loop=extra_group,
            allow_auto=False,
        )

    _sched.__doc__ = doc
    return _sched


_pack_int_to_inexact_schedule = _make_1d_sched(
    pack_int_to_inexact_kernel,
    pack_int_to_inexact_kernel.i,
    "Build a checked OpenCL schedule for ``pack_int_to_inexact_kernel``.",
)


@lru_cache(maxsize=64)
def contract_axis_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``contract_axis_kernel``."""
    k = contract_axis_kernel
    return parallel_2d(
        k,
        k.b,
        k.r,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.o,
        allow_auto=False,
    )


transpose_2d_schedule = _make_2d_sched(
    transpose_2d_kernel,
    transpose_2d_kernel.j,
    transpose_2d_kernel.i,
    "Build a checked OpenCL schedule for ``transpose_2d_kernel``.",
)


@lru_cache(maxsize=64)
def contract_last_axis_gpu_schedule(
    n_in_cap: int, wg_col: int = 32, tile_b: int = 8
) -> Schedule:
    """Build a cooperative ``__local`` GPU schedule for ``inner_size == 1``."""
    cap = int(n_in_cap)
    wc = int(wg_col)
    tb = int(tile_b)
    if cap < 1 or wc < 1 or tb < 1:
        raise ValueError(
            f"n_in_cap, wg_col, and tile_b must be >= 1, got "
            f"{n_in_cap!r}, {wg_col!r}, {tile_b!r}"
        )
    k = contract_last_axis_gpu_kernel
    return (
        Schedule(k, target="opencl")
        .assume(nat_size_handle(k, "n_in") <= cap)
        .split(k.b, tb)
        .contract(k.x_loc, lambda b, p: (b % tb, p), memory="local")
        .split(k.ps, wc)
        .split(k.o, wc)
        .on_groups(k.b.outer, axis=0)
        .on_items(k.ps.inner, k.o.inner, axis=0)
        .on_items(k.b.inner, axis=1)
    )


def _choose_last_axis_gpu_params(
    cl_device: Any,
    outer_size: int,
    n_in: int,
    n_out: int,
    x_itemsize: int,
) -> tuple[int, int, int] | None:
    """Choose ``(n_in_cap, wg_col, tile_b)`` for ``inner_size == 1`` GPU sweeps."""
    if outer_size < 64 or n_in < 2 or n_out < 2 or n_in > 128:
        return None
    max_wg, max_l0, max_l1 = _device_wg_limits(cl_device)
    budget = _pkg_attr("_local_mem_budget_bytes", _local_mem_budget_bytes)(
        cl_device
    )
    if max_wg < 8 or max_l0 < 8 or budget < 1:
        return None
    target_wc = 16 if max(n_in, n_out) <= 16 else 32
    wc = _prev_pow2(min(target_wc, max_wg, max_l0))
    if wc < 1:
        return None
    cap = next_pow2_at_least(n_in, wc)
    if cap > 128:
        return None
    target_tb = 16 if wc <= 16 else 8
    tb = _prev_pow2(min(target_tb, max_wg // wc, max_l1))
    if tb < 1:
        return None
    while tb > 1 and tb * cap * int(x_itemsize) > budget // 2:
        tb //= 2
    if tb * cap * int(x_itemsize) > budget:
        return None
    return cap, wc, tb


def _specialize_contract_program(
    prog_fn: Any,
    tx_t: type,
    tf_t: type,
    tw_t: type,
    tout_t: type,
    shape_in: tuple[int, ...],
    shape_out: tuple[int, ...],
    take_real: bool,
    accumulate: bool,
) -> Any:
    """Specialize a 2D or 3D contraction ``@program`` for shapes and dtypes."""
    kw: dict[str, Any] = {
        "n0": shape_in[0],
        "n1": shape_in[1],
        "m0": shape_out[0],
        "m1": shape_out[1],
        "take_real": take_real,
        "accumulate": accumulate,
    }
    if len(shape_in) == 3:
        kw["n2"] = shape_in[2]
        kw["m2"] = shape_out[2]
    return prog_fn.specialize(
        {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t}, **kw
    )


def _fuse_stages_gpu_local(
    prog: Any,
    batch_loops: tuple[Any, ...],
    shared_arrs: tuple[Any, ...],
    wg0: int,
    wg1: int,
    wg_limits: tuple[int, int, int],
    axis1_loops: tuple[Any, ...] | None = None,
) -> Schedule:
    """Fuse stages with ``__local`` intermediates and optional 2D item mapping."""
    max_wg, max_l0, max_l1 = wg_limits
    if wg0 <= min(max_wg, max_l0):
        sched = Schedule(prog, target="opencl").fuse_stages(
            batch_loops,
            shared=shared_arrs,
            memory="local",
            group_axis=0,
            alias_shared=True,
        )
        if (
            axis1_loops is not None
            and wg1 > 1
            and wg0 * wg1 <= max_wg
            and wg1 <= max_l1
        ):
            sched = sched.on_items(*axis1_loops, axis=1)
        return sched
    ls = _prev_pow2(min(max_wg, max_l0, 64))
    return Schedule(prog, target="opencl").fuse_stages(
        batch_loops,
        shared=shared_arrs,
        memory="local",
        group_axis=0,
        local_size=ls,
        alias_shared=True,
    )


def _fuse_3d_explicit(
    prog: Any,
    stages: tuple[Any, Any, Any],
    t1_memory: str,
    axis0_loops: tuple[Any, Any, Any],
    axis1_loops: tuple[Any, Any, Any],
) -> Schedule:
    """Build an explicit 3-stage fused GPU schedule with ``t0`` in ``__local``."""
    s0, s1, s2 = stages
    return (
        Schedule(prog, target="opencl")
        .fuse(s0.b, s1.b, s2.b)
        .contract(prog.t0, memory="local")
        .contract(prog.t1, memory=t1_memory)
        .on_groups(s0.b, axis=0)
        .on_items(*axis0_loops, axis=0)
        .on_items(*axis1_loops, axis=1)
    )


@lru_cache(maxsize=128)
def _fused_tensor_contract_schedule_cached(
    ndim: int,
    shape_in: tuple[int, ...],
    shape_out: tuple[int, ...],
    tx_name: str,
    tf_name: str,
    tw_name: str,
    tout_name: str,
    take_real: bool,
    accumulate: bool,
    transform_kind: str,
    order: str,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int],
) -> Schedule | None:
    """Build and cache a fused ``__local``/private schedule if within budget."""
    tx_t, tf_t, tw_t, tout_t = (
        np.dtype(nm).type for nm in (tx_name, tf_name, tw_name, tout_name)
    )
    work_itemsize = np.dtype(tw_name).itemsize
    max_wg, max_l0, max_l1 = wg_limits

    def _spec(prog_fn: Any) -> Any:
        return _specialize_contract_program(
            prog_fn,
            tx_t,
            tf_t,
            tw_t,
            tout_t,
            shape_in,
            shape_out,
            take_real,
            accumulate,
        )

    if ndim == 2:
        i0, i1 = shape_in
        o0, o1 = shape_out
        is_rev = order == "rev"
        t0_bytes = (i0 * o1 if is_rev else o0 * i1) * work_itemsize
        if t0_bytes > local_mem_budget:
            return None
        prog = _spec(contract_2d_rev_program if is_rev else contract_2d_fwd_program)
        s0, s1 = (
            (prog.contract_2d_s0_rev, prog.contract_2d_s1_rev)
            if is_rev
            else (prog.contract_2d_s0_fwd, prog.contract_2d_s1_fwd)
        )
        if transform_kind == "cpu":
            return Schedule(prog, target="opencl").fuse_stages(
                (s0.b, s1.b), shared=(prog.t0,), memory="private", group_axis=0
            )
        wg0, wg1 = (o1, max(i0, o0)) if is_rev else (max(i1, o1), o0)
        ax1 = (s0.j0, s1.i0) if is_rev else (s0.i0, s1.i0)
        return _fuse_stages_gpu_local(
            prog, (s0.b, s1.b), (prog.t0,), wg0, wg1, wg_limits, ax1
        )

    # ndim == 3
    i0, i1, i2 = shape_in
    o0, o1, o2 = shape_out
    if transform_kind == "gpu":
        n_in_total, n_out_total = i0 * i1 * i2, o0 * o1 * o2
        is_r2c = not _is_complex_dtype(tx_t) and _is_complex_dtype(tout_t)
        if take_real or (
            not is_r2c and n_in_total >= 512 and n_in_total >= n_out_total
        ):
            return None

    is_rev = order == "rev"
    t0_bytes = (i0 * i1 * o2 if is_rev else o0 * i1 * i2) * work_itemsize
    t1_bytes = (i0 * o1 * o2 if is_rev else o0 * o1 * i2) * work_itemsize
    fits_both = t0_bytes + t1_bytes <= local_mem_budget
    if transform_kind == "cpu" and not fits_both:
        return None

    def _build_3d() -> tuple[Any, Any, Any, Any]:
        p = _spec(contract_3d_rev_program if is_rev else contract_3d_fwd_program)
        s = (
            (p.contract_3d_s0_rev, p.contract_3d_s1_rev, p.contract_3d_s2_rev)
            if is_rev
            else (p.contract_3d_s0_fwd, p.contract_3d_s1_fwd, p.contract_3d_s2_fwd)
        )
        return p, s[0], s[1], s[2]

    if transform_kind == "cpu":
        prog, s0, s1, s2 = _build_3d()
        return Schedule(prog, target="opencl").fuse_stages(
            (s0.b, s1.b, s2.b),
            shared=(prog.t0, prog.t1),
            memory="private",
            group_axis=0,
        )

    if is_rev:
        wg0, wg1 = o2, max(i1, o1)
        fits_2d = (
            wg0 <= min(max_wg, max_l0) and wg1 <= max_l1 and wg0 * wg1 <= max_wg
        )
        if fits_2d and (
            fits_both
            or (
                t0_bytes <= local_mem_budget
                and i0 * work_itemsize <= _DEFAULT_PRIVATE_SLICE_CAP
            )
        ):
            prog, s0, s1, s2 = _build_3d()
            return _fuse_3d_explicit(
                prog,
                (s0, s1, s2),
                "local" if fits_both else "private",
                (s0.i2, s1.i2, s2.i2),
                (s0.j1, s1.i1, s2.i1),
            )
        if not fits_both:
            return None
        prog, s0, s1, s2 = _build_3d()
        return _fuse_stages_gpu_local(
            prog, (s0.b, s1.b, s2.b), (prog.t0, prog.t1), wg0, wg1, wg_limits
        )

    if fits_both:
        prog, s0, s1, s2 = _build_3d()
        return _fuse_stages_gpu_local(
            prog,
            (s0.b, s1.b, s2.b),
            (prog.t0, prog.t1),
            max(i2, o2),
            max(i1, o1),
            wg_limits,
            (s0.j1, s1.i1, s2.i1),
        )
    wg0_p, wg1_p = max(i2, o1), o0
    if (
        t0_bytes <= local_mem_budget
        and wg0_p <= min(max_wg, max_l0)
        and wg1_p <= max_l1
        and wg0_p * wg1_p <= max_wg
        and i2 * work_itemsize <= _DEFAULT_PRIVATE_SLICE_CAP
    ):
        prog, s0, s1, s2 = _build_3d()
        return _fuse_3d_explicit(
            prog,
            (s0, s1, s2),
            "private",
            (s0.j2, s1.i1, s2.i1),
            (s0.i0, s1.i0, s2.i0),
        )
    return None


@lru_cache(maxsize=128)
def _fused_3d_slab_contract_schedule_cached(
    shape_in: tuple[int, int, int],
    shape_out: tuple[int, int, int],
    x_dtype_name: str,
    mat_dtype_name: str,
    work_dtype_name: str,
    out_dtype_name: str,
    take_real: bool,
    accumulate: bool,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int],
) -> Schedule | None:
    """Cached ``(b, i0)``-slab 3D schedule keeping ``t0, t1`` in ``__local``."""
    _i0, i1, i2 = shape_in
    _o0, o1, o2 = shape_out
    tx_t, tf_t, tw_t, tout_t = (
        np.dtype(nm).type
        for nm in (x_dtype_name, mat_dtype_name, work_dtype_name, out_dtype_name)
    )
    work_itemsize = np.dtype(work_dtype_name).itemsize

    slab_budget = min(int(local_mem_budget), 24 * 1024)
    slab_local_bytes = (i1 * i2 + o1 * i2) * work_itemsize
    if slab_local_bytes > slab_budget:
        return None

    max_wg, max_l0, max_l1 = wg_limits
    wg0 = max(i2, o2)
    wg1 = max(i1, o1)
    if wg0 > min(max_wg, max_l0):
        return None

    prog = _specialize_contract_program(
        contract_3d_slab_fwd_program,
        tx_t,
        tf_t,
        tw_t,
        tout_t,
        shape_in,
        shape_out,
        take_real,
        accumulate,
    )
    s0, s1, s2 = (
        prog.contract_3d_s0_fwd,
        prog.contract_3d_s1_fwd,
        prog.contract_3d_s2_fwd_t,
    )
    base = (
        Schedule(prog, target="opencl")
        .fuse(s0.b, s1.b, s2.b)
        .fuse(s0.i0, s1.i0, s2.i0)
        .contract(prog.t0, memory="local")
        .contract(prog.t1, memory="local")
    )
    if wg0 * wg1 <= max_wg and wg1 <= max_l1:
        y0, y1, y2 = s0.j1, s1.i1, s2.i1
    else:
        l1 = min(max_l1, max_wg // wg0)
        if l1 < 1:
            return None
        base = base.split(s0.j1, l1).split(s1.i1, l1).split(s2.i1, l1)
        y0, y1, y2 = s0.j1.inner, s1.i1.inner, s2.i1.inner
    return (
        base.on_groups(s0.b, axis=0)
        .on_groups(s0.i0, axis=1)
        .on_items(s0.j2, s1.j2, s2.i2, axis=0)
        .on_items(y0, y1, y2, axis=1)
    )


def _prepare_fused_contract_args(
    ndim: int,
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    x_dtype: np.dtype | type,
    mat_dtype: np.dtype | type,
    out_dtype: np.dtype | type | None,
    cl_device: Any,
    local_mem_budget: int | None,
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    np.dtype,
    np.dtype,
    np.dtype,
    np.dtype,
    bool,
    int,
]:
    """Validate shapes and resolve dtypes/budget for fused contraction schedules."""
    s_in = tuple(int(v) for v in shape_in)
    s_out = tuple(int(v) for v in shape_out)
    if len(s_in) != ndim or len(s_out) != ndim:
        raise ValueError(f"shape_in and shape_out must have length {ndim}")
    dx, df = np.dtype(x_dtype), np.dtype(mat_dtype)
    dw = np.result_type(dx, df)
    out_dt = np.dtype(out_dtype) if out_dtype is not None else dw
    take_real = _is_complex_dtype(dw) and not _is_complex_dtype(out_dt)
    budget = _pkg_attr("_local_mem_budget_bytes", _local_mem_budget_bytes)(
        cl_device, local_mem_budget
    )
    return s_in, s_out, dx, df, dw, out_dt, bool(take_real), budget


def fused_3d_slab_contract_schedule(
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    cl_device: Any = None,
    local_mem_budget: int | None = None,
) -> Schedule | None:
    """Build a ``(b, i0)``-slab fused GPU 3D schedule with ``<= 24 KiB __local``.

    Eliminates intermediate HBM traffic for 3D DMK ``p2pw``, ``pw2p``, and
    high-order ``q >= 8`` tensor contractions while maintaining ``>= 50%``
    occupancy, 2 barriers total, and zero strided global accesses.
    """
    s_in, s_out, dx, df, dw, out_dt, take_real, budget = (
        _prepare_fused_contract_args(
            3,
            shape_in,
            shape_out,
            x_dtype,
            mat_dtype,
            out_dtype,
            cl_device,
            local_mem_budget,
        )
    )
    return _fused_3d_slab_contract_schedule_cached(
        (s_in[0], s_in[1], s_in[2]),
        (s_out[0], s_out[1], s_out[2]),
        dx.name,
        df.name,
        dw.name,
        out_dt.name,
        take_real,
        bool(accumulate),
        budget,
        _device_wg_limits(cl_device),
    )


def _choose_3d_box_params(
    shape_in: tuple[int, int, int],
    shape_out: tuple[int, int, int],
    work_itemsize: int,
    out_itemsize: int,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    """Choose ``(wg0, l1, tile_m0, n_c0)`` for 1-WG-per-box 3D GPU contraction."""
    _i0, i1, _i2 = shape_in
    o0, o1, o2 = shape_out
    max_wg, max_l0, max_l1, max_l2 = wg_limits
    loc_budget = min(int(local_mem_budget), 24 * 1024)
    t0_bytes = i1 * (o2 + 1) * work_itemsize
    v_bytes = o1 * (o2 + 1) * work_itemsize
    if t0_bytes > loc_budget:
        return None
    if o2 > min(max_wg, max_l0) or o2 < 1 or o1 < 1 or o0 < 1:
        return None

    best: tuple[tuple[int, int, int, int, int], tuple[int, int, int, int]] | None = (
        None
    )
    for wg0 in (3, 2, 1):
        if wg0 > min(max_l2, o0, i1, o1):
            continue
        if wg0 > 1 and t0_bytes + v_bytes > loc_budget:
            continue
        if o2 * wg0 > max_wg:
            continue
        l1 = min(o1, max_l1, max_wg // (o2 * wg0))
        if l1 < 1:
            continue
        r1 = (o1 + l1 - 1) // l1
        if r1 > 2 or (r1 > 1 and wg0 > 1):
            continue
        wg_sz = o2 * l1 * wg0
        if wg_sz < 32:
            continue
        # Leave headroom for acc_j2 + acc_j1_b (and private v_buf when wg0 == 1)
        acc_budget = 96 if wg0 > 1 else 80
        if r1 * out_itemsize > acc_budget:
            continue
        max_r0 = max(1, acc_budget // (r1 * out_itemsize))
        max_tile_m0 = max_r0 * wg0
        if max_tile_m0 >= o0:
            n_c0 = 1
            tile_m0 = o0
        else:
            n_c0 = (o0 + max_tile_m0 - 1) // max_tile_m0
            tile_m0 = (o0 + n_c0 - 1) // n_c0
        if tile_m0 < wg0:
            continue
        r0 = (tile_m0 + wg0 - 1) // wg0
        acc_bytes = r1 * r0 * out_itemsize
        if acc_bytes > acc_budget:
            continue
        score = (r1, n_c0, wg0, acc_bytes, -wg_sz)
        if best is None or score < best[0]:
            best = (score, (wg0, l1, tile_m0, n_c0))
    return None if best is None else best[1]


def _warp_tail_waste(wg_size: int, warp_size: int = 32) -> float:
    """Return fractional idle SIMD lanes on a ``warp_size``-lane GPU warp."""
    padded = ((wg_size + warp_size - 1) // warp_size) * warp_size
    return 1.0 - (wg_size / padded)


def _choose_3d_box_bpw(
    shape_in: tuple[int, int, int],
    shape_out: tuple[int, int, int],
    work_itemsize: int,
    out_itemsize: int,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int, int],
    params: tuple[int, int, int, int],
    requested_bpw: int | str = "auto",
) -> int:
    """Choose multi-box-per-WG packing ``boxes_per_wg`` for 3D box fusion."""
    wg0, l1, _tile_m0, n_c0 = params
    _i0, i1, _i2 = shape_in
    _o0, o1, o2 = shape_out
    max_wg, _max_l0, _max_l1, max_l2 = wg_limits
    if wg0 != 1 or n_c0 != 1 or l1 != o1:
        return 1
    wg_single = o2 * o1
    t0_bytes = i1 * (o2 + 1) * work_itemsize
    loc_cap = min(12 * 1024, max(t0_bytes, int(local_mem_budget) // 2))

    if requested_bpw != "auto":
        bpw_req = int(requested_bpw)
        if bpw_req <= 1:
            return 1
        if (
            bpw_req <= max_l2
            and wg_single * bpw_req <= max_wg
            and bpw_req * t0_bytes <= loc_cap
        ):
            return bpw_req
        return 1

    if wg_single >= 160:
        return 1
    base_waste = _warp_tail_waste(wg_single)
    max_packed_wg = 384 if max_wg >= 512 else 192
    for bpw in (4, 2):
        wg_packed = wg_single * bpw
        if bpw > max_l2 or wg_packed > min(max_wg, max_packed_wg):
            continue
        if bpw * t0_bytes > loc_cap:
            continue
        # On narrow-WG integrated GPUs, avoid oversubscribing FP64 EU groups.
        if max_wg < 512 and out_itemsize >= 8 and wg_packed > 128:
            continue
        if _warp_tail_waste(wg_packed) <= base_waste - 0.03:
            return bpw
    return 1


@lru_cache(maxsize=128)
def _fused_3d_box_contract_plan_cached(
    shape_in: tuple[int, int, int],
    shape_out: tuple[int, int, int],
    x_dtype_name: str,
    mat_dtype_name: str,
    out_dtype_name: str,
    take_real: bool,
    accumulate: bool,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int, int],
    requested_bpw: int | str = 1,
) -> tuple[Schedule, int, int] | None:
    """Cached fused GPU 3D schedule returning ``(schedule, n_c0, boxes_per_wg)``."""
    i0, i1, i2 = shape_in
    o0, o1, o2 = shape_out
    dx, df, do = (
        np.dtype(x_dtype_name),
        np.dtype(mat_dtype_name),
        np.dtype(out_dtype_name),
    )
    params = _choose_3d_box_params(
        shape_in, shape_out, df.itemsize, do.itemsize, local_mem_budget, wg_limits
    )
    if params is None:
        return None
    wg0, l1, tile_m0, n_c0 = params
    bpw = _choose_3d_box_bpw(
        shape_in,
        shape_out,
        df.itemsize,
        do.itemsize,
        local_mem_budget,
        wg_limits,
        params,
        requested_bpw=requested_bpw,
    )
    k = contract_3d_box_fused.specialize(
        {T_x: dx.type, T_mat: df.type, T_out: do.type},
        boxes_per_wg=bpw,
        n0=i0,
        n1=i1,
        n2=i2,
        m0=o0,
        m1=o1,
        m2=o2,
        tile_m0=tile_m0,
        take_real=take_real,
        accumulate=accumulate,
    )
    sched = Schedule(k, target="opencl").contract(
        k.t0, memory="local", pad=(0, 0, 1) if bpw > 1 else (0, 1)
    )
    if wg0 > 1 and bpw == 1:
        sched = sched.contract(k.v_buf, memory="local", pad=(0, 1))
    sched = sched.on_groups(k.b, axis=0).on_items(
        k.i2_z, k.i2_a, k.i2_v, k.i2_c, k.i2_w, axis=0
    )
    if bpw > 1:
        j1_a_1 = k.j1_a
        if i1 > o1:
            sched, j1_a_1 = sched.split(k.j1_a, o1), k.j1_a.inner
        sched = (
            sched.on_items(k.i1_z, j1_a_1, k.i1_v, k.i1_c, k.i1_w, axis=1)
            .on_items(k.bi_z, k.bi_a, k.bi_v, k.bi_c, k.bi_w, axis=2)
            .unroll(k.i0_z)
            .unroll(k.i0_c)
            .unroll(k.i0_w)
        )
        return (sched, n_c0, bpw)

    i1_loops = (k.i1_z, k.i1_v, k.i1_c, k.i1_w)
    if l1 < o1:
        for lp in i1_loops:
            sched = sched.split(lp, l1)
        i1_z_l, i1_v_l, i1_c_l, i1_w_l = (lp.inner for lp in i1_loops)
    else:
        i1_z_l, i1_v_l, i1_c_l, i1_w_l = i1_loops

    if wg0 > 1:
        if i1 <= l1 * wg0:
            sched = sched.split(k.j1_a, wg0)
            j1_a_1, j1_a_2 = k.j1_a.outer, k.j1_a.inner
        else:
            sched = sched.split(k.j1_a, l1 * wg0).split(k.j1_a.inner, wg0)
            j1_a_1, j1_a_2 = k.j1_a.inner.outer, k.j1_a.inner.inner
        sched = (
            sched.split(k.i1_v, wg0)
            .on_items(i1_z_l, j1_a_1, k.i1_v.outer, i1_c_l, i1_w_l, axis=1)
            .split(k.i0_z, wg0)
            .split(k.i0_c, wg0)
            .split(k.i0_w, wg0)
            .on_items(
                k.i0_z.inner,
                j1_a_2,
                k.i1_v.inner,
                k.i0_c.inner,
                k.i0_w.inner,
                axis=2,
            )
            .unroll(k.i0_z.outer)
            .unroll(k.i0_c.outer)
            .unroll(k.i0_w.outer)
        )
    else:
        j1_a_1 = k.j1_a
        if i1 > l1:
            sched, j1_a_1 = sched.split(k.j1_a, l1), k.j1_a.inner
        sched = (
            sched.on_items(i1_z_l, j1_a_1, i1_v_l, i1_c_l, i1_w_l, axis=1)
            .unroll(k.i0_z)
            .unroll(k.i0_c)
            .unroll(k.i0_w)
        )
    if l1 < o1:
        for lp in i1_loops:
            sched = sched.unroll(lp.outer)
    return (sched, n_c0, 1)


def fused_3d_box_contract_spec(
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    cl_device: Any = None,
    local_mem_budget: int | None = None,
    boxes_per_wg: int | str = "auto",
) -> tuple[Schedule, int, int] | None:
    """Build a fused GPU 3D schedule returning ``(schedule, n_c0, boxes_per_wg)``.

    With ``boxes_per_wg="auto"``, packs 2 or 4 boxes per work-group on small-WG
    shapes to minimize GPU warp-tail waste while keeping ``__local <= 12 KiB``,
    ``__private <= 128 B``, and zero high-severity cost-model warnings.
    """
    s_in, s_out, dx, df, dw, out_dt, take_real, budget = (
        _prepare_fused_contract_args(
            3,
            shape_in,
            shape_out,
            x_dtype,
            mat_dtype,
            out_dtype,
            cl_device,
            local_mem_budget,
        )
    )
    if dw != df:
        return None
    req_bpw: int | str = (
        "auto" if boxes_per_wg == "auto" else max(1, int(boxes_per_wg))
    )
    return _fused_3d_box_contract_plan_cached(
        (s_in[0], s_in[1], s_in[2]),
        (s_out[0], s_out[1], s_out[2]),
        dx.name,
        df.name,
        out_dt.name,
        take_real,
        bool(accumulate),
        budget,
        _device_3d_box_wg_limits(cl_device),
        req_bpw,
    )


def fused_3d_box_contract_plan(
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    cl_device: Any = None,
    local_mem_budget: int | None = None,
    boxes_per_wg: int | str = 1,
) -> tuple[Schedule, int] | None:
    """Build a 1-WG-per-box (or packed) GPU 3D schedule ``(schedule, n_c0)``.

    Streams each input plane ``x[b, bi, j0, :, :]`` once per box through a padded
    ``(n1, m2 + 1)`` ``__local`` slab (``<= 12 KiB`` across ``q = 6..16``) and
    accumulates axis 0 in unrolled registers (``<= 128 B`` private memory,
    zero strided global accesses, and zero high-severity warnings), eliminating
    the ``m0``-fold HBM read amplification of slab-tiled work-groups.
    """
    spec = fused_3d_box_contract_spec(
        shape_in,
        shape_out,
        x_dtype=x_dtype,
        mat_dtype=mat_dtype,
        out_dtype=out_dtype,
        accumulate=accumulate,
        cl_device=cl_device,
        local_mem_budget=local_mem_budget,
        boxes_per_wg=boxes_per_wg,
    )
    return None if spec is None else (spec[0], spec[1])


def fused_3d_box_contract_schedule(
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    cl_device: Any = None,
    local_mem_budget: int | None = None,
) -> Schedule | None:
    """Build a verified 1-WG-per-box zero-amplification GPU 3D schedule."""
    plan = fused_3d_box_contract_plan(
        shape_in,
        shape_out,
        x_dtype=x_dtype,
        mat_dtype=mat_dtype,
        out_dtype=out_dtype,
        accumulate=accumulate,
        cl_device=cl_device,
        local_mem_budget=local_mem_budget,
    )
    return None if plan is None else plan[0]


def fused_tensor_contract_schedule(
    ndim: int,
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transform_kind: str = "gpu",
    cl_device: Any = None,
    local_mem_budget: int | None = None,
    order: str = "auto",
) -> Schedule | None:
    """Build a verified single-kernel fused ``__local``/private 2D or 3D schedule.

    Returns ``None`` if the intermediate scratchpads exceed the portable
    ``min(32 KiB, local_mem_size // 2)`` budget (or *local_mem_budget*).
    """
    if ndim not in (2, 3):
        raise ValueError(
            f"fused_tensor_contract_schedule supports ndim in (2, 3), got {ndim!r}"
        )
    if transform_kind not in ("cpu", "gpu"):
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    s_in, s_out, dx, df, dw, out_dt, take_real, budget = (
        _prepare_fused_contract_args(
            ndim,
            shape_in,
            shape_out,
            x_dtype,
            mat_dtype,
            out_dtype,
            cl_device,
            local_mem_budget,
        )
    )
    resolved_order = (
        _choose_contract_order(s_in, s_out) if order == "auto" else order
    )
    if resolved_order not in ("fwd", "rev"):
        raise ValueError(f"order must be 'auto', 'fwd', or 'rev', got {order!r}")
    return _fused_tensor_contract_schedule_cached(
        ndim,
        s_in,
        s_out,
        dx.name,
        df.name,
        dw.name,
        out_dt.name,
        take_real,
        bool(accumulate),
        transform_kind,
        resolved_order,
        budget,
        _device_wg_limits(cl_device),
    )


gather_boxes_schedule = _make_2d_sched(
    gather_boxes_kernel,
    gather_boxes_kernel.i,
    gather_boxes_kernel.s,
    "Build a checked OpenCL schedule for ``gather_boxes_kernel``.",
)


scatter_boxes_schedule = _make_2d_sched(
    scatter_boxes_kernel,
    scatter_boxes_kernel.i,
    scatter_boxes_kernel.s,
    "Build a checked OpenCL schedule for ``scatter_boxes_kernel``.",
)


@lru_cache(maxsize=64)
def gather_leaf_particles_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    weighted: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for leaf-particle gather kernels."""
    k = (
        gather_leaf_particles_weighted_kernel
        if weighted
        else gather_leaf_particles_kernel
    )
    return parallel_2d(
        k, k.leaf, k.m, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


scatter_add_leaf_particles_schedule = _make_2d_sched(
    scatter_add_leaf_particles_kernel,
    scatter_add_leaf_particles_kernel.leaf,
    scatter_add_leaf_particles_kernel.m,
    "Build a checked OpenCL schedule for ``scatter_add_leaf_particles_kernel``.",
)


copy_2d_contiguous_schedule = _make_2d_sched(
    copy_2d_contiguous_kernel,
    copy_2d_contiguous_kernel.i,
    copy_2d_contiguous_kernel.j,
    "Build a checked OpenCL schedule for ``copy_2d_contiguous_kernel``.",
)


invert_permutation_schedule = _make_1d_sched(
    invert_permutation_kernel,
    invert_permutation_kernel.i,
    "Build a checked OpenCL schedule for ``invert_permutation_kernel``.",
)


count_out_of_range_schedule = _make_1d_sched(
    count_out_of_range_kernel,
    count_out_of_range_kernel.b,
    "Build a checked OpenCL schedule for ``count_out_of_range_kernel``.",
)


count_indexed_mismatch_schedule = _make_1d_sched(
    count_indexed_mismatch_kernel,
    count_indexed_mismatch_kernel.b,
    "Build a checked OpenCL schedule for ``count_indexed_mismatch_kernel``.",
)


count_nonfinite_schedule = _make_1d_sched(
    count_nonfinite_kernel,
    count_nonfinite_kernel.b,
    "Build a checked OpenCL schedule for ``count_nonfinite_kernel``.",
)


modulo_int_schedule = _make_1d_sched(
    modulo_int_kernel,
    modulo_int_kernel.i,
    "Build a checked OpenCL schedule for ``modulo_int_kernel``.",
)


expand_csr_row_ids_schedule = _make_1d_sched(
    expand_csr_row_ids_kernel,
    expand_csr_row_ids_kernel.r,
    "Build a checked OpenCL schedule for ``expand_csr_row_ids_kernel``.",
)


permute_leaf_local_schedule = _make_2d_sched(
    permute_leaf_local_kernel,
    permute_leaf_local_kernel.leaf,
    permute_leaf_local_kernel.q,
    "Build a checked OpenCL schedule for ``permute_leaf_local_kernel``.",
)


permute_leaf_factored_schedule = _make_2d_sched(
    permute_leaf_factored_kernel,
    permute_leaf_factored_kernel.leaf,
    permute_leaf_factored_kernel.q,
    "Build a checked OpenCL schedule for ``permute_leaf_factored_kernel``.",
)


@lru_cache(maxsize=32)
def per_box_absmax_schedule(
    transform_kind: str, tile_w: int = 16, n_sub: int = 4
) -> Schedule:
    """Build a checked OpenCL schedule for ``per_box_absmax_tiled_kernel``."""
    k = per_box_absmax_tiled_kernel.specialize(tile_w=int(tile_w), n_sub=int(n_sub))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .contract(k.tile_max, memory="local", pad=(0, 0, 1))
            .on_groups(k.bt, axis=0)
            .on_items(k.lane, k.bo, axis=0)
            .on_items(k.sub, k.sub_o, axis=1)
        )
    return (
        Schedule(k, target="opencl")
        .contract(k.tile_max, memory="private")
        .on_groups(k.bt, axis=0)
    )


per_box_quantize_fp16_schedule = _make_2d_sched(
    per_box_quantize_fp16_kernel,
    per_box_quantize_fp16_kernel.b,
    per_box_quantize_fp16_kernel.j,
    "Build a checked OpenCL schedule for ``per_box_quantize_fp16_kernel``.",
)


@lru_cache(maxsize=32)
def per_box_unpack_fp16_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for ``per_box_unpack_fp16_kernel``."""
    k = per_box_unpack_fp16_kernel.specialize(accumulate=bool(accumulate))
    return parallel_2d(
        k, k.b, k.j, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=32)
def gather_unpack_fp16_boxes_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for ``gather_unpack_fp16_boxes_kernel``."""
    k = gather_unpack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
    return parallel_2d(
        k,
        k.i,
        k.j,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.c,
        allow_auto=False,
    )
