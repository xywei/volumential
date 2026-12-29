# SPDX-License-Identifier: MIT
"""Public OpenCL device wrappers for fast DMK plane-wave, FP16, and octant ops."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import (
    attach_event,
    choose_gpu_2d_wg,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.tensor_ops import (
    _launch_with_wg_fallback,
    contract_axis,
)
from volumential.dmk.fast_ops._common import (
    _CPU_SYM_PW_SCRATCH_CAP,
    _require_pyopencl,
)
from volumential.dmk.fast_ops._schedules import (
    dmk_gather_octant_leaves_3d_schedule,
    dmk_gather_octants_3d_schedule,
    dmk_real_contract_last_cpu_schedule,
    dmk_real_contract_mid_cpu_schedule,
    dmk_scatter_octant_leaves_3d_schedule,
    dmk_scatter_octants_3d_schedule,
    p2pw_sym_ax0_prefold_cpu_schedule,
    p2pw_sym_ax21_fused_cpu_schedule,
    p2pw_sym_planar_full_gpu_schedule,
    p2pw_sym_real_half_schedule,
    pw2p_sym_ax0_prefold_cpu_schedule,
    pw2p_sym_ax12_fused_cpu_schedule,
    pw2p_sym_full_gpu_schedule,
    pw2p_sym_half_real_schedule,
    scatter_pack_fp16_boxes_schedule,
    transpose_3d_batch_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _launch_2d_fast(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform_kind: str,
    wg_size: int,
    inner_n: int,
    outer_n: int,
    *,
    wait_for: Sequence[cl.Event] | None,
    **kwargs: Any,
) -> cl.Event:
    """Choose 2D GPU work-group dimensions and launch with WG fallback."""
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg_size, inner_n, outer_n)
        if transform_kind == "gpu"
        else (1, 1)
    )
    return _launch_with_wg_fallback(
        sched_fn,
        queue,
        transform_kind,
        (in_wg, out_wg),
        (1, 1),
        wait_for=wait_for,
        **kwargs,
    )


def dmk_sym_proxy2pw_3d(
    queue: cl.CommandQueue,
    src_proxy_dev: pyopencl.array.Array,
    c_fwd_dev: pyopencl.array.Array,
    s_fwd_dev: pyopencl.array.Array,
    c_fwd_t_dev: pyopencl.array.Array,
    s_fwd_t_dev: pyopencl.array.Array,
    *,
    pw_shape: tuple[int, int, int],
    out_pw_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Evaluate 3D real -> complex symmetric Proxy2PW via even/odd real splitting."""
    cl, cla = _require_pyopencl()
    n_b, n_ch_val = int(src_proxy_dev.shape[0]), int(src_proxy_dev.shape[1])
    n_p_val = int(src_proxy_dev.shape[2])
    n_full_val, _, n_nh_val = pw_shape
    batch_total = n_b * n_ch_val
    real_dt = np.dtype(src_proxy_dev.dtype)
    cplx_dt = np.dtype(
        np.complex64 if real_dt == np.dtype(np.float32) else np.complex128
    )

    out_arr = (
        out_pw_dev
        if out_pw_dev is not None
        else cla.empty(
            queue,
            (n_b, n_ch_val, n_full_val, n_full_val, n_nh_val),
            dtype=cplx_dt,
            allocator=allocator,
        )
    )
    events = collect_events(
        wait_for,
        src_proxy_dev,
        c_fwd_dev,
        s_fwd_dev,
        c_fwd_t_dev,
        s_fwd_t_dev,
        out_arr,
    )
    if batch_total == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    scratch_bytes = (4 * n_p_val * n_nh_val + 4 * n_nh_val) * real_dt.itemsize

    if transform_kind == "cpu" and scratch_bytes <= _CPU_SYM_PW_SCRATCH_CAP:
        t2_re = cla.empty(
            queue,
            (batch_total, n_p_val, n_full_val, n_nh_val),
            dtype=real_dt,
            allocator=allocator,
        )
        t2_im = cla.empty(
            queue,
            (batch_total, n_p_val, n_full_val, n_nh_val),
            dtype=real_dt,
            allocator=allocator,
        )
        e1 = p2pw_sym_ax21_fused_cpu_schedule(n_p_val, n_nh_val, n_full_val).launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            x=src_proxy_dev.reshape(batch_total, n_p_val, n_p_val, n_p_val),
            c_mat_t=c_fwd_t_dev,
            s_mat_t=s_fwd_t_dev,
            c_mat=c_fwd_dev,
            s_mat=s_fwd_dev,
            out_re=t2_re,
            out_im=t2_im,
        )
        e2 = p2pw_sym_ax0_prefold_cpu_schedule(n_p_val, n_nh_val, n_full_val).launch(
            queue,
            wait_for=[e1],
            auto_events=True,
            in_re=t2_re,
            in_im=t2_im,
            c_mat=c_fwd_dev,
            s_mat=s_fwd_dev,
            out_cplx=out_arr.reshape(batch_total, n_full_val, n_full_val, n_nh_val),
        )
        del t2_re, t2_im
        attach_event(out_arr, e2)
        return out_arr, e2

    # Coalesced 3-stage GPU (or huge-P CPU fallback) path
    t1_re = cla.empty(
        queue,
        (batch_total, n_p_val * n_p_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    t1_im = cla.empty(
        queue,
        (batch_total, n_p_val * n_p_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    e1 = _launch_2d_fast(
        lambda kind, iw, ow: p2pw_sym_real_half_schedule(n_p_val, kind, iw, ow),
        queue,
        transform_kind,
        wg_size,
        n_nh_val,
        n_p_val * n_p_val,
        wait_for=events,
        x=src_proxy_dev.reshape(batch_total, n_p_val * n_p_val, n_p_val),
        c_mat_t=c_fwd_t_dev,
        s_mat_t=s_fwd_t_dev,
        out_re=t1_re,
        out_im=t1_im,
    )
    t2_re = cla.empty(
        queue,
        (batch_total, n_p_val, n_full_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    t2_im = cla.empty(
        queue,
        (batch_total, n_p_val, n_full_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    e2 = _launch_2d_fast(
        lambda kind, iw, ow: p2pw_sym_planar_full_gpu_schedule(
            n_p_val, n_nh_val, n_full_val, kind, iw, ow, to_cplx=False
        ),
        queue,
        transform_kind,
        wg_size,
        n_nh_val,
        batch_total,
        wait_for=[e1],
        in_re=t1_re.reshape(batch_total, n_p_val, n_p_val, n_nh_val),
        in_im=t1_im.reshape(batch_total, n_p_val, n_p_val, n_nh_val),
        c_mat=c_fwd_dev,
        s_mat=s_fwd_dev,
        out_re=t2_re,
        out_im=t2_im,
    )
    del t1_re, t1_im
    e3 = _launch_2d_fast(
        lambda kind, iw, ow: p2pw_sym_planar_full_gpu_schedule(
            n_p_val, n_nh_val, n_full_val, kind, iw, ow, to_cplx=True
        ),
        queue,
        transform_kind,
        wg_size,
        n_full_val * n_nh_val,
        batch_total,
        wait_for=[e2],
        in_re=t2_re.reshape(batch_total, 1, n_p_val, n_full_val * n_nh_val),
        in_im=t2_im.reshape(batch_total, 1, n_p_val, n_full_val * n_nh_val),
        c_mat=c_fwd_dev,
        s_mat=s_fwd_dev,
        out_cplx=out_arr.reshape(batch_total, 1, n_full_val, n_full_val * n_nh_val),
    )
    del t2_re, t2_im
    attach_event(out_arr, e3)
    return out_arr, e3


def dmk_sym_pw2proxy_3d(
    queue: cl.CommandQueue,
    loc_pw_dev: pyopencl.array.Array,
    c_inv_t_dev: pyopencl.array.Array,
    s_inv_t_dev: pyopencl.array.Array,
    c_half_dev: pyopencl.array.Array,
    s_half_dev: pyopencl.array.Array,
    *,
    n_proxy: int,
    out_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Evaluate 3D complex -> real symmetric PW2Proxy via even/odd real splitting."""
    cl, cla = _require_pyopencl()
    n_b, n_ch_val = int(loc_pw_dev.shape[0]), int(loc_pw_dev.shape[1])
    n_full_val = int(loc_pw_dev.shape[2])
    n_nh_val = int(loc_pw_dev.shape[4])
    n_p_val = int(n_proxy)
    batch_total = n_b * n_ch_val
    real_dt = np.dtype(c_inv_t_dev.dtype)

    if out_dev is None:
        if accumulate:
            raise ValueError("accumulate=True requires out_dev")
        out_arr = cla.empty(
            queue,
            (n_b, n_ch_val, n_p_val, n_p_val, n_p_val),
            dtype=real_dt,
            allocator=allocator,
        )
    else:
        out_arr = out_dev

    events = collect_events(
        wait_for,
        loc_pw_dev,
        c_inv_t_dev,
        s_inv_t_dev,
        c_half_dev,
        s_half_dev,
        out_arr,
    )
    if batch_total == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    scratch_bytes = (
        4 * n_nh_val * n_nh_val + 2 * n_p_val * n_nh_val
    ) * real_dt.itemsize

    if transform_kind == "cpu" and scratch_bytes <= _CPU_SYM_PW_SCRATCH_CAP:
        t1_re = cla.empty(
            queue,
            (batch_total, n_p_val, n_full_val, n_nh_val),
            dtype=real_dt,
            allocator=allocator,
        )
        t1_im = cla.empty(
            queue,
            (batch_total, n_p_val, n_full_val, n_nh_val),
            dtype=real_dt,
            allocator=allocator,
        )
        e1 = pw2p_sym_ax0_prefold_cpu_schedule(n_p_val, n_nh_val, n_full_val).launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            in_cplx=loc_pw_dev.reshape(
                batch_total, n_full_val, n_full_val, n_nh_val
            ),
            c_inv_t=c_inv_t_dev,
            s_inv_t=s_inv_t_dev,
            out_re=t1_re,
            out_im=t1_im,
        )
        e2 = pw2p_sym_ax12_fused_cpu_schedule(
            n_p_val, n_nh_val, n_full_val, accumulate=bool(accumulate)
        ).launch(
            queue,
            wait_for=[e1],
            auto_events=True,
            in_re=t1_re,
            in_im=t1_im,
            c_inv_t=c_inv_t_dev,
            s_inv_t=s_inv_t_dev,
            c_half=c_half_dev,
            s_half=s_half_dev,
            out_real=out_arr.reshape(batch_total, n_p_val, n_p_val, n_p_val),
        )
        del t1_re, t1_im
        attach_event(out_arr, e2)
        return out_arr, e2

    # Coalesced 3-stage GPU (or huge-P CPU fallback) path
    t1_re = cla.empty(
        queue,
        (batch_total, 1, n_p_val, n_full_val * n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    t1_im = cla.empty(
        queue,
        (batch_total, 1, n_p_val, n_full_val * n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    e1 = _launch_2d_fast(
        lambda kind, iw, ow: pw2p_sym_full_gpu_schedule(
            n_p_val, n_nh_val, n_full_val, kind, iw, ow, from_cplx=True
        ),
        queue,
        transform_kind,
        wg_size,
        n_full_val * n_nh_val,
        batch_total,
        wait_for=events,
        in_cplx=loc_pw_dev.reshape(
            batch_total, 1, n_full_val, n_full_val * n_nh_val
        ),
        c_inv_t=c_inv_t_dev,
        s_inv_t=s_inv_t_dev,
        out_re=t1_re,
        out_im=t1_im,
    )
    t2_re = cla.empty(
        queue,
        (batch_total, n_p_val, n_p_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    t2_im = cla.empty(
        queue,
        (batch_total, n_p_val, n_p_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    e2 = _launch_2d_fast(
        lambda kind, iw, ow: pw2p_sym_full_gpu_schedule(
            n_p_val, n_nh_val, n_full_val, kind, iw, ow, from_cplx=False
        ),
        queue,
        transform_kind,
        wg_size,
        n_nh_val,
        batch_total,
        wait_for=[e1],
        in_re=t1_re.reshape(batch_total, n_p_val, n_full_val, n_nh_val),
        in_im=t1_im.reshape(batch_total, n_p_val, n_full_val, n_nh_val),
        c_inv_t=c_inv_t_dev,
        s_inv_t=s_inv_t_dev,
        out_re=t2_re,
        out_im=t2_im,
    )
    del t1_re, t1_im
    n_pe_val = (n_p_val + 1) // 2
    e3 = _launch_2d_fast(
        lambda kind, iw, ow: pw2p_sym_half_real_schedule(
            n_p_val, kind, iw, ow, accumulate=bool(accumulate)
        ),
        queue,
        transform_kind,
        wg_size,
        n_pe_val,
        n_p_val * n_p_val,
        wait_for=[e2],
        in_re=t2_re.reshape(batch_total, n_p_val * n_p_val, n_nh_val),
        in_im=t2_im.reshape(batch_total, n_p_val * n_p_val, n_nh_val),
        c_half=c_half_dev,
        s_half=s_half_dev,
        out_real=out_arr.reshape(batch_total, n_p_val * n_p_val, n_p_val),
    )
    del t2_re, t2_im
    attach_event(out_arr, e3)
    return out_arr, e3


def scatter_pack_fp16_boxes(
    queue: cl.CommandQueue,
    src_dev: pyopencl.array.Array,
    indices_dev: pyopencl.array.Array,
    out_bits_dev: pyopencl.array.Array,
    out_scales_dev: pyopencl.array.Array,
    *,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Fused indexed box FP16 (optionally accumulating) rescale and scatter."""
    cl, _ = _require_pyopencl()
    src_arr = ensure_contiguous_device(queue, src_dev)
    idx_arr = ensure_contiguous_device(queue, indices_dev, wait_for=wait_for)
    n_sel_val, n_ch_val = int(src_arr.shape[0]), int(src_arr.shape[1])
    n_dst_val = int(out_bits_dev.shape[0])
    n_q_val = int(src_arr.size // max(1, n_sel_val * n_ch_val))
    events = collect_events(wait_for, src_arr, idx_arr, out_bits_dev, out_scales_dev)
    if n_sel_val == 0 or n_ch_val == 0 or n_q_val == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_bits_dev, evt)
        attach_event(out_scales_dev, evt)
        return evt
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        lambda kind, wg: scatter_pack_fp16_boxes_schedule(
            kind, wg, accumulate=bool(accumulate)
        ),
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        checking_once=("indices",),
        src=src_arr.reshape(n_sel_val, n_ch_val, n_q_val),
        indices=idx_arr,
        out_bits=out_bits_dev.reshape(n_dst_val, n_ch_val, n_q_val),
        out_scales=out_scales_dev.reshape(n_dst_val, n_ch_val),
    )
    attach_event(out_bits_dev, evt)
    attach_event(out_scales_dev, evt)
    return evt


def transpose_3d_batch(
    queue: cl.CommandQueue,
    src_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Transpose a batch of ``(M, q, q)`` matrices on device without host sync."""
    cl, cla = _require_pyopencl()
    src_arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
    n_m_val, q0, q1 = (
        int(src_arr.shape[0]),
        int(src_arr.shape[1]),
        int(src_arr.shape[2]),
    )
    out_arr = cla.empty(
        queue, (n_m_val, q1, q0), dtype=src_arr.dtype, allocator=allocator
    )
    events = collect_events(wait_for, src_arr, out_arr)
    if n_m_val == 0 or q0 == 0 or q1 == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_2d_fast(
        transpose_3d_batch_schedule,
        queue,
        transform_kind,
        wg_size,
        q0,
        q1,
        wait_for=events,
        src=src_arr,
        dst=out_arr,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_real_contract_axis(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array,
    mat_dev: pyopencl.array.Array,
    mat_t_dev: pyopencl.array.Array | None,
    n_batch: int,
    outer_per_batch: int,
    n_in_val: int,
    n_out_val: int,
    inner_val: int,
    *,
    out_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Batched real 1D contraction (vectorized CPU or GPU ``contract_axis``)."""
    _, cla = _require_pyopencl()
    transform_kind, _ = resolve_transform_kind(queue, transform)
    if transform_kind == "gpu":
        return contract_axis(
            queue,
            x_dev,
            mat_dev,
            n_batch * outer_per_batch,
            n_in_val,
            n_out_val,
            inner_val,
            out_dev=out_dev,
            transform="gpu",
            wait_for=wait_for,
            allocator=allocator,
        )
    out_arr = (
        out_dev
        if out_dev is not None
        else cla.empty(
            queue,
            (n_batch, outer_per_batch, n_out_val, inner_val)
            if inner_val > 1
            else (n_batch, outer_per_batch, n_out_val),
            dtype=x_dev.dtype,
            allocator=allocator,
        )
    )
    events = collect_events(wait_for, x_dev, mat_dev, mat_t_dev, out_arr)
    if inner_val == 1 and mat_t_dev is not None:
        evt = dmk_real_contract_last_cpu_schedule().launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            x=x_dev.reshape(n_batch, outer_per_batch, n_in_val),
            mat_t=mat_t_dev,
            out=out_arr.reshape(n_batch, outer_per_batch, n_out_val),
        )
    else:
        evt = dmk_real_contract_mid_cpu_schedule().launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            x=x_dev.reshape(n_batch, outer_per_batch, n_in_val, inner_val),
            mat=mat_dev,
            out=out_arr.reshape(n_batch, outer_per_batch, n_out_val, inner_val),
        )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_gather_octants_3d(
    queue: cl.CommandQueue,
    src_proxy_dev: pyopencl.array.Array,
    oct_slots_dev: pyopencl.array.Array,
    *,
    src_scales_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Gather 8 octant children for a parent batch into ``(nb, ch, 2,p,2,p,2,p)``."""
    _, cla = _require_pyopencl()
    n_b = int(oct_slots_dev.shape[0])
    n_ch_val = int(src_proxy_dev.shape[1])
    n_p_val = int(src_proxy_dev.shape[2])
    is_fp16 = src_scales_dev is not None
    out_dt = np.dtype(np.float32) if is_fp16 else np.dtype(src_proxy_dev.dtype)
    out_arr = cla.empty(
        queue,
        (n_b, n_ch_val, 2, n_p_val, 2, n_p_val, 2, n_p_val),
        dtype=out_dt,
        allocator=allocator,
    )
    events = collect_events(
        wait_for, src_proxy_dev, src_scales_dev, oct_slots_dev, out_arr
    )
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    kw: dict[str, Any] = {
        "oct_slots": oct_slots_dev,
        "out_oct": out_arr,
        "checking_once": ("oct_slots",),
    }
    if is_fp16:
        assert src_scales_dev is not None
        kw["src_bits"] = src_proxy_dev
        kw["src_scales"] = src_scales_dev
    else:
        kw["src_proxy"] = src_proxy_dev
    evt = _launch_2d_fast(
        lambda kind, iw, ow: dmk_gather_octants_3d_schedule(
            kind, iw, ow, fp16=is_fp16
        ),
        queue,
        transform_kind,
        wg_size,
        n_p_val,
        n_b,
        wait_for=events,
        **kw,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_scatter_octants_3d(
    queue: cl.CommandQueue,
    in_oct_dev: pyopencl.array.Array,
    oct_slots_dev: pyopencl.array.Array,
    out_proxy_dev: pyopencl.array.Array,
    *,
    out_scales_dev: pyopencl.array.Array | None = None,
    accumulate: bool = True,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Scatter (or add) all 8 octant children from ``(nb, ch, 2, p, 2, p, 2, p)``."""
    n_sel_val = int(oct_slots_dev.size)
    n_ch_val = int(out_proxy_dev.shape[1])
    n_p_val = int(out_proxy_dev.shape[2])
    oct_flat = oct_slots_dev.reshape(n_sel_val)
    is_fp16 = out_scales_dev is not None
    events = collect_events(
        wait_for, in_oct_dev, oct_slots_dev, out_proxy_dev, out_scales_dev
    )
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    if is_fp16:
        assert out_scales_dev is not None
        evt = _launch_with_wg_fallback(
            lambda kind, wg: dmk_scatter_octants_3d_schedule(
                kind, wg, accumulate=bool(accumulate), fp16=True
            ),
            queue,
            transform_kind,
            (wg_size,),
            (1,),
            wait_for=events,
            checking_once=("oct_slots",),
            in_oct=in_oct_dev,
            oct_slots=oct_flat,
            out_bits=out_proxy_dev,
            out_scales=out_scales_dev,
            n_ch=n_ch_val,
            n_p=n_p_val,
        )
        attach_event(out_proxy_dev, evt)
        attach_event(out_scales_dev, evt)
        return evt
    evt = _launch_2d_fast(
        lambda kind, iw, ow: dmk_scatter_octants_3d_schedule(
            kind, iw, ow, accumulate=bool(accumulate), fp16=False
        ),
        queue,
        transform_kind,
        wg_size,
        n_p_val,
        n_sel_val,
        wait_for=events,
        checking_once=("oct_slots",),
        in_oct=in_oct_dev,
        oct_slots=oct_flat,
        out_proxy=out_proxy_dev,
        n_ch=n_ch_val,
        n_p=n_p_val,
    )
    attach_event(out_proxy_dev, evt)
    return evt


def dmk_gather_octant_leaves_3d(
    queue: cl.CommandQueue,
    charges_tree_dev: pyopencl.array.Array,
    weights_tree_dev: pyopencl.array.Array | None,
    oct_gidx_dev: pyopencl.array.Array,
    *,
    q_order: int,
    leaf_f16: tuple[pyopencl.array.Array, pyopencl.array.Array] | None = None,
    oct_lpos_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Gather 8 octant leaves for a parent chunk into ``(nb, ch, 2,q,2,q,2,q)``."""
    _, cla = _require_pyopencl()
    n_b = int(oct_gidx_dev.shape[0])
    n_ch_val = int(charges_tree_dev.shape[0])
    q = int(q_order)
    is_fp16 = leaf_f16 is not None and oct_lpos_dev is not None
    weighted = weights_tree_dev is not None
    out_dt = np.dtype(np.float32) if is_fp16 else np.dtype(charges_tree_dev.dtype)
    out_arr = cla.empty(
        queue, (n_b, n_ch_val, 2, q, 2, q, 2, q), dtype=out_dt, allocator=allocator
    )
    oct_gidx_5d = oct_gidx_dev.reshape(n_b, 8, q, q, q)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    if is_fp16:
        assert leaf_f16 is not None and oct_lpos_dev is not None
        bits_dev, scales_dev = leaf_f16
        n_leaves = int(bits_dev.shape[0])
        if weighted:
            assert weights_tree_dev is not None
            events = collect_events(
                wait_for,
                bits_dev,
                scales_dev,
                oct_lpos_dev,
                weights_tree_dev,
                oct_gidx_dev,
                out_arr,
            )
            evt = _launch_2d_fast(
                lambda kind, iw, ow: dmk_gather_octant_leaves_3d_schedule(
                    kind, iw, ow, weighted=True, fp16=True
                ),
                queue,
                transform_kind,
                wg_size,
                q,
                n_b,
                wait_for=events,
                checking_once=("oct_lpos", "oct_gidx"),
                leaf_bits=bits_dev.reshape(n_leaves, n_ch_val, q, q, q),
                leaf_scales=scales_dev,
                oct_lpos=oct_lpos_dev,
                weights=weights_tree_dev,
                oct_gidx=oct_gidx_5d,
                out_oct=out_arr,
            )
        else:
            events = collect_events(
                wait_for, bits_dev, scales_dev, oct_lpos_dev, out_arr
            )
            evt = _launch_2d_fast(
                lambda kind, iw, ow: dmk_gather_octant_leaves_3d_schedule(
                    kind, iw, ow, weighted=False, fp16=True
                ),
                queue,
                transform_kind,
                wg_size,
                q,
                n_b,
                wait_for=events,
                checking_once=("oct_lpos",),
                leaf_bits=bits_dev.reshape(n_leaves, n_ch_val, q, q, q),
                leaf_scales=scales_dev,
                oct_lpos=oct_lpos_dev,
                out_oct=out_arr,
            )
    elif weighted:
        assert weights_tree_dev is not None
        events = collect_events(
            wait_for, charges_tree_dev, weights_tree_dev, oct_gidx_dev, out_arr
        )
        evt = _launch_2d_fast(
            lambda kind, iw, ow: dmk_gather_octant_leaves_3d_schedule(
                kind, iw, ow, weighted=True, fp16=False
            ),
            queue,
            transform_kind,
            wg_size,
            q,
            n_b,
            wait_for=events,
            checking_once=("oct_gidx",),
            values=charges_tree_dev,
            weights=weights_tree_dev,
            oct_gidx=oct_gidx_5d,
            out_oct=out_arr,
        )
    else:
        events = collect_events(wait_for, charges_tree_dev, oct_gidx_dev, out_arr)
        evt = _launch_2d_fast(
            lambda kind, iw, ow: dmk_gather_octant_leaves_3d_schedule(
                kind, iw, ow, weighted=False, fp16=False
            ),
            queue,
            transform_kind,
            wg_size,
            q,
            n_b,
            wait_for=events,
            checking_once=("oct_gidx",),
            values=charges_tree_dev,
            oct_gidx=oct_gidx_5d,
            out_oct=out_arr,
        )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_scatter_octant_leaves_3d(
    queue: cl.CommandQueue,
    in_oct_dev: pyopencl.array.Array,
    oct_gidx_dev: pyopencl.array.Array,
    out_pot_tree_dev: pyopencl.array.Array,
    *,
    q_order: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Scatter 8 octant leaf potentials from ``(nb, ch, 2,q,2,q,2,q)`` to tree."""
    n_b = int(oct_gidx_dev.shape[0])
    n_ch_val = int(out_pot_tree_dev.shape[0])
    n_sel_val = 8 * n_b
    q = int(q_order)
    events = collect_events(wait_for, in_oct_dev, oct_gidx_dev, out_pot_tree_dev)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_2d_fast(
        dmk_scatter_octant_leaves_3d_schedule,
        queue,
        transform_kind,
        wg_size,
        q,
        n_sel_val,
        wait_for=events,
        checking_once=("oct_gidx",),
        in_oct=in_oct_dev,
        oct_gidx=oct_gidx_dev.reshape(n_sel_val, q, q, q),
        out_pts=out_pot_tree_dev,
        n_ch=n_ch_val,
    )
    attach_event(out_pot_tree_dev, evt)
    return evt
