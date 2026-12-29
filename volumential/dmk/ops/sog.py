# SPDX-License-Identifier: MIT
"""Single-RHS Box-DMK SOG sweep and Laplacian-tail OpenCL launchers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime.device import (
    attach_event,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.tensor_ops import (
    _device_3d_box_wg_limits,
    _local_mem_budget_bytes,
    permute_leaf_local_schedule,
    tensor_contract_nd,
)
from volumential.dmk.fast_ops import transpose_3d_batch
from volumential.dmk.ops._common import (
    _CPU_FUSED_SOG_SELF_CAP,
    _get_sog_transpose_perm_dev,
    _ops_attr,
    _require_pyopencl,
)
from volumential.dmk.ops._launch import (
    _finish_empty_out,
    _launch_2d,
    _prepare_directional_neighbors,
    _resolve_out_buffer,
    _validate_leaf_cube,
)
from volumential.dmk.ops.schedules import (
    box_dmk_csr_sog_axis_schedule,
    box_dmk_csr_sog_reduce_schedule,
    box_dmk_laplacian_schedule,
    box_dmk_scaled_add_schedule,
    box_dmk_sog_reduce_schedule,
    box_dmk_sog_self_fused_schedule,
    box_dmk_sog_self_reduce_schedule,
    box_dmk_sog_self_sweep_schedule,
    box_dmk_sog_sweep_schedule,
    scale_sog_mats_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _run_chunked_sog_sweeps(
    queue: cl.CommandQueue,
    f_arr: pyopencl.array.Array,
    a0_arr: pyopencl.array.Array,
    cw_arr: pyopencl.array.Array,
    out_arr: pyopencl.array.Array,
    *,
    dim: int,
    n_leaves_val: int,
    q_shape: tuple[int, ...],
    q: int,
    n_q_val: int,
    n_m_val: int,
    val_dtype: np.dtype,
    accumulate: bool,
    max_batch_bytes: int,
    transform_kind: str,
    wg_size: int,
    events: list[cl.Event],
    allocator: Any | None,
    n_rhs_val: int = 1,
    am_arr: pyopencl.array.Array | None = None,
    ap_arr: pyopencl.array.Array | None = None,
    nb_m_safe: list[pyopencl.array.Array] | None = None,
    has_m: list[pyopencl.array.Array] | None = None,
    nb_p_safe: list[pyopencl.array.Array] | None = None,
    has_p: list[pyopencl.array.Array] | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Run chunked directional or self-only Box-DMK SOG sweeps + final reduction."""
    _, cla = _require_pyopencl()
    is_dir = am_arr is not None
    bytes_per_m = max(1, n_leaves_val * n_rhs_val * n_q_val * val_dtype.itemsize)
    m_chunk = max(1, min(n_m_val, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_shape = (
        (m_chunk, n_leaves_val, *q_shape)
        if n_rhs_val == 1
        else (m_chunk, n_leaves_val, n_rhs_val, *q_shape)
    )
    buf_a = cla.empty(queue, buf_shape, dtype=val_dtype, allocator=allocator)
    buf_b = (
        cla.empty(queue, buf_shape, dtype=val_dtype, allocator=allocator)
        if dim > 2
        else None
    )

    def _get_or_transpose_dev(
        arr: pyopencl.array.Array,
    ) -> tuple[pyopencl.array.Array, cl.Event | None]:
        cached_t = getattr(arr, "_vol_cached_t3d_dev", None)
        if (
            isinstance(cached_t, cla.Array)
            and cached_t.flags.c_contiguous
            and cached_t.shape == (arr.shape[0], arr.shape[2], arr.shape[1])
            and np.dtype(cached_t.dtype) == np.dtype(arr.dtype)
            and cached_t.context == queue.context
        ):
            return cached_t, None
        return transpose_3d_batch(
            queue,
            arr,
            transform=transform_kind,
            wait_for=events,
            allocator=allocator,
        )

    a0_t_arr, ev_t0 = _get_or_transpose_dev(a0_arr)
    am_t_arr, ev_tm = (
        _get_or_transpose_dev(am_arr) if am_arr is not None else (None, None)
    )
    ap_t_arr, ev_tp = (
        _get_or_transpose_dev(ap_arr) if ap_arr is not None else (None, None)
    )
    tr_evts = [ev for ev in (ev_t0, ev_tm, ev_tp) if ev is not None]
    if tr_evts:
        events = [*events, *tr_evts]
    sweep_sched = (
        _ops_attr("box_dmk_sog_sweep_schedule", box_dmk_sog_sweep_schedule)
        if is_dir
        else _ops_attr(
            "box_dmk_sog_self_sweep_schedule", box_dmk_sog_self_sweep_schedule
        )
    )
    reduce_sched = (
        _ops_attr("box_dmk_sog_reduce_schedule", box_dmk_sog_reduce_schedule)
        if is_dir
        else _ops_attr(
            "box_dmk_sog_self_reduce_schedule", box_dmk_sog_self_reduce_schedule
        )
    )

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m_val, m_chunk):
        m_end = min(n_m_val, m_start + m_chunk)
        mc = m_end - m_start
        cur: pyopencl.array.Array = f_arr

        for ax in range(dim - 1):
            is_first = ax == 0
            n_outer_val, n_inner_val = n_rhs_val * (q**ax), q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            assert dst is not None
            x_in_view = (
                cur.reshape(n_leaves_val, n_outer_val, q, n_inner_val)
                if is_first
                else cur.reshape(mc, n_leaves_val, n_outer_val, q, n_inner_val)
            )
            kw: dict[str, Any] = {
                "x_in": x_in_view,
                "a0": a0_arr[m_start:m_end],
                "x_out": dst.reshape(mc, n_leaves_val, n_outer_val, q, n_inner_val),
            }
            if is_dir:
                assert am_arr is not None and ap_arr is not None
                assert nb_m_safe is not None and has_m is not None
                assert nb_p_safe is not None and has_p is not None
                kw.update(
                    am=am_arr[m_start:m_end],
                    ap=ap_arr[m_start:m_end],
                    nbr_minus=nb_m_safe[ax],
                    has_minus=has_m[ax],
                    nbr_plus=nb_p_safe[ax],
                    has_plus=has_p[ax],
                    checking_once=("nbr_minus", "nbr_plus"),
                )
            last_evt = _launch_2d(
                lambda kind, iw, ow, _first=is_first: sweep_sched(
                    kind, iw, is_first=_first, outer_wg_size=ow
                ),
                queue,
                transform_kind,
                wg_size,
                n_inner_val,
                n_leaves_val,
                wait_for=events,
                **kw,
            )
            cur = dst
            events = [last_evt]

        n_outer_last = n_rhs_val * (q ** (dim - 1))
        kw_r: dict[str, Any] = {
            "x_in": cur.reshape(mc, n_leaves_val, n_outer_last, q),
            "a0": a0_t_arr[m_start:m_end],
            "c_weights": cw_arr[m_start:m_end],
            "x_out": out_arr.reshape(n_leaves_val, n_outer_last, q),
            "accumulate": bool(accumulate) or (m_start > 0),
        }
        if is_dir:
            assert am_t_arr is not None and ap_t_arr is not None
            assert nb_m_safe is not None and has_m is not None
            assert nb_p_safe is not None and has_p is not None
            last_ax = dim - 1
            kw_r.update(
                am=am_t_arr[m_start:m_end],
                ap=ap_t_arr[m_start:m_end],
                nbr_minus=nb_m_safe[last_ax],
                has_minus=has_m[last_ax],
                nbr_plus=nb_p_safe[last_ax],
                has_plus=has_p[last_ax],
                checking_once=("nbr_minus", "nbr_plus"),
            )
        last_evt = _launch_2d(
            reduce_sched,
            queue,
            transform_kind,
            wg_size,
            q,
            n_leaves_val,
            wait_for=events,
            **kw_r,
        )
        events = [last_evt]

    assert last_evt is not None
    attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_directional_sog(
    queue: cl.CommandQueue,
    f_leaf_dev: pyopencl.array.Array | np.ndarray,
    a0_dev: pyopencl.array.Array | np.ndarray,
    am_dev: pyopencl.array.Array | np.ndarray,
    ap_dev: pyopencl.array.Array | np.ndarray,
    c_weights_dev: pyopencl.array.Array | np.ndarray,
    nbr_minus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    nbr_plus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    *,
    has_minus_dev: Sequence[pyopencl.array.Array | np.ndarray] | None = None,
    has_plus_dev: Sequence[pyopencl.array.Array | np.ndarray] | None = None,
    out_leaf_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Evaluate uniform-grid Box-DMK Sum-of-Gaussians via ``dim`` directional sweeps.
    """
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = ensure_contiguous_device(queue, a0_dev, wait_for=wait_for)
    am_arr = ensure_contiguous_device(queue, am_dev, wait_for=wait_for)
    ap_arr = ensure_contiguous_device(queue, ap_dev, wait_for=wait_for)
    cw_arr = ensure_contiguous_device(queue, c_weights_dev, wait_for=wait_for)

    dim, n_leaves_val, q_shape, q, n_q_val, val_dtype = _validate_leaf_cube(f_arr)
    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}")
    n_m_val = int(a0_arr.shape[0])
    if am_arr.shape != (n_m_val, q, q) or ap_arr.shape != (n_m_val, q, q):
        raise ValueError("a0_dev, am_dev, and ap_dev must share shape (M, q, q)")
    if cw_arr.shape != (n_m_val,):
        raise ValueError(
            f"c_weights_dev must have shape ({n_m_val},), got {cw_arr.shape}"
        )
    if any(np.dtype(a.dtype) != val_dtype for a in (a0_arr, am_arr, ap_arr, cw_arr)):
        raise ValueError(
            "all floating-point inputs to box_dmk_directional_sog must share dtype"
        )

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue,
        nbr_minus_dev,
        has_minus_dev,
        dim=dim,
        n_boxes_val=n_leaves_val,
        transform_kind=transform_kind,
        wg_size=wg_size,
        wait_for=wait_for,
        allocator=allocator,
    )
    nb_p_safe, has_p, ev_p = _prepare_directional_neighbors(
        queue,
        nbr_plus_dev,
        has_plus_dev,
        dim=dim,
        n_boxes_val=n_leaves_val,
        transform_kind=transform_kind,
        wg_size=wg_size,
        wait_for=wait_for,
        allocator=allocator,
    )
    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(
            f_arr,
            a0_arr,
            am_arr,
            ap_arr,
            cw_arr,
            *nb_m_safe,
            *nb_p_safe,
            *has_m,
            *has_p,
            *nbr_minus_dev,
            *nbr_plus_dev,
        ),
    )
    assert out_arr is not None

    events = collect_events(
        [*ev_m, *ev_p],
        f_arr,
        a0_arr,
        am_arr,
        ap_arr,
        cw_arr,
        out_arr,
        *nb_m_safe,
        *nb_p_safe,
        *has_m,
        *has_p,
    )
    if n_leaves_val == 0 or n_m_val == 0:
        return _finish_empty_out(
            queue, out_arr, events, fill_zero=not accumulate and n_leaves_val > 0
        )

    return _run_chunked_sog_sweeps(
        queue,
        f_arr,
        a0_arr,
        cw_arr,
        out_arr,
        dim=dim,
        n_leaves_val=n_leaves_val,
        q_shape=q_shape,
        q=q,
        n_q_val=n_q_val,
        n_m_val=n_m_val,
        val_dtype=val_dtype,
        accumulate=accumulate,
        max_batch_bytes=max_batch_bytes,
        transform_kind=transform_kind,
        wg_size=wg_size,
        events=events,
        allocator=allocator,
        am_arr=am_arr,
        ap_arr=ap_arr,
        nb_m_safe=nb_m_safe,
        has_m=has_m,
        nb_p_safe=nb_p_safe,
        has_p=has_p,
    )


def box_dmk_sog_self(
    queue: cl.CommandQueue,
    f_leaf_dev: pyopencl.array.Array | np.ndarray,
    a0_dev: pyopencl.array.Array | np.ndarray,
    c_weights_dev: pyopencl.array.Array | np.ndarray,
    *,
    out_leaf_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Evaluate self-only Box-DMK Sum-of-Gaussians modes with zero neighbor reads."""
    cl, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = ensure_contiguous_device(queue, a0_dev, wait_for=wait_for)
    cw_arr = ensure_contiguous_device(queue, c_weights_dev, wait_for=wait_for)

    dim, n_leaves_val, q_shape, q, n_q_val, val_dtype = _validate_leaf_cube(f_arr)
    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}")
    n_m_val = int(a0_arr.shape[0])
    if cw_arr.shape != (n_m_val,):
        raise ValueError(
            f"c_weights_dev must have shape ({n_m_val},), got {cw_arr.shape}"
        )
    if np.dtype(a0_arr.dtype) != val_dtype or np.dtype(cw_arr.dtype) != val_dtype:
        raise ValueError("all inputs to box_dmk_sog_self must share dtype")

    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(f_arr, a0_arr, cw_arr),
    )
    assert out_arr is not None
    events = collect_events(wait_for, f_arr, a0_arr, cw_arr, out_arr)
    if n_leaves_val == 0 or n_m_val == 0:
        return _finish_empty_out(
            queue, out_arr, events, fill_zero=not accumulate and n_leaves_val > 0
        )

    transform_kind, wg_size = resolve_transform_kind(queue, transform)

    # Fast path 1 (CPU): single fused L1-scratch vectorized kernel across all M
    # modes.
    if (
        transform_kind == "cpu"
        and (dim - 1) * n_q_val * val_dtype.itemsize <= _CPU_FUSED_SOG_SELF_CAP
    ):
        sched = _ops_attr(
            "box_dmk_sog_self_fused_schedule", box_dmk_sog_self_fused_schedule
        )(
            dim, q, accumulate=bool(accumulate), transform_kind="cpu"
        )
        evt = sched.launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            x_in=f_arr,
            a0=a0_arr,
            c_weights=cw_arr,
            x_out=out_arr,
        )
        attach_event(out_arr, evt)
        return out_arr, evt

    # Fast path 2a (GPU 3D): single fused multi-mode 1-WG-per-box kernel across all M
    # modes.
    gpu_budget = _local_mem_budget_bytes(queue.device)
    if transform_kind == "gpu" and dim == 3 and q >= 6:
        max_wg, max_l0, max_l1, max_l2 = _device_3d_box_wg_limits(queue.device)
        chosen_wg0: int | None = None
        if q <= max_l0 and q <= max_l1:
            t0_bytes = q * (q + 1) * val_dtype.itemsize
            for cand_wg0 in (1, 2):
                if (
                    cand_wg0 > max_l2
                    or q * q * cand_wg0 > max_wg
                    or (cand_wg0 > 1 and q < 4)
                ):
                    continue
                priv_est = ((q + cand_wg0 - 1) // cand_wg0 + 3) * val_dtype.itemsize
                loc_est = t0_bytes * (2 if cand_wg0 > 1 else 1)
                if priv_est <= 96 and loc_est <= min(16 * 1024, gpu_budget):
                    chosen_wg0 = cand_wg0
                    break
        if chosen_wg0 is not None:
            cached_t = getattr(a0_arr, "_vol_cached_t3d_dev", None)
            if (
                isinstance(cached_t, cla.Array)
                and cached_t.flags.c_contiguous
                and cached_t.shape == (n_m_val, q, q)
                and np.dtype(cached_t.dtype) == val_dtype
                and cached_t.context == queue.context
            ):
                a0_t_3d = cached_t
                tr_wait = events or None
            else:
                a0_t_flat = cla.empty(
                    queue, (n_m_val, q * q), dtype=val_dtype, allocator=allocator
                )
                tr_evt = _launch_2d(
                    permute_leaf_local_schedule,
                    queue,
                    "gpu",
                    wg_size,
                    q * q,
                    n_m_val,
                    wait_for=events,
                    checking_once=("local_perm",),
                    n_q=q * q,
                    src=a0_arr.reshape(n_m_val, q * q),
                    local_perm=_get_sog_transpose_perm_dev(queue, q),
                    out=a0_t_flat,
                )
                a0_t_3d = a0_t_flat.reshape(n_m_val, q, q)
                tr_wait = [tr_evt]
            sched_gpu = _ops_attr(
                "box_dmk_sog_self_fused_schedule", box_dmk_sog_self_fused_schedule
            )(
                3,
                q,
                accumulate=bool(accumulate),
                transform_kind="gpu",
                transposed_a0=True,
                wg0=chosen_wg0,
            )
            try:
                evt = sched_gpu.launch(
                    queue,
                    wait_for=tr_wait,
                    auto_events=True,
                    x_in=f_arr,
                    a0=a0_t_3d,
                    c_weights=cw_arr,
                    x_out=out_arr,
                )
                attach_event(out_arr, evt)
                return out_arr, evt
            except cl.LogicError as exc:
                if exc.code not in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    raise
            except FaultyCompilerError:
                pass

    # Fast path 2b (GPU 2D or large-q 3D): fused __local tensor_contract_nd per mode.
    if transform_kind == "gpu" and n_q_val * val_dtype.itemsize <= gpu_budget:
        scaled_a0 = cla.empty(
            queue, (n_m_val, q, q), dtype=val_dtype, allocator=allocator
        )
        evt = _launch_2d(
            _ops_attr("scale_sog_mats_schedule", scale_sog_mats_schedule),
            queue,
            "gpu",
            wg_size,
            q,
            q,
            wait_for=events,
            a0=a0_arr,
            c_weights=cw_arr,
            out=scaled_a0,
        )
        cur_wait: list[cl.Event] = [evt]
        for m_idx in range(n_m_val):
            m0, m_rest = scaled_a0[m_idx], a0_arr[m_idx]
            _, evt = tensor_contract_nd(
                queue,
                f_arr,
                (m0, m_rest) if dim == 2 else (m0, m_rest, m_rest),
                out_dev=out_arr,
                accumulate=bool(accumulate) or (m_idx > 0),
                transform="gpu",
                wait_for=cur_wait,
                allocator=allocator,
            )
            cur_wait = [evt]
        attach_event(out_arr, evt)
        return out_arr, evt

    return _run_chunked_sog_sweeps(
        queue,
        f_arr,
        a0_arr,
        cw_arr,
        out_arr,
        dim=dim,
        n_leaves_val=n_leaves_val,
        q_shape=q_shape,
        q=q,
        n_q_val=n_q_val,
        n_m_val=n_m_val,
        val_dtype=val_dtype,
        accumulate=accumulate,
        max_batch_bytes=max_batch_bytes,
        transform_kind=transform_kind,
        wg_size=wg_size,
        events=events,
        allocator=allocator,
    )


def box_dmk_csr_sog(
    queue: cl.CommandQueue,
    f_leaf_dev: pyopencl.array.Array | np.ndarray,
    mats_1d_dev: pyopencl.array.Array | np.ndarray,
    lev_weights_dev: pyopencl.array.Array | np.ndarray,
    csr_starts_dev: pyopencl.array.Array | np.ndarray,
    pair_sbox_dev: pyopencl.array.Array | np.ndarray,
    pair_lev_dev: pyopencl.array.Array | np.ndarray,
    pair_mat_ids_dev: pyopencl.array.Array | np.ndarray,
    *,
    pair_ids_dev: pyopencl.array.Array | None = None,
    out_leaf_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians completely on device."""
    _, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    mats_arr = ensure_contiguous_device(queue, mats_1d_dev, wait_for=wait_for)
    lw_arr = ensure_contiguous_device(queue, lev_weights_dev, wait_for=wait_for)
    starts_arr = ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for)
    plev_arr = ensure_contiguous_device(queue, pair_lev_dev, wait_for=wait_for)
    pmids_arr = ensure_contiguous_device(queue, pair_mat_ids_dev, wait_for=wait_for)

    dim, n_leaves_val, q_shape, q, n_q_val, val_dtype = _validate_leaf_cube(f_arr)
    if mats_arr.ndim != 4 or mats_arr.shape[2:] != (q, q):
        raise ValueError(
            f"mats_1d_dev must have shape (M, n_cases, {q}, {q}), got "
            f"{mats_arr.shape}"
        )
    n_m_val = int(mats_arr.shape[0])
    if lw_arr.ndim != 2 or int(lw_arr.shape[0]) != n_m_val:
        raise ValueError(
            f"lev_weights_dev must have shape ({n_m_val}, n_levs), got "
            f"{lw_arr.shape}"
        )
    if starts_arr.shape != (n_leaves_val + 1,):
        raise ValueError(
            f"csr_starts_dev must have shape ({n_leaves_val + 1},), got "
            f"{starts_arr.shape}"
        )
    n_pairs_val = int(sbox_arr.shape[0])
    if plev_arr.shape != (n_pairs_val,) or pmids_arr.shape != (dim, n_pairs_val):
        raise ValueError(
            f"pair_lev_dev ({plev_arr.shape}) or pair_mat_ids_dev "
            f"({pmids_arr.shape}) "
            f"incompatible with dim={dim}, n_pairs={n_pairs_val}"
        )
    if np.dtype(mats_arr.dtype) != val_dtype or np.dtype(lw_arr.dtype) != val_dtype:
        raise ValueError("floating-point inputs to box_dmk_csr_sog must share dtype")

    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(
            f_arr,
            mats_arr,
            lw_arr,
            starts_arr,
            sbox_arr,
            plev_arr,
            pmids_arr,
        ),
    )
    assert out_arr is not None
    events = collect_events(
        wait_for,
        f_arr,
        mats_arr,
        lw_arr,
        starts_arr,
        sbox_arr,
        plev_arr,
        pmids_arr,
        out_arr,
    )
    if n_leaves_val == 0 or n_pairs_val == 0 or n_m_val == 0:
        return _finish_empty_out(
            queue, out_arr, events, fill_zero=not accumulate and n_leaves_val > 0
        )

    if pair_ids_dev is not None:
        pids_arr = ensure_contiguous_device(queue, pair_ids_dev, wait_for=wait_for)
        if pids_arr.shape != (n_pairs_val,):
            raise ValueError(
                f"pair_ids_dev must have shape ({n_pairs_val},), got "
                f"{pids_arr.shape}"
            )
    else:
        pids_arr = cla.arange(queue, n_pairs_val, dtype=np.int32)
    events = collect_events(events, pids_arr)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    bytes_per_m = max(1, n_pairs_val * n_q_val * val_dtype.itemsize)
    m_chunk = max(1, min(n_m_val, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_a = cla.empty(
        queue, (m_chunk, n_pairs_val, *q_shape), dtype=val_dtype, allocator=allocator
    )
    buf_b = cla.empty(
        queue, (m_chunk, n_pairs_val, *q_shape), dtype=val_dtype, allocator=allocator
    )
    pmids_ax = [pmids_arr[ax] for ax in range(dim)]

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m_val, m_chunk):
        m_end = min(n_m_val, m_start + m_chunk)
        mc = m_end - m_start
        mats_sub, lw_sub = mats_arr[m_start:m_end], lw_arr[m_start:m_end]
        cur: pyopencl.array.Array = f_arr

        for ax in range(dim):
            is_first = ax == 0
            n_outer_val, n_inner_val = q**ax, q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            kw: dict[str, Any] = {
                "mats_1d": mats_sub,
                "pair_mat_id": pmids_ax[ax],
                "x_out": dst.reshape(mc, n_pairs_val, n_outer_val, q, n_inner_val),
                "x_in": (
                    cur.reshape(n_leaves_val, n_outer_val, q, n_inner_val)
                    if is_first
                    else cur.reshape(mc, n_pairs_val, n_outer_val, q, n_inner_val)
                ),
            }
            if is_first:
                kw["pair_sbox"] = sbox_arr
            last_evt = _launch_2d(
                lambda kind, iw, ow, _first=is_first: _ops_attr(
                    "box_dmk_csr_sog_axis_schedule", box_dmk_csr_sog_axis_schedule
                )(
                    kind, iw, is_first=_first, outer_wg_size=ow
                ),
                queue,
                transform_kind,
                wg_size,
                n_inner_val,
                n_pairs_val,
                wait_for=events,
                checking_once=("pair_mat_id", "pair_sbox")
                if is_first
                else ("pair_mat_id",),
                **kw,
            )
            cur = dst
            events = [last_evt]

        last_evt = _launch_2d(
            _ops_attr(
                "box_dmk_csr_sog_reduce_schedule", box_dmk_csr_sog_reduce_schedule
            ),
            queue,
            transform_kind,
            wg_size,
            n_q_val,
            n_leaves_val,
            wait_for=events,
            checking_once=("pair_ids", "pair_lev"),
            n_m=mc,
            pair_vals=cur.reshape(mc, n_pairs_val, n_q_val),
            lev_weights=lw_sub,
            pair_ids=Rows(pids_arr, offsets=starts_arr),
            pair_lev=Rows(plev_arr, offsets=starts_arr),
            x_out=out_arr.reshape(n_leaves_val, n_q_val),
            accumulate=bool(accumulate) or (m_start > 0),
        )
        events = [last_evt]

    assert last_evt is not None
    attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_apply_laplacian_tail(
    queue: cl.CommandQueue,
    f_leaf_dev: pyopencl.array.Array | np.ndarray,
    d2_dev: pyopencl.array.Array | np.ndarray,
    inv_h2_dev: pyopencl.array.Array | np.ndarray,
    tail_gammas_dev: Sequence[pyopencl.array.Array | np.ndarray],
    u_leaf_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Accumulate heat-semigroup tail ``sum_{n=0}^{N} gamma_n * Delta^n f``."""
    _, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    d2_arr = ensure_contiguous_device(queue, d2_dev, wait_for=wait_for)
    ih2_arr = ensure_contiguous_device(queue, inv_h2_dev, wait_for=wait_for)
    gammas = [
        ensure_contiguous_device(queue, g, wait_for=wait_for)
        for g in tail_gammas_dev
    ]

    dim, n_leaves_val, _, q, n_q_val, val_dtype = _validate_leaf_cube(f_arr)
    if d2_arr.shape != (q, q) or ih2_arr.shape != (n_leaves_val,):
        raise ValueError("d2_dev or inv_h2_dev shape mismatch")
    if not isinstance(u_leaf_dev, cla.Array) or not u_leaf_dev.flags.c_contiguous:
        raise ValueError("u_leaf_dev must be a C-contiguous pyopencl.array.Array")
    if u_leaf_dev.shape != f_arr.shape or np.dtype(u_leaf_dev.dtype) != val_dtype:
        raise ValueError("u_leaf_dev shape/dtype must match f_leaf_dev")

    events = collect_events(wait_for, f_arr, d2_arr, ih2_arr, u_leaf_dev, *gammas)
    if n_leaves_val == 0 or len(gammas) == 0:
        return _finish_empty_out(queue, u_leaf_dev, events, fill_zero=False)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    if len(gammas) == 1:
        evt = _launch_2d(
            _ops_attr("box_dmk_scaled_add_schedule", box_dmk_scaled_add_schedule),
            queue,
            transform_kind,
            wg_size,
            n_q_val,
            n_leaves_val,
            wait_for=events,
            n_q=n_q_val,
            x_in=f_arr.reshape(n_leaves_val, n_q_val),
            gamma0=gammas[0],
            u_out=u_leaf_dev.reshape(n_leaves_val, n_q_val),
        )
        attach_event(u_leaf_dev, evt)
        return u_leaf_dev, evt

    buf_a = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)
    buf_b = (
        cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)
        if len(gammas) > 2
        else None
    )
    cur = f_arr
    last_evt: cl.Event | None = None
    for step in range(1, len(gammas)):
        add_self = step == 1
        dst = buf_a if (step % 2 == 1) else buf_b
        assert dst is not None
        kw: dict[str, Any] = {
            "x_in": cur,
            "d2": d2_arr,
            "inv_h2": ih2_arr,
            "gamma_lap": gammas[step],
            "lap_out": dst,
            "u_out": u_leaf_dev,
        }
        if add_self:
            kw["gamma_self"] = gammas[0]
        last_evt = _launch_2d(
            lambda kind, iw, ow, _self=add_self: _ops_attr(
                "box_dmk_laplacian_schedule", box_dmk_laplacian_schedule
            )(
                dim, kind, iw, add_self=_self, outer_wg_size=ow
            ),
            queue,
            transform_kind,
            wg_size,
            q,
            n_leaves_val,
            wait_for=events,
            **kw,
        )
        cur = dst
        events = [last_evt]

    assert last_evt is not None
    attach_event(u_leaf_dev, last_evt)
    return u_leaf_dev, last_evt
