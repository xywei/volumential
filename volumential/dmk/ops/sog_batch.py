# SPDX-License-Identifier: MIT
"""Multi-RHS batched Box-DMK SOG sweep and Laplacian-tail OpenCL launchers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import (
    attach_event,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential.dmk.ops._common import _ops_attr, _require_pyopencl
from volumential.dmk.ops._launch import (
    _finish_empty_out,
    _launch_2d,
    _prepare_directional_neighbors,
    _resolve_out_buffer,
    _validate_leaf_cube_batch,
)
from volumential.dmk.ops.schedules import (
    box_dmk_csr_sog_axis_schedule,
    box_dmk_csr_sog_reduce_schedule,
    box_dmk_laplacian_batch_schedule,
    box_dmk_scaled_add_batch_schedule,
)
from volumential.dmk.ops.sog import _run_chunked_sog_sweeps, box_dmk_sog_self


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def box_dmk_sog_self_batch(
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
    """Evaluate batched multi-RHS self-only Box-DMK SOG on ``(n_leaves, n_rhs,
    *q_shape)``.
    """
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    _, n_leaves_val, n_rhs_val, q_shape, _, _, val_dtype = _validate_leaf_cube_batch(
        f_arr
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
        alias_arrays=(f_arr,),
    )
    assert out_arr is not None
    if n_leaves_val == 0 or n_rhs_val == 0:
        return _finish_empty_out(
            queue, out_arr, collect_events(wait_for, f_arr, out_arr), fill_zero=False
        )
    _, evt = box_dmk_sog_self(
        queue,
        f_arr.reshape(n_leaves_val * n_rhs_val, *q_shape),
        a0_dev,
        c_weights_dev,
        out_leaf_dev=out_arr.reshape(n_leaves_val * n_rhs_val, *q_shape),
        accumulate=accumulate,
        max_batch_bytes=max_batch_bytes,
        transform=transform,
        wait_for=wait_for,
        allocator=allocator,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def box_dmk_directional_sog_batch(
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
    """Evaluate batched multi-RHS directional Box-DMK SOG on ``(n_leaves, n_rhs,
    *q_shape)``.
    """
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = ensure_contiguous_device(queue, a0_dev, wait_for=wait_for)
    am_arr = ensure_contiguous_device(queue, am_dev, wait_for=wait_for)
    ap_arr = ensure_contiguous_device(queue, ap_dev, wait_for=wait_for)
    cw_arr = ensure_contiguous_device(queue, c_weights_dev, wait_for=wait_for)

    dim, n_leaves_val, n_rhs_val, q_shape, q, n_q_val, val_dtype = (
        _validate_leaf_cube_batch(f_arr)
    )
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
            "all floating-point inputs to box_dmk_directional_sog_batch must share "
            "dtype"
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
    if n_leaves_val == 0 or n_rhs_val == 0 or n_m_val == 0:
        return _finish_empty_out(
            queue,
            out_arr,
            events,
            fill_zero=not accumulate and n_leaves_val > 0 and n_rhs_val > 0,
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
        n_rhs_val=n_rhs_val,
        am_arr=am_arr,
        ap_arr=ap_arr,
        nb_m_safe=nb_m_safe,
        has_m=has_m,
        nb_p_safe=nb_p_safe,
        has_p=has_p,
    )


def box_dmk_csr_sog_batch(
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
    """Evaluate batched multi-RHS adaptive 2:1 CSR Box-DMK SOG on ``(n_leaves, n_rhs,
    *q_shape)``.
    """
    _, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    mats_arr = ensure_contiguous_device(queue, mats_1d_dev, wait_for=wait_for)
    lw_arr = ensure_contiguous_device(queue, lev_weights_dev, wait_for=wait_for)
    starts_arr = ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for)
    plev_arr = ensure_contiguous_device(queue, pair_lev_dev, wait_for=wait_for)
    pmids_arr = ensure_contiguous_device(queue, pair_mat_ids_dev, wait_for=wait_for)

    dim, n_leaves_val, n_rhs_val, q_shape, q, n_q_val, val_dtype = (
        _validate_leaf_cube_batch(f_arr)
    )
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
        raise ValueError(
            "floating-point inputs to box_dmk_csr_sog_batch must share dtype"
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
    if n_leaves_val == 0 or n_rhs_val == 0 or n_pairs_val == 0 or n_m_val == 0:
        return _finish_empty_out(
            queue,
            out_arr,
            events,
            fill_zero=not accumulate and n_leaves_val > 0 and n_rhs_val > 0,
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
    bytes_per_m = max(1, n_pairs_val * n_rhs_val * n_q_val * val_dtype.itemsize)
    m_chunk = max(1, min(n_m_val, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_a = cla.empty(
        queue,
        (m_chunk, n_pairs_val, n_rhs_val, *q_shape),
        dtype=val_dtype,
        allocator=allocator,
    )
    buf_b = cla.empty(
        queue,
        (m_chunk, n_pairs_val, n_rhs_val, *q_shape),
        dtype=val_dtype,
        allocator=allocator,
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
            n_outer_val, n_inner_val = n_rhs_val * (q**ax), q ** (dim - 1 - ax)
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
            n_rhs_val * n_q_val,
            n_leaves_val,
            wait_for=events,
            checking_once=("pair_ids", "pair_lev"),
            n_m=mc,
            pair_vals=cur.reshape(mc, n_pairs_val, n_rhs_val * n_q_val),
            lev_weights=lw_sub,
            pair_ids=Rows(pids_arr, offsets=starts_arr),
            pair_lev=Rows(plev_arr, offsets=starts_arr),
            x_out=out_arr.reshape(n_leaves_val, n_rhs_val * n_q_val),
            accumulate=bool(accumulate) or (m_start > 0),
        )
        events = [last_evt]

    assert last_evt is not None
    attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_apply_laplacian_tail_batch(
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
    """Accumulate batched multi-RHS heat-semigroup tail on ``(n_leaves, n_rhs,
    *q_shape)``.
    """
    _, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    d2_arr = ensure_contiguous_device(queue, d2_dev, wait_for=wait_for)
    ih2_arr = ensure_contiguous_device(queue, inv_h2_dev, wait_for=wait_for)
    gammas = [
        ensure_contiguous_device(queue, g, wait_for=wait_for)
        for g in tail_gammas_dev
    ]

    dim, n_leaves_val, n_rhs_val, _, q, n_q_val, val_dtype = (
        _validate_leaf_cube_batch(f_arr)
    )
    if d2_arr.shape != (q, q) or ih2_arr.shape != (n_leaves_val,):
        raise ValueError("d2_dev or inv_h2_dev shape mismatch")
    if not isinstance(u_leaf_dev, cla.Array) or not u_leaf_dev.flags.c_contiguous:
        raise ValueError("u_leaf_dev must be a C-contiguous pyopencl.array.Array")
    if u_leaf_dev.shape != f_arr.shape or np.dtype(u_leaf_dev.dtype) != val_dtype:
        raise ValueError("u_leaf_dev shape/dtype must match f_leaf_dev")

    events = collect_events(wait_for, f_arr, d2_arr, ih2_arr, u_leaf_dev, *gammas)
    if n_leaves_val == 0 or n_rhs_val == 0 or len(gammas) == 0:
        return _finish_empty_out(queue, u_leaf_dev, events, fill_zero=False)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    if len(gammas) == 1:
        evt = _launch_2d(
            _ops_attr(
                "box_dmk_scaled_add_batch_schedule",
                box_dmk_scaled_add_batch_schedule,
            ),
            queue,
            transform_kind,
            wg_size,
            n_q_val,
            n_leaves_val,
            wait_for=events,
            x_in=f_arr.reshape(n_leaves_val, n_rhs_val, n_q_val),
            gamma0=gammas[0],
            u_out=u_leaf_dev.reshape(n_leaves_val, n_rhs_val, n_q_val),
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
        kw_lap: dict[str, Any] = {
            "x_in": cur,
            "d2": d2_arr,
            "inv_h2": ih2_arr,
            "gamma_lap": gammas[step],
            "lap_out": dst,
            "u_out": u_leaf_dev,
        }
        if add_self:
            kw_lap["gamma_self"] = gammas[0]
        last_evt = _launch_2d(
            lambda kind, iw, ow, _self=add_self: _ops_attr(
                "box_dmk_laplacian_batch_schedule", box_dmk_laplacian_batch_schedule
            )(
                dim, kind, iw, add_self=_self, outer_wg_size=ow
            ),
            queue,
            transform_kind,
            wg_size,
            q,
            n_leaves_val,
            wait_for=events,
            **kw_lap,
        )
        cur = dst
        events = [last_evt]

    assert last_evt is not None
    attach_event(u_leaf_dev, last_evt)
    return u_leaf_dev, last_evt
