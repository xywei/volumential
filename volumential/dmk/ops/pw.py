# SPDX-License-Identifier: MIT
"""Plane-wave colleague translation and tree-utility OpenCL launchers for DMK."""

from __future__ import annotations

import math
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
from volumential._runtime.tensor_ops import _launch_with_wg_fallback
from volumential.dmk.ops._common import _ops_attr, _require_pyopencl
from volumential.dmk.ops._launch import (
    _finish_empty_out,
    _launch_2d,
    _prepare_directional_neighbors,
    _prepare_pair_shift_ids,
    _resolve_out_buffer,
    _validate_pw_src_sym,
    _validate_pw_src_sym_batch,
)
from volumential.dmk.ops.schedules import (
    dmk_fill_contiguous_leaf_weights_schedule,
    dmk_fill_uniform_leaf_gather_schedule,
    dmk_permute_channels_schedule,
    dmk_verify_uniform_leaf_axis_schedule,
    pw_axis_shift_schedule,
    pw_axis_shift_slice_schedule,
    pw_axis_shift_symbol_batch_schedule,
    pw_axis_shift_symbol_schedule,
    pw_colleague_translate_batch_schedule,
    pw_colleague_translate_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def pw_colleague_translate(
    queue: cl.CommandQueue,
    src_pw_dev: pyopencl.array.Array | np.ndarray,
    symbol_dev: pyopencl.array.Array | np.ndarray,
    shifts_1d_dev: (
        pyopencl.array.Array | Sequence[pyopencl.array.Array | np.ndarray]
    ),
    csr_starts_dev: pyopencl.array.Array | np.ndarray,
    pair_sbox_dev: pyopencl.array.Array | np.ndarray,
    pair_shift_ids_dev: (
        pyopencl.array.Array
        | np.ndarray
        | Sequence[pyopencl.array.Array | np.ndarray]
    ),
    out_pw_dev: pyopencl.array.Array | None = None,
    *,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Evaluate diagonal colleague plane-wave translation on device."""
    _, cla = _require_pyopencl()
    src_arr, sym_arr, dim, _, n_out_val, pw_shape, n_k = _validate_pw_src_sym(
        queue, src_pw_dev, symbol_dev, wait_for
    )
    starts_arr = ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for)
    if starts_arr.ndim != 1 or starts_arr.size < 1:
        raise ValueError(
            f"csr_starts_dev must be 1D with length >= 1, got {starts_arr.shape}"
        )
    n_tgt_boxes = int(starts_arr.size) - 1

    if isinstance(shifts_1d_dev, (cla.Array, np.ndarray)):
        shifts_stacked = ensure_contiguous_device(
            queue, shifts_1d_dev, wait_for=wait_for
        )
        if shifts_stacked.ndim != 3 or int(shifts_stacked.shape[0]) != dim:
            raise ValueError(
                f"stacked shifts_1d_dev must have shape (dim={dim}, n_codes, n_pw), "
                f"got {shifts_stacked.shape}"
            )
        shift_list = [shifts_stacked[a] for a in range(dim)]
    else:
        shift_list = [
            ensure_contiguous_device(queue, s, wait_for=wait_for)
            for s in shifts_1d_dev
        ]
        if len(shift_list) != dim:
            raise ValueError(f"expected {dim} shift tables, got {len(shift_list)}")

    shift_dtype = np.dtype(shift_list[0].dtype)
    for ax, sh in enumerate(shift_list):
        if sh.ndim != 2 or int(sh.shape[1]) != pw_shape[ax]:
            raise ValueError(
                f"shift table for axis {ax} has shape {sh.shape}, expected (*, "
                f"{pw_shape[ax]})"
            )
        if np.dtype(sh.dtype) != shift_dtype:
            raise ValueError("all per-axis shift tables must have identical dtype")

    n_pairs_val = int(sbox_arr.size)
    sids_1d, sid_events = _prepare_pair_shift_ids(
        queue,
        pair_shift_ids_dev,
        dim=dim,
        n_pairs_val=n_pairs_val,
        wait_for=wait_for,
    )
    out_dtype = np.result_type(src_arr.dtype, sym_arr.dtype, shift_dtype)
    out_arr = _resolve_out_buffer(
        queue,
        out_pw_dev,
        (n_tgt_boxes, n_out_val, *pw_shape),
        out_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_pw_dev",
    )
    assert out_arr is not None

    events = collect_events(
        sid_events,
        src_arr,
        sym_arr,
        starts_arr,
        sbox_arr,
        out_arr,
        *shift_list,
        *sids_1d,
    )
    if n_tgt_boxes == 0 or n_k == 0 or n_out_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)
    if n_pairs_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=not accumulate)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    check_args = ("pair_sbox", *(f"pair_sid{a}" for a in range(dim)))
    kwargs: dict[str, Any] = {
        "src_pw": src_arr,
        "symbol": sym_arr,
        "pair_sbox": Rows(sbox_arr, offsets=starts_arr),
        "out_pw": out_arr,
        "accumulate": bool(accumulate),
        **{f"shift{a}": shift_list[a] for a in range(dim)},
        **{f"pair_sid{a}": Rows(sids_1d[a], offsets=starts_arr) for a in range(dim)},
    }
    evt = _launch_2d(
        lambda kind, iw, ow: _ops_attr(
            "pw_colleague_translate_schedule", pw_colleague_translate_schedule
        )(dim, kind, iw, ow),
        queue,
        transform_kind,
        wg_size,
        pw_shape[-1],
        n_tgt_boxes,
        wait_for=events,
        checking_once=check_args,
        **kwargs,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def pw_directional_colleague_translate(
    queue: cl.CommandQueue,
    src_pw_dev: pyopencl.array.Array | np.ndarray,
    symbol_dev: pyopencl.array.Array | np.ndarray,
    shifts_minus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    shifts_plus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    nbr_minus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    nbr_plus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    *,
    has_minus_dev: Sequence[pyopencl.array.Array | np.ndarray] | None = None,
    has_plus_dev: Sequence[pyopencl.array.Array | np.ndarray] | None = None,
    inner_slice: tuple[int, int] | None = None,
    nbr_self_0_dev: pyopencl.array.Array | np.ndarray | None = None,
    out_pw_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Factored 1D directional plane-wave colleague translation on a complete grid.
    """
    _, cla = _require_pyopencl()
    src_arr, sym_arr, dim, n_in_val, n_out_val, pw_shape, n_k = _validate_pw_src_sym(
        queue, src_pw_dev, symbol_dev, wait_for
    )
    n_in_b = int(src_arr.shape[0])
    if n_in_val < 1 or n_out_val < 1:
        raise ValueError(
            f"pw_directional_colleague_translate requires positive channel counts; "
            f"got n_in={n_in_val}, n_out={n_out_val}"
        )

    if inner_slice is not None:
        inner_offset, n_out_b = int(inner_slice[0]), int(inner_slice[1])
        if inner_offset < 0 or n_out_b < 0 or inner_offset + n_out_b > n_in_b:
            raise ValueError(
                f"inner_slice={inner_slice!r} out of range for n_in_boxes={n_in_b}"
            )
    else:
        inner_offset, n_out_b = 0, n_in_b

    sh_m = [
        ensure_contiguous_device(queue, s, wait_for=wait_for)
        for s in shifts_minus_dev
    ]
    sh_p = [
        ensure_contiguous_device(queue, s, wait_for=wait_for)
        for s in shifts_plus_dev
    ]
    if len(sh_m) != dim or len(sh_p) != dim:
        raise ValueError(f"expected {dim} shift arrays")
    shift_dtype = np.dtype(sh_m[0].dtype)
    for ax in range(dim):
        if sh_m[ax].shape != (pw_shape[ax],) or sh_p[ax].shape != (pw_shape[ax],):
            raise ValueError(
                f"axis {ax} shift arrays must have shape ({pw_shape[ax]},)"
            )
        if (
            np.dtype(sh_m[ax].dtype) != shift_dtype
            or np.dtype(sh_p[ax].dtype) != shift_dtype
        ):
            raise ValueError("all shift arrays must share the same dtype")

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue,
        nbr_minus_dev,
        has_minus_dev,
        dim=dim,
        n_boxes_val=n_out_b,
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
        n_boxes_val=n_out_b,
        transform_kind=transform_kind,
        wg_size=wg_size,
        wait_for=wait_for,
        allocator=allocator,
    )

    nbr_self_0: pyopencl.array.Array | None = None
    if inner_slice is not None:
        if nbr_self_0_dev is not None:
            nbr_self_0 = ensure_contiguous_device(
                queue, nbr_self_0_dev, wait_for=wait_for
            )
            if nbr_self_0.shape != (n_out_b,):
                raise ValueError(
                    f"nbr_self_0_dev shape {nbr_self_0.shape} != ({n_out_b},)"
                )
        else:
            nbr_self_0 = cla.to_device(
                queue,
                np.arange(inner_offset, inner_offset + n_out_b, dtype=np.int32),
                allocator=allocator,
            )

    expected_out_shape = (n_out_b, n_out_val, *pw_shape)
    out_dtype = np.result_type(src_arr.dtype, sym_arr.dtype, shift_dtype)
    out_arr = _resolve_out_buffer(
        queue,
        out_pw_dev,
        expected_out_shape,
        out_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_pw_dev",
        alias_arrays=(
            sym_arr,
            *sh_m,
            *sh_p,
            *nb_m_safe,
            *nb_p_safe,
            *has_m,
            *has_p,
            *nbr_minus_dev,
            *nbr_plus_dev,
        ),
        allocate_now=False,
    )

    events = collect_events(
        [*ev_m, *ev_p],
        src_arr,
        sym_arr,
        out_arr,
        nbr_self_0,
        *sh_m,
        *sh_p,
        *nb_m_safe,
        *nb_p_safe,
        *has_m,
        *has_p,
    )
    if n_out_b == 0 or n_k == 0:
        if out_arr is None:
            out_arr = cla.empty(
                queue, expected_out_shape, dtype=out_dtype, allocator=allocator
            )
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)

    cur = src_arr
    mid_dtype = np.result_type(src_arr.dtype, shift_dtype)
    for ax in range(dim - 1):
        n_outer_val = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax_val = pw_shape[ax]
        n_inner_val = int(math.prod(pw_shape[ax + 1 :]))
        n_ch_outer_val = n_in_val * n_outer_val
        use_slice = ax == 0 and inner_slice is not None
        nxt = cla.empty(
            queue,
            (n_out_b, n_in_val, *pw_shape),
            dtype=mid_dtype,
            allocator=allocator,
        )
        in_boxes = n_in_b if use_slice else n_out_b
        kw: dict[str, Any] = {
            "pw_in": cur.reshape(in_boxes, n_ch_outer_val, n_ax_val, n_inner_val),
            "pw_out": nxt.reshape(n_out_b, n_ch_outer_val, n_ax_val, n_inner_val),
            "shift_minus": sh_m[ax],
            "shift_plus": sh_p[ax],
            "nbr_minus": nb_m_safe[ax],
            "has_minus": has_m[ax],
            "nbr_plus": nb_p_safe[ax],
            "has_plus": has_p[ax],
        }
        if use_slice:
            assert nbr_self_0 is not None
            kw["nbr_self"] = nbr_self_0
        evt = _launch_2d(
            _ops_attr("pw_axis_shift_slice_schedule", pw_axis_shift_slice_schedule)
            if use_slice
            else _ops_attr("pw_axis_shift_schedule", pw_axis_shift_schedule),
            queue,
            transform_kind,
            wg_size,
            n_inner_val,
            n_out_b,
            wait_for=events,
            checking_once=("nbr_self", "nbr_minus", "nbr_plus")
            if use_slice
            else ("nbr_minus", "nbr_plus"),
            **kw,
        )
        cur = nxt
        events = [evt]

    if out_arr is None:
        out_arr = cla.empty(
            queue, expected_out_shape, dtype=out_dtype, allocator=allocator
        )
    last_ax = dim - 1
    n_outer_last, n_ax_last = int(math.prod(pw_shape[:-1])), pw_shape[last_ax]
    evt = _launch_2d(
        _ops_attr("pw_axis_shift_symbol_schedule", pw_axis_shift_symbol_schedule),
        queue,
        transform_kind,
        wg_size,
        n_ax_last,
        n_out_b,
        wait_for=events,
        checking_once=("nbr_minus", "nbr_plus"),
        pw_in=cur.reshape(n_out_b, n_in_val, n_outer_last, n_ax_last),
        symbol=sym_arr.reshape(n_out_val, n_in_val, n_outer_last, n_ax_last),
        pw_out=out_arr.reshape(n_out_b, n_out_val, n_outer_last, n_ax_last),
        shift_minus=sh_m[last_ax],
        shift_plus=sh_p[last_ax],
        nbr_minus=nb_m_safe[last_ax],
        has_minus=has_m[last_ax],
        nbr_plus=nb_p_safe[last_ax],
        has_plus=has_p[last_ax],
        accumulate=bool(accumulate),
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_verify_uniform_leaf_axis(
    queue: cl.CommandQueue,
    src_ax_2d_dev: pyopencl.array.Array,
    leaf_block_dev: pyopencl.array.Array,
    perm0_dev: pyopencl.array.Array,
    leaf_center_ax_dev: pyopencl.array.Array,
    leaf_inv_half_ext_dev: pyopencl.array.Array,
    ref_nodes_ax_dev: pyopencl.array.Array,
    *,
    tol: float = 1e-6,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Verify on device that leaf *ax* coordinates match *perm0* within *tol*."""
    _, cla = _require_pyopencl()
    bad_counts_dev = cla.empty(queue, (int(leaf_block_dev.size),), dtype=np.int32)
    events = collect_events(
        wait_for,
        src_ax_2d_dev,
        leaf_block_dev,
        perm0_dev,
        leaf_center_ax_dev,
        leaf_inv_half_ext_dev,
        ref_nodes_ax_dev,
        bad_counts_dev,
    )
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        _ops_attr(
            "dmk_verify_uniform_leaf_axis_schedule",
            dmk_verify_uniform_leaf_axis_schedule,
        ),
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        checking_once=("leaf_block", "perm0"),
        n_q=int(perm0_dev.size),
        src_ax_2d=src_ax_2d_dev,
        leaf_block=leaf_block_dev,
        perm0=perm0_dev,
        leaf_center_ax=leaf_center_ax_dev,
        leaf_inv_half_ext=leaf_inv_half_ext_dev,
        ref_nodes_ax=ref_nodes_ax_dev,
        bad_counts=bad_counts_dev,
        tol2=np.float64(tol * tol),
    )
    attach_event(bad_counts_dev, evt)
    return bad_counts_dev, evt


def dmk_fill_uniform_leaf_gather(
    queue: cl.CommandQueue,
    leaf_starts_dev: pyopencl.array.Array,
    perm0_dev: pyopencl.array.Array,
    *,
    idx_dtype: np.dtype | type = np.int32,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Fill ``(n_leaves, n_q)`` gather indices ``leaf_starts[b] + perm0[k]``."""
    _, cla = _require_pyopencl()
    n_leaves_val, n_q_val = int(leaf_starts_dev.size), int(perm0_dev.size)
    out_dev = cla.empty(
        queue,
        (n_leaves_val, n_q_val),
        dtype=np.dtype(idx_dtype),
        allocator=allocator,
    )
    events = collect_events(wait_for, leaf_starts_dev, perm0_dev, out_dev)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_2d(
        _ops_attr(
            "dmk_fill_uniform_leaf_gather_schedule",
            dmk_fill_uniform_leaf_gather_schedule,
        ),
        queue,
        transform_kind,
        wg_size,
        n_q_val,
        n_leaves_val,
        wait_for=events,
        n_q=n_q_val,
        leaf_starts=leaf_starts_dev,
        perm0=perm0_dev,
        gather_idx=out_dev,
    )
    attach_event(out_dev, evt)
    return out_dev, evt


def dmk_fill_contiguous_leaf_weights(
    queue: cl.CommandQueue,
    dfs_leaf_scales_dev: pyopencl.array.Array,
    w_raw_order_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Fill contiguous 1D tree-order leaf quadrature weights directly on device."""
    _, cla = _require_pyopencl()
    n_leaves_val, n_q_val = int(dfs_leaf_scales_dev.size), int(w_raw_order_dev.size)
    out_flat = cla.empty(
        queue,
        (n_leaves_val * n_q_val,),
        dtype=np.dtype(dfs_leaf_scales_dev.dtype),
        allocator=allocator,
    )
    events = collect_events(wait_for, dfs_leaf_scales_dev, w_raw_order_dev, out_flat)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_2d(
        _ops_attr(
            "dmk_fill_contiguous_leaf_weights_schedule",
            dmk_fill_contiguous_leaf_weights_schedule,
        ),
        queue,
        transform_kind,
        wg_size,
        n_q_val,
        n_leaves_val,
        wait_for=events,
        n_q=n_q_val,
        dfs_leaf_scales=dfs_leaf_scales_dev,
        w_raw_order=w_raw_order_dev,
        out_weights_2d=out_flat.reshape(n_leaves_val, n_q_val),
    )
    attach_event(out_flat, evt)
    return out_flat, evt


def pw_colleague_translate_batch(
    queue: cl.CommandQueue,
    src_pw_dev: pyopencl.array.Array | np.ndarray,
    symbol_dev: pyopencl.array.Array | np.ndarray,
    shifts_1d_dev: (
        pyopencl.array.Array | Sequence[pyopencl.array.Array | np.ndarray]
    ),
    csr_starts_dev: pyopencl.array.Array | np.ndarray,
    pair_sbox_dev: pyopencl.array.Array | np.ndarray,
    pair_shift_ids_dev: (
        pyopencl.array.Array
        | np.ndarray
        | Sequence[pyopencl.array.Array | np.ndarray]
    ),
    out_pw_dev: pyopencl.array.Array | None = None,
    *,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Evaluate batched multi-RHS CSR colleague plane-wave translation on device."""
    _, cla = _require_pyopencl()
    src_arr, sym_arr, dim, n_rhs_val, _, n_out_val, pw_shape, n_k = (
        _validate_pw_src_sym_batch(queue, src_pw_dev, symbol_dev, wait_for)
    )
    starts_arr = ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for)
    if starts_arr.ndim != 1 or starts_arr.size < 1:
        raise ValueError(
            f"csr_starts_dev must be 1D with length >= 1, got {starts_arr.shape}"
        )
    n_tgt_boxes = int(starts_arr.size) - 1

    if isinstance(shifts_1d_dev, (cla.Array, np.ndarray)):
        shifts_stacked = ensure_contiguous_device(
            queue, shifts_1d_dev, wait_for=wait_for
        )
        if shifts_stacked.ndim != 3 or int(shifts_stacked.shape[0]) != dim:
            raise ValueError(
                f"stacked shifts_1d_dev must have shape (dim={dim}, n_codes, n_pw), "
                f"got {shifts_stacked.shape}"
            )
        shift_list = [shifts_stacked[a] for a in range(dim)]
    else:
        shift_list = [
            ensure_contiguous_device(queue, s, wait_for=wait_for)
            for s in shifts_1d_dev
        ]
        if len(shift_list) != dim:
            raise ValueError(f"expected {dim} shift tables, got {len(shift_list)}")

    shift_dtype = np.dtype(shift_list[0].dtype)
    for ax, sh in enumerate(shift_list):
        if sh.ndim != 2 or int(sh.shape[1]) != pw_shape[ax]:
            raise ValueError(
                f"shift table for axis {ax} has shape {sh.shape}, expected (*, "
                f"{pw_shape[ax]})"
            )
        if np.dtype(sh.dtype) != shift_dtype:
            raise ValueError("all per-axis shift tables must have identical dtype")

    n_pairs_val = int(sbox_arr.size)
    sids_1d, sid_events = _prepare_pair_shift_ids(
        queue,
        pair_shift_ids_dev,
        dim=dim,
        n_pairs_val=n_pairs_val,
        wait_for=wait_for,
    )
    out_dtype = np.result_type(src_arr.dtype, sym_arr.dtype, shift_dtype)
    out_arr = _resolve_out_buffer(
        queue,
        out_pw_dev,
        (n_tgt_boxes, n_rhs_val, n_out_val, *pw_shape),
        out_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_pw_dev",
    )
    assert out_arr is not None

    events = collect_events(
        sid_events,
        src_arr,
        sym_arr,
        starts_arr,
        sbox_arr,
        out_arr,
        *shift_list,
        *sids_1d,
    )
    if n_tgt_boxes == 0 or n_rhs_val == 0 or n_k == 0 or n_out_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)
    if n_pairs_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=not accumulate)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    check_args = ("pair_sbox", *(f"pair_sid{a}" for a in range(dim)))
    kwargs: dict[str, Any] = {
        "src_pw": src_arr,
        "symbol": sym_arr,
        "pair_sbox": Rows(sbox_arr, offsets=starts_arr),
        "out_pw": out_arr,
        "accumulate": bool(accumulate),
        **{f"shift{a}": shift_list[a] for a in range(dim)},
        **{f"pair_sid{a}": Rows(sids_1d[a], offsets=starts_arr) for a in range(dim)},
    }
    evt = _launch_2d(
        lambda kind, iw, ow: _ops_attr(
            "pw_colleague_translate_batch_schedule",
            pw_colleague_translate_batch_schedule,
        )(
            dim, kind, iw, ow
        ),
        queue,
        transform_kind,
        wg_size,
        pw_shape[-1],
        n_tgt_boxes,
        wait_for=events,
        checking_once=check_args,
        **kwargs,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def pw_directional_colleague_translate_batch(
    queue: cl.CommandQueue,
    src_pw_dev: pyopencl.array.Array | np.ndarray,
    symbol_dev: pyopencl.array.Array | np.ndarray,
    shifts_minus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    shifts_plus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    nbr_minus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    nbr_plus_dev: Sequence[pyopencl.array.Array | np.ndarray],
    *,
    has_minus_dev: Sequence[pyopencl.array.Array | np.ndarray] | None = None,
    has_plus_dev: Sequence[pyopencl.array.Array | np.ndarray] | None = None,
    inner_slice: tuple[int, int] | None = None,
    nbr_self_0_dev: pyopencl.array.Array | np.ndarray | None = None,
    out_pw_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Batched multi-RHS factored 1D directional plane-wave colleague translation."""
    _, cla = _require_pyopencl()
    src_arr, sym_arr, dim, n_rhs_val, n_in_val, n_out_val, pw_shape, n_k = (
        _validate_pw_src_sym_batch(queue, src_pw_dev, symbol_dev, wait_for)
    )
    n_in_b = int(src_arr.shape[0])
    if n_in_val < 1 or n_out_val < 1:
        raise ValueError(
            "pw_directional_colleague_translate_batch requires positive channel "
            "counts; "
            f"got n_in={n_in_val}, n_out={n_out_val}"
        )

    if inner_slice is not None:
        inner_offset, n_out_b = int(inner_slice[0]), int(inner_slice[1])
        if inner_offset < 0 or n_out_b < 0 or inner_offset + n_out_b > n_in_b:
            raise ValueError(
                f"inner_slice={inner_slice!r} out of range for n_in_boxes={n_in_b}"
            )
    else:
        inner_offset, n_out_b = 0, n_in_b

    sh_m = [
        ensure_contiguous_device(queue, s, wait_for=wait_for)
        for s in shifts_minus_dev
    ]
    sh_p = [
        ensure_contiguous_device(queue, s, wait_for=wait_for)
        for s in shifts_plus_dev
    ]
    if len(sh_m) != dim or len(sh_p) != dim:
        raise ValueError(f"expected {dim} shift arrays")
    shift_dtype = np.dtype(sh_m[0].dtype)
    for ax in range(dim):
        if sh_m[ax].shape != (pw_shape[ax],) or sh_p[ax].shape != (pw_shape[ax],):
            raise ValueError(
                f"axis {ax} shift arrays must have shape ({pw_shape[ax]},)"
            )
        if (
            np.dtype(sh_m[ax].dtype) != shift_dtype
            or np.dtype(sh_p[ax].dtype) != shift_dtype
        ):
            raise ValueError("all shift arrays must share the same dtype")

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue,
        nbr_minus_dev,
        has_minus_dev,
        dim=dim,
        n_boxes_val=n_out_b,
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
        n_boxes_val=n_out_b,
        transform_kind=transform_kind,
        wg_size=wg_size,
        wait_for=wait_for,
        allocator=allocator,
    )

    nbr_self_0: pyopencl.array.Array | None = None
    if inner_slice is not None:
        if nbr_self_0_dev is not None:
            nbr_self_0 = ensure_contiguous_device(
                queue, nbr_self_0_dev, wait_for=wait_for
            )
            if nbr_self_0.shape != (n_out_b,):
                raise ValueError(
                    f"nbr_self_0_dev shape {nbr_self_0.shape} != ({n_out_b},)"
                )
        else:
            nbr_self_0 = cla.to_device(
                queue,
                np.arange(inner_offset, inner_offset + n_out_b, dtype=np.int32),
                allocator=allocator,
            )

    expected_out_shape = (n_out_b, n_rhs_val, n_out_val, *pw_shape)
    out_dtype = np.result_type(src_arr.dtype, sym_arr.dtype, shift_dtype)
    out_arr = _resolve_out_buffer(
        queue,
        out_pw_dev,
        expected_out_shape,
        out_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_pw_dev",
        alias_arrays=(
            sym_arr,
            *sh_m,
            *sh_p,
            *nb_m_safe,
            *nb_p_safe,
            *has_m,
            *has_p,
            *nbr_minus_dev,
            *nbr_plus_dev,
        ),
        allocate_now=False,
    )

    events = collect_events(
        [*ev_m, *ev_p],
        src_arr,
        sym_arr,
        out_arr,
        nbr_self_0,
        *sh_m,
        *sh_p,
        *nb_m_safe,
        *nb_p_safe,
        *has_m,
        *has_p,
    )
    if n_out_b == 0 or n_rhs_val == 0 or n_k == 0:
        if out_arr is None:
            out_arr = cla.empty(
                queue, expected_out_shape, dtype=out_dtype, allocator=allocator
            )
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)

    cur = src_arr
    mid_dtype = np.result_type(src_arr.dtype, shift_dtype)
    for ax in range(dim - 1):
        n_outer_val = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax_val = pw_shape[ax]
        n_inner_val = int(math.prod(pw_shape[ax + 1 :]))
        n_ch_outer_val = n_rhs_val * n_in_val * n_outer_val
        use_slice = ax == 0 and inner_slice is not None
        nxt = cla.empty(
            queue,
            (n_out_b, n_rhs_val, n_in_val, *pw_shape),
            dtype=mid_dtype,
            allocator=allocator,
        )
        in_boxes = n_in_b if use_slice else n_out_b
        kw: dict[str, Any] = {
            "pw_in": cur.reshape(in_boxes, n_ch_outer_val, n_ax_val, n_inner_val),
            "pw_out": nxt.reshape(n_out_b, n_ch_outer_val, n_ax_val, n_inner_val),
            "shift_minus": sh_m[ax],
            "shift_plus": sh_p[ax],
            "nbr_minus": nb_m_safe[ax],
            "has_minus": has_m[ax],
            "nbr_plus": nb_p_safe[ax],
            "has_plus": has_p[ax],
        }
        if use_slice:
            assert nbr_self_0 is not None
            kw["nbr_self"] = nbr_self_0
        evt = _launch_2d(
            _ops_attr("pw_axis_shift_slice_schedule", pw_axis_shift_slice_schedule)
            if use_slice
            else _ops_attr("pw_axis_shift_schedule", pw_axis_shift_schedule),
            queue,
            transform_kind,
            wg_size,
            n_inner_val,
            n_out_b,
            wait_for=events,
            checking_once=("nbr_self", "nbr_minus", "nbr_plus")
            if use_slice
            else ("nbr_minus", "nbr_plus"),
            **kw,
        )
        cur = nxt
        events = [evt]

    if out_arr is None:
        out_arr = cla.empty(
            queue, expected_out_shape, dtype=out_dtype, allocator=allocator
        )
    last_ax = dim - 1
    n_outer_last, n_ax_last = int(math.prod(pw_shape[:-1])), pw_shape[last_ax]
    evt = _launch_2d(
        _ops_attr(
            "pw_axis_shift_symbol_batch_schedule",
            pw_axis_shift_symbol_batch_schedule,
        ),
        queue,
        transform_kind,
        wg_size,
        n_ax_last,
        n_out_b,
        wait_for=events,
        checking_once=("nbr_minus", "nbr_plus"),
        pw_in=cur.reshape(n_out_b, n_rhs_val, n_in_val, n_outer_last, n_ax_last),
        symbol=sym_arr.reshape(n_out_val, n_in_val, n_outer_last, n_ax_last),
        pw_out=out_arr.reshape(
            n_out_b, n_rhs_val, n_out_val, n_outer_last, n_ax_last
        ),
        shift_minus=sh_m[last_ax],
        shift_plus=sh_p[last_ax],
        nbr_minus=nb_m_safe[last_ax],
        has_minus=has_m[last_ax],
        nbr_plus=nb_p_safe[last_ax],
        has_plus=has_p[last_ax],
        accumulate=bool(accumulate),
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_permute_channels(
    queue: cl.CommandQueue,
    src_dev: pyopencl.array.Array,
    perm_dev: pyopencl.array.Array,
    *,
    out_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Permute ``(n_ch, n_pts)`` along axis 1 on device in one launch."""
    _, cla = _require_pyopencl()
    src_arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
    perm_arr = ensure_contiguous_device(queue, perm_dev, wait_for=wait_for)
    if (
        src_arr.ndim != 2
        or perm_arr.ndim != 1
        or int(src_arr.shape[1]) != int(perm_arr.shape[0])
    ):
        raise ValueError(
            f"src_dev shape {src_arr.shape} incompatible with perm_dev shape "
            f"{perm_arr.shape}"
        )
    out_arr = (
        out_dev
        if out_dev is not None
        else cla.empty(
            queue, src_arr.shape, dtype=src_arr.dtype, allocator=allocator
        )
    )
    events = collect_events(wait_for, src_arr, perm_arr, out_arr)
    if src_arr.size == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        _ops_attr("dmk_permute_channels_schedule", dmk_permute_channels_schedule),
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        checking_once=("perm",),
        src=src_arr,
        perm=perm_arr,
        out=out_arr,
    )
    attach_event(out_arr, evt)
    return out_arr, evt
