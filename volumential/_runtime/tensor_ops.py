# SPDX-License-Identifier: MIT
"""Generic device-resident tensor and particle primitives on ``loopty 0.8``.

Provides clean top-level polymorphic ``loopty.kernel`` definitions and
device-resident OpenCL wrappers shared by wranglers and DMK:

- :func:`contract_axis` and :func:`tensor_contract_nd`,
- :func:`gather_boxes` and :func:`scatter_boxes`,
- :func:`gather_leaf_particles` and :func:`scatter_add_leaf_particles`.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from functools import lru_cache
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from lanky.prelude import Int, Real
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    kernel,
    reduce_sum,
)
from loopty.math import real, where

from volumential._runtime.device import (
    attach_event,
    choose_gpu_2d_wg,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)


T_any = DType("T_any", default=Real)
T_int = DType("T_int", default=Int, kind="integer")
T_x = DType("T_x", default=Real, kind="inexact")
T_mat = DType("T_mat", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")
T_w = DType("T_w", default=Real, kind="inexact")

_COMPILED_LOCKS: WeakKeyDictionary[Any, threading.Lock] = WeakKeyDictionary()
_COMPILED_LOCKS_GUARD = threading.Lock()


def _launch_compiled(
    compiled: Any,
    *,
    queue: cl.CommandQueue,
    wait_for: Sequence[cl.Event] | None,
    **kwargs: Any,
) -> cl.Event:
    """Invoke *compiled* and capture its completion event atomically."""
    with _COMPILED_LOCKS_GUARD:
        lock = _COMPILED_LOCKS.get(compiled)
        if lock is None:
            lock = threading.Lock()
            _COMPILED_LOCKS[compiled] = lock
    with lock:
        compiled(queue=queue, wait_for=wait_for or None, **kwargs)
        return compiled.last_event or cl.enqueue_marker(queue, wait_for=wait_for or None)


def _is_complex_dtype(dtype: np.dtype) -> bool:
    """Return ``True`` if *dtype* is a complex floating-point dtype."""
    return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))


@kernel
def pack_int_to_inexact_kernel(
    src: Arr[Fin[n], T_int],  # noqa: F821
    out: Arr[Fin[n], T_out],  # noqa: F821
):
    """Pack and cast a possibly strided 1D integer array to a contiguous inexact array."""
    for i in out.dom:
        out[i] = src[i]


@lru_cache(maxsize=16)
def _pack_int_to_inexact_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``pack_int_to_inexact_kernel``."""
    k = pack_int_to_inexact_kernel
    if transform_kind == "gpu":
        if int(wg_size) < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        return (
            Schedule(k, target="opencl")
            .split(k.i, int(wg_size))
            .on_groups(k.i.outer, axis=0)
            .on_items(k.i.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.i)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


def pack_int_to_inexact(
    queue: cl.CommandQueue,
    src_dev: cla.Array,
    dtype: np.dtype | type,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cla.Array:
    """Pack and promote a possibly strided 1D integer device array on device."""
    target_dtype = np.dtype(dtype)
    deps = collect_events(wait_for, src_dev)
    out = cla.empty(queue, (int(src_dev.size),), dtype=target_dtype)
    if int(src_dev.size) == 0:
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        attach_event(out, evt)
        return out
    transform_kind, wg_size = resolve_transform_kind(queue, transform)

    def _launch(kind: str, wg: int) -> cl.Event:
        compiled = _pack_int_to_inexact_schedule(kind, wg).compiled(queue.context)
        return _launch_compiled(
            compiled, queue=queue, wait_for=deps, src=src_dev, out=out
        )

    try:
        evt = _launch(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1)
        else:
            raise
    attach_event(out, evt)
    return out


def _as_i32_indices(
    queue: cl.CommandQueue,
    arr: cla.Array,
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cla.Array:
    """Return *arr* zero-copy if ``int32``, else cast to ``int32`` waiting on *wait_for*."""
    if np.dtype(arr.dtype) == np.int32:
        return arr
    deps = collect_events(wait_for, arr)
    if deps:
        cl.enqueue_barrier(queue, wait_for=deps)
    return arr.with_queue(queue).astype(np.int32, queue=queue)


def _get_compiled(
    cache_owner: Any | None,
    ctx: cl.Context,
    key: tuple[Any, ...],
    sched: Schedule,
    *,
    check_once: tuple[str, ...] = (),
):
    """Compile *sched* on *ctx* (reusing loopty's context cache and optional owner handle)."""
    if cache_owner is not None:
        local = getattr(cache_owner, "_runtime_loopty_compiled", None)
        if local is None:
            local = {}
            cache_owner._runtime_loopty_compiled = local
        compiled = local.get(key)
        if compiled is not None and compiled.context == ctx:
            return compiled
        compiled = sched.compiled(ctx)
        if check_once:
            compiled = compiled.checking_once(*check_once)
        local[key] = compiled
        return compiled
    compiled = sched.compiled(ctx)
    if check_once:
        compiled = compiled.checking_once(*check_once)
    return compiled


# {{{ Top-level loopty 0.8 @kernel definitions


@kernel
def contract_axis_kernel(
    x: Arr[Fin[outer], Fin[n_in], Fin[inner], T_x],  # noqa: F821
    mat: Arr[Fin[n_out], Fin[n_in], T_mat],  # noqa: F821
    out: Arr[Fin[outer], Fin[n_out], Fin[inner], T_out],  # noqa: F821
    *,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Apply batched 1D tensor contraction ``out[b, o, r] (+)= sum_p mat[o, p] * x[b, p, r]``."""
    for b in out.dom:
        for o in out.dom[b]:
            for r in out.dom[b, o]:
                if take_real:
                    if accumulate:
                        out[b, o, r] += real(
                            reduce_sum(mat[o, p] * x[b, p, r] for p in mat.dom[o])
                        )
                    else:
                        out[b, o, r] = real(
                            reduce_sum(mat[o, p] * x[b, p, r] for p in mat.dom[o])
                        )
                elif accumulate:
                    out[b, o, r] += reduce_sum(
                        mat[o, p] * x[b, p, r] for p in mat.dom[o]
                    )
                else:
                    out[b, o, r] = reduce_sum(
                        mat[o, p] * x[b, p, r] for p in mat.dom[o]
                    )


@kernel
def gather_boxes_kernel(
    src: Arr[Fin[n_src], Fin[stride], T_any],  # noqa: F821
    indices: Arr[Fin[n_sel], Fin[n_src]],  # noqa: F821
    out: Arr[Fin[n_sel], Fin[stride], T_any],  # noqa: F821
):
    """Gather selected box slices ``out[i, s] = src[indices[i], s]``."""
    for i in out.dom:
        for s in out.dom[i]:
            out[i, s] = src[indices[i], s]


@kernel
def scatter_boxes_kernel(
    src: Arr[Fin[n_sel], Fin[stride], T_any],  # noqa: F821
    indices: Arr[Fin[n_sel], Distinct[Fin[n_dst]]],  # noqa: F821
    out: Arr[Fin[n_dst], Fin[stride], T_any],  # noqa: F821
    *,
    accumulate: Const[bool] = True,
):
    """Scatter (or add) box slices ``out[indices[i], s] (+)= src[i, s]``."""
    for i in src.dom:
        for s in src.dom[i]:
            if accumulate:
                out[indices[i], s] += src[i, s]
            else:
                out[indices[i], s] = src[i, s]


@kernel
def gather_leaf_particles_kernel(
    values: Arr[Fin[n_ch], Fin[n_pts], T_x],  # noqa: F821
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],  # noqa: F821
    out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_out],  # noqa: F821
):
    """Gather leaf particle values into ``(n_leaves, n_ch, n_q)``."""
    for leaf in out.dom:
        for c in out.dom[leaf]:
            for m in out.dom[leaf, c]:
                out[leaf, c, m] = values[c, gather_idx[leaf, m]]


@kernel
def gather_leaf_particles_weighted_kernel(
    values: Arr[Fin[n_ch], Fin[n_pts], T_x],  # noqa: F821
    weights: Arr[Fin[n_pts], T_w],  # noqa: F821
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],  # noqa: F821
    out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_out],  # noqa: F821
):
    """Gather quadrature-weighted leaf particle values into ``(n_leaves, n_ch, n_q)``."""
    for leaf in out.dom:
        for c in out.dom[leaf]:
            for m in out.dom[leaf, c]:
                out[leaf, c, m] = (
                    values[c, gather_idx[leaf, m]] * weights[gather_idx[leaf, m]]
                )


@kernel
def scatter_add_leaf_particles_kernel(
    box_values: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_x],  # noqa: F821
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Distinct[Fin[n_pts]]],  # noqa: F821
    out: Arr[Fin[n_ch], Fin[n_pts], T_out],  # noqa: F821
    *,
    accumulate: Const[bool] = True,
):
    """Scatter (or add) leaf box values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``."""
    for leaf in box_values.dom:
        for c in box_values.dom[leaf]:
            for m in box_values.dom[leaf, c]:
                if accumulate:
                    out[c, gather_idx[leaf, m]] += box_values[leaf, c, m]
                else:
                    out[c, gather_idx[leaf, m]] = box_values[leaf, c, m]


@kernel
def copy_2d_contiguous_kernel(
    src: Arr[Fin[nrows], Fin[ncols], T_any],  # noqa: F821
    out: Arr[Fin[nrows], Fin[ncols], T_any],  # noqa: F821
):
    """Copy a 2D (possibly Fortran-contiguous) array to C-contiguous storage."""
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = src[i, j]


@kernel
def invert_permutation_kernel(
    mapped_ids: Arr[Fin[n], Distinct[Fin[n]]],  # noqa: F821
    inv_ids: Arr[Fin[n], T_int],  # noqa: F821
):
    """Invert a permutation ``inv_ids[mapped_ids[i]] = i`` on device."""
    for i in mapped_ids.dom:
        inv_ids[mapped_ids[i]] = i


@kernel
def count_out_of_range_kernel(
    vals: Arr[Fin[n_blocks], Ragged["blk"], T_int],  # noqa: F821, UP037
    lo: np.int64,
    hi: np.int64,
    out: Arr[Fin[n_blocks], np.int64],  # noqa: F821
):
    """Count per-block integer entries outside ``[lo, hi)``."""
    for b in out.dom:
        out[b] = reduce_sum(
            where((vals[b, j] < lo) | (vals[b, j] >= hi), 1, 0)
            for j in vals.dom[b]
        )


@kernel
def count_indexed_mismatch_kernel(
    values: Arr[Fin[n_values], T_int],  # noqa: F821
    indices: Arr[Fin[n_blocks], Ragged["blk"], Fin[n_values]],  # noqa: F821, UP037
    expected: np.int64,
    out: Arr[Fin[n_blocks], np.int64],  # noqa: F821
):
    """Count per-block entries where ``values[indices[b, j]] != expected``."""
    for b in out.dom:
        out[b] = reduce_sum(
            where(values[indices[b, j]] != expected, 1, 0)
            for j in indices.dom[b]
        )


@kernel
def modulo_int_kernel(
    ids: Arr[Fin[n], T_int],  # noqa: F821
    divisor: T_int,
    out: Arr[Fin[n], T_int],  # noqa: F821
):
    """Compute elementwise remainder ``out[i] = ids[i] % divisor``."""
    for i in out.dom:
        out[i] = ids[i] % divisor


@kernel
def expand_csr_row_ids_kernel(
    row_ids: Arr[Fin[n_rows], T_int],  # noqa: F821
    out: Arr[Fin[n_rows], Ragged["entries"], T_int],  # noqa: F821, UP037
):
    """Expand CSR row offsets into flat per-entry row indices ``out[r, j] = row_ids[r]``."""
    for r in out.dom:
        for j in out.dom[r]:
            out[r, j] = row_ids[r]


@kernel
def permute_leaf_local_kernel(
    src: Arr[Fin[n_leaves], Fin[n_q], T_any],  # noqa: F821
    local_perm: Arr[Fin[n_q], Fin[n_q]],  # noqa: F821
    out: Arr[Fin[n_leaves], Fin[n_q], T_any],  # noqa: F821
):
    """Apply an identical local permutation ``local_perm`` within every leaf box."""
    for leaf in out.dom:
        for q in out.dom[leaf]:
            out[leaf, q] = src[leaf, local_perm[q]]


@kernel
def permute_leaf_factored_kernel(
    src: Arr[Fin[n_leaves], Fin[n_q], T_any],  # noqa: F821
    leaf_map: Arr[Fin[n_leaves], Fin[n_leaves]],  # noqa: F821
    local_perm: Arr[Fin[n_q], Fin[n_q]],  # noqa: F821
    out: Arr[Fin[n_leaves], Fin[n_q], T_any],  # noqa: F821
):
    """Apply a factored leaf-and-local permutation ``src[leaf_map[leaf], local_perm[q]]``."""
    for leaf in out.dom:
        for q in out.dom[leaf]:
            out[leaf, q] = src[leaf_map[leaf], local_perm[q]]


# }}}


# {{{ Checked OpenCL schedules


@lru_cache(maxsize=64)
def contract_axis_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``contract_axis_kernel``."""
    k = contract_axis_kernel
    if transform_kind == "gpu":
        inner_wg = int(wg_size)
        outer_wg = int(outer_wg_size)
        if inner_wg < 1 or outer_wg < 1:
            raise ValueError(
                f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
            )
        if inner_wg == 1 and outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.b, outer_wg)
                .on_groups(k.b.outer, axis=0)
                .on_groups(k.o, axis=1)
                .on_items(k.b.inner, axis=0)
            )
        if outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.b, outer_wg)
                .on_groups(k.b.outer, axis=1)
                .on_items(k.b.inner, axis=1)
                .on_groups(k.o, axis=2)
                .split(k.r, inner_wg)
                .on_groups(k.r.outer, axis=0)
                .on_items(k.r.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.b, axis=1)
            .on_groups(k.o, axis=2)
            .split(k.r, inner_wg)
            .on_groups(k.r.outer, axis=0)
            .on_items(k.r.inner)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.b)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=64)
def gather_boxes_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``gather_boxes_kernel``."""
    k = gather_boxes_kernel
    if transform_kind == "gpu":
        inner_wg = int(wg_size)
        outer_wg = int(outer_wg_size)
        if inner_wg < 1 or outer_wg < 1:
            raise ValueError(
                f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
            )
        if inner_wg == 1 and outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.i, outer_wg)
                .on_groups(k.i.outer, axis=0)
                .on_items(k.i.inner, axis=0)
            )
        if outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.i, outer_wg)
                .on_groups(k.i.outer, axis=1)
                .on_items(k.i.inner, axis=1)
                .split(k.s, inner_wg)
                .on_groups(k.s.outer, axis=0)
                .on_items(k.s.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.i, axis=1)
            .split(k.s, inner_wg)
            .on_groups(k.s.outer, axis=0)
            .on_items(k.s.inner)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.i)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=64)
def scatter_boxes_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``scatter_boxes_kernel``."""
    k = scatter_boxes_kernel
    if transform_kind == "gpu":
        inner_wg = int(wg_size)
        outer_wg = int(outer_wg_size)
        if inner_wg < 1 or outer_wg < 1:
            raise ValueError(
                f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
            )
        if inner_wg == 1 and outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.i, outer_wg)
                .on_groups(k.i.outer, axis=0)
                .on_items(k.i.inner, axis=0)
            )
        if outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.i, outer_wg)
                .on_groups(k.i.outer, axis=1)
                .on_items(k.i.inner, axis=1)
                .split(k.s, inner_wg)
                .on_groups(k.s.outer, axis=0)
                .on_items(k.s.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.i, axis=1)
            .split(k.s, inner_wg)
            .on_groups(k.s.outer, axis=0)
            .on_items(k.s.inner)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.i)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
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
    if transform_kind == "gpu":
        inner_wg = int(wg_size)
        outer_wg = int(outer_wg_size)
        if inner_wg < 1 or outer_wg < 1:
            raise ValueError(
                f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
            )
        if inner_wg == 1 and outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.leaf, outer_wg)
                .on_groups(k.leaf.outer, axis=0)
                .on_items(k.leaf.inner, axis=0)
            )
        if outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.leaf, outer_wg)
                .on_groups(k.leaf.outer, axis=1)
                .on_items(k.leaf.inner, axis=1)
                .split(k.m, inner_wg)
                .on_groups(k.m.outer, axis=0)
                .on_items(k.m.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.leaf, axis=1)
            .split(k.m, inner_wg)
            .on_groups(k.m.outer, axis=0)
            .on_items(k.m.inner)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.leaf)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=64)
def scatter_add_leaf_particles_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``scatter_add_leaf_particles_kernel``."""
    k = scatter_add_leaf_particles_kernel
    if transform_kind == "gpu":
        inner_wg = int(wg_size)
        outer_wg = int(outer_wg_size)
        if inner_wg < 1 or outer_wg < 1:
            raise ValueError(
                f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
            )
        if inner_wg == 1 and outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.leaf, outer_wg)
                .on_groups(k.leaf.outer, axis=0)
                .on_items(k.leaf.inner, axis=0)
            )
        if outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.leaf, outer_wg)
                .on_groups(k.leaf.outer, axis=1)
                .on_items(k.leaf.inner, axis=1)
                .split(k.m, inner_wg)
                .on_groups(k.m.outer, axis=0)
                .on_items(k.m.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.leaf, axis=1)
            .split(k.m, inner_wg)
            .on_groups(k.m.outer, axis=0)
            .on_items(k.m.inner)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.leaf)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=64)
def copy_2d_contiguous_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``copy_2d_contiguous_kernel``."""
    k = copy_2d_contiguous_kernel
    if transform_kind == "gpu":
        inner_wg = int(wg_size)
        outer_wg = int(outer_wg_size)
        if inner_wg < 1 or outer_wg < 1:
            raise ValueError(
                f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
            )
        if inner_wg == 1 and outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.i, outer_wg)
                .on_groups(k.i.outer, axis=0)
                .on_items(k.i.inner, axis=0)
            )
        if outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.i, outer_wg)
                .on_groups(k.i.outer, axis=1)
                .on_items(k.i.inner, axis=1)
                .split(k.j, inner_wg)
                .on_groups(k.j.outer, axis=0)
                .on_items(k.j.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.i, axis=1)
            .split(k.j, inner_wg)
            .on_groups(k.j.outer, axis=0)
            .on_items(k.j.inner)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.i)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=16)
def invert_permutation_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``invert_permutation_kernel``."""
    k = invert_permutation_kernel
    if transform_kind == "gpu":
        if int(wg_size) < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        return (
            Schedule(k, target="opencl")
            .split(k.i, int(wg_size))
            .on_groups(k.i.outer, axis=0)
            .on_items(k.i.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.i)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=16)
def count_out_of_range_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``count_out_of_range_kernel``."""
    k = count_out_of_range_kernel
    if transform_kind == "gpu":
        if int(wg_size) < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        return (
            Schedule(k, target="opencl")
            .split(k.b, int(wg_size))
            .on_groups(k.b.outer, axis=0)
            .on_items(k.b.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.b)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=16)
def count_indexed_mismatch_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``count_indexed_mismatch_kernel``."""
    k = count_indexed_mismatch_kernel
    if transform_kind == "gpu":
        if int(wg_size) < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        return (
            Schedule(k, target="opencl")
            .split(k.b, int(wg_size))
            .on_groups(k.b.outer, axis=0)
            .on_items(k.b.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.b)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=16)
def modulo_int_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``modulo_int_kernel``."""
    k = modulo_int_kernel
    if transform_kind == "gpu":
        if int(wg_size) < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        return (
            Schedule(k, target="opencl")
            .split(k.i, int(wg_size))
            .on_groups(k.i.outer, axis=0)
            .on_items(k.i.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.i)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=16)
def expand_csr_row_ids_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``expand_csr_row_ids_kernel``."""
    k = expand_csr_row_ids_kernel
    if transform_kind == "gpu":
        if int(wg_size) < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        return (
            Schedule(k, target="opencl")
            .split(k.r, int(wg_size))
            .on_groups(k.r.outer, axis=0)
            .on_items(k.r.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.r)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=64)
def permute_leaf_local_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``permute_leaf_local_kernel``."""
    k = permute_leaf_local_kernel
    if transform_kind == "gpu":
        inner_wg = int(wg_size)
        outer_wg = int(outer_wg_size)
        if inner_wg < 1 or outer_wg < 1:
            raise ValueError(
                f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
            )
        if inner_wg == 1 and outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.leaf, outer_wg)
                .on_groups(k.leaf.outer, axis=0)
                .on_items(k.leaf.inner, axis=0)
            )
        if outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.leaf, outer_wg)
                .on_groups(k.leaf.outer, axis=1)
                .on_items(k.leaf.inner, axis=1)
                .split(k.q, inner_wg)
                .on_groups(k.q.outer, axis=0)
                .on_items(k.q.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.leaf, axis=1)
            .split(k.q, inner_wg)
            .on_groups(k.q.outer, axis=0)
            .on_items(k.q.inner)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.leaf)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


@lru_cache(maxsize=64)
def permute_leaf_factored_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``permute_leaf_factored_kernel``."""
    k = permute_leaf_factored_kernel
    if transform_kind == "gpu":
        inner_wg = int(wg_size)
        outer_wg = int(outer_wg_size)
        if inner_wg < 1 or outer_wg < 1:
            raise ValueError(
                f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
            )
        if inner_wg == 1 and outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.leaf, outer_wg)
                .on_groups(k.leaf.outer, axis=0)
                .on_items(k.leaf.inner, axis=0)
            )
        if outer_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.leaf, outer_wg)
                .on_groups(k.leaf.outer, axis=1)
                .on_items(k.leaf.inner, axis=1)
                .split(k.q, inner_wg)
                .on_groups(k.q.outer, axis=0)
                .on_items(k.q.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.leaf, axis=1)
            .split(k.q, inner_wg)
            .on_groups(k.q.outer, axis=0)
            .on_items(k.q.inner)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.leaf)
    raise ValueError(
        f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
    )


# }}}


# {{{ Public OpenCL device wrappers


def contract_axis(
    queue: cl.CommandQueue,
    x_dev: cla.Array | np.ndarray,
    mat_dev: cla.Array | np.ndarray,
    outer_size: int,
    n_in: int,
    n_out: int,
    inner_size: int,
    *,
    out_dev: cla.Array | None = None,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Apply a 1D batched contraction ``(outer, n_in, inner) -> (outer, n_out, inner)``.

    :arg queue: OpenCL command queue.
    :arg x_dev: input array with ``outer_size * n_in * inner_size`` elements.
    :arg mat_dev: 2D contraction matrix of shape ``(n_out, n_in)``.
    :arg outer_size: batch size preceding the contracted axis.
    :arg n_in: input length along the contracted axis.
    :arg n_out: output length along the contracted axis.
    :arg inner_size: trailing stride after the contracted axis.
    :arg out_dev: optional preallocated output device array.
    :arg out_dtype: optional output dtype (defaults to promoted dtype of inputs,
        or ``out_dev.dtype`` when *out_dev* is supplied). Passing a real dtype
        for complex inputs extracts the real part directly inside the kernel.
    :arg accumulate: if True, add into *out_dev* instead of overwriting.
    :arg transform: schedule selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional handle caching compiled call wrappers.
    :arg wait_for: optional OpenCL events to wait for.
    :returns: ``(out_dev, event)``.
    """
    outer_size = int(outer_size)
    n_in = int(n_in)
    n_out = int(n_out)
    inner_size = int(inner_size)
    if outer_size < 0 or n_in < 0 or n_out < 0 or inner_size < 0:
        raise ValueError(
            "contraction dimensions must be non-negative; got "
            f"outer_size={outer_size}, n_in={n_in}, n_out={n_out}, inner_size={inner_size}"
        )

    x_arr = ensure_contiguous_device(queue, x_dev)
    mat_arr = ensure_contiguous_device(queue, mat_dev)
    if mat_arr.shape != (n_out, n_in):
        raise ValueError(
            f"mat_dev shape {mat_arr.shape} does not match (n_out={n_out}, n_in={n_in})"
        )
    if x_arr.size != outer_size * n_in * inner_size:
        raise ValueError(
            f"x_dev size {x_arr.size} does not match "
            f"outer*n_in*inner = {outer_size}*{n_in}*{inner_size}"
        )

    x_dtype = np.dtype(x_arr.dtype)
    mat_dtype = np.dtype(mat_arr.dtype)
    if out_dev is not None:
        if not isinstance(out_dev, cla.Array):
            raise TypeError("out_dev must be a pyopencl.array.Array")
        if not out_dev.flags.c_contiguous:
            raise ValueError("out_dev must be C-contiguous")
        if out_dev.size != outer_size * n_out * inner_size:
            raise ValueError(
                f"out_dev size {out_dev.size} does not match "
                f"outer*n_out*inner = {outer_size}*{n_out}*{inner_size}"
            )
        resolved_out_dtype = np.dtype(out_dev.dtype)
        out_arr = out_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_dev to be provided")
        resolved_out_dtype = (
            np.dtype(out_dtype)
            if out_dtype is not None
            else np.result_type(x_dtype, mat_dtype)
        )
        out_arr = cla.empty(
            queue,
            (outer_size, n_out, inner_size),
            dtype=resolved_out_dtype,
            allocator=allocator,
        )

    events = collect_events(wait_for, x_arr, mat_arr, out_arr)
    if outer_size == 0 or n_out == 0 or inner_size == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt
    if n_in == 0:
        if not accumulate:
            out_arr.fill(0, queue=queue, wait_for=events or None)
            events = collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, inner_size, outer_size)
        if transform_kind == "gpu"
        else (1, 1)
    )
    work_dtype = np.result_type(x_dtype, mat_dtype)
    take_real = _is_complex_dtype(work_dtype) and not _is_complex_dtype(
        resolved_out_dtype
    )

    def _launch(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        sched = contract_axis_schedule(kind, in_wg, out_wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("contract_axis", kind, in_wg, out_wg),
            sched,
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            x=x_arr.reshape(outer_size, n_in, inner_size),
            mat=mat_arr,
            out=out_arr.reshape(outer_size, n_out, inner_size),
            take_real=take_real,
            accumulate=bool(accumulate),
        )

    try:
        evt = _launch(transform_kind, inner_wg, outer_wg)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1, 1)
        else:
            raise
    attach_event(out_arr, evt)
    return out_arr, evt


def tensor_contract_nd(
    queue: cl.CommandQueue,
    x_dev: cla.Array | np.ndarray,
    mats_dev: Sequence[cla.Array | np.ndarray],
    *,
    out_dev: cla.Array | None = None,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Separable N-D tensor contraction along the trailing ``len(mats_dev)`` axes.

    Given ``x_dev`` of shape ``(*batch, n_in_0, ..., n_in_{d-1})`` and 1D
    factor matrices ``mats_dev[a]`` of shape ``(n_out_a, n_in_a)``, executes
    ``d`` sequential 1D sweeps via :func:`contract_axis`.
    """
    mats = [ensure_contiguous_device(queue, m) for m in mats_dev]
    dim = len(mats)
    if dim < 1:
        raise ValueError("mats_dev must contain at least one matrix")

    cur = ensure_contiguous_device(queue, x_dev)
    if cur.ndim < dim:
        raise ValueError(
            f"x_dev ndim={cur.ndim} is smaller than len(mats_dev)={dim}"
        )

    batch_shape = cur.shape[:-dim]
    in_axes = list(cur.shape[-dim:])
    out_axes: list[int] = []
    for ax, mat in enumerate(mats):
        if mat.ndim != 2:
            raise ValueError(f"mats_dev[{ax}] must be 2D, got shape {mat.shape}")
        if mat.shape[1] != in_axes[ax]:
            raise ValueError(
                f"axis {ax} mismatch: x_dev has {in_axes[ax]}, "
                f"mats_dev[{ax}] has shape {mat.shape}"
            )
        out_axes.append(int(mat.shape[0]))

    final_shape = (*batch_shape, *out_axes)
    if out_dev is not None and out_dev.shape != final_shape:
        raise ValueError(
            f"out_dev shape {out_dev.shape} does not match expected {final_shape}"
        )

    batch_size = int(math.prod(batch_shape)) if batch_shape else 1
    cur_axes = list(in_axes)
    cur_wait: Sequence[cl.Event] | None = wait_for
    last_evt: cl.Event | None = None

    for ax in range(dim):
        is_last = ax == dim - 1
        outer_size = batch_size * int(math.prod(cur_axes[:ax]))
        n_in = cur_axes[ax]
        n_out = out_axes[ax]
        inner_size = int(math.prod(cur_axes[ax + 1 :]))
        next_axes = [*cur_axes[:ax], n_out, *cur_axes[ax + 1 :]]
        next_shape = (*batch_shape, *next_axes)

        if is_last:
            target_out = out_dev
            target_dtype = out_dtype
            use_accum = accumulate
        else:
            target_out = None
            target_dtype = np.result_type(cur.dtype, mats[ax].dtype)
            use_accum = False

        res_flat, last_evt = contract_axis(
            queue,
            cur,
            mats[ax],
            outer_size,
            n_in,
            n_out,
            inner_size,
            out_dev=target_out,
            out_dtype=target_dtype,
            accumulate=use_accum,
            transform=transform,
            cache_owner=cache_owner,
            wait_for=cur_wait,
            allocator=allocator,
        )
        cur = (
            res_flat
            if is_last and target_out is not None
            else res_flat.reshape(next_shape)
        )
        if not (is_last and target_out is not None):
            attach_event(cur, last_evt)
        cur_axes = next_axes
        cur_wait = [last_evt]

    assert last_evt is not None
    return cur, last_evt


def gather_boxes(
    queue: cl.CommandQueue,
    src_dev: cla.Array | np.ndarray,
    indices_dev: cla.Array | np.ndarray,
    *,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Gather selected box slices ``out[i, ...] = src[indices[i], ...]`` on device."""
    src_arr = ensure_contiguous_device(queue, src_dev)
    idx_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, indices_dev), wait_for=wait_for
    )
    if idx_arr.ndim != 1:
        raise ValueError(f"indices_dev must be 1D, got shape {idx_arr.shape}")

    n_src = int(src_arr.shape[0])
    tail_shape = src_arr.shape[1:]
    stride = int(math.prod(tail_shape)) if tail_shape else 1
    n_sel = int(idx_arr.size)
    dtype = np.dtype(src_arr.dtype)

    if out_dev is None:
        out_arr = cla.empty(
            queue, (n_sel, *tail_shape), dtype=dtype, allocator=allocator
        )
    else:
        if out_dev.shape != (n_sel, *tail_shape):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(n_sel, *tail_shape)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, src_arr, idx_arr, out_arr)
    if n_sel == 0 or stride == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, stride, n_sel)
        if transform_kind == "gpu"
        else (1, 1)
    )

    def _launch_gather(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        sched = gather_boxes_schedule(kind, in_wg, out_wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("gather_boxes", kind, in_wg, out_wg),
            sched,
            check_once=("indices",),
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            src=src_arr.reshape(n_src, stride),
            indices=idx_arr,
            out=out_arr.reshape(n_sel, stride),
        )

    try:
        evt = _launch_gather(transform_kind, inner_wg, outer_wg)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch_gather("cpu", 1, 1)
        else:
            raise
    attach_event(out_arr, evt)
    return out_arr, evt


def scatter_boxes(
    queue: cl.CommandQueue,
    src_dev: cla.Array | np.ndarray,
    indices_dev: cla.Array | np.ndarray,
    out_dev: cla.Array,
    *,
    accumulate: bool = True,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Scatter (or add) box slices ``out[indices[i], ...] (+)= src[i, ...]`` on device.

    The destination indices in *indices_dev* must be pairwise distinct so no
    atomic operations are needed.
    """
    src_arr = ensure_contiguous_device(queue, src_dev)
    idx_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, indices_dev), wait_for=wait_for
    )
    if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
        raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
    if idx_arr.ndim != 1 or int(idx_arr.size) != int(src_arr.shape[0]):
        raise ValueError("indices_dev length must match src_dev.shape[0]")
    if src_arr.shape[1:] != out_dev.shape[1:]:
        raise ValueError("src_dev and out_dev must share identical trailing shapes")

    n_dst = int(out_dev.shape[0])
    n_sel = int(idx_arr.size)
    stride = int(math.prod(src_arr.shape[1:])) if src_arr.ndim > 1 else 1
    dtype = np.dtype(out_dev.dtype)
    if np.dtype(src_arr.dtype) != dtype:
        raise ValueError("src_dev and out_dev must share identical dtype")

    events = collect_events(wait_for, src_arr, idx_arr, out_dev)
    if n_sel == 0 or stride == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_dev, evt)
        return out_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, stride, n_sel)
        if transform_kind == "gpu"
        else (1, 1)
    )

    def _launch_scatter(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        sched = scatter_boxes_schedule(kind, in_wg, out_wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("scatter_boxes", kind, in_wg, out_wg),
            sched,
            check_once=("indices",),
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            src=src_arr.reshape(n_sel, stride),
            indices=idx_arr,
            out=out_dev.reshape(n_dst, stride),
            accumulate=bool(accumulate),
        )

    try:
        evt = _launch_scatter(transform_kind, inner_wg, outer_wg)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch_scatter("cpu", 1, 1)
        else:
            raise
    attach_event(out_dev, evt)
    return out_dev, evt


def gather_leaf_particles(
    queue: cl.CommandQueue,
    values_dev: cla.Array | np.ndarray,
    gather_idx_dev: cla.Array | np.ndarray,
    *,
    weights_dev: cla.Array | np.ndarray | None = None,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Gather leaf particle values into ``(n_leaves, n_ch, n_q)`` tensor layout.

    :arg values_dev: shape ``(n_ch, n_pts)`` particle values.
    :arg gather_idx_dev: shape ``(n_leaves, n_q)`` integer gather indices.
    :arg weights_dev: optional shape ``(n_pts,)`` quadrature weights multiplied
        in-kernel.
    """
    val_arr = ensure_contiguous_device(queue, values_dev)
    idx_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, gather_idx_dev), wait_for=wait_for
    )
    w_arr = (
        ensure_contiguous_device(queue, weights_dev)
        if weights_dev is not None
        else None
    )

    if val_arr.ndim != 2:
        raise ValueError(
            f"values_dev must have shape (n_ch, n_pts), got {val_arr.shape}"
        )
    if idx_arr.ndim != 2:
        raise ValueError(
            f"gather_idx_dev must have shape (n_leaves, n_q), got {idx_arr.shape}"
        )

    n_ch = int(val_arr.shape[0])
    n_leaves, n_q = int(idx_arr.shape[0]), int(idx_arr.shape[1])
    val_dtype = np.dtype(val_arr.dtype)
    w_dtype = np.dtype(w_arr.dtype) if w_arr is not None else None

    if out_dev is None:
        out_dtype = (
            np.result_type(val_dtype, w_dtype) if w_dtype is not None else val_dtype
        )
        out_arr = cla.empty(
            queue, (n_leaves, n_ch, n_q), dtype=out_dtype, allocator=allocator
        )
    else:
        if out_dev.shape != (n_leaves, n_ch, n_q):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(n_leaves, n_ch, n_q)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, val_arr, idx_arr, w_arr, out_arr)
    if n_leaves == 0 or n_ch == 0 or n_q == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, n_q, n_leaves)
        if transform_kind == "gpu"
        else (1, 1)
    )
    weighted = w_arr is not None

    def _launch_gather_leaf(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        sched = gather_leaf_particles_schedule(
            kind, in_wg, weighted=weighted, outer_wg_size=out_wg
        )
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("gather_leaf_particles", weighted, kind, in_wg, out_wg),
            sched,
            check_once=("gather_idx",),
        )
        if weighted:
            return _launch_compiled(
                compiled,
                queue=queue,
                wait_for=events,
                values=val_arr,
                weights=w_arr,
                gather_idx=idx_arr,
                out=out_arr,
            )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            values=val_arr,
            gather_idx=idx_arr,
            out=out_arr,
        )

    try:
        evt = _launch_gather_leaf(transform_kind, inner_wg, outer_wg)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch_gather_leaf("cpu", 1, 1)
        else:
            raise
    attach_event(out_arr, evt)
    return out_arr, evt


def scatter_add_leaf_particles(
    queue: cl.CommandQueue,
    box_values_dev: cla.Array | np.ndarray,
    gather_idx_dev: cla.Array | np.ndarray,
    out_dev: cla.Array,
    *,
    accumulate: bool = True,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Scatter (or add) leaf box values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``.

    Each leaf must own disjoint particle indices in *gather_idx_dev*.
    """
    box_arr = ensure_contiguous_device(queue, box_values_dev)
    idx_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, gather_idx_dev), wait_for=wait_for
    )
    if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
        raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
    if box_arr.ndim != 3:
        raise ValueError(
            f"box_values_dev must have shape (n_leaves, n_ch, n_q), got {box_arr.shape}"
        )
    if idx_arr.ndim != 2 or idx_arr.shape != (box_arr.shape[0], box_arr.shape[2]):
        raise ValueError("gather_idx_dev shape must match (n_leaves, n_q)")
    if out_dev.ndim != 2 or out_dev.shape[0] != box_arr.shape[1]:
        raise ValueError("out_dev must have shape (n_ch, n_pts)")

    n_leaves, n_ch, n_q = (int(s) for s in box_arr.shape)
    events = collect_events(wait_for, box_arr, idx_arr, out_dev)
    if n_leaves == 0 or n_ch == 0 or n_q == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_dev, evt)
        return out_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, n_q, n_leaves)
        if transform_kind == "gpu"
        else (1, 1)
    )

    def _launch_scatter_leaf(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        sched = scatter_add_leaf_particles_schedule(kind, in_wg, out_wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("scatter_add_leaf_particles", kind, in_wg, out_wg),
            sched,
            check_once=("gather_idx",),
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            box_values=box_arr,
            gather_idx=idx_arr,
            out=out_dev,
            accumulate=bool(accumulate),
        )

    try:
        evt = _launch_scatter_leaf(transform_kind, inner_wg, outer_wg)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch_scatter_leaf("cpu", 1, 1)
        else:
            raise
    attach_event(out_dev, evt)
    return out_dev, evt


def _chunk_offsets(
    queue: cl.CommandQueue, n: int, transform_kind: str
) -> tuple[int, cla.Array]:
    """Partition ``0..n`` into balanced block offsets for parallel device reductions."""
    max_blocks = 256 if transform_kind == "gpu" else 64
    n_blocks = max(1, min(int(n), max_blocks))
    offsets_h = np.linspace(0, int(n), n_blocks + 1, dtype=np.int32)
    return n_blocks, cla.to_device(queue, offsets_h)


def copy_2d_contiguous(
    queue: cl.CommandQueue,
    src_dev: cla.Array,
    *,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Copy a 2D (e.g. Fortran-contiguous) device array into C-contiguous storage."""
    if not isinstance(src_dev, cla.Array) or src_dev.ndim != 2:
        raise ValueError("copy_2d_contiguous requires a 2D pyopencl.array.Array")
    nrows, ncols = int(src_dev.shape[0]), int(src_dev.shape[1])
    if out_dev is None:
        out_arr = cla.empty(
            queue, (nrows, ncols), dtype=src_dev.dtype, allocator=allocator
        )
    else:
        if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
            raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
        if out_dev.shape != (nrows, ncols):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(nrows, ncols)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, src_dev, out_arr)
    if nrows == 0 or ncols == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, ncols, nrows)
        if transform_kind == "gpu"
        else (1, 1)
    )

    def _launch(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        sched = copy_2d_contiguous_schedule(kind, in_wg, out_wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("copy_2d_contiguous", kind, in_wg, out_wg),
            sched,
        )
        return _launch_compiled(
            compiled, queue=queue, wait_for=events, src=src_dev, out=out_arr
        )

    try:
        evt = _launch(transform_kind, inner_wg, outer_wg)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1, 1)
        else:
            raise
    attach_event(out_arr, evt)
    return out_arr, evt


def invert_permutation(
    queue: cl.CommandQueue,
    mapped_ids_dev: cla.Array,
    *,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Invert a 1D device permutation ``inv_ids[mapped_ids[i]] = i`` on device."""
    src_arr = ensure_contiguous_device(queue, mapped_ids_dev, wait_for=wait_for)
    if src_arr.ndim != 1:
        raise ValueError(
            f"mapped_ids_dev must be 1D, got shape {src_arr.shape}"
        )
    n = int(src_arr.size)
    out_dtype = np.dtype(src_arr.dtype)
    out_arr = cla.empty(queue, (n,), dtype=out_dtype, allocator=allocator)
    events = collect_events(wait_for, src_arr, out_arr)
    if n == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    idx_arr = _as_i32_indices(queue, src_arr, wait_for=events)
    events = collect_events(events, idx_arr)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)

    def _launch(kind: str, wg: int) -> cl.Event:
        sched = invert_permutation_schedule(kind, wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("invert_permutation", kind, wg),
            sched,
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            mapped_ids=idx_arr,
            inv_ids=out_arr,
        )

    try:
        evt = _launch(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1)
        else:
            raise
    attach_event(out_arr, evt)
    return out_arr, evt


def count_out_of_range(
    queue: cl.CommandQueue,
    values_dev: cla.Array,
    lo: int,
    hi: int,
    *,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> int:
    """Count integer entries in *values_dev* outside ``[lo, hi)`` on device."""
    arr = ensure_contiguous_device(queue, values_dev, wait_for=wait_for)
    n = int(arr.size)
    if n == 0:
        return 0
    flat = arr.ravel()
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    n_blocks, offsets_dev = _chunk_offsets(queue, n, transform_kind)
    block_counts = cla.empty(queue, (n_blocks,), dtype=np.int64)
    events = collect_events(wait_for, flat, offsets_dev, block_counts)

    def _launch(kind: str, wg: int) -> cl.Event:
        sched = count_out_of_range_schedule(kind, wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("count_out_of_range", kind, wg),
            sched,
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            vals=Rows(flat, offsets=offsets_dev),
            lo=np.int64(lo),
            hi=np.int64(hi),
            out=block_counts,
        )

    try:
        evt = _launch(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1)
        else:
            raise
    attach_event(block_counts, evt)
    return int(np.sum(block_counts.get(queue)))


def count_indexed_mismatch(
    queue: cl.CommandQueue,
    values_dev: cla.Array,
    indices_dev: cla.Array | np.ndarray,
    expected: int,
    *,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> int:
    """Count entries where ``values_dev[indices_dev[i]] != expected`` on device."""
    vals = ensure_contiguous_device(queue, values_dev, wait_for=wait_for).ravel()
    idxs_raw = ensure_contiguous_device(queue, indices_dev, wait_for=wait_for).ravel()
    n = int(idxs_raw.size)
    if n == 0:
        return 0
    idxs = _as_i32_indices(queue, idxs_raw, wait_for=wait_for)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    n_blocks, offsets_dev = _chunk_offsets(queue, n, transform_kind)
    block_counts = cla.empty(queue, (n_blocks,), dtype=np.int64)
    events = collect_events(wait_for, vals, idxs, offsets_dev, block_counts)

    def _launch(kind: str, wg: int) -> cl.Event:
        sched = count_indexed_mismatch_schedule(kind, wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("count_indexed_mismatch", kind, wg),
            sched,
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            values=vals,
            indices=Rows(idxs, offsets=offsets_dev),
            expected=np.int64(expected),
            out=block_counts,
        )

    try:
        evt = _launch(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1)
        else:
            raise
    attach_event(block_counts, evt)
    return int(np.sum(block_counts.get(queue)))


def modulo_int(
    queue: cl.CommandQueue,
    ids_dev: cla.Array,
    divisor: int,
    *,
    out_dtype: np.dtype | type = np.int32,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Compute elementwise remainder ``ids_dev % divisor`` on device."""
    divisor_int = int(divisor)
    if divisor_int <= 0:
        raise ValueError(f"divisor must be positive, got {divisor!r}")
    src_arr = ensure_contiguous_device(queue, ids_dev, wait_for=wait_for).ravel()
    n = int(src_arr.size)
    target_dtype = np.dtype(out_dtype)
    events = collect_events(wait_for, src_arr)
    if n == 0:
        out_empty = cla.empty(queue, (0,), dtype=target_dtype, allocator=allocator)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_empty, evt)
        return out_empty, evt

    src_dtype = np.dtype(src_arr.dtype)
    if src_dtype.kind not in "iu":
        raise TypeError(f"ids_dev must have integer dtype, got {src_dtype}")
    if divisor_int > int(np.iinfo(src_dtype).max):
        if divisor_int > int(np.iinfo(np.int64).max):
            raise ValueError(
                f"divisor {divisor_int} exceeds maximum supported int64 range"
            )
        if events:
            cl.enqueue_barrier(queue, wait_for=events)
        src_arr = src_arr.with_queue(queue).astype(np.int64, queue=queue)
        src_dtype = np.dtype(np.int64)
        events = collect_events(events, src_arr)

    divisor_scalar = src_dtype.type(divisor_int)
    work_arr = cla.empty(queue, (n,), dtype=src_dtype, allocator=allocator)
    events = collect_events(events, work_arr)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)

    def _launch(kind: str, wg: int) -> cl.Event:
        sched = modulo_int_schedule(kind, wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("modulo_int", kind, wg),
            sched,
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            ids=src_arr,
            divisor=divisor_scalar,
            out=work_arr,
        )

    try:
        evt = _launch(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1)
        else:
            raise
    attach_event(work_arr, evt)
    if np.dtype(work_arr.dtype) != target_dtype:
        out_arr = work_arr.astype(target_dtype, queue=queue)
        evt = cl.enqueue_marker(queue, wait_for=collect_events([evt], out_arr) or None)
        attach_event(out_arr, evt)
        return out_arr, evt
    return work_arr, evt


def expand_csr_row_ids(
    queue: cl.CommandQueue,
    starts_dev: cla.Array | np.ndarray,
    n_entries: int,
    *,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Expand CSR *starts_dev* of length ``n_rows + 1`` into per-entry row IDs on device."""
    starts_arr = _as_i32_indices(
        queue,
        ensure_contiguous_device(queue, starts_dev, wait_for=wait_for).ravel(),
        wait_for=wait_for,
    )
    n_rows = max(0, int(starts_arr.size) - 1)
    n_entries = int(n_entries)
    out_arr = cla.empty(queue, (n_entries,), dtype=np.int32, allocator=allocator)
    events = collect_events(wait_for, starts_arr, out_arr)
    if n_rows == 0 or n_entries == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    row_ids_dev = cla.arange(queue, n_rows, dtype=np.int32)
    events = collect_events(events, row_ids_dev)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)

    def _launch(kind: str, wg: int) -> cl.Event:
        sched = expand_csr_row_ids_schedule(kind, wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("expand_csr_row_ids", kind, wg),
            sched,
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            row_ids=row_ids_dev,
            out=Rows(out_arr, offsets=starts_arr),
        )

    try:
        evt = _launch(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1)
        else:
            raise
    attach_event(out_arr, evt)
    return out_arr, evt


def permute_leaf_dofs(
    queue: cl.CommandQueue,
    src_dev: cla.Array | np.ndarray,
    local_perm_dev: cla.Array | np.ndarray,
    *,
    leaf_map_dev: cla.Array | np.ndarray | None = None,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Permute ``(n_leaves, n_q)`` leaf DOFs using a compact ``local_perm`` (and optional ``leaf_map``)."""
    src_arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
    if src_arr.ndim != 2:
        raise ValueError(
            f"src_dev must have shape (n_leaves, n_q), got {src_arr.shape}"
        )
    n_leaves, n_q = int(src_arr.shape[0]), int(src_arr.shape[1])
    local_arr = _as_i32_indices(
        queue,
        ensure_contiguous_device(queue, local_perm_dev, wait_for=wait_for).ravel(),
        wait_for=wait_for,
    )
    if int(local_arr.size) != n_q:
        raise ValueError(
            f"local_perm_dev size {local_arr.size} does not match n_q={n_q}"
        )
    leaf_arr: cla.Array | None = None
    if leaf_map_dev is not None:
        leaf_arr = _as_i32_indices(
            queue,
            ensure_contiguous_device(queue, leaf_map_dev, wait_for=wait_for).ravel(),
            wait_for=wait_for,
        )
        if int(leaf_arr.size) != n_leaves:
            raise ValueError(
                f"leaf_map_dev size {leaf_arr.size} does not match n_leaves={n_leaves}"
            )

    if out_dev is None:
        out_arr = cla.empty(
            queue, (n_leaves, n_q), dtype=src_arr.dtype, allocator=allocator
        )
    else:
        if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
            raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
        if out_dev.shape != (n_leaves, n_q):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(n_leaves, n_q)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, src_arr, local_arr, leaf_arr, out_arr)
    if n_leaves == 0 or n_q == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, n_q, n_leaves)
        if transform_kind == "gpu"
        else (1, 1)
    )

    def _launch(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        if leaf_arr is None:
            sched = permute_leaf_local_schedule(kind, in_wg, out_wg)
            compiled = _get_compiled(
                cache_owner,
                queue.context,
                ("permute_leaf_local", kind, in_wg, out_wg),
                sched,
                check_once=("local_perm",),
            )
            return _launch_compiled(
                compiled,
                queue=queue,
                wait_for=events,
                src=src_arr,
                local_perm=local_arr,
                out=out_arr,
            )
        sched = permute_leaf_factored_schedule(kind, in_wg, out_wg)
        compiled = _get_compiled(
            cache_owner,
            queue.context,
            ("permute_leaf_factored", kind, in_wg, out_wg),
            sched,
            check_once=("leaf_map", "local_perm"),
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            src=src_arr,
            leaf_map=leaf_arr,
            local_perm=local_arr,
            out=out_arr,
        )

    try:
        evt = _launch(transform_kind, inner_wg, outer_wg)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch("cpu", 1, 1)
        else:
            raise
    attach_event(out_arr, evt)
    return out_arr, evt


# }}}
