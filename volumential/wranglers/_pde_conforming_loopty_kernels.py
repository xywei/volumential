# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Typed Loopty kernels, checked OpenCL schedules, and cached launchers for PDE-conforming wranglers.

This module centralizes all typed :mod:`loopty` ``@kernel`` definitions and
checked CPU/GPU OpenCL :class:`~loopty.Schedule` builders shared by:

- :mod:`volumential.wranglers.pde_conforming`
- :mod:`volumential.wranglers.fmmlib_pde_conforming`

Kernels provided:

1. :func:`make_extract_modes_kernel` / :func:`extract_modes_schedule`
2. :func:`make_batched_matvec_kernel` / :func:`batched_matvec_schedule`
3. :func:`make_parity_batched_matvec_kernel` / :func:`parity_batched_matvec_schedule`
4. :func:`make_octant_butterfly_scatter_kernel` / :func:`octant_butterfly_scatter_schedule`
5. :func:`make_compressed_list1_csr_kernel` / :func:`compressed_list1_csr_schedule`
6. :func:`make_direct_add_l2p_kernel` / :func:`direct_add_l2p_schedule`
7. :func:`make_gather_scale_slice_kernel` / :func:`gather_scale_slice_schedule`

Symbolic size names inside ``Arr[Fin[n], ...]`` annotations are interpreted by
:mod:`loopty` at trace time; ``ruff: noqa: F821`` suppresses false positives
from static undefined-name lint rules.
"""

from __future__ import annotations

import weakref
from functools import lru_cache
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from lanky.prelude import Fin, Nat
from loopty import Arr, Distinct, Rows, Schedule, kernel, reduce_sum


_DTYPE_NAMES: dict[np.dtype, str] = {
    np.dtype(np.float32): "np.float32",
    np.dtype(np.float64): "np.float64",
    np.dtype(np.complex64): "np.complex64",
    np.dtype(np.complex128): "np.complex128",
}

_COMPILED_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def _dtype_token(dt: np.dtype) -> str:
    """Return the numpy type expression string for a supported scalar dtype."""
    key = np.dtype(dt)
    try:
        return _DTYPE_NAMES[key]
    except KeyError as exc:
        raise TypeError(
            f"unsupported Loopty kernel dtype {key!r}; "
            f"expected one of {tuple(d.name for d in _DTYPE_NAMES)}"
        ) from exc


def _bind_kernel_dtypes(fn: Any, kernel_name: str, **mapping: np.dtype) -> Any:
    """Specialize dtype placeholder tokens in *fn*'s annotations and wrap as ``@kernel``."""
    replacements = {token: _dtype_token(dt) for token, dt in mapping.items()}
    specialized: dict[str, Any] = {}
    for param, ann in fn.__annotations__.items():
        if isinstance(ann, str):
            text = ann
            for token, expr in replacements.items():
                text = text.replace(token, expr)
            specialized[param] = text
        else:
            specialized[param] = ann
    fn.__annotations__ = specialized
    fn.__name__ = kernel_name
    fn.__qualname__ = kernel_name
    return kernel(fn)


def _validate_transform_args(transform_kind: str, wg_size: int) -> int:
    if transform_kind not in ("cpu", "gpu"):
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    if transform_kind == "gpu":
        wg = int(wg_size)
        if wg < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        return wg
    return 1


def get_cached_compiled(
    owner: Any,
    queue: cl.CommandQueue,
    key: tuple[Any, ...],
    build_fn: Any,
) -> Any:
    """Return a compiled Loopty call weakly shared per OpenCL context and queue."""
    full_key = (id(queue), *key)
    local_cache = getattr(owner, "_pde_loopty_compiled", None)
    if local_cache is None:
        local_cache = {}
        owner._pde_loopty_compiled = local_cache
    cached = local_cache.get(full_key)
    if cached is not None:
        return cached

    ctx = queue.context
    try:
        ctx_cache = _COMPILED_CACHE.get(ctx)
        if ctx_cache is None:
            ctx_cache = {}
            _COMPILED_CACHE[ctx] = ctx_cache
    except TypeError:
        ctx_cache = None

    if ctx_cache is not None:
        ref = ctx_cache.get(full_key)
        if ref is not None:
            shared = ref()
            if shared is not None and shared.queue == queue:
                local_cache[full_key] = shared
                return shared

    compiled = build_fn()
    if ctx_cache is not None:
        try:
            ctx_cache[full_key] = weakref.ref(compiled)
        except TypeError:
            pass
    local_cache[full_key] = compiled
    return compiled


def _launch_with_gpu_fallback(
    queue: cl.CommandQueue,
    transform_kind: str,
    wait_for: list[cl.Event] | None,
    launch_fn: Any,
) -> cl.Event:
    """Invoke *launch_fn(kind)*, falling back to CPU on INVALID_WORK_GROUP_SIZE."""
    try:
        evt = launch_fn(transform_kind)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = launch_fn("cpu")
        else:
            raise
    if evt is None:
        return cl.enqueue_marker(queue, wait_for=wait_for or None)
    return evt


# {{{ 1. extract_modes


@lru_cache(maxsize=16)
def make_extract_modes_kernel(val_dtype: np.dtype):
    """Build a typed Loopty kernel gathering selected Chebyshev modes."""
    dt = np.dtype(val_dtype)

    def pde_extract_modes(
        x: Arr[Fin[n_boxes], Fin[n_q], _VAL_DT],
        mode_idx: Arr[Fin[n_modes], Fin[n_q]],
        out: Arr[Fin[n_boxes], Fin[n_modes], _VAL_DT],
    ):
        """Gather selected modal indices from full ``q^d`` Chebyshev tensor."""
        for b in out.dom:
            for m in mode_idx.dom:
                out[b, m] = x[b, mode_idx[m]]

    return _bind_kernel_dtypes(
        pde_extract_modes, f"pde_extract_modes_{dt.name}", _VAL_DT=dt
    )


@lru_cache(maxsize=64)
def extract_modes_schedule(
    val_dtype: np.dtype,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_extract_modes_kernel`."""
    wg = _validate_transform_args(transform_kind, wg_size)
    kern = make_extract_modes_kernel(np.dtype(val_dtype))
    sched = Schedule(kern, target="opencl")
    if transform_kind == "gpu":
        return (
            sched.split(kern.m, wg)
            .on_groups(kern.m.outer, axis=0)
            .on_items(kern.m.inner, axis=0)
            .on_groups(kern.b, axis=1)
        )
    return sched.on_groups(kern.b)


def run_extract_modes(
    owner: Any,
    queue: cl.CommandQueue,
    x_dev: cla.Array,
    mode_idx_dev: cla.Array,
    out_dev: cla.Array,
    *,
    transform_kind: str,
    wg_size: int,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute :func:`make_extract_modes_kernel` on *queue*."""
    n_boxes = int(out_dev.shape[0])
    n_modes = int(mode_idx_dev.shape[0])
    if n_boxes == 0 or n_modes == 0:
        return cl.enqueue_marker(queue, wait_for=wait_for or None)

    dt = np.dtype(out_dev.dtype)

    def _launch(kind: str):
        eff_wg = int(wg_size) if kind == "gpu" else 1
        compiled = get_cached_compiled(
            owner,
            queue,
            ("extract_modes", dt.str, kind, eff_wg),
            lambda: extract_modes_schedule(dt, kind, eff_wg)
            .compiled(queue)
            .checking_once(),
        )
        compiled(
            wait_for=wait_for or None,
            x=x_dev,
            mode_idx=mode_idx_dev,
            out=out_dev,
        )
        return compiled.last_event

    return _launch_with_gpu_fallback(queue, transform_kind, wait_for, _launch)


# }}}


# {{{ 2. batched_matvec


@lru_cache(maxsize=128)
def make_batched_matvec_kernel(
    val_dtype: np.dtype,
    *,
    has_box_scale: bool = False,
    has_out_scale: bool = False,
    has_box_indices: bool = False,
    accumulate: bool = False,
):
    """Build a typed Loopty dense batched matvec kernel."""
    dt = np.dtype(val_dtype)
    kname = (
        f"pde_batched_mv_{dt.name}_bs{int(has_box_scale)}_os{int(has_out_scale)}"
        f"_idx{int(has_box_indices)}_a{int(accumulate)}"
    )

    if not has_box_indices:
        if not has_box_scale and not has_out_scale:
            def pde_batched_mv(
                x: Arr[Fin[n_boxes], Fin[n_in], _VAL_DT],
                mat: Arr[Fin[n_out], Fin[n_in], _VAL_DT],
                out: Arr[Fin[n_boxes], Fin[n_out], _VAL_DT],
            ):
                for b in out.dom:
                    for r in mat.dom:
                        if accumulate:
                            out[b, r] = out[b, r] + reduce_sum(
                                mat[r, c] * x[b, c] for c in mat.dom[0]
                            )
                        else:
                            out[b, r] = reduce_sum(
                                mat[r, c] * x[b, c] for c in mat.dom[0]
                            )
        elif has_box_scale and not has_out_scale:
            def pde_batched_mv(
                x: Arr[Fin[n_boxes], Fin[n_in], _VAL_DT],
                mat: Arr[Fin[n_out], Fin[n_in], _VAL_DT],
                out: Arr[Fin[n_boxes], Fin[n_out], _VAL_DT],
                box_scale: Arr[Fin[n_boxes], _VAL_DT],
            ):
                for b in out.dom:
                    for r in mat.dom:
                        if accumulate:
                            out[b, r] = out[b, r] + box_scale[b] * reduce_sum(
                                mat[r, c] * x[b, c] for c in mat.dom[0]
                            )
                        else:
                            out[b, r] = box_scale[b] * reduce_sum(
                                mat[r, c] * x[b, c] for c in mat.dom[0]
                            )
        elif not has_box_scale and has_out_scale:
            def pde_batched_mv(
                x: Arr[Fin[n_boxes], Fin[n_in], _VAL_DT],
                mat: Arr[Fin[n_out], Fin[n_in], _VAL_DT],
                out: Arr[Fin[n_boxes], Fin[n_out], _VAL_DT],
                out_scale: Arr[Fin[n_out], _VAL_DT],
            ):
                for b in out.dom:
                    for r in mat.dom:
                        if accumulate:
                            out[b, r] = out[b, r] + out_scale[r] * reduce_sum(
                                mat[r, c] * x[b, c] for c in mat.dom[0]
                            )
                        else:
                            out[b, r] = out_scale[r] * reduce_sum(
                                mat[r, c] * x[b, c] for c in mat.dom[0]
                            )
        else:
            def pde_batched_mv(
                x: Arr[Fin[n_boxes], Fin[n_in], _VAL_DT],
                mat: Arr[Fin[n_out], Fin[n_in], _VAL_DT],
                out: Arr[Fin[n_boxes], Fin[n_out], _VAL_DT],
                box_scale: Arr[Fin[n_boxes], _VAL_DT],
                out_scale: Arr[Fin[n_out], _VAL_DT],
            ):
                for b in out.dom:
                    for r in mat.dom:
                        if accumulate:
                            out[b, r] = out[b, r] + (
                                box_scale[b] * out_scale[r]
                            ) * reduce_sum(mat[r, c] * x[b, c] for c in mat.dom[0])
                        else:
                            out[b, r] = (box_scale[b] * out_scale[r]) * reduce_sum(
                                mat[r, c] * x[b, c] for c in mat.dom[0]
                            )
    else:
        if not has_box_scale and not has_out_scale:
            def pde_batched_mv(
                x: Arr[Fin[n_x_boxes], Fin[n_in], _VAL_DT],
                mat: Arr[Fin[n_out], Fin[n_in], _VAL_DT],
                out: Arr[Fin[n_out_boxes], Fin[n_out], _VAL_DT],
                src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
                dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
            ):
                for b in src_idx.dom:
                    for r in mat.dom:
                        if accumulate:
                            out[dst_idx[b], r] = out[dst_idx[b], r] + reduce_sum(
                                mat[r, c] * x[src_idx[b], c] for c in mat.dom[0]
                            )
                        else:
                            out[dst_idx[b], r] = reduce_sum(
                                mat[r, c] * x[src_idx[b], c] for c in mat.dom[0]
                            )
        elif has_box_scale and not has_out_scale:
            def pde_batched_mv(
                x: Arr[Fin[n_x_boxes], Fin[n_in], _VAL_DT],
                mat: Arr[Fin[n_out], Fin[n_in], _VAL_DT],
                out: Arr[Fin[n_out_boxes], Fin[n_out], _VAL_DT],
                src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
                dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
                box_scale: Arr[Fin[n_boxes], _VAL_DT],
            ):
                for b in src_idx.dom:
                    for r in mat.dom:
                        if accumulate:
                            out[dst_idx[b], r] = (
                                out[dst_idx[b], r]
                                + box_scale[b]
                                * reduce_sum(
                                    mat[r, c] * x[src_idx[b], c] for c in mat.dom[0]
                                )
                            )
                        else:
                            out[dst_idx[b], r] = box_scale[b] * reduce_sum(
                                mat[r, c] * x[src_idx[b], c] for c in mat.dom[0]
                            )
        elif not has_box_scale and has_out_scale:
            def pde_batched_mv(
                x: Arr[Fin[n_x_boxes], Fin[n_in], _VAL_DT],
                mat: Arr[Fin[n_out], Fin[n_in], _VAL_DT],
                out: Arr[Fin[n_out_boxes], Fin[n_out], _VAL_DT],
                src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
                dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
                out_scale: Arr[Fin[n_out], _VAL_DT],
            ):
                for b in src_idx.dom:
                    for r in mat.dom:
                        if accumulate:
                            out[dst_idx[b], r] = (
                                out[dst_idx[b], r]
                                + out_scale[r]
                                * reduce_sum(
                                    mat[r, c] * x[src_idx[b], c] for c in mat.dom[0]
                                )
                            )
                        else:
                            out[dst_idx[b], r] = out_scale[r] * reduce_sum(
                                mat[r, c] * x[src_idx[b], c] for c in mat.dom[0]
                            )
        else:
            def pde_batched_mv(
                x: Arr[Fin[n_x_boxes], Fin[n_in], _VAL_DT],
                mat: Arr[Fin[n_out], Fin[n_in], _VAL_DT],
                out: Arr[Fin[n_out_boxes], Fin[n_out], _VAL_DT],
                src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
                dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
                box_scale: Arr[Fin[n_boxes], _VAL_DT],
                out_scale: Arr[Fin[n_out], _VAL_DT],
            ):
                for b in src_idx.dom:
                    for r in mat.dom:
                        if accumulate:
                            out[dst_idx[b], r] = out[dst_idx[b], r] + (
                                box_scale[b] * out_scale[r]
                            ) * reduce_sum(
                                mat[r, c] * x[src_idx[b], c] for c in mat.dom[0]
                            )
                        else:
                            out[dst_idx[b], r] = (
                                box_scale[b] * out_scale[r]
                            ) * reduce_sum(
                                mat[r, c] * x[src_idx[b], c] for c in mat.dom[0]
                            )

    return _bind_kernel_dtypes(pde_batched_mv, kname, _VAL_DT=dt)


@lru_cache(maxsize=256)
def batched_matvec_schedule(
    val_dtype: np.dtype,
    *,
    has_box_scale: bool = False,
    has_out_scale: bool = False,
    has_box_indices: bool = False,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_batched_matvec_kernel`."""
    wg = _validate_transform_args(transform_kind, wg_size)
    kern = make_batched_matvec_kernel(
        np.dtype(val_dtype),
        has_box_scale=has_box_scale,
        has_out_scale=has_out_scale,
        has_box_indices=has_box_indices,
        accumulate=accumulate,
    )
    sched = Schedule(kern, target="opencl")
    if transform_kind == "gpu":
        return (
            sched.split(kern.r, wg)
            .on_groups(kern.r.outer, axis=0)
            .on_items(kern.r.inner, axis=0)
            .on_groups(kern.b, axis=1)
        )
    return sched.on_groups(kern.b)


def run_batched_matvec(
    owner: Any,
    queue: cl.CommandQueue,
    x_dev: cla.Array,
    mat_dev: cla.Array,
    out_dev: cla.Array,
    *,
    src_idx_dev: cla.Array | None = None,
    dst_idx_dev: cla.Array | None = None,
    box_scale_dev: cla.Array | None = None,
    out_scale_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform_kind: str,
    wg_size: int,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute :func:`make_batched_matvec_kernel` on *queue*."""
    has_idx = src_idx_dev is not None
    if has_idx != (dst_idx_dev is not None):
        raise ValueError("src_idx_dev and dst_idx_dev must both be provided or both None")
    n_boxes = int(src_idx_dev.shape[0]) if has_idx else int(out_dev.shape[0])
    n_out = int(mat_dev.shape[0])
    if n_boxes == 0 or n_out == 0:
        return cl.enqueue_marker(queue, wait_for=wait_for or None)

    dt = np.dtype(out_dev.dtype)
    has_bs = box_scale_dev is not None
    has_os = out_scale_dev is not None
    call_kwargs: dict[str, Any] = dict(x=x_dev, mat=mat_dev, out=out_dev)
    if has_idx:
        call_kwargs["src_idx"] = src_idx_dev
        call_kwargs["dst_idx"] = dst_idx_dev
    if has_bs:
        call_kwargs["box_scale"] = box_scale_dev
    if has_os:
        call_kwargs["out_scale"] = out_scale_dev

    def _launch(kind: str):
        eff_wg = int(wg_size) if kind == "gpu" else 1
        compiled = get_cached_compiled(
            owner,
            queue,
            ("batched_mv", dt.str, has_bs, has_os, has_idx, accumulate, kind, eff_wg),
            lambda: batched_matvec_schedule(
                dt,
                has_box_scale=has_bs,
                has_out_scale=has_os,
                has_box_indices=has_idx,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=eff_wg,
            )
            .compiled(queue)
            .checking_once(),
        )
        compiled(wait_for=wait_for or None, **call_kwargs)
        return compiled.last_event

    return _launch_with_gpu_fallback(queue, transform_kind, wait_for, _launch)


# }}}


# {{{ 3. parity_batched_matvec


@lru_cache(maxsize=128)
def make_parity_batched_matvec_kernel(
    val_dtype: np.dtype,
    *,
    has_box_scale: bool = False,
    has_out_scale: bool = False,
    has_box_indices: bool = False,
    accumulate: bool = False,
):
    """Build a typed Loopty 2^d-way parity-blocked CSR batched matvec kernel."""
    dt = np.dtype(val_dtype)
    kname = (
        f"pde_parity_mv_{dt.name}_bs{int(has_box_scale)}_os{int(has_out_scale)}"
        f"_idx{int(has_box_indices)}_a{int(accumulate)}"
    )

    if not has_box_indices:
        if not has_box_scale and not has_out_scale:
            def pde_parity_mv(
                x: Arr[Fin[n_boxes], Fin[n_in], _VAL_DT],
                row_nnz: Arr[Fin[n_out], Nat],
                mat_vals: Arr[Fin[n_out], Fin[row_nnz], _VAL_DT],
                col_idx: Arr[Fin[n_out], Fin[row_nnz], Fin[n_in]],
                out: Arr[Fin[n_boxes], Fin[n_out], _VAL_DT],
            ):
                for b in out.dom:
                    for r in row_nnz.dom:
                        if accumulate:
                            out[b, r] = out[b, r] + reduce_sum(
                                mat_vals[r, k] * x[b, col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
                        else:
                            out[b, r] = reduce_sum(
                                mat_vals[r, k] * x[b, col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
        elif has_box_scale and not has_out_scale:
            def pde_parity_mv(
                x: Arr[Fin[n_boxes], Fin[n_in], _VAL_DT],
                row_nnz: Arr[Fin[n_out], Nat],
                mat_vals: Arr[Fin[n_out], Fin[row_nnz], _VAL_DT],
                col_idx: Arr[Fin[n_out], Fin[row_nnz], Fin[n_in]],
                out: Arr[Fin[n_boxes], Fin[n_out], _VAL_DT],
                box_scale: Arr[Fin[n_boxes], _VAL_DT],
            ):
                for b in out.dom:
                    for r in row_nnz.dom:
                        if accumulate:
                            out[b, r] = out[b, r] + box_scale[b] * reduce_sum(
                                mat_vals[r, k] * x[b, col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
                        else:
                            out[b, r] = box_scale[b] * reduce_sum(
                                mat_vals[r, k] * x[b, col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
        elif not has_box_scale and has_out_scale:
            def pde_parity_mv(
                x: Arr[Fin[n_boxes], Fin[n_in], _VAL_DT],
                row_nnz: Arr[Fin[n_out], Nat],
                mat_vals: Arr[Fin[n_out], Fin[row_nnz], _VAL_DT],
                col_idx: Arr[Fin[n_out], Fin[row_nnz], Fin[n_in]],
                out: Arr[Fin[n_boxes], Fin[n_out], _VAL_DT],
                out_scale: Arr[Fin[n_out], _VAL_DT],
            ):
                for b in out.dom:
                    for r in row_nnz.dom:
                        if accumulate:
                            out[b, r] = out[b, r] + out_scale[r] * reduce_sum(
                                mat_vals[r, k] * x[b, col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
                        else:
                            out[b, r] = out_scale[r] * reduce_sum(
                                mat_vals[r, k] * x[b, col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
        else:
            def pde_parity_mv(
                x: Arr[Fin[n_boxes], Fin[n_in], _VAL_DT],
                row_nnz: Arr[Fin[n_out], Nat],
                mat_vals: Arr[Fin[n_out], Fin[row_nnz], _VAL_DT],
                col_idx: Arr[Fin[n_out], Fin[row_nnz], Fin[n_in]],
                out: Arr[Fin[n_boxes], Fin[n_out], _VAL_DT],
                box_scale: Arr[Fin[n_boxes], _VAL_DT],
                out_scale: Arr[Fin[n_out], _VAL_DT],
            ):
                for b in out.dom:
                    for r in row_nnz.dom:
                        if accumulate:
                            out[b, r] = out[b, r] + (
                                box_scale[b] * out_scale[r]
                            ) * reduce_sum(
                                mat_vals[r, k] * x[b, col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
                        else:
                            out[b, r] = (box_scale[b] * out_scale[r]) * reduce_sum(
                                mat_vals[r, k] * x[b, col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
    else:
        if not has_box_scale and not has_out_scale:
            def pde_parity_mv(
                x: Arr[Fin[n_x_boxes], Fin[n_in], _VAL_DT],
                row_nnz: Arr[Fin[n_out], Nat],
                mat_vals: Arr[Fin[n_out], Fin[row_nnz], _VAL_DT],
                col_idx: Arr[Fin[n_out], Fin[row_nnz], Fin[n_in]],
                out: Arr[Fin[n_out_boxes], Fin[n_out], _VAL_DT],
                src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
                dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
            ):
                for b in src_idx.dom:
                    for r in row_nnz.dom:
                        if accumulate:
                            out[dst_idx[b], r] = out[dst_idx[b], r] + reduce_sum(
                                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
                        else:
                            out[dst_idx[b], r] = reduce_sum(
                                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
        elif has_box_scale and not has_out_scale:
            def pde_parity_mv(
                x: Arr[Fin[n_x_boxes], Fin[n_in], _VAL_DT],
                row_nnz: Arr[Fin[n_out], Nat],
                mat_vals: Arr[Fin[n_out], Fin[row_nnz], _VAL_DT],
                col_idx: Arr[Fin[n_out], Fin[row_nnz], Fin[n_in]],
                out: Arr[Fin[n_out_boxes], Fin[n_out], _VAL_DT],
                src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
                dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
                box_scale: Arr[Fin[n_boxes], _VAL_DT],
            ):
                for b in src_idx.dom:
                    for r in row_nnz.dom:
                        if accumulate:
                            out[dst_idx[b], r] = (
                                out[dst_idx[b], r]
                                + box_scale[b]
                                * reduce_sum(
                                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                                    for k in mat_vals.dom[r]
                                )
                            )
                        else:
                            out[dst_idx[b], r] = box_scale[b] * reduce_sum(
                                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
        elif not has_box_scale and has_out_scale:
            def pde_parity_mv(
                x: Arr[Fin[n_x_boxes], Fin[n_in], _VAL_DT],
                row_nnz: Arr[Fin[n_out], Nat],
                mat_vals: Arr[Fin[n_out], Fin[row_nnz], _VAL_DT],
                col_idx: Arr[Fin[n_out], Fin[row_nnz], Fin[n_in]],
                out: Arr[Fin[n_out_boxes], Fin[n_out], _VAL_DT],
                src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
                dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
                out_scale: Arr[Fin[n_out], _VAL_DT],
            ):
                for b in src_idx.dom:
                    for r in row_nnz.dom:
                        if accumulate:
                            out[dst_idx[b], r] = (
                                out[dst_idx[b], r]
                                + out_scale[r]
                                * reduce_sum(
                                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                                    for k in mat_vals.dom[r]
                                )
                            )
                        else:
                            out[dst_idx[b], r] = out_scale[r] * reduce_sum(
                                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
        else:
            def pde_parity_mv(
                x: Arr[Fin[n_x_boxes], Fin[n_in], _VAL_DT],
                row_nnz: Arr[Fin[n_out], Nat],
                mat_vals: Arr[Fin[n_out], Fin[row_nnz], _VAL_DT],
                col_idx: Arr[Fin[n_out], Fin[row_nnz], Fin[n_in]],
                out: Arr[Fin[n_out_boxes], Fin[n_out], _VAL_DT],
                src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
                dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
                box_scale: Arr[Fin[n_boxes], _VAL_DT],
                out_scale: Arr[Fin[n_out], _VAL_DT],
            ):
                for b in src_idx.dom:
                    for r in row_nnz.dom:
                        if accumulate:
                            out[dst_idx[b], r] = out[dst_idx[b], r] + (
                                box_scale[b] * out_scale[r]
                            ) * reduce_sum(
                                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )
                        else:
                            out[dst_idx[b], r] = (
                                box_scale[b] * out_scale[r]
                            ) * reduce_sum(
                                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                                for k in mat_vals.dom[r]
                            )

    return _bind_kernel_dtypes(pde_parity_mv, kname, _VAL_DT=dt)


@lru_cache(maxsize=256)
def parity_batched_matvec_schedule(
    val_dtype: np.dtype,
    *,
    has_box_scale: bool = False,
    has_out_scale: bool = False,
    has_box_indices: bool = False,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_parity_batched_matvec_kernel`."""
    wg = _validate_transform_args(transform_kind, wg_size)
    kern = make_parity_batched_matvec_kernel(
        np.dtype(val_dtype),
        has_box_scale=has_box_scale,
        has_out_scale=has_out_scale,
        has_box_indices=has_box_indices,
        accumulate=accumulate,
    )
    sched = Schedule(kern, target="opencl")
    if transform_kind == "gpu":
        return (
            sched.split(kern.r, wg)
            .on_groups(kern.r.outer, axis=0)
            .on_items(kern.r.inner, axis=0)
            .on_groups(kern.b, axis=1)
        )
    return sched.on_groups(kern.b)


def run_parity_batched_matvec(
    owner: Any,
    queue: cl.CommandQueue,
    x_dev: cla.Array,
    pmat: Any,
    out_dev: cla.Array,
    *,
    src_idx_dev: cla.Array | None = None,
    dst_idx_dev: cla.Array | None = None,
    box_scale_dev: cla.Array | None = None,
    out_scale_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform_kind: str,
    wg_size: int,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute :func:`make_parity_batched_matvec_kernel` on *queue*."""
    has_idx = src_idx_dev is not None
    if has_idx != (dst_idx_dev is not None):
        raise ValueError("src_idx_dev and dst_idx_dev must both be provided or both None")
    n_boxes = int(src_idx_dev.shape[0]) if has_idx else int(out_dev.shape[0])
    if n_boxes == 0 or int(pmat.n_out) == 0:
        return cl.enqueue_marker(queue, wait_for=wait_for or None)

    dt = np.dtype(out_dev.dtype)
    has_bs = box_scale_dev is not None
    has_os = out_scale_dev is not None
    call_kwargs: dict[str, Any] = dict(
        x=x_dev,
        row_nnz=pmat.row_counts_dev,
        mat_vals=Rows(pmat.mat_vals_rows_dev, offsets=pmat.row_starts_dev),
        col_idx=Rows(pmat.col_idx_rows_dev, offsets=pmat.row_starts_dev),
        out=out_dev,
    )
    if has_idx:
        call_kwargs["src_idx"] = src_idx_dev
        call_kwargs["dst_idx"] = dst_idx_dev
    if has_bs:
        call_kwargs["box_scale"] = box_scale_dev
    if has_os:
        call_kwargs["out_scale"] = out_scale_dev

    def _launch(kind: str):
        eff_wg = int(wg_size) if kind == "gpu" else 1
        compiled = get_cached_compiled(
            owner,
            queue,
            ("parity_mv", dt.str, has_bs, has_os, has_idx, accumulate, kind, eff_wg),
            lambda: parity_batched_matvec_schedule(
                dt,
                has_box_scale=has_bs,
                has_out_scale=has_os,
                has_box_indices=has_idx,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=eff_wg,
            )
            .compiled(queue)
            .checking_once(),
        )
        compiled(wait_for=wait_for or None, **call_kwargs)
        return compiled.last_event

    return _launch_with_gpu_fallback(queue, transform_kind, wait_for, _launch)


# }}}


# {{{ 4. octant_butterfly_scatter


@lru_cache(maxsize=32)
def make_octant_butterfly_scatter_kernel(
    val_dtype: np.dtype,
    *,
    accumulate: bool = False,
):
    """Build a typed Loopty octant-butterfly reconstruction and scatter kernel."""
    dt = np.dtype(val_dtype)
    kname = f"pde_octant_bfly_{dt.name}_a{int(accumulate)}"

    def pde_octant_bfly(
        y_oct: Arr[Fin[n_boxes], Fin[n_par], Fin[n_oct], _VAL_DT],
        node_oct_idx: Arr[Fin[n_q], Fin[n_oct]],
        node_par_signs: Arr[Fin[n_q], Fin[n_par], _VAL_DT],
        tgt_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
        pot: Arr[Fin[n_pts], _VAL_DT],
    ):
        """Reconstruct ``q^d`` GL nodes from positive-octant sectors and scatter."""
        for b in y_oct.dom:
            for t in node_oct_idx.dom:
                if accumulate:
                    pot[tgt_gidx[b, t]] = pot[tgt_gidx[b, t]] + reduce_sum(
                        node_par_signs[t, p] * y_oct[b, p, node_oct_idx[t]]
                        for p in y_oct.dom[0]
                    )
                else:
                    pot[tgt_gidx[b, t]] = reduce_sum(
                        node_par_signs[t, p] * y_oct[b, p, node_oct_idx[t]]
                        for p in y_oct.dom[0]
                    )

    return _bind_kernel_dtypes(pde_octant_bfly, kname, _VAL_DT=dt)


@lru_cache(maxsize=64)
def octant_butterfly_scatter_schedule(
    val_dtype: np.dtype,
    *,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_octant_butterfly_scatter_kernel`."""
    wg = _validate_transform_args(transform_kind, wg_size)
    kern = make_octant_butterfly_scatter_kernel(
        np.dtype(val_dtype), accumulate=accumulate
    )
    sched = Schedule(kern, target="opencl")
    if transform_kind == "gpu":
        return (
            sched.split(kern.t, wg)
            .on_groups(kern.t.outer, axis=0)
            .on_items(kern.t.inner, axis=0)
            .on_groups(kern.b, axis=1)
        )
    return sched.on_groups(kern.b)


def run_octant_butterfly_scatter(
    owner: Any,
    queue: cl.CommandQueue,
    y_oct_dev: cla.Array,
    node_oct_idx_dev: cla.Array,
    node_par_signs_dev: cla.Array,
    tgt_gidx_dev: cla.Array,
    pot_dev: cla.Array,
    *,
    n_par: int,
    n_oct: int,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute :func:`make_octant_butterfly_scatter_kernel` on *queue*."""
    n_boxes = int(y_oct_dev.shape[0])
    if n_boxes == 0 or int(node_oct_idx_dev.shape[0]) == 0:
        return cl.enqueue_marker(queue, wait_for=wait_for or None)

    y_oct_3d = (
        y_oct_dev
        if y_oct_dev.ndim == 3
        else y_oct_dev.reshape(n_boxes, int(n_par), int(n_oct))
    )
    dt = np.dtype(pot_dev.dtype)

    def _launch(kind: str):
        eff_wg = int(wg_size) if kind == "gpu" else 1
        compiled = get_cached_compiled(
            owner,
            queue,
            ("oct_bfly", dt.str, accumulate, kind, eff_wg),
            lambda: octant_butterfly_scatter_schedule(
                dt, accumulate=accumulate, transform_kind=kind, wg_size=eff_wg
            )
            .compiled(queue)
            .checking_once(),
        )
        compiled(
            wait_for=wait_for or None,
            y_oct=y_oct_3d,
            node_oct_idx=node_oct_idx_dev,
            node_par_signs=node_par_signs_dev,
            tgt_gidx=tgt_gidx_dev,
            pot=pot_dev,
        )
        return compiled.last_event

    return _launch_with_gpu_fallback(queue, transform_kind, wait_for, _launch)


# }}}


# {{{ 5. compressed_list1_csr


@lru_cache(maxsize=32)
def make_compressed_list1_csr_kernel(
    val_dtype: np.dtype,
    *,
    has_disp: bool = False,
):
    """Build a typed Loopty compressed List 1 CSR kernel into ``u_H``."""
    dt = np.dtype(val_dtype)
    kname = f"pde_comp_list1_csr_{dt.name}_d{int(has_disp)}"

    if not has_disp:
        def pde_comp_list1_csr(
            src_l2: Arr[Fin[n_active_boxes], Fin[n_src], _VAL_DT],
            T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], _VAL_DT],
            pairs: Arr[Fin[n_tboxes], Nat],
            pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
            pair_cid: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
            pair_scale: Arr[Fin[n_tboxes], Fin[pairs], _VAL_DT],
            u_H: Arr[Fin[n_tboxes], Fin[n_tgt], _VAL_DT],
        ):
            """Accumulate compressed List 1 CSR interactions into ``u_H``."""
            for ti in pairs.dom:
                for h in u_H.dom[0]:
                    u_H[ti, h] = reduce_sum(
                        pair_scale[ti, p]
                        * src_l2[pair_sbox[ti, p], m]
                        * T_cases_T[pair_cid[ti, p], m, h]
                        for p in pair_sbox.dom[ti]
                        for m in src_l2.dom[0]
                    )
    else:
        def pde_comp_list1_csr(
            src_l2: Arr[Fin[n_active_boxes], Fin[n_src], _VAL_DT],
            T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], _VAL_DT],
            pairs: Arr[Fin[n_tboxes], Nat],
            pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
            pair_cid: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
            pair_scale: Arr[Fin[n_tboxes], Fin[pairs], _VAL_DT],
            box_disp_mass: Arr[Fin[n_active_boxes], _VAL_DT],
            u_H: Arr[Fin[n_tboxes], Fin[n_tgt], _VAL_DT],
        ):
            """Accumulate compressed List 1 CSR interactions with rank-1 displacement."""
            for ti in pairs.dom:
                for h in u_H.dom[0]:
                    if h == 0:
                        u_H[ti, h] = reduce_sum(
                            pair_scale[ti, p]
                            * src_l2[pair_sbox[ti, p], m]
                            * T_cases_T[pair_cid[ti, p], m, h]
                            for p in pair_sbox.dom[ti]
                            for m in src_l2.dom[0]
                        ) + reduce_sum(
                            box_disp_mass[pair_sbox[ti, p_d]]
                            for p_d in pair_sbox.dom[ti]
                        )
                    else:
                        u_H[ti, h] = reduce_sum(
                            pair_scale[ti, p]
                            * src_l2[pair_sbox[ti, p], m]
                            * T_cases_T[pair_cid[ti, p], m, h]
                            for p in pair_sbox.dom[ti]
                            for m in src_l2.dom[0]
                        )

    return _bind_kernel_dtypes(pde_comp_list1_csr, kname, _VAL_DT=dt)


@lru_cache(maxsize=128)
def compressed_list1_csr_schedule(
    val_dtype: np.dtype,
    *,
    has_disp: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
    split_h: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_compressed_list1_csr_kernel`."""
    wg = _validate_transform_args(transform_kind, wg_size)
    kern = make_compressed_list1_csr_kernel(np.dtype(val_dtype), has_disp=has_disp)
    sched = Schedule(kern, target="opencl").on_groups(kern.ti)
    if transform_kind == "gpu":
        if split_h:
            return sched.split(kern.h, wg).on_items(kern.h.inner)
        return sched.on_items(kern.h)
    return sched


def run_compressed_list1_csr(
    owner: Any,
    queue: cl.CommandQueue,
    src_l2_dev: cla.Array,
    T_cases_T_dev: cla.Array,
    csr_counts_dev: cla.Array,
    csr_starts_dev: cla.Array,
    pair_sbox_rows_dev: cla.Array,
    pair_cid_rows_dev: cla.Array,
    pair_scale_rows_dev: cla.Array,
    u_H_dev: cla.Array,
    *,
    box_disp_mass_dev: cla.Array | None = None,
    transform_kind: str,
    wg_size: int,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute :func:`make_compressed_list1_csr_kernel` on *queue*."""
    n_tboxes = int(u_H_dev.shape[0])
    n_tgt = int(u_H_dev.shape[1])
    if n_tboxes == 0 or n_tgt == 0:
        return cl.enqueue_marker(queue, wait_for=wait_for or None)

    dt = np.dtype(u_H_dev.dtype)
    has_disp = box_disp_mass_dev is not None
    call_kwargs: dict[str, Any] = dict(
        src_l2=src_l2_dev,
        T_cases_T=T_cases_T_dev,
        pairs=csr_counts_dev,
        pair_sbox=Rows(pair_sbox_rows_dev, offsets=csr_starts_dev),
        pair_cid=Rows(pair_cid_rows_dev, offsets=csr_starts_dev),
        pair_scale=Rows(pair_scale_rows_dev, offsets=csr_starts_dev),
        u_H=u_H_dev,
    )
    if has_disp:
        call_kwargs["box_disp_mass"] = box_disp_mass_dev

    def _launch(kind: str):
        split_h = kind == "gpu" and n_tgt > wg_size
        eff_wg = int(wg_size) if (kind == "gpu" and split_h) else 1
        compiled = get_cached_compiled(
            owner,
            queue,
            ("comp_list1", dt.str, has_disp, kind, eff_wg, split_h),
            lambda: compressed_list1_csr_schedule(
                dt,
                has_disp=has_disp,
                transform_kind=kind,
                wg_size=eff_wg,
                split_h=split_h,
            )
            .compiled(queue)
            .checking_once(),
        )
        compiled(wait_for=wait_for or None, **call_kwargs)
        return compiled.last_event

    return _launch_with_gpu_fallback(queue, transform_kind, wait_for, _launch)


# }}}


# {{{ 6. direct_add_l2p


@lru_cache(maxsize=16)
def make_direct_add_l2p_kernel(val_dtype: np.dtype):
    """Build a typed Loopty kernel adding scaled local expansions directly into ``u_H``."""
    dt = np.dtype(val_dtype)

    def pde_direct_add_l2p(
        local_exps: Arr[Fin[n_loc_boxes], Fin[n_copy + n_loc_tail], _VAL_DT],
        tgt_pos: Arr[Fin[n_lev_boxes], Distinct[Fin[n_tboxes]]],
        loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
        h_scale: Arr[Fin[n_copy], _VAL_DT],
        u_H: Arr[Fin[n_tboxes], Fin[n_copy + n_u_tail], _VAL_DT],
    ):
        """Add ``rscale``-scaled Sumpy local expansion prefix into ``u_H``."""
        for b in tgt_pos.dom:
            for h in h_scale.dom:
                u_H[tgt_pos[b], h] = (
                    u_H[tgt_pos[b], h] + h_scale[h] * local_exps[loc_idx[b], h]
                )

    return _bind_kernel_dtypes(
        pde_direct_add_l2p, f"pde_direct_add_l2p_{dt.name}", _VAL_DT=dt
    )


@lru_cache(maxsize=64)
def direct_add_l2p_schedule(
    val_dtype: np.dtype,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_direct_add_l2p_kernel`."""
    wg = _validate_transform_args(transform_kind, wg_size)
    kern = make_direct_add_l2p_kernel(np.dtype(val_dtype))
    sched = Schedule(kern, target="opencl")
    if transform_kind == "gpu":
        return (
            sched.split(kern.h, wg)
            .on_groups(kern.h.outer, axis=0)
            .on_items(kern.h.inner, axis=0)
            .on_groups(kern.b, axis=1)
        )
    return sched.on_groups(kern.b)


def run_direct_add_l2p(
    owner: Any,
    queue: cl.CommandQueue,
    local_exps_dev: cla.Array,
    tgt_pos_dev: cla.Array,
    loc_idx_dev: cla.Array,
    h_scale_dev: cla.Array,
    u_H_dev: cla.Array,
    *,
    transform_kind: str,
    wg_size: int,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute :func:`make_direct_add_l2p_kernel` on *queue*."""
    n_lev_boxes = int(tgt_pos_dev.shape[0])
    n_copy = int(h_scale_dev.shape[0])
    if n_lev_boxes == 0 or n_copy == 0:
        return cl.enqueue_marker(queue, wait_for=wait_for or None)

    dt = np.dtype(u_H_dev.dtype)

    def _launch(kind: str):
        eff_wg = int(wg_size) if kind == "gpu" else 1
        compiled = get_cached_compiled(
            owner,
            queue,
            ("direct_add_l2p", dt.str, kind, eff_wg),
            lambda: direct_add_l2p_schedule(dt, kind, eff_wg)
            .compiled(queue)
            .checking_once(),
        )
        compiled(
            wait_for=wait_for or None,
            local_exps=local_exps_dev,
            tgt_pos=tgt_pos_dev,
            loc_idx=loc_idx_dev,
            h_scale=h_scale_dev,
            u_H=u_H_dev,
        )
        return compiled.last_event

    return _launch_with_gpu_fallback(queue, transform_kind, wait_for, _launch)


# }}}


# {{{ 7. gather_scale_slice


@lru_cache(maxsize=16)
def make_gather_scale_slice_kernel(val_dtype: np.dtype):
    """Build a typed Loopty kernel gathering and scaling a local-expansion slice."""
    dt = np.dtype(val_dtype)

    def pde_gather_scale_slice(
        local_exps: Arr[Fin[n_loc_boxes], Fin[slice_offset + n_slice + n_tail], _VAL_DT],
        loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
        slice_scale: Arr[Fin[n_slice], _VAL_DT],
        slice_offset: Nat,
        slice_out: Arr[Fin[n_lev_boxes], Fin[n_slice], _VAL_DT],
    ):
        """Gather and scale a contiguous slice of local-expansion coefficients."""
        for b in loc_idx.dom:
            for k in slice_scale.dom:
                if slice_offset >= 0:
                    slice_out[b, k] = (
                        slice_scale[k] * local_exps[loc_idx[b], slice_offset + k]
                    )

    return _bind_kernel_dtypes(
        pde_gather_scale_slice, f"pde_gather_scale_slice_{dt.name}", _VAL_DT=dt
    )


@lru_cache(maxsize=64)
def gather_scale_slice_schedule(
    val_dtype: np.dtype,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_gather_scale_slice_kernel`."""
    wg = _validate_transform_args(transform_kind, wg_size)
    kern = make_gather_scale_slice_kernel(np.dtype(val_dtype))
    sched = Schedule(kern, target="opencl")
    if transform_kind == "gpu":
        return (
            sched.split(kern.k, wg)
            .on_groups(kern.k.outer, axis=0)
            .on_items(kern.k.inner, axis=0)
            .on_groups(kern.b, axis=1)
        )
    return sched.on_groups(kern.b)


def run_gather_scale_slice(
    owner: Any,
    queue: cl.CommandQueue,
    local_exps_dev: cla.Array,
    loc_idx_dev: cla.Array,
    slice_scale_dev: cla.Array,
    slice_offset: int,
    slice_out_dev: cla.Array,
    *,
    transform_kind: str,
    wg_size: int,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Execute :func:`make_gather_scale_slice_kernel` on *queue*."""
    n_lev_boxes = int(loc_idx_dev.shape[0])
    n_slice = int(slice_scale_dev.shape[0])
    if n_lev_boxes == 0 or n_slice == 0:
        return cl.enqueue_marker(queue, wait_for=wait_for or None)

    dt = np.dtype(slice_out_dev.dtype)
    off = int(slice_offset)

    def _launch(kind: str):
        eff_wg = int(wg_size) if kind == "gpu" else 1
        compiled = get_cached_compiled(
            owner,
            queue,
            ("gather_scale_slice", dt.str, kind, eff_wg),
            lambda: gather_scale_slice_schedule(dt, kind, eff_wg)
            .compiled(queue)
            .checking_once(),
        )
        compiled(
            wait_for=wait_for or None,
            local_exps=local_exps_dev,
            loc_idx=loc_idx_dev,
            slice_scale=slice_scale_dev,
            slice_offset=off,
            slice_out=slice_out_dev,
        )
        return compiled.last_event

    return _launch_with_gpu_fallback(queue, transform_kind, wait_for, _launch)


# }}}


__all__ = [
    "batched_matvec_schedule",
    "compressed_list1_csr_schedule",
    "direct_add_l2p_schedule",
    "extract_modes_schedule",
    "gather_scale_slice_schedule",
    "get_cached_compiled",
    "make_batched_matvec_kernel",
    "make_compressed_list1_csr_kernel",
    "make_direct_add_l2p_kernel",
    "make_extract_modes_kernel",
    "make_gather_scale_slice_kernel",
    "make_octant_butterfly_scatter_kernel",
    "make_parity_batched_matvec_kernel",
    "octant_butterfly_scatter_schedule",
    "parity_batched_matvec_schedule",
    "run_batched_matvec",
    "run_compressed_list1_csr",
    "run_direct_add_l2p",
    "run_extract_modes",
    "run_gather_scale_slice",
    "run_octant_butterfly_scatter",
    "run_parity_batched_matvec",
]
