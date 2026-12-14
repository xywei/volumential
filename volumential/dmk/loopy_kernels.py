# SPDX-License-Identifier: MIT
"""Portable, shape-agnostic transformed Loopy kernels for multilevel DMK.

This module implements the device-resident execution primitives for Dual-Space
Multilevel Kernel-Splitting (DMK) on OpenCL CPU and GPU devices:

1. :func:`contract_axis` and :func:`tensor_contract_nd`: shape-agnostic 1D
   batched tensor contractions chained across spatial axes (``O(n^4)`` in 3D,
   ``O(n^3)`` in 2D) covering ``P2Proxy``, ``Proxy2Parent``, ``Proxy2PW``,
   ``PW2Proxy``, ``Parent2Child``, and ``Proxy2P`` without per-order
   recompilation.
2. :func:`pw_colleague_translate`: diagonal colleague plane-wave translation
   supporting both scalar (``n_in=1, n_out=1``) and matrix/dyadic
   (``n_in, n_out``, e.g. 2D/3D Stokes, 3D Maxwell) Fourier symbols with
   1D separable colleague shift tables.
3. :func:`gather_boxes`, :func:`scatter_boxes`, :func:`gather_leaf_particles`,
   and :func:`scatter_add_leaf_particles`: zero-host-copy tree hierarchy
   movement kernels.

All compiled Loopy executors are shared weakly per :class:`pyopencl.Context`
via :class:`weakref.WeakKeyDictionary` so OpenCL contexts are never leaked.
"""

from __future__ import annotations

import contextlib
import math
import weakref
from collections.abc import Sequence
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

import islpy as isl
import loopy as lp
import pyopencl as cl
import pyopencl.array as cla


# Process-wide weakref executor cache keyed by cl.Context -> (key -> weakref(exec))
# so live callers share compiled Loopy executors without retaining OpenCL contexts.
_DMK_EXECUTOR_CACHE: WeakKeyDictionary = WeakKeyDictionary()

_DEFAULT_GPU_WG_SIZE = 64


class DMKExecutorCache:
    """Owner object holding strong references to compiled DMK Loopy executors.

    Pass an instance as ``cache_owner`` (or let
    :class:`volumential.dmk.solver.DMKBoxTreeSolver` own
    its own cache) so compiled executors stay alive for the lifetime of the
    owner while remaining weakly shared across owners on the same OpenCL
    context.
    """

    def __init__(self) -> None:
        self._dmk_executors: dict[tuple[Any, ...], Any] = {}


def _get_cached_executor(
    cache_owner: Any | None,
    ctx: cl.Context,
    key: tuple[Any, ...],
    build_fn,
):
    """Return a compiled Loopy executor shared weakly per context."""
    local_cache: dict[tuple[Any, ...], Any] | None = None
    owner_key = (ctx, key)
    if cache_owner is not None:
        local_cache = getattr(cache_owner, "_dmk_executors", None)
        if local_cache is None:
            local_cache = {}
            cache_owner._dmk_executors = local_cache
        ex = local_cache.get(owner_key)
        if ex is not None:
            return ex

    try:
        ctx_cache = _DMK_EXECUTOR_CACHE.get(ctx)
        if ctx_cache is None:
            ctx_cache = {}
            _DMK_EXECUTOR_CACHE[ctx] = ctx_cache
    except TypeError:
        ctx_cache = None

    if ctx_cache is not None:
        ref = ctx_cache.get(key)
        if ref is not None:
            shared = ref()
            if shared is not None:
                if local_cache is not None:
                    local_cache[owner_key] = shared
                return shared

    knl = build_fn()
    ex = knl.executor(ctx)
    if ctx_cache is not None:
        with contextlib.suppress(TypeError):
            ctx_cache[key] = weakref.ref(ex)
    if local_cache is not None:
        local_cache[owner_key] = ex
    return ex


def resolve_transform_kind(
    queue: cl.CommandQueue,
    requested: str = "auto",
    wg_size: int = _DEFAULT_GPU_WG_SIZE,
) -> tuple[str, int]:
    """Choose ``('cpu', 1)`` or ``('gpu', effective_wg_size)`` for *queue*.

    :arg requested: ``'auto'``, ``'cpu'``, or ``'gpu'``.
    :arg wg_size: desired 1D local work-group size for GPU transforms.
    :returns: ``(transform_kind, effective_wg_size)``.
    """
    if requested not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"unknown transform={requested!r}; expected 'auto', 'cpu', or 'gpu'"
        )
    if wg_size < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")

    device = getattr(queue, "device", None)
    max_wg = int(getattr(device, "max_work_group_size", 256)) if device is not None else 256
    if device is not None:
        wi_sizes = getattr(device, "max_work_item_sizes", None)
        if wi_sizes:
            max_wg = min(max_wg, int(wi_sizes[0]))

    if requested == "cpu":
        return "cpu", 1

    eff_wg = min(int(wg_size), max_wg) if max_wg >= 1 else 0
    if requested == "gpu":
        if eff_wg < 1:
            return "cpu", 1
        return "gpu", eff_wg

    device_is_cpu = bool(device is not None and (device.type & cl.device_type.CPU))
    if device_is_cpu or eff_wg < 1:
        return "cpu", 1
    return "gpu", eff_wg


def _as_contiguous_dev(
    queue: cl.CommandQueue,
    arr: cla.Array | np.ndarray,
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cla.Array:
    """Return *arr* as a C-contiguous device array, preserving offset views."""
    if isinstance(arr, cla.Array):
        if arr.flags.c_contiguous:
            return arr
        if not arr.flags.forc:
            raise ValueError(
                "strided non-contiguous device arrays are not supported; "
                "pass a C- or Fortran-contiguous array"
            )
        if wait_for:
            cl.wait_for_events(list(wait_for))
        # Fortran-order device arrays are repacked to C-order after waiting on
        # both explicit wait_for dependencies and the array's own events.
        return cla.to_device(queue, np.ascontiguousarray(arr.get(queue=queue)))
    return cla.to_device(queue, np.ascontiguousarray(arr))


def _arrays_overlap(a: cla.Array, b: cla.Array) -> bool:
    """Return True if two device arrays alias overlapping byte ranges."""
    if a.nbytes == 0 or b.nbytes == 0:
        return False
    if a.base_data != b.base_data:
        return False
    a_lo = int(a.offset)
    a_hi = a_lo + int(a.nbytes)
    b_lo = int(b.offset)
    b_hi = b_lo + int(b.nbytes)
    return a_lo < b_hi and b_lo < a_hi


def _collect_events(
    wait_for: Sequence[cl.Event] | None, *arrays: Any
) -> list[cl.Event]:
    """Collect OpenCL wait events from *wait_for* and input device arrays."""
    events: list[cl.Event] = []
    if wait_for:
        events.extend(wait_for)
    for arr in arrays:
        if isinstance(arr, cla.Array):
            events.extend(getattr(arr, "events", ()))
    return events


def _attach_event(arr: cla.Array, evt: cl.Event) -> None:
    """Attach *evt* to *arr* so downstream OpenCL operations synchronize."""
    if evt not in arr.events:
        arr.add_event(evt)


def _is_complex_dtype(dtype: np.dtype) -> bool:
    """Return True if *dtype* is a complex floating-point dtype."""
    return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))


# ---------------------------------------------------------------------------
# Kernel 1: Shape-agnostic 1D batched tensor contraction + N-D sweep wrapper
# ---------------------------------------------------------------------------


def _make_contract_axis_kernel(
    *,
    x_dtype: np.dtype,
    mat_dtype: np.dtype,
    out_dtype: np.dtype,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build shape-agnostic 1D batched contraction kernel.

    Computes ``out[b, o, r] = sum_p mat[o, p] * x[b, p, r]`` (or accumulates
    into ``out`` when *accumulate* is True). When *out_dtype* is real and the
    product ``mat * x`` is complex, takes ``real(acc)`` on the fly.
    """
    work_dtype = np.result_type(x_dtype, mat_dtype)
    take_real = _is_complex_dtype(work_dtype) and not _is_complex_dtype(out_dtype)
    val_expr = "real(acc)" if take_real else "acc"

    if transform_kind == "gpu":
        lhs_rhs = (
            f"out[b, j] = out[b, j] + {val_expr}"
            if accumulate
            else f"out[b, j] = {val_expr}"
        )
        knl = lp.make_kernel(
            [
                "{[b, j]: 0 <= b < outer and 0 <= j < n_work}",
                "{[p]: 0 <= p < n_in}",
            ],
            f"""
            for b, j
                <> o = j // inner
                <> r = j % inner
                <> acc = sum(p, mat[o, p] * x[b, p, r])
                {lhs_rhs}
            end
            """,
            [
                lp.GlobalArg(
                    "x", x_dtype, shape=("outer", "n_in", "inner"), offset=lp.auto
                ),
                lp.GlobalArg(
                    "mat", mat_dtype, shape=("n_out", "n_in"), offset=lp.auto
                ),
                lp.GlobalArg(
                    "out", out_dtype, shape=("outer", "n_work"), offset=lp.auto
                ),
                lp.ValueArg("outer, n_in, n_out, inner, n_work", np.int32),
            ],
            name="dmk_contract_axis_gpu",
            lang_version=(2018, 2),
            assumptions="outer >= 1 and n_in >= 1 and n_work >= 1",
        )
        knl = lp.split_iname(knl, "j", wg_size, outer_tag="g.0", inner_tag="l.0")
        knl = lp.tag_inames(knl, {"b": "g.1"})
        return knl

    # CPU transform: parallelize across outer (g.0); inner loop r is unit-stride.
    lhs_rhs = (
        f"out[b, o, r] = out[b, o, r] + {val_expr}"
        if accumulate
        else f"out[b, o, r] = {val_expr}"
    )
    knl = lp.make_kernel(
        [
            "{[b, o, r]: 0 <= b < outer and 0 <= o < n_out and 0 <= r < inner}",
            "{[p]: 0 <= p < n_in}",
        ],
        f"""
        for b
            for o
                for r
                    <> acc = sum(p, mat[o, p] * x[b, p, r])
                    {lhs_rhs}
                end
            end
        end
        """,
        [
            lp.GlobalArg(
                "x", x_dtype, shape=("outer", "n_in", "inner"), offset=lp.auto
            ),
            lp.GlobalArg("mat", mat_dtype, shape=("n_out", "n_in"), offset=lp.auto),
            lp.GlobalArg(
                "out", out_dtype, shape=("outer", "n_out", "inner"), offset=lp.auto
            ),
            lp.ValueArg("outer, n_in, n_out, inner", np.int32),
        ],
        name="dmk_contract_axis_cpu",
        lang_version=(2018, 2),
        assumptions="outer >= 1 and n_in >= 1 and n_out >= 1 and inner >= 1",
    )
    return lp.tag_inames(knl, {"b": "g.0"})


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
    :arg transform: Loopy transform selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional executor cache owner.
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

    x_arr = _as_contiguous_dev(queue, x_dev)
    mat_arr = _as_contiguous_dev(queue, mat_dev)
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

    if outer_size == 0 or n_out == 0 or inner_size == 0:
        evt = cl.enqueue_marker(queue, wait_for=_collect_events(wait_for, x_arr, mat_arr, out_arr))
        _attach_event(out_arr, evt)
        return out_arr, evt
    if n_in == 0:
        deps = _collect_events(wait_for, x_arr, mat_arr, out_arr)
        if not accumulate:
            out_arr.fill(0, queue=queue, wait_for=deps)
            deps = _collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=deps)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context
    events = _collect_events(wait_for, x_arr, mat_arr, out_arr)
    x_3d = x_arr.reshape(outer_size, n_in, inner_size)

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_contract_axis",
            x_dtype.str,
            mat_dtype.str,
            resolved_out_dtype.str,
            bool(accumulate),
            kind,
            wg,
        )
        ex = _get_cached_executor(
            cache_owner,
            ctx,
            key,
            lambda: _make_contract_axis_kernel(
                x_dtype=x_dtype,
                mat_dtype=mat_dtype,
                out_dtype=resolved_out_dtype,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        if kind == "gpu":
            n_work = n_out * inner_size
            out_2d = out_arr.reshape(outer_size, n_work)
            evt, _ = ex(
                queue,
                x=x_3d,
                mat=mat_arr,
                out=out_2d,
                outer=outer_size,
                n_in=n_in,
                n_out=n_out,
                inner=inner_size,
                n_work=n_work,
                wait_for=events,
            )
            return evt
        out_3d = out_arr.reshape(outer_size, n_out, inner_size)
        evt, _ = ex(
            queue,
            x=x_3d,
            mat=mat_arr,
            out=out_3d,
            outer=outer_size,
            n_in=n_in,
            n_out=n_out,
            inner=inner_size,
            wait_for=events,
        )
        return evt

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

    _attach_event(out_arr, evt)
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
    factor matrices ``mats_dev[a]`` of shape ``(n_out_a, n_in_a)``, computes:

    .. math::

        \\text{out}[\\dots, i_0, \\dots, i_{d-1}]
        = \\sum_{p_0, \\dots, p_{d-1}}
          \\left(\\prod_{a=0}^{d-1} M_a[i_a, p_a]\\right)
          x[\\dots, p_0, \\dots, p_{d-1}]

    as ``d`` sequential 1D sweeps via :func:`contract_axis`.

    :arg queue: OpenCL command queue.
    :arg x_dev: input tensor on device (or host array uploaded automatically).
    :arg mats_dev: sequence of ``d`` 2D matrices ``(n_out_a, n_in_a)``.
    :arg out_dev: optional preallocated output array of shape
        ``(*batch, n_out_0, ..., n_out_{d-1})``.
    :arg out_dtype: optional output dtype for the final sweep.
    :arg accumulate: if True, add result into *out_dev* on the final sweep.
    :arg transform: Loopy transform selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional executor cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :returns: ``(out_dev, event)``.
    """
    mats = [_as_contiguous_dev(queue, m) for m in mats_dev]
    dim = len(mats)
    if dim < 1:
        raise ValueError("mats_dev must contain at least one matrix")

    cur = _as_contiguous_dev(queue, x_dev)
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
        cur = res_flat if is_last and target_out is not None else res_flat.reshape(next_shape)
        if not (is_last and target_out is not None):
            _attach_event(cur, last_evt)
        cur_axes = next_axes
        cur_wait = [last_evt]

    assert last_evt is not None
    return cur, last_evt


# ---------------------------------------------------------------------------
# Kernel 2: Diagonal colleague plane-wave translation (scalar & matrix/dyadic)
# ---------------------------------------------------------------------------


def _make_pw_colleague_translate_kernel(
    *,
    dim: int,
    n_in: int,
    n_out: int,
    src_dtype: np.dtype,
    sym_dtype: np.dtype,
    shift_dtype: np.dtype,
    out_dtype: np.dtype,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build portable Loopy kernel for diagonal colleague plane-wave translation."""
    if dim not in (2, 3):
        raise ValueError(f"pw_colleague_translate supports dim=2 or 3, got {dim}")

    work_dtype = np.result_type(src_dtype, shift_dtype)

    if dim == 2:
        shift_args = [
            lp.GlobalArg("shift0", shift_dtype, shape=("n_sc0", "nk0"), offset=lp.auto),
            lp.GlobalArg("shift1", shift_dtype, shape=("n_sc1", "nk1"), offset=lp.auto),
            lp.ValueArg("n_sc0, n_sc1, nk0, nk1", np.int32),
        ]
    else:
        shift_args = [
            lp.GlobalArg("shift0", shift_dtype, shape=("n_sc0", "nk0"), offset=lp.auto),
            lp.GlobalArg("shift1", shift_dtype, shape=("n_sc1", "nk1"), offset=lp.auto),
            lp.GlobalArg("shift2", shift_dtype, shape=("n_sc2", "nk2"), offset=lp.auto),
            lp.ValueArg("n_sc0, n_sc1, n_sc2, nk0, nk1, nk2", np.int32),
        ]

    common_args = [
        lp.GlobalArg(
            "src_pw", src_dtype, shape=("n_src_boxes", "n_in_dim", "n_k"), offset=lp.auto
        ),
        lp.GlobalArg(
            "symbol", sym_dtype, shape=("n_out_dim", "n_in_dim", "n_k"), offset=lp.auto
        ),
        lp.GlobalArg("csr_starts", np.int32, shape=("n_tgt_boxes + 1",), offset=lp.auto),
        lp.GlobalArg("pair_sbox", np.int32, shape=("n_pairs_buf",), offset=lp.auto),
        lp.GlobalArg(
            "pair_shift_ids", np.int32, shape=("n_pairs_buf", dim), offset=lp.auto
        ),
        lp.GlobalArg(
            "out_pw", out_dtype, shape=("n_tgt_boxes", "n_out_dim", "n_k"), offset=lp.auto
        ),
        lp.ValueArg(
            "n_src_boxes, n_tgt_boxes, n_pairs_buf, n_k, n_in_dim, n_out_dim",
            np.int32,
        ),
        *shift_args,
    ]

    # Scalar fast path (n_in == 1, n_out == 1) uses a single register accumulator.
    is_scalar = n_in == 1 and n_out == 1

    if transform_kind == "gpu":
        if dim == 2:
            coord_code = """
                <> k0 = kf // nk1
                <> k1 = kf % nk1
            """
            shift_expr = "shift0[pair_shift_ids[p, 0], k0] * shift1[pair_shift_ids[p, 1], k1]"
        else:
            coord_code = """
                <> k2 = kf % nk2
                <> k01 = kf // nk2
                <> k0 = k01 // nk1
                <> k1 = k01 % nk1
            """
            shift_expr = (
                "shift0[pair_shift_ids[p, 0], k0] "
                "* shift1[pair_shift_ids[p, 1], k1] "
                "* shift2[pair_shift_ids[p, 2], k2]"
            )

        if is_scalar:
            store_stmt = (
                "out_pw[bt, 0, kf] = out_pw[bt, 0, kf] + symbol[0, 0, kf] * acc {id=store, dep=init_acc:accum}"
                if accumulate
                else "out_pw[bt, 0, kf] = symbol[0, 0, kf] * acc {id=store, dep=init_acc:accum}"
            )
            knl = lp.make_kernel(
                [
                    "{[bt, kf]: 0 <= bt < n_tgt_boxes and 0 <= kf < n_k}",
                    "{[p]: p_start <= p < p_end}",
                ],
                f"""
                for bt, kf
                    {coord_code}
                    <> p_start = csr_starts[bt]
                    <> p_end = csr_starts[bt + 1]
                    acc = 0 {{id=init_acc}}
                    for p
                        <> sbox = pair_sbox[p]
                        <> sh = {shift_expr}
                        acc = acc + sh * src_pw[sbox, 0, kf] {{id=accum, dep=init_acc}}
                    end
                    {store_stmt}
                end
                """,
                common_args,
                temporary_variables={
                    "acc": lp.TemporaryVariable("acc", dtype=work_dtype, shape=()),
                },
                name=f"dmk_pw_translate_{dim}d_scalar_gpu",
                lang_version=(2018, 2),
                assumptions=isl.BasicSet(
                    f"[n_tgt_boxes, n_k, n_in_dim, n_out_dim] -> "
                    f"{{ : n_tgt_boxes >= 1 and n_k >= 1 and n_in_dim >= {n_in} and n_out_dim >= {n_out} }}"
                ),
            )
        else:
            store_stmt = (
                "out_pw[bt, co, kf] = out_pw[bt, co, kf] + sum(ci2, symbol[co, ci2, kf] * tmp[ci2]) {id=store, dep=init_tmp:accum}"
                if accumulate
                else "out_pw[bt, co, kf] = sum(ci2, symbol[co, ci2, kf] * tmp[ci2]) {id=store, dep=init_tmp:accum}"
            )
            knl = lp.make_kernel(
                [
                    "{[bt, kf]: 0 <= bt < n_tgt_boxes and 0 <= kf < n_k}",
                    "{[p]: p_start <= p < p_end}",
                    f"{{[ci0, ci1, ci2]: 0 <= ci0, ci1, ci2 < {n_in}}}",
                    f"{{[co]: 0 <= co < {n_out}}}",
                ],
                f"""
                for bt, kf
                    {coord_code}
                    <> p_start = csr_starts[bt]
                    <> p_end = csr_starts[bt + 1]
                    for ci0
                        tmp[ci0] = 0 {{id=init_tmp}}
                    end
                    for p
                        <> sbox = pair_sbox[p]
                        <> sh = {shift_expr}
                        for ci1
                            tmp[ci1] = tmp[ci1] + sh * src_pw[sbox, ci1, kf] {{id=accum, dep=init_tmp}}
                        end
                    end
                    for co
                        {store_stmt}
                    end
                end
                """,
                common_args,
                temporary_variables={
                    "tmp": lp.TemporaryVariable(
                        "tmp",
                        dtype=work_dtype,
                        shape=(n_in,),
                        address_space=lp.AddressSpace.PRIVATE,
                    ),
                },
                name=f"dmk_pw_translate_{dim}d_mat_gpu",
                lang_version=(2018, 2),
                assumptions=isl.BasicSet(
                    f"[n_tgt_boxes, n_k, n_in_dim, n_out_dim] -> "
                    f"{{ : n_tgt_boxes >= 1 and n_k >= 1 and n_in_dim >= {n_in} and n_out_dim >= {n_out} }}"
                ),
            )

        knl = lp.split_iname(knl, "kf", wg_size, outer_tag="g.0", inner_tag="l.0")
        knl = lp.tag_inames(knl, {"bt": "g.1"})
        return knl

    # CPU transform: parallel across (bt, k_outer) with unit-stride k_last!
    # Shape arrays as (..., n_k_outer, nk_last) so Loopy sees exact affine indices
    # with zero spurious write-race warnings.
    if dim == 2:
        k_outer_name = "nk0"
        k_last_dim_name = "nk1"
        outer_iname = "k0"
        k_last_name = "k1"
        domains = [
            "{[bt, k0]: 0 <= bt < n_tgt_boxes and 0 <= k0 < nk0}",
            "{[k1]: 0 <= k1 < nk1}",
            "{[p]: p_start <= p < p_end}",
        ]
        k_outer_setup = ""
        outer_shift_expr = "shift0[pair_shift_ids[p, 0], k0]"
        full_shift_expr = "sh_outer * shift1[pair_shift_ids[p, 1], k1]"
        cpu_assumptions = isl.BasicSet(
            f"[n_tgt_boxes, nk0, nk1, n_in_dim, n_out_dim] -> "
            f"{{ : n_tgt_boxes >= 1 and nk0 >= 1 and nk1 >= 1 "
            f"and n_in_dim >= {n_in} and n_out_dim >= {n_out} }}"
        )
        cpu_extra_val_args: list[Any] = []
    else:
        k_outer_name = "n_k_outer"
        k_last_dim_name = "nk2"
        outer_iname = "k01"
        k_last_name = "k2"
        domains = [
            "{[bt, k01]: 0 <= bt < n_tgt_boxes and 0 <= k01 < n_k_outer}",
            "{[k2]: 0 <= k2 < nk2}",
            "{[p]: p_start <= p < p_end}",
        ]
        k_outer_setup = """
            <> k0 = k01 // nk1
            <> k1 = k01 % nk1
        """
        outer_shift_expr = (
            "shift0[pair_shift_ids[p, 0], k0] * shift1[pair_shift_ids[p, 1], k1]"
        )
        full_shift_expr = "sh_outer * shift2[pair_shift_ids[p, 2], k2]"
        cpu_assumptions = isl.BasicSet(
            f"[n_tgt_boxes, n_k_outer, nk2, n_in_dim, n_out_dim] -> "
            f"{{ : n_tgt_boxes >= 1 and n_k_outer >= 1 and nk2 >= 1 "
            f"and n_in_dim >= {n_in} and n_out_dim >= {n_out} }}"
        )
        cpu_extra_val_args = [lp.ValueArg("n_k_outer", np.int32)]

    cpu_args = [
        lp.GlobalArg(
            "src_pw",
            src_dtype,
            shape=("n_src_boxes", "n_in_dim", k_outer_name, k_last_dim_name),
            offset=lp.auto,
        ),
        lp.GlobalArg(
            "symbol",
            sym_dtype,
            shape=("n_out_dim", "n_in_dim", k_outer_name, k_last_dim_name),
            offset=lp.auto,
        ),
        lp.GlobalArg("csr_starts", np.int32, shape=("n_tgt_boxes + 1",), offset=lp.auto),
        lp.GlobalArg("pair_sbox", np.int32, shape=("n_pairs_buf",), offset=lp.auto),
        lp.GlobalArg(
            "pair_shift_ids", np.int32, shape=("n_pairs_buf", dim), offset=lp.auto
        ),
        lp.GlobalArg(
            "out_pw",
            out_dtype,
            shape=("n_tgt_boxes", "n_out_dim", k_outer_name, k_last_dim_name),
            offset=lp.auto,
        ),
        lp.ValueArg(
            "n_src_boxes, n_tgt_boxes, n_pairs_buf, n_in_dim, n_out_dim", np.int32
        ),
        *shift_args,
        *cpu_extra_val_args,
    ]

    if is_scalar:
        store_stmt = (
            f"out_pw[bt, 0, {outer_iname}, {k_last_name}] = out_pw[bt, 0, {outer_iname}, {k_last_name}] + symbol[0, 0, {outer_iname}, {k_last_name}] * acc {{id=store, dep=init_acc:accum}}"
            if accumulate
            else f"out_pw[bt, 0, {outer_iname}, {k_last_name}] = symbol[0, 0, {outer_iname}, {k_last_name}] * acc {{id=store, dep=init_acc:accum}}"
        )
        knl = lp.make_kernel(
            domains,
            f"""
            for bt, {outer_iname}
                {k_outer_setup}
                <> p_start = csr_starts[bt]
                <> p_end = csr_starts[bt + 1]
                for {k_last_name}
                    acc = 0 {{id=init_acc}}
                    for p
                        <> sbox = pair_sbox[p]
                        <> sh_outer = {outer_shift_expr}
                        <> sh = {full_shift_expr}
                        acc = acc + sh * src_pw[sbox, 0, {outer_iname}, {k_last_name}] {{id=accum, dep=init_acc}}
                    end
                    {store_stmt}
                end
            end
            """,
            cpu_args,
            temporary_variables={
                "acc": lp.TemporaryVariable("acc", dtype=work_dtype, shape=()),
            },
            name=f"dmk_pw_translate_{dim}d_scalar_cpu",
            lang_version=(2018, 2),
            assumptions=cpu_assumptions,
        )
    else:
        domains = [
            *domains,
            f"{{[ci0, ci1, ci2]: 0 <= ci0, ci1, ci2 < {n_in}}}",
            f"{{[co]: 0 <= co < {n_out}}}",
        ]
        store_stmt = (
            f"out_pw[bt, co, {outer_iname}, {k_last_name}] = out_pw[bt, co, {outer_iname}, {k_last_name}] + sum(ci2, symbol[co, ci2, {outer_iname}, {k_last_name}] * tmp[ci2]) {{id=store, dep=init_tmp:accum}}"
            if accumulate
            else f"out_pw[bt, co, {outer_iname}, {k_last_name}] = sum(ci2, symbol[co, ci2, {outer_iname}, {k_last_name}] * tmp[ci2]) {{id=store, dep=init_tmp:accum}}"
        )
        knl = lp.make_kernel(
            domains,
            f"""
            for bt, {outer_iname}
                {k_outer_setup}
                <> p_start = csr_starts[bt]
                <> p_end = csr_starts[bt + 1]
                for {k_last_name}
                    for ci0
                        tmp[ci0] = 0 {{id=init_tmp}}
                    end
                    for p
                        <> sbox = pair_sbox[p]
                        <> sh_outer = {outer_shift_expr}
                        <> sh = {full_shift_expr}
                        for ci1
                            tmp[ci1] = tmp[ci1] + sh * src_pw[sbox, ci1, {outer_iname}, {k_last_name}] {{id=accum, dep=init_tmp}}
                        end
                    end
                    for co
                        {store_stmt}
                    end
                end
            end
            """,
            cpu_args,
            temporary_variables={
                "tmp": lp.TemporaryVariable(
                    "tmp",
                    dtype=work_dtype,
                    shape=(n_in,),
                    address_space=lp.AddressSpace.PRIVATE,
                ),
            },
            name=f"dmk_pw_translate_{dim}d_mat_cpu",
            lang_version=(2018, 2),
            assumptions=cpu_assumptions,
        )

    return lp.tag_inames(knl, {outer_iname: "g.0", "bt": "g.1"})


def pw_colleague_translate(
    queue: cl.CommandQueue,
    src_pw_dev: cla.Array | np.ndarray,
    symbol_dev: cla.Array | np.ndarray,
    shifts_1d_dev: cla.Array | Sequence[cla.Array | np.ndarray],
    csr_starts_dev: cla.Array | np.ndarray,
    pair_sbox_dev: cla.Array | np.ndarray,
    pair_shift_ids_dev: cla.Array | np.ndarray,
    out_pw_dev: cla.Array | None = None,
    *,
    accumulate: bool = False,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate diagonal colleague plane-wave translation on device.

    Computes for each target box ``b_t``, output component ``c_out``, and
    Fourier mode ``k = (k_0, ..., k_{d-1})``:

    .. math::

        u_{\\text{loc}}[b_t, c_{\\text{out}}, \\mathbf{k}]
        = \\sum_{p=\\text{starts}[b_t]}^{\\text{starts}[b_t+1]-1}
          \\left(\\prod_{a=0}^{d-1} \\text{shift}_a[\\text{sid}_{p,a}, k_a]\\right)
          \\sum_{c_{\\text{in}}} \\hat{D}[c_{\\text{out}}, c_{\\text{in}}, \\mathbf{k}]
          \\hat{q}[\\text{sbox}_p, c_{\\text{in}}, \\mathbf{k}]

    :arg queue: OpenCL command queue.
    :arg src_pw_dev: source plane-wave expansions, shape
        ``(n_src_boxes, n_in, *pw_shape)``.
    :arg symbol_dev: diagonal Fourier symbol, shape
        ``(n_out, n_in, *pw_shape)`` (real or complex).
    :arg shifts_1d_dev: either a stacked array ``(dim, n_shift_codes, n_pw)``
        or a sequence of ``dim`` arrays ``(n_shift_codes_a, pw_shape[a])``.
    :arg csr_starts_dev: CSR row pointers, shape ``(n_tgt_boxes + 1,)``, ``int32``.
    :arg pair_sbox_dev: CSR source box IDs, shape ``(n_pairs_buf,)``, ``int32``.
    :arg pair_shift_ids_dev: CSR per-axis shift codes, shape
        ``(n_pairs_buf, dim)``, ``int32``.
    :arg out_pw_dev: optional preallocated output array of shape
        ``(n_tgt_boxes, n_out, *pw_shape)``.
    :arg accumulate: if True, add into *out_pw_dev* instead of overwriting.
    :arg transform: Loopy transform selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional executor cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :returns: ``(out_pw_dev, event)``.
    """
    src_arr = _as_contiguous_dev(queue, src_pw_dev)
    sym_arr = _as_contiguous_dev(queue, symbol_dev)
    starts_arr = _as_contiguous_dev(queue, csr_starts_dev)
    sbox_arr = _as_contiguous_dev(queue, pair_sbox_dev)
    sid_arr = _as_contiguous_dev(queue, pair_shift_ids_dev)

    if src_arr.ndim not in (4, 5):
        raise ValueError(
            f"src_pw_dev must have shape (n_src, n_in, *pw_shape) in 2D or 3D, got {src_arr.shape}"
        )
    dim = src_arr.ndim - 2
    n_src_boxes, n_in = int(src_arr.shape[0]), int(src_arr.shape[1])
    pw_shape = tuple(int(s) for s in src_arr.shape[2:])
    n_k = int(math.prod(pw_shape))

    if sym_arr.ndim != dim + 2 or sym_arr.shape[1] != n_in or tuple(sym_arr.shape[2:]) != pw_shape:
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with "
            f"(n_out, n_in={n_in}, *pw_shape={pw_shape})"
        )
    n_out = int(sym_arr.shape[0])

    if starts_arr.ndim != 1 or starts_arr.size < 1:
        raise ValueError(f"csr_starts_dev must be 1D with length >= 1, got {starts_arr.shape}")
    n_tgt_boxes = int(starts_arr.size) - 1

    if isinstance(shifts_1d_dev, (cla.Array, np.ndarray)):
        shifts_stacked = _as_contiguous_dev(queue, shifts_1d_dev)
        if shifts_stacked.ndim != 3 or shifts_stacked.shape[0] != dim:
            raise ValueError(
                f"stacked shifts_1d_dev must have shape (dim={dim}, n_codes, n_pw), "
                f"got {shifts_stacked.shape}"
            )
        shift_list = [shifts_stacked[a] for a in range(dim)]
    else:
        shift_list = [_as_contiguous_dev(queue, s) for s in shifts_1d_dev]
        if len(shift_list) != dim:
            raise ValueError(f"expected {dim} shift tables, got {len(shift_list)}")

    shift_dtype = np.dtype(shift_list[0].dtype)
    for ax, sh in enumerate(shift_list):
        if sh.ndim != 2 or int(sh.shape[1]) != pw_shape[ax]:
            raise ValueError(
                f"shift table for axis {ax} has shape {sh.shape}, expected (*, {pw_shape[ax]})"
            )
        if np.dtype(sh.dtype) != shift_dtype:
            raise ValueError("all per-axis shift tables must have identical dtype")

    if sid_arr.ndim != 2 or int(sid_arr.shape[1]) != dim:
        raise ValueError(
            f"pair_shift_ids_dev must have shape (n_pairs_buf, {dim}), got {sid_arr.shape}"
        )
    n_pairs_buf = int(sbox_arr.size)
    if int(sid_arr.shape[0]) != n_pairs_buf:
        raise ValueError("pair_sbox_dev and pair_shift_ids_dev must have the same length")

    src_dtype = np.dtype(src_arr.dtype)
    sym_dtype = np.dtype(sym_arr.dtype)
    expected_out_shape = (n_tgt_boxes, n_out, *pw_shape)

    if out_pw_dev is not None:
        if not isinstance(out_pw_dev, cla.Array):
            raise TypeError("out_pw_dev must be a pyopencl.array.Array")
        if not out_pw_dev.flags.c_contiguous:
            raise ValueError("out_pw_dev must be C-contiguous")
        if out_pw_dev.shape != expected_out_shape:
            raise ValueError(
                f"out_pw_dev shape {out_pw_dev.shape} does not match expected {expected_out_shape}"
            )
        out_arr = out_pw_dev
        out_dtype = np.dtype(out_arr.dtype)
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_pw_dev to be provided")
        out_dtype = np.result_type(src_dtype, sym_dtype, shift_dtype)
        out_arr = cla.empty(
            queue, expected_out_shape, dtype=out_dtype, allocator=allocator
        )

    if n_tgt_boxes == 0 or n_k == 0:
        evt = cl.enqueue_marker(
            queue,
            wait_for=_collect_events(
                wait_for, src_arr, sym_arr, starts_arr, sbox_arr, sid_arr, out_arr, *shift_list
            ),
        )
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context
    events = _collect_events(
        wait_for, src_arr, sym_arr, starts_arr, sbox_arr, sid_arr, out_arr, *shift_list
    )

    src_flat = src_arr.reshape(n_src_boxes, n_in, n_k)
    sym_flat = sym_arr.reshape(n_out, n_in, n_k)
    out_flat = out_arr.reshape(n_tgt_boxes, n_out, n_k)

    shift_kwargs: dict[str, Any] = {}
    if dim == 2:
        shift_kwargs.update(
            shift0=shift_list[0],
            shift1=shift_list[1],
            n_sc0=int(shift_list[0].shape[0]),
            n_sc1=int(shift_list[1].shape[0]),
            nk0=pw_shape[0],
            nk1=pw_shape[1],
        )
    else:
        shift_kwargs.update(
            shift0=shift_list[0],
            shift1=shift_list[1],
            shift2=shift_list[2],
            n_sc0=int(shift_list[0].shape[0]),
            n_sc1=int(shift_list[1].shape[0]),
            n_sc2=int(shift_list[2].shape[0]),
            nk0=pw_shape[0],
            nk1=pw_shape[1],
            nk2=pw_shape[2],
        )

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_pw_translate",
            dim,
            n_in,
            n_out,
            src_dtype.str,
            sym_dtype.str,
            shift_dtype.str,
            out_dtype.str,
            bool(accumulate),
            kind,
            wg,
        )
        ex = _get_cached_executor(
            cache_owner,
            ctx,
            key,
            lambda: _make_pw_colleague_translate_kernel(
                dim=dim,
                n_in=n_in,
                n_out=n_out,
                src_dtype=src_dtype,
                sym_dtype=sym_dtype,
                shift_dtype=shift_dtype,
                out_dtype=out_dtype,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        if kind == "gpu":
            evt, _ = ex(
                queue,
                src_pw=src_flat,
                symbol=sym_flat,
                csr_starts=starts_arr,
                pair_sbox=sbox_arr,
                pair_shift_ids=sid_arr,
                out_pw=out_flat,
                n_src_boxes=n_src_boxes,
                n_tgt_boxes=n_tgt_boxes,
                n_pairs_buf=n_pairs_buf,
                n_k=n_k,
                n_in_dim=n_in,
                n_out_dim=n_out,
                wait_for=events,
                **shift_kwargs,
            )
            return evt

        n_k_outer = pw_shape[0] if dim == 2 else pw_shape[0] * pw_shape[1]
        nk_last = pw_shape[-1]
        extra: dict[str, Any] = {"n_k_outer": n_k_outer} if dim == 3 else {}
        evt, _ = ex(
            queue,
            src_pw=src_arr.reshape(n_src_boxes, n_in, n_k_outer, nk_last),
            symbol=sym_arr.reshape(n_out, n_in, n_k_outer, nk_last),
            csr_starts=starts_arr,
            pair_sbox=sbox_arr,
            pair_shift_ids=sid_arr,
            out_pw=out_arr.reshape(n_tgt_boxes, n_out, n_k_outer, nk_last),
            n_src_boxes=n_src_boxes,
            n_tgt_boxes=n_tgt_boxes,
            n_pairs_buf=n_pairs_buf,
            n_in_dim=n_in,
            n_out_dim=n_out,
            wait_for=events,
            **shift_kwargs,
            **extra,
        )
        return evt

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

    _attach_event(out_arr, evt)
    return out_arr, evt


# ---------------------------------------------------------------------------
# Device-resident gather / scatter kernels for tree hierarchy movement
# ---------------------------------------------------------------------------


def _make_gather_boxes_kernel(
    *,
    dtype: np.dtype,
    idx_dtype: np.dtype,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build shape-agnostic box gather kernel ``out[i, s] = src[indices[i], s]``."""
    args = [
        lp.GlobalArg("src", dtype, shape=("n_src", "stride"), offset=lp.auto),
        lp.GlobalArg("indices", idx_dtype, shape=("n_sel",), offset=lp.auto),
        lp.GlobalArg("out", dtype, shape=("n_sel", "stride"), offset=lp.auto),
        lp.ValueArg("n_src, n_sel, stride", np.int32),
    ]
    knl = lp.make_kernel(
        "{[i, s]: 0 <= i < n_sel and 0 <= s < stride}",
        """
        for i, s
            out[i, s] = src[indices[i], s]
        end
        """,
        args,
        name=f"dmk_gather_boxes_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_sel >= 1 and stride >= 1",
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "s", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"i": "g.1"})
    return lp.tag_inames(knl, {"i": "g.0"})


def _make_scatter_boxes_kernel(
    *,
    dtype: np.dtype,
    idx_dtype: np.dtype,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build shape-agnostic box scatter/accumulate kernel (requires unique indices)."""
    stmt = (
        "out[indices[i], s] = out[indices[i], s] + src[i, s]"
        if accumulate
        else "out[indices[i], s] = src[i, s]"
    )
    args = [
        lp.GlobalArg("src", dtype, shape=("n_sel", "stride"), offset=lp.auto),
        lp.GlobalArg("indices", idx_dtype, shape=("n_sel",), offset=lp.auto),
        lp.GlobalArg("out", dtype, shape=("n_dst", "stride"), offset=lp.auto),
        lp.ValueArg("n_dst, n_sel, stride", np.int32),
    ]
    knl = lp.make_kernel(
        "{[i, s]: 0 <= i < n_sel and 0 <= s < stride}",
        f"""
        for i, s
            {stmt}
        end
        """,
        args,
        name=f"dmk_scatter_boxes_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_sel >= 1 and stride >= 1",
        silenced_warnings=["write_race(insn)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "s", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"i": "g.1"})
    return lp.tag_inames(knl, {"i": "g.0"})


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
    src_arr = _as_contiguous_dev(queue, src_dev)
    idx_arr = _as_contiguous_dev(queue, indices_dev)
    if idx_arr.ndim != 1:
        raise ValueError(f"indices_dev must be 1D, got shape {idx_arr.shape}")

    n_src = int(src_arr.shape[0])
    tail_shape = src_arr.shape[1:]
    stride = int(math.prod(tail_shape)) if tail_shape else 1
    n_sel = int(idx_arr.size)
    dtype = np.dtype(src_arr.dtype)
    idx_dtype = np.dtype(idx_arr.dtype)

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

    events = _collect_events(wait_for, src_arr, idx_arr, out_arr)
    if n_sel == 0 or stride == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    def _launch(kind: str, wg: int) -> cl.Event:
        key = ("dmk_gather_boxes", dtype.str, idx_dtype.str, kind, wg)
        ex = _get_cached_executor(
            cache_owner,
            ctx,
            key,
            lambda: _make_gather_boxes_kernel(
                dtype=dtype, idx_dtype=idx_dtype, transform_kind=kind, wg_size=wg
            ),
        )
        evt, _ = ex(
            queue,
            src=src_arr.reshape(n_src, stride),
            indices=idx_arr,
            out=out_arr.reshape(n_sel, stride),
            n_src=n_src,
            n_sel=n_sel,
            stride=stride,
            wait_for=events,
        )
        return evt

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

    _attach_event(out_arr, evt)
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
    src_arr = _as_contiguous_dev(queue, src_dev)
    idx_arr = _as_contiguous_dev(queue, indices_dev)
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
    idx_dtype = np.dtype(idx_arr.dtype)

    events = _collect_events(wait_for, src_arr, idx_arr, out_dev)
    if n_sel == 0 or stride == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_dev, evt)
        return out_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_scatter_boxes",
            dtype.str,
            idx_dtype.str,
            bool(accumulate),
            kind,
            wg,
        )
        ex = _get_cached_executor(
            cache_owner,
            ctx,
            key,
            lambda: _make_scatter_boxes_kernel(
                dtype=dtype,
                idx_dtype=idx_dtype,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        evt, _ = ex(
            queue,
            src=src_arr.reshape(n_sel, stride),
            indices=idx_arr,
            out=out_dev.reshape(n_dst, stride),
            n_dst=n_dst,
            n_sel=n_sel,
            stride=stride,
            wait_for=events,
        )
        return evt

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

    _attach_event(out_dev, evt)
    return out_dev, evt


def _make_gather_leaf_particles_kernel(
    *,
    val_dtype: np.dtype,
    w_dtype: np.dtype | None,
    out_dtype: np.dtype,
    idx_dtype: np.dtype,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build shape-agnostic leaf particle gather (with optional quadrature weights)."""
    args: list[Any] = [
        lp.GlobalArg("values", val_dtype, shape=("n_ch", "n_pts"), offset=lp.auto),
        lp.GlobalArg("gather_idx", idx_dtype, shape=("n_leaves", "n_q"), offset=lp.auto),
        lp.GlobalArg("out", out_dtype, shape=("n_leaves", "n_ch", "n_q"), offset=lp.auto),
        lp.ValueArg("n_leaves, n_ch, n_q, n_pts", np.int32),
    ]
    if w_dtype is not None:
        args.append(lp.GlobalArg("weights", w_dtype, shape=("n_pts",), offset=lp.auto))
        rhs = "values[c, pid] * weights[pid]"
    else:
        rhs = "values[c, pid]"

    knl = lp.make_kernel(
        "{[leaf, c, m]: 0 <= leaf < n_leaves and 0 <= c < n_ch and 0 <= m < n_q}",
        f"""
        for leaf, c, m
            <> pid = gather_idx[leaf, m]
            out[leaf, c, m] = {rhs}
        end
        """,
        args,
        name=f"dmk_gather_leaf_particles_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_leaves >= 1 and n_ch >= 1 and n_q >= 1",
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "m", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"leaf": "g.1"})
    return lp.tag_inames(knl, {"leaf": "g.0"})


def _make_scatter_leaf_particles_kernel(
    *,
    val_dtype: np.dtype,
    out_dtype: np.dtype,
    idx_dtype: np.dtype,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build shape-agnostic leaf particle scatter/accumulate kernel."""
    stmt = (
        "out[c, pid] = out[c, pid] + box_values[leaf, c, m] {id=scatter_store}"
        if accumulate
        else "out[c, pid] = box_values[leaf, c, m] {id=scatter_store}"
    )
    knl = lp.make_kernel(
        "{[leaf, c, m]: 0 <= leaf < n_leaves and 0 <= c < n_ch and 0 <= m < n_q}",
        f"""
        for leaf, c, m
            <> pid = gather_idx[leaf, m]
            {stmt}
        end
        """,
        [
            lp.GlobalArg(
                "box_values", val_dtype, shape=("n_leaves", "n_ch", "n_q"), offset=lp.auto
            ),
            lp.GlobalArg(
                "gather_idx", idx_dtype, shape=("n_leaves", "n_q"), offset=lp.auto
            ),
            lp.GlobalArg("out", out_dtype, shape=("n_ch", "n_pts"), offset=lp.auto),
            lp.ValueArg("n_leaves, n_ch, n_q, n_pts", np.int32),
        ],
        name=f"dmk_scatter_leaf_particles_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_leaves >= 1 and n_ch >= 1 and n_q >= 1",
        silenced_warnings=["write_race(scatter_store)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "m", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"leaf": "g.1"})
    return lp.tag_inames(knl, {"leaf": "g.0"})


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
    val_arr = _as_contiguous_dev(queue, values_dev)
    idx_arr = _as_contiguous_dev(queue, gather_idx_dev)
    w_arr = _as_contiguous_dev(queue, weights_dev) if weights_dev is not None else None

    if val_arr.ndim != 2:
        raise ValueError(f"values_dev must have shape (n_ch, n_pts), got {val_arr.shape}")
    if idx_arr.ndim != 2:
        raise ValueError(f"gather_idx_dev must have shape (n_leaves, n_q), got {idx_arr.shape}")

    n_ch, n_pts = int(val_arr.shape[0]), int(val_arr.shape[1])
    n_leaves, n_q = int(idx_arr.shape[0]), int(idx_arr.shape[1])
    val_dtype = np.dtype(val_arr.dtype)
    w_dtype = np.dtype(w_arr.dtype) if w_arr is not None else None
    idx_dtype = np.dtype(idx_arr.dtype)

    if out_dev is None:
        out_dtype = np.result_type(val_dtype, w_dtype) if w_dtype is not None else val_dtype
        out_arr = cla.empty(
            queue, (n_leaves, n_ch, n_q), dtype=out_dtype, allocator=allocator
        )
    else:
        if out_dev.shape != (n_leaves, n_ch, n_q):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(n_leaves, n_ch, n_q)}"
            )
        out_arr = out_dev
        out_dtype = np.dtype(out_arr.dtype)

    events = _collect_events(wait_for, val_arr, idx_arr, w_arr, out_arr)
    if n_leaves == 0 or n_ch == 0 or n_q == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_gather_leaf_particles",
            val_dtype.str,
            w_dtype.str if w_dtype is not None else None,
            out_dtype.str,
            idx_dtype.str,
            kind,
            wg,
        )
        ex = _get_cached_executor(
            cache_owner,
            ctx,
            key,
            lambda: _make_gather_leaf_particles_kernel(
                val_dtype=val_dtype,
                w_dtype=w_dtype,
                out_dtype=out_dtype,
                idx_dtype=idx_dtype,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        kw: dict[str, Any] = {}
        if w_arr is not None:
            kw["weights"] = w_arr
        evt, _ = ex(
            queue,
            values=val_arr,
            gather_idx=idx_arr,
            out=out_arr,
            n_leaves=n_leaves,
            n_ch=n_ch,
            n_q=n_q,
            n_pts=n_pts,
            wait_for=events,
            **kw,
        )
        return evt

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

    _attach_event(out_arr, evt)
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
    box_arr = _as_contiguous_dev(queue, box_values_dev)
    idx_arr = _as_contiguous_dev(queue, gather_idx_dev)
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
    n_pts = int(out_dev.shape[1])
    val_dtype = np.dtype(box_arr.dtype)
    out_dtype = np.dtype(out_dev.dtype)
    idx_dtype = np.dtype(idx_arr.dtype)

    events = _collect_events(wait_for, box_arr, idx_arr, out_dev)
    if n_leaves == 0 or n_ch == 0 or n_q == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_dev, evt)
        return out_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_scatter_leaf_particles",
            val_dtype.str,
            out_dtype.str,
            idx_dtype.str,
            bool(accumulate),
            kind,
            wg,
        )
        ex = _get_cached_executor(
            cache_owner,
            ctx,
            key,
            lambda: _make_scatter_leaf_particles_kernel(
                val_dtype=val_dtype,
                out_dtype=out_dtype,
                idx_dtype=idx_dtype,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        evt, _ = ex(
            queue,
            box_values=box_arr,
            gather_idx=idx_arr,
            out=out_dev,
            n_leaves=n_leaves,
            n_ch=n_ch,
            n_q=n_q,
            n_pts=n_pts,
            wait_for=events,
        )
        return evt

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

    _attach_event(out_dev, evt)
    return out_dev, evt


# ---------------------------------------------------------------------------
# Kernel 5: 1D factored directional plane-wave colleague translation
# ---------------------------------------------------------------------------


def _make_pw_axis_shift_kernel(
    *,
    val_dtype: np.dtype,
    shift_dtype: np.dtype,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build 1D 3-point directional plane-wave shift kernel along one axis.

    For each box ``b`` and mode ``m``, accumulates
    ``pw_in[b, m] + shift_minus[k_ax] * pw_in[nm, m] + shift_plus[k_ax] * pw_in[np, m]``
    where ``nm = nbr_minus[b]`` and ``np = nbr_plus[b]`` (skipping ``-1``).
    """
    out_dtype = np.result_type(val_dtype, shift_dtype)
    if transform_kind == "gpu":
        knl = lp.make_kernel(
            "{[b, m]: 0 <= b < n_boxes and 0 <= m < n_work}",
            """
            for b, m
                <> k_ax = (m // n_inner) % n_ax
                <> nm = nbr_minus[b]
                <> np_ = nbr_plus[b]
                <> acc = pw_in[b, m] {id=init}
                if nm >= 0
                    acc = acc + shift_minus[k_ax] * pw_in[nm, m] {id=add_m, dep=init}
                end
                if np_ >= 0
                    acc = acc + shift_plus[k_ax] * pw_in[np_, m] {id=add_p, dep=init:add_m}
                end
                pw_out[b, m] = acc {id=store, dep=init:add_m:add_p}
            end
            """,
            [
                lp.GlobalArg("pw_in", val_dtype, shape=("n_boxes", "n_work"), offset=lp.auto),
                lp.GlobalArg("pw_out", out_dtype, shape=("n_boxes", "n_work"), offset=lp.auto),
                lp.GlobalArg("shift_minus", shift_dtype, shape=("n_ax",), offset=lp.auto),
                lp.GlobalArg("shift_plus", shift_dtype, shape=("n_ax",), offset=lp.auto),
                lp.GlobalArg("nbr_minus", np.int32, shape=("n_boxes",), offset=lp.auto),
                lp.GlobalArg("nbr_plus", np.int32, shape=("n_boxes",), offset=lp.auto),
                lp.ValueArg("n_boxes, n_work, n_ax, n_inner", np.int32),
            ],
            name="dmk_pw_axis_shift_gpu",
            lang_version=(2018, 2),
            assumptions="n_boxes >= 1 and n_work >= 1",
        )
        knl = lp.split_iname(knl, "m", wg_size, outer_tag="g.0", inner_tag="l.0")
        knl = lp.tag_inames(knl, {"b": "g.1"})
        return knl

    # CPU transform: parallel across boxes (g.0); unit-stride r inner loop.
    knl = lp.make_kernel(
        "{[b, bo, k_ax, r]: 0 <= b < n_boxes and 0 <= bo < n_ch_outer and 0 <= k_ax < n_ax and 0 <= r < n_inner}",
        """
        for b
            <> nm = nbr_minus[b]
            <> np_ = nbr_plus[b]
            for bo, k_ax
                <> sm = shift_minus[k_ax]
                <> sp = shift_plus[k_ax]
                for r
                    <> acc = pw_in[b, bo, k_ax, r] {id=init}
                    if nm >= 0
                        acc = acc + sm * pw_in[nm, bo, k_ax, r] {id=add_m, dep=init}
                    end
                    if np_ >= 0
                        acc = acc + sp * pw_in[np_, bo, k_ax, r] {id=add_p, dep=init:add_m}
                    end
                    pw_out[b, bo, k_ax, r] = acc {id=store, dep=init:add_m:add_p}
                end
            end
        end
        """,
        [
            lp.GlobalArg(
                "pw_in",
                val_dtype,
                shape=("n_boxes", "n_ch_outer", "n_ax", "n_inner"),
                offset=lp.auto,
            ),
            lp.GlobalArg(
                "pw_out",
                out_dtype,
                shape=("n_boxes", "n_ch_outer", "n_ax", "n_inner"),
                offset=lp.auto,
            ),
            lp.GlobalArg("shift_minus", shift_dtype, shape=("n_ax",), offset=lp.auto),
            lp.GlobalArg("shift_plus", shift_dtype, shape=("n_ax",), offset=lp.auto),
            lp.GlobalArg("nbr_minus", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("nbr_plus", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.ValueArg("n_boxes, n_ch_outer, n_ax, n_inner", np.int32),
        ],
        name="dmk_pw_axis_shift_cpu",
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_ch_outer >= 1 and n_ax >= 1 and n_inner >= 1",
    )
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_pw_axis_shift_symbol_kernel(
    *,
    val_dtype: np.dtype,
    sym_dtype: np.dtype,
    shift_dtype: np.dtype,
    out_dtype: np.dtype,
    n_in: int,
    n_out: int,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build fused final-axis 3-point shift + Fourier symbol multiplication kernel."""
    is_scalar = n_in == 1 and n_out == 1

    if transform_kind == "gpu":
        gpu_assumptions = isl.BasicSet(
            f"[n_boxes, n_k, n_in_dim, n_out_dim] -> "
            f"{{ : n_boxes >= 1 and n_k >= 1 "
            f"and n_in_dim >= {n_in} and n_out_dim >= {n_out} }}"
        )
        args = [
            lp.GlobalArg("pw_in", val_dtype, shape=("n_boxes", "n_in_dim", "n_k"), offset=lp.auto),
            lp.GlobalArg("symbol", sym_dtype, shape=("n_out_dim", "n_in_dim", "n_k"), offset=lp.auto),
            lp.GlobalArg("pw_out", out_dtype, shape=("n_boxes", "n_out_dim", "n_k"), offset=lp.auto),
            lp.GlobalArg("shift_minus", shift_dtype, shape=("n_ax",), offset=lp.auto),
            lp.GlobalArg("shift_plus", shift_dtype, shape=("n_ax",), offset=lp.auto),
            lp.GlobalArg("nbr_minus", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("nbr_plus", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.ValueArg("n_boxes, n_k, n_ax, n_in_dim, n_out_dim", np.int32),
        ]
        if is_scalar:
            store_stmt = (
                "pw_out[b, 0, m] = pw_out[b, 0, m] + symbol[0, 0, m] * acc {id=store, dep=init:add_m:add_p}"
                if accumulate
                else "pw_out[b, 0, m] = symbol[0, 0, m] * acc {id=store, dep=init:add_m:add_p}"
            )
            knl = lp.make_kernel(
                "{[b, m]: 0 <= b < n_boxes and 0 <= m < n_k}",
                f"""
                for b, m
                    <> k_ax = m % n_ax
                    <> nm = nbr_minus[b]
                    <> np_ = nbr_plus[b]
                    <> acc = pw_in[b, 0, m] {{id=init}}
                    if nm >= 0
                        acc = acc + shift_minus[k_ax] * pw_in[nm, 0, m] {{id=add_m, dep=init}}
                    end
                    if np_ >= 0
                        acc = acc + shift_plus[k_ax] * pw_in[np_, 0, m] {{id=add_p, dep=init:add_m}}
                    end
                    {store_stmt}
                end
                """,
                args,
                name="dmk_pw_axis_shift_sym_scalar_gpu",
                lang_version=(2018, 2),
                assumptions=gpu_assumptions,
            )
        else:
            shift_lines = []
            all_deps = []
            for ci in range(n_in):
                shift_lines.append(
                    f"<> s_{ci} = pw_in[b, {ci}, m] {{id=init_{ci}}}"
                )
                shift_lines.append(
                    f"if nm >= 0\n"
                    f"    s_{ci} = s_{ci} + shift_minus[k_ax] * pw_in[nm, {ci}, m] {{id=am_{ci}, dep=init_{ci}}}\n"
                    f"end"
                )
                shift_lines.append(
                    f"if np_ >= 0\n"
                    f"    s_{ci} = s_{ci} + shift_plus[k_ax] * pw_in[np_, {ci}, m] {{id=ap_{ci}, dep=init_{ci}:am_{ci}}}\n"
                    f"end"
                )
                all_deps.append(f"init_{ci}:am_{ci}:ap_{ci}")
            dep_str = ":".join(all_deps)
            store_lines = []
            for co in range(n_out):
                rhs = " + ".join(f"symbol[{co}, {ci}, m] * s_{ci}" for ci in range(n_in))
                if accumulate:
                    store_lines.append(
                        f"pw_out[b, {co}, m] = pw_out[b, {co}, m] + ({rhs}) {{id=st_{co}, dep={dep_str}}}"
                    )
                else:
                    store_lines.append(
                        f"pw_out[b, {co}, m] = {rhs} {{id=st_{co}, dep={dep_str}}}"
                    )
            knl = lp.make_kernel(
                "{[b, m]: 0 <= b < n_boxes and 0 <= m < n_k}",
                f"""
                for b, m
                    <> k_ax = m % n_ax
                    <> nm = nbr_minus[b]
                    <> np_ = nbr_plus[b]
                    {chr(10).join(shift_lines)}
                    {chr(10).join(store_lines)}
                end
                """,
                args,
                name=f"dmk_pw_axis_shift_sym_{n_out}x{n_in}_gpu",
                lang_version=(2018, 2),
                assumptions=gpu_assumptions,
            )
        knl = lp.split_iname(knl, "m", wg_size, outer_tag="g.0", inner_tag="l.0")
        knl = lp.tag_inames(knl, {"b": "g.1"})
        return knl

    # CPU transform: parallel across boxes (g.0), unit-stride inner k_ax loop.
    cpu_assumptions = isl.BasicSet(
        f"[n_boxes, n_outer, n_ax, n_in_dim, n_out_dim] -> "
        f"{{ : n_boxes >= 1 and n_outer >= 1 and n_ax >= 1 "
        f"and n_in_dim >= {n_in} and n_out_dim >= {n_out} }}"
    )
    cpu_args = [
        lp.GlobalArg(
            "pw_in", val_dtype, shape=("n_boxes", "n_in_dim", "n_outer", "n_ax"), offset=lp.auto
        ),
        lp.GlobalArg(
            "symbol", sym_dtype, shape=("n_out_dim", "n_in_dim", "n_outer", "n_ax"), offset=lp.auto
        ),
        lp.GlobalArg(
            "pw_out", out_dtype, shape=("n_boxes", "n_out_dim", "n_outer", "n_ax"), offset=lp.auto
        ),
        lp.GlobalArg("shift_minus", shift_dtype, shape=("n_ax",), offset=lp.auto),
        lp.GlobalArg("shift_plus", shift_dtype, shape=("n_ax",), offset=lp.auto),
        lp.GlobalArg("nbr_minus", np.int32, shape=("n_boxes",), offset=lp.auto),
        lp.GlobalArg("nbr_plus", np.int32, shape=("n_boxes",), offset=lp.auto),
        lp.ValueArg("n_boxes, n_outer, n_ax, n_in_dim, n_out_dim", np.int32),
    ]
    if is_scalar:
        store_stmt = (
            "pw_out[b, 0, o, k_ax] = pw_out[b, 0, o, k_ax] + symbol[0, 0, o, k_ax] * acc {id=store, dep=init:add_m:add_p}"
            if accumulate
            else "pw_out[b, 0, o, k_ax] = symbol[0, 0, o, k_ax] * acc {id=store, dep=init:add_m:add_p}"
        )
        knl = lp.make_kernel(
            "{[b, o, k_ax]: 0 <= b < n_boxes and 0 <= o < n_outer and 0 <= k_ax < n_ax}",
            f"""
            for b
                <> nm = nbr_minus[b]
                <> np_ = nbr_plus[b]
                for o, k_ax
                    <> acc = pw_in[b, 0, o, k_ax] {{id=init}}
                    if nm >= 0
                        acc = acc + shift_minus[k_ax] * pw_in[nm, 0, o, k_ax] {{id=add_m, dep=init}}
                    end
                    if np_ >= 0
                        acc = acc + shift_plus[k_ax] * pw_in[np_, 0, o, k_ax] {{id=add_p, dep=init:add_m}}
                    end
                    {store_stmt}
                end
            end
            """,
            cpu_args,
            name="dmk_pw_axis_shift_sym_scalar_cpu",
            lang_version=(2018, 2),
            assumptions=cpu_assumptions,
        )
    else:
        shift_lines = []
        all_deps = []
        for ci in range(n_in):
            shift_lines.append(
                f"<> s_{ci} = pw_in[b, {ci}, o, k_ax] {{id=init_{ci}}}"
            )
            shift_lines.append(
                f"if nm >= 0\n"
                f"    s_{ci} = s_{ci} + shift_minus[k_ax] * pw_in[nm, {ci}, o, k_ax] {{id=am_{ci}, dep=init_{ci}}}\n"
                f"end"
            )
            shift_lines.append(
                f"if np_ >= 0\n"
                f"    s_{ci} = s_{ci} + shift_plus[k_ax] * pw_in[np_, {ci}, o, k_ax] {{id=ap_{ci}, dep=init_{ci}:am_{ci}}}\n"
                f"end"
            )
            all_deps.append(f"init_{ci}:am_{ci}:ap_{ci}")
        dep_str = ":".join(all_deps)
        store_lines = []
        for co in range(n_out):
            rhs = " + ".join(
                f"symbol[{co}, {ci}, o, k_ax] * s_{ci}" for ci in range(n_in)
            )
            if accumulate:
                store_lines.append(
                    f"pw_out[b, {co}, o, k_ax] = pw_out[b, {co}, o, k_ax] + ({rhs}) {{id=st_{co}, dep={dep_str}}}"
                )
            else:
                store_lines.append(
                    f"pw_out[b, {co}, o, k_ax] = {rhs} {{id=st_{co}, dep={dep_str}}}"
                )
        knl = lp.make_kernel(
            "{[b, o, k_ax]: 0 <= b < n_boxes and 0 <= o < n_outer and 0 <= k_ax < n_ax}",
            f"""
            for b
                <> nm = nbr_minus[b]
                <> np_ = nbr_plus[b]
                for o, k_ax
                    {chr(10).join(shift_lines)}
                    {chr(10).join(store_lines)}
                end
            end
            """,
            cpu_args,
            name=f"dmk_pw_axis_shift_sym_{n_out}x{n_in}_cpu",
            lang_version=(2018, 2),
            assumptions=cpu_assumptions,
        )
    return lp.tag_inames(knl, {"b": "g.0"})


def pw_directional_colleague_translate(
    queue: cl.CommandQueue,
    src_pw_dev: cla.Array | np.ndarray,
    symbol_dev: cla.Array | np.ndarray,
    shifts_minus_dev: Sequence[cla.Array | np.ndarray],
    shifts_plus_dev: Sequence[cla.Array | np.ndarray],
    nbr_minus_dev: Sequence[cla.Array | np.ndarray],
    nbr_plus_dev: Sequence[cla.Array | np.ndarray],
    *,
    out_pw_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Factored 1D directional plane-wave colleague translation on a complete grid.

    Replaces the :math:`3^d`-colleague sum with :math:`d` sequential 3-point 1D
    shift passes (reducing 3D neighbor reads from 27 to 9), fusing the final
    axis shift with the Fourier symbol multiplication.

    :arg queue: OpenCL command queue.
    :arg src_pw_dev: contiguous source plane waves of shape
        ``(n_boxes, n_in, *pw_shape)`` with ``n_in >= 1``.
    :arg symbol_dev: contiguous Fourier symbol of shape
        ``(n_out, n_in, *pw_shape)`` with ``n_out >= 1``.
    :arg shifts_minus_dev: ``dim`` 1D contiguous arrays of shape
        ``(pw_shape[a],)`` holding phase shifts applied to ``nbr_minus[a]``.
    :arg shifts_plus_dev: ``dim`` 1D contiguous arrays of shape
        ``(pw_shape[a],)`` holding phase shifts applied to ``nbr_plus[a]``.
    :arg nbr_minus_dev: ``dim`` ``int32`` contiguous arrays of shape
        ``(n_boxes,)`` giving the ``-1`` neighbor index along each axis
        (``-1`` if absent).
    :arg nbr_plus_dev: ``dim`` ``int32`` contiguous arrays of shape
        ``(n_boxes,)`` giving the ``+1`` neighbor index along each axis
        (``-1`` if absent).
    :arg out_pw_dev: optional preallocated C-contiguous output array of shape
        ``(n_boxes, n_out, *pw_shape)`` that must not alias *symbol_dev*,
        shift tables, or neighbor tables.
    :arg accumulate: if True, add into *out_pw_dev* instead of overwriting.
    :arg transform: Loopy transform selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional executor cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :returns: ``(out_pw_dev, event)``.
    """
    src_arr = _as_contiguous_dev(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = _as_contiguous_dev(queue, symbol_dev, wait_for=wait_for)
    if src_arr.ndim not in (4, 5):
        raise ValueError(
            f"src_pw_dev must have shape (n_boxes, n_in, *pw_shape) in 2D or 3D, "
            f"got {src_arr.shape}"
        )
    dim = src_arr.ndim - 2
    n_boxes, n_in = int(src_arr.shape[0]), int(src_arr.shape[1])
    pw_shape = tuple(int(s) for s in src_arr.shape[2:])
    n_k = int(math.prod(pw_shape))

    if (
        sym_arr.ndim != dim + 2
        or int(sym_arr.shape[1]) != n_in
        or tuple(int(s) for s in sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with "
            f"(n_out, n_in={n_in}, *pw_shape={pw_shape})"
        )
    n_out = int(sym_arr.shape[0])
    if n_in < 1 or n_out < 1:
        raise ValueError(
            f"pw_directional_colleague_translate requires positive channel counts; "
            f"got n_in={n_in}, n_out={n_out}"
        )

    sh_m = [_as_contiguous_dev(queue, s, wait_for=wait_for) for s in shifts_minus_dev]
    sh_p = [_as_contiguous_dev(queue, s, wait_for=wait_for) for s in shifts_plus_dev]
    nb_m = [_as_contiguous_dev(queue, n, wait_for=wait_for) for n in nbr_minus_dev]
    nb_p = [_as_contiguous_dev(queue, n, wait_for=wait_for) for n in nbr_plus_dev]
    if not (len(sh_m) == len(sh_p) == len(nb_m) == len(nb_p) == dim):
        raise ValueError(f"expected {dim} shift and neighbor arrays")

    shift_dtype = np.dtype(sh_m[0].dtype)
    for ax in range(dim):
        if sh_m[ax].shape != (pw_shape[ax],) or sh_p[ax].shape != (pw_shape[ax],):
            raise ValueError(f"axis {ax} shift arrays must have shape ({pw_shape[ax]},)")
        if nb_m[ax].shape != (n_boxes,) or nb_p[ax].shape != (n_boxes,):
            raise ValueError(f"axis {ax} neighbor arrays must have shape ({n_boxes},)")
        if np.dtype(sh_m[ax].dtype) != shift_dtype or np.dtype(sh_p[ax].dtype) != shift_dtype:
            raise ValueError("all shift arrays must share the same dtype")

    src_dtype = np.dtype(src_arr.dtype)
    sym_dtype = np.dtype(sym_arr.dtype)
    expected_out_shape = (n_boxes, n_out, *pw_shape)

    if out_pw_dev is not None:
        if not isinstance(out_pw_dev, cla.Array):
            raise TypeError("out_pw_dev must be a pyopencl.array.Array")
        if not out_pw_dev.flags.c_contiguous:
            raise ValueError("out_pw_dev must be C-contiguous")
        if out_pw_dev.shape != expected_out_shape:
            raise ValueError(
                f"out_pw_dev shape {out_pw_dev.shape} != expected {expected_out_shape}"
            )
        if _arrays_overlap(out_pw_dev, sym_arr) or any(
            _arrays_overlap(out_pw_dev, arr) for arr in (*sh_m, *sh_p, *nb_m, *nb_p)
        ):
            raise ValueError(
                "out_pw_dev must not overlap symbol_dev, shift, or neighbor buffers"
            )
        out_arr = out_pw_dev
        out_dtype = np.dtype(out_arr.dtype)
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_pw_dev to be provided")
        out_dtype = np.result_type(src_dtype, sym_dtype, shift_dtype)
        out_arr = cla.empty(
            queue, expected_out_shape, dtype=out_dtype, allocator=allocator
        )

    if n_boxes == 0 or n_k == 0:
        evt = cl.enqueue_marker(
            queue,
            wait_for=_collect_events(
                wait_for, src_arr, sym_arr, out_arr, *sh_m, *sh_p, *nb_m, *nb_p
            ),
        )
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context
    cur = src_arr
    events = _collect_events(
        wait_for, src_arr, sym_arr, out_arr, *sh_m, *sh_p, *nb_m, *nb_p
    )
    mid_dtype = np.result_type(src_dtype, shift_dtype)

    # First dim - 1 axes: 1D 3-point shift passes
    for ax in range(dim - 1):
        n_outer = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax = pw_shape[ax]
        n_inner = int(math.prod(pw_shape[ax + 1 :]))
        n_work = n_in * n_k
        n_ch_outer = n_in * n_outer
        nxt = cla.empty(
            queue, (n_boxes, n_in, *pw_shape), dtype=mid_dtype, allocator=allocator
        )
        cur_dtype = np.dtype(cur.dtype)

        def _launch_shift(
            kind: str,
            wg: int,
            *,
            _cur=cur,
            _nxt=nxt,
            _cur_dtype=cur_dtype,
            _ax=ax,
            _n_work=n_work,
            _n_ch_outer=n_ch_outer,
            _n_ax=n_ax,
            _n_inner=n_inner,
            _events=events,
        ) -> cl.Event:
            key = ("dmk_pw_axis_shift", _cur_dtype.str, shift_dtype.str, kind, wg)
            ex = _get_cached_executor(
                cache_owner,
                ctx,
                key,
                lambda: _make_pw_axis_shift_kernel(
                    val_dtype=_cur_dtype,
                    shift_dtype=shift_dtype,
                    transform_kind=kind,
                    wg_size=wg,
                ),
            )
            if kind == "gpu":
                evt_, _ = ex(
                    queue,
                    pw_in=_cur.reshape(n_boxes, _n_work),
                    pw_out=_nxt.reshape(n_boxes, _n_work),
                    shift_minus=sh_m[_ax],
                    shift_plus=sh_p[_ax],
                    nbr_minus=nb_m[_ax],
                    nbr_plus=nb_p[_ax],
                    n_boxes=n_boxes,
                    n_work=_n_work,
                    n_ax=_n_ax,
                    n_inner=_n_inner,
                    wait_for=_events,
                )
            else:
                evt_, _ = ex(
                    queue,
                    pw_in=_cur.reshape(n_boxes, _n_ch_outer, _n_ax, _n_inner),
                    pw_out=_nxt.reshape(n_boxes, _n_ch_outer, _n_ax, _n_inner),
                    shift_minus=sh_m[_ax],
                    shift_plus=sh_p[_ax],
                    nbr_minus=nb_m[_ax],
                    nbr_plus=nb_p[_ax],
                    n_boxes=n_boxes,
                    n_ch_outer=_n_ch_outer,
                    n_ax=_n_ax,
                    n_inner=_n_inner,
                    wait_for=_events,
                )
            return evt_

        try:
            evt = _launch_shift(transform_kind, wg_size)
        except cl.LogicError as exc:
            if (
                transform_kind == "gpu"
                and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
            ):
                evt = _launch_shift("cpu", 1)
            else:
                raise
        cur = nxt
        events = [evt]

    # Final axis (ax == dim - 1): fused 3-point shift + Fourier symbol multiply
    last_ax = dim - 1
    n_outer_last = int(math.prod(pw_shape[:-1]))
    n_ax_last = pw_shape[last_ax]
    cur_dtype = np.dtype(cur.dtype)

    def _launch_final(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_pw_axis_shift_sym",
            cur_dtype.str,
            sym_dtype.str,
            shift_dtype.str,
            out_dtype.str,
            n_in,
            n_out,
            bool(accumulate),
            kind,
            wg,
        )
        ex = _get_cached_executor(
            cache_owner,
            ctx,
            key,
            lambda: _make_pw_axis_shift_symbol_kernel(
                val_dtype=cur_dtype,
                sym_dtype=sym_dtype,
                shift_dtype=shift_dtype,
                out_dtype=out_dtype,
                n_in=n_in,
                n_out=n_out,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        if kind == "gpu":
            evt_, _ = ex(
                queue,
                pw_in=cur.reshape(n_boxes, n_in, n_k),
                symbol=sym_arr.reshape(n_out, n_in, n_k),
                pw_out=out_arr.reshape(n_boxes, n_out, n_k),
                shift_minus=sh_m[last_ax],
                shift_plus=sh_p[last_ax],
                nbr_minus=nb_m[last_ax],
                nbr_plus=nb_p[last_ax],
                n_boxes=n_boxes,
                n_k=n_k,
                n_ax=n_ax_last,
                n_in_dim=n_in,
                n_out_dim=n_out,
                wait_for=events,
            )
        else:
            evt_, _ = ex(
                queue,
                pw_in=cur.reshape(n_boxes, n_in, n_outer_last, n_ax_last),
                symbol=sym_arr.reshape(n_out, n_in, n_outer_last, n_ax_last),
                pw_out=out_arr.reshape(n_boxes, n_out, n_outer_last, n_ax_last),
                shift_minus=sh_m[last_ax],
                shift_plus=sh_p[last_ax],
                nbr_minus=nb_m[last_ax],
                nbr_plus=nb_p[last_ax],
                n_boxes=n_boxes,
                n_outer=n_outer_last,
                n_ax=n_ax_last,
                n_in_dim=n_in,
                n_out_dim=n_out,
                wait_for=events,
            )
        return evt_

    try:
        evt = _launch_final(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _launch_final("cpu", 1)
        else:
            raise

    _attach_event(out_arr, evt)
    return out_arr, evt


# ---------------------------------------------------------------------------
# Kernel 5: Box-DMK batched Sum-of-Gaussians (SOG) sweeps & Laplacian tail
# ---------------------------------------------------------------------------


def _make_sog_axis_sweep_kernel(
    *,
    val_dtype: np.dtype,
    is_first: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build 1D 3-neighbor batched SOG sweep kernel along one spatial axis."""
    m_in_expr = "0" if is_first else "m"
    m_in_dim: int | str = 1 if is_first else "n_m"
    tag = "first" if is_first else "mid"

    if transform_kind == "gpu":
        knl = lp.make_kernel(
            [
                "{[m, j]: 0 <= m < n_m and 0 <= j < n_work}",
                "{[p0, p1, p2]: 0 <= p0, p1, p2 < q}",
            ],
            f"""
            for m, j
                <> bt = j // n_q
                <> rem = j % n_q
                <> o = rem // q_inner
                <> rem2 = rem % q_inner
                <> i = rem2 // n_inner
                <> r = rem2 % n_inner
                <> nm = nbr_minus[bt]
                <> np_ = nbr_plus[bt]
                acc = 0 {{id=init_acc}}
                for p0
                    acc = acc + a0[m, i, p0] * x_in[{m_in_expr}, bt, o, p0, r] {{id=acc0, dep=init_acc}}
                end
                if nm >= 0
                    for p1
                        acc = acc + am[m, i, p1] * x_in[{m_in_expr}, nm, o, p1, r] {{id=accm, dep=acc0}}
                    end
                end
                if np_ >= 0
                    for p2
                        acc = acc + ap[m, i, p2] * x_in[{m_in_expr}, np_, o, p2, r] {{id=accp, dep=accm:acc0}}
                    end
                end
                x_out[m, j] = acc {{id=store, dep=accp:accm:acc0}}
            end
            """,
            [
                lp.GlobalArg(
                    "x_in",
                    val_dtype,
                    shape=(m_in_dim, "n_boxes", "n_outer", "q", "n_inner"),
                    offset=lp.auto,
                ),
                lp.GlobalArg("a0", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
                lp.GlobalArg("am", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
                lp.GlobalArg("ap", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
                lp.GlobalArg("nbr_minus", np.int32, shape=("n_boxes",), offset=lp.auto),
                lp.GlobalArg("nbr_plus", np.int32, shape=("n_boxes",), offset=lp.auto),
                lp.GlobalArg(
                    "x_out", val_dtype, shape=("n_m", "n_work"), offset=lp.auto
                ),
                lp.ValueArg(
                    "n_m, n_boxes, n_outer, q, n_inner, q_inner, n_q, n_work",
                    np.int32,
                ),
            ],
            temporary_variables={
                "acc": lp.TemporaryVariable("acc", dtype=val_dtype, shape=()),
            },
            name=f"box_dmk_sog_sweep_{tag}_gpu",
            lang_version=(2018, 2),
            assumptions="n_m >= 1 and n_work >= 1 and q >= 1",
        )
        knl = lp.split_iname(knl, "j", wg_size, outer_tag="g.0", inner_tag="l.0")
        knl = lp.tag_inames(knl, {"m": "g.1"})
        return knl

    knl = lp.make_kernel(
        [
            "{[bm, o, i, r]: 0 <= bm < n_bm and 0 <= o < n_outer and 0 <= i < q and 0 <= r < n_inner}",
            "{[p0, p1, p2]: 0 <= p0, p1, p2 < q}",
        ],
        f"""
        for bm
            <> m = bm // n_boxes
            <> bt = bm % n_boxes
            <> nm = nbr_minus[bt]
            <> np_ = nbr_plus[bt]
            for o, i, r
                acc = 0 {{id=init_acc}}
                for p0
                    acc = acc + a0[m, i, p0] * x_in[{m_in_expr}, bt, o, p0, r] {{id=acc0, dep=init_acc}}
                end
                if nm >= 0
                    for p1
                        acc = acc + am[m, i, p1] * x_in[{m_in_expr}, nm, o, p1, r] {{id=accm, dep=acc0}}
                    end
                end
                if np_ >= 0
                    for p2
                        acc = acc + ap[m, i, p2] * x_in[{m_in_expr}, np_, o, p2, r] {{id=accp, dep=accm:acc0}}
                    end
                end
                x_out[bm, o, i, r] = acc {{id=store, dep=accp:accm:acc0}}
            end
        end
        """,
        [
            lp.GlobalArg(
                "x_in",
                val_dtype,
                shape=(m_in_dim, "n_boxes", "n_outer", "q", "n_inner"),
                offset=lp.auto,
            ),
            lp.GlobalArg("a0", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
            lp.GlobalArg("am", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
            lp.GlobalArg("ap", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
            lp.GlobalArg("nbr_minus", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("nbr_plus", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg(
                "x_out",
                val_dtype,
                shape=("n_bm", "n_outer", "q", "n_inner"),
                offset=lp.auto,
            ),
            lp.ValueArg("n_bm, n_m, n_boxes, n_outer, q, n_inner", np.int32),
        ],
        temporary_variables={
            "acc": lp.TemporaryVariable("acc", dtype=val_dtype, shape=()),
        },
        name=f"box_dmk_sog_sweep_{tag}_cpu",
        lang_version=(2018, 2),
        assumptions="n_bm >= 1 and n_outer >= 1 and q >= 1 and n_inner >= 1",
    )
    return lp.tag_inames(knl, {"bm": "g.0"})


def _make_sog_axis_reduce_kernel(
    *,
    val_dtype: np.dtype,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build final-axis 3-neighbor SOG sweep fused with weighted reduction over ``m``."""
    if transform_kind == "gpu":
        store_stmt = (
            "x_out[j] = x_out[j] + total {id=store, dep=init_tot:acc_tot}"
            if accumulate
            else "x_out[j] = total {id=store, dep=init_tot:acc_tot}"
        )
        knl = lp.make_kernel(
            [
                "{[j]: 0 <= j < n_work}",
                "{[m]: 0 <= m < n_m}",
                "{[p0, p1, p2]: 0 <= p0, p1, p2 < q}",
            ],
            f"""
            for j
                <> bt = j // n_q
                <> rem = j % n_q
                <> o = rem // q
                <> i = rem % q
                <> nm = nbr_minus[bt]
                <> np_ = nbr_plus[bt]
                total = 0 {{id=init_tot}}
                for m
                    acc = 0 {{id=init_acc, dep=init_tot}}
                    for p0
                        acc = acc + a0[m, i, p0] * x_in[m, bt, o, p0] {{id=acc0, dep=init_acc}}
                    end
                    if nm >= 0
                        for p1
                            acc = acc + am[m, i, p1] * x_in[m, nm, o, p1] {{id=accm, dep=acc0}}
                        end
                    end
                    if np_ >= 0
                        for p2
                            acc = acc + ap[m, i, p2] * x_in[m, np_, o, p2] {{id=accp, dep=accm:acc0}}
                        end
                    end
                    total = total + c_weights[m] * acc {{id=acc_tot, dep=accp:accm:acc0}}
                end
                {store_stmt}
            end
            """,
            [
                lp.GlobalArg(
                    "x_in",
                    val_dtype,
                    shape=("n_m", "n_boxes", "n_outer", "q"),
                    offset=lp.auto,
                ),
                lp.GlobalArg("a0", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
                lp.GlobalArg("am", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
                lp.GlobalArg("ap", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
                lp.GlobalArg("c_weights", val_dtype, shape=("n_m",), offset=lp.auto),
                lp.GlobalArg("nbr_minus", np.int32, shape=("n_boxes",), offset=lp.auto),
                lp.GlobalArg("nbr_plus", np.int32, shape=("n_boxes",), offset=lp.auto),
                lp.GlobalArg("x_out", val_dtype, shape=("n_work",), offset=lp.auto),
                lp.ValueArg("n_m, n_boxes, n_outer, q, n_q, n_work", np.int32),
            ],
            temporary_variables={
                "total": lp.TemporaryVariable("total", dtype=val_dtype, shape=()),
                "acc": lp.TemporaryVariable("acc", dtype=val_dtype, shape=()),
            },
            name="box_dmk_sog_reduce_gpu",
            lang_version=(2018, 2),
            assumptions="n_work >= 1 and n_m >= 1 and q >= 1",
        )
        return lp.split_iname(knl, "j", wg_size, outer_tag="g.0", inner_tag="l.0")

    store_stmt = (
        "x_out[bt, o, i] = x_out[bt, o, i] + total {id=store, dep=init_tot:acc_tot}"
        if accumulate
        else "x_out[bt, o, i] = total {id=store, dep=init_tot:acc_tot}"
    )
    knl = lp.make_kernel(
        [
            "{[bt, o, i]: 0 <= bt < n_boxes and 0 <= o < n_outer and 0 <= i < q}",
            "{[m]: 0 <= m < n_m}",
            "{[p0, p1, p2]: 0 <= p0, p1, p2 < q}",
        ],
        f"""
        for bt
            <> nm = nbr_minus[bt]
            <> np_ = nbr_plus[bt]
            for o, i
                total = 0 {{id=init_tot}}
                for m
                    acc = 0 {{id=init_acc, dep=init_tot}}
                    for p0
                        acc = acc + a0[m, i, p0] * x_in[m, bt, o, p0] {{id=acc0, dep=init_acc}}
                    end
                    if nm >= 0
                        for p1
                            acc = acc + am[m, i, p1] * x_in[m, nm, o, p1] {{id=accm, dep=acc0}}
                        end
                    end
                    if np_ >= 0
                        for p2
                            acc = acc + ap[m, i, p2] * x_in[m, np_, o, p2] {{id=accp, dep=accm:acc0}}
                        end
                    end
                    total = total + c_weights[m] * acc {{id=acc_tot, dep=accp:accm:acc0}}
                end
                {store_stmt}
            end
        end
        """,
        [
            lp.GlobalArg(
                "x_in",
                val_dtype,
                shape=("n_m", "n_boxes", "n_outer", "q"),
                offset=lp.auto,
            ),
            lp.GlobalArg("a0", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
            lp.GlobalArg("am", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
            lp.GlobalArg("ap", val_dtype, shape=("n_m", "q", "q"), offset=lp.auto),
            lp.GlobalArg("c_weights", val_dtype, shape=("n_m",), offset=lp.auto),
            lp.GlobalArg("nbr_minus", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("nbr_plus", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg(
                "x_out", val_dtype, shape=("n_boxes", "n_outer", "q"), offset=lp.auto
            ),
            lp.ValueArg("n_m, n_boxes, n_outer, q", np.int32),
        ],
        temporary_variables={
            "total": lp.TemporaryVariable("total", dtype=val_dtype, shape=()),
            "acc": lp.TemporaryVariable("acc", dtype=val_dtype, shape=()),
        },
        name="box_dmk_sog_reduce_cpu",
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_outer >= 1 and q >= 1 and n_m >= 1",
    )
    return lp.tag_inames(knl, {"bt": "g.0"})


def box_dmk_directional_sog(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    a0_dev: cla.Array | np.ndarray,
    am_dev: cla.Array | np.ndarray,
    ap_dev: cla.Array | np.ndarray,
    c_weights_dev: cla.Array | np.ndarray,
    nbr_minus_dev: Sequence[cla.Array | np.ndarray],
    nbr_plus_dev: Sequence[cla.Array | np.ndarray],
    *,
    out_leaf_dev: cla.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate uniform-grid Box-DMK Sum-of-Gaussians via ``dim`` directional sweeps.

    Batches all ``M`` Gaussians across ``dim`` sequential 1D 3-neighbor sweeps
    (fusing the weighted sum over ``m`` into the final axis pass), executing in
    ``O(M * dim * 3 * q^{dim + 1})`` flops per box completely on device.

    :arg queue: OpenCL command queue.
    :arg f_leaf_dev: leaf density tensor of shape ``(n_leaves, *q_shape)`` in 2D or 3D.
    :arg a0_dev: self-box 1D Gaussian matrices of shape ``(M, q, q)``.
    :arg am_dev: ``-1`` neighbor (``c_t - c_s = +b``) 1D matrices of shape ``(M, q, q)``.
    :arg ap_dev: ``+1`` neighbor (``c_t - c_s = -b``) 1D matrices of shape ``(M, q, q)``.
    :arg c_weights_dev: scalar SOG weights of shape ``(M,)``.
    :arg nbr_minus_dev: ``dim`` ``int32`` neighbor index arrays of shape ``(n_leaves,)``.
    :arg nbr_plus_dev: ``dim`` ``int32`` neighbor index arrays of shape ``(n_leaves,)``.
    :arg out_leaf_dev: optional preallocated C-contiguous output of shape
        ``(n_leaves, *q_shape)`` that must not alias *f_leaf_dev* or any
        input matrix, weight, or neighbor buffer.
    :arg accumulate: if True, add into *out_leaf_dev* instead of overwriting.
    :arg max_batch_bytes: workspace cap per Gaussian chunk (bytes).
    :arg transform: Loopy transform selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional executor cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :returns: ``(out_leaf_dev, event)``.
    """
    f_arr = _as_contiguous_dev(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = _as_contiguous_dev(queue, a0_dev, wait_for=wait_for)
    am_arr = _as_contiguous_dev(queue, am_dev, wait_for=wait_for)
    ap_arr = _as_contiguous_dev(queue, ap_dev, wait_for=wait_for)
    cw_arr = _as_contiguous_dev(queue, c_weights_dev, wait_for=wait_for)
    nb_m = [_as_contiguous_dev(queue, arr, wait_for=wait_for) for arr in nbr_minus_dev]
    nb_p = [_as_contiguous_dev(queue, arr, wait_for=wait_for) for arr in nbr_plus_dev]

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}")
    q = q_shape[0]
    n_q = q**dim

    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}")
    n_m = int(a0_arr.shape[0])
    if am_arr.shape != (n_m, q, q) or ap_arr.shape != (n_m, q, q):
        raise ValueError("a0_dev, am_dev, and ap_dev must share shape (M, q, q)")
    if cw_arr.shape != (n_m,):
        raise ValueError(f"c_weights_dev must have shape ({n_m},), got {cw_arr.shape}")
    if len(nb_m) != dim or len(nb_p) != dim:
        raise ValueError(f"expected {dim} neighbor arrays for {dim}D directional SOG")
    for ax in range(dim):
        if nb_m[ax].shape != (n_leaves,) or nb_p[ax].shape != (n_leaves,):
            raise ValueError(f"axis {ax} neighbor arrays must have shape ({n_leaves},)")

    val_dtype = np.dtype(f_arr.dtype)
    if (
        np.dtype(a0_arr.dtype) != val_dtype
        or np.dtype(am_arr.dtype) != val_dtype
        or np.dtype(ap_arr.dtype) != val_dtype
        or np.dtype(cw_arr.dtype) != val_dtype
    ):
        raise ValueError("all floating-point inputs to box_dmk_directional_sog must share dtype")

    if out_leaf_dev is not None:
        if not isinstance(out_leaf_dev, cla.Array):
            raise TypeError("out_leaf_dev must be a pyopencl.array.Array")
        if not out_leaf_dev.flags.c_contiguous:
            raise ValueError("out_leaf_dev must be C-contiguous")
        if out_leaf_dev.shape != f_arr.shape or np.dtype(out_leaf_dev.dtype) != val_dtype:
            raise ValueError(
                f"out_leaf_dev shape/dtype ({out_leaf_dev.shape}, {out_leaf_dev.dtype}) "
                f"does not match ({f_arr.shape}, {val_dtype})"
            )
        if any(
            _arrays_overlap(out_leaf_dev, arr)
            for arr in (f_arr, a0_arr, am_arr, ap_arr, cw_arr, *nb_m, *nb_p)
        ):
            raise ValueError(
                "out_leaf_dev must not overlap f_leaf_dev, matrices, weights, or neighbor buffers"
            )
        out_arr = out_leaf_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_leaf_dev to be provided")
        out_arr = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)

    events = _collect_events(
        wait_for, f_arr, a0_arr, am_arr, ap_arr, cw_arr, out_arr, *nb_m, *nb_p
    )
    if n_leaves == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            out_arr.fill(0, queue=queue, wait_for=events)
            events = _collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    bytes_per_m = max(1, n_leaves * n_q * val_dtype.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))

    buf_a = cla.empty(
        queue, (m_chunk, n_leaves, *q_shape), dtype=val_dtype, allocator=allocator
    )
    buf_b = (
        cla.empty(
            queue, (m_chunk, n_leaves, *q_shape), dtype=val_dtype, allocator=allocator
        )
        if dim > 2
        else None
    )

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        a0_sub = a0_arr[m_start:m_end]
        am_sub = am_arr[m_start:m_end]
        ap_sub = ap_arr[m_start:m_end]
        cw_sub = cw_arr[m_start:m_end]
        cur: cla.Array = f_arr

        # Passes 0 .. dim - 2
        for ax in range(dim - 1):
            is_first = ax == 0
            n_outer = q**ax
            n_inner = q ** (dim - 1 - ax)
            q_inner = q * n_inner
            n_work = n_leaves * n_q
            n_bm = mc * n_leaves
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            assert dst is not None

            def _launch_sweep(
                kind: str,
                wg: int,
                *,
                _is_first=is_first,
                _cur=cur,
                _dst=dst,
                _ax=ax,
                _mc=mc,
                _n_outer=n_outer,
                _n_inner=n_inner,
                _q_inner=q_inner,
                _n_work=n_work,
                _n_bm=n_bm,
                _a0=a0_sub,
                _am=am_sub,
                _ap=ap_sub,
                _evts=events,
            ) -> cl.Event:
                key = ("box_dmk_sog_sweep", val_dtype.str, bool(_is_first), kind, wg)
                ex = _get_cached_executor(
                    cache_owner,
                    ctx,
                    key,
                    lambda: _make_sog_axis_sweep_kernel(
                        val_dtype=val_dtype,
                        is_first=_is_first,
                        transform_kind=kind,
                        wg_size=wg,
                    ),
                )
                m_in_dim = 1 if _is_first else _mc
                x_in_view = _cur.reshape(m_in_dim, n_leaves, _n_outer, q, _n_inner)
                if kind == "gpu":
                    evt_, _ = ex(
                        queue,
                        x_in=x_in_view,
                        a0=_a0,
                        am=_am,
                        ap=_ap,
                        nbr_minus=nb_m[_ax],
                        nbr_plus=nb_p[_ax],
                        x_out=_dst.reshape(_mc, _n_work),
                        n_m=_mc,
                        n_boxes=n_leaves,
                        n_outer=_n_outer,
                        q=q,
                        n_inner=_n_inner,
                        q_inner=_q_inner,
                        n_q=n_q,
                        n_work=_n_work,
                        wait_for=_evts,
                    )
                else:
                    evt_, _ = ex(
                        queue,
                        x_in=x_in_view,
                        a0=_a0,
                        am=_am,
                        ap=_ap,
                        nbr_minus=nb_m[_ax],
                        nbr_plus=nb_p[_ax],
                        x_out=_dst.reshape(_n_bm, _n_outer, q, _n_inner),
                        n_bm=_n_bm,
                        n_m=_mc,
                        n_boxes=n_leaves,
                        n_outer=_n_outer,
                        q=q,
                        n_inner=_n_inner,
                        wait_for=_evts,
                    )
                return evt_

            try:
                last_evt = _launch_sweep(transform_kind, wg_size)
            except cl.LogicError as exc:
                if (
                    transform_kind == "gpu"
                    and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
                ):
                    last_evt = _launch_sweep("cpu", 1)
                else:
                    raise
            cur = dst
            events = [last_evt]

        # Final axis (ax == dim - 1) fused with weighted reduction over m
        last_ax = dim - 1
        n_outer_last = q ** (dim - 1)
        n_work_last = n_leaves * n_q
        use_accum = bool(accumulate) or (m_start > 0)

        def _launch_reduce(
            kind: str,
            wg: int,
            *,
            _cur=cur,
            _mc=mc,
            _use_accum=use_accum,
            _a0=a0_sub,
            _am=am_sub,
            _ap=ap_sub,
            _cw=cw_sub,
            _evts=events,
        ) -> cl.Event:
            key = ("box_dmk_sog_reduce", val_dtype.str, bool(_use_accum), kind, wg)
            ex = _get_cached_executor(
                cache_owner,
                ctx,
                key,
                lambda: _make_sog_axis_reduce_kernel(
                    val_dtype=val_dtype,
                    accumulate=_use_accum,
                    transform_kind=kind,
                    wg_size=wg,
                ),
            )
            x_in_view = _cur.reshape(_mc, n_leaves, n_outer_last, q)
            if kind == "gpu":
                evt_, _ = ex(
                    queue,
                    x_in=x_in_view,
                    a0=_a0,
                    am=_am,
                    ap=_ap,
                    c_weights=_cw,
                    nbr_minus=nb_m[last_ax],
                    nbr_plus=nb_p[last_ax],
                    x_out=out_arr.reshape(n_work_last),
                    n_m=_mc,
                    n_boxes=n_leaves,
                    n_outer=n_outer_last,
                    q=q,
                    n_q=n_q,
                    n_work=n_work_last,
                    wait_for=_evts,
                )
            else:
                evt_, _ = ex(
                    queue,
                    x_in=x_in_view,
                    a0=_a0,
                    am=_am,
                    ap=_ap,
                    c_weights=_cw,
                    nbr_minus=nb_m[last_ax],
                    nbr_plus=nb_p[last_ax],
                    x_out=out_arr.reshape(n_leaves, n_outer_last, q),
                    n_m=_mc,
                    n_boxes=n_leaves,
                    n_outer=n_outer_last,
                    q=q,
                    wait_for=_evts,
                )
            return evt_

        try:
            last_evt = _launch_reduce(transform_kind, wg_size)
        except cl.LogicError as exc:
            if (
                transform_kind == "gpu"
                and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
            ):
                last_evt = _launch_reduce("cpu", 1)
            else:
                raise
        events = [last_evt]

    assert last_evt is not None
    _attach_event(out_arr, last_evt)
    return out_arr, last_evt


def _make_csr_sog_axis_kernel(
    *,
    val_dtype: np.dtype,
    is_first: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build 1D separable pair contraction kernel for adaptive CSR Box-DMK SOG."""
    tag = "first" if is_first else "mid"
    if is_first:
        in_arg = lp.GlobalArg(
            "x_in",
            val_dtype,
            shape=("n_boxes", "n_outer", "q", "n_inner"),
            offset=lp.auto,
        )
        src_read = "x_in[pair_sbox[p_idx], o, p, r]"
        extra_args = [
            lp.GlobalArg("pair_sbox", np.int32, shape=("n_pairs",), offset=lp.auto),
            lp.ValueArg("n_boxes", np.int32),
        ]
    else:
        in_arg = lp.GlobalArg(
            "x_in",
            val_dtype,
            shape=("n_m", "n_pairs", "n_outer", "q", "n_inner"),
            offset=lp.auto,
        )
        src_read = "x_in[m, p_idx, o, p, r]"
        extra_args = []

    if transform_kind == "gpu":
        knl = lp.make_kernel(
            [
                "{[m, j]: 0 <= m < n_m and 0 <= j < n_work}",
                "{[p]: 0 <= p < q}",
            ],
            f"""
            for m, j
                <> p_idx = j // n_q
                <> rem = j % n_q
                <> o = rem // q_inner
                <> rem2 = rem % q_inner
                <> i = rem2 // n_inner
                <> r = rem2 % n_inner
                <> mid = pair_mat_id[p_idx]
                x_out[m, j] = sum(p, mats_1d[m, mid, i, p] * {src_read})
            end
            """,
            [
                in_arg,
                lp.GlobalArg(
                    "mats_1d",
                    val_dtype,
                    shape=("n_m", "n_cases", "q", "q"),
                    offset=lp.auto,
                ),
                lp.GlobalArg("pair_mat_id", np.int32, shape=("n_pairs",), offset=lp.auto),
                lp.GlobalArg(
                    "x_out", val_dtype, shape=("n_m", "n_work"), offset=lp.auto
                ),
                lp.ValueArg(
                    "n_cases, n_m, n_pairs, n_outer, q, n_inner, q_inner, n_q, n_work",
                    np.int32,
                ),
                *extra_args,
            ],
            name=f"box_dmk_csr_sog_axis_{tag}_gpu",
            lang_version=(2018, 2),
            assumptions="n_m >= 1 and n_work >= 1 and q >= 1",
        )
        knl = lp.split_iname(knl, "j", wg_size, outer_tag="g.0", inner_tag="l.0")
        knl = lp.tag_inames(knl, {"m": "g.1"})
        return knl

    knl = lp.make_kernel(
        [
            "{[mp, o, i, r]: 0 <= mp < n_mp and 0 <= o < n_outer and 0 <= i < q and 0 <= r < n_inner}",
            "{[p]: 0 <= p < q}",
        ],
        f"""
        for mp
            <> m = mp // n_pairs
            <> p_idx = mp % n_pairs
            <> mid = pair_mat_id[p_idx]
            for o, i, r
                x_out[mp, o, i, r] = sum(p, mats_1d[m, mid, i, p] * {src_read})
            end
        end
        """,
        [
            in_arg,
            lp.GlobalArg(
                "mats_1d",
                val_dtype,
                shape=("n_m", "n_cases", "q", "q"),
                offset=lp.auto,
            ),
            lp.GlobalArg("pair_mat_id", np.int32, shape=("n_pairs",), offset=lp.auto),
            lp.GlobalArg(
                "x_out",
                val_dtype,
                shape=("n_mp", "n_outer", "q", "n_inner"),
                offset=lp.auto,
            ),
            lp.ValueArg(
                "n_mp, n_cases, n_m, n_pairs, n_outer, q, n_inner", np.int32
            ),
            *extra_args,
        ],
        name=f"box_dmk_csr_sog_axis_{tag}_cpu",
        lang_version=(2018, 2),
        assumptions="n_mp >= 1 and n_outer >= 1 and q >= 1 and n_inner >= 1",
    )
    return lp.tag_inames(knl, {"mp": "g.0"})


def _make_csr_sog_reduce_kernel(
    *,
    val_dtype: np.dtype,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build CSR reduction over List 1 pairs and SOG terms into target leaves."""
    if transform_kind == "gpu":
        store_stmt = (
            "x_out[j] = x_out[j] + acc {id=store, dep=init_acc:accum}"
            if accumulate
            else "x_out[j] = acc {id=store, dep=init_acc:accum}"
        )
        knl = lp.make_kernel(
            [
                "{[j]: 0 <= j < n_work}",
                "{[p_idx]: p_start <= p_idx < p_end}",
                "{[m]: 0 <= m < n_m}",
            ],
            f"""
            for j
                <> bt = j // n_q
                <> ni = j % n_q
                <> p_start = csr_starts[bt]
                <> p_end = csr_starts[bt + 1]
                acc = 0 {{id=init_acc}}
                for p_idx
                    <> lid = pair_lev[p_idx]
                    for m
                        acc = acc + lev_weights[m, lid] * pair_vals[m, p_idx, ni] {{id=accum, dep=init_acc}}
                    end
                end
                {store_stmt}
            end
            """,
            [
                lp.GlobalArg(
                    "pair_vals",
                    val_dtype,
                    shape=("n_m", "n_pairs", "n_q"),
                    offset=lp.auto,
                ),
                lp.GlobalArg(
                    "lev_weights", val_dtype, shape=("n_m", "n_levs"), offset=lp.auto
                ),
                lp.GlobalArg(
                    "csr_starts", np.int32, shape=("n_boxes + 1",), offset=lp.auto
                ),
                lp.GlobalArg("pair_lev", np.int32, shape=("n_pairs",), offset=lp.auto),
                lp.GlobalArg("x_out", val_dtype, shape=("n_work",), offset=lp.auto),
                lp.ValueArg("n_m, n_levs, n_boxes, n_pairs, n_q, n_work", np.int32),
            ],
            temporary_variables={
                "acc": lp.TemporaryVariable("acc", dtype=val_dtype, shape=()),
            },
            name="box_dmk_csr_sog_reduce_gpu",
            lang_version=(2018, 2),
            assumptions="n_work >= 1 and n_m >= 1",
        )
        return lp.split_iname(knl, "j", wg_size, outer_tag="g.0", inner_tag="l.0")

    store_stmt = (
        "x_out[bt, ni] = x_out[bt, ni] + acc {id=store, dep=init_acc:accum}"
        if accumulate
        else "x_out[bt, ni] = acc {id=store, dep=init_acc:accum}"
    )
    knl = lp.make_kernel(
        [
            "{[bt, ni]: 0 <= bt < n_boxes and 0 <= ni < n_q}",
            "{[p_idx]: p_start <= p_idx < p_end}",
            "{[m]: 0 <= m < n_m}",
        ],
        f"""
        for bt
            <> p_start = csr_starts[bt]
            <> p_end = csr_starts[bt + 1]
            for ni
                acc = 0 {{id=init_acc}}
                for p_idx
                    <> lid = pair_lev[p_idx]
                    for m
                        acc = acc + lev_weights[m, lid] * pair_vals[m, p_idx, ni] {{id=accum, dep=init_acc}}
                    end
                end
                {store_stmt}
            end
        end
        """,
        [
            lp.GlobalArg(
                "pair_vals",
                val_dtype,
                shape=("n_m", "n_pairs", "n_q"),
                offset=lp.auto,
            ),
            lp.GlobalArg(
                "lev_weights", val_dtype, shape=("n_m", "n_levs"), offset=lp.auto
            ),
            lp.GlobalArg(
                "csr_starts", np.int32, shape=("n_boxes + 1",), offset=lp.auto
            ),
            lp.GlobalArg("pair_lev", np.int32, shape=("n_pairs",), offset=lp.auto),
            lp.GlobalArg("x_out", val_dtype, shape=("n_boxes", "n_q"), offset=lp.auto),
            lp.ValueArg("n_m, n_levs, n_boxes, n_pairs, n_q", np.int32),
        ],
        temporary_variables={
            "acc": lp.TemporaryVariable("acc", dtype=val_dtype, shape=()),
        },
        name="box_dmk_csr_sog_reduce_cpu",
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_q >= 1 and n_m >= 1",
    )
    return lp.tag_inames(knl, {"bt": "g.0"})


def box_dmk_csr_sog(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    mats_1d_dev: cla.Array | np.ndarray,
    lev_weights_dev: cla.Array | np.ndarray,
    csr_starts_dev: cla.Array | np.ndarray,
    pair_sbox_dev: cla.Array | np.ndarray,
    pair_lev_dev: cla.Array | np.ndarray,
    pair_mat_ids_dev: cla.Array | np.ndarray,
    *,
    out_leaf_dev: cla.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians completely on device.

    :arg queue: OpenCL command queue.
    :arg f_leaf_dev: leaf density tensor of shape ``(n_leaves, *q_shape)`` in 2D or 3D.
    :arg mats_1d_dev: 1D Gaussian box-integral matrices of shape ``(M, n_cases, q, q)``.
    :arg lev_weights_dev: per-level scalar weights of shape ``(M, n_levs)``.
    :arg csr_starts_dev: ``int32`` CSR offsets of shape ``(n_leaves + 1,)``.
    :arg pair_sbox_dev: ``int32`` source leaf indices of shape ``(n_pairs,)``.
    :arg pair_lev_dev: ``int32`` level-weight indices of shape ``(n_pairs,)``.
    :arg pair_mat_ids_dev: ``int32`` per-axis 1D matrix case indices of shape
        ``(dim, n_pairs)``.
    :arg out_leaf_dev: optional preallocated C-contiguous output of shape
        ``(n_leaves, *q_shape)`` that must not alias *f_leaf_dev* or any
        input matrix, weight, or CSR buffer.
    :arg accumulate: if True, add into *out_leaf_dev* instead of overwriting.
    :arg max_batch_bytes: workspace cap per Gaussian chunk (bytes).
    :arg transform: Loopy transform selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional executor cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :returns: ``(out_leaf_dev, event)``.
    """
    f_arr = _as_contiguous_dev(queue, f_leaf_dev, wait_for=wait_for)
    mats_arr = _as_contiguous_dev(queue, mats_1d_dev, wait_for=wait_for)
    lw_arr = _as_contiguous_dev(queue, lev_weights_dev, wait_for=wait_for)
    starts_arr = _as_contiguous_dev(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = _as_contiguous_dev(queue, pair_sbox_dev, wait_for=wait_for)
    plev_arr = _as_contiguous_dev(queue, pair_lev_dev, wait_for=wait_for)
    pmids_arr = _as_contiguous_dev(queue, pair_mat_ids_dev, wait_for=wait_for)

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}")
    q = q_shape[0]
    n_q = q**dim

    if mats_arr.ndim != 4 or mats_arr.shape[2:] != (q, q):
        raise ValueError(
            f"mats_1d_dev must have shape (M, n_cases, {q}, {q}), got {mats_arr.shape}"
        )
    n_m, n_cases = int(mats_arr.shape[0]), int(mats_arr.shape[1])
    if lw_arr.ndim != 2 or int(lw_arr.shape[0]) != n_m:
        raise ValueError(
            f"lev_weights_dev must have shape ({n_m}, n_levs), got {lw_arr.shape}"
        )
    n_levs = int(lw_arr.shape[1])
    if starts_arr.shape != (n_leaves + 1,):
        raise ValueError(
            f"csr_starts_dev must have shape ({n_leaves + 1},), got {starts_arr.shape}"
        )
    n_pairs = int(sbox_arr.shape[0])
    if plev_arr.shape != (n_pairs,) or pmids_arr.shape != (dim, n_pairs):
        raise ValueError(
            f"pair_lev_dev ({plev_arr.shape}) or pair_mat_ids_dev ({pmids_arr.shape}) "
            f"incompatible with dim={dim}, n_pairs={n_pairs}"
        )

    val_dtype = np.dtype(f_arr.dtype)
    if np.dtype(mats_arr.dtype) != val_dtype or np.dtype(lw_arr.dtype) != val_dtype:
        raise ValueError("floating-point inputs to box_dmk_csr_sog must share dtype")

    if out_leaf_dev is not None:
        if not isinstance(out_leaf_dev, cla.Array):
            raise TypeError("out_leaf_dev must be a pyopencl.array.Array")
        if not out_leaf_dev.flags.c_contiguous:
            raise ValueError("out_leaf_dev must be C-contiguous")
        if out_leaf_dev.shape != f_arr.shape or np.dtype(out_leaf_dev.dtype) != val_dtype:
            raise ValueError(
                f"out_leaf_dev shape/dtype ({out_leaf_dev.shape}, {out_leaf_dev.dtype}) "
                f"does not match ({f_arr.shape}, {val_dtype})"
            )
        if any(
            _arrays_overlap(out_leaf_dev, arr)
            for arr in (
                f_arr,
                mats_arr,
                lw_arr,
                starts_arr,
                sbox_arr,
                plev_arr,
                pmids_arr,
            )
        ):
            raise ValueError(
                "out_leaf_dev must not overlap f_leaf_dev, matrices, weights, or CSR buffers"
            )
        out_arr = out_leaf_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_leaf_dev to be provided")
        out_arr = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)

    events = _collect_events(
        wait_for, f_arr, mats_arr, lw_arr, starts_arr, sbox_arr, plev_arr, pmids_arr, out_arr
    )
    if n_leaves == 0 or n_pairs == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            out_arr.fill(0, queue=queue, wait_for=events)
            events = _collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    bytes_per_m = max(1, n_pairs * n_q * val_dtype.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))

    buf_a = cla.empty(
        queue, (m_chunk, n_pairs, *q_shape), dtype=val_dtype, allocator=allocator
    )
    buf_b = cla.empty(
        queue, (m_chunk, n_pairs, *q_shape), dtype=val_dtype, allocator=allocator
    )

    # Pre-split contiguous per-axis pair_mat_ids views
    pmids_ax = [pmids_arr[ax] for ax in range(dim)]

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        # Contiguous zero-copy device slices along leading Gaussian axis
        mats_sub = mats_arr[m_start:m_end]
        lw_sub = lw_arr[m_start:m_end]

        cur: cla.Array = f_arr
        for ax in range(dim):
            is_first = ax == 0
            n_outer = q**ax
            n_inner = q ** (dim - 1 - ax)
            q_inner = q * n_inner
            n_work = n_pairs * n_q
            n_mp = mc * n_pairs
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]

            def _launch_ax(
                kind: str,
                wg: int,
                *,
                _is_first=is_first,
                _cur=cur,
                _dst=dst,
                _ax=ax,
                _mc=mc,
                _n_outer=n_outer,
                _n_inner=n_inner,
                _q_inner=q_inner,
                _n_work=n_work,
                _n_mp=n_mp,
                _mats=mats_sub,
                _evts=events,
            ) -> cl.Event:
                key = ("box_dmk_csr_sog_axis", val_dtype.str, bool(_is_first), kind, wg)
                ex = _get_cached_executor(
                    cache_owner,
                    ctx,
                    key,
                    lambda: _make_csr_sog_axis_kernel(
                        val_dtype=val_dtype,
                        is_first=_is_first,
                        transform_kind=kind,
                        wg_size=wg,
                    ),
                )
                kwargs: dict[str, Any] = {
                    "mats_1d": _mats,
                    "pair_mat_id": pmids_ax[_ax],
                    "n_cases": n_cases,
                    "n_m": _mc,
                    "n_pairs": n_pairs,
                    "n_outer": _n_outer,
                    "q": q,
                    "n_inner": _n_inner,
                    "wait_for": _evts,
                }
                if _is_first:
                    kwargs["x_in"] = _cur.reshape(n_leaves, _n_outer, q, _n_inner)
                    kwargs["pair_sbox"] = sbox_arr
                    kwargs["n_boxes"] = n_leaves
                else:
                    kwargs["x_in"] = _cur.reshape(_mc, n_pairs, _n_outer, q, _n_inner)
                if kind == "gpu":
                    kwargs["x_out"] = _dst.reshape(_mc, _n_work)
                    kwargs["q_inner"] = _q_inner
                    kwargs["n_q"] = n_q
                    kwargs["n_work"] = _n_work
                else:
                    kwargs["x_out"] = _dst.reshape(_n_mp, _n_outer, q, _n_inner)
                    kwargs["n_mp"] = _n_mp
                evt_, _ = ex(queue, **kwargs)
                return evt_

            try:
                last_evt = _launch_ax(transform_kind, wg_size)
            except cl.LogicError as exc:
                if (
                    transform_kind == "gpu"
                    and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
                ):
                    last_evt = _launch_ax("cpu", 1)
                else:
                    raise
            cur = dst
            events = [last_evt]

        # CSR reduce over pairs & Gaussians into target leaves
        use_accum = bool(accumulate) or (m_start > 0)
        n_work_out = n_leaves * n_q

        def _launch_red(
            kind: str,
            wg: int,
            *,
            _cur=cur,
            _mc=mc,
            _lw=lw_sub,
            _use_accum=use_accum,
            _evts=events,
        ) -> cl.Event:
            key = ("box_dmk_csr_sog_reduce", val_dtype.str, bool(_use_accum), kind, wg)
            ex = _get_cached_executor(
                cache_owner,
                ctx,
                key,
                lambda: _make_csr_sog_reduce_kernel(
                    val_dtype=val_dtype,
                    accumulate=_use_accum,
                    transform_kind=kind,
                    wg_size=wg,
                ),
            )
            pvals = _cur.reshape(_mc, n_pairs, n_q)
            if kind == "gpu":
                evt_, _ = ex(
                    queue,
                    pair_vals=pvals,
                    lev_weights=_lw,
                    csr_starts=starts_arr,
                    pair_lev=plev_arr,
                    x_out=out_arr.reshape(n_work_out),
                    n_m=_mc,
                    n_levs=n_levs,
                    n_boxes=n_leaves,
                    n_pairs=n_pairs,
                    n_q=n_q,
                    n_work=n_work_out,
                    wait_for=_evts,
                )
            else:
                evt_, _ = ex(
                    queue,
                    pair_vals=pvals,
                    lev_weights=_lw,
                    csr_starts=starts_arr,
                    pair_lev=plev_arr,
                    x_out=out_arr.reshape(n_leaves, n_q),
                    n_m=_mc,
                    n_levs=n_levs,
                    n_boxes=n_leaves,
                    n_pairs=n_pairs,
                    n_q=n_q,
                    wait_for=_evts,
                )
            return evt_

        try:
            last_evt = _launch_red(transform_kind, wg_size)
        except cl.LogicError as exc:
            if (
                transform_kind == "gpu"
                and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
            ):
                last_evt = _launch_red("cpu", 1)
            else:
                raise
        events = [last_evt]

    assert last_evt is not None
    _attach_event(out_arr, last_evt)
    return out_arr, last_evt


def _make_leaf_laplacian_step_kernel(
    *,
    dim: int,
    val_dtype: np.dtype,
    add_self: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build fused leaf-box Laplacian + asymptotic tail accumulation kernel."""
    if dim not in (2, 3):
        raise ValueError(f"box_dmk_apply_laplacian_tail supports dim=2 or 3, got {dim}")
    tag = "self" if add_self else "step"

    extra_args = (
        [lp.GlobalArg("gamma_self", val_dtype, shape=("n_boxes",), offset=lp.auto)]
        if add_self
        else []
    )
    if dim == 2:
        shape_nd: tuple[str, ...] = ("n_boxes", "q", "q")
        if transform_kind == "gpu":
            idx_code = """
                <> bt = j // n_q
                <> rem = j % n_q
                <> i0 = rem // q
                <> i1 = rem % q
            """
            lap_expr = (
                "inv_h2[bt] * ("
                "sum(p0, d2[i0, p0] * x_in[bt, p0, i1]) "
                "+ sum(p1, d2[i1, p1] * x_in[bt, i0, p1]))"
            )
            self_term = "gamma_self[bt] * x_in[bt, i0, i1] + " if add_self else ""
            knl = lp.make_kernel(
                [
                    "{[j]: 0 <= j < n_work}",
                    "{[p0, p1]: 0 <= p0, p1 < q}",
                ],
                f"""
                for j
                    {idx_code}
                    <> lap = {lap_expr}
                    lap_out[j] = lap
                    u_out[j] = u_out[j] + {self_term}gamma_lap[bt] * lap
                end
                """,
                [
                    lp.GlobalArg("x_in", val_dtype, shape=shape_nd, offset=lp.auto),
                    lp.GlobalArg("d2", val_dtype, shape=("q", "q"), offset=lp.auto),
                    lp.GlobalArg("inv_h2", val_dtype, shape=("n_boxes",), offset=lp.auto),
                    lp.GlobalArg("gamma_lap", val_dtype, shape=("n_boxes",), offset=lp.auto),
                    *extra_args,
                    lp.GlobalArg("lap_out", val_dtype, shape=("n_work",), offset=lp.auto),
                    lp.GlobalArg("u_out", val_dtype, shape=("n_work",), offset=lp.auto),
                    lp.ValueArg("n_boxes, q, n_q, n_work", np.int32),
                ],
                name=f"box_dmk_laplacian_2d_{tag}_gpu",
                lang_version=(2018, 2),
                assumptions="n_work >= 1 and q >= 1",
            )
            return lp.split_iname(knl, "j", wg_size, outer_tag="g.0", inner_tag="l.0")

        lap_expr = (
            "ih2 * ("
            "sum(p0, d2[i0, p0] * x_in[bt, p0, i1]) "
            "+ sum(p1, d2[i1, p1] * x_in[bt, i0, p1]))"
        )
        self_term = "gs * x_in[bt, i0, i1] + " if add_self else ""
        gs_decl = "<> gs = gamma_self[bt]" if add_self else ""
        knl = lp.make_kernel(
            [
                "{[bt, i0, i1]: 0 <= bt < n_boxes and 0 <= i0 < q and 0 <= i1 < q}",
                "{[p0, p1]: 0 <= p0, p1 < q}",
            ],
            f"""
            for bt
                <> ih2 = inv_h2[bt]
                <> gl = gamma_lap[bt]
                {gs_decl}
                for i0, i1
                    <> lap = {lap_expr}
                    lap_out[bt, i0, i1] = lap
                    u_out[bt, i0, i1] = u_out[bt, i0, i1] + {self_term}gl * lap
                end
            end
            """,
            [
                lp.GlobalArg("x_in", val_dtype, shape=shape_nd, offset=lp.auto),
                lp.GlobalArg("d2", val_dtype, shape=("q", "q"), offset=lp.auto),
                lp.GlobalArg("inv_h2", val_dtype, shape=("n_boxes",), offset=lp.auto),
                lp.GlobalArg("gamma_lap", val_dtype, shape=("n_boxes",), offset=lp.auto),
                *extra_args,
                lp.GlobalArg("lap_out", val_dtype, shape=shape_nd, offset=lp.auto),
                lp.GlobalArg("u_out", val_dtype, shape=shape_nd, offset=lp.auto),
                lp.ValueArg("n_boxes, q", np.int32),
            ],
            name=f"box_dmk_laplacian_2d_{tag}_cpu",
            lang_version=(2018, 2),
            assumptions="n_boxes >= 1 and q >= 1",
        )
        return lp.tag_inames(knl, {"bt": "g.0"})

    # 3D Laplacian
    shape_nd = ("n_boxes", "q", "q", "q")
    if transform_kind == "gpu":
        idx_code = """
            <> bt = j // n_q
            <> rem = j % n_q
            <> i0 = rem // q2
            <> rem2 = rem % q2
            <> i1 = rem2 // q
            <> i2 = rem2 % q
        """
        lap_expr = (
            "inv_h2[bt] * ("
            "sum(p0, d2[i0, p0] * x_in[bt, p0, i1, i2]) "
            "+ sum(p1, d2[i1, p1] * x_in[bt, i0, p1, i2]) "
            "+ sum(p2, d2[i2, p2] * x_in[bt, i0, i1, p2]))"
        )
        self_term = "gamma_self[bt] * x_in[bt, i0, i1, i2] + " if add_self else ""
        knl = lp.make_kernel(
            [
                "{[j]: 0 <= j < n_work}",
                "{[p0, p1, p2]: 0 <= p0, p1, p2 < q}",
            ],
            f"""
            for j
                {idx_code}
                <> lap = {lap_expr}
                lap_out[j] = lap
                u_out[j] = u_out[j] + {self_term}gamma_lap[bt] * lap
            end
            """,
            [
                lp.GlobalArg("x_in", val_dtype, shape=shape_nd, offset=lp.auto),
                lp.GlobalArg("d2", val_dtype, shape=("q", "q"), offset=lp.auto),
                lp.GlobalArg("inv_h2", val_dtype, shape=("n_boxes",), offset=lp.auto),
                lp.GlobalArg("gamma_lap", val_dtype, shape=("n_boxes",), offset=lp.auto),
                *extra_args,
                lp.GlobalArg("lap_out", val_dtype, shape=("n_work",), offset=lp.auto),
                lp.GlobalArg("u_out", val_dtype, shape=("n_work",), offset=lp.auto),
                lp.ValueArg("n_boxes, q, q2, n_q, n_work", np.int32),
            ],
            name=f"box_dmk_laplacian_3d_{tag}_gpu",
            lang_version=(2018, 2),
            assumptions="n_work >= 1 and q >= 1",
        )
        return lp.split_iname(knl, "j", wg_size, outer_tag="g.0", inner_tag="l.0")

    lap_expr = (
        "ih2 * ("
        "sum(p0, d2[i0, p0] * x_in[bt, p0, i1, i2]) "
        "+ sum(p1, d2[i1, p1] * x_in[bt, i0, p1, i2]) "
        "+ sum(p2, d2[i2, p2] * x_in[bt, i0, i1, p2]))"
    )
    self_term = "gs * x_in[bt, i0, i1, i2] + " if add_self else ""
    gs_decl = "<> gs = gamma_self[bt]" if add_self else ""
    knl = lp.make_kernel(
        [
            "{[bt, i0, i1, i2]: 0 <= bt < n_boxes and 0 <= i0 < q and 0 <= i1 < q and 0 <= i2 < q}",
            "{[p0, p1, p2]: 0 <= p0, p1, p2 < q}",
        ],
        f"""
        for bt
            <> ih2 = inv_h2[bt]
            <> gl = gamma_lap[bt]
            {gs_decl}
            for i0, i1, i2
                <> lap = {lap_expr}
                lap_out[bt, i0, i1, i2] = lap
                u_out[bt, i0, i1, i2] = u_out[bt, i0, i1, i2] + {self_term}gl * lap
            end
        end
        """,
        [
            lp.GlobalArg("x_in", val_dtype, shape=shape_nd, offset=lp.auto),
            lp.GlobalArg("d2", val_dtype, shape=("q", "q"), offset=lp.auto),
            lp.GlobalArg("inv_h2", val_dtype, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("gamma_lap", val_dtype, shape=("n_boxes",), offset=lp.auto),
            *extra_args,
            lp.GlobalArg("lap_out", val_dtype, shape=shape_nd, offset=lp.auto),
            lp.GlobalArg("u_out", val_dtype, shape=shape_nd, offset=lp.auto),
            lp.ValueArg("n_boxes, q", np.int32),
        ],
        name=f"box_dmk_laplacian_3d_{tag}_cpu",
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and q >= 1",
    )
    return lp.tag_inames(knl, {"bt": "g.0"})


def _make_leaf_scaled_add_kernel(
    *,
    val_dtype: np.dtype,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Build leaf-wise scaled addition ``u_out[bt, ni] += gamma_0[bt] * x_in[bt, ni]``."""
    if transform_kind == "gpu":
        knl = lp.make_kernel(
            "{[j]: 0 <= j < n_work}",
            """
            for j
                <> bt = j // n_q
                u_out[j] = u_out[j] + gamma0[bt] * x_in[j]
            end
            """,
            [
                lp.GlobalArg("x_in", val_dtype, shape=("n_work",), offset=lp.auto),
                lp.GlobalArg("gamma0", val_dtype, shape=("n_boxes",), offset=lp.auto),
                lp.GlobalArg("u_out", val_dtype, shape=("n_work",), offset=lp.auto),
                lp.ValueArg("n_boxes, n_q, n_work", np.int32),
            ],
            name="box_dmk_scaled_add_gpu",
            lang_version=(2018, 2),
            assumptions="n_work >= 1",
        )
        return lp.split_iname(knl, "j", wg_size, outer_tag="g.0", inner_tag="l.0")

    knl = lp.make_kernel(
        "{[bt, ni]: 0 <= bt < n_boxes and 0 <= ni < n_q}",
        """
        for bt
            <> g0 = gamma0[bt]
            for ni
                u_out[bt, ni] = u_out[bt, ni] + g0 * x_in[bt, ni]
            end
        end
        """,
        [
            lp.GlobalArg("x_in", val_dtype, shape=("n_boxes", "n_q"), offset=lp.auto),
            lp.GlobalArg("gamma0", val_dtype, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("u_out", val_dtype, shape=("n_boxes", "n_q"), offset=lp.auto),
            lp.ValueArg("n_boxes, n_q", np.int32),
        ],
        name="box_dmk_scaled_add_cpu",
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_q >= 1",
    )
    return lp.tag_inames(knl, {"bt": "g.0"})


def box_dmk_apply_laplacian_tail(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    d2_dev: cla.Array | np.ndarray,
    inv_h2_dev: cla.Array | np.ndarray,
    tail_gammas_dev: Sequence[cla.Array | np.ndarray],
    u_leaf_dev: cla.Array,
    *,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Accumulate heat-semigroup tail ``sum_{n=0}^{N} gamma_n * (Delta^n f)`` on device.

    :arg queue: OpenCL command queue.
    :arg f_leaf_dev: leaf density tensor of shape ``(n_leaves, *q_shape)`` in 2D or 3D.
    :arg d2_dev: 1D unit-box second-derivative matrix of shape ``(q, q)`` on ``[-0.5, 0.5]``.
    :arg inv_h2_dev: per-leaf inverse squared box extent ``1 / b_s^2`` of shape ``(n_leaves,)``.
    :arg tail_gammas_dev: sequence ``[gamma_0, gamma_1, ..., gamma_N]`` of per-leaf
        device arrays each of shape ``(n_leaves,)``.
    :arg u_leaf_dev: C-contiguous output leaf tensor of shape ``(n_leaves, *q_shape)``
        updated in place.
    :arg transform: Loopy transform selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional executor cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :returns: ``(u_leaf_dev, event)``.
    """
    f_arr = _as_contiguous_dev(queue, f_leaf_dev, wait_for=wait_for)
    d2_arr = _as_contiguous_dev(queue, d2_dev, wait_for=wait_for)
    ih2_arr = _as_contiguous_dev(queue, inv_h2_dev, wait_for=wait_for)
    gammas = [_as_contiguous_dev(queue, g, wait_for=wait_for) for g in tail_gammas_dev]

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}")
    q = q_shape[0]
    n_q = q**dim
    val_dtype = np.dtype(f_arr.dtype)

    if d2_arr.shape != (q, q) or ih2_arr.shape != (n_leaves,):
        raise ValueError("d2_dev or inv_h2_dev shape mismatch")
    if not isinstance(u_leaf_dev, cla.Array) or not u_leaf_dev.flags.c_contiguous:
        raise ValueError("u_leaf_dev must be a C-contiguous pyopencl.array.Array")
    if u_leaf_dev.shape != f_arr.shape or np.dtype(u_leaf_dev.dtype) != val_dtype:
        raise ValueError("u_leaf_dev shape/dtype must match f_leaf_dev")

    events = _collect_events(wait_for, f_arr, d2_arr, ih2_arr, u_leaf_dev, *gammas)
    if n_leaves == 0 or len(gammas) == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(u_leaf_dev, evt)
        return u_leaf_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context
    n_work = n_leaves * n_q

    # When only gamma_0 is provided, avoid evaluating the Laplacian altogether
    # (prevents unnecessary overflow / 0 * inf -> NaN).
    if len(gammas) == 1:

        def _launch_scale(kind: str, wg: int) -> cl.Event:
            key = ("box_dmk_scaled_add", val_dtype.str, kind, wg)
            ex = _get_cached_executor(
                cache_owner,
                ctx,
                key,
                lambda: _make_leaf_scaled_add_kernel(
                    val_dtype=val_dtype,
                    transform_kind=kind,
                    wg_size=wg,
                ),
            )
            if kind == "gpu":
                evt_, _ = ex(
                    queue,
                    x_in=f_arr.reshape(n_work),
                    gamma0=gammas[0],
                    u_out=u_leaf_dev.reshape(n_work),
                    n_boxes=n_leaves,
                    n_q=n_q,
                    n_work=n_work,
                    wait_for=events,
                )
            else:
                evt_, _ = ex(
                    queue,
                    x_in=f_arr.reshape(n_leaves, n_q),
                    gamma0=gammas[0],
                    u_out=u_leaf_dev.reshape(n_leaves, n_q),
                    n_boxes=n_leaves,
                    n_q=n_q,
                    wait_for=events,
                )
            return evt_

        try:
            evt = _launch_scale(transform_kind, wg_size)
        except cl.LogicError as exc:
            if (
                transform_kind == "gpu"
                and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
            ):
                evt = _launch_scale("cpu", 1)
            else:
                raise
        _attach_event(u_leaf_dev, evt)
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

        def _launch_lap(
            kind: str,
            wg: int,
            *,
            _cur=cur,
            _dst=dst,
            _step=step,
            _add_self=add_self,
            _evts=events,
        ) -> cl.Event:
            key = ("box_dmk_laplacian", dim, val_dtype.str, bool(_add_self), kind, wg)
            ex = _get_cached_executor(
                cache_owner,
                ctx,
                key,
                lambda: _make_leaf_laplacian_step_kernel(
                    dim=dim,
                    val_dtype=val_dtype,
                    add_self=_add_self,
                    transform_kind=kind,
                    wg_size=wg,
                ),
            )
            kwargs: dict[str, Any] = {
                "x_in": _cur,
                "d2": d2_arr,
                "inv_h2": ih2_arr,
                "gamma_lap": gammas[_step],
                "n_boxes": n_leaves,
                "q": q,
                "wait_for": _evts,
            }
            if _add_self:
                kwargs["gamma_self"] = gammas[0]
            if kind == "gpu":
                kwargs["lap_out"] = _dst.reshape(n_work)
                kwargs["u_out"] = u_leaf_dev.reshape(n_work)
                kwargs["n_q"] = n_q
                kwargs["n_work"] = n_work
                if dim == 3:
                    kwargs["q2"] = q * q
            else:
                kwargs["lap_out"] = _dst
                kwargs["u_out"] = u_leaf_dev
            evt_, _ = ex(queue, **kwargs)
            return evt_

        try:
            last_evt = _launch_lap(transform_kind, wg_size)
        except cl.LogicError as exc:
            if (
                transform_kind == "gpu"
                and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
            ):
                last_evt = _launch_lap("cpu", 1)
            else:
                raise
        cur = dst
        events = [last_evt]

    assert last_evt is not None
    _attach_event(u_leaf_dev, last_evt)
    return u_leaf_dev, last_evt
