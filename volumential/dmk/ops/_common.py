# SPDX-License-Identifier: MIT
"""Shared Loopty type variables, symbolic dims, and schedule helpers for DMK ops."""

from __future__ import annotations

import sys
import weakref
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import DType, Int, Ragged, Real, Schedule, dims

from volumential._runtime.device import upload_detached_cl_array
from volumential._runtime.schedule import parallel_2d


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _ops_attr(name: str, default: Any) -> Any:
    """Resolve *name* via ``volumential.dmk.ops`` if loaded, preserving patches."""
    pkg = sys.modules.get("volumential.dmk.ops")
    return getattr(pkg, name, default) if pkg is not None else default


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL DMK ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


T_val = DType("T_val", default=Real, kind="inexact")


T_src = DType("T_src", default=Real, kind="inexact")


T_sym = DType("T_sym", default=Real, kind="inexact")


T_shift = DType("T_shift", default=Real, kind="inexact")


T_out = DType("T_out", default=Real, kind="inexact")


T_idx = DType("T_idx", default=Int, kind="integer")


n_boxes, n_in_boxes, n_out_boxes = dims("n_boxes n_in_boxes n_out_boxes")


n_src, n_tgt, n_in, n_out = dims("n_src n_tgt n_in n_out")


nk0, nk1, nk2, n_sc0, n_sc1, n_sc2 = dims("nk0 nk1 nk2 n_sc0 n_sc1 n_sc2")


n_ch_outer, n_ax, n_inner, n_outer = dims("n_ch_outer n_ax n_inner n_outer")


n_m, q_ord, n_q, n_cases, n_pairs, n_levs = dims(
    "n_m q_ord n_q n_cases n_pairs n_levs"
)


n_rhs, n_ch, n_pts = dims("n_rhs n_ch n_pts")


pairs = Ragged("pairs")


_CPU_FUSED_SOG_SELF_CAP = 64 * 1024


_SOG_TRANSPOSE_PERM_CACHE: weakref.WeakKeyDictionary[
    Any, dict[int, pyopencl.array.Array]
] = weakref.WeakKeyDictionary()


def _get_sog_transpose_perm_dev(
    queue: cl.CommandQueue, q: int
) -> pyopencl.array.Array:
    """Return cached device int32 transpose permutation for ``(q, q)`` matrices."""
    _require_pyopencl()
    ctx = queue.context
    ctx_cache = _SOG_TRANSPOSE_PERM_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _SOG_TRANSPOSE_PERM_CACHE[ctx] = ctx_cache
    perm_dev = ctx_cache.get(q)
    if perm_dev is None:
        perm_h = np.ascontiguousarray(
            np.arange(q * q, dtype=np.int32).reshape(q, q).T.ravel()
        )
        perm_dev = upload_detached_cl_array(queue, perm_h, read_only=True)
        ctx_cache[q] = perm_dev
    return perm_dev.with_queue(queue)


def split_neighbor_sentinels(nbr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a host sentinel-``-1`` neighbor array into ``(safe_idx, has_nbr)``
    ``int32`` arrays.
    """
    raw = np.asarray(nbr, dtype=np.int32)
    return (
        np.ascontiguousarray(np.where(raw >= 0, raw, 0), dtype=np.int32),
        np.ascontiguousarray(raw >= 0, dtype=np.int32),
    )


def _validate_transform(
    transform_kind: str, wg_size: int, outer_wg_size: int = 1
) -> tuple[int, int]:
    """Validate *transform_kind* and work-group sizes."""
    if transform_kind not in ("cpu", "gpu"):
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    in_wg, out_wg = int(wg_size), int(outer_wg_size)
    if in_wg < 1 or out_wg < 1:
        raise ValueError(
            f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, "
            f"{outer_wg_size!r}"
        )
    return in_wg, out_wg


def _gpu_3d_group_schedule(
    k: Any, outer: Any, g1: Any, g0: Any, inner: Any, wg: int, out_wg: int
) -> Schedule:
    """Build a 3-group-axis GPU schedule mapping ``(outer, g1, g0, inner)``."""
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


def _sog_sweep_schedule_impl(
    k: Any, outer_loop: Any, transform_kind: str, wg_size: int, outer_wg_size: int
) -> Schedule:
    """Shared checked schedule builder for Box-DMK directional/self/CSR SOG sweeps.
    """
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            outer_loop,
            k.r,
            "gpu",
            wg,
            out_wg,
            extra_group_loop=k.m,
            allow_auto=False,
        )
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.x_out, over=k.r)
        .on_groups(k.m, axis=1)
        .on_groups(outer_loop, axis=0)
    )


def _pw_axis_shift_schedule_impl(
    k: Any, transform_kind: str, wg_size: int, outer_wg_size: int
) -> Schedule:
    """Shared checked schedule builder for directional PW shift kernels."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if transform_kind == "gpu":
        return _gpu_3d_group_schedule(k, k.b, k.bo, k.k_ax, k.r, wg, out_wg)
    return Schedule(k, target="opencl").on_groups(k.b)
