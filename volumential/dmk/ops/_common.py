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
from volumential.dmk.fast_ops import (
    _gpu_3d_sym_sched as _gpu_3d_group_schedule,
    _require_pyopencl,
)


if TYPE_CHECKING:
    from pyopencl import CommandQueue as _ClQ
    from pyopencl.array import Array as _ClA

def _ops_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("volumential.dmk.ops")
    return getattr(pkg, name, default) if pkg is not None else default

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
    Any, dict[int, _ClA]
] = weakref.WeakKeyDictionary()

def _get_sog_transpose_perm_dev(queue: _ClQ, q: int) -> _ClA:
    _require_pyopencl()
    cache = _SOG_TRANSPOSE_PERM_CACHE.setdefault(queue.context, {})
    perm = cache.get(q)
    if perm is None:
        h = np.ascontiguousarray(
            np.arange(q * q, dtype=np.int32).reshape(q, q).T.ravel()
        )
        perm = cache[q] = upload_detached_cl_array(queue, h, read_only=True)
    return perm.with_queue(queue)
def split_neighbor_sentinels(nbr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a host sentinel-``-1`` neighbor array into ``(safe_idx, has_nbr)``."""
    raw = np.asarray(nbr, dtype=np.int32)
    return (np.ascontiguousarray(np.where(raw >= 0, raw, 0), dtype=np.int32),
            np.ascontiguousarray(raw >= 0, dtype=np.int32))
def _validate_transform(kind: str, wg: int, ow: int = 1) -> tuple[int, int]:
    if kind not in ("cpu", "gpu"):
        raise ValueError(f"unknown transform_kind={kind!r}")
    w, o = int(wg), int(ow)
    if w < 1 or o < 1:
        raise ValueError(f"wg sizes must be >= 1, got {wg!r}, {ow!r}")
    return w, o
def _sog_sweep_schedule_impl(
    k: Any, outer_loop: Any, kind: str, wg: int, ow: int
) -> Schedule:
    w, o = _validate_transform(kind, wg, ow)
    return (
        parallel_2d(k, outer_loop, k.r, "gpu", w, o, extra_group_loop=k.m,
                    allow_auto=False)
        if kind == "gpu" else Schedule(k, target="opencl")
        .expand_reduction(k.x_out, over=k.r)
        .on_groups(k.m, axis=1).on_groups(outer_loop, axis=0)
    )
def _pw_axis_shift_schedule_impl(k: Any, kind: str, wg: int, ow: int) -> Schedule:
    w, o = _validate_transform(kind, wg, ow)
    return (_gpu_3d_group_schedule(k, k.b, k.bo, k.k_ax, k.r, w, o) if kind == "gpu"
            else Schedule(k, target="opencl").on_groups(k.b))
