# SPDX-License-Identifier: MIT
"""Shared Layer-0 Loopty OpenCL schedule builders and CSR degree-bucket helpers.

Consolidates the portable 1D/2D ``Schedule.parallel_for`` builders, runtime
schedule selectors, and CSR degree-bucket packing shared across ``_runtime``,
``mesh``, ``tables``, and ``fmm``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from loopty import Schedule

import pyopencl as cl

from volumential._runtime.device import choose_gpu_2d_wg, resolve_transform_kind


def parallel_1d(
    kern: Any,
    loop: Any,
    transform_kind: str = "auto",
    wg_size: int = 1,
    *,
    base: Schedule | None = None,
    allow_auto: bool = True,
) -> Schedule:
    """Build a checked 1D OpenCL schedule via ``Schedule.parallel_for``."""
    sched = Schedule(kern, target="opencl") if base is None else base
    if transform_kind == "auto" and allow_auto:
        return sched.parallel_for(loop, device="auto")
    if transform_kind == "cpu":
        return sched.parallel_for(loop, device="cpu")
    if transform_kind != "gpu":
        expected = "'auto', 'cpu', or 'gpu'" if allow_auto else "'cpu' or 'gpu'"
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected {expected}"
        )
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    return sched.parallel_for(loop, local_size=wg)


def parallel_2d(
    kern: Any,
    outer_loop: Any,
    inner_loop: Any,
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    extra_group_loop: Any | None = None,
    allow_zero_wg: bool = False,
    allow_auto: bool = True,
) -> Schedule:
    """Build a checked 2D OpenCL schedule via ``Schedule.parallel_for``."""
    if transform_kind == "auto" and allow_auto:
        return Schedule(kern, target="opencl").parallel_for(
            (outer_loop, inner_loop), device="auto"
        )
    if transform_kind == "cpu":
        return Schedule(kern, target="opencl").parallel_for(
            (outer_loop, inner_loop), device="cpu"
        )
    if transform_kind != "gpu":
        expected = "'auto', 'cpu', or 'gpu'" if allow_auto else "'cpu' or 'gpu'"
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected {expected}"
        )
    in_wg = int(wg_size)
    out_wg = int(outer_wg_size)
    min_in_wg = 0 if allow_zero_wg else 1
    if in_wg < min_in_wg or out_wg < 1:
        raise ValueError(
            f"wg_size must be >= {min_in_wg} and outer_wg_size >= 1, "
            f"got {wg_size!r}, {outer_wg_size!r}"
        )
    base = Schedule(kern, target="opencl")
    if in_wg == 0:
        return base.on_groups(outer_loop).on_items(inner_loop)
    if extra_group_loop is not None:
        base = base.on_groups(extra_group_loop, axis=1 if in_wg == 1 else 2)
    return base.parallel_for((outer_loop, inner_loop), local_size=(out_wg, in_wg))


def select_1d_schedule(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform: str,
) -> Schedule:
    """Select an adaptive or explicit CPU/GPU 1D ``Schedule`` for *queue*."""
    if transform == "auto":
        return sched_fn("auto")
    kind, wg = resolve_transform_kind(queue, transform)
    return sched_fn(kind, wg) if kind == "gpu" else sched_fn("cpu")


def select_2d_schedule(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform: str,
    inner_extent: int,
    outer_extent: int,
) -> Schedule:
    """Select an adaptive or explicit CPU/GPU 2D ``Schedule`` for *queue*."""
    if transform == "auto":
        return sched_fn("auto")
    kind, wg = resolve_transform_kind(queue, transform)
    if kind == "cpu":
        return sched_fn("cpu")
    in_wg, out_wg = choose_gpu_2d_wg(queue, wg, int(inner_extent), int(outer_extent))
    return sched_fn("gpu", in_wg, out_wg)


def next_pow2_at_least(n: int, floor: int = 32) -> int:
    """Return the smallest power of two at least ``max(n, floor)``."""
    v = max(int(n), int(floor))
    return 1 << (v - 1).bit_length()


def compute_degree_bucket_edges(counts: np.ndarray) -> list[tuple[int, int]]:
    """Group positive per-box neighbor counts into ``(lo, hi)`` dense buckets.

    Exact buckets are emitted for uniform trees (at most 4 unique degrees with
    ``>= 256`` boxes, yielding 0% padding); adaptive trees use geometric
    grouping (ratio <= 1.35) to cap launch count while bounding padding.
    """
    pos = counts[counts > 0]
    if pos.size == 0:
        return []
    u_cnts = np.unique(pos)
    if u_cnts.size == 1:
        c = int(u_cnts[0])
        return [(c, c)]
    if u_cnts.size <= 4 and pos.size >= 256:
        return [(int(c), int(c)) for c in u_cnts.tolist()]

    edges: list[tuple[int, int]] = []
    lo = int(u_cnts[0])
    hi = lo
    for c_raw in u_cnts[1:].tolist():
        c = int(c_raw)
        if c <= max(lo + 2, int(lo * 1.35)):
            hi = c
        else:
            edges.append((lo, hi))
            lo = c
            hi = c
    edges.append((lo, hi))
    return edges


def iter_csr_degree_buckets(
    starts: np.ndarray,
    arrays: Sequence[np.ndarray],
) -> Iterator[tuple[np.ndarray, tuple[np.ndarray, ...]]]:
    """Yield ``(rows, packed_2d_arrays)`` for each positive-degree CSR bucket.

    For uniform buckets (exact degree), gathers all columns in one vectorized
    indexing pass with zero padding; for ragged buckets, zero-pads trailing
    slots up to the bucket maximum degree.
    """
    starts_i64 = np.asarray(starts, dtype=np.int64)
    counts = np.diff(starts_i64)
    edges = compute_degree_bucket_edges(counts)
    if not edges:
        return

    for lo, hi in edges:
        rows = np.flatnonzero((counts >= lo) & (counts <= hi))
        if rows.size == 0:
            continue
        b_counts = counts[rows]
        b_max = int(b_counts.max())
        b_starts = starts_i64[rows]
        if lo == hi or bool(np.all(b_counts == b_max)):
            gather = b_starts[:, None] + np.arange(b_max, dtype=np.int64)[None, :]
            packed = tuple(np.ascontiguousarray(arr[gather]) for arr in arrays)
        else:
            n_b_val = int(rows.size)
            col_grid = np.broadcast_to(
                np.arange(b_max, dtype=np.int64)[None, :], (n_b_val, b_max)
            )
            valid = col_grid < b_counts[:, None]
            flat_src = np.repeat(b_starts, b_counts) + col_grid[valid]
            packed_list: list[np.ndarray] = []
            for arr in arrays:
                buf = np.zeros((n_b_val, b_max), dtype=arr.dtype)
                buf[valid] = arr[flat_src]
                packed_list.append(buf)
            packed = tuple(packed_list)
        yield rows, packed


__all__ = [
    "compute_degree_bucket_edges",
    "iter_csr_degree_buckets",
    "next_pow2_at_least",
    "parallel_1d",
    "parallel_2d",
    "select_1d_schedule",
    "select_2d_schedule",
]
