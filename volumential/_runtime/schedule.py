# SPDX-License-Identifier: MIT
"""Shared Layer-0 Loopty OpenCL schedule builders and CSR degree-bucket helpers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Schedule

from volumential._runtime.device import choose_gpu_2d_wg, resolve_transform_kind


if TYPE_CHECKING:
    import pyopencl as cl


def _check_transform_kind(kind: str, allow_auto: bool) -> None:
    valid = ("auto", "cpu", "gpu") if allow_auto else ("cpu", "gpu")
    if kind not in valid:
        exp = "'auto', 'cpu', or 'gpu'" if allow_auto else "'cpu' or 'gpu'"
        raise ValueError(f"unknown transform_kind={kind!r}; expected {exp}")


def parallel_1d(
    kern: Any, loop: Any, transform_kind: str = "auto", wg_size: int = 1,
    *, base: Schedule | None = None, allow_auto: bool = True,
) -> Schedule:
    """Build a checked 1D OpenCL schedule via ``Schedule.parallel_for``."""
    _check_transform_kind(transform_kind, allow_auto)
    sched = Schedule(kern, target="opencl") if base is None else base
    if transform_kind in ("auto", "cpu"):
        return sched.parallel_for(loop, device=transform_kind)
    if (wg := int(wg_size)) < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    return sched.parallel_for(loop, local_size=wg)


def parallel_2d(
    kern: Any, outer_loop: Any, inner_loop: Any, transform_kind: str = "auto",
    wg_size: int = 1, outer_wg_size: int = 1, *,
    extra_group_loop: Any | None = None, allow_zero_wg: bool = False,
    allow_auto: bool = True,
) -> Schedule:
    """Build a checked 2D OpenCL schedule via ``Schedule.parallel_for``."""
    _check_transform_kind(transform_kind, allow_auto)
    base = Schedule(kern, target="opencl")
    if transform_kind in ("auto", "cpu"):
        return base.parallel_for((outer_loop, inner_loop), device=transform_kind)
    in_wg, out_wg, min_in = int(wg_size), int(outer_wg_size), int(not allow_zero_wg)
    if in_wg < min_in or out_wg < 1:
        raise ValueError(
            f"wg_size must be >= {min_in} and outer_wg_size >= 1, "
            f"got {wg_size!r}, {outer_wg_size!r}"
        )
    if in_wg == 0:
        return base.on_groups(outer_loop).on_items(inner_loop)
    if extra_group_loop is not None:
        base = base.on_groups(extra_group_loop, axis=1 if in_wg == 1 else 2)
    return base.parallel_for((outer_loop, inner_loop), local_size=(out_wg, in_wg))


@lru_cache(maxsize=256)
def specialize_schedule(sched: Schedule, *spec_items: tuple[str, Any]) -> Schedule:
    """Return a cached specialization of *sched* for ``(name, value)`` pairs."""
    return sched if not spec_items else sched.specialize(**dict(spec_items))


def select_1d_schedule(
    sched_fn: Any, queue: cl.CommandQueue, transform: str
) -> Schedule:
    """Select a concrete CPU/GPU 1D ``Schedule`` for *queue*."""
    kind, wg = resolve_transform_kind(queue, transform)
    return sched_fn(kind, wg) if kind == "gpu" else sched_fn("cpu")


def select_2d_schedule(
    sched_fn: Any, queue: cl.CommandQueue, transform: str,
    inner_extent: int, outer_extent: int,
) -> Schedule:
    """Select a concrete CPU/GPU 2D ``Schedule`` for *queue*."""
    kind, wg = resolve_transform_kind(queue, transform)
    if kind == "cpu":
        return sched_fn("cpu")
    in_wg, out_wg = choose_gpu_2d_wg(queue, wg, int(inner_extent), int(outer_extent))
    return sched_fn("gpu", in_wg, out_wg)


def next_pow2_at_least(n: int, floor: int = 32) -> int:
    """Return the smallest power of two at least ``max(n, floor)``."""
    return 1 << (max(int(n), int(floor)) - 1).bit_length()


def compute_degree_bucket_edges(
    counts: np.ndarray, *, max_pad_fraction: float = 0.0,
    min_bucket_boxes: int = 1,
) -> list[tuple[int, int]]:
    """Group positive per-box neighbor counts into ``(lo, hi)`` dense buckets."""
    pos = counts[counts > 0]
    if pos.size == 0:
        return []
    u_cnts, u_freqs = np.unique(pos, return_counts=True)
    if u_cnts.size == 1:
        return [(int(u_cnts[0]), int(u_cnts[0]))]
    if u_cnts.size <= 4 and pos.size >= 256:
        edges = [(int(c), int(c)) for c in u_cnts.tolist()]
    else:
        edges, lo, hi = [], int(u_cnts[0]), int(u_cnts[0])
        for c in map(int, u_cnts[1:].tolist()):
            if c <= max(lo + 2, int(lo * 1.35)):
                hi = c
            else:
                edges.append((lo, hi))
                lo = hi = c
        edges.append((lo, hi))

    pad_cap, min_b = float(max_pad_fraction), max(1, int(min_bucket_boxes))
    if (pad_cap <= 0.0 and min_b <= 1) or len(edges) <= 1:
        return edges
    bstats = [
        [lo, hi, int(np.sum(u_freqs[m])), int(np.sum(u_cnts[m] * u_freqs[m]))]
        for lo, hi in edges
        for m in ((u_cnts >= lo) & (u_cnts <= hi),)
    ]
    small_tree, merged = int(pos.size) <= 1024 and pad_cap > 0.0, [bstats[0]]
    for cur in bstats[1:]:
        prev = merged[-1]
        m_nb, m_rp = prev[2] + cur[2], prev[3] + cur[3]
        m_sl = m_nb * cur[1]
        pad_f = float(m_sl - m_rp) / float(m_sl) if m_sl > 0 else 0.0
        lim = max(prev[0] * 4, prev[0] + 16)
        if ((prev[2] < min_b or small_tree) and cur[1] <= lim) or pad_f <= pad_cap:
            prev[1], prev[2], prev[3] = cur[1], m_nb, m_rp
        else:
            merged.append(cur)
    return [(b[0], b[1]) for b in merged]


def iter_csr_degree_buckets(
    starts: np.ndarray, arrays: Sequence[np.ndarray], *,
    max_pad_fraction: float = 0.0, min_bucket_boxes: int = 1,
) -> Iterator[tuple[np.ndarray, tuple[np.ndarray, ...]]]:
    """Yield ``(rows, packed_2d_arrays)`` for each positive-degree CSR bucket."""
    starts_i64 = np.asarray(starts, dtype=np.int64)
    counts = np.diff(starts_i64)
    for lo, hi in compute_degree_bucket_edges(
        counts, max_pad_fraction=max_pad_fraction, min_bucket_boxes=min_bucket_boxes
    ):
        rows = np.flatnonzero((counts >= lo) & (counts <= hi))
        if rows.size == 0:
            continue
        bc, bs = counts[rows], starts_i64[rows]
        b_max = int(bc.max())
        if lo == hi or bool(np.all(bc == b_max)):
            g = bs[:, None] + np.arange(b_max, dtype=np.int64)[None, :]
            yield rows, tuple(np.ascontiguousarray(a[g]) for a in arrays)
            continue
        nb = int(rows.size)
        cg = np.broadcast_to(np.arange(b_max, dtype=np.int64)[None, :], (nb, b_max))
        valid = cg < bc[:, None]
        fsrc = np.repeat(bs, bc) + cg[valid]
        packed = []
        for a in arrays:
            buf = np.zeros((nb, b_max), dtype=a.dtype)
            buf[valid] = a[fsrc]
            packed.append(buf)
        yield rows, tuple(packed)


def nat_size_handle(kern: Any, name: str) -> Any:
    """Return a Loopty ``Size`` handle for ``Nat``-promoted dimension *name*."""
    from loopty import scope
    from loopty.ir.handles import Size

    root = scope(kern)
    return getattr(root.sizes, name) if name in kern.term.sizes else Size(
        root._index, name
    )


__all__ = [
    "compute_degree_bucket_edges", "iter_csr_degree_buckets", "nat_size_handle",
    "next_pow2_at_least", "parallel_1d", "parallel_2d",
    "select_1d_schedule", "select_2d_schedule", "specialize_schedule",
]
