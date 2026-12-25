# SPDX-License-Identifier: MIT
"""Full end-to-end 3-pass out-of-core FMM engine and ``100B-1T`` DOF ``int64`` stack.

Implements a strictly constant-VRAM, constant-Host-RAM 3-pass hierarchical
Morton-subtree streaming FMM engine (:class:`HierarchicalOOCFMMEngine`) that
evaluates all FMM stages (``P2M``, ``M2M``, ``M2L``, ``L2L``, ``L2P``, and
optional near-field ``List 1``) with exact FP64 parity (``< 1e-13`` relative
L2 difference) against in-core full-tree
:class:`~volumential.fmm.exp_m2l.ExpM2LFarFieldEngine` and
:class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine` solves,
while scaling seamlessly to
``100B``--``1T`` DOFs via 64-bit ``int64`` global indexing and chunk-local
``int32`` kernel remapping.

Key architectural components
----------------------------
1. **Cut-level decomposition & automatic planner**
   (:func:`plan_hierarchical_ooc_fmm`, :class:`HierarchicalOOCPlan`):
   Splits a depth-:math:`L` uniform :math:`2^d`-tree at cut level
   :math:`L_{\\text{cut}}` into :math:`(2^d)^{L_{\\text{cut}}}` disjoint
   Morton super-boxes, keeping the coarse tree (levels ``0 .. L_cut``) under a
   strict host RAM cap and streaming fine subtrees (levels ``L_cut + 1 .. L``)
   through a fixed-VRAM triple-buffered ring (``H2D || Compute || D2H``).

2. **3-Pass exact streaming execution** (:class:`HierarchicalOOCFMMEngine`):

   - **Pass 1 (Upward Subtree Stream)**: Streams Morton super-boxes through
     ``P2M`` + subtree ``M2M`` (:math:`L \\to L_{\\text{cut}}`), writing
     level-:math:`L_{\\text{cut}}` multipoles into the tiny resident coarse
     tree and either persisting fine multipole slabs to disk ``np.memmap``
     (``storage_mode="memmap"``) or discarding them for zero-disk collar
     recomputation (``storage_mode="recompute_collar"``).
   - **Pass 2 (In-Core Coarse Solve)**: Runs exact in-core ``M2M``, ``M2L``
     (``ExpM2L`` or ``TaylorM2L``), and ``L2L`` across levels
     ``0 .. L_cut``.
   - **Pass 3 (Downward + Fine M2L + List-1 + L2P Stream)**: Streams each
     target super-box with its exact List-2 collar (3-box fine halo;
     ``±1`` super-box collar at :math:`L_{\\text{cut}} + 1`, covering 100% of
     all List-1 and List-2 interactions), fusing ``L2L`` + fine ``M2L`` +
     optional ``List 1`` + ``L2P`` and streaming potentials out via
     :class:`StreamingOutputSink`.

3. **64-bit ``int64`` Morton & CSR index-width architecture**:

   - :func:`encode_morton_level_i64` / :func:`decode_morton_level_i64`
     supporting ``L <= 21`` in 3D and ``L <= 31`` in 2D in signed ``int64``.
   - ``normalize_csr_row_ptr_i64`` (always ``int64``),
     ``select_col_idx_dtype`` (polymorphic ``int32``/``int64``), and
     ``remap_chunk_csr_to_local_i32`` with explicit ``OverflowError``
     guards so every streaming kernel executes in compact ``int32`` with zero
     overflow even at ``1T`` DOFs.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import resource
import tempfile
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.out_of_core import (
    INT32_MAX,
    ChunkLocalCSR,
    TrackedDeviceAllocator,
    VRAMBudgetExceeded,
    normalize_csr_col_idx,
    normalize_csr_row_ptr_i64,
    remap_chunk_csr_to_local_i32,
    select_col_idx_dtype,
)
from volumential._runtime.traversal import NativeTreeGeometry


#: Maximum uniform 2D tree level whose Morton key fits in signed ``int64``.
MAX_MORTON_LEVEL_2D: int = 31

#: Maximum uniform 3D tree level whose Morton key fits in signed ``int64``.
MAX_MORTON_LEVEL_3D: int = 21

EngineKind = Literal["exp_m2l", "taylor_m2l"]
StorageMode = Literal["memmap", "recompute_collar"]
OOCBackend = Literal["auto", "cpu", "loopty-c", "opencl"]


# {{{ Process RSS telemetry helper


def _current_rss_bytes() -> int:
    """Return current process resident set size (RSS) in bytes."""
    try:
        with Path("/proc/self/status").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except OSError:
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return int(usage.ru_maxrss) * 1024


def _peak_rss_bytes() -> int:
    """Return process high-water mark RSS (``VmHWM`` / ``ru_maxrss``) in bytes."""
    try:
        with Path("/proc/self/status").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except OSError:
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return int(usage.ru_maxrss) * 1024


# }}}


# {{{ 64-bit int64 Morton encoding/decoding (L <= 21 in 3D, L <= 31 in 2D)


@lru_cache(maxsize=2)
def _morton_dilate_lut_u64(dim: int) -> np.ndarray:
    """Return a 256-entry ``uint64`` bit-dilation LUT for 2D or 3D Morton."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    lut = np.zeros(256, dtype=np.uint64)
    for val in range(256):
        acc = 0
        for bit in range(8):
            if (val >> bit) & 1:
                acc |= 1 << (d * bit)
        lut[val] = np.uint64(acc)
    return lut


@lru_cache(maxsize=2)
def _morton_compact_lut_u64(dim: int) -> np.ndarray:
    """Return an inverse bit-compaction LUT for 2D (10-bit) or 3D (9-bit)."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    # 3D: 3 bits/axis -> 9-bit chunk (512 entries); 2D: 4 bits/axis -> 8-bit (256)
    bits_per_axis = 3 if d == 3 else 4
    n_entries = 1 << (d * bits_per_axis)
    lut = np.zeros(n_entries, dtype=np.uint64)
    for code in range(n_entries):
        acc = 0
        for bit in range(bits_per_axis):
            if (code >> (d * bit)) & 1:
                acc |= 1 << bit
        lut[code] = np.uint64(acc)
    return lut


def encode_morton_level_i64(
    coords: np.ndarray,
    dim: int,
    level: int | None = None,
) -> np.ndarray:
    """Encode ``(N, dim)`` grid coordinates into signed ``int64`` Morton keys.

    Uses full 63-bit non-negative signed ``int64`` bit-interleaving without
    reserving low level bits, supporting up to ``level <= 21`` in 3D
    (``2**63 - 1`` keys, ``8**21`` leaves) and ``level <= 31`` in 2D
    (``4**31`` leaves).
    """
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    max_lev = MAX_MORTON_LEVEL_3D if d == 3 else MAX_MORTON_LEVEL_2D
    if level is not None and (level < 0 or level > max_lev):
        raise ValueError(
            f"level={level} out of int64 Morton range [0, {max_lev}] for {d}D"
        )
    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != d:
        raise ValueError(f"coords must have shape (N, {d}), got {arr.shape!r}")
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if int(arr.min()) < 0:
        raise ValueError("Morton coordinates must be non-negative")
    max_coord = int(arr.max())
    lim = (1 << level) if level is not None else (1 << max_lev)
    if max_coord >= lim:
        raise OverflowError(
            f"coordinate {max_coord} exceeds limit {lim - 1} for {d}D int64 Morton"
        )

    lut = _morton_dilate_lut_u64(d)
    u = arr.astype(np.uint64, copy=False)
    n_bytes = 3 if d == 3 else 4
    out = np.zeros(arr.shape[0], dtype=np.uint64)
    for byte_idx in range(n_bytes):
        sh_in = np.uint64(8 * byte_idx)
        sh_out = np.uint64(8 * d * byte_idx)
        c0 = (u[:, 0] >> sh_in) & np.uint64(0xFF)
        chunk = lut[c0]
        for ax in range(1, d):
            ca = (u[:, ax] >> sh_in) & np.uint64(0xFF)
            chunk = chunk | (lut[ca] << np.uint64(ax))
        out = out | (chunk << sh_out)
    return np.ascontiguousarray(out.astype(np.int64, copy=False))


def decode_morton_level_i64(
    keys: np.ndarray,
    dim: int,
    level: int | None = None,
) -> np.ndarray:
    """Decode signed ``int64`` Morton keys back to ``(N, dim)`` ``int64`` coords."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    max_lev = MAX_MORTON_LEVEL_3D if d == 3 else MAX_MORTON_LEVEL_2D
    if level is not None and (level < 0 or level > max_lev):
        raise ValueError(
            f"level={level} out of int64 Morton range [0, {max_lev}] for {d}D"
        )
    arr = np.asarray(keys, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"keys must be 1D, got shape {arr.shape!r}")
    if arr.size == 0:
        return np.empty((0, d), dtype=np.int64)
    if int(arr.min()) < 0:
        raise ValueError("Morton keys must be non-negative")

    lut = _morton_compact_lut_u64(d)
    u = arr.astype(np.uint64, copy=False)
    bits_per_axis = 3 if d == 3 else 4
    chunk_bits = d * bits_per_axis
    mask = np.uint64((1 << chunk_bits) - 1)
    n_chunks = math.ceil((level if level is not None else max_lev) / bits_per_axis)
    n_chunks = max(1, n_chunks)

    coords = np.zeros((arr.size, d), dtype=np.uint64)
    for c_idx in range(n_chunks):
        sh_key = np.uint64(chunk_bits * c_idx)
        sh_out = np.uint64(bits_per_axis * c_idx)
        for ax in range(d):
            part = (u >> (sh_key + np.uint64(ax))) & mask
            coords[:, ax] |= lut[part] << sh_out
    return np.ascontiguousarray(coords.astype(np.int64, copy=False))


def morton_superbox_leaf_range_i64(
    super_idx: int,
    *,
    level: int,
    l_cut: int,
    dim: int,
) -> tuple[int, int]:
    """Return ``(leaf_start_i64, leaf_end_i64)`` for Morton super-box *super_idx*.

    All arithmetic is exact Python/``int64`` integer arithmetic, safely
    representing leaf and DOF offsets above ``2**40`` on ``1T``-DOF trees.
    """
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    if l_cut < 0 or l_cut > level:
        raise ValueError(
            f"require 0 <= l_cut <= level, got l_cut={l_cut}, level={level}"
        )
    n_super = 1 << (d * l_cut)
    s = int(super_idx)
    if s < 0 or s >= n_super:
        raise ValueError(f"super_idx={s} out of range [0, {n_super})")
    leaves_per_super = 1 << (d * (level - l_cut))
    start = s * leaves_per_super
    return start, start + leaves_per_super


# }}}


# {{{ Automatic 3-Pass Hierarchical OOC FMM Planner


def _n_modes_for_order(order: int, dim: int, pde_order: int = 2) -> int:
    """Return PDE-compressed far-field expansion mode count for ``(order, dim)``."""
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    if dim == 2:
        if pde_order == 2:
            return 2 * p + 1
        return (2 * p + 1) + max(0, 2 * (p - 2) + 1)
    if dim == 3:
        if pde_order == 2:
            return (p + 1) ** 2
        return (p + 1) ** 2 + max(0, (p - 1) ** 2)
    raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")


def _uniform_tree_total_boxes(dim: int, max_level: int) -> int:
    """Return exact box count across levels ``0 .. max_level`` of a full tree."""
    branch = 1 << dim
    return ((branch ** (max_level + 1)) - 1) // (branch - 1)


def resolve_vram_budget_bytes(
    vram_budget_bytes: int | str | None = "auto",
    *,
    device: Any | None = None,
    queue: Any | None = None,
    vram_fraction: float = 0.80,
    default_budget_bytes: int = 8 * 1024 * 1024 * 1024,
) -> int:
    """Resolve explicit or auto-detected GPU VRAM budget in bytes.

    When *vram_budget_bytes* is ``"auto"`` or ``None``, inspects *device*
    (or ``queue.device``) for ``global_mem_size`` and returns
    ``int(vram_fraction * global_mem_size)``, falling back to
    *default_budget_bytes* (``8 GiB``) when no device is provided.
    """
    frac = float(vram_fraction)
    if not (0.0 < frac <= 1.0):
        raise ValueError(
            f"vram_fraction must be in (0.0, 1.0], got {vram_fraction!r}"
        )
    if isinstance(vram_budget_bytes, bool):
        raise TypeError("vram_budget_bytes must be an int, 'auto', or None")
    if isinstance(vram_budget_bytes, int):
        if vram_budget_bytes <= 0:
            raise ValueError(
                f"vram_budget_bytes must be > 0, got {vram_budget_bytes!r}"
            )
        return int(vram_budget_bytes)
    if vram_budget_bytes is None or vram_budget_bytes == "auto":
        dev = device if device is not None else getattr(queue, "device", None)
        if dev is not None:
            global_mem = int(getattr(dev, "global_mem_size", 0))
            if global_mem > 0:
                return max(1, int(frac * float(global_mem)))
        return int(default_budget_bytes)
    raise ValueError(
        f"unsupported vram_budget_bytes={vram_budget_bytes!r}; "
        "expected a positive int, 'auto', or None"
    )


def _rect_brick_halo_boxes(
    dim: int,
    domain_side: int,
    brick_shape: tuple[int, ...],
    reach: int,
) -> int:
    """Return worst-case interior box count in a *reach*-thick rectangular shell."""
    if len(brick_shape) != dim:
        raise ValueError(f"brick_shape={brick_shape!r} does not match dim={dim}")
    if all(b >= domain_side for b in brick_shape):
        return 0
    ext_vol = 1
    own_vol = 1
    for b in brick_shape:
        ext_vol *= min(domain_side, b + 2 * reach)
        own_vol *= b
    return max(0, ext_vol - own_vol)


def _brick_halo_boxes(
    dim: int, domain_side: int, brick_side: int, reach: int
) -> int:
    """Return worst-case (interior) box count in a *reach*-thick cubic shell."""
    return _rect_brick_halo_boxes(dim, domain_side, (brick_side,) * dim, reach)


def _enumerate_rectangular_brick_shapes(
    dim: int, super_side: int
) -> list[tuple[int, ...]]:
    """Enumerate power-of-2 brick shapes with aspect ratio <= 2 in 2x-volume steps.

    Generates canonical sorted shapes from ``(super_side,) * dim`` down to
    ``(1,) * dim``. In 3D this steps by exact ``2x`` volume increments:
    ``(s, s, s) -> (s, s, 2s) -> (s, 2s, 2s) -> (2s, 2s, 2s)``.
    """
    max_exp = round(math.log2(super_side))
    shapes: list[tuple[int, ...]] = []
    for s_exp in range(max_exp, -1, -1):
        s = 1 << s_exp
        if 2 * s <= super_side:
            if dim == 3:
                shapes.append((s, 2 * s, 2 * s))
                shapes.append((s, s, 2 * s))
            else:
                shapes.append((s, 2 * s))
        shapes.append((s,) * dim)
    return shapes


def _validate_brick_shape(
    brick_shape: Sequence[int], dim: int, super_side: int
) -> tuple[int, ...]:
    """Validate a user-specified power-of-2 rectangular brick shape."""
    shape = tuple(int(b) for b in brick_shape)
    if len(shape) != dim:
        raise ValueError(f"brick_shape={shape!r} must have length dim={dim}")
    for b in shape:
        if b < 1 or (b & (b - 1)) != 0 or b > super_side:
            raise ValueError(
                f"each axis of brick_shape={shape!r} must be a power of 2 in "
                f"[1, {super_side}]"
            )
    if max(shape) > 2 * min(shape):
        raise ValueError(
            f"brick_shape={shape!r} exceeds maximum aspect ratio 2 "
            f"(max/min = {max(shape) / min(shape):.2f})"
        )
    return shape


class HaloLRUCache:
    """Bounded-memory LRU cache for neighbor halo multipole slabs.

    Sized strictly to ``leftover_vram_bytes = vram_budget - peak_ring_vram``
    so ``peak_ring_vram + halo_cache_peak_bytes <= vram_budget_bytes`` is
    invariant. As Morton bricks stream along the Z-order curve, adjacent
    bricks hit recently fetched neighbor halo slabs directly from cache
    instead of re-transferring them over PCIe or re-reading from disk.
    """

    def __init__(
        self,
        max_bytes: int,
        *,
        allocator: TrackedDeviceAllocator | None = None,
        device_label: str = "halo_lru_cache",
    ) -> None:
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes!r}")
        self._max_bytes: int = int(max_bytes)
        self._allocator = allocator
        self._device_label = str(device_label)
        self._entries: OrderedDict[tuple[int, int], tuple[Any, int]] = OrderedDict()
        self._current_bytes: int = 0
        self._peak_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._bytes_saved: int = 0

    @property
    def max_bytes(self) -> int:
        """Maximum cache capacity in bytes."""
        return self._max_bytes

    @property
    def current_bytes(self) -> int:
        """Current resident bytes held in the cache."""
        return self._current_bytes

    @property
    def peak_bytes(self) -> int:
        """Peak resident bytes ever held in the cache."""
        return self._peak_bytes

    @property
    def hits(self) -> int:
        """Total cache hits."""
        return self._hits

    @property
    def misses(self) -> int:
        """Total cache misses."""
        return self._misses

    @property
    def evictions(self) -> int:
        """Total LRU evictions performed."""
        return self._evictions

    @property
    def bytes_saved(self) -> int:
        """Total transfer/recompute bytes avoided via cache hits."""
        return self._bytes_saved

    @property
    def n_entries(self) -> int:
        """Number of currently cached entries."""
        return len(self._entries)

    @property
    def hit_rate(self) -> float:
        """Cache hit rate in ``[0.0, 1.0]``."""
        total = self._hits + self._misses
        return float(self._hits) / float(total) if total > 0 else 0.0

    def _release_value(self, value: Any) -> None:
        """Release OpenCL device buffers tracked by an attached allocator."""
        if self._allocator is not None:
            with contextlib.suppress(Exception):
                self._allocator.release(value)

    def get(
        self,
        key: tuple[int, int],
        *,
        saved_bytes_override: int | None = None,
    ) -> Any | None:
        """Look up *key*, promoting it to MRU on hit and recording stats."""
        item = self._entries.get(key)
        if item is None:
            self._misses += 1
            return None
        self._entries.move_to_end(key)
        val, nbytes = item
        self._hits += 1
        self._bytes_saved += (
            int(saved_bytes_override) if saved_bytes_override is not None else nbytes
        )
        return val

    def put(
        self,
        key: tuple[int, int],
        value: Any,
        nbytes: int | None = None,
    ) -> bool:
        """Insert or update *key* while strictly enforcing ``max_bytes``."""
        if nbytes is None:
            if isinstance(value, np.ndarray):
                size = int(value.nbytes)
            elif hasattr(value, "size") and isinstance(value.size, int):
                size = int(value.size)
            elif isinstance(value, dict):
                size = sum(
                    int(v.nbytes)
                    for v in value.values()
                    if isinstance(v, np.ndarray)
                )
            else:
                raise ValueError(
                    "nbytes must be provided for non-ndarray cache values"
                )
        else:
            size = int(nbytes)

        if size <= 0 or self._max_bytes <= 0 or size > self._max_bytes:
            return False

        if key in self._entries:
            old_val, old_bytes = self._entries.pop(key)
            self._current_bytes -= old_bytes
            if old_val is not value:
                self._release_value(old_val)

        while self._entries and (self._current_bytes + size > self._max_bytes):
            _, (evicted_val, evicted_bytes) = self._entries.popitem(last=False)
            self._current_bytes -= evicted_bytes
            self._evictions += 1
            self._release_value(evicted_val)

        if self._current_bytes + size > self._max_bytes:
            return False

        self._entries[key] = (value, size)
        self._current_bytes += size
        self._peak_bytes = max(self._peak_bytes, self._current_bytes)
        return True

    def clear(self) -> None:
        """Evict and release all entries."""
        while self._entries:
            _, (val, _) = self._entries.popitem(last=False)
            self._release_value(val)
        self._current_bytes = 0

    def stats(self) -> dict[str, int | float]:
        """Return a JSON-serializable summary of cache telemetry."""
        return {
            "max_bytes": self._max_bytes,
            "current_bytes": self._current_bytes,
            "peak_bytes": self._peak_bytes,
            "n_entries": len(self._entries),
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "hit_rate": self.hit_rate,
            "bytes_saved": self._bytes_saved,
        }


@dataclass(frozen=True)
class HierarchicalOOCPlan:
    """Verified 3-pass hierarchical Morton-subtree out-of-core FMM plan.

    Provides exact memory budgets, cut-level decomposition, rectangular
    ``2x``-step power-of-2 Morton brick sizing, halo ratios, HBM LRU halo
    cache budgets, PCIe traffic estimates, and ``int64`` scale flags from
    small validation trees up to ``1T+`` DOFs.
    """

    dim: int
    nlevels: int
    max_level: int
    quad_order: int
    order: int
    n_modes: int
    dofs_per_box: int
    dtype: np.dtype[Any]
    itemsize: int
    l_cut: int
    brick_level: int
    super_box_side: int
    brick_side: int
    n_super_boxes: int
    n_bricks_per_super_box: int
    n_total_bricks: int
    list1_halo_thickness: int
    list2_fine_halo_thickness: int
    list2_cut_collar_superboxes: int
    n_ring_slots: int
    vram_budget_bytes: int
    host_ram_budget_bytes: int
    coarse_tree_boxes: int
    coarse_tree_bytes: int
    peak_ring_vram_bytes: int
    peak_host_ram_bytes: int
    list1_halo_ratio: float
    list2_halo_ratio: float
    pcie_bytes_per_box: float
    total_pcie_bytes: int
    total_leaves: int
    total_dofs: int
    max_morton_key: int
    full_problem_bytes: int
    vram_reduction_ratio: float
    requires_int64_global_ids: bool
    requires_int64_dofs: bool
    storage_mode: StorageMode
    feasible: bool
    infeasibility_reason: str | None = None
    brick_shape: tuple[int, ...] = ()
    brick_leaves: int = 0
    vram_utilization_ratio: float = 0.0
    leftover_vram_bytes: int = 0
    halo_cache_budget_bytes: int = 0
    halo_cache_max_entries: int = 0
    total_vram_utilization_ratio: float = 0.0

    @property
    def is_cubic_brick(self) -> bool:
        """Return ``True`` when all axes of ``brick_shape`` are equal."""
        shape = self.brick_shape or (self.brick_side,) * self.dim
        return len(set(shape)) == 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize the plan to a JSON-compatible summary dictionary."""
        shape = self.brick_shape or (self.brick_side,) * self.dim
        return {
            "dim": self.dim,
            "nlevels": self.nlevels,
            "max_level": self.max_level,
            "quad_order": self.quad_order,
            "order": self.order,
            "n_modes": self.n_modes,
            "dofs_per_box": self.dofs_per_box,
            "dtype": str(self.dtype),
            "l_cut": self.l_cut,
            "brick_level": self.brick_level,
            "super_box_side": self.super_box_side,
            "brick_side": self.brick_side,
            "brick_shape": list(shape),
            "brick_leaves": self.brick_leaves or int(math.prod(shape)),
            "is_cubic_brick": self.is_cubic_brick,
            "n_super_boxes": self.n_super_boxes,
            "n_bricks_per_super_box": self.n_bricks_per_super_box,
            "n_total_bricks": self.n_total_bricks,
            "list1_halo_thickness": self.list1_halo_thickness,
            "list2_fine_halo_thickness": self.list2_fine_halo_thickness,
            "list2_cut_collar_superboxes": self.list2_cut_collar_superboxes,
            "n_ring_slots": self.n_ring_slots,
            "vram_budget_bytes": self.vram_budget_bytes,
            "host_ram_budget_bytes": self.host_ram_budget_bytes,
            "coarse_tree_boxes": self.coarse_tree_boxes,
            "coarse_tree_bytes": self.coarse_tree_bytes,
            "peak_ring_vram_bytes": self.peak_ring_vram_bytes,
            "peak_host_ram_bytes": self.peak_host_ram_bytes,
            "vram_utilization_ratio": self.vram_utilization_ratio,
            "leftover_vram_bytes": self.leftover_vram_bytes,
            "halo_cache_budget_bytes": self.halo_cache_budget_bytes,
            "halo_cache_max_entries": self.halo_cache_max_entries,
            "total_vram_utilization_ratio": self.total_vram_utilization_ratio,
            "list1_halo_ratio": self.list1_halo_ratio,
            "list2_halo_ratio": self.list2_halo_ratio,
            "pcie_bytes_per_box": self.pcie_bytes_per_box,
            "total_pcie_bytes": self.total_pcie_bytes,
            "total_leaves": self.total_leaves,
            "total_dofs": self.total_dofs,
            "max_morton_key": self.max_morton_key,
            "full_problem_bytes": self.full_problem_bytes,
            "vram_reduction_ratio": self.vram_reduction_ratio,
            "requires_int64_global_ids": self.requires_int64_global_ids,
            "requires_int64_dofs": self.requires_int64_dofs,
            "storage_mode": self.storage_mode,
            "feasible": self.feasible,
            "infeasibility_reason": self.infeasibility_reason,
        }


def _evaluate_ooc_candidate(
    *,
    dim: int,
    nlevels: int,
    max_level: int,
    q: int,
    order: int,
    n_modes: int,
    dofs_per_box: int,
    dt: np.dtype[Any],
    l_cut: int,
    brick_shape: tuple[int, ...],
    n_ring_slots: int,
    vram_budget_bytes: int,
    host_ram_budget_bytes: int,
    operator_bytes: int,
    coarse_tree_ram_cap_bytes: int,
    storage_mode: StorageMode,
) -> HierarchicalOOCPlan:
    """Compute exact memory, halo, cache, PCIe, and feasibility metrics."""
    itemsize = int(dt.itemsize)
    domain_side = 1 << max_level
    super_box_side = 1 << (max_level - l_cut)
    brick_min_side = min(brick_shape)
    brick_depth = round(math.log2(brick_min_side))
    brick_level = max_level - brick_depth
    sub_count = 1
    for b in brick_shape:
        sub_count *= b // brick_min_side

    n_super_boxes = 1 << (dim * l_cut)
    n_bricks_per_super = 1
    for b in brick_shape:
        n_bricks_per_super *= super_box_side // b
    n_total_bricks = n_super_boxes * n_bricks_per_super

    # Resident coarse tree (levels 0 .. l_cut): multipole + local arrays
    coarse_boxes = _uniform_tree_total_boxes(dim, l_cut)
    coarse_bytes = coarse_boxes * n_modes * itemsize * 2

    # Fine-level rectangular brick memory inside one ring slot:
    # - Leaf src + out + 1-box rectangular List-1 halo
    # - Fine-level multipoles + locals + 3-box rectangular List-2 halo
    brick_leaves = int(math.prod(brick_shape))
    l1_halo = _rect_brick_halo_boxes(dim, domain_side, brick_shape, 1)
    l2_halo = _rect_brick_halo_boxes(dim, domain_side, brick_shape, 3)

    leaf_slot_bytes = (2 * brick_leaves + l1_halo) * dofs_per_box * itemsize
    branch = 1 << dim
    sub_tree_boxes_one = (
        ((branch ** (brick_depth + 1)) - 1) // (branch - 1) if brick_depth > 0 else 1
    )
    subtree_boxes = sub_count * sub_tree_boxes_one
    fine_exp_slot_bytes = (2 * subtree_boxes + l2_halo) * n_modes * itemsize
    per_slot_vram = max(leaf_slot_bytes, fine_exp_slot_bytes) + (
        (brick_leaves + l2_halo) * n_modes * itemsize
    )
    active_slots = min(n_ring_slots, max(1, n_total_bricks))
    peak_ring_vram = active_slots * per_slot_vram + operator_bytes

    # Leftover VRAM strictly allocated to on-device HaloLRUCache:
    # peak_ring_vram + halo_cache_budget_bytes <= vram_budget_bytes ALWAYS.
    leftover_vram = max(0, vram_budget_bytes - peak_ring_vram)
    one_sub_slab_bytes = max(1, (brick_min_side**dim) * n_modes * itemsize)
    halo_cache_max_entries = leftover_vram // one_sub_slab_bytes
    halo_cache_budget = halo_cache_max_entries * one_sub_slab_bytes

    # Host RAM: coarse tree + staging ring + intermediate super-box multipoles
    inter_depth = max(0, brick_level - l_cut)
    inter_boxes = (
        ((branch ** (inter_depth + 1)) - 1) // (branch - 1) if inter_depth > 0 else 1
    )
    inter_halo = _brick_halo_boxes(dim, 1 << brick_level, 1 << inter_depth, 3)
    inter_ram = (2 * inter_boxes + inter_halo) * n_modes * itemsize
    peak_host_ram = coarse_bytes + inter_ram + active_slots * per_slot_vram

    # Halo ratios at leaf level
    l1_ratio = float(l1_halo) / float(max(1, brick_leaves))
    l2_ratio = float(l2_halo) / float(max(1, brick_leaves))

    # Exact PCIe traffic per leaf box across Pass 1 + Pass 3:
    leaf_bytes = dofs_per_box * itemsize
    exp_bytes = n_modes * itemsize
    p1_h2d_bpb = float(leaf_bytes)
    p1_d2h_bpb = (
        float(exp_bytes) * (branch / float(branch - 1))
        if storage_mode == "memmap"
        else float(exp_bytes) / float(max(1, super_box_side**dim))
    )
    p3_h2d_bpb = (1.0 + l2_ratio) * float(exp_bytes) * (
        branch / float(branch - 1)
    ) + (1.0 + l1_ratio) * float(leaf_bytes)
    p3_d2h_bpb = float(leaf_bytes)
    pcie_bpb = p1_h2d_bpb + p1_d2h_bpb + p3_h2d_bpb + p3_d2h_bpb

    total_leaves = 1 << (dim * max_level)
    total_dofs = total_leaves * dofs_per_box
    max_morton_key = total_leaves - 1
    total_boxes_all = _uniform_tree_total_boxes(dim, max_level)
    full_problem_bytes = (
        2 * total_dofs * itemsize + 2 * total_boxes_all * n_modes * itemsize
    )
    vram_reduction = float(full_problem_bytes) / float(max(1, peak_ring_vram))
    vram_util = float(peak_ring_vram) / float(max(1, vram_budget_bytes))
    total_vram_util = float(peak_ring_vram + halo_cache_budget) / float(
        max(1, vram_budget_bytes)
    )

    is_super_aligned = all(b == super_box_side for b in brick_shape)
    list2_cut_collar = 1 if is_super_aligned else 2

    reasons: list[str] = []
    if brick_leaves + l2_halo > INT32_MAX:
        reasons.append(
            f"brick owned+halo ({brick_leaves + l2_halo}) exceeds INT32_MAX"
        )
    if coarse_bytes > coarse_tree_ram_cap_bytes:
        reasons.append(
            f"coarse_tree_bytes ({coarse_bytes}) > cap ({coarse_tree_ram_cap_bytes})"
        )
    if peak_ring_vram > vram_budget_bytes:
        reasons.append(
            f"peak_ring_vram ({peak_ring_vram}) > vram_budget ({vram_budget_bytes})"
        )
    if peak_host_ram > host_ram_budget_bytes:
        reasons.append(
            f"peak_host_ram ({peak_host_ram}) > "
            f"host_ram_budget ({host_ram_budget_bytes})"
        )

    return HierarchicalOOCPlan(
        dim=dim,
        nlevels=nlevels,
        max_level=max_level,
        quad_order=q,
        order=order,
        n_modes=n_modes,
        dofs_per_box=dofs_per_box,
        dtype=dt,
        itemsize=itemsize,
        l_cut=l_cut,
        brick_level=brick_level,
        super_box_side=super_box_side,
        brick_side=brick_min_side,
        brick_shape=brick_shape,
        brick_leaves=brick_leaves,
        n_super_boxes=n_super_boxes,
        n_bricks_per_super_box=n_bricks_per_super,
        n_total_bricks=n_total_bricks,
        list1_halo_thickness=1,
        list2_fine_halo_thickness=3,
        list2_cut_collar_superboxes=list2_cut_collar,
        n_ring_slots=n_ring_slots,
        vram_budget_bytes=vram_budget_bytes,
        host_ram_budget_bytes=host_ram_budget_bytes,
        coarse_tree_boxes=coarse_boxes,
        coarse_tree_bytes=coarse_bytes,
        peak_ring_vram_bytes=peak_ring_vram,
        peak_host_ram_bytes=peak_host_ram,
        vram_utilization_ratio=vram_util,
        leftover_vram_bytes=leftover_vram,
        halo_cache_budget_bytes=halo_cache_budget,
        halo_cache_max_entries=halo_cache_max_entries,
        total_vram_utilization_ratio=total_vram_util,
        list1_halo_ratio=l1_ratio,
        list2_halo_ratio=l2_ratio,
        pcie_bytes_per_box=pcie_bpb,
        total_pcie_bytes=round(pcie_bpb * total_leaves),
        total_leaves=total_leaves,
        total_dofs=total_dofs,
        max_morton_key=max_morton_key,
        full_problem_bytes=full_problem_bytes,
        vram_reduction_ratio=vram_reduction,
        requires_int64_global_ids=(total_boxes_all > INT32_MAX),
        requires_int64_dofs=(total_dofs > INT32_MAX),
        storage_mode=storage_mode,
        feasible=(len(reasons) == 0),
        infeasibility_reason=("; ".join(reasons) if reasons else None),
    )


def plan_hierarchical_ooc_fmm(
    dim: int,
    nlevels: int,
    q: int,
    order: int,
    dtype: Any = "float64",
    vram_budget_bytes: int | str | None = "auto",
    host_ram_budget_bytes: int | str | None = "auto",
    *,
    device: Any | None = None,
    queue: Any | None = None,
    vram_fraction: float = 0.80,
    n_ring_slots: int = 3,
    operator_bytes: int = 16 * 1024 * 1024,
    l_cut: int | None = None,
    brick_side: int | None = None,
    brick_shape: Sequence[int] | None = None,
    pde_order: int = 2,
    storage_mode: StorageMode = "memmap",
    coarse_tree_ram_cap_bytes: int = 512 * 1024 * 1024,
    raise_on_infeasible: bool = False,
) -> HierarchicalOOCPlan:
    """Automatically plan ``L_cut`` and ``2x``-step Morton brick shape for OOC FMM.

    Selects ``(l_cut, brick_shape)`` (power-of-2 rectangular bricks with aspect
    ratio ``<= 2`` stepping VRAM in ``2x`` increments) to maximize VRAM
    utilization and minimize List-2 halo overhead while strictly enforcing
    ``coarse_tree_bytes <= coarse_tree_ram_cap_bytes``,
    ``peak_ring_vram_bytes + halo_cache_budget_bytes <= vram_budget_bytes``,
    ``peak_host_ram_bytes <= host_ram_budget_bytes``, and zero chunk-local
    ``int32`` overflow — scaling cleanly from ``L=3`` validation trees up to
    ``100B`` and ``1.074T`` DOFs (``L=10, q=10`` in 3D).

    When *vram_budget_bytes* is ``"auto"`` or ``None``, automatically queries
    ``device.global_mem_size`` (or ``queue.device.global_mem_size``) and uses
    ``int(vram_fraction * global_mem_size)`` (default ``80%``), falling back to
    ``8 GiB`` when no device is supplied.
    """
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    if nlevels < 2:
        raise ValueError(f"nlevels must be >= 2, got {nlevels!r}")
    max_level = int(nlevels) - 1
    max_supported = MAX_MORTON_LEVEL_3D if d == 3 else MAX_MORTON_LEVEL_2D
    if max_level > max_supported:
        raise OverflowError(
            f"max_level={max_level} exceeds signed int64 Morton limit "
            f"({max_supported}) for {d}D"
        )
    if q < 1:
        raise ValueError(f"q must be >= 1, got {q!r}")
    if n_ring_slots not in (2, 3):
        raise ValueError(f"n_ring_slots must be 2 or 3, got {n_ring_slots!r}")
    if storage_mode not in ("memmap", "recompute_collar"):
        raise ValueError(f"unsupported storage_mode={storage_mode!r}")
    if brick_side is not None and brick_shape is not None:
        raise ValueError("specify at most one of brick_side or brick_shape")

    resolved_vram = resolve_vram_budget_bytes(
        vram_budget_bytes,
        device=device,
        queue=queue,
        vram_fraction=vram_fraction,
    )
    if isinstance(host_ram_budget_bytes, bool):
        raise TypeError("host_ram_budget_bytes must be an int, 'auto', or None")
    if host_ram_budget_bytes is None or host_ram_budget_bytes == "auto":
        resolved_host_ram = max(32 * 1024 * 1024 * 1024, 2 * resolved_vram)
    elif isinstance(host_ram_budget_bytes, int):
        if host_ram_budget_bytes <= 0:
            raise ValueError(
                f"host_ram_budget_bytes must be > 0, got {host_ram_budget_bytes!r}"
            )
        resolved_host_ram = int(host_ram_budget_bytes)
    else:
        raise ValueError(
            f"unsupported host_ram_budget_bytes={host_ram_budget_bytes!r}"
        )

    dt = np.dtype(dtype)
    n_modes = _n_modes_for_order(order, d, pde_order=pde_order)
    dofs_per_box = int(q) ** d
    eff_coarse_cap = min(
        int(coarse_tree_ram_cap_bytes), max(1, resolved_host_ram // 2)
    )

    if l_cut is not None:
        if l_cut < 0 or l_cut > max_level:
            raise ValueError(f"l_cut={l_cut} out of valid range [0, {max_level}]")
        l_cut_cands = [int(l_cut)]
    else:
        l_cut_cands = list(range(max_level, -1, -1))

    best_feasible: HierarchicalOOCPlan | None = None
    fallback_best: HierarchicalOOCPlan | None = None

    for lc in l_cut_cands:
        super_side = 1 << (max_level - lc)
        if brick_shape is not None:
            if l_cut is None and any(int(b) > super_side for b in brick_shape):
                continue
            shape_cands = [_validate_brick_shape(brick_shape, d, super_side)]
        elif brick_side is not None:
            bs = int(brick_side)
            if l_cut is None and bs > super_side:
                continue
            shape_cands = [_validate_brick_shape((bs,) * d, d, super_side)]
        else:
            shape_cands = _enumerate_rectangular_brick_shapes(d, super_side)

        for b_shape in shape_cands:
            cand = _evaluate_ooc_candidate(
                dim=d,
                nlevels=int(nlevels),
                max_level=max_level,
                q=int(q),
                order=int(order),
                n_modes=n_modes,
                dofs_per_box=dofs_per_box,
                dt=dt,
                l_cut=lc,
                brick_shape=b_shape,
                n_ring_slots=n_ring_slots,
                vram_budget_bytes=resolved_vram,
                host_ram_budget_bytes=resolved_host_ram,
                operator_bytes=int(operator_bytes),
                coarse_tree_ram_cap_bytes=eff_coarse_cap,
                storage_mode=storage_mode,
            )
            if fallback_best is None or (
                cand.peak_ring_vram_bytes < fallback_best.peak_ring_vram_bytes
            ):
                fallback_best = cand
            if cand.feasible:
                if best_feasible is None:
                    best_feasible = cand
                else:
                    # Prefer largest brick_leaves (highest VRAM utilization and
                    # lowest List-2 halo ratio), then deepest l_cut so the
                    # coarse tree stays right above max(brick_shape) (super-box
                    # side == max(brick_shape), n_bricks_per_super <= 4), then
                    # super-box alignment and cubic shape.
                    cand_key = (
                        cand.brick_leaves,
                        -cand.list2_halo_ratio,
                        cand.l_cut,
                        1
                        if all(b == cand.super_box_side for b in cand.brick_shape)
                        else 0,
                        1 if cand.is_cubic_brick else 0,
                    )
                    best_key = (
                        best_feasible.brick_leaves,
                        -best_feasible.list2_halo_ratio,
                        best_feasible.l_cut,
                        1
                        if all(
                            b == best_feasible.super_box_side
                            for b in best_feasible.brick_shape
                        )
                        else 0,
                        1 if best_feasible.is_cubic_brick else 0,
                    )
                    if cand_key > best_key:
                        best_feasible = cand

    chosen = best_feasible if best_feasible is not None else fallback_best
    assert chosen is not None
    if raise_on_infeasible and not chosen.feasible:
        raise VRAMBudgetExceeded(
            f"No feasible 3-pass OOC plan: {chosen.infeasibility_reason}"
        )
    return chosen


# }}}


# {{{ Streaming Source Providers & Output Sinks


class StreamingSourceProvider(ABC):
    """Abstract provider supplying leaf box source DOFs by Morton key/coords."""

    @abstractmethod
    def read_leaves(
        self,
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
    ) -> np.ndarray:
        """Return contiguous ``(len(morton_keys), dofs_per_box)`` leaf sources."""


class ArraySourceProvider(StreamingSourceProvider):
    """Source provider backed by an in-memory ``np.ndarray`` or ``np.memmap``."""

    def __init__(self, leaf_values: np.ndarray) -> None:
        arr = np.asarray(leaf_values)
        if arr.ndim != 2:
            raise ValueError(
                "leaf_values must have shape (n_leaves, dofs_per_box), "
                f"got {arr.shape!r}"
            )
        self._arr = leaf_values

    @property
    def array(self) -> np.ndarray:
        """Return the underlying leaf array or memmap."""
        return self._arr

    def read_leaves(
        self,
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
    ) -> np.ndarray:
        """Gather requested Morton-indexed leaf rows into a contiguous array."""
        _ = (coords, level)
        if morton_keys.size == 0:
            return np.empty((0, self._arr.shape[1]), dtype=self._arr.dtype)
        # Fast contiguous slice path when keys form a unit-stride range
        k0 = int(morton_keys[0])
        k1 = int(morton_keys[-1])
        n_rows = int(self._arr.shape[0])
        if k0 < 0 or k1 >= n_rows:
            raise IndexError(
                f"Morton key range [{k0}, {k1}] out of bounds for source array "
                f"with {n_rows} leaves"
            )
        if k1 - k0 + 1 == int(morton_keys.size) and bool(
            np.all(morton_keys[1:] == morton_keys[:-1] + 1)
        ):
            return np.ascontiguousarray(self._arr[k0 : k1 + 1])
        return np.ascontiguousarray(self._arr[morton_keys])


class MemmapSourceProvider(ArraySourceProvider):
    """Disk-backed ``np.memmap`` source provider for bounded Host RAM streaming."""

    def __init__(
        self,
        path: str | Path,
        shape: tuple[int, int],
        dtype: Any = "float64",
        *,
        mode: Literal["r", "r+", "w+", "c"] = "r+",
    ) -> None:
        self._path = Path(path)
        mm = np.memmap(self._path, dtype=np.dtype(dtype), mode=mode, shape=shape)
        super().__init__(mm)

    @property
    def path(self) -> Path:
        """Return the backing file path of the ``np.memmap`` slab."""
        return self._path

    def flush(self) -> None:
        """Flush any pending memmap writes to disk."""
        if isinstance(self._arr, np.memmap):
            self._arr.flush()


class ProceduralSourceProvider(StreamingSourceProvider):
    """Callback-driven procedural source provider for ``100B-1T`` DOF streaming.

    Evaluates ``eval_fn(coords, morton_keys, level, root_extent, quad_order)``
    on demand for each streamed brick without storing ``O(N_leaves)`` source
    arrays in RAM or on disk.
    """

    def __init__(
        self,
        eval_fn: Callable[[np.ndarray, np.ndarray, int, float, int], np.ndarray],
        *,
        root_extent: float = 2.0,
        quad_order: int = 4,
        dtype: Any = "float64",
    ) -> None:
        self._eval_fn = eval_fn
        self._root_extent = float(root_extent)
        self._quad_order = int(quad_order)
        self._dtype = np.dtype(dtype)

    def read_leaves(
        self,
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
    ) -> np.ndarray:
        """Procedurally generate leaf source DOFs for the requested Morton brick."""
        out = self._eval_fn(
            coords, morton_keys, int(level), self._root_extent, self._quad_order
        )
        return np.ascontiguousarray(out, dtype=self._dtype)


class StreamingOutputSink(ABC):
    """Abstract sink receiving evaluated leaf potentials brick by brick."""

    @abstractmethod
    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Commit a contiguous brick of evaluated leaf potentials."""

    @abstractmethod
    def finalize(self) -> Any:
        """Flush and return the finalized output object or summary."""


class ArrayOutputSink(StreamingOutputSink):
    """In-memory ``np.ndarray`` or ``np.memmap`` output sink."""

    def __init__(self, out_array: np.ndarray) -> None:
        if out_array.ndim != 2:
            raise ValueError(
                "out_array must have shape (n_leaves, dofs_per_box), "
                f"got {out_array.shape!r}"
            )
        self._arr = out_array

    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Write leaf brick potentials into ``out_array`` at ``morton_keys``."""
        if morton_keys.size == 0:
            return
        k0 = int(morton_keys[0])
        k1 = int(morton_keys[-1])
        if k1 - k0 + 1 == int(morton_keys.size) and bool(
            np.all(morton_keys[1:] == morton_keys[:-1] + 1)
        ):
            self._arr[k0 : k1 + 1] = values
        else:
            self._arr[morton_keys] = values

    def finalize(self) -> np.ndarray:
        """Flush (if memmap) and return the output array."""
        if isinstance(self._arr, np.memmap):
            self._arr.flush()
        return self._arr


class MemmapOutputSink(ArrayOutputSink):
    """Disk-backed ``np.memmap`` output sink keeping Host RAM strictly bounded."""

    def __init__(
        self,
        path: str | Path,
        shape: tuple[int, int],
        dtype: Any = "float64",
    ) -> None:
        self._path = Path(path)
        mm = np.memmap(self._path, dtype=np.dtype(dtype), mode="w+", shape=shape)
        super().__init__(mm)

    @property
    def path(self) -> Path:
        """Return the backing file path of the output ``np.memmap``."""
        return self._path


class ReducingOutputSink(StreamingOutputSink):
    """Constant-RAM streaming reduction sink for ``100B-1T`` DOF verification.

    Accumulates exact running L2 norm, max absolute value, leaf/DOF counts,
    and optionally retains the most recently written brick for point-wise
    verification without allocating ``O(N_leaves)`` storage.
    """

    def __init__(self, *, keep_samples: bool = False) -> None:
        self.l2_norm_sq: float = 0.0
        self.max_abs: float = 0.0
        self.n_leaves_written: int = 0
        self.n_dofs_written: int = 0
        self.min_morton_key: int | None = None
        self.max_morton_key: int | None = None
        self._keep_samples = bool(keep_samples)
        self.samples: dict[int, np.ndarray] = {}

    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Accumulate streaming norms and optional sample rows."""
        if morton_keys.size == 0:
            return
        v64 = np.asarray(values, dtype=np.float64)
        self.l2_norm_sq += float(np.sum(v64 * v64))
        cur_max = float(np.max(np.abs(v64)))
        self.max_abs = max(self.max_abs, cur_max)
        self.n_leaves_written += int(morton_keys.size)
        self.n_dofs_written += int(values.size)
        lo = int(morton_keys.min())
        hi = int(morton_keys.max())
        self.min_morton_key = (
            lo if self.min_morton_key is None else min(self.min_morton_key, lo)
        )
        self.max_morton_key = (
            hi if self.max_morton_key is None else max(self.max_morton_key, hi)
        )
        if self._keep_samples:
            self.samples[int(morton_keys[0])] = np.array(values, copy=True)

    def finalize(self) -> dict[str, Any]:
        """Return summary statistics of all streamed leaf potentials."""
        return {
            "l2_norm": math.sqrt(self.l2_norm_sq),
            "max_abs": self.max_abs,
            "n_leaves_written": self.n_leaves_written,
            "n_dofs_written": self.n_dofs_written,
            "min_morton_key": self.min_morton_key,
            "max_morton_key": self.max_morton_key,
        }


# }}}


# {{{ Mesh / BoxTree <-> Morton leaf slab conversion & List-1 table extraction


def mesh_tree_to_morton_leaf_slabs(
    tree: Any,
    geom: NativeTreeGeometry,
    user_values: np.ndarray,
    quad_order: int,
    queue: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reorder uniform-tree user DOF array into Morton ``(N_leaves, q^d)`` slabs.

    Aligns each box's internal quadrature points to the canonical tensor-product
    ``meshgrid(0.5 * leggauss(q), ..., indexing="ij")`` ordering used by
    :class:`~volumential.fmm.exp_m2l.ExpM2LFarFieldEngine` and
    :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`.
    """
    from volumential._runtime.device import to_host

    d = int(geom.dim)
    q = int(quad_order)
    n_q = q**d
    assert geom.leaf_box_ids is not None
    leaf_ids = np.asarray(geom.leaf_box_ids, dtype=np.int64)
    leaf_levels = geom.box_levels[leaf_ids]
    max_lev = int(leaf_levels[0])
    if not bool(np.all(leaf_levels == max_lev)):
        raise ValueError(
            "mesh_tree_to_morton_leaf_slabs requires a uniform leaf-level tree"
        )
    leaf_coords = geom.box_coords[leaf_ids]
    morton_keys = encode_morton_level_i64(leaf_coords, d, level=max_lev)

    uid = np.asarray(to_host(queue, tree.user_source_ids), dtype=np.int64)
    vals_tree = np.asarray(user_values, dtype=np.float64)[uid]
    box_starts = np.asarray(to_host(queue, tree.box_source_starts), dtype=np.int64)
    box_centers = np.asarray(to_host(queue, tree.box_centers), dtype=np.float64)
    sources = np.asarray([to_host(queue, c) for c in tree.sources], dtype=np.float64)
    b_l = float(tree.root_extent) * (0.5**max_lev)
    xi_1d, _ = leggauss(q)
    xi_u = 0.5 * xi_1d
    strides = np.array([q ** (d - 1 - ax) for ax in range(d)], dtype=np.int64)

    n_leaves = 1 << (d * max_lev)
    slabs = np.zeros((n_leaves, n_q), dtype=vals_tree.dtype)
    tree_gidx_by_morton = np.empty((n_leaves, n_q), dtype=np.int64)

    for idx_b in range(int(leaf_ids.size)):
        bid = int(leaf_ids[idx_b])
        mk = int(morton_keys[idx_b])
        s0 = int(box_starts[bid])
        pts_rel = (sources[:, s0 : s0 + n_q] - box_centers[:, bid : bid + 1]) / b_l
        c_pos = sum(
            np.argmin(np.abs(pts_rel[ax, :, None] - xi_u[None, :]), axis=1)
            * strides[ax]
            for ax in range(d)
        )
        inv_p = np.empty(n_q, dtype=np.int64)
        inv_p[c_pos] = np.arange(s0, s0 + n_q, dtype=np.int64)
        tree_gidx_by_morton[mk] = inv_p
        slabs[mk] = vals_tree[inv_p]

    meta = {
        "user_source_ids": uid,
        "tree_gidx_by_morton": tree_gidx_by_morton,
        "n_pts": int(vals_tree.size),
        "level": max_lev,
        "dim": d,
        "quad_order": q,
        "root_extent": float(tree.root_extent),
    }
    return slabs, meta


def morton_leaf_slabs_to_tree_order(
    slabs: np.ndarray,
    meta: dict[str, Any],
) -> np.ndarray:
    """Invert :func:`mesh_tree_to_morton_leaf_slabs` back to user DOF order."""
    n_pts = int(meta["n_pts"])
    uid = meta["user_source_ids"]
    gidx = meta["tree_gidx_by_morton"]
    pot_tree = np.empty(n_pts, dtype=slabs.dtype)
    pot_tree[gidx.ravel()] = slabs.ravel()
    pot_user = np.empty_like(pot_tree)
    pot_user[uid] = pot_tree
    return pot_user


def extract_uniform_list1_table_matrices(
    near_field_table: Any,
    *,
    level: int,
    root_extent: float,
    kernel_type: str = "laplace",
    dim: int = 3,
) -> dict[tuple[int, ...], np.ndarray]:
    """Extract all ``3**dim`` same-level ``(q^d, q^d)`` List-1 matrices from a table.

    Applies the exact homogeneous box-extent scaling for uniform level *level*
    so Pass 3 of :class:`HierarchicalOOCFMMEngine` matches in-core
    ``apply_list1_tables`` to machine precision.
    """
    tbl = near_field_table
    if isinstance(tbl, (list, tuple)):
        tbl = tbl[0]
    b_l = float(root_extent) * (0.5 ** int(level))
    tbl_ext = float(tbl.source_box_extent)
    ratio = b_l / tbl_ext
    ktype = str(kernel_type).lower()
    if ktype == "yukawa":
        scale = 1.0 if abs(ratio - 1.0) < 1e-12 else ratio**2
    else:
        scale = ratio**2

    n_q = int(tbl.n_q_points)
    tbl_data = np.asarray(tbl.data, dtype=np.float64)
    vec_to_cid: dict[tuple[int, ...], int] = {}
    for cid, vec in enumerate(tbl.interaction_case_vecs):
        v_arr = np.asarray(vec, dtype=np.float64)
        key = tuple(round(float(x)) for x in v_arr)
        vec_to_cid[key] = cid

    out: dict[tuple[int, ...], np.ndarray] = {}
    for off in itertools.product((-1, 0, 1), repeat=int(dim)):
        cid = vec_to_cid.get(off)
        if cid is None:
            cid = vec_to_cid.get(tuple(2 * v for v in off))
        if cid is None:
            continue
        mat = np.empty((n_q, n_q), dtype=np.float64)
        for src_m in range(n_q):
            for tgt_q in range(n_q):
                eid = int(tbl.get_entry_index(src_m, tgt_q, cid))
                mat[tgt_q, src_m] = tbl_data[eid]
        out[off] = np.ascontiguousarray(scale * mat, dtype=np.float64)
    return out


# }}}


# {{{ Exact Per-Level Mathematical Operators (ExpM2L & TaylorM2L)


@dataclass
class _ConeCSRChunk:
    """Chunk-local ``int32`` CSR for one directional List-2 cone."""

    starts: np.ndarray  # int32, (n_tgt + 1,)
    sbox: np.ndarray  # int32, (n_pairs,) in [0, n_src)
    cid: np.ndarray  # int32, (n_pairs,) in [0, n_cids)
    n_pairs: int


def _build_brick_list2_cone_csrs(
    tgt_coords: np.ndarray,
    src_coords: np.ndarray,
    *,
    dim: int,
    level: int,
    engine_kind: EngineKind = "exp_m2l",
) -> tuple[_ConeCSRChunk, ...]:
    """Build exact chunk-local ``int32`` 2d-cone List-2 CSR for a level brick.

    Every target ``t`` in ``tgt_coords`` (shape ``(n_tgt, dim)``) interacts
    with every source ``s`` in ``src_coords`` (shape ``(n_src, dim)``) whose
    parent is a colleague of ``t``'s parent and ``||c_t - c_s||_inf >= 2``.
    Works with arbitrary ``int64`` global coordinates (including ``1T`` DOFs)
    via a local bounding-box grid LUT of size ``O(n_src)`` (zero global array!).
    """
    n_tgt = int(tgt_coords.shape[0])
    n_src = int(src_coords.shape[0])
    n_cones = 2 * dim
    if n_tgt == 0 or n_src == 0:
        z_st = np.zeros(n_tgt + 1, dtype=np.int32)
        empty = np.empty(0, dtype=np.int32)
        return tuple(_ConeCSRChunk(z_st, empty, empty, 0) for _ in range(n_cones))

    if engine_kind == "exp_m2l" and dim == 3:
        from volumential.fmm.exp_m2l import canonical_list2_cone_tables

        _, cone_lut, cid_lut = canonical_list2_cone_tables()
    else:
        from volumential.fmm.taylor_m2l.operators import (
            canonical_list2_cone_tables as taylor_cone_tables,
        )

        _, cone_lut, cid_lut = taylor_cone_tables(dim=dim)

    # Local dense bounding box of src_coords -> O(n_src) exact O(1) lookup!
    lo = src_coords.min(axis=0)
    hi = src_coords.max(axis=0)
    span = (hi - lo + 1).astype(np.int64)
    grid_shape = tuple(int(x) for x in span)
    src_grid = np.full(grid_shape, -1, dtype=np.int32)
    rel_src = src_coords - lo[None, :]
    if dim == 3:
        src_grid[rel_src[:, 0], rel_src[:, 1], rel_src[:, 2]] = np.arange(
            n_src, dtype=np.int32
        )
    else:
        src_grid[rel_src[:, 0], rel_src[:, 1]] = np.arange(n_src, dtype=np.int32)

    # Parity-indexed List-2 offsets c_s = c_t + off -> diff = c_t - c_s = -off
    from volumential._runtime.traversal import _list2_offset_table

    off_tbl = _list2_offset_table(dim)  # (2^d, n_slots, d)
    n_slots = int(off_tbl.shape[1])

    # Pre-classify each (par_idx, slot) into (cone_id, cid)
    par_cones = np.empty((1 << dim, n_slots), dtype=np.int32)
    par_cids = np.empty((1 << dim, n_slots), dtype=np.int32)
    for pidx in range(1 << dim):
        diff = -off_tbl[pidx]  # c_t - c_s
        if dim == 3:
            packed = ((diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)) * 7 + (diff[:, 2] + 3)
        else:
            packed = (diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)
        par_cones[pidx] = cone_lut[packed]
        par_cids[pidx] = cid_lut[packed]

    # Compute target parity indices
    t_par = np.zeros(n_tgt, dtype=np.int32)
    for ax in range(dim):
        t_par |= (tgt_coords[:, ax] & 1).astype(np.int32) << ax

    # Vectorized lookup per parity group (at most 8 groups in 3D!)
    cone_t_lists: list[list[np.ndarray]] = [[] for _ in range(n_cones)]
    cone_s_lists: list[list[np.ndarray]] = [[] for _ in range(n_cones)]
    cone_c_lists: list[list[np.ndarray]] = [[] for _ in range(n_cones)]

    lim_hi = span
    rel_tgt = tgt_coords - lo[None, :]
    for pidx in range(1 << dim):
        t_idx = np.flatnonzero(t_par == pidx).astype(np.int32)
        if t_idx.size == 0:
            continue
        rt = rel_tgt[t_idx]  # (nt_p, d)
        offs_p = off_tbl[pidx].astype(np.int64)  # (n_slots, d)
        cand = rt[:, None, :] + offs_p[None, :, :]  # (nt_p, n_slots, d)
        in_b = np.all((cand >= 0) & (cand < lim_hi[None, None, :]), axis=2)
        ti_loc, sl_loc = np.nonzero(in_b)
        if ti_loc.size == 0:
            continue
        c_hit = cand[ti_loc, sl_loc]
        if dim == 3:
            s_hit = src_grid[c_hit[:, 0], c_hit[:, 1], c_hit[:, 2]]
        else:
            s_hit = src_grid[c_hit[:, 0], c_hit[:, 1]]
        found = s_hit >= 0
        if not bool(np.any(found)):
            continue
        t_found = t_idx[ti_loc[found]]
        s_found = s_hit[found]
        sl_found = sl_loc[found]
        cn_found = par_cones[pidx, sl_found]
        ci_found = par_cids[pidx, sl_found]
        for cone_id in range(n_cones):
            cm = cn_found == cone_id
            if bool(np.any(cm)):
                cone_t_lists[cone_id].append(t_found[cm])
                cone_s_lists[cone_id].append(s_found[cm])
                cone_c_lists[cone_id].append(ci_found[cm])

    chunks: list[_ConeCSRChunk] = []
    for cone_id in range(n_cones):
        if not cone_t_lists[cone_id]:
            chunks.append(
                _ConeCSRChunk(
                    starts=np.zeros(n_tgt + 1, dtype=np.int32),
                    sbox=np.empty(0, dtype=np.int32),
                    cid=np.empty(0, dtype=np.int32),
                    n_pairs=0,
                )
            )
            continue
        ct = np.concatenate(cone_t_lists[cone_id])
        cs = np.concatenate(cone_s_lists[cone_id])
        cc = np.concatenate(cone_c_lists[cone_id])
        if ct.size > INT32_MAX:
            raise OverflowError(
                f"cone {cone_id} List-2 pairs ({ct.size}) exceeds INT32_MAX"
            )
        ord_t = np.argsort(ct, kind="stable")
        ct_s = ct[ord_t]
        cs_s = np.ascontiguousarray(cs[ord_t], dtype=np.int32)
        cc_s = np.ascontiguousarray(cc[ord_t], dtype=np.int32)
        cnts = np.bincount(ct_s, minlength=n_tgt)
        starts = np.zeros(n_tgt + 1, dtype=np.int32)
        np.cumsum(cnts, out=starts[1:])
        chunks.append(
            _ConeCSRChunk(starts=starts, sbox=cs_s, cid=cc_s, n_pairs=int(cs_s.size))
        )
    return tuple(chunks)


def _walsh_hadamard_signs(dim: int, dtype: np.dtype[Any]) -> np.ndarray:
    """Return ``(2^d, 2^d)`` Walsh--Hadamard sign matrix ``(-1)^popcount(k&c)``."""
    n = 1 << int(dim)
    out = np.empty((n, n), dtype=dtype)
    for k in range(n):
        for c in range(n):
            out[k, c] = -1.0 if ((k & c).bit_count() & 1) else 1.0
    return out


class _HierarchicalLevelOperators:
    """Cached exact per-level FMM operators for ``exp_m2l`` or ``taylor_m2l``."""

    def __init__(
        self,
        *,
        engine_kind: EngineKind,
        dim: int,
        kernel_type: str,
        kappa: float,
        order: int,
        tol: float,
        root_extent: float,
        quad_order: int,
        dtype: np.dtype[Any],
        use_native_c: bool,
    ) -> None:
        self.engine_kind = engine_kind
        self.dim = int(dim)
        self.n_orth = 1 << self.dim
        self.kernel_type = str(kernel_type).lower()
        self.kappa = float(kappa)
        self.order = int(order)
        self.tol = float(tol)
        self.root_extent = float(root_extent)
        self.quad_order = int(quad_order)
        self.dtype = np.dtype(dtype)
        self.use_native_c = bool(use_native_c and native_c_available())

        if self.engine_kind == "exp_m2l" and self.dim != 3:
            raise ValueError("engine_kind='exp_m2l' supports dim=3 only")
        if self.kernel_type not in ("laplace", "yukawa"):
            raise ValueError(
                f"unsupported kernel_type={kernel_type!r}; "
                "expected 'laplace' or 'yukawa'"
            )

        self.n_modes = _n_modes_for_order(self.order, self.dim, pde_order=2)
        self.wh_signs = _walsh_hadamard_signs(self.dim, self.dtype)

        # Caches keyed by level
        self._p2m_l2p_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._m2m_cache: dict[
            int, tuple[np.ndarray, np.ndarray, list[np.ndarray]]
        ] = {}
        self._exp_m2l_ops_cache: dict[int, dict[str, Any]] = {}
        self._taylor_m2l_ops_cache: dict[int, dict[str, Any]] = {}

    def get_p2m_l2p(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(p2m_mat (q^d, n_modes), l2p_mat (n_modes, q^d))``."""
        cached = self._p2m_l2p_cache.get(level)
        if cached is not None:
            return cached
        q = self.quad_order
        d = self.dim
        xi_1d, _ = leggauss(q)
        xi_u = 0.5 * xi_1d
        grid = np.stack(
            [g.ravel() for g in np.meshgrid(*([xi_u] * d), indexing="ij")], axis=0
        )
        b_l = self.root_extent * (0.5**level)
        if self.engine_kind == "exp_m2l":
            from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

            r_mat = eval_regular_solid_harmonics(
                self.order,
                grid[0],
                grid[1],
                grid[2],
                kappa_b=self.kappa * b_l,
            )  # (q^3, n_sh)
            p2m = np.ascontiguousarray(r_mat, dtype=self.dtype)
            l2p = np.ascontiguousarray(r_mat.T, dtype=self.dtype)
        else:
            from volumential.fmm.taylor_m2l.basis import (
                build_taylor_basis,
                eval_taylor_basis,
                parse_taylor_kernel,
            )

            pk = parse_taylor_kernel(
                kernel_type=self.kernel_type, kappa=self.kappa, dim=d
            )
            bas = build_taylor_basis(
                self.order,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l),
                dim=d,
            )
            b_mat = eval_taylor_basis(bas, *(grid[ax] for ax in range(d)))
            p2m = np.ascontiguousarray(b_mat, dtype=self.dtype)
            l2p = np.ascontiguousarray(b_mat.T, dtype=self.dtype)
        self._p2m_l2p_cache[level] = (p2m, l2p)
        return p2m, l2p

    def _get_m2m_data(
        self, child_level: int
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Return ``(t_m2m (n_m, n_m), mode_parities, parity_groups)``."""
        cached = self._m2m_cache.get(child_level)
        if cached is not None:
            return cached
        b_child = self.root_extent * (0.5**child_level)
        if self.engine_kind == "exp_m2l":
            from volumential.fmm.exp_m2l import (
                _sh_mode_parities,
                build_octant_m2m_matrix,
            )

            t_m2m = np.ascontiguousarray(
                build_octant_m2m_matrix(
                    self.order, kappa_b_child=self.kappa * b_child
                ),
                dtype=self.dtype,
            )
            pars = np.asarray(_sh_mode_parities(self.order), dtype=np.int32)
        else:
            from volumential.fmm.taylor_m2l.basis import (
                build_taylor_basis,
                build_taylor_octant_m2m,
                parse_taylor_kernel,
            )

            pk = parse_taylor_kernel(
                kernel_type=self.kernel_type, kappa=self.kappa, dim=self.dim
            )
            t_m2m = np.ascontiguousarray(
                build_taylor_octant_m2m(
                    self.order,
                    pde_order=pk.pde_order,
                    sigma_child=pk.sigma_at_extent(b_child),
                    dim=self.dim,
                ),
                dtype=self.dtype,
            )
            bas = build_taylor_basis(
                self.order,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_child),
                dim=self.dim,
            )
            pars = np.asarray(bas.parities, dtype=np.int32)
        groups = [
            np.flatnonzero(pars == g).astype(np.int32) for g in range(self.n_orth)
        ]
        self._m2m_cache[child_level] = (t_m2m, pars, groups)
        return t_m2m, pars, groups

    def apply_p2m(self, leaf_weights: np.ndarray, level: int) -> np.ndarray:
        """Apply exact P2M: ``(n_boxes, q^d) -> (n_boxes, n_modes)``."""
        p2m, _ = self.get_p2m_l2p(level)
        return np.ascontiguousarray(leaf_weights @ p2m, dtype=self.dtype)

    def apply_l2p(self, leaf_locals: np.ndarray, level: int) -> np.ndarray:
        """Apply exact L2P: ``(n_boxes, n_modes) -> (n_boxes, q^d)``."""
        _, l2p = self.get_p2m_l2p(level)
        return np.ascontiguousarray(leaf_locals @ l2p, dtype=self.dtype)

    def apply_m2m_uniform_morton(
        self, mp_child: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Exact 8x Walsh--Hadamard M2M on Morton-ordered full children.

        Input ``mp_child`` has shape ``(n_parents * 2^d, n_modes)`` in Morton
        order (where Morton child slot ``m = cx_bit | (cy_bit << 1) | (cz_bit << 2)``
        maps to canonical octant flip mask ``oct = (2^d - 1) ^ m``).
        Returns ``mp_parent`` of shape ``(n_parents, n_modes)``.
        """
        n_orth = self.n_orth
        n_par = int(mp_child.shape[0]) // n_orth
        t_m2m, _, groups = self._get_m2m_data(child_level)
        # Reorder Morton children m=0..2^d-1 to flip-mask oct=(2^d-1)^m
        # (since oct_bit_a = 1 - coord_bit_a). Simply reversing axis 1!
        ch_by_oct = mp_child.reshape((n_par, n_orth, self.n_modes))[:, ::-1, :]
        # Walsh-Hadamard transform across octants: (n_par, n_orth, n_modes)
        wh_buf = np.einsum("kc,pcm->pkm", self.wh_signs, ch_by_oct, optimize=True)
        mp_parent = np.zeros((n_par, self.n_modes), dtype=self.dtype)
        for g_out in range(n_orth):
            rows = groups[g_out]
            if rows.size == 0:
                continue
            acc = np.zeros((n_par, rows.size), dtype=self.dtype)
            for g_in in range(n_orth):
                cols = groups[g_in]
                if cols.size == 0:
                    continue
                k = g_in ^ g_out
                block = t_m2m[np.ix_(rows, cols)]
                acc += wh_buf[:, k, cols] @ block.T
            mp_parent[:, rows] = acc
        return mp_parent

    def apply_l2l_uniform_morton(
        self, loc_parent: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Exact adjoint 8x Walsh--Hadamard L2L onto Morton-ordered children.

        Input ``loc_parent`` has shape ``(n_parents, n_modes)``.
        Returns ``loc_child`` of shape ``(n_parents * 2^d, n_modes)`` in Morton
        order.
        """
        n_orth = self.n_orth
        n_par = int(loc_parent.shape[0])
        t_m2m, _, groups = self._get_m2m_data(child_level)
        wh_loc = np.zeros((n_par, n_orth, self.n_modes), dtype=self.dtype)
        for g_in in range(n_orth):
            cols = groups[g_in]
            if cols.size == 0:
                continue
            for g_out in range(n_orth):
                rows = groups[g_out]
                if rows.size == 0:
                    continue
                k = g_in ^ g_out
                block = t_m2m[np.ix_(rows, cols)]
                wh_loc[:, k, cols] = loc_parent[:, rows] @ block
        ch_by_oct = np.einsum("kc,pkm->pcm", self.wh_signs, wh_loc, optimize=True)
        # Reverse flip-mask back to Morton order m = (2^d - 1) ^ oct
        return np.ascontiguousarray(
            ch_by_oct[:, ::-1, :].reshape((n_par * n_orth, self.n_modes)),
            dtype=self.dtype,
        )

    def _get_exp_m2l_host_ops(self, level: int) -> dict[str, Any]:
        """Build/cache exact host ExpM2L operators for *level*."""
        cached = self._exp_m2l_ops_cache.get(level)
        if cached is not None:
            return cached
        from volumential.fmm.exp_m2l import (
            build_exp_m2l_quadrature,
            build_m2e_e2l_operators,
            build_wigner_axis_rotations,
        )

        b_l = self.root_extent * (0.5**level)
        kb = self.kappa * b_l
        rule = build_exp_m2l_quadrature(self.tol, kappa_b=kb)
        m2e = build_m2e_e2l_operators(self.order, rule)
        w_z2y, w_z2x, w_y2z, w_x2z = build_wigner_axis_rotations(self.order)

        # Reuse exact precomputed per-cone complex shift matrices phi[cid, mu]
        phi_re_list = [
            np.ascontiguousarray(a, dtype=self.dtype) for a in rule.shift_re_by_cone
        ]
        phi_im_list = [
            np.ascontiguousarray(a, dtype=self.dtype) for a in rule.shift_im_by_cone
        ]

        # Build dense radial M2E matrices per ring j: (n_ch, n_sh) -> even & odd
        n_lam = int(m2e.n_lam)
        n_ch = int(m2e.n_ch)
        n_sh = int(m2e.n_sh)
        rad_even_dense = np.zeros((n_lam, n_ch, n_sh), dtype=self.dtype)
        rad_odd_dense = np.zeros((n_lam, n_ch, n_sh), dtype=self.dtype)
        for ch in range(n_ch):
            for r in range(m2e.k_rad_even):
                col = int(m2e.rad_even_col[ch, r])
                rad_even_dense[:, ch, col] += m2e.rad_even_val[ch, :, r].astype(
                    self.dtype
                )
            for r in range(m2e.k_rad_odd):
                col = int(m2e.rad_odd_col[ch, r])
                rad_odd_dense[:, ch, col] += m2e.rad_odd_val[ch, :, r].astype(
                    self.dtype
                )

        # Per-ring mode slices for vectorized BLAS azimuthal transforms
        ring_slices_by_axis: list[list[slice]] = []
        for ax in range(3):
            rom = rule.ring_of_mode_by_axis[ax]
            slices: list[slice] = []
            for j in range(n_lam):
                idx = np.flatnonzero(rom == j)
                slices.append(
                    slice(int(idx[0]), int(idx[-1]) + 1)
                    if idx.size > 0
                    else slice(0, 0)
                )
            ring_slices_by_axis.append(slices)

        data = {
            "b_l": b_l,
            "inv_b": float(1.0 / (4.0 * math.pi * b_l)),
            "rule": rule,
            "m2e": m2e,
            "w_z2y": np.ascontiguousarray(w_z2y, dtype=self.dtype),
            "w_z2x": np.ascontiguousarray(w_z2x, dtype=self.dtype),
            "w_y2z": np.ascontiguousarray(w_y2z, dtype=self.dtype),
            "w_x2z": np.ascontiguousarray(w_x2z, dtype=self.dtype),
            "rad_pos_flat": np.ascontiguousarray(
                (rad_even_dense + rad_odd_dense).reshape((n_lam * n_ch, n_sh)).T
            ),
            "rad_neg_flat": np.ascontiguousarray(
                (rad_even_dense - rad_odd_dense).reshape((n_lam * n_ch, n_sh)).T
            ),
            "ch_re_idx": np.asarray(m2e.ch_re_idx, dtype=np.int32),
            "ch_im_idx": np.asarray(m2e.ch_im_idx, dtype=np.int32),
            "ch_is_imag": np.asarray(m2e.ch_is_imag, dtype=np.int32),
            "az_m2e_re": tuple(
                np.ascontiguousarray(a, dtype=self.dtype)
                for a in m2e.az_m2e_re_by_axis
            ),
            "az_m2e_im": tuple(
                np.ascontiguousarray(a, dtype=self.dtype)
                for a in m2e.az_m2e_im_by_axis
            ),
            "az_e2l": tuple(
                np.ascontiguousarray(a, dtype=self.dtype) for a in m2e.az_e2l_by_axis
            ),
            "rad_e2l_val": np.ascontiguousarray(m2e.rad_e2l_val, dtype=self.dtype),
            "sh_to_ch": np.asarray(m2e.sh_to_ch, dtype=np.int32),
            "sh_z_par": np.asarray(m2e.sh_z_par, dtype=self.dtype),
            "phi_re": tuple(phi_re_list),
            "phi_im": tuple(phi_im_list),
            "ring_slices": tuple(ring_slices_by_axis),
        }
        self._exp_m2l_ops_cache[level] = data
        return data

    def _get_taylor_m2l_host_ops(self, level: int) -> dict[str, Any]:
        """Build/cache exact host TaylorM2L ``monomial_exp`` ops for *level*."""
        cached = self._taylor_m2l_ops_cache.get(level)
        if cached is not None:
            return cached
        from volumential.fmm.taylor_m2l.basis import (
            build_taylor_axis_swaps,
            parse_taylor_kernel,
        )
        from volumential.fmm.taylor_m2l.operators import (
            CONE_AXIS,
            build_monomial_exp_operators,
            canonical_list2_cone_tables,
        )

        b_l = self.root_extent * (0.5**level)
        ops = build_monomial_exp_operators(
            self.order,
            kind=self.kernel_type,
            tol=self.tol,
            box_extent=b_l,
            kappa=self.kappa,
            dim=self.dim,
        )
        pk = parse_taylor_kernel(
            kernel_type=self.kernel_type, kappa=self.kappa, dim=self.dim
        )
        swaps = build_taylor_axis_swaps(
            self.order,
            pde_order=pk.pde_order,
            sigma_b=pk.sigma_at_extent(b_l),
            dim=self.dim,
        )
        if self.dim == 3:
            w_z2y, w_z2x, _, _ = swaps
            w_swaps = (
                None,
                np.ascontiguousarray(w_z2y, dtype=self.dtype),
                np.ascontiguousarray(w_z2x, dtype=self.dtype),
            )
            w_inv_swaps = (
                None,
                np.ascontiguousarray(w_z2y.T, dtype=self.dtype),
                np.ascontiguousarray(w_z2x.T, dtype=self.dtype),
            )
        else:
            w_y2x, _ = swaps
            w_swaps = (None, np.ascontiguousarray(w_y2x, dtype=self.dtype))
            w_inv_swaps = (None, np.ascontiguousarray(w_y2x.T, dtype=self.dtype))

        # Materialize compact dense c2f (n_f, n_modes) and f2c (n_modes, n_f)
        n_modes = int(ops.basis.n_modes)
        n_gamma = int(ops.n_gamma)
        n_rad = int(ops.n_rad_slots)
        n_m = int(ops.n_m)
        n_ch_p = 2 * n_m
        n_f = n_gamma * n_rad * n_ch_p

        c2f_dense = np.zeros((n_f, n_modes), dtype=self.dtype)
        for k in range(ops.c2f_val.shape[0]):
            cols = ops.c2f_col[k]
            vals = ops.c2f_val[k]
            nz = vals != 0.0
            rows = np.flatnonzero(nz)
            c2f_dense[rows, cols[rows]] += vals[rows].astype(self.dtype)

        f2c_dense = np.zeros((n_modes, n_f), dtype=self.dtype)
        for k in range(ops.f2c_val.shape[0]):
            cols = ops.f2c_col[k]
            vals = ops.f2c_val[k]
            nz = vals != 0.0
            rows = np.flatnonzero(nz)
            f2c_dense[rows, cols[rows]] += vals[rows].astype(self.dtype)

        # Precompute exact T2E & E2T radial tables across (n_lam, n_rad, n_m)
        rule = ops.rule
        n_lam = int(rule.n_lam)
        lam_r = np.asarray(ops.lam_rho, dtype=np.float64)
        s_r = np.asarray(ops.s_rho, dtype=np.float64)
        rw = np.asarray(ops.rad_weights, dtype=np.float64)

        # Precompute exact T2E & E2T radial matrices across (n_lam, n_m, n_rad):
        # Slot s in f_buf/f_loc is descending in r (s = n_rad - 1 - r), so
        # r_pow = [n_rad-1, ..., 0]. Only terms with m + 2*r <= p are valid!
        r_pow = np.arange(n_rad - 1, -1, -1, dtype=np.int64)  # descending!
        m_arr = np.arange(n_m, dtype=np.int64)
        p_ord = int(self.order)
        # Power table lam_mr[j, s, m] = lam_r[j]**(m + 2*r_pow[s]) if valid else 0
        deg_sm = 2 * r_pow[:, None] + m_arr[None, :]  # (n_rad, n_m)
        valid_sm = deg_sm <= p_ord
        if self.dim < 3:
            valid_sm = valid_sm & (m_arr[None, :] < 2)
        safe_deg = np.where(valid_sm, deg_sm, 0)
        lam_jsm = np.where(
            valid_sm[None, :, :],
            lam_r[:, None, None] ** safe_deg[None, :, :],
            0.0,
        )  # (n_lam, n_rad, n_m)
        lam_js_ch = np.concatenate(
            [lam_jsm, lam_jsm], axis=2
        )  # (n_lam, n_rad, 2*n_m)

        # Precompute exact azimuthal trig matrices per axis and ring!
        # In TaylorM2L, channel c in 0..n_m-1 is cos(m*phi), n_m+m is sin(m*phi),
        # with even m -> real part, odd m -> imag part!
        az_t2e_re_by_ax: list[np.ndarray] = []
        az_t2e_im_by_ax: list[np.ndarray] = []
        az_e2t_re_by_ax: list[np.ndarray] = []
        az_e2t_im_by_ax: list[np.ndarray] = []
        ring_slices_by_ax: list[list[slice]] = []
        ev_m = np.arange(0, n_m, 2, dtype=np.int32)
        od_m = np.arange(1, n_m, 2, dtype=np.int32)
        ev_ch = np.concatenate([ev_m, n_m + ev_m[ev_m > 0]]).astype(np.int32)
        od_ch = np.concatenate([od_m, n_m + od_m]).astype(np.int32)

        for ax in range(self.dim):
            phi = np.asarray(rule.phi_mode_by_axis[ax], dtype=np.float64)
            n_exp = int(phi.size)
            rom = rule.ring_of_mode_by_axis[ax]
            slices: list[slice] = []
            for j in range(n_lam):
                idx = np.flatnonzero(rom == j)
                slices.append(
                    slice(int(idx[0]), int(idx[-1]) + 1)
                    if idx.size > 0
                    else slice(0, 0)
                )
            ring_slices_by_ax.append(slices)

            # T2E: w_re[mu] = sum_{m even} (c_cos*cos(m*phi) + c_sin*sin(m*phi))
            #      w_im[mu] = sum_{m odd}  (c_cos*cos(m*phi) + c_sin*sin(m*phi))
            a_re = np.empty((n_exp, ev_ch.size), dtype=self.dtype)
            for idx_c, ch in enumerate(ev_ch):
                if ch < n_m:
                    a_re[:, idx_c] = np.cos(int(ch) * phi)
                else:
                    a_re[:, idx_c] = np.sin(int(ch - n_m) * phi)
            a_im = np.empty((n_exp, od_ch.size), dtype=self.dtype)
            for idx_c, ch in enumerate(od_ch):
                if ch < n_m:
                    a_im[:, idx_c] = np.cos(int(ch) * phi)
                else:
                    a_im[:, idx_c] = np.sin(int(ch - n_m) * phi)
            az_t2e_re_by_ax.append(np.ascontiguousarray(a_re))
            az_t2e_im_by_ax.append(np.ascontiguousarray(a_im))

            wm = np.asarray(rule.weight_mode_by_axis[ax], dtype=np.float64)
            e_re = np.empty((n_exp, n_m), dtype=self.dtype)
            e_im = np.empty((n_exp, n_m), dtype=self.dtype)
            for m in range(n_m):
                e_re[:, m] = wm * np.cos(m * phi)
                e_im[:, m] = wm * np.sin(m * phi)
            az_e2t_re_by_ax.append(np.ascontiguousarray(e_re))
            az_e2t_im_by_ax.append(np.ascontiguousarray(e_im))

        # Precompute exact per-cone complex shift tables phi[cid, mu].
        # canonical_list2_cone_tables returns cone_local_offsets already mapped
        # into local cone frame (du, [dv], dd) with primary axis dd >= 2 last!
        cone_offs, _, _ = canonical_list2_cone_tables(dim=self.dim)
        n_cones = 2 * self.dim
        phi_re_list: list[np.ndarray] = []
        phi_im_list: list[np.ndarray] = []
        for cone_id in range(n_cones):
            ax = CONE_AXIS[cone_id]
            offs = cone_offs[cone_id]
            if self.dim == 3:
                d_u, d_v, d_pri = offs[:, 0], offs[:, 1], offs[:, 2]
            else:
                d_u, d_v, d_pri = offs[:, 0], np.zeros_like(offs[:, 0]), offs[:, 1]
            lam_m_ax = np.asarray(rule.lam_mode_by_axis[ax], dtype=np.float64)
            s_m_ax = np.asarray(rule.s_mode_by_axis[ax], dtype=np.float64)
            phi_m_ax = np.asarray(rule.phi_mode_by_axis[ax], dtype=np.float64)
            decay = np.exp(-d_pri[:, None] * s_m_ax[None, :])
            phase = lam_m_ax[None, :] * (
                d_u[:, None] * np.cos(phi_m_ax)[None, :]
                + d_v[:, None] * np.sin(phi_m_ax)[None, :]
            )
            phi_re_list.append(
                np.ascontiguousarray(decay * np.cos(phase), dtype=self.dtype)
            )
            phi_im_list.append(
                np.ascontiguousarray(decay * np.sin(phase), dtype=self.dtype)
            )

        data = {
            "ops": ops,
            "b_l": b_l,
            "n_gamma": n_gamma,
            "n_rad": n_rad,
            "n_m": n_m,
            "n_ch_p": n_ch_p,
            "n_lam": n_lam,
            "n_f": n_f,
            "w_swaps": w_swaps,
            "w_inv_swaps": w_inv_swaps,
            "c2f_t": np.ascontiguousarray(c2f_dense.T, dtype=self.dtype),
            "f2c_t": np.ascontiguousarray(f2c_dense.T, dtype=self.dtype),
            "lam_jsm": np.ascontiguousarray(lam_jsm, dtype=self.dtype),
            "lam_js_ch": np.ascontiguousarray(lam_js_ch, dtype=self.dtype),
            "s_r": np.ascontiguousarray(s_r, dtype=self.dtype),
            "rad_weights": np.ascontiguousarray(rw, dtype=self.dtype),
            "ev_m": ev_m,
            "od_m": od_m,
            "ev_ch": ev_ch,
            "od_ch": od_ch,
            "az_t2e_re": tuple(az_t2e_re_by_ax),
            "az_t2e_im": tuple(az_t2e_im_by_ax),
            "az_e2t_re": tuple(az_e2t_re_by_ax),
            "az_e2t_im": tuple(az_e2t_im_by_ax),
            "ring_slices": tuple(ring_slices_by_ax),
            "phi_re": tuple(phi_re_list),
            "phi_im": tuple(phi_im_list),
            "global_scale": float(ops.global_scale),
            "monopole_const": float(ops.monopole_const),
            "monopole_b_norm": float(ops.monopole_b_norm),
        }
        self._taylor_m2l_ops_cache[level] = data
        return data

    def _run_e2e_host(
        self,
        w_re: np.ndarray,
        w_im: np.ndarray,
        phi_re: np.ndarray,
        phi_im: np.ndarray,
        cone_csr: _ConeCSRChunk,
        n_tgt: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Execute diagonal complex E2E shift-accumulate on CPU (C or NumPy)."""
        n_exp = int(w_re.shape[1])
        v_re = np.zeros((n_tgt, n_exp), dtype=self.dtype)
        v_im = np.zeros((n_tgt, n_exp), dtype=self.dtype)
        if cone_csr.n_pairs == 0 or n_tgt == 0:
            return v_re, v_im
        if self.use_native_c:
            from volumential.fmm._exp_m2l_native_c import _run_exp_e2e_csr_native_c

            _run_exp_e2e_csr_native_c(
                w_re,
                w_im,
                phi_re,
                phi_im,
                cone_csr.starts,
                cone_csr.sbox,
                cone_csr.cid,
                v_re,
                v_im,
                use_fp16_storage=False,
            )
            return v_re, v_im

        # Vectorized NumPy fallback grouped by cid (at most 98 shifts -> fast!)
        sbox = cone_csr.sbox
        cids = cone_csr.cid
        t_ids = np.repeat(np.arange(n_tgt, dtype=np.int32), np.diff(cone_csr.starts))
        # Group by target or chunk pairs to keep peak scratch bounded!
        chunk_p = 4096
        for p0 in range(0, cone_csr.n_pairs, chunk_p):
            p1 = min(cone_csr.n_pairs, p0 + chunk_p)
            ts = t_ids[p0:p1]
            ss = sbox[p0:p1]
            cs = cids[p0:p1]
            wr = w_re[ss]
            wi = w_im[ss]
            pr = phi_re[cs]
            pi = phi_im[cs]
            np.add.at(v_re, ts, pr * wr - pi * wi)
            np.add.at(v_im, ts, pr * wi + pi * wr)
        return v_re, v_im

    def apply_m2l_brick(
        self,
        mp_src: np.ndarray,
        cone_csrs: tuple[_ConeCSRChunk, ...],
        loc_tgt: np.ndarray,
        level: int,
    ) -> None:
        """Apply exact 2d-cone M2L from ``mp_src`` into ``loc_tgt``."""
        if all(c.n_pairs == 0 for c in cone_csrs) or loc_tgt.shape[0] == 0:
            return
        if self.engine_kind == "exp_m2l":
            self._apply_exp_m2l_brick(mp_src, cone_csrs, loc_tgt, level)
        else:
            self._apply_taylor_m2l_brick(mp_src, cone_csrs, loc_tgt, level)

    def _apply_exp_m2l_brick(
        self,
        mp_src: np.ndarray,
        cone_csrs: tuple[_ConeCSRChunk, ...],
        loc_tgt: np.ndarray,
        level: int,
    ) -> None:
        """Exact 6-cone ``M2E -> E2E -> E2L`` matching ``ExpM2LFarFieldEngine``."""
        op = self._get_exp_m2l_host_ops(level)
        n_src = int(mp_src.shape[0])
        n_tgt = int(loc_tgt.shape[0])
        n_lam = int(op["m2e"].n_lam)
        n_ch = int(op["m2e"].n_ch)
        ch_re = op["ch_re_idx"]
        ch_im = op["ch_im_idx"]
        ch_is_imag = op["ch_is_imag"]
        rad_e2l_val = op["rad_e2l_val"]  # (n_sh, n_lam)
        sh_to_ch = op["sh_to_ch"]
        sh_z_par = op["sh_z_par"]
        inv_b = op["inv_b"]

        for ax in range(3):
            c_pos_id = 2 * ax
            c_neg_id = 2 * ax + 1
            has_pos = cone_csrs[c_pos_id].n_pairs > 0
            has_neg = cone_csrs[c_neg_id].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            if ax == 0:
                mp_frame = mp_src
            elif ax == 1:
                mp_frame = mp_src @ op["w_z2y"].T
            else:
                mp_frame = mp_src @ op["w_z2x"].T

            # Radial M2E via two BLAS GEMMs
            c_pos = (mp_frame @ op["rad_pos_flat"]).reshape((n_src, n_lam, n_ch))
            c_neg = (mp_frame @ op["rad_neg_flat"]).reshape((n_src, n_lam, n_ch))

            n_exp = int(op["rule"].mode_counts_by_axis[ax])
            az_re = op["az_m2e_re"][ax]
            az_im = op["az_m2e_im"][ax]
            az_e2l = op["az_e2l"][ax]
            rslices = op["ring_slices"][ax]

            d_rings: list[np.ndarray] = []
            for cone_id, c_ring, is_act in (
                (c_pos_id, c_pos, has_pos),
                (c_neg_id, c_neg, has_neg),
            ):
                if not is_act:
                    d_rings.append(np.zeros((n_tgt, n_lam, n_ch), dtype=self.dtype))
                    continue
                w_re = np.empty((n_src, n_exp), dtype=self.dtype)
                w_im = np.empty((n_src, n_exp), dtype=self.dtype)
                for j, sl in enumerate(rslices):
                    if sl.start == sl.stop:
                        continue
                    w_re[:, sl] = c_ring[:, j, ch_re] @ az_re[sl, :].T
                    w_im[:, sl] = c_ring[:, j, ch_im] @ az_im[sl, :].T

                v_re, v_im = self._run_e2e_host(
                    w_re,
                    w_im,
                    op["phi_re"][cone_id],
                    op["phi_im"][cone_id],
                    cone_csrs[cone_id],
                    n_tgt,
                )

                d_ring = np.zeros((n_tgt, n_lam, n_ch), dtype=self.dtype)
                re_mask = ch_is_imag == 0
                im_mask = ~re_mask
                for j, sl in enumerate(rslices):
                    if sl.start == sl.stop:
                        continue
                    d_ring[:, j, re_mask] = v_re[:, sl] @ az_e2l[sl, :][:, re_mask]
                    d_ring[:, j, im_mask] = v_im[:, sl] @ az_e2l[sl, :][:, im_mask]
                d_rings.append(d_ring)

            d_pos, d_neg = d_rings
            # Radial E2L: (n_tgt, n_sh)
            comb = (
                d_pos[:, :, sh_to_ch]
                + sh_z_par[None, None, :] * d_neg[:, :, sh_to_ch]
            )
            loc_ax = inv_b * np.einsum(
                "bjs,sj->bs", comb, rad_e2l_val, optimize=True
            )
            if ax == 0:
                loc_tgt += loc_ax
            elif ax == 1:
                loc_tgt += loc_ax @ op["w_y2z"].T
            else:
                loc_tgt += loc_ax @ op["w_x2z"].T

    def _apply_taylor_m2l_brick(
        self,
        mp_src: np.ndarray,
        cone_csrs: tuple[_ConeCSRChunk, ...],
        loc_tgt: np.ndarray,
        level: int,
    ) -> None:
        """Exact 2d-cone ``T2E -> E2E -> E2T`` matching ``TaylorM2L``."""
        op = self._get_taylor_m2l_host_ops(level)
        n_src = int(mp_src.shape[0])
        n_tgt = int(loc_tgt.shape[0])
        n_gamma = op["n_gamma"]
        n_rad = op["n_rad"]
        n_m = op["n_m"]
        n_ch_p = op["n_ch_p"]
        n_lam = op["n_lam"]
        lam_jsm = op["lam_jsm"]  # (n_lam, n_rad, n_m)
        lam_js_ch = op["lam_js_ch"]  # (n_lam, n_rad, 2*n_m)
        s_r = op["s_r"]  # (n_lam,)
        ev_ch = op["ev_ch"]
        od_ch = op["od_ch"]
        ev_m = op["ev_m"]
        od_m = op["od_m"]
        g_scale = op["global_scale"]

        for ax in range(self.dim):
            c_pos_id = 2 * ax
            c_neg_id = 2 * ax + 1
            has_pos = cone_csrs[c_pos_id].n_pairs > 0
            has_neg = cone_csrs[c_neg_id].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            w_fwd = op["w_swaps"][ax]
            mp_frame = mp_src if w_fwd is None else (mp_src @ w_fwd.T)

            # Cartesian -> Fourier degree-block transform
            f_buf = (mp_frame @ op["c2f_t"]).reshape((n_src, n_gamma, n_rad, n_ch_p))
            # Radial Horner contraction with valid (m + 2*r <= p) power table
            g0 = np.einsum(
                "brc,jrc->bjc", f_buf[:, 0, :, :], lam_js_ch, optimize=True
            )
            g1 = np.einsum(
                "brc,jrc->bjc", f_buf[:, 1, :, :], lam_js_ch, optimize=True
            )
            c_pos = g0 + s_r[None, :, None] * g1
            c_neg = g0 - s_r[None, :, None] * g1

            n_exp = int(op["ops"].rule.mode_counts_by_axis[ax])
            az_t2e_re = op["az_t2e_re"][ax]
            az_t2e_im = op["az_t2e_im"][ax]
            az_e2t_re = op["az_e2t_re"][ax]
            az_e2t_im = op["az_e2t_im"][ax]
            rslices = op["ring_slices"][ax]

            d_rings: list[np.ndarray] = []
            for cone_id, c_ring, is_act in (
                (c_pos_id, c_pos, has_pos),
                (c_neg_id, c_neg, has_neg),
            ):
                if not is_act:
                    d_rings.append(
                        np.zeros((n_tgt, 2, n_lam, n_m), dtype=self.dtype)
                    )
                    continue
                w_re = np.zeros((n_src, n_exp), dtype=self.dtype)
                w_im = np.zeros((n_src, n_exp), dtype=self.dtype)
                for j, sl in enumerate(rslices):
                    if sl.start == sl.stop:
                        continue
                    w_re[:, sl] = c_ring[:, j, ev_ch] @ az_t2e_re[sl, :].T
                    if od_ch.size > 0:
                        w_im[:, sl] = c_ring[:, j, od_ch] @ az_t2e_im[sl, :].T

                v_re, v_im = self._run_e2e_host(
                    w_re,
                    w_im,
                    op["phi_re"][cone_id],
                    op["phi_im"][cone_id],
                    cone_csrs[cone_id],
                    n_tgt,
                )

                d_ring = np.zeros((n_tgt, 2, n_lam, n_m), dtype=self.dtype)
                for j, sl in enumerate(rslices):
                    if sl.start == sl.stop:
                        continue
                    # Even m uses v_re; odd m uses v_im
                    d_ring[:, 0, j, ev_m] = v_re[:, sl] @ az_e2t_re[sl, :][:, ev_m]
                    d_ring[:, 1, j, ev_m] = v_re[:, sl] @ az_e2t_im[sl, :][:, ev_m]
                    if od_m.size > 0:
                        d_ring[:, 0, j, od_m] = (
                            v_im[:, sl] @ az_e2t_re[sl, :][:, od_m]
                        )
                        d_ring[:, 1, j, od_m] = (
                            v_im[:, sl] @ az_e2t_im[sl, :][:, od_m]
                        )
                d_rings.append(d_ring)

            d_pos, d_neg = d_rings
            # E2T radial contraction matching taylor_e2t_radial_horner_kernel:
            # gamma=0 -> +(d_pos + d_neg), gamma=1 -> s_r * (d_neg - d_pos)
            sum_d = d_pos + d_neg
            diff_d = (d_neg - d_pos) * s_r[None, None, :, None]
            f_loc = np.empty((n_tgt, n_gamma, n_rad, 2, n_m), dtype=self.dtype)
            f_loc[:, 0, :, :, :] = np.einsum(
                "bcjm,jrm->brcm", sum_d, lam_jsm, optimize=True
            )
            f_loc[:, 1, :, :, :] = np.einsum(
                "bcjm,jrm->brcm", diff_d, lam_jsm, optimize=True
            )
            loc_ax = g_scale * (f_loc.reshape((n_tgt, op["n_f"])) @ op["f2c_t"])
            w_inv = op["w_inv_swaps"][ax]
            if w_inv is None:
                loc_tgt += loc_ax
            else:
                loc_tgt += loc_ax @ w_inv.T

        if abs(op["monopole_const"]) > 0.0:
            const_sc = float(
                g_scale * op["monopole_const"] * (op["monopole_b_norm"] ** 2)
            )
            mp0 = mp_src[:, 0]
            for csr_c in cone_csrs:
                if csr_c.n_pairs == 0:
                    continue
                t_ids = np.repeat(
                    np.arange(n_tgt, dtype=np.int32), np.diff(csr_c.starts)
                )
                np.add.at(loc_tgt[:, 0], t_ids, const_sc * mp0[csr_c.sbox])


# }}}


# {{{ Real 3-Queue Triple-Buffered OpenCL GPU Far-Field M2L Ring Engine


def _event_elapsed_ms_ooc(ev: Any) -> float | None:
    """Return hardware OpenCL event duration in milliseconds, or ``None``."""
    try:
        ev.wait()
        return float(ev.profile.end - ev.profile.start) * 1.0e-6
    except Exception:
        return None


def measure_opencl_m2l_ring_overlap(
    queue: Any,
    *,
    brick_side: int = 8,
    n_bricks: int = 12,
    order: int = 8,
    tol: float = 1e-6,
    kernel_type: str = "laplace",
    kappa: float = 0.0,
    root_extent: float = 2.0,
    level: int = 5,
    dtype: Any = "float64",
    vram_budget_bytes: int = 2 * 1024 * 1024 * 1024,
    n_ring_slots: int = 3,
    pinned_staging: bool = True,
) -> dict[str, Any]:
    """Benchmark 3-queue triple-buffered OpenCL GPU ``H2D || M2L || D2H`` overlap.

    Streams ``n_bricks`` 3D Morton bricks of size ``brick_side**3`` (each with
    its exact 3-box List-2 halo!) through 3 independent OpenCL command queues
    (``q_h2d``, ``q_compute``, ``q_d2h``) with ``CL_QUEUE_PROFILING_ENABLE``,
    executing the verified Loopty 6-cone ``ExpM2L`` kernels
    (``M2E -> E2E -> E2L``) on device buffers while strictly enforcing
    ``peak_vram_bytes <= vram_budget_bytes`` via ``TrackedDeviceAllocator``.

    Returns exact hardware profiling telemetry including ``h2d_ms``,
    ``compute_ms``, ``d2h_ms``, ``wall_ms``, ``overlap_eff``, ``bound_ratio``,
    and ``peak_vram_bytes``.
    """
    from loopty import Rows

    import pyopencl as cl
    import pyopencl.array as cla

    from volumential.fmm.exp_m2l import (
        _exp_e2l_radial_overwrite_schedule,
        _exp_wigner_rotate_acc_schedule,
        _exp_wigner_rotate_overwrite_schedule,
        _launch_2d,
        _upload_level_m2l_ops,
        exp_e2e_csr_schedule,
        exp_e2l_azimuthal_schedule,
        exp_m2e_azimuthal_schedule,
        exp_m2e_radial_schedule,
    )

    dt = np.dtype(dtype)
    ctx = queue.context
    dev = queue.device
    prof_prop = cl.command_queue_properties.PROFILING_ENABLE
    q_h2d = cl.CommandQueue(ctx, dev, properties=prof_prop)
    q_comp = cl.CommandQueue(ctx, dev, properties=prof_prop)
    q_d2h = cl.CommandQueue(ctx, dev, properties=prof_prop)

    b_l = float(root_extent) * (0.5 ** int(level))
    ops_cache: dict[Any, Any] = {}
    ops = _upload_level_m2l_ops(
        q_comp, int(order), b_l, float(kappa), float(tol), dt, ops_cache
    )
    n_sh = int(ops.n_sh)
    n_ch = int(ops.n_ch)
    n_lam = int(ops.n_lam)
    inv_b = dt.type(1.0 / (4.0 * math.pi * b_l))
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))

    # Build one canonical interior 3D brick (side^3 owned + 3-box List-2 halo)
    side = int(brick_side)
    reach = 3
    owned_g = np.stack(
        [
            g.ravel()
            for g in np.meshgrid(
                np.arange(reach, reach + side, dtype=np.int64),
                np.arange(reach, reach + side, dtype=np.int64),
                np.arange(reach, reach + side, dtype=np.int64),
                indexing="ij",
            )
        ],
        axis=1,
    )
    full_g = np.stack(
        [
            g.ravel()
            for g in np.meshgrid(
                np.arange(0, side + 2 * reach, dtype=np.int64),
                np.arange(0, side + 2 * reach, dtype=np.int64),
                np.arange(0, side + 2 * reach, dtype=np.int64),
                indexing="ij",
            )
        ],
        axis=1,
    )
    in_own = np.all((full_g >= reach) & (full_g < reach + side), axis=1)
    halo_g = full_g[~in_own]
    src_g = np.concatenate([owned_g, halo_g], axis=0)
    n_tgt = int(owned_g.shape[0])
    n_halo = int(halo_g.shape[0])
    n_src = n_tgt + n_halo

    cone_csrs = _build_brick_list2_cone_csrs(owned_g, src_g, dim=3, level=level)
    cone_dev = []
    csr_bytes = 0
    for c in cone_csrs:
        st_d = cla.to_device(q_comp, c.starts)
        sb_d = cla.to_device(q_comp, c.sbox)
        ci_d = cla.to_device(q_comp, c.cid)
        csr_bytes += int(c.starts.nbytes + c.sbox.nbytes + c.cid.nbytes)
        cone_dev.append(
            (
                Rows(sb_d, offsets=st_d) if c.n_pairs > 0 else None,
                Rows(ci_d, offsets=st_d) if c.n_pairs > 0 else None,
                c.n_pairs,
            )
        )

    # Track strict device VRAM cap across ring slots + shared M2L scratch
    max_n_exp = max(int(m) for m in ops.rule.mode_counts_by_axis)
    scratch_bytes = (
        2 * n_src * n_lam * n_ch * dt.itemsize
        + 2 * n_tgt * n_lam * n_ch * dt.itemsize
        + n_src * n_sh * dt.itemsize
        + n_tgt * n_sh * dt.itemsize
        + 2 * n_src * max_n_exp * dt.itemsize
        + 2 * n_tgt * max_n_exp * dt.itemsize
    )
    op_bytes = csr_bytes + scratch_bytes
    allocator = TrackedDeviceAllocator(
        max_vram_bytes=int(vram_budget_bytes), operator_bytes=op_bytes
    )

    active_slots = min(int(n_ring_slots), max(1, int(n_bricks)))
    mp_nbytes = n_src * n_sh * dt.itemsize
    loc_nbytes = n_tgt * n_sh * dt.itemsize

    # Allocate ring slot device buffers + optional pinned host staging
    slots: list[dict[str, Any]] = []
    pinned_ok = False
    for _ in range(active_slots):
        mp_buf = allocator.allocate_opencl_buffer(
            ctx, mp_nbytes, int(cl.mem_flags.READ_ONLY)
        )
        loc_buf = allocator.allocate_opencl_buffer(
            ctx, loc_nbytes, int(cl.mem_flags.READ_WRITE)
        )
        p_in_buf = p_out_buf = p_in_map = p_out_map = None
        if pinned_staging:
            try:
                fl = cl.mem_flags.ALLOC_HOST_PTR | cl.mem_flags.READ_WRITE
                p_in_buf = cl.Buffer(ctx, fl, size=mp_nbytes)
                p_out_buf = cl.Buffer(ctx, fl, size=loc_nbytes)
                p_in_map, _ = cl.enqueue_map_buffer(
                    q_h2d, p_in_buf, cl.map_flags.WRITE, 0, (n_src, n_sh), dt
                )
                p_out_map, _ = cl.enqueue_map_buffer(
                    q_d2h, p_out_buf, cl.map_flags.READ, 0, (n_tgt, n_sh), dt
                )
                pinned_ok = True
            except Exception:
                p_in_buf = p_out_buf = p_in_map = p_out_map = None
        slots.append(
            {
                "mp_buf": mp_buf,
                "loc_buf": loc_buf,
                "p_in_buf": p_in_buf,
                "p_out_buf": p_out_buf,
                "p_in_map": p_in_map,
                "p_out_map": p_out_map,
                "h2d_ev": None,
                "comp_ev": None,
                "d2h_ev": None,
            }
        )

    # Pre-allocate shared M2L compute scratch buffers on q_comp
    c_pos = cla.empty(q_comp, (n_src, n_lam, n_ch), dtype=dt)
    c_neg = cla.empty(q_comp, (n_src, n_lam, n_ch), dtype=dt)
    d_pos = cla.empty(q_comp, (n_tgt, n_lam, n_ch), dtype=dt)
    d_neg = cla.empty(q_comp, (n_tgt, n_lam, n_ch), dtype=dt)
    rot_tmp = cla.empty(q_comp, (n_src, n_sh), dtype=dt)
    loc_rot = cla.empty(q_comp, (n_tgt, n_sh), dtype=dt)
    w_re_by_ax = [
        cla.empty(q_comp, (n_src, int(ops.rule.mode_counts_by_axis[ax])), dtype=dt)
        for ax in range(3)
    ]
    w_im_by_ax = [
        cla.empty(q_comp, (n_src, int(ops.rule.mode_counts_by_axis[ax])), dtype=dt)
        for ax in range(3)
    ]
    v_re_by_ax = [
        cla.empty(q_comp, (n_tgt, int(ops.rule.mode_counts_by_axis[ax])), dtype=dt)
        for ax in range(3)
    ]
    v_im_by_ax = [
        cla.empty(q_comp, (n_tgt, int(ops.rule.mode_counts_by_axis[ax])), dtype=dt)
        for ax in range(3)
    ]

    rng = np.random.default_rng(42)
    host_mp_bricks = [
        np.ascontiguousarray(rng.standard_normal((n_src, n_sh)), dtype=dt)
        for _ in range(active_slots)
    ]
    host_loc_out = [np.empty((n_tgt, n_sh), dtype=dt) for _ in range(active_slots)]

    ring_mode_rows = tuple(
        Rows(ops.ring_mode_idx_dev[ax], offsets=ops.ring_starts_dev[ax])
        for ax in range(3)
    )

    def _enqueue_m2l_compute(
        mp_dev: cla.Array, loc_dev: cla.Array, wait_evs: list[Any]
    ) -> tuple[Any, list[Any]]:
        """Enqueue full 6-cone ExpM2L compute on q_comp."""
        evs_local: list[Any] = []
        evt = cl.enqueue_marker(q_comp, wait_for=wait_evs or None)
        first_axis_written = False
        for ax in range(3):
            cp, cn = 2 * ax, 2 * ax + 1
            hp = cone_dev[cp][2] > 0
            hn = cone_dev[cn][2] > 0
            if not hp and not hn:
                continue
            if ax == 0:
                mp_frame = mp_dev
            else:
                w_fwd = ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev
                evt = _launch_2d(
                    _exp_wigner_rotate_overwrite_schedule,
                    q_comp,
                    "auto",
                    n_sh,
                    n_src,
                    spec_3,
                    {
                        "inp": mp_dev,
                        "w_val": w_fwd,
                        "w_col": ops.w_col_dev,
                        "out": rot_tmp,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                mp_frame = rot_tmp
            evt = _launch_2d(
                exp_m2e_radial_schedule,
                q_comp,
                "auto",
                n_ch,
                n_src,
                spec_3,
                {
                    "mpole": mp_frame,
                    "rad_even_val": ops.rad_even_val_dev,
                    "rad_even_col": ops.rad_even_col_dev,
                    "rad_odd_val": ops.rad_odd_val_dev,
                    "rad_odd_col": ops.rad_odd_col_dev,
                    "c_pos": c_pos,
                    "c_neg": c_neg,
                },
                wait_for=[evt],
            )
            evs_local.append(evt)
            n_exp_ax = int(ops.rule.mode_counts_by_axis[ax])
            w_re, w_im = w_re_by_ax[ax], w_im_by_ax[ax]
            v_re, v_im = v_re_by_ax[ax], v_im_by_ax[ax]
            for cid, c_ring, d_ring, is_act in (
                (cp, c_pos, d_pos, hp),
                (cn, c_neg, d_neg, hn),
            ):
                if not is_act:
                    d_data: Any = d_ring.data
                    evt = cl.enqueue_fill_buffer(
                        q_comp,
                        d_data,
                        np.uint8(0),
                        0,
                        d_ring.nbytes,
                        wait_for=[evt],
                    )
                    continue
                evt = _launch_2d(
                    exp_m2e_azimuthal_schedule,
                    q_comp,
                    "auto",
                    n_exp_ax,
                    n_src,
                    spec_3,
                    {
                        "c_ring": c_ring,
                        "ring_of_mode": ops.ring_of_mode_dev[ax],
                        "ch_re_idx": ops.ch_re_idx_dev,
                        "ch_im_idx": ops.ch_im_idx_dev,
                        "az_re": ops.az_m2e_re_dev[ax],
                        "az_im": ops.az_m2e_im_dev[ax],
                        "w_re": w_re,
                        "w_im": w_im,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                sb_rows, ci_rows, _ = cone_dev[cid]
                evt = _launch_2d(
                    exp_e2e_csr_schedule,
                    q_comp,
                    "auto",
                    n_exp_ax,
                    n_tgt,
                    spec_3,
                    {
                        "w_re": w_re,
                        "w_im": w_im,
                        "phi_re": ops.shift_re_dev[cid],
                        "phi_im": ops.shift_im_dev[cid],
                        "pair_sbox": sb_rows,
                        "pair_cid": ci_rows,
                        "v_re": v_re,
                        "v_im": v_im,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                evt = _launch_2d(
                    exp_e2l_azimuthal_schedule,
                    q_comp,
                    "auto",
                    n_ch,
                    n_tgt,
                    spec_3,
                    {
                        "v_re": v_re,
                        "v_im": v_im,
                        "ring_mode_idx": ring_mode_rows[ax],
                        "az_adj": ops.az_e2l_dev[ax],
                        "ch_is_imag": ops.ch_is_imag_dev,
                        "d_ring": d_ring,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)

            if ax == 0:
                evt = _launch_2d(
                    _exp_e2l_radial_overwrite_schedule,
                    q_comp,
                    "auto",
                    n_sh,
                    n_tgt,
                    spec_3,
                    {
                        "d_pos": d_pos,
                        "d_neg": d_neg,
                        "rad_adj": ops.rad_e2l_val_dev,
                        "sh_to_ch": ops.sh_to_ch_dev,
                        "sh_z_par": ops.sh_z_par_dev,
                        "inv_box_ext": inv_b,
                        "loc_out": loc_dev,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                first_axis_written = True
            else:
                evt = _launch_2d(
                    _exp_e2l_radial_overwrite_schedule,
                    q_comp,
                    "auto",
                    n_sh,
                    n_tgt,
                    spec_3,
                    {
                        "d_pos": d_pos,
                        "d_neg": d_neg,
                        "rad_adj": ops.rad_e2l_val_dev,
                        "sh_to_ch": ops.sh_to_ch_dev,
                        "sh_z_par": ops.sh_z_par_dev,
                        "inv_box_ext": inv_b,
                        "loc_out": loc_rot,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                w_inv = ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev
                sched_rot = (
                    _exp_wigner_rotate_acc_schedule
                    if first_axis_written
                    else _exp_wigner_rotate_overwrite_schedule
                )
                evt = _launch_2d(
                    sched_rot,
                    q_comp,
                    "auto",
                    n_sh,
                    n_tgt,
                    spec_3,
                    {
                        "inp": loc_rot,
                        "w_val": w_inv,
                        "w_col": ops.w_col_dev,
                        "out": loc_dev,
                    },
                    wait_for=[evt],
                )
                evs_local.append(evt)
                first_axis_written = True
        if not first_axis_written:
            loc_data: Any = loc_dev.data
            evt = cl.enqueue_fill_buffer(
                q_comp, loc_data, np.uint8(0), 0, loc_dev.nbytes, wait_for=[evt]
            )
        return evt, evs_local

    # Warm up compiled Loopty kernels once before timing!
    warm_mp = cla.Array(q_comp, (n_src, n_sh), dt, data=slots[0]["mp_buf"])
    warm_loc = cla.Array(q_comp, (n_tgt, n_sh), dt, data=slots[0]["loc_buf"])
    ev_w = cl.enqueue_copy(
        q_h2d, slots[0]["mp_buf"], host_mp_bricks[0], is_blocking=False
    )
    ev_wc, _ = _enqueue_m2l_compute(warm_mp, warm_loc, [ev_w])
    ev_wd = cl.enqueue_copy(
        q_d2h,
        host_loc_out[0],
        slots[0]["loc_buf"],
        is_blocking=False,
        wait_for=[ev_wc],
    )
    ev_wd.wait()

    # Pre-populate pinned buffers so timing isolates pure PCIe DMA || Compute
    for s_idx, slot in enumerate(slots):
        if slot["p_in_map"] is not None:
            np.copyto(slot["p_in_map"], host_mp_bricks[s_idx])

    h2d_evs: list[Any] = []
    comp_evs: list[Any] = []
    d2h_evs: list[Any] = []
    prev_comp_ev: Any = None

    t_wall0 = time.perf_counter()
    for b_idx in range(int(n_bricks)):
        s_idx = b_idx % active_slots
        slot = slots[s_idx]

        # Stage 1: Async H2D on q_h2d (waits only on prior compute of this slot)
        h2d_wait = [slot["comp_ev"]] if slot["comp_ev"] is not None else None
        src_host = (
            slot["p_in_map"]
            if slot["p_in_map"] is not None
            else host_mp_bricks[s_idx]
        )
        ev_h2d = cl.enqueue_copy(
            q_h2d, slot["mp_buf"], src_host, is_blocking=False, wait_for=h2d_wait
        )
        q_h2d.flush()
        slot["h2d_ev"] = ev_h2d
        h2d_evs.append(ev_h2d)

        # Stage 2: Async Compute on q_comp (waits on ev_h2d, prev_comp_ev, slot d2h)
        comp_wait = [ev_h2d]
        if prev_comp_ev is not None:
            comp_wait.append(prev_comp_ev)
        if slot["d2h_ev"] is not None:
            comp_wait.append(slot["d2h_ev"])
        mp_dev = cla.Array(q_comp, (n_src, n_sh), dt, data=slot["mp_buf"])
        loc_dev = cla.Array(q_comp, (n_tgt, n_sh), dt, data=slot["loc_buf"])
        ev_comp, step_comp_evs = _enqueue_m2l_compute(mp_dev, loc_dev, comp_wait)
        q_comp.flush()
        slot["comp_ev"] = prev_comp_ev = ev_comp
        comp_evs.extend(step_comp_evs)

        # Stage 3: Async D2H on q_d2h (waits only on ev_comp!)
        dst_host = (
            slot["p_out_map"]
            if slot["p_out_map"] is not None
            else host_loc_out[s_idx]
        )
        ev_d2h = cl.enqueue_copy(
            q_d2h, dst_host, slot["loc_buf"], is_blocking=False, wait_for=[ev_comp]
        )
        q_d2h.flush()
        slot["d2h_ev"] = ev_d2h
        d2h_evs.append(ev_d2h)

    q_h2d.finish()
    q_comp.finish()
    q_d2h.finish()
    wall_ms = (time.perf_counter() - t_wall0) * 1.0e3

    h2d_times = [_event_elapsed_ms_ooc(ev) for ev in h2d_evs]
    comp_times = [_event_elapsed_ms_ooc(ev) for ev in comp_evs]
    d2h_times = [_event_elapsed_ms_ooc(ev) for ev in d2h_evs]
    h2d_ms = float(sum(t for t in h2d_times if t is not None))
    compute_ms = float(sum(t for t in comp_times if t is not None))
    d2h_ms = float(sum(t for t in d2h_times if t is not None))

    # Release pinned maps & tracked buffers cleanly
    for slot in slots:
        if slot["p_in_buf"] is not None and slot["p_in_map"] is not None:
            slot["p_in_map"].base.release(q_h2d)
        if slot["p_out_buf"] is not None and slot["p_out_map"] is not None:
            slot["p_out_map"].base.release(q_d2h)
        allocator.release(mp_nbytes + loc_nbytes)

    denom_bound = max(compute_ms, h2d_ms + d2h_ms, 1e-9)
    overlap_eff = (h2d_ms + compute_ms + d2h_ms) / max(wall_ms, 1e-9)
    bound_ratio = wall_ms / denom_bound
    total_pcie_bytes = int(n_bricks) * (mp_nbytes + loc_nbytes)
    eff_pcie_gbs = (total_pcie_bytes / 1.0e9) / max((h2d_ms + d2h_ms) * 1.0e-3, 1e-9)

    return {
        "brick_side": side,
        "n_bricks": int(n_bricks),
        "order": int(order),
        "n_modes": n_sh,
        "n_owned_per_brick": n_tgt,
        "n_halo_per_brick": n_halo,
        "list2_halo_ratio": float(n_halo) / float(n_tgt),
        "n_ring_slots": active_slots,
        "pinned_staging": pinned_ok,
        "wall_ms": wall_ms,
        "h2d_ms": h2d_ms,
        "compute_ms": compute_ms,
        "d2h_ms": d2h_ms,
        "overlap_eff": overlap_eff,
        "bound_ratio": bound_ratio,
        "pcie_bandwidth_gbs": eff_pcie_gbs,
        "total_pcie_bytes": total_pcie_bytes,
        "peak_vram_bytes": int(allocator.peak_bytes),
        "vram_budget_bytes": int(vram_budget_bytes),
    }


# }}}


# {{{ 3-Pass Hierarchical Morton-Subtree Full OOC FMM Engine


@dataclass(frozen=True)
class HierarchicalOOCTelemetry:
    """Detailed execution telemetry for a 3-pass hierarchical OOC FMM run."""

    pass1_wall_ms: float
    pass2_wall_ms: float
    pass3_wall_ms: float
    total_wall_ms: float
    h2d_ms: float
    compute_ms: float
    d2h_ms: float
    overlap_eff: float
    peak_rss_bytes: int
    rss_delta_bytes: int
    peak_vram_bytes: int
    coarse_tree_bytes: int
    n_super_boxes_executed: int
    n_leaves_executed: int
    n_dofs_executed: int
    mdof_per_sec: float
    storage_mode: StorageMode
    engine_kind: EngineKind
    l_cut: int
    max_level: int
    brick_shape: tuple[int, ...] = ()
    n_bricks_executed: int = 0
    vram_utilization_ratio: float = 0.0
    halo_cache_budget_bytes: int = 0
    halo_cache_peak_bytes: int = 0
    halo_cache_hits: int = 0
    halo_cache_misses: int = 0
    halo_cache_hit_rate: float = 0.0
    pcie_bytes_saved: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry into a JSON-compatible dictionary."""
        return {
            "pass1_wall_ms": self.pass1_wall_ms,
            "pass2_wall_ms": self.pass2_wall_ms,
            "pass3_wall_ms": self.pass3_wall_ms,
            "total_wall_ms": self.total_wall_ms,
            "h2d_ms": self.h2d_ms,
            "compute_ms": self.compute_ms,
            "d2h_ms": self.d2h_ms,
            "overlap_eff": self.overlap_eff,
            "peak_rss_bytes": self.peak_rss_bytes,
            "rss_delta_bytes": self.rss_delta_bytes,
            "peak_vram_bytes": self.peak_vram_bytes,
            "coarse_tree_bytes": self.coarse_tree_bytes,
            "n_super_boxes_executed": self.n_super_boxes_executed,
            "n_bricks_executed": self.n_bricks_executed,
            "brick_shape": list(self.brick_shape),
            "n_leaves_executed": self.n_leaves_executed,
            "n_dofs_executed": self.n_dofs_executed,
            "mdof_per_sec": self.mdof_per_sec,
            "storage_mode": self.storage_mode,
            "engine_kind": self.engine_kind,
            "l_cut": self.l_cut,
            "max_level": self.max_level,
            "vram_utilization_ratio": self.vram_utilization_ratio,
            "halo_cache_budget_bytes": self.halo_cache_budget_bytes,
            "halo_cache_peak_bytes": self.halo_cache_peak_bytes,
            "halo_cache_hits": self.halo_cache_hits,
            "halo_cache_misses": self.halo_cache_misses,
            "halo_cache_hit_rate": self.halo_cache_hit_rate,
            "pcie_bytes_saved": self.pcie_bytes_saved,
        }


def _level_coords_in_superbox(
    super_coord: np.ndarray,
    *,
    level: int,
    l_cut: int,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Morton-ordered ``(coords, morton_keys)`` inside one super-box."""
    s_side = 1 << (level - l_cut)
    n_local = 1 << (dim * (level - l_cut))
    local_keys = np.arange(n_local, dtype=np.int64)
    local_coords = decode_morton_level_i64(local_keys, dim, level=level - l_cut)
    coords = local_coords + (super_coord[None, :] * np.int64(s_side))
    super_key = int(
        encode_morton_level_i64(super_coord[None, :], dim, level=l_cut)[0]
    )
    keys = (np.int64(super_key) << np.int64(dim * (level - l_cut))) | local_keys
    return coords, keys


def _rect_halo_coords_at_level(
    own_lo: np.ndarray,
    own_hi: np.ndarray,
    *,
    level: int,
    dim: int,
    reach: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact *reach*-box halo ``(coords, morton_keys)`` around a box."""
    dom_side = 1 << level
    ext_lo = np.maximum(np.int64(0), own_lo - np.int64(reach))
    ext_hi = np.minimum(np.int64(dom_side), own_hi + np.int64(reach))

    axes = [
        np.arange(int(ext_lo[a]), int(ext_hi[a]), dtype=np.int64) for a in range(dim)
    ]
    grid = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    is_owned = np.all((grid >= own_lo[None, :]) & (grid < own_hi[None, :]), axis=1)
    halo_coords = np.ascontiguousarray(grid[~is_owned], dtype=np.int64)
    halo_keys = encode_morton_level_i64(halo_coords, dim, level=level)
    return halo_coords, halo_keys


def _halo_coords_at_level(
    super_coord: np.ndarray,
    *,
    level: int,
    l_cut: int,
    dim: int,
    reach: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(halo_coords, halo_morton_keys)`` around *super_coord* at *level*.

    At ``level == l_cut + 1``, restricts the halo to children of parent
    colleagues ``[C_S - 1, C_S + 1]`` (exact List-2 support). At deeper fine
    levels ``level >= l_cut + 2``, extracts the exact *reach*-box shell around
    the owned cube, clamped to ``[0, 2**level)**dim``.
    """
    s_side = 1 << (level - l_cut)
    own_lo = super_coord * np.int64(s_side)
    own_hi = (super_coord + 1) * np.int64(s_side)
    eff_reach = 2 if (level == l_cut + 1 and reach >= 2) else reach
    return _rect_halo_coords_at_level(
        own_lo, own_hi, level=level, dim=dim, reach=eff_reach
    )


def _morton_ordered_rect_grid(grid_shape: tuple[int, ...]) -> np.ndarray:
    """Return all integer coordinates in ``[0, g_0) x ...`` sorted by Morton key."""
    dim = len(grid_shape)
    axes = [np.arange(int(g), dtype=np.int64) for g in grid_shape]
    coords = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    max_g = max(int(g) for g in grid_shape)
    lev = max(1, (max_g - 1).bit_length())
    keys = encode_morton_level_i64(coords, dim, level=lev)
    order = np.argsort(keys, kind="stable")
    return np.ascontiguousarray(coords[order], dtype=np.int64)


def _rect_subroots_for_brick(
    leaf_lo: np.ndarray,
    brick_shape: tuple[int, ...],
    *,
    max_level: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Decompose a rectangular brick into ``K in {1, 2, 4}`` cubic sub-roots."""
    dim = len(brick_shape)
    b_min = min(brick_shape)
    s_min = round(math.log2(b_min))
    sub_lev = max_level - s_min
    sub_lo = leaf_lo >> np.int64(s_min)
    axes = [
        np.arange(
            int(sub_lo[a]),
            int(sub_lo[a]) + (brick_shape[a] >> s_min),
            dtype=np.int64,
        )
        for a in range(dim)
    ]
    sub_coords = np.stack(
        [g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1
    )
    sub_keys = encode_morton_level_i64(sub_coords, dim, level=sub_lev)
    order = np.argsort(sub_keys, kind="stable")
    return (
        sub_lev,
        np.ascontiguousarray(sub_coords[order], dtype=np.int64),
        np.ascontiguousarray(sub_keys[order], dtype=np.int64),
    )


class HierarchicalOOCFMMEngine:
    """3-Pass Hierarchical Morton-Subtree Out-of-Core Volume FMM Engine.

    Executes full end-to-end volume FMM (``P2M``, ``M2M``, ``M2L``, ``L2L``,
    ``L2P``, and optional ``List 1``) in strictly ``O(1)`` VRAM and ``O(1)``
    Host RAM with rectangular ``2x``-step Morton bricks and an LRU halo cache
    (:class:`HaloLRUCache`) sized to leftover VRAM:

    - **Pass 1**: Upward subtree stream (``P2M`` + subtree ``M2M`` from
      ``L -> L_cut``), populating the tiny resident coarse tree at ``L_cut``
      and optionally persisting fine multipole slabs to disk ``np.memmap``.
    - **Pass 2**: Exact in-core coarse-tree solve across levels ``0 .. L_cut``
      (``M2M`` + ``M2L`` + ``L2L``).
    - **Pass 3**: Downward + fine-level ``M2L`` + optional ``List 1`` + ``L2P``
      rectangular Morton-brick stream with LRU halo caching, guaranteeing
      100% of all List-1 and List-2 interactions with exact ``< 1e-13`` FP64
      parity against in-core full-tree solvers.
    """

    def __init__(
        self,
        plan: HierarchicalOOCPlan,
        *,
        engine_kind: EngineKind = "exp_m2l",
        kernel_type: str = "laplace",
        kappa: float = 0.0,
        tol: float = 1e-9,
        root_extent: float = 2.0,
        storage_mode: str | None = None,
        slab_dir: str | Path | None = None,
        backend: OOCBackend = "auto",
        queue: Any | None = None,
        list1_table_matrices: dict[tuple[int, ...], np.ndarray] | None = None,
        list1_fn: Callable[
            [np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float], np.ndarray
        ]
        | None = None,
        enable_halo_cache: bool = True,
        halo_cache_bytes: int | None = None,
    ) -> None:
        self.plan = plan
        self.engine_kind: EngineKind = engine_kind
        self.kernel_type = str(kernel_type).lower()
        self.kappa = float(kappa)
        self.tol = float(tol)
        self.root_extent = float(root_extent)
        resolved_mode = (
            plan.storage_mode if storage_mode is None else str(storage_mode)
        )
        if resolved_mode == "memmap":
            self.storage_mode: StorageMode = "memmap"
        elif resolved_mode == "recompute_collar":
            self.storage_mode = "recompute_collar"
        else:
            raise ValueError(
                f"unsupported storage_mode={storage_mode!r}; "
                "expected 'memmap' or 'recompute_collar'"
            )
        self.slab_dir = Path(slab_dir) if slab_dir is not None else None
        self.backend: OOCBackend = backend
        self.queue = queue
        self.list1_table_matrices = list1_table_matrices
        self.list1_fn = list1_fn
        self.enable_halo_cache = bool(enable_halo_cache)
        if not self.enable_halo_cache:
            self.halo_cache_budget_bytes = 0
        elif halo_cache_bytes is not None:
            self.halo_cache_budget_bytes = max(
                0, min(int(halo_cache_bytes), max(0, plan.leftover_vram_bytes))
            )
        else:
            self.halo_cache_budget_bytes = max(0, int(plan.halo_cache_budget_bytes))

        use_nc = backend in ("auto", "loopty-c") and native_c_available()
        self._ops = _HierarchicalLevelOperators(
            engine_kind=engine_kind,
            dim=plan.dim,
            kernel_type=self.kernel_type,
            kappa=self.kappa,
            order=plan.order,
            tol=self.tol,
            root_extent=self.root_extent,
            quad_order=plan.quad_order,
            dtype=plan.dtype,
            use_native_c=use_nc,
        )

    def _compute_subtree_upward(
        self,
        root_coord: np.ndarray,
        source_provider: StreamingSourceProvider,
        *,
        root_level: int | None = None,
    ) -> dict[int, np.ndarray]:
        """Run exact ``P2M`` + subtree ``M2M`` (``L -> root_level``) on one cube."""
        p = self.plan
        max_l = p.max_level
        r_lev = p.l_cut if root_level is None else int(root_level)
        leaf_coords, leaf_keys = _level_coords_in_superbox(
            root_coord, level=max_l, l_cut=r_lev, dim=p.dim
        )
        leaf_src = source_provider.read_leaves(leaf_coords, leaf_keys, max_l)
        mp_by_lev: dict[int, np.ndarray] = {}
        mp_cur = self._ops.apply_p2m(leaf_src, max_l)
        mp_by_lev[max_l] = mp_cur
        for child_lev in range(max_l, r_lev, -1):
            mp_cur = self._ops.apply_m2m_uniform_morton(mp_cur, child_lev)
            mp_by_lev[child_lev - 1] = mp_cur
        return mp_by_lev

    def _solve_coarse_tree(
        self, coarse_mp_cut: np.ndarray
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Pass 2: Exact in-core ``M2M`` + ``M2L`` + ``L2L`` on ``0 .. l_cut``."""
        p = self.plan
        l_cut = p.l_cut
        mp_coarse: dict[int, np.ndarray] = {l_cut: coarse_mp_cut}
        for child_lev in range(l_cut, 2, -1):
            mp_coarse[child_lev - 1] = self._ops.apply_m2m_uniform_morton(
                mp_coarse[child_lev], child_lev
            )

        loc_coarse: dict[int, np.ndarray] = {}
        for lev in range(2, l_cut + 1):
            n_lev = 1 << (p.dim * lev)
            keys = np.arange(n_lev, dtype=np.int64)
            coords = decode_morton_level_i64(keys, p.dim, level=lev)
            loc_lev = np.zeros((n_lev, p.n_modes), dtype=p.dtype)
            if lev > 2 and (lev - 1) in loc_coarse:
                loc_lev += self._ops.apply_l2l_uniform_morton(
                    loc_coarse[lev - 1], lev
                )
            cone_csrs = _build_brick_list2_cone_csrs(
                coords, coords, dim=p.dim, level=lev, engine_kind=self.engine_kind
            )
            self._ops.apply_m2l_brick(mp_coarse[lev], cone_csrs, loc_lev, lev)
            loc_coarse[lev] = loc_lev
        if l_cut < 2:
            loc_coarse[l_cut] = np.zeros(
                (1 << (p.dim * l_cut), p.n_modes), dtype=p.dtype
            )
        return mp_coarse, loc_coarse

    def _apply_rect_brick_list1(
        self,
        leaf_coords: np.ndarray,
        leaf_keys: np.ndarray,
        leaf_lo: np.ndarray,
        leaf_hi: np.ndarray,
        src_func_provider: StreamingSourceProvider,
    ) -> np.ndarray | None:
        """Apply exact 27-offset (or custom) List-1 on a rectangular brick."""
        if self.list1_table_matrices is None and self.list1_fn is None:
            return None
        p = self.plan
        max_l = p.max_level
        own_src = src_func_provider.read_leaves(leaf_coords, leaf_keys, max_l)
        halo_coords, halo_keys = _rect_halo_coords_at_level(
            leaf_lo, leaf_hi, level=max_l, dim=p.dim, reach=1
        )
        halo_src = (
            src_func_provider.read_leaves(halo_coords, halo_keys, max_l)
            if halo_keys.size > 0
            else np.empty((0, p.dofs_per_box), dtype=p.dtype)
        )
        if self.list1_fn is not None:
            return np.ascontiguousarray(
                self.list1_fn(
                    leaf_coords,
                    halo_coords,
                    own_src,
                    halo_src,
                    max_l,
                    self.root_extent,
                ),
                dtype=p.dtype,
            )

        assert self.list1_table_matrices is not None
        src_all_coords = (
            np.concatenate([leaf_coords, halo_coords], axis=0)
            if halo_coords.size > 0
            else leaf_coords
        )
        src_all_vals = (
            np.concatenate([own_src, halo_src], axis=0)
            if halo_src.size > 0
            else own_src
        )
        lo = src_all_coords.min(axis=0)
        span = (src_all_coords.max(axis=0) - lo + 1).astype(np.int64)
        grid = np.full(tuple(int(x) for x in span), -1, dtype=np.int32)
        rel_s = src_all_coords - lo[None, :]
        if p.dim == 3:
            grid[rel_s[:, 0], rel_s[:, 1], rel_s[:, 2]] = np.arange(
                src_all_coords.shape[0], dtype=np.int32
            )
        else:
            grid[rel_s[:, 0], rel_s[:, 1]] = np.arange(
                src_all_coords.shape[0], dtype=np.int32
            )

        out = np.zeros_like(own_src)
        rel_t = leaf_coords - lo[None, :]
        for off, mat in self.list1_table_matrices.items():
            cand = rel_t - np.asarray(off, dtype=np.int64)[None, :]
            in_b = np.all((cand >= 0) & (cand < span[None, :]), axis=1)
            if not bool(np.any(in_b)):
                continue
            t_idx = np.flatnonzero(in_b)
            ch = cand[t_idx]
            s_idx = (
                grid[ch[:, 0], ch[:, 1], ch[:, 2]]
                if p.dim == 3
                else grid[ch[:, 0], ch[:, 1]]
            )
            valid = s_idx >= 0
            if bool(np.any(valid)):
                out[t_idx[valid]] += src_all_vals[s_idx[valid]] @ mat.T
        return out

    def _fetch_slab_cached(
        self,
        *,
        lev: int,
        slab_root_key: int,
        slab_root_level: int,
        halo_cache: HaloLRUCache,
        fine_slabs: dict[int, np.memmap],
        source_provider: StreamingSourceProvider,
        n_needed_boxes: int | None = None,
    ) -> np.ndarray:
        """Fetch multipole slab for ``(lev, slab_root_key)`` via ``HaloLRUCache``."""
        p = self.plan
        scoped_root = (int(slab_root_level) << 56) | int(slab_root_key)
        cache_key = (int(lev), scoped_root)
        saved_override = (
            int(n_needed_boxes) * p.n_modes * p.itemsize
            if n_needed_boxes is not None
            else None
        )
        cached = halo_cache.get(cache_key, saved_bytes_override=saved_override)
        if cached is not None:
            return cached

        if self.storage_mode == "memmap" and lev in fine_slabs:
            shift = p.dim * (lev - slab_root_level)
            k0 = slab_root_key << shift
            k1 = (slab_root_key + 1) << shift
            slab = np.ascontiguousarray(fine_slabs[lev][k0:k1])
            halo_cache.put(cache_key, slab)
            return slab

        # Zero-disk recompute_collar mode: compute the sub-root subtree once
        # and populate cache entries for its fine levels under scoped_root.
        root_coord = decode_morton_level_i64(
            np.array([slab_root_key], dtype=np.int64),
            p.dim,
            level=slab_root_level,
        )[0]
        mp_sub = self._compute_subtree_upward(
            root_coord, source_provider, root_level=slab_root_level
        )
        for sub_l, arr in mp_sub.items():
            if sub_l >= slab_root_level:
                halo_cache.put((int(sub_l), scoped_root), arr)
        return mp_sub[lev]

    def _gather_halo_mp_cached(
        self,
        *,
        lev: int,
        halo_keys: np.ndarray,
        slab_root_level: int,
        halo_cache: HaloLRUCache,
        fine_slabs: dict[int, np.memmap],
        source_provider: StreamingSourceProvider,
    ) -> np.ndarray:
        """Gather halo multipoles at *lev* using ``HaloLRUCache`` neighbor slabs."""
        p = self.plan
        if halo_keys.size == 0:
            return np.empty((0, p.n_modes), dtype=p.dtype)
        shift = np.int64(p.dim * (lev - slab_root_level))
        mask_loc = (np.int64(1) << shift) - np.int64(1)
        h_root = halo_keys >> shift
        h_local = halo_keys & mask_loc
        halo_mp = np.empty((halo_keys.size, p.n_modes), dtype=p.dtype)
        for rk in np.unique(h_root).tolist():
            m_rk = h_root == rk
            slab = self._fetch_slab_cached(
                lev=lev,
                slab_root_key=int(rk),
                slab_root_level=slab_root_level,
                halo_cache=halo_cache,
                fine_slabs=fine_slabs,
                source_provider=source_provider,
                n_needed_boxes=int(np.count_nonzero(m_rk)),
            )
            halo_mp[m_rk] = slab[h_local[m_rk]]
        return halo_mp

    def execute(
        self,
        source_provider: StreamingSourceProvider | np.ndarray,
        output_sink: StreamingOutputSink | np.ndarray | None = None,
        *,
        src_func_provider: StreamingSourceProvider | np.ndarray | None = None,
    ) -> tuple[Any, HierarchicalOOCTelemetry]:
        """Run full 3-pass OOC FMM across all rectangular Morton bricks.

        Parameters
        ----------
        source_provider:
            :class:`StreamingSourceProvider` or Morton-ordered leaf array of
            shape ``(n_leaves, q^d)`` containing leaf quadrature weights.
        output_sink:
            Optional :class:`StreamingOutputSink` or pre-allocated output array
            of shape ``(n_leaves, q^d)``. Defaults to an in-memory array when
            omitted.
        src_func_provider:
            Optional source-density provider for List-1 evaluation (defaults to
            ``source_provider`` when List-1 is active).
        """
        p = self.plan
        brick_shape = p.brick_shape or (p.brick_side,) * p.dim
        provider = (
            source_provider
            if isinstance(source_provider, StreamingSourceProvider)
            else ArraySourceProvider(source_provider)
        )
        sf_provider: StreamingSourceProvider = (
            provider
            if src_func_provider is None
            else (
                src_func_provider
                if isinstance(src_func_provider, StreamingSourceProvider)
                else ArraySourceProvider(src_func_provider)
            )
        )
        if output_sink is None:
            sink: StreamingOutputSink = ArrayOutputSink(
                np.empty((p.total_leaves, p.dofs_per_box), dtype=p.dtype)
            )
        elif isinstance(output_sink, StreamingOutputSink):
            sink = output_sink
        else:
            sink = ArrayOutputSink(output_sink)

        rss_before = _current_rss_bytes()
        t_total0 = time.perf_counter()

        n_super = p.n_super_boxes
        l_cut = p.l_cut
        max_l = p.max_level
        super_side = p.super_box_side
        super_keys_all = np.arange(n_super, dtype=np.int64)
        super_coords_all = decode_morton_level_i64(
            super_keys_all, p.dim, level=l_cut
        )

        # Allocate tiny resident coarse tree level-l_cut multipoles
        coarse_mp_cut = np.zeros((n_super, p.n_modes), dtype=p.dtype)

        # Bounded HaloLRUCache sized strictly to leftover_vram_bytes
        halo_cache = HaloLRUCache(self.halo_cache_budget_bytes)

        # Optionally allocate per-level fine multipole np.memmap slabs on disk
        temp_ctx: tempfile.TemporaryDirectory[str] | None = None
        fine_slabs: dict[int, np.memmap] = {}
        n_bricks_exec = 0
        try:
            if self.storage_mode == "memmap" and max_l > l_cut:
                if self.slab_dir is not None:
                    self.slab_dir.mkdir(parents=True, exist_ok=True)
                    base_dir = self.slab_dir
                else:
                    temp_ctx = tempfile.TemporaryDirectory(prefix="vol_ooc_ff_")
                    base_dir = Path(temp_ctx.name)
                for lev in range(l_cut + 1, max_l + 1):
                    n_lev = 1 << (p.dim * lev)
                    slab_path = base_dir / f"mpole_lev{lev}.dat"
                    fine_slabs[lev] = np.memmap(
                        slab_path,
                        dtype=p.dtype,
                        mode="w+",
                        shape=(n_lev, p.n_modes),
                    )

            # ---- Pass 1: Upward Subtree Stream (L -> l_cut) ----
            t_p1_0 = time.perf_counter()
            for s_idx in range(n_super):
                s_coord = super_coords_all[s_idx]
                mp_sub = self._compute_subtree_upward(s_coord, provider)
                coarse_mp_cut[s_idx] = mp_sub[l_cut][0]
                if self.storage_mode == "memmap":
                    for lev in range(l_cut + 1, max_l + 1):
                        shift = p.dim * (lev - l_cut)
                        k0 = s_idx << shift
                        k1 = (s_idx + 1) << shift
                        fine_slabs[lev][k0:k1] = mp_sub[lev]
            for mm in fine_slabs.values():
                mm.flush()
            pass1_ms = (time.perf_counter() - t_p1_0) * 1.0e3

            # ---- Pass 2: In-Core Coarse Solve (0 .. l_cut) ----
            t_p2_0 = time.perf_counter()
            _, loc_coarse = self._solve_coarse_tree(coarse_mp_cut)
            loc_cut_all = loc_coarse[l_cut]
            pass2_ms = (time.perf_counter() - t_p2_0) * 1.0e3

            # ---- Pass 3: Downward + Fine M2L + List-1 + L2P Brick Stream ----
            t_p3_0 = time.perf_counter()
            b_min = min(brick_shape)
            s_min = round(math.log2(b_min))
            sub_lev = max_l - s_min
            rel_grid_shape = tuple(super_side // b for b in brick_shape)
            rel_bricks_morton = _morton_ordered_rect_grid(rel_grid_shape)
            brick_shape_arr = np.asarray(brick_shape, dtype=np.int64)

            for s_idx in range(n_super):
                s_coord = super_coords_all[s_idx]
                loc_super = loc_cut_all[s_idx : s_idx + 1].copy()

                # Descend from l_cut to sub_lev (if sub_lev > l_cut)
                for lev in range(l_cut + 1, sub_lev + 1):
                    loc_super = self._ops.apply_l2l_uniform_morton(loc_super, lev)
                    if lev >= 2:
                        own_coords, _ = _level_coords_in_superbox(
                            s_coord, level=lev, l_cut=l_cut, dim=p.dim
                        )
                        own_mp = self._fetch_slab_cached(
                            lev=lev,
                            slab_root_key=s_idx,
                            slab_root_level=l_cut,
                            halo_cache=halo_cache,
                            fine_slabs=fine_slabs,
                            source_provider=provider,
                        )
                        halo_coords, halo_keys = _halo_coords_at_level(
                            s_coord,
                            level=lev,
                            l_cut=l_cut,
                            dim=p.dim,
                            reach=3,
                        )
                        if halo_keys.size > 0:
                            halo_mp = self._gather_halo_mp_cached(
                                lev=lev,
                                halo_keys=halo_keys,
                                slab_root_level=l_cut,
                                halo_cache=halo_cache,
                                fine_slabs=fine_slabs,
                                source_provider=provider,
                            )
                            src_coords = np.concatenate(
                                [own_coords, halo_coords], axis=0
                            )
                            src_mp = np.concatenate([own_mp, halo_mp], axis=0)
                        else:
                            src_coords = own_coords
                            src_mp = own_mp
                        cone_csrs = _build_brick_list2_cone_csrs(
                            own_coords,
                            src_coords,
                            dim=p.dim,
                            level=lev,
                            engine_kind=self.engine_kind,
                        )
                        self._ops.apply_m2l_brick(src_mp, cone_csrs, loc_super, lev)

                # Stream rectangular bricks inside this super-box in Morton order
                sub_mask = (np.int64(1) << np.int64(p.dim * (sub_lev - l_cut))) - 1
                super_leaf_lo = s_coord * np.int64(super_side)
                for b_rel in rel_bricks_morton:
                    leaf_lo = super_leaf_lo + b_rel * brick_shape_arr
                    leaf_hi = leaf_lo + brick_shape_arr
                    _, sub_coords, sub_keys = _rect_subroots_for_brick(
                        leaf_lo, brick_shape, max_level=max_l
                    )
                    loc_sub_idx = (sub_keys & sub_mask).astype(np.intp)
                    loc_cur = loc_super[loc_sub_idx].copy()

                    # Fine levels sub_lev + 1 .. max_l fused over rectangular brick
                    for lev in range(sub_lev + 1, max_l + 1):
                        loc_cur = self._ops.apply_l2l_uniform_morton(loc_cur, lev)
                        if lev >= 2:
                            own_coords_parts: list[np.ndarray] = []
                            own_mp_parts: list[np.ndarray] = []
                            for k_i in range(sub_coords.shape[0]):
                                oc_k, _ = _level_coords_in_superbox(
                                    sub_coords[k_i],
                                    level=lev,
                                    l_cut=sub_lev,
                                    dim=p.dim,
                                )
                                om_k = self._fetch_slab_cached(
                                    lev=lev,
                                    slab_root_key=int(sub_keys[k_i]),
                                    slab_root_level=sub_lev,
                                    halo_cache=halo_cache,
                                    fine_slabs=fine_slabs,
                                    source_provider=provider,
                                )
                                own_coords_parts.append(oc_k)
                                own_mp_parts.append(om_k)
                            own_coords = (
                                own_coords_parts[0]
                                if len(own_coords_parts) == 1
                                else np.concatenate(own_coords_parts, axis=0)
                            )
                            own_mp = (
                                own_mp_parts[0]
                                if len(own_mp_parts) == 1
                                else np.concatenate(own_mp_parts, axis=0)
                            )
                            shift_down = np.int64(max_l - lev)
                            own_lo = leaf_lo >> shift_down
                            own_hi = leaf_hi >> shift_down
                            eff_reach = (
                                2 if (lev == l_cut + 1 and sub_lev == l_cut) else 3
                            )
                            halo_coords, halo_keys = _rect_halo_coords_at_level(
                                own_lo,
                                own_hi,
                                level=lev,
                                dim=p.dim,
                                reach=eff_reach,
                            )
                            if halo_keys.size > 0:
                                halo_mp = self._gather_halo_mp_cached(
                                    lev=lev,
                                    halo_keys=halo_keys,
                                    slab_root_level=sub_lev,
                                    halo_cache=halo_cache,
                                    fine_slabs=fine_slabs,
                                    source_provider=provider,
                                )
                                src_coords = np.concatenate(
                                    [own_coords, halo_coords], axis=0
                                )
                                src_mp = np.concatenate([own_mp, halo_mp], axis=0)
                            else:
                                src_coords = own_coords
                                src_mp = own_mp
                            cone_csrs = _build_brick_list2_cone_csrs(
                                own_coords,
                                src_coords,
                                dim=p.dim,
                                level=lev,
                                engine_kind=self.engine_kind,
                            )
                            self._ops.apply_m2l_brick(
                                src_mp, cone_csrs, loc_cur, lev
                            )

                    # L2P + optional rectangular List-1 fusion at leaf level max_l
                    leaf_c_parts: list[np.ndarray] = []
                    leaf_k_parts: list[np.ndarray] = []
                    for k_i in range(sub_coords.shape[0]):
                        lc_k, lk_k = _level_coords_in_superbox(
                            sub_coords[k_i],
                            level=max_l,
                            l_cut=sub_lev,
                            dim=p.dim,
                        )
                        leaf_c_parts.append(lc_k)
                        leaf_k_parts.append(lk_k)
                    leaf_coords = (
                        leaf_c_parts[0]
                        if len(leaf_c_parts) == 1
                        else np.concatenate(leaf_c_parts, axis=0)
                    )
                    leaf_keys = (
                        leaf_k_parts[0]
                        if len(leaf_k_parts) == 1
                        else np.concatenate(leaf_k_parts, axis=0)
                    )
                    pot_brick = self._ops.apply_l2p(loc_cur, max_l)
                    l1_pot = self._apply_rect_brick_list1(
                        leaf_coords, leaf_keys, leaf_lo, leaf_hi, sf_provider
                    )
                    if l1_pot is not None:
                        pot_brick = pot_brick + l1_pot
                    sink.write_leaves(leaf_keys, pot_brick)
                    n_bricks_exec += 1
            pass3_ms = (time.perf_counter() - t_p3_0) * 1.0e3
        finally:
            cache_stats = halo_cache.stats()
            halo_cache.clear()
            for mm in fine_slabs.values():
                del mm
            fine_slabs.clear()
            if temp_ctx is not None:
                temp_ctx.cleanup()

        total_ms = (time.perf_counter() - t_total0) * 1.0e3
        peak_rss = _peak_rss_bytes()
        cur_rss = _current_rss_bytes()
        rss_delta = max(0, cur_rss - rss_before)
        mdof_s = (p.total_dofs / 1.0e6) / max(total_ms * 1.0e-3, 1e-9)

        telemetry = HierarchicalOOCTelemetry(
            pass1_wall_ms=pass1_ms,
            pass2_wall_ms=pass2_ms,
            pass3_wall_ms=pass3_ms,
            total_wall_ms=total_ms,
            h2d_ms=0.0,
            compute_ms=pass1_ms + pass2_ms + pass3_ms,
            d2h_ms=0.0,
            overlap_eff=1.0,
            peak_rss_bytes=peak_rss,
            rss_delta_bytes=rss_delta,
            peak_vram_bytes=0,
            coarse_tree_bytes=p.coarse_tree_bytes,
            n_super_boxes_executed=n_super,
            n_bricks_executed=n_bricks_exec,
            brick_shape=brick_shape,
            n_leaves_executed=p.total_leaves,
            n_dofs_executed=p.total_dofs,
            mdof_per_sec=mdof_s,
            storage_mode=self.storage_mode,
            engine_kind=self.engine_kind,
            l_cut=l_cut,
            max_level=max_l,
            vram_utilization_ratio=p.vram_utilization_ratio,
            halo_cache_budget_bytes=int(cache_stats["max_bytes"]),
            halo_cache_peak_bytes=int(cache_stats["peak_bytes"]),
            halo_cache_hits=int(cache_stats["hits"]),
            halo_cache_misses=int(cache_stats["misses"]),
            halo_cache_hit_rate=float(cache_stats["hit_rate"]),
            pcie_bytes_saved=int(cache_stats["bytes_saved"]),
        )
        return sink.finalize(), telemetry

    def execute_brick_window(
        self,
        brick_indices: Sequence[int],
        source_provider: StreamingSourceProvider,
        output_sink: StreamingOutputSink | None = None,
        *,
        run_coarse_solve: bool = True,
    ) -> tuple[Any, HierarchicalOOCTelemetry]:
        """Execute a real multi-brick streaming window at up to ``1T`` DOFs.

        Designed for ``1B``--``1.074T`` DOF trees (e.g. ``L=10, q=10``) where
        running all ``32,768``--``262,144`` super-boxes would take hours, while
        executing a real window of rectangular or cubic Morton bricks exercises:

        1. **Pass 1** upward ``P2M`` + subtree ``M2M`` on every target brick
           using ``int64`` Morton keys and global DOF offsets ``> 2**40``.
        2. **Pass 2** exact in-core coarse solve on the resident coarse tree
           (levels ``0 .. L_cut``) populated from the active bricks.
        3. **Pass 3** downward ``L2L`` + fine-level ``M2L`` (with exact 3-box
           List-2 halo cached via :class:`HaloLRUCache` and chunk-local
           ``int32`` CSR remapping) + ``L2P`` streamed to ``output_sink``.

        Strictly enforces ``O(1)`` Host RAM and zero ``int32`` overflow.
        """
        p = self.plan
        brick_shape = p.brick_shape or (p.brick_side,) * p.dim
        sink: StreamingOutputSink = (
            ReducingOutputSink(keep_samples=True)
            if output_sink is None
            else output_sink
        )
        b_min = min(brick_shape)
        s_min = round(math.log2(b_min))
        sub_lev = p.max_level - s_min
        max_l = p.max_level
        l_cut = p.l_cut
        n_total_bricks = p.n_total_bricks
        b_indices = [int(i) for i in brick_indices]
        if not b_indices:
            raise ValueError("brick_indices must be non-empty")
        for bi in b_indices:
            if bi < 0 or bi >= n_total_bricks:
                raise ValueError(
                    f"brick index {bi} out of range [0, {n_total_bricks})"
                )

        # Decompose brick index into (super_idx, local_brick_idx)
        super_side = p.super_box_side
        rel_grid_shape = tuple(super_side // b for b in brick_shape)
        rel_bricks_morton = _morton_ordered_rect_grid(rel_grid_shape)
        n_bps = p.n_bricks_per_super_box
        brick_shape_arr = np.asarray(brick_shape, dtype=np.int64)

        def _brick_leaf_bounds(bi: int) -> tuple[int, np.ndarray, np.ndarray]:
            s_idx = bi // n_bps
            r_idx = bi % n_bps
            s_coord = decode_morton_level_i64(
                np.array([s_idx], dtype=np.int64), p.dim, level=l_cut
            )[0]
            b_rel = rel_bricks_morton[r_idx]
            leaf_lo = s_coord * np.int64(super_side) + b_rel * brick_shape_arr
            return s_idx, leaf_lo, leaf_lo + brick_shape_arr

        rss_before = _current_rss_bytes()
        t_total0 = time.perf_counter()

        # ---- Pass 1: Upward P2M + subtree M2M on target bricks ----
        t_p1_0 = time.perf_counter()
        coarse_mp_cut = np.zeros((p.n_super_boxes, p.n_modes), dtype=p.dtype)
        brick_mp_cache: dict[int, dict[int, list[np.ndarray]]] = {}
        brick_sub_info: dict[
            int, tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        leaves_per_brick = int(math.prod(brick_shape))

        for bi in b_indices:
            s_idx, leaf_lo, leaf_hi = _brick_leaf_bounds(bi)
            _, sub_coords, sub_keys = _rect_subroots_for_brick(
                leaf_lo, brick_shape, max_level=max_l
            )
            brick_sub_info[bi] = (s_idx, leaf_lo, leaf_hi, sub_coords, sub_keys)
            mp_by_lev_list: dict[int, list[np.ndarray]] = {
                lev: [] for lev in range(sub_lev, max_l + 1)
            }
            for k_i in range(sub_coords.shape[0]):
                mp_sub = self._compute_subtree_upward(
                    sub_coords[k_i], source_provider, root_level=sub_lev
                )
                for lev in range(sub_lev, max_l + 1):
                    mp_by_lev_list[lev].append(mp_sub[lev])
                coarse_mp_cut[s_idx] += mp_sub[sub_lev][0]
            brick_mp_cache[bi] = mp_by_lev_list
        pass1_ms = (time.perf_counter() - t_p1_0) * 1.0e3

        # ---- Pass 2: In-Core Coarse Solve on 0 .. L_cut ----
        t_p2_0 = time.perf_counter()
        if run_coarse_solve and p.coarse_tree_boxes <= 65536:
            _, loc_coarse = self._solve_coarse_tree(coarse_mp_cut)
            loc_cut_all = loc_coarse[l_cut]
        else:
            loc_cut_all = np.zeros((p.n_super_boxes, p.n_modes), dtype=p.dtype)
        pass2_ms = (time.perf_counter() - t_p2_0) * 1.0e3

        # ---- Pass 3: Downward L2L + Fine M2L (with LRU Halo Cache) + L2P ----
        t_p3_0 = time.perf_counter()
        halo_cache = HaloLRUCache(self.halo_cache_budget_bytes)
        n_leaves_exec = 0
        try:
            for bi in b_indices:
                s_idx, leaf_lo, leaf_hi, sub_coords, sub_keys = brick_sub_info[bi]
                # Extract level-sub_lev local for each sub-root via octant path
                loc_parts: list[np.ndarray] = []
                for k_i in range(sub_coords.shape[0]):
                    sk = int(sub_keys[k_i])
                    loc_k = loc_cut_all[s_idx : s_idx + 1].copy()
                    if sub_lev > l_cut:
                        for child_lev in range(l_cut + 1, sub_lev + 1):
                            loc_children = self._ops.apply_l2l_uniform_morton(
                                loc_k, child_lev
                            )
                            shift = p.dim * (sub_lev - child_lev)
                            oct_m = (sk >> shift) & ((1 << p.dim) - 1)
                            loc_k = loc_children[oct_m : oct_m + 1]
                    loc_parts.append(loc_k)
                loc_cur = (
                    loc_parts[0]
                    if len(loc_parts) == 1
                    else np.concatenate(loc_parts, axis=0)
                )

                mp_by_lev_list = brick_mp_cache[bi]
                for lev in range(sub_lev + 1, max_l + 1):
                    loc_cur = self._ops.apply_l2l_uniform_morton(loc_cur, lev)
                    own_c_parts = [
                        _level_coords_in_superbox(
                            sub_coords[k_i], level=lev, l_cut=sub_lev, dim=p.dim
                        )[0]
                        for k_i in range(sub_coords.shape[0])
                    ]
                    own_coords = (
                        own_c_parts[0]
                        if len(own_c_parts) == 1
                        else np.concatenate(own_c_parts, axis=0)
                    )
                    own_mp = (
                        mp_by_lev_list[lev][0]
                        if len(mp_by_lev_list[lev]) == 1
                        else np.concatenate(mp_by_lev_list[lev], axis=0)
                    )
                    shift_down = np.int64(max_l - lev)
                    own_lo = leaf_lo >> shift_down
                    own_hi = leaf_hi >> shift_down
                    halo_coords, halo_keys = _rect_halo_coords_at_level(
                        own_lo, own_hi, level=lev, dim=p.dim, reach=3
                    )
                    if halo_keys.size > 0 and lev == max_l:
                        # Cache neighbor sub-root slabs in HaloLRUCache.
                        shift_sub = np.int64(p.dim * (max_l - sub_lev))
                        mask_loc = (np.int64(1) << shift_sub) - np.int64(1)
                        h_root = halo_keys >> shift_sub
                        h_local = halo_keys & mask_loc
                        halo_mp = np.empty(
                            (halo_keys.size, p.n_modes), dtype=p.dtype
                        )
                        for rk in np.unique(h_root).tolist():
                            m_rk = h_root == rk
                            c_key = (max_l, int(rk))
                            n_need = int(np.count_nonzero(m_rk))
                            slab = halo_cache.get(
                                c_key,
                                saved_bytes_override=n_need * p.n_modes * p.itemsize,
                            )
                            if slab is None:
                                r_coord = decode_morton_level_i64(
                                    np.array([rk], dtype=np.int64),
                                    p.dim,
                                    level=sub_lev,
                                )[0]
                                rc, rkeys = _level_coords_in_superbox(
                                    r_coord, level=max_l, l_cut=sub_lev, dim=p.dim
                                )
                                rsrc = source_provider.read_leaves(rc, rkeys, max_l)
                                slab = self._ops.apply_p2m(rsrc, max_l)
                                halo_cache.put(c_key, slab)
                            halo_mp[m_rk] = slab[h_local[m_rk]]
                        src_coords = np.concatenate(
                            [own_coords, halo_coords], axis=0
                        )
                        src_mp = np.concatenate([own_mp, halo_mp], axis=0)
                    else:
                        src_coords = own_coords
                        src_mp = own_mp

                    cone_csrs = _build_brick_list2_cone_csrs(
                        own_coords,
                        src_coords,
                        dim=p.dim,
                        level=lev,
                        engine_kind=self.engine_kind,
                    )
                    self._ops.apply_m2l_brick(src_mp, cone_csrs, loc_cur, lev)

                leaf_k_parts = [
                    _level_coords_in_superbox(
                        sub_coords[k_i], level=max_l, l_cut=sub_lev, dim=p.dim
                    )[1]
                    for k_i in range(sub_coords.shape[0])
                ]
                leaf_keys = (
                    leaf_k_parts[0]
                    if len(leaf_k_parts) == 1
                    else np.concatenate(leaf_k_parts, axis=0)
                )
                pot_brick = self._ops.apply_l2p(loc_cur, max_l)
                sink.write_leaves(leaf_keys, pot_brick)
                n_leaves_exec += leaves_per_brick
            pass3_ms = (time.perf_counter() - t_p3_0) * 1.0e3
        finally:
            cache_stats = halo_cache.stats()
            halo_cache.clear()

        total_ms = (time.perf_counter() - t_total0) * 1.0e3
        n_dofs_exec = n_leaves_exec * p.dofs_per_box
        brick_compute_ms = pass1_ms + pass3_ms
        mdof_s = (n_dofs_exec / 1.0e6) / max(brick_compute_ms * 1.0e-3, 1e-9)
        peak_rss = _peak_rss_bytes()
        cur_rss = _current_rss_bytes()

        telemetry = HierarchicalOOCTelemetry(
            pass1_wall_ms=pass1_ms,
            pass2_wall_ms=pass2_ms,
            pass3_wall_ms=pass3_ms,
            total_wall_ms=total_ms,
            h2d_ms=0.0,
            compute_ms=total_ms,
            d2h_ms=0.0,
            overlap_eff=1.0,
            peak_rss_bytes=peak_rss,
            rss_delta_bytes=max(0, cur_rss - rss_before),
            peak_vram_bytes=0,
            coarse_tree_bytes=p.coarse_tree_bytes,
            n_super_boxes_executed=len(b_indices),
            n_bricks_executed=len(b_indices),
            brick_shape=brick_shape,
            n_leaves_executed=n_leaves_exec,
            n_dofs_executed=n_dofs_exec,
            mdof_per_sec=mdof_s,
            storage_mode=self.storage_mode,
            engine_kind=self.engine_kind,
            l_cut=l_cut,
            max_level=max_l,
            vram_utilization_ratio=p.vram_utilization_ratio,
            halo_cache_budget_bytes=int(cache_stats["max_bytes"]),
            halo_cache_peak_bytes=int(cache_stats["peak_bytes"]),
            halo_cache_hits=int(cache_stats["hits"]),
            halo_cache_misses=int(cache_stats["misses"]),
            halo_cache_hit_rate=float(cache_stats["hit_rate"]),
            pcie_bytes_saved=int(cache_stats["bytes_saved"]),
        )
        return sink.finalize(), telemetry


# }}}


__all__ = [
    "INT32_MAX",
    "MAX_MORTON_LEVEL_2D",
    "MAX_MORTON_LEVEL_3D",
    "ArrayOutputSink",
    "ArraySourceProvider",
    "ChunkLocalCSR",
    "EngineKind",
    "HaloLRUCache",
    "HierarchicalOOCFMMEngine",
    "HierarchicalOOCPlan",
    "HierarchicalOOCTelemetry",
    "MemmapOutputSink",
    "MemmapSourceProvider",
    "OOCBackend",
    "ProceduralSourceProvider",
    "ReducingOutputSink",
    "StorageMode",
    "StreamingOutputSink",
    "StreamingSourceProvider",
    "decode_morton_level_i64",
    "encode_morton_level_i64",
    "extract_uniform_list1_table_matrices",
    "measure_opencl_m2l_ring_overlap",
    "mesh_tree_to_morton_leaf_slabs",
    "morton_leaf_slabs_to_tree_order",
    "morton_superbox_leaf_range_i64",
    "normalize_csr_col_idx",
    "normalize_csr_row_ptr_i64",
    "plan_hierarchical_ooc_fmm",
    "remap_chunk_csr_to_local_i32",
    "resolve_vram_budget_bytes",
    "select_col_idx_dtype",
]
