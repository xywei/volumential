# SPDX-License-Identifier: MIT
"""3-pass hierarchical OOC FMM planner, VRAM budget, HaloLRUCache."""

from __future__ import annotations

import contextlib
import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential._runtime.out_of_core import (
    INT32_MAX,
    TrackedDeviceAllocator,
    VRAMBudgetExceeded,
)
from volumential.fmm.ooc_far_field._morton import (
    MAX_MORTON_LEVEL_2D,
    MAX_MORTON_LEVEL_3D,
    StorageMode,
)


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
