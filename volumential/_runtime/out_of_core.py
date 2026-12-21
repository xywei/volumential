# SPDX-License-Identifier: MIT
"""Layer-0 out-of-core Morton subtree streaming engine.

Bridges ``loopty.out_of_core`` (3-queue triple-buffered ring engine) with
``volumential._runtime.traversal`` (``extract_subtree_halos`` and
``SubtreeHaloSpec``) so a single GPU can evaluate arbitrarily large
(``2B-4B+`` DOF) 2D/3D volume FMM problems under a strict ``max_vram_bytes``
budget while overlapping PCIe transfers with device compute:

    H2D (``q_h2d``)  ||  Compute (``q_compute``)  ||  D2H (``q_d2h``)

This module lives in Layer 0 (``volumential._runtime``) with zero top-level
imports of ``boxtree``, ``sumpy``, ``pytential``, ``dmk``, ``pde_conforming``,
or ``loopy``. When the installed ``loopty`` package provides
``loopty.out_of_core``, ``OutOfCoreSubtreeDriver`` delegates ring execution to
it; otherwise it falls back seamlessly to a built-in 3-queue PyOpenCL
event-chained triple-buffered ring (and deterministic host ring on CPU).
"""

from __future__ import annotations

import inspect
import math
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from volumential._runtime.traversal import (
    NativeTreeGeometry,
    SubtreeHaloSpec,
    TraversalPlan,
    build_traversal_plan,
    extract_subtree_halos,
)


HaloScope = Literal["list1", "list2", "list3", "list4", "all"]

_VALID_HALO_SCOPES = frozenset({"list1", "list2", "list3", "list4", "all"})
_PRECISION_TO_DTYPE: dict[int, np.dtype[Any]] = {
    2: np.dtype(np.float16),
    4: np.dtype(np.float32),
    8: np.dtype(np.float64),
}


def _require_int(val: Any, name: str, min_val: int = 1) -> int:
    """Validate that *val* is a non-bool integer ``>= min_val``."""
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be an integer >= {min_val}, got {val!r}")
    return val


# {{{ Exceptions, configuration, and synthetic scale-projection geometry


class VRAMBudgetExceededError(MemoryError, ValueError):
    """Raised when required ring + halo + operator VRAM exceeds the cap."""


VRAMBudgetExceeded = VRAMBudgetExceededError


@dataclass(frozen=True)
class SubtreeStreamConfig:
    """Configuration for out-of-core Morton subtree streaming.

    Attributes
    ----------
    max_vram_bytes:
        Strict device memory cap in bytes enforced across all active ring
        slots, halo staging buffers, and resident operator buffers.
    n_ring_slots:
        Number of ring slots (``2`` for double-buffered or ``3`` for
        triple-buffered ``H2D || Compute || D2H`` streaming).
    use_memmap:
        When ``True``, back automatically created output arrays with
        ``numpy.memmap`` files under ``memmap_dir`` so host RAM usage stays
        bounded alongside device VRAM.
    memmap_dir:
        Optional directory for ``numpy.memmap`` backing files. Defaults to
        the system temporary directory when ``use_memmap=True``.
    precision_bytes:
        Floating-point element size in bytes: ``8`` (FP64), ``4`` (FP32), or
        ``2`` (FP16).
    min_boxes_per_chunk:
        Minimum number of leaf boxes per Morton chunk (>= 1).
    """

    max_vram_bytes: int
    n_ring_slots: int = 3
    use_memmap: bool = False
    memmap_dir: str | Path | None = None
    precision_bytes: int = 8
    min_boxes_per_chunk: int = 1

    def __post_init__(self) -> None:
        _require_int(self.max_vram_bytes, "max_vram_bytes", 1)
        if self.n_ring_slots not in (2, 3):
            raise ValueError(
                f"n_ring_slots must be 2 or 3, got {self.n_ring_slots!r}"
            )
        if self.precision_bytes not in _PRECISION_TO_DTYPE:
            raise ValueError(
                f"precision_bytes must be 2, 4, or 8, got {self.precision_bytes!r}"
            )
        _require_int(self.min_boxes_per_chunk, "min_boxes_per_chunk", 1)
        if self.memmap_dir is not None and not isinstance(
            self.memmap_dir, str | Path
        ):
            raise TypeError(
                "memmap_dir must be a str, Path, or None, "
                f"got {type(self.memmap_dir).__name__}"
            )

    @property
    def dtype(self) -> np.dtype[Any]:
        """Return the NumPy floating-point dtype matching ``precision_bytes``."""
        return _PRECISION_TO_DTYPE[self.precision_bytes]


@dataclass(frozen=True)
class SyntheticTreeGeometry:
    """Lightweight analytic uniform tree descriptor for billion-DOF planning.

    Allows ``plan_subtree_stream`` to size chunks, thin Morton surface halos,
    and peak VRAM for multi-billion-DOF geometries (for example ``2**22``
    3D leaf boxes at ``8**3`` DOFs/box) without materializing ``O(N_boxes)``
    coordinate arrays in host RAM.
    """

    dim: int
    n_leaves: int
    n_levels: int | None = None
    n_boxes: int | None = None
    is_2to1_balanced: bool = True

    def __post_init__(self) -> None:
        if self.dim not in (2, 3):
            raise ValueError(f"unsupported dim={self.dim!r}; expected 2 or 3")
        _require_int(self.n_leaves, "n_leaves", 1)
        n_ch = 1 << self.dim
        if self.n_levels is None:
            depth = max(0, math.ceil(math.log(max(1, self.n_leaves), n_ch)))
            object.__setattr__(self, "n_levels", depth + 1)
        elif self.n_levels < 1:
            raise ValueError(f"n_levels must be >= 1, got {self.n_levels!r}")
        if self.n_boxes is None:
            object.__setattr__(
                self, "n_boxes", self.n_leaves + (self.n_leaves - 1) // (n_ch - 1)
            )
        elif self.n_boxes < self.n_leaves:
            raise ValueError(
                f"n_boxes ({self.n_boxes}) must be >= n_leaves ({self.n_leaves})"
            )


# }}}


# {{{ Chunk specifications, memory report, and chunk planning


@dataclass(frozen=True)
class StreamMemoryReport:
    """Memory footprint, halo overhead, and overlap projection for a plan."""

    n_chunks: int
    max_chunk_boxes: int
    max_halo_boxes: int
    peak_vram_bytes: int
    full_problem_bytes: int
    vram_reduction_ratio: float
    halo_overhead_ratio: float
    estimated_overlap_efficiency: float


@dataclass(frozen=True)
class SubtreeChunkSpec:
    """One disjoint Morton-ordered subtree chunk and its surface halo."""

    chunk_index: int
    start: int
    end: int
    box_start: int
    box_end: int
    owned_boxes: np.ndarray
    halo_boxes: np.ndarray
    halo_spec: SubtreeHaloSpec | None
    n_owned: int
    n_halo: int
    chunk_bytes: int
    halo_bytes: int


@dataclass(frozen=True)
class SubtreeChunkPlan:
    """Verified out-of-core Morton subtree chunking plan."""

    config: SubtreeStreamConfig
    chunks: tuple[SubtreeChunkSpec, ...]
    memory_report: StreamMemoryReport
    dofs_per_box: int
    operator_bytes: int
    halo_scope: HaloScope
    morton_leaf_order: np.ndarray | None
    traversal_plan: TraversalPlan | None
    n_input_fields: int = 1
    n_output_fields: int = 1
    is_synthetic: bool = False

    @property
    def n_chunks(self) -> int:
        """Return total number of disjoint Morton chunks in this plan."""
        return len(self.chunks)

    @property
    def active_ring_slots(self) -> int:
        """Return number of ring slots actually needed for this plan."""
        return min(self.config.n_ring_slots, max(1, len(self.chunks)))

    @property
    def halo_specs(self) -> tuple[SubtreeHaloSpec, ...]:
        """Return the underlying List 1-4 ``SubtreeHaloSpec`` tuple."""
        return tuple(
            ch.halo_spec for ch in self.chunks if ch.halo_spec is not None
        )


def _select_halo_array(spec: SubtreeHaloSpec, scope: HaloScope) -> np.ndarray:
    """Return the halo box ID array corresponding to ``scope``."""
    return getattr(spec, f"{scope}_halo_boxes")


def _estimate_overlap_efficiency(n_chunks: int, n_ring_slots: int) -> float:
    """Estimate steady-state pipeline overlap efficiency in ``[0.0, 1.0]``."""
    if n_chunks <= 1 or n_ring_slots <= 1:
        return 0.0
    factor = 1.0 if n_ring_slots >= 3 else 0.5
    return float(factor * (n_chunks - 1) / float(n_chunks))


def _morton_brick_sides(dim: int, count: int) -> tuple[int, ...]:
    """Return balanced power-of-two-like Morton brick side lengths for *count*."""
    if count <= 1:
        return (1,) * dim
    base, rem = divmod(max(1, (count - 1).bit_length()), dim)
    return tuple(1 << (base + (1 if axis < rem else 0)) for axis in range(dim))


def _analytic_morton_halo_boxes(
    dim: int, n_leaves: int, chunk_boxes: int, halo_scope: HaloScope
) -> int:
    """Upper bound on external Morton surface halo boxes for a uniform tree."""
    if chunk_boxes <= 0 or chunk_boxes >= n_leaves:
        return 0
    reach = 1 if halo_scope == "list1" else 3
    domain_side = max(1, round(n_leaves ** (1.0 / dim)))
    sides = _morton_brick_sides(dim, chunk_boxes)
    brick_vol = math.prod(sides)
    expanded_vol = math.prod(min(domain_side, s + 2 * reach) for s in sides)
    shell = max(0, expanded_vol - brick_vol)
    if brick_vol != chunk_boxes:
        shell = math.ceil(shell * 1.15)
    return min(n_leaves - chunk_boxes, shell)


def _leaf_chunks_to_box_ranges(
    leaf_positions: np.ndarray, n_boxes: int, boxes_per_chunk: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Map Morton leaf chunk ranges to disjoint full-box ranges."""
    n_leaves = int(leaf_positions.shape[0])
    leaf_ranges: list[tuple[int, int]] = []
    box_ranges: list[tuple[int, int]] = []
    cursor_box = 0
    for l0 in range(0, n_leaves, boxes_per_chunk):
        l1 = min(n_leaves, l0 + boxes_per_chunk)
        b1 = n_boxes if l1 == n_leaves else int(leaf_positions[l1])
        leaf_ranges.append((l0, l1))
        box_ranges.append((cursor_box, b1))
        cursor_box = b1
    return leaf_ranges, box_ranges


def _prepare_stream_budget(
    config: SubtreeStreamConfig,
    n_leaves: int,
    dofs_per_box: int,
    operator_bytes: int,
    n_input_fields: int,
    n_output_fields: int,
) -> tuple[int, int, int, int, int]:
    """Compute budget tuple ``(chunk_bpb, halo_bpb, full_bytes, usable, max_b)``."""
    bytes_per_box = dofs_per_box * config.precision_bytes
    chunk_bpb = (n_input_fields + n_output_fields) * bytes_per_box
    halo_bpb = n_input_fields * bytes_per_box
    full_problem_bytes = n_leaves * chunk_bpb
    usable_vram = config.max_vram_bytes - operator_bytes
    if usable_vram <= 0:
        raise VRAMBudgetExceeded(
            f"operator_bytes ({operator_bytes}) leaves no VRAM inside "
            f"max_vram_bytes ({config.max_vram_bytes})"
        )
    max_boxes_upper = min(
        n_leaves, (usable_vram // config.n_ring_slots) // chunk_bpb
    )
    if max_boxes_upper < config.min_boxes_per_chunk:
        raise VRAMBudgetExceeded(
            f"max_vram_bytes={config.max_vram_bytes} (operator={operator_bytes}, "
            f"n_ring_slots={config.n_ring_slots}) cannot fit even "
            f"min_boxes_per_chunk={config.min_boxes_per_chunk} boxes "
            f"({chunk_bpb} bytes/box)"
        )
    return chunk_bpb, halo_bpb, full_problem_bytes, usable_vram, max_boxes_upper


def _shrink_chunk_candidate(
    cand: int,
    req_bytes: int,
    operator_bytes: int,
    usable_vram: int,
    min_boxes: int,
    *,
    preserve_pow2: bool = False,
) -> int:
    """Step down chunk-size candidate after a budget miss."""
    scale = usable_vram / float(max(1, req_bytes - operator_bytes))
    next_cand = min(cand - 1, max(min_boxes, math.floor(cand * scale * 0.95)))
    if preserve_pow2 and cand > 1:
        pow2_between = 1 << ((cand - 1).bit_length() - 1)
        if next_cand < pow2_between < cand and pow2_between >= min_boxes:
            return pow2_between
    return next_cand


def _finalize_chunk_plan(
    config: SubtreeStreamConfig,
    chunks: list[SubtreeChunkSpec],
    *,
    n_leaves: int,
    max_chunk: int,
    max_halo: int,
    total_halo: int,
    chunk_bpb: int,
    halo_bpb: int,
    full_problem_bytes: int,
    dofs_per_box: int,
    operator_bytes: int,
    halo_scope: HaloScope,
    morton_leaf_order: np.ndarray | None,
    traversal_plan: TraversalPlan | None,
    n_input_fields: int,
    n_output_fields: int,
    is_synthetic: bool,
) -> SubtreeChunkPlan:
    """Assemble ``StreamMemoryReport`` and ``SubtreeChunkPlan`` with cap check."""
    n_chunks = len(chunks)
    active_slots = min(config.n_ring_slots, max(1, n_chunks))
    slot_bytes = max_chunk * chunk_bpb + max_halo * halo_bpb
    peak_vram = active_slots * slot_bytes + operator_bytes
    assert peak_vram <= config.max_vram_bytes
    est_overlap = _estimate_overlap_efficiency(n_chunks, config.n_ring_slots)
    report = StreamMemoryReport(
        n_chunks,
        max_chunk,
        max_halo,
        peak_vram,
        full_problem_bytes,
        float(full_problem_bytes) / float(max(1, peak_vram)),
        float(total_halo) / float(max(1, n_leaves)),
        est_overlap,
    )
    return SubtreeChunkPlan(
        config,
        tuple(chunks),
        report,
        dofs_per_box,
        operator_bytes,
        halo_scope,
        morton_leaf_order,
        traversal_plan,
        n_input_fields,
        n_output_fields,
        is_synthetic,
    )


def _plan_synthetic_stream(
    geom: SyntheticTreeGeometry,
    *,
    config: SubtreeStreamConfig,
    dofs_per_box: int,
    operator_bytes: int,
    n_input_fields: int,
    n_output_fields: int,
    halo_scope: HaloScope,
) -> SubtreeChunkPlan:
    """Analytically plan Morton chunks for a ``SyntheticTreeGeometry``."""
    n_leaves = geom.n_leaves
    chunk_bpb, halo_bpb, full_problem_bytes, usable_vram, max_boxes_upper = (
        _prepare_stream_budget(
            config,
            n_leaves,
            dofs_per_box,
            operator_bytes,
            n_input_fields,
            n_output_fields,
        )
    )
    if config.n_ring_slots * full_problem_bytes <= usable_vram:
        chosen_boxes = n_leaves
    else:
        pow2_cand = 1 << (max_boxes_upper.bit_length() - 1)
        cand = (
            pow2_cand
            if pow2_cand >= config.min_boxes_per_chunk
            else max_boxes_upper
        )
        chosen_boxes = -1
        while cand >= config.min_boxes_per_chunk:
            h_est = _analytic_morton_halo_boxes(geom.dim, n_leaves, cand, halo_scope)
            req = (
                config.n_ring_slots * (cand * chunk_bpb + h_est * halo_bpb)
                + operator_bytes
            )
            if req <= config.max_vram_bytes:
                chosen_boxes = cand
                break
            if cand == config.min_boxes_per_chunk:
                break
            cand = _shrink_chunk_candidate(
                cand, req, operator_bytes, usable_vram, config.min_boxes_per_chunk
            )
        if chosen_boxes < config.min_boxes_per_chunk:
            raise VRAMBudgetExceeded(
                f"max_vram_bytes={config.max_vram_bytes} cannot accommodate "
                f"min_boxes_per_chunk={config.min_boxes_per_chunk} plus "
                f"surface halo and operator_bytes={operator_bytes}"
            )

    empty_ids = np.empty(0, dtype=np.int32)
    chunks_list: list[SubtreeChunkSpec] = []
    total_halo = max_chunk = max_halo = 0
    n_chunks_est = math.ceil(n_leaves / chosen_boxes)
    for cid, start in enumerate(range(0, n_leaves, chosen_boxes)):
        end = min(n_leaves, start + chosen_boxes)
        owned_cnt = end - start
        halo_cnt = (
            0
            if n_chunks_est == 1
            else _analytic_morton_halo_boxes(
                geom.dim, n_leaves, owned_cnt, halo_scope
            )
        )
        max_chunk, max_halo = max(max_chunk, owned_cnt), max(max_halo, halo_cnt)
        total_halo += halo_cnt
        chunks_list.append(
            SubtreeChunkSpec(
                cid,
                start,
                end,
                start,
                end,
                empty_ids,
                empty_ids,
                None,
                owned_cnt,
                halo_cnt,
                owned_cnt * chunk_bpb,
                halo_cnt * halo_bpb,
            )
        )
    return _finalize_chunk_plan(
        config,
        chunks_list,
        n_leaves=n_leaves,
        max_chunk=max_chunk,
        max_halo=max_halo,
        total_halo=total_halo,
        chunk_bpb=chunk_bpb,
        halo_bpb=halo_bpb,
        full_problem_bytes=full_problem_bytes,
        dofs_per_box=dofs_per_box,
        operator_bytes=operator_bytes,
        halo_scope=halo_scope,
        morton_leaf_order=None,
        traversal_plan=None,
        n_input_fields=n_input_fields,
        n_output_fields=n_output_fields,
        is_synthetic=True,
    )


def plan_subtree_stream(
    geom: NativeTreeGeometry | SyntheticTreeGeometry,
    *,
    config: SubtreeStreamConfig,
    dofs_per_box: int,
    operator_bytes: int = 0,
    n_input_fields: int = 1,
    n_output_fields: int = 1,
    halo_scope: HaloScope = "list1",
    traversal_plan: TraversalPlan | None = None,
    queue: Any | None = None,
) -> SubtreeChunkPlan:
    """Partition leaf boxes in Morton order into VRAM-bounded streaming chunks.

    Enforces the strict memory cap

    .. code-block:: text

        n_ring_slots * (max_chunk_bytes + max_halo_bytes) + operator_bytes
            <= config.max_vram_bytes

    and extracts exact thin List 1-4 surface halos per chunk via
    ``extract_subtree_halos(geom, box_ranges, ...)`` for concrete
    ``NativeTreeGeometry`` inputs (or closed-form Morton brick halo bounds
    for ``SyntheticTreeGeometry``).
    """
    _require_int(dofs_per_box, "dofs_per_box", 1)
    _require_int(operator_bytes, "operator_bytes", 0)
    if n_input_fields < 1 or n_output_fields < 1:
        raise ValueError(
            "n_input_fields and n_output_fields must be >= 1, got "
            f"({n_input_fields!r}, {n_output_fields!r})"
        )
    if halo_scope not in _VALID_HALO_SCOPES:
        raise ValueError(
            f"unsupported halo_scope={halo_scope!r}; "
            f"expected one of {sorted(_VALID_HALO_SCOPES)}"
        )

    if isinstance(geom, SyntheticTreeGeometry):
        return _plan_synthetic_stream(
            geom, config=config, dofs_per_box=dofs_per_box,
            operator_bytes=operator_bytes, n_input_fields=n_input_fields,
            n_output_fields=n_output_fields, halo_scope=halo_scope,
        )

    active_plan = (
        build_traversal_plan(geom, mode="auto", queue=None)
        if traversal_plan is None
        else traversal_plan
    )
    morton_order = active_plan.morton_table.morton_order
    leaf_positions = np.flatnonzero(geom.is_leaf_mask[morton_order] == 1)
    morton_leaf_order = np.ascontiguousarray(
        morton_order[leaf_positions], dtype=np.int32
    )
    n_leaves = int(morton_leaf_order.shape[0])

    chunk_bpb, halo_bpb, full_problem_bytes, usable_vram, max_boxes_upper = (
        _prepare_stream_budget(
            config,
            n_leaves,
            dofs_per_box,
            operator_bytes,
            n_input_fields,
            n_output_fields,
        )
    )

    scopes = (
        ("list1", "list2", "list3", "list4")
        if halo_scope == "all"
        else (halo_scope,)
    )
    parts = [getattr(active_plan, f"query_{sc}_pairs")(queue=None) for sc in scopes]
    ts = [t for t, _ in parts if t.size > 0]
    ss = [s for _, s in parts if s.size > 0]
    scope_t = np.concatenate(ts) if ts else np.empty(0, dtype=np.int32)
    scope_s = np.concatenate(ss) if ss else np.empty(0, dtype=np.int32)
    n_boxes = geom.n_boxes

    def _exact_req_bytes(
        boxes_per_chunk: int,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int, int, int]:
        leaf_ranges, box_ranges = _leaf_chunks_to_box_ranges(
            leaf_positions, n_boxes, boxes_per_chunk
        )
        n_c = len(box_ranges)
        max_c = max(l1 - l0 for l0, l1 in leaf_ranges)
        max_h = 0
        if n_c > 1 and scope_t.size > 0:
            chunk_of_box = np.empty(n_boxes, dtype=np.int32)
            for cid, (b0, b1) in enumerate(box_ranges):
                chunk_of_box[morton_order[b0:b1]] = cid
            tc, sc = chunk_of_box[scope_t], chunk_of_box[scope_s]
            ext = tc != sc
            if np.any(ext):
                nb64 = np.int64(n_boxes)
                keys = tc[ext].astype(np.int64) * nb64 + scope_s[ext].astype(
                    np.int64
                )
                counts = np.bincount(np.unique(keys) // nb64, minlength=n_c)
                max_h = int(np.max(counts))
        req_bytes = (
            config.n_ring_slots * (max_c * chunk_bpb + max_h * halo_bpb)
            + operator_bytes
        )
        return leaf_ranges, box_ranges, max_c, max_h, req_bytes

    cand = max_boxes_upper
    chosen_meta = None
    while cand >= config.min_boxes_per_chunk:
        attempt = _exact_req_bytes(cand)
        if attempt[4] <= config.max_vram_bytes:
            chosen_meta = attempt
            break
        if cand == config.min_boxes_per_chunk:
            break
        cand = _shrink_chunk_candidate(
            cand, attempt[4], operator_bytes, usable_vram,
            config.min_boxes_per_chunk, preserve_pow2=True,
        )

    if chosen_meta is None:
        raise VRAMBudgetExceeded(
            f"max_vram_bytes={config.max_vram_bytes} cannot accommodate "
            f"min_boxes_per_chunk={config.min_boxes_per_chunk} plus "
            f"{halo_scope} surface halo and operator_bytes={operator_bytes}"
        )

    leaf_ranges, box_ranges, _, _, _ = chosen_meta
    halo_specs = extract_subtree_halos(
        geom, box_ranges, plan=active_plan, ordering="morton", queue=None
    )
    max_chunk = max(int(s.owned_leaves.shape[0]) for s in halo_specs)
    max_halo = max(
        int(_select_halo_array(s, halo_scope).shape[0]) for s in halo_specs
    )

    chunks_list: list[SubtreeChunkSpec] = []
    total_halo = 0
    for cid, ((l0, l1), (b0, b1), h_spec) in enumerate(
        zip(leaf_ranges, box_ranges, halo_specs, strict=True)
    ):
        owned_ids = np.ascontiguousarray(morton_leaf_order[l0:l1], dtype=np.int32)
        halo_ids = np.ascontiguousarray(
            _select_halo_array(h_spec, halo_scope), dtype=np.int32
        )
        n_owned, n_halo = int(owned_ids.shape[0]), int(halo_ids.shape[0])
        total_halo += n_halo
        chunks_list.append(
            SubtreeChunkSpec(
                cid, l0, l1, b0, b1, owned_ids, halo_ids, h_spec,
                n_owned, n_halo, n_owned * chunk_bpb, n_halo * halo_bpb,
            )
        )

    return _finalize_chunk_plan(
        config,
        chunks_list,
        n_leaves=n_leaves,
        max_chunk=max_chunk,
        max_halo=max_halo,
        total_halo=total_halo,
        chunk_bpb=chunk_bpb,
        halo_bpb=halo_bpb,
        full_problem_bytes=full_problem_bytes,
        dofs_per_box=dofs_per_box,
        operator_bytes=operator_bytes,
        halo_scope=halo_scope,
        morton_leaf_order=morton_leaf_order,
        traversal_plan=active_plan,
        n_input_fields=n_input_fields,
        n_output_fields=n_output_fields,
        is_synthetic=False,
    )


# }}}


# {{{ Tracked VRAM buffer allocator, ring slots, and telemetry


class TrackedDeviceAllocator:
    """Tracked buffer allocator enforcing a strict ``max_vram_bytes`` ceiling.

    Every ring-slot device (or host-ring) allocation passes through this
    allocator, guaranteeing dynamically that
    ``peak_allocated_bytes <= max_vram_bytes`` before any memory is requested.
    """

    def __init__(
        self,
        max_vram_bytes: int,
        *,
        operator_bytes: int = 0,
    ) -> None:
        _require_int(max_vram_bytes, "max_vram_bytes", 1)
        _require_int(operator_bytes, "operator_bytes", 0)
        if operator_bytes > max_vram_bytes:
            raise VRAMBudgetExceeded(
                f"operator_bytes ({operator_bytes}) exceeds "
                f"max_vram_bytes ({max_vram_bytes})"
            )
        self._max_vram_bytes = int(max_vram_bytes)
        self._operator_bytes = int(operator_bytes)
        self._current_bytes = int(operator_bytes)
        self._peak_bytes = int(operator_bytes)
        self._n_allocations = 0

    @property
    def max_vram_bytes(self) -> int:
        """Return configured strict VRAM ceiling in bytes."""
        return self._max_vram_bytes

    @property
    def operator_bytes(self) -> int:
        """Return fixed resident operator memory in bytes."""
        return self._operator_bytes

    @property
    def current_bytes(self) -> int:
        """Return currently allocated device bytes including operator memory."""
        return self._current_bytes

    @property
    def peak_bytes(self) -> int:
        """Return peak allocated device bytes including operator memory."""
        return self._peak_bytes

    @property
    def n_allocations(self) -> int:
        """Return total number of buffer allocations performed."""
        return self._n_allocations

    def _reserve(self, logical_nbytes: int) -> None:
        if logical_nbytes < 0:
            raise ValueError(f"logical_nbytes must be >= 0, got {logical_nbytes}")
        projected = self._current_bytes + logical_nbytes
        if projected > self._max_vram_bytes:
            raise VRAMBudgetExceeded(
                f"tracked allocation of {logical_nbytes} bytes would reach "
                f"{projected} bytes, exceeding max_vram_bytes="
                f"{self._max_vram_bytes}"
            )
        self._current_bytes = projected
        self._peak_bytes = max(self._peak_bytes, projected)
        self._n_allocations += 1

    def allocate_opencl_buffer(
        self,
        context: Any,
        logical_nbytes: int,
        flags: int,
    ) -> Any:
        """Allocate a tracked ``pyopencl.Buffer`` enforcing ``max_vram_bytes``."""
        import pyopencl as cl

        self._reserve(logical_nbytes)
        if logical_nbytes == 0:
            return None
        return cl.Buffer(context, flags, size=int(logical_nbytes))

    def allocate_host_slot(self, logical_nbytes: int) -> np.ndarray:
        """Allocate a tracked host ring slot buffer enforcing ``max_vram_bytes``."""
        self._reserve(logical_nbytes)
        return np.empty(int(logical_nbytes), dtype=np.uint8)

    def release(self, logical_nbytes: int) -> None:
        """Release ``logical_nbytes`` back to the tracked budget."""
        self._current_bytes = max(
            self._operator_bytes, self._current_bytes - int(logical_nbytes)
        )


@dataclass
class RingSlot:
    """One reusable slot in the fixed-VRAM 2- or 3-slot streaming ring."""

    slot_id: int
    src_buf: Any
    halo_buf: Any
    out_buf: Any
    src_nbytes: int
    halo_nbytes: int
    out_nbytes: int
    h2d_events: list[Any] = field(default_factory=list)
    compute_event: Any = None
    d2h_event: Any = None
    in_flight_host_refs: list[Any] = field(default_factory=list)
    pending_commit: tuple[np.ndarray, np.ndarray | slice] | None = None


@dataclass(frozen=True)
class StreamRunStats:
    """Runtime execution and latency-hiding telemetry from a streaming run."""

    n_chunks: int
    n_ring_slots_used: int
    total_h2d_bytes: int
    total_d2h_bytes: int
    peak_allocated_device_bytes: int
    max_vram_bytes: int
    wall_ms: float
    h2d_ms: float
    compute_ms: float
    d2h_ms: float
    achieved_effective_gbs: float
    overlap_efficiency: float
    backend: Literal["opencl", "cpu"]
    used_loopty_ooc: bool
    device_profiling_used: bool
    memmap_used: bool


def _compute_runtime_overlap(
    wall_ms: float,
    h2d_ms: float,
    compute_ms: float,
    d2h_ms: float,
    n_ring_slots: int,
) -> float:
    """Compute achieved overlap efficiency in ``[0.0, 1.0]``."""
    if wall_ms <= 0.0 or n_ring_slots <= 1:
        return 0.0
    serial_ms = h2d_ms + compute_ms + d2h_ms
    ideal_ms = max(h2d_ms, compute_ms, d2h_ms)
    hideable_ms = serial_ms - ideal_ms
    if hideable_ms <= 0.0:
        return 0.0
    hidden_ms = max(0.0, serial_ms - wall_ms)
    return min(1.0, hidden_ms / hideable_ms)


def _compute_effective_gbs(
    total_h2d_bytes: int, total_d2h_bytes: int, wall_ms: float
) -> float:
    """Return achieved aggregate H2D + D2H throughput in SI GB/s."""
    total_bytes = total_h2d_bytes + total_d2h_bytes
    if wall_ms <= 0.0 or total_bytes <= 0:
        return 0.0
    return float(total_bytes) / (wall_ms * 1.0e6)


def _event_elapsed_ms(ev: Any) -> float | None:
    """Read elapsed device milliseconds from an OpenCL event when available."""
    if ev is None:
        return None
    try:
        prof = ev.profile
        start = int(prof.start)
        end = int(prof.end)
        if end >= start:
            return float(end - start) * 1.0e-6
    except Exception:
        return None
    return None


def _try_import_loopty_ooc() -> Any | None:
    """Lazily import ``loopty.out_of_core`` when available, else ``None``."""
    try:
        import loopty.out_of_core as loopty_ooc
    except ImportError:
        return None
    if not (
        hasattr(loopty_ooc, "OutOfCoreStream")
        and hasattr(loopty_ooc, "ChunkSpec")
    ):
        return None
    return loopty_ooc


# }}}


# {{{ Host indexing, memmap helpers, and OutOfCoreSubtreeDriver


def _box_ids_to_array_selector(
    box_ids: np.ndarray,
    box_to_row: np.ndarray | None,
) -> np.ndarray | slice:
    """Map global box IDs to a contiguous slice (when possible) or intp array."""
    if box_ids.size == 0:
        return np.empty(0, dtype=np.intp)
    rows = (
        box_ids.astype(np.intp, copy=False)
        if box_to_row is None
        else box_to_row[box_ids].astype(np.intp, copy=False)
    )
    if rows.size == 1:
        r0 = int(rows[0])
        return slice(r0, r0 + 1)
    r0 = int(rows[0])
    r_last = int(rows[-1])
    if r_last - r0 + 1 == rows.size and np.array_equal(
        rows, np.arange(r0, r_last + 1, dtype=np.intp)
    ):
        return slice(r0, r_last + 1)
    return np.ascontiguousarray(rows, dtype=np.intp)


def _gather_host_contiguous(
    arr: np.ndarray, selector: np.ndarray | slice
) -> np.ndarray:
    """Read ``arr[selector]`` as a C-contiguous ndarray without copying whole arr."""
    if isinstance(selector, slice):
        view = arr[selector]
        return view if view.flags.c_contiguous else np.ascontiguousarray(view)
    if selector.size == 0:
        return np.empty((0, *arr.shape[1:]), dtype=arr.dtype)
    return np.ascontiguousarray(arr[selector])


def _allocate_output_array(
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
    config: SubtreeStreamConfig,
) -> tuple[np.ndarray, bool]:
    """Allocate host output array (``np.memmap`` when ``config.use_memmap``)."""
    if config.use_memmap:
        base_dir = (
            Path(config.memmap_dir)
            if config.memmap_dir is not None
            else Path(tempfile.gettempdir())
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        mm_path = base_dir / f"volumential_ooc_out_{uuid.uuid4().hex}.dat"
        mm = np.memmap(mm_path, dtype=dtype, mode="w+", shape=shape)
        mm[...] = 0
        mm.flush()
        return mm, True
    return np.zeros(shape, dtype=dtype), False


def _commit_to_output(
    out_arr: np.ndarray, selector: np.ndarray | slice, arr: np.ndarray
) -> None:
    """Write chunk output *arr* into *out_arr[selector]*."""
    if isinstance(selector, slice):
        np.copyto(out_arr[selector], arr)
    else:
        out_arr[selector] = arr


def _make_run_stats(
    *,
    n_chunks: int,
    active_slots: int,
    total_h2d: int,
    total_d2h: int,
    peak_bytes: int,
    max_vram_bytes: int,
    wall_ms: float,
    h2d_ms: float,
    compute_ms: float,
    d2h_ms: float,
    backend: Literal["opencl", "cpu"],
    used_loopty_ooc: bool,
    device_profiling_used: bool,
    memmap_used: bool,
    achieved_effective_gbs: float | None = None,
    overlap_efficiency: float | None = None,
) -> StreamRunStats:
    """Build ``StreamRunStats`` with derived bandwidth & overlap metrics."""
    return StreamRunStats(
        n_chunks=n_chunks,
        n_ring_slots_used=active_slots,
        total_h2d_bytes=total_h2d,
        total_d2h_bytes=total_d2h,
        peak_allocated_device_bytes=peak_bytes,
        max_vram_bytes=max_vram_bytes,
        wall_ms=wall_ms,
        h2d_ms=h2d_ms,
        compute_ms=compute_ms,
        d2h_ms=d2h_ms,
        achieved_effective_gbs=(
            _compute_effective_gbs(total_h2d, total_d2h, wall_ms)
            if achieved_effective_gbs is None
            else achieved_effective_gbs
        ),
        overlap_efficiency=(
            _compute_runtime_overlap(
                wall_ms, h2d_ms, compute_ms, d2h_ms, active_slots
            )
            if overlap_efficiency is None
            else overlap_efficiency
        ),
        backend=backend,
        used_loopty_ooc=used_loopty_ooc,
        device_profiling_used=device_profiling_used,
        memmap_used=memmap_used,
    )


def _allocate_ring_slots(
    plan: SubtreeChunkPlan,
    *,
    context: Any | None = None,
) -> tuple[TrackedDeviceAllocator, list[RingSlot], int]:
    """Allocate host or OpenCL ring slots under ``TrackedDeviceAllocator``."""
    config = plan.config
    bpb = plan.dofs_per_box * config.precision_bytes
    max_src = plan.memory_report.max_chunk_boxes * bpb
    max_halo = plan.memory_report.max_halo_boxes * bpb
    allocator = TrackedDeviceAllocator(
        config.max_vram_bytes, operator_bytes=plan.operator_bytes
    )
    if context is not None:
        import pyopencl as cl

        ro, rw = cl.mem_flags.READ_ONLY, cl.mem_flags.READ_WRITE

        def _alloc(n: int, write: bool = False) -> Any:
            return allocator.allocate_opencl_buffer(context, n, rw if write else ro)
    else:
        def _alloc(n: int, write: bool = False) -> Any:
            return allocator.allocate_host_slot(n)

    slots = [
        RingSlot(
            slot_id=s,
            src_buf=_alloc(max_src),
            halo_buf=_alloc(max_halo),
            out_buf=_alloc(max_src, True),
            src_nbytes=max_src,
            halo_nbytes=max_halo,
            out_nbytes=max_src,
        )
        for s in range(plan.active_ring_slots)
    ]
    return allocator, slots, bpb


class _LooptyRunnerAdapter:
    """Adapter exposing ``eval_chunk`` through ``loopty.out_of_core`` hooks."""

    def __init__(self, eval_chunk: Callable[..., Any], *, is_opencl: bool) -> None:
        self._eval_chunk = eval_chunk
        self.target = "opencl" if is_opencl else "cpu"

    def launch(
        self,
        queue: Any,
        *,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        chunk_spec: SubtreeChunkSpec,
        wait_for: Any = None,
    ) -> Any:
        """Launch ``eval_chunk`` on OpenCL ``queue`` and return an OpenCL event."""
        import pyopencl as cl

        ev = self._eval_chunk(
            chunk_spec, src_dev, halo_src_dev, out_dev, queue, wait_for
        )
        return (
            ev
            if ev is not None
            else cl.enqueue_marker(queue, wait_for=wait_for or None)
        )

    def __call__(
        self,
        *,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        chunk_spec: SubtreeChunkSpec,
    ) -> None:
        """Invoke ``eval_chunk`` on the deterministic CPU/NumPy backend."""
        self._eval_chunk(chunk_spec, src_dev, halo_src_dev, out_dev, None, None)


class OutOfCoreSubtreeDriver:
    """Triple-buffered out-of-core Morton subtree streaming executor.

    Executes any chunk-local operator callable

    .. code-block:: python

        eval_chunk(chunk_spec, src_dev, halo_src_dev, out_dev, queue, wait_for)

    across all disjoint Morton chunks in ``plan`` while enforcing
    ``peak_allocated_device_bytes <= plan.config.max_vram_bytes``.

    When ``loopty.out_of_core`` is available and ``prefer_loopty_ooc=True``,
    delegates the 3-queue ring to ``loopty.out_of_core.OutOfCoreStream``.
    Otherwise runs a built-in 3-queue (``q_h2d``, ``q_compute``, ``q_d2h``)
    PyOpenCL event-chained triple-buffered ring (or host-ring executor on CPU).
    """

    def __init__(
        self,
        plan: SubtreeChunkPlan,
        *,
        queue: Any | None = None,
        h2d_queue: Any | None = None,
        d2h_queue: Any | None = None,
        profile: bool = False,
        prefer_loopty_ooc: bool = True,
    ) -> None:
        if plan.is_synthetic:
            raise ValueError(
                "OutOfCoreSubtreeDriver requires a concrete NativeTreeGeometry "
                "plan, not a SyntheticTreeGeometry projection plan"
            )
        self.plan = plan
        self.profile = bool(profile)
        self.prefer_loopty_ooc = bool(prefer_loopty_ooc)
        self._compute_queue = self._h2d_queue = self._d2h_queue = None
        self._context = self._device = None
        self._last_stats: StreamRunStats | None = None
        self._allocator = TrackedDeviceAllocator(
            plan.config.max_vram_bytes, operator_bytes=plan.operator_bytes
        )

        if queue is not None:
            import pyopencl as cl

            props = (
                cl.command_queue_properties.PROFILING_ENABLE if self.profile else 0
            )
            if hasattr(queue, "context") and hasattr(queue, "device"):
                self._compute_queue = queue
                self._context, self._device = queue.context, queue.device
            elif hasattr(queue, "devices"):
                self._context, self._device = queue, queue.devices[0]
                self._compute_queue = cl.CommandQueue(
                    self._context, device=self._device, properties=props
                )
            else:
                raise TypeError(
                    "queue must be a pyopencl.CommandQueue, pyopencl.Context, "
                    f"or None, got {type(queue).__name__}"
                )

            def _make_aux(q_arg: Any, label: str) -> Any:
                if q_arg is not None:
                    if getattr(q_arg, "context", None) != self._context:
                        raise TypeError(
                            f"{label} must share the same OpenCL context as queue"
                        )
                    return q_arg
                return cl.CommandQueue(
                    self._context, device=self._device, properties=props
                )

            self._h2d_queue = _make_aux(h2d_queue, "h2d_queue")
            self._d2h_queue = _make_aux(d2h_queue, "d2h_queue")

    @property
    def backend(self) -> Literal["opencl", "cpu"]:
        """Return ``'opencl'`` when a queue/context was provided, else ``'cpu'``."""
        return "opencl" if self._compute_queue is not None else "cpu"

    @property
    def compute_queue(self) -> Any:
        """Return the compute OpenCL command queue (or ``None`` on CPU)."""
        return self._compute_queue

    @property
    def h2d_queue(self) -> Any:
        """Return the H2D transfer OpenCL command queue (or ``None`` on CPU)."""
        return self._h2d_queue

    @property
    def d2h_queue(self) -> Any:
        """Return the D2H transfer OpenCL command queue (or ``None`` on CPU)."""
        return self._d2h_queue

    @property
    def allocator(self) -> TrackedDeviceAllocator:
        """Return the tracked VRAM allocator for this driver."""
        return self._allocator

    @property
    def last_stats(self) -> StreamRunStats | None:
        """Return runtime statistics from the most recent ``execute`` call."""
        return self._last_stats

    def _resolve_array_layout(
        self, src_values: np.ndarray, out_values: np.ndarray | None
    ) -> tuple[np.ndarray | None, tuple[int, ...], np.ndarray, bool]:
        """Validate host arrays and resolve box-ID -> row mapping."""
        if src_values.ndim < 1:
            raise ValueError(
                f"src_values must be at least 1D, got shape {src_values.shape!r}"
            )
        config = self.plan.config
        if src_values.dtype.itemsize != config.precision_bytes:
            raise ValueError(
                f"src_values dtype {src_values.dtype} "
                f"(itemsize={src_values.dtype.itemsize}) "
                f"does not match config.precision_bytes={config.precision_bytes}"
            )
        dof_shape = tuple(int(d) for d in src_values.shape[1:])
        actual_dofs = math.prod(dof_shape) if dof_shape else 1
        if actual_dofs != self.plan.dofs_per_box:
            raise ValueError(
                f"src_values trailing DOF count ({actual_dofs}) does not match "
                f"plan.dofs_per_box ({self.plan.dofs_per_box})"
            )

        assert self.plan.traversal_plan is not None
        geom = self.plan.traversal_plan.geometry
        n_rows = int(src_values.shape[0])
        if n_rows == geom.n_boxes:
            box_to_row: np.ndarray | None = None
        elif n_rows == geom.n_leaves:
            assert geom.leaf_box_ids is not None
            box_to_row = np.full(geom.n_boxes, -1, dtype=np.intp)
            box_to_row[geom.leaf_box_ids] = np.arange(geom.n_leaves, dtype=np.intp)
        else:
            raise ValueError(
                f"src_values axis-0 length ({n_rows}) must match "
                f"geom.n_leaves ({geom.n_leaves}) or geom.n_boxes ({geom.n_boxes})"
            )

        memmap_used = isinstance(src_values, np.memmap)
        if out_values is None:
            out_arr, created_mm = _allocate_output_array(
                src_values.shape, src_values.dtype, config
            )
            memmap_used = memmap_used or created_mm
        else:
            if out_values.shape != src_values.shape:
                raise ValueError(
                    f"out_values shape {out_values.shape!r} does not match "
                    f"src_values shape {src_values.shape!r}"
                )
            if out_values.dtype != src_values.dtype:
                raise ValueError(
                    f"out_values dtype {out_values.dtype} does not match "
                    f"src_values dtype {src_values.dtype}"
                )
            out_arr = out_values
            memmap_used = memmap_used or isinstance(out_values, np.memmap)
        return box_to_row, dof_shape, out_arr, memmap_used

    def _verify_disjoint_coverage(
        self, selectors: list[np.ndarray | slice], n_rows: int
    ) -> None:
        """Verify chunk output selectors are pairwise disjoint with no overlaps."""
        seen = np.zeros(n_rows, dtype=np.int8)
        for ch, sel in zip(self.plan.chunks, selectors, strict=True):
            if np.any(seen[sel] != 0):
                raise ValueError(
                    f"overlapping output write range in chunk {ch.chunk_index}"
                )
            seen[sel] = 1

    def _run_via_loopty_ooc(
        self,
        loopty_ooc: Any,
        src_values: np.ndarray,
        out_arr: np.ndarray,
        eval_chunk: Callable[..., Any],
        owned_selectors: list[np.ndarray | slice],
        halo_selectors: list[np.ndarray | slice],
        dof_shape: tuple[int, ...],
        zero_outputs: bool,
        wait_for: Sequence[Any] | None,
        memmap_used: bool,
    ) -> StreamRunStats:
        """Execute streaming via ``loopty.out_of_core.OutOfCoreStream``."""
        config = self.plan.config
        active_slots = self.plan.active_ring_slots
        chunk_specs = [
            loopty_ooc.ChunkSpec(
                chunk_id=ch.chunk_index, write_start=ch.start, write_end=ch.end
            )
            for ch in self.plan.chunks
        ]
        total_leaves = sum(ch.n_owned for ch in self.plan.chunks)
        partition = loopty_ooc.ChunkPartition(
            chunks=tuple(chunk_specs),
            total_size=total_leaves,
            fact=loopty_ooc.verify_partition(
                chunk_specs, total_leaves, owner="volumential_ooc"
            ),
        )
        stream = loopty_ooc.OutOfCoreStream(
            _LooptyRunnerAdapter(eval_chunk, is_opencl=(self.backend == "opencl")),
            backend=self.backend,
            queue=self._compute_queue,
            h2d_queue=self._h2d_queue,
            d2h_queue=self._d2h_queue,
            ring_depth=active_slots,
            max_vram_bytes=config.max_vram_bytes - self.plan.operator_bytes,
            profile=self.profile,
        )

        def _load_inputs(l_chunk: Any) -> dict[str, np.ndarray]:
            cid = int(l_chunk.chunk_id)
            return {
                "src_dev": _gather_host_contiguous(src_values, owned_selectors[cid]),
                "halo_src_dev": _gather_host_contiguous(
                    src_values, halo_selectors[cid]
                ),
            }

        def _commit_output(l_chunk: Any, host_map: dict[str, np.ndarray]) -> None:
            _commit_to_output(
                out_arr, owned_selectors[int(l_chunk.chunk_id)], host_map["out_dev"]
            )

        try:
            looc_stats = stream.run(
                partition,
                inputs=_load_inputs,
                output_specs={"out_dev": (dof_shape, src_values.dtype)},
                output_sink=_commit_output,
                step_kwargs=[{"chunk_spec": ch} for ch in self.plan.chunks],
                zero_outputs=zero_outputs,
                wait_for=wait_for or (),
            )
        except loopty_ooc.VRAMBudgetExceeded as exc:
            raise VRAMBudgetExceeded(str(exc)) from exc
        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        peak_total = int(looc_stats.peak_vram_bytes) + self.plan.operator_bytes
        if peak_total > config.max_vram_bytes:
            raise VRAMBudgetExceeded(
                f"loopty.out_of_core peak VRAM ({peak_total} B) exceeded "
                f"max_vram_bytes ({config.max_vram_bytes} B)"
            )
        return _make_run_stats(
            n_chunks=int(looc_stats.n_chunks),
            active_slots=active_slots,
            total_h2d=int(looc_stats.total_h2d_bytes),
            total_d2h=int(looc_stats.total_d2h_bytes),
            peak_bytes=peak_total,
            max_vram_bytes=config.max_vram_bytes,
            wall_ms=float(looc_stats.wall_ms),
            h2d_ms=float(looc_stats.h2d_ms),
            compute_ms=float(looc_stats.compute_ms),
            d2h_ms=float(looc_stats.d2h_ms),
            achieved_effective_gbs=float(looc_stats.achieved_effective_gbs),
            overlap_efficiency=float(looc_stats.overlap_efficiency),
            backend=self.backend,
            used_loopty_ooc=True,
            device_profiling_used=bool(self.profile and self.backend == "opencl"),
            memmap_used=memmap_used,
        )

    def _run_builtin_cpu(
        self,
        src_values: np.ndarray,
        out_arr: np.ndarray,
        eval_chunk: Callable[..., Any],
        owned_selectors: list[np.ndarray | slice],
        halo_selectors: list[np.ndarray | slice],
        dof_shape: tuple[int, ...],
        zero_outputs: bool,
        memmap_used: bool,
    ) -> StreamRunStats:
        """Run deterministic fixed-ring out-of-core streaming on CPU/NumPy."""
        plan = self.plan
        active_slots = plan.active_ring_slots
        allocator, slots, bytes_per_box = _allocate_ring_slots(plan, context=None)
        self._allocator = allocator

        total_h2d = total_d2h = 0
        h2d_ms = compute_ms = d2h_ms = 0.0
        t_wall_start = time.perf_counter()

        for c_idx, ch in enumerate(plan.chunks):
            slot = slots[c_idx % active_slots]

            t0 = time.perf_counter()
            dt = src_values.dtype
            host_src = _gather_host_contiguous(src_values, owned_selectors[c_idx])
            host_halo = _gather_host_contiguous(src_values, halo_selectors[c_idx])
            src_view = (
                slot.src_buf[: host_src.nbytes].view(dt).reshape(host_src.shape)
            )
            if host_src.nbytes > 0:
                np.copyto(src_view, host_src)
                total_h2d += host_src.nbytes
            if host_halo.nbytes > 0:
                halo_view = (
                    slot.halo_buf[: host_halo.nbytes]
                    .view(dt)
                    .reshape(host_halo.shape)
                )
                np.copyto(halo_view, host_halo)
                total_h2d += host_halo.nbytes
            else:
                halo_view = np.empty((0, *dof_shape), dtype=dt)
            h2d_ms += (time.perf_counter() - t0) * 1.0e3

            t1 = time.perf_counter()
            out_nbytes = ch.n_owned * bytes_per_box
            out_view = (
                slot.out_buf[:out_nbytes].view(dt).reshape((ch.n_owned, *dof_shape))
            )
            if zero_outputs and out_nbytes > 0:
                out_view.fill(0)
            eval_chunk(ch, src_view, halo_view, out_view, None, None)
            compute_ms += (time.perf_counter() - t1) * 1.0e3

            t2 = time.perf_counter()
            _commit_to_output(out_arr, owned_selectors[c_idx], out_view)
            total_d2h += out_nbytes
            d2h_ms += (time.perf_counter() - t2) * 1.0e3

        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        return _make_run_stats(
            n_chunks=plan.n_chunks,
            active_slots=active_slots,
            total_h2d=total_h2d,
            total_d2h=total_d2h,
            peak_bytes=allocator.peak_bytes,
            max_vram_bytes=plan.config.max_vram_bytes,
            wall_ms=(time.perf_counter() - t_wall_start) * 1.0e3,
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            backend="cpu",
            used_loopty_ooc=False,
            device_profiling_used=False,
            memmap_used=memmap_used,
        )

    def _run_builtin_opencl(
        self,
        src_values: np.ndarray,
        out_arr: np.ndarray,
        eval_chunk: Callable[..., Any],
        owned_selectors: list[np.ndarray | slice],
        halo_selectors: list[np.ndarray | slice],
        dof_shape: tuple[int, ...],
        zero_outputs: bool,
        wait_for: Sequence[Any] | None,
        memmap_used: bool,
    ) -> StreamRunStats:
        """Run built-in 3-queue PyOpenCL event-chained triple-buffered ring."""
        import pyopencl as cl
        import pyopencl.array as cla

        plan = self.plan
        active_slots = plan.active_ring_slots
        allocator, slots, bytes_per_box = _allocate_ring_slots(
            plan, context=self._context
        )
        self._allocator = allocator

        init_wait = [ev for ev in (wait_for or ()) if ev is not None]
        all_h2d_evs: list[Any] = []
        all_compute_evs: list[Any] = []
        all_d2h_evs: list[Any] = []
        total_h2d = total_d2h = 0
        host_h2d_ms = host_compute_ms = host_d2h_ms = 0.0
        prev_compute_ev: Any = None

        def _retire_slot(slot: RingSlot) -> None:
            evs = (*slot.h2d_events, slot.compute_event, slot.d2h_event)
            pending_evs = [ev for ev in evs if ev is not None]
            if pending_evs:
                cl.wait_for_events(pending_evs)
            if slot.pending_commit is not None:
                stage_arr, dst_sel = slot.pending_commit
                _commit_to_output(out_arr, dst_sel, stage_arr)
                slot.pending_commit = None
            slot.in_flight_host_refs.clear()
            slot.h2d_events.clear()

        t_wall_start = time.perf_counter()

        for c_idx, ch in enumerate(plan.chunks):
            slot = slots[c_idx % active_slots]
            if c_idx >= active_slots:
                _retire_slot(slot)

            # Stage 1: Async H2D on q_h2d
            t_h0 = time.perf_counter()
            host_src = _gather_host_contiguous(src_values, owned_selectors[c_idx])
            host_halo = _gather_host_contiguous(src_values, halo_selectors[c_idx])
            h2d_wait = (
                [slot.d2h_event] if slot.d2h_event is not None
                else (list(init_wait) if c_idx == 0 and init_wait else [])
            )
            step_h2d_evs: list[Any] = []
            for host_buf, dev_buf in (
                (host_src, slot.src_buf),
                (host_halo, slot.halo_buf),
            ):
                if host_buf.nbytes > 0:
                    ev = cl.enqueue_copy(
                        self._h2d_queue, dev_buf, host_buf.ravel(),
                        is_blocking=False, wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    slot.in_flight_host_refs.append(host_buf)
                    total_h2d += host_buf.nbytes
            if step_h2d_evs:
                self._h2d_queue.flush()
            slot.h2d_events = step_h2d_evs
            host_h2d_ms += (time.perf_counter() - t_h0) * 1.0e3

            # Stage 2: Async Compute on q_compute waiting on ev_h2d
            t_c0 = time.perf_counter()
            compute_wait: list[Any] = list(step_h2d_evs)
            if prev_compute_ev is not None:
                compute_wait.append(prev_compute_ev)
            if slot.d2h_event is not None:
                compute_wait.append(slot.d2h_event)
            elif c_idx == 0 and init_wait and not step_h2d_evs:
                compute_wait.extend(init_wait)

            out_shape = (ch.n_owned, *dof_shape)
            out_nbytes = ch.n_owned * bytes_per_box
            src_dev = cla.Array(
                self._compute_queue, host_src.shape, src_values.dtype,
                data=slot.src_buf if host_src.nbytes > 0 else None,
            )
            halo_dev = cla.Array(
                self._compute_queue, host_halo.shape, src_values.dtype,
                data=slot.halo_buf if host_halo.nbytes > 0 else None,
            )
            out_dev = cla.Array(
                self._compute_queue, out_shape, src_values.dtype,
                data=slot.out_buf if out_nbytes > 0 else None,
            )
            if zero_outputs and out_nbytes > 0:
                compute_wait = [
                    cl.enqueue_fill_buffer(
                        self._compute_queue, slot.out_buf, np.uint8(0),
                        0, out_nbytes, wait_for=compute_wait or None,
                    )
                ]
            ev_compute = eval_chunk(
                ch, src_dev, halo_dev, out_dev, self._compute_queue, compute_wait
            )
            if ev_compute is None:
                ev_compute = cl.enqueue_marker(
                    self._compute_queue, wait_for=compute_wait or None
                )
            self._compute_queue.flush()
            slot.compute_event = prev_compute_ev = ev_compute
            all_compute_evs.append(ev_compute)
            host_compute_ms += (time.perf_counter() - t_c0) * 1.0e3

            # Stage 3: Async D2H on q_d2h waiting on ev_compute
            t_d0 = time.perf_counter()
            dst_sel = owned_selectors[c_idx]
            direct_dma = (
                isinstance(dst_sel, slice)
                and isinstance(out_arr, np.ndarray)
                and not isinstance(out_arr, np.memmap)
                and out_arr[dst_sel].flags.c_contiguous
                and bool(out_arr[dst_sel].flags["W"])
            )
            if direct_dma:
                dma_dst, slot.pending_commit = out_arr[dst_sel], None
            else:
                dma_dst = np.empty(out_shape, dtype=src_values.dtype)
                slot.pending_commit = (dma_dst, dst_sel)

            if out_nbytes > 0:
                ev_d2h = cl.enqueue_copy(
                    self._d2h_queue, dma_dst.ravel(), slot.out_buf,
                    is_blocking=False, wait_for=[ev_compute],
                )
                self._d2h_queue.flush()
                slot.d2h_event = ev_d2h
                slot.in_flight_host_refs.append(dma_dst)
                all_d2h_evs.append(ev_d2h)
                total_d2h += out_nbytes
            else:
                slot.d2h_event = ev_compute
            host_d2h_ms += (time.perf_counter() - t_d0) * 1.0e3

        for c_tail in range(max(0, plan.n_chunks - active_slots), plan.n_chunks):
            _retire_slot(slots[c_tail % active_slots])
        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        wall_ms = (time.perf_counter() - t_wall_start) * 1.0e3
        dev_times = (
            [_event_elapsed_ms(ev) for ev in all_h2d_evs],
            [_event_elapsed_ms(ev) for ev in all_compute_evs],
            [_event_elapsed_ms(ev) for ev in all_d2h_evs],
        )
        prof_ok = self.profile and all(
            all(v is not None for v in ts) for ts in dev_times
        )
        if prof_ok:
            h2d_ms, compute_ms, d2h_ms = (
                float(sum(v for v in ts if v is not None)) for ts in dev_times
            )
        else:
            h2d_ms, compute_ms, d2h_ms = host_h2d_ms, host_compute_ms, host_d2h_ms

        return _make_run_stats(
            n_chunks=plan.n_chunks,
            active_slots=active_slots,
            total_h2d=total_h2d,
            total_d2h=total_d2h,
            peak_bytes=allocator.peak_bytes,
            max_vram_bytes=plan.config.max_vram_bytes,
            wall_ms=wall_ms,
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            backend="opencl",
            used_loopty_ooc=False,
            device_profiling_used=bool(prof_ok),
            memmap_used=memmap_used,
        )

    def execute(
        self,
        src_values: np.ndarray,
        eval_chunk: Callable[..., Any],
        *,
        out_values: np.ndarray | None = None,
        zero_outputs: bool = True,
        wait_for: Sequence[Any] | None = None,
    ) -> tuple[np.ndarray, StreamRunStats]:
        """Stream all chunks through the fixed-VRAM ring and return outputs.

        Parameters
        ----------
        src_values:
            Host array or ``np.memmap`` of shape ``(n_leaves, *dof_shape)``
            or ``(n_boxes, *dof_shape)``.
        eval_chunk:
            Chunk operator callable
            ``eval_chunk(chunk_spec, src_dev, halo_src_dev, out_dev, queue,
            wait_for)`` that populates ``out_dev`` and optionally returns an
            OpenCL ``Event``.
        out_values:
            Optional pre-allocated host output array or ``np.memmap``. When
            omitted, allocates an output array (``np.memmap`` if
            ``config.use_memmap`` is ``True``).
        zero_outputs:
            When ``True``, zero each slot's ``out_dev`` buffer before
            invoking ``eval_chunk``.
        wait_for:
            Optional initial OpenCL events to wait on before chunk 0.
        """
        box_to_row, dof_shape, out_arr, memmap_used = self._resolve_array_layout(
            src_values, out_values
        )
        owned_selectors = [
            _box_ids_to_array_selector(ch.owned_boxes, box_to_row)
            for ch in self.plan.chunks
        ]
        halo_selectors = [
            _box_ids_to_array_selector(ch.halo_boxes, box_to_row)
            for ch in self.plan.chunks
        ]
        self._verify_disjoint_coverage(owned_selectors, int(src_values.shape[0]))

        loopty_ooc = _try_import_loopty_ooc() if self.prefer_loopty_ooc else None
        common = (
            src_values, out_arr, eval_chunk, owned_selectors, halo_selectors,
            dof_shape, zero_outputs,
        )
        if loopty_ooc is not None:
            stats = self._run_via_loopty_ooc(
                loopty_ooc, *common, wait_for, memmap_used
            )
        elif self.backend == "opencl":
            stats = self._run_builtin_opencl(*common, wait_for, memmap_used)
        else:
            stats = self._run_builtin_cpu(*common, memmap_used)
        self._last_stats = stats
        return out_arr, stats


# }}}


# {{{ High-level streaming List-1 volume evaluation helper


@dataclass(frozen=True)
class List1ChunkContext:
    """Chunk-local List-1 pairs indexed into ``src_dev`` and ``halo_src_dev``.

    Every target leaf ``local_t`` lies in ``[0, n_owned)``. Every source leaf
    ``local_s`` lies in ``[0, n_owned + n_halo)``, where ``local_s < n_owned``
    indexes ``src_dev[local_s]`` and ``local_s >= n_owned`` indexes
    ``halo_src_dev[local_s - n_owned]``.
    """

    chunk_spec: SubtreeChunkSpec
    geometry: NativeTreeGeometry
    pair_target_boxes: np.ndarray
    pair_source_boxes: np.ndarray
    pair_local_targets: np.ndarray
    pair_local_sources: np.ndarray
    n_owned: int
    n_halo: int


def _build_chunk_list1_contexts(plan: SubtreeChunkPlan) -> list[List1ChunkContext]:
    """Extract exact disjoint per-chunk List-1 pair contexts."""
    assert plan.traversal_plan is not None
    active_plan = plan.traversal_plan
    geom = active_plan.geometry
    all_t, all_s = active_plan.query_list1_pairs(queue=None)
    chunk_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
    for ch in plan.chunks:
        chunk_of_box[ch.owned_boxes] = ch.chunk_index

    offsets = np.zeros(plan.n_chunks + 1, dtype=np.intp)
    if all_t.size > 0:
        pair_chunks = chunk_of_box[all_t]
        order = np.argsort(pair_chunks, kind="stable")
        sorted_t, sorted_s = all_t[order], all_s[order]
        np.cumsum(np.bincount(pair_chunks, minlength=plan.n_chunks), out=offsets[1:])
    else:
        sorted_t = sorted_s = np.empty(0, dtype=np.int32)

    local_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
    contexts: list[List1ChunkContext] = []
    for ch in plan.chunks:
        cid, owned, halo, n_owned, n_halo = (
            ch.chunk_index, ch.owned_boxes, ch.halo_boxes, ch.n_owned, ch.n_halo
        )
        p0, p1 = int(offsets[cid]), int(offsets[cid + 1])
        t_boxes = np.ascontiguousarray(sorted_t[p0:p1], dtype=np.int32)
        s_boxes = np.ascontiguousarray(sorted_s[p0:p1], dtype=np.int32)

        local_of_box[owned] = np.arange(n_owned, dtype=np.int32)
        if n_halo > 0:
            local_of_box[halo] = np.arange(n_owned, n_owned + n_halo, dtype=np.int32)

        local_t = np.ascontiguousarray(local_of_box[t_boxes], dtype=np.int32)
        local_s = np.ascontiguousarray(local_of_box[s_boxes], dtype=np.int32)
        if t_boxes.size > 0 and (
            np.any(local_t < 0) or np.any(local_t >= n_owned) or np.any(local_s < 0)
        ):
            raise RuntimeError(
                f"chunk {cid}: List-1 pair references box outside owned union halo"
            )

        local_of_box[owned] = -1
        if n_halo > 0:
            local_of_box[halo] = -1

        contexts.append(
            List1ChunkContext(
                chunk_spec=ch, geometry=geom, pair_target_boxes=t_boxes,
                pair_source_boxes=s_boxes, pair_local_targets=local_t,
                pair_local_sources=local_s, n_owned=n_owned, n_halo=n_halo,
            )
        )
    return contexts


def _count_positional_params(fn: Callable[..., Any]) -> int | None:
    """Return positional parameter count of ``fn``, or ``None`` if variadic."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    count = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return None
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count


def stream_list1_out_of_core(
    geom: NativeTreeGeometry,
    src_values: np.ndarray,
    interaction_fn: Callable[..., Any],
    *,
    config: SubtreeStreamConfig,
    queue: Any | None = None,
    out_values: np.ndarray | None = None,
    operator_bytes: int = 0,
    traversal_plan: TraversalPlan | None = None,
    profile: bool = False,
    prefer_loopty_ooc: bool = True,
) -> tuple[np.ndarray, SubtreeChunkPlan, StreamRunStats]:
    """Evaluate a List-1 near-field volume operator out-of-core via Morton halos.

    Partitions leaf boxes in DFS Morton order into VRAM-bounded chunks,
    extracts exact List-1 surface halos via ``extract_subtree_halos``, and
    streams chunks through ``OutOfCoreSubtreeDriver``.

    ``interaction_fn`` may use either of two signatures:

    1. **Device-native chunk evaluator (6 positional arguments)**::

           interaction_fn(list1_ctx, src_dev, halo_src_dev, out_dev, queue, wait_for)

       Writes chunk results into ``out_dev`` in-place and optionally returns
       an OpenCL ``Event`` chained directly into D2H.
    2. **Pairwise host interaction kernel (3 or 4 positional arguments)**::

           interaction_fn(pair_t_boxes, pair_s_boxes, pair_src_values)
           interaction_fn(geom, pair_t_boxes, pair_s_boxes, pair_src_values)

       Returns per-pair contributions of shape ``(n_pairs, *dof_shape)``,
       which are accumulated into ``out_dev`` for each target box.
    """
    if src_values.ndim < 1:
        raise ValueError(
            f"src_values must be at least 1D, got shape {src_values.shape!r}"
        )
    dof_shape = tuple(int(d) for d in src_values.shape[1:])
    plan = plan_subtree_stream(
        geom, config=config, dofs_per_box=math.prod(dof_shape) if dof_shape else 1,
        operator_bytes=operator_bytes, halo_scope="list1",
        traversal_plan=traversal_plan, queue=queue,
    )
    list1_contexts = _build_chunk_list1_contexts(plan)
    n_pos = _count_positional_params(interaction_fn)
    is_device_chunk_fn = n_pos is None or n_pos >= 6

    def _eval_chunk(
        chunk_spec: SubtreeChunkSpec,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        q: Any,
        wait_for: Any,
    ) -> Any:
        ctx = list1_contexts[chunk_spec.chunk_index]
        if is_device_chunk_fn:
            return interaction_fn(ctx, src_dev, halo_src_dev, out_dev, q, wait_for)

        if q is not None:
            import pyopencl as cl

            if wait_for:
                cl.wait_for_events(list(wait_for))
            src_host = (
                src_dev.get(queue=q) if src_dev.size > 0
                else np.empty(src_dev.shape, dtype=src_dev.dtype)
            )
            halo_host = (
                halo_src_dev.get(queue=q) if halo_src_dev.size > 0
                else np.empty(halo_src_dev.shape, dtype=halo_src_dev.dtype)
            )
        else:
            src_host, halo_host = src_dev, halo_src_dev

        combined = (
            np.concatenate([src_host, halo_host], axis=0)
            if halo_host.shape[0] > 0
            else src_host
        )
        out_host = np.zeros(out_dev.shape, dtype=out_dev.dtype)
        if ctx.pair_target_boxes.size > 0:
            args = (
                ctx.pair_target_boxes,
                ctx.pair_source_boxes,
                combined[ctx.pair_local_sources],
            )
            raw = (
                interaction_fn(geom, *args)
                if n_pos == 4
                else interaction_fn(*args)
            )
            np.add.at(
                out_host,
                ctx.pair_local_targets,
                np.asarray(raw, dtype=out_dev.dtype),
            )

        if q is not None:
            import pyopencl as cl

            if out_host.nbytes == 0:
                return cl.enqueue_marker(q)
            return cl.enqueue_copy(q, out_dev.data, out_host, is_blocking=False)
        np.copyto(out_dev, out_host)
        return None

    driver = OutOfCoreSubtreeDriver(
        plan, queue=queue, profile=profile, prefer_loopty_ooc=prefer_loopty_ooc
    )
    out_arr, stats = driver.execute(
        src_values, _eval_chunk, out_values=out_values, zero_outputs=True
    )
    return out_arr, plan, stats


# }}}


__all__ = [
    "HaloScope",
    "List1ChunkContext",
    "OutOfCoreSubtreeDriver",
    "RingSlot",
    "StreamMemoryReport",
    "StreamRunStats",
    "SubtreeChunkPlan",
    "SubtreeChunkSpec",
    "SubtreeStreamConfig",
    "SyntheticTreeGeometry",
    "TrackedDeviceAllocator",
    "VRAMBudgetExceeded",
    "VRAMBudgetExceededError",
    "plan_subtree_stream",
    "stream_list1_out_of_core",
]
