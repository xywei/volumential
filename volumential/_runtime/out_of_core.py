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
        if (
            isinstance(self.max_vram_bytes, bool)
            or not isinstance(self.max_vram_bytes, int)
            or self.max_vram_bytes <= 0
        ):
            raise ValueError(
                f"max_vram_bytes must be a positive int, got {self.max_vram_bytes!r}"
            )
        if self.n_ring_slots not in (2, 3):
            raise ValueError(
                f"n_ring_slots must be 2 or 3, got {self.n_ring_slots!r}"
            )
        if self.precision_bytes not in _PRECISION_TO_DTYPE:
            raise ValueError(
                "precision_bytes must be 2, 4, or 8, "
                f"got {self.precision_bytes!r}"
            )
        if (
            isinstance(self.min_boxes_per_chunk, bool)
            or not isinstance(self.min_boxes_per_chunk, int)
            or self.min_boxes_per_chunk < 1
        ):
            raise ValueError(
                "min_boxes_per_chunk must be an integer >= 1, "
                f"got {self.min_boxes_per_chunk!r}"
            )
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
        if (
            isinstance(self.n_leaves, bool)
            or not isinstance(self.n_leaves, int)
            or self.n_leaves < 1
        ):
            raise ValueError(
                f"n_leaves must be a positive int, got {self.n_leaves!r}"
            )
        n_ch = 1 << self.dim
        if self.n_levels is None:
            depth = max(0, math.ceil(math.log(max(1, self.n_leaves), n_ch)))
            object.__setattr__(self, "n_levels", depth + 1)
        elif self.n_levels < 1:
            raise ValueError(
                f"n_levels must be >= 1, got {self.n_levels!r}"
            )
        if self.n_boxes is None:
            # Uniform tree geometric sum bounded below by n_leaves.
            approx_internal = (self.n_leaves - 1) // (n_ch - 1)
            object.__setattr__(self, "n_boxes", self.n_leaves + approx_internal)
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
    if scope == "list1":
        return spec.list1_halo_boxes
    if scope == "list2":
        return spec.list2_halo_boxes
    if scope == "list3":
        return spec.list3_halo_boxes
    if scope == "list4":
        return spec.list4_halo_boxes
    return spec.all_halo_boxes


def _estimate_overlap_efficiency(n_chunks: int, n_ring_slots: int) -> float:
    """Estimate steady-state pipeline overlap efficiency in ``[0.0, 1.0]``.

    For a 3-stage pipeline (``H2D || Compute || D2H``) processing ``C`` equal
    chunks:
    - With ``n_ring_slots == 3``, startup and drain cost 2 bubbles out of
      ``2 * C`` hideable stage-slots, yielding ``(C - 1) / C``.
    - With ``n_ring_slots == 2`` (double buffering), at most one transfer
      stage overlaps compute at a time, yielding ``0.5 * (C - 1) / C``.
    """
    if n_chunks <= 1 or n_ring_slots <= 1:
        return 0.0
    factor = 1.0 if n_ring_slots >= 3 else 0.5
    return float(factor * (n_chunks - 1) / float(n_chunks))


def _morton_brick_sides(dim: int, count: int) -> tuple[int, ...]:
    """Return balanced power-of-two-like Morton brick side lengths for *count*."""
    if count <= 1:
        return (1,) * dim
    bits = max(1, (count - 1).bit_length())
    base, rem = divmod(bits, dim)
    sides = [1 << (base + (1 if axis < rem else 0)) for axis in range(dim)]
    return tuple(sides)


def _analytic_morton_halo_boxes(
    dim: int,
    n_leaves: int,
    chunk_boxes: int,
    halo_scope: HaloScope,
) -> int:
    """Upper bound on external Morton surface halo boxes for a uniform tree.

    For a contiguous Morton subtree of ``chunk_boxes`` leaves inside a
    ``dim``-dimensional grid of ``n_leaves`` leaves:
    - List 1 touches a 1-box shell (reach ``r = 1``).
    - Lists 2-4 / ``"all"`` touch at most a 3-box shell (reach ``r = 3``).
    """
    if chunk_boxes <= 0 or chunk_boxes >= n_leaves:
        return 0
    reach = 1 if halo_scope == "list1" else 3
    domain_side = max(1, round(n_leaves ** (1.0 / dim)))
    sides = _morton_brick_sides(dim, chunk_boxes)
    brick_vol = math.prod(sides)
    expanded_vol = math.prod(min(domain_side, s + 2 * reach) for s in sides)
    shell = max(0, expanded_vol - brick_vol)
    # Non-power-of-two chunks can straddle one extra Morton boundary face.
    if brick_vol != chunk_boxes:
        shell = math.ceil(shell * 1.15)
    return min(n_leaves - chunk_boxes, shell)


def _leaf_chunks_to_box_ranges(
    leaf_positions: np.ndarray,
    n_boxes: int,
    boxes_per_chunk: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Map Morton leaf chunk ranges to disjoint full-box ranges covering all boxes.

    Every returned box range ``(b0, b1)`` is contiguous in DFS Morton box
    order, partitions ``[0, n_boxes)`` exactly, and contains the exact leaf
    slice ``leaf_positions[l0:l1]``.
    """
    n_leaves = int(leaf_positions.shape[0])
    leaf_ranges: list[tuple[int, int]] = []
    box_ranges: list[tuple[int, int]] = []
    cursor_box = 0
    for l0 in range(0, n_leaves, boxes_per_chunk):
        l1 = min(n_leaves, l0 + boxes_per_chunk)
        b0 = cursor_box
        b1 = n_boxes if l1 == n_leaves else int(leaf_positions[l1])
        leaf_ranges.append((l0, l1))
        box_ranges.append((b0, b1))
        cursor_box = b1
    return leaf_ranges, box_ranges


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

    slot_budget = usable_vram // config.n_ring_slots
    max_boxes_upper = min(n_leaves, slot_budget // chunk_bpb)
    if max_boxes_upper < config.min_boxes_per_chunk:
        raise VRAMBudgetExceeded(
            f"max_vram_bytes={config.max_vram_bytes} (operator={operator_bytes}, "
            f"n_ring_slots={config.n_ring_slots}) cannot fit even "
            f"min_boxes_per_chunk={config.min_boxes_per_chunk} boxes "
            f"({chunk_bpb} bytes/box)"
        )

    # Check single-chunk fit first.
    if config.n_ring_slots * full_problem_bytes + operator_bytes <= (
        config.max_vram_bytes
    ):
        chosen_boxes = n_leaves
    else:
        # Prefer power-of-two Morton subtrees when they fit cleanly so
        # surface-to-volume halo overhead is minimized.
        cand = max_boxes_upper
        pow2_cand = 1 << (cand.bit_length() - 1)
        if pow2_cand >= config.min_boxes_per_chunk:
            cand = pow2_cand

        chosen_boxes = -1
        while cand >= config.min_boxes_per_chunk:
            halo_est = _analytic_morton_halo_boxes(
                geom.dim, n_leaves, cand, halo_scope
            )
            req = (
                config.n_ring_slots * (cand * chunk_bpb + halo_est * halo_bpb)
                + operator_bytes
            )
            if req <= config.max_vram_bytes:
                chosen_boxes = cand
                break
            if cand == config.min_boxes_per_chunk:
                break
            ring_need = max(1, req - operator_bytes)
            scale = usable_vram / float(ring_need)
            next_cand = min(
                cand - 1,
                max(
                    config.min_boxes_per_chunk,
                    math.floor(cand * scale * 0.95),
                ),
            )
            cand = next_cand

        if chosen_boxes < config.min_boxes_per_chunk:
            raise VRAMBudgetExceeded(
                f"max_vram_bytes={config.max_vram_bytes} cannot accommodate "
                f"min_boxes_per_chunk={config.min_boxes_per_chunk} plus "
                f"surface halo and operator_bytes={operator_bytes}"
            )

    empty_ids = np.empty(0, dtype=np.int32)
    chunks_list: list[SubtreeChunkSpec] = []
    total_halo = 0
    max_chunk = 0
    max_halo = 0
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
        c_bytes = owned_cnt * chunk_bpb
        h_bytes = halo_cnt * halo_bpb
        max_chunk = max(max_chunk, owned_cnt)
        max_halo = max(max_halo, halo_cnt)
        total_halo += halo_cnt
        chunks_list.append(
            SubtreeChunkSpec(
                chunk_index=cid,
                start=start,
                end=end,
                box_start=start,
                box_end=end,
                owned_boxes=empty_ids,
                halo_boxes=empty_ids,
                halo_spec=None,
                n_owned=owned_cnt,
                n_halo=halo_cnt,
                chunk_bytes=c_bytes,
                halo_bytes=h_bytes,
            )
        )

    n_chunks = len(chunks_list)
    active_slots = min(config.n_ring_slots, max(1, n_chunks))
    peak_vram = (
        active_slots * (max_chunk * chunk_bpb + max_halo * halo_bpb)
        + operator_bytes
    )
    assert peak_vram <= config.max_vram_bytes
    report = StreamMemoryReport(
        n_chunks=n_chunks,
        max_chunk_boxes=max_chunk,
        max_halo_boxes=max_halo,
        peak_vram_bytes=peak_vram,
        full_problem_bytes=full_problem_bytes,
        vram_reduction_ratio=float(full_problem_bytes) / float(max(1, peak_vram)),
        halo_overhead_ratio=float(total_halo) / float(max(1, n_leaves)),
        estimated_overlap_efficiency=_estimate_overlap_efficiency(
            n_chunks, config.n_ring_slots
        ),
    )
    return SubtreeChunkPlan(
        config=config,
        chunks=tuple(chunks_list),
        memory_report=report,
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
    if (
        isinstance(dofs_per_box, bool)
        or not isinstance(dofs_per_box, int)
        or dofs_per_box < 1
    ):
        raise ValueError(
            f"dofs_per_box must be an integer >= 1, got {dofs_per_box!r}"
        )
    if (
        isinstance(operator_bytes, bool)
        or not isinstance(operator_bytes, int)
        or operator_bytes < 0
    ):
        raise ValueError(
            f"operator_bytes must be an integer >= 0, got {operator_bytes!r}"
        )
    if n_input_fields < 1 or n_output_fields < 1:
        raise ValueError(
            "n_input_fields and n_output_fields must be >= 1, got "
            f"({n_input_fields!r}, {n_output_fields!r})"
        )
    if halo_scope not in _VALID_HALO_SCOPES:
        raise ValueError(
            f"unsupported halo_scope={halo_scope!r}; expected one of "
            f"{sorted(_VALID_HALO_SCOPES)}"
        )

    if isinstance(geom, SyntheticTreeGeometry):
        return _plan_synthetic_stream(
            geom,
            config=config,
            dofs_per_box=dofs_per_box,
            operator_bytes=operator_bytes,
            n_input_fields=n_input_fields,
            n_output_fields=n_output_fields,
            halo_scope=halo_scope,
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
    slot_budget = usable_vram // config.n_ring_slots
    max_boxes_upper = min(n_leaves, slot_budget // chunk_bpb)
    if max_boxes_upper < config.min_boxes_per_chunk:
        raise VRAMBudgetExceeded(
            f"max_vram_bytes={config.max_vram_bytes} (operator={operator_bytes}, "
            f"n_ring_slots={config.n_ring_slots}) cannot fit even "
            f"min_boxes_per_chunk={config.min_boxes_per_chunk} boxes "
            f"({chunk_bpb} bytes/box)"
        )

    def _query_scope_pairs() -> tuple[np.ndarray, np.ndarray]:
        if halo_scope == "list1":
            return active_plan.query_list1_pairs(queue=None)
        if halo_scope == "list2":
            return active_plan.query_list2_pairs(queue=None)
        if halo_scope == "list3":
            return active_plan.query_list3_pairs(queue=None)
        if halo_scope == "list4":
            return active_plan.query_list4_pairs(queue=None)
        parts = [
            active_plan.query_list1_pairs(queue=None),
            active_plan.query_list2_pairs(queue=None),
            active_plan.query_list3_pairs(queue=None),
            active_plan.query_list4_pairs(queue=None),
        ]
        ts = [t for t, _ in parts if t.size > 0]
        ss = [s for _, s in parts if s.size > 0]
        if not ts:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return np.concatenate(ts), np.concatenate(ss)

    scope_t, scope_s = _query_scope_pairs()
    n_boxes = geom.n_boxes

    def _exact_req_bytes(
        boxes_per_chunk: int,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int, int, int]:
        leaf_ranges, box_ranges = _leaf_chunks_to_box_ranges(
            leaf_positions, n_boxes, boxes_per_chunk
        )
        n_c = len(box_ranges)
        max_c = max(l1 - l0 for l0, l1 in leaf_ranges)
        if n_c == 1 or scope_t.size == 0:
            max_h = 0
        else:
            chunk_of_box = np.empty(n_boxes, dtype=np.int32)
            for cid, (b0, b1) in enumerate(box_ranges):
                chunk_of_box[morton_order[b0:b1]] = cid
            tc = chunk_of_box[scope_t]
            sc = chunk_of_box[scope_s]
            ext = tc != sc
            if np.any(ext):
                keys = (
                    tc[ext].astype(np.int64) * np.int64(n_boxes)
                    + scope_s[ext].astype(np.int64)
                )
                u_keys = np.unique(keys)
                counts = np.bincount(
                    u_keys // np.int64(n_boxes), minlength=n_c
                )
                max_h = int(np.max(counts))
            else:
                max_h = 0
        req_bytes = (
            config.n_ring_slots * (max_c * chunk_bpb + max_h * halo_bpb)
            + operator_bytes
        )
        return leaf_ranges, box_ranges, max_c, max_h, req_bytes

    cand = max_boxes_upper
    chosen_meta: (
        tuple[list[tuple[int, int]], list[tuple[int, int]], int, int, int]
        | None
    ) = None

    while cand >= config.min_boxes_per_chunk:
        attempt = _exact_req_bytes(cand)
        req_bytes = attempt[4]
        if req_bytes <= config.max_vram_bytes:
            chosen_meta = attempt
            break
        if cand == config.min_boxes_per_chunk:
            break
        ring_need = max(1, req_bytes - operator_bytes)
        scale = usable_vram / float(ring_need)
        next_cand = min(
            cand - 1,
            max(
                config.min_boxes_per_chunk,
                math.floor(cand * scale * 0.95),
            ),
        )
        # Never skip past an exact power-of-two Morton subtree strictly
        # between next_cand and cand, as power-of-two subtrees minimize halo.
        pow2_between = 1 << ((cand - 1).bit_length() - 1) if cand > 1 else 0
        if next_cand < pow2_between < cand and (
            pow2_between >= config.min_boxes_per_chunk
        ):
            cand = pow2_between
        else:
            cand = next_cand

    if chosen_meta is None:
        raise VRAMBudgetExceeded(
            f"max_vram_bytes={config.max_vram_bytes} cannot accommodate "
            f"min_boxes_per_chunk={config.min_boxes_per_chunk} plus "
            f"{halo_scope} surface halo and operator_bytes={operator_bytes}"
        )

    leaf_ranges, box_ranges, max_chunk, max_halo, _ = chosen_meta
    halo_specs = extract_subtree_halos(
        geom,
        box_ranges,
        plan=active_plan,
        ordering="morton",
        queue=None,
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
        owned_ids = np.ascontiguousarray(
            morton_leaf_order[l0:l1], dtype=np.int32
        )
        halo_ids = np.ascontiguousarray(
            _select_halo_array(h_spec, halo_scope), dtype=np.int32
        )
        n_owned = int(owned_ids.shape[0])
        n_halo = int(halo_ids.shape[0])
        total_halo += n_halo
        chunks_list.append(
            SubtreeChunkSpec(
                chunk_index=cid,
                start=l0,
                end=l1,
                box_start=b0,
                box_end=b1,
                owned_boxes=owned_ids,
                halo_boxes=halo_ids,
                halo_spec=h_spec,
                n_owned=n_owned,
                n_halo=n_halo,
                chunk_bytes=n_owned * chunk_bpb,
                halo_bytes=n_halo * halo_bpb,
            )
        )

    n_chunks = len(chunks_list)
    active_slots = min(config.n_ring_slots, max(1, n_chunks))
    peak_vram = (
        active_slots * (max_chunk * chunk_bpb + max_halo * halo_bpb)
        + operator_bytes
    )
    assert peak_vram <= config.max_vram_bytes
    report = StreamMemoryReport(
        n_chunks=n_chunks,
        max_chunk_boxes=max_chunk,
        max_halo_boxes=max_halo,
        peak_vram_bytes=peak_vram,
        full_problem_bytes=full_problem_bytes,
        vram_reduction_ratio=float(full_problem_bytes) / float(max(1, peak_vram)),
        halo_overhead_ratio=float(total_halo) / float(max(1, n_leaves)),
        estimated_overlap_efficiency=_estimate_overlap_efficiency(
            n_chunks, config.n_ring_slots
        ),
    )
    return SubtreeChunkPlan(
        config=config,
        chunks=tuple(chunks_list),
        memory_report=report,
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
        if max_vram_bytes <= 0:
            raise ValueError(
                f"max_vram_bytes must be > 0, got {max_vram_bytes!r}"
            )
        if operator_bytes < 0:
            raise ValueError(
                f"operator_bytes must be >= 0, got {operator_bytes!r}"
            )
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


class _LooptyRunnerAdapter:
    """Adapter exposing ``eval_chunk`` through ``loopty.out_of_core`` hooks."""

    def __init__(
        self,
        eval_chunk: Callable[..., Any],
        *,
        is_opencl: bool,
    ) -> None:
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
            chunk_spec,
            src_dev,
            halo_src_dev,
            out_dev,
            queue,
            wait_for,
        )
        if ev is not None:
            return ev
        return cl.enqueue_marker(queue, wait_for=wait_for or None)

    def __call__(
        self,
        *,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        chunk_spec: SubtreeChunkSpec,
    ) -> None:
        """Invoke ``eval_chunk`` on the deterministic CPU/NumPy backend."""
        self._eval_chunk(
            chunk_spec,
            src_dev,
            halo_src_dev,
            out_dev,
            None,
            None,
        )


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
        self._compute_queue: Any = None
        self._h2d_queue: Any = None
        self._d2h_queue: Any = None
        self._context: Any = None
        self._device: Any = None
        self._last_stats: StreamRunStats | None = None
        self._allocator = TrackedDeviceAllocator(
            plan.config.max_vram_bytes,
            operator_bytes=plan.operator_bytes,
        )

        if queue is not None:
            import pyopencl as cl

            if hasattr(queue, "context") and hasattr(queue, "device"):
                self._compute_queue = queue
                self._context = queue.context
                self._device = queue.device
            elif hasattr(queue, "devices"):
                self._context = queue
                self._device = queue.devices[0]
                props = (
                    cl.command_queue_properties.PROFILING_ENABLE
                    if self.profile
                    else 0
                )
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
                props = (
                    cl.command_queue_properties.PROFILING_ENABLE
                    if self.profile
                    else 0
                )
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
        self,
        src_values: np.ndarray,
        out_values: np.ndarray | None,
    ) -> tuple[np.ndarray | None, tuple[int, ...], np.ndarray, bool]:
        """Validate host arrays and resolve box-ID -> row mapping."""
        if src_values.ndim < 1:
            raise ValueError(
                f"src_values must be at least 1D, got shape {src_values.shape!r}"
            )
        config = self.plan.config
        if src_values.dtype.itemsize != config.precision_bytes:
            raise ValueError(
                f"src_values dtype {src_values.dtype} (itemsize="
                f"{src_values.dtype.itemsize}) does not match "
                f"config.precision_bytes={config.precision_bytes}"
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
            box_to_row[geom.leaf_box_ids] = np.arange(
                geom.n_leaves, dtype=np.intp
            )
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
        self,
        selectors: list[np.ndarray | slice],
        n_rows: int,
    ) -> None:
        """Verify chunk output selectors are pairwise disjoint with no overlaps."""
        seen = np.zeros(n_rows, dtype=np.int8)
        for ch, sel in zip(self.plan.chunks, selectors, strict=True):
            if isinstance(sel, slice):
                sub = seen[sel]
                if np.any(sub != 0):
                    raise ValueError(
                        f"overlapping output write range in chunk {ch.chunk_index}"
                    )
                seen[sel] = 1
            else:
                if np.any(seen[sel] != 0):
                    raise ValueError(
                        f"overlapping output write indices in chunk "
                        f"{ch.chunk_index}"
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
                chunk_id=ch.chunk_index,
                write_start=ch.start,
                write_end=ch.end,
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
        runner = _LooptyRunnerAdapter(
            eval_chunk, is_opencl=(self.backend == "opencl")
        )
        ring_cap = config.max_vram_bytes - self.plan.operator_bytes
        stream = loopty_ooc.OutOfCoreStream(
            runner,
            backend=self.backend,
            queue=self._compute_queue,
            h2d_queue=self._h2d_queue,
            d2h_queue=self._d2h_queue,
            ring_depth=active_slots,
            max_vram_bytes=ring_cap,
            profile=self.profile,
        )

        def _load_inputs(l_chunk: Any) -> dict[str, np.ndarray]:
            cid = int(l_chunk.chunk_id)
            return {
                "src_dev": _gather_host_contiguous(
                    src_values, owned_selectors[cid]
                ),
                "halo_src_dev": _gather_host_contiguous(
                    src_values, halo_selectors[cid]
                ),
            }

        def _commit_output(l_chunk: Any, host_map: dict[str, np.ndarray]) -> None:
            cid = int(l_chunk.chunk_id)
            sel = owned_selectors[cid]
            arr = host_map["out_dev"]
            if isinstance(sel, slice):
                np.copyto(out_arr[sel], arr)
            else:
                out_arr[sel] = arr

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
        return StreamRunStats(
            n_chunks=int(looc_stats.n_chunks),
            n_ring_slots_used=active_slots,
            total_h2d_bytes=int(looc_stats.total_h2d_bytes),
            total_d2h_bytes=int(looc_stats.total_d2h_bytes),
            peak_allocated_device_bytes=peak_total,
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
        config = plan.config
        active_slots = plan.active_ring_slots
        bytes_per_box = plan.dofs_per_box * config.precision_bytes
        max_src_bytes = plan.memory_report.max_chunk_boxes * bytes_per_box
        max_halo_bytes = plan.memory_report.max_halo_boxes * bytes_per_box
        max_out_bytes = plan.memory_report.max_chunk_boxes * bytes_per_box

        allocator = TrackedDeviceAllocator(
            config.max_vram_bytes, operator_bytes=plan.operator_bytes
        )
        self._allocator = allocator

        slots: list[RingSlot] = []
        for s in range(active_slots):
            slots.append(
                RingSlot(
                    slot_id=s,
                    src_buf=allocator.allocate_host_slot(max_src_bytes),
                    halo_buf=allocator.allocate_host_slot(max_halo_bytes),
                    out_buf=allocator.allocate_host_slot(max_out_bytes),
                    src_nbytes=max_src_bytes,
                    halo_nbytes=max_halo_bytes,
                    out_nbytes=max_out_bytes,
                )
            )

        total_h2d = 0
        total_d2h = 0
        h2d_ms = 0.0
        compute_ms = 0.0
        d2h_ms = 0.0
        t_wall_start = time.perf_counter()

        for c_idx, ch in enumerate(plan.chunks):
            slot = slots[c_idx % active_slots]

            # Stage 1: H2D (gather chunk + halo into fixed slot buffers)
            t0 = time.perf_counter()
            host_src = _gather_host_contiguous(src_values, owned_selectors[c_idx])
            host_halo = _gather_host_contiguous(src_values, halo_selectors[c_idx])
            src_view = (
                slot.src_buf[: host_src.nbytes]
                .view(src_values.dtype)
                .reshape(host_src.shape)
            )
            if host_src.nbytes > 0:
                np.copyto(src_view, host_src)
                total_h2d += host_src.nbytes

            if host_halo.nbytes > 0:
                halo_view = (
                    slot.halo_buf[: host_halo.nbytes]
                    .view(src_values.dtype)
                    .reshape(host_halo.shape)
                )
                np.copyto(halo_view, host_halo)
                total_h2d += host_halo.nbytes
            else:
                halo_view = np.empty((0, *dof_shape), dtype=src_values.dtype)
            h2d_ms += (time.perf_counter() - t0) * 1.0e3

            # Stage 2: Compute on fixed slot views
            t1 = time.perf_counter()
            out_shape = (ch.n_owned, *dof_shape)
            out_nbytes = ch.n_owned * bytes_per_box
            out_view = (
                slot.out_buf[:out_nbytes]
                .view(src_values.dtype)
                .reshape(out_shape)
            )
            if zero_outputs and out_nbytes > 0:
                out_view.fill(0)
            eval_chunk(ch, src_view, halo_view, out_view, None, None)
            compute_ms += (time.perf_counter() - t1) * 1.0e3

            # Stage 3: D2H (commit disjoint output back to host / memmap)
            t2 = time.perf_counter()
            sel = owned_selectors[c_idx]
            if isinstance(sel, slice):
                np.copyto(out_arr[sel], out_view)
            else:
                out_arr[sel] = out_view
            total_d2h += out_nbytes
            d2h_ms += (time.perf_counter() - t2) * 1.0e3

        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        wall_ms = (time.perf_counter() - t_wall_start) * 1.0e3
        return StreamRunStats(
            n_chunks=plan.n_chunks,
            n_ring_slots_used=active_slots,
            total_h2d_bytes=total_h2d,
            total_d2h_bytes=total_d2h,
            peak_allocated_device_bytes=allocator.peak_bytes,
            max_vram_bytes=config.max_vram_bytes,
            wall_ms=wall_ms,
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            achieved_effective_gbs=_compute_effective_gbs(
                total_h2d, total_d2h, wall_ms
            ),
            overlap_efficiency=_compute_runtime_overlap(
                wall_ms, h2d_ms, compute_ms, d2h_ms, active_slots
            ),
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
        config = plan.config
        active_slots = plan.active_ring_slots
        bytes_per_box = plan.dofs_per_box * config.precision_bytes
        max_src_bytes = plan.memory_report.max_chunk_boxes * bytes_per_box
        max_halo_bytes = plan.memory_report.max_halo_boxes * bytes_per_box
        max_out_bytes = plan.memory_report.max_chunk_boxes * bytes_per_box

        allocator = TrackedDeviceAllocator(
            config.max_vram_bytes, operator_bytes=plan.operator_bytes
        )
        self._allocator = allocator

        slots: list[RingSlot] = []
        for s in range(active_slots):
            src_buf = allocator.allocate_opencl_buffer(
                self._context, max_src_bytes, cl.mem_flags.READ_ONLY
            )
            halo_buf = allocator.allocate_opencl_buffer(
                self._context, max_halo_bytes, cl.mem_flags.READ_ONLY
            )
            out_buf = allocator.allocate_opencl_buffer(
                self._context, max_out_bytes, cl.mem_flags.READ_WRITE
            )
            slots.append(
                RingSlot(
                    slot_id=s,
                    src_buf=src_buf,
                    halo_buf=halo_buf,
                    out_buf=out_buf,
                    src_nbytes=max_src_bytes,
                    halo_nbytes=max_halo_bytes,
                    out_nbytes=max_out_bytes,
                )
            )

        init_wait = [ev for ev in (wait_for or ()) if ev is not None]
        all_h2d_evs: list[Any] = []
        all_compute_evs: list[Any] = []
        all_d2h_evs: list[Any] = []
        total_h2d = 0
        total_d2h = 0
        host_h2d_ms = 0.0
        host_compute_ms = 0.0
        host_d2h_ms = 0.0
        prev_compute_ev: Any = None

        def _retire_slot(slot: RingSlot) -> None:
            """Wait for slot's D2H to finish before releasing/reusing slot."""
            pending_evs = [
                ev
                for ev in (
                    *slot.h2d_events,
                    slot.compute_event,
                    slot.d2h_event,
                )
                if ev is not None
            ]
            if pending_evs:
                cl.wait_for_events(pending_evs)
            if slot.pending_commit is not None:
                stage_arr, dst_sel = slot.pending_commit
                if isinstance(dst_sel, slice):
                    np.copyto(out_arr[dst_sel], stage_arr)
                else:
                    out_arr[dst_sel] = stage_arr
                slot.pending_commit = None
            slot.in_flight_host_refs.clear()
            slot.h2d_events.clear()

        t_wall_start = time.perf_counter()

        for c_idx, ch in enumerate(plan.chunks):
            slot = slots[c_idx % active_slots]

            # Retire previous occupant of this ring slot ONLY after its
            # ev_d2h completes so slot buffers & host staging refs stay safe.
            if c_idx >= active_slots:
                _retire_slot(slot)

            # Stage 1: Async H2D on q_h2d
            t_h0 = time.perf_counter()
            host_src = _gather_host_contiguous(src_values, owned_selectors[c_idx])
            host_halo = _gather_host_contiguous(src_values, halo_selectors[c_idx])

            h2d_wait: list[Any] = []
            if slot.d2h_event is not None:
                h2d_wait.append(slot.d2h_event)
            elif c_idx == 0 and init_wait:
                h2d_wait.extend(init_wait)

            step_h2d_evs: list[Any] = []
            if host_src.nbytes > 0:
                ev_src = cl.enqueue_copy(
                    self._h2d_queue,
                    slot.src_buf,
                    host_src.ravel(),
                    is_blocking=False,
                    wait_for=h2d_wait or None,
                )
                step_h2d_evs.append(ev_src)
                all_h2d_evs.append(ev_src)
                slot.in_flight_host_refs.append(host_src)
                total_h2d += host_src.nbytes

            if host_halo.nbytes > 0:
                ev_halo = cl.enqueue_copy(
                    self._h2d_queue,
                    slot.halo_buf,
                    host_halo.ravel(),
                    is_blocking=False,
                    wait_for=h2d_wait or None,
                )
                step_h2d_evs.append(ev_halo)
                all_h2d_evs.append(ev_halo)
                slot.in_flight_host_refs.append(host_halo)
                total_h2d += host_halo.nbytes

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

            src_dev = cla.Array(
                self._compute_queue,
                shape=host_src.shape,
                dtype=src_values.dtype,
                data=slot.src_buf if host_src.nbytes > 0 else None,
            )
            halo_dev = cla.Array(
                self._compute_queue,
                shape=host_halo.shape,
                dtype=src_values.dtype,
                data=slot.halo_buf if host_halo.nbytes > 0 else None,
            )
            out_shape = (ch.n_owned, *dof_shape)
            out_nbytes = ch.n_owned * bytes_per_box
            out_dev = cla.Array(
                self._compute_queue,
                shape=out_shape,
                dtype=src_values.dtype,
                data=slot.out_buf if out_nbytes > 0 else None,
            )

            if zero_outputs and out_nbytes > 0:
                fill_ev = cl.enqueue_fill_buffer(
                    self._compute_queue,
                    slot.out_buf,
                    np.uint8(0),
                    0,
                    out_nbytes,
                    wait_for=compute_wait or None,
                )
                compute_wait = [fill_ev]

            ev_compute = eval_chunk(
                ch,
                src_dev,
                halo_dev,
                out_dev,
                self._compute_queue,
                compute_wait,
            )
            if ev_compute is None:
                ev_compute = cl.enqueue_marker(
                    self._compute_queue, wait_for=compute_wait or None
                )
            self._compute_queue.flush()
            slot.compute_event = ev_compute
            prev_compute_ev = ev_compute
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
                dma_dst = out_arr[dst_sel]
                slot.pending_commit = None
            else:
                dma_dst = np.empty(out_shape, dtype=src_values.dtype)
                slot.pending_commit = (dma_dst, dst_sel)

            if out_nbytes > 0:
                ev_d2h = cl.enqueue_copy(
                    self._d2h_queue,
                    dma_dst.ravel(),
                    slot.out_buf,
                    is_blocking=False,
                    wait_for=[ev_compute],
                )
                self._d2h_queue.flush()
                slot.d2h_event = ev_d2h
                slot.in_flight_host_refs.append(dma_dst)
                all_d2h_evs.append(ev_d2h)
                total_d2h += out_nbytes
            else:
                slot.d2h_event = ev_compute
            host_d2h_ms += (time.perf_counter() - t_d0) * 1.0e3

        # Drain remaining in-flight ring slots in chunk order.
        tail_start = max(0, plan.n_chunks - active_slots)
        for c_tail in range(tail_start, plan.n_chunks):
            _retire_slot(slots[c_tail % active_slots])

        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        wall_ms = (time.perf_counter() - t_wall_start) * 1.0e3

        # Prefer OpenCL device profiling counters when enabled & available.
        dev_h2d = [_event_elapsed_ms(ev) for ev in all_h2d_evs]
        dev_comp = [_event_elapsed_ms(ev) for ev in all_compute_evs]
        dev_d2h = [_event_elapsed_ms(ev) for ev in all_d2h_evs]
        prof_ok = (
            self.profile
            and all(v is not None for v in dev_comp)
            and all(v is not None for v in dev_h2d)
            and all(v is not None for v in dev_d2h)
        )
        if prof_ok:
            h2d_ms = float(sum(v for v in dev_h2d if v is not None))
            compute_ms = float(sum(v for v in dev_comp if v is not None))
            d2h_ms = float(sum(v for v in dev_d2h if v is not None))
        else:
            h2d_ms = host_h2d_ms
            compute_ms = host_compute_ms
            d2h_ms = host_d2h_ms

        return StreamRunStats(
            n_chunks=plan.n_chunks,
            n_ring_slots_used=active_slots,
            total_h2d_bytes=total_h2d,
            total_d2h_bytes=total_d2h,
            peak_allocated_device_bytes=allocator.peak_bytes,
            max_vram_bytes=config.max_vram_bytes,
            wall_ms=wall_ms,
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            achieved_effective_gbs=_compute_effective_gbs(
                total_h2d, total_d2h, wall_ms
            ),
            overlap_efficiency=_compute_runtime_overlap(
                wall_ms, h2d_ms, compute_ms, d2h_ms, active_slots
            ),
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
        box_to_row, dof_shape, out_arr, memmap_used = (
            self._resolve_array_layout(src_values, out_values)
        )
        owned_selectors = [
            _box_ids_to_array_selector(ch.owned_boxes, box_to_row)
            for ch in self.plan.chunks
        ]
        halo_selectors = [
            _box_ids_to_array_selector(ch.halo_boxes, box_to_row)
            for ch in self.plan.chunks
        ]
        self._verify_disjoint_coverage(
            owned_selectors, int(src_values.shape[0])
        )

        loopty_ooc = (
            _try_import_loopty_ooc() if self.prefer_loopty_ooc else None
        )
        if loopty_ooc is not None:
            stats = self._run_via_loopty_ooc(
                loopty_ooc,
                src_values,
                out_arr,
                eval_chunk,
                owned_selectors,
                halo_selectors,
                dof_shape,
                zero_outputs,
                wait_for,
                memmap_used,
            )
        elif self.backend == "opencl":
            stats = self._run_builtin_opencl(
                src_values,
                out_arr,
                eval_chunk,
                owned_selectors,
                halo_selectors,
                dof_shape,
                zero_outputs,
                wait_for,
                memmap_used,
            )
        else:
            stats = self._run_builtin_cpu(
                src_values,
                out_arr,
                eval_chunk,
                owned_selectors,
                halo_selectors,
                dof_shape,
                zero_outputs,
                memmap_used,
            )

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


def _build_chunk_list1_contexts(
    plan: SubtreeChunkPlan,
) -> list[List1ChunkContext]:
    """Extract exact disjoint per-chunk List-1 pair contexts."""
    assert plan.traversal_plan is not None
    active_plan = plan.traversal_plan
    geom = active_plan.geometry

    all_t, all_s = active_plan.query_list1_pairs(queue=None)
    chunk_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
    for ch in plan.chunks:
        chunk_of_box[ch.owned_boxes] = ch.chunk_index

    n_chunks = plan.n_chunks
    if all_t.size > 0:
        pair_chunks = chunk_of_box[all_t]
        order = np.argsort(pair_chunks, kind="stable")
        sorted_t = all_t[order]
        sorted_s = all_s[order]
        counts = np.bincount(pair_chunks, minlength=n_chunks)
        offsets = np.zeros(n_chunks + 1, dtype=np.intp)
        np.cumsum(counts, out=offsets[1:])
    else:
        sorted_t = np.empty(0, dtype=np.int32)
        sorted_s = np.empty(0, dtype=np.int32)
        offsets = np.zeros(n_chunks + 1, dtype=np.intp)

    local_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
    contexts: list[List1ChunkContext] = []

    for ch in plan.chunks:
        cid = ch.chunk_index
        owned = ch.owned_boxes
        halo = ch.halo_boxes
        n_owned = ch.n_owned
        n_halo = ch.n_halo

        p0 = int(offsets[cid])
        p1 = int(offsets[cid + 1])
        t_boxes = np.ascontiguousarray(sorted_t[p0:p1], dtype=np.int32)
        s_boxes = np.ascontiguousarray(sorted_s[p0:p1], dtype=np.int32)

        # Map global box IDs to chunk-local indices [0, n_owned + n_halo).
        local_of_box[owned] = np.arange(n_owned, dtype=np.int32)
        if n_halo > 0:
            local_of_box[halo] = np.arange(
                n_owned, n_owned + n_halo, dtype=np.int32
            )

        local_t = np.ascontiguousarray(local_of_box[t_boxes], dtype=np.int32)
        local_s = np.ascontiguousarray(local_of_box[s_boxes], dtype=np.int32)
        if (t_boxes.size > 0) and (
            np.any(local_t < 0)
            or np.any(local_t >= n_owned)
            or np.any(local_s < 0)
        ):
            raise RuntimeError(
                f"chunk {cid}: List-1 pair references box outside "
                "owned union halo"
            )

        # Reset modified entries so stale mappings can never leak across chunks.
        local_of_box[owned] = -1
        if n_halo > 0:
            local_of_box[halo] = -1

        contexts.append(
            List1ChunkContext(
                chunk_spec=ch,
                geometry=geom,
                pair_target_boxes=t_boxes,
                pair_source_boxes=s_boxes,
                pair_local_targets=local_t,
                pair_local_sources=local_s,
                n_owned=n_owned,
                n_halo=n_halo,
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
    dofs_per_box = math.prod(dof_shape) if dof_shape else 1

    plan = plan_subtree_stream(
        geom,
        config=config,
        dofs_per_box=dofs_per_box,
        operator_bytes=operator_bytes,
        halo_scope="list1",
        traversal_plan=traversal_plan,
        queue=queue,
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
            return interaction_fn(
                ctx, src_dev, halo_src_dev, out_dev, q, wait_for
            )

        # Pairwise host interaction helper path (works on both CPU and OpenCL).
        if q is not None:
            import pyopencl as cl

            if wait_for:
                cl.wait_for_events(list(wait_for))
            src_host = src_dev.get(queue=q) if src_dev.size > 0 else np.empty(
                src_dev.shape, dtype=src_dev.dtype
            )
            halo_host = (
                halo_src_dev.get(queue=q)
                if halo_src_dev.size > 0
                else np.empty(halo_src_dev.shape, dtype=halo_src_dev.dtype)
            )
        else:
            src_host = src_dev
            halo_host = halo_src_dev

        combined = (
            np.concatenate([src_host, halo_host], axis=0)
            if halo_host.shape[0] > 0
            else src_host
        )
        out_host = np.zeros(out_dev.shape, dtype=out_dev.dtype)
        if ctx.pair_target_boxes.size > 0:
            pair_src = combined[ctx.pair_local_sources]
            if n_pos == 4:
                contrib = np.asarray(
                    interaction_fn(
                        geom,
                        ctx.pair_target_boxes,
                        ctx.pair_source_boxes,
                        pair_src,
                    ),
                    dtype=out_dev.dtype,
                )
            else:
                contrib = np.asarray(
                    interaction_fn(
                        ctx.pair_target_boxes,
                        ctx.pair_source_boxes,
                        pair_src,
                    ),
                    dtype=out_dev.dtype,
                )
            np.add.at(out_host, ctx.pair_local_targets, contrib)

        if q is not None:
            import pyopencl as cl

            if out_host.nbytes == 0:
                return cl.enqueue_marker(q)
            return cl.enqueue_copy(
                q, out_dev.data, out_host, is_blocking=False
            )
        np.copyto(out_dev, out_host)
        return None

    driver = OutOfCoreSubtreeDriver(
        plan,
        queue=queue,
        profile=profile,
        prefer_loopty_ooc=prefer_loopty_ooc,
    )
    out_arr, stats = driver.execute(
        src_values,
        _eval_chunk,
        out_values=out_values,
        zero_outputs=True,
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
