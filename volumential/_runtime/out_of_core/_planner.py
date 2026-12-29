# SPDX-License-Identifier: MIT
"""Chunk specifications, VRAM memory budget report, and Morton chunk planner."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential._runtime.out_of_core._config import (
    _VALID_HALO_SCOPES,
    HaloScope,
    SubtreeStreamConfig,
    SyntheticTreeGeometry,
    VRAMBudgetExceeded,
    _choose_initial_chunk_boxes,
    _device_max_mem_alloc_bytes,
    _require_int,
    _resolve_opencl_device,
)
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    SubtreeHaloSpec,
    TraversalPlan,
    build_traversal_plan,
    extract_subtree_halos,
)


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
    _runtime_cache: dict[str, Any] = field(
        default_factory=dict, repr=False, compare=False
    )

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
    clamped = tuple(min(domain_side, s) for s in sides)
    brick_vol = math.prod(clamped)
    expanded_vol = math.prod(min(domain_side, s + 2 * reach) for s in clamped)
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
    *,
    max_single_alloc_bytes: int | None = None,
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
    if max_single_alloc_bytes is not None and max_single_alloc_bytes > 0:
        max_field_bpb = max(n_input_fields, n_output_fields) * bytes_per_box
        max_boxes_upper = min(
            max_boxes_upper, max_single_alloc_bytes // max_field_bpb
        )
    if max_boxes_upper < config.min_boxes_per_chunk:
        raise VRAMBudgetExceeded(
            f"max_vram_bytes={config.max_vram_bytes} (operator={operator_bytes}, "
            f"n_ring_slots={config.n_ring_slots}, "
            f"max_single_alloc={max_single_alloc_bytes}) cannot fit even "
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
    target_chunks: int | None = None,
    queue: Any | None = None,
) -> SubtreeChunkPlan:
    """Analytically plan Morton chunks for a ``SyntheticTreeGeometry``."""
    n_leaves = geom.n_leaves
    device = _resolve_opencl_device(queue)
    max_single_alloc = _device_max_mem_alloc_bytes(device)
    chunk_bpb, halo_bpb, full_problem_bytes, usable_vram, max_boxes_upper = (
        _prepare_stream_budget(
            config,
            n_leaves,
            dofs_per_box,
            operator_bytes,
            n_input_fields,
            n_output_fields,
            max_single_alloc_bytes=max_single_alloc,
        )
    )
    single_field_bpb = max(n_input_fields, n_output_fields) * (
        dofs_per_box * config.precision_bytes
    )
    if (
        target_chunks is None
        and config.n_ring_slots * full_problem_bytes <= usable_vram
        and (
            max_single_alloc is None
            or n_leaves * single_field_bpb <= max_single_alloc
        )
    ):
        chosen_boxes = n_leaves
    else:
        init_upper = _choose_initial_chunk_boxes(
            n_leaves=n_leaves,
            max_boxes_upper=max_boxes_upper,
            min_boxes_per_chunk=config.min_boxes_per_chunk,
            chunk_bpb=chunk_bpb,
            full_problem_bytes=full_problem_bytes,
            n_ring_slots=config.n_ring_slots,
            target_chunks=target_chunks,
            queue=queue,
        )
        pow2_cand = 1 << (init_upper.bit_length() - 1)
        cand = (
            pow2_cand
            if target_chunks is None and pow2_cand >= config.min_boxes_per_chunk
            else init_upper
        )
        chosen_boxes = -1
        while cand >= config.min_boxes_per_chunk:
            h_est = _analytic_morton_halo_boxes(geom.dim, n_leaves, cand, halo_scope)
            rem = n_leaves % cand
            if rem > 0 and cand < n_leaves:
                h_est = max(
                    h_est,
                    _analytic_morton_halo_boxes(geom.dim, n_leaves, rem, halo_scope),
                )
            req = (
                config.n_ring_slots * (cand * chunk_bpb + h_est * halo_bpb)
                + operator_bytes
            )
            single_ok = max_single_alloc is None or (
                cand * single_field_bpb <= max_single_alloc
                and h_est * halo_bpb <= max_single_alloc
            )
            if req <= config.max_vram_bytes and single_ok:
                chosen_boxes = cand
                break
            if cand == config.min_boxes_per_chunk:
                break
            eff_req = req
            if max_single_alloc is not None and h_est * halo_bpb > max_single_alloc:
                halo_ratio = (h_est * halo_bpb) / float(max_single_alloc)
                eff_req = max(
                    eff_req, operator_bytes + math.ceil(usable_vram * halo_ratio)
                )
            cand = _shrink_chunk_candidate(
                cand,
                eff_req,
                operator_bytes,
                usable_vram,
                config.min_boxes_per_chunk,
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
    target_chunks: int | None = None,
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

    When ``target_chunks`` is omitted and ``queue`` targets a discrete GPU,
    selects an L2-friendly, pipeline-deep chunk count (typically ``16-32``
    chunks for multi-MiB working sets) while strictly preserving
    ``peak_vram_bytes <= config.max_vram_bytes``. On CPU / shared-DRAM
    devices, keeps larger chunks to minimize host-copy and halo overhead.
    """
    _require_int(dofs_per_box, "dofs_per_box", 1)
    _require_int(operator_bytes, "operator_bytes", 0)
    if target_chunks is not None:
        _require_int(target_chunks, "target_chunks", 1)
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
            target_chunks=target_chunks, queue=queue,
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

    device = _resolve_opencl_device(queue)
    max_single_alloc = _device_max_mem_alloc_bytes(device)
    chunk_bpb, halo_bpb, full_problem_bytes, usable_vram, max_boxes_upper = (
        _prepare_stream_budget(
            config,
            n_leaves,
            dofs_per_box,
            operator_bytes,
            n_input_fields,
            n_output_fields,
            max_single_alloc_bytes=max_single_alloc,
        )
    )
    single_field_bpb = max(n_input_fields, n_output_fields) * (
        dofs_per_box * config.precision_bytes
    )

    scopes = (
        ("list1", "list2", "list3", "list4")
        if halo_scope == "all"
        else (halo_scope,)
    )
    pairs_by_scope = {
        sc: getattr(active_plan, f"query_{sc}_pairs")(queue=None) for sc in scopes
    }
    ts = [t for t, _ in pairs_by_scope.values() if t.size > 0]
    ss = [s for _, s in pairs_by_scope.values() if s.size > 0]
    if len(ts) == 1:
        scope_t, scope_s = ts[0], ss[0]
    elif ts:
        scope_t, scope_s = np.concatenate(ts), np.concatenate(ss)
    else:
        scope_t = np.empty(0, dtype=np.int32)
        scope_s = np.empty(0, dtype=np.int32)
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

    cand = _choose_initial_chunk_boxes(
        n_leaves=n_leaves,
        max_boxes_upper=max_boxes_upper,
        min_boxes_per_chunk=config.min_boxes_per_chunk,
        chunk_bpb=chunk_bpb,
        full_problem_bytes=full_problem_bytes,
        n_ring_slots=config.n_ring_slots,
        target_chunks=target_chunks,
        queue=queue,
    )
    chosen_meta = None
    while cand >= config.min_boxes_per_chunk:
        attempt = _exact_req_bytes(cand)
        single_ok = max_single_alloc is None or (
            attempt[2] * single_field_bpb <= max_single_alloc
            and attempt[3] * halo_bpb <= max_single_alloc
        )
        if attempt[4] <= config.max_vram_bytes and single_ok:
            chosen_meta = attempt
            break
        if cand == config.min_boxes_per_chunk:
            break
        eff_req = attempt[4]
        if max_single_alloc is not None and attempt[3] * halo_bpb > max_single_alloc:
            halo_ratio = (attempt[3] * halo_bpb) / float(max_single_alloc)
            eff_req = max(
                eff_req, operator_bytes + math.ceil(usable_vram * halo_ratio)
            )
        cand = _shrink_chunk_candidate(
            cand, eff_req, operator_bytes, usable_vram,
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
        geom,
        box_ranges,
        plan=active_plan,
        ordering="morton",
        queue=None,
        scopes=scopes,
        precomputed_pairs=pairs_by_scope,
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
