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
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import suppress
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

# Discrete-GPU L2-friendly and pipeline-deep auto-chunking bounds.
_DISCRETE_GPU_MIN_WORKING_SET_BYTES = 8 * 1024 * 1024
_DISCRETE_GPU_MIN_CHUNK_BYTES = 512 * 1024
_DISCRETE_GPU_MIN_CHUNK_BOXES = 64
_DISCRETE_GPU_MIN_TARGET_CHUNKS = 16
_DISCRETE_GPU_MAX_TARGET_CHUNKS = 256
_DISCRETE_GPU_DEFAULT_L2_BYTES = 2 * 1024 * 1024


def _resolve_opencl_device(queue_or_ctx: Any | None) -> Any | None:
    """Return the OpenCL ``Device`` for a command queue, context, or device."""
    if queue_or_ctx is None:
        return None
    dev = getattr(queue_or_ctx, "device", None)
    if dev is not None:
        return dev
    devs = getattr(queue_or_ctx, "devices", None)
    if devs:
        return devs[0]
    if hasattr(queue_or_ctx, "type") and hasattr(queue_or_ctx, "global_mem_size"):
        return queue_or_ctx
    return None


def _is_discrete_gpu_device(device: Any | None) -> bool:
    """Return ``True`` when *device* is an OpenCL discrete (non-unified) GPU."""
    if device is None:
        return False
    try:
        import pyopencl as cl

        dev_type = int(getattr(device, "type", 0))
        is_gpu = bool(dev_type & int(cl.device_type.GPU))
        if not is_gpu:
            return False
        return not bool(getattr(device, "host_unified_memory", False))
    except Exception:
        return False


def _is_cpu_opencl_device(device: Any | None) -> bool:
    """Return ``True`` when *device* is an OpenCL CPU device (shared DRAM)."""
    if device is None:
        return False
    try:
        import pyopencl as cl

        dev_type = int(getattr(device, "type", 0))
        return bool(dev_type & int(cl.device_type.CPU)) and not bool(
            dev_type & int(cl.device_type.GPU)
        )
    except Exception:
        return False


def _device_l2_cache_bytes(device: Any | None) -> int:
    """Return device global L2 cache size in bytes (with a safe fallback)."""
    if device is None:
        return _DISCRETE_GPU_DEFAULT_L2_BYTES
    try:
        val = int(getattr(device, "global_mem_cache_size", 0) or 0)
        if val > 0:
            return val
    except Exception:
        pass
    return _DISCRETE_GPU_DEFAULT_L2_BYTES


def _device_max_mem_alloc_bytes(device: Any | None) -> int | None:
    """Return single-buffer ``CL_DEVICE_MAX_MEM_ALLOC_SIZE`` limit, or ``None``."""
    if device is None:
        return None
    try:
        val = int(getattr(device, "max_mem_alloc_size", 0) or 0)
        if val > 0:
            return val
    except Exception:
        pass
    return None


def _choose_initial_chunk_boxes(
    *,
    n_leaves: int,
    max_boxes_upper: int,
    min_boxes_per_chunk: int,
    chunk_bpb: int,
    full_problem_bytes: int,
    n_ring_slots: int,
    target_chunks: int | None,
    queue: Any | None,
) -> int:
    """Select initial chunk size in leaf boxes before exact VRAM cap check.

    When *target_chunks* is explicitly supplied, targets approximately
    *target_chunks* chunks while strictly respecting ``max_boxes_upper`` and
    ``min_boxes_per_chunk``.

    Otherwise, on discrete GPUs with multi-slot streaming active and a
    working set above the minimum threshold, chooses an L2-friendly,
    pipeline-deep Morton subtree size (typically 16--32 chunks) to maximize
    L2 cache reuse and 3-queue ``H2D || Compute || D2H`` overlap while never
    over-fragmenting tiny trees or shared-DRAM CPU runs.
    """
    if target_chunks is not None:
        _require_int(target_chunks, "target_chunks", 1)
        desired = max(min_boxes_per_chunk, math.ceil(n_leaves / target_chunks))
        return min(max_boxes_upper, desired)

    device = _resolve_opencl_device(queue)
    if (
        not _is_discrete_gpu_device(device)
        or n_ring_slots < 2
        or max_boxes_upper >= n_leaves
        or full_problem_bytes < _DISCRETE_GPU_MIN_WORKING_SET_BYTES
    ):
        return max_boxes_upper

    l2_bytes = _device_l2_cache_bytes(device)
    target_chunk_bytes = min(
        64 * 1024 * 1024, max(8 * 1024 * 1024, 4 * l2_bytes)
    )
    raw_chunks = math.ceil(full_problem_bytes / float(target_chunk_bytes))
    desired_chunks = max(
        _DISCRETE_GPU_MIN_TARGET_CHUNKS,
        min(_DISCRETE_GPU_MAX_TARGET_CHUNKS, raw_chunks),
    )
    min_boxes_floor = max(
        min_boxes_per_chunk,
        _DISCRETE_GPU_MIN_CHUNK_BOXES,
        math.ceil(_DISCRETE_GPU_MIN_CHUNK_BYTES / float(max(1, chunk_bpb))),
    )
    raw_boxes = max(min_boxes_floor, math.ceil(n_leaves / float(desired_chunks)))
    if raw_boxes > min_boxes_floor and raw_boxes > 1:
        pow2 = 1 << (raw_boxes.bit_length() - 1)
        if (
            pow2 >= min_boxes_floor
            and math.ceil(n_leaves / float(pow2)) <= _DISCRETE_GPU_MAX_TARGET_CHUNKS
        ):
            raw_boxes = pow2
    return min(max_boxes_upper, raw_boxes)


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
    in_flight_d2h_refs: list[Any] = field(default_factory=list)
    pending_commit: tuple[np.ndarray, np.ndarray | slice] | None = None
    pinned_src_buf: Any = None
    pinned_src_mapped: np.ndarray | None = None
    pinned_halo_buf: Any = None
    pinned_halo_mapped: np.ndarray | None = None
    pinned_out_buf: Any = None
    pinned_out_mapped: np.ndarray | None = None
    host_src_stage: np.ndarray | None = None
    host_halo_stage: np.ndarray | None = None
    host_out_stage: np.ndarray | None = None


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
    pinned_staging_used: bool = False
    zero_outputs_used: bool = True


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
        import loopty.pipeline.out_of_core as loopty_ooc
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
        # A freshly created mode='w+' memmap file is OS-guaranteed zero-filled;
        # avoid eager mm[...] = 0 + flush() which faults the entire multi-GiB
        # file into host page cache before streaming even starts.
        mm = np.memmap(mm_path, dtype=dtype, mode="w+", shape=shape)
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


def _fill_staging_view(
    arr: np.ndarray,
    selector: np.ndarray | slice,
    dst_view: np.ndarray,
) -> None:
    """Copy ``arr[selector]`` directly into pre-allocated *dst_view*."""
    if dst_view.size == 0:
        return
    if isinstance(selector, slice):
        np.copyto(dst_view, arr[selector])
    else:
        np.take(arr, selector, axis=0, out=dst_view)


def _unmap_pinned_array(mapped: np.ndarray | None, queue: Any | None) -> None:
    """Safely release a PyOpenCL mapped host buffer view."""
    if mapped is None:
        return
    base = getattr(mapped, "base", None)
    release_fn = getattr(base, "release", None)
    if callable(release_fn):
        try:
            if queue is not None:
                release_fn(queue=queue)
            else:
                release_fn()
        except Exception:
            with suppress(Exception):
                release_fn()


def _release_pinned_cleanup_list(
    pinned_refs: list[tuple[Any, np.ndarray]],
) -> None:
    """Unmap and clear a list of ``(queue, mapped_array)`` pinned views."""
    while pinned_refs:
        q, mapped = pinned_refs.pop()
        _unmap_pinned_array(mapped, q)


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
    pinned_staging_used: bool = False,
    zero_outputs_used: bool = True,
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
        pinned_staging_used=pinned_staging_used,
        zero_outputs_used=zero_outputs_used,
    )


def _allocate_ring_slots(
    plan: SubtreeChunkPlan,
    *,
    context: Any | None = None,
    h2d_queue: Any | None = None,
    d2h_queue: Any | None = None,
    pinned_staging: bool = False,
    pinned_cleanup_refs: list[tuple[Any, np.ndarray]] | None = None,
) -> tuple[TrackedDeviceAllocator, list[RingSlot], int, bool]:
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

    pinned_active = False
    if (
        context is not None
        and pinned_staging
        and h2d_queue is not None
        and d2h_queue is not None
    ):
        import pyopencl as cl

        mf = cl.mem_flags
        mp = cl.map_flags
        local_refs: list[tuple[Any, np.ndarray]] = []
        try:
            for slot in slots:
                if max_src > 0:
                    ps_buf = cl.Buffer(
                        context, mf.READ_ONLY | mf.ALLOC_HOST_PTR, size=max_src
                    )
                    ps_map, _ = cl.enqueue_map_buffer(
                        h2d_queue,
                        ps_buf,
                        mp.WRITE,
                        0,
                        (max_src,),
                        np.dtype(np.uint8),
                        is_blocking=True,
                    )
                    slot.pinned_src_buf = ps_buf
                    slot.pinned_src_mapped = ps_map
                    local_refs.append((h2d_queue, ps_map))

                    po_buf = cl.Buffer(
                        context, mf.WRITE_ONLY | mf.ALLOC_HOST_PTR, size=max_src
                    )
                    po_map, _ = cl.enqueue_map_buffer(
                        d2h_queue,
                        po_buf,
                        mp.READ,
                        0,
                        (max_src,),
                        np.dtype(np.uint8),
                        is_blocking=True,
                    )
                    slot.pinned_out_buf = po_buf
                    slot.pinned_out_mapped = po_map
                    local_refs.append((d2h_queue, po_map))

                if max_halo > 0:
                    ph_buf = cl.Buffer(
                        context, mf.READ_ONLY | mf.ALLOC_HOST_PTR, size=max_halo
                    )
                    ph_map, _ = cl.enqueue_map_buffer(
                        h2d_queue,
                        ph_buf,
                        mp.WRITE,
                        0,
                        (max_halo,),
                        np.dtype(np.uint8),
                        is_blocking=True,
                    )
                    slot.pinned_halo_buf = ph_buf
                    slot.pinned_halo_mapped = ph_map
                    local_refs.append((h2d_queue, ph_map))

            pinned_active = True
            if pinned_cleanup_refs is not None:
                pinned_cleanup_refs.extend(local_refs)
        except Exception:
            _release_pinned_cleanup_list(local_refs)
            for slot in slots:
                slot.pinned_src_buf = None
                slot.pinned_src_mapped = None
                slot.pinned_halo_buf = None
                slot.pinned_halo_mapped = None
                slot.pinned_out_buf = None
                slot.pinned_out_mapped = None
            pinned_active = False

    if context is not None and not pinned_active:
        for slot in slots:
            if max_src > 0:
                slot.host_src_stage = np.empty(max_src, dtype=np.uint8)
                slot.host_out_stage = np.empty(max_src, dtype=np.uint8)
            if max_halo > 0:
                slot.host_halo_stage = np.empty(max_halo, dtype=np.uint8)

    return allocator, slots, bpb, pinned_active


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
        prefer_loopty_ooc: bool = False,
        pinned_staging: bool | None = None,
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
            plan.config.max_vram_bytes, operator_bytes=plan.operator_bytes
        )
        self._selector_cache: dict[
            int,
            tuple[
                np.ndarray | None,
                list[np.ndarray | slice],
                list[np.ndarray | slice],
            ],
        ] = {}
        self._cl_slots: list[RingSlot] | None = None
        self._cl_allocator: TrackedDeviceAllocator | None = None
        self._cl_bpb: int = 0
        self._cpu_slots: list[RingSlot] | None = None
        self._cpu_allocator: TrackedDeviceAllocator | None = None
        self._cpu_bpb: int = 0
        self._loopty_partition: Any = None
        self._loopty_stream: Any = None
        self._loopty_adapter: _LooptyRunnerAdapter | None = None
        self._pinned_cleanup_refs: list[tuple[Any, np.ndarray]] = []
        self._finalizer = weakref.finalize(
            self, _release_pinned_cleanup_list, self._pinned_cleanup_refs
        )
        self._closed = False

        if queue is not None:
            import pyopencl as cl

            props: Any = (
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

        self._is_discrete_gpu = _is_discrete_gpu_device(self._device)
        self._is_cpu_opencl = _is_cpu_opencl_device(self._device)
        if pinned_staging is None:
            self._use_pinned_staging = bool(
                self._compute_queue is not None and self._is_discrete_gpu
            )
        else:
            self._use_pinned_staging = bool(
                pinned_staging and self._compute_queue is not None
            )
        self._pinned_active = False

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

    @property
    def pinned_staging(self) -> bool:
        """Return ``True`` if ``CL_MEM_ALLOC_HOST_PTR`` staging is enabled."""
        return self._use_pinned_staging

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after ``close()`` has released cached ring resources."""
        return self._closed

    def close(self) -> None:
        """Release cached OpenCL ring buffers and unmap any pinned staging views."""
        if self._closed:
            return
        self._closed = True
        _release_pinned_cleanup_list(self._pinned_cleanup_refs)
        if self._cl_slots is not None:
            for slot in self._cl_slots:
                slot.in_flight_host_refs.clear()
                slot.in_flight_d2h_refs.clear()
                slot.h2d_events.clear()
                slot.compute_event = None
                slot.d2h_event = None
                slot.pending_commit = None
                slot.pinned_src_buf = None
                slot.pinned_src_mapped = None
                slot.pinned_halo_buf = None
                slot.pinned_halo_mapped = None
                slot.pinned_out_buf = None
                slot.pinned_out_mapped = None
                slot.host_src_stage = None
                slot.host_halo_stage = None
                slot.host_out_stage = None
                slot.src_buf = None
                slot.halo_buf = None
                slot.out_buf = None
            self._cl_slots = None
        self._cl_allocator = None
        self._cpu_slots = None
        self._cpu_allocator = None
        self._loopty_stream = None
        self._loopty_adapter = None
        self._loopty_partition = None
        self._pinned_active = False

    def __enter__(self) -> OutOfCoreSubtreeDriver:
        """Enter context-manager scope returning this driver."""
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        """Exit context-manager scope and release cached ring resources."""
        self.close()

    def _get_cached_selectors(
        self, n_rows: int
    ) -> tuple[
        np.ndarray | None,
        list[np.ndarray | slice],
        list[np.ndarray | slice],
    ]:
        """Return cached ``(box_to_row, owned_selectors, halo_selectors)``."""
        cached = self._selector_cache.get(n_rows)
        if cached is not None:
            return cached
        assert self.plan.traversal_plan is not None
        geom = self.plan.traversal_plan.geometry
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
        owned_selectors = [
            _box_ids_to_array_selector(ch.owned_boxes, box_to_row)
            for ch in self.plan.chunks
        ]
        halo_selectors = [
            _box_ids_to_array_selector(ch.halo_boxes, box_to_row)
            for ch in self.plan.chunks
        ]
        self._verify_disjoint_coverage(owned_selectors, n_rows)
        entry = (box_to_row, owned_selectors, halo_selectors)
        self._selector_cache[n_rows] = entry
        return entry

    def _ensure_opencl_ring(
        self,
    ) -> tuple[TrackedDeviceAllocator, list[RingSlot], int, bool]:
        """Lazily allocate and reuse OpenCL device and pinned staging ring slots."""
        if self._closed:
            self._closed = False
        if self._cl_slots is not None and self._cl_allocator is not None:
            return (
                self._cl_allocator,
                self._cl_slots,
                self._cl_bpb,
                self._pinned_active,
            )
        allocator, slots, bpb, pinned_active = _allocate_ring_slots(
            self.plan,
            context=self._context,
            h2d_queue=self._h2d_queue,
            d2h_queue=self._d2h_queue,
            pinned_staging=self._use_pinned_staging,
            pinned_cleanup_refs=self._pinned_cleanup_refs,
        )
        self._cl_allocator = allocator
        self._cl_slots = slots
        self._cl_bpb = bpb
        self._pinned_active = pinned_active
        self._allocator = allocator
        return allocator, slots, bpb, pinned_active

    def _ensure_cpu_ring(
        self,
    ) -> tuple[TrackedDeviceAllocator, list[RingSlot], int]:
        """Lazily allocate and reuse host CPU ring slots."""
        if self._closed:
            self._closed = False
        if self._cpu_slots is not None and self._cpu_allocator is not None:
            return self._cpu_allocator, self._cpu_slots, self._cpu_bpb
        allocator, slots, bpb, _ = _allocate_ring_slots(self.plan, context=None)
        self._cpu_allocator = allocator
        self._cpu_slots = slots
        self._cpu_bpb = bpb
        self._allocator = allocator
        return allocator, slots, bpb

    def _resolve_array_layout(
        self, src_values: np.ndarray, out_values: np.ndarray | None
    ) -> tuple[
        list[np.ndarray | slice],
        list[np.ndarray | slice],
        tuple[int, ...],
        np.ndarray,
        bool,
    ]:
        """Validate host arrays and resolve cached box-ID -> row selectors."""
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

        n_rows = int(src_values.shape[0])
        _, owned_selectors, halo_selectors = self._get_cached_selectors(n_rows)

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
        return owned_selectors, halo_selectors, dof_shape, out_arr, memmap_used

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
        if self._loopty_partition is None:
            chunk_specs = [
                loopty_ooc.ChunkSpec(
                    chunk_id=ch.chunk_index, write_start=ch.start, write_end=ch.end
                )
                for ch in self.plan.chunks
            ]
            total_leaves = sum(ch.n_owned for ch in self.plan.chunks)
            self._loopty_partition = loopty_ooc.ChunkPartition(
                chunks=tuple(chunk_specs),
                total_size=total_leaves,
                fact=loopty_ooc.verify_partition(
                    chunk_specs, total_leaves, owner="volumential_ooc"
                ),
            )
        partition = self._loopty_partition

        if self._loopty_stream is None or self._loopty_adapter is None:
            self._loopty_adapter = _LooptyRunnerAdapter(
                eval_chunk, is_opencl=(self.backend == "opencl")
            )
            self._loopty_stream = loopty_ooc.OutOfCoreStream(
                self._loopty_adapter,
                backend=self.backend,
                queue=self._compute_queue,
                h2d_queue=self._h2d_queue,
                d2h_queue=self._d2h_queue,
                ring_depth=active_slots,
                max_vram_bytes=config.max_vram_bytes - self.plan.operator_bytes,
                pinned=self._use_pinned_staging,
                profile=self.profile,
            )
        else:
            self._loopty_adapter._eval_chunk = eval_chunk
        stream = self._loopty_stream

        def _load_inputs(l_chunk: Any) -> dict[str, np.ndarray]:
            cid = int(l_chunk.chunk_id)
            return {
                "src_dev": _gather_host_contiguous(src_values, owned_selectors[cid]),
                "halo_src_dev": _gather_host_contiguous(
                    src_values, halo_selectors[cid]
                ),
            }

        # Use direct output array mapping when selectors match Morton slices.
        direct_out_aligned = (
            not isinstance(out_arr, np.memmap)
            and out_arr.flags.c_contiguous
            and bool(out_arr.flags["W"])
            and all(
                isinstance(sel, slice) and sel == slice(ch.start, ch.end)
                for sel, ch in zip(owned_selectors, self.plan.chunks, strict=True)
            )
        )

        def _commit_output(l_chunk: Any, host_map: dict[str, np.ndarray]) -> None:
            _commit_to_output(
                out_arr, owned_selectors[int(l_chunk.chunk_id)], host_map["out_dev"]
            )

        run_kwargs: dict[str, Any] = {
            "inputs": _load_inputs,
            "step_kwargs": [{"chunk_spec": ch} for ch in self.plan.chunks],
            "zero_outputs": zero_outputs,
            "wait_for": wait_for or (),
        }
        if direct_out_aligned:
            run_kwargs["outputs"] = {"out_dev": out_arr}
        else:
            run_kwargs["output_specs"] = {"out_dev": (dof_shape, src_values.dtype)}
            run_kwargs["output_sink"] = _commit_output

        try:
            looc_stats = stream.run(partition, **run_kwargs)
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
            pinned_staging_used=bool(
                self.backend == "opencl" and self._use_pinned_staging
            ),
            zero_outputs_used=zero_outputs,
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
        allocator, slots, bytes_per_box = self._ensure_cpu_ring()
        dt = src_values.dtype

        total_h2d = total_d2h = 0
        h2d_ms = compute_ms = d2h_ms = 0.0
        t_wall_start = time.perf_counter()

        for c_idx, ch in enumerate(plan.chunks):
            slot = slots[c_idx % active_slots]

            t0 = time.perf_counter()
            src_shape = (ch.n_owned, *dof_shape)
            src_nbytes = ch.n_owned * bytes_per_box
            src_view = slot.src_buf[:src_nbytes].view(dt).reshape(src_shape)
            if src_nbytes > 0:
                _fill_staging_view(src_values, owned_selectors[c_idx], src_view)
                total_h2d += src_nbytes

            halo_nbytes = ch.n_halo * bytes_per_box
            if halo_nbytes > 0:
                halo_view = (
                    slot.halo_buf[:halo_nbytes]
                    .view(dt)
                    .reshape((ch.n_halo, *dof_shape))
                )
                _fill_staging_view(src_values, halo_selectors[c_idx], halo_view)
                total_h2d += halo_nbytes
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
            pinned_staging_used=False,
            zero_outputs_used=zero_outputs,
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

        assert self._context is not None
        assert self._compute_queue is not None
        assert self._h2d_queue is not None
        assert self._d2h_queue is not None
        ctx: Any = self._context
        q_compute: Any = self._compute_queue
        q_h2d: Any = self._h2d_queue
        q_d2h: Any = self._d2h_queue
        _ = (ctx, q_compute, q_h2d, q_d2h)

        plan = self.plan
        active_slots = plan.active_ring_slots
        allocator, slots, bytes_per_box, pinned_active = self._ensure_opencl_ring()
        dt = src_values.dtype

        for slot in slots:
            slot.h2d_events.clear()
            slot.compute_event = None
            slot.d2h_event = None
            slot.in_flight_host_refs.clear()
            slot.in_flight_d2h_refs.clear()
            slot.pending_commit = None

        can_zero_copy_cpu = bool(
            self._is_cpu_opencl
            and not pinned_active
            and not isinstance(src_values, np.memmap)
            and not isinstance(out_arr, np.memmap)
            and not np.shares_memory(src_values, out_arr)
        )

        init_wait = [ev for ev in (wait_for or ()) if ev is not None]
        all_h2d_evs: list[Any] = []
        all_compute_evs: list[Any] = []
        all_d2h_evs: list[Any] = []
        total_h2d = total_d2h = 0
        host_h2d_ms = host_compute_ms = host_d2h_ms = 0.0
        prev_compute_ev: Any = None

        def _commit_slot_d2h(slot: RingSlot) -> None:
            if slot.d2h_event is not None:
                cl.wait_for_events([slot.d2h_event])
            if slot.pending_commit is not None:
                stage_arr, dst_sel = slot.pending_commit
                _commit_to_output(out_arr, dst_sel, stage_arr)
                slot.pending_commit = None
            slot.in_flight_d2h_refs.clear()

        t_wall_start = time.perf_counter()

        for c_idx, ch in enumerate(plan.chunks):
            slot = slots[c_idx % active_slots]

            # Stage 1: Async H2D on q_h2d (only waits for previous H2D/Compute on
            # this slot, NEVER stalling on previous D2H so H2D || D2H overlaps!).
            t_h0 = time.perf_counter()
            if c_idx >= active_slots:
                if can_zero_copy_cpu:
                    prev_evs = [
                        ev
                        for ev in (*slot.h2d_events, slot.compute_event)
                        if ev is not None
                    ]
                    if prev_evs:
                        cl.wait_for_events(prev_evs)
                elif slot.h2d_events:
                    cl.wait_for_events(slot.h2d_events)
                slot.in_flight_host_refs.clear()
                slot.h2d_events.clear()

            h2d_wait: list[Any] = (
                [slot.compute_event]
                if c_idx >= active_slots and slot.compute_event is not None
                else (list(init_wait) if c_idx == 0 and init_wait else [])
            )

            owned_sel = owned_selectors[c_idx]
            halo_sel = halo_selectors[c_idx]
            src_shape = (ch.n_owned, *dof_shape)
            halo_shape = (ch.n_halo, *dof_shape)
            src_nbytes = ch.n_owned * bytes_per_box
            halo_nbytes = ch.n_halo * bytes_per_box

            step_h2d_evs: list[Any] = []
            src_dev_buf: Any = slot.src_buf if src_nbytes > 0 else None
            halo_dev_buf: Any = slot.halo_buf if halo_nbytes > 0 else None

            if pinned_active:
                if src_nbytes > 0 and slot.pinned_src_mapped is not None:
                    p_src = slot.pinned_src_mapped[:src_nbytes]
                    _fill_staging_view(
                        src_values, owned_sel, p_src.view(dt).reshape(src_shape)
                    )
                    ev = cl.enqueue_copy(
                        self._h2d_queue,
                        slot.src_buf,
                        p_src,
                        is_blocking=False,
                        wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    total_h2d += src_nbytes
                if halo_nbytes > 0 and slot.pinned_halo_mapped is not None:
                    p_halo = slot.pinned_halo_mapped[:halo_nbytes]
                    _fill_staging_view(
                        src_values, halo_sel, p_halo.view(dt).reshape(halo_shape)
                    )
                    ev = cl.enqueue_copy(
                        self._h2d_queue,
                        slot.halo_buf,
                        p_halo,
                        is_blocking=False,
                        wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    total_h2d += halo_nbytes
            elif can_zero_copy_cpu:
                # Shared-DRAM CPU OpenCL: avoid host->device memcpy by wrapping
                # contiguous source slices and reusable halo staging directly.
                ro_host = cl.mem_flags.READ_ONLY | cl.mem_flags.USE_HOST_PTR
                if src_nbytes > 0:
                    if (
                        isinstance(owned_sel, slice)
                        and src_values[owned_sel].flags.c_contiguous
                    ):
                        host_src = src_values[owned_sel]
                    else:
                        assert slot.host_src_stage is not None
                        host_src = (
                            slot.host_src_stage[:src_nbytes]
                            .view(dt)
                            .reshape(src_shape)
                        )
                        _fill_staging_view(src_values, owned_sel, host_src)
                    src_dev_buf = cl.Buffer(self._context, ro_host, hostbuf=host_src)
                    slot.in_flight_host_refs.extend((host_src, src_dev_buf))
                    total_h2d += src_nbytes
                if halo_nbytes > 0:
                    assert slot.host_halo_stage is not None
                    host_halo = (
                        slot.host_halo_stage[:halo_nbytes]
                        .view(dt)
                        .reshape(halo_shape)
                    )
                    _fill_staging_view(src_values, halo_sel, host_halo)
                    halo_dev_buf = cl.Buffer(
                        self._context, ro_host, hostbuf=host_halo
                    )
                    slot.in_flight_host_refs.extend((host_halo, halo_dev_buf))
                    total_h2d += halo_nbytes
                ev = cl.enqueue_marker(self._h2d_queue, wait_for=h2d_wait or None)
                step_h2d_evs.append(ev)
            else:
                if src_nbytes > 0:
                    if (
                        isinstance(owned_sel, slice)
                        and not isinstance(src_values, np.memmap)
                        and src_values[owned_sel].flags.c_contiguous
                    ):
                        host_src = src_values[owned_sel]
                        src_bytes_arg = host_src.ravel()
                        slot.in_flight_host_refs.append(host_src)
                    else:
                        assert slot.host_src_stage is not None
                        src_bytes_arg = slot.host_src_stage[:src_nbytes]
                        _fill_staging_view(
                            src_values,
                            owned_sel,
                            src_bytes_arg.view(dt).reshape(src_shape),
                        )
                    ev = cl.enqueue_copy(
                        self._h2d_queue,
                        slot.src_buf,
                        src_bytes_arg,
                        is_blocking=False,
                        wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    total_h2d += src_nbytes
                if halo_nbytes > 0:
                    assert slot.host_halo_stage is not None
                    halo_bytes_arg = slot.host_halo_stage[:halo_nbytes]
                    _fill_staging_view(
                        src_values,
                        halo_sel,
                        halo_bytes_arg.view(dt).reshape(halo_shape),
                    )
                    ev = cl.enqueue_copy(
                        self._h2d_queue,
                        slot.halo_buf,
                        halo_bytes_arg,
                        is_blocking=False,
                        wait_for=h2d_wait or None,
                    )
                    step_h2d_evs.append(ev)
                    all_h2d_evs.append(ev)
                    total_h2d += halo_nbytes

            if step_h2d_evs:
                self._h2d_queue.flush()
            slot.h2d_events = step_h2d_evs
            host_h2d_ms += (time.perf_counter() - t_h0) * 1.0e3

            # Stage 2: Async Compute on q_compute waiting on H2D[c] & D2H[c - R]
            t_c0 = time.perf_counter()
            out_shape = (ch.n_owned, *dof_shape)
            out_nbytes = ch.n_owned * bytes_per_box
            dst_sel = owned_sel
            direct_dma = (
                isinstance(dst_sel, slice)
                and isinstance(out_arr, np.ndarray)
                and not isinstance(out_arr, np.memmap)
                and out_arr[dst_sel].flags.c_contiguous
                and bool(out_arr[dst_sel].flags["W"])
            )
            use_zero_copy_out = bool(
                can_zero_copy_cpu and direct_dma and out_nbytes > 0
            )
            if use_zero_copy_out:
                out_slice_ref = out_arr[dst_sel]
                out_dev_buf: Any = cl.Buffer(
                    self._context,
                    cl.mem_flags.READ_WRITE | cl.mem_flags.USE_HOST_PTR,
                    hostbuf=out_slice_ref,
                )
            else:
                out_slice_ref = None
                out_dev_buf = slot.out_buf if out_nbytes > 0 else None

            out_ready_wait: list[Any] = []
            if prev_compute_ev is not None:
                out_ready_wait.append(prev_compute_ev)
            if c_idx >= active_slots and slot.d2h_event is not None:
                out_ready_wait.append(slot.d2h_event)
            elif c_idx == 0 and init_wait and not step_h2d_evs:
                out_ready_wait.extend(init_wait)

            compute_wait: list[Any] = list(step_h2d_evs)
            if zero_outputs and out_nbytes > 0 and out_dev_buf is not None:
                # Zero-fill only depends on prior D2H/Compute, so it overlaps H2D[c].
                ev_fill = cl.enqueue_fill_buffer(
                    self._compute_queue,
                    out_dev_buf,
                    np.uint8(0),
                    0,
                    out_nbytes,
                    wait_for=out_ready_wait or None,
                )
                compute_wait.append(ev_fill)
            else:
                compute_wait.extend(out_ready_wait)

            src_dev = cla.Array(
                self._compute_queue, src_shape, dt, data=src_dev_buf
            )
            halo_dev = cla.Array(
                self._compute_queue, halo_shape, dt, data=halo_dev_buf
            )
            out_dev = cla.Array(
                self._compute_queue, out_shape, dt, data=out_dev_buf
            )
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
            if c_idx >= active_slots:
                _commit_slot_d2h(slot)

            if out_nbytes > 0:
                if use_zero_copy_out:
                    ev_d2h = cl.enqueue_marker(
                        self._d2h_queue, wait_for=[ev_compute]
                    )
                    self._d2h_queue.flush()
                    slot.d2h_event = ev_d2h
                    slot.pending_commit = None
                    slot.in_flight_d2h_refs.extend((out_slice_ref, out_dev_buf))
                    total_d2h += out_nbytes
                elif pinned_active and slot.pinned_out_mapped is not None:
                    p_out = slot.pinned_out_mapped[:out_nbytes]
                    ev_d2h = cl.enqueue_copy(
                        self._d2h_queue,
                        p_out,
                        slot.out_buf,
                        is_blocking=False,
                        wait_for=[ev_compute],
                    )
                    self._d2h_queue.flush()
                    slot.d2h_event = ev_d2h
                    slot.pending_commit = (
                        p_out.view(dt).reshape(out_shape),
                        dst_sel,
                    )
                    all_d2h_evs.append(ev_d2h)
                    total_d2h += out_nbytes
                else:
                    if direct_dma:
                        dma_dst = out_arr[dst_sel]
                        dma_arg = dma_dst.ravel()
                        slot.pending_commit = None
                        slot.in_flight_d2h_refs.append(dma_dst)
                    else:
                        assert slot.host_out_stage is not None
                        dma_arg = slot.host_out_stage[:out_nbytes]
                        slot.pending_commit = (
                            dma_arg.view(dt).reshape(out_shape),
                            dst_sel,
                        )
                    ev_d2h = cl.enqueue_copy(
                        self._d2h_queue,
                        dma_arg,
                        slot.out_buf,
                        is_blocking=False,
                        wait_for=[ev_compute],
                    )
                    self._d2h_queue.flush()
                    slot.d2h_event = ev_d2h
                    all_d2h_evs.append(ev_d2h)
                    total_d2h += out_nbytes
            else:
                slot.d2h_event = ev_compute
                slot.pending_commit = None
            host_d2h_ms += (time.perf_counter() - t_d0) * 1.0e3

        for c_tail in range(max(0, plan.n_chunks - active_slots), plan.n_chunks):
            tail_slot = slots[c_tail % active_slots]
            _commit_slot_d2h(tail_slot)
            tail_evs = [
                ev
                for ev in (*tail_slot.h2d_events, tail_slot.compute_event)
                if ev is not None
            ]
            if tail_evs:
                cl.wait_for_events(tail_evs)
            tail_slot.in_flight_host_refs.clear()
            tail_slot.h2d_events.clear()
        if isinstance(out_arr, np.memmap):
            out_arr.flush()

        wall_ms = (time.perf_counter() - t_wall_start) * 1.0e3

        def _stage_prof_ms(evs: list[Any], fallback: float) -> tuple[float, bool]:
            if not self.profile or not evs:
                return fallback, False
            ts = [_event_elapsed_ms(ev) for ev in evs]
            if all(v is not None for v in ts):
                return float(sum(v for v in ts if v is not None)), True
            return fallback, False

        h2d_ms, h2d_prof = _stage_prof_ms(all_h2d_evs, host_h2d_ms)
        compute_ms, comp_prof = _stage_prof_ms(all_compute_evs, host_compute_ms)
        d2h_ms, d2h_prof = _stage_prof_ms(all_d2h_evs, host_d2h_ms)
        prof_ok = bool(comp_prof or (h2d_prof and d2h_prof))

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
            device_profiling_used=prof_ok,
            memmap_used=memmap_used,
            pinned_staging_used=pinned_active,
            zero_outputs_used=zero_outputs,
        )

    def execute(
        self,
        src_values: np.ndarray,
        eval_chunk: Callable[..., Any],
        *,
        out_values: np.ndarray | None = None,
        zero_outputs: bool | None = None,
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
            invoking ``eval_chunk``. When ``False``, skip redundant zero-fills
            (safe when ``eval_chunk`` completely overwrites ``out_dev``). When
            ``None`` (default), skips zero-fills only if ``eval_chunk`` sets
            ``overwrites_output = True`` and otherwise zero-fills safely.
        wait_for:
            Optional initial OpenCL events to wait on before chunk 0.
        """
        owned_selectors, halo_selectors, dof_shape, out_arr, memmap_used = (
            self._resolve_array_layout(src_values, out_values)
        )
        if zero_outputs is None:
            resolved_zero = not bool(
                getattr(eval_chunk, "overwrites_output", False)
            )
        else:
            resolved_zero = bool(zero_outputs)

        loopty_ooc = _try_import_loopty_ooc() if self.prefer_loopty_ooc else None
        common = (
            src_values, out_arr, eval_chunk, owned_selectors, halo_selectors,
            dof_shape, resolved_zero,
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


def _build_chunk_list1_contexts(
    plan: SubtreeChunkPlan,
    *,
    list1_pairs: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[List1ChunkContext]:
    """Extract exact disjoint per-chunk List-1 pair contexts."""
    assert plan.traversal_plan is not None
    active_plan = plan.traversal_plan
    geom = active_plan.geometry
    if list1_pairs is not None:
        all_t, all_s = list1_pairs
    else:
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


@dataclass
class _CachedList1Bundle:
    """Cached plan, List-1 chunk contexts, and ring driver for a geometry."""

    plan: SubtreeChunkPlan
    list1_contexts: tuple[List1ChunkContext, ...]
    driver: OutOfCoreSubtreeDriver
    tplan_ref: weakref.ReferenceType[TraversalPlan] | None
    queue_is_context: bool


_STREAM_CACHE_LOCK = threading.RLock()
_MAX_PER_GEOM_STREAM_CACHE = 4
_MAX_GLOBAL_STREAM_CACHE = 16
# Global LRU indexes hold ONLY weakrefs to geometries/plans so dropping a user
# geometry or plan immediately frees cached plans, contexts, and device rings
# (100% immune to id() ABA reuse and zero reference retention at module scope).
_GLOBAL_STREAM_LRU: OrderedDict[
    tuple[int, tuple[Any, ...]],
    tuple[weakref.ReferenceType[NativeTreeGeometry], tuple[Any, ...]],
] = OrderedDict()
_GLOBAL_PLAN_LRU: OrderedDict[
    tuple[int, tuple[Any, ...]],
    tuple[weakref.ReferenceType[SubtreeChunkPlan], tuple[Any, ...]],
] = OrderedDict()


def _get_geom_cache(
    geom: NativeTreeGeometry, *, create: bool = False
) -> OrderedDict[tuple[Any, ...], _CachedList1Bundle] | None:
    """Return the per-geometry bounded streaming cache stored on *geom*."""
    cache = getattr(geom, "_ooc_stream_cache", None)
    if cache is None and create:
        cache = OrderedDict()
        geom._ooc_stream_cache = cache  # type: ignore[attr-defined]
    return cache


def _queue_cache_token(queue: Any | None) -> tuple[bool, int]:
    """Return a hashable token identifying an OpenCL queue/context or ``None``."""
    if queue is None:
        return (False, 0)
    is_ctx = hasattr(queue, "devices") and not hasattr(queue, "device")
    ptr = getattr(queue, "int_ptr", None)
    return (is_ctx, int(ptr) if ptr is not None else id(queue))


def _driver_matches_queue(
    driver: OutOfCoreSubtreeDriver, queue: Any | None, *, queue_is_context: bool
) -> bool:
    """Verify *driver* is bound to the exact live *queue* object (ABA-safe)."""
    if queue is None:
        return driver.compute_queue is None
    if queue_is_context:
        return driver._context is queue
    return driver.compute_queue is queue


def clear_stream_cache() -> None:
    """Close and evict all internally cached out-of-core streaming drivers."""
    with _STREAM_CACHE_LOCK:
        for gref, subkey in list(_GLOBAL_STREAM_LRU.values()):
            geom = gref()
            if geom is not None:
                per_geom = _get_geom_cache(geom, create=False)
                if per_geom is not None:
                    bundle = per_geom.pop(subkey, None)
                    if bundle is not None:
                        bundle.driver.close()
        _GLOBAL_STREAM_LRU.clear()

        for pref, subkey in list(_GLOBAL_PLAN_LRU.values()):
            plan = pref()
            if plan is not None:
                per_plan = plan._runtime_cache.get("drivers")
                if isinstance(per_plan, OrderedDict):
                    drv = per_plan.pop(subkey, None)
                    if drv is not None:
                        drv.close()
                plan._runtime_cache.pop("list1_contexts", None)
        _GLOBAL_PLAN_LRU.clear()


def _get_or_build_plan_list1_contexts(
    plan: SubtreeChunkPlan, *, use_cache: bool
) -> tuple[List1ChunkContext, ...]:
    """Return cached or freshly extracted per-chunk List-1 contexts for *plan*."""
    if not use_cache:
        return tuple(_build_chunk_list1_contexts(plan))
    with _STREAM_CACHE_LOCK:
        cached = plan._runtime_cache.get("list1_contexts")
        if cached is not None:
            return cached
    built = tuple(_build_chunk_list1_contexts(plan))
    with _STREAM_CACHE_LOCK:
        plan._runtime_cache["list1_contexts"] = built
    return built


def _get_or_build_plan_driver(
    plan: SubtreeChunkPlan,
    *,
    queue: Any | None,
    profile: bool,
    prefer_loopty_ooc: bool,
    pinned_staging: bool | None,
    use_cache: bool,
) -> OutOfCoreSubtreeDriver:
    """Return a cached or newly constructed ``OutOfCoreSubtreeDriver`` for *plan*."""
    if not use_cache:
        return OutOfCoreSubtreeDriver(
            plan,
            queue=queue,
            profile=profile,
            prefer_loopty_ooc=prefer_loopty_ooc,
            pinned_staging=pinned_staging,
        )
    q_is_ctx, q_tok = _queue_cache_token(queue)
    subkey = (
        q_is_ctx,
        q_tok,
        bool(profile),
        bool(prefer_loopty_ooc),
        pinned_staging,
    )
    plan_id = id(plan)
    global_key = (plan_id, subkey)
    with _STREAM_CACHE_LOCK:
        per_plan = plan._runtime_cache.get("drivers")
        if isinstance(per_plan, OrderedDict) and subkey in per_plan:
            drv = per_plan[subkey]
            if not drv.is_closed and _driver_matches_queue(
                drv, queue, queue_is_context=q_is_ctx
            ):
                per_plan.move_to_end(subkey)
                if global_key in _GLOBAL_PLAN_LRU:
                    _GLOBAL_PLAN_LRU.move_to_end(global_key)
                return drv
            per_plan.pop(subkey).close()
            _GLOBAL_PLAN_LRU.pop(global_key, None)

    drv = OutOfCoreSubtreeDriver(
        plan,
        queue=queue,
        profile=profile,
        prefer_loopty_ooc=prefer_loopty_ooc,
        pinned_staging=pinned_staging,
    )
    with _STREAM_CACHE_LOCK:
        per_plan = plan._runtime_cache.get("drivers")
        if not isinstance(per_plan, OrderedDict):
            per_plan = OrderedDict()
            plan._runtime_cache["drivers"] = per_plan
        per_plan[subkey] = drv
        per_plan.move_to_end(subkey)
        _GLOBAL_PLAN_LRU[global_key] = (weakref.ref(plan), subkey)
        _GLOBAL_PLAN_LRU.move_to_end(global_key)

        while len(per_plan) > _MAX_PER_GEOM_STREAM_CACHE:
            ev_subkey, evicted = per_plan.popitem(last=False)
            evicted.close()
            _GLOBAL_PLAN_LRU.pop((plan_id, ev_subkey), None)

        while len(_GLOBAL_PLAN_LRU) > _MAX_GLOBAL_STREAM_CACHE:
            _, (ev_pref, ev_subkey) = _GLOBAL_PLAN_LRU.popitem(last=False)
            ev_plan = ev_pref()
            if ev_plan is not None:
                ev_map = ev_plan._runtime_cache.get("drivers")
                if isinstance(ev_map, OrderedDict) and ev_subkey in ev_map:
                    ev_map.pop(ev_subkey).close()
    return drv


def _get_or_build_list1_bundle(
    geom: NativeTreeGeometry,
    *,
    config: SubtreeStreamConfig,
    dofs_per_box: int,
    operator_bytes: int,
    traversal_plan: TraversalPlan | None,
    queue: Any | None,
    target_chunks: int | None,
    profile: bool,
    prefer_loopty_ooc: bool,
    pinned_staging: bool | None,
) -> _CachedList1Bundle:
    """Return a cached or newly built ``(plan, contexts, driver)`` bundle."""
    q_is_ctx, q_tok = _queue_cache_token(queue)
    tplan_tok = id(traversal_plan) if traversal_plan is not None else 0
    subkey = (
        config,
        int(dofs_per_box),
        int(operator_bytes),
        target_chunks,
        tplan_tok,
        q_is_ctx,
        q_tok,
        bool(profile),
        bool(prefer_loopty_ooc),
        pinned_staging,
    )
    geom_id = id(geom)
    global_key = (geom_id, subkey)

    with _STREAM_CACHE_LOCK:
        per_geom = _get_geom_cache(geom, create=False)
        if per_geom is not None and subkey in per_geom:
            bundle = per_geom[subkey]
            tplan_ok = (
                traversal_plan is None
                if bundle.tplan_ref is None
                else (bundle.tplan_ref() is traversal_plan)
            )
            queue_ok = _driver_matches_queue(
                bundle.driver, queue, queue_is_context=bundle.queue_is_context
            )
            if not bundle.driver.is_closed and tplan_ok and queue_ok:
                per_geom.move_to_end(subkey)
                if global_key in _GLOBAL_STREAM_LRU:
                    _GLOBAL_STREAM_LRU.move_to_end(global_key)
                return bundle
            per_geom.pop(subkey).driver.close()
            _GLOBAL_STREAM_LRU.pop(global_key, None)

    plan = plan_subtree_stream(
        geom,
        config=config,
        dofs_per_box=dofs_per_box,
        operator_bytes=operator_bytes,
        halo_scope="list1",
        traversal_plan=traversal_plan,
        queue=queue,
        target_chunks=target_chunks,
    )
    contexts = tuple(_build_chunk_list1_contexts(plan))
    driver = OutOfCoreSubtreeDriver(
        plan,
        queue=queue,
        profile=profile,
        prefer_loopty_ooc=prefer_loopty_ooc,
        pinned_staging=pinned_staging,
    )
    bundle = _CachedList1Bundle(
        plan=plan,
        list1_contexts=contexts,
        driver=driver,
        tplan_ref=(
            weakref.ref(traversal_plan) if traversal_plan is not None else None
        ),
        queue_is_context=q_is_ctx,
    )

    with _STREAM_CACHE_LOCK:
        per_geom = _get_geom_cache(geom, create=True)
        assert per_geom is not None
        per_geom[subkey] = bundle
        per_geom.move_to_end(subkey)
        _GLOBAL_STREAM_LRU[global_key] = (weakref.ref(geom), subkey)
        _GLOBAL_STREAM_LRU.move_to_end(global_key)

        while len(per_geom) > _MAX_PER_GEOM_STREAM_CACHE:
            ev_subkey, ev_bundle = per_geom.popitem(last=False)
            ev_bundle.driver.close()
            _GLOBAL_STREAM_LRU.pop((geom_id, ev_subkey), None)

        while len(_GLOBAL_STREAM_LRU) > _MAX_GLOBAL_STREAM_CACHE:
            _, (ev_gref, ev_subkey) = _GLOBAL_STREAM_LRU.popitem(last=False)
            ev_geom = ev_gref()
            if ev_geom is not None:
                ev_map = _get_geom_cache(ev_geom, create=False)
                if ev_map is not None and ev_subkey in ev_map:
                    ev_map.pop(ev_subkey).driver.close()

    return bundle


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
    plan: SubtreeChunkPlan | None = None,
    driver: OutOfCoreSubtreeDriver | None = None,
    list1_contexts: Sequence[List1ChunkContext] | None = None,
    target_chunks: int | None = None,
    zero_outputs: bool | None = None,
    pinned_staging: bool | None = None,
    use_cache: bool = True,
    profile: bool = False,
    prefer_loopty_ooc: bool = False,
) -> tuple[np.ndarray, SubtreeChunkPlan, StreamRunStats]:
    """Evaluate a List-1 near-field volume operator out-of-core via Morton halos.

    Partitions leaf boxes in DFS Morton order into VRAM-bounded chunks,
    extracts exact List-1 surface halos via ``extract_subtree_halos``, and
    streams chunks through ``OutOfCoreSubtreeDriver``.

    Repeated calls with the same ``geom``, ``config``, and ``queue`` automatically
    reuse the pre-built ``SubtreeChunkPlan``, per-chunk ``List1ChunkContext``
    descriptors, and pre-allocated ``OutOfCoreSubtreeDriver`` ring buffers via
    a bounded weakref-keyed cache (immune to ``id()`` ABA reuse). Callers may
    also pass an explicit pre-built ``plan=`` or ``driver=`` directly, or set
    ``use_cache=False`` to bypass caching.

    ``interaction_fn`` may use either of two signatures:

    1. **Device-native chunk evaluator (6 positional arguments)**::

           interaction_fn(list1_ctx, src_dev, halo_src_dev, out_dev, queue, wait_for)

       Writes chunk results into ``out_dev`` in-place and optionally returns
       an OpenCL ``Event`` chained directly into D2H. Pass
       ``zero_outputs=False`` (or set ``interaction_fn.overwrites_output = True``)
       when the kernel completely overwrites ``out_dev`` to skip redundant
       device zero-fills.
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

    owns_transient_driver = False
    if driver is not None:
        if plan is not None and driver.plan is not plan:
            raise ValueError(
                "explicit plan does not match driver.plan in "
                "stream_list1_out_of_core"
            )
        active_plan = driver.plan
        active_driver = driver
        active_contexts: Sequence[List1ChunkContext] = (
            tuple(list1_contexts)
            if list1_contexts is not None
            else _get_or_build_plan_list1_contexts(active_plan, use_cache=use_cache)
        )
    elif plan is not None:
        active_plan = plan
        active_contexts = (
            tuple(list1_contexts)
            if list1_contexts is not None
            else _get_or_build_plan_list1_contexts(active_plan, use_cache=use_cache)
        )
        active_driver = _get_or_build_plan_driver(
            active_plan,
            queue=queue,
            profile=profile,
            prefer_loopty_ooc=prefer_loopty_ooc,
            pinned_staging=pinned_staging,
            use_cache=use_cache,
        )
        owns_transient_driver = not use_cache
    elif use_cache:
        bundle = _get_or_build_list1_bundle(
            geom,
            config=config,
            dofs_per_box=dofs_per_box,
            operator_bytes=operator_bytes,
            traversal_plan=traversal_plan,
            queue=queue,
            target_chunks=target_chunks,
            profile=profile,
            prefer_loopty_ooc=prefer_loopty_ooc,
            pinned_staging=pinned_staging,
        )
        active_plan = bundle.plan
        active_contexts = (
            tuple(list1_contexts)
            if list1_contexts is not None
            else bundle.list1_contexts
        )
        active_driver = bundle.driver
    else:
        active_plan = plan_subtree_stream(
            geom,
            config=config,
            dofs_per_box=dofs_per_box,
            operator_bytes=operator_bytes,
            halo_scope="list1",
            traversal_plan=traversal_plan,
            queue=queue,
            target_chunks=target_chunks,
        )
        active_contexts = (
            tuple(list1_contexts)
            if list1_contexts is not None
            else tuple(_build_chunk_list1_contexts(active_plan))
        )
        active_driver = OutOfCoreSubtreeDriver(
            active_plan,
            queue=queue,
            profile=profile,
            prefer_loopty_ooc=prefer_loopty_ooc,
            pinned_staging=pinned_staging,
        )
        owns_transient_driver = True

    n_pos = _count_positional_params(interaction_fn)
    is_device_chunk_fn = n_pos is None or n_pos >= 6

    if zero_outputs is None:
        if not is_device_chunk_fn:
            # Pairwise host wrapper always writes a full fresh out_host array.
            resolved_zero_outputs = False
        else:
            resolved_zero_outputs = not bool(
                getattr(interaction_fn, "overwrites_output", False)
            )
    else:
        resolved_zero_outputs = bool(zero_outputs)

    def _eval_chunk(
        chunk_spec: SubtreeChunkSpec,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        q: Any,
        wait_for: Any,
    ) -> Any:
        ctx = active_contexts[chunk_spec.chunk_index]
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

    try:
        out_arr, stats = active_driver.execute(
            src_values,
            _eval_chunk,
            out_values=out_values,
            zero_outputs=resolved_zero_outputs,
        )
    finally:
        if owns_transient_driver:
            active_driver.close()
    return out_arr, active_plan, stats


# }}}


# {{{ int64 CSR index-width helpers & chunk-local int32 remapping (100B-1T DOFs)


#: Maximum signed 32-bit integer representable in chunk-local kernel indices.
INT32_MAX: int = (1 << 31) - 1


def normalize_csr_row_ptr_i64(
    row_ptr: np.ndarray | Sequence[int],
    *,
    validate: bool = True,
) -> np.ndarray:
    """Return a C-contiguous ``int64`` CSR ``row_ptr`` / ``box_starts`` array.

    Enforces ``int64`` storage for ``O(n_boxes)`` offset arrays so cumulative
    edge or DOF offsets never overflow ``int32`` on ``100B-1T`` DOF problems.
    """
    arr = np.ascontiguousarray(row_ptr, dtype=np.int64)
    if validate:
        if arr.ndim != 1 or arr.size < 1:
            raise ValueError(
                f"CSR row_ptr must be 1D with length >= 1, got shape {arr.shape!r}"
            )
        if int(arr[0]) < 0:
            raise ValueError(f"CSR row_ptr[0] must be >= 0, got {int(arr[0])}")
        if arr.size > 1 and bool(np.any(arr[1:] < arr[:-1])):
            raise ValueError("CSR row_ptr must be monotonically non-decreasing")
    return arr


def select_col_idx_dtype(n_entries: int) -> np.dtype[Any]:
    """Select polymorphic CSR ``col_idx`` dtype (``int32`` or ``int64``).

    Returns ``np.dtype(np.int32)`` whenever ``n_entries <= INT32_MAX``
    (preserving 2x lower memory bandwidth on small/medium trees) and promotes
    to ``np.dtype(np.int64)`` automatically above ``2**31 - 1``.
    """
    if isinstance(n_entries, bool) or not isinstance(n_entries, (int, np.integer)):
        raise TypeError(
            f"n_entries must be an integer, got {type(n_entries).__name__}"
        )
    n_int = int(n_entries)
    if n_int < 0:
        raise ValueError(f"n_entries must be >= 0, got {n_int}")
    return np.dtype(np.int32) if n_int <= INT32_MAX else np.dtype(np.int64)


def normalize_csr_col_idx(
    col_idx: np.ndarray | Sequence[int],
    *,
    n_entries: int | None = None,
) -> np.ndarray:
    """Normalize CSR column indices to polymorphic ``int32`` or ``int64``."""
    raw = np.asarray(col_idx)
    if raw.ndim != 1:
        raise ValueError(f"CSR col_idx must be 1D, got shape {raw.shape!r}")
    if raw.size == 0:
        dt = select_col_idx_dtype(0 if n_entries is None else n_entries)
        return np.empty(0, dtype=dt)
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"CSR col_idx must have integer dtype, got {raw.dtype}")
    min_val = int(raw.min())
    if min_val < 0:
        raise ValueError(f"CSR col_idx entries must be >= 0, got min={min_val}")
    max_val = int(raw.max())
    eff_entries = max(max_val + 1, 0 if n_entries is None else int(n_entries))
    if n_entries is not None and max_val >= int(n_entries):
        raise ValueError(
            f"CSR col_idx contains {max_val} >= n_entries={int(n_entries)}"
        )
    dt = select_col_idx_dtype(eff_entries)
    return np.ascontiguousarray(raw, dtype=dt)


@dataclass(frozen=True)
class ChunkLocalCSR:
    """Chunk-local ``int32`` CSR structure remapped from ``int64`` global IDs."""

    row_ptr: np.ndarray
    row_ptr_i32: np.ndarray
    col_idx: np.ndarray
    n_owned: int
    n_halo: int
    nnz: int
    owned_global_ids: np.ndarray
    halo_global_ids: np.ndarray


def remap_chunk_csr_to_local_i32(
    row_ptr_global: np.ndarray | Sequence[int],
    col_idx_global: np.ndarray | Sequence[int],
    owned_global_ids: np.ndarray | Sequence[int],
    halo_global_ids: np.ndarray | Sequence[int] | None = None,
    *,
    row_slice_is_owned: bool = False,
) -> ChunkLocalCSR:
    """Remap ``int64`` global CSR adjacency onto compact chunk-local ``int32``.

    Raises :class:`OverflowError` if ``n_owned + n_halo > INT32_MAX`` or if
    the extracted chunk edge count exceeds ``INT32_MAX``. Works in
    ``O(nnz log(n_owned + n_halo))`` with zero ``O(N_global)`` allocation,
    supporting global IDs exceeding ``2**40`` (``1T+`` DOFs).
    """
    rp = normalize_csr_row_ptr_i64(row_ptr_global, validate=True)
    cols_all = np.ascontiguousarray(col_idx_global, dtype=np.int64)
    if cols_all.ndim != 1:
        raise ValueError(
            f"col_idx_global must be 1D, got shape {cols_all.shape!r}"
        )

    owned = np.ascontiguousarray(owned_global_ids, dtype=np.int64)
    if owned.ndim != 1:
        raise ValueError(
            f"owned_global_ids must be 1D, got shape {owned.shape!r}"
        )
    n_owned = int(owned.size)
    if n_owned > INT32_MAX:
        raise OverflowError(
            f"chunk n_owned={n_owned} exceeds int32 capacity ({INT32_MAX})"
        )

    n_rows_rp = int(rp.size) - 1
    direct_sliced = row_slice_is_owned or (
        n_rows_rp == n_owned and n_owned > 0 and int(owned.max()) >= n_rows_rp
    )

    if direct_sliced:
        if n_rows_rp != n_owned:
            raise ValueError(
                f"row_ptr_global has {n_rows_rp} rows, expected n_owned={n_owned}"
            )
        p_starts = rp[:-1]
        p_ends = rp[1:]
        base_offset = int(rp[0])
        local_rp = rp - np.int64(base_offset)
        nnz = int(local_rp[-1])
        if nnz > INT32_MAX:
            raise OverflowError(
                f"chunk nnz={nnz} exceeds int32 capacity ({INT32_MAX})"
            )
        chunk_cols_g = cols_all[base_offset : base_offset + nnz]
    else:
        if n_owned > 0 and (int(owned.min()) < 0 or int(owned.max()) >= n_rows_rp):
            raise ValueError(
                "owned_global_ids out of bounds for row_ptr_global; pass "
                "row_slice_is_owned=True for pre-sliced bricks"
            )
        p_starts = rp[owned]
        p_ends = rp[owned + 1]
        counts = p_ends - p_starts
        local_rp = np.zeros(n_owned + 1, dtype=np.int64)
        np.cumsum(counts, out=local_rp[1:])
        nnz = int(local_rp[-1])
        if nnz > INT32_MAX:
            raise OverflowError(
                f"chunk nnz={nnz} exceeds int32 capacity ({INT32_MAX})"
            )
        if nnz == 0:
            chunk_cols_g = np.empty(0, dtype=np.int64)
        elif (
            n_owned > 0
            and int(p_ends[-1] - p_starts[0]) == nnz
            and bool(np.all(p_starts[1:] == p_ends[:-1]))
        ):
            chunk_cols_g = cols_all[int(p_starts[0]) : int(p_ends[-1])]
        else:
            chunk_cols_g = np.empty(nnz, dtype=np.int64)
            cursor = 0
            for i in range(n_owned):
                s0 = int(p_starts[i])
                s1 = int(p_ends[i])
                ln = s1 - s0
                if ln > 0:
                    chunk_cols_g[cursor : cursor + ln] = cols_all[s0:s1]
                    cursor += ln

    owned_ord = np.argsort(owned, kind="mergesort")
    owned_sorted = owned[owned_ord]
    if n_owned > 1 and bool(np.any(owned_sorted[1:] == owned_sorted[:-1])):
        raise ValueError("owned_global_ids must contain unique box IDs")

    if halo_global_ids is None:
        if chunk_cols_g.size == 0:
            halo = np.empty(0, dtype=np.int64)
        else:
            uniq_c = np.unique(chunk_cols_g)
            if n_owned == 0:
                halo = uniq_c
            else:
                pos = np.searchsorted(owned_sorted, uniq_c)
                in_owned = (pos < n_owned) & (
                    owned_sorted[np.minimum(pos, n_owned - 1)] == uniq_c
                )
                halo = np.ascontiguousarray(uniq_c[~in_owned], dtype=np.int64)
    else:
        halo = np.ascontiguousarray(halo_global_ids, dtype=np.int64)
        if halo.ndim != 1:
            raise ValueError(
                f"halo_global_ids must be 1D, got shape {halo.shape!r}"
            )

    n_halo = int(halo.size)
    if n_owned + n_halo > INT32_MAX:
        raise OverflowError(
            f"chunk total boxes n_owned + n_halo = {n_owned + n_halo} exceeds "
            f"int32 capacity ({INT32_MAX})"
        )

    all_global = np.concatenate([owned, halo]) if n_halo > 0 else owned
    all_local = np.arange(n_owned + n_halo, dtype=np.int32)
    ord_all = np.argsort(all_global, kind="mergesort")
    sorted_global = all_global[ord_all]
    sorted_local = all_local[ord_all]

    if chunk_cols_g.size == 0:
        local_cols = np.empty(0, dtype=np.int32)
    else:
        n_tot = sorted_global.size
        if n_tot == 0:
            raise ValueError(
                "chunk CSR references column IDs not present in owned union halo"
            )
        pos = np.searchsorted(sorted_global, chunk_cols_g)
        clamped = np.minimum(pos, n_tot - 1)
        valid = (pos < n_tot) & (sorted_global[clamped] == chunk_cols_g)
        if not bool(np.all(valid)):
            bad_idx = int(np.flatnonzero(~valid)[0])
            raise ValueError(
                f"chunk CSR column ID {int(chunk_cols_g[bad_idx])} is outside "
                "owned union halo"
            )
        local_cols = np.ascontiguousarray(sorted_local[clamped], dtype=np.int32)

    return ChunkLocalCSR(
        row_ptr=local_rp,
        row_ptr_i32=np.ascontiguousarray(local_rp, dtype=np.int32),
        col_idx=local_cols,
        n_owned=n_owned,
        n_halo=n_halo,
        nnz=nnz,
        owned_global_ids=owned,
        halo_global_ids=halo,
    )


# }}}


__all__ = [
    "INT32_MAX",
    "ChunkLocalCSR",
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
    "clear_stream_cache",
    "normalize_csr_col_idx",
    "normalize_csr_row_ptr_i64",
    "plan_subtree_stream",
    "remap_chunk_csr_to_local_i32",
    "select_col_idx_dtype",
    "stream_list1_out_of_core",
]
