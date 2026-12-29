# SPDX-License-Identifier: MIT
"""Configuration, device heuristics, exceptions, and synthetic tree geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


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
