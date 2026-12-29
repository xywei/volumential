# SPDX-License-Identifier: MIT
"""Tracked VRAM device allocator, ring slot metadata, and timing telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from volumential._runtime.out_of_core._config import VRAMBudgetExceeded, _require_int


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
    """Lazily import ``loopty.pipeline.out_of_core``, or return ``None``."""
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
