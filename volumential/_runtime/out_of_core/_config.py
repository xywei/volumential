# SPDX-License-Identifier: MIT
"""Configuration, VRAM budget resolution, device heuristics, and exceptions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


HaloScope = Literal["list1", "list2", "list3", "list4", "all"]
_VALID_HALO_SCOPES = frozenset({"list1", "list2", "list3", "list4", "all"})
_PREC_DTYPE: dict[int, np.dtype[Any]] = {
    2: np.dtype(np.float16), 4: np.dtype(np.float32), 8: np.dtype(np.float64),
}


def _require_int(val: Any, name: str, min_val: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be an integer >= {min_val}, got {val!r}")
    return val


def _resolve_opencl_device(obj: Any | None) -> Any | None:
    if obj is None:
        return None
    if (dev := getattr(obj, "device", None)) is not None:
        return dev
    if devs := getattr(obj, "devices", None):
        return devs[0]
    return obj if hasattr(obj, "type") and hasattr(obj, "global_mem_size") else None


def _is_discrete_gpu_device(device: Any | None) -> bool:
    try:
        import pyopencl as cl

        return (
            device is not None
            and bool(int(getattr(device, "type", 0)) & int(cl.device_type.GPU))
            and not bool(getattr(device, "host_unified_memory", False))
        )
    except Exception:
        return False


def _device_int_attr(dev: Any | None, attr: str, default: int | None) -> int | None:
    try:
        val = int(getattr(dev, attr, 0) or 0) if dev is not None else 0
        return val if val > 0 else default
    except Exception:
        return default


def resolve_vram_budget_bytes(
    vram_budget_bytes: int | str | None = "auto", *, device: Any | None = None,
    queue: Any | None = None, vram_fraction: float = 0.80,
    default_budget_bytes: int = 8 << 30,
) -> int:
    """Resolve explicit or auto-detected GPU VRAM budget in bytes."""
    if not (0.0 < (frac := float(vram_fraction)) <= 1.0):
        raise ValueError(f"vram_fraction must be in (0, 1], got {vram_fraction!r}")
    if isinstance(vram_budget_bytes, bool):
        raise TypeError("vram_budget_bytes must be an int, 'auto', or None")
    if isinstance(vram_budget_bytes, int):
        return _require_int(vram_budget_bytes, "vram_budget_bytes", 1)
    if vram_budget_bytes in (None, "auto"):
        dev = device if device is not None else getattr(queue, "device", None)
        gm = _device_int_attr(dev, "global_mem_size", None)
        return max(1, int(frac * float(gm))) if gm else int(default_budget_bytes)
    raise ValueError(f"unsupported vram_budget_bytes={vram_budget_bytes!r}")


def _choose_initial_chunk_boxes(
    n_l: int, max_up: int, min_b: int, c_bpb: int,
    full_b: int, n_slots: int, tgt_chunks: int | None, queue: Any | None,
) -> int:
    if tgt_chunks is not None:
        _require_int(tgt_chunks, "target_chunks", 1)
        return min(max_up, max(min_b, math.ceil(n_l / tgt_chunks)))
    dev = _resolve_opencl_device(queue)
    if (
        not _is_discrete_gpu_device(dev)
        or n_slots < 2 or max_up >= n_l or full_b < (8 << 20)
    ):
        return max_up
    l2 = _device_int_attr(dev, "global_mem_cache_size", 2 << 20) or (2 << 20)
    des = max(16, min(256, math.ceil(full_b / min(64 << 20, max(8 << 20, 4 * l2)))))
    flr = max(min_b, 64, math.ceil((512 << 10) / max(1, c_bpb)))
    raw = max(flr, math.ceil(n_l / des))
    if raw > flr and raw > 1:
        p2 = 1 << (raw.bit_length() - 1)
        if p2 >= flr and math.ceil(n_l / p2) <= 256:
            raw = p2
    return min(max_up, raw)


class VRAMBudgetExceededError(MemoryError, ValueError):
    """Raised when required ring + halo + operator VRAM exceeds the cap."""


VRAMBudgetExceeded = VRAMBudgetExceededError


@dataclass(frozen=True)
class SubtreeStreamConfig:
    """Configuration for out-of-core Morton subtree streaming."""

    max_vram_bytes: int
    n_ring_slots: int = 3
    use_memmap: bool = False
    memmap_dir: str | Path | None = None
    precision_bytes: int = 8
    min_boxes_per_chunk: int = 1

    def __post_init__(self) -> None:
        _require_int(self.max_vram_bytes, "max_vram_bytes", 1)
        _require_int(self.min_boxes_per_chunk, "min_boxes_per_chunk", 1)
        if self.n_ring_slots not in (2, 3):
            raise ValueError(f"n_ring_slots must be 2 or 3, got {self.n_ring_slots}")
        if self.precision_bytes not in _PREC_DTYPE:
            raise ValueError("precision_bytes must be 2, 4, or 8")
        if self.memmap_dir is not None and not isinstance(
            self.memmap_dir, str | Path
        ):
            raise TypeError("memmap_dir must be a str, Path, or None")

    @property
    def dtype(self) -> np.dtype[Any]:
        """Return the NumPy floating-point dtype matching ``precision_bytes``."""
        return _PREC_DTYPE[self.precision_bytes]


@dataclass(frozen=True)
class SyntheticTreeGeometry:
    """Lightweight analytic uniform tree descriptor for billion-DOF planning."""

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
            d = max(0, math.ceil(math.log(max(1, self.n_leaves), n_ch)))
            object.__setattr__(self, "n_levels", d + 1)
        elif self.n_levels < 1:
            raise ValueError(f"n_levels must be >= 1, got {self.n_levels!r}")
        if self.n_boxes is None:
            nb = self.n_leaves + (self.n_leaves - 1) // (n_ch - 1)
            object.__setattr__(self, "n_boxes", nb)
        elif self.n_boxes < self.n_leaves:
            raise ValueError("n_boxes must be >= n_leaves")
