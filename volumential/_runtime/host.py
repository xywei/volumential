# SPDX-License-Identifier: MIT
"""What the compiled C runners need to know about the host, and aligned arrays.

These set tile sizes, batch sizes and alignment. They never change a result by more
than rounding.
"""

from __future__ import annotations

import os
import platform
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


@lru_cache(maxsize=1)
def _host_cpu_flags() -> frozenset[str]:
    """Return lowercase CPU ISA feature tokens detected on the active host."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                lower = line.lower()
                if lower.startswith(("flags", "features")) and ":" in lower:
                    return frozenset(lower.split(":", 1)[1].split())
        except OSError:
            pass
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.leaf7_features"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return frozenset(out.lower().split())
        except Exception:
            return frozenset()
    return frozenset()


def host_has_avx512() -> bool:
    """Tell whether this host has AVX-512, with its 32 registers of 64 bytes."""
    return "avx512f" in _host_cpu_flags()


def host_threads() -> int:
    """Return the threads that OpenMP uses by default."""
    env = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    affinity = getattr(os, "sched_getaffinity", None)
    return len(affinity(0)) if affinity is not None else os.cpu_count() or 1


def _aligned(raw_array: Any, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    dt = np.dtype(dtype)
    size = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    raw = raw_array(size + 64, dtype=np.uint8)
    start = -raw.ctypes.data % 64
    return raw[start : start + size].view(dt).reshape(shape)


def aligned_empty(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """Return an uninitialized array that starts on a cache line."""
    return _aligned(np.empty, shape, dtype)


def aligned_zeros(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """Return an array of zeros that starts on a cache line."""
    return _aligned(np.zeros, shape, dtype)
