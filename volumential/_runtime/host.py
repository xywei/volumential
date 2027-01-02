# SPDX-License-Identifier: MIT
"""Host CPU ISA/thread queries, BLAS thread clamping, and cache-line arrays."""

from __future__ import annotations

import contextlib
import os
import platform
import subprocess
import sys
import threading
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


_BLAS_LOCK = threading.RLock()
_BLAS_STATE: dict[str, Any] = {
    "depth": 0, "clamped": False, "ctx": None,
    "controller": None, "scanned_modules": -1,
}
_BLAS_ENV_VARS: tuple[str, ...] = (
    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def _get_threadpool_controller() -> Any:
    n_mods = len(sys.modules)
    if (ctrl := _BLAS_STATE["controller"]) is not None and (
        n_mods == _BLAS_STATE["scanned_modules"]
    ):
        return ctrl
    try:
        from threadpoolctl import (  # type: ignore[import-not-found]
            ThreadpoolController,
        )
    except ImportError:
        return None
    ctrl = ThreadpoolController()
    _BLAS_STATE["controller"], _BLAS_STATE["scanned_modules"] = ctrl, n_mods
    return ctrl


def blas_is_single_threaded() -> bool:
    """Return ``True`` when BLAS calls are known to execute single-threaded."""
    if _BLAS_STATE["clamped"] or host_threads() <= 1:
        return True
    explicit = [
        int(val) for name in _BLAS_ENV_VARS
        if (val := os.environ.get(name, "").strip()).isdigit()
    ]
    return bool(explicit) and all(v <= 1 for v in explicit)


@contextlib.contextmanager
def single_thread_blas() -> Iterator[None]:
    """Clamp loaded BLAS thread pools to 1 thread for the duration of a block."""
    with _BLAS_LOCK:
        _BLAS_STATE["depth"] += 1
        if _BLAS_STATE["depth"] == 1:
            if (ctrl := _get_threadpool_controller()) is not None:
                ctx = ctrl.limit(limits=1, user_api="blas")
                ctx.__enter__()
                _BLAS_STATE["ctx"], _BLAS_STATE["clamped"] = ctx, True
            else:
                _BLAS_STATE["ctx"], _BLAS_STATE["clamped"] = None, False
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _BLAS_STATE["depth"] -= 1
            if _BLAS_STATE["depth"] == 0:
                ctx = _BLAS_STATE["ctx"]
                _BLAS_STATE["ctx"], _BLAS_STATE["clamped"] = None, False
                if ctx is not None:
                    ctx.__exit__(None, None, None)


@lru_cache(maxsize=1)
def _host_cpu_flags() -> frozenset[str]:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        with contextlib.suppress(OSError):
            for line in cpuinfo.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                low = line.lower()
                if low.startswith(("flags", "features")) and ":" in low:
                    return frozenset(low.split(":", 1)[1].split())
    if platform.system() == "Darwin":
        with contextlib.suppress(Exception):
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.leaf7_features"],
                text=True, stderr=subprocess.DEVNULL,
            )
            return frozenset(out.lower().split())
    return frozenset()


def host_has_avx512() -> bool:
    """Return ``True`` when the active host exposes AVX-512F instructions."""
    return "avx512f" in _host_cpu_flags()


def host_threads() -> int:
    """Return the default OpenMP thread count for the active host."""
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
    """Return an uninitialized 64-byte-aligned NumPy array."""
    return _aligned(np.empty, shape, dtype)


def aligned_zeros(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """Return a zero-initialized 64-byte-aligned NumPy array."""
    return _aligned(np.zeros, shape, dtype)
