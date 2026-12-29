# SPDX-License-Identifier: MIT
"""Process RSS telemetry helpers and 64-bit int64 Morton coding."""

from __future__ import annotations

import math
import resource
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np


MAX_MORTON_LEVEL_2D: int = 31

#: Maximum uniform 3D tree level whose Morton key fits in signed ``int64``.
MAX_MORTON_LEVEL_3D: int = 21

EngineKind = Literal["exp_m2l", "taylor_m2l"]

StorageMode = Literal["memmap", "recompute_collar"]

OOCBackend = Literal["auto", "cpu", "loopty-c", "opencl"]

def _current_rss_bytes() -> int:
    """Return current process resident set size (RSS) in bytes."""
    try:
        with Path("/proc/self/status").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except OSError:
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return int(usage.ru_maxrss) * 1024

def _peak_rss_bytes() -> int:
    """Return process high-water mark RSS (``VmHWM`` / ``ru_maxrss``) in bytes."""
    try:
        with Path("/proc/self/status").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except OSError:
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return int(usage.ru_maxrss) * 1024

@lru_cache(maxsize=2)
def _morton_dilate_lut_u64(dim: int) -> np.ndarray:
    """Return a 256-entry ``uint64`` bit-dilation LUT for 2D or 3D Morton."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    lut = np.zeros(256, dtype=np.uint64)
    for val in range(256):
        acc = 0
        for bit in range(8):
            if (val >> bit) & 1:
                acc |= 1 << (d * bit)
        lut[val] = np.uint64(acc)
    return lut

@lru_cache(maxsize=2)
def _morton_compact_lut_u64(dim: int) -> np.ndarray:
    """Return an inverse bit-compaction LUT for 2D (10-bit) or 3D (9-bit)."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    # 3D: 3 bits/axis -> 9-bit chunk (512 entries); 2D: 4 bits/axis -> 8-bit (256)
    bits_per_axis = 3 if d == 3 else 4
    n_entries = 1 << (d * bits_per_axis)
    lut = np.zeros(n_entries, dtype=np.uint64)
    for code in range(n_entries):
        acc = 0
        for bit in range(bits_per_axis):
            if (code >> (d * bit)) & 1:
                acc |= 1 << bit
        lut[code] = np.uint64(acc)
    return lut

def encode_morton_level_i64(
    coords: np.ndarray,
    dim: int,
    level: int | None = None,
) -> np.ndarray:
    """Encode ``(N, dim)`` grid coordinates into signed ``int64`` Morton keys.

    Uses full 63-bit non-negative signed ``int64`` bit-interleaving without
    reserving low level bits, supporting up to ``level <= 21`` in 3D
    (``2**63 - 1`` keys, ``8**21`` leaves) and ``level <= 31`` in 2D
    (``4**31`` leaves).
    """
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    max_lev = MAX_MORTON_LEVEL_3D if d == 3 else MAX_MORTON_LEVEL_2D
    if level is not None and (level < 0 or level > max_lev):
        raise ValueError(
            f"level={level} out of int64 Morton range [0, {max_lev}] for {d}D"
        )
    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != d:
        raise ValueError(f"coords must have shape (N, {d}), got {arr.shape!r}")
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if int(arr.min()) < 0:
        raise ValueError("Morton coordinates must be non-negative")
    max_coord = int(arr.max())
    lim = (1 << level) if level is not None else (1 << max_lev)
    if max_coord >= lim:
        raise OverflowError(
            f"coordinate {max_coord} exceeds limit {lim - 1} for {d}D int64 Morton"
        )

    lut = _morton_dilate_lut_u64(d)
    u = arr.astype(np.uint64, copy=False)
    n_bytes = 3 if d == 3 else 4
    out = np.zeros(arr.shape[0], dtype=np.uint64)
    for byte_idx in range(n_bytes):
        sh_in = np.uint64(8 * byte_idx)
        sh_out = np.uint64(8 * d * byte_idx)
        c0 = (u[:, 0] >> sh_in) & np.uint64(0xFF)
        chunk = lut[c0]
        for ax in range(1, d):
            ca = (u[:, ax] >> sh_in) & np.uint64(0xFF)
            chunk = chunk | (lut[ca] << np.uint64(ax))
        out = out | (chunk << sh_out)
    return np.ascontiguousarray(out.astype(np.int64, copy=False))

def decode_morton_level_i64(
    keys: np.ndarray,
    dim: int,
    level: int | None = None,
) -> np.ndarray:
    """Decode signed ``int64`` Morton keys back to ``(N, dim)`` ``int64`` coords."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    max_lev = MAX_MORTON_LEVEL_3D if d == 3 else MAX_MORTON_LEVEL_2D
    if level is not None and (level < 0 or level > max_lev):
        raise ValueError(
            f"level={level} out of int64 Morton range [0, {max_lev}] for {d}D"
        )
    arr = np.asarray(keys, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"keys must be 1D, got shape {arr.shape!r}")
    if arr.size == 0:
        return np.empty((0, d), dtype=np.int64)
    if int(arr.min()) < 0:
        raise ValueError("Morton keys must be non-negative")

    lut = _morton_compact_lut_u64(d)
    u = arr.astype(np.uint64, copy=False)
    bits_per_axis = 3 if d == 3 else 4
    chunk_bits = d * bits_per_axis
    mask = np.uint64((1 << chunk_bits) - 1)
    n_chunks = math.ceil((level if level is not None else max_lev) / bits_per_axis)
    n_chunks = max(1, n_chunks)

    coords = np.zeros((arr.size, d), dtype=np.uint64)
    for c_idx in range(n_chunks):
        sh_key = np.uint64(chunk_bits * c_idx)
        sh_out = np.uint64(bits_per_axis * c_idx)
        for ax in range(d):
            part = (u >> (sh_key + np.uint64(ax))) & mask
            coords[:, ax] |= lut[part] << sh_out
    return np.ascontiguousarray(coords.astype(np.int64, copy=False))

def morton_superbox_leaf_range_i64(
    super_idx: int,
    *,
    level: int,
    l_cut: int,
    dim: int,
) -> tuple[int, int]:
    """Return ``(leaf_start_i64, leaf_end_i64)`` for Morton super-box *super_idx*.

    All arithmetic is exact Python/``int64`` integer arithmetic, safely
    representing leaf and DOF offsets above ``2**40`` on ``1T``-DOF trees.
    """
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    if l_cut < 0 or l_cut > level:
        raise ValueError(
            f"require 0 <= l_cut <= level, got l_cut={l_cut}, level={level}"
        )
    n_super = 1 << (d * l_cut)
    s = int(super_idx)
    if s < 0 or s >= n_super:
        raise ValueError(f"super_idx={s} out of range [0, {n_super})")
    leaves_per_super = 1 << (d * (level - l_cut))
    start = s * leaves_per_super
    return start, start + leaves_per_super
